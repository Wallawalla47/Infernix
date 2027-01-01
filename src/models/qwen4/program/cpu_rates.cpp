// The CPU expert team's rates (docs/maintainer/qwen3_8-flash-next-design.md §19.3.12): measured at
// startup, for the configured workers, so the decode miss split and the prefill CPU split follow the
// machine's CPU as they follow its link. A temporary team of the service's size computes rounds of jobs
// on real records from the pinned banks, or the SSD tier's RAM copies (across layers, past the
// last-level cache, as misses are) while
// the link copies records into the staging slots, since the GPU staging's DRAM reads compete with the
// CPU's: one-column jobs (memory-bound: experts per second, decode's misses and the split's per-expert
// cost) and kNarrowColumns-column jobs (the narrow route's widest: expert columns per second, the
// split's per-column cost). Three batches of each, the best counts; about 60 ms a reading.
//
// The rates hold for the whole session, so they are taken on a quiet machine: an attempt during
// which other processes used kQuietShare or more of the CPU (another program's build, a virus scan)
// is repeated after a pause, for up to kRetryBudget, and the best rates of the attempts stand. With
// every core loaded by another program the team reads about half its rate (i9-13900K, 6 workers:
// ~10,500 against ~19,500 experts/s on synthetic records), which turned the decode divisor from 3
// to 2 and slowed decode by a fifth for the whole session (design §19.3.28). Memory is also slow for
// some seconds after the banks' load or the tier's fill, or after another process frees tens of GiB,
// so the readings repeat until they settle, as the Qwen3.5-122B's do (runtime/expert_offload/placement.h
// settle_cpu_rates).

#include "models/qwen4/program/program_impl.h"

#include "core/cpu_topology.h"
#include "core/host_load.h"
#include "runtime/expert_offload/engine_activity.h"
#include "core/temporary_switches.h"
#include "runtime/expert_offload/host_slot_pool.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace infernix::models::qwen4::detail {
namespace {

using runtime::expert_offload::CpuRateReading;
using runtime::expert_offload::settle_cpu_rates;
using runtime::expert_offload::SettledCpuRates;

constexpr int kRateJobs   = 16;  // jobs per round, as cpu_expert_jobs' default
constexpr int kRounds     = 8;   // timed rounds per batch: 128 records, about 0.35 GiB
constexpr int kRepeats    = 3;   // batches per width, on distinct records
constexpr int kLoadCopies = 150; // records the link copies during a batch (~15 ms at 27.5 GB/s)
constexpr int kNarrowColumns = ops::offloaded_moe::kMaxCpuColumns; // the split's widest CPU job
// Other processes' share of the CPU under which an attempt stands, the pause between attempts and
// the time to keep trying. An idle desktop measured 2-7 %. On an i9-13900K (32 logical CPUs) the
// 6-worker team reads 2 / 6 / 11 / 13 / 35 / 46 % low with 4 / 8 / 12 / 16 / 24 / 32 busy processes
// (12.5-100 %), and the decode divisor (C t switching at 1.35) holds to about 18 % low: below 25 % an
// attempt is at most ~6 % low, clear of both.
constexpr double kQuietShare = 0.25;
constexpr auto kRetryPause   = std::chrono::milliseconds(500);
constexpr auto kRetryBudget  = std::chrono::seconds(20);

} // namespace

std::optional<runtime::expert_offload::CpuRateReading> ProgramImpl::measure_cpu_rate(std::uint64_t record_stride,
                                                                                      bool decode_class) {
    namespace moe      = ops::offloaded_moe;
    const std::vector<const execution::BlockParameters*> layers = stored_layer_parameters();
    const auto L       = static_cast<std::uint32_t>(layers.size());
    const auto E       = c_.moe.experts;
    // The records the jobs read: the pinned banks, or the SSD tier's RAM copies once it is filled.
    const auto record_of = [&](std::uint32_t layer, std::uint32_t expert) -> const std::uint8_t* {
        const auto& bank = *layers[layer]->moe.bank;
        if (bank.planes.records != nullptr) {
            return reinterpret_cast<const std::uint8_t*>(bank.planes.records) +
                   static_cast<std::uint64_t>(expert) * bank.planes.record_stride;
        }
        return tier_ ? tier_->record(tier_->key(layer, expert)) : nullptr;
    };
    std::vector<std::vector<std::uint32_t>> held(L); // per layer, the experts with a host copy
    bool measured = L > 0;
    for (std::uint32_t l = 0; l < L && measured; ++l) {
        for (std::uint32_t e = 0; e < E; ++e) {
            if (record_of(l, e) != nullptr) { held[l].push_back(e); }
        }
        measured = !held[l].empty();
    }
    if (!measured) { return std::nullopt; }
    const moe::ExpertShape shape = layers.front()->moe.bank->shape(); // Flash-Next's, or Qwen4-35B-A3B's
    // The service's team and placement (its worker 0, the service thread, is this thread here), on the arithmetic of
    // the class measured: prompt calls' (the bank's, or its 8-bit route), or decode and verification calls' where
    // theirs differs (split_cpu_rate_classes: a W4A4 bank's W4A16 decode, or 8-bit routes in prompt calls alone).
    const bool a16_jobs = decode_class && c_.moe.a16_decode;
    const bool a8_jobs  = (cpu_ggml_a8() || cpu_narrow_a16() == moe::NarrowA16::kA8) &&
                         !(decode_class && options_.fast_paths.a8_experts_prompts_only);
    moe::CpuExpertTeam team({.workers    = static_cast<int>(cpu_workers()),
                             .max_jobs   = kRateJobs,
                             .activation = layers.front()->moe.bank->activation,
                             .narrow_a16 = cpu_narrow_a16(), // the service's arithmetic sets its rates
                             .ggml       = ggml_format(*layers.front()->moe.bank).valid(),
                             .ggml_a8    = cpu_ggml_a8(), // the team's 8-bit route; each job's class picks it
                             .nvfp4_a8   = cpu_narrow_a16() == moe::NarrowA16::kA8, // likewise
                             .a16_jobs   = a16_jobs,
                             .shape      = shape,
                             .cpus       = placement_.cpus});
    // The engine thread's CPUs and the probe's stream come back on every way out (a CUDA error or a team failure
    // throws from rate()): left pinned to the placement's first CPU, the engine thread would compete with the team.
    ScopedThreadCpus pinned(placement_.cpus.empty() ? 0 : placement_.cpus.front());
    cudaStream_t stream = nullptr;
    struct StreamGuard {
        cudaStream_t& stream;
        ~StreamGuard() {
            if (stream != nullptr) { (void)cudaStreamDestroy(stream); }
        }
    } stream_guard{stream};
    const auto H = static_cast<std::size_t>(shape.hidden);
    std::vector<std::uint16_t> x(H * kNarrowColumns);
    std::vector<std::uint16_t> y(H * kRateJobs * kNarrowColumns);
    for (std::size_t i = 0; i < x.size(); ++i) { x[i] = static_cast<std::uint16_t>(0x3C00U + (i * 7919U) % 640U); }
    std::vector<moe::CpuExpertJob> jobs(kRateJobs);
    const auto fill = [&](int round, int columns) {
        for (int k = 0; k < kRateJobs; ++k) {
            const std::uint32_t layer = static_cast<std::uint32_t>(round * kRateJobs + k) % L;
            const auto& bank          = *layers[layer]->moe.bank;
            const auto& experts       = held[layer];
            const std::uint32_t expert =
                experts[(static_cast<std::uint32_t>(round) * 131U + static_cast<std::uint32_t>(k) * 37U) % experts.size()];
            auto& job  = jobs[static_cast<std::size_t>(k)];
            job.record = record_of(layer, expert);
            // The pinned bank's CSF records take their tables, and so do the tier's compressed RAM copies.
            job.csf    = bank.planes.records != nullptr ? bank.record(expert).csf
                         : tier_                        ? tier_->record_csf(tier_->key(layer, expert))
                                                        : nullptr;
            job.ggml   = ggml_format(bank);
            job.a8     = a8_jobs;
            job.a16    = a16_jobs;
            job.scales = job.ggml.valid() ? moe::ExpertScales{} : a16_jobs ? bank.decode_scales[expert] : bank.scales[expert];
            job.ncols  = columns;
            for (int c = 0; c < columns; ++c) {
                job.x[c] = x.data() + static_cast<std::size_t>(c) * H;
                job.y[c] = y.data() + (static_cast<std::size_t>(k) * kNarrowColumns + c) * H;
            }
        }
    };
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    const std::uint64_t source_stride = layers.front()->moe.bank->planes.record_stride; // ≤ the staging pitch
    // Jobs per second at `columns` columns: the best of kRepeats timed batches, as the link probe
    // takes its best (a batch another process slowed would otherwise move the splits between
    // startups). Each width's batches use their own records.
    const auto rate = [&](int columns, int first_round) {
        fill(first_round + kRepeats * kRounds, columns); // warm-up round
        team.run(jobs);
        double best = 0.0;
        for (int repeat = 0; repeat < kRepeats; ++repeat) {
            for (int i = 0; i < kLoadCopies; ++i) {
                const auto& first = held.front();
                CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(staging_.p) + (i % plan_.staging_slots) * record_stride,
                                           record_of(0, first[static_cast<std::size_t>(i) % first.size()]),
                                           source_stride, cudaMemcpyHostToDevice, stream));
            }
            const auto start = std::chrono::steady_clock::now();
            for (int r = 0; r < kRounds; ++r) {
                fill(first_round + repeat * kRounds + r, columns);
                team.run(jobs);
            }
            const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            best = std::max(best, kRounds * kRateJobs / seconds);
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        return best;
    };
    // Attempts until one runs while other processes leave the CPU quiet, or the budget is spent.
    const auto began = std::chrono::steady_clock::now();
    CpuRateReading reading;
    int attempts = 0;
    bool quiet   = true;
    bool unverified = false; // the last attempt's CPU load could not be measured (host_load.h)
    double first_share = 0.0, last_share = 0.0; // other processes' CPU share in the first and last attempt
    for (;;) {
        const HostCpuTimes before = host_cpu_times();
        const double experts      = rate(1, 0);
        const double columns      = rate(kNarrowColumns, (kRepeats + 1) * kRounds) * kNarrowColumns;
        const std::optional<double> measured_share = other_process_cpu_share(before, host_cpu_times());
        const double others                        = measured_share.value_or(0.0);
        if (attempts == 0) { first_share = others; }
        last_share = others;
        ++attempts;
        reading.experts = std::max(reading.experts, experts);
        reading.columns = std::max(reading.columns, columns);
        quiet           = measured_share && others < kQuietShare;
        unverified      = !measured_share; // the load cannot be told, and measuring again would not tell it
        if (quiet || unverified || std::chrono::steady_clock::now() - began >= kRetryBudget) { break; }
        std::this_thread::sleep_for(kRetryPause);
    }
    pinned.restore();
    CUDA_CHECK(cudaStreamDestroy(std::exchange(stream, nullptr)));
    reading.note = tier_ ? "measured on the SSD tier's RAM copies" : "measured";
    char share[160];
    if (unverified) {
        std::snprintf(share, sizeof(share), "; the CPU load of other processes could not be measured");
    } else if (attempts > 1) {
        std::snprintf(share, sizeof(share), " after %d attempts: other processes used %.0f %% of the CPU at first, %.0f %% last",
                      attempts, 100.0 * first_share, 100.0 * last_share);
    } else {
        std::snprintf(share, sizeof(share), "; other processes used %.0f %% of the CPU", 100.0 * last_share);
    }
    reading.note += share;
    reading.busy_share = quiet ? -1.0 : last_share;
    reading.unverified = unverified;
    return reading;
}

// One call class's settled rates (settle_cpu_rates): with an EngineHost's pool, a previous start's quiet rates for the
// same configuration stand instead (HostSlotPool::cpu_rates): the same machine, artifact, team, CPUs, arithmetic and
// records.
runtime::expert_offload::SettledCpuRates ProgramImpl::settle_cpu_rates_for(std::uint64_t record_stride, bool decode_class) {
    // What the rates depend on besides the machine: the artifact, the team's workers and CPUs, its arithmetic and the
    // records it reads.
    std::string pool_key = pool_identity() + "|workers " + std::to_string(cpu_workers()) + "|cpus";
    for (const auto cpu : placement_.cpus) { pool_key += " " + std::to_string(cpu); }
    // The activations the experts take: a file that runs with 4-bit and with 16-bit ones has a rate for each (IC-D355).
    if (const auto layers = stored_layer_parameters(); !layers.empty()) {
        pool_key += layers.front()->moe.bank->activation == ops::offloaded_moe::ExpertActivation::kA16 ? "|act 16" : "|act 4";
    }
    pool_key += "|narrow " + std::to_string(static_cast<int>(cpu_narrow_a16())) + "|ggml-a8 " +
                std::to_string(cpu_ggml_a8() ? 1 : 0) + "|stride " + std::to_string(record_stride) +
                (tier_ ? "|tier" : "|banks") + (decode_class ? "|decode" : "");
    pool_key += "|kernels=" + std::to_string(runtime::expert_offload::kCpuKernels);
    // --expert-csf: the CPU walks compressed records, at another cost than the plain ones of the same stride (RX-1331).
    if (parameters_.model.options().expert_csf) { pool_key += "|csf"; }
    std::optional<runtime::expert_offload::HostSlotPool::CpuRates> carried;
    // --cpu-rates measure measures again: the pool's kept rates stand only where saved rates do.
    if (options_.expert_slot_pool && options_.cpu_rates_saved) { carried = options_.expert_slot_pool->cpu_rates(pool_key); }
    SettledCpuRates rates;
    if (carried) {
        rates.experts = carried->experts;
        rates.columns = carried->columns;
        rates.readings.push_back(carried->experts);
        rates.note = "kept from an earlier Engine of this EngineHost, " + carried->note;
        rates.kept = {.path = {}, .key = {}, .pool_key = pool_key};
    } else {
        // An earlier start's settled reading of this machine and configuration, beside the saved expert state: this
        // start's readings, taken as ever, end without the settling pause when they agree with it (settle_cpu_rates).
        std::filesystem::path reference_path;
        if (!options_.expert_state.empty()) {
            (reference_path = options_.expert_state) += decode_class ? ".cpu-rates-decode" : ".cpu-rates";
        }
        const std::string reference_key = runtime::expert_offload::cpu_rate_machine_key() + " | " + pool_key;
        std::optional<runtime::expert_offload::CpuRateReference> reference;
        if (!reference_path.empty()) { reference = runtime::expert_offload::load_cpu_rate_reference(reference_path, reference_key); }
        // Another Engine of this process running while the readings were taken slowed them, and the host's load
        // counters count its work as this process's own: the readings stand for this session, but are not published as
        // a quiet reference or kept for later starts (RX-1292).
        const int engines_before = runtime::expert_offload::running_engine_count().load();
        if (reference && options_.cpu_rates_saved) {
            // A saved quiet settle of this machine and configuration stands without readings (--cpu-rates saved, the
            // default). Each reading waits up to kRetryBudget for a quiet CPU; on a machine whose other work keeps the
            // CPU about a quarter busy (the htpc beside its agent sessions, 2026-11-13..16) every start paid that wait,
            // Flash-Next 73-147 s to listening against 28-32 s with the saved rates. `--cpu-rates measure`, or deleting
            // the file, measures again. A confirmed reading records nothing (save_cpu_rate_reference).
            rates.experts   = reference->experts;
            rates.columns   = reference->columns;
            rates.readings  = {reference->experts};
            rates.note      = "saved from a quiet start on " + reference->when + " (" + reference_path.filename().string() + ")";
            rates.confirmed = *reference;
        } else {
            rates = settle_cpu_rates([&] { return measure_cpu_rate(record_stride, decode_class); }, {},
                                     reference ? &*reference : nullptr);
        }
        rates.kept = {.path = reference_path, .key = reference_key, .pool_key = pool_key};
        // Only readings taken here can be contaminated: a saved reference's rates took no measurement.
        const bool measured_here = !(reference && options_.cpu_rates_saved);
        const bool shared        = measured_here && runtime::expert_offload::overlapped_engine(engines_before);
        if (shared && !rates.readings.empty()) {
            rates.note += "; another Engine of this process was running, so these rates are not kept";
        }
        if (!reference_path.empty() && !shared) {
            const std::string unsaved = runtime::expert_offload::save_cpu_rate_reference(reference_path, reference_key, rates);
            if (!unsaved.empty()) {
                diagnostic("CPU rates not saved, the next start measures them again: " + unsaved, DiagnosticLevel::Warning);
            }
        }
        if (options_.expert_slot_pool && !rates.readings.empty() && rates.busy_share < 0.0 && !shared) {
            options_.expert_slot_pool->note_cpu_rates(pool_key, {.experts = rates.experts,
                                                                 .columns = rates.columns,
                                                                 .note    = rates.note + rates.readings_text()});
        }
    }
    return rates;
}

// The settled rates the prefill CPU split takes (prompt calls' arithmetic) and, where decode and verification calls'
// arithmetic differs, the decode miss split's own; their report.
void ProgramImpl::measure_cpu_rate_settled(std::uint64_t record_stride) {
    namespace moe       = ops::offloaded_moe;
    const auto rates    = settle_cpu_rates_for(record_stride, false);
    const bool measured = !rates.readings.empty();
    if (measured) {
        cpu_expert_rate_ = rates.experts;
        cpu_column_rate_ = rates.columns;
    }
    kept_cpu_rate_ = rates.kept;
    std::string decode_how;
    if (split_cpu_rate_classes()) {
        const auto decode = settle_cpu_rates_for(record_stride, true);
        if (!decode.readings.empty()) {
            cpu_decode_expert_rate_ = decode.experts;
            cpu_decode_column_rate_ = decode.columns;
        }
        kept_cpu_rate_ = decode.kept; // the rate that the team's time is read against
        char line[256];
        std::snprintf(line, sizeof(line), "; decode and verification misses (%s): %.0f experts/s and %.0f expert columns/s",
                      c_.moe.a16_decode ? "W4A16" : "16-bit", cpu_decode_expert_rate(), cpu_decode_column_rate());
        decode_how = line;
    }
    // The team's run-time speed is read against the rates the decode split takes (CpuMissService::time_ratio).
    if (cpu_service_) {
        // Only work using the calibrated decode arithmetic can invalidate a saved decode rate.
        const bool a8 = (cpu_ggml_a8() || cpu_narrow_a16() == moe::NarrowA16::kA8) &&
                        !options_.fast_paths.a8_experts_prompts_only;
        cpu_service_->set_reference_rates(cpu_decode_expert_rate(), cpu_decode_column_rate(),
                                          c_.moe.a16_decode ? moe::CpuArithmetic::A16
                                          : a8 ? moe::CpuArithmetic::A8 : moe::CpuArithmetic::Native);
    }
    const std::string how =
        (measured ? rates.note + rates.readings_text() : std::string("reference: no expert records in RAM yet")) + decode_how;
    char kept[160];
    const bool switched = temporary_switches::offload().link_share != temporary_switches::OffloadSwitches::LinkShare::kDivisor;
    if (const int share = pcie_share(); share > 0) {
        std::snprintf(kept, sizeof(kept), "%d/256 (%s; the divisor rule's 1/%d)", share,
                      switched ? "INFERNIX_TMP_LINK_SHARE" : "the share form", pcie_divisor());
    } else {
        std::snprintf(kept, sizeof(kept), "1/%d", pcie_divisor());
    }
    if (const auto [wide_share, wide_from] = wide_link_share(); wide_from > 0) {
        const std::size_t used = std::strlen(kept);
        std::snprintf(kept + used, sizeof(kept) - used, ", %d/256 from %d columns", wide_share, wide_from);
    }
    char text[896];
    std::snprintf(text, sizeof(text),
                  "CPU expert team: %u workers%s, %.0f experts/s and %.0f expert columns/s (%s); decode misses kept on "
                  "the link: %s",
                  cpu_workers(),
                  cpu_narrow_a16() == moe::NarrowA16::kA4Residual                ? " (two-term A4 activations)"
                  : cpu_ggml_a8() || cpu_narrow_a16() == moe::NarrowA16::kA8 ? " (8-bit activations)"
                                                                               : "",
                  cpu_expert_rate_, cpu_column_rate_, how.c_str(), kept);
    // An A/B arm of the link share shows its choice without debug logging.
    diagnostic(text, switched ? DiagnosticLevel::Info : DiagnosticLevel::Debug);
    if (measured && rates.unverified) {
        diagnostic("the CPU load of other processes could not be measured, so the CPU expert team's rates are not "
                   "known to have been taken on a quiet machine; they are used for this session and not saved",
                   DiagnosticLevel::Warning);
    } else if (measured && rates.busy_share >= 0.0) {
        diagnostic("the CPU expert team's rates were measured while other processes kept the CPU busy (" +
                       std::to_string(static_cast<int>(100.0 * rates.busy_share + 0.5)) +
                       " %); the decode miss split follows them for this session and may leave decode slower; "
                       "start the engine when the machine is quieter",
                   DiagnosticLevel::Warning);
    }
}

void ProgramImpl::measure_link() {
    {
        std::vector<const ExpertBank*> banks;
        for (const execution::BlockParameters* stored : stored_layer_parameters()) { banks.push_back(stored->moe.bank); }
        if (const std::string csf = runtime::expert_offload::csf_summary(banks); !csf.empty()) {
            diagnostic(csf, DiagnosticLevel::Debug);
        }
    }
    double rate = options_.link_bytes_per_second;
    const void* source = parameters_.layers.front().moe.bank->planes.records;
    if (source == nullptr && tier_) { source = tier_->slot_bytes(0); }
    if (rate <= 0.0 && source != nullptr && staging_.p != nullptr && plan_.staging > 0) {
        rate = measure_h2d_bytes_per_second(source, staging_.p, plan_.staging, 3);
    }
    if (rate <= 0.0) { return; } // no frames to probe with: keep the reference rate
    link_bytes_per_second_ = rate;
    options_.prefix_cost.h2d_bytes_per_second = rate;
    options_.prefix_span_seconds *= kReferenceLinkBytesPerSecond / rate;
    if (prefix_) { prefix_->index().set_cost(options_.prefix_cost); }
    char text[256];
    std::snprintf(text, sizeof(text),
                  "PCIe link to the GPU: %.1f GB/s%s; decode promotes every %llu tokens; prefill CPU split up to "
                  "%d columns",
                  rate / 1e9, options_.link_bytes_per_second > 0.0 ? " (fixed)" : " measured",
                  static_cast<unsigned long long>(promotion_interval()),
                  options_.prefill_cpu_split ? split_columns() : 0);
    diagnostic(text, DiagnosticLevel::Debug);
}

int ProgramImpl::pcie_share() const noexcept {
    if (options_.cpu_pcie_divisor > 0) { return 0; }
    const auto& switches = temporary_switches::offload();
    const auto& bank     = *parameters_.layers.front().moe.bank;
    const auto record    = static_cast<double>(bank.planes.record_stride);
    const bool a16_decode = bank.activation == ops::offloaded_moe::ExpertActivation::kA16 || c_.moe.a16_decode;
    if (switches.link_share == temporary_switches::OffloadSwitches::LinkShare::kDivisor && a16_decode &&
        bank.planes.gate_up_format == QType::NVFP4_MUL) {
        return runtime::expert_offload::decode_link_share_256(link_bytes_per_second_, cpu_decode_expert_rate(), record);
    }
    return runtime::expert_offload::link_share_256(switches, link_bytes_per_second_, cpu_decode_expert_rate(), record);
}

ProgramImpl::AssistShare ProgramImpl::assist_link_share() const {
    const bool fixed = options_.cpu_pcie_divisor > 0 ||
                       temporary_switches::offload().link_share != temporary_switches::OffloadSwitches::LinkShare::kDivisor;
    if (fixed || !wide_assist()) { return {}; }
    if (parameters_.layers.front().moe.bank->activation == ops::offloaded_moe::ExpertActivation::kA4) {
        return {kA4AssistLinkShare256, kA4AssistLinkShare256, 0};
    }
    const int top  = assist_max_columns();
    const int wide = std::min(256, kAssistLinkShare256 + (kAssistLinkShareWide256 - kAssistLinkShare256) *
                                                             (top - kAssistRampFrom) / (kAssistMaxColumns - kAssistRampFrom));
    return {kAssistLinkShare256, wide, kAssistRampFrom};
}

} // namespace infernix::models::qwen4::detail
