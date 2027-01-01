#include "models/mistral5/program/program.h"

#include "core/cpu_topology.h"
#include "core/host_load.h"
#include "core/link_probe.h"
#include "core/temporary_switches.h"
#include "runtime/expert_offload/engine_activity.h"
#include "runtime/expert_offload/placement.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <functional>
#include <stdexcept>

namespace infernix::models::mistral5 {
namespace {
namespace eo = runtime::expert_offload;
namespace moe = ops::offloaded_moe;
using Service = moe::CpuMissService;
using Mode = temporary_switches::OffloadSwitches::LinkShare;
constexpr int kJobs = kCpuJobs;
constexpr int kWorkers = 16;
// Pauses before the team parks, past the head, the sampling and the
// drafting between two rounds' expert layers (+2.3 % decode).
constexpr int kSpins = 1 << 19;

// The team shares prompt calls (ProgramLayout::shared_prompt_columns). One of 30 to 1,500 columns misses hundreds of experts that few
// of its columns read, 121 us each on the link, while the team, 43 us for one column and 127 for eight, sat idle.
using PromptPrices = moe::MissCostParams[4];
static_assert(kMaxVerifyColumns <= kCpuSharedColumns); // --a8-activations: the GPU sums as the CPU does up to there
static_assert(kAheadPromptColumns - 1 <= moe::kMaxCpuCallColumns && kMixedPromptColumns <= moe::kMaxCpuWideCallColumns);

// What a miss costs on either side. The team streams a one-column expert at the memory's speed when it runs alone; beside the
// link's copies it gets what they leave.
moe::MissCostParams prompt_costs(double record, double link, double experts, double columns) {
    const double alone = record * experts, beside = std::max(alone - link, alone / 4);
    const double one = 1e6 * record / beside, eight = std::max(1e6 * moe::kMaxCpuColumns / columns, one);
    const double column = (eight - one) / (moe::kMaxCpuColumns - 1);
    moe::MissCostParams costs{};
    costs.pcie_expert_us = static_cast<float>(1e6 * record / link);
    costs.cpu_base_us    = static_cast<float>(one - column);
    costs.cpu_per_col_us = static_cast<float>(column);
    costs.copied_ahead_cost = 1;
    return costs;
}

struct ProbeRecord {
    const std::uint8_t* record = nullptr;
    const std::uint8_t* refs   = nullptr; // its row references when its down matrix is in the tall form
};
using ProbeRecords = std::span<const ProbeRecord>;

eo::CpuRateReading measure(ProbeRecords records, const eo::CpuPlacement& placement, float clamp, bool a8) {
    // Use the same expert code, team and placement as the live
    // service. Cycle through distinct records at each width.
    using Clock = std::chrono::steady_clock;
    constexpr int hidden = moe::kMistral5Shape.hidden;
    constexpr int rounds = 8;
    moe::CpuExpertTeam team({.workers = static_cast<int>(placement.workers), .max_jobs = kJobs,
                             .activation = moe::ExpertActivation::kA16, .mxfp4 = true, .mxfp4_clamp = clamp,
                             .mxfp4_tall = records.front().refs != nullptr,
                             .shape = moe::kMistral5Shape, .cpus = placement.cpus});
    ScopedThreadCpus pin(placement.cpus.empty() ? 0 : placement.cpus.front());
    std::vector<std::uint16_t> x(hidden * moe::kMaxCpuColumns), y(x.size() * kJobs);
    for (std::size_t i = 0; i < x.size(); ++i) { x[i] = static_cast<std::uint16_t>(0x3c00U + i * 7919U % 640U); }
    std::array<moe::CpuExpertJob, kJobs> jobs{};
    auto batch = [&](int iteration, int width) {
        for (int j = 0; j < kJobs; ++j) {
            auto& job = jobs[j];
            const auto& probed = records[(iteration * 131 + j * 37) % records.size()];
            job.record = probed.record;
            job.refs = probed.refs;
            job.ncols = width;
            job.a8 = a8;
            for (int c = 0; c < width; ++c) {
                job.x[c] = x.data() + hidden * c;
                job.y[c] = y.data() + hidden * (j * moe::kMaxCpuColumns + c);
            }
        }
        team.run(jobs);
    };
    auto rate = [&](int first, int width) {
        batch(first, width);
        double best = 0;
        for (int repeat = 0; repeat < 3; ++repeat) {
            const auto start = Clock::now();
            for (int i = 1; i <= rounds; ++i) { batch(first + rounds * repeat + i, width); }
            const auto seconds = std::chrono::duration<double>(Clock::now() - start).count();
            best = std::max(best, kJobs * rounds * width / seconds);
        }
        return best;
    };
    const auto before = host_cpu_times();
    const auto experts = rate(0, 1), columns = rate(3 * rounds + 1, moe::kMaxCpuColumns);
    const auto busy = other_process_cpu_share(before, host_cpu_times());
    return {.experts = experts, .columns = columns,
            .busy_share = busy && *busy < 0.20 ? -1.0 : busy.value_or(0), .note = "measured",
            .unverified = !busy.has_value()};
}

eo::SettledCpuRates rates(const EngineOptions& options, std::string identity,
                          const eo::CpuPlacement& placement, ProbeRecords records, float clamp, std::string& unsaved) {
    const auto path = cpu_rate_path(options);
    // Another number for each change of the kernels: a rate saved before it would misplace the
    // split between CPU and PCIe.
    std::string key = eo::cpu_rate_machine_key() + " | " + identity +
                      (records.front().refs ? "|kernels=5" : "|kernels=2") +
                      (options.a8_activations ? "|a8-team=" : "|a16-team=") +
                      std::to_string(placement.workers);
    for (auto mask : placement.cpus) { key += "," + std::to_string(mask); }
    const auto prior = path.empty() ? std::nullopt : eo::load_cpu_rate_reference(path, key);
    if (prior && options.cpu_rates_saved) {
        return {.experts = prior->experts, .columns = prior->columns,
                .note = "saved " + prior->when, .confirmed = prior, .kept = {.path = path, .key = key, .pool_key = {}}};
    }
    const int engines = eo::running_engine_count().load();
    // Each Nano reading already streams over 2 GiB. In saved mode
    // take consecutive readings on a cache miss. Explicit measure
    // retains the full settling interval between probes.
    std::function<void()> pause;
    if (options.cpu_rates_saved) { pause = [] {}; }
    auto result = eo::settle_cpu_rates([&] { return measure(records, placement, clamp, options.a8_activations); },
                                       pause, prior ? &*prior : nullptr);
    result.kept = {.path = path, .key = key, .pool_key = {}};
    if (!path.empty() && !eo::overlapped_engine(engines)) { unsaved = eo::save_cpu_rate_reference(path, key, result); }
    return result;
}

} // namespace

bool cpu_assist_requested(const EngineOptions& o) {
    // An all-PCIe control must not spin up a team or touch a sidecar.
    if (o.lossless || o.reference || o.purpose != EnginePurpose::Generation) { return false; }
    const auto& config = temporary_switches::offload();
    return config.link_share == Mode::kDivisor || config.link_share == Mode::kAuto ||
           (config.link_share == Mode::kFixed && config.link_share_fixed < 1.0);
}

std::uint64_t cpu_channel_bytes() {
    return Service::mapped_bytes(moe::kMistral5Shape, kJobs, true) + sizeof(std::uint32_t) + sizeof(PromptPrices);
}

std::filesystem::path cpu_rate_path(const EngineOptions& o) {
    if (!cpu_assist_requested(o) || o.expert_state_off || o.expert_state_path.empty()) { return {}; }
    auto path = o.expert_state_path;
    path += ".cpu-rates";
    return path;
}

void Program::start_expert_status() {
    if (expert_error_) { return; }
    expert_error_ = std::make_unique<PinnedHostBuffer>(sizeof(std::uint32_t));
    *static_cast<std::uint32_t*>(expert_error_->data()) = 0;
    void* error = nullptr;
    CUDA_CHECK(cudaHostGetDevicePointer(&error, expert_error_->data(), 0));
    for (auto& src : sources_) { src.error = static_cast<std::uint32_t*>(error); }
}

void Program::start_cpu_assist(const EngineOptions& options, const std::string& identity) {
    auto switches = temporary_switches::offload();
    if (switches.link_share == Mode::kDivisor) { switches.link_share = Mode::kAuto; }
    const auto placement = eo::cpu_placement(switches, kWorkers);
    const auto clamp = model_.config.relu2_clamp;
    std::vector<Service::Layer> layers;
    for (std::size_t i = 0; i < model_.layers.size(); ++i) {
        const auto& layer = model_.layers[i];
        if (layer.bank) {
            layers.push_back({.records = reinterpret_cast<const std::uint8_t*>(layer.bank->records),
                              .record_stride = layer.bank->record_stride, .refs = layer.bank->tall_refs,
                              .lora = model_.lora.experts ? model_.lora.experts->host(i) : nullptr});
        }
    }
    if (layers.empty() || layers.size() != sources_.size() || !placement.workers) {
        throw std::logic_error("invalid CPU expert service geometry");
    }
    const auto stride = layers.front().record_stride;
    const auto staging = plan_.staging.bind(backing_);
    std::vector<ProbeRecord> records;
    if (tier_) {
        for (std::uint32_t key = 0; key < tier_->keys(); ++key) {
            if (auto* p = tier_->record(key)) { records.push_back({p}); }
        }
    } else {
        for (const auto& layer : layers) {
            for (int e = 0; e < 512; ++e) {
                records.push_back({layer.records + e * stride,
                                   layer.refs ? layer.refs + e * std::size_t{moe::kMistral5Shape.hidden} : nullptr});
            }
        }
    }
    if (records.empty()) { throw std::runtime_error("no resident records for MXFP4 calibration"); }
    // A tier slot may be the last in its allocation. The full bank
    // is contiguous for at least the staging window.
    const auto link = measure_h2d_bytes_per_second(records.front().record, staging.data,
                                                   tier_ ? stride : staging.bytes, 3);
    std::string unsaved;
    const auto cpu = rates(options, identity, placement, records, clamp, unsaved);
    if (!unsaved.empty()) {
        expert_diagnostic(DiagnosticLevel::Warning, "Mistral 5 CPU rates not saved, the next start measures them again, " + unsaved);
    }
    const auto share = eo::link_share_256(switches, link, cpu.experts, static_cast<double>(stride));
    // The tier reads an expert that is not in RAM from the SSD first: its prompt calls stay on the GPU. So do those whose experts round
    // their inputs to MXFP8 (--a8-activations): sharing was measured with 16-bit experts. A prompt call that borrows
    // no workspace has the exact route's up to kResidentPromptColumns (plan_program).
    const bool rounded = std::any_of(model_.layers.begin(), model_.layers.end(), [](const auto& layer) { return layer.mxfp8_experts; });
    const int prompts = tier_ || rounded ? 0 : plan_.prompt_required ? plan_.shared_prompt_columns : kResidentPromptColumns;
    cpu_ = std::make_unique<Service>(std::move(layers), Service::Options{
        .workers = static_cast<int>(placement.workers), .max_jobs = kJobs, .max_columns = kMaxVerifyColumns,
        .pcie_share = share, .wide_from = prompts ? kMaxVerifyColumns + 1 : 0, .wide_jobs = prompts ? moe::kMaxCpuJobs : 0,
        .spin_iterations = kSpins, .cpus = placement.cpus, .activation = moe::ExpertActivation::kA16,
        .mxfp4 = true, .mxfp4_clamp = clamp, .shape = moe::kMistral5Shape, .experts = static_cast<int>(model_.config.moe.experts), .records = tier_.get()});
    cpu_->set_reference_rates(cpu.experts, cpu.columns, options.a8_activations ? moe::CpuArithmetic::A8 : moe::CpuArithmetic::Native);
    kept_cpu_rate_ = cpu.kept;
    if (prompts) {
        prompt_costs_ = std::make_unique<PinnedHostBuffer>(sizeof(PromptPrices));
        const auto costs = prompt_costs(static_cast<double>(stride), link, cpu.experts, cpu.columns);
        auto* prices = static_cast<moe::MissCostParams*>(prompt_costs_->data());
        prices[0] = prices[1] = prices[2] = prices[3] = costs;
        // A short call stages a sparse set of records and gets less overlap than
        // the bulk link probe. Charge the measured penalty only on the tested
        // tall A16 path when the team can stream at least twice the link rate.
        if (records.front().refs && options.dense_weights == DenseWeights::Dense8 &&
            options.kv_cache == KvCacheStorage::Int8Group64 && cpu.experts * stride >= 2 * link) {
            prices[1].pcie_expert_us *= 2;
            prices[2].pcie_expert_us *= 3;
            // On a single lane, calls through kResidentPromptColumns can keep more
            // work on the CPU instead of waiting for a small PCIe transfer.
            prices[3].pcie_expert_us *= plan_.lanes == 1 ? 8 : 3;
        }
        void* device = nullptr;
        CUDA_CHECK(cudaHostGetDevicePointer(&device, prompt_costs_->data(), 0));
        prompt_costs_device_ = static_cast<const moe::MissCostParams*>(device);
        cpu_prompt_columns_  = prompts;
        char line[200];
        std::snprintf(line, sizeof(line), "Mistral 5 prompt calls of up to %d tokens share missing experts with the CPU: "
                      "link estimates %.0f/%.0f/%.0f/%.0f us, CPU %.0f + %.1f us a column", prompts,
                      prices[3].pcie_expert_us, prices[2].pcie_expert_us, prices[1].pcie_expert_us, prices[0].pcie_expert_us,
                      costs.cpu_base_us, costs.cpu_per_col_us);
        expert_diagnostic(DiagnosticLevel::Debug, line);
    }
    char msg[320];
    std::snprintf(msg, sizeof(msg), "Mistral 5 CPU decode assist, %u workers, %.1f GB/s PCIe, %.0f experts/s, "
                  "%.0f columns/s, %d/256 link share, %s", placement.workers, link / 1.e9, cpu.experts,
                  cpu.columns, share, cpu.note.c_str());
    expert_diagnostic(DiagnosticLevel::Info, msg + cpu.readings_text());
}

const moe::MissCostParams* Program::prompt_prices(int columns) const {
    // Price the whole physical call, including other lanes sharing these copies.
    return prompt_costs_device_ + (columns <= kResidentPromptColumns ? 3 : columns <= 512 ? 2 : columns <= 1024 ? 1 : 0);
}

ops::MoeCpuChannel Program::prompt_channel(std::size_t bank, int columns, PromptExperts experts) const {
    auto channel        = cpu_->channel(static_cast<int>(bank));
    channel.max_columns = columns;
    channel.wide_from   = 1; // whatever its width: up to wide_jobs experts, the narrow decode cap does not apply
    channel.max_split_columns = experts == PromptExperts::Mixed ? moe::kMixedExactColumns : moe::kMaxCpuSplitColumns; // those with the CPU's sums
    return channel;
}

void Program::check_expert_status() const {
    const auto code = *static_cast<const std::uint32_t*>(expert_error_->data());
    if (code) {
        auto reason = cpu_ ? cpu_->failure() : std::string{};
        if (tier_) { reason += " " + tier_->failure(); }
        throw std::runtime_error("Mistral 5 expert service failure at bank " + std::to_string(code >> 16) +
                                 ", code " + std::to_string(code & 65535) + " " + reason);
    }
}

} // namespace infernix::models::mistral5
