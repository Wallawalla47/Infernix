#pragma once

// How the expert offload stack applies its placement switches (core/temporary_switches.h,
// temporary_switches::offload(): INFERNIX_TMP_LINK_SHARE, _CPU_PLACEMENT, _STAGING_SLOTS), the plain
// decode divisor, the CPU team's settled rates and the engine thread's isolation to Qwen3.8-Flash-Next's
// Program and ExpertOffload, which serves Qwen3.5's offloaded Programs. Placement only: every output bit is
// unchanged.

#include "core/temporary_switches.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace infernix::runtime::expert_offload {

using temporary_switches::OffloadSwitches;

// The link's share of a decode call's host-memory misses in 256ths (MoeCpuChannel::pcie_share; 0:
// the divisor rule), from the measured link (bytes/s), the CPU team's experts/s and the record bytes.
[[nodiscard]] std::int32_t link_share_256(const OffloadSwitches& switches, double link_bytes_per_second,
                                          double cpu_expert_rate, double record_bytes) noexcept;

// ExpertOffload's decode split without INFERNIX_TMP_LINK_SHARE (the Qwen3.5-122B-A10B's offloaded experts): the
// link's share of a decode call's host-memory misses in 256ths, 256 / (1 + kDecodeLinkWeight C t), with C the CPU
// team's experts/s and t a record's seconds on the link (the two legs' balance); the stage keeps (M share) >> 8 of
// a call's M misses. Fitted on Ornith-1.5-122B (RTX 5090 at PCIe 5.0 x8, i9-13900K, 2026-10-30, design §11.4):
// real code continued greedily with MTP auto decoded fastest at 64/256 (C t 2.06) after 1,536, 8,192 and 32,768
// context tokens, 8.0-12.7 % faster than the divisor rule's 1/3 (M / 3), level with 43/256, 7-8 % slower at
// 107/256. Flash-Next's Program takes it for NVFP4 W4A16 banks (FP4-Local 67/256: struct +6.3 %, short context
// +5.4 %, after 16K +0.1 %, 2026-10-30) and keeps its divisor rule for the others; calls of eight columns or more of
// every NVFP4 bank keep 51/256 there (its wide_link_share, 2026-11-02).
inline constexpr double kDecodeLinkWeight = 1.46;
[[nodiscard]] inline std::int32_t decode_link_share_256(double link_bytes_per_second, double cpu_expert_rate,
                                                        double record_bytes) noexcept {
    if (!(link_bytes_per_second > 0.0) || !(cpu_expert_rate > 0.0) || !(record_bytes > 0.0)) { return 0; }
    const double ct = cpu_expert_rate * record_bytes / link_bytes_per_second;
    return static_cast<std::int32_t>(std::clamp<long>(std::lround(256.0 / (1.0 + kDecodeLinkWeight * ct)), 1, 256));
}

// Plain decode's one-column divisor at `position` context tokens: 1 below kPlainDivisorContext, 2 from
// there (Flash-Next §19.3.12, measured on the GGUF IQ3_S import; NVFP4 banks keep their rate-based split,
// which measured 7-27 % faster than this divisor, 2026-10-28).
inline constexpr std::int32_t kPlainDivisorContext = 1536;
[[nodiscard]] constexpr std::int32_t plain_divisor(std::int32_t position) noexcept {
    return position >= kPlainDivisorContext ? 2 : 1;
}

// The logical CPUs a default team leaves to the engine's spinning round thread, the CUDA runtime and
// the OS. With the process held to 16 logical CPUs (one per core) of the i9-13900K, the GSQ-RCO IQ3_S
// with DFlash2 decoded at 61-87 tok/s with 16 GGUF workers, 189-217 with 8, and 268 with 16 on all 32
// CPUs (2026-10-30); a 16-vCPU VM decoded at 8.6-10.6 with 16 and 184-240 with 4-12 (GitHub issue #48).
inline constexpr std::uint32_t kReservedCpus = 4;

// The default team size: `configured` workers, at most `logical_cpus` - kReservedCpus and at least one
// (`logical_cpus` 0: unknown, `configured`; `configured` 0 keeps the team off).
[[nodiscard]] constexpr std::uint32_t default_workers(std::uint32_t configured, std::uint32_t logical_cpus) noexcept {
    if (configured == 0 || logical_cpus == 0) { return configured; }
    const std::uint32_t room = logical_cpus > kReservedCpus ? logical_cpus - kReservedCpus : 1U;
    return configured < room ? configured : room;
}

// The CPUs a default team is sized for: the logical CPUs the process may run on, or the CPU time it may use where a limit
// holds it to less (core/cpu_topology.h process_cpu_limit; 0: none). Under a limit the workers and the threads they leave
// kReservedCpus to spin just as long: more of them than the limit has CPUs would use it up part-way through each period,
// and the kernel would stop the round thread with them until the next.
[[nodiscard]] constexpr std::uint32_t team_cpus(std::uint32_t logical_cpus, std::uint32_t cpu_limit) noexcept {
    return cpu_limit != 0 && (logical_cpus == 0 || cpu_limit < logical_cpus) ? cpu_limit : logical_cpus;
}

// Where the CPU expert team and the engine thread run.
struct CpuPlacement {
    std::uint32_t workers = 0;          // the team's worker count
    std::vector<std::uint64_t> cpus;    // per worker its logical CPUs (empty: every worker unpinned)
    std::uint64_t engine  = 0;          // the engine thread's logical CPUs (0: unpinned)
    std::string text;                   // the startup line ("" with the default placement)
    // Log `text` at Info, not Debug: a switch set the team (an A/B arm shows it), or the host cut
    // the default team (default_workers below the configured count).
    bool announce = false;
};
// The placement of a team of `configured` workers under the switches (by default unpinned; without
// INFERNIX_TMP_CPU_PLACEMENT's count, default_workers of the process's team_cpus). With
// `engine_isolate` (the Qwen3.5-122B's offloaded route: OffloadOptions::engine_isolate) the engine
// thread takes the last core of the fastest class (both its logical CPUs), which no worker may use.
[[nodiscard]] CpuPlacement cpu_placement(const OffloadSwitches& switches, std::uint32_t configured,
                                         bool engine_isolate = false);
// Pins the calling thread (the engine's round thread) to `cpus` (CpuPlacement::engine; 0: unpinned).
void place_engine_thread(std::uint64_t cpus) noexcept;

// One reading of the CPU expert team's rates: experts/s on one-column jobs (decode's misses), expert columns/s on
// the narrow route's widest jobs (the prefill split's per-column cost), and how it was taken.
struct CpuRateReading {
    double experts    = 0.0;
    double columns    = 0.0;
    double busy_share = -1.0; // other processes' CPU share when they kept the CPU busy through it, else < 0
    std::string note;         // how it was taken (the startup report's parenthesis)
    // The host's CPU load could not be measured through it (a failed counter read, host_load.h): neither a quiet
    // reading nor one with a known busy share, so it never counts as quiet. busy_share is then 0.
    bool unverified = false;
};
// A settled reading an earlier start of the same machine and configuration took (load_cpu_rate_reference): it lets a
// start whose own readings agree with it end without the settling pause. The session always takes its own readings.
// The CPU expert kernels' version, part of the key of every saved rate: raise it with a change that makes them faster or slower, or
// starts go on splitting the work by the old speed (1: 27 December 2026; keys without one are older).
inline constexpr int kCpuKernels = 1;

struct CpuRateReference {
    double experts = 0.0;
    double columns = 0.0;
    std::string when; // its date (YYYY-MM-DD), for the startup report
};

// Where a start's rates are kept for later ones: a line of a file beside the saved expert state (load_cpu_rate_reference)
// and, in a process that starts Engines one after another, the EngineHost's pool.
struct KeptCpuRate {
    std::filesystem::path path; // empty: nowhere
    std::string key;
    std::string pool_key;
};

// The rates the decode miss split and the prefill CPU split take for the session.
struct SettledCpuRates {
    double experts = 0.0; // the best of the readings
    double columns = 0.0;
    // The best of the quiet, verified readings only (0: none): what a reference records (save_cpu_rate_reference).
    // A busy reading never stands for the machine's quiet rate, even when it beat the quiet ones (DR-467); the
    // session still takes the best of all readings above.
    double quiet_experts = 0.0;
    double quiet_columns = 0.0;
    std::vector<double> readings; // each reading's experts/s in order (none: no expert record in RAM, the
                                  // reference rates stand)
    double busy_share = -1.0;     // the last reading's when every reading was busy (the startup warns), else < 0
    bool unverified   = false;    // no reading was quiet and the last one's CPU load could not be measured
    std::string note;             // the last reading's
    // The readings ended early because their best agreed with this reference (settle_cpu_rates); a start that
    // settled in full records its own rates as the next reference instead (never this one, which would ratchet).
    std::optional<CpuRateReference> confirmed;
    KeptCpuRate kept;
    // The startup report's account of the readings: "; the best of 2 readings (9377, 18942 experts/s)", or "".
    [[nodiscard]] std::string readings_text() const {
        if (readings.size() < 2) { return {}; }
        std::string text = "; the best of " + std::to_string(readings.size()) + " readings (";
        for (std::size_t i = 0; i < readings.size(); ++i) {
            text += (i > 0 ? ", " : "") + std::to_string(std::lround(readings[i]));
        }
        text += " experts/s)";
        if (confirmed) {
            text += ", confirmed against " + std::to_string(std::lround(confirmed->experts)) + " from " + confirmed->when;
        }
        return text;
    }
};
// Right after the expert banks' load or the SSD tier's fill (tens of GiB of direct reads), or while the OS clears
// memory another process freed, memory is slow for some seconds, and a low reading keeps too many decode misses on
// the link for the whole session: Flash-Next's Dense8 read 9,377 experts/s right after its tier's fill and 18,942
// 5 s later (decode -26 %, 2026-10-27); the Qwen3.5-122B read 4,923-6,027 against 9,515-12,805 settled (decode -24
// to -40 %, 2026-10-30). So the rates are read again kRateSettle after the first reading, and again while a reading
// still beats the best experts/s by more than kRateSettleRise, at most kRateSettleReadings readings; the best of each
// rate stands. Memory can stay slow past one pause: a Flash-Next start read 11,465 then 12,213 experts/s (2026-12-13),
// where its settled rate was about 20,700, and a rule that stopped below a 10 % gain kept that for the session
// (decode -9.9 %). A rise of more than 3 % is still recovery; settled readings of one start lie within about 3 %. `read` takes one reading (nullopt without expert records in RAM); `pause` waits between readings
// (empty: kRateSettle).
//
// With a `reference` (a settled reading of an earlier start of this machine and configuration), two readings are taken
// back to back first: the first draws the CPU and memory out of their idle states, as the link probe's spinning SMs
// draw the link out of its. When the better lies within kRateSettleGain of the reference either way, the rates have
// settled and the pause is skipped (~4 s of a start; 15 of 17 Flash-Next starts of 2026-11-16/17 read within 7 % of
// their best at once). Below it (memory still slow after the bulk reads: 10,707 and 11,249 against ~20,000 experts/s in
// two of those starts) or above it (a changed machine), the readings settle as without a reference, the pause first.
// The session takes this start's best readings either way, never the reference.
inline constexpr std::chrono::seconds kRateSettle{4};
inline constexpr int kRateSettleReadings = 5;
inline constexpr double kRateSettleGain  = 0.10; // the band within which the readings agree with a reference
inline constexpr double kRateSettleRise  = 0.03; // a reading still recovering: beats the best by more than this
[[nodiscard]] inline SettledCpuRates settle_cpu_rates(const std::function<std::optional<CpuRateReading>()>& read,
                                                      const std::function<void()>& pause = {},
                                                      const CpuRateReference* reference = nullptr) {
    SettledCpuRates out;
    bool quiet = false; // some reading was taken on a quiet, verified CPU
    // One reading: false when there is none; `improved` when it beats the best experts/s, or the best columns/s, by
    // more than the rise (the two rates settle independently, DR-262).
    const auto take = [&](bool& improved) {
        const std::optional<CpuRateReading> reading = read();
        if (!reading) { return false; }
        improved = reading->experts > out.experts * (1.0 + kRateSettleRise) ||
                   reading->columns > out.columns * (1.0 + kRateSettleRise);
        out.experts    = std::max(out.experts, reading->experts);
        out.columns    = std::max(out.columns, reading->columns);
        const bool quiet_reading = reading->busy_share < 0.0 && !reading->unverified;
        if (quiet_reading) {
            out.quiet_experts = std::max(out.quiet_experts, reading->experts);
            out.quiet_columns = std::max(out.quiet_columns, reading->columns);
        }
        quiet          = quiet || quiet_reading;
        out.note       = reading->note;
        out.busy_share = quiet ? -1.0 : (reading->unverified ? 0.0 : reading->busy_share);
        out.unverified = !quiet && reading->unverified;
        out.readings.push_back(reading->experts);
        return true;
    };
    const auto wait = [&] {
        if (pause) {
            pause();
        } else {
            std::this_thread::sleep_for(kRateSettle);
        }
    };
    std::size_t limit = kRateSettleReadings;
    if (reference != nullptr && reference->experts > 0.0) {
        bool improved = false;
        if (!take(improved)) { return out; }
        (void)take(improved);
        const double low = reference->experts / (1.0 + kRateSettleGain), high = reference->experts * (1.0 + kRateSettleGain);
        // The columns/s rate the session consumes must agree with the saved one as well (DR-262).
        const bool columns_agree = !(reference->columns > 0.0) || (out.columns >= reference->columns / (1.0 + kRateSettleGain) &&
                                                                    out.columns <= reference->columns * (1.0 + kRateSettleGain));
        if (out.experts >= low && out.experts <= high && columns_agree) {
            out.confirmed = *reference;
            return out;
        }
        limit = out.readings.size() + kRateSettleReadings - 1; // the pair stands for the first reading
    } else {
        bool improved = false;
        if (!take(improved)) { return out; }
    }
    while (out.readings.size() < limit) {
        wait();
        bool improved = false;
        if (!take(improved) || !improved) { break; }
    }
    return out;
}

// The reference a settled start left for `key` (the machine and the configuration its rates depend on) in `path`
// (beside the saved expert state); nothing when there is none, or for another key. Read errors read as none.
[[nodiscard]] std::optional<CpuRateReference> load_cpu_rate_reference(const std::filesystem::path& path, const std::string& key);
// Records `rates` as `key`'s reference in `path` (the other keys' lines kept), dated today. Only a full, quiet settle
// may write one (SettledCpuRates::confirmed empty, busy_share < 0). Returns why it could not be written, empty when it was
// or when there is nothing to record: the next start then settles in full.
std::string save_cpu_rate_reference(const std::filesystem::path& path, const std::string& key, const SettledCpuRates& rates);
// Takes `key`'s line out of `path`, so that the next start measures again. Returns why it could not, else nothing.
std::string forget_cpu_rate_reference(const std::filesystem::path& path, const std::string& key);
// Whether the run says that the rate it started from was read while memory was slow (IC-D354): a start right after the experts'
// load took two equal readings of half the machine's speed, and every later start believed them. `ratio`: the team's time over
// what the rate predicts, over a whole horizon of work (CpuSpeed::whole_ratio). With right rates it lies between 0.85 and 1.01
// (Flash-Next, 72 requests of 2026-12-26), with that one it lay between 0.43 and 0.50. A team that is slower than its rate
// says nothing: other programs take the CPU.
inline constexpr double kDoubtedCpuRate = 0.6;
[[nodiscard]] constexpr bool cpu_rate_doubted(double ratio) noexcept { return ratio > 0.0 && ratio < kDoubtedCpuRate; }
// The machine part of a reference key: the CPU's brand string, its logical CPUs and the RAM's size in GiB.
[[nodiscard]] std::string cpu_rate_machine_key();

} // namespace infernix::runtime::expert_offload
