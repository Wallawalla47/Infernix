#pragma once

// The host side of the fused multiplicity miss planner: hardware cost calibration from measured
// link bandwidth and settled CPU rates, and between-round closed-loop cost updates into pinned
// mapped memory (without graph re-capture).

#include "infernix/ops/expert_miss_plan.h"

#include <cstdint>

namespace infernix::runtime::expert_offload {

// The planner's link cost of a staged expert is its record's bulk host-to-device time times this factor of the
// measured link rate: a staged miss costs the round more than its copy alone, the more so the slower the link. Fitted
// where measured (QAD Dense8, DFlash2, RTX 5090): 1.0 at PCIe 5.0 x16 (47.9 GB/s, PR #97's runs, where the planner at
// 1.0 decoded ahead of the divisor plan) and kMultLinkFactorX8 at PCIe 5.0 x8 (27.6 GB/s, the 2026-12-04 scan);
// log-linear in the rate between them and continued below (PCIe 4.0 x8, about 13.8 GB/s, takes the extrapolation:
// unmeasured); an unknown rate takes the x8 factor. Above the x16 anchor the factor is rate / kMultLinkX16, so the
// link cost holds at the anchor's (record bytes over 47.9 GB/s): decode misses are staged by the SMs (stage_kernel),
// not by the copy engine the probe times, and a faster probe reading (57.9 GB/s on one PCIe 5.0 x16 host, issue #114)
// priced them below their staging time; a link priced too cheaply cost up to 23 % decode, one priced too dearly ~1 %.
inline constexpr double kMultLinkX16         = 47.9e9;
inline constexpr double kMultLinkX8          = 27.6e9;
inline constexpr double kMultLinkFactorX8    = 2.0;
inline constexpr double kMultLinkFactorMax   = 6.0;
[[nodiscard]] double mult_link_factor(double link_bytes_per_second) noexcept;

// Derives startup MissCostParams from the measured host-to-device link bandwidth (the record's copy time times
// `link_factor`, normally mult_link_factor of the rate), settled CPU expert rates (1-column experts/s and 8-column
// expert-columns/s), record byte size, and channel caps. Any non-positive measurement falls back to Flash-Next
// RTX 5090 design estimates.
[[nodiscard]] ops::offloaded_moe::MissCostParams calibrate_mult_cost_params(
    std::uint64_t record_bytes, double link_bytes_per_second, double link_factor, double cpu_expert_rate,
    double cpu_column_rate, std::uint16_t max_cpu_jobs, std::uint16_t max_cpu_job_columns) noexcept;

// Adjusts the planner's PCIe cost rate between rounds so the greedy split stays balanced without
// graph re-capture. Frozen at the startup calibration under --reproducible.
class LayerSkewController {
public:
    LayerSkewController(ops::offloaded_moe::MissCostParams initial, bool reproducible)
        : base_(initial), live_(initial), reproducible_(reproducible) {}

    // Zero-overhead feedback from CpuMissService::time_ratio() (CpuSpeed: the team's observed time over the time its
    // reference rates predict). A team slower than calibrated (time ratio above 1) lowers pcie_expert_us by that
    // factor, so GPU staging absorbs more pinned misses; a faster one (below 1, or a startup reading that came out low)
    // raises it. The link price follows the team's speed, the inverse of the time ratio, within [0.55, 1.80] of its
    // startup value.
    void update_from_cpu_time_ratio(double time_ratio, ops::offloaded_moe::MissCostParams* h_mapped_params);

private:
    ops::offloaded_moe::MissCostParams base_;
    ops::offloaded_moe::MissCostParams live_;
    float scale_        = 1.0f;
    bool reproducible_ = false;
};

} // namespace infernix::runtime::expert_offload
