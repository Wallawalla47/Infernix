#pragma once

// The host side of the fused multiplicity miss planner: hardware cost calibration from measured
// link bandwidth and settled CPU rates, and between-round closed-loop cost updates into pinned
// mapped memory (without graph re-capture).

#include "infernix/ops/expert_miss_plan.h"

#include <cstdint>

namespace infernix::runtime::expert_offload {

// Derives startup MissCostParams from the measured host-to-device link bandwidth, settled CPU
// expert rates (1-column experts/s and 8-column expert-columns/s), record byte size, and channel
// caps. Any non-positive measurement falls back to Flash-Next RTX 5090 design estimates.
[[nodiscard]] ops::offloaded_moe::MissCostParams calibrate_mult_cost_params(
    std::uint64_t record_bytes, double link_bytes_per_second, double cpu_expert_rate, double cpu_column_rate,
    std::uint16_t max_cpu_jobs, std::uint16_t max_cpu_job_columns) noexcept;

// Adjusts the planner's PCIe cost rate between rounds so the greedy split stays balanced without
// graph re-capture. Frozen at the startup calibration under --reproducible.
class LayerSkewController {
public:
    LayerSkewController(ops::offloaded_moe::MissCostParams initial, bool reproducible)
        : base_(initial), live_(initial), reproducible_(reproducible) {}

    // Zero-overhead feedback from CpuMissService::speed_ratio() (observed / reference CPU speed):
    // when the CPU runs slower than calibrated (< 1.0), lowers pcie_expert_us so GPU staging
    // absorbs more pinned misses; when faster (> 1.0), raises pcie_expert_us.
    void update_from_cpu_speed_ratio(double speed_ratio, ops::offloaded_moe::MissCostParams* h_mapped_params);

private:
    ops::offloaded_moe::MissCostParams base_;
    ops::offloaded_moe::MissCostParams live_;
    float scale_        = 1.0f;
    bool reproducible_ = false;
};

} // namespace infernix::runtime::expert_offload
