#pragma once

// Parameters and tier metadata for the fused multiplicity-aware miss planner
// (INFERNIX_TMP_MULT_MISS_PLAN). The planner runs inside `cpu_plan_body`
// (ops/offloaded_sparse_moe/cuda/moe_layer.cu) — fused inside `route_dispatch_plan_kernel` up to
// `kRouteDispatchColumns` (32 columns, zero extra kernel launches) and in `cpu_plan_kernel` for
// wider decode/verification calls — with zero host round-trips and zero separate VRAM scratch:
//   - Live VRAM residency comes directly from `MoeExpertSource::frames`.
//   - Live pinned RAM residency comes directly from `MoeExpertSource::host_table` (or every
//     non-resident expert in full mode).
//   - `ExpertTierEntry` (`MoeExpertSource::plan_tiers`, tier mode only) distinguishes pageable
//     unpinned RAM (`kHostUnpinned`, forced CPU and resolved on-host by CpuMissService) from
//     SSD-only experts (`kSsdTier`, DirectReadQueue fetch channel).
//   - Pinned RAM misses are split between GPU direct PCIe staging (`stage_kernel`, keeping split
//     gate/up+down overlap, CSF expansion, and free VRAM landing-frame promotions) and CPU
//     (`CpuMissService`) in descending column multiplicity order via a greedy cost-equalizing rule.

#include <cstdint>

namespace infernix::ops::offloaded_moe {

inline constexpr int kPlanExpertsPerLayer = 512;

enum class ExpertTier : std::uint8_t {
    kVramLfru     = 0, // resident in the VRAM LFRU cache
    kVramStaging  = 1, // staged in a lookahead ring (reserved)
    kHostPinned   = 2, // page-locked RAM: eligible for GPU PCIe staging or CPU
    kHostUnpinned = 3, // pageable RAM (WDDM overflow): CPU-only, resolved locally on host
    kSsdTier      = 4, // no RAM copy: DirectReadQueue fetch path
};

// Per-(layer, expert) placement entry in device memory ([layers][experts]).
struct alignas(4) ExpertTierEntry {
    std::uint16_t slot_id; // tier-local slot index, or 0xFFFF
    std::uint8_t  tier;    // static_cast<uint8_t>(ExpertTier)
    std::uint8_t  reserved;
};
static_assert(sizeof(ExpertTierEntry) == 4);

// Pinned mapped cost rates read by the fused multiplicity planner (`cpu_plan_body`). Initialized
// from the engine's startup link probe and settled CPU rates; between rounds (off --reproducible),
// `pcie_expert_us` is atomically scaled from `CpuMissService::speed_ratio()` without graph
// re-capture.
struct alignas(64) MissCostParams {
    float         pcie_expert_us;         // H2D time of one expert record over PCIe
    float         gpu_mma_per_col_us;     // marginal GPU compute per routed column
    float         cpu_base_us;            // CPU read + dispatch overhead for one expert
    float         cpu_per_col_us;         // marginal CPU compute per routed column
    std::uint16_t max_pcie_staged_slots;  // cap on GPU-staged pinned misses (0: uncapped)
    std::uint16_t max_cpu_jobs;           // 0: channel's cap; else upper bound on CPU jobs
    std::uint16_t max_cpu_job_columns;    // 0: channel's max_job_columns (<= 8)
    std::uint16_t pad;
};
static_assert(sizeof(MissCostParams) == 64);

} // namespace infernix::ops::offloaded_moe
