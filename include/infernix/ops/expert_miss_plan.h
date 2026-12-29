#pragma once

// The cost parameters of the multiplicity miss planner (PR #97; Qwen3.8-Flash-Next's mult_miss_plan). The planner
// runs inside `cpu_plan_body` (ops/offloaded_sparse_moe/cuda/moe_layer.cu): fused inside `route_dispatch_plan_kernel`
// up to `kRouteDispatchColumns` (32 columns, no extra kernel launch) and in `cpu_plan_kernel` for wider decode and
// verification calls, with no host round trip and no VRAM scratch.
//   - Misses outside pinned RAM (an unpinned record or an SSD-only one; `MoeExpertSource::host_table` null) go to
//     the CPU first, up to `max_forced_cpu_jobs` (the divisor plan's cap, for which the SSD tier's ring is sized),
//     which reads them through the tier (HostExpertTier::demand); the fetch channel takes the rest, as in the
//     divisor plan.
//   - Pinned RAM misses of at most max_job_columns columns are split between GPU direct PCIe staging
//     (`stage_kernel`) and the CPU (`CpuMissService`) by a cut on column multiplicity, as the divisor plan's (the
//     narrowest go to the CPU), at the point the cost model below balances: the CPU takes the narrowest up to its
//     job cap, then the widest of those move back to the GPU while that does not lengthen max(GPU time, CPU time).
//     The CPU's jobs are ordered widest first.

#include <cstdint>

namespace infernix::ops::offloaded_moe {

// The cost rates the planner (`cpu_plan_body`) reads at a fixed address. Initialized from the engine's startup link probe
// (times the link factor, runtime/expert_offload/mult_miss_controller.h) and settled CPU rates; between rounds (off
// --reproducible), `pcie_expert_us` is scaled from `CpuMissService::time_ratio()`. Keep them in device memory: every layer's
// plan reads them, and a read over the link waits behind the expert copies there (Flash-Next: up to 15 us a layer).
struct alignas(64) MissCostParams {
    float         pcie_expert_us;         // link cost of one staged expert record
    float         gpu_mma_per_col_us;     // marginal GPU compute per routed column
    float         cpu_base_us;            // CPU read + dispatch overhead for one expert
    float         cpu_per_col_us;         // marginal CPU compute per routed column
    std::uint16_t max_cpu_jobs;           // 0: channel's cap; else upper bound on CPU jobs
    std::uint16_t max_cpu_job_columns;    // 0: channel's max_job_columns (<= 8)
    std::uint16_t max_forced_cpu_jobs;    // 0: the job cap; else the cap of the misses outside pinned RAM
    // 1: a record copied ahead of its layer (MoeExpertSource::prefetched) counts as one of the link's: a call that copies ahead has
    // as many of the next layer's on the link while this layer computes. 0: such records cost nothing.
    std::uint16_t copied_ahead_cost;
};
static_assert(sizeof(MissCostParams) == 64);

} // namespace infernix::ops::offloaded_moe
