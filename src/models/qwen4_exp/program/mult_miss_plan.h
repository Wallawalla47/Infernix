#pragma once

// Lightweight Program-owned cost parameters for the fused multiplicity miss planner
// (INFERNIX_TMP_MULT_MISS_PLAN; ops/expert_miss_plan.h). Holds one 64-byte pinned mapped
// MissCostParams line (so between-round updates from CpuMissService::speed_ratio() require no
// CUDA graph re-capture), with zero VRAM allocation and zero background host threads.

#include "infernix/ops/expert_miss_plan.h"
#include "runtime/expert_offload/mult_miss_controller.h"

namespace infernix::models::qwen4_exp {

class MultMissPlanBuffers {
public:
    MultMissPlanBuffers(ops::offloaded_moe::MissCostParams initial, bool reproducible);
    ~MultMissPlanBuffers();

    MultMissPlanBuffers(const MultMissPlanBuffers&)            = delete;
    MultMissPlanBuffers& operator=(const MultMissPlanBuffers&) = delete;

    // Pinned mapped 64-byte MissCostParams read by cpu_plan_body inside the captured graph.
    [[nodiscard]] const ops::offloaded_moe::MissCostParams* cost_params() const noexcept { return params_; }
    [[nodiscard]] ops::offloaded_moe::MissCostParams* cost_params() noexcept { return params_; }
    [[nodiscard]] runtime::expert_offload::LayerSkewController& skew() noexcept { return skew_; }

    // Adjusts pcie_expert_us between rounds from CpuMissService::speed_ratio() (no-op under --reproducible).
    void update_from_cpu_speed(double speed_ratio) { skew_.update_from_cpu_speed_ratio(speed_ratio, params_); }

private:
    ops::offloaded_moe::MissCostParams* params_ = nullptr;
    runtime::expert_offload::LayerSkewController skew_;
};

} // namespace infernix::models::qwen4_exp
