#pragma once

// The multiplicity miss planner's cost parameters (ops/expert_miss_plan.h; ProgramImpl::mult_miss_plan) as the Program keeps
// them: a decode or verification round takes them up with its inputs (IoLayout::costs), so a captured graph follows them and
// the planner reads device memory.

#include "infernix/ops/expert_miss_plan.h"
#include "runtime/expert_offload/mult_miss_controller.h"

namespace infernix::models::qwen4 {

class MissCosts {
public:
    MissCosts(ops::offloaded_moe::MissCostParams initial, bool reproducible) : costs_(initial), skew_(initial, reproducible) {}

    [[nodiscard]] const ops::offloaded_moe::MissCostParams& costs() const noexcept { return costs_; }

    // Adjusts pcie_expert_us between rounds from CpuMissService::time_ratio() (no-op under --reproducible).
    void update_from_cpu_time(double time_ratio) { skew_.update_from_cpu_time_ratio(time_ratio, &costs_); }

private:
    ops::offloaded_moe::MissCostParams costs_;
    runtime::expert_offload::LayerSkewController skew_;
};

} // namespace infernix::models::qwen4
