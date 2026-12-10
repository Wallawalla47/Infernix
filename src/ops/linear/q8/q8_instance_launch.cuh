#pragma once
#include "ops/linear/q8/q8_instances.cuh"
#include "ops/linear/q8/q8_sliced_k_launch.cuh"

namespace infernix::ops::detail {
template <class Geometry, int Capacity, class Schedule>
void launch_q8_a16_sliced(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    using Instance = typename Schedule::template with_problem<Geometry::kInputRows, Capacity>;
    launch_q8_a16_sliced_k_mma<Instance>(
        q8_linear_operands(x, weight),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), Geometry::kOutputRows},
        LinearIdentityEpilogue{}, stream, {}, pdl::Dependency::Programmatic);
}

// The adapter instance of a sliced-K schedule (include/infernix/ops/lora.h): the same schedule and reduction with the
// term in warp 0's epilogue before the BF16 rounding, under a register cap that holds the term's operands. Capacity 0:
// the schedule's own token capacity (a launch that slices wider calls).
template <class Geometry, int Capacity, class Schedule>
void launch_q8_a16_sliced_lora(const Tensor& x, const Weight& weight, Tensor& out, const LoraAddend& lora,
                               cudaStream_t stream) {
    with_lora_adapter_epilogue(lora, LinearIdentityEpilogue{}, [&](auto epilogue) {
        using Adapted = typename Schedule::template with_min_blocks<
            lora_launch_min_blocks<decltype(epilogue)>(Schedule::kThreads, Schedule::kMinBlocksPerSm)>;
        if constexpr (Capacity == 0) {
            launch_q8_a16_sliced_k_mma<Adapted>(
                q8_linear_operands(x, weight),
                LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), Geometry::kOutputRows}, epilogue, stream, {},
                pdl::Dependency::Programmatic);
        } else {
            launch_q8_a16_sliced_k_mma<typename Adapted::template with_problem<Geometry::kInputRows, Capacity>>(
                q8_linear_operands(x, weight),
                LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), Geometry::kOutputRows}, epilogue, stream, {},
                pdl::Dependency::Programmatic);
        }
    });
}

// The same with an FP32 or BF16 output by out's dtype: a vocabulary head, whose logits are FP32.
template <class Geometry, int Capacity, class Schedule>
void launch_q8_a16_sliced_logits(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    using Instance = typename Schedule::template with_problem<Geometry::kInputRows, Capacity>;
    with_linear_output(out, Geometry::kOutputRows, [&](auto output) {
        launch_q8_a16_sliced_k_mma<Instance>(q8_linear_operands(x, weight), output, LinearIdentityEpilogue{}, stream,
                                             {}, pdl::Dependency::Programmatic);
    });
}
} // namespace infernix::ops::detail
