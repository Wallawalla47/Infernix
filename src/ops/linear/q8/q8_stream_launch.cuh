#pragma once
#include "core/device.h"
#include "ops/common/math.h"
#include "ops/common/token_slices.h"
#include "ops/linear/q8/q8_a16_stream.cuh"
#include "ops/linear/q8/q8_operands.h"

#include <stdexcept>

namespace infernix::ops::detail {

// One launch per grid.y-sized token slice; each CTA covers up to kMaxCols columns.
template <class Schedule, class Output, class Epilogue>
void launch_q8_a16_stream(const Q8LinearOperands& operands, Output output, Epilogue epilogue,
                          cudaStream_t stream) {
    validate_q8_operands(operands);
    if (operands.k != Schedule::kK)
        throw std::invalid_argument("Q8 register-streamed route requires its static K");
    for_each_token_slice(operands.tokens, Schedule::kMaxCols, [&](int offset, int count) {
        const dim3 grid(div_up(operands.rows, Schedule::kBlockRows), div_up(count, Schedule::kMaxCols));
        const auto* x = operands.x + static_cast<std::int64_t>(offset) * operands.k;
        const auto launch = [&]<bool FullRows>() {
            constexpr auto kernel = q8_a16_stream_kernel<Schedule, FullRows, Output, Epilogue>;
            const int shared      = prepare_dynamic_shared<Schedule::kSharedBytes, kernel>();
            CUDA_CHECK(pdl::launch_consumer({grid, dim3(Schedule::kThreads), static_cast<std::size_t>(shared), stream},
                                            kernel, x, operands.codes, operands.scales, output, epilogue,
                                            operands.rows, operands.padded_k, count, offset));
        };
        if (operands.rows % Schedule::kBlockRows == 0)
            launch.template operator()<true>();
        else
            launch.template operator()<false>();
    });
}

template <class Schedule>
void launch_q8_a16_stream_linear(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    launch_q8_a16_stream<Schedule>(q8_linear_operands(x, weight),
                                   LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]},
                                   LinearIdentityEpilogue{}, stream);
}

// The adapter instance of launch_q8_a16_stream_linear (a Q8LoraLaunch): the same arithmetic, the term added last.
template <class Schedule>
void launch_q8_a16_stream_lora(const Tensor& x, const Weight& weight, Tensor& out, const LoraAddend& lora,
                               cudaStream_t stream) {
    with_lora_adapter_epilogue(lora, LinearIdentityEpilogue{}, [&](auto epilogue) {
        launch_q8_a16_stream<Schedule>(q8_linear_operands(x, weight),
                                       LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]}, epilogue,
                                       stream);
    });
}

} // namespace infernix::ops::detail
