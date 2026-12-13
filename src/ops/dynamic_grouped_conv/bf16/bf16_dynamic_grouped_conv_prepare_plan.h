#pragma once

#include "core/weight.h"
#include "core/arena.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace infernix::ops::detail {

// Which route a call takes: the plan's (the Op's), or the fused kernel's or the split route's at any shape (the Op
// test qualifies both everywhere; the prepare bench times either).
enum class DynamicConvPrepareChoice : std::uint8_t { Plan, Fused, Split };

std::size_t bf16_dynamic_grouped_conv_prepare_workspace_capacity_bytes(DynamicConvPrepareChoice choice,
                                                                       std::int32_t hidden,
                                                                       std::int32_t min_width,
                                                                       std::int32_t max_width,
                                                                       std::int32_t min_batch_size,
                                                                       std::int32_t max_batch_size);

void bf16_dynamic_grouped_conv_prepare_dispatch(DynamicConvPrepareChoice choice, const Tensor& residual,
                                                const Tensor& norm_weight, float eps, const Tensor& base_kernel,
                                                const Weight& kernel_projection_weight, Tensor& prepared,
                                                Tensor& finish_delta, WorkspaceArena& workspace,
                                                cudaStream_t stream);

} // namespace infernix::ops::detail
