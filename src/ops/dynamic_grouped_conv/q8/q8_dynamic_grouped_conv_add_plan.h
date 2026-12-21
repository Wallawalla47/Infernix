#pragma once

#include "core/weight.h"
#include "core/arena.h"
#include "core/tensor.h"
#include "infernix/ops/linear.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace infernix::ops::detail {

// (H, C) whose projection may be an NVFP4 parent (Inkling 2 Mini's drafter's MLP down, the NVFP4 linear's registered
// [2304, 6912]).
[[nodiscard]] bool nvfp4_parent_registered(int hidden, int input_rows) noexcept;

// Whether a projection in `qtype` has a route at (H, C): Q8_G32_FP16 at the registered drafters' shapes, NVFP4 at the
// NVFP4 parents'. The capacity query and the Op both ask it (candidates RX-101).
[[nodiscard]] bool dynamic_grouped_conv_add_route(int hidden, int input_rows, QType qtype) noexcept;

std::size_t q8_linear_dynamic_grouped_conv_add_workspace_capacity_bytes(
    std::int32_t hidden, std::int32_t input_rows, std::int32_t min_width, std::int32_t max_width,
    std::int32_t min_batch_size, std::int32_t max_batch_size, QType qtype, LinearPolicy policy);

const char* q8_linear_dynamic_grouped_conv_add_route_name(std::int32_t hidden,
                                                          std::int32_t input_rows,
                                                          std::int32_t width,
                                                          std::int32_t batch_size);

void q8_linear_dynamic_grouped_conv_add_dispatch(const Tensor& x, const Weight& projection_weight,
                                                 const Tensor& base_kernel,
                                                 const Tensor& finish_delta, Tensor& residual,
                                                 WorkspaceArena& workspace, cudaStream_t stream, LinearPolicy policy);

} // namespace infernix::ops::detail
