#pragma once

#include "core/weight.h"
#include "infernix/ops/linear.h"
#include "ops/linear/bf16/bf16_launch.h"

#include <cuda_runtime.h>

namespace infernix::ops::detail {

Bf16Launch select_bf16_a16_launch(std::int32_t n, std::int32_t k, std::int32_t t);
Bf16Launch select_bf16_launch(std::int32_t n, std::int32_t k, std::int32_t t, LinearPolicy policy);

// Whether the shape table has the problem; without an entry it runs the runtime-shape kernels.
[[nodiscard]] bool bf16_shape_registered(std::int32_t n, std::int32_t k) noexcept;

// Whether the problem has a dedicated column-invariant route: its one-column call is the runtime-shape route's skinny
// GEMV, or it is one of Nano's (shapes/mistral5.cu, shapes/n96_k3072.cu). A16ColumnInvariant preserves the one-column bits at every width, including parallel prompt tiles.
// Decode and verification calls of up to 8 columns of such a problem already run that GEMV.
[[nodiscard]] bool bf16_column_invariant_route(std::int32_t n, std::int32_t k) noexcept;

void bf16_dispatch(const Tensor& x, const Weight& weight, Tensor& out, LinearPolicy policy,
                   cudaStream_t stream);

} // namespace infernix::ops::detail
