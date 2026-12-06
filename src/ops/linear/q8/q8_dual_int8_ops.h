#pragma once

// The q8-dual-int8 and Q8 int8 (a8-activations) routes of the Q8 projections (ops::LinearRoutes::Q8DualInt8 / Q8Int8;
// kernels q8_dual_int8*.cuh): the problems they admit, their workspace and their launches into the Ops' outputs.

#include "core/arena.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "infernix/ops/linear.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace infernix::ops::detail {

// The limbs `routes` asks of a Q8 projection: 1 (Q8Int8, first), 2 (Q8DualInt8) or 0 (neither).
[[nodiscard]] constexpr int q8_dual_int8_limbs(LinearRoutes routes) noexcept {
    return has_route(routes, LinearRoutes::Q8Int8) ? 1 : has_route(routes, LinearRoutes::Q8DualInt8) ? 2 : 0;
}

// The problems the routes take: N of 1,024 or more (whole 64-value K tiles) and K of 2,048 or more for two limbs, 512 or
// more for one. Measured at 4,096 columns (RTX 5090, encode included), two limbs: [12288,2048] 1.13x, [9856,2048] 1.16x,
// [2048,4096] 1.19x, [1024,2048] 1.09x the row-split ring; the narrower ones (K 256 / 512, N 260) were slower with their
// encode. One limb: [2048,512] (Qwen4-35B-A3B's shared expert down) 41.1 us against the ring's 57.5 (2026-12-06).
[[nodiscard]] constexpr bool q8_dual_int8_admits(std::int32_t rows, std::int32_t k, std::int32_t padded_k,
                                                 int limbs) noexcept {
    return k >= (limbs == 1 ? 512 : 2048) && rows >= 1024 && k == padded_k && padded_k % 128 == 0;
}

// The workspace the route needs for `tokens` columns (the encoded activations), 0 where it does not apply.
[[nodiscard]] std::size_t q8_dual_int8_workspace_bytes(std::int32_t rows, std::int32_t k, std::int32_t padded_k,
                                                       std::int32_t tokens, LinearRoutes routes);

// out [N, T] = W x through the route (limbs 1 or 2), the activations encoded in `workspace`. The encoded planes live in
// a workspace scope released when the call returns, so the caller's later work on the same stream may reuse them:
// call these only on the stream that owns the workspace (never a side stream sharing it).
void q8_dual_int8_linear(const Tensor& x, const Weight& weight, Tensor& out, int limbs, WorkspaceArena& workspace,
                         cudaStream_t stream);

// The Q8 [12288,2048] GDN projection (rows [0, 8192) to qkv, [8192, 12288) to z) through the route.
void q8_dual_int8_gdn_input(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z, int limbs,
                            WorkspaceArena& workspace, cudaStream_t stream);

} // namespace infernix::ops::detail
