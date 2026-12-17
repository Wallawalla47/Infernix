#pragma once

// The q8-dual-int8 and Q8 int8 (a8-activations) routes of the Q8 projections (ops::LinearRoutes::Q8DualInt8 / Q8Int8;
// kernels q8_dual_int8*.cuh): the problems they admit, their workspace and their launches into the Ops' outputs.

#include "core/arena.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "infernix/ops/linear.h"
#include "infernix/ops/lora.h"
#include "ops/linear/qsa_group.h"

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

// q8_dual_int8_linear then a LoRA term after its BF16 rounding (lora_term_add's bits on that output, in the GEMM's
// epilogue: include/infernix/ops/linear.h, linear_lora_rounded) where q8_dual_int8_lora_rounded_admits: two limbs and
// rows a multiple of 128 (the ring's whole row tiles). `lora`: a one-part B (validated by the caller).
[[nodiscard]] bool q8_dual_int8_lora_rounded_admits(std::int32_t rows, std::int32_t k, std::int32_t padded_k,
                                                    int limbs) noexcept;
void q8_dual_int8_linear_lora_rounded(const Tensor& x, const Weight& weight, Tensor& out, int limbs,
                                      const LoraAddend& lora, WorkspaceArena& workspace, cudaStream_t stream);

// The same GEMM over activations a producer already encoded (q8_dual_int8_encode.cuh's planes of `tokens` columns of the
// weight's padded K at `planes`, 256-byte aligned; include/infernix/ops/q8_encode.h): no encoding launch, no workspace.
void q8_dual_int8_linear_encoded(const void* planes, std::int32_t tokens, const Weight& weight, Tensor& out, int limbs,
                                 cudaStream_t stream);

// residual += W x through the route (linear_add's contract: the FP32 sum with the residual rounded to BF16 once, in place),
// the activations encoded in `workspace` as q8_dual_int8_linear's. Qwen3.6-35B-A3B's [2048, 4096] output projections.
void q8_dual_int8_linear_add(const Tensor& x, const Weight& weight, Tensor& residual, int limbs,
                             WorkspaceArena& workspace, cudaStream_t stream);

// residual += W x for planes a producer already encoded (q8_dual_int8_linear_encoded's planes, two limbs): the bits of
// q8_dual_int8_linear_add on the BF16 the planes were encoded from (the same kernel instantiation, no encoding launch).
void q8_dual_int8_linear_add_encoded(const void* planes, std::int32_t tokens, const Weight& weight, Tensor& residual,
                                     int limbs, cudaStream_t stream);

// The Q8 [9216,2048] attention input projection of the Qwen3.6-35B-A3B (rows [0,4096) q, [4096,4608) k, [4608,8704) gate,
// [8704,9216) v, as attn_input_proj's Q8 parent stores them) through the route into the four outputs.
void q8_dual_int8_attn_input(const Tensor& x, const Weight& weight, Tensor& q, Tensor& gate, Tensor& k, Tensor& v,
                             int limbs, WorkspaceArena& workspace, cudaStream_t stream);

// The Q8 [12288,2048] GDN projection (rows [0, 8192) to qkv, [8192, 12288) to z) through the route. `lora_rounded`: a
// term of the parent's rows after the rounding, as q8_dual_int8_linear_lora_rounded's (two limbs).
void q8_dual_int8_gdn_input(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z, int limbs,
                            WorkspaceArena& workspace, cudaStream_t stream, const LoraAddend* lora_rounded = nullptr);

// The Q8 [9856,2048] QSA group projection (Qwen4-35B-A3B; kQsaGroupRows9856's six segments, ops/linear/qsa_group.h)
// through the route, each segment [rows, T] contiguous BF16.
void q8_dual_int8_qsa_group(const Tensor& x, const Weight& weight, const QsaGroupParts& parts, int limbs,
                            WorkspaceArena& workspace, cudaStream_t stream);

} // namespace infernix::ops::detail
