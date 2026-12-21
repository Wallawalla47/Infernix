#pragma once

#include "core/tensor.h"
#include "infernix/ops/rope.h"

#include <cuda_runtime.h>

namespace infernix::ops {

/**
 * Apply plain per-head RMSNorm followed by full-head split-half 1-D RoPE in place.
 *
 * The pair profile is q BF16 [128,32,W,B] (or 24 heads: Mistral 5 Nano's DFlash2), k BF16 [128,8,W,B], q_norm_weight and
 * k_norm_weight BF16 [128], and positions I32 [W,B], with W=2..16 and B=1..8. For each head and
 * physical token, the complete mathematical operation is
 *
 *   inv       = 1 / sqrt(sum_d x[d]^2 / 128 + 1e-6)
 *   n[d]      = x[d] * inv * norm_weight[d]
 *   angle(i)  = position * (1e7)^(-2*i/128), 0<=i<64
 *   out[i]    = n[i]    * cos(angle(i)) - n[i+64] * sin(angle(i))
 *   out[i+64] = n[i+64] * cos(angle(i)) + n[i]    * sin(angle(i)).
 *
 * Normalization and rotation form one semantic operation: there is no observable BF16
 * materialization of n. q and k are completely overwritten in place and must not overlap each
 * other, positions, or either norm weight. Read-only norm weights may overlap each other.
 * positions and weights remain unchanged. All tensors are contiguous and 4-byte aligned. The
 * independent oracle evaluates the complete formula naively in FP64 from the represented BF16
 * inputs; final BF16 outputs are promoted for comparison. Reduction order, coefficient range
 * reduction, and intermediate arithmetic precision are private implementation choices. The Op
 * owns no workspace or persistent state.
 */
void rmsnorm_rope(const Tensor& positions, const Tensor& q_norm_weight, const Tensor& k_norm_weight,
                  Tensor& q, Tensor& k, cudaStream_t stream);

/**
 * Single-K form of the same formula and effects. x is BF16 [128,8,T], norm_weight is BF16 [128],
 * and positions is I32 [T], with T=1..2048. x is completely overwritten in place and must not
 * overlap either read-only input.
 */
void rmsnorm_rope(const Tensor& positions, const Tensor& norm_weight, Tensor& x,
                  cudaStream_t stream);

// Same fused formula, replacing its RoPE coefficients by the prepared 1-D formula in rope.h
// (R=128, the prepared theta and YaRN factor: Qwen3.8-Flash-Next's DFlash2 rotates by theta=1e4).
// No intermediate BF16 normalization boundary is introduced. theta=1e7 with factor=1 delegates
// to the original exact implementation; no allocation or mutable state. `epsilon` replaces the
// formula's 1e-6 (Muse Glimmer 1.5's drafter: 1e-5).
void rmsnorm_rope(const Tensor& positions, const Tensor& q_norm_weight, const Tensor& k_norm_weight,
                  const PreparedRope& prepared, Tensor& q, Tensor& k, cudaStream_t stream,
                  float epsilon = 1.0e-6F);
void rmsnorm_rope(const Tensor& positions, const Tensor& norm_weight, const PreparedRope& prepared,
                  Tensor& x, cudaStream_t stream);

/**
 * Text form of the same fusion: wider heads, a narrower rotation, and out of place.
 *
 * The profile is q_in BF16 [256,Q,T], k_in BF16 [256,K,T], q_out and k_out of the same shapes as
 * their inputs, q_norm_weight and k_norm_weight BF16 [256], and positions I32 [T], with
 * (Q,K) (16,2), (24,4) or (32,2) and T any positive count the launch grid can address. For
 * each head and token,
 *
 *   inv       = 1 / sqrt(sum_d x[d]^2 / 256 + 1e-6)
 *   n[d]      = x[d] * inv * (norm_weight[d] + 1)
 *   angle(i)  = position * (1e7)^(-2*i/64), 0<=i<32
 *   out[i]    = n[i]    * cos(angle(i)) - n[i+32] * sin(angle(i))
 *   out[i+32] = n[i+32] * cos(angle(i)) + n[i]    * sin(angle(i))
 *   out[d]    = n[d]                                for d >= 64.
 *
 * Only the first 64 channels rotate; the remaining 192 carry the normalized value through. The
 * weight enters as a delta around one - the Offset epilogue the text stack normalizes with -
 * unlike the two in-place forms above, which multiply by the stored weight directly. Unlike
 * the in-place forms above, n IS observable at BF16 for d >= 64, and the rotation consumes the
 * BF16 represented n, so the result is bit-identical to rmsnorm(q_in) -> rmsnorm(k_in) ->
 * rope(q_out, k_out) with the Offset epilogue. The outputs must not overlap each other, the
 * inputs, positions, or either norm weight; read-only operands may overlap each other. All
 * tensors are contiguous and 4-byte aligned. The Op owns no workspace or persistent state.
 *
 * The formula fixes theta = 1e7, epsilon = 1e-6 and an unscaled rotation; they are not operands.
 * A caller dispatches here only when its model's RoPE theta and RMSNorm epsilon equal them.
 */
void rmsnorm_rope(const Tensor& positions, const Tensor& q_norm_weight, const Tensor& k_norm_weight,
                  const Tensor& q_in, const Tensor& k_in, Tensor& q_out, Tensor& k_out,
                  cudaStream_t stream);

} // namespace infernix::ops
