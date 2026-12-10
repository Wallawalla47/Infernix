#pragma once

#include "core/tensor.h"
#include "core/weight.h"
#include "infernix/ops/lora.h"

#include <cuda_runtime.h>

#include <span>

namespace infernix::ops {

/**
 * @brief FP32 projection of BF16 activations by BF16 weight rows, for outputs whose consumers
 * need more than BF16 resolution: MoE router logits (BF16 logits turn experts within one BF16
 * step of the top-k boundary into index-biased ties) and LM-head logits (BF16 logits quantize
 * token probabilities by up to 2^-8 of the logit, ~6 % at logit 16).
 *
 * out[n, t] = sum_k FP32(w[n, k]) * FP32(x[k, t]) for the rows n of `weights` concatenated in
 * order. `x` is contiguous BF16 [K, T]; each weight is contiguous BF16 [K, N_i] (one row per
 * column of the view); `out` is contiguous FP32 [sum N_i, T]. K is a multiple of 8 and at most
 * 3072; at most four weights; every operand is 16-byte aligned.
 *
 * Each output is one FP32 dot product whose summation order depends only on K, so a column's
 * results are bitwise identical in every batch shape and column position. The one exception: a
 * BF16 vocabulary head given as one weight of at least 32,768 rows sums in tensor-core order at 1..16
 * columns; its columns are identical across those widths but may differ in rounding from a call of
 * more than 16 columns. Oracle: the FP64 dot product, with the FP32 accumulation error bound
 * sum_k |w x| * K * 2^-24.
 */
void projection_fp32(const Tensor& x, std::span<const Tensor* const> weights, Tensor& out,
                     cudaStream_t stream);

// The widest call projection_fp32 takes a LoRA term at.
inline constexpr std::int32_t kProjectionFp32LoraMaxColumns = 16;

/**
 * The BF16 projection above with a LoRA term (include/infernix/ops/lora.h) over the concatenated rows, at 1 ..
 * kProjectionFp32LoraMaxColumns columns: each output v of an adapted segment's rows becomes fl32(v + fl32(c * s)) with
 * c the canonical chain (a router's expert rows unadapted beside its shared expert's adapted score row). Every other
 * output keeps projection_fp32's bits; with B = 0 every output does. B is read for the adapted segments' rows only.
 */
void projection_fp32(const Tensor& x, std::span<const Tensor* const> weights, Tensor& out, const LoraAddend& lora,
                     cudaStream_t stream);

/**
 * The same FP32 projection with one row-split `q8_g32_fp16` weight [N, K] (an 8-bit `lm_head`) or
 * `q4_g64_fp16` weight (a proposal head): out[n, t] = sum_k w_hat[n, k] * FP32(x[k, t]), with
 * w_hat[n, k] = fl32(code[n, k] * scale[n, k / G]) for the group size G (32 or 64), which is
 * exact. The summation order again depends only on K. K is a multiple of 8 and at most 3072; the
 * weight's padded K is a multiple of G. A `q8_g32_fp16` vocabulary head with K = 2048 and at least 32,768 rows
 * (Qwen4-35B-A3B's) instead takes each 32-element group's dot product of the codes and FP32(x) on the BF16 tensor cores
 * (32 exact products summed in FP32), times the group's scale, the groups of each 256-element K slice in order and the
 * eight slices' sums in order: other bits, the same FP32 bound, and a column's bits still do not depend on the call's
 * width.
 *
 * Or one `bf16_p12` weight [N, K] (a BF16 head packed at load, include/infernix/ops/bf16_p12.h; N a multiple of 16,
 * K of 128 and at least 512): each weight decodes to its BF16 bits, the products are exact in FP32 and the
 * tensor-core MMAs accumulate in FP32 over four K slices added in order, an order that depends on K alone, so a
 * column's bits do not depend on the call's width at any width.
 */
void projection_fp32(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream);

/**
 * The router-mma fast path's form of the BF16 projection (candidates §8.3 CF-02): the first weight's rows
 * (a multiple of 64; K a multiple of 64) on the BF16 tensor-core tile with FP32 accumulation, the other
 * weights' rows exactly as projection_fp32 computes them. Products are exact in FP32; the first weight's
 * sums take the tile's order, which depends on K alone, so a column's bits still do not depend on the
 * call's width, but they differ in rounding from projection_fp32's. Calls of at least 64 columns.
 */
void projection_fp32_router_mma(const Tensor& x, std::span<const Tensor* const> weights, Tensor& out,
                                cudaStream_t stream);

} // namespace infernix::ops
