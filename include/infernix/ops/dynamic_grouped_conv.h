#pragma once

#include "core/weight.h"
#include "core/arena.h"
#include "core/tensor.h"
#include "infernix/ops/linear.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace infernix::ops {

/**
 * Returns the transient capacity required by rmsnorm_dynamic_grouped_conv_prepare at hidden width
 * H (5120, 2560, 3072, 2304 or 2048) for every width/batch pair in the inclusive intervals. Width endpoints lie
 * in [2,16], batch endpoints in [1,8]. Capacity covers every shape-selected route in the requested
 * domain on any device: the plan takes the one-kernel route, which needs none, at H 2304 always and at the other
 * widths while its grid fits one wave of the device's SMs, so the capacity is zero at H 2304 only.
 */
[[nodiscard]] std::size_t rmsnorm_dynamic_grouped_conv_prepare_workspace_capacity_bytes(
    std::int32_t hidden, std::int32_t min_width, std::int32_t max_width,
    std::int32_t min_batch_size, std::int32_t max_batch_size);

/**
 * Op: rmsnorm_dynamic_grouped_conv_prepare
 *
 * Math / indexing:
 *   H=5120 (Qwen3.8-27B's DFlash2), H=2560 (Qwen3.8-Flash-Next's), H=3072 (Qwen3.5-122B-A10B's),
 *   H=2304 (Inkling 2 Mini's) or H=2048 (Qwen4-35B-A3B's), W=2..16, group width 16,
 *   G=H/16, sides=2, taps=2, or H=3072 with taps=4 (Mistral 5 Nano's), in one kernel. For h=16*g+j:
 *
 *     inv[i,b] = rsqrt(sum_h residual[h,i,b]^2 / H + eps)
 *     n[h,i,b] = residual[h,i,b] * inv[i,b] * norm_weight[h]
 *     row(s,t,g) = (s*taps+t)*G+g
 *     d[s,t,g,i,b] = sum_h kernel_projection_weight[row(s,t,g),h] * n[h,i,b]
 *
 *     prepared[h,i,b] = sum_{t<taps, t<=i} (base_kernel[h,t,0] + d[0,t,g,i,b]) * n[h,i-t,b]
 *
 *     finish_delta[g,t,i,b] = d[1,t,g,i,b].
 *
 * Logical shapes / supported domain:
 *   residual/prepared are contiguous BF16 [H,W,B], W is in [2,16] and B in [1,8];
 *   norm_weight is contiguous BF16 [H]. base_kernel is the runtime view BF16 [H,taps,2] with
 * axes [channel,tap,side]; kernel_projection_weight is contiguous BF16 [2*taps*G,H]; and
 *   finish_delta is contiguous BF16 [G,taps,W,B]. eps is positive and finite. A position
 *   before the block contributes nothing: the Op never reads another request or an earlier round.
 *
 * Numeric:
 *   The oracle evaluates the complete formula naively in FP64 from the represented BF16 inputs.
 *   Both BF16 outputs are promoted and compared directly with those ideal values under their
 *   named reduction criteria. RMS reduction order, Tensor Core operand staging, projection
 *   factorization, split-K reduction, and private intermediate precision are implementation
 *   choices; neither n nor the input-side coefficient plane is an observable cast boundary.
 *
 * Effects:
 *   Writes every element of prepared and finish_delta and preserves every input. Inputs, the
 *   weight payload, both outputs, and live workspace must be pairwise non-overlapping. The Op has
 *   no persistent state side effect.
 *
 * Workspace:
 *   Caller-owned call-scoped storage sized by the capacity query above. The implementation does
 *   not allocate or retain device memory. A shape whose capacity is zero leaves the workspace
 *   unused, so it may then hold the call's tensors.
 */
void rmsnorm_dynamic_grouped_conv_prepare(const Tensor& residual, const Tensor& norm_weight,
                                          float eps, const Tensor& base_kernel,
                                          const Weight& kernel_projection_weight, Tensor& prepared,
                                          Tensor& finish_delta, WorkspaceArena& workspace,
                                          cudaStream_t stream);

/**
 * Whether linear_dynamic_grouped_conv_add has a route for a projection_weight in `qtype` at (hidden, input_rows):
 * Q8_G32_FP16 at (5120, 4096|17408), (2560, 4096|7680), (3072, 3072|4096|9216|12288), (2304, 4096|6912) or
 * (2048, 2048|6144); NVFP4 at (3072, 3072|12288), (2304, 6912) or (2048, 6144). Any other format (BF16, Q4) has none at any shape.
 */
[[nodiscard]] bool linear_dynamic_grouped_conv_add_supported(std::int32_t hidden, std::int32_t input_rows,
                                                             QType qtype) noexcept;

/**
 * Returns the transient capacity required by linear_dynamic_grouped_conv_add for every width/batch
 * pair in the inclusive intervals, widths in [2,16] and batch sizes in [1,8], for a projection_weight in `qtype`
 * where linear_dynamic_grouped_conv_add_supported says so; anything else throws std::invalid_argument, as the Op
 * would. Capacity follows every shape-selected production route. `policy`: the NVFP4 projection's, as the Op's.
 */
[[nodiscard]] std::size_t linear_dynamic_grouped_conv_add_workspace_capacity_bytes(
    std::int32_t hidden, std::int32_t input_rows, std::int32_t min_width, std::int32_t max_width,
    std::int32_t min_batch_size, std::int32_t max_batch_size, QType qtype = QType::Q8_G32_FP16,
    LinearPolicy policy = LinearPolicy::A16Only);

/**
 * Op: linear_dynamic_grouped_conv_add
 *
 * Math / indexing:
 *   H=5120 with C in {4096, 17408} (Qwen3.8-27B's DFlash2), H=2560 with C in {4096, 7680}
 *   (Qwen3.8-Flash-Next's), H=3072 with C in {4096, 9216} (Qwen3.5-122B-A10B's) or
 *   {3072, 12288} (Mistral 5 Nano's), H=2304 with C in
 *   {4096, 6912} (Inkling 2 Mini's) or H=2048 with C in {2048, 6144} (Qwen4-35B-A3B's), W=2..16, group width 16,
 *   G=H/16, taps=2, or 4 at H=3072. For h=16*g+j:
 *
 *     z[h,i,b] = sum_c projection_weight[h,c] * x[c,i,b]
 *
 *     residual[h,i,b] += sum_{t<taps, t<=i} (base_kernel[h,t,1] + finish_delta[g,t,i,b]) * z[h,i-t,b].
 *
 * Logical shapes / supported domain:
 *   x is contiguous BF16 [C,W,B]; projection_weight is Q8_G32_FP16 RowSplit [H,C] with
 *   unpadded C, or at (H, C) = (2304, 6912), (2048, 6144), (3072, 3072) or (3072, 12288) NVFP4 in
 *   block_scale_k16_m128x4 (Inkling 2 Mini's and Qwen4-35B-A3B's drafters' MLP down, Mistral 5 Nano's attention
 *   output and MLP down: the NVFP4 linear's A16 route projects, then the same finish); base_kernel is contiguous
 *   BF16 [H,taps,2] with axes [channel,tap,side]; finish_delta is contiguous BF16 [G,taps,W,B]; and residual is
 *   contiguous BF16 [H,W,B]. W is in [2,16] and B in [1,8]. A position before the block contributes nothing: the
 *   Op never reads another request or an earlier round.
 *
 * Numeric:
 *   The oracle decodes each signed Q8 value with its stored FP16 group scale (an NVFP4 value: its E2M1 code
 *   with its E4M3 block scale and the matrix's divisor) and evaluates the complete formula in FP64 from
 *   represented inputs. The projection is a private intermediate. A Q8_G32_FP16 projection stays FP32 (its
 *   products and sums as the linear computes them) until the residual's update, which rounds once to BF16, so an
 *   exactly representable result comes out exact (candidates RX-103: a BF16 projection lost 257/256 - 1 = 1/256).
 *   An NVFP4 parent's projection is still rounded to BF16 first (the NVFP4 linear writes FP32 only for a vocabulary
 *   head). `policy` is the NVFP4 linear's: A16Only, or AllowA4Residual, whose represented activations replace x in the
 *   formula. A Q8 projection takes A16Only alone.
 *
 * Effects:
 *   Updates every element of residual in place and preserves x, projection_weight, base_kernel,
 *   and finish_delta. All operand storage, both weight planes, and live workspace must be pairwise
 *   non-overlapping. The Op has no persistent state side effect.
 *
 * Workspace:
 *   Caller-owned call-scoped storage sized by the capacity query above. The implementation does
 *   not allocate or retain device memory.
 */
void linear_dynamic_grouped_conv_add(const Tensor& x, const Weight& projection_weight,
                                     const Tensor& base_kernel, const Tensor& finish_delta,
                                     Tensor& residual, WorkspaceArena& workspace,
                                     cudaStream_t stream, LinearPolicy policy = LinearPolicy::A16Only);

} // namespace infernix::ops
