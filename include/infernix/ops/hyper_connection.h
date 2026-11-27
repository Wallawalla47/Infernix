#pragma once

#include "core/arena.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "infernix/ops/linear.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace infernix::ops {

/**
 * Hyper-connection residual streams (docs/maintainer/qwen3_8-flash-next-design.md §2, §8.3).
 *
 * A residual R holds S streams of H features per column, stream-major: R[s*H + d, t] is feature
 * d of stream s. The mixer of one block computes
 *
 *   Rn      = per-stream RMSNorm of R with unit-offset weight w [S*H]
 *   z       = [W_down; W_inject] Rn
 *   m       = SiLU(z[0:rank] / S)
 *   inject  = 2 * sigmoid(z[rank:rank+S] / S)
 *   u       = W_up m
 *   x[d]    = (1/S) * sum_s sigmoid(u[s*H+d]) * Rn[s*H+d]  -> hyper_connection_mix (all of the above)
 *
 * and after the block computes y from x:
 *
 *   R[s*H+d] += inject[s] * y[d]                            -> hyper_connection_inject
 *
 * Every Op evaluates in FP32 from the represented BF16 inputs and rounds each output once. Its
 * oracle is the formula in FP64; storage rounding belongs to the Op's numerical criterion.
 */

/// The mixer of one block: x = BF16 [H, T] from the residual R (contiguous BF16 [S*H, T]), the norm
/// weight (BF16 [S*H], or FP32 [S*H] where the checkpoint trained it in FP32: NVIDIA FP4-Local; 1 + w
/// is formed in FP32 either way), W_down [rank (+ S), S*H] and W_up [S*H, rank]; when inject is not null,
/// down carries the S injection rows and inject receives FP32 [S, T]. eps > 0.
///
/// Routes (private, chosen from the weights and T only): Q8_G32_FP16 RowSplit weights of the
/// registered geometry (S = 4, H = 2560, rank a multiple of 8 up to 512) at T <= 16 run two fused
/// kernels with every intermediate (Rn, z, m, u) in FP32, so a column's result does not depend on
/// T within 1..16. Other weights and wider calls run the norm, linear (with `policy`), gates,
/// linear and collapse steps with BF16 intermediates; with a Q8_G32_FP16 RowSplit W_up and 4 streams,
/// calls of more than 96 columns
/// compute the up linear and the collapse in one kernel that keeps u on chip, with the same bits as the
/// separate steps. `workspace` is caller-owned transient
/// storage of hyper_connection_mix_workspace_capacity_bytes; it must not overlap any operand.
void hyper_connection_mix(const Tensor& residual, const Tensor& norm_weight, const Weight& down,
                          const Weight& up, LinearPolicy policy, std::int32_t streams,
                          std::int32_t rank, float eps, Tensor& x, Tensor* inject,
                          WorkspaceArena& workspace, cudaStream_t stream);

/// hyper_connection_mix where the injection rows are their own projection: down [rank, S*H] and inject_rows
/// [S, S*H] in different formats or parents (a GGUF import whose down is Q8_0 and whose inject rows are plain
/// values, stored as the GGUF holds them). It runs the composed route: z's two parts by their own linears (each
/// with its policy), the gates over both, then W_up and the collapse as hyper_connection_mix does. `inject`: FP32
/// [S, T]. `workspace`: hyper_connection_mix_split_workspace_capacity_bytes.
void hyper_connection_mix_split(const Tensor& residual, const Tensor& norm_weight, const Weight& down,
                                const Weight& inject_rows, const Weight& up, LinearPolicy policy,
                                LinearPolicy inject_policy, std::int32_t streams, std::int32_t rank, float eps,
                                Tensor& x, Tensor& inject, WorkspaceArena& workspace, cudaStream_t stream);

/// `--a8-activations` (LOSSY, opt-in): hyper_connection_mix (the same x and inject bits) that also writes x's 8-bit
/// columns for a GGUF projection of x on ggml_linear's 8-bit narrow route (ops/ggml/ggml_a8.h's codec: the words
/// ggml_linear would encode from x without a permutation; `encoded` I32 [ggml_a8_encoded_column_words(segments, H),
/// T], `sums` as the projection's segments need them), where its fused route serves the call with its two-to-sixteen-
/// column kernels. Returns false, writing nothing, where it does not: the caller then mixes with hyper_connection_mix
/// and the projection encodes x itself.
[[nodiscard]] bool hyper_connection_mix_a8_encoded(const Tensor& residual, const Tensor& norm_weight, const Weight& down,
                                                   const Weight& up, std::int32_t streams, std::int32_t rank, float eps,
                                                   Tensor& x, Tensor* inject, Tensor& encoded, bool sums,
                                                   WorkspaceArena& workspace, cudaStream_t stream);

/// `--a8-activations` (LOSSY, opt-in): rewrites a BF16 Contiguous W_down or W_up [n, k] in its own bytes as
/// Q8_G32_FP16 RowSplit (row_split_k128_v1: int8 codes [n, padded_k], padded_k = k rounded up to 128, then
/// the FP16 scales [n, padded_k / 32]) and updates `w` to describe it, so hyper_connection_mix takes its Q8
/// routes (half the weight bytes). A group of 32 has scale fl16(m / 127), m its largest magnitude, and codes
/// rne(v / scale) clamped to [-127, 127] (a zero group: scale 0, codes 0); padding codes and scales are zero.
/// `scratch`: device memory of at least hyper_connection_repack_q8_scratch_bytes(w), which receives the BF16
/// matrix first. The matrix's bytes are not BF16 afterwards: nothing may read them through another Weight.
void hyper_connection_repack_q8(Weight& w, void* scratch, cudaStream_t stream);

/// The scratch hyper_connection_repack_q8 needs for `w` (BF16 Contiguous [n, k]); 0 when it cannot repack it.
[[nodiscard]] std::size_t hyper_connection_repack_q8_scratch_bytes(const Weight& w);

/// Whether hyper_connection_mix takes a bf16_p12 W_down or W_up [n, k] (BF16 packed at load, include/infernix/ops/
/// bf16_p12.h): its fused route reads them through their codec (the BF16 weights' bits); wider calls decode them into
/// the workspace for the BF16 steps (the same bits again).
[[nodiscard]] bool hyper_connection_bf16_p12_supported(std::int32_t n, std::int32_t k) noexcept;
/// The workspace hyper_connection_mix needs for every T in [1, max_tokens].
[[nodiscard]] std::size_t hyper_connection_mix_workspace_capacity_bytes(
    const Weight& down, const Weight& up, LinearPolicy policy, std::int32_t streams,
    std::int32_t rank, std::int32_t max_tokens);

/// The workspace hyper_connection_mix_split needs for every T in [1, max_tokens], and hyper_connection_mix over
/// down alone (a call without injects).
[[nodiscard]] std::size_t hyper_connection_mix_split_workspace_capacity_bytes(
    const Weight& down, const Weight& inject_rows, const Weight& up, LinearPolicy policy, LinearPolicy inject_policy,
    std::int32_t streams, std::int32_t rank, std::int32_t max_tokens);

/// residual[s*H+d,t] = bf16(residual[s*H+d,t] + inject[s,t] * y[d,t]). y: BF16 [H, T];
/// inject: FP32 [S, T]; residual: BF16 [S*H, T], updated in place.
void hyper_connection_inject(const Tensor& y, const Tensor& inject, Tensor& residual,
                             cudaStream_t stream);

/// residual[s*H+d,t] = x[d,t] for every stream: the first block's input from the embedding.
void hyper_connection_expand(const Tensor& x, std::int32_t streams, Tensor& residual,
                             cudaStream_t stream);

/// out[d,t] = bf16((sum_{s=0}^{S-1} residual[s*H+d,t]) / S), the sum in FP32 in stream order: a
/// residual's plain stream mean (a DFlash2 drafter's target feature, docs/maintainer/dflash.md).
/// residual: contiguous BF16 [S*H, T]; out: BF16 [H, T] with contiguous columns of any even
/// pitch of at least H elements (a row slice of a wider feature matrix).
void hyper_connection_stream_mean(const Tensor& residual, std::int32_t streams, Tensor& out,
                                  cudaStream_t stream);

/// The mean of a mixer's normed streams without its gates: out[d,t] = bf16((sum_{s=0}^{S-1} R[s*H+d,t] r_{s,t}
/// (1 + w[s*H+d])) / S), r_{s,t} = 1 / sqrt(mean_d R[s*H+d,t]^2 + eps) (hyper_connection_mix's grouped RMSNorm), every
/// step in FP32, the streams summed in order and the result rounded once. Flash-Next's prefill copy-ahead routes this
/// through the next layer's router, with that layer's MLP norm weights, to guess the experts it copies (candidates
/// YH-02); it decides placement only. residual: contiguous BF16 [S*H, T]; norm_weight: BF16 or FP32 [S*H]; out:
/// contiguous BF16 [H, T]; all 16-byte aligned, H a multiple of 8 up to 8192, 1 <= S <= 8, eps > 0.
void hyper_connection_normed_stream_mean(const Tensor& residual, const Tensor& norm_weight, std::int32_t streams,
                                         float eps, Tensor& out, cudaStream_t stream);

} // namespace infernix::ops
