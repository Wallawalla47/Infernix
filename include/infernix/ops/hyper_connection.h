#pragma once

#include "core/arena.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "infernix/ops/expert_lora.h"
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
/// Routes (private, chosen from the weights and T only): at T <= 16 and a registered geometry (S = 4, H = 2560 or
/// 2048, rank a multiple of 8 up to 512), Q8_G32_FP16 RowSplit, BF16 and bf16_p12 weights run two kernels that round
/// only x, so a column's result does not depend on T within 1..16. They hold every intermediate (Rn, z, m, u) in FP32;
/// with Q8_G32_FP16 RowSplit weights of rank H / 8 they run on tensor cores, where the GEMMs' operands (R (1 + w) and m)
/// are pairs of BF16 values that hold them to 2^-16 of themselves and every sum is FP32. Other weights and wider calls
/// run the norm, linear (with `policy`), gates, linear and collapse steps with BF16 intermediates; with a Q8_G32_FP16
/// RowSplit W_up and 4 streams, calls of more than 96 columns compute the up linear and the collapse in one kernel that
/// keeps u on chip, with the same bits as the separate steps. `workspace` is caller-owned transient storage of
/// hyper_connection_mix_workspace_capacity_bytes; it must not overlap any operand.
///
/// Qwen4-35B-A3B's geometry (S = 4, H = 2048, rank 256) past 96 columns, with Q8_G32_FP16 RowSplit, BF16 or bf16_p12
/// matrices, takes the prefill route (three kernels, every intermediate private in FP32 but the GEMMs' operands): one
/// norm kernel forms the normalized values f in FP32, the injects from the injection rows' FP32 dots over f, and the
/// down GEMM's operand; the down GEMM over the rank rows with m = SiLU(z / S) in its store; the up GEMM with the
/// collapse from the FP32 u in its epilogue. By default both GEMMs run on BF16 tensor cores (Q8 matrices decoded to
/// bf16(code * scale)): the down GEMM reads Rn = bf16(f), the up GEMM m = bf16(SiLU(z / S)), and the collapse's
/// normalized values are that Rn. With LinearRoutes::Q8Int8 in `routes` (--a8-activations, LOSSY) and Q8_G32_FP16
/// RowSplit W_down and W_up, both run on int8 tensor cores over the stored codes and scales, their operands (f for the
/// down GEMM, m for the up GEMM) the q8-dual-int8 codec's one-limb codes (one int8 a value, a power-of-two exponent
/// per 32), and
/// the collapse recomputes f in FP32 from the residual. A column's bits do not depend on the call's width or its other
/// columns past 96 columns. Other calls ignore `routes`.
void hyper_connection_mix(const Tensor& residual, const Tensor& norm_weight, const Weight& down,
                          const Weight& up, LinearPolicy policy, std::int32_t streams,
                          std::int32_t rank, float eps, Tensor& x, Tensor* inject,
                          WorkspaceArena& workspace, cudaStream_t stream, LinearRoutes routes = LinearRoutes::Exact);

/// Whether hyper_connection_inject_mix serves a call of `columns` columns of hyper_connection_mix (inject_rows null)
/// or hyper_connection_mix_split (its injection rows, under one policy) in one pass: the prefill route.
[[nodiscard]] bool hyper_connection_mix_takes_inject(const Weight& down, const Weight* inject_rows, const Weight& up,
                                                     LinearPolicy policy, std::int32_t streams, std::int32_t rank,
                                                     std::int32_t columns) noexcept;

/// hyper_connection_inject (residual += pending * y: y BF16 [H, T], pending FP32 [S, T]), then hyper_connection_mix
/// (inject_rows null) or hyper_connection_mix_split of the updated residual, where hyper_connection_mix_takes_inject
/// says the prefill route serves the call: its norm kernel applies the inject, so the residual is read once. `inject`
/// (the mix's injects, or null without injection rows) may be `pending` itself. Workspace: the mix's capacity query.
void hyper_connection_inject_mix(const Tensor& y, const Tensor& pending, Tensor& residual, const Tensor& norm_weight,
                                 const Weight& down, const Weight* inject_rows, const Weight& up, LinearPolicy policy,
                                 std::int32_t streams, std::int32_t rank, float eps, Tensor& x, Tensor* inject,
                                 WorkspaceArena& workspace, cudaStream_t stream, LinearRoutes routes = LinearRoutes::Exact);

/// A MoE layer's combine left for the next mix: the same operands as moe_combine_inject (offloaded_sparse_moe.h). Its
/// value for column t is v = bf16(sum_{k < top_k} weights[k, t] * routed[:, t * top_k + k] + shared_gate[t] * shared[:,
/// t]), the products accumulated in slot order in FP32 (one contracted multiply-add each, from 0), and the residual
/// gets hyper_connection_inject's expression of v. `routed` BF16 [H, top_k * T], `weights` FP32 [top_k, T],
/// `shared_gate` FP32 [T], `shared` BF16 [H, T]: contiguous, 16-byte aligned.
/// `lora` (none without h): the down terms that `routed` and `shared` still lack (CombineLora, its `u` unused), added first as moe_combine_inject adds them.
struct MoeCombinePending {
    Tensor routed;
    Tensor weights;
    Tensor shared_gate;
    Tensor shared;
    CombineLora lora{};
};

/// The top-k the combined mix is built for.
inline constexpr std::int32_t kHyperConnectionCombineTopK = 8;

/// Whether hyper_connection_combine_mix serves a call: hyper_connection_mix_takes_inject, and `top_k` the combined
/// route's.
[[nodiscard]] bool hyper_connection_combine_mix_supported(const Weight& down, const Weight* inject_rows, const Weight& up,
                                                          LinearPolicy policy, std::int32_t streams, std::int32_t rank,
                                                          std::int32_t columns, std::int32_t top_k) noexcept;

/// moe_combine_inject (pending = the injects of the MoE's own mix, `moe` its operands, residual updated in place), then
/// hyper_connection_mix or hyper_connection_mix_split of the updated residual, in one pass: the prefill route's norm
/// kernel forms the combine's value from `moe` and applies it as hyper_connection_inject_mix applies its y, so the
/// residual streams are read and written once. The residual, x and `inject` (which may be `pending`) have
/// hyper_connection_inject_mix's bits for that y. Where hyper_connection_combine_mix_supported.
void hyper_connection_combine_mix(const MoeCombinePending& moe, const Tensor& pending, Tensor& residual,
                                  const Tensor& norm_weight, const Weight& down, const Weight* inject_rows,
                                  const Weight& up, LinearPolicy policy, std::int32_t streams, std::int32_t rank, float eps,
                                  Tensor& x, Tensor* inject, WorkspaceArena& workspace, cudaStream_t stream,
                                  LinearRoutes routes = LinearRoutes::Exact);

/// hyper_connection_mix where the injection rows are their own projection: down [rank, S*H] and inject_rows
/// [S, S*H] in different formats or parents (a GGUF import whose down is Q8_0 and whose inject rows are plain
/// values, stored as the GGUF holds them). It runs the composed route: z's two parts by their own linears (each
/// with its policy), the gates over both, then W_up and the collapse as hyper_connection_mix does. `inject`: FP32
/// [S, T]. `workspace`: hyper_connection_mix_split_workspace_capacity_bytes.
/// On the prefill route (hyper_connection_mix's) the norm kernel takes the injection rows' dots. `routes`: as
/// hyper_connection_mix's.
void hyper_connection_mix_split(const Tensor& residual, const Tensor& norm_weight, const Weight& down,
                                const Weight& inject_rows, const Weight& up, LinearPolicy policy,
                                LinearPolicy inject_policy, std::int32_t streams, std::int32_t rank, float eps,
                                Tensor& x, Tensor& inject, WorkspaceArena& workspace, cudaStream_t stream,
                                LinearRoutes routes = LinearRoutes::Exact);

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

/// What hyper_connection_repack_q8 makes of `w` (BF16 Contiguous [n, k], one it repacks), for bytes it has already
/// rewritten: a later reader of the same storage (a kept Model's next Parameters) takes the Q8 matrix as it is.
[[nodiscard]] Weight hyper_connection_q8_view(const Weight& w);

/// Whether hyper_connection_mix takes a bf16_p12 W_down or W_up [n, k] (BF16 packed at load, include/infernix/ops/
/// bf16_p12.h): its fused route reads them through their codec (the BF16 weights' bits); wider calls decode them into
/// the workspace for the BF16 steps (the same bits again).
[[nodiscard]] bool hyper_connection_bf16_p12_supported(std::int32_t n, std::int32_t k) noexcept;
/// The workspace hyper_connection_mix (and hyper_connection_inject_mix without injection rows of their own) needs for
/// every T in [1, max_tokens] under `routes`.
[[nodiscard]] std::size_t hyper_connection_mix_workspace_capacity_bytes(
    const Weight& down, const Weight& up, LinearPolicy policy, std::int32_t streams,
    std::int32_t rank, std::int32_t max_tokens, LinearRoutes routes = LinearRoutes::Exact);

/// The workspace hyper_connection_mix_split (and hyper_connection_inject_mix with these injection rows) needs for every
/// T in [1, max_tokens], and hyper_connection_mix over down alone (a call without injects).
[[nodiscard]] std::size_t hyper_connection_mix_split_workspace_capacity_bytes(
    const Weight& down, const Weight& inject_rows, const Weight& up, LinearPolicy policy, LinearPolicy inject_policy,
    std::int32_t streams, std::int32_t rank, std::int32_t max_tokens, LinearRoutes routes = LinearRoutes::Exact);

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
