#pragma once

#include "core/arena.h"
#include "core/tensor.h"
#include "core/weight.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace infernix::ops {

/**
 * The canonical W4A16 dense projection of an `nvfp4_mul` matrix in the `nvfp4_rg16_v1` layout
 * (docs/maintainer/qwen3_5-122b-offload-design.md §6.3, §8.6 "Head"; Qwen3.8-Flash-Next design
 * §6.1.2) at its registered [N, K]: Qwen3.5-122B-A10B's output head [248320, 3072], Muse Glimmer
 * 1.5's [202048, 6656], and
 * Qwen3.8-Flash-Next FP4-Local's vision MLP [4304, 1152] (fc1) and [1152, 4304] (fc2) and merger
 * [4608, 4608] (fc1) and [2560, 4608] (fc2), and Qwen3.8-Flash-Next NVFP4-QAD's shared expert on a
 * loop adapter's visits: gate and up [640, 2560], down [2560, 640].
 *
 *   emax_t = a16_column_exponent(x[:, t]),  X = the A16 encoding of x[:, t] under emax_t
 *   S[n, t] = sum over 16-element blocks b of (doubled E2M1 codes of row n, block b) . X_b
 *             * e4m3_scaled(scale of row n, block b)      (exact int64)
 *   out[n, t] = fl32(fl32(S) * 2^(emax_t - 157)) * m       (canon::a16_row_output_f32; BF16 out
 *                                                          rounds that once, canon::a16_row_output)
 *
 * with m the matrix's FP32 multiplier (Weight::weight_multiplier). The sum is an exact integer, so
 * every column's outputs are the same bits whatever T, the route (a dp4a GEMV through eight columns,
 * four at K 4304 and 4608, two at 6656; integer tensor-core limb MMAs beyond, in passes of at most 4,096
 * columns, 64 at 6656) and the other columns: the projection is column-invariant on every policy. A column
 * holding Inf or NaN gives NaN outputs.
 *
 * x: contiguous, 16-byte aligned BF16 [K, T], T >= 1. weight: QType::NVFP4_MUL, QuantLayout::Rg16
 * at a registered [N, K], its units 16-byte aligned. out: contiguous FP32 or BF16 [N, T]. The
 * workspace holds the encoded activations of one pass (rg16_linear_workspace_bytes; an unregistered
 * [N, K] throws).
 */
[[nodiscard]] std::size_t rg16_linear_workspace_bytes(std::int32_t rows, std::int32_t input_rows,
                                                      std::int32_t columns);

void rg16_linear(const Tensor& x, const Weight& weight, Tensor& out, WorkspaceArena& workspace,
                 cudaStream_t stream);

/**
 * Muse Glimmer 1.5's soft-capped logits of a decode call and their greedy winners, in one pass over the head's weights.
 *
 *   logits[n, t] = cap tanh(multiplier y / cap), y = rg16_linear's FP32 output [n, t], rounded to BF16 first with `bf16`,
 *
 * in FP32 as softcapped (ops/common/softcap.cuh) computes it. Column t writes its logits when columns[t].stored is not zero.
 * winners[t] is always written: the largest logit but for columns[t]'s excluded tokens and NaN ones, the lowest id among equals
 * (sample()'s greedy choice from those logits with these tokens masked out), and its id, or -1 where there is none.
 *
 * x: [6656, T], T >= kHeadWinnerMinColumns; columns and winners: device [T]. The workspace is rg16_linear's.
 */
struct HeadCap {
    float multiplier = 1.0F, cap = 1.0F;
    bool bf16 = false;
};
struct HeadColumn {
    std::int32_t stored      = 1;
    std::int32_t excluded[4] = {-1, -1, -1, -1}; // token ids, -1: none
};
struct HeadWinner {
    float score        = 0.0F;
    std::int32_t token = -1;
};
inline constexpr std::int32_t kHeadWinnerMinColumns = 3;

void rg16_head(const Tensor& x, const Weight& weight, const HeadCap& cap, const HeadColumn* columns, Tensor& logits, HeadWinner* winners,
               WorkspaceArena& workspace, cudaStream_t stream);

/**
 * The same logits and winners with 4-bit activations, on the 4-bit tensor cores: each column as kHeadTerms NVFP4 terms under the
 * power of two that puts its largest magnitude in [2^10, 2^11), a term holding what the ones before it left (as
 * LinearPolicy::AllowA4Residual's two, ops/linear/nvfp4/nvfp4_column_terms.h),
 *
 *   logits[n, t] = cap tanh(multiplier y / cap),  y = m sum_k W[n, k] (x1 + x2 + x3)[k, t] in FP32.
 *
 * Three terms leave about a thousandth of a column's values, less than the BF16 they are given in. x: [6656, T] at every T, a
 * column's bits the same at each; one with an Inf or NaN gives NaN logits and no winner. `columns` and `winners` as rg16_head's, or
 * both null: every logit is stored. The time is that of the matrix's bytes up to 64 columns.
 */
inline constexpr std::int32_t kHeadTerms = 3;
[[nodiscard]] std::size_t rg16_head_terms_workspace_bytes(std::int32_t columns);
void rg16_head_terms(const Tensor& x, const Weight& weight, const HeadCap& cap, const HeadColumn* columns, Tensor& logits, HeadWinner* winners,
                     WorkspaceArena& workspace, cudaStream_t stream);

} // namespace infernix::ops
