#pragma once

#include "core/arena.h"
#include "core/tensor.h"
#include "core/weight.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace infernix::ops {

/**
 * The selection rule both screened-head Ops share: per column, the head rows whose screen score
 * (below) lies within `margin` of the column's best screen score are rescored exactly, at most
 * `rescored` of them, the highest screen scores first (equal scores: the lower row first), and at
 * least `ranks` (the Op's required rows) even when fewer lie within the margin.
 *
 * The candidates are the screen's per-CTA lists: the screen's g CTAs (one per SM, at most 256) take
 * the head's 16-row items round-robin (item i to CTA i mod g) and each keeps, per column, its best 8 rows
 * r with r mod 16 < 8 and its best 8 others (at K = 5,120 its best 8 of all), so a row is a candidate only
 * when fewer than 8 rows of its CTA and half score above it. A CTA's items lie g * 16 rows apart: a run of
 * adjacent near-equal tokens, such as the digits, stays whole. The candidate set, and with it
 * every output, depends on the device's SM count, never on T or other columns.
 */
struct ScreenedHeadPolicy {
    float margin           = 5.0F;
    std::int32_t rescored  = 64; // a multiple of 32 in [32, 256]
};

// Columns the screened heads (screened_head_top, screened_head_logits) serve in one call (1..16).
inline constexpr std::int32_t kScreenedHeadMaxColumns = 16;
// The head widths built for Nano, Flash-Next, Inkling 2 Mini and Qwen4-35B-A3B.
[[nodiscard]] constexpr bool screened_head_width(std::int32_t hidden) noexcept {
    return hidden == 3072 || hidden == 2560 || hidden == 2304 || hidden == 2048;
}
// The width whose exact head is ops::linear's decode GEMV over BF16 rows, packed or not: its listed rows are rescored in that
// kernel's sums (a lane adds the 8-element chunks l, l + 32, ... in order, then the xor butterfly) at every column count.
inline constexpr std::int32_t kScreenedGemvHidden = 2304;
// The ranks screened_head_top returns per column (1..32: a DFlash2 selector's candidates).
inline constexpr std::int32_t kScreenedHeadMaxRanks = 32;

/**
 * Caller-owned transient capacity of screened_head_top and screened_head_logits for every column
 * count in [1, max_columns] and every head of at most `head_rows` rows, under `policy`. Invalid
 * intervals or policies throw. `packed_hidden` is the width K of a bf16_p12 head given to
 * screened_head_logits (its listed rows are unpacked here), 0 for every other head and at kScreenedGemvHidden.
 */
[[nodiscard]] std::size_t screened_head_workspace_bytes(std::int32_t head_rows, std::int32_t max_columns,
                                                        const ScreenedHeadPolicy& policy = {},
                                                        std::int32_t packed_hidden = 0);

/**
 * Op: Screened head top rows
 *
 * Math / indexing:
 *   x is BF16 [K, T]; `head` is the exact head [R, K] and `screen` its 2-bit copy [R, K]. Let
 *     e[r,t] = sum_k w[r,k] * x[k,t]     (the exact head's logit, projection_fp32's arithmetic),
 *     s[r,t] = sum_g S[r,g] * Sx[t,g] * sum_{k in g} c[r,k] * q[k,t]
 *   the screen score, with c and S the copy's signed codes and FP16 group scales, and q[., t] the
 *   column quantized to int8 per 64-group g with FP32 scale Sx[t,g] = max|x[g,t]| / 127. For each
 *   column t let P_t be the rows r < valid_rows the policy selects by s[., t] (with ranks = n).
 *   rows[0..n-1, t] are the n rows of P_t with the largest bf16(e[r,t]), in descending order, equal
 *   values in ascending row order, and
 *     logprobs[j,t] = bf16(e[rows[j,t],t]) - L_t,
 *     L_t = log( sum_{r in P_t} exp(bf16(e[r,t])) + exp(v_t / 2) sum_{r < valid_rows, r not in P_t} exp(s[r,t]) ),
 *   the log-normalizer with the rows outside P_t at their screen scores raised by v_t / 2, the mean of
 *   (bf16(e[r,t]) - s[r,t])^2 over the rows of P_t other than its four largest bf16(e) (ranks order),
 *   capped at 4, or 0 when fewer than 8 such rows remain: the screen's residual e - s is about
 *   independent of s, so E[exp(e) | s] = exp(s + v / 2). When `row_ids` is non-empty,
 *   tokens[t] = row_ids[rows[0,t]].
 *
 * Logical shapes:
 *   x BF16 [K, T] with screened_head_width(K) and T in [1, 16]; head and screen [R, K] with R a positive multiple
 *   of 16; 1 <= valid_rows <= R; rows I32 [n, T], logprobs FP32 [n, T], n = ranks in [1, 32]; row_ids
 *   I32 [R] and tokens I32 [T], both empty or both present.
 *
 * Supported domain:
 *   head: row-split q4_g64_fp16 (a proposal head). screen: row-split q2_g64_fp16 of the same rows.
 *   The scalar token stores accept any I32-aligned slot in a packed draft sequence.
 *   Weight planes and other tensors are 16-byte aligned.
 *
 * Numeric:
 *   e[r,t] for every row of P_t carries exactly projection_fp32's bits for that row and column (the
 *   same summation order at every T). rows equal the exact head's top n rows (argmax and
 *   top_logprobs over every row of bf16(e)) whenever those rows lie in P_t; s[., t] and with it P_t
 *   depend on column t alone. L_t is an approximation of the exact head's log-normalizer.
 *
 * Effects:
 *   Writes rows, logprobs and (when present) tokens; preserves every input. Outputs overlap neither
 *   the inputs nor each other.
 *
 * Workspace:
 *   screened_head_workspace_bytes(R, T, policy).
 *
 * Execution:
 *   A fixed launch sequence for each T: capturable in a CUDA Graph and replayable.
 */
void screened_head_top(const Tensor& x, const Weight& head, const Weight& screen, std::int32_t valid_rows,
                       const ScreenedHeadPolicy& policy, Tensor& rows, Tensor& logprobs, const Tensor& row_ids,
                       Tensor& tokens, WorkspaceArena& workspace, cudaStream_t stream);

/**
 * Op: Screened head candidates
 *
 * A block drafter's sixteen candidates per column, in linear_topk's form, from the rows screened_head_top rescores.
 *
 * Math / indexing:
 *   With e, s and P_t as for screened_head_top (valid_rows = R, ranks = 16), let r_0..r_15 be the 16 rows of P_t with the
 *   largest e[r,t], in descending order, equal values in ascending row order. candidate_ids[j,t] = row_ids[r_j] and
 *   candidate_scores[j,t] = e[r_j,t], unrounded and without a normalizer (a softmax over a column's candidates takes none). With
 *   an empty `row_ids` the ids are the rows.
 *
 * Logical shapes:
 *   x, head and screen as for screened_head_top; row_ids I32 [R] or empty; candidate_ids I32 and candidate_scores FP32, contiguous
 *   [16, T]. At kScreenedGemvHidden the head is bf16_p12 or contiguous BF16 rows [V, K] instead, V <= R < V + 16: the screen's
 *   rows from V on are no candidates.
 *
 * Numeric:
 *   candidate_scores carry projection_fp32's bits (at kScreenedGemvHidden ops::linear's). They are the exact head's sixteen best wherever those rows lie in P_t. A
 *   column's candidates depend on that column and the device's SM count alone.
 *
 * Effects, workspace and execution: as for screened_head_top.
 */
void screened_head_candidates(const Tensor& x, const Weight& head, const Weight& screen, const ScreenedHeadPolicy& policy,
                              const Tensor& row_ids, Tensor& candidate_ids, Tensor& candidate_scores,
                              WorkspaceArena& workspace, cudaStream_t stream);

/**
 * What a device word makes of a screened_head_logits call each time it runs, so one captured graph serves rounds that take an
 * argmax and rounds that draw from the best rows. word (I32 [1]) = 0: the call as described above, under its own policy.
 * word != 0: logits[r,t] = e[r,t] for r in P_t and -infinity otherwise, with P_t selected under `policy` here and at least
 * `ranks` rows (of the screen's listed ones). A draw that reads a column's best n rows alone is then the exact head's wherever
 * those n rows lie in P_t. policy.rescored is at least the call's; the workspace is screened_head_workspace_bytes' for it.
 */
struct ScreenedHeadDraw {
    Tensor word;
    ScreenedHeadPolicy policy;
    std::int32_t ranks = 1;
};

/**
 * The rows that exist for each column of a screened_head_logits call: bit r % 32 of word r / 32 of masks[., slots[t]] (I32 [W, n],
 * 32 W >= valid_rows), or every row where slots[t] (I32 [T]) is negative. P_t is chosen among the column's rows, its margin counts
 * from the best of them, and the logits of all others are -infinity. Read each time the call runs, as ScreenedHeadDraw::word.
 */
struct ScreenedHeadRows {
    Tensor masks;
    Tensor slots;
};

/**
 * Op: Screened head logits
 *
 * Math / indexing:
 *   With e, s and P_t as for screened_head_top (P_t chosen among the rows r < valid_rows, ranks 1):
 *     logits[r,t] = e[r,t] for r in P_t, s[r,t] otherwise.
 *   With `terms` (FP32 [R, T], an adapter's addend to every logit), s and P_t are those of fl32(s[r,t] + terms[r,t]), and e[r,t] is fl32(e[r,t] + terms[r,t]).
 *
 * Logical shapes:
 *   x BF16 [K, T] with screened_head_width(K) and T in [1, 16]; head [R, K] and screen [R, K] with R a positive
 *   multiple of 16; logits FP32 [R, T]; 1 <= valid_rows <= R.
 *
 * Supported domain:
 *   head: BF16 rows (`bf16_head`, row-major [R, K]: a BF16 tensor [K, R]) with `head` empty, or a
 *   row-split q8_g32_fp16 or bf16_p12 `head` with `bf16_head` empty. screen: row-split q2_g64_fp16 of the same
 *   rows.
 *
 * Numeric:
 *   For r in P_t, logits[r,t] carries exactly projection_fp32's bits for that row and column (its
 *   route for a T-column call; for a bf16_p12 head, its unpacked BF16 rows' route; at kScreenedGemvHidden ops::linear's, and there
 *   head and logits may have up to fifteen rows fewer than the screen). The argmax over r < valid_rows of bf16(logits[., t]) equals the
 *   exact head's whenever its row lies in P_t and no screen score outside P_t exceeds it.
 *
 * Effects:
 *   Writes every element of logits; preserves every input.
 *
 * Workspace:
 *   screened_head_workspace_bytes(R, T, policy), with packed_hidden = K for a bf16_p12 head.
 *
 * Execution:
 *   A fixed launch sequence for each T: capturable in a CUDA Graph and replayable.
 */
void screened_head_logits(const Tensor& x, const Tensor& bf16_head, const Weight& head, const Weight& screen,
                          std::int32_t valid_rows, const ScreenedHeadPolicy& policy, Tensor& logits,
                          WorkspaceArena& workspace, cudaStream_t stream, const ScreenedHeadDraw* draw = nullptr,
                          const Tensor* terms = nullptr, const ScreenedHeadRows* rows = nullptr); // terms or rows, not both

/**
 * screened_head_logits without its estimates, for a draw over a filtered support: logits[r,t] = e[r,t] for r in P_t,
 * -infinity otherwise, and counts[t] = |P_t| (I32 [T]). counts[t] < policy.rescored says that every listed row
 * within the margin is in P_t. At policy.rescored the support may be cut, and the caller computes the whole head.
 * P_t holds at least `ranks` rows (1 to policy.rescored) where the screen lists as many: a draw that reads a column's best n
 * rows alone asks for n or more.
 * With `allowed` (I32 [W, T], 32 W >= R, bit r % 32 of word r / 32 of column t; K = 3,072 alone) only the rows
 * whose bit is set exist: P_t is chosen among them, its margin counts from the best of them, and counts[t] = 0 where none is set.
 * The other operands, the workspace and the execution are screened_head_logits'.
 */
void screened_head_support(const Tensor& x, const Tensor& bf16_head, const Weight& head, const Weight& screen,
                           std::int32_t valid_rows, const ScreenedHeadPolicy& policy, Tensor& logits, Tensor& counts,
                           WorkspaceArena& workspace, cudaStream_t stream, std::int32_t ranks = 1, const Tensor* allowed = nullptr);

/**
 * screened_head_logits' rescored rows alone, without the logits of the others: per column t, the rows
 * P_t as screened_head_logits chooses them but with at least `ranks` of them (the screen's largest
 * listed scores, at most policy.rescored), and their exact logits.
 *
 * Logical shapes:
 *   x, head and screen as for screened_head_logits; rows I32 [cap, T], logits FP32 [cap, T] and
 *   counts I32 [T] with cap = policy.rescored; 1 <= ranks <= cap.
 *
 * Math / indexing:
 *   counts[t] = |P_t|; rows[i, t] for i < counts[t] lists P_t (in list order) and logits[i, t] is its
 *   exact logit e[rows[i, t], t] (lane l sums chunks l, l + 32, ... of eight weights in order, then the
 *   xor butterfly). Entries past counts[t] repeat the first row and its logit.
 *   With an empty `logits` (no data) the call lists P_t alone and reads neither head: a caller that scores
 *   the rows itself (a shortlist's rows against the whole vocabulary's head).
 *
 * Workspace:
 *   screened_head_workspace_bytes(R, T, policy).
 *
 * Execution:
 *   A fixed launch sequence for each T: capturable in a CUDA Graph and replayable.
 */
void screened_head_rows(const Tensor& x, const Tensor& bf16_head, const Weight& head, const Weight& screen,
                        std::int32_t valid_rows, std::int32_t ranks, const ScreenedHeadPolicy& policy, Tensor& rows,
                        Tensor& logits, Tensor& counts, WorkspaceArena& workspace, cudaStream_t stream);

// The widths of the screened top-sixteen heads (Qwen3.8-27B's and Muse Glimmer 1.5's hidden) and their candidates per
// column.
inline constexpr std::int32_t kScreenedTopkHidden     = 5120;
inline constexpr std::int32_t kScreenedTopkWideHidden = 6656;
inline constexpr std::int32_t kScreenedTopkCandidates = 16;

[[nodiscard]] constexpr bool screened_topk_width(std::int32_t width) noexcept {
    return width == kScreenedTopkHidden || width == kScreenedTopkWideHidden;
}

// The widths screened_head_fit fits: the screened top sixteen's (6,656, 5,120) and screened_head_top's (3,072, 2,560, 2,304, 2,048).
[[nodiscard]] constexpr bool screened_head_fit_width(std::int32_t width) noexcept {
    return screened_topk_width(width) || screened_head_width(width);
}

/**
 * Device bytes of a screen of `rows` rows (a positive multiple of 16) and `width` columns (screened_head_fit_width):
 * its row-split q2_g64_fp16 codes (rows x width / 4 bytes), then, 256-aligned, its binary16 scales (rows x width / 64).
 */
[[nodiscard]] std::size_t screened_head_screen_bytes(std::int32_t rows, std::int32_t width);

// The screen [rows, width] over `storage` (screened_head_screen_bytes(rows, width) bytes, 16-byte aligned).
[[nodiscard]] Weight screened_head_screen(void* storage, std::int32_t rows, std::int32_t width);

/**
 * Op: Screened head fit
 *
 * Math:
 *   For each row r and 64-weight group g of `head` (dequantized: FP8 codes times the row scale, q8 codes times
 *   their group scale, or NVFP4 E2M1 codes times their block's E4M3 scale, times the matrix coefficient
 *   nvfp4_a16_alpha in one rounded FP32 product), w the group's values and m = max |w|: the binary16 scale s of
 *   least squared error sum (w - c s)^2, with codes c = clamp(rint(w * fl32(1 / s)), -2, 1), among the binary16
 *   roundings of +-m (0.300 + 0.025 i), i in [0, 28], and of the least-squares scale of the codes at s = m (the first
 *   of equal errors wins; a zero group keeps s = 0); then the screen holds the codes c and the scale
 *   binary16(s sqrt(|w|^2 / <w, c s>)) (s kept where the overlap is not positive or that scale is not finite):
 *   the converter's grouped_mse_norm with fewer candidates.
 *
 * Domain:
 *   head: FP8_E4M3FN_ROW_BF16 / FP8_E4M3FN_ROW_F32 [R, 5120], row-split Q8_G32_FP16 [R, 5120], or NVFP4
 *   block_scale_k16_m128x4 [R, 5120] (R a multiple of 128); screen: screened_head_screen over storage of the
 *   head's R rows (a multiple of 16).
 *
 * Effects:
 *   Writes every code and scale of `screen`; preserves the head. One launch; deterministic.
 */
void screened_head_fit(const Weight& head, const Weight& screen, cudaStream_t stream);
// (Domain, at every width: head [R, K] and screen [R, K] with K = 6,656, 5,120, 3,072, 2,560, 2,304 or 2,048 (screened_head_fit_width);
// also contiguous BF16 rows, whose values are the weights themselves;
// an NVFP4 head's K a multiple of 64, or an nvfp4_mul nvfp4_rg16_v1 head, its coefficient the matrix's multiplier. A 3,072-, 2,560- or 2,048-wide screen is the one screened_head_top and
// screened_head_logits read: a load-time fit of a head the artifact stores no screen/output_head for.)

/**
 * Caller-owned transient capacity of screened_head_topk for every column count in [1, max_columns]
 * (max_columns >= 1) under `policy`.
 */
[[nodiscard]] std::size_t screened_head_topk_workspace_bytes(std::int32_t max_columns,
                                                            const ScreenedHeadPolicy& policy = {});

/**
 * Op: Screened head top sixteen (5,120 and 6,656 wide)
 *
 * Math / indexing:
 *   K = 5120 or 6656. x is BF16 [K, T]; `head` [R, K] and `screen` its fit (screened_head_fit). With
 *     e[r,t] = sum_k w[r,k] x[k,t]     (w the head's dequantized rows; FP32 sums in the Op's fixed order),
 *   s[r,t] the screen score (screened_head_top's form at this K) and P_t the rows r < valid_rows the policy selects
 *   by s[., t] (ranks = 16; the screen's g CTAs each keep their best 8 rows per column), candidate_ids[0..15, t] are
 *   the 16 rows of P_t with the largest e[r,t], in descending order, equal values in ascending row order, and
 *   candidate_scores[j,t] = e[candidate_ids[j,t], t].
 *
 * Logical shapes:
 *   x BF16 [K, T] with T >= 1; candidate_ids I32 and candidate_scores FP32, contiguous [16, T] (rank fastest, as
 *   ops::linear_topk); 16 <= valid_rows <= R.
 *
 * Supported domain:
 *   head: FP8_E4M3FN_ROW_BF16 / FP8_E4M3FN_ROW_F32, row-split Q8_G32_FP16 or Q8_G128_FP16, NVFP4 block_scale_k16_m128x4, or nvfp4_mul
 *   nvfp4_rg16_v1, [R, K];
 *   screen: its screened_head_screen. Tensors and planes 16-byte aligned. x finite.
 *   The sixteen candidates are distinct rows only when P_t holds at least sixteen rows. Each screen CTA keeps at most
 *   8 rows a column from the 16-row items it streams, so a small valid_rows can give fewer (valid_rows = 16 is one
 *   item, one CTA, 8 rows): the column's last candidate then repeats with a score of minus infinity. A model's
 *   vocabulary (hundreds of thousands of rows over every CTA) always fills P_t; ops::candidate_selector, the callers'
 *   consumer, requires distinct ids. A column whose screen scores are all non-finite (x not finite) is outside the
 *   domain: its candidates are unspecified.
 *
 * Numeric:
 *   The candidates equal the head's exact top sixteen (linear_topk's, up to its own FP32 summation order) whenever
 *   those rows lie in P_t. s[., t] and P_t depend on column t alone and on the device's SM count, never on T or other
 *   columns; the scores are deterministic. A draft proposal's candidates: no logit of the model reads them.
 *
 * Effects:
 *   Writes both outputs; preserves every input. Outputs overlap neither the inputs nor each other.
 *
 * Workspace:
 *   screened_head_topk_workspace_bytes(T, policy).
 *
 * Execution:
 *   ceil(T / 32) + 2 launches for each T, ceil(T / 24) + 2 at 6656 (the screen in passes, each reading the whole screen,
 *   then the rescore and the ranks): capturable in a CUDA Graph and replayable.
 */
void screened_head_topk(const Tensor& x, const Weight& head, const Weight& screen, std::int32_t valid_rows,
                        const ScreenedHeadPolicy& policy, Tensor& candidate_ids, Tensor& candidate_scores,
                        WorkspaceArena& workspace, cudaStream_t stream);

} // namespace infernix::ops
