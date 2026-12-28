#pragma once

#include "core/arena.h"
#include "core/tensor.h"
#include "core/weight.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace infernix::ops {

/**
 * Op: Certified head
 *
 * A vocabulary head's logits for draws that read a column's best rows alone: the rows that could be among them hold the whole head's own bits, for
 * certain, and every other row holds -infinity. A 5-bit copy of the head bounds each logit from above; the rows whose bound reaches a bar are computed
 * with the head itself. Nothing is estimated: a row is left out only when its bound proves that it cannot be drawn.
 *
 * Math / indexing:
 *   x is BF16 [K, T]. e[r,t] is the FP32 value ops::projection_fp32 gives row r and column t of `head`, bit for bit. For each column t let
 *     A_t   the rows r < valid_rows that exist for it (every one, or those its mask allows),
 *     k_t   ranks[t], s_t = slack[t] >= 0,
 *     b_t   the k_t-th largest e[r,t] over some subset F_t of A_t, or -infinity where F_t has fewer rows,
 *     c_t   b_t - |b_t| / 127 - s_t.
 *   logits[r,t] = e[r,t] for r in A_t with e[r,t] >= c_t and possibly for more rows of A_t, -infinity otherwise.
 *   So, as b_t is at most the k_t-th largest e[r,t] over the whole of A_t:
 *     (1) the k_t largest e[r,t] over A_t, and every row whose e[r,t] rounds to the same BF16 value as one of them, hold their exact values;
 *     (2) every row of A_t within s_t below the k_t-th largest does too.
 *   A draw from the best k_t rows (temperature, top-k <= k_t, top-p, min-p, a presence penalty of at most s_t, k_t - n rows after n bans) therefore reads
 *   what it would read from the whole head. A sampler that reads more than that (a normalizer over the vocabulary, top_logprobs beyond k_t) may not use it.
 *
 * Why a left-out row is below c_t (the bound; every quantity real unless fl() says otherwise):
 *   w is the row, w^ its copy, x^ the column's int8 copy, both by groups g of 64: w^[k] = (l[k] - 15.5) S_g with l in [0, 31], x^[k] = q[k] Y_g with
 *   |q| <= 127. Then w.x = w^.x^ + w^.(x - x^) + (w - w^).x, and by Cauchy-Schwarz, group by group and over the row,
 *     w.x <= sum_g [S_g Y_g sum_k (l[k] - 15.5) q[k] + R_g X_g] + N D,
 *   with R_g >= |w_g - w^_g|_2 (computed in FP64 at the fit, stored rounded up), X_g >= |x_g|_2, D >= |x - x^|_2 and N >= |w|_2 + |w - w^|_2 >= |w^|_2.
 *   The integer sums are exact. The remaining operations of the bound are at most 2 K / 64 + 8 FP32 roundings of values of magnitude at most 4 N X with
 *   X >= |x|_2, and e differs from w.x by at most K 2^-24 sum_k |w x| <= K 2^-24 N X (projection_fp32's contract): together under 2^-12 N X for
 *   K <= 8,192. The kernel adds 2^-9 N X. Hence u[r,t] >= e[r,t] for the computed bound u, and u < c_t proves e < c_t.
 *   A column that is not finite makes u and the comparison unordered; unordered rows are computed, never left out.
 *
 * Logical shapes:
 *   x BF16 [K, T], T in [1, kCertifiedHeadMaxColumns]; the head [V, K]; ranks I32 [T] and slack FP32 [T], both in device memory and read when the call
 *   runs (one captured graph serves every sampler); logits FP32 [V, T]. The screen's rows are V rounded up to a multiple of 16.
 *
 * Supported domain (certified_head_supported): bf16_p12 rows with K = 2048 and V a multiple of 16 (Qwen4-35B-A3B's head); and, without a copy, a SplitHead
 *   (Mistral 5 Nano's, below). Measured without a gain and left out: an 8-bit head of width 2048 beside its copy (Qwen4-35B-A3B Dense8), a 16-bit one beside
 *   offloaded experts (Qwen3.8-Flash-Next, the 8-bit 35B), and Inkling 2's, of whose rows thousands a column lie above the bar.
 *
 * Numeric: exact, as stated. The values are the whole head's bits; which further rows hold their exact value (instead of -infinity) may depend on the
 *   device and the call, and no draw above reads them.
 *
 * Effects: writes every element of logits. Execution: a fixed launch sequence for each T, capturable in a CUDA Graph.
 */
struct CertifiedHeadScreen {
    std::int32_t rows   = 0;      // a multiple of 16
    std::int32_t hidden = 0;      // K
    const void* blocks  = nullptr; // [rows / 16][K / 64] blocks of kCertifiedBlockBytes
    const float* norms  = nullptr; // [rows]: N

    [[nodiscard]] explicit operator bool() const noexcept { return blocks != nullptr; }
};

inline constexpr std::int32_t kCertifiedHeadMaxColumns = 16;
// Sixteen rows' 64 codes (a plane of the low four bits, then one of the top bits) and their S and R as binary16.
inline constexpr std::int32_t kCertifiedBlockBytes = 512 + 128 + 64;

[[nodiscard]] constexpr bool certified_head_width(std::int32_t hidden) noexcept { return hidden == 2048; }
[[nodiscard]] bool certified_head_supported(const Weight& head) noexcept;
// Device bytes of a head's screen: 5.5 bits a weight and four bytes a row.
[[nodiscard]] std::size_t certified_head_screen_bytes(std::int32_t head_rows, std::int32_t hidden);
// The screen view over `storage` (256-byte aligned, certified_head_screen_bytes long).
[[nodiscard]] CertifiedHeadScreen certified_head_screen(const void* storage, std::int32_t head_rows, std::int32_t hidden);
// Fits the copy to the head's own values and writes it to `storage`; returns when it is written.
void certified_head_fit(const Weight& head, void* storage, cudaStream_t stream);

// The rows that exist for each column: bit r % 32 of word r / 32 of masks[., slots[t]] (I32 [W, n], 32 W >= valid_rows), or every row where slots[t]
// (I32 [T]) is negative. Read each time the call runs.
struct CertifiedHeadRows {
    Tensor masks;
    Tensor slots;
};

[[nodiscard]] std::size_t certified_head_workspace_bytes(std::int32_t hidden, std::int32_t max_columns);

void certified_head_logits(const Tensor& x, const Weight& head, const CertifiedHeadScreen& screen, std::int32_t valid_rows, const Tensor& ranks,
                           const Tensor& slack, Tensor& logits, WorkspaceArena& workspace, cudaStream_t stream,
                           const CertifiedHeadRows* rows = nullptr);

/**
 * A q8_g32_fp16 head stored by bits: the top five of every code together, the low three apart. It takes the place of the row-split head, whose every bit it holds,
 * so the certified form costs 26 MB beside Mistral 5 Nano's 856 and not a copy of 555.
 *
 *   The weight k of a row is s (8 l + m - 128) with s the scale of its 32 values, l in [0, 31] the top five bits of its code plus 128 and m in [0, 7] the rest. The
 *   bound above holds with w^[k] = 8 s (l[k] - 15.5625), which is the weight with m at its middle, 3.5: of the 64 values of a group each half has its own s,
 *     w.x <= sum_g [sum over both halves of 8 s Y_g sum_k (l[k] - 15.5625) q[k] + R_g X_g] + N D,
 *   and 15.5625 sum_k q[k] is exact in FP32. That is one rounding a group more: 3 K / 64 + 8 of them stay under 2^-12 N X as well.
 *
 * split_head_logits gives every row the bits that projection_fp32 gives the row-split head (the lane sums of its SIMT kernels), at any T; so do the rows that
 * certified_head_logits computes.
 *
 * Supported domain (split_head_supported): row-split q8_g32_fp16 with K = 3072 and V a multiple of 16.
 */
struct SplitHead {
    std::int32_t rows   = 0;       // V
    std::int32_t hidden = 0;       // K
    const void* top     = nullptr; // [V / 16][K / 64] blocks: the top five bits, the scales and R
    const void* low     = nullptr; // [V / 16][K / 64] blocks: the low three bits
    const float* norms  = nullptr; // [V]: N

    [[nodiscard]] explicit operator bool() const noexcept { return top != nullptr; }
};

[[nodiscard]] bool split_head_supported(const Weight& head) noexcept;
[[nodiscard]] std::size_t split_head_bytes(std::int32_t rows, std::int32_t hidden);
// The view over `storage` (256-byte aligned, split_head_bytes long).
[[nodiscard]] SplitHead split_head(const void* storage, std::int32_t rows, std::int32_t hidden);
// Writes the row-split `head` to `storage` by bits; returns when it is written. The head is not read again.
void split_head_pack(const Weight& head, void* storage, cudaStream_t stream);
void split_head_logits(const Tensor& x, const SplitHead& head, Tensor& logits, cudaStream_t stream);
void certified_head_logits(const Tensor& x, const SplitHead& head, std::int32_t valid_rows, const Tensor& ranks, const Tensor& slack, Tensor& logits,
                           WorkspaceArena& workspace, cudaStream_t stream, const CertifiedHeadRows* rows = nullptr);

} // namespace infernix::ops
