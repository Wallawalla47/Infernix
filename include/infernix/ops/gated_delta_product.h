#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace infernix::ops {

// Mistral 5's Gated DeltaProduct geometry (docs/maintainer/mistral5_nano-design.md §9.1-9.2): 128-element query/key
// heads, 64-element value heads, three delta steps a token.
inline constexpr std::int32_t kGdpKeyDim   = 128;
inline constexpr std::int32_t kGdpValueDim = 64;
inline constexpr std::int32_t kGdpSteps    = 3;
// Mistral 5's GDP heads, the count gdp_gating registers.
inline constexpr std::int32_t kGdpHeads    = 24;

// The gating projection's rows over C columns: `decay` BF16 [H,C] (the checkpoint's `w_decay`) and `beta_logits` BF16
// [3H,C] (`w_beta`, rows h*3 + j). Each column's rows are contiguous, columns at any element stride of at least the
// row count, so both may be row slices of the one [4H,C] BF16 projection output (decay rows first, the converter's
// order). A_log and dt_bias are contiguous FP32 [H].
struct GdpGating {
    const Tensor& decay;
    const Tensor& beta_logits;
    const Tensor& A_log;
    const Tensor& dt_bias;
};

/**
 * Prepares the gates gated_delta_product reads from the gating projection's rows, for kGdpHeads heads over C columns:
 *
 *   g[h,t]      = -exp(A_log[h]) * softplus(decay[h,t] + dt_bias[h])
 *   beta[j,h,t] = sigmoid(beta_logits[3h+j,t])
 *
 * g is contiguous FP32 [H,C] and beta contiguous FP32 [3,H,C]. The arithmetic is gdn_gating's FP32 (the same bits as
 * gated_delta_product_batch_update's in-place evaluation); the oracle evaluates the formula in FP64 from the
 * represented inputs. No argument overlaps another. Captured launches are programmatic dependents of the projection.
 */
void gdp_gating(const GdpGating& gating, Tensor& g, Tensor& beta, cudaStream_t stream);

/// gated_delta_product's arithmetic. Direct: FP32 fused multiply-adds, a step at a time; a token's bits do not depend on how
/// calls split the tokens. Chunked: calls of at least kGdpChunkedMinTokens tokens run in chunks of 16 steps from the call's first
/// token on tensor cores (the gated delta rule's GdnChunkArithmetic::Compensated, under its criterion); shorter calls run
/// Direct. A sequence cut at multiples of 16 tokens into such calls gives the bits of one call; one cut elsewhere does not.
enum class GdpArithmetic : std::uint8_t { Direct, Chunked };
inline constexpr std::int32_t kGdpChunkedMinTokens = 32;

/**
 * Applies the Gated DeltaProduct recurrence independently for each head h (query/key and value heads correspond one to
 * one). Starting from S_h [64 value rows][128 keys], for each token t in increasing order:
 *
 *   alpha  = exp(g[h,t])
 *   for j = 0, 1, 2:  a = (j == 0 ? alpha : 1)
 *     kj    = normalize(k[:,j,h,t])
 *     delta = beta[j,h,t] * (v[:,j,h,t] - a * S_h * kj)
 *     S_h   = a * S_h + outer(delta, kj)
 *   ideal[:,h,t] = scale * S_h * normalize(q[:,h,t])
 *
 * where normalize(x) = x / sqrt(sum(x^2) + 1e-6) over each 128-element row: the decay applies once, on the first step,
 * and the readout follows the last. Shapes (innermost first), all contiguous: q BF16 [128,H,T]; k BF16 [384,H,T] (a
 * head's three keys in step order, as the checkpoint's `wk` rows h*384 + j*128 + d); v BF16 [192,H,T] (rows
 * h*192 + j*64 + d); g FP32 [H,T], the log decay; beta FP32 [3,H,T] (rows h*3 + j); out BF16 [64,H,T]; states FP32
 * [128,64,H]. `scale` is 1/sqrt(128). The direct arithmetic is FP32 with the state in registers for the whole call: each
 * step's delta and update are explicit FMAs, so a token's bits do not depend on how calls split the tokens, or on the
 * form (gated_delta_product_batch_update runs the same arithmetic). The oracle evaluates the recurrence in FP64 from
 * the represented inputs; the BF16 out is compared with it directly. T may be any positive value. state_in and
 * state_out may be disjoint or the same storage; no other arguments overlap either. Captured launches are
 * programmatic dependents that wait before reading any input.
 */
void gated_delta_product(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g, const Tensor& beta,
                         float scale, const Tensor& state_in, Tensor& state_out, Tensor& out, cudaStream_t stream,
                         GdpArithmetic arithmetic = GdpArithmetic::Direct);

/**
 * One token of gated_delta_product for B independent state-pool slots, with the same arithmetic. Its gates are
 * evaluated in place from the gating projection's rows with gdp_gating's arithmetic (decode needs no gating launch):
 * `gating` over C = B columns. q BF16 [128,H,1,B], k BF16 [384,H,1,B], v BF16 [192,H,1,B], out BF16 [64,H,1,B],
 * `states` FP32 [128,64,H,Slots], and the selectors device I32 [B], B in [1,8]. Row b reads source_state_slots[b] and
 * publishes its state to destination_state_slots[b]; a row's selectors may be equal (in place). Destination slots are
 * distinct across rows and none is another row's source. A row's bits equal gated_delta_product's for that token
 * with gdp_gating's gates.
 */
void gated_delta_product_batch_update(const Tensor& q, const Tensor& k, const Tensor& v, const GdpGating& gating,
                                      float scale, Tensor& states, const Tensor& source_state_slots,
                                      const Tensor& destination_state_slots, Tensor& out, cudaStream_t stream);

// The widest verification a record form takes (columns a row).
inline constexpr std::int32_t kGdpRecordMaxWidth = 64;

/**
 * The ReplaySSM verification block (docs/maintainer/replayssm-gdn.md) for B rows of W columns: row b runs
 * gated_delta_product over its columns [0, valid_columns[b]) (every column when valid_columns is null) from state-pool
 * slot initial_state_slots[b], with the same bits, and writes no state. Its gates are evaluated with gdp_gating's
 * arithmetic from `gating` over C = W B columns (row b's column t is column b W + t). It writes out BF16 [64,H,W,B]
 * (zero from a row's valid count on) and the raw records gdn_replay_fold replays: key_record BF16 [384,H,W,B] and
 * value_record BF16 [192,H,W,B] (the inputs' bits) and gate_record FP32 [4,H,W,B] ({g, beta_0, beta_1, beta_2}), the
 * shapes of a layer of GdnReplayRecords with steps 3 (GdnReplayRecords::layer). q [128,H,W,B], k [384,H,W,B] and
 * v [192,H,W,B] are contiguous, W in [2, kGdpRecordMaxWidth], B in [1,8], states FP32 [128,64,H,Slots],
 * valid_columns and initial_state_slots device I32 [B] (a count outside [0, W] is clamped to it). The records and out
 * overlap neither each other nor an input. Captured launches are programmatic dependents that wait before any read.
 */
void gated_delta_product_replay_record(const Tensor& q, const Tensor& k, const Tensor& v, const GdpGating& gating,
                                       float scale, const Tensor& states, const Tensor& valid_columns,
                                       const Tensor& initial_state_slots, Tensor& key_record, Tensor& value_record,
                                       Tensor& gate_record, Tensor& out, cudaStream_t stream);

/**
 * The verification-tree form: row b's columns are its tree's nodes (tree_rows I32 [kSpeculativeTreeRowWords, B], the
 * speculative-tree rows; a row with tree 0 is a chain of its valid prefix). Each live column's output equals
 * gated_delta_product's at the end of its root path from the row's initial slot, bit for bit; its records are its own
 * inputs, as the chain form's. Columns from the row's node count (a chain row's valid count) on are zero. The walk
 * computes every node once, keeping branch states in two shared-memory slots and rebuilding deeper nestings from the
 * initial state. W in [2, kSpeculativeTreeMaxNodes]; valid_columns is required; otherwise as the chain form.
 */
void gated_delta_product_replay_record(const Tensor& q, const Tensor& k, const Tensor& v, const GdpGating& gating,
                                       float scale, const Tensor& states, const Tensor& valid_columns,
                                       const Tensor& initial_state_slots, const Tensor& tree_rows,
                                       Tensor& key_record, Tensor& value_record, Tensor& gate_record, Tensor& out,
                                       cudaStream_t stream);

} // namespace infernix::ops
