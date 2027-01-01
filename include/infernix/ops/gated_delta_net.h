#pragma once

#include "core/arena.h"
#include "core/device.h"
#include "core/tensor.h"
#include "infernix/ops/gated_rmsnorm.h"
#include "infernix/ops/packed_rows.h"
#include "infernix/ops/speculative_tree.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace infernix::ops {

/**
 * Returns the transient arena capacity required by gated_delta_net for the given geometry. It is
 * zero when the private implementation requires no transient storage. The state/head dimension is
 * fixed at 128; `value_heads` must be at least `qk_heads` and divisible by it. The query covers
 * every T in the inclusive interval and throws for an invalid profile or interval.
 */
[[nodiscard]] std::size_t gated_delta_net_workspace_capacity_bytes(std::int32_t qk_heads,
                                                                   std::int32_t value_heads,
                                                                   std::int32_t min_tokens,
                                                                   std::int32_t max_tokens);

/// gated_rmsnorm of a recurrence's output in the recurrence's own kernel: normed holds that Op's bits for (out, weight, gate, kind, eps),
/// with no launch between the recurrence and the reader of its normalized rows. The last block to end a value head's rows normalises them,
/// so out stays an operand: written, then read back.
///   weight BF16 [128]; gate (z) and normed BF16 of out's shape; arrivals I32 [Hv, B], zero before the first call and after every one,
///   for one call at a time (extra B capacity allowed). Head rows may be flattened as [128,Hv*T] or [128*Hv,T].
///   All contiguous, four-byte aligned, pairwise disjoint and separate from other operands. Positive finite eps.
struct GdnHeadNorm {
    Tensor weight, gate, normed, arrivals;
    RmsGate kind = RmsGate::Silu;
    float eps    = 0.0F;
};

// The chunked route's arithmetic (T at or above its minimum; shorter calls run the recurrent route
// either way). Compensated is the documented route below. Fp16Accumulate (the gdn-f16-accumulate fast
// path) requires normalize_qk: the private Q/K packet holds the normalized Q/K in FP16, and the chunk
// products of the state (the prediction K S^T, the readout Q S^T and the update K^T diag(suffix)
// Delta) take FP16 operands (S and the scaled Delta rounded to FP16) and accumulate each pair of
// k16 products (32 terms) in FP16 before adding it to an FP32 accumulator; the update's product is
// rounded once and added to the decayed FP32 state. The control products and the master state stay
// FP32. It runs the state products at the FP16-accumulate tensor rate.
enum class GdnChunkArithmetic : std::uint8_t { Compensated, Fp16Accumulate };

/**
 * Applies the Gated DeltaNet recurrence independently for each value head h. Let
 * G=value_heads/qk_heads; its Q/K head is qh=floor(h/G). Starting from S_h, for t in increasing
 * order:
 *
 *   alpha       = exp(g[h,t])
 *   delta       = beta[h,t] * (v[:,h,t] - alpha * S_h * k[:,qh,t])
 *   S_h         = alpha * S_h + outer(delta, k[:,qh,t])
 *   ideal[:,h,t] = scale * S_h * q[:,qh,t].
 *
 * Shapes/dtypes are contiguous q/k BF16 [128,Hqk,T], v/out BF16 [128,Hv,T], g/beta FP32 [Hv,T],
 * and state FP32 [128,128,Hv], where Hqk>=1, Hv>=Hqk, and Hv%Hqk==0. `scale` is 1/sqrt(128). The state
 * may instead be stored as FP16 (fp16-gdn-state): every form widens it exactly to its FP32 master
 * state, runs the same arithmetic, and rounds the published state to nearest FP16 once per call,
 * saturating at +-65504 (the oracle then starts from the represented FP16 state, and the published
 * state compares to the FP64 result within that rounding). In and out states share their dtype. When
 * `normalize_qk` is true, the recurrent implementation consumes raw q/k and applies
 * x / sqrt(sum(x^2) + 1e-6) independently to every 128-element row before using it. When false,
 * q/k are consumed as supplied. The oracle evaluates the complete recurrence and `ideal` naively
 * in FP64 from the represented inputs and FP32 initial state. The BF16 out is promoted and
 * compared directly with that result; output storage rounding belongs to the Op's numerical
 * criterion, not the oracle. The chunked route (GdnChunkArithmetic::Compensated) consumes the
 * represented BF16 Q/K and, with normalize_qk, each token's inverse norms, applied in FP32 after the
 * products, so no Q/K element is rounded. Every product accumulates in FP32 and the master state
 * remains FP32 throughout; the FP32 operands a tensor product rounds are carried at higher precision:
 * S as a BF16 pair (about 16 significant bits) in the prediction K S^T and the scaled Delta as a
 * BF16 pair in the state update, and the control-matrix products run in FP32 FMAs; the readout Q S^T
 * takes S rounded to BF16 (its output is stored in BF16). Scratch capacity is independent of
 * normalize_qk and of the arithmetic.
 * `execution` supplies the stream and physical SM count for launch decomposition.
 * Inputs and out do not overlap state or one another. `ws` supplies transient storage reported by
 * gated_delta_net_workspace_capacity_bytes; scratch is scoped to the call. T may be any positive
 * value.
 *
 * This overload reads and writes the same `ssm_state`, publishing the state after all T tokens.
 */
void gated_delta_net(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                     const Tensor& beta, float scale, bool normalize_qk, WorkspaceArena& ws,
                     Tensor& ssm_state, Tensor& out, DeviceExecutionView execution,
                     GdnChunkArithmetic arithmetic = GdnChunkArithmetic::Compensated);

/**
 * Distinct-state form of the same recurrence. `ssm_state_out` receives the final state;
 * `ssm_state_in` and `ssm_state_out` may be disjoint or exactly the same storage. No other
 * arguments may overlap either state.
 */
void gated_delta_net(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                     const Tensor& beta, float scale, bool normalize_qk, WorkspaceArena& ws,
                     const Tensor& ssm_state_in, Tensor& ssm_state_out, Tensor& out,
                     DeviceExecutionView execution,
                     GdnChunkArithmetic arithmetic = GdnChunkArithmetic::Compensated);

/**
 * One-token update for B independent state-pool slots. q/k are contiguous BF16 [128,Hqk,1,B],
 * v/out are BF16 [128,Hv,1,B], g/beta are FP32 [Hv,1,B], `ssm_states` is contiguous FP32 (or FP16)
 * [128,128,Hv,Slots], and both selector tensors are contiguous device I32 [B]. B is in [1,8].
 * Row b reads source_state_slots[b] and publishes the transition to
 * destination_state_slots[b]; selectors may be equal for an in-place row. Destination slots are
 * distinct across active rows. This form uses no arena allocation.
 */
void gated_delta_net_batch_update(const Tensor& q, const Tensor& k, const Tensor& v,
                                  const Tensor& g, const Tensor& beta, float scale,
                                  bool normalize_qk, Tensor& ssm_states,
                                  const Tensor& source_state_slots,
                                  const Tensor& destination_state_slots, Tensor& out,
                                  cudaStream_t stream);

/**
 * gated_delta_net_batch_update with the gates evaluated in the update from gdn_gating's inputs:
 * g = -exp(A_log) * softplus(a + dt_bias) and beta = sigmoid(b), with the same bits as gdn_gating
 * produces. a and b are BF16 [Hv, B] whose columns are contiguous at any element stride of at least
 * Hv (row slices of one control projection qualify); A_log and dt_bias are contiguous FP32 [Hv].
 */
void gated_delta_net_batch_update_gating(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& a,
                                         const Tensor& b, const Tensor& A_log, const Tensor& dt_bias, float scale,
                                         bool normalize_qk, Tensor& ssm_states, const Tensor& source_state_slots,
                                         const Tensor& destination_state_slots, Tensor& out, cudaStream_t stream,
                                         const GdnHeadNorm* norm = nullptr);

/**
 * Op: gated_delta_net_replay_record
 *
 * Evaluates B independent normalized Gated DeltaNet recurrences from absolute state-pool slots
 * without modifying any state. q/k are BF16 [128,Hq,T,B], v/out are BF16 [128,Hv,T,B], g/beta
 * are FP32 [Hv,T,B], and ssm_states is FP32 (or FP16) [128,128,Hv,S]. The ReplaySSM execution domain is
 * B=1..8 and T=2..16, plus B=1 and T=17..64, with Hq=16 and Hv in {32,48}.
 * scale is 1/sqrt(128).
 *
 * valid_columns is empty for dense rows or device I32 [B], with every caller-supplied extent in
 * [1,T]. initial_state_slots is device I32 [B] containing absolute slots in [0,S). For each valid
 * transition, key_record BF16 [128,Hq,T,B], value_record BF16 [128,Hv,T,B], and gate_record FP32
 * [2,Hv,T,B] receive bit-preserving copies of raw k, v, and {g,beta}. The invalid record suffix is
 * unchanged, while the invalid out suffix is exact BF16 zero. Inputs, state, records, and out are
 * pairwise non-overlapping. Valid outputs must be bit-identical to the normalized recurrent
 * execution from the same FP32 initial state and represented inputs; no independent FP64
 * comparison is needed to establish this record/snapshot equivalence.
 */
void gated_delta_net_replay_record(const Tensor& q, const Tensor& k, const Tensor& v,
                                   const Tensor& g, const Tensor& beta, float scale,
                                   const Tensor& ssm_states, const Tensor& valid_columns,
                                   const Tensor& initial_state_slots, Tensor& key_record,
                                   Tensor& value_record, Tensor& gate_record, Tensor& out,
                                   cudaStream_t stream);

// The widest call gated_delta_net_replay_record_conv takes.
inline constexpr std::int32_t kGdnReplayConvMaxWidth = 16;

/**
 * gated_delta_net_replay_record with its inputs' causal convolution and gates evaluated inside the same kernel:
 * bit for bit the composition causal_conv1d_silu_from_states_split (q, k and v from qkv's [q | k | v] channels and
 * conv_states' slot initial_state_slots[b], read only), gdn_gating (gdn_gating_direct when a_direct) and
 * gated_delta_net_replay_record over dense rows, without materializing q, k, v, g or beta.
 *
 * qkv is BF16 [C, T, B] with C = 2 * 128 Hq + 128 Hv (causal_conv1d's x), conv_weight BF16 [C, 4] and
 * conv_states BF16 [C, 3, S] (causal_conv1d's), all contiguous; a and b BF16 [Hv, T B] whose columns are
 * contiguous at any element stride of at least Hv (row slices of one control projection qualify); A_log (A itself
 * when a_direct) and dt_bias FP32 [Hv]. The rest as gated_delta_net_replay_record with no valid_columns. Domain:
 * gdn_gating's Hq = 16 and Hv = 48 (C = 10240), or Hv = 32 (C = 8192), T in [2, kGdnReplayConvMaxWidth], B in [1, 8].
 *
 * With `packed`, B is 1 and the T columns are those of packed->sequences rows (at most 8), one after another: row b runs over
 * [first[b], first[b + 1]) from slot initial_state_slots[b] (I32 [sequences]), and GdnHeadNorm::arrivals counts [Hv, sequences].
 */
void gated_delta_net_replay_record_conv(const Tensor& qkv, const Tensor& conv_weight, const Tensor& conv_states,
                                        const Tensor& a, const Tensor& b, const Tensor& A_log, const Tensor& dt_bias,
                                        bool a_direct, float scale, const Tensor& ssm_states,
                                        const Tensor& initial_state_slots, Tensor& key_record, Tensor& value_record,
                                        Tensor& gate_record, Tensor& out, cudaStream_t stream,
                                        const GdnHeadNorm* norm = nullptr, const PackedRows* packed = nullptr);

// How the tree form of gated_delta_net_replay_record computes its outputs.
enum class GdnTreeRecordRoute : std::uint8_t {
    // Each column's root path replayed as a chain: bit-identical to the chain Op.
    Walk,
    // FastPath::GdnTreeClosedForm: every column from the row's initial state and its ancestors'
    // deltas in closed form (one solve level per depth), FP32 in another order: within rounding of
    // the walk and the FP64 recurrence, not bit-identical. Rows wider than 16 columns walk (Walk's bits).
    ClosedForm,
};

/**
 * Verification-tree form of gated_delta_net_replay_record. tree_rows is I32
 * [kSpeculativeTreeRowWords,B] (one SpeculativeTreeRow per row), the physical width T is at most
 * kSpeculativeTreeMaxNodes and valid_columns is required. In a tree row (tree != 0) the output of
 * column c is the chain replay of the root path to c, from the row's initial state (with the Walk
 * route bit-identical to the chain Op evaluated on that path's columns alone), and each column's
 * records are the raw copies of its own inputs. A chain row is the chain Op over its valid prefix.
 * Outputs past a row's live columns are zero. The execution domain is the chain Op's; every live
 * column is computed once.
 */
void gated_delta_net_replay_record(const Tensor& q, const Tensor& k, const Tensor& v,
                                   const Tensor& g, const Tensor& beta, float scale,
                                   const Tensor& ssm_states, const Tensor& valid_columns,
                                   const Tensor& initial_state_slots, const Tensor& tree_rows,
                                   Tensor& key_record, Tensor& value_record, Tensor& gate_record,
                                   Tensor& out, cudaStream_t stream,
                                   GdnTreeRecordRoute route = GdnTreeRecordRoute::Walk);

} // namespace infernix::ops
