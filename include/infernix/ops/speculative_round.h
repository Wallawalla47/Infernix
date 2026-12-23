#pragma once

#include "core/tensor.h"
#include "infernix/ops/packed_rows.h"
#include "infernix/ops/sampling.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace infernix::ops {

inline constexpr int kSparseSpeculativeCandidates = 16;

struct SpeculativeAcceptExecutionEnvelope {
    // Execution promise: every row has temperature<=0, both penalties disabled and no token mask.
    // When false, the general route remains valid for any supported mixture of greedy and
    // stochastic rows.
    bool all_rows_greedy_without_penalties = false;
    // speculative_accept_sparse_drafts: sampled rows (temperature > 0 without Gumbel sampling)
    // accept their drafts by block verification (Sun et al., arXiv 2403.10444) instead of token by
    // token. The output distribution is the same and the expected accepted length at least the
    // token rule's; the drawn text differs. Greedy and Gumbel rows are unchanged.
    bool block_verification = false;
};

// Caller-owned transient capacity for every draft-count and batch-size pair in the inclusive
// domains. token_domain is the fixed sampling profile; invalid domains throw.
[[nodiscard]] std::size_t speculative_accept_greedy_drafts_workspace_capacity_bytes(
    std::int32_t token_domain, std::int32_t min_drafts, std::int32_t max_drafts,
    std::int32_t min_batch, std::int32_t max_batch);

/**
 * Op: speculative_prepare_verify_inputs
 *
 * Math / indexing:
 *   For row b and 0<=j<=K:
 *     verify_ids[j,b] = anchors[b]                         when j=0
 *                       drafts[j-1,b]                     when 0<j<=Pcur[b]
 *                       anchors[b]                        otherwise;
 *     positions[j,b]  = base_positions[b] + min(j,Pcur[b]).
 *
 * Logical shapes:
 *   All tensors are contiguous I32. anchors/base_positions/current_extents are [B], drafts is
 *   [K,B] with K>=1 and B>=1, and verify_ids/positions are [K+1,B]. Each current extent is in
 *   [0,K]. Inputs and outputs do not overlap.
 *
 * Effects:
 *   Writes every physical output element, including safe invalid-tail values. Inputs remain
 *   unchanged.
 *
 * Workspace:
 *   None.
 */
void speculative_prepare_verify_inputs(const Tensor& anchors, const Tensor& drafts,
                                       const Tensor& base_positions, const Tensor& current_extents,
                                       Tensor& verify_ids, Tensor& positions, cudaStream_t stream);

/**
 * Prepare only the target verification ids when the caller already owns the matching position
 * matrix. Shapes and id semantics are identical to speculative_prepare_verify_inputs; the
 * existing positions remain untouched.
 */
void speculative_prepare_verify_ids(const Tensor& anchors, const Tensor& drafts,
                                    const Tensor& current_extents, Tensor& verify_ids,
                                    cudaStream_t stream);

/**
 * Op: speculative_overlay_copy_proposals
 *
 * Math / indexing:
 *   For row b with copy_rows[b] != 0, 0<=j<K and 0<=s<S:
 *     drafts[j,b]       = copy_drafts[j,b];
 *     candidates[s,j,b] = copy_candidates[s,j,b]   when the sparse planes are present;
 *     proposal_q[s,j,b] = copy_q[s,j,b]            when the sparse planes are present.
 *   Every element of a row with copy_rows[b] == 0 is left unchanged.
 *
 * Logical shapes:
 *   All tensors are contiguous. copy_rows is I32 [B]; copy_drafts and drafts are I32 [K,B];
 *   copy_candidates and candidates are I32 [S,K,B]; copy_q and proposal_q are FP32 [S,K,B], with
 *   S = kSparseSpeculativeCandidates, K>=1 and B in [1,8]. The four sparse tensors are either all
 *   empty (deterministic-draft verifiers) or all present. Inputs and outputs do not overlap.
 *
 * Effects:
 *   Exact element copies; inputs remain unchanged. The row selection is read on the device, so one
 *   captured launch serves every mixture of copied and neural rows.
 *
 * Workspace:
 *   None.
 */
void speculative_overlay_copy_proposals(const Tensor& copy_rows, const Tensor& copy_drafts,
                                        const Tensor& copy_candidates, const Tensor& copy_q,
                                        Tensor& drafts, Tensor& candidates, Tensor& proposal_q,
                                        cudaStream_t stream);

/**
 * Op: speculative_one_hot_proposals
 *
 * Math / indexing:
 *   For row b with skip_rows[b] == 0 (every row when skip_rows is empty), 0<=j<K and 0<=s<S, with
 *   d = drafts[j,b]:
 *     candidates[s,j,b] = (d + s) mod token_domain;
 *     proposal_q[s,j,b] = 1 when s == 0, else 0.
 *   That is the sparse law of a deterministic draft (an argmax or copied token): sparse acceptance of
 *   it is the deterministic-draft verification. Rows with skip_rows[b] != 0 are left unchanged.
 *
 * Logical shapes:
 *   skip_rows I32 [B] or empty; drafts I32 [K,B]; candidates I32 [S,K,B] and proposal_q FP32
 *   [S,K,B], S = kSparseSpeculativeCandidates, K>=1, B in [1,8]; drafts in [0, token_domain) and
 *   token_domain > S. Contiguous; inputs and outputs do not overlap.
 *
 * Effects:
 *   Exact element writes. The row selection is read on the device.
 *
 * Workspace:
 *   None.
 */
void speculative_one_hot_proposals(const Tensor& skip_rows, const Tensor& drafts, std::int32_t token_domain,
                                   Tensor& candidates, Tensor& proposal_q, cudaStream_t stream);

/**
 * Op: speculative_accept_greedy_drafts
 *
 * Algorithm:
 *   Independently for each row b, greedy mode accepts the longest available draft prefix matching
 *   the per-column penalty-adjusted argmax and commits that argmax at the first mismatch (or the
 *   bonus column). With both penalties disabled, target_tokens is the exact raw-logit fast path.
 *   Sampling mode applies configs[b] to each valid verification column, accepts draft i with
 *   target probability p_i(draft_i), samples from the residual distribution on first rejection,
 *   and samples a bonus from column Pcur[b] when every available draft is accepted. The draft
 *   proposal distribution is one-hot at each greedy draft token.
 *   RNG domains are the speculative accept/correction/bonus SamplePurpose values and logical
 *   positions derived from the old length.
 *
 * Logical shapes:
 *   All Tensor storage is contiguous. target_tokens/licensed_tokens are I32 [K+1,B], drafts is
 *   I32 [K,B], logits is FP32 or BF16 [physical_rows,K+1,B], and current_extents/lengths/anchors/
 *   licensed_counts/accepted are I32 [B]. token_domain is in [1,physical_rows], K>=1, B>=1, and
 *   configs points to a device-resident SamplingConfig[B]. Tensor arguments, configs, and
 *   configs[b].token_counts do not overlap except for the explicitly mutated objects.
 *
 * Raw winners:
 *   target_tokens[:,b] is read only for a row with !(configs[b].temperature > 0) that has no
 *   penalties, reasoning exclusion or mask (sampling_adjusts in sampling_device.cuh): that row
 *   takes the raw route. For a row with temperature > 0 the words are never read or checked, so a
 *   caller whose every row has temperature > 0 may skip the argmax that produces them; the storage
 *   must still be a valid I32 [K+1,B] tensor, and its contents (stale or poisoned) change no output.
 *
 * Numeric:
 *   Sampling filtering, penalties, normalization, and RNG semantics are those of sampling.h.
 *   A verification column the Op selects from without a finite selection (sampling.h) sets
 *   *configs[b].nonfinite and selects token 0. On the raw target_tokens route a reached column
 *   (0..A) whose target's logit is not finite sets *configs[b].nonfinite; tokens are unchanged.
 *
 * Effects:
 *   For each row, let A be the accepted draft count and L=A+1. licensed_tokens[0:A,b] receives
 *   accepted drafts, licensed_tokens[A,b] receives the correction/bonus token, and the remaining
 *   physical slots are zero. licensed_counts[b]=L; accepted[b]=A; anchors[b] becomes the
 *   correction/bonus token; lengths[b]+=L. In every mode, each produced token increments
 *   configs[b].token_counts when that pointer is non-null. current_extents and all other inputs
 *   remain unchanged. Request statistics are
 *   deliberately outside this Op.
 *
 * Workspace:
 *   Caller-owned transient storage reported by
 *   speculative_accept_greedy_drafts_workspace_capacity_bytes().
 */
void speculative_accept_greedy_drafts(const Tensor& target_tokens, const Tensor& logits,
                                      const Tensor& drafts, const Tensor& current_extents,
                                      Tensor& lengths, Tensor& anchors, Tensor& licensed_tokens,
                                      Tensor& licensed_counts, Tensor& accepted,
                                      std::int32_t token_domain, const SamplingConfig* configs,
                                      WorkspaceArena& workspace, cudaStream_t stream);

// Caller-owned transient capacity over the inclusive draft-count and batch intervals.
// The raw-greedy execution envelope requires no workspace.
[[nodiscard]] std::size_t speculative_accept_sparse_drafts_workspace_capacity_bytes(
    std::int32_t token_domain, SpeculativeAcceptExecutionEnvelope envelope, std::int32_t min_drafts,
    std::int32_t max_drafts, std::int32_t min_batch, std::int32_t max_batch);

/**
 * Op: speculative_accept_sparse_drafts
 *
 * Algorithm:
 *   This is the variable-K, 16-candidate form of speculative rejection sampling.
 *   For row b, let P=clamp(current_extents[b],0,K). Only target columns 0..P are live.
 *   Greedy rows accept the longest prefix matching the penalty-adjusted target argmax,
 *   then emit that argmax as correction/bonus. Positive-temperature rows construct p
 *   using sampling.h penalties and filters. A live draft d is accepted with probability
 *   min(1,p(d)/q(d)); first rejection samples normalized max(p-q,0). After accepting all
 *   P drafts, the terminal token is sampled from target column P.
 *   With envelope.block_verification a non-Gumbel positive-temperature row instead runs block
 *   verification over its P drafts (with p_c, q_c column c's laws and d_c its draft):
 *     w_0 = 1, w_i = min(w_{i-1} p_{i-1}(d_{i-1}) / q_{i-1}(d_{i-1}), 1) (0 when q is 0);
 *     h_i = S_i / (S_i + 1 - w_i), S_i = sum_x max(w_i p_i(x) - q_i(x), 0), for i < P; h_P = w_P;
 *   the accepted count A is the largest i with u_i <= h_i, else 0, where u_i is
 *   (seed, L+i, kSamplePurposeSpeculativeBlockAccept, i): A depends on every u_i, so the keys are
 *   unique to the round (the token rule's (seed, L+i, kSamplePurposeSpeculativeAccept, 0) recur in
 *   the next round). The terminal is drawn from normalized max(w_A p_A - q_A, 0) when A < P
 *   (correction) and from p_P when A = P (bonus), with the token rule's keys. The drafts must be
 *   drawn with keys a later round does not reuse either (candidate_selector_path's and
 *   speculative_sample_sparse_drafts' step sub-keys), since A depends on every draft of the round.
 *
 * Logical shapes and registered profile:
 *   All Tensor storage is contiguous. target_tokens/licensed_tokens are I32 [K+1,B].
 *   logits is FP32 or BF16 [rows,K+1,B]; drafts is I32 [K,B]; candidate_ids is I32 [16,K,B];
 *   proposal_q is FP32 [16,K,B]. current_extents, round_lengths, round_anchors,
 *   licensed_counts, and accepted_drafts are I32 [B].
 *   target_tokens[:,b] is read only by a greedy row (temperature not above zero) without penalties,
 *   reasoning exclusion or mask, and by every row when all_rows_greedy_without_penalties is set. In
 *   a batch where every row has temperature > 0 its contents are unused (stale or poisoned words
 *   change no output) while the storage must remain a valid I32 [K+1,B] tensor.
 *   Registered (token_domain, rows) pairs are (248077,248320) and (262144,262144),
 *   with K=1..63 at B=1..8. Each live draft
 *   position has distinct global candidate ids in [0,token_domain). proposal_q is the
 *   normalized FP32 distribution used to draw that draft; the draft occurs with positive q.
 *   For greedy rows without penalties, live target_tokens are the unpenalized target argmax
 *   over the valid token domain, with lower ids breaking ties.
 *
 * Numeric:
 *   proposal_q is consumed directly; it is not reconstructed from selector scores or expanded to
 *   a dense vocabulary distribution. Target logits are interpreted through sampling.h. Column i's
 *   penalty overlay is drafts[0..i-1], because the column is consumed only after that prefix was
 *   accepted. RNG purposes are the speculative accept (block accept under block verification),
 *   correction and bonus domains and use logical positions derived from the old round length. A live column the Op selects from
 *   without a finite selection (sampling.h) sets *configs[b].nonfinite and selects token 0. On
 *   the raw target_tokens route a reached column (0..A) whose target's logit is not finite sets
 *   *configs[b].nonfinite; tokens are unchanged.
 *
 * Effects:
 *   Let A be the accepted draft count and L=A+1. licensed_tokens[0:A,b] receives accepted drafts,
 *   licensed_tokens[A,b] receives the correction/bonus token, and the physical tail is zero.
 *   licensed_counts[b]=L, accepted_drafts[b]=A, round_anchors[b] becomes the correction/bonus
 *   token, and round_lengths[b]+=L. These length/anchor values are provisional round buffers.
 *   configs and configs[b].token_counts are read-only; persistent token counts and model state are
 *   committed only after the caller chooses a final prefix of the licensed output. All other
 *   inputs remain unchanged.
 *
 * Execution:
 *   all_rows_greedy_without_penalties=true promises the matching device configs and enables the
 *   raw target_tokens route. A false flag selects the general route and supports mixed rows.
 *
 * Packed rows:
 *   With `packed` (B sequences over C columns), target_tokens is I32 [C] and logits [rows,C]: row b's target columns are those of
 *   sequence b, and current_extents[b] is below their number. Everything else keeps its shape and its K.
 *
 * Workspace:
 *   Caller-owned transient storage reported by
 *   speculative_accept_sparse_drafts_workspace_capacity_bytes().
 */
void speculative_accept_sparse_drafts(
    const Tensor& target_tokens, const Tensor& logits, const Tensor& drafts,
    const Tensor& candidate_ids, const Tensor& proposal_q, const Tensor& current_extents,
    Tensor& round_lengths, Tensor& round_anchors, Tensor& licensed_tokens, Tensor& licensed_counts,
    Tensor& accepted_drafts, std::int32_t token_domain, const SamplingConfig* configs,
    SpeculativeAcceptExecutionEnvelope envelope, WorkspaceArena& workspace, cudaStream_t stream,
    const PackedRows* packed = nullptr);

/**
 * Op: speculative_sample_sparse_drafts
 *
 * Algorithm:
 *   Draws column t's draft from a draft head's n most probable rows under configs[t] and writes
 *   the 16-candidate proposal speculative_accept_sparse_drafts verifies it with. A column with
 *   temperature<=0 drafts rank 0 with a one-hot q. Otherwise, over the ranks j < m, m = min(n,
 *   top_k) when top_k>0 and n otherwise:
 *     w[j] = exp((logprobs[j,t] - logprobs[0,t]) / temperature);
 *   the support is the ranks before the first with w[j] < min_p * w[0] (min_p>0), cut after the
 *   shortest prefix whose weight reaches top_p * sum_{j<m} w[j] (top_p<1), and at least rank 0;
 *   q[j] = w[j] / sum_{support} w. The draft is the first rank whose cumulative q exceeds
 *   u = sampling_uniform(seed, positions[t], kSamplePurposeDFlash2Proposal, draw), the last support
 *   rank if none does: a caller drawing several drafts at one position (chained steps at a clamped
 *   position) gives each its own `draw`. Penalties, masks and token_counts are not read: q is only
 *   the distribution the draft was drawn from, and the acceptance Op applies the sampler to the
 *   target.
 *
 * Logical shapes:
 *   rows I32 [n,T] and logprobs FP32 [n,T] hold column t's n most probable rows and their
 *   log-probabilities in descending order (top_logprobs), n in [1,16], T in [1,8]. token_ids, when
 *   non-null, is a device I32 table mapping a row to its token id (null: rows are token ids); the
 *   ids are distinct and in the acceptance Op's token domain. configs is a device-resident
 *   SamplingConfig[T]; positions is I32 [T]. Outputs: drafts I32 [T]; candidate_ids I32 [16,T] (the
 *   n ranks' token ids, then the smallest ids not among them, which get q = 0); proposal_q FP32
 *   [16,T]; confidence FP32 [T] when non-empty: logprobs[0,t]. Inputs and outputs do not overlap.
 *
 * Workspace:
 *   None.
 */
void speculative_sample_sparse_drafts(const Tensor& rows, const Tensor& logprobs,
                                      const std::int32_t* token_ids, const SamplingConfig* configs,
                                      const Tensor& positions, std::uint32_t draw, Tensor& drafts,
                                      Tensor& candidate_ids, Tensor& proposal_q, Tensor& confidence,
                                      cudaStream_t stream);

/**
 * Op: speculative_couple_sparse_drafts
 *
 * Algorithm:
 *   speculative_couple_drafts over a draft head's n best rows alone, for a head that yields no logits (a
 *   screened one). Column t drafts, over its ranks j < n, the first one maximizing
 *     (logprobs[j,t] - logprobs[0,t]) / configs[t].temperature + g(configs[t].seed, positions[t] + offset, id_j),
 *   g the full-vocabulary draw's Gumbel noise (sampling.h) and id_j the rank's token id: the noise the target's own
 *   draw gives that token at produced position positions[t] + offset. A column with temperature<=0 drafts rank 0. No
 *   other field of configs is read. The caller verifies the drafts by equality with the target's draws, so the
 *   temperature here only changes how often they agree.
 *
 * Logical shapes:
 *   rows I32 [n,T] and logprobs FP32 [n,T]: column t's n best rows and their log-probabilities in descending order,
 *   the first finite; n in [1,16], T in [1,8]. token_ids, when non-null, is a device I32 table mapping a row to its
 *   token id. configs is a device-resident SamplingConfig[T]; positions is I32 [T]. Outputs: drafts I32 [T], token
 *   ids; confidence FP32 [T] when non-empty, the drafted rank's log-probability. Inputs and outputs do not overlap.
 *
 * Workspace:
 *   None.
 */
void speculative_couple_sparse_drafts(const Tensor& rows, const Tensor& logprobs, const std::int32_t* token_ids,
                                      const SamplingConfig* configs, const Tensor& positions, std::int32_t offset,
                                      Tensor& drafts, Tensor& confidence, cudaStream_t stream);

/**
 * Op: speculative_couple_drafts
 *
 * Algorithm:
 *   Re-draws the deterministic (argmax) drafts of the rows the target verifies by equality with its
 *   own Gumbel-max draw (configs[r].gumbel_max with temperature > 0; sampling.h and the speculative
 *   acceptance Ops), so each is the target's draw whenever the target's draw is the drafter's own
 *   Gumbel winner (candidates ZH-01, QK-04). Column t is row t's draft. A coupled column builds
 *   sample()'s truncated support over logits[0..valid_rows-1, t] under configs[t]'s temperature,
 *   top_k, top_p and min_p, with no penalties, mask, open-reasoning exclusion or token counts (a
 *   draft reads no counts), and takes the support row maximizing
 *   sampling_gumbel_score(p, configs[t].seed, positions[t] + offset, id), id the row's token id
 *   (token_ids[row], or the row itself when token_ids is null), ties to the higher-probability row:
 *   the key the verification gives that token at the draft's column. A Gumbel-max pick is an exact
 *   draw from the drafter's truncated law, so only which draw is taken changes. Other columns, and a
 *   coupled column whose support has no finite value, keep drafts[t].
 *   With probability non-empty, a re-drawn column's probability[t] is multiplied by
 *   exp(l[new,t] - l[old,t]) (old: drafts[t] on entry): when it held the head's probability of the
 *   old row (argmax_with_probability), it then holds the new row's.
 *
 * Logical shapes:
 *   logits is contiguous BF16 or FP32 [physical_rows,T] with 256 < valid_rows <= physical_rows;
 *   drafts I32 [T] holds head rows in [0,valid_rows) (before any token id remap); probability FP32
 *   [T] or empty. configs is a device-resident SamplingConfig[T] and positions I32 [T]. token_ids,
 *   when non-null, is a device I32 table of valid_rows token ids.
 *
 * Workspace:
 *   speculative_couple_drafts_workspace_bytes(valid_rows, T) of caller-owned transient storage.
 */
[[nodiscard]] std::size_t speculative_couple_drafts_workspace_bytes(std::int32_t valid_rows, std::int32_t columns);
void speculative_couple_drafts(const Tensor& logits, std::int32_t valid_rows, const std::int32_t* token_ids,
                               const SamplingConfig* configs, const Tensor& positions, std::int32_t offset,
                               Tensor& drafts, Tensor& probability, WorkspaceArena& workspace,
                               cudaStream_t stream);

/**
 * Op: speculative_select_accepted_hidden
 *
 * Math / indexing:
 *   out[:,b] = hidden[:,selectors[b],b].
 *
 * Shape / numeric / effects:
 *   hidden is contiguous BF16 [D,T,B], selectors is contiguous I32 [B] with every value in [0,T),
 *   and out is distinct contiguous BF16 [D,B]. The Op exactly copies BF16 bits, writes all of out,
 *   and uses no workspace or other state.
 */
void speculative_select_accepted_hidden(const Tensor& hidden, const Tensor& selectors, Tensor& out,
                                        cudaStream_t stream);

/**
 * Op: proposal_remap_token_ids
 *
 * Math / indexing:
 *   proposal_tokens[i]' = id_map[proposal_tokens[i]] for every proposal token.
 *
 * Effects:
 *   Updates the contiguous non-empty I32 proposal_tokens vector in place; every input id is in
 *   [0,count), and id_map is a distinct device I32 array [count]. There is no workspace or other
 *   state side effect.
 */
void proposal_remap_token_ids(Tensor& proposal_tokens, const std::int32_t* id_map,
                              std::int32_t count, cudaStream_t stream);

} // namespace infernix::ops
