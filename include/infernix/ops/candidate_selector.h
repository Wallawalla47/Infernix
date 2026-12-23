#pragma once

#include "core/tensor.h"
#include "core/arena.h"
#include "infernix/ops/sampling.h"
#include "infernix/ops/speculative_tree.h"

#include <cuda_runtime.h>

namespace infernix::ops {

// Capacity for every K/B pair in the inclusive intervals, K=1..15 and B=1..8.
[[nodiscard]] std::size_t candidate_selector_path_workspace_capacity_bytes(std::int32_t min_steps,
                                                                           std::int32_t max_steps,
                                                                           std::int32_t min_batch,
                                                                           std::int32_t max_batch);

/**
 * Op: candidate_selector_path
 *
 * For K in [1,15] and B in [1,8], the inputs are contiguous candidate_ids I32 [16,K,B],
 * unary_scores FP32 [16,K,B], projected_hidden BF16 [256,K,B], anchors I32 [B],
 * predecessor_codebook and successor_codebook BF16 [256,V] with V a registered vocabulary (Qwen3.8's
 * 248320, Inkling 2's 200058, Mistral 5 Nano's 262144), base_positions I32 [B], and a device-resident SamplingConfig[B].
 * Candidate rank is the fastest axis. The 16 candidate ids in each row are distinct, and all
 * candidate and anchor token ids lie in [0,V) (Qwen3.8's public domain [0,248077)); the registered
 * vocabulary, artifact binding, and top-16 producer establish that trusted value contract.
 *
 * Starting with predecessor=anchors[b], each position i in [0,K) computes:
 *
 *   edge[c] = unary_scores[c,i,b]
 *           + sum_r predecessor_codebook[r,predecessor]
 *                   * projected_hidden[r,i,b]
 *                   * successor_codebook[r,candidate_ids[c,i,b]],
 *
 * then, with edge_softcap > 0 (a selector trained with its softcap after the correction: incoai's
 * Inkling 2 drafter, selector_softcap_mode after_correction), edge[c] = edge_softcap *
 * tanh(edge[c] / edge_softcap) in FP32 before every use below; edge_softcap is finite and >= 0, and
 * 0 leaves the edges as they are.
 *
 * A row with configs[b].temperature<=0 selects the lowest candidate rank attaining max(edge) and
 * writes its exact one-hot distribution. A positive-temperature row writes the FP32 softmax of
 * edge/temperature over the candidates its request leaves, 0 at the others: in descending order of
 * the edges (equal ones by rank) the first top_k (top_k >= 1), and of these the ones before which
 * those ahead hold less than top_p of the first top_k's mass (top_p < 1) and whose weight is at least
 * min_p times the largest's (min_p > 0); the first always. These are sample()'s cuts on its
 * own law, so a draft is not spent on a token the target's draw would leave out. It then draws a
 * candidate with counter key
 * (configs[b].seed,base_positions[b]+i,kSamplePurposeDFlash2Proposal,i): the step i keeps a later
 * round's draft at the same position (a smaller step) off this uniform, which block verification's
 * outcome depends on. A positive-temperature row with configs[b].gumbel_max (verified by equality with
 * the target's Gumbel-max draw; sampling.h) instead takes the candidate maximizing log q + g, g the
 * Gumbel variate of (seed, base_positions[b]+i+1, kSamplePurposeGumbel, candidate id): the key its
 * verification column i gives that token (candidates ZH-01), so the draft equals the target's draw
 * whenever the target's draw is the drafter's own Gumbel winner.
 *
 * With couple_draws (a caller that verifies each draft by equality with sample()'s own draw at verify
 * column i, whose input position is base_positions[b]+i: Inkling 2), a positive-temperature row with
 * configs[b].full_vocabulary (whatever gumbel_max says, as in sample()) takes the candidate maximizing
 * edge/temperature + g, g that draw's noise at (seed, base_positions[b]+i+1, candidate id) (sampling.h):
 * the draft is the target's draw whenever that token is a candidate and the edges order it as the logits
 * do. It is an exact draw from q (Gumbel-max), so proposal_q is unchanged; other rows draw as above. The cuts
 * do not apply to it. The selected global id is written to drafts[i,b] and becomes the next predecessor. The Op
 * ignores all other SamplingConfig fields (the penalties and the mask) and never updates token_counts.
 *
 * drafts is contiguous I32 [K,B] and proposal_q is contiguous FP32 [16,K,B]. Both outputs are
 * completely overwritten. When `confidence` is non-null (contiguous FP32 [K,B]), it receives a
 * draft-length signal per draft that changes neither drafts nor proposal_q: for a greedy or coupled
 * row, the FP32 temperature-1 softmax over that position's 16 edges at the selected rank (the
 * drafter's own probability of draft i given the path before it); for a sampled uncoupled row, the
 * pilot's: at the row reached by taking the best edge at every step from the anchor, sum_r q_T(r)
 * q_1(r) over its 16 edges (q_T the row's law of proposal_q, q_1 the temperature-1 softmax: the
 * drawn rank's q_1 in expectation over the draw), a function of the context alone, so a width
 * chosen from it never depends on the draws it verifies (RX-01). Inputs, outputs, codebooks, and
 * the config array must be pairwise non-overlapping. The Op has no persistent state or internal
 * allocation. Caller workspace is transient and must not overlap any input or output.
 */
void candidate_selector_path(const Tensor& candidate_ids, const Tensor& unary_scores,
                             const Tensor& projected_hidden, const Tensor& anchors,
                             const Tensor& predecessor_codebook, const Tensor& successor_codebook,
                             const Tensor& base_positions, const SamplingConfig* configs,
                             Tensor& drafts, Tensor& proposal_q, Tensor* confidence,
                             WorkspaceArena& workspace, cudaStream_t stream, float edge_softcap = 0.0F,
                             bool couple_draws = false);

/**
 * Op: candidate_selector_lattice
 *
 * The law of every step of candidate_selector_path after every candidate of the step before, for a caller that takes its own tree of
 * drafts from it. The inputs are candidate_selector_path's (no softcap), K in [1,15] and B in [1,8]. With p the predecessor's rank
 * among step i-1's candidates (i = 0: the anchor alone, p = 0), edge[c] is candidate_selector_path's after that predecessor, bit
 * for bit. The configs' penalties are not read. law FP32 [16, 16, K, B] receives at [c, p, i, b]
 *
 *   softmax over c of edge[c],                                                         a row of temperature T <= 0;
 *   softmax over c in S of edge[c] + T g_c,                                            T > 0,
 *
 * g_c the noise sample() gives that id in a full_vocabulary draw of the token at base_positions[b] + i + 1 (kSamplePurposeDecode),
 * and S the support top_k, top_p and min_p leave of softmax(edge / T) over the sixteen. So the law orders the candidates as that
 * draw does where the edges stand for the target's logits, and is as sure as the edges are. Outside S, and for i = 0 and p > 0, it is
 * 0. A sampler that drafts from it changes no output: the verification keeps the target's own draw.
 */
void candidate_selector_lattice(const Tensor& candidate_ids, const Tensor& unary_scores, const Tensor& projected_hidden,
                                const Tensor& anchors, const Tensor& predecessor_codebook, const Tensor& successor_codebook,
                                const Tensor& base_positions, const SamplingConfig* configs, Tensor& law, cudaStream_t stream);

/**
 * Op: candidate_selector_tree
 *
 * Builds each row's verification tree over the K-position lattice of candidate_selector_path
 * (K in [1,15], B in [1,8], inputs as candidate_selector_path; shape.main_depth == K). W =
 * shape.nodes is the round's verification width. For a node v at depth i-1 the law of its
 * children over the 16 candidates of position i is q_v = softmax(edge(v's rank, .)/temperature),
 * the path walk's conditional law (the anchor row for v = 0).
 *
 * Every row first draws the main chain exactly as candidate_selector_path does (columns 1..K, bit
 * for bit). A row with current_extents[b] == W-1 is a tree row: it then adds side columns K+1..
 * best first until it holds W columns or no node can take another child. The next child of node
 * v has priority score(v) * E[law value of that child], where score(v) is the product of the law
 * values along v's path and the expectation is taken over the child's draw given v's earlier
 * children (the best untaken rank for greedy rows, which score with the temperature-1 law). The
 * winner's next child is drawn without replacement from q_v restricted to its untaken ranks with
 * counter key (seed, base+i-1, kSamplePurposeDFlash2Proposal, ((v+1) << 5) | j) for sibling j;
 * greedy rows take the best untaken rank. A child never exceeds depth K and a row never exceeds
 * shape.paths leaves. Since a child's priority is fixed before it is drawn, the tree's shape never
 * depends on a column's own token, which keeps recursive rejection sampling exact. With shape.free_chain a tree
 * row starts from the anchor alone and every column 1..W-1 is chosen so, a node's first child too (sibling 0 of the
 * counter key above), and a row below the tree's extent draws its main chain to that extent's column at most. A
 * positive-temperature row with configs[b].gumbel_max draws its main chain as candidate_selector_path's
 * gumbel_max rows do, and node v's next child is its law's untaken rank of the highest Gumbel score at the
 * child's verification key (seed, base+i, kSamplePurposeGumbel, candidate id) for a child at depth i: the
 * law's Gumbel top ranks in order, a draw without replacement. Such a row builds no transport shape.
 * edge_softcap applies to every edge as in candidate_selector_path (0: none). With couple_draws (a caller
 * that verifies each column by equality with sample()'s own draw at the column's produced position:
 * Inkling 2's path rows), a positive-temperature row with configs[b].full_vocabulary draws its main chain
 * as candidate_selector_path's couple_draws rows do, and node v's next child is its untaken rank of the
 * highest edge/temperature + g, g that draw's noise at (seed, base+i, candidate id) for a child at depth i
 * (sampling.h, candidate_selector_path's coupled key): the targets' likeliest draws in order, a draw
 * without replacement from q_v; such a row builds no transport shape. Without couple_draws a row without
 * gumbel_max draws with the proposal's counter keys whatever its full_vocabulary says. q_v has
 * candidate_selector_path's cuts, but for a transport row, whose children may have to pass them.
 * Where they leave no node a second child, the row is its main chain: one path, tree still 1.
 *
 * Outputs: drafts I32 [W-1,B]; column_candidates I32 [16,W-1,B] (the lattice candidates of the
 * column's position); proposal_q FP32 [16,W-1,B] holding the full q of the column's parent (a
 * one-hot of the drawn rank for greedy rows); tree_rows I32 [kSpeculativeTreeRowWords,B] (one
 * SpeculativeTreeRow per row: a chain row's nodes are its extent+1 chain columns); tree_masks I32
 * [W,B] (ancestor masks: bit a of column c is set iff a is c or an ancestor of c; columns past a
 * row's nodes see only themselves); valid_columns I32 [B] is set to each tree row's node count.
 */
void candidate_selector_tree(const Tensor& candidate_ids, const Tensor& unary_scores,
                             const Tensor& projected_hidden, const Tensor& anchors,
                             const Tensor& predecessor_codebook, const Tensor& successor_codebook,
                             const Tensor& base_positions, const Tensor& current_extents,
                             const SamplingConfig* configs, SpeculativeTreeShape shape,
                             Tensor& drafts, Tensor& column_candidates, Tensor& proposal_q,
                             Tensor& tree_rows, Tensor& tree_masks, Tensor& valid_columns,
                             WorkspaceArena& workspace, cudaStream_t stream, float edge_softcap = 0.0F,
                             bool couple_draws = false);

[[nodiscard]] std::size_t candidate_selector_tree_workspace_capacity_bytes(std::int32_t main_depth,
                                                                           std::int32_t min_batch,
                                                                           std::int32_t max_batch);

/**
 * Op: candidate_tree
 *
 * candidate_selector_tree over K independent positions, for a drafter that proposes each position
 * of its block on its own (DFlash): the edge of candidate c at position i is unary_scores[c,i,b]
 * whatever the predecessor, so the law of every child at position i is
 * softmax(unary_scores[.,i,b]/temperature). candidate_ids I32 [16,K,B] (distinct ids per position)
 * and unary_scores FP32 [16,K,B] are the position's top candidates and their scores (linear_topk);
 * base_positions, current_extents, configs, shape, the draws, their counter keys and every output
 * are as candidate_selector_tree's. The main chain is the path walk over these edges: a greedy row
 * takes each position's lowest rank attaining its maximum score, a sampled row draws from the
 * position's law with (seed, base+i, kSamplePurposeDFlash2Proposal, i); gumbel_max rows draw as
 * candidate_selector_tree's do. No workspace.
 */
void candidate_tree(const Tensor& candidate_ids, const Tensor& unary_scores,
                    const Tensor& base_positions, const Tensor& current_extents,
                    const SamplingConfig* configs, SpeculativeTreeShape shape, Tensor& drafts,
                    Tensor& column_candidates, Tensor& proposal_q, Tensor& tree_rows,
                    Tensor& tree_masks, Tensor& valid_columns, cudaStream_t stream);

/**
 * Op: candidate_chain_tree
 *
 * Extends a chain proposed before the round (MTP's) to a tree of leaves. For K in [1,15] and B in
 * [1,8], candidate_ids I32 [16,K,B] holds each chain position's 16 distinct candidates, laws FP32
 * [16,K,B] the normalized law each chain draft was drawn from (one-hot for greedy rows), and
 * scores FP32 [n,K,B] (n in [1,16]) the log-probabilities of candidate ranks 0..n-1, which rank a
 * greedy row's alternatives. drafts I32 [W-1,B] (W = shape.nodes, shape.main_depth == K) holds the
 * chain in its leading K columns on entry.
 *
 * A row with current_extents[b] == W-1 is a tree row. Its columns 1..K are the chain as proposed
 * (each draft at its rank among its position's candidates), and side columns K+1.. are added best
 * first until the row holds W columns or shape.paths leaves: every side column is a child of a
 * chain column v (depth v < K) and takes no children. Node v's law over position v+1's candidates
 * is the given law for sampled rows and the temperature-1 softmax of the scores (ranks >= n
 * excluded) for greedy rows; v's next child has priority score(v) * E[law value of that child]
 * with candidate_selector_tree's score, expectation, without-replacement draw and counter key
 * (seed, base_positions[b]+v, kSamplePurposeDFlash2Proposal, ((v+1) << 5) | j) for sibling j
 * (j >= 1); greedy rows take the best untaken rank. A tree row whose chain draft is absent from its
 * candidates takes no side column. Other rows are chain rows of their current_extents[b]+1 columns.
 *
 * Outputs: the side columns' drafts; column_candidates I32 [16,W-1,B] (the candidates of the
 * column's position); proposal_q FP32 [16,W-1,B] (a chain column's given law; a side column's
 * parent law for sampled rows, a one-hot of its rank for greedy rows); tree_rows, tree_masks and
 * valid_columns as candidate_selector_tree. The tree's shape never depends on a column's own
 * token, which keeps recursive rejection sampling exact over the given laws. No workspace.
 */
void candidate_chain_tree(const Tensor& candidate_ids, const Tensor& laws, const Tensor& scores,
                          const Tensor& base_positions, const Tensor& current_extents,
                          const SamplingConfig* configs, SpeculativeTreeShape shape, Tensor& drafts,
                          Tensor& column_candidates, Tensor& proposal_q, Tensor& tree_rows,
                          Tensor& tree_masks, Tensor& valid_columns, cudaStream_t stream);

} // namespace infernix::ops
