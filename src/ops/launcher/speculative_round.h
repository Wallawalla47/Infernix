#pragma once

#include "core/tensor.h"
#include "infernix/ops/sampling.h"
#include "infernix/ops/speculative_tree.h"

#include <cuda_runtime.h>

namespace infernix::ops::detail {

void speculative_prepare_verify_inputs_launch(const Tensor& anchors, const Tensor& drafts,
                                              const Tensor& base_positions,
                                              const Tensor& current_extents, Tensor& verify_ids,
                                              Tensor& positions, cudaStream_t stream);
void speculative_prepare_verify_ids_launch(const Tensor& anchors, const Tensor& drafts,
                                           const Tensor& current_extents, Tensor& verify_ids,
                                           cudaStream_t stream);
void speculative_overlay_copy_proposals_launch(const Tensor& copy_rows, const Tensor& copy_drafts,
                                               const Tensor& copy_candidates, const Tensor& copy_q,
                                               Tensor& drafts, Tensor& candidates,
                                               Tensor& proposal_q, cudaStream_t stream);
void speculative_one_hot_proposals_launch(const Tensor& skip_rows, const Tensor& drafts, std::int32_t token_domain,
                                          Tensor& candidates, Tensor& proposal_q, cudaStream_t stream);

void speculative_couple_sparse_drafts_launch(const Tensor& rows, const Tensor& logprobs, const std::int32_t* token_ids,
                                             const SamplingConfig* configs, const Tensor& positions,
                                             std::int32_t offset, Tensor& drafts, Tensor& confidence,
                                             cudaStream_t stream);

void speculative_sample_sparse_drafts_launch(const Tensor& rows, const Tensor& logprobs,
                                             const std::int32_t* token_ids,
                                             const SamplingConfig* configs, const Tensor& positions,
                                             std::uint32_t draw, Tensor& drafts,
                                             Tensor& candidate_ids, Tensor& proposal_q,
                                             Tensor& confidence, cudaStream_t stream);

[[nodiscard]] std::size_t speculative_couple_drafts_workspace_exact_bytes(std::int32_t valid_rows,
                                                                         std::int32_t columns);
void speculative_couple_drafts_launch(const Tensor& logits, std::int32_t valid_rows, const std::int32_t* token_ids,
                                      const SamplingConfig* configs, const Tensor& positions, std::int32_t offset,
                                      Tensor& drafts, Tensor& probability, DeviceSpan workspace, cudaStream_t stream);

void speculative_accept_greedy_drafts_launch(const Tensor& target_tokens, const Tensor& logits,
                                             const Tensor& drafts, const Tensor& current_extents,
                                             Tensor& lengths, Tensor& anchors,
                                             Tensor& licensed_tokens, Tensor& licensed_counts,
                                             Tensor& accepted, std::int32_t token_domain,
                                             const SamplingConfig* configs, DeviceSpan workspace,
                                             cudaStream_t stream);

void speculative_accept_sparse_drafts_launch(
    const Tensor& target_tokens, const Tensor& logits, const Tensor& drafts,
    const Tensor& candidate_ids, const Tensor& proposal_q, const Tensor& current_extents,
    Tensor& round_lengths, Tensor& round_anchors, Tensor& licensed_tokens, Tensor& licensed_counts,
    Tensor& accepted_drafts, std::int32_t token_domain, const SamplingConfig* configs,
    bool raw_greedy, bool block_verification, DeviceSpan workspace, cudaStream_t stream,
    const PackedRows* packed);

void speculative_prepare_tree_verify_inputs_launch(const Tensor& anchors, const Tensor& drafts,
                                                   const Tensor& base_positions,
                                                   const Tensor& tree_rows, Tensor& verify_ids,
                                                   Tensor& positions, Tensor& rope_positions,
                                                   cudaStream_t stream);

void speculative_accept_sparse_tree_launch(
    const Tensor& target_tokens, const Tensor& logits, const Tensor& drafts,
    const Tensor& candidate_ids, const Tensor& proposal_q, const Tensor& current_extents,
    const Tensor& tree_rows, Tensor& round_lengths, Tensor& round_anchors, Tensor& licensed_tokens,
    Tensor& licensed_counts, Tensor& accepted_drafts, Tensor& accepted_path,
    Tensor& accepted_branch, std::int32_t token_domain, const SamplingConfig* configs,
    bool raw_greedy, DeviceSpan workspace, cudaStream_t stream);

void speculative_select_accepted_hidden_launch(const Tensor& hidden, const Tensor& selectors,
                                               Tensor& out, cudaStream_t stream);

void proposal_remap_token_ids_launch(Tensor& proposal_tokens, const std::int32_t* id_map,
                                     std::int32_t n, cudaStream_t stream);

} // namespace infernix::ops::detail
