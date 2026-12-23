// Implements: include/infernix/ops/speculative_round.h
// Match: validated speculative state and FP32 or BF16 verification logits.
// Algorithm assumptions: the shared sampling layout selects either one block
// or a two-launch partial/group pipeline without host reads of device config.
#include "ops/launcher/speculative_round.h"

#include "ops/common/math.h"
#include "ops/kernel/speculative_round.cuh"
#include "core/device.h"
#include "core/pdl.cuh"

#include <algorithm>
#include <cstdint>

namespace infernix::ops::detail {

void speculative_prepare_verify_inputs_launch(const Tensor& anchors, const Tensor& drafts,
                                              const Tensor& base_positions,
                                              const Tensor& current_extents, Tensor& verify_ids,
                                              Tensor& positions, cudaStream_t stream) {
    constexpr int kBlock = 32;
    const int k          = drafts.ne[0];
    const int batch      = drafts.ne[1];
    const dim3 grid(static_cast<unsigned int>(div_up(k + 1, kBlock)),
                    static_cast<unsigned int>(batch));
    CUDA_CHECK(pdl::launch_consumer({dim3(grid), dim3(kBlock), 0, stream},
                                    speculative_prepare_verify_inputs_kernel,
                                    static_cast<const std::int32_t*>(anchors.data),
                                    static_cast<const std::int32_t*>(drafts.data),
                                    static_cast<const std::int32_t*>(base_positions.data),
                                    static_cast<const std::int32_t*>(current_extents.data),
                                    static_cast<std::int32_t*>(verify_ids.data),
                                    static_cast<std::int32_t*>(positions.data), k));
    CUDA_CHECK(cudaGetLastError());
}

void speculative_prepare_verify_ids_launch(const Tensor& anchors, const Tensor& drafts,
                                           const Tensor& current_extents, Tensor& verify_ids,
                                           cudaStream_t stream) {
    constexpr int kBlock = 32;
    const int k          = drafts.ne[0];
    const int batch      = drafts.ne[1];
    const dim3 grid(static_cast<unsigned int>(div_up(k + 1, kBlock)),
                    static_cast<unsigned int>(batch));
    CUDA_CHECK(pdl::launch_consumer({dim3(grid), dim3(kBlock), 0, stream},
                                    speculative_prepare_verify_inputs_kernel,
                                    static_cast<const std::int32_t*>(anchors.data),
                                    static_cast<const std::int32_t*>(drafts.data), nullptr,
                                    static_cast<const std::int32_t*>(current_extents.data),
                                    static_cast<std::int32_t*>(verify_ids.data), nullptr, k));
    CUDA_CHECK(cudaGetLastError());
}

void speculative_overlay_copy_proposals_launch(const Tensor& copy_rows, const Tensor& copy_drafts,
                                               const Tensor& copy_candidates, const Tensor& copy_q,
                                               Tensor& drafts, Tensor& candidates,
                                               Tensor& proposal_q, cudaStream_t stream) {
    constexpr int kBlock = 128;
    const int k          = drafts.ne[0];
    const int batch      = drafts.ne[1];
    CUDA_CHECK(pdl::launch_consumer(
        {dim3(batch), dim3(kBlock), 0, stream}, speculative_overlay_copy_proposals_kernel,
        static_cast<const std::int32_t*>(copy_rows.data),
        static_cast<const std::int32_t*>(copy_drafts.data),
        static_cast<const std::int32_t*>(copy_candidates.data),
        static_cast<const float*>(copy_q.data), static_cast<std::int32_t*>(drafts.data),
        static_cast<std::int32_t*>(candidates.data), static_cast<float*>(proposal_q.data), k,
        kSparseSpeculativeCandidates));
    CUDA_CHECK(cudaGetLastError());
}

void speculative_one_hot_proposals_launch(const Tensor& skip_rows, const Tensor& drafts, std::int32_t token_domain,
                                          Tensor& candidates, Tensor& proposal_q, cudaStream_t stream) {
    constexpr int kBlock = 128;
    const int k          = drafts.ne[0];
    const int batch      = drafts.ne[1];
    CUDA_CHECK(pdl::launch_consumer({dim3(batch), dim3(kBlock), 0, stream}, speculative_one_hot_proposals_kernel,
                                    static_cast<const std::int32_t*>(skip_rows.data),
                                    static_cast<const std::int32_t*>(drafts.data),
                                    static_cast<std::int32_t*>(candidates.data), static_cast<float*>(proposal_q.data),
                                    k, kSparseSpeculativeCandidates, token_domain));
    CUDA_CHECK(cudaGetLastError());
}

namespace {

template <class Logit>
void accept_greedy_drafts(const Tensor& target_tokens, const Tensor& logits, const Tensor& drafts,
                          const Tensor& current_extents, Tensor& lengths, Tensor& anchors,
                          Tensor& licensed_tokens, Tensor& licensed_counts, Tensor& accepted,
                          std::int32_t token_domain, const SamplingConfig* configs, DeviceSpan workspace,
                          cudaStream_t stream) {
    const std::int32_t physical_rows = logits.ne[0];
    const std::int32_t cols          = drafts.ne[0] + 1;
    const std::int32_t batch         = drafts.ne[1];
    const SamplingWorkspaceLayout layout =
        make_sampling_workspace_layout(token_domain, cols, kSpeculativeSamplerMaxColumns);
    if (!layout.multiblock) {
        speculative_accept_greedy_drafts_kernel<Logit><<<batch, kSamplerBlock, 0, stream>>>(
            static_cast<const std::int32_t*>(target_tokens.data), static_cast<const Logit*>(logits.data),
            static_cast<const std::int32_t*>(drafts.data),
            static_cast<const std::int32_t*>(current_extents.data),
            static_cast<std::int32_t*>(lengths.data), static_cast<std::int32_t*>(anchors.data),
            static_cast<std::int32_t*>(licensed_tokens.data),
            static_cast<std::int32_t*>(licensed_counts.data),
            static_cast<std::int32_t*>(accepted.data), configs, token_domain, physical_rows,
            drafts.ne[0]);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const std::int32_t partial_blocks = div_up(token_domain, kSamplerPartialTileItems);
    const std::int32_t groups         = sampler_group_count(partial_blocks);
    const SamplingWorkspace scratch   = layout.bind(workspace);
    const dim3 partial_grid(static_cast<unsigned int>(partial_blocks),
                            static_cast<unsigned int>(cols), static_cast<unsigned int>(batch));
    CUDA_CHECK(pdl::launch_consumer(
        {dim3(partial_grid), dim3(kSamplerBlock), 0, stream},
        speculative_sampling_partial_topk_kernel<Logit>, static_cast<const Logit*>(logits.data),
        static_cast<const std::int32_t*>(drafts.data),
        static_cast<const std::int32_t*>(current_extents.data), configs, token_domain,
        physical_rows, cols, drafts.ne[0], scratch, layout.bytes, PackedColumns{}));
    CUDA_CHECK(cudaGetLastError());
    const dim3 batched_group_grid(static_cast<unsigned int>(groups),
                                  static_cast<unsigned int>(cols),
                                  static_cast<unsigned int>(batch));
    CUDA_CHECK(pdl::launch_consumer(
        {dim3(batched_group_grid), dim3(kSamplerGroupBlock), 0, stream},
        speculative_sampling_group_finalize_kernel<Logit, false>,
        static_cast<const std::int32_t*>(target_tokens.data),
        static_cast<const std::int32_t*>(drafts.data), nullptr, nullptr,
        static_cast<const std::int32_t*>(current_extents.data),
        static_cast<std::int32_t*>(lengths.data), static_cast<std::int32_t*>(anchors.data),
        static_cast<std::int32_t*>(licensed_tokens.data),
        static_cast<std::int32_t*>(licensed_counts.data), static_cast<std::int32_t*>(accepted.data),
        configs, token_domain, cols, partial_blocks, groups, scratch, layout.bytes,
        static_cast<const Logit*>(logits.data), physical_rows, PackedColumns{}));
    CUDA_CHECK(cudaGetLastError());
}

template <class Logit>
void accept_sparse_drafts(const Tensor& target_tokens, const Tensor& logits, const Tensor& drafts,
                          const Tensor& candidate_ids, const Tensor& proposal_q, const Tensor& current_extents,
                          Tensor& round_lengths, Tensor& round_anchors, Tensor& licensed_tokens,
                          Tensor& licensed_counts, Tensor& accepted_drafts, std::int32_t token_domain,
                          const SamplingConfig* configs, bool raw_greedy, bool block_verification,
                          DeviceSpan workspace, cudaStream_t stream, const PackedRows* packed) {
    const std::int32_t batch    = drafts.ne[1];
    const std::int32_t k        = drafts.ne[0];
    const std::int32_t cols     = k + 1;
    const PackedColumns columns = PackedColumns::of(packed);
    // A block a target column: the rectangle's (column, row), or the packed round's columns.
    const auto column_grid = [&](std::int32_t blocks) {
        return packed != nullptr ? dim3(static_cast<unsigned int>(blocks), static_cast<unsigned int>(packed->columns), 1)
                                 : dim3(static_cast<unsigned int>(blocks), static_cast<unsigned int>(cols),
                                        static_cast<unsigned int>(batch));
    };
    if (raw_greedy) {
        speculative_accept_sparse_warp_greedy_kernel<Logit><<<1, 32 * batch, 0, stream>>>(
            static_cast<const int*>(target_tokens.data), static_cast<const Logit*>(logits.data),
            static_cast<const int*>(drafts.data), static_cast<const int*>(current_extents.data),
            static_cast<int*>(round_lengths.data), static_cast<int*>(round_anchors.data),
            static_cast<int*>(licensed_tokens.data), static_cast<int*>(licensed_counts.data),
            static_cast<int*>(accepted_drafts.data), configs, logits.ne[0], k, columns);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const SamplingWorkspaceLayout layout =
        make_sampling_workspace_layout(token_domain, cols, kSpeculativeSamplerMaxColumns);
    const std::int32_t partial_blocks = div_up(token_domain, kSamplerPartialTileItems);
    const std::int32_t groups         = sampler_group_count(partial_blocks);
    const SamplingWorkspace scratch   = layout.bind(workspace);
    CUDA_CHECK(pdl::launch_consumer({column_grid(partial_blocks), dim3(kSamplerBlock), 0, stream},
                                    speculative_sampling_partial_topk_kernel<Logit>,
                                    static_cast<const Logit*>(logits.data),
                                    static_cast<const std::int32_t*>(drafts.data),
                                    static_cast<const std::int32_t*>(current_extents.data), configs,
                                    token_domain, logits.ne[0], cols, k, scratch, layout.bytes, columns));
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(pdl::launch_consumer({column_grid(groups), dim3(kSamplerGroupBlock), 0, stream},
                                    block_verification
                                        ? speculative_sampling_group_finalize_kernel<Logit, true, true>
                                        : speculative_sampling_group_finalize_kernel<Logit, true, false>,
                                    static_cast<const std::int32_t*>(target_tokens.data),
                                    static_cast<const std::int32_t*>(drafts.data),
                                    static_cast<const std::int32_t*>(candidate_ids.data),
                                    static_cast<const float*>(proposal_q.data),
                                    static_cast<const std::int32_t*>(current_extents.data),
                                    static_cast<std::int32_t*>(round_lengths.data),
                                    static_cast<std::int32_t*>(round_anchors.data),
                                    static_cast<std::int32_t*>(licensed_tokens.data),
                                    static_cast<std::int32_t*>(licensed_counts.data),
                                    static_cast<std::int32_t*>(accepted_drafts.data), configs,
                                    token_domain, cols, partial_blocks, groups, scratch,
                                    layout.bytes, static_cast<const Logit*>(logits.data),
                                    logits.ne[0], columns));

    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void speculative_accept_greedy_drafts_launch(const Tensor& target_tokens, const Tensor& logits,
                                             const Tensor& drafts, const Tensor& current_extents,
                                             Tensor& lengths, Tensor& anchors,
                                             Tensor& licensed_tokens, Tensor& licensed_counts,
                                             Tensor& accepted, std::int32_t token_domain,
                                             const SamplingConfig* configs, DeviceSpan workspace,
                                             cudaStream_t stream) {
    if (logits.dtype == DType::FP32) {
        accept_greedy_drafts<float>(target_tokens, logits, drafts, current_extents, lengths, anchors,
                                    licensed_tokens, licensed_counts, accepted, token_domain, configs, workspace,
                                    stream);
    } else {
        accept_greedy_drafts<__nv_bfloat16>(target_tokens, logits, drafts, current_extents, lengths, anchors,
                                            licensed_tokens, licensed_counts, accepted, token_domain, configs,
                                            workspace, stream);
    }
}

void speculative_accept_sparse_drafts_launch(
    const Tensor& target_tokens, const Tensor& logits, const Tensor& drafts,
    const Tensor& candidate_ids, const Tensor& proposal_q, const Tensor& current_extents,
    Tensor& round_lengths, Tensor& round_anchors, Tensor& licensed_tokens, Tensor& licensed_counts,
    Tensor& accepted_drafts, std::int32_t token_domain, const SamplingConfig* configs,
    bool raw_greedy, bool block_verification, DeviceSpan workspace, cudaStream_t stream,
    const PackedRows* packed) {
    if (logits.dtype == DType::FP32) {
        accept_sparse_drafts<float>(target_tokens, logits, drafts, candidate_ids, proposal_q, current_extents,
                                    round_lengths, round_anchors, licensed_tokens, licensed_counts,
                                    accepted_drafts, token_domain, configs, raw_greedy, block_verification,
                                    workspace, stream, packed);
    } else {
        accept_sparse_drafts<__nv_bfloat16>(target_tokens, logits, drafts, candidate_ids, proposal_q,
                                            current_extents, round_lengths, round_anchors, licensed_tokens,
                                            licensed_counts, accepted_drafts, token_domain, configs, raw_greedy,
                                            block_verification, workspace, stream, packed);
    }
}

void speculative_prepare_tree_verify_inputs_launch(const Tensor& anchors, const Tensor& drafts,
                                                   const Tensor& base_positions,
                                                   const Tensor& tree_rows, Tensor& verify_ids,
                                                   Tensor& positions, Tensor& rope_positions,
                                                   cudaStream_t stream) {
    const int batch = drafts.ne[1];
    CUDA_CHECK(pdl::launch_consumer(
        {dim3(static_cast<unsigned int>(batch)), dim3(32), 0, stream},
        speculative_prepare_tree_verify_inputs_kernel,
        static_cast<const std::int32_t*>(anchors.data),
        static_cast<const std::int32_t*>(drafts.data),
        static_cast<const std::int32_t*>(base_positions.data),
        static_cast<const SpeculativeTreeRow*>(tree_rows.data),
        static_cast<std::int32_t*>(verify_ids.data), static_cast<std::int32_t*>(positions.data),
        static_cast<std::int32_t*>(rope_positions.data), static_cast<int>(drafts.ne[0] + 1)));
    CUDA_CHECK(cudaGetLastError());
}

namespace {

template <class Logit>
void accept_sparse_tree(const Tensor& target_tokens, const Tensor& logits, const Tensor& drafts,
                        const Tensor& candidate_ids, const Tensor& proposal_q, const Tensor& current_extents,
                        const Tensor& tree_rows, Tensor& round_lengths, Tensor& round_anchors,
                        Tensor& licensed_tokens, Tensor& licensed_counts, Tensor& accepted_drafts,
                        Tensor& accepted_path, Tensor& accepted_branch, std::int32_t token_domain,
                        const SamplingConfig* configs, bool raw_greedy, DeviceSpan workspace,
                        cudaStream_t stream) {
    const std::int32_t batch = drafts.ne[1];
    const std::int32_t cols  = drafts.ne[0] + 1;
    const auto* trees        = static_cast<const SpeculativeTreeRow*>(tree_rows.data);
    if (raw_greedy) {
        speculative_accept_tree_warp_greedy_kernel<Logit><<<1, 32 * batch, 0, stream>>>(
            static_cast<const int*>(target_tokens.data), static_cast<const Logit*>(logits.data),
            static_cast<const int*>(drafts.data), static_cast<const int*>(current_extents.data),
            static_cast<int*>(round_lengths.data), static_cast<int*>(round_anchors.data),
            static_cast<int*>(licensed_tokens.data), static_cast<int*>(licensed_counts.data),
            static_cast<int*>(accepted_drafts.data), static_cast<int*>(accepted_path.data),
            static_cast<int*>(accepted_branch.data), trees, configs, static_cast<int>(logits.ne[0]),
            static_cast<int>(cols));
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const SamplingWorkspaceLayout layout =
        make_sampling_workspace_layout(token_domain, cols, kSpeculativeSamplerMaxColumns);
    const std::int32_t partial_blocks = div_up(token_domain, kSamplerPartialTileItems);
    const std::int32_t groups         = sampler_group_count(partial_blocks);
    const SamplingWorkspace scratch   = layout.bind(workspace);
    const dim3 partial_grid(static_cast<unsigned int>(partial_blocks),
                            static_cast<unsigned int>(cols), static_cast<unsigned int>(batch));
    CUDA_CHECK(pdl::launch_consumer({dim3(partial_grid), dim3(kSamplerBlock), 0, stream},
                                    speculative_tree_sampling_partial_topk_kernel<Logit>,
                                    static_cast<const Logit*>(logits.data),
                                    static_cast<const std::int32_t*>(drafts.data),
                                    static_cast<const std::int32_t*>(current_extents.data), configs,
                                    token_domain, logits.ne[0], scratch, layout.bytes, trees,
                                    static_cast<int>(cols)));
    CUDA_CHECK(cudaGetLastError());

    const dim3 group_grid(static_cast<unsigned int>(groups), static_cast<unsigned int>(cols),
                          static_cast<unsigned int>(batch));
    CUDA_CHECK(pdl::launch_consumer({dim3(group_grid), dim3(kSamplerGroupBlock), 0, stream},
                                    speculative_tree_sampling_group_finalize_kernel<Logit>,
                                    static_cast<const std::int32_t*>(target_tokens.data),
                                    static_cast<const std::int32_t*>(drafts.data),
                                    static_cast<const std::int32_t*>(candidate_ids.data),
                                    static_cast<const float*>(proposal_q.data),
                                    static_cast<const std::int32_t*>(current_extents.data),
                                    static_cast<std::int32_t*>(round_lengths.data),
                                    static_cast<std::int32_t*>(round_anchors.data),
                                    static_cast<std::int32_t*>(licensed_tokens.data),
                                    static_cast<std::int32_t*>(licensed_counts.data),
                                    static_cast<std::int32_t*>(accepted_drafts.data),
                                    static_cast<std::int32_t*>(accepted_path.data),
                                    static_cast<std::int32_t*>(accepted_branch.data), configs,
                                    token_domain, partial_blocks, groups, scratch, layout.bytes,
                                    trees, static_cast<int>(cols), static_cast<const Logit*>(logits.data),
                                    logits.ne[0]));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void speculative_accept_sparse_tree_launch(
    const Tensor& target_tokens, const Tensor& logits, const Tensor& drafts,
    const Tensor& candidate_ids, const Tensor& proposal_q, const Tensor& current_extents,
    const Tensor& tree_rows, Tensor& round_lengths, Tensor& round_anchors, Tensor& licensed_tokens,
    Tensor& licensed_counts, Tensor& accepted_drafts, Tensor& accepted_path,
    Tensor& accepted_branch, std::int32_t token_domain, const SamplingConfig* configs,
    bool raw_greedy, DeviceSpan workspace, cudaStream_t stream) {
    if (logits.dtype == DType::FP32) {
        accept_sparse_tree<float>(target_tokens, logits, drafts, candidate_ids, proposal_q, current_extents,
                                  tree_rows, round_lengths, round_anchors, licensed_tokens, licensed_counts,
                                  accepted_drafts, accepted_path, accepted_branch, token_domain, configs,
                                  raw_greedy, workspace, stream);
    } else {
        accept_sparse_tree<__nv_bfloat16>(target_tokens, logits, drafts, candidate_ids, proposal_q,
                                          current_extents, tree_rows, round_lengths, round_anchors,
                                          licensed_tokens, licensed_counts, accepted_drafts, accepted_path,
                                          accepted_branch, token_domain, configs, raw_greedy, workspace,
                                          stream);
    }
}

void speculative_select_accepted_hidden_launch(const Tensor& hidden, const Tensor& selectors,
                                               Tensor& out, cudaStream_t stream) {
    constexpr int kBlock = 256;
    const int rows       = hidden.ne[0];
    const int batch      = hidden.ne[2];
    const dim3 grid(static_cast<unsigned int>(std::max(1, div_up(rows, kBlock))),
                    static_cast<unsigned int>(batch));
    CUDA_CHECK(pdl::launch_consumer({dim3(grid), dim3(kBlock), 0, stream},
                                    speculative_select_accepted_hidden_kernel,
                                    static_cast<const __nv_bfloat16*>(hidden.data),
                                    static_cast<const std::int32_t*>(selectors.data),
                                    static_cast<__nv_bfloat16*>(out.data), rows, hidden.ne[1]));
    CUDA_CHECK(cudaGetLastError());
}

void proposal_remap_token_ids_launch(Tensor& proposal_tokens, const std::int32_t* id_map,
                                     std::int32_t n, cudaStream_t stream) {
    constexpr int kBlock = 256;
    const int count      = proposal_tokens.ne[0];
    const int grid       = std::max(1, div_up(count, kBlock));
    proposal_remap_token_ids_kernel<<<grid, kBlock, 0, stream>>>(
        static_cast<std::int32_t*>(proposal_tokens.data), count, id_map, n);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace infernix::ops::detail
