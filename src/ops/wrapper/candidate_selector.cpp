#include "infernix/ops/candidate_selector.h"

#include "ops/candidate_selector/bf16/candidate_selector_path_kernels.h"
#include "ops/candidate_selector/bf16/candidate_selector_path_plan.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>

namespace infernix::ops {
namespace {

constexpr std::int32_t kCandidates   = 16;
constexpr std::int32_t kRank         = 256;
// The registered vocabularies: Qwen3.8's 248,320 rows, Inkling 2's 200,058.
bool registered_vocabulary(std::int32_t rows) {
    return rows == 248320 || rows == 200058 || rows == 262144 || // Mistral 5 Nano's
           rows == 202048;                                       // Muse Glimmer 1.5's
}

bool aligned_to(const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

void require_tensor(const Tensor& tensor, DType dtype, std::int32_t d0, std::int32_t d1,
                    std::int32_t d2, std::int32_t d3, const char* label, std::uintptr_t alignment = 16) {
    if (tensor.dtype != dtype || tensor.ne[0] != d0 || tensor.ne[1] != d1 || tensor.ne[2] != d2 ||
        tensor.ne[3] != d3 || !tensor.is_contiguous() || !aligned_to(tensor.data, alignment)) {
        throw std::invalid_argument(std::string("candidate_selector_path: invalid ") + label);
    }
}

struct Range {
    const void* pointer;
    std::size_t bytes;
    const char* label;
};

bool overlaps(const Range& lhs, const Range& rhs) {
    const std::uintptr_t lhs_begin = reinterpret_cast<std::uintptr_t>(lhs.pointer);
    const std::uintptr_t rhs_begin = reinterpret_cast<std::uintptr_t>(rhs.pointer);
    if (lhs.bytes > std::numeric_limits<std::uintptr_t>::max() - lhs_begin ||
        rhs.bytes > std::numeric_limits<std::uintptr_t>::max() - rhs_begin) {
        throw std::overflow_error("candidate_selector_path: operand range overflows");
    }
    return lhs_begin < rhs_begin + rhs.bytes && rhs_begin < lhs_begin + lhs.bytes;
}

void require_nonoverlap(const Tensor& candidate_ids, const Tensor& unary_scores,
                        const Tensor& projected_hidden, const Tensor& anchors,
                        const Tensor& predecessor_codebook, const Tensor& successor_codebook,
                        const Tensor& base_positions, const SamplingConfig* configs,
                        const Tensor& drafts, const Tensor& proposal_q) {
    const std::array<Range, 10> ranges{{
        {candidate_ids.data, candidate_ids.bytes(), "candidate_ids"},
        {unary_scores.data, unary_scores.bytes(), "unary_scores"},
        {projected_hidden.data, projected_hidden.bytes(), "projected_hidden"},
        {anchors.data, anchors.bytes(), "anchors"},
        {predecessor_codebook.data, predecessor_codebook.bytes(), "predecessor_codebook"},
        {successor_codebook.data, successor_codebook.bytes(), "successor_codebook"},
        {base_positions.data, base_positions.bytes(), "base_positions"},
        {configs, static_cast<std::size_t>(candidate_ids.ne[2]) * sizeof(SamplingConfig),
         "configs"},
        {drafts.data, drafts.bytes(), "drafts"},
        {proposal_q.data, proposal_q.bytes(), "proposal_q"},
    }};
    for (std::size_t first = 0; first < ranges.size(); ++first) {
        for (std::size_t second = first + 1; second < ranges.size(); ++second) {
            if (overlaps(ranges[first], ranges[second])) {
                throw std::invalid_argument(std::string("candidate_selector_path: ") +
                                            ranges[first].label + " overlaps " +
                                            ranges[second].label);
            }
        }
    }
}

} // namespace

std::size_t candidate_selector_path_workspace_capacity_bytes(int min_steps, int max_steps,
                                                             int min_batch, int max_batch) {
    if (min_steps < 1 || max_steps > 15 || max_steps < min_steps || min_batch < 1 ||
        max_batch > 8 || max_batch < min_batch)
        throw std::invalid_argument("selector workspace: invalid K/B interval");
    WorkspaceLayoutBuilder layout;
    for (int k = min_steps; k <= max_steps; ++k)
        for (int b = min_batch; b <= max_batch; ++b) {
            auto scope = layout.scope();
            (void)detail::allocate_selector_workspace(
                layout, detail::candidate_selector_path_route(k, b), k, b);
        }
    return layout.peak_bytes();
}

void candidate_selector_lattice(const Tensor& candidate_ids, const Tensor& unary_scores, const Tensor& projected_hidden,
                                const Tensor& anchors, const Tensor& predecessor_codebook, const Tensor& successor_codebook,
                                const Tensor& base_positions, const SamplingConfig* configs, Tensor& law, cudaStream_t stream) {
    const std::int32_t K = candidate_ids.ne[1], B = candidate_ids.ne[2];
    if (K < 1 || K > 15 || B < 1 || B > 8) { throw std::invalid_argument("candidate_selector_lattice: K must be in [1,15] and B in [1,8]"); }
    require_tensor(candidate_ids, DType::I32, kCandidates, K, B, 1, "candidate_ids");
    require_tensor(unary_scores, DType::FP32, kCandidates, K, B, 1, "unary_scores");
    require_tensor(projected_hidden, DType::BF16, kRank, K, B, 1, "projected_hidden");
    require_tensor(anchors, DType::I32, B, 1, 1, 1, "anchors");
    if (!registered_vocabulary(predecessor_codebook.ne[1])) {
        throw std::invalid_argument("candidate_selector: the codebooks' vocabulary is not registered");
    }
    require_tensor(predecessor_codebook, DType::BF16, kRank, predecessor_codebook.ne[1], 1, 1, "predecessor_codebook");
    require_tensor(successor_codebook, DType::BF16, kRank, predecessor_codebook.ne[1], 1, 1, "successor_codebook");
    require_tensor(base_positions, DType::I32, B, 1, 1, 1, "base_positions");
    require_tensor(law, DType::FP32, kCandidates, kCandidates, K, B, "law");
    if (!aligned_to(configs, alignof(SamplingConfig))) { throw std::invalid_argument("candidate_selector_lattice: invalid configs"); }
    const Range output{law.data, law.bytes(), "law"};
    bool overlap = overlaps(output, Range{configs, static_cast<std::size_t>(B) * sizeof(SamplingConfig), "configs"});
    for (const Tensor* input : {&candidate_ids, &unary_scores, &projected_hidden, &anchors, &predecessor_codebook, &successor_codebook, &base_positions}) {
        overlap = overlap || overlaps(output, Range{input->data, input->bytes(), "operand"});
    }
    if (overlap) { throw std::invalid_argument("candidate_selector_lattice: the law overlaps an operand"); }
    detail::candidate_selector_lattice_launch(candidate_ids, unary_scores, projected_hidden, anchors, predecessor_codebook,
                                              successor_codebook, base_positions, configs, law, stream);
}

std::size_t candidate_selector_tree_workspace_capacity_bytes(std::int32_t main_depth,
                                                             std::int32_t min_batch,
                                                             std::int32_t max_batch) {
    if (main_depth < 1 || main_depth > 15 || min_batch < 1 || max_batch > 8 ||
        max_batch < min_batch)
        throw std::invalid_argument("selector tree workspace: invalid K/B interval");
    WorkspaceLayoutBuilder layout;
    for (int b = min_batch; b <= max_batch; ++b) {
        auto scope = layout.scope();
        (void)detail::allocate_selector_workspace(layout, detail::SelectorRoute::Lattice,
                                                  main_depth, b);
    }
    return layout.peak_bytes();
}

void candidate_selector_tree(const Tensor& candidate_ids, const Tensor& unary_scores,
                             const Tensor& projected_hidden, const Tensor& anchors,
                             const Tensor& predecessor_codebook, const Tensor& successor_codebook,
                             const Tensor& base_positions, const Tensor& current_extents,
                             const SamplingConfig* configs, SpeculativeTreeShape shape,
                             Tensor& drafts, Tensor& column_candidates, Tensor& proposal_q,
                             Tensor& tree_rows, Tensor& tree_masks, Tensor& valid_columns,
                             WorkspaceArena& workspace, cudaStream_t stream, float edge_softcap,
                             bool couple_draws) {
    validate_speculative_tree_shape(shape);
    if (!(edge_softcap >= 0.0F) || edge_softcap == std::numeric_limits<float>::infinity()) {
        throw std::invalid_argument("candidate_selector_tree: the edge softcap must be finite and >= 0");
    }
    const std::int32_t batch_size = candidate_ids.ne[2];
    const std::int32_t kSteps     = candidate_ids.ne[1];
    const std::int32_t columns    = shape.nodes - 1;
    if (kSteps != shape.main_depth) {
        throw std::invalid_argument("candidate_selector_tree: K must equal the tree's main depth");
    }
    if (batch_size < 1 || batch_size > 8) {
        throw std::invalid_argument("candidate_selector_tree: B must be in [1,8]");
    }
    require_tensor(candidate_ids, DType::I32, kCandidates, kSteps, batch_size, 1, "candidate_ids");
    require_tensor(unary_scores, DType::FP32, kCandidates, kSteps, batch_size, 1, "unary_scores");
    require_tensor(projected_hidden, DType::BF16, kRank, kSteps, batch_size, 1, "projected_hidden");
    require_tensor(anchors, DType::I32, batch_size, 1, 1, 1, "anchors");
    if (!registered_vocabulary(predecessor_codebook.ne[1])) {
        throw std::invalid_argument("candidate_selector: the codebooks' vocabulary is not registered");
    }
    require_tensor(predecessor_codebook, DType::BF16, kRank, predecessor_codebook.ne[1], 1, 1,
                   "predecessor_codebook");
    require_tensor(successor_codebook, DType::BF16, kRank, predecessor_codebook.ne[1], 1, 1,
                   "successor_codebook");
    require_tensor(base_positions, DType::I32, batch_size, 1, 1, 1, "base_positions");
    require_tensor(current_extents, DType::I32, batch_size, 1, 1, 1, "current_extents");
    require_tensor(drafts, DType::I32, columns, batch_size, 1, 1, "drafts");
    require_tensor(column_candidates, DType::I32, kCandidates, columns, batch_size, 1,
                   "column_candidates");
    require_tensor(proposal_q, DType::FP32, kCandidates, columns, batch_size, 1, "proposal_q");
    validate_speculative_tree_rows(tree_rows, batch_size, "candidate_selector_tree");
    require_tensor(tree_masks, DType::I32, shape.nodes, batch_size, 1, 1, "tree_masks");
    require_tensor(valid_columns, DType::I32, batch_size, 1, 1, 1, "valid_columns");
    if (!aligned_to(configs, alignof(SamplingConfig))) {
        throw std::invalid_argument("candidate_selector_tree: invalid configs");
    }
    require_nonoverlap(candidate_ids, unary_scores, projected_hidden, anchors, predecessor_codebook,
                       successor_codebook, base_positions, configs, drafts, proposal_q);
    // Every written tensor against every operand, the configs and each other (as candidate_tree checks).
    const std::array<const Tensor*, 8> operands{&candidate_ids,        &unary_scores,       &projected_hidden,
                                                &anchors,              &predecessor_codebook, &successor_codebook,
                                                &base_positions,       &current_extents};
    const std::array<const Tensor*, 6> outputs{&drafts,    &column_candidates, &proposal_q,
                                               &tree_rows, &tree_masks,        &valid_columns};
    const Range config_range{configs, static_cast<std::size_t>(batch_size) * sizeof(SamplingConfig), "configs"};
    for (std::size_t first = 0; first < outputs.size(); ++first) {
        const Range range{outputs[first]->data, outputs[first]->bytes(), "output"};
        bool overlap = overlaps(range, config_range);
        for (const Tensor* other : operands) {
            overlap = overlap || overlaps(range, Range{other->data, other->bytes(), "operand"});
        }
        for (std::size_t second = first + 1; second < outputs.size(); ++second) {
            overlap = overlap || overlaps(range, Range{outputs[second]->data, outputs[second]->bytes(), "output"});
        }
        if (overlap) {
            throw std::invalid_argument("candidate_selector_tree: outputs overlap each other or an operand");
        }
    }
    auto scope         = workspace.scope();
    const auto scratch = detail::allocate_selector_workspace(
        workspace, detail::SelectorRoute::Lattice, kSteps, batch_size);
    detail::candidate_selector_tree_launch(
        candidate_ids, unary_scores, projected_hidden, anchors, predecessor_codebook,
        successor_codebook, base_positions, current_extents, configs, shape, drafts,
        column_candidates, proposal_q, tree_rows, tree_masks, valid_columns, scratch, edge_softcap,
        couple_draws, stream);
}

void candidate_tree(const Tensor& candidate_ids, const Tensor& unary_scores,
                    const Tensor& base_positions, const Tensor& current_extents,
                    const SamplingConfig* configs, SpeculativeTreeShape shape, Tensor& drafts,
                    Tensor& column_candidates, Tensor& proposal_q, Tensor& tree_rows,
                    Tensor& tree_masks, Tensor& valid_columns, cudaStream_t stream) {
    validate_speculative_tree_shape(shape);
    const std::int32_t batch_size = candidate_ids.ne[2];
    const std::int32_t kSteps     = candidate_ids.ne[1];
    const std::int32_t columns    = shape.nodes - 1;
    if (kSteps != shape.main_depth) {
        throw std::invalid_argument("candidate_tree: K must equal the tree's main depth");
    }
    if (batch_size < 1 || batch_size > 8) {
        throw std::invalid_argument("candidate_tree: B must be in [1,8]");
    }
    require_tensor(candidate_ids, DType::I32, kCandidates, kSteps, batch_size, 1, "candidate_ids");
    require_tensor(unary_scores, DType::FP32, kCandidates, kSteps, batch_size, 1, "unary_scores");
    require_tensor(base_positions, DType::I32, batch_size, 1, 1, 1, "base_positions");
    require_tensor(current_extents, DType::I32, batch_size, 1, 1, 1, "current_extents");
    require_tensor(drafts, DType::I32, columns, batch_size, 1, 1, "drafts");
    require_tensor(column_candidates, DType::I32, kCandidates, columns, batch_size, 1,
                   "column_candidates");
    require_tensor(proposal_q, DType::FP32, kCandidates, columns, batch_size, 1, "proposal_q");
    validate_speculative_tree_rows(tree_rows, batch_size, "candidate_tree");
    require_tensor(tree_masks, DType::I32, shape.nodes, batch_size, 1, 1, "tree_masks");
    require_tensor(valid_columns, DType::I32, batch_size, 1, 1, 1, "valid_columns");
    if (!aligned_to(configs, alignof(SamplingConfig))) {
        throw std::invalid_argument("candidate_tree: invalid configs");
    }
    const std::array<const Tensor*, 4> operands{&candidate_ids, &unary_scores, &base_positions,
                                                &current_extents};
    const std::array<const Tensor*, 6> outputs{&drafts,    &column_candidates, &proposal_q,
                                               &tree_rows, &tree_masks,        &valid_columns};
    const Range config_range{configs, static_cast<std::size_t>(batch_size) * sizeof(SamplingConfig),
                             "configs"};
    for (std::size_t first = 0; first < outputs.size(); ++first) {
        const Range range{outputs[first]->data, outputs[first]->bytes(), "output"};
        bool overlap = overlaps(range, config_range);
        for (const Tensor* other : operands) {
            overlap = overlap || overlaps(range, Range{other->data, other->bytes(), "operand"});
        }
        for (std::size_t second = first + 1; second < outputs.size(); ++second) {
            overlap = overlap ||
                      overlaps(range, Range{outputs[second]->data, outputs[second]->bytes(), "output"});
        }
        if (overlap) {
            throw std::invalid_argument("candidate_tree: outputs overlap each other or an operand");
        }
    }
    detail::candidate_tree_launch(candidate_ids, unary_scores, base_positions, current_extents,
                                  configs, shape, drafts, column_candidates, proposal_q, tree_rows,
                                  tree_masks, valid_columns, stream);
}

void candidate_chain_tree(const Tensor& candidate_ids, const Tensor& laws, const Tensor& scores,
                          const Tensor& base_positions, const Tensor& current_extents,
                          const SamplingConfig* configs, SpeculativeTreeShape shape, Tensor& drafts,
                          Tensor& column_candidates, Tensor& proposal_q, Tensor& tree_rows,
                          Tensor& tree_masks, Tensor& valid_columns, cudaStream_t stream) {
    validate_speculative_tree_shape(shape);
    const std::int32_t batch_size = candidate_ids.ne[2];
    const std::int32_t kSteps     = candidate_ids.ne[1];
    const std::int32_t columns    = shape.nodes - 1;
    const std::int32_t ranks      = scores.ne[0];
    if (kSteps != shape.main_depth) {
        throw std::invalid_argument("candidate_chain_tree: K must equal the tree's main depth");
    }
    if (shape.transport) {
        // UniVer needs a node's deterministic children fixed before its draw; a proposed chain was
        // drawn before any sibling.
        throw std::invalid_argument("candidate_chain_tree: a proposed chain cannot build transport trees");
    }
    if (batch_size < 1 || batch_size > 8) {
        throw std::invalid_argument("candidate_chain_tree: B must be in [1,8]");
    }
    if (ranks < 1 || ranks > kCandidates) {
        throw std::invalid_argument("candidate_chain_tree: scores must hold 1..16 ranks");
    }
    require_tensor(candidate_ids, DType::I32, kCandidates, kSteps, batch_size, 1, "candidate_ids");
    require_tensor(laws, DType::FP32, kCandidates, kSteps, batch_size, 1, "laws");
    require_tensor(scores, DType::FP32, ranks, kSteps, batch_size, 1, "scores");
    require_tensor(base_positions, DType::I32, batch_size, 1, 1, 1, "base_positions");
    require_tensor(current_extents, DType::I32, batch_size, 1, 1, 1, "current_extents");
    require_tensor(drafts, DType::I32, columns, batch_size, 1, 1, "drafts");
    require_tensor(column_candidates, DType::I32, kCandidates, columns, batch_size, 1,
                   "column_candidates");
    require_tensor(proposal_q, DType::FP32, kCandidates, columns, batch_size, 1, "proposal_q");
    validate_speculative_tree_rows(tree_rows, batch_size, "candidate_chain_tree");
    require_tensor(tree_masks, DType::I32, shape.nodes, batch_size, 1, 1, "tree_masks");
    require_tensor(valid_columns, DType::I32, batch_size, 1, 1, 1, "valid_columns");
    if (!aligned_to(configs, alignof(SamplingConfig))) {
        throw std::invalid_argument("candidate_chain_tree: invalid configs");
    }
    const std::array<const Tensor*, 5> operands{&candidate_ids, &laws, &scores, &base_positions,
                                                &current_extents};
    const std::array<const Tensor*, 6> outputs{&drafts,    &column_candidates, &proposal_q,
                                               &tree_rows, &tree_masks,        &valid_columns};
    const Range config_range{configs, static_cast<std::size_t>(batch_size) * sizeof(SamplingConfig),
                             "configs"};
    for (std::size_t first = 0; first < outputs.size(); ++first) {
        const Range range{outputs[first]->data, outputs[first]->bytes(), "output"};
        bool overlap = overlaps(range, config_range);
        for (const Tensor* other : operands) {
            overlap = overlap || overlaps(range, Range{other->data, other->bytes(), "operand"});
        }
        for (std::size_t second = first + 1; second < outputs.size(); ++second) {
            overlap = overlap ||
                      overlaps(range, Range{outputs[second]->data, outputs[second]->bytes(), "output"});
        }
        if (overlap) {
            throw std::invalid_argument(
                "candidate_chain_tree: outputs overlap each other or an operand");
        }
    }
    detail::chain_tree_launch(candidate_ids, laws, scores, base_positions, current_extents, configs,
                              shape, drafts, column_candidates, proposal_q, tree_rows, tree_masks,
                              valid_columns, stream);
}

void candidate_selector_path(const Tensor& candidate_ids, const Tensor& unary_scores,
                             const Tensor& projected_hidden, const Tensor& anchors,
                             const Tensor& predecessor_codebook, const Tensor& successor_codebook,
                             const Tensor& base_positions, const SamplingConfig* configs,
                             Tensor& drafts, Tensor& proposal_q, Tensor* confidence,
                             WorkspaceArena& workspace, cudaStream_t stream, float edge_softcap, bool couple_draws) {
    if (!(edge_softcap >= 0.0F) || edge_softcap == std::numeric_limits<float>::infinity()) {
        throw std::invalid_argument("candidate_selector_path: the edge softcap must be finite and >= 0");
    }
    const std::int32_t batch_size = candidate_ids.ne[2];
    const std::int32_t kSteps     = candidate_ids.ne[1];
    if (kSteps < 1 || kSteps > 15)
        throw std::invalid_argument("candidate_selector_path: K must be in [1,15]");
    if (batch_size < 1 || batch_size > 8) {
        throw std::invalid_argument("candidate_selector_path: B must be in [1,8]");
    }
    require_tensor(candidate_ids, DType::I32, kCandidates, kSteps, batch_size, 1, "candidate_ids");
    require_tensor(unary_scores, DType::FP32, kCandidates, kSteps, batch_size, 1, "unary_scores");
    require_tensor(projected_hidden, DType::BF16, kRank, kSteps, batch_size, 1, "projected_hidden");
    // The walk reads and writes a row's words one at a time: they may be packed beside others.
    require_tensor(anchors, DType::I32, batch_size, 1, 1, 1, "anchors", alignof(std::int32_t));
    if (!registered_vocabulary(predecessor_codebook.ne[1])) {
        throw std::invalid_argument("candidate_selector: the codebooks' vocabulary is not registered");
    }
    require_tensor(predecessor_codebook, DType::BF16, kRank, predecessor_codebook.ne[1], 1, 1,
                   "predecessor_codebook");
    require_tensor(successor_codebook, DType::BF16, kRank, predecessor_codebook.ne[1], 1, 1,
                   "successor_codebook");
    require_tensor(base_positions, DType::I32, batch_size, 1, 1, 1, "base_positions", alignof(std::int32_t));
    require_tensor(drafts, DType::I32, kSteps, batch_size, 1, 1, "drafts", alignof(std::int32_t));
    require_tensor(proposal_q, DType::FP32, kCandidates, kSteps, batch_size, 1, "proposal_q");
    if (!aligned_to(configs, alignof(SamplingConfig))) {
        throw std::invalid_argument("candidate_selector_path: invalid configs");
    }
    require_nonoverlap(candidate_ids, unary_scores, projected_hidden, anchors, predecessor_codebook,
                       successor_codebook, base_positions, configs, drafts, proposal_q);
    if (confidence != nullptr) {
        require_tensor(*confidence, DType::FP32, kSteps, batch_size, 1, 1, "confidence");
        const Range range{confidence->data, confidence->bytes(), "confidence"};
        for (const Tensor* other : std::initializer_list<const Tensor*>{
                 &candidate_ids, &unary_scores, &projected_hidden, &anchors, &predecessor_codebook,
                 &successor_codebook, &base_positions, &drafts, &proposal_q}) {
            if (overlaps(range, Range{other->data, other->bytes(), "operand"})) {
                throw std::invalid_argument("candidate_selector_path: confidence overlaps an operand");
            }
        }
        if (overlaps(range, Range{configs, static_cast<std::size_t>(batch_size) * sizeof(SamplingConfig), "configs"})) {
            throw std::invalid_argument("candidate_selector_path: confidence overlaps configs");
        }
    }

    detail::candidate_selector_path_dispatch(
        candidate_ids, unary_scores, projected_hidden, anchors, predecessor_codebook,
        successor_codebook, base_positions, configs, drafts, proposal_q, confidence, workspace, edge_softcap,
        couple_draws, stream);
}

} // namespace infernix::ops
