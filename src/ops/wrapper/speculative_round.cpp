#include "infernix/ops/speculative_round.h"
#include "infernix/ops/speculative_tree.h"
#include "ops/common/sampling_workspace.h"
#include "ops/launcher/speculative_round.h"
#include "infernix/types.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

namespace infernix::ops {
namespace {

constexpr std::int32_t kSparseMaxDrafts        = 63;
constexpr std::int32_t kSparseCandidates       = 16;
constexpr std::int32_t kSparsePhysicalRows     = 248320;
constexpr std::int32_t kSparseTokenDomain      = 248077;
constexpr std::int32_t kSparseMaxBatch         = 8;

// The chain verifier takes the physical column stride from logits.
// Trees have their own registered geometry.
constexpr int sparse_chain_rows(int domain) {
    if (domain == kSparseTokenDomain) { return kSparsePhysicalRows; }
    return domain == 262144 ? domain : 0;
}

std::size_t speculative_workspace_row_bytes(std::int32_t token_domain, std::int32_t min_drafts,
                                            std::int32_t max_drafts) {
    if (min_drafts >= kSpeculativeSamplerMaxColumns) { return 0; }
    return make_sampling_workspace_layout(token_domain,
                                          std::min(max_drafts + 1, kSpeculativeSamplerMaxColumns),
                                          kSpeculativeSamplerMaxColumns)
        .bytes;
}

void require_contiguous_nonnull(const Tensor& t, const char* op, const char* name) {
    if (!t.is_contiguous()) {
        throw std::invalid_argument(std::string(op) + ": " + name + " must be contiguous");
    }
    if (t.data == nullptr) {
        throw std::invalid_argument(std::string(op) + ": " + name + " data must be non-null");
    }
}

void require_dtype(const Tensor& t, DType dtype, const char* op, const char* name) {
    if (t.dtype != dtype) {
        throw std::invalid_argument(std::string(op) + ": invalid dtype for " + name);
    }
    require_contiguous_nonnull(t, op, name);
}

void require_scalar(const Tensor& t, DType dtype, const char* op, const char* name) {
    require_dtype(t, dtype, op, name);
    if (t.ne[0] != 1 || t.ne[1] != 1 || t.ne[2] != 1 || t.ne[3] != 1) {
        throw std::invalid_argument(std::string(op) + ": invalid scalar shape for " + name);
    }
}

void require_vector(const Tensor& t, DType dtype, std::int32_t n, const char* op,
                    const char* name) {
    require_dtype(t, dtype, op, name);
    if (n <= 0 || t.ne[0] != n || t.ne[1] != 1 || t.ne[2] != 1 || t.ne[3] != 1) {
        throw std::invalid_argument(std::string(op) + ": invalid vector shape for " + name);
    }
}

void require_matrix(const Tensor& t, DType dtype, std::int32_t rows, std::int32_t cols,
                    const char* op, const char* name) {
    require_dtype(t, dtype, op, name);
    if (rows <= 0 || cols <= 0 || t.ne[0] != rows || t.ne[1] != cols || t.ne[2] != 1 ||
        t.ne[3] != 1) {
        throw std::invalid_argument(std::string(op) + ": invalid matrix shape for " + name);
    }
}

// Verification logits: FP32 or BF16.
void require_logits_dtype(const Tensor& t, const char* op) {
    if (t.dtype != DType::FP32 && t.dtype != DType::BF16) {
        throw std::invalid_argument(std::string(op) + ": logits must be FP32 or BF16");
    }
}

void require_tensor3(const Tensor& t, DType dtype, std::int32_t n0, std::int32_t n1,
                     std::int32_t n2, const char* op, const char* name) {
    require_dtype(t, dtype, op, name);
    if (n0 <= 0 || n1 <= 0 || n2 <= 0 || t.ne[0] != n0 || t.ne[1] != n1 || t.ne[2] != n2 ||
        t.ne[3] != 1) {
        throw std::invalid_argument(std::string(op) + ": invalid shape for " + name);
    }
}

} // namespace

std::size_t speculative_accept_greedy_drafts_workspace_capacity_bytes(std::int32_t token_domain,
                                                                      std::int32_t min_drafts,
                                                                      std::int32_t max_drafts,
                                                                      std::int32_t min_batch,
                                                                      std::int32_t max_batch) {
    if (token_domain <= 0 || min_drafts <= 0 || max_drafts < min_drafts || min_batch <= 0 ||
        max_batch < min_batch || max_drafts == std::numeric_limits<std::int32_t>::max()) {
        throw std::invalid_argument("speculative accept workspace: invalid draft interval");
    }
    const std::size_t row_bytes =
        speculative_workspace_row_bytes(token_domain, min_drafts, max_drafts);
    if (row_bytes != 0 &&
        static_cast<std::size_t>(max_batch) > std::numeric_limits<std::size_t>::max() / row_bytes) {
        throw std::overflow_error("speculative accept workspace capacity overflows size_t");
    }
    return row_bytes * static_cast<std::size_t>(max_batch);
}

std::size_t speculative_accept_sparse_drafts_workspace_capacity_bytes(
    std::int32_t token_domain, SpeculativeAcceptExecutionEnvelope envelope, std::int32_t min_drafts,
    std::int32_t max_drafts, std::int32_t min_batch, std::int32_t max_batch) {
    if (!sparse_chain_rows(token_domain) || min_drafts < 1 || max_drafts < min_drafts ||
        max_drafts > kSparseMaxDrafts || min_batch < 1 || max_batch < min_batch ||
        max_batch > kSparseMaxBatch) {
        throw std::invalid_argument("sparse speculative accept workspace: unsupported profile");
    }
    if (envelope.all_rows_greedy_without_penalties) { return 0; }
    const std::size_t row_bytes =
        speculative_workspace_row_bytes(token_domain, min_drafts, max_drafts);
    return row_bytes * static_cast<std::size_t>(max_batch);
}

void speculative_prepare_verify_inputs(const Tensor& anchors, const Tensor& drafts,
                                       const Tensor& base_positions, const Tensor& current_extents,
                                       Tensor& verify_ids, Tensor& positions, cudaStream_t stream) {
    constexpr const char* op = "speculative_prepare_verify_inputs";
    const std::int32_t k     = drafts.ne[0];
    const std::int32_t batch = drafts.ne[1];
    if (k < 1) { throw std::invalid_argument("speculative_prepare_verify_inputs: K must be >=1"); }
    if (batch < 1) {
        throw std::invalid_argument("speculative_prepare_verify_inputs: B must be >=1");
    }
    require_vector(anchors, DType::I32, batch, op, "anchors");
    require_matrix(drafts, DType::I32, k, batch, op, "drafts");
    require_vector(base_positions, DType::I32, batch, op, "base_positions");
    require_vector(current_extents, DType::I32, batch, op, "current_extents");
    require_matrix(verify_ids, DType::I32, k + 1, batch, op, "verify_ids");
    require_matrix(positions, DType::I32, k + 1, batch, op, "positions");
    detail::speculative_prepare_verify_inputs_launch(
        anchors, drafts, base_positions, current_extents, verify_ids, positions, stream);
}

void speculative_prepare_verify_ids(const Tensor& anchors, const Tensor& drafts,
                                    const Tensor& current_extents, Tensor& verify_ids,
                                    cudaStream_t stream) {
    constexpr const char* op = "speculative_prepare_verify_ids";
    const std::int32_t k     = drafts.ne[0];
    const std::int32_t batch = drafts.ne[1];
    if (k < 1 || batch < 1) {
        throw std::invalid_argument("speculative_prepare_verify_ids: K and B must be positive");
    }
    require_vector(anchors, DType::I32, batch, op, "anchors");
    require_matrix(drafts, DType::I32, k, batch, op, "drafts");
    require_vector(current_extents, DType::I32, batch, op, "current_extents");
    require_matrix(verify_ids, DType::I32, k + 1, batch, op, "verify_ids");
    detail::speculative_prepare_verify_ids_launch(anchors, drafts, current_extents, verify_ids,
                                                  stream);
}

void speculative_overlay_copy_proposals(const Tensor& copy_rows, const Tensor& copy_drafts,
                                        const Tensor& copy_candidates, const Tensor& copy_q,
                                        Tensor& drafts, Tensor& candidates, Tensor& proposal_q,
                                        cudaStream_t stream) {
    constexpr const char* op = "speculative_overlay_copy_proposals";
    const std::int32_t k     = drafts.ne[0];
    const std::int32_t batch = drafts.ne[1];
    if (k < 1 || batch < 1 || batch > static_cast<std::int32_t>(kMaximumConcurrency)) {
        throw std::invalid_argument(
            "speculative_overlay_copy_proposals: K must be >=1 and B must be in [1,8]");
    }
    require_vector(copy_rows, DType::I32, batch, op, "copy_rows");
    require_matrix(copy_drafts, DType::I32, k, batch, op, "copy_drafts");
    require_matrix(drafts, DType::I32, k, batch, op, "drafts");
    const bool sparse = candidates.data != nullptr;
    if (sparse != (proposal_q.data != nullptr) || sparse != (copy_candidates.data != nullptr) ||
        sparse != (copy_q.data != nullptr)) {
        throw std::invalid_argument(
            "speculative_overlay_copy_proposals: sparse planes must be all present or all empty");
    }
    if (sparse) {
        require_tensor3(copy_candidates, DType::I32, kSparseSpeculativeCandidates, k, batch, op,
                        "copy_candidates");
        require_tensor3(candidates, DType::I32, kSparseSpeculativeCandidates, k, batch, op,
                        "candidates");
        require_tensor3(copy_q, DType::FP32, kSparseSpeculativeCandidates, k, batch, op, "copy_q");
        require_tensor3(proposal_q, DType::FP32, kSparseSpeculativeCandidates, k, batch, op,
                        "proposal_q");
    }
    detail::speculative_overlay_copy_proposals_launch(copy_rows, copy_drafts, copy_candidates,
                                                      copy_q, drafts, candidates, proposal_q,
                                                      stream);
}

void speculative_one_hot_proposals(const Tensor& skip_rows, const Tensor& drafts, std::int32_t token_domain,
                                   Tensor& candidates, Tensor& proposal_q, cudaStream_t stream) {
    constexpr const char* op = "speculative_one_hot_proposals";
    const std::int32_t k     = drafts.ne[0];
    const std::int32_t batch = drafts.ne[1];
    if (k < 1 || batch < 1 || batch > static_cast<std::int32_t>(kMaximumConcurrency) ||
        token_domain <= kSparseSpeculativeCandidates) {
        throw std::invalid_argument(
            "speculative_one_hot_proposals: K must be >=1, B in [1,8] and the token domain above 16");
    }
    if (skip_rows.data != nullptr) { require_vector(skip_rows, DType::I32, batch, op, "skip_rows"); }
    require_matrix(drafts, DType::I32, k, batch, op, "drafts");
    require_tensor3(candidates, DType::I32, kSparseSpeculativeCandidates, k, batch, op, "candidates");
    require_tensor3(proposal_q, DType::FP32, kSparseSpeculativeCandidates, k, batch, op, "proposal_q");
    detail::speculative_one_hot_proposals_launch(skip_rows, drafts, token_domain, candidates, proposal_q, stream);
}

void speculative_sample_sparse_drafts(const Tensor& rows, const Tensor& logprobs, const std::int32_t* token_ids,
                                      const SamplingConfig* configs, const Tensor& positions, std::uint32_t draw,
                                      Tensor& drafts,
                                      Tensor& candidate_ids, Tensor& proposal_q, Tensor& confidence,
                                      cudaStream_t stream) {
    constexpr const char* op = "speculative_sample_sparse_drafts";
    const std::int32_t count   = rows.ne[0];
    const std::int32_t columns = rows.ne[1];
    if (count < 1 || count > kSparseCandidates) {
        throw std::invalid_argument("speculative_sample_sparse_drafts: rows must hold 1..16 ranks");
    }
    if (columns < 1 || columns > kSparseMaxBatch) {
        throw std::invalid_argument("speculative_sample_sparse_drafts: T must be 1..8");
    }
    if (configs == nullptr) { throw std::invalid_argument("speculative_sample_sparse_drafts: configs must be non-null"); }
    require_matrix(rows, DType::I32, count, columns, op, "rows");
    require_matrix(logprobs, DType::FP32, count, columns, op, "logprobs");
    require_vector(positions, DType::I32, columns, op, "positions");
    require_vector(drafts, DType::I32, columns, op, "drafts");
    require_matrix(candidate_ids, DType::I32, kSparseCandidates, columns, op, "candidate_ids");
    require_matrix(proposal_q, DType::FP32, kSparseCandidates, columns, op, "proposal_q");
    if (confidence.data != nullptr) { require_vector(confidence, DType::FP32, columns, op, "confidence"); }
    detail::speculative_sample_sparse_drafts_launch(rows, logprobs, token_ids, configs, positions, draw, drafts,
                                                    candidate_ids, proposal_q, confidence, stream);
}

void speculative_couple_sparse_drafts(const Tensor& rows, const Tensor& logprobs, const std::int32_t* token_ids,
                                      const SamplingConfig* configs, const Tensor& positions, std::int32_t offset,
                                      Tensor& drafts, Tensor& confidence, cudaStream_t stream) {
    constexpr const char* op   = "speculative_couple_sparse_drafts";
    const std::int32_t count   = rows.ne[0];
    const std::int32_t columns = rows.ne[1];
    if (count < 1 || count > kSparseCandidates || columns < 1 || columns > kSparseMaxBatch || configs == nullptr) {
        throw std::invalid_argument("speculative_couple_sparse_drafts: rows must be [1..16, 1..8], configs non-null");
    }
    require_matrix(rows, DType::I32, count, columns, op, "rows");
    require_matrix(logprobs, DType::FP32, count, columns, op, "logprobs");
    require_vector(positions, DType::I32, columns, op, "positions");
    require_vector(drafts, DType::I32, columns, op, "drafts");
    if (confidence.data != nullptr) { require_vector(confidence, DType::FP32, columns, op, "confidence"); }
    detail::speculative_couple_sparse_drafts_launch(rows, logprobs, token_ids, configs, positions, offset, drafts,
                                                    confidence, stream);
}

std::size_t speculative_couple_drafts_workspace_bytes(std::int32_t valid_rows, std::int32_t columns) {
    if (valid_rows <= kSamplerTileItems || columns < 1) {
        throw std::invalid_argument("speculative_couple_drafts: more than 256 valid rows and T >= 1 required");
    }
    return detail::speculative_couple_drafts_workspace_exact_bytes(valid_rows, columns);
}

void speculative_couple_drafts(const Tensor& logits, std::int32_t valid_rows, const std::int32_t* token_ids,
                               const SamplingConfig* configs, const Tensor& positions, std::int32_t offset,
                               Tensor& drafts, Tensor& probability, WorkspaceArena& workspace,
                               cudaStream_t stream) {
    constexpr const char* op   = "speculative_couple_drafts";
    const std::int32_t columns = logits.ne[1];
    require_logits_dtype(logits, op);
    require_contiguous_nonnull(logits, op, "logits");
    if (logits.ne[2] != 1 || logits.ne[3] != 1 || columns < 1 || valid_rows <= kSamplerTileItems ||
        valid_rows > logits.ne[0]) {
        throw std::invalid_argument("speculative_couple_drafts: logits must be [physical_rows,T] with 256 < "
                                    "valid_rows <= physical_rows");
    }
    const std::size_t bytes = speculative_couple_drafts_workspace_bytes(valid_rows, columns);
    if (configs == nullptr) { throw std::invalid_argument("speculative_couple_drafts: configs must be non-null"); }
    require_vector(positions, DType::I32, columns, op, "positions");
    require_vector(drafts, DType::I32, columns, op, "drafts");
    if (probability.data != nullptr) { require_vector(probability, DType::FP32, columns, op, "probability"); }
    auto scratch_scope = workspace.scope();
    const DeviceSpan scratch = workspace.alloc_bytes(bytes);
    detail::speculative_couple_drafts_launch(logits, valid_rows, token_ids, configs, positions, offset, drafts,
                                             probability, scratch, stream);
}

void speculative_accept_greedy_drafts(const Tensor& target_tokens, const Tensor& logits,
                                      const Tensor& drafts, const Tensor& current_extents,
                                      Tensor& lengths, Tensor& anchors, Tensor& licensed_tokens,
                                      Tensor& licensed_counts, Tensor& accepted,
                                      std::int32_t token_domain, const SamplingConfig* configs,
                                      WorkspaceArena& workspace, cudaStream_t stream) {
    constexpr const char* op = "speculative_accept_greedy_drafts";
    const std::int32_t k     = drafts.ne[0];
    const std::int32_t batch = drafts.ne[1];
    if (k < 1) { throw std::invalid_argument("speculative_accept_greedy_drafts: K must be >=1"); }
    if (batch < 1) {
        throw std::invalid_argument("speculative_accept_greedy_drafts: B must be >=1");
    }
    require_matrix(target_tokens, DType::I32, k + 1, batch, op, "target_tokens");
    require_logits_dtype(logits, op);
    if (logits.ne[0] <= 0 || logits.ne[1] != k + 1 || logits.ne[2] != batch || logits.ne[3] != 1) {
        throw std::invalid_argument(
            "speculative_accept_greedy_drafts: logits must be [physical_rows,K+1,B]");
    }
    if (token_domain <= 0 || token_domain > logits.ne[0]) {
        throw std::invalid_argument(
            "speculative_accept_greedy_drafts: token_domain must be in [1, logits.ne[0]]");
    }
    require_matrix(drafts, DType::I32, k, batch, op, "drafts");
    require_vector(current_extents, DType::I32, batch, op, "current_extents");
    require_vector(lengths, DType::I32, batch, op, "lengths");
    require_vector(anchors, DType::I32, batch, op, "anchors");
    require_matrix(licensed_tokens, DType::I32, k + 1, batch, op, "licensed_tokens");
    require_vector(licensed_counts, DType::I32, batch, op, "licensed_counts");
    require_vector(accepted, DType::I32, batch, op, "accepted");
    if (configs == nullptr) {
        throw std::invalid_argument("speculative_accept_greedy_drafts: configs must be non-null");
    }
    auto scratch_scope = workspace.scope();
    const std::size_t bytes =
        speculative_accept_greedy_drafts_workspace_capacity_bytes(token_domain, k, k, batch, batch);
    const DeviceSpan scratch = bytes == 0 ? DeviceSpan{} : workspace.alloc_bytes(bytes);
    detail::speculative_accept_greedy_drafts_launch(
        target_tokens, logits, drafts, current_extents, lengths, anchors, licensed_tokens,
        licensed_counts, accepted, token_domain, configs, scratch, stream);
}

void speculative_accept_sparse_drafts(
    const Tensor& target_tokens, const Tensor& logits, const Tensor& drafts,
    const Tensor& candidate_ids, const Tensor& proposal_q, const Tensor& current_extents,
    Tensor& round_lengths, Tensor& round_anchors, Tensor& licensed_tokens, Tensor& licensed_counts,
    Tensor& accepted_drafts, std::int32_t token_domain, const SamplingConfig* configs,
    SpeculativeAcceptExecutionEnvelope envelope, WorkspaceArena& workspace, cudaStream_t stream,
    const PackedRows* packed) {
    constexpr const char* op = "speculative_accept_sparse_drafts";
    const int physical = sparse_chain_rows(token_domain);
    if (!physical) {
        throw std::invalid_argument(
            "speculative_accept_sparse_drafts: token_domain must be 248077 or 262144");
    }
    const std::int32_t k = drafts.ne[0];
    if (k < 1 || k > kSparseMaxDrafts)
        throw std::invalid_argument("speculative_accept_sparse_drafts: K must be 1..63");
    const std::int32_t columns = k + 1;
    const std::int32_t batch   = drafts.ne[1];
    if (batch < 1 || batch > kSparseMaxBatch) {
        throw std::invalid_argument("speculative_accept_sparse_drafts: B must be 1..8");
    }
    require_logits_dtype(logits, op);
    if (packed != nullptr) {
        require_packed_rows(*packed, packed->columns, batch, op);
        if (packed->sequences != batch) {
            throw std::invalid_argument("speculative_accept_sparse_drafts: a packed round has one sequence a row of drafts");
        }
        require_vector(target_tokens, DType::I32, packed->columns, op, "target_tokens");
        require_matrix(logits, logits.dtype, physical, packed->columns, op, "logits");
    } else {
        require_matrix(target_tokens, DType::I32, columns, batch, op, "target_tokens");
        require_tensor3(logits, logits.dtype, physical, columns, batch, op, "logits");
    }
    require_matrix(drafts, DType::I32, k, batch, op, "drafts");
    require_tensor3(candidate_ids, DType::I32, kSparseCandidates, k, batch, op, "candidate_ids");
    require_tensor3(proposal_q, DType::FP32, kSparseCandidates, k, batch, op, "proposal_q");
    require_vector(current_extents, DType::I32, batch, op, "current_extents");
    require_vector(round_lengths, DType::I32, batch, op, "round_lengths");
    require_vector(round_anchors, DType::I32, batch, op, "round_anchors");
    require_matrix(licensed_tokens, DType::I32, columns, batch, op, "licensed_tokens");
    require_vector(licensed_counts, DType::I32, batch, op, "licensed_counts");
    require_vector(accepted_drafts, DType::I32, batch, op, "accepted_drafts");
    if (configs == nullptr) {
        throw std::invalid_argument("speculative_accept_sparse_drafts: configs must be non-null");
    }

    auto scratch_scope      = workspace.scope();
    const std::size_t bytes = speculative_accept_sparse_drafts_workspace_capacity_bytes(
        token_domain, envelope, k, k, batch, batch);
    const DeviceSpan scratch = bytes == 0 ? DeviceSpan{} : workspace.alloc_bytes(bytes);
    detail::speculative_accept_sparse_drafts_launch(
        target_tokens, logits, drafts, candidate_ids, proposal_q, current_extents, round_lengths,
        round_anchors, licensed_tokens, licensed_counts, accepted_drafts, token_domain, configs,
        envelope.all_rows_greedy_without_penalties,
        envelope.block_verification && !envelope.all_rows_greedy_without_penalties, scratch, stream, packed);
}

std::size_t speculative_accept_sparse_tree_workspace_capacity_bytes(std::int32_t token_domain,
                                                                    std::int32_t width,
                                                                    std::int32_t min_batch,
                                                                    std::int32_t max_batch) {
    if (token_domain != kSparseTokenDomain || min_batch < 1 || max_batch < min_batch ||
        max_batch > kSparseMaxBatch || width < 2 || width > kSpeculativeTreeMaxNodes) {
        throw std::invalid_argument("sparse speculative tree workspace: unsupported profile");
    }
    const std::size_t row_bytes =
        make_sampling_workspace_layout(token_domain, width, kSpeculativeSamplerMaxColumns).bytes;
    return row_bytes * static_cast<std::size_t>(max_batch);
}

void speculative_prepare_tree_verify_inputs(const Tensor& anchors, const Tensor& drafts,
                                            const Tensor& base_positions, const Tensor& tree_rows,
                                            Tensor& verify_ids, Tensor& positions,
                                            Tensor& rope_positions, cudaStream_t stream) {
    constexpr const char* op = "speculative_prepare_tree_verify_inputs";
    const std::int32_t k     = drafts.ne[0];
    const std::int32_t batch = drafts.ne[1];
    if (k < 1 || k + 1 > kSpeculativeTreeMaxNodes || batch < 1 ||
        batch > static_cast<std::int32_t>(kMaximumConcurrency)) {
        throw std::invalid_argument(
            "speculative_prepare_tree_verify_inputs: drafts must be [W-1,B] with W<=32, B<=8");
    }
    require_vector(anchors, DType::I32, batch, op, "anchors");
    require_matrix(drafts, DType::I32, k, batch, op, "drafts");
    require_vector(base_positions, DType::I32, batch, op, "base_positions");
    validate_speculative_tree_rows(tree_rows, batch, op);
    require_matrix(verify_ids, DType::I32, k + 1, batch, op, "verify_ids");
    require_matrix(positions, DType::I32, k + 1, batch, op, "positions");
    require_matrix(rope_positions, DType::I32, k + 1, batch, op, "rope_positions");
    detail::speculative_prepare_tree_verify_inputs_launch(
        anchors, drafts, base_positions, tree_rows, verify_ids, positions, rope_positions, stream);
}

void speculative_accept_sparse_tree(const Tensor& target_tokens, const Tensor& logits,
                                    const Tensor& drafts, const Tensor& candidate_ids,
                                    const Tensor& proposal_q, const Tensor& current_extents,
                                    const Tensor& tree_rows, Tensor& round_lengths,
                                    Tensor& round_anchors, Tensor& licensed_tokens,
                                    Tensor& licensed_counts, Tensor& accepted_drafts,
                                    Tensor& accepted_path, Tensor& accepted_branch,
                                    std::int32_t token_domain, const SamplingConfig* configs,
                                    WorkspaceArena& workspace, cudaStream_t stream) {
    constexpr const char* op = "speculative_accept_sparse_tree";
    if (token_domain != kSparseTokenDomain) {
        throw std::invalid_argument("speculative_accept_sparse_tree: token_domain must be 248077");
    }
    const std::int32_t columns = logits.ne[1];
    const std::int32_t k       = columns - 1;
    const std::int32_t batch   = drafts.ne[1];
    if (k < 1 || columns > kSpeculativeTreeMaxNodes || drafts.ne[0] != k || batch < 1 ||
        batch > kSparseMaxBatch) {
        throw std::invalid_argument(
            "speculative_accept_sparse_tree: drafts must be [W-1,B] with W<=32 and B in [1,8]");
    }
    require_matrix(target_tokens, DType::I32, columns, batch, op, "target_tokens");
    require_logits_dtype(logits, op);
    require_tensor3(logits, logits.dtype, kSparsePhysicalRows, columns, batch, op, "logits");
    require_matrix(drafts, DType::I32, k, batch, op, "drafts");
    require_tensor3(candidate_ids, DType::I32, kSparseCandidates, k, batch, op, "candidate_ids");
    require_tensor3(proposal_q, DType::FP32, kSparseCandidates, k, batch, op, "proposal_q");
    require_vector(current_extents, DType::I32, batch, op, "current_extents");
    validate_speculative_tree_rows(tree_rows, batch, op);
    require_vector(round_lengths, DType::I32, batch, op, "round_lengths");
    require_vector(round_anchors, DType::I32, batch, op, "round_anchors");
    require_matrix(licensed_tokens, DType::I32, columns, batch, op, "licensed_tokens");
    require_vector(licensed_counts, DType::I32, batch, op, "licensed_counts");
    require_vector(accepted_drafts, DType::I32, batch, op, "accepted_drafts");
    require_matrix(accepted_path, DType::I32, columns, batch, op, "accepted_path");
    require_vector(accepted_branch, DType::I32, batch, op, "accepted_branch");
    if (configs == nullptr) {
        throw std::invalid_argument("speculative_accept_sparse_tree: configs must be non-null");
    }
    auto scratch_scope      = workspace.scope();
    const std::size_t bytes = speculative_accept_sparse_tree_workspace_capacity_bytes(
        token_domain, columns, batch, batch);
    const DeviceSpan scratch = workspace.alloc_bytes(bytes);
    detail::speculative_accept_sparse_tree_launch(
        target_tokens, logits, drafts, candidate_ids, proposal_q, current_extents, tree_rows,
        round_lengths, round_anchors, licensed_tokens, licensed_counts, accepted_drafts,
        accepted_path, accepted_branch, token_domain, configs, false, scratch, stream);
}

void speculative_select_accepted_hidden(const Tensor& hidden, const Tensor& selectors, Tensor& out,
                                        cudaStream_t stream) {
    constexpr const char* op = "speculative_select_accepted_hidden";
    require_dtype(hidden, DType::BF16, op, "hidden");
    if (hidden.ne[0] <= 0 || hidden.ne[1] <= 0 || hidden.ne[2] <= 0 || hidden.ne[3] != 1) {
        throw std::invalid_argument("speculative_select_accepted_hidden: invalid hidden shape");
    }
    require_vector(selectors, DType::I32, hidden.ne[2], op, "selectors");
    require_dtype(out, DType::BF16, op, "out");
    if (out.ne[0] != hidden.ne[0] || out.ne[1] != hidden.ne[2] || out.ne[2] != 1 ||
        out.ne[3] != 1) {
        throw std::invalid_argument("speculative_select_accepted_hidden: invalid output shape");
    }
    detail::speculative_select_accepted_hidden_launch(hidden, selectors, out, stream);
}

void proposal_remap_token_ids(Tensor& proposal_tokens, const std::int32_t* id_map, std::int32_t n,
                              cudaStream_t stream) {
    constexpr const char* op = "proposal_remap_token_ids";
    require_dtype(proposal_tokens, DType::I32, op, "proposal_tokens");
    if (proposal_tokens.ne[0] <= 0 || proposal_tokens.ne[1] != 1 || proposal_tokens.ne[2] != 1 ||
        proposal_tokens.ne[3] != 1) {
        throw std::invalid_argument(
            "proposal_remap_token_ids: proposal_tokens must be a non-empty vector");
    }
    if (id_map == nullptr || n <= 0) {
        throw std::invalid_argument("proposal_remap_token_ids: id_map must be non-null and n>0");
    }
    detail::proposal_remap_token_ids_launch(proposal_tokens, id_map, n, stream);
}

} // namespace infernix::ops
