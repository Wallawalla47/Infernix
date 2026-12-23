#include "models/qwen4/execution/dflash2.h"
#include "models/qwen4/execution/forward.h"

#include "core/nvtx.h"
#include "infernix/ops/candidate_selector.h"
#include "infernix/ops/context_kv_materialize.h"
#include "infernix/ops/embedding.h"
#include "infernix/ops/ggml_rows.h"
#include "infernix/ops/linear.h"
#include "infernix/ops/linear_topk.h"
#include "infernix/ops/ggml_linear.h"
#include "infernix/ops/prepare_masked_block.h"
#include "infernix/ops/projection_fp32.h"
#include "infernix/ops/screened_head.h"
#include "infernix/ops/speculative_round.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>

namespace infernix::models::qwen4::execution {
namespace {

std::int32_t dim(std::uint64_t v) { return static_cast<std::int32_t>(v); }

// The drafter's top-16 candidates per position (the selector's lattice).
constexpr std::int32_t kCandidates = 16;

// A screened proposal's rows: the screen's 64 best, whatever lies near the first, since the selector's pairs can lift a low one.
constexpr ops::ScreenedHeadPolicy kCandidatePolicy{.margin = 1000.0F, .rescored = 64};

// Token rows: BF16 (packed at load or not), or a GGUF import's IQ4_XS rows decoded exactly (as Forward embeds them).
void embed_tokens(const Tensor& ids, const Weight& table, Tensor& out, cudaStream_t s, std::uint32_t* error) {
    const DeviceFault fault{.word = error, .value = kErrorTokenId};
    if (table.layout == QuantLayout::GgmlRows) {
        ops::ggml_embedding(ids, table, out, s, fault);
    } else {
        ops::embedding(ids, table, out, s, fault);
    }
}

// The fused Ops take Q8_G32_FP16 RowSplit projections (the official companion recipe's).
void require_q8(const Weight& weight, const char* name) {
    if (weight.qtype != QType::Q8_G32_FP16 || weight.layout != QuantLayout::RowSplit) {
        throw std::invalid_argument(std::string("Qwen4 DFlash2: ") + name +
                                    " must be q8_g32_fp16 (tools.convert recipe qwen3_8_flash_next_dflash2)");
    }
}

// The MLP's projections: Q8 as above, or both NVFP4 (block_scale_k16_m128x4) where the NVFP4 linear registers the
// drafter's shapes (Qwen4-35B-A3B's bundled drafter, recipes qwen4_35b_a3b_nvfp4*).
void require_mlp(const Weight& gate_up, const Weight& down) {
    const bool nvfp4 = gate_up.qtype == QType::NVFP4 && down.qtype == QType::NVFP4 &&
                       gate_up.layout == QuantLayout::BlockScaleK16M128x4 &&
                       down.layout == QuantLayout::BlockScaleK16M128x4;
    if (!nvfp4) {
        require_q8(gate_up, "the MLP gate/up projections");
        require_q8(down, "the MLP down projection");
    }
}

// The backbone's geometry of a Qwen4 drafter: its MLP's NVFP4 gate/up the fused SwiGLU (registered at Qwen4-35B-A3B's
// drafter shapes; Flash-Next's drafter is Q8 only).
models::dflash2::Geometry geometry_of(const TextConfig& text, const DFlash2Config& c) {
    return {.hidden        = dim(text.hidden_size),
            .heads         = dim(c.attention.heads),
            .kv_heads      = dim(c.attention.kv_heads),
            .head_dim      = dim(c.attention.head_dim),
            .intermediate  = dim(c.intermediate),
            .conv_group    = dim(c.conv_group),
            .window        = c.window,
            .rms_norm_eps  = c.rms_norm_eps,
            .rope_theta    = c.rope_theta,
            .mask_token_id = dim(c.mask_token_id),
            .mask          = c.causal ? ops::SlidingWindowMask::Causal : ops::SlidingWindowMask::Symmetric,
            .nvfp4_gate_up = models::dflash2::Nvfp4GateUp::FusedSwiGlu};
}

} // namespace

DFlash2::DFlash2(const Parameters& parameters, const DFlash2Config& config, ProposalHead head, DeviceContext& device,
                 WorkspaceArena& work, std::vector<CyclicKVCacheLayerView> ring, std::uint32_t max_context,
                 std::uint32_t* error)
    : parameters_(parameters), p_(parameters.dflash2.value()), config_(config), text_(parameters.model.config().text),
      geometry_(geometry_of(text_, config)), head_(head), device_(device), work_(work), ring_(std::move(ring)), max_context_(max_context), error_(error) {
    if (ring_.size() != config_.layers || p_.layers.size() != config_.layers) {
        throw std::invalid_argument("Qwen4 DFlash2: one context ring layer per drafter layer");
    }
    if (head_ == ProposalHead::Optimized && !parameters_.draft_head.rows) {
        throw std::invalid_argument("Qwen4 DFlash2: --lm-head-draft needs the proposal head");
    }
    const std::int32_t rows = head_ == ProposalHead::Optimized ? parameters_.draft_head.rows->weight.n
                                                               : dim(text_.vocab_size);
    const bool fused = head_ == ProposalHead::Optimized
                           ? !parameters_.draft_head.rows->is_ggml() &&
                                 parameters_.draft_head.rows->weight.qtype == QType::Q4_G64_FP16 && rows == 131072
                           : parameters_.output_head_weight && !parameters_.output_head_weight->is_ggml() &&
                                 parameters_.output_head_weight->weight.qtype == QType::Q8_G32_FP16;
    if (rows != dim(config_.head_rows) || fused != config_.fused_head) {
        throw std::logic_error("Qwen4 DFlash2: the bound head differs from the planned one");
    }
    require_q8(p_.feature_projection, "the feature projection");
    for (const auto& layer : p_.layers) {
        require_q8(layer.query_key_value, "the query/key/value projections");
        require_q8(layer.context_key, "the context key projection");
        require_q8(layer.context_value, "the context value projection");
        require_q8(layer.output, "the attention output projection");
        require_mlp(layer.gate_up, layer.down);
    }
    // The fused Ops' contract (context_kv_materialize: five or six local layers, eps 1e-6; the
    // selector's 16 candidates of rank 256).
    if (!ops::context_kv_materialize_layer_count(config_.layers) || config_.rms_norm_eps != 1e-6F ||
        config_.selector_top_k != static_cast<std::uint32_t>(kCandidates) || config_.conv_kernel != 2 ||
        config_.conv_group != 16) {
        throw std::invalid_argument("Qwen4 DFlash2: the drafter is outside the fused Ops' registered geometry");
    }
}

void DFlash2::materialize(const DFlash2ContextCall& call) {
    const cudaStream_t s = device_.stream;
    const std::int32_t W = call.features.ne[1], B = call.features.ne[2];
    if (call.features.dtype != DType::BF16 || call.features.ne[0] != dim(config_.feature_width(text_.hidden_size)) ||
        W <= 0 || B <= 0 || call.max_count > static_cast<std::uint32_t>(W) || call.min_count > call.max_count) {
        throw std::invalid_argument("Qwen4 DFlash2: context call geometry is invalid");
    }
    work_.reset();
    models::dflash2::materialize(p_, geometry_, call.features.view({call.features.ne[0], W * B}), W, B, call.positions,
                                 call.counts, call.slots, ring_, call.min_count, call.max_count, work_, s);
}

void DFlash2::head_candidates(const Tensor& hidden, Tensor& ids, Tensor& scores) {
    const cudaStream_t s = device_.stream;
    const std::int32_t columns = hidden.ne[1];
    const auto& head           = parameters_.draft_head;
    if (config_.fused_head) {
        if (head_ == ProposalHead::Optimized && head.screen && ops::screened_head_width(head.rows->weight.k) &&
            columns <= ops::kScreenedHeadMaxColumns) {
            ops::screened_head_candidates(hidden, head.rows->weight, *head.screen, kCandidatePolicy, head.token_ids, ids, scores,
                                          work_, s);
        } else if (head_ == ProposalHead::Optimized) {
            ops::linear_topk(hidden, head.rows->weight, head.token_ids, ids, scores, work_, s);
        } else {
            ops::linear_topk(hidden, parameters_.output_head_weight->weight,
                             dim(parameters_.model.resources().public_token_count), ids, scores, work_, s);
        }
        return;
    }
    // Any other head (a BF16 or GGUF text head, another proposal format): FP32 logits.
    auto scope              = work_.scope();
    const std::int32_t rows = dim(config_.head_rows);
    Tensor logits      = work_.alloc(DType::FP32, {rows, columns});
    if (head_ == ProposalHead::Optimized) {
        if (head.rows->is_ggml()) {
            ops::ggml_linear(hidden, head.rows->ggml, logits, nullptr, 0, work_, s, ops::LinearRoutes::Exact);
        } else {
            ops::projection_fp32(hidden, head.rows->weight, logits, s);
        }
    } else if (parameters_.output_head_weight && parameters_.output_head_weight->is_ggml()) {
        ops::ggml_linear(hidden, parameters_.output_head_weight->ggml, logits, nullptr, 0, work_, s, ops::LinearRoutes::Exact);
    } else if (parameters_.output_head_weight) {
        ops::projection_fp32(hidden, parameters_.output_head_weight->weight, logits, s);
    } else {
        const Tensor* rows_tensor[] = {&parameters_.output_head};
        ops::projection_fp32(hidden, rows_tensor, logits, s);
    }
    const std::int32_t valid = head_ == ProposalHead::Optimized ? rows : dim(parameters_.model.resources().public_token_count);
    // The candidates' raw logits, by the multi-CTA selection (candidates YK-01): their only consumer,
    // candidate_selector_path, takes a softmax over each position's 16 edges, which a per-column log-sum-exp
    // shifts and does not change, so no log-probabilities are needed (top_logprobs ran one CTA a column).
    // Measured against top_logprobs (2026-11-08, FP4-Local's BF16 text head, DFlash2 and n-gram auto, BF16 KV, three
    // ABBA blocks of fresh processes, the same tokens): the selection 193.3 -> 40.7 us a round; conv 207.5 -> 210.4
    // tok/s (0.9-1.8 % in each block), struct 465.3 -> 470.1 (1.0-1.1 %); the reproducible ids unchanged.
    ops::logits_topk(logits, valid, ids, scores, work_, s);
    if (head_ == ProposalHead::Optimized) {
        Tensor flat = ids.view({kCandidates * columns});
        ops::proposal_remap_token_ids(flat, static_cast<const std::int32_t*>(head.token_ids.data), rows, s);
    }
}

void DFlash2::propose(const DFlash2ProposalCall& call) {
    const cudaStream_t s = device_.stream;
    const std::int32_t H = dim(text_.hidden_size), W = call.width, B = call.batch, K = W - 1, columns = W * B;
    if (W < 2 || W > 16 || B < 1 || B > static_cast<std::int32_t>(kMaximumConcurrency) || call.configs == nullptr) {
        throw std::invalid_argument("Qwen4 DFlash2: proposal geometry is invalid");
    }
    const nvtx::ScopedRange range(nvtx::Name::DFlashProposal, nvtx::Category::DFlash, static_cast<std::uint64_t>(columns));
    work_.reset();
    Tensor ids       = call.ids;
    Tensor positions = call.positions;
    ops::prepare_masked_block(call.anchors, call.frontiers, call.valid_columns, dim(config_.mask_token_id), ids,
                              positions, s);
    Tensor residual = work_.alloc(DType::BF16, {H, W, B});
    {
        Tensor flat = residual.view({H, columns});
        embed_tokens(ids.view({columns}), parameters_.token_embedding, flat, s, error_);
    }
    // The layers, then the mask columns' final hidden, their head candidates and the selector's conditional path.
    Tensor hidden = models::dflash2::block(p_, geometry_, residual, positions, call.valid_columns, call.slots, ring_,
                                           {0, max_context_}, work_, s);
    Tensor candidates = call.candidates;
    Tensor ids_flat   = candidates.view({kCandidates, K * B});
    // A tree engine's one-row proposal keeps its lattice (scores, projection) for build_tree.
    const bool kept   = call.lattice_scores.data != nullptr;
    if (kept != (call.lattice_projected.data != nullptr) ||
        (kept && (call.lattice_scores.numel() != static_cast<std::int64_t>(kCandidates) * K * B ||
                  call.lattice_projected.numel() != static_cast<std::int64_t>(config_.selector_rank) * K * B))) {
        throw std::invalid_argument("Qwen4 DFlash2: a proposal's kept lattice does not match its block");
    }
    Tensor scores = kept ? call.lattice_scores.view({kCandidates, K * B}) : work_.alloc(DType::FP32, {kCandidates, K * B});
    head_candidates(hidden, ids_flat, scores);
    Tensor projected = kept ? call.lattice_projected.view({dim(config_.selector_rank), K * B})
                            : work_.alloc(DType::BF16, {dim(config_.selector_rank), K * B});
    ops::linear(hidden, p_.selector_hidden, projected, p_.selector_policy, work_, s);
    Tensor drafts     = call.drafts;
    Tensor q          = call.proposal_q;
    Tensor confidence = call.confidence;
    ops::candidate_selector_path(candidates, scores.view({kCandidates, K, B}),
                                 projected.view({dim(config_.selector_rank), K, B}), call.anchors,
                                 p_.predecessor_codebook, p_.successor_codebook, call.frontiers, call.configs, drafts, q,
                                 confidence.data != nullptr ? &confidence : nullptr, work_, s);
}

void DFlash2::build_tree(const DFlash2TreeCall& call) {
    const cudaStream_t s = device_.stream;
    const std::int32_t D = call.shape.main_depth;
    if (call.configs == nullptr || D < 1 || call.candidates.numel() != static_cast<std::int64_t>(kCandidates) * D ||
        call.scores.numel() != static_cast<std::int64_t>(kCandidates) * D ||
        call.projected.numel() != static_cast<std::int64_t>(config_.selector_rank) * D) {
        throw std::invalid_argument("Qwen4 DFlash2: a tree's lattice does not match its depth");
    }
    auto scope       = work_.scope();
    Tensor drafts    = call.drafts;
    Tensor columns   = call.column_candidates;
    Tensor q         = call.proposal_q;
    Tensor rows      = call.tree_rows;
    Tensor masks     = call.tree_masks;
    Tensor valid     = call.valid_columns;
    ops::candidate_selector_tree(call.candidates.view({kCandidates, D, 1}), call.scores.view({kCandidates, D, 1}),
                                 call.projected.view({dim(config_.selector_rank), D, 1}), call.anchors,
                                 p_.predecessor_codebook, p_.successor_codebook, call.frontiers, call.current_extents,
                                 call.configs, call.shape, drafts, columns, q, rows, masks, valid, work_, s);
}

std::size_t DFlash2::workspace_bytes(const TextConfig& text, const DFlash2Config& config, std::int32_t max_batch,
                                     std::int32_t max_width, std::int32_t context_columns, std::uint32_t max_context,
                                     bool trees) {
    constexpr auto kQ8           = QType::Q8_G32_FP16;
    constexpr auto kA16          = ops::LinearPolicy::A16Only;
    constexpr std::size_t kSlack = 256; // per allocation
    const models::dflash2::Geometry g = geometry_of(text, config);
    const std::size_t H                = text.hidden_size;
    // materialize, for the batched profile (up to kBatchedContextColumns per row) and one row's widest call.
    std::size_t context = 0;
    for (const std::int32_t columns : {std::min(context_columns, kBatchedContextColumns), context_columns}) {
        const std::int32_t rows = columns <= kBatchedContextColumns ? max_batch : 1;
        context = std::max(context, models::dflash2::materialize_bytes(g, static_cast<std::int32_t>(config.layers),
                                                                       dim(config.feature_width(text.hidden_size)),
                                                                       columns, rows));
    }
    // propose at the widest block (every buffer grows with W and B): the residual, one branch's buffers and scratch
    // (each scratch term its largest over the widths and row counts), then the head's candidates and the selector.
    const std::size_t W = static_cast<std::size_t>(max_width), B = static_cast<std::size_t>(max_batch);
    const std::size_t cells = W * B, masks = (W - 1) * B;
    models::dflash2::BlockTerms terms;
    for (std::int32_t w = 2; w <= max_width; ++w) {
        for (std::int32_t b = 1; b <= max_batch; ++b) {
            const models::dflash2::BlockTerms at = models::dflash2::block_terms(g, w, b, max_context);
            terms.prepare       = std::max(terms.prepare, at.prepare);
            terms.window        = std::max(terms.window, at.window);
            terms.add_attention = std::max(terms.add_attention, at.add_attention);
            terms.add_mlp       = std::max(terms.add_mlp, at.add_mlp);
            terms.swiglu        = std::max(terms.swiglu, at.swiglu);
        }
    }
    const std::size_t branches = models::dflash2::branch_bytes(g, terms, cells);
    // The head: linear_topk's scratch, or the FP32 logits of another head (and a GGUF head's
    // decode scratch). The selector's projection runs Q8 or BF16.
    std::size_t head = 0;
    if (config.fused_head) {
        head = ops::linear_topk_workspace_capacity_bytes(config.head_rows == 131072U ? QType::Q4_G64_FP16 : kQ8,
                                                         dim(config.head_rows), dim(H), 1, dim(masks));
        if (config.head_rows == 131072U) {
            head = std::max(head, ops::screened_head_workspace_bytes(dim(config.head_rows), ops::kScreenedHeadMaxColumns,
                                                                     kCandidatePolicy));
        }
    } else {
        // The FP32 logits, then either the GGUF head's decode scratch or logits_topk's selection scratch (the
        // projection's scratch is released before the selection allocates).
        head = static_cast<std::size_t>(config.head_rows) * masks * 4 + kSlack +
               std::max(config.ggml_head ? ops::ggml_linear_workspace_bytes(dim(H), dim(masks)) : std::size_t{0},
                        ops::logits_topk_workspace_capacity_bytes(dim(config.head_rows), 1, dim(masks)) + kSlack);
    }
    std::size_t selector = ops::candidate_selector_path_workspace_capacity_bytes(1, max_width - 1, 1, max_batch);
    for (const QType format : {kQ8, QType::BF16}) {
        try {
            selector = std::max(selector, ops::linear_workspace_capacity_bytes(format, dim(config.selector_rank), dim(H),
                                                                               kA16, 1, dim(masks)));
        } catch (const std::invalid_argument&) {}
    }
    const std::size_t tail = (H * masks * 2 + kSlack) + (kCandidates * masks * 4 + kSlack) +
                             (config.selector_rank * masks * 2 + kSlack) + std::max(head, selector);
    const std::size_t propose = (H * cells * 2 + kSlack) + std::max(branches, tail);
    // build_tree: one row's selector tree over the block's positions, the only allocation in its scope.
    const std::size_t tree =
        trees ? ops::candidate_selector_tree_workspace_capacity_bytes(max_width - 1, 1, 1) + kSlack : std::size_t{0};
    return std::max({context, propose, tree}) + (1ULL << 20); // alignment slack
}

} // namespace infernix::models::qwen4::execution
