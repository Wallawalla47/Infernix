#include "models/qwen4/execution/dflash2.h"
#include "models/qwen4/execution/forward.h"

#include "core/nvtx.h"
#include "infernix/ops/attn_input_proj.h"
#include "infernix/ops/candidate_selector.h"
#include "infernix/ops/context_kv_materialize.h"
#include "infernix/ops/dynamic_grouped_conv.h"
#include "infernix/ops/embedding.h"
#include "infernix/ops/ggml_rows.h"
#include "infernix/ops/linear.h"
#include "infernix/ops/linear_swiglu.h"
#include "infernix/ops/linear_topk.h"
#include "infernix/ops/ggml_linear.h"
#include "infernix/ops/prepare_masked_block.h"
#include "infernix/ops/projection_fp32.h"
#include "infernix/ops/rmsnorm.h"
#include "infernix/ops/rmsnorm_pack_tail.h"
#include "infernix/ops/rmsnorm_rope.h"
#include "infernix/ops/sliding_window_attention.h"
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

void project(const Tensor& x, const LinearParameters& p, Tensor& out, WorkspaceArena& work, cudaStream_t s) {
    ops::linear(x, p.weight, out, p.policy, work, s);
}

// Token rows: BF16 (packed at load or not), or a GGUF import's IQ4_XS rows decoded exactly (as Forward embeds them).
void embed_tokens(const Tensor& ids, const Weight& table, Tensor& out, cudaStream_t s, std::uint32_t* error) {
    const DeviceFault fault{.word = error, .value = kErrorTokenId};
    if (table.layout == QuantLayout::GgmlRows) {
        ops::ggml_embedding(ids, table, out, s, fault);
    } else {
        ops::embedding(ids, table, out, s, fault);
    }
}

// The norm and dynamic-conv prepare in an arena of its own carved from `work`; a call that needs no
// scratch (the fused route: H 2560, at most 16 columns) runs in `work` itself, as an arena cannot be empty.
void prepare(const Tensor& residual, const Tensor& norm, float eps, const Tensor& base, const Weight& projection,
             Tensor& prepared, Tensor& delta, WorkspaceArena& work, cudaStream_t s) {
    const std::size_t bytes = ops::rmsnorm_dynamic_grouped_conv_prepare_workspace_capacity_bytes(
        residual.ne[0], residual.ne[1], residual.ne[1], residual.ne[2], residual.ne[2]);
    if (bytes == 0) {
        ops::rmsnorm_dynamic_grouped_conv_prepare(residual, norm, eps, base, projection, prepared, delta, work, s);
        return;
    }
    WorkspaceArena scratch(work.alloc_bytes(bytes));
    ops::rmsnorm_dynamic_grouped_conv_prepare(residual, norm, eps, base, projection, prepared, delta, scratch, s);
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

// An NVFP4 MLP's workspace at a drafter geometry, or nothing where its shapes are not registered (Flash-Next's
// drafter: Q8 only): the fused SwiGLU's and the conv-add's NVFP4 route.
struct Nvfp4MlpWorkspace {
    std::size_t gate_up = 0, add = 0;
};
Nvfp4MlpWorkspace nvfp4_mlp_workspace(std::int32_t hidden, std::int32_t intermediate, std::int32_t width,
                                      std::int32_t batch, std::int32_t columns) {
    try {
        return {.gate_up = ops::linear_swiglu_workspace_capacity_bytes(QType::NVFP4, 2 * intermediate, hidden,
                                                                       ops::LinearPolicy::A16Only, 1, columns),
                .add     = ops::linear_dynamic_grouped_conv_add_workspace_capacity_bytes(hidden, intermediate, width, width,
                                                                                         batch, batch, QType::NVFP4)};
    } catch (const std::invalid_argument&) { return {}; }
}

} // namespace

DFlash2::DFlash2(const Parameters& parameters, const DFlash2Config& config, ProposalHead head, DeviceContext& device,
                 WorkspaceArena& work, std::vector<CyclicKVCacheLayerView> ring, std::uint32_t max_context,
                 std::uint32_t* error)
    : parameters_(parameters), p_(parameters.dflash2.value()), config_(config), text_(parameters.model.config().text),
      head_(head), device_(device), work_(work), ring_(std::move(ring)), max_context_(max_context), error_(error) {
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
    require_q8(p_.feature_projection.weight, "the feature projection");
    for (const auto& layer : p_.layers) {
        require_q8(layer.query_key_value, "the query/key/value projections");
        require_q8(layer.context_key.weight, "the context key projection");
        require_q8(layer.context_value.weight, "the context value projection");
        require_q8(layer.output.weight, "the attention output projection");
        require_mlp(layer.gate_up.weight, layer.down.weight);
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
    const std::int32_t H = dim(text_.hidden_size), W = call.features.ne[1], B = call.features.ne[2];
    if (call.features.dtype != DType::BF16 || call.features.ne[0] != dim(config_.feature_width(text_.hidden_size)) ||
        W <= 0 || B <= 0 || call.max_count > static_cast<std::uint32_t>(W) || call.min_count > call.max_count) {
        throw std::invalid_argument("Qwen4 DFlash2: context call geometry is invalid");
    }
    const nvtx::ScopedRange range(nvtx::Name::DFlashContextAppend, nvtx::Category::DFlash, static_cast<std::uint64_t>(W * B));
    work_.reset();
    Tensor projected = work_.alloc(DType::BF16, {H, W * B});
    project(call.features.view({call.features.ne[0], W * B}), p_.feature_projection, projected, work_, s);
    Tensor context = work_.alloc(DType::BF16, {H, W, B});
    Tensor flat    = context.view({H, W * B});
    ops::rmsnorm(projected, p_.context_norm, config_.rms_norm_eps, false, flat, s);
    std::array<ops::ContextKVMaterializeLayerView, ops::kContextKVMaterializeMaxLayers> layers;
    for (std::size_t l = 0; l < config_.layers; ++l) {
        const auto& layer = p_.layers[l];
        layers[l]         = {layer.context_key.weight, layer.context_value.weight, layer.key_norm, ring_[l]};
    }
    ops::context_kv_materialize(context, call.positions, call.counts, call.slots,
                                std::span(layers.data(), config_.layers), config_.rope_theta,
                                {call.min_count, call.max_count}, work_, s);
}

void DFlash2::head_candidates(const Tensor& hidden, Tensor& ids, Tensor& scores) {
    const cudaStream_t s = device_.stream;
    const std::int32_t columns = hidden.ne[1];
    const auto& head           = parameters_.draft_head;
    if (config_.fused_head) {
        if (head_ == ProposalHead::Optimized) {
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
    const std::int32_t H = dim(text_.hidden_size), W = call.width, B = call.batch, K = W - 1;
    const std::int32_t D = dim(config_.attention.head_dim), Hq = dim(config_.attention.heads),
                       Hk = dim(config_.attention.kv_heads), I = dim(config_.intermediate);
    const std::int32_t G = H / dim(config_.conv_group), columns = W * B;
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
    const ops::SlidingWindowAttentionExecutionEnvelope envelope{0, max_context_};
    const float scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(D)));
    for (std::size_t l = 0; l < p_.layers.size(); ++l) {
        const auto& layer = p_.layers[l];
        const nvtx::ScopedRange layer_range(nvtx::Name::DFlashLayer, nvtx::Category::DFlash, l);
        {
            // Attention: prepare (norm, dynamic conv), Q/K/V, Q/K norm and RoPE, attention over the
            // ring and the block, then the output projection, conv finish and residual add.
            auto scope       = work_.scope();
            Tensor prepared  = work_.alloc(DType::BF16, {H, W, B});
            Tensor delta     = work_.alloc(DType::BF16, {G, 2, W, B});
            prepare(residual, layer.input_norm, config_.rms_norm_eps, layer.attention_base,
                    layer.attention_projection.weight, prepared, delta, work_, s);
            Tensor q = work_.alloc(DType::BF16, {D, Hq, W, B});
            Tensor k = work_.alloc(DType::BF16, {D, Hk, W, B});
            Tensor v = work_.alloc(DType::BF16, {D, Hk, W, B});
            {
                Tensor qf = q.view({D * Hq, columns}), kf = k.view({D * Hk, columns}), vf = v.view({D * Hk, columns});
                ops::attn_input_proj(prepared.view({H, columns}), layer.query_key_value, qf, kf, vf, s);
            }
            ops::rmsnorm_rope(positions, layer.query_norm, layer.key_norm, p_.rope, q, k, s);
            Tensor attention = work_.alloc(DType::BF16, {D, Hq, W, B});
            // The block's rows see one another (incoai's drafter) or, for a causal drafter (RadixArk's), row i sees
            // rows 0..i; the context is visible to every row either way.
            ops::sliding_window_attention(q, k, v, positions, call.valid_columns, call.slots, {D, Hq, Hk},
                                          config_.window,
                                          config_.causal ? ops::SlidingWindowMask::Causal : ops::SlidingWindowMask::Symmetric,
                                          scale, ring_[l], envelope, work_, attention, s);
            WorkspaceArena scratch(work_.alloc_bytes(
                ops::linear_dynamic_grouped_conv_add_workspace_capacity_bytes(H, D * Hq, W, W, B, B)));
            ops::linear_dynamic_grouped_conv_add(attention.view({D * Hq, W, B}), layer.output.weight,
                                                 layer.attention_base, delta, residual, scratch, s);
        }
        {
            // MLP: prepare, SwiGLU(gate, up), then down, conv finish and residual add.
            auto scope      = work_.scope();
            Tensor prepared = work_.alloc(DType::BF16, {H, W, B});
            Tensor delta    = work_.alloc(DType::BF16, {G, 2, W, B});
            prepare(residual, layer.post_attention_norm, config_.rms_norm_eps, layer.mlp_base,
                    layer.mlp_projection.weight, prepared, delta, work_, s);
            Tensor product = work_.alloc(DType::BF16, {I, W, B});
            {
                // The fused SwiGLU of the Q8 or NVFP4 parent (gate rows [0, I), up rows [I, 2I)).
                Tensor flat = product.view({I, columns});
                ops::linear_swiglu(prepared.view({H, columns}), layer.gate_up.weight, flat, layer.gate_up.policy, work_, s);
            }
            WorkspaceArena scratch(work_.alloc_bytes(
                ops::linear_dynamic_grouped_conv_add_workspace_capacity_bytes(H, I, W, W, B, B, layer.down.weight.qtype)));
            ops::linear_dynamic_grouped_conv_add(product, layer.down.weight, layer.mlp_base, delta, residual, scratch, s);
        }
    }
    // The mask columns' final hidden, their head candidates and the selector's conditional path.
    Tensor hidden = work_.alloc(DType::BF16, {H, K * B});
    ops::rmsnorm_pack_tail(residual, p_.final_norm, hidden, s);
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
    project(hidden, p_.selector_hidden, projected, work_, s);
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
    const std::size_t H = text.hidden_size, I = config.intermediate, D = config.attention.head_dim;
    const std::size_t q = config.attention.query_width(), kv = config.attention.key_width();
    const std::size_t G = H / config.conv_group, F = config.feature_width(text.hidden_size);
    // materialize: the projected and normalized context, the projection and the materializer, for
    // the batched profile (up to kBatchedContextColumns per row) and one row's widest call.
    std::size_t context = 0;
    for (const std::int32_t columns : {std::min(context_columns, kBatchedContextColumns), context_columns}) {
        const std::int32_t rows = columns <= kBatchedContextColumns ? max_batch : 1;
        const std::size_t cells = static_cast<std::size_t>(columns) * static_cast<std::size_t>(rows);
        context = std::max(context, 2 * (H * cells * 2 + kSlack) +
                                        ops::linear_workspace_capacity_bytes(kQ8, dim(H), dim(F), kA16, 1, dim(cells)) +
                                        ops::context_kv_materialize_workspace_capacity_bytes(
                                            static_cast<std::int32_t>(config.layers), dim(config.attention.kv_heads),
                                            rows, 1, columns));
    }
    // propose at the widest block (every buffer grows with W and B): the residual, one branch's
    // buffers and scratch, then the head's candidates and the selector.
    const std::size_t W = static_cast<std::size_t>(max_width), B = static_cast<std::size_t>(max_batch);
    const std::size_t cells = W * B, masks = (W - 1) * B;
    const std::size_t branch = (H * cells * 2 + kSlack) + (G * 2 * cells * 2 + kSlack);
    std::size_t prepare = 0, add_attention = 0, add_mlp = 0, window = 0;
    for (std::int32_t w = 2; w <= max_width; ++w) {
        for (std::int32_t b = 1; b <= max_batch; ++b) {
            prepare = std::max(prepare, ops::rmsnorm_dynamic_grouped_conv_prepare_workspace_capacity_bytes(dim(H), w, w, b, b));
            add_attention =
                std::max(add_attention, ops::linear_dynamic_grouped_conv_add_workspace_capacity_bytes(dim(H), dim(q), w, w, b, b));
            // The MLP down Q8 or NVFP4 (the plan sees only the configuration): the larger.
            add_mlp = std::max({add_mlp, ops::linear_dynamic_grouped_conv_add_workspace_capacity_bytes(dim(H), dim(I), w, w, b, b),
                                nvfp4_mlp_workspace(dim(H), dim(I), w, b, w * b).add});
            window  = std::max(window, ops::sliding_window_attention_workspace_capacity_bytes(
                                           {dim(D), dim(config.attention.heads), dim(config.attention.kv_heads)},
                                           config.window, {0, max_context}, w, w, b));
        }
    }
    // The gate/up: the Q8 or NVFP4 parent's fused SwiGLU (the plan sees only the configuration): the larger.
    const std::size_t swiglu =
        std::max(ops::linear_swiglu_workspace_capacity_bytes(kQ8, dim(2 * I), dim(H), kA16, 1, dim(cells)),
                 nvfp4_mlp_workspace(dim(H), dim(I), max_width, max_batch, dim(cells)).gate_up);
    const std::size_t attention = branch + (q + 2 * kv) * cells * 2 + 3 * kSlack + (q * cells * 2 + kSlack) +
                                  std::max(prepare, window) + add_attention + 2 * kSlack;
    const std::size_t mlp = branch + (I * cells * 2 + kSlack) + std::max(prepare, swiglu) + add_mlp + 2 * kSlack;
    // The head: linear_topk's scratch, or the FP32 logits of another head (and a GGUF head's
    // decode scratch). The selector's projection runs Q8 or BF16.
    std::size_t head = 0;
    if (config.fused_head) {
        head = ops::linear_topk_workspace_capacity_bytes(config.head_rows == 131072U ? QType::Q4_G64_FP16 : kQ8,
                                                         dim(config.head_rows), dim(H), 1, dim(masks));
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
    const std::size_t propose = (H * cells * 2 + kSlack) + std::max({attention, mlp, tail});
    // build_tree: one row's selector tree over the block's positions, the only allocation in its scope.
    const std::size_t tree =
        trees ? ops::candidate_selector_tree_workspace_capacity_bytes(max_width - 1, 1, 1) + kSlack : std::size_t{0};
    return std::max({context, propose, tree}) + (1ULL << 20); // alignment slack
}

} // namespace infernix::models::qwen4::execution
