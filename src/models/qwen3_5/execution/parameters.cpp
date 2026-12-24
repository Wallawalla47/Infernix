#include "models/qwen3_5/execution/parameters.h"
#include "models/qwen3_5/execution/lora_parameters.h"

#include "core/device.h"
#include "core/weight_view.h"
#include "infernix/ops/dspine.h"
#include "infernix/ops/gdn_input_proj.h"
#include "infernix/ops/screened_head.h"
#include "infernix/ops/linear.h"
#include "infernix/ops/linear_add.h"
#include "infernix/ops/linear_swiglu.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace infernix::models::qwen3_5::execution {
namespace {

template <class Function>
auto with_context(const std::string& context, Function&& function) {
    try {
        return function();
    } catch (const std::invalid_argument& error) {
        throw std::invalid_argument(context + ": " + error.what());
    }
}

class Prepare {
public:
    // `expert_scales`: the Parameters' device scales of the offloaded layers (null without them).
    explicit Prepare(const Model& model, const ops::offloaded_moe::ExpertScales* expert_scales = nullptr)
        : model_(model), expert_scales_(expert_scales) {}

    LinearParameters linear(WeightId id) const {
        return with_context(model_.weight(id).name,
                            [&] { return ops::prepare_linear_weight(model_.input(id)); });
    }

    LinearParameters linear(WeightUseId id) const {
        return with_context(model_.weight(id.parameter).name,
                            [&] { return ops::prepare_linear_weight(model_.input(id)); });
    }

    Tensor tensor(WeightId id) const {
        const auto& bound = model_.weight(id);
        return with_context(bound.name, [&] {
            const auto& view = bound.view;
            if (view.shape.size() > 4) {
                throw std::invalid_argument("direct parameter exceeds Tensor rank");
            }
            std::array<std::int32_t, 4> axes{1, 1, 1, 1};
            for (std::size_t i = 0; i < view.shape.size(); ++i) {
                const auto extent = view.shape[view.shape.size() - 1 - i];
                if (extent > std::uint64_t(std::numeric_limits<std::int32_t>::max())) {
                    throw std::invalid_argument("direct parameter exceeds Tensor extent");
                }
                axes[i] = static_cast<std::int32_t>(extent);
            }
            return weight_tensor(view, {axes[0], axes[1], axes[2], axes[3]});
        });
    }

    DenseParameters dense(const DenseWeights& w) const {
        return {with_context(model_.weight(w.gate).name,
                             [&] {
                                 return ops::prepare_linear_swiglu_weight(model_.input(w.gate),
                                                                          model_.input(w.up));
                             }),
                linear(w.down)};
    }

    // `layer` is the block's text layer (the expert cache's index of an offloaded layer).
    FfnParameters ffn(const BlockWeights& w, std::size_t layer = 0) const {
        if (const auto* d = std::get_if<DenseWeights>(&w.ffn)) { return dense(*d); }
        if (const auto* offloaded = std::get_if<OffloadedMoeWeights>(&w.ffn)) {
            const auto& config = std::get<MoeConfig>(model_.config().text.ffn);
            OffloadedMoeParameters out;
            out.router       = tensor(offloaded->router);
            out.shared_score = tensor(offloaded->shared_score);
            out.bank         = &model_.expert_banks()[layer];
            if (offloaded->shared) {
                out.shared = dense(*offloaded->shared);
            } else {
                out.shared_bank = &model_.shared_expert_banks()[layer];
            }
            out.layer        = static_cast<std::uint32_t>(layer);
            out.experts      = config.num_experts;
            out.top_k        = config.num_experts_per_tok;
            if (expert_scales_ == nullptr) { throw std::logic_error("offloaded MoE: the device scales are missing"); }
            out.device_scales = expert_scales_ + layer * (static_cast<std::size_t>(config.num_experts) + 1);
            const auto h     = static_cast<std::int32_t>(model_.config().text.hidden_size);
            if (out.router.dtype != DType::BF16 || out.router.ne[0] != h ||
                out.router.ne[1] != static_cast<std::int32_t>(config.num_experts) ||
                out.shared_score.dtype != DType::BF16 || out.shared_score.ne[0] != h || out.shared_score.ne[1] != 1) {
                throw std::invalid_argument("offloaded MoE: the router and shared gate must be BF16 rows of H");
            }
            if (config.num_experts > 512 || config.num_experts_per_tok > 16) {
                throw std::invalid_argument("offloaded MoE routes up to 512 experts and top-16");
            }
            return out;
        }
        const auto& moe = std::get<MoeWeights>(w.ffn);
        if (std::get<MoeConfig>(model_.config().text.ffn).num_experts_per_tok != 8) {
            throw std::invalid_argument("SparseMoe implements top-8 routing");
        }
        std::vector<ops::WeightInput> gate_up, down;
        gate_up.reserve(2 * moe.experts.size());
        down.reserve(moe.experts.size());
        for (const auto& expert : moe.experts) {
            gate_up.push_back(model_.input(expert.gate));
            gate_up.push_back(model_.input(expert.up));
            down.push_back(model_.input(expert.down));
        }
        // The closed SparseMoe Op takes the 35B-A3B geometry; another (the 122B-A10B's drafter) runs
        // its routed banks through resident_moe_experts (ffn.cpp).
        const auto& text   = model_.config().text;
        const auto& config = std::get<MoeConfig>(text.ffn);
        const bool closed  = text.hidden_size == 2048 && config.num_experts == 256 &&
                            config.moe_intermediate_size == 512 && config.shared_expert_intermediate_size == 512;
        return with_context(model_.weight(moe.router).name, [&] {
            const auto prepare = closed ? &ops::prepare_sparse_moe_weights : &ops::prepare_resident_moe_weights;
            return prepare(model_.input(moe.router), model_.input(moe.shared_score), gate_up, down,
                           model_.input(moe.shared.gate), model_.input(moe.shared.up),
                           model_.input(moe.shared.down));
        });
    }

    BlockParameters block(const BlockWeights& w, std::size_t layer = 0) const {
        BlockParameters out;
        out.input_norm          = tensor(w.input_norm);
        out.post_attention_norm = tensor(w.post_attention_norm);
        out.ffn                 = ffn(w, layer);
        if (const auto* a = std::get_if<AttentionWeights>(&w.mixer)) {
            out.mixer = AttentionParameters{
                ops::prepare_attn_input_proj_weights(model_.input(a->query), model_.input(a->key),
                                                     model_.input(a->gate), model_.input(a->value)),
                tensor(a->query_norm), tensor(a->key_norm), linear(a->output)};
            out.projection_prefetch =
                prefetch(std::get<AttentionParameters>(out.mixer).projection, a->query);
        } else {
            const auto& g = std::get<GdnWeights>(w.mixer);
            out.mixer     = GdnParameters{
                ops::prepare_gdn_input_proj_weights(model_.input(g.query), model_.input(g.key),
                                                        model_.input(g.value), model_.input(g.z)),
                ops::prepare_gdn_gating_proj_weights(model_.input(g.a_projection),
                                                         model_.input(g.b_projection)),
                tensor(g.a_log),
                tensor(g.dt_bias),
                tensor(g.convolution),
                tensor(g.norm),
                linear(g.output)};
            out.projection_prefetch =
                prefetch(std::get<GdnParameters>(out.mixer).projection, g.query);
        }
        return out;
    }

    ops::SparseMoeHints prefetch(const ops::ProjectionWeights& projection, WeightId query) const {
        const auto* single = std::get_if<LinearParameters>(&projection);
        const auto& weight =
            single ? single->weight : std::get<ops::PairedProjectionWeights>(projection).first;
        const auto& geometry = model_.weight(query).view.parts.front().parent->geometry;
        const auto row_bytes = geometry.layout == QuantLayout::Contiguous
                                   ? std::uint64_t(weight.k) * dtype_size(DType::BF16)
                                   : geometry.code_bytes_per_row;
        return {weight.qdata, static_cast<std::size_t>(row_bytes * weight.n)};
    }

    // True when the four attention projections address one contiguous parent region, which
    // the fused packed / attn_input_proj path requires. Mixed-format banks (e.g. Q8 K/V with
    // bf16 Q/gate) are separate parents and must use the per-projection row path.
    static bool contiguous_bank(const std::array<ops::WeightInput, 4>& inputs) {
        const auto& first = inputs.front().weight;
        if (first.parts.empty()) { return false; }
        const auto* parent = first.parts.front().parent;
        std::uint64_t end  = first.parts.front().begin;
        for (const auto& input : inputs) {
            for (const auto& part : input.weight.parts) {
                if (!parent || part.parent != parent || part.begin != end ||
                    part.end <= part.begin) {
                    return false;
                }
                end = part.end;
            }
        }
        return true;
    }

    MtpParameters mtp(const MtpWeights& w) const {
        const auto& a = std::get<AttentionWeights>(w.layer.mixer);
        const std::array inputs{model_.input(a.query), model_.input(a.key), model_.input(a.gate),
                                model_.input(a.value)};
        MtpParameters out;
        out.input_projection    = linear(w.input_projection);
        out.embedding_norm      = tensor(w.embedding_norm);
        out.hidden_norm         = tensor(w.hidden_norm);
        out.input_norm          = tensor(w.layer.input_norm);
        out.post_attention_norm = tensor(w.layer.post_attention_norm);
        out.final_norm          = tensor(w.final_norm);
        if (contiguous_bank(inputs)) {
            out.projection.packed = ops::prepare_linear_weight(inputs);
        }
        if (model_.config().text.architecture == Architecture::Qwen3_5) {
            out.projection.rows = {linear(a.query), linear(a.key), linear(a.gate), linear(a.value)};
        }
        out.query_norm  = tensor(a.query_norm);
        out.key_norm    = tensor(a.key_norm);
        out.output      = linear(a.output);
        out.ffn         = ffn(w.layer);
        out.output_head = linear(w.output_head_use);
        return out;
    }

    NormParameters norm(const NormWeights& w) const { return {tensor(w.weight), tensor(w.bias)}; }

    std::optional<Tensor> joined_bias(const std::array<WeightId, 3>& ids) const {
        WeightView view;
        std::uint64_t count = 0;
        for (const auto id : ids) {
            const auto& input = model_.weight(id).view;
            count += weight_element_count(input.shape);
            for (const auto& part : input.parts) {
                if (!view.parts.empty() && (view.parts.back().parent != part.parent ||
                                            view.parts.back().end != part.begin)) {
                    return std::nullopt;
                }
                view.parts.push_back(part);
            }
        }
        if (count > std::uint64_t(std::numeric_limits<std::int32_t>::max())) {
            throw std::invalid_argument("Vision bias exceeds Tensor extent");
        }
        view.shape = {count};
        return weight_tensor(view, {static_cast<std::int32_t>(count)});
    }

    VisionParameters vision(const VisionWeights& w) const {
        VisionParameters out;
        out.patch_embedding      = linear(w.patch_embedding);
        out.patch_embedding_bias = tensor(w.patch_embedding_bias);
        out.position_embedding   = tensor(w.position_embedding);
        out.layers.reserve(w.layers.size());
        for (std::size_t i = 0; i < w.layers.size(); ++i) {
            out.layers.push_back(with_context("vision/layers/" + std::to_string(i), [&] {
                const auto& layer = w.layers[i];
                const std::array qkv{model_.input(layer.query), model_.input(layer.key),
                                     model_.input(layer.value)};
                const std::array ids{layer.query_bias, layer.key_bias, layer.value_bias};
                const auto bias = joined_bias(ids);
                if (!bias) {
                    throw std::invalid_argument(
                        "Vision QKV bias: this fixed call requires a contiguous bias bank");
                }
                return VisionBlockParameters{norm(layer.norm1),
                                             norm(layer.norm2),
                                             ops::prepare_linear_weight(qkv),
                                             *bias,
                                             linear(layer.output),
                                             linear(layer.fc1),
                                             linear(layer.fc2),
                                             tensor(layer.output_bias),
                                             tensor(layer.fc1_bias),
                                             tensor(layer.fc2_bias)};
            }));
        }
        out.merger_norm     = norm(w.merger_norm);
        out.merger_fc1      = linear(w.merger_fc1);
        out.merger_fc2      = linear(w.merger_fc2);
        out.merger_fc1_bias = tensor(w.merger_fc1_bias);
        out.merger_fc2_bias = tensor(w.merger_fc2_bias);
        return out;
    }

    DynamicConvParameters convolution(const DynamicConvWeights& w) const {
        return {tensor(w.base_kernel), linear(w.kernel_projection)};
    }

    DraftParameters draft(const DraftWeights& w) const {
        DraftParameters out;
        const auto& config = *model_.config().draft;
        out.rope = ops::prepare_rope(dimension(config.attention.head_dim), config.rope_theta,
                                    {config.yarn_factor, config.max_position_embeddings});
        out.feature_projection = linear(w.feature_projection);
        out.context_norm       = tensor(w.context_norm);
        out.final_norm         = tensor(w.final_norm);
        out.output_head        = linear(w.output_head_use);
        out.layers.reserve(w.layers.size());
        for (std::size_t i = 0; i < w.layers.size(); ++i) {
            out.layers.push_back(with_context(
                std::string(model_.options().speculative_component()) + "/layers/" +
                    std::to_string(i),
                [&] {
                    const auto& layer = w.layers[i];
                    const auto& a     = layer.attention;
                    DraftBlockParameters result;
                    result.input_norm          = tensor(layer.input_norm);
                    result.post_attention_norm = tensor(layer.post_attention_norm);
                    result.query_key_value     = ops::prepare_attn_input_proj_weights(
                        model_.input(a.query), model_.input(a.key), model_.input(a.value));
                    result.context_key   = linear(a.context_key);
                    result.context_value = linear(a.context_value);
                    result.query_norm    = tensor(a.query_norm);
                    result.key_norm      = tensor(a.key_norm);
                    result.output        = linear(a.output);
                    result.mlp           = dense(layer.mlp);
                    if (layer.attention_conv) {
                        result.attention_conv = convolution(*layer.attention_conv);
                    }
                    if (layer.mlp_conv) { result.mlp_conv = convolution(*layer.mlp_conv); }
                    return result;
                }));
        }
        if (w.selector) {
            out.selector = SelectorParameters{linear(w.selector->hidden_projection),
                                              tensor(w.selector->predecessor_codebook),
                                              tensor(w.selector->successor_codebook)};
        }
        if (w.dspine) {
            DSpineBridgeParameters bridge;
            bridge.projection         = linear(w.dspine->projection);
            bridge.gate_bias          = tensor(w.dspine->gate_bias);
            bridge.head_write_columns = tensor(w.dspine->head_write);
            bridge.sender_table       = tensor(w.dspine->sender_table);
            for (const auto& layer : w.dspine->layers) {
                bridge.layers.push_back({linear(layer.read), linear(layer.write)});
            }
            for (const Tensor* t : {&bridge.gate_bias, &bridge.head_write_columns, &bridge.sender_table}) {
                if (t->dtype != DType::BF16) {
                    throw std::invalid_argument("the DSpine bridge's bias and tables must be BF16");
                }
            }
            out.dspine = std::move(bridge);
        }
        return out;
    }

private:
    const Model& model_;
    const ops::offloaded_moe::ExpertScales* expert_scales_;
};

// Every offloaded layer's scales on the device, [layers][experts + 1]: the routed bank's, then the
// shared expert's (its bank holds one expert; a dense shared expert's entry is unused, zero).
// The DSpine head-write table (docs/maintainer/dspine.md, "Candidates and the refinement"):
// TG[v, r] = BF16(Head(w_final * W_write^last[:, r])[v]), the target's head run once over the R columns
// of the drafter's last write, each scaled by its final norm's weight, in calls of 64 columns.
void derive_dspine_head_write(const DraftParameters& draft, const TextConfig& text, Tensor& table) {
    const auto& bridge     = *draft.dspine;
    const std::int32_t h   = dimension(text.hidden_size);
    const std::int32_t v   = dimension(text.vocab_size);
    const std::int32_t r   = bridge.head_write_columns.ne[1];
    constexpr std::int32_t kChunk = 64;
    const Weight& head     = draft.output_head.weight;
    const std::size_t linear_bytes =
        ops::linear_workspace_capacity_bytes(head.qtype, head.n, head.k, draft.output_head.policy, 1, kChunk);
    DeviceArena scratch(std::size_t(h) * kChunk * 2 + std::size_t(v) * kChunk * 2 + linear_bytes + 4096);
    for (std::int32_t first = 0; first < r; first += kChunk) {
        auto scope            = scratch.scope();
        const std::int32_t n  = std::min(kChunk, r - first);
        const Tensor columns  = bridge.head_write_columns.slice(1, first, n);
        Tensor scaled         = scratch.alloc(DType::BF16, {h, n});
        ops::dspine_scale_rows(columns, draft.final_norm, scaled, nullptr);
        Tensor logits = scratch.alloc(DType::BF16, {v, n});
        ops::linear(scaled, head, logits, draft.output_head.policy, scratch, nullptr);
        ops::dspine_store_head_write(logits, first, table, nullptr);
    }
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
}

DeviceBuffer offloaded_expert_scales(const Model& model) {
    if (!model.offloaded_experts()) { return {}; }
    const auto banks  = model.expert_banks();
    const auto shared = model.shared_expert_banks();
    const auto& moe   = std::get<MoeConfig>(model.config().text.ffn);
    const std::size_t entries = static_cast<std::size_t>(moe.num_experts) + 1;
    if (!shared.empty() && shared.size() != banks.size()) {
        throw std::logic_error("offloaded MoE: the shared expert banks do not cover every layer");
    }
    std::vector<ops::offloaded_moe::ExpertScales> host(banks.size() * entries);
    for (std::size_t layer = 0; layer < banks.size(); ++layer) {
        if (banks[layer].scales.size() != moe.num_experts || (!shared.empty() && shared[layer].scales.size() != 1)) {
            throw std::logic_error("offloaded MoE: a bank's scales differ from its experts");
        }
        std::copy(banks[layer].scales.begin(), banks[layer].scales.end(), host.begin() + layer * entries);
        if (!shared.empty()) { host[layer * entries + moe.num_experts] = shared[layer].scales.front(); }
    }
    DeviceBuffer out(host.size() * sizeof(ops::offloaded_moe::ExpertScales));
    out.copy_from_host(host.data(), host.size() * sizeof(ops::offloaded_moe::ExpertScales));
    return out;
}

// A DFlash2 drafter's parameters as the shared backbone's operands: the same weights and policies.
models::dflash2::Operands dflash2_operands(const DraftParameters& draft) {
    if (!draft.selector) { throw std::invalid_argument("DFlash2: the drafter has no selector"); }
    models::dflash2::Operands out;
    out.rope               = draft.rope;
    out.feature_projection = draft.feature_projection.weight;
    out.feature_policy     = draft.feature_projection.policy;
    out.context_norm       = draft.context_norm;
    out.final_norm         = draft.final_norm;
    out.layers.reserve(draft.layers.size());
    for (const DraftBlockParameters& layer : draft.layers) {
        if (!layer.attention_conv || !layer.mlp_conv) {
            throw std::invalid_argument("DFlash2: a drafter layer lacks its dynamic convolutions");
        }
        out.layers.push_back({layer.input_norm, layer.post_attention_norm, layer.query_key_value.weight,
                              layer.context_key.weight, layer.context_value.weight, layer.query_norm, layer.key_norm,
                              layer.output.weight, layer.mlp.gate_up.weight, layer.mlp.gate_up.policy,
                              layer.mlp.down.weight, layer.attention_conv->base_kernel, layer.mlp_conv->base_kernel,
                              layer.attention_conv->kernel_projection.weight, layer.mlp_conv->kernel_projection.weight});
    }
    out.selector_hidden      = draft.selector->hidden_projection.weight;
    out.selector_policy      = draft.selector->hidden_projection.policy;
    out.predecessor_codebook = draft.selector->predecessor_codebook;
    out.successor_codebook   = draft.selector->successor_codebook;
    return out;
}

// A dense target's layers: a call reads their gigabytes once (Weight::streamed).
void mark_streamed(BlockParameters& block) {
    auto* const dense = std::get_if<DenseParameters>(&block.ffn);
    if (dense == nullptr) { return; }
    const auto mark = [](ops::ProjectionWeights& projection) {
        if (auto* single = std::get_if<ops::SingleProjectionWeight>(&projection)) {
            single->weight.streamed = true;
        } else {
            auto& pair           = std::get<ops::PairedProjectionWeights>(projection);
            pair.first.streamed  = true;
            pair.second.streamed = true;
        }
    };
    dense->gate_up.weight.streamed = true;
    dense->down.weight.streamed    = true;
    if (auto* attention = std::get_if<AttentionParameters>(&block.mixer)) {
        mark(attention->projection);
        attention->output.weight.streamed = true;
    } else {
        auto& gdn = std::get<GdnParameters>(block.mixer);
        mark(gdn.projection);
        gdn.output.weight.streamed = true;
    }
}

} // namespace

Parameters::Parameters(const Model& source) : model(source), expert_scales(offloaded_expert_scales(source)) {
    const Prepare prepare(model, static_cast<const ops::offloaded_moe::ExpertScales*>(expert_scales.p));
    const auto& w        = model.weights();
    const auto& config   = model.config().text;
    if (config.rope_parameters) {
        const auto& rope = *config.rope_parameters;
        text.rope = ops::prepare_rope(dimension(rope.rotary_dim), rope.rope_theta,
                                     {rope.yarn_factor, config.max_position_embeddings});
    }
    // Device memory, or (an artifact with offloaded experts) pinned host memory gathered zero-copy:
    // the rows at the parent's device address either way.
    text.token_embedding = device_native_weight(model.weight(w.text.token_embedding).view);
    text.output_head     = prepare.linear(w.text.output_head_use);
    text.output_head.weight.streamed = true; // read once a call, 0.7 GB on the NVFP4 27B
    text.final_norm      = prepare.tensor(w.text.final_norm);
    text.layers.reserve(w.text.layers.size());
    for (std::size_t i = 0; i < w.text.layers.size(); ++i) {
        text.layers.push_back(with_context("text/layers/" + std::to_string(i),
                                           [&] { return prepare.block(w.text.layers[i], i); }));
        mark_streamed(text.layers.back());
    }
    if (w.mtp) {
        mtp = with_context("mtp", [&] { return prepare.mtp(*w.mtp); });
    }
    if (w.vision) {
        vision = with_context("vision", [&] { return prepare.vision(*w.vision); });
    }
    if (w.draft) {
        draft = with_context(std::string(model.options().speculative_component()),
                             [&] { return prepare.draft(*w.draft); });
        if (model.config().draft && model.config().draft->dflash2) {
            dflash2 = with_context(std::string(model.options().speculative_component()),
                                   [&] { return dflash2_operands(*draft); });
        }
        // RV-41: the full proposal head's screen, fitted once here (357.6 MB for 248,320 rows, ~11 ms). Qwen3.8-27B
        // DFlash2 decode at one request with it, against linear_topk over the full head (same text, the reproducible
        // route, 2026-11-09): official NVFP4 +2.9 %, NVIDIA NVFP4 +2.8 %, groupwise +3.7 % (docs/maintainer/dflash.md).
        const Weight& head = draft->output_head.weight;
        const auto& options = model.options();
        const bool screened_head =
            (head.qtype == QType::FP8_E4M3FN_ROW_BF16 || head.qtype == QType::FP8_E4M3FN_ROW_F32 ||
             (head.qtype == QType::Q8_G32_FP16 && head.layout == QuantLayout::RowSplit) ||
             (head.qtype == QType::NVFP4 && head.layout == QuantLayout::BlockScaleK16M128x4)) &&
            head.k == ops::kScreenedTopkHidden && head.n % 16 == 0;
        // A DSpine drafter ranks the same full head's top sixteen.
        if (model.config().draft && (model.config().draft->dflash2 || model.config().draft->dspine) &&
            options.proposal_head == ProposalHead::Full && !options.lossless && options.head_screens && screened_head) {
            if (model.weights_resident()) {
                draft_screen      = DeviceBuffer(ops::screened_head_screen_bytes(head.n, head.k));
                draft_head_screen = ops::screened_head_screen(draft_screen.p, head.n, head.k);
                ops::screened_head_fit(head, *draft_head_screen, nullptr);
                CUDA_CHECK(cudaStreamSynchronize(nullptr));
            } else {
                // A plan-only model (Engine::plan) fits nothing; its plan counts the screen's bytes.
                planned_draft_screen_bytes = ops::screened_head_screen_bytes(head.n, head.k);
            }
        }
    }
    if (draft && draft->dspine) {
        const auto& extra = *model.config().draft->dspine;
        const std::uint64_t bytes = std::uint64_t(extra.rank) * config.vocab_size * 2;
        if (model.weights_resident()) {
            dspine_head_write_storage = DeviceBuffer(bytes);
            dspine_head_write         = Tensor(dspine_head_write_storage.p, DType::BF16,
                                               {dimension(extra.rank), dimension(config.vocab_size)});
            derive_dspine_head_write(*draft, config, dspine_head_write);
        } else {
            planned_dspine_head_write_bytes = bytes;
        }
    }
    if (w.proposal) {
        proposal =
            ProposalParameters{prepare.linear(w.proposal->head), std::nullopt, w.proposal->rows};
        if (w.proposal->token_ids) { proposal->token_ids = prepare.tensor(*w.proposal->token_ids); }
    }
    // --loop-adapter: the layers become the visits, before the LoRA sites (the adapter's updates, per visit) are set.
    planned_loop_bytes = prepare_loop(model, text, loop_storage);
    // --lora: the adapter's factors beside the text layers' projections (and the loop's depth variants', requests
    // shallower than the visits), before the copies below take them.
    const auto prepare_adapter = [&](const LoraBinding* binding, TextParameters& blocks, DeviceBuffer& moe, DeviceBuffer& tokens, HeadLora& head, EmbeddingLora& embedding) {
        planned_lora_bytes += prepare_moe_lora(model, binding, blocks, moe);
        if (binding == nullptr || !binding->tokens) { return; }
        const std::byte* base = reinterpret_cast<const std::byte*>(std::uintptr_t{256}); // a plan-only model's: the workspace's plan reads the ranks, no call the address
        if (model.weights_resident()) {
            tokens = DeviceBuffer(binding->tokens->bytes());
            binding->tokens->upload([&](std::uint64_t at, const void* data, std::size_t n) { tokens.copy_from_host(data, n, at); });
            base = static_cast<const std::byte*>(tokens.p);
        } else {
            planned_lora_bytes += binding->tokens->bytes();
        }
        head      = binding->tokens->head(base);
        embedding = binding->tokens->embedding(base);
    };
    std::optional<TextParameters> alone; // the blocks with a --lora adapter's or a loop's sites and no gated adapter's
    if (model.always_lora() != nullptr) {
        alone.emplace();
        alone->layers = text.layers, alone->loop_blocks = text.loop_blocks;
    }
    planned_lora_bytes = prepare_lora(model, text, alone ? &*alone : nullptr, lora_factors);
    prepare_adapter(model.lora(), text, moe_lora_factors, token_lora_factors, head_lora, embedding_lora);
    if (alone) {
        prepare_adapter(model.always_lora(), *alone, always_moe_lora_factors, always_token_lora_factors, always_head_lora, always_embedding_lora);
        for (auto [to, from] : {std::pair{&text.layers, &alone->layers}, std::pair{&text.loop_blocks, &alone->loop_blocks}}) {
            for (std::size_t i = 0; i < to->size(); ++i) { (*to)[i].always_lora = std::make_shared<const AlwaysLora>(always_lora_of((*from)[i])); }
        }
    }
    // --ablate: the sidecar's direction and each layer's cuts (a plan-only model allocates nothing and counts them).
    if (const auto* binding = model.ablate(); binding && !model.options().dynamic_lora) {
        const auto& config = model.config().text;
        if (model.weights_resident() && config.loop && config.loop->looping()) {
            // A loop's visits: the sidecar names the stored layers, each visit takes its layer's alpha for its pass.
            std::vector<models::AblateVisit> visits;
            visits.reserve(config.loop->visits.size());
            for (const LoopVisit& visit : config.loop->visits) {
                visits.push_back({.layer = visit.layer, .pass = visit.pass});
            }
            ablate = models::prepare_ablate(binding, config.loop->stored_layers, config.hidden_size, visits);
        } else if (model.weights_resident()) {
            ablate = models::prepare_ablate(binding, config.num_hidden_layers, config.hidden_size);
        } else {
            planned_ablate_bytes = binding->device_bytes();
        }
    }
    // The exact route decodes and verifies request-invariant on every artifact; a projection with
    // no dedicated column-invariant route runs its exact route once per column.
    invariant_text = column_invariant_text(text);
    if (mtp) { invariant_mtp = column_invariant_mtp(*mtp); }
    if (proposal) {
        invariant_proposal_head         = proposal->head;
        invariant_proposal_head->policy = ops::LinearPolicy::A16ColumnInvariant;
    }
    column_by_column =
        column_by_column_projections(invariant_text, invariant_mtp ? &*invariant_mtp : nullptr,
                                     invariant_proposal_head ? &*invariant_proposal_head : nullptr);
    constexpr std::pair<bool, bool> kModes[] = {{false, false}, {true, false}, {false, true}};
    for (const auto [a8, a8_residual] : kModes) {
        for (const auto [a4, a4_residual] : kModes) {
            for (const bool a8_subset : {false, true}) {
                if (a8 && a8_subset) { continue; } // one term everywhere takes precedence
                const DecodePrecision precision{a8, a4, a8_residual, a4_residual, a8_subset};
                precision_text[precision_index(precision)] = precision_decode_text(text, precision);
            }
        }
    }
}

namespace {

// `--a8-activations` keeps its 8-bit route in decode and verification too (the flag withdraws request invariance:
// EngineSummary::request_invariant).
void make_invariant(LinearParameters& p) {
    if (!ops::a8_only(p.policy)) { p.policy = ops::LinearPolicy::A16ColumnInvariant; }
}

// Keeps the projection's low-precision permission only where its format's class is permitted; a
// projection permitted its class's one-term activations may take its residual profile instead
// (the NVFP4 one is registered for the MLP, the GDN input and the mixers' output projections; an NVFP4
// attention input projection has none and runs 16 bits).
void limit_precision(LinearParameters& p, DecodePrecision precision) {
    // `--a8-activations`: the projection's 8-bit route at every width, decode and verification included.
    if (ops::a8_only(p.policy)) { return; }
    const bool fp8   = is_fp8_row(p.weight.qtype);
    const bool nvfp4 = p.weight.qtype == QType::NVFP4;
    if ((fp8 && precision.a8) || (nvfp4 && precision.a4)) { return; }
    // A static-scale parent (fp8_e4m3fn_row_f32) encodes with its calibrated scale and has no
    // residual profile.
    if (fp8 && p.weight.qtype == QType::FP8_E4M3FN_ROW_BF16 && precision.a8_residual &&
        ops::allows_a8(p.policy)) {
        p.policy = ops::LinearPolicy::AllowA8Residual;
    } else if (nvfp4 && precision.a4_residual && ops::allows_a4(p.policy)) {
        p.policy = ops::LinearPolicy::AllowA4Residual;
    } else {
        p.policy = ops::LinearPolicy::A16Only;
    }
}

void limit_precision(ops::ProjectionWeights& projection, DecodePrecision precision) {
    if (auto* single = std::get_if<ops::SingleProjectionWeight>(&projection)) {
        limit_precision(*single, precision);
    }
}

// `precision` for an attention or GDN input projection or a dense MLP gate/up, where one 8-bit term
// beats 16 bits by the most per op: under `a8_subset` they take one term, in every text layer (the
// output and down projections and the head keep `precision`).
DecodePrecision a8_subset_projection(DecodePrecision precision) {
    precision.a8 = precision.a8 || precision.a8_subset;
    return precision;
}

void make_invariant(ops::ProjectionWeights& projection) {
    if (auto* single = std::get_if<ops::SingleProjectionWeight>(&projection)) {
        make_invariant(*single);
    } else {
        std::get<ops::PairedProjectionWeights>(projection).policy =
            ops::LinearPolicy::A16ColumnInvariant;
    }
}

void make_invariant(FfnParameters& ffn) {
    if (auto* dense = std::get_if<DenseParameters>(&ffn)) {
        make_invariant(dense->gate_up);
        make_invariant(dense->down);
    } else if (auto* moe = std::get_if<ops::SparseMoeWeights>(&ffn)) {
        moe->policy = ops::LinearPolicy::A16ColumnInvariant;
    } else if (auto* offloaded = std::get_if<OffloadedMoeParameters>(&ffn); offloaded && offloaded->shared) {
        // An offloaded MoE's expert routes are exact at every width; its dense shared expert is not.
        make_invariant(offloaded->shared->gate_up);
        make_invariant(offloaded->shared->down);
    }
}

} // namespace

std::vector<ColumnByColumnProjection>
column_by_column_projections(const TextParameters& text, const MtpParameters* mtp,
                             const LinearParameters* proposal_head) {
    std::vector<ColumnByColumnProjection> out;
    const auto note = [&](const char* role, const Weight& weight) {
        for (ColumnByColumnProjection& entry : out) {
            if (entry.role == role && entry.qtype == weight.qtype && entry.rows == weight.n &&
                entry.cols == weight.k) {
                ++entry.count;
                return;
            }
        }
        out.push_back({role, weight.qtype, weight.n, weight.k, 1});
    };
    const Weight& head = text.output_head.weight;
    if (!ops::linear_column_invariant_route(head.qtype, head.n, head.k)) {
        note("output head", head);
    }
    for (const BlockParameters& block : text.layers) {
        // A sparse MoE, every attention input parent, the Q4/Q5 pairs and the GDN control have
        // dedicated routes.
        if (const auto* dense = std::get_if<DenseParameters>(&block.ffn)) {
            const Weight& gate_up = dense->gate_up.weight;
            // Q6 gate/up runs as linear (execution::ffn).
            const bool gate_up_route =
                gate_up.qtype == QType::Q6_G64_FP16
                    ? ops::linear_column_invariant_route(gate_up.qtype, gate_up.n, gate_up.k)
                    : ops::linear_swiglu_column_invariant_route(gate_up.qtype, gate_up.n, gate_up.k);
            if (!gate_up_route) { note("MLP gate/up", gate_up); }
            const Weight& down = dense->down.weight;
            if (!ops::linear_add_column_invariant_route(down.qtype, down.n, down.k)) {
                note("MLP down", down);
            }
        }
        // A dense shared expert beside offloaded experts runs linear_swiglu and linear (offloaded_moe).
        if (const auto* offloaded = std::get_if<OffloadedMoeParameters>(&block.ffn); offloaded && offloaded->shared) {
            const Weight& gate_up = offloaded->shared->gate_up.weight;
            if (!ops::linear_swiglu_column_invariant_route(gate_up.qtype, gate_up.n, gate_up.k)) {
                note("shared expert gate/up", gate_up);
            }
            const Weight& down = offloaded->shared->down.weight;
            if (!ops::linear_column_invariant_route(down.qtype, down.n, down.k)) { note("shared expert down", down); }
        }
        const auto output = [&](const char* role, const LinearParameters& p) {
            if (!ops::linear_add_column_invariant_route(p.weight.qtype, p.weight.n, p.weight.k)) {
                note(role, p.weight);
            }
        };
        if (const auto* attention = std::get_if<AttentionParameters>(&block.mixer)) {
            output("attention output", attention->output);
        } else {
            const auto& gdn = std::get<GdnParameters>(block.mixer);
            if (const auto* single = std::get_if<LinearParameters>(&gdn.projection);
                single != nullptr && !ops::gdn_input_proj_column_invariant_route(
                                         single->weight.qtype, single->weight.n, single->weight.k)) {
                note("GDN input", single->weight);
            }
            output("GDN output", gdn.output);
        }
    }
    // The drafter's projections run as linear, its K/V row pair as two linear calls; the packed
    // attention input of a MoE drafter (no row views) and its sparse MoE have dedicated routes.
    const auto linear = [&](const char* role, const LinearParameters& p) {
        if (!ops::linear_column_invariant_route(p.weight.qtype, p.weight.n, p.weight.k)) {
            note(role, p.weight);
        }
    };
    if (mtp != nullptr) {
        linear("MTP input", mtp->input_projection);
        if (mtp->projection.packed && mtp->projection.rows) {
            linear("MTP attention input", *mtp->projection.packed);
        } else if (!mtp->projection.packed && mtp->projection.rows) {
            for (const LinearParameters& row : *mtp->projection.rows) { linear("MTP attention input", row); }
        }
        linear("MTP attention output", mtp->output);
        if (const auto* dense = std::get_if<DenseParameters>(&mtp->ffn)) {
            linear("MTP gate/up", dense->gate_up);
            linear("MTP down", dense->down);
        }
        if (proposal_head == nullptr) { linear("MTP head", mtp->output_head); }
    }
    if (proposal_head != nullptr) { linear("MTP proposal head", *proposal_head); }
    return out;
}

TextParameters column_invariant_text(const TextParameters& text) {
    TextParameters out = text;
    make_invariant(out.output_head);
    for (std::vector<BlockParameters>* blocks : {&out.layers, &out.loop_blocks}) {
    for (BlockParameters& block : *blocks) {
        make_invariant(block.ffn);
        if (auto* attention = std::get_if<AttentionParameters>(&block.mixer)) {
            make_invariant(attention->projection);
            make_invariant(attention->output);
        } else {
            auto& gdn = std::get<GdnParameters>(block.mixer);
            make_invariant(gdn.projection);
            make_invariant(gdn.output);
            make_invariant(gdn.control);
        }
    }
    }
    return out;
}

MtpParameters column_invariant_mtp(const MtpParameters& mtp) {
    MtpParameters out = mtp;
    make_invariant(out.input_projection);
    if (out.projection.packed) { make_invariant(*out.projection.packed); }
    if (out.projection.rows) {
        for (LinearParameters& row : *out.projection.rows) { make_invariant(row); }
    }
    make_invariant(out.output);
    make_invariant(out.ffn);
    make_invariant(out.output_head);
    return out;
}

models::dflash2::Geometry dflash2_geometry(const TextConfig& target, const DraftConfig& draft) {
    if (!draft.dflash2) { throw std::invalid_argument("DFlash2 geometry: the drafter is not a DFlash2 drafter"); }
    return {.hidden        = dimension(target.hidden_size),
            .heads         = dimension(draft.attention.num_attention_heads),
            .kv_heads      = dimension(draft.attention.num_key_value_heads),
            .head_dim      = dimension(draft.attention.head_dim),
            .intermediate  = dimension(draft.intermediate_size),
            .conv_group    = dimension(draft.dflash2->conv_group_size),
            .window        = draft.sliding_window.value_or(0),
            .rms_norm_eps  = draft.rms_norm_eps,
            .rope_theta    = draft.rope_theta,
            .mask_token_id = dimension(draft.mask_token_id),
            .mask          = ops::SlidingWindowMask::Symmetric,
            .nvfp4_gate_up = models::dflash2::Nvfp4GateUp::FusedSwiGlu,
            .terms_from    = {.gate_up = 8}}; // its down has no such route
}

TextParameters precision_decode_text(const TextParameters& text, DecodePrecision precision) {
    TextParameters out = text;
    // The vocabulary head keeps 16-bit activations unless its class's one-term profile is on.
    limit_precision(out.output_head, {precision.a8, precision.a4, false, false});
    // An NVFP4 head's residual profile has three terms, 16 bits' precision, so its 16-bit Use admits it; a head without one runs A16.
    if (precision.a4_residual && out.output_head.weight.qtype == QType::NVFP4 && out.output_head.policy == ops::LinearPolicy::A16Only) {
        out.output_head.policy = ops::LinearPolicy::AllowA4Residual;
    }
    const DecodePrecision input = a8_subset_projection(precision);
    for (std::vector<BlockParameters>* blocks : {&out.layers, &out.loop_blocks}) {
    for (BlockParameters& block : *blocks) {
        // A sparse MoE runs A16 at every policy.
        if (auto* dense = std::get_if<DenseParameters>(&block.ffn)) {
            limit_precision(dense->gate_up, input);
            limit_precision(dense->down, precision);
        }
        if (auto* attention = std::get_if<AttentionParameters>(&block.mixer)) {
            limit_precision(attention->projection, input);
            limit_precision(attention->output, precision);
        } else {
            auto& gdn = std::get<GdnParameters>(block.mixer);
            limit_precision(gdn.projection, input);
            limit_precision(gdn.output, precision);
        }
    }
    }
    return out;
}

} // namespace infernix::models::qwen3_5::execution
