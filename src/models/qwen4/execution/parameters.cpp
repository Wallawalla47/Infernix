#include "models/qwen4/execution/parameters.h"

#include "core/ggml_format.h"
#include "core/weight_view.h"
#include "infernix/ops/hyper_connection.h"
#include "artifact/peft_lora.h"
#include "infernix/ops/lossless_lora.h"
#include "models/qwen4/execution/merged_lora.h"
#include "infernix/ops/dspine2.h"
#include "infernix/ops/embedding.h"
#include "infernix/ops/ggml_rows.h"
#include "infernix/ops/q8_g32.h"
#include "infernix/ops/screened_head.h"
#include "models/qwen4/load.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <map>
#include <vector>

#include <array>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace infernix::models::qwen4::execution {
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
    explicit Prepare(const Model& model) : model_(model) {}

    ops::WeightInput input(WeightId id) const {
        const auto& bound = model_.weight(id);
        return {bound.view, bound.policy, std::nullopt};
    }

    // One projection over consecutive parameters that share an input; the converter packs each
    // such group into one parent, and the rows keep this order.
    LinearParameters linear(std::initializer_list<WeightId> ids) const {
        return linear(std::span<const WeightId>(ids.begin(), ids.size()));
    }

    LinearParameters linear(std::span<const WeightId> ids) const {
        if (ggml(ids)) {
            return with_context(model_.weight(ids.front()).name, [&] { return ggml_linear(ids); });
        }
        std::vector<ops::WeightInput> rows;
        for (const auto id : ids) { rows.push_back(input(id)); }
        return with_context(model_.weight(ids.front()).name, [&] {
            const auto single = ops::prepare_linear_weight(std::span<const ops::WeightInput>(rows));
            LinearParameters out;
            out.weight = single.weight;
            out.policy = single.policy;
            return out;
        });
    }

    // A native single-parent projection in the shared tower's type (the Vision tower).
    ops::SingleProjectionWeight native(std::initializer_list<WeightId> ids) const {
        std::vector<ops::WeightInput> rows;
        for (const auto id : ids) { rows.push_back(input(id)); }
        return with_context(model_.weight(*ids.begin()).name,
                            [&] { return ops::prepare_linear_weight(std::span<const ops::WeightInput>(rows)); });
    }

    // Whether the parameters are stored as GGUF blocks (ggml_rows_v1, ggml_tiles16_v1); a group
    // mixing them with native formats is refused.
    bool ggml(std::span<const WeightId> ids) const {
        bool any = false, all = true;
        for (const auto id : ids) {
            for (const auto& part : model_.weight(id).view.parts) {
                const bool g = is_ggml_matrix_layout(part.parent->geometry.layout);
                any = any || g;
                all = all && g;
            }
        }
        if (any && !all) {
            throw std::invalid_argument(model_.weight(ids.front()).name + ": a projection mixes GGUF blocks with native formats");
        }
        return any;
    }

    // The projection's rows in order: one segment per contiguous region of a GGUF parent.
    LinearParameters ggml_linear(std::span<const WeightId> ids) const {
        LinearParameters out;
        std::int32_t row = 0;
        std::uint64_t k  = 0;
        for (const auto id : ids) {
            const auto& view = model_.weight(id).view;
            if (view.shape.size() != 2) { throw std::invalid_argument("a GGUF projection parameter must be a matrix"); }
            if (k == 0) { k = view.shape[1]; }
            if (view.shape[1] != k) { throw std::invalid_argument("a GGUF projection's parameters must share K"); }
            for (const auto& part : view.parts) {
                const auto& parent = *part.parent;
                const auto& g      = parent.geometry;
                if (g.shape[1] != k || part.begin % k || part.end % k) {
                    throw std::invalid_argument("a GGUF projection region must be whole rows");
                }
                const std::byte* base = parent.device != nullptr ? parent.device : parent.data;
                if (base == nullptr) { throw std::invalid_argument("a GGUF projection needs device-visible weights"); }
                // A tiled parent's region starts on a tile (tile i at 16 i row bytes, as row 16 i of
                // ggml_rows_v1), and only the parent's last tile may be partial.
                const bool tiles = g.layout == QuantLayout::GgmlTiles16;
                if (tiles && (part.begin / k % 16 != 0 || (part.end != g.shape[0] * k && part.end / k % 16 != 0))) {
                    throw std::invalid_argument("a ggml_tiles16_v1 projection region must be whole tiles of 16 rows");
                }
                ops::GgmlSegment s;
                s.format     = g.format;
                s.data       = reinterpret_cast<const std::uint8_t*>(base + part.begin / k * g.code_bytes_per_row);
                s.rows       = static_cast<std::int32_t>((part.end - part.begin) / k);
                s.out_offset = row;
                s.layout     = tiles ? ops::GgmlLayout::Tiles16 : ops::GgmlLayout::Rows;
                row += s.rows;
                out.ggml.push_back(s);
            }
        }
        out.weight.qtype = out.ggml.front().format;
        out.weight.n     = row;
        out.weight.k     = static_cast<std::int32_t>(k);
        out.policy       = ops::LinearPolicy::A16Only;
        return out;
    }

    // The converter packs the six input projections into one parent, unless the index projections
    // are stored in another format (recipe C: FP8 query/gate/key/value, BF16 indexer); then they form
    // two parents and run as two projections.
    AttentionParameters attention(const AttentionWeights& a) const {
        const bool joined = one_parent({a.query, a.gate, a.key, a.value, a.index_query, a.index_key});
        AttentionParameters out{joined ? linear({a.query, a.gate, a.key, a.value, a.index_query, a.index_key})
                                       : linear({a.query, a.gate, a.key, a.value}),
                                std::nullopt,
                                std::nullopt,
                                tensor(a.query_norm),
                                tensor(a.key_norm),
                                tensor(a.index_query_norm),
                                tensor(a.index_key_norm),
                                linear({a.output})};
        if (!joined) { out.index_projection = linear({a.index_query, a.index_key}); }
        return out;
    }

    // Whether the parameters run as rows of one projection: GGUF blocks (of any parents and formats), or one native
    // parent.
    bool one_projection(std::initializer_list<WeightId> ids) const {
        bool any = false, all = true;
        for (const auto id : ids) {
            for (const auto& part : model_.weight(id).view.parts) {
                const bool g = is_ggml_matrix_layout(part.parent->geometry.layout);
                any = any || g;
                all = all && g;
            }
        }
        return any ? all : one_parent(ids);
    }

    bool one_parent(std::initializer_list<WeightId> ids) const {
        const void* parent = nullptr;
        for (const auto id : ids) {
            for (const auto& part : model_.weight(id).view.parts) {
                if (parent == nullptr) { parent = part.parent; }
                if (part.parent != parent) { return false; }
            }
        }
        return true;
    }

    Tensor tensor(WeightId id) const {
        const auto& bound = model_.weight(id);
        return with_context(bound.name, [&] {
            const auto& view = bound.view;
            if (view.shape.size() > 4) { throw std::invalid_argument("direct parameter exceeds Tensor rank"); }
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

    HyperConnectionParameters hc(const HyperConnectionWeights& w) const {
        HyperConnectionParameters out;
        out.norm    = tensor(w.norm);
        out.combine = w.inject.valid();
        if (out.combine && !one_projection({w.down, w.inject})) {
            out.down   = linear({w.down});
            out.inject = linear({w.inject});
        } else {
            out.down = out.combine ? linear({w.down, w.inject}) : linear({w.down});
        }
        out.up      = linear({w.up});
        return out;
    }

    // The Vision tower's parameters in the shared tower's types (qwen3_5/execution/vision_tower.h),
    // prepared as Qwen3.5 prepares them: fused QKV over one input and its joined bias.
    qwen3_5::execution::VisionParameters vision(const VisionWeights& w) const {
        using qwen3_5::execution::NormParameters;
        const auto norm = [&](const VisionNormWeights& n) { return NormParameters{tensor(n.weight), tensor(n.bias)}; };
        qwen3_5::execution::VisionParameters out;
        out.patch_embedding      = native({w.patch_embedding});
        out.patch_embedding_bias = tensor(w.patch_embedding_bias);
        out.position_embedding   = tensor(w.position_embedding);
        out.layers.reserve(w.layers.size());
        for (std::size_t i = 0; i < w.layers.size(); ++i) {
            out.layers.push_back(with_context("vision/layers/" + std::to_string(i), [&] {
                const auto& layer = w.layers[i];
                const std::array qkv{input(layer.query), input(layer.key), input(layer.value)};
                return qwen3_5::execution::VisionBlockParameters{norm(layer.norm1),
                                                                 norm(layer.norm2),
                                                                 ops::prepare_linear_weight(qkv),
                                                                 joined_bias({layer.query_bias, layer.key_bias, layer.value_bias}),
                                                                 native({layer.output}),
                                                                 native({layer.fc1}),
                                                                 native({layer.fc2}),
                                                                 tensor(layer.output_bias),
                                                                 tensor(layer.fc1_bias),
                                                                 tensor(layer.fc2_bias)};
            }));
        }
        out.merger_norm     = norm(w.merger_norm);
        out.merger_fc1      = native({w.merger_fc1});
        out.merger_fc2      = native({w.merger_fc2});
        out.merger_fc1_bias = tensor(w.merger_fc1_bias);
        out.merger_fc2_bias = tensor(w.merger_fc2_bias);
        return out;
    }

    // The DFlash2 drafter (docs/maintainer/dflash.md): native Q8 projections, the query block's
    // fused Q/K/V parent, BF16 convolution and selector parameters.
    models::dflash2::Operands dflash2(const DFlash2Weights& w, const DFlash2Config& d) const {
        models::dflash2::Operands out;
        // Full-head 1-D RoPE at absolute positions (no YaRN: the drafter's own unscaled rotation).
        out.rope = ops::prepare_rope(static_cast<int>(d.attention.head_dim), d.rope_theta);
        {
            LinearParameters feature = linear({w.feature_projection});
            out.feature_projection   = feature.weight;
            out.feature_policy       = feature.policy;
        }
        out.context_norm = tensor(w.context_norm);
        out.final_norm   = tensor(w.final_norm);
        for (std::size_t i = 0; i < w.layers.size(); ++i) {
            out.layers.push_back(with_context("layers/" + std::to_string(i), [&] {
                const auto& l = w.layers[i];
                models::dflash2::LayerOperands layer;
                layer.input_norm           = tensor(l.input_norm);
                layer.post_attention_norm  = tensor(l.post_attention_norm);
                layer.query_key_value      = ops::prepare_attn_input_proj_weights(input(l.query), input(l.key),
                                                                                  input(l.value)).weight;
                layer.context_key          = linear({l.context_key}).weight;
                layer.context_value        = linear({l.context_value}).weight;
                layer.query_norm           = tensor(l.query_norm);
                layer.key_norm             = tensor(l.key_norm);
                layer.output               = linear({l.output}).weight;
                LinearParameters gate_up   = linear({l.gate, l.up});
                layer.gate_up              = gate_up.weight;
                layer.gate_up_policy       = gate_up.policy;
                layer.down                 = linear({l.down}).weight;
                layer.attention_base       = tensor(l.attention_base);
                layer.attention_projection = linear({l.attention_projection}).weight;
                layer.mlp_base             = tensor(l.mlp_base);
                layer.mlp_projection       = linear({l.mlp_projection}).weight;
                return layer;
            }));
        }
        {
            LinearParameters selector = linear({w.selector_hidden});
            out.selector_hidden       = selector.weight;
            out.selector_policy       = selector.policy;
        }
        out.predecessor_codebook = tensor(w.predecessor_codebook);
        out.successor_codebook   = tensor(w.successor_codebook);
        return out;
    }

    DSpine2Operands dspine2(const DSpine2Weights& w) const {
        const auto weight = [&](WeightId id) { return linear({id}).weight; };
        DSpine2Operands out;
        for (std::size_t t = 0; t < out.aux_norm.size(); ++t) { out.aux_norm[t] = tensor(w.aux_norm[t]); }
        out.aux_down  = weight(w.aux_down);
        out.aux_up    = weight(w.aux_up);
        out.mtp_enorm = tensor(w.mtp_enorm);
        out.mtp_hnorm = tensor(w.mtp_hnorm);
        out.mtp_eh    = weight(w.mtp_eh);
        out.slot_enorm = tensor(w.slot_enorm);
        out.slot_hnorm = tensor(w.slot_hnorm);
        out.slot_down  = weight(w.slot_down);
        for (std::size_t s = 0; s < out.slot_up.size(); ++s) { out.slot_up[s] = weight(w.slot_up[s]); }
        out.slot_embed   = tensor(w.slot_embed);
        out.context_proj = weight(w.context_proj);
        out.context_norm = tensor(w.context_norm);
        out.fusion       = tensor(w.fusion);
        out.norm         = tensor(w.norm);
        for (std::size_t i = 0; i < w.layers.size(); ++i) {
            out.layers.push_back(with_context("layers/" + std::to_string(i), [&] {
                const auto& l = w.layers[i];
                DSpine2LayerOperands layer;
                layer.input_norm  = tensor(l.input_norm);
                layer.post_norm   = tensor(l.post_norm);
                layer.ctx_inject  = weight(l.ctx_inject);
                layer.attn_kernel = weight(l.attn_kernel);
                layer.attn_base   = tensor(l.attn_base);
                layer.mlp_kernel  = weight(l.mlp_kernel);
                layer.mlp_base    = tensor(l.mlp_base);
                layer.query       = weight(l.query);
                layer.key_value   = weight(l.key_value);
                layer.q_norm      = tensor(l.q_norm);
                layer.k_norm      = tensor(l.k_norm);
                layer.q_scale     = tensor(l.q_scale);
                layer.sink        = tensor(l.sink);
                layer.qsa_output  = weight(l.qsa_output);
                layer.adapt_down  = weight(l.adapt_down);
                layer.adapt_up    = weight(l.adapt_up);
                layer.gdn         = l.conv_input.valid();
                layer.wy          = l.conv_kv.valid();
                if (layer.gdn) {
                    layer.conv_input   = weight(l.conv_input);
                    layer.conv_q       = tensor(l.conv_q);
                    layer.gdn_norm     = tensor(l.gdn_norm);
                    layer.gdn_output   = weight(l.gdn_output);
                    layer.clsm_base    = tensor(l.clsm_base);
                    layer.clsm_gate_up = weight(l.clsm_gate_up);
                    layer.clsm_s_down  = tensor(l.clsm_s_down);
                    layer.clsm_s_bias  = tensor(l.clsm_s_bias);
                }
                if (layer.wy) {
                    layer.conv_kv = tensor(l.conv_kv);
                    layer.a_log   = tensor(l.a_log);
                    layer.dt_bias = tensor(l.dt_bias);
                }
                LinearParameters gate_up = linear({l.gate_up});
                layer.gate_up            = gate_up.weight;
                layer.gate_up_policy     = gate_up.policy;
                layer.down               = weight(l.down);
                return layer;
            }));
        }
        for (const auto& h : w.hops) {
            DSpine2HopOperands hop;
            hop.read_norm      = tensor(h.read_norm);
            hop.read_gate_down = weight(h.read_gate_down);
            hop.read_up        = weight(h.read_up);
            hop.router         = weight(h.router);
            hop.emb_norm       = tensor(h.emb_norm);
            hop.emb_proj       = weight(h.emb_proj);
            hop.state_norm     = tensor(h.state_norm);
            hop.state_proj     = weight(h.state_proj);
            hop.write          = weight(h.write);
            hop.steer_out      = weight(h.steer_out);
            out.hops.push_back(hop);
        }
        out.core_ids        = tensor(w.core_ids);
        out.cluster_ids     = tensor(w.cluster_ids);
        out.cluster_novel   = tensor(w.cluster_novel);
        out.gate_biases     = tensor(w.gate_biases);
        out.rec_gate_biases = tensor(w.rec_gate_biases);
        out.raw_inv_temp    = tensor(w.raw_inv_temp);
        out.write_scales    = tensor(w.write_scales);
        out.innov_norm      = tensor(w.innov_norm);
        out.spine_norm      = tensor(w.spine_norm);
        out.innov_down      = weight(w.innov_down);
        out.innov_up        = weight(w.innov_up);
        out.tail_embed_norm = tensor(w.tail_embed_norm);
        out.tail_lm_norm    = tensor(w.tail_lm_norm);
        out.tail_h_norm     = tensor(w.tail_h_norm);
        out.tail_pfx_norm   = tensor(w.tail_pfx_norm);
        out.tail_gate_up    = weight(w.tail_gate_up);
        out.tail_down       = weight(w.tail_down);
        out.tail_qkv        = weight(w.tail_qkv);
        out.tail_output     = weight(w.tail_output);
        return out;
    }

private:
    // One BF16 vector over three consecutive bias parameters (the converter stores them adjacent).
    Tensor joined_bias(const std::array<WeightId, 3>& ids) const {
        WeightView view;
        std::uint64_t count = 0;
        for (const auto id : ids) {
            const auto& part_view = model_.weight(id).view;
            count += weight_element_count(part_view.shape);
            for (const auto& part : part_view.parts) {
                if (!view.parts.empty() &&
                    (view.parts.back().parent != part.parent || view.parts.back().end != part.begin)) {
                    throw std::invalid_argument("Vision QKV bias: the three biases must be one contiguous bank");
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

    const Model& model_;
};

// Round to the nearest BF16, ties to even; a finite value that overflows to infinity is refused (RX-943).
std::uint16_t bf16_rn(float value) { return artifact::peft_factor_to_bf16(value); }

Weight bf16_matrix(void* data, std::int32_t n, std::int32_t k) {
    Weight w;
    w.payload       = data;
    w.payload_bytes = static_cast<std::uint64_t>(n) * static_cast<std::uint64_t>(k) * 2;
    w.qtype         = QType::BF16;
    w.layout        = QuantLayout::Contiguous;
    w.ndim          = 2;
    w.shape[0] = w.padded_shape[0] = n;
    w.shape[1] = w.padded_shape[1] = k;
    w.qdata                        = data;
    w.n                            = n;
    w.k                            = k;
    w.scale_dtype                  = DType::BF16;
    return w;
}

} // namespace

void Parameters::derive_dspine2_tables() {
    const std::int32_t H = ops::kDSpine2Hidden, V = static_cast<std::int32_t>(model.config().text.vocab_size);
    const auto aligned   = [](std::uint64_t bytes) { return (bytes + 255) / 256 * 256; };
    DSpine2Operands& d   = *dspine2;
    // The head's rows as the target reads it: a BF16, packed bf16_p12 or Q8_G32 RowSplit head in place; a GGUF one of
    // ggml_rows_v1 blocks (ops::ggml_embedding) gathered.
    std::int32_t head_rows = 0;
    if (output_head_weight && output_head_weight->is_ggml()) {
        const auto& segments = output_head_weight->ggml;
        if (segments.size() != 1 || segments.front().layout != ops::GgmlLayout::Rows || segments.front().out_offset != 0) {
            throw std::invalid_argument("the drafter gathers a GGUF head's rows from one ggml_rows_v1 matrix (not tiles)");
        }
        Weight rows;
        rows.qtype  = segments.front().format;
        rows.layout = QuantLayout::GgmlRows;
        rows.qdata = rows.payload = const_cast<std::uint8_t*>(segments.front().data);
        rows.n = rows.shape[0] = rows.padded_shape[0] = segments.front().rows;
        rows.k = rows.shape[1] = rows.padded_shape[1] = H;
        rows.ndim                                     = 2;
        d.head_gather                                 = rows;
        head_rows                                     = segments.front().rows;
    } else {
        d.head_rows = output_head_weight ? ops::dspine2_table_rows(output_head_weight->weight)
                                         : ops::dspine2_table_rows(output_head);
        head_rows   = d.head_rows.rows;
    }
    // The token embedding as the target reads it (BF16 rows, packed at load or not, Q8 rows or GGUF blocks; pinned host
    // memory): its rows decode exactly through ops::embedding or ops::ggml_embedding.
    const bool q8_embedding   = token_embedding.qtype == QType::Q8_G32_FP16 && token_embedding.layout == QuantLayout::RowSplit;
    const bool ggml_embedding = token_embedding.layout == QuantLayout::GgmlRows;
    if (!q8_embedding && !ggml_embedding && token_embedding.qtype != QType::BF16 && token_embedding.qtype != QType::BF16_P12) {
        throw std::invalid_argument("the drafter reads a BF16, Q8 or ggml_rows_v1 token embedding");
    }
    if (!ggml_embedding) { d.token_rows = ops::dspine2_table_rows(token_embedding); }
    const auto embed_bf16 = [&](const Tensor& ids, Tensor& out, cudaStream_t stream) {
        if (ggml_embedding) {
            ops::ggml_embedding(ids, token_embedding, out, stream);
        } else {
            ops::embedding(ids, token_embedding, out, stream);
        }
    };
    if (head_rows != V || token_embedding.shape[0] != V) {
        throw std::invalid_argument("the head and embedding must have the vocabulary's rows");
    }
    dspine2_tables_      = DeviceBuffer(dspine2_table_bytes(static_cast<std::uint32_t>(V)));
    auto* base           = static_cast<std::byte*>(dspine2_tables_.p);
    const std::int32_t padded = ops::q8_g32_padded_columns(H);
    auto* head_codes     = base;
    auto* head_scales    = head_codes + 8192ULL * padded;
    auto* embed_codes    = base + aligned(ops::q8_g32_bytes(8192, H));
    auto* embed_scales   = embed_codes + static_cast<std::size_t>(H) * 8192;
    auto* codes          = embed_codes + aligned(ops::q8_g32_bytes(H, 8192));
    auto* scales         = codes + static_cast<std::size_t>(V) * padded;
    const cudaStream_t s = nullptr;
    const Tensor ids     = d.core_ids;
    {
        // The core head rows: a Q8 head's own rows (codes and scales copied), a BF16 head's quantized.
        DeviceBuffer gathered(8192ULL * H * 2);
        if (d.head_rows.format == ops::DSpine2RowFormat::Q8) {
            std::vector<std::int32_t> host(8192);
            CUDA_CHECK(cudaMemcpy(host.data(), ids.data, 4ULL * 8192, cudaMemcpyDeviceToHost));
            const std::size_t scale_bytes = static_cast<std::size_t>(d.head_rows.row_pad) / 16;
            for (std::int32_t i = 0; i < 8192; ++i) {
                const std::size_t row = static_cast<std::size_t>(host[static_cast<std::size_t>(i)]);
                CUDA_CHECK(cudaMemcpyAsync(head_codes + static_cast<std::size_t>(i) * padded,
                                           static_cast<const std::byte*>(d.head_rows.values) + row * d.head_rows.row_pad,
                                           static_cast<std::size_t>(padded), cudaMemcpyDeviceToDevice, s));
                CUDA_CHECK(cudaMemcpyAsync(head_scales + static_cast<std::size_t>(i) * scale_bytes,
                                           static_cast<const std::byte*>(d.head_rows.scales) + row * scale_bytes,
                                           scale_bytes, cudaMemcpyDeviceToDevice, s));
            }
            if (d.head_rows.row_pad != padded) { throw std::invalid_argument("the Q8 head's rows are not padded to 128"); }
        } else {
            Tensor rows(gathered.p, DType::BF16, {H, 8192});
            if (d.head_gather) {
                dspine2_gather_head(d, ids, rows, s);
            } else {
                ops::dspine2_gather_rows(d.head_rows, ids, rows, s);
            }
            (void)ops::quantize_bf16_q8_g32(bf16_matrix(gathered.p, 8192, H), head_codes, head_scales, s);
        }
        // The core embedding rows, transposed (the bridge's mix p_core . E_core is a projection over the 8192 rows).
        DeviceBuffer transposed(8192ULL * H * 2);
        Tensor rows(gathered.p, DType::BF16, {H, 8192});
        embed_bf16(ids, rows, s);
        Tensor columns(transposed.p, DType::BF16, {8192, H});
        ops::dspine2_transpose(rows, columns, s);
        (void)ops::quantize_bf16_q8_g32(bf16_matrix(transposed.p, H, 8192), embed_codes, embed_scales, s);
        if (cudaStreamSynchronize(s) != cudaSuccess) { throw std::runtime_error("the core tables failed"); }
    }
    const auto q8_matrix = [](void* codes_at, void* scales_at, std::int32_t n, std::int32_t k) {
        Weight q8;
        q8.qtype  = QType::Q8_G32_FP16;
        q8.layout = QuantLayout::RowSplit;
        q8.qdata = q8.payload = codes_at;
        q8.payload_bytes      = ops::q8_g32_bytes(n, k);
        q8.scales             = scales_at;
        q8.scale_dtype        = DType::FP16;
        q8.n = q8.shape[0] = q8.padded_shape[0] = n;
        q8.k = q8.shape[1] = k;
        q8.padded_shape[1]                      = ops::q8_g32_padded_columns(k);
        q8.ndim                                 = 2;
        return q8;
    };
    d.core_head  = q8_matrix(head_codes, head_scales, 8192, H);
    d.core_embed = q8_matrix(embed_codes, embed_scales, H, 8192);
    // The embedding's device rows: Q8_G32 codes and scales (quantized from BF16 rows, or a Q8 embedding's own).
    if (q8_embedding) {
        const ops::DSpine2TableRows host = ops::dspine2_table_rows(token_embedding);
        const std::size_t code_bytes     = static_cast<std::size_t>(V) * host.row_pad;
        if (host.row_pad != padded) { throw std::invalid_argument("the Q8 embedding's rows are not padded to 128"); }
        CUDA_CHECK(cudaMemcpy(codes, host.values, code_bytes, cudaMemcpyDefault));
        CUDA_CHECK(cudaMemcpy(scales, host.scales, code_bytes / 16, cudaMemcpyDefault));
    } else {
        // Chunks of rows decoded to BF16, then quantized (a group of 32 lies in one row: chunking changes no bit).
        constexpr std::int32_t kChunk = 16384;
        DeviceBuffer chunk_ids(4ULL * kChunk), rows(2ULL * kChunk * H);
        std::vector<std::int32_t> host_ids(kChunk);
        for (std::int32_t first = 0; first < V; first += kChunk) {
            const std::int32_t n = std::min(kChunk, V - first);
            for (std::int32_t i = 0; i < n; ++i) { host_ids[static_cast<std::size_t>(i)] = first + i; }
            CUDA_CHECK(cudaMemcpy(chunk_ids.p, host_ids.data(), 4ULL * n, cudaMemcpyHostToDevice));
            Tensor out(rows.p, DType::BF16, {H, n});
            embed_bf16(Tensor(chunk_ids.p, DType::I32, {n}), out, s);
            (void)ops::quantize_bf16_q8_g32(bf16_matrix(rows.p, n, H), codes + static_cast<std::size_t>(first) * padded,
                                            scales + static_cast<std::size_t>(first) * (padded / 16), s);
            if (cudaStreamSynchronize(s) != cudaSuccess) { throw std::runtime_error("the embedding's Q8 rows failed"); }
        }
    }
    d.embed_rows = ops::dspine2_table_rows(q8_matrix(codes, scales, V, H));
    if (cudaStreamSynchronize(s) != cudaSuccess) { throw std::runtime_error("the embedding's Q8 rows failed"); }
}

Parameters::Parameters(const Model& source, bool hc_q8, bool parent_q8) : model(source) {
    const Prepare prepare(source);
    const auto& w = source.weights();
    const auto& c = source.config().text;
    const auto& embedding = source.weight(w.token_embedding);
    token_embedding = with_context(embedding.name, [&] { return device_native_weight(embedding.view); });
    // BF16 rows (packed or not), a GGUF import's IQ4_XS, IQ3_S or Q6_K rows (ops::ggml_embedding's three routes:
    // GSQ-RCO IQ3_S stores the table in IQ4_XS, IQ3_XXS in IQ3_S, Unsloth's UD quants in Q6_K), or q8_g32_fp16 rows
    // (a GGUF's or a .basalt pack's Q8_0 embedding, the same codes and scales; ops::embedding). Every route is exact.
    if (token_embedding.qtype != QType::BF16 && token_embedding.qtype != QType::BF16_P12 &&
        !(token_embedding.layout == QuantLayout::GgmlRows &&
          (token_embedding.qtype == QType::GGML_IQ4_XS || token_embedding.qtype == QType::GGML_IQ3_S ||
           token_embedding.qtype == QType::GGML_Q6_K)) &&
        !(token_embedding.layout == QuantLayout::RowSplit && token_embedding.qtype == QType::Q8_G32_FP16)) {
        throw std::invalid_argument(
            embedding.name + ": the token embedding must be BF16 (packed or not), IQ4_XS, IQ3_S, Q6_K or q8_g32_fp16 rows");
    }
    const auto& head = source.weight(w.output_head);
    if (!head.view.parts.empty() && (head.view.parts.front().parent->geometry.format == QType::Q8_G32_FP16 ||
                                     head.view.parts.front().parent->geometry.format == QType::BF16_P12 ||
                                     is_ggml_matrix_layout(head.view.parts.front().parent->geometry.layout))) {
        output_head_weight = prepare.linear({w.output_head});
    } else {
        output_head = prepare.tensor(w.output_head);
    }
    if (w.output_head_screen.valid()) {
        output_head_screen = prepare.linear({w.output_head_screen}).weight;
    } else if (output_head_weight &&
               fits_head_screen(source.options(), false, output_head_weight->weight.qtype,
                                output_head_weight->weight.layout, static_cast<std::uint32_t>(output_head_weight->weight.n),
                                static_cast<std::uint32_t>(output_head_weight->weight.k))) {
        // Fitted once from the stored head (as the converter's --screen-heads fits it from the checkpoint's BF16 head,
        // with fewer scale candidates): Flash-Next Dense8's 248,320 x 2,560 q8 head in a few ms.
        const Weight& head = output_head_weight->weight;
        head_screen_       = DeviceBuffer(ops::screened_head_screen_bytes(head.n, head.k));
        output_head_screen = ops::screened_head_screen(head_screen_.p, head.n, head.k);
        ops::screened_head_fit(head, *output_head_screen, nullptr);
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
    }
    if (source.options().certified_head && output_head_weight && ops::certified_head_supported(output_head_weight->weight)) {
        const Weight& head = output_head_weight->weight;
        certified_head_    = DeviceBuffer(ops::certified_head_screen_bytes(head.n, head.k));
        ops::certified_head_fit(head, certified_head_.p, nullptr);
        certified_head = ops::certified_head_screen(certified_head_.p, head.n, head.k);
    }
    final_mixer     = prepare.hc(w.final_mixer);

    const auto banks = source.expert_banks();
    if (banks.size() != w.layers.size()) { throw std::logic_error("Qwen4: one expert bank per layer"); }
    if (c.gdn.output_ggml_tiled) {
        // Input block j of a GDN output projection (one value head) is HF head
        // (j % key_heads) * per_key + j / key_heads (llama.cpp's tiled order).
        const std::uint32_t nv = c.gdn.value_heads, nk = c.gdn.key_heads, per_key = nv / nk;
        std::vector<std::int32_t> perm(nv);
        for (std::uint32_t j = 0; j < nv; ++j) { perm[j] = static_cast<std::int32_t>((j % nk) * per_key + j / nk); }
        gdn_value_perm_ = DeviceBuffer(perm.size() * sizeof(std::int32_t));
        gdn_value_perm_.copy_from_host(perm.data(), perm.size() * sizeof(std::int32_t), 0);
    }
    // With shared expert banks each layer's table holds E + 1 entries: the shared job's (expert E, MoeExpertSource::
    // shared_expert) after the routed experts'.
    const auto shared_banks = source.shared_expert_banks();
    if (c.moe.shared_bank != !shared_banks.empty() || (!shared_banks.empty() && shared_banks.size() != banks.size())) {
        throw std::logic_error("Qwen4: one shared expert bank per layer, or none");
    }
    const std::size_t routed_bytes = sizeof(ops::offloaded_moe::ExpertScales) * c.moe.experts;
    const std::size_t per_layer =
        routed_bytes + (shared_banks.empty() ? 0 : sizeof(ops::offloaded_moe::ExpertScales));
    // Each layer's table, and with MoeConfig::a4_prompts its prompt calls' W4A4 table in the same layout.
    const auto upload = [&](DeviceBuffer& table, auto member) {
        table = DeviceBuffer(per_layer * banks.size());
        for (std::size_t i = 0; i < banks.size(); ++i) {
            const auto& routed = banks[i].*member;
            if (routed.size() != c.moe.experts) { throw std::logic_error("Qwen4: an expert bank's scalars are not [E]"); }
            table.copy_from_host(routed.data(), routed_bytes, per_layer * i);
            if (!shared_banks.empty()) {
                const auto& shared = shared_banks[i].*member;
                if (shared.size() != 1) { throw std::logic_error("Qwen4: a shared expert bank's scalars are not [1]"); }
                table.copy_from_host(shared.data(), sizeof(ops::offloaded_moe::ExpertScales), per_layer * i + routed_bytes);
            }
        }
    };
    upload(scales_, &ExpertBank::scales);
    if (c.moe.a4_prompts) { upload(prompt_scales_, &ExpertBank::prompt_scales); }
    if (c.moe.a16_decode) { upload(decode_scales_, &ExpertBank::decode_scales); }
    std::vector<ops::offloaded_moe::LosslessExpertDesign> lossless_design(banks.size());
    if (c.lossless) {
        // The weights' own multipliers (an NVFP4 bank's scale tail); zeros for banks without them. The design
        // reference adds a W4A4 bank's input scales (its declared A4 activations).
        lossless_scales_ = DeviceBuffer(per_layer * banks.size());
        for (std::size_t i = 0; i < banks.size(); ++i) {
            std::vector<ops::offloaded_moe::ExpertScales> scales(c.moe.experts + (shared_banks.empty() ? 0 : 1));
            const float* m = banks[i].planes.multipliers;
            // The lossless expert pass has no arms for the expert-only GGUF formats yet (IQ2_XXS and IQ2_XS gate/up,
            // Q5_0 down: GSQ-RCO IQ3_XXS and Unsloth's dynamic quants): refused here, not at the first forward.
            const auto expert_only = [](const auto& planes) {
                return is_ggml_expert_only(planes.gate_up_format) || is_ggml_expert_only(planes.down_format);
            };
            if (expert_only(banks[i].planes) || (!shared_banks.empty() && expert_only(shared_banks[i].planes))) {
                throw std::invalid_argument("Qwen4 lossless: layer " + std::to_string(i) +
                                            "'s expert records are IQ2_XXS, IQ2_XS or Q5_0, which the lossless route "
                                            "does not take; serve this artifact without --lossless");
            }
            if (banks[i].planes.gate_up_format == QType::NVFP4_MUL && m == nullptr) {
                throw std::invalid_argument("Qwen4 lossless: an NVFP4 bank without its multipliers");
            }
            const bool a4 = c.design_reference && banks[i].activation == ops::offloaded_moe::ExpertActivation::kA4;
            if (a4 && (banks[i].planes.gate_up_format != QType::NVFP4_MUL || banks[i].scales.size() != c.moe.experts)) {
                throw std::invalid_argument("Qwen4 design reference: a W4A4 bank needs NVFP4 records and its input scales");
            }
            bool separate_up = false;
            for (std::uint32_t e = 0; m != nullptr && e < c.moe.experts; ++e) {
                const ops::offloaded_moe::ExpertScales in = a4 ? banks[i].scales[e] : ops::offloaded_moe::ExpertScales{};
                scales[e] = {in.input_gate, in.input_up, in.input_down, m[3 * std::size_t(e)], m[3 * std::size_t(e) + 1],
                             m[3 * std::size_t(e) + 2]};
                separate_up = separate_up || in.input_up != in.input_gate;
            }
            if (!shared_banks.empty()) {
                // The shared job's entry: its own multipliers and (design reference) input scales.
                const float* sm = shared_banks[i].planes.multipliers;
                const ops::offloaded_moe::ExpertScales in = a4 ? shared_banks[i].scales[0] : ops::offloaded_moe::ExpertScales{};
                scales[c.moe.experts] = {in.input_gate, in.input_up, in.input_down, sm[0], sm[1], sm[2]};
                separate_up = separate_up || in.input_up != in.input_gate;
            }
            lossless_design[i] = !a4          ? ops::offloaded_moe::LosslessExpertDesign::kNone
                                 : separate_up ? ops::offloaded_moe::LosslessExpertDesign::kA4SeparateUp
                                               : ops::offloaded_moe::LosslessExpertDesign::kA4;
            lossless_scales_.copy_from_host(scales.data(), per_layer, per_layer * i);
        }
    }

    for (std::size_t i = 0; i < w.layers.size(); ++i) {
        const auto& layer = w.layers[i];
        BlockParameters out;
        out.attn_hc = prepare.hc(layer.attn_hc);
        out.mlp_hc  = prepare.hc(layer.mlp_hc);
        if (const auto* a = std::get_if<AttentionWeights>(&layer.mixer)) {
            out.mixer = prepare.attention(*a);
        } else {
            const auto& g = std::get<GdnWeights>(layer.mixer);
            GdnParameters gdn{prepare.linear({g.query, g.key, g.value, g.z}),
                              prepare.linear({g.a_projection, g.b_projection}),
                              prepare.tensor(g.a_log),
                              prepare.tensor(g.dt_bias),
                              prepare.tensor(g.convolution),
                              prepare.tensor(g.norm),
                              prepare.linear({g.output})};
            // GGUF block rows keep their columns in ggml's tiled value-head order and read their input through the
            // permutation. Every native output projection of a GGUF import (Q8_0 in Unsloth's dynamic quants, or plain
            // values) has its columns in Hugging Face order: the importer moves its whole 32-column blocks
            // (tools/convert/qwen4_gguf.py gdn_output).
            if (c.gdn.output_ggml_tiled && gdn.output.is_ggml()) {
                gdn.output.input_perm = static_cast<const std::int32_t*>(gdn_value_perm_.p);
                gdn.output.perm_block = static_cast<std::int32_t>(c.gdn.value_head_dim);
            }
            out.mixer = std::move(gdn);
        }
        out.moe.router         = prepare.tensor(layer.moe.router);
        out.moe.shared_score   = prepare.tensor(layer.moe.shared_score);
        if (shared_banks.empty()) {
            out.moe.shared_gate_up = prepare.linear({layer.moe.shared_gate, layer.moe.shared_up});
            out.moe.shared_down    = prepare.linear({layer.moe.shared_down});
        } else {
            out.moe.shared_bank = &shared_banks[i];
        }
        out.moe.bank           = &banks[i];
        out.moe.device_scales  = reinterpret_cast<const ops::offloaded_moe::ExpertScales*>(
            static_cast<const std::byte*>(scales_.p) + per_layer * i);
        if (c.moe.a4_prompts) {
            out.moe.prompt_scales = reinterpret_cast<const ops::offloaded_moe::ExpertScales*>(
                static_cast<const std::byte*>(prompt_scales_.p) + per_layer * i);
        }
        if (c.moe.a16_decode) {
            out.moe.decode_scales = reinterpret_cast<const ops::offloaded_moe::ExpertScales*>(
                static_cast<const std::byte*>(decode_scales_.p) + per_layer * i);
        }
        // The W4A4 scalars the bank's A4 calls read: a W4A4 bank's own, or a 16-bit bank's prompt calls'.
        const bool a4_bank = banks[i].activation == ops::offloaded_moe::ExpertActivation::kA4;
        const auto a4_scales = [&](const ExpertBank& bank) -> const std::vector<ops::offloaded_moe::ExpertScales>& {
            return a4_bank ? bank.scales : bank.prompt_scales;
        };
        const auto same_input = [](const ops::offloaded_moe::ExpertScales& s) { return s.input_up == s.input_gate; };
        out.moe.a4_shared_input =
            (a4_bank || c.moe.a4_prompts) && !a4_scales(banks[i]).empty() &&
            std::ranges::all_of(a4_scales(banks[i]), same_input) &&
            (shared_banks.empty() || std::ranges::all_of(a4_scales(shared_banks[i]), same_input));
        out.moe.a4_layer_input =
            out.moe.a4_shared_input && banks[i].shape() == ops::offloaded_moe::kQwen4_35BShape &&
            std::ranges::all_of(a4_scales(banks[i]), [&](const ops::offloaded_moe::ExpertScales& s) {
                return s.input_gate == a4_scales(banks[i]).front().input_gate;
            });
        if (c.lossless) {
            out.moe.lossless_scales = reinterpret_cast<const ops::offloaded_moe::ExpertScales*>(
                static_cast<const std::byte*>(lossless_scales_.p) + per_layer * i);
            out.moe.lossless_design = lossless_design[i];
        }
        if (layer.ple) {
            const auto& p = *layer.ple;
            out.ple       = PleParameters{prepare.linear({p.key_projection, p.value_projection}),
                                          prepare.tensor(p.key_norm),
                                          prepare.tensor(p.query_norm),
                                          prepare.tensor(p.conv_norm),
                                          prepare.tensor(p.convolution),
                                          p.ngram_scale.valid() ? prepare.tensor(p.ngram_scale) : Tensor{}};
        }
        layers.push_back(std::move(out));
    }
    if (w.mtp) {
        const auto& m = *w.mtp;
        MtpParameters out;
        out.embedding_norm       = prepare.tensor(m.embedding_norm);
        out.hidden_norm          = prepare.tensor(m.hidden_norm);
        out.embedding_projection = prepare.linear({m.embedding_projection});
        out.hidden_projection    = prepare.linear({m.hidden_projection});
        out.attn_hc              = prepare.hc(m.attn_hc);
        out.mlp_hc               = prepare.hc(m.mlp_hc);
        out.final_mixer          = prepare.hc(m.final_mixer);
        out.attention            = prepare.attention(m.attention);
        out.router               = prepare.tensor(m.router);
        out.shared_score         = prepare.tensor(m.shared_score);
        out.shared_gate_up       = prepare.linear({m.shared_gate, m.shared_up});
        out.shared_down          = prepare.linear({m.shared_down});
        out.experts_gate_up      = prepare.linear(m.expert_gate_up).weight;
        out.experts_down         = prepare.linear(m.expert_down).weight;
        mtp = std::move(out);
    }
    if (w.dflash2) {
        dflash2 = with_context("dflash2", [&] { return prepare.dflash2(*w.dflash2, *model.config().dflash2); });
    }
    if (w.dspine2) {
        dspine2 = with_context("dspine2", [&] { return prepare.dspine2(*w.dspine2); });
        with_context("dspine2", [&] { derive_dspine2_tables(); });
    }
    if (w.proposal) {
        if (w.proposal->head.valid()) { draft_head.rows = prepare.linear({w.proposal->head}); }
        draft_head.token_ids = prepare.tensor(w.proposal->token_ids);
        if (w.proposal->screen.valid()) { draft_head.screen = prepare.linear({w.proposal->screen}).weight; }
    }
    if (w.vision) {
        vision = with_context("vision", [&] { return prepare.vision(*w.vision); });
        if (vision->merger_fc2.weight.n != static_cast<std::int32_t>(model.config().text.hidden_size)) {
            throw std::invalid_argument("Qwen4 vision: the merger's output width differs from the text hidden size");
        }
    }
    // parent_q8: on an artifact whose GDN projections are Q8 (Dense8), the attention blocks' BF16 parents get a Q8 copy
    // for the 8-bit dense prompt route, which reads Q8 matrices on int8 tensor cores. Dense8 keeps Qwen4-35B-A3B's QSA
    // parent [9856, 2048] in BF16, the one dense projection that route left on the BF16 tensor cores: 745 us a
    // 4,096-column call against the int8 route's ~540 us at the larger [12288, 2048] (nsys 2026-12-06).
    const bool q8_dense = std::any_of(layers.begin(), layers.end(), [](const BlockParameters& block) {
        const auto* gdn = std::get_if<GdnParameters>(&block.mixer);
        return gdn != nullptr && gdn->projection.weight.qtype == QType::Q8_G32_FP16;
    });
    if (parent_q8 && q8_dense) {
        // Every copy in one allocation, each at kParentQ8Alignment (LoadPlan::parent_q8_bytes counts the same layout).
        std::vector<std::pair<AttentionParameters*, std::size_t>> copies; // each copy's block and offset
        for (auto& block : layers) {
            auto* attention = std::get_if<AttentionParameters>(&block.mixer);
            if (attention == nullptr || attention->index_projection || attention->projection.is_ggml() ||
                !ops::q8_g32_quantizable(attention->projection.weight)) {
                continue;
            }
            const Weight& bf16        = attention->projection.weight;
            const std::size_t offset = (parent_q8_bytes + kParentQ8Alignment - 1) / kParentQ8Alignment * kParentQ8Alignment;
            copies.emplace_back(attention, offset);
            parent_q8_bytes = offset + ops::q8_g32_bytes(bf16.n, bf16.k);
        }
        if (!copies.empty()) { parent_q8_ = DeviceBuffer(parent_q8_bytes); }
        for (const auto& [attention, offset] : copies) {
            const Weight& bf16 = attention->projection.weight;
            auto* codes        = static_cast<std::uint8_t*>(parent_q8_.p) + offset;
            auto* scales       = codes + static_cast<std::size_t>(bf16.n) * ops::q8_g32_padded_columns(bf16.k);
            attention->q8_projection =
                LinearParameters{.weight = ops::quantize_bf16_q8_g32(bf16, codes, scales, nullptr),
                                 .policy = attention->projection.policy};
            ++parent_q8_copies;
        }
        if (parent_q8_copies > 0 && cudaStreamSynchronize(nullptr) != cudaSuccess) {
            throw std::runtime_error("Qwen4: the attention parents' Q8 copies failed");
        }
    }
    // Only a GGUF import's (its dense projections are ggml blocks) hyper-connection matrices are repacked: the 8-bit
    // mix was measured faster there (design §19.3.31) and never on NVIDIA's artifacts' BF16 matrices, and an 8-bit
    // route stays only where it measured faster.
    const bool ggml_import = std::any_of(layers.begin(), layers.end(), [](const BlockParameters& block) {
        if (const auto* gdn = std::get_if<GdnParameters>(&block.mixer)) { return gdn->projection.is_ggml(); }
        return std::get<AttentionParameters>(block.mixer).projection.is_ggml();
    });
    if (hc_q8 && ggml_import) {
        std::vector<Weight*> targets{&final_mixer.down.weight, &final_mixer.up.weight};
        for (auto& block : layers) {
            for (auto* hc : {&block.attn_hc, &block.mlp_hc}) {
                targets.push_back(&hc->down.weight);
                targets.push_back(&hc->up.weight);
            }
        }
        std::size_t scratch_bytes = 0;
        for (const Weight* t : targets) { scratch_bytes = std::max(scratch_bytes, ops::hyper_connection_repack_q8_scratch_bytes(*t)); }
        if (source.hc_q8_converted()) {
            // A kept Model's matrices are Q8 already (an earlier Parameters rewrote them): described, not repacked.
            for (Weight* t : targets) {
                if (ops::hyper_connection_repack_q8_scratch_bytes(*t) == 0) { continue; }
                *t = ops::hyper_connection_q8_view(*t);
                ++hc_q8_repacked;
            }
        } else if (scratch_bytes > 0) {
            DeviceBuffer scratch(scratch_bytes);
            for (Weight* t : targets) {
                if (ops::hyper_connection_repack_q8_scratch_bytes(*t) == 0) { continue; }
                ops::hyper_connection_repack_q8(*t, scratch.p, nullptr);
                ++hc_q8_repacked;
            }
            if (cudaStreamSynchronize(nullptr) != cudaSuccess) {
                throw std::runtime_error("Qwen4: the hyper-connection Q8 repack failed");
            }
            source.mark_hc_q8_converted();
        }
    }
    if (c.loops()) {
        // With a loop adapter the forward's layers are the visits: each cuts with its stored layer's alpha for its pass.
        std::vector<AblateVisit> visits;
        visits.reserve(c.loop->visits.size());
        for (const LoopVisit& visit : c.loop->visits) { visits.push_back({.layer = visit.layer, .pass = visit.pass}); }
        ablate = prepare_ablate(source.ablate(), c.stored_layers(), c.hidden_size, visits); // nullopt without --ablate
    } else {
        ablate = prepare_ablate(source.ablate(), c.num_hidden_layers, c.hidden_size); // nullopt without --ablate
    }
    // A --lora adapter's updates name the stored layers: set before the loop copies each stored layer to its visits.
    if (const LoraBinding* always = model.always_lora()) { prepare_lora(*always, always_lora_, true); }
    if (const LoraBinding* lora = model.lora()) { prepare_lora(*lora, lora_, false); }
    merge_lora_matrices();
    // Last: every step above reads each stored layer once (the repacks rewrite weights in place).
    prepare_loop();
}

// `always`: the --lora adapter alone beside --dynamic-lora's set, which is prepared after it and points to its layers.
void Parameters::prepare_lora(const LoraBinding& bound, LoraSet& set, bool always) {
    const LoraBinding* const binding = &bound;
    const TextConfig& c = model.config().text;
    if (layers.size() != binding->layers.size()) {
        throw std::logic_error("--lora: the adapter is bound to " + std::to_string(binding->layers.size()) +
                               " stored layers, the text has " + std::to_string(layers.size()));
    }
    // The fast routes (Forward::low_rank): each site's stacked BF16 A [modules x R, K] and its modules' BF16 B [N rounded
    // up to 16, R], R the site's rank padded to kLoraTermRankStep (zero rows of A, zero columns and padded rows of B),
    // each value rounded to the nearest BF16 (LoraBinding::site_layout). The lossless route (Forward::lossless_lora):
    // each module's A as its three exact BF16 planes [R, 3 K] (ops::lossless_lora_split3; a factor it cannot split is
    // refused) and B [N, R] in FP32, R its rank padded to kLoraRankStep, in module order. Every region from a 256-byte
    // boundary, as LoraBinding::device_bytes counts.
    const bool lossless = binding->lossless;
    if (lossless != c.lossless) { throw std::logic_error("--lora: the adapter was bound for another route"); }
    const auto& modules = binding->adapter->modules();
    struct Placed {
        std::uint64_t a = 0, b = 0;    // byte offsets: the module's A (the lossless route's) and B
        std::uint32_t rank = 0;        // padded: the module's (lossless) or its site's
        std::int32_t u_offset = 0;     // the module's rows of its site's U
        const LoraSite* site  = nullptr;
        std::int32_t parent_row = 0;   // the module's first row of its parent's B
    };
    std::vector<Placed> placed(modules.size());
    std::uint64_t size = 0;
    std::vector<LoraSiteLayout> sites;
    const auto aligned = [](std::uint64_t bytes) { return (bytes + 255) / 256 * 256; };
    if (lossless) {
        for (std::size_t i = 0; i < modules.size(); ++i) {
            const artifact::PeftLoraModule& m = modules[i];
            placed[i].rank = lora_padded_rank(m.rank);
            placed[i].a    = size;
            size += aligned(std::uint64_t(placed[i].rank) * 3 * m.in * sizeof(std::uint16_t));
            placed[i].b = size;
            size += aligned(m.out * placed[i].rank * sizeof(float));
        }
    } else {
        sites = binding->site_layout(&size);
    }
    const std::uint64_t experts_at = size;
    if (binding->experts) { size += binding->experts->bytes(); }
    const std::uint64_t tokens_at = size;
    if (binding->tokens) { size += binding->tokens->bytes(); }
    if (size != binding->device_bytes()) {
        throw std::logic_error("--lora: the factors' device layout differs from the bytes the plan counted");
    }
    set.storage = DeviceBuffer(size);
    set.storage.fill(0);
    auto* base = static_cast<std::uint8_t*>(set.storage.p);
    // The q_proj modules, whose B rows go from Hugging Face's per-head order to the converter's parents.
    std::vector<bool> query(modules.size(), false);
    for (const LoraLayer& l : binding->layers) {
        if (l.query) { query[*l.query] = true; }
    }
    // Module i's factors as the adapter stores them (FP32 values): A [rank, in], B [out, rank] in the converter's rows.
    const auto factors = [&](std::size_t i) {
        const artifact::PeftLoraModule& m = modules[i];
        std::vector<float> a = binding->adapter->file().read_f32(m.a_tensor);
        std::vector<float> b = binding->adapter->file().read_f32(m.b_tensor);
        if (a.size() != std::size_t(m.rank) * m.in || b.size() != std::size_t(m.out) * m.rank) {
            throw std::logic_error("--lora: module " + m.module + "'s factors are not [rank, in] and [out, rank]");
        }
        if (query[i]) { b = lora_query_rows(b, c.attention.heads, c.attention.head_dim, m.rank); }
        return std::pair{std::move(a), std::move(b)};
    };
    if (lossless) {
        for (std::size_t i = 0; i < modules.size(); ++i) {
            const artifact::PeftLoraModule& m = modules[i];
            const std::uint32_t r = m.rank, R = placed[i].rank;
            auto [a, b]           = factors(i);
            const auto refuse     = [&](const char* factor) {
                throw std::invalid_argument("--lora --lossless: " + m.module + "'s " + factor +
                                            " holds a nonzero value below 2^-110, which the lossless route cannot split "
                                            "exactly");
            };
            // A's rows r.. R stay zero (the buffer is zeroed): its r rows' planes are contiguous.
            std::vector<std::uint16_t> planes;
            if (!ops::lossless_lora_split3(a.data(), r, static_cast<std::int64_t>(m.in), planes)) { refuse("lora_A"); }
            set.storage.copy_from_host(planes.data(), planes.size() * sizeof(std::uint16_t), placed[i].a);
            std::vector<std::uint16_t> check;
            if (!ops::lossless_lora_split3(b.data(), static_cast<std::int64_t>(m.out), r, check)) { refuse("lora_B"); }
            std::vector<float> padded(std::size_t(m.out) * R, 0.0F);
            for (std::uint64_t n = 0; n < m.out; ++n) {
                std::copy_n(b.begin() + static_cast<std::ptrdiff_t>(n * r), r,
                            padded.begin() + static_cast<std::ptrdiff_t>(n * R));
            }
            set.storage.copy_from_host(padded.data(), padded.size() * sizeof(float), placed[i].b);
        }
    } else {
        set.sites.clear();
        set.sites.reserve(sites.size()); // the updates point into it
        for (const LoraSiteLayout& s : sites) {
            const std::uint32_t R = s.rank;
            set.sites.push_back(LoraSite{
                .a    = {.a    = base + s.a_offset,
                         .rows = static_cast<std::int32_t>(s.modules.size() * R),
                         .k    = static_cast<std::int32_t>(s.in)},
                .rank = static_cast<std::int32_t>(R)});
            set.sites.back().a.always.module_rows = static_cast<std::int32_t>(R);
            for (std::size_t j = 0; j < s.modules.size(); ++j) {
                const std::size_t i               = s.modules[j];
                const artifact::PeftLoraModule& m = modules[i];
                set.sites.back().a.always.always[j] = static_cast<std::int32_t>(m.always);
                auto [a, b]                       = factors(i);
                // A's rank rows from row j R of the stack (its rows to (j + 1) R stay zero), each s.in wide: zeros past the module's own width.
                std::vector<std::uint16_t> stage(std::size_t(m.rank) * s.in, 0);
                for (std::size_t e = 0; e < a.size(); ++e) { stage[e / m.in * s.in + e % m.in] = bf16_rn(a[e]); }
                set.storage.copy_from_host(stage.data(), stage.size() * sizeof(std::uint16_t),
                                             s.a_offset + j * R * s.in * sizeof(std::uint16_t));
                stage.assign(std::size_t(m.out) * R, 0);
                for (std::uint64_t n = 0; n < m.out; ++n) {
                    for (std::uint32_t k = 0; k < m.rank; ++k) { stage[n * R + k] = bf16_rn(b[n * m.rank + k]); }
                }
                set.storage.copy_from_host(stage.data(), stage.size() * sizeof(std::uint16_t), s.b_offsets[j]);
                placed[i] = {.b          = s.b_offsets[j],
                             .rank       = R,
                             .u_offset   = static_cast<std::int32_t>(j * R),
                             .site       = &set.sites.back(),
                             .parent_row = static_cast<std::int32_t>(s.parent_rows[j])};
            }
        }
    }
    // Module i's update of B's rows [first, first + rows).
    const auto update = [&](std::size_t i, std::uint64_t first = 0, std::uint64_t rows = 0) {
        const artifact::PeftLoraModule& m = modules[i];
        const auto R                      = static_cast<std::int32_t>(placed[i].rank);
        const std::uint64_t n             = rows != 0 ? rows : m.out;
        if (!lossless) {
            return LowRankUpdate{.gate       = ops::LowRankGate{.scale = m.scale},
                                 .site       = placed[i].site,
                                 .b          = base + placed[i].b + first * std::uint64_t(R) * sizeof(std::uint16_t),
                                 .rows       = static_cast<std::int32_t>(n),
                                 .u_offset   = placed[i].u_offset,
                                 .parent_row = placed[i].parent_row + static_cast<std::int32_t>(first)};
        }
        return LowRankUpdate{.up    = Tensor(base + placed[i].b + first * std::uint64_t(R) * sizeof(float), DType::FP32,
                                             {R, static_cast<std::int32_t>(n)}),
                             .gate  = ops::LowRankGate{.scale = m.scale},
                             .down3 = base + placed[i].a};
    };
    const std::uint64_t QW = c.attention.query_width(), IQ = std::uint64_t(c.qsa.index_heads) * c.qsa.index_head_dim;
    if (binding->tokens) {
        binding->tokens->upload([&](std::uint64_t at, const void* data, std::size_t bytes) { set.storage.copy_from_host(data, bytes, tokens_at + at); });
        (always ? always_head_lora : head_lora)           = binding->tokens->head(base + tokens_at);
        (always ? always_embedding_lora : embedding_lora) = binding->tokens->embedding(base + tokens_at);
    }
    if (binding->experts) {
        binding->experts->upload([&](std::uint64_t at, const void* data, std::size_t bytes) { set.storage.copy_from_host(data, bytes, experts_at + at); });
        for (std::size_t layer = 0; layer < layers.size(); ++layer) {
            if (!binding->experts->adapts(layer)) { continue; }
            MoeParameters& moe   = layers[layer].moe;
            (always ? moe.always_expert_lora : moe.expert_lora) = binding->experts->device(layer, base + experts_at);
            const ops::ExpertLoraFactors shared                 = binding->experts->device_shared(layer, base + experts_at);
            (always ? moe.always_shared_bank_lora : moe.shared_bank_lora) = shared;
            if (shared.present() && moe.shared_bank == nullptr) { throw std::logic_error("--lora: a shared expert bank's terms on a dense shared expert"); }
        }
    }
    set.layers.assign(layers.size(), LowRankUpdates{});
    for (std::size_t layer = 0; layer < layers.size(); ++layer) {
        const LoraLayer& l = binding->layers[layer];
        if (!l.any()) { continue; }
        LowRankUpdates& u = set.layers[layer];
        const auto set = [&](const std::optional<std::size_t>& module, std::optional<LowRankUpdate>& into) {
            if (module) { into = update(*module); }
        };
        set(l.gdn_qkv, u.gdn_qkv);
        set(l.gdn_z, u.gdn_z);
        set(l.gdn_a, u.gdn_a);
        set(l.gdn_b, u.gdn_b);
        set(l.gdn_out, u.gdn_out);
        if (l.query) {
            u.query      = update(*l.query, 0, QW);
            u.query_gate = update(*l.query, QW, QW);
        }
        set(l.key, u.key);
        set(l.value, u.value);
        if (l.index_qk) {
            u.index_query = update(*l.index_qk, 0, IQ);
            u.index_key   = update(*l.index_qk, IQ, c.qsa.index_head_dim);
        }
        set(l.output, u.output);
        set(l.shared_gate, u.shared_gate);
        set(l.shared_up, u.shared_up);
        set(l.shared_down, u.shared_down);
        set(l.shared_score, u.shared_score);
        set(l.router, u.router);
        set(l.ple_key, u.ple_key);
        set(l.ple_value, u.ple_value);
        if (always) { continue; } // the joined set has every module of this one
        if (!always_lora_.layers.empty() && model.always_lora()->layers[layer].any()) { u.always = &always_lora_.layers[layer]; }
        BlockParameters& block = layers[layer];
        if (u.ple_key || u.ple_value) { block.ple.value().lora = &u; }
        if (auto* attention = std::get_if<AttentionParameters>(&block.mixer)) {
            if (u.attention_input() || u.output) { attention->lora = &u; }
        } else if (auto* gdn = std::get_if<GdnParameters>(&block.mixer)) {
            if (u.gdn_input() || u.gdn_out) { gdn->lora = &u; }
        }
        if (u.shared() || u.routing()) {
            // On a shared expert bank these are for the loop's visits that run it dense (prepare_loop); the others take shared_bank_lora.
            if (u.shared() && block.moe.shared_bank != nullptr && model.loop() == nullptr) {
                throw std::logic_error("--lora: a shared expert bank's projections take their terms with the routed experts' (bind_lora)");
            }
            block.moe.lora = &u;
        }
    }
}

void Parameters::merge_lora_matrices() {
    const LoraBinding* binding = model.always_lora() != nullptr ? model.always_lora() : model.lora(); // a gated adapter has none (require_gateable)
    if (binding == nullptr || !binding->rewrites()) { return; }
    const auto& modules  = binding->adapter->modules();
    const auto aligned   = [](std::size_t bytes) { return (bytes + 255) / 256 * 256; };
    const std::size_t E  = model.config().text.moe.experts, H = model.config().text.hidden_size;
    const auto rank_rows = static_cast<std::int32_t>(model.config().text.hc.rank);
    // Every matrix of a mix the adapter touches: a mix's matrices keep one format between them.
    struct Work {
        Weight* weight;
        std::vector<MergedModule> modules;
    };
    std::vector<Work> work;
    const auto plan = [&](HyperConnectionParameters& hc, const LoraMix& mix) {
        if (!mix.any()) { return; }
        const auto part = [&](Work& into, const std::optional<std::size_t>& module, std::int32_t row) {
            if (module) { into.modules.push_back({&modules[*module], row}); }
        };
        Work down{&hc.down.weight, {}}, up{&hc.up.weight, {}};
        part(down, mix.down, 0), part(up, mix.up, 0);
        if (hc.inject) {
            Work inject{&hc.inject->weight, {}};
            part(inject, mix.inject, 0);
            work.push_back(std::move(inject));
        } else {
            part(down, mix.inject, rank_rows);
        }
        work.push_back(std::move(down)), work.push_back(std::move(up));
    };
    std::size_t bytes = 0, routers = 0;
    for (std::size_t layer = 0; layer < layers.size(); ++layer) {
        plan(layers[layer].attn_hc, binding->layers[layer].attn_hc);
        plan(layers[layer].mlp_hc, binding->layers[layer].mlp_hc);
        routers += binding->layers[layer].whole_router || binding->layers[layer].whole_score ? 1U : 0U;
    }
    plan(final_mixer, binding->final_mixer);
    for (const Work& w : work) { bytes += aligned(merged_weight_bytes(*w.weight)); }
    const std::size_t router_bytes = aligned((E + 1) * H * sizeof(std::uint16_t));
    merged_storage_ = DeviceBuffer(bytes + routers * router_bytes);
    auto* at        = static_cast<std::uint8_t*>(merged_storage_.p);
    for (const Work& w : work) {
        const std::size_t own = aligned(merged_weight_bytes(*w.weight));
        *w.weight             = merge_lora(*w.weight, *binding->adapter, w.modules, at);
        at += own;
    }
    // The router's rows and the score's as one [E + 1, H] block, the ones the adapter leaves alone copied.
    for (std::size_t layer = 0; layer < layers.size(); ++layer) {
        const LoraLayer& l = binding->layers[layer];
        if (!l.whole_router && !l.whole_score) { continue; }
        MoeParameters& moe = layers[layer].moe;
        const auto place   = [&](const std::optional<std::size_t>& whole, Tensor& rows, std::size_t first) {
            void* const to = at + first * H * sizeof(std::uint16_t);
            if (whole) {
                const std::vector<float> values = binding->adapter->file().read_f32(binding->adapter->whole_weights()[*whole].tensor);
                std::vector<std::uint16_t> bits(values.size());
                std::transform(values.begin(), values.end(), bits.begin(), bf16_rn);
                CUDA_CHECK(cudaMemcpy(to, bits.data(), bits.size() * sizeof(std::uint16_t), cudaMemcpyHostToDevice));
            } else {
                CUDA_CHECK(cudaMemcpy(to, rows.data, rows.bytes(), cudaMemcpyDeviceToDevice));
            }
            Tensor own = rows;
            own.data   = to;
            rows       = own;
        };
        if (moe.router.dtype != DType::BF16 || !moe.router.is_contiguous() || moe.shared_score.dtype != DType::BF16) { throw std::invalid_argument("--lora: a router in a form Infernix does not replace"); }
        place(l.whole_router, moe.router, 0);
        place(l.whole_score, moe.shared_score, E);
        at += router_bytes;
    }
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
}

void Parameters::prepare_loop() {
    const LoopAdapter* adapter = model.loop();
    const TextConfig& c        = model.config().text;
    if (adapter == nullptr || !c.loops()) { return; }
    const LoopConfig& loop = *c.loop;
    if (layers.size() != loop.stored_layers) {
        throw std::logic_error("--loop-adapter: the text layers are not the stored layers");
    }
    // Each visit runs a copy of its stored layer's operands (views: the weights are not copied).
    std::vector<BlockParameters> stored = std::move(layers);
    layers.clear();
    layers.reserve(loop.visits.size());
    for (const LoopVisit& visit : loop.visits) { layers.push_back(stored.at(visit.layer)); }

    // The FP32 operands the entry and mixers read, one 256-byte aligned region each, in a fixed order.
    const auto W = static_cast<std::int32_t>(c.residual_width());
    struct Region {
        std::uint64_t offset   = 0; // bytes
        std::uint64_t elements = 0;
    };
    std::map<std::string, Region> regions;
    std::vector<std::string> order;
    std::uint64_t size = 0;
    const auto add = [&](const std::string& name) {
        const std::uint64_t elements = adapter->file->tensors().at(name).elements();
        regions[name]                = {size, elements};
        order.push_back(name);
        size += (elements * 4 + 255) / 256 * 256;
    };
    for (const std::string& name : adapter->tensor_names()) { add(name); }
    loop_storage_ = DeviceBuffer(size); // LoopAdapter::device_bytes()
    for (const std::string& name : order) {
        const std::vector<float> values = adapter->operand(name);
        loop_storage_.copy_from_host(values.data(), values.size() * sizeof(float), regions.at(name).offset);
    }
    auto* base = static_cast<std::uint8_t*>(loop_storage_.p);
    // A view of a region from element `first`: [d0] or [d0, d1].
    const auto view = [&](const std::string& name, std::int32_t d0, std::int32_t d1 = 0, std::uint64_t first = 0) {
        void* data = base + regions.at(name).offset + first * sizeof(float);
        return d1 != 0 ? Tensor(data, DType::FP32, {d0, d1}) : Tensor(data, DType::FP32, {d0});
    };
    const auto gate = [&](const std::string& base_name, const std::string& pass_name, const std::string& rem_name,
                          std::uint32_t pass) {
        return ops::LoopGateRow{view(base_name, W),
                                view(pass_name, W, 0, static_cast<std::uint64_t>(loop.pass_slot(pass)) * W),
                                view(rem_name, W, 0, static_cast<std::uint64_t>(loop.remaining_slot(pass)) * W)};
    };
    const auto e = [](const char* leaf) { return LoopAdapter::entry_name(leaf); };
    const auto re = static_cast<std::int32_t>(loop.entry_rank), rm = static_cast<std::int32_t>(loop.mixer_rank);
    LoopParameters out;
    out.form = ops::LoopStackForm{
        .streams     = static_cast<std::int32_t>(c.hc.streams),
        .entry_scale = loop.entry_rms_match ? ops::LoopEntryScale::RmsMatch : ops::LoopEntryScale::ReferenceRms,
        .delta_scale = loop.delta_rms_match ? ops::LoopDeltaScale::RmsMatch : ops::LoopDeltaScale::Raw};
    // A visit's low-rank updates: the reference's lora(layer, gates) on a later pass's core visit (gated by the pass's
    // rows where the update has tables), lora(layer, None) on a coda visit (its scale alone).
    const auto low_rank = [&](std::uint32_t layer, std::uint32_t pass, bool gated) {
        std::optional<LowRankUpdates> updates;
        const auto site = [&](LoopSite which, std::optional<LowRankUpdate>& into) {
            const LoopUpdateTensors* u = adapter->update(layer, which);
            if (u == nullptr) { return; }
            const auto r = static_cast<std::int32_t>(loop.lowrank_rank);
            LowRankUpdate update{.down = view(u->down, static_cast<std::int32_t>(u->inputs), r),
                               .up   = view(u->up, r, static_cast<std::int32_t>(u->outputs)),
                               .gate = ops::LowRankGate{.scale = adapter->lowrank_scale}};
            if (gated && !u->pass.empty()) {
                update.gate.pass      = view(u->pass, r, 0, static_cast<std::uint64_t>(loop.pass_slot(pass)) * r);
                update.gate.remaining = view(u->remaining, r, 0, static_cast<std::uint64_t>(loop.remaining_slot(pass)) * r);
            }
            if (!updates) { updates.emplace(); }
            into = update;
        };
        LowRankUpdates scratch;
        site(LoopSite::GdnQkv, scratch.gdn_qkv);
        site(LoopSite::GdnZ, scratch.gdn_z);
        site(LoopSite::GdnA, scratch.gdn_a);
        site(LoopSite::GdnB, scratch.gdn_b);
        site(LoopSite::GdnOut, scratch.gdn_out);
        site(LoopSite::Query, scratch.query);
        site(LoopSite::Key, scratch.key);
        site(LoopSite::Value, scratch.value);
        site(LoopSite::Output, scratch.output);
        site(LoopSite::Router, scratch.router);
        site(LoopSite::SharedGate, scratch.shared_gate);
        site(LoopSite::SharedUp, scratch.shared_up);
        site(LoopSite::SharedDown, scratch.shared_down);
        if (scratch.query) {
            // q_proj's update: operand() stored its up as the query parent's rows [R, QW], then the gate parent's.
            const std::int32_t QW = scratch.query->up.ne[1] / 2, r = scratch.query->up.ne[0];
            const Tensor whole    = scratch.query->up;
            scratch.query->up     = Tensor(whole.data, DType::FP32, {r, QW});
            scratch.query_gate    = scratch.query;
            scratch.query_gate->up =
                Tensor(static_cast<std::uint8_t*>(whole.data) + static_cast<std::size_t>(r) * QW * sizeof(float),
                       DType::FP32, {r, QW});
        }
        if (updates) { updates = std::move(scratch); }
        return updates;
    };
    out.visits.resize(loop.visits.size());
    for (std::size_t v = 0; v < loop.visits.size(); ++v) {
        const auto [layer, pass] = loop.visits[v];
        const bool core          = layer >= loop.core_begin && layer < loop.core_end;
        if (!core) {
            if (layer >= loop.core_end && layer < loop.coda_end) { out.visits[v].updates = low_rank(layer, 0, false); }
            continue;
        }
        LoopVisitParameters& step = out.visits[v];
        if (pass != 0) { step.updates = low_rank(layer, pass, true); }
        if (pass == 0) {
            step.anchor = layer == loop.core_begin;
            continue;
        }
        if (layer == loop.core_begin) {
            step.entry = LoopStackEntryParameters{view(e("norm_s.weight"), W),
                                                  view(e("norm_a.weight"), W),
                                                  view(e("entry_a"), 2 * W, re),
                                                  view(e("entry_b"), re, W),
                                                  gate(e("g_state_base"), e("g_state_pass"), e("g_state_rem"), pass),
                                                  gate(e("g_mix_base"), e("g_mix_pass"), e("g_mix_rem"), pass)};
        }
        if (loop.has_mixer(layer)) {
            const auto m = [&](const char* leaf) { return adapter->mixer_name(layer, leaf); };
            step.mixer   = LoopStackMixerParameters{ops::LoopMixDown{view(m("norm.weight"), W), view(m("mix_a"), W, rm)},
                                                    view(m("mix_b"), rm, W),
                                                    gate(m("delta_kappa"), m("dkappa_pass"), m("dkappa_rem"), pass),
                                                    gate(m("gamma"), m("gamma_pass"), m("gamma_rem"), pass)};
        }
    }
    // A shared expert bank's layer whose shared expert takes updates (LoopAdapter::shared_split_layers): its adapted
    // visits run the record as dense W4A16 projections, gate and up as planes of their own (each update adds to its
    // own matrix's output before SiLU(gate) * up), down read in place in the record.
    if (!adapter->shared_split_layers.empty()) {
        const std::uint32_t I = c.moe.shared_intermediate, H = c.hidden_size;
        const std::uint64_t plane = rg16_matrix_bytes(I, H), stride = (plane + 255) / 256 * 256;
        if (adapter->shared_split_bytes != adapter->shared_split_layers.size() * 2 * stride) {
            throw std::logic_error("--loop-adapter: the shared expert's split planes were counted for another shape");
        }
        loop_shared_ = DeviceBuffer(adapter->shared_split_bytes);
        auto* planes = static_cast<std::uint8_t*>(loop_shared_.p);
        std::vector<std::uint8_t> record(2 * plane), gate_plane(plane), up_plane(plane);
        std::map<std::uint32_t, std::array<const void*, 2>> split; // stored layer -> its gate and up planes
        for (std::size_t i = 0; i < adapter->shared_split_layers.size(); ++i) {
            const std::uint32_t layer = adapter->shared_split_layers[i];
            const ExpertBank* bank    = stored.at(layer).moe.shared_bank;
            if (bank == nullptr || bank->planes.experts != 1 || bank->planes.intermediate != I ||
                bank->planes.hidden != H || bank->planes.gate_up_bytes != 2 * plane || bank->planes.multipliers == nullptr) {
                throw std::logic_error("--loop-adapter: a shared expert bank's layer has no record of the shared shape");
            }
            if (cudaMemcpy(record.data(), bank->planes.device_records, record.size(), cudaMemcpyDeviceToHost) !=
                cudaSuccess) {
                throw std::runtime_error("--loop-adapter: reading a shared expert record failed");
            }
            split_rg16_gate_up(record, I, H, gate_plane, up_plane);
            std::uint8_t* gate_at = planes + 2 * i * stride;
            loop_shared_.copy_from_host(gate_plane.data(), plane, 2 * i * stride);
            loop_shared_.copy_from_host(up_plane.data(), plane, (2 * i + 1) * stride);
            split[layer] = {gate_at, gate_at + stride};
        }
        const auto rg16 = [](const void* units, std::uint32_t rows, std::uint32_t k, float multiplier) {
            LinearParameters p;
            p.weight.qtype             = QType::NVFP4_MUL;
            p.weight.layout            = QuantLayout::Rg16;
            p.weight.n                 = static_cast<std::int32_t>(rows);
            p.weight.k                 = static_cast<std::int32_t>(k);
            p.weight.qdata             = units;
            p.weight.payload           = units;
            p.weight.payload_bytes     = rg16_matrix_bytes(rows, k);
            p.weight.weight_multiplier = multiplier;
            return p;
        };
        for (std::size_t v = 0; v < loop.visits.size(); ++v) {
            const std::optional<LowRankUpdates>& updates = out.visits[v].updates;
            MoeParameters& moe = layers[v].moe;
            if (!updates || !updates->shared() || moe.shared_bank == nullptr) { continue; }
            const auto found = split.find(loop.visits[v].layer);
            if (found == split.end()) {
                throw std::logic_error("--loop-adapter: a visit updates a shared expert whose layer was not split");
            }
            const float* multipliers = moe.shared_bank->planes.multipliers; // gate, up, down
            const auto* record = reinterpret_cast<const std::uint8_t*>(moe.shared_bank->planes.device_records);
            moe.shared_gate_up = rg16(found->second[0], I, H, multipliers[0]);
            moe.shared_up      = rg16(found->second[1], I, H, multipliers[1]);
            moe.shared_down    = rg16(record + 2 * plane, H, I, multipliers[2]);
            moe.shared_bank    = nullptr;
            moe.shared_bank_lora = moe.always_shared_bank_lora = {}; // MoeParameters::lora has them
        }
    }
    this->loop = std::move(out);
}

Parameters::~Parameters() = default;

} // namespace infernix::models::qwen4::execution
