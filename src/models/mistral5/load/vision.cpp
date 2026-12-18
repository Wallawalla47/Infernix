#include "models/mistral5/load/vision.h"

#include "core/weight_view.h"
#include "models/mistral5/load/projection.h"

#include <string>
#include <unordered_set>

namespace infernix::models::mistral5 {

VisionBinding bind_vision(artifact::Binder& binder, const TextConfig& text, bool offload) {
    using artifact::ArtifactError;
    const auto& reader = binder.reader();
    const auto& components = reader.directory().components;
    if (!components.contains("vision")) { throw ArtifactError("Mistral 5 vision needs the vision component"); }
    VisionBinding out;
    out.config = parse_vision_config(components.at("vision").config);
    const auto& cfg = out.config;
    if (text.hidden != 3072 || cfg.layers != kPixtralLayers || cfg.hidden != 2048 || cfg.heads != 16 ||
        cfg.intermediate != 6144 || cfg.patch != 14 || cfg.merge != 2 || cfg.rope_theta != 10000 ||
        cfg.max_image_size != 1540 || cfg.channels != 3) {
        throw ArtifactError("unsupported Mistral 5 Pixtral dimensions or frequencies");
    }
    out.offload = offload;
    // The fork takes this one epsilon from the *text* model.
    out.projector_eps = text.norm_eps;
    const auto residency = offload ? artifact::Residency::HostPinned : artifact::Residency::Device;
    std::unordered_set<std::size_t> seen;
    const auto parent = [&](std::initializer_list<Member> names, std::uint64_t k, const std::string& input) {
        artifact::ObjectHandle handle;
        std::uint64_t rows = 0, cursor = 0;
        for (const auto& m : names) {
            if (k && !binder.use(m.name, input).activation_policy) {
                throw ArtifactError(m.name + ": missing vision activation policy");
            }
            const auto shape = k ? artifact::Shape{m.rows, k} : artifact::Shape{m.rows};
            const auto ref = binder.parameter(m.name, shape, residency, QType::BF16);
            for (const auto& part : ref.binding.parts) {
                if (!cursor) { handle = part.object; }
                if (part.object != handle || part.begin != cursor) {
                    throw ArtifactError(m.name + ": incorrect Pixtral parent order");
                }
                cursor = part.end;
            }
            rows += m.rows;
        }
        const auto& g = reader.geometry(handle);
        const auto expected = k ? artifact::Shape{rows, k} : artifact::Shape{rows};
        if (g.layout != QuantLayout::Contiguous || g.shape != expected || g.elements != cursor ||
            g.bytes != 2 * cursor || !seen.emplace(handle.index).second) {
            throw ArtifactError(names.begin()->name + ": incompatible Pixtral parent");
        }
        out.bytes += g.bytes;
        return handle;
    };
    const auto norm = [&](const std::string& name) { return parent({{name, 2048}}, 0, {}); };
    out.patch = parent({{"vision/patch_embedding", 2048}}, 588, "vision/patches");
    out.pre_norm = norm("vision/pre_norm");
    for (int i = 0; i < kPixtralLayers; ++i) {
        auto& layer = out.layers[i];
        const auto p = "vision/layers/" + std::to_string(i) + "/";
        layer.attention_norm = norm(p + "attention_norm");
        layer.qkv = parent({{p + "attention/query", 2048}, {p + "attention/key", 2048},
                            {p + "attention/value", 2048}}, 2048, p + "attention_input");
        layer.output = parent({{p + "attention/output", 2048}}, 2048, p + "attended");
        layer.ffn_norm = norm(p + "ffn_norm");
        layer.gate_up = parent({{p + "ffn/gate", 6144}, {p + "ffn/up", 6144}}, 2048, p + "ffn_input");
        layer.down = parent({{p + "ffn/down", 2048}}, 6144, p + "activated");
    }
    out.merge_norm = norm("vision/merger/norm");
    out.merge = parent({{"vision/merger/projection", 2048}}, 8192, "vision/merged");
    out.adapter_in = parent({{"vision/adapter/in", 3072}}, 2048, "vision/merger_output");
    out.adapter_out = parent({{"vision/adapter/out", 3072}}, 3072, "vision/adapter/activated");
    return out;
}

VisionTower load_vision(const VisionBinding& b, const artifact::MaterializedArtifact& backing) {
    const auto view = [&](artifact::ObjectHandle handle) {
        const auto& p = b.offload ? backing.pinned_parent(handle) : backing.device_parent(handle);
        return WeightView{p.geometry.shape, {{&p, 0, p.geometry.elements}}};
    };
    const auto matrix = [&](auto handle) { return native_weight(view(handle)); };
    const auto norm = [&](auto handle) { return weight_tensor(view(handle), {2048}); };
    VisionTower out;
    out.config = b.config;
    out.offload = b.offload;
    out.projector_eps = b.projector_eps;
    out.bytes = b.bytes;
    out.patch = matrix(b.patch);
    out.pre_norm = norm(b.pre_norm);
    for (int i = 0; i < kPixtralLayers; ++i) {
        const auto& l = b.layers[i];
        out.layers[i] = {norm(l.attention_norm), matrix(l.qkv), matrix(l.output),
                         norm(l.ffn_norm), matrix(l.gate_up), matrix(l.down)};
    }
    out.merge_norm = norm(b.merge_norm);
    out.merge = matrix(b.merge);
    out.adapter_in = matrix(b.adapter_in);
    out.adapter_out = matrix(b.adapter_out);
    return out;
}

} // namespace infernix::models::mistral5
