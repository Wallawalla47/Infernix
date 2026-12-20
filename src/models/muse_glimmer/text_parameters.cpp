#include "models/muse_glimmer/text_parameters.h"

#include "artifact/formats.h"
#include "artifact/layouts.h"
#include "models/muse_glimmer/config.h"

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <set>
#include <string>
#include <string_view>
#include <utility>

namespace infernix::models::muse_glimmer {
namespace {

using artifact::ArtifactError;
using artifact::Binding;
using artifact::ObjectHandle;
using artifact::ParameterReference;
using artifact::Shape;

constexpr std::uint64_t kHidden = kTargetHiddenSize;
constexpr std::uint64_t kQuery = std::uint64_t{kTargetQueryHeads} * kTargetHeadDim;
constexpr std::uint64_t kKv = std::uint64_t{kTargetKvHeads} * kTargetHeadDim;
constexpr std::uint64_t kQkvg = 2 * kQuery + 2 * kKv;
constexpr std::uint64_t kFfn = kTargetIntermediate;

class Inspection {
public:
    Inspection(const artifact::Directory& directory, bool nvfp4) : directory_(directory), nvfp4_(nvfp4) {}

    ParameterReference direct(std::string name, Shape shape, std::string_view input = {}) {
        const auto& binding = find_binding(name);
        if (!binding.whole_object) { throw ArtifactError(name + ": expected a whole object"); }
        const auto& part = binding.parts.front();
        own(part.object, name);
        const auto layout = name == "text/token_embedding" || name == "text/output_head"
                                ? QuantLayout::Rg16
                                : QuantLayout::BlockScaleK16M128x4;
        check_parent(part.object, shape, name, layout);
        check_part(binding, part.object, 0, weight_element_count(shape), name);
        return finish(std::move(name), std::move(shape), binding, input);
    }

    ParameterReference rows(std::string name, std::uint64_t count, std::uint64_t first,
                            std::uint64_t parent_rows, ObjectHandle& parent, std::string_view input) {
        const auto& binding = find_binding(name);
        if (binding.whole_object) { throw ArtifactError(name + ": expected a packed row view"); }
        const ObjectHandle actual = binding.parts.front().object;
        if (!first) {
            own(actual, name);
            check_parent(actual, {parent_rows, kHidden}, name, QuantLayout::BlockScaleK16M128x4);
            parent = actual;
        }
        check_part(binding, parent, first * kHidden, (first + count) * kHidden, name);
        return finish(std::move(name), {count, kHidden}, binding, input);
    }

    TextResources resources() {
        const auto& declared = directory_.component("text").resources;
        if (declared.size() != 4) { throw ArtifactError("Muse Glimmer text requires exactly four resources"); }
        const auto locate = [&](std::string_view role) {
            const auto it = declared.find(role);
            if (it == declared.end()) { throw ArtifactError("text: missing " + std::string(role)); }
            const auto* object = std::get_if<artifact::ResourceObject>(&directory_.object(it->second));
            if (!object || object->encoding != artifact::kRawBytesEncoding || !object->bytes) {
                throw ArtifactError("text: expected nonempty raw resource " + std::string(role));
            }
            own(it->second, role);
            return it->second;
        };
        return {
            locate("tokenizer.json"),
            locate("tokenizer_config.json"),
            locate("chat_template.jinja"),
            locate("generation_config.json"),
        };
    }

    void check_extras() const {
        // A vision component's and a drafter's are checked by their own binders (vision/parameters.cpp,
        // execution/dflash2_parameters.cpp), the drafter's Use of the head too.
        const auto ours     = [](std::string_view name) { return !name.starts_with("vision/") && !name.starts_with("dflash2/"); };
        const auto bindings = std::ranges::count_if(directory_.bindings, [&](const auto& b) { return ours(b.first); });
        const auto uses     = std::ranges::count_if(directory_.uses, [&](const auto& u) { return ours(u.first.first) && ours(u.first.second); });
        if (parameter_count_ != static_cast<std::size_t>(bindings) || use_count_ != static_cast<std::size_t>(uses) ||
            (directory_.components.size() == 1 && owned_.size() != directory_.objects.size())) {
            throw ArtifactError("Muse Glimmer text has unexpected bindings, Uses, or physical objects");
        }
    }

private:
    const artifact::Directory& directory_;
    bool nvfp4_;
    std::set<std::size_t> owned_;
    std::size_t parameter_count_ = 0;
    std::size_t use_count_ = 0;

    const Binding& find_binding(std::string_view name) const {
        const auto it = directory_.bindings.find(name);
        if (it == directory_.bindings.end()) { throw ArtifactError("missing Muse Glimmer parameter " + std::string(name)); }
        if (it->second.parts.size() != 1) {
            throw ArtifactError(std::string(name) + ": expected exactly one physical region");
        }
        return it->second;
    }

    void own(ObjectHandle object, std::string_view name) {
        if (!owned_.insert(object.index).second) {
            throw ArtifactError(std::string(name) + ": an independent object aliases another parameter or resource");
        }
    }

    void check_parent(ObjectHandle handle, const Shape& shape, std::string_view name,
                      QuantLayout packed_layout) const {
        const auto& object = directory_.tensor(handle);
        const bool packed = nvfp4_ && shape.size() == 2;
        const auto format = packed ? QType::NVFP4_MUL : QType::BF16;
        const auto layout = packed ? packed_layout : QuantLayout::Contiguous;
        if (object.shape != shape || object.format != artifact::format_name(format) ||
            object.layout != artifact::layout_name(layout)) {
            throw ArtifactError(std::string(name) + ": expected " +
                                std::string(artifact::layout_name(layout)) + " " +
                                (packed ? "NVFP4 multiplier" : "BF16") + " at the declared parent shape");
        }
        // The native layout also enforces byte size and object alignment.
        (void)artifact::describe_tensor(object);
    }

    static void check_part(const Binding& binding, ObjectHandle handle, std::uint64_t first,
                           std::uint64_t end, std::string_view name) {
        const auto& part = binding.parts.front();
        if (part.object != handle || part.begin != first || part.end != end ||
            binding.elements != end - first) {
            throw ArtifactError(std::string(name) + ": wrong parent or flattened row coverage");
        }
    }

    ParameterReference finish(std::string name, Shape shape, const Binding& binding, std::string_view input) {
        if (!input.empty()) {
            const auto it = directory_.uses.find({name, std::string(input)});
            const bool a4 = nvfp4_ && (input.ends_with("/mlp_input") || input.ends_with("/mlp_activated"));
            const auto policy = a4 ? artifact::ActivationPolicy::AllowA4 : artifact::ActivationPolicy::A16Only;
            if (it == directory_.uses.end() || it->second.activation_policy != policy ||
                it->second.auxiliaries.size() != (a4 ? 1U : 0U)) {
                throw ArtifactError(name + "@" + std::string(input) +
                                    (a4 ? ": expected calibrated static W4A4 Use" : ": expected plain A16Only Use"));
            }
            if (a4) {
                const auto aux = it->second.auxiliaries.find("activation_input_scale");
                if (aux == it->second.auxiliaries.end() || !aux->second.whole_object ||
                    aux->second.parts.size() != 1) {
                    throw ArtifactError(name + ": ModelOpt calibration must be a standalone FP32 scalar");
                }
                const auto id = aux->second.parts.front().object;
                const auto& scalar = directory_.tensor(id);
                own(id, name);
                check_part(aux->second, id, 0, 1, name);
                if (!scalar.shape.empty() || scalar.format != "fp32" || scalar.layout != "contiguous_le_v1") {
                    throw ArtifactError(name + ": invalid activation_input_scale representation");
                }
                (void)artifact::describe_tensor(scalar);
            }
            ++use_count_;
        }
        ++parameter_count_;
        return {std::move(name), std::move(shape), binding, artifact::Residency::Device};
    }
};

TextParameters inspect(const artifact::Directory& directory, bool nvfp4) {
    if (!holds_target_components(directory) ||
        directory.component("text").target || directory.component("text").proposal) {
        throw ArtifactError("a Muse Glimmer 1.5 artifact holds a text component and at most a vision and a dflash2 one");
    }
    Inspection in(directory, nvfp4);
    TextParameters out;
    out.token_embedding = in.direct("text/token_embedding", {kTargetVocabSize, kHidden});
    out.final_norm = in.direct("text/final_norm", {kHidden});
    out.output_head = in.direct("text/output_head", {kTargetVocabSize, kHidden}, "text/final_hidden");
    for (std::uint32_t i = 0; i < kTargetLayers; ++i) {
        const std::string p = "text/layers/" + std::to_string(i) + "/";
        const std::string ai = p + "attention_input", fi = p + "mlp_input";
        auto& l = out.layers[i];
        l.attention_norm = in.direct(p + "attention_norm", {kHidden});
        l.post_attention_norm = in.direct(p + "post_attention_norm", {kHidden});
        l.mlp_norm = in.direct(p + "mlp_norm", {kHidden});
        l.post_mlp_norm = in.direct(p + "post_mlp_norm", {kHidden});
        ObjectHandle qkvg, gate_up;
        l.query = in.rows(p + "attention/query", kQuery, 0, kQkvg, qkvg, ai);
        l.key = in.rows(p + "attention/key", kKv, kQuery, kQkvg, qkvg, ai);
        l.value = in.rows(p + "attention/value", kKv, kQuery + kKv, kQkvg, qkvg, ai);
        l.attention_gate = in.rows(p + "attention/gate", kQuery, kQuery + 2 * kKv, kQkvg, qkvg, ai);
        l.attention_output = in.direct(p + "attention/output", {kHidden, kQuery}, p + "attention_context");
        l.mlp_gate = in.rows(p + "mlp/gate", kFfn, 0, 2 * kFfn, gate_up, fi);
        l.mlp_up = in.rows(p + "mlp/up", kFfn, kFfn, 2 * kFfn, gate_up, fi);
        l.mlp_down = in.direct(p + "mlp/down", {kHidden, kFfn}, p + "mlp_activated");
    }
    out.resources = in.resources();
    in.check_extras();
    return out;
}

TextBindings bind_text(artifact::Binder& binder, bool nvfp4, artifact::Residency embedding) {
    const auto& directory = binder.reader().directory();
    auto config = parse_text_config(directory);
    if (config.weight_precision != (nvfp4 ? WeightPrecision::Nvfp4ModelOpt : WeightPrecision::Bf16)) {
        throw ArtifactError("Muse Glimmer artifact precision does not match the requested bind");
    }
    TextBindings out{std::move(config), inspect(directory, nvfp4)};
    out.parameters.token_embedding.residency = embedding;
    const std::size_t embedded               = out.parameters.token_embedding.binding.parts.front().object.index;
    // Structural inspection only returns handles. The runtime frontend consumes
    // the original bytes, so retain these objects in the host materialization.
    const auto& resources = out.parameters.resources;
    (void)binder.host_object(resources.tokenizer);
    (void)binder.host_object(resources.tokenizer_config);
    (void)binder.host_object(resources.generation_config);
    (void)binder.host_object(resources.chat_template);
    if (nvfp4) {
        const auto scale = [&](const std::string& name, const std::string& input) {
            const auto& use = binder.use(name, input);
            const float s = binder.values(use.auxiliaries.at("activation_input_scale"), QType::FP32).scalar_f32();
            if (!std::isfinite(s) || s <= 0.F || !std::isfinite(1.F / s)) {
                throw ArtifactError(name + ": invalid ModelOpt activation input scale");
            }
            return s;
        };
        for (std::uint32_t i = 0; i < kTargetLayers; ++i) {
            const auto p = "text/layers/" + std::to_string(i) + "/";
            const float gate = scale(p + "mlp/gate", p + "mlp_input");
            const float up = scale(p + "mlp/up", p + "mlp_input");
            if (std::bit_cast<std::uint32_t>(gate) != std::bit_cast<std::uint32_t>(up)) {
                throw ArtifactError(p + "packed gate/up cannot share two different calibration words");
            }
            out.mlp_calibration[i] = {gate, scale(p + "mlp/down", p + "mlp_activated")};
        }
    }
    // Each physical parent is unique to this component and all its storage is consumed by
    // the validated logical views; grouped parents register once through the native Binder.
    std::set<std::size_t> objects;
    for (const auto& [name, binding] : directory.bindings) {
        if (name.starts_with("vision/") || name.starts_with("dflash2/")) { continue; }
        for (const auto& part : binding.parts) { objects.insert(part.object.index); }
    }
    for (const std::size_t i : objects) {
        if (const auto* tensor = std::get_if<artifact::TensorObject>(&directory.objects[i]);
            tensor && tensor->format != "fp32") {
            if (i == embedded && embedding == artifact::Residency::HostPinned) {
                binder.require_pinned(ObjectHandle{i});
            } else {
                binder.require_device(ObjectHandle{i});
            }
        }
    }
    return out;
}

} // namespace

TextParameters inspect_bf16_text_parameters(const artifact::Directory& directory) { return inspect(directory, false); }

TextParameters inspect_nvfp4_text_parameters(const artifact::Directory& directory) { return inspect(directory, true); }

TextBindings bind_bf16_text(artifact::Binder& binder) { return bind_text(binder, false, artifact::Residency::Device); }

TextBindings bind_nvfp4_text(artifact::Binder& binder, artifact::Residency embedding) {
    return bind_text(binder, true, embedding);
}

} // namespace infernix::models::muse_glimmer
