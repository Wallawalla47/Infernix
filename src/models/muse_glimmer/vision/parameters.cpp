#include "models/muse_glimmer/vision/parameters.h"

#include "artifact/formats.h"
#include "artifact/layouts.h"
#include "models/muse_glimmer/config.h"
#include "models/muse_glimmer/vision/media_preparation.h"

#include <algorithm>
#include <array>
#include <set>
#include <string>
#include <string_view>
#include <utility>

namespace infernix::models::muse_glimmer::vision {
namespace {

using artifact::ArtifactError;
using artifact::Json;
using artifact::ObjectHandle;
using artifact::ParameterReference;
using artifact::Shape;

constexpr std::string_view kArchitecture = "MuseGlimmerForConditionalGeneration";
constexpr std::string_view kRevision = kNvfp4Revision; // the tower's own, beside 8-bit text too
constexpr std::string_view kPrecision = "modelopt_mixed_nvfp4_mxfp8";
constexpr std::uint64_t kHidden = 1536, kFf = 8960, kAdapter = 4096, kOut = 6656;
constexpr std::uint64_t kPositions = 1024, kPosEdge = 32, kHeads = 16;
constexpr auto kBf = QType::BF16;
constexpr auto kFp8 = QType::FP8_E4M3FN_G32_E8M0;
constexpr auto kNv = QType::NVFP4_MUL;

bool full_attention(std::size_t layer) noexcept { return layer % 4 == 3 || layer == 49; }

[[noreturn]] void invalid(std::string_view detail) {
    throw ArtifactError("Muse Glimmer 1.5 vision: " + std::string(detail));
}

const Json& require_field(const Json& config, std::string_view key) {
    if (!config.is_object()) { invalid("config must be an object"); }
    const auto field = config.find(std::string(key));
    if (field == config.end()) { invalid("config missing " + std::string(key)); }
    return *field;
}

Json target_config(bool nvfp4) {
    return {{"architectures", Json::array({kArchitecture})},
        {"model_type", "muse_glimmer_text"}, {"schema_version", 1},
        {"source_revision", nvfp4 ? kNvfp4Revision : kBf16Revision},
        {"weight_precision", nvfp4 ? "nvfp4_modelopt" : "q8_g128_fp16"}, {"hidden_size", kOut}};
}

void validate_config(const artifact::Directory& d) {
    if (d.companion || !d.components.contains("text") || !d.components.contains("vision")) {
        invalid("expected a text artifact with its vision component");
    }
    const auto& c = d.component("vision");
    if (c.target != "text" || c.proposal) { invalid("expected a vision component targeting text"); }
    const Json target = target_config(require_field(d.component("text").config, "weight_precision") == "nvfp4_modelopt");
    for (const auto& [key, expected] : target.items()) {
        if (require_field(d.component("text").config, key) != expected) { invalid("the text component differs at " + key); }
    }
    const auto& cfg = c.config;
    if (require_field(cfg, "target_config") != target) { invalid("declared text target differs from the release"); }
    for (const auto& [key, wanted] : std::array{
            std::pair{"model_type", std::string_view("muse_glimmer_vision")},
            std::pair{"source_revision", kRevision}, std::pair{"weight_precision", kPrecision},
            std::pair{"hidden_act", std::string_view("gelu")},
            std::pair{"projector_hidden_act", std::string_view("gelu")}}) {
        const auto& field = require_field(cfg, key);
        if (!field.is_string() || std::string_view(field.get_ref<const std::string&>()) != wanted) {
            invalid(std::string(key) + " differs from the release");
        }
    }
    for (const auto& [key, wanted] : std::array{
            std::pair{"schema_version", std::uint64_t(1)},
            std::pair{"hidden_size", kHidden}, std::pair{"intermediate_size", kFf},
            std::pair{"num_attention_heads", kHeads}, std::pair{"max_position_embeddings", kPositions},
            std::pair{"pos_emb_height", kPosEdge}, std::pair{"pos_emb_width", kPosEdge},
            std::pair{"num_hidden_layers", std::uint64_t(kTowerLayers)},
            std::pair{"patch_size", std::uint64_t(kPatchEdge)},
            std::pair{"patch_temporal", std::uint64_t(kTemporalPatch)},
            std::pair{"merge_size", std::uint64_t(kMerge)},
            std::pair{"video_compression_ratio", std::uint64_t(kVideoPoolEdge * kVideoPoolEdge)},
            std::pair{"image_token_id", std::uint64_t(kImagePatch)}, std::pair{"video_token_id", std::uint64_t(kVideoPatch)},
            std::pair{"projector_hidden_size", kAdapter}, std::pair{"out_hidden_size", kHidden * kMerge * kMerge}}) {
        if (artifact::require_u64(require_field(cfg, key), key) != wanted) {
            invalid(std::string(key) + " differs from the release");
        }
    }
    if (require_field(cfg, "use_ij_pos_encoding") != true || require_field(cfg, "layer_norm_eps") != 1e-5 ||
            require_field(cfg, "architectures") != Json::array({kArchitecture}) ||
            require_field(cfg, "rope_parameters") != Json{{"rope_theta", 10000.0}, {"rope_type", "default"}}) {
        invalid("vision position, normalization or architecture differs from the release");
    }
    const auto& kinds = require_field(cfg, "layer_types");
    if (!kinds.is_array() || kinds.size() != kTowerLayers) { invalid("wrong layer attention schedule"); }
    for (std::size_t i = 0; i < kTowerLayers; ++i) {
        if (kinds[i] != (full_attention(i) ? "full_attention" : "window_attention")) {
            invalid("wrong attention kind at vision layer " + std::to_string(i));
        }
    }
}

QuantLayout layout(QType format) {
    if (format == kFp8) { return QuantLayout::G32ScaleRows16; }
    if (format == kNv) { return QuantLayout::BlockScaleK16M128x4; }
    return QuantLayout::Contiguous;
}

class Inspect {
public:
    explicit Inspect(const artifact::Directory& d) : d_(d) {}

    ParameterReference whole(std::string name, Shape shape, QType format = kBf, std::string_view input = {}) {
        const auto& binding = locate(name);
        if (!binding.whole_object) { invalid(name + " must bind one whole object"); }
        const auto handle = binding.parts.front().object;
        own(handle, name);
        parent(handle, shape, format, name);
        return view(std::move(name), std::move(shape), binding, handle, 0, format, input);
    }

    ParameterReference qkv(std::string name, std::uint64_t row, ObjectHandle& handle, bool bias,
                           std::string_view input) {
        const auto& binding = locate(name);
        if (binding.whole_object) { invalid(name + " must bind one QKV slice"); }
        const auto format = bias ? kBf : kFp8;
        if (row == 0) {
            handle = binding.parts.front().object;
            own(handle, name);
            parent(handle, bias ? Shape{3 * kHidden} : Shape{3 * kHidden, kHidden}, format, name);
        }
        return view(std::move(name), bias ? Shape{kHidden} : Shape{kHidden, kHidden}, binding, handle,
                    row * (bias ? 1 : kHidden), format, input);
    }

    ObjectHandle resource() {
        const auto& roles = d_.component("vision").resources;
        const auto it = roles.find("processor_config.json");
        if (roles.size() != 1 || it == roles.end()) { invalid("expected exactly one processor_config.json resource"); }
        const auto* object = std::get_if<artifact::ResourceObject>(&d_.object(it->second));
        if (!object || object->encoding != artifact::kRawBytesEncoding || !object->bytes) {
            invalid("processor_config.json must be a nonempty raw resource");
        }
        own(it->second, "processor_config.json");
        return it->second;
    }

    void complete() const {
        const auto ours = [](std::string_view name) { return name.starts_with("vision/"); };
        const auto bindings = std::ranges::count_if(d_.bindings, [&](const auto& b) { return ours(b.first); });
        const auto uses     = std::ranges::count_if(d_.uses, [&](const auto& u) { return ours(u.first.first); });
        if (bindings_ != static_cast<std::size_t>(bindings) || uses_ != static_cast<std::size_t>(uses)) {
            invalid("unexpected bindings or Uses");
        }
    }

private:
    const artifact::Directory& d_;
    std::set<std::size_t> objects_;
    std::size_t bindings_ = 0, uses_ = 0;

    const artifact::Binding& locate(std::string_view name) const {
        const auto it = d_.bindings.find(name);
        if (it == d_.bindings.end() || it->second.parts.size() != 1) {
            invalid(std::string(name) + " must bind one physical region");
        }
        return it->second;
    }

    void own(ObjectHandle handle, std::string_view name) {
        if (!objects_.insert(handle.index).second) { invalid(std::string(name) + " aliases another parent"); }
    }

    void parent(ObjectHandle handle, const Shape& shape, QType format, std::string_view name) const {
        const auto& tensor = d_.tensor(handle);
        if (tensor.shape != shape || tensor.layout != artifact::layout_name(layout(format)) ||
                tensor.format != artifact::format_name(format)) {
            invalid(std::string(name) + " has wrong parent shape, format or scale layout");
        }
        (void)artifact::describe_tensor(tensor);
    }

    ParameterReference view(std::string name, Shape shape, const artifact::Binding& bind, ObjectHandle handle,
                            std::uint64_t begin, QType format, std::string_view input) {
        const auto n = weight_element_count(shape);
        const auto& p = bind.parts.front();
        if (p.object != handle || p.begin != begin || p.end != begin + n || bind.elements != n) {
            invalid(name + " has wrong packed row coverage or parent alias");
        }
        if (!input.empty()) {
            const auto use = d_.uses.find({name, std::string(input)});
            if (use == d_.uses.end() || !use->second.auxiliaries.empty() ||
                    (use->second.activation_policy != artifact::ActivationPolicy::A16Only &&
                     (format != kBf || use->second.activation_policy.has_value()))) {
                invalid(name + " requires an uncalibrated A16 Use at " + std::string(input));
            }
            ++uses_;
        }
        ++bindings_;
        return {std::move(name), std::move(shape), bind, artifact::Residency::Device};
    }
};

} // namespace

Parameters inspect_parameters(const artifact::Directory& directory) {
    validate_config(directory);
    Inspect in(directory);
    Parameters out;
    out.patch_embedding = in.whole("vision/patch_embedding/weight", {kHidden, kPatchElements}, kBf, "vision/media_patches");
    out.position_embedding = in.whole("vision/position_embedding/weight", {kPositions, kHidden});
    out.pre_norm = {in.whole("vision/pre_norm/weight", {kHidden}), in.whole("vision/pre_norm/bias", {kHidden})};
    out.post_norm = {in.whole("vision/post_norm/weight", {kHidden}), in.whole("vision/post_norm/bias", {kHidden})};
    out.adapter_fc1 = in.whole("vision/adapter/fc1/weight", {kAdapter, kHidden * kMerge * kMerge}, kBf,
                               "vision/adapter_input");
    out.adapter_fc2 = in.whole("vision/adapter/fc2/weight", {kAdapter, kAdapter}, kBf, "vision/adapter_activation");
    out.projection = in.whole("vision/projection/weight", {kOut, kAdapter}, kBf, "vision/features");
    for (std::size_t i = 0; i < out.layers.size(); ++i) {
        const auto p = "vision/layers/" + std::to_string(i) + "/";
        auto& l = out.layers[i];
        l.full_attention = full_attention(i);
        ObjectHandle weights, biases;
        const auto projection = [&](std::string_view name, std::uint64_t row) {
            const auto leaf = p + "attention/" + std::string(name);
            return Affine{in.qkv(leaf + "/weight", row, weights, false, p + "attention_input"),
                          in.qkv(leaf + "/bias", row, biases, true, {})};
        };
        l.query = projection("query", 0);
        l.key = projection("key", kHidden);
        l.value = projection("value", 2 * kHidden);
        const auto affine = [&](std::string_view name, Shape shape, QType format, std::string_view input) {
            const auto leaf = p + std::string(name);
            const auto channels = shape.front();
            return Affine{in.whole(leaf + "/weight", std::move(shape), format, input),
                          in.whole(leaf + "/bias", {channels})};
        };
        l.attention_output = affine("attention/output", {kHidden, kHidden}, kFp8, p + "attention_context");
        l.fc1 = affine("mlp/fc1", {kFf, kHidden}, kNv, p + "mlp_input");
        l.fc2 = affine("mlp/fc2", {kHidden, kFf}, kFp8, p + "mlp_activated");
        l.norm1 = affine("norm1", {kHidden}, kBf, {});
        l.norm2 = affine("norm2", {kHidden}, kBf, {});
    }
    out.processor_config = in.resource();
    in.complete();
    return out;
}

} // namespace infernix::models::muse_glimmer::vision
