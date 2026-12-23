#include "models/muse_glimmer/execution/dflash2_parameters.h"

#include "artifact/formats.h"
#include "artifact/layouts.h"
#include "models/muse_glimmer/config.h"

#include <algorithm>
#include <set>
#include <string>
#include <utility>

namespace infernix::models::muse_glimmer {
namespace {
using namespace artifact;
constexpr auto kH = static_cast<std::uint64_t>(kTargetHiddenSize);
constexpr auto kQ = static_cast<std::uint64_t>(kDraftQWidth);
constexpr auto kKv = static_cast<std::uint64_t>(kDraftKvWidth);
constexpr auto kI = static_cast<std::uint64_t>(kTargetIntermediate);
constexpr std::string_view kTargetRepo = "meta-models/Muse-Glimmer-1.5-30B-NVFP4";
constexpr std::string_view kPinnedShard = "model-00001-of-00005.safetensors";
constexpr std::string_view kShardHash = "577b775ce43d7b3d25bc5e4ee0e7d816ec7ad5c0c9228e1381c6c8bb4c426ebc";
constexpr std::string_view kLineageHash = "a209c224652fb44850b7c7b30eb77acbcdfdc81eb3c237dbeee17d2966eb9ac8";
constexpr std::uint64_t kShardBytes = 4'453'729'620;

const Json& field(const Json& obj, std::string_view key) {
    if (!obj.is_object()) { throw ArtifactError("Muse DFlash2 expected metadata object at " + std::string(key)); }
    const auto it = obj.find(key);
    if (it == obj.end()) { throw ArtifactError("Muse DFlash2 missing metadata " + std::string(key)); }
    return *it;
}

bool same_json(const Json& got, const Json& want) {
    if (want.is_object()) {
        if (!got.is_object() || got.size() != want.size()) { return false; }
        for (auto it = want.begin(); it != want.end(); ++it) {
            const auto member = got.find(it.key());
            if (member == got.end() || !same_json(*member, it.value())) { return false; }
        }
        return true;
    }
    if (want.is_array()) {
        if (!got.is_array() || got.size() != want.size()) { return false; }
        for (std::size_t i = 0; i < want.size(); ++i) {
            if (!same_json(got[i], want[i])) { return false; }
        }
        return true;
    }
    // Signed and unsigned JSON integers may describe the same property; floats and integers may not.
    return got == want && got.is_number_integer() == want.is_number_integer();
}

void matches(const Json& actual, const Json& expected, std::string_view name, bool exact = true) {
    if (!actual.is_object() || (exact && actual.size() != expected.size())) {
        throw ArtifactError("Muse DFlash2 unexpected fields for " + std::string(name));
    }
    for (auto it = expected.begin(); it != expected.end(); ++it) {
        const auto& got = field(actual, it.key());
        if (!same_json(got, it.value())) {
            throw ArtifactError("Muse DFlash2 incompatible " + std::string(name) + "." + it.key());
        }
    }
}

// `companion`: an artifact of the drafter alone, or the target's own with a dflash2 component.
// By the target's own word: its whole config is checked where the text is bound.
bool nvfp4_target(const Directory& target) {
    return field(target.component("text").config, "weight_precision") == "nvfp4_modelopt";
}

void check_config(const Directory& companion, const Directory& target) {
    const auto& child = companion.component("dflash2");
    const auto& parent = target.component("text");
    if ((companion.companion ? companion.components.size() != 1 : !holds_target_components(companion)) || child.target != "text" ||
        child.proposal || !child.resources.empty() || !holds_target_components(target) ||
        parent.target || parent.proposal) {
        throw ArtifactError("Muse DFlash2 requires a companion paired with a Muse Glimmer 1.5 target artifact");
    }
    const bool nvfp4 = nvfp4_target(target);
    if (!nvfp4 && companion.companion) {
        throw ArtifactError("Muse DFlash2: an artifact with 8-bit text takes the drafter converted with it (--components "
                            "text,dflash2), not a companion file, which is paired with the NVFP4 text");
    }
    const Json target_config = {
        {"architectures", {"MuseGlimmerForConditionalGeneration"}}, {"model_type", "muse_glimmer_text"},
        {"schema_version", 1}, {"source_revision", nvfp4 ? kNvfp4Revision : kBf16Revision},
        {"weight_precision", nvfp4 ? "nvfp4_modelopt" : "q8_g128_fp16"}, {"hidden_size", kH}, {"num_hidden_layers", kTargetLayers}, {"vocab_size", kTargetVocabSize},
    };
    matches(parent.config, target_config, "target", false);
    const Json shard = {{"size", kShardBytes}, {"sha256", kShardHash}};
    if (nvfp4) {
        const auto& target_source = field(field(target.provenance, "sources"), "base");
        matches(target_source, {{"repository", kTargetRepo}, {"revision", kNvfp4Revision}, {"source_kv_quant_algo", nullptr}},
                "target provenance", false);
        matches(field(field(target_source, "files"), kPinnedShard), shard, "target source shard");
    }

    auto shard_desc = shard;
    shard_desc["name"] = kPinnedShard;
    const auto external = [](const std::string& base) -> Json {
        return {{"source", {base + ".weight", base + ".weight_scale", base + ".weight_scale_2"}},
                {"shape", {kTargetVocabSize, kH}}, {"format", format_name(QType::NVFP4_MUL)},
                {"layout", layout_name(QuantLayout::Rg16)}};
    };
    const Json descriptor = {
        {"scheme", "infernix.muse-glimmer.external-weights.v1"}, {"architectures", target_config["architectures"]},
        {"model_type", "muse_glimmer_text"}, {"repository", kTargetRepo}, {"source_revision", kNvfp4Revision},
        {"weight_precision", "nvfp4_modelopt"}, {"source_shard", shard_desc},
        {"bindings", {{"text/token_embedding", external("model.language_model.embed_tokens")},
                      {"text/output_head", external("lm_head")}}},
    };
    // The descriptor and digest are both pinned. Never accept a supplied digest for a changed descriptor.
    Json geometry = {
        {"architectures", {"DFlash2DraftModel"}}, {"model_type", "muse_glimmer_dflash2"},
        {"weight_precision", "nvfp4_modelopt"}, {"schema_version", 1}, {"source_revision", kDraftSourceRevision},
        {"causal", false}, {"feature_tap", "layer_output"}, {"hidden_size", kH}, {"intermediate_size", kI},
        {"num_hidden_layers", kDraftLayers}, {"num_attention_heads", kTargetQueryHeads},
        {"num_key_value_heads", kDraftKvHeads}, {"head_dim", kTargetHeadDim}, {"rms_norm_eps", 1e-5},
        {"rope_parameters", {{"rope_theta", 500000.0}, {"rope_type", "default"}}},
        {"vocab_size", kTargetVocabSize}, {"max_position_embeddings", kTargetMaxContext},
        {"sliding_window", kTargetWindow}, {"layer_types", Json::array({"sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention"})},
        {"dflash_config", {{"block_size", kDraftBlock}, {"mask_token_id", kDraftMaskToken},
                          {"target_layer_ids", kDraftTargetLayerOutputs}, {"conv_kernel_size", kDraftConvTaps},
                          {"conv_group_size", kDraftConvGroup}, {"selector_rank", kDraftSelectorRank},
                          {"selector_top_k", kDraftSelectorTopK}, {"final_logit_softcapping", 0.0},
                          {"selector_softcap_mode", "before_correction"}}},
        {"target_config", target_config},
    };
    // The drafter beside 8-bit text borrows the embedding and head of its own file, so it names no source for them.
    if (nvfp4) { geometry["external_weight_lineage"] = {{"sha256", kLineageHash}, {"descriptor", descriptor}}; }
    matches(child.config, geometry, "companion");
    // Native KV is always BF16, both planes. No additional compact-KV or calibration overrides are allowed.
    const auto& provenance = field(field(companion.provenance, "sources"), "dflash2");
    matches(provenance, {{"repository", "meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant"},
                         {"revision", kDraftSourceRevision}, {"source_kv_quant_algo", nullptr},
                         {"weight_scale_2", "fp32_multiplier"}}, "companion provenance", false);
}

std::uint64_t elements(const Shape& shape) {
    std::uint64_t count = 1;
    for (const auto dim : shape) { count = checked_mul(count, dim, "Muse DFlash2 elements"); }
    return count;
}

void validate_use(const Directory& directory, const std::string& name, const std::string& input, ActivationPolicy policy) {
    const auto it = directory.uses.find({name, input});
    if (it == directory.uses.end() || it->second.activation_policy != policy ||
        !it->second.auxiliaries.empty()) {
        throw ArtifactError(name + "@" + input + ": Muse DFlash2 requires an uncalibrated " + (policy == ActivationPolicy::A16Only ? "A16Only" : "AllowA8") + " Use");
    }
}

class Inspection {
public:
    explicit Inspection(const Directory& d) : d_(d) {}

    ParameterReference whole(std::string name, Shape shape, std::string input = {},
                             QType format = QType::BF16, QuantLayout layout = QuantLayout::Contiguous,
                             ActivationPolicy policy = ActivationPolicy::A16Only) {
        const auto& b = binding(name);
        if (!b.whole_object) { throw ArtifactError(name + ": expected whole native object"); }
        const auto id = b.parts.front().object;
        parent(id, shape, name, format, layout);
        check_part(b, id, 0, elements(shape), name);
        return finish(std::move(name), std::move(shape), b, input, policy);
    }

    ParameterReference packed(std::string name, Shape shape, std::string input) {
        return whole(std::move(name), std::move(shape), std::move(input), QType::NVFP4_MUL,
                     QuantLayout::BlockScaleK16M128x4);
    }

    ParameterReference group(const std::string& first_name, std::uint64_t rows) {
        const auto& b = binding(first_name);
        const auto id = b.parts.front().object;
        Shape shape{rows, kH};
        parent(id, shape, first_name, QType::NVFP4_MUL, QuantLayout::BlockScaleK16M128x4);
        // Internal view: validated actual slices below are the only directory bindings.
        return {first_name + "/physical_parent", shape, Binding{true, {{id, 0, rows * kH}}, rows * kH}, Residency::Device};
    }

    ParameterReference slice(std::string name, const ParameterReference& group, std::uint64_t first,
                             std::uint64_t end, const std::string& input) {
        const auto& b = binding(name);
        if (b.whole_object) { throw ArtifactError(name + ": expected exact packed row view"); }
        check_part(b, group.binding.parts.front().object, first * kH, end * kH, name);
        return finish(std::move(name), {end - first, kH}, b, input);
    }

    void uses(const std::string& name, const std::string& input, ActivationPolicy policy = ActivationPolicy::A16Only) {
        validate_use(d_, name, input, policy);
        ++uses_;
    }

    void complete() const {
        // Beside the target's text, the component's own: its names, and the Uses of its inputs.
        const auto ours     = [&](std::string_view name) { return d_.companion || name.starts_with("dflash2/"); };
        const auto bindings = std::ranges::count_if(d_.bindings, [&](const auto& b) { return ours(b.first); });
        const auto uses     = std::ranges::count_if(d_.uses, [&](const auto& u) { return ours(u.first.second); });
        if (bindings_ != static_cast<std::size_t>(bindings) || uses_ != static_cast<std::size_t>(uses) ||
            (d_.companion && parents_.size() != d_.objects.size())) {
            throw ArtifactError("Muse DFlash2 unexpected bindings, Uses, or physical objects");
        }
    }

private:
    const Directory& d_;
    std::set<std::size_t> parents_;
    std::size_t bindings_ = 0, uses_ = 0;

    const Binding& binding(const std::string& name) const {
        const auto it = d_.bindings.find(name);
        if (it == d_.bindings.end() || it->second.parts.size() != 1) {
            throw ArtifactError(name + ": expected one native physical region");
        }
        return it->second;
    }

    void parent(ObjectHandle id, const Shape& shape, const std::string& name, QType format, QuantLayout layout) {
        if (!parents_.insert(id.index).second) { throw ArtifactError(name + ": unexpected object alias"); }
        const auto& obj = d_.tensor(id);
        if (obj.shape != shape || obj.format != format_name(format) || obj.layout != layout_name(layout)) {
            throw ArtifactError(name + ": incompatible parent shape, layout or format");
        }
        (void)describe_tensor(obj);
    }

    static void check_part(const Binding& b, ObjectHandle id, std::uint64_t first, std::uint64_t end,
                           const std::string& name) {
        const auto& p = b.parts.front();
        if (p.object != id || p.begin != first || p.end != end || b.elements != end - first) {
            throw ArtifactError(name + ": incompatible packed parent or exact row coverage");
        }
    }

    ParameterReference finish(std::string name, Shape shape, const Binding& b, const std::string& input,
                              ActivationPolicy policy = ActivationPolicy::A16Only) {
        if (!input.empty()) { uses(name, input, policy); }
        ++bindings_;
        return {std::move(name), std::move(shape), b, Residency::Device};
    }
};
} // namespace

DraftParameters inspect_dflash2(const artifact::Directory& companion, const artifact::Directory& target) {
    check_config(companion, target);
    Inspection c(companion), t(target);
    DraftParameters out;
    const bool nvfp4 = nvfp4_target(target);
    const auto head_policy = nvfp4 ? ActivationPolicy::A16Only : ActivationPolicy::AllowA8; // the target's own Use's
    out.target_embedding = t.whole("text/token_embedding", {kTargetVocabSize, kH}, "", nvfp4 ? QType::NVFP4_MUL : QType::BF16,
                                   nvfp4 ? QuantLayout::Rg16 : QuantLayout::Contiguous);
    out.target_head = t.whole("text/output_head", {kTargetVocabSize, kH}, "text/final_hidden",
                              nvfp4 ? QType::NVFP4_MUL : QType::Q8_G128_FP16, nvfp4 ? QuantLayout::Rg16 : QuantLayout::RowSplit,
                              head_policy);
    c.uses("text/output_head", "dflash2/final_hidden", head_policy);
    out.feature_projection = c.packed("dflash2/feature_projection", {kH, kDraftFeatureWidth}, "dflash2/target_features");
    out.context_norm = c.whole("dflash2/context_norm", {kH});
    out.final_norm = c.whole("dflash2/final_norm", {kH});
    for (std::uint32_t i = 0; i < kDraftLayers; ++i) {
        const auto p = "dflash2/layers/" + std::to_string(i) + "/";
        const auto a = p + "attention/";
        auto& l = out.layers[i];
        l.input_norm = c.whole(p + "input_norm", {kH});
        l.post_attention_norm = c.whole(p + "post_attention_norm", {kH});
        l.query_norm = c.whole(a + "query_norm", {kTargetHeadDim});
        l.key_norm = c.whole(a + "key_norm", {kTargetHeadDim});
        l.query_key_value = c.group(a + "query", kQ + 2 * kKv);
        (void)c.slice(a + "query", l.query_key_value, 0, kQ, p + "query_projection_input");
        (void)c.slice(a + "key", l.query_key_value, kQ, kQ + kKv, p + "query_projection_input");
        (void)c.slice(a + "value", l.query_key_value, kQ + kKv, kQ + 2 * kKv, p + "query_projection_input");
        l.context_key = c.slice(a + "context_key", l.query_key_value, kQ, kQ + kKv, "dflash2/context_input");
        l.context_value = c.slice(a + "context_value", l.query_key_value, kQ + kKv, kQ + 2 * kKv, "dflash2/context_input");
        l.output = c.packed(a + "output", {kH, kQ}, p + "attention_output");
        l.gate_up = c.group(p + "mlp/gate", 2 * kI);
        (void)c.slice(p + "mlp/gate", l.gate_up, 0, kI, p + "mlp_input");
        (void)c.slice(p + "mlp/up", l.gate_up, kI, 2 * kI, p + "mlp_input");
        l.down = c.packed(p + "mlp/down", {kH, kI}, p + "mlp_product");
        const Shape base{2, kDraftConvTaps, kH}, proj{2 * kDraftConvTaps * (kH / kDraftConvGroup), kH};
        l.attention_base = c.whole(p + "attention_conv/base_kernel", base);
        l.attention_projection = c.whole(p + "attention_conv/kernel_projection", proj, p + "attention_conv_input");
        l.mlp_base = c.whole(p + "mlp_conv/base_kernel", base);
        l.mlp_projection = c.whole(p + "mlp_conv/kernel_projection", proj, p + "mlp_conv_input");
    }
    const std::string p = "dflash2/candidate_selector/";
    out.selector_hidden = c.whole(p + "hidden_projection", {kDraftSelectorRank, kH}, "dflash2/final_hidden");
    out.predecessor_codebook = c.whole(p + "predecessor_codebook", {kTargetVocabSize, kDraftSelectorRank});
    out.successor_codebook = c.whole(p + "successor_codebook", {kTargetVocabSize, kDraftSelectorRank});
    c.complete();
    return out;
}

DraftParameters bind_dflash2(artifact::Binder& companion, artifact::Binder& target, artifact::Residency embedding) {
    const auto& d = companion.reader().directory();
    auto out = inspect_dflash2(d, target.reader().directory());
    std::set<std::size_t> objects;
    for (const auto& [name, binding] : d.bindings) {
        if (!name.starts_with("dflash2/")) { continue; }
        for (const auto& part : binding.parts) { objects.insert(part.object.index); }
    }
    for (const std::size_t i : objects) { companion.require_device(artifact::ObjectHandle{i}); }
    out.target_embedding.residency = embedding;
    const auto embedded            = out.target_embedding.binding.parts.front().object;
    if (embedding == Residency::HostPinned) {
        target.require_pinned(embedded);
    } else {
        target.require_device(embedded);
    }
    target.require_device(out.target_head.binding.parts.front().object);
    return out;
}

} // namespace infernix::models::muse_glimmer
