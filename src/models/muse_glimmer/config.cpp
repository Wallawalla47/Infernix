#include "models/muse_glimmer/config.h"

#include "artifact/schema.h"

#include <array>
#include <cstddef>
#include <string>

namespace infernix::models::muse_glimmer {
namespace {

using artifact::ArtifactError;
using artifact::Json;
using artifact::require_members;

[[noreturn]] void wrong(std::string_view name) {
    throw ArtifactError("Muse Glimmer 1.5 text config: " + std::string(name) +
                        " does not match the pinned 30B release");
}

void expect_string(const Json& value, std::string_view expected, std::string_view name) {
    if (!value.is_string() || value.get_ref<const std::string&>() != expected) { wrong(name); }
}

void expect_bool(const Json& value, bool expected, std::string_view name) {
    if (!value.is_boolean() || value.get<bool>() != expected) { wrong(name); }
}

std::uint32_t expect_u32(const Json& value, std::uint32_t expected, std::string_view name) {
    if (artifact::require_u64(value, name) != expected) { wrong(name); }
    return expected;
}

double expect_real(const Json& value, double expected, std::string_view name) {
    // Exact numerical identity in the JSON config; comparing after narrowing to FP32 would
    // accidentally admit other values the parser is specifically intended to refuse.
    if (!value.is_number() || value.get<double>() != expected) { wrong(name); }
    return expected;
}

} // namespace

bool holds_target_components(const artifact::Directory& directory) {
    const auto& components = directory.components;
    return !directory.companion && components.contains("text") &&
           components.size() == 1U + (components.contains("vision") ? 1U : 0U) + (components.contains("dflash2") ? 1U : 0U);
}

TextConfig parse_text_config(const artifact::Directory& directory) {
    if (!holds_target_components(directory)) {
        throw ArtifactError("a Muse Glimmer 1.5 artifact holds a text component and at most a vision and a dflash2 one");
    }
    const auto& text = directory.component("text");
    if (text.target || text.proposal) {
        throw ArtifactError("Muse Glimmer 1.5 text component cannot bind a target or proposal");
    }
    const auto& config = text.config;
    require_members(config,
                    {"architectures", "schema_version", "source_revision", "weight_precision", "model_type",
                     "attention_bias", "attention_dropout", "bos_token_id", "eos_token_id", "pad_token_id",
                     "final_logit_softcapping", "head_dim", "hidden_activation", "hidden_size", "intermediate_size",
                     "layer_rope_theta", "layer_types", "max_position_embeddings", "num_attention_heads",
                     "num_hidden_layers", "num_key_value_heads", "output_multiplier", "post_norm_eps",
                     "qk_scale_factor", "rms_norm_eps", "rope_parameters", "sliding_window", "tie_word_embeddings",
                     "use_cache", "vocab_size"},
                    {}, "Muse Glimmer 1.5 text config");

    const auto& architectures = config.at("architectures");
    if (!architectures.is_array() || architectures.size() != 1) { wrong("architectures"); }
    expect_string(architectures.front(), kTextArchitecture, "architectures");
    expect_u32(config.at("schema_version"), 1, "schema_version");

    const auto& precision = config.at("weight_precision");
    if (precision == "bf16") {
        throw ArtifactError("Muse Glimmer 1.5: this artifact holds the BF16 weights, which Infernix does not run (55.7 GB of text "
                            "weights): convert that release with --recipe muse_glimmer_1_5_int8, or download a converted file "
                            "(docs/muse-glimmer.md)");
    }
    if (precision != "nvfp4_modelopt" && precision != "q8_g128_fp16") { wrong("weight_precision"); }
    const bool nvfp4 = precision == "nvfp4_modelopt";
    expect_string(config.at("source_revision"), nvfp4 ? kNvfp4Revision : kBf16Revision, "source_revision");
    expect_string(config.at("model_type"), kTextModelType, "model_type");
    expect_string(config.at("hidden_activation"), "silu", "hidden_activation");
    expect_bool(config.at("attention_bias"), false, "attention_bias");
    expect_real(config.at("attention_dropout"), 0, "attention_dropout");
    expect_bool(config.at("tie_word_embeddings"), false, "tie_word_embeddings");
    expect_bool(config.at("use_cache"), true, "use_cache");

    struct Dimension { const char* name; std::uint32_t expected; };
    constexpr std::array geometry{
        Dimension{"head_dim", kTargetHeadDim}, Dimension{"hidden_size", kTargetHiddenSize},
        Dimension{"intermediate_size", kTargetIntermediate}, Dimension{"max_position_embeddings", kTargetMaxContext},
        Dimension{"num_attention_heads", kTargetQueryHeads}, Dimension{"num_hidden_layers", kTargetLayers},
        Dimension{"num_key_value_heads", kTargetKvHeads}, Dimension{"sliding_window", kTargetWindow},
        Dimension{"vocab_size", kTargetVocabSize}
    };
    for (const auto& [name, expected] : geometry) { expect_u32(config.at(name), expected, name); }

    constexpr double local_theta = 500000;
    const auto& rope = config.at("rope_parameters");
    require_members(rope, {"rope_theta", "rope_type"}, {}, "Muse Glimmer 1.5 rope_parameters");
    expect_string(rope.at("rope_type"), "default", "rope_parameters.rope_type");
    expect_real(rope.at("rope_theta"), local_theta, "rope_parameters.rope_theta");

    const auto& types = config.at("layer_types");
    const auto& theta = config.at("layer_rope_theta");
    if (!types.is_array() || types.size() != kTargetLayers) { wrong("layer_types"); }
    if (!theta.is_array() || theta.size() != kTargetLayers) { wrong("layer_rope_theta"); }

    TextConfig out;
    out.weight_precision = nvfp4 ? WeightPrecision::Nvfp4ModelOpt : WeightPrecision::Q8G128;
    for (std::uint32_t layer = 0; layer < kTargetLayers; ++layer) {
        const bool global = target_global_layer(layer);
        const auto suffix = "[" + std::to_string(layer) + "]";
        expect_string(types.at(layer), global ? "full_attention" : "sliding_attention", "layer_types" + suffix);
        out.layers[layer] = {global ? AttentionKind::Global : AttentionKind::Local,
                             expect_real(theta.at(layer), global ? 0 : local_theta, "layer_rope_theta" + suffix)};
    }
    out.rms_norm_eps = expect_real(config.at("rms_norm_eps"), 1e-5, "rms_norm_eps");
    out.post_norm_eps = expect_real(config.at("post_norm_eps"), 1e-8, "post_norm_eps");
    out.qk_scale_factor = expect_real(config.at("qk_scale_factor"), 3.87, "qk_scale_factor");
    out.output_multiplier = expect_real(config.at("output_multiplier"), 0.19611613513818404, "output_multiplier");
    out.final_logit_softcap = expect_real(config.at("final_logit_softcapping"), 20, "final_logit_softcapping");
    out.bos_token_id = expect_u32(config.at("bos_token_id"), 200000, "bos_token_id");
    out.eos_token_id = expect_u32(config.at("eos_token_id"), 200001, "eos_token_id");
    out.pad_token_id = expect_u32(config.at("pad_token_id"), 200018, "pad_token_id");
    return out;
}

} // namespace infernix::models::muse_glimmer
