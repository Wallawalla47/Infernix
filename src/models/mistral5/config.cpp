#include "models/mistral5/config.h"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace infernix::models::mistral5 {
namespace {

using Json = nlohmann::json;

[[noreturn]] void refuse(const std::string& why) { throw std::invalid_argument("Mistral 5 params.json: " + why); }

// The value at a dotted path, or null when a step is missing.
const Json* at_path(const Json& root, std::string_view path) {
    const Json* value = &root;
    while (!path.empty()) {
        const std::size_t dot      = path.find('.');
        const std::string key(path.substr(0, dot));
        if (!value->is_object() || !value->contains(key)) { return nullptr; }
        value = &value->at(key);
        path  = dot == std::string_view::npos ? std::string_view() : path.substr(dot + 1);
    }
    return value;
}

const Json& require(const Json& params, std::string_view path) {
    const Json* value = at_path(params, path);
    if (value == nullptr) { refuse(std::string(path) + " is missing"); }
    return *value;
}

// The choices validate_params checks (tools/convert/mistral5.py), with the implemented values.
void require_choices(const Json& params) {
    const std::pair<std::string_view, Json> choices[] = {
        {"ffn_type", "squared_relu"},
        {"squared_relu_tanh_clamp_scale", 16.0},
        {"nope", "nope"},
        {"tied_embeddings", false},
        {"unemb_logits_in_fp32", true},
        {"layer_naming_convention", "megatron"},
        {"ragged_attention", nullptr},
        {"softmax_tanh_gating", nullptr},
        {"llama_4_scaling", nullptr},
        {"q_lora_rank", nullptr},
        {"kv_lora_rank", nullptr},
        {"ssmax_scaling", false},
        {"lerope", false},
        {"yarn", nullptr},
        {"kv_sharing", nullptr},
        {"dsa.rope_head_dim", 0},
        {"dsa.match_nope", true},
        {"dsa.ssmax_scaling", false},
        {"dsa.fp8_indexer", true},
        {"dsa.fp8_kv_cache", true},
        {"moe.route_every_n", 1},
        {"moe.first_k_dense_replace", 0},
        {"moe.num_expert_groups", 1},
        {"moe.num_expert_groups_per_tok", 1},
        {"moe.num_shared_experts", 1},
        {"moe.expert_latent_rms_norm", true},
        {"moe.shortcut_moe_pos1", true},
        {"moe.experts_fake_quant", "mxfp4"},
        {"moe.renorm_strategy", "NORMALIZED_SIGMOID"},
        {"moe.use_load_balancing_bias", true},
        {"moe.router_bias_space", "score"},
        {"gdp.output_gate", "mamba2"},
        {"gdp.decay.activation", "softplus"},
        {"gdp.decay.lower_bound", nullptr},
        {"residual.residual_discount", nullptr},
        {"residual.wide_residual.wide_embedding", false},
        {"quantization.qformat_weight", "fp8_e4m3"},
        {"quantization.qscheme_weight", "BLOCK"},
        {"quantization.qformat_act", "fp8_e4m3"},
        {"quantization.qscheme_act", "BLOCK"},
        {"quantization.qdynamic_act", true},
        {"quantization.use_ue8m0_for_qscales", true},
        {"quantization.block_size_out", 1},
        {"quantization.block_size_in", 32},
        {"converted.PackMxfp4RoutedExperts", true},
        {"mtp.n_layers", 1},
        {"mtp.is_moe", true},
        {"mtp.shortcut_moe", true},
        {"mtp.nope", "nope"},
        {"mtp.target_activation_layers", "-1"},
        {"mtp.norm_strategy", "megatron"},
        {"mtp.dspark", nullptr},
        {"mtp.ragged_attention", nullptr},
        {"mtp.dsa.rope_head_dim", 0},
        {"mtp.dsa.match_nope", true},
        {"mtp.dsa.ssmax_scaling", false},
        {"mtp.dsa.sharing", nullptr},
        {"mtp.dsa.fp8_indexer", true},
    };
    for (const auto& [path, expected] : choices) {
        const Json& value = require(params, path);
        // Python's ==: numbers compare by value; a boolean is not a number here (stricter than Python's True == 1).
        const bool equal = value.is_boolean() != expected.is_boolean() ? false : value == expected;
        if (!equal) {
            refuse(std::string(path) + " is " + value.dump() + "; the implemented mathematics needs " + expected.dump());
        }
    }
}

// A non-negative integer of either JSON integer kind (a parsed literal is unsigned, a built value may be signed).
std::optional<std::uint64_t> natural(const Json& value) {
    if (value.is_number_unsigned()) { return value.get<std::uint64_t>(); }
    if (value.is_number_integer() && value.get<std::int64_t>() >= 0) {
        return static_cast<std::uint64_t>(value.get<std::int64_t>());
    }
    return std::nullopt;
}

std::uint32_t size(const Json& params, std::string_view path) {
    const auto n = natural(require(params, path));
    if (!n || *n == 0 || *n > std::numeric_limits<std::uint32_t>::max()) {
        refuse(std::string(path) + " must be a positive integer below 2^32");
    }
    return static_cast<std::uint32_t>(*n);
}

float positive(const Json& params, std::string_view path) {
    const Json& value = require(params, path);
    if (!value.is_number() || value.is_boolean()) { refuse(std::string(path) + " must be a number"); }
    const double v = value.get<double>();
    const auto f   = static_cast<float>(v);
    if (!std::isfinite(f) || f <= 0) { refuse(std::string(path) + " must be a positive finite FP32 value"); }
    return f;
}

} // namespace

std::vector<Block> pattern_blocks(std::string_view pattern) {
    const auto mixer_of = [](char c) -> std::optional<Mixer> {
        if (c == 'M') { return Mixer::Gdp; }
        if (c == '*') { return Mixer::SparseMqa; }
        return std::nullopt;
    };
    const auto ffn_of = [](char c) -> std::optional<Ffn> {
        if (c == 'E') { return Ffn::Moe; }
        if (c == '-') { return Ffn::Dense; }
        return std::nullopt;
    };
    if (pattern.empty() || !mixer_of(pattern[0])) {
        throw std::invalid_argument("hybrid_layer_pattern: expected mixers M/* each followed by at most one E or -");
    }
    std::vector<Block> out;
    std::size_t position = 0;
    while (position < pattern.size()) {
        const auto mixer = mixer_of(pattern[position]);
        if (!mixer) {
            throw std::invalid_argument(ffn_of(pattern[position])
                                            ? "hybrid_layer_pattern: position " + std::to_string(position) +
                                                  " is an FFN without a mixer"
                                            : "hybrid_layer_pattern: expected mixers M/* each followed by at most one "
                                              "E or -");
        }
        Block block{.index = static_cast<std::uint32_t>(out.size()), .position = static_cast<std::uint32_t>(position),
                    .mixer = *mixer};
        const auto ffn = position + 1 < pattern.size() ? ffn_of(pattern[position + 1]) : std::nullopt;
        if (ffn) {
            if (position + 2 < pattern.size() && ffn_of(pattern[position + 2])) {
                throw std::invalid_argument("hybrid_layer_pattern: two FFNs after the mixer at position " +
                                            std::to_string(position));
            }
            block.ffn          = *ffn;
            block.ffn_position = static_cast<std::uint32_t>(*ffn == Ffn::Moe ? position : position + 1);
            position += 2;
        } else if (position + 1 < pattern.size() && !mixer_of(pattern[position + 1])) {
            throw std::invalid_argument("hybrid_layer_pattern: expected mixers M/* each followed by at most one E or -");
        } else {
            position += 1;
        }
        out.push_back(block);
    }
    return out;
}

std::uint32_t TextConfig::blocks_of(Mixer mixer) const noexcept {
    std::uint32_t n = 0;
    for (const Block& b : blocks) { n += b.mixer == mixer ? 1U : 0U; }
    return n;
}

std::uint32_t TextConfig::ffns_of(Ffn ffn) const noexcept {
    std::uint32_t n = 0;
    for (const Block& b : blocks) { n += b.ffn == ffn ? 1U : 0U; }
    return n;
}

TextConfig parse_text_config(const Json& config) {
    if (!config.is_object() || config.value("model_type", Json()) != "mistral_large5" ||
        config.value("architectures", Json()) != Json::array({"MistralLarge5ForCausalLM"}) || !config.contains("params") ||
        !config.at("params").is_object()) {
        throw std::invalid_argument("Mistral 5 text config: expected {\"architectures\": [\"MistralLarge5ForCausalLM\"], "
                                    "\"model_type\": \"mistral_large5\", \"params\": {...}}");
    }
    const Json& params = config.at("params");
    require_choices(params);
    TextConfig out;
    const Json& pattern = require(params, "hybrid_layer_pattern");
    if (!pattern.is_string()) { refuse("hybrid_layer_pattern must be a string"); }
    const std::string text = pattern.get<std::string>();
    out.pattern_positions  = size(params, "n_layers");
    if (out.pattern_positions != text.size()) { refuse("n_layers must equal the pattern's length"); }
    try {
        out.blocks = pattern_blocks(text);
    } catch (const std::invalid_argument& error) {
        refuse(error.what());
    }
    // dsa.sharing: "full" exactly at the sparse-MQA mixers, "off" elsewhere, one entry a pattern position.
    const Json& sharing = require(params, "dsa.sharing");
    if (!sharing.is_string()) { refuse("dsa.sharing must name every pattern position"); }
    std::vector<std::string> marks;
    {
        const std::string s = sharing.get<std::string>();
        std::size_t start   = 0;
        while (true) {
            const std::size_t comma = s.find(',', start);
            marks.push_back(s.substr(start, comma == std::string::npos ? std::string::npos : comma - start));
            if (comma == std::string::npos) { break; }
            start = comma + 1;
        }
    }
    if (marks.size() != text.size()) { refuse("dsa.sharing must name every pattern position"); }
    for (std::size_t p = 0; p < text.size(); ++p) {
        if (marks[p] != (text[p] == '*' ? "full" : "off")) {
            refuse("dsa.sharing at position " + std::to_string(p) + " is '" + marks[p] +
                   "'; full exactly at the sparse-MQA mixers");
        }
    }
    if (size(params, "n_kv_heads") != 1) { refuse("sparse MQA has one KV head"); }
    if (size(params, "moe.expert_parallel") != 1 || size(params, "moe.expert_model_parallel") != 1) {
        refuse("expert parallelism is a training setting the checkpoint must not carry");
    }
    out.hidden                  = size(params, "dim");
    out.vocab_size              = size(params, "vocab_size");
    out.max_position_embeddings = size(params, "max_position_embeddings");
    out.dense_intermediate      = size(params, "hidden_dim");
    out.norm_eps                = positive(params, "norm_eps");
    out.relu2_clamp             = positive(params, "squared_relu_tanh_clamp_scale");
    out.residual_streams        = size(params, "residual.wide_residual.num_residuals");
    const auto& forget = require(params, "residual.wide_residual.retention.max_forget");
    if (!forget.is_number() || !(forget.get<double>() >= 0 && forget.get<double>() <= 1)) {
        refuse("residual.wide_residual.retention.max_forget must be in [0,1]");
    }
    out.max_forget = forget.get<float>();
    if (out.hidden % 32 != 0) { refuse("dim must be a multiple of 32"); }
    out.gdp = {.qk_heads    = size(params, "gdp.n_qk_heads"),
               .v_heads     = size(params, "gdp.n_v_heads"),
               .qk_head_dim = size(params, "gdp.qk_head_dim"),
               .v_head_dim  = size(params, "gdp.v_head_dim"),
               .conv_kernel = size(params, "gdp.conv_kernel_size"),
               .householder = size(params, "gdp.num_householder")};
    if (out.gdp.qk_heads != out.gdp.v_heads) { refuse("GDP query/key and value head counts differ"); }
    out.mqa = {.heads          = size(params, "n_heads"),
               .head_dim       = size(params, "head_dim"),
               .topk           = size(params, "dsa.topk"),
               .index_heads    = size(params, "dsa.n_heads"),
               .index_head_dim = size(params, "dsa.head_dim"),
               .index_norm_eps = positive(params, "dsa.norm_eps")};
    out.moe = {.experts      = size(params, "moe.num_experts"),
               .top_k        = size(params, "moe.num_experts_per_tok"),
               .latent       = size(params, "moe.expert_latent_dim"),
               .intermediate = size(params, "moe.expert_hidden_dim"),
               .routed_scale = positive(params, "moe.routed_scale")};
    if (out.moe.top_k > out.moe.experts) { refuse("moe.num_experts_per_tok exceeds moe.num_experts"); }
    out.mtp_depth = size(params, "mtp.depth");
    return out;
}

MtpConfig parse_mtp_config(const Json& mtp_component, const Json& text_config) {
    if (!mtp_component.is_object() ||
        mtp_component.value("architectures", Json()) != Json::array({"MistralLarge5MTP"})) {
        throw std::invalid_argument("Mistral 5 MTP config: expected {\"architectures\": [\"MistralLarge5MTP\"]}");
    }
    (void)parse_text_config(text_config); // the drafter's mathematics is declared (and checked) there
    const Json& params = text_config.at("params");
    const Json& fp8    = require(params, "mtp.dsa.fp8_kv_cache");
    if (!fp8.is_boolean()) { refuse("mtp.dsa.fp8_kv_cache must be a boolean"); }
    return {.depth          = size(params, "mtp.depth"),
            .topk           = size(params, "mtp.dsa.topk"),
            .index_heads    = size(params, "mtp.dsa.n_heads"),
            .index_head_dim = size(params, "mtp.dsa.head_dim"),
            .index_norm_eps = positive(params, "mtp.dsa.norm_eps"),
            .fp8_kv_cache   = fp8.get<bool>()};
}

VisionConfig parse_vision_config(const Json& vision_component) {
    if (!vision_component.is_object() || vision_component.value("model_type", Json()) != "pixtral" ||
        !vision_component.contains("vision_encoder") || !vision_component.at("vision_encoder").is_object()) {
        throw std::invalid_argument("Mistral 5 vision config: expected {\"model_type\": \"pixtral\", "
                                    "\"vision_encoder\": {...}}");
    }
    const Json& root = vision_component;
    for (const auto& [path, expected] :
         {std::pair<std::string_view, Json>{"vision_encoder.mm_projector_id", "patch_merge"},
          {"vision_encoder.add_pre_mm_projector_layer_norm", true},
          {"vision_encoder.adapter_bias", false},
          {"vision_encoder.projector_gelu_tanh_approximate", true},
          {"vision_encoder.num_channels", 3},
          {"vision_encoder.spatial_merge_size", 2}}) {
        const Json& value = require(root, path);
        if (value.is_boolean() != expected.is_boolean() || value != expected) {
            throw std::invalid_argument("Mistral 5 vision config: " + std::string(path) + " is " + value.dump() +
                                        "; the implemented tower needs " + expected.dump());
        }
    }
    const auto token = [&](std::string_view path) {
        const auto n = natural(require(root, path));
        if (!n || *n > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
            refuse(std::string(path) + " must be a token id");
        }
        return static_cast<std::int32_t>(*n);
    };
    VisionConfig out{.hidden            = size(root, "vision_encoder.hidden_size"),
                     .intermediate      = size(root, "vision_encoder.intermediate_size"),
                     .layers            = size(root, "vision_encoder.num_hidden_layers"),
                     .heads             = size(root, "vision_encoder.num_attention_heads"),
                     .patch             = size(root, "vision_encoder.patch_size"),
                     .image_size        = size(root, "vision_encoder.image_size"),
                     .max_image_size    = size(root, "vision_encoder.max_image_size"),
                     .merge             = size(root, "vision_encoder.spatial_merge_size"),
                     .channels          = size(root, "vision_encoder.num_channels"),
                     .rope_theta        = positive(root, "vision_encoder.rope_theta"),
                     .image_token       = token("vision_encoder.image_token_id"),
                     .image_break_token = token("vision_encoder.image_break_token_id"),
                     .image_end_token   = token("vision_encoder.image_end_token_id")};
    if (out.hidden % out.heads != 0) { refuse("vision_encoder: hidden_size must split into its heads"); }
    return out;
}

} // namespace infernix::models::mistral5
