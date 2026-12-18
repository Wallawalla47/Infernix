// Mistral 5's text config (models/mistral5/config.h) on the checkpoint's params.json (tests/fixtures/mistral5): the
// sizes it reads, the blocks of its hybrid_layer_pattern (counted here from the pattern's characters), and a refusal
// for every declared choice changed (the converter's validate_params list) and for each structural rule broken.

#include "models/mistral5/config.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef INFERNIX_SOURCE_DIR
#error "the test reads the fixture from the source tree"
#endif

namespace {

using Json = nlohmann::json;
namespace m5 = infernix::models::mistral5;

int g_failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        ++g_failures;
        std::cerr << "FAIL: " << what << '\n';
    }
}

Json fixture() {
    std::ifstream file(std::filesystem::path(INFERNIX_SOURCE_DIR) / "tests" / "fixtures" / "mistral5" / "params.json");
    if (!file) { throw std::runtime_error("cannot open tests/fixtures/mistral5/params.json"); }
    std::ostringstream text;
    text << file.rdbuf();
    return Json{{"architectures", {"MistralLarge5ForCausalLM"}}, {"model_type", "mistral_large5"},
                {"params", Json::parse(text.str())}};
}

Json* at(Json& root, const std::string& path) {
    Json* value = &root;
    std::size_t start = 0;
    while (start <= path.size()) {
        const std::size_t dot = path.find('.', start);
        value = &(*value)[path.substr(start, dot == std::string::npos ? std::string::npos : dot - start)];
        if (dot == std::string::npos) { break; }
        start = dot + 1;
    }
    return value;
}

// The refusal's message, or empty when `parse` accepts.
template <class Parse>
std::string refusal(Parse&& parse) {
    try {
        (void)parse();
    } catch (const std::invalid_argument& error) { return error.what(); }
    return {};
}

// A refusal for the stated reason: another refusal (an earlier rule, a size read the wrong way) is a failure too.
void check_refused(const std::string& message, std::string_view reason, const std::string& what) {
    check(!message.empty() && message.find(reason) != std::string::npos,
          what + ": expected a refusal naming \"" + std::string(reason) + "\", got " +
              (message.empty() ? std::string("acceptance") : "\"" + message + "\""));
}

std::string text_refusal(const Json& config) {
    return refusal([&] { return m5::parse_text_config(config); });
}

} // namespace

int main() {
    try {
        const Json base = fixture();
        const m5::TextConfig c = m5::parse_text_config(base);
        const std::string pattern = base.at("params").at("hybrid_layer_pattern").get<std::string>();
        const auto count = [&](char ch) { return static_cast<std::uint32_t>(std::count(pattern.begin(), pattern.end(), ch)); };
        check(c.hidden == 3072 && c.vocab_size == 262144 && c.pattern_positions == 72 && c.dense_intermediate == 12288 &&
                  c.max_position_embeddings == 1048576 && c.norm_eps == 1e-5F && c.relu2_clamp == 16.0F &&
                  c.residual_streams == 3 && c.max_forget == 0.1F && c.mtp_depth == 3,
              "the model's sizes");
        check(c.gdp.qk_heads == 24 && c.gdp.v_heads == 24 && c.gdp.qk_head_dim == 128 && c.gdp.v_head_dim == 64 &&
                  c.gdp.conv_kernel == 4 && c.gdp.householder == 3,
              "the GDP sizes");
        check(c.mqa.heads == 16 && c.mqa.head_dim == 256 && c.mqa.topk == 2048 && c.mqa.index_heads == 4 &&
                  c.mqa.index_head_dim == 128 && c.mqa.index_norm_eps == 1e-6F,
              "the sparse MQA sizes");
        check(c.moe.experts == 512 && c.moe.top_k == 10 && c.moe.latent == 768 && c.moe.intermediate == 4096 &&
                  c.moe.routed_scale == 3.16F,
              "the MoE sizes");
        check(c.blocks.size() == count('M') + count('*') && c.blocks_of(m5::Mixer::Gdp) == count('M') &&
                  c.blocks_of(m5::Mixer::SparseMqa) == count('*') && c.ffns_of(m5::Ffn::Moe) == count('E') &&
                  c.ffns_of(m5::Ffn::Dense) == count('-'),
              "the blocks of the pattern (" + std::to_string(c.blocks.size()) + ")");
        for (const m5::Block& b : c.blocks) {
            const char mixer = pattern[b.position];
            check((mixer == 'M') == (b.mixer == m5::Mixer::Gdp) && (mixer == '*') == (b.mixer == m5::Mixer::SparseMqa),
                  "block " + std::to_string(b.index) + "'s mixer");
            if (b.ffn != m5::Ffn::None) {
                const char ffn = pattern[b.position + 1];
                check((b.ffn == m5::Ffn::Moe && ffn == 'E' && b.ffn_position == b.position) ||
                          (b.ffn == m5::Ffn::Dense && ffn == '-' && b.ffn_position == b.position + 1),
                      "block " + std::to_string(b.index) + "'s FFN");
            }
        }
        // The published pattern's structure, counted by hand (as tests/convert/test_mistral5_params.py states it).
        {
            std::vector<std::uint32_t> dense, mqa;
            for (const m5::Block& b : c.blocks) {
                if (b.ffn == m5::Ffn::Dense) { dense.push_back(b.ffn_position); }
                if (b.mixer == m5::Mixer::SparseMqa) { mqa.push_back(b.position); }
            }
            check(c.blocks.size() == 40 && c.blocks_of(m5::Mixer::Gdp) == 32 && c.ffns_of(m5::Ffn::Moe) == 28 &&
                      c.ffns_of(m5::Ffn::Dense) == 4 && c.ffns_of(m5::Ffn::None) == 8,
                  "the published pattern's 40 blocks");
            check(dense == std::vector<std::uint32_t>{1, 3, 69, 71}, "the dense FFNs' positions");
            check(mqa == std::vector<std::uint32_t>{5, 12, 21, 30, 39, 48, 57, 64}, "the sparse-MQA positions");
        }
        const auto small = m5::pattern_blocks("M-*EM");
        check(small.size() == 3 && small[0].mixer == m5::Mixer::Gdp && small[0].ffn == m5::Ffn::Dense &&
                  small[0].ffn_position == 1 && small[1].position == 2 && small[1].mixer == m5::Mixer::SparseMqa &&
                  small[1].ffn == m5::Ffn::Moe && small[1].ffn_position == 2 && small[2].position == 4 &&
                  small[2].ffn == m5::Ffn::None,
              "pattern_blocks(\"M-*EM\")");
        for (const char* bad : {"", "EM", "MEE", "MX", "M-E", "*--"}) {
            bool threw = false;
            try {
                (void)m5::pattern_blocks(bad);
            } catch (const std::invalid_argument&) { threw = true; }
            check(threw, std::string("pattern_blocks refuses \"") + bad + "\"");
        }

        // Every declared choice, changed, is refused; so is a missing one.
        const char* choices[] = {
            "ffn_type", "squared_relu_tanh_clamp_scale", "nope", "tied_embeddings", "unemb_logits_in_fp32",
            "layer_naming_convention", "ragged_attention", "softmax_tanh_gating", "llama_4_scaling", "q_lora_rank",
            "kv_lora_rank", "ssmax_scaling", "lerope", "yarn", "kv_sharing", "dsa.rope_head_dim", "dsa.match_nope",
            "dsa.ssmax_scaling", "dsa.fp8_indexer", "dsa.fp8_kv_cache", "moe.route_every_n", "moe.first_k_dense_replace",
            "moe.num_expert_groups", "moe.num_expert_groups_per_tok", "moe.num_shared_experts",
            "moe.expert_latent_rms_norm", "moe.shortcut_moe_pos1", "moe.experts_fake_quant", "moe.renorm_strategy",
            "moe.use_load_balancing_bias", "moe.router_bias_space", "gdp.output_gate", "gdp.decay.activation",
            "gdp.decay.lower_bound", "residual.residual_discount", "residual.wide_residual.wide_embedding",
            "quantization.qformat_weight", "quantization.qscheme_weight", "quantization.qformat_act",
            "quantization.qscheme_act", "quantization.qdynamic_act", "quantization.use_ue8m0_for_qscales",
            "quantization.block_size_out", "quantization.block_size_in", "converted.PackMxfp4RoutedExperts",
            "mtp.n_layers", "mtp.is_moe", "mtp.shortcut_moe", "mtp.nope", "mtp.target_activation_layers",
            "mtp.norm_strategy", "mtp.dspark", "mtp.ragged_attention", "mtp.dsa.rope_head_dim", "mtp.dsa.match_nope",
            "mtp.dsa.ssmax_scaling", "mtp.dsa.sharing", "mtp.dsa.fp8_indexer"};
        for (const char* path : choices) {
            Json changed = base;
            *at(changed["params"], path) = "changed";
            check_refused(text_refusal(changed), std::string(path) + " is \"changed\"", std::string("a changed ") + path);
        }
        {
            Json missing = base;
            missing["params"].erase("yarn");
            check_refused(text_refusal(missing), "yarn is missing", "a missing yarn");
        }
        // Structural rules, each refused for its own reason. Sizes set here are signed JSON integers (a parsed
        // literal is unsigned): both kinds must read.
        struct Broken {
            std::string name;
            std::function<void(Json&)> change;
            std::string reason;
        };
        const std::vector<Broken> broken = {
            {"n_layers != pattern length", [](Json& p) { p["n_layers"] = 71; }, "n_layers must equal the pattern's length"},
            {"sharing off at a sparse-MQA mixer",
             [](Json& p) {
                 std::string s = p["dsa"]["sharing"].get<std::string>();
                 s.replace(s.find("full"), 4, "off");
                 p["dsa"]["sharing"] = s;
             },
             "dsa.sharing at position 5 is 'off'"},
            {"sharing with too few positions", [](Json& p) { p["dsa"]["sharing"] = "off,full"; },
             "dsa.sharing must name every pattern position"},
            {"two KV heads", [](Json& p) { p["n_kv_heads"] = 2; }, "sparse MQA has one KV head"},
            {"expert parallelism", [](Json& p) { p["moe"]["expert_parallel"] = 2; }, "expert parallelism is a training"},
            {"GDP head counts differ", [](Json& p) { p["gdp"]["n_v_heads"] = 12; }, "GDP query/key and value head counts"},
            {"no Householder factor", [](Json& p) { p["gdp"]["num_householder"] = 0; },
             "gdp.num_householder must be a positive integer"},
            {"no residual stream", [](Json& p) { p["residual"]["wide_residual"]["num_residuals"] = 0; },
             "residual.wide_residual.num_residuals must be a positive integer"},
            {"overlarge forget", [](Json& p) { p["residual"]["wide_residual"]["retention"]["max_forget"] = 1.1; },
             "residual.wide_residual.retention.max_forget must be in [0,1]"},
            {"dim not a multiple of 32", [](Json& p) { p["dim"] = 3000; }, "dim must be a multiple of 32"},
            {"top-k above the experts", [](Json& p) { p["moe"]["num_experts_per_tok"] = 513; },
             "moe.num_experts_per_tok exceeds moe.num_experts"},
            {"a pattern with an FFN first",
             [](Json& p) { p["hybrid_layer_pattern"] = std::string("E") + std::string(71, 'M'); },
             "hybrid_layer_pattern: expected mixers"},
            {"a negative size", [](Json& p) { p["dim"] = -3072; }, "dim must be a positive integer"},
            {"a zero routed scale", [](Json& p) { p["moe"]["routed_scale"] = 0.0; },
             "moe.routed_scale must be a positive finite FP32 value"},
        };
        for (const Broken& b : broken) {
            Json changed = base;
            b.change(changed["params"]);
            check_refused(text_refusal(changed), b.reason, b.name);
        }
        {
            Json other = base;
            other["architectures"] = Json::array({"Qwen3_5ForCausalLM"});
            check_refused(text_refusal(other), "expected {\"architectures\"", "another architecture");
            // A size written as a signed JSON integer reads as the unsigned literal does.
            Json signed_sizes = base;
            signed_sizes["params"]["dim"]           = static_cast<int>(3072);
            signed_sizes["params"]["gdp"]["n_qk_heads"] = static_cast<int>(24);
            const m5::TextConfig s = m5::parse_text_config(signed_sizes);
            check(s.hidden == 3072 && s.gdp.qk_heads == 24, "signed JSON integer sizes");
        }

        // The MTP component.
        const Json mtp_component = {{"architectures", {"MistralLarge5MTP"}}};
        const m5::MtpConfig mtp  = m5::parse_mtp_config(mtp_component, base);
        check(mtp.depth == 3 && mtp.topk == 2048 && mtp.index_heads == 4 && mtp.index_head_dim == 128 &&
                  mtp.index_norm_eps == 1e-6F && !mtp.fp8_kv_cache,
              "the MTP drafter's sizes (its keys 16-bit)");
        const auto mtp_refusal = [](const Json& component, const Json& text) {
            return refusal([&] { return m5::parse_mtp_config(component, text); });
        };
        check_refused(mtp_refusal(Json{{"architectures", {"MistralLarge5ForCausalLM"}}}, base), "MistralLarge5MTP",
                      "an MTP of another architecture");
        {
            Json changed = base;
            changed["params"]["mtp"]["dsa"]["fp8_kv_cache"] = 1;
            check_refused(mtp_refusal(mtp_component, changed), "mtp.dsa.fp8_kv_cache must be a boolean",
                          "a non-boolean MTP fp8_kv_cache");
            changed = base;
            changed["params"]["mtp"]["dsa"]["topk"] = 0;
            check_refused(mtp_refusal(mtp_component, changed), "mtp.dsa.topk must be a positive integer",
                          "an MTP top-k of 0");
        }

        // The vision component.
        const Json vision_component = {{"model_type", "pixtral"}, {"vision_encoder", base["params"]["vision_encoder"]}};
        const m5::VisionConfig v    = m5::parse_vision_config(vision_component);
        check(v.hidden == 2048 && v.intermediate == 6144 && v.layers == 30 && v.heads == 16 && v.patch == 14 &&
                  v.image_size == 1540 && v.max_image_size == 1540 && v.merge == 2 && v.channels == 3 &&
                  v.rope_theta == 10000.0F && v.image_token == 10 && v.image_break_token == 12 &&
                  v.image_end_token == 13 && v.head_dim() == 128 && v.patch_width() == 588,
              "the vision tower's sizes");
        const auto vision_refusal = [](const Json& component) {
            return refusal([&] { return m5::parse_vision_config(component); });
        };
        for (const char* key : {"mm_projector_id", "add_pre_mm_projector_layer_norm", "adapter_bias",
                                "projector_gelu_tanh_approximate", "num_channels", "spatial_merge_size"}) {
            Json changed = vision_component;
            changed["vision_encoder"][key] = "changed";
            check_refused(vision_refusal(changed), std::string("vision_encoder.") + key + " is \"changed\"",
                          std::string("a changed vision_encoder.") + key);
        }
        {
            Json changed = vision_component;
            changed["model_type"] = "siglip";
            check_refused(vision_refusal(changed), "expected {\"model_type\": \"pixtral\"", "another tower");
            changed = vision_component;
            changed["vision_encoder"]["num_attention_heads"] = 15;
            check_refused(vision_refusal(changed), "hidden_size must split into its heads",
                          "a hidden size that does not split into the heads");
            changed = vision_component;
            changed["vision_encoder"]["image_token_id"] = -1;
            check_refused(vision_refusal(changed), "image_token_id must be a token id", "a negative image token");
        }
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    if (g_failures != 0) {
        std::cerr << g_failures << " Mistral 5 config checks failed\n";
        return 1;
    }
    std::cout << "Mistral 5 text config: sizes, blocks and every refusal checked\n";
    return 0;
}
