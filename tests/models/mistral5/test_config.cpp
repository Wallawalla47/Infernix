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

bool refused(const Json& config) {
    try {
        (void)m5::parse_text_config(config);
    } catch (const std::invalid_argument&) { return true; }
    return false;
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
                  c.residual_streams == 3 && c.mtp_depth == 3,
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
            "mtp.norm_strategy", "mtp.dspark", "mtp.ragged_attention"};
        for (const char* path : choices) {
            Json changed = base;
            *at(changed["params"], path) = "changed";
            check(refused(changed), std::string("a changed ") + path + " must be refused");
        }
        {
            Json missing = base;
            missing["params"].erase("yarn");
            check(refused(missing), "a missing yarn must be refused");
        }
        // Structural rules.
        const std::vector<std::pair<std::string, std::function<void(Json&)>>> broken = {
            {"n_layers != pattern length", [](Json& p) { p["n_layers"] = 71; }},
            {"sharing off at a sparse-MQA mixer",
             [&](Json& p) {
                 std::string s = p["dsa"]["sharing"].get<std::string>();
                 s.replace(s.find("full"), 4, "off");
                 p["dsa"]["sharing"] = s;
             }},
            {"sharing with too few positions", [](Json& p) { p["dsa"]["sharing"] = "off,full"; }},
            {"two KV heads", [](Json& p) { p["n_kv_heads"] = 2; }},
            {"expert parallelism", [](Json& p) { p["moe"]["expert_parallel"] = 2; }},
            {"GDP head counts differ", [](Json& p) { p["gdp"]["n_v_heads"] = 12; }},
            {"no Householder factor", [](Json& p) { p["gdp"]["num_householder"] = 0; }},
            {"no residual stream", [](Json& p) { p["residual"]["wide_residual"]["num_residuals"] = 0; }},
            {"dim not a multiple of 32", [](Json& p) { p["dim"] = 3000; }},
            {"top-k above the experts", [](Json& p) { p["moe"]["num_experts_per_tok"] = 513; }},
            {"a pattern with an FFN first", [](Json& p) { p["hybrid_layer_pattern"] = std::string("E") + std::string(71, 'M'); }},
            {"a negative size", [](Json& p) { p["dim"] = -3072; }},
            {"a zero routed scale", [](Json& p) { p["moe"]["routed_scale"] = 0.0; }},
        };
        for (const auto& [name, change] : broken) {
            Json changed = base;
            change(changed["params"]);
            check(refused(changed), name + " must be refused");
        }
        Json other = base;
        other["architectures"] = Json::array({"Qwen3_5ForCausalLM"});
        check(refused(other), "another architecture must be refused");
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
