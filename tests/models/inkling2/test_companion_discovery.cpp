// Automatic DFlash2 companion discovery (models/inkling2/config.h dflash2_companion_of) counts only a companion the
// load accepts, and the DSpark config check types every feature visit as an integer, the final state's included
// (host only). An unsupported companion beside the artifact would otherwise turn a plain-decode fallback into a
// startup refusal or make a lone usable companion look ambiguous.

#include "artifact/schema.h"
#include "models/inkling2/config.h"

#include <nlohmann/json.hpp>

#include <iostream>
#include <string>
#include <utility>

namespace {

using namespace infernix::models::inkling2;
using infernix::artifact::Directory;
using Json = nlohmann::json;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    }
}

// A small Inkling2Loop text config: 6 layers, the core 2..4 run twice (8 visits).
Json text_config() {
    return Json{{"architectures", {"Inkling2LoopForCausalLM"}},
                {"model_type", "inkling2_loop_text"},
                {"hidden_size", 2304},
                {"num_hidden_layers", 6},
                {"vocab_size", 64},
                {"num_attention_heads", 4},
                {"num_key_value_heads", 2},
                {"head_dim", 16},
                {"layer_types", {"sliding_attention", "sliding_attention", "full_attention", "sliding_attention",
                                 "sliding_attention", "full_attention"}},
                {"sliding_window", 8},
                {"relative_dim", 4},
                {"relative_extent", 8},
                {"qk_clip_threshold", 22.6},
                {"relative_clip_threshold", 8.0},
                {"log_scaling_alpha", 0.1},
                {"log_scaling_floor", 8192},
                {"conv_kernel_size", 4},
                {"attention_residual_block", 2},
                {"loop", {{"core_start", 2}, {"core_end", 4}, {"passes", 2}, {"message_rank", 8}}},
                {"num_experts", 4},
                {"num_experts_per_tok", 2},
                {"moe_intermediate_size", 32},
                {"route_scale", 8.0},
                {"gate_softcap", 4.0},
                {"up_softcap", 25.0},
                {"expert_formats", {"nvfp4_four_over_six", "nvfp4_four_over_six", "nvfp4_four_over_six",
                                    "nvfp4_four_over_six", "mxfp8", "mxfp8"}},
                {"final_logit_softcapping", 30.0},
                {"rms_norm_eps", 1e-6},
                {"max_position_embeddings", 4096},
                {"eos_token_id", 11}};
}

Directory target() {
    Directory out;
    out.components["text"].config = text_config();
    return out;
}

// Inkling 2 Mini's DFlash2 geometry (require_dflash2_kernel_geometry) on the small target, `window` the sliding window.
Directory companion(std::uint32_t window) {
    Json config = {{"architectures", {"DFlash2DraftModel"}},
                   {"model_type", "qwen3"},
                   {"hidden_size", 2304},
                   {"intermediate_size", 6912},
                   {"num_attention_heads", 32},
                   {"num_key_value_heads", 8},
                   {"head_dim", 128},
                   {"num_hidden_layers", 5},
                   {"max_position_embeddings", 4096},
                   {"rms_norm_eps", 1e-6},
                   {"rope_parameters", {{"rope_theta", 1.0e6}}},
                   {"layer_types", {"sliding_attention", "sliding_attention", "sliding_attention",
                                    "sliding_attention", "sliding_attention"}},
                   {"sliding_window", window},
                   {"dflash_config",
                    {{"target_layer_ids", {1, 3, 5, 8}},
                     {"mask_token_id", 3},
                     {"block_size", 8},
                     {"conv_kernel_size", 2},
                     {"conv_group_size", 16},
                     {"selector_rank", 256},
                     {"selector_top_k", 16},
                     {"final_logit_softcapping", 0.0},
                     {"selector_softcap_mode", "after_correction"}}},
                   {"target_config",
                    {{"architectures", {"Inkling2LoopForCausalLM"}},
                     {"hidden_size", 2304},
                     {"vocab_size", 64},
                     {"num_hidden_layers", 6},
                     {"visits", 8}}}};
    Directory out;
    out.companion = true;
    out.components["dflash2"].config = std::move(config);
    return out;
}

// A DSpark component of the small target; `last` the final feature visit as the config states it.
Directory with_dspark(const Json& last) {
    Directory out = target();
    out.components["dspark"].config = {{"architectures", {"Inkling2DSpark"}},
                                       {"hidden_size", 2304},
                                       {"num_hidden_layers", 3},
                                       {"num_attention_heads", 24},
                                       {"num_key_value_heads", 8},
                                       {"head_dim", 128},
                                       {"intermediate_size", 9216},
                                       {"layer_types", {"sliding_attention", "full_attention", "sliding_attention"}},
                                       {"sliding_window", 1024},
                                       {"rope_theta", 1.0e6},
                                       {"rms_norm_eps", 1e-6},
                                       {"block_size", 8},
                                       {"markov_rank", 256},
                                       {"target_layer_ids", {1, 3, 5, last}}};
    return out;
}

bool parses(const Directory& directory) {
    try {
        (void)parse_config(directory, {});
        return true;
    } catch (const infernix::artifact::ArtifactError&) { return false; }
}

} // namespace

int main() {
    const Directory main_artifact = target();
    check(dflash2_companion_of(companion(2048), main_artifact), "a companion of the kernels' geometry is discovered");
    check(!dflash2_companion_of(companion(4096), main_artifact),
          "a companion with a 4096-token window (outside the fused Ops) is not discovered");
    // An explicitly named companion keeps the load's specific refusal.
    bool named = false;
    try {
        const Directory odd = companion(4096);
        const Config config = parse_config(main_artifact, {});
        require_dflash2_kernel_geometry(parse_dflash2_config(odd, config.text), config.text);
    } catch (const infernix::artifact::ArtifactError& error) {
        named = std::string(error.what()).find("window 2048") != std::string::npos;
    }
    check(named, "an unsupported companion named explicitly is refused with the geometry error");

    check(parses(with_dspark(8)), "a DSpark config ending at the final visit parses");
    check(!parses(with_dspark(8.0)), "a floating-point final DSpark visit is refused even where DSpark is not selected");

    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "PASS\n";
    return 0;
}
