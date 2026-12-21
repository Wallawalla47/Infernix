#include "infernix/option_table.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <stdexcept>

namespace infernix {
namespace {

constexpr OptionModels kDense    = option_models(OptionModel::Qwen35Dense);
constexpr OptionModels kMoe      = option_models(OptionModel::Qwen35Moe);
constexpr OptionModels kMoeOff   = option_models(OptionModel::Qwen35MoeOffloaded);
constexpr OptionModels kFlash    = option_models(OptionModel::FlashNext);
constexpr OptionModels kQwen4Moe = option_models(OptionModel::Qwen4Moe);
constexpr OptionModels kInkling  = option_models(OptionModel::Inkling2);
constexpr OptionModels kMistral5 = option_models(OptionModel::Mistral5);
constexpr OptionModels kMuse     = option_models(OptionModel::MuseGlimmer);
// Models whose routed experts are, or may be, held off the GPU: the 122B, Flash-Next, Qwen4-35B-A3B (its FP8 artifact,
// and its NVFP4 ones with an expert option).
constexpr OptionModels kOffload = kMoeOff | kFlash | kQwen4Moe;

constexpr std::string_view kResidentExperts = "applies to models with offloaded experts; Inkling 2 keeps its experts in VRAM";
constexpr std::string_view kQwenPromptKernel =
    "selects a Qwen3.5 prompt-attention kernel; Inkling 2 has its own prompt route for every KV format";
constexpr std::string_view kMediaPipeline =
    "sizes the Qwen and Mistral 5 media pipeline; Inkling 2's frontend decodes each image without it";
constexpr std::string_view kNgramVolume = "configures Qwen3.8-Flash-Next's n-gram embedding volume";
constexpr std::string_view kQwenLoop =
    "applies a Looped Qwen adapter (Qwen3.8-27B, Qwen3.8-Flash-Next, Qwen4-35B-A3B); Inkling 2 takes none";

// The options that do not apply to every model, in the order a start checks them. Muse Glimmer's normalization
// (runtime/engine/muse_glimmer_instance.cpp) and infernix-serve refuse in their own words what it does not take: a row
// without it is what the launcher withholds.
constexpr std::array kRules = {
    OptionRule{"--weights", kMistral5, kQwenModels | kInkling, "requires Mistral 5",
               [](const EngineOptions& o) { return o.mistral5_weights != Mistral5Weights::Automatic; }},
    OptionRule{"--vision", kQwenModels | kInkling | kMistral5 | kMuse, 0, "", nullptr},
    OptionRule{"--vision-offload", kQwenModels | kInkling | kMistral5 | kMuse, 0, "", nullptr},
    OptionRule{"--vision-max-merged", kQwenModels | kInkling | kMistral5 | kMuse, 0, "", nullptr},
    OptionRule{"--prefix-cache-file", kQwenModels | kInkling | kMistral5 | kMuse, 0, "", nullptr},
    OptionRule{"--prefix-cache-save-mins", kQwenModels | kInkling | kMistral5 | kMuse, 0, "", nullptr},
    OptionRule{"--cache-taps-per-request", kQwenModels | kInkling | kMistral5 | kMuse, 0, "", nullptr},
    OptionRule{"--cache-tap-ladder", kQwenModels | kInkling | kMistral5 | kMuse, 0, "", nullptr},
    OptionRule{"--cache-next-turn-ms", kQwenModels | kInkling | kMistral5 | kMuse, 0, "", nullptr},
    OptionRule{"--cache-tap-min-gap", kQwenModels | kInkling | kMistral5 | kMuse, 0, "", nullptr},
    OptionRule{"--host-context-mib", kQwenModels | kInkling | kMistral5 | kMuse, 0, "", nullptr},
    OptionRule{"--ram-resize", kQwenModels | kInkling | kMistral5 | kMuse, 0, "", nullptr},
    OptionRule{"--ngram-min-match", kQwenModels | kInkling | kMistral5 | kMuse, 0, "", nullptr},
    // Adapters. LoRA: the dense Qwen3.5 models, Qwen4-35B-A3B, Inkling 2, Nano and Muse Glimmer; the 122B refuses it (offloaded experts,
    // validate_engine_options), the resident Qwen3.5 MoE and Flash-Next at their binding.
    OptionRule{"--dynamic-lora", kQwen35Models | kQwen4Models | kInkling | kMuse | kMistral5, 0, "", nullptr},
    OptionRule{"--ablation-gate", kQwen35Models | kQwen4Models | kInkling | kMuse | kMistral5, 0, "", nullptr},
    OptionRule{"--lora", kQwenModels | kInkling | kMistral5 | kMuse, 0, "", nullptr},
    // The Looped Qwen adapters (docs/looped-qwen.md): the Qwen3.8-27B's with its pass controls, Flash-Next's and
    // Qwen4-35B-A3B's at a fixed depth (the prompt split only on Qwen4-35B-A3B, whose adapter has no low-rank
    // updates). The 122B refuses them (validate_engine_options), the resident Qwen3.5 MoE at its load.
    OptionRule{"--loop-adapter", kDense | kFlash | kQwen4Moe, kInkling, kQwenLoop,
               [](const EngineOptions& o) { return !o.loop_adapter_path.empty(); }},
    OptionRule{"--loop-passes", kDense | kFlash | kQwen4Moe, kInkling, kQwenLoop,
               [](const EngineOptions& o) { return o.loop_passes != 0; }},
    OptionRule{"--loop-default-passes", kDense, kInkling, kQwenLoop,
               [](const EngineOptions& o) { return o.loop_default_passes != 0; }},
    OptionRule{"--loop-cd-omega", kDense, kInkling, kQwenLoop, [](const EngineOptions& o) { return o.loop_cd_omega != 0.0F; }},
    OptionRule{"--loop-prompt-split", kQwen4Moe, kInkling, kQwenLoop, [](const EngineOptions& o) { return o.loop_prompt_split; }},
    // Inkling 2's own weights and windows.
    OptionRule{"--q8-weights", kInkling, kQwenModels, "applies to Inkling 2 artifacts only",
               [](const EngineOptions& o) { return o.q8_weights; }},
    OptionRule{"--kv-window-dtype", kInkling, kQwenModels, "applies to Inkling 2 artifacts only (their sliding windows)",
               [](const EngineOptions& o) { return o.kv_window_cache.has_value(); }},
    // The Qwen3.5 prompt-attention choices.
    OptionRule{"--use-original-int8-prefill-kernel", kQwen35Models, kInkling, kQwenPromptKernel,
               [](const EngineOptions& o) { return o.original_int8_prefill_kernel; }},
    OptionRule{"--use-original-nvfp4-prefill-kernel", kQwen35Models, kInkling, kQwenPromptKernel,
               [](const EngineOptions& o) { return o.original_nvfp4_prefill_kernel; }},
    OptionRule{"--prefill-split-workspace-mib", kQwen35Models, kInkling,
               "sizes the Qwen3.5 prompt-attention split; Inkling 2's prompt attention takes no split workspace",
               [](const EngineOptions& o) { return o.prefill_split_workspace_mib != kDefaultPrefillSplitWorkspaceMiB; }},
    // Routed experts held off the GPU. --expert-tail-skip is also refused on the resident Qwen3.5 models
    // (validate_engine_options).
    OptionRule{"--expert-tail-skip", kOffload | kMistral5, kInkling, kResidentExperts,
               [](const EngineOptions& o) { return o.expert_tail_skip != 0; }},
    OptionRule{"--expert-ram-mib", kOffload | kMistral5, kInkling, kResidentExperts,
               [](const EngineOptions& o) { return o.expert_ram_bytes.has_value(); }},
    OptionRule{"--expert-ram-layout", kOffload | kMistral5, kInkling, kResidentExperts,
               [](const EngineOptions& o) { return o.expert_ram_layout.has_value(); }},
    OptionRule{"--expert-csf", kOffload, kInkling, kResidentExperts, [](const EngineOptions& o) { return o.expert_csf; }},
    OptionRule{"--expert-pin-mib", kOffload | kMistral5, kInkling, kResidentExperts,
               [](const EngineOptions& o) { return o.expert_pin_bytes.has_value(); }},
    // --expert-state FILE cannot be told from infernix-serve's and the CLI's default path in Engine options: the
    // server refuses it (serve::refuse_unsupported_options).
    OptionRule{"--expert-state", kOffload | kMistral5, kInkling, kResidentExperts, [](const EngineOptions& o) { return o.expert_state_off; }},
    OptionRule{"--expert-stripe", kOffload | kMistral5, kInkling, kResidentExperts,
               [](const EngineOptions& o) { return !o.expert_stripe_path.empty(); }},
    OptionRule{"--route-trace", kOffload | kMistral5, kInkling, kResidentExperts,
               [](const EngineOptions& o) { return !o.route_trace_path.empty(); }},
    // Qwen4 and Mistral 5 read stored CPU rates (EngineOptions::cpu_rates_saved). The offloaded Qwen3.5 MoE settles
    // its CPU team's rates on every start, and the resident models have no CPU team. A front end's own option
    // (refuse_given_options): its default cannot be told from a given value in Engine options.
    OptionRule{"--cpu-rates", kQwen4Models | kMistral5, kQwen35Models | kInkling,
               "requires a Qwen4 or Mistral 5 CPU expert team",
               nullptr},
    // The prefix caches and their cost model.
    // Only the Qwen3.5 start resolves the registry; the Qwen4 family and Inkling 2 rank cache entries with fixed rates
    // of their own, so a preset file would be accepted and never read.
    OptionRule{"--context-cost-presets", kQwen35Models, kQwen4Models | kInkling,
               "calibrates the Qwen3.5 prefix cache's measured cost model; the Qwen4 family and Inkling 2 weigh a "
               "prefix read against a re-prefill with a fixed fit of their own rates, which presets do not calibrate",
               [](const EngineOptions& o) { return !o.context_cost.preset_path.empty(); }},
    // The Qwen4 family and Inkling 2 keep snapshot state exact, without Device slots or tool-call holds (each family's
    // normalization refuses these in its own words).
    OptionRule{"--cache-host-state", kQwen35Models, 0, "", nullptr},
    OptionRule{"--device-snapshot-slots", kQwen35Models, 0, "", nullptr},
    OptionRule{"--cache-tool-hold-secs", kQwen35Models | kMistral5, 0, "", nullptr},
    // The media pipeline (models/media_cache.h).
    OptionRule{"--media-cache-mib", kQwenModels | kMistral5, kInkling, kMediaPipeline,
               [](const EngineOptions& o) { return o.media_cache_bytes != kDefaultMediaCacheBytes; }},
    OptionRule{"--media-live-mib", kQwenModels | kMistral5 | kMuse, kInkling, kMediaPipeline,
               [](const EngineOptions& o) { return o.media_live_bytes != kDefaultMediaLiveBytes; }},
    OptionRule{"--media-preprocess-threads", kQwenModels | kMistral5, kInkling, kMediaPipeline,
               [](const EngineOptions& o) { return o.media_preprocess_threads != 0; }},
    // Qwen4's n-gram embedding volume.
    OptionRule{"--ngram-volume", kQwen4Models, kInkling, kNgramVolume,
               [](const EngineOptions& o) { return !o.ngram_volume_path.empty(); }},
    OptionRule{"--ngram-residency", kQwen4Models, kInkling, kNgramVolume,
               [](const EngineOptions& o) { return o.ngram_residency != NgramResidency::Auto; }},
    // The Qwen3.5 cross-request n-gram archive (the Qwen4 family and Inkling 2 refuse it in their own words).
    OptionRule{"--ngram-archive-mib", kQwen35Models | kMuse, 0, "", nullptr},
    OptionRule{"--ngram-session-mib", kQwen35Models | kMuse, 0, "", nullptr},
    OptionRule{"--ngram-native-sessions", kQwen35Models, 0, "", nullptr},
    // Memory: Flash-Next pins no embedding (it reads none on the host), and the offloaded Qwen3.5 pins it anyway.
    OptionRule{"--embedding-host", kDense | kMoe | kInkling | kMuse, 0, "", nullptr},
    // Numerics and routes. Inkling 2 has no RoPE (it refuses YaRN) and no head screens; the Qwen3.5 MoE heads have no
    // screen. Inkling 2's fast paths are registered by its configuration, not selected by name in the launcher.
    OptionRule{"--rope-yarn-factor", kQwenModels, 0, "", nullptr},
    OptionRule{"--no-head-screens", kDense | kQwen4Models | kMistral5 | kMuse, 0, "", nullptr},
    OptionRule{"--fast-path", kQwenModels | kMistral5 | kMuse, 0, "", nullptr},
    OptionRule{"--no-fast-path", kQwenModels | kMistral5 | kMuse, 0, "", nullptr},
    // Muse Glimmer's checkpoint fixes its arithmetic (no --a8-activations).
    OptionRule{"--kv-dtype", kQwenModels | kInkling | kMistral5 | kMuse, 0, "", nullptr},
    OptionRule{"--logits-dtype", kQwenModels | kInkling | kMistral5 | kMuse, 0, "", nullptr},
    OptionRule{"--lossless", kQwenModels | kInkling | kMistral5 | kMuse, 0, "", nullptr},
    OptionRule{"--a8-activations", kQwenModels | kInkling | kMistral5, 0, "", nullptr},
    OptionRule{"--chat-template", kQwenModels | kInkling | kMistral5 | kMuse, 0, "", nullptr},
    // The Qwen4 family runs its decode rounds as CUDA graphs (validate_engine_options).
    OptionRule{"--no-cuda-graph", kQwen35Models | kInkling | kMistral5 | kMuse, 0, "", nullptr},
    // Speculative decoding: DFlash2 companions (Flash-Next, Qwen4-35B-A3B, Inkling 2) and DSpine (the dense 27B); one
    // drafter's min-p cut on the Qwen families; the refusal gate (Inkling 2, the dense 27B, the Qwen4 family, Nano, Muse Glimmer).
    OptionRule{"--draft-model", kDense | kQwen4Models | kInkling | kMuse, 0, "", nullptr},
    OptionRule{"--spec-min-p", kQwenModels | kMistral5, 0, "", nullptr},
    OptionRule{"--dynamic-ablation", kDense | kQwen4Models | kInkling | kMistral5 | kMuse, 0, "", nullptr},
    // Muse Glimmer drafts in chains: with its companion, and copies of the request's own text.
    OptionRule{"--draft-tree-nodes", kQwenModels | kInkling | kMistral5 | kMuse, 0, "", nullptr},
    OptionRule{"--draft-tree-paths", kQwenModels | kInkling | kMistral5 | kMuse, 0, "", nullptr},
    OptionRule{"--ngram-draft-tokens", kQwenModels | kInkling | kMistral5 | kMuse, 0, "", nullptr},
    OptionRule{"--ngram-tree-nodes", kQwenModels | kInkling | kMistral5 | kMuse, 0, "", nullptr},
    OptionRule{"--ablate", kQwenModels | kInkling | kMistral5 | kMuse, 0, "", nullptr},
    // infernix-serve's own (thinking and tools): Inkling 2's template has an effort instead of preserve_thinking, its
    // output session has no loop guard or tolerant tool-call parsing, and its constrained tool route has no
    // parameter-name policy. The server checks them (serve::refuse_unsupported_options).
    OptionRule{"--preserve-thinking", kQwenModels, kInkling,
               "is a Qwen chat template option; Inkling 2's template renders the history's reasoning as given", nullptr},
    OptionRule{"--tolerant-tool-calls", kQwenModels | kMistral5, kInkling,
               "on recovers malformed Qwen tool calls; Inkling 2's tool-call parser has no tolerant mode", nullptr},
    OptionRule{"--tool-parameter-names", kQwenModels | kMistral5, kInkling,
               "declared limits the Qwen constrained tool route's parameter names; Inkling 2's constrained route has no "
               "such policy",
               nullptr},
    OptionRule{"--reasoning-loop", kQwenModels | kMistral5 | kMuse, kInkling,
               "stop and conclude: Inkling 2 has no reasoning-loop guard (use off)", nullptr},
};

static_assert([] {
    for (const OptionRule& rule : kRules) {
        if ((rule.applies & rule.enforced) != 0) { return false; }
    }
    return true;
}(), "an option is enforced on a model it applies to");

constexpr std::array<std::string_view, kOptionModels> kNames = {"qwen35-dense", "qwen35-moe", "qwen35-moe-offloaded",
                                                                "flash-next",   "qwen4-moe",  "inkling2",
                                                                "mistral5",     "muse-glimmer"};

} // namespace

std::string_view option_model_name(OptionModel model) noexcept { return kNames[static_cast<std::size_t>(model)]; }

std::span<const OptionRule> option_rules() noexcept { return kRules; }

const OptionRule* option_rule(std::string_view flag) noexcept {
    const auto it = std::find_if(kRules.begin(), kRules.end(), [&](const OptionRule& rule) { return rule.flag == flag; });
    return it == kRules.end() ? nullptr : &*it;
}

bool option_applies(std::string_view flag, OptionModel model) noexcept {
    const OptionRule* rule = option_rule(flag);
    return rule == nullptr || (rule->applies & option_models(model)) != 0;
}

void refuse_inapplicable_options(const EngineOptions& options, OptionModels possible, std::string_view prefix) {
    for (const OptionRule& rule : kRules) {
        if (rule.given == nullptr || (rule.applies & possible) != 0 || (rule.enforced & possible) != possible) { continue; }
        if (rule.given(options)) {
            throw std::invalid_argument(std::string(prefix) + std::string(rule.flag) + " " + std::string(rule.why));
        }
    }
}

void refuse_given_options(std::span<const GivenOption> options, OptionModels possible, std::string_view prefix) {
    for (const GivenOption& option : options) {
        const OptionRule* rule = option_rule(option.flag);
        if (option.given && rule != nullptr && (rule->applies & possible) == 0 && (rule->enforced & possible) == possible) {
            throw std::invalid_argument(std::string(prefix) + std::string(option.flag) + " " + std::string(rule->why));
        }
    }
}

std::string option_table_json() {
    nlohmann::ordered_json models = nlohmann::ordered_json::array();
    for (const std::string_view name : kNames) { models.push_back(name); }
    nlohmann::ordered_json rules = nlohmann::ordered_json::array();
    for (const OptionRule& rule : kRules) {
        nlohmann::ordered_json applies = nlohmann::ordered_json::array();
        for (std::size_t m = 0; m < kOptionModels; ++m) {
            if ((rule.applies & (OptionModels{1} << m)) != 0) { applies.push_back(kNames[m]); }
        }
        rules.push_back({{"flag", rule.flag}, {"applies", applies}, {"why", rule.why}});
    }
    return nlohmann::ordered_json{{"models", models}, {"options", rules}}.dump(1);
}

} // namespace infernix
