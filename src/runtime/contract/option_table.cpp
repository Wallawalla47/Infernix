#include "infernix/option_table.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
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
constexpr OptionModels kAll      = kQwenModels | kInkling | kMistral5 | kMuse;
// Models whose routed experts are, or may be, held off the GPU: the 122B, Flash-Next, Qwen4-35B-A3B (its FP8 artifact,
// and its NVFP4 ones with an expert option) and Mistral 5 Nano.
constexpr OptionModels kOffload = kMoeOff | kFlash | kQwen4Moe | kMistral5;

constexpr std::string_view kOffloadedExperts = "applies to models with offloaded experts";
constexpr std::string_view kDenseWeights     = "requires Mistral 5 or Qwen4-35B-A3B";
constexpr std::string_view kQwenPromptKernel = "selects a Qwen3.5 prompt-attention kernel";
constexpr std::string_view kMediaPipeline    = "sizes the media pipeline of the Qwen models, Mistral 5 and Muse Glimmer 1.5";
constexpr std::string_view kNgramVolume      = "configures the Qwen4 models' n-gram embedding volume";
constexpr std::string_view kNgramArchive =
    "sizes the cross-request n-gram archive, which this model does not have (its copies come from the request's own "
    "history: --ngram-draft-tokens)";
constexpr std::string_view kQwenLoop =
    "applies a Looped Qwen adapter (Qwen3.8-27B, Qwen3.8-Flash-Next, Qwen4-35B-A3B)";

// The options that do not apply to every model, in the order a start checks them: {flag, applies, enforced, why, given,
// passes}. Where a kind is in none of the three masks its start refuses the option in its own words, or by another
// option it needs.
constexpr std::array kRules = {
    // Flash-Next refuses it at its start, which first learns there which Qwen4 model the artifact holds (construct_qwen4).
    OptionRule{"--weights", kMistral5 | kQwen4Moe, kQwen35Models | kInkling | kMuse, kDenseWeights,
               [](const EngineOptions& o) { return o.dense_weights != DenseWeights::Automatic; }, kFlash},
    OptionRule{"--vision", kAll, 0, "", nullptr},
    OptionRule{"--vision-offload", kAll, 0, "", nullptr},
    OptionRule{"--vision-max-merged", kQwenModels | kInkling | kMistral5, kMuse,
               "bounds an image's tokens, which this model's processor fixes at 4096",
               [](const EngineOptions& o) { return o.vision_max_merged_tokens != 32768 && o.vision_max_merged_tokens != 0; }},
    OptionRule{"--prefix-cache-file", kAll, 0, "", nullptr},
    OptionRule{"--prefix-cache-save-mins", kAll, 0, "", nullptr},
    OptionRule{"--cache-taps-per-request", kAll, 0, "", nullptr},
    OptionRule{"--cache-tap-ladder", kAll, 0, "", nullptr},
    OptionRule{"--cache-next-turn-ms", kAll, 0, "", nullptr},
    OptionRule{"--cache-tap-min-gap", kAll, 0, "", nullptr},
    OptionRule{"--host-context-mib", kAll, 0, "", nullptr},
    OptionRule{"--ram-resize", kAll, 0, "", nullptr},
    OptionRule{"--ngram-min-match", kAll, 0, "", nullptr},
    // Adapters. LoRA: the dense Qwen3.5 models, Qwen4-35B-A3B, Inkling 2, Nano and Muse Glimmer; the 122B refuses it (offloaded experts,
    // validate_engine_options), the resident Qwen3.5 MoE and Flash-Next at their binding.
    OptionRule{"--dynamic-lora", kAll, 0, "", nullptr},
    OptionRule{"--ablation-gate", kAll, 0, "", nullptr},
    OptionRule{"--lora", kAll, 0, "", nullptr},
    // The Looped Qwen adapters (docs/looped-qwen.md): the Qwen3.8-27B's with its pass controls, Flash-Next's and
    // Qwen4-35B-A3B's at a fixed depth (the prompt split only on Qwen4-35B-A3B, whose adapter has no low-rank
    // updates). The 122B refuses them (validate_engine_options), the resident Qwen3.5 MoE and an unread pass control at
    // the load.
    OptionRule{"--loop-adapter", kDense | kFlash | kQwen4Moe, kInkling | kMistral5 | kMuse, kQwenLoop,
               [](const EngineOptions& o) { return !o.loop_adapter_path.empty(); }, kMoe},
    OptionRule{"--loop-passes", kDense | kFlash | kQwen4Moe, kInkling | kMistral5 | kMuse, kQwenLoop,
               [](const EngineOptions& o) { return o.loop_passes != 0; }, kMoe},
    OptionRule{"--loop-default-passes", kDense, kInkling | kMistral5 | kMuse, kQwenLoop,
               [](const EngineOptions& o) { return o.loop_default_passes != 0; }, kMoe | kQwen4Models},
    OptionRule{"--loop-cd-omega", kDense, kInkling | kMistral5 | kMuse, kQwenLoop,
               [](const EngineOptions& o) { return o.loop_cd_omega != 0.0F; }, kMoe | kQwen4Models},
    OptionRule{"--loop-prompt-split", kQwen4Moe, kInkling | kMistral5 | kMuse, kQwenLoop,
               [](const EngineOptions& o) { return o.loop_prompt_split; }, kDense | kMoe | kFlash},
    // Inkling 2's own weights and windows. Muse Glimmer takes --kv-window-dtype bf16, the format its windows have.
    OptionRule{"--q8-weights", kInkling, kQwenModels | kMistral5 | kMuse, "applies to Inkling 2 artifacts only",
               [](const EngineOptions& o) { return o.q8_weights; }},
    OptionRule{"--kv-window-dtype", kInkling, kQwenModels | kMistral5, "applies to Inkling 2 artifacts only (their sliding windows)",
               [](const EngineOptions& o) { return o.kv_window_cache.has_value(); }},
    // The Qwen3.5 prompt-attention choices.
    OptionRule{"--use-original-int8-prefill-kernel", kQwen35Models, kInkling | kMistral5 | kMuse, kQwenPromptKernel,
               [](const EngineOptions& o) { return o.original_int8_prefill_kernel; }, kQwen4Models},
    OptionRule{"--use-original-nvfp4-prefill-kernel", kQwen35Models, kInkling | kMistral5 | kMuse, kQwenPromptKernel,
               [](const EngineOptions& o) { return o.original_nvfp4_prefill_kernel; }, kQwen4Models},
    OptionRule{"--prefill-split-workspace-mib", kQwen35Models, kInkling | kMistral5 | kMuse,
               "sizes the Qwen3.5 prompt-attention split; this model's prompt attention takes no split workspace",
               [](const EngineOptions& o) { return o.prefill_split_workspace_mib != kDefaultPrefillSplitWorkspaceMiB; }, kQwen4Models},
    // Routed experts held off the GPU. --expert-tail-skip is also refused on the resident Qwen3.5 models
    // (validate_engine_options).
    OptionRule{"--expert-tail-skip", kOffload, kInkling | kMuse, kOffloadedExperts,
               [](const EngineOptions& o) { return o.expert_tail_skip != 0; }},
    OptionRule{"--expert-ram-mib", kOffload, kInkling | kMuse, kOffloadedExperts,
               [](const EngineOptions& o) { return o.expert_ram_bytes.has_value(); }, kDense | kMoe},
    OptionRule{"--expert-ram-layout", kOffload, kInkling | kMuse, kOffloadedExperts,
               [](const EngineOptions& o) { return o.expert_ram_layout.has_value(); }, kDense | kMoe},
    OptionRule{"--expert-csf", kOffload & ~kMistral5, kInkling | kMistral5 | kMuse, "applies to models with offloaded NVFP4 experts",
               [](const EngineOptions& o) { return o.expert_csf; }, kDense | kMoe},
    OptionRule{"--expert-pin-mib", kOffload, kInkling | kMuse, kOffloadedExperts,
               [](const EngineOptions& o) { return o.expert_pin_bytes.has_value(); }, kDense | kMoe},
    // --expert-state FILE cannot be told from infernix-serve's and the CLI's default path in Engine options: the
    // front ends refuse it (refuse_given_options).
    OptionRule{"--expert-state", kOffload, kInkling | kMuse, kOffloadedExperts, [](const EngineOptions& o) { return o.expert_state_off; },
               kDense | kMoe},
    OptionRule{"--expert-stripe", kOffload, kInkling | kMuse, kOffloadedExperts,
               [](const EngineOptions& o) { return !o.expert_stripe_path.empty(); }, kDense | kMoe},
    OptionRule{"--route-trace", kOffload, kInkling | kMuse, kOffloadedExperts,
               [](const EngineOptions& o) { return !o.route_trace_path.empty(); }, kDense | kMoe},
    // Qwen4 and Mistral 5 read stored CPU rates (EngineOptions::cpu_rates_saved). The offloaded Qwen3.5 MoE settles
    // its CPU team's rates on every start, and the resident models have no CPU team. A front end's own option
    // (refuse_given_options): its default cannot be told from a given value in Engine options.
    OptionRule{"--cpu-rates", kQwen4Models | kMistral5, kQwen35Models | kInkling | kMuse,
               "requires a Qwen4 or Mistral 5 CPU expert team",
               nullptr},
    // The prefix caches and their cost model.
    // Only the Qwen3.5 start resolves the registry; the other models rank cache entries with fixed rates of their own,
    // so a preset file would be accepted and never read.
    OptionRule{"--context-cost-presets", kQwen35Models, kQwen4Models | kInkling | kMistral5 | kMuse,
               "calibrates the Qwen3.5 prefix cache's measured cost model; this model weighs a prefix read against a "
               "re-prefill with a fixed fit of its own rates, which presets do not calibrate",
               [](const EngineOptions& o) { return !o.context_cost.preset_path.empty(); }},
    // Only the Qwen3.5 cache has Device snapshot slots and rounded Host state. The Qwen4 family refuses these in its own
    // words.
    OptionRule{"--cache-host-state", kQwen35Models, kInkling | kMistral5 | kMuse,
               "rounds the Qwen3.5 prefix cache's Host state; this model's keeps snapshot state exact (fp32)",
               [](const EngineOptions& o) { return o.context_cache.hybrid.host_state_precision != HybridHostStatePrecision::Fp32; }},
    OptionRule{"--device-snapshot-slots", kQwen35Models, kInkling | kMistral5 | kMuse,
               "sizes the Qwen3.5 prefix cache's Device snapshots; this model's cache has no Device snapshot slots",
               [](const EngineOptions& o) { return o.context_cache.hybrid.device_snapshot_slots.value_or(0U) != 0; }},
    // The media pipeline (models/media_cache.h).
    OptionRule{"--media-cache-mib", kQwenModels | kMistral5 | kMuse, kInkling, kMediaPipeline,
               [](const EngineOptions& o) { return o.media_cache_bytes != kDefaultMediaCacheBytes; }},
    OptionRule{"--media-live-mib", kQwenModels | kMistral5 | kMuse, kInkling, kMediaPipeline,
               [](const EngineOptions& o) { return o.media_live_bytes != kDefaultMediaLiveBytes; }},
    OptionRule{"--media-preprocess-threads", kQwenModels | kMistral5 | kMuse, kInkling, kMediaPipeline,
               [](const EngineOptions& o) { return o.media_preprocess_threads != 0; }},
    // Qwen4's n-gram embedding volume.
    OptionRule{"--ngram-volume", kQwen4Models, kInkling | kMistral5 | kMuse, kNgramVolume,
               [](const EngineOptions& o) { return !o.ngram_volume_path.empty(); }, kQwen35Models},
    OptionRule{"--ngram-residency", kQwen4Models, kInkling | kMistral5 | kMuse, kNgramVolume,
               [](const EngineOptions& o) { return o.ngram_residency != NgramResidency::Auto; }, kQwen35Models},
    // The cross-request n-gram archive. Resolved options carry a session size of 0 where there is none.
    OptionRule{"--ngram-archive-mib", kQwen35Models | kMuse, kInkling | kMistral5, kNgramArchive,
               [](const EngineOptions& o) { return o.speculative.ngram_archive_bytes != 0; }, kQwen4Models},
    OptionRule{"--ngram-session-mib", kQwen35Models | kMuse, kInkling | kMistral5, kNgramArchive,
               [](const EngineOptions& o) {
                   return o.speculative.ngram_session_bytes != 0 &&
                          o.speculative.ngram_session_bytes != SpeculativeOptions{}.ngram_session_bytes;
               },
               kQwen4Models},
    OptionRule{"--ngram-native-sessions", kQwen35Models, kInkling | kMistral5 | kMuse,
               "keeps the Qwen3.5 n-gram archive's sources across a conversation's compaction", nullptr, kQwen4Models},
    // Memory: Flash-Next pins no embedding (it reads none on the host), and the offloaded Qwen3.5 pins it anyway.
    // The models with offloaded experts always keep the embedding there: the option asks for what their start does.
    OptionRule{"--embedding-host", kDense | kMoe | kInkling | kMuse, 0, "applies where the token embedding would be in VRAM; this model always keeps it in host memory",
               nullptr, kMoeOff | kQwen4Models | kMistral5},
    // Numerics and routes. The Qwen3.5 MoE heads have no screen. Inkling 2's fast paths are registered by its
    // configuration: its start takes their names, and the launcher does not offer them.
    OptionRule{"--rope-yarn-factor", kQwenModels, kInkling | kMistral5 | kMuse,
               "extends the Qwen models' RoPE; this model reaches 1,048,576 positions without it",
               [](const EngineOptions& o) { return o.rope_yarn_factor != 1.0F; }},
    OptionRule{"--no-head-screens", kDense | kQwen4Models | kInkling | kMistral5 | kMuse, 0, "", nullptr, kMoe | kMoeOff},
    OptionRule{"--fast-path", kAll & ~kInkling, 0, "", nullptr, kInkling},
    OptionRule{"--no-fast-path", kAll & ~kInkling, 0, "", nullptr, kInkling},
    OptionRule{"--kv-dtype", kAll, 0, "", nullptr},
    OptionRule{"--logits-dtype", kAll, 0, "", nullptr},
    OptionRule{"--lossless", kAll, 0, "", nullptr},
    OptionRule{"--a8-activations", kAll, 0, "", nullptr},
    OptionRule{"--chat-template", kAll, 0, "", nullptr},
    // The Qwen4 family runs its decode rounds as CUDA graphs (validate_engine_options).
    OptionRule{"--no-cuda-graph", kAll & ~kQwen4Models, 0, "", nullptr},
    // Speculative decoding: DFlash2 companions (Flash-Next, Qwen4-35B-A3B, Inkling 2) and DSpine (the dense 27B); one
    // drafter's min-p cut on the Qwen families and Nano; the refusal gate (Inkling 2, the dense 27B, the Qwen4 family, Nano, Muse Glimmer).
    OptionRule{"--draft-model", kDense | kQwen4Models | kInkling | kMuse, 0, "", nullptr, kMoe | kMoeOff},
    OptionRule{"--spec-min-p", kQwenModels | kMistral5, kInkling | kMuse, "cuts the MTP and Qwen drafters' rounds; this model's drafters draft --draft-tokens",
               [](const EngineOptions& o) { return o.speculative.draft_min_p.has_value(); }},
    OptionRule{"--dynamic-ablation", kAll & ~(kMoe | kMoeOff), 0, "", nullptr, kMoe | kMoeOff},
    OptionRule{"--draft-tree-nodes", kAll, 0, "", nullptr},
    // Muse Glimmer's round is one tree a request, of its drafter's candidates and its copies together.
    OptionRule{"--draft-tree-paths", kAll & ~kMuse, kMuse, "bounds a tree's paths; this model's trees have as many as pay",
               [](const EngineOptions& o) {
                   return o.speculative.draft_tree_paths != 0 &&
                          o.speculative.draft_tree_paths != SpeculativeOptions{}.draft_tree_paths;
               }},
    OptionRule{"--ngram-draft-tokens", kAll, 0, "", nullptr},
    OptionRule{"--ngram-tree-nodes", kAll & ~kMuse, kMuse, "sizes a tree of copies alone; this model's trees already hold them",
               [](const EngineOptions& o) { return o.speculative.ngram_tree_nodes != 0; }},
    OptionRule{"--ablate", kAll, 0, "", nullptr},
    // infernix-serve's own (thinking and tools), which it checks (serve::refuse_unsupported_options): Inkling 2's and
    // Muse Glimmer's templates have an effort instead of preserve_thinking, and their parsers no parameter-name policy
    // (Inkling 2's no tolerant mode either). Mistral 5's encoding always keeps the history's reasoning.
    OptionRule{"--preserve-thinking", kQwenModels, kInkling | kMuse, "is a Qwen chat template option", nullptr, kMistral5},
    OptionRule{"--tolerant-tool-calls", kAll & ~kInkling, kInkling,
               "on recovers malformed tool calls; this model's tool-call parser has no tolerant mode", nullptr},
    OptionRule{"--tool-parameter-names", kQwenModels | kMistral5, kInkling | kMuse,
               "declared limits the constrained tool route's parameter names; this model's has no such policy", nullptr},
    OptionRule{"--reasoning-loop", kAll & ~kInkling, kInkling, "stop and conclude: this model has no reasoning-loop guard (use off)", nullptr},
    OptionRule{"--no-thinking", kAll & ~kMistral5, kMistral5,
               "and --reasoning-effort none would refuse every request: this model has no reasoning-off mode (use --reasoning-effort "
               "low, its fastest effort)", nullptr},
};

static_assert([] {
    for (const OptionRule& rule : kRules) {
        if ((rule.applies & rule.enforced) != 0 || (rule.applies & rule.passes) != 0 || (rule.enforced & rule.passes) != 0) { return false; }
        if (rule.enforced != 0 && rule.why.empty()) { return false; }
    }
    return true;
}(), "a kind is in one of an option's masks at most, and a refusal says why");

} // namespace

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

std::vector<std::string> options_without_effect(const EngineOptions& options, OptionModels possible) {
    std::vector<std::string> out;
    for (const OptionRule& rule : kRules) {
        if (rule.given == nullptr || (rule.applies & possible) != 0 || (rule.passes & possible) != possible) { continue; }
        if (rule.given(options)) { out.push_back(std::string(rule.flag) + " has no effect on this model: it " + std::string(rule.why)); }
    }
    return out;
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
    using Json  = nlohmann::ordered_json;
    Json models = Json::array(), kinds = Json::array();
    for (const ModelKind& kind : kModelKinds) {
        models.push_back(kind.name);
        kinds.push_back({{"name", kind.name},
                         {"model_type", kind.model_type},
                         {"architecture", kind.architecture},
                         {"offloaded_experts", kind.offloaded_experts}});
    }
    Json rules = Json::array();
    for (const OptionRule& rule : kRules) {
        Json applies = Json::array();
        for (const ModelKind& kind : kModelKinds) {
            if ((rule.applies & option_models(kind.model)) != 0) { applies.push_back(kind.name); }
        }
        rules.push_back({{"flag", rule.flag}, {"applies", applies}, {"why", rule.why}});
    }
    return Json{{"models", models}, {"kinds", kinds}, {"options", rules}}.dump(1);
}

} // namespace infernix
