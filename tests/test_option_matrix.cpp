// The launch options' accept / refuse matrix across the model kinds (CU-04): each option of the per-model table, given
// alone or with what it needs, through an infernix-serve start's option checks in their order (the parser, the Engine's
// normalization for the model's family, and the server's once the model is known), compared with
// tests/fixtures/option_matrix.golden.txt. A change to any start's option handling shows as a change of that file
// (INFERNIX_UPDATE_GOLDEN=1 rewrites it). Load-time refusals (a LoRA on a MoE model, a loop adapter on the resident
// Qwen3.5 MoE) are not in it: nothing here reads an artifact. CPU only.

#include "infernix/option_table.h"
#include "runtime/engine/inkling2_instance.h"
#include "runtime/engine/model_instance.h"
#include "runtime/engine/mistral5_instance.h"
#include "runtime/engine/muse_glimmer_instance.h"
#include "serve/generation_service.h"
#include "serve/serve_options.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace infernix;

struct Kind {
    const char* name;
    models::Architecture architecture;
    bool offloaded;
    const char* hf_architecture;
};

constexpr Kind kKinds[] = {
    {"qwen35-dense", models::Architecture::Qwen3_5, false, "Qwen3_5ForCausalLM"},
    {"qwen35-moe", models::Architecture::Qwen3_5, false, "Qwen3_5MoeForCausalLM"},
    {"qwen35-moe-offloaded", models::Architecture::Qwen3_5, true, "Qwen3_5MoeForCausalLM"},
    {"flash-next", models::Architecture::Qwen4, false, "Qwen4ExpForCausalLM"},
    {"qwen4-moe", models::Architecture::Qwen4, false, "Qwen4MoeForCausalLM"},
    {"inkling2", models::Architecture::Inkling2Loop, false, "Inkling2LoopForCausalLM"},
    {"mistral5", models::Architecture::Mistral5, true, "MistralLarge5ForCausalLM"},
    {"muse-glimmer", models::Architecture::MuseGlimmer, false, "MuseGlimmerForConditionalGeneration"},
};
static_assert(std::size(kKinds) == kOptionModels);

// One row per option of the per-model table (and the family-neutral checks every start makes), with what it needs.
const std::vector<std::vector<std::string>> kRows = {
    {},
    {"--lora", "adapter"},
    {"--loop-adapter", "loop.safetensors"},
    {"--loop-adapter", "loop.safetensors", "--loop-passes", "2"},
    {"--loop-adapter", "loop.safetensors", "--loop-prompt-split"},
    {"--loop-adapter", "loop.safetensors", "--loop-default-passes", "2"},
    {"--loop-adapter", "loop.safetensors", "--loop-cd-omega", "0.5"},
    {"--q8-weights"},
    {"--weights", "dense8"},
    {"--weights", "mixed8"},
    {"--weights", "exact"},
    {"--expert-ram-mib", "1024"},
    {"--expert-ram-layout", "exclusive"},
    {"--expert-csf"},
    {"--expert-pin-mib", "1024"},
    {"--expert-state", "off"},
    {"--cpu-rates", "measure"},
    {"--expert-stripe", "stripe.bin"},
    {"--expert-tail-skip", "1"},
    {"--route-trace", "trace.jsonl"},
    {"--kv-window-dtype", "int8"},
    {"--ram-resize", "off"},
    {"--embedding-host"},
    {"--prefill-split-workspace-mib", "512"},
    {"--kv-dtype", "int8"},
    {"--kv-dtype", "fp8-blocked"},
    {"--kv-dtype", "int8", "--use-original-int8-prefill-kernel"},
    {"--kv-dtype", "nvfp4", "--use-original-nvfp4-prefill-kernel"},
    {"--rope-yarn-factor", "2"},
    {"--logits-dtype", "bf16"},
    {"--no-head-screens"},
    {"--no-cuda-graph"},
    {"--cache-host-state", "bf16"},
    {"--device-snapshot-slots", "2"},
    {"--cache-tool-hold-secs", "30"},
    {"--context-cost-presets", "presets.json"},
    {"--spec", "dflash2", "--draft-tokens", "8", "--draft-model", "drafter.infernix"},
    {"--spec", "dflash2", "--draft-tokens", "4", "--draft-tree-nodes", "8"},
    {"--spec", "dflash2", "--draft-tokens", "4", "--draft-tree-nodes", "8", "--draft-tree-paths", "2"},
    {"--spec", "dflash2", "--draft-tokens", "auto", "--draft-model", "drafter.infernix", "--draft-tree-nodes", "40"}, // Muse Glimmer 1.5's alone
    {"--spec", "mtp", "--draft-tokens", "4", "--spec-min-p", "0.1"},
    {"--spec", "dflash2", "--draft-tokens", "8", "--spec-min-p", "0.1"},
    {"--ngram-draft-tokens", "8", "--ngram-tree-nodes", "8"},
    {"--spec", "dflash2", "--draft-tokens", "auto", "--draft-model", "drafter.infernix", "--draft-tree-nodes", "0"}, // chains: refused where trees are the only choice
    {"--no-prefix-reuse"},
    {"--spec", "mtp", "--draft-tokens", "3", "--draft-tree-nodes", "auto"},
    {"--no-thinking"},
    {"--reasoning-effort", "low"},
    {"--ngram-draft-tokens", "8", "--ngram-archive-mib", "64", "--ngram-session-mib", "8"},
    {"--ngram-draft-tokens", "8", "--ngram-session-mib", "8"},
    {"--ngram-draft-tokens", "8", "--ngram-archive-mib", "64", "--ngram-session-mib", "8", "--ngram-native-sessions"},
    {"--ngram-volume", "volume.ngram"},
    {"--ngram-residency", "ram"},
    {"--preserve-thinking"},
    {"--tolerant-tool-calls", "on"},
    {"--tool-parameter-names", "declared"},
    {"--reasoning-loop", "stop"},
    {"--media-cache-mib", "256"},
    {"--media-live-mib", "256"},
    {"--media-preprocess-threads", "2"},
    {"--ablate", "sidecar.safetensors", "--dynamic-ablation", "on"},
    {"--dynamic-lora", "adapter", "--ablation-gate", "gate.safetensors"},
    {"--dynamic-lora", "adapter", "--ablation-gate", "gate.safetensors", "--lora", "always"},
    {"--dynamic-lora", "adapter", "--ablation-gate", "gate.safetensors", "--lora", "always", "--loop-adapter", "loop.safetensors"},
    {"--a8-activations"},
    {"--a8-activations", "--reproducible"},
    {"--a16-activations", "--reproducible"},
    {"--a16-activations", "--a8-activations"},
    {"--chat-template", "template.jinja"},
    {"--host-context-mib", "1024"},
    {"--host-context-mib", "0"}, // the cache on the GPU alone, which only the Qwen3.5 family's can be
    {"--prefix-cache-file", "prefix.cache"},
    // A scoring start names a generation server's options unused, and takes no automatic context.
    {"--causal-scoring", "--prefix-cache-file", "prefix.cache"},
    {"--causal-scoring", "--prefix-cache-save-mins", "30"},
    {"--causal-scoring", "--max-context", "auto"},
    {"--prefix-cache-file", "prefix.cache", "--prefix-cache-save-mins", "5"},
    {"--cache-next-turn-ms", "100"},
    {"--cache-taps-per-request", "4"},
    {"--cache-tap-ladder", "8192"},
    {"--cache-tap-min-gap", "2048"},
    {"--ngram-draft-tokens", "4", "--ngram-min-match", "8"},
    {"--vision"},
    {"--vision", "--vision-offload", "on"},
    {"--vision", "--vision-max-merged", "1024"},
    // Family-neutral checks.
    {"--max-context", "0"},
    {"--max-concurrency", "0"},
    {"--kv-capacity", "0"},
    {"--lossless", "--ablate", "sidecar.safetensors"},
    {"--dynamic-ablation", "on"},
};

std::string joined(const std::vector<std::string>& arguments) {
    std::string out;
    for (const std::string& argument : arguments) { out += (out.empty() ? "" : " ") + argument; }
    return out.empty() ? "(no options)" : out;
}

std::string outcome(const Kind& kind, std::vector<std::string> arguments) {
    // A row without a drafter names none: --spec auto would read the artifact's drafters.
    if (std::find(arguments.begin(), arguments.end(), "--spec") == arguments.end()) {
        arguments.insert(arguments.begin(), {"--spec", "off"});
    }
    arguments.insert(arguments.begin(), {"infernix-serve", "model.infernix"});
    std::vector<char*> argv;
    for (std::string& argument : arguments) { argv.push_back(argument.data()); }
    try {
        // Limits and defaults follow the artifact's architecture, as infernix-serve reads it.
        static std::string architecture;
        architecture = kind.hf_architecture;
        const serve::ServeOptions options = serve::parse_serve_options(
            static_cast<int>(argv.size()), argv.data(), [](const std::filesystem::path&) { return architecture; });
        EngineOptions engine              = serve::make_engine_options(options, {}, {});
        engine.diagnostic_observer.callback = [](const Diagnostic&) {};
        // Settled options start again: Engine::options() may be given to another Engine.
        if (kind.architecture == models::Architecture::Mistral5) {
            (void)runtime::normalize_mistral5_options(runtime::normalize_mistral5_options(std::move(engine)));
        } else if (kind.architecture == models::Architecture::Inkling2Loop) {
            const EngineOptions resolved = runtime::normalize_inkling2_options(std::move(engine), true, {});
            (void)runtime::normalize_inkling2_options(resolved, true);
            // The metrics and the request log read it, with the prefix cache off too.
            if (!resolved.context_cache.hybrid.device_snapshot_slots) {
                throw std::logic_error("Inkling 2's snapshot slots are not resolved");
            }
        } else if (kind.architecture == models::Architecture::MuseGlimmer) {
            // Without --kv-dtype INT8, and BF16 where the route needs it; a format that was named stays.
            const KvCacheStorage kv = !options.kv_cache_auto ? options.kv_cache
                                      : options.lossless ? KvCacheStorage::BFloat16 : KvCacheStorage::Int8Group64;
            const EngineOptions resolved = runtime::normalize_muse_glimmer_options(runtime::normalize_muse_glimmer_options(std::move(engine)));
            if (resolved.kv_cache != kv || resolved.kv_cache_auto) { throw std::logic_error("Muse Glimmer 1.5's default KV format"); }
            // An artifact with the drafter: --spec auto takes it, off and the lossless route do not, and a resolved start stays.
            const auto drafts = [](bool automatic, bool lossless, bool bundled) {
                EngineOptions options;
                options.artifact_path            = "model.infernix";
                options.speculative.backend_auto = automatic;
                options.lossless                 = lossless;
                options = runtime::normalize_muse_glimmer_options(runtime::normalize_muse_glimmer_options(std::move(options), bundled), bundled);
                return options.speculative.backend == SpeculativeBackend::DFlash2 && options.speculative.draft_tokens_auto;
            };
            if (!drafts(true, false, true) || drafts(false, false, true) || drafts(true, true, true) || drafts(true, false, false)) {
                throw std::logic_error("Muse Glimmer 1.5's bundled drafter");
            }
            // An artifact with 8-bit weights: 8-bit prompt activations only where asked for, the embedding always in RAM, no path of the
            // 4-bit weights. `refusal` is part of the expected message, empty where the options hold.
            const auto eight_bit = [](const char* what, EngineOptions options, std::string_view refusal) {
                options.artifact_path = "model.infernix";
                options.kv_cache_auto = true;
                const bool a8         = options.a8_activations;
                std::string got;
                try {
                    options = runtime::normalize_muse_glimmer_options(runtime::normalize_muse_glimmer_options(std::move(options), true, true), true, true);
                    const bool streamed = options.vision_offload == VisionOffload::On;
                    if (!options.embedding_host || options.a8_activations != a8 || streamed != options.enable_vision) { got = "resolved wrongly"; }
                } catch (const std::invalid_argument& e) { got = e.what(); }
                if (refusal.empty() ? !got.empty() : got.find(refusal) == std::string::npos) {
                    throw std::logic_error(std::string("Muse Glimmer 1.5 with 8-bit weights, ") + what + ": " + (got.empty() ? "accepted" : got));
                }
            };
            eight_bit("no options", {}, "");
            eight_bit("--a8-activations", {.a8_activations = true}, "");
            eight_bit("--vision", {.enable_vision = true}, "");
            eight_bit("--lossless", {.lossless = true}, "");
            eight_bit("--a8-activations --lossless", {.lossless = true, .a8_activations = true}, "is approximate");
            eight_bit("--a8-activations --reproducible", {.a8_activations = true, .fast_paths = false}, "is approximate");
            eight_bit("--a16-activations", {.expert_a16_activations = true}, "8-bit weights take 16-bit activations");
            eight_bit("--fast-path attention-a4-residual", {.fast_path_candidates = {FastPath::AttentionA4Residual}}, "are for the NVFP4 weights");
            eight_bit("--fast-path prompt-pv8", {.fast_path_candidates = {FastPath::PromptPv8}}, "");
            eight_bit("--no-fast-path reply-mlp-a4-residual", {.fast_path_exclusions = {FastPath::ReplyMlpA4Residual}}, "are for the NVFP4 weights");
            eight_bit("--no-fast-path reply-mlp-bf16", {.fast_path_exclusions = {FastPath::ReplyMlpBf16}}, "are for the NVFP4 weights");
            const auto four_bit = [&](const char* what, EngineOptions options, const char* refusal) {
                options.artifact_path = "model.infernix";
                std::string got;
                try {
                    (void)runtime::normalize_muse_glimmer_options(runtime::normalize_muse_glimmer_options(std::move(options), true, false), true, false);
                } catch (const std::invalid_argument& e) { got = e.what(); }
                if (*refusal == 0 ? !got.empty() : got.find(refusal) == std::string::npos) {
                    throw std::logic_error(std::string("Muse Glimmer 1.5 with NVFP4 weights, ") + what + ": " + (got.empty() ? "accepted" : got));
                }
            };
            four_bit("--no-fast-path reply-mlp-a4-residual", {.fast_path_exclusions = {FastPath::ReplyMlpA4Residual}}, "");
            four_bit("--reproducible --fast-path reply-mlp-a4-residual", {.fast_paths = false, .fast_path_candidates = {FastPath::ReplyMlpA4Residual}}, "");
            four_bit("--a8-activations --fast-path reply-mlp-a4-residual", {.a8_activations = true, .fast_path_candidates = {FastPath::ReplyMlpA4Residual}}, "only without --a8-activations");
            four_bit("--no-fast-path reply-mlp-bf16", {.fast_path_exclusions = {FastPath::ReplyMlpBf16}}, "is a choice only with --a16-activations");
            four_bit("--fast-path reply-mlp-bf16", {.fast_path_candidates = {FastPath::ReplyMlpBf16}}, "");
            four_bit("--fast-path prompt-headers", {.fast_path_candidates = {FastPath::PromptHeaders}}, "");
            four_bit("--reproducible --fast-path prompt-headers", {.fast_paths = false, .fast_path_candidates = {FastPath::PromptHeaders}}, "");
            four_bit("--no-fast-path prompt-headers", {.fast_path_exclusions = {FastPath::PromptHeaders}}, "");
            eight_bit("--no-fast-path prompt-headers", {.fast_path_exclusions = {FastPath::PromptHeaders}}, "is a choice only with the NVFP4 weights");
            eight_bit("--fast-path prompt-headers", {.fast_path_candidates = {FastPath::PromptHeaders}}, "");
            four_bit("--a8-activations --fast-path reply-mlp-bf16", {.a8_activations = true, .fast_path_candidates = {FastPath::ReplyMlpBf16}}, "");
            four_bit("--a16-activations --no-fast-path reply-mlp-bf16", {.expert_a16_activations = true, .fast_path_exclusions = {FastPath::ReplyMlpBf16}}, "");
            for (const FastPath path : {FastPath::PromptPv8, FastPath::PromptInt8Scores, FastPath::ReplyMlpA4Residual}) { // 16-bit class arithmetic alone
                four_bit("--a16-activations and a path of the 8-bit class", {.expert_a16_activations = true, .fast_path_candidates = {path}}, "8-bit class, and --a16-activations");
            }
            four_bit("--a16-activations --no-fast-path prompt-pv8", {.expert_a16_activations = true, .fast_path_exclusions = {FastPath::PromptPv8}}, "where they run");
            four_bit("--a16-activations --reproducible --fast-path reply-mlp-bf16",
                     {.expert_a16_activations = true, .fast_paths = false, .fast_path_candidates = {FastPath::ReplyMlpBf16}}, "");
            // Beside BF16 keys and values a cached reply differs from a prompt that repeats it where replies have more bits.
            four_bit("--kv-dtype bf16 --no-fast-path free-cache-resume",
                     {.fast_path_exclusions = {FastPath::FreeCacheResume}, .kv_cache = KvCacheStorage::BFloat16, .kv_cache_auto = false}, "");
            four_bit("--kv-dtype bf16 --no-fast-path reply-mlp-a4-residual --no-fast-path free-cache-resume",
                     {.fast_path_exclusions = {FastPath::ReplyMlpA4Residual, FastPath::FreeCacheResume}, .kv_cache = KvCacheStorage::BFloat16, .kv_cache_auto = false},
                     "is a choice only beside");
        } else {
            runtime::validate_engine_options(engine, kind.architecture, kind.offloaded);
            (void)runtime::normalize_engine_options(std::move(engine), kind.architecture, kind.offloaded, {});
        }
        serve::refuse_unsupported_options(options, kind.hf_architecture);
        return "ok";
    } catch (const std::exception& error) { return std::string("refused: ") + error.what(); }
}

// The family-neutral checks on Engine options given directly (the CLI's, the bench's and the tools' starts), which
// infernix-serve's parser would refuse first.
struct EngineRow {
    const char* name;
    void (*apply)(EngineOptions&);
};

const EngineRow kEngineRows[] = {
    {"artifact model.bin", [](EngineOptions& o) { o.artifact_path = "model.bin"; }},
    {"artifact (empty)", [](EngineOptions& o) { o.artifact_path.clear(); }},
    {"max_context 0", [](EngineOptions& o) { o.max_context = 0; }},
    {"max_concurrency 0", [](EngineOptions& o) { o.max_concurrency = 0; }},
    {"max_concurrency 9", [](EngineOptions& o) { o.max_concurrency = 9; }},
    {"max_pending_requests 0", [](EngineOptions& o) { o.max_pending_requests = 0; }},
    {"kv_capacity explicit 0",
     [](EngineOptions& o) {
         o.kv_capacity.mode            = KvCapacityMode::Explicit;
         o.kv_capacity.explicit_tokens = 0;
     }},
    {"prefix cache save interval without a file",
     [](EngineOptions& o) { o.context_cache.hybrid.persistent_save_interval = std::chrono::seconds(60); }},
    {"media_preprocess_threads 65", [](EngineOptions& o) { o.media_preprocess_threads = 65; }},
    {"vision with media_live_bytes 0",
     [](EngineOptions& o) {
         o.enable_vision    = true;
         o.media_live_bytes = 0;
     }},
    // No cache, as the CLI and the benchmarks ask: its size of 0 is no question then.
    {"no prefix cache, host_capacity_bytes 0",
     [](EngineOptions& o) {
         o.context_cache.enabled             = false;
         o.context_cache.host_capacity_bytes = 0;
     }},
};

std::string engine_outcome(const Kind& kind, const EngineRow& row) {
    EngineOptions engine;
    engine.artifact_path                = "model.infernix";
    engine.max_context                  = 4096;
    engine.speculative.backend_auto     = false;
    engine.kv_capacity.mode             = KvCapacityMode::Automatic;
    engine.kv_capacity.explicit_tokens  = 0;
    engine.diagnostic_observer.callback = [](const Diagnostic&) {};
    row.apply(engine);
    try {
        if (kind.architecture == models::Architecture::Mistral5) {
            (void)runtime::normalize_mistral5_options(runtime::normalize_mistral5_options(std::move(engine)));
        } else if (kind.architecture == models::Architecture::Inkling2Loop) {
            const EngineOptions resolved = runtime::normalize_inkling2_options(std::move(engine), true, {});
            (void)runtime::normalize_inkling2_options(resolved, true);
        } else if (kind.architecture == models::Architecture::MuseGlimmer) {
            (void)runtime::normalize_muse_glimmer_options(runtime::normalize_muse_glimmer_options(std::move(engine)));
        } else {
            runtime::validate_engine_options(engine, kind.architecture, kind.offloaded);
            (void)runtime::normalize_engine_options(std::move(engine), kind.architecture, kind.offloaded, {});
        }
        return "ok";
    } catch (const std::exception& error) { return std::string("refused: ") + error.what(); }
}

std::string matrix() {
    std::ostringstream out;
    for (const auto& row : kRows) {
        for (const Kind& kind : kKinds) { out << kind.name << '\t' << joined(row) << '\t' << outcome(kind, row) << '\n'; }
    }
    for (const EngineRow& row : kEngineRows) {
        for (const Kind& kind : kKinds) {
            out << kind.name << "\tengine: " << row.name << '\t' << engine_outcome(kind, row) << '\n';
        }
    }
    return out.str();
}

// The option checks of a start whose artifact holds the drafters `model` names, in their order.
std::string drafted_outcome(const Kind& kind, const nlohmann::json& model, std::vector<std::string> arguments) {
    const auto has = [&model](const char* fact) { return model.at(fact).get<bool>(); };
    arguments.insert(arguments.begin(), {"infernix-serve", "model.infernix"});
    std::vector<char*> argv;
    for (std::string& argument : arguments) { argv.push_back(argument.data()); }
    try {
        static std::string architecture;
        architecture = kind.hf_architecture;
        const serve::ServeOptions options = serve::parse_serve_options(
            static_cast<int>(argv.size()), argv.data(), [](const std::filesystem::path&) { return architecture; });
        EngineOptions engine              = serve::make_engine_options(options, {}, {});
        engine.diagnostic_observer.callback = [](const Diagnostic&) {};
        if (kind.architecture == models::Architecture::Mistral5) {
            (void)runtime::normalize_mistral5_options(std::move(engine), has("has_mtp"), true);
        } else if (kind.architecture == models::Architecture::Inkling2Loop) {
            (void)runtime::normalize_inkling2_options(std::move(engine), has("has_dspark"));
        } else if (kind.architecture == models::Architecture::MuseGlimmer) {
            (void)runtime::normalize_muse_glimmer_options(std::move(engine), has("has_dflash2"));
        } else {
            runtime::validate_engine_options(engine, kind.architecture, kind.offloaded);
            runtime::resolve_auto_speculative_backend(
                engine, kind.architecture, kind.offloaded,
                {.mtp = has("has_mtp"), .dflash = has("has_dflash"), .dflash2 = has("has_dflash2")});
            (void)runtime::normalize_engine_options(std::move(engine), kind.architecture, kind.offloaded);
        }
        serve::refuse_unsupported_options(options, kind.hf_architecture);
        return "ok";
    } catch (const std::exception& error) { return std::string("refused: ") + error.what(); }
}

// What the launcher's form makes of each family's default configuration when a drafter is chosen
// (tests/fixtures/launcher_spec_choices.json, which the form's own test holds it to): a start takes every one.
int launcher_choices() {
    std::ifstream in(std::filesystem::path(INFERNIX_SOURCE_DIR) / "tests" / "fixtures" / "launcher_spec_choices.json",
                     std::ios::binary);
    const nlohmann::json fixture = nlohmann::json::parse(in);
    int failures = 0;
    for (const nlohmann::json& entry : fixture.at("models")) {
        const std::string wanted = entry.at("kind").get<std::string>();
        const Kind* const kind   = std::ranges::find_if(kKinds, [&](const Kind& one) { return wanted == one.name; });
        if (kind == std::end(kKinds)) {
            std::cerr << "FAIL: launcher_spec_choices.json names no model kind: " << wanted << '\n';
            ++failures;
            continue;
        }
        const auto takes = [&](const nlohmann::json& arguments) {
            const auto list          = arguments.get<std::vector<std::string>>();
            const std::string result = drafted_outcome(*kind, entry.at("model"), list);
            if (result == "ok") { return; }
            std::cerr << "FAIL: " << entry.at("name").get<std::string>() << " in the launcher's form: " << joined(list) << ": "
                      << result << '\n';
            ++failures;
        };
        takes(entry.at("defaults"));
        for (const nlohmann::json& choice : entry.at("choices")) { takes(choice.at("args")); }
    }
    return failures;
}

// What a start without options settles on, for the defaults the launcher's form states: the parsed options and the Engine's
// after the family's normalization.
std::pair<serve::ServeOptions, EngineOptions> plain_start(const Kind& kind) {
    static std::string architecture;
    architecture = kind.hf_architecture;
    std::string program = "infernix-serve", artifact = "model.infernix", spec = "--spec", off = "off";
    char* argv[] = {program.data(), artifact.data(), spec.data(), off.data()};
    const serve::ServeOptions options =
        serve::parse_serve_options(static_cast<int>(std::size(argv)), argv, [](const std::filesystem::path&) { return architecture; });
    EngineOptions engine = serve::make_engine_options(options, {}, {});
    engine.diagnostic_observer.callback = [](const Diagnostic&) {};
    if (kind.architecture == models::Architecture::Mistral5) { return {options, runtime::normalize_mistral5_options(std::move(engine))}; }
    if (kind.architecture == models::Architecture::Inkling2Loop) {
        return {options, runtime::normalize_inkling2_options(std::move(engine), true)};
    }
    if (kind.architecture == models::Architecture::MuseGlimmer) { return {options, runtime::normalize_muse_glimmer_options(std::move(engine))}; }
    return {options, runtime::normalize_engine_options(std::move(engine), kind.architecture, kind.offloaded)};
}

// The defaults the form writes as numbers, where the server keeps them. --loop-passes' is read with the adapter.
using DefaultOf = double (*)(const serve::ServeOptions&, const EngineOptions&);
const std::map<std::string, DefaultOf> kDefaults = {
    {"--ram-free-mib", [](const serve::ServeOptions& s, const EngineOptions&) { return static_cast<double>(s.ram_free_bytes >> 20U); }},
    {"--prefill-chunk", [](const serve::ServeOptions&, const EngineOptions& e) { return static_cast<double>(e.prefill_chunk); }},
    {"--prefill-split-workspace-mib", [](const serve::ServeOptions& s, const EngineOptions&) { return static_cast<double>(s.prefill_split_workspace_mib); }},
    {"--rope-yarn-factor", [](const serve::ServeOptions& s, const EngineOptions&) { return static_cast<double>(s.rope_yarn_factor); }},
    {"--device", [](const serve::ServeOptions& s, const EngineOptions&) { return static_cast<double>(s.device); }},
    {"--ssd-context-gib-per-hour",
     [](const serve::ServeOptions&, const EngineOptions&) { return static_cast<double>(ContextCacheOptions::kDefaultSsdWriteBytesPerHour >> 30U); }},
    {"--cache-next-turn-ms",
     [](const serve::ServeOptions&, const EngineOptions& e) {
         return static_cast<double>(e.context_cache.hybrid.next_turn_prefill_quiet.value_or(std::chrono::milliseconds{0}).count());
     }},
    {"--cache-tool-hold-secs",
     [](const serve::ServeOptions&, const EngineOptions& e) {
         return static_cast<double>(e.context_cache.hybrid.tool_call_hold.value_or(std::chrono::milliseconds{0}).count()) / 1000.0;
     }},
    // Nano's and Muse Glimmer's caches take the 8 themselves (lane_cache.cpp).
    {"--cache-taps-per-request",
     [](const serve::ServeOptions&, const EngineOptions& e) { return static_cast<double>(e.context_cache.hybrid.max_new_taps.value_or(8U)); }},
    {"--draft-tree-paths", [](const serve::ServeOptions& s, const EngineOptions&) { return static_cast<double>(s.speculative.draft_tree_paths); }},
    {"--ngram-session-mib",
     [](const serve::ServeOptions& s, const EngineOptions&) { return static_cast<double>(s.speculative.ngram_session_bytes >> 20U); }},
    {"--default-max-tokens", [](const serve::ServeOptions& s, const EngineOptions&) { return static_cast<double>(s.default_max_tokens); }},
    {"--pending-timeout-ms", [](const serve::ServeOptions& s, const EngineOptions&) { return static_cast<double>(s.pending_timeout_ms); }},
    {"--max-pending-requests", [](const serve::ServeOptions& s, const EngineOptions&) { return static_cast<double>(s.max_pending_requests); }},
    {"--decision-lanes", [](const serve::ServeOptions& s, const EngineOptions&) { return static_cast<double>(s.decision_lanes); }},
    {"--max-request-mib", [](const serve::ServeOptions& s, const EngineOptions&) { return static_cast<double>(s.max_request_bytes >> 20U); }},
    {"--keep-alive-timeout-sec", [](const serve::ServeOptions& s, const EngineOptions&) { return static_cast<double>(s.keep_alive_timeout_sec); }},
    {"--max-http-clients", [](const serve::ServeOptions& s, const EngineOptions&) { return static_cast<double>(s.max_http_clients); }},
    {"--response-store-max-records",
     [](const serve::ServeOptions& s, const EngineOptions&) { return static_cast<double>(s.response_store_max_records); }},
    {"--response-store-max-mib", [](const serve::ServeOptions& s, const EngineOptions&) { return static_cast<double>(s.response_store_max_bytes >> 20U); }},
    {"--vision-max-merged", [](const serve::ServeOptions& s, const EngineOptions&) { return static_cast<double>(s.vision_max_merged_tokens); }},
    {"--media-cache-mib", [](const serve::ServeOptions& s, const EngineOptions&) { return static_cast<double>(s.media_cache_bytes >> 20U); }},
    {"--media-live-mib", [](const serve::ServeOptions& s, const EngineOptions&) { return static_cast<double>(s.media_live_bytes >> 20U); }},
    {"--request-log-keep", [](const serve::ServeOptions& s, const EngineOptions&) { return static_cast<double>(s.request_log_rotation.keep); }},
    {"--log-stats-interval-ms", [](const serve::ServeOptions& s, const EngineOptions&) { return static_cast<double>(s.log_stats_interval_ms); }},
};

// The limits, list values and defaults of the launcher's form (tests/fixtures/launcher_option_limits.json, which
// test_launcher_option_coverage.py holds the form to) against what the server does with them, on every model kind an
// option applies to: it accepts both limits (a billion where the form has no upper one) and refuses the next number
// outside, unless `narrower` says why the form stops earlier.
int launcher_limits() {
    std::ifstream in(std::filesystem::path(INFERNIX_SOURCE_DIR) / "tests" / "fixtures" / "launcher_option_limits.json",
                     std::ios::binary);
    const nlohmann::json fixture = nlohmann::json::parse(in);
    int failures                 = 0;
    const auto fail              = [&failures](const std::string& what) {
        std::cerr << "FAIL: the launcher's form: " << what << '\n';
        ++failures;
    };
    const auto beside = [&fixture](const std::string& flag, const std::string& value) {
        auto arguments = fixture.at("with").value(flag, std::vector<std::string>{});
        arguments.push_back(flag);
        arguments.push_back(value);
        return arguments;
    };
    for (std::size_t m = 0; m < std::size(kKinds); ++m) {
        const Kind& kind = kKinds[m];
        const std::string type(kModelKinds[m].model_type);
        const nlohmann::json own   = fixture.at("models").value(type, nlohmann::json::object());
        const auto [parsed, start] = plain_start(kind);
        for (const auto& option : fixture.at("options").items()) {
            const std::string flag = option.key();
            if (!option_applies(flag, static_cast<OptionModel>(m))) { continue; }
            nlohmann::json here = option.value();
            if (own.contains(flag)) { here.update(own.at(flag)); }
            const auto probe = [&](std::int64_t value, bool accepted) {
                const std::string result = outcome(kind, beside(flag, std::to_string(value)));
                if ((result == "ok") != accepted) {
                    fail(flag + " " + std::to_string(value) + (accepted ? " is within" : " is outside") + " the limits on " + kind.name + ": " + result);
                }
            };
            const auto stops_early = [&](const char* end) {
                const nlohmann::json& narrower = fixture.at("narrower");
                return narrower.contains(flag + " " + end) || narrower.contains(flag + " " + end + " " + type);
            };
            const std::int64_t step = flag == "--prefill-chunk" ? static_cast<std::int64_t>(kModelKinds[m].prefill_multiple) : 1;
            if (here.contains("min")) {
                const auto low = here.at("min").get<std::int64_t>();
                probe(low, true);
                if (!stops_early("min")) { probe(low - 1, false); }
                const auto high = here.contains("max") ? here.at("max").get<std::int64_t>() : std::int64_t{1'000'000'000};
                probe(high, true);
                if (here.contains("max") && !stops_early("max")) { probe(high + step, false); }
            }
            if (!here.contains("default") || here.at("default").is_null() || flag == "--loop-passes") { continue; }
            const auto known = kDefaults.find(flag);
            if (known == kDefaults.end()) {
                fail(flag + " states a default no test reads from the server (kDefaults)");
            } else if (const double value = known->second(parsed, start); value != here.at("default").get<double>()) {
                fail(flag + "'s default on " + kind.name + " is " + std::to_string(value) + ", not " + here.at("default").dump());
            }
        }
    }
    for (const auto& option : fixture.at("values").items()) {
        for (const std::string& value : option.value().get<std::vector<std::string>>()) {
            std::vector<std::string> arguments = beside(option.key(), value);
            arguments.insert(arguments.begin(), {"infernix-serve", "model.infernix"});
            std::vector<char*> argv;
            for (std::string& argument : arguments) { argv.push_back(argument.data()); }
            try {
                (void)serve::parse_serve_options(static_cast<int>(argv.size()), argv.data());
            } catch (const std::exception& error) { fail(option.key() + " " + value + ": " + error.what()); }
        }
    }
    const auto stored = fixture.at("values").at("--kv-dtype").get<std::vector<std::string>>();
    for (int format = 0; format <= static_cast<int>(KvCacheStorage::Fp8Blocked); ++format) {
        const std::string name = kv_cache_cli_name(static_cast<KvCacheStorage>(format));
        if (std::find(stored.begin(), stored.end(), name) == stored.end()) { fail("--kv-dtype does not offer " + name); }
    }
    return failures;
}

// Rows without a probe, and why: each family's fast paths have names of their own (test_inkling2_options, each family's
// selection test).
constexpr std::string_view kUnprobed[] = {"--fast-path", "--no-fast-path"};

// The table (infernix/option_table.h) against what the starts do: no start refuses an option, by its flag, on a
// model the table says it applies to; every model a row's `enforced` names refuses it when given alone; and a start that
// takes an option the table says does not apply is one the row's `passes` names, so no start ignores an option in silence.
int table_consistency() {
    int failures = 0;
    // The Qwen families' starts pass many options they do not use. A new model's start enforces them, but for what it
    // does whether asked or not: Nano keeps its embedding in host memory and its conversations' thinking.
    for (const OptionRule& rule : option_rules()) {
        const OptionModels others = rule.passes & ~kQwenModels;
        const bool stated = ((rule.flag == "--preserve-thinking" || rule.flag == "--embedding-host") &&
                             others == option_models(OptionModel::Mistral5)) ||
                            (std::ranges::find(kUnprobed, rule.flag) != std::end(kUnprobed) && others == option_models(OptionModel::Inkling2));
        if (others != 0 && !stated) {
            std::cerr << "FAIL: " << rule.flag << " is taken and unused by a model beyond the Qwen families\n";
            ++failures;
        }
    }
    for (const OptionRule& rule : option_rules()) {
        const auto probe = std::find_if(kRows.begin(), kRows.end(), [&](const std::vector<std::string>& row) {
            return std::find(row.begin(), row.end(), std::string(rule.flag)) != row.end();
        });
        if (probe == kRows.end()) {
            if (std::ranges::find(kUnprobed, rule.flag) == std::end(kUnprobed)) {
                std::cerr << "FAIL: " << rule.flag << " has a table row and no probe in kRows\n";
                ++failures;
            }
            continue;
        }
        for (std::size_t m = 0; m < std::size(kKinds); ++m) {
            const OptionModels model = OptionModels{1} << m;
            const std::string result = outcome(kKinds[m], *probe);
            // A refusal of the option itself names it first ("<flag> <why>", "<flag>: ...", after the family's
            // prefix); one of its value or of what it needs is not this row's question.
            const std::string flag(rule.flag);
            const bool refused = result.starts_with("refused: ");
            const std::string message = refused ? result.substr(9) : std::string();
            const std::string prefix(kModelKinds[m].refusal_prefix);
            const bool refused_by_flag = message.starts_with(flag + " ") || message.starts_with(flag + ":") ||
                                         message.starts_with(prefix + flag + " ") || message.starts_with(prefix + flag + ":");
            if (refused_by_flag && (rule.applies & model) != 0) {
                std::cerr << "FAIL: " << kKinds[m].name << " refuses " << rule.flag << ", which the table says applies: "
                          << result << '\n';
                ++failures;
            }
            // Enforced: refused, by the option or by what its probe needs (a loop adapter, refused there as well).
            if ((rule.enforced & model) != 0 && !refused) {
                std::cerr << "FAIL: " << kKinds[m].name << " does not refuse " << rule.flag << ", which the table enforces there: "
                          << result << '\n';
                ++failures;
            }
            const bool passes = !refused && (rule.applies & model) == 0;
            if (passes != ((rule.passes & model) != 0)) {
                std::cerr << "FAIL: " << kKinds[m].name << (passes ? " takes " : " refuses ") << rule.flag
                          << ", which does not apply there, and the table says otherwise: " << result << '\n';
                ++failures;
            }
        }
    }
    return failures;
}

// What a refusal tells the user to change is an option they can give: every --name in it is one of infernix-serve's.
int refusals_name_server_options() {
    // Combinations beyond the table's options, and Mistral 5 Nano's answer to each.
    const std::vector<std::pair<std::vector<std::string>, std::string>> combined = {
        {{"--lossless", "--kv-dtype", "int8"}, "refused: Mistral 5 --lossless requires bf16 KV, no --a16-activations and no speculation"},
        {{"--lossless", "--vision"}, "refused: Mistral 5 --lossless takes text only (no --vision)"},
        {{"--ngram-draft-tokens", "1", "--ngram-tree-nodes", "8"},
         "refused: Mistral 5 --ngram-tree-nodes is 4-32 with --ngram-draft-tokens 2-15"},
        {{"--spec", "mtp", "--draft-tokens", "3", "--spec-min-p", "0.3", "--draft-tree-nodes", "8"},
         "refused: Mistral 5 trees take no --lossless, --dynamic-ablation or packed KV, and MTP trees no --spec-min-p or "
         "sampled-mtp-drafts"},
        {{"--kv-dtype", "int8", "--fast-path", "mxfp4-bf16-short-prompt"}, "ok"},
        {{"--kv-dtype", "int8", "--fast-path", "mxfp4-bf16-short-prompt", "--no-fast-path", "mxfp4-bf16-prompt"},
         "refused: Mistral 5 mxfp4-bf16-short-prompt requires mxfp4-bf16-prompt"},
    };
    std::vector<std::vector<std::string>> rows = kRows;
    int failures                               = 0;
    for (const auto& [arguments, nano] : combined) {
        rows.push_back(arguments);
        for (const Kind& kind : kKinds) {
            if (kind.architecture != models::Architecture::Mistral5) { continue; }
            if (const std::string result = outcome(kind, arguments); result != nano) {
                std::cerr << "FAIL: " << kind.name << ' ' << joined(arguments) << ": " << result << '\n';
                ++failures;
            }
        }
    }
    const auto options = serve::serve_option_arities();
    for (const auto& row : rows) {
        for (const Kind& kind : kKinds) {
            const std::string result = outcome(kind, row);
            for (std::size_t at = result.find("--"); at != std::string::npos; at = result.find("--", at + 2)) {
                const std::size_t end  = result.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789-", at);
                const std::string name = result.substr(at, end == std::string::npos ? end : end - at);
                if (std::ranges::none_of(options, [&](const product::ConfigOption& option) { return option.name == name; })) {
                    std::cerr << "FAIL: infernix-serve has no " << name << ", which " << kind.name << " names: " << result << '\n';
                    ++failures;
                }
            }
        }
    }
    return failures;
}

} // namespace

int main() {
    if (table_consistency() != 0 || refusals_name_server_options() != 0) { return 1; }
    if (launcher_choices() + launcher_limits() != 0) { return 1; }
    {
        // A saved prefix cache is another start's when the split workspace, which decides how a prompt's attention rounds,
        // is another; a file of the default's keeps its name.
        EngineOptions one;
        one.artifact_path = "model.infernix";
        EngineOptions other = one;
        other.prefill_split_workspace_mib = 0;
        const cudaDeviceProp device{};
        if (runtime::hybrid_cache_fingerprint(one, "s", device) == runtime::hybrid_cache_fingerprint(other, "s", device) ||
            runtime::hybrid_cache_fingerprint(one, "s", device).find("split_mib") != std::string::npos) {
            std::cerr << "FAIL: the prefix cache's fingerprint leaves out --prefill-split-workspace-mib, or names its default\n";
            return 1;
        }
    }
    {
        // Mistral 5's copy trees need no drafter: a start without MTP keeps their size and paths (RX-1450).
        EngineOptions copies;
        copies.artifact_path                 = "model.infernix";
        copies.max_context                   = 4096;
        copies.kv_capacity                   = KvCapacityPolicy::explicit_capacity(4096);
        copies.speculative.backend_auto      = false;
        copies.speculative.ngram_draft_tokens = 4;
        copies.speculative.ngram_tree_nodes  = 16;
        copies.speculative.draft_tree_paths  = 3;
        copies.diagnostic_observer.callback  = [](const Diagnostic&) {};
        try {
            const EngineOptions kept = runtime::normalize_mistral5_options(std::move(copies));
            if (kept.speculative.ngram_tree_nodes != 16 || kept.speculative.draft_tree_paths != 3) {
                std::cerr << "FAIL: Mistral 5 dropped --ngram-tree-nodes or --draft-tree-paths without MTP\n";
                return 1;
            }
        } catch (const std::exception& error) {
            std::cerr << "FAIL: Mistral 5 refuses copy trees without MTP: " << error.what() << '\n';
            return 1;
        }
    }
    {
        // An option that a Qwen model takes and does not use is said, and does not change what its saved cache is matched by (IC-D265).
        const auto normalized = [](bool given, std::vector<std::string>& said) {
            EngineOptions options;
            options.artifact_path   = "model.infernix";
            options.max_context     = 4096;
            options.kv_capacity     = KvCapacityPolicy::explicit_capacity(4096);
            options.kv_cache        = KvCacheStorage::Int8Group64;
            options.speculative.backend_auto = false;
            if (given) { options.original_int8_prefill_kernel = true; }
            options.diagnostic_observer.callback = [&said](const Diagnostic& diagnostic) {
                if (diagnostic.level == DiagnosticLevel::Warning) { said.push_back(std::string(diagnostic.message)); }
            };
            return runtime::normalize_engine_options(std::move(options), models::Architecture::Qwen4, true, {});
        };
        std::vector<std::string> plain, warned;
        const EngineOptions without = normalized(false, plain), with = normalized(true, warned);
        const cudaDeviceProp device{};
        const auto names = [](const std::vector<std::string>& lines) {
            return std::any_of(lines.begin(), lines.end(), [](const std::string& line) { return line.find("--use-original-int8-prefill-kernel") != std::string::npos; });
        };
        if (names(plain) || !names(warned) ||
            runtime::hybrid_cache_fingerprint(without, "s", device) != runtime::hybrid_cache_fingerprint(with, "s", device)) {
            std::cerr << "FAIL: an option without effect is not said, or changes the saved cache's fingerprint\n";
            return 1;
        }
    }
    const std::filesystem::path golden =
        std::filesystem::path(INFERNIX_SOURCE_DIR) / "tests" / "fixtures" / "option_matrix.golden.txt";
    const std::string now = matrix();
    if (const char* update = std::getenv("INFERNIX_UPDATE_GOLDEN"); update != nullptr && *update == '1') {
        std::ofstream(golden, std::ios::binary) << now;
        std::cout << "wrote " << golden.string() << '\n';
        return 0;
    }
    std::ifstream in(golden, std::ios::binary);
    std::stringstream read;
    read << in.rdbuf();
    // A checkout may give the golden CRLF line ends.
    std::string text = read.str();
    std::erase(text, '\r');
    if (text == now) {
        std::cout << "option matrix matches its golden\n";
        return 0;
    }
    std::istringstream a(text), b(now);
    std::string left, right;
    int shown = 0;
    while (shown < 40) {
        const bool more_a = static_cast<bool>(std::getline(a, left)), more_b = static_cast<bool>(std::getline(b, right));
        if (!more_a && !more_b) { break; }
        if (left != right || more_a != more_b) {
            std::cerr << "- " << (more_a ? left : "(none)") << "\n+ " << (more_b ? right : "(none)") << '\n';
            ++shown;
        }
    }
    std::cerr << "FAIL: the option matrix differs from " << golden.string() << '\n';
    return 1;
}
