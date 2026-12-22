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

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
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
    {"--spec", "mtp", "--draft-tokens", "3", "--draft-tree-nodes", "auto"},
    {"--no-thinking"},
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
        // Muse Glimmer's own limits and defaults follow the artifact's architecture, as infernix-serve reads it.
        const bool muse = kind.architecture == models::Architecture::MuseGlimmer;
        const serve::ServeOptions options =
            muse ? serve::parse_serve_options(static_cast<int>(argv.size()), argv.data(),
                                              [](const std::filesystem::path&) {
                                                  return std::string(product::kMuseGlimmerArchitecture);
                                              })
                 : serve::parse_serve_options(static_cast<int>(argv.size()), argv.data());
        EngineOptions engine              = serve::make_engine_options(options, {}, {});
        engine.diagnostic_observer.callback = [](const Diagnostic&) {};
        if (kind.architecture == models::Architecture::Mistral5) {
            (void)runtime::normalize_mistral5_options(std::move(engine));
        } else if (kind.architecture == models::Architecture::Inkling2Loop) {
            const EngineOptions resolved = runtime::normalize_inkling2_options(std::move(engine), true, {});
            (void)runtime::normalize_inkling2_options(resolved, true);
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
            (void)runtime::normalize_mistral5_options(std::move(engine));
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

// The table (infernix/option_table.h) against what the starts do: no start refuses an option, by its flag, on a
// model the table says it applies to, and every model a row's `enforced` names refuses it when given alone.
int table_consistency() {
    int failures = 0;
    for (const OptionRule& rule : option_rules()) {
        const auto probe = std::find_if(kRows.begin(), kRows.end(), [&](const std::vector<std::string>& row) {
            return std::find(row.begin(), row.end(), std::string(rule.flag)) != row.end();
        });
        if (probe == kRows.end()) { continue; }
        for (std::size_t m = 0; m < std::size(kKinds); ++m) {
            const OptionModels model = OptionModels{1} << m;
            const std::string result = outcome(kKinds[m], *probe);
            // A refusal of the option itself names it first ("<flag> <why>", "<flag>: ...", after the family's
            // prefix); one of its value or of what it needs is not this row's question.
            const std::string flag(rule.flag);
            const bool refused = result.starts_with("refused: ");
            const std::string message = refused ? result.substr(9) : std::string();
            const bool refused_by_flag =
                message.starts_with(flag + " ") || message.starts_with(flag + ":") ||
                message.starts_with("Inkling 2: " + flag + " ") || message.starts_with("Inkling 2: " + flag + ":");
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
        }
    }
    return failures;
}

} // namespace

int main() {
    if (table_consistency() != 0) { return 1; }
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
