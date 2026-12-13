// The launch options' accept / refuse matrix across the model kinds (CU-04): each option of the per-model table, given
// alone or with what it needs, through an infernix-serve start's option checks in their order (the parser, the Engine's
// normalization for the model's family, and the server's once the model is known), compared with
// tests/fixtures/option_matrix.golden.txt. A change to any start's option handling shows as a change of that file
// (INFERNIX_UPDATE_GOLDEN=1 rewrites it). Load-time refusals (a LoRA on a MoE model, a loop adapter on the resident
// Qwen3.5 MoE) are not in it: nothing here reads an artifact. CPU only.

#include "runtime/engine/inkling2_instance.h"
#include "runtime/engine/model_instance.h"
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
};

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
    {"--spec", "dflash2", "--draft-tokens", "8", "--spec-min-p", "0.1"},
    {"--ngram-draft-tokens", "8", "--ngram-tree-nodes", "8"},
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
        const serve::ServeOptions options = serve::parse_serve_options(static_cast<int>(argv.size()), argv.data());
        EngineOptions engine              = serve::make_engine_options(options, {}, {});
        engine.diagnostic_observer.callback = [](const Diagnostic&) {};
        if (kind.architecture == models::Architecture::Inkling2Loop) {
            const EngineOptions resolved = runtime::normalize_inkling2_options(std::move(engine), true, {});
            (void)runtime::normalize_inkling2_options(resolved, true);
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
        if (kind.architecture == models::Architecture::Inkling2Loop) {
            const EngineOptions resolved = runtime::normalize_inkling2_options(std::move(engine), true, {});
            (void)runtime::normalize_inkling2_options(resolved, true);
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

} // namespace

int main() {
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
    const std::istringstream expected(text);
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
