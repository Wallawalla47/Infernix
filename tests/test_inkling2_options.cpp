// Inkling 2's launch options: every option Inkling 2 has nothing to apply to is refused by its flag
// (runtime::normalize_inkling2_options before anything loads, serve::refuse_unsupported_options once the family is
// known) instead of being ignored, and the configurations its callers start with still start: infernix-serve's and the
// launcher's defaults, tools/ablate's engines, infernix_bench's and the real tests' Engine options. A scoring start
// with generation options reports what it leaves unused, as the other models do. CPU only: nothing reads an artifact.

#include "runtime/engine/engine_plan.h"
#include "runtime/engine/inkling2_instance.h"
#include "serve/generation_service.h"
#include "serve/serve_options.h"

#include <exception>
#include <filesystem>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace infernix;

constexpr const char* kInkling = "Inkling2LoopForCausalLM";

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    }
}

serve::ServeOptions parse(std::vector<std::string> arguments) {
    arguments.insert(arguments.begin(), {"infernix-serve", "model.infernix"});
    std::vector<char*> argv;
    argv.reserve(arguments.size());
    for (std::string& argument : arguments) { argv.push_back(argument.data()); }
    return serve::parse_serve_options(static_cast<int>(argv.size()), argv.data());
}

std::string joined(const std::vector<std::string>& arguments) {
    std::string out;
    for (const std::string& argument : arguments) { out += (out.empty() ? "" : " ") + argument; }
    return out.empty() ? "(no options)" : out;
}

struct Start {
    std::string error;                // the first refusal, or empty
    std::vector<std::string> reports; // the Engine's Info diagnostics
    SpeculativeOptions speculative;   // the drafter the Engine resolved
};

// An infernix-serve start's option checks, in its order: the parser, the Engine's (twice: the options it resolves
// start the same start), and the server's once the model is known. `companions`: the DFlash2 companions beside the
// artifact (runtime::inkling2_dflash2_companions_beside's).
Start start(const std::vector<std::string>& arguments, bool bundled_drafter = true,
            const std::vector<std::filesystem::path>& companions = {}) {
    Start out;
    try {
        const serve::ServeOptions options = parse(arguments);
        EngineOptions engine              = serve::make_engine_options(options, {}, {});
        engine.diagnostic_observer.callback = [&out](const Diagnostic& diagnostic) {
            out.reports.emplace_back(diagnostic.message);
        };
        const EngineOptions resolved = runtime::normalize_inkling2_options(std::move(engine), bundled_drafter, companions);
        out.speculative              = resolved.speculative;
        (void)runtime::normalize_inkling2_options(resolved, bundled_drafter);
        serve::refuse_unsupported_options(options, kInkling);
    } catch (const std::exception& error) { out.error = error.what(); }
    return out;
}

void refused(const std::vector<std::string>& arguments, const std::string& flag, bool bundled_drafter = true) {
    const Start result = start(arguments, bundled_drafter);
    check(result.error.find(flag) != std::string::npos && result.error.starts_with("Inkling 2: "),
          joined(arguments) + ": expected a refusal naming " + flag + ", got \"" + result.error + "\"");
}

void accepted(const std::vector<std::string>& arguments, bool bundled_drafter = true) {
    const Start result = start(arguments, bundled_drafter);
    check(result.error.empty(), joined(arguments) + ": refused: " + result.error);
}

// The Engine options an in-tree caller builds name an artifact (every start refuses an empty path first).
std::string engine_error(EngineOptions options) {
    if (options.artifact_path.empty()) { options.artifact_path = "model.infernix"; }
    try {
        (void)runtime::normalize_inkling2_options(std::move(options), true);
    } catch (const std::exception& error) { return error.what(); }
    return {};
}

void test_refused_options() {
    // Read by the Qwen families only.
    refused({"--loop-adapter", "adapters/looped"}, "--loop-adapter");
    refused({"--loop-passes", "3"}, "--loop-passes");
    refused({"--loop-default-passes", "2"}, "--loop-default-passes");
    refused({"--loop-cd-omega", "0.15"}, "--loop-cd-omega");
    refused({"--kv-dtype", "int8", "--use-original-int8-prefill-kernel"}, "--use-original-int8-prefill-kernel");
    refused({"--kv-dtype", "nvfp4", "--use-original-nvfp4-prefill-kernel"}, "--use-original-nvfp4-prefill-kernel");
    refused({"--prefill-split-workspace-mib", "512"}, "--prefill-split-workspace-mib");
    refused({"--fast-path", "f16-accumulate-prefill"}, "--fast-path");
    refused({"--no-fast-path", "f16-accumulate-prefill"}, "--no-fast-path");
    refused({"--context-cost-presets", "presets.json"}, "--context-cost-presets");
    refused({"--media-cache-mib", "512"}, "--media-cache-mib");
    refused({"--media-live-mib", "512"}, "--media-live-mib");
    refused({"--media-preprocess-threads", "4"}, "--media-preprocess-threads");
    refused({"--vision-max-merged", "4096"}, "--vision-max-merged");
    // Offloaded experts.
    refused({"--expert-tail-skip", "7"}, "--expert-tail-skip");
    refused({"--expert-ram-mib", "4096"}, "--expert-ram-mib");
    refused({"--expert-ram-layout", "full"}, "--expert-ram-layout");
    refused({"--expert-csf"}, "--expert-csf");
    refused({"--expert-pin-mib", "4096"}, "--expert-pin-mib");
    refused({"--expert-state", "off"}, "--expert-state");
    refused({"--expert-state", "experts.state"}, "--expert-state");
    refused({"--expert-stripe", "experts.stripe"}, "--expert-stripe");
    refused({"--route-trace", "routes.trace"}, "--route-trace");
    // Speculation: DSpark (the artifact's own component) or a DFlash2 companion (--draft-model) drafts a chain.
    refused({"--spec", "dflash2", "--draft-tokens", "auto"}, "--draft-model");
    refused({"--spec", "mtp", "--draft-tokens", "auto"}, "--spec");
    refused({"--draft-tree-paths", "4"}, "--draft-tree-paths");
    refused({"--ngram-residency", "ram"}, "--ngram-residency");
    // It tunes the copies --spec auto takes beside its drafter; a start without copies refuses it.
    check(start({"--ngram-min-match", "8"}, true).error.empty(), "--ngram-min-match is refused beside --spec auto's copies");
    refused({"--ngram-min-match", "8"}, "--ngram-min-match", false);
    refused({"--ngram-draft-tokens", "0", "--ngram-min-match", "8"}, "--ngram-min-match");
    refused({"--ngram-session-mib", "64"}, "--ngram-session-mib");
    // N-gram copies: 1-15 drafts from the request's own history, verified as a chain, for generation only.
    refused({"--ngram-draft-tokens", "16"}, "--ngram-draft-tokens");
    const Start copies = start({"--ngram-draft-tokens", "auto"}, true);
    check(copies.error.empty() && copies.speculative.ngram_draft_tokens == 15 && !copies.speculative.ngram_draft_tokens_auto,
          "--ngram-draft-tokens auto does not take copies of 15: " + copies.error);
    // --spec auto copies beside the drafter it finds, and not where there is none or --ngram-draft-tokens 0 says so.
    check(start({}, true).speculative.ngram_draft_tokens == 15, "--spec auto does not copy beside the bundled drafter");
    check(start({}, false).speculative.ngram_draft_tokens == 0, "--spec auto copies without a drafter");
    check(start({"--ngram-draft-tokens", "0"}, true).speculative.ngram_draft_tokens == 0, "--ngram-draft-tokens 0 does not turn copies off");
    check(start({"--spec", "dspark", "--draft-tokens", "auto"}, true).speculative.ngram_draft_tokens == 0, "a named drafter copies unasked");
    refused({"--lossless", "--ngram-draft-tokens", "auto"}, "--ngram-draft-tokens");
    refused({"--lossless", "--ngram-draft-tokens", "8"}, "--ngram-draft-tokens");
    // Trees: one-row rounds, each path on a lane of its own (a shadow lane past --max-concurrency), DFlash2's drafts or
    // n-gram copies, on a storage whose rows the shadow lanes copy. (The serve parser's shared checks refuse sizes out of
    // range first: the Engine's own refusals of them are checked below through the API.)
    refused({"--draft-tree-nodes", "16"}, "--draft-tree-nodes"); // the bundled DSpark drafter's chains
    refused({"--draft-tree-nodes", "0,16"}, "--draft-tree-nodes");
    refused({"--ngram-draft-tokens", "8", "--ngram-tree-nodes", "16", "--max-concurrency", "8"}, "--max-concurrency");
    for (const char* kv : {"bf16p", "k4v2"}) {
        refused({"--ngram-draft-tokens", "8", "--ngram-tree-nodes", "16", "--kv-dtype", kv}, "--kv-dtype");
    }
    refused({"--ngram-draft-tokens", "8", "--ngram-tree-nodes", "16", "--kv-window-dtype", "bf16p"}, "--kv-window-dtype");
    refused({"--causal-scoring", "--spec", "off", "--ngram-draft-tokens", "8"}, "--ngram-draft-tokens");
    refused({"--lm-head-draft"}, "--lm-head-draft", false); // --spec auto finds no bundled drafter
    refused({"--lossless", "--lm-head-draft"}, "--lm-head-draft");
    // The lossless route keeps its sliding windows BF16.
    refused({"--lossless", "--kv-window-dtype", "int8"}, "--kv-window-dtype");
    refused({"--lossless", "--kv-window-dtype", "bf16p"}, "--kv-window-dtype");
    // What each start sizes.
    refused({"--no-prefix-reuse", "--vram-headroom-mib", "512"}, "--vram-headroom-mib");
    refused({"--kv-capacity", "65536", "--vram-headroom-mib", "512"}, "--vram-headroom-mib");
    refused({"--no-prefix-reuse", "--vram-past-budget"}, "--vram-past-budget");
    refused({"--no-prefix-reuse", "--ram-free-mib", "8192"}, "--ram-free-mib");
    // An explicit Host tier keeps the reserve free only under --ram-resize auto.
    refused({"--host-context-mib", "4096", "--ram-resize", "off", "--ram-free-mib", "8192"}, "--ram-free-mib");
    // The server's thinking and tool options.
    refused({"--reasoning-loop", "stop"}, "--reasoning-loop");
    refused({"--preserve-thinking"}, "--preserve-thinking");
    refused({"--tolerant-tool-calls", "on"}, "--tolerant-tool-calls on");
    accepted({"--tolerant-tool-calls", "off"}); // what Inkling 2's parser does anyway
    refused({"--tool-parameter-names", "declared"}, "--tool-parameter-names");

    // Engine fields no serve flag sets alone (the API, infernix-certify).
    EngineOptions api;
    // The windows hold bf16, bf16p or int8 only (the serve and CLI parsers refuse another name before this).
    api.kv_window_cache = KvCacheStorage::Fp8E4M3Row256;
    check(engine_error(api).find("--kv-window-dtype") != std::string::npos, "an fp8 window format is refused");
    api = {};
    api.speculative.draft_min_p = 0.1F;
    check(engine_error(api).find("--spec-min-p") != std::string::npos, "the API's draft_min_p is refused");
    api = {};
    api.speculative.ngram_tree_nodes = 8;
    check(engine_error(api).find("--ngram-tree-nodes") != std::string::npos,
          "the API's ngram_tree_nodes without copies is refused");
    api.speculative.ngram_draft_tokens = 8;
    api.speculative.ngram_tree_nodes   = 40;
    check(engine_error(api).find("--ngram-tree-nodes") != std::string::npos, "the API's 40-column n-gram trees are refused");
    api.speculative.ngram_tree_nodes = 16;
    api.speculative.draft_tree_paths = 1;
    check(engine_error(api).find("--draft-tree-paths") != std::string::npos, "the API's one-path trees are refused");
    api                                     = {};
    api.speculative.backend                 = SpeculativeBackend::DFlash2;
    api.speculative.draft_model             = "companion.infernix";
    api.speculative.draft_tokens            = 7;
    api.speculative.draft_tree_nodes        = {8, 8, 8, 8, 8, 8, 8, 8};
    check(engine_error(api).find("--draft-tree-nodes") != std::string::npos,
          "the API's DFlash2 trees narrower than --draft-tokens + 2 are refused");
    api.speculative.draft_tree_nodes = {16, 16, 16, 16, 16, 16, 16, 16};
    api.speculative.draft_tree_auto  = true;
    check(engine_error(api).find("--draft-tree-nodes auto") != std::string::npos,
          "the API's automatic trees beside a column table are refused");
    api = {};
    api.speculative.ngram_archive_bytes = 64ULL << 20;
    check(engine_error(api).find("--ngram-archive-mib") != std::string::npos, "the API's archive is refused");
    api = {};
    api.reference  = true;
    api.lossless   = true;
    api.fast_paths = false; // the lossless route runs none
    check(engine_error(api).find("--reference") != std::string::npos, "the design reference outside scoring is refused");
    api = {};
    api.lossless_noise_seed = 7;
    check(engine_error(api).find("noise twin") != std::string::npos, "the noise twin outside lossless scoring is refused");
    // ... and accepted on lossless scoring (Inkling 2's own lossless kernels take it: LosslessNoiseUnit::Inkling2).
    api.lossless   = true;
    api.fast_paths = false;
    api.purpose    = EnginePurpose::CausalScoring;
    const std::string twin = engine_error(api);
    check(twin.empty(), "the noise twin on Inkling 2's lossless scoring is refused: " + twin);
    // The prefix cache's options Inkling 2 does not have are refused on a scoring start too (it would drop them).
    api         = {};
    api.purpose = EnginePurpose::CausalScoring;
    api.context_cache.hybrid.device_snapshot_slots = 2U;
    check(engine_error(api).find("Device snapshot slots") != std::string::npos,
          "--device-snapshot-slots on a scoring start is refused");
}

void test_accepted_starts() {
    accepted({});
    // The launcher's defaults for Inkling 2 (launcher/model_defaults.cpp), with and without a bundled drafter.
    const std::vector<std::string> launcher = {"--max-context", "auto",   "--max-concurrency", "2",
                                               "--kv-dtype",    "int8",   "--spec",            "auto",
                                               "--draft-tokens", "auto",  "--pending-timeout-ms", "900000"};
    accepted(launcher);
    accepted(launcher, false);
    // tools/ablate's engines (ablatelib/engine.py: no --expert-state on Inkling 2), generation and scoring.
    std::vector<std::string> ablate = {"--host",        "127.0.0.1", "--port",            "18080",
                                       "--model-id",    "ablate",    "--max-context",     "16384",
                                       "--max-concurrency", "1",     "--spec",            "off"};
    accepted(ablate);
    ablate.emplace_back("--causal-scoring");
    accepted(ablate);
    for (const char* kv : {"bf16", "bf16p", "int8", "fp8", "nvfp4", "k8v4", "k4v2"}) {
        accepted({"--kv-dtype", kv});
        // Every pool takes every window format.
        for (const char* window : {"auto", "bf16", "bf16p", "int8"}) {
            accepted({"--kv-dtype", kv, "--kv-window-dtype", window});
        }
    }
    accepted({"--no-prefix-reuse"});
    accepted({"--no-prefix-reuse", "--max-context", "auto", "--vram-headroom-mib", "512", "--vram-past-budget"});
    accepted({"--vram-headroom-mib", "512", "--vram-past-budget"}); // the cache's --kv-capacity auto
    accepted({"--ram-free-mib", "8192"});                           // the automatic Host tier
    // The Host tier follows RAM pressure (--ram-resize auto, the default) or keeps its startup size.
    accepted({"--ram-resize", "auto"});
    accepted({"--ram-resize", "off"});
    accepted({"--host-context-mib", "4096", "--ram-free-mib", "8192"}); // the reserve --ram-resize auto keeps
    accepted({"--max-context", "8192", "--max-concurrency", "2", "--kv-capacity", "32768"});
    accepted({"--max-context", "8192", "--max-concurrency", "2", "--kv-capacity", "16384"});
    // The lanes share the pool, which needs only one request's context (a resident pauses when they outgrow it), with
    // or without the prefix cache; --max-context auto stays within an explicit capacity.
    accepted({"--max-context", "8192", "--max-concurrency", "4", "--kv-capacity", "8192"});
    accepted({"--no-prefix-reuse", "--max-context", "8192", "--kv-capacity", "16384"});
    accepted({"--max-context", "auto", "--kv-capacity", "65536"});
    accepted({"--no-queue-holds"});
    {
        EngineOptions small;
        small.max_context = 8192;
        small.kv_capacity = KvCapacityPolicy::explicit_capacity(4096);
        check(engine_error(small).find("--kv-capacity") != std::string::npos,
              "a KV capacity below one request's context is refused: " + engine_error(small));
    }
    accepted({"--lm-head-draft"});
    // A DFlash2 companion: named with --spec dflash2 or --spec auto (which then takes it over the bundled DSpark), with
    // and without --lm-head-draft and a bundled drafter. Beside the artifact unnamed, --spec auto keeps the bundled
    // DSpark drafter (it won the agentic replay) and takes the companion only where the artifact bundles none, one
    // companion and not several.
    {
        const std::vector<std::filesystem::path> one{"companion.infernix"};
        const std::vector<std::filesystem::path> two{"a.infernix", "b.infernix"};
        const Start bundled = start({"--lm-head-draft"}, true, one);
        check(bundled.error.empty() && bundled.speculative.backend == SpeculativeBackend::DSpark &&
                  bundled.speculative.draft_model.empty(),
              "--spec auto keeps the bundled DSpark drafter beside a companion: " + bundled.error);
        const Start alone = start({}, false, one);
        check(alone.error.empty() && alone.speculative.backend == SpeculativeBackend::DFlash2 &&
                  alone.speculative.draft_model == one.front(),
              "--spec auto takes the one companion where the artifact bundles no drafter: " + alone.error);
        const Start several = start({}, false, two);
        check(several.error.empty() && several.speculative.backend == SpeculativeBackend::None,
              "--spec auto takes none of several companions: " + several.error);
    }
    accepted({"--spec", "dflash2", "--draft-tokens", "auto", "--draft-model", "companion.infernix"});
    accepted({"--spec", "dflash2", "--draft-tokens", "7", "--draft-model", "companion.infernix", "--lm-head-draft"},
             false);
    {
        const Start chosen = start({"--draft-model", "companion.infernix", "--lm-head-draft"});
        bool dflash2 = false;
        for (const std::string& line : chosen.reports) { dflash2 = dflash2 || line.find("DFlash2 companion") != std::string::npos; }
        check(chosen.error.empty() && dflash2, "--spec auto takes the --draft-model DFlash2 companion: " + chosen.error);
    }
    accepted({"--vision", "--vision-max-merged", "4096"});
    accepted({"--vision-max-merged", "32768"}); // the default, given
    accepted({"--end-in-thinking", "allow"});
    accepted({"--no-thinking"});
    // The thinking controls apply to every Inkling 2 request (serve::settle_thinking), --no-thinking's included.
    accepted({"--default-thinking-budget", "1024", "--thinking-budget-message", "Time to answer."});
    accepted({"--no-thinking-answer-room"});
    accepted({"--no-thinking", "--end-in-thinking", "allow", "--default-thinking-budget", "2048"});
    accepted({"--reasoning-loop", "off", "--draft-tree-paths", "8", "--ngram-min-match", "12"}); // the defaults, given
    // Trees: n-gram trees, DFlash2 trees, both; a tree's paths resolve to min(--draft-tree-paths, 3,
    // 9 - --max-concurrency), and a start from the resolved options is the same start.
    for (const char* kv : {"bf16", "int8", "fp8", "nvfp4", "k8v4"}) {
        accepted({"--ngram-draft-tokens", "8", "--ngram-tree-nodes", "16", "--kv-dtype", kv, "--kv-window-dtype", "int8"});
    }
    accepted({"--spec", "dflash2", "--draft-tokens", "7", "--draft-model", "companion.infernix", "--draft-tree-nodes", "16"});
    accepted({"--spec", "dflash2", "--draft-tokens", "auto", "--draft-model", "companion.infernix", "--draft-tree-nodes",
              "9", "--ngram-draft-tokens", "15", "--ngram-tree-nodes", "32", "--draft-tree-paths", "2"});
    // --draft-tree-nodes auto: DFlash2 trees of 16 columns where a start verifies trees (the resolved options keep auto
    // and the resolved paths); elsewhere chains, with a warning, and resolved options without auto or the paths it would
    // have bounded (start() also starts from them).
    const auto warned_chains = [](const Start& result) {
        bool warned = false;
        for (const std::string& line : result.reports) {
            warned = warned || line.find("--draft-tree-nodes auto: rounds verify chains here") != std::string::npos;
        }
        return warned;
    };
    const std::vector<std::string> companion = {"--spec", "dflash2", "--draft-tokens", "7", "--draft-model",
                                                "companion.infernix"};
    {
        std::vector<std::string> arguments = companion;
        arguments.insert(arguments.end(), {"--draft-tree-nodes", "auto"});
        const Start trees = start(arguments);
        bool sized = false;
        for (const std::string& line : trees.reports) {
            sized = sized || (line.find("DFlash2 trees of up to 16 columns") != std::string::npos &&
                              line.find("--draft-tree-nodes auto") != std::string::npos);
        }
        check(trees.error.empty() && trees.speculative.draft_tree_auto && trees.speculative.draft_tree_paths == 3U &&
                  sized && !warned_chains(trees),
              "--draft-tree-nodes auto with the DFlash2 companion verifies trees of 16 columns: " + trees.error);
        arguments.insert(arguments.end(), {"--max-concurrency", "8"});
        const Start full = start(arguments);
        check(full.error.empty() && !full.speculative.draft_tree_auto && full.speculative.draft_tree_paths == 8U &&
                  warned_chains(full),
              "--draft-tree-nodes auto at --max-concurrency 8 verifies chains: " + full.error);
    }
    for (const std::vector<std::string>& chains :
         {std::vector<std::string>{"--draft-tree-nodes", "auto"}, // --spec auto keeps the bundled DSpark drafter
          std::vector<std::string>{"--draft-tree-nodes", "auto", "--draft-tree-paths", "2"},
          std::vector<std::string>{"--spec", "dflash2", "--draft-tokens", "7", "--draft-model", "companion.infernix",
                                   "--draft-tree-nodes", "auto", "--kv-dtype", "k4v2"}}) {
        const Start result = start(chains);
        check(result.error.empty() && !result.speculative.draft_tree_auto &&
                  result.speculative.draft_tree_paths == 8U && warned_chains(result),
              joined(chains) + ": chains with a warning: " + result.error);
    }
    const std::pair<const char*, std::uint32_t> resolved_paths[] = {{"1", 3U}, {"2", 3U}, {"7", 2U}};
    for (const auto& [concurrency, paths] : resolved_paths) {
        const Start trees = start({"--ngram-draft-tokens", "8", "--ngram-tree-nodes", "16", "--max-concurrency", concurrency});
        check(trees.error.empty() && trees.speculative.draft_tree_paths == paths,
              std::string("--max-concurrency ") + concurrency + ": a tree's paths resolve to " +
                  std::to_string(trees.speculative.draft_tree_paths) + " (" + trees.error + ")");
    }

    // A scoring start with a generation configuration: what it leaves unused is reported, not refused (the launcher's
    // and tools/ablate's scoring starts carry their generation options).
    const Start scoring = start({"--causal-scoring", "--max-context", "4096", "--max-concurrency", "2",
                                 "--ram-free-mib", "8192", "--vram-headroom-mib", "512", "--lm-head-draft"});
    bool reported = false;
    for (const std::string& line : scoring.reports) {
        reported = reported || (line.find("--ram-free-mib") != std::string::npos &&
                                line.find("--vram-headroom-mib") != std::string::npos &&
                                line.find("--lm-head-draft") != std::string::npos && line.find("unused") != std::string::npos);
    }
    check(scoring.error.empty() && reported, "a scoring start reports its unused generation options: " + scoring.error);

    // The Engine options the in-tree callers build (no serve parser).
    EngineOptions real;                                    // tests/models/inkling2/test_engine_real.cpp
    real.max_context     = 4096;
    real.max_concurrency = 4;
    real.kv_capacity     = KvCapacityPolicy::explicit_capacity(4 * 4096);
    check(engine_error(real).empty(), "the real tests' options: " + engine_error(real));
    EngineOptions bench;                                   // bench/inference/infernix_bench.cpp
    bench.max_context                       = 4100;
    bench.max_concurrency                   = 2;
    bench.kv_capacity                       = KvCapacityPolicy::explicit_capacity((2 * 4100 + 63) / 64 * 64);
    bench.context_cache.enabled             = false;
    bench.context_cache.host_capacity_bytes = 0;
    check(engine_error(bench).empty(), "infernix_bench's options: " + engine_error(bench));
    EngineOptions perplexity;                              // apps/perplexity/main.cpp
    perplexity.purpose     = EnginePurpose::CausalScoring;
    perplexity.max_context = 4096;
    check(engine_error(perplexity).empty(), "infernix-perplexity's options: " + engine_error(perplexity));
    // A Qwen model is not this check's to refuse.
    serve::refuse_unsupported_options(parse({"--preserve-thinking", "--expert-state", "off"}), "Qwen3_5ForCausalLM");
}

// The KV pool's fit (runtime::inkling2_kv_fit_bytes): a start checks its pool, the Program's other buffers and the
// headroom against what the pool was sized in. With an OS budget below free device memory (an RTX 5090 with a
// display: 24.10 GiB free, 21.88 GiB of the budget left, Basalt #28) an automatic pool takes the budget less its
// margin, and the display headroom comes off free device memory: the value is above free_device_bytes, against which
// every such automatic start refused its own pool.
void test_kv_fit() {
    constexpr std::uint64_t gib = 1ULL << 30U, mib = 1ULL << 20U;
    VramSnapshot vram;
    vram.device_free  = static_cast<std::size_t>(24.10 * static_cast<double>(gib));
    vram.device_total = 32 * gib;
    vram.has_budget   = true;
    vram.local_budget = static_cast<std::uint64_t>(21.88 * static_cast<double>(gib)) + 2 * gib;
    vram.local_usage  = 2 * gib;
    const std::uint64_t headroom = gib, adapters = 64 * mib;
    const std::uint64_t automatic = runtime::inkling2_kv_fit_bytes(vram, true, headroom, 0, adapters);
    const std::uint64_t budget_left = vram.local_budget - vram.local_usage;
    check(automatic == budget_left - 64 * mib + headroom - adapters,
          "an automatic pool's fit is not the budget less its margin, with the headroom off free memory");
    check(automatic > runtime::free_device_bytes(vram) - adapters,
          "the budget-bound reading does not show why a free-memory check refused the automatic pool");
    // An explicit capacity fits free device memory, as before.
    check(runtime::inkling2_kv_fit_bytes(vram, false, headroom, 0, adapters) == runtime::free_device_bytes(vram) - adapters,
          "an explicit capacity's fit is not free device memory less the adapters");
    // Without a budget (Linux) the two readings are one.
    VramSnapshot linux_vram = vram;
    linux_vram.has_budget   = false;
    check(runtime::inkling2_kv_fit_bytes(linux_vram, true, headroom, 0, 0) == linux_vram.device_free,
          "without a budget the automatic fit is not free device memory");
}

} // namespace

int main() {
    try {
        test_refused_options();
        test_accepted_starts();
        test_kv_fit();
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "PASS\n";
    return 0;
}
