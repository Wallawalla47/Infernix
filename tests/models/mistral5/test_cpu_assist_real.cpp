// Frozen 4,5 slice. Force a new token at each step, then score the
// same sequence with the GPU-only staged route and compare every logit.
// Use the default link share and a fresh directory for rates.
#include "infernix/engine.h"
#include "runtime/contract/execution.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
using namespace infernix;
namespace fs = std::filesystem;

void require(bool ok, const char* why) {
    if (!ok) { throw std::runtime_error(why); }
}

// The full single-lane bank at the short-call cost boundary. Recompute the
// prompt as experts become resident, without reusing any prompt state.
void short_prompts(const char* file) {
    EngineOptions o;
    o.artifact_path = file;
    o.max_concurrency = 1;
    o.max_context = 512;
    o.prefill_chunk = 128;
    o.kv_capacity = KvCapacityPolicy::explicit_capacity(512);
    o.kv_cache = KvCacheStorage::Int8Group64;
    o.dense_weights = DenseWeights::Dense8;
    o.expert_state_off = true;
    o.context_cache.enabled = false;
    Engine engine(o);
    RequestOptions request;
    request.execution.requested_output_tokens = 1;
    request.execution.constraint.steps = {{2000}};
    request.execution.constraint.capture_logits = true;
    request.output.raw = true;
    request.stop.include_model_defaults = false;
    for (int n : {32, 64, 65, 96, 128}) {
        std::vector<TokenId> prompt(n);
        for (int i = 0; i < n; ++i) { prompt[i] = 2000 + (7919 * i + 37 * n) % 220000; }
        const auto before = engine.runtime_stats().expert_cache.value_or(ExpertCacheTotals{});
        const auto cold = engine.generate(engine.prepare_tokens(prompt), request);
        const auto first = engine.runtime_stats().expert_cache.value();
        const auto warm = engine.generate(engine.prepare_tokens(prompt), request);
        const auto last = engine.runtime_stats().expert_cache.value();
        require(first.cpu_served > before.cpu_served, "no CPU miss in short prompt");
        require(last.hits - first.hits != first.hits - before.hits, "unchanged short prompt placement");
        require(cold.constrained_draws.size() == 1 && warm.constrained_draws.size() == 1 &&
                cold.constrained_draws[0].logits.size() == 262144 &&
                cold.constrained_draws[0].logits == warm.constrained_draws[0].logits,
                "expert placement changed short prompt logits");
        std::printf("PASS %d-token prompt: CPU jobs %llu, unchanged logits after placement changed\n",
                    n, static_cast<unsigned long long>(first.cpu_served - before.cpu_served));
    }
}

void run(const char* file, const fs::path& dir) {
    constexpr int n = 32;
    std::vector<TokenId> ids{1};
    RequestOptions r;
    r.execution.requested_output_tokens = n;
    r.execution.sampling.temperature = 0.0F;
    r.execution.constraint.capture_logits = true;
    r.output.raw = true;
    r.stop.include_model_defaults = false;
    for (int i = 0; i < n; ++i) {
        ids.push_back(2000 + (12913 * i) % 220000);
        r.execution.constraint.steps.push_back({ids.back()});
    }
    EngineOptions o;
    o.artifact_path = file;
    o.max_context = 128;
    o.prefill_chunk = 64;
    o.kv_capacity = KvCapacityPolicy::automatic();
    o.kv_cache = KvCacheStorage::Int8Group64;
    o.fast_paths = false;
    o.context_cache.enabled = false;
    o.expert_state_path = dir / "expert";
    require(fs::create_directory(dir), "fresh assist directory required");
    auto invalid = o;
    invalid.route_trace_path = dir / "expert.cpu-rates";
    bool refused = false;
    try { (void)Engine::plan(invalid); }
    catch (const std::invalid_argument& e) {
        refused = std::string_view(e.what()).find("distinct") != std::string_view::npos;
    }
    require(refused && fs::is_empty(dir), "rate output collision");

    std::vector<float> expected;
    {
        auto scoring = o;
        scoring.purpose = EnginePurpose::CausalScoring;
        Engine engine(scoring);
        ScoreOptions q;
        q.logits_positions.resize(n);
        std::iota(q.logits_positions.begin(), q.logits_positions.end(), 0);
        expected = engine.score_tokens(ids, 1, q).logits;
        require(expected.size() == n * 262144 && fs::is_empty(dir), "unrequested expert activity");
    }
    // Scoring is the reference for the prompt's own row alone. The other
    // rows are decode's, whose reference is a replay of the same request
    // once every routed expert is in a GPU frame.
    bool decode_reference = false;
    const auto verify = [&](bool graphs) {
        o.use_cuda_graph = graphs;
        const auto plan = Engine::plan(o);
        require(plan.fits, "CPU start refused");
        Engine engine(o);
        require(engine.options().use_cuda_graph == graphs, "wrong CPU graph route");
        const auto result = engine.generate(engine.prepare_tokens({ids.front()}), r);
        const auto stats = engine.runtime_stats();
        require(result.constrained_draws.size() == n && result.generated_token_ids.size() == n &&
                std::equal(result.generated_token_ids.begin(), result.generated_token_ids.end(), ids.begin() + 1),
                "forced trajectory");
        require(stats.expert_cache && stats.expert_cache->cpu_served && !stats.device_main_kv_occupied_pages,
                "no CPU jobs or pages leaked");
        const auto equal = [&](const auto& run, int i) {
            const auto& got = run.constrained_draws[i].logits;
            return got.size() == 262144 && std::equal(got.begin(), got.end(), expected.begin() + i * 262144);
        };
        require(equal(result, 0), "prompt logits differ from scoring");
        int replays = 0;
        for (auto last = *stats.expert_cache;; ++replays) {
            require(replays < 64, "the experts never became resident");
            const auto run = engine.generate(engine.prepare_tokens({ids.front()}), r);
            require(run.constrained_draws.size() == n, "replayed trajectory");
            const auto now = *engine.runtime_stats().expert_cache;
            const bool resident = now.cpu_served == last.cpu_served && now.hits - last.hits == now.routed - last.routed;
            last = now;
            if (!resident) { continue; }
            if (!decode_reference) {
                for (int i = 1; i < n; ++i) {
                    const auto& got = run.constrained_draws[i].logits;
                    require(got.size() == 262144, "reference logits");
                    std::copy(got.begin(), got.end(), expected.begin() + i * 262144);
                }
                decode_reference = true;
            }
            for (int i = 0; i < n; ++i) { require(equal(run, i), "GPU-only logits changed"); }
            break;
        }
        for (int i = 1; i < n; ++i) { require(equal(result, i), "CPU-assisted logits changed"); }
        std::printf("all experts on the GPU after %d replays\n", replays);
        std::printf("PASS CPU assist graph=%d routed=%llu served=%llu pinned staging=%llu bytes\n", graphs,
                    static_cast<unsigned long long>(stats.expert_cache->routed),
                    static_cast<unsigned long long>(stats.expert_cache->cpu_served),
                    static_cast<unsigned long long>(stats.memory.host.staging));
        engine.stop();
    };
    for (bool graphs : {false, true}) {
        verify(graphs); // destroy the Engine before observing shutdown sidecars
        // Keep the rate reading, but start the next arm with no resident ranking.
        require(fs::remove(o.expert_state_path), "missing test expert state");
    }

    // MXFP8 inputs: the CPU's sums are exact, the GPU's round, so the logits agree closely, not in bits. They must be
    // far nearer each other than the two precisions are.
    {
        auto mx = o;
        mx.expert_state_off = true;
        mx.expert_state_path.clear();
        mx.fast_paths = mx.a8_activations = true;
        {
            // A prompt call leaves its misses to the GPU here: sharing them with the CPU was measured with 16-bit experts alone.
            // An Engine of its own, for the prompt's experts stay in the GPU's frames.
            Engine cold(mx);
            auto prompt = r;
            prompt.execution.constraint = {};
            prompt.execution.requested_output_tokens = 1;
            (void)cold.generate(cold.prepare_tokens(ids), prompt);
            require(!cold.runtime_stats().expert_cache->cpu_served, "an MXFP8 prompt call shared its misses with the CPU");
        }
        Engine engine(mx);
        const auto distance = [](std::span<const float> a, std::span<const float> b) {
            double d = 0, s = 0;
            for (std::size_t i = 0; i < a.size(); ++i) {
                d += (a[i] - b[i]) * (a[i] - b[i]);
                s += b[i] * b[i];
            }
            return std::sqrt(d / s);
        };
        const auto mixed = engine.generate(engine.prepare_tokens({ids.front()}), r);
        auto last = *engine.runtime_stats().expert_cache;
        require(last.cpu_served, "no MXFP8 job reached the CPU");
        for (int replay = 0;; ++replay) {
            require(replay < 64, "the MXFP8 experts never became resident");
            const auto gpu = engine.generate(engine.prepare_tokens({ids.front()}), r);
            const auto now = *engine.runtime_stats().expert_cache;
            const bool resident = now.cpu_served == last.cpu_served && now.hits - last.hits == now.routed - last.routed;
            last = now;
            if (!resident) { continue; }
            double placement = 0, precision = 0;
            for (int i = 1; i < n; ++i) {
                const std::span<const float> want(gpu.constrained_draws[i].logits), got(mixed.constrained_draws[i].logits);
                require(want.size() == 262144 && got.size() == want.size(), "MXFP8 logits");
                placement += distance(got, want) / (n - 1);
                precision += distance(std::span<const float>(expected).subspan(i * 262144ULL, 262144), want) / (n - 1);
            }
            std::printf("MXFP8 logits, mean relative L2: CPU against GPU experts %.5f, 16-bit against MXFP8 %.5f\n",
                        placement, precision);
            require(placement < 0.25 * precision, "CPU-served MXFP8 experts differ from the GPU's");
            break;
        }
    }

    // Prompts on the BF16 expert kernels. Experts of few of a call's columns keep the exact sums, which the CPU shares: in wide calls by
    // default, in short ones with mxfp4-bf16-short-prompt. A prompt's logits are the same wherever its experts were.
    struct PromptCase {
        int tokens;
        bool named;
    };
    for (const auto& [tokens, named] : {PromptCase{1900, false}, PromptCase{600, true}}) {
        auto mixed = o;
        mixed.expert_state_off = true;
        mixed.expert_state_path.clear();
        mixed.fast_paths = true;
        mixed.max_context = mixed.prefill_chunk = 2048; // whose workspace one layer's frames can lend
        if (named) { mixed.fast_path_candidates = {FastPath::Mxfp4Bf16ShortPrompt}; }
        Engine engine(mixed);
        std::vector<TokenId> prompt(tokens);
        for (int i = 0; i < tokens; ++i) { prompt[i] = 2000 + static_cast<TokenId>((7919LL * i) % 220000); }
        auto ask = r;
        ask.execution.requested_output_tokens = 1;
        ask.execution.constraint.steps.resize(1);
        std::vector<float> first;
        std::uint64_t hits = 0, cold_hits = 0, served = 0;
        for (int i = 0; i < 12; ++i) {
            const auto before = i ? *engine.runtime_stats().expert_cache : ExpertCacheTotals{};
            const auto result = engine.generate(engine.prepare_tokens(prompt), ask);
            const auto now = *engine.runtime_stats().expert_cache;
            require(result.constrained_draws.size() == 1 && result.constrained_draws[0].logits.size() == 262144, "prompt logits");
            const auto& got = result.constrained_draws[0].logits;
            hits = now.hits - before.hits;
            if (i) {
                require(std::equal(got.begin(), got.end(), first.begin()), "a prompt's logits follow its experts' placement");
            } else {
                first = got;
                cold_hits = hits;
                served = now.cpu_served;
                require(served, "no expert of a prompt call reached the CPU");
            }
        }
        require(hits > cold_hits, "no expert moved between the prompts");
        std::printf("PASS prompt of %d tokens: %llu experts on the CPU, resident %llu then %llu, the same logits\n", tokens,
                    static_cast<unsigned long long>(served), static_cast<unsigned long long>(cold_hits), static_cast<unsigned long long>(hits));
    }

    auto tail = o;
    tail.expert_state_off = true;
    tail.expert_state_path.clear();
    tail.expert_tail_skip = 1;
    const auto reject = [](EngineOptions v) {
        try { (void)Engine::plan(v); } catch (const std::invalid_argument&) { return; }
        throw std::runtime_error("invalid tail configuration accepted");
    };
    reject(tail); // reproducible
    auto exact = tail;
    exact.lossless = true;
    exact.kv_cache = KvCacheStorage::BFloat16;
    exact.dense_weights = DenseWeights::Exact;
    reject(exact);
    tail.fast_paths = true;
    auto invalid_rank = tail;
    invalid_rank.expert_tail_skip = 10;
    reject(invalid_rank);
    auto scoring = tail;
    scoring.purpose = EnginePurpose::CausalScoring;
    reject(scoring);
    auto gpu_only = tail;
    gpu_only.a8_activations = true;
    reject(gpu_only);
    // Row 0 is compared with the reproducible route's prompt.
    tail.fast_path_exclusions = {FastPath::Mxfp4Bf16Prompt, FastPath::Bf16PromptMma, FastPath::Q8DualInt8};
    for (bool graphs : {false, true}) {
        tail.use_cuda_graph = graphs;
        Engine engine(tail);
        const auto& info = engine.load_summary();
        require(!info.request_invariant && info.prefill_signature.ends_with("-tail-1") &&
                !info.fast_paths_disabled && engine.options().expert_tail_skip == 1,
                "missing approximate tail reporting");
        const auto run = engine.generate(engine.prepare_tokens({ids.front()}), r);
        require(run.generated_token_ids.size() == n && run.constrained_draws.size() == n &&
                std::equal(run.generated_token_ids.begin(), run.generated_token_ids.end(), ids.begin() + 1),
                "tail changed forced trajectory");
        int changed = 0;
        for (int i = 0; i < n; ++i) {
            const auto& got = run.constrained_draws[i].logits;
            require(got.size() == 262144 && std::all_of(got.begin(), got.end(), [](float x) { return std::isfinite(x); }),
                    "invalid tail logits");
            const bool same = std::equal(got.begin(), got.end(), expected.begin() + i * 262144);
            require(i || same, "tail affected prompt");
            changed += !same;
        }
        require(changed, "tail did not affect a cold decode");
        std::printf("PASS rank 1 tail graph=%d changed %d/%d decode rows, prompt equal\n", graphs, changed, n - 1);
    }
}
} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--short-prompts") {
        const auto* full = std::getenv("INFERNIX_TEST_MISTRAL5_FULL");
        if (!full || !*full) { return 77; }
        try { short_prompts(full); }
        catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
        return 0;
    }
    const auto* file = std::getenv("INFERNIX_TEST_MISTRAL5_SLICE");
    const auto* dir = std::getenv("INFERNIX_TEST_MISTRAL5_CPU_DIR");
    if (!file || !*file || !dir || !*dir) { return 77; }
    try { run(file, dir); }
    catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    return 0;
}
