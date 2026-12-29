// Opt-in. The real MXFP4 banks and token embedding are pinned once for the starts on the same weights that follow each other.
#include "infernix/engine.h"
#include "models/engine_host.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace infernix;

void check(bool value, const char* why) {
    if (!value) { throw std::runtime_error(why); }
}

// The plans come before the first start: they read the free memory, and after it the process keeps a loaded model.
struct Planned {
    EngineOptions options;
    EnginePlan plan;
};

Planned plan_run(EngineOptions options) {
    auto plan = Engine::plan(options);
    std::printf("plan %s fits %d weights %llu kv %llu workspace %llu\n", plan.architecture.c_str(), plan.fits,
                static_cast<unsigned long long>(plan.vram.weights_bytes),
                static_cast<unsigned long long>(plan.vram.kv_bytes),
                static_cast<unsigned long long>(plan.vram.workspace_bytes.value()));
    check(plan.fits && plan.architecture == "MistralLarge5ForCausalLM", "Mistral plan");
    return {std::move(options), std::move(plan)};
}

ScoreResult run(const Planned& planned_run) {
    const auto& [options, plan] = planned_run;
    Engine engine = infernix::test::start_engine(options);
    if (!options.lossless && options.dense_weights == DenseWeights::Automatic) {
        check(engine.options().dense_weights == DenseWeights::Dense8 &&
              engine.load_summary().weights_converted_at_load->weight_set == "dense8", "automatic Nano weights");
    }
    if (options.lossless) {
        check(engine.options().dense_weights == DenseWeights::Exact &&
              engine.load_summary().prefill_signature == "mistral5-lossless" &&
              engine.load_summary().weights_converted_at_load->matrices == 0, "lossless weights and arithmetic");
    }
    constexpr int vocab = 262144;
    const auto meta = engine.model_metadata();
    const auto mem = engine.memory_summary();
    check(meta.vocab_size == vocab && meta.embedding_size == 3072 && engine.load_summary().request_invariant,
          "Mistral metadata");
    // Packed BF16 matrices take what their escapes need, at most the plan's estimate.
    const bool packed = !options.lossless && engine.options().dense_weights != DenseWeights::Dense8;
    const auto held = mem.weights.capacity_bytes, planned = plan.vram.weights_bytes;
    check(packed ? held <= planned && held + (64ULL << 20) >= planned : held == planned, "weight capacity");
    check(mem.kv_payload_bytes == plan.vram.kv_bytes && mem.kv_capacity == 128, "KV capacity");
    check(mem.workspace.capacity_bytes == plan.vram.workspace_bytes, "workspace capacity");
    auto ids = engine.tokenize_text("A short test of causal scoring. Continue here.");
    check(ids.size() >= 6, "Tekken tokenization");
    ids.resize(6);
    ScoreOptions query;
    query.top_k = 3;
    query.candidates_per_position = 2;
    query.logits_positions = {0, 1, 2, 3};
    query.prompt_hidden_states = true;
    for (int i = 2; i < 6; ++i) {
        query.candidates.push_back(ids[i]);
        query.candidates.push_back(10000);
    }
    if (options.lossless) {
        bool rejected = false;
        try { (void)engine.score_tokens(ids, 2, query); }
        catch (const std::invalid_argument&) { rejected = true; }
        check(rejected, "lossless exposed prompt_hidden_states");
        query.prompt_hidden_states = false;
    }
    auto bad = query;
    bad.candidates.back() = vocab;
    bool refused = false;
    try { (void)engine.score_tokens(ids, 2, bad); }
    catch (const std::invalid_argument&) { refused = true; }
    check(refused, "accepted bad candidate");
    for (const auto position : {0U, 1U}) {
        bad = query;
        bad.logits_positions = {1, position};
        refused = false;
        try { (void)engine.score_tokens(ids, 2, bad); }
        catch (const std::invalid_argument&) { refused = true; }
        check(refused, "accepted descending or duplicate logit positions");
    }
    const auto result = engine.score_tokens(ids, 2, query);
    check(result.hidden_state_layers == (options.lossless ? 0 : 40) &&
          result.hidden_states.size() == (options.lossless ? 0 : 40 * 3072) &&
          result.logits.size() == 4 * vocab, "result shape");
    check(std::all_of(result.hidden_states.begin(), result.hidden_states.end(),
                      [](float v) { return std::isfinite(v); }), "invalid hidden state");
    double worst = 0;
    std::vector<int> order(vocab);
    for (int row = 0; row < 4; ++row) {
        const auto* logits = result.logits.data() + row * vocab;
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + 3, order.end(), [&](int i, int j) {
            return logits[i] > logits[j] || (logits[i] == logits[j] && i < j);
        });
        const double max = logits[order[0]];
        double sum = 0;
        for (int i = 0; i < vocab; ++i) { sum += std::exp(logits[i] - max); }
        const auto compare = [&](int id, float got) {
            const double error = std::abs((logits[id] - max) - std::log(sum) - got);
            check(error < 2e-5, "log probability");
            worst = std::max(worst, error);
        };
        compare(ids[row + 2], result.logprobs[row]);
        for (int k = 0; k < 3; ++k) {
            check(result.top_ids[3 * row + k] == order[k], "top three ordering");
            compare(order[k], result.top_logprobs[3 * row + k]);
        }
        for (int k = 0; k < 2; ++k) {
            compare(query.candidates[2 * row + k], result.candidate_logprobs[2 * row + k]);
        }
    }
    const auto best = engine.score_tokens(ids, 2, {.argmax_only = true});
    for (int i = 0; i < 4; ++i) { check(best.top_ids[i] == result.top_ids[i * 3], "argmax"); }
    engine.reset_memory_peaks();
    const auto repeat = engine.score_tokens(ids, 2, query);
    check(repeat.logits == result.logits && repeat.hidden_states == result.hidden_states, "stale scoring state");
    if (options.kv_cache == KvCacheStorage::Fp8E4M3Row256) {
        // Score only the last two targets after crossing a KV and index
        // page. Then a fresh short window must see no preceding history.
        std::vector<TokenId> longer(67);
        for (std::size_t i = 0; i < longer.size(); ++i) { longer[i] = ids[i % ids.size()]; }
        const auto tail = engine.score_tokens(longer, 65, {.logits_positions = {0, 1}});
        check(tail.logits.size() == 2 * vocab && std::isfinite(tail.logprobs.at(1)), "page crossing");
        check(engine.score_tokens(ids, 2, query).logits == result.logits, "stale second page");
    }
    std::printf("PASS Engine set %d chunk %u max error %.9g\n", static_cast<int>(options.dense_weights),
                options.prefill_chunk, worst);
    return result;
}

// Windows with one long beginning: the third continues from the state
// the second saved, and must give what it gives after another window.
// `name`'s KV format. K4V2, NVFP4 and K8V4 have an exact recent-key window, whose ring no longer holds the beginning's
// last keys when a later window comes, so they compute every window whole: only the results are checked, not the time. So do the
// mixed expert sums (mxfp4-bf16-short-prompt), which depend on a call's width.
void run_shared(EngineOptions options, const char* name) {
    const bool int8 = options.kv_cache == KvCacheStorage::Int8Group64;
    const bool continues = options.kv_cache != KvCacheStorage::Q4KeyVq2Value &&
                           options.kv_cache != KvCacheStorage::Nvfp4Group16 &&
                           options.kv_cache != KvCacheStorage::Fp8KeyNvfp4Value && options.fast_path_candidates.empty();
    options.max_context = 8192;
    if (!int8) { options.prefill_chunk = 1024; } // the default is 128 there
    // Lossless scoring is many times slower, so its beginnings are shorter (one of 1,024 tokens is worth keeping).
    const int whole_beginning = options.lossless ? 2048 : 6000, short_beginning = options.lossless ? 1280 : 3000;
    Engine engine = infernix::test::start_engine(options);
    check(engine.options().prefill_chunk == (int8 ? 4096U : 1024U), "scoring chunk");
    const auto seed = engine.tokenize_text("The harbour kept its lights on while the last of the boats came in from the cold sea. ");
    const auto window = [&](int shared, int tail, int salt) {
        std::vector<TokenId> ids(shared + tail);
        for (int i = 0; i < shared; ++i) { ids[i] = seed[(i + i / 97) % seed.size()]; }
        for (int i = 0; i < tail; ++i) { ids[shared + i] = 2000 + salt * 100 + i; }
        return ids;
    };
    const auto score = [&](const std::vector<TokenId>& ids) {
        ScoreOptions query;
        query.logits_positions = {0, 3};
        query.prompt_hidden_states = !options.lossless; // not offered on that route
        const auto began = std::chrono::steady_clock::now();
        auto result = engine.score_tokens(ids, static_cast<std::uint32_t>(ids.size() - 4), query);
        return std::pair{std::move(result), std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count()};
    };
    const auto same = [](const ScoreResult& a, const ScoreResult& b) {
        return a.logits == b.logits && a.logprobs == b.logprobs && a.hidden_states == b.hidden_states;
    };
    const auto target = window(whole_beginning, 40, 3), other = window(0, 40, 9), shorter = window(short_beginning, 40, 5);
    (void)score(other);
    const auto [fresh, whole] = score(target);
    (void)score(other);
    const auto brief = score(shorter).first;
    (void)score(other);
    (void)score(window(whole_beginning, 40, 1));
    (void)score(window(whole_beginning, 70, 2));
    const auto [resumed, rest] = score(target);
    check(same(resumed, fresh), "a continued window differs");
    check(same(score(target).first, fresh), "a repeated window differs");
    // A shorter shared beginning than the saved one, then the long one.
    check(same(score(shorter).first, brief), "a shorter shared beginning differs");
    check(same(score(target).first, fresh), "the longer beginning differs after it");
    std::printf("whole window %.2f s, continued %.2f s\n", whole, rest);
    check(!continues || rest < 0.6 * whole, "the shared beginning was computed again");
    // Two windows waiting together: the first may keep what the second shares while it runs. Same bits as alone.
    const auto left = window(whole_beginning, 50, 11), right = window(whole_beginning, 60, 12);
    const auto alone = [&](const std::vector<TokenId>& ids) {
        (void)score(other);
        return score(ids).first;
    };
    const auto left_alone = alone(left), right_alone = alone(right);
    (void)score(other);
    const auto began = std::chrono::steady_clock::now();
    auto running = std::async(std::launch::async, [&] { return score(other).first; }); // the two below queue behind it
    std::vector<std::future<ScoreResult>> waiting;
    for (const auto* ids : {&left, &right}) {
        waiting.push_back(std::async(std::launch::async, [&score, ids] { return score(*ids).first; }));
    }
    (void)running.get();
    check(same(waiting[0].get(), left_alone) && same(waiting[1].get(), right_alone), "windows that waited together differ");
    std::printf("two waiting windows %.2f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count());
    std::printf("PASS shared windows, %s KV%s, fast paths %d\n", name, options.lossless ? " (lossless)" : "", options.fast_paths);
}

} // namespace

int main(int argc, char** argv) {
    try {
        const auto* path = std::getenv("INFERNIX_TEST_MISTRAL5_FULL");
        if (!path || !*path) { return 77; }
        EngineOptions options;
        options.artifact_path = path;
        options.purpose = EnginePurpose::CausalScoring;
        if (argc == 3 && std::string_view(argv[1]) == "--shared") {
            const std::string_view kv = argv[2];
            if (kv == "int8") {
                options.kv_cache = KvCacheStorage::Int8Group64;
                run_shared(options, "int8");
                options.fast_path_candidates = {FastPath::Mxfp4Bf16ShortPrompt};
                run_shared(options, "int8");
                options.fast_path_candidates.clear();
                options.fast_paths = false;
                run_shared(options, "int8");
            } else if (kv == "k4v2") {
                options.kv_cache = KvCacheStorage::Q4KeyVq2Value;
                run_shared(options, "k4v2");
            } else if (kv == "nvfp4") {
                options.kv_cache = KvCacheStorage::Nvfp4Group16;
                run_shared(options, "nvfp4");
            } else if (kv == "k8v4") {
                options.kv_cache = KvCacheStorage::Fp8KeyNvfp4Value;
                run_shared(options, "k8v4");
            } else if (kv == "lossless") {
                options.kv_cache = KvCacheStorage::BFloat16;
                options.lossless = true;
                options.fast_paths = false;
                run_shared(options, "bf16");
            } else {
                std::fputs("usage: --shared int8|k4v2|nvfp4|k8v4|lossless\n", stderr);
                return 2;
            }
            return 0;
        }
        options.max_context = 65;
        options.prefill_chunk = 2;
        const auto narrow = plan_run(options);
        options.prefill_chunk = 5;
        const auto wider = plan_run(options);
        options.dense_weights = DenseWeights::Dense8;
        const auto named = plan_run(options);
        options.dense_weights = DenseWeights::Exact;
        const auto stored = plan_run(options);
        options.dense_weights = DenseWeights::Mixed8;
        const auto mixed = plan_run(options);
        options.kv_cache = KvCacheStorage::Fp8E4M3Row256;
        options.max_context = 67;
        options.dense_weights = DenseWeights::Dense8;
        options.prefill_chunk = 32;
        const auto paged = plan_run(options);
        options.lossless = true;
        options.fast_paths = false;
        const auto reject = [](const EngineOptions& o) {
            try { (void)Engine::plan(o); }
            catch (const std::invalid_argument&) { return; }
            throw std::runtime_error("incompatible lossless options accepted");
        };
        options.dense_weights = DenseWeights::Automatic;
        reject(options); // FP8 KV
        options.kv_cache = KvCacheStorage::BFloat16;
        options.dense_weights = DenseWeights::Dense8;
        reject(options);
        options.dense_weights = DenseWeights::Mixed8;
        reject(options);
        options.dense_weights = DenseWeights::Automatic;
        options.prefill_chunk = 5;
        const auto lossless = plan_run(options);
        options.dense_weights = DenseWeights::Exact;
        options.prefill_chunk = 2;
        const auto lossless_split = plan_run(options);
        options.purpose = EnginePurpose::Generation;
        options.speculative.backend = SpeculativeBackend::Mtp;
        reject(options);

        // The four starts on dense8 follow each other, then the other weights, then the three lossless starts.
        const auto a = run(narrow), b = run(wider), dense = run(named);
        check(a.logits == b.logits && a.hidden_states == b.hidden_states && a.logprobs == b.logprobs,
              "chunk dependence");
        check(dense.logits == b.logits && dense.hidden_states == b.hidden_states &&
              dense.logprobs == b.logprobs, "implicit and dense8 disagree");
        (void)run(paged);
        (void)run(stored);
        check(run(mixed).logits != dense.logits, "mixed8 and dense8 hold the same weights");
        const auto exact = run(lossless), split = run(lossless_split);
        check(exact.logits == split.logits && exact.top_ids == split.top_ids &&
              exact.logprobs == split.logprobs, "lossless chunk dependence");
        options.speculative = {};
        options.kv_capacity = KvCapacityPolicy::automatic();
        options.max_concurrency = 1;
        options.context_cache.enabled = false;
        options.use_cuda_graph = false;
        Engine engine = infernix::test::start_engine(options);
        const auto ids = engine.tokenize_text("A short test of causal scoring. Continue here.");
        const std::vector<TokenId> prefix(ids.begin(), ids.begin() + 2);
        RequestOptions request;
        request.execution.sampling.temperature = 0.0F;
        request.execution.requested_output_tokens = 4;
        request.execution.constraint.capture_logits = true;
        request.stop.include_model_defaults = false;
        request.output.raw = true;
        for (int i = 2; i < 6; ++i) { request.execution.constraint.steps.push_back({ids[i]}); }
        const auto result = engine.generate(engine.prepare_tokens(prefix), request);
        std::vector<float> captured;
        for (const auto& step : result.constrained_draws) {
            captured.insert(captured.end(), step.logits.begin(), step.logits.end());
        }
        check(captured == exact.logits, "lossless forced decode differs from public scoring");
        std::puts("PASS lossless full scoring, split and forced generation");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
