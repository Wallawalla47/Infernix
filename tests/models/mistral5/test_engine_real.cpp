// Opt-in. Each Engine pins the real MXFP4 banks and token embedding.
#include "infernix/engine.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace {

using namespace infernix;

void check(bool value, const char* why) {
    if (!value) { throw std::runtime_error(why); }
}

ScoreResult run(EngineOptions options) {
    const auto plan = Engine::plan(options);
    std::printf("plan %s fits %d weights %llu kv %llu workspace %llu\n", plan.architecture.c_str(), plan.fits,
                static_cast<unsigned long long>(plan.vram.weights_bytes),
                static_cast<unsigned long long>(plan.vram.kv_bytes),
                static_cast<unsigned long long>(plan.vram.workspace_bytes.value()));
    check(plan.fits && plan.architecture == "MistralLarge5ForCausalLM", "Mistral plan");
    Engine engine(options);
    if (!options.lossless && options.mistral5_weights == Mistral5Weights::Automatic) {
        check(engine.options().mistral5_weights == Mistral5Weights::Dense8 &&
              engine.load_summary().weights_converted_at_load->weight_set == "dense8", "automatic Nano weights");
    }
    if (options.lossless) {
        check(engine.options().mistral5_weights == Mistral5Weights::Exact &&
              engine.load_summary().prefill_signature == "mistral5-lossless" &&
              engine.load_summary().weights_converted_at_load->matrices == 0, "lossless weights and arithmetic");
    }
    constexpr int vocab = 262144;
    const auto meta = engine.model_metadata();
    const auto mem = engine.memory_summary();
    check(meta.vocab_size == vocab && meta.embedding_size == 3072 && engine.load_summary().request_invariant,
          "Mistral metadata");
    // Packed BF16 matrices take what their escapes need, at most the plan's estimate.
    const bool packed = !options.lossless && engine.options().mistral5_weights != Mistral5Weights::Dense8;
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
    std::printf("PASS Engine set %d chunk %u max error %.9g\n", static_cast<int>(options.mistral5_weights),
                options.prefill_chunk, worst);
    return result;
}

} // namespace

int main() {
    try {
        const auto* path = std::getenv("INFERNIX_TEST_MISTRAL5_FULL");
        if (!path || !*path) { return 77; }
        EngineOptions options;
        options.artifact_path = path;
        options.purpose = EnginePurpose::CausalScoring;
        options.max_context = 65;
        options.prefill_chunk = 2;
        const auto a = run(options);
        options.prefill_chunk = 5;
        const auto b = run(options);
        check(a.logits == b.logits && a.hidden_states == b.hidden_states && a.logprobs == b.logprobs,
              "chunk dependence");
        options.mistral5_weights = Mistral5Weights::Dense8;
        const auto dense = run(options);
        check(dense.logits == b.logits && dense.hidden_states == b.hidden_states &&
              dense.logprobs == b.logprobs, "implicit and dense8 disagree");
        options.mistral5_weights = Mistral5Weights::Exact;
        (void)run(options);
        auto mixed = options;
        mixed.mistral5_weights = Mistral5Weights::Mixed8;
        check(run(mixed).logits != dense.logits, "mixed8 and dense8 hold the same weights");
        options.kv_cache = KvCacheStorage::Fp8E4M3Row256;
        options.max_context = 67;
        options.mistral5_weights = Mistral5Weights::Dense8;
        options.prefill_chunk = 32;
        (void)run(options);
        options.lossless = true;
        options.fast_paths = false;
        const auto reject = [](const EngineOptions& o) {
            try { (void)Engine::plan(o); }
            catch (const std::invalid_argument&) { return; }
            throw std::runtime_error("incompatible lossless options accepted");
        };
        options.mistral5_weights = Mistral5Weights::Automatic;
        reject(options); // FP8 KV
        options.kv_cache = KvCacheStorage::BFloat16;
        options.mistral5_weights = Mistral5Weights::Dense8;
        reject(options);
        options.mistral5_weights = Mistral5Weights::Mixed8;
        reject(options);
        options.mistral5_weights = Mistral5Weights::Automatic;
        options.prefill_chunk = 5;
        const auto exact = run(options);
        options.mistral5_weights = Mistral5Weights::Exact;
        options.prefill_chunk = 2;
        const auto split = run(options);
        check(exact.logits == split.logits && exact.top_ids == split.top_ids &&
              exact.logprobs == split.logprobs, "lossless chunk dependence");
        options.purpose = EnginePurpose::Generation;
        options.speculative.backend = SpeculativeBackend::Mtp;
        reject(options);
        options.speculative = {};
        options.kv_capacity = KvCapacityPolicy::automatic();
        options.max_concurrency = 1;
        options.context_cache.enabled = false;
        options.use_cuda_graph = false;
        Engine engine(options);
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
