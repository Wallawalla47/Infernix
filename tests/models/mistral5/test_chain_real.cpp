// A chain is a different physical execution of the same sampled requests.
// Compare to the public plain route, including across a page boundary.
#include "infernix/engine.h"
#include "runtime/contract/execution.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
using namespace infernix;

void check(bool result, const char* message) {
    if (!result) { throw std::runtime_error(message); }
}

struct Trial {
    std::vector<TokenId> input;
    RequestOptions request;
    std::vector<TokenId> plain;
    FinishReason reason{};
};

void verify_penalties(Engine& engine, const Trial& t) {
    auto capture = t.request;
    capture.execution.constraint.capture_logits = true;
    for (const auto id : t.plain) { capture.execution.constraint.steps.push_back({id}); }
    const auto replay = engine.generate(engine.prepare_tokens(t.input), capture);
    check(replay.constrained_draws.size() == t.plain.size(), "penalty logit history");
    std::vector<int> count(262144);
    for (std::size_t i = 0; i < t.plain.size(); ++i) {
        const auto& logits = replay.constrained_draws[i].logits;
        check(logits.size() == count.size(), "penalty vocabulary");
        int winner = 0;
        float maximum = -std::numeric_limits<float>::infinity();
        for (int id = 0; id < 262144; ++id) {
            const float score = logits[id] - count[id] * 2.0F;
            if (score > maximum) { maximum = score; winner = id; }
        }
        check(winner == t.plain[i], "frequency penalty counted incorrectly");
        ++count[t.plain[i]];
    }
    // Force an observable decision between the first generated token and
    // a fresh one. Put the crossover between one and two occurrences.
    const auto& logits = replay.constrained_draws[1].logits;
    const auto prior = t.plain.front();
    int other = -1;
    for (int id = 0; id < 262144; ++id) {
        const float gap = logits[prior] - logits[id];
        if (std::abs(gap) >= 0.125F && std::abs(gap) < 3.0F) { other = id; break; }
    }
    check(other >= 0, "need two logits within penalty range");
    const float penalty = (logits[prior] - logits[other]) / 1.5F;
    const auto choose = [&](int occurrences) {
        return logits[prior] - penalty * occurrences > logits[other] ? prior : other;
    };
    check(choose(1) != choose(2), "mutation did not change the predicted winner");
    capture.execution.requested_output_tokens = 2;
    capture.execution.sampling.frequency_penalty = penalty;
    capture.execution.constraint.steps = {{prior}, {prior, other}};
    const auto probe = engine.generate(engine.prepare_tokens(t.input), capture);
    check(probe.generated_token_ids == std::vector<TokenId>{prior, choose(1)}, "doubled penalty on second draw");
    std::printf("penalty %.6f: one count %d, two counts %d\n", penalty, choose(1), choose(2));
}

void test(const char* path) {
    EngineOptions opts;
    opts.artifact_path = path;
    opts.max_context = 128;
    opts.prefill_chunk = 13;
    opts.kv_capacity = KvCapacityPolicy::automatic();
    opts.context_cache.enabled = false;
    opts.use_cuda_graph = false;
    opts.fast_paths = false;
    std::vector<Trial> cases;
    const auto plain_plan = Engine::plan(opts);
    {
        Engine plain(opts);
        const auto text = plain.tokenize_text("The capital of France is Paris. The capital of Italy is Rome. ");
        RequestOptions greedy;
        greedy.output.raw = true;
        greedy.stop.include_model_defaults = false;
        greedy.execution.requested_output_tokens = 22;
        greedy.execution.sampling.temperature = 0.0F;
        greedy.execution.sampling.seed = 17;
        for (int n : {1, 61, 125}) {
            Trial trial;
            for (int i = 0; i < n; ++i) { trial.input.push_back(text[i % text.size()]); }
            trial.request = greedy;
            cases.push_back(trial);
        }
        auto sampled = greedy;
        sampled.execution.sampling.temperature = 0.8F;
        sampled.execution.sampling.top_k = 10;
        sampled.execution.sampling.presence_penalty = 0.625F;
        sampled.execution.sampling.frequency_penalty = 0.25F;
        cases.push_back({text, sampled});
        auto penalized = greedy;
        penalized.execution.sampling.frequency_penalty = 2.0F;
        cases.push_back({text, penalized});
        auto forced = greedy;
        forced.execution.requested_output_tokens = 2;
        forced.execution.constraint.steps = {{text.front()}, {text.back()}};
        cases.push_back({text, forced});
        for (auto& t : cases) {
            auto result = plain.generate(plain.prepare_tokens(t.input), t.request);
            t.plain = std::move(result.generated_token_ids);
            t.reason = result.finish_reason;
        }
        verify_penalties(plain, cases[4]);
        auto stop = greedy;
        stop.stop.token_ids = {cases[1].plain.at(4)};
        auto result = plain.generate(plain.prepare_tokens(cases[1].input), stop);
        check(result.finish_reason == FinishReason::StopToken, "plain stop");
        cases.push_back({cases[1].input, stop, std::move(result.generated_token_ids), result.finish_reason});
    }
    opts.speculative.backend = SpeculativeBackend::Mtp;
    opts.max_concurrency = 2;
    bool refused = false;
    try { (void)Engine::plan(opts); } catch (const std::invalid_argument&) { refused = true; }
    check(refused, "unsupported multi-lane MTP");
    opts.max_concurrency = 1;
    for (const auto depth : {1U, 3U, 7U}) {
        opts.speculative.draft_tokens = depth;
        const auto plan = Engine::plan(opts);
        check(plan.fits && plan.vram.weights_bytes > plain_plan.vram.weights_bytes &&
              plan.vram.minimum_reservation_bytes > plain_plan.vram.minimum_reservation_bytes, "missing draft cost");
        Engine engine(opts);
        check(engine.options().speculative.backend == SpeculativeBackend::Mtp &&
              engine.options().speculative.draft_tokens == depth, "MTP not resolved");
        std::size_t accepted = 0, drafted = 0;
        for (const auto& t : cases) {
            const auto result = engine.generate(engine.prepare_tokens(t.input), t.request);
            const auto& stats = result.speculative;
            std::printf("depth %u prompt %zu emitted %zu rounds %llu accepted %llu/%llu fallback %llu\n",
                        depth, t.input.size(), result.generated_token_ids.size(),
                        static_cast<unsigned long long>(stats.rounds), static_cast<unsigned long long>(stats.accepted_tokens),
                        static_cast<unsigned long long>(stats.drafted_tokens), static_cast<unsigned long long>(stats.fallback_steps));
            if (result.generated_token_ids != t.plain) {
                for (std::size_t i = 0; i < t.plain.size() && i < result.generated_token_ids.size(); ++i) {
                    if (t.plain[i] != result.generated_token_ids[i]) {
                        std::printf("first mismatch at %zu: plain %d, chain %d\n", i, t.plain[i], result.generated_token_ids[i]);
                        break;
                    }
                }
                throw std::runtime_error("MTP vs plain");
            }
            check(result.finish_reason == t.reason, "MTP finish reason");
            check(stats.enabled && stats.backend == SpeculativeBackend::Mtp && stats.draft_window == depth, "stats");
            if (!t.request.execution.constraint.empty()) {
                check(!stats.rounds && stats.fallback_steps, "constrained step should use plain sampler");
            } else if (t.plain.size() > 2) {
                check(stats.rounds && stats.drafted_tokens <= stats.rounds * depth, "missing verification");
                check(result.expert_cache && result.expert_cache->decode_routed > 0 &&
                      result.expert_cache->decode_hits <= result.expert_cache->decode_routed, "cache interval");
                if (depth == 1 && &t == &cases.front()) {
                    // The first prompt can land every prefill miss.
                    // Require additional landings during verification.
                    const auto cache = engine.runtime_stats().expert_cache;
                    const auto& uses = *result.expert_cache;
                    check(cache && cache->landed > uses.routed - uses.decode_routed,
                          "no verification records landed");
                }
            }
            accepted += stats.accepted_tokens;
            drafted += stats.drafted_tokens;
        }
        check(accepted && accepted < drafted, "need both matched and rejected proposals");
        const auto& t = cases[1];
        runtime::testing::set_nonfinite_fault(2);
        bool failed = false;
        try { (void)engine.generate(engine.prepare_tokens(t.input), t.request); }
        catch (const std::exception& e) { failed = std::string_view(e.what()).find("non-finite") != std::string_view::npos; }
        runtime::testing::set_nonfinite_fault(0);
        check(failed, "verification fault not propagated");
        const auto retry = engine.generate(engine.prepare_tokens(t.input), t.request);
        check(retry.generated_token_ids == t.plain, "stale provisional state on reuse");
        const auto stats = engine.runtime_stats();
        check(stats.memory.device.mtp_kv && !stats.device_main_kv_occupied_pages &&
              stats.speculative_accepted_tokens >= accepted, "chain resource and acceptance counters");
    }
    std::puts("PASS greedy and sampled MTP, termination, frontier and fault recovery");
}
} // namespace

int main() {
    const auto* path = std::getenv("INFERNIX_TEST_MISTRAL5_FULL");
    if (!path || !*path) { return 77; }
    try {
        test(path);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
