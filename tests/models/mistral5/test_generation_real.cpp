// Public generation, with greedy teacher forcing on a separate scoring
// Engine. Two requests share no state except immutable model resources.
#include "infernix/engine.h"
#include "runtime/contract/execution.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace {

using namespace infernix;

void check(bool ok, const char* why) {
    if (!ok) { throw std::runtime_error(why); }
}

void test(const char* path) {
    EngineOptions opts;
    opts.artifact_path = path;
    opts.max_context = 128;
    opts.prefill_chunk = 4;
    opts.max_concurrency = 2;
    opts.kv_capacity = KvCapacityPolicy::automatic();
    opts.context_cache.enabled = false;
    opts.use_cuda_graph = false;
    opts.fast_paths = false;
    std::vector<TokenId> prompt, generated;
    float readout = 0;
    {
        const auto plan = Engine::plan(opts);
        check(plan.fits && plan.vram.kv_tokens == 256, "generation plan");
        Engine engine(opts);
        prompt = engine.tokenize_text("The capital of France is");
        const auto other = engine.tokenize_text("The colour of the sky is");
        RequestOptions request;
        request.execution.requested_output_tokens = 6;
        request.execution.sampling.temperature = 0.0F;
        request.execution.sampling.seed = 33;
        request.execution.readout_tokens = {prompt[0], other.back()};
        request.stop.include_model_defaults = false;
        request.output.raw = true;
        const auto solo = engine.generate(engine.prepare_tokens(prompt), request);
        generated = solo.generated_token_ids;
        check(solo.finish_reason == FinishReason::OutputLimit && generated.size() == 6, "greedy generation length");
        check(solo.readout && solo.readout->top_token == generated[0], "prompt readout");
        readout = solo.readout->top_logprob;
        std::printf("greedy %s\n", engine.detokenize(generated).c_str());
        auto a = engine.submit(engine.prepare_tokens(other), request);
        auto b = engine.submit(engine.prepare_tokens(prompt), request);
        const auto sibling = a.wait();
        check(b.wait().generated_token_ids == generated, "greedy batching");
        check(sibling.generated_token_ids == engine.generate(engine.prepare_tokens(other), request).generated_token_ids,
              "sibling batching");
        auto survivor = engine.submit(engine.prepare_tokens(prompt), request);
        auto cancel = engine.submit(engine.prepare_tokens(other), request);
        const auto aborted = cancel.wait(nullptr, CancellationView([] { return true; }));
        check(aborted.finish_reason == FinishReason::Cancelled, "cancelled row");
        check(survivor.wait().generated_token_ids == generated, "surviving row");
        auto sampled = request;
        sampled.execution.sampling.temperature = 0.8F;
        sampled.execution.sampling.top_k = 10;
        sampled.execution.sampling.presence_penalty = 0.5F;
        const auto first = engine.generate(engine.prepare_tokens(prompt), sampled);
        auto c = engine.submit(engine.prepare_tokens(other), request);
        auto d = engine.submit(engine.prepare_tokens(prompt), sampled);
        check(d.wait().generated_token_ids == first.generated_token_ids, "sampling seed or penalties");
        (void)c.wait();

        auto forced = request;
        forced.execution.requested_output_tokens = 2;
        forced.execution.constraint.steps = {{prompt[0]}, {other.back()}};
        forced.execution.constraint.observe = {{other.back()}, {prompt[0]}};
        const auto constrained = engine.generate(engine.prepare_tokens(prompt), forced);
        check(constrained.generated_token_ids == std::vector<TokenId>{prompt[0], other.back()} &&
              constrained.constrained_draws.size() == 2 && constrained.constrained_draws[0].mass > 0,
              "constrained draws");
        const auto stats = engine.runtime_stats();
        check(stats.execution.decode_by_batch[1].count > 0, "no two-row decode ran");
        std::printf("two-row decode rounds %llu\n", static_cast<unsigned long long>(stats.execution.decode_by_batch[1].count));
        std::vector<TokenId> boundary(125);
        for (std::size_t i = 0; i < boundary.size(); ++i) { boundary[i] = prompt[i % prompt.size()]; }
        const auto capped = engine.generate(engine.prepare_tokens(boundary), request);
        check(capped.generated_token_ids.size() == 4 && capped.finish_reason == FinishReason::ContextCapacity,
              "terminal context boundary");
        check(engine.generate(engine.prepare_tokens(prompt), request).generated_token_ids == generated, "lane reuse");
        runtime::testing::set_nonfinite_fault(2);
        bool rejected = false;
        try { (void)engine.generate(engine.prepare_tokens(prompt), request); }
        catch (const std::exception& e) { rejected = std::string_view(e.what()).find("non-finite") != std::string_view::npos; }
        runtime::testing::set_nonfinite_fault(0);
        check(rejected && engine.generate(engine.prepare_tokens(prompt), request).generated_token_ids == generated,
              "bad row recovery");
        PromptInput question;
        question.messages.push_back({.role = ChatRole::User, .parts = {{.text = "Reply with red or green."}}});
        question.options.reasoning_effort = ReasoningEffort::Low;
        RequestOptions choice;
        choice.execution.requested_output_tokens = 32;
        choice.execution.thinking.budget = 3;
        choice.execution.sampling.temperature = 0.0F;
        choice.constraint = OutputConstraint::choice({"red", "green"});
        const auto answer = engine.generate(engine.prepare(std::move(question)), choice);
        check(answer.content == "red" || answer.content == "green", "chat choice");
        std::puts("PASS context limit, slot reuse, failed row cleanup and choice grammar");
        std::puts("PASS generation, concurrent rows, cancellation, sampling and constrained draws");
    }

    opts.purpose = EnginePurpose::CausalScoring;
    Engine scoring(opts);
    auto ids = prompt;
    ids.insert(ids.end(), generated.begin(), generated.end());
    const auto oracle = scoring.score_tokens(ids, static_cast<std::uint32_t>(prompt.size()), {.top_k = 1});
    check(oracle.top_ids == generated, "greedy continuation differs from teacher forcing");
    check(std::abs(oracle.top_logprobs.front() - readout) < 2e-5, "readout differs from teacher forcing");
    std::puts("PASS teacher forcing and readout");
}

} // namespace

int main() {
    try {
        const auto* path = std::getenv("INFERNIX_TEST_MISTRAL5_FULL");
        if (!path || !*path) { return 77; }
        test(path);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
