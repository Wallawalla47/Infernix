#pragma once

// How a request ends and what it leaves to the next, on one Engine of two lanes:
//
//   forced      a thinking budget's control is forced into the reply: with penalties set, the tokens counted are the
//               model's own, never the forced ones (where the family reports them, HostCounts), and a repeat gives the
//               same reply.
//   cancelled   a request cancelled while it decodes ends as cancelled; the lane it held serves a request that equals its
//               run alone, and what it cached serves the same prompt again.
//   concurrent  two requests at once equal their runs alone.

#include "models/conformance/family_record.h"
#include "runtime/contract/execution.h"

#include <atomic>
#include <string>
#include <utility>

namespace infernix::test::conformance {

// Asks for the end once the reply has begun: a cancellation inside the decode rounds. By the committed tokens, which
// count whether or not a family's session publishes text for them.
struct CancelAfterFirstTokens final : OutputSink {
    std::atomic<bool> begun{false};
    void start(GenerationStart) override {}
    void progress(PromptProgress) override {}
    void timing(GenerationTimingObservation at) override {
        if (at.generated_tokens >= 4) { begun = true; }
    }
    void publish(OutputDelta) override {}
    void tool_call(ToolCallDelta) override {}
};

inline int requests(const FamilyRecord& family, const char* artifact) {
    int failures  = 0;
    Engine engine = start_engine(start_options(family, artifact, 2));

    std::printf("== concurrent\n");
    const Tokens p = prompt(engine, 1100, 600), q = prompt(engine, 700, 700);
    const Tokens cold_p = generate(engine, p, 48, false).tokens, cold_q = generate(engine, q, 48, false).tokens;
    {
        GenerationHandle first  = engine.submit(engine.prepare_tokens(p), greedy(48, true));
        GenerationHandle second = engine.submit(engine.prepare_tokens(q), greedy(48, true));
        failures += check(first.wait().generated_token_ids == cold_p && second.wait().generated_token_ids == cold_q,
                          "two requests at once equal their runs alone");
    }

    std::printf("== cancelled\n");
    {
        const Tokens c       = prompt(engine, 900, 800);
        const Tokens cold_c  = generate(engine, c, 24, false).tokens;
        CancelAfterFirstTokens sink;
        GenerationHandle cut = engine.submit(engine.prepare_tokens(c), greedy(4096, true), OutputConsumerMode::Streaming,
                                             {.live_timings = true});
        const GenerationResult result = cut.wait(&sink, CancellationView([&] { return sink.begun.load(); }));
        failures += check(result.finish_reason == FinishReason::Cancelled && !result.generated_token_ids.empty() &&
                              result.generated_token_ids.size() < 4096,
                          "the request ends as cancelled while it decodes (" + std::to_string(result.generated_token_ids.size()) + " tokens)");
        failures += check(generate(engine, p, 48, true).tokens == cold_p, "the lane serves on");
        const Run again = generate(engine, c, 24, true);
        failures += check(again.reused > 0 && again.tokens == cold_c,
                          "the cancelled prompt's entries serve it again (reused " + std::to_string(again.reused) + ")");
    }

    std::printf("== forced\n");
    {
        const auto ask = [&] {
            PromptInput input;
            input.options.enable_thinking = true;
            input.messages.push_back({.role = ChatRole::User, .parts = {{.text = "Explain why there are infinitely many primes."}}});
            RequestOptions options                         = greedy(64, false);
            options.execution.thinking.budget              = 4;
            options.execution.sampling.frequency_penalty   = 0.5F;
            options.execution.sampling.presence_penalty    = 0.5F;
            return engine.generate(engine.prepare(std::move(input)), options);
        };
        const std::uint64_t before    = runtime::testing::penalty_counted().load();
        const GenerationResult first  = ask();
        const std::uint64_t counted   = runtime::testing::penalty_counted().load() - before;
        failures += check(first.thinking.applied && first.thinking.injected_tokens != 0, "the budget forced the end of thinking");
        // Without drafts or a pause: nothing, or every token the model drew but the last, which ends the request.
        const std::size_t drawn    = first.generated_token_ids.size() - first.thinking.injected_tokens;
        const std::size_t expected = family.host_counts == HostCounts::EveryDraw ? drawn - 1 : 0;
        if (family.host_counts != HostCounts::Unreported) {
            failures += check(counted == expected, "no forced token was counted (" + std::to_string(counted) + " counted from the host, " +
                                                       std::to_string(expected) + " expected, " +
                                                       std::to_string(first.thinking.injected_tokens) + " forced)");
        }
        failures += check(ask().generated_token_ids == first.generated_token_ids, "a repeat gives the same reply");
    }
    return failures;
}

} // namespace infernix::test::conformance
