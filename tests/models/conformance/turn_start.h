#pragma once

// Where a turn began stays in the cache after its reply (hybrid-prefix-cache-spec §9.3), on the default route.
//
//   turn_start   a chat of turns too short for a snapshot of their own, each of which resumes at the end of the reply before it,
//                beside other prompts that keep the Host tier full. Its last turn, asked for again, resumes where it began.
//   turn_start_pass  the idle pass over a finished turn whose reply comes back other than it was decoded: the pass resumes at
//                the turn's end too, and moves nothing on, so the turn asked for again still resumes there in a full Host tier.
//   turn_start_paused  a turn that was paused inside its reply and has ended, asked for again in a full Host tier: the pause's own
//                snapshot, which its resume read, has not taken the place of the turn's start.
//   hold_end     a tool-call hold ends at its deadline although the Engine stays idle.
//   packed_rows  under --kv-dtype bf16p, a prompt that ends or pauses before its first token with a row that has no packed form
//                leaves nothing in the cache: no sampled round has read the row's flag then.

#include "models/conformance/family_record.h"
#include "models/conformance/reply.h"
#include "runtime/contract/execution.h"

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>
#include <thread>
#include <utility>

namespace infernix::test::conformance {

// Other prompts until the Host tier has given up `snapshots` of them, those worth least first; whether it did. They save less than a
// quarter of what a turn of these scenarios does, and that is what its kept start is worth: it stays, and one given up at once goes.
inline bool fill_host_tier(Engine& engine, int& salt, std::uint64_t snapshots) {
    const std::uint64_t until = engine.runtime_stats().hybrid_host_snapshot_evictions + snapshots;
    for (int i = 0; i < 240 && engine.runtime_stats().hybrid_host_snapshot_evictions < until; ++i) {
        (void)generate(engine, prompt(engine, 250, salt += 100), 2, true);
    }
    return engine.runtime_stats().hybrid_host_snapshot_evictions >= until;
}

inline int turn_start(const FamilyRecord& family, const char* artifact) {
    EngineOptions options                                = default_options(family, artifact);
    options.context_cache.host_capacity_bytes            = std::size_t{1} << 30U;
    options.context_cache.hybrid.next_turn_prefill_quiet = std::chrono::milliseconds{0};
    Engine engine = start_engine(std::move(options));
    int salt = 20000, failures = 0;
    // The first prompt is long enough for a snapshot of its own, beside which the first reply's is worth its few tokens: the others'
    // prompts begin after the second turn, whose start is that reply.
    Tokens history = prompt(engine, 2500, 9000);
    Run last       = generate(engine, history, 96, true);
    bool full      = true;
    std::string elsewhere;
    for (int turn = 1; turn < 5; ++turn) {
        const std::size_t end = history.size() + last.tokens.size() - 1; // the last token of a reply is never computed
        history               = joined(joined(std::move(history), last.tokens), prompt(engine, 24, 9100 + turn * 50));
        last                  = generate(engine, history, 96, true);
        if (last.reused != end) { elsewhere += "; turn " + std::to_string(turn) + " at " + std::to_string(last.reused) + ", not " + std::to_string(end); }
        full = full && fill_host_tier(engine, salt, 1);
    }
    failures += check(elsewhere.empty() && full, "each turn resumes at the end of the reply before it, and the Host tier is full" + elsewhere);
    const Run again = generate(engine, history, 8, true);
    failures += check(again.reused >= last.reused, "the last turn, asked for again, resumes where it began (reused " + std::to_string(again.reused) +
                                                       ", " + std::to_string(last.reused) + " at first)");
    return failures;
}

inline int turn_start_pass(const FamilyRecord& family, const char* artifact) {
    EngineOptions options                                = default_options(family, artifact);
    options.context_cache.host_capacity_bytes            = std::size_t{1} << 30U;
    options.context_cache.hybrid.next_turn_prefill_quiet = std::chrono::milliseconds{20};
    Engine engine = start_engine(std::move(options));
    std::string stock, other;
    for (int i = 0; i < 230; ++i) { stock += "Shelf " + std::to_string(i) + " holds " + std::to_string(i * 37 % 101) + " boxes of colour " + std::to_string(i % 7) + ".\n"; }
    for (int i = 0; i < 14; ++i) { other += "Take " + std::to_string(7 + 3 * i) + " boxes to shelf " + std::to_string(11 + 5 * i) + ", which holds the fewest. "; }
    PromptInput asked;
    asked.messages.push_back({.role = ChatRole::User, .parts = {{.text = stock + "Which shelf should be filled first?"}}});
    const ChatRun first = generate_chat(engine, asked, 96);
    PromptInput history = asked; // the reply comes back as another text: the pass leaves the reply's own path
    history.messages.push_back({.role = ChatRole::Assistant, .parts = {{.text = other}}});
    engine.prefill_next_turn(std::move(history));
    for (int i = 0; i < 1000 && engine.runtime_stats().next_turn_prefills_completed == 0; ++i) { std::this_thread::sleep_for(std::chrono::milliseconds(10)); }
    int failures = check(engine.runtime_stats().next_turn_prefills_completed == 1, "the idle Engine computed the history");
    int salt = 30000;
    // The reply's own snapshot may go before the start. No more than two evictions: the start is worth a quarter of its value, so the
    // others' newer snapshots outrank it in time, as they should (Inkling 2: at the third where only three images fit).
    failures += check(fill_host_tier(engine, salt, 2), "the Host tier is full");
    const ChatRun again = generate_chat(engine, asked, 8);
    return failures + check(again.run.reused + 64 >= first.prompt, "the turn, asked for again, resumes near its end (reused " + std::to_string(again.run.reused) +
                                                                       " of " + std::to_string(first.prompt) + ")");
}

inline int turn_start_paused(const FamilyRecord& family, const char* artifact) {
    EngineOptions options                                = default_options(family, artifact);
    options.max_context                                  = 4096;
    options.kv_capacity                                  = KvCapacityPolicy::explicit_capacity(options.max_context);
    options.context_cache.host_capacity_bytes            = std::size_t{2} << 30U; // both conversations, of up to five 190 MiB images
    options.context_cache.hybrid.next_turn_prefill_quiet = std::chrono::milliseconds{0};
    Engine engine = start_engine(std::move(options));
    // Two conversations whose second turns outgrow a KV pool of one context: the Engine pauses one of them, it picks which.
    std::array<Tokens, 2> asked;
    std::array<std::uint32_t, 2> began{};
    std::array<std::atomic<bool>, 2> restored{};
    std::array<GenerationHandle, 2> handles;
    for (int i = 0; i < 2; ++i) {
        const Tokens first = prompt(engine, 60, 70000 + i * 1000); // too short for a snapshot of its own: the turn's start is the only one
        asked[i]           = joined(joined(first, generate(engine, first, 1650, true).tokens), prompt(engine, 24, 70500 + i * 1000));
    }
    for (int i = 0; i < 2; ++i) {
        GenerationObservationOptions observation;
        observation.scheduling = [&, i](const GenerationSchedulingObservation& at) {
            if (at.transition == GenerationSchedulingTransition::Restored) { restored[i] = true; }
        };
        handles[i] = engine.submit(engine.prepare_tokens(asked[i]), greedy(1200, true), OutputConsumerMode::Aggregate, observation);
    }
    std::thread other([&] { began[1] = handles[1].wait().reused_prompt_tokens; });
    began[0] = handles[0].wait().reused_prompt_tokens;
    other.join();
    const int at = restored[0] ? 0 : 1;
    if (const int failed = check(restored[at] && began[at] >= 1700, "a turn that resumed was paused inside its reply and restored")) { return failed; }
    int failures    = check(engine.runtime_stats().hybrid_host_snapshot_evictions == 0, "the Host tier holds both conversations");
    int salt        = 72000;
    failures       += check(fill_host_tier(engine, salt, 3), "the Host tier is full"); // the pause's snapshot goes too
    const Run again = generate(engine, asked[at], 8, true);
    return failures + check(again.reused >= began[at], "asked for again, it resumes where it began (reused " + std::to_string(again.reused) + ", " +
                                                           std::to_string(began[at]) + " at first)");
}

inline int hold_end(const FamilyRecord& family, const char* artifact) {
    EngineOptions options                                = default_options(family, artifact);
    options.context_cache.hybrid.tool_call_hold          = std::chrono::milliseconds{3000};
    options.context_cache.hybrid.next_turn_prefill_quiet = std::chrono::milliseconds{0};
    Engine engine = start_engine(std::move(options));
    PromptInput input;
    input.messages.push_back({.role = ChatRole::User, .parts = {{.text = "Count the boxes on shelf 30."}}});
    if (family.always_reasons) {
        input.options.reasoning_effort = ReasoningEffort::Low;
    } else {
        input.options.enable_thinking = false;
    }
    input.options.tool_jsons = {R"({"type":"function","function":{"name":"count_boxes","description":"Counts the boxes on a shelf.",)"
                                R"("parameters":{"type":"object","properties":{"shelf":{"type":"integer"}},"required":["shelf"]}}})"};
    RequestOptions call              = greedy(600, true);
    call.stop.include_model_defaults = true;
    call.tool_choice.mode            = ToolChoiceMode::Required;
    // A second request in the same cycle as the reply's end applies the hold; without one the Engine is idle at once.
    GenerationHandle beside       = engine.submit(engine.prepare_tokens(prompt(engine, 40, 6000)), greedy(900, false));
    const GenerationResult called = engine.submit(engine.prepare(std::move(input)), call).wait();
    for (int i = 0; i < 100 && engine.runtime_stats().hybrid_held_snapshots == 0; ++i) { std::this_thread::sleep_for(std::chrono::milliseconds(10)); }
    const std::uint32_t held = engine.runtime_stats().hybrid_held_snapshots;
    int failures = check(called.tool_calls.size() == 1 && held != 0, "a reply that calls a tool is held (" + std::to_string(held) + " snapshots)");
    { const GenerationHandle left = std::move(beside); } // its client leaves, and the Engine is idle before the hold runs out
    for (int i = 0; i < 100 && engine.runtime_stats().running_requests != 0; ++i) { std::this_thread::sleep_for(std::chrono::milliseconds(10)); }
    const RuntimeStats idle = engine.runtime_stats();
    failures += check(idle.running_requests == 0 && idle.hybrid_held_snapshots != 0, "the Engine is idle and the hold still runs");
    for (int i = 0; i < 600 && engine.runtime_stats().hybrid_held_snapshots != 0; ++i) { std::this_thread::sleep_for(std::chrono::milliseconds(10)); }
    return failures + check(engine.runtime_stats().hybrid_held_snapshots == 0, "the idle Engine lets go of it once its time has passed");
}

inline int packed_rows(const FamilyRecord& family, const char* artifact) {
    EngineOptions options = start_options(family, artifact, 2);
    options.kv_cache      = KvCacheStorage::Bf16Packed;
    if (family.pause_is_fast_path) { options.fast_path_candidates.push_back(FastPath::Preemption); }
    Engine engine = start_engine(std::move(options));
    int failures  = 0;
    for (const bool pauses : {false, true}) {
        const Tokens p = prompt(engine, 6144, pauses ? 7100 : 7000);
        struct Ignore final : OutputSink {
            void start(GenerationStart) override {}
            void progress(PromptProgress) override {}
            void timing(GenerationTimingObservation) override {}
            void publish(OutputDelta) override {}
            void tool_call(ToolCallDelta) override {}
        } sink;
        runtime::testing::request_unpackable_prompt_fault(); // the prompt's first call
        const auto reported = [] { return !runtime::testing::unpackable_prompt_fault().load(); };
        if (pauses) { runtime::testing::prompt_pause_tokens() = 4000; }
        std::atomic<bool> restored{false};
        GenerationObservationOptions observation;
        observation.scheduling = [&](const GenerationSchedulingObservation& at) {
            if (at.transition == GenerationSchedulingTransition::Restored) { restored = true; }
        };
        GenerationHandle handle = engine.submit(engine.prepare_tokens(p), greedy(16, true), OutputConsumerMode::Streaming, observation);
        const GenerationResult result =
            pauses ? handle.wait(&sink) : handle.wait(&sink, CancellationView(reported)); // cancelled right after that call
        runtime::testing::prompt_pause_tokens() = 0;
        failures += check(!runtime::testing::take_unpackable_prompt_fault(), "a call of the prompt reported a row with no packed form");
        if (pauses) {
            failures += check(restored && result.scheduling.snapshot_restores == 0,
                              "the paused request starts again from the root (" + std::to_string(result.scheduling.snapshot_restores) + " restored from a snapshot)");
        } else {
            failures += check(result.finish_reason == FinishReason::Cancelled && result.generated_token_ids.empty(), "the request ends inside its prompt");
            const Run retry = generate(engine, p, 1, true);
            failures += check(retry.reused == 0 && retry.blocks == 0, "its prompt finds nothing of it (reused " + std::to_string(retry.reused) +
                                                                          ", cached blocks " + std::to_string(retry.blocks) + ")");
        }
    }
    return failures;
}

} // namespace infernix::test::conformance
