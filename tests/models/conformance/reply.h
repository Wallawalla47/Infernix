#pragma once

// What a reply leaves for its conversation's next turn (free-cache-resume, and the idle next-turn prefill of hybrid-prefix-cache-spec
// §7.9).
//
//   reply      on the default route a prompt that repeats a request's prompt and reply resumes at the reply's end, one token before its
//              own, and goes on as the longer reply would have: the cached state is the one the reply was decoded with. A decision's
//              reply is not kept. Where replies
//              are kept on the reproducible route too (FamilyRecord::replies_exact), a next turn there equals its cache-off run, and so
//              does a request paused inside its reply, which resumes from that state without computing a token again.
//   next_turn  a reply that comes back other than it was decoded finds nothing of the above. Engine::prefill_next_turn computes the
//              history while the Engine is idle, and the next request resumes at its end: after a text, then after a tool call. Each adds
//              more than the 64 tokens a pass is worth past the snapshot before the reply.

#include "models/conformance/family_record.h"
#include "models/conformance/paused.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace infernix::test::conformance {

// The default route, without a drafter.
inline EngineOptions default_options(const FamilyRecord& family, const char* artifact) {
    EngineOptions options = start_options(family, artifact, 2);
    options.fast_paths    = true;
    options.fast_path_candidates.clear();
    return options;
}

inline Tokens joined(Tokens first, const Tokens& second) {
    first.insert(first.end(), second.begin(), second.end());
    return first;
}

inline int exact_replies(const FamilyRecord& family, const char* artifact) {
    std::printf("== reproducible\n");
    Engine engine      = paused_engine(family, artifact, 4096);
    const Tokens p     = prompt(engine, 1100, 1300);
    const Tokens first = generate(engine, p, 96, true).tokens;
    const Tokens turn  = joined(joined(p, first), prompt(engine, 300, 1400));
    const Run next     = generate(engine, turn, 32, true);
    int failures       = check(next.reused + 1 == p.size() + first.size() && next.tokens == generate(engine, turn, 32, false).tokens,
                               "the next turn resumes at the reply's end and equals its cache-off run (reused " + std::to_string(next.reused) + ")");

    // 1,500 tokens and 640 outputs each: 4,280, more than the pool, so the Engine pauses one of them inside its reply.
    std::array<Tokens, 2> prompts, cold;
    std::array<GenerationHandle, 2> handles;
    for (std::size_t i = 0; i < prompts.size(); ++i) {
        prompts[i] = prompt(engine, 1500, 1500 + static_cast<int>(i) * 100);
        cold[i]    = generate(engine, prompts[i], 640, false).tokens;
    }
    for (std::size_t i = 0; i < prompts.size(); ++i) { handles[i] = engine.submit(engine.prepare_tokens(prompts[i]), greedy(640, true)); }
    std::uint64_t pauses = 0, replayed = 0;
    bool equal = true;
    for (std::size_t i = 0; i < prompts.size(); ++i) {
        const GenerationResult result = handles[i].wait();
        equal    = equal && result.generated_token_ids == cold[i];
        pauses   += result.scheduling.preemptions;
        replayed += result.scheduling.replayed_tokens;
    }
    failures += check(pauses != 0 && replayed == 0, "a request was paused and computed nothing again (" + std::to_string(pauses) + " pauses, " +
                                                        std::to_string(replayed) + " tokens)");
    return failures + check(equal, "both equal their cache-off runs");
}

inline int reply(const FamilyRecord& family, const char* artifact) {
    int failures = 0;
    {
        Engine engine      = start_engine(default_options(family, artifact));
        const Tokens p     = prompt(engine, 1500, 1200);
        const Tokens whole = generate(engine, p, 160, false).tokens;
        const Tokens alone = generate(engine, p, 96, false).tokens;
        failures += check(whole.size() == 160 && std::equal(alone.begin(), alone.end(), whole.begin()), "a reply of 96 tokens begins one of 160");
        // With the cache on, the prompt runs in other calls, which end where a snapshot is taken. On this route they may round differently, and
        // the reply may leave the other one at a near-equal choice (Qwen3.6-35B-A3B): below, what the same prompt gives without the cache counts.
        const Tokens first = generate(engine, p, 96, true).tokens;
        if (!std::equal(first.begin(), first.end(), whole.begin())) { std::printf("        with the cache on the reply is another one\n"); }
        const Run next = generate(engine, joined(p, first), 64, true);
        failures += check(next.reused + 1 == p.size() + first.size(),
                          "a prompt that repeats the reply resumes at its end (reused " + std::to_string(next.reused) + ")");
        // The kernels of a prompt and of a reply round differently on this route, and a choice between two near-equal tokens can show
        // it (the 27B's official NVFP4 artifact): what the same prompt gives without the cache is as good. A wrong state gives neither.
        failures += check(next.tokens == Tokens(whole.begin() + 96, whole.end()) || next.tokens == generate(engine, joined(p, first), 64, false).tokens,
                          "it goes on as the reply would have, or as the prompt does without the cache");
        // A decision (/v1/decide) has no next turn: its reply takes no room from a conversation's.
        const Tokens question      = prompt(engine, 1500, 2100);
        RequestOptions decided     = greedy(96, true);
        decided.execution.decision = true;
        const Tokens decision      = engine.generate(engine.prepare_tokens(question), decided).generated_token_ids;
        const Run after            = generate(engine, joined(question, decision), 8, true);
        failures += check(decision.size() == 96 && after.reused < question.size(),
                          "a decision's reply is not kept (reused " + std::to_string(after.reused) + ")");
    }
    return family.replies_exact ? failures + exact_replies(family, artifact) : failures;
}

inline int next_turn(const FamilyRecord& family, const char* artifact) {
    EngineOptions options                                = default_options(family, artifact);
    options.context_cache.hybrid.next_turn_prefill_quiet = std::chrono::milliseconds{20};
    Engine engine                                        = start_engine(std::move(options));
    const auto message = [](ChatRole role, std::string text) {
        ChatMessage out{.role = role};
        out.parts.push_back({.text = std::move(text)});
        return out;
    };
    std::string stock;
    for (int i = 0; i < 60; ++i) { stock += "Shelf " + std::to_string(i) + " holds " + std::to_string(i * 37 % 101) + " boxes of colour " + std::to_string(i % 7) + ".\n"; }
    std::vector<ChatMessage> chat{message(ChatRole::User, stock + "Which shelf should be filled first?")};
    const auto input = [&] {
        PromptInput out;
        out.messages           = chat;
        out.options.tool_jsons = {R"({"type":"function","function":{"name":"count_boxes","description":"Counts the boxes on a shelf.",)"
                                  R"("parameters":{"type":"object","properties":{"shelf":{"type":"integer"},"note":{"type":"string"}},)"
                                  R"("required":["shelf"]}}})"};
        return out;
    };
    const auto ended = [](const RuntimeStats& s) {
        return s.next_turn_prefills_completed + s.next_turn_prefills_yielded + s.next_turn_prefills_skipped + s.next_turn_prefills_dropped;
    };
    std::string plan;
    for (int i = 0; i < 12; ++i) { plan += "Take " + std::to_string(7 + 3 * i) + " boxes to shelf " + std::to_string(11 + 5 * i) + ", which holds the fewest. "; }
    plan += "Then stop.";
    int failures = 0;
    for (const bool calls : {false, true}) {
        std::printf("== after a %s\n", calls ? "tool call" : "text");
        ChatMessage answer = message(ChatRole::Assistant, calls ? "" : plan);
        if (calls) {
            answer.parts.clear();
            answer.tool_calls.push_back({.id = "call_a1", .name = "count_boxes", .arguments_json = R"({"shelf": 30, "note": ")" + plan + "\"}"});
        }
        const std::uint32_t asked = generate_chat(engine, input(), 1).prompt;
        chat.push_back(answer);
        const RuntimeStats before = engine.runtime_stats();
        engine.prefill_next_turn(input());
        for (int i = 0; i < 6000 && ended(engine.runtime_stats()) == ended(before); ++i) { std::this_thread::sleep_for(std::chrono::milliseconds(10)); }
        failures += check(engine.runtime_stats().next_turn_prefills_completed == before.next_turn_prefills_completed + 1, "the idle Engine computed the history");
        ChatMessage more = message(calls ? ChatRole::Tool : ChatRole::User, calls ? "9 boxes" : "And after those?");
        if (calls) { more.tool_call_id = "call_a1"; }
        chat.push_back(more);
        const ChatRun next = generate_chat(engine, input(), 16);
        // What the history does not hold: the new message in its frame, and the generation prompt.
        failures += check(next.run.reused > asked && next.run.reused + 32 >= next.prompt,
                          "the next request resumes at its end (reused " + std::to_string(next.run.reused) + " of " + std::to_string(next.prompt) +
                              "; the request before had " + std::to_string(asked) + ")");
        if (family.replies_exact) { // a prompt's bits do not depend on where its calls start
            failures += check(next.run.tokens == generate_chat(engine, input(), 16, false).run.tokens, "it equals its cache-off run");
        }
    }
    return failures;
}

} // namespace infernix::test::conformance
