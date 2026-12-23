#pragma once

// Tool-call holds (hybrid-prefix-cache-spec §9.7), on the default route with a Host tier of 1 GiB. Two conversations of one length end
// their first turn, the first in a tool call. Others of that length then fill the cache twice over, and both come back: the first
// resumes, the second, which was used later and so would outlast it, finds nothing.

#include "models/conformance/family_record.h"
#include "models/conformance/reply.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace infernix::test::conformance {

inline int tool_hold(const FamilyRecord& family, const char* artifact) {
    EngineOptions options                                = default_options(family, artifact);
    options.context_cache.host_capacity_bytes            = std::size_t{1} << 30U;
    options.context_cache.hybrid.tool_call_hold          = std::chrono::minutes{10}; // longer than the test
    options.context_cache.hybrid.next_turn_prefill_quiet = std::chrono::milliseconds{0};
    Engine engine                                        = start_engine(std::move(options));
    const auto message = [](ChatRole role, std::string text) {
        ChatMessage out{.role = role};
        if (!text.empty()) { out.parts.push_back({.text = std::move(text)}); }
        return out;
    };
    const auto conversation = [&](int salt) {
        std::string stock = "Hall " + std::to_string(salt) + ".\n";
        for (int i = 0; i < 60; ++i) {
            stock += "Shelf " + std::to_string(i) + " holds " + std::to_string((i * 37 + salt) % 101) + " boxes of colour " + std::to_string(i % 7) + ".\n";
        }
        PromptInput out;
        out.messages                = {message(ChatRole::User, stock + "Count the boxes on shelf 30.")};
        if (family.always_reasons) {
            out.options.reasoning_effort = ReasoningEffort::Low;
        } else {
            out.options.enable_thinking = false;
        }
        out.options.tool_jsons      = {R"({"type":"function","function":{"name":"count_boxes","description":"Counts the boxes on a shelf.",)"
                                       R"("parameters":{"type":"object","properties":{"shelf":{"type":"integer"}},"required":["shelf"]}}})"};
        return out;
    };

    PromptInput held              = conversation(11);
    PreparedPrompt first          = engine.prepare(PromptInput(held));
    const std::uint32_t asked     = first.summary().prompt_tokens;
    RequestOptions call           = greedy(600, true); // with the reasoning before it, where there is some
    call.stop.include_model_defaults = true;
    call.tool_choice.mode         = ToolChoiceMode::Required;
    const GenerationResult called = engine.generate(std::move(first), call);
    int failures = check(called.tool_calls.size() == 1 && engine.runtime_stats().hybrid_tool_call_holds == 1, "a reply that calls a tool is held");
    if (failures != 0) { return failures; }

    PromptInput free          = conversation(12);
    const std::uint32_t other = generate_chat(engine, free, 8).prompt;
    failures += check(engine.runtime_stats().hybrid_tool_call_holds == 1, "one that does not is not");

    // Conversations like the second one, whose snapshots are worth what its are: until the cache has given up twice what it holds. Counted
    // as the snapshots made less those there: one goes with its Host slabs, or with a block that found no room on the Host.
    const auto made = [](const RuntimeStats& stats) { return stats.hybrid_taps_created + stats.hybrid_endpoints_created; };
    const RuntimeStats before = engine.runtime_stats();
    std::uint64_t evicted = 0, kept_there = 1;
    int fillers = 0;
    for (; fillers < 160 && evicted < 2 * kept_there; ++fillers) {
        (void)generate_chat(engine, conversation(100 + fillers), 8);
        const RuntimeStats stats = engine.runtime_stats();
        kept_there               = std::max<std::uint64_t>(stats.hybrid_snapshots, 1);
        const std::uint64_t all  = made(stats) - made(before) + before.hybrid_snapshots;
        evicted                  = all > kept_there ? all - kept_there : 0;
    }
    failures += check(evicted >= 2 * kept_there, "other conversations filled the cache twice (" + std::to_string(fillers) + " of them, " +
                                                     std::to_string(evicted) + " snapshots evicted, " + std::to_string(kept_there) + " kept)");

    ChatMessage reply = message(ChatRole::Assistant, called.content);
    reply.tool_calls  = {{.id = "call_a1", .name = called.tool_calls[0].name, .arguments_json = called.tool_calls[0].arguments_json}};
    ChatMessage tool  = message(ChatRole::Tool, "9 boxes");
    tool.tool_call_id = "call_a1";
    held.messages.push_back(std::move(reply));
    held.messages.push_back(std::move(tool));
    free.messages.push_back(message(ChatRole::Assistant, "Nine boxes."));
    free.messages.push_back(message(ChatRole::User, "And on shelf 31?"));
    const ChatRun lost = generate_chat(engine, std::move(free), 1);
    const ChatRun kept = generate_chat(engine, std::move(held), 1);
    failures += check(lost.run.reused < other / 2, "the conversation without a hold was evicted (reused " + std::to_string(lost.run.reused) + " of " +
                                                       std::to_string(lost.prompt) + ")");
    return failures + check(kept.run.reused + 64 >= asked, "the held one resumes (reused " + std::to_string(kept.run.reused) + " of " +
                                                               std::to_string(kept.prompt) + "; its first prompt had " + std::to_string(asked) + ")");
}

} // namespace infernix::test::conformance
