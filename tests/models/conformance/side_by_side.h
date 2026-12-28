#pragma once

// Two requests and one cache, on the default route.
//
//   side_by_side  two prompts with a long common beginning, computed at the same time because neither waits for the other: the
//                 blocks they share take one page each, so once the shorter request has ended the longer one reaches its
//                 context limit in a KV pool of one context.
//   free_lane     two conversations on two lanes. A conversation's next turn takes the free lane at once, though an older state of
//                 its own still lies there.

#include "models/conformance/family_record.h"
#include "models/conformance/reply.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <optional>
#include <string>
#include <thread>
#include <utility>

namespace infernix::test::conformance {

// `timeout_ms`: a request waits for a neighbour's snapshot for a quarter of this, and for its lane for all of it. Nothing where that shows
// nothing about shared blocks: the second request got no lane in that time, or the first was done before the second began.
inline std::optional<int> side_by_side_within(const FamilyRecord& family, const char* artifact, std::uint32_t timeout_ms) {
    EngineOptions options      = default_options(family, artifact);
    options.max_context        = 4096;
    options.kv_capacity        = KvCapacityPolicy::explicit_capacity(options.max_context);
    options.pending_timeout_ms = timeout_ms;
    Engine engine       = start_engine(std::move(options));
    const Tokens shared = prompt(engine, 1536, 40000); // twice in the pool while both compute it
    const Tokens p = joined(shared, prompt(engine, 60, 41000)), q = joined(shared, prompt(engine, 60, 42000));
    const std::uint64_t before = engine.runtime_stats().hybrid_blocks_duplicate;
    // Still there when the longer one publishes the common blocks: a request that ends before gives its pages back first.
    GenerationHandle shorter   = engine.submit(engine.prepare_tokens(p), greedy(32, true));
    GenerationHandle longer    = engine.submit(engine.prepare_tokens(q), greedy(4096 - static_cast<std::uint32_t>(q.size()), true));
    (void)shorter.wait();
    std::string error;
    std::size_t tokens = 0;
    try {
        tokens = longer.wait().generated_token_ids.size();
    } catch (const std::exception& failure) { error = failure.what(); }
    if (error.find("expired while waiting for admission") != std::string::npos) { return std::nullopt; }
    const std::uint64_t doubled = engine.runtime_stats().hybrid_blocks_duplicate - before;
    const bool whole            = tokens + q.size() == 4096;
    if (doubled < 8 && whole) { return std::nullopt; }
    return check(doubled >= 8, "both computed the common beginning (" + std::to_string(doubled) + " blocks twice, at " + std::to_string(timeout_ms) + " ms)") +
           check(whole, "the longer request reaches its context limit (" + std::to_string(tokens) + " tokens" + (error.empty() ? "" : "; " + error) + ")");
}

inline int side_by_side(const FamilyRecord& family, const char* artifact) {
    // The short waits first: Qwen4-35B-A3B computes the common beginning in about the 50 ms that a wait at 200 ms takes.
    for (const std::uint32_t timeout_ms : {40U, 80U, 200U, 2000U}) {
        if (const std::optional<int> failures = side_by_side_within(family, artifact, timeout_ms)) { return *failures; }
    }
    return check(false, "the second request computed the common beginning beside the first");
}

// A long prompt beside another request's reply (`beside_replies`): the reply goes on between the prompt's units, on a family that divides
// its wide calls by layers in the middle of one, and both have the tokens that they have alone. The reply ends at the prompt's start, in
// its middle or after it.
inline int beside_replies(const FamilyRecord& family, const char* artifact) {
    EngineOptions options       = start_options(family, artifact, 2);
    options.max_context         = 8192;
    options.kv_capacity         = KvCapacityPolicy::explicit_capacity(2 * options.max_context);
    options.prefill_chunk       = 2048;
    options.context_cache       = {};
    options.context_cache.enabled = false;
    options.fast_path_candidates.clear(); // Qwen4's FreeCacheResume needs the cache
    Engine engine = start_engine(std::move(options));
    const auto start = [&](const Tokens& ids, std::uint32_t outputs) { return engine.submit(engine.prepare_tokens(ids), greedy(outputs, false)); };
    const Tokens talk = prompt(engine, 300, 61000), text = prompt(engine, 6500, 62000);
    const Tokens said = start(talk, 400).wait().generated_token_ids, alone = start(text, 24).wait().generated_token_ids;
    int failures = 0;
    for (const std::uint32_t outputs : {8U, 40U, 400U}) {
        GenerationHandle beside = start(talk, outputs);
        std::this_thread::sleep_for(std::chrono::milliseconds(40)); // its first tokens
        const Tokens read  = start(text, 24).wait().generated_token_ids;
        const Tokens reply = beside.wait().generated_token_ids;
        failures += check(read == alone && reply == Tokens(said.begin(), said.begin() + outputs),
                          "a long prompt beside a reply of " + std::to_string(outputs) + " tokens: both as alone");
    }
    return failures;
}

inline int free_lane(const FamilyRecord& family, const char* artifact) {
    EngineOptions options                                = default_options(family, artifact);
    options.context_cache.hybrid.next_turn_prefill_quiet = std::chrono::milliseconds{0};
    Engine engine = start_engine(std::move(options));
    const auto start = [&](const Tokens& ids, std::uint32_t outputs) { return engine.submit(engine.prepare_tokens(ids), greedy(outputs, true)); };
    // The other conversation's first turn takes the first lane; this one's ends on the second, which stays as it is left.
    const Tokens other = prompt(engine, 700, 50000);
    Tokens chat        = prompt(engine, 1500, 51000);
    GenerationHandle beside = start(other, 700);
    chat = joined(joined(std::move(chat), start(chat, 48).wait().generated_token_ids), prompt(engine, 24, 52000));
    const Tokens said = beside.wait().generated_token_ids;
    // Its second turn runs on the first lane and ends 65 tokens further, the least a snapshot is taken for: to compute them again
    // from the older state may look cheaper than to restore the newer one.
    const Tokens second = generate(engine, chat, 41, true).tokens;
    chat = joined(joined(std::move(chat), second), prompt(engine, 24, 53000));
    // The other conversation takes the first lane again, for a long reply.
    beside = start(joined(joined(other, said), prompt(engine, 24, 54000)), 1500);
    std::this_thread::sleep_for(std::chrono::milliseconds(100)); // its lane first
    const auto asked             = std::chrono::steady_clock::now();
    const GenerationResult third = start(chat, 8).wait();
    const double seconds         = std::chrono::duration<double>(std::chrono::steady_clock::now() - asked).count();
    const bool running           = engine.runtime_stats().running_requests != 0;
    (void)beside.wait();
    // From the second turn's end, or from its beginning where a family takes no snapshot of so short a reply.
    return check(third.reused_prompt_tokens + 66 >= chat.size() && running,
                 "the next turn starts on the free lane beside the other's reply, and resumes (" + std::to_string(seconds) + " s, reused " +
                     std::to_string(third.reused_prompt_tokens) + " of " + std::to_string(chat.size()) + ")");
}

} // namespace infernix::test::conformance
