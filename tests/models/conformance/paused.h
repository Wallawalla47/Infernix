#pragma once

// A request paused, resumed and then failed leaves nothing it published before its pause either (hybrid-prefix-cache-spec
// §7.8): its prompt then finds no block and no snapshot of its own in the cache, and equals its cache-off run.
//
//   paused         inside its reply. Two requests outgrow a KV pool of one context, so the Engine pauses one of them (it picks
//                  which); once the other has completed and the paused one is restored, its next row reports non-finite
//                  logits. The other request's entries still serve its own prompt.
//   paused_prompt  inside its prompt, which a Program may resume another way (runtime::testing::prompt_pause_tokens: pressure
//                  gets there only by timing). First without a failure: its reply is its cache-off run's and its entries serve
//                  its prompt again. The pause comes after the prompt's first snapshot, which the ladder puts 4,096 tokens before
//                  its end: a family that takes none at a pause (Muse Glimmer) has nothing in the cache to find before it.
//   paused_counts  what a request paused inside its reply reports: when its client leaves while it waits, the times it had run;
//                  when it is restored and completes, the prompt tokens it made reusable, as a request that was not paused does.

#include "models/conformance/family_record.h"
#include "models/conformance/withdrawal.h"
#include "runtime/contract/execution.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <string>
#include <thread>
#include <utility>

namespace infernix::test::conformance {

// Two lanes on a KV pool of one context.
inline Engine paused_engine(const FamilyRecord& family, const char* artifact, std::uint32_t context) {
    EngineOptions options = start_options(family, artifact, 2);
    options.max_context   = context;
    options.kv_capacity   = KvCapacityPolicy::explicit_capacity(context);
    if (family.pause_is_fast_path) { options.fast_path_candidates.push_back(FastPath::Preemption); }
    return start_engine(std::move(options));
}

inline int left_nothing(Engine& engine, const Tokens& lost) {
    const Run retry = generate(engine, lost, 16, true);
    int failures    = check(retry.reused == 0 && retry.blocks == 0, "its prompt finds nothing of it (reused " + std::to_string(retry.reused) +
                                                                        ", cached blocks " + std::to_string(retry.blocks) + ")");
    failures += check(retry.tokens == generate(engine, lost, 16, false).tokens, "the retry equals the cache-off run");
    return failures;
}

inline int paused(const FamilyRecord& family, const char* artifact) {
    Engine engine = paused_engine(family, artifact, 4096);
    struct Side {
        Tokens prompt;
        std::atomic<bool> restored{false}, completed{false}, failed{false};
        std::string error;
    };
    std::array<Side, 2> sides; // 1,500 tokens and 1,200 outputs each: 5,400
    for (std::size_t i = 0; i < sides.size(); ++i) { sides[i].prompt = prompt(engine, 1500, 900 + static_cast<int>(i) * 100); }

    // Armed once, when one side is restored and the other has completed: the row that fails is then the restored side's own.
    // Asked at both events, whichever comes last: an aggregate wait() wakes for its observations and its end alone.
    std::atomic<bool> armed{false};
    const auto arm = [&](std::size_t i) {
        if (sides[i].restored && sides[1 - i].completed && !armed.exchange(true)) { runtime::testing::set_nonfinite_fault(1); }
    };
    std::array<GenerationHandle, 2> handles;
    for (std::size_t i = 0; i < sides.size(); ++i) {
        GenerationObservationOptions observation;
        observation.scheduling = [&, i](const GenerationSchedulingObservation& at) {
            if (at.transition != GenerationSchedulingTransition::Restored) { return; } // a Replay that follows samples no row
            sides[i].restored = true;
            arm(i);
        };
        handles[i] = engine.submit(engine.prepare_tokens(sides[i].prompt), greedy(1200, true), OutputConsumerMode::Aggregate, observation);
    }
    const auto wait = [&](std::size_t i) {
        try {
            (void)handles[i].wait();
            sides[i].completed = true;
            arm(1 - i);
        } catch (const std::exception& error) {
            sides[i].error  = error.what();
            sides[i].failed = true;
        }
    };
    std::thread other(wait, 1);
    wait(0);
    other.join();
    runtime::testing::set_nonfinite_fault(0);

    if (const int failures = check(armed, "one request was paused, and restored after the other completed")) { return failures; }
    const std::size_t victim = sides[0].failed ? 0 : 1;
    const Side &lost = sides[victim], &kept = sides[1 - victim];
    int failures = check(lost.failed && kept.completed && lost.error.find("non-finite") != std::string::npos,
                         "the restored request fails with non-finite logits" + (lost.error.empty() ? std::string() : " (" + lost.error + ")"));
    failures += left_nothing(engine, lost.prompt);
    const Run again = generate(engine, kept.prompt, 16, true);
    failures += check(again.blocks != 0 && again.tokens == generate(engine, kept.prompt, 16, false).tokens,
                      "the other request's entries serve its prompt, which equals its cache-off run (reused " + std::to_string(again.reused) +
                          ", cached blocks " + std::to_string(again.blocks) + ")");
    return failures;
}

inline int paused_counts(const FamilyRecord& family, const char* artifact) {
    Engine engine = paused_engine(family, artifact, 4096);
    int failures  = 0;
    const auto alone = generate(engine, prompt(engine, 1500, 60000), 700, true).created;
    for (const bool leaves : {true, false}) {
        std::array<GenerationHandle, 2> handles;
        std::array<std::atomic<bool>, 2> paused{};
        for (std::size_t i = 0; i < handles.size(); ++i) {
            GenerationObservationOptions observation;
            observation.scheduling = [&, i](const GenerationSchedulingObservation& at) {
                if (at.transition == GenerationSchedulingTransition::Paused) { paused[i] = true; }
            };
            const Tokens p = prompt(engine, 1500, 61000 + static_cast<int>(i) * 100 + (leaves ? 0 : 1000));
            handles[i]     = engine.submit(engine.prepare_tokens(p), greedy(1200, true), OutputConsumerMode::Aggregate, observation);
        }
        std::array<GenerationResult, 2> results;
        const auto wait = [&](std::size_t i) {
            results[i] = handles[i].wait(nullptr, CancellationView([&, i] { return leaves && paused[i].load(); }));
        };
        std::thread other(wait, 1);
        wait(0);
        other.join();
        const std::size_t at = paused[0] ? 0 : 1;
        failures += check(paused[at], "one request was paused");
        if (leaves) {
            const GenerationTimings& times = results[at].timings;
            failures += check(results[at].finish_reason == FinishReason::Cancelled && times.prefill_seconds > 0.0 && times.decode_seconds > 0.0,
                              "cancelled while it was paused, it reports the times it had run (" + std::to_string(times.prefill_seconds) + " s of prompt, " +
                                  std::to_string(times.decode_seconds) + " s of decoding)");
        } else {
            const auto created = results[at].cache_created_prompt_tokens;
            failures += check(created == alone, "completed after a pause, it reports the prompt tokens it made reusable (" +
                                                    std::to_string(created.value_or(0)) + ", " + std::to_string(alone.value_or(0)) + " without a pause)");
        }
    }
    return failures;
}

inline int paused_prompt(const FamilyRecord& family, const char* artifact) {
    Engine engine = paused_engine(family, artifact, 8192);
    int failures  = 0;
    for (const bool fails : {false, true}) {
        const Tokens p = prompt(engine, 6144, fails ? 3100 : 3000); // the ladder's snapshot at 2,048
        bool in_prompt = false, restored = false, failed = false;
        GenerationObservationOptions observation;
        observation.scheduling = [&](const GenerationSchedulingObservation& at) {
            in_prompt = in_prompt || (at.transition == GenerationSchedulingTransition::PauseStarted && at.request_decode_tokens == 0);
            if (at.transition != GenerationSchedulingTransition::Restored) { return; }
            restored = true;
            if (fails) { runtime::testing::set_nonfinite_fault(1); }
        };
        Tokens tokens;
        runtime::testing::prompt_pause_tokens() = 4000;
        try {
            tokens = engine.submit(engine.prepare_tokens(p), greedy(16, true), OutputConsumerMode::Aggregate, observation).wait().generated_token_ids;
        } catch (const std::exception& error) { failed = failed_nonfinite(error); }
        runtime::testing::prompt_pause_tokens() = 0;
        runtime::testing::set_nonfinite_fault(0);
        failures += check(in_prompt && restored, "the request was paused inside its prompt and restored");
        failures += check(failed == fails, fails ? "it fails with non-finite logits" : "it completes");
        if (failures != 0) { return failures; }
        if (fails) {
            failures += left_nothing(engine, p);
        } else {
            failures += check(tokens == generate(engine, p, 16, false).tokens, "its reply equals its cache-off run");
            const Run again = generate(engine, p, 16, true);
            failures += check(again.reused != 0 && again.tokens == tokens, "its entries serve its prompt (reused " + std::to_string(again.reused) + ")");
        }
    }
    return failures;
}

} // namespace infernix::test::conformance
