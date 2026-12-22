#pragma once

// A request paused for room, resumed and then failed leaves nothing it published before its pause either
// (hybrid-prefix-cache-spec §7.8). Two requests outgrow a KV pool of one context, so the Engine pauses one of them; once the
// other has completed and the paused one is restored, its next row reports non-finite logits. Its prompt then resumes from
// nothing and equals its cache-off run, and the other request's entries still serve its own prompt.
//
// The Engine picks which request it pauses; the scheduling observer says which.

#include "models/conformance/family_record.h"
#include "models/conformance/withdrawal.h"
#include "runtime/contract/execution.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <exception>
#include <string>
#include <thread>
#include <utility>

namespace infernix::test::conformance {

inline int paused(const FamilyRecord& family, const char* artifact) {
    constexpr std::uint32_t kPool = 4096, kPrompt = 1500, kOutputs = 1200; // two of them: 5,400 tokens
    EngineOptions options = start_options(family, artifact, 2);
    options.max_context   = kPool;
    options.kv_capacity   = KvCapacityPolicy::explicit_capacity(kPool);
    Engine engine         = start_engine(std::move(options));

    struct Side {
        Tokens prompt, cold;
        std::atomic<bool> restored{false}, completed{false}, failed{false};
        std::string error;
    };
    std::array<Side, 2> sides;
    for (std::size_t i = 0; i < sides.size(); ++i) {
        sides[i].prompt = prompt(engine, kPrompt, 900 + static_cast<int>(i) * 100);
        sides[i].cold   = generate(engine, sides[i].prompt, 16, false).tokens;
    }

    // Armed once, by whichever side is alone and restored: the row that fails is then its own.
    std::atomic<bool> armed{false};
    const auto arm = [&](std::size_t i) {
        if (sides[i].restored && sides[1 - i].completed && !armed.exchange(true)) { runtime::testing::set_nonfinite_fault(1); }
    };
    {
        std::array<GenerationHandle, 2> handles;
        for (std::size_t i = 0; i < sides.size(); ++i) {
            GenerationObservationOptions observation;
            observation.scheduling = [&, i](const GenerationSchedulingObservation& at) {
                if (at.transition == GenerationSchedulingTransition::RecoveryComplete) { sides[i].restored = true; }
            };
            handles[i] = engine.submit(engine.prepare_tokens(sides[i].prompt), greedy(kOutputs, true), OutputConsumerMode::Aggregate, observation);
        }
        const auto wait = [&](std::size_t i) {
            try {
                // The cancellation is asked for at every wakeup of wait(): a place to arm from, never a cancellation.
                (void)handles[i].wait(nullptr, CancellationView([&, i] {
                    arm(i);
                    return false;
                }));
                sides[i].completed = true;
            } catch (const std::exception& error) {
                sides[i].error  = error.what();
                sides[i].failed = true;
            }
        };
        std::thread other(wait, 1);
        wait(0);
        other.join();
    }
    runtime::testing::set_nonfinite_fault(0);

    int failures = check(armed, "one request was paused, and restored after the other completed");
    if (failures != 0) { return failures; }
    const std::size_t victim = sides[0].failed ? 0 : 1;
    const Side &lost = sides[victim], &kept = sides[1 - victim];
    failures += check(lost.failed && kept.completed && lost.error.find("non-finite") != std::string::npos,
                      "the restored request fails with non-finite logits" + (lost.error.empty() ? std::string() : " (" + lost.error + ")"));
    const Run retry = generate(engine, lost.prompt, 16, true);
    failures += check(retry.reused == 0, "its prompt resumes from nothing (reused " + std::to_string(retry.reused) + ")");
    failures += check(retry.tokens == lost.cold, "the retry equals the cache-off run");
    const Run again = generate(engine, kept.prompt, 16, true);
    failures += check(again.tokens == kept.cold, "the other request's prompt equals its cache-off run (reused " + std::to_string(again.reused) + ")");
    return failures;
}

} // namespace infernix::test::conformance
