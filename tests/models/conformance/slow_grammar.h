#pragma once

// A request alone in the Engine whose grammar takes long to compile (constrained-decoding §3.2), on the default route: its prompt runs
// beside the compile but for the unit that ends it, so a compile shorter than the prompt costs nothing (until 2026-12-26 a prompt of up
// to 65,536 tokens waited for the compile before its first unit), and so it does beside a lane that writes. The Engine's thread is free meanwhile: a request that arrives is
// answered, and a cancel takes effect. The reply is the one the request gets with its grammar compiled. With offloaded experts a long
// prompt is one walk of the layers (Qwen3.8-Flash-Next), inside which no other prompt runs: there the request that arrives is answered
// after the walk.

#include "models/conformance/family_record.h"
#include "models/conformance/reply.h"
#include "models/qwen4/resident_experts.h"
#include "text/grammar.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <string>
#include <thread>
#include <utility>

namespace infernix::test::conformance {

inline int slow_grammar(const FamilyRecord& family, const char* artifact) {
    using Clock      = std::chrono::steady_clock;
    const auto since = [](Clock::time_point at) { return std::chrono::duration<double>(Clock::now() - at).count(); };
    constexpr int kCompileMs = 8000;

    EngineOptions options = default_options(family, artifact);
    options.max_context   = 16384;
    options.kv_capacity   = KvCapacityPolicy::explicit_capacity(2 * options.max_context);
    options.prefill_chunk = 1024;
    const bool walks      = !family.absent_offloaded.empty() && !resident_experts(options);
    Engine engine         = start_engine(std::move(options));
    const Tokens asked    = prompt(engine, 10000, 9000);
    const auto digits     = [&](const std::string& name, bool slow) {
        RequestOptions request = greedy(24, false);
        request.stop.include_model_defaults = true; // a grammar needs them
        request.constraint     = OutputConstraint::json_schema(R"({"type":"object","properties":{")" + name + R"(":{"type":"integer"}},"required":[")" +
                                                               name + R"("],"additionalProperties":false})");
        if (slow) { testing::delay_next_grammar_compile(kCompileMs); }
        return engine.submit(engine.prepare_tokens(asked), request);
    };
    const auto units = [&] { return engine.runtime_stats().host_work.prefill_units; };

    const std::uint64_t before = units();
    const auto started         = Clock::now();
    GenerationHandle held      = digits("gauges", true);
    // Until no unit has run for a second, or the compile is about to end.
    std::uint64_t ran = 0;
    double last       = 0.0;
    while (since(started) < kCompileMs / 1000.0 - 1.5 && (ran == 0 || since(started) - last < 1.0)) {
        if (const std::uint64_t now = units() - before; now != ran) { ran = now, last = since(started); }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    const std::string at = std::to_string(last) + " s";

    const auto asks              = Clock::now();
    const GenerationResult other = engine.generate(engine.prepare_tokens(prompt(engine, 40, 9500)), greedy(4, false));
    const double waited          = since(asks);
    const bool beside            = since(started) < kCompileMs / 1000.0;
    // Beside that request the prompt may have gone on, in units narrower than those it runs alone (Qwen3.8-27B's idle-wide-prefill), so the units before
    // its last are counted now, with the compile still under way.
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    const bool compiling         = since(started) < kCompileMs / 1000.0;
    const std::uint64_t ahead    = units() - before - other.engine_timing.prefill_units;
    const GenerationResult reply = held.wait();
    const std::uint64_t all      = reply.engine_timing.prefill_units;
    int failures = check(ran >= 2 && (compiling ? ahead : ran) + 1 == all, "the prompt ran beside the compile but for its last unit (" + std::to_string(ran) + " of " + std::to_string(all) +
                                                                               " units, the last of them " + at + " in; " + std::to_string(ahead) + " with those beside the other request)");
    failures += check(other.generated_token_ids.size() == 4 && (beside || walks),
                      std::string("a request that arrived was answered ") + (beside ? "meanwhile (" : "after it (") + std::to_string(waited) + " s)");
    failures += check(since(started) >= kCompileMs / 1000.0 && !reply.generated_token_ids.empty(), "the request is answered once its grammar is there");
    failures += check(digits("gauges", false).wait().generated_token_ids == reply.generated_token_ids, "its reply is the one it gets with the grammar compiled");

    const auto cut               = Clock::now();
    const GenerationResult ended = digits("valves", true).wait(nullptr, CancellationView([&] { return since(cut) > 4.0; }));
    failures += check(ended.finish_reason == FinishReason::Cancelled && since(cut) < 5.0, "a cancel ends one that waits (" + std::to_string(since(cut)) + " s)");
    failures += check(digits("gauges", false).wait().generated_token_ids == reply.generated_token_ids, "the lane serves on");

    // Beside a lane that writes all the while: the prompt runs up to its last unit as well (until 2026-12-27 it began when the
    // compile had ended), the writer goes on, and the reply is the same one.
    GenerationHandle writer = engine.submit(engine.prepare_tokens(prompt(engine, 40, 9700)), greedy(5000, false));
    const auto written      = [&] { return engine.runtime_stats().decode_rounds; };
    for (const std::uint64_t before_it = written(); written() == before_it;) { std::this_thread::sleep_for(std::chrono::milliseconds(5)); }
    std::this_thread::sleep_for(std::chrono::milliseconds(200)); // its prompt has run
    const std::uint64_t idle  = units();
    const auto submitted      = Clock::now();
    GenerationHandle neighbor = digits("levels", true);
    std::uint64_t beside_it   = 0;
    double late               = 0.0;
    while (since(submitted) < kCompileMs / 1000.0 - 1.5 && (beside_it == 0 || since(submitted) - late < 1.0)) {
        if (const std::uint64_t now = units() - idle; now != beside_it) { beside_it = now, late = since(submitted); }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    const std::uint64_t rounds = written();
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    const bool writes               = written() > rounds;
    const GenerationResult second   = neighbor.wait();
    const std::uint64_t whole       = second.engine_timing.prefill_units;
    failures += check(beside_it >= 2 && beside_it + 1 == whole, "beside a lane that writes too (" + std::to_string(beside_it) + " of " + std::to_string(whole) + " units, the last of them " +
                                                                    std::to_string(late) + " s in)");
    failures += check(writes, "the lane that writes went on");
    failures += check(digits("levels", false).wait().generated_token_ids == second.generated_token_ids, "and the reply is the one it gets alone");
    (void)writer.wait(nullptr, CancellationView([] { return true; }));
    return failures;
}

} // namespace infernix::test::conformance
