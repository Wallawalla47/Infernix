// Engine-level recovery from a failed expert read on the real artifact (RecoverableExecutionError):
// a fault injected into the expert error word fails the requests running in that round, the Engine
// keeps serving, and a later request gives the same greedy ids as before the fault (the prefix cache
// the failed round may have published into is emptied). The default route's ids depend on how much of the prompt
// came from the prefix cache (Qwen4-35B-A3B's prefill kernels round a cached prefix's continuation differently from
// a cold prompt; only --reproducible promises the same ids), so each request is held to the reference that reused
// what it reused: the cold baseline, or the warm one (the same prompt again on the baseline's published prefix), both
// before any fault. Three requests run against two lanes, so
// one may wait in the queue across the recovery.
//
// On Windows also hold back a plain decode's n-gram rows past the GPU's wait limit. This exercises
// the real graph and error word without stalling the drive or exceeding the default Windows timeout.
// The same for a gated prompt call, and then as on a drive too slow for that wait: the prompt call reads its rows
// before the launch, completes, and gives the gated call's ids.
//
// The fault is armed for the fourth check (one per prefill call or decode round, process-wide), so which round it
// fails depends on how the three requests interleave.
//
// With INFERNIX_QWEN4_DFLASH2 naming the DFlash2 companion the same recovery runs again under the drafter (7 drafts),
// and then a fault aimed at a verification round: one request alone, the fault armed once its first token is
// committed, so the next check is one of its verification rounds (the concurrent pass's fourth check was the second
// request's prefill call). That round fails with its gated commit pending, and the request after the recovery must
// give the baseline's ids (candidates WF-03; ninferpro f94d72ad6e). The check fails the round before it records its
// width, so this does not reach QA-16 (b)'s round-width resets: with them removed it passes too (2026-11-05); every
// abandonment that could leave a width behind ends the Engine.
// Skips (77) unless INFERNIX_QWEN4_ARTIFACT names a Qwen4 artifact.
//
//   INFERNIX_QWEN4_ARTIFACT=out.ninfer [INFERNIX_QWEN4_NGRAM=out.ninfer.ngram]
//   [INFERNIX_QWEN4_DFLASH2=out.dflash2.ninfer] infernix_qwen4_expert_fault_real_test

#include "real_test_env.h"
#include "real_family.h"
#include "scope_exit.h"
#include "runtime/expert_offload/expert_offload.h"
#include "core/host_memory.h"
#include "models/qwen4/program/ngram_gate_testing.h"
#include "dflash2_drafter.h"
#include "resident_experts.h"
#include "models/engine_host.h"
#include "infernix/engine.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

infernix::PromptInput story() {
    infernix::PromptInput input;
    infernix::ChatMessage message;
    message.role = infernix::ChatRole::User;
    message.parts.push_back({.kind = infernix::MessagePartKind::Text,
                             .text = "Write a story about a lighthouse keeper who befriends a seagull."});
    input.messages.push_back(std::move(message));
    input.options.enable_thinking = false;
    return input;
}

infernix::RequestOptions greedy(std::uint32_t tokens) {
    infernix::RequestOptions request;
    request.execution.requested_output_tokens = tokens;
    request.execution.sampling.temperature    = 0.0F;
    return request;
}

// Arms the fault once the request's first token is committed: its prefill is over, so the next check is one of its
// decode rounds (a verification round under the drafter). Called on the waiting thread only.
class ArmAfterFirstToken final : public infernix::OutputSink {
public:
    void start(infernix::GenerationStart) override {}
    void progress(infernix::PromptProgress) override {}
    void timing(infernix::GenerationTimingObservation timing) override {
        if (!armed_ && timing.generated_tokens >= 1) {
            armed_ = true;
            infernix::runtime::expert_offload::testing::set_expert_fault(1);
        }
    }
    void publish(infernix::OutputDelta) override {}
    void tool_call(infernix::ToolCallDelta) override {}

private:
    bool armed_ = false;
};

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("%s: %s\n", ok ? "ok" : "FAIL", what.c_str());
    if (!ok) { ++failures; }
}

// One recovery pass: `drafter` names the DFlash2 companion (plain decoding when null).
int run(const char* artifact, const char* ngram, const char* drafter) {
    failures = 0;
    try {
        std::mutex diagnostics_mutex;
        std::vector<std::string> diagnostics;
        infernix::EngineOptions options;
        options.artifact_path = artifact;
        if (ngram != nullptr) { options.ngram_volume_path = ngram; }
#ifdef _WIN32
        if (drafter == nullptr) { options.ngram_residency = infernix::NgramResidency::Volume; }
#endif
        if (drafter != nullptr) {
            options.speculative.backend      = infernix::SpeculativeBackend::DFlash2;
            options.speculative.draft_tokens = 7;
            options.speculative.draft_model  = infernix::test::dflash2_draft_model(drafter);
        }
        options.max_context     = 4096;
        options.max_concurrency = 2;
        options.kv_cache        = infernix::KvCacheStorage::Int8Group64;
        options.kv_capacity     = infernix::KvCapacityPolicy::explicit_capacity(8192);
        options.context_cache.host_capacity_bytes = 2ULL << 30;
        options.diagnostic_observer.callback = [&](const infernix::Diagnostic& d) {
            const std::lock_guard<std::mutex> lock(diagnostics_mutex);
            diagnostics.push_back(d.message);
            std::printf("  [engine] %s\n", d.message.c_str());
        };
        infernix::Engine engine(options, infernix::test::engine_host());

#ifdef _WIN32
        using infernix::models::qwen4::testing::delay_next_ngram_publication;
        const infernix::test::ScopeExit disarm([] { delay_next_ngram_publication(std::chrono::milliseconds(0)); });
        // The GPU waits for half of what Windows allows a kernel. A host that a busy PC keeps waiting for less than that should
        // warn and still complete (500 ms were the limit until 28 December 2026).
        const auto limit = std::chrono::milliseconds(infernix::wddm_reset_ns() / 2 / 1000000);
        const auto late  = limit + std::chrono::milliseconds(400);
        const std::string timed_out = "GPU timed out waiting for n-gram rows after " + std::to_string(limit.count()) + " ms";
        if (drafter == nullptr) { delay_next_ngram_publication(limit * 7 / 10); }
#endif
        constexpr std::uint32_t kTokens = 48;
        const infernix::GenerationResult base = engine.generate(engine.prepare(story()), greedy(kTokens));
        const auto& baseline                  = base.generated_token_ids;
        const infernix::GenerationResult warm = engine.generate(engine.prepare(story()), greedy(kTokens));
        // The ids a request's reuse makes it owe: the cold baseline's or the warm one's (an unknown reuse owes both).
        const auto matches = [&](const infernix::GenerationResult& r) {
            if (r.reused_prompt_tokens == 0) { return r.generated_token_ids == baseline; }
            if (r.reused_prompt_tokens == warm.reused_prompt_tokens) { return r.generated_token_ids == warm.generated_token_ids; }
            return r.generated_token_ids == baseline && r.generated_token_ids == warm.generated_token_ids;
        };
        std::printf("  references: cold baseline, warm (%u prompt tokens reused)%s\n", warm.reused_prompt_tokens,
                    warm.generated_token_ids == baseline ? ", the same ids" : ", other ids");
        check(baseline.size() == kTokens, "the baseline generates its tokens");

#ifdef _WIN32
        if (drafter == nullptr) {
            {
                const std::lock_guard<std::mutex> lock(diagnostics_mutex);
                check(std::any_of(diagnostics.begin(), diagnostics.end(), [](const std::string& line) {
                          return line.find("ms to publish") != std::string::npos &&
                                 line.find("volume reads") != std::string::npos;
                      }), "slow publication within the bound completed and reported volume time separately");
            }
            // The baseline's rows are cached. A different prompt and continuation make a cold round.
            auto cold = story();
            cold.messages.front().parts.front().text = "List the first twenty prime numbers in descending order.";
            std::string error;
            delay_next_ngram_publication(late);
            try {
                (void)engine.generate(engine.prepare(cold), greedy(kTokens));
            } catch (const std::exception& e) { error = e.what(); }
            delay_next_ngram_publication(std::chrono::milliseconds(0));
            check(error.find(timed_out) != std::string::npos,
                  "late n-gram publication failed plain decode with the GPU timeout: " + error);
            const auto recovered = engine.generate(engine.prepare(story()), greedy(kTokens));
            check(recovered.reused_prompt_tokens == 0 && recovered.generated_token_ids == baseline,
                  "after the gate timeout the Engine discarded the prefix and reproduced the cold baseline");

            // A long prompt call reads about ten blocks a token, on a slow drive for longer than the GPU waits: it
            // reads them before the launch there, not behind the gate.
            using namespace infernix::models::qwen4::testing;
            const infernix::test::ScopeExit reset([] {
                delay_next_gated_prompt_rows(std::chrono::milliseconds(0));
                assume_ngram_read_rate(0.0);
            });
            const auto notes = [](const std::string& topic) {
                auto input       = story();
                std::string text = "Summarise these notes about " + topic + ".\n";
                for (int i = 1; i <= 100; ++i) {
                    text += "Note " + std::to_string(i) + ": " + topic + " entry " + std::to_string(i * 7919 % 1000) +
                            " was checked twice.\n";
                }
                input.messages.front().parts.front().text = std::move(text);
                return input;
            };
            const auto reference = engine.generate(engine.prepare(notes("harbour tides")), greedy(kTokens));
            // The hook reaches a gated prompt call: on this drive the call is gated, and a late read fails it.
            error.clear();
            delay_next_gated_prompt_rows(late);
            try {
                (void)engine.generate(engine.prepare(notes("mountain huts")), greedy(kTokens));
            } catch (const std::exception& e) { error = e.what(); }
            check(!gated_prompt_rows_delay_armed() &&
                      error.find(timed_out) != std::string::npos,
                  "late rows failed a gated prompt call with the GPU timeout: " + error);
            // The same delay on a drive of 20,000 reads a second: no gated call takes it, and the ids are the same.
            assume_ngram_read_rate(20000.0);
            delay_next_gated_prompt_rows(late);
            const auto slow = engine.generate(engine.prepare(notes("harbour tides")), greedy(kTokens));
            check(gated_prompt_rows_delay_armed(), "on a slow drive the prompt call read its rows before the launch");
            check(slow.reused_prompt_tokens == 0 && slow.generated_token_ids == reference.generated_token_ids,
                  "and gave the gated call's ids");
            const std::lock_guard<std::mutex> lock(diagnostics_mutex);
            diagnostics.clear(); // the expert fault below must report its own recovery
        }
#endif

        // The fault lands in the first rounds the three requests run (a verification round under the drafter).
        infernix::runtime::expert_offload::testing::set_expert_fault(4);
        std::vector<std::optional<infernix::GenerationResult>> ids(3);
        std::vector<std::string> errors(3);
        std::vector<std::thread> threads;
        for (std::size_t r = 0; r < 3; ++r) {
            threads.emplace_back([&, r] {
                try {
                    ids[r] = engine.generate(engine.prepare(story()), greedy(kTokens));
                } catch (const std::exception& error) { errors[r] = error.what(); }
            });
        }
        for (std::thread& thread : threads) { thread.join(); }
        infernix::runtime::expert_offload::testing::set_expert_fault(0);
        std::size_t failed = 0;
        for (std::size_t r = 0; r < 3; ++r) {
            if (ids[r]) {
                check(matches(*ids[r]), "request " + std::to_string(r) + " completed with its reference's ids (" +
                                            std::to_string(ids[r]->reused_prompt_tokens) + " prompt tokens reused)");
            } else {
                ++failed;
                check(errors[r].find("could not be read") != std::string::npos,
                      "request " + std::to_string(r) + " failed with the expert read error: " + errors[r]);
            }
        }
        check(failed >= 1, "the injected fault failed the request(s) running in its round");
        bool reported = false;
        {
            const std::lock_guard<std::mutex> lock(diagnostics_mutex);
            for (const std::string& line : diagnostics) {
                reported = reported || line.find("the Engine keeps serving") != std::string::npos;
            }
        }
        check(reported, "the Engine reported the recovery");

        const infernix::GenerationResult again = engine.generate(engine.prepare(story()), greedy(kTokens));
        const auto& after                      = again.generated_token_ids;
        if (!matches(again)) {
            std::size_t first = 0;
            while (first < after.size() && first < baseline.size() && after[first] == baseline[first]) { ++first; }
            std::printf("  first difference from the baseline at output token %zu of %zu; prompt tokens reused: %u\n",
                        first, baseline.size(), again.reused_prompt_tokens);
        }
        check(matches(again), "after the recovery a request gives its reference's ids (" +
                                  std::to_string(again.reused_prompt_tokens) + " prompt tokens reused)");

        if (drafter != nullptr) {
            ArmAfterFirstToken sink;
            std::string error;
            try {
                infernix::GenerationObservationOptions observation;
                observation.live_timings = true; // a timing per commit, not only the final one
                (void)engine
                    .submit(engine.prepare(story()), greedy(kTokens), infernix::OutputConsumerMode::Streaming,
                            observation)
                    .wait(&sink);
            } catch (const std::exception& e) { error = e.what(); }
            infernix::runtime::expert_offload::testing::set_expert_fault(0);
            check(error.find("could not be read") != std::string::npos,
                  "a fault in a verification round failed its request: " + error);
            const infernix::GenerationResult after_verification =
                engine.generate(engine.prepare(story()), greedy(kTokens));
            check(matches(after_verification), "after a verification round's recovery a request gives its reference's ids (" +
                                                   std::to_string(after_verification.reused_prompt_tokens) +
                                                   " prompt tokens reused)");
        }
    } catch (const std::exception& error) {
        std::printf("FAIL: %s\n", error.what());
        return 1;
    }
    if (failures != 0) {
        std::printf("%d checks failed\n", failures);
        return 1;
    }
    return 0;
}

// With resident experts a prompt call that is not the last returns while the device still has it before it, and the next round
// is another request's. Here the device reaches the prompt call late: its gate must still find the word it waits for, not the
// round's (they shared one word until 2026-12-25: every running request failed on the GPU's wait).
int late_prompt_call(const char* artifact, const char* ngram) {
    using namespace infernix::models::qwen4::testing;
    failures = 0;
    infernix::EngineOptions options;
    options.artifact_path = artifact;
    if (ngram != nullptr) { options.ngram_volume_path = ngram; }
    options.ngram_residency = infernix::NgramResidency::Volume;
    options.max_context     = 4096;
    options.max_concurrency = 2;
    options.prefill_chunk   = 512;
    options.kv_cache        = infernix::KvCacheStorage::Int8Group64;
    options.kv_capacity     = infernix::KvCapacityPolicy::explicit_capacity(8192);
    options.context_cache.host_capacity_bytes = 1ULL << 30;
    if (!infernix::test::resident_experts(options)) {
        std::printf("  SKIP: a prompt call of offloaded experts ends before the next round begins\n");
        return 0;
    }
    const infernix::test::ScopeExit disarm([] { hold_next_gated_prompt_call(std::chrono::milliseconds(0)); });
    try {
        infernix::Engine engine(options, infernix::test::engine_host());
        struct Began final : infernix::OutputSink {
            std::atomic<bool> decoding{false};
            void start(infernix::GenerationStart) override {}
            void progress(infernix::PromptProgress) override {}
            void timing(infernix::GenerationTimingObservation at) override {
                if (at.generated_tokens >= 1) { decoding = true; }
            }
            void publish(infernix::OutputDelta) override {}
            void tool_call(infernix::ToolCallDelta) override {}
        } sink;
        std::string writer_error, prompt_error;
        std::uint32_t written = 0;
        infernix::GenerationObservationOptions observation;
        observation.live_timings = true;
        std::thread writer([&] {
            try {
                written = static_cast<std::uint32_t>(
                    engine.submit(engine.prepare(story()), greedy(1500), infernix::OutputConsumerMode::Streaming, observation)
                        .wait(&sink)
                        .generated_token_ids.size());
            } catch (const std::exception& e) { writer_error = e.what(); }
            sink.decoding = true;
        });
        while (!sink.decoding) { std::this_thread::sleep_for(std::chrono::milliseconds(1)); }
        hold_next_gated_prompt_call(std::chrono::milliseconds(60));
        try {
            auto input       = story();
            std::string text = "Summarise these notes.\n";
            for (int i = 1; i <= 100; ++i) { text += "Note " + std::to_string(i) + ": shelf " + std::to_string(i * 7919 % 1000) + " was counted twice.\n"; }
            input.messages.front().parts.front().text = std::move(text);
            (void)engine.generate(engine.prepare(input), greedy(8));
        } catch (const std::exception& e) { prompt_error = e.what(); }
        writer.join();
        check(!gated_prompt_hold_armed(), "the device was held before a gated prompt call beside a decoding request");
        check(prompt_error.empty(), "the prompt whose call the device reached late completed" + (prompt_error.empty() ? "" : ": " + prompt_error));
        check(writer_error.empty() && written != 0, "the request that decoded beside it completed" + (writer_error.empty() ? "" : ": " + writer_error));
    } catch (const std::exception& error) {
        std::printf("FAIL: %s\n", error.what());
        return 1;
    }
    return failures == 0 ? 0 : 1;
}

} // namespace

INFERNIX_REAL_TEST(expert_fault) {
    // The next case of the family runs in this process: no switch of this test outlives it.
    const infernix::test::ScopeExit clear_switches([] {
        infernix::runtime::expert_offload::testing::set_expert_fault(0);
    });
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const char* artifact = ::infernix::test::test_env("INFERNIX_QWEN4_ARTIFACT");
    if (artifact == nullptr) {
        std::printf("SKIP: set INFERNIX_QWEN4_ARTIFACT\n");
        return 77;
    }
    const char* ngram   = ::infernix::test::test_env("INFERNIX_QWEN4_NGRAM");
    const char* drafter = ::infernix::test::test_env("INFERNIX_QWEN4_DFLASH2");
    std::printf("plain decoding:\n");
    int status = run(artifact, ngram, nullptr);
    std::printf("a prompt call the device reaches late:\n");
    status += late_prompt_call(artifact, ngram);
    if (drafter != nullptr) {
        std::printf("DFlash2 drafting:\n");
        status += run(artifact, ngram, drafter);
    } else {
        std::printf("SKIP: DFlash2 recovery needs INFERNIX_QWEN4_DFLASH2\n");
    }
    if (status != 0) { return 1; }
    std::printf("expert fault recovery checks passed\n");
    return 0;
}
