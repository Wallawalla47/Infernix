#pragma once

// Withdrawal of what a failed request published (hybrid-prefix-cache-spec §7.8). runtime::testing::set_nonfinite_fault
// reports a row's logits as non-finite, as a NaN reaching the sampler would, after the request published entries:
//
//   prefill  a prompt's first token fails: it had published blocks, the cache holds what it held before, the same prompt
//            again resumes from nothing and equals a cache-off run, and its repeat resumes from that run's entries. Each
//            reports the prompt tokens it made reusable (Anthropic's cache_creation_input_tokens).
//   decode   a later token fails: the same, with a block of its output where the family publishes those.
//   shared   request A fails while B, which has A's prompt and a long tail, is still prefilling: B equals its cache-off
//            run, and its prompt is served by the cache again (from B's own entries at once where they do not hang below
//            A's, FamilyRecord::neighbour_kept). A's prompt then finds no more than what a pair without a failure shows
//            B's entries to serve of it.
//   file     a clean prompt was saved to the cache file before the failures: a second Engine restores it and resumes the
//            prompt, and the prompt that failed last resumes from nothing.
//
// Two Engine starts.

#include "models/conformance/family_record.h"
#include "runtime/contract/execution.h"
#include "runtime/prefix_cache/block_hash.h"
#include "test_temp_path.h"

#include <algorithm>
#include <chrono>
#include <exception>
#include <filesystem>
#include <string>
#include <system_error>
#include <thread>

namespace infernix::test::conformance {

inline bool failed_nonfinite(const std::exception& error) {
    const bool nonfinite = std::string(error.what()).find("non-finite") != std::string::npos;
    if (!nonfinite) { std::printf("        unexpected error: %s\n", error.what()); }
    return nonfinite;
}

// Runs `ids` with the `row`-th row check from now reporting non-finite logits; whether the request failed with them.
inline bool fails_nonfinite(Engine& engine, const Tokens& ids, std::uint32_t outputs, std::uint32_t row) {
    runtime::testing::set_nonfinite_fault(row);
    bool failed = false;
    try {
        (void)generate(engine, ids, outputs, true);
    } catch (const std::exception& error) { failed = failed_nonfinite(error); }
    runtime::testing::set_nonfinite_fault(0);
    return failed;
}

struct Held {
    std::uint64_t snapshots = 0, blocks = 0;
    friend bool operator==(const Held&, const Held&) = default;
};
struct CacheState {
    Held held;
    std::uint64_t inserted = 0, taps = 0; // blocks and snapshots ever published
};
inline CacheState cache_state(const Engine& engine) {
    const RuntimeStats stats = engine.runtime_stats();
    return {{stats.hybrid_snapshots, stats.hybrid_tree_blocks}, stats.hybrid_blocks_inserted, stats.hybrid_taps_created};
}
// The state a failed request leaves. The statistics follow its answer, and host writes still landing publish within
// moments: polled up to 2 s, until its blocks have been counted and the cache holds what it held before.
inline CacheState after_failure(const Engine& engine, const CacheState& before) {
    CacheState now = cache_state(engine);
    for (int i = 0; i < 200 && (now.inserted == before.inserted || now.held != before.held); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        now = cache_state(engine);
    }
    return now;
}

inline int withdrawal(const FamilyRecord& family, const char* artifact) {
    const std::filesystem::path file = unique_temp_path("infernix_conformance_" + std::string(family.name) + ".cache");
    std::error_code ignored;
    std::filesystem::remove(file, ignored);
    const auto options = [&] {
        EngineOptions o                                 = start_options(family, artifact, 2);
        o.context_cache.hybrid.persistent_file          = file;
        o.context_cache.hybrid.persistent_identity      = "conformance";
        o.context_cache.hybrid.persistent_save_interval = std::chrono::seconds(1);
        return o;
    };
    constexpr std::uint32_t kOutputs = 16;
    int failures                     = 0;
    Tokens clean, last, cold_last;
    {
        Engine engine = start_engine(options());
        clean         = prompt(engine, 1500, 400);
        last          = prompt(engine, 1500, 500);
        cold_last     = generate(engine, last, kOutputs, false).tokens;
        (void)generate(engine, clean, kOutputs, true);
        bool saved = false;
        for (int i = 0; i < 300 && !saved; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            saved = std::filesystem::exists(file);
        }
        failures += check(saved, "the periodic save wrote the clean prompt's entries");

        const auto fails_and_leaves_nothing = [&](const char* phase, const Tokens& p, std::uint32_t outputs, std::uint32_t row) {
            std::printf("== %s\n", phase);
            const Tokens cold = generate(engine, p, outputs, false).tokens;
            std::this_thread::sleep_for(std::chrono::milliseconds(300)); // what the request before still publishes
            const CacheState before = cache_state(engine);
            failures += check(before.held.snapshots > 0, "the cache holds the clean prompt's snapshots");
            failures += check(fails_nonfinite(engine, p, outputs, row), "the request fails with non-finite logits");
            const CacheState after        = after_failure(engine, before);
            const std::uint64_t published = after.inserted - before.inserted;
            failures += check(after.held == before.held, "the cache holds what it held before (" + std::to_string(before.held.snapshots) +
                                                             " snapshots, " + std::to_string(before.held.blocks) + " blocks; now " +
                                                             std::to_string(after.held.snapshots) + ", " + std::to_string(after.held.blocks) + ")");
            const Run retry = generate(engine, p, outputs, true);
            failures += check(retry.reused == 0 && retry.blocks == 0, "the same prompt resumes from nothing (reused " + std::to_string(retry.reused) +
                                                                          ", cached blocks " + std::to_string(retry.blocks) + ")");
            failures += check(retry.tokens == cold, "the retry equals the cache-off run");
            const Run again = generate(engine, p, outputs, true);
            failures += check(again.reused > 0 && again.tokens == cold,
                              "its repeat resumes from the retry's entries (reused " + std::to_string(again.reused) + ")");
            // What the failed request had published: the blocks below the repeat's resume point, or up to its last row's where
            // the family publishes a decode's.
            const std::uint64_t due = (family.free_resume && row > 1 ? p.size() + row - 1 : again.reused) / runtime::prefix_cache::kBlockTokens;
            failures += check(published >= std::max<std::uint64_t>(due, 1),
                              "the failed request had published its blocks (" + std::to_string(published) + " of " + std::to_string(due) + ", and " +
                                  std::to_string(after.taps - before.taps) + " snapshots)");
            const auto created = [](const Run& run) { return run.created ? std::to_string(*run.created) : std::string("none"); };
            failures += check(again.created && again.reused + *again.created <= p.size(),
                              "its repeat reports the prompt tokens past its reuse it made reusable (" + created(again) + ")");
            // The conversation's next turn finds what the retry reported, with its reply where the family caches those.
            Tokens turn = p;
            turn.insert(turn.end(), cold.begin(), cold.end());
            turn.insert(turn.end(), p.begin(), p.begin() + 8);
            const std::uint32_t found = generate(engine, turn, kOutputs, true).reused;
            failures += check(retry.created == std::min<std::uint32_t>(found, static_cast<std::uint32_t>(p.size())),
                              "the retry reports the prompt tokens a next turn finds (" + created(retry) + "; it resumes at " + std::to_string(found) + ")");
        };
        fails_and_leaves_nothing("prefill", prompt(engine, 1500, 0), kOutputs, 1);
        fails_and_leaves_nothing("decode", prompt(engine, 1500, 300), 96, 60);

        std::printf("== shared\n");
        const auto with_tail = [&](Tokens ids, int salt) {
            const Tokens tail = prompt(engine, 5000, salt);
            ids.insert(ids.end(), tail.begin(), tail.end());
            return ids;
        };
        const Tokens a = prompt(engine, 1500, 100);
        const Tokens b = with_tail(a, 200);
        const Tokens cold_a = generate(engine, a, kOutputs, false).tokens;
        const Tokens cold_b = generate(engine, b, 4, false).tokens;
        // A samples long before B, whose prompt is four times longer, so the armed row is A's.
        runtime::testing::set_nonfinite_fault(1);
        GenerationHandle first  = engine.submit(engine.prepare_tokens(a), greedy(kOutputs, true));
        GenerationHandle second = engine.submit(engine.prepare_tokens(b), greedy(4, true));
        bool failed             = false;
        try {
            (void)first.wait();
        } catch (const std::exception& error) { failed = failed_nonfinite(error); }
        runtime::testing::set_nonfinite_fault(0);
        failures += check(failed, "request A fails at its first token");
        failures += check(second.wait().generated_token_ids == cold_b, "request B, beside the failure, equals its cache-off run");
        const Run b_again = generate(engine, b, 4, true);
        failures += check(b_again.tokens == cold_b && (b_again.reused > 0 || !family.neighbour_kept),
                          std::string("B's prompt equals its cache-off run") + (family.neighbour_kept ? " and resumes from B's own entries" : "") +
                              " (reused " + std::to_string(b_again.reused) + ")");
        const Run b_third = generate(engine, b, 4, true);
        failures += check(b_third.tokens == cold_b && b_third.reused > 0, "its repeat resumes (reused " + std::to_string(b_third.reused) + ")");
        const Tokens other = prompt(engine, 1500, 600);
        for (int i = 0; i < 3; ++i) { (void)generate(engine, with_tail(other, 700), 4, true); } // as often as B's prompt ran
        const std::uint32_t served = generate(engine, other, kOutputs, true).reused;
        const Run a_again          = generate(engine, a, kOutputs, true);
        failures += check(a_again.reused <= served, "A's prompt finds nothing of A's (reused " + std::to_string(a_again.reused) +
                                                        "; B's entries alone serve " + std::to_string(served) + ")");
        failures += check(a_again.tokens == cold_a, "A's prompt equals its cache-off run");

        failures += check(fails_nonfinite(engine, last, kOutputs, 1), "the last request fails with non-finite logits");
    } // the stop saves the Host tier
    std::printf("== file\n");
    failures += check(std::filesystem::exists(file), "the stop saved the Host tier");
    {
        Engine engine       = start_engine(options());
        const auto restored = engine.load_summary().prefix_cache;
        failures += check(restored.restored && restored.snapshots > 0,
                          "the second Engine restores the file (" + std::to_string(restored.snapshots) + " snapshots)");
        const Run lost = generate(engine, last, kOutputs, true);
        failures += check(lost.reused == 0 && lost.tokens == cold_last,
                          "the failed prompt resumes from nothing after the restart (reused " + std::to_string(lost.reused) + ")");
        const Run kept = generate(engine, clean, kOutputs, true);
        failures += check(kept.reused > 0, "the clean prompt resumes from the file (reused " + std::to_string(kept.reused) + ")");
    }
    std::filesystem::remove(file, ignored);
    return failures;
}

} // namespace infernix::test::conformance
