#pragma once

// The prefix cache's SSD tier (hybrid-prefix-cache-spec §5.7), on the reproducible route at one lane.
//
//   ssd   a Host tier of little more than one prompt's entries: other prompts push them out to an SSD tier in a temporary
//         directory, and its continuation is read back from there and equals its cache-off run. The same after a restart
//         on the saved prefix cache file, which keeps the SSD tier (§5.5).

#include "models/conformance/family_record.h"
#include "test_temp_path.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <optional>
#include <string>
#include <system_error>
#include <thread>

namespace infernix::test::conformance {

inline int ssd(const FamilyRecord& family, const char* artifact) {
    // Declared before the Engine: it goes after the Engine's stop has saved.
    struct Directory {
        std::filesystem::path path;
        ~Directory() {
            std::error_code ignored;
            std::filesystem::remove_all(path, ignored);
        }
    } directory{unique_temp_path("infernix_conformance_ssd_" + std::string(family.name))};
    std::error_code ignored;
    std::filesystem::remove_all(directory.path, ignored);
    std::filesystem::create_directories(directory.path);

    // Long enough that reading it back costs less than computing it again.
    static constexpr std::size_t kTokens    = 3900;
    static constexpr std::uint32_t kOutputs = 32;
    std::optional<Engine> engine;

    const auto reproducible = [&] {
        EngineOptions o = start_options(family, artifact, 1);
        o.fast_path_candidates.clear(); // Qwen4's FreeCacheResume: resumed rows may differ in rounding
        return o;
    };
    // One prompt's Host bytes (its blocks and snapshots) on a probe Engine, and the continuation's cache-off run.
    engine.emplace(start_engine(reproducible()));
    const Tokens first  = prompt(*engine, kTokens, 80000);
    Tokens continuation = first;
    const Tokens tail   = prompt(*engine, 24, 80500);
    continuation.insert(continuation.end(), tail.begin(), tail.end());
    (void)generate(*engine, first, 2, true);
    std::uint64_t one = 0;
    for (int i = 0, same = 0; i < 300 && same < 20; ++i) { // the writes land after the answer
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        const std::uint64_t now = engine->runtime_stats().hybrid_host_used_bytes;
        same                    = now == one ? same + 1 : 0;
        one                     = now;
    }
    const Run cold = generate(*engine, continuation, kOutputs, false);
    engine.reset();
    int failures = check(one != 0, "a prompt's entries take " + std::to_string(one >> 20U) + " MiB of the Host tier");

    const auto options = [&] {
        EngineOptions o                            = reproducible();
        o.context_cache.host_capacity_bytes        = std::max<std::size_t>(static_cast<std::size_t>(one * 5 / 4), std::size_t{64} << 20U);
        o.context_cache.ssd_capacity_bytes         = std::uint64_t{8} << 30U;
        o.context_cache.ssd_write_bytes_per_hour   = ContextCacheOptions::kSsdWritesUnlimited;
        o.context_cache.ssd_directory              = directory.path;
        o.context_cache.hybrid.persistent_file     = directory.path / "prefix.cache";
        o.context_cache.hybrid.persistent_identity = "conformance-ssd";
        return o;
    };
    int salt          = 81000;
    const auto push_out = [&] {
        for (int i = 0; i < 4; ++i) { (void)generate(*engine, prompt(*engine, kTokens, salt += 100), 2, true); }
    };

    engine.emplace(start_engine(options()));
    (void)generate(*engine, first, 2, true);
    push_out();
    const RuntimeStats before = engine->runtime_stats();
    failures += check(before.hybrid_ssd_only_snapshots != 0 && before.hybrid_ssd_write_bytes != 0,
                      "the Host tier gave up snapshots to the SSD tier (" + std::to_string(before.hybrid_ssd_only_snapshots) + " only there)");

    const Run warm           = generate(*engine, continuation, kOutputs, true);
    const RuntimeStats after = engine->runtime_stats();
    failures += check(after.hybrid_ssd_promotions > before.hybrid_ssd_promotions && warm.reused + 1024 >= first.size(),
                      "the continuation is read back from the SSD tier (reused " + std::to_string(warm.reused) + " of " +
                          std::to_string(first.size()) + ", " + std::to_string(after.hybrid_ssd_promotions - before.hybrid_ssd_promotions) +
                          " promotions)");
    failures += check(warm.tokens == cold.tokens, "it equals its cache-off run");

    // Out again, the continuation's own entries with it; then the stop saves the file.
    push_out();
    failures += check(engine->runtime_stats().hybrid_ssd_failures == 0, "no SSD transfer failed");
    engine.reset();

    std::printf("== restart\n");
    engine.emplace(start_engine(options()));
    const LoadSummary::PrefixCacheRestore restore = engine->load_summary().prefix_cache;
    failures += check(restore.restored && restore.ssd_snapshots != 0 && restore.ssd_message.empty(),
                      "the restart takes back the SSD tier's snapshots (" + std::to_string(restore.ssd_snapshots) + "; " + restore.message +
                          restore.ssd_message + ")");
    const Run again            = generate(*engine, continuation, kOutputs, true);
    const RuntimeStats resumed = engine->runtime_stats();
    failures += check(resumed.hybrid_ssd_promotions != 0 && again.reused + 1024 >= first.size(),
                      "the continuation is read back from the kept SSD tier (reused " + std::to_string(again.reused) + ", " +
                          std::to_string(resumed.hybrid_ssd_promotions) + " promotions)");
    failures += check(again.tokens == cold.tokens, "it equals the cache-off run");
    failures += check(resumed.hybrid_ssd_failures == 0, "no SSD transfer failed after the restart");
    engine.reset();
    return failures;
}

} // namespace infernix::test::conformance
