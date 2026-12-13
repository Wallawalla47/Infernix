// Engine-level VRAM pressure on the real artifact (memory track RT13, design §19.3.7). A fake VRAM
// source reports the real card less a "taken" amount, which the test raises by 2 GiB (another
// program) and lowers again:
//   1. during a greedy generation: the expert cache shrinks at the next round boundary and grows
//      back after the (shortened) grow delay before the generation ends, and the token ids equal an
//      undisturbed run;
//   2. while the engine is idle: the monitor wakes the engine, which shrinks and grows the cache
//      outside any round (maintain()).
// Skips (77) unless INFERNIX_QWEN4_ARTIFACT names a Qwen4 artifact, and on a start that keeps the routed experts
// resident (no expert cache).
//
//   INFERNIX_QWEN4_ARTIFACT=out.ninfer [INFERNIX_QWEN4_NGRAM=out.ninfer.ngram] infernix_qwen4_vram_pressure_real_test

#include "real_test_env.h"
#include "real_family.h"
#include "core/vram_budget.h"
#include "runtime/expert_offload/vram_monitor.h"
#include "models/engine_host.h"
#include "infernix/engine.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <regex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr std::uint64_t kGiB = 1ULL << 30;

struct Diagnostics {
    std::mutex mutex;
    std::vector<std::string> lines;

    void add(const std::string& text) {
        const std::lock_guard<std::mutex> lock(mutex);
        lines.push_back(text);
        std::printf("  [engine] %s\n", text.c_str());
    }
    // (from, to) frame counts of every resize line since `first`.
    std::vector<std::pair<int, int>> resizes(std::size_t first) {
        const std::lock_guard<std::mutex> lock(mutex);
        static const std::regex pattern(R"(expert cache (\d+) -> (\d+) frames)");
        std::vector<std::pair<int, int>> out;
        for (std::size_t i = first; i < lines.size(); ++i) {
            std::smatch m;
            if (std::regex_search(lines[i], m, pattern)) { out.emplace_back(std::stoi(m[1]), std::stoi(m[2])); }
        }
        return out;
    }
    std::size_t size() {
        const std::lock_guard<std::mutex> lock(mutex);
        return lines.size();
    }
};

infernix::PromptInput story() {
    infernix::PromptInput input;
    infernix::ChatMessage message;
    message.role = infernix::ChatRole::User;
    message.parts.push_back({.kind = infernix::MessagePartKind::Text,
                             .text = "Write a long story about a lighthouse keeper who befriends a seagull."});
    input.messages.push_back(std::move(message));
    input.options.enable_thinking = false;
    return input;
}

// Greedy, and past the model's end-of-turn tokens: every run generates exactly `tokens`, wherever the story ends.
infernix::RequestOptions greedy(std::uint32_t tokens) {
    infernix::RequestOptions request;
    request.execution.requested_output_tokens = tokens;
    request.execution.sampling.temperature    = 0.0F;
    request.execution.allow_prefix_reuse      = false;
    request.stop.include_model_defaults       = false;
    return request;
}

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("%s: %s\n", ok ? "ok" : "FAIL", what.c_str());
    if (!ok) { ++failures; }
}

} // namespace

INFERNIX_REAL_TEST(vram_pressure) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const char* artifact = ::infernix::test::test_env("INFERNIX_QWEN4_ARTIFACT");
    if (artifact == nullptr) {
        std::printf("SKIP: set INFERNIX_QWEN4_ARTIFACT\n");
        return 77;
    }
    const char* ngram = ::infernix::test::test_env("INFERNIX_QWEN4_NGRAM");
    try {
        // The real source first, then the fake that every engine source becomes.
        auto real = infernix::open_vram_budget_source(0);
        std::atomic<std::uint64_t> taken{0};
        // The fake source (it reads `real` and `taken`) and the short grow delay last until the Engine below has
        // ended, on every path: the guard is declared after what the source reads and before the Engine.
        struct Hooks {
            double grow_delay = infernix::runtime::expert_offload::testing::vram_grow_delay();
            ~Hooks() {
                infernix::testing::set_vram_budget_source({});
                infernix::runtime::expert_offload::testing::set_vram_grow_delay(grow_delay);
            }
        } hooks;
        infernix::testing::set_vram_budget_source([&] {
            infernix::VramSnapshot s = real->query();
            const std::uint64_t t  = taken.load();
            s.device_free          = s.device_free > t ? s.device_free - t : 0;
            if (s.has_budget) { s.local_budget = s.local_budget > t ? s.local_budget - t : 0; }
            return s;
        });
        infernix::runtime::expert_offload::testing::set_vram_grow_delay(0.5);

        Diagnostics diagnostics;
        infernix::EngineOptions options;
        options.artifact_path = artifact;
        options.context_cache.enabled = false;
        if (ngram != nullptr) { options.ngram_volume_path = ngram; }
        options.max_context = 4096;
        options.kv_capacity = infernix::KvCapacityPolicy::explicit_capacity(4096);
        options.kv_cache    = infernix::KvCacheStorage::Int8Group64;
        options.diagnostic_observer.callback = [&](const infernix::Diagnostic& d) { diagnostics.add(d.message); };
        infernix::Engine engine(options, infernix::test::engine_host());
        if (const auto cache = engine.memory_summary().expert_cache; !cache || cache->frames == 0) {
            std::printf("skip: this start keeps the routed experts resident (no expert cache to shrink)\n");
            return 77;
        }

        // Long enough to outlast the regrowth below (~4 s) on the fastest Qwen4 artifact: Qwen4-35B-A3B FP8 decodes
        // 700 tokens in about 3.9 s.
        constexpr std::uint32_t kTokens = 1500;
        const auto baseline = engine.generate(engine.prepare(story()), greedy(kTokens)).generated_token_ids;
        check(baseline.size() == kTokens, "baseline generated " + std::to_string(baseline.size()) + " tokens");

        // 1. Pressure during a generation: another program takes 2 GiB at 1 s and frees it at 2.5 s.
        // The monitor samples once a second, so the cache grows back by about 4 s (sample, grow delay,
        // round boundary); the generation must still be running then, and is checked to be.
        const std::size_t mark = diagnostics.size();
        // A jthread joins itself if generate() throws (a joinable std::thread would terminate the process).
        std::jthread squeeze([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(1000));
            taken = 2 * kGiB;
            std::this_thread::sleep_for(std::chrono::milliseconds(1500));
            taken = 0;
        });
        const auto started   = std::chrono::steady_clock::now();
        const auto pressured = engine.generate(engine.prepare(story()), greedy(kTokens)).generated_token_ids;
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        squeeze.join();
        check(pressured == baseline, "ids under pressure equal the undisturbed run");
        const auto during = diagnostics.resizes(mark);
        bool shrank = false, regrew = false;
        for (const auto& [from, to] : during) {
            shrank |= to < from;
            regrew |= shrank && to > from;
        }
        char took[64];
        std::snprintf(took, sizeof(took), "generation took %.1f s", seconds);
        check(seconds >= 4.5, std::string(took) + ", long enough to observe the regrowth");
        check(shrank, "the cache shrank during the generation (" + std::to_string(during.size()) + " resizes)");
        check(regrew, "the cache grew back after the memory was freed");

        // 2. Pressure while idle: the monitor wakes the engine, which resizes outside any round. Each
        // wait polls for the resize it expects (the monitor samples once a second) with a generous
        // bound, so a loaded machine only delays it.
        const auto wait_until = [&](auto&& done) {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
            while (!done() && std::chrono::steady_clock::now() < deadline) {
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
        };
        // Finish any regrowth: no resize for two monitor samples.
        {
            std::size_t seen  = diagnostics.resizes(0).size();
            auto quiet_since  = std::chrono::steady_clock::now();
            wait_until([&] {
                const std::size_t now = diagnostics.resizes(0).size();
                if (now != seen) {
                    seen        = now;
                    quiet_since = std::chrono::steady_clock::now();
                }
                return std::chrono::steady_clock::now() - quiet_since > std::chrono::milliseconds(2200);
            });
        }
        const std::size_t idle_mark = diagnostics.size();
        taken = 2 * kGiB;
        wait_until([&] { return !diagnostics.resizes(idle_mark).empty(); });
        const auto idle_shrink = diagnostics.resizes(idle_mark);
        check(!idle_shrink.empty() && idle_shrink.front().second < idle_shrink.front().first,
              "an idle engine shrinks the cache");
        const std::size_t grow_mark = diagnostics.size();
        taken = 0;
        wait_until([&] {
            const auto resizes = diagnostics.resizes(grow_mark);
            return !resizes.empty() && resizes.back().second > resizes.back().first;
        });
        const auto idle_grow = diagnostics.resizes(grow_mark);
        check(!idle_grow.empty() && idle_grow.back().second > idle_grow.back().first,
              "an idle engine grows the cache back");
        const auto after = engine.generate(engine.prepare(story()), greedy(kTokens)).generated_token_ids;
        check(after == baseline, "ids after the idle resizes equal the undisturbed run");
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
    std::printf(failures == 0 ? "qwen4 VRAM pressure checks passed\n" : "FAIL: %d checks failed\n", failures);
    return failures == 0 ? 0 : 1;
}
