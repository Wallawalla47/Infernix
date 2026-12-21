// Nano's expert cache follows free VRAM. A fake reading takes 2 GiB
// (another program) during a generation, then gives it back. The cache
// must shrink and grow back, and the tokens must not change. Then three
// prompts that together outgrow the one context of KV backed at the
// start take the rest from the expert frames.
//   INFERNIX_TEST_MISTRAL5_FULL  a full artifact with its MTP drafter
#include "core/vram_budget.h"
#include "infernix/engine.h"
#include "runtime/expert_offload/vram_monitor.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <regex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {
using namespace infernix;
using Clock = std::chrono::steady_clock;

void require(bool ok, const std::string& what) {
    if (!ok) { throw std::runtime_error(what); }
}

struct Resizes {
    std::mutex mutex;
    std::vector<std::pair<int, int>> seen;

    void add(const std::string& line) {
        static const std::regex pattern(R"(expert cache (\d+) -> (\d+) frames)");
        std::smatch m;
        if (!std::regex_search(line, m, pattern)) { return; }
        std::printf("  %s\n", line.c_str());
        const std::lock_guard lock(mutex);
        seen.emplace_back(std::stoi(m[1]), std::stoi(m[2]));
    }
    bool last(bool grew) {
        const std::lock_guard lock(mutex);
        return !seen.empty() && (seen.back().second > seen.back().first) == grew;
    }
};

template <class Done>
bool wait_for(Done done) {
    const auto end = Clock::now() + std::chrono::seconds(20);
    while (!done()) {
        if (Clock::now() > end) { return false; }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    return true;
}

void run(const char* path) {
    auto real = open_vram_budget_source(0);
    std::atomic<std::uint64_t> taken{0};
    // Outlives the Engine below on every path.
    struct Hooks {
        double delay = runtime::expert_offload::testing::vram_grow_delay();
        ~Hooks() {
            infernix::testing::set_vram_budget_source({});
            runtime::expert_offload::testing::set_vram_grow_delay(delay);
        }
    } hooks;
    infernix::testing::set_vram_budget_source([&] {
        auto s = real->query();
        const auto t = taken.load();
        s.device_free = s.device_free > t ? s.device_free - t : 0;
        if (s.has_budget) { s.local_budget = s.local_budget > t ? s.local_budget - t : 0; }
        return s;
    });
    runtime::expert_offload::testing::set_vram_grow_delay(0.5);

    Resizes resizes;
    EngineOptions o;
    o.artifact_path = path;
    o.max_context = 4096;
    o.max_concurrency = 1;
    o.kv_cache = KvCacheStorage::Int8Group64;
    o.kv_capacity = KvCapacityPolicy::automatic();
    o.expert_state_off = true;
    o.context_cache.enabled = false;
    o.speculative.backend = SpeculativeBackend::Mtp;
    o.speculative.draft_tokens = 1;
    o.diagnostic_observer.callback = [&](const Diagnostic& d) { resizes.add(d.message); };
    Engine engine(o);
    const auto start = engine.memory_summary().expert_cache;
    require(start && start->frames, "no expert cache to resize");

    RequestOptions request;
    request.output.raw = true;
    request.stop.include_model_defaults = false;
    request.execution.requested_output_tokens = 600;
    request.execution.sampling.temperature = 0.0F;
    const auto prompt = engine.tokenize_text("A lighthouse keeper befriends a seagull. The story begins on a cold day");
    const auto alone = engine.generate(engine.prepare_tokens(prompt), request).generated_token_ids;
    require(alone.size() == 600, "short baseline");

    taken = 2ULL << 30;
    const auto pressed = engine.generate(engine.prepare_tokens(prompt), request).generated_token_ids;
    require(pressed == alone, "tokens changed while the cache shrank");
    require(wait_for([&] { return resizes.last(false); }), "the cache did not shrink");
    const auto low = engine.memory_summary().expert_cache;
    require(low->frames < start->frames && low->startup_frames == start->startup_frames, "shrunk cache counts");

    taken = 0;
    require(wait_for([&] { return resizes.last(true); }), "the cache did not grow back");
    const auto after = engine.generate(engine.prepare_tokens(prompt), request).generated_token_ids;
    require(after == alone, "tokens changed after the cache grew back");
    const auto high = engine.memory_summary().expert_cache;
    require(high->frames > low->frames, "regrown cache counts");
    std::printf("frames %u, %u under pressure, %u after it\n", start->frames, low->frames, high->frames);
}

void grow(const char* path) {
    EngineOptions o;
    o.artifact_path = path;
    o.max_context = 4096;
    o.max_concurrency = 8;
    o.kv_cache = KvCacheStorage::Int8Group64;
    o.kv_capacity = KvCapacityPolicy::automatic();
    o.expert_state_off = true;
    o.context_cache.enabled = false;
    Engine engine(o);
    const auto start = engine.memory_summary().expert_cache;
    require(start && start->kv_backed_pages == 64 && start->kv_capacity_pages > 3 * 64, "KV does not start at one context");
    RequestOptions request;
    request.output.raw = true;
    request.stop.include_model_defaults = false;
    request.execution.requested_output_tokens = 12;
    request.execution.sampling.temperature = 0.0F;
    const auto words = engine.tokenize_text("The keeper counts the waves and writes each number in a book. ");
    std::vector<std::vector<TokenId>> prompts(3);
    for (std::size_t i = 0; i < prompts.size(); ++i) {
        while (prompts[i].size() < 1800 + i) { prompts[i].push_back(words[(prompts[i].size() * (i + 1)) % words.size()]); }
    }
    std::vector<std::vector<TokenId>> alone;
    for (const auto& p : prompts) { alone.push_back(engine.generate(engine.prepare_tokens(p), request).generated_token_ids); }
    require(engine.memory_summary().expert_cache->kv_backed_pages == 64, "one request grew the KV");
    std::vector<GenerationHandle> handles;
    for (const auto& p : prompts) { handles.push_back(engine.submit(engine.prepare_tokens(p), request)); }
    for (std::size_t i = 0; i < handles.size(); ++i) {
        require(handles[i].wait().generated_token_ids == alone[i], "tokens changed while the KV grew");
    }
    const auto after = engine.memory_summary().expert_cache;
    require(after->kv_backed_pages > 64 && after->kv_backed_bytes > start->kv_backed_bytes, "the KV did not grow");
    require(engine.generate(engine.prepare_tokens(prompts[0]), request).generated_token_ids == alone[0],
            "tokens changed after the KV grew");
    std::printf("KV %u of %u pages, then %u. Frames %u, then %u\n", start->kv_backed_pages, start->kv_capacity_pages,
                after->kv_backed_pages, start->frames, after->frames);
}
} // namespace

int main() {
    const char* path = std::getenv("INFERNIX_TEST_MISTRAL5_FULL");
    if (!path || !*path) {
        std::puts("SKIP: INFERNIX_TEST_MISTRAL5_FULL is not set");
        return 77;
    }
    try {
        run(path);
        grow(path);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL %s\n", e.what());
        return 1;
    }
    std::puts("PASS the expert cache follows free VRAM and lends to the KV");
    return 0;
}
