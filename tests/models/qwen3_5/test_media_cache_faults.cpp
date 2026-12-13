// RX-27: a failed allocation while the media cache retains a built item. The cache holds one 8-byte item; B's
// builder arms this binary's operator new so that the k-th allocation after the build, on the cache worker's thread,
// throws std::bad_alloc, for every k the retention reaches (the map's node, the item's video metadata, the list's
// node). Whichever allocation failed, B's request gets the media it built, the cache's list and map still hold the
// same keys (a list node without its map entry ended the process at its eviction), the retained bytes are exact, and
// later eviction, hits and rebuilds work.
#include "models/qwen3_5/frontend/media_cache.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <new>

namespace fi = infernix::models::qwen3_5::frontend;

namespace {

thread_local long t_allocations_left = -1; // > 0: allocations on this thread before one throws; -1: never
std::atomic<bool> g_fired{false};

} // namespace

void* operator new(std::size_t bytes) {
    if (t_allocations_left > 0 && --t_allocations_left == 0) {
        g_fired.store(true);
        throw std::bad_alloc();
    }
    if (void* p = std::malloc(bytes != 0 ? bytes : 1)) { return p; }
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

namespace {

constexpr std::size_t kElements  = 4; // BF16: 8 bytes, the whole retained capacity
constexpr std::size_t kItemBytes = kElements * sizeof(std::uint16_t);

int check(bool condition, const char* message, long arm) {
    if (condition) { return 0; }
    std::fprintf(stderr, "FAIL (allocation %ld after the build): %s\n", arm, message);
    return 1;
}

fi::MediaCacheKey key_of(int n) {
    fi::MediaCacheKey key;
    key.digest.front() = static_cast<std::uint8_t>(n);
    key.digest[1]      = 0x27;
    return key;
}

// Runs on the cache worker: `arm` > 0 makes the arm-th allocation after the build, on this thread, throw.
fi::PreparedMedia build(fi::MediaPreprocessCache& cache, int n, long arm) {
    t_allocations_left = -1; // a count an earlier build left unspent never reaches this one
    auto payload                    = cache.allocate_payload(kElements, {});
    payload->mutable_span().front() = static_cast<std::uint16_t>(n);
    fi::VisionItem item;
    item.grid       = {1, 1, 1};
    item.timestamps = {0.0, 0.5}; // a video's metadata: retaining the item copies it
    fi::PreparedMedia media{std::move(item), std::move(payload)};
    t_allocations_left = arm;
    return media;
}

bool holds(const fi::PreparedMedia& media, int n) {
    return media.payload && media.payload->patch_elements == kElements &&
           media.payload->span().front() == static_cast<std::uint16_t>(n) && media.item.timestamps.size() == 2;
}

fi::PreparedMedia get(fi::MediaPreprocessCache& cache, int n, long arm = -1) {
    fi::MediaCacheRequestStats stats;
    return cache.get_or_prepare(key_of(n), {}, [&cache, n, arm] { return build(cache, n, arm); }, stats);
}

// One case: A retained, B's retention fails at its arm-th allocation, then C. Sets `fired` when the throw happened.
int run(long arm, bool& fired) {
    int failures = 0;
    fi::MediaPreprocessCache cache(kItemBytes, 64 * kItemBytes, 1);
    failures += check(holds(get(cache, 1), 1), "A did not build", arm);
    g_fired.store(false);
    fi::PreparedMedia b;
    try {
        b = get(cache, 2, arm);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "  B failed: %s\n", error.what());
    }
    fired = g_fired.load();
    failures += check(holds(b, 2), "a failed retention failed the request whose media had built", arm);
    fi::MediaCacheStats after_b = cache.stats();
    failures += check(after_b.entries == 1 && after_b.retained_bytes == kItemBytes,
                      "the cache does not hold exactly one item after B", arm);
    failures += check(after_b.oversize_bypasses == (fired ? 1U : 0U), "B's retention failure was not counted", arm);

    // C evicts whichever of A and B is retained (a list node without its map entry would end the process here).
    failures += check(holds(get(cache, 3), 3), "C did not build", arm);
    const fi::MediaCacheStats after_c = cache.stats();
    failures += check(after_c.entries == 1 && after_c.retained_bytes == kItemBytes && after_c.inflight == 0 &&
                          after_c.evictions == after_b.evictions + 1,
                      "C's retention did not evict exactly one item", arm);
    // C again is a hit; A and B rebuild, each evicting the last.
    failures += check(holds(get(cache, 3), 3) && cache.stats().hits == after_c.hits + 1, "C was not retained", arm);
    failures += check(holds(get(cache, 1), 1) && holds(get(cache, 2), 2), "A or B did not rebuild", arm);
    const fi::MediaCacheStats last = cache.stats();
    failures += check(last.entries == 1 && last.retained_bytes == kItemBytes && last.misses == after_c.misses + 2,
                      "the cache's accounting drifted", arm);
    return failures;
}

} // namespace

int main() try {
    int failures = 0, fired_cases = 0;
    for (long arm = 1; arm <= 64; ++arm) {
        bool fired = false;
        failures += run(arm, fired);
        if (!fired) { break; } // the retention made fewer allocations: every point was reached
        ++fired_cases;
    }
    // The map's node, the item's metadata and the list's node at least.
    failures += check(fired_cases >= 3, "the sweep reached fewer than three allocations in the retention", 0);
    std::printf("%s: %d allocation points swept\n", failures == 0 ? "PASS" : "FAIL", fired_cases);
    return failures == 0 ? 0 : 1;
} catch (const std::exception& error) {
    std::fprintf(stderr, "FAIL: %s\n", error.what());
    return 1;
}
