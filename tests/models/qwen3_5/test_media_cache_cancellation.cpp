// RX-471: a producer's cancellation callback that throws while the cache decides whether its failed build belongs to
// the producer must not strand the shared in-flight entry. The producer gets the build's own error, a waiter on the
// same key is released and prepares again, and no flight is left behind.
#include "models/qwen3_5/frontend/media_cache.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <future>
#include <stdexcept>
#include <thread>

namespace fi = infernix::models::qwen3_5::frontend;
using namespace std::chrono_literals;

namespace {

constexpr std::size_t kElements = 4;

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::fprintf(stderr, "FAIL: %s\n", message);
    return 1;
}

fi::MediaCacheKey key_of(int n) {
    fi::MediaCacheKey key;
    key.digest.front() = static_cast<std::uint8_t>(n);
    key.digest[1]      = 0x47;
    return key;
}

} // namespace

// What a payload's wait asks after every wake-up, and before it sleeps: a release that came first is not missed.
void test_account_room() {
    infernix::models::detail::MediaMemoryAccount account(100);
    if (!account.try_reserve(80) || account.fits(21) || !account.fits(20) || account.fits(101)) { throw std::runtime_error("the account's room"); }
    account.release(80);
    if (!account.fits(100)) { throw std::runtime_error("the account's room after a release"); }
}

int main() try {
    test_account_room();
    int failures = 0;
    fi::MediaPreprocessCache cache(64 * 8, 64 * 8, 1);

    // The producer's builder fails after the waiter has joined its flight; its cancellation callback throws once the
    // build has failed (the first answers, the producer's own checks before it).
    std::atomic<bool> build_failing{false};
    std::atomic<bool> release_builder{false};
    // Only the cache worker's check throws: the producer's own await polls the same callback on its thread and
    // would otherwise surface the callback's failure instead of the build's error.
    std::atomic<std::thread::id> producer_thread{};
    infernix::PreparationControl producer_control;
    producer_control.cancellation = infernix::CancellationView([&]() -> bool {
        if (build_failing.load() && std::this_thread::get_id() != producer_thread.load()) {
            throw std::runtime_error("cancellation callback failed");
        }
        return false;
    });

    fi::MediaCacheRequestStats producer_stats;
    auto producer = std::async(std::launch::async, [&] {
        producer_thread.store(std::this_thread::get_id());
        try {
            (void)cache.get_or_prepare(
                key_of(1), producer_control,
                [&]() -> fi::PreparedMedia {
                    while (!release_builder.load()) { std::this_thread::sleep_for(1ms); }
                    build_failing.store(true);
                    throw std::runtime_error("decoder failed");
                },
                producer_stats);
        } catch (const std::exception& error) {
            return std::string(error.what());
        }
        return std::string();
    });

    // Wait until the producer's flight is in flight, then join it as a waiter that can build a good result.
    for (int i = 0; i < 5000 && cache.stats().inflight == 0; ++i) { std::this_thread::sleep_for(1ms); }
    failures += check(cache.stats().inflight == 1, "the producer's flight never appeared");
    fi::MediaCacheRequestStats waiter_stats;
    auto waiter = std::async(std::launch::async, [&] {
        return cache.get_or_prepare(
            key_of(1), {},
            [&]() -> fi::PreparedMedia {
                auto payload                    = cache.allocate_payload(kElements, {});
                payload->mutable_span().front() = 7;
                fi::VisionItem item;
                item.grid = {1, 1, 1};
                return fi::PreparedMedia{std::move(item), std::move(payload)};
            },
            waiter_stats);
    });
    for (int i = 0; i < 5000 && cache.stats().singleflight_waits == 0; ++i) { std::this_thread::sleep_for(1ms); }
    failures += check(cache.stats().singleflight_waits == 1, "the waiter did not join the producer's flight");
    release_builder.store(true);

    // Bounded: the old code leaves the flight unfinished and both calls never return.
    if (producer.wait_for(10s) != std::future_status::ready) {
        std::fprintf(stderr, "FAIL: the producer never returned; the flight was stranded\n");
        std::_Exit(1);
    }
    failures += check(producer.get() == "decoder failed", "the producer did not receive the build's own error");
    if (waiter.wait_for(10s) != std::future_status::ready) {
        std::fprintf(stderr, "FAIL: the waiter was never released; the flight was stranded\n");
        std::_Exit(1);
    }
    const fi::PreparedMedia rebuilt = waiter.get();
    failures += check(rebuilt.payload && rebuilt.payload->span().front() == 7,
                      "the waiter did not prepare the media again");
    failures += check(cache.stats().inflight == 0, "a flight was left in flight");

    std::printf("%s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
} catch (const std::exception& error) {
    std::fprintf(stderr, "FAIL: %s\n", error.what());
    return 1;
}
