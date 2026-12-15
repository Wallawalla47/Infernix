#pragma once

// Small host-allocation-safe pieces of the Engine worker's lifecycle (candidates RX-309, RX-321). The worker
// is noexcept: a host allocation failure inside one of its catch bodies would end the process, and a
// failure to start an optional helper thread must not reject an Engine that started.

#include <atomic>
#include <exception>
#include <new>
#include <thread>
#include <utility>

namespace infernix::runtime {

namespace testing {
// Makes the next try_start_thread fail as a thread that cannot be created would, once. Process-wide; for a
// test of the Engine's fallback when its optional constraint warm-up thread does not start.
inline std::atomic<bool>& fail_next_optional_thread() noexcept {
    static std::atomic<bool> armed{false};
    return armed;
}
} // namespace testing

// The exception `make()` builds, or `fallback` (prepared before the worker started) when building it
// fails: a translated error whose text needs an allocation never ends the worker on a host that has none.
template <class Make>
[[nodiscard]] std::exception_ptr error_or(const std::exception_ptr& fallback, Make&& make) noexcept {
    try {
        return std::make_exception_ptr(make());
    } catch (...) { return fallback; }
}

// Starts `body` on `slot` for an optional helper. False, with `slot` left empty, when the thread cannot be
// created; the caller then does without it. The mandatory worker is started with a plain std::thread, whose
// failure propagates.
template <class Body>
[[nodiscard]] bool try_start_thread(std::thread& slot, Body&& body) noexcept {
    try {
        if (testing::fail_next_optional_thread().exchange(false, std::memory_order_relaxed)) {
            throw std::bad_alloc();
        }
        slot = std::thread(std::forward<Body>(body));
        return true;
    } catch (...) { return false; }
}

} // namespace infernix::runtime
