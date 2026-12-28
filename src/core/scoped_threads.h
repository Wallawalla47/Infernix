#pragma once

// Threads that a class or a call starts and must join: the one copy of "stop and join what was started, also when a
// later start throws" (candidates CU-07). A std::thread destroyed while joinable ends the process (std::terminate),
// and a constructor that throws part-way never runs its destructor, so every site that started threads in a loop
// had to unwind by hand (RX-18 found ten, two of them without it). ScopedThreads joins when it is destroyed and
// when a start fails, after running its owner's stop function (which ends the threads' loops).
//
// Declare it after everything its threads use (members are destroyed in reverse order), or join() it first in the
// owner's destructor. Header-only: the launcher, which links no Engine library, uses it too.

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace infernix {

// The thread-start fault seam for tests: after fail_start_after(n), n more ScopedThreads starts succeed and the next
// throws std::system_error (resource_unavailable_try_again), as std::thread's constructor does when the OS refuses a
// thread; the seam is then disarmed. Disarmed, a start pays one relaxed atomic load.
namespace thread_testing {
inline std::atomic<std::int64_t> start_countdown{-1};
inline void fail_start_after(std::int64_t starts) noexcept { start_countdown.store(starts, std::memory_order_relaxed); }
inline void disarm() noexcept { start_countdown.store(-1, std::memory_order_relaxed); }
inline void checkpoint() {
    if (start_countdown.load(std::memory_order_relaxed) < 0) { return; }
    if (start_countdown.fetch_sub(1, std::memory_order_relaxed) == 0) {
        throw std::system_error(std::make_error_code(std::errc::resource_unavailable_try_again),
                                "thread start refused (test seam)");
    }
}
} // namespace thread_testing

class ScopedThreads {
public:
    ScopedThreads() = default;
    // `stop` ends the threads' loops (sets their flag under their mutex and wakes them); it must not throw. join()
    // runs it once, before joining, when a thread was started.
    explicit ScopedThreads(std::function<void()> stop) : stop_(std::move(stop)) {}
    ~ScopedThreads() { join(); }
    ScopedThreads(const ScopedThreads&)            = delete;
    ScopedThreads& operator=(const ScopedThreads&) = delete;

    void reserve(std::size_t count) { threads_.reserve(count); }

    // Starts a thread running `body`. When the start throws, the threads started so far are stopped and joined before
    // the exception leaves.
    template <class Body>
    void start(Body&& body) {
        try {
            thread_testing::checkpoint();
            threads_.emplace_back(std::forward<Body>(body));
        } catch (...) {
            join();
            throw;
        }
    }

    // Starts a thread running `body`, or returns the error that refused it (null when it started), leaving the threads
    // started so far running: for a caller that ends its work its own way when a thread is refused.
    template <class Body>
    [[nodiscard]] std::exception_ptr try_start(Body&& body) noexcept {
        try {
            thread_testing::checkpoint();
            threads_.emplace_back(std::forward<Body>(body));
            return nullptr;
        } catch (...) {
            return std::current_exception();
        }
    }

    // Runs the stop function (once, when a thread was started), then joins every thread. Safe to call again.
    void join() noexcept {
        if (!threads_.empty() && stop_ && !stopped_) {
            stopped_ = true;
            stop_();
        }
        for (std::thread& thread : threads_) {
            if (thread.joinable()) { thread.join(); }
        }
        threads_.clear();
    }

    [[nodiscard]] std::size_t size() const noexcept { return threads_.size(); }
    [[nodiscard]] bool empty() const noexcept { return threads_.empty(); }

private:
    std::function<void()> stop_;
    std::vector<std::thread> threads_;
    bool stopped_ = false;
};

// Runs body(0) to body(count - 1), each once, on up to `threads` threads, of which the caller's is one. What a body throws ends the
// others at their next index and is thrown here. A thread that cannot start leaves its share to the rest.
template <class Body>
void for_each_index(std::size_t count, unsigned threads, const Body& body) {
    std::atomic<std::size_t> next{0};
    std::atomic<bool> failed{false};
    std::exception_ptr error;
    const auto work = [&] {
        try {
            for (std::size_t i = next.fetch_add(1); i < count && !failed.load(std::memory_order_relaxed); i = next.fetch_add(1)) { body(i); }
        } catch (...) {
            if (!failed.exchange(true)) { error = std::current_exception(); }
        }
    };
    {
        ScopedThreads others;
        while (others.size() + 1 < std::min<std::size_t>(threads, count) && others.try_start(work) == nullptr) {}
        work();
    }
    if (error != nullptr) { std::rethrow_exception(error); }
}

// A share of the logical CPUs for one kind of host work: hardware_concurrency() / divisor, clamped to [least, most]
// (hardware_concurrency() may report 0, which gives `least`). Each caller names its share and bounds by its work's
// measured behaviour.
[[nodiscard]] inline unsigned cpu_share(unsigned divisor, unsigned least, unsigned most) noexcept {
    return std::clamp(std::thread::hardware_concurrency() / std::max(1U, divisor), least, most);
}

} // namespace infernix
