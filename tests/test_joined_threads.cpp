// Serve's startup warm-up threads (serve/joined_threads.h, candidate RX-455): a thread launch that fails after
// others started used to destroy the started, joinable threads while unwinding, which ends the process with
// std::terminate before the startup log names the error. The failing launch's error must reach the caller, every
// started body must have ended by then, and none may start after the failure.
#include "serve/joined_threads.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <system_error>
#include <thread>

namespace {

int failures = 0;

void check(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

// Launches threads until the `fail_at`th launch, which throws as std::thread does when no thread is left.
struct FailingLaunch {
    std::uint32_t fail_at;
    std::atomic<std::uint32_t>* launched;

    template <class Work>
    std::jthread operator()(Work&& work) const {
        if (launched->load() == fail_at) {
            throw std::system_error(std::make_error_code(std::errc::resource_unavailable_try_again));
        }
        ++*launched;
        return std::jthread(std::forward<Work>(work));
    }
};

} // namespace

int main() {
    constexpr std::uint32_t kRows = 4;
    for (std::uint32_t fail_at : {0U, 1U, kRows - 1}) {
        std::atomic<std::uint32_t> launched{0};
        std::atomic<std::uint32_t> ended{0};
        std::atomic<std::uint32_t> running{0};
        auto body = [&](std::uint32_t) {
            ++running;
            std::this_thread::sleep_for(std::chrono::milliseconds(30)); // still running while the launch fails
            --running;
            ++ended;
        };
        bool caught = false;
        try {
            infernix::serve::run_joined(kRows, body, FailingLaunch{fail_at, &launched});
        } catch (const std::system_error& error) {
            caught = error.code() == std::errc::resource_unavailable_try_again;
        }
        check(caught, "the failed launch's error reaches the caller");
        check(launched.load() == fail_at, "no thread starts after the failed launch");
        check(ended.load() == fail_at && running.load() == 0, "every started body ended before the error returned");
    }

    // A body's own exception is the body's to keep: the warm-up stores it and rethrows after the joins.
    {
        std::exception_ptr errors[kRows];
        auto body = [&](std::uint32_t i) {
            try {
                if (i == 2) { throw std::runtime_error("generation failed"); }
            } catch (...) { errors[i] = std::current_exception(); }
        };
        infernix::serve::run_joined(kRows, body);
        check(errors[2] != nullptr && errors[0] == nullptr, "a body's exception is kept in its slot");
    }

    // The ordinary warm-up: every body runs once.
    {
        std::atomic<std::uint32_t> mask{0};
        auto body = [&](std::uint32_t i) { mask.fetch_or(1U << i); };
        infernix::serve::run_joined(kRows, body);
        check(mask.load() == (1U << kRows) - 1, "every body runs once");
    }

    if (failures == 0) { std::cout << "joined threads ok\n"; }
    return failures == 0 ? 0 : 1;
}
