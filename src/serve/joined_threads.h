#pragma once

// Work spread over threads of its own that are always joined (candidate RX-455): Serve's startup warm-up.

#include <cstdint>
#include <thread>
#include <utility>
#include <vector>

namespace infernix::serve {

// Starts a thread with `work` (the seam a test replaces to make a launch fail).
struct ThreadLaunch {
    template <class Work>
    std::jthread operator()(Work&& work) const {
        return std::jthread(std::forward<Work>(work));
    }
};

// Runs body(i) for i in [0, count), each on a thread of its own, and returns once every one has ended. A launch that
// throws (no thread left: std::system_error) starts no further thread, joins those already started and then
// rethrows, so the caller sees the error rather than std::terminate from a joinable thread's destruction. `body`
// handles its own exceptions (a thread's escaping exception ends the process) and outlives the call.
template <class Body, class Launch = ThreadLaunch>
void run_joined(std::uint32_t count, Body& body, const Launch& launch = {}) {
    std::vector<std::jthread> threads; // joined when it goes, on the way out of a failed launch too
    threads.reserve(count);
    for (std::uint32_t i = 0; i < count; ++i) {
        threads.push_back(launch([&body, i] { body(i); }));
    }
}

} // namespace infernix::serve
