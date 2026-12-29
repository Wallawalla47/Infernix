#pragma once

// Keeps the GPU's clocks up while no work runs (--gpu-awake-seconds). After about five seconds without work the driver drops an idle GPU
// to its lowest memory clock, and the work after that takes until the clocks are back: the first token of a 300-token turn 170 to 300 ms
// in place of 55 to 75 (Muse Glimmer 1.5, RTX 5090, 29 December 2026). Short kernels do not hold the clocks however often they come;
// one SM kept busy for half of the time does, at 79 W in place of 5.

#include "core/arena.h"

#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>

namespace infernix {

class ClockHold {
public:
    using Clock = std::chrono::steady_clock;
    // The hold's own thread launches one block of one thread on a stream of its own: kBusy of polling, then kRest without work.
    static constexpr std::chrono::milliseconds kBusy{50}, kRest{50};

    explicit ClockHold(int device);
    ~ClockHold();
    ClockHold(const ClockHold&)            = delete;
    ClockHold& operator=(const ClockHold&) = delete;

    // Holds the clocks from now to `deadline`, in place of an earlier deadline.
    void hold(Clock::time_point deadline) noexcept;
    // Work arrives: the kernel under way ends within microseconds, and none follows.
    void release() noexcept;
    [[nodiscard]] std::uint64_t launches() const noexcept { return launches_.load(std::memory_order_relaxed); }

private:
    void run() noexcept;
    [[nodiscard]] std::uint32_t& word() const noexcept { return *static_cast<std::uint32_t*>(turn_.data()); }

    int device_;
    PinnedHostBuffer turn_; // the kernel polls while it holds the value the kernel was launched with
    cudaStream_t stream_ = nullptr;
    cudaEvent_t ended_   = nullptr;
    std::mutex mutex_;
    std::condition_variable changed_;
    Clock::time_point deadline_{};
    std::uint32_t turn_now_ = 0; // mutex_: what word() holds
    bool stopping_          = false;
    std::atomic<std::uint64_t> launches_{0};
    std::thread thread_;
};

} // namespace infernix
