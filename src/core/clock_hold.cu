#include "core/clock_hold.h"

#include "core/cuda_diagnostics.h"
#include "core/device.h"

namespace infernix {
namespace {

// Waits while the host's word is `turn`, at most `cycles` of the SM's clock.
__global__ void hold_clocks_kernel(const std::uint32_t* word, std::uint32_t turn, std::uint64_t cycles) {
    const auto began = static_cast<std::uint64_t>(clock64());
    while (__ldcv(word) == turn && static_cast<std::uint64_t>(clock64()) - began < cycles) { __nanosleep(1000); }
}

} // namespace

ClockHold::ClockHold(int device) : device_(device), turn_(sizeof(std::uint32_t)) {
    word() = 0;
    CUDA_CHECK(cudaSetDevice(device_));
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
    try {
        CUDA_CHECK(cudaEventCreateWithFlags(&ended_, cudaEventBlockingSync | cudaEventDisableTiming));
        thread_ = std::thread([this] { run(); });
    } catch (...) {
        if (ended_ != nullptr) { (void)cudaEventDestroy(ended_); }
        (void)cudaStreamDestroy(stream_);
        throw;
    }
}

ClockHold::~ClockHold() {
    {
        std::scoped_lock lock(mutex_);
        stopping_ = true;
    }
    release();
    thread_.join();
    (void)cudaStreamSynchronize(stream_);
    (void)cudaEventDestroy(ended_);
    (void)cudaStreamDestroy(stream_);
}

void ClockHold::hold(Clock::time_point deadline) noexcept {
    {
        std::scoped_lock lock(mutex_);
        deadline_ = deadline;
    }
    changed_.notify_one();
}

void ClockHold::release() noexcept {
    {
        std::scoped_lock lock(mutex_);
        deadline_ = {};
        std::atomic_ref(word()).store(++turn_now_, std::memory_order_release);
    }
    changed_.notify_one();
}

void ClockHold::run() noexcept {
    constexpr std::uint64_t kCyclesPerMillisecond = 2'400'000; // about the boost clock: a kernel on a slower one lasts longer
    if (cudaSetDevice(device_) != cudaSuccess) { return; }
    std::unique_lock lock(mutex_);
    for (;;) {
        changed_.wait(lock, [&] { return stopping_ || Clock::now() < deadline_; });
        if (stopping_) { return; }
        const std::uint32_t turn = turn_now_;
        lock.unlock();
        hold_clocks_kernel<<<1, 1, 0, stream_>>>(&word(), turn, kCyclesPerMillisecond * static_cast<std::uint64_t>(kBusy.count()));
        // An error is the engine's to report, at its own next call: the hold only ends.
        if (cudaGetLastError() != cudaSuccess || cudaEventRecord(ended_, stream_) != cudaSuccess || cudaEventSynchronize(ended_) != cudaSuccess) { return; }
        launches_.fetch_add(1, std::memory_order_relaxed);
        lock.lock();
        changed_.wait_for(lock, kRest, [&] { return stopping_ || turn_now_ != turn; });
    }
}

} // namespace infernix
