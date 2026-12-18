#include "runtime/expert_offload/ram_monitor.h"

#include "core/host_memory.h"

#include <algorithm>
#include <cstdio>
#include <exception>

namespace infernix::runtime::expert_offload {

RamControl::RamControl(std::uint64_t reserve_bytes) noexcept
    : pressure_(std::max(reserve_bytes / 2U, kPressureFloorBytes)),
      relieve_(std::max(reserve_bytes, pressure_ + kStepBytes)) {}

bool RamControl::observe(std::uint64_t available, double now) noexcept {
    if (available > growth_floor()) {
        if (above_since_ < 0.0) { above_since_ = now; }
    } else {
        above_since_ = -1.0;
    }
    const RamDecision decision = decide(available, now);
    return decision.release != 0 || decision.grow != 0 ||
           (available < pressure_ && shrinkable_ == 0 && now - last_check_ >= kRecheckSeconds);
}

RamDecision RamControl::decide(std::uint64_t available, double now) const noexcept {
    RamDecision out;
    if (available < pressure_) {
        const std::uint64_t want = (relieve_ - available + kStepBytes - 1U) / kStepBytes * kStepBytes;
        out.release              = std::min(want, shrinkable_);
        return out;
    }
    const std::uint64_t floor = growth_floor();
    if (growable_ != 0 && available > floor && above_since_ >= 0.0 &&
        now - std::max(above_since_, last_hold_) >= grow_hold_) {
        out.grow = std::min(growable_, (available - floor) / kStepBytes * kStepBytes);
    }
    return out;
}

RamMonitor::RamMonitor(std::uint64_t reserve_bytes, int device, std::function<std::uint64_t()> available,
                       std::chrono::milliseconds period)
    : read_(available ? std::move(available) : std::function<std::uint64_t()>([] {
          return resize_available(host_memory_snapshot());
      })),
      period_(period), control_(reserve_bytes), worker_(device) {
    available_.store(read_(), std::memory_order_relaxed);
    thread_ = std::thread([this] { run(); });
}

RamMonitor::~RamMonitor() {
    {
        std::lock_guard lock(mutex_);
        stopping_ = true;
    }
    stop_cv_.notify_all();
    if (thread_.joinable()) { thread_.join(); }
}

double RamMonitor::now() const noexcept {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - epoch_).count();
}

void RamMonitor::set_waker(std::function<void()> wake) {
    worker_.set_waker(wake);
    std::lock_guard lock(mutex_);
    wake_ = std::move(wake);
}

bool RamMonitor::apply(const Reading& reading) noexcept {
    if (reading.sequence < applied_sequence_) { return false; } // a later reading was applied already
    applied_sequence_ = reading.sequence;
    if (!reading.fresh) {
        control_.unavailable();
        return false;
    }
    return true;
}

RamDecision RamMonitor::decide(std::uint64_t shrinkable, std::uint64_t growable) {
    const Reading reading = read_available();
    std::lock_guard lock(mutex_);
    due_.store(false, std::memory_order_relaxed);
    control_.set_room(shrinkable, growable);
    control_.checked(now());
    const bool observed = apply(reading);
    // A reading that a later one superseded is replaced by the latest published one; a failed reading stands for the
    // last good one as published now (a good reading taken after the failed one may have replaced the value it
    // captured), which can release memory but never starts a growth.
    const std::uint64_t available = reading.fresh && observed ? reading.bytes : available_.load(std::memory_order_relaxed);
    if (observed) { (void)control_.observe(available, now()); }
    RamDecision decision = control_.decide(available, now());
    if (!reading.fresh) { decision.grow = 0; }
    growing_ = decision.grow != 0;
    return decision;
}

std::uint64_t RamMonitor::measure() { return read_available().bytes; }

// The waker runs under mutex_, here and wherever else it is called: set_waker then returns only once no call is in
// flight, so an engine that clears its waker before it goes away is never called afterwards. The waker takes the
// engine's queue lock, which nothing holds while it calls into the monitor.
void RamMonitor::poke() {
    std::lock_guard lock(mutex_);
    if (wake_) { wake_(); }
}

std::chrono::milliseconds RamMonitor::poll_period(std::uint64_t available) const noexcept {
    if (!control_.near_pressure(available)) { return period_; }
    return std::max(period_ / kNearPressurePollDivisor, std::chrono::milliseconds(1));
}

void RamMonitor::set_room(std::uint64_t shrinkable, std::uint64_t growable) {
    std::lock_guard lock(mutex_);
    control_.set_room(shrinkable, growable);
}

bool RamMonitor::resized(bool hold, std::uint64_t shrinkable, std::uint64_t growable) {
    const Reading reading = read_available();
    std::lock_guard lock(mutex_);
    // A growth that was due and took nothing was refused (the OS page-locks no more now, or the tier could not start
    // it): the next attempt waits twice as long, since each one commits, zeroes and tries to lock a chunk while
    // requests run.
    const bool refused = hold && growing_;
    growing_           = false;
    control_.resized(now(), hold, refused);
    control_.set_room(shrinkable, growable);
    const bool observed = apply(reading);
    const std::uint64_t available = reading.fresh && observed ? reading.bytes : available_.load(std::memory_order_relaxed);
    if (observed) { (void)control_.observe(available, now()); }
    // More growth needs a fresh reading: a failed one is not evidence that the memory is still free.
    const bool more = reading.fresh && !hold && control_.decide(available, now()).grow != 0;
    if (more) {
        due_.store(true, std::memory_order_relaxed);
        if (wake_) { wake_(); }
    }
    return more;
}

// One reading, taken and published under read_mutex_ so that readings are published in the order they were taken (a
// reading delayed by a slow query cannot overwrite a newer one). When the reader fails (GlobalMemoryStatusEx refused,
// /proc unreadable) the last good one is returned as not fresh: it stays the displayed value and can release memory,
// but no growth decision is made on a missing value, and no exception leaves the monitor thread. The first failure of
// a run of them is reported once.
RamMonitor::Reading RamMonitor::read_available() {
    std::lock_guard lock(read_mutex_);
    Reading reading;
    reading.sequence = ++read_sequence_;
    try {
        reading.bytes = read_();
        reading.fresh = true;
        available_.store(reading.bytes, std::memory_order_relaxed);
        read_failed_.store(false, std::memory_order_relaxed);
        return reading;
    } catch (const std::exception& error) {
        if (!read_failed_.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr, "[engine] the host memory reading failed (%s); the last one stands until it recovers\n",
                         error.what());
        }
    } catch (...) {
        if (!read_failed_.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr, "[engine] the host memory reading failed; the last one stands until it recovers\n");
        }
    }
    reading.bytes = available_.load(std::memory_order_relaxed);
    return reading;
}

void RamMonitor::run() {
    std::unique_lock lock(mutex_);
    while (!stopping_) {
        lock.unlock();
        const Reading reading         = read_available();
        const std::uint64_t available = reading.bytes;
        lock.lock();
        if (stopping_) { break; }
        const bool due = apply(reading) && control_.observe(available, now());
        if (due) { due_.store(true, std::memory_order_relaxed); }
        if ((due || busy_.load(std::memory_order_relaxed)) && wake_) { // under mutex_ (poke)
            try {
                wake_();
            } catch (...) {} // a failed notification must not end the monitor; the next period wakes again
        }
        // Close to the pressure point the next reading comes sooner: another program can take the last GiB in
        // well under a second.
        stop_cv_.wait_for(lock, poll_period(available), [this] { return stopping_; });
    }
}

} // namespace infernix::runtime::expert_offload
