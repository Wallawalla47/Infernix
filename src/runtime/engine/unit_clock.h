#pragma once

// How long the worker has been inside the Program call it is in (IC-D272, IC-D352). The worker publishes its figures between
// calls, so a call that never returns (a wait in the driver) froze them all. The start of the call is stored apart, and
// read by whoever asks: the server's watch, on a thread of its own (serve/unit_watch.h).

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>

namespace infernix::runtime {

class UnitClock {
public:
    using Clock = std::chrono::steady_clock;

    // What a call may be judged by. A prompt call, a round, a binding, a release or a restore is bounded by the GPU's work.
    // A save or a change of the memory tiers may take minutes on a slow drive while the GPU rests: it is never taken for lost.
    enum class Kind : std::uint8_t { Bounded, Unbounded };

    // Around one call, on the worker's thread. Scopes nest: the outermost one's start and kind count.
    class Scope {
    public:
        explicit Scope(UnitClock& clock, Kind kind = Kind::Bounded, Clock::time_point started = Clock::now()) noexcept
            : clock_(clock.began_ns_.load(std::memory_order_relaxed) == 0 ? &clock : nullptr) {
            if (clock_ == nullptr) { return; }
            // Publish kind and start in a single atomic snapshot. Reserve zero for idle.
            const auto stamp = std::max<std::int64_t>(1, nanoseconds(started));
            clock_->began_ns_.store(kind == Kind::Unbounded ? -stamp : stamp, std::memory_order_release);
        }
        ~Scope() { finish(); }

        Scope(const Scope&)            = delete;
        Scope& operator=(const Scope&) = delete;

        void finish() noexcept {
            if (clock_ == nullptr) { return; }
            clock_->began_ns_.store(0, std::memory_order_relaxed);
            clock_ = nullptr;
        }

    private:
        UnitClock* clock_; // null inside another scope, and once finished
    };

    struct Running {
        double seconds = 0.0; // 0 between calls
        bool unbounded = false;
    };

    // From any thread.
    [[nodiscard]] Running running(Clock::time_point now = Clock::now()) const noexcept {
        const auto stamp = began_ns_.load(std::memory_order_acquire);
        const auto began = stamp < 0 ? -stamp : stamp;
        if (began == 0) { return {}; }
        return {.seconds   = static_cast<double>(std::max<std::int64_t>(nanoseconds(now) - began, 0)) * 1e-9,
                .unbounded = stamp < 0};
    }

    // The no-progress figure with the running call in it: a bounded one that has taken longer than any ordinary one makes none.
    static constexpr double kOrdinarySeconds = 10.0;
    [[nodiscard]] static double without_progress(double published, const Running& unit) noexcept {
        return !unit.unbounded && unit.seconds > kOrdinarySeconds ? std::max(published, unit.seconds) : published;
    }

private:
    [[nodiscard]] static std::int64_t nanoseconds(Clock::time_point at) noexcept {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(at.time_since_epoch()).count();
    }

    std::atomic<std::int64_t> began_ns_{0}; // the steady clock at the running call's start, else 0
};

} // namespace infernix::runtime
