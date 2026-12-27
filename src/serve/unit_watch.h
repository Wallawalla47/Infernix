#pragma once

#include <chrono>
#include <cstdint>
#include <optional>

namespace infernix::serve {

// Judges a unit of the Engine (a prompt call, a round, a restore, a release) that does not return. Its thread cannot do that itself: it is
// inside the unit, in a wait of the driver that has no limit, and it holds what every repair in the process begins with. The
// thread that watches the Engine asks once a second.
//
// Long is not lost. A failed round of an offloaded model can hold the GPU at full load for minutes, and a process ended then has
// taken the display driver with it. So a unit is given up only when the GPU has also done nothing for kIdleSeconds: a unit that
// waits for a GPU at rest waits for nothing. Without readings, or beside another program that keeps the GPU busy, only the
// warning remains. So it does, and later, for an unbounded unit: a save or a change of the memory tiers may take minutes on a
// slow drive while the GPU rests.
class UnitWatch {
public:
    using Clock = std::chrono::steady_clock;
    static constexpr double kWarnSeconds = 30.0;
    static constexpr double kLostSeconds = 120.0; // as long as the Engine leaves a stall between units (kNoProgressRecovery)
    static constexpr double kIdleSeconds = 20.0;

    enum class Verdict : std::uint8_t { None, Warn, Lost };

    // `unit_seconds`: the running unit's age, 0 between units. `gpu_percent`: the GPU's utilization, when it could be read.
    [[nodiscard]] Verdict observe(double unit_seconds, bool unbounded, std::optional<std::uint32_t> gpu_percent,
                                  Clock::time_point now) noexcept {
        if (unit_seconds < (unbounded ? kLostSeconds : kWarnSeconds)) {
            warned_ = false;
            idle_since_.reset();
            return Verdict::None;
        }
        if (!gpu_percent || *gpu_percent != 0) {
            idle_since_.reset();
        } else if (!idle_since_) {
            idle_since_ = now;
        }
        if (!unbounded && unit_seconds >= kLostSeconds && idle_since_ && std::chrono::duration<double>(now - *idle_since_).count() >= kIdleSeconds) {
            return Verdict::Lost;
        }
        if (warned_) { return Verdict::None; }
        warned_ = true;
        return Verdict::Warn;
    }

private:
    bool warned_ = false;
    std::optional<Clock::time_point> idle_since_;
};

} // namespace infernix::serve
