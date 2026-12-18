#pragma once

#include <atomic>

namespace infernix::runtime::expert_offload {

// The Engines of this process that are up and not stopped. A CPU-rate calibration (placement.h settle_cpu_rates) that
// overlaps another Engine's work in the same process was slowed by it, and the host's load counters count that work as
// the process's own, not as another process's: the reading is not a quiet one and must not become a reusable
// reference (RX-1292). The counter is read at a calibration's start and end; an Engine counts from its construction's
// end until its stop.
[[nodiscard]] inline std::atomic<int>& running_engine_count() noexcept {
    static std::atomic<int> count{0};
    return count;
}

// One Engine's membership: begin() once its start has completed, end() at its stop (idempotent; the destructor ends it).
class RunningEngine {
public:
    RunningEngine() noexcept = default;
    ~RunningEngine() { end(); }
    RunningEngine(const RunningEngine&)            = delete;
    RunningEngine& operator=(const RunningEngine&) = delete;

    void begin() noexcept {
        if (!active_.exchange(true)) { running_engine_count().fetch_add(1); }
    }
    void end() noexcept {
        if (active_.exchange(false)) { running_engine_count().fetch_sub(1); }
    }

private:
    std::atomic<bool> active_{false};
};

// Whether another Engine of this process was up when `count_before` was read or is up now: a calibration spanning
// both readings shared the machine with it.
[[nodiscard]] inline bool overlapped_engine(int count_before) noexcept {
    return count_before > 0 || running_engine_count().load() > 0;
}

} // namespace infernix::runtime::expert_offload
