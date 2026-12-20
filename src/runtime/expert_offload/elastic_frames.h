#pragma once

// The elastic expert frame pool (Flash-Next design §19.3.7, "VRAM monitor"): a monitor thread reads
// the device's video memory, VramControl turns each reading into a frame target, and the engine
// thread resizes the residency to it at a boundary. Any Program that drives an ExpertResidency can
// own one. Without start() (no monitor) the pool keeps its size, but another pool can still take
// frames and give them back.

#include "core/vram_budget.h"
#include "infernix/types.h"
#include "runtime/expert_offload/expert_residency.h"
#include "runtime/expert_offload/memory_plan.h"
#include "runtime/expert_offload/vram_monitor.h"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>

namespace infernix::runtime::expert_offload {

class ElasticFrames {
public:
    using Diagnostic = std::function<void(const std::string&, DiagnosticLevel)>;

    // `residency` and `vram` outlive this object.
    ElasticFrames(ExpertResidency& residency, VramBudgetSource& vram, Diagnostic diagnostic)
        : residency_(residency), vram_(vram), diagnostic_(std::move(diagnostic)) {}
    ElasticFrames(const ElasticFrames&)            = delete;
    ElasticFrames& operator=(const ElasticFrames&) = delete;

    // What the startup sizing kept free: the bound of every grow until start().
    void set_startup_limit(GrowthLimit limit) noexcept { startup_limit_ = limit; }
    // Starts the monitor over the frames as sized now. `demand` is that sizing's. A pressure shrink keeps at least
    // `floor_frames` (frames another use must always be able to borrow; 0: none).
    void start(const VramDemand& demand, int device, double grow_delay_seconds, std::uint32_t floor_frames = 0);

    // At a boundary (nothing in flight): resizes the frames to the control law's target. `idle`: no
    // request is active.
    void apply(cudaStream_t compute, bool idle);
    // What a grow of the frames must still leave (growth_room): the control law's bound now, else the startup limit.
    [[nodiscard]] GrowthLimit growth_limit() const;
    // Frames the sizing would give the cache now beyond its current count (memory the other pool may
    // take first).
    [[nodiscard]] std::uint32_t spare() const;
    // Device memory moves between the frames and another elastic pool (a Program's KV): take()
    // shrinks the frames by `bytes` (false: a lease holds them or the frames do not cover it), give()
    // grows them by `bytes`; both account the other pool to the control law.
    [[nodiscard]] bool take(std::uint64_t bytes, cudaStream_t compute);
    void give(std::uint64_t bytes, cudaStream_t compute);

    void set_waker(std::function<void()> waker);
    // A Program-side condition the monitor thread also wakes the idle engine for; cheap and thread-safe.
    void set_due(std::function<bool()> due);
    [[nodiscard]] std::uint32_t startup_frames() const noexcept { return startup_frames_; }
    [[nodiscard]] std::uint32_t frames() const noexcept { return residency_.frames(); }

private:
    using Clock = std::chrono::steady_clock;

    void on_snapshot(const VramSnapshot& snapshot);
    [[nodiscard]] double seconds() const { return std::chrono::duration<double>(Clock::now() - epoch_).count(); }
    // The law's decision with the floor applied.
    [[nodiscard]] VramControl::Decision decide(const VramSnapshot& snapshot, bool idle);
    void note_pool() noexcept {
        frames_now_ = residency_.frames();
        pool_now_   = residency_.pool_bytes();
    }
    void report(const std::string& text, DiagnosticLevel level) const {
        if (diagnostic_) { diagnostic_(text, level); }
    }

    ExpertResidency& residency_;
    VramBudgetSource& vram_;
    Diagnostic diagnostic_;
    GrowthLimit startup_limit_{};
    std::optional<std::uint64_t> headroom_; // the requested one
    std::uint32_t floor_frames_ = 0;
    std::optional<VramControl> control_;
    std::function<void()> waker_;
    std::function<bool()> due_; // guarded by mutex_, as waker_
    mutable std::mutex mutex_;
    std::uint32_t frames_now_ = 0, startup_frames_ = 0;
    std::uint64_t pool_now_ = 0;
    Clock::time_point epoch_{};
    bool pressure_warned_ = false, low_frames_warned_ = false;
    // Last: its thread calls on_snapshot, so it stops before anything above goes.
    std::unique_ptr<VramMonitor> monitor_;
};

} // namespace infernix::runtime::expert_offload
