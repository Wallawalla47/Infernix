#pragma once

// The elastic expert frame pool (Flash-Next design §19.3.7, "VRAM monitor"): a monitor thread reads
// the device's video memory, VramControl turns each reading into a frame target, and the engine
// thread resizes the residency to it at a boundary. Any Program that drives an ExpertResidency can
// own one. Without start() (no monitor) the pool keeps its size, but another pool can still take
// frames and give them back.

#include "core/vram_budget.h"
#include "infernix/types/diagnostics.h"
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
    // Starts the monitor over the frames as sized now. `demand` is that sizing's. A pressure shrink and fund() keep at
    // least `floor_frames` (frames another use must always be able to borrow; 0: none).
    void start(const VramDemand& demand, int device, double grow_delay_seconds, std::uint32_t floor_frames = 0);

    // At a boundary (nothing in flight): resizes the frames to the control law's target. `idle`: no
    // request is active.
    void apply(cudaStream_t compute, bool idle);
    // What a grow of the frames must still leave (growth_room): the control law's bound now, else the startup limit.
    [[nodiscard]] GrowthLimit growth_limit() const;
    // Device memory moves between the frames and another elastic pool (a Program's KV), under the control law's lock and
    // counted as that pool's from then on.
    //
    // fund: `map` maps `bytes` more of the other pool (`mapped` reads its bytes). Memory the sizing would give the
    // frames anyway is taken as free first, and the frames give the rest, in bytes their pools unmap. The device may
    // refuse a chunk in memory it reports free (Windows, at 85 MiB free with nothing running): the frames then give all
    // of it and `map` runs again. False when a lease holds the frames or those above the floor cannot cover it: what `map` had mapped
    // stays with the other pool and the frames get the rest back. `refused` hears why, with the figures, and whether
    // the growth goes on.
    using Refused = std::function<void(const char* why, const std::string& detail, bool retry)>;
    [[nodiscard]] bool fund(std::uint64_t bytes, const std::function<bool()>& map,
                            const std::function<std::uint64_t()>& mapped, cudaStream_t compute, const Refused& refused);
    // reclaim: `release` unmaps memory of the other pool and returns its bytes; the frames grow into them.
    void reclaim(const std::function<std::uint64_t()>& release, cudaStream_t compute);

    // After ExpertResidency::rebuild: what the control law takes for the frames is what they are now.
    void resync() noexcept {
        const std::lock_guard<std::mutex> lock(mutex_);
        note_pool();
    }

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

namespace testing {
// The next ElasticFrames::fund reads `bytes` more spare memory than there is, and the device refuses the chunk mapped
// there (2026-11-28: an idle Engine refused a request that fit); 0: off. take_phantom_spare is fund's: it reads and
// clears the request. funding_retries counts the growths that went on from the frames after a refused chunk.
void set_phantom_spare(std::uint64_t bytes) noexcept;
[[nodiscard]] std::uint64_t take_phantom_spare() noexcept;
[[nodiscard]] std::uint64_t funding_retries() noexcept;
} // namespace testing

} // namespace infernix::runtime::expert_offload
