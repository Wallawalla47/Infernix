#include "runtime/expert_offload/elastic_frames.h"

#include <algorithm>

namespace infernix::runtime::expert_offload {

void ElasticFrames::start(const VramDemand& demand, int device, double grow_delay_seconds, std::uint32_t floor_frames) {
    headroom_              = demand.headroom;
    floor_frames_          = std::min(floor_frames, residency_.frames());
    const VramSnapshot now = vram_.query();
    if (residency_.elastic()) {
        control_.emplace(demand, ExpertResidency::kChunkBytes, now.local_usage, residency_.pool_bytes(), grow_delay_seconds);
        control_->set_frame_sizing([this](std::uint32_t frames) { return residency_.bytes_for_frames(frames); });
    }
    note_pool();
    startup_frames_ = frames_now_;
    epoch_          = Clock::now();
    monitor_ = std::make_unique<VramMonitor>(device, vram_, [this](const VramSnapshot& s) { on_snapshot(s); });
}

VramControl::Decision ElasticFrames::decide(const VramSnapshot& snapshot, bool idle) {
    auto d = control_->decide(snapshot, pool_now_, frames_now_, seconds(), idle);
    if (d.shrink && d.frames < floor_frames_) {
        d.frames = floor_frames_;
        d.shrink = frames_now_ > floor_frames_;
    }
    return d;
}

// The monitor thread: wakes an idle engine when the cache should resize; without an elastic pool,
// warns once per pressure episode that nothing absorbs it.
void ElasticFrames::on_snapshot(const VramSnapshot& snapshot) {
    const std::lock_guard<std::mutex> lock(mutex_);
    if (due_ && waker_ && due_()) { waker_(); }
    if (control_) {
        const auto d = decide(snapshot, true);
        if ((d.shrink || d.grow) && waker_) { waker_(); }
        return;
    }
    const std::uint64_t headroom = display_headroom(snapshot.display, false, headroom_);
    const bool pressure =
        snapshot.device_free < headroom / 2 || (snapshot.has_budget && snapshot.local_usage > snapshot.local_budget);
    if (pressure && !pressure_warned_) {
        const std::uint64_t short_by = headroom > snapshot.device_free ? headroom - snapshot.device_free : 0;
        report("free VRAM is " + std::to_string(snapshot.device_free >> 20) + " MiB, below the " +
                   std::to_string(headroom >> 20) + " MiB headroom by " + std::to_string(short_by >> 20) +
                   " MiB; the expert cache cannot shrink on this system, so Infernix memory may move to system "
                   "memory and slow down. Raise --vram-headroom-mib to " +
                   std::to_string((headroom + short_by + (256ULL << 20)) >> 20),
               DiagnosticLevel::Warning);
    }
    pressure_warned_ = pressure;
}

void ElasticFrames::set_waker(std::function<void()> waker) {
    const std::lock_guard<std::mutex> lock(mutex_);
    waker_ = std::move(waker);
}

void ElasticFrames::set_due(std::function<bool()> due) {
    const std::lock_guard<std::mutex> lock(mutex_);
    due_ = std::move(due);
}

void ElasticFrames::apply(cudaStream_t compute, bool idle) {
    if (!control_) { return; }
    const std::lock_guard<std::mutex> lock(mutex_);
    const VramSnapshot reading = monitor_->latest();
    const auto d               = decide(reading, idle);
    if (!d.grow && !d.shrink) { return; } // a grow may keep the count: an uneven pool evened at more bytes
    const std::uint32_t before = frames_now_;
    const auto resized         = residency_.resize(d.frames, compute, vram_, growth_limit());
    if (resized.spilled != 0) { control_->note_spill(reading, pool_now_); }
    frames_now_              = resized.frames;
    pool_now_                = residency_.pool_bytes();
    const VramSnapshot after = monitor_->refresh();
    report(std::string(d.shrink ? "free VRAM fell to " : "free VRAM rose to ") + std::to_string(after.device_free >> 20) +
               " MiB: expert cache " + std::to_string(before) + " -> " + std::to_string(frames_now_) + " frames" +
               (resized.spilled != 0 ? " (a chunk placed in system memory was given back)"
                : resized.short_of_room ? " (free memory went while it grew)" : ""),
           DiagnosticLevel::Info);
    if (resized.spilled != 0) {
        report("expert frames: the chunk read as placed in system memory: " + resized.spill_readings, DiagnosticLevel::Debug);
    }
    if (d.shrink && frames_now_ * 4 < startup_frames_ && !low_frames_warned_) {
        report("another program holds VRAM: the expert cache is down to " + std::to_string(frames_now_) + " of " +
                   std::to_string(startup_frames_) + " frames, so decode is slower until that memory is released",
               DiagnosticLevel::Warning);
        low_frames_warned_ = true;
    }
    if (frames_now_ * 4 >= startup_frames_) { low_frames_warned_ = false; }
}

GrowthLimit ElasticFrames::growth_limit() const {
    if (control_) { return control_->growth_limit(vram_.query(), residency_.pool_bytes()); }
    return startup_limit_;
}

std::uint32_t ElasticFrames::spare() const {
    if (!control_) { return 0; }
    const std::lock_guard<std::mutex> lock(mutex_);
    const std::uint32_t frames = residency_.frames();
    return std::max<std::uint32_t>(control_->target(vram_.query(), pool_now_), frames) - frames;
}

bool ElasticFrames::take(std::uint64_t bytes, cudaStream_t compute) {
    const std::uint64_t stride = residency_.frame_bytes();
    const std::uint32_t frames = residency_.frames();
    const std::uint32_t extra  = spare();
    const std::lock_guard<std::mutex> lock(mutex_);
    // Memory the sizing would give the frames anyway comes first; the rest is taken from the frames, in bytes the
    // pools actually unmap (ExpertResidency::shrink_bytes: after a grow that stopped part way the pools are uneven,
    // and frames at the average frame freed less, or nothing).
    const std::uint64_t spare_bytes = static_cast<std::uint64_t>(extra) * stride;
    const std::uint64_t want        = bytes > spare_bytes ? bytes - spare_bytes : 0;
    if (want > residency_.pool_bytes()) { return false; }
    if (want != 0) {
        const auto shrunk = residency_.shrink_bytes(want, compute, vram_);
        if (shrunk.lent) { return false; } // a lease holds the frames
        if (shrunk.freed < want) {
            // They gave all they could: back to their size, as the refusal leaves the KV pool's.
            (void)residency_.resize(frames, compute, vram_, growth_limit());
            note_pool();
            return false;
        }
    }
    if (control_) { control_->account_fixed(static_cast<std::int64_t>(bytes)); }
    note_pool();
    return true;
}

void ElasticFrames::give(std::uint64_t bytes, cudaStream_t compute) {
    const std::lock_guard<std::mutex> lock(mutex_);
    const std::uint32_t frames = residency_.frames();
    // The release first, then the grow into it: growth_limit read before the rebase took the freed bytes for
    // reserve already given back (RX-1363, as Qwen4's shrink_kv).
    if (control_) { control_->account_fixed(-static_cast<std::int64_t>(bytes)); }
    (void)residency_.resize(frames + static_cast<std::uint32_t>(bytes / residency_.frame_bytes()), compute, vram_,
                            growth_limit());
    note_pool();
}

} // namespace infernix::runtime::expert_offload
