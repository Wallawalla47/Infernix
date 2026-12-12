// The VRAM monitor (design §19.3.7): ProgramImpl's members declared in program_impl.h.

#include "models/qwen4/program/program_impl.h"

namespace infernix::models::qwen4::detail {

void ProgramImpl::start_vram_monitor(const VramDemand& demand) {
    if (!options_.vram_monitor) { return; }
    const VramSnapshot now = vram_->query();
    if (residency_->elastic()) {
        control_.emplace(demand, ExpertResidency::kChunkBytes, now.local_usage, residency_->pool_bytes(),
                         options_.vram_grow_delay_seconds);
        control_->set_frame_sizing([this](std::uint32_t frames) { return residency_->bytes_for_frames(frames); });
    }
    frames_now_     = residency_->frames();
    pool_now_       = residency_->pool_bytes();
    startup_frames_ = frames_now_;
    vram_epoch_     = Clock::now();
    monitor_ = std::make_unique<VramMonitor>(device_.device, *vram_,
                                             [this](const VramSnapshot& snapshot) { on_vram_snapshot(snapshot); });
}

void ProgramImpl::on_vram_snapshot(const VramSnapshot& snapshot) {
    const std::lock_guard<std::mutex> lock(vram_mutex_);
    if (kv_idle_due() && waker_) { waker_(); }
    if (control_) {
        const auto d = control_->decide(snapshot, pool_now_, frames_now_, vram_seconds(), true);
        if ((d.shrink || d.grow) && waker_) { waker_(); }
        return;
    }
    const std::uint64_t headroom = display_headroom(snapshot.display, false, options_.vram_headroom);
    const bool pressure = snapshot.device_free < headroom / 2 ||
                          (snapshot.has_budget && snapshot.local_usage > snapshot.local_budget);
    if (pressure && !pressure_warned_) {
        const std::uint64_t short_by = headroom > snapshot.device_free ? headroom - snapshot.device_free : 0;
        diagnostic("free VRAM is " + std::to_string(snapshot.device_free >> 20) + " MiB, below the " +
                   std::to_string(headroom >> 20) + " MiB headroom by " + std::to_string(short_by >> 20) +
                   " MiB; the expert cache cannot shrink on this system, so Infernix memory may move to system "
                   "memory and slow down. Raise --vram-headroom-mib to " +
                   std::to_string((headroom + short_by + (256ULL << 20)) >> 20), DiagnosticLevel::Warning);
    }
    pressure_warned_ = pressure;
}

} // namespace infernix::models::qwen4::detail
