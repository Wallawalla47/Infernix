#include "models/inkling2/program/program_impl.h"

namespace infernix::models::inkling2::detail {

void ProgramImpl::maintain_ram(bool idle) {
    if (!ram_ || !prefix_) { return; }
    HostMemoryWorker& worker = ram_->worker();
    if (prefix_->host_resizing()) {
        const runtime::prefix_cache::HostSlabStore::Progress step = prefix_->step_host_resize(worker);
        if (ram_resize_) { ram_resize_->prefix += step.released + step.grown; }
        // Landed moves wait only for the restores in flight, which this round finishes: the next step before the
        // next round.
        if (step.waiting && !idle) { ram_->poke(); }
    }
    const bool busy = prefix_->host_resizing();
    ram_->set_busy(busy);
    if (busy) { return; }
    if (ram_resize_) {
        const RamResize done = *std::exchange(ram_resize_, std::nullopt);
        const bool more      = ram_->resized(done.release || done.prefix == 0, prefix_->host_tier_shrinkable_bytes(),
                                             prefix_->host_tier_growable_bytes());
        if (done.trim) {
            report_trim(done.asked_at, done.prefix);
        } else if (done.release) {
            report_ram(true, done.asked_at, done.prefix);
        } else {
            ram_grown_ += done.prefix;
            if (!more) { report_ram(false, ram_->available(), std::exchange(ram_grown_, 0)); }
        }
        return; // the next step, if due, at the wake resized() asked for
    }
    if (ram_trim_ && trim_host_tier(worker)) { return; }
    if (!idle && !ram_->due()) { return; }
    const runtime::expert_offload::RamDecision decision =
        ram_->decide(prefix_->host_tier_shrinkable_bytes(), prefix_->host_tier_growable_bytes());
    if (decision.grow == 0) { report_ram(false, ram_->available(), std::exchange(ram_grown_, 0)); }
    if (decision.release == 0 && decision.grow == 0) { return; }
    // The monitor hears back (resized) after every decision, one the tier could not start included.
    const RamResize resize{.release = decision.release != 0, .asked_at = ram_->available()};
    if (decision.release != 0) {
        (void)prefix_->begin_host_release(decision.release, worker);
    } else {
        (void)prefix_->begin_host_growth(std::min(decision.grow, runtime::expert_offload::RamControl::kStepBytes),
                                         worker);
    }
    ram_resize_ = resize;
    ram_->set_busy(true);
}

void ProgramImpl::report_ram(bool release, std::uint64_t available, std::uint64_t prefix) const {
    if (prefix == 0) { return; }
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    char text[256];
    if (release) {
        std::snprintf(text, sizeof(text), "RAM pressure: %.1f GiB available; the prefix cache gave back %.1f GiB",
                      static_cast<double>(available) / kGiB, static_cast<double>(prefix) / kGiB);
    } else {
        std::snprintf(text, sizeof(text),
                      "RAM freed: the prefix cache took back %.1f GiB (%.1f GiB in RAM now); %.1f GiB available",
                      static_cast<double>(prefix) / kGiB, static_cast<double>(prefix_->pinned_bytes()) / kGiB,
                      static_cast<double>(available) / kGiB);
    }
    report(DiagnosticLevel::Info, text);
}

} // namespace infernix::models::inkling2::detail
