// RAM pressure (Program::start_ram_resize, runtime::expert_offload::RamMonitor): ProgramImpl's members declared in program_impl.h.

#include "models/qwen4/program/program_impl.h"

namespace infernix::models::qwen4::detail {

void ProgramImpl::maintain_ram(bool idle) {
    if (!ram_) { return; }
    HostMemoryWorker& worker = ram_->worker();
    if (prefix_ && prefix_->host_resizing()) {
        const auto step = prefix_->step_host_resize(worker);
        if (ram_resize_) { ram_resize_->prefix += step.released + step.grown; }
        // Landed moves wait only for the restores in flight, which this round finishes: the next step before the
        // next round, not at the monitor's next wake.
        if (step.waiting && !idle) { ram_->poke(); }
    }
    if (tier_ && tier_->growth_landed()) {
        if (HostExpertTier* tier = closed_expert_tier()) {
            const std::uint64_t linked = tier->link_growth();
            if (ram_resize_) { ram_resize_->experts += linked; }
        }
    }
    if (idle && tier_ && tier_->room_unfilled() && !tier_->growth_pending()) {
        if (HostExpertTier* tier = quiet_expert_tier()) {
            const std::int32_t* frames = residency_->host_table();
            // One piece a maintenance (the best-ranked keys first): the reads wait on this thread, and the whole
            // room at once held the Engine from a request that arrived meanwhile. More is asked for at once.
            (void)tier->fill_room([frames](std::uint32_t key) { return frames[key] >= 0; }, kRoomFillPieceBytes);
            if (tier->room_unfilled()) { ram_->poke(); }
        }
    }
    // A resize lasts until its memory work has run: a release until the worker has given the memory back, so the
    // next reading counts it and no second release starts on a stale one.
    const bool busy = (prefix_ && prefix_->host_resizing()) ||
                      (tier_ && (tier_->growth_pending() || tier_->releasing()));
    ram_->set_busy(busy);
    if (busy) { return; }
    if (ram_resize_) {
        const RamResize done = *std::exchange(ram_resize_, std::nullopt);
        const bool took      = done.prefix + done.experts != 0;
        const bool more      = ram_->resized(done.release || !took, ram_shrinkable(), ram_growable());
        if (done.trim) {
            report_trim(done.asked_at, done.prefix);
        } else if (done.release) {
            report_ram(true, done.asked_at, done.prefix, done.experts);
        } else {
            ram_grown_prefix_ += done.prefix;
            ram_grown_experts_ += done.experts;
            if (!more) {
                report_ram(false, ram_->available(), std::exchange(ram_grown_prefix_, 0),
                           std::exchange(ram_grown_experts_, 0));
            }
        }
        return; // the next piece, if due, at the wake resized() asked for
    }
    if (ram_trim_ && trim_host_tier(worker)) { return; }
    if (!idle && !ram_->due()) { return; }
    const runtime::expert_offload::RamDecision decision = ram_->decide(ram_shrinkable(), ram_growable());
    if (decision.grow == 0) {
        report_ram(false, ram_->available(), std::exchange(ram_grown_prefix_, 0), std::exchange(ram_grown_experts_, 0));
    }
    if (decision.release == 0 && decision.grow == 0) { return; }
    RamResize resize{.release = decision.release != 0, .asked_at = ram_->available()};
    if (decision.release != 0) {
        const std::uint64_t aim = prefix_ ? prefix_->begin_host_release(decision.release, worker) : 0U;
        if (aim < decision.release) {
            if (HostExpertTier* tier = quiet_expert_tier()) {
                device_.synchronize();
                resize.experts = tier->shrink(decision.release - aim, worker);
            }
        }
    } else {
        // While requests run a retired expert chunk comes back at most every kChunkGrowthSpacing: page-locking it
        // holds the driver (cudaHostAlloc, about 0.1 s per GiB), so a round waits for one chunk at a time, not
        // several in a row; nothing else grows meanwhile, so the RAM stays for it.
        if (!idle && tier_ && tier_->retired_chunk_bytes() != 0 && Clock::now() < ram_next_chunk_growth_) { return; }
        const std::uint64_t piece =
            std::min(decision.grow, std::max(runtime::expert_offload::RamControl::kStepBytes,
                                             tier_ ? tier_->largest_chunk_bytes() : std::uint64_t{0}));
        const std::uint64_t experts = tier_ ? tier_->begin_growth(piece, worker) : 0U;
        if (!idle && tier_ && tier_->growth_pins_chunks()) { ram_next_chunk_growth_ = Clock::now() + kChunkGrowthSpacing; }
        if (prefix_ && experts < piece) { (void)prefix_->begin_host_growth(piece - experts, worker); }
    }
    ram_resize_ = resize;
    ram_->set_busy(true);
}

void ProgramImpl::report_trim(std::uint64_t available, std::uint64_t prefix) {
    if (prefix == 0) { return; }
    const double gib = 1024.0 * 1024.0 * 1024.0;
    char text[256];
    std::snprintf(text, sizeof(text),
                  "RAM after the start: %.1f GiB available, under --ram-free-mib %.1f GiB: the automatic prefix "
                  "cache gave back %.2f GiB",
                  static_cast<double>(available) / gib, static_cast<double>(ram_reserve_) / gib,
                  static_cast<double>(prefix) / gib);
    diagnostic(text, DiagnosticLevel::Info);
}

void ProgramImpl::report_ram(bool release, std::uint64_t available, std::uint64_t prefix, std::uint64_t experts) {
    if (prefix + experts == 0) { return; }
    const double gib   = 1024.0 * 1024.0 * 1024.0;
    const double total = static_cast<double>(prefix + experts) / gib, in_prefix = static_cast<double>(prefix) / gib,
                 in_experts = static_cast<double>(experts) / gib, left = static_cast<double>(available) / gib;
    char text[256];
    if (release) {
        std::snprintf(text, sizeof(text),
                      "RAM pressure: %.1f GiB available; gave back %.1f GiB (prefix cache %.1f, experts %.1f)", left,
                      total, in_prefix, in_experts);
    } else {
        std::snprintf(text, sizeof(text),
                      "RAM free: took %.1f GiB (prefix cache %.1f, experts %.1f); %.1f GiB available",
                      total, in_prefix, in_experts, left);
    }
    diagnostic(text, DiagnosticLevel::Info);
}

std::pair<expert_cache::ExpertStateLoad, ProgramImpl::SeedSource> ProgramImpl::startup_expert_state(bool report) {
    const auto keys = c_.stored_layers() * c_.moe.experts;
    expert_cache::ExpertStateLoad load;
    SeedSource source = SeedSource::None;
    if (options_.expert_cache) {
        if (!options_.expert_state.empty()) {
            load = expert_cache::load_expert_state(options_.expert_state, options_.expert_state_identity, keys);
        }
        if (load.state) {
            source = SeedSource::Saved;
        } else if (options_.expert_seed && calibrated_order() != nullptr) {
            if (report && !options_.expert_state.empty()) {
                diagnostic("expert cache: no saved state used: " + load.message, DiagnosticLevel::Debug);
            }
            load.state = *calibrated_order();
            source     = SeedSource::Calibrated;
        }
    }
    return {std::move(load), source};
}

} // namespace infernix::models::qwen4::detail
