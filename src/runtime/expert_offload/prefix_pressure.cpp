#include "runtime/expert_offload/prefix_pressure.h"
#include "runtime/prefix_cache/paged_cache.h"

#include <algorithm>
#include <cstdio>
#include <mutex>

namespace infernix::runtime::paged_prefix {
namespace {
std::mutex ram_mutex;
std::function<std::uint64_t()> ram_reader;

std::function<std::uint64_t()> available_reader() {
    const std::lock_guard lock(ram_mutex);
    return ram_reader;
}
} // namespace

void testing::set_ram_available(std::function<std::uint64_t()> reader) {
    const std::lock_guard lock(ram_mutex);
    ram_reader = std::move(reader);
}

HostPressure::HostPressure(PrefixCache& cache, int device, std::uint64_t reserve, bool trim,
                           DiagnosticObserver observer)
    : cache_(cache), observer_(std::move(observer)), ram_reserve_(reserve), ram_trim_(trim),
      monitor_(reserve, device, available_reader()) {
    monitor_.set_room(cache_.host_tier_shrinkable_bytes(), cache_.host_tier_growable_bytes());
    monitor_.set_busy(trim);
}

void HostPressure::report(const char* text) const noexcept {
    if (!observer_.callback) { return; }
    try {
        observer_.callback(Diagnostic{.level = DiagnosticLevel::Info, .message = text});
    } catch (...) {}
}

// Once, at the first maintenance after the start (the Engine is ready): an automatic Host tier was sized from the
// start's plan, and the process holds more than the plan counts once it runs (its CUDA context, the driver's copy
// of its code, runtime buffers), so it gives back what keeps less than --ram-free-mib available, whole chunks, to
// leave the reserve free as auto promises. Whether a release started.
bool HostPressure::trim_host_tier(HostMemoryWorker& worker) {
    ram_trim_                     = false;
    const std::uint64_t available = monitor_.measure();
    if (available >= ram_reserve_) { return false; }
    if (cache_.begin_host_release(ram_reserve_ - available, worker) == 0) { return false; }
    ram_resize_ = RamResize{.release = true, .trim = true, .asked_at = available};
    monitor_.set_busy(true);
    return true;
}

void HostPressure::report_trim(std::uint64_t available, std::uint64_t prefix) const {
    if (prefix == 0) { return; }
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    char text[256];
    std::snprintf(text, sizeof(text),
                  "RAM after the start: %.1f GiB available, under --ram-free-mib %.1f GiB: the automatic prefix "
                  "cache gave back %.2f GiB",
                  static_cast<double>(available) / kGiB, static_cast<double>(ram_reserve_) / kGiB,
                  static_cast<double>(prefix) / kGiB);
    report(text);
}

void HostPressure::maintain(bool idle) {
    HostMemoryWorker& worker = monitor_.worker();
    if (cache_.host_resizing()) {
        const runtime::prefix_cache::HostSlabStore::Progress step = cache_.step_host_resize(worker);
        if (ram_resize_) { ram_resize_->prefix += step.released + step.grown; }
        // Landed moves wait only for the restores in flight, which this round finishes: the next step before the
        // next round.
        if (step.waiting && !idle) { monitor_.poke(); }
    }
    const bool busy = cache_.host_resizing();
    monitor_.set_busy(busy);
    if (busy) { return; }
    if (ram_resize_) {
        const RamResize done = *std::exchange(ram_resize_, std::nullopt);
        const bool more      = monitor_.resized(done.release || done.prefix == 0, cache_.host_tier_shrinkable_bytes(),
                                             cache_.host_tier_growable_bytes());
        if (done.trim) {
            report_trim(done.asked_at, done.prefix);
        } else if (done.release) {
            report_ram(true, done.asked_at, done.prefix);
        } else {
            ram_grown_ += done.prefix;
            if (!more) { report_ram(false, monitor_.available(), std::exchange(ram_grown_, 0)); }
        }
        return; // the next step, if due, at the wake resized() asked for
    }
    if (ram_trim_ && trim_host_tier(worker)) { return; }
    if (!idle && !monitor_.due()) { return; }
    const runtime::expert_offload::RamDecision decision =
        monitor_.decide(cache_.host_tier_shrinkable_bytes(), cache_.host_tier_growable_bytes());
    if (decision.grow == 0) { report_ram(false, monitor_.available(), std::exchange(ram_grown_, 0)); }
    if (decision.release == 0 && decision.grow == 0) { return; }
    // The monitor hears back (resized) after every decision, one the tier could not start included.
    const RamResize resize{.release = decision.release != 0, .asked_at = monitor_.available()};
    if (decision.release != 0) {
        (void)cache_.begin_host_release(decision.release, worker);
    } else {
        (void)cache_.begin_host_growth(std::min(decision.grow, runtime::expert_offload::RamControl::kStepBytes),
                                         worker);
    }
    ram_resize_ = resize;
    monitor_.set_busy(true);
}

void HostPressure::report_ram(bool release, std::uint64_t available, std::uint64_t prefix) const {
    if (prefix == 0) { return; }
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    char text[256];
    if (release) {
        std::snprintf(text, sizeof(text), "RAM pressure: %.1f GiB available; the prefix cache gave back %.1f GiB",
                      static_cast<double>(available) / kGiB, static_cast<double>(prefix) / kGiB);
    } else {
        std::snprintf(text, sizeof(text),
                      "RAM freed: the prefix cache took back %.1f GiB (%.1f GiB in RAM now); %.1f GiB available",
                      static_cast<double>(prefix) / kGiB, static_cast<double>(cache_.pinned_bytes()) / kGiB,
                      static_cast<double>(available) / kGiB);
    }
    report(text);
}

} // namespace infernix::runtime::paged_prefix
