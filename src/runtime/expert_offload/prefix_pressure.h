#pragma once

#include "infernix/types/diagnostics.h"
#include "runtime/expert_offload/ram_monitor.h"
#include "runtime/prefix_cache/host_slab_store.h"

#include <chrono>
#include <cstdint>
#include <functional>
#include <optional>
#include <utility>

namespace infernix::runtime::expert_offload {
class HostExpertTier;
}

namespace infernix::runtime::paged_prefix {

// The Host tier of a Program's prefix cache, whichever class the family's cache is; empty without one.
struct HostTierOps {
    std::function<std::uint64_t()> shrinkable, growable, pinned;
    std::function<bool()> resizing;
    std::function<prefix_cache::HostSlabStore::Progress(HostMemoryWorker&)> step;
    std::function<std::uint64_t(std::uint64_t, HostMemoryWorker&)> release, grow;
    [[nodiscard]] explicit operator bool() const noexcept { return static_cast<bool>(step); }

    template <class Cache>
    [[nodiscard]] static HostTierOps of(Cache* cache) {
        if (cache == nullptr) { return {}; }
        return {.shrinkable = [cache] { return cache->host_tier_shrinkable_bytes(); },
                .growable   = [cache] { return cache->host_tier_growable_bytes(); },
                .pinned     = [cache] { return cache->pinned_bytes(); },
                .resizing   = [cache] { return cache->host_resizing(); },
                .step       = [cache](HostMemoryWorker& worker) { return cache->step_host_resize(worker); },
                .release    = [cache](std::uint64_t bytes, HostMemoryWorker& worker) { return cache->begin_host_release(bytes, worker); },
                .grow       = [cache](std::uint64_t bytes, HostMemoryWorker& worker) { return cache->begin_host_growth(bytes, worker); }};
    }
};

// An SSD expert tier that shares the RAM with the prefix cache. The
// Program says when the tier's preconditions for a resize hold.
struct ExpertPressure {
    expert_offload::HostExpertTier* tier = nullptr;
    std::function<bool()> closed;                // no round or binding open: a landed growth may be linked
    std::function<bool()> quiet;                 // and no expert copy under way: the tier may shrink or refill
    std::function<void()> synchronize;           // waits for every kernel that may read a slot
    std::function<bool(std::uint32_t)> resident; // the key has a VRAM copy: a refill skips it
};

// Resizes a Program's pinned RAM tiers under OS memory pressure: its
// prefix cache (empty without one) and its SSD expert tier (if any). The
// prefix cache gives memory back first and the experts take it back
// first. The monitor wakes the Engine. Only the Program worker changes
// the tiers and retires transfers. Destroy this before both.
class HostPressure {
public:
    HostPressure(HostTierOps cache, int device, std::uint64_t reserve, bool trim, DiagnosticObserver observer,
                 ExpertPressure experts = {});
    void set_waker(std::function<void()> wake) { monitor_.set_waker(std::move(wake)); }
    void maintain(bool idle);

private:
    bool trim_host_tier(HostMemoryWorker& worker);
    void report_trim(std::uint64_t available, std::uint64_t prefix) const;
    void report_ram(bool release, std::uint64_t available, std::uint64_t prefix, std::uint64_t experts) const;
    std::uint64_t shrinkable() const;
    std::uint64_t growable() const;
    bool resizing() const;
    void report(const char* text) const noexcept;

    struct RamResize {
        bool shrinking_experts = false;
        bool release            = false;
        bool trim               = false;
        std::uint64_t asked_at  = 0;
        std::uint64_t prefix    = 0;
        std::uint64_t experts   = 0;
    };
    HostTierOps cache_;
    ExpertPressure experts_;
    DiagnosticObserver observer_;
    std::uint64_t ram_reserve_ = 0;
    bool ram_trim_             = false;
    std::optional<RamResize> ram_resize_;
    std::uint64_t ram_grown_prefix_ = 0, ram_grown_experts_ = 0;
    // While requests run, the earliest time the next retired expert
    // chunk may be page-locked again (it holds the driver).
    std::chrono::steady_clock::time_point next_chunk_growth_{};
    expert_offload::RamMonitor monitor_;
};

namespace testing {
// Supply the available RAM reader to monitors started after this
// call. An empty reader restores the system measurement.
void set_ram_available(std::function<std::uint64_t()> reader);
} // namespace testing

} // namespace infernix::runtime::paged_prefix
