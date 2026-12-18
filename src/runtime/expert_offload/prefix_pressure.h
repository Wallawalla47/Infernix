#pragma once

#include "infernix/types.h"
#include "runtime/expert_offload/ram_monitor.h"

#include <cstdint>
#include <functional>
#include <optional>
#include <utility>

namespace infernix::runtime::paged_prefix {

class PrefixCache;

// For Programs whose pinned prefix cache is their only resizable RAM
// tier. The monitor wakes the Engine. Only the Program worker changes
// the index and retires transfers. Destroy this before the cache.
class HostPressure {
public:
    HostPressure(PrefixCache& cache, int device, std::uint64_t reserve, bool trim, DiagnosticObserver observer);
    void set_waker(std::function<void()> wake) { monitor_.set_waker(std::move(wake)); }
    void maintain(bool idle);

private:
    bool trim_host_tier(HostMemoryWorker& worker);
    void report_trim(std::uint64_t available, std::uint64_t prefix) const;
    void report_ram(bool release, std::uint64_t available, std::uint64_t prefix) const;
    void report(const char* text) const noexcept;

    struct RamResize {
        bool release            = false;
        bool trim               = false;
        std::uint64_t asked_at  = 0;
        std::uint64_t prefix    = 0;
    };
    PrefixCache& cache_;
    DiagnosticObserver observer_;
    std::uint64_t ram_reserve_ = 0;
    bool ram_trim_             = false;
    std::optional<RamResize> ram_resize_;
    std::uint64_t ram_grown_ = 0;
    expert_offload::RamMonitor monitor_;
};

namespace testing {
// Supply the available RAM reader to monitors started after this
// call. An empty reader restores the system measurement.
void set_ram_available(std::function<std::uint64_t()> reader);
} // namespace testing

} // namespace infernix::runtime::paged_prefix
