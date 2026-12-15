#pragma once

// The page arithmetic of an Inkling 2 binding's capacity judgement (ProgramImpl::start_binding), pure so it can be
// checked without a device.

#include <cstdint>

namespace infernix::models::inkling2::detail {

// A binding's lane pages in the pool: `through` the pages that positions [0, end) need (the whole row, the matched
// path's `path` blocks included), `host_only` of the path's blocks held on the Host only.
struct BindingPages {
    std::uint32_t through   = 0;
    std::uint32_t path      = 0;
    std::uint32_t host_only = 0;

    // The lane's pages past the path's blocks, which it maps from the cache.
    [[nodiscard]] constexpr std::uint32_t own() const noexcept { return through > path ? through - path : 0U; }
    // The pages the binding allocates now: its own and a restored block's each.
    [[nodiscard]] constexpr std::uint32_t need() const noexcept { return own() + host_only; }
    // The pages the binding holds once bound, each counted once: what it allocates, the path blocks already
    // resident in the pool, and the pages the pool keeps for good (the scratch page; a tree option's shadow pages).
    [[nodiscard]] constexpr std::uint64_t footprint(std::uint32_t reserved) const noexcept {
        return std::uint64_t{need()} + (path > host_only ? path - host_only : 0U) + reserved;
    }
    // Whether the binding fits a pool of `capacity` pages with no other lane resident. A shortage now (the pages
    // other lanes hold) is not this: the binding waits for their progress.
    [[nodiscard]] constexpr bool fits_alone(std::uint32_t reserved, std::uint32_t capacity) const noexcept {
        return footprint(reserved) <= capacity;
    }
};

} // namespace infernix::models::inkling2::detail
