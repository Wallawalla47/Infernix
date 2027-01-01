#include "models/host_rows.h"

#include "core/page_lock_limit.h"

namespace infernix::models {

HostRows::HostRows(std::size_t bytes) : bytes_(bytes) {
    try {
        // PinnedHostBuffer reserves large allocations itself. Give smaller
        // pictures a minimum reservation too, since a request can hold many.
        const auto room = bytes < kPageLockCheckedBytes
                              ? reserve_page_lock(kPageLockCheckedBytes, "page-locking a picture's rows")
                              : PageLockHold{};
        locked_.emplace(bytes);
    } catch (const PageLockRefused&) {
        pageable_ = std::make_unique_for_overwrite<std::byte[]>(bytes);
    }
}

} // namespace infernix::models
