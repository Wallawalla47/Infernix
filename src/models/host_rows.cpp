#include "models/host_rows.h"

#include "core/page_lock_limit.h"

#include <algorithm>
#include <cstdint>

namespace infernix::models {

HostRows::HostRows(std::size_t bytes) : bytes_(bytes) {
    try {
        // Asked for by itself: a buffer below kPageLockCheckedBytes is otherwise locked unchecked, and a request may hold many.
        const PageLockHold room = reserve_page_lock(std::max<std::uint64_t>(bytes, kPageLockCheckedBytes), "page-locking a picture's rows");
        locked_.emplace(bytes);
    } catch (const PageLockRefused&) {
        pageable_ = std::make_unique_for_overwrite<std::byte[]>(bytes);
    }
}

} // namespace infernix::models
