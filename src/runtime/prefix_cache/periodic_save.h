#pragma once

#include "runtime/prefix_cache/prefix_index.h"
#include "runtime/prefix_cache/ssd_tier.h"

#include <cstdint>

namespace infernix::runtime::prefix_cache {

// What the families' periodic prefix cache save asks before it writes (hybrid-prefix-cache-spec §5.5, §7.8).

// Whether the file is behind the cache: a Host write since the last save or load (`host_write_bytes` against
// `saved_writes`, which a failed withdrawal sets to ~0), or with a kept SSD tier a write-back that landed since
// the manifest was last committed (SsdTier::manifest_dirty). Raw SSD bytes are not asked.
[[nodiscard]] inline bool periodic_save_due(std::uint64_t host_write_bytes, std::uint64_t saved_writes,
                                            const SsdTier* ssd) noexcept {
    return host_write_bytes != saved_writes || (ssd != nullptr && ssd->manifest_dirty());
}

// A failed request's withdrawal, its captures landed: what only an SSD transfer still pins goes too, once the tier's jobs
// have landed. Left for a later release, those entries stayed matchable, and the client's resend resumed from the state
// being withdrawn. What another lane pins stays in `withdrawal`. Returns the entries removed. `ssd` may be null.
[[nodiscard]] inline std::uint32_t withdraw_failed(PrefixCacheIndex& index, SsdTier* ssd, Withdrawal& withdrawal) {
    std::uint32_t removed = index.withdraw(withdrawal);
    if (!withdrawal.empty() && ssd != nullptr && ssd->busy()) {
        ssd->drain(index);
        removed += index.withdraw(withdrawal);
    }
    return removed;
}

// Makes the cache ready to be read by a save: every SSD transfer lands first (a write-back holds its entry's
// pin until then, and a withdrawal leaves a pinned entry pending), then the withdrawal is retried once with
// those pins gone. False: an entry is still pending, pinned by a live lane, so the cache must not be written
// (the failed sequence's entry would reach the file); the caller leaves the cache dirty and saves after the lane
// releases it. `ssd` may be null.
[[nodiscard]] inline bool settle_for_save(PrefixCacheIndex& index, SsdTier* ssd, Withdrawal& withdrawal) {
    if (ssd != nullptr) { ssd->drain(index); }
    if (!withdrawal.empty()) { (void)index.withdraw(withdrawal); }
    return withdrawal.empty();
}

} // namespace infernix::runtime::prefix_cache
