#pragma once

// A lane's use of the shared paged prefix cache (paged_cache.h), for Programs whose cache block is one page of their KV pool
// and whose snapshot is one lane image: a request's source chosen and bound, blocks and snapshots published while its prompt
// runs, and the lane's release. Each Program keeps what differs: its image, its cost figures, which positions a request may
// resume at (gates, media, a drafter's rows), where its snapshots fall and how its execution table is written.
//
// Host work, at most once a binding, a prompt call, a pause or a reply's end: no decode round comes here.

#include "core/paged_kv_cache.h"
#include "infernix/types/basic.h"
#include "infernix/types/generation.h"
#include "infernix/types/options.h"
#include "runtime/prefix_cache/cache_ledger.h"
#include "runtime/prefix_cache/paged_cache.h"
#include "runtime/prefix_cache/prefix_holds.h"
#include "runtime/prefix_cache/prefix_index.h"
#include "runtime/prefix_cache/queue_holds.h"
#include "runtime/prefix_cache/sibling_wait.h"
#include "runtime/prefix_cache/ssd_stats.h"
#include "runtime/prefix_cache/tap_planner.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace infernix::runtime::paged_prefix {

// The cache's telemetry in the shared resource manager's terms (HybridResourceManager::populate_runtime_stats).
struct CacheStats {
    std::uint64_t nodes = 0, snapshots = 0, device_resident_blocks = 0, device_evictable_blocks = 0;
    std::uint64_t host_slabs = 0, host_free_slabs = 0, host_slab_bytes = 0; // slabs in service now: a resize moves the first
    std::uint64_t snapshot_hits = 0, reused_tokens = 0;
    std::uint64_t blocks_inserted = 0, blocks_reattached = 0, blocks_duplicate = 0;
    std::uint64_t taps_created = 0, taps_skipped = 0, endpoints_created = 0;
    std::uint64_t host_image_writes = 0, host_block_writes = 0, host_image_restores = 0, host_block_restores = 0;
    std::uint64_t prefetched_blocks = 0, host_write_bytes = 0, host_restore_bytes = 0;
    std::uint64_t evicted_blocks = 0, host_snapshot_evictions = 0, host_dead_reclaims = 0, unbacked_node_losses = 0;
    std::uint64_t held_snapshots = 0, held_device_evictions = 0, held_snapshot_losses = 0, held_host_refusals = 0;
    std::uint64_t host_move_refusals = 0, tool_call_holds = 0;
    prefix_cache::SsdTierStats ssd;
};
[[nodiscard]] CacheStats cache_stats(const PrefixCache& cache);

// The part of a cache's configuration that comes from the user's options. The caller adds its cost figures.
[[nodiscard]] PrefixCacheConfig lane_cache_config(const ContextCacheOptions& options, std::string_view model_name,
                                                  std::array<char, 8> file_magic, std::uint32_t kv_pages);

// ---- a request's source

// A cached prefix a binding can start from: its snapshot and the snapshot's block path.
struct PrefixQuote {
    prefix_cache::SnapshotRef snapshot;
    std::vector<prefix_cache::NodeRef> path;
};
struct SourceCandidate {
    std::uint32_t reused_tokens       = 0;
    PrefixReusePath reuse_path        = PrefixReusePath::Root;
    std::uint32_t cached_block_tokens = 0; // the prompt's prefix held as cached blocks, reusable or not
    std::uint32_t branch_tokens       = 0; // the same where it ends well past the source and the Host store would take a snapshot there
    std::shared_ptr<const PrefixQuote> quote;
};

// The sources of a request that matched `match`: the chosen candidate, then the root. None, with `waiting` set, while the
// candidate's state is read back from the SSD tier.
[[nodiscard]] std::vector<SourceCandidate> offer_sources(PrefixCache& cache, prefix_cache::MatchResult match,
                                                         std::optional<std::size_t> chosen, std::uint32_t prompt_tokens, bool& waiting);

// Copies what `chosen` still has only on the Host or the SSD tier to spare pages while its request waits for a lane
// (hybrid-prefix-cache-spec §6.6). `spare_only`: only from room no waiting request's blocks hold. Returns the blocks started, or
// nothing while a transfer it has to wait for is in flight. The caller polls the cache first and matches after it.
[[nodiscard]] std::optional<std::uint32_t> prefetch_source(PrefixCache& cache, const prefix_cache::MatchResult& match,
                                                           std::optional<std::size_t> chosen, bool spare_only);

// Whether the request waits for a snapshot of another lane that still computes the prompt they share (sibling_wait.h). It
// then has no sources, and the Engine asks again at each of that lane's prompt calls. `can_restore(p)`: the request may
// resume at p. `taps(lane)`: that lane's planned snapshots, where the awaited one is added.
template <class CanRestore, class Taps>
[[nodiscard]] bool await_sibling(const PrefixCache& cache, const prefix_cache::PromptKeys& prompt, std::uint32_t reuse,
                                 std::span<const prefix_cache::SiblingPrompt> siblings, const prefix_cache::SiblingPrices& prices,
                                 bool successors, CanRestore&& can_restore, Taps&& taps) {
    const prefix_cache::PrefixCacheIndex& index = cache.index();
    const auto wait = prefix_cache::sibling_wait(prompt, reuse, siblings, index.config().cost, prices, successors,
                                                 [&](const prefix_cache::SiblingPrompt& lane, std::uint32_t at) {
                                                     const bool tail = at % prefix_cache::kBlockTokens != 0;
                                                     return can_restore(at) &&
                                                            index.has_host_image_room(tail, index.estimate_priority(lane.captured, at, tail, {}));
                                                 });
    if (!wait) { return false; }
    prefix_cache::tap_for_sibling(taps(wait->lane), wait->target);
    return true;
}

// ---- a lane

// What a lane holds of the cache.
struct LaneUse : Publication {
    std::vector<prefix_cache::NodeRef> path;         // pinned blocks, root first
    std::optional<prefix_cache::SnapshotRef> source; // the snapshot it started from
    std::optional<prefix_cache::SnapshotRef> resume; // the same, until its first capture supersedes it (the idle pass's never does)
    std::vector<prefix_cache::PlannedTap> taps;      // the snapshots its prompt still has to take
    std::uint32_t base = 0, captured = 0;            // the frontier it started from; its deepest snapshot
    bool finished = false;                           // its request came to its end: a tool-call hold may keep what it leaves
    [[nodiscard]] std::uint32_t deepest() const noexcept { return std::max(base, captured); }
};

// A quote still as it was given: its path and snapshot pinned, and how many of its blocks lie on the device (the others need
// a page each). Empty when an entry has gone or changed since. The pins read `quote`, which outlives them.
struct QuotePins {
    prefix_cache::PathPin path;
    prefix_cache::SnapshotPin image;
    std::uint32_t resident = 0;
};
[[nodiscard]] std::optional<QuotePins> pin_quote(PrefixCache& cache, const PrefixQuote& quote, std::uint32_t reused);

// Puts the state of `source` on the lane, behind the calls on `stream`, and makes the lane's path its own (the caller then
// releases its PathPin). `pages` gets the lane's leases by logical page: an empty one where the cache's page is mapped.
// Returns the physical pages for the lane's execution table. `resumed`: a paused request, whose hit was counted before.
// `moves_on`: PrefixCacheIndex::note_hit's.
[[nodiscard]] std::vector<int> restore_source(PrefixCache& cache, DeviceKVPagePool& pool, const SourceCandidate& source, LaneUse& use,
                                              DeviceKVPageReservation& permit, std::vector<DeviceKVPageLease>& pages, std::uint32_t lane,
                                              cudaStream_t stream, bool resumed, bool moves_on);

// Publishes the lane's full blocks up to `blocks` that are not on its `path` yet. Where the cache holds an identical block, the
// lane reads that page from now on and gives its own back: `remap(block, page)` writes the lane's execution table on
// the compute stream, behind the calls that read the old page.
template <class Remap>
void publish_blocks(PrefixCache& cache, Publication& publication, std::vector<prefix_cache::NodeRef>& path, std::span<DeviceKVPageLease> pages,
                    const prefix_cache::PromptKeys& keys, std::size_t blocks, Remap&& remap) {
    prefix_cache::PrefixCacheIndex& index = cache.index();
    while (path.size() < blocks) {
        const std::size_t i = path.size();
        const auto parent   = path.empty() ? prefix_cache::NodeRef{} : path.back();
        const auto inserted = cache.insert_block(parent, keys.hashes[i], keys.tokens.subspan(i * prefix_cache::kBlockTokens, prefix_cache::kBlockTokens),
                                                 keys.extras.empty() ? 0 : keys.extras[i], pages[i]);
        path.push_back(inserted.node); // pinned for the lane
        if (inserted.device_attached) {
            publication.published.push_back(inserted.node);
        } else if (index.node(inserted.node).device == prefix_cache::CopyState::Resident) {
            remap(i, cache.page(index.node(inserted.node).device_id));
            cache.order_page_reuse(std::span<const DeviceKVPageLease>(&pages[i], 1));
            (void)pages[i].release();
        }
    }
}

// Takes a snapshot of the lane's image at `frontier`, whose full blocks are on its path. False when the Host tier has no room
// for it at its value. Otherwise later work on `stream` waits for the copies that read the image and the partial page, but where
// the request `ends` with it: the cache then keeps the partial page, and the lane's next binding calls
// PrefixCache::order_lane_reuse before it writes the image.
struct CaptureAt {
    std::uint64_t id       = 0;
    std::uint32_t lane     = 0;
    std::uint32_t frontier = 0;
    prefix_cache::SnapshotKind kind = prefix_cache::SnapshotKind::Tap;
    bool ends = false;
    std::uint32_t prompt = 0;     // the lane's prompt: an endpoint past it leaves the start of its turn behind it
    bool background      = false; // the Engine's idle pass, which does not move the conversation on: likewise
    bool resume_point    = false; // a paused request's own: admitted over anything not pinned or held
};
bool capture_lane(PrefixCache& cache, LaneUse& use, const CaptureAt& at, std::span<const TokenId> tokens,
                  std::span<DeviceKVPageLease> pages, cudaStream_t stream);

// Everything a later request needs to start at `at.frontier`: every full block before it that is not on the lane's path yet, then the
// snapshot. `keys`: the whole ledger's, as that request's prompt will have them; `remap`: publish_blocks'.
template <class Remap>
bool capture_ledger(PrefixCache& cache, LaneUse& use, const prefix_cache::PromptKeys& keys, std::span<DeviceKVPageLease> pages,
                    const CaptureAt& at, cudaStream_t stream, Remap&& remap) {
    cache.poll();
    publish_blocks(cache, use, use.path, pages, keys, at.frontier / prefix_cache::kBlockTokens, std::forward<Remap>(remap));
    return capture_lane(cache, use, at, keys.tokens, pages, stream);
}

// Ends the lane's use of the cache: its pins go and what it published is settled (CacheLedger::settle), or handed to `paused`
// for the request's resume; what a finished one leaves its next turn is noted in `holds`. `report` takes the line about a
// withdrawal. A failure marks the cache unusable until no lane maps it. Returns the prompt tokens the lane made reusable. The
// caller resets `use`.
std::uint32_t release_lane(PrefixCache& cache, CacheLedger& ledger, prefix_cache::ToolHolds& holds, LaneUse& use, std::uint32_t prompt_tokens,
                           CacheLedger::Paused* paused, const std::function<void(const std::string&)>& report) noexcept;

// ---- pages and maintenance

// Evicts cached blocks no lane maps, for `pages` more free ones. Whether any page became free.
bool reclaim_pages(PrefixCache& cache, DeviceKVPagePool& pool, std::uint32_t pages);
// Until `pages` are free: evicts cached blocks, and waits for the transfers that hold the rest. False when only lanes do.
[[nodiscard]] bool make_room(PrefixCache* cache, DeviceKVPagePool& pool, std::uint32_t pages);
// Lands what has arrived. Whether that may have changed what a request can start from.
bool poll_storage(PrefixCache& cache);

} // namespace infernix::runtime::paged_prefix
