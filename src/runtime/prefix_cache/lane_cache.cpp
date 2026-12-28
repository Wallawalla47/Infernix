#include "runtime/prefix_cache/lane_cache.h"

#include "core/device.h"
#include "runtime/prefix_cache/block_hash.h"
#include "runtime/prefix_cache/source_policy.h"
#include "runtime/prefix_cache/ssd_write_budget.h"

#include <utility>

namespace infernix::runtime::paged_prefix {

namespace pc = runtime::prefix_cache;

CacheStats cache_stats(const PrefixCache& cache) {
    const pc::PrefixIndexStats s  = cache.index().stats();
    const PrefixCacheCounters& c  = cache.counters();
    const std::uint64_t slab      = cache.host_layout().slab_bytes;
    CacheStats out;
    out.nodes                   = s.nodes;
    out.snapshots               = s.snapshots;
    out.device_resident_blocks  = s.device_resident_blocks;
    out.device_evictable_blocks = s.device_evictable_blocks;
    out.host_slabs              = s.host_slab_limit;
    out.host_free_slabs         = s.host_free_slabs;
    out.host_slab_bytes         = slab;
    out.snapshot_hits           = s.snapshot_hits;
    out.reused_tokens           = c.reused_tokens;
    out.blocks_inserted         = c.blocks_inserted;
    out.blocks_reattached       = c.blocks_reattached;
    out.blocks_duplicate        = c.blocks_duplicate;
    out.taps_created            = c.taps_created;
    out.taps_skipped            = c.taps_skipped;
    out.host_image_writes       = c.host_image_writes;
    out.host_block_writes       = c.host_block_writes;
    out.host_image_restores     = c.host_image_restores;
    out.host_block_restores     = c.host_block_restores;
    out.prefetched_blocks       = c.prefetched_blocks;
    out.host_write_bytes        = c.host_write_bytes;
    out.host_restore_bytes      = c.host_restore_bytes;
    out.evicted_blocks          = s.device_block_evictions;
    out.host_snapshot_evictions = s.host_snapshot_evictions;
    out.host_dead_reclaims      = s.host_dead_reclaims;
    out.unbacked_node_losses    = s.unbacked_node_losses;
    out.held_snapshots          = s.held_snapshots;
    out.held_device_evictions   = s.held_device_evictions;
    out.held_snapshot_losses    = s.held_snapshot_losses;
    out.held_host_refusals      = s.held_host_refusals;
    out.host_move_refusals      = s.host_move_refusals;
    out.ssd                     = pc::ssd_tier_stats(cache.ssd(), s, slab, cache.index().config().ssd_slabs);
    return out;
}

PrefixCacheConfig lane_cache_config(const ContextCacheOptions& options, std::string_view model_name, std::array<char, 8> file_magic,
                                    std::uint32_t kv_pages) {
    PrefixCacheConfig config;
    config.model_name               = model_name;
    config.file_magic               = file_magic;
    config.kv_pages                 = kv_pages;
    config.host_ceiling_bytes       = options.host_growth_capacity_bytes.value_or(0);
    config.ssd_bytes                = options.ssd_capacity_bytes;
    config.ssd_directory            = options.ssd_directory;
    config.ssd_write_bytes_per_hour = pc::program_ssd_write_bytes_per_hour(options.ssd_write_bytes_per_hour);
    if (config.ssd_bytes != 0 && !options.hybrid.persistent_file.empty()) {
        config.ssd_kept_file = pc::kept_ssd_file(options.ssd_directory, options.hybrid.persistent_file);
    }
    config.taps = {.max_new_taps   = options.hybrid.max_new_taps.value_or(8),
                   .ladder_tokens  = options.hybrid.tap_ladder_tokens.value_or(4096),
                   .min_gap_tokens = options.hybrid.tap_min_gap_tokens.value_or(1024)};
    return config;
}

std::vector<SourceCandidate> offer_sources(PrefixCache& cache, pc::MatchResult match, std::optional<std::size_t> chosen,
                                           std::uint32_t prompt_tokens, bool& waiting) {
    SourceCandidate root;
    root.cached_block_tokens = static_cast<std::uint32_t>(match.path.size()) * pc::kBlockTokens;
    // Valued on the whole matched path: the blocks other conversations keep are not charged to it.
    const auto branch = [&](std::uint32_t from) -> std::uint32_t {
        const std::uint32_t at = root.cached_block_tokens;
        if (at < from + pc::kMinimumBranchTokens) { return 0; }
        return cache.index().has_host_image_room(true, cache.index().estimate_priority(from, at, true, match.path)) ? at : 0U;
    };
    root.branch_tokens = branch(0);
    if (!chosen) { return {root}; }
    if (match.candidates[*chosen].ssd_bytes != 0) {
        const pc::SsdTier::Promotion promotion = cache.promote(match.candidates[*chosen].snapshot);
        if (promotion == pc::SsdTier::Promotion::Pending) {
            waiting = true;
            return {};
        }
        if (promotion == pc::SsdTier::Promotion::Unavailable) {
            // The Host tier cannot take it now, or a failed read dropped it: the best source above the SSD serves instead
            // (hybrid-prefix-cache-spec §5.7).
            std::erase_if(match.candidates, [&](const pc::MatchCandidate& c) { return c.ssd_bytes != 0 || !cache.index().valid(c.snapshot); });
            chosen = cache.index().choose(match, prompt_tokens).candidate;
            if (!chosen) { return {root}; }
        }
    }
    const pc::MatchCandidate& c = match.candidates[*chosen];
    auto quote      = std::make_shared<PrefixQuote>();
    quote->snapshot = c.snapshot;
    quote->path.assign(match.path.begin(), match.path.begin() + c.path_blocks);
    SourceCandidate cached{.reused_tokens       = c.frontier,
                           .reuse_path          = PrefixReusePath::HybridSnapshot,
                           .cached_block_tokens = root.cached_block_tokens,
                           .branch_tokens       = branch(c.frontier),
                           .quote               = std::move(quote)};
    return {std::move(cached), std::move(root)};
}

std::optional<QuotePins> pin_quote(PrefixCache& cache, const PrefixQuote& quote, std::uint32_t reused) {
    pc::PrefixCacheIndex& index = cache.index();
    if (quote.path.size() != reused / pc::kBlockTokens || !index.valid(quote.snapshot)) { return std::nullopt; }
    const pc::SnapshotView view = index.snapshot(quote.snapshot);
    if (view.host != pc::CopyState::Resident || view.frontier != reused ||
        (quote.path.empty() ? view.anchor.valid() : view.anchor != quote.path.back())) {
        return std::nullopt;
    }
    QuotePins out;
    for (const pc::NodeRef node : quote.path) {
        if (!index.valid(node)) { return std::nullopt; }
        const pc::NodeView block = index.node(node);
        if (block.device == pc::CopyState::Resident) {
            ++out.resident;
        } else if (block.device == pc::CopyState::Filling || block.host != pc::CopyState::Resident) {
            return std::nullopt;
        }
    }
    out.path  = pc::PathPin(index, quote.path);
    out.image = pc::SnapshotPin(index, quote.snapshot);
    return out;
}

std::vector<int> restore_source(PrefixCache& cache, DeviceKVPagePool& pool, const SourceCandidate& source, LaneUse& use,
                                DeviceKVPageReservation& permit, std::vector<DeviceKVPageLease>& pages, std::uint32_t lane, cudaStream_t stream,
                                bool resumed, bool moves_on) {
    const PrefixQuote& quote     = *source.quote;
    pc::PrefixCacheIndex& index  = cache.index();
    const std::uint32_t frontier = source.reused_tokens;
    const bool tail              = frontier % pc::kBlockTokens != 0;
    pages.resize(quote.path.size()); // the cache's pages: the path's pins keep them
    cache.open_restore(stream);
    try {
        for (const pc::NodeRef node : quote.path) {
            if (index.node(node).device != pc::CopyState::Resident) { cache.restore_block(node, pool.materialize_one(permit)); }
        }
        if (tail) {
            pages.push_back(pool.materialize_one(permit));
            cache.restore_tail_page(quote.snapshot, pages.back().handle());
        }
        cache.restore_image(quote.snapshot, lane);
        cache.order_after_restore(cache.submit_restore(), stream);
    } catch (...) {
        cache.fail_restore();
        throw;
    }
    std::vector<int> mapped;
    mapped.reserve(pages.capacity());
    for (const pc::NodeRef node : quote.path) { mapped.push_back(static_cast<int>(pool.page_number(cache.page(index.node(node).device_id)))); }
    if (tail) { mapped.push_back(static_cast<int>(pool.page_number(pages.back().handle()))); }
    use.base   = frontier;
    use.source = quote.snapshot;
    use.resume = quote.snapshot;
    use.path   = quote.path;
    index.note_hit(quote.snapshot, !resumed, moves_on);
    if (!resumed) {
        ++cache.counters().admissions;
        cache.counters().reused_tokens += frontier;
    }
    return mapped;
}

bool capture_lane(PrefixCache& cache, LaneUse& use, const CaptureAt& at, std::span<const TokenId> tokens, std::span<DeviceKVPageLease> pages,
                  cudaStream_t stream) {
    const std::size_t blocks = at.frontier / pc::kBlockTokens;
    PrefixCache::Capture c;
    c.id = at.id;
    if (blocks != 0) { c.anchor = use.path[blocks - 1]; }
    c.frontier      = at.frontier;
    const auto tail = tokens.subspan(blocks * pc::kBlockTokens, at.frontier % pc::kBlockTokens);
    c.tail.assign(tail.begin(), tail.end());
    if (!c.tail.empty()) { // the lane's page of the block after the path: its own, or the cache's once that block was published
        c.tail_page = pages[blocks].valid() ? pages[blocks].handle() : cache.page(cache.index().node(use.path[blocks]).device_id);
    }
    c.kind       = at.kind;
    c.claim      = at.resume_point ? pc::kResumePointClaim
                                   : cache.index().estimate_priority(use.deepest(), at.frontier, !c.tail.empty(), use.path);
    c.supersedes = use.resume; // the lineage resumes from the newer state
    // An endpoint that is its turn's only snapshot: the turn may be asked for again, and starts at the source. Not a paused
    // turn's own resume point past its prompt, which passes on what it kept itself (PrefixCache::poll).
    c.keeps_source = use.resume && cache.index().valid(*use.resume) &&
                     (at.background || (at.kind == pc::SnapshotKind::Endpoint && at.frontier >= at.prompt &&
                                        cache.index().snapshot(*use.resume).frontier < at.prompt));
    if (use.resume && !c.keeps_source && cache.index().valid(*use.resume)) {
        const std::uint32_t from = cache.index().snapshot(*use.resume).frontier;
        if (from < at.frontier) { c.continuation.assign(tokens.begin() + from, tokens.begin() + at.frontier); }
    }
    // The turn's own snapshot at its prompt's end has taken the source's place by then (`resume` is spent).
    if (at.kind == pc::SnapshotKind::Endpoint && !at.background && !use.resume && at.prompt != 0 && at.frontier >= at.prompt && !use.captures.empty()) {
        c.turn_start = cache.turn_start(use.captures.back(), at.prompt);
    }
    if (!cache.capture(at.lane, std::move(c), std::span<const pc::NodeRef>(use.path).first(blocks), stream)) { return false; }
    use.captured = at.frontier;
    if (!at.background) { use.resume.reset(); } // the idle pass's latest snapshot, where the next turn resumes, keeps the source
    use.captures.push_back(at.id);
    if (at.ends) {
        if (!tail.empty() && pages[blocks].valid()) { cache.hold_tail(at.id, std::move(pages[blocks])); }
        return true;
    }
    // The path's blocks no longer change: their transfers may overlap what follows.
    for (const cudaEvent_t event : cache.capture_events(at.id)) { CUDA_CHECK(cudaStreamWaitEvent(stream, event, 0)); }
    return true;
}

std::optional<std::uint32_t> prefetch_source(PrefixCache& cache, const pc::MatchResult& match, std::optional<std::size_t> chosen,
                                             bool spare_only) {
    if (!chosen) { return 0; }
    const pc::MatchCandidate& candidate = match.candidates[*chosen];
    if (candidate.ssd_bytes != 0) {
        // Its Device copy follows once the promotion has landed.
        const auto promotion = cache.promote(candidate.snapshot);
        if (promotion == pc::SsdTier::Promotion::Pending) { return {}; }
        if (promotion == pc::SsdTier::Promotion::Unavailable) { return 0; }
    }
    if (candidate.host_only_blocks == 0) { return 0; }
    constexpr std::uint32_t kBatchPages = 256; // 40 to 110 MB: another request's restore waits at most for one batch
    return cache.prefetch(std::span(match.path).first(candidate.path_blocks), kBatchPages, spare_only);
}

std::uint32_t release_lane(PrefixCache& cache, CacheLedger& ledger, pc::ToolHolds& holds, LaneUse& use, std::uint32_t prompt_tokens,
                           CacheLedger::Paused* paused, const std::function<void(const std::string&)>& report) noexcept {
    try {
        if (!use.path.empty()) { cache.index().release_path(use.path); }
        cache.poll(); // what has landed since is published now, whoever asks next
        if (paused != nullptr) { *paused = ledger.pause(use); }
        if (use.finished && use.withdraw) {
            holds.finished_without_state(cache);
        } else if (use.finished) {
            holds.finished(cache, use.captures, use.source); // the captures it leaves are forgotten below
        }
        const CacheLedger::Settled settled = ledger.settle(cache, use, paused != nullptr);
        if (settled.withdrew && report) { report(CacheLedger::describe(settled)); }
    } catch (...) { ledger.fail(); }
    const std::uint32_t captured = std::min(use.captured, prompt_tokens);
    return captured > use.base && !use.withdraw ? captured - use.base : 0;
}

bool reclaim_pages(PrefixCache& cache, DeviceKVPagePool& pool, std::uint32_t pages) {
    if (pages == 0) { return false; }
    const auto before = pool.available_pages();
    cache.poll();
    cache.index().evict_device_blocks(pages);
    return pool.available_pages() > before;
}

bool make_room(PrefixCache* cache, DeviceKVPagePool& pool, std::uint32_t pages) {
    while (pool.available_pages() < pages) {
        if (cache == nullptr || (!reclaim_pages(*cache, pool, pages - pool.available_pages()) && !cache->settle_oldest_transfer())) { return false; }
    }
    return true;
}

bool poll_storage(PrefixCache& cache) {
    const auto before = cache.index().availability_revision();
    cache.poll();
    return cache.poll_ssd() || before != cache.index().availability_revision();
}

} // namespace infernix::runtime::paged_prefix
