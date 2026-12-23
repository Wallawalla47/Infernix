// Muse Glimmer 1.5's binding of the shared paged prefix cache (runtime/prefix_cache/paged_cache.h): a block is one page of
// the global layers, a snapshot the lane's sliding-window rings (the drafter's beside the target's) and its partial page.
//
// The target's ring keeps one unit more than the window, so after a call that ended at E an image still serves a snapshot
// at any of the last capture_reach() positions before E: a prompt call is cut for a snapshot only farther back than that.
//
// The drafter's ring holds its window alone. An image taken at E for a frontier F holds, in the slots of positions
// [F - 2048, E - 2048), the rows of [F, E). Whatever resumes at F writes those slots first, with its own rows of [F, ...): a
// later round reads one of them as it stands only when fewer than E - F tokens followed, and then a few of the oldest of 2,048
// rows the drafter conditions on are others. Its drafts may differ there; no token does.

#include "models/muse_glimmer/execution/dflash2_drafter.h"
#include "models/muse_glimmer/program/program.h"
#include "runtime/prefix_cache/block_hash.h"
#include "runtime/prefix_cache/periodic_save.h"
#include "runtime/prefix_cache/prefix_holds.h"
#include "runtime/prefix_cache/sibling_wait.h"
#include "runtime/prefix_cache/ssd_write_budget.h"

#include <algorithm>
#include <stdexcept>
#include <system_error>

namespace infernix::models::muse_glimmer {

namespace pc    = runtime::prefix_cache;
namespace paged = runtime::paged_prefix;

std::uint32_t Program::capture_reach() const noexcept {
    // A position F reads keys from F - 2047 on: the target's ring holds [E - 2112, E).
    return kRingSpareRows;
}

void Program::start_prefix(const ContextCacheOptions& options) {
    if (!options.enabled || options.host_capacity_bytes.value_or(0) == 0) { return; }
    if (prefix_) { throw std::logic_error("Muse Glimmer: the prefix cache starts once"); }
    paged::LaneImages images;
    // Each of the target's rings, by position, and each head's of the drafter's planes.
    constexpr std::size_t kRingBytes = std::size_t{kTargetRingSlots} * kKvRowBytes;
    auto* const rings                = static_cast<std::byte*>(plan_.state.rings.bind(backing_).data);
    for (std::size_t at = 0; at < kRingLaneBytes; at += kRingBytes) { images.parts.push_back({rings + at, kRingLaneBytes, kRingBytes, kKvRowBytes}); }
    if (drafter_) {
        for (const auto& plane : drafter_->lane_planes()) {
            constexpr std::size_t kPosition = std::size_t{kTargetHeadDim} * sizeof(std::uint16_t);
            const std::size_t head          = plane.bytes / kDraftKvHeads;
            for (std::size_t h = 0; h < kDraftKvHeads; ++h) { images.parts.push_back({plane.device + h * head, plane.bytes, head, kPosition}); }
        }
    }
    paged::PrefixCacheConfig config;
    config.model_name               = "Muse Glimmer 1.5";
    config.file_magic               = {'N', 'I', 'N', 'F', 'M', 'U', 'S', 'E'};
    config.kv_pages                 = plan_.spec.pages;
    if (plan_.capture_stage.bytes != 0) {
        if (images.image_bytes() != plan_.capture_stage.bytes) { throw std::logic_error("Muse Glimmer: a snapshot's size and its plan disagree"); }
        config.capture_stage = static_cast<std::byte*>(plan_.capture_stage.bind(backing_).data);
    }
    config.host_ceiling_bytes       = options.host_growth_capacity_bytes.value_or(0);
    config.ssd_bytes                = options.ssd_capacity_bytes;
    config.ssd_directory            = options.ssd_directory;
    config.ssd_write_bytes_per_hour = pc::program_ssd_write_bytes_per_hour(options.ssd_write_bytes_per_hour);
    if (config.ssd_bytes != 0 && !options.hybrid.persistent_file.empty()) {
        config.ssd_kept_file = pc::kept_ssd_file(options.ssd_directory, options.hybrid.persistent_file);
    }
    save_control_ = options.hybrid.persistent_save;
    config.taps   = {.max_new_taps   = options.hybrid.max_new_taps.value_or(8),
                     .ladder_tokens  = options.hybrid.tap_ladder_tokens.value_or(4096),
                     .min_gap_tokens = options.hybrid.tap_min_gap_tokens.value_or(1024)};
    // What recomputing costs against a transfer, from the first-token times of 256 to 131,072 tokens (the bring-up document).
    config.index.cost.chunk_tokens           = plan_.spec.chunk;
    config.index.cost.chunk_seconds          = 5.0e-3;
    config.index.cost.call_route_fraction    = 0.0;
    config.index.cost.token_seconds          = 1.0 / 16'700;
    config.index.cost.attention_pair_seconds = 1.0e-9;
    config.index.cost.h2d_bytes_per_second   = 22e9;
    snapshot_seconds_ = 2.0 * static_cast<double>(images.image_bytes()) / config.index.cost.h2d_bytes_per_second;
    prefix_ = std::make_unique<paged::PrefixCache>(config, *pool_, images, *options.host_capacity_bytes, device_.stream);
}

void Program::start_pressure(std::uint64_t reserve, bool trim, DiagnosticObserver observer) {
    if (!prefix_) { return; }
    pressure_ = std::make_unique<paged::HostPressure>(paged::HostTierOps::of(prefix_.get()), device_.device, reserve, trim,
                                                     std::move(observer));
}

bool Program::hybrid_poll_storage() {
    if (!prefix_) { return false; }
    const auto before = prefix_->index().availability_revision();
    prefix_->poll();
    return prefix_->poll_ssd() || before != prefix_->index().availability_revision();
}

pc::MatchResult Program::usable_prefixes(const RequestBasePlan& base, const ResumeState* resume) {
    // A paused lane the gate cut keeps its prompt under the cut's keys. A source past a user message the gate has not read
    // would skip it.
    const PreparedPromptData& prompt = resume != nullptr ? *resume->saved.source : *base.prompt;
    const ablate::RequestGate& gate  = resume != nullptr ? resume->saved.gate : base.gate;
    const auto unread                = gate.limit();
    if (!prefix_ || !prompt.reusable || !base.options.allow_prefix_reuse) { return {}; }
    auto match = prefix_->index().match(prompt.token_ids, prompt.block_hashes, prompt.block_extras, base.limits.prompt_tokens);
    std::erase_if(match.candidates, [&](const pc::MatchCandidate& c) {
        return c.filling_blocks != 0 || !prompt.can_restore(c.frontier) || (unread && c.frontier > *unread) ||
               (gate.cut() && c.frontier < pc::kBlockTokens) || // no block key tells it from a stock request's
               (resume != nullptr && c.frontier >= resume->frontier());
    });
    return match;
}

std::vector<SourceCandidate> Program::hybrid_sources(const RequestBasePlan& base, const ResumeState* resume) {
    SourceCandidate root;
    waiting_for_ssd_ = false;
    if (!prefix_) { return {root}; }
    // Device transfers only: a promotion that landed during this scan wakes the next one.
    prefix_->poll();
    auto& index = prefix_->index();
    auto match  = usable_prefixes(base, resume);
    if (prefix_->await_extended_capture(match.path, base.prompt->token_ids)) { match = usable_prefixes(base, resume); }
    root.cached_block_tokens = static_cast<std::uint32_t>(match.path.size()) * pc::kBlockTokens;
    std::optional<std::size_t> chosen;
    if (!match.candidates.empty()) { chosen = index.choose(match, base.limits.prompt_tokens).candidate; }
    if (resume == nullptr && await_sibling(base, chosen ? match.candidates[*chosen].frontier : 0U)) { return {}; }
    if (!chosen) { return {root}; }
    const pc::MatchCandidate& c = match.candidates[*chosen];
    if (c.ssd_bytes != 0) {
        switch (prefix_->promote(c.snapshot)) {
        case pc::SsdTier::Promotion::Pending: waiting_for_ssd_ = true; return {};
        case pc::SsdTier::Promotion::Unavailable: return {root};
        default: break;
        }
    }
    auto quote      = std::make_shared<PrefixQuote>();
    quote->snapshot = c.snapshot;
    quote->path.assign(match.path.begin(), match.path.begin() + c.path_blocks);
    SourceCandidate cached{.reused_tokens       = c.frontier,
                           .reuse_path          = PrefixReusePath::HybridSnapshot,
                           .cached_block_tokens = root.cached_block_tokens,
                           .quote               = std::move(quote)};
    return {std::move(cached), root};
}

// A prompt cut in two costs its first token 11 ms (a 270-token chat, RTX 5090, 2026-12-21): the call, and this.
constexpr double kSplitSeconds = 6.0e-3;

// No sources: the Engine asks again at each of that lane's prompt calls.
bool Program::await_sibling(const RequestBasePlan& base, std::uint32_t reuse) {
    const PreparedPromptData& prompt = *base.prompt;
    if (coalesce_wait_ <= 0.0 || !prompt.reusable || !base.options.allow_prefix_reuse || base.gate.limit() || base.gate.cut()) { return false; }
    std::array<pc::SiblingPrompt, kMaxLanes> siblings;
    std::size_t count = 0;
    for (std::uint32_t i = 0; i < lanes_.size(); ++i) {
        const Lane& l = lanes_[i];
        // A replay plans no snapshot of its prompt, and a gate may still compute one again.
        if (!l.active || l.restart || l.processed < l.replay_end || l.processed >= l.prompt || !l.prefix.identity || l.gate.limit() || l.gate.cut()) { continue; }
        const PreparedPromptData& own = *l.prefix.identity;
        siblings[count++] = {.keys = {std::span<const TokenId>(l.tokens).first(l.prompt), own.block_hashes, own.block_extras},
                             .lane = i, .computed = l.processed, .captured = std::max(l.prefix.base, l.prefix.captured),
                             .taps = l.prefix.taps};
    }
    const auto wait = pc::sibling_wait({prompt.token_ids, prompt.block_hashes, prompt.block_extras}, reuse,
                                       std::span(siblings).first(count), prefix_->index().config().cost,
                                       {.limit_seconds = coalesce_wait_, .split_seconds = kSplitSeconds, .snapshot_seconds = snapshot_seconds_},
                                       false,
                                       [&](const pc::SiblingPrompt& lane, std::uint32_t at) {
                                           const auto& index = prefix_->index();
                                           const bool tail   = at % pc::kBlockTokens != 0;
                                           return prompt.can_restore(at) &&
                                                  index.has_host_image_room(tail, index.estimate_priority(lane.captured, at, tail));
                                       });
    if (!wait) { return false; }
    pc::tap_for_sibling(lanes_[wait->lane].prefix.taps, wait->target);
    return true;
}

void Program::hybrid_hold_queue(std::span<const RequestBasePlan* const> queue, std::span<const ResumeState* const> resumes) {
    if (!prefix_) { return; }
    if (queue.size() != resumes.size()) { throw std::logic_error("Muse Glimmer: a queue without its resume entries"); }
    auto& index = prefix_->index();
    std::array<pc::SnapshotRef, pc::kMaxQueueHolds> holds;
    std::size_t count = 0;
    for (std::size_t i = 0; i < queue.size() && count < holds.size(); ++i) {
        if (queue[i] == nullptr || !queue[i]->prompt) { continue; }
        const auto match = usable_prefixes(*queue[i], resumes[i]);
        if (const auto chosen = index.choose(match, queue[i]->limits.prompt_tokens).candidate) {
            holds[count++] = match.candidates[*chosen].snapshot;
        }
    }
    index.set_queue_holds(std::span(holds).first(count));
}

bool Program::hybrid_reclaim(runtime::ContextResourceUsage shortage) {
    if (!prefix_ || shortage.main_kv_pages == 0) { return false; }
    const auto before = pool_->available_pages();
    prefix_->poll();
    prefix_->index().evict_device_blocks(shortage.main_kv_pages);
    return pool_->available_pages() > before;
}

bool Program::make_room(std::uint32_t pages) {
    while (pool_->available_pages() < pages) {
        if (!prefix_ || (!hybrid_reclaim({.main_kv_pages = pages - pool_->available_pages()}) &&
                         !prefix_->settle_oldest_transfer())) {
            return false;
        }
    }
    return true;
}

void Program::plan_prefix(Lane& next, std::uint32_t reused, std::uint32_t target) {
    next.prefix = {};
    // A resume captures only what its prompt still has to compute.
    if (!prefix_ || !next.source->reusable || !next.options.allow_prefix_reuse || target >= next.prompt) { return; }
    LanePrefix& p = next.prefix;
    p.identity    = next.source;
    p.saves       = saves_;
    p.path.reserve(next.prompt / pc::kBlockTokens);
    p.taps = pc::plan_taps(next.prompt, reused, next.source->tap_hints, {}, next.source->media_exclusions, prefix_->taps());
    std::erase_if(p.taps, [&](const pc::PlannedTap& tap) { return tap.position <= target; });
    // Cutting the prompt for a snapshot takes a call more: only for one the Host store has room for or values above what it holds.
    std::uint32_t last = reused;
    std::erase_if(p.taps, [&](const pc::PlannedTap& tap) {
        const bool cuts = tap.placement == pc::TapPlacement::Exact && tap.position + capture_reach() < next.prompt;
        const bool tail = tap.position % pc::kBlockTokens != 0;
        if (cuts && !prefix_->index().has_host_image_room(tail, prefix_->index().estimate_priority(last, tap.position, tail))) { return true; }
        last = std::max(last, tap.position);
        return false;
    });
}

void Program::restore_prefix(Lane& l, std::uint32_t slot, const SourceCandidate& source, bool resumed) {
    const PrefixQuote& quote     = *source.quote;
    auto& index                  = prefix_->index();
    const std::uint32_t frontier = source.reused_tokens;
    const bool tail              = frontier % pc::kBlockTokens != 0;
    l.pages.resize(quote.path.size()); // the cache's pages: the lane's path pins keep them
    prefix_->open_restore(device_.stream);
    try {
        for (const auto node : quote.path) {
            if (index.node(node).device != pc::CopyState::Resident) {
                prefix_->restore_block(node, pool_->materialize_one(l.permit));
            }
        }
        if (tail) {
            l.pages.push_back(pool_->materialize_one(l.permit));
            prefix_->restore_tail_page(quote.snapshot, l.pages.back().handle());
        }
        prefix_->restore_image(quote.snapshot, slot);
        prefix_->order_after_restore(prefix_->submit_restore(), device_.stream);
    } catch (...) {
        prefix_->fail_restore();
        throw;
    }
    l.mapped.clear();
    l.mapped.reserve(l.pages.capacity());
    for (const auto node : quote.path) {
        l.mapped.push_back(static_cast<int>(pool_->page_number(prefix_->page(index.node(node).device_id))));
    }
    if (tail) { l.mapped.push_back(static_cast<int>(pool_->page_number(l.pages.back().handle()))); }
    auto* const table = static_cast<int*>(plan_.state.tables.bind(backing_).data) +
                        static_cast<std::size_t>(slot) * plan_.state.pages_per_lane;
    upload_pinned(table, l.mapped.data(), l.mapped.size() * sizeof(int), device_.stream);
    l.processed     = frontier;
    l.prefix.base   = frontier;
    l.prefix.resume = quote.snapshot;
    l.prefix.path   = quote.path;
    index.note_hit(quote.snapshot, !resumed);
    if (resumed) { return; }
    ++prefix_->counters().admissions;
    prefix_->counters().reused_tokens += frontier;
}

std::uint32_t Program::next_chunk(const Lane& l) const noexcept {
    // A call delays every other lane's next token: it is shorter while there are any. Its width changes no bit.
    const bool shared = plan_.spec.shared_chunk != 0 &&
                        std::ranges::any_of(lanes_, [&](const Lane& other) { return other.active && &other != &l; });
    const std::uint32_t count = std::min(shared ? plan_.spec.shared_chunk : plan_.spec.chunk, l.prompt - l.processed);
    for (const pc::PlannedTap& tap : l.prefix.taps) {
        if (tap.placement != pc::TapPlacement::Exact || tap.position <= l.processed) { continue; }
        if (tap.position + capture_reach() < l.processed + count) { return tap.position - l.processed; }
        break;
    }
    return count;
}

void Program::publish_prefix(Lane& l, std::uint32_t slot) {
    LanePrefix& p = l.prefix;
    if (!p.identity) { return; }
    prefix_->poll();
    auto& index               = prefix_->index();
    const std::uint32_t end   = l.processed;
    const auto& hashes        = p.identity->block_hashes;
    const auto& extras        = p.identity->block_extras;
    const std::size_t blocks  = std::min<std::size_t>(end / pc::kBlockTokens, hashes.size());
    while (p.path.size() < blocks) {
        const std::size_t i = p.path.size();
        const auto parent   = p.path.empty() ? pc::NodeRef{} : p.path.back();
        const auto tokens   = std::span<const TokenId>(l.tokens).subspan(i * pc::kBlockTokens, pc::kBlockTokens);
        const auto inserted = prefix_->insert_block(parent, hashes[i], tokens, extras.empty() ? 0 : extras[i], l.pages[i]);
        p.path.push_back(inserted.node); // pinned for the lane
        if (inserted.device_attached) {
            p.published.push_back(inserted.node);
        } else if (index.node(inserted.node).device == pc::CopyState::Resident) {
            // An identical block the cache already holds: the lane reads that page and gives its own back. The calls
            // before this one read the lane's page, so the table entry changes after them on the compute stream.
            l.mapped[i] = static_cast<int>(pool_->page_number(prefix_->page(index.node(inserted.node).device_id)));
            auto* const table = static_cast<int*>(plan_.state.tables.bind(backing_).data) +
                                static_cast<std::size_t>(slot) * plan_.state.pages_per_lane;
            upload_pinned(table + i, &l.mapped[i], sizeof(int), device_.stream);
            prefix_->order_page_reuse(std::span<const DeviceKVPageLease>(&l.pages[i], 1));
            (void)l.pages[i].release();
        }
    }
    // A snapshot at its own position when the image serves it, else (a flexible one the call passed) at the call's end;
    // never at the prompt's end, of which one token is always computed.
    while (!p.taps.empty() && p.taps.front().position <= end) {
        const pc::PlannedTap tap = p.taps.front();
        p.taps.erase(p.taps.begin());
        const std::uint32_t at = std::min(tap.position + capture_reach() >= end ? tap.position : end, l.prompt - 1);
        if (at <= std::max(p.base, p.captured) || !p.identity->can_restore(at) ||
            (l.gate.cut() && at < pc::kBlockTokens)) { // keyed by its tokens alone
            continue;
        }
        capture(l, slot, at, tap.boundary ? pc::SnapshotKind::Boundary : pc::SnapshotKind::Tap);
    }
}

void Program::capture(Lane& l, std::uint32_t slot, std::uint32_t frontier, pc::SnapshotKind kind) {
    LanePrefix& p       = l.prefix;
    const std::size_t k = frontier / pc::kBlockTokens;
    paged::PrefixCache::Capture c;
    const auto id = c.id = ++next_capture_;
    if (k != 0) { c.anchor = p.path[k - 1]; }
    c.frontier = frontier;
    c.tail.assign(l.tokens.begin() + static_cast<std::ptrdiff_t>(k * pc::kBlockTokens), l.tokens.begin() + frontier);
    if (!c.tail.empty()) { // the lane's page of block k: its own, or the cache's once the block was published
        c.tail_page = l.pages[k].valid() ? l.pages[k].handle() : prefix_->page(prefix_->index().node(p.path[k]).device_id);
    }
    c.kind       = kind;
    c.claim      = prefix_->index().estimate_priority(std::max(p.base, p.captured), frontier, !c.tail.empty());
    c.supersedes = p.resume; // the lineage resumes from the newer state
    if (!prefix_->capture(slot, std::move(c), std::span<const pc::NodeRef>(p.path).first(k), device_.stream)) { return; }
    p.captured = frontier;
    p.resume.reset();
    p.captures.push_back(id);
    // The lane's next call writes the image's slots: it waits for the copy. The blocks' transfers overlap it.
    for (const cudaEvent_t event : prefix_->capture_events(id)) { CUDA_CHECK(cudaStreamWaitEvent(device_.stream, event, 0)); }
}

void Program::release_prefix(Lane& l) noexcept {
    LanePrefix& p = l.prefix;
    if (prefix_ && l.active) {
        try {
            // Rows with no packed form may lie in what the request published, whatever ended it.
            p.withdraw = p.withdraw || unpackable_at(static_cast<std::uint32_t>(&l - lanes_.data())).has_value();
            if (!p.path.empty()) { prefix_->index().release_path(p.path); }
            prefix_->poll();
            if (p.withdraw && (!p.published.empty() || !p.captures.empty())) {
                // What another lane still maps goes at a later release or save. The cache file is rewritten at its next
                // save, and deleted now when a save since the binding may hold what the request published.
                prefix_->drain();
                withdrawal_.nodes.insert(withdrawal_.nodes.end(), p.published.begin(), p.published.end());
                for (const std::uint64_t id : p.captures) {
                    if (const auto r = prefix_->capture_result(id); r && r->created) { withdrawal_.snapshots.push_back(r->snapshot); }
                }
                if (!prefix_file_.empty()) {
                    saved_writes_ = ~std::uint64_t{0};
                    if (saves_ != p.saves) {
                        std::error_code ignored;
                        std::filesystem::remove(prefix_file_, ignored);
                    }
                }
            }
            if (!withdrawal_.empty()) { (void)prefix_->index().withdraw(withdrawal_); }
            for (const std::uint64_t id : p.captures) { prefix_->forget_capture(id); }
        } catch (...) {
            prefix_->clear(); // nothing a half-released request published is reused
        }
        if (p.captured > p.base && !p.withdraw) { l.cached += p.captured - p.base; }
    }
    p = {};
}

CacheStats Program::hybrid_stats() const noexcept {
    CacheStats out;
    if (!prefix_) { return out; }
    const pc::PrefixIndexStats s         = prefix_->index().stats();
    const paged::PrefixCacheCounters& c  = prefix_->counters();
    out.nodes                   = s.nodes;
    out.snapshots               = s.snapshots;
    out.device_resident_blocks  = s.device_resident_blocks;
    out.device_evictable_blocks = s.device_evictable_blocks;
    out.host_slabs              = s.host_slab_limit; // in service now: a resize moves it
    out.host_free_slabs         = s.host_free_slabs;
    out.host_slab_bytes         = prefix_->host_layout().slab_bytes;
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
    out.host_write_bytes        = c.host_write_bytes;
    out.host_restore_bytes      = c.host_restore_bytes;
    out.evicted_blocks          = s.device_block_evictions;
    out.host_snapshot_evictions = s.host_snapshot_evictions;
    out.host_dead_reclaims      = s.host_dead_reclaims;
    out.unbacked_node_losses    = s.unbacked_node_losses;
    out.host_move_refusals      = s.host_move_refusals;
    out.held_snapshots          = s.held_snapshots;
    out.held_device_evictions   = s.held_device_evictions;
    out.held_snapshot_losses    = s.held_snapshot_losses;
    out.held_host_refusals      = s.held_host_refusals;
    out.ssd = pc::ssd_tier_stats(prefix_->ssd(), s, prefix_->host_layout().slab_bytes, prefix_->index().config().ssd_slabs);
    return out;
}

pc::PersistResult Program::attach_prefix_file(const std::filesystem::path& path, std::string fingerprint,
                                              const StartupObserver& observer) {
    if (!prefix_) { throw std::logic_error("Muse Glimmer: a prefix cache file needs the Host tier"); }
    std::function<void(std::span<const std::byte>)> scores;
    if (gate_) {
        scores = [this](std::span<const std::byte> bytes) { (void)ablate::load_gate_scores(*gate_, bytes, gate_table_); };
    }
    auto result   = prefix_->load(path, fingerprint, observer, std::move(scores));
    prefix_file_  = path;
    fingerprint_  = std::move(fingerprint);
    saved_writes_ = prefix_->counters().host_write_bytes;
    return result;
}

std::optional<pc::PersistResult> Program::save_prefix_cache_now(const CancellationView& abandoned) {
    if (!prefix_ || prefix_file_.empty()) { return {}; }
    pc::SsdTier* const kept = prefix_->ssd() != nullptr && prefix_->ssd()->kept() ? prefix_->ssd() : nullptr;
    if (!pc::periodic_save_due(prefix_->counters().host_write_bytes, saved_writes_, kept)) { return {}; }
    CUDA_CHECK(cudaStreamSynchronize(device_.stream));
    prefix_->drain();
    if (!pc::settle_for_save(prefix_->index(), prefix_->ssd(), withdrawal_)) { return {}; }
    const auto written  = prefix_->counters().host_write_bytes;
    const auto manifest = kept != nullptr ? kept->manifest_revision() : 0;
    auto result         = prefix_->save(prefix_file_, fingerprint_, abandoned, gate_scores());
    if (result.ok) {
        saved_writes_ = written;
        ++saves_;
        if (kept != nullptr) { kept->manifest_committed(manifest); }
    }
    return result;
}

void Program::shutdown_cleanup() noexcept {
    fail_all_cleanup();
    if (!prefix_ || prefix_file_.empty() || saved_prefix_) { return; }
    if (!save_control_.begin()) {
        saved_prefix_ = pc::PersistResult{.message = "abandoned before it began"};
        return;
    }
    try {
        CUDA_CHECK(cudaStreamSynchronize(device_.stream));
        prefix_->drain();
        (void)pc::settle_for_save(prefix_->index(), prefix_->ssd(), withdrawal_);
        saved_prefix_ = prefix_->save(prefix_file_, fingerprint_,
                                      CancellationView([this] { return save_control_.abandoned(); }), gate_scores());
    } catch (const std::exception& e) {
        saved_prefix_ = pc::PersistResult{.message = e.what()};
    } catch (...) {
        saved_prefix_ = pc::PersistResult{.message = "the prefix cache could not be saved"};
    }
    save_control_.end(saved_prefix_->ok);
}

} // namespace infernix::models::muse_glimmer
