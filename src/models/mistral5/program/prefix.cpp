#include "models/mistral5/program/program.h"

#include "core/kv_window_image.h"
#include "runtime/prefix_cache/block_hash.h"
#include "runtime/prefix_cache/periodic_save.h"
#include "runtime/prefix_cache/prefix_holds.h"
#include "runtime/prefix_cache/sibling_wait.h"
#include "runtime/prefix_cache/ssd_write_budget.h"

#include <algorithm>
#include <array>
#include <optional>
#include <stdexcept>

namespace infernix::models::mistral5 {
namespace pc = runtime::prefix_cache;
namespace paged = runtime::paged_prefix;

std::size_t ProgramLayout::prefix_image_bytes() const noexcept {
    std::size_t bytes = mtp ? carry.region.bytes : 0;
    for (const auto& p : state.recurrent.conv) { bytes += p.bytes; }
    for (const auto& p : state.recurrent.recurrent) { bytes += p.bytes; }
    return bytes / lanes + state.windows.size() * kv_window_image_bytes(1);
}

void Program::start_prefix(const ContextCacheOptions& o) {
    if (!o.enabled || !o.host_capacity_bytes.value_or(0)) { return; }
    if (!pool_ || prefix_ || !plan_.generation) { throw std::logic_error("invalid Nano prefix cache start"); }
    paged::LaneImages images;
    const auto part = [&](const Tensor& plane, int axis) {
        if (plane.ne[axis] != plan_.lanes || !plane.is_contiguous()) {
            throw std::logic_error("noncontiguous Nano lane image");
        }
        const auto bytes = plane.bytes() / plan_.lanes;
        images.parts.push_back({static_cast<std::byte*>(plane.data), bytes, bytes});
    };
    for (const auto& state : state_.recurrent) {
        part(state.history, 2);
        part(state.recurrent, 3);
    }
    if (plan_.mtp) { part(plan_.carry.bind(backing_), 1); }
    for (const auto& w : plan_.state.windows) {
        images.windows.push_back({w.k.bind(backing_), w.v.bind(backing_), w.ks.bind(backing_), w.vs.bind(backing_),
                                  w.tags.bind(backing_), {}});
    }
    if (images.image_bytes() != plan_.prefix_image_bytes()) { throw std::logic_error("prefix image extent"); }
    paged::PrefixCacheConfig config;
    config.model_name = "Mistral 5";
    config.file_magic = {'N','I','N','F','M','5','N','C'};
    config.kv_pages = pool_->capacity_pages();
    if (plan_.capture_stage.bytes) {
        config.capture_stage = static_cast<std::byte*>(plan_.capture_stage.bind(backing_).data);
    }
    config.host_ceiling_bytes = o.host_growth_capacity_bytes.value_or(0);
    config.ssd_bytes = o.ssd_capacity_bytes;
    config.ssd_directory = o.ssd_directory;
    config.ssd_write_bytes_per_hour = pc::program_ssd_write_bytes_per_hour(o.ssd_write_bytes_per_hour);
    if (config.ssd_bytes && !o.hybrid.persistent_file.empty()) {
        config.ssd_kept_file = pc::kept_ssd_file(o.ssd_directory, o.hybrid.persistent_file);
    }
    save_control_ = o.hybrid.persistent_save;
    config.taps = {.max_new_taps = o.hybrid.max_new_taps.value_or(8),
                   .ladder_tokens = o.hybrid.tap_ladder_tokens.value_or(4096),
                   .min_gap_tokens = o.hybrid.tap_min_gap_tokens.value_or(1024)};
    // Estimate the fixed transfer cost per call separately from
    // per-token work. A row chooses 10 of 512 experts per bank.
    config.index.cost.chunk_tokens = plan_.chunk;
    config.index.cost.chunk_seconds = 0.75;
    config.index.cost.call_route_fraction = 10.0 / 512;
    config.index.cost.token_seconds = 4.6e-5;
    config.index.cost.h2d_bytes_per_second = 22e9;
    snapshot_seconds_ = 2.0 * static_cast<double>(images.image_bytes()) / config.index.cost.h2d_bytes_per_second;
    prefix_ = std::make_unique<paged::PrefixCache>(config, *pool_, images, *o.host_capacity_bytes, device_.stream);
}

void Program::start_prefix_pressure(const EngineOptions& o, bool automatic) {
    if (!o.ram_resize || (!prefix_ && !tier_)) { return; }
    paged::ExpertPressure experts;
    if (tier_) {
        experts.tier = tier_.get();
        experts.closed = [this] { return !pending_ && !has_context_transaction() && !tier_->round_open(); };
        experts.quiet = [this] {
            if (pending_ || has_context_transaction() || tier_->round_open() || tier_->stream_slots() ||
                cache_->loads_pending()) {
                return false;
            }
            // Landed promotions release their source slots.
            cache_->publish_promotions();
            return true;
        };
        experts.synchronize = [this] { device_.synchronize(); };
        experts.resident = [map = cache_->host_table()](std::uint32_t key) { return map[key] >= 0; };
    }
    pressure_ = std::make_unique<paged::HostPressure>(paged::HostTierOps::of(prefix_.get()), device_.device, o.ram_free_bytes,
                                                     automatic, o.diagnostic_observer, std::move(experts));
}

bool Program::hybrid_poll_storage() {
    if (!prefix_) { return false; }
    const auto before = prefix_->index().availability_revision();
    prefix_->poll();
    return prefix_->poll_ssd() || before != prefix_->index().availability_revision();
}

pc::MatchResult Program::usable_prefixes(const RequestBasePlan& base, const ResumeState* resume) {
    const auto& prompt = *base.prompt;
    // Until the gate decides, keep the allocation private. A cut rewinds
    // the request in place. Its resume would need the cut's own keys.
    if (base.gate.undecided() || !prompt.reusable || !base.options.allow_prefix_reuse ||
        (resume && (resume->saved.gate.undecided() || resume->saved.gate.cut() != base.gate.cut()))) {
        return {};
    }
    auto& index = prefix_->index();
    const auto usable = [&](pc::MatchResult&& match) {
        std::erase_if(match.candidates, [&](const pc::MatchCandidate& c) {
            // Generated tokens were computed on another route than a prompt's.
            return (!plan_.free_resume && index.snapshot(c.snapshot).kind == pc::SnapshotKind::Endpoint) ||
                   !prompt.can_restore(c.frontier) || (base.gate.cut() && c.frontier < pc::kBlockTokens) ||
                   (resume && c.frontier > resume->frontier());
        });
        return std::move(match);
    };
    if (plan_.free_resume && resume && !base.gate.cut() && resume->frontier() >= base.limits.prompt_tokens) {
        const std::span<const TokenId> ledger(resume->saved.tokens);
        const auto extras = prompt.ledger_extras(ledger, plan_.mtp);
        return usable(index.match(ledger, pc::block_lookup_hashes(ledger, extras), extras, source_limit(base, resume)));
    }
    return usable(index.match(prompt.token_ids, prompt.block_hashes, prompt.block_extras, base.limits.prompt_tokens));
}

std::uint32_t Program::source_limit(const RequestBasePlan& base, const ResumeState* resume) const {
    // A resume reaches as far as its ledger, whose last token is pending.
    return plan_.free_resume && resume && resume->frontier() >= base.limits.prompt_tokens
               ? static_cast<std::uint32_t>(resume->saved.tokens.size()) : base.limits.prompt_tokens;
}

std::vector<SourceCandidate> Program::hybrid_sources(const RequestBasePlan& base, const ResumeState* resume) {
    SourceCandidate root;
    waiting_for_ssd_ = false;
    if (!prefix_) { return {root}; }
    // Retire device transfers only. A sibling's promotion may have
    // landed during this scan and must wake the next one.
    prefix_->poll();
    auto& index = prefix_->index();
    auto match = usable_prefixes(base, resume);
    if (prefix_->await_extended_capture(match.path, base.prompt->token_ids)) { match = usable_prefixes(base, resume); }
    const auto filling = [](const pc::MatchCandidate& c) { return c.filling_blocks != 0; };
    if (prefix_->prefetch_landing() && std::any_of(match.candidates.begin(), match.candidates.end(), filling)) {
        // A batch takes milliseconds, and skipping it would pick a
        // shallower source.
        prefix_->await_prefetch();
        match = usable_prefixes(base, resume);
    }
    std::erase_if(match.candidates, filling);
    root.cached_block_tokens = static_cast<std::uint32_t>(match.path.size()) * pc::kBlockTokens;
    std::optional<std::size_t> chosen;
    if (!match.candidates.empty()) { chosen = index.choose(match, source_limit(base, resume)).candidate; }
    if (!resume && await_sibling(base, chosen ? match.candidates[*chosen].frontier : 0U)) { return {}; }
    if (!chosen) { return {root}; }
    const auto& c = match.candidates[*chosen];
    if (c.ssd_bytes) {
        const auto promotion = prefix_->promote(c.snapshot);
        if (promotion == pc::SsdTier::Promotion::Pending) {
            waiting_for_ssd_ = true;
            return {};
        }
        if (promotion == pc::SsdTier::Promotion::Unavailable) { return {root}; }
    }
    auto quote = std::make_shared<PrefixQuote>();
    quote->snapshot = c.snapshot;
    quote->path.assign(match.path.begin(), match.path.begin() + c.path_blocks);
    return {{.reused_tokens = c.frontier, .reuse_path = PrefixReusePath::HybridSnapshot,
             .cached_block_tokens = root.cached_block_tokens, .quote = std::move(quote)}, root};
}

// No sources: the Engine asks again at each of that lane's prompt calls.
bool Program::await_sibling(const RequestBasePlan& base, std::uint32_t reuse) {
    const auto& prompt = *base.prompt;
    if (plan_.lanes < 2 || coalesce_wait_ <= 0.0 || !prompt.reusable || !base.options.allow_prefix_reuse ||
        base.gate.undecided() || base.gate.cut()) {
        return false;
    }
    std::array<pc::SiblingPrompt, kMaxLanes> siblings;
    std::size_t count = 0;
    for (std::uint32_t i = 0; i < lanes_.size(); ++i) {
        const auto& l = lanes_[i];
        // A replay plans no snapshot of its prompt, and a gate may still rewind one.
        if (!l.active || l.replay_end || l.processed >= l.prompt || !l.prefix.identity || l.gate.undecided() || l.gate.cut()) { continue; }
        const auto& own   = *l.prefix.identity;
        siblings[count++] = {.keys = {std::span<const TokenId>(l.tokens).first(l.prompt), own.block_hashes, own.block_extras},
                             .lane = i, .computed = l.processed, .captured = std::max(l.prefix.base, l.prefix.captured),
                             .taps = l.prefix.taps, .placed = true};
    }
    const auto wait = pc::sibling_wait({prompt.token_ids, prompt.block_hashes, prompt.block_extras}, reuse,
                                       std::span(siblings).first(count), prefix_->index().config().cost,
                                       {.limit_seconds = coalesce_wait_, .snapshot_seconds = snapshot_seconds_}, plan_.mtp,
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

std::optional<std::uint32_t> Program::hybrid_prefetch(const RequestBasePlan& base, bool spare_only) {
    if (!prefix_ || !base.prompt) { return 0; }
    if (has_context_transaction() || prefix_->restore_open()) { return {}; }
    prefix_->poll();
    if (prefix_->prefetch_landing()) { return {}; }
    auto match = usable_prefixes(base, nullptr);
    std::erase_if(match.candidates, [](const pc::MatchCandidate& c) { return c.filling_blocks != 0; });
    const auto chosen = prefix_->index().choose(match, base.limits.prompt_tokens).candidate;
    if (!chosen) { return 0; }
    const auto& c = match.candidates[*chosen];
    if (c.ssd_bytes) {
        // Its Device copy follows once the promotion has landed.
        const auto promotion = prefix_->promote(c.snapshot);
        if (promotion == pc::SsdTier::Promotion::Pending) { return {}; }
        if (promotion == pc::SsdTier::Promotion::Unavailable) { return 0; }
    }
    if (!c.host_only_blocks) { return 0; }
    constexpr std::uint32_t kBatchPages = 256; // about 70 MB on INT8 KV
    return prefix_->prefetch(std::span(match.path).first(c.path_blocks), kBatchPages, spare_only);
}

void Program::hybrid_hold_queue(std::span<const RequestBasePlan* const> queue,
                                std::span<const ResumeState* const> resumes) {
    if (!prefix_) { return; }
    if (queue.size() != resumes.size()) { throw std::logic_error("missing Nano queue resume entries"); }
    auto& index = prefix_->index();
    std::array<pc::SnapshotRef, pc::kMaxQueueHolds> holds;
    std::size_t count = 0;
    for (std::size_t i = 0; i < queue.size() && count < holds.size(); ++i) {
        const auto* base = queue[i];
        if (!base || !base->prompt) { continue; }
        const auto match = usable_prefixes(*base, resumes[i]);
        if (const auto chosen = index.choose(match, source_limit(*base, resumes[i])).candidate) {
            holds[count++] = match.candidates[*chosen].snapshot;
        }
    }
    const auto now = std::chrono::steady_clock::now();
    std::erase_if(tool_holds_, [&](const ToolHold& hold) {
        if (hold.deadline <= now) { prefix_->forget_capture(hold.capture); }
        return hold.deadline <= now;
    });
    for (auto& hold : tool_holds_) {
        const auto result = prefix_->capture_result(hold.capture);
        hold.applied = result.has_value();
        if (result && index.valid(result->snapshot) && count < holds.size()) { holds[count++] = result->snapshot; }
    }
    index.set_queue_holds(std::span(holds).first(count));
}

void Program::hybrid_hold_continuation(std::chrono::steady_clock::time_point deadline) {
    const auto capture = std::exchange(finished_capture_, 0);
    if (!prefix_ || !capture) { return; }
    const auto at = std::find_if(tool_holds_.begin(), tool_holds_.end(),
                                 [&](const ToolHold& hold) { return hold.deadline > deadline; });
    tool_holds_.insert(at, ToolHold{.capture = capture, .deadline = deadline});
    if (tool_holds_.size() > pc::kMaxQueueHolds) {
        prefix_->forget_capture(tool_holds_.back().capture);
        tool_holds_.pop_back();
    }
    ++tool_call_holds_;
}

bool Program::hybrid_holds_stale() const noexcept {
    const auto now = std::chrono::steady_clock::now();
    return std::any_of(tool_holds_.begin(), tool_holds_.end(), [&](const ToolHold& hold) {
        return hold.deadline <= now || (!hold.applied && prefix_->capture_result(hold.capture));
    });
}

bool Program::hybrid_reclaim(runtime::ContextResourceUsage shortage) {
    if (!prefix_ || !shortage.main_kv_pages) { return false; }
    const auto before = pool_->available_pages();
    prefix_->poll();
    prefix_->index().evict_device_blocks(shortage.main_kv_pages);
    return pool_->available_pages() > before;
}

bool Program::make_room(std::uint32_t pages) {
    // The pool grows out of the expert frames before a cached page without a host copy goes. Pages that a later hit can
    // restore from the host make way first.
    if (kv_) {
        while (prefix_ && pool_->available_pages() < pages) {
            const auto before = pool_->available_pages();
            prefix_->poll();
            prefix_->index().evict_backed_device_blocks(pages - before);
            if (pool_->available_pages() <= before && !prefix_->settle_oldest_transfer()) { break; }
        }
        if (grow_pages(pages)) { return true; }
    }
    while (pool_->available_pages() < pages) {
        if (prefix_ && (hybrid_reclaim({.main_kv_pages = pages - pool_->available_pages()}) ||
                        prefix_->settle_oldest_transfer())) { continue; }
        return grow_pages(pages);
    }
    return true;
}

void Program::restore_prefix(Lane& l, std::uint32_t slot, const SourceCandidate& source, bool resumed) {
    const auto& quote = *source.quote;
    auto& index = prefix_->index();
    const auto frontier = source.reused_tokens;
    const bool tail = frontier % pc::kBlockTokens != 0;
    std::vector<int> numbers;
    numbers.reserve(quote.path.size() + 1);
    l.pages.resize(quote.path.size()); // borrowed full pages have no private lease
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
        const auto ticket = prefix_->submit_restore();
        prefix_->order_after_restore(ticket, device_.stream);
    } catch (...) {
        prefix_->fail_restore();
        throw;
    }
    for (const auto node : quote.path) {
        numbers.push_back(static_cast<int>(pool_->page_number(prefix_->page(index.node(node).device_id))));
    }
    if (tail) { numbers.push_back(static_cast<int>(pool_->page_number(l.pages.back().handle()))); }
    auto* row = static_cast<int*>(plan_.pages.bind(backing_).data) + slot * plan_.pages_per_lane;
    upload_pinned(row, numbers.data(), numbers.size() * sizeof(int), device_.stream);
    l.processed = l.prefix.base = frontier;
    l.prefix.resume = quote.snapshot;
    l.prefix.path = quote.path;
    index.note_hit(quote.snapshot, !resumed);
    if (resumed) { return; }
    ++prefix_->counters().admissions;
    prefix_->counters().reused_tokens += frontier;
}

void Program::capture_prefix(Lane& l, std::uint32_t slot) {
    auto& p = l.prefix;
    if (!p.identity || p.taps.empty() || p.taps.front().position != l.processed) { return; }
    const auto tap = p.taps.front();
    p.taps.erase(p.taps.begin());
    capture_state(l, slot, tap.boundary ? pc::SnapshotKind::Boundary : pc::SnapshotKind::Tap);
}

bool Program::captures_generated(const Lane& l, std::uint32_t gain) const noexcept {
    const auto& p = l.prefix;
    return prefix_ && plan_.free_resume && p.identity && !l.replay_end && l.processed >= l.prompt &&
           l.tokens.size() == l.processed + std::size_t{1} && !l.gate.undecided() && !l.gate.cut() &&
           // A full page still lacks its last draft row (start_binding).
           !(plan_.mtp && l.processed % pc::kBlockTokens == 0) && l.processed >= std::max(p.base, p.captured) + gain;
}

void Program::capture_generated(Lane& l, std::uint32_t slot, std::uint32_t gain) {
    if (!captures_generated(l, gain)) { return; }
    auto& p = l.prefix;
    const std::span<const TokenId> ledger(l.tokens);
    p.cut_extras = p.identity->ledger_extras(ledger, plan_.mtp);
    p.cut_hashes = pc::block_lookup_hashes(ledger, p.cut_extras);
    capture_state(l, slot, pc::SnapshotKind::Endpoint);
    // The lane's pages go back to the pool next.
    prefix_->order_page_reuse(l.pages);
}

void Program::capture_state(Lane& l, std::uint32_t slot, pc::SnapshotKind kind) {
    auto& p = l.prefix;
    if (flags_ && static_cast<int*>(flags_->data())[slot]) { return; }
    prefix_->poll();
    auto& index = prefix_->index();
    const auto k = l.processed / pc::kBlockTokens;
    while (p.path.size() < k) {
        const auto i = p.path.size();
        const auto parent = p.path.empty() ? pc::NodeRef{} : p.path.back();
        const auto block = std::span<const TokenId>(l.tokens).subspan(i * pc::kBlockTokens, pc::kBlockTokens);
        const auto& extras = p.cut_extras.empty() ? p.identity->block_extras : p.cut_extras;
        const auto& hashes = p.cut_hashes.empty() ? p.identity->block_hashes : p.cut_hashes;
        const auto r = prefix_->insert_block(parent, hashes[i], block,
                                             extras.empty() ? 0 : extras[i], l.pages[i]);
        p.path.push_back(r.node);
        if (!r.device_attached && index.node(r.node).device == pc::CopyState::Resident) {
            const auto shared = prefix_->page(index.node(r.node).device_id);
            const int page = static_cast<int>(pool_->page_number(shared));
            auto* row = static_cast<int*>(plan_.pages.bind(backing_).data) + slot * plan_.pages_per_lane;
            upload_pinned(row + i, &page, sizeof(page), device_.stream);
            prefix_->order_page_reuse(std::span<const DeviceKVPageLease>(&l.pages[i], 1));
            (void)l.pages[i].release();
        }
    }
    paged::PrefixCache::Capture capture;
    const auto id = capture.id = ++next_capture_;
    if (k) { capture.anchor = p.path.back(); }
    capture.frontier = l.processed;
    capture.tail.assign(l.tokens.begin() + k * pc::kBlockTokens, l.tokens.begin() + l.processed);
    if (!capture.tail.empty()) { capture.tail_page = l.pages[k].handle(); }
    capture.kind = kind;
    capture.claim = index.estimate_priority(std::max(p.base, p.captured), l.processed, !capture.tail.empty());
    capture.supersedes = p.resume;
    if (prefix_->capture(slot, std::move(capture), p.path, device_.stream)) {
        p.captured = l.processed;
        p.resume.reset();
        // No later lane write may race the image and partial-page
        // reads. The remaining immutable block transfers can overlap.
        for (auto event : prefix_->capture_events(id)) {
            CUDA_CHECK(cudaStreamWaitEvent(device_.stream, event, 0));
        }
        if (p.latest) { prefix_->forget_capture(p.latest); }
        p.latest = id;
    }
}

void Program::release_prefix(Lane& l) noexcept {
    if (!l.prefix.path.empty()) { prefix_->index().release_path(l.prefix.path); }
    if (l.prefix.latest) { prefix_->forget_capture(l.prefix.latest); }
    const auto captured = std::min(l.prefix.captured, l.prompt); // prompt tokens only
    if (captured > l.prefix.base) { l.cached += captured - l.prefix.base; }
    l.prefix = {};
}

CacheStats Program::hybrid_stats() const noexcept {
    CacheStats out;
    if (!prefix_) { return out; }
    const runtime::prefix_cache::PrefixIndexStats s = prefix_->index().stats();
    const runtime::paged_prefix::PrefixCacheCounters& c          = prefix_->counters();
    out.nodes                   = s.nodes;
    out.snapshots               = s.snapshots;
    out.device_resident_blocks  = s.device_resident_blocks;
    out.device_evictable_blocks = s.device_evictable_blocks;
    out.host_slabs              = s.host_slab_limit; // in service now (host_free_slabs' bound): a resize moves it
    out.host_free_slabs         = s.host_free_slabs;
    out.host_slab_bytes         = prefix_->host_layout().slab_bytes;
    out.snapshot_hits           = s.snapshot_hits;
    out.reused_tokens           = c.reused_tokens;
    out.blocks_inserted         = c.blocks_inserted;
    out.blocks_reattached       = c.blocks_reattached;
    out.blocks_duplicate        = c.blocks_duplicate;
    out.taps_created            = c.taps_created;
    out.taps_skipped            = c.taps_skipped;
    out.prefetched_blocks       = c.prefetched_blocks;
    out.tool_call_holds         = tool_call_holds_;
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
    out.ssd = runtime::prefix_cache::ssd_tier_stats(prefix_->ssd(), s, prefix_->host_layout().slab_bytes,
                                                    prefix_->index().config().ssd_slabs);
    return out;
}

std::vector<std::byte> Program::gate_scores() const {
    if (!plan_.dynamic_ablation) { return {}; }
    return ablate::save_gate_scores(*model_.gate, gate_table_);
}

pc::PersistResult Program::attach_prefix_file(const std::filesystem::path& path, std::string fingerprint,
                                               const StartupObserver& observer) {
    if (!prefix_) { throw std::logic_error("prefix persistence requires a host cache"); }
    const auto result = prefix_->load(path, fingerprint, observer, [this](std::span<const std::byte> bytes) noexcept {
        if (plan_.dynamic_ablation) { (void)ablate::load_gate_scores(*model_.gate, bytes, gate_table_); }
    });
    prefix_file_ = path;
    fingerprint_ = std::move(fingerprint);
    saved_writes_ = prefix_->counters().host_write_bytes;
    return result;
}

std::optional<pc::PersistResult> Program::save_prefix_cache_now(const CancellationView& abandoned) {
    if (!prefix_ || prefix_file_.empty()) { return {}; }
    auto* ssd = prefix_->ssd();
    if (ssd && !ssd->kept()) { ssd = nullptr; }
    if (!pc::periodic_save_due(prefix_->counters().host_write_bytes, saved_writes_, ssd)) { return {}; }
    CUDA_CHECK(cudaStreamSynchronize(device_.stream));
    prefix_->drain();
    const auto writes = prefix_->counters().host_write_bytes;
    const auto revision = ssd ? ssd->manifest_revision() : 0;
    auto result = prefix_->save(prefix_file_, fingerprint_, abandoned, gate_scores());
    if (result.ok) {
        saved_writes_ = writes;
        if (ssd) { ssd->manifest_committed(revision); }
    }
    return result;
}

void Program::shutdown_cleanup() noexcept {
    fail_all_cleanup();
    save_expert_state(true);
    if (!prefix_ || prefix_file_.empty() || saved_prefix_) { return; }
    if (!save_control_.begin()) {
        saved_prefix_ = pc::PersistResult{.message = "abandoned before it began"};
        return;
    }
    try {
        CUDA_CHECK(cudaStreamSynchronize(device_.stream));
        prefix_->drain();
        saved_prefix_ = prefix_->save(prefix_file_, fingerprint_,
                                      CancellationView([this] { return save_control_.abandoned(); }), gate_scores());
    } catch (const std::exception& e) {
        saved_prefix_ = pc::PersistResult{.message = e.what()};
    } catch (...) {
        saved_prefix_ = pc::PersistResult{.message = "prefix cache shutdown failed"};
    }
    save_control_.end(saved_prefix_->ok);
}

} // namespace infernix::models::mistral5
