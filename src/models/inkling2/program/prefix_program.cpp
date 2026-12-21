#include "models/inkling2/program/program_impl.h"
#include "runtime/prefix_cache/periodic_save.h"

namespace infernix::models::inkling2::detail {

runtime::prefix_cache::PersistResult ProgramImpl::attach_prefix_cache_file(const std::filesystem::path& path, std::string fingerprint, const StartupObserver& observer) {
        if (!prefix_) { return {.message = "the prefix cache is not enabled"}; }
        if (path.empty()) { throw std::invalid_argument("prefix cache file path is empty"); }
        // The turn scores of --dynamic-ablation come back with the cache (gate_scores): the conversations it holds need no
        // probe of the turns they were read for.
        runtime::prefix_cache::PersistResult loaded = prefix_->load(
            path, fingerprint, observer, [this](std::span<const std::byte> bytes) { take_gate_scores(bytes); });
        prefix_file_         = path;
        prefix_fingerprint_  = std::move(fingerprint);
        prefix_saved_writes_ = prefix_->counters().host_write_bytes;
        return loaded;
    }

std::optional<runtime::prefix_cache::PersistResult> ProgramImpl::save_prefix_cache_now(const CancellationView& abandoned) {
    runtime::prefix_cache::SsdTier* const kept =
        prefix_ && prefix_->ssd() != nullptr && prefix_->ssd()->kept() ? prefix_->ssd() : nullptr;
    if (!prefix_ || prefix_file_.empty() ||
        !runtime::prefix_cache::periodic_save_due(prefix_->counters().host_write_bytes, prefix_saved_writes_, kept)) {
        return std::nullopt;
    }
    CUDA_CHECK(cudaStreamSynchronize(device_.stream));
    prefix_->drain();
    // Withdrawn entries another lane pinned never reach the file (hybrid-prefix-cache-spec §7.8): the SSD transfers
    // land first (their pins drop), then the withdrawal is retried. An entry a lane still pins defers the save; the
    // cache stays dirty for the next one.
    if (!runtime::prefix_cache::settle_for_save(prefix_->index(), prefix_->ssd(), prefix_withdrawal_)) {
        return std::nullopt;
    }
    const std::uint64_t written  = prefix_->counters().host_write_bytes;
    const std::uint64_t manifest = kept != nullptr ? kept->manifest_revision() : 0;
    runtime::prefix_cache::PersistResult saved =
        prefix_->save(prefix_file_, prefix_fingerprint_, abandoned, gate_scores());
    if (saved.ok) {
        prefix_saved_writes_ = written;
        if (kept != nullptr) { kept->manifest_committed(manifest); }
        ++prefix_saves_;
    }
    return saved;
}

void ProgramImpl::save_prefix_cache_for_shutdown() noexcept {
    if (!prefix_ || prefix_file_.empty()) { return; }
    try {
        CUDA_CHECK(cudaStreamSynchronize(device_.stream));
        prefix_->drain();
        (void)runtime::prefix_cache::settle_for_save(prefix_->index(), prefix_->ssd(), prefix_withdrawal_);
        const PrefixCacheSaveControl& control = o_.prefix_save;
        if (!control.begin()) {
            prefix_shutdown_save_ = runtime::prefix_cache::PersistResult{.message = "abandoned before it began"};
            return;
        }
        struct Ended {
            const PrefixCacheSaveControl& control;
            bool saved = false;
            ~Ended() { control.end(saved); }
        } ended{control};
        prefix_shutdown_save_ =
            prefix_->save(prefix_file_, prefix_fingerprint_, CancellationView([&control] { return control.abandoned(); }),
                          gate_scores());
        ended.saved = prefix_shutdown_save_->ok;
    } catch (const std::exception& error) {
        prefix_shutdown_save_ = runtime::prefix_cache::PersistResult{.message = error.what()};
    } catch (...) { prefix_shutdown_save_ = runtime::prefix_cache::PersistResult{.message = "unknown error"}; }
}

void ProgramImpl::hold_queue(std::span<const RequestBasePlan* const> queue, std::span<const ResumeState* const> resumes) {
    if (!prefix_ || prefix_failed_) { return; }
    if (resumes.size() != queue.size()) { throw std::logic_error("Inkling 2: queue holds need one resume entry a request"); }
    namespace pc                = runtime::prefix_cache;
    pc::PrefixCacheIndex& index = prefix_->index();
    std::vector<pc::SnapshotRef> holds;
    for (std::size_t entry = 0; entry < queue.size() && holds.size() < pc::kMaxQueueHolds; ++entry) {
        const RequestBasePlan* base = queue[entry];
        if (base == nullptr || base->impl_ == nullptr || !base->impl_->reuse) { continue; }
        const BasePlanImpl& b    = *base->impl_;
        const ResumeStateImpl* r = ContractAccess::resume_impl(resumes[entry]);
        const std::vector<TokenId>& tokens = r != nullptr ? r->lane.tokens : b.tokens;
        const auto n = r != nullptr ? std::min<std::uint32_t>(static_cast<std::uint32_t>(tokens.size()), r->target + 1U)
                                    : static_cast<std::uint32_t>(tokens.size());
        pc::MatchResult match = index.match(tokens, r != nullptr ? r->lane.prefix.hashes : b.block_hashes,
                                            r != nullptr ? r->lane.prefix.extras : b.block_extras, n);
        const auto spans = image_spans(r != nullptr ? r->lane.images : b.images);
        std::erase_if(match.candidates, [&](const pc::MatchCandidate& c) { return excluded(spans, c.frontier); });
        if (match.candidates.empty()) { continue; }
        if (r != nullptr) {
            const auto deepest = std::max_element(match.candidates.begin(), match.candidates.end(),
                                                  [](const pc::MatchCandidate& a, const pc::MatchCandidate& c) {
                                                      return a.frontier < c.frontier;
                                                  });
            holds.push_back(deepest->snapshot);
        } else if (const pc::AdmissionChoice choice = index.choose(match, n); choice.candidate) {
            holds.push_back(match.candidates[*choice.candidate].snapshot);
        }
    }
    index.set_queue_holds(holds);
}

HybridPrefixCacheStats ProgramImpl::prefix_stats() const noexcept {
    HybridPrefixCacheStats out;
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
    out.ssd = runtime::prefix_cache::ssd_tier_stats(prefix_->ssd(), s, prefix_->host_layout().slab_bytes,
                                                    prefix_->index().config().ssd_slabs);
    return out;
}

void ProgramImpl::order_after_cache(const CallPlan& call) {
    for (std::uint32_t lane = 0; lane < lanes_.size(); ++lane) {
        if (std::find(call.lane.begin(), call.lane.end(), static_cast<std::int32_t>(lane)) == call.lane.end()) { continue; }
        Lane::Prefix& p = lanes_[lane].prefix;
        if (p.restore) {
            prefix_->order_after_restore(*p.restore, device_.stream);
            p.restore.reset();
        }
        if (p.capture != 0) {
            for (const cudaEvent_t event : prefix_->capture_events(p.capture)) {
                CUDA_CHECK(cudaStreamWaitEvent(device_.stream, event, 0));
            }
            p.capture = 0;
        }
    }
}

void ProgramImpl::publish_prefill(std::uint32_t idx) {
    Lane& lane = lanes_[idx];
    namespace pc     = runtime::prefix_cache;
    Lane::Prefix& p  = lane.prefix;
    if (!prefix_ || !p.reuse || prefix_failed_) { return; }
    const std::uint32_t end = lane.processed;
    publish_blocks(idx, end);
    if (!p.reuse) { return; }
    // Each tap the call reached: at its own position when the image serves it, else (a flexible tap the call passed)
    // at the call's end; never the prompt's last position (one token is always prefilled).
    const auto n = static_cast<std::uint32_t>(lane.prompt_tokens);
    while (!p.taps.empty() && p.taps.front().position <= end) {
        const pc::PlannedTap tap = p.taps.front();
        p.taps.erase(p.taps.begin());
        std::uint32_t F = tap.position + capture_reach() >= end ? tap.position : end;
        F               = std::min(F, n - 1U);
        if (F <= p.base || std::find(p.frontiers.begin(), p.frontiers.end(), F) != p.frontiers.end()) { continue; }
        if (F != tap.position && excluded(image_spans(lane.images), F)) { continue; } // moved into an image
        capture_tap(idx, F, tap.boundary ? pc::SnapshotKind::Boundary : pc::SnapshotKind::Tap);
    }
}

void ProgramImpl::publish_blocks(std::uint32_t idx, std::uint32_t end) {
    Lane& lane = lanes_[idx];
    namespace pc     = runtime::prefix_cache;
    Lane::Prefix& p  = lane.prefix;
    if (unpackable_.p != nullptr) {
        CUDA_CHECK(cudaMemcpyAsync(&unpackable_seen_[idx], static_cast<std::uint32_t*>(unpackable_.p) + idx, 4,
                                   cudaMemcpyDeviceToHost, device_.stream));
        CUDA_CHECK(cudaStreamSynchronize(device_.stream));
        if (unpackable_seen_[idx] != kNoPosition) {
            p.reuse = false;
            return;
        }
    }
    LaneKv& kv        = kv_lanes_[idx];
    const auto blocks = std::min<std::size_t>(end / pc::kBlockTokens, p.hashes.size());
    while (p.path.size() < blocks) {
        const std::size_t bi     = p.path.size();
        const pc::NodeRef parent = p.path.empty() ? pc::NodeRef{} : p.path.back();
        const std::span<const TokenId> tokens(lane.tokens.data() + bi * pc::kBlockTokens, pc::kBlockTokens);
        const pc::InsertResult r = prefix_->insert_block(parent, p.hashes[bi], tokens,
                                                         p.extras.empty() ? 0U : p.extras[bi], kv.pages[bi]);
        p.path.push_back(r.node); // pinned for the lane (insert_block), its Device copy held
        if (r.device_attached) {
            p.published.push_back(r.node);
        } else if (const pc::NodeView view = prefix_->index().node(r.node); view.device == pc::CopyState::Resident) {
            // An identical block another lane maps (the same key: the same bits): the row names its page and the
            // lane's own goes back to the pool, so one block never holds two pages. The calls before read the lane's
            // page; the row's publication runs after them on the compute stream.
            const DeviceKVPageHandle shared = prefix_->page(view.device_id);
            tables_->publish(kv_rows_[idx].handle(), static_cast<std::uint32_t>(bi),
                             std::span<const DeviceKVPageHandle>(&shared, 1), device_.stream);
            prefix_->order_page_reuse(std::span<const DeviceKVPageLease>(&kv.pages[bi], 1));
            (void)kv.pages[bi].release();
        }
    }
}

void ProgramImpl::capture_tap(std::uint32_t idx, std::uint32_t F, runtime::prefix_cache::SnapshotKind kind, bool resume_point) {
    Lane& lane = lanes_[idx];
    namespace pc     = runtime::prefix_cache;
    Lane::Prefix& p  = lane.prefix;
    const std::uint32_t k = F / pc::kBlockTokens;
    if (p.path.size() < k) { return; } // its blocks are not all published (cannot happen past publish_prefill)
    // --dynamic-ablation: a snapshot within the first block is keyed by its tokens alone (no block key carries the
    // cut's tag), so a Cut request takes none: a stock request could bind it.
    if (k == 0 && lane.gate == Lane::Gate::Cut) { return; }
    runtime::paged_prefix::PrefixCache::Capture c;
    c.id       = ++capture_ids_;
    c.anchor   = k > 0 ? p.path[k - 1] : pc::NodeRef{};
    c.frontier = F;
    c.tail.assign(lane.tokens.begin() + static_cast<std::ptrdiff_t>(k) * pc::kBlockTokens,
                  lane.tokens.begin() + F);
    if (!c.tail.empty()) {
        // The lane's page of block k: its own, or the cache's once the block was published.
        const DeviceKVPageLease& own = kv_lanes_[idx].pages[k];
        c.tail_page = own.valid() ? own.handle()
                                  : prefix_->page(prefix_->index().node(p.path[k]).device_id);
    }
    c.kind = kind;
    // Valued against the nearest snapshot below it on the path (its base, or an earlier tap or cached snapshot).
    std::uint32_t below = p.base;
    for (const std::uint32_t f : p.frontiers) {
        if (f < F) { below = std::max(below, f); }
    }
    c.claim = resume_point ? pc::kResumePointClaim : prefix_->index().estimate_priority(below, F, !c.tail.empty());
    // The lane's first accepted prompt capture supersedes the snapshot it resumed from (as Qwen3.8-Flash-Next's
    // binding does), once it publishes (PrefixCache::poll): the lineage resumes from the newer state, and the source
    // serves only a request diverging before it, so it goes first when the Host tier is full. Without this, the
    // source's hits outranked the new snapshot and a full tier evicted the lineage's newest state at every turn
    // (agentic sessions resumed turns back, 2026-12-02). The lane's later captures stay retained beside it (where
    // edits and side calls over the history diverge); a pause's endpoint, keyed for its own resume, supersedes none.
    const bool supersedes = !resume_point && p.resume.has_value();
    if (supersedes) { c.supersedes = p.resume; }
    const std::uint64_t id = c.id;
    // The path's Device-only blocks go to the Host tier behind the image (the lane's next call waits only for the
    // image).
    if (prefix_->capture(idx, std::move(c), std::span<const pc::NodeRef>(p.path).first(k), device_.stream)) {
        if (supersedes) { p.resume.reset(); }
        p.capture = id;
        p.captures.push_back(id);
        p.frontiers.push_back(F);
        // cache_created_prompt_tokens counts the prompt a later request can resume from: a pause's endpoint past
        // the prompt is keyed for its own resume only (pause_keys), so it makes none of the prompt reusable.
        if (!resume_point || F <= lane.prompt_tokens) { p.deepest_capture = std::max(p.deepest_capture, F); }
    }
}

void ProgramImpl::release_prefix(std::uint32_t idx, bool pausing) noexcept {
    Lane& lane = lanes_[idx];
    if (!prefix_) { return; }
    Lane::Prefix& p = lane.prefix;
    try {
        // Only the lane's next call waits for its copies (order_after_cache), and a lane released before one (a
        // request cancelled or failed after its binding, or one that ends at its prompt call) may still have a
        // restore landing in its image and tail page or a capture reading its image: the next binding of the lane
        // writes the image on the compute stream (the cold start's zeroing, a restore that follows the compute
        // stream, its first call) and its pages go back to the pool below, so the compute stream waits for both
        // here (free once they have landed), as Qwen3.5's and Flash-Next's lane releases do.
        if (p.restore) { prefix_->order_after_restore(*p.restore, device_.stream); }
        for (const cudaEvent_t event : prefix_->capture_events(p.capture)) {
            CUDA_CHECK(cudaStreamWaitEvent(device_.stream, event, 0));
        }
        if (!p.path.empty()) { prefix_->index().release_path(p.path); }
        // The Host writes and captures that have landed since (an earlier request's, which a request that reuses
        // nothing never polled before its release) publish now, as Qwen4's lane release does.
        prefix_->poll();
        // A lane released (cancelled) after a stalled MoE call and before the next check: what it published may
        // hold the incomplete expert output, so it goes too (the word stays set for check_moe_error, which fails
        // the other lanes the call may have reached).
        if (moe_error_ != nullptr && *static_cast<volatile std::uint32_t*>(moe_error_) != 0) { p.withdraw = true; }
        if (p.withdraw && (!p.published.empty() || !p.captures.empty())) {
            // What another lane still maps stays in prefix_withdrawal_ and goes at a later release or save; the
            // cache file is rewritten at its next save, and deleted now when a save since the binding may hold
            // what the request published (as Flash-Next's and Qwen3.5's withdrawals).
            prefix_->drain();
            prefix_withdrawal_.nodes.insert(prefix_withdrawal_.nodes.end(), p.published.begin(), p.published.end());
            for (const std::uint64_t id : p.captures) {
                if (const auto r = prefix_->capture_result(id); r && r->created) {
                    prefix_withdrawal_.snapshots.push_back(r->snapshot);
                }
            }
            if (!prefix_file_.empty()) {
                prefix_saved_writes_ = ~std::uint64_t{0};
                if (prefix_saves_ != p.saves) {
                    std::error_code ignored;
                    std::filesystem::remove(prefix_file_, ignored);
                }
            }
        }
        const bool withdrew = p.withdraw && (!p.published.empty() || !p.captures.empty());
        const std::uint32_t removed =
            prefix_withdrawal_.empty() ? 0U : prefix_->index().withdraw(prefix_withdrawal_);
        if (withdrew && o_.diagnostics.callback) {
            const std::size_t waiting = prefix_withdrawal_.nodes.size() + prefix_withdrawal_.snapshots.size();
            const std::string text = "Inkling 2: withdrew " + std::to_string(removed) +
                                     " prefix-cache entries a failed request published" +
                                     (waiting != 0 ? "; " + std::to_string(waiting) +
                                                         " go once other requests release them"
                                                   : std::string());
            report(DiagnosticLevel::Warning, text.c_str()); // never throws (RX-1000)
        }
        if (!pausing) {
            for (const std::uint64_t id : p.captures) { prefix_->forget_capture(id); }
        }
    } catch (...) {
        // Emptied once no lane maps it (release); until then nothing is reused or published.
        prefix_failed_ = true;
    }
    p = Lane::Prefix{};
}

} // namespace infernix::models::inkling2::detail
