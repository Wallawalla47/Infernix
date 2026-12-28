#include "models/inkling2/program/program_impl.h"

namespace infernix::models::inkling2::detail {

runtime::prefix_cache::PersistResult ProgramImpl::attach_prefix_cache_file(const std::filesystem::path& path, std::string fingerprint, const StartupObserver& observer) {
        if (!prefix_) { return {.message = "the prefix cache is not enabled"}; }
        // The turn scores of --dynamic-ablation come back with the cache (gate_scores): the conversations it holds need no
        // probe of the turns they were read for.
        return ledger_.attach(*prefix_, path, std::move(fingerprint), observer,
                              [this](std::span<const std::byte> bytes) { take_gate_scores(bytes); });
    }

std::optional<runtime::prefix_cache::PersistResult> ProgramImpl::save_prefix_cache_now(const CancellationView& abandoned) {
    if (!prefix_) { return std::nullopt; }
    return ledger_.save_due(*prefix_, device_.stream, abandoned, [this] { return gate_scores(); });
}

void ProgramImpl::save_prefix_cache_for_shutdown() noexcept {
    if (prefix_) { ledger_.save_at_shutdown(*prefix_, device_.stream, o_.prefix_save, [this] { return gate_scores(); }); }
}

void ProgramImpl::hold_queue(std::span<const RequestBasePlan* const> queue, std::span<const ResumeState* const> resumes) {
    if (!prefix_ || !ledger_.usable()) { return; }
    if (resumes.size() != queue.size()) { throw std::logic_error("Inkling 2: queue holds need one resume entry a request"); }
    namespace pc                = runtime::prefix_cache;
    pc::PrefixCacheIndex& index = prefix_->index();
    pc::QueueHolds holds;
    for (std::size_t entry = 0; entry < queue.size() && !holds.full(); ++entry) {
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
        // The admission's rules for a request under --dynamic-ablation: no other state would be taken (IC-D332).
        const std::optional<std::uint32_t> gate_limit = r != nullptr ? undecided_gate(r->lane) : undecided_gate(b);
        const bool cut = r != nullptr ? r->lane.gate == Lane::Gate::Cut : b.gate_cut;
        std::erase_if(match.candidates, [&](const pc::MatchCandidate& c) {
            return excluded(spans, c.frontier) || (gate_limit && c.frontier > *gate_limit) || (cut && c.path_blocks == 0);
        });
        if (match.candidates.empty()) { continue; }
        if (r != nullptr) {
            const auto deepest = std::max_element(match.candidates.begin(), match.candidates.end(),
                                                  [](const pc::MatchCandidate& a, const pc::MatchCandidate& c) {
                                                      return a.frontier < c.frontier;
                                                  });
            holds.add(deepest->snapshot);
        } else if (const pc::AdmissionChoice choice = index.choose(match, n); choice.candidate) {
            holds.add(match.candidates[*choice.candidate].snapshot);
        }
    }
    tool_holds_.apply(*prefix_, o_.reply_cache, holds);
    index.set_queue_holds(holds.refs());
}

HybridPrefixCacheStats ProgramImpl::prefix_stats() const noexcept {
    if (!prefix_) { return {}; }
    HybridPrefixCacheStats out = runtime::paged_prefix::cache_stats(*prefix_);
    out.tool_call_holds        = tool_holds_.placed();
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
    if (!prefix_ || !p.reuse || !ledger_.usable()) { return; }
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
        synchronize_seen();
        if (unpackable_seen_[idx] != kNoPosition) {
            p.reuse = false;
            return;
        }
    }
    const auto blocks = std::min<std::size_t>(end / pc::kBlockTokens, p.hashes.size());
    runtime::paged_prefix::publish_blocks(*prefix_, p, p.path, kv_lanes_[idx].pages, {lane.tokens, p.hashes, p.extras}, blocks,
                                          [&](std::size_t block, DeviceKVPageHandle shared) {
                                              tables_->publish(kv_rows_[idx].handle(), static_cast<std::uint32_t>(block),
                                                               std::span<const DeviceKVPageHandle>(&shared, 1), device_.stream);
                                          });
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
    c.claim = resume_point ? pc::kResumePointClaim : prefix_->index().estimate_priority(below, F, !c.tail.empty(), p.path);
    // The lane's first accepted prompt capture supersedes the snapshot it resumed from (as Qwen3.8-Flash-Next's
    // binding does), once it publishes (PrefixCache::poll): the lineage resumes from the newer state, and the source
    // serves only a request diverging before it, so it goes first when the Host tier is full. Without this, the
    // source's hits outranked the new snapshot and a full tier evicted the lineage's newest state at every turn
    // (agentic sessions resumed turns back, 2026-12-02). The lane's later captures stay retained beside it (where
    // edits and side calls over the history diverge). Where replies are cached, a pause's endpoint past the prompt keeps the
    // turn's start, and the reply's endpoint takes that over (PrefixCache::poll). Else it serves the pause's own resume alone.
    const bool supersedes = p.resume.has_value() && (!resume_point || (o_.reply_cache && F >= lane.prompt_tokens));
    if (supersedes) {
        c.supersedes = p.resume;
        // A reply that is its turn's only capture leaves the turn's start behind it until the next turn resumes at the reply:
        // the turn may be asked for again. So does the Engine's idle pass, which does not move the conversation on.
        c.keeps_source = prefix_->index().valid(*p.resume) &&
                         (lane.options.background || (kind == pc::SnapshotKind::Endpoint && F >= lane.prompt_tokens &&
                                                      prefix_->index().snapshot(*p.resume).frontier < lane.prompt_tokens));
        if (!c.keeps_source && prefix_->index().valid(*p.resume)) {
            const std::uint32_t from = prefix_->index().snapshot(*p.resume).frontier;
            if (from < F) { c.continuation.assign(lane.tokens.begin() + from, lane.tokens.begin() + F); }
        }
    }
    // The turn's own snapshot at its prompt's end, which took the source's place, goes once the next turn resumes at this endpoint.
    if (kind == pc::SnapshotKind::Endpoint && !lane.options.background && !p.resume && F >= lane.prompt_tokens && !p.captures.empty()) {
        c.turn_start = prefix_->turn_start(p.captures.back(), lane.prompt_tokens);
    }
    const std::uint64_t id = c.id;
    // The path's Device-only blocks go to the Host tier behind the image (the lane's next call waits only for the
    // image).
    if (prefix_->capture(idx, std::move(c), std::span<const pc::NodeRef>(p.path).first(k), device_.stream)) {
        if (supersedes && !lane.options.background) { p.resume.reset(); } // the idle pass's latest snapshot keeps the source
        // The lane's next call waits for its last snapshot (order_after_cache); one taken before it in the same call is waited for
        // here: a copy that went another way than the last one's could end after it.
        if (p.capture != 0) {
            for (const cudaEvent_t event : prefix_->capture_events(p.capture)) { CUDA_CHECK(cudaStreamWaitEvent(device_.stream, event, 0)); }
        }
        p.capture = id;
        p.captures.push_back(id);
        // An endpoint ends the lane's request: its own partial page goes back to the pool once it has been copied.
        if (kind == pc::SnapshotKind::Endpoint && F % pc::kBlockTokens != 0 && kv_lanes_[idx].pages[k].valid()) {
            prefix_->hold_tail(id, std::move(kv_lanes_[idx].pages[k]));
        }
        p.frontiers.push_back(F);
        // cache_created_prompt_tokens counts the prompt a later request can resume from: a pause's endpoint past
        // the prompt is keyed for its own resume only (ledger_keys), so it makes none of the prompt reusable.
        if (!resume_point || F <= lane.prompt_tokens) { p.deepest_capture = std::max(p.deepest_capture, F); }
    }
}

void ProgramImpl::release_prefix(std::uint32_t idx, bool pausing) noexcept {
    Lane& lane = lanes_[idx];
    if (!prefix_) { return; }
    Lane::Prefix& p = lane.prefix;
    try {
        // Only the lane's next call waits for its restore (order_after_cache), and a lane released before one (a
        // request cancelled or failed after its binding, or one that ends at its prompt call) may still have it landing
        // in its image and tail page. The next binding of the lane writes the image on the compute stream (the cold
        // start's zeroing, a restore that follows the compute stream, its first call) and its pages go back to the pool
        // below, so the compute stream waits for it here (free once it has landed), as Qwen3.5's and Flash-Next's lane
        // releases do. A capture that still reads the image holds up that binding alone (order_lane_reuse).
        if (p.restore) { prefix_->order_after_restore(*p.restore, device_.stream); }
        if (!p.path.empty()) { prefix_->index().release_path(p.path); }
        // The Host writes and captures that have landed since (an earlier request's, which a request that reuses
        // nothing never polled before its release) publish now, as Qwen4's lane release does.
        prefix_->poll();
        // A lane released (cancelled) after a stalled MoE call and before the next check: what it published may
        // hold the incomplete expert output, so it goes too (the word stays set for check_moe_error, which fails
        // the other lanes the call may have reached).
        if (moe_error_ != nullptr && *static_cast<volatile std::uint32_t*>(moe_error_) != 0) { p.withdraw = true; }
        if (p.finished && p.withdraw) {
            tool_holds_.finished_without_state(*prefix_);
        } else if (p.finished) {
            tool_holds_.finished(*prefix_, p.captures, p.source); // the captures it leaves are forgotten below
        }
        // A paused request keeps its capture ids for a withdrawal after its resume.
        const auto settled = ledger_.settle(*prefix_, p, pausing);
        if (settled.withdrew && o_.diagnostics.callback) {
            const std::string text = "Inkling 2: " + runtime::paged_prefix::CacheLedger::describe(settled);
            report(DiagnosticLevel::Warning, text.c_str()); // never throws (RX-1000)
        }
    } catch (...) {
        // Emptied once no lane maps it (release); until then nothing is reused or published.
        ledger_.fail();
    }
    p = Lane::Prefix{};
}

} // namespace infernix::models::inkling2::detail
