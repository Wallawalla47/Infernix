// Pause and replay (design §19.3.13): ProgramImpl's members declared in program_impl.h.

#include "models/qwen4/program/program_impl.h"
#include "models/qwen4/program/replay_calls.h"

namespace infernix::models::qwen4::detail {

void ProgramImpl::save_request(const Lane& lane, ResumeStateImpl& r) const {
    r.begin                   = lane.begin;
    r.decode_ns               = lane.decode_ns;
    r.decode_share_ns         = lane.decode_share_ns;
    r.vision_seconds          = settled_vision_seconds(lane);
    r.prefill_ns              = static_cast<std::uint64_t>(prompt_seconds(lane, r.vision_seconds) * 1e9);
    r.speculative             = lane.speculative;
    r.mtp_accept              = lane.mtp_accept;
    r.mtp_policy_rounds       = lane.mtp_policy_rounds;
    r.mtp_cumulative          = lane.mtp_cumulative;
    r.dflash_calibration      = lane.dflash_calibration;
    r.ngram_accept            = lane.ngram_accept;
    r.copy_cooldown           = lane.copy_cooldown;
    r.drafter_tokens          = lane.drafter_tokens;
    r.drafter_columns         = lane.drafter_columns;
    r.drafter_rounds          = lane.drafter_rounds;
    r.copyable_tokens         = lane.copyable_tokens;
    r.copyable_columns        = lane.copyable_columns;
    r.copyable_rounds         = lane.copyable_rounds;
    r.tree_gain               = lane.tree_gain;
    r.neural_tree_gain        = lane.neural_tree_gain;
    r.constraint_trace        = lane.constraint_trace;
    r.cache_at_admission      = lane.cache_at_admission;
    r.cpu_served_at_admission = lane.cpu_served_at_admission;
    r.tier_at_admission       = lane.tier_at_admission;
    r.losses_at_admission     = lane.losses_at_admission;
    r.ngram                   = lane.ngram;
    r.gate                    = lane.gate;
    r.ablation                = lane.ablation;
    r.follow                  = lane.prefix.follow;
    r.lineage_echo            = lane.prefix.lineage_echo;
    r.splits                  = lane.splits_epoch == lane.epoch ? lane.splits : std::vector<std::uint32_t>{};
}

void ProgramImpl::restore_request(Lane& lane, const ResumeStateImpl& r) {
    lane.begin                   = r.begin;
    lane.prefill_ns              = r.prefill_ns;
    lane.decode_ns               = r.decode_ns;
    lane.decode_share_ns         = r.decode_share_ns;
    lane.vision_seconds          = r.vision_seconds;
    lane.speculative             = r.speculative;
    lane.mtp_accept              = r.mtp_accept;
    lane.mtp_policy_rounds       = r.mtp_policy_rounds;
    lane.mtp_cumulative          = r.mtp_cumulative;
    lane.dflash_calibration      = r.dflash_calibration;
    lane.ngram_accept            = r.ngram_accept;
    lane.copy_cooldown           = r.copy_cooldown;
    lane.drafter_tokens          = r.drafter_tokens;
    lane.drafter_columns         = r.drafter_columns;
    lane.drafter_rounds          = r.drafter_rounds;
    lane.copyable_tokens         = r.copyable_tokens;
    lane.copyable_columns        = r.copyable_columns;
    lane.copyable_rounds         = r.copyable_rounds;
    lane.tree_gain               = r.tree_gain;
    lane.neural_tree_gain        = r.neural_tree_gain;
    lane.constraint_trace        = r.constraint_trace;
    lane.cache_at_admission      = r.cache_at_admission;
    lane.cpu_served_at_admission = r.cpu_served_at_admission;
    lane.tier_at_admission       = r.tier_at_admission;
    lane.losses_at_admission     = r.losses_at_admission;
    lane.ngram                   = r.ngram;
    lane.gate                    = r.gate;
    lane.ablation                = r.ablation;
    // Its resume point is an endpoint by kind only: the lineage is what the first binding found.
    lane.prefix.follow           = r.follow;
    lane.prefix.lineage_echo     = r.lineage_echo;
    lane.splits                  = r.splits; // lane.epoch is this binding's
    lane.splits_epoch            = lane.epoch;
}

BindingReservation ProgramImpl::bind_replay(const BasePlanImpl& b, std::uint32_t index, ResumeStateImpl& r,
                                            const QuoteImpl& quote) {
    Lane& lane = lanes_[index];
    kv_busy();
    refit_chunk_for_binding(0U);
    const auto& prompt = keyed_prompt(b, &r); // a cut request's keys are the cut's
    const qwen3_5::PreparedPromptData& ledger = ledger_of(prompt, r);
    const std::uint32_t pages = binding_pages(b, r.target + 1U);
    std::optional<PrefixSelection> selection;
    BindingStage stage = BindingStage::Taking;
    const BindingFailureGuard guard(*this, index, selection, stage);
    if (prefix_) {
        // The pause's capture lands first, so the selection can see it: that copy alone (and what the transfer
        // stream queued before it). Draining both streams here also waited for every other lane's write-through
        // and the queue head's prefetch, on each attempt, with the residents' rounds held meanwhile.
        (void)prefix_->await_capture(r.capture);
        // The Engine's choice holds: a root it chose (the deepest state's copy-on-write tail unaffordable in a full pool
        // while a root replay fits) is not traded back for the deepest state here (RX-1016). A cached source is chosen
        // again over the ledger, which revalidates it.
        const bool root_quoted = quote.prefix && !quote.prefix->snapshot;
        selection = b.reuse && !root_quoted ? prefix_select(ledger, b, index, &r) : prefix_root(ledger, b);
        if (!selection) {
            BindingReservation out;
            out.shortage.main_kv_pages = pages > pool_->available_pages() ? pages - pool_->available_pages() : 1U;
            return out;
        }
        // A state cached at the paused frontier itself leaves nothing to replay.
        selection->plan = selection->frontier < r.target
                              ? plan_replay_calls(selection->frontier, r.target, static_cast<std::uint32_t>(chunk_),
                                                  r.splits, call_cost())
                              : prefix::CallPlan{};
        prefix_pin(*selection);
        stage = BindingStage::Pinned;
    }
    lane.history       = r.history;
    lane.forced        = r.forced;
    lane.prompt_tokens = r.prompt_tokens;
    lane.rope.prompt_tokens = r.prompt_tokens;
    lane.rope.delta         = prompt.rope_delta;
    if (prompt.has_media()) {
        lane.rope.prompt.assign(prompt.positions.begin(), prompt.positions.end());
    } else {
        lane.rope.prompt.clear();
    }
    lane.state_tokens   = 0;
    lane.vision_seconds = 0;
    lane.vision_timer.reset();
    lane.tower_wait     = {};
    lane.speculative    = {};
    lane.mtp_cells      = 0;
    lane.mtp_live       = mtp_;
    lane.dflash_frontier = 0;
    lane.dflash_run      = 0;
    lane.row            = tables_->acquire(static_cast<std::int32_t>(index));
    // The items past the resume frontier are encoded again.
    std::shared_ptr<const VisionAdmission> vision;
    if (b.vision) { vision = plan_vision(ledger, selection ? selection->frontier : 0U); }
    vision_make_room(vision.get());
    if (selection) {
        lane.prefix.reuse          = b.reuse;
        lane.prefix.publish_endpoint = b.summary.publish_endpoint;
        lane.prefix.background       = b.summary.background;
        lane.prefix.hashes         = ledger.block_hashes;
        lane.prefix.extras         = prompt.block_extras;
        lane.prefix.trailing_extra = ablation_trailing_extra(prompt, r.ablation.cut());
        lane.prefix.exclusions = prefix_exclusions(prompt);
        const bool room_possible = binding_room_possible(index, selection->need);
        if (room_possible) {
            pc_make_room(selection->need);
            if (pool_->available_pages() < selection->need) { (void)grow_kv(selection->need); }
        }
        auto reservation = room_possible ? pool_->reserve(selection->need) : std::nullopt;
        if (!reservation) {
            BindingReservation out;
            out.shortage.main_kv_pages = selection->need - std::min(selection->need, pool_->available_pages());
            out.reclaim_cache          = room_possible;
            prefix_unpin(*selection);
            lane.row = KVExecutionRowLease{};
            return out;
        }
        if (vision) {
            vision_reserve(lane, vision, ledger);
            if (auto refused = vision_lend(lane, index)) {
                lane.vision.reset(); // nothing was lent
                prefix_unpin(*selection);
                lane.row = KVExecutionRowLease{};
                return std::move(*refused);
            }
        }
        const std::uint64_t restored = prefix_->counters().host_restore_bytes;
        stage = BindingStage::Activating;
        prefix_activate(lane, index, *selection, *reservation, pages, true);
        stage = BindingStage::Activated;
        lane.prefix.cached_tokens  = selection->cached_tokens;
        lane.prefix.restored_bytes = prefix_->counters().host_restore_bytes - restored;
        lane.prefix.taps.clear();
        lane.prefix.opener      = 0;
        lane.prefix.retried_tap = false;
        lane.reservation   = std::move(*reservation);
        lane.prefix.reused = selection->frontier;
        lane.calls         = selection->plan.ends;
    } else {
        if (pool_->available_pages() < pages) { (void)grow_kv(pages); }
        auto reservation = pool_->reserve(pages);
        if (!reservation) {
            BindingReservation out;
            out.shortage.main_kv_pages = pages - std::min(pages, pool_->available_pages());
            lane.row = KVExecutionRowLease{};
            return out;
        }
        if (vision) {
            vision_reserve(lane, vision, ledger);
            if (auto refused = vision_lend(lane, index)) {
                lane.vision.reset(); // nothing was lent
                lane.row = KVExecutionRowLease{};
                return std::move(*refused);
            }
        }
        lane.pages.clear();
        lane.pages.reserve(pages);
        pool_->materialize(*reservation, pages, lane.pages);
        lane.reservation = std::move(*reservation);
        tables_->publish(lane.row.handle(), 0, std::span<const DeviceKVPageLease>(lane.pages), device_.stream);
        reset_slot(index);
        lane.calls = plan_replay_calls(0, r.target, static_cast<std::uint32_t>(chunk_), r.splits, call_cost()).ends;
    }
    lane.next_call = 0;
    clear_prompt_uses(lane);
    // A lane that decodes at once needs its proposer now; a replay's is built at its last call (build_proposer).
    lane.proposer.reset();
    lane.prompt = b.prompt; // whose listings the proposer indexes
    if (lane.state_tokens >= r.target) { build_proposer(lane); }
    lane.sampling = b.sampling;
    bind_token_counts(lane, index);
    *nonfinite_flag(index)  = 0;
    *unpackable_flag(index) = 0;
    lane.sampling.nonfinite = nonfinite_flag(index);
    rebuild_token_counts(lane);
    lane.readout.clear(); // the prompt's readout was delivered before the pause
    lane.constraint = b.constraint;
    lane.constraint_round.clear();
    lane.epoch = ++next_epoch_;
    restore_request(lane, r);
    ablation_bind(lane, index, b, &r);
    CUDA_CHECK(cudaMemsetAsync(static_cast<std::byte*>(gate_stats_.p) + kGateStatsBytes * index, 0, kGateStatsBytes,
                               device_.stream));
    lane.extent      = b.positions;
    lane.prefill_end = r.target;
    // The cached state may reach the paused frontier itself: then nothing replays.
    lane.replay = lane.state_tokens < r.target;
    lane.phase  = lane.replay ? Phase::Prefill : Phase::Decode;
    // A replay's first prefill call waits per layer for the restore (prefix_waits); a lane that decodes at once
    // has no such call, and its rounds (decode, verification, drafting) are graphs that wait for nothing: the
    // compute stream waits here for the whole restore, which the lane's first round reads.
    if (!lane.replay && lane.prefix.restore) { prefix_->order_after_restore(*lane.prefix.restore, device_.stream); }
    if (!lane.replay && lane.vision) { vision_release(lane); }
    prefix_resume_published(lane, r);
    transaction_lane_ = index;
    replaying_        = lane.replay;
    ++revision_;
    BindingReservation out;
    out.reserved = true;
    return out;
}

void ProgramImpl::rebuild_token_counts(const Lane& lane) {
    if (lane.sampling.presence_penalty == 0.0F && lane.sampling.frequency_penalty == 0.0F) { return; }
    const cudaStream_t s = device_.stream;
    auto* counts         = lane.sampling.token_counts;
    // A pinned table read by the SMs (upload_pinned), so the upload never waits on the copy engine.
    const std::size_t bytes = 4ULL * static_cast<std::size_t>(token_domain_);
    if (penalty_host_.size() < bytes) { penalty_host_ = PinnedHostBuffer(bytes); }
    auto* host = static_cast<std::int32_t*>(penalty_host_.data());
    std::fill(host, host + token_domain_, 0);
    std::size_t next_forced = 0;
    for (std::size_t i = lane.prompt_tokens; i < lane.history.size(); ++i) {
        while (next_forced < lane.forced.size() && lane.forced[next_forced] < i) { ++next_forced; }
        if (next_forced < lane.forced.size() && lane.forced[next_forced] == i) { continue; }
        const std::int32_t token = lane.history[i];
        if (token >= 0 && token < token_domain_) { ++host[static_cast<std::size_t>(token)]; }
    }
    upload_pinned(counts, host, bytes, s);
}

bool ProgramImpl::start_pause(SequenceHandle sequence) {
    if (in_transaction() || pending_transaction_ != 0) {
        diagnostic(std::string("Qwen4: pause refused: ") +
                       (in_transaction() ? "a context transaction is open" : "a round awaits its commit"),
                   DiagnosticLevel::Warning);
        return false;
    }
    const std::uint32_t index = lane_of(sequence);
    Lane& lane                = lanes_[index];
    if (lane.phase != Phase::Prefill && lane.phase != Phase::Decode) {
        diagnostic("Qwen4: pause refused: lane " + std::to_string(index) + " is in phase " +
                       std::to_string(static_cast<int>(lane.phase)),
                   DiagnosticLevel::Warning);
        return false;
    }
    // Inside a layer walk's span the layers are at different positions: the pause publishes
    // nothing past the span's start (its taps did), and the walk is abandoned with the lane.
    const bool walking = walk_.active && walk_.lane == index;
    device_.synchronize();
    pause_timings_     = final_timings(lane);
    pause_speculative_ = lane.speculative;
    auto saved           = std::make_unique<ResumeStateImpl>();
    saved->generated     = lane.replay || lane.phase == Phase::Decode;
    saved->target        = lane.replay ? lane.prefill_end : lane.state_tokens;
    saved->history       = lane.history;
    saved->forced        = lane.forced;
    saved->prompt_tokens = lane.prompt_tokens;
    saved->counted       = lane.counted_tokens;
    save_request(lane, *saved);
    // A replaying lane short of its frontier publishes what it has rebuilt so far.
    // Rows with no packed form may lie in what the request published: the resume computes them again, and its next
    // sampled round fails it if they still have none.
    withdraw_unpackable(index);
    if (!walking && !lane.prefix.withdraw) { prefix_finish(lane, index, true); }
    saved->capture = lane.prefix.capture;
    if (prefix_ && !lane.prefix.withdraw) {
        // Its captures stay known for a withdrawal after its resume. The slot goes on naming the latest: its copy-out has to
        // land before the slot is written again.
        lane.prefix.first_reuse    = lane.prefix.first_reuse.value_or(lane.prefix.reused);
        lane.prefix.deepest_paused = std::max(lane.prefix.deepest_paused, lane.prefix.deepest);
        saved->published           = std::move(static_cast<PrefixPublished&>(lane.prefix));
        if (std::exchange(lane.prefix.captured, false)) {
            saved->published.captures.push_back(lane.prefix.capture);
            lane.prefix.capture_lent = true;
        }
        saved->captures_token = paused_captures_.keep(saved->published.captures);
    }
    release(index);
    pause_.emplace(ResumeState(std::move(saved)));
    ++revision_;
    return true;
}

std::uint32_t ProgramImpl::pause_replay_tokens(SequenceHandle sequence) const noexcept {
    const auto slot = ContractAccess::lane(sequence);
    if (ContractAccess::owner(sequence) != this || slot >= options_.max_concurrency ||
        lanes_[slot].phase == Phase::Free || lanes_[slot].epoch != ContractAccess::epoch(sequence)) {
        return 0;
    }
    const Lane& lane           = lanes_[slot];
    const std::uint32_t target = lane.replay ? lane.prefill_end : lane.state_tokens;
    if (!prefix_ || !lane.prefix.reuse) { return target; }
    const std::uint32_t F  = lane.state_tokens;
    const bool walking     = walk_.active && walk_.lane == slot;
    // As the pause itself would leave the lane (prefix_finish): after its MTP flush and block publication. Read
    // before them, a frontier on a block boundary looked uncaptured (the last block unpublished, its last cell
    // pending) and the lane was priced as a full replay one position in 64.
    const bool captures = !walking && options_.free_cache_resume &&
                          prefix::pause_captures_frontier(
                              {.frontier    = F,
                               .deepest     = lane.prefix.deepest,
                               .history     = static_cast<std::uint32_t>(lane.history.size()),
                               .path_blocks = static_cast<std::uint32_t>(lane.prefix.path.size()),
                               .mtp_live    = lane.mtp_live,
                               .mtp_cells   = lane.mtp_cells});
    const std::uint32_t cached = captures ? F : std::min(lane.prefix.deepest, F);
    return target > cached ? target - cached : 0U;
}

ReplayProgress ProgramImpl::advance_replay(SequenceHandle sequence) {
    const std::uint32_t index = lane_of(sequence);
    if (!lanes_[index].replay || lanes_[index].phase != Phase::Prefill) {
        throw std::logic_error("Qwen4: replay on a lane that is not replaying");
    }
    const PrefillProgress progress = advance_prefill(sequence, nullptr); // replay samples nothing
    ReplayProgress out;
    out.processed_tokens = progress.processed_prompt_tokens;
    out.complete         = progress.complete;
    out.timing           = progress.timing;
    return out;
}

runtime::ResourceReservation ProgramImpl::reserve_units(std::span<const ExecutionUnit> units, runtime::ReserveMode mode) {
    runtime::ResourceReservation out;
    const bool reclaim = mode == runtime::ReserveMode::Reclaim;
    for (const ExecutionUnit& unit : units) {
        const std::uint32_t index = lane_of(unit.sequence);
        Lane& lane                = lanes_[index];
        std::uint32_t end         = lane.state_tokens + round_positions();
        if (unit.kind == ExecutionUnitKind::Control) { end += unit.tokens; }
        if (unit.kind == ExecutionUnitKind::Prefill || unit.kind == ExecutionUnitKind::Replay) {
            end = lane.prefill_end + round_positions();
        }
        const std::uint32_t needed = (std::min(end, lane.extent) + kPagedKVPageSize - 1) / kPagedKVPageSize;
        const std::uint32_t have   = lane.prefix.page_base + static_cast<std::uint32_t>(lane.pages.size());
        if (needed <= have) { continue; }
        const std::uint32_t missing = needed - have;
        if (!reclaim) {
            // A prefill companion: the pages free now or none. Nothing is evicted from the cache, the KV pool is not
            // grown (which takes expert frames and so settles the round first) and no transfer is awaited (RX-1218).
            if (pool_->available_pages() < missing) {
                out.shortage.main_kv_pages += std::max(1U, missing - std::min(missing, pool_->available_pages()));
                return out;
            }
            kv_busy();
        } else {
            settle_round(); // growing the KV pool may take expert frames: a deferred cache update lands first
            kv_busy();
            if (prefix_) { pc_make_room(missing); }
            if (pool_->available_pages() < missing) { (void)grow_kv(missing); }
            // Blocks pinned only by their in-flight Host writes (a lane just paused or finished) become evictable once
            // those land: wait for them one at a time, oldest first, until the pages are there, before reporting a
            // shortage (never for every transfer at once: another lane's restore is not waited for).
            while (pool_->available_pages() < missing && prefix_ && prefix_->settle_oldest_transfer()) {
                pc_make_room(missing);
            }
        }
        auto reservation = pool_->reserve(missing);
        if (!reservation) {
            out.shortage.main_kv_pages += std::max(1U, missing - std::min(missing, pool_->available_pages()));
            // Another lane's layer walk holds the frames the pool would grow from; its span ends within a few calls.
            out.passing = walk_.active && walk_.lane != index && kv_elastic_ != nullptr &&
                          pool_->capacity_pages() - pool_->backed_pages() >= missing - std::min(missing, pool_->available_pages());
            return out;
        }
        std::vector<DeviceKVPageLease> grown;
        grown.reserve(missing);
        pool_->materialize(*reservation, missing, grown);
        tables_->publish(lane.row.handle(), static_cast<std::int32_t>(have), std::span<const DeviceKVPageLease>(grown),
                         device_.stream);
        for (DeviceKVPageLease& page : grown) { lane.pages.push_back(std::move(page)); }
        ++revision_;
    }
    out.reserved = true;
    return out;
}

ContextProgress ProgramImpl::poll_context(runtime::CancellationFlagView cancellation) {
    if (pause_) {
        ContextProgress out{.kind = ContextOperationKind::Pause};
        out.advanced  = true;
        out.complete  = true;
        out.published = true;
        out.request_timings     = pause_timings_;
        out.request_speculative = std::move(pause_speculative_);
        out.paused.emplace(std::move(*pause_));
        pause_.reset();
        return out;
    }
    if (!transaction_lane_) { throw std::logic_error("Qwen4: there is no context operation"); }
    ContextProgress out{.kind = ContextOperationKind::Bind};
    Lane& admitted = lanes_[*transaction_lane_];
    if (cancellation.requested()) {
        release(*transaction_lane_);
        transaction_lane_.reset();
        out.complete = true;
        return out;
    }
    if (admitted.vision && !vision_encoded(admitted)) {
        try {
            vision_step(admitted);
        } catch (...) {
            release(*transaction_lane_);
            transaction_lane_.reset();
            throw;
        }
        out.advanced = true;
        if (!vision_encoded(admitted)) { return out; }
    }
    if (testing::binding_held()) { // a test's longer binding (testing::set_binding_hold)
        out.advanced = true;
        return out;
    }
    out.advanced  = true;
    out.complete  = true;
    out.published = true;
    out.replaying = replaying_;
    out.sequence  = handle(*transaction_lane_);
    transaction_lane_.reset();
    return out;
}

bool ProgramImpl::hybrid_reclaim(runtime::ContextResourceUsage shortage) {
    if (shortage.main_kv_pages == 0) { return false; }
    const std::uint32_t before = pool_->available_pages();
    const std::uint32_t target = before + shortage.main_kv_pages;
    if (prefix_) {
        pc_make_room(target);
        // Blocks pinned only by in-flight Host writes become evictable once those land: the oldest first, one at a
        // time, until the target is met.
        while (pool_->available_pages() < target && prefix_->settle_oldest_transfer()) { pc_make_room(target); }
    }
    // A long prompt's stream ring and wide arena stay lent until its last call, and growth is
    // refused while frames are lent, so a request queued behind it waited out its prefill (issue
    // #24). Between calls they can go back: the prompt's next streamed call lends again from
    // the smaller cache, or stages its experts (the same bytes either way, design §19.3.8 F3).
    // Only when the pool's capacity leaves room for the growth: a return that cannot grow the pool
    // only makes the prompt's next walk span lend again (a full --max-context returned 4,221
    // frames for nothing, 2026-10-16).
    const bool room = pool_->capacity_pages() - pool_->backed_pages() >=
                      target - std::min(target, pool_->available_pages());
    if (pool_->available_pages() < target && room && leases_returnable()) {
        return_stream_lease();
        return_wide_work();
        (void)grow_kv(target);
    }
    return pool_->available_pages() > before;
}

} // namespace infernix::models::qwen4::detail
