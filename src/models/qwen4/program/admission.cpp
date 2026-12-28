// Admission: binding a request to a lane and planning its prompt: ProgramImpl's members declared in program_impl.h.

#include "models/qwen4/program/program_impl.h"

namespace infernix::models::qwen4::detail {

RequestBasePlan ProgramImpl::plan_request(PreparedPrompt&& prompt, const runtime::ResolvedExecutionOptions& options) {
    const auto& data = qwen3_5::PreparedPromptAccess::view(prompt);
    std::shared_ptr<const VisionAdmission> vision;
    if (data.has_media()) { vision = plan_vision(data); }
    const auto n = static_cast<std::uint32_t>(data.token_ids.size());
    if (n == 0 || n > options_.max_context) {
        throw std::invalid_argument("Qwen4: the prompt is empty or exceeds max_context");
    }
    for (const TokenId id : options.readout_tokens) {
        if (id < 0 || id >= token_domain_) {
            throw std::invalid_argument("readout token is outside the public token domain");
        }
    }
    auto base                       = std::make_unique<BasePlanImpl>();
    base->readout_tokens            = options.readout_tokens;
    base->constraint                = compile_constraint(options.constraint);
    base->summary.prompt_tokens     = n;
    base->summary.requested_output_tokens = options.requested_output_tokens;
    const std::uint32_t capacity_output   = options_.max_context - n + 1U;
    base->summary.effective_output_tokens = std::min(options.requested_output_tokens, capacity_output);
    base->summary.effective_limit_reason  = options.requested_output_tokens <= capacity_output
                                                ? FinishReason::OutputLimit
                                                : FinishReason::ContextCapacity;
    base->reuse                           = prefix_ != nullptr && options.allow_prefix_reuse && data.identity.reusable;
    base->summary.publish_continuation    = base->reuse;
    base->summary.publish_endpoint        = options.publish_endpoint;
    base->summary.background              = options.background;
    base->vision   = std::move(vision);
    base->sampling            = translate(options.sampling);
    base->sampling.gumbel_max = options_.gumbel_sampling;
    const std::uint32_t positions = std::min(options_.max_context, n + base->summary.effective_output_tokens);
    base->positions = positions;
    base->pages     = (positions + kPagedKVPageSize - 1) / kPagedKVPageSize;
    base->prompt = std::make_shared<const PreparedPrompt>(std::move(prompt));
    ablation_plan(*base, qwen3_5::PreparedPromptAccess::view(*base->prompt), options);
    return RequestBasePlan(std::move(base));
}

SourceCandidate ProgramImpl::make_source(const BasePlanImpl& base, const qwen3_5::PreparedPromptData& data,
                                std::optional<PrefixSelection> selection) const {
    auto impl      = std::make_shared<QuoteImpl>();
    impl->summary  = base.summary;
    impl->sampling = base.sampling;
    impl->pages    = binding_pages(base, base.summary.prompt_tokens);
    impl->vision   = base.vision;
    SourceCandidate out;
    if (selection) {
        out.cached_block_tokens = selection->cached_tokens;
        if (selection->snapshot) {
            // Items inside the reused prefix are not encoded again (design §19.3.2).
            // An undecided --dynamic-ablation request keeps every item: a cut pass may start below its source.
            if (impl->vision && selection->frontier > 0 && !base.ablation.undecided()) {
                impl->vision = plan_vision(data, selection->frontier);
            }
            out.reused_tokens = selection->frontier;
            out.reuse_path    = reuse_path_for(prefix_->index().snapshot(*selection->snapshot).kind);
        }
        impl->prefix = std::move(selection);
    }
    out.hybrid = std::move(impl);
    return out;
}

std::vector<SourceCandidate> ProgramImpl::hybrid_sources(const RequestBasePlan& base, const ResumeState* paused) {
    const BasePlanImpl& b  = *base.impl_;
    ResumeStateImpl* resume = paused ? paused->impl_.get() : nullptr;
    const std::uint32_t maximum_frontier = resume ? resume->target : UINT32_MAX;
    const auto& prompt     = keyed_prompt(b, resume); // a cut request's keys are the cut's
    const bool over_ledger = resume && resume->generated && prefix_ && b.reuse;
    const auto& data       = over_ledger ? ledger_of(prompt, *resume) : prompt;
    std::vector<SourceCandidate> out;
    if (prefix_) {
        std::optional<PrefixSelection> chosen = prefix_select(data, b, kNoLane, resume);
        // The source it chose is being read from the SSD tier (hybrid-prefix-cache-spec §5.7): no
        // source yet; the Engine quotes it again when the read lands.
        if (prefix_ssd_wait_) { return {}; }
        const std::uint32_t reuse = chosen && chosen->snapshot ? chosen->frontier : 0U;
        // Coalescing only defers a fresh request (an empty list: the Engine asks again).
        if (b.reuse && maximum_frontier == UINT32_MAX && prefix_await_sibling(data, reuse)) { return {}; }
        // A root start over cached blocks says so (their state to resume from is gone): the log and the request
        // record report what the prefill computed again, and it leaves a snapshot where the prompt parts from them (IC-D340).
        PrefixSelection root = prefix_root(data, b, chosen ? chosen->cached_tokens : 0U);
        if (chosen && chosen->snapshot && chosen->frontier > 0 && chosen->frontier <= maximum_frontier) {
            out.push_back(make_source(b, data, std::move(chosen)));
        }
        out.push_back(make_source(b, data, std::move(root)));
    } else {
        out.push_back(make_source(b, data, std::nullopt));
    }
    return out;
}

BindingReservation ProgramImpl::start_binding(const RequestBasePlan& base, runtime::LaneId destination,
                                     const SourceCandidate& source, ResumeState* resume) {
    if (source.hybrid == nullptr) { throw std::logic_error("Qwen4: a binding source carries no quote"); }
    if (resume != nullptr && resume->impl_ == nullptr) { throw std::logic_error("Qwen4: a resume carries no state"); }
    const QuoteImpl& q = *source.hybrid;
    const std::uint32_t index = destination.value;
    if (index >= options_.max_concurrency || lanes_[index].phase != Phase::Free || in_transaction()) {
        throw std::logic_error("Qwen4: the binding destination is not free");
    }
    // A request paused after its first token binds its ledger; one paused inside its prompt binds
    // the prompt again, from the deepest cached state (its pause published the frontier, but the
    // publication may have been refused or evicted since, so the state can lie below it).
    if (resume != nullptr && resume->impl_->generated) { return bind_replay(*base.impl_, index, *resume->impl_, q); }
    Lane& lane = lanes_[index];
    kv_busy();
    refit_chunk_for_binding(q.vision ? q.vision->window.lease_bytes : 0U);
    const BasePlanImpl& b = *base.impl_;
    ResumeStateImpl* paused = resume != nullptr ? resume->impl_.get() : nullptr;
    const auto& data      = keyed_prompt(b, paused); // a cut request's keys are the cut's
    const bool cut        = paused != nullptr && paused->ablation.state != AblationGate::State::Off
                                ? paused->ablation.cut()
                                : b.ablation.cut();
    std::optional<PrefixSelection> selection;
    BindingStage stage = BindingStage::Taking;
    const BindingFailureGuard guard(*this, index, selection, stage);
    if (prefix_) {
        if (q.prefix && q.prefix->snapshot) {
            selection = prefix_select(data, b, index, resume != nullptr ? resume->impl_.get() : nullptr, q.prefix->snapshot);
            if (!selection || !selection->snapshot || selection->frontier != source.reused_tokens) {
                return {.source_valid = false}; // the quoted snapshot is gone: the Engine moves to the next source
            }
        } else {
            // A paused request starting over keeps its conversation's evidence (as prefix_select does).
            selection = prefix_root(data, b, q.prefix ? q.prefix->cached_tokens : 0U,
                                    resume != nullptr ? resume->impl_->follow : PrefixFollow::Unknown);
        }
        prefix_pin(*selection);
        stage = BindingStage::Pinned;
    }
    lane.history.assign(data.token_ids.begin(), data.token_ids.end());
    lane.forced.clear();
    lane.history.reserve(lane.history.size() + q.summary.effective_output_tokens + 1);
    lane.prompt_tokens  = static_cast<std::uint32_t>(lane.history.size());
    // A prompt with media keeps its M-RoPE positions; every other token is its index + delta.
    lane.rope.prompt_tokens = lane.prompt_tokens;
    lane.rope.delta         = data.rope_delta;
    if (data.has_media()) {
        lane.rope.prompt.assign(data.positions.begin(), data.positions.end());
    } else {
        lane.rope.prompt.clear();
    }
    // Reset before activation: a resume's activation sets the lane's frontier and state.
    lane.state_tokens   = 0;
    lane.vision_seconds = 0;
    lane.vision_timer.reset();
    lane.tower_wait     = {};
    lane.speculative    = {};
    lane.mtp_cells      = 0;
    lane.mtp_live       = mtp_;
    lane.dflash_frontier = 0;
    lane.dflash_run      = 0;
    lane.row = tables_->acquire(static_cast<std::int32_t>(index));
    const auto shortage_of = [&](std::uint32_t need) {
        BindingReservation out;
        out.shortage.main_kv_pages = need > pool_->available_pages() ? need - pool_->available_pages() : 0;
        return out;
    };
    vision_make_room(q.vision.get());
    if (selection) {
        lane.prefix.reuse  = q.summary.publish_continuation;
        lane.prefix.publish_endpoint = q.summary.publish_endpoint;
        lane.prefix.background       = q.summary.background;
        lane.prefix.hashes = data.block_hashes;
        lane.prefix.extras = data.block_extras;
        lane.prefix.trailing_extra = ablation_trailing_extra(data, cut);
        lane.prefix.exclusions = prefix_exclusions(data);
        // Make room before reserving: an elastic pool grows only for what eviction cannot free, so
        // idle cache blocks never hold memory the expert frames could use (design §19.3.11). Only room
        // the cache can give (binding_room_possible) is made.
        const bool room_possible = binding_room_possible(index, selection->need);
        if (room_possible) {
            pc_make_room(selection->need);
            if (pool_->available_pages() < selection->need) { (void)grow_kv(selection->need); }
        }
        auto reservation = room_possible ? pool_->reserve(selection->need) : std::nullopt;
        if (!reservation) {
            auto out          = shortage_of(selection->need);
            out.reclaim_cache = room_possible;
            prefix_unpin(*selection);
            lane.row = KVExecutionRowLease{};
            return out;
        }
        if (q.vision) {
            vision_reserve(lane, q.vision, data);
            if (auto refused = vision_lend(lane, index)) {
                lane.vision.reset(); // nothing was lent
                prefix_unpin(*selection);
                lane.row = KVExecutionRowLease{};
                return std::move(*refused);
            }
        }
        const std::uint64_t restored = prefix_->counters().host_restore_bytes;
        stage = BindingStage::Activating;
        prefix_activate(lane, index, *selection, *reservation, q.pages, resume != nullptr);
        stage = BindingStage::Activated;
        // Its conversation is back; the Engine's idle pass over it is no client.
        if (selection->snapshot && !q.summary.background) { tool_holds_.resumed(*this, *selection->snapshot); }
        lane.prefix.cached_tokens  = selection->cached_tokens;
        lane.prefix.restored_bytes = prefix_->counters().host_restore_bytes - restored;
        lane.reservation    = std::move(*reservation);
        lane.prefix.reused  = selection->frontier;
        lane.calls          = selection->plan.ends;
        // A cut request takes no snapshot inside its prompt's first block (keyed by its tokens alone).
        if (cut) {
            std::erase_if(lane.prefix.taps, [](const runtime::prefix_cache::PlannedTap& tap) {
                return tap.position < runtime::prefix_cache::kBlockTokens;
            });
        }
    } else {
        // A scored window that goes on from the last one brings the pages of its beginning (causal_score).
        std::vector<DeviceKVPageLease> kept = std::exchange(score_pages_, {});
        const auto fresh = q.pages - static_cast<std::uint32_t>(kept.size());
        if (pool_->available_pages() < fresh) { (void)grow_kv(fresh); }
        auto reservation = pool_->reserve(fresh);
        if (!reservation) {
            const auto out = shortage_of(q.pages);
            lane.row = KVExecutionRowLease{};
            return out;
        }
        if (q.vision) {
            vision_reserve(lane, q.vision, data);
            if (auto refused = vision_lend(lane, index)) {
                lane.vision.reset(); // nothing was lent
                lane.row = KVExecutionRowLease{};
                return std::move(*refused);
            }
        }
        lane.pages = std::move(kept);
        lane.pages.reserve(q.pages);
        pool_->materialize(*reservation, q.pages, lane.pages);
        lane.reservation = std::move(*reservation);
        tables_->publish(lane.row.handle(), 0, std::span<const DeviceKVPageLease>(lane.pages), device_.stream);
        reset_slot(index);
        lane.calls = plan_prefill(data, 0, {}, false).ends;
    }
    lane.next_call = 0;
    clear_prompt_uses(lane);
    lane.mtp_accept.fill(kAcceptancePrior);
    lane.mtp_policy_rounds = 0;
    lane.mtp_cumulative.reset();
    lane.dflash_calibration = dflash_process_calibration_;
    lane.ngram_accept       = kNgramAcceptancePriors;
    lane.copy_cooldown      = {};
    lane.block              = {};
    lane.copy_offer         = {};
    // A new request's drafter rounds start from the process's (copy_choice), its tree gain from the prior.
    lane.drafter_tokens     = process_drafter_tokens_;
    lane.drafter_columns    = process_drafter_columns_;
    lane.drafter_rounds     = process_drafter_rounds_ > 0 ? 1U : 0U;
    lane.copyable_tokens    = process_copyable_tokens_;
    lane.copyable_columns   = process_copyable_columns_;
    lane.copyable_rounds    = process_copyable_rounds_ > 0 ? 1U : 0U;
    lane.tree_gain          = kTreeGainPrior;
    lane.neural_tree_gain   = process_neural_tree_gain_;
    if (max_width_ > 1) {
        // The n-gram proposer is built once the prompt's last call is enqueued (build_proposer).
        lane.proposer.reset();
        lane.speculative.enabled      = true;
        lane.speculative.backend      = mtp_       ? SpeculativeBackend::Mtp
                                        : dflash2_ ? SpeculativeBackend::DFlash2
                                                   : SpeculativeBackend::None;
        lane.speculative.draft_window = static_cast<std::uint32_t>(chain_width_ - 1);
        lane.speculative.accepted_per_position.assign(static_cast<std::size_t>(chain_width_ - 1), 0);
    }
    lane.sampling       = q.sampling;
    lane.readout        = b.readout_tokens;
    lane.prompt         = b.prompt;
    lane.constraint     = b.constraint;
    lane.constraint_round.clear();
    lane.constraint_trace.clear();
    bind_token_counts(lane, index);
    *nonfinite_flag(index)  = 0; // the lane's earlier rounds have completed
    *unpackable_flag(index) = 0;
    lane.sampling.nonfinite = nonfinite_flag(index);
    lane.epoch           = ++next_epoch_;
    lane.phase           = Phase::Prefill;
    lane.prefill_ns      = 0;
    lane.decode_ns       = 0;
    lane.decode_share_ns = 0;
    lane.cache_at_admission = residency_->stats();
    lane.cpu_served_at_admission = cpu_service_ ? cpu_service_->served_experts() : 0;
    if (tier_) {
        lane.tier_at_admission   = tier_->stats();
        lane.losses_at_admission = tier_->controller().losses();
    }
    lane.ngram                   = {};
    lane.gate                    = {};
    lane.begin = runtime::BeginSummary{.prompt_tokens        = lane.prompt_tokens,
                                       .reused_prompt_tokens = source.reused_tokens,
                                       .prefix_reuse_path =
                                           source.reused_tokens ? source.reuse_path : PrefixReusePath::Root};
    CUDA_CHECK(cudaMemsetAsync(static_cast<std::byte*>(gate_stats_.p) + kGateStatsBytes * index, 0, kGateStatsBytes,
                               device_.stream));
    lane.prefill_end    = lane.prompt_tokens;
    lane.replay         = false;
    lane.extent         = b.positions;
    lane.counted_tokens = lane.state_tokens;
    // A request paused inside its prompt keeps what it had measured, decided and reported.
    if (resume != nullptr) {
        restore_request(lane, *resume->impl_);
        lane.counted_tokens = resume->impl_->counted;
    }
    ablation_bind(lane, index, b, paused);
    if (resume != nullptr) { prefix_resume_published(lane, *resume->impl_); }
    transaction_lane_ = index;
    replaying_        = false;
    ++revision_;
    BindingReservation out;
    out.reserved = true;
    return out;
}

} // namespace infernix::models::qwen4::detail
