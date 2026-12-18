#include "models/mistral5/program/program.h"

#include "infernix/ops/sampling.h"

#include <algorithm>
#include <stdexcept>

namespace infernix::models::mistral5 {
namespace {
using Clock = std::chrono::steady_clock;

runtime::ExecutionTiming elapsed(Clock::time_point begin, std::uint64_t wait = 0) {
    runtime::ExecutionTiming time;
    time.device_wait_ns = wait;
    time.submit_host_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - begin).count() - wait;
    return time;
}
} // namespace

bool Program::valid(SequenceHandle s) const noexcept {
    return s.owner == this && s.lane < lanes_.size() && lanes_[s.lane].active && lanes_[s.lane].epoch == s.epoch;
}

Lane& Program::lane(SequenceHandle s) {
    if (!valid(s)) { throw std::logic_error("Mistral 5 stale sequence"); }
    return lanes_[s.lane];
}

RequestBasePlan Program::plan_request(PreparedPrompt&& prompt, const runtime::ResolvedExecutionOptions& options) {
    auto data = std::move(prompt).take();
    if (!plan_.generation || !data || !data->images.empty() || data->token_ids.empty() ||
        data->token_ids.size() > static_cast<std::size_t>(plan_.context)) {
        throw std::invalid_argument("Mistral 5 generation needs a nonempty text prompt within context");
    }
    const auto n = static_cast<std::uint32_t>(data->token_ids.size());
    const auto capacity = plan_.context - n + 1;
    const auto budget = std::min(capacity, options.requested_output_tokens);
    const auto reason = budget < options.requested_output_tokens ? FinishReason::ContextCapacity
                                                                 : FinishReason::OutputLimit;
    return {std::move(data), options, {n, options.requested_output_tokens, budget, reason, false, false}};
}

void Program::sync() {
    const auto start = Clock::now();
    device_.synchronize();
    wait_ns_ += std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
}

void Program::reset_lane(int index) {
    auto stream = device_.stream;
    for (const auto& layer : state_.recurrent) {
        for (const auto& plane : {layer.history.slice(2, index, 1), layer.recurrent.slice(3, index, 1)}) {
            CUDA_CHECK(cudaMemsetAsync(plane.data, 0, plane.bytes(), stream));
        }
    }
    for (const auto& cache : state_.attention) {
        if (cache.layer.kv.window.present()) {
            const auto tags = cache.layer.kv.window.tags.slice(3, index, 1);
            CUDA_CHECK(cudaMemsetAsync(tags.data, 0, tags.bytes(), stream));
        }
    }
    if (flags_) { static_cast<int*>(flags_->data())[index] = 0; }
    const auto counts = plan_.counts.bind(backing_).slice(1, index, 1);
    CUDA_CHECK(cudaMemsetAsync(counts.data, 0, counts.bytes(), stream));
}

BindingReservation Program::start_binding(const RequestBasePlan& base, runtime::LaneId id, const SourceCandidate&,
                                           ResumeState* resume, ExecutionUnitKind, std::uint32_t) {
    if (pending_ || has_context_transaction() || lanes_.at(id.value).active) {
        throw std::logic_error("Mistral 5 overlapping binding");
    }
    // The last draw is output only. Hold every page up to the last
    // possible input so a neighbour can never force an arithmetic replay.
    const auto extent = base.limits.prompt_tokens + std::max(1U, base.limits.effective_output_tokens) - 1;
    const auto pages = (extent + kPagedKVPageSize - 1) / kPagedKVPageSize;
    auto permit = pool_->reserve(pages);
    if (!permit) {
        return {.capacity_possible = pages <= pool_->capacity_pages(),
                .shortage = {.main_kv_pages = static_cast<std::uint32_t>(pages - pool_->available_pages())}};
    }
    Lane next;
    if (resume) {
        next = std::move(resume->saved);
        next.replay_end = std::max(next.processed, next.replay_end);
        next.processed = 0;
    } else {
        next.prompt = base.limits.prompt_tokens;
        next.cache_at_admission = cache_stats_;
        next.options = base.options;
        next.tokens = base.prompt->token_ids;
        next.tokens.reserve(next.prompt + base.limits.effective_output_tokens);
        next.draws.reserve(next.options.constraint.steps.size());
        if (plan_.drafts) {
            auto& stats = next.speculation;
            stats.backend = SpeculativeBackend::Mtp;
            stats.enabled = true;
            stats.draft_window = plan_.drafts;
            stats.accepted_per_position.resize(plan_.drafts);
            stats.rounds_by_draft_length.resize(plan_.drafts);
        }
    }
    next.pages.reserve(pages);
    next.permit = std::move(*permit);
    reset_lane(id.value);
    next.epoch = ++epoch_;
    next.active = true;
    lanes_[id.value] = std::move(next);
    binding_ = SequenceHandle{this, id.value, epoch_};
    return {.reserved = true};
}

ContextProgress Program::poll_context(runtime::CancellationFlagView cancel) {
    ContextProgress result{.advanced = true, .complete = true, .published = !cancel.requested()};
    if (binding_) {
        const auto s = *binding_;
        binding_.reset();
        auto& l = lane(s);
        if (result.published) {
            result.sequence = s;
            result.replaying = l.replay_end > 0;
        } else {
            l = {};
        }
    } else if (pause_) {
        result.kind = ContextProgress::Kind::Pause;
        auto& l = lane(*pause_);
        if (result.published) {
            l.pages.clear();
            l.permit.release();
            result.paused.emplace(ResumeState{std::move(l)});
        }
        l = {};
        pause_.reset();
    } else {
        throw std::logic_error("Mistral 5 has no context transaction");
    }
    return result;
}

std::uint32_t Program::pause_replay_tokens(SequenceHandle s) const noexcept {
    return valid(s) ? lanes_[s.lane].processed : 0;
}

bool Program::start_pause(SequenceHandle s, runtime::ExecutionTiming*) {
    if (!valid(s) || pending_ || has_context_transaction()) { return false; }
    pause_ = s;
    return true;
}

ReplayProgress Program::advance_replay(SequenceHandle s, runtime::ExecutionTiming*) {
    const auto start = Clock::now();
    wait_ns_ = 0;
    auto& l = lane(s);
    if (pending_ || l.replay_end <= l.processed) { throw std::logic_error("invalid Mistral 5 replay"); }
    const auto n = std::min<std::uint32_t>(plan_.chunk, l.replay_end - l.processed);
    run({&s, 1}, n, false, false);
    l.processed += n;
    const bool complete = l.processed == l.replay_end;
    if (complete) {
        l.replay_end = 0;
        count(s.lane, std::span<const TokenId>(l.tokens).subspan(l.prompt));
    }
    sync();
    if (route_columns_) { settle_experts(); }
    return {n, complete, elapsed(start, wait_ns_)};
}

runtime::ResourceReservation Program::reserve_units(std::span<const ExecutionUnit> units, runtime::ReserveMode) {
    if (pending_) { throw std::logic_error("Mistral 5 pending output"); }
    for (const auto& u : units) { (void)lane(u.sequence); }
    // The binding permit already covers every unit in the request.
    return {.reserved = true};
}

PrefillProgress Program::advance_prefill(SequenceHandle s, runtime::ExecutionTiming*, runtime::TokenMaskProvider* masks) {
    const auto start = Clock::now();
    wait_ns_ = 0;
    auto& l = lane(s);
    if (pending_ || l.processed >= l.prompt) { throw std::logic_error("invalid Mistral 5 prefill frontier"); }
    const auto n = std::min<std::uint32_t>(plan_.chunk, l.prompt - l.processed);
    PrefillProgress result;
    result.summary.prompt_tokens = l.prompt;
    result.processed_prompt_tokens = n;
    result.complete = l.processed + n == l.prompt;
    const bool sample = result.complete && l.options.requested_output_tokens != 0;
    run({&s, 1}, n, false, sample);
    l.processed += n;
    if (sample) {
        if (!l.options.readout_tokens.empty()) { result.readout.emplace(); }
        result.pending.emplace(draw({&s, 1}, false, masks, result.readout ? &*result.readout : nullptr));
    } else {
        sync();
        if (route_columns_) { settle_experts(); }
    }
    result.timing = elapsed(start, wait_ns_);
    l.timings.prefill_seconds += result.timing.elapsed_ns() * 1e-9;
    return result;
}

PendingBatch Program::decode(std::span<const SequenceHandle> rows, std::span<const runtime::RoundBudget> budgets,
                             runtime::ExecutionTiming*, runtime::TokenMaskProvider* masks) {
    const auto start = Clock::now();
    wait_ns_ = 0;
    if (pending_ || rows.empty() || rows.size() != budgets.size() || rows.size() > lanes_.size()) {
        throw std::logic_error("invalid Mistral 5 decode batch");
    }
    for (const auto s : rows) {
        auto& l = lane(s);
        // A control row can have additional committed input tokens.
        while (l.processed + 1 < l.tokens.size()) {
            const auto n = std::min<std::size_t>(plan_.chunk, l.tokens.size() - 1 - l.processed);
            run({&s, 1}, static_cast<int>(n), false, false);
            if (route_columns_) {
                sync();
                settle_experts();
            }
            l.processed += static_cast<std::uint32_t>(n);
        }
    }
    auto batch = [&]() {
        if (plan_.drafts && budgets[0].generated_tokens_remaining > 1) {
            const auto& opts = lane(rows[0]).options;
            // The sparse acceptance sampler has a bounded support.
            // A grammar advances its mask one committed token at a time.
            if (opts.constraint.empty() && (!masks || !masks->constrained(0)) &&
                (opts.sampling.temperature <= 0 || opts.sampling.top_k > 0)) {
                const auto drafts = std::min<std::uint32_t>(plan_.drafts,
                                                             budgets[0].generated_tokens_remaining - 1);
                return speculate(rows[0], static_cast<int>(drafts), masks);
            }
        }
        run(rows, 1, true, true);
        return draw(rows, true, masks);
    }();
    batch.timing_ = elapsed(start, wait_ns_);
    for (const auto s : rows) {
        auto& l = lane(s);
        l.timings.decode_seconds += batch.timing_.elapsed_ns() * 1e-9;
        l.timings.decode_share_seconds += batch.timing_.elapsed_ns() * 1e-9 / rows.size();
    }
    return batch;
}

runtime::ExecutionTiming Program::append_forced_tokens(std::span<const SequenceHandle> rows,
        std::span<const TokenId> tokens, std::uint32_t stride, std::span<const std::optional<std::uint32_t>>,
        runtime::ExecutionTiming*) {
    const auto start = Clock::now();
    if (pending_ || !stride || tokens.size() != rows.size() * stride) { throw std::logic_error("bad control span"); }
    for (const auto s : rows) {
        if (lane(s).tokens.size() + stride > static_cast<std::size_t>(plan_.context + 1)) {
            throw std::logic_error("Mistral 5 control beyond context");
        }
    }
    for (std::size_t i = 0; i < rows.size(); ++i) {
        auto& l = lane(rows[i]);
        const auto span = tokens.subspan(i * stride, stride);
        l.tokens.insert(l.tokens.end(), span.begin(), span.end());
        count(rows[i].lane, span);
    }
    return elapsed(start);
}

CommitResult Program::commit(PendingBatch&& pending, std::span<const runtime::CommitDecision> decisions,
                             runtime::CommitObservation, runtime::ExecutionTiming*) {
    const auto start = Clock::now();
    if (!pending_ || pending.owner_ != this || pending.serial_ != pending_ || pending.rows_ != decisions.size()) {
        throw std::logic_error("Mistral 5 stale transaction");
    }
    // Check every decision before publishing any row. No other lane can
    // read provisional pages, and a released slot is reset on its next bind.
    for (std::size_t i = 0; i < decisions.size(); ++i) {
        const auto& d = decisions[i];
        (void)lane(current_[i]);
        if ((d.cancelled && d.failed) || (!d.cancelled && d.failed !=
                (pending.failures_[i] != runtime::PendingRowFailure::None)) ||
            ((d.cancelled || d.failed) ? d.accepted_tokens != 0 :
                (!d.accepted_tokens || d.accepted_tokens > static_cast<unsigned>(pending.licensed_) ||
                 (!d.terminal && d.accepted_tokens != static_cast<unsigned>(pending.licensed_))))) {
            throw std::logic_error("Mistral 5 invalid generation decision");
        }
    }
    if (route_columns_) {
        std::array<std::uint8_t, kMaxLanes> live{};
        for (std::size_t i = 0; i < decisions.size(); ++i) {
            live[i] = !decisions[i].cancelled && !decisions[i].failed;
        }
        // A final prompt chunk contains many columns for one request.
        if (pending.width_ > 1) {
            std::fill_n(live.begin(), decisions.front().accepted_tokens, std::uint8_t{1});
            settle_experts(std::span(live).first(pending.width_));
        } else if (route_decode_) { settle_experts(std::span(live).first(decisions.size())); }
        else if (live[0]) { settle_experts(); }
        else { route_columns_ = 0; }
    }
    CommitResult result;
    result.row_count = decisions.size();
    for (std::size_t i = 0; i < decisions.size(); ++i) {
        const auto& d = decisions[i];
        auto& l = lane(current_[i]);
        auto& row = result.rows[i];
        row.timings = l.timings;
        auto& stats = l.speculation;
        if (pending.width_ > 1) {
            const auto drafts = pending.width_ - 1;
            ++stats.rounds;
            ++stats.rounds_by_draft_length[drafts - 1];
            stats.drafted_tokens += drafts;
            const auto matched = std::min(d.accepted_tokens, static_cast<unsigned>(pending.licensed_ - 1));
            stats.accepted_tokens += matched;
            for (unsigned j = 0; j < matched; ++j) { ++stats.accepted_per_position[j]; }
        } else if (stats.enabled && l.tokens.size() > l.prompt) {
            ++stats.fallback_steps;
        }
        row.speculative_counters = {stats.rounds, stats.drafted_tokens, stats.accepted_tokens, stats.fallback_steps};
        if (d.cancelled || d.failed) {
            row.speculative = std::move(stats);
            row.disposition = d.cancelled ? runtime::CommitDisposition::CancelledReleased
                                          : runtime::CommitDisposition::FailedReleased;
            l = {};
            continue;
        }
        if (pending.width_ > 1) {
            const int accepted = static_cast<int>(d.accepted_tokens);
            const int slot = static_cast<int>(current_[i].lane);
            const ops::GdnReplayFoldRow fold{slot, slot, accepted};
            folds_.at(pending.width_ - 2).execute({&fold, 1}, device_.stream);
            record_history(static_cast<int>(l.processed), accepted, true);
        }
        const auto tokens = pending.tokens().subspan(i * pending.width_, d.accepted_tokens);
        l.tokens.insert(l.tokens.end(), tokens.begin(), tokens.end());
        // The last output is the next input. Only the anchor and the
        // preceding accepted proposals have contributed to recurrent state.
        l.processed = static_cast<std::uint32_t>(l.tokens.size() - 1);
        // sample() already increments each plain draw in its private
        // lane. Rejected rows release that lane. Chain verification used
        // a scratch copy, so only its committed prefix needs counting.
        if (pending.width_ > 1) { count(current_[i].lane, tokens); }
        if (!l.options.constraint.empty()) {
            draws_[i].token = pending.tokens_[i];
            l.draws.push_back(std::move(draws_[i]));
        }
        if (d.terminal) { row.disposition = runtime::CommitDisposition::Finishable; }
    }
    pending_ = 0;
    pending.owner_ = nullptr;
    result.timing = elapsed(start);
    return result;
}

DiscardResult Program::abort_pending(PendingBatch&& pending) noexcept {
    if (!pending_ || pending.owner_ != this || pending.serial_ != pending_) { return {}; }
    route_columns_ = 0;
    pending_ = 0;
    pending.owner_ = nullptr;
    return {runtime::ConsumeStatus::Consumed, pending.rows_};
}

FinishResult Program::finish(SequenceHandle s) noexcept {
    FinishResult result;
    if (!valid(s)) { return result; }
    auto& l = lanes_[s.lane];
    result.status = runtime::ConsumeStatus::Consumed;
    result.timings = l.timings;
    result.speculative = std::move(l.speculation);
    if (cache_) {
        const auto& was = l.cache_at_admission;
        result.expert_cache = ExpertCacheStats{cache_stats_.routed - was.routed, cache_stats_.hits - was.hits,
                                              cache_stats_.decode_routed - was.decode_routed,
                                              cache_stats_.decode_hits - was.decode_hits};
    }
    result.constrained_draws = std::move(l.draws);
    l = {};
    return result;
}

void Program::fail_all_cleanup() noexcept {
    route_columns_ = 0;
    pending_ = 0;
    binding_.reset();
    pause_.reset();
    for (auto& l : lanes_) { l = {}; }
}

bool Program::recover_after_failure() noexcept {
    const auto a = cudaStreamSynchronize(device_.stream);
    const auto b = cudaStreamSynchronize(device_.transfer_stream);
    fail_all_cleanup();
    return a == cudaSuccess && b == cudaSuccess;
}

PhysicalUsage Program::physical_usage() const noexcept {
    PhysicalUsage result;
    result.capacity.state_slots = plan_.lanes;
    result.capacity.main_kv_pages = plan_.state.spec.main_pages;
    if (pool_) { result.occupied.main_kv_pages = pool_->allocated_pages() + pool_->reserved_pages(); }
    for (const auto& l : lanes_) { result.occupied.state_slots += l.active; }
    return result;
}

MemoryUsage Program::memory_usage() const noexcept {
    MemoryUsage usage;
    const auto physical = physical_usage();
    usage.device.drafter = model_.draft_weight_bytes;
    usage.device.weights = memory_summary().weights.capacity_bytes - usage.device.drafter;
    usage.device.kv = plan_.state.main.payload_bytes() + plan_.pages.region.bytes;
    if (plan_.state.draft) { usage.device.mtp_kv = plan_.state.draft->payload_bytes() + plan_.draft_table.region.bytes; }
    usage.device.kv_used = plan_.state.main.payload_bytes() / physical.capacity.main_kv_pages *
                           (pool_ ? pool_->allocated_pages() : 0);
    usage.device.staging = plan_.staging.bytes;
    usage.device.workspace = plan_.main.bytes + plan_.experts.bytes + plan_.sample.bytes;
    usage.device.state = plan_.bytes - usage.device.kv - usage.device.mtp_kv -
                         usage.device.staging - usage.device.workspace;
    if (cache_) {
        usage.device.experts = cache_->pool_bytes();
        usage.device.expert_frames = cache_->frames();
        // The frame, route and landing tables have identical host mirrors.
        usage.host.staging = cache_->pinned_bytes();
        usage.device.staging += cache_->pinned_bytes();
    }
    usage.host.weights = std::uint64_t(model_.embedding.n) * model_.embedding.k * 2;
    usage.host.experts = model_.backing.stats().pinned_bytes - usage.host.weights;
    usage.host.expert_records = sources_.size() * 512;
    return usage;
}

} // namespace infernix::models::mistral5
