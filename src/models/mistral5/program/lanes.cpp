#include "models/mistral5/program/program.h"
#include "models/mistral5/program/prompt_taps.h"

#include "core/range_batch.h"
#include "core/plan_exceeded.h"
#include "infernix/ops/sampling.h"
#include "runtime/prefix_cache/block_hash.h"
#include "runtime/prefix_cache/prefix_holds.h"
#include "runtime/contract/recovery.h"

#include <algorithm>
#include <atomic>
#include <stdexcept>
#include <string>

namespace infernix::models::mistral5 {
namespace pc = runtime::prefix_cache;
namespace {
using Clock = std::chrono::steady_clock;
std::atomic<bool> long_copies{false};

std::vector<ablate::GateTurn> user_turns(const PreparedPromptData& data) {
    std::vector<ablate::GateTurn> turns;
    std::uint64_t hash = 0xcbf29ce484222325ULL;
    std::size_t next = 0, image = 0;
    for (const auto end : data.user_ends(data.token_ids.size())) {
        while (next <= end) {
            hash ^= static_cast<std::uint32_t>(data.token_ids[next++]);
            hash *= 0x100000001b3ULL;
        }
        while (image < data.images.size() && data.images[image].first_token <= end) { ++image; }
        auto key = hash ^ (std::uint64_t(end) * 0x9e3779b97f4a7c15ULL);
        if (image) { key = (key ^ data.images[image - 1].cumulative_key) * 0x100000001b3ULL; }
        turns.push_back({end, key});
    }
    return turns;
}

runtime::ExecutionTiming elapsed(Clock::time_point begin, std::uint64_t wait = 0) {
    runtime::ExecutionTiming time;
    time.device_wait_ns = wait;
    time.submit_host_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - begin).count() - wait;
    return time;
}

// Keys a prompt by the cut: its state is never a stock request's.
void key_by_cut(PreparedPromptData& prompt) {
    prompt.block_extras = ablate::cut_extras(std::move(prompt.block_extras), prompt.token_ids.size());
    prompt.block_hashes = pc::block_lookup_hashes(prompt.token_ids, prompt.block_extras);
}
} // namespace

void testing::set_long_copies(bool always) { long_copies = always; }

bool Program::valid(SequenceHandle s) const noexcept {
    return s.owner == this && s.lane < lanes_.size() && lanes_[s.lane].active && lanes_[s.lane].epoch == s.epoch;
}

Lane& Program::lane(SequenceHandle s) {
    if (!valid(s)) { throw std::logic_error("Mistral 5 stale sequence"); }
    return lanes_[s.lane];
}

RequestBasePlan Program::plan_request(PreparedPrompt&& prompt, const runtime::ResolvedExecutionOptions& options) {
    auto data = std::move(prompt).take();
    if (!plan_.generation || !data || (!model_.vision && !data->images.empty()) || data->token_ids.empty() ||
        data->token_ids.size() > static_cast<std::size_t>(plan_.context)) {
        throw std::invalid_argument("Mistral 5 needs a nonempty prompt within context and --vision for images");
    }
    const auto n = static_cast<std::uint32_t>(data->token_ids.size());
    if (prefix_ && data->reusable && options.allow_prefix_reuse && plan_.mtp) {
        data->include_draft_successors();
    }
    const auto capacity = plan_.context - n + 1;
    const auto budget = std::min(capacity, options.requested_output_tokens);
    const auto reason = budget < options.requested_output_tokens ? FinishReason::ContextCapacity
                                                                 : FinishReason::OutputLimit;
    ablate::RequestGate gate;
    if (plan_.dynamic_ablation && data->gateable) {
        gate = ablate::plan_request_gate(user_turns(*data), data->gate_thinking, *model_.gate, gate_table_);
        if (gate.cut() && prefix_ && data->reusable && options.allow_prefix_reuse) { key_by_cut(*data); }
    }
    return {std::move(data), options, {n, options.requested_output_tokens, budget, reason, false, false},
            std::move(gate)};
}

void Program::sync() {
    const auto start = Clock::now();
    device_.synchronize();
    if (expert_error_) { check_expert_status(); }
    wait_ns_ += std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
}

void Program::reset_lane(int index) {
    std::vector<DeviceRange> cleared;
    for (const auto& layer : state_.recurrent) {
        for (const auto& plane : {layer.history.slice(2, index, 1), layer.recurrent.slice(3, index, 1)}) {
            cleared.push_back({plane.data, plane.bytes()});
        }
    }
    for (const auto& cache : state_.attention) {
        if (cache.layer.kv.window.present()) {
            const auto tags = cache.layer.kv.window.tags.slice(3, index, 1);
            cleared.push_back({tags.data, tags.bytes()});
        }
    }
    if (flags_) { static_cast<int*>(flags_->data())[index] = 0; }
    const auto counts = plan_.counts.bind(backing_).slice(1, index, 1);
    cleared.push_back({counts.data, counts.bytes()});
    zero_device_ranges(cleared, device_.stream);
}

BindingReservation Program::start_binding(const RequestBasePlan& base, runtime::LaneId id, const SourceCandidate& source,
                                           ResumeState* resume, ExecutionUnitKind, std::uint32_t) {
    if (pending_ || has_context_transaction() || lanes_.at(id.value).active) {
        throw std::logic_error("Mistral 5 overlapping binding");
    }
    // The last draw is output only: no input reaches past `extent`.
    const auto extent = base.limits.prompt_tokens + std::max(1U, base.limits.effective_output_tokens) - 1;
    // A fresh request binds with its first prompt call, and reserve_units
    // covers each later one. A resumed request holds its whole replay and
    // one round, so it makes new progress before it can be short again.
    std::uint32_t end = std::min(base.limits.prompt_tokens,
                                 source.reused_tokens + static_cast<std::uint32_t>(plan_.prompt_step()));
    const auto target = resume ? resume->frontier() : 0;
    // The prompt up to here has had its snapshots. A cut's own pass begins at the restart, below what the stock pass computed.
    const auto computed = !resume ? 0 : resume->saved.restart ? 0 : resume->saved.gate.cut() ? resume->saved.processed : target;
    if (resume) {
        end = std::max(end, target);
        if (target >= base.limits.prompt_tokens) {
            end = std::min(extent, target + static_cast<std::uint32_t>(plan_.window()) + 1);
        }
    }
    const auto pages = pages_through(end);
    std::optional<runtime::paged_prefix::QuotePins> pins;
    if (source.quote) {
        if (!prefix_ || !source.reused_tokens ||
            (resume ? source.reused_tokens > target : source.reused_tokens >= base.limits.prompt_tokens) ||
            (plan_.mtp && source.reused_tokens % pc::kBlockTokens == 0)) {
            return {.source_valid = false};
        }
        pins = runtime::paged_prefix::pin_quote(*prefix_, *source.quote, source.reused_tokens);
        if (!pins) { return {.source_valid = false}; }
    }
    const std::uint32_t borrowed = pins ? pins->resident : 0;
    const std::uint32_t needed   = pages - borrowed;
    if (kv_) {
        // One growth for the whole prompt and its first outputs: each one ends the device's work and unmaps frames.
        // What it cannot get, the calls below and reserve_units ask for again as they need it.
        (void)make_room(pages_through(std::min(extent, std::max(base.limits.prompt_tokens, target) + 1024U)) - borrowed);
    }
    if (!make_room(needed)) {
        return {.capacity_possible = pages_through(extent) <= plan_.kv_pages(),
                .shortage = {.main_kv_pages = static_cast<std::uint32_t>(needed - pool_->available_pages())}};
    }
    auto permit = pool_->reserve(needed);
    if (!permit) { throw std::logic_error("lost Mistral 5 binding pages"); }
    if (kv_) { kv_->busy(); }
    Lane next;
    if (resume) {
        next = std::move(resume->saved);
        next.images = {}; // its cell store is this lane's now
        next.replay_end = target;
        next.processed = 0;
        next.restart = false;
    } else {
        next.source = base.prompt;
        copy_pressure_.start_request();
        next.prompt = base.limits.prompt_tokens;
        next.reused = source.reused_tokens;
        if (prefix_ && base.prompt->reusable && base.options.allow_prefix_reuse) { next.cached = 0; }
        next.cache_at_admission = cache_stats_;
        next.gate = base.gate;
        next.options = base.options;
        next.tokens = base.prompt->token_ids;
        if (!base.prompt->images.empty()) { next.media = base.prompt; }
        next.tokens.reserve(next.prompt + base.limits.effective_output_tokens);
        next.draws.reserve(next.options.constraint.steps.size());
        if (const int window = plan_.window()) {
            auto& stats = next.speculation;
            if (plan_.drafts) { stats.backend = SpeculativeBackend::Mtp; }
            stats.enabled = true;
            stats.draft_window = plan_.drafts;
            stats.accepted_per_position.resize(window);
            stats.rounds_by_draft_length.resize(plan_.drafts);
        }
    }
    next.indexed = 0;
    next.pages.reserve(pages_through(extent));
    next.permit = std::move(*permit);
    if (prefix_) { prefix_->order_lane_reuse(id.value); } // the last request's end may still be copied out of the lane
    reset_lane(id.value);
    switch_cut(id.value, next.gate.cut());
    // A resume captures what its prompt still has to compute, a cut's also what it computes again (advance_replay).
    if (prefix_ && ledger_.usable() && next.source->reusable && base.options.allow_prefix_reuse &&
        (target < next.prompt || plan_.free_resume)) {
        auto& p = next.prefix;
        p.identity = next.source;
        p.path.reserve(next.prompt / pc::kBlockTokens);
        if (target < next.prompt) {
            p.taps = plan_prompt_taps(
                {.tokens = next.prompt, .base = source.reused_tokens, .computed = computed, .cached = source.branch_tokens},
                next.source->tap_hints, next.source->media_exclusions, prefix_->taps(), prefix_->index().config().cost,
                static_cast<std::uint32_t>(plan_.prompt_step(next.media != nullptr)), plan_.mtp, [&](std::uint32_t at) {
                    return p.identity->can_restore(at) && !(next.gate.cut() && at < pc::kBlockTokens);
                });
        }
    }
    if (source.quote) {
        restore_prefix(next, id.value, source, resume != nullptr);
        pins->path.release(); // the lane's path holds them now
        if (resume && next.processed == target) { next.replay_end = 0; } // nothing to replay
    }
    // From the first binding on: a resume goes on with its request's record. Last, since the restore can throw.
    static_cast<runtime::paged_prefix::Publication&>(next.prefix) =
        resume ? ledger_.resume(std::move(resume->published)) : runtime::paged_prefix::Publication{.saves = ledger_.saves()};
    next.epoch = ++epoch_;
    next.active = true;
    lanes_[id.value] = std::move(next);
    // The penalties still count the output of a resume without a replay.
    // They are read from the lane, so it is in place first.
    if (resume && !lanes_[id.value].replay_end) { recount(static_cast<int>(id.value)); }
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
            release_prefix(l);
            l = {};
        }
    } else if (pause_) {
        result.kind = ContextProgress::Kind::Pause;
        auto& l = lane(*pause_);
        result.request_timings     = l.timings;
        result.request_speculative = l.speculation;
        if (result.published) { capture_generated(l, pause_->lane, 1, true); }
        runtime::paged_prefix::CacheLedger::Paused published;
        release_prefix(l, result.published ? &published : nullptr);
        if (result.published) {
            l.pages.clear();
            l.permit.release();
            result.paused.emplace(ResumeState{std::move(l), std::move(published)});
        }
        l = {};
        pause_.reset();
    } else {
        throw std::logic_error("Mistral 5 has no context transaction");
    }
    return result;
}

std::uint32_t Program::pause_replay_tokens(SequenceHandle s) const noexcept {
    if (!valid(s)) { return 0; }
    // What the resume is expected to restore: the deepest snapshot below
    // the frontier that this binding used or captured.
    const auto& l = lanes_[s.lane];
    if (captures_generated(l, 1)) { return 0; }
    const auto end = std::max(l.processed, l.replay_end);
    const auto kept = l.prefix.deepest();
    return end - (kept < end ? kept : 0);
}

bool Program::start_pause(SequenceHandle s, runtime::ExecutionTiming*) {
    if (!valid(s) || pending_ || has_context_transaction()) { return false; }
    pause_ = s;
    return true;
}

// Whether the experts' 8-bit activations are summed one way in calls of up to kCpuSharedColumns and another in wider ones.
static bool narrow_a8(const TextTrunk& model) noexcept { return !model.lossless && model.layers.front().mxfp8_experts; }

bool Program::prompt_route() const noexcept {
    return plan_.prompt_experts != PromptExperts::A16 || plan_.bf16_prompt_mma || model_.prompt_tiles || narrow_a8(model_);
}

int Program::generated_limit() const noexcept {
    // Replayed tokens take the sums they were decoded with (IC-D229).
    return prompt_route() ? std::min(prompt_limit(), narrow_a8(model_) ? kCpuSharedColumns : kResidentPromptColumns) : prompt_limit();
}

ReplayProgress Program::advance_replay(SequenceHandle s, runtime::ExecutionTiming*) {
    const auto start = Clock::now();
    wait_ns_ = 0;
    auto& l = lane(s);
    if (pending_ || l.replay_end <= l.processed) { throw std::logic_error("invalid Mistral 5 replay"); }
    auto n = std::min<std::uint32_t>(prompt_limit(), l.replay_end - l.processed);
    if (prompt_route()) { // prompt tokens repeat it, generated ones the exact one
        n = l.processed < l.prompt ? std::min<std::uint32_t>(n, l.prompt - l.processed)
                                   : std::min<std::uint32_t>(n, static_cast<std::uint32_t>(generated_limit()));
    }
    if (!l.prefix.taps.empty()) { n = std::min(n, l.prefix.taps.front().position - l.processed); } // below replay_end: a cut's
    (void)pair_boundaries(l, static_cast<int>(n)); // the sums the prompt's own calls had
    run({&s, 1}, n, false, false);
    if (l.gate.cut() && l.processed < l.prompt) { l.gate.cut_tokens += std::min(n, l.prompt - l.processed); }
    l.processed += n;
    const bool complete = l.processed == l.replay_end;
    if (complete) {
        l.replay_end = 0;
        recount(static_cast<int>(s.lane));
    }
    sync();
    if (l.processed < l.prompt) { capture_prefix(l, s.lane); } // before the promotions (settle_experts)
    if (route_columns_) { settle_experts({}, !complete); }
    return {n, complete, elapsed(start, wait_ns_)};
}

runtime::ResourceReservation Program::reserve_units(std::span<const ExecutionUnit> units, runtime::ReserveMode mode) {
    if (pending_) { throw std::logic_error("Mistral 5 pending output"); }
    for (const auto& u : units) {
        auto& l = lane(u.sequence);
        auto end = l.processed;
        switch (u.kind) {
        case ExecutionUnitKind::Prefill:
            end = std::min(l.prompt, l.processed + static_cast<std::uint32_t>(plan_.prompt_step()));
            break;
        case ExecutionUnitKind::Replay: end = l.replay_end; break;
        case ExecutionUnitKind::Decode:
            // The pending inputs, then at most one draft fewer than the
            // remaining outputs (decode keeps a correction position).
            end = static_cast<std::uint32_t>(l.tokens.size()) +
                  std::min(static_cast<std::uint32_t>(plan_.window()), std::max(1U, u.tokens) - 1);
            break;
        // Control only extends the host ledger. The decode after it
        // reserves the forced inputs along with its own round.
        case ExecutionUnitKind::Control:
        case ExecutionUnitKind::Normalize: continue;
        }
        const auto need = pages_through(end);
        const auto have = static_cast<std::uint32_t>(l.pages.size()) + l.permit.pages();
        if (need <= have) { continue; }
        const auto more = need - have;
        if (mode == runtime::ReserveMode::Reclaim) { (void)make_room(more); }
        if (const auto free = pool_->available_pages(); free < more) {
            return {.shortage = {.main_kv_pages = more - free}};
        }
        pool_->resize_reservation(l.permit, l.permit.pages() + more);
    }
    return {.reserved = true};
}

void Program::switch_cut(std::uint32_t slot, bool cut) {
    if (plan_.dynamic_ablation) {
        auto* flags = static_cast<std::uint8_t*>(plan_.cut_switch.bind(backing_).data);
        CUDA_CHECK(cudaMemsetAsync(flags + slot, int(cut), 1, device_.stream));
    }
}

bool Program::probe_gate(SequenceHandle s) {
    auto& l = lane(s);
    const auto& gate = *model_.gate;
    const auto hidden = plan_.readout.bind(backing_);
    for (std::size_t i = 0; i < gate.layers.size(); ++i) {
        const auto row = hidden.slice(1, gate.layers[i], 1);
        CUDA_CHECK(cudaMemcpyAsync(gate_rows_.data() + i * 3072, row.data, row.bytes(),
                                   cudaMemcpyDeviceToHost, device_.stream));
    }
    sync();
    const double score = ablate::gate_score(gate, gate_rows_.data(), 3072);
    if (!ablate::record_gate_score(l.gate, score, gate, gate_table_)) {
        expert_diagnostic(DiagnosticLevel::Warning, "Mistral 5 ablation gate ignored nonfinite features");
    }
    if (!l.gate.cut()) { return false; }
    if (route_columns_) { settle_experts(); }
    // The lane may share its pages with the cache. Its resume takes others,
    // and the deepest of the cut's own state that the cache holds.
    if (prefix_ && l.source->reusable && l.options.allow_prefix_reuse) {
        auto cut = std::make_shared<PreparedPromptData>(*l.source);
        key_by_cut(*cut);
        l.source = std::move(cut);
    }
    l.restart = true;
    return true;
}

std::uint32_t Program::tail_tap(const Lane& l) const noexcept {
    const auto& taps = l.prefix.taps;
    if (!plan_.tail_state.bytes || flags_ || taps.size() != 1 || taps[0].position + 1 != l.prompt || taps[0].position <= l.processed || l.media ||
        l.replay_end || l.restart || l.gate.undecided() || l.gate.limit() || !l.options.requested_output_tokens) {
        return 0;
    }
    const auto width = taps[0].position - l.processed;
    if (width >= static_cast<std::uint32_t>(std::min(prompt_limit(), plan_.chunk))) { return 0; }
    // The reply's first token must not take another arithmetic than in a call of its own. mxfp4-bf16-short-prompt asks for that
    // of the wider calls. Without it no call under kAheadPromptColumns is mixed.
    const int columns = static_cast<int>(width) + 1;
    const auto experts = prompt_experts(columns);
    return experts == prompt_experts(1) || (experts == PromptExperts::Mixed && columns < kAheadPromptColumns) ? width : 0;
}

std::uint32_t Program::next_prompt_call(const Lane& l) const noexcept {
    if (const auto tap = tail_tap(l)) { return tap + 1; }
    auto n = std::min<std::uint32_t>(std::max(prompt_limit(), pair_limit(l)), l.prompt - l.processed);
    if (const auto probe = l.gate.limit()) { n = std::min(n, *probe + 1 - l.processed); }
    return l.prefix.taps.empty() ? n : std::min(n, l.prefix.taps.front().position - l.processed);
}

bool Program::prefill_may_complete(SequenceHandle s) const noexcept {
    if (!valid(s)) { return false; }
    const auto& l = lanes_[s.lane];
    return !l.replay_end && l.processed < l.prompt && l.processed + next_prompt_call(l) == l.prompt;
}

PrefillProgress Program::advance_prefill(SequenceHandle s, runtime::ExecutionTiming*, runtime::TokenMaskProvider* masks) {
    const auto start = Clock::now();
    wait_ns_ = 0;
    auto& l = lane(s);
    if (pending_ || l.processed >= l.prompt) { throw std::logic_error("invalid Mistral 5 prefill frontier"); }
    const auto probe = l.gate.limit();
    if (probe && *probe < l.processed) { throw std::logic_error("missed Mistral 5 gate probe"); }
    const auto n = next_prompt_call(l);
    const double encoded = l.timings.vision_seconds; // before this call: what it adds is no prompt time (IC-D239)
    PrefillProgress result;
    result.summary.prompt_tokens = l.prompt;
    result.summary.reused_prompt_tokens = l.reused;
    if (l.reused) { result.summary.prefix_reuse_path = PrefixReusePath::HybridSnapshot; }
    const auto time = [&] {
        result.timing = elapsed(start, wait_ns_);
        l.timings.prefill_seconds += std::max(0.0, result.timing.elapsed_ns() * 1e-9 - (l.timings.vision_seconds - encoded));
    };
    if (encode_ahead(s, n)) {
        time();
        return result;
    }
    if (const int second = pair_boundaries(l, static_cast<int>(n)); second && shares_boundaries(s)) {
        const auto spare = 1U - s.lane;
        run_boundaries(s, n, second, spare);
        result.processed_prompt_tokens = n + second;
        index_copies(s.lane, l.processed + result.processed_prompt_tokens);
        sync();
        l.processed += n;
        capture_prefix(l, spare);
        l.processed += second;
        capture_prefix(l, s.lane);
        if (route_columns_) { settle_experts({}, true); }
        time();
        return result;
    }
    result.processed_prompt_tokens = n;
    result.complete = l.processed + n == l.prompt;
    const bool sample = result.complete && l.options.requested_output_tokens != 0;
    // A client may return only visible text or a tool call, without reasoning. Keep
    // the prompt just before generation even when the user turn follows a nearby
    // shared system or tools boundary. Only use the call already scheduled.
    if (sample && plan_.free_resume && lanes_.size() == 1 && l.prefix.identity && l.prefix.taps.empty() &&
        !l.options.background && !l.media && l.prefix.captures.size() < prefix_->taps().max_new_taps &&
        n > pc::kMinimumForwardTokens && n <= pc::kMinimumTapSeparation &&
        (l.source->history == ReplyHistory::Answer || l.source->history == ReplyHistory::Unknown) &&
        (!plan_.mtp || (l.prompt - 1) % pc::kBlockTokens) && l.source->can_restore(l.prompt - 1)) {
        l.prefix.taps.push_back({.position = l.prompt - 1, .placement = pc::TapPlacement::Flexible});
        if (!tail_tap(l)) { l.prefix.taps.clear(); }
    }
    const int tap = static_cast<int>(tail_tap(l));
    // What the call publishes inside it goes again if the call, or the draw behind it, fails.
    struct Withdraw {
        bool& withdraw;
        bool armed;
        ~Withdraw() { withdraw = withdraw || armed; }
    } published{l.prefix.withdraw, tap != 0};
    run({&s, 1}, n, false, sample, false, nullptr, false, nullptr, {}, tap);
    l.processed += n;
    if (!sample) { index_copies(s.lane, l.processed); } // while the call runs; with a first token to draw, once that is launched (draw)
    if (probe) { l.gate.stock_tokens += n; }
    if (l.gate.cut()) { l.gate.cut_tokens += n; }
    const auto advanced = l.processed;
    if (probe && *probe + 1 == advanced && probe_gate(s)) {
        // The stock call is dropped: the resumed lane computes the prompt with the cut up to where it began, and goes on.
        l.processed -= n;
        result.processed_prompt_tokens = 0;
        result.recut_prompt_tokens = n;
        result.complete = false;
        result.ablation_restart = true;
    } else if (sample) {
        if (!l.options.readout_tokens.empty()) { result.readout.emplace(); }
        result.pending.emplace(draw({&s, 1}, false, masks, result.readout ? &*result.readout : nullptr));
        published.armed = false;
    } else {
        sync();
        if (!result.complete) { capture_prefix(l, s.lane); }
        if (route_columns_) { settle_experts({}, !result.complete); }
    }
    time();
    return result;
}

std::optional<int> Program::draft_extent(const Lane& l, std::uint32_t remaining, std::size_t row,
                                         const runtime::TokenMaskProvider* masks) const {
    int extent = static_cast<int>(std::min<std::uint32_t>(plan_.drafts, std::max(1U, remaining) - 1));
    const auto& constraint = l.options.constraint;
    if (constraint.empty()) { return extent; }
    // Teacher forcing has one permitted ID at each step, so its target is
    // a point mass. Any other constraint takes the ordinary draw.
    if (masks && (masks->constrained(row) || masks->reasoning_ban(row).close >= 0)) { return {}; }
    const auto single = [&, first = l.tokens.size() - l.prompt](int j) {
        return first + j < constraint.steps.size() && constraint.steps[first + j].size() == 1;
    };
    if (!single(0)) { return {}; }
    // Without an observed distribution there is nothing to verify.
    if (!constraint.capture_logits && constraint.observe.empty()) { return 0; }
    int forced = 0;
    while (forced < extent && single(forced + 1)) { ++forced; }
    return forced;
}

void Program::index_copies(std::uint32_t slot, std::size_t end) {
    if (!plan_.copies) { return; }
    auto& l = lanes_[slot];
    if (!l.indexed) {
        l.indexed = runtime::speculative::begin_history(proposers_, slot, l.tokens, [&](std::size_t i) { return !lanes_[i].active; },
            runtime::speculative::NgramProposer::Reuse::AlsoShortRetry);
        if (l.indexed >= l.prompt) { proposers_[slot]->follow_records(l.source->records); } // the index holds the whole prompt
    }
    end = std::min(end, l.tokens.size());
    if (l.indexed >= end) { return; }
    auto& proposer = *proposers_[slot];
    const std::span<const TokenId> tokens(l.tokens);
    if (l.indexed < l.prompt && end >= l.prompt) { // the prompt's end: its listings follow it
        proposer.append(tokens.subspan(l.indexed, l.prompt - l.indexed));
        proposer.ingest_latest(l.source->listings, l.tokens.size());
        proposer.follow_records(l.source->records);
        l.indexed = l.prompt;
    }
    proposer.append(tokens.subspan(l.indexed, end - l.indexed));
    l.indexed = end;
}

runtime::speculative::NgramMatch Program::find_copy(SequenceHandle s, std::uint32_t remaining) {
    const auto& l = lane(s);
    if (!plan_.copies || !l.options.constraint.empty() || remaining < 2) { return {}; }
    index_copies(s.lane, l.tokens.size());
    const auto held = (l.pages.size() + l.permit.pages()) * kPagedKVPageSize;
    const auto room = std::min(held, static_cast<std::size_t>(plan_.context)) - l.processed - 1;
    const auto limit = std::min<std::size_t>({static_cast<std::size_t>(plan_.copies), remaining - 1, room});
    if (!limit) { return {}; }
    return proposers_[s.lane]->propose(l.tokens, static_cast<std::uint32_t>(limit), plan_.copy_match);
}

int Program::draft_room(const Lane& l) const noexcept {
    const auto held = (l.pages.size() + l.permit.pages()) * kPagedKVPageSize;
    const auto end = std::min(held, static_cast<std::size_t>(plan_.context));
    return static_cast<int>(end) - static_cast<int>(l.processed) - 1;
}

PendingBatch Program::decode(std::span<const SequenceHandle> rows, std::span<const runtime::RoundBudget> budgets,
                             runtime::ExecutionTiming*, runtime::TokenMaskProvider* masks) {
    const auto start = Clock::now();
    wait_ns_ = 0;
    if (pending_ || rows.empty() || rows.size() != budgets.size() || rows.size() > lanes_.size()) {
        throw std::logic_error("invalid Mistral 5 decode batch");
    }
    bool close_pair = false;
    for (const auto s : rows) {
        auto& l = lane(s);
        // A one-token thinking close leaves two known inputs. Automatic MTP
        // can process both with the generated-token replay kernels and draw
        // directly from the last one, saving a separate round for the anchor.
        if (l.processed + 2 == l.tokens.size() && l.processed >= l.prompt && rows.size() == 1 && plan_.auto_drafts &&
            !model_.lossless && !model_.dynamic_lora && l.options.constraint.empty() && generated_limit() >= 2) {
            close_pair = true;
            continue;
        }
        // A control row can have additional committed input tokens.
        while (l.processed + 1 < l.tokens.size()) {
            const auto n = std::min<std::size_t>(static_cast<std::size_t>(generated_limit()), l.tokens.size() - 1 - l.processed);
            run({&s, 1}, static_cast<int>(n), false, false);
            if (route_columns_) {
                sync();
                settle_experts();
            }
            l.processed += static_cast<std::uint32_t>(n);
        }
    }
    const bool copying = plan_.copies && rows.size() == 1 && !close_pair;
    // Two requests: every row that has a copy verifies it, in one round.
    using runtime::speculative::CopyPolicy;
    const bool pair = rows.size() == 2 && !plan_.pair_copies().empty();
    std::array<runtime::speculative::NgramMatch, 2> copies;
    std::uint32_t pair_context = 0;
    const bool timed = plan_.paths && rows.size() == 1 && !close_pair;
    runtime::speculative::NgramMatch copy;
    DraftPaths tree;
    bool ahead = false; // drafted first, the verified prefix chosen then
    bool gated = false; // batch_gate_ chose whether to draft
    const auto verify_tree = [&] {
        std::array<int, kMaxPaths> extents{};
        for (int p = 0; p < tree.count; ++p) { extents[p] = static_cast<int>(tree.drafts[p].size()); }
        return speculate(rows, std::span(extents).first(tree.count), tree.width - 1, masks, {}, &tree);
    };
    auto batch = [&]() {
        if (close_pair) {
            // Both columns enter MTP history in run(). Keep the ordinary
            // decode position and random stream for the single draw.
            run(rows, 2, false, true, false, masks);
            return draw(rows, true, masks);
        }
        if (copying) {
            auto& l = lane(rows[0]);
            // The sampled marker and tool name identify a particular
            // structured proposal even before a generic copy is useful.
            const auto remaining = budgets[0].generated_tokens_remaining;
            if (l.source->call_header && plan_.auto_drafts && l.options.constraint.empty() && remaining > 1) {
                const auto body = std::span<const TokenId>(l.source->listings.front());
                const auto generated = std::span<const TokenId>(l.tokens).subspan(l.prompt);
                const auto output = generated.last(std::min(body.size(), generated.size()));
                const auto marker = std::find(output.rbegin(), output.rend(), body.front());
                if (marker != output.rend()) {
                    const auto seen = static_cast<std::size_t>(marker - output.rbegin()) + 1;
                    if (seen >= l.source->call_header && seen < body.size() &&
                        std::ranges::equal(output.last(seen), body.first(seen))) {
                        const int n = std::min({draft_room(l), static_cast<int>(remaining - 1), plan_.copies,
                                                static_cast<int>(body.size() - seen), copy_pressure_.cap()});
                        if (n > 0) {
                            copy.matched = static_cast<std::uint32_t>(seen);
                            const auto own = body.subspan(seen, n);
                            return speculate(rows, {&n, 1}, n, masks, {&own, 1});
                        }
                    }
                }
            }
            copy = find_copy(rows[0], remaining);
            const int held = static_cast<int>(copy.tokens.size());
            const int n    = long_copies ? held : copy_policy_.choose(l.copies, copy.matched, std::min(held, copy_pressure_.cap()), l.processed);
            if (n) {
                if (n <= kMaxDrafts) { tree = copy_tree(rows[0], copy, n, budgets[0].generated_tokens_remaining, masks); }
                if (tree.count) { return verify_tree(); }
                const std::span<const TokenId> own = std::span(copy.tokens).first(n);
                return speculate(rows, {&n, 1}, n, masks, {&own, 1});
            }
        }
        if (pair) {
            std::array<CopyPolicy::Row, 2> found{};
            int room = kMaxDrafts, longest = 0;
            // A row whose draw is not a drafted round's (a decision's choice, a masked step) keeps both on the ordinary route.
            for (std::size_t i = 0; i < 2; ++i) {
                if (!draft_extent(lane(rows[i]), budgets[i].generated_tokens_remaining, i, masks)) { room = 0; }
            }
            for (std::size_t i = 0; i < 2; ++i) {
                const auto& l = lane(rows[i]);
                copies[i]    = find_copy(rows[i], budgets[i].generated_tokens_remaining);
                found[i]     = {&l.pair_copies, copies[i].matched, static_cast<int>(copies[i].tokens.size())};
                room         = std::min(room, draft_room(l));
                longest      = std::max(longest, found[i].available);
                pair_context = std::max(pair_context, l.processed);
            }
            // The deepest round both rows have room for.
            auto depths = plan_.pair_copies();
            while (!depths.empty() && depths.back() > room) { depths = depths.first(depths.size() - 1); }
            int n = pair_policy_.choose(found, depths, pair_context);
            if (long_copies && longest) { n = depths.empty() ? 0 : depths.back(); }
            if (n) {
                std::array<std::span<const TokenId>, 2> kept;
                std::array<int, 2> extents{};
                for (std::size_t i = 0; i < 2; ++i) {
                    extents[i] = std::min(n, found[i].available);
                    kept[i]    = std::span<const TokenId>(copies[i].tokens).first(static_cast<std::size_t>(extents[i]));
                }
                return speculate(rows, extents, n, masks, kept);
            }
        }
        // A row verifies up to its own depth. The physical width is the
        // deepest row's, and a shorter row's remaining columns are unread.
        std::array<int, kMaxLanes> extents{};
        int drafts = 0;
        for (std::size_t i = 0; plan_.drafts && i < rows.size(); ++i) {
            const auto extent = draft_extent(lane(rows[i]), budgets[i].generated_tokens_remaining, i, masks);
            if (!extent) {
                drafts = 0;
                break;
            }
            extents[i] = *extent;
            drafts = std::max(drafts, *extent);
        }
        // Those columns still write KV. They stay inside the context and
        // the pages the row holds, whose last one is rarely full.
        for (std::size_t i = 0; drafts && i < rows.size(); ++i) {
            drafts = std::clamp(draft_room(lane(rows[i])), 0, drafts);
        }
        drafts = std::min(drafts, plan_.batch_drafts(static_cast<int>(rows.size())));
        // A row short of room verifies all it can, in one graph.
        ahead = plan_.auto_drafts && rows.size() == 1 && drafts == plan_.drafts &&
                lane(rows[0]).options.constraint.empty();
        if (ahead) { return speculate(rows, std::span(extents).first(1), drafts, masks, {}, nullptr, true); }
        drafts = std::min(drafts, plan_.chain_drafts());
        for (auto& extent : extents) { extent = std::min(extent, drafts); }
        if (plan_.auto_drafts && drafts == 1 && rows.size() > 1) {
            std::array<double, kMaxLanes> accepts{};
            for (std::size_t i = 0; i < rows.size(); ++i) { accepts[i] = lane(rows[i]).batch_draft.accept; }
            gated = true;
            if (!batch_gate_.choose(std::span(accepts).first(rows.size()))) { drafts = 0; }
        }
        if (drafts && rows.size() == 1 && extents[0] == drafts) {
            tree = draft_tree(rows[0], drafts, masks);
            if (tree.count) { return verify_tree(); }
        }
        if (drafts) { return speculate(rows, std::span(extents).first(rows.size()), drafts, masks); }
        run(rows, 1, true, true, false, masks);
        return draw(rows, true, masks);
    }();
    batch.timing_ = elapsed(start, wait_ns_);
    if (copying) { copy_pressure_.observe_round(cache_stats_.decode_routed - paced_routed_, cache_stats_.decode_hits - paced_hits_); }
    paced_routed_ = cache_stats_.decode_routed;
    paced_hits_   = cache_stats_.decode_hits;
    if (gated && std::ranges::none_of(std::span(batch.failures_).first(rows.size()), [](auto f) {
            return f != runtime::PendingRowFailure::None;
        })) {
        batch_gate_.observe_round(rows.size(), batch.width_ > 1, batch.timing_.elapsed_ns() * 1e-6);
        for (std::size_t i = 0; batch.width_ > 1 && i < rows.size(); ++i) {
            batch_gate_.observe_row(lane(rows[i]).batch_draft, batch.licensed_[i] > 1);
        }
    }
    if (ahead) {
        const int verified = static_cast<int>(batch.width_) - 1;
        depth_policy_.observe(lane(rows[0]).depth, std::span(odds_).first(proposed_), verified,
                              verified ? batch.licensed_[0] - 1 : 0, batch.timing_.elapsed_ns() * 1e-6, proposal_ms_,
                              proposal_end(0, plan_.drafts));
    }
    if (pair && batch.failures_[0] == runtime::PendingRowFailure::None && batch.failures_[1] == runtime::PendingRowFailure::None) {
        const auto ms = batch.timing_.elapsed_ns() * 1e-6;
        for (std::size_t i = 0; i < 2; ++i) {
            auto& request    = lane(rows[i]).pair_copies;
            const int tokens = batch.licensed_[i];
            const auto& own  = copies[i];
            if (batch.copied_) {
                CopyPolicy::observe_kept(request, own.matched, batch.extents_[i], tokens - 1);
                continue;
            }
            const auto gave = std::span(batch.tokens_).subspan(i * batch.width_, static_cast<std::size_t>(tokens));
            pair_policy_.observe_offer(request, own.matched, own.tokens, gave);
            CopyPolicy::observe_ordinary_row(request, !own.tokens.empty(), tokens);
        }
        const int depth = static_cast<int>(batch.width_) - 1;
        if (batch.copied_) { pair_policy_.observe_copy_time(depth, pair_context, ms); }
        else { pair_policy_.observe_ordinary_time(depth, pair_context, ms); }
    }
    if ((copying || timed) && batch.failures_[0] == runtime::PendingRowFailure::None) {
        auto& l = lane(rows[0]);
        const auto ms = batch.timing_.elapsed_ns() * 1e-6;
        const int tokens = batch.licensed_[0];
        if (!batch.copied_) { copy_policy_.observe_offer(l.copies, copy.matched, copy.tokens, std::span(batch.tokens_).first(static_cast<std::size_t>(tokens))); }
        if (batch.paths_) {
            using Tree = runtime::speculative::CopyPolicy::Tree;
            copy_policy_.observe_tree(l.copies, tree.neural ? Tree::Drafter : Tree::Copy, copy.matched,
                                      static_cast<int>(tree.drafts[0].size()), std::min(batch.main_accepted_, tokens - 1),
                                      tokens, tree.columns(), l.processed, ms);
        } else if (batch.copied_) {
            copy_policy_.observe_copy(l.copies, copy.matched, batch.extents_[0], tokens - 1, l.processed, ms);
            copy_pressure_.observe_copy(batch.extents_[0], tokens - 1);
        } else {
            copy_policy_.observe_ordinary(l.copies, !copy.tokens.empty(), batch.extents_[0], tokens, l.processed, ms);
        }
    }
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
        if (!within_plan(lane(s).tokens.size() + stride <= static_cast<std::size_t>(plan_.context + 1))) {
            throw PlanExceeded("Mistral 5 control beyond context");
        }
    }
    for (std::size_t i = 0; i < rows.size(); ++i) {
        auto& l = lane(rows[i]);
        const auto span = tokens.subspan(i * stride, stride);
        for (std::uint32_t j = 0; j < stride; ++j) { l.forced.push_back(static_cast<std::uint32_t>(l.tokens.size()) + j); }
        l.tokens.insert(l.tokens.end(), span.begin(), span.end());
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
                (!d.accepted_tokens || d.accepted_tokens > static_cast<unsigned>(pending.licensed_[i]) ||
                 (!d.terminal && d.accepted_tokens != static_cast<unsigned>(pending.licensed_[i]))))) {
            throw std::logic_error("Mistral 5 invalid generation decision");
        }
    }
    const auto settle = [&] {
        if (!route_columns_) { return; }
        std::array<std::uint8_t, kMaxVerifyColumns> live{};
        for (std::size_t i = 0; i < decisions.size(); ++i) {
            std::fill_n(live.begin() + (i + pending.winner_) * pending.width_, decisions[i].accepted_tokens, std::uint8_t{1});
        }
        // A final prompt call has many columns for each of its requests.
        if (pending.width_ > 1) {
            settle_experts(std::span(live).first(std::max<std::size_t>(decisions.size(), pending.paths_) * pending.width_));
        } else if (route_decode_) { settle_experts(std::span(live).first(decisions.size())); }
        else if (std::any_of(live.begin(), live.end(), [](auto kept) { return kept != 0; })) { settle_experts(); }
        else { close_tier_round(); route_columns_ = 0; }
        // A serving client can retire its process as soon as the
        // response arrives. Publish the last buffered rounds first.
        if (trace_ && std::any_of(decisions.begin(), decisions.end(), [](const auto& d) { return d.terminal; })) {
            trace_->flush();
        }
    };
    if (pending.paths_) { commit_path(current_[0], pending, static_cast<int>(decisions[0].accepted_tokens)); }
    if (pending.width_ > 1) {
        // Rows of the replay planes are compact, state slots are
        // physical. A cancelled or failed row folds zero columns.
        std::array<ops::GdnReplayFoldRow, kMaxLanes> folds{};
        for (std::size_t i = 0; i < decisions.size(); ++i) {
            const int slot = static_cast<int>(current_[i].lane);
            folds[i] = {slot, slot, static_cast<int>(decisions[i].accepted_tokens)};
        }
        folds_.at(pending.width_ - 2).execute(std::span(folds).first(decisions.size()), device_.stream);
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
            if (const int drafts = pending.extents_[i]) {
                ++stats.rounds;
                stats.drafted_tokens += drafts;
                if (pending.copied_) {
                    ++stats.ngram_rounds;
                    stats.ngram_drafted_tokens += drafts;
                } else if (!pending.paths_) {
                    ++stats.rounds_by_draft_length[drafts - 1];
                }
                if (pending.paths_) {
                    auto& rounds = pending.neural_ ? stats.tree_rounds : stats.ngram_tree_rounds;
                    auto& sides = pending.neural_ ? stats.tree_side_rounds : stats.ngram_tree_side_rounds;
                    auto& taken = pending.neural_ ? stats.tree_side_accepted_tokens : stats.ngram_tree_side_accepted_tokens;
                    ++rounds;
                    sides += pending.side_ > 0;
                    taken += std::min<std::uint64_t>(pending.side_, d.accepted_tokens);
                }
            } else {
                ++stats.fallback_steps;
            }
            const auto matched = std::min(d.accepted_tokens, static_cast<unsigned>(pending.licensed_[i] - 1));
            stats.accepted_tokens += matched;
            if (pending.copied_) { stats.ngram_accepted_tokens += matched; }
            for (unsigned j = 0; j < matched; ++j) { ++stats.accepted_per_position[j]; }
        } else if (stats.enabled && l.tokens.size() > l.prompt) {
            ++stats.fallback_steps;
        }
        row.speculative_counters = {stats.rounds, stats.drafted_tokens, stats.accepted_tokens, stats.fallback_steps};
        if (d.cancelled || d.failed) {
            // Non-finite state, or rows with no packed form, may lie in what the request published.
            l.prefix.withdraw = pending.failures_[i] == runtime::PendingRowFailure::NonFiniteLogits ||
                                pending.failures_[i] == runtime::PendingRowFailure::UnpackableKv;
            row.speculative = std::move(stats);
            row.disposition = d.cancelled ? runtime::CommitDisposition::CancelledReleased
                                          : runtime::CommitDisposition::FailedReleased;
            release_prefix(l);
            l = {};
            continue;
        }
        if (pending.width_ > 1 && plan_.mtp) {
            // A copy ran no draft step, so its first pair is not stored yet.
            const int offset = static_cast<int>((i + pending.winner_) * pending.width_);
            if (decisions.size() == 2 && !pending.copied_ && pending.width_ == 2 && d.accepted_tokens == 2 &&
                pair_histories_[i].ready()) {
                pair_histories_[i].launch(device_.stream);
                const auto carry = plan_.carry.bind(backing_).slice(1, static_cast<int>(current_[i].lane), 1);
                const auto last = plan_.hidden.bind(backing_).slice(1, offset + 1, 1);
                CUDA_CHECK(cudaMemcpyAsync(carry.data, last.data, carry.bytes(), cudaMemcpyDeviceToDevice, device_.stream));
            } else {
                record_history(current_[i], offset, static_cast<int>(d.accepted_tokens), !pending.copied_);
            }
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
            for (std::size_t j = 0; j < tokens.size(); ++j) {
                auto& trace = draws_[i * pending.width_ + j];
                trace.token = tokens[j];
                l.draws.push_back(std::move(trace));
            }
        }
        if (d.terminal) { row.disposition = runtime::CommitDisposition::Finishable; }
    }
    // The device folds and stores the round's history while the host does this.
    settle();
    pending_ = 0;
    pending.owner_ = nullptr;
    result.timing = elapsed(start);
    return result;
}

DiscardResult Program::abort_pending(PendingBatch&& pending) noexcept {
    if (!pending_ || pending.owner_ != this || pending.serial_ != pending_) { return {}; }
    close_tier_round();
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
    if (plan_.dynamic_ablation) { result.ablation_gate = ablate::gate_decision(l.gate, *model_.gate); }
    result.timings = l.timings;
    result.speculative = std::move(l.speculation);
    if (cache_) {
        const auto& was = l.cache_at_admission;
        result.expert_cache = ExpertCacheStats{cache_stats_.routed - was.routed, cache_stats_.hits - was.hits,
                                              cache_stats_.decode_routed - was.decode_routed,
                                              cache_stats_.decode_hits - was.decode_hits};
    }
    result.constrained_draws = std::move(l.draws);
    if (prefix_) {
        // Keep a short endpoint if the client returns reasoning or may still do so.
        // Decisions have no next turn.
        try {
            if (l.options.publish_endpoint) {
                const auto history = l.source->history;
                const bool repeats = lanes_.size() == 1 && (history == ReplyHistory::WithReasoning || history == ReplyHistory::Unknown);
                capture_generated(l, s.lane, repeats ? pc::kMinimumForwardTokens : pc::kBlockTokens);
            }
        } catch (const DeviceMemoryExhausted&) {
            result.device_error = std::current_exception(); // the reply is whole; the Engine recovers the device
        }
        catch (const std::exception& e) {
            expert_diagnostic(DiagnosticLevel::Warning, std::string("Mistral 5 did not cache a reply: ") + e.what());
        }
        l.prefix.finished = true;
    }
    release_prefix(l);
    result.cache_created_prompt_tokens = l.cached;
    l = {};
    if (!expert_file_.empty() && std::none_of(lanes_.begin(), lanes_.end(), [](const Lane& x) { return x.active; })) {
        save_expert_state(false);
    }
    return result;
}

void Program::fail_all_cleanup() noexcept {
    head_inputs_.reset(); // the failed round may not have sent them
    close_tier_round();
    route_columns_ = 0;
    pending_ = 0;
    binding_.reset();
    pause_.reset();
    for (auto& l : lanes_) {
        release_prefix(l);
        l = {};
    }
}

bool Program::recover_after_failure(runtime::RecoveryCause cause) noexcept {
    struct Steps {
        Program& p;
        void open_gates() {} // no round of this family waits for the host behind a gate
        bool needs_refill(runtime::RecoveryCause why) const {
            return p.cache_ && (why == runtime::RecoveryCause::MemoryShortage || p.cache_->half_changed());
        }
        void forget_loans() { p.cache_->forget_loans(); }
        bool wait() {
            const auto calls  = cudaStreamSynchronize(p.device_.stream), copies = cudaStreamSynchronize(p.device_.transfer_stream);
            const bool staged = p.stage_.drain();
            return calls == cudaSuccess && copies == cudaSuccess && staged;
        }
        void release_requests(runtime::RecoveryCause) { p.fail_all_cleanup(); }
        void forget_rounds() {} // fail_all_cleanup's
        // A failed service or a missed heartbeat poisons its shared channel: no round is admitted on that instance.
        bool reset_services() {
            return !p.quarantined_ring_.valid() && (!p.expert_error_ || *static_cast<const std::uint32_t*>(p.expert_error_->data()) == 0);
        }
        bool rebuild_stores(runtime::RecoveryCause why, bool refill) {
            if (why == runtime::RecoveryCause::MemoryShortage && p.prefix_) { p.ledger_.rebuild(*p.prefix_); }
            if (refill) {
                if (!p.cache_->rebuild(p.device_.stream)) { return false; }
                if (p.elastic_) { p.elastic_->resync(); }
            }
            return true;
        }
    };
    return runtime::recover_program(Steps{*this}, cause);
}

PhysicalUsage Program::physical_usage() const noexcept {
    PhysicalUsage result;
    result.capacity.state_slots = plan_.lanes;
    result.capacity.main_kv_pages = plan_.kv_pages();
    if (pool_) {
        result.occupied.main_kv_pages = pool_->allocated_pages() + pool_->reserved_pages() -
                                        static_cast<std::uint32_t>(shadow_pages_.size());
    }
    for (const auto& l : lanes_) { result.occupied.state_slots += l.active; }
    return result;
}

MemoryUsage Program::memory_usage() const noexcept {
    MemoryUsage usage;
    const auto physical = physical_usage();
    usage.device.drafter = model_.draft_weight_bytes;
    usage.device.cuda_graphs = graph_bytes_;
    usage.device.reserved = graph_allowance_ > graph_bytes_ ? graph_allowance_ - graph_bytes_ : 0;
    usage.device.weights = memory_summary().weights.capacity_bytes - usage.device.drafter;
    usage.device.adapter = model_.adapter_bytes();
    usage.device.kv = plan_.state.main.payload_bytes();
    if (plan_.state.draft) { usage.device.mtp_kv = plan_.state.draft->payload_bytes(); }
    auto fixed = usage.device.kv + usage.device.mtp_kv + plan_.pages.region.bytes;
    if (kv_) {
        // What is backed now, split as the planes are.
        const auto backed = static_cast<double>(kv_->mapped_bytes()) / (usage.device.kv + usage.device.mtp_kv);
        usage.device.mtp_kv = static_cast<std::uint64_t>(usage.device.mtp_kv * backed);
        usage.device.kv = kv_->mapped_bytes() - usage.device.mtp_kv;
        fixed = plan_.pages.region.bytes;
    }
    usage.device.kv += plan_.pages.region.bytes;
    usage.device.kv_used = plan_.state.main.payload_bytes() / physical.capacity.main_kv_pages *
                           (pool_ ? pool_->allocated_pages() : 0);
    usage.device.staging = plan_.staging.bytes;
    usage.device.workspace = plan_.main.bytes + plan_.experts.bytes + plan_.sample.bytes -
                             (plan_.shared_staging ? plan_.staging.bytes : 0);
    usage.device.state = plan_.bytes - fixed - usage.device.staging - usage.device.workspace;
    if (cache_) {
        usage.device.experts = cache_->pool_bytes();
        usage.device.expert_frames = cache_->frames();
        // The frame, route and landing tables have identical host mirrors.
        usage.host.staging = cache_->pinned_bytes();
        usage.device.staging += cache_->pinned_bytes();
        usage.host.staging += channel_staging();
        if (cpu_) { usage.device.staging += sizeof(std::uint32_t); }
        if (fetch_) { usage.device.staging += sizeof(std::uint32_t); }
    }
    usage.host.weights = model_.pinned_weights();
    usage.host.experts = host_expert_bytes();
    usage.host.expert_records = sources_.size() * 512;
    if (prefix_) {
        const auto stats = hybrid_stats();
        usage.host.prefix = prefix_->pinned_bytes();
        usage.host.prefix_used = (stats.host_slabs - stats.host_free_slabs) * stats.host_slab_bytes;
        const auto cached = stats.device_evictable_blocks * (plan_.state.main.payload_bytes() /
                                                            physical.capacity.main_kv_pages);
        const auto draft = plan_.state.draft ? stats.device_evictable_blocks *
            (plan_.state.draft->payload_bytes() / physical.capacity.main_kv_pages) : 0;
        usage.device.kv -= cached;
        usage.device.kv_used -= cached;
        usage.device.mtp_kv -= draft;
        usage.device.prefix = cached + draft;
    }
    return usage;
}

} // namespace infernix::models::mistral5
