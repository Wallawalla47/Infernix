// A group reads each expert once. Mixers, page maps and draft history stay per lane.
// All lanes either reach a snapshot or chunk boundary, or all draw their first token.
#include "models/mistral5/program/program.h"

#include <algorithm>
#include <stdexcept>

namespace infernix::models::mistral5 {

std::span<GdpState> Program::prompt_state(int slot, std::span<GdpState> views) {
    if (state_.recurrent.size() > views.size()) { throw std::invalid_argument("too many Mistral 5 GDP layers"); }
    for (std::size_t j = 0; j < state_.recurrent.size(); ++j) {
        views[j] = {state_.recurrent[j].history.slice(2, slot, 1), state_.recurrent[j].recurrent.slice(3, slot, 1)};
    }
    return views.first(state_.recurrent.size());
}

// Two adjacent shared prefixes (e.g. tools and system instructions) can use one expert pass.
// Both calls stop short of sampling. Their combined extent must fit the current prompt permit.
// The second one's tokens behind a call of `first`, by the prompt alone (0: none).
int Program::adjacent_boundary(const Lane& l, int first) const noexcept {
    if (lanes_.size() != 2 || plan_.state.spec.storage != KvCacheStorage::Int8Group64 || tier_ || first < kAheadPromptColumns) { return 0; }
    const auto& taps = l.prefix.taps;
    if (l.media || !l.options.readout_tokens.empty() || taps.size() < 2 || !taps[0].boundary || !taps[1].boundary ||
        taps[0].position != l.processed + first || taps[1].position >= l.prompt ||
        taps[1].position - l.processed > static_cast<std::uint32_t>(prompt_limit())) { return 0; }
    const int second = static_cast<int>(taps[1].position - taps[0].position);
    if (second < kAheadPromptColumns || prompt_experts(first) == PromptExperts::A16 ||
        prompt_experts(second) != prompt_experts(first)) { return 0; }
    return second;
}

// Before a prompt call of `first` tokens: the tokens of the second call it may hold as well. The two keep the BF16 sums whether
// they share a call or not, so an idle slot changes no reply.
int Program::pair_boundaries(Lane& l, int first) noexcept {
    paired_ = false;
    const bool last = l.processed + static_cast<std::uint32_t>(first) <= l.paired_end;
    const int second = last ? 0 : adjacent_boundary(l, first);
    if (second) { l.paired_end = l.processed + static_cast<std::uint32_t>(first + second); }
    paired_ = last || second;
    return second;
}

bool Program::shares_boundaries(SequenceHandle s) const noexcept {
    const auto& l = lanes_[s.lane];
    return plan_.prefill_groups && !lanes_[1 - s.lane].active && !has_context_transaction() && !l.replay_end && !l.restart;
}

void Program::run_boundaries(SequenceHandle s, int first, int second, int spare) {
    prefix_->order_lane_reuse(spare);
    std::array<GdpState, 32> live, saved;
    const auto own = prompt_state(s.lane, live);
    const auto middle = prompt_state(spare, saved);
    const auto ids = plan_.ids.bind(backing_).slice(0, 0, first + second);
    const auto& l = lane(s);
    upload_pinned(ids.data, l.tokens.data() + l.processed, ids.bytes(), device_.stream);
    // Each GDP layer writes the first segment's result into the idle slot and reads it
    // back for the second. KV stays in the request's pages, in original token order.
    const std::array parts{
        TrunkCall::Segment{.first = 0, .columns = first, .recurrent = middle,
                           .sparse = page_call({&s, 1}, 0, first, false), .initial = own},
        TrunkCall::Segment{.first = first, .columns = second, .recurrent = own,
                           .sparse = page_call({&s, 1}, first, second, false, 0, first), .initial = middle}};
    auto whole = parts.front().sparse;
    whole.batch.width = first + second;
    whole.batch.context_bound = parts.back().sparse.batch.context_bound;
    const auto carry = plan_.mtp ? plan_.carry.bind(backing_).slice(1, spare, 1) : Tensor{};
    run_mapped({&s, 1}, whole, own, parts, {}, false, false, nullptr, false, nullptr, carry);
}

int Program::group_unit(SequenceHandle s) const noexcept {
    if (!valid(s)) { return 0; }
    const auto& l = lanes_[s.lane];
    if (l.replay_end || l.restart || l.processed >= l.prompt || l.media || l.gate.limit() ||
        !l.options.requested_output_tokens || !l.options.readout_tokens.empty()) {
        return 0;
    }
    // A short request pays more waiting for its companions than it saves on transfers.
    // The short tail after a longer request's snapshot can still join the others.
    if (l.prompt - l.reused <= kResidentPromptColumns) { return 0; }
    // A group ends at its members' snapshots. Their last tokens then share the next call.
    if (const auto tap = tail_tap(l)) { return static_cast<int>(tap); }
    return static_cast<int>(next_prompt_call(l));
}

bool Program::prefill_joins(std::span<const SequenceHandle> units, SequenceHandle companion) const {
    if (!plan_.prefill_groups || units.empty() || units.size() >= lanes_.size() ||
        std::find(units.begin(), units.end(), companion) != units.end()) {
        return false;
    }
    int columns = group_unit(companion);
    if (!columns) { return false; }
    const auto finishes = [&](SequenceHandle s, int n) {
        const auto& l = lanes_[s.lane];
        return l.processed + n == l.prompt;
    };
    const bool complete = finishes(companion, columns);
    const auto arithmetic = prompt_experts(columns);
    for (const auto s : units) {
        const int unit = group_unit(s);
        if (!unit || finishes(s, unit) != complete || prompt_experts(unit) != arithmetic) { return false; }
        columns += unit;
    }
    if (columns > prompt_limit()) { return false; }
    // Keep each prompt's own arithmetic. Mixed counts an expert's columns, which would be the whole group's.
    // The chunk budget can describe the BF16 kernel even though this group needs the exact kernel's larger workspace.
    if (arithmetic == PromptExperts::Mixed) { return false; }
    if (arithmetic == PromptExperts::A16) {
        if (columns > ops::offloaded_moe::kMaxCpuCallColumns) { return false; }
        if (prompt_experts(columns) != arithmetic) {
            // Without a loan the mixed layout reserves exact scratch only for the narrow calls.
            if (columns <= plan_.resident_columns) { return false; }
            const auto need = prompt_workspace_bytes(model_, columns, plan_.context, plan_.state.spec.storage, arithmetic,
                                                     plan_.bf16_prompt_mma, plan_.q8_dual_int8);
            if (!cache_ || prompt_loan_bytes(need) + prompt_rows_bytes(columns) > cache_->lendable_bytes()) { return false; }
        }
    }
    return true;
}

PrefillGroupProgress Program::advance_prefill_group(std::span<const SequenceHandle> rows, runtime::ExecutionTiming*,
                                                    runtime::TokenMaskProvider* masks) {
    const auto start = std::chrono::steady_clock::now();
    wait_ns_ = 0;
    const int count = static_cast<int>(rows.size());
    if (pending_ || count < 2 || !prefill_joins(rows.first(count - 1), rows.back())) {
        throw std::logic_error("invalid Mistral 5 prefill group");
    }
    paired_ = false;
    const auto stream = device_.stream;
    std::array<std::array<GdpState, 32>, kMaxLanes> states;
    std::array<TrunkCall::Segment, kMaxLanes> segments;
    const auto& front = lane(rows.front());
    const bool complete = front.processed + static_cast<std::uint32_t>(group_unit(rows.front())) == front.prompt;
    const auto ids = plan_.ids.bind(backing_);
    int n = 0;
    for (int i = 0; i < count; ++i) {
        const auto& l = lane(rows[i]);
        const int slot = static_cast<int>(rows[i].lane);
        const int width = group_unit(rows[i]);
        const auto input = ids.slice(0, n, width);
        upload_pinned(input.data, l.tokens.data() + l.processed, input.bytes(), stream);
        segments[i] = {.first = n, .columns = width, .recurrent = prompt_state(slot, states[i]),
                       .sparse = page_call({&rows[i], 1}, 0, width, false, i, n)};
        n += width;
    }
    auto whole = segments[0].sparse;
    whole.batch.width = n;
    run_mapped(rows, whole, segments[0].recurrent, std::span(segments).first(count), {}, false, complete, masks, false, nullptr);
    if (!complete) {
        for (int i = 0; i < count; ++i) { index_copies(rows[i].lane, lane(rows[i]).processed + segments[i].columns); }
        sync();
    }
    PrefillGroupProgress result;
    result.lanes.resize(count);
    for (int i = 0; i < count; ++i) {
        auto& l = lane(rows[i]);
        auto& progress = result.lanes[i];
        progress.summary.prompt_tokens = l.prompt;
        progress.summary.reused_prompt_tokens = l.reused;
        if (l.reused) { progress.summary.prefix_reuse_path = PrefixReusePath::HybridSnapshot; }
        progress.processed_prompt_tokens = segments[i].columns;
        progress.complete = complete;
        l.processed += segments[i].columns;
        if (complete) { result.completed.push_back(static_cast<std::uint32_t>(i)); }
        else { capture_prefix(l, rows[i].lane); }
    }
    if (complete) { result.pending.emplace(draw(rows, false, masks)); }
    else if (route_columns_) { settle_experts({}, true); }
    const auto whole_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start);
    result.timing.device_wait_ns = wait_ns_;
    result.timing.submit_host_ns = static_cast<std::uint64_t>(whole_ns.count()) - wait_ns_;
    for (int i = 0; i < count; ++i) {
        result.lanes[i].timing = result.timing;
        lane(rows[i]).timings.prefill_seconds += result.timing.elapsed_ns() * 1e-9;
    }
    return result;
}

} // namespace infernix::models::mistral5
