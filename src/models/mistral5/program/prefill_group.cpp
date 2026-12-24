// Prompts admitted together run their last prompt call as one
// (--fast-path prefill-groups). A short call is mostly its routed experts, so the
// group stages, copies and computes each layer's experts once. Every
// request's mixers run on its own columns and state. All other prompt
// arithmetic is per column and independent of the call's width, so a
// request gets the same bits alone or grouped.
#include "models/mistral5/program/program.h"

#include "infernix/ops/rows.h"

#include <algorithm>
#include <stdexcept>

namespace infernix::models::mistral5 {

int Program::group_unit(SequenceHandle s) const noexcept {
    if (!valid(s)) { return 0; }
    const auto& l = lanes_[s.lane];
    // A pending tap, an image or a gate probe ends a call of its own.
    if (l.replay_end || l.processed >= l.prompt || !l.prefix.taps.empty() || l.media || l.gate.limit() ||
        !l.options.requested_output_tokens || !l.options.readout_tokens.empty()) {
        return 0;
    }
    const auto columns = l.prompt - l.processed;
    return columns <= static_cast<std::uint32_t>(group_limit()) ? static_cast<int>(columns) : 0;
}

int Program::group_limit() const noexcept {
    // Within the resident scratch, so no group borrows expert frames.
    return plan_.prefill_groups ? std::min(plan_.resident_columns, kResidentPromptColumns) : 0;
}

bool Program::prefill_joins(std::span<const SequenceHandle> units, SequenceHandle companion) const {
    if (units.empty() || units.size() >= lanes_.size() || std::find(units.begin(), units.end(), companion) != units.end()) {
        return false;
    }
    int columns = group_unit(companion);
    if (!columns) { return false; }
    for (const auto s : units) {
        const int unit = group_unit(s);
        if (!unit) { return false; }
        columns += unit;
    }
    return columns <= group_limit();
}

PrefillGroupProgress Program::advance_prefill_group(std::span<const SequenceHandle> rows, runtime::ExecutionTiming*,
                                                    runtime::TokenMaskProvider* masks) {
    const auto start = std::chrono::steady_clock::now();
    wait_ns_ = 0;
    const int count = static_cast<int>(rows.size());
    if (pending_ || count < 2 || !prefill_joins(rows.first(count - 1), rows.back())) {
        throw std::logic_error("invalid Mistral 5 prefill group");
    }
    const auto stream = device_.stream;
    std::array<std::array<GdpState, 32>, kMaxLanes> states;
    std::array<TrunkCall::Segment, kMaxLanes> segments;
    std::array<std::int32_t, kMaxLanes> last{};
    std::array<int, kResidentPromptColumns> ids{};
    if (state_.recurrent.size() > states[0].size()) { throw std::invalid_argument("too many Mistral 5 GDP layers"); }
    int n = 0;
    for (int i = 0; i < count; ++i) {
        const auto& l = lane(rows[i]);
        const int slot = static_cast<int>(rows[i].lane);
        const int width = group_unit(rows[i]);
        std::copy_n(l.tokens.begin() + l.processed, width, ids.begin() + n);
        for (std::size_t j = 0; j < state_.recurrent.size(); ++j) {
            states[i][j] = {state_.recurrent[j].history.slice(2, slot, 1), state_.recurrent[j].recurrent.slice(3, slot, 1)};
        }
        segments[i] = {.first = n, .columns = width, .recurrent = std::span(states[i]).first(state_.recurrent.size()),
                       .sparse = page_call({&rows[i], 1}, 0, width, false, i, n)};
        n += width;
        last[i] = n - 1;
    }
    const auto inputs = plan_.ids.bind(backing_).slice(0, 0, n);
    upload_pinned(inputs.data, ids.data(), inputs.bytes(), stream);
    if (cpu_ && n <= cpu_prompt_columns_) { cpu_->wake(); }
    if (cache_) { cache_->before_round(stream, false); }
    auto whole = segments[0].sparse;
    whole.batch.width = n;
    forward_body(whole, segments[0].recurrent, false, false, cache_ ? static_cast<int>(cache_->reserved_per_layer()) : 0,
                 {}, {}, false, true, false, std::span(segments).first(count));
    support_ = leads_ = 0; // the last decode round's: this draw reads the whole head
    {
        auto scope = main_.scope();
        auto ends = main_.alloc(DType::BF16, {3072, count});
        ops::gather_listed_columns(prompt_rows(PromptRows::Hidden, n), std::span(last).first(count), ends, stream);
        auto logits = plan_.logits.bind(backing_).slice(1, 0, count);
        const ops::LoraLaneMask every; // no grouped prefill under a gate
        vocabulary_logits(model_, ends, logits, main_, stream, &every);
    }
    if (plan_.drafts) {
        for (int i = 0; i < count; ++i) {
            record_history(rows[i], segments[i].first, segments[i].columns);
        }
    }
    if (cache_) {
        cache_->enqueue_route_download(stream, n);
        if (trace_) {
            namespace eo = runtime::expert_offload;
            trace_round_.kind = eo::RouteTraceKind::PrefillChunk;
            trace_round_.rows = 1;
            trace_round_.width = trace_round_.tokens = n;
            trace_round_.position = eo::RouteTrace::kUnknownPosition;
            trace_round_.frames = cache_->frames();
            trace_lanes_[0] = static_cast<int>(rows.front().lane);
        }
        route_columns_ = n;
        route_decode_ = false;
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
        progress.complete = true;
        l.processed = l.prompt;
        if (l.gate.cut()) { l.gate.cut_tokens += segments[i].columns; }
        result.completed.push_back(static_cast<std::uint32_t>(i));
    }
    result.pending.emplace(draw(rows, false, masks));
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
