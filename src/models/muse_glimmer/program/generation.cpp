// Muse Glimmer 1.5's calls and rounds (program.h): the words of a call, prompt chunks, draft-and-verify rounds, and the
// one draw every sampled column takes.

#include "infernix/ops/sample_top_k.h"
#include "infernix/ops/sampling.h"
#include "infernix/ops/sampling_support.h"
#include "infernix/ops/token_penalties.h"
#include "models/muse_glimmer/execution/dflash2_drafter.h"
#include "models/muse_glimmer/program/program.h"
#include "models/muse_glimmer/vision/tower.h"
#include "models/score_logits.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace infernix::models::muse_glimmer {
namespace {

constexpr int kVocab = static_cast<int>(kTargetVocabSize);

double seconds(const runtime::ExecutionTiming& t) { return static_cast<double>(t.elapsed_ns()) * 1e-9; }

// What a constrained step reports of the model's distribution over its whole vocabulary.
ConstrainedDraw describe(const TokenConstraint& constraint, std::size_t step, const std::vector<float>& logits) {
    ConstrainedDraw draw;
    const LogNormalizer whole = log_normalizer(logits);
    std::vector<float> values;
    for (const TokenId id : constraint.steps.at(step)) { values.push_back(logits[static_cast<std::size_t>(id)]); }
    const LogNormalizer allowed = log_normalizer(values);
    for (const float v : values) { draw.probabilities.push_back(static_cast<float>(std::exp(allowed.logprob(v)))); }
    const double mass = whole.logprob(static_cast<float>(allowed.maximum)) + allowed.log1p_rest;
    draw.log_mass     = static_cast<float>(mass);
    draw.mass         = static_cast<float>(std::exp(mass));
    if (step < constraint.observe.size() && !constraint.observe[step].empty()) {
        draw.top_logprob = static_cast<float>(-whole.log1p_rest);
        for (const TokenId id : constraint.observe[step]) {
            draw.observed_logprobs.push_back(static_cast<float>(whole.logprob(logits[static_cast<std::size_t>(id)])));
        }
    }
    if (constraint.capture_logits) { draw.logits = logits; }
    return draw;
}

} // namespace

// Times a unit and, on every exit, detaches its clock from the Program.
class Program::Unit {
public:
    Unit(Program& program, runtime::ExecutionTiming* failed)
        : program_(program), time_(runtime::ExecutionTimingPhase::Submit, failed) {
        program_.clock_ = &time_;
    }
    ~Unit() { program_.clock_ = nullptr; }
    Unit(const Unit&)            = delete;
    Unit& operator=(const Unit&) = delete;
    [[nodiscard]] runtime::ExecutionTiming finish() {
        program_.clock_ = nullptr;
        return time_.finish();
    }

private:
    Program& program_;
    runtime::ExecutionTimingRecorder time_;
};

// ---- calls -------------------------------------------------------------------------------------------

void Program::map_pages(Lane& l, std::uint32_t slot, std::uint32_t end) {
    const std::size_t needed = pages_through(end), had = l.pages.size();
    if (had >= needed) { return; }
    std::vector<int> added;
    added.reserve(needed - had);
    while (l.pages.size() < needed) {
        DeviceKVPageLease page = pool_->materialize_one(l.permit);
        added.push_back(static_cast<int>(pool_->page_number(page.handle())));
        l.pages.push_back(std::move(page));
    }
    auto* const table = static_cast<int*>(plan_.state.tables.bind(backing_).data) +
                        static_cast<std::size_t>(slot) * plan_.state.pages_per_lane;
    upload_pinned(table + had, added.data(), added.size() * sizeof(int), device_.stream);
    l.mapped.insert(l.mapped.end(), added.begin(), added.end());
}

CallWords Program::stage_call(std::span<const SequenceHandle> rows, std::uint32_t width, int* base,
                              std::span<const TokenId> tokens, std::span<const std::uint32_t> counts) {
    const std::uint32_t total = static_cast<std::uint32_t>(rows.size()) * width;
    const CallWords host{words_.data(), total}, device{base, total};
    if (tokens.size() != total || CallWords::words(total) > words_.size()) {
        throw std::logic_error("Muse Glimmer: a call wider than planned");
    }
    for (std::uint32_t r = 0; r < rows.size(); ++r) {
        Lane& l                   = lane(rows[r]);
        const std::uint32_t slot  = rows[r].lane, first = l.processed;
        const std::uint32_t count = counts.empty() ? width : counts[r];
        map_pages(l, slot, first + count);
        host.firsts()[r] = static_cast<int>(first);
        host.lanes()[r] = host.maps()[r] = static_cast<int>(slot);
        for (std::uint32_t c = 0; c < width; ++c) {
            const std::uint32_t at = r * width + c, p = first + c;
            host.positions()[at]   = static_cast<int>(p);
            if (c >= count) {
                host.page_rows()[at] = host.ring_rows()[at] = -1;
                continue;
            }
            host.page_rows()[at]   = l.mapped[p / kPageTokens] * static_cast<int>(kPageTokens) + static_cast<int>(p % kPageTokens);
            host.ring_rows()[at]   = static_cast<int>(slot * kRingLaneRows + p % kTargetRingSlots);
        }
    }
    static_assert(sizeof(TokenId) == sizeof(int));
    std::copy(tokens.begin(), tokens.end(), host.ids());
    upload_pinned(base, host.base, CallWords::words(total) * sizeof(int), device_.stream);
    return device;
}

std::uint32_t Program::first_context_column(const Lane& l, std::uint32_t count) const noexcept {
    // The drafter's ring is next read at a snapshot, at the prompt's end or at the end of a replay or control span; only
    // the 2,048 columns before that are ever used. A request of one token drafts nothing: its ring is read at a snapshot alone.
    const std::uint32_t end  = l.processed + count;
    if (l.options.requested_output_tokens <= 1 && l.prefix.taps.empty()) { return end; }
    std::uint32_t next       = l.replay_end > l.processed
                                   ? l.replay_end
                                   : std::max(l.prompt, static_cast<std::uint32_t>(l.tokens.size()) - 1);
    if (!l.prefix.taps.empty()) { next = std::min(next, l.prefix.taps.front().position); }
    return std::clamp(next > DFlash2Drafter::kContextColumns ? next - DFlash2Drafter::kContextColumns : 0U, l.processed, end);
}

void Program::index_tokens(Lane& l, std::uint32_t slot, std::size_t most) {
    if (indexes_.empty()) { return; }
    const std::size_t end = l.indexed + std::min(most, l.tokens.size() - l.indexed);
    for (; l.indexed < end; ++l.indexed) { indexes_[slot]->append(l.tokens[l.indexed]); }
}

runtime::speculative::NgramMatch Program::propose_copy(Lane& l, std::uint32_t slot, std::uint32_t most) const {
    namespace rs              = runtime::speculative;
    const auto history        = std::span<const TokenId>(l.tokens).last(std::min(rs::kNgramMatchHistoryTokens, l.tokens.size()));
    const auto* const archive = l.source->copy_snapshot.get();
    const std::uint32_t match = plan_.spec.copy_match;
    rs::NgramMatch found;
    if (archive != nullptr && l.copy_source != 0 && l.tokens.size() >= l.copy_at) { // a copy that goes on needs no search
        const std::uint64_t offset = l.copy_offset + (l.tokens.size() - l.copy_at);
        if (offset <= ~std::uint32_t{0}) { found = archive->continue_copy(l.copy_source, static_cast<std::uint32_t>(offset), history, most, match); }
    }
    if (found.tokens.size() < most) {
        found = indexes_[slot]->propose(l.tokens, most, match);
        if (archive != nullptr && !rs::NgramProposer::maximal(found, history.size(), most)) {
            auto earlier = archive->propose(history, most, match);
            if (earlier.matched > found.matched || (earlier.matched == found.matched && earlier.tokens.size() > found.tokens.size())) {
                found = std::move(earlier);
            }
        }
    }
    l.copy_source = !found.tokens.empty() && found.archived ? found.source : 0;
    l.copy_offset = found.offset;
    l.copy_at     = l.tokens.size();
    return found;
}

void Program::fill_context(const ContextFill& fill) {
    if (fill.count != 0) { drafter_->append(fill.lane, fill.first, fill.count, fill.features, device_.stream); }
}

void Program::fill_contexts(std::span<const ContextFill> fills) {
    const auto at = [&](std::size_t r) {
        return static_cast<const std::byte*>(fills.front().features) + r * fills.front().stride * DFlash2Drafter::kFeatureRowBytes;
    };
    bool rectangle = fills.size() > 1 && fills.front().stride != 0;
    for (std::size_t r = 0; r < fills.size() && rectangle; ++r) { rectangle = fills[r].features == at(r) && fills[r].count <= fills[r].stride; }
    if (!rectangle) {
        for (const ContextFill& fill : fills) { fill_context(fill); }
        return;
    }
    std::array<DFlash2Drafter::Commit, kMaxLanes> rows{};
    for (std::size_t r = 0; r < fills.size(); ++r) { rows[r] = {fills[r].lane, fills[r].first, fills[r].count}; }
    drafter_->append_rows(std::span(rows).first(fills.size()), fills.front().features, fills.front().stride, device_.stream);
}

void Program::prompt_call(SequenceHandle s, std::uint32_t count, std::uint32_t logit_rows, void* hidden, void* columns,
                          const TrunkProbe* probe, ContextFill* later) {
    Lane& l                   = lane(s);
    const std::uint32_t first = l.processed;
    if (count == 0 || count > plan_.spec.chunk || first + count > l.tokens.size() || logit_rows > count ||
        (first < l.prompt && first + count > l.prompt)) {
        throw std::logic_error("Muse Glimmer: an invalid prompt call");
    }
    auto* const base = static_cast<int*>(plan_.prompt_words.bind(backing_).data);
    TrunkCall call;
    call.width  = count;
    call.words  = stage_call({&s, 1}, count, base, std::span(l.tokens).subspan(first, count));
    call.host   = {words_.data(), count};
    call.tables = static_cast<const int*>(plan_.state.tables.bind(backing_).data);
    call.last   = first;
    const bool prompt = first < l.prompt; // a replay's generated tokens keep the decode route's bits
    call.terms        = plan_.spec.prompt_terms && prompt;
    call.int8_scores  = plan_.spec.int8_scores && prompt;
    call.pv8          = plan_.spec.pv8 && prompt;
    if (logit_rows != 0) { call.logits = logits(logit_rows); }
    call.hidden    = hidden;
    call.columns   = columns;
    call.probe     = probe;
    call.cut_lanes = cut_lanes();
    call.selection = l.gate.cut() ? TrunkCall::Selection::Adapted : TrunkCall::Selection::Stock;
    const std::function<void(const Tensor&)> overlay = [&](const Tensor& rows) {
        vision_->overlay(l.media, first, count, static_cast<std::uint16_t*>(rows.data), device_.stream);
    };
    if (l.media) { call.embedded = &overlay; }
    const std::uint32_t column = drafter_ ? first_context_column(l, count) : first + count;
    if (column < first + count) { call.taps = taps(); }
    trunk_.enqueue(call, plan_.state, backing_, plan_.workspace.bind(backing_), device_.stream);
    if (call.taps != nullptr) {
        const ContextFill fill{s.lane, column, first + count - column,
                               static_cast<const std::byte*>(call.taps) + (column - first) * DFlash2Drafter::kFeatureRowBytes};
        if (later != nullptr) {
            *later = fill;
        } else {
            fill_context(fill);
        }
    }
    l.processed += count;
    if (l.gate.cut()) { l.gate.cut_tokens = std::max(l.gate.cut_tokens, std::min(l.processed, l.prompt) - l.prefix.base); }
    index_tokens(l, s.lane, 1U << 15U); // while the GPU computes the call: a few ms at most, however long a cached prefix is
}

bool Program::stock_batch(std::span<const SequenceHandle> rows) {
    return plan_.spec.dynamic_lora && std::ranges::none_of(rows, [&](auto s) { return lane(s).gate.cut(); });
}

void Program::enqueue_decode(std::uint32_t batch, std::uint32_t width, bool replayed, bool tree, std::uint32_t begin, std::uint32_t end, bool stock) {
    TrunkCall call;
    call.batch    = batch;
    call.width    = width;
    call.words    = {static_cast<int*>(plan_.call_words.bind(backing_).data), batch * width};
    call.host     = {words_.data(), batch * width};
    call.tables   = static_cast<const int*>(plan_.state.tables.bind(backing_).data);
    call.last     = plan_.spec.context - 1;
    call.replayed = replayed;
    call.logits   = logits(batch * width);
    call.taps     = taps();
    call.paths    = tree ? plan_.path_rows.bind(backing_).data : nullptr;
    call.cut_lanes = cut_lanes();
    call.selection = stock ? TrunkCall::Selection::Stock : TrunkCall::Selection::ByLane;
    call.begin     = begin;
    call.end       = end;
    trunk_.enqueue(call, plan_.state, backing_, plan_.workspace.bind(backing_), device_.stream);
}

void Program::decode_call(std::span<const SequenceHandle> rows, std::uint32_t width, bool drafted) {
    const auto batch = static_cast<std::uint32_t>(rows.size());
    std::array<TokenId, kMaxVerifyColumns> tokens{};
    bool copied = false;
    for (std::size_t r = 0; r < rows.size(); ++r) {
        tokens[r * width] = lane(rows[r]).tokens.back();
        if (!copies_[r].used) { continue; }
        copied            = true;
        const auto& from  = copies_[r].tokens;
        std::copy_n(from.begin(), std::min<std::size_t>(from.size(), width - 1), tokens.begin() + static_cast<std::ptrdiff_t>(r * width + 1));
    }
    const CallWords words = stage_call(rows, width, static_cast<int*>(plan_.call_words.bind(backing_).data),
                                       std::span(tokens).first(static_cast<std::size_t>(batch) * width));
    if (drafted) { // straight from the drafter: the host reads them only where a row's sampling depends on them
        const Tensor drafts         = drafter_->drafts(1);
        constexpr std::size_t kRow  = static_cast<std::size_t>(DFlash2Drafter::kDrafts) * sizeof(int);
        const std::size_t bytes     = std::min<std::size_t>((width - 1) * sizeof(int), kRow);
        const auto copy             = [&](std::size_t first, std::size_t count) {
            CUDA_CHECK(cudaMemcpy2DAsync(words.ids() + first * width + 1, width * sizeof(int),
                                         static_cast<const std::byte*>(drafts.data) + proposal_[first] * kRow, kRow, bytes, count,
                                         cudaMemcpyDeviceToDevice, device_.stream));
        };
        if (!copied && proposal_[batch - 1] == batch - 1) { // every row's, in their order
            copy(0, batch);
        } else {
            for (std::size_t r = 0; r < batch; ++r) {
                if (!copies_[r].used && proposal_[r] != kNotProposed) { copy(r, 1); }
            }
        }
    }
    if (CallGraph* const captured = graph(batch, width)) {
        captured->launch(device_.stream, stock_batch(rows));
    } else {
        enqueue_decode(batch, width, !plan_.spec.lossless, false, 0, kTargetLayers, stock_batch(rows));
    }
}

void Program::split_call(std::span<const SequenceHandle> rows, const SplitRound& split, std::span<const std::uint32_t> extents) {
    constexpr std::uint32_t kColumns = DraftPolicy::kSplitColumns;
    const std::uint32_t total        = split.rows * kColumns;
    auto* const base                 = static_cast<int*>(plan_.call_words.bind(backing_).data);
    const CallWords host{words_.data(), total};
    if (CallWords::words(total) > words_.size()) { throw std::logic_error("Muse Glimmer: a call wider than planned"); }
    std::fill_n(words_.data(), CallWords::words(total), 0);
    std::fill_n(host.page_rows(), total, -1);
    std::fill_n(host.ring_rows(), total, -1);
    for (std::size_t r = 0; r < rows.size(); ++r) {
        Lane& l                  = lane(rows[r]);
        const std::uint32_t slot = rows[r].lane, first = l.processed, columns = split.of[r] * kColumns;
        map_pages(l, slot, first + columns);
        for (std::uint32_t k = 0; k < split.of[r]; ++k) {
            const std::uint32_t row = split.first[r] / kColumns + k;
            host.firsts()[row]      = static_cast<int>(first + k * kColumns);
            host.lanes()[row] = host.maps()[row] = static_cast<int>(slot);
        }
        const auto drafts = extents[r] == 0    ? std::span<const TokenId>{}
                            : copies_[r].used ? std::span<const TokenId>(copies_[r].tokens).first(extents[r])
                                              : drafter_->host_drafts(proposal_[r]).first(extents[r]); // the policy waited for them
        for (std::uint32_t c = 0; c < columns; ++c) {
            const std::uint32_t at = split.first[r] + c, p = first + c;
            host.positions()[at]   = static_cast<int>(p);
            host.page_rows()[at]   = l.mapped[p / kPageTokens] * static_cast<int>(kPageTokens) + static_cast<int>(p % kPageTokens);
            host.ring_rows()[at]   = static_cast<int>(slot * kRingLaneRows + p % kTargetRingSlots);
            host.ids()[at]         = c == 0 ? l.tokens.back() : c <= drafts.size() ? drafts[c - 1] : 0;
        }
    }
    upload_pinned(base, host.base, CallWords::words(total) * sizeof(int), device_.stream);
    if (CallGraph* const captured = graph(split.rows, kColumns)) {
        captured->launch(device_.stream, stock_batch(rows));
    } else {
        enqueue_decode(split.rows, kColumns, true, false, 0, kTargetLayers, stock_batch(rows));
    }
    ++split_rounds_;
}

// ---- units -------------------------------------------------------------------------------------------

ReplayProgress Program::advance_replay(SequenceHandle s, runtime::ExecutionTiming* failed) {
    Unit unit(*this, failed);
    require_idle("a replay");
    Lane& l = lane(s);
    if (l.replay_end <= l.processed) { throw std::logic_error("Muse Glimmer: no replay to advance"); }
    ReplayProgress result;
    const std::uint32_t end = l.processed < l.prompt ? std::min(l.prompt, l.replay_end) : l.replay_end;
    result.processed_tokens = std::min(plan_.spec.chunk, end - l.processed);
    prompt_call(s, result.processed_tokens, 0);
    if (l.processed == l.replay_end) {
        l.replay_end    = 0;
        result.complete = true;
        if (l.tokens.size() > l.prompt) { count(s.lane, std::span<const TokenId>(l.tokens).subspan(l.prompt)); }
    }
    sync();
    result.timing = unit.finish();
    return result;
}

PrefillProgress Program::advance_prefill(SequenceHandle s, runtime::ExecutionTiming* failed,
                                         runtime::TokenMaskProvider* masks) {
    Unit unit(*this, failed);
    require_idle("a prompt call");
    Lane& l = lane(s);
    if (l.processed >= l.prompt || l.replay_end > l.processed) { throw std::logic_error("Muse Glimmer: no prompt to advance"); }
    std::uint32_t count = next_chunk(l);
    const auto probed   = probe_columns(l, count);
    PrefillProgress result;
    result.summary.prompt_tokens        = l.prompt;
    result.summary.reused_prompt_tokens = l.reused;
    if (l.reused != 0) { result.summary.prefix_reuse_path = PrefixReusePath::HybridSnapshot; }
    result.processed_prompt_tokens = count;
    result.complete                = l.processed + count == l.prompt;
    const bool sample              = result.complete && l.options.requested_output_tokens != 0;
    TrunkProbe probe;
    if (!probed.empty()) { probe = {.layers = gate_->layers, .columns = probed, .rows = probe_.p}; }
    // The first token is drawn before the drafter reads the call's columns, unless a snapshot taken here needs them.
    ContextFill fill;
    const bool later = sample && probed.empty() && !snapshot_due(l, count);
    prompt_call(s, count, sample ? 1 : 0, nullptr, nullptr, probed.empty() ? nullptr : &probe, later ? &fill : nullptr);
    if (!probed.empty() && read_gate(l, probed.size())) {
        // The stock model's call is dropped: the resumed lane computes the prompt with the cut up to where it began, and goes on.
        l.gate.stock_tokens            = l.processed - l.prefix.base;
        l.processed                   -= count;
        l.restart                      = true;
        result.processed_prompt_tokens = 0;
        result.recut_prompt_tokens     = count;
        result.complete                = false;
        result.ablation_restart        = true;
        result.timing                  = unit.finish();
        l.timings.prefill_seconds     += seconds(result.timing);
        return result;
    }
    publish_prefix(l, s.lane);
    if (sample) {
        if (!l.options.readout_tokens.empty()) { result.readout.emplace(); }
        constexpr std::array<std::uint32_t, 1> kNoDrafts{};
        PromptReadout* const readout = result.readout ? &*result.readout : nullptr;
        result.pending.emplace(draw({&s, 1}, 1, kNoDrafts, true, masks, {&readout, 1}, nullptr, {&fill, 1}));
    } else {
        sync();
    }
    result.timing = unit.finish();
    l.timings.prefill_seconds += seconds(result.timing);
    return result;
}

std::uint32_t Program::groupable(SequenceHandle s) const noexcept {
    if (!valid(s) || plan_.spec.lossless) { return 0; }
    const Lane& l = lanes_[s.lane];
    if (l.processed >= l.prompt || l.replay_end > l.processed || l.restart || l.gate.undecided() || l.media || l.options.requested_output_tokens == 0 ||
        !l.options.constraint.empty()) {
        return 0;
    }
    const std::uint32_t count = l.prompt - l.processed;
    return count <= kGroupColumns && next_chunk(l) == count ? count : 0;
}

bool Program::prefill_joins(std::span<const SequenceHandle> units, SequenceHandle companion) const {
    std::uint32_t width = groupable(companion);
    if (width == 0 || units.empty() || units.size() >= lanes_.size()) { return false; }
    std::uint32_t last = lanes_[companion.lane].processed;
    for (const SequenceHandle s : units) {
        const std::uint32_t count = groupable(s);
        if (count == 0 || s == companion) { return false; }
        width = std::max(width, count);
        last  = std::max(last, lanes_[s.lane].processed);
    }
    // Every lane's columns are the widest's: they stay within the call's buffers and every lane's page table.
    return (units.size() + 1) * width <= plan_.spec.chunk && last + width <= plan_.spec.context;
}

PrefillGroupProgress Program::advance_prefill_group(std::span<const SequenceHandle> rows, runtime::ExecutionTiming* failed,
                                                    runtime::TokenMaskProvider* masks) {
    Unit unit(*this, failed);
    require_idle("a prompt call");
    for (std::size_t i = 0; i < rows.size(); ++i) {
        if (i == 0 ? groupable(rows[0]) == 0 : !prefill_joins(rows.first(i), rows[i])) {
            throw std::logic_error("Muse Glimmer: a prompt group that prefill_joins does not admit");
        }
    }
    if (rows.empty()) { throw std::logic_error("Muse Glimmer: an empty prompt group"); }
    const auto batch = static_cast<std::uint32_t>(rows.size());
    std::array<std::uint32_t, kMaxLanes> counts{};
    for (std::size_t r = 0; r < rows.size(); ++r) { counts[r] = groupable(rows[r]); }
    const std::uint32_t width = *std::ranges::max_element(counts);
    std::vector<TokenId> tokens(static_cast<std::size_t>(batch) * width, 0);
    std::array<int, kMaxLanes> last{};
    TrunkCall call;
    for (std::size_t r = 0; r < rows.size(); ++r) {
        const Lane& l = lane(rows[r]);
        std::copy_n(l.tokens.begin() + static_cast<std::ptrdiff_t>(l.processed), counts[r],
                    tokens.begin() + static_cast<std::ptrdiff_t>(r * width));
        last[r]   = static_cast<int>(r * width + counts[r] - 1);
        call.last = std::max(call.last, l.processed);
    }
    const Tensor ends = plan_.count_ids.bind(backing_).slice(0, 0, static_cast<int>(batch));
    upload_pinned(ends.data, last.data(), batch * sizeof(int), device_.stream);
    call.batch  = batch;
    call.width  = width;
    call.terms  = plan_.spec.prompt_terms;
    call.int8_scores = plan_.spec.int8_scores;
    call.pv8         = plan_.spec.pv8;
    call.words  = stage_call(rows, width, static_cast<int*>(plan_.prompt_words.bind(backing_).data), tokens,
                             std::span(counts).first(rows.size()));
    call.tables = static_cast<const int*>(plan_.state.tables.bind(backing_).data);
    call.logits = logits(batch);
    call.logit_rows = static_cast<const int*>(ends.data);
    call.whole      = true;
    call.cut_lanes  = cut_lanes();
    call.selection  = TrunkCall::Selection::ByLane;
    std::array<std::uint32_t, kMaxLanes> context{}; // each lane's first column the drafter reads
    for (std::size_t r = 0; r < rows.size() && drafter_; ++r) {
        const Lane& l = lane(rows[r]);
        context[r]    = first_context_column(l, counts[r]);
        if (context[r] < l.processed + counts[r]) { call.taps = taps(); }
    }
    trunk_.enqueue(call, plan_.state, backing_, plan_.workspace.bind(backing_), device_.stream);
    PrefillGroupProgress result;
    std::array<ContextFill, kMaxLanes> fills{}; // run after the draw, as advance_prefill's
    std::array<PromptReadout*, kMaxLanes> readouts{};
    result.lanes.resize(rows.size());
    for (std::size_t r = 0; r < rows.size(); ++r) {
        Lane& l = lane(rows[r]);
        if (call.taps != nullptr) {
            const std::uint32_t column = context[r];
            fills[r] = {rows[r].lane, column, l.processed + counts[r] - column,
                        static_cast<const std::byte*>(call.taps) + (r * width + column - l.processed) * DFlash2Drafter::kFeatureRowBytes, width};
            if (snapshot_due(l, counts[r])) {
                fill_context(fills[r]);
                fills[r].count = 0;
            }
        }
        l.processed += counts[r];
        index_tokens(l, rows[r].lane, 1U << 15U);
        publish_prefix(l, rows[r].lane);
        PrefillProgress& progress             = result.lanes[r];
        progress.summary.prompt_tokens        = l.prompt;
        progress.summary.reused_prompt_tokens = l.reused;
        if (l.reused != 0) { progress.summary.prefix_reuse_path = PrefixReusePath::HybridSnapshot; }
        progress.processed_prompt_tokens = counts[r];
        progress.complete                = true;
        if (!l.options.readout_tokens.empty()) { readouts[r] = &progress.readout.emplace(); }
        result.completed.push_back(static_cast<std::uint32_t>(r));
    }
    constexpr std::array<std::uint32_t, kMaxLanes> kNoDrafts{};
    result.pending.emplace(draw(rows, 1, std::span(kNoDrafts).first(rows.size()), true, masks, std::span(readouts).first(rows.size()), nullptr,
                                std::span(fills).first(rows.size())));
    result.timing = unit.finish();
    for (const SequenceHandle s : rows) { lane(s).timings.prefill_seconds += seconds(result.timing); }
    return result;
}

PendingBatch Program::decode(std::span<const SequenceHandle> rows, std::span<const runtime::RoundBudget> budgets,
                             runtime::ExecutionTiming* failed, runtime::TokenMaskProvider* masks) {
    Unit unit(*this, failed);
    require_idle("a decode round");
    if (rows.empty() || rows.size() != budgets.size() || rows.size() > lanes_.size()) {
        throw std::logic_error("Muse Glimmer: an invalid decode batch");
    }
    const auto count = static_cast<std::uint32_t>(rows.size());
    std::array<std::uint32_t, kMaxLanes> extents{};
    std::uint32_t longest = 0, position = 0;
    bool settled = !filling_; // the round's times are its own calls' alone
    for (std::size_t r = 0; r < rows.size(); ++r) {
        Lane& l = lane(rows[r]);
        if (budgets[r].generated_tokens_remaining == 0 || l.processed < l.prompt || l.tokens.size() <= l.processed) {
            throw std::logic_error("Muse Glimmer: a row without a token to decode");
        }
        // Control spans leave several pending inputs; the last stays the round's anchor.
        while (l.processed + 1 < l.tokens.size()) {
            settled = false;
            prompt_call(rows[r], std::min<std::uint32_t>(plan_.spec.chunk,
                                                         static_cast<std::uint32_t>(l.tokens.size()) - 1 - l.processed), 0);
        }
        // A step-constrained row reports every draw: it verifies no draft, whatever the round's other rows do.
        const auto& sampling = l.options.sampling;
        RowCopy& copy        = copies_[r];
        copy.used            = false;
        copy.tokens.clear();
        if (l.options.constraint.empty()) {
            const std::uint32_t room = std::min(budgets[r].generated_tokens_remaining - 1, plan_.spec.context - 1 - l.processed);
            extents[r]               = std::min(plan_.spec.drafts, room);
            if (const std::uint32_t most = std::min(plan_.spec.copies, room); most != 0) {
                index_tokens(l, rows[r].lane, l.tokens.size());
                auto match  = propose_copy(l, rows[r].lane, most);
                copy.tokens = std::move(match.tokens);
                copy.bucket   = DraftHistory::copy_bucket(match.matched);
                copy.archived = match.archived;
            }
        }
        longest  = std::max(longest, extents[r]);
        position = std::max(position, l.processed);
    }
    bool proposed      = longest != 0;
    std::size_t chosen = 0; // of the policy's widths
    std::array<DraftPolicy::Row, kMaxLanes> sources{};
    if (policy_) {
        for (std::size_t r = 0; r < rows.size(); ++r) {
            DraftHistory& history = lane(rows[r]).drafting;
            sources[r] = {.history = extents[r] != 0 ? &history : nullptr, .most = extents[r],
                          .copies = static_cast<std::uint32_t>(copies_[r].tokens.size()), .copy_rate = history.copies[copies_[r].bucket]};
        }
        const auto plan = policy_->plan(std::span(sources).first(count), position);
        proposed        = plan.proposes;
        chosen          = plan.width;
    }
    proposal_.fill(kNotProposed);
    using Clock        = std::chrono::steady_clock;
    const auto elapsed = [](Clock::time_point began) { return std::chrono::duration<double, std::milli>(Clock::now() - began).count(); };
    std::uint32_t width = policy_ ? widths_[chosen] : proposed ? plan_.width() : 1;
    auto began          = Clock::now();
    double before       = 0; // the proposal's time
    if (proposed) {
        std::array<DFlash2Drafter::Anchor, kMaxLanes> anchors{};
        std::uint32_t proposals = 0;
        for (std::size_t r = 0; r < rows.size(); ++r) {
            if (extents[r] == 0) { continue; }
            if (policy_ && !sources[r].proposes) { // its copy is enough
                sources[r].history = nullptr;
                continue;
            }
            const Lane& l        = lane(rows[r]);
            proposal_[r]         = proposals;
            anchors[proposals++] = {rows[r].lane, l.processed, l.tokens.back(), l.options.sampling.temperature, l.options.sampling.seed};
        }
        drafter_->draft(std::span(anchors).first(proposals), device_.stream);
        CUDA_CHECK(cudaEventRecord(drafted_, device_.stream));
        if (policy_) {
            if (clock_ != nullptr) { clock_->begin_wait(); }
            CUDA_CHECK(cudaEventSynchronize(drafted_));
            if (clock_ != nullptr) { clock_->end_wait(); }
            if (settled) { policy_->observe(proposals, DraftPolicy::kProposal, position, elapsed(began)); }
            for (std::size_t r = 0; r < rows.size(); ++r) {
                if (proposal_[r] != kNotProposed) { sources[r].probabilities = drafter_->confidence(proposal_[r]); }
            }
            chosen = policy_->choose(std::span(sources).first(count), position);
            width  = widths_[chosen];
            before = elapsed(began);
            began  = Clock::now();
        }
    }
    std::optional<SplitRound> split; // the lanes verify different numbers of drafts
    if (policy_ && proposed) {
        if (const auto shape = policy_->split(std::span(sources).first(count), position, chosen)) {
            split.emplace(SplitRound{.shape = *shape, .rows = policy_->splits()[*shape]});
            for (std::uint32_t r = 0, at = 0; r < count; at += split->of[r++] * DraftPolicy::kSplitColumns) { split->of[r] = sources[r].split, split->first[r] = at; }
        }
    }
    bool drafted = false; // some row verifies the drafter's
    for (std::size_t r = 0; r < rows.size(); ++r) {
        const std::uint32_t most = split ? split->of[r] * DraftPolicy::kSplitColumns : width;
        copies_[r].used = most != 1 && sources[r].copied;
        extents[r]      = std::min(copies_[r].used ? sources[r].copies : proposal_[r] != kNotProposed ? extents[r] : 0U, most - 1);
        drafted         = drafted || (extents[r] != 0 && !copies_[r].used);
    }
    std::optional<TreeRound> tree;
    if (trees_ && count == 1 && extents[0] != 0 && (masks == nullptr || !masks->constrained(0))) {
        const Lane& l            = lane(rows[0]);
        const std::uint32_t room = std::min(budgets[0].generated_tokens_remaining - 1, plan_.spec.context - 1 - l.processed);
        tree                     = plan_tree(l, rows[0].lane, sources[0], width, room, before);
    }
    PendingBatch batch = [&] {
        if (tree) {
            tree_call(rows[0], *tree);
            std::array<SequenceHandle, kMaxTreePaths> paths{};
            paths.fill(rows[0]);
            return draw(std::span(paths).first(tree->paths), tree->width, std::span(tree->drafts).first(tree->paths), false, masks, {}, &*tree);
        }
        if (split) {
            split_call(rows, *split, std::span(extents).first(rows.size()));
            return draw(rows, kMaxDraftWidth, std::span(extents).first(rows.size()), false, masks, {}, nullptr, {}, &*split);
        }
        decode_call(rows, width, drafted);
        return draw(rows, width, std::span(extents).first(rows.size()), false, masks, {});
    }();
    if (tree && settled) {
        trees_->observe(tree->shape, position, elapsed(began));
    } else if (split && settled) {
        policy_->observe_split(split->shape, position, elapsed(began));
    } else if (policy_ && settled) {
        policy_->observe(count, chosen, position, elapsed(began));
    }
    batch.timing_      = unit.finish();
    const double spent = seconds(batch.timing_);
    for (const SequenceHandle s : rows) {
        Lane& l = lane(s);
        l.timings.decode_seconds += spent;
        l.timings.decode_share_seconds += spent / static_cast<double>(rows.size());
    }
    return batch;
}

// ---- sampling ----------------------------------------------------------------------------------------

void Program::read_logits(std::uint32_t column) {
    host_logits_.resize(static_cast<std::size_t>(kVocab));
    sync();
    const Tensor row = plan_.logits.bind(backing_).slice(1, static_cast<int>(column), 1);
    CUDA_CHECK(cudaMemcpy(host_logits_.data(), row.data, row.bytes(), cudaMemcpyDeviceToHost));
}

void Program::constrain_column(const Lane& l, std::uint32_t slot, std::uint32_t column) {
    // A lane's words: its descriptor (set 0), the set's size and tokens, then the tokens observed.
    constexpr int kChoices = ops::kTokenConstraintChoices, kObserve = ops::kTokenObserveTokens, kRecord = ops::kTokenConstraintRecord;
    const auto& constraint = l.options.constraint;
    const std::size_t step = l.tokens.size() - l.prompt;
    const auto& permitted  = constraint.steps.at(step);
    std::array<std::int32_t, 2 + kChoices + kObserve> words{};
    words[1] = static_cast<std::int32_t>(permitted.size());
    std::ranges::copy(permitted, words.begin() + 2);
    const bool observes = step < constraint.observe.size() && !constraint.observe[step].empty();
    std::fill(words.begin() + 2 + kChoices, words.end(), -1);
    if (observes) { std::ranges::copy(constraint.observe[step], words.begin() + 2 + kChoices); }
    const Tensor staged = plan_.constraint_words.bind(backing_).slice(1, static_cast<int>(slot), 1);
    const Tensor record = plan_.constraint_record.bind(backing_).slice(1, static_cast<int>(slot), 1);
    upload_pinned(staged.data, words.data(), sizeof(words), device_.stream);
    auto* const at     = static_cast<std::int32_t*>(staged.data);
    auto* const values = static_cast<float*>(record.data);
    Tensor row = plan_.logits.bind(backing_).slice(1, static_cast<int>(column), 1);
    Tensor records(values, DType::FP32, {kRecord, 1}), observed(values + kRecord, DType::FP32, {ops::kTokenObserveRecord, 1});
    const Tensor observe(at + 2 + kChoices, DType::I32, {kObserve, 1});
    ops::constrain_logits(row, nullptr, Tensor(at, DType::I32, {1}), Tensor(at + 2, DType::I32, {kChoices, 1}), Tensor(at + 1, DType::I32, {1}),
                          kVocab, records, observes ? &observe : nullptr, observes ? &observed : nullptr, device_.stream);
    CUDA_CHECK(cudaMemcpyAsync(static_cast<float*>(constraint_.data()) + static_cast<std::size_t>(slot) * kConstraintRecord, values, record.bytes(),
                               cudaMemcpyDeviceToHost, device_.stream));
}

ConstrainedDraw Program::constrained_draw(const Lane& l, std::uint32_t slot) const {
    const auto& constraint = l.options.constraint;
    const std::size_t step = l.tokens.size() - l.prompt;
    const float* const record = static_cast<const float*>(constraint_.data()) + static_cast<std::size_t>(slot) * kConstraintRecord;
    ConstrainedDraw draw;
    draw.probabilities.assign(record, record + constraint.steps[step].size());
    draw.mass     = record[ops::kTokenConstraintChoices];
    draw.log_mass = record[ops::kTokenConstraintChoices + 1];
    if (step < constraint.observe.size() && !constraint.observe[step].empty()) {
        const float* const observed = record + ops::kTokenConstraintRecord;
        draw.observed_logprobs.assign(observed, observed + constraint.observe[step].size());
        draw.top_logprob = observed[ops::kTokenObserveTokens];
    }
    return draw;
}

PendingBatch Program::draw(std::span<const SequenceHandle> rows, std::uint32_t width, std::span<const std::uint32_t> extents,
                           bool prefill, runtime::TokenMaskProvider* provider, std::span<PromptReadout* const> readouts, const TreeRound* tree,
                           std::span<const ContextFill> fills, const SplitRound* split) {
    const auto stream           = device_.stream;
    // A row's columns lie at first_of(r), `width` of them unless the call is split; its tokens in the batch at r * width.
    const std::uint32_t columns = split != nullptr ? split->rows * DraftPolicy::kSplitColumns : static_cast<std::uint32_t>(rows.size()) * width;
    const auto first_of         = [&](std::size_t r) { return split != nullptr ? std::size_t{split->first[r]} : r * width; };
    const int n                 = static_cast<int>(columns);
    const auto mask_words       = static_cast<std::size_t>(plan_.masks.shape[0]);
    Tensor output               = plan_.sampled.bind(backing_).slice(0, 0, n);
    const Tensor positions      = plan_.sample_positions.bind(backing_).slice(0, 0, n);
    const Tensor status         = plan_.nonfinite.bind(backing_).slice(0, 0, n);
    auto* const configs         = static_cast<ops::SamplingConfig*>(plan_.configs.bind(backing_).data);
    auto* const device_masks    = static_cast<std::uint32_t*>(plan_.masks.bind(backing_).data);
    auto* const device_counts   = static_cast<std::int32_t*>(plan_.counts.bind(backing_).data);
    PendingBatch batch;
    batch.rows_    = rows.size();
    batch.width_   = width;
    batch.prefill_ = prefill;
    if (split != nullptr) { batch.split_ = {split->rows, split->of}; }
    std::array<ops::SamplingConfig, kMaxVerifyColumns> host{};
    std::array<std::int32_t, kMaxVerifyColumns> at{};
    std::array<std::uint64_t, kMaxLanes> dead{};
    bool sampled = false, limited = false, drafts_read = width == 1;
    bool small = true; // every row draws from a small top-k, or greedily
    // Readouts stay on the device; the lossless route's, and one beside a step's record, come from the host's copy of the row.
    const auto readout_of = [&](std::size_t r) { return r < readouts.size() ? readouts[r] : nullptr; };
    const auto on_device  = [&](std::size_t r) {
        const auto& options = lane(rows[r]).options;
        return readout_of(r) != nullptr && options.constraint.empty() && !plan_.spec.lossless &&
               options.readout_tokens.size() <= static_cast<std::size_t>(ops::kReadoutIds);
    };
    bool reads_out = false;
    for (std::size_t r = 0; r < rows.size(); ++r) { reads_out = reads_out || on_device(r); }
    if (reads_out) { // a prompt call's: one column a row
        std::array<std::int32_t, std::size_t{kMaxLanes} * ops::kReadoutIds> ids{};
        std::array<std::int32_t, kMaxLanes> asked{};
        for (std::size_t r = 0; r < rows.size(); ++r) {
            const auto& tokens = lane(rows[r]).options.readout_tokens;
            asked[r]           = on_device(r) ? static_cast<std::int32_t>(tokens.size()) : -1;
            if (on_device(r)) { std::ranges::copy(tokens, ids.begin() + static_cast<std::ptrdiff_t>(r * ops::kReadoutIds)); }
        }
        const Tensor staged = plan_.readout_ids.bind(backing_).slice(1, 0, n), sizes = plan_.readout_counts.bind(backing_).slice(0, 0, n);
        Tensor work = plan_.readout_work.bind(backing_).slice(1, 0, n), record = plan_.readout_record.bind(backing_).slice(1, 0, n);
        upload_pinned(staged.data, ids.data(), staged.bytes(), stream);
        upload_pinned(sizes.data, asked.data(), sizes.bytes(), stream);
        ops::readout_logits(logits(columns), staged, sizes, kVocab, work, record, stream);
        CUDA_CHECK(cudaMemcpyAsync(readout_.data(), record.data, record.bytes(), cudaMemcpyDeviceToHost, stream));
    }
    std::array<ops::TokenPenalty, kMaxVerifyColumns> penalties{};
    bool penalised = false;
    std::array<bool, kMaxLanes> recorded{}; // the row's step was constrained on the device
    const auto proposal = [&](std::size_t r) { // a row's drafts or its copy, as the host holds them after the round
        return extents[r] == 0    ? std::span<const TokenId>{}
               : tree != nullptr  ? std::span<const TokenId>(tree->tokens[r]).subspan(1, extents[r])
               : copies_[r].used  ? std::span<const TokenId>(copies_[r].tokens).first(extents[r])
                                  : drafter_->host_drafts(proposal_[r]).first(extents[r]);
    };
    const auto drafts = [&](std::size_t r) { // the same before it: the host waits for the drafter's
        if (!drafts_read && tree == nullptr && extents[r] != 0 && !copies_[r].used) {
            if (clock_ != nullptr) { clock_->begin_wait(); }
            CUDA_CHECK(cudaEventSynchronize(drafted_));
            if (clock_ != nullptr) { clock_->end_wait(); }
            drafts_read = true;
        }
        return proposal(r);
    };
    // Past a row's drafts: a greedy draw nobody reads.
    for (std::uint32_t c = 0; c < columns; ++c) { host[c].nonfinite = static_cast<std::int32_t*>(status.data) + c; }
    for (std::size_t r = 0; r < rows.size(); ++r) {
        const Lane& l        = lane(rows[r]);
        const auto& s        = l.options.sampling;
        const auto ban       = provider != nullptr ? provider->reasoning_ban(tree != nullptr ? 0 : r) : runtime::ReasoningBan{};
        const auto& steps    = l.options.constraint;
        const bool grammar   = provider != nullptr && tree == nullptr && provider->constrained(r);
        const bool penalized = s.presence_penalty != 0 || s.frequency_penalty != 0;
        const std::size_t base = first_of(r);
        batch.sequences_[r]    = rows[r];
        batch.offered_[r]      = extents[r];
        batch.copied_[r]       = extents[r] != 0 && copies_[r].used;
        const auto words       = std::span(masks_).subspan(base * mask_words, (extents[r] + 1) * mask_words);
        bool masked            = grammar;
        if (grammar) {
            dead[r] = provider->fill(r, drafts(r), words, {}).dead;
            provider->uploaded(r, words.size_bytes());
        }
        draws_[r] = {};
        PromptReadout* const readout = on_device(r) ? nullptr : readout_of(r);
        recorded[r] = !steps.empty() && readout == nullptr && !steps.capture_logits && !plan_.spec.lossless;
        if (recorded[r]) { constrain_column(l, rows[r].lane, static_cast<std::uint32_t>(base)); }
        if (readout != nullptr || (!steps.empty() && !recorded[r])) {
            read_logits(static_cast<std::uint32_t>(base));
            if (readout != nullptr && std::ranges::all_of(host_logits_, [](float v) { return std::isfinite(v); })) {
                const LogNormalizer norm = log_normalizer(host_logits_);
                const auto top           = std::max_element(host_logits_.begin(), host_logits_.end());
                readout->top_token       = static_cast<TokenId>(top - host_logits_.begin());
                readout->top_logprob     = static_cast<float>(norm.logprob(*top));
                for (const TokenId id : l.options.readout_tokens) {
                    readout->logprobs.push_back(static_cast<float>(norm.logprob(host_logits_[static_cast<std::size_t>(id)])));
                }
            }
            if (!steps.empty()) {
                const std::size_t step = l.tokens.size() - l.prompt;
                draws_[r]              = describe(steps, step, host_logits_);
                std::ranges::fill(words, 0U);
                for (const TokenId id : steps.steps.at(step)) { words[static_cast<std::size_t>(id) / 32] |= 1U << (id % 32); }
                masked = true;
            }
        }
        if (masked) { upload_pinned(device_masks + base * mask_words, words.data(), words.size_bytes(), stream); }
        bool closed = false; // a draft before the column closed the reasoning
        for (std::uint32_t c = 0; c <= extents[r]; ++c) {
            auto& config = host[base + c];
            at[base + c] = static_cast<std::int32_t>(l.processed + c);
            closed = closed || (c != 0 && ban.active() && drafts(r)[c - 1] == ban.close);
            config.temperature = s.temperature;
            config.top_k       = s.top_k;
            config.top_p       = s.top_p;
            config.min_p       = s.min_p;
            config.seed        = s.seed;
            config.gumbel_max  = true;
            // sample() itself keeps at most twenty candidates: every sampled row draws from the whole vocabulary instead,
            // its limits applied by the support mask, so a row draws the same whatever its batch holds.
            config.full_vocabulary = s.temperature > 0;
            if (penalized) { // applied to the logits: the column's counts are the lane's and the drafts before it
                penalties[base + c] = {device_counts + static_cast<std::size_t>(rows[r].lane) * kVocab, s.presence_penalty, s.frequency_penalty,
                                       static_cast<std::int32_t>(c)};
                penalised           = true;
            }
            if (masked) { config.mask = ops::SamplingMask{device_masks + (base + c) * mask_words, 0}; }
            config.reasoning_close    = closed ? -1 : ban.close;
            config.reasoning_ends[0]  = ban.ends[0];
            config.reasoning_ends[1]  = ban.ends[1];
            config.reasoning_withheld = ban.withheld;
        }
        sampled = sampled || s.temperature > 0;
        small   = small && ops::sample_top_k_admits(s.temperature, s.top_k);
        limited = limited || (s.temperature > 0 && (s.top_k > 0 || s.top_p < 1 || s.min_p > 0));
    }
    upload_pinned(configs, host.data(), columns * sizeof(host[0]), stream);
    upload_pinned(positions.data, at.data(), columns * sizeof(at[0]), stream);
    CUDA_CHECK(cudaMemsetAsync(status.data, 0, status.bytes(), stream));
    if (penalised) {
        const auto* const own = static_cast<const ops::TokenPenalty*>(plan_.penalties.bind(backing_).data);
        upload_pinned(plan_.penalties.bind(backing_).data, penalties.data(), columns * sizeof(penalties[0]), stream);
        Tensor adjusted = logits(columns);
        ops::apply_token_penalties(adjusted, kVocab, own, prefill ? nullptr : CallWords{static_cast<int*>(plan_.call_words.bind(backing_).data), columns}.ids(), stream);
    }
    const std::int32_t purpose = prefill ? ops::kSamplePurposePrefill : ops::kSamplePurposeDecode;
    if (limited && small) { // the draw of the general route below
        const DeviceSpan work = plan_.sample_top.bind(backing_);
        ops::sample_top_k(logits(columns), output, kVocab, configs, positions, purpose, work.data, work.bytes, stream);
    } else {
        if (limited) {
            Tensor support = plan_.support.bind(backing_).slice(1, 0, n);
            ops::sampling_support(logits(columns), kVocab, configs, support, stream);
        }
        WorkspaceArena scratch(plan_.sample.bind(backing_));
        ops::sample(logits(columns), output, kVocab, configs, positions, purpose, scratch, stream, sampled);
    }
    auto* const tokens = static_cast<std::int32_t*>(readback_.data());
    auto* const errors = tokens + kMaxVerifyColumns;
    CUDA_CHECK(cudaMemcpyAsync(tokens, output.data, output.bytes(), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(errors, status.data, status.bytes(), cudaMemcpyDeviceToHost, stream));
    const std::uint32_t* const flags = plan_.state.unpackable_flags(backing_);
    auto* const unpackable           = reinterpret_cast<std::uint32_t*>(errors + kMaxVerifyColumns);
    if (flags != nullptr) { CUDA_CHECK(cudaMemcpyAsync(unpackable, flags, lanes_.size() * sizeof(*flags), cudaMemcpyDeviceToHost, stream)); }
    if (!prefill && drafter_ && tree == nullptr) {
        // While the host reads the draw and decides, the GPU projects the round's columns for the drafter: commit() then stores the
        // accepted ones' keys and values.
        CUDA_CHECK(cudaEventRecord(drawn_, stream));
        if (split != nullptr) {
            drafter_->project(split->rows, taps(), DraftPolicy::kSplitColumns, stream);
        } else {
            drafter_->project(rows.size(), taps(), width, stream);
        }
        if (clock_ != nullptr) { clock_->begin_wait(); }
        CUDA_CHECK(cudaEventSynchronize(drawn_));
        if (clock_ != nullptr) { clock_->end_wait(); }
        filling_ = false;
    } else if (std::ranges::all_of(fills, [](const ContextFill& fill) { return fill.count == 0; })) {
        sync();
    } else {
        CUDA_CHECK(cudaEventRecord(drawn_, stream));
        fill_contexts(fills);
        filling_ = true;
        if (clock_ != nullptr) { clock_->begin_wait(); }
        CUDA_CHECK(cudaEventSynchronize(drawn_));
        if (clock_ != nullptr) { clock_->end_wait(); }
    }
    for (std::size_t r = 0; r < rows.size(); ++r) {
        if (recorded[r]) { draws_[r] = constrained_draw(lane(rows[r]), rows[r].lane); }
        if (!on_device(r) || errors[first_of(r)] != 0) { continue; }
        const auto* const record = static_cast<const float*>(readout_.data()) + r * ops::kReadoutRecord;
        PromptReadout& readout   = *readout_of(r);
        readout.top_logprob      = record[0];
        readout.top_token        = static_cast<TokenId>(record[1]);
        readout.logprobs.assign(record + 2, record + 2 + lane(rows[r]).options.readout_tokens.size());
    }
    std::array<std::uint32_t, kMaxLanes> reached{}; // the drafts a row accepted
    for (std::size_t r = 0; r < rows.size(); ++r) {
        const std::size_t base = first_of(r);
        if (runtime::testing::take_nonfinite_fault()) { errors[base] = 1; }
        const auto offered  = proposal(r);
        std::uint32_t count = 0;
        // Each column is the target's own draw after the drafts before it: the first that differs from its draft, or the
        // one past the last draft, ends the row.
        for (std::uint32_t c = 0; c <= extents[r]; ++c) {
            reached[r] = c;
            if ((dead[r] >> c & 1U) != 0) {
                batch.failures_[r] = runtime::PendingRowFailure::ConstraintDeadEnd;
            } else if (errors[base + c] != 0) {
                batch.failures_[r] = runtime::PendingRowFailure::NonFiniteLogits;
            }
            // A row the round keeps, or one of before; a rejected column's means nothing.
            if (flags != nullptr && unpackable[rows[r].lane] <= lane(rows[r]).processed + c && batch.failures_[r] == runtime::PendingRowFailure::None) {
                batch.failures_[r] = runtime::PendingRowFailure::UnpackableKv;
            }
            if (batch.failures_[r] != runtime::PendingRowFailure::None) {
                // Non-finite state may lie in what the request published: its release takes that back.
                lane(rows[r]).prefix.withdraw = batch.failures_[r] == runtime::PendingRowFailure::NonFiniteLogits;
                break;
            }
            batch.tokens_[r * width + count++] = static_cast<TokenId>(tokens[base + c]);
            if (c == extents[r] || tokens[base + c] != offered[c]) { break; }
        }
        // Only a rejected column can have set the flag of a row that goes on.
        if (flags != nullptr && unpackable[rows[r].lane] != ~std::uint32_t{0} && batch.failures_[r] == runtime::PendingRowFailure::None) {
            clear_unpackable(rows[r].lane);
        }
        if (policy_ && tree == nullptr && extents[r] != 0 && batch.failures_[r] == runtime::PendingRowFailure::None) {
            DraftHistory& history = lane(rows[r]).drafting;
            if (copies_[r].used) {
                DraftPolicy::learn_copy(history, copies_[r].bucket, extents[r], count - 1);
            } else {
                DraftPolicy::learn(history, drafter_->confidence(proposal_[r]), extents[r], count - 1);
            }
        }
        // A failed row still holds one placeholder: the Engine decides every row of a round.
        batch.licensed_[r] = static_cast<std::int32_t>(std::max(count, 1U));
    }
    if (tree != nullptr) { settle_tree(batch, *tree, std::span(reached).first(rows.size())); }
    batch.owner_  = this;
    batch.serial_ = pending_ = ++serial_;
    return batch;
}

} // namespace infernix::models::muse_glimmer
