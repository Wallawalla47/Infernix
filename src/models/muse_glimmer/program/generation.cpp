// Muse Glimmer 1.5's calls and rounds (program.h): the words of a call, prompt chunks, draft-and-verify rounds, and the
// one draw every sampled column takes.

#include "core/pinned_upload.h"
#include "core/plan_exceeded.h"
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

void Program::write_row(const CallWords& host, std::uint32_t r, std::uint32_t slot, std::uint32_t width, std::uint32_t base, std::uint32_t begin,
                        std::uint32_t end) {
    const Lane& l    = lanes_[slot];
    host.firsts()[r] = static_cast<int>(base);
    host.lanes()[r] = host.maps()[r] = static_cast<int>(slot);
    for (std::uint32_t c = 0; c < width; ++c) {
        const std::uint32_t at = r * width + c, p = base + c;
        host.positions()[at]   = static_cast<int>(p);
        const bool kept        = p >= begin && p < end;
        host.page_rows()[at]   = kept ? l.mapped[p / kPageTokens] * static_cast<int>(kPageTokens) + static_cast<int>(p % kPageTokens) : -1;
        host.ring_rows()[at]   = kept ? static_cast<int>(slot * kRingLaneRows + p % kTargetRingSlots) : -1;
    }
}

void Program::write_call(std::span<const SequenceHandle> rows, const CallWords& host, std::uint32_t width, std::span<const TokenId> tokens) {
    const std::uint32_t total = static_cast<std::uint32_t>(rows.size()) * width;
    if (tokens.size() != total) { throw std::logic_error("Muse Glimmer: a call without its tokens"); }
    if (!within_plan(CallWords::words(total) <= words_.size())) { throw PlanExceeded("Muse Glimmer: a call wider than planned"); }
    for (std::uint32_t r = 0; r < rows.size(); ++r) {
        Lane& l = lane(rows[r]);
        map_pages(l, rows[r].lane, l.processed + width);
        write_row(host, r, rows[r].lane, width, l.processed, l.processed, l.processed + width);
    }
    static_assert(sizeof(TokenId) == sizeof(int));
    std::copy(tokens.begin(), tokens.end(), host.ids());
}

CallWords Program::stage_call(std::span<const SequenceHandle> rows, std::uint32_t width, int* base, std::span<const TokenId> tokens) {
    const std::uint32_t total = static_cast<std::uint32_t>(rows.size()) * width;
    write_call(rows, {words_.data(), total}, width, tokens);
    upload_pinned(base, words_.data(), CallWords::words(total) * sizeof(int), device_.stream);
    return {base, total};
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
    if (l.fresh_index) { // the call that is running hides the comparison
        l.fresh_index = false;
        l.indexed     = runtime::speculative::begin_history(indexes_, slot, l.tokens, [&](std::size_t i) { return !lanes_[i].active; },
            runtime::speculative::NgramProposer::Reuse::AlsoShortRetry);
        if (l.source && l.indexed >= l.prompt) { indexes_[slot]->follow_records(l.source->records); } // the index holds the whole prompt
    }
    std::size_t count        = std::min(most, l.tokens.size() - l.indexed);
    const std::size_t prompt = l.source ? l.prompt : 0;
    if (l.indexed < prompt && l.indexed + count >= prompt) { // the prompt's end: its listings follow it
        const std::size_t rest = prompt - l.indexed;
        indexes_[slot]->append(std::span<const TokenId>(l.tokens).subspan(l.indexed, rest));
        indexes_[slot]->ingest_latest(l.source->listings, l.tokens.size());
        indexes_[slot]->follow_records(l.source->records);
        l.indexed = prompt;
        count -= rest;
    }
    if (count == 0) { return; }
    indexes_[slot]->append(std::span<const TokenId>(l.tokens).subspan(l.indexed, count));
    l.indexed += count;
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
        // A packed call's columns in stretches, each lane's gathered from wherever in one they lie, where that takes fewer projections.
        constexpr std::uint32_t kStretch = DFlash2Drafter::kMaxCommitColumns;
        const auto column = [&](const ContextFill& fill) {
            return static_cast<std::uint32_t>((static_cast<const std::byte*>(fill.features) - static_cast<const std::byte*>(taps())) / DFlash2Drafter::kFeatureRowBytes);
        };
        std::uint32_t end = 0, filled = 0;
        for (const ContextFill& fill : fills) {
            if (fill.count != 0) { end = std::max(end, column(fill) + fill.count), ++filled; }
        }
        if (!plan_.spec.trees() || (end + kStretch - 1) / kStretch >= filled) {
            for (const ContextFill& fill : fills) { fill_context(fill); }
            return;
        }
        static constexpr auto kColumns = [] {
            std::array<std::uint8_t, kStretch> out{};
            for (std::uint32_t c = 0; c < kStretch; ++c) { out[c] = static_cast<std::uint8_t>(c); }
            return out;
        }();
        for (std::uint32_t from = 0; from < end; from += kStretch) {
            const std::uint32_t to = std::min(from + kStretch, end);
            std::array<DFlash2Drafter::Path, kMaxLanes> paths{};
            std::size_t count = 0;
            for (const ContextFill& fill : fills) {
                const std::uint32_t at = column(fill), a = std::max(at, from), b = std::min(at + fill.count, to);
                if (fill.count != 0 && a < b) { paths[count++] = {fill.lane, fill.first + (a - at), a - from, std::span(kColumns).first(b - a)}; }
            }
            if (count != 0) {
                drafter_->commit_paths(std::span(paths).first(count), static_cast<const std::byte*>(taps()) + from * DFlash2Drafter::kFeatureRowBytes, to - from, device_.stream);
            }
        }
        return;
    }
    std::array<DFlash2Drafter::Commit, kMaxLanes> rows{};
    for (std::size_t r = 0; r < fills.size(); ++r) { rows[r] = {fills[r].lane, fills[r].first, fills[r].count}; }
    drafter_->append_rows(std::span(rows).first(fills.size()), fills.front().features, fills.front().stride, device_.stream);
}

void Program::prompt_call(SequenceHandle s, std::uint32_t count, std::uint32_t logit_rows, void* hidden, void* columns,
                          const TrunkProbe* probe, ContextFill* later, std::span<const TokenId> header) {
    Lane& l                    = lane(s);
    const std::uint32_t first  = l.processed;
    const std::uint32_t prompt_end = l.prompt + l.headed; // the prompt's kernels computed the lane so far
    const std::uint32_t width  = count + static_cast<std::uint32_t>(header.size());
    if (count == 0 || width > plan_.spec.chunk || first + count > l.tokens.size() || logit_rows > width ||
        (first < prompt_end && first + count > prompt_end) || (!header.empty() && first + count != (first < prompt_end ? l.prompt : l.tokens.size()))) {
        throw std::logic_error("Muse Glimmer: an invalid prompt call");
    }
    std::span<const TokenId> tokens = std::span(l.tokens).subspan(first, count);
    std::vector<TokenId> headed;
    if (!header.empty()) {
        headed.reserve(width);
        headed.assign(tokens.begin(), tokens.end());
        headed.insert(headed.end(), header.begin(), header.end());
        tokens = headed;
    }
    const bool captured_answer = first >= prompt_end && !graphs_.empty() && plan_.spec.captures_answer() &&
                                 width == ProgramSpec::kAnswerColumns && header.size() == 2 && logit_rows == 3;
    auto* const base = static_cast<int*>((captured_answer ? plan_.call_words : plan_.prompt_words).bind(backing_).data);
    TrunkCall call;
    call.width  = width;
    call.words  = stage_call({&s, 1}, width, base, tokens);
    call.host   = {words_.data(), width};
    call.tables = static_cast<const int*>(plan_.state.tables.bind(backing_).data);
    call.last   = first;
    const bool prompt = first < prompt_end; // a replay's generated tokens keep the decode route's bits
    call.terms        = plan_.spec.terms;
    call.head_terms   = plan_.spec.head_terms;
    call.int8_scores  = plan_.spec.int8_scores && prompt;
    call.pv8          = plan_.spec.pv8 && prompt;
    call.a8           = plan_.spec.a8 && prompt;
    call.mlp_terms    = prompt ? plan_.spec.mlp_terms : plan_.spec.reply_terms;
    call.fine_terms   = call.mlp_terms == 3;
    if (!prompt && plan_.spec.reply_tiles() != ReplyTiles::None) { call.tiles = plan_.spec.reply_tiles(), call.arrivals = arrivals(); }
    if (logit_rows != 0) { call.logits = logits(logit_rows); }
    call.hidden    = hidden;
    call.columns   = columns;
    call.probe     = probe;
    call.cut_lanes = cut_lanes();
    call.selection = l.gate.cut() ? TrunkCall::Selection::Adapted : TrunkCall::Selection::Stock;
    const std::function<void(const Tensor&)> overlay = [&](const Tensor& rows) {
        vision_->overlay(l.media, first, width, static_cast<std::uint16_t*>(rows.data), device_.stream);
    };
    if (l.media) { call.embedded = &overlay; }
    // With the header's columns, which most replies keep. A rejected one's row lies past the lane's end, where the reply's own replaces it.
    const std::uint32_t column = drafter_ ? first_context_column(l, count) : first + count;
    if (column < first + count) { call.taps = taps(); }
    // Through 16 rows the graph uses one CTA per query block and
    // head group. For wider calls through position 383, eager's
    // cut_blocks sees at most five whole units and three segments.
    // Even a full wave saves at most 5 * (1 - 1/3) < 4, so no cut.
    const auto prompt_limit = width <= 16 ? 512U : 384U;
    if (prompt && !graphs_.empty() && plan_.spec.prompt_graphs() && first + width <= prompt_limit &&
        width >= ProgramSpec::kFirstPrompt && width <= ProgramSpec::kLastPrompt && logit_rows == 4 &&
        header.size() == 3 && !l.media && call.taps && !hidden && !columns && !probe) {
        graphs_[widths_.size() * plan_.spec.lanes + width - ProgramSpec::kFirstPrompt]->launch(device_.stream);
    } else if (captured_answer) { graphs_.back()->launch(device_.stream); }
    else { trunk_.enqueue(call, plan_.state, backing_, plan_.workspace.bind(backing_), device_.stream); }
    // With a control, commit appends the pending inputs and only the
    // accepted header prefix. The last pending token is the decode anchor.
    const bool control = !prompt && !header.empty();
    if (call.taps != nullptr && !control) {
        const ContextFill fill{s.lane, column, first + width - column,
                               static_cast<const std::byte*>(call.taps) + (column - first) * DFlash2Drafter::kFeatureRowBytes};
        if (later != nullptr) {
            *later = fill;
        } else {
            fill_context(fill);
        }
    }
    // The prompt's tokens this call computes with the cut: none past its end (forced tokens, a replayed reply).
    if (l.gate.cut()) { l.gate.cut_tokens += std::min(l.processed + count, l.prompt) - std::min(l.processed, l.prompt); }
    l.processed += count - (control ? 1U : 0U);
    // While the GPU computes the call: a few ms at most, however long a cached prefix is. A call whose token is drawn next
    // waits for the draw's launch (draw).
    if (logit_rows == 0) { index_tokens(l, s.lane, kIndexedPerCall); }
}

bool Program::stock_batch(std::span<const SequenceHandle> rows) {
    return plan_.spec.dynamic_lora && std::ranges::none_of(rows, [&](auto s) { return lane(s).gate.cut(); });
}

void Program::enqueue_decode(std::uint32_t batch, std::uint32_t width, bool replayed, bool tree, std::uint32_t begin, std::uint32_t end, bool stock, bool answer) {
    TrunkCall call;
    call.batch    = batch;
    call.width    = width;
    call.words    = {static_cast<int*>(plan_.call_words.bind(backing_).data), batch * width};
    call.host     = {words_.data(), batch * width};
    call.tables   = static_cast<const int*>(plan_.state.tables.bind(backing_).data);
    call.last     = plan_.spec.context - 1;
    call.replayed = replayed;
    call.logits   = logits(answer ? 3 : batch * width);
    call.winners  = answer ? nullptr : static_cast<ops::HeadWinner*>(plan_.winners.bind(backing_).data);
    call.taps     = taps();
    call.nodes    = tree;
    call.terms    = plan_.spec.terms;
    call.head_terms = plan_.spec.head_terms;
    call.mlp_terms  = plan_.spec.reply_terms;
    call.fine_terms = call.mlp_terms == 3;
    if (plan_.spec.reply_tiles() != ReplyTiles::None) { call.tiles = plan_.spec.reply_tiles(), call.arrivals = arrivals(); }
    call.cut_lanes = cut_lanes();
    call.selection = stock ? TrunkCall::Selection::Stock : TrunkCall::Selection::ByLane;
    call.begin     = begin;
    call.end       = end;
    trunk_.enqueue(call, plan_.state, backing_, plan_.workspace.bind(backing_), device_.stream);
}

void Program::launch_call(std::span<const SequenceHandle> rows, std::uint32_t batch, std::uint32_t width) {
    if (CallGraph* const captured = graph(batch, width)) {
        captured->launch(device_.stream, stock_batch(rows));
    } else {
        enqueue_decode(batch, width, !plan_.spec.lossless, false, 0, kTargetLayers, stock_batch(rows));
    }
}

Program::Drawn Program::plain_call(std::span<const SequenceHandle> rows, runtime::TokenMaskProvider* masks) {
    constexpr std::array<std::uint32_t, kMaxLanes> kNone{};
    return chain_call(rows, std::span(kNone).first(rows.size()), masks);
}

Program::Drawn Program::chain_call(std::span<const SequenceHandle> rows, std::span<const std::uint32_t> drafts, runtime::TokenMaskProvider* masks) {
    const auto batch          = static_cast<std::uint32_t>(rows.size());
    const std::uint32_t width = std::ranges::all_of(drafts, [](std::uint32_t n) { return n == 0; }) ? 1 : plan_.width();
    std::array<TokenId, kMaxVerifyColumns> tokens{};
    Drawn drawn;
    drawn.columns = batch * width;
    drawn.stride  = width;
    const CallWords host{words_.data(), drawn.columns};
    for (std::size_t r = 0; r < rows.size(); ++r) {
        const Lane& l     = lane(rows[r]);
        tokens[r * width] = l.tokens.back();
        drawn.first[r]    = static_cast<std::uint32_t>(r) * width;
        drawn.drafts[r]   = drafts[r];
        const auto ban    = masks != nullptr ? masks->reasoning_ban(r) : runtime::ReasoningBan{};
        // Past the first column only the drafts, still on the device, tell whether the reasoning is closed.
        drawn.kinds[r] = draw_kind(l, masks != nullptr && masks->constrained(r));
        const bool head = !plan_.spec.lossless && trunk_.writes_winners(drawn.columns, plan_.spec.head_terms) && (width == 1 || !ban.active());
        if (drawn.kinds[r] == DrawKind::Winner && !head) { drawn.kinds[r] = DrawKind::Greedy; }
        for (std::uint32_t c = 0; c < width; ++c) { stage_head(host, drawn.first[r] + c, drawn.kinds[r] == DrawKind::Winner, ban, false); }
    }
    write_call(rows, host, width, std::span(tokens).first(drawn.columns));
    const CallWords words{static_cast<int*>(plan_.call_words.bind(backing_).data), drawn.columns};
    upload_pinned(words.base, host.base, CallWords::decode_words(drawn.columns) * sizeof(int), device_.stream);
    if (width != 1) { // straight from the drafter: the host reads them only where a row's sampling depends on them
        const Tensor from          = drafter_->drafts(1);
        constexpr std::size_t kRow = static_cast<std::size_t>(DFlash2Drafter::kDrafts) * sizeof(int);
        const auto copy            = [&](std::size_t first, std::size_t count) {
            CUDA_CHECK(cudaMemcpy2DAsync(words.ids() + first * width + 1, width * sizeof(int), static_cast<const std::byte*>(from.data) + proposal_[first] * kRow, kRow,
                                         (width - 1) * sizeof(int), count, cudaMemcpyDeviceToDevice, device_.stream));
        };
        if (proposal_[batch - 1] == batch - 1) { // every row's, in their order
            copy(0, batch);
        } else {
            for (std::size_t r = 0; r < batch; ++r) {
                if (proposal_[r] != kNotProposed) { copy(r, 1); }
            }
        }
    }
    launch_call(rows, batch, width);
    return drawn;
}

// ---- units -------------------------------------------------------------------------------------------

ReplayProgress Program::advance_replay(SequenceHandle s, runtime::ExecutionTiming* failed) {
    Unit unit(*this, failed);
    require_idle("a replay");
    Lane& l = lane(s);
    if (l.replay_end <= l.processed) { throw std::logic_error("Muse Glimmer: no replay to advance"); }
    ReplayProgress result;
    const std::uint32_t prompt_end = l.prompt + l.headed; // the header that entered with the prompt keeps its kernels
    const std::uint32_t end = l.processed < prompt_end ? std::min(prompt_end, l.replay_end) : l.replay_end;
    result.processed_tokens = std::min(plan_.spec.chunk, end - l.processed);
    (void)take_encode_seconds(l); // a failed call's
    prompt_call(s, result.processed_tokens, 0);
    if (l.processed == l.replay_end) {
        l.replay_end    = 0;
        result.complete = true;
        recount(s.lane);
    }
    sync();
    result.timing = unit.finish();
    l.timings.vision_seconds += take_encode_seconds(l);
    return result;
}

double Program::take_encode_seconds(const Lane& l) { return l.media ? vision_->take_encode_seconds() : 0.0; }

void Program::count_prompt_time(Lane& l, const runtime::ExecutionTiming& timing) {
    const double encoded = take_encode_seconds(l);
    l.timings.vision_seconds += encoded;
    l.timings.prefill_seconds += std::max(0.0, seconds(timing) - encoded);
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
    (void)take_encode_seconds(l); // a failed call's
    // While other requests write, the call's images are encoded ahead of it, a step a unit: their rounds go in between.
    const bool writing = std::ranges::any_of(lanes_, [&](const Lane& other) { return &other != &l && other.active && other.processed >= other.prompt; });
    if (l.media && writing && !vision_->prepare(l.media, l.processed, count, kVisionStepRows, device_.stream)) {
        sync();
        result.timing = unit.finish();
        count_prompt_time(l, result.timing);
        return result;
    }
    result.processed_prompt_tokens = count;
    result.complete                = l.processed + count == l.prompt;
    const bool sample              = result.complete && l.options.requested_output_tokens != 0;
    TrunkProbe probe;
    if (!probed.empty()) { probe = {.layers = gate_->layers, .columns = probed, .rows = probe_.p}; }
    // The first token is drawn before the drafter reads the call's columns, unless a snapshot taken here needs them.
    ContextFill fill;
    const bool later = sample && probed.empty() && !snapshot_due(l, count);
    const std::span<const TokenId> header = sample ? reply_header(l) : std::span<const TokenId>{};
    prompt_call(s, count, sample ? 1 + static_cast<std::uint32_t>(header.size()) : 0, nullptr, nullptr, probed.empty() ? nullptr : &probe,
                later ? &fill : nullptr, header);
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
        count_prompt_time(l, result.timing);
        return result;
    }
    publish_prefix(l, s.lane);
    if (sample) {
        if (!l.options.readout_tokens.empty()) { result.readout.emplace(); }
        PromptReadout* const readout = result.readout ? &*result.readout : nullptr;
        Drawn drawn = prompt_draw({&s, 1}, masks);
        drawn.header    = header;
        drawn.drafts[0] = static_cast<std::uint32_t>(header.size());
        drawn.columns = drawn.stride = drawn.drafts[0] + 1;
        result.pending.emplace(draw({&s, 1}, drawn, true, masks, {&readout, 1}, {&fill, 1}));
    } else {
        sync();
    }
    result.timing = unit.finish();
    count_prompt_time(l, result.timing);
    return result;
}

bool Program::prefill_may_complete(SequenceHandle s) const noexcept {
    if (!valid(s)) { return false; }
    const Lane& l = lanes_[s.lane];
    return l.processed < l.prompt && l.replay_end <= l.processed && l.processed + next_chunk(l) == l.prompt;
}

std::span<const TokenId> Program::reply_header(const PreparedPromptData* prompt, const runtime::ResolvedExecutionOptions& options) const noexcept {
    if (prompt == nullptr || prompt->reply_header.empty() || prompt->reply_header.size() > plan_.spec.header) { return {}; }
    const std::size_t header = prompt->reply_header.size();
    // A thinking budget of nothing closes the reasoning before its first token; the other options look at each draw before the next.
    if (options.requested_output_tokens <= header || prompt->token_ids.size() + header >= plan_.spec.context || options.thinking.budget == 0U ||
        !options.readout_tokens.empty() || !options.constraint.empty() || options.sampling.presence_penalty != 0 || options.sampling.frequency_penalty != 0) {
        return {};
    }
    return prompt->reply_header;
}

std::uint32_t Program::groupable(SequenceHandle s) const noexcept {
    if (!valid(s) || plan_.spec.lossless) { return 0; }
    const Lane& l = lanes_[s.lane];
    if (!reply_header(l).empty()) { return 0; } // a group's lanes draw one column each
    if (l.processed >= l.prompt || l.replay_end > l.processed || l.restart || l.gate.undecided() || l.media || l.options.requested_output_tokens == 0 ||
        !l.options.constraint.empty()) {
        return 0;
    }
    const std::uint32_t count = l.prompt - l.processed;
    return PromptGroup::takes(l.processed, count) && next_chunk(l) == count ? count : 0;
}

PromptGroup Program::prompt_group(std::span<const SequenceHandle> units) const {
    if (units.empty() || units.size() > lanes_.size()) { return {}; }
    std::array<PromptTail, kMaxLanes> tails{};
    for (std::size_t r = 0; r < units.size(); ++r) {
        tails[r].count = groupable(units[r]);
        if (tails[r].count == 0 || std::ranges::find(units.first(r), units[r]) != units.first(r).end()) { return {}; }
        tails[r].first = lanes_[units[r].lane].processed;
    }
    // A call delays the lanes outside it, which may be decoding: as next_chunk().
    const auto active        = static_cast<std::size_t>(std::ranges::count_if(lanes_, [](const Lane& l) { return l.active; }));
    const std::uint32_t most = plan_.spec.shared_chunk != 0 && active > units.size() ? plan_.spec.shared_chunk : plan_.spec.chunk;
    return PromptGroup::of(std::span(tails).first(units.size()), std::min(most, plan_.spec.chunk), plan_.spec.context);
}

bool Program::prefill_joins(std::span<const SequenceHandle> units, SequenceHandle companion) const {
    if (units.empty() || units.size() >= lanes_.size()) { return false; }
    std::array<SequenceHandle, kMaxLanes> all{};
    std::ranges::copy(units, all.begin());
    all[units.size()] = companion;
    return prompt_group(std::span(all).first(units.size() + 1)).rows != 0;
}

PrefillGroupProgress Program::advance_prefill_group(std::span<const SequenceHandle> rows, runtime::ExecutionTiming* failed,
                                                    runtime::TokenMaskProvider* masks) {
    Unit unit(*this, failed);
    require_idle("a prompt call");
    const PromptGroup group = prompt_group(rows);
    if (group.rows == 0) { throw std::logic_error("Muse Glimmer: a prompt group that prefill_joins does not admit"); }
    const auto batch            = static_cast<std::uint32_t>(rows.size());
    const std::uint32_t columns = group.columns();
    const CallWords host{words_.data(), columns};
    if (!within_plan(CallWords::words(columns) <= words_.size())) { throw PlanExceeded("Muse Glimmer: a call wider than planned"); }
    std::array<std::uint32_t, kMaxLanes> counts{};
    std::array<int, 2 * kMaxLanes> last{}; // of each row its last column, then its lane
    TrunkCall call;
    for (std::size_t r = 0; r < rows.size(); ++r) {
        Lane& l                         = lane(rows[r]);
        const PromptGroup::LaneRows& at = group.lanes[r];
        const std::uint32_t begin       = l.processed, end = l.prompt;
        counts[r]                       = end - begin;
        map_pages(l, rows[r].lane, end);
        for (std::uint32_t i = 0; i < at.rows; ++i) {
            const std::uint32_t base = at.base + i * group.width;
            write_row(host, at.column / group.width + i, rows[r].lane, group.width, base, begin, end);
            call.last = std::max(call.last, base);
        }
        const auto ids = std::span(host.ids(), columns).subspan(at.column, std::size_t{at.rows} * group.width);
        std::ranges::fill(ids, 0);
        std::copy(l.tokens.begin() + static_cast<std::ptrdiff_t>(begin), l.tokens.begin() + static_cast<std::ptrdiff_t>(end), ids.begin() + (begin - at.base));
        last[r] = static_cast<int>(at.at(end - 1)), last[batch + r] = static_cast<int>(rows[r].lane);
    }
    const Tensor ends = plan_.count_ids.bind(backing_).slice(0, 0, static_cast<int>(2 * batch));
    upload_pinned(ends.data, last.data(), 2 * batch * sizeof(int), device_.stream);
    call.batch       = group.rows;
    call.width       = group.width;
    call.aligned     = group.aligned;
    call.terms       = plan_.spec.terms;
    call.head_terms  = plan_.spec.head_terms;
    call.int8_scores = plan_.spec.int8_scores;
    call.pv8         = plan_.spec.pv8;
    call.a8          = plan_.spec.a8;
    call.mlp_terms   = plan_.spec.mlp_terms;
    call.fine_terms  = call.mlp_terms == 3;
    call.words       = {static_cast<int*>(plan_.prompt_words.bind(backing_).data), columns};
    upload_pinned(call.words.base, words_.data(), CallWords::words(columns) * sizeof(int), device_.stream);
    call.tables     = static_cast<const int*>(plan_.state.tables.bind(backing_).data);
    call.logits     = logits(batch);
    call.logit_rows = static_cast<const int*>(ends.data);
    call.logit_slots = call.logit_rows + batch;
    call.whole      = !group.aligned || columns > static_cast<std::uint32_t>(plan_.sampled.shape[0]); // the workspace splits the rounds' calls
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
                        static_cast<const std::byte*>(call.taps) + group.lanes[r].at(column) * DFlash2Drafter::kFeatureRowBytes,
                        group.aligned ? 0 : group.width};
            if (snapshot_due(l, counts[r])) {
                fill_context(fills[r]);
                fills[r].count = 0;
            }
        }
        if (l.gate.cut()) { l.gate.cut_tokens += std::min(l.processed + counts[r], l.prompt) - std::min(l.processed, l.prompt); }
        l.processed += counts[r];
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
    result.pending.emplace(draw(rows, prompt_draw(rows, masks), true, masks, std::span(readouts).first(rows.size()), std::span(fills).first(rows.size())));
    result.timing = unit.finish();
    for (const SequenceHandle s : rows) { lane(s).timings.prefill_seconds += seconds(result.timing); }
    return result;
}

PendingBatch Program::chain_round(std::span<const SequenceHandle> rows, std::span<const runtime::RoundBudget> budgets, runtime::TokenMaskProvider* masks) {
    std::array<std::uint32_t, kMaxLanes> drafts{};
    std::array<DFlash2Drafter::Anchor, kMaxLanes> anchors{};
    std::uint32_t proposals = 0;
    proposal_.fill(kNotProposed);
    for (std::size_t r = 0; r < rows.size(); ++r) {
        const Lane& l = lane(rows[r]);
        // A step-constrained row reports every draw: it verifies no draft, whatever the round's other rows do.
        if (!l.options.constraint.empty()) { continue; }
        drafts[r] = std::min({plan_.spec.drafts, budgets[r].generated_tokens_remaining - 1, plan_.spec.context - 1 - l.processed});
        if (drafts[r] == 0) { continue; }
        proposal_[r]         = proposals;
        anchors[proposals++] = {rows[r].lane, l.processed, l.tokens.back(), l.options.sampling.temperature, l.options.sampling.seed};
    }
    if (proposals != 0) {
        drafter_->draft(std::span(anchors).first(proposals), device_.stream);
        CUDA_CHECK(cudaEventRecord(drafted_, device_.stream));
    }
    const Drawn drawn = chain_call(rows, std::span(drafts).first(rows.size()), masks);
    return draw(rows, drawn, false, masks, {});
}

PendingBatch Program::decode(std::span<const SequenceHandle> rows, std::span<const runtime::RoundBudget> budgets,
                             runtime::ExecutionTiming* failed, runtime::TokenMaskProvider* masks) {
    Unit unit(*this, failed);
    require_idle("a decode round");
    if (rows.empty() || rows.size() != budgets.size() || rows.size() > lanes_.size()) {
        throw std::logic_error("Muse Glimmer: an invalid decode batch");
    }
    bool settled = !filling_; // the round's times are its own calls' alone
    std::span<const TokenId> answer;
    for (std::size_t r = 0; r < rows.size(); ++r) {
        Lane& l = lane(rows[r]);
        if (budgets[r].generated_tokens_remaining == 0 || l.processed < l.prompt || l.tokens.size() <= l.processed) {
            throw std::logic_error("Muse Glimmer: a row without a token to decode");
        }
        // After a reasoning close, try the ordinary answer header in the same
        // call as the pending inputs. All columns use the reply kernels.
        const auto pending = static_cast<std::uint32_t>(l.tokens.size()) - l.processed;
        if (pending > 1 && rows.size() == 1 && drafter_ && policy_ && plan_.spec.header &&
            !l.media && !l.gate.cut() && l.options.constraint.empty() &&
            !l.options.sampling.presence_penalty && !l.options.sampling.frequency_penalty) {
            const auto& header = l.source->answer_header;
            const auto width = pending + header.size();
            if (!header.empty() && l.tokens.back() != kMessageBody && header.size() <= plan_.spec.header && header.size() <= plan_.spec.overhang() &&
                budgets[r].generated_tokens_remaining > header.size() && width <= plan_.spec.chunk &&
                width <= kMaxDraftWidth && l.processed + width <= plan_.spec.context &&
                l.processed + width <= target_segment_end(l.processed)) {
                answer = header;
                continue;
            }
        }
        // Control spans leave several pending inputs; the last stays the round's anchor.
        while (l.processed + 1 < l.tokens.size()) {
            settled = false;
            prompt_call(rows[r], std::min<std::uint32_t>(plan_.spec.chunk,
                                                         static_cast<std::uint32_t>(l.tokens.size()) - 1 - l.processed), 0);
        }
    }
    PendingBatch batch = [&] {
        if (answer.empty()) { return policy_ ? tree_round(rows, budgets, settled, masks) : chain_round(rows, budgets, masks); }
        Lane& l = lane(rows.front());
        const auto pending = static_cast<std::uint32_t>(l.tokens.size()) - l.processed;
        Drawn drawn = prompt_draw(rows, masks);
        drawn.header = answer;
        drawn.drafts[0] = static_cast<std::uint32_t>(answer.size());
        drawn.stride = drawn.columns = 1 + drawn.drafts[0];
        prompt_call(rows.front(), pending, drawn.columns, nullptr, nullptr, nullptr, nullptr, answer);
        auto result = draw(rows, drawn, false, masks, {});
        result.control_ = pending - 1;
        return result;
    }();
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

Program::Drawn Program::prompt_draw(std::span<const SequenceHandle> rows, runtime::TokenMaskProvider* masks) const {
    Drawn drawn;
    drawn.columns = static_cast<std::uint32_t>(rows.size());
    for (std::size_t r = 0; r < rows.size(); ++r) {
        drawn.first[r] = static_cast<std::uint32_t>(r);
        drawn.kinds[r] = draw_kind(lanes_[rows[r].lane], masks != nullptr && masks->constrained(r));
        if (drawn.kinds[r] == DrawKind::Winner) { drawn.kinds[r] = DrawKind::Greedy; } // the prompt's head leaves none
    }
    return drawn;
}

void Program::draw_columns(const Drawn& drawn, std::span<const SequenceHandle> rows, bool prefill) {
    // Each column's route: a column past a row's drafts, or in no row, is drawn for nobody, with its neighbours.
    std::array<DrawKind, kMaxVerifyColumns> kinds;
    std::array<bool, kMaxVerifyColumns> limited{}, opens{}; // opens: the draw after a prompt; a later one is as a decode round's
    kinds.fill(DrawKind::Winner);
    for (std::size_t r = 0; r < rows.size(); ++r) {
        const auto& s = lane(rows[r]).options.sampling;
        for (std::uint32_t c = drawn.first[r]; c <= drawn.first[r] + drawn.drafts[r]; ++c) {
            kinds[c]   = drawn.kinds[r];
            opens[c]   = prefill && c == drawn.first[r];
            limited[c] = s.temperature > 0 && (s.top_k > 0 || s.top_p < 1 || s.min_p > 0);
        }
    }
    auto* const configs = static_cast<ops::SamplingConfig*>(plan_.configs.bind(backing_).data);
    for (std::uint32_t first = 0; first < drawn.columns;) {
        if (kinds[first] == DrawKind::Winner) {
            ++first;
            continue;
        }
        // As far as one route goes: a greedy column takes any, and a gap between two rows of a route ends with them.
        DrawKind route   = kinds[first];
        bool sampled     = route != DrawKind::Greedy, limits = limited[first];
        std::uint32_t end = first + 1;
        for (std::uint32_t c = end; c < drawn.columns; ++c) {
            if (kinds[c] == DrawKind::Winner) {
                if (!drawn.trees) { continue; } // a chain's spare columns
                break;
            }
            if (kinds[c] != DrawKind::Greedy && route != DrawKind::Greedy && kinds[c] != route) { break; }
            if (opens[c] != opens[first] && (kinds[c] != DrawKind::Greedy || route != DrawKind::Greedy)) { break; }
            if (kinds[c] != DrawKind::Greedy) { route = kinds[c], sampled = true; }
            limits = limits || limited[c];
            end    = c + 1;
        }
        const std::int32_t purpose = opens[first] ? ops::kSamplePurposePrefill : ops::kSamplePurposeDecode;
        const int at = static_cast<int>(first), n = static_cast<int>(end - first);
        Tensor columns         = plan_.logits.bind(backing_).slice(1, at, n);
        Tensor output          = plan_.sampled.bind(backing_).slice(0, at, n);
        const Tensor positions = plan_.sample_positions.bind(backing_).slice(0, at, n);
        if (route == DrawKind::Small) { // the draw of the general route below
            const DeviceSpan work = plan_.sample_top.bind(backing_);
            ops::sample_top_k(columns, output, kVocab, configs + first, positions, purpose, work.data, work.bytes, device_.stream);
        } else {
            if (limits) {
                Tensor support = plan_.support.bind(backing_).slice(1, at, n);
                ops::sampling_support(columns, kVocab, configs + first, support, device_.stream);
            }
            WorkspaceArena scratch(plan_.sample.bind(backing_));
            ops::sample(columns, output, kVocab, configs + first, positions, purpose, scratch, device_.stream, sampled);
        }
        first = end;
    }
}

PendingBatch Program::draw(std::span<const SequenceHandle> rows, const Drawn& drawn, bool prefill, runtime::TokenMaskProvider* provider,
                           std::span<PromptReadout* const> readouts, std::span<const ContextFill> fills) {
    const auto stream         = device_.stream;
    const std::uint32_t total = drawn.columns;
    const int n               = static_cast<int>(total);
    const auto mask_words     = static_cast<std::size_t>(plan_.masks.shape[0]);
    const Tensor output       = plan_.sampled.bind(backing_).slice(0, 0, n);
    const Tensor positions    = plan_.sample_positions.bind(backing_).slice(0, 0, n);
    const Tensor status       = plan_.nonfinite.bind(backing_).slice(0, 0, n);
    auto* const configs       = static_cast<ops::SamplingConfig*>(plan_.configs.bind(backing_).data);
    auto* const device_masks  = static_cast<std::uint32_t*>(plan_.masks.bind(backing_).data);
    auto* const device_counts = static_cast<std::int32_t*>(plan_.counts.bind(backing_).data);
    const CallWords words{static_cast<int*>(plan_.call_words.bind(backing_).data), total}; // of a decode call
    PendingBatch batch;
    batch.rows_    = rows.size();
    batch.width_   = drawn.stride;
    batch.prefill_ = prefill;
    std::array<ops::SamplingConfig, kMaxVerifyColumns> host{};
    std::array<std::int32_t, kMaxVerifyColumns> at{};
    std::array<std::uint64_t, kMaxLanes> dead{};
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
        ops::readout_logits(logits(total), staged, sizes, kVocab, work, record, stream);
        CUDA_CHECK(cudaMemcpyAsync(readout_.data(), record.data, record.bytes(), cudaMemcpyDeviceToHost, stream));
    }
    static_assert(kMaxLaneColumns <= ops::kTokenPenaltyPath && kTargetNodeDepth <= ops::kTokenPenaltyPath);
    std::array<ops::TokenPenalty, kMaxVerifyColumns> penalties{};
    bool penalised = false, sampled = false, winners = false;
    std::array<bool, kMaxLanes> recorded{}; // the row's step was constrained on the device
    bool drafts_read = drawn.trees; // a tree's drafts are the host's already
    std::array<TokenId, kMaxLaneColumns> line{};
    std::array<std::uint8_t, kMaxLaneColumns> parents{};
    const auto drafts = [&](std::size_t r) { // a chain's drafts, for a row whose sampling depends on them: the host waits for the drafter's
        if (!drawn.header.empty()) { return drawn.header; }
        if (!drafts_read && drawn.drafts[r] != 0) {
            if (clock_ != nullptr) { clock_->begin_wait(); }
            CUDA_CHECK(cudaEventSynchronize(drafted_));
            if (clock_ != nullptr) { clock_->end_wait(); }
            drafts_read = true;
        }
        if (!drawn.trees) { return drawn.drafts[r] == 0 ? std::span<const TokenId>{} : drafter_->host_drafts(proposal_[r]).first(drawn.drafts[r]); }
        for (std::uint32_t c = 1; c <= drawn.drafts[r]; ++c) { line[c - 1] = drafts_[r].tree.node(c).token; }
        return std::span<const TokenId>(line).first(drawn.drafts[r]);
    };
    // A column no row has: a greedy draw nobody reads.
    for (std::uint32_t c = 0; c < total; ++c) { host[c].nonfinite = static_cast<std::int32_t*>(status.data) + c; }
    for (std::size_t r = 0; r < rows.size(); ++r) {
        const Lane& l        = lane(rows[r]);
        const auto& s        = l.options.sampling;
        const auto ban       = provider != nullptr ? provider->reasoning_ban(r) : runtime::ReasoningBan{};
        const auto& steps    = l.options.constraint;
        const bool grammar   = provider != nullptr && provider->constrained(r);
        const bool penalized = s.presence_penalty != 0 || s.frequency_penalty != 0;
        const std::size_t base = drawn.first[r];
        const std::uint32_t last = drawn.drafts[r];
        batch.sequences_[r]    = rows[r];
        batch.offered_[r]      = drawn.header.empty() ? last : 0; // a header's tokens are no drafts of a round
        draws_[r]              = {};
        if (drawn.kinds[r] == DrawKind::Winner) { // the head has drawn it
            winners = true;
            continue;
        }
        sampled                = true;
        const auto row_masks   = std::span(masks_).subspan(base * mask_words, (last + 1) * mask_words);
        bool masked            = grammar;
        if (grammar) {
            // A tree's node has the mask behind its own path. The host fills them while the GPU verifies.
            for (std::uint32_t c = 1; drawn.trees && c <= last; ++c) { parents[c - 1] = drafts_[r].tree.node(c).parent; }
            dead[r] = provider->fill(r, drafts(r), std::span<const std::uint8_t>(parents).first(drawn.trees ? last : 0), row_masks, {}).dead;
            provider->uploaded(r, row_masks.size_bytes());
        }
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
                std::ranges::fill(row_masks, 0U);
                for (const TokenId id : steps.steps.at(step)) { row_masks[static_cast<std::size_t>(id) / 32] |= 1U << (id % 32); }
                masked = true;
            }
        }
        if (masked) { upload_pinned(device_masks + base * mask_words, row_masks.data(), row_masks.size_bytes(), stream); }
        std::array<bool, kMaxLaneColumns> closed{}; // a draft on the path to the column closed the reasoning
        for (std::uint32_t c = 0; c <= last; ++c) {
            const auto* const node    = drawn.trees ? &drafts_[r].tree.node(c) : nullptr;
            const std::uint32_t depth = node != nullptr ? node->depth : c, parent = node != nullptr ? node->parent : c - 1;
            auto& config       = host[base + c];
            // As the round that would draw it: after the prompt's own draw the lane's last token is not in its state yet.
            at[base + c]       = static_cast<std::int32_t>(l.processed + depth - (prefill && c != 0 ? 1 : 0));
            closed[c]          = c != 0 && ban.active() && (closed[parent] || (node != nullptr ? node->token : drafts(r)[c - 1]) == ban.close);
            config.temperature = s.temperature;
            config.top_k       = s.top_k;
            config.top_p       = s.top_p;
            config.min_p       = s.min_p;
            config.seed        = s.seed;
            config.gumbel_max  = true;
            // sample() itself keeps at most twenty candidates: every sampled row draws from the whole vocabulary instead,
            // its limits applied by the support mask, so a row draws the same whatever its batch holds.
            config.full_vocabulary = s.temperature > 0;
            if (penalized) { // applied to the logits: the column's counts are the lane's and the drafts on its path
                penalties[base + c] = {device_counts + static_cast<std::size_t>(rows[r].lane) * kVocab, s.presence_penalty, s.frequency_penalty,
                                       static_cast<std::int32_t>(depth), node != nullptr ? words.ancestors() + (base + c) * kTargetNodeDepth : nullptr,
                                       static_cast<std::int32_t>(base)};
                penalised           = true;
            }
            if (masked) { config.mask = ops::SamplingMask{device_masks + (base + c) * mask_words, 0}; }
            config.reasoning_close    = closed[c] ? -1 : ban.close;
            config.reasoning_ends[0]  = ban.ends[0];
            config.reasoning_ends[1]  = ban.ends[1];
            config.reasoning_withheld = ban.withheld;
        }
    }
    Readback& back = readback();
    // What the host reads of the round. The SMs write it: a snapshot on its way to the Host may hold the copy engine for milliseconds.
    std::array<PinnedResult, 5> results{};
    if (sampled) {
        upload_pinned(configs, host.data(), total * sizeof(host[0]), stream);
        upload_pinned(positions.data, at.data(), total * sizeof(at[0]), stream);
        CUDA_CHECK(cudaMemsetAsync(status.data, 0, status.bytes(), stream));
        if (penalised) {
            const auto* const own = static_cast<const ops::TokenPenalty*>(plan_.penalties.bind(backing_).data);
            upload_pinned(plan_.penalties.bind(backing_).data, penalties.data(), total * sizeof(penalties[0]), stream);
            Tensor adjusted = logits(total);
            ops::apply_token_penalties(adjusted, kVocab, own, prefill ? nullptr : words.ids(), stream);
        }
        draw_columns(drawn, rows, prefill);
        results[0] = {back.tokens.data(), output.data, output.bytes()};
        results[1] = {back.errors.data(), status.data, status.bytes()};
    }
    if (winners) { results[2] = {back.winners.data(), plan_.winners.bind(backing_).data, total * sizeof(ops::HeadWinner)}; }
    if (const std::uint32_t* const flags = plan_.state.unpackable_flags(backing_)) {
        results[3] = {back.unpackable.data(), flags, lanes_.size() * sizeof(*flags)};
        if (drawn.trees) { results[4] = {back.unpackable_columns.data(), flags + lanes_.size(), total * sizeof(*flags)}; }
    }
    store_pinned_group(results, stream);
    const auto index_prompts = [&] { // while the GPU computes the prompts' last call and draws
        for (std::size_t r = 0; prefill && r < rows.size(); ++r) { index_tokens(lane(rows[r]), rows[r].lane, kIndexedPerCall); }
    };
    if (!prefill && drafter_ && drawn.header.empty()) {
        // While the host reads the draw and decides, the GPU projects the round's columns for the drafter: commit() then stores the
        // accepted ones' keys and values.
        CUDA_CHECK(cudaEventRecord(drawn_, stream));
        if (drawn.trees) {
            drafter_->project_paths(taps(), total, stream);
        } else {
            drafter_->project(rows.size(), taps(), drawn.stride, stream);
        }
        if (clock_ != nullptr) { clock_->begin_wait(); }
        CUDA_CHECK(cudaEventSynchronize(drawn_));
        if (clock_ != nullptr) { clock_->end_wait(); }
        filling_ = false;
    } else if (std::ranges::all_of(fills, [](const ContextFill& fill) { return fill.count == 0; })) {
        index_prompts();
        sync();
    } else {
        CUDA_CHECK(cudaEventRecord(drawn_, stream));
        fill_contexts(fills);
        filling_ = true;
        index_prompts();
        if (clock_ != nullptr) { clock_->begin_wait(); }
        CUDA_CHECK(cudaEventSynchronize(drawn_));
        if (clock_ != nullptr) { clock_->end_wait(); }
    }
    for (std::size_t r = 0; r < rows.size(); ++r) {
        const std::size_t base = drawn.first[r];
        for (std::uint32_t c = 0; drawn.kinds[r] == DrawKind::Winner && c <= drawn.drafts[r]; ++c) {
            back.errors[base + c] = back.winners[base + c].token < 0 ? 1 : 0;
            back.tokens[base + c] = std::max(back.winners[base + c].token, 0);
        }
        if (recorded[r]) { draws_[r] = constrained_draw(lane(rows[r]), rows[r].lane); }
        if (!on_device(r) || back.errors[base] != 0) { continue; }
        const auto* const record = static_cast<const float*>(readout_.data()) + r * ops::kReadoutRecord;
        PromptReadout& readout   = *readout_of(r);
        readout.top_logprob      = record[0];
        readout.top_token        = static_cast<TokenId>(record[1]);
        readout.logprobs.assign(record + 2, record + 2 + lane(rows[r]).options.readout_tokens.size());
    }
    license(batch, rows, drawn, dead);
    if (drawn.trees) { settle_paths(rows, batch); }
    batch.owner_  = this;
    batch.serial_ = pending_ = ++serial_;
    return batch;
}

void Program::license(PendingBatch& batch, std::span<const SequenceHandle> rows, const Drawn& drawn, std::span<const std::uint64_t> dead) {
    Readback& back     = readback();
    const bool flagged = plan_.state.unpackable_flags(backing_) != nullptr;
    if (drawn.trees) { batch.paths_.columns = drawn.columns; }
    for (std::size_t r = 0; r < rows.size(); ++r) {
        Lane& l                  = lane(rows[r]);
        const std::size_t base   = drawn.first[r];
        const std::uint32_t last = drawn.drafts[r];
        const DraftTree* const tree = drawn.trees ? &drafts_[r].tree : nullptr;
        if (runtime::testing::take_nonfinite_fault()) { back.errors[base] = 1; }
        const auto offered = !drawn.header.empty() ? drawn.header
                             : tree == nullptr && last != 0 ? drafter_->host_drafts(proposal_[r]).first(last)
                                                            : std::span<const TokenId>{};
        const std::uint32_t kept = l.processed + (batch.prefill_ ? 0 : 1); // the rows the first column's draw reads
        auto& path          = batch.paths_.of[r];
        std::uint32_t count = 0;
        // Each column is the target's own draw after the drafts on its path: the first that no draft after it matches ends the row.
        for (std::uint32_t c = 0;;) {
            if (c < runtime::kMaskedNodes && (dead[r] >> c & 1U) != 0) {
                batch.failures_[r] = runtime::PendingRowFailure::ConstraintDeadEnd;
            } else if (back.errors[base + c] != 0) {
                batch.failures_[r] = runtime::PendingRowFailure::NonFiniteLogits;
            }
            // A row the round keeps, or one of before; a rejected column's means nothing.
            const std::uint32_t own = ~std::uint32_t{0};
            if (flagged && batch.failures_[r] == runtime::PendingRowFailure::None &&
                (back.unpackable[rows[r].lane] < kept + count || (tree != nullptr && back.unpackable_columns[base + c] != own))) {
                batch.failures_[r] = runtime::PendingRowFailure::UnpackableKv;
            }
            if (batch.failures_[r] != runtime::PendingRowFailure::None) {
                // Non-finite state may lie in what the request published: its release takes that back, also where the column is a
                // dead end of the grammar as well and that is what the request hears (IC-D331).
                l.prefix.withdraw = l.prefix.withdraw || back.errors[base + c] != 0;
                break;
            }
            const auto token = static_cast<TokenId>(back.tokens[base + c]);
            path[count]      = static_cast<std::uint8_t>(c);
            batch.tokens_[r * drawn.stride + count++] = token;
            std::uint32_t next = last + 1;
            if (tree == nullptr) {
                next = c < last && offered[c] == token ? c + 1 : next;
            } else {
                for (std::uint32_t n = c + 1; n <= last; ++n) {
                    if (tree->node(n).parent == c && tree->node(n).token == token) {
                        next = n;
                        break;
                    }
                }
            }
            if (next > last) { break; }
            c = next;
        }
        // Only a rejected column can have set the flag of a row that goes on.
        if (flagged && back.unpackable[rows[r].lane] != ~std::uint32_t{0} && batch.failures_[r] == runtime::PendingRowFailure::None) {
            clear_unpackable(rows[r].lane);
        }
        // A failed row still holds one placeholder: the Engine decides every row of a round.
        batch.licensed_[r] = static_cast<std::int32_t>(std::max(count, 1U));
        if (tree == nullptr) { continue; }
        auto& paths     = batch.paths_;
        paths.first[r]  = static_cast<std::uint32_t>(base);
        paths.copies[r] = tree->copies().size() > 1;
        for (std::uint32_t n = 1, main = 0; n <= last; ++n) {
            const auto& node = tree->node(n);
            if (node.copy != DraftTree::kNoCopy) {
                ++paths.copied[r];
                paths.archived[r] = paths.archived[r] || tree->copies()[node.copy].archived;
            }
            if (node.parent == main && !node.side) { main = n, ++paths.chain[r]; }
        }
        for (std::uint32_t d = 1; d < count; ++d) {
            const auto& node = tree->node(path[d]);
            using Mark       = PendingBatch::Paths::Mark;
            const bool copied = node.copy != DraftTree::kNoCopy;
            paths.marks[r][d] = static_cast<std::uint8_t>((copied ? Mark::kCopied : 0) | (copied && tree->copies()[node.copy].archived ? Mark::kArchived : 0) |
                                                          (copied && node.copy != 0 ? Mark::kSecond : 0) | (node.side ? Mark::kSide : 0));
        }
        if (last != 0 && batch.failures_[r] == runtime::PendingRowFailure::None) {
            l.drafting.learn(*tree, last + 1, std::span(path).first(count), std::span<const TokenId>(batch.tokens_).subspan(r * drawn.stride, count));
        }
    }
}

} // namespace infernix::models::muse_glimmer
