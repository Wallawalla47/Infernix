// Qwen4's prefill groups (engine-architecture "Prefill groups", candidates KJ-02): prompts admitted together run
// their last prefill units as one joint call (Forward::run_joint) instead of one call each.
//
// A narrow prefill call is mostly its routed experts: a warm 32-token call of QAD Dense8 spent 94 % of its 140 ms
// of GPU time in them, most of it waiting for the misses the CPU serves (nsys, RTX 5090, 2026-11-29), and four such
// prompts at once reached their first tokens at 153, 294, 451 and 595 ms, one call apart. The joint call runs each
// lane's mixers on its own columns per layer, as its own call runs them, and the MoE once over every lane's columns,
// so a layer's experts are staged, copied or CPU-served once for the group.
//
// Bits: every mixer step and the state it leaves are each lane's own call's, and so are the MoE's router and dense
// shared expert, which run per chunk (their dense kernels change with the call's width). The routed experts act
// column by column. Where no routed expert job takes its kernel by the call's width (Forward::routes_by_width: the
// exact W4A16, GGUF and block-FP8 routes) each lane's KV, GDN, PLE and QSA state and its logits are its own calls'
// bit for bit, whatever lanes it was grouped with, on every route. Where some do (W4A4 experts past 8 entries take
// the FP4 tensor-core route, exact only where FP32 holds the sums; expert-a4-residual's terms) an expert's job holds
// every grouped lane's entries, so a lane's columns can take another kernel than alone: there a group forms only
// with the prefill-groups fast path (ProgramOptions::prefill_groups), which couples the grouped prompts. The last
// layer runs untrimmed, whose kept columns are the trimmed call's (Forward::last_layer_kept).
//
// A unit is what advance_prefill would run alone, decided before the group forms (prefill_joins) and again when it
// runs: the prompt's last call, or its pair call (the generation opener's tap between the head and its CPU-served tail,
// captured in place as pair_step captures it). Every lane completes its prompt, so all of them sample together and
// commit as one pending batch. The expert cache runs each call's round, in column order, with the promotions its own
// call starts (ExpertResidency::after_parts). The joint call stays within the static arena's columns (no wide
// workspace) and below a streamed call's width; DFlash2 takes each lane's positions into its ring after the call.

#include "models/qwen4/program/program_impl.h"

#include <algorithm>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace infernix::models::qwen4::detail {

namespace {

// A lane's last call of one token is a decode-form call, not a prefill chunk (Forward::check_call).
constexpr std::int32_t kGroupMinTokens = 2;

} // namespace

std::optional<std::uint32_t> ProgramImpl::group_lane(const SequenceHandle& sequence) const noexcept {
    const std::uint32_t lane = ContractAccess::lane(sequence);
    if (ContractAccess::owner(sequence) != this || lane >= options_.max_concurrency || lanes_[lane].phase == Phase::Free ||
        lanes_[lane].epoch != ContractAccess::epoch(sequence)) {
        return std::nullopt;
    }
    return lane;
}

const char* ProgramImpl::prefill_group_blocker() const {
    // MTP's cells and a scored prompt's residual export read every column of a call; a layer walk holds the call region
    // and the stream; the lossless route's calls are one lane's; a looping adapter's prompt calls hold one request
    // (Forward::run_impl's loop_prompt).
    if (options_.max_concurrency <= 1) { return "one lane"; }
    if (mtp_) { return "MTP"; }
    if (scoring_ || options_.causal_scoring) { return "causal scoring"; }
    if (c_.lossless) { return "the lossless route"; }
    if (c_.loops()) { return "a looping adapter"; }
    if (temporary_switches::continuing_prompt() > 0.0) { return "the continuing-prompt switch"; }
    if (walk_.active) { return "a layer walk in progress"; }
    return nullptr;
}

bool ProgramImpl::group_width_allowed(std::int32_t columns) const {
    return options_.prefill_groups || !forward_->routes_by_width(columns);
}

void ProgramImpl::report_prefill_groups() {
    if (options_.max_concurrency < 2) { return; }
    if (const char* blocker = prefill_group_blocker(); blocker != nullptr) {
        diagnostic(std::string("prefill groups: off (") + blocker + ")", DiagnosticLevel::Debug);
        return;
    }
    // The widest exact group: routes_by_width holds from a width on (W4A4 and the A4-residual terms past 8 columns,
    // ggml-bf16-prefill's tiles from 512), so the search halves.
    const std::int32_t widest = group_max_columns();
    std::int32_t exact = 0;
    for (std::int32_t lo = 1, hi = widest; lo <= hi;) {
        const std::int32_t mid = lo + (hi - lo) / 2;
        if (forward_->routes_by_width(mid)) {
            hi = mid - 1;
        } else {
            exact = mid;
            lo    = mid + 1;
        }
    }
    if (options_.prefill_groups && exact < widest) {
        diagnostic("prefill groups: coupled up to " + std::to_string(widest) + " columns (the prefill-groups fast path; " +
                       "routed-expert kernels go by the call's width past " + std::to_string(exact) + " columns)",
                   DiagnosticLevel::Debug);
    } else {
        diagnostic("prefill groups: exact up to " + std::to_string(exact) + " columns (each prompt keeps its bits" +
                       (exact < widest ? std::string("; wider groups only with the prefill-groups fast path)") :
                                         std::string(")")),
                   DiagnosticLevel::Debug);
    }
}

std::int32_t ProgramImpl::group_max_columns() const {
    return std::min(plan_.static_columns, stream_min_columns() - 1);
}

std::optional<ProgramImpl::GroupUnit> ProgramImpl::group_unit(const Lane& lane) const {
    if (lane.phase != Phase::Prefill || lane.vision || lane.replay || lane.next_call >= lane.calls.size() ||
        lane.calls[lane.next_call] <= lane.state_tokens || lane.calls.back() != lane.prefill_end ||
        ablation_pending_in(lane, lane.state_tokens, lane.prefill_end)) { // --dynamic-ablation: a probing unit runs alone
        return std::nullopt;
    }
    const std::size_t remaining = lane.calls.size() - lane.next_call;
    if (remaining == 1) {
        const auto width = static_cast<std::int32_t>(lane.prefill_end - lane.state_tokens);
        if (width < kGroupMinTokens) { return std::nullopt; }
        return GroupUnit{.head = width, .tail = 0};
    }
    if (remaining == 2 && pair_ready(lane)) {
        const std::uint32_t p = lane.calls[lane.next_call];
        return GroupUnit{.head = static_cast<std::int32_t>(p - lane.state_tokens),
                         .tail = static_cast<std::int32_t>(lane.prefill_end - p)};
    }
    return std::nullopt;
}

bool ProgramImpl::prefill_joins(std::span<const SequenceHandle> units, SequenceHandle companion) const {
    if (!prefill_groups() || units.empty() || units.size() >= options_.max_concurrency) { return false; }
    std::int32_t columns = 0, rows = 0;
    std::vector<std::uint32_t> seen;
    const auto add = [&](const SequenceHandle& sequence) {
        const auto index = group_lane(sequence);
        if (!index || std::find(seen.begin(), seen.end(), *index) != seen.end()) { return false; }
        const auto unit = group_unit(lanes_[*index]);
        if (!unit) { return false; }
        // --dynamic-ablation: one joint call injects every lane's columns with one cut state.
        if (!seen.empty() && lanes_[*index].ablation.cut() != lanes_[seen.front()].ablation.cut()) { return false; }
        seen.push_back(*index);
        columns += unit->head + unit->tail;
        rows += unit->tail > 0 ? 2 : 1;
        return true;
    };
    for (const SequenceHandle& s : units) {
        if (!add(s)) { return false; }
    }
    if (!add(companion)) { return false; }
    return columns <= group_max_columns() && rows <= plan_.io_rows && rows <= execution::kMaxCallChunks &&
           group_width_allowed(columns) && (!dflash2_ || columns <= dim(plan_.dflash2_config->window));
}

PrefillGroupProgress ProgramImpl::advance_prefill_group(std::span<const SequenceHandle> sequences,
                                                        runtime::TokenMaskProvider* masks) {
    const GrammarScope grammar(*this, masks);
    const auto start     = Clock::now();
    wait_ns_             = 0;
    const cudaStream_t s = device_.stream;
    const std::uint32_t L = c_.num_hidden_layers;
    if (!prefill_groups() || sequences.size() < 2 || sequences.size() > options_.max_concurrency) {
        throw std::logic_error("Qwen4: a prefill group is 2 or more lanes of a Program that runs prefill groups");
    }
    fit_calls_to_cache(); // as advance_prefill: within the static arena's columns no call it plans changes

    // The group's lanes in the call's column order, each lane's unit as its advance_prefill would run it.
    struct Member {
        std::uint32_t index = 0;
        GroupUnit unit;
        std::int32_t begin = 0, column = 0, row = 0;
        std::size_t head_promotions = 0, promotions = 0;
        LayerWalk walk; // a pair call's tap bookkeeping (walk_plan_taps)
    };
    std::vector<Member> group(sequences.size());
    std::int32_t T = 0, rows = 0;
    for (std::size_t i = 0; i < sequences.size(); ++i) {
        Member& m = group[i];
        m.index   = lane_of(sequences[i]);
        for (std::size_t j = 0; j < i; ++j) {
            if (group[j].index == m.index) { throw std::logic_error("Qwen4: a lane twice in a prefill group"); }
        }
        const Lane& lane = lanes_[m.index];
        const auto unit  = group_unit(lane);
        if (!unit) { throw std::logic_error("Qwen4: a prefill group's lane does not end its prompt in one unit"); }
        begin_prompt_unit(lanes_[m.index]);
        m.unit   = *unit;
        m.begin  = static_cast<std::int32_t>(lane.state_tokens);
        m.column = T;
        m.row    = rows;
        T += m.unit.head + m.unit.tail;
        rows += m.unit.tail > 0 ? 2 : 1;
        // Each call's promotions as its own call starts them (advance_prefill, pair_step): one the CPU serves promotes
        // at the decode rate, a wider one nothing.
        const auto served = [&](std::int32_t width) {
            return width <= kServedCallColumns ? decode_budget(static_cast<std::uint32_t>(width)) : std::size_t{0};
        };
        if (m.unit.tail > 0) {
            m.head_promotions = served(m.unit.head);
            m.promotions      = decode_budget(static_cast<std::uint32_t>(m.unit.tail));
        } else {
            m.promotions = served(m.unit.head);
        }
    }
    if (T > group_max_columns() || rows > plan_.io_rows || rows > execution::kMaxCallChunks ||
        !group_width_allowed(T) || (dflash2_ && T > dim(plan_.dflash2_config->window))) {
        throw std::logic_error("Qwen4: a prefill group that prefill_joins does not admit");
    }
    const auto N = static_cast<std::int32_t>(group.size());
    const nvtx::ScopedRange chunk_range(nvtx::Name::PrefillChunk, nvtx::Category::Prefill, static_cast<std::uint64_t>(T));

    const auto abandon = [&]() noexcept {
        for (Member& m : group) { walk_abandon_taps(m.walk); }
    };
    std::vector<std::int32_t> chunk_lanes(static_cast<std::size_t>(rows));
    try {
        // The pair calls' taps, as pair_step plans its own (the tap's ring holds the head's positions).
        for (Member& m : group) {
            if (m.unit.tail == 0) { continue; }
            Lane& lane         = lanes_[m.index];
            m.walk.lane        = m.index;
            m.walk.first_call  = lane.next_call;
            m.walk.end_call    = lane.next_call + 2;
            m.walk.begins      = {m.begin, m.begin + m.unit.head};
            m.walk.widths      = {m.unit.head, m.unit.tail};
            m.walk.offsets     = {0, m.unit.head};
            walk_plan_taps(m.walk, lane);
            m.walk.dflash_frontier = static_cast<std::uint32_t>(m.begin + m.unit.head);
        }
        // Every chunk's inputs at its columns of the io image: its ids, positions, n-gram rows and RoPE block ([w, 3]
        // at its first column), and its row's slot, table row, block start and logit column.
        {
            const nvtx::ScopedRange rows_range(nvtx::Name::PrefillPleRows, nvtx::Category::Prefill,
                                               static_cast<std::uint64_t>(T));
            auto* ids       = reinterpret_cast<std::int32_t*>(host_io() + io_layout_.ids);
            auto* positions = reinterpret_cast<std::int32_t*>(host_io() + io_layout_.positions);
            auto* columns   = reinterpret_cast<std::int32_t*>(host_io() + io_layout_.columns);
            auto* slots     = reinterpret_cast<std::int32_t*>(host_io() + io_layout_.slots);
            auto* table     = reinterpret_cast<std::int32_t*>(host_io() + io_layout_.rows);
            for (const Member& m : group) {
                Lane& lane = lanes_[m.index];
                const std::int32_t widths[] = {m.unit.head, m.unit.tail};
                for (std::int32_t part = 0, begin = m.begin, column = m.column, row = m.row; part < 2 && widths[part] > 0;
                     begin += widths[part], column += widths[part], ++row, ++part) {
                    const std::int32_t w = widths[part];
                    for (std::int32_t i = 0; i < w; ++i) {
                        ids[column + i]       = lane.history[static_cast<std::size_t>(begin + i)];
                        positions[column + i] = begin + i;
                    }
                    columns[row] = w - 1;
                    slots[row] = table[row] = static_cast<std::int32_t>(m.index);
                    stage_rope(lane.rope, static_cast<std::uint32_t>(begin), w,
                               io_words(io_layout_.rope + 12ULL * static_cast<std::size_t>(column), 3ULL * w), w, 0);
                    stage_rope_value(block_start_rope(lane.rope, static_cast<std::uint32_t>(begin), static_cast<std::uint32_t>(r_)),
                                     io_words(io_layout_.block_rope + 12ULL * static_cast<std::size_t>(row), 3), 1, 0);
                    stage_ngram(lane, lane.history, begin, w, static_cast<std::size_t>(column));
                    chunk_lanes[static_cast<std::size_t>(row)] = static_cast<std::int32_t>(m.index);
                }
            }
            host_lanes_[0] = static_cast<std::int32_t>(group[0].index);
        }
        upload_pinned(io_device_.p, io_host_.data(), io_prefix(T), s);
        if (cpu_service_) { cpu_service_->wake(); }
        settle_round(); // a deferred update precedes the next forward
        residency_->before_round(s);
        split_call_ = false;
        require_tier_round();

        // The chunks' batches: each a one-row call over its columns of the io image.
        auto* io = static_cast<std::byte*>(io_device_.p);
        const std::size_t row_bytes = static_cast<std::size_t>(hash_.heads()) * ngram_table().row_bytes;
        const auto chunk_batch = [&](std::int32_t row, std::int32_t column, std::int32_t w, std::int32_t begin) {
            execution::ForwardBatch fb = io_batch(io, 1, w, 1);
            fb.context_bound           = begin + w; // positions begin .. begin + w - 1
            const auto c = static_cast<std::size_t>(column), r = static_cast<std::size_t>(row);
            fb.ids              = Tensor(io + io_layout_.ids + 4 * c, DType::I32, {w});
            fb.positions        = Tensor(io + io_layout_.positions + 4 * c, DType::I32, {w});
            fb.rope_positions   = Tensor(io + io_layout_.rope + 12 * c, DType::I32, {w, 3});
            fb.block_start_rope = Tensor(io + io_layout_.block_rope + 12 * r, DType::I32, {1, 3});
            fb.slots            = Tensor(io + io_layout_.slots + 4 * r, DType::I32, {1});
            fb.table_rows       = Tensor(io + io_layout_.rows + 4 * r, DType::I32, {1});
            fb.logit_columns    = Tensor(io + io_layout_.columns + 4 * r, DType::I32, {1});
            fb.ngram_rows       = Tensor(io + io_layout_.ngram + row_bytes * c, DType::U8,
                                         {dim(ngram_table().row_bytes), dim(hash_.heads()), w});
            fb.host_slots       = std::span<const std::int32_t>(&chunk_lanes[r], 1);
            fb.host_table_rows  = fb.host_slots;
            return fb;
        };
        std::vector<execution::ForwardBatch> chunks;
        std::vector<std::int32_t> logit_columns;
        std::vector<const Member*> pair_heads; // per chunk: the pair call whose head it is, else null
        for (std::size_t i = 0; i < group.size(); ++i) {
            const Member& m = group[i];
            const Lane& lane = lanes_[m.index];
            execution::ForwardBatch head = chunk_batch(m.row, m.column, m.unit.head, m.begin);
            // The lane's first chunk waits per layer for its restore and any copy-out in flight (prefix_waits).
            head.layer_waits = prefix_waits(lane);
            chunks.push_back(head);
            if (m.unit.tail > 0) {
                logit_columns.push_back(-1);
                pair_heads.push_back(&m);
                // The tail waits per layer for the tap's copy of that layer, enqueued by then (pair_step).
                execution::ForwardBatch tail = chunk_batch(m.row + 1, m.column + m.unit.head, m.unit.tail, m.begin + m.unit.head);
                if (m.walk.taps[0].staged != 0) { tail.layer_waits[1] = prefix_->staged_events(m.walk.taps[0].staged); }
                chunks.push_back(tail);
            }
            logit_columns.push_back(static_cast<std::int32_t>(i));
            pair_heads.push_back(nullptr);
        }
        Tensor features;
        std::int32_t feature_column = 0;
        if (dflash2_) {
            std::int32_t window = 0;
            std::tie(feature_column, window) = dflash_call_region(T); // the whole call: T <= window
            features = dflash_feature_columns(feature_column, window);
        }
        Tensor logits = head_logits(N);
        forward_->run_joint(chunks, logit_columns, logits, features, [&](std::size_t chunk, std::uint32_t layer) {
            if (pair_heads[chunk] != nullptr) { walk_capture(pair_heads[chunk]->walk, 0, layer); }
        });
        round_logits(N, s);
        // Each lane's positions into its DFlash2 ring (its own call's context call), and each pair call's tap of the
        // drafter group, as pair_step orders them: the head's positions, the tap's copy, then the tail's. Each context
        // stages its positions in one pinned image, so the one before it has run first.
        bool context_staged = false;
        const auto context = [&](const Member& m, std::int32_t offset, std::int32_t n) {
            if (context_staged) { wait_device(); }
            dflash2_context(feature_column + m.column + offset, n, m.begin + offset, static_cast<std::int32_t>(m.index));
            context_staged = true;
        };
        for (const Member& m : group) {
            const Lane& lane = lanes_[m.index];
            if (dflash2_) {
                dflash2_wait_copies(lane);
                context(m, 0, m.unit.head);
            }
            if (m.unit.tail == 0) { continue; }
            walk_capture(m.walk, 0, L);
            if (dflash2_) {
                wait_device();
                if (m.walk.taps[0].staged != 0) {
                    if (const auto events = prefix_->staged_events(m.walk.taps[0].staged); !events.empty()) {
                        CUDA_CHECK(cudaStreamWaitEvent(s, events.back(), 0));
                    }
                }
                context(m, m.unit.head, m.unit.tail);
            }
        }
        residency_->enqueue_route_download(s, T);
    } catch (...) {
        abandon();
        throw;
    }
    for (const Member& m : group) {
        Lane& lane = lanes_[m.index];
        lane.next_call += m.unit.tail > 0 ? 2U : 1U;
        lane.state_tokens = static_cast<std::uint32_t>(m.begin + m.unit.head + m.unit.tail);
        if (dflash2_) { context_advanced(lane, static_cast<std::uint32_t>(m.unit.head + m.unit.tail)); }
    }
    // The leases go back once no other lane is prefilling (advance_prefill's last call).
    bool others = false;
    for (std::uint32_t i = 0; i < options_.max_concurrency; ++i) {
        if (lanes_[i].phase == Phase::Prefill &&
            std::none_of(group.begin(), group.end(), [&](const Member& m) { return m.index == i; })) {
            others = true;
        }
    }
    if (!others) {
        return_stream_lease();
        return_wide_work();
    }
    {
        std::string text = "prefill group: " + std::to_string(N) + " prompts' last units in one call of " +
                           std::to_string(T) + " columns (";
        for (std::size_t i = 0; i < group.size(); ++i) {
            text += (i > 0 ? ", " : "") + std::to_string(group[i].unit.head) +
                    (group[i].unit.tail > 0 ? " + " + std::to_string(group[i].unit.tail) : std::string{});
        }
        diagnostic(text + ")", DiagnosticLevel::Debug);
    }
    for (Member& m : group) {
        Lane& lane = lanes_[m.index];
        if (m.unit.tail > 0) { walk_commit_taps(m.walk, lane); }
        prefix_after_prefill_call(lane, m.index, true);
    }

    // Every lane completed its prompt (prefill_progress's last call, lane by lane).
    PrefillGroupProgress out;
    const bool published = prefix_publications_observed();
    std::vector<std::uint32_t> lanes;
    std::vector<std::int32_t> positions;
    for (std::size_t i = 0; i < group.size(); ++i) {
        Lane& lane = lanes_[group[i].index];
        PrefillProgress p;
        p.summary                 = prefill_summary(lane);
        p.complete                = true;
        {
            const std::int32_t width = group[i].unit.head + group[i].unit.tail;
            p.recut_prompt_tokens    = ablation_recut(lane, static_cast<std::int32_t>(lane.state_tokens) - width, width);
        }
        p.snapshot_published      = published;
        p.processed_prompt_tokens = lane.state_tokens > lane.counted_tokens ? lane.state_tokens - lane.counted_tokens : 0U;
        lane.counted_tokens       = std::max(lane.counted_tokens, lane.state_tokens);
        // The readout reads the logits before the sampler's constraints mask them.
        if (!lane.readout.empty()) { enqueue_prompt_readout(lane, static_cast<std::int32_t>(i)); }
        out.lanes.push_back(std::move(p));
        out.completed.push_back(static_cast<std::uint32_t>(i));
        lanes.push_back(group[i].index);
        positions.push_back(static_cast<std::int32_t>(lane.state_tokens) - 1);
    }
    sample(lanes, positions, /*prompts=*/true); // builds the lanes' proposers while the device runs
    for (std::size_t i = 0; i < group.size(); ++i) {
        const Lane& lane = lanes_[group[i].index];
        if (!lane.readout.empty()) { out.lanes[i].readout = take_prompt_readout(lane, static_cast<std::int32_t>(i)); }
    }
    {
        const nvtx::ScopedRange residency_range(nvtx::Name::PrefillResidency, nvtx::Category::Moe,
                                                static_cast<std::uint64_t>(T));
        // Each call's round, in the call's column order, with the promotions its own call starts.
        std::vector<ExpertResidency::RoundPart> parts;
        for (const Member& m : group) {
            const std::int32_t lane = static_cast<std::int32_t>(m.index);
            const std::span<const std::int32_t> trace_lane(&chunk_lanes[static_cast<std::size_t>(m.row)], 1);
            if (m.unit.tail > 0) {
                trace_round(RouteTraceKind::PrefillChunk, 1, m.unit.head, static_cast<std::uint32_t>(m.unit.head),
                            m.head_promotions, static_cast<std::uint32_t>(m.begin), {}, trace_lane, m.column);
                parts.push_back({.columns = m.unit.head, .budget = m.head_promotions, .lane = lane});
                trace_round(RouteTraceKind::PrefillChunk, 1, m.unit.tail, static_cast<std::uint32_t>(m.unit.tail),
                            m.promotions, static_cast<std::uint32_t>(m.begin + m.unit.head), {}, trace_lane,
                            m.column + m.unit.head);
                parts.push_back({.columns = m.unit.tail, .budget = m.promotions, .lane = lane});
            } else {
                trace_round(RouteTraceKind::PrefillChunk, 1, m.unit.head, static_cast<std::uint32_t>(m.unit.head),
                            m.promotions, static_cast<std::uint32_t>(m.begin), {}, trace_lane, m.column);
                parts.push_back({.columns = m.unit.head, .budget = m.promotions, .lane = lane});
            }
            note_prompt_routes(lanes_[m.index], m.unit.head + m.unit.tail, m.column);
        }
        residency_->after_parts(s, parts);
        for (const Member& m : group) { seed_prompt_experts(lanes_[m.index]); }
        apply_vram_target(false);
    }
    std::vector<SequenceHandle> handles;
    for (const Member& m : group) { handles.push_back(handle(m.index)); }
    out.timing = timing_since(start);
    for (const Member& m : group) { lanes_[m.index].prefill_ns += out.timing.elapsed_ns(); }
    out.pending.emplace(ContractAccess::make_pending(this, ++next_transaction_, handles,
                                                     {pending_tokens_.data(), static_cast<std::size_t>(N)}, out.timing));
    mark_row_failures(*out.pending, {});
    plain_round_         = false;
    pending_transaction_ = next_transaction_;
    return out;
}

} // namespace infernix::models::qwen4::detail
