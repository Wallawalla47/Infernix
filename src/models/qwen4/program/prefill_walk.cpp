// The layer walk of Qwen4's prefill (docs/maintainer/qwen3_8-flash-next-design.md §19.3.8 F4):
// a span of consecutive streamed calls of one prompt runs layer-major, so each decoder layer's
// non-resident experts cross PCIe once per span instead of once per call. A chunk-major prompt of
// 4,096-token calls re-streams nearly every non-resident expert for every call (~51 GB at the x8
// link's 27.6 GB/s, ~1.8 s per call), more than the call's compute; a span of 16 calls streams them
// once and is bound by compute.
//
// The span keeps the prompt's call grid: chunk c of layer l reads exactly what the chunk-major
// call c reads at layer l (its own residual columns, and the layer's KV, GDN, PLE and QSA state
// after chunks 0..c-1), so every output bit equals the chunk-major prefill's. Only placement
// differs (resident, streamed or staged experts), which the MoE's arithmetic does not see. A
// layer's MoE runs once per group of consecutive chunks (walk_.groups, up to kWalkMoeColumns
// columns): its router, routed experts and combine act column by column, and its dense shared
// expert, whose projections pick their routes by width, gave each chunk's bits over a group of
// streamed chunks in every walk infernix_qwen4_forward_real_test --trim-last-layer runs, so
// on the exact routes grouping changes no bit either (a fast path that routes an expert job by its
// entry count gives a group's jobs the group's routes).
//
// The span's residual stream (BF16 [S*H, tokens]) and every chunk's staged io image live in the
// stream lease after the ring. Each advance_prefill call enqueues about one call's work (a few
// layers of every chunk) and synchronizes, so cancellation and other lanes interleave as between
// chunk-major calls; the walk's own state stays valid across them. A span ends before a call too
// narrow to stream (the prompt's last joins a span of one or more streamed calls as an MoE group of its own) and at kWalkMaxTokens. A prefix tap due at an inner chunk end is captured in place
// (walk_plan_taps): each layer's state is copied once the walk has enqueued that layer of the chunk,
// before the next chunk overwrites it, and the snapshot is committed after the span. Ending the span
// there instead would stream every non-resident expert once more per tap (a cold 128K prompt's taps
// took ~2.4 s, 14 %, that way).

// With resident experts (Qwen4-35B-A3B) nothing streams, and a prompt runs call by call. A call of kResidentWalkColumns or more beside a
// lane that decodes still walks, as a span of that one call: its layers are divided over several units, between which the Engine runs decode
// rounds. A 4,096-token call held them up for 122 ms, a narrower one costs the prompt more time (two of 2,048: 134 ms; RTX 5090). The area
// is a buffer of its own then.

#include "models/qwen4/program/program_impl.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace infernix::models::qwen4::detail {

namespace pc = runtime::prefix_cache;

namespace {

constexpr std::size_t kWalkAlign = 256;
// The narrowest prompt's last call that joins a span (walk_span_end).
constexpr std::uint32_t kWalkJoinMinTokens = 2;
constexpr std::uint32_t kBlock   = pc::kBlockTokens;

std::size_t walk_align(std::size_t bytes) { return (bytes + kWalkAlign - 1) / kWalkAlign * kWalkAlign; }

} // namespace

std::size_t ProgramImpl::walk_bytes(std::uint32_t tokens, std::size_t chunks) const noexcept {
    // The residual stream, every chunk's io image, and an MoE group's input (xm BF16 [H, columns],
    // inject FP32 [S, columns]).
    const std::size_t moe = static_cast<std::size_t>(walk_moe_columns()) * (2ULL * c_.hidden_size + 4ULL * c_.hc.streams);
    return walk_align(2ULL * static_cast<std::size_t>(width_) * tokens) + chunks * walk_align(io_layout_.bytes) +
           walk_align(moe);
}

// The exclusive end of the span that starts at lane.next_call; lane.next_call when the call runs
// chunk-major. Lends the stream lease (with the walk's area) when none is held, or lends it again
// with the area when the held one has none for the span (another lane's chunk-major calls lent
// it). Another prefilling lane waits while the span runs (context_blocks), so two long prompts
// walk span by span instead of both re-streaming every expert per call.
std::size_t ProgramImpl::walk_span_end(const Lane& lane, std::uint32_t index) {
    const std::size_t first = lane.next_call;
    if (walks_resident() && !walk_.active && lane.calls[first] - lane.state_tokens >= kResidentWalkColumns && decoding_besides(index) &&
        !pair_ready(lane) && ablation_pending_count(lane, lane.state_tokens, lane.calls[first]) <= static_cast<std::size_t>(kGateProbeColumns)) {
        return first + 1;
    }
    if (!expert_stream_ || residency_->frames() == 0 || walk_.active || c_.loops()) { return first; }
    std::size_t end     = first;
    std::uint32_t from  = lane.state_tokens;
    std::uint32_t total = 0;
    // --dynamic-ablation: the span holds at most kGateProbeColumns unread user messages' ends (gate_probe_'s columns;
    // ablation_fit_call gave no call more), whose gate scores walk_step reads once the span ends (walk_probe_plan).
    std::size_t probes  = 0;
    const auto probe_fits = [&](std::uint32_t to) {
        return probes + ablation_pending_count(lane, from, to) <= static_cast<std::size_t>(kGateProbeColumns);
    };
    std::vector<std::uint32_t> tokens{0}; // tokens of the span [first, first + i)
    while (end < lane.calls.size()) {
        const std::uint32_t width = lane.calls[end] - from;
        if (width < static_cast<std::uint32_t>(kStreamMinColumns) || total + width > kWalkMaxTokens ||
            !probe_fits(lane.calls[end])) {
            break;
        }
        probes += ablation_pending_count(lane, from, lane.calls[end]);
        total += width;
        from = lane.calls[end];
        ++end;
        tokens.push_back(total);
    }
    // One streamed call alone does not walk: it keeps its gated stream and copy-ahead. With the prompt's narrow
    // last call after it, the two walk: as its own call the last one stages its misses again right after the
    // streamed call (FP4-Local pp16413, a 29-token last call after 16,384 tokens: 299 ms, mostly CPU-served
    // misses; walked 6,999 -> 7,684 tok/s, 2026-10-30; pp4125 on IQ3_S and Dense8 1.000x, 2026-10-27).
    // A span's calls stream their experts once, as one call of their summed width would: it walks only from that
    // width's stream boundary (stream_min_columns; FP4-Local's 16-bit route assists calls to 575 columns, §19.3.50),
    // so a call of 256-575 columns before the prompt's narrow last one stays CPU-assisted.
    if (total < static_cast<std::uint32_t>(stream_min_columns())) { return first; }
    const bool one_then_last = end - first == 1U && end + 1 == lane.calls.size() && lane.calls[end] - from >= kWalkJoinMinTokens;
    if (end - first < 2U && !one_then_last) { return first; }
    // Within the CPU split's width that one call stays chunk-major: its gated stream copies only what it routes and the
    // CPU serves the rest, where a walk streams every expert a layer lacks, from the SSD too. An agent turn that does
    // not echo its reply has this shape (a few thousand tokens and the generation opener's last call): prefill of 600-
    // 3,000 new tokens took 0.40-0.93x the walk's time on Dense8 and FP4-Local (issue #77, design §19.3.42), and
    // 0.54-0.96x on IQ3_S (2026-12-03).
    if (one_then_last && split_policy_ && options_.prefill_cpu_split &&
        total <= static_cast<std::uint32_t>(split_columns())) {
        return first;
    }
    // The prompt's last call, too narrow to stream, joins a
    // span of streamed calls (as its own MoE group, walk_begin), so its experts are read from the span's ring
    // instead of being staged again right after it. It also puts a divergence inside that last call (a /v1/decide
    // fan-out's questions) inside a running span, where a sibling cannot coalesce (prefix_await_sibling). pp16413:
    // IQ3_S +4.1 %, Dense8 +0.06 % (2026-10-28). A one-token last call stays its own call, so the span ends at a
    // divergence one token before the prompt's end and a sibling coalesces there (test_decide_real's coalesce).
    // (It once also gave wrong bits as a walk chunk, run as a decode call; streamed calls now run eagerly at any
    // width, Forward::begin_call, candidates SA-12.)
    if (end + 1 == lane.calls.size() && lane.calls[end] - from >= kWalkJoinMinTokens &&
        total + (lane.calls[end] - from) <= kWalkMaxTokens && probe_fits(lane.calls[end])) {
        total += lane.calls[end] - from;
        ++end;
        tokens.push_back(total);
    }
    if (end - first < 2) { return first; }
    // The span's MoE groups and the wide arena they plan, decided before its lease is taken (walk_begin groups the
    // span again by the same budget). Off the fixed budget (free cache resume), a held lease too small for them first
    // groups the span within it.
    std::vector<std::int32_t> widths;
    for (std::size_t i = 1; i < tokens.size(); ++i) { widths.push_back(static_cast<std::int32_t>(tokens[i] - tokens[i - 1])); }
    const std::int32_t cells = mtp_ ? *std::max_element(widths.begin(), widths.end()) + 1 : 0;
    const auto span_need     = [&](std::size_t budget) {
        walk_span_budget_ = budget;
        return planner_ ? planned_walk(widths, walk_groups(widths, budget), cells) + kWideSlack : std::size_t{0};
    };
    // A span of chunks the static arena holds (none past its columns) opens no wide scope: its groups' MoE runs in the
    // static arena, so they are grouped by its capacity and lend nothing.
    const bool narrow     = *std::max_element(widths.begin(), widths.end()) <= plan_.static_columns;
    std::size_t walk_wide = 0;
    if (narrow) {
        (void)span_need(work_capacity_ > kWideSlack ? work_capacity_ - kWideSlack : 0); // sets the groups' budget
    } else {
        walk_wide = span_need(walk_budget());
    }
    if (!narrow && stream_lease_.valid() && walk_wide > stream_wide_bytes_) {
        const std::size_t held = options_.free_cache_resume && stream_wide_bytes_ > kWideSlack
                                     ? span_need(stream_wide_bytes_ - kWideSlack)
                                     : walk_wide;
        if (held <= stream_wide_bytes_) {
            walk_wide = held;
        } else {
            walk_wide = span_need(walk_budget());
            return_stream_lease(); // between calls nothing reads it: it is lent again with room for the span
        }
    }
    if (stream_lease_.valid() && walk_bytes(tokens[2], 2) > stream_walk_bytes_) {
        // Between calls nothing reads the lease; its frames go back and come out again with the area.
        return_stream_lease();
    }
    if (!stream_lease_.valid()) {
        // Sized for the prompt's largest span: as many tokens as remain (at most the cap) in calls
        // of the configured chunk, plus a remainder call.
        const std::uint32_t remaining = std::min(lane.prefill_end - lane.state_tokens, kWalkMaxTokens);
        const std::size_t chunks      = remaining / static_cast<std::uint32_t>(chunk_) + 2;
        if (!stream_chunk(static_cast<std::int32_t>(lane.calls[first] - lane.state_tokens),
                          walk_bytes(remaining, chunks), walk_wide)) {
            return first;
        }
    }
    while (end - first >= 2 && walk_bytes(tokens[end - first], end - first) > stream_walk_bytes_) { --end; }
    return end - first >= 2 ? end : first;
}

void ProgramImpl::walk_begin(Lane& lane, std::uint32_t index, std::size_t end) {
    const cudaStream_t s = device_.stream;
    walk_abandon_taps(walk_); // an earlier span's, left by a failure (none after a completed one)
    walk_                = LayerWalk{};
    walk_.lane           = index;
    walk_.first_call     = lane.next_call;
    walk_.end_call       = end;
    const std::size_t n  = end - lane.next_call;
    std::int32_t begin = static_cast<std::int32_t>(lane.state_tokens), offset = 0;
    for (std::size_t c = lane.next_call; c < end; ++c) {
        const auto width = static_cast<std::int32_t>(lane.calls[c]) - begin;
        walk_.begins.push_back(begin);
        walk_.widths.push_back(width);
        walk_.offsets.push_back(offset);
        begin += width;
        offset += width;
    }
    walk_.io_stride      = walk_align(io_layout_.bytes);
    walk_.residual_bytes = walk_align(2ULL * static_cast<std::size_t>(width_) * static_cast<std::size_t>(offset));
    walk_.moe_offset     = walk_.residual_bytes + n * walk_.io_stride;
    // MoE groups (walk_groups), by the budget walk_span_end planned the span's wide arena with.
    const std::int32_t widest = *std::max_element(walk_.widths.begin(), walk_.widths.end());
    walk_.groups              = walk_groups(walk_.widths, walk_span_budget_);
    walk_.layers_per_step =
        static_cast<std::uint32_t>((c_.num_hidden_layers + n - 1) / n); // about one call's work per step
    walk_.mtp.assign(n, std::nullopt);
    walk_.vision.assign(n, std::nullopt);
    walk_.mtp_vision.assign(n, {});
    walk_probe_plan(lane);
    // The pinned image first (an allocation that fails under host RAM pressure), then the taps, which open staged
    // captures: one that fails part-way gives back those it opened.
    if (walk_host_.size() < n * walk_.io_stride) {
        walk_host_     = PinnedHostBuffer(n * walk_.io_stride);
        walk_prefetch_ = WalkPrefetch{};
    }
    try {
        walk_plan_taps(walk_, lane);
    } catch (...) {
        walk_abandon_taps(walk_);
        throw;
    }
    walk_.dflash_frontier = lane.dflash_frontier;
    walk_.host_slot = host_lanes_[0] = static_cast<std::int32_t>(index);
    walk_.active = true;

    auto* io        = static_cast<std::byte*>(io_device_.p);
    auto* area      = walk_area();
    auto* host_area = static_cast<std::byte*>(walk_host_.data());
    // A tensor (or word pointer) into the io image, moved to chunk c's copy.
    const auto rebase = [&](const void* p, std::byte* slot) -> std::byte* {
        const auto* b = static_cast<const std::byte*>(p);
        return b >= io && b < io + io_layout_.bytes ? slot + (b - io) : const_cast<std::byte*>(b);
    };
    const auto rebase_tensor = [&](Tensor t, std::byte* slot) {
        if (t.data != nullptr) { t.data = rebase(t.data, slot); }
        return t;
    };
    if (cpu_service_) { cpu_service_->wake(); }
    settle_round(); // a deferred update precedes the next forward
    if (walks_resident()) {
        residency_->before_round(s, /*landing=*/false, /*walking=*/false);
    } else {
        residency_->before_round(s, /*landing=*/false, /*walking=*/false, kStreamReadSlots);
        expert_stream_->begin(ring_span(), residency_->host_table(), s, /*gated=*/false, /*ssd=*/true);
        tier_losses_at_span_ = tier_losses();
    }
    // The first span's later chunks read their n-gram rows here, chunk by chunk: a worker reading them
    // while chunk 0 ran (candidates §8.3 GX-08) measured flat (prefill is compute-bound; removed 2026-10-28).
    for (std::size_t c = 0; c < n; ++c) {
        const std::int32_t b = walk_.begins[c], w = walk_.widths[c];
        // Rows the previous span prefetched already stand at this chunk's slot.
        const bool prefetched = walk_prefetched(index, walk_.first_call, c, b, w);
        {
            const nvtx::ScopedRange rows_range(nvtx::Name::PrefillPleRows, nvtx::Category::Prefill,
                                               static_cast<std::uint64_t>(w));
            stage_sequence(index, b, w, lane.history, !prefetched);
        }
        std::optional<execution::MtpChunk> chunk = stage_mtp_chunk(lane, index, b, w);
        const execution::VisionInput* vision     = stage_vision(lane, static_cast<std::uint32_t>(b), w);
        std::byte* host_slot = host_area + c * walk_.io_stride;
        std::byte* slot      = area + walk_.residual_bytes + c * walk_.io_stride;
        // The chunk's own n-gram rows and the words after the rows (io_tail): the layout's other rows are the widest
        // call's.
        const std::size_t head = io_prefix(w);
        if (prefetched) {
            std::memcpy(host_slot, io_host_.data(), io_layout_.ngram);
            ++walk_prefetched_chunks_;
        } else {
            std::memcpy(host_slot, io_host_.data(), head);
        }
        std::memcpy(host_slot + io_tail(), static_cast<const std::byte*>(io_host_.data()) + io_tail(),
                    io_layout_.bytes - io_tail());
        upload_pinned(slot, host_slot, head, s); // not behind the ring's copies (W7)
        upload_pinned(slot + io_tail(), host_slot + io_tail(), io_layout_.bytes - io_tail(), s);
        if (chunk) {
            chunk->ids              = rebase_tensor(chunk->ids, slot);
            chunk->positions        = rebase_tensor(chunk->positions, slot);
            chunk->rope_positions   = reinterpret_cast<std::int32_t*>(rebase(chunk->rope_positions, slot));
            chunk->block_start_rope = reinterpret_cast<std::int32_t*>(rebase(chunk->block_start_rope, slot));
            if (chunk->vision != nullptr) {
                const std::int32_t cells     = (chunk->prepend ? 1 : 0) + chunk->columns;
                const std::int32_t subchunks = (cells + execution::kMtpChunkColumns - 1) / execution::kMtpChunkColumns;
                auto& copies                 = walk_.mtp_vision[c];
                copies.assign(chunk->vision, chunk->vision + subchunks);
                for (auto& input : copies) { input.columns = rebase_tensor(input.columns, slot); }
                chunk->vision = copies.data();
            }
            walk_.mtp[c] = *chunk;
        }
        if (vision != nullptr) {
            walk_.vision[c] = execution::VisionInput{vision->embeddings, rebase_tensor(vision->columns, slot)};
        }
        // The chunk's embedding and first layer run while the host stages the next chunk (its MoE
        // once its group's last chunk is staged).
        const WideWork wide(*this, widest, testing::WideSite::WalkSpan, planned_walk());
        wide_scope_.inner = std::max(widest, walk_widest_group());
        walk_mixer(c, 0);
        for (std::size_t g = 0; g < walk_.groups.size(); ++g) {
            if (walk_.groups[g].second == c + 1) { walk_moe(g, 0); }
        }
    }
    walk_.next_layer = 1;
    walk_prefetch_   = WalkPrefetch{}; // consumed; the slots now hold this span's chunks
    ++walk_spans_;
    walk_calls_ += n;
}

// --dynamic-ablation in a walk: a span runs layer-major, so its chunks' hidden states at the lane's unread user
// messages' ends are all read once the span ends, and the gate decides there (walk_step), as a chunk-major call's probe
// decides after the call. A cut then restarts from the deepest cut state, as after a chunk-major call; what it adds is
// the stock work on the span's chunks after the deciding turn's (at most one span, kWalkMaxTokens). Ending each span at
// the chunk of the first unread end instead would cost every undecided prompt with ends inside it another span's expert
// stream per end (most requests stay stock).
void ProgramImpl::walk_probe_plan(const Lane& lane) {
    const std::size_t n = walk_.widths.size();
    walk_.probe_columns.assign(n, {});
    walk_.probe_first.assign(n, 0);
    walk_.probe_rows.assign(n, {});
    walk_.probes = 0;
    if (gate_ == nullptr || !lane.ablation.undecided()) { return; }
    const AblationGate& g = lane.ablation;
    for (std::size_t c = 0; c < n; ++c) {
        const auto b = static_cast<std::uint32_t>(walk_.begins[c]), e = b + static_cast<std::uint32_t>(walk_.widths[c]);
        walk_.probe_first[c] = walk_.probes;
        for (std::size_t t = g.first; t < g.turns.size(); ++t) {
            if (g.turns[t].position >= b && g.turns[t].position < e) {
                walk_.probe_columns[c].push_back(static_cast<std::int32_t>(g.turns[t].position - b));
            }
        }
        walk_.probes += walk_.probe_columns[c].size();
        if (!walk_.probe_columns[c].empty()) { walk_.probe_rows[c].assign(c_.stored_layers(), 0); }
    }
    if (walk_.probes > static_cast<std::size_t>(kGateProbeColumns)) {
        throw std::logic_error("Qwen4: a layer walk's span holds more unread user messages' ends than the gate probe "
                               "reads (walk_span_end did not end it)");
    }
    if (g.turns[g.first].position <static_cast<std::uint32_t>(walk_.begins.front())) {
        throw std::logic_error("Qwen4: a layer walk starts past a user message's end the gate has not read");
    }
}

std::uint64_t ProgramImpl::window_key() const noexcept {
    std::uint64_t h = 1469598103934665603ULL; // FNV-1a over the window's token ids
    for (const std::int32_t t : window_) {
        h ^= static_cast<std::uint32_t>(t);
        h *= 1099511628211ULL;
    }
    return h;
}

bool ProgramImpl::walk_prefetched(std::uint32_t index, std::size_t first_call, std::size_t c, std::int32_t begin,
                                  std::int32_t width) {
    const WalkPrefetch& f = walk_prefetch_;
    if (!f.valid || f.lane != index || f.first_call != first_call || c >= f.widths.size() || f.begins[c] != begin ||
        f.widths[c] != width) {
        return false;
    }
    ngram_window(lanes_[index].history, begin, width);
    return window_key() == f.keys[c];
}

// Reads up to `chunks` more chunks of the span after the current one (calls from walk_.end_call, as
// walk_span_end would group them) into walk_host_'s slots. Only after the span's first device
// synchronization: until then its own slots may still be uploading.
void ProgramImpl::walk_prefetch_rows(Lane& lane, std::uint32_t index, std::size_t chunks) {
    WalkPrefetch& f = walk_prefetch_;
    if (!f.valid || f.lane != index || f.first_call != walk_.end_call) {
        f            = WalkPrefetch{};
        f.valid      = true;
        f.lane       = index;
        f.first_call = walk_.end_call;
    }
    const std::size_t slots = walk_host_.size() / walk_.io_stride;
    std::uint32_t tokens    = 0;
    for (const auto w : f.widths) { tokens += static_cast<std::uint32_t>(w); }
    for (std::size_t added = 0; added < chunks && !f.done; ++added) {
        const std::size_t k = f.widths.size(), call = f.first_call + k;
        if (k >= slots || call >= lane.calls.size()) {
            f.done = true;
            break;
        }
        const std::uint32_t from  = lane.calls[call - 1];
        const std::uint32_t width = lane.calls[call] - from;
        // A narrow call joins only as the prompt's last, after a streamed call (walk_span_end).
        const bool narrow_last = call + 1 == lane.calls.size() && k >= 1 && width >= kWalkJoinMinTokens;
        if ((width < static_cast<std::uint32_t>(kStreamMinColumns) && !narrow_last) || tokens + width > kWalkMaxTokens) {
            f.done = true;
            break;
        }
        const nvtx::ScopedRange rows_range(nvtx::Name::PrefillPleRows, nvtx::Category::Prefill,
                                           static_cast<std::uint64_t>(width));
        ngram_window(lane.history, static_cast<std::int32_t>(from), static_cast<std::int32_t>(width));
        auto* slot = static_cast<std::byte*>(walk_host_.data()) + k * walk_.io_stride;
        read_ngram_to(lane, static_cast<std::int32_t>(width), slot + io_layout_.ngram);
        f.begins.push_back(static_cast<std::int32_t>(from));
        f.widths.push_back(static_cast<std::int32_t>(width));
        f.keys.push_back(window_key());
        tokens += width;
    }
}

// Chunk c's call as the Forward reads it.
execution::ForwardBatch ProgramImpl::walk_batch(std::size_t c) {
    std::byte* slot      = walk_area() + walk_.residual_bytes + c * walk_.io_stride;
    const std::int32_t w = walk_.widths[c];
    execution::ForwardBatch fb = io_batch(slot, 1, w, 1);
    fb.host_slots      = std::span<const std::int32_t>(&walk_.host_slot, 1);
    fb.host_table_rows = fb.host_slots;
    fb.mtp_chunk       = walk_.mtp[c] ? &*walk_.mtp[c] : nullptr;
    fb.vision          = walk_.vision[c] ? &*walk_.vision[c] : nullptr;
    // Chunk 0 waits per layer for the lane's restore and in-flight capture. Resolved here, not at the
    // walk's start: the walk spans engine steps, and a poll between them retires a landed batch and
    // frees its events (a landed batch needs no wait). A later chunk waits per layer for the tap
    // captured at the previous chunk's end, whose copy of that layer is enqueued by then.
    if (c == 0) {
        fb.layer_waits = prefix_waits(lanes_[walk_.lane]);
    } else if (walk_.taps[c - 1].staged != 0) {
        fb.layer_waits[1] = prefix_->staged_events(walk_.taps[c - 1].staged);
    }
    fb.stream         = !walks_resident();
    fb.release_stream = fb.stream && c + 1 == walk_.widths.size();
    fb.stream_whole   = fb.stream && tier_losses() == tier_losses_at_span_;
    if (scoring_) { // a scored prompt's (causal_score)
        fb.residual_out = score_residuals(walk_.begins[c], w);
        set_hidden_capture(fb, walk_.begins[c], w);
    } else if (!walk_.probe_columns.empty() && !walk_.probe_columns[c].empty()) { // --dynamic-ablation's probe
        const std::vector<std::int32_t>& columns = walk_.probe_columns[c];
        const auto L       = static_cast<std::int32_t>(c_.stored_layers());
        const std::size_t H = c_.hidden_size;
        fb.hidden_out      = Tensor(static_cast<std::byte*>(gate_probe_.p) + walk_.probe_first[c] * L * H * 2ULL,
                                    DType::BF16, {static_cast<std::int32_t>(H), L * static_cast<std::int32_t>(columns.size())});
        fb.hidden_columns  = columns;
        fb.hidden_rows     = &walk_.probe_rows[c];
    }
    return fb;
}

// The residual columns of chunks [first, end) (consecutive in the area).
Tensor ProgramImpl::walk_residual(std::size_t first, std::size_t end) {
    const std::int32_t columns = walk_.offsets[end - 1] + walk_.widths[end - 1] - walk_.offsets[first];
    return Tensor(walk_area() + 2ULL * static_cast<std::size_t>(width_) * static_cast<std::size_t>(walk_.offsets[first]),
                  DType::BF16, {width_, columns});
}

// Layer l of chunk c up to its MoE (with the embedding before layer 0): the MoE input and inject
// weights go to its columns of the group's area.
void ProgramImpl::walk_mixer(std::size_t c, std::uint32_t l) {
    std::size_t g = 0;
    while (walk_.groups[g].second <= c) { ++g; }
    const auto first        = static_cast<std::size_t>(walk_.offsets[c] - walk_.offsets[walk_.groups[g].first]);
    const std::int32_t w    = walk_.widths[c];
    const std::int32_t H    = static_cast<std::int32_t>(c_.hidden_size), S = static_cast<std::int32_t>(c_.hc.streams);
    std::byte* moe          = walk_area() + walk_.moe_offset;
    std::byte* inject_base  = moe + walk_align(static_cast<std::size_t>(walk_moe_columns()) * 2ULL * H);
    Tensor xm(moe + first * 2ULL * H, DType::BF16, {H, w});
    Tensor inject(inject_base + first * 4ULL * S, DType::FP32, {S, w});
    execution::ForwardBatch fb = walk_batch(c);
    Tensor residual            = walk_residual(c, c + 1);
    forward_->begin_call(fb, nullptr);
    if (l == 0) { forward_->embed(fb, residual); }
    const std::optional<execution::MixerCapture> capture = dflash2_walk_capture(c);
    if (walk_kv_only(g, l)) {
        forward_->layer_kv_only(l, fb, residual, inject, capture ? &*capture : nullptr);
    } else {
        forward_->layer_mixer(l, fb, residual, xm, inject, capture ? &*capture : nullptr);
    }
    walk_capture(walk_, c, l); // the layer's state (the MoE writes none) at the chunk's end
}

// ZC-01: with the last layer trimmed (walk_moe's `kept`), a group before the span's last runs no MoE there and no one
// reads its chunks' final residuals, so a QSA last layer writes only their K/V, pooled keys and tails
// (Forward::layer_kv_only: layer_mixer's bytes). The last group's attention outputs feed its MoE (the kept columns'
// shared expert and, on routes that go by width, their experts' routes: TrimmedCall), so they run whole.
bool ProgramImpl::walk_kv_only(std::size_t g, std::uint32_t l) const {
    if (l + 1 != c_.num_hidden_layers || !trims_last_layer() || c_.layer_types[l] == MixerKind::Gdn ||
        walk_.groups[g].second == walk_.widths.size()) {
        return false;
    }
    // A chunk the gate probes reads the last layer's MoE input (Forward::capture_hidden): its group runs layer_mixer.
    for (std::size_t c = walk_.groups[g].first; c < walk_.groups[g].second; ++c) {
        if (!walk_.probe_columns.empty() && !walk_.probe_columns[c].empty()) { return false; }
    }
    return forward_->last_layer_kept(walk_.widths.back()) > 0;
}

std::size_t ProgramImpl::planned_walk() const {
    std::int32_t cells = 0;
    for (const auto& chunk : walk_.mtp) {
        if (chunk) { cells = std::max(cells, (chunk->prepend ? 1 : 0) + chunk->columns); }
    }
    return planned_walk(walk_.widths, walk_.groups, cells);
}

std::size_t ProgramImpl::planned_walk(std::span<const std::int32_t> widths,
                                      std::span<const std::pair<std::size_t, std::size_t>> groups,
                                      std::int32_t cells) const {
    if (!planner_ || widths.empty()) { return 0; }
    // Every step begins its call (begin_call resets the arena): a chunk's embedding and layer mixers, a group's MoE,
    // a chunk's finish (its MTP cells, and the logits of the prompt's last chunk).
    const std::int32_t widest = *std::max_element(widths.begin(), widths.end());
    std::size_t most = std::max(planner_->plan_walk_mixer(widest), planner_->plan_walk_finish(widest, cells, true));
    for (const auto& [first, end] : groups) {
        std::int32_t columns = 0;
        for (std::size_t c = first; c < end; ++c) { columns += widths[c]; }
        if (columns > 0) { most = std::max(most, planner_->plan_walk_moe(columns)); }
    }
    return most;
}

std::vector<std::pair<std::size_t, std::size_t>> ProgramImpl::walk_groups(std::span<const std::int32_t> widths,
                                                                          std::size_t budget) const {
    std::vector<std::pair<std::size_t, std::size_t>> groups;
    const std::size_t n = widths.size();
    for (std::size_t c = 0; c < n;) {
        std::size_t e        = c + 1;
        std::int32_t columns = widths[c];
        while (planner_ && e < n && widths[e] >= kStreamMinColumns && columns + widths[e] <= kWalkMoeColumns &&
               planner_->plan_walk_moe(columns + widths[e]) <= budget) {
            columns += widths[e];
            ++e;
        }
        groups.emplace_back(c, e);
        c = e;
    }
    return groups;
}

std::size_t ProgramImpl::walk_budget() const {
    if (!options_.free_cache_resume) { return walk_budget_; }
    return walk_room(residency_->lendable_bytes());
}

std::int32_t ProgramImpl::walk_widest_group() const noexcept {
    std::int32_t widest = 0;
    for (const auto& [first, end] : walk_.groups) {
        if (end > first) {
            widest = std::max(widest, walk_.offsets[end - 1] + walk_.widths[end - 1] - walk_.offsets[first]);
        }
    }
    return widest;
}

// Layer l's MoE over group g's chunks, then (the last layer) each chunk's MTP cells and, for the
// prompt's last chunk, the logits.
void ProgramImpl::walk_moe(std::size_t g, std::uint32_t l) {
    const auto [first, end]    = walk_.groups[g];
    const std::uint32_t L      = c_.num_hidden_layers;
    const std::int32_t H       = static_cast<std::int32_t>(c_.hidden_size), S = static_cast<std::int32_t>(c_.hc.streams);
    Tensor residual            = walk_residual(first, end);
    const std::int32_t columns = residual.ne[1];
    std::byte* moe             = walk_area() + walk_.moe_offset;
    Tensor xm(moe, DType::BF16, {H, columns});
    Tensor inject(moe + walk_align(static_cast<std::size_t>(walk_moe_columns()) * 2ULL * H), DType::FP32, {S, columns});
    // The group's last chunk's call opens it (its release_stream ends the span's last layer copies);
    // the route log keeps that chunk's columns, the span's last as walk_step downloads them.
    const execution::ForwardBatch fb = walk_batch(end - 1);
    // YC-01 (forward_call's trim): the last layer's MoE only over the span's last chunk's trailing columns
    // (Forward::last_layer_kept of its width), as the untrimmed walk's MoE over the group gives them: its dense shared
    // expert over the group, its routed experts on the group call's routes (TrimmedCall); no other final residual is
    // read, so earlier groups run no MoE in the last layer. The span's last chunk still opens the layer's stream
    // release. The kept columns' router takes the form the group's takes (Forward::last_layer_kept goes by the last
    // chunk's width) because a group of several chunks holds chunks of kStreamMinColumns or more only (walk_groups;
    // a narrower last chunk is a group of its own).
    static_assert(kStreamMinColumns >= execution::kRouterMmaMinColumns,
                  "a walk group of several chunks must take the router's MMA form in each of its chunks");
    const std::int32_t last_width = walk_.widths.back();
    const std::int32_t kept       = l + 1 == L && trims_last_layer() ? forward_->last_layer_kept(last_width) : 0;
    if (kept > 0) {
        if (end == walk_.widths.size()) {
            const std::int32_t chunk = walk_.offsets[end - 1] - walk_.offsets[first];
            const std::int32_t at    = chunk + last_width - kept;
            Tensor xm_kept(moe + static_cast<std::size_t>(at) * 2ULL * H, DType::BF16, {H, kept});
            Tensor inject_kept(moe + walk_align(static_cast<std::size_t>(walk_moe_columns()) * 2ULL * H) +
                                   static_cast<std::size_t>(at) * 4ULL * S,
                               DType::FP32, {S, kept});
            Tensor residual_kept = walk_residual(end - 1, end).slice(1, last_width - kept, kept);
            forward_->begin_call(fb, nullptr);
            forward_->layer_moe(l, fb, xm_kept, inject_kept, residual_kept, last_width, last_width - kept, execution::CallChunks{},
                                execution::TrimmedCall{.shared = &xm, .routes = &xm});
        }
    } else {
        forward_->begin_call(fb, nullptr);
        forward_->layer_moe(l, fb, xm, inject, residual, walk_.widths[end - 1]);
    }
    if (dflash2_) { dflash2_walk_features(first, end, l, residual); }
    if (l + 1 < L) { return; }
    const bool prompt_end = walk_.end_call == lanes_[walk_.lane].calls.size();
    // A scored prompt keeps no generated token: its last chunk projects no head either (the lossless route keeps it;
    // candidates RX-304).
    const bool headless = scoring_ && !c_.lossless;
    for (std::size_t c = first; c < end; ++c) {
        const bool logits_here = prompt_end && c + 1 == walk_.widths.size() && !headless;
        Tensor logits                 = head_logits(1);
        execution::ForwardBatch chunk = walk_batch(c);
        Tensor chunk_residual         = walk_residual(c, c + 1);
        forward_->begin_call(chunk, logits_here ? &logits : nullptr);
        // DSpine2's drafter reads the final mixer's output at the prompt's last token too.
        const std::optional<execution::MixerCapture> capture = dflash2_walk_capture(c);
        forward_->finish(chunk, chunk_residual, logits_here ? &logits : nullptr, capture ? &*capture : nullptr);
        if (logits_here) { round_logits(1, device_.stream); }
        walk_capture(walk_, c, L); // the chunk's end in the MTP block
    }
}

// A prefix tap due at chunk c's end (walk_plan_taps): copies its state of layer `layer` (L: the MTP
// block) once the walk has enqueued that layer of the chunk, before the next chunk overwrites it.
void ProgramImpl::walk_capture(const LayerWalk& walk, std::size_t c, std::uint32_t layer) {
    const LayerWalk::Tap& tap = walk.taps[c];
    if (tap.staged == 0) { return; }
    const Lane& lane = lanes_[walk.lane];
    std::optional<DeviceKVPageHandle> tail_page;
    if (tap.frontier % kBlock != 0) { tail_page = lane.pages.at(tap.frontier / kBlock - lane.prefix.page_base).handle(); }
    prefix_->capture_group(tap.staged, layer, walk.lane, tap.frontier, tail_page, device_.stream);
}

void ProgramImpl::walk_plan_taps(LayerWalk& walk, Lane& lane) {
    const std::size_t n = walk.widths.size();
    walk.taps.assign(n, {});
    if (!prefix_ || !lane.prefix.reuse) { return; }
    // As prefix_after_prefill_call after each inner call of a chunk-major prefill: the taps due at the
    // chunk's end are realized there, and captured when the lineage's deepest snapshot is a block back.
    std::uint32_t deepest = lane.prefix.deepest;
    for (std::size_t c = 0; c + 1 < n; ++c) {
        const std::uint32_t B = lane.calls[walk.first_call + c];
        bool boundary = false, forward = false;
        if (!prefix_take_taps(lane, B, walk.first_call + c + 1, boundary, forward) ||
            !prefix_tap_far_enough(deepest, B, forward) || (lane.ablation.cut() && B < kBlock)) {
            continue;
        }
        const bool tail   = B % kBlock != 0;
        // A tap is a deeper state of the path: on a shortage of Host room its lineage's source gives way.
        std::optional<pc::SnapshotRef> source;
        std::span<const TokenId> continuation;
        if (lane.prefix.resume && prefix_->index().valid(*lane.prefix.resume)) {
            source                   = *lane.prefix.resume;
            const std::uint32_t from = prefix_->index().snapshot(*source).frontier;
            if (from < B) { continuation = std::span<const TokenId>(lane.history.data() + from, B - from); }
        }
        const auto staged = prefix_->open_staged_capture(tail, prefix_->index().estimate_priority(deepest, B, tail, lane.prefix.path),
                                                         source, continuation);
        if (!staged) {
            prefix_retry_tap(lane, B, forward); // no Host room now: due again at the next chunk's end
            continue;
        }
        walk.taps[c] = {B, boundary ? pc::SnapshotKind::Boundary : pc::SnapshotKind::Tap, *staged};
        deepest      = B;
    }
}

void ProgramImpl::walk_commit_taps(LayerWalk& walk, Lane& lane) {
    try {
        for (LayerWalk::Tap& tap : walk.taps) {
            if (tap.staged == 0) { continue; }
            // The blocks up to the tap first, as after its chunk-major call (its anchor is the last).
            prefix_publish(lane, tap.frontier);
            if (lane.prefix.path.size() < tap.frontier / kBlock) {
                prefix_->abandon_staged_capture(std::exchange(tap.staged, 0));
                continue;
            }
            // Every cell up to the span's end is written (the prompt continues past each inner chunk).
            prefix::PrefixCache::Capture capture =
                prefix_capture_at(lane, tap.frontier, tap.kind, false, lane.mtp_live);
            // Its DFlash2 ring was copied during the span, before the span's context reached the ring.
            capture.meta.draft_frontier = std::min(capture.meta.draft_frontier, walk.dflash_frontier);
            const std::uint64_t id      = capture.id;
            // The staged image is the capture's from here (commit_staged_capture returns it on its own failure).
            prefix_->commit_staged_capture(std::exchange(tap.staged, 0), std::move(capture));
            prefix_captured(lane, id, tap.frontier);
            prefix_write_through(lane, tap.frontier); // the blocks below it are reachable from a snapshot now
        }
    } catch (...) {
        walk_abandon_taps(walk);
        throw;
    }
}

void ProgramImpl::walk_abandon_taps(LayerWalk& walk) noexcept {
    for (LayerWalk::Tap& tap : walk.taps) {
        if (tap.staged != 0) { prefix_->abandon_staged_capture(std::exchange(tap.staged, 0)); }
    }
}

void ProgramImpl::walk_enqueue(std::uint32_t to_layer) {
    require_tier_round();
    for (std::uint32_t l = walk_.next_layer; l < to_layer; ++l) {
        // Host enqueue of one layer over the span's chunks (payload: the layer).
        const nvtx::ScopedRange layer_range(nvtx::Name::TextLayer, nvtx::Category::Prefill, l);
        for (std::size_t g = 0; g < walk_.groups.size(); ++g) {
            for (std::size_t c = walk_.groups[g].first; c < walk_.groups[g].second; ++c) { walk_mixer(c, l); }
            walk_moe(g, l);
        }
    }
    walk_.next_layer = std::max(walk_.next_layer, to_layer);
}

// The layers one walk step enqueues: about one call's work (walk_begin), or while another lane decodes,
// about kWalkStepTokensBesideDecode tokens' (at least one layer).
std::uint32_t ProgramImpl::walk_step_layers(std::uint32_t index) const noexcept {
    if (!decoding_besides(index)) { return walk_.layers_per_step; }
    std::uint64_t tokens = 0;
    for (const auto w : walk_.widths) { tokens += static_cast<std::uint64_t>(w); }
    const std::uint64_t layers =
        tokens == 0 ? 1
                    : static_cast<std::uint64_t>(c_.num_hidden_layers) * (walks_resident() ? kResidentWalkColumns : kWalkStepTokensBesideDecode) / tokens;
    return static_cast<std::uint32_t>(std::clamp<std::uint64_t>(layers, 1, walk_.layers_per_step));
}

PrefillProgress ProgramImpl::walk_step(Lane& lane, std::uint32_t index, Clock::time_point start) {
    const std::uint32_t L = c_.num_hidden_layers;
    std::uint32_t tokens  = 0;
    for (const auto w : walk_.widths) { tokens += static_cast<std::uint32_t>(w); }
    // The first step already ran layer 0 while staging.
    const std::uint32_t to =
        std::min(L, walk_.next_layer + walk_step_layers(index) - (walk_.steps == 0 ? 1U : 0U));
    if (walk_.steps > 0) {
        // A step boundary, before the step's calls: a decode or verification round of another lane
        // since the last step closed the tier's round when it settled, and the tier answers fetch
        // requests only while one is open (walk_begin's before_round opened the first step's).
        if (!walks_resident()) {
            wait_device(); // the boundary needs an idle device: that round's commit may still run
            residency_->tier_step(device_.stream);
        }
        if (cpu_service_) { cpu_service_->wake(); }
    }
    {
        const nvtx::ScopedRange step_range(nvtx::Name::PrefillChunk, nvtx::Category::Prefill,
                                           static_cast<std::uint64_t>(tokens));
        const std::int32_t widest = *std::max_element(walk_.widths.begin(), walk_.widths.end());
        const WideWork wide(*this, widest, testing::WideSite::WalkStep, planned_walk());
        wide_scope_.inner = std::max(widest, walk_widest_group());
        walk_enqueue(to);
    }
    ++walk_.steps;
    if (to < L) {
        // While the device runs this step, read the next span's n-gram rows (one span's chunks spread
        // over the remaining steps; ~35-70 ms of NVMe reads per 4,096-token chunk).
        if (walk_.steps > 1 && walk_.end_call < lane.calls.size()) {
            const std::size_t remaining = (L - to + walk_.layers_per_step - 1) / walk_.layers_per_step + 1;
            const std::size_t slots     = walk_host_.size() / walk_.io_stride;
            const std::size_t have      = walk_prefetch_.valid ? walk_prefetch_.widths.size() : 0;
            walk_prefetch_rows(lane, index, slots > have ? (slots - have + remaining - 1) / remaining : 0);
        }
        {
            const nvtx::ScopedRange wait_range(nvtx::Name::DeviceWait, nvtx::Category::Prefill);
            wait_device();
        }
        check_device_error();
        PrefillProgress out;
        out.summary                 = prefill_summary(lane);
        out.processed_prompt_tokens = 0;
        out.complete                = false;
        out.snapshot_published      = prefix_publications_observed(); // a tap of the span before this one landed
        out.timing = timing_since(start);
        lane.prefill_ns += out.timing.elapsed_ns();
        return out;
    }
    // The span is enqueued: the lane's state is at its end in every layer.
    const std::int32_t begin = walk_.begins.back(), width = walk_.widths.back();
    const bool last          = walk_.end_call == lane.calls.size();
    lane.state_tokens = lane.calls[walk_.end_call - 1];
    lane.next_call    = walk_.end_call;
    residency_->enqueue_route_download(device_.stream, width);
    if (!walks_resident() && !expert_stream_->end(device_.stream)) { expert_stream_->require_retired(); }
    if (dflash2_) { dflash2_walk_context(lane, index); }
    walk_.active   = false;
    host_lanes_[0] = static_cast<std::int32_t>(index);
    if (last && !prefilling_besides(index)) {
        return_stream_lease();
        return_wide_work();
    }
    walk_commit_taps(walk_, lane);
    prefix_after_prefill_call(lane, index, last);
    // --dynamic-ablation: the span's probes decide before anything is sampled (walk_probe_plan).
    if (walk_.probes != 0) {
        for (const auto& rows : walk_.probe_rows) {
            if (!rows.empty() && std::any_of(rows.begin(), rows.end(), [](std::uint8_t r) { return r != 1; })) {
                throw std::logic_error("Qwen4: a layer walk's gate probe rows were not captured once per layer");
            }
        }
        const std::size_t probes = std::exchange(walk_.probes, 0);
        if (ablation_read(lane, probes)) { // synchronizes the stream
            trace_round(RouteTraceKind::PrefillChunk, 1, width, tokens, 0, static_cast<std::uint32_t>(begin));
            apply_prompt_routes(lane, width, 0);
            walk_prefetch_ = WalkPrefetch{}; // read for the stock pass's call plan
            return ablation_restarted(lane, index, start);
        }
    }
    if (last && lane.vision) { vision_release(lane); }
    if (!last) {
        {
            const nvtx::ScopedRange wait_range(nvtx::Name::DeviceWait, nvtx::Category::Prefill);
            wait_device();
        }
        check_device_error();
        const nvtx::ScopedRange residency_range(nvtx::Name::PrefillResidency, nvtx::Category::Moe,
                                                static_cast<std::uint64_t>(width));
        // The route log holds the span's last chunk (every chunk routes nearly every expert).
        trace_round(RouteTraceKind::PrefillChunk, 1, width, tokens, 0, static_cast<std::uint32_t>(begin));
        apply_prompt_routes(lane, width, 0);
        apply_vram_target(false);
    }
    // A walk promotes no experts (its routes still count toward the cache's scores). Between spans
    // the stream lease holds most frames, so promotions would churn through the rest (~12,000
    // records, ~1.2 s of link per 64K span) and the next span would wait for them. After the
    // prompt they would fill the returned frames with the prompt's experts while the answer's own
    // staged misses land there anyway: 16 per layer and chunk measured slower than none for every
    // answer length (128K + 512 tokens: 23.16 -> 21.10 s; design §19.3.17).
    // --dynamic-ablation: every chunk of a cut span counts into cut_tokens and the recut positions, its last one
    // through prefill_progress.
    std::uint32_t earlier_recut = 0;
    for (std::size_t c = 0; c + 1 < walk_.widths.size(); ++c) {
        earlier_recut += ablation_recut(lane, walk_.begins[c], walk_.widths[c]);
    }
    PrefillProgress out = prefill_progress(lane, index, begin, width, tokens, last, 0, start);
    out.recut_prompt_tokens += earlier_recut;
    return out;
}

// ---- the pair call (design §19.3.1, the zero-split tap) ----
//
// A chat turn's suffix [F, n) is cut at the generation opener p = n - ~5 so that the next turn can resume
// there. Chunk-major, the tail [p, n) is a pass of its own: 48 layers of narrow kernels and its experts
// served again (FP4-Local: 35 ms for five tokens against 5-11 ms for five more columns of the call before
// it, RTX 5090, 2026-11-11). A layer walk avoids that for streamed spans; these two calls are too narrow
// to stream. The pair call runs them as one Forward::run_split: each chunk's mixer per layer on its own, as
// its chunk-major call runs it, the tap's copy of that layer's state between them (walk_capture), and one
// MoE over both chunks' columns.
//
// Bits: every mixer step and the state it leaves are the chunk-major calls', and so are the MoE's router and
// shared expert, which run per chunk (their dense kernels change with the call's width). The routed experts
// run over w0 + w1 columns instead of w1: where a fast path picks an expert kernel by call width
// (expert-a4-residual from nine columns), the tail's columns take the wider call's, as every other prompt
// column does. The pair call is part of free-cache-resume: the reproducible route runs the cold prefill's calls.
//
// Expert cache: the residency runs the two calls' rounds over the call's route log (ExpertResidency::after_parts):
// each part's counts, then its own promotions (a wide head's routes only count, the tail's misses start those of a
// call the CPU serves), so the cache holds what it holds after the two calls. One round over all the
// columns gave the head's misses the tail's promotions and the decode after it hit less (recipe C, plain decode:
// 92.6 against 93.0 % of routed experts, 150.4 against 151.9 tok/s; 2026-11-12).

bool ProgramImpl::pair_ready(const Lane& lane) const {
    // Without free-cache-resume (the reproducible route) a prefill runs the cold prefill's calls and nothing else.
    if (!options_.free_cache_resume || walk_.active || mtp_ || scoring_ || c_.lossless || c_.loops() || lane.vision || lane.replay ||
        lane.next_call + 2 != lane.calls.size()) {
        return false;
    }
    const std::uint32_t p = lane.calls[lane.next_call], n = lane.calls[lane.next_call + 1];
    if (n != lane.prefill_end || p <= lane.state_tokens) { return false; }
    const std::uint32_t head = p - lane.state_tokens, tail = n - p, columns = head + tail;
    // --dynamic-ablation: the gate probe reads the head's columns only (and at most kGateProbeColumns of them).
    if (ablation_pending_in(lane, p, n)) { return false; }
    if (lane.ablation.undecided()) {
        std::size_t pending = 0;
        for (std::size_t t = lane.ablation.first; t < lane.ablation.turns.size(); ++t) {
            pending += lane.ablation.turns[t].position < p ? 1U : 0U;
        }
        if (pending > static_cast<std::size_t>(kGateProbeColumns)) { return false; }
    }
    // A one-token tail stays its own call (a sibling coalesces at a divergence there, walk_span_end), and a
    // one-token head too (its own call is a decode-form call, not a prefill chunk); a head wide enough to stream
    // walks with its tail; the DFlash2 ring takes the whole call's window.
    if (head < kWalkJoinMinTokens || tail < kWalkJoinMinTokens || tail > static_cast<std::uint32_t>(kPairTailColumns) ||
        columns >= static_cast<std::uint32_t>(stream_min_columns())) {
        return false;
    }
    return !dflash2_ || columns <= plan_.dflash2_config->window;
}

PrefillProgress ProgramImpl::pair_step(Lane& lane, std::uint32_t index, Clock::time_point start) {
    const cudaStream_t s     = device_.stream;
    const std::int32_t begin = static_cast<std::int32_t>(lane.state_tokens);
    const std::int32_t w0    = static_cast<std::int32_t>(lane.calls[lane.next_call]) - begin;
    const std::int32_t w1    = static_cast<std::int32_t>(lane.calls[lane.next_call + 1] - lane.calls[lane.next_call]);
    const std::int32_t T     = w0 + w1;
    const std::uint32_t L    = c_.num_hidden_layers;
    // Each call's promotions as its own call starts them (advance_prefill): one the CPU serves promotes at the
    // decode rate, a wider one nothing. The residency runs the two rounds (prefill_progress's head).
    const PairHead pair_head{w0, w0 <= kServedCallColumns ? decode_budget(static_cast<std::uint32_t>(w0)) : 0};
    const std::size_t promotions = decode_budget(static_cast<std::uint32_t>(w1));
    const nvtx::ScopedRange chunk_range(nvtx::Name::PrefillChunk, nvtx::Category::Prefill, static_cast<std::uint64_t>(T));

    // The walk's tap bookkeeping over the two chunks (no span is active: nothing streams).
    walk_            = LayerWalk{};
    walk_.lane       = index;
    walk_.first_call = lane.next_call;
    walk_.end_call   = lane.next_call + 2;
    walk_.begins     = {begin, begin + w0};
    walk_.widths     = {w0, w1};
    walk_.offsets    = {0, w0};
    walk_plan_taps(walk_, lane);
    // The tap's ring holds the head's positions (below), as after the head's own call.
    walk_.dflash_frontier = static_cast<std::uint32_t>(begin + w0);
    const auto abandon    = [&]() noexcept {
        for (const LayerWalk::Tap& tap : walk_.taps) {
            if (tap.staged != 0) { prefix_->abandon_staged_capture(tap.staged); }
        }
        walk_ = LayerWalk{};
    };
    try {
        // The tail's inputs into their own image, then the head's into the io.
        {
            const nvtx::ScopedRange rows_range(nvtx::Name::PrefillPleRows, nvtx::Category::Prefill,
                                               static_cast<std::uint64_t>(T));
            stage_sequence(index, begin + w0, w1, lane.history, true);
            std::memcpy(pair_host_.data(), io_host_.data(), io_prefix(w1));
            stage_sequence(index, begin, w0, lane.history, true);
        }
        upload_pinned(pair_io_.p, pair_host_.data(), io_prefix(w1), s);
        upload_pinned(io_device_.p, io_host_.data(), io_prefix(w0), s);
        if (cpu_service_) { cpu_service_->wake(); }
        settle_round(); // a deferred update precedes the next forward
        residency_->before_round(s);
        split_call_ = false;
        const WideWork wide(*this, T, testing::WideSite::PairCall, T > plan_.static_columns ? planned_pair(w0, w1) : 0);
        require_tier_round();

        execution::ForwardBatch head = io_batch(static_cast<std::byte*>(io_device_.p), 1, w0, 1);
        execution::ForwardBatch tail = io_batch(static_cast<std::byte*>(pair_io_.p), 1, w1, 1);
        // --dynamic-ablation: the head holds the pair's user messages' ends (pair_ready), which its mixers read.
        if (ablation_probe(lane, begin, w0) != 0) { ablation_arm(head); }
        // The head waits per layer for the lane's restore and any copy-out in flight; the tail for the tap's
        // copy of that layer, enqueued by then (as a walk's later chunk does).
        head.layer_waits = prefix_waits(lane);
        if (walk_.taps[0].staged != 0) { tail.layer_waits[1] = prefix_->staged_events(walk_.taps[0].staged); }
        tail.trim_last_layer = trims_last_layer();
        Tensor features;
        std::int32_t feature_column = 0, window = 0;
        if (dflash2_) {
            std::tie(feature_column, window) = dflash_call_region(T);
            features                         = dflash_feature_columns(feature_column, window);
        }
        const std::int32_t from = T - window; // the window's first column of the call
        Tensor logits           = head_logits(1);
        // The decoder layers' groups between the chunks' mixers. The drafter's group follows the call: the
        // drafter works in the Forward's arena, which holds the call's residuals until its logits are enqueued.
        forward_->run_split(head, tail, logits, features, [&](std::uint32_t layer) {
            if (layer < L) { walk_capture(walk_, 0, layer); }
        });
        round_logits(1, s);
        if (dflash2_ && from < w0) {
            // The head's positions into the ring before the tap copies the drafter's group.
            dflash2_wait_copies(lane);
            dflash2_context(feature_column, w0 - from, begin + from, static_cast<std::int32_t>(index));
        }
        walk_capture(walk_, 0, L);
        if (dflash2_) {
            // The tail's positions, taken from the pinned image as they are enqueued (upload_pinned); the tap's copy of the ring
            // lands before these columns overwrite its oldest.
            if (walk_.taps[0].staged != 0) {
                if (const auto events = prefix_->staged_events(walk_.taps[0].staged); !events.empty()) {
                    CUDA_CHECK(cudaStreamWaitEvent(s, events.back(), 0));
                }
            }
            const std::int32_t at = std::max(from, w0);
            dflash2_context(feature_column + (at - from), T - at, begin + at, static_cast<std::int32_t>(index));
        }
        residency_->enqueue_route_download(s, T);
    } catch (...) {
        abandon();
        throw;
    }
    lane.next_call += 2;
    lane.state_tokens = static_cast<std::uint32_t>(begin + T);
    if (dflash2_) { context_advanced(lane, static_cast<std::uint32_t>(T)); }
    if (!prefilling_besides(index)) {
        return_stream_lease();
        return_wide_work();
    }
    {
        char text[160];
        std::snprintf(text, sizeof(text), "prefill pair call: %d + %d columns in one call, the tap at %d %s", w0, w1,
                      begin + w0, walk_.taps[0].staged != 0 ? "captured in place" : "not captured");
        diagnostic(text, DiagnosticLevel::Debug);
    }
    walk_commit_taps(walk_, lane);
    walk_ = LayerWalk{};
    prefix_after_prefill_call(lane, index, true);
    ++pair_calls_;
    // The probe decides before anything is sampled (advance_prefill's rule).
    if (ablation_decide(lane, index)) {
        // The pair's routes reach the residency as its two calls' (the stream is synchronized).
        apply_prompt_routes(lane, T, promotions, pair_head);
        return ablation_restarted(lane, index, start);
    }
    return prefill_progress(lane, index, begin, T, static_cast<std::uint32_t>(T), true, promotions, start, pair_head);
}

void ProgramImpl::walk_abandon() noexcept {
    if (!walk_.active) {
        walk_abandon_taps(walk_); // a span that failed before it began or while it committed its taps
        return;
    }
    try {
        wait_device();
    } catch (...) {}
    // The walk's copies of layers it never reached are still landing in the ring: the ring goes back after them.
    if (!walks_resident() && !expert_stream_->end(device_.stream)) { return; }
    residency_->abandon_round();
    walk_abandon_taps(walk_);
    walk_          = LayerWalk{};
    walk_prefetch_ = WalkPrefetch{};
}

} // namespace infernix::models::qwen4::detail
