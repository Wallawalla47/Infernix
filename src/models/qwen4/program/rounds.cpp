// Execution: prefill calls, decode and verification rounds and their commits: ProgramImpl's members declared in program_impl.h.

#include "models/qwen4/program/program_impl.h"
#include "runtime/contract/recovery.h"

#include <limits>

namespace infernix::models::qwen4::detail {

// A layer walk takes at least two units and completes the prompt in the one that reaches the last layer: a lane whose grammar
// still compiles stops before that one, with the walk open, so other lanes decode but do not prefill until it has run
// (context_blocks), as when it yields to a decoding lane. Ending the span earlier instead would let the compile's time choose
// the prompt's calls, and with them its bits.
bool ProgramImpl::prefill_may_complete(SequenceHandle sequence) const {
    const std::uint32_t index = lane_of(sequence);
    const Lane& lane          = lanes_[index];
    if (lane.phase != Phase::Prefill || lane.replay) { return false; }
    if (walk_.active) {
        return walk_.lane == index && walk_.end_call == lane.calls.size() &&
               walk_.next_layer + walk_step_layers(index) >= c_.num_hidden_layers;
    }
    return lane.next_call + 1 >= lane.calls.size() || pair_ready(lane);
}

bool ProgramImpl::prefill_excludes(SequenceHandle sequence) const {
    const std::uint32_t index = lane_of(sequence);
    const Lane& lane          = lanes_[index];
    if (lane.phase != Phase::Prefill) { return false; }
    if (walk_.active) { return walk_.lane == index; }
    // Not exact (walk_span_end decides once the calls are fitted): a prompt of this many tokens may walk.
    return expert_stream_ && !c_.loops() && lane.prefill_end - lane.state_tokens >= static_cast<std::uint32_t>(stream_min_columns());
}

PrefillProgress ProgramImpl::advance_prefill(SequenceHandle sequence, runtime::TokenMaskProvider* masks) {
    const GrammarScope grammar(*this, masks);
    const auto start  = Clock::now();
    wait_ns_          = 0;
    const auto index  = lane_of(sequence);
    Lane& lane        = lanes_[index];
    if (lane.phase != Phase::Prefill) { throw std::logic_error("Qwen4: prefill on a lane that is not prefilling"); }
    begin_prompt_unit(lane);
    if (walk_.active) {
        if (walk_.lane != index) { throw std::logic_error("Qwen4: another lane's prefill holds the layer walk"); }
        return walk_step(lane, index, start);
    }
    const std::int32_t begin = static_cast<std::int32_t>(lane.state_tokens);
    if (lane.next_call >= lane.calls.size() || lane.calls[lane.next_call] <= lane.state_tokens) {
        throw std::logic_error(
            "Qwen4: the lane's prefill plan does not continue its state (lane " + std::to_string(index) +
            ", call " + std::to_string(lane.next_call) + " of " + std::to_string(lane.calls.size()) +
            (lane.next_call < lane.calls.size() ? ", ending at " + std::to_string(lane.calls[lane.next_call]) : "") +
            ", state " + std::to_string(lane.state_tokens) + ", prompt end " + std::to_string(lane.prefill_end) + ")");
    }
    fit_calls_to_cache();
    ablation_fit_call(lane);
    if (const std::size_t end = walk_span_end(lane, index); end > lane.next_call) {
        walk_begin(lane, index, end);
        return walk_step(lane, index, start);
    }
    if (pair_ready(lane)) { return pair_step(lane, index, start); }
    const std::int32_t width = static_cast<std::int32_t>(lane.calls[lane.next_call++] - lane.state_tokens);
    const bool last          = begin + width == static_cast<std::int32_t>(lane.prefill_end);
    // The lossless route's call reads only its own keys and starts from zero state: it is the whole
    // window (TextConfig::lossless).
    if (c_.lossless && options_.causal_scoring && (begin != 0 || !last)) {
        throw std::logic_error("Qwen4: the lossless route scores a window in one call from its first token");
    }
    // A call the CPU serves (an opener tail, a tiny suffix) promotes at the decode rate (design
    // §19.3.1). Wider prefill calls promote nothing: the answer's staged misses land in free
    // frames and pick its experts, while the prompt's would displace them (16 per layer per
    // call measured slower than none in every regime: serve C = 4 fill -4.3 %, warm -5.6 %;
    // design §19.3.17). Their routes still count toward the cache's scores.
    const std::size_t promotions =
        width <= kServedCallColumns ? decode_budget(static_cast<std::uint32_t>(width)) : 0;
    // Host phases of a chunk for nsys attribution (the GPU side is in the CUDA trace).
    const nvtx::ScopedRange chunk_range(nvtx::Name::PrefillChunk, nvtx::Category::Prefill,
                                        static_cast<std::uint64_t>(width));
    // A call wide enough to stream reads its n-gram rows behind the gate once it is enqueued (run_rows_behind);
    // the others, and a call the stream turns down, read them first.
    // FP4-Local from a volume (2026-10-30, three interleaved runs): pp16413 6,829 -> 6,999 tok/s, pp4096
    // 2,727 -> 2,802 (every pair ahead).
    // Without the expert stream, a call enqueued while no prompt call runs (a prompt's first) reads its rows behind
    // the gate into gate_rows_host_, so the GPU embeds and runs the layers before ple.layer meanwhile: it otherwise
    // waited for the whole read (Qwen4-35B-A3B, 4,096-token calls from an n-gram volume: 2.7-6.8 ms before the
    // first kernel, nsys 2026-12-06). A later call's rows are read while the call before it runs.
    // Either only where the drive reads the call's rows well within the GPU's bounded wait (rows_fit_gate).
    const bool rows_fit   = rows_fit_gate(width);
    const bool rows_gated = rows_fit && !expert_stream_ && io_prefix(width) > io_layout_.ngram &&
                            gate_rows_host_.size() >= io_prefix(width) - io_layout_.ngram &&
                            width >= kStreamMinColumns && !walk_.active && prompt_call_done_.ready() &&
                            gate_rows_done_.ready();
    const bool rows_behind =
        (rows_fit && expert_stream_ && width >= stream_min_columns() && !walk_.active) || rows_gated;
    // Before the host reads the call's n-gram rows, so the gather has that time beside the running call too.
    const bool gathered = !rows_behind && gather_beside(lane.history, begin, width);
    {
        const nvtx::ScopedRange rows_range(nvtx::Name::PrefillPleRows, nvtx::Category::Prefill,
                                           static_cast<std::uint64_t>(rows_behind ? 0 : width));
        stage_sequence(index, begin, width, lane.history, !rows_behind);
    }
    const auto chunk = stage_mtp_chunk(lane, index, begin, width);
    // --dynamic-ablation: the call reads the gate at the user messages' ends it holds (ablation_arm).
    const bool probing = ablation_probe(lane, begin, width) != 0;
    // A resumed lane's first call waits per layer for its restore; any call waits per layer for
    // a copy-out of this lane's state still in flight (design §19.3.1).
    next_waits_ = prefix_waits(lane);
    const bool streamed = !walk_.active && stream_chunk(width);
    score_column_       = begin;
    const execution::VisionInput* vision = stage_vision(lane, static_cast<std::uint32_t>(begin), width);
    const std::int32_t logit_columns     = prompt_logit_columns(lane, last);
    if (rows_gated) {
        run_rows_behind(lane, begin, width, logit_columns, chunk ? &*chunk : nullptr, vision, false,
                        static_cast<std::byte*>(gate_rows_host_.data()), &gate_rows_done_);
    } else if (rows_behind && streamed) {
        run_rows_behind(lane, begin, width, logit_columns, chunk ? &*chunk : nullptr, vision, true,
                        host_io() + io_layout_.ngram);
    } else {
        if (rows_behind) {
            const nvtx::ScopedRange rows_range(nvtx::Name::PrefillPleRows, nvtx::Category::Prefill,
                                               static_cast<std::uint64_t>(width));
            stage_ngram(lane, lane.history, begin, width, 0);
        }
        embed_gathered_ = gathered; // forward_call takes the rows (and clears it)
        try {
            run(1, width, logit_columns, chunk ? &*chunk : nullptr, vision, streamed);
        } catch (...) {
            embed_gathered_ = false;
            throw;
        }
        embed_gathered_ = false;
    }
    if (last && !prefilling_besides(index)) {
        return_stream_lease();
        return_wide_work();
    }
    lane.state_tokens += static_cast<std::uint32_t>(width);
    if (dflash2_) { context_advanced(lane, static_cast<std::uint32_t>(width)); }
    prefix_after_prefill_call(lane, index, last);
    // The probe decides before anything is sampled: a cut request prefills its prompt again with the cut.
    if (probing && ablation_decide(lane, index)) {
        // The stock call's routes reach the residency as any prompt call's (the stream is synchronized).
        trace_round(RouteTraceKind::PrefillChunk, 1, width, static_cast<std::uint32_t>(width), promotions,
                    static_cast<std::uint32_t>(begin));
        apply_prompt_routes(lane, width, promotions);
        return ablation_restarted(lane, index, start);
    }
    // The handoff is read only by the prompt's calls: it returns once the last is enqueued.
    if (last && lane.vision) { vision_release(lane); }
    // A non-last call's routes reach the residency once the device has run it. Resident experts (Qwen4-35B-A3B in
    // VRAM) keep no route log, frames or VRAM control, so with no route trace and no busy KV shrink nothing here
    // reads the call's results: the host goes on to stage the next call (its n-gram rows; eager uploads copy
    // through the pinned staging ring, so the io image is free at once) while this one runs. The sync left the
    // GPU idle ~4 ms at every 4,096-token chunk boundary (nsys 2026-12-06: device wait, 2.2 ms of n-gram rows,
    // then the launches). The prompt's last call still synchronizes (sample) and checks the device. The host still
    // waits for the call before this one (prompt_call_done_), so at most two prompt calls are in flight: the device
    // never runs more than one call ahead of the host, as a decode round or another lane's call enqueued next waits
    // behind at most this call and the one before it.
    const bool overlap_next = residency_->resident() && !trace_ && !kv_shrink_busy_;
    if (!last && overlap_next) {
        const nvtx::ScopedRange wait_range(nvtx::Name::DeviceWait, nvtx::Category::Prefill);
        wait_event(prompt_call_done_); // the previous call (a no-op once it has run, or before any call)
        prompt_call_done_.record(device_.stream);
    }
    if (!last && !overlap_next) {
        {
            const nvtx::ScopedRange wait_range(nvtx::Name::DeviceWait, nvtx::Category::Prefill);
            wait_device();
        }
        check_device_error();
        const nvtx::ScopedRange residency_range(nvtx::Name::PrefillResidency, nvtx::Category::Moe,
                                                static_cast<std::uint64_t>(width));
        trace_round(RouteTraceKind::PrefillChunk, 1, width, static_cast<std::uint32_t>(width), promotions,
                    static_cast<std::uint32_t>(begin));
        apply_prompt_routes(lane, width, promotions);
        apply_vram_target(false);
    } else if (!last) {
        apply_vram_target(false); // host-only for resident experts: no VRAM control, and no KV shrink while busy
    }
    if (!last && options_.kv_cache == KvCacheStorage::Bf16Packed && runtime::testing::take_unpackable_prompt_fault()) {
        *unpackable_flag(index) = 1;
    }

    return prefill_progress(lane, index, begin, width, static_cast<std::uint32_t>(width), last, promotions, start);
}

void ProgramImpl::apply_prompt_routes(Lane& lane, std::int32_t width, std::size_t promotions, PairHead head) {
    const double continuing = temporary_switches::continuing_prompt();
    if (continuing > 0.0 && lane.prompt_tokens != 0 &&
        static_cast<double>(lane.prefix.reused) >= continuing * static_cast<double>(lane.prompt_tokens)) {
        prompt_silent_.assign(static_cast<std::size_t>(width), 0);
        residency_->after_round(device_.stream, width, 0, prompt_silent_, staged_lane());
        ++continuing_calls_;
        return;
    }
    note_prompt_routes(lane, width);
    if (head.columns > 0) {
        const ExpertResidency::RoundPart parts[] = {
            {.columns = head.columns, .budget = head.promotions, .lane = host_lanes_[0]},
            {.columns = width - head.columns, .budget = promotions, .lane = host_lanes_[0]}};
        residency_->after_parts(device_.stream, parts);
    } else {
        residency_->after_round(device_.stream, width, promotions, {}, staged_lane());
    }
}

void ProgramImpl::note_prompt_routes(Lane& lane, std::int32_t width, std::int32_t first_column) {
    if (width <= 0 || residency_->route_host() == nullptr) { return; } // resident experts keep no route log
    const std::uint32_t L = c_.stored_layers(), E = c_.moe.experts, K = c_.moe.top_k;
    if (lane.prompt_uses.size() != static_cast<std::size_t>(L) * E) {
        lane.prompt_uses.assign(static_cast<std::size_t>(L) * E, 0);
        lane.prompt_counted = 0;
    }
    const std::int32_t* routes = residency_->route_host() + static_cast<std::size_t>(K) * static_cast<std::size_t>(first_column);
    const std::size_t stride   = residency_->route_stride();
    for (std::uint32_t l = 0; l < L; ++l) {
        const std::int32_t* ids = routes + static_cast<std::size_t>(l) * stride;
        std::uint32_t* uses     = lane.prompt_uses.data() + static_cast<std::size_t>(l) * E;
        for (std::size_t i = 0; i < static_cast<std::size_t>(width) * K; ++i) {
            const std::int32_t expert = ids[i];
            if (expert >= 0 && static_cast<std::uint32_t>(expert) < E) { ++uses[expert]; }
        }
    }
    lane.prompt_counted += static_cast<std::uint32_t>(width);
}

PrefillProgress ProgramImpl::prefill_progress(Lane& lane, std::uint32_t index, std::int32_t begin, std::int32_t width,
                                     std::uint32_t tokens, bool last, std::size_t promotions,
                                     Clock::time_point start, PairHead head) {
    PrefillProgress out;
    out.summary                 = prefill_summary(lane);
    out.processed_prompt_tokens = tokens;
    out.recut_prompt_tokens     = ablation_recut(lane, begin, width);
    out.complete                = last;
    out.capacity_released       = !last && leases_returnable();
    // A tap lands a copy time after the unit that took it: the unit that sees it published says so, the
    // prompt's last unit included, so a request coalesced onto it is quoted again without waiting for more.
    out.snapshot_published      = prefix_publications_observed();
    if (last && lane.replay) {
        // A replay ends at its paused frontier, whose next input the ledger already holds: the
        // lane decodes from there (design §19.3.13).
        build_proposer(lane); // while the device runs the replay's last call
        {
            const nvtx::ScopedRange wait_range(nvtx::Name::DeviceWait, nvtx::Category::Prefill);
            wait_device();
        }
        // The replay's calls reported a read or row failure in the mapped error word: the lane is not restored, and
        // its routes and residency effects below are not applied (RX-1345; the other prefill and decode paths check
        // it after their fence the same way).
        check_device_error();
        trace_round(RouteTraceKind::PrefillChunk, 1, width, static_cast<std::uint32_t>(width), promotions,
                    static_cast<std::uint32_t>(begin));
        apply_prompt_routes(lane, width, promotions);
        seed_prompt_experts(lane);
        apply_vram_target(false);
        lane.replay = false;
        lane.phase  = Phase::Decode;
        out.timing = timing_since(start);
        lane.prefill_ns += out.timing.elapsed_ns();
        return out;
    }
    // The Engine counts the prompt past the frontier it was told of: a lane resumed below it
    // reports nothing until its walk passes it again. A replay's calls are all recomputation, which
    // the Engine counts as replayed tokens, every call's (only its last call counted when they ran
    // chunk-major: 317 of 1,341 tokens, FP8 Flash-Next, 2026-11-18).
    if (!lane.replay) {
        out.processed_prompt_tokens = lane.state_tokens > lane.counted_tokens ? lane.state_tokens - lane.counted_tokens : 0U;
        lane.counted_tokens         = std::max(lane.counted_tokens, lane.state_tokens);
    }
    if (last) {
        const std::uint32_t lanes[] = {index};
        const std::int32_t positions[] = {begin + width - 1};
        // A scored prompt generates nothing, and its calls need neither the head's logits nor a sampled token: their
        // final residuals are exported and the score tiles project them (candidates RX-304); the lossless route keeps
        // the sampled prefill. The sample's stream completion and device-error check come first all the same: the
        // routes, the residency and the hidden states below are read only once the call has run.
        const bool headless = scoring_ && !c_.lossless;
        if (headless) {
            {
                const nvtx::ScopedRange wait_range(nvtx::Name::DeviceWait, nvtx::Category::Prefill);
                wait_device();
            }
            check_device_error();
        } else {
            // The readout reads the logits before the sampler's constraints mask them.
            if (!lane.readout.empty()) { enqueue_prompt_readout(lane); }
            sample(lanes, positions, /*prompts=*/true); // builds the lane's proposer while the device runs
            if (!lane.readout.empty()) { out.readout = take_prompt_readout(lane); }
        }
        {
            const nvtx::ScopedRange residency_range(nvtx::Name::PrefillResidency, nvtx::Category::Moe,
                                                    static_cast<std::uint64_t>(width));
            if (head.columns > 0) { // the trace holds the two calls' rounds, as the residency runs them
                trace_round(RouteTraceKind::PrefillChunk, 1, head.columns, static_cast<std::uint32_t>(head.columns),
                            head.promotions, static_cast<std::uint32_t>(begin));
            }
            const std::int32_t rest = width - head.columns;
            trace_round(RouteTraceKind::PrefillChunk, 1, rest, static_cast<std::uint32_t>(rest), promotions,
                        static_cast<std::uint32_t>(begin + head.columns), {}, {}, head.columns);
            apply_prompt_routes(lane, width, promotions, head);
            seed_prompt_experts(lane);
            apply_vram_target(false);
        }
        const SequenceHandle rows[] = {handle(index)};
        out.timing = timing_since(start);
        lane.prefill_ns += out.timing.elapsed_ns();
        if (!headless) { // a scored prompt leaves no pending transaction: its lane is released by abort
            out.pending.emplace(ContractAccess::make_pending(this, ++next_transaction_, rows,
                                                             {pending_tokens_.data(), 1}, out.timing));
            mark_row_failures(*out.pending, {});
            plain_round_ = false;
            pending_transaction_ = next_transaction_;
        }
    } else {
        out.timing = timing_since(start);
        lane.prefill_ns += out.timing.elapsed_ns();
    }
    return out;
}

PendingBatch ProgramImpl::decode(std::span<const SequenceHandle> sequences, std::span<const runtime::RoundBudget> budgets,
                        runtime::TokenMaskProvider* masks) {
    const GrammarScope grammar(*this, masks);
    const auto start = Clock::now();
    wait_ns_         = 0;
    const auto batch = static_cast<std::int32_t>(sequences.size());
    if (batch <= 0 || batch > static_cast<std::int32_t>(options_.max_concurrency)) {
        throw std::logic_error("Qwen4: decode batch is empty or too large");
    }
    if (replay_clock_) { replay_clock_->begin(device_.stream); } // ends after its commit (end_round_clock)
    std::array<std::uint32_t, kMaximumConcurrency> lanes{};
    std::array<std::int32_t, kMaximumConcurrency> positions{};
    for (std::int32_t b = 0; b < batch; ++b) {
        lanes[b]   = lane_of(sequences[b]);
        Lane& lane = lanes_[lanes[b]];
        if (lane.phase != Phase::Decode || lane.history.size() != lane.state_tokens + 1ULL) {
            throw std::logic_error("Qwen4: decode row is not at a committed frontier");
        }
        positions[b] = static_cast<std::int32_t>(lane.state_tokens);
    }
    const auto row_count = static_cast<std::size_t>(batch);
    if (options_.block_copies && batch == 1 && !budgets.empty()) {
        if (std::optional<PendingBatch> block = block_round(sequences, lanes[0], budgets[0], start)) { return std::move(*block); }
    }
    // Qwen4-35B-A3B's shared rounds with DFlash2 and --draft-tokens auto: every row its own drafts (packed_round.h).
    if (rows_packed_ && batch >= 2 && batch <= plan_.verify_rows) {
        const std::span<const std::uint32_t> packed_lanes(lanes.data(), row_count);
        const std::span<const std::int32_t> packed_positions(positions.data(), row_count);
        if (std::optional<PendingBatch> round = packed_round(sequences, packed_lanes, packed_positions, budgets, start)) {
            return std::move(*round);
        }
        return decode_plain(sequences, packed_lanes, packed_positions, start);
    }
    // Proposals: a round verifies 1 + the longest row's drafts; a row may draft at most one token
    // fewer than it may still emit, so every token it can emit lies in its reservation. Its padding to the
    // longest row's columns lies there too, because the row with the fewest positions left in its pages bounds
    // the round (column_room): behind them the block table names an earlier request's pages. A longer
    // n-gram copy proposal replaces a row's MTP drafts. By round size (design 11.3, 19.3.5):
    // - one row: its own draft length, maximizing its expected tokens per round time;
    // - two rows, with the adaptive-speculation fast path: one draft length for both
    //   (choose_pair_draft_length), so no row is padded to the other's; its at most 2 x 3 = 6
    //   columns stay on the column-invariant dense routes, so greedy output equals C = 1, and
    //   below the 7-column fork and CPU-job limits; the shared length couples the rows, and a
    //   pair round's output differed from the rows alone in 1-4 of 96 segments (2026-10-14);
    //   with DFlash2 (dflash2-pairs) both rows take the proposal's first drafts and, with
    //   --draft-tokens auto, the round's one width is chosen after it (dflash2_pair_width);
    // - otherwise two or more rows decode plain (one MTP draft each measured slower at four rows on
    //   Qwen3.8-Flash-Next, 197 against 155 tok/s, 2026-10; design 19.3.5), but with dflash2-rows or mtp-rows.
    // A plain round's W = 1 catch-up keeps each drafter current.
    // DFlash2 rounds of three or four rows at one shared length lost on offloaded experts (4 rows 0.78x, removed
    // 2026-10-28). dflash2-rows takes rounds of two to rows_max_rows() rows (rows_ceiling, rows_width): a round of
    // at most rows_columns() columns, its drafts per row chosen after the proposal, and a plain round without a
    // proposal where the rows' recent rounds expect drafting not to pay (rows_propose). mtp-rows takes the same
    // rounds with MTP, whose draft steps cost by their count: one chain length for every row, chosen before
    // drafting (mtp_rows_length), 0 a plain round.
    const bool rows_round = row_speculation_ && batch >= 2 && batch <= plan_.verify_rows;
    const bool pair_round = !rows_round && options_.pair_speculation && batch == 2 && (mtp_ || dflash2_);
    const std::span<const std::uint32_t> round_rows(lanes.data(), static_cast<std::size_t>(batch));
    const std::int32_t pair_k = rows_round   ? (mtp_ ? mtp_rows_length(round_rows)
                                                     : (rows_propose(batch) ? rows_ceiling(batch) : 0))
                                : pair_round ? choose_pair_draft_length(lanes_[lanes[0]], lanes_[lanes[1]])
                                             : 0;
    const bool speculate = batch == 1 || pair_k > 0;
    std::array<std::int32_t, kMaximumConcurrency> wanted{};
    std::int32_t steps = 0;
    if (mtp_ || dflash2_) {
        for (std::int32_t b = 0; b < batch; ++b) {
            Lane& lane = lanes_[lanes[b]];
            wanted[b]  = speculate && drafter_live(lane) ? (batch == 1 ? choose_draft_length(lane) : pair_k) : 0;
            steps      = std::max(steps, wanted[b]);
        }
    }
    observe_round(start, batch);
    // Each row's draft count and source are fixed before the drafter runs (an MTP row's count
    // is its draft length; a longer n-gram copy proposal replaces its drafts), so the round's
    // width, and with it every row's n-gram landing columns, is known while it drafts.
    std::array<std::int32_t, kMaximumConcurrency> extents{};
    std::int32_t width    = 1;
    std::int32_t budgeted = 0; // the drafter's longest extent within the rows' output budgets (RX-70)
    std::int32_t room     = chain_width_;
    for (std::int32_t b = 0; b < batch && batch > 1; ++b) { room = std::min(room, column_room(lanes_[lanes[b]])); }
    for (std::int32_t b = 0; b < batch && max_width_ > 1; ++b) {
        Lane& lane = lanes_[lanes[b]];
        drafts_[b].clear();
        from_ngram_[b]     = false;
        copy_available_[b] = false;
        const std::uint32_t remaining =
            static_cast<std::size_t>(b) < budgets.size() ? budgets[b].generated_tokens_remaining : 0U;
        if (remaining < 2) { continue; }
        auto limit = std::min<std::uint32_t>(static_cast<std::uint32_t>(chain_width_ - 1), remaining - 1U);
        if (batch > 1) { limit = std::min<std::uint32_t>(limit, static_cast<std::uint32_t>(std::max(0, std::min(pair_k, room - 1)))); }
        if (drafter_live(lane) && wanted[b] > 0) {
            extents[b] = static_cast<std::int32_t>(std::min<std::uint32_t>(limit, static_cast<std::uint32_t>(wanted[b])));
            budgeted   = std::max(budgeted, extents[b]);
        }
        ngram_bucket_[b] = -1;
        const bool rested = lane.copy_cooldown.begin_round();
        if (speculate && limit > 0 && lane.proposer && rested) {
            lane.copy_offer.settle(lane.history, lane.ngram_accept, kAcceptanceWeight);
            auto match = lane.proposer->propose(lane.history, limit, options_.ngram_min_match);
            const int bucket   = ngram_bucket(match.matched);
            if (bucket >= 0) { lane.copy_offer.put(lane.history.size(), static_cast<std::size_t>(bucket), match.tokens); }
            copy_available_[b] = !match.tokens.empty();
            // A longer copy proposal replaces a pair round's drafts. A one-row round takes the copy's first
            // drafts that maximize its expected tokens per measured round time (its bucket's learned
            // acceptance per position), when they beat the drafter's round (copy_choice).
            bool take = match.tokens.size() > static_cast<std::size_t>(extents[b]);
            if (batch == 1) {
                const std::int32_t copy = copy_choice(lane, bucket, match.tokens.size(), extents[b]);
                take = copy > 0;
                if (take) { match.tokens.resize(static_cast<std::size_t>(copy)); }
            }
            if (take) {
                drafts_[b]       = std::move(match.tokens);
                from_ngram_[b]   = true;
                ngram_bucket_[b] = bucket;
                ngram_matched_[static_cast<std::size_t>(b)] = match.matched;
                extents[b]       = static_cast<std::int32_t>(drafts_[b].size());
            }
        }
        width = std::max(width, 1 + extents[b]);
    }
    // MTP steps past every row's budgeted extent draft tokens no row can verify (a row may draft one token fewer than
    // it may still emit): the drafter runs only the budgeted steps, none with one output left (its zero-step path
    // still writes a pending cell), and the round's cost is charged at the steps it ran. A row whose drafts an n-gram
    // copy replaces still counts its budgeted extent (skipping those drafts was measured separately; RX-70).
    if (max_width_ > 1) { steps = std::min(steps, budgeted); }
    if (batch == 1 && mtp_ && !from_ngram_[0]) { last_round_steps_ = steps; }
    // Columns of each verification row whose n-gram rows are already staged: the drafter's
    // wait reads every committed-token column (the anchor's) and all of a copy row's.
    std::array<std::int32_t, kMaximumConcurrency> staged{};
    if (mtp_) {
        mtp_draft(std::span<const std::uint32_t>(lanes.data(), batch), steps, [&] {
            if (width == 1) { return; }
            for (std::int32_t b = 0; b < batch; ++b) {
                staged[b] = from_ngram_[b] ? width : 1;
                stage_verify_ngram(lanes_[lanes[b]], static_cast<std::size_t>(b), positions[b], b * width, 0, staged[b]);
            }
        });
        for (std::int32_t b = 0; b < batch && max_width_ > 1; ++b) {
            if (!from_ngram_[b] && extents[b] > 0) {
                drafts_[b].assign(mtp_drafts_[b].begin(), mtp_drafts_[b].begin() + extents[b]);
            }
        }
        // A one-row round verifies only its confident drafts: those its cumulative cut keeps
        // (read_mtp_drafts; every draft of a sampled row with sampled-mtp-drafts). Its width may
        // still shrink, as the drafter staged only column 0's n-gram rows; a pair or mtp-rows round's
        // columns are staged at their offsets, so it keeps its length (and its measured cycle its width's).
        if (batch == 1 && !from_ngram_[0] && extents[0] > 0) {
            extents[0] = std::min(extents[0], mtp_confident_[0]);
            drafts_[0].resize(static_cast<std::size_t>(extents[0]));
            width = 1 + extents[0];
        }
    } else if (dflash2_ && width > 1) {
        // One proposal for every row that takes the drafter's tokens (none when every speculating
        // row copies an n-gram), while the host stages the verification's n-gram rows.
        bool neural = false;
        for (std::int32_t b = 0; b < batch; ++b) { neural = neural || (!from_ngram_[b] && extents[b] > 0); }
        // While the proposal drafts, the host settles the previous round's cache update (DeferredRound), then stages
        // the verification's n-gram rows.
        const auto stage_rows = [&] {
            settle_round();
            for (std::int32_t b = 0; b < batch; ++b) {
                staged[b] = from_ngram_[b] ? width : 1;
                stage_verify_ngram(lanes_[lanes[b]], static_cast<std::size_t>(b), positions[b], b * width, 0, staged[b]);
            }
        };
        if (!neural) { settle_round(); }
        if (neural) {
            dflash2_propose(std::span<const std::uint32_t>(lanes.data(), batch), stage_rows);
            for (std::int32_t b = 0; b < batch; ++b) {
                if (!from_ngram_[b] && extents[b] > 0) {
                    drafts_[b].assign(dflash_drafts_[b].begin(), dflash_drafts_[b].begin() + extents[b]);
                }
            }
            // A one-row round verifies its drafts up to the first whose selector probability is
            // below --spec-min-p, and with --draft-tokens auto only the calibrated length of them
            // (draft_length.h). The proposal staged only column 0's n-gram rows.
            if (batch == 1 && !from_ngram_[0] && extents[0] > 0) {
                extents[0] = std::min(extents[0], dflash_confident_[0]);
                if (options_.auto_draft_length) {
                    extents[0] = dflash2_auto_length(lanes_[lanes[0]], extents[0]);
                    // Changing a sampled proposal length can change which
                    // random draw is consumed by rejection sampling.
                    if (options_.resident_experts && lanes_[lanes[0]].sampling.temperature == 0 && extents[0] > 1) {
                        // The target draws one token beyond the verified prefix.
                        // Let that draw decide a predicted end of turn. Keep
                        // the first draft so we can use the staged verification
                        // even when the first guess is the end token itself.
                        const auto first = drafts_[0].begin();
                        const auto stop = std::find(first, first + extents[0], options_.gate_end_token);
                        extents[0] = std::max(1, static_cast<int>(stop - first));
                    }
                }
                drafts_[0].resize(static_cast<std::size_t>(extents[0]));
                width = 1 + extents[0];
            } else if (batch >= 2 && options_.auto_draft_length) {
                // A pair round (dflash2-pairs) or a rows round (dflash2-rows) verifies one width for every
                // row, chosen from all rows' drafts (dflash2_pair_width, rows_width); its drafter rows keep
                // that many.
                const auto rows = static_cast<std::size_t>(batch);
                const std::span<const std::uint32_t> round_lanes(lanes.data(), rows);
                const std::span<const std::int32_t> round_extents(extents.data(), rows);
                const std::int32_t k = rows_round ? rows_width(round_lanes, round_extents)
                                                  : dflash2_pair_width(round_lanes, round_extents);
                std::int32_t pair_width = 1;
                for (std::int32_t b = 0; b < batch; ++b) {
                    if (!from_ngram_[b] && extents[b] > k) {
                        extents[b] = k;
                        drafts_[b].resize(static_cast<std::size_t>(k));
                    }
                    pair_width = std::max(pair_width, 1 + extents[b]);
                }
                // The proposal staged row b's columns at b x the earlier width: they move to b x the round's.
                if (pair_width != width) {
                    restage_verify_ngram(std::span<std::int32_t>(staged.data(), rows), RoundColumns::rectangle(batch, width),
                                         RoundColumns::rectangle(batch, pair_width));
                    width = pair_width;
                }
            }
            neural = false;
            for (std::int32_t b = 0; b < batch; ++b) { neural = neural || (!from_ngram_[b] && extents[b] > 0); }
        }
        dflash_round_ = neural && width > 1;
    }
    // N-gram trees: a one-row copy round whose sources continue differently verifies their tree when it beats
    // the copy by expected tokens per measured round time (never a grammar's or a constraint's row: their
    // masks follow one chain).
    if (width > 1 && batch == 1 && from_ngram_[0] && plan_.ngram_tree_paths > 1 &&
        (grammar_ == nullptr || !grammar_->constrained(0)) && lanes_[lanes[0]].constraint == nullptr) {
        const runtime::speculative::NgramTree tree = ngram_tree_for(lanes[0], budgets[0]);
        if (tree.tree()) { return verify_paths(sequences, lanes[0], positions[0], tree, start, false); }
    }
    // DFlash2 trees: a one-row DFlash2 round verifies its drafter's tree over the chain it would verify (its
    // drafts after the cut, so the budget's and the calibrated length's bounds hold) when the tree beats the
    // chain by expected tokens per measured round time (never a grammar's or a constraint's row).
    if (width > 1 && batch == 1 && dflash_round_ && !from_ngram_[0] && plan_.neural_tree_paths > 1 &&
        (grammar_ == nullptr || !grammar_->constrained(0)) && lanes_[lanes[0]].constraint == nullptr) {
        const NeuralTreeShape shape = neural_tree_choice(lanes_[lanes[0]], extents[0]);
        if (shape.paths > 1) {
            const runtime::speculative::NgramTree tree = dflash2_tree(lanes[0], extents[0], shape);
            if (tree.tree()) { return verify_paths(sequences, lanes[0], positions[0], tree, start, true); }
        }
    }
    // The round's kind and columns, whose cycle the next one-row round measures (copy_choice).
    if (batch == 1) {
        last_kind_    = from_ngram_[0] ? CycleKind::Copy : width > 1 ? CycleKind::Drafter : CycleKind::Plain;
        last_columns_ = width;
    }
    // A rows round's width, whose cycle the next round of as many rows measures (rows_cost); a plain round counts
    // only when it proposed nothing.
    if (rows_round) {
        rows_last_         = batch;
        rows_last_width_   = width;
        rows_last_drafted_ = rows_round_drafted(static_cast<bool>(mtp_), pair_k, steps);
    }
    const std::span<const std::uint32_t> round_lanes(lanes.data(), row_count);
    const std::span<const std::int32_t> round_positions(positions.data(), row_count);
    if (width > 1) {
        return verify(sequences, round_lanes, round_positions, RoundColumns::rectangle(batch, width),
                      std::span<const std::int32_t>(staged.data(), row_count), start);
    }
    return decode_plain(sequences, round_lanes, round_positions, start);
}

PendingBatch ProgramImpl::decode_plain(std::span<const SequenceHandle> sequences, std::span<const std::uint32_t> lanes,
                                       std::span<const std::int32_t> positions, Clock::time_point start) {
    const auto batch = static_cast<std::int32_t>(lanes.size());
    for (std::int32_t b = 0; b < batch; ++b) { ++lanes_[lanes[b]].speculative.fallback_steps; }
    round_width_ = 1;
    plain_round_ = true;
    // A replayed round reads its rows after the launch, while the GPU embeds and runs layer 0,
    // and releases them to the gate before ple_embed (design §12.3, n-gram S4b); a round that
    // warms or captures its graph reads them first.
    // A round whose rows are all in the host cache reads nothing, so it stages them first.
    const bool screened = stage_head(lanes, batch);
    if (screened) {
        stage_masks(batch, [](std::int32_t b) { return b; }, [](std::int32_t) { return std::span<const TokenId>{}; });
    }
    choose_cut_round(lanes);
    DecodeGraph& graph  = decode_graph(batch, screened);
    const bool gated    = graph.executable.ready() && !decode_rows_cached(lanes, positions);
    stage_decode(lanes, positions);
    const std::uint32_t word = next_gate_word();
    if (!gated) {
        stage_decode_rows(lanes, positions);
        publish_pinned_word(gate_ready(), word);
    }
    run_decode(batch, positions[0], graph, screened);
    if (gated) {
        read_behind_gate(lanes_[lanes[0]], word, io_prefix(batch) - io_layout_.ngram,
                         [&] { stage_decode_rows(lanes, positions); });
    }
    residency_->enqueue_route_download(device_.stream, batch);
    for (std::int32_t b = 0; b < batch; ++b) { ++lanes_[lanes[b]].state_tokens; }
    sample(lanes, positions);
    defer_round(batch, 1, false, 1, lanes);
    runtime::ExecutionTiming timing;
    timing = timing_since(start);
    for (std::int32_t b = 0; b < batch; ++b) {
        lanes_[lanes[b]].decode_ns += timing.elapsed_ns();
        lanes_[lanes[b]].decode_share_ns += timing.elapsed_ns() / static_cast<std::uint64_t>(batch);
    }
    pending_transaction_  = ++next_transaction_;
    auto pending = ContractAccess::make_pending(this, pending_transaction_, sequences,
                                                {pending_tokens_.data(), static_cast<std::size_t>(batch)}, timing);
    mark_row_failures(pending, {});
    return pending;
}

void ProgramImpl::record_generated_split(Lane& lane, std::size_t base, std::size_t count,
                                         std::optional<std::uint32_t> split_after) {
    if (!split_after) { return; }
    if (*split_after == 0 || *split_after > count || base > std::numeric_limits<std::uint32_t>::max() - *split_after) {
        throw std::logic_error("Qwen4: a generated execution split is outside its span");
    }
    if (lane.splits_epoch != lane.epoch) { // the previous binding's splits
        lane.splits.clear();
        lane.splits_epoch = lane.epoch;
    }
    const auto frontier = static_cast<std::uint32_t>(base) + *split_after;
    if (!lane.splits.empty() && lane.splits.back() >= frontier) {
        throw std::logic_error("Qwen4: a generated execution split is not a new ordered frontier");
    }
    lane.splits.push_back(frontier);
}

runtime::ExecutionTiming ProgramImpl::append_forced(std::span<const SequenceHandle> sequences, std::span<const TokenId> tokens,
                                           std::uint32_t stride,
                                           std::span<const std::optional<std::uint32_t>> splits,
                                           runtime::ExecutionTiming* failed_timing) {
    runtime::ExecutionTimingRecorder timing(runtime::ExecutionTimingPhase::Submit, failed_timing);
    if (stride == 0 || tokens.size() != static_cast<std::size_t>(stride) * sequences.size() ||
        splits.size() != sequences.size()) {
        throw std::invalid_argument("Qwen4: forced tokens do not match their rows");
    }
    for (const auto& split : splits) {
        if (split && (*split == 0 || *split > stride)) {
            throw std::logic_error("Qwen4: a forced-token execution split is outside its row");
        }
    }
    for (std::size_t row = 0; row < sequences.size(); ++row) {
        const auto index = lane_of(sequences[row]);
        Lane& lane       = lanes_[index];
        if (lane.phase != Phase::Decode || lane.history.size() != lane.state_tokens + 1ULL) {
            throw std::logic_error("Qwen4: forced tokens on a lane that is not at a committed frontier");
        }
        const auto forced = tokens.subspan(row * stride, stride);
        // The model reads the pending input token and every forced token but the last, which
        // becomes the next decode input.
        const auto forced_at = static_cast<std::uint32_t>(lane.history.size());
        lane.history.insert(lane.history.end(), forced.begin(), forced.end());
        for (std::uint32_t i = 0; i < stride; ++i) { lane.forced.push_back(forced_at + i); } // never counted
        record_generated_split(lane, forced_at, stride, splits[row]);
        if (lane.proposer) {
            for (const auto token : forced) { lane.proposer->append(token); }
        }
        // Calls of at most a prefill chunk, the columns the staged inputs have room for.
        for (std::uint32_t done = 0; done < stride;) {
            timing.resume_submit();
            const auto begin          = static_cast<std::int32_t>(lane.state_tokens);
            const std::uint32_t width = std::min(stride - done, static_cast<std::uint32_t>(chunk_));
            const auto columns        = static_cast<std::int32_t>(width);
            stage_sequence(index, begin, columns, lane.history);
            const auto chunk = stage_mtp_chunk(lane, index, begin, columns);
            // A single anchor can use the already captured plain graph.
            // It writes the drafter's features in the round region and
            // produces one unused head, but needs no eager layer launches.
            if (columns == 1 && options_.resident_experts && options_.max_concurrency == 1 && dflash2_ &&
                !plan_.dspine2 && !chunk && !gate_ && !c_.lossless && !walk_.active &&
                next_waits_[0].empty() && next_waits_[1].empty() && graphs_[0].executable.ready()) {
                publish_pinned_word(gate_ready(), next_gate_word());
                run_decode(1, begin, graphs_[0], false);
                dflash2_wait_copies(lane);
                dflash2_context(0, 1, begin, static_cast<std::int32_t>(index));
                residency_->enqueue_route_download(device_.stream, 1);
            } else {
                run(1, columns, unread_logit_columns(), chunk ? &*chunk : nullptr, nullptr, false, nullptr, true);
            }
            timing.begin_wait();
            device_.synchronize();
            timing.end_wait();
            check_device_error();
            trace_round(RouteTraceKind::ForcedTokens, 1, columns, width, kDecodePromotionsPerLayer,
                        static_cast<std::uint32_t>(begin));
            residency_->after_round(device_.stream, columns, kDecodePromotionsPerLayer, {}, staged_lane());
            apply_vram_target(false);
            lane.state_tokens += width;
            if (dflash2_) { context_advanced(lane, width); }
            done += width;
        }
    }
    return timing.finish();
}

CommitResult ProgramImpl::commit(PendingBatch&& pending, std::span<const runtime::CommitDecision> decisions) {
    const auto start = Clock::now();
    if (ContractAccess::owner(pending) != this || ContractAccess::transaction(pending) != pending_transaction_ ||
        pending_transaction_ == 0) {
        throw std::logic_error("Qwen4: commit of a foreign or stale pending batch");
    }
    const auto rows = ContractAccess::rows(pending);
    if (decisions.size() != rows.size()) { throw std::logic_error("Qwen4: commit decisions are not row aligned"); }
    // A failed row (its PendingRowFailure) commits nothing and is released like a cancelled one.
    for (std::size_t row = 0; row < rows.size(); ++row) {
        const auto& d = decisions[row];
        if ((d.cancelled && d.failed) ||
            (!d.cancelled && d.failed != (pending.row_failure(row) != runtime::PendingRowFailure::None)) ||
            (d.failed && (d.accepted_tokens != 0 || !d.terminal)) ||
            // A split ends inside the committed tokens: 1 on a plain round, 1..k on a speculative one.
            (d.prefix_execution_split_after && (d.cancelled || d.failed || *d.prefix_execution_split_after == 0 ||
                                                *d.prefix_execution_split_after > d.accepted_tokens))) {
            throw std::logic_error("Qwen4: a commit decision is invalid");
        }
    }
    if (block_call_.width != 0) { return commit_block(std::move(pending), decisions[0], start); }
    if (round_width_ > 1) { return commit_verified(std::move(pending), decisions, start); }
    CommitResult out;
    out.row_count = rows.size();
    // After a plain decode round the drafter writes the round's cell (its pending cell moves
    // one position); after the prefill's first token the pending cell stays the prompt's last.
    const bool catch_up = (mtp_ || keeps_context(plan_, static_cast<std::int32_t>(rows.size()))) && plain_round_;
    std::int32_t* commit = catch_up ? spec_host(spec_layout_.commit) : nullptr;
    bool any_cell        = false;
    for (std::size_t row = 0; row < rows.size(); ++row) {
        const auto index = lane_of(rows[row]);
        Lane& lane       = lanes_[index];
        const auto& d    = decisions[row];
        if (commit != nullptr) { commit[row] = 0; }
        out.rows[row].speculative_counters = speculative_counters(lane.speculative);
        if (d.cancelled || d.failed) {
            if (catch_up && lane.mtp_live) {
                // MR2: decode() advanced the state past the round's position at submission and
                // a cancelled row skips the catch-up, so that position's cell becomes the
                // pending one: its residual, which the round exported, becomes the saved one.
                CUDA_CHECK(cudaMemcpyAsync(saved_column(index).data,
                                           static_cast<const std::byte*>(mtp_residuals_.p) + 2ULL * width_ * row,
                                           2ULL * width_, cudaMemcpyDeviceToDevice, device_.stream));
                lane.mtp_cells = lane.state_tokens - 1;
            }
            // Non-finite logits, or KV with no packed form: what the request published may hold that state,
            // so its release withdraws it (prefix_withdraw).
            lane.prefix.withdraw =
                pending.row_failure(row) == runtime::PendingRowFailure::NonFiniteLogits ||
                pending.row_failure(row) == runtime::PendingRowFailure::UnpackableKv;
            lane.constraint_round.clear();
            out.rows[row].speculative = lane.speculative;
            out.rows[row].disposition = d.failed ? runtime::CommitDisposition::FailedReleased
                                                 : runtime::CommitDisposition::CancelledReleased;
            continue;
        }
        if (d.accepted_tokens != 1) { throw std::logic_error("Qwen4: a row commits exactly one token"); }
        commit_constraint_draws(lane, 1);
        record_generated_split(lane, lane.history.size(), 1, d.prefix_execution_split_after);
        lane.history.push_back(pending_tokens_[row]);
        if (commit != nullptr && (lane.mtp_live || dflash2_)) {
            commit[row] = 1;
            any_cell    = true;
        }
        if (lane.proposer) { lane.proposer->append(pending_tokens_[row]); }
        if (lane.phase == Phase::Prefill) { lane.phase = Phase::Decode; }
        if (d.terminal) {
            lane.phase                = Phase::Finishable;
            out.rows[row].disposition = runtime::CommitDisposition::Finishable;
        } else {
            out.rows[row].disposition = runtime::CommitDisposition::Active;
        }
    }
    if (any_cell) {
        upload_pinned(spec_device(spec_layout_.commit), commit, 4ULL * rows.size(), device_.stream);
        if (mtp_) {
            mtp_catch_up(rows, 1, commit);
        } else {
            dflash2_catch_up(rows, 1, commit);
        }
    }
    for (const auto& row : rows) { require_mtp_settled(lanes_[ContractAccess::lane(row)]); }
    for (std::size_t row = 0; row < rows.size(); ++row) {
        if (!decisions[row].cancelled && !decisions[row].failed) {
            Lane& lane = lanes_[ContractAccess::lane(rows[row])];
            prefix_publish(lane, prefix_frontier(lane, false));
        }
    }
    settle_round();
    if (replay_clock_) { replay_clock_->end(device_.stream); }
    charge_commit(rows, start, plain_round_);
    for (std::size_t row = 0; row < rows.size(); ++row) {
        if (decisions[row].cancelled || decisions[row].failed) {
            out.rows[row].timings = final_timings(lanes_[ContractAccess::lane(rows[row])]);
            release(ContractAccess::lane(rows[row]));
        }
    }
    plain_round_ = false;
    ContractAccess::consume(pending);
    pending_transaction_ = 0;
    return out;
}

DiscardResult ProgramImpl::discard(PendingBatch&& pending) noexcept {
    DiscardResult out;
    if (ContractAccess::owner(pending) != this || ContractAccess::transaction(pending) != pending_transaction_) {
        return out;
    }
    abandon_commit_gate(); // before a release may wait for the device
    const auto rows = ContractAccess::rows(pending);
    for (const auto& row : rows) {
        const auto index = ContractAccess::lane(row);
        if (index < options_.max_concurrency && lanes_[index].phase != Phase::Free) { release(index); }
    }
    out.status    = runtime::ConsumeStatus::Consumed;
    out.row_count = rows.size();
    ContractAccess::consume(pending);
    pending_transaction_ = 0;
    round_width_         = 1;
    block_call_               = {};
    deferred_.pending    = false;
    return out;
}

void ProgramImpl::release_finished(SequenceHandle sequence) noexcept {
    try {
        const auto index = lane_of(sequence);
        if (lanes_[index].phase != Phase::Published) {
            diagnostic("Qwen4: release of a lane that is not published", DiagnosticLevel::Error);
            return;
        }
        release(index);
    } catch (...) {
        diagnostic("Qwen4: release of a published lane failed", DiagnosticLevel::Error);
    }
}

FinishResult ProgramImpl::finish_lane(SequenceHandle sequence, bool release_lane) noexcept {
    FinishResult out;
    try {
        const auto index = lane_of(sequence);
        if (lanes_[index].phase != Phase::Finishable) {
            diagnostic("Qwen4: finish of a lane that is not finishable", DiagnosticLevel::Error);
            return out;
        }
        if (!mtp_settled(lanes_[index])) {
            diagnostic("Qwen4: a finished request's MTP cells are out of step with its state", DiagnosticLevel::Warning);
        }
        out.timings           = final_timings(lanes_[index]);
        out.speculative       = lanes_[index].speculative;
        out.ablation_gate     = ablation_decision(lanes_[index]);
        out.constrained_draws = std::move(lanes_[index].constraint_trace);
        if (residency_) {
            const auto& s = residency_->stats();
            const auto& a = lanes_[index].cache_at_admission;
            out.expert_cache = ExpertCacheStats{.routed        = s.routed - a.routed,
                                                .hits          = s.hits - a.hits,
                                                .decode_routed = s.decode_routed - a.decode_routed,
                                                .decode_hits   = s.decode_hits - a.decode_hits};
        }
        if (shows_debug()) { // report_ngram waits for the device, behind another request's prompt call (IC-D280)
            report_cache(lanes_[index]);
            report_ngram(lanes_[index]);
        }
        prefix_finish(lanes_[index], index);
        prefix_note_finished(lanes_[index]);
        // The prompt tokens past the reused prefix that this request's accepted captures made
        // reusable for a later request (Anthropic's cache_creation_input_tokens).
        if (const Lane& lane = lanes_[index]; prefix_ && lane.prefix.reuse) {
            const std::uint32_t deepest     = std::min(std::max(lane.prefix.deepest, lane.prefix.deepest_paused), lane.prompt_tokens);
            const std::uint32_t reused      = lane.prefix.first_reuse.value_or(lane.prefix.reused);
            out.cache_created_prompt_tokens = deepest > reused ? deepest - reused : 0U;
        }
        if (release_lane) {
            release(index);
        } else {
            lanes_[index].phase = Phase::Published;
            testing::count_held_finish();
        }
        out.status = runtime::ConsumeStatus::Consumed;
    } catch (...) {
        // The reply is whole on the host; finishing failed (the device under the enqueued work, a publication).
        // The lane is released (or held published) without more publication, the request completes, and the
        // Engine then recovers the device with this error. A lane that cannot be released fails the Engine.
        out.device_error = std::current_exception();
        try {
            const auto index = lane_of(sequence);
            if (lanes_[index].phase == Phase::Finishable) {
                if (release_lane) {
                    release(index);
                } else {
                    lanes_[index].phase = Phase::Published;
                    testing::count_held_finish();
                }
            }
            out.status = runtime::ConsumeStatus::Consumed;
        } catch (const std::exception& error) {
            diagnostic(std::string("Qwen4: a lane whose finish failed could not be released: ") + error.what(),
                       DiagnosticLevel::Error);
        } catch (...) {
            diagnostic("Qwen4: a lane whose finish failed could not be released", DiagnosticLevel::Error);
        }
    }
    return out;
}

AbortResult ProgramImpl::abort(SequenceHandle sequence) noexcept {
    AbortResult out;
    try {
        const auto index = lane_of(sequence);
        out.timings      = final_timings(lanes_[index]);
        out.speculative  = lanes_[index].speculative;
        out.ablation_gate = ablation_decision(lanes_[index]);
        // A consistent abort (no unit in flight) leaves an endpoint a resend resumes from; inside
        // a layer walk the layers are at different positions, so it leaves none. A published lane
        // has already published its endpoint.
        if (pending_transaction_ == 0 && lanes_[index].phase != Phase::Free &&
            lanes_[index].phase != Phase::Published && !(walk_.active && walk_.lane == index)) {
            lanes_[index].prefix.abandoned = true;
            withdraw_unpackable(index);
            if (!lanes_[index].prefix.withdraw) { prefix_finish(lanes_[index], index); }
        }
        release(index);
        out.status = runtime::ConsumeStatus::Consumed;
    } catch (...) {
        // A device failure while the lane published its endpoint or was released: released here without one,
        // and the Engine recovers the device once this request is answered (FinishResult::device_error).
        out.device_error = std::current_exception();
        try {
            const auto index = lane_of(sequence);
            if (lanes_[index].phase != Phase::Free) { release(index); }
            out.status = runtime::ConsumeStatus::Consumed;
        } catch (...) {}
    }
    return out;
}

bool ProgramImpl::recover_after_failure(runtime::RecoveryCause cause) noexcept {
    struct Steps {
        ProgramImpl& p;
        void open_gates() { p.abandon_commit_gate(); }
        bool needs_refill(runtime::RecoveryCause why) const {
            return p.residency_ && (why == runtime::RecoveryCause::MemoryShortage || p.residency_->half_changed());
        }
        void forget_loans() { p.residency_->forget_loans(); }
        bool wait() {
            p.device_.synchronize();
            return true;
        }
        void release_requests(runtime::RecoveryCause why) {
            // What the prompt calls published before the wait that met the shortage may never have been computed.
            p.clear_prefix_on_release_ = p.clear_prefix_on_release_ || (why == runtime::RecoveryCause::MemoryShortage && p.prefix_);
            p.release_lanes();
        }
        void forget_rounds() {
            p.forget_rounds();
            std::fill(p.grammar_held_.begin(), p.grammar_held_.end(), nullptr); // recorded before a mask's upload, which may have failed
            p.device_.synchronize(); // what the releases enqueued
            p.clear_front_exchange();
            if (p.residency_) { p.residency_->abandon_round(); }
        }
        bool reset_services() {
            return (!p.expert_stream_ || !p.expert_stream_->quarantined()) && (!p.cpu_service_ || p.cpu_service_->reset());
        }
        bool rebuild_stores(runtime::RecoveryCause why, bool refill) {
            if (p.prefix_ && p.clear_prefix_on_release_) {
                p.prefix_->clear();
                p.prefix_withdrawal_ = {}; // its references would name the rebuilt index's entries
                p.paused_captures_.clear();
            } else if (p.prefix_) {
                p.prefix_->drain();
            }
            p.clear_prefix_on_release_ = false;
            if (refill) {
                // Leases no released lane held (an idle resize met the shortage).
                p.stream_lease_ = p.stream_wide_lease_ = p.stream_walk_lease_ = p.work_lease_ = {};
                p.stream_ring_bytes_ = p.stream_wide_bytes_ = p.stream_walk_bytes_ = 0;
                if (!p.residency_->rebuild(p.device_.stream)) { return false; }
                if (p.frames_) { p.frames_->resync(); }
            }
            return why != runtime::RecoveryCause::MemoryShortage || !p.drafter_pool_ || p.drafter_pool_->reset(p.device_.stream);
        }
    };
    return runtime::recover_program(Steps{*this}, cause);
}

void ProgramImpl::release_lanes() noexcept {
    for (std::uint32_t i = 0; i < options_.max_concurrency; ++i) {
        if (lanes_[i].phase != Phase::Free) { release(i); }
    }
}

void ProgramImpl::forget_rounds() noexcept {
    transaction_lane_.reset();
    pause_.reset(); // an open Pause the failure kept poll_context from collecting: in_transaction() would stay true
    pending_transaction_ = 0;
    round_width_         = 1; // an abandoned verification round leaves no width behind (candidates QA-16)
    block_call_               = {};
    deferred_.pending    = false; // the failed round's cache update (shutdown settles the last one's first)
    next_waits_          = {}; // a call that failed before its forward pass: its waits name the released lane's events
}

void ProgramImpl::release_all() noexcept {
    abandon_commit_gate(); // a failed round's gated commit, before anything waits for the device
    release_lanes();
    forget_rounds();
    try { device_.synchronize(); } catch (...) {}
    if (clear_prefix_on_release_) { // a failed round may have published state it never computed
        if (prefix_) { prefix_->clear(); }
        prefix_withdrawal_       = {};
        clear_prefix_on_release_ = false;
    }
}

// The KV pool's device bytes, whichever backing holds it: an elastic range, a topped-up range (which maps even the floor)
// or one allocation. memory() and memory_usage() both read it (candidates EA-08).
std::uint64_t ProgramImpl::kv_mapped_bytes() const noexcept {
    if (kv_elastic_) { return kv_elastic_->mapped_bytes(); }
    if (kv_top_up_vmm_) { return kv_top_up_vmm_->mapped_bytes(); }
    return kv_backing_.bytes;
}

MemorySummary ProgramImpl::memory() const noexcept {
    MemorySummary out;
    out.max_context             = options_.max_context;
    out.kv_capacity             = kv_pages_ * static_cast<std::uint32_t>(kPagedKVPageSize);
    out.kv_capacity_page_groups = kv_pages_;
    out.kv_capacity_max_page_groups = kv_pages_;
    out.kv_cache                = options_.kv_cache;
    out.kv_payload_bytes        = kv_mapped_bytes();
    out.workspace_logical_peak_bytes = work_capacity_;
    const std::uint64_t weights = parameters_.model.device_weight_bytes();
    out.weights                 = ArenaMemorySummary{weights, weights, weights};
    out.workspace               = ArenaMemorySummary{work_capacity_, work_capacity_, work_capacity_};
    // --ablate's direction and a --lora adapter's factors beside the weights' arena (0 without either).
    out.adapter_bytes           = parameters_.ablate_bytes() + parameters_.lora_bytes();
    // The graphs' share of the frames' sizing reserve, and what their startup capture took (serve warns when it
    // took more).
    out.cuda_graph_measured_bytes  = graph_set_.bytes > 0 ? static_cast<std::size_t>(graph_set_.bytes) : 0;
    // A topped-up pool (top_up_kv) was sized after the startup capture: what that took is in its allowance, and
    // the reserve top_up_kv kept is for the graphs still uncaptured; before the top-up, the frames' reserve.
    out.cuda_graph_allowance_bytes =
        sizing_.reserve + (kv_top_up_vmm_ && kv_topped_up_ ? out.cuda_graph_measured_bytes : 0);
    // An elastic pool keeps a fixed reserve and takes the rest back by chunks (internal_reserve, VM-04).
    out.cuda_graph_excess_absorbed = residency_ && residency_->elastic();
    if (residency_) {
        // As the 122B's ExpertOffload::memory_summary reports its cache; the cache only resizes
        // under the VRAM monitor, so without it the startup frames are today's.
        ExpertCacheMemorySummary cache;
        cache.frames         = residency_->frames();
        cache.startup_frames = options_.vram_monitor && frames_ ? frames_->startup_frames() : cache.frames;
        cache.routed_experts = static_cast<std::uint64_t>(c_.stored_layers()) * c_.moe.experts;
        cache.frame_bytes    = residency_->frame_bytes();
        cache.staging_bytes  = plan_.staging;
        cache.ssd_tier       = tier_ != nullptr;
        cache.host_ram_bytes = tier_ ? options_.expert_ram_bytes + options_.expert_unpinned_bytes : bank_host_bytes_;
        if (kv_elastic_ && residency_->elastic()) {
            cache.kv_backed_pages   = pool_->backed_pages();
            cache.kv_capacity_pages = pool_->capacity_pages();
            cache.kv_backed_bytes   = kv_elastic_->mapped_bytes();
        }
        out.expert_cache = cache;
    }
    return out;
}

MemoryUsage ProgramImpl::memory_usage() const noexcept {
    MemoryUsage out;
    const auto& model           = parameters_.model;
    const std::uint64_t draft   = model.draft_device_bytes();
    out.device.weights          = model.device_weight_bytes() - draft;
    out.device.drafter          = draft + plan_.bytes.drafter;
    out.device.adapter          = parameters_.ablate_bytes() + parameters_.lora_bytes(); // --ablate, --lora
    out.device.state            = plan_.bytes.state + plan_.bytes.io - plan_.bytes.drafter;
    out.device.workspace        = work_capacity_;
    out.device.staging          = plan_.bytes.staging + plan_.bytes.residency;
    out.device.cuda_graphs      = graph_set_.bytes > 0 ? static_cast<std::uint64_t>(graph_set_.bytes) : 0;
    out.device.kv               = kv_mapped_bytes();
    if (const std::uint32_t backed = kv_elastic_ ? pool_->backed_pages() : pool_->capacity_pages(); backed != 0) {
        // The pages only the prefix cache holds are its part (each page's share of the pool with its tables).
        const std::uint64_t page      = out.device.kv / backed;
        const std::uint32_t allocated = std::min(pool_->allocated_pages(), backed);
        const std::uint32_t cached    = prefix_ ? std::min(prefix_->index().device_evictable_blocks(), allocated) : 0;
        out.device.prefix  = page * cached;
        out.device.kv     -= out.device.prefix;
        out.device.kv_used = page * (allocated - cached);
    }
    if (residency_) {
        // Frames lent to a prompt's wide arena, its stream ring or a vision window are workspace while lent.
        const std::uint64_t lent  = std::min<std::uint64_t>(residency_->stats().lent_frames, residency_->frames());
        const std::uint64_t pools = residency_->pool_bytes();
        const std::uint64_t lent_bytes = std::min(pools, lent * residency_->frame_bytes());
        out.device.experts       = pools - lent_bytes;
        out.device.expert_frames = residency_->frames() - static_cast<std::uint32_t>(lent);
        out.device.workspace += lent_bytes;
        const std::uint64_t keys = static_cast<std::uint64_t>(c_.stored_layers()) * c_.moe.experts;
        if (tier_) {
            // The pinned slots and the committed unpinned records; the keys they hold (a slot's resident or shadow,
            // a record's) are disjoint. The rest are read from the artifact on the SSD (at the largest record).
            const std::uint64_t record = tier_->record_bytes();
            out.host.experts           = tier_->pinned_bytes() + static_cast<std::uint64_t>(tier_->unpinned_committed()) * record;
            const std::uint64_t held =
                std::min<std::uint64_t>(keys, tier_->controller().resident_count() + tier_->unpinned_held());
            out.host.expert_records = held;
            out.ssd.expert_records  = keys - held;
            out.ssd.experts         = out.ssd.expert_records * record;
        } else {
            out.host.experts        = bank_host_bytes_;
            out.host.expert_records = keys;
        }
    }
    // The banks' records are among the model's host objects when every expert is loaded into RAM.
    const std::uint64_t host_weights = model.host_weight_bytes();
    out.host.weights = tier_ || !residency_ ? host_weights : host_weights - std::min(host_weights, bank_host_bytes_);
    // The n-gram table: in RAM whole, or (--ngram-residency volume) on the SSD behind a row cache, whose filled rows
    // are the table's only part in RAM.
    const NgramTableConfig& table      = volume_.table();
    const std::uint64_t table_bytes    = NgramVolume::resident_bytes(table);
    const std::uint64_t rows_in_ram    = std::min(volume_.rows_in_ram(), table.rows);
    out.host.ngram      = volume_.resident() ? table_bytes : NgramVolume::cache_bytes(table);
    out.host.ngram_used = volume_.resident() ? table_bytes : rows_in_ram * table.row_bytes;
    if (!volume_.resident() && table.rows != 0) {
        out.ssd.ngram = table_bytes - static_cast<std::uint64_t>(static_cast<double>(table_bytes) *
                                                                 (static_cast<double>(rows_in_ram) /
                                                                  static_cast<double>(table.rows)));
    }
    out.host.staging = kUploadStagingRingBytes + pinned_buffer_bytes();
    out.vram_headroom = sizing_.headroom; // the frames' sizing kept it free
    return out;
}

std::size_t ProgramImpl::decode_budget(std::uint32_t tokens) {
    // The fill phase: until this session promoted or landed as many experts as there are frames.
    // Seeded frames (a warm start) do not end it: promotions only follow misses, so a workload
    // the saved state matches promotes little anyway, while one it does not match replaces the
    // seeded experts at the fill rate instead of the steady-state rate.
    const ExpertResidency::Stats& stats = residency_->stats();
    return decode_promotions_.budget(tokens, stats.promotions + stats.landed < residency_->frames(), promotion_interval());
}

void ProgramImpl::defer_round(std::int32_t columns, std::uint32_t tokens, bool live, std::int32_t width,
                     std::span<const std::uint32_t> lanes, bool to_proposal) {
    settle_round();
    deferred_ = {.columns     = columns,
                 .tokens      = tokens,
                 .live        = live,
                 .pending     = true,
                 .width       = width,
                 .to_proposal = to_proposal};
    for (std::size_t b = 0; b < lanes.size() && b < deferred_.lanes.size(); ++b) {
        deferred_.lanes[b] = static_cast<std::int32_t>(lanes[b]);
    }
}

void ProgramImpl::settle_round() {
    if (!deferred_.pending) { return; }
    deferred_.pending = false;
    const std::size_t budget = decode_budget(deferred_.tokens);
    if (trace_) {
        const std::int32_t width = deferred_.live ? deferred_.width : 1;
        trace_round(deferred_.live ? RouteTraceKind::Verify : RouteTraceKind::Decode, deferred_.columns / width,
                    width, deferred_.tokens, budget, RouteTrace::kUnknownPosition,
                    deferred_.live ? std::span<const std::uint8_t>(live_.data(),
                                                                   static_cast<std::size_t>(deferred_.columns))
                                   : std::span<const std::uint8_t>{},
                    std::span<const std::int32_t>(deferred_.lanes.data(),
                                                  static_cast<std::size_t>(deferred_.columns / width)));
    }
    const std::int32_t rows = deferred_.live ? deferred_.columns / deferred_.width : deferred_.columns;
    const std::uint64_t routed = residency_->stats().decode_routed, hits = residency_->stats().decode_hits;
    residency_->after_round(device_.stream, deferred_.columns, budget,
                            deferred_.live ? std::span<const std::uint8_t>(live_.data(),
                                                                           static_cast<std::size_t>(deferred_.columns))
                                           : std::span<const std::uint8_t>{},
                            std::span<const std::int32_t>(deferred_.lanes.data(), static_cast<std::size_t>(rows)));
    if (follows_text()) { decode_promotions_.observe(residency_->stats().decode_hits - hits, residency_->stats().decode_routed - routed); }
    if (drafter_pool_) { // the drafter pool: before the next round's drafts
        drafter_pool_->step(device_.stream);
        report_drafter_pool();
    }
    apply_vram_target(false);
}

} // namespace infernix::models::qwen4::detail
