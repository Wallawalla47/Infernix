#include "models/inkling2/program/program_impl.h"
#include "core/plan_exceeded.h"

namespace infernix::models::inkling2::detail {

std::array<cudaEvent_t, 2> ProgramImpl::take_timing_pair() {
    std::array<cudaEvent_t, 2> pair{};
    for (cudaEvent_t& event : pair) {
        if (!timing_events_.empty()) {
            event = timing_events_.back();
            timing_events_.pop_back();
        } else {
            CUDA_CHECK(cudaEventCreate(&event));
        }
    }
    return pair;
}

void ProgramImpl::settle_prefill_events(Lane& lane, bool all) {
    const auto settle = [&](std::vector<std::array<cudaEvent_t, 2>>& events, std::uint64_t& total) {
        std::size_t kept = 0;
        for (const std::array<cudaEvent_t, 2> pair : events) {
            if (!all && cudaEventQuery(pair[1]) == cudaErrorNotReady) {
                events[kept++] = pair;
                continue;
            }
            float ms = 0.0F;
            if (cudaEventElapsedTime(&ms, pair[0], pair[1]) == cudaSuccess && ms > 0.0F) {
                total += static_cast<std::uint64_t>(static_cast<double>(ms) * 1.0e6);
            }
            (void)cudaGetLastError(); // an unrecorded pair (a failed call) reports an error that is not sticky
            timing_events_.push_back(pair[0]);
            timing_events_.push_back(pair[1]);
        }
        events.resize(kept);
    };
    settle(lane.vision_events, lane.vision_device_ns);
    settle(lane.prefill_events, lane.prefill_device_ns);
}

std::uint32_t ProgramImpl::wave_unit(std::uint64_t processed, std::uint32_t remaining) {
    constexpr std::uint32_t cap = kDefaultPrefillChunk;
    const std::uint32_t calls   = (remaining + cap - 1U) / cap; // at least 2
    if (calls == 2) { // the call after it is the last: the cut that costs the fewest waves, the largest first call of those
        std::uint32_t best = cap;
        double best_ms     = 0.0;
        bool first         = true;
        for (std::uint32_t c = cap; c + cap >= remaining && c >= 64U; c -= 64U) {
            const double ms = attention_waves(c) * wave_ms(processed) + attention_waves(remaining - c) * wave_ms(processed + c);
            if (first || ms < best_ms) { best = c, best_ms = ms, first = false; }
        }
        return best;
    }
    // Of the calls before the last, how many may be kWaveUnit columns without one more call; the first `forced` may not.
    const std::uint32_t slack  = calls * cap - remaining;
    const std::uint32_t spare  = std::min(slack / (cap - kWaveUnit), calls - 1U);
    const std::uint32_t forced = calls - 1U - spare;
    double saved               = 0.0;
    for (std::uint32_t i = 0; i < forced; ++i) { saved += wave_ms(processed + std::uint64_t{i} * cap); }
    return forced == 0 || saved > kCallMs + wave_ms(processed + remaining) ? kWaveUnit : cap;
}

std::uint32_t ProgramImpl::prefill_unit(const Lane& lane) const {
    const std::uint32_t remaining = lane.prompt_tokens - lane.processed;
    std::uint32_t chunk           = std::min<std::uint32_t>(o_.prefill_chunk, remaining);
    if (o_.prefill_chunk == kDefaultPrefillChunk && remaining > chunk) { chunk = wave_unit(lane.processed, remaining); }
    for (const runtime::prefix_cache::PlannedTap& tap : lane.prefix.taps) {
        if (tap.placement != runtime::prefix_cache::TapPlacement::Exact || tap.position <= lane.processed) { continue; }
        if (tap.position + capture_reach() < lane.processed + chunk) { chunk = tap.position - lane.processed; }
        break;
    }
    // --dynamic-ablation: a unit holds at most one pending user message's end (its probe is the call's), so a unit
    // ends at the first it would pass (the next unit starts at the position after it).
    if (const std::optional<std::uint32_t> p = undecided_gate(lane);
        p && *p >= lane.processed && *p < lane.processed + chunk) {
        chunk = *p - lane.processed + 1U;
    }
    return chunk;
}

bool ProgramImpl::prefill_joins(std::span<const SequenceHandle> units, SequenceHandle companion) const {
    if (lossless_ || units.empty() || units.size() >= lanes_.size()) { return false; }
    const Lane* joining = prefilling(companion);
    if (joining == nullptr) { return false; }
    const std::uint32_t unit = prefill_unit(*joining);
    if (joining->processed + unit != joining->prompt_tokens) { return false; }
    // The call waits for the tower's steps of all its prompts: one whose picture is still to be encoded does not join prompts that are
    // ready.
    const auto encodes = [&](const Lane& lane, std::uint32_t count) {
        return lane.images && !encoded_images_.has(lane.images, image_slices(*lane.images, lane.processed, count));
    };
    bool ready            = true;
    std::uint64_t columns = unit;
    for (const SequenceHandle& s : units) {
        const Lane* lane = prefilling(s);
        if (lane == nullptr || lane == joining) { return false; }
        const std::uint32_t own = prefill_unit(*lane);
        columns += own;
        ready = ready && !encodes(*lane, own);
    }
    return columns <= static_cast<std::uint64_t>(forward_.capacity()) && !(ready && encodes(*joining, unit));
}

PrefillGroupProgress ProgramImpl::advance_prefill_group(std::span<const SequenceHandle> sequences, runtime::TokenMaskProvider* masks) {
    const auto start = Clock::now();
    if (pending_) { throw std::logic_error("Inkling 2: a pending batch awaits its commit"); }
    if (lossless_ || sequences.empty() || sequences.size() > lanes_.size()) {
        throw std::invalid_argument("Inkling 2: a prefill group is 1-8 prefilling lanes, not on --lossless");
    }
    struct Unit {
        std::uint32_t index = 0, chunk = 0, column = 0;
        bool last = false, timed = false;
        std::array<cudaEvent_t, 2> events{};
    };
    std::vector<Unit> units;
    CallPlan call;
    call.prompt = true;
    std::uint32_t call_lanes = 0;
    for (const SequenceHandle& s : sequences) {
        Unit u;
        u.index = lane_of(s);
        if (prefilling(s) == nullptr) { throw std::logic_error("Inkling 2: a prefill group's lane is not prefilling"); }
        for (const Unit& other : units) {
            if (other.index == u.index) { throw std::logic_error("Inkling 2: a lane twice in a prefill group"); }
        }
        const Lane& lane = lanes_[u.index];
        u.chunk          = prefill_unit(lane);
        u.last           = lane.processed + u.chunk == lane.prompt_tokens;
        u.column         = static_cast<std::uint32_t>(call.tokens.size());
        for (std::uint32_t i = 0; i < u.chunk; ++i) {
            call.tokens.push_back(lane.tokens[lane.processed + i]);
            call.lane.push_back(static_cast<std::int32_t>(u.index));
            call.position.push_back(static_cast<std::int32_t>(lane.processed + i));
        }
        call_lanes = std::max(call_lanes, u.index + 1);
        units.push_back(u);
    }
    if (!within_plan(call.tokens.size() <= static_cast<std::size_t>(forward_.capacity()))) {
        throw PlanExceeded("Inkling 2: a prefill group wider than the prefill chunk");
    }
    if (std::ranges::any_of(units, [&](const Unit& u) { return encode_ahead(u.index, u.chunk); })) {
        PrefillGroupProgress out;
        out.timing = timing_since(start);
        for (const Unit& u : units) {
            lanes_[u.index].prefill_ns += elapsed_ns(start);
            out.lanes.push_back(encoding_progress(lanes_[u.index]));
            out.lanes.back().timing = out.timing;
        }
        return out;
    }
    // first: each sequence's first position (every lane's sequence starts at 0).
    call.first.assign(call_lanes, 0);
    // Each lane's device prefill time is the whole call's (its unit took that long): a pair of events a timed lane,
    // as advance_prefill's.
    for (Unit& u : units) {
        Lane& lane = lanes_[u.index];
        settle_prefill_events(lane, false);
        u.timed = lane.processed + u.chunk > lane.timed;
        if (lane.gate_recompute) { lane.gate_prefill_tokens += new_positions(lane, u.chunk); }
        if (u.timed) {
            u.events = take_timing_pair();
            lane.prefill_events.push_back(u.events);
        }
    }
    upload(call);
    for (const Unit& u : units) {
        if (u.timed) { CUDA_CHECK(cudaEventRecord(u.events[0], device_.stream)); }
    }
    // --dynamic-ablation: the undecided lanes whose gate position the call holds probe it (gate_row(slot)).
    std::vector<std::uint32_t> probed; // lane indices, in slot order
    std::vector<Forward::GateColumn> gate_columns;
    const GateCaptureGuard gate_guard{forward_};
    for (const Unit& u : units) {
        if (const std::optional<std::uint32_t> column = probe_column(lanes_[u.index], u.chunk)) {
            gate_columns.push_back({static_cast<std::int32_t>(u.column + *column),
                                    gate_row(static_cast<std::uint32_t>(probed.size()))});
            probed.push_back(u.index);
        }
    }
    if (!gate_columns.empty()) { forward_.set_gate_capture(gate_->layers, std::move(gate_columns)); }
    run_forward(0, 0, [&] {
        for (const Unit& u : units) {
            Lane& lane = lanes_[u.index];
            overlay_images(lane.images, lane.processed, u.chunk, u.column, u.timed ? &lane : nullptr);
        }
    });
    forward_.clear_gate_capture();
    if (drafter_) { drafter_->append(0, static_cast<std::int32_t>(call.tokens.size()), device_.stream); }
    if (dflash2_) {
        for (const Unit& u : units) {
            dflash2_->context(static_cast<std::int32_t>(u.column), static_cast<std::int32_t>(u.chunk), device_.stream);
        }
    }
    for (const Unit& u : units) { // while the call runs; a prompt's last tokens once its first token's draw is launched (sample)
        if (!u.last) { index_copies(u.index, lanes_[u.index].processed + u.chunk); }
    }
    // The probes decide before the heads: a Cut lane's prompt is not complete (it prefills again with the cut).
    if (!probed.empty()) { (void)decide_gates(probed); }
    const auto restarting = [&](const Unit& u) {
        return std::find(probed.begin(), probed.end(), u.index) != probed.end() &&
               lanes_[u.index].gate == Lane::Gate::Cut;
    };
    PrefillGroupProgress out;
    std::vector<std::int32_t> heads;
    for (std::uint32_t i = 0; i < units.size(); ++i) {
        if (!units[i].last || restarting(units[i])) { continue; }
        heads.push_back(static_cast<std::int32_t>(units[i].column + units[i].chunk - 1));
        out.completed.push_back(i);
    }
    if (!heads.empty()) { forward_.head_rows(heads, device_.stream); }
    for (const Unit& u : units) {
        if (u.timed) { CUDA_CHECK(cudaEventRecord(u.events[1], device_.stream)); }
    }
    if (std::any_of(units.begin(), units.end(), restarting)) {
        // restart_cut settles its lane's events, whose ends follow the heads queued above.
        const auto wait = Clock::now();
        CUDA_CHECK(cudaStreamSynchronize(device_.stream));
        wait_ns_ += elapsed_ns(wait);
    }
    for (const Unit& u : units) {
        Lane& lane = lanes_[u.index];
        lane.processed += u.chunk;
        const std::size_t captured = lane.prefix.captures.size();
        publish_prefill(u.index);
        PrefillProgress p;
        p.snapshot_published = lane.prefix.captures.size() != captured;
        p.summary = {.prompt_tokens        = lane.prompt_tokens,
                     .reused_prompt_tokens = lane.reused_prompt,
                     .prefix_reuse_path = lane.reused_prompt != 0 ? PrefixReusePath::HybridSnapshot : PrefixReusePath::Root};
        p.recut_prompt_tokens     = recut_positions(lane, u.chunk);
        p.processed_prompt_tokens = lane.processed > lane.counted ? lane.processed - lane.counted : 0U;
        lane.counted              = std::max(lane.counted, lane.processed);
        lane.timed                = std::max(lane.timed, lane.processed);
        p.complete                = u.last && !restarting(u);
        if (restarting(u)) {
            p.rewound_prompt_tokens = restart_cut(u.index);
            p.capacity_released     = true;
        }
        out.lanes.push_back(std::move(p));
    }
    if (!out.completed.empty()) {
        const std::uint64_t transaction = ++transaction_;
        const bool device_readouts      = device_readout();
        std::vector<SequenceHandle> rows;
        std::vector<std::uint32_t> indices;
        std::vector<std::int32_t> logit_rows;
        for (std::size_t r = 0; r < out.completed.size(); ++r) {
            const std::uint32_t index = units[out.completed[r]].index;
            rows.push_back(handle(index));
            indices.push_back(index);
            logit_rows.push_back(static_cast<std::int32_t>(r)); // head_rows' row r
            // A readout reads its logits before a token constraint masks them in place for the sampler: on the host
            // here (the lossless route), otherwise on the device ahead of the sample (enqueue_readouts).
            const Lane& lane = lanes_[index];
            if (!device_readouts && !lane.options.readout_tokens.empty()) {
                out.lanes[out.completed[r]].readout = readout(lane, static_cast<std::int32_t>(r));
            }
        }
        if (device_readouts) { enqueue_readouts(indices); }
        std::optional<RowSubset> subset;
        if (masks != nullptr) { subset.emplace(*masks, out.completed); }
        sample(rows, indices, logit_rows, ops::kSamplePurposePrefill, subset ? &*subset : nullptr);
        if (device_readouts) {
            for (std::size_t r = 0; r < indices.size(); ++r) {
                const Lane& lane = lanes_[indices[r]];
                if (!lane.options.readout_tokens.empty()) { out.lanes[out.completed[r]].readout = take_readout(lane, r); }
            }
        }
        for (const Unit& u : units) { settle_prefill_events(lanes_[u.index], true); } // the sample synchronized
        out.timing = timing_since(start);
        out.pending.emplace(ContractAccess::batch(this, transaction, rows, {sampled_tokens_.data(), rows.size()},
                                                  out.timing, {failures_.data(), rows.size()}));
        pending_      = transaction;
        pending_kind_ = PendingKind::Prefill;
    } else {
        out.timing = timing_since(start);
    }
    for (std::size_t i = 0; i < units.size(); ++i) {
        lanes_[units[i].index].prefill_ns += elapsed_ns(start);
        out.lanes[i].timing = out.timing;
    }
    return out;
}

PrefillProgress ProgramImpl::advance_prefill(SequenceHandle sequence, runtime::TokenMaskProvider* masks) {
    const auto start = Clock::now();
    if (pending_) { throw std::logic_error("Inkling 2: a pending batch awaits its commit"); }
    const std::uint32_t index = lane_of(sequence);
    Lane& lane                = lanes_[index];
    if (lane.processed >= lane.prompt_tokens) { throw std::logic_error("Inkling 2: the prompt is already prefilled"); }
    const std::uint32_t chunk = prefill_unit(lane);
    const bool last           = lane.processed + chunk == lane.prompt_tokens;
    if (encode_ahead(index, chunk)) {
        PrefillProgress out = encoding_progress(lane);
        out.timing          = timing_since(start);
        lane.prefill_ns += elapsed_ns(start);
        return out;
    }
    CallPlan call;
    // first: the sequence's first position (every lane's sequence starts at 0), not the call's first column.
    call.first.assign(index + 1, 0);
    call.prompt = true;
    for (std::uint32_t i = 0; i < chunk; ++i) {
        call.tokens.push_back(lane.tokens[lane.processed + i]);
        call.lane.push_back(static_cast<std::int32_t>(index));
        call.position.push_back(static_cast<std::int32_t>(lane.processed + i));
    }
    // The call is timed on the device (prefill_events) unless it only rebuilds positions already timed (a prompt
    // resumed below its paused frontier), as its tokens are not counted again.
    settle_prefill_events(lane, false);
    const bool timed = lane.processed + chunk > lane.timed;
    if (lane.gate_recompute) { lane.gate_prefill_tokens += new_positions(lane, chunk); }
    // Held by the lane at once, so a call that throws returns them with it (an unrecorded end reads no time).
    std::array<cudaEvent_t, 2> events{};
    if (timed) {
        events = take_timing_pair();
        lane.prefill_events.push_back(events);
    }
    // --dynamic-ablation: the chunk holding an undecided lane's gate position probes it (the stock model's state).
    const std::optional<std::uint32_t> gate_column = probe_column(lane, chunk);
    const GateCaptureGuard gate_guard{forward_};
    if (lossless_) {
        if (timed) { CUDA_CHECK(cudaEventRecord(events[0], device_.stream)); }
        run_lossless(index, call, last);
    } else {
        upload(call);
        if (timed) { CUDA_CHECK(cudaEventRecord(events[0], device_.stream)); }
        if (gate_column) { forward_.set_gate_capture(gate_->layers, {{static_cast<std::int32_t>(*gate_column), gate_row(0)}}); }
        run_forward(static_cast<std::int32_t>(chunk) - 1, last ? 1 : 0,
                    [&] { overlay_images(lane.images, lane.processed, chunk, 0, timed ? &lane : nullptr); });
        forward_.clear_gate_capture();
        if (drafter_) { drafter_->append(0, static_cast<std::int32_t>(chunk), device_.stream); } // its context rows
        if (dflash2_) { dflash2_->context(0, static_cast<std::int32_t>(chunk), device_.stream); }
    }
    if (timed) { CUDA_CHECK(cudaEventRecord(events[1], device_.stream)); }
    if (!last) { index_copies(index, lane.processed + chunk); } // while the device runs the call (the last: sample)
    lane.processed += chunk;
    const std::size_t captured = lane.prefix.captures.size();
    publish_prefill(index);
    PrefillProgress out;
    out.snapshot_published = lane.prefix.captures.size() != captured;
    // The admission's terms: the tokens the first binding restored from a snapshot (none at a root start).
    out.summary = {.prompt_tokens        = lane.prompt_tokens,
                   .reused_prompt_tokens = lane.reused_prompt,
                   .prefix_reuse_path = lane.reused_prompt != 0 ? PrefixReusePath::HybridSnapshot : PrefixReusePath::Root};
    // The prompt positions past those the Engine was told of (the Engine sums them): a prompt resumed below its
    // paused frontier reports nothing until it passes it again.
    out.recut_prompt_tokens     = recut_positions(lane, chunk);
    out.processed_prompt_tokens = lane.processed > lane.counted ? lane.processed - lane.counted : 0U;
    lane.counted                = std::max(lane.counted, lane.processed);
    lane.timed                  = std::max(lane.timed, lane.processed);
    // The probe decides before anything is sampled: a Cut request prefills its prompt again with the cut (its
    // stock pass's blocks and snapshots are the cache's), and the Engine sees a prompt not yet complete.
    if (gate_column && decide_gates({&index, 1}) != 0) {
        out.rewound_prompt_tokens = restart_cut(index);
        out.capacity_released = true;
        out.timing            = timing_since(start);
        lane.prefill_ns += elapsed_ns(start);
        return out;
    }
    out.complete                = last;
    if (last) {
        const std::uint64_t transaction = ++transaction_;
        const SequenceHandle row        = handle(index);
        // The head ran over the chunk's last column only: its logits are row 0. A readout reads them before a
        // token constraint masks them in place for the sampler.
        const bool device_readouts = device_readout();
        if (!lane.options.readout_tokens.empty() && !device_readouts) { out.readout = readout(lane, 0); }
        if (device_readouts) { enqueue_readouts({&index, 1}); }
        sample({&row, 1}, {&index, 1}, 0, ops::kSamplePurposePrefill, masks);
        if (device_readouts && !lane.options.readout_tokens.empty()) { out.readout = take_readout(lane, 0); }
        settle_prefill_events(lane, true); // the sample synchronized the stream
        out.timing = timing_since(start);
        out.pending.emplace(ContractAccess::batch(this, transaction, {&row, 1}, {sampled_tokens_.data(), 1},
                                                  out.timing, {failures_.data(), 1}));
        pending_      = transaction;
        pending_kind_ = PendingKind::Prefill;
    } else {
        out.timing = timing_since(start);
    }
    lane.prefill_ns += elapsed_ns(start);
    return out;
}

PendingBatch ProgramImpl::decode(std::span<const SequenceHandle> sequences, std::span<const runtime::RoundBudget> budgets, runtime::TokenMaskProvider* masks) {
        const auto start = Clock::now();
        if (pending_) { throw std::logic_error("Inkling 2: a pending batch awaits its commit"); }
        if (sequences.empty() || sequences.size() > lanes_.size()) { throw std::invalid_argument("Inkling 2: a decode of 1-8 rows"); }
        round_captured_ = false; // instantiate_graph and rows_graph's evictions set it
        // A row's round licenses at most its remaining generated tokens: a DSpark round needs two of them.
        const std::uint32_t remaining = budgets.empty() ? 0U : budgets[0].generated_tokens_remaining;
        if (remaining >= 2 && dspark_round(sequences)) {
            // N-gram copies: the round verifies a copy instead when the policy takes one (propose_copy).
            if (copy_window() != 0 && propose_copy(lane_of(sequences[0]), remaining) > 0) {
                // --ngram-tree-nodes: a tree of the copy and the history's other sources where the policy takes one
                // (a grammar's row, or a penalised one, verifies chains).
                if (ngram_trees() && !lanes_[lane_of(sequences[0])].penalties && !(masks != nullptr && masks->constrained(0))) {
                    if (const runtime::speculative::NgramTree tree = ngram_tree_for(lane_of(sequences[0]), remaining); tree.tree()) {
return decode_tree(sequences[0], tree.row, tree.drafts,
                   {.neural = false, .chain = copy_count_, .remaining = remaining}, masks, start);
                    }
                }
                return decode_copy(sequences[0], masks, start);
            }
            if (drafting()) { return decode_dspark(sequences[0], remaining, masks, start); }
        }
        if (lossless_) { return decode_lossless(sequences, masks, start); }
        // Several rows draft together (decode_dspark_rows), unless the round's width verifies no draft: it then
        // decodes plainly below.
        bool drafted = false;
        if (dspark_rows_round(sequences, budgets)) {
            if (std::optional<PendingBatch> batch = decode_dspark_rows(sequences, budgets, masks, start)) {
                return std::move(*batch);
            }
            drafted = true;
        }
        if (drafting() && (sequences.size() == 1 || drafted)) { // a plain round of drafting rows
            for (const SequenceHandle& s : sequences) { ++lanes_[lane_of(s)].fallback; }
        }
        std::vector<std::uint32_t> rows;
        for (const SequenceHandle& s : sequences) { rows.push_back(lane_of(s)); }
        // A lane's columns are consecutive and lanes ascend in the call; rows keep the Engine's order.
        std::vector<std::uint32_t> order = rows;
        std::sort(order.begin(), order.end());
        CallPlan call;
        call.first.assign(order.back() + 1, 0);
        bool uniform = true;
        std::map<std::uint32_t, std::int32_t> last_column;
        for (const std::uint32_t index : order) {
            Lane& lane = lanes_[index];
            if (lane.processed >= lane.tokens.size()) { throw std::logic_error("Inkling 2: a decode row has no input"); }
            // Forced tokens past what one call takes of a lane (a long --thinking-budget-message) run first.
            constexpr auto widest = static_cast<std::uint32_t>(ops::inkling2::kMaxAttentionLaneColumns);
            while (lane.tokens.size() - lane.processed > widest) { continue_lane(index, lane.processed + widest); }
            const auto inputs = static_cast<std::uint32_t>(lane.tokens.size() - lane.processed);
            uniform = uniform && inputs == 1;
            for (std::uint32_t i = 0; i < inputs; ++i) {
                call.tokens.push_back(lane.tokens[lane.processed + i]);
                call.lane.push_back(static_cast<std::int32_t>(index));
                call.position.push_back(static_cast<std::int32_t>(lane.processed + i));
            }
            last_column[index] = static_cast<std::int32_t>(call.tokens.size()) - 1;
        }
        upload(call);
        const auto columns = static_cast<std::int32_t>(call.tokens.size());
        std::vector<std::int32_t> logit_rows;
        for (const std::uint32_t index : rows) { logit_rows.push_back(last_column[index]); }
        // Rows sample in the Engine's order; their logits rows in the call's column order.
        const std::uint64_t transaction = ++transaction_;
        // A plain round of rows that could draft together measures the cost line rounds of drafts are weighed against.
        const bool timed = rows.size() >= 2 && rows_eligible(sequences, budgets);
        float device_ms  = 0.0F;
        if (uniform && o_.use_cuda_graph) {
            decode_graph(static_cast<std::int32_t>(order.back()) + 1, columns, rows, logit_rows, masks,
 timed ? &device_ms : nullptr);
        } else {
            // A lane's columns are consecutive (its pending input and forced tokens): DFlash2's context a lane at a time.
            run_decode_call(columns, uniform ? DraftContext::Columns : DraftContext::Caller);
            if (dflash2_ && !uniform) {
                for (const std::uint32_t index : order) {
                    const Lane& lane    = lanes_[index];
                    const auto inputs   = static_cast<std::int32_t>(lane.tokens.size() - lane.processed);
                    const std::int32_t last = last_column[index];
                    dflash2_->context(last - inputs + 1, inputs, device_.stream);
                }
            }
            stage_sample(rows, logit_rows, ops::kSamplePurposeDecode, masks);
            fill_staged_masks(masks);
            launch_sample(rows.size(), logit_rows, ops::kSamplePurposeDecode);
            finish_sample(rows.size());
        }
        for (const std::uint32_t index : order) {
            Lane& lane     = lanes_[index];
            lane.processed = static_cast<std::uint32_t>(lane.tokens.size());
        }
        const std::uint64_t ns = elapsed_ns(start);
        // N-gram copies without a drafter weigh a copy against a plain one-row round (copy_choice).
        if (copy_window() != 0 && !drafting() && rows.size() == 1 && !round_captured_) {
            OneRowCost& cost = one_row_cost(lanes_[rows[0]].processed);
            rate_ms(cost.plain_ms, static_cast<double>(ns) * 1e-6, ++cost.plain_n);
        }
        if (timed && !round_captured_) {
            RowsCost& cost = rows_cost(sequences);
            if (drafted) {
                // A drafted round whose width verified nothing: its drafts were spent for the rows' plain tokens.
                ++cost.draft_samples;
                rate_ms(cost.draft_wall, static_cast<double>(ns) * 1e-6, cost.draft_samples, cost.plain_wall);
                rate(cost.draft_tokens, static_cast<double>(rows.size()), cost.draft_samples);
            } else if (device_ms > 0.0F) {
                ++cost.plain_samples;
                rate_ms(cost.plain_ms, device_ms, cost.plain_samples);
                rate_ms(cost.plain_wall, static_cast<double>(ns) * 1e-6, cost.plain_samples, cost.draft_wall);
            }
        }
        for (const std::uint32_t index : rows) {
            lanes_[index].decode_ns += ns;
            lanes_[index].decode_share_ns += ns / rows.size();
        }
        pending_      = transaction;
        pending_kind_ = PendingKind::Decode;
        return ContractAccess::batch(this, transaction, sequences, {sampled_tokens_.data(), sequences.size()},
             timing_since(start), {failures_.data(), sequences.size()});
    }

runtime::ExecutionTiming ProgramImpl::append_forced(std::span<const SequenceHandle> sequences, std::span<const TokenId> tokens, std::uint32_t stride) {
        const auto start = Clock::now();
        if (pending_) { throw std::logic_error("Inkling 2: a pending batch awaits its commit"); }
        if (stride == 0 || tokens.size() != sequences.size() * stride) {
            throw std::invalid_argument("Inkling 2: forced tokens are row-major, `stride` a row");
        }
        for (std::size_t row = 0; row < sequences.size(); ++row) {
            Lane& lane = lanes_[lane_of(sequences[row])];
            for (std::uint32_t i = 0; i < stride; ++i) {
                const TokenId id = tokens[row * stride + i];
                if (id < 0 || id >= vocab_) { throw std::invalid_argument("Inkling 2: a forced token is outside the vocabulary"); }
                lane.forced.push_back(static_cast<std::uint32_t>(lane.tokens.size()));
                lane.tokens.push_back(id); // processed by the lane's next decode call, with its pending input
            }
        }
        return timing_since(start);
    }

CommitResult ProgramImpl::commit(PendingBatch&& pending, std::span<const runtime::CommitDecision> decisions) {
    const auto start = Clock::now();
    if (ContractAccess::owner(pending) != this || !pending_ || ContractAccess::transaction(pending) != *pending_) {
        throw std::logic_error("Inkling 2: commit of a foreign or stale pending batch");
    }
    const auto rows = ContractAccess::rows(pending);
    if (decisions.size() != rows.size()) { throw std::logic_error("Inkling 2: commit decisions are not row aligned"); }
    CommitResult out;
    out.row_count = rows.size();
    for (std::size_t row = 0; row < rows.size(); ++row) {
        const std::uint32_t index = ContractAccess::lane(rows[row]);
        Lane& lane                = lanes_[index];
        const auto& d             = decisions[row];
        if ((d.cancelled && d.failed) || (d.failed && (d.accepted_tokens != 0 || !d.terminal)) ||
            (!d.cancelled && d.failed != (failures_[row] != runtime::PendingRowFailure::None))) {
            throw std::logic_error("Inkling 2: a commit decision is invalid");
        }
        if (d.cancelled || d.failed) {
            lane.constraint_round.clear();
            speculative_of(lane, out.rows[row]); // what it drafted so far: left at zero, the server's totals went down (IC-D286)
            out.rows[row].disposition = d.failed ? runtime::CommitDisposition::FailedReleased
                                                 : runtime::CommitDisposition::CancelledReleased;
            continue;
        }
        if (pending_draft_.active) {
            // A DSpark row: its accepted prefix; the lane holds positions F .. F + accepted - 1, its last token
            // pending.
            if (d.accepted_tokens == 0 || d.accepted_tokens > static_cast<std::uint32_t>(row_counts_[row])) {
                throw std::logic_error("Inkling 2: a DSpark row commits 1 .. its licensed tokens");
            }
            for (std::uint32_t i = 0; i < d.accepted_tokens; ++i) {
                lane.tokens.push_back(round_tokens_[row * pending_draft_.stride + i]);
            }
            lane.processed = pending_firsts_[row] + d.accepted_tokens;
        } else {
            if (d.accepted_tokens != 1) { throw std::logic_error("Inkling 2: a row commits exactly one token"); }
            lane.tokens.push_back(sampled_tokens_[row]);
            // A token-constrained row's draw is the request's with its token.
            for (ConstrainedDraw& draw : lane.constraint_round) { lane.constraint_trace.push_back(std::move(draw)); }
            lane.constraint_round.clear();
        }
        out.rows[row].disposition =
            d.terminal ? runtime::CommitDisposition::Finishable : runtime::CommitDisposition::Active;
        speculative_of(lane, out.rows[row]);
    }
    if (dflash2_ && pending_draft_.copy) {
        // A copy round's one row: its committed columns (up to kCopyStride, past the commit gather's block of 8) as
        // one sequential run of the lane's, before any later call overwrites the forward's features.
        const auto& d = decisions[0];
        if (!d.cancelled && !d.failed && pending_draft_.shadow) { // a tree round's side path: into the row's lane
            dflash2_->context_into(pending_columns_[0], static_cast<std::int32_t>(d.accepted_tokens),
                                   lane_ids(ContractAccess::lane(rows[0])), device_.stream);
        } else if (!d.cancelled && !d.failed) {
            dflash2_->context(pending_columns_[0], static_cast<std::int32_t>(d.accepted_tokens), device_.stream);
        }
    } else if (dflash2_ && pending_draft_.active) {
        // The verify call's committed columns (each row's accepted prefix: positions F .. F + accepted - 1) into the
        // rings, before any later call overwrites the forward's features; a released row's none.
        std::array<std::int32_t, kMaximumConcurrency> counts{}, firsts{}, slots{};
        for (std::size_t row = 0; row < rows.size(); ++row) {
            const auto& d = decisions[row];
            counts[row]   = d.cancelled || d.failed ? 0 : static_cast<std::int32_t>(d.accepted_tokens);
            firsts[row]   = pending_columns_[row];
            slots[row]    = static_cast<std::int32_t>(ContractAccess::lane(rows[row]));
        }
        if (o_.use_cuda_graph) {
            // The words from pinned memory, the gather and the materializer: one launch per row count.
            dflash2_->stage_commit({counts.data(), rows.size()}, {firsts.data(), rows.size()},
                                   {slots.data(), rows.size()});
            commit_graph(static_cast<std::int32_t>(rows.size())).launch(device_.stream);
        } else {
            dflash2_->context_rows({counts.data(), rows.size()}, {firsts.data(), rows.size()},
                                   {slots.data(), rows.size()}, device_.stream);
        }
    }
    pending_draft_ = {};
    const std::uint64_t ns = elapsed_ns(start);
    for (std::size_t row = 0; row < rows.size(); ++row) {
        Lane& lane = lanes_[ContractAccess::lane(rows[row])];
        if (pending_kind_ == PendingKind::Prefill) {
            lane.prefill_ns += ns;
        } else {
            lane.decode_ns += ns;
            lane.decode_share_ns += ns / rows.size();
        }
    }
    for (std::size_t row = 0; row < rows.size(); ++row) {
        if (decisions[row].cancelled || decisions[row].failed) {
            const std::uint32_t index = ContractAccess::lane(rows[row]);
            out.rows[row].timings     = timings(lanes_[index]);
            release(index);
        }
    }
    out.timing = timing_since(start);
    ContractAccess::consume(pending);
    pending_.reset();
    return out;
}

DiscardResult ProgramImpl::discard(PendingBatch&& pending) noexcept {
    DiscardResult out;
    if (ContractAccess::owner(pending) != this || !pending_ || ContractAccess::transaction(pending) != *pending_) {
        return out;
    }
    out.row_count = ContractAccess::rows(pending).size();
    out.status    = runtime::ConsumeStatus::Consumed;
    for (const SequenceHandle& row : ContractAccess::rows(pending)) {
        const std::uint32_t index = ContractAccess::lane(row);
        if (index < lanes_.size()) { lanes_[index].constraint_round.clear(); }
    }
    ContractAccess::consume(pending);
    pending_.reset();
    pending_draft_ = {};
    return out;
}

FinishResult ProgramImpl::finish(SequenceHandle sequence) noexcept {
    FinishResult out;
    if (!valid(sequence)) { return out; }
    const std::uint32_t index = ContractAccess::lane(sequence);
    out.timings               = timings(lanes_[index]);
    out.status                = runtime::ConsumeStatus::Consumed;
    out.constrained_draws     = std::move(lanes_[index].constraint_trace);
    CommitRowResult stats;
    speculative_of(lanes_[index], stats);
    out.speculative   = std::move(stats.speculative);
    out.ablation_gate = gate_decision(lanes_[index]);
    report_rounds(lanes_[index]);
    out.device_error = keep_reply(index);
    lanes_[index].prefix.finished = true;
    // The prompt tokens past the reused prefix that this request's accepted captures made reusable for a later
    // request (Anthropic's cache_creation_input_tokens), as the other families report them.
    if (const Lane& lane = lanes_[index]; prefix_ && lane.prefix.reuse) {
        const std::uint32_t deepest =
            std::min<std::uint32_t>(std::max(lane.reused_prompt, lane.prefix.deepest_capture),
                                    static_cast<std::uint32_t>(lane.prompt_tokens));
        out.cache_created_prompt_tokens = deepest > lane.reused_prompt ? deepest - lane.reused_prompt : 0U;
    }
    release(index);
    return out;
}

AbortResult ProgramImpl::abort(SequenceHandle sequence) noexcept {
    AbortResult out;
    if (!valid(sequence)) { return out; }
    const std::uint32_t index = ContractAccess::lane(sequence);
    out.timings               = timings(lanes_[index]);
    out.status                = runtime::ConsumeStatus::Consumed;
    CommitRowResult stats;
    speculative_of(lanes_[index], stats);
    out.speculative   = std::move(stats.speculative);
    out.ablation_gate = gate_decision(lanes_[index]);
    release(index);
    return out;
}

void ProgramImpl::run_forward(std::int32_t head_first, std::int32_t head_columns, const std::function<void()>& after_embed) {
    if (gate_ != nullptr) {
        // --dynamic-ablation: the cut instances when a lane of the call is cut or a graph captures it (any lanes
        // replay it; each column reads its lane's byte), else the plain ones: a stock call costs nothing.
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        CUDA_CHECK(cudaStreamIsCapturing(device_.stream, &capture));
        forward_.set_cut_call(call_cut_ || capture != cudaStreamCaptureStatusNone);
    }
    forward_.embed(device_.stream);
    if (after_embed) { after_embed(); }
    for (std::uint32_t v = 0; v < c_.visits(); ++v) { forward_.visit(v, view_, device_.stream); }
    forward_.finish(view_, forward_.final_inputs(), device_.stream, head_first, head_columns);
}

void ProgramImpl::check_images(const std::vector<PromptImage>& images, std::uint32_t tokens) const {
    if (!vision_) { throw std::invalid_argument("Inkling 2: image input needs --vision"); }
    std::uint64_t next = 0;
    for (const PromptImage& image : images) {
        const std::int32_t cells = image.image.cells();
        if (cells <= 0 || static_cast<std::uint32_t>(cells) > vision_->max_cells() || image.image.patches == nullptr ||
            image.first_token < next || std::uint64_t{image.first_token} + cells > tokens) {
            throw std::invalid_argument("Inkling 2: a prompt image's tokens or size disagree with the prompt");
        }
        next = std::uint64_t{image.first_token} + cells;
    }
}

struct ProgramImpl::ImageEncoder {
    VisionTower& tower;
    const std::vector<PromptImage>& images;
    ProgramImpl& program;
    Lane* lane; // whose vision time the work counts as; null: nobody's

    void begin(const ImageRuns::Slice& slice, cudaStream_t stream) const {
        const ProcessedImage& image = images[slice.item].image;
        timed(stream, [&] { tower.begin({image.rows, image.cols, std::span<const std::uint16_t>(*image.patches)}, stream); });
    }
    [[nodiscard]] bool advance(bool whole, cudaStream_t stream) const {
        bool done = false;
        timed(stream, [&] { done = tower.advance(whole, stream); });
        return done;
    }
    template <class Step>
    void timed(cudaStream_t stream, Step&& step) const {
        if (lane == nullptr) { return step(); }
        const std::array<cudaEvent_t, 2> events = program.take_timing_pair();
        lane->vision_events.push_back(events);
        CUDA_CHECK(cudaEventRecord(events[0], stream));
        step();
        CUDA_CHECK(cudaEventRecord(events[1], stream));
    }
    [[nodiscard]] std::byte* rows() const noexcept { return reinterpret_cast<std::byte*>(tower.rows()); }
    [[nodiscard]] std::size_t row_bytes() const noexcept { return tower.row_width() * sizeof(std::uint16_t); }
};

std::vector<ProgramImpl::ImageRuns::Slice> ProgramImpl::image_slices(const std::vector<PromptImage>& images, std::uint32_t first,
                                                                     std::uint32_t count) {
    std::vector<ImageRuns::Slice> out;
    for (std::size_t i = 0; i < images.size(); ++i) {
        const std::uint32_t begin = images[i].first_token;
        const std::uint32_t cells = static_cast<std::uint32_t>(images[i].image.cells()), end = begin + cells;
        if (end <= first || begin >= first + count) { continue; }
        out.push_back({.item = i, .rows = cells, .row = std::max(begin, first) - begin, .until = std::min(end, first + count) - begin});
    }
    return out;
}

void ProgramImpl::overlay_images(const std::shared_ptr<const std::vector<PromptImage>>& images, std::uint32_t first, std::uint32_t count, std::uint32_t column,
                                 Lane* timed) {
    if (!images) { return; }
    const ImageEncoder encoder{*vision_, *images, *this, timed};
    const std::size_t width = c_.hidden_size;
    const auto copy = [&](const ImageRuns::Slice& slice) {
        const std::size_t at = column + (*images)[slice.item].first_token + slice.row - first;
        CUDA_CHECK(cudaMemcpyAsync(forward_.buffers().e + at * width, encoder.rows() + slice.row * encoder.row_bytes(),
                                   (slice.until - slice.row) * encoder.row_bytes(), cudaMemcpyDeviceToDevice, device_.stream));
    };
    encoded_images_.read(encoder, images, image_slices(*images, first, count), copy, device_.stream);
}

bool ProgramImpl::encode_ahead(std::uint32_t index, std::uint32_t count) {
    Lane& lane         = lanes_[index];
    const auto writing = [&](const Lane& l) { return &l != &lane && l.bound && !l.replay && l.processed >= l.prompt_tokens; };
    if (!lane.images || lossless_ || std::ranges::none_of(lanes_, writing)) { return false; }
    const auto slices = image_slices(*lane.images, lane.processed, count);
    if (slices.empty()) { return false; }
    // The step is part of the prompt's time on the device, as an encode inside its call is.
    settle_prefill_events(lane, false);
    const std::array<cudaEvent_t, 2> events = take_timing_pair();
    lane.prefill_events.push_back(events);
    CUDA_CHECK(cudaEventRecord(events[0], device_.stream));
    const bool ready = encoded_images_.prepare(ImageEncoder{*vision_, *lane.images, *this, &lane}, lane.images, slices, device_.stream);
    CUDA_CHECK(cudaEventRecord(events[1], device_.stream));
    return !ready;
}

PrefillProgress ProgramImpl::encoding_progress(const Lane& lane) {
    PrefillProgress out;
    out.summary = {.prompt_tokens        = lane.prompt_tokens,
                   .reused_prompt_tokens = lane.reused_prompt,
                   .prefix_reuse_path = lane.reused_prompt != 0 ? PrefixReusePath::HybridSnapshot : PrefixReusePath::Root};
    return out;
}

void ProgramImpl::run_lossless(std::uint32_t index, const CallPlan& call, bool head) {
    map_call_pages(call);
    if (prefix_) { order_after_cache(call); }
    LosslessLaneState state;
    state.image  = static_cast<std::uint16_t*>(images_.p) + static_cast<std::size_t>(index) * forward_.layout().lane_words;
    state.layout = &forward_.layout();
    state.pool_k = view_.pool_k;
    state.pool_v = view_.pool_v;
    state.table  = view_.table + static_cast<std::size_t>(index) * view_.table_stride;
    state.first  = call.position.front();
    lossless_->run(call.tokens, state, device_.stream);
    if (head) { lossless_->head(call.columns() - 1, 1, device_.stream); }
}

PendingBatch ProgramImpl::decode_lossless(std::span<const SequenceHandle> sequences, runtime::TokenMaskProvider* masks, Clock::time_point start) {
        if (gathered_.bytes == 0) { gathered_ = DeviceBuffer(static_cast<std::size_t>(vocab_) * 4 * lanes_.size()); }
        auto* gathered = static_cast<float*>(gathered_.p);
        std::vector<std::uint32_t> rows;
        std::vector<std::int32_t> identity;
        for (const SequenceHandle& s : sequences) { rows.push_back(lane_of(s)); }
        for (std::size_t r = 0; r < rows.size(); ++r) {
            const std::uint32_t index = rows[r];
            Lane& lane                = lanes_[index];
            if (lane.processed >= lane.tokens.size()) { throw std::logic_error("Inkling 2: a decode row has no input"); }
            // Forced tokens past what one call holds (a small --prefill-chunk) run first, as on the other route (IC-D224).
            const auto widest = static_cast<std::uint32_t>(lossless_columns(o_));
            while (lane.tokens.size() - lane.processed > widest) { continue_lane(index, lane.processed + widest); }
            CallPlan call;
            call.first.assign(index + 1, 0);
            for (std::uint32_t p = lane.processed; p < lane.tokens.size(); ++p) {
                call.tokens.push_back(lane.tokens[p]);
                call.lane.push_back(static_cast<std::int32_t>(index));
                call.position.push_back(static_cast<std::int32_t>(p));
            }
            run_lossless(index, call, true);
            CUDA_CHECK(cudaMemcpyAsync(gathered + r * static_cast<std::size_t>(vocab_), lossless_->logits(),
      static_cast<std::size_t>(vocab_) * 4, cudaMemcpyDeviceToDevice, device_.stream));
            identity.push_back(static_cast<std::int32_t>(r));
        }
        stage_sample(rows, identity, ops::kSamplePurposeDecode, masks);
        fill_staged_masks(masks);
        launch_sample(rows.size(), identity, ops::kSamplePurposeDecode, gathered);
        finish_sample(rows.size());
        for (const std::uint32_t index : rows) { lanes_[index].processed = static_cast<std::uint32_t>(lanes_[index].tokens.size()); }
        const std::uint64_t ns = elapsed_ns(start);
        for (const std::uint32_t index : rows) {
            lanes_[index].decode_ns += ns;
            lanes_[index].decode_share_ns += ns / rows.size();
        }
        const std::uint64_t transaction = ++transaction_;
        pending_      = transaction;
        pending_kind_ = PendingKind::Decode;
        return ContractAccess::batch(this, transaction, sequences, {sampled_tokens_.data(), sequences.size()},
    timing_since(start), {failures_.data(), sequences.size()});
    }

} // namespace infernix::models::inkling2::detail
