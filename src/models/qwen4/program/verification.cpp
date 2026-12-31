// Speculative verification: ProgramImpl's members declared in program_impl.h.

#include "models/qwen4/program/commit_wait_testing.h"
#include "core/gpu_steps.h"
#include "models/qwen4/program/program_impl.h"
#include "core/pinned_upload.h"
#include "core/plan_exceeded.h"

#include <array>
#include <atomic>

namespace infernix::models::qwen4::testing {

static std::atomic<bool> fail_commit_wait{false};

void fail_next_commit_wait() noexcept { fail_commit_wait.store(true); }

} // namespace infernix::models::qwen4::testing

namespace infernix::models::qwen4::detail {

void ProgramImpl::allocate_verification(std::int32_t lanes, std::uint64_t& allocated) {
    allocate(records_backing_, plan_.records_bytes, allocated);
    records_ = GdnReplayRecords(DeviceSpan{records_backing_.p, records_backing_.bytes}, plan_.records);
    allocate(ple_records_, plan_.ple_records, allocated);
    allocate(qsa_records_, plan_.qsa_records, allocated);
    folds_.resize(static_cast<std::size_t>(max_width_) + 1);
    verify_graphs_.resize(static_cast<std::size_t>(lanes) * max_width_);
    commit_graphs_.resize(static_cast<std::size_t>(lanes) * max_width_);
    if (screened_head_) { screened_verify_graphs_.resize(static_cast<std::size_t>(lanes) * max_width_); }
    if (rows_packed_ && plan_.verify_rows >= 2) {
        const std::size_t slots = packed_slot(plan_.verify_rows, kPackedColumns) + 1;
        packed_graphs_.resize(slots);
        packed_commit_graphs_.resize(slots);
        if (screened_head_) { screened_packed_graphs_.resize(slots); }
        packed_folds_.resize(static_cast<std::size_t>(kPackedColumns) + 1);
    }
    if (plan_.tree_paths >= 2 && options_.resident_experts) {
        tree_graphs_.resize(static_cast<std::size_t>(plan_.tree_paths) * max_width_);
        if (screened_head_) { screened_tree_graphs_.resize(tree_graphs_.size()); }
    }
    if (options_.ablation_gate != nullptr) {
        cut_graphs_.verify.resize(verify_graphs_.size());
        cut_graphs_.screened_verify.resize(screened_verify_graphs_.size());
        cut_graphs_.packed.resize(packed_graphs_.size());
        cut_graphs_.screened_packed.resize(screened_packed_graphs_.size());
        cut_graphs_.tree.resize(tree_graphs_.size());
        cut_graphs_.screened_tree.resize(screened_tree_graphs_.size());
    }
    const std::size_t cells = static_cast<std::size_t>(lanes) * max_width_;
    spec_layout_ = plan_.spec;
    allocate(spec_device_, 4ULL * spec_layout_.words, allocated);
    spec_host_ = PinnedHostBuffer(4ULL * spec_layout_.words);
    pending_tokens_.assign(cells, 0);
    live_.assign(cells, 0);
    proposer_tokens_ = std::bit_ceil(std::max<std::size_t>(64, options_.max_context + 64ULL));
}

execution::ForwardVerify ProgramImpl::verify_view(std::int32_t batch, std::int32_t width) const {
    if (batch < 1 || batch > plan_.verify_rows || width > max_width_ ||
        static_cast<std::int64_t>(batch) * width > plan_.verify_columns) {
        throw std::logic_error("Qwen4: a verification of " + std::to_string(batch) + " x " +
                               std::to_string(width) + " columns exceeds the plan's records");
    }
    execution::ForwardVerify v;
    v.gdn        = records_.narrowed(width, replay_rows(width));
    v.ple_inputs = Tensor(ple_records_.p, DType::BF16, {width_, width, batch});
    v.qsa_keys   = Tensor(qsa_records_.p, DType::BF16, {di_, width, batch, dim(c_.attention_layers)});
    return v;
}

PendingBatch ProgramImpl::verify(std::span<const SequenceHandle> sequences, std::span<const std::uint32_t> lanes,
                        std::span<const std::int32_t> positions, const RoundColumns& round,
                        std::span<const std::int32_t> staged, Clock::time_point start) {
    const cudaStream_t s = device_.stream;
    const auto batch     = static_cast<std::int32_t>(lanes.size());
    if (round.rows != batch) { throw std::logic_error("Qwen4: a verification's columns are not its rows'"); }
    // The call's columns, and the acceptance's: rows of W licensed tokens over K drafts. A packed round's K is the
    // proposal's, whose laws the acceptance then reads in place, or a longer copy's.
    const std::int32_t columns_in_all = round.columns();
    std::int32_t K = round.width - 1;
    if (round.packed()) {
        K = dflash_round_ ? proposal_drafts(batch) : 1;
        for (std::int32_t b = 0; b < batch; ++b) { K = std::max(K, static_cast<std::int32_t>(drafts_[b].size())); }
    }
    const std::int32_t W = K + 1;
    // Each row's state slot, table row and block start: one a row, or in a packed round one a column.
    const std::int32_t call_rows = round.packed() ? columns_in_all : batch;
    auto* ids     = reinterpret_cast<std::int32_t*>(host_io() + io_layout_.ids);
    auto* pos     = reinterpret_cast<std::int32_t*>(host_io() + io_layout_.positions);
    auto* columns = reinterpret_cast<std::int32_t*>(host_io() + io_layout_.columns);
    auto* slots   = reinterpret_cast<std::int32_t*>(host_io() + io_layout_.slots);
    auto* rows    = reinterpret_cast<std::int32_t*>(host_io() + io_layout_.rows);
    for (std::int32_t b = 0; b < batch; ++b) {
        Lane& lane = lanes_[lanes[b]];
        const auto n = static_cast<std::int32_t>(drafts_[b].size());
        const std::int32_t p = positions[b], first = round.begin(b), count = round.count(b);
        if (!within_plan(n < count && n <= K)) { throw PlanExceeded("Qwen4: a row drafts more than its columns verify"); }
        // Behind its pages the row's block table names pages of an earlier request, which may be another's by now.
        if (!within_plan(count <= column_room(lane))) { throw PlanExceeded("Qwen4: a verification writes past its row's reserved pages"); }
        for (std::int32_t j = 0; j < count; ++j) {
            ids[first + j]     = verify_token(lane, static_cast<std::size_t>(b), p, p + j);
            pos[first + j]     = p + j;
            columns[first + j] = first + j;
        }
        for (std::int32_t j = 0; j < K; ++j) {
            spec_host(spec_layout_.drafts)[b * K + j] = verify_token(lane, static_cast<std::size_t>(b), p, p + 1 + j);
        }
        const std::int32_t row_first = round.packed() ? first : b, row_end = round.packed() ? first + count : b + 1;
        for (std::int32_t r = row_first; r < row_end; ++r) {
            slots[r]       = static_cast<std::int32_t>(lanes[b]);
            rows[r]        = static_cast<std::int32_t>(lanes[b]);
            host_lanes_[r] = static_cast<std::int32_t>(lanes[b]);
        }
        if (round.packed()) {
            stage_packed_rope(lane, static_cast<std::uint32_t>(p), count, columns_in_all, first);
            spec_host(spec_layout_.first)[b] = first;
            spec_host(spec_layout_.slots)[b] = static_cast<std::int32_t>(lanes[b]);
            std::fill_n(spec_host(spec_layout_.row) + first, count, b);
        } else {
            stage_call_rope(lane, static_cast<std::uint32_t>(p), W, columns_in_all, first, batch, b);
        }
        spec_host(spec_layout_.extents)[b] = n;
        spec_host(spec_layout_.lengths)[b] = p;
        spec_host(spec_layout_.anchors)[b] = lane.history.back();
        if (dflash2_) { spec_host(spec_layout_.keep_laws)[b] = from_ngram_[b] ? 0 : 1; }
    }
    if (round.packed()) { spec_host(spec_layout_.first)[batch] = columns_in_all; }
    const auto read_rows = [&] {
        for (std::int32_t b = 0; b < batch; ++b) {
            stage_verify_ngram(lanes_[lanes[b]], static_cast<std::size_t>(b), positions[b], round.begin(b), staged[b],
                               round.count(b));
        }
    };
    const std::uint32_t word = next_gate_word();
    const bool screened = stage_head(lanes, columns_in_all);
    if (screened) {
        stage_masks(batch, [&](std::int32_t b) { return round.begin(b); }, [&](std::int32_t b) { return std::span<const TokenId>(drafts_[b]); });
    }
    choose_cut_round(lanes);
    auto& short_calls = screened ? dense_screened_ : dense_verify_;
    const bool dense = batch == 1 && !round.packed() && round.width >= 2 &&
                       round.width - 2 < static_cast<int>(short_calls.size()) &&
                       positions.front() <= kDenseContext - round.width;
    DecodeGraph& graph = dense ? short_calls[round.width - 2] : verify_graph(round, screened);
    const bool gated    = graph.executable.ready();
    if (!gated) {
        read_rows();
        publish_pinned_word(gate_ready(), word);
    }
    // A graphed commit's gate word goes up with the round's inputs (CommitGate).
    const bool commit_early = commit_ahead(round);
    if (!c_.lossless) { stage_commit_gate(round); }
    stage_miss_costs();
    upload_pinned(io_device_.p, io_host_.data(), io_layout_.ngram, s);
    upload_pinned(spec_device_.p, spec_host_.data(), 4ULL * spec_layout_.licensed, s);
    if (cpu_service_) { cpu_service_->wake(); } // its first request comes within this round
    settle_round(); // a deferred update precedes the next forward
    residency_->before_round(s, /*landing=*/true, /*walking=*/walk_.active);
    replay(graph, [&] {
        if (dense) { verify_graph_body(1, round.width, screened, true); }
        else { verify_graph_body(round, screened); }
    });
    if (gated) { read_behind_gate(lanes_[lanes[0]], word, io_prefix(columns_in_all) - io_layout_.ngram, read_rows); }
    residency_->enqueue_route_download(s, columns_in_all);

    // Acceptance on the device, from the logits plain decode samples (FP32, or BF16: design 16.5); the
    // constraints mask them in place.
    Tensor logits = read_logits(columns_in_all);
    Tensor target(spec_device(spec_layout_.target), DType::I32, {columns_in_all});
    const bool constrained = stage_constraints(lanes, round);
    auto* configs          = static_cast<ops::SamplingConfig*>(host_configs_.data());
    bool all_sampled       = true;
    for (std::int32_t b = 0; b < batch; ++b) {
        configs[b]      = lanes_[lanes[b]].sampling;
        configs[b].mask = round_mask(static_cast<std::size_t>(b), drafts_[b]);
        reasoning_ban(static_cast<std::size_t>(b), configs[b]);
        // The rows the acceptance Ops read raw winners for: temperature not above zero
        // (sampling_device.cuh: a greedy row without penalties or mask takes the raw route; the Ops
        // never read target_tokens of a row with temperature > 0).
        all_sampled = all_sampled && configs[b].temperature > 0.0F;
    }
    // A round of sampled rows without token constraints never reads the winners (their words stay as
    // they were; speculative_round.h); constrain() reads and rewrites them.
    if (constrained || !all_sampled) { ops::argmax(logits, target, token_domain_, s); }
    if (constrained) { constrain(logits, &target); }
    upload_pinned(configs_.p, configs, sizeof(ops::SamplingConfig) * batch, s);
    Tensor drafts(spec_device(spec_layout_.drafts), DType::I32, {K, batch});
    Tensor extents(spec_device(spec_layout_.extents), DType::I32, {batch});
    Tensor lengths(spec_device(spec_layout_.lengths), DType::I32, {batch});
    Tensor anchors(spec_device(spec_layout_.anchors), DType::I32, {batch});
    Tensor licensed(spec_device(spec_layout_.licensed), DType::I32, {W, batch});
    Tensor counts(spec_device(spec_layout_.counts), DType::I32, {batch});
    Tensor accepted(spec_device(spec_layout_.accepted), DType::I32, {batch});
    // A sampled row's DFlash2 drafts were drawn from the selector's laws: such a round verifies
    // by sparse rejection sampling with them (greedy rows' laws are one-hot, n-gram rows' copies
    // one-hot too). A round of greedy rows drafted deterministically and takes the greedy Op. A packed round takes the
    // sparse Op, which knows its rows; it reads no greedy row's laws.
    bool any_sampled   = false;
    const bool drafted = dflash_round_; // the round's commit may leave its cache update to the next proposal
    if (std::exchange(dflash_round_, false) || round.packed()) {
        for (std::int32_t b = 0; b < batch; ++b) {
            any_sampled = any_sampled || lanes_[lanes[b]].sampling.temperature > 0.0F;
        }
    }
    const bool sampled = std::exchange(mtp_sampled_round_, false);
    const bool laws    = any_sampled || round.packed();
    const bool sparse  = sampled || laws;
    if (laws) {
        constexpr std::int32_t C = ops::kSparseSpeculativeCandidates;
        const auto [at_candidates, at_q] =
            any_sampled ? dflash2_verify_planes(batch, K, drafts) : std::pair{dflash_io_.candidates, dflash_io_.q};
        Tensor candidates(dflash_device(at_candidates), DType::I32, {C, K, batch});
        Tensor q(dflash_device(at_q), DType::FP32, {C, K, batch});
        std::optional<ops::PackedRows> packed;
        if (round.packed()) { packed = packed_rows(batch, columns_in_all); }
        auto scope = work_->scope();
        ops::speculative_accept_sparse_drafts(packed ? target : target.view({W, batch}),
                                              packed ? logits : logits.view({vocab_, W, batch}), drafts,
                                              candidates, q, extents, lengths, anchors, licensed, counts, accepted,
                                              token_domain_, static_cast<const ops::SamplingConfig*>(configs_.p),
                                              ops::SpeculativeAcceptExecutionEnvelope{.block_verification = options_.block_verification},
                                              *work_, s, packed ? &*packed : nullptr);
    } else if (sampled) {
        // Sampled drafts: each row's 16 candidates and q per verified position, [16, K, batch]: an
        // MTP row's from its draft steps, an n-gram row's one-hot at its copied token.
        constexpr std::int32_t C = ops::kSparseSpeculativeCandidates;
        std::int32_t* host_candidates = mtp_host(mtp_io_.verify_candidates);
        auto* host_q                  = reinterpret_cast<float*>(mtp_host(mtp_io_.verify_q));
        for (std::int32_t b = 0; b < batch; ++b) {
            const auto n = static_cast<std::int32_t>(drafts_[b].size());
            if (n == 0) { continue; }
            const std::size_t row = static_cast<std::size_t>(b) * K * C;
            if (from_ngram_[b]) {
                for (std::int32_t j = 0; j < n; ++j) {
                    const std::int32_t token = drafts_[b][static_cast<std::size_t>(j)];
                    for (std::int32_t c = 0; c < C; ++c) {
                        host_candidates[row + j * C + c] = (token + c) % token_domain_;
                        host_q[row + j * C + c]          = c == 0 ? 1.0F : 0.0F;
                    }
                }
                upload_pinned(mtp_device(mtp_io_.verify_candidates + row), host_candidates + row, 4ULL * C * n, s);
                upload_pinned(mtp_device(mtp_io_.verify_q + row), host_q + row, 4ULL * C * n, s);
                continue;
            }
            // Draft step j's plane of row b is at (j * batch + b) * C.
            for (const auto [from, to] : {std::pair{mtp_io_.draft_candidates, mtp_io_.verify_candidates},
                                          std::pair{mtp_io_.draft_q, mtp_io_.verify_q}}) {
                CUDA_CHECK(cudaMemcpy2DAsync(mtp_device(to + row), 4ULL * C,
                                             mtp_device(from + static_cast<std::size_t>(C) * b), 4ULL * C * batch,
                                             4ULL * C, static_cast<std::size_t>(n), cudaMemcpyDeviceToDevice, s));
            }
        }
        Tensor candidates(mtp_device(mtp_io_.verify_candidates), DType::I32, {C, K, batch});
        Tensor q(mtp_device(mtp_io_.verify_q), DType::FP32, {C, K, batch});
        auto scope = work_->scope();
        ops::speculative_accept_sparse_drafts(target.view({W, batch}), logits.view({vocab_, W, batch}), drafts,
                                              candidates, q, extents, lengths, anchors, licensed, counts, accepted,
                                              token_domain_, static_cast<const ops::SamplingConfig*>(configs_.p),
                                              ops::SpeculativeAcceptExecutionEnvelope{.block_verification = options_.block_verification},
                                              *work_, s);
    } else {
        auto scope = work_->scope();
        ops::speculative_accept_greedy_drafts(target.view({W, batch}), logits.view({vocab_, W, batch}), drafts,
                                              extents, lengths, anchors, licensed, counts, accepted,
                                              token_domain_, static_cast<const ops::SamplingConfig*>(configs_.p),
                                              *work_, s);
    }
    if (sparse && std::any_of(configs, configs + batch, [](const ops::SamplingConfig& c) { return c.token_counts != nullptr; })) {
        // The sparse acceptance leaves token counts to the caller (the greedy-draft Op counts each licensed token
        // itself): each row's licensed tokens count before the next round's penalties.
        ops::increment_licensed_token_counts(licensed, counts,
                                             static_cast<const ops::SamplingConfig*>(configs_.p), s);
    }
    const PinnedResult accepted_words{spec_host(spec_layout_.licensed), licensed.data, 4ULL * (spec_layout_.commit - spec_layout_.licensed)};
    store_pinned_group({&accepted_words, 1}, s); // not behind the promotions on the copy engine (IC-48)
    if (commit_early) {
        // The commit waits behind its gate (CommitGate); the host waits for the results only.
        if (gpu_steps::enabled()) { gpu_steps::mark(s, "the round's acceptance"); }
        results_ready_.record(s);
        commit_gate_.pending = true;
        try {
            commit_graph(round).executable.launch(s);
            if (testing::fail_commit_wait.exchange(false)) { infernix::testing::arm_memory_exhausted_here(1); }
            device_.flush(); // submitted while the verification still runs
            wait_event(results_ready_);
        } catch (...) {
            // The Engine's recovery from a shortage first waits for the device (settle_after_memory_exhausted), which would wait for this gate until
            // its bound: only this thread opens it.
            abandon_commit_gate();
            throw;
        }
    } else {
        wait_device();
    }
    check_device_error();

    const std::int32_t* licensed_host = spec_host(spec_layout_.licensed);
    for (std::int32_t b = 0; b < batch; ++b) {
        Lane& lane     = lanes_[lanes[b]];
        const auto n   = static_cast<std::uint64_t>(drafts_[b].size());
        const auto L   = spec_host(spec_layout_.counts)[b];
        const auto A   = spec_host(spec_layout_.accepted)[b];
        if (L < 1 || L > W || A != L - 1) { throw std::logic_error("Qwen4: acceptance returned an invalid extent"); }
        for (std::int32_t j = 0; j < W; ++j) {
            pending_tokens_[static_cast<std::size_t>(b * W + j)] = j < L ? licensed_host[b * W + j] : 0;
        }
        for (std::int32_t j = 0; j < round.count(b); ++j) {
            live_[static_cast<std::size_t>(round.begin(b) + j)] = j <= A ? 1 : 0;
        }
        pending_counts_[b] = L;
        if (constrained) {
            take_constraint_draws(lane, static_cast<std::size_t>(round.begin(b)),
                                  std::span<const std::int32_t>(&pending_tokens_[static_cast<std::size_t>(b * W)],
                                                                static_cast<std::size_t>(L)));
        }
        auto& stats        = lane.speculative;
        if (n == 0) {
            ++stats.fallback_steps;
            continue;
        }
        ++stats.rounds;
        stats.drafted_tokens += n;
        stats.accepted_tokens += static_cast<std::uint64_t>(A);
        if (!from_ngram_[b]) {
            // A one-row drafter round's tokens and columns, which a copy proposal is chosen against
            // (copy_choice).
            if (batch == 1) { observe_drafter_round(lane, static_cast<double>(A + 1), W, copy_available_[b]); }
            // Positions 1..A were accepted; position A + 1 (when drafted) was the first rejected.
            for (std::uint64_t j = 0; j < n && j <= static_cast<std::uint64_t>(A); ++j) {
                const double hit = j < static_cast<std::uint64_t>(A) ? 1.0 : 0.0;
                double& a        = lane.mtp_accept[static_cast<std::size_t>(j)];
                a                = (1.0 - kAcceptanceWeight) * a + kAcceptanceWeight * hit;
            }
            // The chain's verified drafts against the cumulative cut's bin table (rows whose drafts
            // read_mtp_drafts kept: argmax drafts).
            if (mtp_ && !dflash2_ && !(sparse && lane.sampling.temperature > 0.0F)) {
                lane.mtp_cumulative.observe(mtp_draft_logprobs_[static_cast<std::size_t>(b)].data(),
                                            static_cast<std::int32_t>(std::min<std::uint64_t>(n, 8)),
                                            static_cast<std::int32_t>(std::min<std::uint64_t>(A, n)));
            }
            if (dflash2_) {
                const std::span<const float> confidences(dflash_confidence_[b].data(), n);
                const auto verified = static_cast<std::uint32_t>(n);
                const auto taken    = static_cast<std::uint32_t>(std::min<std::uint64_t>(A, n));
                lane.dflash_calibration.observe(confidences, verified, taken, kAcceptanceWeight);
                dflash_process_calibration_.observe(confidences, verified, taken, kAcceptanceWeight);
            }
        }
        if (from_ngram_[b]) {
            ++stats.ngram_rounds;
            stats.ngram_drafted_tokens += n;
            stats.ngram_accepted_tokens += static_cast<std::uint64_t>(A);
            lane.copy_cooldown.observe(static_cast<std::uint32_t>(n), static_cast<std::uint32_t>(A));
            lane.block.observe_copy(static_cast<int>(n), A, chain_width_ - 1);
            lane.copy_offer.drop();
            // The bucket's acceptance per position.
            if (ngram_bucket_[b] >= 0) {
                double& a = lane.ngram_accept[static_cast<std::size_t>(ngram_bucket_[b])];
                for (std::uint64_t j = 0; j < n && j <= static_cast<std::uint64_t>(A); ++j) {
                    const double hit = j < static_cast<std::uint64_t>(A) ? 1.0 : 0.0;
                    a = (1.0 - kAcceptanceWeight) * a + kAcceptanceWeight * hit;
                }
            }
        }
        for (std::int32_t j = 0; j < A; ++j) { ++stats.accepted_per_position[static_cast<std::size_t>(j)]; }
        stats.round_steps.push_back({.drafted  = static_cast<std::uint16_t>(n),
                                     .accepted = static_cast<std::uint16_t>(A),
                                     .ngram    = from_ngram_[b]});
    }
    std::uint32_t advanced = 1;
    for (std::int32_t b = 0; b < batch; ++b) {
        advanced = std::max<std::uint32_t>(advanced, static_cast<std::uint32_t>(pending_counts_[b]));
    }
    std::array<std::uint32_t, kPackedColumns> call_lanes{}; // of the call's rows: a packed round's are its columns
    for (std::int32_t r = 0; r < call_rows; ++r) {
        call_lanes[static_cast<std::size_t>(r)] = static_cast<std::uint32_t>(host_lanes_[static_cast<std::size_t>(r)]);
    }
    defer_round(columns_in_all, advanced, true, round.packed() ? 1 : W,
                std::span<const std::uint32_t>(call_lanes.data(), static_cast<std::size_t>(call_rows)), drafted && !mtp_);
    round_width_   = W;
    round_columns_ = round;
    runtime::ExecutionTiming timing;
    timing = timing_since(start);
    for (std::int32_t b = 0; b < batch; ++b) {
        lanes_[lanes[b]].decode_ns += timing.elapsed_ns();
        lanes_[lanes[b]].decode_share_ns += timing.elapsed_ns() / static_cast<std::uint64_t>(batch);
    }
    pending_transaction_ = ++next_transaction_;
    auto pending = ContractAccess::make_pending(this, pending_transaction_, sequences,
                                                {pending_tokens_.data(), static_cast<std::size_t>(batch * W)},
                                                timing, {pending_counts_.data(), static_cast<std::size_t>(batch)},
                                                static_cast<std::uint32_t>(W));
    mark_row_failures(pending, {pending_counts_.data(), static_cast<std::size_t>(batch)});
    return pending;
}

CommitResult ProgramImpl::commit_verified(PendingBatch&& pending, std::span<const runtime::CommitDecision> decisions,
                                 Clock::time_point start) {
    const cudaStream_t s = device_.stream;
    const auto rows      = ContractAccess::rows(pending);
    const auto batch     = static_cast<std::int32_t>(rows.size());
    const std::int32_t W = round_width_; // the rows' stride in pending_tokens_
    const RoundColumns round = round_columns_;
    CommitResult out;
    out.row_count = rows.size();
    std::array<ops::GdnReplayFoldRow, kMaximumConcurrency> fold_rows{};
    std::int32_t* commit = spec_host(spec_layout_.commit);
    // The counts first: a commit behind the gate (CommitGate) starts on the device once they are published, while
    // this thread records the rows.
    for (std::int32_t row = 0; row < batch; ++row) {
        const auto& d = decisions[static_cast<std::size_t>(row)];
        const auto k  = d.cancelled || d.failed ? 0 : static_cast<std::int32_t>(d.accepted_tokens);
        if (!(d.cancelled || d.failed) && (k < 1 || k > pending_counts_[row])) {
            throw std::logic_error("Qwen4: commit exceeds the licensed tokens");
        }
        commit[row] = k;
        // A packed round's columns say themselves whether they commit (the drafter's context takes them as rows of one).
        for (std::int32_t j = 0; round.packed() && j < round.count(row); ++j) {
            commit[kPackedRows + round.begin(row) + j] = j < k ? 1 : 0;
        }
    }
    const bool graphed = !c_.lossless;
    if (graphed && (!commit_gate_.staged || round.rows != batch || commit_gate_.round.packed() != round.packed() ||
                    commit_gate_.round.first != round.first)) {
        throw std::logic_error("Qwen4: the commit gate is not this round's");
    }
    const bool launched = commit_gate_.pending;
    if (launched) { release_commit_gate(); }
    for (std::int32_t row = 0; row < batch; ++row) {
        const auto index = ContractAccess::lane(rows[row]);
        Lane& lane       = lanes_.at(index);
        const auto& d    = decisions[static_cast<std::size_t>(row)];
        fold_rows[row]   = {static_cast<std::int32_t>(index), static_cast<std::int32_t>(index), 0};
        out.rows[row].speculative_counters = speculative_counters(lane.speculative);
        if (d.cancelled || d.failed) {
            const auto failure   = pending.row_failure(static_cast<std::size_t>(row));
            lane.prefix.withdraw = failure == runtime::PendingRowFailure::NonFiniteLogits ||
                                   failure == runtime::PendingRowFailure::UnpackableKv;
            lane.constraint_round.clear();
            out.rows[row].speculative = lane.speculative;
            out.rows[row].disposition = d.failed ? runtime::CommitDisposition::FailedReleased
                                                 : runtime::CommitDisposition::CancelledReleased;
            continue;
        }
        const std::int32_t k = commit[row];
        commit_constraint_draws(lane, static_cast<std::size_t>(k));
        // A canonical reasoning close accepted inside the round: its split, for a replay's calls (RX-439).
        record_generated_split(lane, lane.history.size(), static_cast<std::size_t>(k), d.prefix_execution_split_after);
        for (std::int32_t j = 0; j < k; ++j) {
            const std::int32_t token = pending_tokens_[static_cast<std::size_t>(row * W + j)];
            lane.history.push_back(token);
            if (lane.proposer) { lane.proposer->append(token); }
        }
        fold_rows[row].commit_columns = k;
        lane.state_tokens += static_cast<std::uint32_t>(k);
        if (d.terminal) {
            lane.phase                = Phase::Finishable;
            out.rows[row].disposition = runtime::CommitDisposition::Finishable;
        } else {
            out.rows[row].disposition = runtime::CommitDisposition::Active;
        }
    }
    // The fold, QSA tails and PLE commit (and on DFlash2 without MTP the drafter's context too) as one graph per
    // batch size and width, which reads every row's count and slot from the device, instead of three launches
    // (four with the context's graph) on the host's turnaround each round (design §19.3.34). Same bits. The graph
    // takes the counts behind the commit gate: published before its launch here, unless the verification launched
    // it already (CommitGate).
    const bool context_in_graph = graphed && dflash2_ && !mtp_;
    if (!graphed) {
        upload_pinned(spec_device(spec_layout_.commit), commit, 4ULL * batch, s);
        commit_body(batch, W, std::span<const ops::GdnReplayFoldRow>(fold_rows.data(), static_cast<std::size_t>(batch)));
    } else if (!launched) {
        release_commit_gate();
        replay(commit_graph(round), [&] {
            if (round.packed()) {
                packed_commit_body(batch, round.columns());
            } else {
                commit_body(batch, W);
            }
        });
    }
    // The drafter's catch-up on a stream of greater priority beside these commit kernels, with the next
    // round's drafts pre-drafted there (candidates §13 SR-01), measured within chance (removed 2026-10-28).
    if (mtp_) { mtp_catch_up(rows, W, commit); }
    if (context_in_graph) {
        dflash2_settle_frontiers(rows, commit);
    } else if (dflash2_) {
        dflash2_catch_up(rows, W, commit);
    }
    for (const auto& row : rows) { require_mtp_settled(lanes_[ContractAccess::lane(row)]); }
    for (std::int32_t row = 0; row < batch; ++row) {
        const auto& d = decisions[static_cast<std::size_t>(row)];
        if (!d.cancelled && !d.failed) {
            Lane& lane = lanes_[ContractAccess::lane(rows[row])];
            prefix_publish(lane, prefix_frontier(lane, false));
        }
    }
    // A drafted DFlash2 round's next is most likely one too, whose proposal settles this round's cache update while
    // it drafts (DeferredRound); a cancelled or failed row's release settles it first.
    bool releases = false;
    for (std::int32_t row = 0; row < batch; ++row) {
        const auto& d = decisions[static_cast<std::size_t>(row)];
        releases      = releases || d.cancelled || d.failed;
    }
    if (!deferred_.to_proposal || releases) { settle_round(); }
    if (replay_clock_) { replay_clock_->end(device_.stream); }
    charge_commit(rows, start, true);
    for (std::int32_t row = 0; row < batch; ++row) {
        const auto& d = decisions[static_cast<std::size_t>(row)];
        if (d.cancelled || d.failed) {
            out.rows[row].timings = final_timings(lanes_[ContractAccess::lane(rows[row])]);
            release(ContractAccess::lane(rows[row]));
        }
    }
    ContractAccess::consume(pending);
    pending_transaction_ = 0;
    round_width_         = 1;
    return out;
}

} // namespace infernix::models::qwen4::detail
