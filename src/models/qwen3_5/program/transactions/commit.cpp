#include "models/qwen3_5/program/program_impl.h"
#include "models/qwen3_5/program/context_work.h"
#include "models/qwen3_5/program/execution_context.h"
#include "core/device.h"
#include "infernix/ops/sampling.h"
#include "runtime/contract/recovery.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <variant>

namespace infernix::models::qwen3_5::detail {
namespace {

// A released lane's committed state is publishable as an endpoint when no model unit is in flight.
bool endpoint_consistent(const RequestControl& request, const SequenceState& sequence) noexcept {
    // A lane the --dynamic-ablation gate cut holds an aborted pass's state past its cursor.
    if (request.ablation_restart) { return false; }
    return request.lifecycle == Lifecycle::Active || request.lifecycle == Lifecycle::Finishable ||
           (request.lifecycle == Lifecycle::Prefilling && request.prefill &&
            sequence.text_kv_valid == request.prefill->cursor);
}

} // namespace

PendingBatch ProgramImpl::wrap_pending(std::span<const std::uint32_t> lanes,
                                       const runtime::BatchedGeneratedRound& round) {
    if (pending_transaction_ || lanes.empty() || lanes.size() > max_concurrency) {
        throw std::logic_error("Program already owns a pending transaction");
    }
    PendingTransaction transaction;
    transaction.id   = next_transaction_id_++;
    transaction.size = lanes.size();
    std::array<SequenceHandle, kMaximumConcurrency> handles{};
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        const std::uint32_t lane = lanes[row];
        if (lane >= max_concurrency || requests[lane].lifecycle != Lifecycle::Pending) {
            throw std::logic_error("pending transaction membership is invalid");
        }
        transaction.lanes[row]  = lane;
        transaction.epochs[row] = lane_epochs[lane];
        handles[row] =
            ContractAccess::make_sequence(this, runtime::LaneId{lane}, lane_epochs[lane]);
    }
    pending_transaction_ = transaction;
    auto pending         = ContractAccess::make_pending(
        this, transaction.id, std::span<const SequenceHandle>(handles.data(), lanes.size()),
        round.tokens, round.row_counts, round.row_stride, round.timing);
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        const auto count = round.row_counts.empty() ? 1 : round.row_counts[row];
        // A row verifies at most 64 positions: 63 drafts and the bonus.
        const std::uint64_t reached =
            count >= 64 ? ~std::uint64_t{0} : (std::uint64_t{1} << count) - 1U;
        // The round has synchronized, so the sampler's flag is final; it is cleared for the
        // lane's next round. Placeholder tokens make any grammar verdict on them meaningless.
        std::int32_t* const nonfinite = nonfinite_flag(lanes[row]);
        const bool nonfinite_row = std::exchange(*nonfinite, 0) != 0;
        // Likewise the packed BF16 KV's flags: a row with no packed form left the KV unlike the bf16 storage's.
        const bool unpackable_row = take_unpackable(sequences[lanes[row]]);
        ContractAccess::row_failure(pending, row,
                                    unpackable_row ? runtime::PendingRowFailure::UnpackableKv
                                    : nonfinite_row || runtime::testing::take_nonfinite_fault()
                                        ? runtime::PendingRowFailure::NonFiniteLogits
                                    : (grammar_dead_positions[row] & reached) != 0
                                        ? runtime::PendingRowFailure::ConstraintDeadEnd
                                        : runtime::PendingRowFailure::None);
    }
    return pending;
}

PrefillProgress ProgramImpl::wrap_prefill(std::uint32_t lane, runtime::PrefillStepResult step) {
    PrefillProgress out;
    out.summary                 = step.summary;
    out.processed_prompt_tokens = step.processed_prompt_tokens;
    out.complete                = step.complete;
    out.timing                  = step.timing;
    out.readout                 = std::move(step.readout);
    if (step.complete) {
        const std::array<std::uint32_t, 1> lanes{lane};
        const runtime::BatchedGeneratedRound round{
            .tokens     = step.round.tokens,
            .row_counts = {},
            .row_stride = 1,
        };
        out.pending.emplace(wrap_pending(lanes, round));
    }
    return out;
}

PendingBatch ProgramImpl::decode(std::span<const SequenceHandle> members,
                                 std::span<const runtime::RoundBudget> budgets,
                                 runtime::ExecutionTiming* failed_timing,
                                 runtime::TokenMaskProvider* masks) {
    if (pending_transaction_ || members.empty() || members.size() > max_concurrency ||
        budgets.size() != members.size()) {
        throw std::invalid_argument("decode membership is invalid");
    }
    std::array<std::uint32_t, kMaximumConcurrency> lanes{};
    for (std::size_t row = 0; row < members.size(); ++row) {
        if (!valid_sequence(members[row])) {
            throw std::logic_error("decode sequence capability is invalid");
        }
        const std::uint32_t lane = ContractAccess::lane(members[row]).value;
        if (requests[lane].lifecycle != Lifecycle::Active ||
            std::find(lanes.begin(), lanes.begin() + static_cast<std::ptrdiff_t>(row), lane) !=
                lanes.begin() + static_cast<std::ptrdiff_t>(row)) {
            throw std::logic_error("decode membership is duplicate or not active");
        }
        require_unit(lane, ExecutionUnitKind::Decode, budgets[row].generated_tokens_remaining);
        lanes[row] = lane;
    }
    const auto lane_span = std::span<const std::uint32_t>(lanes.data(), members.size());
    try {
        runtime::BatchedGeneratedRound round = decode_raw(lane_span, budgets, failed_timing, masks);
        if (failed_timing != nullptr) { *failed_timing += round.timing; }
        return wrap_pending(lane_span, std::move(round));
    } catch (...) {
        const Clock::time_point cleanup_started = Clock::now();
        clear_execution_failure_lanes(lane_span);
        pending_transaction_.reset();
        if (failed_timing != nullptr) {
            failed_timing->post_host_ns += elapsed_ns(cleanup_started);
        }
        throw;
    }
}

// Begin and ordinary rounds may already have provisional splits through the accepted extent;
// speculative and forced spans arrive with splits at their base. Both are Program-owned pending
// states, and this is their single accepted-prefix split commit.
void ProgramImpl::commit_generated_splits(
    SequenceState& sequence, std::uint32_t base_ledger_frontier,
    std::span<const TokenId> accepted_tokens,
    std::optional<std::uint32_t> prefix_execution_split_after) {
    if (base_ledger_frontier > sequence.ledger.size() ||
        accepted_tokens.size() > sequence.ledger.size() - base_ledger_frontier ||
        sequence.ledger.size() != base_ledger_frontier + accepted_tokens.size() ||
        !std::equal(accepted_tokens.begin(), accepted_tokens.end(),
                    sequence.ledger.begin() + static_cast<std::ptrdiff_t>(base_ledger_frontier)) ||
        (prefix_execution_split_after &&
         (*prefix_execution_split_after == 0 ||
          *prefix_execution_split_after > accepted_tokens.size()))) {
        throw std::logic_error("committed generated ledger splits have an invalid span");
    }
    const bool already_appended = sequence.ledger_splits.size() == sequence.ledger.size();
    const bool awaits_append    = sequence.ledger_splits.size() == base_ledger_frontier;
    if (!already_appended && !awaits_append) {
        throw std::logic_error("generated ledger splits are not at their base or committed extent");
    }
    if (already_appended && !prefix_execution_split_after) { return; }
    sequence.ledger_splits.truncate(base_ledger_frontier);
    sequence.ledger_splits.append_generated(accepted_tokens.size(), prefix_execution_split_after);
    if (sequence.ledger_splits.size() != sequence.ledger.size()) {
        throw std::logic_error("committed generated ledger splits changed the ledger shape");
    }
}

runtime::ExecutionTiming ProgramImpl::append_forced_tokens(
    std::span<const SequenceHandle> members, std::span<const TokenId> row_major_tokens,
    std::uint32_t row_stride, std::span<const std::optional<std::uint32_t>> prefix_execution_splits,
    runtime::ExecutionTiming* failed_timing) {
    runtime::ExecutionTimingRecorder timing(runtime::ExecutionTimingPhase::Submit, failed_timing);
    if (pending_transaction_ || members.empty() || members.size() > max_concurrency ||
        row_stride == 0 || prefix_execution_splits.size() != members.size() ||
        row_major_tokens.size() != static_cast<std::size_t>(row_stride) * members.size()) {
        throw std::invalid_argument("forced-token membership is invalid");
    }

    std::array<std::uint32_t, kMaximumConcurrency> lanes{};
    for (std::size_t row = 0; row < members.size(); ++row) {
        if (!valid_sequence(members[row])) {
            throw std::logic_error("forced-token sequence capability is invalid");
        }
        const std::uint32_t lane = ContractAccess::lane(members[row]).value;
        if (requests[lane].lifecycle != Lifecycle::Active ||
            std::find(lanes.begin(), lanes.begin() + static_cast<std::ptrdiff_t>(row), lane) !=
                lanes.begin() + static_cast<std::ptrdiff_t>(row)) {
            throw std::logic_error("forced-token membership is duplicate or not active");
        }
        const SequenceState& sequence = active_sequence(lane);
        if (sequence.execution_frontier == std::numeric_limits<std::uint32_t>::max() ||
            sequence.ledger_frontier != sequence.execution_frontier + 1U ||
            sequence.ledger.size() != sequence.ledger_frontier ||
            sequence.ledger_splits.size() != sequence.ledger_frontier ||
            sequence.text_kv_valid != sequence.execution_frontier ||
            (speculative_backend == SpeculativeBackend::Mtp &&
             sequence.mtp_kv_valid != sequence.execution_frontier) ||
            (is_masked_draft_backend(speculative_backend) &&
             sequence.dflash_context_frontier > sequence.execution_frontier) ||
            static_cast<std::uint64_t>(sequence.execution_frontier) + row_stride > capacity) {
            throw std::logic_error("forced-token sequence frontier is invalid");
        }
        validate_licensed_tokens(row_major_tokens.subspan(row * row_stride, row_stride));
        if (prefix_execution_splits[row] &&
            (*prefix_execution_splits[row] == 0 || *prefix_execution_splits[row] > row_stride)) {
            throw std::logic_error("forced-token execution split is outside its row");
        }
        require_unit(lane, ExecutionUnitKind::Control, row_stride);
        lanes[row] = lane;
    }
    select_loop_depth(std::span<const std::uint32_t>(lanes.data(), members.size()));

    // Forced tokens are not the model's choices: the penalties never count them (SequenceState::forced).
    try {
        for (std::size_t row = 0; row < members.size(); ++row) {
            timing.resume_submit();
            const std::uint32_t lane = lanes[row];
            SequenceState& sequence  = active_sequence(lane);
            RequestControl& request  = requests[lane];
            const std::span<const TokenId> forced =
                row_major_tokens.subspan(row * row_stride, row_stride);
            const std::uint32_t base_ledger_frontier = sequence.ledger_frontier;
            const std::uint32_t base                 = sequence.execution_frontier;
            const std::uint32_t end                  = base + row_stride;
            const auto started                       = Clock::now();

            ensure_sequence_kv_mapped(sequence, end, backend_kv_cache() ? end : 0U);
            if (is_masked_draft_backend(speculative_backend) &&
                sequence.dflash_context_frontier < base) {
                const std::array<std::uint32_t, 1> append_lanes{lane};
                const std::array<std::uint32_t, 1> append_starts{sequence.dflash_context_frontier};
                const std::array<std::uint32_t, 1> append_counts{base -
                                                                 sequence.dflash_context_frontier};
                enqueue_dflash_context_append(append_lanes, append_starts, append_counts);
                timing.begin_wait();
                device.synchronize();
                timing.end_wait();
                sequence.dflash_context_frontier = base;
                commit_sequence_kv(sequence, sequence.text_kv_valid, backend_kv_valid(sequence));
                work.reset();
                timing.resume_submit();
            }

            ensure_sequence_kv_mapped(sequence, end, backend_kv_cache() ? end : 0U);
            // Forced tokens run through Prefill, which reads the shared step table-row scalars.
            set_device_i32(io.text_kv_table_row, text_kv_addresses->bound_row(sequence.kv->text));
            if (sequence.kv->backend) {
                set_device_i32(io.backend_kv_table_row,
                               backend_kv_addresses->bound_row(*sequence.kv->backend));
            }

            const auto forced_at = static_cast<std::uint32_t>(sequence.ledger.size());
            sequence.ledger.insert(sequence.ledger.end(), forced.begin(), forced.end());
            if (sequence.ledger.size() != static_cast<std::size_t>(end) + 1U) {
                throw std::logic_error("forced-token continuation ledger has an invalid shape");
            }
            for (std::uint32_t i = 0; i < row_stride; ++i) { sequence.forced.push_back(forced_at + i); }

            if (is_masked_draft_backend(speculative_backend)) {
                if (!dflash || !io.dflash_prefill || !dflash_prefill_host_ingress || !sequence.kv ||
                    (backend_kv_cache() && !sequence.kv->backend)) {
                    throw std::logic_error("DFlash forced continuation state is incomplete");
                }
            }

            set_device_i32(io.text_kv_table_row, text_kv_addresses->bound_row(sequence.kv->text));
            if (sequence.kv->backend) {
                set_device_i32(io.backend_kv_table_row,
                               backend_kv_addresses->bound_row(*sequence.kv->backend));
            }
            std::uint32_t cursor = base;
            while (cursor < end) {
                const std::uint32_t count           = std::min(prefill_chunk, end - cursor);
                const StateImageSelectors selectors = state_selectors(sequence);
                execution::PrefillContext schedule_state{
                    {device, parameters, work, *state_images,
                     replay_records ? &*replay_records : nullptr, io, prefill_hidden, prefill_chunk,
                     proposal_head, execution_schedule},
                    text_kv_view(sequence),
                    mtp_kv_view(sequence),
                    decoder->text_kv,
                    decoder->mtp_cache(),
                    dflash ? &*dflash : nullptr,
                    cursor,
                    nullptr,
                    nullptr,
                    selectors.source,
                    selectors.destination,
                    0,
                    sequence.kv->backend ? backend_kv_addresses->bound_row(*sequence.kv->backend)
                                         : 0,
                    dflash_prefill_host_ingress};
                schedule_state.rope_delta        = sequence.rope_delta; // by name: see PrefillContext
                schedule_state.prefill_gpu_timer = &prefill_gpu_timer_;
                schedule_state.ablate_cut_call   = prompt_cut_call(lane);
                mark_workspace_usage(speculative_backend == SpeculativeBackend::Mtp
                                         ? workspace_plan.mtp_prefill
                                         : workspace_plan.text_prefill);
                if (is_masked_draft_backend(speculative_backend)) {
                    mark_workspace_usage(workspace_plan.dflash_context);
                }
                timing.pause();
                // Offloaded experts: a forced pass promotes at the decode rate (ProgramOffload::end_pass).
                execution::OffloadedCall offload_call;
                if (offload) {
                    offload_call = offload->begin_pass(device.stream, static_cast<std::int32_t>(count));
                    schedule_state.offloaded_call = offload_call;
                }
                execution::PrefillChunkResult result;
                try {
                    result = execution::prefill_text_chunk(schedule_state, sequence.ledger, count, std::nullopt,
                                                           false);
                } catch (...) {
                    if (offload) { offload->abandon_pass(offload_call); }
                    throw;
                }
                if (offload) {
                    offload->end_pass(device.stream, offload_call, ProgramOffload::PassKind::Forced, lane,
                                      static_cast<std::int32_t>(result.processed_tokens), cursor, false,
                                      parameters.model.info().name);
                    if (!other_lane_prefilling(lane)) { offload->return_stream(device.stream); }
                }
                timing.include(result.timing);
                timing.resume_submit();
                if (result.finalized || result.processed_tokens == 0 ||
                    result.processed_tokens > count) {
                    throw std::logic_error("forced-token prefill made invalid progress");
                }
                cursor += result.processed_tokens;
                sequence.text_kv_valid = cursor;
                if (speculative_backend == SpeculativeBackend::Mtp) {
                    sequence.mtp_kv_valid = cursor;
                } else if (is_masked_draft_backend(speculative_backend)) {
                    sequence.dflash_context_frontier = cursor;
                }
                commit_sequence_kv(sequence, sequence.text_kv_valid, backend_kv_valid(sequence));
                copy_tail(sequence,
                          prefill_hidden.slice(
                              1, static_cast<std::int32_t>(result.processed_tokens) - 1, 1));
            }
            timing.begin_wait();
            device.synchronize();
            timing.end_wait();
            work.reset();

            commit_generated_splits(sequence, base_ledger_frontier, forced,
                                    prefix_execution_splits[row]);
            sequence.execution_frontier = end;
            sequence.ledger_frontier    = end + 1U;
            sequence.mtp_draft_count    = 0;
            sequence.tail_hidden_valid  = true;
            if (sequence.ledger.size() != sequence.ledger_frontier ||
                sequence.ledger_splits.size() != sequence.ledger_frontier ||
                sequence.ledger.back() != forced.back()) {
                throw std::logic_error("forced-token commit did not establish a valid frontier");
            }
            trim_sequence_kv(sequence, sequence.text_kv_valid, backend_kv_valid(sequence));
            settle_unit(lane);
            // Forced tokens run one request at a time, so the request owns the whole interval.
            const double seconds = std::chrono::duration<double>(Clock::now() - started).count();
            request.timings.decode_seconds += seconds;
            request.timings.decode_share_seconds += seconds;
        }
        return timing.finish();
    } catch (...) {
        timing.begin_wait();
        try {
            device.synchronize();
        } catch (...) {}
        timing.end_wait();
        work.reset();
        clear_execution_failure_lanes(std::span<const std::uint32_t>(lanes.data(), members.size()));
        throw;
    }
}

CommitResult ProgramImpl::commit(PendingBatch&& pending,
                                 std::span<const runtime::CommitDecision> decisions,
                                 runtime::CommitObservation observation,
                                 runtime::ExecutionTiming* failed_timing) {
    const auto started = Clock::now();
    runtime::ExecutionTimingRecorder timing(runtime::ExecutionTimingPhase::Post, failed_timing);
    std::array<SequenceHandle, kMaximumConcurrency> members{};
    const auto input_rows       = ContractAccess::rows(pending);
    const std::size_t row_count = input_rows.size();
    for (std::size_t row = 0; row < row_count; ++row) { members[row] = input_rows[row]; }
    std::array<bool, kMaximumConcurrency> row_failed{};
    // Failures whose request may have published state unlike the model's: non-finite values, or KV with no packed form.
    std::array<bool, kMaximumConcurrency> row_withdraw{};
    for (std::size_t row = 0; row < row_count; ++row) {
        const runtime::PendingRowFailure failure = pending.row_failure(row);
        row_failed[row]   = failure != runtime::PendingRowFailure::None;
        row_withdraw[row] = failure == runtime::PendingRowFailure::NonFiniteLogits ||
                            failure == runtime::PendingRowFailure::UnpackableKv;
    }
    const bool valid = valid_pending(pending);
    ContractAccess::consume(pending);

    std::array<std::uint32_t, kMaximumConcurrency> lanes{};
    std::array<GenerationTimings, kMaximumConcurrency> timings{};
    std::array<SpeculativeStats, kMaximumConcurrency> speculative{};
    std::array<PendingKind, kMaximumConcurrency> pending_kinds{};
    const auto release_members = [&]() noexcept {
        std::array<std::uint32_t, kMaximumConcurrency> failed_lanes{};
        std::size_t failed_count = 0;
        for (std::size_t row = 0; row < row_count; ++row) {
            if (ContractAccess::owner(members[row]) != this) { continue; }
            const std::uint32_t lane = ContractAccess::lane(members[row]).value;
            if (lane >= max_concurrency) { continue; }
            failed_lanes[failed_count++] = lane;
        }
        clear_execution_failure_lanes(
            std::span<const std::uint32_t>(failed_lanes.data(), failed_count));
        pending_transaction_.reset();
    };

    try {
        if (!valid || row_count == 0 || row_count > max_concurrency ||
            decisions.size() != row_count) {
            throw std::logic_error("pending transaction capability or decision shape is invalid");
        }
        std::array<std::uint32_t, kMaximumConcurrency> accepted{};
        std::array<std::uint8_t, kMaximumConcurrency> terminal{};
        std::array<std::uint8_t, kMaximumConcurrency> discarded{};
        std::array<std::optional<std::uint32_t>, kMaximumConcurrency> prefix_execution_splits{};
        for (std::size_t row = 0; row < row_count; ++row) {
            const std::uint32_t lane                = ContractAccess::lane(members[row]).value;
            lanes[row]                              = lane;
            const PendingCandidate& candidate       = requests[lane].pending;
            pending_kinds[row]                      = candidate.kind;
            const runtime::CommitDecision& decision = decisions[row];
            if ((decision.cancelled && decision.failed) ||
                (!decision.cancelled && decision.failed != row_failed[row]) ||
                ((decision.cancelled || decision.failed) &&
                 (decision.accepted_tokens != 0 || !decision.terminal)) ||
                (!(decision.cancelled || decision.failed) &&
                 (decision.accepted_tokens == 0 || decision.accepted_tokens > candidate.produced ||
                  (!decision.terminal && decision.accepted_tokens != candidate.produced))) ||
                (decision.prefix_execution_split_after &&
                 ((decision.cancelled || decision.failed) ||
                  *decision.prefix_execution_split_after == 0 ||
                  *decision.prefix_execution_split_after > decision.accepted_tokens))) {
                throw std::logic_error("pending transaction decision is invalid");
            }
            accepted[row]                = decision.accepted_tokens;
            terminal[row]                = decision.terminal ? 1U : 0U;
            discarded[row]               = (decision.cancelled || decision.failed) ? 1U : 0U;
            prefix_execution_splits[row] = decision.prefix_execution_split_after;
            // A row whose logits went non-finite, or whose KV has a row with no packed form (discarded either way),
            // may have published state it never computed correctly: its release withdraws its prefix-cache entries
            // (spec §7.8).
            if (row_withdraw[row] && hybrid_) { hybrid_lanes_[lane].withdraw = true; }
            if (discarded[row]) {
                timings[row]     = requests[lane].timings;
                speculative[row] = std::move(requests[lane].speculative_stats);
            }
        }

        timing.pause();
        timing.include(
            resolve_pending_raw(std::span<const std::uint32_t>(lanes.data(), row_count),
                                std::span<const std::uint32_t>(accepted.data(), row_count),
                                std::span<const std::uint8_t>(terminal.data(), row_count),
                                std::span<const std::uint8_t>(discarded.data(), row_count),
                                std::span<const std::optional<std::uint32_t>>(
                                    prefix_execution_splits.data(), row_count),
                                failed_timing));
        timing.resume_post();
        pending_transaction_.reset();

        for (std::size_t row = 0; row < row_count; ++row) {
            if (!discarded[row]) { settle_unit(lanes[row]); }
        }
        // A round's commit is part of its execution: its span joins its rows' decode time (the prefill's for the
        // prefill's first token), as the decode and prefill calls charge theirs.
        const double seconds = std::chrono::duration<double>(Clock::now() - started).count();
        for (std::size_t row = 0; row < row_count; ++row) {
            GenerationTimings& charged = discarded[row] ? timings[row] : requests[lanes[row]].timings;
            if (pending_kinds[row] == PendingKind::Begin) {
                charged.prefill_seconds += seconds;
            } else {
                charged.decode_seconds += seconds;
                charged.decode_share_seconds += seconds / static_cast<double>(row_count);
            }
        }
        CommitResult out;
        out.row_count = row_count;
        for (std::size_t row = 0; row < row_count; ++row) {
            if (discarded[row]) {
                invalidate_lane(lanes[row]);
                out.rows[row] = CommitRowResult{
                    .disposition = decisions[row].failed
                                       ? runtime::CommitDisposition::FailedReleased
                                       : runtime::CommitDisposition::CancelledReleased,
                    .timings     = timings[row],
                    .speculative = std::move(speculative[row]),
                };
            } else if (decisions[row].terminal) {
                out.rows[row].disposition = runtime::CommitDisposition::Finishable;
                if (observation == runtime::CommitObservation::AllRows) {
                    out.rows[row].timings     = requests[lanes[row]].timings;
                    out.rows[row].speculative = requests[lanes[row]].speculative_stats;
                }
            } else {
                out.rows[row].disposition = runtime::CommitDisposition::Active;
                if (observation == runtime::CommitObservation::AllRows) {
                    out.rows[row].timings     = requests[lanes[row]].timings;
                    out.rows[row].speculative = requests[lanes[row]].speculative_stats;
                }
            }

            const auto& stats =
                discarded[row] ? out.rows[row].speculative : requests[lanes[row]].speculative_stats;
            out.rows[row].speculative_counters = {stats.rounds, stats.drafted_tokens,
                                                  stats.accepted_tokens, stats.fallback_steps};
        }
        out.timing = timing.finish();
        return out;
    } catch (...) {
        timing.resume_post();
        release_members();
        throw;
    }
}

DiscardResult ProgramImpl::abort_pending(PendingBatch&& pending) noexcept {
    DiscardResult out;
    const auto rows  = ContractAccess::rows(pending);
    const bool valid = valid_pending(pending);
    out.row_count    = std::min<std::size_t>(rows.size(), kMaximumConcurrency);
    std::array<SequenceHandle, kMaximumConcurrency> members{};
    for (std::size_t row = 0; row < out.row_count; ++row) { members[row] = rows[row]; }
    ContractAccess::consume(pending);
    if (!valid) { return out; }
    std::array<std::uint32_t, kMaximumConcurrency> failed_lanes{};
    for (std::size_t row = 0; row < out.row_count; ++row) {
        failed_lanes[row] = ContractAccess::lane(members[row]).value;
    }
    clear_execution_failure_lanes(
        std::span<const std::uint32_t>(failed_lanes.data(), out.row_count));
    pending_transaction_.reset();
    out.status = runtime::ConsumeStatus::Consumed;
    return out;
}

FinishResult ProgramImpl::finish(SequenceHandle handle) noexcept {
    FinishResult out;
    if (pending_transaction_ || !valid_sequence(handle)) { return out; }
    const auto lane = ContractAccess::lane(handle).value;
    auto& request   = requests[lane];
    if (request.lifecycle != Lifecycle::Finishable) { return out; }
    out.timings           = request.timings;
    out.speculative       = std::move(request.speculative_stats);
    out.constrained_draws = std::move(request.constraint_trace);
    out.ablation_gate     = ablation_decision(request);
    if (offload) {
        const auto& s = offload->engine().residency().stats();
        const auto& a = request.cache_at_admission;
        out.expert_cache = ExpertCacheStats{.routed        = s.routed - a.routed,
                                            .hits          = s.hits - a.hits,
                                            .decode_routed = s.decode_routed - a.decode_routed,
                                            .decode_hits   = s.decode_hits - a.decode_hits};
        offload->engine().report_request(a, request.cpu_served_at_admission,
                                         request.tier_at_admission ? &*request.tier_at_admission : nullptr);
    }
    try {
        device.synchronize();
        // The prefix cache retains the finished context: its blocks and an endpoint snapshot.
        hybrid_finish_lane(sequences[lane], true, &out.cache_created_prompt_tokens);
        clear_lane(sequences[lane], request);
        out.device_error = std::exchange(hybrid_release_error_, nullptr);
        out.status = runtime::ConsumeStatus::Consumed;
    } catch (...) {
        // The reply is whole on the host; the device failed under the work still enqueued (an out-of-memory
        // synchronize). The lane goes without an endpoint (its state may hold that failed work: clear_lane releases
        // its prefix-cache pins and path), and the Engine completes the request, then recovers the device.
        out.device_error = std::current_exception();
        clear_lane(sequences[lane], request);
        out.status = runtime::ConsumeStatus::Consumed;
    }
    return out;
}

AbortResult ProgramImpl::abort(SequenceHandle handle) noexcept {
    AbortResult out;
    if (pending_transaction_ || !valid_sequence(handle)) { return out; }
    const auto lane = ContractAccess::lane(handle).value;
    out.timings       = requests[lane].timings;
    out.speculative   = std::move(requests[lane].speculative_stats);
    out.ablation_gate = ablation_decision(requests[lane]);
    bool synchronized = true;
    try {
        device.synchronize();
    } catch (...) {
        // The device failed under the enqueued work: the lane is released as below but leaves no endpoint, and the
        // Engine recovers the device once this request is answered.
        out.device_error = std::current_exception();
        synchronized     = false;
    }
    if (context_transaction_ && context_transaction_->lane == lane) {
        abort_context();
    }
    if (requests[lane].lifecycle != Lifecycle::Empty) {
        const bool withdrawn = synchronized && withdraw_unpackable(sequences[lane]);
        hybrid_finish_lane(sequences[lane],
                           synchronized && !withdrawn && endpoint_consistent(requests[lane], sequences[lane]));
    }
    clear_lane(sequences[lane], requests[lane]);
    if (!out.device_error) { out.device_error = std::exchange(hybrid_release_error_, nullptr); }
    out.status = runtime::ConsumeStatus::Consumed;
    return out;
}

bool ProgramImpl::recover_after_failure(runtime::RecoveryCause cause) noexcept {
    struct Steps {
        ProgramImpl& p;
        bool failed_round = false;
        void open_gates() {} // no round of this family waits for the host behind a gate of its own
        bool needs_refill(runtime::RecoveryCause why) const {
            return p.offload && (why == runtime::RecoveryCause::MemoryShortage || p.offload->engine().half_changed());
        }
        void forget_loans() { p.offload->forget_loans(); }
        bool wait() {
            // The Engine raises the error between units, so only a pending batch would leave a lane's state undefined.
            if (p.pending_transaction_) { return false; }
            p.device.synchronize();
            return true;
        }
        void release_requests(runtime::RecoveryCause why) {
            p.abort_context();
            // Offloaded experts: a round that failed an expert read left undefined outputs, which prefix
            // entries it published may hold. After a shortage any entry may: a drafted round's fold, a snapshot's image
            // and a tap are published before anything waits for the work that writes them.
            failed_round = why == runtime::RecoveryCause::MemoryShortage;
            if (p.offload) {
                p.offload->drop_round();
                p.offload->engine().abandon_round();
                failed_round = p.offload->engine().take_failed_round() || failed_round;
            }
            // Each lane releases references into the index (its path, its pins, its snapshots), which a rebuilt index no longer
            // knows (a stale reference throws inside the lane's noexcept release): so before rebuild_stores. A lane of a
            // failed round publishes no endpoint: the round's state is undefined.
            for (std::uint32_t lane = 0; lane < p.max_concurrency; ++lane) {
                if (p.requests[lane].lifecycle == Lifecycle::Empty) { continue; }
                const bool withdrawn = p.withdraw_unpackable(p.sequences[lane]);
                p.hybrid_finish_lane(p.sequences[lane],
                                     !failed_round && !withdrawn && endpoint_consistent(p.requests[lane], p.sequences[lane]));
                p.clear_lane(p.sequences[lane], p.requests[lane]);
            }
        }
        void forget_rounds() {
            // A mask's upload may be what failed: its slot is recorded as holding the new mask before the copy.
            std::fill(p.grammar_held.begin(), p.grammar_held.end(), nullptr);
        }
        bool reset_services() {
            if (!p.offload) { return true; }
            auto& engine = p.offload->engine();
            return (!engine.stream() || !engine.stream()->quarantined()) && engine.reset_cpu_service();
        }
        bool rebuild_stores(runtime::RecoveryCause, bool refill) {
            if (failed_round) { p.hybrid_reset_cache(); }
            p.hybrid_release_error_ = nullptr;
            return !refill || p.offload->refill(p.device.stream);
        }
    };
    return runtime::recover_program(Steps{*this}, cause);
}

void ProgramImpl::fail_all_cleanup() noexcept {
    try {
        device.synchronize();
    } catch (...) {}
    abort_context();
    pending_transaction_.reset();
    for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
        if (requests[lane].lifecycle != Lifecycle::Empty) {
            clear_lane(sequences[lane], requests[lane]);
        }
    }
    if (offload) {
        offload->drop_round();
        try {
            offload->return_stream(device.stream);
        } catch (...) {}
    }
    hybrid_reset_cache();
}

void ProgramImpl::hybrid_reset_cache() noexcept {
    if (!hybrid_) { return; }
    if (device.transfer_stream != nullptr) { (void)cudaStreamSynchronize(device.transfer_stream); }
    hybrid_->clear();
    // Everything that names an entry of the old index goes with it (a paused request's references stay, and name nothing
    // in the rebuilt one: PrefixIndexConfig::first_generation).
    hybrid_withdrawal_         = {};
    hybrid_finished_sources_   = {};
    hybrid_finished_from_      = {};
    hybrid_tool_holds_changed_ = !hybrid_tool_holds_.empty();
    hybrid_tool_holds_.clear();
}

void ProgramImpl::shutdown_cleanup() noexcept {
    if (hybrid_) {
        try {
            device.synchronize();
        } catch (...) {}
        abort_context();
        pending_transaction_.reset();
        // Every lane writes its blocks through to the Host tier as it is released, so the save
        // below sees the whole tree.
        for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
            if (requests[lane].lifecycle != Lifecycle::Empty) {
                clear_lane(sequences[lane], requests[lane]);
            }
        }
        save_hybrid_cache_for_shutdown();
    }
    fail_all_cleanup();
    if (offload) {
        offload->engine().report_layers();
        offload->engine().save_state();
    }
}
} // namespace infernix::models::qwen3_5::detail
