#include "models/qwen3_5/program/program_impl.h"
#include "core/pinned_upload.h"
#include "models/qwen3_5/program/context_work.h"
#include "models/qwen3_5/program/execution_context.h"
#include "models/qwen3_5/program/graph_execution.h"
#include "models/qwen3_5/program/planning/fast_paths.h"
#include "models/qwen3_5/program/planning/graph_profiles.h"
#include "core/nvtx.h"
#include "core/device.h"
#include "core/plan_exceeded.h"
#include "infernix/ops/prepare_ragged_prefix.h"
#include "infernix/ops/sampling.h"
#include "infernix/ops/scatter.h"
#include "infernix/ops/speculative_tree.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace infernix::models::qwen3_5::execution {
namespace {

auto ordinary_batch_body(OrdinaryBatchContext& state, std::int32_t batch_size,
                         ops::CausalAttentionExecutionEnvelope envelope) {
    return [&state, batch_size, envelope] {
        if (batch_size <= 0 || batch_size > static_cast<std::int32_t>(kMaximumConcurrency)) {
            throw std::logic_error("ordinary decode batch state is incomplete");
        }

        qwen3_5::OrdinaryDecodeState& ordinary = state.frame;
        // By the SMs, as every round's inputs and results: the one copy engine serves both directions in order, so behind a
        // snapshot on its way to the Host (190 MiB on the 27B) a copy of a few bytes waits milliseconds (IC-48).
        upload_pinned(ordinary.ingress.data, &state.host_ingress, sizeof(qwen3_5::OrdinaryDecodeIngress),
                      state.execution.device.stream);

        TextContext card(state.execution.device, state.execution.parameters, state.execution.work,
                         {}, state.execution.state_images, state.execution.io,
                         state.execution.prefill_hidden, state.execution.prefill_chunk, 0, {},
                         &state.text_cache);
        card.set_execution_schedule(state.execution.execution_schedule);
        card.set_ablate_cut_call(state.adapter_call);

        Tensor tokens             = ordinary.tokens.slice(0, 0, batch_size);
        Tensor cache_positions    = ordinary.cache_positions.slice(0, 0, batch_size);
        Tensor rope_positions     = ordinary.rope_positions.slice(0, 0, batch_size);
        Tensor kv_rows            = ordinary.text_kv_table_rows.slice(0, 0, batch_size);
        Tensor state_sources      = ordinary.state_source_slots.slice(0, 0, batch_size);
        Tensor state_destinations = ordinary.state_destination_slots.slice(0, 0, batch_size);
        Tensor hidden             = ordinary.hidden.slice(1, 0, batch_size);
        Tensor logits             = ordinary.logits.slice(1, 0, batch_size);
        Tensor sampled            = ordinary.sampled_tokens.slice(0, 0, batch_size);

        card.ordinary_decode_batch(tokens, cache_positions, rope_positions, kv_rows, state_sources,
                                   state_destinations, envelope, hidden, logits);
        ops::scatter(hidden, state_destinations, state.continuation_hidden_store,
                     state.execution.device.stream);
        qwen3_5::constrain_round_logits(
            state.execution.io, logits, nullptr,
            dimension(state.execution.parameters.model.resources().public_token_count),
            state.execution.device.stream);
        ops::sample(logits, sampled,
                    dimension(state.execution.parameters.model.resources().public_token_count),
                    ordinary.sampling, cache_positions, ops::kSamplePurposeDecode,
                    state.execution.work, state.execution.device.stream);
        const PinnedResult egress{&state.host_egress, ordinary.egress.data, sizeof(qwen3_5::OrdinaryDecodeEgress)};
        store_pinned_group({&egress, 1}, state.execution.device.stream);
    };
}

} // namespace

void capture_ordinary_decode_batch(OrdinaryBatchContext& state, std::int32_t batch_size,
                                   ops::CausalAttentionExecutionEnvelope envelope,
                                   DecodeGraphDefinition& definition) {
    auto body = ordinary_batch_body(state, batch_size, envelope);
    capture_graph(state, definition, body);
}

void ordinary_decode_batch(OrdinaryBatchContext& state, std::int32_t batch_size,
                           ops::CausalAttentionExecutionEnvelope envelope,
                           DecodeGraphExecutable* executable) {
    auto body = ordinary_batch_body(state, batch_size, envelope);
    run_prepared(state, executable, body);
}

} // namespace infernix::models::qwen3_5::execution

namespace infernix::models::qwen3_5::detail {

namespace {

// An n-gram tree row's round: its accepted path left the main chain at draft `branch` (> 0) or stayed on
// it (0); the drafts it accepted after leaving it are what the main chain's copy alone would not have. The
// request's tree gain learns the round's tokens over its copy's alone (`copy` drafts, of which the tree's main
// chain held `main_depth`): the copy stops where the path left it, or, where the path took the whole main
// chain, goes on through the rest of the copy at the request's copy acceptance.
void record_ngram_tree_row(RequestControl& request, std::int32_t branch, std::int32_t accepted,
                           std::uint32_t main_depth, std::uint32_t copy) {
    SpeculativeStats& stats = request.speculative_stats;
    stats.ngram_tree_rounds += 1;
    if (branch > accepted) { throw std::runtime_error("an n-gram tree row returned an invalid branch"); }
    double chain = branch > 0 ? static_cast<double>(branch) : static_cast<double>(accepted + 1);
    if (branch <= 0 && static_cast<std::uint32_t>(accepted) == main_depth && copy > main_depth) {
        const double p = stats.ngram_drafted_tokens >= 64
                             ? static_cast<double>(stats.ngram_accepted_tokens) / static_cast<double>(stats.ngram_drafted_tokens)
                             : runtime::speculative::kNgramTreeCopyAcceptancePrior;
        double reach = 1.0;
        for (std::uint32_t k = main_depth; k < copy; ++k) {
            reach *= p;
            chain += reach;
        }
    }
    request.ngram_tree_gain = (1.0 - runtime::speculative::kNgramTreeGainWeight) * request.ngram_tree_gain +
                              runtime::speculative::kNgramTreeGainWeight * static_cast<double>(accepted + 1) / chain;
    if (branch <= 0) { return; }
    stats.ngram_tree_side_rounds += 1;
    stats.ngram_tree_side_accepted_tokens += static_cast<std::uint64_t>(accepted - branch + 1);
}

// Whether a row whose copy sources form a tree verifies it: while the request's tree rounds gain over their copies
// alone, else every kNgramTreeProbeInterval-th eligible round (so a text whose sources start to differ is seen).
bool ngram_tree_wanted(RequestControl& request) {
    if (request.ngram_tree_gain >= 1.0) { return true; }
    return ++request.ngram_tree_skipped % runtime::speculative::kNgramTreeProbeInterval == 0;
}

// The sparse acceptance's proposal of a deterministic draft (sampled-mtp-drafts verifying an
// argmax draft or a padding column): the draft with q 1, then the smallest other ids with q 0, as
// ops::speculative_sample_sparse_drafts fills a one-hot column.
void one_hot_proposal(TokenId draft, std::span<TokenId> candidates, std::span<float> q) {
    TokenId filler = 0;
    for (std::size_t slot = 0; slot < candidates.size(); ++slot) {
        if (slot == 0) {
            candidates[slot] = draft;
        } else {
            if (filler == draft) { ++filler; }
            candidates[slot] = filler++;
        }
        q[slot] = slot == 0 ? 1.0F : 0.0F;
    }
}

// A copy round's n-gram trees: each copy row whose sources continue differently within its limits gets its tree in
// `trees`, unless its request's tree rounds have not gained over its copies (ngram_tree_wanted). A row with a
// TokenConstraint verifies its copy as a chain: the constraint names one step per chain column. True when a row has
// one.
bool choose_ngram_trees(ProgramImpl& program, std::span<const std::uint32_t> lanes,
                        std::span<const runtime::RoundBudget> budgets, std::span<const runtime::speculative::NgramProposer::Match> matches,
                        std::array<runtime::speculative::NgramTree, kMaximumConcurrency>& trees) {
    bool any = false;
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        if (matches[row].tokens.empty() || program.constraint_plan(lanes[row]) != nullptr) { continue; }
        const runtime::speculative::NgramTreeLimits limits =
            program.ngram_tree_limits(program.active_sequence(lanes[row]).execution_frontier, budgets[row]);
        if (limits.depth == 0 || limits.nodes < limits.depth + 2U) { continue; }
        runtime::speculative::NgramTree tree = program.ngram_tree(lanes[row], matches[row], limits);
        // A request whose tree rounds have not gained over its copies verifies them as chains (probing now and then).
        if (tree.tree() && !ngram_tree_wanted(program.requests[lanes[row]])) { continue; }
        if (tree.tree()) {
            trees[row] = std::move(tree);
            any        = true;
        }
    }
    return any;
}

// The round's constraint rows, one per lane in batch order, staged for `width` columns a row.
std::array<ProgramImpl::ConstraintRow, kMaximumConcurrency>
stage_round_constraints(ProgramImpl& program, std::span<const std::uint32_t> lanes, std::uint32_t width) {
    std::array<ProgramImpl::ConstraintRow, kMaximumConcurrency> rows{};
    for (std::size_t row = 0; row < lanes.size(); ++row) { rows[row] = program.constraint_row(lanes[row]); }
    program.stage_constraint_columns(std::span<const ProgramImpl::ConstraintRow>(rows.data(), lanes.size()), width);
    return rows;
}

// A decode round's wait for the device, timed as its wait (`range` names it in a trace).
void wait_for_round(ProgramImpl& program, runtime::ExecutionTimingRecorder& timing, nvtx::Name range,
                    std::size_t rows) {
    timing.begin_wait();
    {
        nvtx::ScopedRange wait_range(range, nvtx::Category::Control, static_cast<std::uint64_t>(rows));
        program.device.synchronize();
    }
    timing.end_wait();
}

// A decode round that failed once it began: it waits for what it submitted (a failure there is not the one that
// propagates), drops its offloaded-expert round and clears its lanes. The caller rethrows.
void abandon_round(ProgramImpl& program, runtime::ExecutionTimingRecorder& timing, nvtx::Name range,
                   std::span<const std::uint32_t> lanes) {
    timing.begin_wait();
    try {
        nvtx::ScopedRange wait_range(range, nvtx::Category::Control, static_cast<std::uint64_t>(lanes.size()));
        program.device.synchronize();
    } catch (...) {}
    timing.end_wait();
    if (program.offload) { program.offload->drop_round(); }
    program.clear_execution_failure_lanes(lanes);
}

// A speculative row's round in its request's counters: a row that verified no draft took a fallback step; one that
// did counts its drafts (`copy`: an n-gram copy), its accepted drafts by position and the round's step. True when it
// verified a draft.
bool count_speculative_round(SpeculativeStats& stats, std::uint32_t drafted, std::int32_t accepted, bool copy) {
    if (drafted == 0) {
        stats.fallback_steps += 1;
        return false;
    }
    stats.rounds += 1;
    stats.drafted_tokens += drafted;
    stats.accepted_tokens += static_cast<std::uint32_t>(accepted);
    for (std::int32_t i = 0; i < accepted; ++i) { stats.accepted_per_position[static_cast<std::size_t>(i)] += 1; }
    stats.round_steps.push_back({.drafted  = static_cast<std::uint16_t>(drafted),
                                 .accepted = static_cast<std::uint16_t>(accepted),
                                 .ngram    = copy});
    return true;
}

// A copy row's round in its request's n-gram counters, and in the archive's when its copy came from the archive.
void count_ngram_round(SpeculativeStats& stats, const runtime::speculative::NgramProposer::Match& match, std::uint32_t drafted,
                       std::int32_t accepted) {
    if (match.tokens.empty()) { return; }
    stats.ngram_rounds += 1;
    stats.ngram_drafted_tokens += drafted;
    stats.ngram_accepted_tokens += accepted;
    if (match.archived) {
        stats.ngram_archive_rounds += 1;
        stats.ngram_archive_drafted_tokens += drafted;
        stats.ngram_archive_accepted_tokens += accepted;
    }
}

// What a row's round tells of the request's copies (RequestControl::copy_cooldown).
void judge_round(RequestControl& request, const runtime::speculative::NgramProposer::Match& match, std::uint32_t drafted,
                 std::int32_t accepted) {
    if (drafted == 0) { return; }
    if (match.tokens.empty()) {
        request.drafter_rounds = std::min(request.drafter_rounds + 1U, 8U);
        request.drafter_kept += (static_cast<float>(accepted) - request.drafter_kept) / static_cast<float>(request.drafter_rounds);
        return;
    }
    request.copy_cooldown.observe(match, drafted, static_cast<std::uint32_t>(accepted), static_cast<std::uint32_t>(request.drafter_kept));
}

// A row that verified its round's draft tree: the width controller learns its accepted path (the `accepted` + 1 of
// the round's `width` columns from `path`), and a path that left the main chain at column `branch` (> 0) counts its
// side tokens. A branch past the accepted path is invalid metadata (`invalid`, the backend's message).
void count_tree_row(SpeculativeStats& stats, std::optional<TreeWidthController>& controller, const std::int32_t* path,
                    std::int32_t branch, std::int32_t accepted, std::uint32_t width, const char* invalid) {
    if (controller) {
        controller->observe_tree_row(std::span<const std::int32_t>(path, static_cast<std::size_t>(accepted) + 1U),
                                     width);
    }
    stats.tree_rounds += 1;
    if (branch > 0) {
        if (branch > accepted) { throw std::runtime_error(invalid); }
        stats.tree_side_rounds += 1;
        stats.tree_side_accepted_tokens += static_cast<std::uint32_t>(accepted - branch + 1);
    }
}

// The row's round, pending its commit: `produced` tokens from the execution and ledger frontiers it began at. The
// round's time is the row's decode time (`share`: the row's part of the batch's).
void pend_speculative_round(RequestControl& request, std::uint32_t base_E, std::uint32_t base_S,
                            std::int32_t produced, std::uint32_t verify_drafts, bool tree_acceptance, double seconds,
                            double share) {
    request.pending   = PendingCandidate{
          .kind            = PendingKind::Speculative,
          .base_E          = base_E,
          .base_S          = base_S,
          .prompt_tokens   = 0,
          .produced        = static_cast<std::uint32_t>(produced),
          .verify_drafts   = verify_drafts,
          .tree_acceptance = tree_acceptance,
    };
    request.lifecycle = Lifecycle::Pending;
    request.timings.decode_seconds += seconds;
    request.timings.decode_share_seconds += share;
}

} // namespace

void ProgramImpl::install_sampling(SequenceState& sequence, RequestControl& request,
                                   const ops::SamplingConfig& config) {
    Tensor counts = token_counts.slice(1, static_cast<std::int32_t>(sequence.lane), 1)
                        .view({dimension(parameters.model.resources().public_token_count)});
    request.sampling_host     = config;
    if (offload) {
        auto& engine                    = offload->engine();
        request.cache_at_admission      = engine.residency().stats();
        request.cpu_served_at_admission = engine.cpu_served();
        request.tier_at_admission.reset();
        if (const auto* tier = engine.tier()) { request.tier_at_admission = tier->stats(); }
    }
    request.speculative_stats = SpeculativeStats{
        .backend               = speculative_backend,
        .enabled               = speculative_backend != SpeculativeBackend::None,
        .draft_window          = draft_window,
        .accepted_per_position = std::vector<std::uint64_t>(draft_window, 0),
        .rounds_by_draft_length =
            std::vector<std::uint64_t>(
                speculative_backend != SpeculativeBackend::None ? neural_draft_window : 0U, 0),
    };
    const bool penalties = request.sampling_host.presence_penalty != 0.0F ||
                           request.sampling_host.frequency_penalty != 0.0F;
    if (penalties) { CUDA_CHECK(cudaMemsetAsync(counts.data, 0, counts.bytes(), device.stream)); }
    request.sampling_host.token_counts =
        penalties ? static_cast<std::int32_t*>(counts.data) : nullptr;
    // The lane's earlier rounds have completed: a flag they left belongs to no request now.
    *nonfinite_flag(sequence.lane)  = 0;
    request.sampling_host.nonfinite = nonfinite_flag(sequence.lane);
    Tensor config_lane = sampling_config.slice(1, static_cast<std::int32_t>(sequence.lane), 1);
    upload_pinned(config_lane.data, &request.sampling_host, sizeof(request.sampling_host), device.stream);
}

void ProgramImpl::copy_tail(SequenceState& sequence, const Tensor& source) {
    if (source.dtype != DType::BF16 ||
        source.ne[0] != dimension(parameters.model.config().text.hidden_size) ||
        source.ne[1] != 1) {
        throw std::logic_error("target tail hidden has an invalid shape");
    }
    CUDA_CHECK(cudaMemcpyAsync(sequence.tail_hidden.data, source.data, sequence.tail_hidden.bytes(),
                               cudaMemcpyDeviceToDevice, device.stream));
    sequence.tail_hidden_valid = true;
}

void ProgramImpl::copy_round_token() {
    const PinnedResult token{host_tokens, io.token.data, sizeof(TokenId)};
    store_pinned_group({&token, 1}, device.stream);
}

void ProgramImpl::mark_workspace_usage(std::size_t phase_bytes) noexcept {
    workspace_logical_peak_bytes = std::max(workspace_logical_peak_bytes, phase_bytes);
}

const GdnReplayRecords* ProgramImpl::round_replay_records(std::uint32_t verify_drafts) const {
    if (!replay_records) { return nullptr; }
    if (verify_drafts == draft_window) { return &*replay_records; }
    for (const NarrowReplayView& view : narrow_replay_views) {
        if (view.records.spec.width == static_cast<std::int32_t>(verify_drafts + 1U)) {
            return &view.records;
        }
    }
    throw std::logic_error("speculative round width has no ReplaySSM record view");
}

const ops::GdnReplayFoldPlan& ProgramImpl::round_replay_fold(std::uint32_t verify_drafts) const {
    if (!replay_fold) { throw std::logic_error("speculative round has no ReplaySSM fold"); }
    if (verify_drafts == draft_window) { return *replay_fold; }
    for (const NarrowReplayView& view : narrow_replay_views) {
        if (view.records.spec.width == static_cast<std::int32_t>(verify_drafts + 1U)) {
            return view.fold;
        }
    }
    throw std::logic_error("speculative round width has no ReplaySSM fold");
}

SpeculativeRoundFamily& ProgramImpl::round_family(SpeculativeRoundKind kind, std::uint32_t drafts,
                                                  bool split) {
    SpeculativeRoundFamily* best = nullptr;
    for (SpeculativeRoundFamily& family : round_families) {
        if (family.shape.kind != kind || family.shape.split != split ||
            family.shape.verify_drafts < drafts) {
            continue;
        }
        if (best == nullptr || family.shape.verify_drafts < best->shape.verify_drafts) {
            best = &family;
        }
    }
    if (!within_plan(best != nullptr)) {
        throw PlanExceeded("speculative round has no family of the requested width");
    }
    return *best;
}

void ProgramImpl::enqueue_dflash_context_append(std::span<const std::uint32_t> lanes,
                                                std::span<const std::uint32_t> starts,
                                                std::span<const std::uint32_t> counts) {
    if (!is_masked_draft_backend(speculative_backend) || !dflash || !io.dflash_decode ||
        lanes.empty() || lanes.size() > max_concurrency || starts.size() != lanes.size() ||
        counts.size() != lanes.size()) {
        throw std::logic_error("DFlash context append has invalid membership");
    }

    std::uint32_t minimum_count = draft_window + 1U;
    std::uint32_t maximum_count = 0;
    *dflash_host_ingress        = {};
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        const std::uint32_t lane = lanes[row];
        if (lane >= max_concurrency || counts[row] == 0 || counts[row] > draft_window + 1U ||
            std::find(lanes.begin(), lanes.begin() + static_cast<std::ptrdiff_t>(row), lane) !=
                lanes.begin() + static_cast<std::ptrdiff_t>(row)) {
            throw std::logic_error("DFlash context append contains an invalid row");
        }
        SequenceState& sequence   = active_sequence(lane);
        const std::uint32_t start = starts[row];
        const std::uint64_t end64 = static_cast<std::uint64_t>(start) + counts[row];
        const std::uint32_t end   = static_cast<std::uint32_t>(end64);
        if (!sequence.kv || text_kv_addresses->bound_row(sequence.kv->text) < 0 ||
            (backend_kv_cache() && (!sequence.kv->backend ||
                                    backend_kv_addresses->bound_row(*sequence.kv->backend) < 0)) ||
            end64 > capacity) {
            throw std::logic_error("DFlash context append is outside retained target storage");
        }
        dflash_host_ingress->context_frontiers[row] =
            checked_i32(start, "DFlash append context frontier");
        dflash_host_ingress->execution_frontiers[row] =
            checked_i32(end, "DFlash append target frontier");
        dflash_host_ingress->dflash_kv_table_rows[row] =
            sequence.kv->backend ? backend_kv_addresses->bound_row(*sequence.kv->backend) : 0;
        dflash_host_ingress->active_lanes[row]            = static_cast<std::int32_t>(lane);
        const StateImageSelectors selectors               = state_selectors(sequence);
        dflash_host_ingress->state_source_slots[row]      = selectors.source;
        dflash_host_ingress->state_destination_slots[row] = selectors.destination;
        // Context append writes only the draft caches. Target execution owns Main KV
        // coverage, including any uncommitted suffix that survives until the round is settled.
        // DFlash2 has only fixed cyclic state; DFlash also grows its Full backend KV here.
        if (sequence.kv->backend) {
            backend_kv_addresses->ensure_mapped_to_tokens(*sequence.kv->backend, end,
                                                          device.stream);
        }
        minimum_count = std::min(minimum_count, counts[row]);
        maximum_count = std::max(maximum_count, counts[row]);
    }

    qwen3_5::DFlashDecodeState& frame = *io.dflash_decode;
    upload_pinned(frame.ingress.data, dflash_host_ingress, sizeof(qwen3_5::DFlashDecodeIngress), device.stream);
    const auto batch                = static_cast<std::int32_t>(lanes.size());
    Tensor active_lane_tensor       = frame.active_lanes.slice(0, 0, batch);
    Tensor state_destination_tensor = frame.state_destination_slots.slice(0, 0, batch);
    Tensor device_starts            = frame.context_frontiers.slice(0, 0, batch);
    Tensor device_ends              = frame.execution_frontiers.slice(0, 0, batch);
    Tensor table_rows               = frame.dflash_kv_table_rows.slice(0, 0, batch);
    Tensor positions                = frame.append_positions.slice(1, 0, batch);
    Tensor device_counts            = frame.append_counts.slice(0, 0, batch);

    work.reset();
    Tensor features =
        work.alloc(DType::BF16, {dimension(parameters.draft->feature_projection.weight.k),
                                 static_cast<std::int32_t>(draft_window + 1U), batch});
    ops::prepare_ragged_prefix(dflash->pending_features, active_lane_tensor, device_starts,
                               device_ends, features, positions, device_counts, device.stream);

    execution::DFlashAppendContext state{{device, parameters, work, *state_images,
                                          replay_records ? &*replay_records : nullptr, io,
                                          prefill_hidden, prefill_chunk, proposal_head,
                                          execution_schedule},
                                         *dflash};
    mark_workspace_usage(workspace_plan.dflash_context);
    execution::dflash_append_context(state, features, positions, device_counts,
                                     state_destination_tensor, table_rows,
                                     {minimum_count, maximum_count});
}

void ProgramImpl::validate_licensed_tokens(std::span<const TokenId> tokens) const {
    for (const TokenId token : tokens) {
        if (token < 0 || token >= dimension(parameters.model.resources().public_token_count)) {
            throw std::runtime_error("target returned a token outside the public token domain");
        }
    }
}

runtime::BatchedGeneratedRound ProgramImpl::decode_ordinary_batch(
    std::span<const std::uint32_t> lanes, std::span<const runtime::RoundBudget> budgets,
    runtime::ExecutionTiming* failed_timing, runtime::TokenMaskProvider* masks) {
    nvtx::ScopedRange round_range(nvtx::Name::DecodeOrdinaryRound, nvtx::Category::Decode,
                                  static_cast<std::uint64_t>(lanes.size()));
    runtime::ExecutionTimingRecorder timing(runtime::ExecutionTimingPhase::Submit, failed_timing);
    if (speculative_backend != SpeculativeBackend::None) {
        throw std::logic_error("ordinary batch execution requires the ordinary backend");
    }
    if (lanes.empty() || lanes.size() > max_concurrency || budgets.size() != lanes.size()) {
        throw std::invalid_argument("ordinary batch membership is invalid");
    }

    std::uint32_t maximum_frontier = 0;
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        const std::uint32_t lane = lanes[row];
        if (lane >= max_concurrency ||
            std::find(lanes.begin(), lanes.begin() + static_cast<std::ptrdiff_t>(row), lane) !=
                lanes.begin() + static_cast<std::ptrdiff_t>(row)) {
            throw std::invalid_argument("ordinary batch contains an invalid or duplicate lane");
        }
        const SequenceState& sequence = active_sequence(lane);
        const RequestControl& request = requests[lane];
        if (request.lifecycle != Lifecycle::Active ||
            budgets[row].generated_tokens_remaining == 0 || !sequence.kv ||
            text_kv_addresses->bound_row(sequence.kv->text) < 0 ||
            sequence.execution_frontier >= capacity ||
            sequence.ledger_frontier != sequence.execution_frontier + 1 ||
            sequence.ledger.size() != sequence.ledger_frontier ||
            sequence.ledger_splits.size() != sequence.ledger_frontier) {
            throw std::logic_error("ordinary batch row is not decode-ready");
        }
        maximum_frontier = std::max(maximum_frontier, sequence.execution_frontier);
    }

    const auto start = Clock::now();
    try {
        std::optional<nvtx::ScopedRange> submit_range;
        submit_range.emplace(nvtx::Name::DecodeOrdinarySubmit, nvtx::Category::Decode,
                             static_cast<std::uint64_t>(lanes.size()));
        DecodeGraphExecutable* executable = nullptr;
        ops::CausalAttentionExecutionEnvelope envelope{maximum_frontier + 1, maximum_frontier + 1};
        // Gate decisions are final at decode. Select once per round, without a device read or a batch split.
        const bool conditional = parameters.model.options().dynamic_lora;
        const bool stock = conditional && std::none_of(lanes.begin(), lanes.end(), [&](auto lane) {
            return requests[lane].ablation.cut();
        });
        auto& graphs = stock ? stock_graphs : ordinary_graphs;
        if (round_graphs()) {
            DecodeGraphProfile& profile =
                graphs.select(static_cast<std::uint32_t>(lanes.size()), maximum_frontier);
            executable = &graphs.install(profile);
            envelope   = {profile.min_execution_frontier + 1, profile.max_execution_frontier + 1};
        }

        for (std::size_t row = 0; row < lanes.size(); ++row) {
            SequenceState& sequence            = active_sequence(lanes[row]);
            const RequestControl& request      = requests[lanes[row]];
            const std::uint32_t frontier       = sequence.execution_frontier;
            ordinary_host_ingress->tokens[row] = sequence.ledger.back();
            ordinary_host_ingress->cache_positions[row] =
                checked_i32(frontier, "ordinary batch position");
            ordinary_host_ingress->rope_positions[row] =
                checked_i32(frontier, "ordinary batch RoPE position") + sequence.rope_delta;
            ordinary_host_ingress->text_kv_table_rows[row] =
                text_kv_addresses->bound_row(sequence.kv->text);
            const StateImageSelectors selectors                 = state_selectors(sequence);
            ordinary_host_ingress->state_source_slots[row]      = selectors.source;
            ordinary_host_ingress->state_destination_slots[row] = selectors.destination;
            ordinary_host_ingress->sampling[row]                = request.sampling_host;
            ordinary_host_ingress->sampling[row].mask           = fill_grammar_mask(masks, row, {});
            bind_reasoning_ban(masks, row, ordinary_host_ingress->sampling[row]);
            ensure_sequence_kv_mapped(sequence, frontier + 1, 0);
        }

        execution::OrdinaryBatchContext schedule_state{
            {device, parameters, work, *state_images,
             replay_records ? &*replay_records : nullptr, io, prefill_hidden, prefill_chunk,
             proposal_head, execution_schedule},
            decoder->text_kv,
            *io.ordinary,
            *ordinary_host_ingress,
            *ordinary_host_egress,
            state_images->continuation_hidden_store(),
            stock ? execution::AblateCutCall::None :
            conditional && lanes.size() == 1 ? execution::AblateCutCall::All : execution::AblateCutCall::Lanes};

        const std::array<ConstraintRow, kMaximumConcurrency> constraint_rows =
            stage_round_constraints(*this, lanes, 1);

        mark_workspace_usage(workspace_plan.ordinary_round);
        // A one-row round's context sets plain decode's one-column divisor where it applies.
        if (offload) { offload->begin_round(device.stream, checked_i32(maximum_frontier, "ordinary batch position")); }
        execution::ordinary_decode_batch(schedule_state, static_cast<std::int32_t>(lanes.size()),
                                         envelope, executable);
        if (offload) { offload->enqueue_routes(device.stream, static_cast<std::int32_t>(lanes.size())); }
        submit_range.reset();
        wait_for_round(*this, timing, nvtx::Name::DecodeOrdinaryWait, lanes.size());
        // Offloaded experts: the error check, then the cache update deferred past the commit.
        if (offload) { offload->end_round(lanes, 1, 1, {}, parameters.model.info().name); }

        const double seconds = std::chrono::duration<double>(Clock::now() - start).count();
        const double share   = seconds / static_cast<double>(lanes.size());
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            SequenceState& sequence    = active_sequence(lanes[row]);
            RequestControl& request    = requests[lanes[row]];
            const std::uint32_t base_E = sequence.execution_frontier;
            const std::uint32_t base_S = sequence.ledger_frontier;
            const TokenId token        = ordinary_host_egress->sampled_tokens[row];
            validate_licensed_tokens(std::span<const TokenId>(&token, 1));
            if (const ConstraintRow& constrained = constraint_rows[row];
                constrained.plan != nullptr) {
                request.constraint_round =
                    read_constraint_draws(*constrained.plan, constrained.first_step, row,
                                          std::span<const TokenId>(&token, 1));
            }
            sequence.text_kv_valid = base_E + 1;
            commit_sequence_kv(sequence, sequence.text_kv_valid, 0);
            sequence.tail_hidden_valid = true;
            sequence.ledger.push_back(token);
            sequence.ledger_splits.append_generated(1);
            request.pending   = PendingCandidate{.kind          = PendingKind::Ordinary,
                                                 .base_E        = base_E,
                                                 .base_S        = base_S,
                                                 .prompt_tokens = 0,
                                                 .produced      = 1};
            request.lifecycle = Lifecycle::Pending;
            request.timings.decode_seconds += seconds;
            request.timings.decode_share_seconds += share;
        }
        return runtime::BatchedGeneratedRound{
            .tokens =
                std::span<const TokenId>(ordinary_host_egress->sampled_tokens.data(), lanes.size()),
            .timing = timing.finish(),
        };
    } catch (...) {
        abandon_round(*this, timing, nvtx::Name::DecodeOrdinaryWait, lanes);
        throw;
    }
}

void ProgramImpl::end_offloaded_round(std::span<const std::uint32_t> lanes, std::uint32_t width,
                                      std::span<const std::int32_t> counts, std::span<const std::int32_t> live_counts) {
    std::array<std::uint8_t, kMaximumConcurrency * kDFlashVerifyMaximumWidth> live{};
    if (counts.size() != lanes.size() || (!live_counts.empty() && live_counts.size() != lanes.size())) {
        throw std::logic_error("offloaded round's counts are not its lanes'");
    }
    if (!within_plan(lanes.size() * width <= live.size())) { throw PlanExceeded("offloaded round wider than its live mask"); }
    const auto clamp_width = [width](std::int32_t count) {
        return static_cast<std::uint32_t>(std::clamp<std::int32_t>(count, 0, static_cast<std::int32_t>(width)));
    };
    std::uint32_t tokens = 1;
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        tokens                  = std::max(tokens, clamp_width(counts[row]));
        const std::uint32_t used = clamp_width(live_counts.empty() ? counts[row] : live_counts[row]);
        for (std::uint32_t column = 0; column < width; ++column) { live[row * width + column] = column < used ? 1U : 0U; }
    }
    offload->end_round(lanes, static_cast<std::int32_t>(width), tokens,
                       std::span<const std::uint8_t>(live.data(), lanes.size() * width), parameters.model.info().name);
}

std::vector<runtime::speculative::NgramProposer::Match>
ProgramImpl::propose_ngram(std::span<const std::uint32_t> lanes,
                           std::span<const runtime::RoundBudget> budgets) {
    std::vector<runtime::speculative::NgramProposer::Match> matches(lanes.size());
    if (ngram_draft_window == 0) { return matches; }
    if (budgets.size() != lanes.size()) {
        throw std::invalid_argument("ngram budget count does not match lane count");
    }
    const std::uint32_t neural_drafts = ngram_copy_floor(static_cast<std::uint32_t>(lanes.size()));
    const std::uint32_t window        = lanes.size() > 1 ? ngram_batch_window : ngram_draft_window;
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        if (lanes[row] >= max_concurrency) {
            throw std::invalid_argument("ngram lane is out of range");
        }
        matches[row] = propose_ngram_one(lanes[row], budgets[row], neural_drafts, window,
                                         lanes.size() > 1 && is_masked_draft_backend(speculative_backend) &&
                                             !execution_schedule.fixed_speculation);
    }
    return matches;
}

std::uint32_t ProgramImpl::ngram_copy_floor(std::uint32_t batch_rows) const noexcept {
    // A one-row block round's copy must exceed the block (a floor of 7 there changed no round on
    // the copy-heavy rename workload, 2026-10-22).
    if (batch_rows > 1U && dflash_batch_drafts != 0) { return dflash_batch_drafts; }
    return neural_draft_window;
}

runtime::speculative::NgramTreeLimits ProgramImpl::ngram_tree_limits(std::uint32_t frontier,
                                               const runtime::RoundBudget& budget) const noexcept {
    // Columns F..F+nodes-1 of the context, and at most the drafts the budget leaves past the bonus.
    const std::uint32_t room  = frontier < capacity ? capacity - frontier : 0U;
    const std::uint32_t nodes = std::min(ngram_tree_nodes, room);
    const std::uint32_t emit  = budget.generated_tokens_remaining > 1 ? budget.generated_tokens_remaining - 1U : 0U;
    std::uint32_t depth       = std::min<std::uint32_t>(ops::kSpeculativeTreeMaxPathLength - 1, emit);
    depth                     = nodes >= 2U ? std::min(depth, nodes - 2U) : 0U;
    return {.depth = depth, .nodes = nodes, .paths = draft_tree_paths};
}

runtime::speculative::NgramTree ProgramImpl::ngram_tree(std::uint32_t lane, const runtime::speculative::NgramProposer::Match& main,
                                  runtime::speculative::NgramTreeLimits limits) const {
    const RequestControl& request = requests[lane];
    if (!request.ngram || main.tokens.empty() || limits.depth == 0) { return {}; }
    const auto& ledger = active_sequence(lane).ledger;
    const auto history =
        std::span<const TokenId>(ledger).last(std::min(runtime::speculative::kNgramMatchHistoryTokens, ledger.size()));
    // The round's copy is the main chain (it may come from the archive); the request's own index gives
    // the other sources, best first, each to the tree's depth.
    std::vector<runtime::speculative::NgramProposer::Match> candidates{main};
    for (auto& other : request.ngram->propose_candidates(history, limits.depth, ngram_min_match, 2U * limits.paths)) {
        candidates.push_back(std::move(other));
    }
    return runtime::speculative::build_ngram_tree(candidates, limits,
                            static_cast<std::int32_t>(parameters.model.resources().public_token_count));
}

void ProgramImpl::take_ngram_index(RequestControl& request, const RequestBasePlanImpl& base) {
    if (!base.ngram_index || !base.ngram_index->index) {
        if (base.prompt->one_token) { return; }
        throw std::logic_error("request plan carries no ngram index while ngram drafting is on");
    }
    request.ngram          = std::move(base.ngram_index->index);
    request.ngram_indexed  = base.prompt->token_ids.size();
    request.ngram_snapshot = base.prompt->ngram_snapshot;
}

runtime::speculative::NgramProposer::Match ProgramImpl::propose_ngram_one(std::uint32_t lane,
                                                    const runtime::RoundBudget& budget,
                                                    std::uint32_t neural_drafts,
                                                    std::uint32_t window, bool beside_drafter) {
    auto& request        = requests[lane];
    const auto& sequence = active_sequence(lane);
    const auto& ledger   = sequence.ledger;
    const auto room =
        sequence.execution_frontier < capacity ? capacity - sequence.execution_frontier - 1U : 0U;
    // The output budget does not size the copy: the round's kind and width follow from the copy
    // alone, and the round verifies only the drafts the budget admits. A budget-limited final
    // round therefore has the arithmetic of an unlimited one.
    const auto maximum = std::min(window, room);
    const bool rested = request.copy_cooldown.begin_round();
    // The neural path still validates decode readiness. No draft fits an anchor-only tail.
    if (maximum == 0 || budget.generated_tokens_remaining <= 1) { return {}; }
    if (!request.ngram || request.ngram_indexed > ledger.size()) {
        throw std::logic_error("ngram committed history is not initialized");
    }
    while (request.ngram_indexed < ledger.size()) {
        request.ngram->append(ledger[request.ngram_indexed++]);
    }
    const auto history =
        std::span<const TokenId>(ledger).last(std::min(runtime::speculative::kNgramMatchHistoryTokens, ledger.size()));
    runtime::speculative::NgramProposer::Match match;
    if (request.ngram_snapshot && request.ngram_copy_source != 0 &&
        ledger.size() >= request.ngram_copy_ledger) {
        const auto offset = request.ngram_copy_offset + ledger.size() - request.ngram_copy_ledger;
        if (offset <= std::numeric_limits<std::uint32_t>::max()) {
            match = request.ngram_snapshot->continue_copy(request.ngram_copy_source,
                                                          static_cast<std::uint32_t>(offset),
                                                          history, maximum + 2U, ngram_min_match);
        }
    }
    if (match.tokens.size() < maximum + 2U) {
        match = request.ngram->propose(history, maximum + 2U, ngram_min_match);
        // Equal candidates keep the live source; a maximal match cannot be improved.
        if (request.ngram_snapshot &&
            !runtime::speculative::NgramProposer::maximal(match, history.size(), maximum + 2U)) {
            auto retained = request.ngram_snapshot->propose(history, maximum + 2U, ngram_min_match);
            if (retained.matched > match.matched ||
                (retained.matched == match.matched &&
                 retained.tokens.size() > match.tokens.size())) {
                match = std::move(retained);
            }
        }
    }
    if (!execution_schedule.fixed_speculation && !request.copy_cooldown.admits(rested, match, request.drafter_kept)) { match = {}; }
    match = runtime::speculative::NgramProposer::finish_round(std::move(match), maximum, neural_drafts, beside_drafter);
    // A cursor is only a candidate. Next round rechecks it against committed ledger
    // tokens, including correction/bonus/control tokens, before skipping lookup.
    request.ngram_copy_source = !match.tokens.empty() && match.archived ? match.source : 0;
    request.ngram_copy_offset = match.offset;
    request.ngram_copy_ledger = ledger.size();
    return match;
}

runtime::BatchedGeneratedRound ProgramImpl::decode_mtp_batch(
    std::span<const std::uint32_t> lanes, std::span<const runtime::RoundBudget> budgets,
    runtime::ExecutionTiming* failed_timing, runtime::TokenMaskProvider* masks) {
    nvtx::ScopedRange round_range(nvtx::Name::DecodeMtpRound, nvtx::Category::Mtp,
                                  static_cast<std::uint64_t>(lanes.size()));
    runtime::ExecutionTimingRecorder timing(runtime::ExecutionTimingPhase::Submit, failed_timing);
    if (speculative_backend != SpeculativeBackend::Mtp || !io.mtp_decode ||
        decoder->mtp_cache() == nullptr) {
        throw std::logic_error("MTP batch execution requires the MTP backend");
    }
    if (lanes.empty() || lanes.size() > max_concurrency || budgets.size() != lanes.size()) {
        throw std::invalid_argument("MTP batch membership is invalid");
    }

    const auto started   = Clock::now();
    const auto matches   = propose_ngram(lanes, budgets);
    const bool any_ngram = std::any_of(matches.begin(), matches.end(),
                                       [](const auto& match) { return !match.tokens.empty(); });
    std::uint32_t longest_copy = 0;
    for (const auto& match : matches) {
        longest_copy = std::max(longest_copy, static_cast<std::uint32_t>(match.tokens.size()));
    }
    // As for DFlash, a round with at least one copy proposal verifies at the narrowest n-gram
    // window that holds its longest copy and an all-neural round at the MTP window, each on the
    // frame viewed at that width. Without adaptive speculation the width is the configuration's:
    // every round verifies at the n-gram window when n-gram drafting is configured, else at the MTP
    // window, so a row's verification does not depend on the other rows' proposals. With
    // adaptive-mtp (only where speculation is adaptive) an all-neural round runs the draft length
    // the policy picks from the rows' learned acceptance (one common length for several rows). A
    // neural round proposes the next round's drafts at its own length, a copy round at the
    // configured MTP depth.
    const bool fixed_width        = execution_schedule.fixed_speculation;
    std::uint32_t neural_drafts   = neural_draft_window;
    // A tree round: an all-neural round without a constrained row (grammar masks follow one chain)
    // whose batch size the tree table gives a tree, or the controller's choice in automatic mode
    // (which planning leaves only beside a fixed draft length). It verifies each full-window row's
    // chain with side leaves (candidate_chain_tree) and runs instead of the draft-length policy.
    bool constrained = false;
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        constrained |= masks && masks->constrained(row);
    }
    const bool tree_eligible = mtp_tree_rounds && !fixed_width && !any_ngram && !constrained;
    // N-gram trees: as for DFlash, a copy round in which some row's copy sources continue differently
    // verifies at the n-gram tree width, that row its sources' tree and every other row its chain.
    std::array<runtime::speculative::NgramTree, kMaximumConcurrency> ngram_trees{};
    const bool ngram_tree_round = ngram_tree_nodes != 0 && any_ngram && !fixed_width && !constrained &&
                                  choose_ngram_trees(*this, lanes, budgets, matches, ngram_trees);
    std::uint32_t tree_nodes =
        tree_eligible && !tree_controller ? tree_widths.fixed[lanes.size() - 1U] : 0U;
    const bool policy_round = !fixed_width && execution_schedule.adaptive_mtp && mtp_draft_policy && !any_ngram &&
                              tree_nodes == 0U;
    if (mtp_draft_policy) {
        // The previous policy round's start-to-start cycle at its length teaches the round cost.
        const auto batch = static_cast<std::uint32_t>(lanes.size());
        if (mtp_cost_round.drafts != 0 && mtp_cost_round.batch == batch) {
            mtp_draft_policy->observe_cycle(mtp_cost_round.drafts, batch,
                                            std::chrono::duration<double>(started - mtp_cost_round.start).count());
        }
        mtp_cost_round = {.start = started, .drafts = 0, .batch = batch};
    }
    if (mtp_draft_log) {
        mtp_draft_log_cycle = mtp_draft_log_start == Clock::time_point{}
                                  ? 0.0
                                  : std::chrono::duration<double>(started - mtp_draft_log_start).count();
        mtp_draft_log_start = started;
    }
    if (mtp_confidence) {
        // The previous round's start-to-start cycle at its verified draft columns teaches the cost.
        const auto batch = static_cast<std::uint32_t>(lanes.size());
        if (mtp_confidence_round.batch == batch) {
            mtp_confidence->observe_round(batch, mtp_confidence_round.columns,
                                          std::chrono::duration<double>(started - mtp_confidence_round.start).count());
        }
        mtp_confidence_round = {.start = started, .batch = batch, .columns = 0};
    }
    if (policy_round) {
        if (lanes.size() == 1) {
            neural_drafts = mtp_draft_policy->choose(active_sequence(lanes.front()).mtp_draft);
        } else {
            std::array<const MtpAcceptanceEstimate*, kMaximumConcurrency> acceptance{};
            for (std::size_t row = 0; row < lanes.size(); ++row) {
                acceptance[row] = &active_sequence(lanes[row]).mtp_draft.acceptance;
            }
            neural_drafts = mtp_draft_policy->choose_batch(
                std::span<const MtpAcceptanceEstimate* const>(acceptance.data(), lanes.size()));
        }
        mtp_cost_round.drafts = neural_drafts;
    }
    std::uint32_t maximum_frontier    = 0;
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        const std::uint32_t lane = lanes[row];
        if (lane >= max_concurrency ||
            std::find(lanes.begin(), lanes.begin() + static_cast<std::ptrdiff_t>(row), lane) !=
                lanes.begin() + static_cast<std::ptrdiff_t>(row)) {
            throw std::invalid_argument("MTP batch contains an invalid or duplicate lane");
        }
        const SequenceState& sequence = active_sequence(lane);
        const RequestControl& request = requests[lane];
        if (request.lifecycle != Lifecycle::Active ||
            budgets[row].generated_tokens_remaining == 0 || !sequence.kv || !sequence.kv->backend ||
            text_kv_addresses->bound_row(sequence.kv->text) < 0 ||
            backend_kv_addresses->bound_row(*sequence.kv->backend) < 0 ||
            sequence.execution_frontier >= capacity ||
            sequence.mtp_kv_valid != sequence.execution_frontier ||
            sequence.ledger_frontier != sequence.execution_frontier + 1 ||
            sequence.ledger.size() != sequence.ledger_frontier ||
            sequence.ledger_splits.size() != sequence.ledger_frontier ||
            sequence.mtp_draft_count > neural_draft_window) {
            throw std::logic_error("MTP batch row is not decode-ready");
        }
        maximum_frontier = std::max(maximum_frontier, sequence.execution_frontier);
    }
    if (tree_eligible && tree_controller) {
        const std::uint32_t columns =
            tree_controller->choose(static_cast<std::uint32_t>(lanes.size()), maximum_frontier);
        tree_nodes = columns == neural_draft_window + 1U ? 0U : columns;
    }
    const bool tree_round = tree_nodes != 0U;

    // Each row's verified extent: its drafts (MTP's own or a copy) that the round, its output
    // budget and its context admit. A one-row round of the drafting package then keeps the prefix
    // before its first draft below --spec-min-p (mtp_min_p) and, with the calibrated extents, the
    // prefix of that its drafts' learned acceptance makes fastest. With the proposal chain
    // (adaptive-mtp) such a round runs the family of that width: its verify width follows its drafts,
    // and its proposal depth (the limit the chain's gates read) the draft-length policy's choice.
    // With offloaded experts every row's extent is the confidence policy's (columns past it are
    // masked padding).
    const bool one_row = lanes.size() == 1;
    const auto row_extent = [&](std::size_t row, std::uint32_t window) {
        const SequenceState& sequence     = active_sequence(lanes[row]);
        const std::uint32_t max_by_budget = budgets[row].generated_tokens_remaining > 1
                                                ? budgets[row].generated_tokens_remaining - 1
                                                : 0;
        const bool row_ngram = !matches[row].tokens.empty();
        // An n-gram tree row verifies every column of its tree (ngram_tree_limits bound it).
        if (ngram_trees[row].tree()) { return ngram_trees[row].columns - 1U; }
        std::uint32_t extent = std::min({row_ngram ? static_cast<std::uint32_t>(matches[row].tokens.size())
                                                   : sequence.mtp_draft_count,
                                         window, max_by_budget, capacity - sequence.execution_frontier - 1});
        if (row_ngram || extent == 0) { return extent; }
        const std::span<const float> q(sequence.mtp_draft_probabilities.data(), extent);
        if (one_row && execution_schedule.mtp_min_p > 0.0) {
            for (std::uint32_t j = 0; j < extent; ++j) {
                // The device gate's comparison (launch_graph_gate): a float widened to binary64.
                if (static_cast<double>(q[j]) < execution_schedule.mtp_min_p) {
                    extent = j;
                    break;
                }
            }
        }
        if (mtp_confidence && extent > 0 && (offload || (one_row && execution_schedule.mtp_calibrated_extent))) {
            extent = mtp_confidence->extent(q.first(extent), extent, static_cast<std::uint32_t>(lanes.size()));
        }
        return extent;
    };
    const bool chained =
        one_row && !any_ngram && !fixed_width && !tree_round && execution_schedule.mtp_proposal_chain;
    const std::uint32_t chained_extent = chained ? row_extent(0, neural_draft_window) : 0U;
    SpeculativeRoundFamily& family =
        fixed_width ? (ngram_draft_window != 0
                           ? round_family(SpeculativeRoundKind::Ngram, ngram_draft_window)
                           : round_family(SpeculativeRoundKind::Neural, neural_draft_window))
        : ngram_tree_round ? round_family(SpeculativeRoundKind::NgramTree, ngram_tree_nodes - 1U)
        : any_ngram  ? round_family(SpeculativeRoundKind::Ngram, longest_copy)
        : tree_round ? round_family(SpeculativeRoundKind::Tree, tree_nodes - 1U)
        : chained    ? round_family(SpeculativeRoundKind::Neural, std::max(chained_extent, 1U))
                     : round_family(SpeculativeRoundKind::Neural, neural_drafts);
    if (chained != mtp_chained_round(family.shape, static_cast<std::uint32_t>(lanes.size()),
                                     execution_schedule.mtp_proposal_chain)) {
        throw std::logic_error("an MTP round's proposal chain does not match its captured family");
    }
    const std::uint32_t verify_drafts = family.shape.verify_drafts;
    if (ngram_tree_round && verify_drafts + 1U != ngram_tree_nodes) {
        throw std::logic_error("the n-gram tree round has no family of its width");
    }
    const std::uint32_t mtp_ar_depth =
        mtp_proposal_drafts(family.shape, neural_draft_window, static_cast<std::uint32_t>(lanes.size()),
                            execution_schedule.mtp_proposal_chain);
    // The most drafts the round proposes: a chained round's draft-length choice, else every step.
    const std::uint32_t proposal_limit = chained ? std::min(neural_drafts, mtp_ar_depth) : mtp_ar_depth;
    const std::uint32_t width          = verify_drafts + 1;

    try {
        std::optional<nvtx::ScopedRange> submit_range;
        submit_range.emplace(nvtx::Name::DecodeMtpSubmit, nvtx::Category::Mtp,
                             static_cast<std::uint64_t>(lanes.size()));
        DecodeGraphExecutable* forward                   = nullptr;
        DecodeGraphExecutable* finish                    = nullptr;
        execution::MtpCausalAttentionEnvelopes envelopes = mtp_causal_attention_envelopes(
            maximum_frontier, verify_drafts, capacity, mtp_ar_depth);
        if (round_graphs()) {
            const auto batch = static_cast<std::uint32_t>(lanes.size());
            auto& profile    = family.forward.select(batch, maximum_frontier);
            forward          = &family.forward.install(profile);
            finish = &family.finish.install(family.finish.select(batch, maximum_frontier));
            envelopes = mtp_causal_attention_envelopes(profile.max_execution_frontier, verify_drafts,
                                                       capacity, mtp_ar_depth);
        }

        for (std::size_t row = 0; row < lanes.size(); ++row) {
            SequenceState& sequence           = active_sequence(lanes[row]);
            const RequestControl& request     = requests[lanes[row]];
            const std::uint32_t frontier      = sequence.execution_frontier;
            const bool row_ngram              = !matches[row].tokens.empty();
            // A chained round verifies its family's width, which its extent chose. In a tree round
            // a row whose chain is the whole window (MTP drafts with their sparse proposals) and
            // whose context holds the tree verifies the tree (extent W-1, the device adds each
            // column's depth to the anchor's RoPE position); any other row, a constrained one included, its chain.
            const std::uint32_t chain_extent =
                chained ? chained_extent : row_extent(row, tree_round ? neural_draft_window : verify_drafts);
            const bool tree_row = tree_round && chain_extent == neural_draft_window && constraint_plan(lanes[row]) == nullptr &&
                                  sequence.mtp_draft_proposals && capacity - frontier - 1U >= verify_drafts;
            const std::uint32_t extent = tree_row ? verify_drafts : chain_extent;
            const runtime::speculative::NgramTree& ngram     = ngram_trees[row];
            if (mtp_confidence) { mtp_confidence_round.columns += extent; }
            mtp_host_ingress->anchors[row]        = sequence.ledger.back();
            mtp_host_ingress->base_frontiers[row] = checked_i32(frontier, "MTP batch frontier");
            mtp_host_ingress->remaining_budgets[row] =
                checked_i32(budgets[row].generated_tokens_remaining, "MTP batch remaining budget");
            mtp_host_ingress->current_extents[row]      = static_cast<std::int32_t>(extent);
            mtp_host_ingress->target_valid_columns[row] = static_cast<std::int32_t>(extent + 1);
            for (std::uint32_t j = 0; j < verify_drafts; ++j) {
                mtp_host_ingress->current_drafts[row * verify_drafts + j] =
                    ngram.tree()       ? (j < ngram.drafts.size() ? ngram.drafts[j] : sequence.ledger.back())
                    : j < chain_extent ? (row_ngram ? matches[row].tokens[j] : sequence.mtp_drafts[j])
                                       : sequence.ledger.back();
            }
            if (ngram_tree_round) {
                // The row's tree row and masks, and each column's law: a tree's parents' laws, a chain's
                // drafts' own (an MTP draft's sampled proposal, else the one-hot law of a deterministic draft).
                const ops::SpeculativeTreeRow tree = ngram.tree() ? ngram.row : runtime::speculative::ngram_chain_row(extent);
                mtp_host_ingress->ngram_tree_rows[row] = tree;
                runtime::speculative::write_ngram_tree_masks(tree, width,
                                       std::span<std::uint32_t>(mtp_host_ingress->ngram_tree_masks)
                                           .subspan(row * width, width));
                for (std::uint32_t j = 0; j < verify_drafts; ++j) {
                    const std::size_t base = (row * verify_drafts + j) * kMtpSparseSlots;
                    const auto ids = std::span<TokenId>(mtp_host_ingress->ngram_tree_candidates).subspan(base, kMtpSparseSlots);
                    const auto q   = std::span<float>(mtp_host_ingress->ngram_tree_q).subspan(base, kMtpSparseSlots);
                    if (ngram.tree() && j < ngram.drafts.size()) {
                        std::copy_n(ngram.candidate_ids.begin() + static_cast<std::ptrdiff_t>(j * kMtpSparseSlots),
                                    kMtpSparseSlots, ids.begin());
                        std::copy_n(ngram.proposal_q.begin() + static_cast<std::ptrdiff_t>(j * kMtpSparseSlots),
                                    kMtpSparseSlots, q.begin());
                    } else if (!row_ngram && j < chain_extent && sequence.mtp_draft_proposals &&
                               execution_schedule.sampled_mtp_drafts) {
                        std::copy_n(sequence.mtp_draft_candidates[j].begin(), kMtpSparseSlots, ids.begin());
                        std::copy_n(sequence.mtp_draft_q[j].begin(), kMtpSparseSlots, q.begin());
                    } else {
                        one_hot_proposal(mtp_host_ingress->current_drafts[row * verify_drafts + j], ids, q);
                    }
                }
            }
            for (std::uint32_t j = 0; j < width; ++j) {
                const std::uint32_t position = frontier + ((tree_row || ngram.tree()) ? 0U : std::min(j, extent));
                mtp_host_ingress->target_rope_positions[row * width + j] =
                    checked_i32(position, "MTP batch RoPE position") + sequence.rope_delta;
            }
            mtp_host_ingress->text_kv_table_rows[row] =
                text_kv_addresses->bound_row(sequence.kv->text);
            mtp_host_ingress->mtp_kv_table_rows[row] =
                backend_kv_addresses->bound_row(*sequence.kv->backend);
            const StateImageSelectors selectors            = state_selectors(sequence);
            mtp_host_ingress->state_source_slots[row]      = selectors.source;
            mtp_host_ingress->state_destination_slots[row] = selectors.destination;
            mtp_host_ingress->rope_deltas[row]             = sequence.rope_delta;
            mtp_host_ingress->sampling[row]                = request.sampling_host;
            mtp_host_ingress->sampling[row].mask           = bind_grammar_mask(masks, row);
            bind_reasoning_ban(masks, row, mtp_host_ingress->sampling[row]);
            mtp_host_ingress->proposal_limits[row]         = static_cast<std::int32_t>(proposal_limit);
            if (execution_schedule.sampled_mtp_drafts && !ngram_tree_round) {
                // Each verified draft's sparse proposal: a sampled draft's own, one-hot at an argmax
                // draft (the prompt's) or a padding column. A tree round's planes hold its chain
                // (the window) with each draft's ranking scores; the tree builder writes its columns'.
                // (An n-gram tree round's laws are in its own planes above.)
                const std::uint32_t sparse = tree_round ? neural_draft_window : verify_drafts;
                for (std::uint32_t j = 0; j < sparse; ++j) {
                    const std::size_t base = (row * sparse + j) * kMtpSparseSlots;
                    const bool proposed    = j < chain_extent && sequence.mtp_draft_proposals;
                    if (proposed) {
                        std::copy_n(sequence.mtp_draft_candidates[j].begin(), kMtpSparseSlots,
                                    mtp_host_ingress->current_candidates.begin() + static_cast<std::ptrdiff_t>(base));
                        std::copy_n(sequence.mtp_draft_q[j].begin(), kMtpSparseSlots,
                                    mtp_host_ingress->current_q.begin() + static_cast<std::ptrdiff_t>(base));
                    } else {
                        one_hot_proposal(mtp_host_ingress->current_drafts[row * verify_drafts + j],
                                         std::span<TokenId>(mtp_host_ingress->current_candidates).subspan(base, kMtpSparseSlots),
                                         std::span<float>(mtp_host_ingress->current_q).subspan(base, kMtpSparseSlots));
                    }
                    if (tree_round) {
                        const std::size_t at = (row * sparse + j) * kMtpSampledDraftRanks;
                        for (std::int32_t rank = 0; rank < kMtpSampledDraftRanks; ++rank) {
                            mtp_host_ingress->current_scores[at + static_cast<std::size_t>(rank)] =
                                proposed ? sequence.mtp_draft_scores[j][static_cast<std::size_t>(rank)]
                                         : (rank == 0 ? 0.0F : -std::numeric_limits<float>::infinity());
                        }
                    }
                }
            }
            ensure_sequence_kv_mapped(sequence, frontier + extent + 1,
                                      std::min(capacity, frontier + extent + mtp_ar_depth));
        }

        const std::array<ConstraintRow, kMaximumConcurrency> constraint_rows =
            stage_round_constraints(*this, lanes, width);

        execution::MtpBatchContext schedule_state{
            {device, parameters, work, *state_images, round_replay_records(verify_drafts),
             io, prefill_hidden, prefill_chunk, proposal_head, execution_schedule},
            decoder->text_kv,
            *decoder->mtp_cache(),
            *io.mtp_decode,
            *mtp_host_ingress,
            *mtp_host_egress,
            state_images->continuation_hidden_store()};
        schedule_state.neural_proposal_drafts = mtp_ar_depth;
        schedule_state.proposal_chain         = chained;
        schedule_state.tree                   = tree_round;
        schedule_state.chain_drafts           = neural_draft_window;
        schedule_state.tree_paths             = draft_tree_paths;
        schedule_state.tree_proposals         = mtp_tree_rounds;
        schedule_state.ngram_tree             = ngram_tree_round;
        mark_workspace_usage(workspace_plan.mtp_round);
        const auto batch = static_cast<std::int32_t>(lanes.size());
        if (offload) { offload->begin_round(device.stream); }
        execution::mtp_decode_batch(schedule_state, batch, verify_drafts, envelopes, forward,
                                    execution::SpeculativePhase::Forward);
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            // The verified drafts are this round's ingress: MTP's own or an ngram copy.
            const auto extent = static_cast<std::size_t>(mtp_host_ingress->current_extents[row]);
            (void)fill_grammar_mask(
                masks, row, {&mtp_host_ingress->current_drafts[row * verify_drafts], extent});
        }
        execution::mtp_decode_batch(schedule_state, batch, verify_drafts, envelopes, finish,
                                    execution::SpeculativePhase::Finish);
        if (offload) { offload->enqueue_routes(device.stream, batch * static_cast<std::int32_t>(width)); }
        submit_range.reset();
        wait_for_round(*this, timing, nvtx::Name::DecodeMtpWait, lanes.size());
        // Offloaded experts: the committed columns of each row are the round's uses; in an n-gram tree
        // round a row's every verified column (its accepted path is not a prefix of the round's columns).
        if (offload) {
            end_offloaded_round(lanes, width,
                                std::span<const std::int32_t>(mtp_host_egress->licensed_counts.data(), lanes.size()),
                                ngram_tree_round ? std::span<const std::int32_t>(
                                                       mtp_host_ingress->target_valid_columns.data(), lanes.size())
                                                 : std::span<const std::int32_t>{});
        }

        const double seconds = std::chrono::duration<double>(Clock::now() - started).count();
        const double share   = seconds / static_cast<double>(lanes.size());
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            SequenceState& sequence       = active_sequence(lanes[row]);
            RequestControl& request       = requests[lanes[row]];
            const std::uint32_t base_E    = sequence.execution_frontier;
            const std::uint32_t base_S    = sequence.ledger_frontier;
            const std::int32_t count_i    = mtp_host_egress->licensed_counts[row];
            const std::int32_t accepted_i = mtp_host_egress->accepted_drafts[row];
            const std::int32_t next_i     = mtp_host_egress->next_extents[row];
            if (count_i <= 0 || count_i > static_cast<std::int32_t>(width) || accepted_i < 0 ||
                accepted_i + 1 != count_i || next_i < 0 ||
                next_i > static_cast<std::int32_t>(mtp_ar_depth) ||
                static_cast<std::uint32_t>(count_i) > budgets[row].generated_tokens_remaining ||
                static_cast<std::uint64_t>(base_E) + static_cast<std::uint32_t>(count_i) >
                    capacity) {
                throw std::runtime_error("MTP batch returned invalid row metadata");
            }
            const std::span<const TokenId> row_tokens(mtp_host_egress->licensed_tokens.data() +
                                                          row * width,
                                                      static_cast<std::size_t>(count_i));
            validate_licensed_tokens(row_tokens);
            if (const ConstraintRow& constrained = constraint_rows[row];
                constrained.plan != nullptr) {
                request.constraint_round = read_constraint_draws(
                    *constrained.plan, constrained.first_step, row * width, row_tokens);
            }
            const std::uint32_t pcur =
                static_cast<std::uint32_t>(mtp_host_ingress->current_extents[row]);
            if (count_speculative_round(request.speculative_stats, pcur, accepted_i, !matches[row].tokens.empty())) {
                std::vector<std::uint64_t>& by_length =
                    request.speculative_stats.rounds_by_draft_length;
                if (family.shape.kind == SpeculativeRoundKind::Neural &&
                    verify_drafts <= by_length.size()) {
                    by_length[verify_drafts - 1U] += 1;
                }
                // The row verified MTP drafts (its own, also in a copy round): learn from them (a
                // tree row's chain is the window).
                if (mtp_draft_policy && matches[row].tokens.empty()) {
                    sequence.mtp_draft.acceptance.observe(std::min(pcur, neural_draft_window),
                                                          static_cast<std::uint32_t>(accepted_i));
                }
                if (tree_round && pcur == verify_drafts) {
                    count_tree_row(request.speculative_stats, tree_controller,
                                   mtp_host_egress->accepted_path.data() + row * width,
                                   mtp_host_egress->accepted_branch[row], accepted_i, width,
                                   "MTP batch returned invalid row metadata");
                }
                // The verified drafts' probabilities (still this round's: the commit follows).
                if (mtp_confidence && matches[row].tokens.empty()) {
                    mtp_confidence->observe(
                        std::span<const float>(sequence.mtp_draft_probabilities.data(), pcur), pcur,
                        static_cast<std::uint32_t>(accepted_i));
                }
            }
            // TEMPORARY (INFERNIX_TMP_QWEN35_MTP_DRAFT_LOG): the row's MTP drafts as the round
            // found them, for the offline replay of the cut: each held draft's probability, how many
            // the round verified and accepted, its family, proposal limit and start-to-start cycle.
            if (mtp_draft_log && matches[row].tokens.empty() && sequence.mtp_draft_count != 0) {
                *mtp_draft_log << "mtp," << lanes.size() << ',' << lanes[row] << ',' << verify_drafts << ','
                               << proposal_limit << ',' << mtp_draft_log_cycle << ',' << sequence.mtp_draft_count
                               << ',' << pcur << ',' << accepted_i;
                for (std::uint32_t j = 0; j < sequence.mtp_draft_count; ++j) {
                    *mtp_draft_log << ',' << sequence.mtp_draft_probabilities[j];
                }
                *mtp_draft_log << '\n';
            }
            if (ngram_trees[row].tree()) {
                record_ngram_tree_row(request, mtp_host_egress->accepted_branch[row], accepted_i,
                                      static_cast<std::uint32_t>(ngram_trees[row].row.main_depth),
                                      static_cast<std::uint32_t>(matches[row].tokens.size()));
            }
            count_ngram_round(request.speculative_stats, matches[row], pcur, accepted_i);
            judge_round(request, matches[row], pcur, accepted_i);
            pend_speculative_round(request, base_E, base_S, count_i, verify_drafts, tree_round || ngram_tree_round,
                                   seconds, share);
        }
        // Automatic trees time every all-neural round at its width: a tree, or the window's chain.
        if (tree_controller && !any_ngram && (tree_round || width == neural_draft_window + 1U)) {
            tree_controller->observe_round(static_cast<std::uint32_t>(lanes.size()), maximum_frontier, width,
                                           seconds);
        }
        return runtime::BatchedGeneratedRound{
            .tokens     = std::span<const TokenId>(mtp_host_egress->licensed_tokens.data(),
                                                   lanes.size() * width),
            .row_counts = std::span<const std::int32_t>(mtp_host_egress->licensed_counts.data(),
                                                        lanes.size()),
            .row_stride = width,
            .timing     = timing.finish(),
        };
    } catch (...) {
        abandon_round(*this, timing, nvtx::Name::DecodeMtpWait, lanes);
        throw;
    }
}

runtime::BatchedGeneratedRound ProgramImpl::decode_dflash_batch(
    std::span<const std::uint32_t> lanes, std::span<const runtime::RoundBudget> budgets,
    runtime::ExecutionTiming* failed_timing, runtime::TokenMaskProvider* masks) {
    nvtx::ScopedRange round_range(nvtx::Name::DecodeDFlashRound, nvtx::Category::DFlash,
                                  static_cast<std::uint64_t>(lanes.size()));
    runtime::ExecutionTimingRecorder timing(runtime::ExecutionTimingPhase::Submit, failed_timing);
    if (!is_masked_draft_backend(speculative_backend) || !io.dflash_decode || !dflash) {
        throw std::logic_error("DFlash batch execution requires the DFlash backend");
    }
    if (lanes.empty() || lanes.size() > max_concurrency || budgets.size() != lanes.size()) {
        throw std::invalid_argument("DFlash batch membership is invalid");
    }

    const auto started         = Clock::now();
    const auto matches         = propose_ngram(lanes, budgets);
    bool any_ngram             = false;
    std::uint32_t longest_copy = 0;
    for (const auto& row_match : matches) {
        any_ngram    = any_ngram || !row_match.tokens.empty();
        longest_copy = std::max(longest_copy, static_cast<std::uint32_t>(row_match.tokens.size()));
    }
    std::uint32_t maximum_frontier = 0;
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        const std::uint32_t lane = lanes[row];
        if (lane >= max_concurrency ||
            std::find(lanes.begin(), lanes.begin() + static_cast<std::ptrdiff_t>(row), lane) !=
                lanes.begin() + static_cast<std::ptrdiff_t>(row)) {
            throw std::invalid_argument("DFlash batch contains an invalid or duplicate lane");
        }
        const SequenceState& sequence = active_sequence(lane);
        const RequestControl& request = requests[lane];
        if (request.lifecycle != Lifecycle::Active ||
            budgets[row].generated_tokens_remaining == 0 || !sequence.kv ||
            text_kv_addresses->bound_row(sequence.kv->text) < 0 ||
            (backend_kv_cache() && (!sequence.kv->backend ||
                                    backend_kv_addresses->bound_row(*sequence.kv->backend) < 0)) ||
            sequence.execution_frontier >= capacity ||
            sequence.text_kv_valid != sequence.execution_frontier ||
            sequence.dflash_context_frontier > sequence.execution_frontier ||
            sequence.execution_frontier - sequence.dflash_context_frontier > draft_window + 1U ||
            sequence.ledger_frontier != sequence.execution_frontier + 1 ||
            sequence.ledger.size() != sequence.ledger_frontier ||
            sequence.ledger_splits.size() != sequence.ledger_frontier) {
            throw std::logic_error("DFlash batch row is not decode-ready");
        }
        maximum_frontier = std::max(maximum_frontier, sequence.execution_frontier);
    }
    // Every round verifies at its family's own window, on the frame viewed at that width for any
    // batch size. A round with at least one copy proposal replays the narrowest ngram family that
    // holds its longest copy; an all-neural round replays the tree family its batch size selects,
    // or else the neural family (both run the drafter). In a batch>1 ngram round the drafter also
    // runs and the per-row copy payload overlays it on the device, so a row without a copy keeps
    // its neural proposal (extent neural_draft_window) instead of decoding one token. A tree round
    // verifies a draft tree for every row whose whole main chain fits (extent K and room for every
    // column); other rows verify their chain prefix. Automatic mode lets the controller pick the
    // width of every all-neural round from its batch size and longest context. Grammar masks
    // follow one proposal chain, so a round with a constrained row verifies the chain.
    bool constrained = false;
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        grammar_dead_positions[row] = 0;
        constrained |= masks && masks->constrained(row);
    }
    const auto batch_rows    = static_cast<std::uint32_t>(lanes.size());
    // Without adaptive speculation every round verifies the configuration's chain at a fixed width
    // (the n-gram window when n-gram drafting is configured, else the drafter's), and the drafter
    // runs for every row: no tree tables or controller, and nothing taken from the other rows.
    const bool fixed_width   = execution_schedule.fixed_speculation;
    // N-gram trees: a copy round in which some row's copy sources continue differently within the
    // tree's depth verifies at the n-gram tree width, that row its sources' tree and every other row its
    // chain (a copy within the width, or the neural proposal). Grammar masks follow one chain.
    std::array<runtime::speculative::NgramTree, kMaximumConcurrency> ngram_trees{};
    const bool ngram_tree_round = ngram_tree_nodes != 0 && any_ngram && !fixed_width && !constrained &&
                                  choose_ngram_trees(*this, lanes, budgets, matches, ngram_trees);
    // (Choosing an automatic round's width after its proposal, from its own draft probabilities,
    // measured flat: 27B DFlash2 1.0002x; removed 2026-10-28.)
    std::uint32_t tree_nodes = 0;
    if (fixed_width) {
        tree_nodes = 0;
    } else if (!any_ngram && !constrained && tree_controller) {
        const std::uint32_t columns = tree_controller->choose(batch_rows, maximum_frontier);
        tree_nodes                  = columns == neural_draft_window + 1U ? 0U : columns;
    } else if (!any_ngram && !constrained && tree_widths.free_chain) {
        tree_nodes = tree_widths.free_columns(batch_rows, maximum_frontier);
    } else if (!any_ngram && !constrained) {
        tree_nodes = tree_widths.fixed[batch_rows - 1U];
    }
    const bool tree_round = tree_nodes != 0U;
    // adaptive-dflash: an all-neural chain round proposes the whole block, then verifies the width
    // the policy picks from its drafts' probabilities; its family is chosen after the proposal.
    // With a batch length, a chain round of several rows (neural or copy) instead drafts that
    // length in one plain graph, and only rounds of one row are block rounds.
    const bool plain_batch = dflash_batch_drafts != 0 && !fixed_width && batch_rows > 1U && !tree_round;
    const bool block_round =
        dflash_width_policy.has_value() && !fixed_width && !any_ngram && !tree_round && !plain_batch;
    // The drafts the drafter proposes for a row that runs it this round.
    const bool batch_tree               = tree_round && tree_widths.free_chain && batch_rows > tree_widths.automatic_max_batch;
    const std::uint32_t proposal_drafts = plain_batch || batch_tree ? dflash_batch_drafts : neural_draft_window;
    SpeculativeRoundFamily* family = nullptr;
    if (fixed_width) {
        family = &(ngram_draft_window != 0
                       ? round_family(SpeculativeRoundKind::Ngram, ngram_draft_window)
                       : round_family(SpeculativeRoundKind::Neural, neural_draft_window));
    } else if (ngram_tree_round) {
        family = &round_family(SpeculativeRoundKind::NgramTree, ngram_tree_nodes - 1U);
        if (family->shape.verify_drafts + 1U != ngram_tree_nodes) {
            throw std::logic_error("the n-gram tree round has no family of its width");
        }
    } else if (any_ngram) {
        // Rows of a batch without a copy keep their neural proposal, which the family must hold.
        family = &round_family(SpeculativeRoundKind::Ngram,
                               batch_rows > 1U ? std::max(longest_copy, proposal_drafts) : longest_copy);
    } else if (tree_round) {
        family = &round_family(SpeculativeRoundKind::Tree, tree_nodes - 1U);
    } else if (!block_round) {
        family = &round_family(SpeculativeRoundKind::Neural, proposal_drafts);
        if (plain_batch && (family->shape.verify_drafts != proposal_drafts || !family->shape.batch_only)) {
            throw std::logic_error("adaptive DFlash batch length has no plain family");
        }
    }
    // A block round's controls are written first for its proposal (the whole block), then again
    // for the width it verifies.
    std::uint32_t verify_drafts = family != nullptr ? family->shape.verify_drafts : neural_draft_window;
    const bool drafter_runs     = fixed_width || !any_ngram || lanes.size() > 1;
    // DFlash2 and DSpine draft their whole block and publish probabilities (DFlash: log-probabilities).
    const bool dflash2_backend        = is_sparse_draft_backend(speculative_backend);
    qwen3_5::DFlashDecodeState& frame = *io.dflash_decode;
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        dflash_host_ingress->copy_rows[row] = any_ngram && !matches[row].tokens.empty() ? 1 : 0;
    }
    for (std::size_t row = 0; any_ngram && row < lanes.size(); ++row) {
        const runtime::speculative::NgramTree& tree = ngram_trees[row];
        if (tree.tree()) {
            // A tree row's columns 1..nodes-1: their drafts and their parents' laws.
            constexpr std::uint32_t slots = ops::kSparseSpeculativeCandidates;
            for (std::uint32_t step = 0; step < verify_drafts; ++step) {
                const bool live = step < tree.drafts.size();
                dflash_host_ingress->ngram_tokens[row * verify_drafts + step] = live ? tree.drafts[step] : 0;
                for (std::uint32_t slot = 0; slot < slots; ++slot) {
                    const auto cand = (row * verify_drafts + step) * slots + slot;
                    dflash_host_ingress->ngram_candidates[cand] =
                        live ? tree.candidate_ids[step * slots + slot] : static_cast<TokenId>(slot);
                    dflash_host_ingress->ngram_q[cand] = live ? tree.proposal_q[step * slots + slot]
                                                              : (slot == 0 ? 1.0F : 0.0F);
                }
            }
            continue;
        }
        const std::uint32_t row_extent = static_cast<std::uint32_t>(matches[row].tokens.size());
        for (std::uint32_t step = 0; step < verify_drafts; ++step) {
            const auto token = step < row_extent ? matches[row].tokens[step] : 0;
            dflash_host_ingress->ngram_tokens[row * verify_drafts + step] = token;
            for (std::uint32_t slot = 0; slot < ops::kSparseSpeculativeCandidates; ++slot) {
                const auto cand = row * verify_drafts * ops::kSparseSpeculativeCandidates +
                                  step * ops::kSparseSpeculativeCandidates + slot;
                dflash_host_ingress->ngram_candidates[cand] =
                    (token + static_cast<TokenId>(slot)) %
                    parameters.model.resources().public_token_count;
                dflash_host_ingress->ngram_q[cand] = slot == 0 ? 1.0F : 0.0F;
            }
        }
    }
    std::uint32_t width   = verify_drafts + 1U;
    const auto row_extent = [&](std::size_t row, std::uint32_t frontier) {
        const std::uint32_t max_by_budget = budgets[row].generated_tokens_remaining > 1
                                                ? budgets[row].generated_tokens_remaining - 1U
                                                : 0U;
        const bool row_copy               = any_ngram && !matches[row].tokens.empty();
        // An n-gram tree row verifies every column of its tree (ngram_tree_limits bound it).
        if (ngram_trees[row].tree()) { return ngram_trees[row].columns - 1U; }
        const std::uint32_t extent =
            std::min({row_copy ? static_cast<std::uint32_t>(matches[row].tokens.size())
                               : (drafter_runs ? proposal_drafts : 0U),
                      max_by_budget, capacity - frontier - 1U, verify_drafts});
        // A constrained row verifies its chain: the constraint names one step per chain column. An extent of verify_drafts names a tree
        // (here and on the device), and a free tree is no longer than the block, so such a row leaves its last draft out.
        if (tree_round && constraint_plan(lanes[row]) != nullptr) { return std::min(extent, verify_drafts - 1U); }
        // (A tree narrower than the block, a free one, is at most verify_drafts deep.)
        if (tree_round && extent == std::min(neural_draft_window, verify_drafts) && capacity - frontier - 1U >= verify_drafts) {
            return verify_drafts;
        }
        return extent;
    };
    // Verification attention partitions each row by its full window, so the envelope covers the
    // window rather than the drafts a row actually carries.
    const auto target_envelope_for = [&](std::uint32_t max_execution_frontier) {
        return ops::CausalAttentionExecutionEnvelope{
            1, static_cast<std::uint32_t>(std::min<std::uint64_t>(
                   capacity, static_cast<std::uint64_t>(max_execution_frontier) + width))};
    };

    try {
        std::optional<nvtx::ScopedRange> submit_range;
        submit_range.emplace(nvtx::Name::DecodeDFlashSubmit, nvtx::Category::DFlash,
                             static_cast<std::uint64_t>(lanes.size()));
        DecodeGraphExecutable* forward       = nullptr;
        DecodeGraphExecutable* finish        = nullptr;
        DecodeGraphExecutable* propose       = nullptr;
        const bool invariant_drafts          = execution_schedule.rows_draft_alone();
        execution::DFlashEnvelopes envelopes =
            dflash_envelopes(0, maximum_frontier, invariant_drafts, capacity);
        auto target_envelope                 = target_envelope_for(maximum_frontier);
        const auto batch_rows_u              = static_cast<std::uint32_t>(lanes.size());
        // The round family's graphs; a block round's drafter envelopes are its proposal graph's.
        const auto install_family = [&] {
            if (!round_graphs()) { return; }
            auto& profile = family->forward.select(batch_rows_u, maximum_frontier);
            forward       = &family->forward.install(profile);
            finish = &family->finish.install(family->finish.select(batch_rows_u, maximum_frontier));
            if (!block_round) {
                envelopes = dflash_envelopes(profile.min_execution_frontier,
                                             profile.max_execution_frontier, invariant_drafts, capacity);
            }
            target_envelope = target_envelope_for(profile.max_execution_frontier);
        };
        if (!block_round) {
            install_family();
        } else if (round_graphs()) {
            auto& profile = dflash_propose_graphs.select(batch_rows_u, maximum_frontier);
            propose       = &dflash_propose_graphs.install(profile);
            envelopes = dflash_envelopes(profile.min_execution_frontier, profile.max_execution_frontier,
                                         invariant_drafts, capacity);
        }
        // The controls of a row's verification at the round's width.
        const auto write_verify_controls = [&](std::size_t row, std::uint32_t frontier,
                                               std::uint32_t extent, bool tree_row,
                                               std::int32_t rope_delta) {
            dflash_host_ingress->proposal_extents[row]     = static_cast<std::int32_t>(extent);
            dflash_host_ingress->target_valid_columns[row] = static_cast<std::int32_t>(extent + 1U);
            for (std::uint32_t column = 0; column < width; ++column) {
                // A tree row's columns take the anchor's position plus their depth, which the
                // device adds once the round's tree is built.
                const std::uint32_t position = frontier + (tree_row ? 0U : std::min(column, extent));
                dflash_host_ingress->target_rope_positions[row * width + column] =
                    checked_i32(position, "DFlash target RoPE position") + rope_delta;
            }
        };
        std::array<std::uint32_t, kMaximumConcurrency> limits{};

        for (std::size_t row = 0; row < lanes.size(); ++row) {
            SequenceState& sequence           = active_sequence(lanes[row]);
            const RequestControl& request     = requests[lanes[row]];
            const std::uint32_t frontier      = sequence.execution_frontier;
            const std::uint32_t extent        = row_extent(row, frontier);
            const bool tree_row = (tree_round && extent == verify_drafts) || ngram_trees[row].tree();
            if (ngram_tree_round) {
                const ops::SpeculativeTreeRow tree =
                    ngram_trees[row].tree() ? ngram_trees[row].row : runtime::speculative::ngram_chain_row(extent);
                dflash_host_ingress->ngram_tree_rows[row] = tree;
                runtime::speculative::write_ngram_tree_masks(tree, width,
                                 std::span<std::uint32_t>(dflash_host_ingress->ngram_tree_masks)
                                     .subspan(row * width, width));
            }
            dflash_host_ingress->anchors[row] = sequence.ledger.back();
            dflash_host_ingress->execution_frontiers[row] =
                checked_i32(frontier, "DFlash batch frontier");
            dflash_host_ingress->context_frontiers[row] =
                checked_i32(sequence.dflash_context_frontier, "DFlash context frontier");
            // DFlash2 drafts its whole block, as does a block round; DFlash drafts the columns the
            // row verifies.
            dflash_host_ingress->proposal_valid_columns[row] = static_cast<std::int32_t>(
                (dflash2_backend || block_round ? proposal_drafts
                                                : std::min(extent, proposal_drafts)) +
                1U);
            limits[row] = extent;
            write_verify_controls(row, frontier, extent, tree_row, sequence.rope_delta);
            dflash_host_ingress->text_kv_table_rows[row] =
                text_kv_addresses->bound_row(sequence.kv->text);
            dflash_host_ingress->dflash_kv_table_rows[row] =
                sequence.kv->backend ? backend_kv_addresses->bound_row(*sequence.kv->backend) : 0;
            dflash_host_ingress->active_lanes[row]       = static_cast<std::int32_t>(sequence.lane);
            const StateImageSelectors selectors          = state_selectors(sequence);
            dflash_host_ingress->state_source_slots[row] = selectors.source;
            dflash_host_ingress->state_destination_slots[row] = selectors.destination;
            dflash_host_ingress->sampling[row]                = request.sampling_host;
            dflash_host_ingress->sampling[row].mask           = bind_grammar_mask(masks, row);
            bind_reasoning_ban(masks, row, dflash_host_ingress->sampling[row]);
            ensure_sequence_kv_mapped(sequence, frontier + extent + 1U,
                                      backend_kv_cache() ? frontier : 0U);
        }

        const auto round_state = [&](std::uint32_t drafts) {
            execution::DFlashBatchContext state{
                {device, parameters, work, *state_images, round_replay_records(drafts), io,
                 prefill_hidden, prefill_chunk, proposal_head, execution_schedule},
                decoder->text_kv,
                *dflash,
                frame,
                *dflash_host_ingress,
                *dflash_host_egress,
                state_images->continuation_hidden_store(),
                dflash_draft_handoff->tokens(),
                dflash_draft_handoff->ready};
            state.host_confidence        = dflash_draft_handoff->confidence();
            state.ngram                  = any_ngram || (fixed_width && ngram_draft_window != 0);
            state.drafter_always         = fixed_width;
            state.neural_proposal_drafts = proposal_drafts;
            state.tree                   = tree_round;
            state.tree_paths             = draft_tree_paths;
            state.tree_free              = tree_widths.free_chain;
            state.ngram_tree             = ngram_tree_round;
            return state;
        };
        mark_workspace_usage(workspace_plan.dflash_round);
        const auto batch = static_cast<std::int32_t>(lanes.size());
        if (offload) { offload->begin_round(device.stream); }
        // A block round's drafts and their probabilities under the drafter, row-major at the block.
        std::array<std::array<float, kDFlashDecodeMaximumDrafts>, kMaximumConcurrency> probabilities{};
        if (block_round) {
            auto proposal = round_state(neural_draft_window);
            execution::dflash_decode_batch(proposal, batch, neural_draft_window, envelopes,
                                           target_envelope, propose,
                                           execution::SpeculativePhase::Propose);
            timing.begin_wait();
            {
                nvtx::ScopedRange wait_range(nvtx::Name::DecodeDFlashWait, nvtx::Category::Control,
                                             static_cast<std::uint64_t>(lanes.size()));
                dflash_draft_handoff->ready.synchronize();
            }
            timing.end_wait();
            timing.resume_submit();
            const std::span<const float> published = dflash_draft_handoff->confidence();
            std::array<DFlashPolicyRow, kMaximumConcurrency> policy_rows{};
            for (std::size_t row = 0; row < lanes.size(); ++row) {
                for (std::uint32_t j = 0; j < neural_draft_window; ++j) {
                    const float value = published[row * neural_draft_window + j];
                    // DFlash publishes the head's log-probability, DFlash2 the selector's probability.
                    probabilities[row][j] = dflash2_backend ? value : std::exp(value);
                }
                policy_rows[row] = DFlashPolicyRow{
                    .probabilities = std::span<const float>(probabilities[row].data(), neural_draft_window),
                    .state         = &active_sequence(lanes[row]).dflash_draft,
                    .limit         = limits[row]};
            }
            const std::uint32_t chosen = dflash_width_policy->choose(
                std::span<const DFlashPolicyRow>(policy_rows.data(), lanes.size()));
            // Width 1 (offloaded experts): the narrowest family, every row's drafts masked.
            const std::uint32_t verified = chosen - 1U;
            verify_drafts = std::max(verified, 1U);
            width         = verify_drafts + 1U;
            family        = &round_family(SpeculativeRoundKind::Neural, verify_drafts, true);
            if (family->shape.verify_drafts != verify_drafts || !family->shape.split) {
                throw std::logic_error("adaptive DFlash width has no split family");
            }
            install_family();
            for (std::size_t row = 0; row < lanes.size(); ++row) {
                const SequenceState& sequence = active_sequence(lanes[row]);
                write_verify_controls(row, sequence.execution_frontier,
                                      std::min(verified, limits[row]), false, sequence.rope_delta);
            }
        }
        const std::array<ConstraintRow, kMaximumConcurrency> constraint_rows =
            stage_round_constraints(*this, lanes, width);

        auto schedule_state = round_state(verify_drafts);
        execution::dflash_decode_batch(schedule_state, batch, verify_drafts, envelopes,
                                       target_envelope, forward,
                                       block_round ? execution::SpeculativePhase::Verify
                                                   : execution::SpeculativePhase::Forward);
        if (constrained) {
            // The forward graph signals draft readiness before running the target model; a block
            // round's proposal already did. The handoff carries the verified drafts of every row,
            // copy or neural, at the round's width (a block round's at the block).
            if (!block_round) {
                timing.begin_constraint_wait();
                dflash_draft_handoff->ready.synchronize();
                timing.end_constraint_wait();
                timing.resume_submit();
            }
            const std::size_t stride = block_round ? neural_draft_window : verify_drafts;
            for (std::size_t row = 0; row < lanes.size(); ++row) {
                const auto extent =
                    static_cast<std::size_t>(dflash_host_ingress->proposal_extents[row]);
                (void)fill_grammar_mask(masks, row,
                                        schedule_state.host_drafts.subspan(row * stride, extent));
            }
        }
        execution::dflash_decode_batch(schedule_state, batch, verify_drafts, envelopes,
                                       target_envelope, finish,
                                       execution::SpeculativePhase::Finish);
        if (offload) { offload->enqueue_routes(device.stream, batch * static_cast<std::int32_t>(width)); }
        submit_range.reset();
        wait_for_round(*this, timing, nvtx::Name::DecodeDFlashWait, lanes.size());
        // Offloaded experts: a chain row's committed columns are its uses; in a tree round a row's
        // every verified column (its accepted path is not a prefix of the round's columns), not the
        // masked padding past them, which routed no expert.
        if (offload) {
            const std::span<const std::int32_t> committed(dflash_host_egress->licensed_counts.data(), lanes.size());
            end_offloaded_round(lanes, width, committed,
                                tree_round || ngram_tree_round
                                    ? std::span<const std::int32_t>(dflash_host_ingress->target_valid_columns.data(),
                                                                    lanes.size())
                                    : std::span<const std::int32_t>{});
        }

        const double seconds = std::chrono::duration<double>(Clock::now() - started).count();
        const double share   = seconds / static_cast<double>(lanes.size());
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            SequenceState& sequence       = active_sequence(lanes[row]);
            RequestControl& request       = requests[lanes[row]];
            const std::uint32_t base_E    = sequence.execution_frontier;
            const std::uint32_t base_S    = sequence.ledger_frontier;
            const std::int32_t count_i    = dflash_host_egress->licensed_counts[row];
            const std::int32_t accepted_i = dflash_host_egress->accepted_drafts[row];
            const std::uint32_t extent =
                static_cast<std::uint32_t>(dflash_host_ingress->proposal_extents[row]);
            if (count_i <= 0 || count_i > static_cast<std::int32_t>(width) || accepted_i < 0 ||
                accepted_i + 1 != count_i || accepted_i > static_cast<std::int32_t>(extent) ||
                static_cast<std::uint32_t>(count_i) > budgets[row].generated_tokens_remaining ||
                static_cast<std::uint64_t>(base_E) + static_cast<std::uint32_t>(count_i) >
                    capacity) {
                throw std::runtime_error("DFlash batch returned invalid row metadata");
            }
            const std::span<const TokenId> row_tokens(dflash_host_egress->licensed_tokens.data() +
                                                          row * width,
                                                      static_cast<std::size_t>(count_i));
            validate_licensed_tokens(row_tokens);
            if (const ConstraintRow& constrained = constraint_rows[row];
                constrained.plan != nullptr) {
                // Chain row: licensed token i was chosen at verification column i.
                request.constraint_round = read_constraint_draws(
                    *constrained.plan, constrained.first_step, row * width, row_tokens);
            }
            // A neural chain row's verified length.
            const bool copy_row = any_ngram && !matches[row].tokens.empty();
            if (count_speculative_round(request.speculative_stats, extent, accepted_i, copy_row) && !copy_row &&
                !(tree_round && extent == verify_drafts) &&
                extent <= request.speculative_stats.rounds_by_draft_length.size()) {
                request.speculative_stats.rounds_by_draft_length[extent - 1U] += 1;
            }
            if (block_round) {
                dflash_width_policy->learn(
                    sequence.dflash_draft,
                    std::span<const float>(probabilities[row].data(), neural_draft_window), extent,
                    static_cast<std::uint32_t>(accepted_i));
            }
            count_ngram_round(request.speculative_stats, matches[row], extent, accepted_i);
            judge_round(request, matches[row], extent, accepted_i);
            if (ngram_trees[row].tree()) {
                record_ngram_tree_row(request, dflash_host_egress->accepted_branch[row], accepted_i,
                                      static_cast<std::uint32_t>(ngram_trees[row].row.main_depth),
                                      static_cast<std::uint32_t>(matches[row].tokens.size()));
            }
            if (tree_round && extent == verify_drafts) {
                count_tree_row(request.speculative_stats, tree_controller,
                               dflash_host_egress->accepted_path.data() + row * width,
                               dflash_host_egress->accepted_branch[row], accepted_i, width,
                               "DFlash batch returned invalid row metadata");
            }
            sequence.dflash_context_frontier = base_E;
            pend_speculative_round(request, base_E, base_S, count_i, verify_drafts, tree_round || ngram_tree_round,
                                   seconds, share);
        }
        // A block round's time is the chain's only at the chain's width; a plain batch round's
        // never is (its chain is the batch length).
        if (tree_controller && !any_ngram && !plain_batch &&
            (!block_round || width == neural_draft_window + 1U)) {
            tree_controller->observe_round(batch_rows, maximum_frontier, width, seconds);
        }
        return runtime::BatchedGeneratedRound{
            .tokens     = std::span<const TokenId>(dflash_host_egress->licensed_tokens.data(),
                                                   lanes.size() * width),
            .row_counts = std::span<const std::int32_t>(dflash_host_egress->licensed_counts.data(),
                                                        lanes.size()),
            .row_stride = width,
            .timing     = timing.finish(),
        };
    } catch (...) {
        abandon_round(*this, timing, nvtx::Name::DecodeDFlashWait, lanes);
        throw;
    }
}

runtime::BatchedGeneratedRound ProgramImpl::decode_raw(
    std::span<const std::uint32_t> lanes, std::span<const runtime::RoundBudget> budgets,
    runtime::ExecutionTiming* failed_timing, runtime::TokenMaskProvider* masks) {
    select_loop_depth(lanes);
    if (speculative_backend == SpeculativeBackend::None) {
        return decode_ordinary_batch(lanes, budgets, failed_timing, masks);
    }
    if (speculative_backend == SpeculativeBackend::Mtp) {
        return decode_mtp_batch(lanes, budgets, failed_timing, masks);
    }
    return decode_dflash_batch(lanes, budgets, failed_timing, masks);
}

runtime::ExecutionTiming ProgramImpl::resolve_non_speculative_pending(
    SequenceState& sequence, RequestControl& request, std::uint32_t accepted_tokens, bool terminal,
    std::optional<std::uint32_t> prefix_execution_split_after,
    runtime::ExecutionTiming* failed_timing) {
    runtime::ExecutionTimingRecorder timing(runtime::ExecutionTimingPhase::Post, failed_timing);
    if (request.lifecycle != Lifecycle::Pending) {
        throw std::logic_error("pending resolution requires a pending generated round");
    }
    if ((request.pending.kind != PendingKind::Begin &&
         request.pending.kind != PendingKind::Ordinary) ||
        request.pending.produced != 1 || accepted_tokens != 1) {
        throw std::logic_error("non-speculative pending round must commit its single token");
    }

    const std::uint32_t base_ledger_frontier = request.pending.kind == PendingKind::Begin
                                                   ? request.pending.prompt_tokens
                                                   : request.pending.base_S;
    commit_generated_splits(
        sequence, base_ledger_frontier,
        std::span<const TokenId>(sequence.ledger).subspan(base_ledger_frontier, accepted_tokens),
        prefix_execution_split_after);

    switch (request.pending.kind) {
    case PendingKind::Begin:
        sequence.execution_frontier = request.pending.prompt_tokens;
        sequence.ledger_frontier    = request.pending.prompt_tokens + 1;
        break;
    case PendingKind::Ordinary:
        sequence.execution_frontier = request.pending.base_E + request.pending.produced;
        sequence.ledger_frontier    = request.pending.base_S + request.pending.produced;
        break;
    case PendingKind::Speculative:
    case PendingKind::None:
        throw std::logic_error("non-speculative pending round has an invalid kind");
    }
    if (sequence.ledger_frontier != sequence.execution_frontier + 1 ||
        sequence.ledger.size() != sequence.ledger_frontier ||
        sequence.ledger_splits.size() != sequence.ledger_frontier) {
        throw std::logic_error("resolved round did not establish a valid frontier");
    }
    trim_sequence_kv(sequence, sequence.text_kv_valid, backend_kv_valid(sequence));
    if (terminal) { sequence.mtp_draft_count = 0; }
    request.lifecycle = terminal ? Lifecycle::Finishable : Lifecycle::Active;
    request.pending   = {};
    return timing.finish();
}


} // namespace infernix::models::qwen3_5::detail
