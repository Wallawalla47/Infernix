#include "models/qwen3_5/program/program_impl.h"
#include "models/qwen3_5/program/context_work.h"
#include "models/qwen3_5/execution/vision_overlay.h"
#include "models/qwen3_5/program/prefix/test_seams.h"
#include "core/device.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>

namespace infernix::models::qwen3_5::detail {

void ProgramImpl::preencode_overlay_vision(execution::VisionPrefillSession& session,
                                           const PreparedPromptData& prompt,
                                           const VisionPrefillPlan& plan, std::uint32_t base) {
    if (!parameters.model.overlay_vision() || !plan.control) { return; }
    // Overlay: the full tower is absent from VRAM. Items wholly inside the reused prefix are
    // never encoded again; the rest are encoded through the evictable window now, once, and the
    // session copies their embeddings in as prefill reaches them.
    // Indices are absolute prepared-item indices, as use.prepared_item_index is: the plan's
    // items start at control->prepared_item_begin inside the prepared prompt, and the session
    // expects prepared_item_begin + items.size() entries.
    const std::uint32_t item_end = plan.control->prepared_item_begin +
                                   static_cast<std::uint32_t>(plan.control->items.size());
    std::uint32_t first_needed = item_end;
    for (const auto& use : plan.uses) {
        if (use.end > base && use.prepared_item_index < first_needed) {
            first_needed = use.prepared_item_index;
        }
    }
    execution::VisionOverlayWindowStats window_stats;
    std::vector<execution::PinnedVisionResult> preencoded;
    if (first_needed < item_end) {
        testing::count_binding_vision_encode();
        // With offloaded experts the window runs in lent expert frames.
        preencoded = execution::encode_items_overlay(device, parameters, prompt, plan, first_needed, &window_stats,
                                                     offload ? &offload->vision_window() : nullptr,
                                                     binding_cancellation_);
    } else {
        preencoded.resize(item_end);
    }
    session.set_preencoded(std::move(preencoded), window_stats);
}

void ProgramImpl::plan_vision_uses(RequestControl::Prefill& staged) {
    VisionPrefillPlan& vision = *staged.vision_plan;
    vision.uses.clear();
    vision.max_merged_count = 0;
    for (std::uint32_t i = 0; i < vision.control_plan->items.size(); ++i) {
        const auto& item = vision.control_plan->items[i];
        if (item.token_end <= staged.base) { continue; }
        const auto begin = staged.prepare_mtp && item.token_begin ? item.token_begin - 1U : item.token_begin;
        vision.uses.push_back({begin, item.token_end, i, i});
        vision.max_merged_count = std::max(vision.max_merged_count, item.merged_count);
    }
}

void ProgramImpl::initialize_prefill(std::uint32_t lane, std::uint32_t base) {
    // Offloaded experts: the new prompt's routes credit the cache from zero.
    if (offload) { offload->engine().clear_prompt_uses(lane); }
    auto& request    = requests[lane];
    const auto& plan = *request.base;
    auto& staged     = request.prefill.emplace();
    staged.prompt    = *plan.prompt;
    staged.base = staged.cursor = staged.admitted = staged.reported = base;
    staged.prompt_tokens        = plan.summary.prompt_tokens;
    staged.prepare_mtp          = speculative_backend == SpeculativeBackend::Mtp;
    staged.initial_mtp_extent   = initial_mtp_extent(plan);
    // The binding names its prefix-cache path when it reuses a prefix.
    staged.reuse                = PrefixReusePath::Root;
    staged.mtp_bridge           = !staged.prepare_mtp || !base   ? MtpBridgeMode::None
                                  : base == staged.prompt_tokens ? MtpBridgeMode::AfterExactHit
                                                                 : MtpBridgeMode::BeforeSuffix;
    if (plan.vision_control_plan) {
        auto& vision        = staged.vision_plan.emplace();
        vision.control_plan = plan.vision_control_plan;
        vision.control      = std::make_shared<VisionControl>(
            build_vision_control(staged.prompt, *vision.control_plan, 0));
        plan_vision_uses(staged);
        if (!vision.uses.empty()) {
            staged.vision = std::make_unique<execution::VisionPrefillSession>(
                device, parameters,
                DeviceSpan{workspace_storage.base(), workspace_storage.capacity()},
                *workspace_plan.vision, staged.prompt, vision, vision_handoff,
                vision_handoff_peak_bytes);
            preencode_overlay_vision(*staged.vision, staged.prompt, vision, base);
        }
    }
}

// Plans a binding's unit demands before its capacity check, which needs nothing of the prompt but its lengths:
// the request's prefill state (a copy of the prompt, its Vision session and overlay encode) is staged by the
// binding once the check has passed (initialize_prefill). A failed check resets requests[lane].
void ProgramImpl::plan_binding_units(ContextTransaction& tx, const RequestBasePlan& base,
                                     ResumeState* resume, ExecutionUnitKind resume_kind,
                                     std::uint32_t resume_tokens) {
    const auto lane   = tx.lane;
    auto& state       = sequences[lane];
    auto& request     = requests[lane];
    state.lane        = lane;
    request.base      = base.impl_;
    request.lifecycle = Lifecycle::Prefilling;
    UnitDemand first;
    if (!resume) {
        // A binding's first step is one chunk: admission and source choice size it so
        // (hybrid_program.cpp), whatever the other lanes do. Under idle-wide-prefill it takes the
        // idle width instead when no other lane is generating, the prompt has no media, and the free
        // KV pages alone hold the whole wide extent (so a request that could start with one chunk is
        // never paused or failed for the width): RTX 5090, 27B NVFP4, INT8 KV, C = 1, 2026-10-16:
        // pp1024 +19.3 %, pp2048 +11.5 %, pp3072 +5.2 %, pp4096 +0.5 %, pp8192 +1.8 % (ABBA).
        std::uint32_t step = prefill_chunk;
        const std::uint32_t prompt = base.summary().prompt_tokens;
        if (idle_prefill_width > prefill_chunk && !base.impl_->vision_control_plan &&
            prompt - tx.reuse_frontier > prefill_chunk && !other_lane_generating(lane)) {
            const std::uint32_t tokens =
                hybrid_wide_step_limit(lane, tx.reuse_frontier, prompt, idle_prefill_width);
            const UnitDemand wide = prefill_unit(prompt, tx.reuse_frontier, initial_mtp_extent(*base.impl_), tokens);
            // Free pages only (no eviction), for the wide growth, the private tail page, and every
            // reused block as if it had to be restored from the Host tier (an upper bound: the
            // binding's restore count is decided after this plan, hybrid_program.cpp).
            const auto fits = [&](const LogicalKVPageStore& pages, std::uint32_t from, std::uint32_t to) {
                const std::uint32_t restored = tx.hybrid ? kv_pages_for_frontier(from) : 0U;
                return static_cast<std::uint64_t>(kv_pages_for_frontier(std::max(from, to))) -
                           kv_pages_for_frontier(from) + restored + 2U <=
                       pages.physical_pool().available_pages();
            };
            if (tokens > prefill_chunk && fits(*text_kv_pages, tx.reuse_frontier, wide.main_frontier) &&
                (!backend_kv_pages || fits(*backend_kv_pages, tx.backend_frontier, wide.backend_frontier))) {
                step = tokens;
            }
        }
        first = prefill_unit(prompt, tx.reuse_frontier, initial_mtp_extent(*base.impl_), step);
    } else {
        // A --dynamic-ablation restart replays nothing (install_binding): its Replay unit ends where it starts.
        const std::uint32_t target = resume->impl_->control.ablation_restart ? tx.reuse_frontier : resume->frontier();
        first = {.kind          = ExecutionUnitKind::Replay,
                 .main_frontier = std::min(tx.reuse_frontier + prefill_chunk, target)};
        first.backend_frontier = backend_kv_cache() ? first.main_frontier : 0;
    }
    tx.first_unit         = first;
    tx.reservation_demand = first;
    if (!resume) {
        request.held_extent = held_extent(*base.impl_);
        tx.reservation_demand.main_frontier =
            std::max(first.main_frontier, request.held_extent.main_frontier);
        tx.reservation_demand.backend_frontier =
            std::max(first.backend_frontier, request.held_extent.backend_frontier);
    }
    if (resume) {
        const auto& resumed_sequence = resume->impl_->sequence;
        auto coverage =
            next_unit(resumed_sequence, resume->impl_->control, resume_kind, resume_tokens);
        coverage.main_frontier = std::max(coverage.main_frontier, resume->frontier());
        if (backend_kv_cache()) {
            coverage.backend_frontier = std::max(coverage.backend_frontier, resume->frontier());
        }
        // A --dynamic-ablation restart recovers nothing past the binding: its cut prompt is new work, during which
        // fresh requests are admitted, so the first unit past the source clears the permit (settle_unit).
        tx.recovery           = RecoveryPermit{.coverage      = coverage,
                                               .frontier      = resume->impl_->control.ablation_restart ? tx.reuse_frontier
                                                                                                        : resume->frontier(),
                                               .ledger_tokens = resumed_sequence.ledger.size()};
        tx.reservation_demand = coverage;
        // A request that holds its whole extent (the reproducible route: ExecutionSchedule::held_extent) keeps it
        // across a pause (a --dynamic-ablation restart is one on that route): settle_unit retains it after the
        // resume's first unit, so the binding reserves it.
        const UnitDemand& held = resume->impl_->control.held_extent;
        tx.reservation_demand.main_frontier    = std::max(tx.reservation_demand.main_frontier, held.main_frontier);
        tx.reservation_demand.backend_frontier = std::max(tx.reservation_demand.backend_frontier, held.backend_frontier);
    }
}

BindingReservation ProgramImpl::start_binding(const RequestBasePlan& base, runtime::LaneId lane_id,
                                              const SourceCandidate& candidate, ResumeState* resume,
                                              ExecutionUnitKind resume_kind,
                                              std::uint32_t resume_tokens) {
    const auto lane = lane_id.value;
    if (context_transaction_ || lane >= max_concurrency ||
        requests[lane].lifecycle != Lifecycle::Empty || !base.impl_) {
        throw std::logic_error("binding requires a free lane and context transaction slot");
    }
    if (kv_elastic) { kv_elastic->busy(); } // its idle period ends
    return start_hybrid_binding(base, lane, candidate, resume, resume_kind, resume_tokens);
}

void ProgramImpl::write_loop_lane(const SequenceState& state) {
    if (io.loop_lane_omega.data == nullptr) { return; }
    const std::int32_t row = text_kv_addresses->bound_row(state.kv->text);
    if (row < 0 || row >= io.loop_lane_omega.ne[0]) { throw std::logic_error("a lane's KV table row has no LoopCD weight"); }
    // A request with thinking off runs without LoopCD-Hidden. The host value outlives the copy (a member per lane).
    float& omega = loop_lane_omega_host_.at(static_cast<std::size_t>(row));
    omega        = state.loop_cd_off ? 0.0F : parameters.model.config().text.loop->cd_omega;
    CUDA_CHECK(cudaMemcpyAsync(static_cast<float*>(io.loop_lane_omega.data) + row, &omega, sizeof(float),
                               cudaMemcpyHostToDevice, device.stream));
}

void ProgramImpl::select_loop_depth(std::span<const std::uint32_t> lanes) {
    if (!parameters.model.config().text.loop || lanes.empty()) { return; }
    const std::uint32_t depth = sequences[lanes.front()].loop_depth;
    for (const std::uint32_t lane : lanes) {
        if (sequences[lane].loop_depth != depth) {
            throw std::logic_error("a forward's rows run different loop depths");
        }
    }
    io.loop_depth = depth;
}

std::uint32_t ProgramImpl::round_group(SequenceHandle handle) const {
    if (!valid_sequence(handle)) { return 0; }
    return sequences[ContractAccess::lane(handle).value].loop_depth;
}

void ProgramImpl::install_binding(ContextTransaction& tx) {
    auto& state        = sequences[tx.lane];
    auto& request      = requests[tx.lane];
    const auto binding = state.state;
    const auto kv      = state.kv;
    if (tx.resume) {
        auto& saved                   = *tx.resume->impl_;
        request                       = std::move(saved.control);
        state                         = std::move(saved.sequence);
        state.kv                      = kv;
        state.state                   = binding;
        state.lane                    = tx.lane;
        state.mtp_draft_count         = 0;
        request.resume_lifecycle      = request.lifecycle;
        request.lifecycle             = Lifecycle::Replaying;
        // A --dynamic-ablation restart (the gate cut the lane's prompt) replays nothing: its cut prompt is prefilled from
        // the source bound by the cut's keys, as a request the table cut at admission prefills it, so its passes publish
        // their taps under those keys (a Replay publishes none: the next turn of the conversation would find no cut state).
        const bool restart            = request.ablation_restart;
        request.ablation_restart      = false;
        request.replay_target         = restart ? tx.reuse_frontier : saved.frontier;
        request.replay_cursor         = tx.reuse_frontier;
        if (restart) {
            if (!request.prefill || request.resume_lifecycle != Lifecycle::Prefilling ||
                request.prefill->cursor < tx.reuse_frontier) {
                throw std::logic_error("Qwen3.5: a --dynamic-ablation restart resumed past its prompt pass");
            }
            // Staged as a binding at the cut's source (initialize_prefill's base, MTP bridge and reuse path); the
            // Engine's count keeps its admitted frontier (Prefill::admitted, reported).
            RequestControl::Prefill& staged = *request.prefill;
            staged.base = staged.cursor = tx.reuse_frontier;
            staged.mtp_bridge = !staged.prepare_mtp || !staged.base          ? MtpBridgeMode::None
                                : staged.base == staged.prompt_tokens         ? MtpBridgeMode::AfterExactHit
                                                                              : MtpBridgeMode::BeforeSuffix;
            // The stock pass left out the images its own source covered; this one may start below them.
            if (staged.vision_plan) { plan_vision_uses(staged); }
        }
        state.text_kv_valid           = tx.reuse_frontier;
        state.mtp_kv_valid            = tx.backend_frontier;
        state.dflash_context_frontier = tx.reuse_frontier;
        state.dflash_ring_from        = dflash_ring_whole_from(tx.reuse_frontier);
        // Reconstruct references into the moved durable prefill object.
        if (request.prefill && request.prefill->vision_plan &&
            !request.prefill->vision_plan->uses.empty()) {
            request.prefill->vision = std::make_unique<execution::VisionPrefillSession>(
                device, parameters,
                DeviceSpan{workspace_storage.base(), workspace_storage.capacity()},
                *workspace_plan.vision, request.prefill->prompt, *request.prefill->vision_plan,
                vision_handoff, vision_handoff_peak_bytes);
            preencode_overlay_vision(*request.prefill->vision, request.prefill->prompt,
                                     *request.prefill->vision_plan, request.prefill->cursor);
        }
        install_resume_sampling(state, request);
    } else {
        state.ledger = tx.base->prompt->token_ids;
        state.forced.clear();
        state.ledger_splits.assign(*tx.base->prompt);
        state.rope_delta              = tx.base->prompt->rope_delta;
        state.text_kv_valid           = tx.reuse_frontier;
        state.mtp_kv_valid            = tx.backend_frontier;
        state.dflash_context_frontier = tx.reuse_frontier;
        state.dflash_ring_from        = dflash_ring_whole_from(tx.reuse_frontier);
        state.tail_hidden_valid       = false;
        state.loop_cd_off             = tx.base->prompt->loop_cd_off;
        state.loop_depth              = tx.base->prompt->loop_passes;
        request.lifecycle             = Lifecycle::Prefilling;
        request.ablation              = tx.base->ablation;
        install_sampling(state, request, tx.base->sampling);
        // A paused request keeps its proposer in the saved control and resumes with it.
        if (ngram_draft_window != 0) { take_ngram_index(request, *tx.base); }
    }
    // The rows' earlier appends belonged to other requests.
    clear_unpackable(state);
    write_loop_lane(state);
    write_ablation_lane(state, request.ablation.cut());
    refresh_state_views(state);
    request.permit   = tx.first_unit;
    request.recovery = tx.recovery;
}

} // namespace infernix::models::qwen3_5::detail
