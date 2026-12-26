#include "models/qwen3_5/program/program_impl.h"
#include "core/pinned_upload.h"
#include "models/qwen3_5/program/context_work.h"
#include "models/qwen3_5/program/execution_context.h"
#include "models/qwen3_5/program/prefix/test_seams.h"
#include "models/qwen3_5/execution/linear.h"
#include "models/qwen3_5/execution/lossless.h"
#include "models/qwen3_5/execution/vision_overlay.h"
#include "core/device.h"
#include "infernix/ops/gdn_replay.h"
#include "infernix/ops/sampling.h"
#include "infernix/ops/scalar.h"
#include "infernix/ops/scatter.h"
#include "infernix/ops/speculative_round.h"
#include "infernix/ops/target_logprobs.h"
#include "infernix/ops/top_logprobs.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>

namespace infernix::models::qwen3_5::execution {
namespace {

DFlashFeatureSink make_dflash_prefill_sink(PrefillContext& state) {
    if (!state.execution.io.dflash_prefill || state.dflash_prefill_host_ingress == nullptr) {
        throw std::logic_error("DFlash prefill controls are unavailable");
    }
    return dflash_feature_sink(
        state, [&state](const Tensor& features, const Tensor& positions, std::int32_t first) {
            // The append's temporaries live on the Program's workspace, which the pass resets only when
            // it runs there: a pass on a lent workspace (offloaded experts) leaves it untouched.
            auto scope  = state.execution.work.scope();
            auto& frame = *state.execution.io.dflash_prefill;
            // YE-01: columns below the floor (positions from the window's column `first` on) are never read
            // before a later column overwrites their ring slot.
            const std::int64_t begin = static_cast<std::int64_t>(state.text_kv_base) + first;
            std::int32_t skip        = 0;
            if (state.dflash_context_floor > begin) {
                skip = static_cast<std::int32_t>(
                    std::min<std::int64_t>(state.dflash_context_floor - begin, features.ne[1]));
            }
            if (skip == features.ne[1]) { return; }
            const std::int32_t kept   = features.ne[1] - skip;
            const Tensor kept_columns = skip == 0 ? features : features.slice(1, skip, kept);
            const Tensor kept_positions = skip == 0 ? positions : positions.slice(0, skip, kept);
            // Target execution and draft append use the same chunk bindings. Decode may have
            // used another compact row, or a checkpoint may have forked the destination slot.
            if (first == 0) {
                *state.dflash_prefill_host_ingress = {
                    .append_count           = kept,
                    .state_destination_slot = state.state_destination_slot,
                    .full_kv_table_row      = state.dflash_kv_table_row,
                };
                upload_pinned(frame.ingress.data, state.dflash_prefill_host_ingress, sizeof(qwen3_5::DFlashPrefillIngress),
                              state.execution.device.stream);
            } else {
                // A pair window's tail (the window's second append): the pinned ingress may not have been read yet
                // by the first append's copy, so the bindings are written on the device in stream order.
                ops::set_i32_scalar(frame.append_count, kept, state.execution.device.stream);
                ops::set_i32_scalar(frame.state_destination_slot, state.state_destination_slot,
                                    state.execution.device.stream);
                ops::set_i32_scalar(frame.full_kv_table_row, state.dflash_kv_table_row, state.execution.device.stream);
            }
            const auto exact = static_cast<std::uint32_t>(kept);
            dflash_append_context(state, kept_columns, kept_positions, frame.append_count,
                                  frame.state_destination_slot, frame.full_kv_table_row,
                                  {exact, exact});
        });
}

} // namespace

void configure_text_card(TextContext& card, const ExecutionCore& execution,
                         const ops::SamplingConfig* sampling, std::int32_t state_source_slot,
                         std::int32_t state_destination_slot, std::uint32_t mtp_proposal_extent) {
    card.set_sampling(sampling);
    card.set_linear_state_slots(state_source_slot, state_destination_slot);
    card.set_gdn_state_action(GdnStateAction::UpdateInPlace, nullptr);
    card.set_mtp_proposal_extent(mtp_proposal_extent);
    card.set_execution_schedule(execution.execution_schedule);
    if (execution.proposal_head == ProposalHead::Full) {
        card.set_proposal_head(nullptr, nullptr, 0);
        return;
    }
    if (card.proposal_head() == nullptr || card.proposal_head_n() <= 0) {
        throw std::runtime_error("optimized proposal head is unavailable");
    }
}

PrefillChunkResult prefill_text_chunk(PrefillContext& state, std::span<const TokenId> ids,
                                      std::uint32_t nominal_length,
                                      std::optional<std::uint32_t> split_frontier,
                                      bool finalize_at_end) {
    // A pass wider than kOffloadedMoeStaticColumns runs on the workspace the expert cache lent it
    // (ProgramOffload::begin_pass), every other pass on the Program's.
    std::optional<WorkspaceArena> lent;
    if (state.offloaded_call.workspace.data != nullptr) { lent.emplace(state.offloaded_call.workspace); }
    TextContext card(state.execution.device, state.execution.parameters, lent ? *lent : state.execution.work,
                     state.text_kv, state.execution.state_images, state.execution.io,
                     state.execution.prefill_hidden, state.execution.prefill_chunk,
                     state.text_kv_base, state.mtp_kv, &state.text_cache, state.mtp_cache);
    configure_text_card(card, state.execution, state.sampling, state.state_source_slot,
                        state.state_destination_slot, state.mtp_proposal_extent);
    card.set_prefill_gpu_timer(state.prefill_gpu_timer);
    card.set_before_first_sample(state.before_first_sample);
    card.set_prompt_readout(state.readout);
    card.set_prefill_last_rows_only(state.last_rows_only);
    card.set_ablate_cut_call(state.ablate_cut_call);
    card.set_rope_delta(state.rope_delta);
    testing::note_text_pass(state.text_kv_base, state.rope_delta); // a test's recorder; off, nothing
    card.set_rewrite_checkpoint_hidden_output(state.rewrite_checkpoint_hidden);
    card.set_prefill_split_frontier(split_frontier ? static_cast<std::int64_t>(*split_frontier)
                                                   : -1);
    card.set_prefill_pair_tap(state.pair_tap_frontier, state.pair_tap_slot);
    if (state.take_layer_ready) { card.set_layer_ready(state.take_layer_ready()); }
    card.set_offloaded_experts(state.execution.io.offloaded_experts, state.offloaded_call);
    const std::span<const int> prompt(ids.data(), ids.size());
    if (state.hidden_states != nullptr) {
        // Causal scoring only, which runs no drafter.
        if (state.dflash != nullptr) { throw std::logic_error("a hidden-state capture takes no DFlash features"); }
        return card.prefill_chunk(prompt, state.text_kv_base, nominal_length, finalize_at_end,
                                  *state.hidden_states);
    }
    if (state.gate_probe != nullptr) {
        std::optional<DFlashFeatureSink> sink;
        if (state.dflash != nullptr) { sink.emplace(make_dflash_prefill_sink(state)); }
        state.gate_probe->dflash = sink ? &*sink : nullptr;
        card.set_after_layers(state.gate_decide);
        return card.prefill_chunk(prompt, state.text_kv_base, nominal_length, finalize_at_end, *state.gate_probe);
    }
    if (state.dflash != nullptr) {
        DFlashFeatureSink sink = make_dflash_prefill_sink(state);
        return card.prefill_chunk(prompt, state.text_kv_base, nominal_length, finalize_at_end,
                                  sink);
    }
    return card.prefill_chunk(prompt, state.text_kv_base, nominal_length, finalize_at_end);
}

runtime::ExecutionTiming prefill_text_group(std::span<const PrefillGroupPass> passes, PrefillGroupRows& rows,
                                            const std::function<void()>* before_sample) {
    if (passes.size() < 2 || passes.size() > kMaximumConcurrency) {
        throw std::logic_error("a prefill group is 2 to 8 passes");
    }
    // Each lane's own context, as prefill_text_chunk configures it for the lane's pass alone (the first one keeps the
    // pass's GPU timer).
    std::array<std::optional<TextContext>, kMaximumConcurrency> cards;
    std::array<std::optional<DFlashFeatureSink>, kMaximumConcurrency> sinks;
    std::array<PrefillGroupLane, kMaximumConcurrency> lanes{};
    for (std::size_t i = 0; i < passes.size(); ++i) {
        PrefillContext& state = *passes[i].state;
        if (state.offloaded_call.workspace.data != nullptr || state.hidden_states != nullptr) {
            throw std::logic_error("a prefill group's pass runs on the Program's workspace without a hidden capture");
        }
        if (state.readout != nullptr) {
            throw std::logic_error("a prefill group's head is one call over every finishing row: no pass takes a readout");
        }
        TextContext& card = cards[i].emplace(state.execution.device, state.execution.parameters, state.execution.work,
                                             state.text_kv, state.execution.state_images, state.execution.io,
                                             state.execution.prefill_hidden, state.execution.prefill_chunk,
                                             state.text_kv_base, state.mtp_kv, &state.text_cache, state.mtp_cache);
        configure_text_card(card, state.execution, state.sampling, state.state_source_slot,
                            state.state_destination_slot, state.mtp_proposal_extent);
        if (i == 0) { card.set_prefill_gpu_timer(state.prefill_gpu_timer); }
        card.set_prefill_last_rows_only(state.last_rows_only);
        // A group's lanes share one cut call (the Program groups only lanes of one cut byte).
        if (state.ablate_cut_call != passes[0].state->ablate_cut_call) {
            throw std::logic_error("a prefill group mixes --dynamic-ablation cut and stock lanes");
        }
        card.set_ablate_cut_call(state.ablate_cut_call);
        card.set_rope_delta(state.rope_delta);
        testing::note_text_pass(state.text_kv_base, state.rope_delta); // a test's recorder; off, nothing
        card.set_rewrite_checkpoint_hidden_output(state.rewrite_checkpoint_hidden);
        card.set_prefill_split_frontier(passes[i].split_frontier ? static_cast<std::int64_t>(*passes[i].split_frontier)
                                                                 : -1);
        card.set_prefill_pair_tap(state.pair_tap_frontier, state.pair_tap_slot);
        if (state.take_layer_ready) { card.set_layer_ready(state.take_layer_ready()); }
        card.set_offloaded_experts(state.execution.io.offloaded_experts, state.offloaded_call);
        if (state.dflash != nullptr) { sinks[i].emplace(make_dflash_prefill_sink(state)); }
        lanes[i] = PrefillGroupLane{.card     = &card,
                                    .ids      = std::span<const int>(passes[i].ids.data(), passes[i].ids.size()),
                                    .sink     = sinks[i] ? &*sinks[i] : nullptr,
                                    .finalize = !passes[i].split_frontier};
    }
    return cards[0]->prefill_group(std::span<const PrefillGroupLane>(lanes.data(), passes.size()), rows, before_sample);
}

PrefillChunkResult prefill_multimodal_chunk(PrefillContext& state, const PreparedPromptData& prompt,
                                            VisionPrefillSession& vision,
                                            std::uint32_t nominal_length,
                                            std::optional<std::uint32_t> split_frontier,
                                            bool finalize_at_end) {
    // A pass wider than kOffloadedMoeStaticColumns runs on the workspace the expert cache lent it
    // (ProgramOffload::begin_pass), every other pass on the Program's.
    std::optional<WorkspaceArena> lent;
    if (state.offloaded_call.workspace.data != nullptr) { lent.emplace(state.offloaded_call.workspace); }
    TextContext card(state.execution.device, state.execution.parameters, lent ? *lent : state.execution.work,
                     state.text_kv, state.execution.state_images, state.execution.io,
                     state.execution.prefill_hidden, state.execution.prefill_chunk,
                     state.text_kv_base, state.mtp_kv, &state.text_cache, state.mtp_cache);
    configure_text_card(card, state.execution, state.sampling, state.state_source_slot,
                        state.state_destination_slot, state.mtp_proposal_extent);
    card.set_prefill_gpu_timer(state.prefill_gpu_timer);
    card.set_before_first_sample(state.before_first_sample);
    card.set_prompt_readout(state.readout);
    card.set_prefill_last_rows_only(state.last_rows_only);
    card.set_ablate_cut_call(state.ablate_cut_call);
    card.set_rope_delta(state.rope_delta);
    card.set_rewrite_checkpoint_hidden_output(state.rewrite_checkpoint_hidden);
    card.set_prefill_split_frontier(split_frontier ? static_cast<std::int64_t>(*split_frontier)
                                                   : -1);
    if (state.take_layer_ready) { card.set_layer_ready(state.take_layer_ready()); }
    card.set_offloaded_experts(state.execution.io.offloaded_experts, state.offloaded_call);
    if (state.gate_probe != nullptr) {
        std::optional<DFlashFeatureSink> sink;
        if (state.dflash != nullptr) { sink.emplace(make_dflash_prefill_sink(state)); }
        state.gate_probe->dflash = sink ? &*sink : nullptr;
        card.set_after_layers(state.gate_decide);
        return card.prefill_chunk(prompt, state.text_kv_base, nominal_length, vision, finalize_at_end,
                                  *state.gate_probe);
    }
    if (state.dflash != nullptr) {
        DFlashFeatureSink sink = make_dflash_prefill_sink(state);
        return card.prefill_chunk(prompt, state.text_kv_base, nominal_length, vision,
                                  finalize_at_end, sink);
    }
    return card.prefill_chunk(prompt, state.text_kv_base, nominal_length, vision, finalize_at_end);
}

void mtp_bridge_multimodal(PrefillContext& state, const PreparedPromptData& prompt,
                           VisionPrefillSession& vision, const MtpBridgeInput& bridge) {
    if (!state.mtp_kv.valid() || bridge.previous_hidden == nullptr || state.text_kv_base == 0 ||
        bridge.position < 0 ||
        static_cast<std::uint32_t>(bridge.position) + 1 != state.text_kv_base) {
        throw std::logic_error("multimodal MTP bridge does not match the reusable frontier");
    }

    Tensor bridge_token = state.execution.io.mtp->target_input_ids.slice(0, 0, 1);
    const TokenId token = prompt.token_ids[state.text_kv_base];
    upload_pinned(bridge_token.data, &token, sizeof(token), state.execution.device.stream);

    Tensor visual_embedding;
    const Tensor* composed_embedding = nullptr;
    if (prompt.token_types[state.text_kv_base] != 0) {
        const VisionChunk chunk = vision.prepare_chunk(state.text_kv_base, 1);
        if (chunk.control == nullptr) {
            throw std::logic_error("visual MTP bridge has no encoded Vision item");
        }
        const auto& scatter = chunk.control->scatter_indices;
        const auto column   = std::lower_bound(scatter.begin(), scatter.end(),
                                               static_cast<std::int32_t>(state.text_kv_base));
        if (column == scatter.end() || *column != static_cast<std::int32_t>(state.text_kv_base) ||
            static_cast<std::uint8_t>(chunk.control->modality) !=
                prompt.token_types[state.text_kv_base]) {
            throw std::logic_error("visual MTP bridge does not match Vision scatter metadata");
        }
        visual_embedding =
            chunk.embeddings.slice(1, static_cast<std::int32_t>(column - scatter.begin()), 1);
        composed_embedding = &visual_embedding;
    }

    mtp_bridge_and_propose(state, bridge_token, *bridge.previous_hidden, bridge.position,
                           bridge.rope_position, false, composed_embedding);
}

void sample_from_hidden(PrefillContext& state, const Tensor& hidden, std::int32_t absolute_position,
                        std::int32_t purpose) {
    if (hidden.dtype != DType::BF16 ||
        hidden.ne[0] != dimension(state.execution.parameters.model.config().text.hidden_size) ||
        hidden.ne[1] != 1 || hidden.ne[2] != 1 || hidden.ne[3] != 1 || hidden.data == nullptr) {
        throw std::invalid_argument("sample_from_hidden requires BF16 [hidden,1]");
    }
    state.execution.work.reset();
    Tensor logits = state.execution.io.logits.slice(1, 0, 1);
    if (state.execution.execution_schedule.lossless) {
        lossless_head(hidden, state.execution.parameters.text.output_head.weight, logits, state.execution.work,
                      state.execution.device.stream);
    } else {
        project(hidden, state.execution.parameters.text.output_head, logits, state.execution.work,
                state.execution.device.stream);
        // --lora, under --dynamic-lora of a request the gate cut (the prompt's call decides it eagerly: TextContext::lora_columns).
        const bool adapted = !state.execution.parameters.model.options().dynamic_lora || state.ablate_cut_call == AblateCutCall::All;
        add_head_lora(state.execution.parameters.call_head_lora(adapted), hidden, logits, state.execution.work, state.execution.device.stream);
    }
    // A prompt readout reduces these logits before the constraint mask writes them.
    if (state.readout != nullptr) {
        enqueue_prompt_readout(*state.readout, logits,
                               dimension(state.execution.parameters.model.resources().public_token_count),
                               state.execution.work, state.execution.device.stream);
    }
    qwen3_5::constrain_round_logits(
        state.execution.io, logits, nullptr,
        dimension(state.execution.parameters.model.resources().public_token_count),
        state.execution.device.stream);
    upload_pinned(state.execution.io.pos.data, &absolute_position, sizeof(absolute_position), state.execution.device.stream);
    ops::sample(logits, state.execution.io.token,
                dimension(state.execution.parameters.model.resources().public_token_count),
                state.sampling, state.execution.io.pos, purpose, state.execution.work,
                state.execution.device.stream);
    state.execution.work.reset();
}

} // namespace infernix::models::qwen3_5::execution

namespace infernix::models::qwen3_5::detail {

namespace {

std::array<std::int32_t, 3> prompt_rope_position(const PreparedPromptData& prompt,
                                                 std::uint32_t token);

// QK-02: the longest tail past an exact tap a prompt's last pass takes as a pair window, the generation opener's
// 2-8 tokens. Its continuation hidden then lies within the trimmed last layer's columns (YC-01 keeps about 20), so
// the pair adds no last-layer work there.
constexpr std::uint32_t kPairTailTokens = 8;

std::array<std::int32_t, 3> prompt_rope_position(const PreparedPromptData& prompt,
                                                 std::uint32_t token) {
    const std::size_t tokens = prompt.token_ids.size();
    if (token >= tokens || prompt.positions.size() != 3 * tokens) {
        throw std::invalid_argument("MTP bridge position is outside prepared prompt metadata");
    }
    return {prompt.positions[token], prompt.positions[tokens + token],
            prompt.positions[2 * tokens + token]};
}

// QK-02, the pair window: a prompt's last pass whose exact tap leaves a short tail (the generation opener's: the next
// turn re-renders the history after it) runs as one pass instead of two, the tap's state written inside it
// (TextContext::set_prefill_pair_tap). The tap the head pass would realize (hybrid_tap_due; the drafter ring's floor
// already planned for it) takes its room here, before the pass that writes it, and is published after it. With
// nothing due there the pass runs whole (a split that captures nothing is a pass for nothing). Without room now (a
// slot the previous request's snapshots still hold while their Host copies land) the pass is cut as before, and the
// capture after its head pass tries again and counts what it finds.
//
// One prefill pass's pair window, from before the pass to the publication after it. A reservation the pass did not
// get to publish (it failed, or a step between the reservation and the pass did) gives its room back when the window
// ends: the guard holds from before anything is reserved.
class PairWindow {
public:
    // A pass starts without a pair tap.
    PairWindow(ProgramImpl& program, SequenceState& sequence, execution::PrefillContext& schedule)
        : program_(program), sequence_(sequence), schedule_(schedule) {
        schedule_.pair_tap_frontier = -1;
        schedule_.pair_tap_slot     = -1;
    }

    ~PairWindow() {
        if (!tap_) { return; }
        try {
            program_.hybrid_release_reserved(sequence_, *tap_);
        } catch (...) {} // the pass's own failure is the one that propagates
    }

    PairWindow(const PairWindow&)            = delete;
    PairWindow& operator=(const PairWindow&) = delete;

    // The pass of `width` tokens from staged.cursor (reaching the prompt end when `final_candidate`) is cut at the
    // lane's exact tap `tap` (`split_frontier`). As a pair window it runs whole (`split_frontier` reset), writing the
    // state of the tap due there into the room reserved for it, or with nothing due there; without room it stays cut.
    void plan(const HybridLaneState& lane, const RequestControl::Prefill& staged, std::uint32_t tap,
              std::uint32_t width, bool final_candidate, std::optional<std::uint32_t>& split_frontier) {
        if (!qualifies(lane, staged, tap, width, final_candidate)) { return; }
        const std::optional<ProgramImpl::HybridTapDue> due =
            program_.hybrid_tap_due(sequence_, tap, staged.prompt_tokens, false);
        if (!due) {
            (void)program_.hybrid_tap_due(sequence_, tap, staged.prompt_tokens); // the cut's bookkeeping
            split_frontier.reset();
            return;
        }
        bool no_room = false;
        tap_         = program_.hybrid_reserve_tap(sequence_, tap, due->boundary, true, no_room);
        // Every slot may still hold one of the previous request's snapshots whose Host copy is landing (none may give
        // its Device copy up yet): the copies that landed are published (non-blocking) and the room asked for again
        // (2026-11-17, 27B: without it 13 of 48 opener turns found no room at once and fell back to the cut).
        if (!tap_ && no_room) {
            program_.hybrid_->poll();
            tap_ = program_.hybrid_reserve_tap(sequence_, tap, due->boundary, true, no_room);
        }
        if (tap_) {
            (void)program_.hybrid_tap_due(sequence_, tap, staged.prompt_tokens); // its bookkeeping
            due_ = due;
            split_frontier.reset();
            schedule_.pair_tap_frontier = tap;
            schedule_.pair_tap_slot     = program_.state_store->physical_slot(tap_->image);
        }
    }

    // After the pass, which wrote the reserved tap's image: it is published as the cut's capture after its head pass
    // would be (hybrid_capture_tap's checks, then hybrid_after_prefill_chunk's retry bookkeeping).
    void publish() {
        if (!tap_) { return; }
        const HybridPendingTap reserved = *tap_;
        tap_.reset();
        program_.hybrid_lanes_[sequence_.lane].tap_retry = false;
        if (reserved.frontier <= sequence_.text_kv_valid && program_.dflash_ring_whole(sequence_, reserved.frontier)) {
            program_.hybrid_publish_reserved(sequence_, reserved, due_->retry_only);
        } else {
            program_.hybrid_release_reserved(sequence_, reserved);
            if (!due_->retry_only) { ++program_.hybrid_->counters().taps_skipped; }
        }
    }

private:
    // Whether the pass may run as a pair window at `tap`: a tail of 2-8 tokens past it (the generation opener's), a
    // head of two or more, no other exact tap in the tail, one text window (no Vision).
    [[nodiscard]] bool qualifies(const HybridLaneState& lane, const RequestControl::Prefill& staged, std::uint32_t tap,
                                 std::uint32_t width, bool final_candidate) const {
        if (!testing::pair_windows() || !final_candidate || staged.vision ||
            width > program_.idle_prefill_width || tap <= staged.cursor + 1U || tap + 2U > staged.prompt_tokens ||
            staged.prompt_tokens - tap > kPairTailTokens) {
            return false;
        }
        for (std::size_t i = lane.next_tap; i < lane.taps.size(); ++i) {
            const runtime::prefix_cache::PlannedTap& planned = lane.taps[i];
            if (planned.placement == runtime::prefix_cache::TapPlacement::Exact && planned.position > tap &&
                planned.position < staged.prompt_tokens) {
                return false;
            }
        }
        return true;
    }

    ProgramImpl& program_;
    SequenceState& sequence_;
    execution::PrefillContext& schedule_;
    std::optional<HybridPendingTap> tap_;
    std::optional<ProgramImpl::HybridTapDue> due_;
};

} // namespace

PrefillProgress ProgramImpl::advance_prefill(SequenceHandle handle,
                                             runtime::ExecutionTiming* timing,
                                             runtime::TokenMaskProvider* masks) {
    if (!valid_sequence(handle)) { throw std::logic_error("prefill has a stale lane"); }
    const auto lane = ContractAccess::lane(handle).value;
    require_unit(lane, ExecutionUnitKind::Prefill);
    auto& state = sequences[lane];
    const auto permit = *requests[lane].permit;
    ensure_sequence_kv_mapped(state, permit.main_frontier, permit.backend_frontier);
    set_device_i32(io.text_kv_table_row, text_kv_addresses->bound_row(state.kv->text));
    select_loop_depth(std::span<const std::uint32_t>(&lane, 1));
    if (state.kv->backend) {
        set_device_i32(io.backend_kv_table_row,
                       backend_kv_addresses->bound_row(*state.kv->backend));
    }
    grammar_dead_positions[0] = 0;
    // The step that samples the first output token writes its sampling config (the grammar's mask, the reasoning
    // ban) just before the sampler, behind the final pass's forward: the mask waits for a grammar still compiling
    // (PUB-46), which then overlaps the whole prompt, its last pass included. Until 2026-11-08 the config was written
    // before the step's passes, so a prompt of one pass (or the last pass of any) overlapped nothing.
    if (requests[lane].prefill && permit.main_frontier >= requests[lane].prefill->prompt_tokens &&
        masks && (masks->constrained(0) || masks->reasoning_ban(0).active())) {
        prefill_first_sample_ = [this, lane, masks] {
            auto& config       = static_cast<qwen3_5::PrefillRoundHost*>(round_host->data())->sampling;
            config             = requests[lane].sampling_host;
            config.mask        = fill_grammar_mask(masks, 0, {});
            bind_reasoning_ban(masks, 0, config);
            Tensor config_lane = sampling_config.slice(1, static_cast<std::int32_t>(lane), 1);
            upload_pinned(config_lane.data, &config, sizeof(config), device.stream);
        };
    }
    // The step samples once (its final pass, or the zero-suffix sample), so the hook runs at most once.
    struct ClearHook {
        std::function<void()>& hook;
        ~ClearHook() { hook = nullptr; }
    } clear_hook{prefill_first_sample_};
    // Taps this unit publishes (one taken at a chunk boundary, or a deferred one whose anchor block the unit
    // committed): a queued request coalesced onto this prefill can resume from one, so the Engine re-runs admission.
    const std::uint64_t taps = hybrid_ ? hybrid_->counters().taps_created : 0U;
    // The Engine's count of the prompt (RequestControl::Prefill::reported): the unit computes [before, before + n); the
    // positions past `reported` are the request's (a restart's source past it counts the positions between as well,
    // which the admitted summary holds as computed), the rest are a restarted cut prompt's recut positions.
    const std::uint32_t before   = requests[lane].prefill ? requests[lane].prefill->cursor : 0U;
    const std::uint32_t reported = requests[lane].prefill ? requests[lane].prefill->reported : 0U;
    auto progress                = wrap_prefill(lane, advance_prefill_raw(lane, timing));
    progress.snapshot_published  = hybrid_ && hybrid_->counters().taps_created != taps;
    RequestControl& request      = requests[lane];
    progress.ablation_restart    = request.ablation_restart;
    const std::uint32_t end      = before + progress.processed_prompt_tokens;
    const std::uint32_t newly    = std::max(end, reported) - reported;
    progress.recut_prompt_tokens = progress.processed_prompt_tokens > newly ? progress.processed_prompt_tokens - newly : 0U;
    progress.processed_prompt_tokens = newly;
    if (request.prefill) {
        RequestControl::Prefill& staged = *request.prefill;
        staged.reported                 = std::max(end, reported);
        if (request.ablation_restart) {
            progress.rewound_prompt_tokens = staged.reported - staged.admitted;
            staged.reported                = staged.admitted;
        }
    }
    if (!progress.complete) {
        const SequenceState& sequence = sequences[lane];
        if (std::int32_t* const flag = sequence.kv ? decoder->text_kv.unpackable(text_kv_addresses->bound_row(sequence.kv->text)) : nullptr;
            flag != nullptr && runtime::testing::take_unpackable_prompt_fault()) {
            *flag = 1;
        }
        settle_unit(lane);
    }
    return progress;
}

runtime::PrefillStepResult
ProgramImpl::advance_prefill_raw(std::uint32_t lane, runtime::ExecutionTiming* failed_timing) {
    if (lane >= max_concurrency) { throw std::out_of_range("request lane is out of range"); }
    return advance_prefill(active_sequence(lane), requests[lane], failed_timing);
}

runtime::ExecutionTiming ProgramImpl::resolve_prefill_raw(std::uint32_t lane, bool terminal,
                                                          runtime::ExecutionTiming* failed_timing) {
    if (lane >= max_concurrency) { throw std::out_of_range("request lane is out of range"); }
    if (requests[lane].pending.kind != PendingKind::Begin) {
        throw std::logic_error("prefill resolution requires a pending prefill token");
    }
    return resolve_non_speculative_pending(active_sequence(lane), requests[lane], 1, terminal,
                                           std::nullopt, failed_timing);
}

runtime::ExecutionTiming ProgramImpl::resolve_pending_raw(
    std::span<const std::uint32_t> lanes, std::span<const std::uint32_t> accepted_tokens,
    std::span<const std::uint8_t> terminal, std::span<const std::uint8_t> discarded,
    std::span<const std::optional<std::uint32_t>> prefix_execution_splits,
    runtime::ExecutionTiming* failed_timing) {
    runtime::ExecutionTimingRecorder timing(runtime::ExecutionTimingPhase::Post, failed_timing);
    if (lanes.empty() || lanes.size() > max_concurrency || accepted_tokens.size() != lanes.size() ||
        terminal.size() != lanes.size() || discarded.size() != lanes.size() ||
        prefix_execution_splits.size() != lanes.size()) {
        throw std::invalid_argument("pending batch resolution has inconsistent membership");
    }
    // A constrained row's draws follow exactly the tokens the output policy accepted.
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        if (lanes[row] >= max_concurrency) { continue; }
        RequestControl& request = requests[lanes[row]];
        if (request.constraint_round.empty()) { continue; }
        const std::size_t accepted = discarded[row] ? 0U : accepted_tokens[row];
        if (accepted > request.constraint_round.size()) {
            throw std::logic_error("constrained row accepted more tokens than it drew");
        }
        request.constraint_trace.insert(
            request.constraint_trace.end(),
            std::make_move_iterator(request.constraint_round.begin()),
            std::make_move_iterator(request.constraint_round.begin() +
                                    static_cast<std::ptrdiff_t>(accepted)));
        request.constraint_round.clear();
    }

    // Prompts' first tokens: one lane's prefill, or a prefill group's lanes (advance_prefill_group), each row a Begin.
    if (lanes.front() < max_concurrency && requests[lanes.front()].pending.kind == PendingKind::Begin) {
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            const std::uint32_t lane = lanes[row];
            if (lane >= max_concurrency || requests[lane].lifecycle != Lifecycle::Pending ||
                requests[lane].pending.kind != PendingKind::Begin) {
                throw std::logic_error("prefill pending token no longer matches Program state");
            }
            if (discarded[row]) {
                if (accepted_tokens[row] != 0 || !terminal[row]) {
                    throw std::logic_error("discarded prefill pending decision is invalid");
                }
                clear_lane(active_sequence(lane), requests[lane]);
            } else {
                timing.pause();
                timing.include(resolve_non_speculative_pending(
                    active_sequence(lane), requests[lane], accepted_tokens[row], terminal[row] != 0,
                    prefix_execution_splits[row], failed_timing));
                timing.resume_post();
            }
        }
        return timing.finish();
    }

    if (speculative_backend == SpeculativeBackend::None) {
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            const std::uint32_t lane = lanes[row];
            if (lane >= max_concurrency || requests[lane].lifecycle != Lifecycle::Pending ||
                requests[lane].pending.kind != PendingKind::Ordinary) {
                throw std::logic_error("ordinary pending batch no longer matches Program state");
            }
            if (discarded[row]) {
                clear_lane(active_sequence(lane), requests[lane]);
            } else {
                timing.pause();
                timing.include(resolve_non_speculative_pending(
                    active_sequence(lane), requests[lane], accepted_tokens[row], terminal[row] != 0,
                    prefix_execution_splits[row], failed_timing));
                timing.resume_post();
            }
        }
        // Offloaded experts: the round's cache update, once its commit is enqueued.
        if (offload) { offload->settle(device.stream); }
        return timing.finish();
    }

    if (!replay_fold) {
        throw std::logic_error("speculative pending batch has no ReplaySSM records");
    }

    std::array<ops::GdnReplayFoldRow, kMaximumConcurrency> fold_rows{};
    std::array<std::int32_t, kMaximumConcurrency> hidden_selectors{};
    bool needs_hidden_correction = false;
    // One speculative round produced every pending row, at one verify width.
    const std::uint32_t verify_drafts =
        lanes.front() < max_concurrency ? requests[lanes.front()].pending.verify_drafts : 0U;
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        const std::uint32_t lane = lanes[row];
        if (lane >= max_concurrency || requests[lane].lifecycle != Lifecycle::Pending ||
            requests[lane].pending.kind != PendingKind::Speculative) {
            throw std::logic_error("speculative pending batch no longer matches Program state");
        }
        const PendingCandidate& pending = requests[lane].pending;
        if (pending.verify_drafts == 0 || pending.verify_drafts != verify_drafts) {
            throw std::logic_error("speculative pending batch mixes verify widths");
        }
        const SequenceState& sequence   = active_sequence(lane);
        if (sequence.execution_frontier != pending.base_E ||
            sequence.ledger_frontier != pending.base_S ||
            sequence.ledger.size() != pending.base_S ||
            sequence.ledger_splits.size() != pending.base_S ||
            sequence.text_kv_valid != pending.base_E ||
            (speculative_backend == SpeculativeBackend::Mtp &&
             sequence.mtp_kv_valid != pending.base_E) ||
            (is_masked_draft_backend(speculative_backend) &&
             sequence.dflash_context_frontier != pending.base_E)) {
            throw std::logic_error("speculative pending row is not at its recorded base");
        }
        const std::uint32_t committed = discarded[row] ? 0U : accepted_tokens[row];
        if ((discarded[row] && accepted_tokens[row] != 0) ||
            (!discarded[row] && (committed == 0 || committed > pending.produced ||
                                 (!terminal[row] && committed != pending.produced)))) {
            throw std::logic_error("speculative pending row has an invalid committed prefix");
        }
        const StateImageSelectors selectors = state_selectors(sequence);
        fold_rows[row] =
            ops::GdnReplayFoldRow{.source_state_slot      = selectors.source,
                                  .destination_state_slot = selectors.destination,
                                  .commit_columns         = static_cast<std::int32_t>(committed)};
        const bool partial_terminal =
            !discarded[row] && terminal[row] && committed < pending.produced;
        hidden_selectors[row] =
            static_cast<std::int32_t>(partial_terminal ? committed - 1U : pending.produced - 1U);
        needs_hidden_correction = needs_hidden_correction || partial_terminal;
    }

    const auto tail_started = Clock::now();
    try {
        timing.resume_submit();
        round_replay_fold(verify_drafts)
            .execute(std::span<const ops::GdnReplayFoldRow>(fold_rows.data(), lanes.size()),
                     device.stream);

        // Sparse acceptance (DFlash2, sampled MTP drafts) and every tree round's acceptance (draft trees, n-gram
        // trees, whatever the backend) read counts but leave them to the commit. Publish only the prefix licensed by
        // the Frontend.
        const bool mtp        = speculative_backend == SpeculativeBackend::Mtp;
        const bool sparse_mtp = mtp && execution_schedule.sampled_mtp_drafts;
        const bool sparse     = is_sparse_draft_backend(speculative_backend) || sparse_mtp;
        {
            for (std::size_t row = 0; row < lanes.size(); ++row) {
                if (discarded[row] || !requests[lanes[row]].sampling_host.token_counts ||
                    !(sparse || requests[lanes[row]].pending.tree_acceptance)) {
                    continue;
                }
                const auto count = static_cast<std::int32_t>(accepted_tokens[row]);
                const Tensor licensed =
                    mtp ? io.mtp_decode->narrowed(verify_drafts, neural_draft_window).licensed_tokens
                        : io.dflash_decode->narrowed(verify_drafts).licensed_tokens;
                Tensor ids = licensed.slice(1, static_cast<std::int32_t>(row), 1).slice(0, 0, count).view({count});
                Tensor counts =
                    token_counts.slice(1, static_cast<std::int32_t>(lanes[row]), 1)
                        .view({dimension(parameters.model.resources().public_token_count)});
                ops::increment_token_counts(ids, counts, device.stream);
            }
        }

        if (needs_hidden_correction) {
            const auto batch = static_cast<std::int32_t>(lanes.size());
            Tensor selector_tensor;
            Tensor hidden;
            Tensor selected;
            Tensor destinations;
            if (speculative_backend == SpeculativeBackend::Mtp && io.mtp_decode) {
                const qwen3_5::MtpDecodeState frame =
                    io.mtp_decode->narrowed(verify_drafts, neural_draft_window);
                selector_tensor                = frame.current_extents.slice(0, 0, batch);
                hidden                         = frame.target_hidden.slice(2, 0, batch);
                selected     = frame.target_continuation_hidden.slice(1, 0, batch);
                destinations = frame.state_destination_slots.slice(0, 0, batch);
            } else if (is_masked_draft_backend(speculative_backend) && io.dflash_decode) {
                const qwen3_5::DFlashDecodeState frame = io.dflash_decode->narrowed(verify_drafts);
                selector_tensor                   = frame.proposal_extents.slice(0, 0, batch);
                hidden                            = frame.target_hidden.slice(2, 0, batch);
                selected     = frame.target_continuation_hidden.slice(1, 0, batch);
                destinations = frame.state_destination_slots.slice(0, 0, batch);
            } else {
                throw std::logic_error("partial speculative commit has no target frame");
            }
            upload_pinned(selector_tensor.data, hidden_selectors.data(), lanes.size() * sizeof(std::int32_t), device.stream);
            ops::speculative_select_accepted_hidden(hidden, selector_tensor, selected,
                                                    device.stream);
            ops::scatter(selected, destinations, state_images->continuation_hidden_store(),
                         device.stream);
        }

        // A terminal DFlash row appends its context through the pinned DFlash ingress, which the
        // next round's submission rewrites; only that path needs the host to wait here.
        bool host_ingress_in_flight = false;
        if (is_masked_draft_backend(speculative_backend)) {
            std::array<std::uint32_t, kMaximumConcurrency> append_lanes{};
            std::array<std::uint32_t, kMaximumConcurrency> append_starts{};
            std::array<std::uint32_t, kMaximumConcurrency> append_counts{};
            std::size_t append_size = 0;
            for (std::size_t row = 0; row < lanes.size(); ++row) {
                if (!discarded[row] && terminal[row]) {
                    append_lanes[append_size]  = lanes[row];
                    append_starts[append_size] = requests[lanes[row]].pending.base_E;
                    append_counts[append_size] = accepted_tokens[row];
                    ++append_size;
                }
            }
            if (append_size != 0) {
                enqueue_dflash_context_append(
                    std::span<const std::uint32_t>(append_lanes.data(), append_size),
                    std::span<const std::uint32_t>(append_starts.data(), append_size),
                    std::span<const std::uint32_t>(append_counts.data(), append_size));
                host_ingress_in_flight = true;
            }
        }

        if (host_ingress_in_flight) {
            timing.begin_wait();
            device.synchronize();
            timing.end_wait();
        } else {
            // Every later consumer of the folded state is ordered behind the fold on this stream,
            // and the host reads nothing the fold writes. Submit it now so it overlaps the next
            // round's host preparation instead of waiting for that submission.
            device.flush();
        }
        work.reset();
    } catch (...) {
        try {
            device.synchronize();
        } catch (...) {}
        work.reset();
        clear_execution_failure_lanes(lanes);
        throw;
    }

    const double tail_seconds = std::chrono::duration<double>(Clock::now() - tail_started).count();
    const double tail_share   = tail_seconds / static_cast<double>(lanes.size());
    const std::uint32_t width = verify_drafts + 1U;
    try {
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            SequenceState& sequence = active_sequence(lanes[row]);
            RequestControl& request = requests[lanes[row]];
            if (discarded[row]) {
                clear_lane(sequence, request);
                continue;
            }

            const PendingCandidate pending = request.pending;
            const std::uint32_t committed  = accepted_tokens[row];
            const TokenId* token_base =
                speculative_backend == SpeculativeBackend::Mtp
                    ? mtp_host_egress->licensed_tokens.data() + row * width
                    : dflash_host_egress->licensed_tokens.data() + row * width;
            sequence.ledger.insert(sequence.ledger.end(), token_base, token_base + committed);
            commit_generated_splits(sequence, pending.base_S,
                                    std::span<const TokenId>(token_base, committed),
                                    prefix_execution_splits[row]);
            sequence.execution_frontier = pending.base_E + committed;
            sequence.ledger_frontier    = pending.base_S + committed;
            sequence.text_kv_valid      = sequence.execution_frontier;
            sequence.tail_hidden_valid  = true;

            if (speculative_backend == SpeculativeBackend::Mtp) {
                sequence.mtp_kv_valid = sequence.execution_frontier;
                if (terminal[row]) {
                    sequence.mtp_draft_count = 0;
                } else {
                    // The round's proposal limit (a chained round's draft length; else its every
                    // step): drafts past it were not proposed (their words are stale).
                    const std::int32_t next  = std::min(mtp_host_egress->next_extents[row],
                                                        mtp_host_ingress->proposal_limits[row]);
                    sequence.mtp_draft_count = static_cast<std::uint32_t>(std::max(next, 0));
                    sequence.mtp_draft_proposals = execution_schedule.sampled_mtp_drafts;
                    for (std::uint32_t step = 0; step < sequence.mtp_draft_count; ++step) {
                        const std::size_t at = step * max_concurrency + row;
                        sequence.mtp_drafts[step] = mtp_host_egress->next_drafts[at];
                        // Without the confidence schedule the round writes no probabilities.
                        sequence.mtp_draft_probabilities[step] =
                            execution_schedule.mtp_draft_confidence ? mtp_host_egress->next_probabilities[at] : 1.0F;
                        if (sequence.mtp_draft_proposals) {
                            std::copy_n(mtp_host_egress->next_candidates.begin() +
                                            static_cast<std::ptrdiff_t>(at * kMtpSparseSlots),
                                        kMtpSparseSlots, sequence.mtp_draft_candidates[step].begin());
                            std::copy_n(mtp_host_egress->next_q.begin() + static_cast<std::ptrdiff_t>(at * kMtpSparseSlots),
                                        kMtpSparseSlots, sequence.mtp_draft_q[step].begin());
                            if (mtp_tree_rounds) {
                                std::copy_n(mtp_host_egress->next_scores.begin() +
                                                static_cast<std::ptrdiff_t>(at * kMtpSampledDraftRanks),
                                            kMtpSampledDraftRanks, sequence.mtp_draft_scores[step].begin());
                            }
                        }
                    }
                }
            } else {
                sequence.dflash_context_frontier =
                    terminal[row] ? sequence.execution_frontier : pending.base_E;
            }

            commit_sequence_kv(sequence, sequence.text_kv_valid, backend_kv_valid(sequence));
            trim_sequence_kv(sequence, sequence.text_kv_valid, backend_kv_valid(sequence));
            if (terminal[row]) {
                request.lifecycle = Lifecycle::Finishable;
            } else {
                request.lifecycle = Lifecycle::Active;
            }
            request.pending = {};
            request.timings.decode_seconds += tail_seconds;
            request.timings.decode_share_seconds += tail_share;
        }
    } catch (...) {
        clear_execution_failure_lanes(lanes);
        throw;
    }
    // Offloaded experts: the round's cache update, once its commit is enqueued.
    if (offload) { offload->settle(device.stream); }
    return timing.finish();
}

PromptReadout ProgramImpl::read_prompt_frontier(const Tensor& hidden,
                                                std::span<const TokenId> tokens, bool adapted) {
    if (tokens.empty() || tokens.size() > kMaximumReadoutTokens) {
        throw std::invalid_argument("prompt readout names an invalid token count");
    }
    const auto count = static_cast<std::int32_t>(tokens.size());
    const std::int32_t public_tokens =
        execution::dimension(parameters.model.resources().public_token_count);
    work.reset();
    Tensor logits = io.logits.slice(1, 0, 1);
    if (execution_schedule.lossless) {
        execution::lossless_head(hidden, parameters.text.output_head.weight, logits, work, device.stream);
    } else {
        execution::project(hidden, parameters.text.output_head, logits, work, device.stream);
        add_head_lora(parameters.call_head_lora(adapted), hidden, logits, work, device.stream);
    }
    Tensor ids         = work.alloc(DType::I32, {count, 1});
    Tensor logprobs    = work.alloc(DType::FP32, {count, 1});
    Tensor top_id      = work.alloc(DType::I32, {1, 1});
    Tensor top_logprob = work.alloc(DType::FP32, {1, 1});
    CUDA_CHECK(cudaMemcpyAsync(ids.data, tokens.data(), ids.bytes(), cudaMemcpyHostToDevice,
                               device.stream));
    ops::target_logprobs(logits, ids, public_tokens, logprobs, device.stream);
    ops::top_logprobs(logits, public_tokens, top_id, top_logprob, device.stream);
    PromptReadout readout;
    readout.logprobs.resize(tokens.size());
    CUDA_CHECK(cudaMemcpyAsync(readout.logprobs.data(), logprobs.data, logprobs.bytes(),
                               cudaMemcpyDeviceToHost, device.stream));
    CUDA_CHECK(cudaMemcpyAsync(&readout.top_token, top_id.data, sizeof(TokenId),
                               cudaMemcpyDeviceToHost, device.stream));
    CUDA_CHECK(cudaMemcpyAsync(&readout.top_logprob, top_logprob.data, sizeof(float),
                               cudaMemcpyDeviceToHost, device.stream));
    device.synchronize();
    work.reset();
    return readout;
}

runtime::PrefillStepResult ProgramImpl::advance_prefill(SequenceState& sequence,
                                                        RequestControl& request,
                                                        runtime::ExecutionTiming* failed_timing) {
    runtime::ExecutionTimingRecorder timing(runtime::ExecutionTimingPhase::Submit, failed_timing);
    if (request.lifecycle != Lifecycle::Prefilling || !request.prefill) {
        throw std::logic_error("staged prefill step requires an active concurrent request");
    }
    if (request.ablation_restart) {
        throw std::logic_error("Qwen3.5: a lane the gate cut runs no prompt pass before the Engine pauses it");
    }

    RequestControl::Prefill& staged = *request.prefill;
    const runtime::BeginSummary summary{.prompt_tokens        = staged.prompt_tokens,
                                        .reused_prompt_tokens = staged.admitted,
                                        .prefix_reuse_path    = staged.reuse};
    std::uint32_t processed_prompt_tokens = 0;
    const auto started                    = Clock::now();
    try {
        if (staged.vision && workspace_plan.vision && staged.cursor < staged.prompt_tokens && other_lane_generating(sequence.lane) &&
            staged.vision->encode_ahead(staged.cursor, std::min(idle_prefill_width, staged.prompt_tokens - staged.cursor))) {
            mark_workspace_usage(workspace_plan.vision->capacity_bytes);
            timing.begin_wait();
            device.synchronize();
            timing.end_wait();
            staged.elapsed_seconds += std::chrono::duration<double>(Clock::now() - started).count();
            return runtime::PrefillStepResult{.summary = summary, .timing = timing.finish()};
        }
        // The prompt's last position samples output step 0 (descriptor column 0).
        const ConstraintRow constraint = constraint_row(sequence.lane);
        stage_constraint_columns(std::span<const ConstraintRow>(&constraint, 1), 1);
        StateImageSelectors selectors = state_selectors(sequence);
        // Hybrid prefix cache taps (docs/maintainer/hybrid-prefix-cache-spec.md §7.1): an exact tap
        // splits the chunk at its frontier; any chunk boundary may realize a flexible tap, so the
        // continuation hidden is kept while the lane has taps left.
        const HybridLaneState* hybrid_lane =
            hybrid_ && sequence.lane < max_concurrency ? &hybrid_lanes_[sequence.lane] : nullptr;
        const auto hybrid_taps_left = [&]() {
            return hybrid_lane != nullptr && hybrid_lane->active && hybrid_lane->publish &&
                   hybrid_lane->next_tap < hybrid_lane->taps.size();
        };
        const auto next_hybrid_split = [&]() -> std::optional<std::uint32_t> {
            // Without free cache resume prefill splits only on the chunk grid.
            if (!hybrid_taps_left() || execution_schedule.grid_cache) { return std::nullopt; }
            for (std::size_t tap = hybrid_lane->next_tap; tap < hybrid_lane->taps.size(); ++tap) {
                const runtime::prefix_cache::PlannedTap& planned = hybrid_lane->taps[tap];
                if (planned.placement == runtime::prefix_cache::TapPlacement::Exact &&
                    planned.position > staged.cursor) {
                    return planned.position;
                }
            }
            return std::nullopt;
        };
        Tensor rewrite_capture_hidden;
        Tensor* rewrite_capture_hidden_ptr = nullptr;
        if (hybrid_taps_left()) {
            rewrite_capture_hidden = state_images->continuation_hidden_slot(selectors.destination);
            rewrite_capture_hidden_ptr = &rewrite_capture_hidden;
        }
        // A pass may be as wide as the step (idle_prefill_width is prefill_chunk unless
        // idle-wide-prefill planned a wider one); the step's nominal width bounds each pass.
        execution::PrefillContext schedule_state{
            {device, parameters, work, *state_images,
             replay_records ? &*replay_records : nullptr, io, prefill_hidden, idle_prefill_width,
             proposal_head, execution_schedule},
            text_kv_view(sequence),
            mtp_kv_view(sequence),
            decoder->text_kv,
            decoder->mtp_cache(),
            dflash ? &*dflash : nullptr,
            staged.cursor,
            static_cast<const ops::SamplingConfig*>(
                sampling_config.slice(1, static_cast<std::int32_t>(sequence.lane), 1).data),
            rewrite_capture_hidden_ptr,
            selectors.source,
            selectors.destination,
            staged.initial_mtp_extent,
            0,
            dflash_prefill_host_ingress};
        schedule_state.rope_delta        = sequence.rope_delta; // by name: see PrefillContext
        schedule_state.prefill_gpu_timer = &prefill_gpu_timer_;
        schedule_state.before_first_sample = &prefill_first_sample_;
        schedule_state.last_rows_only      = true; // YC-01: a generation prompt
        schedule_state.ablate_cut_call     = prompt_cut_call(sequence.lane);
        // A single-row prompt readout is taken on the logits the first token's head projects (the pass that samples
        // it, or the zero-suffix sample), before the constraint mask; the pinned slot is the Program's. A head that
        // does not cover it leaves the slot unenqueued; the readout then projects the saved hidden row (candidates RX-60).
        const bool wants_readout = request.base && !request.base->readout_tokens.empty();
        PromptReadoutSlot readout_slot;
        if (wants_readout) {
            readout_slot = arm_prompt_readout(static_cast<qwen3_5::PrefillRoundHost*>(round_host->data())->readout,
                                              request.base->readout_tokens);
            schedule_state.readout = &readout_slot;
        }
        // The first pass after a Host restore waits for each layer's copies (hybrid spec §6.5).
        // The chunk function takes the events itself: they are a view into the landing batch, and
        // the KV commits between chunks (the MTP bridge's among them) poll the cache, which frees
        // a batch that has landed. A landed batch yields no events; its copies are complete.
        schedule_state.take_layer_ready = [this, lane = sequence.lane] {
            return hybrid_take_restore_layers(lane);
        };

        if (staged.mtp_bridge == MtpBridgeMode::BeforeSuffix) {
            if (staged.cursor != staged.base || staged.base == 0 ||
                staged.cursor >= staged.prompt_tokens) {
                throw std::logic_error("staged MTP bridge is outside the reusable suffix");
            }
            mark_workspace_usage(workspace_plan.mtp_prefill);
            const Tensor& previous_hidden = sequence.tail_hidden;
            const execution::MtpBridgeInput bridge{
                .previous_hidden = &previous_hidden,
                .position        = checked_i32(staged.base - 1, "MTP bridge position"),
                .rope_position   = prompt_rope_position(staged.prompt, staged.base - 1),
            };
            if (staged.vision) {
                execution::mtp_bridge_multimodal(schedule_state, staged.prompt, *staged.vision,
                                                 bridge);
            } else {
                Tensor bridge_token = io.mtp->target_input_ids.slice(0, 0, 1);
                const TokenId token = staged.prompt.token_ids[staged.base];
                upload_pinned(bridge_token.data, &token, sizeof(token), device.stream);
                execution::mtp_bridge_and_propose(schedule_state, bridge_token, previous_hidden,
                                                  bridge.position, bridge.rope_position, false);
            }
            sequence.mtp_kv_valid = staged.base;
            commit_sequence_kv(sequence, sequence.text_kv_valid, sequence.mtp_kv_valid);
            staged.mtp_bridge = MtpBridgeMode::None;
        }

        if (staged.cursor < staged.prompt_tokens) {
            // idle-wide-prefill: the step takes the width its permit reserved (request_plan.cpp
            // prefill_step_tokens), ending where a chunk-wide prefill would take the lane's next
            // flexible prefix-cache tap; a lane that began generating since the reservation keeps
            // it to one chunk. Without the fast path the step is one chunk.
            std::uint32_t width = prefill_chunk;
            if (idle_prefill_width > prefill_chunk && request.permit &&
                request.permit->kind == ExecutionUnitKind::Prefill &&
                request.permit->main_frontier > staged.cursor + prefill_chunk &&
                !other_lane_generating(sequence.lane)) {
                width = hybrid_wide_step_limit(
                    sequence.lane, staged.cursor, staged.prompt_tokens,
                    std::min(request.permit->main_frontier - staged.cursor, idle_prefill_width));
            }
            const std::uint32_t nominal = std::min(width, staged.prompt_tokens - staged.cursor);
            mark_workspace_usage(staged.prepare_mtp ? workspace_plan.mtp_prefill
                                                    : workspace_plan.text_prefill);
            if (is_masked_draft_backend(speculative_backend)) {
                mark_workspace_usage(workspace_plan.dflash_context);
            }
            std::uint32_t remaining          = nominal;
            std::uint32_t final_chunk_tokens = 0;
            bool finalized                   = false;
            while (remaining != 0) {
                schedule_state.text_kv_base           = staged.cursor;
                selectors                             = state_selectors(sequence);
                schedule_state.state_source_slot      = selectors.source;
                schedule_state.state_destination_slot = selectors.destination;
                schedule_state.dflash_kv_table_row =
                    sequence.kv->backend ? backend_kv_addresses->bound_row(*sequence.kv->backend)
                                         : 0;
                const std::optional<std::uint32_t> hybrid_split = next_hybrid_split();
                if (hybrid_taps_left()) {
                    rewrite_capture_hidden =
                        state_images->continuation_hidden_slot(selectors.destination);
                    schedule_state.rewrite_checkpoint_hidden = &rewrite_capture_hidden;
                } else {
                    schedule_state.rewrite_checkpoint_hidden = nullptr;
                }

                const bool final_candidate = staged.cursor + remaining == staged.prompt_tokens;
                std::optional<std::uint32_t> split_frontier;
                // Without a prefix cache, rewrite execution frontiers split prefill as replay
                // does. The prefix cache keys resume points by content and splits only at its own
                // exact taps: each rewrite split would be a whole extra pass for nothing.
                const auto& rewrite_frontiers = staged.prompt.identity.rewrite_execution_frontiers;
                const auto rewrite_split =
                    hybrid_lane != nullptr && hybrid_lane->active
                        ? rewrite_frontiers.end()
                        : std::upper_bound(rewrite_frontiers.begin(), rewrite_frontiers.end(),
                                           staged.cursor);
                if (rewrite_split != rewrite_frontiers.end() &&
                    (!split_frontier || *rewrite_split < *split_frontier)) {
                    split_frontier = *rewrite_split;
                }
                if (hybrid_split && (!split_frontier || *hybrid_split < *split_frontier)) {
                    split_frontier = *hybrid_split;
                }
                // --dynamic-ablation: the pass probes the user messages' ends inside it the gate has not read (at most
                // kGateProbeColumns: a pass holding more ends after the last it probes), and the gate reads them before
                // the pass reads its final hidden (a cut ends it there: ablation_restart).
                std::uint32_t pass_end = staged.cursor + std::min(remaining, idle_prefill_width);
                if (split_frontier && *split_frontier > staged.cursor) { pass_end = std::min(pass_end, *split_frontier); }
                if (const std::optional<std::uint32_t> stop = ablation_probe(request, staged.cursor, pass_end)) {
                    split_frontier = *stop;
                    pass_end       = *stop;
                }
                execution::GateProbeTap probe;
                std::function<bool()> decide;
                schedule_state.gate_probe  = nullptr;
                schedule_state.gate_decide = nullptr;
                if (!gate_probe_columns_.empty()) {
                    gate_probe_rows_.assign(gate_->layers.size(), 0);
                    probe.out     = *gate_probe_;
                    probe.layers  = gate_taps_;
                    probe.columns = gate_probe_columns_;
                    probe.rows    = &gate_probe_rows_;
                    if (gate_untrimmed_) { probe.untrimmed = *gate_untrimmed_; }
                    decide        = [this, &request, &probe] { return ablation_read(request, probe.captured()); };
                    schedule_state.gate_probe  = &probe;
                    schedule_state.gate_decide = &decide;
                }
                execution::PrefillChunkResult result;
                timing.pause();
                // Offloaded experts: the pass's route (streamed, split) from its expected width, the
                // one TextContext::prefill_impl takes (the chunk, cut at the split frontier).
                execution::OffloadedCall offload_call;
                const std::uint32_t pass_begin = staged.cursor;
                // YE-01 (Ignis #506): a DFlash2 drafter whose layers are all local reads only the last
                // `window` positions of its ring, at the prompt end and at every snapshot this prompt may
                // take. The earliest such read after this pass begins bounds what the pass must project:
                // exact taps at their position, flexible ones no earlier than their position or the
                // last chunk's start (hybrid_after_prefill_chunk realizes them at a boundary), rewrite
                // frontiers. A read nothing planned (a coalescing tap, a lane that ends mid-prompt) finds
                // the ring not whole and captures nothing (dflash_ring_whole).
                schedule_state.dflash_context_floor = -1;
                if (const std::uint32_t window = dflash_ring_window(); window != 0 && !staged.vision) {
                    std::uint64_t read   = staged.prompt_tokens;
                    const auto consider = [&](std::uint64_t position) {
                        read = std::min<std::uint64_t>(read, std::max<std::uint64_t>(position, pass_begin + 1U));
                    };
                    if (hybrid_taps_left()) {
                        const std::uint32_t last_chunk =
                            staged.prompt_tokens > prefill_chunk ? staged.prompt_tokens - prefill_chunk : 0U;
                        for (std::size_t tap = hybrid_lane->next_tap; tap < hybrid_lane->taps.size(); ++tap) {
                            const runtime::prefix_cache::PlannedTap& planned = hybrid_lane->taps[tap];
                            const bool exact = planned.placement == runtime::prefix_cache::TapPlacement::Exact &&
                                               !execution_schedule.grid_cache;
                            consider(exact ? planned.position : std::min(planned.position, last_chunk));
                        }
                    }
                    if (rewrite_split != rewrite_frontiers.end()) { consider(*rewrite_split); }
                    schedule_state.dflash_context_floor = static_cast<std::int64_t>(read > window ? read - window : 0U);
                }
                // QK-02's pair window: a prompt's last pass cut at its exact tap may run whole, writing the tap's
                // state inside it (PairWindow).
                PairWindow pair_window(*this, sequence, schedule_state);
                // A pass of an undecided --dynamic-ablation request stays cut at the tap: a pair window would run it
                // past the ends it probes, or (no end before the tap) over an unread end past the tap, finishing the
                // prompt before the gate reads it (as the 35B's pair_ready).
                if (hybrid_split && split_frontier == hybrid_split && !request.ablation.undecided()) {
                    pair_window.plan(*hybrid_lane, staged, *hybrid_split, remaining, final_candidate, split_frontier);
                }
                if (offload) {
                    std::uint32_t expected = std::min(idle_prefill_width, remaining);
                    if (split_frontier && *split_frontier > pass_begin) {
                        expected = std::min(expected, *split_frontier - pass_begin);
                    }
                    offload_call = offload->begin_pass(device.stream, static_cast<std::int32_t>(expected));
                    schedule_state.offloaded_call = offload_call;
                }
                try {
                    if (staged.vision) {
                        if (!workspace_plan.vision) {
                            throw std::logic_error("active Vision prefill lost its workspace plan");
                        }
                        mark_workspace_usage(workspace_plan.vision->capacity_bytes);
                        result = execution::prefill_multimodal_chunk(schedule_state, staged.prompt,
                                                                     *staged.vision, remaining,
                                                                     split_frontier, final_candidate);
                    } else {
                        result = execution::prefill_text_chunk(
                            schedule_state, std::span<const TokenId>(staged.prompt.token_ids),
                            remaining, split_frontier, final_candidate);
                    }
                } catch (...) {
                    if (offload) { offload->abandon_pass(offload_call); }
                    throw;
                }
                schedule_state.gate_probe  = nullptr;
                schedule_state.gate_decide = nullptr;
                if (result.ablation_cut) {
                    // The gate cut the request: its prompt restarts with the cut (the Engine pauses the lane, whose
                    // resume binds by the cut's keys and prefills from there). Nothing of the pass is kept.
                    if (offload) { offload->abandon_pass(offload_call); }
                    timing.include(result.timing);
                    timing.resume_post();
                    ablation_restart(sequence.lane, request, pass_end);
                    staged.elapsed_seconds += std::chrono::duration<double>(Clock::now() - started).count();
                    return runtime::PrefillStepResult{
                        .summary                 = summary,
                        .processed_prompt_tokens = processed_prompt_tokens,
                        .timing                  = timing.finish(),
                    };
                }
                if (offload) {
                    // Synchronized: the expert error word, the lane's prompt routes and the cache.
                    offload->end_pass(device.stream, offload_call, ProgramOffload::PassKind::Prompt, sequence.lane,
                                      static_cast<std::int32_t>(result.processed_tokens), pass_begin,
                                      result.finalized, parameters.model.info().name,
                                      ProgramOffload::continuing_prompt(staged.base, staged.prompt_tokens));
                    // The prompt's last pass returns the stream's leases unless another lane prefills.
                    if (result.finalized && !other_lane_prefilling(sequence.lane)) {
                        offload->return_stream(device.stream);
                    }
                }
                timing.include(result.timing);
                timing.resume_post();
                if (result.processed_tokens == 0 || result.processed_tokens > remaining) {
                    throw std::logic_error("ordinary prefill chunk made invalid progress");
                }
                if (result.finalized && request.ablation.undecided()) {
                    throw std::logic_error("Qwen3.5: a prompt sampled before --dynamic-ablation's gate read its user "
                                           "messages' ends");
                }
                staged.cursor += result.processed_tokens;
                if (staged.vision) { staged.vision->release_read(staged.cursor); }
                processed_prompt_tokens += result.processed_tokens;
                remaining -= result.processed_tokens;
                if (request.ablation.cut()) { request.ablation.cut_tokens += result.processed_tokens; }
                final_chunk_tokens     = result.processed_tokens;
                sequence.text_kv_valid = staged.cursor;
                if (staged.prepare_mtp) { sequence.mtp_kv_valid = staged.cursor; }
                if (is_masked_draft_backend(speculative_backend)) {
                    sequence.dflash_context_frontier = staged.cursor;
                    // The ring's contiguous run now starts where this pass began projecting.
                    if (schedule_state.dflash_context_floor > static_cast<std::int64_t>(pass_begin)) {
                        sequence.dflash_ring_from = static_cast<std::uint32_t>(
                            std::min<std::int64_t>(schedule_state.dflash_context_floor, staged.cursor));
                    }
                }
                commit_sequence_kv(sequence, sequence.text_kv_valid, backend_kv_valid(sequence));

                copy_tail(sequence,
                          prefill_hidden.slice(
                              1, static_cast<std::int32_t>(result.processed_tokens) - 1, 1));
                sequence.tail_hidden_valid = true;
                pair_window.publish();
                if (hybrid_lane != nullptr && !result.finalized) {
                    hybrid_after_prefill_chunk(sequence, staged.cursor, staged.prompt_tokens);
                }

                finalized = result.finalized;
                if (finalized || remaining == 0) { break; }
            }

            if (!finalized) {
                if (staged.cursor == staged.prompt_tokens) {
                    throw std::logic_error("staged prefill reached the prompt without sampling");
                }
                staged.elapsed_seconds +=
                    std::chrono::duration<double>(Clock::now() - started).count();
                return runtime::PrefillStepResult{
                    .summary                 = summary,
                    .processed_prompt_tokens = processed_prompt_tokens,
                    .timing                  = timing.finish(),
                };
            }
            if (staged.cursor != staged.prompt_tokens) {
                throw std::logic_error("staged prefill sampled before the prompt frontier");
            }
            timing.resume_submit();
            copy_tail(sequence, prefill_hidden.slice(
                                    1, static_cast<std::int32_t>(final_chunk_tokens) - 1, 1));
        } else {
            mark_workspace_usage(workspace_plan.ordinary_round);
            if (!sequence.tail_hidden_valid) {
                throw std::logic_error("zero-suffix reuse has no target tail hidden");
            }
            if (prefill_first_sample_) { prefill_first_sample_(); }
            execution::sample_from_hidden(schedule_state, sequence.tail_hidden,
                                          checked_i32(staged.prompt_tokens, "sample position"),
                                          ops::kSamplePurposePrefill);
            set_device_i32(io.rope_pos, checked_i32(staged.prompt_tokens, "rope position") +
                                            sequence.rope_delta);
            if (staged.prepare_mtp) {
                if (staged.mtp_bridge != MtpBridgeMode::AfterExactHit) {
                    throw std::logic_error("zero-suffix MTP reuse has no exact-hit bridge");
                }
                mark_workspace_usage(workspace_plan.mtp_prefill);
                const auto bridge_rope =
                    prompt_rope_position(staged.prompt, staged.prompt_tokens - 1);
                execution::mtp_bridge_and_propose(
                    schedule_state, io.token, sequence.tail_hidden,
                    checked_i32(staged.prompt_tokens - 1, "MTP full-prefix bridge position"),
                    bridge_rope, staged.initial_mtp_extent != 0);
                sequence.mtp_kv_valid = staged.prompt_tokens;
                commit_sequence_kv(sequence, sequence.text_kv_valid, sequence.mtp_kv_valid);
                staged.mtp_bridge = MtpBridgeMode::None;
            }
        }

        copy_round_token();
        std::array<TokenId, qwen3_5::kMtpDecodeMaximumDrafts> initial_drafts{};
        if (staged.prepare_mtp && staged.initial_mtp_extent != 0) {
            CUDA_CHECK(cudaMemcpyAsync(initial_drafts.data(), io.mtp->draft_tokens.data,
                                       staged.initial_mtp_extent * sizeof(TokenId),
                                       cudaMemcpyDeviceToHost, device.stream));
        }
        timing.begin_wait();
        device.synchronize();
        timing.end_wait();
        if (constraint.plan != nullptr) {
            request.constraint_round = read_constraint_draws(
                *constraint.plan, 0, 0, std::span<const TokenId>(host_tokens, 1));
        }
        std::optional<PromptReadout> readout;
        if (wants_readout) {
            if (readout_slot.enqueued) {
                // The head's own logits, reduced before the mask and downloaded with the token (the wait above).
                readout = harvest_prompt_readout(readout_slot);
                qwen3_5::testing::prompt_readouts_from_head_counter().fetch_add(1, std::memory_order_relaxed);
            } else {
                // After the first token is staged on the host: the projection reuses the logits row.
                readout = read_prompt_frontier(sequence.tail_hidden, request.base->readout_tokens, adapts_prompt(sequence.lane));
            }
        }
        staged.elapsed_seconds += std::chrono::duration<double>(Clock::now() - started).count();
        const double vision_seconds = staged.retired_vision_seconds +
                                      (staged.vision ? staged.vision->elapsed_seconds() : 0.0);
        const std::uint32_t prompt_tokens = staged.prompt_tokens;

        validate_licensed_tokens(std::span<const TokenId>(host_tokens, 1));
        if (sequence.ledger.size() != prompt_tokens) {
            throw std::logic_error("candidate token ledger does not match prompt length");
        }
        sequence.ledger.push_back(host_tokens[0]);
        sequence.ledger_splits.append_generated(1);
        sequence.text_kv_valid = prompt_tokens;
        if (staged.prepare_mtp) {
            if (sequence.mtp_kv_valid != prompt_tokens) {
                throw std::logic_error("staged MTP prefill did not reach the prompt frontier");
            }
            sequence.mtp_draft_count = staged.initial_mtp_extent;
            std::copy_n(initial_drafts.begin(), staged.initial_mtp_extent,
                        sequence.mtp_drafts.begin());
            // The prompt's drafts carry no probability (the confidence policy and the cut verify
            // them) and, being argmax drafts, no sparse proposal (they verify one-hot).
            sequence.mtp_draft_probabilities.fill(1.0F);
            sequence.mtp_draft_proposals = false;
        } else if (is_masked_draft_backend(speculative_backend) &&
                   sequence.dflash_context_frontier != prompt_tokens) {
            throw std::logic_error("staged DFlash prefill did not reach the prompt frontier");
        }
        sequence.tail_hidden_valid = true;
        request.timings.vision_seconds += vision_seconds;
        if (staged.vision) {
            const auto& overlay = staged.vision->overlay_stats();
            if (overlay.has_value()) {
                request.timings.vision_offload_window_seconds += overlay->window_seconds;
                request.timings.vision_offload_evict_seconds += overlay->evict_seconds;
                request.timings.vision_offload_restore_seconds += overlay->restore_seconds;
                request.timings.vision_offload_evicted_bytes += overlay->evicted_bytes;
                request.timings.vision_offload_staged_bytes += overlay->staged_bytes;
            }
        }
        request.timings.prefill_seconds = std::max(0.0, staged.elapsed_seconds - vision_seconds);
        // The prefix cache's cost model learns its prefill scale from text prompts (ranking and valuation only).
        if (!staged.vision_plan && !staged.grouped_progress) {
            hybrid_observe_prefill(sequence.lane, staged.base, prompt_tokens, request.timings.prefill_seconds);
        }
        if (staged.vision) { staged.vision->retire_handoff(); }

        request.prefill.reset();
        request.pending   = PendingCandidate{.kind          = PendingKind::Begin,
                                             .base_E        = 0,
                                             .base_S        = 0,
                                             .prompt_tokens = prompt_tokens,
                                             .produced      = 1};
        request.lifecycle = Lifecycle::Pending;
        return runtime::PrefillStepResult{
            .summary = summary,
            .round   = runtime::GeneratedRound{.tokens = std::span<const TokenId>(host_tokens, 1)},
            .processed_prompt_tokens = processed_prompt_tokens,
            .complete                = true,
            .timing                  = timing.finish(),
            .readout                 = std::move(readout),
        };
    } catch (...) {
        timing.begin_wait();
        try {
            device.synchronize();
        } catch (...) {}
        timing.end_wait();
        const std::uint32_t lane = sequence.lane;
        clear_execution_failure_lanes(std::span<const std::uint32_t>(&lane, 1));
        throw;
    }
}

// ---------------------------------------------------------------------------------------------- prefill groups

// KJ-02 (Program::prefill_joins, advance_prefill_group): prompts admitted together run their passes in one call. A
// short prompt call of the 27B is mostly its dense projections, whose weights it reads once per call whatever its
// width: two 32-token prompts in one 64-column call took 0.54 of two calls' time (qwen35-probe, RTX 5090,
// 2026-11-29; 0.53 on the 35B-A3B). The group runs each lane's mixer on its own columns with its own state, as its pass
// alone runs it, and one MLP over every column (TextContext::prefill_group). The MLP's dense kernels go by the call's
// width (linear.h), so a lane's columns can take other kernels than alone: the prompts couple, and a group forms only
// with the prefill-groups fast path. A lane's unit is its whole remaining prompt in one pass of the prefill chunk; an
// exact prefix-cache tap inside it must be the one a pair window takes (QK-02), and a pair window without room cuts
// the pass at its tap, as advance_prefill does, which leaves that lane prefilling.

namespace {

// A one-token pass is a decode-form call.
constexpr std::uint32_t kGroupMinTokens = 2;

// The lane's exact prefix-cache taps inside (cursor, end].
std::vector<std::uint32_t> exact_taps_inside(const HybridLaneState* lane, bool grid_cache, std::uint32_t cursor,
                                             std::uint32_t end) {
    std::vector<std::uint32_t> taps;
    if (lane == nullptr || !lane->active || !lane->publish || grid_cache) { return taps; }
    for (std::size_t tap = lane->next_tap; tap < lane->taps.size(); ++tap) {
        const runtime::prefix_cache::PlannedTap& planned = lane->taps[tap];
        if (planned.placement == runtime::prefix_cache::TapPlacement::Exact && planned.position > cursor &&
            planned.position <= end) {
            taps.push_back(planned.position);
        }
    }
    return taps;
}

} // namespace

bool ProgramImpl::prefill_groups() const noexcept {
    return prefill_groups_selected && group_host.has_value() && max_concurrency > 1 && !causal_scoring && !offload &&
           !execution_schedule.lossless && speculative_backend != SpeculativeBackend::Mtp &&
           !state_images->has_kv_window();
}

std::optional<std::uint32_t> ProgramImpl::group_unit(std::uint32_t lane) const {
    if (lane >= max_concurrency) { return std::nullopt; }
    const RequestControl& request = requests[lane];
    if (request.lifecycle != Lifecycle::Prefilling || !request.prefill) { return std::nullopt; }
    const RequestControl::Prefill& staged = *request.prefill;
    if (staged.vision || staged.vision_plan || staged.prepare_mtp || staged.mtp_bridge != MtpBridgeMode::None ||
        staged.cursor >= staged.prompt_tokens) {
        return std::nullopt;
    }
    // A reserved unit (the Engine asks again once it reserved a companion's) must reach the prompt's end; settle_unit
    // drops a unit's permit, so a lane between units has none.
    if (request.permit && request.permit->main_frontier < staged.prompt_tokens) { return std::nullopt; }
    // --dynamic-ablation: a pass whose user turns' ends the gate has still to read probes them alone (advance_prefill).
    if (request.ablation.pending(staged.cursor, staged.prompt_tokens) != 0) { return std::nullopt; }
    // A restarted cut prompt below the position the Engine counted reports its recut positions alone (advance_prefill).
    if (staged.cursor != staged.reported) { return std::nullopt; }
    const std::uint32_t width = staged.prompt_tokens - staged.cursor;
    if (width < kGroupMinTokens || width > prefill_chunk) { return std::nullopt; }
    const HybridLaneState* hybrid_lane = hybrid_ ? &hybrid_lanes_[lane] : nullptr;
    // Without the prefix cache a rewrite frontier splits a pass (advance_prefill).
    if (hybrid_lane == nullptr || !hybrid_lane->active) {
        const auto& rewrites = staged.prompt.identity.rewrite_execution_frontiers;
        const auto split     = std::upper_bound(rewrites.begin(), rewrites.end(), staged.cursor);
        if (split != rewrites.end() && *split <= staged.prompt_tokens) { return std::nullopt; }
    }
    // An exact tap inside the pass only where a pair window takes it (PairWindow::qualifies).
    const std::vector<std::uint32_t> taps =
        exact_taps_inside(hybrid_lane, execution_schedule.grid_cache, staged.cursor, staged.prompt_tokens);
    if (taps.size() > 1) { return std::nullopt; }
    if (taps.size() == 1) {
        const std::uint32_t tap = taps[0];
        if (!testing::pair_windows() || width > idle_prefill_width || tap <= staged.cursor + 1U ||
            tap + 2U > staged.prompt_tokens || staged.prompt_tokens - tap > kPairTailTokens) {
            return std::nullopt;
        }
    }
    return width;
}

bool ProgramImpl::prefill_joins(std::span<const SequenceHandle> units, SequenceHandle companion) const {
    if (!prefill_groups() || units.empty() || units.size() >= max_concurrency) { return false; }
    std::uint32_t columns = 0;
    std::array<bool, kMaximumConcurrency> seen{};
    // --dynamic-ablation: one group runs one cut call (its lanes all cut or all stock).
    const execution::AblateCutCall call = valid_sequence(units.front())
                                              ? prompt_cut_call(ContractAccess::lane(units.front()).value)
                                              : execution::AblateCutCall::Lanes;
    const auto add = [&](const SequenceHandle& handle) {
        if (!valid_sequence(handle)) { return false; }
        const std::uint32_t lane = ContractAccess::lane(handle).value;
        if (lane >= max_concurrency || seen[lane] || prompt_cut_call(lane) != call) { return false; }
        const std::optional<std::uint32_t> width = group_unit(lane);
        if (!width) { return false; }
        seen[lane] = true;
        columns += *width;
        return true;
    };
    for (const SequenceHandle& handle : units) {
        if (!add(handle)) { return false; }
    }
    // The call within the prefill chunk (the workspace, prefill_hidden and the drafter's prefill planes hold it).
    return add(companion) && columns <= prefill_chunk &&
           (!dflash || columns <= static_cast<std::uint32_t>(dflash->prefill_features.ne[1]));
}

PrefillGroupProgress ProgramImpl::advance_prefill_group(std::span<const SequenceHandle> handles,
                                                        runtime::ExecutionTiming* failed_timing,
                                                        runtime::TokenMaskProvider* masks) {
    const std::size_t N = handles.size();
    if (!prefill_groups() || N < 2 || N > max_concurrency) {
        throw std::logic_error("Qwen3.5: a prefill group is 2 or more lanes of a Program that runs prefill groups");
    }
    std::array<std::uint32_t, kMaximumConcurrency> lanes{};
    std::array<std::uint32_t, kMaximumConcurrency> widths{};
    std::uint32_t columns = 0;
    for (std::size_t i = 0; i < N; ++i) {
        if (!valid_sequence(handles[i])) { throw std::logic_error("prefill group has a stale lane"); }
        const std::uint32_t lane = ContractAccess::lane(handles[i]).value;
        for (std::size_t j = 0; j < i; ++j) {
            if (lanes[j] == lane) { throw std::logic_error("Qwen3.5: a lane twice in a prefill group"); }
        }
        require_unit(lane, ExecutionUnitKind::Prefill);
        const std::optional<std::uint32_t> width = group_unit(lane);
        const RequestControl& request            = requests[lane];
        if (!width || !request.permit || request.permit->main_frontier < request.prefill->prompt_tokens) {
            throw std::logic_error("Qwen3.5: a prefill group's lane does not end its prompt in one pass");
        }
        lanes[i]  = lane;
        widths[i] = *width;
        columns += *width;
    }
    if (columns > prefill_chunk || (dflash && columns > static_cast<std::uint32_t>(dflash->prefill_features.ne[1]))) {
        throw std::logic_error("Qwen3.5: a prefill group that prefill_joins does not admit");
    }
    const std::span<const std::uint32_t> lane_span(lanes.data(), N);
    runtime::ExecutionTimingRecorder timing(runtime::ExecutionTimingPhase::Submit, failed_timing);
    const auto started               = Clock::now();
    const std::uint64_t taps_created = hybrid_ ? hybrid_->counters().taps_created : 0U;
    auto& rows                       = *static_cast<execution::PrefillGroupRows*>(group_host->data());
    const bool masked_draft          = is_masked_draft_backend(speculative_backend);
    nvtx::ScopedRange group_range(nvtx::Name::Prefill, nvtx::Category::Prefill, static_cast<std::uint64_t>(columns));

    std::array<runtime::BeginSummary, kMaximumConcurrency> summaries{};
    std::array<std::optional<execution::PrefillContext>, kMaximumConcurrency> states;
    std::array<std::optional<PairWindow>, kMaximumConcurrency> pairs;
    std::array<std::optional<std::uint32_t>, kMaximumConcurrency> splits;
    std::array<Tensor, kMaximumConcurrency> rewrite_hidden{};
    std::array<ConstraintRow, kMaximumConcurrency> constraints{};
    std::array<std::uint32_t, kMaximumConcurrency> completed_lanes{};
    std::array<std::optional<PromptReadout>, kMaximumConcurrency> readouts;
    std::size_t sampled = 0;
    double seconds      = 0.0;
    try {
        for (std::size_t i = 0; i < N; ++i) {
            const std::uint32_t lane         = lanes[i];
            SequenceState& sequence          = active_sequence(lane);
            RequestControl& request          = requests[lane];
            RequestControl::Prefill& staged  = *request.prefill;
            summaries[i] = runtime::BeginSummary{.prompt_tokens        = staged.prompt_tokens,
                                                 .reused_prompt_tokens = staged.admitted,
                                                 .prefix_reuse_path    = staged.reuse};
            ensure_sequence_kv_mapped(sequence, request.permit->main_frontier, request.permit->backend_frontier);
            rows.kv_table_rows[i] = text_kv_addresses->bound_row(sequence.kv->text);
            const StateImageSelectors selectors = state_selectors(sequence);
            const HybridLaneState* hybrid_lane = hybrid_ ? &hybrid_lanes_[lane] : nullptr;
            const bool taps_left = hybrid_lane != nullptr && hybrid_lane->active && hybrid_lane->publish &&
                                   hybrid_lane->next_tap < hybrid_lane->taps.size();
            if (taps_left) { rewrite_hidden[i] = state_images->continuation_hidden_slot(selectors.destination); }
            // The lane's context as advance_prefill builds it for its pass.
            execution::PrefillContext& state = states[i].emplace(execution::PrefillContext{
                {device, parameters, work, *state_images, replay_records ? &*replay_records : nullptr, io,
                 prefill_hidden, idle_prefill_width, proposal_head, execution_schedule},
                text_kv_view(sequence),
                mtp_kv_view(sequence),
                decoder->text_kv,
                decoder->mtp_cache(),
                dflash ? &*dflash : nullptr,
                staged.cursor,
                static_cast<const ops::SamplingConfig*>(
                    sampling_config.slice(1, static_cast<std::int32_t>(lane), 1).data),
                taps_left ? &rewrite_hidden[i] : nullptr,
                selectors.source,
                selectors.destination,
                staged.initial_mtp_extent,
                0,
                dflash_prefill_host_ingress});
            state.rope_delta        = sequence.rope_delta;
            state.prefill_gpu_timer = &prefill_gpu_timer_;
            state.last_rows_only    = true;
            state.ablate_cut_call   = prompt_cut_call(lane);
            state.take_layer_ready  = [this, lane] { return hybrid_take_restore_layers(lane); };
            state.dflash_kv_table_row =
                sequence.kv->backend ? backend_kv_addresses->bound_row(*sequence.kv->backend) : 0;
            // YE-01, as advance_prefill bounds the pass's projected columns (no rewrite split here).
            state.dflash_context_floor = -1;
            if (const std::uint32_t window = dflash_ring_window(); window != 0) {
                std::uint64_t read   = staged.prompt_tokens;
                const auto consider = [&](std::uint64_t position) {
                    read = std::min<std::uint64_t>(read, std::max<std::uint64_t>(position, staged.cursor + 1U));
                };
                if (taps_left) {
                    const std::uint32_t last_chunk =
                        staged.prompt_tokens > prefill_chunk ? staged.prompt_tokens - prefill_chunk : 0U;
                    for (std::size_t tap = hybrid_lane->next_tap; tap < hybrid_lane->taps.size(); ++tap) {
                        const runtime::prefix_cache::PlannedTap& planned = hybrid_lane->taps[tap];
                        const bool exact = planned.placement == runtime::prefix_cache::TapPlacement::Exact &&
                                           !execution_schedule.grid_cache;
                        consider(exact ? planned.position : std::min(planned.position, last_chunk));
                    }
                }
                state.dflash_context_floor = static_cast<std::int64_t>(read > window ? read - window : 0U);
            }
            // The pass's exact tap as a pair window (QK-02); without room the pass ends at it, as alone.
            pairs[i].emplace(*this, sequence, state);
            const std::vector<std::uint32_t> taps =
                exact_taps_inside(hybrid_lane, execution_schedule.grid_cache, staged.cursor, staged.prompt_tokens);
            if (!taps.empty()) {
                std::optional<std::uint32_t> frontier = taps[0];
                pairs[i]->plan(*hybrid_lane, staged, taps[0], widths[i], true, frontier);
                if (frontier) {
                    splits[i] = frontier;
                    widths[i] = *frontier - staged.cursor;
                }
            }
        }
        mark_workspace_usage(workspace_plan.text_prefill);
        if (masked_draft) { mark_workspace_usage(workspace_plan.dflash_context); }
        // The sampling rows: the lanes that end their prompts, in the group's order (`mask_rows`: their rows of
        // `masks`, their positions in the group). Written once the forward and head are enqueued, as a single pass's
        // prefill_first_sample_ writes its config; wrap_pending reads each pending row's grammar verdict at its row.
        std::array<std::size_t, kMaximumConcurrency> mask_rows{};
        for (std::size_t i = 0; i < N; ++i) {
            if (splits[i]) { continue; }
            mask_rows[sampled]       = i;
            completed_lanes[sampled] = lanes[i];
            ++sampled;
        }
        const std::function<void()> sampling_rows = [&] {
            for (std::size_t row = 0; row < sampled; ++row) {
                const std::size_t i        = mask_rows[row];
                const std::uint32_t lane   = completed_lanes[row];
                constraints[row]           = constraint_row(lane);
                ops::SamplingConfig config = requests[lane].sampling_host;
                config.mask                = fill_grammar_mask(masks, i, {});
                bind_reasoning_ban(masks, i, config);
                grammar_dead_positions[row] = grammar_dead_positions[i]; // row <= i: no later fill reads it
                rows.configs[row]           = config;
                rows.positions[row] = checked_i32(requests[lane].prefill->prompt_tokens, "sample position");
            }
            stage_constraint_columns(std::span<const ConstraintRow>(constraints.data(), sampled), 1);
        };
        std::array<execution::PrefillGroupPass, kMaximumConcurrency> passes{};
        for (std::size_t i = 0; i < N; ++i) {
            const RequestControl::Prefill& staged = *requests[lanes[i]].prefill;
            passes[i] = execution::PrefillGroupPass{
                .state          = &*states[i],
                .ids            = std::span<const TokenId>(staged.prompt.token_ids).subspan(staged.cursor, widths[i]),
                .split_frontier = splits[i]};
        }
        timing.pause();
        const runtime::ExecutionTiming call = execution::prefill_text_group(
            std::span<const execution::PrefillGroupPass>(passes.data(), N), rows, &sampling_rows);
        timing.include(call);
        timing.resume_post();

        // Each lane after its pass, as advance_prefill after a pass.
        std::int32_t column = 0;
        for (std::size_t i = 0; i < N; ++i) {
            SequenceState& sequence         = active_sequence(lanes[i]);
            RequestControl::Prefill& staged = *requests[lanes[i]].prefill;
            const std::uint32_t pass_begin  = staged.cursor;
            staged.cursor += widths[i];
            if (requests[lanes[i]].ablation.cut()) { requests[lanes[i]].ablation.cut_tokens += widths[i]; }
            staged.reported        = staged.cursor; // a group's lanes start at their reported position (group_unit)
            sequence.text_kv_valid = staged.cursor;
            if (masked_draft) {
                sequence.dflash_context_frontier = staged.cursor;
                if (states[i]->dflash_context_floor > static_cast<std::int64_t>(pass_begin)) {
                    sequence.dflash_ring_from = static_cast<std::uint32_t>(
                        std::min<std::int64_t>(states[i]->dflash_context_floor, staged.cursor));
                }
            }
            commit_sequence_kv(sequence, sequence.text_kv_valid, backend_kv_valid(sequence));
            column += static_cast<std::int32_t>(widths[i]);
            copy_tail(sequence, prefill_hidden.slice(1, column - 1, 1));
            sequence.tail_hidden_valid = true;
            pairs[i]->publish();
            if (splits[i] && hybrid_) { hybrid_after_prefill_chunk(sequence, staged.cursor, staged.prompt_tokens); }
        }
        seconds = std::chrono::duration<double>(Clock::now() - started).count();

        // The lanes that ended their prompts: their first tokens (the call synchronized), as advance_prefill's last
        // pass. The cost model does not learn from a group's time (it is no prompt's own); each lane's prefill time
        // counts the whole call, as Inkling 2's group calls do (each waited that long; docs/serving.md, metrics).
        for (std::size_t row = 0; row < sampled; ++row) {
            const std::uint32_t lane          = completed_lanes[row];
            SequenceState& sequence           = active_sequence(lane);
            RequestControl& request           = requests[lane];
            RequestControl::Prefill& staged   = *request.prefill;
            const TokenId token               = rows.tokens[row];
            if (constraints[row].plan != nullptr) {
                request.constraint_round =
                    read_constraint_draws(*constraints[row].plan, 0, row, std::span<const TokenId>(&token, 1));
            }
            std::size_t index = 0;
            while (lanes[index] != lane) { ++index; }
            if (request.base && !request.base->readout_tokens.empty()) {
                readouts[index] = read_prompt_frontier(sequence.tail_hidden, request.base->readout_tokens, adapts_prompt(lane));
            }
            staged.elapsed_seconds += seconds;
            const std::uint32_t prompt_tokens = staged.prompt_tokens;
            validate_licensed_tokens(std::span<const TokenId>(&token, 1));
            if (sequence.ledger.size() != prompt_tokens) {
                throw std::logic_error("candidate token ledger does not match prompt length");
            }
            sequence.ledger.push_back(token);
            sequence.ledger_splits.append_generated(1);
            sequence.text_kv_valid = prompt_tokens;
            if (masked_draft && sequence.dflash_context_frontier != prompt_tokens) {
                throw std::logic_error("staged DFlash prefill did not reach the prompt frontier");
            }
            sequence.tail_hidden_valid      = true;
            request.timings.prefill_seconds = std::max(0.0, staged.elapsed_seconds - staged.retired_vision_seconds);
            request.prefill.reset();
            request.pending   = PendingCandidate{.kind          = PendingKind::Begin,
                                                 .base_E        = 0,
                                                 .base_S        = 0,
                                                 .prompt_tokens = prompt_tokens,
                                                 .produced      = 1};
            request.lifecycle = Lifecycle::Pending;
        }
        for (std::size_t i = 0; i < N; ++i) {
            if (splits[i]) {
                requests[lanes[i]].prefill->elapsed_seconds += seconds;
                requests[lanes[i]].prefill->grouped_progress = true;
            }
        }
    } catch (...) {
        for (std::optional<PairWindow>& pair : pairs) { pair.reset(); } // its reservation, before the lane is cleared
        timing.begin_wait();
        try {
            device.synchronize();
        } catch (...) {}
        timing.end_wait();
        clear_execution_failure_lanes(lane_span);
        throw;
    }

    PrefillGroupProgress out;
    const bool published = hybrid_ && hybrid_->counters().taps_created != taps_created;
    for (std::size_t i = 0; i < N; ++i) {
        PrefillProgress p;
        p.summary                 = summaries[i];
        p.processed_prompt_tokens = widths[i];
        p.complete                = !splits[i];
        p.snapshot_published      = published;
        p.readout                 = std::move(readouts[i]);
        out.lanes.push_back(std::move(p));
        if (!splits[i]) { out.completed.push_back(static_cast<std::uint32_t>(i)); }
    }
    for (std::size_t i = 0; i < N; ++i) {
        if (splits[i]) { settle_unit(lanes[i]); }
    }
    out.timing = timing.finish();
    if (sampled != 0) {
        const runtime::BatchedGeneratedRound round{
            .tokens     = std::span<const TokenId>(rows.tokens.data(), sampled),
            .row_counts = {},
            .row_stride = 1,
        };
        out.pending.emplace(wrap_pending(std::span<const std::uint32_t>(completed_lanes.data(), sampled), round));
    }
    return out;
}

} // namespace infernix::models::qwen3_5::detail
