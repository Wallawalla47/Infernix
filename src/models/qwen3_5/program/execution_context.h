#pragma once
#include "models/qwen3_5/program/internal.h"

#include "core/arena.h"
#include "core/decode_graph.h"
#include "core/device.h"
#include "infernix/ops/kv_cache_append.h"
#include "infernix/ops/sampling.h"
#include "infernix/ops/sliding_window_attention.h"
#include "infernix/ops/softmax_attention.h"
#include "models/qwen3_5/program/storage/draft_context.h"
#include "models/qwen3_5/execution/text.h"
#include "models/qwen3_5/execution/vision.h"
#include "models/qwen3_5/program/vision_prefill.h"
#include "models/qwen3_5/state/decoder_state.h"
#include "models/qwen3_5/frontend/prepared_prompt.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>

namespace infernix::models::qwen3_5::execution {

using qwen3_5::PreparedPromptData;
using detail::DFlashPersistentState;
using qwen3_5::PromptModality;

struct ExecutionCore {
    DeviceContext& device;
    const execution::Parameters& parameters;
    WorkspaceArena& work;
    qwen3_5::StateImageDevicePool& state_images;
    const GdnReplayRecords* replay_records;
    qwen3_5::RoundState& io;
    Tensor& prefill_hidden;
    std::uint32_t prefill_chunk;
    ProposalHead proposal_head;
    qwen3_5::ExecutionSchedule execution_schedule;
};

struct PrefillContext {
    ExecutionCore execution;
    qwen3_5::PagedKVCacheView text_kv;
    qwen3_5::PagedKVCacheView mtp_kv;
    const qwen3_5::PagedKVCache& text_cache;
    const qwen3_5::PagedKVCache* mtp_cache;
    DFlashPersistentState* dflash;
    std::uint32_t text_kv_base;
    const ops::SamplingConfig* sampling;
    Tensor* rewrite_checkpoint_hidden;
    std::int32_t state_source_slot                             = 0;
    std::int32_t state_destination_slot                        = 0;
    std::uint32_t mtp_proposal_extent                          = 0;
    std::int32_t dflash_kv_table_row                           = 0;
    qwen3_5::DFlashPrefillIngress* dflash_prefill_host_ingress = nullptr;
    // Positional initializers end at dflash_prefill_host_ingress. Every member below is set by name: a member
    // inserted here once shifted a trailing positional rope_delta into dflash_context_floor (text passes of image
    // requests then ran at delta 0), which compiled silently.
    // YE-01 (text prefill with a DFlash2 drafter whose layers are all local): the first prompt position
    // the drafter's context needs from this pass; the pass's columns below it (positions text_kv_base
    // onwards) are not projected, since every later read of the ring is overwritten past them. -1: all.
    std::int64_t dflash_context_floor                          = -1;
    std::int32_t rope_delta                                    = 0;
    CudaEventTimer* prefill_gpu_timer                          = nullptr;
    // Takes the per-model-layer events of a Host restore still landing, which the chunk's first
    // pass over the layer stack waits on; empty once taken or landed. The events are a view into
    // the landing batch, which the cache's next poll() frees, so each chunk function calls this
    // immediately before its pass and nothing outside the chunk call can hold the view.
    std::function<std::span<const cudaEvent_t>()> take_layer_ready;
    // Offloaded experts (RoundState::offloaded_experts): this pass's route through them.
    OffloadedCall offloaded_call;
    // The prompt's final pass calls it before sampling the first output token (TextContext::set_before_first_sample):
    // the sampling config's grammar mask and reasoning ban, written once the pass's forward is enqueued. Null or
    // empty: nothing to write.
    const std::function<void()>* before_first_sample = nullptr;
    // The step's single-row prompt readout (TextContext::set_prompt_readout, sample_from_hidden), enqueued on
    // the first token's head logits. Null: none (a prefill group's passes never carry one).
    PromptReadoutSlot* readout = nullptr;
    // YC-01 (TextContext::set_prefill_last_rows_only): a generation prompt, which reads each window's final hidden
    // at its last column only. Causal scoring and the other prompt-shaped passes leave it off.
    bool last_rows_only = false;
    // --dynamic-ablation (TextContext::set_ablate_cut_call): None or All by the lane's cut byte, decided eagerly so a
    // stock prompt runs the stock model's kernels. Lanes (the default) leaves --ablate's cuts on every column.
    AblateCutCall ablate_cut_call = AblateCutCall::Lanes;
    // QK-02 (TextContext::set_prefill_pair_tap): an exact tap this text pass takes without a split, and the
    // physical state image slot it fills (ProgramImpl::hybrid_reserve_pair); -1: none.
    std::int64_t pair_tap_frontier = -1;
    std::int32_t pair_tap_slot     = -1;
    // Causal scoring with ScoreOptions::prompt_hidden_states: the text pass records each layer's output at the sink's
    // position (prefill_text_chunk); null otherwise.
    HiddenStateSink* hidden_states = nullptr;
    // --dynamic-ablation: a pass holding user messages' ends the gate has not read probes them (prefill_text_chunk and
    // prefill_multimodal_chunk run `gate_probe`, beside the drafter's capture), then `gate_decide` reads them before the
    // pass reads its final hidden (TextContext::set_after_layers). Null: no probe.
    GateProbeTap* gate_probe                = nullptr;
    const std::function<bool()>* gate_decide = nullptr;
};

struct OrdinaryBatchContext {
    ExecutionCore execution;
    const qwen3_5::PagedKVCache& text_cache;
    qwen3_5::OrdinaryDecodeState& frame;
    const qwen3_5::OrdinaryDecodeIngress& host_ingress;
    qwen3_5::OrdinaryDecodeEgress& host_egress;
    Tensor& continuation_hidden_store;
    AblateCutCall adapter_call = AblateCutCall::Lanes;
};

struct MtpBatchContext {
    ExecutionCore execution;
    const qwen3_5::PagedKVCache& text_cache;
    const qwen3_5::PagedKVCache& mtp_cache;
    qwen3_5::MtpDecodeState& frame;
    const qwen3_5::MtpDecodeIngress& host_ingress;
    qwen3_5::MtpDecodeEgress& host_egress;
    Tensor& continuation_hidden_store;
    std::uint32_t neural_proposal_drafts = 0;
    // The round proposes through the gated chain (one row; detail::mtp_chained_round): Finish's
    // proposal steps are captured as a chain whose gates read the ingress proposal limit.
    // neural_proposal_drafts is then the window.
    bool proposal_chain = false;
    // A tree round: each row's chain (its MTP drafts, chain_drafts long) gains side leaves on the
    // device (ops::candidate_chain_tree) and the round verifies the tree at its width, whose rows
    // hold at most tree_paths root-to-leaf paths.
    bool tree                  = false;
    std::uint32_t chain_drafts = 0;
    std::uint32_t tree_paths   = 0;
    // An n-gram tree round (tree false): every row verifies the tree row, ancestor masks and column laws
    // the host wrote into the ingress (MtpDecodeIngress::ngram_tree_*), an n-gram tree or a chain, by tree
    // acceptance.
    bool ngram_tree = false;
    // Tree families: every round publishes its proposal's ranking log-probabilities for the next.
    bool tree_proposals = false;
};

struct DFlashBatchContext {
    ExecutionCore execution;
    const qwen3_5::PagedKVCache& text_cache;
    DFlashPersistentState& dflash;
    qwen3_5::DFlashDecodeState& frame;
    const qwen3_5::DFlashDecodeIngress& host_ingress;
    qwen3_5::DFlashDecodeEgress& host_egress;
    Tensor& continuation_hidden_store;
    std::span<TokenId> host_drafts;
    CudaCompletionEvent& drafts_ready;
    // adaptive-dflash: the pinned copies of the block proposal's per-draft probabilities (DFlash2)
    // or log-probabilities (DFlash), [K * B] row-major by row, beside host_drafts.
    std::span<float> host_confidence{};
    bool ngram                           = false;
    // An n-gram round of one row drafts too: the fixed width's (--reproducible), whose round is the same with and without a
    // copy. Elsewhere such a round has a copy, and its drafts would go unused.
    bool drafter_always                  = false;
    std::uint32_t neural_proposal_drafts = 0;
    // A tree round: the drafter's proposal (DFlash2's lattice, DFlash's independent positions)
    // becomes a per-row draft tree verified at the round's width, whose rows hold at most
    // tree_paths root-to-leaf paths.
    bool tree                = false;
    std::uint32_t tree_paths = 0;
    // The tree's main chain competes for its columns (ops::SpeculativeTreeShape::free_chain): the round may be narrower than the
    // drafter's block.
    bool tree_free = false;
    // An n-gram tree round (an ngram round, tree false): every row verifies the tree row and ancestor
    // masks the host wrote into the ingress (DFlashDecodeIngress::ngram_tree_rows), an n-gram tree or a
    // chain, by tree acceptance; the drafter's proposal stays a chain.
    bool ngram_tree = false;
};

struct DFlashAppendContext {
    ExecutionCore execution;
    DFlashPersistentState& dflash;
};

struct MtpCausalAttentionEnvelopes {
    ops::CausalAttentionExecutionEnvelope target_verify;
    ops::CausalAttentionExecutionEnvelope batch;
    std::array<ops::CausalAttentionExecutionEnvelope, kMaximumMtpDraftTokens - 1> ar;
};

struct DFlashEnvelopes {
    ops::SlidingWindowAttentionExecutionEnvelope local;
    ops::ContextAttentionExecutionEnvelope full;
};

struct TargetVerifyFrameView {
    Tensor ids;
    Tensor cache_positions;
    Tensor rope_positions;
    Tensor valid_columns;
    Tensor kv_table_rows;
    Tensor state_source_slots;
    Tensor state_destination_slots;
    Tensor target_hidden;
    Tensor target_logits;
    Tensor target_tokens;
    Tensor drafts;
    Tensor current_extents;
    Tensor candidate_ids;
    Tensor proposal_q;
    Tensor frontiers;
    Tensor anchors;
    Tensor licensed_tokens;
    Tensor licensed_counts;
    Tensor accepted_drafts;
    Tensor selected_hidden;
    const GdnReplayRecords* replay_records = nullptr;
    const ops::SamplingConfig* sampling    = nullptr;
    DFlashFeatureSink* feature_sink        = nullptr;
    // Tree verification: each row's device-built tree (I32 [words,B]) and its ancestor masks
    // (I32 [W,B]), the accepted-path and branch outputs, and the lane-owned pending DFlash
    // features compacted with the path (none for MTP). Empty tree_rows is chain verification.
    Tensor tree_rows;
    Tensor tree_masks;
    Tensor accepted_path;
    Tensor accepted_branch;
    Tensor active_lanes;
    Tensor pending_features;
};

void configure_text_card(TextContext& card, const ExecutionCore& execution,
                         const ops::SamplingConfig* sampling, std::int32_t state_source_slot,
                         std::int32_t state_destination_slot, std::uint32_t mtp_proposal_extent);
void target_verify_forward(ExecutionCore&, TextContext&, TargetVerifyFrameView,
                           ops::CausalAttentionExecutionEnvelope);
// Tree rounds compact the accepted path through the card that verified the tree.
void target_accept(ExecutionCore&, Tensor& continuation_hidden_store, TextContext&,
                   TargetVerifyFrameView);

[[nodiscard]] PrefillChunkResult prefill_text_chunk(PrefillContext& state,
                                                    std::span<const TokenId> ids,
                                                    std::uint32_t nominal_length,
                                                    std::optional<std::uint32_t> split_frontier,
                                                    bool finalize_at_end);

// KJ-02: one lane's pass of a prefill group: its context (configured as for prefill_text_chunk), its tokens, and the
// split its pass ends at (its pair window found no room), else the pass ends its prompt and samples.
struct PrefillGroupPass {
    PrefillContext* state = nullptr;
    std::span<const TokenId> ids;
    std::optional<std::uint32_t> split_frontier;
};

// The passes in one call (TextContext::prefill_group), `passes[0]`'s context running the shared steps; `rows`
// carries each lane's table row and the finalizing lanes' sampling rows, and returns their tokens.
[[nodiscard]] runtime::ExecutionTiming prefill_text_group(std::span<const PrefillGroupPass> passes,
                                                          PrefillGroupRows& rows,
                                                          const std::function<void()>* before_sample);

[[nodiscard]] PrefillChunkResult
prefill_multimodal_chunk(PrefillContext& state, const PreparedPromptData& prompt,
                         VisionPrefillSession& vision, std::uint32_t nominal_length,
                         std::optional<std::uint32_t> split_frontier, bool finalize_at_end);

struct MtpBridgeInput {
    const Tensor* previous_hidden = nullptr;
    std::int32_t position         = 0;
    std::array<std::int32_t, 3> rope_position{};
};

void sample_from_hidden(PrefillContext& state, const Tensor& hidden, std::int32_t absolute_position,
                        std::int32_t purpose);
void mtp_bridge_and_propose(PrefillContext& state, const Tensor& next_token,
                            const Tensor& previous_hidden, std::int32_t position,
                            std::span<const std::int32_t> rope_position, bool build_proposal,
                            const Tensor* next_embedding = nullptr);
void mtp_bridge_multimodal(PrefillContext& state, const PreparedPromptData& prompt,
                           VisionPrefillSession& vision, const MtpBridgeInput& bridge);

// Executes one exact-B ordinary decode traversal. All request rows enter through the stable
// ordinary ingress, share one model schedule, publish continuation hidden by selector, and leave
// through one compact egress transfer.
void capture_ordinary_decode_batch(OrdinaryBatchContext& state, std::int32_t batch_size,
                                   ops::CausalAttentionExecutionEnvelope envelope,
                                   DecodeGraphDefinition& definition);
void ordinary_decode_batch(OrdinaryBatchContext& state, std::int32_t batch_size,
                           ops::CausalAttentionExecutionEnvelope envelope,
                           DecodeGraphExecutable* executable);

// Executes one exact-B MTP verification/alignment/proposal transaction. Each row may carry a
// different current and next proposal extent while the model traversal remains batched. A DFlash
// round's Forward drafts and runs the target, Finish accepts; adaptive-dflash splits Forward into
// Propose (context append and the drafter's whole block, published to the host with each draft's
// probability) and Verify (the round's chosen width of that block through the target).
enum class SpeculativePhase { Forward, Finish, Propose, Verify };

void capture_mtp_decode_batch(MtpBatchContext& state, std::int32_t batch_size, std::uint32_t k,
                              MtpCausalAttentionEnvelopes envelopes,
                              DecodeGraphDefinition& definition, SpeculativePhase phase);
void mtp_decode_batch(MtpBatchContext& state, std::int32_t batch_size, std::uint32_t k,
                      MtpCausalAttentionEnvelopes envelopes, DecodeGraphExecutable* executable,
                      SpeculativePhase phase);

[[nodiscard]] DFlashFeatureSink
dflash_feature_sink(PrefillContext& state, DFlashFeatureSink::PrefillConsumer consume_prefill = {});
void dflash_append_context(DFlashAppendContext& state, const Tensor& features,
                           const Tensor& positions, const Tensor& commit_counts,
                           const Tensor& lanes, const Tensor& table_rows,
                           ops::KVCacheAppendPrefixExecutionEnvelope envelope);
void dflash_append_context(PrefillContext& state, const Tensor& features, const Tensor& positions,
                           const Tensor& commit_counts, const Tensor& lanes,
                           const Tensor& table_rows,
                           ops::KVCacheAppendPrefixExecutionEnvelope envelope);
void capture_dflash_decode_batch(DFlashBatchContext& state, std::int32_t batch_size,
                                 std::uint32_t k, DFlashEnvelopes envelopes,
                                 ops::CausalAttentionExecutionEnvelope target_envelope,
                                 DecodeGraphDefinition& definition, SpeculativePhase phase);
void dflash_decode_batch(DFlashBatchContext& state, std::int32_t batch_size, std::uint32_t k,
                         DFlashEnvelopes envelopes,
                         ops::CausalAttentionExecutionEnvelope target_envelope,
                         DecodeGraphExecutable* executable, SpeculativePhase phase);

} // namespace infernix::models::qwen3_5::execution
