#pragma once

#include "core/layout.h"
#include "core/tensor.h"
#include "infernix/ops/sampling.h"
#include "infernix/ops/speculative_round.h"
#include "infernix/ops/speculative_tree.h"
#include "infernix/ops/token_constraint.h"
#include "infernix/types/basic.h"
#include "infernix/types/choices.h"
#include "models/qwen3_5/program/prompt_readout.h"
#include "models/weights_ahead.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace infernix::models::qwen3_5 {

inline constexpr std::uint32_t kMtpDecodeMaximumDrafts    = 5;
inline constexpr std::uint32_t kMtpDecodeMaximumWidth     = kMtpDecodeMaximumDrafts + 1;
inline constexpr std::uint32_t kMtpVerifyMaximumDrafts    = 63;
inline constexpr std::uint32_t kMtpVerifyMaximumWidth     = kMtpVerifyMaximumDrafts + 1;
inline constexpr std::uint32_t kDFlashDecodeMaximumDrafts = 15;
inline constexpr std::uint32_t kDFlashDecodeMaximumWidth  = kDFlashDecodeMaximumDrafts + 1;
inline constexpr std::uint32_t kDFlashVerifyMaximumDrafts = 63;
inline constexpr std::uint32_t kDFlashVerifyMaximumWidth  = kDFlashVerifyMaximumDrafts + 1;
// sampled-mtp-drafts: a draft is drawn from the draft head's most probable ranks (Qwen3.8-Flash-Next's
// kSampledDraftRanks), its proposal spread over the sparse acceptance's candidates.
inline constexpr std::int32_t kMtpSampledDraftRanks = 4;
inline constexpr std::uint32_t kMtpSparseSlots      = ops::kSparseSpeculativeCandidates;
// N-gram tree rounds (--ngram-tree-nodes): at most one tree row's columns.
inline constexpr std::uint32_t kNgramTreeMaximumWidth = ops::kSpeculativeTreeMaxNodes;

namespace execution {
struct OffloadedExperts;
} // namespace execution

struct RoundStateSpec {
    std::int32_t hidden          = 0;
    std::int32_t output_rows     = 0;
    std::uint32_t batch_capacity = 1;
    std::uint32_t draft_window   = 0;
    SpeculativeBackend backend   = SpeculativeBackend::None;
    bool causal_scoring          = false;
    // The most target columns one speculative round verifies (each round family's width times the
    // most rows it serves): the FP32 verification logits hold that many columns. 0: every row at the
    // widest width, (draft_window + 1) * batch_capacity.
    std::uint32_t verify_columns = 0;
    // The main-head logits' dtype (ExecutionSchedule::logits): FP32 or BF16.
    DType logits                 = DType::FP32;
    // adaptive-dflash: the drafter's whole block (its draft count K), which a round's proposal graph
    // drafts before the round's width is chosen; 0 without it.
    std::uint32_t block_drafts = 0;
    // Tree rounds of a DFlash drafter: its frame carries the sparse laws and tree tables that a
    // DFlash2 frame always has.
    bool tree = false;
    // LoopCD-Hidden (LoopConfig::contrasts): its lanes, one per KV table row; 0 without it.
    std::uint32_t loop_lanes = 0;
    // --dynamic-ablation: its lanes, one per KV table row; 0 without it.
    std::uint32_t ablate_lanes = 0;
};

struct PrefillRoundHost {
    TokenId sampled_token = 0;
    ops::SamplingConfig sampling;
    // A single-row prompt readout's ids and compact results (prompt_readout.h).
    PromptReadoutHost readout;
};

// Stable pinned/device transfer format for ordinary decode. The full fixed-size object is copied
// once per round; only its exact-B prefixes are consumed by the model schedule.
struct OrdinaryDecodeIngress {
    std::array<TokenId, kMaximumConcurrency> tokens{};
    std::array<std::int32_t, kMaximumConcurrency> cache_positions{};
    std::array<std::int32_t, kMaximumConcurrency> rope_positions{};
    std::array<std::int32_t, kMaximumConcurrency> text_kv_table_rows{};
    std::array<std::int32_t, kMaximumConcurrency> state_source_slots{};
    std::array<std::int32_t, kMaximumConcurrency> state_destination_slots{};
    std::array<ops::SamplingConfig, kMaximumConcurrency> sampling{};
};

struct OrdinaryDecodeEgress {
    std::array<TokenId, kMaximumConcurrency> sampled_tokens{};
};

// Stable pinned/device transfer formats for concurrent MTP decode. The arrays use the maximum
// product domain; RoundState binds only the configured [K,C] and [K+1,C] prefixes.
struct MtpDecodeIngress {
    std::array<TokenId, kMaximumConcurrency> anchors{};
    std::array<std::int32_t, kMaximumConcurrency> base_frontiers{};
    std::array<std::int32_t, kMaximumConcurrency> remaining_budgets{};
    std::array<std::int32_t, kMaximumConcurrency> current_extents{};
    std::array<std::int32_t, kMaximumConcurrency> target_valid_columns{};
    std::array<TokenId, kMaximumConcurrency * kMtpVerifyMaximumDrafts> current_drafts{};
    std::array<std::int32_t, kMaximumConcurrency * kMtpVerifyMaximumWidth> target_rope_positions{};
    std::array<std::int32_t, kMaximumConcurrency> text_kv_table_rows{};
    std::array<std::int32_t, kMaximumConcurrency> mtp_kv_table_rows{};
    std::array<std::int32_t, kMaximumConcurrency> state_source_slots{};
    std::array<std::int32_t, kMaximumConcurrency> state_destination_slots{};
    std::array<std::int32_t, kMaximumConcurrency> rope_deltas{};
    std::array<ops::SamplingConfig, kMaximumConcurrency> sampling{};
    // The proposal chain (ExecutionSchedule::mtp_proposal_chain): the most drafts each row's round
    // proposes, which the chain's device gates read (row 0: chained rounds have one row).
    std::array<std::int32_t, kMaximumConcurrency> proposal_limits{};
    // sampled-mtp-drafts only (the round copies these planes only then): each current draft's 16
    // candidates and its proposal q, row-major per row at the round's draft width k (a tree round's
    // at its chain length):
    //   current_candidates/q[(row * k + step) * kMtpSparseSlots + slot].
    alignas(16) std::array<TokenId, kMaximumConcurrency * kMtpDecodeMaximumDrafts * kMtpSparseSlots> current_candidates{};
    alignas(16) std::array<float, kMaximumConcurrency * kMtpDecodeMaximumDrafts * kMtpSparseSlots> current_q{};
    // Tree rounds: each chain draft's ranking log-probabilities (its proposal's ranks), as the
    // sparse planes at the chain length:
    //   current_scores[(row * k + step) * kMtpSampledDraftRanks + rank].
    alignas(16) std::array<float, kMaximumConcurrency * kMtpDecodeMaximumDrafts * kMtpSampledDraftRanks> current_scores{};
    // N-gram tree rounds only (the round copies these planes only then, up to its rows and width): every
    // row's tree row (an n-gram tree, or a chain row of its extent), its ancestor masks at the round's width
    // W and each verified column's candidates and law (its parent's, as the tree acceptance reads them), at
    // the round's draft width k = W - 1:
    //   ngram_tree_masks[row * W + column]; ngram_tree_candidates/q[(row * k + column - 1) * slots + slot].
    alignas(16) std::array<ops::SpeculativeTreeRow, kMaximumConcurrency> ngram_tree_rows{};
    std::array<std::uint32_t, kMaximumConcurrency * kNgramTreeMaximumWidth> ngram_tree_masks{};
    alignas(16) std::array<TokenId, kMaximumConcurrency * (kNgramTreeMaximumWidth - 1) * kMtpSparseSlots>
        ngram_tree_candidates{};
    alignas(16) std::array<float, kMaximumConcurrency * (kNgramTreeMaximumWidth - 1) * kMtpSparseSlots> ngram_tree_q{};
};

struct MtpDecodeEgress {
    std::array<TokenId, kMaximumConcurrency * kMtpVerifyMaximumWidth> licensed_tokens{};
    std::array<std::int32_t, kMaximumConcurrency> licensed_counts{};
    std::array<std::int32_t, kMaximumConcurrency> accepted_drafts{};
    // Step-major: all B rows for proposal step 0, followed by all B rows for step 1, etc.
    std::array<TokenId, kMaximumConcurrency * kMtpDecodeMaximumDrafts> next_drafts{};
    std::array<std::int32_t, kMaximumConcurrency> next_extents{};
    // The drafter's probability of each next draft, as next_drafts (written only with
    // ExecutionSchedule::mtp_draft_confidence; stale past a step the proposal chain skipped).
    std::array<float, kMaximumConcurrency * kMtpDecodeMaximumDrafts> next_probabilities{};
    // sampled-mtp-drafts only (the round copies these planes only then): each next draft's
    // candidates and proposal q, step-major as next_drafts with the slots innermost:
    //   next_candidates/q[(step * B + row) * kMtpSparseSlots + slot], B the frame's row capacity.
    std::array<TokenId, kMaximumConcurrency * kMtpDecodeMaximumDrafts * kMtpSparseSlots> next_candidates{};
    std::array<float, kMaximumConcurrency * kMtpDecodeMaximumDrafts * kMtpSparseSlots> next_q{};
    // Tree rounds (written with the sparse planes): each next draft's ranking log-probabilities,
    // step-major as next_q: next_scores[(step * B + row) * kMtpSampledDraftRanks + rank].
    alignas(16) std::array<float, kMaximumConcurrency * kMtpDecodeMaximumDrafts * kMtpSampledDraftRanks> next_scores{};
    // A tree round's accepted path per row at the round's width and the depth where it left the
    // chain (ops::speculative_accept_sparse_tree).
    std::array<std::int32_t, kMaximumConcurrency * kMtpVerifyMaximumWidth> accepted_path{};
    std::array<std::int32_t, kMaximumConcurrency> accepted_branch{};
};

// Prefill binds the current chunk independently of the compact decode batch.
struct DFlashPrefillIngress {
    std::int32_t append_count           = 0;
    std::int32_t state_destination_slot = 0;
    std::int32_t full_kv_table_row      = 0;
};

// Stable pinned/device transfer formats for one exact-B DFlash transaction. The proposal is
// produced and verified in the same round, so no draft state crosses the round boundary.
struct DFlashDecodeIngress {
    std::array<TokenId, kMaximumConcurrency> anchors{};
    std::array<std::int32_t, kMaximumConcurrency> execution_frontiers{};
    std::array<std::int32_t, kMaximumConcurrency> context_frontiers{};
    std::array<std::int32_t, kMaximumConcurrency> proposal_extents{};
    std::array<std::int32_t, kMaximumConcurrency> target_valid_columns{};
    std::array<std::int32_t, kMaximumConcurrency> proposal_valid_columns{};
    // DFlash uses logical positions for its own attention. Target verification carries a separate
    // continuation RoPE position so multimodal rows retain their per-sequence rope_delta.
    std::array<std::int32_t, kMaximumConcurrency * kDFlashVerifyMaximumWidth>
        target_rope_positions{};
    std::array<std::int32_t, kMaximumConcurrency> text_kv_table_rows{};
    std::array<std::int32_t, kMaximumConcurrency> dflash_kv_table_rows{};
    std::array<std::int32_t, kMaximumConcurrency> active_lanes{};
    std::array<std::int32_t, kMaximumConcurrency> state_source_slots{};
    std::array<std::int32_t, kMaximumConcurrency> state_destination_slots{};
    std::array<ops::SamplingConfig, kMaximumConcurrency> sampling{};
    // Rows whose proposal is the ngram copy payload below; other rows keep the neural drafter's
    // proposal. Read on the device, so one captured ngram-family graph serves every mixture.
    std::array<std::int32_t, kMaximumConcurrency> copy_rows{};
    // Neural rounds copy only the prefix before ngram_tokens. Keep all controls above it;
    // proposal-only payloads below it preserve the existing vector-aligned offsets. The arrays
    // are column-major per row (row stride = the round's draft width k, <= verify maximum):
    //   ngram_tokens[row * k + step];
    //   candidates/q[row * k * slots + step * slots + slot].
    std::array<TokenId, kMaximumConcurrency * kDFlashVerifyMaximumDrafts> ngram_tokens{};
    std::array<TokenId,
               kMaximumConcurrency * ops::kSparseSpeculativeCandidates * kDFlashVerifyMaximumDrafts>
        ngram_candidates{};
    std::array<float,
               kMaximumConcurrency * ops::kSparseSpeculativeCandidates * kDFlashVerifyMaximumDrafts>
        ngram_q{};
    // N-gram tree rounds only (the round copies these only then): every row's tree row (an n-gram tree,
    // or a chain row of its extent: a copy without divergent sources, or the neural proposal) and its
    // ancestor masks at the round's width W, ngram_tree_masks[row * W + column]. A tree row's drafts and
    // laws are its copy payload above (copy_rows marks it).
    alignas(16) std::array<ops::SpeculativeTreeRow, kMaximumConcurrency> ngram_tree_rows{};
    std::array<std::uint32_t, kMaximumConcurrency * kNgramTreeMaximumWidth> ngram_tree_masks{};
};

struct DFlashDecodeEgress {
    std::array<TokenId, kMaximumConcurrency * kDFlashVerifyMaximumWidth> licensed_tokens{};
    std::array<std::int32_t, kMaximumConcurrency> licensed_counts{};
    std::array<std::int32_t, kMaximumConcurrency> accepted_drafts{};
    // Tree rounds: the accepted root path's columns (row stride = the round width, -1 beyond A)
    // and the depth at which it left the main chain (0 when it stayed on it, -1 for a chain row).
    std::array<std::int32_t, kMaximumConcurrency * kDFlashVerifyMaximumWidth> accepted_path{};
    std::array<std::int32_t, kMaximumConcurrency> accepted_branch{};
};

// Every main-head logits buffer (the step, ordinary decode and verification frames) holds
// RoundStateSpec::logits: the head's FP32 sums by default, or BF16. The drafters' proposal logits are BF16.
struct OrdinaryDecodeStateLayout {
    LayoutRegion ingress;
    LayoutRegion egress;
    TensorRegion logits;
    TensorRegion hidden;
};

struct MtpPrefillStateLayout {
    TensorRegion position;
    TensorRegion ar_hidden;
    TensorRegion draft_tokens;
    TensorRegion target_input_ids;
    TensorRegion target_positions;
};

struct DFlashPrefillStateLayout {
    LayoutRegion ingress;
    TensorRegion local_append_count;
};

struct MtpDecodeStateLayout {
    LayoutRegion ingress;
    LayoutRegion egress;
    TensorRegion verify_ids;
    TensorRegion target_positions;
    TensorRegion target_argmax;
    TensorRegion target_logits;
    TensorRegion target_hidden;
    TensorRegion target_continuation_hidden;
    TensorRegion proposal_logits;
    TensorRegion alignment_ids;
    TensorRegion alignment_hidden;
    TensorRegion ar_hidden;
    TensorRegion next_hidden;
    TensorRegion ar_positions;
    TensorRegion ar_rope_positions;
    TensorRegion ar_valid_columns;
    // Tree rounds: each row's device-built tree (ops::SpeculativeTreeRow), its I32 [W,B] ancestor
    // masks and each verified column's I32/FP32 [16,W-1,B] candidates and law.
    std::optional<TensorRegion> tree_rows;
    std::optional<TensorRegion> tree_masks;
    std::optional<TensorRegion> tree_candidates;
    std::optional<TensorRegion> tree_q;
};

struct DFlashDecodeStateLayout {
    LayoutRegion ingress;
    LayoutRegion egress;
    TensorRegion proposal_ids;
    TensorRegion proposal_positions;
    TensorRegion verify_positions;
    std::optional<TensorRegion> candidate_ids;
    std::optional<TensorRegion> proposal_q;
    TensorRegion append_positions;
    TensorRegion append_counts;
    TensorRegion draft_tokens;
    TensorRegion verify_ids;
    TensorRegion target_argmax;
    TensorRegion target_logits;
    TensorRegion target_hidden;
    TensorRegion target_continuation_hidden;
    // Tree rounds: each row's device-built tree (ops::SpeculativeTreeRow) and its I32
    // [W,B] ancestor masks.
    std::optional<TensorRegion> tree_rows;
    std::optional<TensorRegion> tree_masks;
    // adaptive-dflash: the proposal of the whole block (I32 [K,B] drafts, DFlash2 I32/FP32
    // [16,K,B] candidates and laws) and each draft's FP32 [K,B] probability (DFlash2) or
    // log-probability (DFlash) under the drafter, kept from the proposal graph to the verify graph.
    std::optional<TensorRegion> block_drafts;
    std::optional<TensorRegion> block_candidates;
    std::optional<TensorRegion> block_q;
    std::optional<TensorRegion> block_confidence;
};

// Constrained-generation controls (TokenConstraint): each lane's permitted sets, the per-column
// descriptors of the round being executed and the probability records it produces, and the
// tokens it observes with their log-probabilities.
struct TokenConstraintStateLayout {
    TensorRegion choices;
    TensorRegion counts;
    TensorRegion descriptors;
    TensorRegion records;
    TensorRegion observe;
    TensorRegion observed;
};

// Most logits columns one round constrains: every row at the widest verification.
inline constexpr std::int32_t kTokenConstraintColumns = static_cast<std::int32_t>(
    kMaximumConcurrency * std::max(kDFlashVerifyMaximumWidth, kMtpVerifyMaximumWidth));

struct RoundStateLayout {
    RoundStateSpec spec;
    std::optional<TokenConstraintStateLayout> constraint;
    std::optional<OrdinaryDecodeStateLayout> ordinary;
    TensorRegion token;
    TensorRegion pos;
    TensorRegion rope_pos;
    TensorRegion rope_delta;
    TensorRegion logits;
    TensorRegion text_kv_table_row;
    TensorRegion backend_kv_table_row;
    TensorRegion loop_lane_omega;
    TensorRegion ablate_lane_on;
    std::optional<MtpPrefillStateLayout> mtp;
    std::optional<DFlashPrefillStateLayout> dflash_prefill;
    std::optional<MtpDecodeStateLayout> mtp_decode;
    std::optional<DFlashDecodeStateLayout> dflash_decode;
    bool complete = false;
};

struct OrdinaryDecodeState {
    DeviceSpan ingress;
    DeviceSpan egress;
    Tensor tokens;
    Tensor cache_positions;
    Tensor rope_positions;
    Tensor text_kv_table_rows;
    Tensor state_source_slots;
    Tensor state_destination_slots;
    const ops::SamplingConfig* sampling = nullptr;
    Tensor sampled_tokens;
    Tensor logits;
    Tensor hidden;

    OrdinaryDecodeState() = default;
    OrdinaryDecodeState(DeviceSpan backing, const OrdinaryDecodeStateLayout& layout,
                        std::uint32_t batch_capacity);
};

// The two planning calls expose one deliberate exact-target extension seam after scalar logits.
// This lets a target retain its schedule-sized prefill activation at the established physical
// address without making that activation part of the family round contract.
[[nodiscard]] RoundStateLayout begin_round_state_layout(LayoutBuilder& builder,
                                                        const RoundStateSpec& spec);
void complete_round_state_layout(LayoutBuilder& builder, RoundStateLayout& layout);

struct MtpPrefillState {
    Tensor position;
    Tensor ar_hidden;
    Tensor draft_tokens;
    Tensor target_input_ids;
    Tensor target_positions;

    MtpPrefillState() = default;
    MtpPrefillState(DeviceSpan backing, const MtpPrefillStateLayout& layout);
};

struct DFlashPrefillState {
    DeviceSpan ingress;
    Tensor append_count;
    Tensor state_destination_slot;
    Tensor full_kv_table_row;
    // Oversized chunks retain only their tail locally; full KV still uses append_count.
    Tensor local_append_count;

    DFlashPrefillState() = default;
    DFlashPrefillState(DeviceSpan backing, const DFlashPrefillStateLayout& layout);
};

struct MtpDecodeState {
    DeviceSpan ingress;
    DeviceSpan egress;
    Tensor anchors;
    Tensor base_frontiers;
    Tensor remaining_budgets;
    Tensor current_extents;
    Tensor target_valid_columns;
    Tensor current_drafts;
    Tensor target_rope_positions;
    Tensor text_kv_table_rows;
    Tensor mtp_kv_table_rows;
    Tensor state_source_slots;
    Tensor state_destination_slots;
    Tensor rope_deltas;
    const ops::SamplingConfig* sampling = nullptr;
    Tensor proposal_limits;
    // sampled-mtp-drafts: I32/FP32 [16,K,C] (empty in a view wider than the MTP draft window, which
    // only n-gram copy rounds take, and those run without sampled drafts; a tree round's view is
    // at its chain length).
    Tensor current_candidates;
    Tensor current_q;
    Tensor current_scores; // tree rounds: FP32 [kMtpSampledDraftRanks,K,C]
    Tensor licensed_tokens;
    Tensor licensed_counts;
    Tensor accepted_drafts;
    Tensor next_drafts;
    Tensor next_extents;
    Tensor next_probabilities; // FP32, as next_drafts
    // sampled-mtp-drafts: I32/FP32 [16,C,steps], step-major as next_drafts.
    Tensor next_candidates;
    Tensor next_q;
    Tensor next_scores; // FP32 [kMtpSampledDraftRanks,C,steps]
    // Tree rounds (empty without tree families): the round's tree rows, ancestor masks, column
    // candidates and laws ([16,W-1,C]), and the accepted path (I32 [W,C]) and branch depth ([C]).
    Tensor tree_rows;
    Tensor tree_masks;
    Tensor tree_candidates;
    Tensor tree_q;
    Tensor accepted_path;
    Tensor accepted_branch;
    Tensor verify_ids;
    Tensor target_positions;
    Tensor target_argmax;
    Tensor target_logits;
    Tensor target_hidden;
    Tensor target_continuation_hidden;
    Tensor proposal_logits;
    Tensor alignment_ids;
    Tensor alignment_hidden;
    Tensor ar_hidden;
    Tensor next_hidden;
    Tensor ar_positions;
    Tensor ar_rope_positions;
    Tensor ar_valid_columns;
    // The columns target_logits holds (RoundStateSpec::verify_columns).
    std::int32_t verify_columns = 0;

    MtpDecodeState() = default;
    MtpDecodeState(DeviceSpan backing, const MtpDecodeStateLayout& layout,
                   std::uint32_t batch_capacity, std::uint32_t draft_window);
    // The frame viewed for a round that verifies k drafts per row and proposes next_k: every round
    // tensor becomes a dense [k+1,C] (or [k,C]) view of the native storage (target_logits: the rows
    // its verify_columns hold at that width, at most C) and the step-major AR tensors keep their row
    // stride. A tree round (chain != 0) views its current sparse planes at its chain length.
    [[nodiscard]] MtpDecodeState narrowed(std::uint32_t k, std::uint32_t next_k,
                                          std::uint32_t chain = 0) const;
};

struct DFlashDecodeState {
    DeviceSpan ingress;
    DeviceSpan egress;
    Tensor anchors;
    Tensor execution_frontiers;
    Tensor context_frontiers;
    Tensor proposal_extents;
    Tensor target_valid_columns;
    Tensor proposal_valid_columns;
    Tensor target_rope_positions;
    Tensor text_kv_table_rows;
    Tensor dflash_kv_table_rows;
    Tensor active_lanes;
    Tensor state_source_slots;
    Tensor state_destination_slots;
    const ops::SamplingConfig* sampling = nullptr;
    Tensor licensed_tokens;
    Tensor licensed_counts;
    Tensor accepted_drafts;
    Tensor tree_rows;
    Tensor tree_masks;
    Tensor accepted_path;
    Tensor accepted_branch;
    Tensor proposal_ids;
    Tensor proposal_positions;
    Tensor verify_positions;
    Tensor candidate_ids;
    Tensor proposal_q;
    Tensor append_positions;
    Tensor append_counts;
    Tensor draft_tokens;
    Tensor verify_ids;
    Tensor target_argmax;
    Tensor target_logits;
    Tensor target_hidden;
    Tensor target_continuation_hidden;
    // adaptive-dflash's block proposal (DFlashDecodeStateLayout::block_*); empty without it. A
    // narrowed view keeps them at the block's width.
    Tensor block_drafts;
    Tensor block_candidates;
    Tensor block_q;
    Tensor block_confidence;
    // The columns target_logits holds (RoundStateSpec::verify_columns).
    std::int32_t verify_columns = 0;

    DFlashDecodeState() = default;
    DFlashDecodeState(DeviceSpan backing, const DFlashDecodeStateLayout& layout,
                      std::uint32_t batch_capacity, std::uint32_t draft_window);
    // The same storage viewed as a dense round of k drafts per row, for every row capacity
    // (target_logits: the rows its verify_columns hold at that width); the append-context geometry
    // keeps its native width. k equal to the native width is identity.
    [[nodiscard]] DFlashDecodeState narrowed(std::uint32_t k) const;
};

// TokenConstraint::capture_logits (measurement only): the staged columns whose whole public rows
// constrain_round_logits copies to the host before the mask, and the copies (in the logits' dtype). Eager
// rounds only: a captured CUDA graph cannot copy to pageable memory, so a capturing request needs
// EngineOptions::use_cuda_graph off.
struct LogitsCapture {
    std::vector<std::uint8_t> columns; // 1: copy this column's row
    std::vector<std::byte> rows;
    DType dtype        = DType::FP32;
    std::int32_t vocab = 0;

    [[nodiscard]] bool any() const noexcept {
        return std::find(columns.begin(), columns.end(), std::uint8_t{1}) != columns.end();
    }
    // Column `column`'s row widened to binary32.
    [[nodiscard]] std::vector<float> row(std::size_t column) const;
};

struct TokenConstraintState {
    // The program's capture of whole rows (non-owning; null when the program records none).
    LogitsCapture* capture = nullptr;
    // I32 [kTokenConstraintChoices, lanes * kMaximumConstraintSets]: set s of lane l is column
    // l * kMaximumConstraintSets + s; counts is I32 [lanes * kMaximumConstraintSets].
    Tensor choices;
    Tensor counts;
    // I32 [kTokenConstraintColumns], -1 where unconstrained (ops::constrain_logits encoding).
    Tensor descriptors;
    // FP32 [kTokenConstraintRecord, kTokenConstraintColumns].
    Tensor records;
    // I32 [kTokenObserveTokens, kTokenConstraintColumns], -1 where nothing is observed, and FP32
    // [kTokenObserveRecord, kTokenConstraintColumns] (ops::constrain_logits observations).
    Tensor observe;
    Tensor observed;

    // The first `columns` descriptors and records, for a logits view of that many columns.
    [[nodiscard]] Tensor descriptor_view(std::int32_t columns) const {
        return descriptors.slice(0, 0, columns);
    }
    [[nodiscard]] Tensor record_view(std::int32_t columns) const {
        return records.slice(1, 0, columns);
    }
    [[nodiscard]] Tensor observe_view(std::int32_t columns) const {
        return observe.slice(1, 0, columns);
    }
    [[nodiscard]] Tensor observed_view(std::int32_t columns) const {
        return observed.slice(1, 0, columns);
    }
};

struct RoundState {
    // An artifact with offloaded experts: the Program's experts (ProgramOffload::experts), which every
    // forward's offloaded MoE layers read; null otherwise.
    execution::OffloadedExperts* offloaded_experts = nullptr;
    // The Program's stream for weights brought into L2 ahead of a round's layers; null: none are.
    WeightsAhead* weights_ahead = nullptr;
    std::optional<OrdinaryDecodeState> ordinary;
    std::optional<TokenConstraintState> constraint;
    Tensor token;
    Tensor pos;
    Tensor rope_pos;
    Tensor rope_delta;
    Tensor logits;
    Tensor text_kv_table_row;
    Tensor backend_kv_table_row;
    // LoopCD-Hidden's weight of each lane, FP32 [lanes] by KV table row: the model's omega, or 0 for a request that
    // runs without it (ProgramImpl::write_loop_lane). Empty without LoopCD.
    Tensor loop_lane_omega;
    // --dynamic-ablation's cut byte of each lane, U8 [lanes] by KV table row (ops::DirectionCut::lane_on): non-zero
    // where the bound request runs the sidecar's cuts (ProgramImpl::write_ablation_lane). Empty without the option.
    Tensor ablate_lane_on;
    // Host only: the loop depth the next forward runs (execution::LoopParameters::depth; 0 the deepest), set by the
    // Program before each forward from its rows' depth (ProgramImpl::select_loop_depth).
    std::uint32_t loop_depth = 0;
    std::optional<MtpPrefillState> mtp;
    std::optional<DFlashPrefillState> dflash_prefill;
    std::optional<MtpDecodeState> mtp_decode;
    std::optional<DFlashDecodeState> dflash_decode;

    RoundState() = default;
    RoundState(DeviceSpan backing, const RoundStateLayout& layout);
};

// The MTP drafter's BF16 [rows,1] prefill and bridge proposal logits: the step logits' storage (FP32 or
// BF16), whose sample (the proposal's anchor) has been taken when the drafter writes it.
[[nodiscard]] inline Tensor mtp_draft_logits(const RoundState& io) {
    return Tensor(io.logits.data, DType::BF16, {io.logits.ne[0], 1});
}

// Applies the staged constraint descriptors to `logits` ([rows,C], or [rows,K+1,B] viewed as
// C = (K+1)*B columns) before a sampler or acceptance reads it; `argmax` (I32, C elements, or
// null) is a precomputed greedy choice to keep consistent. No-op without constraint controls.
void constrain_round_logits(const RoundState& io, const Tensor& logits, const Tensor* argmax,
                            std::int32_t token_domain, cudaStream_t stream);

} // namespace infernix::models::qwen3_5
