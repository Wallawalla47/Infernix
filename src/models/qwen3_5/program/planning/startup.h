#pragma once
#include "models/qwen3_5/program/internal.h"

#include "core/cyclic_kv_cache.h"
#include "core/dtype.h"
#include "core/gdn_replay_records.h"
#include "core/layout.h"
#include "core/tensor.h"
#include "models/qwen3_5/state/decoder_state.h"
#include "models/qwen3_5/program/round_buffers.h"
#include "models/qwen3_5/program/speculative/dflash_width_policy.h"
#include "models/qwen3_5/state/state_image.h"
#include "models/load_options.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace infernix::models::qwen3_5::detail {

struct ProgramOffloadOptions;

using TensorLayout                              = TensorRegion;

// Where a speculative round's proposals come from: the backend's neural drafter, n-gram copies
// (rows of a batched copy round without a copy keep their neural proposal), a draft tree built on
// the device from the drafter's candidates (verify_drafts = tree columns - 1), or an n-gram tree
// round (--ngram-tree-nodes): a copy round in which some row's copy sources continue differently,
// whose rows verify the host-built tree of their sources, or a chain (a copy, or the neural proposal),
// at the tree's width.
enum class SpeculativeRoundKind : std::uint8_t { Neural, Ngram, Tree, NgramTree };

// Whether rounds of `kind` verify tree rows (ancestor masks, tree acceptance and compaction).
[[nodiscard]] constexpr bool verifies_tree(SpeculativeRoundKind kind) noexcept {
    return kind == SpeculativeRoundKind::Tree || kind == SpeculativeRoundKind::NgramTree;
}

// One CUDA-Graph family of speculative decode rounds. Every round of the family verifies
// verify_drafts proposals per row on the decode frame viewed at that width and records ReplaySSM
// transitions through the record view of the same width.
struct SpeculativeRoundShape {
    SpeculativeRoundKind kind   = SpeculativeRoundKind::Neural;
    std::uint32_t verify_drafts = 0;
    // The family serves only rounds of one row (adaptive-mtp draft lengths, adaptive-dflash widths
    // outside the batch lengths: mtp_draft_policy.h, dflash_width_policy.h).
    bool single_row = false;
    // adaptive-dflash: the family's Forward only verifies; the round's proposal graph drafted the
    // whole block first (ProgramImpl::dflash_propose_graphs) and its width was chosen from it.
    bool split = false;
    // adaptive-dflash with a batch length (fast_paths.h, dflash_batch_drafts): the plain neural
    // family rounds of several rows run, drafting and verifying that length; it serves no one row.
    bool batch_only = false;
};

// The drafts an MTP round of `shape` proposes for the next round. A neural round proposes at its
// own draft length (the configured window, or with adaptive-mtp each length's own family); a copy
// round proposes at the configured window.
[[nodiscard]] inline std::uint32_t mtp_proposal_drafts(const SpeculativeRoundShape& shape,
                                                       std::uint32_t neural_draft_window) noexcept {
    return shape.kind == SpeculativeRoundKind::Neural ? shape.verify_drafts : neural_draft_window;
}

// Whether a round of the family with `batch_size` rows proposes through the gated proposal chain
// (ExecutionSchedule::mtp_proposal_chain): a one-row neural round then proposes up to the
// configured window, and the device stops it at the round's proposal limit (the draft-length
// policy's choice), so its verify width (the family) and its proposal depth are chosen apart.
[[nodiscard]] inline bool mtp_chained_round(const SpeculativeRoundShape& shape, std::uint32_t batch_size,
                                            bool chain) noexcept {
    return chain && shape.kind == SpeculativeRoundKind::Neural && batch_size == 1U;
}

// The drafts a round of the family with `batch_size` rows proposes (its graph's proposal steps).
[[nodiscard]] inline std::uint32_t mtp_proposal_drafts(const SpeculativeRoundShape& shape,
                                                       std::uint32_t neural_draft_window,
                                                       std::uint32_t batch_size, bool chain) noexcept {
    return mtp_chained_round(shape, batch_size, chain) ? neural_draft_window
                                                       : mtp_proposal_drafts(shape, neural_draft_window);
}

// The deepest proposal of any of the family's rounds, which its graph profiles and attention
// envelopes cover.
[[nodiscard]] inline std::uint32_t mtp_family_proposal_drafts(const SpeculativeRoundShape& shape,
                                                              std::uint32_t neural_draft_window,
                                                              bool chain) noexcept {
    return mtp_proposal_drafts(shape, neural_draft_window, 1U, chain);
}

// The tree widths (columns per row, anchor included) each batch size's all-neural rounds
// may verify. A fixed table gives a batch size one tree width or the chain; automatic mode lets
// rounds of up to automatic_max_batch rows choose between the chain and every automatic width.
struct TreeWidthPlan {
    std::array<std::uint32_t, kMaximumConcurrency> fixed{};
    std::vector<std::uint32_t> automatic; // ascending; empty outside automatic mode
    std::uint32_t automatic_max_batch = 0;
    // The automatic trees are free ones (ops::SpeculativeTreeShape::free_chain) over the drafter's whole block: adaptive-dflash's
    // rounds of up to automatic_max_batch rows verify them in place of its chains, the wider ones below long_context (DFlashTrees).
    bool free_chain            = false;
    std::uint32_t long_context = 0;
    // Free trees of rounds of more rows, over the batch length's proposal; 0: chains.
    std::uint32_t batch_columns = 0;

    [[nodiscard]] std::uint32_t free_columns(std::uint32_t batch_size, std::uint32_t context) const noexcept {
        if (batch_size > automatic_max_batch) { return batch_columns; }
        return context < long_context ? automatic.back() : automatic.front();
    }

    [[nodiscard]] bool automatic_mode() const noexcept { return !automatic.empty(); }

    // Whether an all-neural round of batch_size rows may verify a tree of `columns` columns.
    [[nodiscard]] bool tree(std::uint32_t batch_size, std::uint32_t columns) const noexcept {
        if (automatic_mode()) {
            if (batch_size > automatic_max_batch) { return columns != 0 && columns == batch_columns; }
            return std::find(automatic.begin(), automatic.end(), columns) != automatic.end();
        }
        return columns != 0 && fixed[batch_size - 1U] == columns;
    }

    // Whether an all-neural round of batch_size rows may verify a chain.
    [[nodiscard]] bool chain(std::uint32_t batch_size) const noexcept {
        return automatic_mode() || fixed[batch_size - 1U] == 0;
    }

    // Every tree width some batch size may verify, ascending.
    [[nodiscard]] std::vector<std::uint32_t> widths() const {
        std::vector<std::uint32_t> out = automatic;
        if (batch_columns != 0 && std::find(out.begin(), out.end(), batch_columns) == out.end()) { out.push_back(batch_columns); }
        for (const std::uint32_t columns : fixed) {
            if (columns != 0 && std::find(out.begin(), out.end(), columns) == out.end()) {
                out.push_back(columns);
            }
        }
        std::sort(out.begin(), out.end());
        return out;
    }
};

// Whether the round family of `shape` serves rounds of batch_size rows: a tree family only the batch
// sizes that may verify its width, a single-row family one row, a batch-only family every other batch
// size. Chain families serve every batch size: a round with a constrained row verifies the chain
// whatever the tree table selects.
[[nodiscard]] inline bool round_shape_serves(const SpeculativeRoundShape& shape, const TreeWidthPlan& tree_widths,
                                             std::uint32_t batch_size) noexcept {
    return (shape.kind != SpeculativeRoundKind::Tree || tree_widths.tree(batch_size, shape.verify_drafts + 1U)) &&
           (!shape.single_row || batch_size == 1U) && (!shape.batch_only || batch_size > 1U);
}

// The most target columns one round verifies (RoundStateSpec::verify_columns): each family's width
// times the most rows it serves; 0 without speculative rounds.
[[nodiscard]] inline std::uint32_t verify_column_capacity(const std::vector<SpeculativeRoundShape>& shapes,
                                                          const TreeWidthPlan& tree_widths,
                                                          std::uint32_t max_concurrency) noexcept {
    std::uint32_t columns = 0;
    for (const SpeculativeRoundShape& shape : shapes) {
        for (std::uint32_t batch = max_concurrency; batch != 0; --batch) {
            if (round_shape_serves(shape, tree_widths, batch)) {
                columns = std::max(columns, (shape.verify_drafts + 1U) * batch);
                break;
            }
        }
    }
    return columns;
}

// The GDN replay records' rows a layer at their storage width draft_window + 1: enough for the widest
// round's columns (verify_column_capacity; every lane without speculative round shapes), at most C.
[[nodiscard]] inline std::uint32_t replay_record_rows(const std::vector<SpeculativeRoundShape>& shapes,
                                                      const TreeWidthPlan& tree_widths, std::uint32_t max_concurrency,
                                                      std::uint32_t draft_window) noexcept {
    const std::uint32_t columns = verify_column_capacity(shapes, tree_widths, max_concurrency);
    const std::uint32_t width   = draft_window + 1U;
    return columns == 0 ? max_concurrency : std::min(max_concurrency, (columns + width - 1U) / width);
}

// The rows a round of `width` columns may record in storage of `rows` rows of draft_window + 1 columns
// (as the verify logits' view: the rows the columns hold, at most C).
[[nodiscard]] inline std::uint32_t replay_view_rows(std::uint32_t rows, std::uint32_t draft_window, std::uint32_t width,
                                                    std::uint32_t max_concurrency) noexcept {
    return std::min(max_concurrency, rows * (draft_window + 1U) / width);
}

// The columns one causal-scoring tile holds; its logits are [vocabulary, tile].
inline constexpr std::uint32_t kCausalScoreTile = 512;
// --dynamic-ablation: the most unread user turns' ends one prompt pass probes (a pass holding more ends after the
// kGateProbeColumns-th; ProgramImpl::ablation_fit_pass).
inline constexpr std::uint32_t kGateProbeColumns = 64;

struct DFlashPersistentLayout {
    std::optional<qwen3_5::PagedKVCacheLayout> full;
    TensorLayout prefill_features;
    TensorLayout prefill_positions;
    TensorLayout pending_features;

    [[nodiscard]] std::size_t kv_payload_bytes() const noexcept {
        return full ? full->payload_bytes() : 0;
    }
};

struct PersistentLayout {
    qwen3_5::DecoderStateLayout decoder;
    qwen3_5::StateImageDeviceLayout state_images;
    std::optional<GdnReplayRecordLayout> replay_records;
    std::optional<DFlashPersistentLayout> dflash;
    qwen3_5::RoundStateLayout round;
    TensorLayout prefill_hidden;
    std::optional<TensorLayout> score_hidden;
    // Causal scoring: the last prompt token's hidden state at every layer (BF16 [H, layers],
    // ScoreOptions::prompt_hidden_states).
    std::optional<TensorLayout> score_layer_hidden;
    // --dynamic-ablation's gate probe (a generation Program): the gate's rows at each probed user turn's end of one
    // prompt pass, BF16 [H, gate layers * kGateProbeColumns] (column c * layers + i: turn c, the gate's i-th layer).
    std::optional<TensorLayout> gate_probe;
    std::optional<TensorLayout> gate_untrimmed; // the gate reads the last layer: run_layers' untrimmed copy
    std::optional<TensorLayout> token_counts;
    std::optional<TensorLayout> sampling_config;
    std::optional<TensorLayout> grammar_masks;
    std::size_t bytes            = 0;
    std::size_t kv_payload_bytes = 0;
    // Of `bytes`, by use (ProgramImpl::memory_usage): the decoder's KV pages and tables, the StateImage pool (one slot
    // per lane, then the prefix cache's Device snapshot slots) and the DFlash drafter's KV pages and features; the
    // rest holds replay records, round inputs and outputs and sampling state.
    std::size_t kv_bytes          = 0;
    std::size_t state_image_bytes = 0;
    std::size_t drafter_bytes     = 0;
    // Elastic text KV (offloaded experts; Qwen3.5-122B design §11.1): the text KV page planes in their
    // own region of text_kv_region_bytes, reserved as virtual memory, its pages [0, text_kv_base_pages)
    // backed at startup and the rest taken from the expert frames as requests need them (ProgramImpl::
    // grow_kv). 0: the planes are in this layout (`bytes`). The plan's device reservation counts the
    // whole region, so the KV can always grow to its capacity by taking frames back.
    std::size_t text_kv_region_bytes = 0;
    std::uint32_t text_kv_base_pages = 0;
};

// The text KV pages an elastic pool backs at startup: 4,096 tokens (Qwen3.8-Flash-Next's base; candidates §22
// VM-08, 2026-10-27: ~347 MiB of frames on the 122B while contexts stay short; longer prompts grow it).
inline constexpr std::uint32_t kElasticKvBaseTokens = 4096;

struct VisionWorkspacePlan {
    std::int32_t output_hidden         = 0;
    std::uint32_t max_merged_tokens    = 0;
    std::size_t general_capacity_bytes = 0;
    std::size_t encode_peak_bytes      = 0;
    std::size_t handoff_offset_bytes   = 0;
    std::size_t handoff_capacity_bytes = 0;
    std::size_t capacity_bytes         = 0;
};

struct WorkspacePlan {
    std::size_t text_prefill     = 0;
    // With offloaded experts: a full-width text (MTP) prefill pass, lent by the expert cache for each
    // pass wider than kOffloadedMoeStaticColumns (text_prefill and mtp_prefill then plan that width);
    // 0 otherwise.
    std::size_t text_prefill_wide = 0;
    std::size_t mtp_prefill_wide  = 0;
    // With lent passes: the wider of the two plans at widths 512, 1,024, ... below the chunk, then the chunk
    // (ascending), so a pass can borrow what its width needs (ProgramOffload::wide_bytes).
    std::vector<std::pair<std::int32_t, std::size_t>> prefill_wide_ladder;
    std::size_t ordinary_round   = 0;
    std::size_t mtp_prefill      = 0;
    std::size_t mtp_round        = 0;
    std::size_t dflash_context   = 0;
    std::size_t dflash_round     = 0;
    std::size_t causal_score     = 0;
    std::size_t general_capacity = 0;
    std::optional<VisionWorkspacePlan> vision;
    std::size_t capacity = 0;
};

struct SequencePlanningInputs {
    const execution::Parameters* parameters = nullptr;
    std::uint32_t neural_draft_window       = 0;
    // Every speculative round family the engine captures; draft_window is their widest width.
    std::vector<SpeculativeRoundShape> round_shapes;
    // adaptive-dflash: the configuration's measured round costs (with split round shapes).
    DFlashWidthCosts dflash_width_costs;
    // Tree verification: the tree widths of each batch size and the most root-to-leaf
    // paths a tree row may hold.
    TreeWidthPlan tree_widths;
    std::uint32_t draft_tree_paths          = 0;
    std::uint32_t ngram_draft_window        = 0;
    // The copy window of rounds of several rows (0: ngram_draft_window).
    std::uint32_t ngram_batch_window        = 0;
    std::uint32_t ngram_min_match           = 12;
    // N-gram tree rounds' columns (the NgramTree family's width), 0 without them.
    std::uint32_t ngram_tree_nodes          = 0;
    std::uint32_t capacity                  = 0;
    std::uint32_t max_concurrency           = 1;
    std::uint32_t prefill_chunk             = 0;
    // Widest staged prefill step (idle-wide-prefill), a multiple of prefill_chunk; prefill_chunk
    // when the fast path is off. Prefill buffers and the prefill workspace are planned at it.
    std::uint32_t idle_prefill_width        = 0;
    ExecutionSchedule execution_schedule;
    std::uint32_t draft_window              = 0;
    SpeculativeBackend speculative_backend  = SpeculativeBackend::None;
    KvCacheStorage kv_storage               = KvCacheStorage::BFloat16;
    ProposalHead proposal_head              = ProposalHead::Full;
    models::LoadOptions features;
    bool use_cuda_graph               = true;
    bool causal_scoring               = false;
    // KJ-02: the prefill-groups fast path is selected (with two or more lanes): prompts admitted together
    // prefill their last passes in one call (ProgramImpl::advance_prefill_group).
    bool prefill_groups               = false;
    // --dynamic-ablation on (docs/ablate.md#dynamic-ablation): the Program gates its requests (generation) or scores
    // on the stock model (causal scoring); its rounds' cuts read one byte a lane (RoundState::ablate_lane_on).
    bool dynamic_ablation             = false;
    int device                        = 0;
    // --vram-past-budget: the Program checks its allocations against the budget plus the allowance its KV was sized in.
    bool vram_past_budget             = false;
    std::int32_t multiprocessor_count = 0;
    ContextCacheOptions context_cache;
    // Offloaded experts: the offload engine's staging and tables (ProgramOffload::fixed_bytes), allocated
    // when the Program starts it; 0 otherwise.
    std::uint64_t offload_fixed_bytes = 0;
};

struct SequencePlanImpl {
    const execution::Parameters* parameters = nullptr;
    std::uint32_t neural_draft_window       = 0;
    std::vector<SpeculativeRoundShape> round_shapes;
    DFlashWidthCosts dflash_width_costs;
    // Tree verification: the tree widths of each batch size and the most root-to-leaf
    // paths a tree row may hold.
    TreeWidthPlan tree_widths;
    std::uint32_t draft_tree_paths          = 0;
    std::uint32_t ngram_draft_window        = 0;
    std::uint32_t ngram_batch_window        = 0;
    std::uint32_t ngram_min_match           = 12;
    std::uint32_t ngram_tree_nodes          = 0;
    std::uint32_t capacity                  = 0;
    std::uint32_t kv_capacity               = 0;
    std::uint32_t main_page_groups          = 0;
    std::uint32_t max_concurrency           = 1;
    std::uint32_t prefill_chunk             = 0;
    std::uint32_t idle_prefill_width        = 0;
    ExecutionSchedule execution_schedule;
    std::uint32_t draft_window              = 0;
    SpeculativeBackend speculative_backend  = SpeculativeBackend::None;
    KvCacheStorage kv_storage               = KvCacheStorage::BFloat16;
    ProposalHead proposal_head              = ProposalHead::Full;
    models::LoadOptions features;
    bool use_cuda_graph               = true;
    bool causal_scoring               = false;
    // KJ-02: the prefill-groups fast path is selected (with two or more lanes): prompts admitted together
    // prefill their last passes in one call (ProgramImpl::advance_prefill_group).
    bool prefill_groups               = false;
    bool dynamic_ablation             = false; // SequencePlanningInputs::dynamic_ablation
    int device                        = 0;
    // --vram-past-budget: the Program checks its allocations against the budget plus the allowance its KV was sized in.
    bool vram_past_budget             = false;
    std::int32_t multiprocessor_count = 0;
    ContextCacheOptions context_cache;
    PersistentLayout persistent;
    WorkspacePlan workspace;
    std::size_t graph_allowance_bytes    = 0;
    std::uint64_t offload_fixed_bytes    = 0; // SequencePlanningInputs::offload_fixed_bytes
    std::size_t device_reservation_bytes = 0;
};

// Whether a scoring window leaves its state for the next one (models/score_beginning.h), in a state image of its own. Not on the
// lossless route, which scores a window in one call, nor with offloaded experts: the call end that it needs streams every expert
// once more.
[[nodiscard]] inline bool keeps_score_beginning(const SequencePlanImpl& plan) {
    return plan.causal_scoring && !plan.execution_schedule.lossless && !plan.parameters->model.offloaded_experts();
}

struct SequencePlannerImpl {
    SequencePlanningInputs inputs;
    runtime::SequenceCapacityCurve curve;
    std::unique_ptr<SequencePlanImpl> minimum;
};

// `idle_prefill_width` plans an idle-wide-prefill width (one of idle_prefill_widths_impl); zero
// plans prefill steps of the chunk only. `offload` (offloaded experts): the options of the Program's
// offload engine, whose staging and tables the plan reserves (offload_fixed_bytes).
[[nodiscard]] std::unique_ptr<qwen3_5::detail::SequencePlannerImpl>
make_sequence_planner_impl(const execution::Parameters& parameters, DeviceContext& device,
                           const EngineOptions& options, std::uint32_t idle_prefill_width = 0,
                           const ProgramOffloadOptions* offload = nullptr);
// The idle-wide-prefill widths a plan may take, widest first (planning/idle_prefill.h); empty
// unless the fast path is selected and some width is wider than the chunk.
[[nodiscard]] std::vector<std::uint32_t>
idle_prefill_widths_impl(const execution::Parameters& parameters, const EngineOptions& options);
// qwen3_5::resolve_auto_draft_length (program.h).
[[nodiscard]] std::uint32_t resolve_auto_draft_length_impl(const execution::Parameters& parameters,
                                                           EngineOptions& options);
// qwen3_5::resolve_auto_ngram (program.h).
[[nodiscard]] std::uint32_t resolve_auto_ngram_impl(const Model& model, EngineOptions& options);

// TEMPORARY A/B switches of the Qwen3.5 MTP drafting package (rank 5 of the 2026-10-21 candidates),
// read once from the environment ("1" sets a flag); each defaults to today's behaviour:
//   INFERNIX_TMP_QWEN35_MTP_CALIBRATED  one-row rounds verify their calibrated extent (mtp_calibrated_extent)
//   INFERNIX_TMP_QWEN35_MTP_DRAFT_LOG   a file path: one line per verified MTP row (the offline cut replay)
struct MtpDraftSwitches {
    bool calibrated = false;
    std::string draft_log;
};
[[nodiscard]] const MtpDraftSwitches& mtp_draft_switches();
// qwen3_5::mtp_draft_switch_report (program.h).
[[nodiscard]] std::string mtp_draft_switch_report_impl(const execution::Parameters& parameters,
                                                       const EngineOptions& options);
[[nodiscard]] std::unique_ptr<SequencePlanImpl>
finalize_sequence_plan_impl(std::unique_ptr<qwen3_5::detail::SequencePlannerImpl> planner,
                            std::uint32_t main_page_groups);

} // namespace infernix::models::qwen3_5::detail
