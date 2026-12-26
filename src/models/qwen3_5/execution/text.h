#pragma once
#include "models/qwen3_5/program/internal.h"


#include "core/arena.h"
#include "core/device.h"
#include "core/gdn_replay_records.h"
#include "core/linear_attention_state.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "infernix/ops/sampling.h"
#include "infernix/ops/softmax_attention.h"
#include "infernix/ops/speculative_tree.h"
#include "infernix/ops/sparse_moe.h"
#include "models/qwen3_5/state/decoder_state.h"
#include "models/qwen3_5/state/state_image.h"
#include "models/qwen3_5/frontend/prepared_prompt.h"
#include "models/qwen3_5/program/round_buffers.h"
#include "models/qwen3_5/execution/offloaded_moe.h"
#include "models/weights_ahead.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

namespace infernix::models::qwen3_5::execution {

struct LosslessCache;

using Phase = qwen3_5::TextPhase;

enum class GdnStateAction : std::uint8_t {
    UpdateInPlace,
    RecordForReplay,
};

// --dynamic-ablation (docs/ablate.md#dynamic-ablation): which of an --ablate sidecar's cuts a call runs.
enum class AblateCutCall : std::uint8_t {
    // The default. With RoundState::ablate_lane_on bound, each column's cut switched by its lane's byte (a decode or
    // verification round: a CUDA Graph replays it for whichever lanes it holds); without, every cut (--ablate).
    Lanes,
    // An eager call whose lanes all run stock: the plain writes, the stock model's kernels and bits.
    None,
    // An eager call whose lanes all run cut: the --ablate cuts.
    All,
};

struct NullTap {
    static constexpr bool enabled = false;
    [[nodiscard]] static constexpr bool reads_layer(int) noexcept { return false; }
};

// Causal scoring's hidden-state capture (ScoreOptions::prompt_hidden_states): every stored layer's output residual (the
// residual after layer L) at one absolute prompt position, into column L of `out` (BF16 [H, stored layers]); rows[L]
// counts the writes. With a loop adapter the forward's layers are visits: `row_of` gives each visit's stored layer, or
// -1 for a core visit before the last pass (whose output is no stored layer's). The prefill tells it each window's
// first position and width (begin_window).
struct HiddenStateSink {
    static constexpr bool enabled = true;
    Tensor out;
    std::int64_t position           = -1;
    std::vector<std::uint8_t>* rows = nullptr;
    std::vector<std::int32_t> row_of; // empty: the identity
    std::int64_t window_first       = 0;
    std::int32_t window_columns     = 0;

    // Every layer is read, so the last layer's tail runs over every column (YC-01 trims none).
    [[nodiscard]] static constexpr bool reads_layer(int) noexcept { return true; }
    void begin(const Tensor&) noexcept {}
    void begin_window(std::int64_t first, std::int32_t columns) noexcept {
        window_first   = first;
        window_columns = columns;
    }
    void capture_layer(int visit, const Tensor& value, cudaStream_t stream);
};

struct PrefillChunkResult {
    std::uint32_t processed_tokens = 0;
    bool finalized                 = false;
    // --dynamic-ablation (TextContext::set_after_layers): the gate cut the request during this pass, which ended after
    // its layers (processed_tokens 0; its KV and state past the pass's start are not the request's).
    bool ablation_cut = false;
    runtime::ExecutionTiming timing;
};

struct DFlashFeatureSink {
    static constexpr bool enabled = true;
    // A prefill window's features and positions from its column `first` on (a pair window's tail starts past 0).
    using PrefillConsumer         = std::function<void(const Tensor& features, const Tensor& positions, std::int32_t first)>;

    Tensor* features                  = nullptr;
    Tensor* positions                 = nullptr;
    Tensor* batch_features            = nullptr;
    const Tensor* batch_lanes         = nullptr;
    const Tensor* batch_valid_columns = nullptr;
    std::int32_t batch_width          = 0;
    std::int32_t batch_size           = 0;
    std::span<const std::uint32_t> layers;
    PrefillConsumer consume_prefill;
    std::uint32_t captured_mask = 0;
    std::int32_t active_tokens  = 0;

    void begin(const Tensor& value);
    // Whether capture_layer records this layer's output (every column of the call).
    [[nodiscard]] bool reads_layer(int layer) const noexcept {
        return std::find(layers.begin(), layers.end(), static_cast<std::uint32_t>(layer)) != layers.end();
    }
    void capture_layer(int layer, const Tensor& value, cudaStream_t stream);
    void capture_positions(const Tensor& source, cudaStream_t stream);
    // The drafter takes the window's columns [first, first + count) (the call's capture covers them all).
    void consume_prefill_columns(std::int32_t first, std::int32_t count);
};

// --dynamic-ablation's gate probe (docs/ablate.md#dynamic-ablation): the gate's layers' output residuals at a prompt
// pass's unread user messages' ends, into `out` (BF16 [H, layers x columns], column c * layers + i for the pass's
// columns[c] and gate layer layers[i]); rows[i] counts layer i's captures. It forwards to the pass's DFlash prefill
// capture when the drafter runs (`dflash`).
struct GateProbeTap {
    static constexpr bool enabled = true;
    Tensor out;
    std::span<const std::uint32_t> layers;
    std::span<const std::int32_t> columns; // the pass's columns (from its first position)
    std::vector<std::uint8_t>* rows = nullptr;
    DFlashFeatureSink* dflash       = nullptr;
    std::int32_t window_columns     = 0; // the pass's window (a Vision chunk may end it before the call's width)

    // The columns this pass captured: the first `captured()` of `columns` (the rest lie past its window, for the next).
    [[nodiscard]] std::size_t captured() const noexcept {
        return static_cast<std::size_t>(
            std::count_if(columns.begin(), columns.end(), [&](std::int32_t c) { return c < window_columns; }));
    }
    void begin_window(std::int64_t, std::int32_t columns_in_window) noexcept { window_columns = columns_in_window; }
    [[nodiscard]] bool reads_layer(int layer) const noexcept {
        return std::find(layers.begin(), layers.end(), static_cast<std::uint32_t>(layer)) != layers.end() ||
               (dflash != nullptr && dflash->reads_layer(layer));
    }
    // Whether the drafter reads `layer`'s every column (YC-01 then trims none of the last layer).
    [[nodiscard]] bool reads_every_column(int layer) const noexcept {
        return dflash != nullptr && dflash->reads_layer(layer);
    }
    // Whether the gate probes `layer` at a column inside a window of `width` columns (column 0 included).
    [[nodiscard]] bool probes(int layer, std::int32_t width) const noexcept {
        return std::find(layers.begin(), layers.end(), static_cast<std::uint32_t>(layer)) != layers.end() &&
               !columns.empty() && columns.front() < width;
    }
    // A trimmed last layer's tail (TextContext::prefill_impl): its output is valid from column trimmed_first only.
    std::int32_t trimmed_layer = -1;
    std::int32_t trimmed_first = 0;
    // [H, prefill width] BF16: a copy the last layer runs untrimmed over when the gate probes it before the trimmed
    // tail's columns (TextContext::run_layers); empty when the gate does not read the last layer.
    Tensor untrimmed;
    void begin(const Tensor& value) {
        if (dflash != nullptr) { dflash->begin(value); }
    }
    void capture_layer(int layer, const Tensor& value, cudaStream_t stream);
    void capture_positions(const Tensor& source, cudaStream_t stream) {
        if (dflash != nullptr) { dflash->capture_positions(source, stream); }
    }
    void consume_prefill_columns(std::int32_t first, std::int32_t count) {
        if (dflash != nullptr) { dflash->consume_prefill_columns(first, count); }
    }
};

class VisionPrefillSession;
class TextContext;

// KJ-02: one lane of a prefill group (TextContext::prefill_group), configured as prefill_text_chunk configures a
// lane's own pass (its KV view, state slots, KV base, pair tap, split, restore waits).
struct PrefillGroupLane {
    TextContext* card = nullptr;
    std::span<const int> ids;           // the pass's token ids
    DFlashFeatureSink* sink = nullptr;  // its drafter's prefill capture (prefill_features' columns), or null
    bool finalize           = true;     // the pass ends the lane's prompt (it samples); else it ends at its split
};

// A prefill group's host rows (pinned; the Program's PrefillGroupHost): each lane's attention table row in the
// group's order, and per finalizing lane in that order its sampling config (its grammar mask bound), its prompt
// length (the sampler's key) and, once the call's stream has run, its first output token.
struct PrefillGroupRows {
    std::array<std::int32_t, kMaximumConcurrency> kv_table_rows{};
    std::array<ops::SamplingConfig, kMaximumConcurrency> configs{};
    std::array<std::int32_t, kMaximumConcurrency> positions{};
    std::array<TokenId, kMaximumConcurrency> tokens{};
};

// sampled-mtp-drafts: one MTP proposal step's draw (ops::speculative_sample_sparse_drafts) from the
// draft head's kMtpSampledDraftRanks most probable rows.
struct SampledDraftStep {
    const ops::SamplingConfig* configs = nullptr; // device SamplingConfig[T]: the rows' samplers
    Tensor positions;                             // I32 [T]: each row's RNG position
    std::uint32_t draw = 0;                       // the step (distinct draws at one position)
    Tensor candidates;                            // I32 [16,T]: the proposal's candidate ids
    Tensor q;                                     // FP32 [16,T]: its law
    // FP32 [kMtpSampledDraftRanks,T] or empty: the head's log-probabilities of the ranks the draw
    // chose among, which rank a greedy row's alternatives in a tree round.
    Tensor scores;
};

// The Gumbel-max rows' coupling of one argmax MTP proposal step (ops::speculative_couple_drafts; the
// reproducible and lossless routes): a sampled row's draft is re-drawn under the target's key for the
// column that verifies it.
struct CoupledDraftStep {
    const ops::SamplingConfig* configs = nullptr; // device SamplingConfig[T]: the rows' samplers
    Tensor frontiers;                             // I32 [T]: each row's length when the draft is verified
    std::int32_t column = 0;                      // the draft's verification column (its step)
};

// Enqueues one prompt readout's reductions on the head's unmodified `logits` row (before any constraint mask
// writes it) and its copy to the slot's pinned results, and marks the slot enqueued. The ids, results and the
// reductions' device scratch (about 2 KiB, a scope of `work` released before the sampler's) are stream-ordered: nothing
// reads them after the stream's next reuse of that memory.
void enqueue_prompt_readout(PromptReadoutSlot& slot, const Tensor& logits, std::int32_t public_tokens,
                            WorkspaceArena& work, cudaStream_t stream);

class TextContext {
public:
    TextContext(DeviceContext& ctx, const execution::Parameters& weights, WorkspaceArena& work,
                qwen3_5::PagedKVCacheView kv, qwen3_5::StateImageDevicePool& state,
                qwen3_5::RoundState& io, Tensor& prefill_hidden, std::uint32_t prefill_chunk,
                std::uint32_t text_kv_base,
                qwen3_5::PagedKVCacheView mtp_kv           = qwen3_5::PagedKVCacheView(),
                const qwen3_5::PagedKVCache* batch_text_kv = nullptr,
                const qwen3_5::PagedKVCache* batch_mtp_kv  = nullptr);
    ~TextContext();

    TextContext(const TextContext&)            = delete;
    TextContext& operator=(const TextContext&) = delete;

    void set_proposal_head(const LinearParameters* weight, const std::int32_t* ids,
                           int count) noexcept {
        proposal_head_     = weight;
        proposal_head_ids_ = ids;
        proposal_head_n_   = count;
    }

    void set_rope_delta(std::int32_t delta) noexcept { rope_delta_ = delta; }

    void set_sampling(const ops::SamplingConfig* config) noexcept { sampling_config_ = config; }

    // Called on the prompt's final pass once its forward and head are enqueued, before its first output token is
    // sampled: the Program writes the sampling config's grammar mask there, so a grammar still compiling
    // (PUB-46) overlaps the final pass too. Null: the config is already in place.
    void set_before_first_sample(const std::function<void()>* hook) noexcept { before_first_sample_ = hook; }

    // The prompt's final pass enqueues this readout's reductions on its head's logits, before the constraint
    // mask and the sampler (enqueue_prompt_readout), and marks the slot enqueued. Null: none. A prefill group's
    // passes take none (their head is one call over every finishing row).
    void set_prompt_readout(PromptReadoutSlot* slot) noexcept { prompt_readout_ = slot; }

    // YC-01: a generation prompt reads the last layer's output only at each prefill window's last column (the
    // head on the prompt's last window; the continuation hidden, taps and rewrite checkpoints at every pass end),
    // so its last layer runs the mixer's output projection and the MLP over the window's last twenty columns (where
    // every dense projection keeps its prompt route's activation precision) and the final norm over the
    // last column; keys, values and the mixer's state still
    // cover every column. Off where every column's final hidden is read: MTP prompt preparation, causal scoring
    // (which never sets it), a drafter tapping the last layer, the lossless route; where a projection's
    // lower-precision profile has no such width (8-bit, residual terms); and where its FFN is offloaded (its pass's
    // expert route is planned for the whole width).
    void set_prefill_last_rows_only(bool on) noexcept { prefill_last_rows_only_ = on; }

    // --dynamic-ablation: the cuts this context's calls run (AblateCutCall; Lanes until set).
    void set_ablate_cut_call(AblateCutCall call) noexcept { ablate_cut_call_ = call; }
    // --dynamic-ablation's decision: called once a probing pass's layers have run (its gate probe captured), before
    // anything reads its final hidden. True (the gate cut the request): the pass ends there, with no head, sample,
    // MTP or drafter append, and reports PrefillChunkResult::ablation_cut. Null: none.
    void set_after_layers(const std::function<bool()>* decide) noexcept { after_layers_ = decide; }

    void set_prefill_gpu_timer(CudaEventTimer* timer) noexcept { prefill_gpu_timer_ = timer; }

    void set_prefill_split_frontier(std::int64_t position) noexcept {
        prefill_split_frontier_ = position;
    }

    // QK-02, the pair window: an exact prefix-cache tap at `position` inside this call's one window, taken without
    // splitting it. The GDN layers run their convolution and recurrence over the columns before the tap from the
    // source slot into `slot` (the tap's state image), then over the rest from `slot` into the destination; the tap
    // image also takes the continuation hidden at position - 1, the KV window and, with a drafter, its local ring as
    // the columns before the tap leave it. Every projection, attention and FFN runs once over the whole window. -1:
    // none.
    void set_prefill_pair_tap(std::int64_t position, std::int32_t slot) noexcept {
        prefill_pair_frontier_ = position;
        prefill_pair_slot_     = slot;
    }

    // Execution settings: prefill chunks' prompt kernels, every launch's fast-path permission and
    // the exact route's request invariance. Unset, every launch runs the default schedule.
    void set_execution_schedule(ExecutionSchedule settings) noexcept {
        execution_schedule_ = settings;
    }
    void set_rewrite_checkpoint_hidden_output(Tensor* output) noexcept {
        rewrite_checkpoint_hidden_output_ = output;
    }

    // One event per model layer: the next pass over the layer stack waits for each layer's event
    // before that layer's work (the layer's cached state is still being copied in).
    void set_layer_ready(std::span<const cudaEvent_t> events) noexcept { layer_ready_ = events; }

    // The Program's offloaded experts (an artifact with offloaded MoE layers; null otherwise) and a
    // prefill chunk's route through them: decode and verification rounds take the graphed route.
    void set_offloaded_experts(OffloadedExperts* experts, OffloadedCall prefill = {}) noexcept {
        offloaded_experts_ = experts;
        offloaded_prefill_ = prefill;
    }

    void set_mtp_proposal_extent(std::uint32_t extent) noexcept { mtp_proposal_extent_ = extent; }

    void set_linear_state_slots(std::int32_t source_slot, std::int32_t destination_slot);
    void set_gdn_state_action(GdnStateAction action, const GdnReplayRecords* replay_records);
    // Verification-tree binding for batched verification: attention uses each row's ancestor
    // masks (I32 [W,B]) and GDN convolves over and replays each row's tree (I32 [words,B]).
    // nullptr restores the chain.
    void set_verification_tree(const Tensor* tree_rows, const Tensor* ancestor_masks);
    // Moves each row's accepted tree path onto the main-chain KV cache positions of every
    // full-attention layer (ops::speculative_tree_compact_kv). `state_destination_slots` name
    // each row's StateImage slot, whose exact KV window moves with the path.
    void compact_tree_kv(const Tensor& verify_positions, const Tensor& kv_table_rows,
                         const Tensor& state_destination_slots, const Tensor& accepted_path,
                         const Tensor& accepted_drafts);

    [[nodiscard]] const LinearParameters* proposal_head() const noexcept { return proposal_head_; }

    [[nodiscard]] const std::int32_t* proposal_head_ids() const noexcept {
        return proposal_head_ids_;
    }

    [[nodiscard]] int proposal_head_n() const noexcept { return proposal_head_n_; }

    // KJ-02 (the prefill-groups fast path): several lanes' passes in one call, `lanes[0]` this context. Per layer each
    // lane's mixer runs on its own columns with its own state, as its pass alone runs it, then one MLP over every
    // column; no last-layer trim. Each finalizing lane's last final hidden goes through one head over the group's
    // rows, then the constraints and the sampler (prefill purpose, keyed by its prompt length); a lane ending at its
    // split writes its rewrite checkpoint hidden. Each lane's drafter takes its columns after the call. The final
    // hidden of every column lies in prefill_hidden's first columns, lane by lane. Text prompts only: no MTP, no
    // lossless route, no offloaded experts, no KV window; every pass within the prefill chunk.
    // `before_sample` (null: the rows are in place) writes the finishing lanes' sampling rows and constraint columns
    // once the group's forward and head are enqueued, as a single pass's before_first_sample hook does.
    [[nodiscard]] runtime::ExecutionTiming prefill_group(std::span<const PrefillGroupLane> lanes, PrefillGroupRows& rows,
                                                         const std::function<void()>* before_sample);

    [[nodiscard]] PrefillChunkResult prefill_chunk(std::span<const int> full_ids,
                                                   std::uint32_t begin,
                                                   std::uint32_t nominal_length,
                                                   bool finalize_at_end);
    [[nodiscard]] PrefillChunkResult prefill_chunk(std::span<const int> full_ids,
                                                   std::uint32_t begin,
                                                   std::uint32_t nominal_length,
                                                   bool finalize_at_end, DFlashFeatureSink& sink);
    [[nodiscard]] PrefillChunkResult prefill_chunk(std::span<const int> full_ids,
                                                   std::uint32_t begin,
                                                   std::uint32_t nominal_length,
                                                   bool finalize_at_end, HiddenStateSink& sink);
    [[nodiscard]] PrefillChunkResult prefill_chunk(std::span<const int> full_ids,
                                                   std::uint32_t begin,
                                                   std::uint32_t nominal_length,
                                                   bool finalize_at_end, GateProbeTap& probe);
    [[nodiscard]] PrefillChunkResult
    prefill_chunk(const qwen3_5::PreparedPromptData& input, std::uint32_t begin,
                  std::uint32_t nominal_length, VisionPrefillSession& vision, bool finalize_at_end);
    [[nodiscard]] PrefillChunkResult prefill_chunk(const qwen3_5::PreparedPromptData& input,
                                                   std::uint32_t begin,
                                                   std::uint32_t nominal_length,
                                                   VisionPrefillSession& vision,
                                                   bool finalize_at_end, GateProbeTap& probe);
    [[nodiscard]] PrefillChunkResult prefill_chunk(const qwen3_5::PreparedPromptData& input,
                                                   std::uint32_t begin,
                                                   std::uint32_t nominal_length,
                                                   VisionPrefillSession& vision,
                                                   bool finalize_at_end, DFlashFeatureSink& sink);
    void ordinary_decode_batch(const Tensor& ids, const Tensor& cache_positions,
                               const Tensor& rope_positions, const Tensor& kv_table_rows,
                               const Tensor& linear_state_source_slots,
                               const Tensor& linear_state_destination_slots,
                               ops::CausalAttentionExecutionEnvelope envelope, Tensor& hidden,
                               Tensor& logits);
    void target_verify_batch(const Tensor& ids, const Tensor& cache_positions,
                             const Tensor& rope_positions, const Tensor& valid_columns,
                             const Tensor& kv_table_rows, const Tensor& linear_state_source_slots,
                             const Tensor& linear_state_destination_slots,
                             ops::CausalAttentionExecutionEnvelope envelope, Tensor& hidden,
                             Tensor& logits, Tensor& target_tokens);
    void target_verify_batch(const Tensor& ids, const Tensor& cache_positions,
                             const Tensor& rope_positions, const Tensor& valid_columns,
                             const Tensor& kv_table_rows, const Tensor& linear_state_source_slots,
                             const Tensor& linear_state_destination_slots,
                             ops::CausalAttentionExecutionEnvelope envelope, Tensor& hidden,
                             Tensor& logits, Tensor& target_tokens, DFlashFeatureSink& sink);
    void mtp_forward_decode_batch(const Tensor& ids, const Tensor& hidden,
                                  const Tensor& cache_positions, const Tensor& rope_positions,
                                  const Tensor& valid_columns, const Tensor& kv_table_rows,
                                  const Tensor& state_destination_slots,
                                  ops::CausalAttentionExecutionEnvelope envelope,
                                  Tensor& mtp_hidden);
    // `probabilities` (FP32 [batch], optional): each draft's drafter probability, from the argmax's
    // own pass (ops::argmax_with_probability). `sampled` (sampled-mtp-drafts): the drafts are drawn
    // under each row's sampler instead, with their sparse proposals (no probabilities). `coupled`
    // (argmax drafts only): Gumbel-max rows re-draw their drafts under the target's keys, the
    // probabilities following (CoupledDraftStep).
    void mtp_propose_batch(const Tensor& hidden, Tensor& logits, Tensor& draft_tokens,
                           Tensor* probabilities = nullptr, const SampledDraftStep* sampled = nullptr,
                           const CoupledDraftStep* coupled = nullptr);
    void mtp_forward_batch(const Tensor& ids, const Tensor& hidden, const Tensor& positions,
                           ops::CausalAttentionExecutionEnvelope envelope, Tensor& mtp_hidden,
                           int logits_column, Tensor* logits, Tensor* draft_token,
                           const Tensor* explicit_rope_positions = nullptr,
                           const Tensor* input_embeddings        = nullptr);
    void mtp_forward_ar_step(const Tensor& token, const Tensor& previous_hidden,
                             const Tensor& position, ops::CausalAttentionExecutionEnvelope envelope,
                             Tensor& mtp_hidden, Tensor& logits, Tensor& draft_token);
private:
    [[nodiscard]] bool mtp_enabled() const noexcept {
        return mtp_kv_.valid() || batch_mtp_kv_ != nullptr;
    }

    // The exact recent-key window of one attention layer (Main Text layers, then MTP) for the
    // bound sequences: every slot indexed by the batch's destination state slots, or the single
    // sequence's destination slot. Empty for storages without a window.
    [[nodiscard]] PagedKVWindowView kv_window(std::uint32_t window_layer) const;
    [[nodiscard]] PagedKVBatchLayerView text_kv_layer(std::uint32_t layer) const;
    [[nodiscard]] PagedKVBatchLayerView mtp_kv_batch_layer() const;
    [[nodiscard]] PagedKVLayerView mtp_kv_layer() const;

    void attn_mix(const BlockParameters& weights, Tensor& x, int index, Phase phase, std::size_t layer);
    void gdn_mix(const BlockParameters& weights, Tensor& x, int index, Phase phase, std::size_t layer);
    // The mixer's output projection added to the residual (ops::linear_add). On a layer whose attention lane an
    // --ablate sidecar cuts (docs/ablate.md), the same call between a copy of the residual columns it writes and
    // ops::residual_delta_cut; without a cut, the plain call alone.
    void add_output_projection(const Tensor& input, const Weight& weight, Tensor& residual, ops::LinearPolicy policy,
                               ops::LinearRoutes routes, const ops::LoraAddend* lora, std::size_t layer);
    // q8-dual-int8 (RX-693): whether a full prompt call of `columns` columns hands `output`'s projection the producing kernel's
    // int8 planes (ops::linear_add_q8_encoded) instead of a BF16 input: the call is an unbatched prefill with no LoRA term
    // (`adapted`), no trimmed columns and no ablate cut, and the weight takes the route under the schedule's output routes.
    [[nodiscard]] bool encoded_output_projection(const LinearParameters& output, bool adapted, Phase phase, std::size_t layer,
                                                 std::int32_t columns) const;
    // The post-mixer norm and MLP added to x (mlp_write); a cut MLP lane wraps it as add_output_projection does.
    void mlp_tail(const BlockParameters& weights, Tensor& x, Phase phase,
                  const ops::SparseMoeHints& hints, std::size_t layer);
    void mlp_write(const BlockParameters& weights, Tensor& x, Phase phase, const ops::SparseMoeHints& hints,
                   std::size_t layer);
    // --ablate: a workspace copy of the residual columns a cut lane is about to write (the planner reserves it).
    [[nodiscard]] Tensor snapshot_residual(const Tensor& residual);
    // A layer lane's cut over `columns` columns as this call runs it (ablate_cut_call_): inactive where the call runs
    // none, switched per column by the lanes' bytes under AblateCutCall::Lanes with the bytes bound.
    [[nodiscard]] ops::DirectionCut lane_cut(std::size_t layer, models::AblateParameters::Lane lane,
                                             std::int32_t columns) const;
    // --dynamic-lora: a layer's operands as this call runs them (ablate_cut_call_), without the adapter's terms or with
    // them switched per column by the lanes' bytes. Nothing: `base` as it is.
    // The text model's embedding of `ids` (I32 [T]) into x (BF16 [H, T]), and its logits of the normed hidden states: the stored weights with a --lora adapter's
    // terms, which a call under --dynamic-lora takes as call_operands' projections do.
    void embed_text(const Tensor& ids, Tensor& x, cudaStream_t stream);
    void text_logits(const Tensor& hidden, const LinearParameters& head, Tensor& logits, cudaStream_t stream);
    // The columns of a call that take the adapter: nullopt for none, no lanes named for all.
    [[nodiscard]] std::optional<ops::LoraLaneMask> lora_columns(std::int32_t columns) const;
    [[nodiscard]] std::optional<BlockParameters> call_operands(const BlockParameters& base, bool prefill,
                                                               std::int32_t columns) const;
    [[nodiscard]] ops::SparseMoeHints next_projection_hints(int layer) const;
    // Per-request width of a bound sequence batch; an unbatched call is one row of all columns.
    [[nodiscard]] std::int32_t row_width(std::int32_t columns) const noexcept {
        return active_sequence_batch_ != 0 ? active_sequence_width_ : columns;
    }
    // The lossless route's layers (execution/lossless.h) over x, the window form for a null cache, else
    // the cache form with each layer's KV cache and state pools filled in; each layer first waits for its
    // restored state (set_layer_ready).
    void run_lossless_layers(Tensor& x, const Tensor& rope_table, LosslessCache* cache);
    // The drafter and proposal head a batched draft call runs with: their column-invariant copies
    // on the exact route (Parameters::invariant_mtp), whose drafts then do not depend on the other
    // rows; the prompt's drafts keep the drafter's own routes.
    [[nodiscard]] const MtpParameters* batch_mtp() const noexcept;
    [[nodiscard]] const LinearParameters* batch_proposal_head() const noexcept;
    // The parameters a phase's projections run with over `columns` columns (Parameters::decode_text
    // for decode and verification).
    [[nodiscard]] const TextParameters& phase_text(Phase phase, std::int64_t columns) const noexcept {
        return phase == Phase::Verify
                   ? parameters_.decode_text(!execution_schedule_.batched_columns(columns),
                                             execution_schedule_.decode_precision(columns))
                   : parameters_.text;
    }
    template <class Tap>
    void run_layers(Tensor& x, Phase phase, Tap& tap);
    template <class Tap>
    void target_verify_batch_impl(const Tensor& ids, const Tensor& cache_positions,
                                  const Tensor& rope_positions, const Tensor& valid_columns,
                                  const Tensor& kv_table_rows,
                                  const Tensor& linear_state_source_slots,
                                  const Tensor& linear_state_destination_slots,
                                  ops::CausalAttentionExecutionEnvelope envelope, Tensor& hidden,
                                  Tensor& logits, Tensor& target_tokens, Tap& tap);

    void mtp_forward_stem(const Tensor& ids, const Tensor& hidden, const Tensor* input_embeddings,
                          Tensor& x, Tensor& ah);
    // The drafter pool: the MTP drafter's FFN context, `storage` naming the Program's pooled
    // experts (RoundState::offloaded_experts, read at the call), or null without a pool.
    [[nodiscard]] const OffloadedMoeContext* drafter_pool(OffloadedMoeContext& storage) const;
    void mtp_forward_tail(Tensor& x, const Tensor& ah, const Tensor& positions,
                          const Tensor& rope_positions,
                          ops::CausalAttentionExecutionEnvelope envelope, Tensor& mtp_hidden);
    void mtp_forward_core(const Tensor& ids, const Tensor& hidden, const Tensor& positions,
                          const Tensor& rope_positions,
                          ops::CausalAttentionExecutionEnvelope envelope, Tensor& mtp_hidden,
                          const Tensor* input_embeddings);
    void mtp_prefill_chunk(const Tensor& ids, const Tensor& hidden, const Tensor* input_embeddings,
                           const Tensor& positions, const Tensor& rope_positions,
                           ops::CausalAttentionExecutionEnvelope envelope, bool final_chunk,
                           Tensor* final_hidden, Tensor* logits, Tensor* draft_token);
    void proposal_argmax(const Tensor& hidden, Tensor& logits, Tensor& proposal_tokens,
                         Tensor* probabilities = nullptr, const SampledDraftStep* sampled = nullptr,
                         const CoupledDraftStep* coupled = nullptr);

    struct MultimodalPrefill {
        std::span<const int> token_ids;
        std::span<const std::int32_t> positions;
        VisionPrefillSession* vision = nullptr;
        std::uint32_t begin          = 0;
        std::int32_t rope_delta      = 0;
    };

    struct TextPrefill {
        std::span<const int> token_ids;
        std::uint32_t begin = 0;
    };

    template <class Tap>
    [[nodiscard]] PrefillChunkResult
    prefill_impl(std::span<const int> ids, const TextPrefill* text_prefill,
                 const MultimodalPrefill* multimodal, Tap& tap, bool finalize_at_end);
    DeviceContext& ctx_;
    const Parameters& parameters_;
    const TextConfig& config_;
    WorkspaceArena& work_;
    qwen3_5::PagedKVCacheView kv_;
    qwen3_5::PagedKVCacheView mtp_kv_;
    const qwen3_5::PagedKVCache* batch_text_kv_ = nullptr;
    const qwen3_5::PagedKVCache* batch_mtp_kv_  = nullptr;
    qwen3_5::StateImageDevicePool& state_images_;
    LinearAttentionStatePool& state_;
    qwen3_5::RoundState& io_;
    Tensor& prefill_hidden_;
    // Borrowed from Program; every measured chunk retires before this pair is reused.
    CudaEventTimer* prefill_gpu_timer_ = nullptr;
    const std::function<void()>* before_first_sample_ = nullptr;
    PromptReadoutSlot* prompt_readout_ = nullptr; // set_prompt_readout
    bool prefill_last_rows_only_ = false;
    AblateCutCall ablate_cut_call_ = AblateCutCall::Lanes;
    const std::function<bool()>* after_layers_ = nullptr; // set_after_layers
    // The window's copy of the last layer's input the layer runs untrimmed over for the gate's probe (prefill_impl
    // sets it for the pass; empty otherwise).
    Tensor untrimmed_probe_;
    // This window's run_layers runs its last layer's tail over this many last columns (prefill_impl); 0: all.
    std::int32_t trim_last_columns_ = 0;
    // The last columns the mixers' output projections write (YC-01's last layer); 0: every column.
    std::int32_t output_columns_ = 0;
    // The columns a trimmed last layer's MLP tail skips (ZK-05: an offloaded MoE's route log pads them); 0 otherwise.
    std::int32_t trim_route_skipped_ = 0;
    // ZC-01: the last columns a prefill call's trimmed attention layer attends (output_columns_ when it
    // trims fewer than T columns), or 0 to attend every column.
    [[nodiscard]] std::int32_t trimmed_attention_columns(std::int32_t T) const noexcept;
    std::uint32_t prefill_chunk_;
    ExecutionSchedule execution_schedule_;
    std::uint32_t text_kv_base_;
    const Tensor* active_cache_positions_                                          = nullptr;
    const Tensor* active_rope_positions_                                           = nullptr;
    const Tensor* active_kv_table_rows_                                            = nullptr;
    const Tensor* active_linear_state_source_slots_                                = nullptr;
    const Tensor* active_linear_state_destination_slots_                           = nullptr;
    const Tensor* active_valid_columns_                                            = nullptr;
    const Tensor* active_backend_kv_table_rows_                                    = nullptr;
    const ops::CausalAttentionExecutionEnvelope* active_causal_attention_envelope_ = nullptr;
    std::int32_t active_sequence_batch_                                            = 0;
    std::int32_t active_sequence_width_                                            = 0;
    std::int32_t rope_delta_                                                       = 0;
    std::int32_t linear_state_source_slot_                                         = 0;
    std::int32_t linear_state_destination_slot_                                    = 0;
    GdnStateAction gdn_state_action_          = GdnStateAction::UpdateInPlace;
    const GdnReplayRecords* replay_records_   = nullptr;
    const Tensor* verification_tree_          = nullptr;
    const Tensor* tree_ancestor_masks_        = nullptr;
    std::int64_t prefill_split_frontier_      = -1;
    // set_prefill_pair_tap; pair_column_ is the window's tap column while its layers run (gdn_mix), 0 otherwise.
    std::int64_t prefill_pair_frontier_       = -1;
    std::int32_t prefill_pair_slot_           = -1;
    std::int32_t pair_column_                 = 0;
    Tensor* rewrite_checkpoint_hidden_output_ = nullptr;
    std::uint32_t mtp_proposal_extent_        = 0;
    std::span<const cudaEvent_t> layer_ready_;
    // Decode and verification calls ask for the weights the next two layers read while the memory rests (weights_ahead);
    // null: they do not.
    WeightsAhead* ahead_ = nullptr;
    void weights_ahead(const TextParameters& text, std::size_t layer);
    OffloadedExperts* offloaded_experts_ = nullptr;
    OffloadedCall offloaded_prefill_;

    const Weight* embed_                        = nullptr;
    const Tensor* final_norm_                   = nullptr;
    const LinearParameters* lm_head_            = nullptr;
    const LinearParameters* proposal_head_      = nullptr;
    const std::int32_t* proposal_head_ids_      = nullptr;
    int proposal_head_n_                        = 0;
    const ops::SamplingConfig* sampling_config_ = nullptr;
    const MtpParameters* mtp_                   = nullptr;
};

} // namespace infernix::models::qwen3_5::execution
