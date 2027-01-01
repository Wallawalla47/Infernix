#pragma once

// Muse Glimmer 1.5's target forward: 52 layers over the lane state of program/state.h, at every batch and width.
//
// A call is `batch` lanes of `width` consecutive positions, lane by lane, or a node call: `batch` blocks of kNodeColumns
// columns, each a node of its block's lane, which reads the lane's history and its own ancestors (target_attention_mma.h).
// Every host decision reaches the kernels through device words (CallWords), so a captured call runs at any positions, lanes
// and pages.
//
// The matrices are Meta's NVFP4 ones or 8-bit ones (WeightPrecision), whose products are infernix/ops/q8_g128.h's at every width:
// a column's bits depend on nothing but the column there, and `terms` and `head_terms` do not apply.
//
// Column invariance. The two W4A16 attention projections take their activations as two 4-bit terms (attention-a4-residual), or in 16
// bits on their column-invariant route; either way, as every other Op does, they give a column the same bits at any width. A lane's
// logits therefore depend on its own tokens alone: not on the batch, nor on whether a prompt call of any size, a draft round, a
// plain step or a replay computed them. Only a prompt's int8_scores and pv8 make them depend on which tokens were the prompt's, and an 8-bit text's a8.

#include "artifact/binder.h"
#include "core/arena.h"
#include "core/layout.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "infernix/ops/q8_g128.h"
#include "infernix/ops/rg16_linear.h"
#include "models/ablate/parameters.h"
#include "models/muse_glimmer/execution/lora.h"
#include "models/muse_glimmer/program/state.h"
#include "models/muse_glimmer/text_parameters.h"

#include <array>
#include <functional>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

namespace infernix::models::muse_glimmer {

// Device I32 words of one call, laid out for `capacity` rows: the host writes [0, words) in one copy, of a decode call
// [0, decode_words), of a node call [0, node_words).
struct CallWords {
    static constexpr std::uint32_t kLaneWords = 64; // the most rows a call has: several may continue one lane

    int* base              = nullptr;
    std::uint32_t capacity = 0;

    [[nodiscard]] static constexpr std::size_t words(std::uint32_t rows) noexcept {
        return 4 * kLaneWords + 4 * static_cast<std::size_t>(rows);
    }
    [[nodiscard]] static constexpr std::size_t decode_words(std::uint32_t rows) noexcept {
        return (words(rows) + static_cast<std::size_t>(rows) * (sizeof(ops::HeadColumn) / sizeof(int)) + 3) / 4 * 4; // the ancestors lie at 16 bytes
    }
    [[nodiscard]] static constexpr std::size_t node_words(std::uint32_t rows) noexcept {
        return decode_words(rows) + static_cast<std::size_t>(rows) * (kTargetNodeDepth / sizeof(int));
    }
    [[nodiscard]] int* firsts() const noexcept { return base; }              // [batch] the row's first position
    [[nodiscard]] int* lanes() const noexcept { return base + kLaneWords; }  // [batch] its state slot
    [[nodiscard]] int* maps() const noexcept { return base + 2 * kLaneWords; } // [batch] its row of the page tables
    [[nodiscard]] int* lasts() const noexcept { return base + 3 * kLaneWords; } // [batch] of a node call: its lane's last position
    [[nodiscard]] int* positions() const noexcept { return base + 4 * kLaneWords; } // [rows]
    [[nodiscard]] int* page_rows() const noexcept { return positions() + capacity; }  // [rows] row of the global planes
    [[nodiscard]] int* ring_rows() const noexcept { return page_rows() + capacity; }  // [rows] row of the local planes
    [[nodiscard]] int* ids() const noexcept { return ring_rows() + capacity; }        // [rows] last: a draft round fills it
    [[nodiscard]] ops::HeadColumn* head() const noexcept { return reinterpret_cast<ops::HeadColumn*>(ids() + capacity); } // [rows]
    // [rows][kTargetNodeDepth] of a node call: the lane's columns of a node's ancestors by depth, its own last.
    [[nodiscard]] std::uint8_t* ancestors() const noexcept { return reinterpret_cast<std::uint8_t*>(base + decode_words(capacity)); }
};

inline constexpr std::uint32_t kNodeColumns = 4; // of a node call's block

// Layer outputs at some of a call's columns, for --dynamic-ablation's gate.
struct TrunkProbe {
    std::span<const std::uint32_t> layers, columns;
    void* rows = nullptr; // BF16 [H, layers, columns]
};

// The MLP of the calls that compute a reply, of the NVFP4 weights, on tiles made for few columns (nvfp4_reply_tile.cuh).
enum class ReplyTiles : std::uint8_t {
    None,
    Bf16,  // reply-mlp-bf16: its inputs' BF16 values as they are, on FP16 tensor cores (rounded_mlp_nvfp4_f16); `mlp_terms` do not count
    Terms, // with mlp_terms = 2: the bits of rounded_mlp_terms_nvfp4 but for the order of the down projection's sums (rounded_mlp_nvfp4_term_records)
};

struct TrunkCall {
    std::uint32_t batch = 1, width = 1;
    CallWords words;
    CallWords host;                    // the words as the host wrote them; the lossless route reads them
    const int* tables       = nullptr; // the execution tables, [pages_per_lane, lanes]
    std::uint32_t last      = 0;       // the largest first position, or, when `replayed`, the largest of any launch
    bool replayed           = false;   // captured into a graph
    bool terms              = false;   // attention-a4-residual: the attention projections' activations as 4-bit terms
    bool head_terms         = false;   // head-a4-residual-3: the head's activations as three 4-bit terms
    bool int8_scores        = false;   // prompt-int8-scores and prompt-pv8: the global layers' attention over an INT8 history on
    bool pv8                = false;   // integer tensor cores (target_attention_mma.h); another history ignores them
    bool a8                 = false;   // --a8-activations, of an 8-bit text: the layers' matrices take 8-bit inputs instead of 16-bit ones
    // --a8-activations and --a16-activations, of the NVFP4 weights and every call: the MLP's inputs as two or three 4-bit terms
    // (rounded_mlp_terms_nvfp4) instead of the release's one under its calibrated scale; 0: that one.
    std::uint32_t mlp_terms = 0;
    bool fine_terms         = false; // --a16-activations: `terms` are three, not two
    ReplyTiles tiles        = ReplyTiles::None;
    std::uint32_t* arrivals = nullptr; // with tiles: Nvfp4F16Join::arrivals, the caller's own
    // Called once the rows' text embeddings are enqueued, to overlay media rows on them (BF16 [H, rows]).
    const std::function<void(const Tensor&)>* embedded = nullptr;
    Tensor logits;                     // FP32 [V, n], the call's last n rows; no data: none
    const int* logit_rows   = nullptr; // [n], device: those rows instead of the last
    const int* logit_slots  = nullptr; // [n], device, with logit_rows and Selection::ByLane: each row's state slot
    bool whole              = false;   // an unsplit attention: the workspace is sized for the rounds' rows alone
    bool aligned            = false;   // every row's first position is a multiple of four
    bool nodes              = false;   // a node call: width kNodeColumns, firsts() the lanes' frontiers
    // Of a decode call with the logits of every column: each column's greedy winner, and only the logits words.head() asks for.
    // Written where writes_winners() says so.
    ops::HeadWinner* winners = nullptr;
    void* taps              = nullptr; // BF16 [5 H, rows]: the outputs of layers 1, 13, 25, 37 and 49 (the drafter's)
    void* hidden            = nullptr; // BF16 [H, layers]: every layer's output at the call's first row
    void* columns           = nullptr; // BF16 [H, rows]: the last layer's output, what head() takes
    const TrunkProbe* probe = nullptr;
    // --ablate: U8 [lanes] on the device, 0 for a lane it leaves alone; null: every lane is cut.
    const std::uint8_t* cut_lanes = nullptr;
    // An eager single prompt (possibly trimmed) knows its decision. Graphs and groups use slots.
    enum class Selection { Stock, Adapted, ByLane };
    Selection selection = Selection::Stock;
    // Layers [begin, end) alone, over the workspace the layers before them left: a call in parts, not a lossless one's.
    std::uint32_t begin = 0, end = kTargetLayers;
};

struct TrunkRoute {
    bool lossless    = false; // --lossless (lossless.cpp)
    bool reference   = false; // a lossless trunk's design reference: the MLP's 4-bit inputs and V's FP16 storage, each exact
    bool bf16_logits = false; // --logits-dtype bf16: the head's sums rounded to BF16, before the multiplier and the softcap
};

class TextTrunk {
public:
    TextTrunk(const TextBindings& binding, const artifact::MaterializedArtifact& storage,
              const LoraBinding* lora = nullptr, const AblateSidecarBinding* ablate = nullptr, TrunkRoute route = {}, const LoraBinding* always_lora = nullptr);

    // Workspace of calls of up to `rows` rows over all lanes; `split_rows`: the widest decode or verification call; `mlp_terms`:
    // TrunkCall's, of any of them; `tiles`: TrunkCall's, of the calls that have any.
    [[nodiscard]] static std::size_t workspace_bytes(std::uint32_t rows, std::uint32_t split_rows, bool lora, WeightPrecision weights,
                                                     std::uint32_t mlp_terms, ReplyTiles tiles);

    // A lossless trunk's, of lanes of up to `context` positions; with an adapter of rank `lora` (0: none) and heads of up to
    // `bf16_rows` rows of BF16 logits (0: FP32 ones).
    [[nodiscard]] static std::size_t lossless_workspace_bytes(std::uint32_t rows, std::uint32_t context, std::uint32_t lora,
                                                              std::uint32_t bf16_rows, WeightPrecision weights);

    [[nodiscard]] WeightPrecision weights() const noexcept { return config_.weight_precision; }
    // The device bytes of the adapters' factors (--lora, --dynamic-lora), beside the weights.
    [[nodiscard]] std::size_t adapter_bytes() const noexcept {
        return (lora_ ? lora_->allocated_bytes() : 0) + (always_lora_ ? always_lora_->allocated_bytes() : 0) +
               (lossless_lora_ ? lossless_lora_->allocated_bytes() : 0);
    }
    // Whether a decode call of `columns` columns, with TrunkCall::head_terms or without, writes TrunkCall::winners.
    [[nodiscard]] bool writes_winners(std::uint32_t columns, bool head_terms) const noexcept {
        return eight_bit_ || head_terms || columns >= static_cast<std::uint32_t>(ops::kHeadWinnerMinColumns);
    }

    // Enqueues a call. `state` over `backing`; `workspace` 256-byte aligned. A lossless trunk (--lossless, lossless.cpp)
    // runs its calls eagerly and stores V as BF16.
    void enqueue(const TrunkCall& call, const TargetStateLayout& state, DeviceSpan backing, DeviceSpan workspace,
                 cudaStream_t stream) const;

    // Logits (FP32 [V, n]) of n of a call's columns (TrunkCall::columns), in the workspace of a call of at least n rows.
    // `terms`: TrunkCall::head_terms.
    void head(const Tensor& columns, Tensor& logits, bool terms, DeviceSpan workspace, cudaStream_t stream) const;

private:
    void head(const Tensor& columns, Tensor& normed, Tensor& logits, bool terms, WorkspaceArena& scratch, cudaStream_t stream) const;
    // An 8-bit head's; columns and winners as ops::q8_g128_head's.
    void eight_bit_head(const Tensor& normed, const ops::HeadColumn* columns, Tensor& logits, ops::HeadWinner* winners, WorkspaceArena& scratch,
                        cudaStream_t stream) const;
    // The head's logits with a --lora adapter's term, for the columns `lanes` names, and with `winners` each column's of its request.
    void adapted_head(const HeadLora& term, const Tensor& normed, const ops::HeadColumn* columns, Tensor& logits, ops::HeadWinner* winners, const ops::LoraLaneMask& lanes, WorkspaceArena& scratch,
                      cudaStream_t stream) const;
    [[nodiscard]] ops::HeadCap cap() const;

    void enqueue_lossless(const TrunkCall& call, const TargetStateLayout& state, DeviceSpan backing, DeviceSpan workspace,
                          cudaStream_t stream) const;
    void head_lossless(const Tensor& columns, Tensor& normed, Tensor& logits, WorkspaceArena& scratch, cudaStream_t stream) const;

    struct Layer {
        Tensor input_norm, post_attention_norm, mlp_norm, post_mlp_norm;
        Weight qkvg, output, gate_up, down;
        float output_scale = 0.F; // of the attention's output as terms
        float mlp_unit = 0.F, down_unit = 0.F; // of the MLP's two inputs under ReplyTiles::Bf16
    };

    TextConfig config_;
    Weight embedding_, head_;
    Tensor final_norm_;
    std::array<Layer, kTargetLayers> layers_;
    std::optional<LoraTerms> lora_; // --lora; under --dynamic-lora a selected request's: that adapter's, joined with --lora's
    std::optional<LoraTerms> always_lora_; // --lora's alone beside a --dynamic-lora adapter: every other request's
    // The terms of a call that has a selected request, or of one that has none (null: none).
    [[nodiscard]] const LoraTerms* call_lora(bool selected) const noexcept {
        const auto& terms = selected || !dynamic_lora_ ? lora_ : always_lora_;
        return terms ? &*terms : nullptr;
    }
    std::optional<LosslessLoraTerms> lossless_lora_; // the same on the lossless route
    std::optional<AblateParameters> ablate_; // --ablate
    TrunkRoute route_;
    bool dynamic_lora_ = false;
    int attention_sms_ = 0;
    bool eight_bit_    = false; // the matrices are Q8_G128_FP16, the embedding BF16
};

} // namespace infernix::models::muse_glimmer
