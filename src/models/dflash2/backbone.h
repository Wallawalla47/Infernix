#pragma once

// The DFlash2 drafter's backbone (docs/maintainer/dflash.md), one implementation for every family that binds a DFlash2
// drafter (Qwen3.5, Qwen4, Inkling 2, Mistral 5): its operands, the context materializer (committed target features through the
// feature projection and norm into every layer's context ring) and the block's layer stack (per layer: the dynamic
// grouped convolution's prepare, Q/K/V, Q/K norm and RoPE, sliding-window attention over the ring and the block, the
// output projection with the convolution's finish, then the MLP the same way) to the mask columns' final hidden, with
// its workspace terms. A family keeps what differs: its target features, the block's embeddings, the head's
// candidates, the selector's options, the ring's ownership, the io words and the graphs. Qwen3.5 materializes its
// context itself (execution/draft.cpp: the same three Ops, in slices of 2048 columns and with an oversized prefill's
// local window replaced), as that path also serves its DSpine drafter, whose rings are wider.

#include "core/arena.h"
#include "core/cyclic_kv_cache.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "infernix/ops/linear.h"
#include "infernix/ops/rope.h"
#include "infernix/ops/sliding_window_attention.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace infernix::models::dflash2 {

// One layer's operands (Q8_G32_FP16 RowSplit projections, which each family's binder checks, but an MLP may be NVFP4,
// and Geometry::projections and Geometry::outputs say which others are; the convolutions' kernel projections BF16).
struct LayerOperands {
    Tensor input_norm, post_attention_norm;      // BF16 [H]
    Weight query_key_value;                      // [q + kv + kv, H] (ops::attn_input_proj's parent)
    Weight context_key, context_value;           // [kv, H]: the K/V words, shared
    Tensor query_norm, key_norm;                 // BF16 [head_dim]
    Weight output;                               // [H, q]
    Weight gate_up;                              // [2I, H]: gate rows, then up rows
    ops::LinearPolicy gate_up_policy = ops::LinearPolicy::A16Only;
    Weight down;                                 // [H, I]
    Tensor attention_base, mlp_base;             // BF16 [H, taps, sides]
    Weight attention_projection, mlp_projection; // BF16 [2 * taps * H / group, H]
    bool rotate = true; // false: no RoPE on this layer's queries and keys, the context's included
};

struct Operands {
    ops::PreparedRope rope;    // full-head 1-D, the drafter's theta
    Weight feature_projection; // [H, features * H]
    ops::LinearPolicy feature_policy = ops::LinearPolicy::A16Only;
    Tensor context_norm, final_norm; // BF16 [H]
    std::vector<LayerOperands> layers;
    Weight selector_hidden; // [rank, H]
    ops::LinearPolicy selector_policy = ops::LinearPolicy::A16Only;
    Tensor predecessor_codebook, successor_codebook; // BF16 [rank, vocab]
};

// How an NVFP4 MLP's gate/up runs: the fused SwiGLU where the NVFP4 linear registers the drafter's shapes (Qwen4-35B-A3B's
// bundled drafter), else the A16 linear into [2I] then silu_mul (Inkling 2's recipe inkling2_mini_dflash2_nvfp4_mlp).
enum class Nvfp4GateUp : std::uint8_t { FusedSwiGlu, LinearThenSwiGlu };

// The drafter's fixed geometry, from its family's configuration.
struct Geometry {
    std::int32_t hidden = 0, heads = 0, kv_heads = 0, head_dim = 0, intermediate = 0, conv_group = 0;
    std::uint32_t window = 0; // the widest layer's: a layer's own window is its ring's capacity
    std::int32_t conv_taps = 2;
    float rms_norm_eps = 0.0F, rope_theta = 0.0F;
    std::int32_t mask_token_id = 0;
    // The block's rows see one another (incoai's drafter) or row i sees rows 0..i (RadixArk's causal drafter); the
    // context is visible to every row either way.
    ops::SlidingWindowMask mask = ops::SlidingWindowMask::Symmetric;
    Nvfp4GateUp nvfp4_gate_up   = Nvfp4GateUp::FusedSwiGlu;
    // The format of the Q/K/V rows, which the context writer reads too, and of the feature and attention output
    // projections. NVFP4 outputs come with an NVFP4 MLP, and the Q8 Ops lack those drafters' shapes.
    QType projections = QType::Q8_G32_FP16, outputs = QType::Q8_G32_FP16;
    // The NVFP4 projections of the MLP, and of the attention, run calls of at least this many columns, all rows together, with their
    // activations in two 4-bit terms (LinearPolicy::AllowA4Residual) instead of 16 bits: where that is faster. 0: never.
    struct TermsFrom {
        std::int32_t gate_up = 0, down = 0, attention = 0;
    } terms_from;

    [[nodiscard]] static bool terms(QType stored, std::int32_t columns, std::int32_t from) noexcept {
        return stored == QType::NVFP4 && from != 0 && columns >= from;
    }
    [[nodiscard]] bool gate_up_terms(QType stored, std::int32_t columns) const noexcept { return terms(stored, columns, terms_from.gate_up); }
    [[nodiscard]] bool down_terms(QType stored, std::int32_t columns) const noexcept { return terms(stored, columns, terms_from.down); }
    [[nodiscard]] bool attention_terms(QType stored, std::int32_t columns) const noexcept { return terms(stored, columns, terms_from.attention); }
};

// Committed target features into the ring: `features` BF16 [F, width * rows] (row r's columns at r * width) through the
// feature projection and context norm, then each layer's context K/V at `positions` I32 [width, rows] into lane
// slots[r] (I32 [rows]), row r's first counts[r] columns (I32 [rows]; the host's promise: count_min <= counts[r] <=
// count_max <= width). `ring`: one view per layer. Allocates from `work`, which the caller resets.
void materialize(const Operands& operands, const Geometry& geometry, const Tensor& features, std::int32_t width,
                 std::int32_t rows, const Tensor& positions, const Tensor& counts, const Tensor& slots,
                 std::span<const CyclicKVCacheLayerView> ring, std::uint32_t count_min, std::uint32_t count_max,
                 WorkspaceArena& work, cudaStream_t stream);

// The block of W columns a row through every layer: `residual` BF16 [H, W, B] holds the block's embeddings and is
// updated in place, `positions` I32 [W, B], `valid` I32 [B] each row's live columns, `slots` I32 [B] its ring lane.
// Returns the final norm of the mask columns (1 .. W - 1 of each row), BF16 [H, (W - 1) * B] allocated from `work`
// after the layers' scoped scratch (branch_bytes sizes those). `envelope` bounds every position the attention sees
// (its maximum within block_terms' `max_context`). `origin`: I32 [W, B] zeros, the positions an unrotated layer's Q/K
// norm reads (a rotation by 0); only a drafter that has such a layer passes it.
[[nodiscard]] Tensor block(const Operands& operands, const Geometry& geometry, Tensor& residual,
                           const Tensor& positions, const Tensor& valid, const Tensor& slots,
                           std::span<const CyclicKVCacheLayerView> ring,
                           ops::SlidingWindowAttentionExecutionEnvelope envelope, WorkspaceArena& work,
                           cudaStream_t stream, const Tensor& origin = {});

// Workspace of materialize over `columns` columns of `rows` rows (features of `feature_width` = taps * H): the projected
// and normalized context and the projection's and materializer's scratch.
[[nodiscard]] std::size_t materialize_bytes(const Geometry& geometry, std::int32_t layers, std::int32_t feature_width,
                                            std::int32_t columns, std::int32_t rows);

// block's per-call scratch at width w and b rows, each term its own maximum (a caller may take each over its widths
// and rows before combining them, or combine them per call). The MLP's terms follow the configuration (Q8, or NVFP4
// where its Ops register the drafter's shapes) or, given `bound` (a plan that has the drafter's operands, with the
// fused SwiGLU), each layer's own formats and policies.
struct BlockTerms {
    std::size_t prepare = 0, window = 0, add_attention = 0, add_mlp = 0, swiglu = 0;
};
[[nodiscard]] BlockTerms block_terms(const Geometry& geometry, std::int32_t w, std::int32_t b, std::uint32_t max_context,
                                     const Operands* bound = nullptr);
// block's workspace from its terms at `cells` = W x B columns: the larger branch (attention, MLP) beside the residual is
// the caller's (see propose's sizing in each family).
[[nodiscard]] std::size_t branch_bytes(const Geometry& geometry, const BlockTerms& terms, std::size_t cells);

} // namespace infernix::models::dflash2
