#pragma once

// --lora on the fast routes (docs/lora.md, design docs/maintainer/inkling2_mini-design.md §11.1): after a Forward's
// projections have written their outputs, the adapter's term for each group: U = bf16(A x), then
// ops::lora_term_add over the group's outputs. Owns U's workspace.
//
// U comes out of the base projection launch where that gives the bits of a launch of its own (the fold_* calls, which
// append A's rows as segments before the base launch): BF16 storage (Q8 cannot share a launch with BF16), a segment
// count within kMaxProjectionSegments, and the same arithmetic for A's rows. A prompt call's MMA does not depend on the
// launch's other segments; a decode call's splits K by the launch's total rows (dmma_splits), which W_o and the gate
// downs keep beside their A rows and K2 does not (4 runs for its 538 row tiles, 8 for A's alone), so K2's decode shrink
// stays a launch of its own. The gates' forget and message projections are FP32 launches, and U is BF16: separate too.

#include "core/arena.h"
#include "infernix/ops/inkling2_projections.h"
#include "infernix/ops/w4a4_sparse_moe.h"
#include "models/inkling2/execution/lora_parameters.h"

#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <span>

namespace infernix::models::inkling2 {

class LoraForward {
public:
    // U's workspace: K2's stacked modules (at most 8), or a smaller group's slots, at the adapter's largest rank.
    static constexpr std::int32_t kSlots = 8;
    static constexpr std::int32_t kHeadRows = 128; // of a head call (kMaxForwardColumns)

    // `always`: a --lora adapter's factors alone, beside a gated one that `parameters` joins with it (Model::always_lora); null: none.
    LoraForward(const LoraParameters& parameters, const LoraParameters* always, const TextConfig& config, std::int32_t capacity);
    // The terms of the calls that follow: `parameters`', or of a call without a request that the gate selected, `always`'s (none without them).
    void select(bool gated) noexcept { p_ = gated ? &parameters_ : always_; }
    [[nodiscard]] static std::size_t device_bytes(std::int32_t rank, std::int32_t capacity, const TextConfig& config);

    // K2's outputs, written by the projections at their [T][rows] buffers (query, relative, gate, sink, key, value and
    // on full layers the two tap projections), from the three BF16 inputs. `key_taps`/`value_taps` may be null.
    struct AttentionOutputs {
        std::uint16_t *query = nullptr, *relative = nullptr, *gate = nullptr, *sink = nullptr;
        std::uint16_t *key = nullptr, *value = nullptr, *key_taps = nullptr, *value_taps = nullptr;
    };

    // Each fold_* appends the group's A rows to the base launch about to run when that keeps every bit, and says so;
    // the matching call below then skips its own shrink.
    [[nodiscard]] bool fold_attention_inputs(std::uint32_t layer, ops::inkling2::ProjectionArgs& k2, bool prompt) const;
    [[nodiscard]] bool fold_output(std::uint32_t layer, ops::inkling2::ProjectionArgs& wo) const;
    [[nodiscard]] bool fold_gate_down(std::uint32_t layer, std::int32_t first_kind, std::int32_t kinds,
                                      ops::inkling2::ProjectionArgs& down) const;

    void attention_inputs(std::uint32_t layer, std::int32_t columns, const std::uint16_t* xq, const std::uint16_t* xk,
                          const std::uint16_t* xv, const AttentionOutputs& out, bool prompt, bool folded,
                          cudaStream_t stream) const;
    // W_o's output (BF16 [T][H]) from its input (BF16 [T][Q]).
    void attention_output(std::uint32_t layer, std::int32_t columns, const std::uint16_t* attention, std::uint16_t* out,
                          bool prompt, bool folded, cudaStream_t stream,
                          const std::uint8_t* enabled, const std::int32_t* slots) const;
    // The message gates' down projections of `kinds` gates from first_kind (0-2 attention's q, k, v, or 3 the mlp's):
    // gate i of the call reads gate_input + i T 2H and writes z + i T rank (rank = the gates' rank).
    void gate_down(std::uint32_t layer, std::int32_t first_kind, std::int32_t kinds, std::int32_t columns,
                   const std::uint16_t* gate_input, std::uint16_t* z, bool prompt, bool folded, cudaStream_t stream) const;
    // Their forget and message projections: gate i reads z + i T rank and adds into the forget rows of fg + i T 2H (its
    // first H rows a column) and the message rows after them (FP32). `activated`: the base projection wrote fg as its
    // activations (ProjectionArgs::tanh_out), where no term may be added (std::logic_error).
    void gate_outputs(std::uint32_t layer, std::int32_t first_kind, std::int32_t kinds, std::int32_t columns,
                      const std::uint16_t* z, float* fg, bool activated, bool prompt, cudaStream_t stream) const;
    // Whether gate_outputs adds anything to those gates' forget and message rows (then the base projection writes them
    // raw, not as their activations).
    [[nodiscard]] bool gate_output_terms(std::uint32_t layer, std::int32_t first_kind, std::int32_t kinds) const;

    // The router's FP32 logits [T][experts] from the mixture's input (BF16 [T][H]).
    [[nodiscard]] bool adapts_router(std::uint32_t layer) const { return p_->layers[layer].router.present(); }
    void router(std::uint32_t layer, std::int32_t columns, const std::uint16_t* x, float* logits, bool prompt, cudaStream_t stream,
                const ops::LoraLaneMask& lanes) const;
    // The routed experts' terms: nothing (not present()) for a layer the adapter leaves alone.
    [[nodiscard]] ops::ExpertLoraFactors experts(std::uint32_t layer) const { return p_->experts.empty() ? ops::ExpertLoraFactors{} : p_->experts[layer]; }
    // Once `ws` holds the call's routing: writes the gate and up terms and sets the call's hook in `ws`. `by_entry`: ops::w4a4_moe::moe_h_by_entry.
    void begin_experts(std::uint32_t layer, std::int32_t columns, const std::uint16_t* x, bool by_entry, ops::w4a4_moe::Workspace& ws, cudaStream_t stream,
                       const ops::LoraLaneMask& lanes) const;
    // The output head's term into the FP32 logits [T][V] of the final hidden states x (BF16 [T][H]), before their softcap.
    [[nodiscard]] bool adapts_head() const noexcept { return p_->head.present(); }
    void head(std::int32_t columns, const std::uint16_t* x, float* logits, std::int64_t vocabulary, cudaStream_t stream, const ops::LoraLaneMask& lanes) const;
    // The token embedding with its term, then its norm, as ops::inkling2::embed gives the embedding without one.
    [[nodiscard]] bool adapts_embedding() const noexcept { return p_->embedding.present(); }
    void embed(const std::int32_t* tokens, std::int32_t columns, const std::uint16_t* table, std::int64_t vocabulary, const std::uint16_t* norm, std::uint16_t* out, cudaStream_t stream,
               const ops::LoraLaneMask& lanes) const;
    // After the experts: the down rows' terms into their outputs [T * kTopK][H].
    void finish_experts(std::uint32_t layer, std::int32_t columns, bool by_entry, const ops::w4a4_moe::Workspace& ws, std::uint16_t* outputs, cudaStream_t stream,
                        const ops::LoraLaneMask& lanes) const;

    // The lanes of the head rows gathered from `columns` of a call whose columns' lanes are `lane`.
    [[nodiscard]] const std::int32_t* gather_lanes(std::span<const std::int32_t> columns, const std::int32_t* lane, cudaStream_t stream) const;

private:
    // K2's A rows by input: x_q's, x_k's, x_v's, one contiguous stack (LoraBinding::fast_layout).
    struct AttentionStack {
        std::int32_t rank = 0;
        std::array<const std::uint16_t*, 3> a{};
        std::array<std::int32_t, 3> rows{};
        [[nodiscard]] std::int32_t total() const noexcept { return rows[0] + rows[1] + rows[2]; }
    };
    [[nodiscard]] static AttentionStack attention_stack(const LoraLayerTerms<LoraTerm>& l);
    // Where a stack's U goes: one [T][total] block when K2's three inputs are one vector (one segment), otherwise one
    // [T][rows] block per input. Appends the segments.
    void append_stack(const AttentionStack& s, bool aliased, ops::inkling2::ProjectionArgs& args) const;
    [[nodiscard]] std::uint16_t* slot(std::int32_t index) const noexcept {
        return static_cast<std::uint16_t*>(u_.p) + static_cast<std::size_t>(index) * capacity_ * rank_;
    }
    [[nodiscard]] std::uint16_t* stack_rows(std::int32_t rows_before) const noexcept {
        return static_cast<std::uint16_t*>(u_.p) + static_cast<std::size_t>(rows_before) * capacity_;
    }

    const LoraParameters& parameters_;
    LoraParameters none_; // no terms, for each layer
    const LoraParameters* always_ = nullptr;
    const LoraParameters* p_      = nullptr;
    std::int32_t hidden_, query_, gate_rank_, capacity_, rank_, inter_;
    DeviceBuffer u_; // [kSlots][capacity][rank] BF16, then the routed experts' planes
    std::uint16_t* expert_terms_ = nullptr; // [capacity * kTopK][2 I]
    std::uint16_t* expert_h_     = nullptr; // [capacity * kTopK][I]
    // An adapted embedding's rows before their norm, [capacity][H], and 0 .. capacity - 1; a gathered head's lanes [kHeadRows].
    std::uint16_t* token_rows_   = nullptr;
    std::int32_t *each_ = nullptr, *head_lanes_ = nullptr;
};

} // namespace infernix::models::inkling2
