#pragma once

// A --lora adapter's terms inside sparse_moe (SparseMoeWeights::lora). The low-rank products are launches of their own, over planes in the call's workspace; the
// expert kernels add a plane's values to their FP32 sums, so a term meets no rounding of the base's:
//
//   scores += router and score terms;  gate, up += terms before SiLU(gate) up;  an expert's output += its down term before its routing weight.
//
// A token route (decode, small-T) keeps an entry a (token, rank) pair, the grouped route a packed column of its expert.

#include "core/tensor.h"
#include "infernix/ops/moe_lora.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace infernix::ops::detail {

// What the expert kernels of a token route read and write; null: no such term.
struct SparseMoeLoraPlanes {
    const std::uint16_t* terms             = nullptr; // BF16 [entries][2 I]: the gate's rows, then the up rows
    const std::uint16_t* shared_terms      = nullptr; // [T][2 I]
    std::uint16_t* h                       = nullptr; // [entries][I], written: SiLU(gate) up for the down terms
    std::uint16_t* shared_h                = nullptr; // [T][I]
    const std::uint16_t* down_terms        = nullptr; // [entries][H]
    const std::uint16_t* shared_down_terms = nullptr; // [T][H]
};

struct SparseMoeLoraWorkspace {
    Tensor input_u, product_u;
    Tensor terms, shared_terms;
    Tensor h, shared_h; // a token route's: the grouped one's activations hold them
    Tensor down_terms, shared_down_terms;
    Tensor packed_ids;  // the grouped route's: I32 [8, T], each packed column's expert
};

// `routed_q8`: the grouped route's Q8 gathers its input where a Q4 one keeps the terms (SparseMoePrefillWorkspace::grouped_io).
template <class Arena>
SparseMoeLoraWorkspace allocate_sparse_moe_lora_workspace(Arena& arena, const MoeLoraTerms& lora, std::int32_t tokens, bool grouped, bool routed_q8) {
    constexpr std::int32_t kTop = 8, kInner = 512, kOuter = 2048;
    SparseMoeLoraWorkspace out;
    if (lora.reads_input()) { out.input_u = arena.alloc(DType::BF16, {lora.input.rows, tokens}, 256); }
    if (lora.gate_up.present()) { out.shared_terms = arena.alloc(DType::BF16, {2 * kInner, tokens}, 256); }
    if (lora.product.a != nullptr) {
        out.product_u         = arena.alloc(DType::BF16, {lora.product.rows, tokens}, 256);
        out.shared_down_terms = arena.alloc(DType::BF16, {kOuter, tokens}, 256);
        if (!grouped) { out.shared_h = arena.alloc(DType::BF16, {kInner, tokens}, 256); }
    }
    if (lora.experts.gate_up() && (!grouped || routed_q8)) { out.terms = arena.alloc(DType::BF16, {2 * kInner, kTop * tokens}, 256); }
    if (lora.experts.down() && !grouped) {
        out.h          = arena.alloc(DType::BF16, {kInner, kTop * tokens}, 256);
        out.down_terms = arena.alloc(DType::BF16, {kOuter, kTop * tokens}, 256);
    }
    if (lora.experts.present() && grouped) { out.packed_ids = arena.alloc(DType::I32, {kTop, tokens}, 256); }
    return out;
}

[[nodiscard]] std::size_t sparse_moe_lora_workspace_bytes(const MoeLoraTerms& lora, std::int32_t tokens, bool grouped, bool routed_q8);

// The adapter of a call's columns [first, first + count): one lane's, or whole lanes.
[[nodiscard]] MoeLoraTerms sparse_moe_lora_slice(const MoeLoraTerms& lora, std::int32_t first, std::int32_t count);
// The columns of a slice of at most `most` from `first` of `tokens` that sparse_moe_lora_slice takes.
[[nodiscard]] std::int32_t sparse_moe_lora_slice_columns(const MoeLoraTerms& lora, std::int32_t first, std::int32_t tokens, std::int32_t most);

// A call's low-rank products, in the order of its kernels.
class SparseMoeLoraCall {
public:
    SparseMoeLoraCall(const MoeLoraTerms& lora, const SparseMoeLoraWorkspace& workspace, std::int32_t tokens, cudaStream_t stream);

    // Of x [H, T], before the router: U, and the shared expert's gate and up terms.
    void input(const Tensor& x) const;
    [[nodiscard]] bool routes() const noexcept { return lora_.routing.present(); }
    // The router's 256 rows and the shared score's, FP32, columns `stride` apart.
    void routing(float* scores, std::int32_t stride) const;
    // The routed experts' gate and up terms once `ids` (I32 [8, T], an entry's expert) is known; `columns`: an entry's token (null: entry / 8).
    void experts(const Tensor& x, const std::int32_t* ids, const std::int32_t* columns = nullptr) const;
    // After a token route's activations: every down term as a plane.
    void down(const std::int32_t* ids) const;
    // The shared expert's down terms from its activations, BF16 [512, T].
    void shared_down(const Tensor& h) const;

    [[nodiscard]] const MoeLoraTerms& terms() const noexcept { return lora_; }
    [[nodiscard]] const SparseMoeLoraWorkspace& workspace() const noexcept { return workspace_; }
    [[nodiscard]] SparseMoeLoraPlanes planes() const noexcept;

private:
    MoeLoraTerms lora_;
    SparseMoeLoraWorkspace workspace_;
    std::int32_t tokens_;
    cudaStream_t stream_;
};

} // namespace infernix::ops::detail
