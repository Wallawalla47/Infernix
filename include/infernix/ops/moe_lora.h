#pragma once

#include "core/tensor.h"
#include "infernix/ops/expert_lora_factors.h"
#include "infernix/ops/lora.h"

#include <cuda_runtime.h>

namespace infernix::ops {

// A --lora adapter's terms on one mixture layer (docs/lora.md): the router, the shared expert with its own score, and the routed experts. The mixture's input has
// one shrink for everything that reads it; a call computes each shrink's U in its own workspace and sets the addends' `u`.
struct MoeLoraTerms {
    LoraShrinkWeight input{};   // over the mixture's input: the gate_up and routing addends' U
    LoraAddend gate_up{};       // parent rows [gate | up], each the shared expert's width
    LoraAddend routing{};       // parent rows [router | score]
    LoraShrinkWeight product{}; // over the shared expert's product: down's U
    LoraAddend down{};
    ExpertLoraFactors experts{};
    ExpertLoraFactors shared_job{}; // a shared expert that runs as the routed call's last job, in place of gate_up, product and down
    LoraLaneMask lanes{}; // --dynamic-lora: the call's columns that take the experts' terms (the shrinks have their own copy)
    bool always_only = false; // ExpertLoraHook::always_only

    [[nodiscard]] bool reads_input() const noexcept { return input.a != nullptr; }
    [[nodiscard]] bool any() const noexcept { return reads_input() || product.a != nullptr || experts.present() || shared_job.present(); }
};

// out += the addend's term after a projection's own rounding (BF16) or on FP32 rows, by lora_term_add: what a call takes where its projection has no instance with
// the term. `out` holds the parent's rows a column, `addend.u` the shrink's output.
void add_lora_term(const LoraAddend& addend, const Tensor& out, cudaStream_t stream);

} // namespace infernix::ops
