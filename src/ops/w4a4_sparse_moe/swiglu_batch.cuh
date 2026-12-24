#pragma once

// The softcapped SwiGLU of expert_math.cuh's swiglu without branches: detail::swiglu's bits for every gate, up and gamma
// (tests/ops/test_w4a4_sparse_moe.cu checks both factors for all 65,536 BF16 inputs and random triples), in straight-line
// code. The old form costs a branch a transcendental (exp_c's range checks, sigmoid_c's two signs, tanh_c's three
// ranges, each division's slow path); in an epilogue whose lanes disagree both sides of each run and no two pairs overlap
// (a prompt gate/up kernel executed 43 % of its instructions there, ncu 2026-11-30). Here a pair is one dependence chain of
// selects and fused multiply-adds, so the compiler interleaves the pairs of one thread.

#include "ops/common/canonical_fast.cuh"
#include "ops/expert_lora/expert_lora.cuh"
#include "ops/w4a4_sparse_moe/expert_math.cuh"

#include <cstdint>

namespace infernix::ops::w4a4_moe::detail {

// The softcap constants of a bank: a cap (positive) and its correctly rounded reciprocal (gate and up). The quotient by a
// cap is div_rn's for the caps of the exhaustive test (4 and 25, the model's): `exact` says they are these, and the
// straight-line form is used only then (swiglu_pick by a launch's caps, swiglu_any); another cap takes expert_math.cuh's swiglu.
__host__ __device__ __forceinline__ bool swiglu_caps_exact(float gate_cap, float up_cap) { return gate_cap == 4.0F && up_cap == 25.0F; }
struct SwigluCaps {
    float gate, gate_rcp, up, up_rcp;
    bool exact;
};
__device__ __forceinline__ SwigluCaps swiglu_caps(float gate_cap, float up_cap) {
    return {gate_cap, canon::div_rn(1.0F, gate_cap), up_cap, canon::div_rn(1.0F, up_cap), swiglu_caps_exact(gate_cap, up_cap)};
}

// cap * tanh(x / cap) (cap > 0); an infinite x keeps its quotient infinite (the corrected quotient would make it NaN), and the
// quotient takes the argument's sign (the corrected quotient of -0 would be +0).
__device__ __forceinline__ float softcap_pair(float x, float cap, float rcp) {
    const bool infinite = (canon::f32_bits(x) & 0x7FFFFFFFU) == 0x7F800000U;
    const float q       = canon::quotient(x, cap, rcp);
    const float y       = infinite ? x
                                   : canon::f32_from_bits((canon::f32_bits(q) & 0x7FFFFFFFU) | (canon::f32_bits(x) & 0x80000000U));
    return canon::mul_rn(cap, canon::tanh_fast(y));
}

// softcap(g, gate) * sigmoid(g) (FP32, expert_math.cuh's a) and softcap(u, up), as the old form's FP32 values (a NaN is
// some NaN; the BF16 rounding makes every NaN the canonical one).
__device__ __forceinline__ float swiglu_gate(float gate, const SwigluCaps& c) {
    return canon::mul_rn(softcap_pair(gate, c.gate, c.gate_rcp), canon::sigmoid_fast(gate));
}
__device__ __forceinline__ float swiglu_up(float up, const SwigluCaps& c) { return softcap_pair(up, c.up, c.up_rcp); }

// h = bf16(((softcap(g, gate_cap) * sigmoid(g)) * softcap(u, up_cap)) * gamma), each product rounded: swiglu's.
__device__ __forceinline__ std::uint16_t swiglu_fast(std::uint16_t g, std::uint16_t u, float gamma, const SwigluCaps& c) {
    const float a = swiglu_gate(canon::bf16_to_f32(g), c);
    return canon::f32_to_bf16_rn(canon::mul_rn(canon::mul_rn(a, swiglu_up(canon::bf16_to_f32(u), c)), gamma));
}

// The two factors' tables of every BF16 input (Workspace::swiglu: the gate's 65,536 FP32 entries, then the up's; for the exact caps,
// swiglu_gate and swiglu_up of the input: the bits swiglu_fast forms).
struct SwigluTables {
    const float* gate = nullptr;
    const float* up   = nullptr;
};

// swiglu's bits by the caps' form, chosen at launch (swiglu_caps_exact): straight-line for the exact caps, else the old form.
template <bool Exact>
__device__ __forceinline__ std::uint16_t swiglu_pick(std::uint16_t g, std::uint16_t u, float gamma, const SwigluCaps& c) {
    if constexpr (Exact) {
        return swiglu_fast(g, u, gamma, c);
    } else {
        return swiglu(g, u, gamma, c.gate, c.up);
    }
}

// The gate and up outputs of intermediate i at an entry with the call's low-rank terms (Workspace::lora); the pair itself in the instance without them.
template <bool kLora>
__device__ __forceinline__ void add_terms(const ExpertLoraHook& hook, int entry, int i, std::uint16_t& g, std::uint16_t& u) {
    if constexpr (kLora) {
        if (hook.terms != nullptr) {
            const std::uint16_t* terms = hook.terms + 2 * static_cast<std::int64_t>(entry) * hook.inter;
            g                          = expert_lora::adapted(g, terms[i]);
            u                          = expert_lora::adapted(u, terms[hook.inter + i]);
        }
    }
}

// h of intermediate i at an entry for the down rows' term, from a kernel that keeps its own by position.
template <bool kLora>
__device__ __forceinline__ void keep_h(const ExpertLoraHook& hook, int entry, int i, std::uint16_t h) {
    if constexpr (kLora) {
        if (hook.h != nullptr) { hook.h[static_cast<std::int64_t>(entry) * hook.inter + i] = h; }
    }
}

// One pair, for the kernels that compute few a thread.
__device__ __forceinline__ std::uint16_t swiglu_any(std::uint16_t g, std::uint16_t u, float gamma, float gate_cap, float up_cap) {
    const SwigluCaps c = swiglu_caps(gate_cap, up_cap);
    return c.exact ? swiglu_fast(g, u, gamma, c) : swiglu(g, u, gamma, gate_cap, up_cap);
}

} // namespace infernix::ops::w4a4_moe::detail
