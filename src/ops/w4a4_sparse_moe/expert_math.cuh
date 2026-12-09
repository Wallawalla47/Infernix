#pragma once

// The arithmetic the narrow and wide routes of w4a4_sparse_moe share (include/infernix/ops/w4a4_sparse_moe.h): the
// softcapped SwiGLU times the routing weight, the row scale of an NVFP4 product, and a column's selection.

#include "infernix/ops/w4a4_sparse_moe.h"
#include "ops/common/canonical_math.h"

#include <cstdint>

namespace infernix::ops::w4a4_moe::detail {

// h = bf16(((softcap(g, gate_cap) * sigmoid(g)) * softcap(u, up_cap)) * gamma), each product rounded.
__device__ __forceinline__ std::uint16_t swiglu(std::uint16_t g, std::uint16_t u, float gamma, float gate_cap,
                                                float up_cap) {
    const float gate = canon::bf16_to_f32(g), up = canon::bf16_to_f32(u);
    const float a    = canon::mul_rn(canon::softcap_c(gate, gate_cap), canon::sigmoid_c(gate));
    return canon::f32_to_bf16_rn(canon::mul_rn(canon::mul_rn(a, canon::softcap_c(up, up_cap)), gamma));
}

// The row scale of an NVFP4 product: (amax_row * amax_w) * rcp, rcp = rcp_rn(1536 * denominator).
__device__ __forceinline__ float nvfp4_rcp(float denominator) {
    return canon::div_rn(1.0F, canon::mul_rn(1536.0F, denominator));
}
__device__ __forceinline__ float nvfp4_row_scale(float amax_row, float amax_w, float rcp) {
    return canon::mul_rn(canon::mul_rn(amax_row, amax_w), rcp);
}

// An expert's selection key sigmoid_c(l) + bias, a NaN key (a NaN logit: the column's x was not finite) ranked below
// every other: the ranks stay a permutation, so every slot is filled (with NaN routing weights, which carry the
// column's non-finite state on), and finite keys keep their order.
__device__ __forceinline__ float selection_key(float sigmoid, float bias) {
    const float key = canon::add_rn(sigmoid, bias);
    return key != key ? canon::f32_from_bits(0xFF800000U) : key; // -inf
}

constexpr int kSelectExperts = 256;                 // experts a column's selection takes at most
constexpr int kSelectPerLane = kSelectExperts / 32; // a lane's experts: lane + 32 j

// Whether (key a, expert ea) precedes (key b, expert eb) in the selection order: descending key, ties to the lower index.
__device__ __forceinline__ bool selected_before(float a, int ea, float b, int eb) {
    return a > b || (a == b && ea < eb);
}

// One column's selection by one warp from its FP32 logits [experts] (experts <= kSelectExperts): keys
// selection_key(sigmoid_c(l_e), bias_e); the top kTopK by key (ties to the lower index) in slots of descending key;
// gamma_j = (s_j / sum8(s)) * route_scale over the selected sigmoids s. Lane l holds experts l + 32 j (keys and
// sigmoids in registers); slot r is the first of the remaining experts in the selection order (a warp's argmax under
// selected_before, round r), which is the expert of rank r: the rank rule's slots. routed_copy (may be null): the
// slots again, for a caller that reads them back in the same CTA.
__device__ __forceinline__ void select_column(const float* logits, const float* bias, int experts, float route_scale,
                                              int lane, std::int32_t* routed, float* gamma,
                                              std::int32_t* routed_copy = nullptr) {
    const float no_key = canon::f32_from_bits(0xFF800000U); // -inf (a NaN logit's key too)
    float key[kSelectPerLane], sig[kSelectPerLane];
#pragma unroll
    for (int j = 0; j < kSelectPerLane; ++j) {
        const int e = lane + 32 * j;
        sig[j]      = 0.0F;
        key[j]      = no_key;
        if (e < experts) {
            sig[j] = canon::sigmoid_c(__ldcg(logits + e));
            key[j] = selection_key(sig[j], bias[e]);
        }
    }
    unsigned taken = 0U; // bit j: the lane's expert lane + 32 j holds a slot
    float sel[kTopK];
    int mine = 0; // slot `lane`'s expert (lanes < kTopK)
#pragma unroll
    for (int r = 0; r < kTopK; ++r) {
        float best = no_key;
        int at     = 0x7FFFFFFF; // past every expert: any remaining one precedes it
#pragma unroll
        for (int j = 0; j < kSelectPerLane; ++j) {
            const int e = lane + 32 * j;
            if (e < experts && ((taken >> j) & 1U) == 0U && selected_before(key[j], e, best, at)) {
                best = key[j];
                at   = e;
            }
        }
#pragma unroll
        for (int o = 16; o >= 1; o /= 2) {
            const float b = __shfl_xor_sync(0xFFFFFFFFU, best, o);
            const int e   = __shfl_xor_sync(0xFFFFFFFFU, at, o);
            if (selected_before(b, e, best, at)) {
                best = b;
                at   = e;
            }
        }
        const int owner = at & 31, slot_j = at >> 5;
        float s         = 0.0F;
#pragma unroll
        for (int j = 0; j < kSelectPerLane; ++j) { s = j == slot_j ? sig[j] : s; }
        if (lane == owner) { taken |= 1U << slot_j; }
        sel[r] = __shfl_sync(0xFFFFFFFFU, s, owner);
        if (lane == r) { mine = at; }
    }
    if (lane < kTopK) {
        const float sum = canon::add_rn(canon::add_rn(canon::add_rn(sel[0], sel[2]), canon::add_rn(sel[1], sel[3])),
                                        canon::add_rn(canon::add_rn(sel[4], sel[6]), canon::add_rn(sel[5], sel[7])));
        float own = sel[0];
#pragma unroll
        for (int r = 1; r < kTopK; ++r) { own = lane == r ? sel[r] : own; }
        routed[lane] = mine;
        gamma[lane]  = canon::mul_rn(canon::div_rn(own, sum), route_scale);
        if (routed_copy != nullptr) { routed_copy[lane] = mine; }
    }
}

} // namespace infernix::ops::w4a4_moe::detail
