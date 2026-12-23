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

// The keys' order as one word, larger for a larger key and one for the two zeros; no key gives 0 (-inf, the least, is 0x007FFFFF).
__device__ __forceinline__ std::uint32_t selection_word(float key) {
    std::uint32_t bits = __float_as_uint(key);
    if (bits == 0x80000000U) { bits = 0U; }
    return (bits >> 31) != 0U ? ~bits : bits | 0x80000000U;
}

// The biases of a lane's experts, lane + 32 j.
__device__ __forceinline__ void load_lane_bias(const float* bias, int experts, int lane, float (&out)[kSelectPerLane]) {
#pragma unroll
    for (int j = 0; j < kSelectPerLane; ++j) { out[j] = lane + 32 * j < experts ? bias[lane + 32 * j] : 0.0F; }
}

// Whether (key a, expert ea) precedes (key b, expert eb) in the selection order: descending key, ties to the lower index.
__device__ __forceinline__ bool selected_before(float a, int ea, float b, int eb) {
    return a > b || (a == b && ea < eb);
}

// One column's selection by one warp from its FP32 logits [experts] (experts <= kSelectExperts): keys
// selection_key(sigmoid_c(l_e), bias_e); the top kTopK by key (ties to the lower index) in slots of descending key;
// gamma_j = (s_j / sum8(s)) * route_scale over the selected sigmoids s. Lane l holds experts l + 32 j (words of the keys and
// sigmoids in registers, `bias` as load_lane_bias gives it); slot r is the first of the remaining experts in the selection order: the
// largest word of the warp, then the lowest expert that has it, which is selected_before's order. routed_copy (may be null): the
// slots again, for a caller that reads them back in the same CTA.
__device__ __forceinline__ void select_column(const float* logits, const float (&bias)[kSelectPerLane], int experts, float route_scale,
                                              int lane, std::int32_t* routed, float* gamma,
                                              std::int32_t* routed_copy = nullptr) {
    static_assert(kSelectPerLane == 8);
    float logit[kSelectPerLane], sig[kSelectPerLane];
    std::uint32_t word[kSelectPerLane]; // 0: no such expert, or one that has its slot
#pragma unroll
    for (int j = 0; j < kSelectPerLane; ++j) { logit[j] = lane + 32 * j < experts ? __ldcg(logits + lane + 32 * j) : 0.0F; }
#pragma unroll
    for (int j = 0; j < kSelectPerLane; ++j) {
        sig[j]  = canon::sigmoid_c(logit[j]);
        word[j] = lane + 32 * j < experts ? selection_word(selection_key(sig[j], bias[j])) : 0U;
    }
    int slot[kTopK]; // the same in every lane
#pragma unroll
    for (int r = 0; r < kTopK; ++r) {
        std::uint32_t best[4];
        int at[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) { // the lower expert where both are equal
            const bool upper = word[2 * p + 1] > word[2 * p];
            best[p]          = upper ? word[2 * p + 1] : word[2 * p];
            at[p]            = 2 * p + (upper ? 1 : 0);
        }
#pragma unroll
        for (int width = 2; width >= 1; width /= 2) {
#pragma unroll
            for (int p = 0; p < width; ++p) {
                const bool upper = best[2 * p + 1] > best[2 * p];
                best[p]          = upper ? best[2 * p + 1] : best[2 * p];
                at[p]            = upper ? at[2 * p + 1] : at[2 * p];
            }
        }
        const std::uint32_t most = __reduce_max_sync(0xFFFFFFFFU, best[0]);
        slot[r] = static_cast<int>(__reduce_min_sync(0xFFFFFFFFU, best[0] == most ? static_cast<std::uint32_t>(lane + 32 * at[0]) : 0x7FFFFFFFU));
#pragma unroll
        for (int j = 0; j < kSelectPerLane; ++j) {
            if (lane + 32 * j == slot[r]) { word[j] = 0U; }
        }
    }
    float sel[kTopK];
    int mine = 0; // slot `lane`'s expert (lanes < kTopK)
#pragma unroll
    for (int r = 0; r < kTopK; ++r) {
        float s = 0.0F;
#pragma unroll
        for (int j = 0; j < kSelectPerLane; ++j) { s = j == slot[r] >> 5 ? sig[j] : s; }
        sel[r] = __shfl_sync(0xFFFFFFFFU, s, slot[r] & 31);
        mine   = lane == r ? slot[r] : mine;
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
