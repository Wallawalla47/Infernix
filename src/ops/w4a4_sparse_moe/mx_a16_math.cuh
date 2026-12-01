#pragma once

// W8A16, the MXFP8 layers' A16 arithmetic (include/infernix/ops/w4a4_sparse_moe.h), shared by the narrow kernels
// (w4a4_sparse_moe.cu) and the prompt route's grouped GEMM (wide.cu), so both give an output the same bits: per 32-block
// of an mxfp8_expert_rg16_v1 unit, lane (g, t)'s codes (rows g and g + 8, elements 4t..4t+3 and 16+4t..+3 of the block)
// widened exactly to BF16 as two m16n8k16 A fragments (k-step 0: elements 4t..4t+3 in slots 2t, 2t+1, 2t+8, 2t+9;
// k-step 1: 16 more), the column's BF16 values in the same slots, the block's two MMAs from zero, then
// acc = fma(block, 2^(s_row - 127), acc) (a power of two: the product is exact). Gate/up runs kMxA16GateUpChains FP32
// chains over consecutive K ranges, added in order; down one chain.

#include "ops/common/canonical_math.h"
#include "ops/common/mma.cuh"
#include "ops/linear/fp8/fp8_a16_codec.cuh"

#include <cstdint>

namespace infernix::ops::w4a4_moe::detail {

inline constexpr int kMxA16GateUpChains = 2; // gate/up's K halves (blocks 0 .. 35 and 36 .. 71), added half 0 + half 1

__device__ __forceinline__ float ue8m0_value(std::uint32_t e) {
    return e == 0 ? canon::f32_from_bits(0x00400000U) : e == 255 ? canon::f32_from_bits(0x7FC00000U) : canon::f32_from_bits(e << 23);
}

// A unit's A fragments for lane (g, t): its 16 code bytes (the unit's bytes 16 lane .. 16 lane + 15) as BF16 pairs.
struct MxA16Fragment {
    unsigned a[8];
};

__device__ __forceinline__ MxA16Fragment mx_a16_fragment(const uint4 w) {
    const auto bf = [](unsigned pair) { return ::infernix::ops::detail::fp8_e4m3x2_to_bf16x2_bits(pair); };
    MxA16Fragment f;
    f.a[0] = bf(w.x);
    f.a[1] = bf(w.y);
    f.a[2] = bf(w.x >> 16);
    f.a[3] = bf(w.y >> 16);
    f.a[4] = bf(w.z);
    f.a[5] = bf(w.w);
    f.a[6] = bf(w.z >> 16);
    f.a[7] = bf(w.w >> 16);
    return f;
}

// The block's product with column g's BF16 values (x0: elements 4t..4t+3 of the block, x1: 16+4t..16+4t+3) into
// thread (g, t)'s chain c (rows g, g + 8 x columns 2t, 2t + 1): two MMAs from zero, then the scaled fma.
__device__ __forceinline__ void mx_a16_block(const MxA16Fragment& f, const uint2 x0, const uint2 x1, float s_lo,
                                             float s_hi, float (&c)[4]) {
    float d[4] = {0.0F, 0.0F, 0.0F, 0.0F};
    mma_bf16(d[0], d[1], d[2], d[3], f.a[0], f.a[1], f.a[2], f.a[3], x0.x, x0.y);
    mma_bf16(d[0], d[1], d[2], d[3], f.a[4], f.a[5], f.a[6], f.a[7], x1.x, x1.y);
    c[0] = __fmaf_rn(d[0], s_lo, c[0]);
    c[1] = __fmaf_rn(d[1], s_lo, c[1]);
    c[2] = __fmaf_rn(d[2], s_hi, c[2]);
    c[3] = __fmaf_rn(d[3], s_hi, c[3]);
}

} // namespace infernix::ops::w4a4_moe::detail
