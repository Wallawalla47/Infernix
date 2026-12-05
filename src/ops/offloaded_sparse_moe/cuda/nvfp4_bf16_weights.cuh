#pragma once

// NVFP4 record weights as exact BF16 operands for BF16 tensor cores: the A16 prompt routes of Inkling 2
// (w4a4_sparse_moe/b16.cu) and of offloaded_sparse_moe's 16-bit experts (wide_expert_b16.cu).
//
// A weight is c * S (c the E2M1 value, S the E4M3 block scale: 2 and 4 significant bits), exact in BF16; the routes
// stage c * S * 2^-10 and multiply the FP32 sum by 2^10 times the expert's multiplier. The E2M1 code bits << 6 are the
// BF16 bits of c * 2^-126 (the subnormal 0.5 included), and one packed multiply by S * 2^116 (a BF16 splat, exact)
// forms the pair's weights.

#include "ops/common/canonical_math.h"

#include <cstdint>

namespace infernix::ops::offloaded_moe::bf16w {

__device__ __forceinline__ unsigned mul_bf16x2(unsigned a, unsigned b) {
    unsigned d;
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
    return d;
}

// The exact BF16 weights c * S * 2^-10 of the codes of a pair of elements: `codes` holds an E2M1 code in the low 4 bits
// of each 16-bit half. Bits 0-2 of a code land on bits 6-8 of its half (as a BF16 exponent/mantissa field: c * 2^-126),
// bit 3 (the sign) on bit 15; the 2^-126 and 2^-10 are in `scale`'s factor (S * 2^116).
__device__ __forceinline__ unsigned pair_weights(unsigned codes, unsigned scale) {
    return mul_bf16x2((codes * 0x1040U) & 0x81C081C0U, scale);
}

// S * 2^116 as a BF16 splat for E4M3 scale byte `word` (S = e4m3_scaled / 512, exact in BF16): the shared table entry
// pair_weights takes.
__device__ __forceinline__ std::uint32_t scale_splat(unsigned word) {
    const unsigned bits = canon::f32_bits(static_cast<float>(canon::e4m3_scaled(word)) * 0x1p107F) >> 16;
    return bits | (bits << 16);
}

} // namespace infernix::ops::offloaded_moe::bf16w
