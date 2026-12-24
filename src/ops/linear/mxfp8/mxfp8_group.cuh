#pragma once

// One group of 32 BF16 values as MXFP8 (infernix/ops/mxfp8_activation.h), a warp's eight lanes 8 g + l with four values each.

#include "ops/common/canonical_math.h"

#include <cuda_fp8.h>

namespace infernix::ops::mxfp8_group {

__device__ __forceinline__ float times(float value, float factor) {
    // Preserve BF16 subnormals even if the caller builds with FTZ.
    float product;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(product) : "f"(value), "f"(factor));
    return product;
}

// The largest magnitude's word.
__device__ __forceinline__ unsigned peak(uint2 v) {
    const unsigned a = __vmaxu2(v.x & 0x7fff7fffU, v.y & 0x7fff7fffU);
    unsigned out     = max(a & 0xffffU, a >> 16);
#pragma unroll
    for (int mask = 4; mask; mask >>= 1) { out = max(out, __shfl_xor_sync(0xffffffffU, out, mask, 8)); }
    return out;
}

// The scale's exponent byte. 448 = 1.75 * 2^8; the input and output exponent biases cancel.
__device__ __forceinline__ int exponent(unsigned peak) { return max(0, static_cast<int>(peak >> 7) - 8 + ((peak & 127) > 96)); }

// The codes of a word's two values under the scale of exponent e.
__device__ __forceinline__ unsigned encode(unsigned pair, int e) {
    const float inverse = __uint_as_float(static_cast<unsigned>(254 - e) << 23);
    const float2 x      = make_float2(times(__uint_as_float(pair << 16), inverse), times(__uint_as_float(pair & 0xffff0000U), inverse));
    return __nv_cvt_float2_to_fp8x2(x, __NV_SATFINITE, __NV_E4M3);
}

// The values the codes of a group stand for: every one is a BF16 value. A group with an Inf or NaN stays. Rounded values round to
// themselves: a peak that the least scale rounds to 448 of a zero one's is flushed at once, as it would be the second time. The CPU's
// offloaded_moe::mxfp8_round does the same.
__device__ __forceinline__ uint2 rounded(uint2 v) {
    const unsigned top = peak(v);
    if (top >= 0x7f80U) { return v; }
    const int e      = top <= 0x468U ? 0 : exponent(top);
    const float unit = __uint_as_float(static_cast<unsigned>(e) << 23) * (1.0F / 512.0F); // of a code's integer; e >= 10 keeps it normal
    const auto word  = [&](unsigned pair) {
        if (e == 0) { return pair & 0x80008000U; }
        const unsigned codes = encode(pair, e);
        const auto value     = [&](unsigned code) {
            const auto integer = static_cast<float>(canon::e4m3_scaled(code & 0x7fU));
            // Below that the power goes in two steps, each exact.
            const float magnitude = e >= 10 ? integer * unit : times(integer * (1.0F / 512.0F), __uint_as_float(static_cast<unsigned>(e) << 23));
            return __float_as_uint(magnitude) >> 16;
        };
        return (pair & 0x80008000U) | value(codes) | (value(codes >> 8) << 16);
    };
    return make_uint2(word(v.x), word(v.y));
}

} // namespace infernix::ops::mxfp8_group
