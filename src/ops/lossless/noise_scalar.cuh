#pragma once

// The noise twin (noise.cuh) of binary32 operations and BF16 roundings: the correctly rounded result (round to
// nearest even), or with a seed that result moved to the exact value's other neighbour with the probability of its
// distance from it (f32_noise, bf16_noise), keyed by the exact value so a value computed twice rounds alike. Without a
// seed, or for an exact result, the correctly rounded result itself. The residual (exact value minus the result) is
// exact in binary64 for a product, a sum (two_sum) and a BF16 rounding of a binary32; a quotient's is the exact
// remainder (one FMA) over the divisor; a binary64 value's (f32_n) is that value's. Inkling 2's lossless operations
// (lossless_inkling2.cu) round through these; infernix_lossless_inkling2_test checks each against its exact value.

#include "ops/lossless/cr_math.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace infernix::ops::lossless {

__device__ __forceinline__ float mul_n(float a, float b) {
    const float r = __fmul_rn(a, b);
    if (!noise_active()) { return r; }
    const double e = static_cast<double>(a) * static_cast<double>(b); // exact: 48 significant bits
    return f32_noise(r, e - static_cast<double>(r), value_key(e));
}

__device__ __forceinline__ float add_n(float a, float b) {
    const float r = __fadd_rn(a, b);
    if (!noise_active()) { return r; }
    const DD s = dd_two_sum(static_cast<double>(a), static_cast<double>(b)); // exact: a + b = hi + lo
    return f32_noise(r, (s.hi - static_cast<double>(r)) + s.lo, value_key(s.hi, s.lo));
}

// x / y (and 1 / y): x - r y is exact in binary32 for the correctly rounded quotient r (no underflow), so one FMA
// gives it; the key is the exact quotient's (r and its binary64 residual, both functions of x / y alone).
__device__ __forceinline__ float quotient_noise(float r, float x, float y) {
    if (!noise_active() || !isfinite(r) || y == 0.0F) { return r; }
    const double d = static_cast<double>(__fmaf_rn(-r, y, x)) / static_cast<double>(y);
    return f32_noise(r, d, value_key(static_cast<double>(r), d));
}
__device__ __forceinline__ float div_n(float x, float y) { return quotient_noise(__fdiv_rn(x, y), x, y); }
__device__ __forceinline__ float rcp_n(float y) { return quotient_noise(__frcp_rn(y), 1.0F, y); }

// A binary32's BF16 rounding, as bits.
__device__ __forceinline__ std::uint16_t bf16_n(float v) {
    const std::uint16_t b = __bfloat16_as_ushort(__float2bfloat16_rn(v));
    if (!noise_active() || !isfinite(v)) { return b; }
    return bf16_noise(b, static_cast<double>(v) - bf16_value(b), value_key(static_cast<double>(v)));
}

// A binary64 value's binary32 rounding (a softmax quotient whose interval decided it), noised as certain_f32 noises it.
__device__ __forceinline__ float f32_n(double y) {
    const float f = __double2float_rn(y);
    return f32_noise(f, y - static_cast<double>(f), value_key(y));
}

} // namespace infernix::ops::lossless
