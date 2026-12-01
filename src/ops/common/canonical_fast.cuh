#pragma once

// Device-only straight-line forms of canonical_math.h's transcendental functions and constant divisions: the same bits for every
// binary32 the old forms accept (a NaN result is some NaN, as every consumer rounds it to BF16's canonical one), without the branches
// that keep a thread's independent values from overlapping (tests/ops/test_w4a4_sparse_moe.cu compares them with the old forms over
// every binary32).

#include "ops/common/canonical_math.h"

#include <cstdint>

namespace infernix::ops::canon {

inline constexpr int kFastMagicBits  = 0x4B400000; // 1.5 * 2^23
inline constexpr float kFastMagicInt = 12582912.0F;

// 1 / b refined once from the reciprocal table (b a normal of magnitude well inside the binary32 range).
__device__ __forceinline__ float rcp_refined(float b) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(b));
    return fma_rn(fma_rn(-b, r, 1.0F), r, r);
}

// a / b by r = rcp_refined(b) or a correctly rounded 1 / b: one corrected quotient.
__device__ __forceinline__ float quotient(float a, float b, float r) {
    const float q = mul_rn(a, r);
    return fma_rn(fma_rn(-b, q, a), r, q);
}

// exp_c(x) for x <= 0 (NaN in, NaN out; -inf gives 0).
__device__ __forceinline__ float exp_nonpos(float x) {
    const float t  = add_rn(mul_rn(x, 1.44269502162933349609375F), kFastMagicInt);
    const float n  = add_rn(t, -kFastMagicInt);
    const float r0 = fma_rn(-n, 0.693145751953125F, x);
    const float r  = fma_rn(-n, 1.428606765330187045e-06F, r0);
    float p        = 1.0F / 5040.0F;
    p              = fma_rn(p, r, 1.0F / 720.0F);
    p              = fma_rn(p, r, 1.0F / 120.0F);
    p              = fma_rn(p, r, 1.0F / 24.0F);
    p              = fma_rn(p, r, 1.0F / 6.0F);
    p              = fma_rn(p, r, 0.5F);
    p              = fma_rn(p, r, 1.0F);
    p              = fma_rn(p, r, 1.0F);
    const int k  = __float_as_int(t) - kFastMagicBits;
    const int k1 = k / 2;
    const int k2 = k - k1;
    const float s1 = f32_from_bits(static_cast<std::uint32_t>(k1 + 127) << 23);
    const float s2 = f32_from_bits(static_cast<std::uint32_t>(k2 + 127) << 23);
    const float e  = mul_rn(mul_rn(p, s1), s2);
    return x < -103.97208404541015625F ? 0.0F : e;
}

// sigmoid_c(g).
__device__ __forceinline__ float sigmoid_fast(float g) {
    const float e = exp_nonpos(-f32_from_bits(f32_bits(g) & 0x7FFFFFFFU));
    const float d = add_rn(1.0F, e);
    const float n = g >= 0.0F ? 1.0F : e;
    return quotient(n, d, rcp_refined(d));
}

// tanh_c(y).
__device__ __forceinline__ float tanh_fast(float y) {
    const std::uint32_t sign = f32_bits(y) & 0x80000000U;
    const float a            = f32_from_bits(f32_bits(y) & 0x7FFFFFFFU);
    // |y| < 0.6: the odd series.
    const float s = mul_rn(a, a);
    float p       = -0x1.967e18p-14F;
    p             = fma_rn(p, s, 0x1.f57d78p-13F);
    p             = fma_rn(p, s, -0x1.355824p-11F);
    p             = fma_rn(p, s, 0x1.7da364p-10F);
    p             = fma_rn(p, s, -0x1.d6d3d0p-9F);
    p             = fma_rn(p, s, 0x1.226e36p-7F);
    p             = fma_rn(p, s, -0x1.664f48p-6F);
    p             = fma_rn(p, s, 0x1.ba1ba2p-5F);
    p             = fma_rn(p, s, -0x1.111112p-3F);
    p             = fma_rn(p, s, 0x1.555556p-2F);
    const float small = fma_rn(mul_rn(a, s), -p, a);
    // 0.6 <= |y| < 9: e / (e + 2), e = expm1(2 |y|).
    const float x2 = mul_rn(2.0F, a);
    const float t  = add_rn(mul_rn(x2, 1.44269502162933349609375F), kFastMagicInt);
    const float n  = add_rn(t, -kFastMagicInt);
    const float r0 = fma_rn(-n, 0.693145751953125F, x2);
    const float r  = fma_rn(-n, 1.428606765330187045e-06F, r0);
    float q        = 1.0F / 362880.0F;
    q              = fma_rn(q, r, 1.0F / 40320.0F);
    q              = fma_rn(q, r, 1.0F / 5040.0F);
    q              = fma_rn(q, r, 1.0F / 720.0F);
    q              = fma_rn(q, r, 1.0F / 120.0F);
    q              = fma_rn(q, r, 1.0F / 24.0F);
    q              = fma_rn(q, r, 1.0F / 6.0F);
    q              = fma_rn(q, r, 0.5F);
    const float m     = fma_rn(mul_rn(q, r), r, r);
    const int k       = __float_as_int(t) - kFastMagicBits;
    const float scale = f32_from_bits(static_cast<std::uint32_t>(k + 127) << 23);
    const float e     = add_rn(mul_rn(m, scale), add_rn(scale, -1.0F));
    const float d     = add_rn(e, 2.0F);
    const float large = quotient(e, d, rcp_refined(d));
    const float value = a >= 9.0F ? 1.0F : (a < 0.6F ? small : large);
    return f32_from_bits(f32_bits(value) | sign);
}

// v / c for a positive constant c with rc = fl32(1 / c) (pass 1.0F / c as a constant expression): div_rn's result for every v in
// its range of fast values; others take div_rn (a rarely taken branch).
__device__ __forceinline__ float div_const(float v, float c, float rc) {
    const std::uint32_t m = f32_bits(v) & 0x7FFFFFFFU;
    if (m - 0x1E000000U < 0x61000000U) { return quotient(v, c, rc); }
    return div_rn(v, c);
}

} // namespace infernix::ops::canon
