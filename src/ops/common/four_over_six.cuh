#pragma once

// The four-over-six NVFP4 activation rule of canonical_math.h on the conversion instructions (device only): the same codes,
// scale words and choice as canon::four_over_six_block, whose E2M1 and E4M3 encoders compare their input with every code's
// boundary (a chain of seven comparisons an element, branches in the exponent cases). The instructions cvt.rn.satfinite
// .e2m1x2.f32 and .e4m3 round to nearest even and saturate as those encoders do (tests/ops/test_w4a4_sparse_moe.cu compares them for
// every non-NaN binary32 and blocks of rows); a NaN differs, and only a column whose activations are already not finite
// reaches an encoder with one.

#include "ops/common/canonical_math.h"

#include <cuda_fp8.h>

#include <cstdint>

namespace infernix::ops::canon {

// e2m1_rn_satfinite of a (low nibble) and b (high nibble).
__device__ __forceinline__ unsigned e2m1_pair(float a, float b) {
    unsigned out;
    asm("{\n"
        ".reg .b8 r;\n"
        "cvt.rn.satfinite.e2m1x2.f32 r, %2, %1;\n"
        "mov.b32 %0, {r, r, r, r};\n"
        "}\n"
        : "=r"(out)
        : "f"(a), "f"(b));
    return out & 0xFFU;
}

// e4m3_rn_satfinite of a non-negative finite value.
__device__ __forceinline__ std::uint8_t e4m3_hw(float x) {
    return static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3));
}

// The E2M1 quotients of a block's elements by one divisor: fl32(x / d) from the reciprocal the elements share, one FMA
// correction after the first estimate. e2m1_pair gives these quotients the codes it gives div_rn's for every BF16 x and
// every normal d (test_offloaded_moe_a4_geometries' criterion Q: each significand of both). An estimate at or below 2^-4
// (code 0, its sign kept), or from 8 on (saturated, or not finite), is returned as it is.
struct A4Divisor {
    float d, reciprocal; // reciprocal 0: d lies outside the range where the products below are normal
};

__device__ __forceinline__ A4Divisor a4_divisor(float d) {
    return {d, d >= 0x1p-60F && d <= 0x1p60F ? __frcp_rn(d) : 0.0F};
}

__device__ __forceinline__ float a4_quotient(float x, const A4Divisor& by) {
    if (by.reciprocal == 0.0F) { return div_rn(x, by.d); }
    const float q = mul_rn(x, by.reciprocal);
    const float a = fabsf(q);
    return a > 0x1p-4F && a < 8.0F ? fma_rn(fma_rn(-q, by.d, x), by.reciprocal, q) : q;
}

// The signed E2M1 value of a code (its 3 magnitude bits read as a binary32 of exponent field mag >> 1 and top mantissa bit
// mag & 1: the E2M1 value times 2^-126, the subnormal 0.5 included), exact.
__device__ __forceinline__ float e2m1_signed_value(unsigned code) {
    return mul_rn(f32_from_bits(((code & 7U) << 22) | ((code & 8U) << 28)), 0x1p126F);
}

__device__ __forceinline__ FourOverSixWords four_over_six_words_hw(float bmax, const FourOverSixRow& row) {
    const float v6 = mul_rn(bmax, mul_rn(row.enc, 1.0F / 6.0F));
    const float v4 = mul_rn(bmax, mul_rn(row.enc, 0.25F));
    return {e4m3_hw(v6 < 448.0F ? v6 : 448.0F), e4m3_hw(v4 < 448.0F ? v4 : 448.0F)};
}

// four_over_six_half's result and codes.
__device__ __forceinline__ float four_over_six_half_hw(const float (&x)[8], std::uint8_t word, const FourOverSixRow& row,
                                                       std::uint8_t (&codes)[8]) {
    constexpr float kFp32Max = 3.4028234663852886e38F;
    const float s   = e4m3_value(word);
    const float inv = div_rn(1.0F, mul_rn(s, row.dec));
    const float k   = inv < kFp32Max ? inv : kFp32Max;
    float err[8];
    unsigned pair[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) { pair[j] = e2m1_pair(mul_rn(x[2 * j], k), mul_rn(x[2 * j + 1], k)); }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const unsigned code = (pair[j >> 1] >> (4 * (j & 1))) & 0xFU;
        codes[j]            = static_cast<std::uint8_t>(code);
        const float c = e2m1_signed_value(code);
        const float d = add_rn(mul_rn(mul_rn(c, s), row.outer), -x[j]);
        err[j]        = f32_from_bits(f32_bits(d) & 0x7FFFFFFFU);
    }
#pragma unroll
    for (int width = 4; width >= 1; width /= 2) {
#pragma unroll
        for (int j = 0; j < width; ++j) { err[j] = add_rn(err[2 * j], err[2 * j + 1]); }
    }
    return err[0];
}

// four_over_six_block's result.
__device__ __forceinline__ FourOverSixBlock four_over_six_block_hw(const float (&x)[16], const FourOverSixRow& row) {
    float bmax = 0.0F;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float a = f32_from_bits(f32_bits(x[j]) & 0x7FFFFFFFU);
        bmax          = a > bmax ? a : bmax;
    }
    const FourOverSixWords w = four_over_six_words_hw(bmax, row);
    float lo[8], hi[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) { lo[j] = x[j], hi[j] = x[8 + j]; }
    std::uint8_t c6[2][8], c4[2][8];
    const float err6 = add_rn(four_over_six_half_hw(lo, w.six, row, c6[0]), four_over_six_half_hw(hi, w.six, row, c6[1]));
    const float err4 = add_rn(four_over_six_half_hw(lo, w.four, row, c4[0]), four_over_six_half_hw(hi, w.four, row, c4[1]));
    const bool four  = err4 < err6;
    FourOverSixBlock out{};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        out.code[j]     = four ? c4[0][j] : c6[0][j];
        out.code[8 + j] = four ? c4[1][j] : c6[1][j];
    }
    out.scale_word = four ? w.four : w.six;
    return out;
}

} // namespace infernix::ops::canon
