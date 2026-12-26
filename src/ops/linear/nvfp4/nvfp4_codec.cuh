#pragma once

#include "ops/common/fp_codec.cuh"
#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"

#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>

#include <cstdint>

namespace infernix::ops::detail {

__device__ __forceinline__ float2 decode_nvfp4_e2m1x2(std::uint8_t storage) {
    return ::infernix::ops::e2m1x2_to_float2(storage);
}

__device__ __forceinline__ float decode_nvfp4_e4m3(std::uint8_t storage) {
    __nv_fp8x2_e4m3 value;
    value.__x = static_cast<std::uint16_t>(storage) | (static_cast<std::uint16_t>(storage) << 8);
    return static_cast<float2>(value).x;
}

__device__ __forceinline__ unsigned nvfp4_scaled_pair_bf16(std::uint8_t code, std::uint8_t scale) {
#if __CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2)
    // PTX 9.2 exposes native pair widening. E2M1 times a finite E4M3 scale needs
    // at most six significand bits, so the BF16 multiplication is exact.
    unsigned values, multiplier, result;
    asm("{\n"
        ".reg .b8 packed;\n"
        "mov.b32 {packed, _, _, _}, %1;\n"
        "cvt.rn.bf16x2.e2m1x2 %0, packed;\n"
        "}\n"
        : "=r"(values)
        : "r"(static_cast<unsigned>(code)));
    const auto scale_pair = static_cast<std::uint16_t>(scale | (static_cast<unsigned>(scale) << 8));
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(multiplier) : "h"(scale_pair));
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(result) : "r"(values), "r"(multiplier));
    return result;
#else
    // CUDA 13.1 retains the exact FP32 expansion.
    const float2 values    = decode_nvfp4_e2m1x2(code);
    const float multiplier = decode_nvfp4_e4m3(scale);

    union {
        __nv_bfloat162 pair;
        unsigned bits;
    } result;

    result.pair = __floats2bfloat162_rn(values.x * multiplier, values.y * multiplier);
    return result.bits;
#endif
}

__device__ __forceinline__ int nvfp4_a16_shared_col_64(int row, int col) {
    return col ^ ((row & 7) << 3);
}

__device__ __forceinline__ std::int64_t nvfp4_scale_byte_offset(int row, int group, int k) {
    return static_cast<std::int64_t>((row / 128) * (k / 64) + group / 4) * 512 + (row & 31) * 16 +
           ((row & 127) >> 5) * 4 + (group & 3);
}

struct alignas(8) Nvfp4QuantizedK16 {
    std::uint32_t codes_lo;
    std::uint32_t codes_hi;
    std::uint8_t scale;
};

static_assert(alignof(Nvfp4QuantizedK16) == 8);

__device__ __forceinline__ void
pack_nvfp4_e2m1x16(const float2 (&values)[8], std::uint32_t& codes_lo, std::uint32_t& codes_hi) {
    asm volatile("{\n"
                 ".reg .b8 b0;\n"
                 ".reg .b8 b1;\n"
                 ".reg .b8 b2;\n"
                 ".reg .b8 b3;\n"
                 ".reg .b8 b4;\n"
                 ".reg .b8 b5;\n"
                 ".reg .b8 b6;\n"
                 ".reg .b8 b7;\n"
                 "cvt.rn.satfinite.e2m1x2.f32 b0, %3, %2;\n"
                 "cvt.rn.satfinite.e2m1x2.f32 b1, %5, %4;\n"
                 "cvt.rn.satfinite.e2m1x2.f32 b2, %7, %6;\n"
                 "cvt.rn.satfinite.e2m1x2.f32 b3, %9, %8;\n"
                 "cvt.rn.satfinite.e2m1x2.f32 b4, %11, %10;\n"
                 "cvt.rn.satfinite.e2m1x2.f32 b5, %13, %12;\n"
                 "cvt.rn.satfinite.e2m1x2.f32 b6, %15, %14;\n"
                 "cvt.rn.satfinite.e2m1x2.f32 b7, %17, %16;\n"
                 "mov.b32 %0, {b0,b1,b2,b3};\n"
                 "mov.b32 %1, {b4,b5,b6,b7};\n"
                 "}\n"
                 : "=r"(codes_lo), "=r"(codes_hi)
                 : "f"(values[0].x), "f"(values[0].y), "f"(values[1].x), "f"(values[1].y),
                   "f"(values[2].x), "f"(values[2].y), "f"(values[3].x), "f"(values[3].y),
                   "f"(values[4].x), "f"(values[4].y), "f"(values[5].x), "f"(values[5].y),
                   "f"(values[6].x), "f"(values[6].y), "f"(values[7].x), "f"(values[7].y));
}

// Encode already BF16-rounded inputs from registers (for producer fusion) or
// from the ordinary packed load below. Reciprocal replaces the sixteen
// per-value divisions with one reciprocal plus multiplies.
// Measured faster on latency-bound small grids (linear MMA route, T < 1024) and measurably
// slower on the throughput-bound TMA route, so callers select it explicitly; the default keeps
// historical behavior. The two formulations are algebraically identical and differ only in
// floating-point rounding (~1 ulp); the resulting output error stays within the A4 allowance.
template <bool Reciprocal>
__device__ __forceinline__ Nvfp4QuantizedK16 quantize_nvfp4_k16_pairs(float2 (&values)[8],
                                                                      float input_scale_divisor) {
    float max_abs = 0.0F;
#pragma unroll
    for (int pair = 0; pair < 8; ++pair) {
        max_abs = fmaxf(max_abs, fabsf(values[pair].x));
        max_abs = fmaxf(max_abs, fabsf(values[pair].y));
    }

    Nvfp4QuantizedK16 result{};
    const float scale_unencoded = __fdiv_rn(input_scale_divisor * max_abs, 6.0F);
    result.scale                = __nv_cvt_float_to_fp8(scale_unencoded, __NV_SATFINITE, __NV_E4M3);
    if (result.scale == 0) { return result; }

    const float decoded_scale = decode_nvfp4_e4m3(result.scale);
    if constexpr (Reciprocal) {
        const float gain = input_scale_divisor * __fdiv_rn(1.0F, decoded_scale);
#pragma unroll
        for (int pair = 0; pair < 8; ++pair) {
            values[pair].x = values[pair].x * gain;
            values[pair].y = values[pair].y * gain;
        }
    } else {
#pragma unroll
        for (int pair = 0; pair < 8; ++pair) {
            values[pair].x = __fdiv_rn(values[pair].x * input_scale_divisor, decoded_scale);
            values[pair].y = __fdiv_rn(values[pair].y * input_scale_divisor, decoded_scale);
        }
    }
    pack_nvfp4_e2m1x16(values, result.codes_lo, result.codes_hi);
    return result;
}

template <bool Reciprocal = false>
__device__ __forceinline__ Nvfp4QuantizedK16 quantize_nvfp4_k16(const __nv_bfloat16* source,
                                                                float input_scale_divisor) {
    const uint4 packed0                = load_vec<uint4>(source);
    const uint4 packed1                = load_vec<uint4>(source + 8);
    const std::uint32_t represented[8] = {
        packed0.x, packed0.y, packed0.z, packed0.w, packed1.x, packed1.y, packed1.z, packed1.w,
    };
    float2 values[8];
#pragma unroll
    for (int pair = 0; pair < 8; ++pair) { values[pair] = bf16x2_bits_to_float2(represented[pair]); }
    return quantize_nvfp4_k16_pairs<Reciprocal>(values, input_scale_divisor);
}

// Two adjacent pairs' E2M1 codes as pack_nvfp4_e2m1x16 writes them: a's byte, then b's (the low 16 bits).
__device__ __forceinline__ std::uint32_t pack_nvfp4_e2m1x4(float2 a, float2 b) {
    std::uint32_t out;
    asm("{\n"
        ".reg .b8 b0;\n"
        ".reg .b8 b1;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
        "mov.b32 %0, {b0, b1, b0, b1};\n"
        "}\n"
        : "=r"(out)
        : "f"(a.x), "f"(a.y), "f"(b.x), "f"(b.y));
    return out & 0xFFFFU;
}

// quantize_nvfp4_terms_k16 (below) by the four lanes of a quad, the same bytes: lane q = lane & 3 holds the group's
// elements 4q..4q+3 (`packed`: their BF16 values, two a word) and returns their two code bytes per term (bytes 2q and
// 2q+1 of the group's eight) and every term's scale. The group's max reduces over the quad (a maximum is exact in any
// order); each lane divides and packs its own four values, a quarter of the one-lane form's latency. `mask` names the
// quad's lanes, which all take part.
template <int Terms>
__device__ __forceinline__ void quantize_nvfp4_terms_quad(uint2 packed, float input_scale_divisor, unsigned mask,
                                                          std::uint16_t (&codes)[Terms], std::uint8_t (&scales)[Terms]) {
    const float2 first = bf16x2_bits_to_float2(packed.x), second = bf16x2_bits_to_float2(packed.y);
    float2 remainder[2] = {make_float2(__fmul_rn(first.x, input_scale_divisor), __fmul_rn(first.y, input_scale_divisor)),
                           make_float2(__fmul_rn(second.x, input_scale_divisor),
                                       __fmul_rn(second.y, input_scale_divisor))};
#pragma unroll
    for (int term = 0; term < Terms; ++term) {
        float max_abs = 0.0F;
#pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
            max_abs = fmaxf(max_abs, fabsf(remainder[pair].x));
            max_abs = fmaxf(max_abs, fabsf(remainder[pair].y));
        }
        max_abs = fmaxf(max_abs, __shfl_xor_sync(mask, max_abs, 1));
        max_abs = fmaxf(max_abs, __shfl_xor_sync(mask, max_abs, 2));
        scales[term] = __nv_cvt_float_to_fp8(__fdiv_rn(max_abs, 6.0F), __NV_SATFINITE, __NV_E4M3);
        codes[term]  = 0;
        // A zero scale encodes zero; the remainder carries on to the next term unchanged.
        if (scales[term] == 0) { continue; }
        const float scale = decode_nvfp4_e4m3(scales[term]);
        const std::uint32_t pair_codes =
            pack_nvfp4_e2m1x4(make_float2(__fdiv_rn(remainder[0].x, scale), __fdiv_rn(remainder[0].y, scale)),
                              make_float2(__fdiv_rn(remainder[1].x, scale), __fdiv_rn(remainder[1].y, scale)));
        codes[term] = static_cast<std::uint16_t>(pair_codes);
        if (term + 1 == Terms) { break; }
#pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
            const float2 code = decode_nvfp4_e2m1x2(static_cast<std::uint8_t>(pair_codes >> (8 * pair)));
            remainder[pair].x = __fsub_rn(remainder[pair].x, __fmul_rn(code.x, scale));
            remainder[pair].y = __fsub_rn(remainder[pair].y, __fmul_rn(code.y, scale));
        }
    }
}

// __nv_cvt_float_to_fp8(__fdiv_rn(max_abs, 6), saturating, E4M3) and 1 / decode_nvfp4_e4m3(scale), bit for bit, without the division's test of its
// operands' exponents, which keeps the compiler from running several quotients side by side. test_nvfp4_group_scale.cu compares every
// magnitude and every scale (0 gives an infinity or a NaN).
__device__ __forceinline__ std::uint8_t nvfp4_group_scale(float max_abs) {
    const float x = fminf(max_abs, 4096.0F); // past 6 * 448 the scale saturates
    const float q = __fmul_rn(x, 1.0F / 6.0F);
    return __nv_cvt_float_to_fp8(fmaf(fmaf(-6.0F, q, x), 1.0F / 6.0F, q), __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ float nvfp4_scale_reciprocal(float scale) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(scale));
    return fmaf(r, fmaf(-scale, r, 1.0F), r);
}
// The E2M1 code of __fdiv_rn(x, scale) is that of this quotient, for every x up to 4096 in magnitude and every scale but zero, whose
// nvfp4_scale_reciprocal is `inverse`; without the division's branch either. The same test compares them all.
__device__ __forceinline__ float nvfp4_scaled_quotient(float x, float scale, float inverse) {
    const float q = __fmul_rn(x, inverse);
    return copysignf(fmaf(fmaf(-scale, q, x), inverse, q), x);
}

// quantize_nvfp4_terms_quad on several groups side by side, with one reciprocal a term and group instead of a division a value: of one
// term the bytes of quantize_nvfp4_k16<true>, of several those of quantize_nvfp4_terms_words<Terms, true>. Not Reciprocal: the bytes of
// quantize_nvfp4_terms_quad.
template <int Terms, bool Reciprocal = true, int Groups>
__device__ __forceinline__ void quantize_nvfp4_terms_quads(const uint2 (&packed)[Groups], float input_scale_divisor, unsigned mask,
                                                           std::uint16_t (&codes)[Groups][Terms], std::uint8_t (&scales)[Groups][Terms]) {
    float2 remainder[Groups][2];
#pragma unroll
    for (int g = 0; g < Groups; ++g) {
        // One term's codes come from the values times one gain, as quantize_nvfp4_k16<true>'s do.
        const float gain = Terms == 1 && Reciprocal ? 1.0F : input_scale_divisor;
        const float2 first = bf16x2_bits_to_float2(packed[g].x), second = bf16x2_bits_to_float2(packed[g].y);
        remainder[g][0] = make_float2(__fmul_rn(first.x, gain), __fmul_rn(first.y, gain));
        remainder[g][1] = make_float2(__fmul_rn(second.x, gain), __fmul_rn(second.y, gain));
    }
#pragma unroll
    for (int term = 0; term < Terms; ++term) {
        float top[Groups];
#pragma unroll
        for (int g = 0; g < Groups; ++g) {
            top[g] = fmaxf(fmaxf(fabsf(remainder[g][0].x), fabsf(remainder[g][0].y)), fmaxf(fabsf(remainder[g][1].x), fabsf(remainder[g][1].y)));
            if constexpr (Terms == 1 && Reciprocal) { top[g] = __fmul_rn(top[g], input_scale_divisor); }
        }
#pragma unroll
        for (int step = 1; step <= 2; ++step)
#pragma unroll
            for (int g = 0; g < Groups; ++g) { top[g] = fmaxf(top[g], __shfl_xor_sync(mask, top[g], step)); }
#pragma unroll
        for (int g = 0; g < Groups; ++g) {
            scales[g][term]     = nvfp4_group_scale(top[g]);
            const float scale   = decode_nvfp4_e4m3(scales[g][term]);
            float inverse       = nvfp4_scale_reciprocal(scale);
            if constexpr (Terms == 1 && Reciprocal) { inverse = __fmul_rn(input_scale_divisor, inverse); }
            const auto quotient      = [&](float v) { return Reciprocal ? __fmul_rn(v, inverse) : nvfp4_scaled_quotient(v, scale, inverse); };
            const std::uint32_t four = pack_nvfp4_e2m1x4(make_float2(quotient(remainder[g][0].x), quotient(remainder[g][0].y)),
                                                         make_float2(quotient(remainder[g][1].x), quotient(remainder[g][1].y)));
            // A zero scale encodes zero; what remains is as small for the next term.
            codes[g][term] = scales[g][term] == 0 ? std::uint16_t{0} : static_cast<std::uint16_t>(four);
            if (term + 1 < Terms) {
#pragma unroll
                for (int pair = 0; pair < 2; ++pair) {
                    const float2 code     = decode_nvfp4_e2m1x2(static_cast<std::uint8_t>(codes[g][term] >> (8 * pair)));
                    remainder[g][pair].x = __fsub_rn(remainder[g][pair].x, __fmul_rn(code.x, scale));
                    remainder[g][pair].y = __fsub_rn(remainder[g][pair].y, __fmul_rn(code.y, scale));
                }
            }
        }
    }
}

// The same with the lane's elements at `source` (8-byte aligned).
template <int Terms>
__device__ __forceinline__ void quantize_nvfp4_terms_k16_quad(const __nv_bfloat16* source, float input_scale_divisor,
                                                              unsigned mask, std::uint16_t (&codes)[Terms],
                                                              std::uint8_t (&scales)[Terms]) {
    quantize_nvfp4_terms_quad(load_vec<uint2>(source), input_scale_divisor, mask, codes, scales);
}

// The A4 residual profile: one K16 group as a sum of NVFP4 terms. The remainder starts at the
// divisor-scaled input x * input_scale_divisor; each term encodes it like quantize_nvfp4_k16 (an
// E4M3 scale of max/6, E2M1 codes of value/scale), and the next term encodes what that term's
// decoded code * scale left. Term 0 is therefore bit-identical to quantize_nvfp4_k16, and every term
// shares its divisor, so the MMA sums the terms' products into one accumulator under the same alpha.
// `represented`: the group's BF16 values, two a word. Reciprocal: one division a term and group instead of one a value.
template <int Terms, bool Reciprocal = false>
__device__ __forceinline__ void quantize_nvfp4_terms_words(const std::uint32_t (&represented)[8],
                                                           float input_scale_divisor,
                                                           Nvfp4QuantizedK16 (&terms)[Terms]) {
    float2 remainder[8];
#pragma unroll
    for (int pair = 0; pair < 8; ++pair) {
        const float2 value = bf16x2_bits_to_float2(represented[pair]);
        remainder[pair]    = make_float2(__fmul_rn(value.x, input_scale_divisor),
                                         __fmul_rn(value.y, input_scale_divisor));
    }

#pragma unroll
    for (int term = 0; term < Terms; ++term) {
        float max_abs = 0.0F;
#pragma unroll
        for (int pair = 0; pair < 8; ++pair) {
            max_abs = fmaxf(max_abs, fabsf(remainder[pair].x));
            max_abs = fmaxf(max_abs, fabsf(remainder[pair].y));
        }
        Nvfp4QuantizedK16 quantized{};
        quantized.scale =
            __nv_cvt_float_to_fp8(__fdiv_rn(max_abs, 6.0F), __NV_SATFINITE, __NV_E4M3);
        terms[term] = quantized;
        // A zero scale encodes zero; the remainder carries on to the next term unchanged.
        if (quantized.scale == 0) { continue; }

        const float scale = decode_nvfp4_e4m3(quantized.scale);
        const float inverse = Reciprocal ? __fdiv_rn(1.0F, scale) : 0.0F;
        const auto quotient = [&](float v) { return Reciprocal ? __fmul_rn(v, inverse) : __fdiv_rn(v, scale); };
        float2 quotients[8];
#pragma unroll
        for (int pair = 0; pair < 8; ++pair) {
            quotients[pair] = make_float2(quotient(remainder[pair].x), quotient(remainder[pair].y));
        }
        pack_nvfp4_e2m1x16(quotients, terms[term].codes_lo, terms[term].codes_hi);
        if (term + 1 == Terms) { break; }
        // Code * scale is exact in FP32 (two and four significant bits), so each remainder rounds
        // once, in the subtraction.
#pragma unroll
        for (int pair = 0; pair < 8; ++pair) {
            const std::uint32_t word = pair < 4 ? terms[term].codes_lo : terms[term].codes_hi;
            const float2 code =
                decode_nvfp4_e2m1x2(static_cast<std::uint8_t>(word >> (8 * (pair & 3))));
            remainder[pair].x = __fsub_rn(remainder[pair].x, __fmul_rn(code.x, scale));
            remainder[pair].y = __fsub_rn(remainder[pair].y, __fmul_rn(code.y, scale));
        }
    }
}

// quantize_nvfp4_terms_words on several groups side by side, the same bytes, without a division's branch: a lane that holds whole groups waits
// for its own results, which a branch a value keeps the compiler from overlapping. Values times the divisor up to 4096 in magnitude.
template <int Terms, bool Reciprocal, int Groups>
__device__ __forceinline__ void quantize_nvfp4_terms_groups(const std::uint32_t (&represented)[Groups][8], float input_scale_divisor,
                                                            Nvfp4QuantizedK16 (&terms)[Groups][Terms]) {
    float2 remainder[Groups][8];
#pragma unroll
    for (int g = 0; g < Groups; ++g) {
#pragma unroll
        for (int pair = 0; pair < 8; ++pair) {
            const float2 value = bf16x2_bits_to_float2(represented[g][pair]);
            remainder[g][pair] = make_float2(__fmul_rn(value.x, input_scale_divisor), __fmul_rn(value.y, input_scale_divisor));
        }
    }
#pragma unroll
    for (int term = 0; term < Terms; ++term) {
#pragma unroll
        for (int g = 0; g < Groups; ++g) {
            float top[8]; // a tree: three steps to wait for instead of fifteen
#pragma unroll
            for (int pair = 0; pair < 8; ++pair) { top[pair] = fmaxf(fabsf(remainder[g][pair].x), fabsf(remainder[g][pair].y)); }
#pragma unroll
            for (int half = 4; half > 0; half >>= 1) {
#pragma unroll
                for (int i = 0; i < half; ++i) { top[i] = fmaxf(top[i], top[i + half]); }
            }
            Nvfp4QuantizedK16& to = terms[g][term];
            to.scale              = nvfp4_group_scale(top[0]);
            const float scale     = decode_nvfp4_e4m3(to.scale);
            const float inverse   = nvfp4_scale_reciprocal(scale);
            const auto quotient   = [&](float v) { return Reciprocal ? __fmul_rn(v, inverse) : nvfp4_scaled_quotient(v, scale, inverse); };
            float2 quotients[8];
#pragma unroll
            for (int pair = 0; pair < 8; ++pair) { quotients[pair] = make_float2(quotient(remainder[g][pair].x), quotient(remainder[g][pair].y)); }
            std::uint32_t low, high;
            pack_nvfp4_e2m1x16(quotients, low, high);
            // A zero scale encodes zero; the remainder carries on to the next term unchanged.
            to.codes_lo = to.scale == 0 ? 0U : low;
            to.codes_hi = to.scale == 0 ? 0U : high;
            if (term + 1 < Terms) {
#pragma unroll
                for (int pair = 0; pair < 8; ++pair) {
                    const std::uint32_t word = pair < 4 ? to.codes_lo : to.codes_hi;
                    const float2 code        = decode_nvfp4_e2m1x2(static_cast<std::uint8_t>(word >> (8 * (pair & 3))));
                    remainder[g][pair].x     = __fsub_rn(remainder[g][pair].x, __fmul_rn(code.x, scale));
                    remainder[g][pair].y     = __fsub_rn(remainder[g][pair].y, __fmul_rn(code.y, scale));
                }
            }
        }
    }
}

template <int Terms>
__device__ __forceinline__ void quantize_nvfp4_terms_k16(const __nv_bfloat16* source,
                                                         float input_scale_divisor,
                                                         Nvfp4QuantizedK16 (&terms)[Terms]) {
    const uint4 packed0                = load_vec<uint4>(source);
    const uint4 packed1                = load_vec<uint4>(source + 8);
    const std::uint32_t represented[8] = {
        packed0.x, packed0.y, packed0.z, packed0.w, packed1.x, packed1.y, packed1.z, packed1.w,
    };
    quantize_nvfp4_terms_words(represented, input_scale_divisor, terms);
}

} // namespace infernix::ops::detail
