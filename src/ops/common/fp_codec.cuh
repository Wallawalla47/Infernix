#pragma once

// The FP8 (E4M3) and FP4 (E2M1) decodes the kernels share (CU-05): one home per value and target type. Each function is
// the spelling its callers compiled before, and their SASS is unchanged; where two spellings of one decode compiled to
// different instructions, the callers keep theirs (CU-05's record names them). Moving a caller onto another spelling (the
// native pair conversions CUDA 13.2 exposes, say) is a measured change, not this re-use. The lossless route's integer
// decompositions and the Op tests' oracles stay their own.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>

#include <cstdint>

namespace infernix::ops {

// ---- E4M3 ----

// A code's value, exactly (every E4M3 value is a float; NaN codes give NaN).
__device__ __forceinline__ float e4m3_to_float(std::uint8_t code) {
    __nv_fp8_e4m3 value;
    value.__x = code;
    return static_cast<float>(value);
}

// A code's value as FP16, exactly (every E4M3 value is an FP16 value).
__device__ __forceinline__ __half e4m3_to_half(std::uint8_t code) {
    __nv_fp8_e4m3 value;
    value.__x = code;
    return static_cast<__half>(value);
}

// Two codes (the low byte first) as two floats, exactly.
__device__ __forceinline__ float2 e4m3x2_to_float2(std::uint16_t pair) {
    __nv_fp8x2_e4m3 value;
    value.__x = pair;
    return static_cast<float2>(value);
}

// Two codes (the low byte first) as an FP16 pair, exactly.
__device__ __forceinline__ __half2 e4m3x2_to_half2(std::uint16_t pair) {
    __nv_fp8x2_e4m3 value;
    value.__x = pair;
    return static_cast<__half2>(value);
}

// Two codes (the low byte first) as a BF16 pair's bits, exactly: the native widening where the toolkit exposes it on
// sm_120a, else through FP16 (every E4M3 value is an FP16 and a BF16 value).
__device__ __forceinline__ unsigned e4m3x2_to_bf16x2_bits(std::uint16_t pair) {
#if __CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2)
    // PTX 9.2 exposes the native pair widening on the project's sm_120a target.
    unsigned result;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(result) : "h"(pair));
    return result;
#else
    // CUDA 13.1 retains the exact FP16 bridge.
    __nv_fp8x2_e4m3 fp8;
    fp8.__x                 = pair;
    const __half2 half_pair = static_cast<__half2>(fp8);

    union {
        __nv_bfloat162 pair;
        unsigned bits;
    } result;

    result.pair = __halves2bfloat162(__nv_bfloat16(__low2half(half_pair)), __nv_bfloat16(__high2half(half_pair)));
    return result.bits;
#endif
}

// A finite code's value from its fields (the saturating encoders' codes; the NaN codes read as +-480, not NaN).
__device__ __forceinline__ float e4m3_finite_to_float(unsigned code) {
    const unsigned exponent = (code >> 3) & 0xFU;
    const unsigned mantissa = code & 0x7U;
    const float magnitude =
        exponent == 0U ? static_cast<float>(mantissa) * 0.001953125F // 2^-9: subnormal
                       : __uint_as_float(((exponent + 120U) << 23) | (mantissa << 20));
    return (code & 0x80U) != 0U ? -magnitude : magnitude;
}

// ---- E2M1 ----

// Two codes (the low nibble first) as two floats, exactly.
__device__ __forceinline__ float2 e2m1x2_to_float2(std::uint8_t pair) {
    __nv_fp4x2_e2m1 value;
    value.__x = pair;
    return static_cast<float2>(value);
}

// Two codes (the low nibble first) as an FP16 pair, exactly.
__device__ __forceinline__ __half2 e2m1x2_to_half2(std::uint8_t pair) {
    __nv_fp4x2_e2m1 value;
    value.__x = pair;
    return static_cast<__half2>(value);
}

} // namespace infernix::ops
