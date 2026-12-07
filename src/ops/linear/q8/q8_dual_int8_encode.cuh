#pragma once

// The activations of a q8-dual-int8 GEMM (q8_dual_int8.cuh): x [K, T] BF16, token t's K values contiguous, encoded per
// token and 32-value group g with E_g = the smallest exponent such that max |x| < 2^E_g, kept at or above -94 (an
// all-zero group takes E_g = 0; a group whose largest value is below 2^-95 takes the 2^-94 grid):
//   Limbs 2: v = rint(x * 2^(15 - E_g)) clamped to [-32768, 32767], hi = v >> 8 (s8), lo = v & 255 (u8);
//   Limbs 1: v = rint(x * 2^(7 - E_g)) clamped to [-128, 127], hi = v (s8).
// K values past k (to padded_k) encode as zero. A token holding a non-finite value has every code zero and bad = 1 (the
// GEMM writes NaN in its outputs).
//
// Each group's scale reaches the GEMM per form. Limbs 2: 2^(E_g - 15) as FP32. Limbs 1: as the integer MMAs'
// accumulator input (q8_dual_int8.cuh), the float bits of B = 1.5 * 2^(23 + E_g - 7 - kQ8DualInt8Shift): those bits plus
// an integer |n| < 2^22 are the float B + n * 2^(E_g - 7 - kQ8DualInt8Shift) exactly, so an MMA started from them hands
// back its 8-bit sum already scaled; the shift keeps B and every nonzero scaled sum normal over E_g in [-94, 128], and the
// GEMM multiplies its sums by 2^kQ8DualInt8Shift at the end. Layout (q8_dual_int8_planes_bytes), exp_stride = T rounded
// up to 16: hi [T][padded_k]; Limbs 2: lo [T][padded_k], scales [padded_k / 32][exp_stride] FP32; Limbs 1: B bits
// [padded_k / 32][exp_stride / 2][4] int32, each token pair's (2p, 2p + 1, 2p, 2p + 1), the m16n8 accumulator's column
// order, so a lane loads its accumulator input in one 16-byte read; bad [exp_stride].

#include "ops/linear/q8/q8_dual_int8.cuh"

#include <cuda_bf16.h>

#include <cstddef>
#include <cstdint>

namespace infernix::ops::detail {

struct Q8DualInt8Planes {
    std::int8_t* hi         = nullptr;
    std::uint8_t* lo        = nullptr;
    float* token_scales     = nullptr; // Limbs == 2
    std::int32_t* hi_bias   = nullptr; // Limbs == 1
    std::uint8_t* bad       = nullptr;
    std::int32_t exp_stride = 0;

    [[nodiscard]] Q8DualInt8X view() const { return {hi, lo, token_scales, hi_bias, bad, exp_stride}; }
};

// A group's exponent E_g from its largest |value| (the codec above): 0 for a group holding a non-finite value or only
// zeros. Shared by the encoder below and the producers that write the planes themselves (q8_dual_int8_encoded.cu).
__device__ __forceinline__ int q8_dual_int8_group_exponent(float amax, bool finite) {
    return finite && amax > 0.0f ? max(-94, ((__float_as_int(amax) >> 23) & 0xFF) - 126) : 0;
}

// One value's code at exponent E (the clamped integer: 16-bit for two limbs, 8-bit for one), 0 in a non-finite group.
template <int Limbs>
__device__ __forceinline__ int q8_dual_int8_code(float v, int E, bool finite) {
    constexpr int kTop = Limbs == 2 ? 15 : 7;
    if (!finite) { return 0; }
    const int q = __float2int_rn(ldexpf(v, kTop - E));
    return Limbs == 2 ? max(-32768, min(32767, q)) : max(-128, min(127, q));
}

// A group's scale operand for token t (layout above), written once a group.
template <int Limbs>
__device__ __forceinline__ void q8_dual_int8_store_group_scale(const Q8DualInt8Planes& planes, int g, int t, int E) {
    if constexpr (Limbs == 2) {
        // 2^(E - 15) from its exponent bits (E in [-94, 128]: a normal float).
        planes.token_scales[static_cast<std::size_t>(g) * planes.exp_stride + t] = __int_as_float((E - 15 + 127) << 23);
    } else {
        // B's bits: biased exponent 127 + 23 + E - 7 - shift (E in [-94, 128]: 32..254), mantissa 0.5, at the
        // token's places in its pair's quad (2p, 2p + 1, 2p, 2p + 1).
        const std::int32_t bias = ((143 - kQ8DualInt8Shift + E) << 23) | 0x400000;
        const std::size_t pair = static_cast<std::size_t>(g) * planes.exp_stride * 2 + (t >> 1) * 4 + (t & 1);
        planes.hi_bias[pair]     = bias;
        planes.hi_bias[pair + 2] = bias;
    }
}

[[nodiscard]] inline std::int32_t q8_dual_int8_exp_stride(std::int32_t tokens) { return (tokens + 15) / 16 * 16; }

[[nodiscard]] inline std::size_t q8_dual_int8_planes_bytes(std::int32_t padded_k, std::int32_t tokens, int limbs) {
    const auto round = [](std::size_t b) { return (b + 255) / 256 * 256; };
    const std::size_t plane  = static_cast<std::size_t>(tokens) * padded_k;
    const std::size_t groups = static_cast<std::size_t>(padded_k / 32) * q8_dual_int8_exp_stride(tokens);
    const std::size_t biases = limbs == 2 ? round(groups * 4) : round(groups * 8);
    return round(plane) * static_cast<std::size_t>(limbs) + biases + round(static_cast<std::size_t>(q8_dual_int8_exp_stride(tokens)));
}

[[nodiscard]] inline Q8DualInt8Planes carve_q8_dual_int8_planes(void* base, std::int32_t padded_k, std::int32_t tokens,
                                                                int limbs) {
    const auto round = [](std::size_t b) { return (b + 255) / 256 * 256; };
    auto* p = static_cast<unsigned char*>(base);
    const std::size_t plane = static_cast<std::size_t>(tokens) * padded_k;
    Q8DualInt8Planes out;
    out.exp_stride = q8_dual_int8_exp_stride(tokens);
    const std::size_t groups = static_cast<std::size_t>(padded_k / 32) * out.exp_stride;
    out.hi = reinterpret_cast<std::int8_t*>(p);
    p += round(plane);
    if (limbs == 2) {
        out.lo = p;
        p += round(plane);
    }
    if (limbs == 2) {
        out.token_scales = reinterpret_cast<float*>(p);
        p += round(groups * 4);
    } else {
        out.hi_bias = reinterpret_cast<std::int32_t*>(p);
        p += round(groups * 8);
    }
    out.bad = p;
    return out;
}

// One CTA a token: warp w takes groups w, w + 8, ...; eight lanes a group, four values a lane.
template <int Limbs>
__global__ void __launch_bounds__(256) q8_dual_int8_encode_kernel(const __nv_bfloat16* __restrict__ x, int k,
                                                                  int padded_k, Q8DualInt8Planes planes) {
    const int t = static_cast<int>(blockIdx.x);
    const int warp = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
    const int groups = padded_k / 32;
    bool all_finite = true;
    for (int g0 = warp * 4; g0 < groups; g0 += 32) {
        const int g = g0 + lane / 8;
        const bool active = g < groups;
        const int k0 = g * 32 + (lane % 8) * 4;
        float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (active) {
            const __nv_bfloat16* src = x + static_cast<std::size_t>(t) * k + k0;
            if (k0 + 4 <= k && (k % 4) == 0) {
                const uint2 raw = *reinterpret_cast<const uint2*>(src);
                const __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
                const __nv_bfloat162 p1 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
                v[0] = __low2float(p0), v[1] = __high2float(p0), v[2] = __low2float(p1), v[3] = __high2float(p1);
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) { v[i] = k0 + i < k ? __bfloat162float(src[i]) : 0.0f; }
            }
        }
        float amax = 0.0f;
        bool finite = true;
#pragma unroll
        for (int i = 0; i < 4; ++i) { amax = fmaxf(amax, fabsf(v[i])); finite = finite && isfinite(v[i]); }
#pragma unroll
        for (int o = 1; o < 8; o <<= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
            const int other = __shfl_xor_sync(0xFFFFFFFFu, finite ? 1 : 0, o); // every lane shuffles
            finite = finite && other != 0;
        }
        all_finite = all_finite && finite;
        if (!active) { continue; }
        const int E = q8_dual_int8_group_exponent(amax, finite);
        std::uint32_t hw = 0, lw = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int q = q8_dual_int8_code<Limbs>(v[i], E, finite);
            if constexpr (Limbs == 2) {
                hw |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(q >> 8)) << (8 * i);
                lw |= static_cast<std::uint32_t>(q & 0xFF) << (8 * i);
            } else {
                hw |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(q)) << (8 * i);
            }
        }
        const std::size_t at = static_cast<std::size_t>(t) * padded_k + k0;
        *reinterpret_cast<std::uint32_t*>(planes.hi + at) = hw;
        if constexpr (Limbs == 2) { *reinterpret_cast<std::uint32_t*>(planes.lo + at) = lw; }
        if ((lane % 8) == 0) { q8_dual_int8_store_group_scale<Limbs>(planes, g, t, E); }
    }
    const int any_bad = __syncthreads_or(all_finite ? 0 : 1);
    if (threadIdx.x == 0) { planes.bad[t] = static_cast<std::uint8_t>(any_bad); }
}

template <int Limbs>
void launch_q8_dual_int8_encode(const __nv_bfloat16* x, std::int32_t k, std::int32_t padded_k, std::int32_t tokens,
                                const Q8DualInt8Planes& planes, cudaStream_t stream) {
    if (tokens <= 0) { return; }
    q8_dual_int8_encode_kernel<Limbs><<<tokens, 256, 0, stream>>>(x, k, padded_k, planes);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace infernix::ops::detail
