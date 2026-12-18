#include "infernix/ops/load_weight.h"

#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstddef>
#include <stdexcept>
#include <string>

namespace infernix::ops {
namespace {

// Four adjacent lanes own a group. Each lane reads 16 bytes and writes eight. The row grid may
// exceed 65535 (the vocabulary head), so put rows on x. No dependency on other tiles or streams.
constexpr int kThreads = 128;
constexpr int kGroups  = kThreads / 4;

__device__ __forceinline__ unsigned unpack(uint4 words, float (&x)[8]) {
    const unsigned pairs[] = {words.x, words.y, words.z, words.w};
    unsigned largest       = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const unsigned lo = pairs[j] << 16;
        const unsigned hi = pairs[j] & 0xffff0000U;
        x[2 * j]          = __uint_as_float(lo);
        x[2 * j + 1]      = __uint_as_float(hi);
        // Compare magnitudes as integers so even BF16 subnormals and NaNs participate.
        largest = max(largest, max(lo & 0x7fffffffU, hi & 0x7fffffffU));
    }
    return largest;
}

__global__ void __launch_bounds__(kThreads)
    canonical_q8(const uint4* __restrict__ source, int groups, int padded,
                 uint2* __restrict__ codes, unsigned short* __restrict__ scales, unsigned* error) {
    const int g = blockIdx.y * kGroups + threadIdx.x / 4;
    if (g >= padded) { return; }
    const int lane  = threadIdx.x % 4;
    const auto dest = static_cast<std::size_t>(blockIdx.x) * padded + g;
    if (g >= groups) {
        codes[4 * dest + lane] = make_uint2(0, 0);
        if (!lane) { scales[dest] = 0; }
        return;
    }
    float x[8];
    const auto src      = static_cast<std::size_t>(blockIdx.x) * groups + g;
    unsigned bits       = unpack(source[4 * src + lane], x);
    const unsigned mask = 15U << (threadIdx.x & 28);
    bits                = max(bits, __shfl_xor_sync(mask, bits, 1, 4));
    bits                = max(bits, __shfl_xor_sync(mask, bits, 2, 4));

    // Correctly rounded FP32 division gives the converter's binary64 -> binary32 result
    // for these operands. Do not replace either division by an approximate reciprocal.
    const float raw     = __fdiv_rn(__uint_as_float(bits), 127.0F);
    unsigned short word = __half_as_ushort(__float2half_rn(raw));
    if (bits && !word) { word = 1; }
    if (word >= 0x7c00U) {
        if (!lane) { atomicExch(error, 1U); }
        return;
    }
    if (!lane) { scales[dest] = word; }
    const float inverse = word ? __frcp_rn(__half2float(__ushort_as_half(word))) : 0.0F;
    unsigned packed[2]  = {};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int q = __float2int_rn(__fmul_rn(x[i], inverse));
        packed[i / 4] |= (static_cast<unsigned>(max(-127, min(127, q))) & 255U) << (8 * (i % 4));
    }
    codes[4 * dest + lane] = make_uint2(packed[0], packed[1]);
}

__global__ void __launch_bounds__(kThreads)
    stored_mxfp8(const uint4* __restrict__ source, const unsigned short* __restrict__ stored,
                 int groups, uint2* __restrict__ codes, unsigned char* __restrict__ scales,
                 unsigned* error) {
    const int g = blockIdx.y * kGroups + threadIdx.x / 4;
    if (g >= groups) { return; }
    const auto row      = static_cast<std::size_t>(blockIdx.x);
    const auto group    = row * groups + g;
    const auto index    = 4 * group + threadIdx.x % 4;
    const unsigned word = stored[group];
    const unsigned e    = word >> 7;
    float x[8];
    const unsigned largest = unpack(source[index], x);
    if ((word & 127U) || e < 3 || e > 246 || largest >= 0x7f800000U) {
        atomicExch(error, 1U);
        return;
    }
    if (threadIdx.x % 4 == 0) {
        scales[(row / 16 * groups + g) * 16 + row % 16] = static_cast<unsigned char>(e);
    }
    const float inverse = __uint_as_float((254U - e) << 23);
    unsigned packed[2]  = {};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 pair =
            make_float2(__fmul_rn(x[2 * i], inverse), __fmul_rn(x[2 * i + 1], inverse));
        const unsigned bytes = __nv_cvt_float2_to_fp8x2(pair, __NV_SATFINITE, __NV_E4M3);
        packed[i / 2] |= bytes << (16 * (i % 2));
    }
    codes[index] = make_uint2(packed[0], packed[1]);
}

bool aligned(const void* ptr, unsigned bytes) {
    return ptr && reinterpret_cast<std::uintptr_t>(ptr) % bytes == 0;
}

dim3 grid(const void* source, int n, int k, const void* codes, unsigned* error) {
    if (!aligned(source, 16) || !aligned(codes, 16) || !aligned(error, 4) || n <= 0 || k <= 0 ||
        k % 32 || k > 65535 * kGroups * 32) {
        throw std::invalid_argument(
            "weight tile: expected BF16 [n,k], k a multiple of 32 and aligned planes");
    }
    return dim3(n, 1 + (k / 32 - 1) / kGroups);
}

void check_launch(const char* op) {
    if (const auto status = cudaGetLastError(); status != cudaSuccess) {
        throw std::runtime_error(std::string(op) + ": " + cudaGetErrorString(status));
    }
}

} // namespace

void q8_g32_canonical_v1(const std::uint16_t* source, int n, int k, std::int8_t* codes,
                         std::uint16_t* scales, std::uint32_t* error, cudaStream_t stream) {
    if (!aligned(scales, 2)) {
        throw std::invalid_argument("q8_g32_canonical_v1: invalid scale plane");
    }
    const auto blocks = grid(source, n, k, codes, error);
    const int groups  = k / 32;
    canonical_q8<<<blocks, kThreads, 0, stream>>>(reinterpret_cast<const uint4*>(source), groups,
                                                  (groups + 3) & ~3,
                                                  reinterpret_cast<uint2*>(codes), scales, error);
    check_launch("q8_g32_canonical_v1");
}

void mxfp8_stored_v1(const std::uint16_t* source, const std::uint16_t* stored, int n, int k,
                     std::uint8_t* codes, std::uint8_t* scales, std::uint32_t* error,
                     cudaStream_t stream) {
    if (!aligned(stored, 2) || !scales || n % 16) {
        throw std::invalid_argument("mxfp8_stored_v1: invalid scale planes or partial 16-row tile");
    }
    const auto blocks = grid(source, n, k, codes, error);
    stored_mxfp8<<<blocks, kThreads, 0, stream>>>(reinterpret_cast<const uint4*>(source), stored,
                                                  k / 32, reinterpret_cast<uint2*>(codes), scales,
                                                  error);
    check_launch("mxfp8_stored_v1");
}

} // namespace infernix::ops
