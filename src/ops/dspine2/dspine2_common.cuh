#pragma once

// Shared device helpers of the DSpine2 Ops (include/infernix/ops/dspine2.h).

#include "core/device.h"
#include "core/pdl.cuh"
#include "core/tensor.h"
#include "infernix/ops/dspine2.h"
#include "ops/common/warp.cuh"
#include "ops/linear/bf16_p12/bf16_p12_kernels.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

namespace infernix::ops::dspine2_detail {

using bf16 = __nv_bfloat16;

__device__ __forceinline__ float ld(const bf16* p) { return __bfloat162float(*p); }
__device__ __forceinline__ float bfr(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ bf16 to_bf(float x) { return __float2bfloat16_rn(x); }
__device__ __forceinline__ float silu(float x) { return x / (1.0F + expf(-x)); }
__device__ __forceinline__ float sigmoid(float x) { return 1.0F / (1.0F + expf(-x)); }

// The sum of `x` over the block (Threads a multiple of 32, at most 1024); every thread gets it.
template <int Threads>
__device__ __forceinline__ float block_sum(float x, float* shared) {
    static_assert(Threads % 32 == 0 && Threads <= 1024);
    constexpr int Warps = Threads / 32;
    x                   = warp_sum(x);
    const int warp = static_cast<int>(threadIdx.x) / 32, lane = static_cast<int>(threadIdx.x) % 32;
    __syncthreads();
    if (lane == 0) shared[warp] = x;
    __syncthreads();
    float total = 0.0F;
#pragma unroll
    for (int w = 0; w < Warps; ++w) total += shared[w];
    return total;
}

template <int Threads>
__device__ __forceinline__ float block_max(float x, float* shared) {
    constexpr int Warps = Threads / 32;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) x = fmaxf(x, __shfl_xor_sync(kFullWarpMask, x, offset));
    const int warp = static_cast<int>(threadIdx.x) / 32, lane = static_cast<int>(threadIdx.x) % 32;
    __syncthreads();
    if (lane == 0) shared[warp] = x;
    __syncthreads();
    float m = -CUDART_INF_F;
#pragma unroll
    for (int w = 0; w < Warps; ++w) m = fmaxf(m, shared[w]);
    return m;
}

// Values 8 c .. 8 c + 7 of a table row (DSpine2TableRows) in FP32: one 16-byte BF16 load, one 8-byte Q8 word and its
// group's scale, or one bf16_p12 chunk decoded to its BF16 words.
__device__ __forceinline__ void table_chunk(const DSpine2TableRows& t, int row, int c, float (&v)[8]) {
    const std::int64_t r = row;
    if (t.format == DSpine2RowFormat::Q8) {
        const uint2 codes = reinterpret_cast<const uint2*>(static_cast<const std::int8_t*>(t.values) + r * t.row_pad)[c];
        const float scale = __half2float(static_cast<const __half*>(t.scales)[r * (t.row_pad / 32) + c / 4]);
        const auto* q     = reinterpret_cast<const std::int8_t*>(&codes);
#pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = static_cast<float>(q[k]) * scale;
        return;
    }
    uint4 w;
    if (t.format == DSpine2RowFormat::P12) {
        const std::int64_t at = r * (t.row_pad / 8) + c;
        const detail::P12Row state = detail::p12_row(static_cast<const unsigned*>(t.scales), r);
        w = detail::p12_decode_chunk(static_cast<const uint2*>(t.values)[at], static_cast<const unsigned*>(t.nibbles)[at],
                                     state, c, static_cast<const unsigned*>(t.escapes));
    } else {
        w = reinterpret_cast<const uint4*>(static_cast<const bf16*>(t.values) + r * t.row_pad)[c];
    }
    const auto* e = reinterpret_cast<const bf16*>(&w);
#pragma unroll
    for (int k = 0; k < 8; ++k) v[k] = __bfloat162float(e[k]);
}

// Eight BF16 values from a 16-byte aligned address, in FP32.
__device__ __forceinline__ void ld8(const bf16* p, float (&v)[8]) {
    const uint4 w = *reinterpret_cast<const uint4*>(p);
    const auto* e = reinterpret_cast<const bf16*>(&w);
#pragma unroll
    for (int k = 0; k < 8; ++k) v[k] = __bfloat162float(e[k]);
}

// Eight values rounded to BF16, stored at a 16-byte aligned address.
__device__ __forceinline__ void st8(bf16* p, const float (&v)[8]) {
    uint4 w;
    auto* e = reinterpret_cast<bf16*>(&w);
#pragma unroll
    for (int k = 0; k < 8; ++k) e[k] = __float2bfloat16_rn(v[k]);
    *reinterpret_cast<uint4*>(p) = w;
}

} // namespace infernix::ops::dspine2_detail

namespace infernix::ops::dspine2_host {

[[noreturn]] inline void fail(const char* op, const std::string& message) {
    throw std::invalid_argument(std::string(op) + ": " + message);
}

inline void need(bool condition, const char* op, const char* message) {
    if (!condition) fail(op, message);
}

inline bool is(const Tensor& t, DType dtype, std::int64_t elements) {
    return t.data != nullptr && t.dtype == dtype && t.numel() == elements && t.is_contiguous();
}

// Every DSpine2 Op kernel calls pdl::enter() before anything but its fixed weights, so in a CUDA Graph each is launched
// as a programmatic dependent of the kernel before it. An input another kernel writes carries no const __restrict__:
// the compiler may issue such a load before the wait.
template <class... Params, class... Args>
void launch(void (*kernel)(Params...), dim3 grid, dim3 block, std::size_t shared, cudaStream_t stream, Args&&... args) {
    CUDA_CHECK(pdl::launch_consumer({grid, block, shared, stream}, kernel, std::forward<Args>(args)...));
}

inline std::int32_t lanes_of(const Tensor& frontiers, const char* op) {
    const auto lanes = static_cast<std::int32_t>(frontiers.numel());
    need(frontiers.dtype == DType::I32 && frontiers.data != nullptr && lanes >= 1 && lanes <= 8, op,
         "frontiers must be I32 [B], B in 1..8");
    return lanes;
}

} // namespace infernix::ops::dspine2_host
