#pragma once

// Shared device helpers of the DSpine2 Ops (include/infernix/ops/dspine2.h).

#include "core/device.h"
#include "core/tensor.h"
#include "infernix/ops/dspine2.h"
#include "ops/common/warp.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <cstdint>
#include <stdexcept>
#include <string>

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

// A table row's value d (DSpine2TableRows).
__device__ __forceinline__ float table_value(const DSpine2TableRows& t, int row, int d) {
    if (!t.q8) return __bfloat162float(static_cast<const bf16*>(t.values)[static_cast<std::int64_t>(row) * t.row_pad + d]);
    const auto* codes  = static_cast<const std::int8_t*>(t.values);
    const auto* scales = static_cast<const __half*>(t.scales);
    const float scale  = __half2float(scales[static_cast<std::int64_t>(row) * (t.row_pad / 32) + d / 32]);
    return static_cast<float>(codes[static_cast<std::int64_t>(row) * t.row_pad + d]) * scale;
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

inline std::int32_t lanes_of(const Tensor& frontiers, const char* op) {
    const auto lanes = static_cast<std::int32_t>(frontiers.numel());
    need(frontiers.dtype == DType::I32 && frontiers.data != nullptr && lanes >= 1 && lanes <= 8, op,
         "frontiers must be I32 [B], B in 1..8");
    return lanes;
}

} // namespace infernix::ops::dspine2_host
