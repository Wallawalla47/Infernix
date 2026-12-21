#pragma once

#include <cuda_bf16.h>

#include <cstdint>

namespace infernix::ops {

struct alignas(8) Bf16x4 {
    __nv_bfloat162 lo;
    __nv_bfloat162 hi;
};

__global__ void cast_fp32_to_bf16_x4_kernel(const float4* source, Bf16x4* destination,
                                            std::int64_t vectors) {
    const std::int64_t start  = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = start; i < vectors; i += stride) {
        const float4 value = source[i];
        destination[i]     = {__floats2bfloat162_rn(value.x, value.y),
                              __floats2bfloat162_rn(value.z, value.w)};
    }
}

__global__ void cast_fp32_to_bf16_x2_kernel(const float2* source, __nv_bfloat162* destination,
                                            std::int64_t pairs) {
    const std::int64_t start  = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = start; i < pairs; i += stride) {
        const float2 value = source[i];
        destination[i]     = __floats2bfloat162_rn(value.x, value.y);
    }
}

__global__ void cast_fp32_to_bf16_scalar_kernel(const float* source, __nv_bfloat16* destination,
                                                std::int64_t count) {
    const std::int64_t start  = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = start; i < count; i += stride) {
        destination[i] = __float2bfloat16_rn(source[i]);
    }
}

template<bool Vector>
__global__ void widen_bf16_kernel(const std::uint16_t* __restrict__ source,
                                   std::uint32_t* __restrict__ out, std::int64_t count) {
    const auto stride = std::int64_t(gridDim.x) * blockDim.x;
    for (auto i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += stride) {
        if constexpr (Vector) {
            const auto bits = reinterpret_cast<const uint2*>(source)[i];
            reinterpret_cast<uint4*>(out)[i] =
                make_uint4(bits.x << 16, bits.x & 0xffff0000U, bits.y << 16, bits.y & 0xffff0000U);
        } else {
            out[i] = std::uint32_t(source[i]) << 16;
        }
    }
}

template<bool Vector>
__global__ void round_bf16_kernel(float* data, std::int64_t count) {
    const auto stride = std::int64_t(gridDim.x) * blockDim.x;
    for (auto i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += stride) {
        if constexpr (Vector) {
            auto& v = reinterpret_cast<float4*>(data)[i];
            const float2 lo = __bfloat1622float2(__floats2bfloat162_rn(v.x, v.y));
            const float2 hi = __bfloat1622float2(__floats2bfloat162_rn(v.z, v.w));
            v = make_float4(lo.x, lo.y, hi.x, hi.y);
        } else {
            data[i] = __bfloat162float(__float2bfloat16_rn(data[i]));
        }
    }
}

} // namespace infernix::ops
