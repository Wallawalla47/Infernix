#pragma once

// Where nvfp4_f16.h's columns keep their values, for the kernels that write them.

#include "ops/linear/nvfp4/nvfp4_f16.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace infernix::ops::detail {

inline constexpr int kNvfp4F16Chunk = 128;

// The place of value k of column t, in values. Within a chunk of 128 lane j = k / 32 of a warp multiplies k16 step q = k / 4 % 8 with the values of half
// h = k / 2 % 2: 16-byte part 2q + h holds pair k % 2 of the four lanes. Its low three bits are swizzled by the column, so that the eight columns of an
// ldmatrix read eight different bank groups. Values 2i and 2i + 1 are neighbours.
__host__ __device__ constexpr std::int64_t nvfp4_f16_place(int k, int t, int stride) {
    return (static_cast<std::int64_t>(k >> 7) * stride + t) * kNvfp4F16Chunk + ((k >> 1 & 15) ^ (t & 7)) * 8 + 2 * (k >> 5 & 3) + (k & 1);
}
static_assert(nvfp4_f16_place(4, 0, 16) == 16 && nvfp4_f16_place(2, 0, 16) == 8 && nvfp4_f16_place(32, 0, 16) == 2 &&
              nvfp4_f16_place(129, 1, 16) == 17 * 128 + 9);

// An infinity or a NaN stays one.
__device__ __forceinline__ __half nvfp4_f16_value(float v, float unit) {
    const float x = v * unit;
    return __float2half_rn(fabsf(x) > kNvfp4F16Bound && fabsf(x) <= 3.4028234663852886e38F ? copysignf(kNvfp4F16Bound, x) : x);
}

// Values k (even) and k + 1 of column t.
__device__ __forceinline__ void store_nvfp4_f16_pair(const Nvfp4F16Columns& to, int k, int t, float low, float high) {
    *reinterpret_cast<__half2*>(to.x + nvfp4_f16_place(k, t, to.stride)) = __halves2half2(nvfp4_f16_value(low, to.unit), nvfp4_f16_value(high, to.unit));
}

} // namespace infernix::ops::detail
