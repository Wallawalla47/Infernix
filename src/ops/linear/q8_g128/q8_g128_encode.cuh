#pragma once

// The fixed-point inputs of infernix/ops/q8_g128.h, for the kernels that compute the values and for the encoder alone.

#include "infernix/ops/q8_g128.h"

#include "ops/common/memory.cuh"

#include <cuda_bf16.h>

#include <cstddef>
#include <cstdint>

namespace infernix::ops::detail {

inline constexpr int kQ8G128Group = 128;

// Group `group` of column `column`, K values wide, by a whole warp: lane l holds its values 4 l .. 4 l + 3 as BF16 bits.
template <int Limbs>
__device__ __forceinline__ void q8_g128_encode_group(uint2 values, int column, int group, int k, const Q8G128Planes& planes) {
    static_assert(Limbs == 1 || Limbs == 2);
    const int lane        = static_cast<int>(threadIdx.x) & 31;
    const unsigned word[] = {values.x, values.y};
    unsigned largest      = 0; // magnitude bits, which order as the values do
#pragma unroll
    for (int i = 0; i < 4; ++i) { largest = max(largest, (word[i / 2] >> (16 * (i % 2))) & 0x7FFFU); }
#pragma unroll
    for (int stride = 16; stride > 0; stride /= 2) { largest = max(largest, __shfl_xor_sync(0xFFFFFFFFU, largest, stride)); }
    const bool finite = largest < 0x7F80U;
    float to_grid, scale;
    if constexpr (Limbs == 2) {
        const int exponent = !finite || largest == 0 ? 0 : max(-94, static_cast<int>(largest >> 7) - 126);
        to_grid            = __int_as_float((127 + 15 - exponent) << 23);
        scale              = __int_as_float((127 - 15 + exponent) << 23);
    } else {
        const float peak = fmaxf(__int_as_float(static_cast<int>(largest << 16)), 0x1p-94F);
        to_grid          = __fdiv_rn(127.F, peak);
        scale            = __fdiv_rn(peak, 127.F);
    }
    unsigned high = 0, low = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float x = __int_as_float(static_cast<int>(((word[i / 2] >> (16 * (i % 2))) & 0xFFFFU) << 16));
        const int v   = finite ? __float2int_rn(__fmul_rn(x, to_grid)) : 0; // within 32,640, or of 8 bits within 127
        if constexpr (Limbs == 2) {
            high |= (static_cast<unsigned>(v >> 8) & 0xFFU) << (8 * i);
            low |= (static_cast<unsigned>(v) & 0xFFU) << (8 * i);
        } else {
            high |= (static_cast<unsigned>(v) & 0xFFU) << (8 * i);
        }
    }
    const std::size_t at = static_cast<std::size_t>(column) * k + group * kQ8G128Group + lane * 4;
    *reinterpret_cast<unsigned*>(planes.high + at) = high;
    if constexpr (Limbs == 2) { *reinterpret_cast<unsigned*>(planes.low + at) = low; }
    if (lane == 0) {
        planes.scales[static_cast<std::size_t>(group) * planes.stride + column] = finite ? scale : __int_as_float(0x7FC00000);
    }
}

} // namespace infernix::ops::detail
