#pragma once

#include "ops/common/warp.cuh"

#include <cuda_fp8.h>

namespace infernix::ops::detail::fp8_group {

struct Values {
    float x[4];
};

__device__ __forceinline__ Values load_four(uint2 v) {
    return {{__uint_as_float(v.x << 16), __uint_as_float(v.x & 0xffff0000U),
             __uint_as_float(v.y << 16), __uint_as_float(v.y & 0xffff0000U)}};
}

// One warp per independently scaled row. BF16 values have only seven fraction bits.
// 448 = 1.75 * 2^8. The scale exponent advances exactly above fraction 96/128.
// For any nonzero subnormal quotient the reference's upward exponent rounding
// gives the smallest normal scale. Integer comparison also preserves tiny maxima.
__device__ __forceinline__ float encode(const Values& v, unsigned* dest, int min_exponent = 0) {
    unsigned peak = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) { peak = max(peak, (__float_as_uint(v.x[i]) >> 16) & 0x7fffU); }
    peak                   = __reduce_max_sync(kFullWarpMask, peak);
    const int exponent     = max(1, static_cast<int>(peak >> 7) - 8 + ((peak & 127U) > 96U));
    const int e            = max(min_exponent, peak ? exponent : 0);
    const float reciprocal = e ? __uint_as_float((254U - e) << 23) : 0.0F;
    unsigned packed        = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float2 pair =
            make_float2(__fmul_rn(v.x[2 * i], reciprocal), __fmul_rn(v.x[2 * i + 1], reciprocal));
        const unsigned codes = __nv_cvt_float2_to_fp8x2(pair, __NV_SATFINITE, __NV_E4M3);
        packed |= codes << (16 * i);
    }
    dest[threadIdx.x % kWarpSize] = packed;
    return __uint_as_float(static_cast<unsigned>(e) << 23);
}

} // namespace infernix::ops::detail::fp8_group
