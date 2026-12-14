#pragma once

#include "ops/common/dflash_rope_table.h"
#include "ops/common/rope_angle.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace infernix::ops {

// theta=1e7 inverse frequencies 1e7^(-j/64), correctly rounded: the D128 rotation's pair j, and the R64 text
// rotation's pair i at j = 2i. Global memory read through the read-only path (__ldg): a warp's lanes read distinct
// words, which a constant-bank read would serialize.
static __device__ const double kDflashRopeInvFrequency[64] = {INFERNIX_DFLASH_ROPE_1E7_INV_FREQUENCY};

__device__ __forceinline__ void dflash_rope_sincos(const std::int32_t* positions, int token,
                                                   int pair, float* sine, float* cosine) {
    reduced_sincos(static_cast<double>(positions[token]) * __ldg(&kDflashRopeInvFrequency[pair]), sine, cosine);
}

} // namespace infernix::ops
