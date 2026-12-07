#pragma once

// infernix::ops - silu_mul's arithmetic on a BF16 pair (FP32 exact SiLU, one rounding), shared by its kernels
// (ops/kernel/silu_and_mul.cuh) and the producer that encodes its result for a Q8 projection
// (ops/linear/q8/q8_dual_int8_encoded.cu).

#include "ops/common/math.cuh"

#include <cuda_bf16.h>

namespace infernix::ops {

__device__ __forceinline__ __nv_bfloat162 silu_mul_pair(__nv_bfloat162 g, __nv_bfloat162 u) {
    const float r0 = silu(__low2float(g)) * __low2float(u);
    const float r1 = silu(__high2float(g)) * __high2float(u);
    return __floats2bfloat162_rn(r0, r1);
}

} // namespace infernix::ops
