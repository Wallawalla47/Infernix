#pragma once

#include <cuda_bf16.h>

namespace infernix::ops {

// cap tanh(multiplier x / cap) in FP32; `bf16`: of x rounded to BF16 first.
__device__ __forceinline__ float softcapped(float x, float multiplier, float cap, bool bf16) {
    if (bf16) { x = __bfloat162float(__float2bfloat16_rn(x)); }
    return cap * tanhf(x * multiplier / cap);
}

} // namespace infernix::ops
