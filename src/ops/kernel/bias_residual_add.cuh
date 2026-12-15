#pragma once

// Implements: include/infernix/ops/bias_residual_add.h
// Match: contiguous BF16 [D,C]. Every route computes x = bf16(x + bf16(y + bias)) per element, the
// same two roundings (and the same operand order) as add_bias then residual_add. A row width that is
// a multiple of 8 with 16-byte aligned storage streams the whole tensor as 16-byte packs; other even
// widths use a BF16x2 stream, and scalar indexing covers odd or unaligned storage.

#include "ops/common/bf16_vector.cuh"
#include "ops/common/memory.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace infernix::ops {

inline constexpr int kBiasResidualAddPairsPerThread = 4;

// t = bf16(y + bias) as add_bias_pair, then bf16(x + t) as residual_add_pair.
__device__ __forceinline__ __nv_bfloat162 bias_residual_add_pair(__nv_bfloat162 y, __nv_bfloat162 bias,
                                                                 __nv_bfloat162 x) {
    const __nv_bfloat162 t =
        __floats2bfloat162_rn(__low2float(y) + __low2float(bias), __high2float(y) + __high2float(bias));
    return __floats2bfloat162_rn(__low2float(x) + __low2float(t), __high2float(x) + __high2float(t));
}

// total = D * C / 8 packs, fewer than 2^32; packs = D / 8 per row. Each thread handles PerThread packs
// a block-width apart, so a block's accesses stay contiguous.
template <int Block, int PerThread>
__launch_bounds__(Block) __global__
    void bias_residual_add_bf16x8_kernel(const Bf16x8Pack* y, const Bf16x8Pack* bias, Bf16x8Pack* x,
                                         std::uint32_t packs, std::uint32_t total) {
    const std::uint32_t base = blockIdx.x * static_cast<std::uint32_t>(Block * PerThread) + threadIdx.x;
#pragma unroll
    for (int item = 0; item < PerThread; ++item) {
        const std::uint32_t index = base + static_cast<std::uint32_t>(item * Block);
        if (index >= total) { return; }
        const Bf16x8Pack bv = load_vec<Bf16x8Pack>(bias + index % packs);
        const Bf16x8Pack yv = load_vec<Bf16x8Pack>(y + index);
        Bf16x8Pack value    = load_vec<Bf16x8Pack>(x + index);
#pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            value.pair[pair] = bias_residual_add_pair(yv.pair[pair], bv.pair[pair], value.pair[pair]);
        }
        store_vec(x + index, value);
    }
}

template <int Block>
__launch_bounds__(Block) __global__
    void bias_residual_add_bf16x2_kernel(const __nv_bfloat162* y, const __nv_bfloat162* bias,
                                         __nv_bfloat162* x, std::int32_t pairs, std::int32_t rows) {
    const std::int32_t first =
        (static_cast<std::int32_t>(blockIdx.x) * Block + static_cast<std::int32_t>(threadIdx.x)) *
        kBiasResidualAddPairsPerThread;
    for (std::int32_t row = static_cast<std::int32_t>(blockIdx.y); row < rows;
         row += static_cast<std::int32_t>(gridDim.y)) {
        const std::int64_t base = static_cast<std::int64_t>(row) * pairs;
#pragma unroll
        for (int item = 0; item < kBiasResidualAddPairsPerThread; ++item) {
            const std::int32_t pair = first + item;
            if (pair < pairs) {
                x[base + pair] = bias_residual_add_pair(y[base + pair], bias[pair], x[base + pair]);
            }
        }
    }
}

inline __global__ void bias_residual_add_kernel(const __nv_bfloat16* y, const __nv_bfloat16* bias,
                                         __nv_bfloat16* x, std::int32_t d, std::int64_t n) {
    const std::int64_t start  = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = start; i < n; i += stride) {
        const __nv_bfloat16 t = __float2bfloat16_rn(__bfloat162float(y[i]) + __bfloat162float(bias[i % d]));
        x[i]                  = __float2bfloat16_rn(__bfloat162float(x[i]) + __bfloat162float(t));
    }
}

} // namespace infernix::ops
