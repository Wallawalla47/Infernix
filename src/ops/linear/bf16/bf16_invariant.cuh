#pragma once

#include "ops/linear/bf16/bf16_skinny.cuh"
#include "ops/linear/bf16/bf16_shapes.h"

namespace infernix::ops::detail {

// Reduce 32 independent dot products in the skinny kernel's XOR
// order. Each step retains the half of the outputs owned by this
// half-warp and trades the other half with the partner lane.
template <int Count>
__device__ __forceinline__ float scatter_bf16_dots(const float (&values)[Count], int lane) {
    if constexpr (Count == 1) {
        return values[0];
    } else {
        constexpr int half = Count / 2;
        const bool high = (lane & half) != 0;
        float next[half];
#pragma unroll
        for (int i = 0; i < half; ++i) {
            const float local = high ? values[i + half] : values[i];
            const float other = high ? values[i] : values[i + half];
            next[i] = local + __shfl_xor_sync(0xffffffffU, other, half);
        }
        return scatter_bf16_dots(next, lane);
    }
}

// Each warp accumulates the same eight-element chunks as a one-column
// call. Adjacent blocks can visit a strip of columns of the same rows
// before proceeding to the next rows. The caller handles a short tail.
template <int Tokens, int Rows, int Warps, int Strip, bool Scatter>
__global__ void __launch_bounds__(Warps * 32)
bf16_prompt_grid(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                 __nv_bfloat16* __restrict__ out, int n, int k, int groups) {
    static_assert(32 % Rows == 0 && (Tokens * Rows) % 32 == 0);
    const int lane = threadIdx.x % 32;
    const int first = (blockIdx.x / Strip * Warps + threadIdx.x / 32) * Rows;
    const int t0 = blockIdx.y * Strip + blockIdx.x % Strip;
    if (first >= n || t0 >= groups) { return; }
    const auto column = static_cast<std::int64_t>(t0) * Tokens;
    x += column * k;
    out += column * n;
    float sums[Rows][Tokens]{};
    for (int chunk = lane; chunk < k / 8; chunk += 32) {
        uint4 weight[Rows];
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const auto row = static_cast<std::int64_t>(min(first + r, n - 1));
            weight[r] = __ldg(reinterpret_cast<const uint4*>(w + row * k) + chunk);
        }
        skinny_accumulate<Tokens, Rows>(x, k, chunk, weight, sums);
    }
    if constexpr (Scatter) {
#pragma unroll
        for (int base = 0; base < Tokens * Rows; base += 32) {
            float values[32];
#pragma unroll
            for (int j = 0; j < 32; ++j) { values[j] = sums[j % Rows][(base + j) / Rows]; }
            const float v = scatter_bf16_dots(values, lane);
            const int row = first + lane % Rows;
            if (row < n) { out[std::int64_t((base + lane) / Rows) * n + row] = __float2bfloat16_rn(v); }
        }
    } else {
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                float v = sums[r][t];
#pragma unroll
                for (int bit = 16; bit; bit >>= 1) { v += __shfl_xor_sync(0xffffffffU, v, bit); }
                if (lane == 0 && first + r < n) {
                    out[std::int64_t(t) * n + first + r] = __float2bfloat16_rn(v);
                }
            }
        }
    }
}

template <int Tokens, int Rows, int Warps, int Strip, bool Scatter>
void launch_bf16_prompt_grid(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    constexpr int block_rows = Rows * Warps;
    const int groups = x.ne[1] / Tokens;
    if (groups) {
        const dim3 grid(((w.n + block_rows - 1) / block_rows) * Strip, (groups + Strip - 1) / Strip);
        bf16_prompt_grid<Tokens, Rows, Warps, Strip, Scatter><<<grid, 32 * Warps, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data), static_cast<const __nv_bfloat16*>(w.qdata),
            static_cast<__nv_bfloat16*>(out.data), w.n, w.k, groups);
        CUDA_CHECK(cudaGetLastError());
    }
    const int tail = x.ne[1] % Tokens;
    if (tail) {
        auto y = out.slice(1, groups * Tokens, tail);
        bf16_column_invariant_launch()(x.slice(1, groups * Tokens, tail), w, y, stream);
    }
}

} // namespace infernix::ops::detail
