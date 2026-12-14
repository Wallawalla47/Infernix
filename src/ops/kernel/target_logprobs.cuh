#pragma once

// Implements: include/infernix/ops/target_logprobs.h
// Match: contiguous BF16 or FP32 [physical_rows,C], I32 [T,C], and FP32 [T,C].
// Algorithm assumptions: one 256-thread CTA performs a single-pass online logsumexp per column.

#include "ops/common/warp.cuh"

#include <cuda_bf16.h>
#include <math_constants.h>

#include <cstdint>

namespace infernix::ops {

inline constexpr int kTargetLogprobsBlock = 256;

template <int BlockSize>
__device__ __forceinline__ float target_logprobs_block_max(float value) {
    static_assert(BlockSize >= kWarpSize && BlockSize <= 1024);
    static_assert((BlockSize & (BlockSize - 1)) == 0);
    constexpr int kWarps = BlockSize / kWarpSize;
    __shared__ float warp_maxima[kWarps];
    __shared__ float result;

    const int lane = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
    const int warp = static_cast<int>(threadIdx.x) / kWarpSize;
    value          = warp_max(value);
    if (lane == 0) { warp_maxima[warp] = value; }
    __syncthreads();

    if (warp == 0) {
        value = lane < kWarps ? warp_maxima[lane] : -CUDART_INF_F;
        value = warp_max(value);
        if (lane == 0) { result = value; }
    }
    __syncthreads();
    return result;
}

// A column's maximum valid logit M and log(sum(exp(logit - M))), returned to every thread.
struct TargetLogprobsColumn {
    float maximum;
    float log_sum;
};

// A logit as FP32 (exact for both storage types).
__device__ __forceinline__ float logprob_logit(__nv_bfloat16 value) { return __bfloat162float(value); }
__device__ __forceinline__ float logprob_logit(float value) { return value; }

// log_sum is log1p(tail), tail the sum of exp(logit - M) over the column without one occurrence of M (RX-109,
// 2026-12-14). Each thread keeps its own maximum m out of its sum (a larger value moves the old unit into the tail,
// (1 + tail) exp(m_old - m), a tie adds a whole 1); the block then adds every thread's (1 + tail) exp(m - M) but only
// the tail of the first thread holding M. The sum used to hold the winner's unit: the other weights, each below half an
// ulp of one, vanished one by one, and a near-certain token reported log-probability 0 (-2.3e-8 with every other logit
// 30 below it) or lost 3 % of a -3.4e-6.
template <int BlockSize, class Logit>
__device__ __forceinline__ TargetLogprobsColumn
target_logprobs_column(const Logit* values, std::int32_t valid_rows) {
    float local_max  = -CUDART_INF_F;
    float local_tail = 0.0f;
    // Branch-free (selects, one exponential a row): a larger value scales the tail and the old unit by
    // e = exp(old - new) (0 for the thread's first value), a tie adds a whole 1 (also for -inf ties, whose difference
    // is NaN), any other value adds e = exp(value - max), NaN for a NaN logit as the sum's other terms. Branches here
    // cost ~16 us more than the old sum over a 248K-row column (one CTA a column, 8 warps an SM; batch 8c).
    const auto add = [&](float value) {
        const bool up  = value > local_max;
        const float e  = expf(up ? local_max - value : value - local_max);
        local_tail     = up ? fmaf(local_tail, e, e) : local_tail + (value == local_max ? 1.0f : e);
        local_max      = up ? value : local_max;
    };
    // The loads of kLoads rows go out before their (data-dependent) updates: with the update's branch between them the
    // compiler issued each load after the previous row's update, ~110 us more over a 248K-row column (batch 8b).
    // The same rows in the same order as one row at a time.
    constexpr int kLoads = 8;
    std::int32_t row = static_cast<std::int32_t>(threadIdx.x);
    for (; row + (kLoads - 1) * BlockSize < valid_rows; row += kLoads * BlockSize) {
        float batch[kLoads];
#pragma unroll
        for (int j = 0; j < kLoads; ++j) { batch[j] = logprob_logit(values[row + j * BlockSize]); }
#pragma unroll
        for (int j = 0; j < kLoads; ++j) { add(batch[j]); }
    }
    for (; row < valid_rows; row += BlockSize) { add(logprob_logit(values[row])); }
    const float maximum = target_logprobs_block_max<BlockSize>(local_max);

    // The first thread (in thread order) holding the maximum keeps its unit out of the sum.
    constexpr int kWarps = BlockSize / kWarpSize;
    __shared__ unsigned holders[kWarps];
    const int lane         = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
    const int warp         = static_cast<int>(threadIdx.x) / kWarpSize;
    const unsigned holding = __ballot_sync(kFullWarpMask, local_max == maximum);
    if (lane == 0) { holders[warp] = holding; }
    __syncthreads();
    int holder = -1;
#pragma unroll
    for (int w = kWarps - 1; w >= 0; --w) {
        const unsigned h = holders[w];
        if (h != 0U) { holder = w * kWarpSize + __ffs(static_cast<int>(h)) - 1; }
    }
    const float scale = expf(local_max - maximum);
    const float local = static_cast<int>(threadIdx.x) == holder ? local_tail * scale
                                                                : fmaf(local_tail, scale, scale);
    __shared__ float warp_sums[kWarps];
    __shared__ float log_sum;
    const float sum = block_reduce_sum<BlockSize>(local, warp_sums);
    if (threadIdx.x == 0) { log_sum = log1pf(sum); }
    __syncthreads();
    return {maximum, log_sum};
}

template <int BlockSize, class Logit>
__launch_bounds__(BlockSize) __global__
    void target_logprobs_kernel(const Logit* logits, const std::int32_t* target_ids,
                                float* output, std::int32_t valid_rows,
                                std::int32_t physical_rows, std::int32_t targets) {
    const std::int32_t column = static_cast<std::int32_t>(blockIdx.x);
    const Logit* values       = logits + static_cast<std::int64_t>(column) * physical_rows;
    const TargetLogprobsColumn lse = target_logprobs_column<BlockSize>(values, valid_rows);
    for (std::int32_t target = static_cast<std::int32_t>(threadIdx.x); target < targets;
         target += BlockSize) {
        const std::int64_t index = static_cast<std::int64_t>(column) * targets + target;
        output[index] = logprob_logit(values[target_ids[index]]) - lse.maximum - lse.log_sum;
    }
}

} // namespace infernix::ops
