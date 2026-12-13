#pragma once

#include "core/pdl.cuh"
#include "ops/softmax_attention/dense/causal_cache/bf16/tile_io.cuh"
#include "ops/softmax_attention/dense/causal_cache/bf16/split_policy.h"
#include "ops/softmax_attention/dense/causal_cache/bf16/softmax.cuh"
#include "ops/softmax_attention/common/causal_partition.h"

namespace infernix::ops::detail {

// Merge one query/head's split statistics once per CTA. Published scalars are separate
// from the reduction/weight storage, so later writes cannot race another warp's scalar read.
template <class Geometry, class Schedule>
__device__ __forceinline__ float
bf16_kv_merge_statistics(const float* partial_m, const float* partial_l, int q_head, int token,
                         int tokens, int splits, float* weights, float* warp_sums, float* scalars) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const auto index   = causal_stat_index<Geometry>(q_head, token, tid, tokens);
    const float m      = tid < splits ? partial_m[index] : -CUDART_INF_F;
    const float warp_m = warp_max(m);
    if (lane == 0) warp_sums[warp] = warp_m;
    __syncthreads();
    if (warp == 0) {
        const float maximum = warp_max(tid < Schedule::kWarps ? warp_sums[tid] : -CUDART_INF_F);
        if (tid == 0) scalars[0] = maximum;
    }
    __syncthreads();
    const float maximum     = scalars[0];
    const float l           = tid < splits ? partial_l[index] : 0.0f;
    const float weight      = l > 0.0f && maximum > -CUDART_INF_F ? exp2_approx(m - maximum) : 0.0f;
    const float denominator = block_reduce_sum<Schedule::kThreads>(l * weight, warp_sums);
    if (tid == 0) scalars[1] = denominator;
    __syncthreads();
    const float total = scalars[1];
    if (tid < splits) weights[tid] = total > 0.0f ? weight : 0.0f;
    __syncthreads();
    return total;
}

// Gather: the splits with weight are collected first and their loads issued four at a time, the
// same additions in the same order as one pass that skips the empty splits (the shared causal
// merge's gather, 143d118c). It pays where the merge is a latency chain, one or two columns in the
// call (16/2 heads: -2..-6.5 % for append, attention and merge at one or two rows of 1.3K-61K
// keys); a wider call's grid hides the dependent loads and the gather's ballot and barriers cost
// up to 8 % (four or eight rows of eight columns at 1.3K keys), so it keeps the plain pass
// (RTX 5090, 2026-11-06). Both give the same bits.
template <typename Geometry, class Schedule, bool MultiBatch, bool Masked, bool Gather>
__launch_bounds__(Schedule::kThreads, 1) __global__ // 1: see offloaded_sparse_moe/cuda/ggml_expert.cuh
    void bf16_kv_merge_kernel(const float* partial_acc, const float* partial_m,
                              const float* partial_l, const std::int32_t* positions,
                              const std::int32_t* valid_columns, std::int32_t tokens,
                              std::int32_t batch_size, std::int32_t visible_capacity,
                              Bf16KvPartition partition, __nv_bfloat16* out) {
    // Every path, including the masked-column early exit, follows the producer's completion.
    pdl::wait_for_dependencies();
    const int split_count = partition.capacity;
    constexpr int DChunk  = Schedule::kDChunk;
    static_assert(DChunk <= Geometry::kHeadDim);

    const int q_head      = static_cast<int>(blockIdx.x);
    const int d_start     = static_cast<int>(blockIdx.y) * DChunk;
    const int flat_column = static_cast<int>(blockIdx.z);
    int batch             = 0;
    int token             = flat_column;
    if constexpr (MultiBatch) {
        batch = flat_column / tokens;
        token = flat_column - batch * tokens;
    }
    const int tid = threadIdx.x;
    if (q_head >= Geometry::QHeads || token >= tokens) { return; }
    if constexpr (MultiBatch) {
        if (batch >= batch_size) { return; }
    }

    // A proportional launch: the row's partials start at its first slot and it has its own count, both derived
    // as the producer derives them (bf16_kv_proportional_row over the same positions).
    [[maybe_unused]] std::int64_t row_base  = static_cast<std::int64_t>(batch) * split_count;
    [[maybe_unused]] int proportional_count = 0;
    if constexpr (MultiBatch) {
        if (partition.proportional != 0) {
            int base = 0;
            bf16_kv_proportional_row(partition, positions, Masked ? valid_columns : nullptr, tokens, batch_size,
                                     visible_capacity, batch, base, proportional_count);
            row_base = base;
        }
    }
    if constexpr (MultiBatch) { positions += batch * tokens; }
    const int live_columns = Masked ? valid_columns[batch] : tokens;
    int output_column      = token;
    if constexpr (MultiBatch) { output_column += batch * tokens; }
    if constexpr (Masked) {
        const int absolute_column = token;
        if (absolute_column >= live_columns) {
            if (tid < DChunk && d_start + tid < Geometry::kHeadDim)
                out[causal_q_index<Geometry>(q_head, d_start + tid, output_column)] =
                    __float2bfloat16(0.0f);
            return;
        }
    }


    if constexpr (MultiBatch) {
        const std::int64_t partial_acc_row  = row_base * Geometry::kHeadDim * Geometry::QHeads * tokens;
        const std::int64_t partial_stat_row = row_base * Geometry::QHeads * tokens;
        partial_acc += partial_acc_row;
        partial_m += partial_stat_row;
        partial_l += partial_stat_row;
    }

    const int window             = causal_row_window(positions[0], tokens, visible_capacity);
    // A dead row (no slots: positions[0] < 0, or no valid column) has no splits; its layout would divide by zero.
    const int active_split_count =
        MultiBatch && partition.proportional != 0
            ? (proportional_count == 0 ? 0 : Bf16KvProportionalShares::layout(partition, window, proportional_count).splits)
            : partition.live(window).splits;

    __shared__ float weights[Schedule::kThreads], warp_sums[Schedule::kWarps], scalars[2];
    const float head_l = bf16_kv_merge_statistics<Geometry, Schedule>(
        partial_m, partial_l, q_head, token, tokens, active_split_count, weights, warp_sums,
        scalars);
    const int d     = d_start + tid;
    float numerator = 0.0f;
    if constexpr (Gather) {
        __shared__ int live[Schedule::kThreads];
        __shared__ int live_count;
        const bool has   = tid < active_split_count && weights[tid] != 0.0f;
        const unsigned b = __ballot_sync(0xffffffffu, has);
        if ((tid & 31) == 0) warp_sums[tid >> 5] = __int_as_float(__popc(b));
        __syncthreads();
        int before = 0;
        for (int w = 0; w < (tid >> 5); ++w) before += __float_as_int(warp_sums[w]);
        if (has) live[before + __popc(b & ((1u << (tid & 31)) - 1u))] = tid;
        if (tid == Schedule::kThreads - 1) live_count = before + __popc(b);
        __syncthreads();
        if (tid >= DChunk || d >= Geometry::kHeadDim) return;
        const int count = live_count;
        int i           = 0;
        for (; i + 4 <= count; i += 4) {
            float a[4];
#pragma unroll
            for (int k = 0; k < 4; ++k)
                a[k] = partial_acc[causal_partial_index<Geometry>(q_head, d, token, live[i + k], tokens)];
#pragma unroll
            for (int k = 0; k < 4; ++k) numerator += a[k] * weights[live[i + k]];
        }
        for (; i < count; ++i)
            numerator += partial_acc[causal_partial_index<Geometry>(q_head, d, token, live[i], tokens)] *
                         weights[live[i]];
    } else {
        if (tid >= DChunk || d >= Geometry::kHeadDim) return;
        for (int split = 0; split < active_split_count; ++split) {
            if (weights[split] != 0.0f)
                numerator +=
                    partial_acc[causal_partial_index<Geometry>(q_head, d, token, split, tokens)] *
                    weights[split];
        }
    }

    const float value = (head_l > 0.0f) ? numerator / head_l : 0.0f;
    out[causal_q_index<Geometry>(q_head, d, output_column)] = __float2bfloat16(value);
}


// The bf16-prompt-split merge: one CTA of kHeadDim threads per (query head, column) combines the
// tiled kernel's `splits` partials of that row in split order (an empty split has sum 0 and no
// weight); columns past the valid tokens are BF16 zero, as the unsplit kernel writes them.
template <class Geometry, typename Metadata>
__launch_bounds__(Geometry::kHeadDim) __global__
    void bf16_kv_prompt_merge_kernel(CausalPartialView partial, Metadata metadata, std::int32_t splits,
                                     std::int32_t width, __nv_bfloat16* __restrict__ out) {
    const int q_head = static_cast<int>(blockIdx.x);
    const int token  = static_cast<int>(blockIdx.y);
    const int d      = static_cast<int>(threadIdx.x);
    if (q_head >= Geometry::QHeads || token >= width) { return; }
    if (token >= metadata.valid_tokens(width)) {
        out[causal_q_index<Geometry>(q_head, d, token)] = __float2bfloat16(0.0f);
        return;
    }
    float maximum = -CUDART_INF_F;
    for (int split = 0; split < splits; ++split) {
        const auto stat = causal_stat_index<Geometry>(q_head, token, split, width);
        if (partial.sum[stat] > 0.0f) { maximum = fmaxf(maximum, partial.maximum[stat]); }
    }
    float numerator = 0.0f, denominator = 0.0f;
    for (int split = 0; split < splits; ++split) {
        const auto stat = causal_stat_index<Geometry>(q_head, token, split, width);
        const float sum = partial.sum[stat];
        if (sum <= 0.0f) { continue; }
        const float weight = exp2_approx(partial.maximum[stat] - maximum);
        denominator        = __fmaf_rn(sum, weight, denominator);
        numerator = __fmaf_rn(partial.acc[causal_partial_index<Geometry>(q_head, d, token, split, width)], weight,
                              numerator);
    }
    out[causal_q_index<Geometry>(q_head, d, token)] =
        __float2bfloat16(denominator > 0.0f ? numerator / denominator : 0.0f);
}

} // namespace infernix::ops::detail
