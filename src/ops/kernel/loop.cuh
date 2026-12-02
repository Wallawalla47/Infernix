#pragma once

// Implements: include/infernix/ops/loop.h
// The low-rank product of up to 64 columns (decode, verification, narrow decode batches) gives each
// rank row a block that streams the row's inputs four at a time over up to eight columns and sums
// them in a fixed order; wider calls (prompt chunks) take 16 x 32 output tiles whose sixteen warps
// split the inputs and add their partial tiles in warp order. A pass's mixer products run as one
// product over a table of their down matrices, each scaled by its own norm. Up to 64 columns, the
// expansion and the entry, mixer and gating epilogues give each output row a group of lanes over
// its rank values (four each, from a shared column tile of the gated u), summed by a butterfly;
// wider calls give each thread a row over eight columns, summing its rank values in order. Several
// expansions of one u share a launch by block ranges. LoopCD takes a column a block.

#include "infernix/ops/loop.h"
#include "ops/common/math.cuh"
#include "ops/common/warp.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace infernix::ops {

inline constexpr int kLowRankRows    = 16;
inline constexpr int kLowRankThreads = 256;
// Columns one block of the row product covers, and the widest call that takes the row product and
// the lanes' expansions; wider calls take the wide kernels.
inline constexpr int kLowRankRowColumns     = 8;
inline constexpr int kLowRankNarrowColumns  = 64;
// A wide product's columns a block, warps a block (each summing its own share of the inputs) and
// inputs a warp stages at a time; the staging takes dynamic shared memory past the static 48 KiB.
inline constexpr int kLowRankWideColumns = 32;
inline constexpr int kLowRankWideWarps   = 16;
inline constexpr int kLowRankChunk       = 16;
inline constexpr int kLowRankWideWarpFloats =
    kLowRankChunk * ((kLowRankRows + 4) + (kLowRankWideColumns + 4));
inline constexpr int kLowRankWideSharedBytes =
    kLowRankWideWarps * kLowRankWideWarpFloats * static_cast<int>(sizeof(float));
// A wide expansion's output rows and columns a block: a thread a row over eight columns.
inline constexpr int kWideExpandRows    = 64;
inline constexpr int kWideExpandColumns = 32;
inline constexpr int kWideExpandPitch   = kWideExpandColumns + 4;
inline constexpr int kLoopMaximumRank = 128;
// Columns one expansion block keeps in shared memory.
inline constexpr int kLoopExpandColumns = 8;
inline constexpr int kLoopColumnThreads = 256;
// The down matrices one product launch reads: a pass's mixers, or lowrank_project's four.
inline constexpr int kLowRankTableEntries = 16;
static_assert(kLowRankTableEntries >= static_cast<int>(kLowRankMaximumDowns));

// The value the product reads at input k of column t.
struct LowRankPlain {
    const __nv_bfloat16* x;
    std::int32_t inputs;
    __device__ __forceinline__ float operator()(std::int32_t k, std::int32_t t) const {
        return __bfloat162float(x[static_cast<std::size_t>(t) * inputs + k]);
    }
    // Inputs k..k+3 of column t, k a multiple of four (and K too).
    __device__ __forceinline__ void load4(std::int32_t k, std::int32_t t, float (&v)[4]) const {
        const auto* pair = reinterpret_cast<const __nv_bfloat162*>(
            x + static_cast<std::size_t>(t) * inputs + k);
        const float2 low = __bfloat1622float2(pair[0]);
        const float2 high = __bfloat1622float2(pair[1]);
        v[0] = low.x;
        v[1] = low.y;
        v[2] = high.x;
        v[3] = high.y;
    }
    // The input down matrix `matrix` of a product reads.
    __device__ __forceinline__ const LowRankPlain& bind(int) const { return *this; }
};

// One or two BF16 sources, each scaled by a per-input weight and a per-column factor: input k of
// the concatenation [first; second].
struct LowRankScaled {
    const __nv_bfloat16* first;
    const float* first_weight;
    const float* first_scale; // [T], stride `stats_stride`
    const __nv_bfloat16* second;
    const float* second_weight;
    const float* second_scale;
    std::int32_t hidden;
    std::int32_t stats_stride;
    __device__ __forceinline__ float operator()(std::int32_t k, std::int32_t t) const {
        const std::size_t column = static_cast<std::size_t>(t) * hidden;
        if (k < hidden) {
            return __bfloat162float(first[column + k]) * first_weight[k] *
                   first_scale[static_cast<std::size_t>(t) * stats_stride];
        }
        const std::int32_t j = k - hidden;
        return __bfloat162float(second[column + j]) * second_weight[j] *
               second_scale[static_cast<std::size_t>(t) * stats_stride];
    }
    __device__ __forceinline__ void load4(std::int32_t k, std::int32_t t, float (&v)[4]) const {
#pragma unroll
        for (int i = 0; i < 4; ++i) { v[i] = (*this)(k + i, t); }
    }
    __device__ __forceinline__ const LowRankScaled& bind(int) const { return *this; }
};

// A pass's mixers: down matrix i reads previous scaled by its own norm weight and the column's
// inverse RMS, as loop_mix reads it for that mixer alone.
struct LowRankMixers {
    const __nv_bfloat16* previous;
    const float* weight[kLowRankTableEntries];
    const float* scale; // [T]
    std::int32_t hidden;
    __device__ __forceinline__ LowRankScaled bind(int matrix) const {
        return {previous, weight[matrix], scale, nullptr, nullptr, nullptr, hidden, 1};
    }
};

// The down matrices of one product: matrix i holds rank rows [offset[i], offset[i] + rank[i]) of
// the product's output and the row tiles [tile[i], tile[i + 1]); column t of the output starts
// t * stride floats in.
struct LowRankDowns {
    const float* data[kLowRankTableEntries];
    std::int32_t rank[kLowRankTableEntries];
    std::int32_t offset[kLowRankTableEntries];
    std::int32_t tile[kLowRankTableEntries + 1];
    std::int32_t count;
    std::int32_t total_rank;
    std::int32_t stride;
};

// out[r, t] = sum over k of A[k, r] * input(k, t) for a call wider than kLowRankNarrowColumns (or
// K not a multiple of four): a 16 x 32 tile of u per block. Warp w sums the 16-input chunks w,
// w + 16, w + 32, ... in its registers (input k ascending in a chunk, one FMA a product), staging
// each chunk in its own shared memory while it reads the next; the block adds the sixteen warps'
// partial tiles in warp order. A column's values do not depend on the other columns.
template <class Input>
__launch_bounds__(kLowRankWideWarps * kWarpSize) __global__
    void lowrank_project_wide_kernel(Input input, LowRankDowns downs, std::int32_t inputs,
                                     std::int32_t columns, float* __restrict__ out) {
    constexpr int Warps         = kLowRankWideWarps;
    constexpr int Threads       = Warps * kWarpSize;
    constexpr int Chunk         = kLowRankChunk;
    constexpr int APitch        = kLowRankRows + 4;        // [k][r], rows of 16-byte multiples
    constexpr int XPitch        = kLowRankWideColumns + 4; // [k][t]
    constexpr int PartialPitch  = kLowRankRows + 1;        // [t][r]
    constexpr int WarpFloats    = kLowRankWideWarpFloats;
    static_assert(WarpFloats == Chunk * (APitch + XPitch));
    static_assert(kLowRankWideColumns * PartialPitch <= WarpFloats, "a partial tile fits a stage");
    static_assert(kLowRankRows * Chunk == 2 * 4 * kWarpSize, "two float4 of A a lane");
    static_assert(kLowRankWideColumns * Chunk == 4 * 4 * kWarpSize, "four load4 of x a lane");
    extern __shared__ float4 shared_vectors[];
    float* const shared = reinterpret_cast<float*>(shared_vectors);
    const int lane  = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
    const int warp  = static_cast<int>(threadIdx.x) / kWarpSize;
    const int tile  = static_cast<int>(blockIdx.y);
    int matrix      = 0;
    while (matrix + 1 < downs.count && tile >= downs.tile[matrix + 1]) { ++matrix; }
    const float* __restrict__ down = downs.data[matrix];
    const auto in        = input.bind(matrix);
    const int rank       = downs.rank[matrix];
    const int r0         = (tile - downs.tile[matrix]) * kLowRankRows;
    const int t0         = static_cast<int>(blockIdx.x) * kLowRankWideColumns;
    const bool vector    = inputs % 4 == 0;
    float* const a_stage = shared + warp * WarpFloats;
    float* const x_stage = a_stage + Chunk * APitch;
    // A lane's staged values: A rows (i / 4) of inputs 4 (i % 4) .. + 3 of the chunk for
    // i = lane, lane + 32, and x columns (i / 4) of the same inputs for i = lane + 32 j.
    float a_next[2][4];
    float x_next[4][4];
    const auto fetch = [&](int chunk) {
        const int k0 = chunk * Chunk;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int i = lane + kWarpSize * j;
            const int r = r0 + i / 4;
            const int k = k0 + (i % 4) * 4;
            const float* row = down + static_cast<std::size_t>(r) * inputs;
            if (r < rank && vector && k < inputs) {
                const float4 v = *reinterpret_cast<const float4*>(row + k);
                a_next[j][0]   = v.x;
                a_next[j][1]   = v.y;
                a_next[j][2]   = v.z;
                a_next[j][3]   = v.w;
            } else {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    a_next[j][e] = r < rank && k + e < inputs ? row[k + e] : 0.0F;
                }
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = lane + kWarpSize * j;
            const int t = t0 + i / 4;
            const int k = k0 + (i % 4) * 4;
            if (t < columns && vector && k < inputs) {
                in.load4(k, t, x_next[j]);
            } else {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    x_next[j][e] = t < columns && k + e < inputs ? in(k + e, t) : 0.0F;
                }
            }
        }
    };
    const int lr     = lane % 4; // rank rows 4 lr .. 4 lr + 3 of the tile
    const int lt     = lane / 4; // columns 4 lt .. 4 lt + 3 of the tile
    float acc[4][4]  = {};
    const int chunks = (inputs + Chunk - 1) / Chunk;
    if (warp < chunks) { fetch(warp); }
    for (int chunk = warp; chunk < chunks; chunk += Warps) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int i = lane + kWarpSize * j;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                a_stage[((i % 4) * 4 + e) * APitch + i / 4] = a_next[j][e];
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = lane + kWarpSize * j;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                x_stage[((i % 4) * 4 + e) * XPitch + i / 4] = x_next[j][e];
            }
        }
        __syncwarp();
        if (chunk + Warps < chunks) { fetch(chunk + Warps); }
#pragma unroll
        for (int k = 0; k < Chunk; ++k) {
            const float4 a = *reinterpret_cast<const float4*>(a_stage + k * APitch + lr * 4);
            const float4 x = *reinterpret_cast<const float4*>(x_stage + k * XPitch + lt * 4);
            const float av[4] = {a.x, a.y, a.z, a.w};
            const float xv[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int c = 0; c < 4; ++c) { acc[i][c] = fmaf(av[i], xv[c], acc[i][c]); }
            }
        }
        __syncwarp();
    }
    __syncthreads();
    float* const partial = shared + warp * WarpFloats;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            partial[(lt * 4 + c) * PartialPitch + lr * 4 + i] = acc[i][c];
        }
    }
    __syncthreads();
    for (int o = static_cast<int>(threadIdx.x); o < kLowRankRows * kLowRankWideColumns;
         o += Threads) {
        const int r = o % kLowRankRows;
        const int c = o / kLowRankRows;
        float total = 0.0F;
#pragma unroll
        for (int w = 0; w < Warps; ++w) { total += shared[w * WarpFloats + c * PartialPitch + r]; }
        if (r0 + r < rank && t0 + c < columns) {
            out[static_cast<std::size_t>(t0 + c) * downs.stride + downs.offset[matrix] + r0 + r] =
                total;
        }
    }
}

// u[r, t] for one rank row r of the concatenated down matrices over up to kLowRankRowColumns
// columns: the block strides the row's inputs four at a time (K a multiple of four) and sums each
// column's products over its threads in a fixed order.
template <class Input>
__launch_bounds__(kLowRankThreads) __global__
    void lowrank_project_rows_kernel(Input input, LowRankDowns downs, std::int32_t inputs,
                                     std::int32_t columns, float* __restrict__ out) {
    __shared__ float partial[kLowRankThreads / kWarpSize][kLowRankRowColumns];
    const int r  = static_cast<int>(blockIdx.x);
    int matrix   = 0;
    while (matrix + 1 < downs.count && r >= downs.offset[matrix + 1]) { ++matrix; }
    const float* __restrict__ row =
        downs.data[matrix] + static_cast<std::size_t>(r - downs.offset[matrix]) * inputs;
    const auto in = input.bind(matrix);
    const int t0    = static_cast<int>(blockIdx.y) * kLowRankRowColumns;
    const int width = min(kLowRankRowColumns, columns - t0);
    float acc[kLowRankRowColumns];
#pragma unroll
    for (int c = 0; c < kLowRankRowColumns; ++c) { acc[c] = 0.0F; }
#pragma unroll 4
    for (int k = static_cast<int>(threadIdx.x) * 4; k < inputs; k += kLowRankThreads * 4) {
        const float4 a = *reinterpret_cast<const float4*>(row + k);
#pragma unroll
        for (int c = 0; c < kLowRankRowColumns; ++c) {
            if (c < width) {
                float v[4];
                in.load4(k, t0 + c, v);
                acc[c] += a.x * v[0] + a.y * v[1] + a.z * v[2] + a.w * v[3];
            }
        }
    }
    const int lane = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
    const int warp = static_cast<int>(threadIdx.x) / kWarpSize;
#pragma unroll
    for (int c = 0; c < kLowRankRowColumns; ++c) {
        const float sum = warp_sum(acc[c]);
        if (lane == 0) { partial[warp][c] = sum; }
    }
    __syncthreads();
    if (static_cast<int>(threadIdx.x) < width) {
        float total = 0.0F;
#pragma unroll
        for (int w = 0; w < kLowRankThreads / kWarpSize; ++w) { total += partial[w][threadIdx.x]; }
        out[static_cast<std::size_t>(t0 + threadIdx.x) * downs.stride + r] = total;
    }
}

__device__ __forceinline__ float loop_gate_value(const float* base, const float* pass,
                                                 const float* remaining, std::int32_t i) {
    float value = base != nullptr ? base[i] : 0.0F;
    if (pass != nullptr) { value += pass[i]; }
    if (remaining != nullptr) { value += remaining[i]; }
    return value;
}

// The low-rank delta sum_r B[n, r] u_tile[r][c] of output row n over the columns of a tile, from a
// group of Lanes lanes: lane l reads the row's rank values 4 l + 4 Lanes j four at a time (R a
// multiple of four), and a butterfly over the group sums them, the same on every lane of the group.
template <int Lanes>
__device__ __forceinline__ void loop_lane_delta(const float* __restrict__ up, std::int32_t rank,
                                                std::int32_t n, bool valid, int lane,
                                                const float (*u_tile)[kLoopExpandColumns],
                                                float (&delta)[kLoopExpandColumns]) {
#pragma unroll
    for (int c = 0; c < kLoopExpandColumns; ++c) { delta[c] = 0.0F; }
    if (valid) {
        const float* row = up + static_cast<std::size_t>(n) * rank;
        for (int r = lane * 4; r < rank; r += Lanes * 4) {
            const float4 b = *reinterpret_cast<const float4*>(row + r);
#pragma unroll
            for (int c = 0; c < kLoopExpandColumns; ++c) {
                delta[c] += b.x * u_tile[r][c] + b.y * u_tile[r + 1][c] + b.z * u_tile[r + 2][c] +
                            b.w * u_tile[r + 3][c];
            }
        }
    }
#pragma unroll
    for (int c = 0; c < kLoopExpandColumns; ++c) { delta[c] = warp_sum<Lanes>(delta[c]); }
}

// Up to kLowRankMaximumExpansions expansions of one u: expansion e adds into its destination's
// outputs [0, outputs[e]) from the blocks [first_block[e], first_block[e + 1]).
struct LowRankExpansions {
    const float* up[kLowRankMaximumExpansions];
    const float* pass[kLowRankMaximumExpansions];
    const float* remaining[kLowRankMaximumExpansions];
    float scale[kLowRankMaximumExpansions];
    std::int32_t offset[kLowRankMaximumExpansions];
    std::int32_t outputs[kLowRankMaximumExpansions];
    std::int64_t stride[kLowRankMaximumExpansions];
    void* destination[kLowRankMaximumExpansions];
    std::int32_t first_block[kLowRankMaximumExpansions + 1];
    std::int32_t count;
};

// The gated rank values g[r] u[offset + r, t] of column tile t0 into shared memory.
__device__ __forceinline__ void lowrank_gated_tile(const float* __restrict__ u, std::int32_t u_rows,
                                                   std::int32_t offset, const float* pass,
                                                   const float* remaining, float scale,
                                                   std::int32_t rank, std::int32_t columns, int t0,
                                                   float (*u_tile)[kLoopExpandColumns]) {
    for (int i = threadIdx.x; i < rank * kLoopExpandColumns; i += blockDim.x) {
        const int r = i % rank;
        const int c = i / rank;
        const float g = scale * (1.0F + loop_gate_value(nullptr, pass, remaining, r));
        u_tile[r][c] = t0 + c < columns
                           ? g * u[static_cast<std::size_t>(t0 + c) * u_rows + offset + r]
                           : 0.0F;
    }
}

// destination_e[n, t] += sum_r B_e[r, n] g_e[r] u[offset_e + r, t] (BF16, rounded once, or FP32)
// for each expansion e; column t of a destination starts t * stride elements in. A group of Lanes
// lanes per output row.
template <int Lanes, class Out>
__launch_bounds__(kLowRankThreads) __global__ void lowrank_expand_add_kernel(
    const float* __restrict__ u, std::int32_t u_rows, LowRankExpansions expansions,
    std::int32_t rank, std::int32_t columns) {
    __shared__ float u_tile[kLoopMaximumRank][kLoopExpandColumns];
    const int block = static_cast<int>(blockIdx.x);
    int e           = 0;
#pragma unroll
    for (int i = 1; i < static_cast<int>(kLowRankMaximumExpansions); ++i) {
        if (i < expansions.count && block >= expansions.first_block[i]) { e = i; }
    }
    const int t0 = static_cast<int>(blockIdx.y) * kLoopExpandColumns;
    lowrank_gated_tile(u, u_rows, expansions.offset[e], expansions.pass[e],
                       expansions.remaining[e], expansions.scale[e], rank, columns, t0, u_tile);
    __syncthreads();
    constexpr int Rows    = kLowRankThreads / Lanes;
    const int lane        = static_cast<int>(threadIdx.x) % Lanes;
    const int outputs     = expansions.outputs[e];
    const int n = (block - expansions.first_block[e]) * Rows + static_cast<int>(threadIdx.x) / Lanes;
    float acc[kLoopExpandColumns];
    loop_lane_delta<Lanes>(expansions.up[e], rank, n, n < outputs, lane, u_tile, acc);
    if (n >= outputs || lane != 0) { return; }
    Out* const destination = static_cast<Out*>(expansions.destination[e]);
    const std::int64_t stride = expansions.stride[e];
#pragma unroll
    for (int c = 0; c < kLoopExpandColumns; ++c) {
        const int t = t0 + c;
        if (t < columns) {
            Out& value = destination[t * stride + n];
            if constexpr (std::is_same_v<Out, float>) {
                value += acc[c];
            } else {
                value = __float2bfloat16_rn(__bfloat162float(value) + acc[c]);
            }
        }
    }
}

// A Gated DeltaNet visit's controls: role 0 is a, role 1 b, each BF16 with its column stride and
// an optional low-rank update (null up: none).
struct LowRankControls {
    const __nv_bfloat16* x[2];
    std::int64_t stride[2];
    const float* up[2];
    const float* pass[2];
    const float* remaining[2];
    float scale[2];
    std::int32_t offset[2];
};

// The gates from the updated controls (lowrank_gdn_gating): role first_role + blockIdx.x /
// role_blocks, a group of Lanes lanes per head; lane 0 rounds the control once and gates it as
// gdn_gating_kernel does.
template <int Lanes>
__launch_bounds__(kLowRankThreads) __global__ void lowrank_gdn_gating_kernel(
    const float* __restrict__ u, std::int32_t u_rows, LowRankControls controls,
    std::int32_t rank, std::int32_t first_role, std::int32_t role_blocks,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias, float* __restrict__ g,
    float* __restrict__ beta, std::int32_t heads, std::int32_t columns) {
    __shared__ float u_tile[kLoopMaximumRank][kLoopExpandColumns];
    const int role       = first_role + static_cast<int>(blockIdx.x) / role_blocks;
    const int block      = static_cast<int>(blockIdx.x) % role_blocks;
    const int t0         = static_cast<int>(blockIdx.y) * kLoopExpandColumns;
    const float* const up = controls.up[role];
    if (up != nullptr) {
        lowrank_gated_tile(u, u_rows, controls.offset[role], controls.pass[role],
                           controls.remaining[role], controls.scale[role], rank, columns, t0,
                           u_tile);
    }
    __syncthreads();
    constexpr int Rows = kLowRankThreads / Lanes;
    const int lane     = static_cast<int>(threadIdx.x) % Lanes;
    const int n        = block * Rows + static_cast<int>(threadIdx.x) / Lanes;
    float acc[kLoopExpandColumns];
    if (up != nullptr) {
        loop_lane_delta<Lanes>(up, rank, n, n < heads, lane, u_tile, acc);
    }
    if (n >= heads || lane != 0) { return; }
    const __nv_bfloat16* const x = controls.x[role];
    const std::int64_t stride    = controls.stride[role];
#pragma unroll
    for (int c = 0; c < kLoopExpandColumns; ++c) {
        const int t = t0 + c;
        if (t >= columns) { continue; }
        __nv_bfloat16 value = x[t * stride + n];
        if (up != nullptr) { value = __float2bfloat16_rn(__bfloat162float(value) + acc[c]); }
        const float v           = __bfloat162float(value);
        const std::size_t index = static_cast<std::size_t>(t) * heads + n;
        if (role == 0) {
            const float sp = softplus(v + dt_bias[n]);
            g[index]       = -expf(A_log[n]) * sp;
        } else {
            beta[index] = sigmoid(v);
        }
    }
}

// Sums of a block, visible to every thread.
template <int Count>
__device__ __forceinline__ void loop_block_sums(float (&values)[Count], float (*partial)[Count]) {
    constexpr int Warps = kLoopColumnThreads / kWarpSize;
    const int lane      = threadIdx.x & (kWarpSize - 1);
    const int warp      = threadIdx.x / kWarpSize;
#pragma unroll
    for (int e = 0; e < Count; ++e) {
        const float sum = warp_sum(values[e]);
        if (lane == 0) { partial[warp][e] = sum; }
    }
    __syncthreads();
#pragma unroll
    for (int e = 0; e < Count; ++e) {
        float total = 0.0F;
#pragma unroll
        for (int w = 0; w < Warps; ++w) { total += partial[w][e]; }
        values[e] = total;
    }
    __syncthreads();
}

// Entry statistics of column t: stats[t] = {1 / rms_s(m), 1 / rms_s(a), rms(a) / rms(ns)}.
__launch_bounds__(kLoopColumnThreads) __global__ void loop_entry_stats_kernel(
    const __nv_bfloat16* __restrict__ anchor, const __nv_bfloat16* __restrict__ previous,
    const float* __restrict__ state_norm, std::int32_t hidden, float* __restrict__ stats) {
    __shared__ float partial[kLoopColumnThreads / kWarpSize][3];
    const std::size_t column = static_cast<std::size_t>(blockIdx.x) * hidden;
    float sums[3]            = {0.0F, 0.0F, 0.0F};
    for (int i = threadIdx.x; i < hidden; i += kLoopColumnThreads) {
        const float m = __bfloat162float(previous[column + i]);
        const float a = __bfloat162float(anchor[column + i]);
        const float s = m * state_norm[i];
        sums[0] += m * m;
        sums[1] += a * a;
        sums[2] += s * s;
    }
    loop_block_sums<3>(sums, partial);
    if (threadIdx.x == 0) {
        const float n           = static_cast<float>(hidden);
        const float inverse_s   = rsqrtf(sums[0] / n + 1e-5F);
        const float inverse_a   = rsqrtf(sums[1] / n + 1e-5F);
        const float ns_mean_sq  = sums[2] / n * inverse_s * inverse_s;
        float* out              = stats + static_cast<std::size_t>(blockIdx.x) * 3;
        out[0]                  = inverse_s;
        out[1]                  = inverse_a;
        out[2]                  = sqrtf(sums[1] / n + 1e-6F) / sqrtf(ns_mean_sq + 1e-6F);
    }
}

// stats[t] = 1 / sqrt(mean(m^2) + 1e-5).
__launch_bounds__(kLoopColumnThreads) __global__
    void loop_inverse_rms_kernel(const __nv_bfloat16* __restrict__ m, std::int32_t hidden,
                                 float* __restrict__ stats) {
    __shared__ float partial[kLoopColumnThreads / kWarpSize][1];
    const std::size_t column = static_cast<std::size_t>(blockIdx.x) * hidden;
    float sums[1]            = {0.0F};
    for (int i = threadIdx.x; i < hidden; i += kLoopColumnThreads) {
        const float v = __bfloat162float(m[column + i]);
        sums[0] += v * v;
    }
    loop_block_sums<1>(sums, partial);
    if (threadIdx.x == 0) { stats[blockIdx.x] = rsqrtf(sums[0] / static_cast<float>(hidden) + 1e-5F); }
}

struct LoopGatePointers {
    const float* base;
    const float* pass;
    const float* remaining;
};

// Column tile t0 of rank rows [offset, offset + rank) of u [u_rows, columns] into shared memory.
__device__ __forceinline__ void loop_u_tile(const float* __restrict__ u, std::int32_t u_rows,
                                            std::int32_t offset, std::int32_t rank,
                                            std::int32_t columns, int t0,
                                            float (*u_tile)[kLoopExpandColumns]) {
    for (int j = threadIdx.x; j < rank * kLoopExpandColumns; j += blockDim.x) {
        const int r  = j % rank;
        const int c  = j / rank;
        u_tile[r][c] =
            t0 + c < columns ? u[static_cast<std::size_t>(t0 + c) * u_rows + offset + r] : 0.0F;
    }
}

template <int Lanes>
__launch_bounds__(kLowRankThreads) __global__ void loop_entry_finalize_kernel(
    const __nv_bfloat16* __restrict__ anchor, const __nv_bfloat16* __restrict__ previous,
    const float* __restrict__ state_norm, const float* __restrict__ stats,
    const float* __restrict__ u, const float* __restrict__ up, LoopGatePointers state_gate,
    LoopGatePointers mix_gate, std::int32_t hidden, std::int32_t rank, std::int32_t columns,
    __nv_bfloat16* __restrict__ out) {
    __shared__ float u_tile[kLoopMaximumRank][kLoopExpandColumns];
    const int t0 = static_cast<int>(blockIdx.y) * kLoopExpandColumns;
    loop_u_tile(u, rank, 0, rank, columns, t0, u_tile);
    __syncthreads();
    constexpr int Rows = kLowRankThreads / Lanes;
    const int lane     = static_cast<int>(threadIdx.x) % Lanes;
    const int i        = static_cast<int>(blockIdx.x) * Rows + static_cast<int>(threadIdx.x) / Lanes;
    float delta[kLoopExpandColumns];
    loop_lane_delta<Lanes>(up, rank, i, i < hidden, lane, u_tile, delta);
    if (i >= hidden || lane != 0) { return; }
    const float gs = tanhf(loop_gate_value(state_gate.base, state_gate.pass, state_gate.remaining, i));
    const float gm = loop_gate_value(mix_gate.base, mix_gate.pass, mix_gate.remaining, i);
    const float ws = state_norm[i];
#pragma unroll
    for (int c = 0; c < kLoopExpandColumns; ++c) {
        const int t = t0 + c;
        if (t >= columns) { continue; }
        const std::size_t index = static_cast<std::size_t>(t) * hidden + i;
        const float* column     = stats + static_cast<std::size_t>(t) * 3;
        const float a           = __bfloat162float(anchor[index]);
        const float s_hat = __bfloat162float(previous[index]) * ws * column[0] * column[2];
        out[index]        = __float2bfloat16_rn(a + gs * (s_hat - a) + gm * delta[c]);
    }
}

// A mixer's update from rank rows [offset, offset + rank) of u [u_rows, columns].
template <int Lanes>
__launch_bounds__(kLowRankThreads) __global__ void loop_mix_finalize_kernel(
    __nv_bfloat16* __restrict__ x, const float* __restrict__ u, std::int32_t u_rows,
    std::int32_t offset, const float* __restrict__ up, LoopGatePointers kappa,
    LoopGatePointers gamma, std::int32_t hidden, std::int32_t rank, std::int32_t columns) {
    __shared__ float u_tile[kLoopMaximumRank][kLoopExpandColumns];
    const int t0 = static_cast<int>(blockIdx.y) * kLoopExpandColumns;
    loop_u_tile(u, u_rows, offset, rank, columns, t0, u_tile);
    __syncthreads();
    constexpr int Rows = kLowRankThreads / Lanes;
    const int lane     = static_cast<int>(threadIdx.x) % Lanes;
    const int i        = static_cast<int>(blockIdx.x) * Rows + static_cast<int>(threadIdx.x) / Lanes;
    float delta[kLoopExpandColumns];
    loop_lane_delta<Lanes>(up, rank, i, i < hidden, lane, u_tile, delta);
    if (i >= hidden || lane != 0) { return; }
    const float dk = loop_gate_value(kappa.base, kappa.pass, kappa.remaining, i);
    const float g  = loop_gate_value(gamma.base, gamma.pass, gamma.remaining, i);
#pragma unroll
    for (int c = 0; c < kLoopExpandColumns; ++c) {
        const int t = t0 + c;
        if (t >= columns) { continue; }
        const std::size_t index = static_cast<std::size_t>(t) * hidden + i;
        const float value       = __bfloat162float(x[index]);
        x[index]                = __float2bfloat16_rn(value + dk * value + g * delta[c]);
    }
}

// --- Wide expansions (more than kLowRankNarrowColumns columns) ---------------------------------
// A block covers 64 output rows and 32 columns of one expansion; warp w takes rows 32 (w % 2) ..
// + 31 (a row a lane) and columns 8 (w / 2) .. + 7, and a thread sums its row's rank values in
// order, one FMA a product, against the block's gated column tile.

// tile[r][c] = scale * (1 + pass[r] + remaining[r]) * u[offset + r, t0 + c], zero past the call's
// columns; a null pass and remaining with scale one stage u as it is.
__device__ __forceinline__ void wide_gated_tile(const float* __restrict__ u, std::int32_t u_rows,
                                                std::int32_t offset, const float* pass,
                                                const float* remaining, float scale,
                                                std::int32_t rank, std::int32_t columns, int t0,
                                                float* tile) {
    for (int i = threadIdx.x; i < rank * kWideExpandColumns; i += blockDim.x) {
        const int r   = i % rank;
        const int c   = i / rank;
        const float g = scale * (1.0F + loop_gate_value(nullptr, pass, remaining, r));
        tile[r * kWideExpandPitch + c] =
            t0 + c < columns ? g * u[static_cast<std::size_t>(t0 + c) * u_rows + offset + r]
                             : 0.0F;
    }
}

// The thread's row offset within the block and first column within the tile.
__device__ __forceinline__ int wide_row() {
    return (static_cast<int>(threadIdx.x) / kWarpSize % 2) * kWarpSize +
           (static_cast<int>(threadIdx.x) & (kWarpSize - 1));
}
__device__ __forceinline__ int wide_column() {
    return static_cast<int>(threadIdx.x) / kWarpSize / 2 * 8;
}

// delta[c] = sum over r ascending of B[n, r] * tile[r][c0 + c] for B FP32 [R, N] (row n contiguous
// over its R values, R a multiple of four).
__device__ __forceinline__ void wide_delta(const float* __restrict__ up, std::int32_t rank,
                                           std::int32_t n, bool valid, int c0, const float* tile,
                                           float (&delta)[8]) {
#pragma unroll
    for (int c = 0; c < 8; ++c) { delta[c] = 0.0F; }
    if (!valid) { return; }
    const float* row = up + static_cast<std::size_t>(n) * rank;
    for (int r = 0; r < rank; r += 4) {
        const float4 b    = *reinterpret_cast<const float4*>(row + r);
        const float bv[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float* values = tile + (r + e) * kWideExpandPitch + c0;
            const float4 low    = *reinterpret_cast<const float4*>(values);
            const float4 high   = *reinterpret_cast<const float4*>(values + 4);
            delta[0]            = fmaf(bv[e], low.x, delta[0]);
            delta[1]            = fmaf(bv[e], low.y, delta[1]);
            delta[2]            = fmaf(bv[e], low.z, delta[2]);
            delta[3]            = fmaf(bv[e], low.w, delta[3]);
            delta[4]            = fmaf(bv[e], high.x, delta[4]);
            delta[5]            = fmaf(bv[e], high.y, delta[5]);
            delta[6]            = fmaf(bv[e], high.z, delta[6]);
            delta[7]            = fmaf(bv[e], high.w, delta[7]);
        }
    }
}

template <class Out>
__launch_bounds__(kLowRankThreads) __global__ void lowrank_expand_add_wide_kernel(
    const float* __restrict__ u, std::int32_t u_rows, LowRankExpansions expansions,
    std::int32_t rank, std::int32_t columns) {
    __shared__ __align__(16) float tile[kLoopMaximumRank * kWideExpandPitch];
    const int block = static_cast<int>(blockIdx.x);
    int e           = 0;
#pragma unroll
    for (int i = 1; i < static_cast<int>(kLowRankMaximumExpansions); ++i) {
        if (i < expansions.count && block >= expansions.first_block[i]) { e = i; }
    }
    const int t0 = static_cast<int>(blockIdx.y) * kWideExpandColumns;
    wide_gated_tile(u, u_rows, expansions.offset[e], expansions.pass[e], expansions.remaining[e],
                    expansions.scale[e], rank, columns, t0, tile);
    __syncthreads();
    const int outputs = expansions.outputs[e];
    const int n       = (block - expansions.first_block[e]) * kWideExpandRows + wide_row();
    const int c0      = wide_column();
    float delta[8];
    wide_delta(expansions.up[e], rank, n, n < outputs, c0, tile, delta);
    if (n >= outputs) { return; }
    Out* const destination    = static_cast<Out*>(expansions.destination[e]);
    const std::int64_t stride = expansions.stride[e];
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        const int t = t0 + c0 + c;
        if (t < columns) {
            Out& value = destination[t * stride + n];
            if constexpr (std::is_same_v<Out, float>) {
                value += delta[c];
            } else {
                value = __float2bfloat16_rn(__bfloat162float(value) + delta[c]);
            }
        }
    }
}

__launch_bounds__(kLowRankThreads) __global__ void lowrank_gdn_gating_wide_kernel(
    const float* __restrict__ u, std::int32_t u_rows, LowRankControls controls,
    std::int32_t rank, std::int32_t first_role, std::int32_t role_blocks,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias, float* __restrict__ g,
    float* __restrict__ beta, std::int32_t heads, std::int32_t columns) {
    __shared__ __align__(16) float tile[kLoopMaximumRank * kWideExpandPitch];
    const int role        = first_role + static_cast<int>(blockIdx.x) / role_blocks;
    const int block       = static_cast<int>(blockIdx.x) % role_blocks;
    const int t0          = static_cast<int>(blockIdx.y) * kWideExpandColumns;
    const float* const up = controls.up[role];
    if (up != nullptr) {
        wide_gated_tile(u, u_rows, controls.offset[role], controls.pass[role],
                        controls.remaining[role], controls.scale[role], rank, columns, t0, tile);
    }
    __syncthreads();
    const int n  = block * kWideExpandRows + wide_row();
    const int c0 = wide_column();
    float delta[8];
    wide_delta(up, rank, n, up != nullptr && n < heads, c0, tile, delta);
    if (n >= heads) { return; }
    const __nv_bfloat16* const x = controls.x[role];
    const std::int64_t stride    = controls.stride[role];
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        const int t = t0 + c0 + c;
        if (t >= columns) { continue; }
        __nv_bfloat16 value = x[t * stride + n];
        if (up != nullptr) { value = __float2bfloat16_rn(__bfloat162float(value) + delta[c]); }
        const float v           = __bfloat162float(value);
        const std::size_t index = static_cast<std::size_t>(t) * heads + n;
        if (role == 0) {
            const float sp = softplus(v + dt_bias[n]);
            g[index]       = -expf(A_log[n]) * sp;
        } else {
            beta[index] = sigmoid(v);
        }
    }
}

__launch_bounds__(kLowRankThreads) __global__ void loop_entry_finalize_wide_kernel(
    const __nv_bfloat16* __restrict__ anchor, const __nv_bfloat16* __restrict__ previous,
    const float* __restrict__ state_norm, const float* __restrict__ stats,
    const float* __restrict__ u, const float* __restrict__ up, LoopGatePointers state_gate,
    LoopGatePointers mix_gate, std::int32_t hidden, std::int32_t rank, std::int32_t columns,
    __nv_bfloat16* __restrict__ out) {
    __shared__ __align__(16) float tile[kLoopMaximumRank * kWideExpandPitch];
    const int t0 = static_cast<int>(blockIdx.y) * kWideExpandColumns;
    wide_gated_tile(u, rank, 0, nullptr, nullptr, 1.0F, rank, columns, t0, tile);
    __syncthreads();
    const int i  = static_cast<int>(blockIdx.x) * kWideExpandRows + wide_row();
    const int c0 = wide_column();
    float delta[8];
    wide_delta(up, rank, i, i < hidden, c0, tile, delta);
    if (i >= hidden) { return; }
    const float gs =
        tanhf(loop_gate_value(state_gate.base, state_gate.pass, state_gate.remaining, i));
    const float gm = loop_gate_value(mix_gate.base, mix_gate.pass, mix_gate.remaining, i);
    const float ws = state_norm[i];
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        const int t = t0 + c0 + c;
        if (t >= columns) { continue; }
        const std::size_t index = static_cast<std::size_t>(t) * hidden + i;
        const float* column     = stats + static_cast<std::size_t>(t) * 3;
        const float a           = __bfloat162float(anchor[index]);
        const float s_hat = __bfloat162float(previous[index]) * ws * column[0] * column[2];
        out[index]        = __float2bfloat16_rn(a + gs * (s_hat - a) + gm * delta[c]);
    }
}

__launch_bounds__(kLowRankThreads) __global__ void loop_mix_finalize_wide_kernel(
    __nv_bfloat16* __restrict__ x, const float* __restrict__ u, std::int32_t u_rows,
    std::int32_t offset, const float* __restrict__ up, LoopGatePointers kappa,
    LoopGatePointers gamma, std::int32_t hidden, std::int32_t rank, std::int32_t columns) {
    __shared__ __align__(16) float tile[kLoopMaximumRank * kWideExpandPitch];
    const int t0 = static_cast<int>(blockIdx.y) * kWideExpandColumns;
    wide_gated_tile(u, u_rows, offset, nullptr, nullptr, 1.0F, rank, columns, t0, tile);
    __syncthreads();
    const int i  = static_cast<int>(blockIdx.x) * kWideExpandRows + wide_row();
    const int c0 = wide_column();
    float delta[8];
    wide_delta(up, rank, i, i < hidden, c0, tile, delta);
    if (i >= hidden) { return; }
    const float dk = loop_gate_value(kappa.base, kappa.pass, kappa.remaining, i);
    const float g  = loop_gate_value(gamma.base, gamma.pass, gamma.remaining, i);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        const int t = t0 + c0 + c;
        if (t >= columns) { continue; }
        const std::size_t index = static_cast<std::size_t>(t) * hidden + i;
        const float value       = __bfloat162float(x[index]);
        x[index]                = __float2bfloat16_rn(value + dk * value + g * delta[c]);
    }
}

// One block per column: h = m + omega (m - reference), RMS-matched to m.
__launch_bounds__(kLoopColumnThreads) __global__ void loop_cd_hidden_kernel(
    __nv_bfloat16* __restrict__ m, const __nv_bfloat16* __restrict__ reference,
    const float* __restrict__ lane_omega, std::int32_t lanes, const std::int32_t* __restrict__ rows,
    std::int32_t row_width, std::int32_t hidden, bool rms_match) {
    __shared__ float partial[kLoopColumnThreads / kWarpSize][2];
    const int t        = static_cast<int>(blockIdx.x);
    const int lane     = rows[t / row_width];
    const float omega  = lane >= 0 && lane < lanes ? lane_omega[lane] : 0.0F;
    if (omega == 0.0F) { return; }
    const std::size_t column = static_cast<std::size_t>(t) * hidden;
    float scale              = 1.0F;
    if (rms_match) {
        float sums[2] = {0.0F, 0.0F};
        for (int i = threadIdx.x; i < hidden; i += kLoopColumnThreads) {
            const float v = __bfloat162float(m[column + i]);
            const float h = v + omega * (v - __bfloat162float(reference[column + i]));
            sums[0] += v * v;
            sums[1] += h * h;
        }
        loop_block_sums<2>(sums, partial);
        const float n = static_cast<float>(hidden);
        scale         = sqrtf(sums[0] / n + 1e-6F) / sqrtf(sums[1] / n + 1e-6F);
    }
    for (int i = threadIdx.x; i < hidden; i += kLoopColumnThreads) {
        const float v = __bfloat162float(m[column + i]);
        const float h = v + omega * (v - __bfloat162float(reference[column + i]));
        m[column + i] = __float2bfloat16_rn(h * scale);
    }
}

// ---- Stack forms -----------------------------------------------------------------------------
//
// A hyper-connection stack's column is S streams of H FP32 values; every RMS reads one stream
// (eps 1e-6). The products read the stack through LowRankStack, the epilogues mirror the residual
// forms above with FP32 values and a stream's statistics per row.

inline constexpr float kLoopStackEps = 1e-6F;

// One or two FP32 stacks [W, T], each scaled by a per-input weight and its stream's factor of the
// column: input k of [first; second], the factor stats[t * stride + first_stat + s] (second_stat
// for the second), s = k / hidden within its stack.
struct LowRankStack {
    const float* first;
    const float* first_weight;
    const float* second;
    const float* second_weight;
    const float* stats;
    std::int32_t hidden;
    std::int32_t width;
    std::int32_t first_stat;
    std::int32_t second_stat;
    std::int32_t stride;
    __device__ __forceinline__ float operator()(std::int32_t k, std::int32_t t) const {
        const std::size_t column = static_cast<std::size_t>(t) * width;
        const float* factors     = stats + static_cast<std::size_t>(t) * stride;
        if (k < width) {
            return first[column + k] * first_weight[k] * factors[first_stat + k / hidden];
        }
        const std::int32_t j = k - width;
        return second[column + j] * second_weight[j] * factors[second_stat + j / hidden];
    }
    // Inputs k..k+3 (k a multiple of four, and H too: one stream and one stack).
    __device__ __forceinline__ void load4(std::int32_t k, std::int32_t t, float (&v)[4]) const {
        const std::size_t column = static_cast<std::size_t>(t) * width;
        const float* factors     = stats + static_cast<std::size_t>(t) * stride;
        const bool own           = k < width;
        const std::int32_t j     = own ? k : k - width;
        const float4 x = *reinterpret_cast<const float4*>((own ? first : second) + column + j);
        const float4 w = *reinterpret_cast<const float4*>((own ? first_weight : second_weight) + j);
        const float f  = factors[(own ? first_stat : second_stat) + j / hidden];
        v[0]           = x.x * w.x * f;
        v[1]           = x.y * w.y * f;
        v[2]           = x.z * w.z * f;
        v[3]           = x.w * w.w * f;
    }
    __device__ __forceinline__ const LowRankStack& bind(int) const { return *this; }
};

// A pass's stack mixers: down matrix i reads previous scaled by its own norm weight and the
// streams' inverse RMS (stats [T][S]).
struct LowRankStackMixers {
    const float* previous;
    const float* weight[kLowRankTableEntries];
    const float* stats;
    std::int32_t hidden;
    std::int32_t width;
    std::int32_t streams;
    __device__ __forceinline__ LowRankStack bind(int matrix) const {
        return {previous, weight[matrix], nullptr, nullptr, stats, hidden, width, 0, 0, streams};
    }
};

// Entry statistics of column t, stream s: stats[t][s] = 1 / rms(m_s), stats[t][S + s] =
// 1 / rms(a_s), stats[t][2S + s] = rms(a_s), divided by rms(ns_s) under RmsMatch.
__launch_bounds__(kLoopColumnThreads) __global__ void loop_stack_entry_stats_kernel(
    const float* __restrict__ anchor, const float* __restrict__ previous,
    const float* __restrict__ state_norm, std::int32_t hidden, std::int32_t streams,
    bool rms_match, float* __restrict__ stats) {
    __shared__ float partial[kLoopColumnThreads / kWarpSize][3];
    const std::int32_t width = hidden * streams;
    const std::size_t column = static_cast<std::size_t>(blockIdx.x) * width;
    float* out               = stats + static_cast<std::size_t>(blockIdx.x) * 3 * streams;
    for (std::int32_t s = 0; s < streams; ++s) {
        float sums[3]            = {0.0F, 0.0F, 0.0F};
        const std::int32_t first = s * hidden;
        for (int i = first + static_cast<int>(threadIdx.x); i < first + hidden;
             i += kLoopColumnThreads) {
            const float m  = previous[column + i];
            const float a  = anchor[column + i];
            const float ws = m * state_norm[i];
            sums[0] += m * m;
            sums[1] += a * a;
            sums[2] += ws * ws;
        }
        loop_block_sums<3>(sums, partial);
        if (threadIdx.x == 0) {
            const float n         = static_cast<float>(hidden);
            const float inverse_s = 1.0F / sqrtf(sums[0] / n + kLoopStackEps);
            const float rms_a     = sqrtf(sums[1] / n + kLoopStackEps);
            out[s]                = inverse_s;
            out[streams + s]      = 1.0F / rms_a;
            out[2 * streams + s] =
                rms_match ? rms_a / sqrtf(sums[2] / n * inverse_s * inverse_s + kLoopStackEps)
                          : rms_a;
        }
    }
}

// stats[t][s] = 1 / rms(m_s) of column t.
__launch_bounds__(kLoopColumnThreads) __global__
    void loop_stack_inverse_rms_kernel(const float* __restrict__ m, std::int32_t hidden,
                                       std::int32_t streams, float* __restrict__ stats) {
    __shared__ float partial[kLoopColumnThreads / kWarpSize][1];
    const std::size_t column = static_cast<std::size_t>(blockIdx.x) * hidden * streams;
    for (std::int32_t s = 0; s < streams; ++s) {
        float sums[1]            = {0.0F};
        const std::int32_t first = s * hidden;
        for (int i = first + static_cast<int>(threadIdx.x); i < first + hidden;
             i += kLoopColumnThreads) {
            const float v = m[column + i];
            sums[0] += v * v;
        }
        loop_block_sums<1>(sums, partial);
        if (threadIdx.x == 0) {
            stats[static_cast<std::size_t>(blockIdx.x) * streams + s] =
                1.0F / sqrtf(sums[0] / static_cast<float>(hidden) + kLoopStackEps);
        }
    }
}

// out = a + tanh(gs) (s_hat - a) + gm delta for row i of column t, s_hat from the statistics.
__device__ __forceinline__ float loop_stack_entry_value(
    const float* __restrict__ anchor, const float* __restrict__ previous, const float* stats,
    std::size_t index, std::int32_t stream, std::int32_t streams, float ws, float gs, float gm,
    float delta) {
    const float a     = anchor[index];
    const float s_hat = previous[index] * ws * stats[stream] * stats[2 * streams + stream];
    return a + gs * (s_hat - a) + gm * delta;
}

template <int Lanes>
__launch_bounds__(kLowRankThreads) __global__ void loop_stack_entry_finalize_kernel(
    const float* __restrict__ anchor, const float* __restrict__ previous,
    const float* __restrict__ state_norm, const float* __restrict__ stats,
    const float* __restrict__ u, const float* __restrict__ up, LoopGatePointers state_gate,
    LoopGatePointers mix_gate, std::int32_t hidden, std::int32_t streams, std::int32_t rank,
    std::int32_t columns, float* __restrict__ out) {
    __shared__ float u_tile[kLoopMaximumRank][kLoopExpandColumns];
    const int t0 = static_cast<int>(blockIdx.y) * kLoopExpandColumns;
    loop_u_tile(u, rank, 0, rank, columns, t0, u_tile);
    __syncthreads();
    constexpr int Rows       = kLowRankThreads / Lanes;
    const std::int32_t width = hidden * streams;
    const int lane = static_cast<int>(threadIdx.x) % Lanes;
    const int i    = static_cast<int>(blockIdx.x) * Rows + static_cast<int>(threadIdx.x) / Lanes;
    float delta[kLoopExpandColumns];
    loop_lane_delta<Lanes>(up, rank, i, i < width, lane, u_tile, delta);
    if (i >= width || lane != 0) { return; }
    const float gs = tanhf(loop_gate_value(state_gate.base, state_gate.pass, state_gate.remaining, i));
    const float gm = loop_gate_value(mix_gate.base, mix_gate.pass, mix_gate.remaining, i);
    const float ws = state_norm[i];
    const std::int32_t stream = i / hidden;
#pragma unroll
    for (int c = 0; c < kLoopExpandColumns; ++c) {
        const int t = t0 + c;
        if (t >= columns) { continue; }
        const std::size_t index = static_cast<std::size_t>(t) * width + i;
        out[index] = loop_stack_entry_value(anchor, previous,
                                            stats + static_cast<std::size_t>(t) * 3 * streams,
                                            index, stream, streams, ws, gs, gm, delta[c]);
    }
}

__launch_bounds__(kLowRankThreads) __global__ void loop_stack_entry_finalize_wide_kernel(
    const float* __restrict__ anchor, const float* __restrict__ previous,
    const float* __restrict__ state_norm, const float* __restrict__ stats,
    const float* __restrict__ u, const float* __restrict__ up, LoopGatePointers state_gate,
    LoopGatePointers mix_gate, std::int32_t hidden, std::int32_t streams, std::int32_t rank,
    std::int32_t columns, float* __restrict__ out) {
    __shared__ __align__(16) float tile[kLoopMaximumRank * kWideExpandPitch];
    const int t0 = static_cast<int>(blockIdx.y) * kWideExpandColumns;
    wide_gated_tile(u, rank, 0, nullptr, nullptr, 1.0F, rank, columns, t0, tile);
    __syncthreads();
    const std::int32_t width = hidden * streams;
    const int i              = static_cast<int>(blockIdx.x) * kWideExpandRows + wide_row();
    const int c0             = wide_column();
    float delta[8];
    wide_delta(up, rank, i, i < width, c0, tile, delta);
    if (i >= width) { return; }
    const float gs =
        tanhf(loop_gate_value(state_gate.base, state_gate.pass, state_gate.remaining, i));
    const float gm = loop_gate_value(mix_gate.base, mix_gate.pass, mix_gate.remaining, i);
    const float ws = state_norm[i];
    const std::int32_t stream = i / hidden;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        const int t = t0 + c0 + c;
        if (t >= columns) { continue; }
        const std::size_t index = static_cast<std::size_t>(t) * width + i;
        out[index] = loop_stack_entry_value(anchor, previous,
                                            stats + static_cast<std::size_t>(t) * 3 * streams,
                                            index, stream, streams, ws, gs, gm, delta[c]);
    }
}

// A stack mixer's update from rank rows [offset, offset + rank) of u [u_rows, columns].
template <int Lanes>
__launch_bounds__(kLowRankThreads) __global__ void loop_stack_mix_finalize_kernel(
    float* __restrict__ x, const float* __restrict__ u, std::int32_t u_rows, std::int32_t offset,
    const float* __restrict__ up, LoopGatePointers kappa, LoopGatePointers gamma,
    std::int32_t width, std::int32_t rank, std::int32_t columns) {
    __shared__ float u_tile[kLoopMaximumRank][kLoopExpandColumns];
    const int t0 = static_cast<int>(blockIdx.y) * kLoopExpandColumns;
    loop_u_tile(u, u_rows, offset, rank, columns, t0, u_tile);
    __syncthreads();
    constexpr int Rows = kLowRankThreads / Lanes;
    const int lane     = static_cast<int>(threadIdx.x) % Lanes;
    const int i = static_cast<int>(blockIdx.x) * Rows + static_cast<int>(threadIdx.x) / Lanes;
    float delta[kLoopExpandColumns];
    loop_lane_delta<Lanes>(up, rank, i, i < width, lane, u_tile, delta);
    if (i >= width || lane != 0) { return; }
    const float dk = loop_gate_value(kappa.base, kappa.pass, kappa.remaining, i);
    const float g  = loop_gate_value(gamma.base, gamma.pass, gamma.remaining, i);
#pragma unroll
    for (int c = 0; c < kLoopExpandColumns; ++c) {
        const int t = t0 + c;
        if (t >= columns) { continue; }
        const std::size_t index = static_cast<std::size_t>(t) * width + i;
        const float value       = x[index];
        x[index]                = value + dk * value + g * delta[c];
    }
}

__launch_bounds__(kLowRankThreads) __global__ void loop_stack_mix_finalize_wide_kernel(
    float* __restrict__ x, const float* __restrict__ u, std::int32_t u_rows, std::int32_t offset,
    const float* __restrict__ up, LoopGatePointers kappa, LoopGatePointers gamma,
    std::int32_t width, std::int32_t rank, std::int32_t columns) {
    __shared__ __align__(16) float tile[kLoopMaximumRank * kWideExpandPitch];
    const int t0 = static_cast<int>(blockIdx.y) * kWideExpandColumns;
    wide_gated_tile(u, u_rows, offset, nullptr, nullptr, 1.0F, rank, columns, t0, tile);
    __syncthreads();
    const int i  = static_cast<int>(blockIdx.x) * kWideExpandRows + wide_row();
    const int c0 = wide_column();
    float delta[8];
    wide_delta(up, rank, i, i < width, c0, tile, delta);
    if (i >= width) { return; }
    const float dk = loop_gate_value(kappa.base, kappa.pass, kappa.remaining, i);
    const float g  = loop_gate_value(gamma.base, gamma.pass, gamma.remaining, i);
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        const int t = t0 + c0 + c;
        if (t >= columns) { continue; }
        const std::size_t index = static_cast<std::size_t>(t) * width + i;
        const float value       = x[index];
        x[index]                = value + dk * value + g * delta[c];
    }
}

// One block per column: h = m + omega (m - reference), each group RMS-matched to m.
__launch_bounds__(kLoopColumnThreads) __global__ void loop_stack_cd_hidden_kernel(
    float* __restrict__ m, const float* __restrict__ reference,
    const float* __restrict__ lane_omega, std::int32_t lanes, const std::int32_t* __restrict__ rows,
    std::int32_t row_width, std::int32_t width, std::int32_t groups, bool rms_match) {
    __shared__ float partial[kLoopColumnThreads / kWarpSize][2];
    const int t       = static_cast<int>(blockIdx.x);
    const int lane    = rows[t / row_width];
    const float omega = lane >= 0 && lane < lanes ? lane_omega[lane] : 0.0F;
    if (omega == 0.0F) { return; }
    const std::size_t column  = static_cast<std::size_t>(t) * width;
    const std::int32_t length = width / groups;
    for (std::int32_t g = 0; g < groups; ++g) {
        const std::int32_t first = g * length;
        float scale              = 1.0F;
        if (rms_match) {
            float sums[2] = {0.0F, 0.0F};
            for (int i = first + static_cast<int>(threadIdx.x); i < first + length;
                 i += kLoopColumnThreads) {
                const float v = m[column + i];
                const float h = v + omega * (v - reference[column + i]);
                sums[0] += v * v;
                sums[1] += h * h;
            }
            loop_block_sums<2>(sums, partial);
            const float n = static_cast<float>(length);
            scale         = sqrtf(sums[0] / n + kLoopStackEps) / sqrtf(sums[1] / n + kLoopStackEps);
        }
        for (int i = first + static_cast<int>(threadIdx.x); i < first + length;
             i += kLoopColumnThreads) {
            const float v = m[column + i];
            m[column + i] = (v + omega * (v - reference[column + i])) * scale;
        }
    }
}

// ---- LoopCD-Logits --------------------------------------------------------------------------
//
// A column's V logits split into kLoopCdSplits pieces of a block each. The adaptive form first
// reduces each piece of the domain to its two largest logits and the sum of exp(z - largest)
// (loop_cd_stats_kernel); every block of a column then merges the pieces' statistics in split
// order, so all of them hold the same weight, and updates its piece (loop_cd_apply_kernel).

inline constexpr int kLoopCdSplits  = 32;
inline constexpr int kLoopCdThreads = 256;

// The two largest values seen (a tie counted twice) and the sum of exp(value - first).
struct LoopCdTop2 {
    float first;
    float second;
    float sum;
};

__device__ __forceinline__ LoopCdTop2 loop_cd_empty() {
    const float lowest = __int_as_float(0xff800000); // -infinity
    return {lowest, lowest, 0.0F};
}

// A value of -infinity carries no probability and is skipped.
__device__ __forceinline__ void loop_cd_push(LoopCdTop2& s, float x) {
    if (x == __int_as_float(0xff800000)) { return; }
    if (x > s.first) {
        s.sum    = s.sum * expf(s.first - x) + 1.0F;
        s.second = s.first;
        s.first  = x;
    } else {
        s.sum += expf(x - s.first);
        s.second = fmaxf(s.second, x);
    }
}

__device__ __forceinline__ LoopCdTop2 loop_cd_merge(const LoopCdTop2& a, const LoopCdTop2& b) {
    if (a.sum == 0.0F) { return b; }
    if (b.sum == 0.0F) { return a; }
    LoopCdTop2 out;
    if (a.first >= b.first) {
        out.first  = a.first;
        out.second = fmaxf(a.second, b.first);
        out.sum    = a.sum + b.sum * expf(b.first - a.first);
    } else {
        out.first  = b.first;
        out.second = fmaxf(b.second, a.first);
        out.sum    = b.sum + a.sum * expf(a.first - b.first);
    }
    return out;
}

__device__ __forceinline__ LoopCdTop2 loop_cd_shuffle(const LoopCdTop2& s, int offset) {
    return {__shfl_down_sync(kFullWarpMask, s.first, offset),
            __shfl_down_sync(kFullWarpMask, s.second, offset),
            __shfl_down_sync(kFullWarpMask, s.sum, offset)};
}

// Merges a warp's states into lane 0 in a fixed order.
__device__ __forceinline__ LoopCdTop2 loop_cd_warp_merge(LoopCdTop2 s) {
#pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
        s = loop_cd_merge(s, loop_cd_shuffle(s, offset));
    }
    return s;
}

// The piece [begin, end) of `count` values split into kLoopCdSplits.
__device__ __forceinline__ void loop_cd_piece(std::int32_t count, std::int32_t split,
                                              std::int32_t& begin, std::int32_t& end) {
    const std::int32_t size = (count + kLoopCdSplits - 1) / kLoopCdSplits;
    begin                   = min(count, split * size);
    end                     = min(count, begin + size);
}

// Statistics of piece blockIdx.x of column blockIdx.y's domain into partial[t][split].
__launch_bounds__(kLoopCdThreads) __global__ void loop_cd_stats_kernel(
    const __nv_bfloat16* __restrict__ z, std::int32_t vocab, std::int32_t domain,
    LoopCdTop2* __restrict__ partial) {
    __shared__ LoopCdTop2 warps[kLoopCdThreads / kWarpSize];
    const std::int32_t t = static_cast<std::int32_t>(blockIdx.y);
    std::int32_t begin = 0, end = 0;
    loop_cd_piece(domain, static_cast<std::int32_t>(blockIdx.x), begin, end);
    const __nv_bfloat16* column = z + static_cast<std::size_t>(t) * vocab;
    LoopCdTop2 s                = loop_cd_empty();
    for (std::int32_t i = begin + static_cast<std::int32_t>(threadIdx.x); i < end;
         i += kLoopCdThreads) {
        loop_cd_push(s, __bfloat162float(column[i]));
    }
    s = loop_cd_warp_merge(s);
    if ((threadIdx.x & (kWarpSize - 1)) == 0) { warps[threadIdx.x / kWarpSize] = s; }
    __syncthreads();
    if (threadIdx.x == 0) {
        LoopCdTop2 total = loop_cd_empty();
        for (int w = 0; w < kLoopCdThreads / kWarpSize; ++w) { total = loop_cd_merge(total, warps[w]); }
        partial[static_cast<std::size_t>(t) * kLoopCdSplits + blockIdx.x] = total;
    }
}

// Column blockIdx.y's weight (fixed, or from the merged statistics), then its piece blockIdx.x of
// z <- bf16(z + w (z - reference)); a weight of zero leaves the column as it was.
__launch_bounds__(kLoopCdThreads) __global__ void loop_cd_apply_kernel(
    __nv_bfloat16* __restrict__ z, const __nv_bfloat16* __restrict__ reference, std::int32_t vocab,
    const float* __restrict__ lane_omega, std::int32_t lanes, const std::int32_t* __restrict__ rows,
    std::int32_t row_width, const LoopCdTop2* __restrict__ partial) {
    __shared__ float weight;
    const std::int32_t t = static_cast<std::int32_t>(blockIdx.y);
    const int lane       = rows[t / row_width];
    const float omega    = lane >= 0 && lane < lanes ? lane_omega[lane] : 0.0F;
    if (omega == 0.0F) { return; }
    if (partial == nullptr) {
        if (threadIdx.x == 0) { weight = omega; }
    } else if (threadIdx.x < kWarpSize) {
        static_assert(kLoopCdSplits == kWarpSize);
        LoopCdTop2 s = partial[static_cast<std::size_t>(t) * kLoopCdSplits + threadIdx.x];
        s            = loop_cd_warp_merge(s);
        if (threadIdx.x == 0) {
            // p1 = 1 / sum, p2 = exp(second - first) / sum.
            const float margin =
                s.sum > 0.0F
                    ? fminf(1.0F, fmaxf(0.0F, (1.0F - expf(s.second - s.first)) / s.sum))
                    : 1.0F;
            weight = omega * (1.0F - margin);
        }
    }
    __syncthreads();
    const float w = weight;
    if (w == 0.0F) { return; }
    std::int32_t begin = 0, end = 0;
    loop_cd_piece(vocab, static_cast<std::int32_t>(blockIdx.x), begin, end);
    const std::size_t column = static_cast<std::size_t>(t) * vocab;
    for (std::int32_t i = begin + static_cast<std::int32_t>(threadIdx.x); i < end;
         i += kLoopCdThreads) {
        const float value = __bfloat162float(z[column + i]);
        z[column + i]     = __float2bfloat16_rn(
            value + w * (value - __bfloat162float(reference[column + i])));
    }
}

// out = bf16(x * g_to / g_from), one thread an element; a channel whose from-gain is zero writes
// zero.
__device__ __forceinline__ float loop_norm_gain(const void* weight, bool bf16, std::int32_t i,
                                                bool unit_offset) {
    const float w = bf16 ? __bfloat162float(static_cast<const __nv_bfloat16*>(weight)[i])
                         : static_cast<const float*>(weight)[i];
    return unit_offset ? 1.0F + w : w;
}

__launch_bounds__(kLoopColumnThreads) __global__ void norm_reweight_kernel(
    const __nv_bfloat16* x, const void* __restrict__ from, bool from_bf16,
    const void* __restrict__ to, bool to_bf16, bool unit_offset, std::int32_t hidden,
    std::int64_t count, __nv_bfloat16* out) {
    const std::int64_t index =
        static_cast<std::int64_t>(blockIdx.x) * kLoopColumnThreads + threadIdx.x;
    if (index >= count) { return; }
    const auto d     = static_cast<std::int32_t>(index % hidden);
    const float gain = loop_norm_gain(from, from_bf16, d, unit_offset);
    out[index]       = gain == 0.0F ? __float2bfloat16_rn(0.0F)
                                    : __float2bfloat16_rn(__bfloat162float(x[index]) *
                                                          (loop_norm_gain(to, to_bf16, d,
                                                                          unit_offset) /
                                                           gain));
}

} // namespace infernix::ops
