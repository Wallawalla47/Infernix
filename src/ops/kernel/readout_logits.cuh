#pragma once

// Implements: include/infernix/ops/readout_logits.h
// Match: contiguous FP32 [physical_rows,C] logits, I32 ids/counts, FP32 records and tile workspace.
// Algorithm assumptions: kernel 1 runs one 256-thread CTA per (tile, column), each thread holding kReadoutTile / 256 rows
// of the tile in registers; kernel 2 runs one 256-thread CTA per column that merges the column's tiles in tile order.

#include "infernix/ops/readout_logits.h"
#include "ops/common/warp.cuh"

#include <math_constants.h>

#include <climits>
#include <cstdint>

namespace infernix::ops {

inline constexpr int kReadoutBlock     = 256;

// One tile's summary: its maximum, the lowest row holding it and the sum of every other row's exp(l - maximum).
struct ReadoutTile {
    float maximum;
    std::int32_t row;
    double tail;
};
static_assert(sizeof(ReadoutTile) == 4 * kReadoutTileWords && alignof(ReadoutTile) == 8);

// Whether (a, ai) outranks (b, bi): the larger value, the lower row among equals. A total order on non-NaN values.
__device__ __forceinline__ bool readout_outranks(float a, std::int32_t ai, float b, std::int32_t bi) {
    return a > b || (a == b && ai < bi);
}

template <int Block>
__launch_bounds__(Block) __global__
    void readout_tile_kernel(const float* logits, const std::int32_t* counts, std::int32_t valid_rows,
                             std::int32_t physical_rows, ReadoutTile* tiles, std::int32_t tiles_per_column) {
    const std::int32_t column = static_cast<std::int32_t>(blockIdx.y);
    if (counts[column] < 0) { return; }
    const std::int32_t tile = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t base = tile * kReadoutTile;
    const float* values     = logits + static_cast<std::int64_t>(column) * physical_rows;

    constexpr int kPerThread = kReadoutTile / Block;
    static_assert(kReadoutTile % Block == 0);
    float x[kPerThread];
    float best         = -CUDART_INF_F;
    std::int32_t where = INT_MAX;
#pragma unroll
    for (int j = 0; j < kPerThread; ++j) {
        const std::int32_t row = base + j * Block + static_cast<std::int32_t>(threadIdx.x);
        x[j]                   = row < valid_rows ? values[row] : -CUDART_INF_F;
        if (row < valid_rows && readout_outranks(x[j], row, best, where)) {
            best  = x[j];
            where = row;
        }
    }
#pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        const float other_value        = __shfl_xor_sync(kFullWarpMask, best, offset);
        const std::int32_t other_where = __shfl_xor_sync(kFullWarpMask, where, offset);
        if (readout_outranks(other_value, other_where, best, where)) {
            best  = other_value;
            where = other_where;
        }
    }
    constexpr int kWarps = Block / kWarpSize;
    __shared__ float warp_value[kWarps];
    __shared__ std::int32_t warp_where[kWarps];
    __shared__ double warp_tail[kWarps];
    const int lane = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
    const int warp = static_cast<int>(threadIdx.x) / kWarpSize;
    if (lane == 0) {
        warp_value[warp] = best;
        warp_where[warp] = where;
    }
    __syncthreads();
    float tile_max         = warp_value[0];
    std::int32_t tile_row  = warp_where[0];
#pragma unroll
    for (int w = 1; w < kWarps; ++w) {
        if (readout_outranks(warp_value[w], warp_where[w], tile_max, tile_row)) {
            tile_max = warp_value[w];
            tile_row = warp_where[w];
        }
    }
    if (tile_row == INT_MAX) { tile_row = base; } // no comparable row (all NaN): the sum below is NaN

    // The tile's maximum row is the unit kept out of the sum, so a near-certain token keeps its relative accuracy.
    float local = 0.0f;
#pragma unroll
    for (int j = 0; j < kPerThread; ++j) {
        const std::int32_t row = base + j * Block + static_cast<std::int32_t>(threadIdx.x);
        if (row < valid_rows && row != tile_row) {
            local += x[j] == tile_max ? 1.0f : expf(x[j] - tile_max); // equal infinities would give NaN
        }
    }
    double sum = warp_sum<kWarpSize, double>(static_cast<double>(local));
    if (lane == 0) { warp_tail[warp] = sum; }
    __syncthreads();
    if (threadIdx.x == 0) {
        double tail = warp_tail[0];
#pragma unroll
        for (int w = 1; w < kWarps; ++w) { tail += warp_tail[w]; }
        tiles[static_cast<std::int64_t>(column) * tiles_per_column + tile] = {tile_max, tile_row, tail};
    }
}

template <int Block>
__launch_bounds__(Block) __global__
    void readout_merge_kernel(const float* logits, const std::int32_t* ids, const std::int32_t* counts,
                              std::int32_t valid_rows, std::int32_t physical_rows, const ReadoutTile* tiles,
                              std::int32_t tiles_per_column, float* records) {
    const std::int32_t column = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t n      = counts[column];
    if (n < 0) { return; }
    const ReadoutTile* mine = tiles + static_cast<std::int64_t>(column) * tiles_per_column;
    __shared__ double weight[kReadoutMaximumTiles];
    __shared__ float top_value;
    __shared__ std::int32_t top_tile;
    __shared__ double log_tail;
    if (threadIdx.x == 0) {
        // Tiles ascend in rows: the first of equal maxima holds the lowest row.
        float best        = mine[0].maximum;
        std::int32_t held = 0;
        for (std::int32_t t = 1; t < tiles_per_column; ++t) {
            if (mine[t].maximum > best) {
                best = mine[t].maximum;
                held = t;
            }
        }
        top_value = best;
        top_tile  = held;
    }
    __syncthreads();
    const float top = top_value;
    for (std::int32_t t = static_cast<std::int32_t>(threadIdx.x); t < tiles_per_column; t += Block) {
        const ReadoutTile tile = mine[t];
        weight[t] = t == top_tile ? tile.tail
                                  : (1.0 + tile.tail) * (tile.maximum == top ? 1.0
                                                                              : exp(static_cast<double>(tile.maximum) -
                                                                                    static_cast<double>(top)));
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        double tail = 0.0;
        for (std::int32_t t = 0; t < tiles_per_column; ++t) { tail += weight[t]; }
        log_tail = log1p(tail);
    }
    __syncthreads();
    float* record = records + static_cast<std::int64_t>(column) * kReadoutRecord;
    if (threadIdx.x == 0) {
        record[0] = static_cast<float>(-log_tail);
        record[1] = static_cast<float>(mine[top_tile].row);
    }
    const float* values = logits + static_cast<std::int64_t>(column) * physical_rows;
    for (std::int32_t i = static_cast<std::int32_t>(threadIdx.x); i < n; i += Block) {
        const std::int32_t id = ids[static_cast<std::int64_t>(column) * kReadoutIds + i];
        record[2 + i]         = id < 0 || id >= valid_rows
                                    ? CUDART_NAN_F
                                    : static_cast<float>((static_cast<double>(values[id]) - static_cast<double>(top)) - log_tail);
    }
}

} // namespace infernix::ops
