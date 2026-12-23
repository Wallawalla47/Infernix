// QSA block selection: multi-CTA scoring and exact radix selection (qsa_select.h,
// docs/maintainer/qwen3_8-flash-next-design.md §19.3.6 item 2).

#include "ops/qsa/qsa_select.h"

#include "ops/qsa/page_spaces.cuh"

#include "core/device.h"
#include "core/paged_kv_cache.h"
#include "core/pdl.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/packed_rows.cuh"
#include "ops/common/score_id_order.cuh"
#include "ops/kernel/paged_kv_address.cuh"

#include <cub/block/block_scan.cuh>
#include <cuda_bf16.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>

namespace infernix::ops::detail {
namespace {

using bf16   = __nv_bfloat16;

constexpr int kIndexDim       = 128;
constexpr unsigned kFullMask  = 0xFFFFFFFFU;
constexpr int kLanePartials   = kIndexDim / 32; // products each lane accumulates per dot

// Scoring: a warp step reads a step's pooled keys and, per column, reduce-scatters the step's blocks x
// kScoreHeadSlots lane partials of its dots. Rows of at most kScoreNarrowMaxBlocks blocks take steps of
// kScoreNarrowStepBlocks (candidates KG-03: the QSA attention op bench, BF16 KV, three rounds, selection time
// against 8-block steps at 1 / 2 / 4 / 8 columns: 8K -13.5 / -16.4 / -13.0 / -11.3 %, 16K -16.5 / -13.0 / -9.0 /
// -10.8 %, 32K -8.8 / -8.8 / -3.0 / -9.7 %, 64K level, 128K level / +8.0 / +1.8 / +5.8 %; 2-block steps no
// better at 8-16K and slower from 32K; 2026-11-04), longer rows kScoreStepBlocks. The same scores either way.
constexpr int kScoreThreads          = 256;
constexpr int kScoreWarps            = kScoreThreads / 32;
constexpr int kScoreCtasPerSm        = 2;
constexpr int kScoreStepBlocks       = 8;
constexpr int kScoreNarrowStepBlocks = 4;
constexpr int kScoreNarrowMaxBlocks  = 8192; // 32K tokens at the ratio 4
constexpr int kScoreHeadSlots        = 4;  // index heads (1..4; unused slots hold zero queries)
constexpr int kScoreTileColumns      = 16; // columns of one row scored from one key read

// Selection.
constexpr int kSelectThreads     = 512;
constexpr int kSelectWarps       = kSelectThreads / 32;
constexpr int kScoreBins         = 2048; // ordered score bits [30:20]: exponent and 3 mantissa bits
constexpr int kBinShift          = 20;
constexpr int kCandidateCapacity = 4096;
constexpr std::size_t kCandidateBytes = sizeof(std::uint64_t) * kCandidateCapacity;
constexpr int kMaxSlices         = 8;    // selection CTAs per column
constexpr int kSliceBlocks       = 4096; // selection: blocks per CTA at the largest context
constexpr int kWalkBatch         = 4;    // 128-score chunks each warp keeps in flight
static_assert(kScoreBins == 4 * kSelectThreads, "find_score_bin gives each thread four bins");

// A group is at most kMaxGroupTiles tiles (4,096 columns of one 4,096-column prompt row: one launch pair a chunk).
constexpr int kMaxGroupTiles = 256;
struct ScoreTiles {
    std::int32_t count = 0;
    std::uint16_t first[kMaxGroupTiles];  // first column, counted from the group's first
    std::uint8_t columns[kMaxGroupTiles]; // 1..kScoreTileColumns, all of one row
};

// ------------------------------------------------------------------------------------- scoring

// Same addressing as qsa.cu's pool and attention kernels: the pooled key of block b fills the R
// token slots of its block, slot_width = Di / R elements each.
// A page id's space is resolved (design §19.3.11): the pool's pooled plane or the spaces' array.
__device__ __forceinline__ const bf16* pooled_element(const bf16* pool, const QsaPageSpaces& spaces,
                                                      const std::int32_t* table, int token, int slot_width, int slot) {
    int page;
    const bf16* plane = qsa_pooled_plane(spaces, pool, table[token >> kPagedKVPageShift], page);
    return plane + static_cast<std::int64_t>(slot_width) * kPagedKVPageSize * page +
           static_cast<std::int64_t>(slot_width) * (token & kPagedKVPageMask) + slot;
}

// One butterfly stage at shuffle offset `Offset` over `Values` values: with more than one, lanes whose
// `Offset` bit is clear keep the lower half and the others the upper half, each kept value adding its
// partner lane's copy; with one, every lane adds its partner's copy. Either way own + partner, as
// warp_sum's `v += __shfl_xor_sync(v, Offset)`.
template <int Offset, int Values>
__device__ __forceinline__ void reduce_scatter_step(float* v, int lane) {
    if constexpr (Values > 1) {
        constexpr int Half = Values / 2;
        const bool upper   = (lane & Offset) != 0;
#pragma unroll
        for (int i = 0; i < Half; ++i) {
            const float keep = upper ? v[i + Half] : v[i];
            const float send = upper ? v[i] : v[i + Half];
            v[i]             = keep + __shfl_xor_sync(kFullMask, send, Offset);
        }
    } else {
        v[0] = v[0] + __shfl_xor_sync(kFullMask, v[0], Offset);
    }
}

// Lane l returns the 32-lane sum of its value l / (32 / N) (N of 32, 16 or 8 values), bitwise equal to
// warp_sum's result for that value (N - 1 + log2(32 / N) shuffles for N sums instead of 5 N). After the
// stages at offsets 16..o, each value lane l keeps is the sum over the lanes l ^ m, m a combination of
// those offsets, formed by exactly the additions the xor butterfly performs at lane l; the butterfly
// ends with that sum in every lane.
template <int N>
__device__ __forceinline__ float reduce_scatter(float (&v)[N], int lane) {
    static_assert(N == 32 || N == 16 || N == 8, "32, 16 or 8 values a lane");
    reduce_scatter_step<16, N>(v, lane);
    reduce_scatter_step<8, (N / 2 > 1 ? N / 2 : 1)>(v, lane);
    reduce_scatter_step<4, (N / 4 > 1 ? N / 4 : 1)>(v, lane);
    reduce_scatter_step<2, (N / 8 > 1 ? N / 8 : 1)>(v, lane);
    reduce_scatter_step<1, (N / 16 > 1 ? N / 16 : 1)>(v, lane);
    return v[0];
}

// Score steps of StepBlocks blocks a warp step (8, 4 or 2) over the tile's blocks, from step first_step: every
// StepBlocks gives the same scores, each block's dot being its lanes' partials summed in the butterfly's order.
template <int StepBlocks>
__device__ __forceinline__ void score_tile_steps(const float4 (&qs)[kScoreTileColumns][kScoreHeadSlots][32],
                                                 const int (&column_blocks)[kScoreTileColumns], int nc, int c0,
                                                 int tile_blocks, int first_step, int index_heads,
                                                 const bf16* __restrict__ pooled, const std::int32_t* table, int ratio,
                                                 float* __restrict__ scores, int score_stride,
                                                 const QsaPageSpaces& spaces) {
    static_assert(StepBlocks == 8 || StepBlocks == 4 || StepBlocks == 2, "8, 4 or 2 blocks a step");
    constexpr int kValues = StepBlocks * kScoreHeadSlots; // a lane's partials of one step's dots
    constexpr int kSpread = 32 / kValues;                 // lanes holding each value after the reduce-scatter
    const int steps       = (tile_blocks + StepBlocks - 1) / StepBlocks;
    const int warp = static_cast<int>(threadIdx.x) / 32, lane = static_cast<int>(threadIdx.x) % 32;
    const int slot_width = kIndexDim / ratio;
    int token_offset[kLanePartials], slot[kLanePartials];
#pragma unroll
    for (int j = 0; j < kLanePartials; ++j) {
        token_offset[j] = (lane + 32 * j) / slot_width;
        slot[j]         = (lane + 32 * j) % slot_width;
    }
    const bool block_in_page = ratio <= kPagedKVPageSize; // a block's tokens share one page
    const float scale        = rsqrtf(static_cast<float>(kIndexDim));
    for (int step = first_step + warp; step < steps; step += static_cast<int>(gridDim.x) * kScoreWarps) {
        const int b0 = step * StepBlocks;
        float key[StepBlocks][kLanePartials];
#pragma unroll
        for (int bb = 0; bb < StepBlocks; ++bb) {
            const int b = b0 + bb;
            if (b >= tile_blocks) {
#pragma unroll
                for (int j = 0; j < kLanePartials; ++j) { key[bb][j] = 0.0F; }
            } else if (block_in_page) {
                int local;
                const bf16* plane = qsa_pooled_plane(spaces, pooled, table[(ratio * b) >> kPagedKVPageShift], local);
                const std::int64_t page = static_cast<std::int64_t>(slot_width) * kPagedKVPageSize * local;
#pragma unroll
                for (int j = 0; j < kLanePartials; ++j) {
                    const int token = ratio * b + token_offset[j];
                    key[bb][j] = __bfloat162float(plane[page + static_cast<std::int64_t>(slot_width) *
                                                                   (token & kPagedKVPageMask) + slot[j]]);
                }
            } else {
#pragma unroll
                for (int j = 0; j < kLanePartials; ++j) {
                    key[bb][j] = __bfloat162float(
                        *pooled_element(pooled, spaces, table, ratio * b + token_offset[j], slot_width, slot[j]));
                }
            }
        }
        for (int c = 0; c < nc; ++c) {
            const int blocks = column_blocks[c];
            if (b0 >= blocks) { continue; } // warp-uniform: this column sees none of the step
            float4 q[kScoreHeadSlots];
#pragma unroll
            for (int h = 0; h < kScoreHeadSlots; ++h) { q[h] = qs[c][h][lane]; }
            // Value bb * 4 + h: this lane's partial of block b0 + bb, head h, accumulated in j order
            // from 0 like the one-warp-per-block kernel's `dot += q[h][lane + 32 j] * key[j]`.
            float v[kValues];
#pragma unroll
            for (int bb = 0; bb < StepBlocks; ++bb) {
#pragma unroll
                for (int h = 0; h < kScoreHeadSlots; ++h) {
                    float dot = 0.0F;
                    dot += q[h].x * key[bb][0];
                    dot += q[h].y * key[bb][1];
                    dot += q[h].z * key[bb][2];
                    dot += q[h].w * key[bb][3];
                    v[bb * kScoreHeadSlots + h] = dot;
                }
            }
            // Lanes kSpread (4 bb + h) .. + kSpread - 1 now hold head h's dot of block b0 + bb; heads join
            // in head order.
            const float relu  = fmaxf(reduce_scatter(v, lane), 0.0F);
            const float relu1 = __shfl_down_sync(kFullMask, relu, kSpread);
            const float relu2 = __shfl_down_sync(kFullMask, relu, 2 * kSpread);
            const float relu3 = __shfl_down_sync(kFullMask, relu, 3 * kSpread);
            const int b       = b0 + lane / (kScoreHeadSlots * kSpread);
            if (lane % (kScoreHeadSlots * kSpread) == 0 && b < blocks) {
                float score = 0.0F;
                score += relu;
                if (index_heads > 1) { score += relu1; }
                if (index_heads > 2) { score += relu2; }
                if (index_heads > 3) { score += relu3; }
                scores[static_cast<std::size_t>(c0 + c) * score_stride + b] = score * scale;
            }
        }
    }
}

// Grid (CTAs per tile, tiles). A tile is up to 16 consecutive columns of one row; its CTAs split the row's
// blocks in steps of kScoreNarrowStepBlocks blocks while the row has at most kScoreNarrowMaxBlocks blocks,
// else of kScoreStepBlocks, one step per warp at a time: the narrow steps put twice the warps on the short
// rows that leave most SMs idle (one step a warp), the wide ones shuffle less per block where every SM is
// busy. Each pooled key is read once per tile and scored for every column of the tile that sees it. With
// `clear`, the CTAs first zero `clear_words` words of selection state (histograms and arrival counters). A packed call's
// tile is a sequence, whose columns only the device knows (`packed`; the call is one group).
__global__ void __launch_bounds__(kScoreThreads, kScoreCtasPerSm)
    qsa_score_kernel(const bf16* __restrict__ index_q, int index_heads, const bf16* __restrict__ pooled,
                     const std::int32_t* __restrict__ tables, int table_stride,
                     const std::int32_t* __restrict__ table_rows, const std::int32_t* __restrict__ positions,
                     int width, int ratio, int top_blocks, int group_begin, const ScoreTiles tiles,
                     float* __restrict__ scores, int score_stride, std::uint32_t* __restrict__ clear,
                     int clear_words, QsaPageSpaces spaces, const PackedColumns packed) {
    pdl::enter_streaming();
    if (clear != nullptr) {
        const std::int64_t ctas = static_cast<std::int64_t>(gridDim.x) * gridDim.y;
        const std::int64_t cta  = static_cast<std::int64_t>(blockIdx.y) * gridDim.x + blockIdx.x;
        const int begin         = static_cast<int>(clear_words * cta / ctas);
        const int end           = static_cast<int>(clear_words * (cta + 1) / ctas);
        for (int i = begin + static_cast<int>(threadIdx.x); i < end; i += kScoreThreads) { clear[i] = 0; }
    }
    __shared__ float4 qs[kScoreTileColumns][kScoreHeadSlots][32]; // lane l: q[h][l + 32 j], j = 0..3
    __shared__ int column_blocks[kScoreTileColumns];
    const int tile = static_cast<int>(blockIdx.y);
    const int c0 = packed.first != nullptr ? packed.first[tile] : tiles.first[tile];
    const int nc = packed.first != nullptr ? packed.first[tile + 1] - c0 : tiles.columns[tile];
    const int t0 = group_begin + c0;
    int tile_blocks = 0;
    for (int c = 0; c < nc; ++c) { tile_blocks = max(tile_blocks, (positions[t0 + c] + 1) / ratio); }
    const bool narrow    = tile_blocks <= kScoreNarrowMaxBlocks;
    const int step       = narrow ? kScoreNarrowStepBlocks : kScoreStepBlocks;
    const int steps      = (tile_blocks + step - 1) / step;
    const int first_step = static_cast<int>(blockIdx.x) * kScoreWarps;
    if (tile_blocks <= top_blocks || first_step >= steps) {
        pdl::trigger_dependents();
        return; // every column of the tile is dense, or this CTA has no step
    }
    if (static_cast<int>(threadIdx.x) < nc) {
        column_blocks[threadIdx.x] = (positions[t0 + static_cast<int>(threadIdx.x)] + 1) / ratio;
    }
    for (int i = static_cast<int>(threadIdx.x); i < nc * kScoreHeadSlots * kIndexDim; i += kScoreThreads) {
        const int c = i / (kScoreHeadSlots * kIndexDim), h = (i / kIndexDim) % kScoreHeadSlots, d = i % kIndexDim;
        const float value =
            h < index_heads
                ? __bfloat162float(index_q[(static_cast<std::size_t>(t0 + c) * index_heads + h) * kIndexDim + d])
                : 0.0F;
        reinterpret_cast<float*>(&qs[c][h][d % 32])[d / 32] = value;
    }
    __syncthreads();
    const std::int32_t* table = tables + static_cast<std::int64_t>(table_rows[t0 / width]) * table_stride;
    if (narrow) {
        score_tile_steps<kScoreNarrowStepBlocks>(qs, column_blocks, nc, c0, tile_blocks, first_step, index_heads,
                                                 pooled, table, ratio, scores, score_stride, spaces);
    } else {
        score_tile_steps<kScoreStepBlocks>(qs, column_blocks, nc, c0, tile_blocks, first_step, index_heads, pooled,
                                           table, ratio, scores, score_stride, spaces);
    }
    pdl::trigger_dependents();
}

// --------------------------------------------------------------------------- wide rows: the screen
//
// Prompt rows (width >= kWideMinWidth) score every block on the tensor cores, A(t, b) = scale * sum_h relu(acc_h),
// acc_h the BF16 m16n8k16 MMA dot of index_q_h(t) and block b's pooled key accumulated in FP32 (any order), and the
// selection decides by the exact FP32 scores S of the blocks A cannot place (select_screened): the ids and counts are
// the exact selection's, bit for bit. (infernix_qsa_attention_bench --select-only, W 4,096, RTX 5090, 2026-12-07: a
// call at 32K / 64K / 128K context 983 / 2,141 / 4,341 us with the FP32 register-tiled exact scores it replaced, 482 /
// 850 / 1,516 us screened; 8K equal. Qwen4-35B-A3B ~120K-token prompts +7.3 % prefill.)
//
// The bound |A - S| <= e(t) = kScreenError * scale * Q(t) * K + kScreenFloor, Q(t) = sum_h |q_h(t)|_2, K the largest
// |k_b|_2 the row's columns see (qsa_key_norm_kernel). Both dots sum the same products, each exact in FP32 (BF16 x
// BF16). S's chain (4 terms a lane, then the 5-level butterfly) errs by at most gamma_9 sum|p| (u = 2^-24); the MMA's
// 8 k-steps each add 16 products to its accumulator, a step erring by at most 17 x 2^-23 of its operands' magnitude
// sum (at most sum|p|) if the tensor core keeps at least 24 significant bits when it aligns them: 136 x 2^-23 sum|p|
// < 2^-15.9 sum|p| in all, and sum|p| <= |q_h| |k| (Cauchy-Schwarz). ReLU is 1-Lipschitz; the head sums and the
// scale multiply round in both (at most 5 u each of at most scale sum_h |q_h| |k|): |A - S| < 2^-15.5 scale Q K.
// kScreenError = 2^-12 keeps 11x of that; kScreenFloor covers subnormal products flushed (at most 128 x 2^-126 a dot).
constexpr int kWideMinWidth    = 2 * kScoreTileColumns; // rows this narrow keep qsa_score_kernel
constexpr int kScreenPairs     = 2;   // tiles a CTA: each key tile read once for 128 query rows (as NInfer's indexer)
constexpr int kScreenThreads   = 128 * kScreenPairs; // warps 4g .. 4g + 3 score tile g, warp w columns 4w .. 4w + 3
constexpr int kScreenKeys      = 64;  // blocks per key tile
constexpr int kScreenRows      = kScoreTileColumns * kScoreHeadSlots; // 64 query rows (column, head) a tile
constexpr int kScreenStages    = 2;
constexpr int kScreenCtasPerSm = 2;
// The tiles' queries, whose space the key stages reuse once the A fragments are in registers (32 KiB).
constexpr std::size_t kScreenSharedBytes =
    sizeof(bf16) * kIndexDim *
    static_cast<std::size_t>(std::max(kScreenPairs * kScreenRows, kScreenStages * kScreenKeys));
// (One tile a CTA, 48 KiB with the stages beside the queries, measured 1,921 us at 128K against 1,554 for two.)
constexpr int kScreenNormSlices = 128;      // qsa_key_norm_kernel CTAs a row
constexpr float kScreenError    = 0x1p-12F;
constexpr float kScreenFloor    = 0x1p-96F;
static_assert(kScreenThreads / 32 * 4 == kScoreTileColumns * kScreenPairs, "four warps a tile, four columns a warp");

__device__ __forceinline__ int screen_swizzle(int row, int d) { return d ^ ((row & 7) << 3); }

// Element i (0 or the last) of a one- or two-element array, without a dynamic index (which puts it in local memory).
template <int N>
__device__ __forceinline__ int pick(const int (&a)[N], int i) { return N == 1 || i == 0 ? a[0] : a[N - 1]; }

// Block b's pooled key: 128 contiguous BF16 (its R tokens share a page: the wide route's condition).
__device__ __forceinline__ const bf16* screen_key(const bf16* pooled, const QsaPageSpaces& spaces,
                                                  const std::int32_t* table, int ratio, int b) {
    const int slot_width = kIndexDim / ratio;
    int local;
    const bf16* plane = qsa_pooled_plane(spaces, pooled, table[(ratio * b) >> kPagedKVPageShift], local);
    return plane + static_cast<std::int64_t>(slot_width) * kPagedKVPageSize * local +
           static_cast<std::int64_t>(slot_width) * ((ratio * b) & kPagedKVPageMask);
}

// Grid (CTAs per tile pair, ceil(tiles / kScreenPairs)), kScreenThreads threads, kScreenSharedBytes. Warps
// 4g .. 4g + 3 score tile kScreenPairs y + g, reading each key tile once for both tiles; two tiles of different rows
// take one pass each over their own keys. `clear` / `clear_words`: the group's selection state, zeroed across the grid.
__global__ void __launch_bounds__(kScreenThreads, kScreenCtasPerSm)
    qsa_screen_kernel(const bf16* __restrict__ index_q, int index_heads, const bf16* __restrict__ pooled,
                      const std::int32_t* __restrict__ tables, int table_stride,
                      const std::int32_t* __restrict__ table_rows, const std::int32_t* __restrict__ positions,
                      int width, int ratio, int top_blocks, int group_begin, const ScoreTiles tiles,
                      float* __restrict__ scores, int score_stride, std::uint32_t* __restrict__ clear,
                      int clear_words, QsaPageSpaces spaces) {
    constexpr int kRows = kScreenRows * kScreenPairs;
    pdl::enter_streaming();
    const int tid = static_cast<int>(threadIdx.x);
    if (clear != nullptr) {
        const std::int64_t ctas = static_cast<std::int64_t>(gridDim.x) * gridDim.y;
        const std::int64_t cta  = static_cast<std::int64_t>(blockIdx.y) * gridDim.x + blockIdx.x;
        const int begin         = static_cast<int>(clear_words * cta / ctas);
        const int end           = static_cast<int>(clear_words * (cta + 1) / ctas);
        for (int i = begin + tid; i < end; i += kScreenThreads) { clear[i] = 0; }
    }
    extern __shared__ __align__(16) unsigned char screen_shared[];
    bf16* qs = reinterpret_cast<bf16*>(screen_shared);         // [kRows][128], swizzled
    bf16* ks = qs; // [stage][kScreenKeys][128], swizzled: the queries' space, once A is in registers
    __shared__ int column_blocks[kScoreTileColumns * kScreenPairs];

    int c0[kScreenPairs], nc[kScreenPairs], row_of[kScreenPairs], blocks_of[kScreenPairs];
    int cta_blocks = 0;
#pragma unroll
    for (int g = 0; g < kScreenPairs; ++g) {
        const int tile = static_cast<int>(blockIdx.y) * kScreenPairs + g;
        c0[g]          = tile < tiles.count ? tiles.first[tile] : 0;
        nc[g]          = tile < tiles.count ? tiles.columns[tile] : 0;
        row_of[g]      = (group_begin + c0[g]) / width;
        blocks_of[g]   = 0;
        for (int c = 0; c < nc[g]; ++c) {
            blocks_of[g] = max(blocks_of[g], (positions[group_begin + c0[g] + c] + 1) / ratio);
        }
        cta_blocks = max(cta_blocks, blocks_of[g]);
    }
    if (cta_blocks <= top_blocks || static_cast<int>(blockIdx.x) >= (cta_blocks + kScreenKeys - 1) / kScreenKeys) {
        pdl::trigger_dependents();
        return; // every column is dense, or this CTA has no key tile
    }
    // One pass over the keys when the tiles share a row, else one a tile.
    const bool joint = nc[kScreenPairs - 1] == 0 || row_of[0] == row_of[kScreenPairs - 1];
    if (tid < kScoreTileColumns * kScreenPairs) {
        const int g = tid / kScoreTileColumns, c = tid % kScoreTileColumns;
        column_blocks[tid] = c < pick(nc, g) ? (positions[group_begin + pick(c0, g) + c] + 1) / ratio : 0;
    }
    for (int i = tid; i < kRows * 16; i += kScreenThreads) {
        const int row = i / 16, d = (i % 16) * 8, g = row / kScreenRows;
        const int c = (row % kScreenRows) / kScoreHeadSlots, h = row % kScoreHeadSlots;
        bf16* dst = qs + row * kIndexDim + screen_swizzle(row, d);
        if (c < pick(nc, g) && h < index_heads) {
            cp_async<16, Cache::cg>(
                dst, index_q + (static_cast<std::size_t>(group_begin + pick(c0, g) + c) * index_heads + h) * kIndexDim + d);
        } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0U, 0U, 0U, 0U);
        }
    }
    const int warp = tid / 32, lane = tid % 32, group = warp / 4, wg = warp % 4;
    const int my_c0 = pick(c0, group), my_nc = pick(nc, group);
    const float scale = rsqrtf(static_cast<float>(kIndexDim));
    // The warp's A fragments (16 rows x 128) stay in registers for every key tile; they are read before the key
    // stages overwrite the queries.
    unsigned af[8][4];
    cp_commit();
    cp_wait<0>();
    __syncthreads();
    {
        const int row = warp * 16 + (lane & 15), offset = (lane >> 4) * 8;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            ldmatrix_x4(af[s][0], af[s][1], af[s][2], af[s][3],
                        smem_addr(qs + row * kIndexDim + screen_swizzle(row, s * 16 + offset)));
        }
    }
    __syncthreads();
    const int passes = joint ? 1 : kScreenPairs;
    for (int pass = 0; pass < passes; ++pass) {
        const int tile_blocks = joint ? cta_blocks : pick(blocks_of, pass);
        const int key_tiles   = (tile_blocks + kScreenKeys - 1) / kScreenKeys;
        if (tile_blocks <= top_blocks || static_cast<int>(blockIdx.x) >= key_tiles) { continue; } // CTA-uniform
        const bool active = joint || group == pass;                                                // warp-uniform
        const std::int32_t* table =
            tables + static_cast<std::int64_t>(table_rows[joint ? row_of[0] : pick(row_of, pass)]) * table_stride;
        auto load_keys = [&](int key_tile, int stage) {
            bf16* base = ks + stage * kScreenKeys * kIndexDim;
            for (int i = tid; i < kScreenKeys * 16; i += kScreenThreads) {
                const int row = i / 16, d = (i % 16) * 8, b = key_tile * kScreenKeys + row;
                bf16* dst = base + row * kIndexDim + screen_swizzle(row, d);
                if (b < tile_blocks) {
                    cp_async<16, Cache::cg>(dst, screen_key(pooled, spaces, table, ratio, b) + d);
                } else {
                    *reinterpret_cast<uint4*>(dst) = make_uint4(0U, 0U, 0U, 0U);
                }
            }
        };
        int key_tile = static_cast<int>(blockIdx.x);
        load_keys(key_tile, 0);
        cp_commit();
        cp_wait<0>();
        __syncthreads();
        for (int iteration = 0; key_tile < key_tiles; key_tile += static_cast<int>(gridDim.x), ++iteration) {
            const int stage = iteration & 1;
            const int next  = key_tile + static_cast<int>(gridDim.x);
            if (next < key_tiles) { load_keys(next, stage ^ 1); }
            cp_commit();
            const bf16* kb = ks + stage * kScreenKeys * kIndexDim;
            if (active) {
                float acc[8][4];
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) { acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0F; }
#pragma unroll
                for (int s = 0; s < 8; ++s) {
#pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        const int row = nt * 8 + (lane & 7);
                        unsigned b0, b1;
                        ldmatrix_x2(b0, b1,
                                    smem_addr(kb + row * kIndexDim + screen_swizzle(row, s * 16 + ((lane >> 3) & 1) * 8)));
                        mma_bf16(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3], af[s][0], af[s][1], af[s][2],
                                 af[s][3], b0, b1);
                    }
                }
                // Row r = lane / 4 (+ 8 for j >= 2) of the warp's 16: column r / 4, head r % 4; lanes 4 and 8 apart
                // hold one column's heads.
                const int b_tile = key_tile * kScreenKeys;
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        float v[2];
#pragma unroll
                        for (int k = 0; k < 2; ++k) {
                            v[k] = fmaxf(acc[nt][2 * half + k], 0.0F);
                            v[k] += __shfl_xor_sync(kFullMask, v[k], 4);
                            v[k] += __shfl_xor_sync(kFullMask, v[k], 8);
                            v[k] *= scale;
                        }
                        const int col = 4 * wg + (lane >> 4) + 2 * half;
                        const int kb0 = nt * 8 + 2 * (lane & 3);
                        const int b   = b_tile + kb0;
                        if ((lane & 12) == 0 && col < my_nc) {
                            const int blocks = column_blocks[group * kScoreTileColumns + col];
                            float* out       = scores + static_cast<std::size_t>(my_c0 + col) * score_stride + b;
                            if (b + 1 < blocks) {
                                *reinterpret_cast<float2*>(out) = make_float2(v[0], v[1]);
                            } else if (b < blocks) {
                                out[0] = v[0];
                            }
                        }
                    }
                }
            }
            cp_wait<0>();
            __syncthreads();
        }
    }
    pdl::trigger_dependents();
}

// Grid (kScreenNormSlices, rows of the call), 256 threads: partial (row r, slice s) = the largest |k_b|_2 (rounded
// up; +inf for a non-finite key) over slice s of the blocks row r's columns see, or 0 for a row with no screened
// column. The screened selection's bound takes the row's largest.
__global__ void __launch_bounds__(256)
    qsa_key_norm_kernel(const bf16* __restrict__ pooled, const std::int32_t* __restrict__ tables, int table_stride,
                        const std::int32_t* __restrict__ table_rows, const std::int32_t* __restrict__ positions,
                        int width, int ratio, int top_blocks, QsaPageSpaces spaces, float* __restrict__ partials) {
    pdl::enter();
    __shared__ int row_blocks;
    __shared__ float best_of[8];
    const int tid = static_cast<int>(threadIdx.x), lane = tid % 32, warp = tid / 32;
    const int r = static_cast<int>(blockIdx.y), s = static_cast<int>(blockIdx.x);
    if (tid == 0) { row_blocks = 0; }
    __syncthreads();
    int n = 0;
    for (int i = tid; i < width; i += 256) { n = max(n, (positions[static_cast<std::size_t>(r) * width + i] + 1) / ratio); }
    atomicMax(&row_blocks, n);
    __syncthreads();
    n = row_blocks;
    float best = 0.0F;
    if (n > top_blocks) {
        const std::int32_t* table = tables + static_cast<std::int64_t>(table_rows[r]) * table_stride;
        const int begin = static_cast<int>(static_cast<std::int64_t>(n) * s / kScreenNormSlices);
        const int end   = static_cast<int>(static_cast<std::int64_t>(n) * (s + 1) / kScreenNormSlices);
        // Four blocks a warp in flight (the table read, then the key's, are dependent loads).
        constexpr int kUnroll = 4;
        for (int first = begin + warp; first < end; first += 8 * kUnroll) {
            uint2 raw[kUnroll];
#pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
                const int b = first + 8 * u;
                raw[u]      = b < end ? *reinterpret_cast<const uint2*>(screen_key(pooled, spaces, table, ratio, b) + 4 * lane)
                                      : make_uint2(0U, 0U);
            }
#pragma unroll
            for (int u = 0; u < kUnroll; ++u) {
                const float v0 = __uint_as_float(raw[u].x << 16), v1 = __uint_as_float(raw[u].x & 0xFFFF0000U);
                const float v2 = __uint_as_float(raw[u].y << 16), v3 = __uint_as_float(raw[u].y & 0xFFFF0000U);
                float sum = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
                for (int o = 16; o > 0; o >>= 1) { sum += __shfl_xor_sync(kFullMask, sum, o); }
                float norm = __fsqrt_ru(sum);
                if (!isfinite(norm)) { norm = INFINITY; }
                best = fmaxf(best, norm);
            }
        }
    }
    for (int o = 16; o > 0; o >>= 1) { best = fmaxf(best, __shfl_xor_sync(kFullMask, best, o)); }
    if (lane == 0) { best_of[warp] = best; }
    __syncthreads();
    if (tid == 0) {
        float m = 0.0F;
        for (int w = 0; w < 8; ++w) { m = fmaxf(m, best_of[w]); }
        partials[static_cast<std::size_t>(r) * kScreenNormSlices + s] = m;
    }
}

// ----------------------------------------------------------------------------------- selection

struct SelectShared {
    using Scan = cub::BlockScan<int, kSelectThreads>;
    typename Scan::TempStorage scan;
    unsigned radix[256];
    int pick_digit, pick_above, pick_count; // radix_threshold's digit
    int bin, bin_above, bin_count;          // the score bin holding the top-th score
    unsigned candidates;                    // keys appended to this CTA's candidate buffer
    unsigned long long and_key, or_key;     // over this CTA's share of the bin's keys
    int last;                               // this CTA arrived last at its column
    int sure, band, band_sure;              // select_screened: selected by A alone, the band, its candidates past it
    unsigned long long top_key;             // select_screened: the top-th highest A's key
    float key_max_of[kSelectWarps];         // select_screened: each warp's share of the row's largest key norm
};

// Scores are non-negative (a sum of ReLUs times a positive scale), so the ordered bits' top bit is
// set and bits [30:20] order the bins like the scores.
__device__ __forceinline__ int score_bin(float score) {
    return static_cast<int>((ordered_score_bits(score) >> kBinShift) & (kScoreBins - 1));
}

// First block of slice s of S over n blocks; multiples of 4 so float4 loads stay aligned.
__host__ __device__ __forceinline__ int slice_begin(int n, int s, int slices) {
    if (s >= slices) { return n; }
    return static_cast<int>((static_cast<std::int64_t>(n) * s / slices) & ~std::int64_t{3});
}

// Walks scores [lo, hi) of a column (lo a multiple of 4) in chunks of 128, each warp one chunk at
// a time with kWalkBatch chunks' loads in flight. Lane l sees scores base..base+3, base = lo +
// 128 chunk + 4 l; `valid` masks those < hi. Calls are warp-uniform.
template <class Visit>
__device__ __forceinline__ void walk_scores(const float* column, int lo, int hi, Visit&& visit) {
    const int lane = static_cast<int>(threadIdx.x) % 32, warp = static_cast<int>(threadIdx.x) / 32;
    const int chunks = (hi - lo + 127) / 128;
    for (int first = warp; first < chunks; first += kSelectWarps * kWalkBatch) {
        float4 v[kWalkBatch];
#pragma unroll
        for (int u = 0; u < kWalkBatch; ++u) {
            const int base = lo + (first + u * kSelectWarps) * 128 + 4 * lane;
            v[u] = base < hi ? *reinterpret_cast<const float4*>(column + base) : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
        }
#pragma unroll
        for (int u = 0; u < kWalkBatch; ++u) {
            const int chunk = first + u * kSelectWarps;
            if (chunk >= chunks) { break; }
            const int base     = lo + chunk * 128 + 4 * lane;
            const int left     = hi - base;
            const unsigned ok  = left >= 4 ? 0xFU : left > 0 ? (1U << left) - 1 : 0U;
            visit(chunk, base, v[u], ok);
        }
    }
}

// Lanes 8m..8m+7 hold four flags each of scores 32m..32m+31 of a chunk; lane 8m returns the word.
__device__ __forceinline__ unsigned chunk_word(unsigned nibble, int lane) {
    unsigned word = nibble << (4 * (lane & 7));
    word |= __shfl_xor_sync(kFullMask, word, 1);
    word |= __shfl_xor_sync(kFullMask, word, 2);
    word |= __shfl_xor_sync(kFullMask, word, 4);
    return word;
}

__device__ __forceinline__ void score_histogram(const float* column, int lo, int hi, unsigned* hist) {
    walk_scores(column, lo, hi, [&](int, int, float4 v, unsigned ok) {
        const float s[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            if ((ok >> k) & 1U) { atomicAdd(hist + score_bin(s[k]), 1U); }
        }
    });
}

// The bin holding the top-th highest score: sh.bin, the count above it and its own count.
__device__ void find_score_bin(const unsigned* hist, int top_blocks, SelectShared& sh) {
    const int tid = static_cast<int>(threadIdx.x);
    int count[4], local = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        count[k] = static_cast<int>(hist[kScoreBins - 1 - 4 * tid - k]);
        local += count[k];
    }
    int above = 0;
    SelectShared::Scan(sh.scan).ExclusiveSum(local, above);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (above < top_blocks && top_blocks <= above + count[k]) {
            sh.bin       = kScoreBins - 1 - 4 * tid - k;
            sh.bin_above = above;
            sh.bin_count = count[k];
        }
        above += count[k];
    }
    __syncthreads();
}

// One pass over scores [lo, hi): scores above the bin set their bit in `bitmap` (word w holds
// scores lo + 32 w ..), the bin's scores append their order keys to `candidates` (up to
// kCandidateCapacity; `count` counts them all) and fold into sh.and_key / sh.or_key.
__device__ void filter_scores(const float* column, int lo, int hi, int bin, unsigned* bitmap,
                              std::uint64_t* candidates, unsigned* count, SelectShared& sh) {
    const int lane              = static_cast<int>(threadIdx.x) % 32;
    unsigned long long and_key  = ~0ULL, or_key = 0;
    walk_scores(column, lo, hi, [&](int chunk, int base, float4 v, unsigned ok) {
        const float s[4] = {v.x, v.y, v.z, v.w};
        unsigned above = 0, inside = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            if ((ok >> k) & 1U) {
                const int b = score_bin(s[k]);
                above |= static_cast<unsigned>(b > bin) << k;
                inside |= static_cast<unsigned>(b == bin) << k;
            }
        }
        const unsigned word = chunk_word(above, lane);
        if ((lane & 7) == 0) { bitmap[chunk * 4 + lane / 8] = word; }
        const int mine = __popc(inside);
        if (__any_sync(kFullMask, mine != 0)) {
            int inclusive = mine;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int other = __shfl_up_sync(kFullMask, inclusive, o);
                if (lane >= o) { inclusive += other; }
            }
            unsigned start = 0;
            if (lane == 31) { start = atomicAdd(count, static_cast<unsigned>(inclusive)); }
            start    = __shfl_sync(kFullMask, start, 31);
            int slot = static_cast<int>(start) + inclusive - mine;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                if ((inside >> k) & 1U) {
                    const std::uint64_t key = score_id_order_key(s[k], base + k);
                    if (slot < kCandidateCapacity) { candidates[slot] = key; }
                    ++slot;
                    and_key &= key;
                    or_key |= key;
                }
            }
        }
    });
    const unsigned and_hi = __reduce_and_sync(kFullMask, static_cast<unsigned>(and_key >> 32));
    const unsigned and_lo = __reduce_and_sync(kFullMask, static_cast<unsigned>(and_key));
    const unsigned or_hi  = __reduce_or_sync(kFullMask, static_cast<unsigned>(or_key >> 32));
    const unsigned or_lo  = __reduce_or_sync(kFullMask, static_cast<unsigned>(or_key));
    if (lane == 0) {
        atomicAnd(&sh.and_key, (static_cast<unsigned long long>(and_hi) << 32) | and_lo);
        atomicOr(&sh.or_key, (static_cast<unsigned long long>(or_hi) << 32) | or_lo);
    }
}

// Keys of the candidate buffer.
struct CandidateKeys {
    const std::uint64_t* keys;
    int count;
    template <class F>
    __device__ __forceinline__ void for_each(F&& f) const {
        for (int i = static_cast<int>(threadIdx.x); i < count; i += kSelectThreads) { f(keys[i]); }
    }
};

// Keys of the bin's scores, read from the column (when the bin exceeds the candidate buffer).
struct BinKeys {
    const float* column;
    int n;
    int bin;
    template <class F>
    __device__ __forceinline__ void for_each(F&& f) const {
        walk_scores(column, 0, n, [&](int, int base, float4 v, unsigned ok) {
            const float s[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (((ok >> k) & 1U) && score_bin(s[k]) == bin) { f(score_id_order_key(s[k], base + k)); }
            }
        });
    }
};

// Warp 0: the digit holding the `remaining`-th highest key among sh.radix's 256 bins.
__device__ __forceinline__ void choose_digit(SelectShared& sh, int remaining) {
    const int lane = static_cast<int>(threadIdx.x);
    int count[8], local = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        count[k] = static_cast<int>(sh.radix[255 - 8 * lane - k]);
        local += count[k];
    }
    int inclusive = local;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int other = __shfl_up_sync(kFullMask, inclusive, o);
        if (lane >= o) { inclusive += other; }
    }
    int above = inclusive - local;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (above < remaining && remaining <= above + count[k]) {
            sh.pick_digit = 255 - 8 * lane - k;
            sh.pick_above = above;
            sh.pick_count = count[k];
        }
        above += count[k];
    }
}

// The `needed`-th highest of a set of distinct 64-bit keys, as a threshold T: exactly `needed` keys
// of the set are >= T. Radix select, 8 bits a pass from the highest bit in which the keys differ
// (and_keys / or_keys over the set), stopping once a digit's keys are all taken. Block-wide.
template <class Keys>
__device__ std::uint64_t radix_threshold(const Keys& keys, int needed, std::uint64_t and_keys,
                                         std::uint64_t or_keys, SelectShared& sh) {
    const std::uint64_t differ = and_keys ^ or_keys;
    if (differ == 0) { return or_keys; } // a single key
    const int top        = 63 - __clzll(static_cast<long long>(differ));
    std::uint64_t mask   = top == 63 ? 0 : ~((std::uint64_t{2} << top) - 1); // bits every key shares
    std::uint64_t prefix = or_keys & mask;
    int remaining        = needed;
    int high             = top;
    for (;;) {
        const int low             = high >= 7 ? high - 7 : 0;
        const unsigned digit_mask = (2U << (high - low)) - 1;
        for (int i = static_cast<int>(threadIdx.x); i < 256; i += kSelectThreads) { sh.radix[i] = 0; }
        __syncthreads();
        keys.for_each([&](std::uint64_t key) {
            if ((key & mask) == prefix) {
                atomicAdd(&sh.radix[static_cast<unsigned>(key >> low) & digit_mask], 1U);
            }
        });
        __syncthreads();
        if (threadIdx.x < 32) { choose_digit(sh, remaining); }
        __syncthreads();
        remaining -= sh.pick_above;
        const bool done = sh.pick_count == remaining || low == 0;
        prefix |= static_cast<std::uint64_t>(sh.pick_digit) << low;
        mask |= static_cast<std::uint64_t>(digit_mask) << low;
        __syncthreads(); // every thread has read sh.pick_* before the next pass or caller reuses sh
        if (done) { return prefix; }
        high = low - 1;
    }
}

// Writes id_base + (bit positions of words[0..nwords)) in ascending order to out. Block-wide.
__device__ void compact_words(const unsigned* words, int nwords, int id_base, std::int32_t* out,
                              SelectShared& sh) {
    const int per   = (nwords + kSelectThreads - 1) / kSelectThreads;
    const int begin = min(nwords, static_cast<int>(threadIdx.x) * per);
    const int end   = min(nwords, begin + per);
    int local       = 0;
    for (int w = begin; w < end; ++w) { local += __popc(words[w]); }
    int offset = 0;
    SelectShared::Scan(sh.scan).ExclusiveSum(local, offset);
    for (int w = begin; w < end; ++w) {
        unsigned bits = words[w];
        while (bits != 0) {
            out[offset++] = id_base + 32 * w + (__ffs(static_cast<int>(bits)) - 1);
            bits &= bits - 1;
        }
    }
}

// The column's selection from its complete histogram (dynamic_smem[0, kScoreBins words), every
// thread past the barrier that completed it): finds the bin, filters the column (bitmap above the
// bin, candidates in it), selects the candidates by radix and writes the ids in ascending order.
__device__ void select_from_histogram(const float* column, int n, int top_blocks, unsigned char* dynamic_smem,
                                      std::int32_t* out, SelectShared& sh) {
    const auto* hist = reinterpret_cast<const unsigned*>(dynamic_smem);
    if (threadIdx.x == 0) {
        sh.candidates = 0;
        sh.and_key    = ~0ULL;
        sh.or_key     = 0;
    }
    __syncthreads();
    find_score_bin(hist, top_blocks, sh);
    const int bin = sh.bin, needed = top_blocks - sh.bin_above, in_bin = sh.bin_count;
    auto* candidates = reinterpret_cast<std::uint64_t*>(dynamic_smem); // the histogram is read
    auto* bitmap     = reinterpret_cast<unsigned*>(dynamic_smem + kCandidateBytes);
    filter_scores(column, 0, n, bin, bitmap, candidates, &sh.candidates, sh);
    __syncthreads();
    const bool buffered = in_bin <= kCandidateCapacity;
    const std::uint64_t and_key = sh.and_key, or_key = sh.or_key;
    const std::uint64_t threshold = buffered ? radix_threshold(CandidateKeys{candidates, in_bin}, needed, and_key, or_key, sh)
                                             : radix_threshold(BinKeys{column, n, bin}, needed, and_key, or_key, sh);
    if (buffered) {
        for (int i = static_cast<int>(threadIdx.x); i < in_bin; i += kSelectThreads) {
            const std::uint64_t key = candidates[i];
            if (key >= threshold) {
                const int id = id_from_order_key(key);
                atomicOr(bitmap + id / 32, 1U << (id % 32));
            }
        }
    } else {
        const int lane = static_cast<int>(threadIdx.x) % 32;
        walk_scores(column, 0, n, [&](int chunk, int base, float4 v, unsigned ok) {
            const float s[4] = {v.x, v.y, v.z, v.w};
            unsigned chosen  = 0;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (((ok >> k) & 1U) && score_bin(s[k]) == bin && score_id_order_key(s[k], base + k) >= threshold) {
                    chosen |= 1U << k;
                }
            }
            const unsigned word = chunk_word(chosen, lane);
            if ((lane & 7) == 0) { bitmap[chunk * 4 + lane / 8] |= word; }
        });
    }
    __syncthreads();
    compact_words(bitmap, (n + 31) / 32, 0, out, sh);
}

// ---- the screened selection (QX1)

// What the screened selection reads besides the scores: the exact arithmetic's operands and the bound's key norms.
struct ScreenArgs {
    const bf16* index_q        = nullptr;
    int index_heads            = 0;
    const bf16* pooled         = nullptr;
    const std::int32_t* tables = nullptr;
    int table_stride           = 0;
    const std::int32_t* table_rows = nullptr;
    int width                  = 0;
    QsaPageSpaces spaces;
    const float* norms         = nullptr; // [rows][kScreenNormSlices], qsa_key_norm_kernel
};

// Block b's exact score for the column whose FP32 queries are q ([heads][128]): one warp, every lane gets it. The
// arithmetic of the one-CTA-per-column kernel the selection replaced (and qsa_score_kernel's, bitwise): lane l
// accumulates q[h][l + 32 j] * k[l + 32 j] over j = 0..3 from 0, the warp's xor butterfly (16, 8, 4, 2, 1) adds the
// lanes, the heads' ReLUs add in head order to 0 and the sum is multiplied by rsqrtf(Di).
__device__ __forceinline__ float exact_score(const ScreenArgs& a, const float* q, const std::int32_t* table, int ratio,
                                             int b) {
    const int lane = static_cast<int>(threadIdx.x) % 32, slot_width = kIndexDim / ratio;
    float key[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int d = lane + 32 * j;
        key[j] = __bfloat162float(*pooled_element(a.pooled, a.spaces, table, ratio * b + d / slot_width, slot_width,
                                                  d % slot_width));
    }
    float score = 0.0F;
    for (int h = 0; h < a.index_heads; ++h) {
        float dot = 0.0F;
#pragma unroll
        for (int j = 0; j < 4; ++j) { dot += q[h * kIndexDim + lane + 32 * j] * key[j]; }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) { dot += __shfl_xor_sync(kFullMask, dot, o); }
        score += fmaxf(dot, 0.0F);
    }
    return score * rsqrtf(static_cast<float>(kIndexDim));
}

// Rescoring the whole column in place with the exact arithmetic, then the exact selection (a non-finite bound, or a
// band past the candidate buffer). Block-wide.
__device__ void select_exact_column(float* column, int n, int top_blocks, unsigned char* dynamic_smem, std::int32_t* out,
                                    SelectShared& sh, const ScreenArgs& a, const float* q, const std::int32_t* table,
                                    int ratio) {
    const int warp = static_cast<int>(threadIdx.x) / 32, lane = static_cast<int>(threadIdx.x) % 32;
    for (int b = warp; b < n; b += kSelectWarps) {
        const float s = exact_score(a, q, table, ratio, b);
        if (lane == 0) { column[b] = s; }
    }
    auto* hist = reinterpret_cast<unsigned*>(dynamic_smem);
    __syncthreads();
    for (int i = static_cast<int>(threadIdx.x); i < kScoreBins; i += kSelectThreads) { hist[i] = 0; }
    __syncthreads();
    score_histogram(column, 0, n, hist);
    __syncthreads();
    select_from_histogram(column, n, top_blocks, dynamic_smem, out, sh);
}

// Screen scores in [lo, hi) of a column, as order keys (when the candidates exceed the buffer).
struct RangeKeys {
    const float* column;
    int n;
    float lo, hi;
    template <class F>
    __device__ __forceinline__ void for_each(F&& f) const {
        walk_scores(column, 0, n, [&](int, int base, float4 v, unsigned ok) {
            const float s[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (((ok >> k) & 1U) && s[k] >= lo && s[k] < hi) { f(score_id_order_key(s[k], base + k)); }
            }
        });
    }
};

// The screened selection of column t (n blocks) from its complete histogram of screen scores A, |A - S| <= e. Let
// T be the top-th highest A (by key). A block with A > T + 2e is in the exact top: S > T + e, and a block ranking
// above it has S' > T + e, so A' > T, which fewer than `top` blocks have. A block with A < T - 2e is not: S < T - e
// and the `top` blocks with A >= T have S >= T - e. The rest, the band, is rescored exactly and the remaining
// places go to its highest exact keys, so the ids equal select_from_histogram's on the exact scores. T is found as
// the exact route finds its threshold, over the candidates [bin_lo - 2e, bin_hi + 2e) of the bin holding it (every
// block at or past the upper edge is above T + 2e, none below the lower edge reaches T - 2e). T is a candidate and
// in the band, so the band holds at least the remaining places (at least one).
// dynamic_smem: the histogram, then the candidates, then the band (in their buffer); the bitmap: select_from_histogram's
// layout and size. q, head_norms: [kScoreHeadSlots * kIndexDim] and [kScoreHeadSlots] floats of shared memory.
__device__ void select_screened(float* column, int n, int top_blocks, unsigned char* dynamic_smem, std::int32_t* out,
                                SelectShared& sh, const ScreenArgs& a, int t, int ratio, float* q, float* head_norms) {
    const int tid = static_cast<int>(threadIdx.x), lane = tid % 32, warp = tid / 32;
    const int row = t / a.width;
    const std::int32_t* table = a.tables + static_cast<std::int64_t>(a.table_rows[row]) * a.table_stride;
    // The column's FP32 queries and their norms; the row's largest key norm.
    for (int i = tid; i < kScoreHeadSlots * kIndexDim; i += kSelectThreads) {
        const int h = i / kIndexDim;
        q[i] = h < a.index_heads ? __bfloat162float(a.index_q[static_cast<std::size_t>(t) * a.index_heads * kIndexDim + i])
                                 : 0.0F;
    }
    __syncthreads();
    if (warp < kScoreHeadSlots) {
        float sum = 0.0F;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float v = q[warp * kIndexDim + lane + 32 * j];
            sum = fmaf(v, v, sum);
        }
        for (int o = 16; o > 0; o >>= 1) { sum += __shfl_xor_sync(kFullMask, sum, o); }
        if (lane == 0) { head_norms[warp] = __fsqrt_ru(sum); }
    }
    {
        float m = 0.0F;
        for (int s = tid; s < kScreenNormSlices; s += kSelectThreads) {
            m = fmaxf(m, a.norms[static_cast<std::size_t>(row) * kScreenNormSlices + s]);
        }
        for (int o = 16; o > 0; o >>= 1) { m = fmaxf(m, __shfl_xor_sync(kFullMask, m, o)); }
        if (lane == 0) { sh.key_max_of[warp] = m; }
    }
    __syncthreads();
    float key_max = 0.0F;
    for (int w = 0; w < kSelectWarps; ++w) { key_max = fmaxf(key_max, sh.key_max_of[w]); }
    float qn = 0.0F;
    for (int h = 0; h < kScoreHeadSlots; ++h) { qn = __fadd_ru(qn, head_norms[h]); }
    const float scale = rsqrtf(static_cast<float>(kIndexDim));
    const float e     = __fadd_ru(__fmul_ru(__fmul_ru(__fmul_ru(kScreenError, scale), qn), key_max), kScreenFloor);
    const float e2    = __fmul_ru(2.0F, e);
    if (!isfinite(e2) || !isfinite(qn)) {
        select_exact_column(column, n, top_blocks, dynamic_smem, out, sh, a, q, table, ratio);
        return;
    }

    const auto* hist = reinterpret_cast<const unsigned*>(dynamic_smem);
    if (tid == 0) {
        sh.candidates = 0;
        sh.and_key    = ~0ULL;
        sh.or_key     = 0;
        sh.sure       = 0;
    }
    __syncthreads();
    find_score_bin(hist, top_blocks, sh);
    const int bin      = sh.bin;
    const float bin_lo = __uint_as_float(static_cast<unsigned>(bin) << kBinShift);
    const float bin_hi = bin + 1 < kScoreBins ? __uint_as_float(static_cast<unsigned>(bin + 1) << kBinShift) : INFINITY;
    const float lo     = __fsub_rd(bin_lo, e2), hi = __fadd_ru(bin_hi, e2);
    auto* candidates   = reinterpret_cast<std::uint64_t*>(dynamic_smem); // the histogram is read (find_score_bin's barrier)
    auto* band         = candidates;
    auto* bitmap       = reinterpret_cast<unsigned*>(dynamic_smem + kCandidateBytes);
    // Pass 1: blocks at or past `hi` are selected; [lo, hi) are the candidates.
    {
        unsigned long long and_key = ~0ULL, or_key = 0;
        int above_count = 0;
        walk_scores(column, 0, n, [&](int chunk, int base, float4 v, unsigned ok) {
            const float s[4] = {v.x, v.y, v.z, v.w};
            unsigned above = 0, inside = 0;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                if ((ok >> k) & 1U) {
                    above |= static_cast<unsigned>(s[k] >= hi) << k;
                    inside |= static_cast<unsigned>(s[k] >= lo && s[k] < hi) << k;
                }
            }
            above_count += __popc(above);
            const unsigned word = chunk_word(above, lane);
            if ((lane & 7) == 0) { bitmap[chunk * 4 + lane / 8] = word; }
            const int mine = __popc(inside);
            if (__any_sync(kFullMask, mine != 0)) {
                int inclusive = mine;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const int other = __shfl_up_sync(kFullMask, inclusive, o);
                    if (lane >= o) { inclusive += other; }
                }
                unsigned start = 0;
                if (lane == 31) { start = atomicAdd(&sh.candidates, static_cast<unsigned>(inclusive)); }
                start    = __shfl_sync(kFullMask, start, 31);
                int slot = static_cast<int>(start) + inclusive - mine;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    if ((inside >> k) & 1U) {
                        const std::uint64_t key = score_id_order_key(s[k], base + k);
                        if (slot < kCandidateCapacity) { candidates[slot] = key; }
                        ++slot;
                        and_key &= key;
                        or_key |= key;
                    }
                }
            }
        });
        for (int o = 16; o > 0; o >>= 1) { above_count += __shfl_xor_sync(kFullMask, above_count, o); }
        const unsigned and_hi = __reduce_and_sync(kFullMask, static_cast<unsigned>(and_key >> 32));
        const unsigned and_lo = __reduce_and_sync(kFullMask, static_cast<unsigned>(and_key));
        const unsigned or_hi  = __reduce_or_sync(kFullMask, static_cast<unsigned>(or_key >> 32));
        const unsigned or_lo  = __reduce_or_sync(kFullMask, static_cast<unsigned>(or_key));
        if (lane == 0) {
            atomicAdd(&sh.sure, above_count);
            atomicAnd(&sh.and_key, (static_cast<unsigned long long>(and_hi) << 32) | and_lo);
            atomicOr(&sh.or_key, (static_cast<unsigned long long>(or_hi) << 32) | or_lo);
        }
    }
    __syncthreads();
    const int count    = static_cast<int>(sh.candidates);
    const int needed   = top_blocks - sh.sure;
    const bool buffered = count <= kCandidateCapacity;
    const std::uint64_t and_key = sh.and_key, or_key = sh.or_key;
    const std::uint64_t threshold = buffered ? radix_threshold(CandidateKeys{candidates, count}, needed, and_key, or_key, sh)
                                             : radix_threshold(RangeKeys{column, n, lo, hi}, needed, and_key, or_key, sh);
    // The threshold is a prefix (its bits below the last digit taken are zero), not a key: T is the smallest of the
    // `needed` candidate keys at or above it, the top-th highest A itself.
    if (tid == 0) { sh.top_key = ~0ULL; }
    __syncthreads();
    auto take_min = [&](std::uint64_t key) {
        if (key >= threshold) { atomicMin(&sh.top_key, static_cast<unsigned long long>(key)); }
    };
    if (buffered) {
        CandidateKeys{candidates, count}.for_each(take_min);
    } else {
        RangeKeys{column, n, lo, hi}.for_each(take_min);
    }
    __syncthreads();
    const float T       = score_from_order_key(sh.top_key);
    const float band_lo = __fsub_rd(T, e2), band_hi = __fadd_ru(T, e2);
    // Pass 2 over the candidates: past band_hi selected, [band_lo, band_hi] into the band (ids for now). The band
    // fills the candidate buffer from its start: in rounds of kSelectThreads candidates, each read before the round
    // writes, a slot is below the candidates classified so far.
    if (tid == 0) {
        sh.band      = 0;
        sh.band_sure = 0;
    }
    __syncthreads();
    auto classify = [&](std::uint64_t key) {
        const float s = score_from_order_key(key);
        const int id  = id_from_order_key(key);
        if (s > band_hi) {
            atomicOr(bitmap + id / 32, 1U << (id % 32));
            atomicAdd(&sh.band_sure, 1);
        } else if (s >= band_lo) {
            const int slot = atomicAdd(&sh.band, 1);
            if (slot < kCandidateCapacity) { band[slot] = static_cast<std::uint64_t>(id); }
        }
    };
    if (buffered) {
        for (int first = 0; first < count; first += kSelectThreads) { // block-uniform
            const int i             = first + tid;
            const std::uint64_t key = i < count ? candidates[i] : 0;
            __syncthreads();
            if (i < count) { classify(key); }
        }
    } else {
        RangeKeys{column, n, lo, hi}.for_each(classify);
    }
    __syncthreads();
    const int m = sh.band, needed2 = needed - sh.band_sure;
    if (m > kCandidateCapacity) {
        __syncthreads();
        select_exact_column(column, n, top_blocks, dynamic_smem, out, sh, a, q, table, ratio);
        return;
    }
    // The band's exact keys.
    if (tid == 0) {
        sh.and_key = ~0ULL;
        sh.or_key  = 0;
    }
    __syncthreads();
    for (int i = warp; i < m; i += kSelectWarps) {
        const int id   = static_cast<int>(band[i]);
        const float s  = exact_score(a, q, table, ratio, id);
        if (lane == 0) {
            const std::uint64_t key = score_id_order_key(s, id);
            band[i]                 = key;
            atomicAnd(&sh.and_key, key);
            atomicOr(&sh.or_key, key);
        }
    }
    __syncthreads();
    const std::uint64_t threshold2 = radix_threshold(CandidateKeys{band, m}, needed2, sh.and_key, sh.or_key, sh);
    for (int i = tid; i < m; i += kSelectThreads) {
        const std::uint64_t key = band[i];
        if (key >= threshold2) {
            const int id = id_from_order_key(key);
            atomicOr(bitmap + id / 32, 1U << (id % 32));
        }
    }
    __syncthreads();
    compact_words(bitmap, (n + 31) / 32, 0, out, sh);
}

// Grid (slices, columns of the group). Each CTA adds the histogram of its slice of the column into
// the column's global histogram (zeroed by the score kernel); the last CTA to arrive selects the
// column from it. Screened (wide rows): `scores` holds qsa_screen_kernel's A and the selection is select_screened's
// (which may rescore a column in place).
template <bool Screened>
__global__ void __launch_bounds__(kSelectThreads)
    qsa_select_global_kernel(const std::int32_t* __restrict__ positions, int ratio, int top_blocks,
                             int group_begin, float* __restrict__ scores, int score_stride,
                             unsigned* __restrict__ histograms, unsigned* __restrict__ arrivals,
                             std::int32_t* __restrict__ selected, std::int32_t* __restrict__ counts,
                             const ScreenArgs screen) {
    pdl::enter();
    extern __shared__ __align__(16) unsigned char dynamic_smem[];
    __shared__ SelectShared sh;
    __shared__ float screen_q[Screened ? kScoreHeadSlots * kIndexDim : 1];
    __shared__ float screen_norms[kScoreHeadSlots];
    const int c = static_cast<int>(blockIdx.y), t = group_begin + c;
    const int slice = static_cast<int>(blockIdx.x), slices = static_cast<int>(gridDim.x);
    const int n = (positions[t] + 1) / ratio;
    if (n <= top_blocks) {
        if (slice == 0 && threadIdx.x == 0) { counts[t] = -1; }
        return;
    }
    float* column = scores + static_cast<std::size_t>(c) * score_stride;
    auto* hist    = reinterpret_cast<unsigned*>(dynamic_smem); // [kScoreBins], then candidates
    std::int32_t* out = selected + static_cast<std::size_t>(t) * top_blocks;
    auto select = [&] {
        if constexpr (Screened) {
            select_screened(column, n, top_blocks, dynamic_smem, out, sh, screen, t, ratio, screen_q, screen_norms);
        } else {
            select_from_histogram(column, n, top_blocks, dynamic_smem, out, sh);
        }
        if (threadIdx.x == 0) { counts[t] = top_blocks; }
    };
    for (int i = static_cast<int>(threadIdx.x); i < kScoreBins; i += kSelectThreads) { hist[i] = 0; }
    __syncthreads();
    score_histogram(column, slice_begin(n, slice, slices), slice_begin(n, slice + 1, slices), hist);
    __syncthreads();
    if (slices == 1) { // the CTA's histogram is the column's: no global histogram, arrival or clear
        select();
        return;
    }
    unsigned* column_hist = histograms + static_cast<std::size_t>(c) * kScoreBins;
    for (int i = static_cast<int>(threadIdx.x); i < kScoreBins; i += kSelectThreads) {
        if (hist[i] != 0) { atomicAdd(column_hist + i, hist[i]); }
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) { sh.last = atomicAdd(arrivals + c, 1U) + 1 == static_cast<unsigned>(slices); }
    __syncthreads();
    if (sh.last == 0) { return; }
    __threadfence();

    for (int i = static_cast<int>(threadIdx.x); i < kScoreBins; i += kSelectThreads) { hist[i] = __ldcg(column_hist + i); }
    select();
}

// ------------------------------------------------------------------------------------------ host

void require(bool condition, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string("qsa select: ") + message); }
}

int ceil_div(std::int64_t a, std::int64_t b) { return static_cast<int>((a + b - 1) / b); }

std::size_t align256(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

int multiprocessors() {
    static const int count = [] {
        int device = 0, value = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        CUDA_CHECK(cudaDeviceGetAttribute(&value, cudaDevAttrMultiProcessorCount, device));
        return value;
    }();
    return count;
}

// The screen's CTAs a tile pair: those that minimize waves x key tiles a CTA (whole waves of the SMs' slots; fewer
// CTAs on a tie). Splitting for about 8 waves with at least 8 key tiles a CTA left each group's grid at ~1.5 waves
// (~512 CTAs on 340 slots at the scores budget); this rule measured 6-15 % faster at 4,096 columns (8K-128K) and
// 3-40 % at 64 and 512 (bench/ops/qsa_attention_bench.cu --select-only, RTX 5090, 2026-12-07), but only +0.13 % end
// to end on ~120K prompts (default route, 2 of 3). Same bits.
int screen_ctas_a_pair(int pairs, int key_tiles, int sms) {
    const std::int64_t slots = std::int64_t{kScreenCtasPerSm} * sms;
    int ctas                 = 1;
    for (std::int64_t c = 1, best = -1; c <= key_tiles; ++c) {
        const std::int64_t cost = std::int64_t{ceil_div(std::int64_t{pairs} * c, slots)} * ceil_div(key_tiles, c);
        if (best < 0 || cost < best) {
            best = cost;
            ctas = static_cast<int>(c);
        }
    }
    return ctas;
}

// Scratch: the FP32 scores of a group of columns (one row of `stride` floats each) and the selection state of
// the groups that split a column across CTAs (at most kQsaSelectGroupColumns columns, see qsa_select).
// The scores region holds the larger of kQsaSelectGroupColumns columns and kScoreBudgetBytes of rows at
// max_context's stride: a call whose positions are bounded (QsaBatch::context_bound) has a shorter stride and so
// a larger group in the same region. 64 MiB with a 512-column state (larger groups, sliced selection) measured 2-7 %
// faster than 32 MiB at 64K-128K (6 % at 8K, 2 % slower at 32K; 4,096 columns) in the selection alone but -0.05 % end
// to end on ~120K prompts (default route, 1 of 3 faster, 2026-12-07): not worth 32 MiB more workspace a lane.
constexpr std::size_t kScoreBudgetBytes = std::size_t{32} << 20;

struct Layout {
    std::int32_t state_columns = 0; // columns the state covers
    std::size_t scores = 0, state = 0, norms = 0, total = 0;
};

std::int32_t score_stride(const QsaGeometry& g, std::int32_t context) {
    return (context / g.ratio + 1 + 31) / 32 * 32;
}

Layout layout(const QsaGeometry& g, std::int32_t columns, std::int32_t max_context) {
    Layout l;
    l.state_columns        = std::min(columns, kQsaSelectGroupColumns);
    const std::size_t row  = sizeof(float) * static_cast<std::size_t>(score_stride(g, max_context));
    l.scores = align256(std::max(row * static_cast<std::size_t>(l.state_columns),
                                 std::min(row * static_cast<std::size_t>(columns), kScoreBudgetBytes)));
    // One arrival counter per column, then kScoreBins histogram words per column.
    l.state = align256(sizeof(std::uint32_t) * static_cast<std::size_t>(l.state_columns) * (1 + kScoreBins));
    // The screened route's key-norm partials: kScreenNormSlices a row, rows of at least kWideMinWidth columns.
    l.norms = align256(sizeof(float) * kScreenNormSlices * static_cast<std::size_t>(ceil_div(columns, kWideMinWidth)));
    l.total = l.scores + l.state + l.norms;
    return l;
}

// What a call scores per group: the rows' stride, from the positions' bound when the host gives one, and the columns
// a group holds (the scores region at that stride).
struct CallPlan {
    std::int32_t context = 0, stride = 0, capacity = 0;
};

CallPlan plan_call(const QsaGeometry& g, const Layout& l, std::int32_t columns, std::int32_t max_context,
                   std::int32_t context_bound) {
    CallPlan p;
    p.context  = context_bound > 0 ? std::min(context_bound, max_context) : max_context;
    p.stride   = score_stride(g, p.context);
    p.capacity = static_cast<std::int32_t>(
        std::min<std::size_t>(static_cast<std::size_t>(columns), l.scores / (sizeof(float) * static_cast<std::size_t>(p.stride))));
    return p;
}

// The tiles of the group starting at column `begin`: at most `limit` columns and kMaxGroupTiles tiles; `covered`
// receives the columns they hold.
ScoreTiles score_tiles(std::int32_t begin, std::int32_t limit, std::int32_t width, std::int32_t& covered) {
    ScoreTiles tiles;
    std::int32_t c = 0;
    while (c < limit && tiles.count < kMaxGroupTiles) {
        const std::int32_t t       = begin + c;
        const std::int32_t row_end = (t / width + 1) * width;
        const std::int32_t n       = std::min({kScoreTileColumns, limit - c, row_end - t});
        tiles.first[tiles.count]   = static_cast<std::uint16_t>(c);
        tiles.columns[tiles.count] = static_cast<std::uint8_t>(n);
        ++tiles.count;
        c += n;
    }
    covered = c;
    return tiles;
}

// Opts a kernel into `bytes` of dynamic shared memory where that and its static shared memory pass the default 48 KiB
// (the default limit covers both: a dynamic size just under 48 KiB, Qwen4-35B-A3B's selection at a 518,592-token
// context, failed its launch without the opt-in). `reserved`: the largest size already set, per device (the attribute
// is the device context's). The setting is serialized, so the attribute and the mark only rise together: two callers
// that both saw an old mark could otherwise set the larger size first and the smaller last, leaving a mark above the
// attribute and a later launch refused (RX-1400).
constexpr int kReservedDevices = 16;
using ReservedMarks            = std::array<std::atomic<std::size_t>, kReservedDevices>;

std::mutex g_reserve_mutex;

template <class Kernel>
void reserve_shared(Kernel kernel, std::size_t bytes, ReservedMarks& marks) {
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    require(device >= 0 && device < kReservedDevices, "QSA selection supports devices 0-15");
    std::atomic<std::size_t>& reserved = marks[static_cast<std::size_t>(device)];
    if (bytes <= reserved.load(std::memory_order_acquire)) { return; }
    const std::lock_guard<std::mutex> lock(g_reserve_mutex);
    if (bytes <= reserved.load(std::memory_order_relaxed)) { return; }
    cudaFuncAttributes attributes{};
    CUDA_CHECK(cudaFuncGetAttributes(&attributes, kernel));
    if (bytes + attributes.sharedSizeBytes > 48 * 1024) {
        int limit = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
        require(bytes + attributes.sharedSizeBytes <= static_cast<std::size_t>(limit),
                "max_context needs more shared memory than a CTA has");
        CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes)));
    }
    reserved.store(bytes, std::memory_order_release);
}

ReservedMarks g_global_reserved{};
ReservedMarks g_screened_reserved{};
ReservedMarks g_screen_reserved{};

} // namespace

std::size_t qsa_select_scratch_bytes(const QsaGeometry& geometry, std::int32_t columns, std::int32_t max_context) {
    require(columns > 0 && max_context > 0 && geometry.ratio > 0, "columns and max_context must be positive");
    return layout(geometry, columns, max_context).total;
}

QsaSelectScores qsa_select_scores(const void* scratch, const QsaGeometry& geometry, std::int32_t max_context,
                                  const QsaBatch& batch) {
    const std::int32_t columns = batch.batch * batch.width;
    const Layout l             = layout(geometry, columns, max_context);
    const CallPlan plan        = plan_call(geometry, l, columns, max_context, batch.context_bound);
    std::int32_t begin = 0, covered = 0, last = 0;
    while (begin < columns) {
        last = begin;
        (void)score_tiles(begin, std::min(plan.capacity, columns - begin), batch.width, covered);
        begin += covered;
    }
    return {static_cast<const float*>(scratch), plan.stride, last};
}

void qsa_select(const Tensor& index_q, const Tensor& pooled_pages, const QsaBatch& batch,
                const QsaGeometry& geometry, std::int32_t max_context, void* scratch,
                std::size_t scratch_bytes, const QsaSelectOutput& output, cudaStream_t stream,
                const QsaPageSpaces& spaces) {
    const std::int32_t columns = batch.batch * batch.width;
    require(geometry.index_head_dim == kIndexDim && geometry.index_heads >= 1 &&
                geometry.index_heads <= kScoreHeadSlots && geometry.ratio > 1 && kIndexDim % geometry.ratio == 0 &&
                geometry.budget > 0 && geometry.budget % geometry.ratio == 0,
            "unsupported geometry");
    require(columns > 0 && index_q.data != nullptr && index_q.dtype == DType::BF16 && index_q.is_contiguous() &&
                index_q.ne[0] == kIndexDim && index_q.ne[1] == geometry.index_heads && index_q.ne[2] == columns,
            "index queries disagree with the batch");
    require(pooled_pages.data != nullptr && pooled_pages.dtype == DType::BF16 && pooled_pages.is_contiguous() &&
                pooled_pages.ne[0] == kIndexDim / geometry.ratio,
            "pooled pages must be the layer's BF16 plane");
    require(output.selected != nullptr && output.counts != nullptr, "selection outputs are missing");
    require(batch.context_bound >= 0, "context_bound is negative");
    const Layout l = layout(geometry, columns, max_context);
    require(scratch != nullptr && scratch_bytes >= l.total, "scratch is too small");
    const CallPlan plan = plan_call(geometry, l, columns, max_context, batch.context_bound);
    static_assert(kQsaPackedColumns <= kScoreTileColumns && kQsaPackedColumns <= kQsaSelectGroupColumns);
    if (batch.packed != nullptr) {
        require_packed_rows(*batch.packed, columns, columns, "qsa_select");
        require(batch.width == 1 && columns <= kQsaPackedColumns, "a packed call holds at most 16 columns of width 1");
    }

    const std::int32_t top_blocks = geometry.budget / geometry.ratio;
    // Blocks of the longest column (every column's position + 1 is at most plan.context): the grids and the
    // selection's bitmap are sized by them.
    const std::int32_t max_blocks = plan.context / geometry.ratio;
    auto* base                    = static_cast<unsigned char*>(scratch);
    auto* scores                  = reinterpret_cast<float*>(base);
    auto* state                   = reinterpret_cast<std::uint32_t*>(base + l.scores);
    auto* arrivals                = state;
    auto* histograms              = state + l.state_columns;
    // The score kernel zeroes the arrival counters and the histograms of a group whose columns split across CTAs.
    const int clear_words = l.state_columns * (1 + kScoreBins);

    // Dynamic shared memory: candidates (aliasing the histogram) and the column bitmap.
    const std::size_t smem = kCandidateBytes + sizeof(unsigned) * 4 * static_cast<std::size_t>(ceil_div(max_blocks + 1, 128));
    reserve_shared(qsa_select_global_kernel<false>, smem, g_global_reserved);

    const auto* index      = static_cast<const bf16*>(index_q.data);
    const auto* pooled     = static_cast<const bf16*>(pooled_pages.data);
    const auto* tables     = static_cast<const std::int32_t*>(batch.block_tables.data);
    const int table_stride = static_cast<int>(batch.block_tables.ne[0]);
    const auto* rows       = static_cast<const std::int32_t*>(batch.table_rows.data);
    const auto* positions  = static_cast<const std::int32_t*>(batch.positions.data);
    const int sms          = multiprocessors();
    // The most steps a row takes: narrow steps up to kScoreNarrowMaxBlocks blocks, wide ones past them.
    const int max_steps = std::max(ceil_div(std::min(max_blocks + 1, kScoreNarrowMaxBlocks), kScoreNarrowStepBlocks),
                                   ceil_div(max_blocks + 1, kScoreStepBlocks));
    // Wide rows are screened on the tensor cores (select_screened) when a block's key is 16-byte aligned in one page.
    const bool screened = batch.width >= kWideMinWidth && geometry.ratio <= kPagedKVPageSize &&
                          (kIndexDim / geometry.ratio) % 8 == 0;
    ScreenArgs screen;
    if (screened) {
        reserve_shared(qsa_screen_kernel, kScreenSharedBytes, g_screen_reserved);
        reserve_shared(qsa_select_global_kernel<true>, smem, g_screened_reserved);
        screen = {index,  geometry.index_heads, pooled, tables, table_stride, rows, batch.width, spaces,
                  reinterpret_cast<const float*>(base + l.scores + l.state)};
        CUDA_CHECK(pdl::launch_consumer({dim3(kScreenNormSlices, static_cast<unsigned>(batch.batch)), dim3(256), 0, stream},
                                        qsa_key_norm_kernel, pooled, tables, table_stride, rows, positions, batch.width,
                                        geometry.ratio, top_blocks, spaces,
                                        reinterpret_cast<float*>(base + l.scores + l.state)));
    }
    // Groups of plan.capacity columns (fewer where a tile limit ends one): bit-identical for every grouping, since a
    // column's scores and selection depend on nothing else. A group of at most kQsaSelectGroupColumns columns may
    // split each column across CTAs (the state holds that many); a larger one gives each column a CTA.
    int screen_pairs = -1, screen_ctas = 1;
    for (std::int32_t begin = 0, n = 0; begin < columns; begin += n) {
        ScoreTiles tiles = score_tiles(begin, std::min(plan.capacity, columns - begin), batch.width, n);
        if (batch.packed != nullptr) { tiles.count = batch.packed->sequences; } // in one group, which holds the call
        // Fixed 2 or 4 slices a column (measured with a 512-column state, 2026-12-07) were slower than this rule at 512
        // columns (8K: +10 / +18 %) and mixed at 4,096 (128K: -3 / +2 %).
        const int slices =
            n > l.state_columns
                ? 1
                : std::clamp(std::min(ceil_div(max_blocks, kSliceBlocks), ceil_div(std::int64_t{4} * sms, n)), 1, kMaxSlices);
        std::uint32_t* clear = slices > 1 ? state : nullptr;
        const dim3 select_grid(static_cast<unsigned>(slices), static_cast<unsigned>(n));
        if (screened) {
            const int pairs     = ceil_div(tiles.count, kScreenPairs);
            const int key_tiles = ceil_div(max_blocks + 1, kScreenKeys);
            // key_tiles is the call's; groups past the first repeat their pair count but for the last.
            if (pairs != screen_pairs) {
                screen_pairs = pairs;
                screen_ctas  = screen_ctas_a_pair(pairs, key_tiles, sms);
            }
            const int ctas = screen_ctas;
            CUDA_CHECK(pdl::launch_consumer({dim3(static_cast<unsigned>(ctas), static_cast<unsigned>(pairs)),
                                             dim3(kScreenThreads), kScreenSharedBytes, stream},
                                            qsa_screen_kernel, index, geometry.index_heads, pooled, tables,
                                            table_stride, rows, positions, batch.width, geometry.ratio, top_blocks,
                                            begin, tiles, scores, plan.stride, clear, clear_words, spaces));
            CUDA_CHECK(pdl::launch_consumer({select_grid, dim3(kSelectThreads), smem, stream},
                                            qsa_select_global_kernel<true>, positions, geometry.ratio, top_blocks,
                                            begin, scores, plan.stride, histograms, arrivals, output.selected,
                                            output.counts, screen));
            continue;
        }
        const int ctas = std::clamp(ceil_div(std::int64_t{kScoreCtasPerSm} * sms, tiles.count), 1,
                                    std::max(1, ceil_div(max_steps, kScoreWarps)));
        CUDA_CHECK(pdl::launch_consumer({dim3(static_cast<unsigned>(ctas), static_cast<unsigned>(tiles.count)),
                                         dim3(kScoreThreads), 0, stream},
                                        qsa_score_kernel, index, geometry.index_heads, pooled, tables, table_stride,
                                        rows, positions, batch.width, geometry.ratio, top_blocks, begin, tiles, scores,
                                        plan.stride, clear, clear_words, spaces, PackedColumns::of(batch.packed)));
        CUDA_CHECK(pdl::launch_consumer({select_grid, dim3(kSelectThreads), smem, stream},
                                        qsa_select_global_kernel<false>, positions, geometry.ratio, top_blocks, begin,
                                        scores, plan.stride, histograms, arrivals, output.selected, output.counts,
                                        ScreenArgs{}));
    }
}

} // namespace infernix::ops::detail
