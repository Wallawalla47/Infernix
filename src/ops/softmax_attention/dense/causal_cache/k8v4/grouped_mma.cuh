#pragma once
#include "core/pdl.cuh"
#include "ops/softmax_attention/dense/causal_cache/k8v4/operands.h"
#include "ops/kv_cache/fp8_e4m3_row_codec.cuh"
#include "ops/kv_cache/kv_window.cuh"
#include "ops/kv_cache/nvfp4_group16_codec.cuh"
#include "ops/softmax_attention/dense/causal_cache/k8v4/schedule.cuh"
#include "ops/softmax_attention/common/causal_partition.h"
#include "ops/softmax_attention/common/causal_epilogue.cuh"
#include "ops/softmax_attention/common/causal_softmax.cuh"
#include "ops/softmax_attention/common/causal_tree.cuh"

namespace infernix::ops::detail {
// Rotated FP8 Q/K use native FP8 MMA. Rotated NVFP4 V widens to FP16 for FP32 PV accumulation.
//
// With a window (kv_window.cuh) a pass reads its keys either from their INT8-G64 slots or from their codes, and a tile
// that holds both kinds takes a pass of each. A slot pass scores on INT8 Tensor Cores, with Q's INT8-G64 form and the K
// and V rows in the place of the codes (without Schedule::kStagedSlots the loader warps read the V rows from the slots
// while the producer warps run QK). A slot that holds another position is replaced by the row's codes (K's as the
// INT8-G64 row of its decoded codes).
template <class Geometry, class Schedule, bool MultiBatch, bool Masked, class CacheInput,
          bool ParallelQueries = false, bool Tree = false>
__launch_bounds__(Schedule::kThreads, Schedule::kMinBlocks) __global__
    void k8v4_kv_grouped_mma_kernel(
        const __nv_bfloat16* q, CacheInput input, const std::int32_t* positions,
        typename K8V4KvCacheView<CacheInput::writes_cache>::Code* cache_k,
        typename K8V4KvCacheView<CacheInput::writes_cache>::Code* cache_v,
        typename K8V4KvCacheView<CacheInput::writes_cache>::KeyScale* cache_k_scale,
        typename K8V4KvCacheView<CacheInput::writes_cache>::ValueScale* cache_v_scale,
        const std::int32_t* block_tables, const std::int32_t* valid_columns,
        const std::int32_t* table_rows, std::int32_t table_stride, std::int32_t full_width,
        std::int32_t logical_capacity, CausalKvPartition partition, float attention_scale,
        float* partial_acc, float* partial_m, float* partial_l, const std::uint32_t* tree_masks,
        KVWindowPlanes window) {
    // Every input but the scale and the geometry is a kernel's output (q, the appended K/V, the cache and its
    // tables): wait before any of them (a no-op unless the launch is a programmatic dependent, candidates §58).
    pdl::enter_streaming();
    constexpr int TokenTile = Schedule::kTokenTile, WarpsPerCta = Schedule::kWarps;
    constexpr int KeyBlock             = Schedule::kKeyRows;
    constexpr bool DynamicArena        = Schedule::kDynamicArena;
    constexpr bool StagedSlots         = Schedule::kStagedSlots;
    constexpr int Wc                   = WarpsPerCta;
    constexpr int RowCount             = TokenTile * Geometry::GroupSize;
    constexpr int RowTiles             = (RowCount + 15) / 16;
    constexpr int Br                   = RowTiles * 16;
    constexpr int Bc                   = KeyBlock;
    constexpr int D                    = 256;
    constexpr int DB16                 = D / 2;
    constexpr int Threads              = Wc * 32;
    constexpr int QKKs                 = D / 32;
    constexpr int QKNt                 = Bc / 8;
    constexpr int PStride              = Bc == 32 ? 64 : Bc;
    constexpr int ConsumerWarpsPerTile = Wc / RowTiles;
    constexpr int PVNtPerWarp          = D / (ConsumerWarpsPerTile * 8);
    constexpr int PVKs                 = Bc / 16;
    constexpr int ProducerThreads      = RowTiles * 32;
    constexpr int VLoaderThreads       = Threads - ProducerThreads;
    constexpr float Log2E              = kLog2E;
    constexpr unsigned FullMask        = 0xffffffffU;

    static_assert(TokenTile >= 1 && TokenTile * Geometry::GroupSize <= 64);
    static_assert(Bc == 32 || Bc == 64);
    static_assert(RowTiles >= 1 && RowTiles <= 4);
    static_assert(Wc > RowTiles && Wc % RowTiles == 0);
    static_assert(PVNtPerWarp == 4 || PVNtPerWarp == 8 || PVNtPerWarp == 16);
    static_assert(QKKs == 8);
    __shared__ __align__(16) std::uint8_t q_s[Br * D];
    __shared__ __align__(16) std::int8_t q_i8_s[Br * D];
    __shared__ __align__(16) std::uint8_t static_arena[DynamicArena ? 16 : Schedule::kArenaBytes];
    extern __shared__ __align__(16) std::uint8_t dynamic_arena[];
    std::uint8_t* arena   = DynamicArena ? dynamic_arena : static_arena;
    float* q_scale_tmp    = reinterpret_cast<float*>(arena);
    std::uint8_t* k_fp8   = arena;
    constexpr int VRowBytes = StagedSlots ? D : D / 2;
    std::uint8_t* v_rows    = arena + Bc * D; // a key's V codes, or its slot's row
    __half* v_f16           = reinterpret_cast<__half*>(v_rows + Bc * VRowBytes);
    __nv_bfloat16* q_b16  = reinterpret_cast<__nv_bfloat16*>(q_s);
    __nv_bfloat16* k_b16  = reinterpret_cast<__nv_bfloat16*>(k_fp8);
    __nv_bfloat16* q_i8_b16 = reinterpret_cast<__nv_bfloat16*>(q_i8_s);
    float* q_i8_scale_tmp   = q_scale_tmp + Br; // [row][group]
    __shared__ __align__(16) __half p_s[Br * PStride];
    __shared__ float alpha_s[Br];
    // A key's row scale, or its slot's four group scales.
    constexpr int KScales = kKVWindowGroups;
    __shared__ __align__(16) __half k_scale_s[Bc * KScales];
    // Sixteen bytes a key: its codes' group scales, or its slot's four FP16 scales, its V tag and its K tag.
    __shared__ __align__(16) std::uint8_t v_scale_s[Bc * kKVCacheNvfp4Groups];

    static_assert(!ParallelQueries || !CacheInput::writes_cache);
    static_assert(sizeof(q_s) + sizeof(q_i8_s) + Schedule::kArenaBytes + sizeof(p_s) + sizeof(alpha_s) + sizeof(k_scale_s) +
                      sizeof(v_scale_s) <=
                  99 * 1024);
    const int kv_head      = ParallelQueries ? blockIdx.x % Geometry::KVHeads : blockIdx.x;
    const int column_begin = ParallelQueries ? (blockIdx.x / Geometry::KVHeads) * TokenTile : 0;
    const int tile_tokens = ParallelQueries ? min(TokenTile, full_width - column_begin) : TokenTile;
    const int live_row_tiles = (tile_tokens * Geometry::GroupSize + 15) / 16;
    const int partial_width = full_width, partial_begin = column_begin;
    // A proportional launch (YD-02) maps its slots to (row, split) by the rows' windows.
    CausalRowSplit slot{(MultiBatch ? static_cast<int>(blockIdx.z) : 0), static_cast<int>(blockIdx.y), 0, (MultiBatch ? static_cast<int>(blockIdx.z) : 0) * static_cast<int>(gridDim.y)};
    if (MultiBatch && partition.proportional != 0) {
        if (!causal_proportional_slot(partition, positions, full_width, static_cast<int>(gridDim.z), logical_capacity, static_cast<int>(gridDim.y) * static_cast<int>(gridDim.z), (MultiBatch ? static_cast<int>(blockIdx.z) : 0) * static_cast<int>(gridDim.y) + static_cast<int>(blockIdx.y), slot)) return;
    }
    const int split       = slot.split;
    const int batch       = slot.row;
    const int tid         = static_cast<int>(threadIdx.x);
    const int warp        = tid >> 5;
    const int lane        = tid & 31;

    int valid_tokens = tile_tokens;
    if constexpr (Masked) {
        const int remaining = valid_columns[batch] - column_begin;
        valid_tokens        = remaining <= 0 ? 0 : min(remaining, tile_tokens);
    }
    std::int64_t column_base = column_begin;
    if constexpr (MultiBatch) { column_base += static_cast<std::int64_t>(batch) * full_width; }
    q += static_cast<std::int64_t>(D) * Geometry::QHeads * column_base;
    const int last_pos  = positions[(MultiBatch ? batch * full_width : 0) + full_width - 1];
    const int row_first = positions[MultiBatch ? batch * full_width : 0];
    positions += column_base;
    if constexpr (CacheInput::writes_cache) {
        input.k += static_cast<std::int64_t>(D) * Geometry::KVHeads * column_base;
        input.v += static_cast<std::int64_t>(D) * Geometry::KVHeads * column_base;
    }
    const int table_row = table_rows == nullptr ? 0 : table_rows[batch];
    const std::int32_t* block_table =
        block_tables + static_cast<std::int64_t>(table_row) * table_stride;
    if constexpr (MultiBatch) {
        partial_acc += static_cast<std::int64_t>(slot.base) * D * Geometry::QHeads * partial_width;
        partial_m += static_cast<std::int64_t>(slot.base) * Geometry::QHeads * partial_width;
        partial_l += static_cast<std::int64_t>(slot.base) * Geometry::QHeads * partial_width;
    }

    if (valid_tokens == 0) return;
    if (positions[0] < 0 || last_pos < 0 || last_pos >= logical_capacity) return;
    // Masked tail columns repeat the last live position; no key past it is loaded.
    const int live_end           = last_pos + 1;
    const int row_window         = causal_row_window(row_first, full_width, logical_capacity);
    const int active_split_count = MultiBatch && partition.proportional != 0 ? slot.count
                                                                             : partition.active(row_window);
    if (split >= active_split_count) return;
    const int logical_tiles = div_up(row_window, Bc);
    const int split_start   = (split * logical_tiles / active_split_count) * Bc;
    const int split_end     = min(((split + 1) * logical_tiles / active_split_count) * Bc, row_window);
    const int load_end      = min(split_end, live_end);
    const int first_tile    = split_start;
    const int key_blocks    = div_up(split_end - first_tile, Bc);
    // How this CTA's columns read the split's keys: the blocks from the one that holds band.lo to the band's end hold
    // both kinds, and take a slot pass and then a codes pass.
    const bool has_window   = window.tags != nullptr;
    const int window_row    = window.slots == nullptr ? 0 : window.slots[batch];
    const KVWindowBand band = kv_window_band(positions[0], positions[valid_tokens - 1], has_window);
    const int band_begin    = max(band.lo / Bc * Bc, split_start);
    const int band_end      = min(band.hi, split_end);
    const int band_first    = band_begin < band_end ? (band_begin - first_tile) / Bc : 0;
    const int band_blocks   = band_begin < band_end ? (band_end - 1 - first_tile) / Bc + 1 - band_first : 0;
    const int passes        = key_blocks + band_blocks;
    // Whether a pass reads key `key` from its slot, and whether it takes the key at all.
    const auto exact = [&](int key, bool band_codes) {
        return has_window && !band_codes && (key < kKVWindowSinkTokens || key >= band.lo);
    };
    const auto loads = [&](int key, bool band_codes) {
        if (key < split_start || key >= load_end) return false;
        const int block = (key - first_tile) / Bc;
        if (block < band_first || block >= band_first + band_blocks) return true;
        return band_codes ? key < band.hi : key >= band.lo;
    };

    if constexpr (CacheInput::writes_cache) {
        // One warp owns the complete D256 K row and then the complete V row. These are the
        // same FP8-K and group-16 NVFP4-V operations as standalone K8V4 append.
        float* append_scratch = reinterpret_cast<float*>(arena);
        for (int token = warp; token < valid_tokens; token += Wc) {
            const int position = positions[token];
            if (position < split_start || position >= split_end) continue;
            const int physical_page = block_table[position >> kPagedKVPageShift];
            const int page_offset   = position & kPagedKVPageMask;
            float values[8];
            float local_absmax = 0.0F;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int d = lane + 32 * r;
                values[r] =
                    __bfloat162float(input.k[kv_cache_fp8_src_index<Geometry>(kv_head, d, token)]);
            }
            normalized_hadamard_d256_inplace(values, lane);
#pragma unroll
            for (float value : values) local_absmax = fmaxf(local_absmax, fabsf(value));
            const auto k_quant = kv_cache_fp8_quant_params(warp_max(local_absmax, FullMask));
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int d = lane + 32 * r;
                cache_k[kv_cache_fp8_code_index<Geometry>(physical_page, kv_head, d, page_offset)] =
                    kv_cache_fp8_quant_code(values[r], k_quant.inverse_scale);
            }
            if (lane == 0) {
                cache_k_scale[kv_cache_fp8_scale_index<Geometry>(physical_page, kv_head,
                                                                 page_offset)] = k_quant.scale;
            }
            if (has_window) {
                kv_window_store_slot<Geometry::KVHeads>(window, window_row, kv_head, position, 0,
                                                        kv_window_encode_row(values), lane);
            }

#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int d = lane + 32 * r;
                values[r]   = __bfloat162float(
                    input.v[kv_cache_nvfp4_src_index<Geometry>(kv_head, d, token)]);
            }
            normalized_hadamard_d256_inplace(values, lane);
#pragma unroll
            for (int r = 0; r < 8; ++r) append_scratch[warp * D + lane + 32 * r] = values[r];
            __syncwarp();
            const auto quantized =
                kv_cache_nvfp4_quantize_group16_warp(append_scratch + warp * D, lane);
            if (lane < kKVCacheNvfp4Groups) {
                const std::int64_t code_offset = kv_cache_nvfp4_code_index<Geometry>(
                    physical_page, kv_head, lane * kKVCacheNvfp4Group, page_offset);
                store_vec(cache_v + code_offset,
                          make_uint2(quantized.codes_lo, quantized.codes_hi));
                cache_v_scale[kv_cache_nvfp4_scale_index<Geometry>(physical_page, kv_head, lane,
                                                                   page_offset)] = quantized.scale;
            }
            if (has_window) {
                kv_window_store_slot<Geometry::KVHeads>(window, window_row, kv_head, position, 1,
                                                        kv_window_encode_row(values), lane);
            }
        }
        __syncthreads();
    }

    for (int index = tid; index < Br * D; index += Threads) {
        q_s[index] = 0;
        q_i8_s[index] = 0;
    }
    for (int row = tid; row < Br * (1 + kKVWindowGroups); row += Threads) q_scale_tmp[row] = 0.0F;
    __syncthreads();

    for (int row = warp; row < RowCount; row += Wc) {
        int q_head = 0;
        int token  = 0;
        causal_row_to_qt<Geometry>(row, kv_head, q_head, token);
        float values[8];
        float local_absmax = 0.0F;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int d = lane + 32 * r;
            values[r]   = token < valid_tokens
                              ? __bfloat162float(q[causal_q_index<Geometry>(q_head, d, token)])
                              : 0.0F;
        }
        normalized_hadamard_d256_inplace(values, lane);
#pragma unroll
        for (float value : values) local_absmax = fmaxf(local_absmax, fabsf(value));
        const float absmax = warp_max(local_absmax, FullMask);
        const float qs     = absmax > 0.0F ? absmax / kKVCacheFp8MaxFinite : 0.0F;
        const float inv    = qs > 0.0F ? 1.0F / qs : 0.0F;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int d = lane + 32 * r;
            causal_store_query_code(q_s, row, d, kv_cache_fp8_quant_code(values[r], inv));
        }
        if (lane == 0) q_scale_tmp[row] = qs;
        // The INT8-G64 form that scores the exact keys (as the INT8 cache's Q, its scales FP32).
#pragma unroll
        for (int g = 0; g < kKVWindowGroups; ++g) {
            const float top     = warp_max(fmaxf(fabsf(values[2 * g]), fabsf(values[2 * g + 1])), FullMask);
            const float scale   = top > 0.0F ? top / 127.0F : 0.0F;
            const float inverse = scale > 0.0F ? 1.0F / scale : 0.0F;
            causal_store_query_code(q_i8_s, row, 64 * g + lane, kv_cache_int8_quant_code(values[2 * g], inverse));
            causal_store_query_code(q_i8_s, row, 64 * g + 32 + lane,
                                    kv_cache_int8_quant_code(values[2 * g + 1], inverse));
            if (lane == 0) q_i8_scale_tmp[row * kKVWindowGroups + g] = scale;
        }
    }
    __syncthreads();

    const int gid      = lane >> 2;
    const int lid      = lane & 3;
    const int a_mat    = lane >> 3;
    const int a_rin    = lane & 7;
    const int a_rowoff = a_rin + ((a_mat & 1) << 3);
    const int a_coloff = (a_mat >> 1) << 3;
    const int b_rin    = lane & 7;
    const int b_koff   = ((lane >> 3) & 1) << 3;

    float q_scale_r0 = 0.0F;
    float q_scale_r1 = 0.0F;
    float q_i8_scale_r[2][kKVWindowGroups];
    if (warp < RowTiles) {
        const int row0 = warp * 16 + gid;
#pragma unroll
        for (int g = 0; g < kKVWindowGroups; ++g) {
            q_i8_scale_r[0][g] = q_i8_scale_tmp[row0 * kKVWindowGroups + g];
            q_i8_scale_r[1][g] = q_i8_scale_tmp[(row0 + 8) * kKVWindowGroups + g];
        }
        float qs0 =
            (lid == 0 && row0 < tile_tokens * Geometry::GroupSize) ? q_scale_tmp[row0] : 0.0F;
        float qs1  = (lid == 0 && row0 + 8 < RowCount) ? q_scale_tmp[row0 + 8] : 0.0F;
        q_scale_r0 = __shfl_sync(FullMask, qs0, gid * 4);
        q_scale_r1 = __shfl_sync(FullMask, qs1, gid * 4);
    }
    __syncthreads();

    float acc[PVNtPerWarp][4];
#pragma unroll
    for (int n = 0; n < PVNtPerWarp; ++n) {
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[n][i] = 0.0F;
    }
    float m0 = -CUDART_INF_F;
    float m1 = -CUDART_INF_F;
    float l0 = 0.0F;
    float l1 = 0.0F;

    auto issue_kv_tile = [&](int tile_k0, bool band_codes, int physical_page) {
        for (int key_l = tid; key_l < Bc; key_l += Threads) {
            const int key             = tile_k0 + key_l;
            std::uint8_t* v_scale_dst = v_scale_s + key_l * kKVCacheNvfp4Groups;
            if (loads(key, band_codes)) {
                if (exact(key, band_codes)) {
                    const int slot = kv_window_slot(key);
                    cp_async<8>(k_scale_s + key_l * KScales,
                                window.k_scales + kv_window_scale_index<Geometry::KVHeads>(window_row, kv_head,
                                                                                           slot, 0));
                    cp_async<4>(v_scale_dst + 12, window.tags + kv_window_tag_index<Geometry::KVHeads>(
                                                                    window_row, kv_head, slot, 0));
                    cp_async<8>(v_scale_dst, window.v_scales + kv_window_scale_index<Geometry::KVHeads>(
                                                                   window_row, kv_head, slot, 0));
                    cp_async<4>(v_scale_dst + 8, window.tags + kv_window_tag_index<Geometry::KVHeads>(
                                                                   window_row, kv_head, slot, 1));
                } else {
                    k_scale_s[key_l * KScales] = cache_k_scale[kv_cache_fp8_scale_index<Geometry>(
                        physical_page, kv_head, key & kPagedKVPageMask)];
                    cp_async<16>(v_scale_dst, cache_v_scale + kv_cache_nvfp4_scale_index<Geometry>(
                                                                  physical_page, kv_head, 0,
                                                                  key & kPagedKVPageMask));
                }
            } else {
#pragma unroll
                for (int g = 0; g < KScales; ++g) k_scale_s[key_l * KScales + g] = __float2half_rn(0.0F);
                store_vec(v_scale_dst, make_int4(0, 0, 0, 0));
            }
        }
#pragma unroll 1
        for (int chunk = tid; chunk < Bc * (D / 16); chunk += Threads) {
            const int key_l     = chunk / (D / 16);
            const int dc        = chunk - key_l * (D / 16);
            const int d         = dc * 16;
            const int key       = tile_k0 + key_l;
            std::uint8_t* k_dst = &k_fp8[(key_l * DB16 + causal_swizzle(key_l, dc * 8)) * 2];
            if (loads(key, band_codes) && exact(key, band_codes)) {
                cp_async<16, Cache::cg>(k_dst, window.k_codes + kv_window_code_index<Geometry::KVHeads>(
                                                                    window_row, kv_head, kv_window_slot(key), d));
            } else if (loads(key, band_codes)) {
                const std::int64_t code_offset = kv_cache_fp8_code_index<Geometry>(
                    physical_page, kv_head, d, key & kPagedKVPageMask);
                cp_async<16, Cache::cg>(k_dst, &cache_k[code_offset]);
            } else {
                store_vec(k_dst, make_int4(0, 0, 0, 0));
            }
        }
#pragma unroll 1
        for (int chunk = tid; chunk < Bc * (VRowBytes / 16); chunk += Threads) {
            const int key_l   = chunk / (VRowBytes / 16);
            const int part    = chunk - key_l * (VRowBytes / 16);
            const int key     = tile_k0 + key_l;
            std::uint8_t* dst = &v_rows[key_l * VRowBytes + part * 16];
            if (!loads(key, band_codes)) continue; // it expands to zeros
            if (exact(key, band_codes)) {
                if constexpr (StagedSlots) {
                    cp_async<16, Cache::cg>(dst, window.v_codes + kv_window_code_index<Geometry::KVHeads>(
                                                                      window_row, kv_head, kv_window_slot(key), part * 16));
                }
            } else if (part < D / 32) {
                cp_async<16, Cache::cg>(dst, &cache_v[kv_cache_nvfp4_code_index<Geometry>(
                                                 physical_page, kv_head, part * 32, key & kPagedKVPageMask)]);
            }
        }
        infernix::ops::cp_commit();
    };

    int physical_page = block_table[first_tile >> kPagedKVPageShift];
    issue_kv_tile(first_tile, false, physical_page); // a block's first pass is never its codes pass
    infernix::ops::cp_wait<0>();
    __syncthreads();

    for (int v = 0; v < passes; ++v) {
        const KVWindowTilePass pass = kv_window_tile_pass(v, band_first, band_blocks);
        const int k0                = first_tile + pass.block * Bc;
        // Whether every pair of the pass counts.
        const bool all_pairs = pass.block < band_first || pass.block >= band_first + band_blocks;
        const bool slot_pass = has_window && !pass.band_codes && (k0 < kKVWindowSinkTokens || k0 + Bc > band.lo);
        const auto stale_key = [&](int key_l) {
            return loads(k0 + key_l, false) && load_vec<std::int32_t>(v_scale_s + key_l * kKVCacheNvfp4Groups + 12) !=
                                                   kv_window_position_tag(k0 + key_l);
        };
        if (slot_pass && __syncthreads_or(tid < Bc && stale_key(tid)) != 0) {
            // A slot that holds another position: the INT8-G64 row of the key's decoded codes, one warp a key.
            for (int key_l = warp; key_l < Bc; key_l += Wc) {
                const int key = k0 + key_l;
                if (!stale_key(key_l)) continue;
                const int page_offset = key & kPagedKVPageMask;
                const float row_scale = __half2float(
                    cache_k_scale[kv_cache_fp8_scale_index<Geometry>(physical_page, kv_head, page_offset)]);
                float decoded[8];
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    decoded[r] = e4m3_to_float(cache_k[kv_cache_fp8_code_index<Geometry>(
                                     physical_page, kv_head, lane + 32 * r, page_offset)]) *
                                 row_scale;
                }
                const KVWindowRow row = kv_window_encode_row(decoded);
                auto* tile            = reinterpret_cast<std::int8_t*>(k_fp8);
#pragma unroll
                for (int g = 0; g < kKVWindowGroups; ++g) {
                    causal_store_query_code(tile, key_l, 64 * g + lane, row.codes[2 * g]);
                    causal_store_query_code(tile, key_l, 64 * g + 32 + lane, row.codes[2 * g + 1]);
                    if (lane == 0) k_scale_s[key_l * KScales + g] = row.scales[g];
                }
            }
            __syncthreads();
        }
        if (warp < RowTiles) {
            if (warp < live_row_tiles) {
                const int row_base = warp * 16;
                __half* p_sw       = &p_s[row_base * PStride];
                float score[QKNt][4];
#pragma unroll
                for (int nt = 0; nt < QKNt; ++nt) {
                    score[nt][0] = score[nt][1] = score[nt][2] = score[nt][3] = 0.0F;
                }
                if (slot_pass) {
#pragma unroll
                    for (int g = 0; g < kKVWindowGroups; ++g) {
                        unsigned af[2][4];
#pragma unroll
                        for (int kk = 0; kk < 2; ++kk) {
                            const int acol = (2 * g + kk) * 16 + a_coloff;
                            ldmatrix_x4(af[kk][0], af[kk][1], af[kk][2], af[kk][3],
                                        smem_addr(&q_i8_b16[(row_base + a_rowoff) * DB16 +
                                                            causal_swizzle(row_base + a_rowoff, acol)]));
                        }
#pragma unroll
                        for (int nt = 0; nt < QKNt; ++nt) {
                            int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
#pragma unroll
                            for (int kk = 0; kk < 2; ++kk) {
                                const int brow = nt * 8 + b_rin;
                                const int bcol = (2 * g + kk) * 16 + b_koff;
                                unsigned bf[2];
                                ldmatrix_x2(bf[0], bf[1],
                                            smem_addr(&k_b16[brow * DB16 + causal_swizzle(brow, bcol)]));
                                mma_s8(c0, c1, c2, c3, af[kk][0], af[kk][1], af[kk][2], af[kk][3], bf[0], bf[1]);
                            }
                            const int keya  = nt * 8 + 2 * lid;
                            const float ks0 = __half2float(k_scale_s[keya * KScales + g]);
                            const float ks1 = __half2float(k_scale_s[(keya + 1) * KScales + g]);
                            const float qs0 = q_i8_scale_r[0][g], qs1 = q_i8_scale_r[1][g];
                            score[nt][0] = __fmaf_rn(qs0 * ks0, static_cast<float>(c0), score[nt][0]);
                            score[nt][1] = __fmaf_rn(qs0 * ks1, static_cast<float>(c1), score[nt][1]);
                            score[nt][2] = __fmaf_rn(qs1 * ks0, static_cast<float>(c2), score[nt][2]);
                            score[nt][3] = __fmaf_rn(qs1 * ks1, static_cast<float>(c3), score[nt][3]);
                        }
                    }
                } else {
#pragma unroll
                    for (int kk = 0; kk < QKKs; ++kk) {
                        const int acol = kk * 16 + a_coloff;
                        unsigned af[4];
                        ldmatrix_x4(af[0], af[1], af[2], af[3],
                                    smem_addr(&q_b16[(row_base + a_rowoff) * DB16 +
                                                     causal_swizzle(row_base + a_rowoff, acol)]));
#pragma unroll
                        for (int nt = 0; nt < QKNt; ++nt) {
                            const int brow = nt * 8 + b_rin;
                            const int bcol = kk * 16 + b_koff;
                            unsigned bf[2];
                            ldmatrix_x2(bf[0], bf[1],
                                        smem_addr(&k_b16[brow * DB16 + causal_swizzle(brow, bcol)]));
                            mma_fp8_e4m3(score[nt][0], score[nt][1], score[nt][2], score[nt][3], af[0],
                                         af[1], af[2], af[3], bf[0], bf[1]);
                        }
                    }
#pragma unroll
                    for (int nt = 0; nt < QKNt; ++nt) {
                        const int keya = nt * 8 + 2 * lid;
                        const int keyb = keya + 1;
                        float ks0      = gid == 0 ? __half2float(k_scale_s[keya * KScales]) : 0.0F;
                        float ks1      = gid == 0 ? __half2float(k_scale_s[keyb * KScales]) : 0.0F;
                        ks0            = __shfl_sync(FullMask, ks0, lid);
                        ks1            = __shfl_sync(FullMask, ks1, lid);
                        score[nt][0] *= q_scale_r0 * ks0;
                        score[nt][1] *= q_scale_r0 * ks1;
                        score[nt][2] *= q_scale_r1 * ks0;
                        score[nt][3] *= q_scale_r1 * ks1;
                    }
                }

                const int row0 = row_base + gid;
                const int row1 = row0 + 8;
                int q_head0 = 0, token0 = 0, q_head1 = 0, token1 = 0;
                causal_row_to_qt<Geometry>(row0, kv_head, q_head0, token0);
                causal_row_to_qt<Geometry>(row1, kv_head, q_head1, token1);
                const int qabs0 = row0 < tile_tokens * Geometry::GroupSize ? positions[token0] : -1;
                const int qabs1 = row1 < tile_tokens * Geometry::GroupSize ? positions[token1] : -1;
                // Tree rows admit only a query column's ancestors among the block keys.
                const std::uint32_t tree0 =
                    qabs0 >= 0 ? causal_tree_mask<Tree>(tree_masks, batch, full_width,
                                                        column_begin + token0)
                               : ~0u;
                const std::uint32_t tree1 =
                    qabs1 >= 0 ? causal_tree_mask<Tree>(tree_masks, batch, full_width,
                                                        column_begin + token1)
                               : ~0u;
                const auto keeps = [&](int key, int query) {
                    if (all_pairs) return true;
                    return pass.band_codes != kv_window_exact_key(key, query);
                };
                float bm0       = -CUDART_INF_F;
                float bm1       = -CUDART_INF_F;
#pragma unroll
                for (int nt = 0; nt < QKNt; ++nt) {
                    const int col0 = nt * 8 + 2 * lid;
                    const int key0 = k0 + col0;
                    const int key1 = key0 + 1;
                    score[nt][0]   = row0 < tile_tokens * Geometry::GroupSize &&
                                             key0 >= split_start && key0 < split_end &&
                                             key0 <= qabs0 && keeps(key0, qabs0) &&
                                             (!Tree || causal_tree_visible(key0, row_first, tree0))
                                         ? score[nt][0] * attention_scale
                                         : -CUDART_INF_F;
                    score[nt][1]   = row0 < tile_tokens * Geometry::GroupSize &&
                                             key1 >= split_start && key1 < split_end &&
                                             key1 <= qabs0 && keeps(key1, qabs0) &&
                                             (!Tree || causal_tree_visible(key1, row_first, tree0))
                                         ? score[nt][1] * attention_scale
                                         : -CUDART_INF_F;
                    score[nt][2]   = row1 < tile_tokens * Geometry::GroupSize &&
                                             key0 >= split_start && key0 < split_end &&
                                             key0 <= qabs1 && keeps(key0, qabs1) &&
                                             (!Tree || causal_tree_visible(key0, row_first, tree1))
                                         ? score[nt][2] * attention_scale
                                         : -CUDART_INF_F;
                    score[nt][3]   = row1 < tile_tokens * Geometry::GroupSize &&
                                             key1 >= split_start && key1 < split_end &&
                                             key1 <= qabs1 && keeps(key1, qabs1) &&
                                             (!Tree || causal_tree_visible(key1, row_first, tree1))
                                         ? score[nt][3] * attention_scale
                                         : -CUDART_INF_F;
                    bm0            = fmaxf(bm0, fmaxf(score[nt][0], score[nt][1]));
                    bm1            = fmaxf(bm1, fmaxf(score[nt][2], score[nt][3]));
                }
                bm0             = warp_max<4>(bm0, FullMask);
                bm1             = warp_max<4>(bm1, FullMask);
                const float nm0 = fmaxf(m0, bm0);
                const float nm1 = fmaxf(m1, bm1);
                const float alpha0 =
                    m0 == -CUDART_INF_F ? 0.0F : causal_exp_difference(m0, nm0, Log2E);
                const float alpha1 =
                    m1 == -CUDART_INF_F ? 0.0F : causal_exp_difference(m1, nm1, Log2E);
                float bl0 = 0.0F;
                float bl1 = 0.0F;
#pragma unroll
                for (int nt = 0; nt < QKNt; ++nt) {
                    const int col0  = nt * 8 + 2 * lid;
                    const float p00 = nm0 > -CUDART_INF_F && score[nt][0] > -CUDART_INF_F
                                          ? causal_exp_difference(score[nt][0], nm0, Log2E)
                                          : 0.0F;
                    const float p01 = nm0 > -CUDART_INF_F && score[nt][1] > -CUDART_INF_F
                                          ? causal_exp_difference(score[nt][1], nm0, Log2E)
                                          : 0.0F;
                    const float p10 = nm1 > -CUDART_INF_F && score[nt][2] > -CUDART_INF_F
                                          ? causal_exp_difference(score[nt][2], nm1, Log2E)
                                          : 0.0F;
                    const float p11 = nm1 > -CUDART_INF_F && score[nt][3] > -CUDART_INF_F
                                          ? causal_exp_difference(score[nt][3], nm1, Log2E)
                                          : 0.0F;
                    bl0 += p00 + p01;
                    bl1 += p10 + p11;
                    *reinterpret_cast<__half2*>(&p_sw[gid * PStride + causal_swizzle(gid, col0)]) =
                        __floats2half2_rn(p00, p01);
                    *reinterpret_cast<__half2*>(
                        &p_sw[(gid + 8) * PStride + causal_swizzle(gid + 8, col0)]) =
                        __floats2half2_rn(p10, p11);
                }
                bl0 = warp_sum<4>(bl0, FullMask);
                bl1 = warp_sum<4>(bl1, FullMask);
                l0  = __fmaf_rn(l0, alpha0, bl0);
                l1  = __fmaf_rn(l1, alpha1, bl1);
                m0  = nm0;
                m1  = nm1;
                if (lid == 0) {
                    alpha_s[row0] = alpha0;
                    alpha_s[row1] = alpha1;
                }
            }
        } else {
            // Sixteen values a piece. Slots that were not staged are read together, before the first piece is used.
            constexpr int Pieces = Bc * (D / 16);
            constexpr int Own    = (Pieces + VLoaderThreads - 1) / VLoaderThreads;
            const int loader_tid = tid - ProducerThreads;
            int4 slot_codes[StagedSlots ? 1 : Own];
#pragma unroll
            for (int i = 0; i < (StagedSlots ? 0 : Own); ++i) {
                const int piece = loader_tid + i * VLoaderThreads;
                const int key   = k0 + piece / (D / 16);
                slot_codes[i]   = make_int4(0, 0, 0, 0);
                if (piece < Pieces && loads(key, pass.band_codes) && exact(key, pass.band_codes)) {
                    slot_codes[i] = load_vec<int4>(
                        window.v_codes + kv_window_code_index<Geometry::KVHeads>(
                                             window_row, kv_head, kv_window_slot(key), (piece % (D / 16)) * 16));
                }
            }
#pragma unroll
            for (int i = 0; i < Own; ++i) {
                const int piece = loader_tid + i * VLoaderThreads;
                if (piece >= Pieces) continue;
                const int key_l            = piece / (D / 16);
                const int d                = (piece % (D / 16)) * 16;
                const int key              = k0 + key_l;
                const std::uint8_t* scales = &v_scale_s[key_l * kKVCacheNvfp4Groups];
                int4 lo = make_int4(0, 0, 0, 0), hi = lo;
                if (loads(key, pass.band_codes)) {
                    if (!exact(key, pass.band_codes)) {
                        const auto represented = kv_cache_nvfp4_dequant_f16x16(
                            &v_rows[key_l * VRowBytes + d / 2], scales[d / kKVCacheNvfp4Group]);
                        lo = represented.lo;
                        hi = represented.hi;
                    } else if (load_vec<std::int32_t>(scales + 8) == kv_window_position_tag(key)) {
                        const __half scale = reinterpret_cast<const __half*>(scales)[d / kKVCacheInt8Group];
                        int4 raw;
                        if constexpr (StagedSlots) {
                            raw = load_vec<int4>(&v_rows[key_l * VRowBytes + d]);
                        } else {
                            raw = slot_codes[i];
                        }
                        lo = kv_window_dequant_f16x8(make_int2(raw.x, raw.y), scale);
                        hi = kv_window_dequant_f16x8(make_int2(raw.z, raw.w), scale);
                    } else {
                        const int page_offset  = key & kPagedKVPageMask;
                        const auto represented = kv_cache_nvfp4_dequant_f16x16(
                            cache_v + kv_cache_nvfp4_code_index<Geometry>(physical_page, kv_head, d, page_offset),
                            cache_v_scale[kv_cache_nvfp4_scale_index<Geometry>(
                                physical_page, kv_head, d / kKVCacheNvfp4Group, page_offset)]);
                        lo = represented.lo;
                        hi = represented.hi;
                    }
                }
                store_vec(&v_f16[key_l * D + causal_swizzle(key_l, d)], lo);
                store_vec(&v_f16[key_l * D + causal_swizzle(key_l, d + 8)], hi);
            }
        }
        __syncthreads();

        const bool has_next = v + 1 < passes;
        if (has_next) {
            const KVWindowTilePass next = kv_window_tile_pass(v + 1, band_first, band_blocks);
            const int next_k0           = first_tile + next.block * Bc;
            if ((next_k0 >> kPagedKVPageShift) != (k0 >> kPagedKVPageShift)) {
                physical_page = block_table[next_k0 >> kPagedKVPageShift];
            }
            issue_kv_tile(next_k0, next.band_codes, physical_page);
        }

        if (warp % RowTiles < live_row_tiles) {
            const int consumer_tile     = warp % RowTiles;
            const int consumer_slice    = warp / RowTiles;
            const int consumer_row_base = consumer_tile * 16;
            __half* p_consumer          = &p_s[consumer_row_base * PStride];
            const float alpha0          = alpha_s[consumer_row_base + gid];
            const float alpha1          = alpha_s[consumer_row_base + gid + 8];
#pragma unroll
            for (int n = 0; n < PVNtPerWarp; ++n) {
                acc[n][0] *= alpha0;
                acc[n][1] *= alpha0;
                acc[n][2] *= alpha1;
                acc[n][3] *= alpha1;
            }
#pragma unroll
            for (int n = 0; n < PVNtPerWarp; ++n) {
                const int global_n = consumer_slice * PVNtPerWarp + n;
#pragma unroll
                for (int k = 0; k < PVKs; ++k) {
                    unsigned pf[4];
                    const int pcol = k * 16 + a_coloff;
                    ldmatrix_x4(
                        pf[0], pf[1], pf[2], pf[3],
                        smem_addr(
                            &p_consumer[a_rowoff * PStride + causal_swizzle(a_rowoff, pcol)]));
                    unsigned vf[2];
                    const int vrow = k * 16 + b_koff + b_rin;
                    const int vcol = global_n * 8;
                    ldmatrix_x2_t(vf[0], vf[1],
                                  smem_addr(&v_f16[vrow * D + causal_swizzle(vrow, vcol)]));
                    mma_f16(acc[n][0], acc[n][1], acc[n][2], acc[n][3], pf[0], pf[1], pf[2], pf[3],
                            vf[0], vf[1]);
                }
            }
        }
        if (has_next) { infernix::ops::cp_wait<0>(); }
        __syncthreads();
    }
    // The KV stream is done: a programmatic merge may begin launching as CTAs finish.
    pdl::trigger_dependents();

    if (warp < RowTiles && lid == 0) {
        const int row0 = warp * 16 + gid;
        const int row1 = row0 + 8;
        if (row0 < tile_tokens * Geometry::GroupSize) {
            int q_head = 0;
            int token  = 0;
            causal_row_to_qt<Geometry>(row0, kv_head, q_head, token);
            partial_m[causal_stat_index<Geometry>(q_head, partial_begin + token, split,
                                                  partial_width)] = m0;
            partial_l[causal_stat_index<Geometry>(q_head, partial_begin + token, split,
                                                  partial_width)] = l0;
        }
        if (row1 < tile_tokens * Geometry::GroupSize) {
            int q_head = 0;
            int token  = 0;
            causal_row_to_qt<Geometry>(row1, kv_head, q_head, token);
            partial_m[causal_stat_index<Geometry>(q_head, partial_begin + token, split,
                                                  partial_width)] = m1;
            partial_l[causal_stat_index<Geometry>(q_head, partial_begin + token, split,
                                                  partial_width)] = l1;
        }
    }

#pragma unroll
    for (int n = 0; n < PVNtPerWarp; ++n) {
        const int consumer_tile     = warp % RowTiles;
        const int consumer_slice    = warp / RowTiles;
        const int consumer_row_base = consumer_tile * 16;
        const int d0                = (consumer_slice * PVNtPerWarp + n) * 8 + 2 * lid;
        const int row0              = consumer_row_base + gid;
        const int row1              = row0 + 8;
        if (row0 < tile_tokens * Geometry::GroupSize) {
            int q_head = 0;
            int token  = 0;
            causal_row_to_qt<Geometry>(row0, kv_head, q_head, token);
            const std::int64_t dst = causal_partial_index<Geometry>(
                q_head, d0, partial_begin + token, split, partial_width);
            causal_store_partial_pair(&partial_acc[dst], acc[n][0], acc[n][1]);
        }
        if (row1 < tile_tokens * Geometry::GroupSize) {
            int q_head = 0;
            int token  = 0;
            causal_row_to_qt<Geometry>(row1, kv_head, q_head, token);
            const std::int64_t dst = causal_partial_index<Geometry>(
                q_head, d0, partial_begin + token, split, partial_width);
            causal_store_partial_pair(&partial_acc[dst], acc[n][2], acc[n][3]);
        }
    }
}

} // namespace infernix::ops::detail
