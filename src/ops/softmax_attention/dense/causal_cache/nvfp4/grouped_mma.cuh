#pragma once
#include "core/pdl.cuh"
#include "ops/softmax_attention/dense/causal_cache/nvfp4/tile_io.cuh"
#include "ops/softmax_attention/dense/causal_cache/nvfp4/schedule.cuh"
#include "ops/softmax_attention/common/causal_partition.h"
#include "ops/softmax_attention/common/grouped_block.cuh"
#include "ops/softmax_attention/common/causal_epilogue.cuh"
#include "ops/softmax_attention/common/causal_softmax.cuh"
#include "ops/softmax_attention/common/causal_tree.cuh"
#include "ops/kv_cache/kv_window.cuh"

namespace infernix::ops::detail {
// Decode represented G16 cache to FP16. Q remains unquantized; QK/PV accumulate in FP32.
//
// With a window (kv_window.cuh) a key that the CTA's columns read exactly expands from its INT8-G64 slot instead of its
// codes. A key's stage row is 256 bytes: its K and V codes side by side, or its slot's K row and, once K is expanded,
// its V row, which loads while the producer warps run QK. A tile that holds keys some columns read exactly and others
// from codes (the band, at most seven keys) takes a second pass over those keys' codes. A slot that holds another
// position is replaced by the row's codes, read as the tile expands.
template <class Geometry, class Schedule, bool MultiBatch, bool Masked, class CacheInput,
          bool ParallelQueries = false, bool Tree = false>
__launch_bounds__(Schedule::kThreads, Schedule::kMinBlocks) __global__
    void nvfp4_kv_grouped_mma_kernel(
        const __nv_bfloat16* q, CacheInput input, const std::int32_t* positions,
        typename Nvfp4KvCacheView<CacheInput::writes_cache>::Code* cache_k,
        typename Nvfp4KvCacheView<CacheInput::writes_cache>::Code* cache_v,
        typename Nvfp4KvCacheView<CacheInput::writes_cache>::KeyScale* cache_k_scale,
        typename Nvfp4KvCacheView<CacheInput::writes_cache>::ValueScale* cache_v_scale,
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
    constexpr int Wc                   = WarpsPerCta;
    constexpr int RowCount             = TokenTile * Geometry::GroupSize;
    constexpr int RowTiles             = (RowCount + 15) / 16;
    constexpr int Br                   = RowTiles * 16;
    constexpr int Bc                   = KeyBlock;
    constexpr int D                    = 256;
    constexpr int CodeRowBytes         = D / 2;
    constexpr int Threads              = Wc * 32;
    constexpr int QKKs                 = D / 16;
    constexpr int QKNt                 = Bc / 8;
    constexpr int PStride              = Bc == 32 ? 64 : Bc;
    constexpr int ProducerWarps        = RowTiles;
    constexpr int VWorkerWarps         = Wc - ProducerWarps;
    constexpr int VWorkerThreads       = VWorkerWarps * 32;
    constexpr int ConsumerWarpsPerTile = Wc / RowTiles;
    constexpr int PVNtPerWarp          = D / (ConsumerWarpsPerTile * 8);
    constexpr int PVKs                 = Bc / 16;
    constexpr float Log2E              = kLog2E;
    constexpr unsigned FullMask        = 0xffffffffU;

    static_assert(TokenTile >= 1 && TokenTile * Geometry::GroupSize <= 64);
    static_assert(Bc == 32 || Bc == 64);
    static_assert(RowTiles >= 1 && RowTiles <= 4);
    static_assert(Wc > RowTiles && Wc % RowTiles == 0);
    static_assert(PVNtPerWarp == 4 || PVNtPerWarp == 8 || PVNtPerWarp == 16);
    static_assert(QKKs == 16);
    __shared__ __align__(16) __half q_s[Br * D];
    __shared__ __align__(16)
        std::uint8_t static_arena[DynamicArena ? 16 : 3 * Bc * D];
    extern __shared__ __align__(16) std::uint8_t dynamic_arena[];
    std::uint8_t* arena   = DynamicArena ? dynamic_arena : static_arena;
    float* quant_scratch  = reinterpret_cast<float*>(arena);
    // Key j's stage row, then the FP16 tile that K and, once QK is done, V expand into: the smaller arena admits two
    // resident CTAs for RowTiles<=2, which is more valuable than overlapping V's expansion with QK.
    std::uint8_t* kv_rows = arena;
    __half* k_f16         = reinterpret_cast<__half*>(arena + Bc * D);
    __half* v_f16         = k_f16;
    __shared__ __align__(16) __half p_s[Br * PStride];
    __shared__ float alpha_s[Br];
    // Sixteen bytes a key: its codes' group scales, or its slot's four FP16 scales and then its tag.
    __shared__ __align__(16) std::uint8_t k_scale_s[Bc * kKVCacheNvfp4Groups];
    __shared__ __align__(16) std::uint8_t v_scale_s[Bc * kKVCacheNvfp4Groups];

    static_assert(!ParallelQueries || !CacheInput::writes_cache);
    static_assert(Br * D * 2 + Schedule::kArenaBytes + Br * PStride * 2 + Br * 4 +
                      2 * Bc * kKVCacheNvfp4Groups <=
                  99 * 1024);
    const GroupedAttentionBlock block = grouped_attention_block<MultiBatch>();
    const int kv_head      = ParallelQueries ? block.tile % Geometry::KVHeads : block.tile;
    const int column_begin = ParallelQueries ? (block.tile / Geometry::KVHeads) * TokenTile : 0;
    const int tile_tokens = ParallelQueries ? min(TokenTile, full_width - column_begin) : TokenTile;
    const int live_row_tiles = (tile_tokens * Geometry::GroupSize + 15) / 16;
    const int partial_width = full_width, partial_begin = column_begin;
    // A proportional launch (YD-02) maps its slots to (row, split) by the rows' windows.
    CausalRowSplit slot{(MultiBatch ? block.batch : 0), block.split, 0, (MultiBatch ? block.batch : 0) * block.split_count};
    if (MultiBatch && partition.proportional != 0) {
        if (!causal_proportional_slot(partition, positions, full_width, static_cast<int>(MultiBatch ? gridDim.x : 1U), logical_capacity, block.split_count * static_cast<int>(MultiBatch ? gridDim.x : 1U), (MultiBatch ? block.batch : 0) * block.split_count + block.split, slot)) return;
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
    // How this CTA's columns read the split's keys: the band's blocks take a second pass.
    const bool has_window   = window.tags != nullptr;
    const int window_row    = window.slots == nullptr ? 0 : window.slots[batch];
    const KVWindowBand band = kv_window_band(positions[0], positions[valid_tokens - 1], has_window);
    const int band_begin    = max(band.lo, split_start), band_end = min(band.hi, split_end);
    const int band_first    = band_begin < band_end ? (band_begin - first_tile) / Bc : 0;
    const int band_blocks   = band_begin < band_end ? (band_end - 1 - first_tile) / Bc + 1 - band_first : 0;
    const int passes        = key_blocks + band_blocks;
    // Whether a pass takes key `key` from its slot, and whether it takes the key at all.
    const auto exact = [&](int key, bool band_codes) {
        return has_window && !band_codes && (key < kKVWindowSinkTokens || key >= band.lo);
    };
    const auto loads = [&](int key, bool band_codes) {
        return key >= split_start && key < load_end && (!band_codes || (key >= band.lo && key < band.hi));
    };

    if constexpr (CacheInput::writes_cache) {
        // One warp owns the complete D256 K row and then the complete V row. This is the
        // Same G16 operation and rounding order as standalone append.
        for (int token = warp; token < valid_tokens; token += Wc) {
            const int position = positions[token];
            if (position < split_start || position >= split_end) continue;
            const int physical_page = block_table[position >> kPagedKVPageShift];
            const int page_offset   = position & kPagedKVPageMask;
            float values[8];
            float* row_s = quant_scratch + warp * D;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int d = lane + 32 * r;
                values[r]   = __bfloat162float(
                    input.k[kv_cache_nvfp4_src_index<Geometry>(kv_head, d, token)]);
            }
            normalized_hadamard_d256_inplace(values, lane);
#pragma unroll
            for (int r = 0; r < 8; ++r) row_s[lane + 32 * r] = values[r];
            __syncwarp();
            const auto quantized_k = kv_cache_nvfp4_quantize_group16_warp(row_s, lane);
            if (lane < kKVCacheNvfp4Groups) {
                const std::int64_t code_offset = kv_cache_nvfp4_code_index<Geometry>(
                    physical_page, kv_head, lane * kKVCacheNvfp4Group, page_offset);
                store_vec(cache_k + code_offset,
                          make_uint2(quantized_k.codes_lo, quantized_k.codes_hi));
                cache_k_scale[kv_cache_nvfp4_scale_index<Geometry>(
                    physical_page, kv_head, lane, page_offset)] = quantized_k.scale;
            }
            if (has_window) {
                kv_window_store_slot<Geometry::KVHeads>(window, window_row, kv_head, position, 0,
                                                        kv_window_encode_row(values), lane);
            }
            __syncwarp();

#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int d = lane + 32 * r;
                values[r]   = __bfloat162float(
                    input.v[kv_cache_nvfp4_src_index<Geometry>(kv_head, d, token)]);
            }
            normalized_hadamard_d256_inplace(values, lane);
#pragma unroll
            for (int r = 0; r < 8; ++r) row_s[lane + 32 * r] = values[r];
            __syncwarp();
            const auto quantized_v = kv_cache_nvfp4_quantize_group16_warp(row_s, lane);
            if (lane < kKVCacheNvfp4Groups) {
                const std::int64_t code_offset = kv_cache_nvfp4_code_index<Geometry>(
                    physical_page, kv_head, lane * kKVCacheNvfp4Group, page_offset);
                store_vec(cache_v + code_offset,
                          make_uint2(quantized_v.codes_lo, quantized_v.codes_hi));
                cache_v_scale[kv_cache_nvfp4_scale_index<Geometry>(
                    physical_page, kv_head, lane, page_offset)] = quantized_v.scale;
            }
            if (has_window) {
                kv_window_store_slot<Geometry::KVHeads>(window, window_row, kv_head, position, 1,
                                                        kv_window_encode_row(values), lane);
            }
        }
        __syncthreads();
    }

    for (int index = tid; index < Br * D; index += Threads) { q_s[index] = __float2half_rn(0.0F); }
    __syncthreads();

    for (int row = warp; row < RowCount; row += Wc) {
        int q_head = 0;
        int token  = 0;
        causal_row_to_qt<Geometry>(row, kv_head, q_head, token);
        float values[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int d = lane + 32 * r;
            values[r]   = token < valid_tokens
                              ? __bfloat162float(q[causal_q_index<Geometry>(q_head, d, token)])
                              : 0.0F;
        }
        normalized_hadamard_d256_inplace(values, lane);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int d                           = lane + 32 * r;
            q_s[row * D + causal_swizzle(row, d)] = __float2half_rn(values[r]);
        }
    }
    __syncthreads();

    const int gid         = lane >> 2;
    const int lid         = lane & 3;
    const int a_mat       = lane >> 3;
    const int a_rin       = lane & 7;
    const int a_rowoff    = a_rin + ((a_mat & 1) << 3);
    const int a_qk_coloff = (a_mat >> 1) << 3;
    const int a_pv_coloff = (a_mat >> 1) << 3;
    const int b_rin       = lane & 7;
    const int b_qk_koff   = ((lane >> 3) & 1) << 3;
    const int b_pv_koff   = ((lane >> 3) & 1) << 3;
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
            const int key = tile_k0 + key_l;
            auto* k_dst   = k_scale_s + key_l * kKVCacheNvfp4Groups;
            auto* v_dst   = v_scale_s + key_l * kKVCacheNvfp4Groups;
            if (loads(key, band_codes) && exact(key, band_codes)) {
                const int slot = kv_window_slot(key);
                const std::int64_t scales =
                    kv_window_scale_index<Geometry::KVHeads>(window_row, kv_head, slot, 0);
                const std::int64_t tags =
                    kv_window_tag_index<Geometry::KVHeads>(window_row, kv_head, slot, 0);
                cp_async<8>(k_dst, window.k_scales + scales);
                cp_async<8>(v_dst, window.v_scales + scales);
                cp_async<4>(k_dst + 8, window.tags + tags);
                cp_async<4>(v_dst + 8, window.tags + tags + 1);
            } else if (loads(key, band_codes)) {
                const std::int64_t scale_offset = kv_cache_nvfp4_scale_index<Geometry>(
                    physical_page, kv_head, 0, key & kPagedKVPageMask);
                cp_async<16>(k_dst, cache_k_scale + scale_offset);
                cp_async<16>(v_dst, cache_v_scale + scale_offset);
            } else {
                store_vec(k_dst, make_int4(0, 0, 0, 0));
                store_vec(v_dst, make_int4(0, 0, 0, 0));
            }
        }
#pragma unroll 1
        for (int chunk = tid; chunk < Bc * (D / 16); chunk += Threads) {
            const int key_l   = chunk / (D / 16);
            const int part    = chunk - key_l * (D / 16);
            const int key     = tile_k0 + key_l;
            std::uint8_t* dst = &kv_rows[key_l * D + part * 16];
            if (!loads(key, band_codes)) continue; // its expansion writes zeros
            if (exact(key, band_codes)) {
                cp_async<16, Cache::cg>(
                    dst, window.k_codes + kv_window_code_index<Geometry::KVHeads>(
                                              window_row, kv_head, kv_window_slot(key), part * 16));
            } else {
                const std::int64_t row = kv_cache_nvfp4_code_index<Geometry>(
                    physical_page, kv_head, 0, key & kPagedKVPageMask);
                cp_async<16, Cache::cg>(dst, part < 8 ? &cache_k[row + part * 16]
                                                      : &cache_v[row + (part - 8) * 16]);
            }
        }
        infernix::ops::cp_commit();
    };
    // The V rows of a pass's exact keys, over their expanded K rows: the warps that do not run QK load them.
    const auto load_exact_values = [&](int tile_k0, bool band_codes) {
#pragma unroll 1
        for (int chunk = tid - ProducerWarps * 32; chunk < Bc * (D / 16); chunk += VWorkerThreads) {
            const int key_l = chunk / (D / 16);
            const int part  = chunk - key_l * (D / 16);
            const int key   = tile_k0 + key_l;
            if (!loads(key, band_codes) || !exact(key, band_codes)) continue;
            cp_async<16, Cache::cg>(
                &kv_rows[key_l * D + part * 16],
                window.v_codes + kv_window_code_index<Geometry::KVHeads>(window_row, kv_head,
                                                                         kv_window_slot(key), part * 16));
        }
        infernix::ops::cp_commit();
        infernix::ops::cp_wait<0>();
    };
    // Expands K (role 0) or V (role 1) of a pass's staged rows into the FP16 tile.
    const auto expand_tile = [&](int tile_k0, bool band_codes, int physical_page, int role) {
        const std::uint8_t* scale_s = role ? v_scale_s : k_scale_s;
#pragma unroll 1
        for (int chunk = tid; chunk < Bc * (D / 16); chunk += Threads) {
            const int key_l = chunk / (D / 16);
            const int group = chunk - key_l * (D / 16);
            const int d     = group * 16;
            const int key   = tile_k0 + key_l;
            int4 lo         = make_int4(0, 0, 0, 0);
            int4 hi         = lo;
            if (loads(key, band_codes)) {
                const std::uint8_t* row    = &kv_rows[key_l * D];
                const std::uint8_t* scales = &scale_s[key_l * kKVCacheNvfp4Groups];
                if (!exact(key, band_codes)) {
                    const auto represented =
                        kv_cache_nvfp4_dequant_f16x16(row + role * CodeRowBytes + d / 2, scales[group]);
                    lo = represented.lo;
                    hi = represented.hi;
                } else if (load_vec<std::int32_t>(scales + 8) == kv_window_position_tag(key)) {
                    kv_window_dequant_f16x16(reinterpret_cast<const std::int8_t*>(row) + d,
                                             reinterpret_cast<const __half*>(scales)[group / 4], lo, hi);
                } else {
                    const int page_offset  = key & kPagedKVPageMask;
                    const auto represented = kv_cache_nvfp4_dequant_f16x16(
                        (role ? cache_v : cache_k) +
                            kv_cache_nvfp4_code_index<Geometry>(physical_page, kv_head, d, page_offset),
                        (role ? cache_v_scale : cache_k_scale)[kv_cache_nvfp4_scale_index<Geometry>(
                            physical_page, kv_head, group, page_offset)]);
                    lo = represented.lo;
                    hi = represented.hi;
                }
            }
            store_vec(&k_f16[key_l * D + causal_swizzle(key_l, d)], lo);
            store_vec(&k_f16[key_l * D + causal_swizzle(key_l, d + 8)], hi);
        }
    };

    int physical_page = block_table[first_tile >> kPagedKVPageShift];
    issue_kv_tile(first_tile, false, physical_page); // a block's first pass is never its codes pass
    infernix::ops::cp_wait<0>();
    __syncthreads();

    for (int v = 0; v < passes; ++v) {
        const KVWindowTilePass pass = kv_window_tile_pass(v, band_first, band_blocks);
        const int k0                = first_tile + pass.block * Bc;
        // Whether some key of the pass reads its slot, and whether every pair of the pass counts.
        const bool exact_pass = has_window && !pass.band_codes && (k0 < kKVWindowSinkTokens || k0 + Bc > band.lo);
        const bool all_pairs  = k0 + Bc <= band.lo || k0 >= band.hi;

        expand_tile(k0, pass.band_codes, physical_page, 0);
        __syncthreads();

        if (warp < ProducerWarps) {
            if (warp < live_row_tiles) {
                const int row_base = warp * 16;
                __half* p_sw       = &p_s[row_base * PStride];
                float score[QKNt][4];
#pragma unroll
                for (int nt = 0; nt < QKNt; ++nt) {
                    score[nt][0] = score[nt][1] = score[nt][2] = score[nt][3] = 0.0F;
                }
#pragma unroll
                for (int kk = 0; kk < QKKs; ++kk) {
                    const int acol = kk * 16 + a_qk_coloff;
                    unsigned af[4];
                    ldmatrix_x4(af[0], af[1], af[2], af[3],
                                smem_addr(&q_s[(row_base + a_rowoff) * D +
                                               causal_swizzle(row_base + a_rowoff, acol)]));
#pragma unroll
                    for (int nt = 0; nt < QKNt; ++nt) {
                        const int brow = nt * 8 + b_rin;
                        const int bcol = kk * 16 + b_qk_koff;
                        unsigned bf[2];
                        ldmatrix_x2(bf[0], bf[1],
                                    smem_addr(&k_f16[brow * D + causal_swizzle(brow, bcol)]));
                        mma_f16(score[nt][0], score[nt][1], score[nt][2], score[nt][3], af[0],
                                af[1], af[2], af[3], bf[0], bf[1]);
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
                    return all_pairs || kv_window_pass_keeps(key, query, band, pass.band_codes);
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
        } else if (exact_pass) {
            load_exact_values(k0, pass.band_codes);
        }
        __syncthreads();

        expand_tile(k0, pass.band_codes, physical_page, 1); // over K, which QK is done with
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
                    const int pcol = k * 16 + a_pv_coloff;
                    ldmatrix_x4(
                        pf[0], pf[1], pf[2], pf[3],
                        smem_addr(
                            &p_consumer[a_rowoff * PStride + causal_swizzle(a_rowoff, pcol)]));
                    unsigned vf[2];
                    const int vrow = k * 16 + b_pv_koff + b_rin;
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
