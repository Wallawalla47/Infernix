#pragma once

#include "ops/common/memory.cuh"
#include "ops/kernel/paged_kv_address.cuh"
#include "ops/kv_cache/append/geometry.cuh"
#include "ops/kv_cache/hadamard_d256.cuh"
#include "ops/kv_cache/kv_window.cuh"
#include "ops/kv_cache/nvfp4_group16_codec.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace infernix::ops {

// Where an appended row's exact INT8-G64 copy goes. A call wider than the ring allows stages every column
// (`stage`), since its slots still hold keys its first columns read; any other call writes the slots of its sinks and
// of its last kKVWindowRingTokens columns. Null planes in both: no window.
struct KVCacheNvfp4Window {
    KVWindowPlanes planes;
    KVWindowStage stage;
};

// The copy of one row (role 0 = K, 1 = V) at column `token` of a call of `tokens` valid columns.
template <int KVHeads>
__device__ __forceinline__ void kv_cache_nvfp4_store_window(const KVCacheNvfp4Window& window, int batch,
                                                            const float (&values)[8], int token, int tokens,
                                                            int kv_head, int position, int role, int lane) {
    const KVWindowStage& stage = window.stage;
    const bool sink            = position < kKVWindowSinkTokens;
    if (stage.k_codes == nullptr &&
        (window.planes.tags == nullptr || !(sink || token >= tokens - kKVWindowRingTokens))) {
        return;
    }
    const KVWindowRow row = kv_window_encode_row(values);
    if (stage.k_codes == nullptr) {
        const int window_row = window.planes.slots == nullptr ? 0 : window.planes.slots[batch];
        kv_window_store_slot<KVHeads>(window.planes, window_row, kv_head, position, role, row, lane);
        return;
    }
    const std::int64_t head = (static_cast<std::int64_t>(batch) * KVHeads + kv_head) * stage.stride;
    const auto store        = [&](std::int64_t at) {
        kv_window_store_row(row, (role ? stage.v_codes : stage.k_codes) + at * kKVCacheNvfp4HeadDim,
                                   (role ? stage.v_scales : stage.k_scales) + at * kKVWindowGroups, lane);
    };
    store(head + stage.lead + token);
    if (sink && stage.lead != 0) store(head + position);
    if (stage.tags != nullptr && lane == 0) {
        stage.tags[2 * (head + stage.lead + token) + role] = kv_window_position_tag(position);
    }
}

template <typename Geometry>
__device__ __forceinline__ void kv_cache_append_full_nvfp4_row(
    const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
    std::uint8_t* __restrict__ cache_k, std::uint8_t* __restrict__ cache_v,
    std::uint8_t* __restrict__ scale_k, std::uint8_t* __restrict__ scale_v,
    const KVCacheNvfp4Window& window, int batch, int token, int tokens, int kv_head, int physical_page,
    int position, int lane, float* scratch) {
    const int page_offset = position & kPagedKVPageMask;
    float values[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int d = lane + 32 * r;
        values[r]   = __bfloat162float(k[kv_cache_nvfp4_src_index<Geometry>(kv_head, d, token)]);
    }
    normalized_hadamard_d256_inplace(values, lane);
#pragma unroll
    for (int r = 0; r < 8; ++r) scratch[lane + 32 * r] = values[r];
    __syncwarp();
    const auto quantized_k = kv_cache_nvfp4_quantize_group16_warp(scratch, lane);
    if (lane < kKVCacheNvfp4Groups) {
        const std::int64_t code_offset = kv_cache_nvfp4_code_index<Geometry>(
            physical_page, kv_head, lane * kKVCacheNvfp4Group, page_offset);
        store_vec(cache_k + code_offset, make_uint2(quantized_k.codes_lo, quantized_k.codes_hi));
        scale_k[kv_cache_nvfp4_scale_index<Geometry>(physical_page, kv_head, lane, page_offset)] =
            quantized_k.scale;
    }
    kv_cache_nvfp4_store_window<Geometry::KVHeads>(window, batch, values, token, tokens, kv_head, position, 0,
                                                   lane);
    __syncwarp();

#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int d = lane + 32 * r;
        values[r]   = __bfloat162float(v[kv_cache_nvfp4_src_index<Geometry>(kv_head, d, token)]);
    }
    normalized_hadamard_d256_inplace(values, lane);
#pragma unroll
    for (int r = 0; r < 8; ++r) scratch[lane + 32 * r] = values[r];
    __syncwarp();
    const auto quantized_v = kv_cache_nvfp4_quantize_group16_warp(scratch, lane);
    if (lane < kKVCacheNvfp4Groups) {
        const std::int64_t code_offset = kv_cache_nvfp4_code_index<Geometry>(
            physical_page, kv_head, lane * kKVCacheNvfp4Group, page_offset);
        store_vec(cache_v + code_offset, make_uint2(quantized_v.codes_lo, quantized_v.codes_hi));
        scale_v[kv_cache_nvfp4_scale_index<Geometry>(physical_page, kv_head, lane, page_offset)] =
            quantized_v.scale;
    }
    kv_cache_nvfp4_store_window<Geometry::KVHeads>(window, batch, values, token, tokens, kv_head, position, 1,
                                                   lane);
}

template <typename Geometry, typename Metadata, bool MultiBatch = false>
__launch_bounds__(256) __global__
    void kv_cache_append_full_nvfp4_kernel(const __nv_bfloat16* __restrict__ k,
                                           const __nv_bfloat16* __restrict__ v,
                                           const std::int32_t* __restrict__ positions,
                                           Metadata metadata, std::uint8_t* __restrict__ cache_k,
                                           std::uint8_t* __restrict__ cache_v,
                                           std::uint8_t* __restrict__ scale_k,
                                           std::uint8_t* __restrict__ scale_v, std::int32_t width,
                                           KVCacheNvfp4Window window) {
    int batch = 0;
    if constexpr (MultiBatch) {
        batch = blockIdx.z;
        metadata.table_rows += batch;
        if (metadata.valid_columns) metadata.valid_columns += batch;
        const auto offset = static_cast<std::int64_t>(batch) * width * 256 * Geometry::KVHeads;
        k += offset;
        v += offset;
        positions += batch * width;
    }
    constexpr int Warps         = 8;
    constexpr unsigned FullMask = 0xffffffffU;
    __shared__ float scratch[Warps][kKVCacheNvfp4HeadDim];
    const int tokens = metadata.valid_tokens(width);
    const int warp   = static_cast<int>(threadIdx.x) >> 5;
    const int lane   = static_cast<int>(threadIdx.x) & 31;
    const int unit   = static_cast<int>(blockIdx.x) * Warps + warp;
    const int units  = tokens * Geometry::KVHeads;
    if (unit >= units) return;

    const int kv_head               = unit % Geometry::KVHeads;
    const int token                 = unit / Geometry::KVHeads;
    const int position              = positions[0] + token;
    const std::int32_t* block_table = metadata.block_table();
    int physical_page               = lane == 0 ? paged_kv_physical_page(block_table, position) : 0;
    physical_page                   = __shfl_sync(FullMask, physical_page, 0);
    kv_cache_append_full_nvfp4_row<Geometry>(k, v, cache_k, cache_v, scale_k, scale_v, window, batch, token, tokens,
                                             kv_head, physical_page, position, lane, scratch[warp]);
}

template <typename Geometry, typename Metadata>
__launch_bounds__(256) __global__ void kv_cache_append_full_nvfp4_page_kernel(
    const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
    const std::int32_t* __restrict__ positions, Metadata metadata,
    std::uint8_t* __restrict__ cache_k, std::uint8_t* __restrict__ cache_v,
    std::uint8_t* __restrict__ scale_k, std::uint8_t* __restrict__ scale_v, std::int32_t width,
    KVCacheNvfp4Window window) {
    constexpr int Warps         = 8;
    constexpr int TokensPerTile = 8;
    constexpr unsigned FullMask = 0xffffffffU;
    __shared__ float scratch[Warps][kKVCacheNvfp4HeadDim];
    const int tokens        = metadata.valid_tokens(width);
    const int warp          = static_cast<int>(threadIdx.x) >> 5;
    const int lane          = static_cast<int>(threadIdx.x) & 31;
    const int kv_head       = static_cast<int>(blockIdx.y);
    const int base_position = positions[0];
    const int tile_position =
        (base_position / TokensPerTile + static_cast<int>(blockIdx.x)) * TokensPerTile;
    const int token_begin = max(0, tile_position - base_position);
    const int token_end   = min(tokens, tile_position + TokensPerTile - base_position);
    const int token       = token_begin + warp;
    if (token >= token_end) return;
    const std::int32_t* block_table = metadata.block_table();
    int physical_page  = lane == 0 ? block_table[tile_position >> kPagedKVPageShift] : 0;
    physical_page      = __shfl_sync(FullMask, physical_page, 0);
    const int position = base_position + token;
    kv_cache_append_full_nvfp4_row<Geometry>(k, v, cache_k, cache_v, scale_k, scale_v, window, 0, token, tokens,
                                             kv_head, physical_page, position, lane, scratch[warp]);
}

// Fills the stage rows of a wide call's sinks and of the kKVWindowRecentTokens keys before it (with `own_columns`,
// also of the call's own keys, for a call that did not append them) from their window slots. A slot that holds
// another position is replaced by the INT8-G64 encoding of the key's decoded codes. One warp a row and role.
template <typename Geometry, typename Metadata>
__launch_bounds__(256) __global__ void kv_window_stage_nvfp4_kernel(
    const std::int32_t* __restrict__ positions, Metadata metadata, const std::uint8_t* __restrict__ cache_k,
    const std::uint8_t* __restrict__ cache_v, const std::uint8_t* __restrict__ scale_k,
    const std::uint8_t* __restrict__ scale_v, KVWindowPlanes window, KVWindowStage stage, std::int32_t width,
    bool own_columns) {
    __shared__ __align__(16) float scratch[8][kKVCacheNvfp4HeadDim];
    const int warp    = static_cast<int>(threadIdx.x) >> 5;
    const int lane    = static_cast<int>(threadIdx.x) & 31;
    const int unit    = static_cast<int>(blockIdx.x) * 8 + warp;
    const int role    = unit & 1;
    const int kv_head = (unit >> 1) % Geometry::KVHeads;
    const int row     = unit / (2 * Geometry::KVHeads);
    if (row >= stage.stride) return;
    const int first = positions[0];
    const int end   = own_columns ? first + metadata.valid_tokens(width) : first;
    const int key   = row < kKVWindowSinkTokens ? row : first + row - kKVWindowStageLead;
    if (key < 0 || key >= end || kv_window_stage_row(key, first) != row) return;

    const std::int64_t to = static_cast<std::int64_t>(kv_head) * stage.stride + row;
    std::int8_t* codes    = (role ? stage.v_codes : stage.k_codes) + to * kKVCacheNvfp4HeadDim;
    __half* scales        = (role ? stage.v_scales : stage.k_scales) + to * kKVWindowGroups;
    const int window_row  = window.slots == nullptr ? 0 : window.slots[0];
    const int slot        = kv_window_slot(key);
    if (window.tags[kv_window_tag_index<Geometry::KVHeads>(window_row, kv_head, slot, role)] ==
        kv_window_position_tag(key)) {
        const std::int8_t* from_codes = (role ? window.v_codes : window.k_codes) +
                                        kv_window_code_index<Geometry::KVHeads>(window_row, kv_head, slot, 0);
        const __half* from_scales = (role ? window.v_scales : window.k_scales) +
                                    kv_window_scale_index<Geometry::KVHeads>(window_row, kv_head, slot, 0);
        if (lane < kKVCacheNvfp4HeadDim / 16) store_vec(codes + 16 * lane, load_vec<int4>(from_codes + 16 * lane));
        if (lane == 0) store_vec(scales, load_vec<int2>(from_scales));
        return;
    }
    const int physical_page = paged_kv_physical_page(metadata.block_table(), key);
    const int page_offset   = key & kPagedKVPageMask;
    if (lane < kKVCacheNvfp4Groups) {
        const auto represented = kv_cache_nvfp4_dequant_f16x16(
            (role ? cache_v : cache_k) + kv_cache_nvfp4_code_index<Geometry>(
                                             physical_page, kv_head, lane * kKVCacheNvfp4Group, page_offset),
            (role ? scale_v : scale_k)[kv_cache_nvfp4_scale_index<Geometry>(physical_page, kv_head, lane,
                                                                            page_offset)]);
        const int packed[8] = {represented.lo.x, represented.lo.y, represented.lo.z, represented.lo.w,
                               represented.hi.x, represented.hi.y, represented.hi.z, represented.hi.w};
#pragma unroll
        for (int pair = 0; pair < 8; ++pair) {
            store_vec(&scratch[warp][lane * kKVCacheNvfp4Group + 2 * pair],
                      __half22float2(load_vec<__half2>(&packed[pair])));
        }
    }
    __syncwarp();
    float values[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) values[r] = scratch[warp][lane + 32 * r];
    kv_window_store_row(kv_window_encode_row(values), codes, scales, lane);
}

// Moves a wide call's staged rows into their window slots once its attention has read the slots they replace: its
// sinks, then its last kKVWindowRingTokens columns. One warp a row and role.
template <typename Geometry, typename Metadata>
__launch_bounds__(256) __global__ void kv_window_commit_nvfp4_kernel(const std::int32_t* __restrict__ positions,
                                                                     Metadata metadata, KVWindowPlanes window,
                                                                     KVWindowStage stage, std::int32_t width) {
    const int warp    = static_cast<int>(threadIdx.x) >> 5;
    const int lane    = static_cast<int>(threadIdx.x) & 31;
    const int unit    = static_cast<int>(blockIdx.x) * 8 + warp;
    const int role    = unit & 1;
    const int kv_head = (unit >> 1) % Geometry::KVHeads;
    const int item    = unit / (2 * Geometry::KVHeads);
    if (item >= kKVWindowSlots) return;
    const int tail     = metadata.valid_tokens(width) - kKVWindowRingTokens;
    const int column   = item < kKVWindowSinkTokens ? item : tail + item - kKVWindowSinkTokens;
    const int position = positions[0] + column;
    if (column < 0 || (item < kKVWindowSinkTokens && (position >= kKVWindowSinkTokens || column >= tail))) return;

    const std::int64_t from  = static_cast<std::int64_t>(kv_head) * stage.stride + stage.lead + column;
    const std::int8_t* codes = (role ? stage.v_codes : stage.k_codes) + from * kKVCacheNvfp4HeadDim;
    const __half* scales     = (role ? stage.v_scales : stage.k_scales) + from * kKVWindowGroups;
    const int window_row     = window.slots == nullptr ? 0 : window.slots[0];
    const int slot           = kv_window_slot(position);
    std::int8_t* to_codes    = (role ? window.v_codes : window.k_codes) +
                            kv_window_code_index<Geometry::KVHeads>(window_row, kv_head, slot, 0);
    if (lane < kKVCacheNvfp4HeadDim / 16) store_vec(to_codes + 16 * lane, load_vec<int4>(codes + 16 * lane));
    if (lane == 0) {
        store_vec((role ? window.v_scales : window.k_scales) +
                      kv_window_scale_index<Geometry::KVHeads>(window_row, kv_head, slot, 0),
                  load_vec<int2>(scales));
        window.tags[kv_window_tag_index<Geometry::KVHeads>(window_row, kv_head, slot, role)] =
            kv_window_position_tag(position);
    }
}

} // namespace infernix::ops
