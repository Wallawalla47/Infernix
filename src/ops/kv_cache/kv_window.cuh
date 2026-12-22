#pragma once

// Exact recent-key window of the K4V2, NVFP4 and K8V4 KV formats (core/paged_kv_storage.h): slot addressing, the read
// rule, the slot tags and the INT8-G64 row codec of a window slot.
//
// A slot of role r (0 = K, 1 = V) and position p holds INT8-G64 codes of the rotated row R*x
// (the same encoding as the INT8-G64 cache format, kv_cache_int8_quant_params/code) and an odd tag; a zero tag is an
// empty slot.
//   * K4V2: kv_window_tag(p, persistent code words of that row, its FP16 scale bits). A reader recomputes it from the
//     paged row it would otherwise decode and uses the slot only when both agree, so a slot left behind by another
//     history, a rejected or compacted draft, or a trimmed tail is never read: no lifecycle event has to clear slots.
//   * NVFP4 and K8V4: kv_window_position_tag(p). Their readers stage a slot in place of the row's codes, not beside
//     them, so they check which position it holds. That the slot holds the position's current row follows from the
//     order of writes: a position is appended, slot included, by the call that makes it live, after any draft that held
//     it, and tree compaction moves slots with their rows (speculative_tree_compact_kv).
// Either way a slot that does not match falls back to the row's codes.

#include "core/paged_kv_storage.h"
#include "ops/common/memory.cuh"
#include "ops/common/warp.cuh"
#include "ops/kernel/paged_kv_address.cuh"
#include "ops/kv_cache/int8_g64_codec.cuh"
#include "ops/kv_cache/kv_window.h"

#include <cuda_fp16.h>

#include <cstdint>

namespace infernix::ops {

__device__ __forceinline__ int kv_window_slot(int position) {
    return position < kKVWindowSinkTokens
               ? position
               : kKVWindowSinkTokens + (position & (kKVWindowRingTokens - 1));
}

// Element offset of window code d of (slot, kv_head, row) in a [256, slots, Hkv, rows] plane.
template <int KVHeads>
__device__ __forceinline__ std::int64_t kv_window_code_index(int row, int kv_head, int slot,
                                                             int d) {
    return (((static_cast<std::int64_t>(row) * KVHeads + kv_head) * kKVWindowSlots) + slot) *
               kD256KVCacheHeadDim +
           d;
}

template <int KVHeads>
__device__ __forceinline__ std::int64_t kv_window_scale_index(int row, int kv_head, int slot,
                                                              int group) {
    return (((static_cast<std::int64_t>(row) * KVHeads + kv_head) * kKVWindowSlots) + slot) *
               kKVWindowGroups +
           group;
}

template <int KVHeads>
__device__ __forceinline__ std::int64_t kv_window_tag_index(int row, int kv_head, int slot,
                                                            int role) {
    return (((static_cast<std::int64_t>(row) * KVHeads + kv_head) * kKVWindowSlots) + slot) * 2 +
           role;
}

// FNV-1a over 32-bit words, finalized and forced odd. `words` are the persistent code bytes of
// the row as little-endian u32 words; `scale_bits` is its FP16 scale.
__device__ __forceinline__ std::uint32_t kv_window_tag_begin(int position) {
    return (2166136261u ^ static_cast<std::uint32_t>(position)) * 16777619u;
}

__device__ __forceinline__ std::uint32_t kv_window_tag_step(std::uint32_t hash,
                                                            std::uint32_t word) {
    return (hash ^ word) * 16777619u;
}

__device__ __forceinline__ std::uint32_t kv_window_tag_finish(std::uint32_t hash,
                                                              std::uint32_t scale_bits) {
    hash = kv_window_tag_step(hash, scale_bits);
    hash ^= hash >> 15;
    hash *= 0x2c1b3c6du;
    hash ^= hash >> 12;
    return hash | 1u;
}

template <int Words>
__device__ __forceinline__ std::uint32_t kv_window_tag(int position, const std::uint32_t* words,
                                                       std::uint32_t scale_bits) {
    std::uint32_t hash = kv_window_tag_begin(position);
#pragma unroll
    for (int i = 0; i < Words; ++i) hash = kv_window_tag_step(hash, words[i]);
    return kv_window_tag_finish(hash, scale_bits);
}

// NVFP4's and K8V4's tag of a slot that holds `position`.
__device__ __forceinline__ std::int32_t kv_window_position_tag(int position) { return position * 2 + 1; }

// The read rule: query position `query` reads key `key` from its exact INT8-G64 row (a window slot,
// or the call's own staged row) when the key is a sink or lies within kKVWindowRecentTokens before
// the query, and from its stored codes otherwise. It depends on positions only, never on how a
// sequence was split into calls.
__device__ __forceinline__ bool kv_window_exact_key(int key, int query) {
    return key < kKVWindowSinkTokens || key >= query - kKVWindowRecentTokens;
}

// For a CTA whose queries span positions [first, last]: keys outside [lo, hi) are read the same way
// by every query (exactly from kKVWindowRecentTokens before `first`, from codes below that), keys
// in the band [lo, hi) exactly by some queries and from codes by others. Without a window every
// key reads its codes and the band is empty.
struct KVWindowBand {
    int lo;
    int hi;
};

__device__ __forceinline__ KVWindowBand kv_window_band(int first, int last, bool window) {
    if (!window) return {0, 0};
    const int lo = max(kKVWindowSinkTokens, first - kKVWindowRecentTokens);
    return {lo, max(lo, last - kKVWindowRecentTokens)};
}

// A tile's first pass reads band keys exactly and keys outside the band as every query does; a
// tile meeting the band takes a second pass over its band keys' codes. Each (key, query) pair is
// kept in exactly one pass.
__device__ __forceinline__ bool kv_window_pass_keeps(int key, int query, KVWindowBand band, bool band_codes) {
    if (key < band.lo || key >= band.hi) return !band_codes;
    return band_codes != kv_window_exact_key(key, query);
}

// Pass v of a key-block sweep whose blocks [band_first, band_first + band_blocks) meet the band:
// every block once, each band block a second time (its codes pass) right after its first pass.
struct KVWindowTilePass {
    int block;
    bool band_codes;
};

__device__ __forceinline__ KVWindowTilePass kv_window_tile_pass(int v, int band_first, int band_blocks) {
    if (v < band_first) return {v, false};
    const int d = v - band_first;
    if (d < 2 * band_blocks) return {band_first + (d >> 1), (d & 1) != 0};
    return {v - band_blocks, false};
}

// The INT8-G64 row of a rotated D256 row as its warp holds it: lane l has dimensions 64g + l and 64g + 32 + l of each
// group g, and every lane the group scales.
struct KVWindowRow {
    std::int8_t codes[2 * kKVWindowGroups];
    __half scales[kKVWindowGroups];
};

// One warp encodes a rotated D256 row, lane l holding dimensions 32r + l in values[r] (as kv_cache_vq_store_row's
// window copy).
__device__ __forceinline__ KVWindowRow kv_window_encode_row(const float (&values)[8]) {
    KVWindowRow row;
#pragma unroll
    for (int g = 0; g < kKVWindowGroups; ++g) {
        const float x0       = values[2 * g];
        const float x1       = values[2 * g + 1];
        const auto quant     = kv_cache_int8_quant_params(warp_max(fmaxf(fabsf(x0), fabsf(x1))));
        row.codes[2 * g]     = kv_cache_int8_quant_code(x0, quant.inverse_scale);
        row.codes[2 * g + 1] = kv_cache_int8_quant_code(x1, quant.inverse_scale);
        row.scales[g]        = quant.scale;
    }
    return row;
}

__device__ __forceinline__ void kv_window_store_row(const KVWindowRow& row, std::int8_t* codes, __half* scales,
                                                    int lane) {
#pragma unroll
    for (int g = 0; g < kKVWindowGroups; ++g) {
        codes[64 * g + lane]      = row.codes[2 * g];
        codes[64 * g + 32 + lane] = row.codes[2 * g + 1];
        if (lane == 0) scales[g] = row.scales[g];
    }
}

// Writes the NVFP4 or K8V4 window slot of `position` (role 0 = K, 1 = V) in window row `window_row`.
template <int KVHeads>
__device__ __forceinline__ void kv_window_store_slot(const KVWindowPlanes& window, int window_row, int kv_head,
                                                     int position, int role, const KVWindowRow& row, int lane) {
    const int slot = kv_window_slot(position);
    kv_window_store_row(row,
                        (role ? window.v_codes : window.k_codes) +
                            kv_window_code_index<KVHeads>(window_row, kv_head, slot, 0),
                        (role ? window.v_scales : window.k_scales) +
                            kv_window_scale_index<KVHeads>(window_row, kv_head, slot, 0),
                        lane);
    if (lane == 0) {
        window.tags[kv_window_tag_index<KVHeads>(window_row, kv_head, slot, role)] = kv_window_position_tag(position);
    }
}

// Row of key `key` in a KV head's stage rows (kv_window.h) for a call whose first position is `first`.
__device__ __forceinline__ int kv_window_stage_row(int key, int first) {
    return key < kKVWindowSinkTokens ? key : kKVWindowStageLead + key - first;
}

// Eight represented FP16 values of a window row: RN(code * scale).
__device__ __forceinline__ int4 kv_window_dequant_f16x8(int2 codes, __half scale) {
    const int words[2]   = {codes.x, codes.y};
    const __half2 scales = __halves2half2(scale, scale);
    // FP16 bits 0x6400 | u are 1024 + u exactly for u in [0, 256); a code c is u - 128 with its sign bit flipped.
    const __half2 origin = __float2half2_rn(1152.0F);
    int half_bits[4];
#pragma unroll
    for (int w = 0; w < 2; ++w) {
        const unsigned u        = static_cast<unsigned>(words[w]) ^ 0x80808080U;
        const unsigned pairs[2] = {0x64006400U | (u & 0xFFU) | ((u & 0xFF00U) << 8),
                                   0x64006400U | ((u >> 16) & 0xFFU) | ((u >> 8) & 0xFF0000U)};
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const __half2 value  = __hmul2(__hsub2(load_vec<__half2>(&pairs[p]), origin), scales);
            half_bits[2 * w + p] = load_vec<int>(&value);
        }
    }
    return make_int4(half_bits[0], half_bits[1], half_bits[2], half_bits[3]);
}

__device__ __forceinline__ void kv_window_dequant_f16x16(const std::int8_t* codes, __half scale, int4& lo, int4& hi) {
    const int4 raw = load_vec<int4>(codes);
    lo             = kv_window_dequant_f16x8(make_int2(raw.x, raw.y), scale);
    hi             = kv_window_dequant_f16x8(make_int2(raw.z, raw.w), scale);
}

} // namespace infernix::ops
