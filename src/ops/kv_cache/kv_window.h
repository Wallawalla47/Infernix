#pragma once

// The exact recent-key window's planes and a wide call's staged rows, as kernels take them by value (slot addressing and
// the row codec: kv_window.cuh).

#include "core/paged_kv_cache.h"

#include <cuda_fp16.h>

#include <cstdint>

namespace infernix::ops {

// The planes of a PagedKVWindowView; null `tags`: no window.
struct KVWindowPlanes {
    std::int8_t* k_codes      = nullptr;
    std::int8_t* v_codes      = nullptr;
    __half* k_scales          = nullptr;
    __half* v_scales          = nullptr;
    std::int32_t* tags        = nullptr;
    // Window row of each batch row (null: the planes belong to the one sequence, row 0).
    const std::int32_t* slots = nullptr;
};

inline KVWindowPlanes make_kv_window_planes(const PagedKVWindowView& window) {
    return {
        .k_codes  = static_cast<std::int8_t*>(window.k_codes.data),
        .v_codes  = static_cast<std::int8_t*>(window.v_codes.data),
        .k_scales = static_cast<__half*>(window.k_scales.data),
        .v_scales = static_cast<__half*>(window.v_scales.data),
        .tags     = static_cast<std::int32_t*>(window.tags.data),
        .slots    = static_cast<const std::int32_t*>(window.slots.data),
    };
}

// Exact rows of a call's own columns outside the window's slots, by sequence and KV head: `stride` rows a head, column c
// at row `lead` + c. A wide dense prompt call's stage holds every exact row it reads: its kKVWindowStageLead lead rows
// are the sinks (row j = key j), then the kKVWindowRecentTokens keys before the call's first position B (row
// kKVWindowStageLead + j - B = key j, which the call's own columns continue). Null `k_codes`: nothing is staged.
struct KVWindowStage {
    std::int8_t* k_codes = nullptr; // [256, stride, Hkv] INT8-G64 codes of the rotated rows
    std::int8_t* v_codes = nullptr;
    __half* k_scales     = nullptr; // [4, stride, Hkv]
    __half* v_scales     = nullptr;
    int stride           = 0;
    int lead             = 0;
    std::int32_t* tags   = nullptr; // [2, stride, Hkv], or null: the slots' tags, for rows committed with them
};

inline constexpr int kKVWindowStageLead = kKVWindowSinkTokens + kKVWindowRecentTokens;

template <class Allocator>
KVWindowStage allocate_kv_window_stage(Allocator& allocator, int width, int kv_heads) {
    const int stride = kKVWindowStageLead + width;
    return {
        .k_codes  = static_cast<std::int8_t*>(allocator.alloc(DType::I8, {kD256KVCacheHeadDim, stride, kv_heads}).data),
        .v_codes  = static_cast<std::int8_t*>(allocator.alloc(DType::I8, {kD256KVCacheHeadDim, stride, kv_heads}).data),
        .k_scales = static_cast<__half*>(allocator.alloc(DType::FP16, {kKVWindowGroups, stride, kv_heads}).data),
        .v_scales = static_cast<__half*>(allocator.alloc(DType::FP16, {kKVWindowGroups, stride, kv_heads}).data),
        .stride   = stride,
        .lead     = kKVWindowStageLead,
    };
}

} // namespace infernix::ops
