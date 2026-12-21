#pragma once

// Muse Glimmer 1.5's target K/V of every lane: K BF16 and V FP16, 256 values a position and layer (2 heads of 128), or on
// the global layers --kv-dtype's codes, with a side record (scales, or bf16p's exponents) a head.
//
// - The 13 global layers share one pool of 64-position pages. A page holds one plane of K and one of V a layer, rows of 256
//   contiguous values; a lane finds its pages through its row of the execution table.
// - The 39 sliding-window layers keep a ring of kTargetRingSlots positions a lane: the window and one spare unit, so a call
//   of up to kRingSpareRows rows writes its keys straight into the ring and a rejected row costs nothing. A lane's rings
//   are contiguous (layer by layer, K then V), so its state image is one copy.

#include "infernix/ops/inkling2_attention.h"
#include "core/layout.h"
#include "core/paged_kv_cache.h"
#include "infernix/types.h"
#include "models/muse_glimmer/execution/target_attention_mma.h"
#include "models/muse_glimmer/geometry.h"

#include <cstddef>
#include <cstdint>

namespace infernix::models::muse_glimmer {

inline constexpr std::uint32_t kRingLaneRows  = kTargetLocalLayers * 2 * kTargetRingSlots;
inline constexpr std::size_t kRingLaneBytes   = std::size_t{kRingLaneRows} * kKvRowBytes;
inline constexpr std::uint32_t kPageTokens    = static_cast<std::uint32_t>(kPagedKVPageSize);

// The codec of a --kv-dtype: the shared ones of rows of 128 values.
[[nodiscard]] constexpr ops::inkling2::KvCodec target_codec(KvCacheStorage kv) noexcept {
    using ops::inkling2::KvCodec;
    switch (kv) {
    case KvCacheStorage::BFloat16: return KvCodec::Bf16;
    case KvCacheStorage::Bf16Packed: return KvCodec::Bf16Packed;
    case KvCacheStorage::Int8Group64: return KvCodec::Int8G64;
    case KvCacheStorage::Fp8E4M3Row256: return KvCodec::Fp8Row;
    case KvCacheStorage::Nvfp4Group16: return KvCodec::Nvfp4G16;
    case KvCacheStorage::Fp8KeyNvfp4Value: return KvCodec::Fp8KeyNvfp4V;
    case KvCacheStorage::Vq2: return KvCodec::Vq2;
    case KvCacheStorage::Q4KeyVq2Value: return KvCodec::Q4KeyVq2V;
    }
    return KvCodec::Bf16;
}

// A page of every global layer's K and V.
[[nodiscard]] constexpr std::size_t page_group_bytes(KvCacheStorage kv) noexcept {
    const auto row = ops::inkling2::kv_row_bytes(target_codec(kv)); // a head's
    const std::size_t both = kv == KvCacheStorage::BFloat16
                                 ? 2 * kKvRowBytes
                                 : std::size_t{kTargetKvHeads} * (row.key_code + row.key_side + row.value_code + row.value_side);
    return std::size_t{kTargetGlobalLayers} * kPageTokens * both;
}

// The bytes of a position's row in each plane of a global layer; without side records those are 0.
struct KvPlaneBytes {
    int key = 0, value = 0, key_side = 0, value_side = 0;
};
[[nodiscard]] constexpr KvPlaneBytes kv_plane_bytes(KvCacheStorage kv) noexcept {
    if (kv == KvCacheStorage::BFloat16) { return {static_cast<int>(kKvRowBytes), static_cast<int>(kKvRowBytes), 0, 0}; }
    const auto row       = ops::inkling2::kv_row_bytes(target_codec(kv));
    constexpr auto heads = kTargetKvHeads;
    return {static_cast<int>(heads * row.key_code), static_cast<int>(heads * row.value_code), static_cast<int>(heads * row.key_side), static_cast<int>(heads * row.value_side)};
}

[[nodiscard]] constexpr std::uint32_t pages_through(std::uint32_t end) noexcept {
    return end / kPageTokens + (end % kPageTokens != 0 ? 1U : 0U);
}

// A layer's history planes over every lane.
struct TargetPlanes {
    std::uint16_t *key = nullptr, *value = nullptr;               // BF16 and FP16, or with side records codes
    std::uint16_t *key_scales = nullptr, *value_scales = nullptr; // the side records
};

struct TargetStateLayout {
    std::uint32_t lanes = 0, pages_per_lane = 0;
    KvCacheStorage kv = KvCacheStorage::BFloat16; // the global layers'
    DeviceKVPagePoolLayout pool;
    TensorRegion tables; // I32 [pages_per_lane, lanes]
    LayoutRegion rings;
    // bf16p: I32 [lanes], a lane's first position with no packed form, or -1 (none); then a tree call's columns, not -1 where a column's
    // row has none.
    TensorRegion unpackable;

    [[nodiscard]] std::size_t ring_bytes() const noexcept { return rings.bytes; }
    [[nodiscard]] std::uint32_t* unpackable_flags(DeviceSpan backing) const {
        return kv == KvCacheStorage::Bf16Packed ? static_cast<std::uint32_t*>(unpackable.bind(backing).data) : nullptr;
    }
    [[nodiscard]] TargetPlanes planes(DeviceSpan backing, std::uint32_t layer) const;
};

// `positions`: the last position a lane can write, exclusive (the context and a verification round's overhang). `tree_columns`: the most
// of a tree call.
[[nodiscard]] TargetStateLayout plan_target_state(LayoutBuilder& builder, std::uint32_t lanes, std::uint32_t positions,
                                                  std::uint32_t pages, KvCacheStorage kv = KvCacheStorage::BFloat16,
                                                  std::uint32_t tree_columns = 0);

} // namespace infernix::models::muse_glimmer
