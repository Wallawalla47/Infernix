#pragma once

// The exact rows of one call's own columns, kept outside the exact recent-key window (core/paged_kv_storage.h). A call
// whose sequences are alternative continuations of one lane (a tree round's paths) cannot write the lane's window: every
// path would write the same slots. Its paths read the lane's window and their own rows from here (ops/qsa.h
// QsaKVLayer::held), and ops::kv_window_commit_rows moves the rows of the path that is kept into the window.
//
// Rows are held in one block of five planes, each starting on a 256-byte boundary: K codes and V codes (I8 [256, width,
// Hkv, paths]), K and V group scales (FP16 [4, ...]) and tags (I32 [2, ...]), as in PagedKVWindowView.

#include "core/paged_kv_cache.h"
#include "core/paged_kv_storage.h"

#include <cstddef>
#include <cstdint>

namespace infernix {

// The block of `columns` columns in all, however they are split into paths.
[[nodiscard]] inline std::size_t kv_window_rows_bytes(std::int32_t columns, std::int32_t kv_heads) {
    const std::size_t rows = static_cast<std::size_t>(columns) * static_cast<std::size_t>(kv_heads);
    static_assert(kD256KVCacheHeadDim == 256 && kKVWindowGroups == 4);
    return 2 * rows * kD256KVCacheHeadDim + 3 * ((8 * rows + 255) / 256 * 256);
}

[[nodiscard]] inline PagedKVWindowView kv_window_rows_view(void* base, std::int32_t width, std::int32_t kv_heads,
                                                           std::int32_t paths) {
    const std::size_t rows  = static_cast<std::size_t>(width) * paths * static_cast<std::size_t>(kv_heads);
    const std::size_t codes = rows * kD256KVCacheHeadDim, small = (8 * rows + 255) / 256 * 256;
    auto* at = static_cast<std::byte*>(base);
    return {.k_codes  = Tensor(at, DType::I8, {kD256KVCacheHeadDim, width, kv_heads, paths}),
            .v_codes  = Tensor(at + codes, DType::I8, {kD256KVCacheHeadDim, width, kv_heads, paths}),
            .k_scales = Tensor(at + 2 * codes, DType::FP16, {kKVWindowGroups, width, kv_heads, paths}),
            .v_scales = Tensor(at + 2 * codes + small, DType::FP16, {kKVWindowGroups, width, kv_heads, paths}),
            .tags     = Tensor(at + 2 * codes + 2 * small, DType::I32, {2, width, kv_heads, paths}),
            .slots    = {}};
}

// Paths [first, first + count) of `rows`.
[[nodiscard]] inline PagedKVWindowView kv_window_rows_slice(const PagedKVWindowView& rows, std::int32_t first,
                                                            std::int32_t count) {
    return {.k_codes  = rows.k_codes.slice(3, first, count),
            .v_codes  = rows.v_codes.slice(3, first, count),
            .k_scales = rows.k_scales.slice(3, first, count),
            .v_scales = rows.v_scales.slice(3, first, count),
            .tags     = rows.tags.slice(3, first, count),
            .slots    = {}};
}

} // namespace infernix
