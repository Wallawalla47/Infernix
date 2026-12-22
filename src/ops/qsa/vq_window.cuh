#pragma once

// The exact-window read rule of QSA's kernels for the storages that have a window (k4v2, nvfp4 and k8v4;
// core/paged_kv_storage.h, ops/kv_cache/kv_window.cuh), shared by the decode and prompt kernels.

#include "core/paged_kv_storage.h"
#include "ops/kv_cache/kv_window.cuh"
#include "ops/qsa/qsa_prompt.h"

#include <cstdint>

namespace infernix::ops::detail {

// How a query at position `query` of a call starting at `first` reads key `key`: 0 from its codes,
// 1 from its window slot (when the slot's tag matches), 2 from the call's staged
// row (a wide call's own columns).
__device__ __forceinline__ int vq_read_mode(const QsaVqWindow& w, int key, int query, int first) {
    if (w.tags == nullptr || !(key < kKVWindowSinkTokens || key >= query - kKVWindowRecentTokens)) { return 0; }
    return w.staged_width > 0 && key >= first ? 2 : 1;
}

// Row index of (window row, kv_head, slot) in the window planes (kv_window.cuh's indices for a
// runtime head count): codes at row * 256, group scales at row * 4, tags at row * 2 + role.
__device__ __forceinline__ std::int64_t vq_window_row(int row, int kv_head, int kv_heads, int slot) {
    return (static_cast<std::int64_t>(row) * kv_heads + kv_head) * kKVWindowSlots + slot;
}

// Row index of a staged call column (staging [256, width, Hkv, batch]).
__device__ __forceinline__ std::int64_t vq_staged_row(const QsaVqWindow& w, int sequence, int kv_head, int kv_heads,
                                                      int column) {
    return (static_cast<std::int64_t>(sequence) * kv_heads + kv_head) * w.staged_width + column;
}

// Where an NVFP4 or K8V4 query reads key `key`: its codes (mode 0), or row `row` of the window planes (mode 1; the slot
// holds the key, or the codes stand in for it) or of the call's staged rows (mode 2).
struct QsaExactRow {
    int mode;
    std::int64_t row;
};

__device__ __forceinline__ QsaExactRow nvfp4_exact_row(const QsaVqWindow& w, int key, int query, int first, int sequence,
                                                       int window_row, int kv_head, int kv_heads) {
    const int mode = vq_read_mode(w, key, query, first);
    if (mode == 2) { return {2, vq_staged_row(w, sequence, kv_head, kv_heads, key - first)}; }
    if (mode == 0) { return {0, 0}; }
    const std::int64_t row = vq_window_row(window_row, kv_head, kv_heads, kv_window_slot(key));
    const int2 tags        = load_vec<int2>(w.tags + 2 * row);
    const int tag          = kv_window_position_tag(key);
    return {tags.x == tag && tags.y == tag ? 1 : 0, row};
}

} // namespace infernix::ops::detail
