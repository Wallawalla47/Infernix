#pragma once

#include "infernix/ops/packed_rows.h"

#include <cstdint>

namespace infernix::ops::detail {

// PackedRows among a kernel's arguments. Null pointers: a rectangle, `width` columns a sequence. The arrays come with the round's inputs,
// before the graph starts, so a kernel may read them ahead of its programmatic wait.
struct PackedColumns {
    const std::int32_t* first = nullptr; // [sequences + 1]
    const std::int32_t* row   = nullptr; // [columns]

    static PackedColumns of(const PackedRows* rows) {
        if (rows == nullptr) { return {}; }
        return {static_cast<const std::int32_t*>(rows->first.data), static_cast<const std::int32_t*>(rows->row.data)};
    }

    // Sequence b's first column, and the column behind its last.
    __device__ __forceinline__ std::int32_t begin(std::int32_t b, std::int32_t width) const {
        return first == nullptr ? b * width : first[b];
    }
    __device__ __forceinline__ std::int32_t end(std::int32_t b, std::int32_t width) const {
        return first == nullptr ? (b + 1) * width : first[b + 1];
    }
    // The sequence of column t.
    __device__ __forceinline__ std::int32_t sequence(std::int32_t t, std::int32_t width) const {
        return first == nullptr ? t / width : row[t];
    }
};

} // namespace infernix::ops::detail
