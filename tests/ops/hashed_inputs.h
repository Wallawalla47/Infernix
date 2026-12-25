#pragma once

// Inputs and row samples for the dense projections' tests. A kernel that reads another group's or
// column's activation scale, or another tile's weight rows, must give other numbers: values are hashed
// in every coordinate (quantized_weight.h does the same for the packed weights), each 16-row group and
// each column has its own power of two, and the sampled rows cover a tile's edges and interior.

#include "ops/op_tester.h"
#include "ops/quantized_weight.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace infernix::test::hashed_inputs {

inline std::uint32_t word(std::uint32_t seed, std::uint32_t stream, std::int64_t row, std::int64_t column) {
    return static_cast<std::uint32_t>(quantized_weight::detail::fixture_word(
        seed, stream, static_cast<std::uint64_t>(row), static_cast<std::uint64_t>(column)));
}

// 0 to 3: 0 to 2 of the 16-row group in this column, plus 0 or 1 of the column. A group's and a column's
// largest magnitude, and with them their quantization scales, then differ from their neighbours'.
inline int gain_exponent(std::uint32_t seed, std::int64_t row, std::int64_t column) {
    return static_cast<int>(word(seed, 101U, row / 16, column) % 3U + word(seed, 102U, 0, column) % 2U);
}

// An integer in [0, 255], with no period in rows or columns.
inline int byte(std::uint32_t seed, std::int64_t row, std::int64_t column) {
    return static_cast<int>(word(seed, 103U, row, column) >> 24);
}

// BF16 bits [rows, columns], column major: (byte - 128) / 256 divided by the gain. Scaled down only, so
// no static activation scale saturates where it did not before.
inline std::vector<std::uint16_t> activation_bits(std::int32_t rows, std::int32_t columns, std::uint32_t seed) {
    std::vector<std::uint16_t> result(static_cast<std::size_t>(rows) * columns);
    for (std::int32_t column = 0; column < columns; ++column) {
        for (std::int32_t row = 0; row < rows; ++row) {
            const float value = static_cast<float>(byte(seed, row, column) - 128) * (1.0F / 256.0F);
            result[static_cast<std::size_t>(column) * rows + row] =
                test::f32_to_bf16(std::ldexp(value, -gain_exponent(seed, row, column)));
        }
    }
    return result;
}

// Up to `count` rows spread over [0, extent) at varying offsets of a 128-row tile (all 16 offsets of a
// 16-row group from 16 rows on), with the first and last row and both sides of the first tile edge.
inline std::vector<std::int32_t> spread_rows(std::int32_t extent, std::int32_t count = 32) {
    std::vector<std::int32_t> result;
    if (extent <= count + 4) {
        for (std::int32_t row = 0; row < extent; ++row) { result.push_back(row); }
        return result;
    }
    for (std::int32_t i = 0; i < count; ++i) {
        const auto at     = static_cast<std::int32_t>(static_cast<std::int64_t>(i) * (extent - 1) / (count - 1));
        const auto offset = static_cast<std::int32_t>((static_cast<std::int64_t>(i) * 37) % 128);
        result.push_back(std::min(extent - 1, (at & ~127) + offset));
    }
    for (const std::int32_t row : {0, 127, 128, extent - 1}) {
        if (row >= 0 && row < extent) { result.push_back(row); }
    }
    std::sort(result.begin(), result.end());
    result.erase(std::unique(result.begin(), result.end()), result.end());
    return result;
}

} // namespace infernix::test::hashed_inputs
