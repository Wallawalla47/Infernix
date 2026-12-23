#pragma once

// An MXFP4 expert's down matrix in the load's own form, "tall": what one hidden unit multiplies lies together.
//
// Mistral 5's routed experts end in a clamped ReLU² that leaves most of a column's 4,096 hidden units at zero: 86 % over
// two texts of 100 tokens (the checkpoint's arithmetic on the CPU, 2026-12-21; 72 to 93 % by layer). The stored record
// (mxfp4_expert_rg16_v1) keeps four units of 16 output rows in 32 bytes, and 43 % of those hold a unit that is not zero.
// In the tall form a unit's codes for 128 output rows are one aligned 64-byte line, so the CPU route and the GPU's narrow
// kernels read the lines of the live units alone: 0.32 MB of the down matrix's 1.67 for one column.
//
// The matrix [H, I] is H / 128 bands of 128 rows, each I / 32 units of 2,176 bytes, the bytes of the eight rg16 units
// they replace, so a band lies where its eight row groups lay:
//   byte 64 k + line_byte(a, i): element k (0..31) of rows 16 a + i (low nibble) and 16 a + i + 8 (high), a and i in 0..7;
//   byte 2,048 + r:              the scale word of row r of the band.
// The up matrix keeps the stored form. A block of zero codes adds nothing under any scale word: in a row whose words span
// more than 26 binades it takes the row's reference, so no reader of the tall form looks for such blocks. The products are
// exact, so an expert's outputs are the same bits from either form.

#include "ops/offloaded_sparse_moe/cpu/w4a4_expert.h"

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
#    define INFERNIX_TALL_HD __host__ __device__ __forceinline__
#else
#    define INFERNIX_TALL_HD inline
#endif

namespace infernix::ops::offloaded_moe::tall {

inline constexpr int kRows      = 128;            // output rows of a band
inline constexpr int kGroups    = kRows / 16;     // its row groups of the stored form
inline constexpr int kLineBytes = kRows / 2;      // an element's codes
inline constexpr int kScales    = 32 * kLineBytes; // a unit's scale words start here
inline constexpr int kUnitBytes = kScales + kRows;
static_assert(kUnitBytes == kGroups * static_cast<int>(kMxfp4UnitBytes) && kUnitBytes % kLineBytes == 0);
static_assert(kMistral5Shape.hidden % kRows == 0 && mxfp4_up_bytes(kMistral5Shape) % kLineBytes == 0);

// The byte of an element's line with the codes of rows 16 a + i and 16 a + i + 8. The lines of four elements, their bytes
// interleaved (unpacklo / unpackhi within 128-bit lanes), give each row group's quads with i = 0..7 in order.
[[nodiscard]] INFERNIX_TALL_HD constexpr int line_byte(int a, int i) {
    return 32 * (a >> 2) + 16 * (i >> 2) + 4 * (a & 3) + (i & 3);
}

// A row whose live scale words span more binades than an int64 sum takes (26): `refs` holds this instead of a reference.
inline constexpr std::uint8_t kWideRow = 0;

// Rewrites a stored record's down matrix in the tall form, in place, and writes refs[H]: each row's reference, a scale
// word at most the smallest of its live blocks and at most 26 below its largest, or kWideRow.
void raise_down_matrix(const ExpertShape& shape, std::uint8_t* record, std::uint8_t* refs);

} // namespace infernix::ops::offloaded_moe::tall
