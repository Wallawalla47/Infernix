#pragma once

#include "core/tensor.h"

#include <cstdint>

#include <cuda_runtime.h> // cudaStream_t

namespace infernix::ops {

// Most requested tokens one readout column reports.
inline constexpr std::int32_t kReadoutIds = 256;
// Record per column: the column's largest log-probability, its token, then the requested tokens' log-probabilities.
inline constexpr std::int32_t kReadoutRecord = kReadoutIds + 2;
// Contiguous rows one tile reduces, and the most tiles a column has (so the most valid rows: 2,048 x 512).
inline constexpr std::int32_t kReadoutTile         = 2048;
inline constexpr std::int32_t kReadoutMaximumTiles = 512;
// FP32 words one tile leaves in the workspace.
inline constexpr std::int32_t kReadoutTileWords = 4;

/** Tiles of a column of `valid_rows` rows. */
inline constexpr std::int32_t readout_tiles(std::int32_t valid_rows) noexcept {
    return (valid_rows + kReadoutTile - 1) / kReadoutTile;
}

/**
 * Op: Prompt readout of full-vocabulary log-probabilities
 *
 * Math / indexing:
 *   Let l[r,c] be the represented value of logits[r,c], V = valid_rows, n = counts[c] and
 *   L[c] = log(sum_{r<V} exp(l[r,c])). A column with n >= 0 reports
 *
 *     records[0,c]   = max_{r<V} l[r,c] - L[c];
 *     records[1,c]   = the smallest r < V holding that maximum, as an FP32 value (V <= 2^24);
 *     records[2+i,c] = l[ids[i,c],c] - L[c]   for i < n;
 *
 *   an ids entry outside [0,V) reports NaN. A column with n == -1 is skipped, and entries 2+i
 *   with i >= n are left untouched.
 *
 * Logical shapes:
 *   logits is [physical_rows,C]; ids is [kReadoutIds,C]; counts is [C]; records is [kReadoutRecord,C];
 *   workspace is [kReadoutTileWords * readout_tiles(V), C]; C>0 and 1<=V<=physical_rows.
 *
 * Supported domain:
 *   logits is contiguous finite FP32 with valid rows V <= kReadoutTile * kReadoutMaximumTiles; ids
 *   and counts are contiguous I32 with counts in [-1,kReadoutIds]; records and workspace are
 *   contiguous FP32 and workspace is 8-byte aligned. Physical rows [V,physical_rows) take no part.
 *
 * Numeric:
 *   records are FP32 approximations of the formulas above from the represented logits; the
 *   independent oracle evaluates them in FP64. The top token is exact. A column's tiles are fixed
 *   contiguous runs of kReadoutTile rows: each keeps its maximum, its lowest maximum's row and the
 *   FP32 sum of the other rows' exp(l - tile maximum) (the maximum's own unit is left out, so a
 *   near-certain token's log-probability keeps its relative accuracy), and one CTA merges the tiles
 *   in tile order in FP64. A column's record depends on that column alone, whatever C, counts or
 *   other columns hold: the route is deterministic and column invariant.
 *
 * Effects:
 *   Writes the records of the columns with n >= 0 and the whole workspace of those columns; inputs
 *   are preserved. No output may overlap another argument.
 *
 * Workspace:
 *   The caller's, described above; its contents are unspecified afterwards.
 *
 * Execution:
 *   Enqueues two kernels on stream (a skipped column's CTAs return at once) and owns no persistent
 *   state. Capture-safe.
 */
void readout_logits(const Tensor& logits, const Tensor& ids, const Tensor& counts, std::int32_t valid_rows,
                    Tensor& workspace, Tensor& records, cudaStream_t stream);

} // namespace infernix::ops
