#pragma once

// Host-side shape rule of DSpark's full-layer attention launch width. A pure function of the round's shape, so it runs on
// the CPU and a graph key can name its result.

#include "infernix/ops/inkling2_dspark.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <span>

namespace infernix::models::inkling2 {

// The launch bucket widths (splits): the full layer's active splits at a live span of 1K, 2K and 4K keys (+ the block's
// 8) are 9, 17 and 33, so contexts up to those take 10, 18 and 34 CTAs a KV head and block; longer ones the whole width.
// Same bits as the whole launch; the attention op is 14-17 % faster at contexts up to 2,000 tokens, never slower beyond
// noise (RTX 5090, 2026-12-17).
inline constexpr std::array<std::int32_t, 3> kFullLaunchBuckets{10, 18, 34};

// The full layer's launch width for rounds whose blocks start at `firsts` (their anchor positions), over `splits` logical
// splits: the smallest bucket that holds the active splits of every block (dspark_active_splits of its key count first +
// 8), 0 (the whole launch, the startup graphs) when none narrows it. The active count is NOT monotonic in the key count
// (5,376 keys: 42 splits of 128; 5,377 keys: 34 of 160), so the widest block is the one with the most active splits, not
// the one with the most keys.
[[nodiscard]] inline std::int32_t full_launch_splits(std::span<const std::int32_t> firsts, std::int32_t splits) noexcept {
    std::int32_t active = 0;
    for (const std::int32_t first : firsts) {
        active = std::max(active, ops::inkling2::dspark_active_splits(first + ops::inkling2::kDSparkBlock, splits));
    }
    for (const std::int32_t bucket : kFullLaunchBuckets) {
        if (active <= bucket && bucket < splits) { return bucket; }
    }
    return 0;
}
[[nodiscard]] inline std::int32_t full_launch_splits(std::int32_t first, std::int32_t splits) noexcept {
    return full_launch_splits(std::span<const std::int32_t>(&first, 1), splits);
}

} // namespace infernix::models::inkling2
