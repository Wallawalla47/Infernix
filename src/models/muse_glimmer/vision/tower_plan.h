#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace infernix::models::muse_glimmer::vision {

struct TowerGrid { std::uint32_t time, height, width; };

struct PositionTaps {
    std::array<std::uint32_t, 4> index;
    std::array<float, 4> coefficient;
};

struct TowerPlan {
    // One permutation, used across all layers: window-order index -> raster index.
    // A global block keeps the permutation and widens its segments to one temporal group each.
    std::vector<std::uint32_t> raster;
    std::vector<std::uint32_t> exec_at;
    std::vector<std::uint32_t> global_end;
    std::vector<std::uint32_t> window_end;
    std::vector<std::array<std::uint32_t, 2>> rotary_wh1;
    std::vector<PositionTaps> learned_position; // raster order; ij/raster lookup of learned table.
};

[[nodiscard]] TowerPlan make_tower_plan(std::span<const TowerGrid> media,
                                       std::uint32_t window_edge = 32,
                                       std::uint32_t position_side = 32,
                                       std::size_t max_rows = 1U << 20);

// Pool contiguous raster-order 2x2 cells for video, then produce the exact channel-major
// 2x2 merge: [c0, top-left/top-right/bottom-left/bottom-right, c1, ...].
[[nodiscard]] std::vector<float> pool_merge_raster(std::span<const float> input, TowerGrid grid,
                                                  std::uint32_t hidden, std::uint32_t pool);

} // namespace infernix::models::muse_glimmer::vision
