#include "models/muse_glimmer/vision/cuda_geometry.h"
#include "ops/common/canonical_math.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace v = infernix::models::muse_glimmer::vision;

void require(bool yes, const char* why) {
    if (!yes) { throw std::runtime_error(why); }
}

int main() {
    try {
        const std::array grids{v::TowerGrid{2, 4, 36}, v::TowerGrid{1, 2, 4}};
        auto p = v::make_tower_plan(grids);
        const auto global = v::make_cuda_attention_schedule(p, true);
        const auto local = v::make_cuda_attention_schedule(p, false);
        require(global.bounds == std::vector<std::int32_t>{0, 144, 288, 296},
                "global segments must not mix temporal groups or media items");
        require(local.bounds == std::vector<std::int32_t>{0, 128, 144, 272, 288, 296},
                "window tiles or truncated border segments are wrong");
        require(local.cos == global.cos && local.sin == global.sin &&
                local.cos.size() == 296 * 48 && local.sin.size() == local.cos.size(),
                "full and window blocks must reuse BF16 axial position planes");
        require(std::equal(local.cos.begin(), local.cos.begin() + 144 * 48, local.cos.begin() + 144 * 48),
                "rotary axes must repeat per time group");
        require(v::make_cuda_segments(p, true) == global.bounds && v::make_cuda_segments(p, false) == local.bounds, "the bounds alone are the schedule's");
        // Every row's rotations by the formula, one value at a time: 48 frequencies, the first 24 of the row's x, the others of its y.
        for (const auto& shape : {std::vector<v::TowerGrid>{{2, 4, 36}, {1, 2, 4}}, std::vector<v::TowerGrid>{{1, 64, 48}}, std::vector<v::TowerGrid>{{1, 2, 300}}}) {
            const auto plan     = v::make_tower_plan(shape);
            const auto schedule = v::make_cuda_attention_schedule(plan, false);
            require(schedule.cos.size() == plan.rotary_wh1.size() * 48 && schedule.sin.size() == schedule.cos.size(), "a row has 48 rotations");
            for (std::size_t row = 0; row < plan.rotary_wh1.size(); ++row) {
                for (std::size_t i = 0; i < 48; ++i) {
                    const float phi = float(plan.rotary_wh1[row][i / 24]) * (1.0F / std::pow(10000.0F, float(i % 24) / 24));
                    require(schedule.cos[48 * row + i] == infernix::ops::canon::f32_to_bf16_rn(std::cos(phi)) &&
                                schedule.sin[48 * row + i] == infernix::ops::canon::f32_to_bf16_rn(std::sin(phi)),
                            "a rotation differs from its formula");
                }
            }
        }
        const auto merge = v::make_cuda_merge_schedule(p, grids, std::array<unsigned, 2>{2, 1});
        require(merge.source_rows == 296 && merge.projected_rows == 20 && merge.taps.size() == 80,
                "mixed image/video merge plan width differs");
        const auto& first = merge.taps.front();
        require(first.count == 4 && p.raster[first.row[0]] == 0 && p.raster[first.row[1]] == 1 &&
                p.raster[first.row[2]] == 36 && p.raster[first.row[3]] == 37,
                "video taps must average complete contiguous 2x2 spatial cells in raster coordinates");
        require(merge.taps[72].count == 1 && p.raster[merge.taps[72].row[0]] == 288,
                "image tile must not average video subpatches");
        p.window_end.erase(p.window_end.begin() + 2);
        try {
            (void)v::make_cuda_attention_schedule(p, false);
        } catch (const std::invalid_argument&) {
            std::cout << "Muse CUDA attention/projector host schedule: full, window, isolation, axial planes, and mixed-media merge passed\n";
            return 0;
        }
        throw std::runtime_error("cross-temporal group accepted");
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n'; return 1;
    }
}
