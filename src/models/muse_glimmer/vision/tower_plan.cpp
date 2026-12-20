#include "models/muse_glimmer/vision/tower_plan.h"

#include "ops/common/canonical_math.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace infernix::models::muse_glimmer::vision {
namespace {

float bf16(float v) { return ops::canon::bf16_to_f32(ops::canon::f32_to_bf16_rn(v)); }

std::uint32_t checked_rows(TowerGrid g, std::size_t remaining) {
    if (!g.time || !g.height || !g.width ||
            std::uint64_t(g.height) * g.width > std::uint64_t(remaining) / g.time) {
        throw std::invalid_argument("Muse vision grid exceeds the tower row budget");
    }
    return g.time * g.height * g.width;
}

struct AxisTaps {
    std::array<std::uint32_t, 2> index;
    std::array<float, 2> weight;
};

AxisTaps taps(std::uint32_t i, std::uint32_t size, std::uint32_t side) {
    const float coordinate = (float(i) + 0.5F) * float(side) / float(size) - 0.5F;
    const auto lower = static_cast<int>(std::floor(coordinate));
    const float remainder = coordinate - float(lower);
    const auto last = static_cast<int>(side - 1);
    return {{static_cast<std::uint32_t>(std::clamp(lower, 0, last)),
             static_cast<std::uint32_t>(std::clamp(lower + 1, 0, last))},
            {lower < 0 || lower > last ? 0.0F : 1.0F - remainder,
             lower + 1 < 0 || lower + 1 > last ? 0.0F : remainder}};
}

} // namespace

TowerPlan make_tower_plan(std::span<const TowerGrid> media, std::uint32_t win, std::uint32_t side,
                          std::size_t max_rows) {
    if (media.empty() || !win || !side || side > 65535 ||
            max_rows > std::numeric_limits<std::uint32_t>::max() / 2 || win > (1U << 20)) {
        throw std::invalid_argument("invalid Muse vision tower plan inputs");
    }
    std::uint32_t total = 0;
    for (auto g : media) { total += checked_rows(g, max_rows - total); }
    TowerPlan p;
    p.raster.reserve(total);
    p.exec_at.resize(total);
    p.rotary_wh1.reserve(total);
    p.learned_position.reserve(total);
    p.global_end.push_back(0);
    p.window_end.push_back(0);
    std::uint32_t base = 0;
    for (auto g : media) {
        std::vector<AxisTaps> ys, xs;
        ys.reserve(g.height); xs.reserve(g.width);
        for (std::uint32_t y = 0; y < g.height; ++y) { ys.push_back(taps(y, g.height, side)); }
        for (std::uint32_t x = 0; x < g.width; ++x) { xs.push_back(taps(x, g.width, side)); }
        for (std::uint32_t t = 0; t < g.time; ++t) {
            for (const auto& y : ys) {
                for (const auto& x : xs) {
                    PositionTaps row;
                    for (std::size_t k = 0; k < 4; ++k) {
                        const auto yi = k / 2, xi = k % 2;
                        row.index[k] = y.index[yi] * side + x.index[xi];
                        row.coefficient[k] = y.weight[yi] * x.weight[xi];
                    }
                    p.learned_position.push_back(row);
                }
            }
            for (std::uint32_t wy = 0; wy < g.height; wy += win) {
                for (std::uint32_t wx = 0; wx < g.width; wx += win) {
                    const auto ey = std::min(wy + win, g.height), ex = std::min(wx + win, g.width);
                    for (auto y = wy; y < ey; ++y) {
                        for (auto x = wx; x < ex; ++x) {
                            const auto raster = base + y * g.width + x;
                            p.exec_at[raster] = static_cast<std::uint32_t>(p.raster.size());
                            p.raster.push_back(raster);
                            // The released encoder flips the helper's [h,w], then shifts both axes by 1.
                            p.rotary_wh1.push_back({x + 1, y + 1});
                        }
                    }
                    p.window_end.push_back(static_cast<std::uint32_t>(p.raster.size()));
                }
            }
            base += g.height * g.width;
            p.global_end.push_back(base);
        }
    }
    return p;
}

std::vector<float> pool_merge_raster(std::span<const float> input, TowerGrid g, std::uint32_t hidden,
                                     std::uint32_t pool) {
    const auto rows = checked_rows(g, 1U << 20);
    if ((pool != 1 && pool != 2) || hidden == 0 || input.size() != std::uint64_t(rows) * hidden ||
            g.height % (2 * pool) || g.width % (2 * pool)) {
        throw std::invalid_argument("invalid Muse vision raster pool/merge geometry");
    }
    std::vector<float> out(input.size() / (pool * pool));
    auto* dst = out.data();
    for (std::uint32_t t = 0; t < g.time; ++t) {
        for (std::uint32_t y = 0; y < g.height; y += 2 * pool) {
            for (std::uint32_t x = 0; x < g.width; x += 2 * pool) {
                const auto row = [&](std::uint32_t r, std::uint32_t c) {
                    return input.data() + ((std::size_t(t) * g.height + y + r) * g.width + x + c) * hidden;
                };
                for (std::uint32_t ch = 0; ch < hidden; ++ch) {
                    for (std::uint32_t r = 0; r < 2; ++r) {
                        for (std::uint32_t c = 0; c < 2; ++c) {
                            const auto yy = r * pool, xx = c * pool;
                            float value = row(yy, xx)[ch];
                            if (pool == 2) {
                                value += row(yy, xx + 1)[ch];
                                value += row(yy + 1, xx)[ch];
                                value += row(yy + 1, xx + 1)[ch];
                                value = bf16(value * 0.25F);
                            }
                            *dst++ = value;
                        }
                    }
                }
            }
        }
    }
    return out;
}

} // namespace infernix::models::muse_glimmer::vision
