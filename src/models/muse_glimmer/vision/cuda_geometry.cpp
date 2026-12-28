#include "models/muse_glimmer/vision/cuda_geometry.h"

#include "ops/common/canonical_math.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace infernix::models::muse_glimmer::vision {
namespace {
namespace canon = ops::canon;

void check_offsets(std::span<const std::uint32_t> offsets, std::size_t rows) {
    if (offsets.size() < 2 || offsets.front() != 0 || offsets.back() != rows ||
            !std::is_sorted(offsets.begin(), offsets.end()) ||
            std::adjacent_find(offsets.begin(), offsets.end()) != offsets.end()) {
        throw std::invalid_argument("invalid vision CUDA attention segment offsets");
    }
}
} // namespace

std::vector<CudaEmbedRow> make_cuda_embed_schedule(const TowerPlan& p) {
    const auto n = p.raster.size();
    if (!n || p.exec_at.size() != n || p.learned_position.size() != n) {
        throw std::invalid_argument("invalid Muse CUDA embedding plan");
    }
    std::vector<CudaEmbedRow> out;
    out.reserve(n);
    for (std::size_t row = 0; row < n; ++row) {
        const auto raster = p.raster[row];
        if (raster >= n || p.exec_at[raster] != row) { throw std::invalid_argument("invalid Muse CUDA embedding permutation"); }
        const auto& tap = p.learned_position[raster];
        for (std::size_t j = 0; j < 4; ++j) {
            if (tap.index[j] >= 1024 || !std::isfinite(tap.coefficient[j]) ||
                    tap.coefficient[j] < 0 || tap.coefficient[j] > 1) {
                throw std::invalid_argument("invalid Muse CUDA learned 32x32 position tap");
            }
        }
        CudaEmbedRow entry{.raster = raster};
        std::copy(tap.index.begin(), tap.index.end(), entry.index);
        std::copy(tap.coefficient.begin(), tap.coefficient.end(), entry.coefficient);
        out.push_back(entry);
    }
    return out;
}

std::vector<std::int32_t> make_cuda_segments(const TowerPlan& p, bool global) {
    const auto rows = p.raster.size();
    if (!rows || rows > std::numeric_limits<std::int32_t>::max() || p.rotary_wh1.size() != rows) {
        throw std::invalid_argument("invalid vision CUDA RoPE or attention row geometry");
    }
    check_offsets(p.global_end, rows);
    check_offsets(p.window_end, rows);
    if (!std::includes(p.window_end.begin(), p.window_end.end(), p.global_end.begin(), p.global_end.end())) {
        throw std::invalid_argument("Muse CUDA window crosses a temporal boundary");
    }
    const auto& bounds = global ? p.global_end : p.window_end;
    return {bounds.begin(), bounds.end()};
}

CudaAttentionSchedule make_cuda_attention_schedule(const TowerPlan& p, bool global) {
    CudaAttentionSchedule out;
    out.bounds      = make_cuda_segments(p, global);
    const auto rows = p.raster.size();
    constexpr auto quarter = kCudaVisionDim / 4, half = kCudaVisionDim / 2;
    std::array<float, quarter> inv{};
    for (std::size_t i = 0; i < inv.size(); ++i) { inv[i] = 1.0F / std::pow(10000.0F, float(i) / quarter); }
    out.cos.reserve(rows * half);
    out.sin.reserve(rows * half);
    // A row's values are those of its two coordinates, and a picture has few of them: each one's quarter is computed where it first comes.
    struct Axis {
        std::array<std::uint16_t, quarter> cos, sin;
    };
    std::vector<Axis> axes;
    std::vector<std::int32_t> at; // the coordinate's entry of `axes`, -1 for none yet
    for (const auto& point : p.rotary_wh1) {
        for (const std::uint32_t coordinate : point) {
            if (coordinate > rows) { throw std::invalid_argument("a vision patch lies outside its picture"); }
            if (coordinate >= at.size()) { at.resize(std::size_t{coordinate} + 1, -1); }
            if (at[coordinate] < 0) {
                Axis& axis = axes.emplace_back();
                for (std::size_t i = 0; i < quarter; ++i) {
                    const auto phi = float(coordinate) * inv[i];
                    axis.cos[i]    = canon::f32_to_bf16_rn(std::cos(phi));
                    axis.sin[i]    = canon::f32_to_bf16_rn(std::sin(phi));
                }
                at[coordinate] = static_cast<std::int32_t>(axes.size() - 1);
            }
            const Axis& axis = axes[static_cast<std::size_t>(at[coordinate])];
            out.cos.insert(out.cos.end(), axis.cos.begin(), axis.cos.end());
            out.sin.insert(out.sin.end(), axis.sin.begin(), axis.sin.end());
        }
    }
    return out;
}

CudaMergeSchedule make_cuda_merge_schedule(const TowerPlan& p, std::span<const TowerGrid> media,
                                           std::span<const std::uint32_t> pooling) {
    if (p.raster.empty() || p.raster.size() != p.exec_at.size() || media.empty() ||
            media.size() != pooling.size() || p.raster.size() > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("invalid Muse CUDA visual merge geometry");
    }
    CudaMergeSchedule out{.source_rows = static_cast<std::uint32_t>(p.raster.size())};
    out.taps.reserve(p.raster.size());
    std::size_t offset = 0;
    for (std::size_t i = 0; i < media.size(); ++i) {
        const auto g = media[i];
        const auto pool = pooling[i];
        if (pool != 1 && pool != 2) { throw std::invalid_argument("invalid Muse video spatial pool factor"); }
        const auto area = std::uint64_t(g.height) * g.width;
        const auto side = pool * 2;
        if (!g.time || !area || area > (p.raster.size() - offset) / g.time ||
                g.height % side || g.width % side) {
            throw std::invalid_argument("invalid Muse projected media grid");
        }
        for (std::uint32_t t = 0; t < g.time; ++t) {
            for (std::uint32_t y = 0; y < g.height; y += side) {
                for (std::uint32_t x = 0; x < g.width; x += side) {
                    for (std::uint32_t k = 0; k < 4; ++k) {
                        CudaPoolTaps d{.count = pool * pool};
                        for (std::uint32_t j = 0; j < d.count; ++j) {
                            const auto gy = y + (k / 2) * pool + j / pool;
                            const auto gx = x + (k % 2) * pool + j % pool;
                            const auto index = offset + std::size_t(t) * area + std::size_t(gy) * g.width + gx;
                            const auto exec = p.exec_at[index];
                            if (exec >= p.raster.size() || p.raster[exec] != index) {
                                throw std::invalid_argument("invalid Muse CUDA inverse window map");
                            }
                            d.row[j] = exec;
                        }
                        out.taps.push_back(d);
                    }
                    ++out.projected_rows;
                }
            }
        }
        offset += std::size_t(g.time) * area;
    }
    if (offset != p.raster.size()) { throw std::invalid_argument("Muse merge plan left unmapped rows"); }
    return out;
}

} // namespace infernix::models::muse_glimmer::vision
