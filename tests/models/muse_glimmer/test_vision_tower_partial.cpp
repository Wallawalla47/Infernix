#include "models/muse_glimmer/vision/tower_forward.h"

#include "ops/common/canonical_math.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <deque>
#include <iostream>
#include <stdexcept>
#include <vector>
#ifdef INFERNIX_SOURCE_DIR
#include <fstream>
#include <nlohmann/json.hpp>
#endif

namespace {
namespace v = infernix::models::muse_glimmer::vision;
namespace canon = infernix::ops::canon;
using namespace infernix;
constexpr auto bf = QType::BF16;
constexpr auto mx = QType::FP8_E4M3FN_G32_E8M0;
constexpr auto nv = QType::NVFP4_MUL;
constexpr unsigned h = 64, ffn = 128;

void require(bool good, const char* label) {
    if (!good) { throw std::runtime_error(label); }
}

struct Object {
    WeightParent parent;
    std::vector<std::byte> bytes;
};

struct Fixture {
    std::deque<Object> store;

    Object& make(QType format, QuantLayout layout, std::vector<std::uint64_t> shape) {
        auto& obj = store.emplace_back();
        obj.parent.geometry = weight_geometry(format, layout, shape);
        obj.bytes.resize(obj.parent.geometry.bytes);
        obj.parent.data = obj.bytes.data();
        return obj;
    }

    static WeightView view(Object& obj) {
        return {obj.parent.geometry.shape, {{&obj.parent, 0, obj.parent.geometry.elements}}};
    }

    WeightView dense(std::uint64_t rows, std::uint64_t cols, unsigned salt) {
        auto& obj = make(bf, QuantLayout::Contiguous, {rows, cols});
        for (std::uint64_t r = 0; r < rows; ++r) {
            for (std::uint64_t k = 0; k < cols; ++k) {
                const float v = (k == (r * 9 + salt) % cols ? 0.5F : 0.0F) +
                                (k == (r * 3 + salt + 1) % cols ? -0.125F : 0.0F);
                const auto word = canon::f32_to_bf16_rn(v);
                const auto i = (r * cols + k) * 2;
                obj.bytes[i] = std::byte(word & 255);
                obj.bytes[i + 1] = std::byte(word >> 8);
            }
        }
        return view(obj);
    }

    WeightView vector(std::uint64_t n, bool unit) {
        auto& obj = make(bf, QuantLayout::Contiguous, {n});
        for (std::uint64_t i = 0; i < n; ++i) {
            const auto w = canon::f32_to_bf16_rn(unit ? 1.0F : 0.015625F * float(int(i % 5) - 2));
            obj.bytes[i * 2] = std::byte(w & 255);
            obj.bytes[i * 2 + 1] = std::byte(w >> 8);
        }
        return view(obj);
    }

    WeightView matrix_mx(std::uint64_t n, std::uint64_t k, unsigned salt) {
        auto& obj = make(mx, QuantLayout::G32ScaleRows16, {n, k});
        const auto& g = obj.parent.geometry;
        for (std::uint64_t r = 0; r < n; ++r) {
            obj.bytes[r * k + (r + salt) % k] = std::byte{0x38}; // +1.0
            obj.bytes[r * k + (r + salt + k / 2) % k] = std::byte{0xad}; // negative alternate
            for (std::uint64_t c = 0; c < k / 32; ++c) {
                obj.bytes[g.scale_offset + ((r / 16) * (k / 32) + c) * 16 + r % 16] = std::byte(126 + (c + r) % 2);
            }
        }
        return view(obj);
    }

    WeightView matrix_nv() {
        auto& obj = make(nv, QuantLayout::BlockScaleK16M128x4, {ffn, h});
        obj.parent.weight_multiplier = 0.5F;
        const auto& g = obj.parent.geometry;
        for (std::uint64_t r = 0; r < ffn; ++r) {
            const auto k = r % h;
            obj.bytes[r * g.code_bytes_per_row + k / 2] = std::byte(0xa2);
            for (std::uint64_t c = 0; c < h / 16; ++c) {
                obj.bytes[weight_scale_offset(g, r, c)] = std::byte{0x38}; // +1.0
            }
        }
        return view(obj);
    }

    v::HostAffine layer_norm() { return {vector(h, true), vector(h, false)}; }
};

} // namespace

int main() {
    try {
        constexpr std::array grids{v::TowerGrid{2, 2, 4}};
        const auto p = v::make_tower_plan(grids, 2, 4);
        require(p.raster == std::vector<unsigned>({0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15}),
                "window packing must be window-major within each time group");
        require(p.window_end == std::vector<unsigned>({0, 4, 8, 12, 16}) &&
                p.global_end == std::vector<unsigned>({0, 8, 16}), "attention segments mixed temporal groups");
        require(p.rotary_wh1[2] == std::array<unsigned, 2>{1, 2} &&
                p.rotary_wh1[4] == std::array<unsigned, 2>{3, 1}, "2D RoPE must flip and offset axes");
        require(p.learned_position[0].index[0] == 0 && p.learned_position[0].index[2] == 4 &&
                p.learned_position[0].coefficient[0] == 0.5F, "ij learned position at half-pixel source");
        const auto border = v::make_tower_plan(std::array{v::TowerGrid{1, 8, 8}}, 4, 4);
        require(border.learned_position[0].coefficient[0] == 0 &&
                border.learned_position[0].coefficient[3] == 0.5625F, "learned position padding must be zero");
        std::array<float, 32> encoded{};
        for (std::size_t i = 0; i < 16; ++i) { encoded[2 * i] = float(i); encoded[2 * i + 1] = float(i + 100); }
        require(v::pool_merge_raster(encoded, {1, 4, 4}, 2, 2) ==
                std::vector<float>({2.5F, 4.5F, 10.5F, 12.5F, 102.5F, 104.5F, 110.5F, 112.5F}),
                "wrong post-norm average pool / channel-major pixel shuffle");

        Fixture f;
        const v::HostVisionLayer layer{
            {f.matrix_mx(3*h, h, 1), f.vector(3*h, false)}, {f.matrix_mx(h, h, 2), f.vector(h, false)},
            {f.matrix_nv(), f.vector(ffn, false)}, {f.matrix_mx(h, ffn, 3), f.vector(h, false)},
            f.layer_norm(), f.layer_norm()};
        require(v::read_weight_value(layer.fc1.weight, 0, 0) == 0.5F &&
                v::read_weight_value(layer.fc1.weight, 0, 1) == -0.5F, "wrong packed low/high NVFP4 nibble");
        require(v::read_weight_value(layer.qkv.weight, 0, 1) == 0.5F &&
                v::read_weight_value(layer.qkv.weight, 16, 17) == 0.5F &&
                v::read_weight_value(layer.qkv.weight, 1, 2) == 1.0F, "wrong G32x16 exponent tile resolution");

        std::vector<float> patches(p.raster.size() * 8);
        for (std::size_t i = 0; i < patches.size(); ++i) {
            patches[i] = 0.07F * float(int((i * 19) % 23) - 11);
        }
        const v::HostPatchEmbed embed{{f.dense(h, 8, 5), {}}, f.dense(16, h, 11), f.layer_norm()};
        const auto base = v::embed_host(embed, p, patches);
        require(base.size() == p.raster.size() * h, "patch embedding/learned position shape");
        auto local = base, wide = base, raw = base, other = base;
        v::layer_host(layer, p, local, 2, false, v::MxActivation::DynamicE4M3);
        v::layer_host(layer, p, wide, 2, true, v::MxActivation::DynamicE4M3);
        v::layer_host(layer, p, raw, 2, true, v::MxActivation::A16Reference);
        require(wide != local && wide != raw && wide != base, "window and dynamic activation policy not applied");
        require(std::all_of(wide.begin(), wide.end(), [](float x) {
            return std::isfinite(x) && x == canon::bf16_to_f32(canon::f32_to_bf16_rn(x)); }),
            "layer must return only finite BF16 container values");
        other[8 * h] += 5;
        v::layer_host(layer, p, other, 2, true, v::MxActivation::DynamicE4M3);
        require(std::equal(wide.begin(), wide.begin() + 8 * h, other.begin()) && other != wide,
                "global vision attention leaked across time-patch groups");

        const v::HostVisionProjector adapter{
            f.layer_norm(), {f.dense(32, 4*h, 2), {}},
            {f.dense(32, 32, 3), {}}, {f.dense(16, 32, 6), {}}};
        const auto projected = v::project_media_host(adapter, p, grids, std::array<unsigned, 1>{1}, wide);
        require(projected.size() == 4 * 16, "projection must emit one vector per 2x2 image merge block");
        for (std::size_t i = 0; i < 4; ++i) {
            float energy = 0;
            for (std::size_t k = 0; k < 16; ++k) { energy += projected[i * 16 + k] * projected[i * 16 + k]; }
            require(energy / 16 > 0.8F && energy / 16 < 1.02F, "missing or invalid perception RMS norm");
        }
#ifdef INFERNIX_SOURCE_DIR
        std::ifstream fixture(INFERNIX_SOURCE_DIR "/tests/models/muse_glimmer/fixtures/vision_tower_partial_torch.json");
        require(bool(fixture), "missing independent Torch partial-layer trace");
        const auto trace = nlohmann::json::parse(fixture);
        const auto compare = [&](const char* stage, std::span<const float> values) {
            const auto oracle = trace[stage].get<std::vector<float>>();
            require(oracle.size() == values.size(), "partial-layer trace shape differs");
            float maximum = 0.0F;
            for (std::size_t i = 0; i < values.size(); ++i) {
                maximum = std::max(maximum, std::abs(oracle[i] - values[i]));
            }
            std::cout << "Torch partial trace " << stage << ": max absolute BF16 output difference " << maximum << '\n';
            require(maximum <= 0.03125F, "partial-layer trace differs by more than its BF16 tolerance");
        };
        compare("base", base);
        compare("local", local);
        compare("wide", wide);
        compare("a16", raw);
        compare("projected", projected);
#endif
        std::cout << "Muse packed mixed-precision partial layer, rotary geometry, pooling, and bridge projection passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
