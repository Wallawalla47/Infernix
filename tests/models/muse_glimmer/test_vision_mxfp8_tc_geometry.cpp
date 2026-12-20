#include "models/muse_glimmer/vision/mx_tensorcore_geometry.h"

#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace infernix::models::muse_glimmer::vision::detail;

namespace {
void require(bool value) { if (!value) { throw std::runtime_error("incorrect Muse MXFP8 Warp MMA ownership"); } }
}

int main() {
    std::array<int, 16 * 8> outputs{};
    std::array<int, 16 * 32> a{};
    std::array<int, 8 * 32> b{};
    std::array<int, 16> as{};
    std::array<int, 8> bs{};
    for (unsigned i = 0; i < 32; ++i) {
        const MxWarpLane lane(i);
        for (unsigned acc = 0; acc < 4; ++acc) {
            ++outputs[8 * lane.out_row(acc) + lane.out_token(acc)];
        }
        for (unsigned j = 0; j < 4; ++j) {
            for (unsigned off : {0U, 16U}) {
                ++a[32 * lane.g + lane.k() + off + j];
                ++a[32 * (lane.g + 8) + lane.k() + off + j];
                ++b[32 * lane.g + lane.k() + off + j];
            }
        }
        if (lane.t < 2) { ++as[lane.weight_scale_row()]; }
        if (lane.t == 0) { ++bs[lane.g]; }
    }
    for (auto x : outputs) require(x == 1);
    for (auto x : a) require(x == 1);
    for (auto x : b) require(x == 1);
    for (auto x : as) require(x == 1);
    for (auto x : bs) require(x == 1);

    for (const auto shape : {std::array{4608U,1536U}, std::array{1536U,1536U}, std::array{1536U,8960U}}) {
        const auto rows = shape[0], groups = shape[1] / 32;
        require(muse_mx_tensorcore_shape(rows, shape[1]));
        std::vector<int> count(rows * groups);
        // Traverse physical [rows/16, K/32, 16]; independently check every logical scale.
        for (std::uint32_t i = 0; i < count.size(); ++i) {
            const auto within = i % 16, group = (i / 16) % groups, base = (i / (16 * groups)) * 16;
            const auto address = mxfp8_weight_scale_offset(base + within, group, groups);
            require(address == i);
            ++count[address];
        }
        for (int hit : count) require(hit == 1);
    }
    require(!muse_mx_tensorcore_shape(8960,1536)); // released W4A16 FC1 cannot enter
    require(!muse_mx_tensorcore_shape(1280,2560)); // other model's dispatch cannot enter
    require(!muse_mx_tensorcore_shape(1536,3072));
    for (unsigned t : {1U,7U,8U,9U,15U,16U,17U,31U,32U,33U,2047U,2048U,2049U,kMxMaxTokens}) {
        unsigned tile = muse_mx_token_tiles(t) * 8, padded = (t + tile - 1) / tile * tile;
        require(padded >= t && padded / tile <= 65535 && padded - t < tile);
    }
    std::cout << "Muse MXFP8: 16x8x32 fragment, both UE8M0 selectors, all pinned planes and tails passed\n";
}
