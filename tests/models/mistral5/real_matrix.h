#pragma once

#include "models/mistral5/load/projection.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace {

using namespace infernix;
namespace m = infernix::models::mistral5;
namespace t = infernix::test;
using Word = std::uint16_t;
using Byte = std::uint8_t;

void check(bool ok, const char* what) {
    if (!ok) { throw std::runtime_error(what); }
}

struct Matrix {
    int k;
    QType type;
    std::vector<Word> bf16, half;
    std::vector<Byte> codes, scales;

    explicit Matrix(const Weight& w) : k(w.k), type(w.qtype) {
        const auto n = static_cast<std::size_t>(w.n) * k;
        if (type == QType::BF16) { bf16 = t::from_device<Word>(w.qdata, n); }
        else {
            codes = t::from_device<Byte>(w.qdata, n);
            if (type == QType::FP8_E4M3FN_G32_E8M0) { scales = t::from_device<Byte>(w.scales, n / 32); }
            else {
                check(type == QType::Q8_G32_FP16, "expected BF16, MXFP8 or Q8 projection");
                half = t::from_device<Word>(w.scales, n / 32);
            }
        }
    }

    double operator()(int row, int d) const {
        const auto at = row * k + d;
        if (!bf16.empty()) { return t::bf16_to_f32(bf16[at]); }
        const int code = codes[at];
        if (!half.empty()) { return (code >= 128 ? code - 256 : code) * t::fp16_to_f32(half[at / 32]); }
        const int e = (code >> 3) & 15;
        const int s = scales[(row / 16 * (k / 32) + d / 32) * 16 + row % 16];
        const double v = std::ldexp((e ? 8 : 0) + (code & 7), std::max(1, e) - 10 + s - 127);
        return code & 128 ? -v : v;
    }
};

inline void check_q8(const artifact::Reader& reader, const models::LoadMatrix& item,
                     const models::LoadedMatrices& converted) {
    const auto& g = item.geometry;
    const auto* data = converted.parents.at(item.object.index).device;
    const auto codes = t::from_device<std::int8_t>(data, g.elements);
    const auto scales = t::from_device<Word>(data + g.scale_offset, g.elements / 32);
    std::vector<Word> source(g.elements);
    reader.read_into(reader.directory().tensor(item.object).offset + item.prefix_bytes,
                     std::as_writable_bytes(std::span(source)));
    for (std::size_t i = 0; i < scales.size(); ++i) {
        float peak = 0;
        for (int d = 0; d < 32; ++d) {
            peak = std::max(peak, std::abs(t::bf16_to_f32(source[i * 32 + d])));
        }
        const auto s = peak == 0 ? 0 : std::max<int>(1, t::f32_to_fp16_saturated(peak / 127.0F));
        check(s == scales[i], "Q8 scale");
        const float inv = s == 0 ? 0 : 1.0F / t::fp16_to_f32(scales[i]);
        for (int d = 0; d < 32; ++d) {
            const auto j = i * 32 + d;
            const float code = std::nearbyint(t::bf16_to_f32(source[j]) * inv);
            check(codes[j] == std::clamp(code, -127.0F, 127.0F), "Q8 code");
        }
    }
}

} // namespace
