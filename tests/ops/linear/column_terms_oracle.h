#pragma once

// The activations an NVFP4 product represents, computed in FP64: a group's 4-bit code under a quantizer's step, and the terms of a
// column under AllowA4Residual (two) and in rg16_head_terms (three), whose step is the column's own.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

namespace infernix::test::linear {

// Nearest code of an ascending table, ties to the even code; past the last entry saturates.
template <std::size_t N>
int nearest_even(double value, const std::array<double, N>& table) {
    int best = 0;
    for (int code = 1; code < static_cast<int>(N); ++code) {
        const double step = std::abs(table[code] - value), kept = std::abs(table[best] - value);
        if (step < kept || (step == kept && code % 2 == 0)) { best = code; }
    }
    return best;
}

// One 16-value group: E4M3 scale amax / (6 s), E2M1 codes, both nearest-even.
inline void represented_group(const float* x, double s, float* out) {
    static const std::array<double, 8> kCodes{0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    static const std::array<double, 127> kScales = [] {
        std::array<double, 127> t{};
        for (int c = 0; c < 127; ++c) {
            t[c] = c < 8 ? std::ldexp(c, -9) : std::ldexp(8.0 + c % 8, c / 8 - 10);
        }
        return t;
    }();
    double amax = 0.0;
    for (int j = 0; j < 16; ++j) { amax = std::max(amax, std::abs(static_cast<double>(x[j]))); }
    const double scale = kScales[nearest_even(amax / (6.0 * s), kScales)] * s;
    for (int j = 0; j < 16; ++j) {
        const double v = scale == 0.0 ? 0.0 : kCodes[nearest_even(std::abs(x[j]) / scale, kCodes)] * scale;
        out[j]         = static_cast<float>(std::copysign(v, x[j]));
    }
}

// The terms of a column of k values, each representing what the ones before it leave.
template <std::size_t N>
void represented_terms(const float* x, int k, const std::array<float*, N>& terms) {
    float top = 0;
    for (int i = 0; i < k; ++i) { top = std::max(top, std::abs(x[i])); }
    const double scale = top == 0 ? 1.0 : std::ldexp(1.0, std::ilogb(top) - 10);
    for (int g = 0; g < k; g += 16) {
        std::array<float, 16> left;
        std::copy_n(x + g, 16, left.begin());
        for (float* const term : terms) {
            represented_group(left.data(), scale, term + g);
            for (int j = 0; j < 16; ++j) { left[static_cast<std::size_t>(j)] -= term[g + j]; }
        }
    }
}
inline void represented_terms(const float* x, int k, float* first, float* second) { represented_terms(x, k, std::array{first, second}); }

} // namespace infernix::test::linear
