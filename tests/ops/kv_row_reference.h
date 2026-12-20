#pragma once

// Host reference of the rotated KV forms at 128 values a row (ops/inkling2/kv_codec.cuh: vq2 and q4): the encoders operation by
// operation, so codes and scales compare bit for bit. A warp's lane l holds dims 4 l .. 4 l + 3.

#include "kv_cache_vq_reference.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace infernix::test::vq {

inline constexpr int kRowDim = 128;

inline float rounded_product(float a, float b) {
    volatile float product = a * b; // one rounding, never contracted
    return product;
}

// kv_hadamard128 in FP32: H4 over a lane's 4 (pairs (0, 1), (2, 3), then (0, 2), (1, 3)), H32 over the lanes (strides
// 1 .. 16: the lower lane x + y, the upper x - y), then times `scale` (a power of two).
inline void h128(float* v, float scale) {
    for (int l = 0; l < 32; ++l) {
        float* w = v + 4 * l;
        float a = w[0], b = w[1], c = w[2], d = w[3];
        w[0] = a + b, w[1] = a - b, w[2] = c + d, w[3] = c - d;
        a = w[0], b = w[1], c = w[2], d = w[3];
        w[0] = a + c, w[1] = b + d, w[2] = a - c, w[3] = b - d;
    }
    for (int s = 1; s <= 16; s <<= 1) {
        for (int l = 0; l < 32; ++l) {
            if ((l & s) != 0) { continue; }
            for (int j = 0; j < 4; ++j) {
                const float x = v[4 * l + j], y = v[4 * (l | s) + j];
                v[4 * l + j] = x + y, v[4 * (l | s) + j] = x - y;
            }
        }
    }
    for (int i = 0; i < kRowDim; ++i) { v[i] = v[i] * scale; }
}

// kv_row_dot: a lane's fma fold of its 4 products, then the xor tree over the 32 lanes.
inline float row_dot(const float* a, const float* b) {
    float lanes[32];
    for (int l = 0; l < 32; ++l) {
        float s = 0.0F;
        for (int j = 0; j < 4; ++j) { s = std::fma(a[4 * l + j], b[4 * l + j], s); }
        lanes[l] = s;
    }
    for (int o = 16; o >= 1; o >>= 1) {
        float next[32];
        for (int l = 0; l < 32; ++l) { next[l] = lanes[l] + lanes[l ^ o]; }
        std::copy_n(next, 32, lanes);
    }
    return lanes[0];
}

// The encoder (kv_encode_vq2 / kv_encode_q4) over x, the BF16 storage's values: y = 2^-3 H128 x in FP32, the codes,
// S = fp16_rn(sum y^2 / sum y c) (2 side bytes); y returned (the distortion check's reference).
inline void rotated_encode(bool vq2, const float* x, std::uint8_t* codes, std::uint8_t* side, float* y) {
    std::copy_n(x, kRowDim, y);
    h128(y, 0x1p-3F);
    const float sum_sq = row_dot(y, y);
    const float sigma  = std::sqrt(sum_sq * (1.0F / 128.0F));
    std::fill(codes, codes + (vq2 ? 32 : 64), std::uint8_t{0});
    float c[kRowDim];
    if (vq2) {
        const float to_units = sigma > 0.0F ? 16.0F / sigma : 0.0F;
        for (int w = 0; w < 16; ++w) {
            float A[8];
            unsigned negative = 0;
            for (int j = 0; j < 8; ++j) {
                A[j] = rounded_product(std::fabs(y[8 * w + j]), to_units);
                negative |= (y[8 * w + j] < 0.0F ? 1U : 0U) << j;
            }
            const bool odd = (std::popcount(negative) & 1) != 0;
            int best_p     = 0;
            float best     = std::numeric_limits<float>::infinity();
            for (const int p : scan_order()) { // ties go to the first in the encoders' order
                const float d = vq2_distance(A, odd, p);
                if (d < best) { best = d, best_p = p; }
            }
            unsigned code = 0;
            for (int j = 0; j < 8; ++j) { c[8 * w + j] = 0.0F; }
            if (sigma > 0.0F) {
                // The pattern's own negative entries count in the parity and the signs (DR-501).
                unsigned sign = negative ^ pattern_sign(best_p);
                if (std::popcount(sign) & 1) {
                    int flip = 0;
                    float m  = rounded_product(A[0], codebook(best_p, 0));
                    for (int j = 1; j < 8; ++j) {
                        const float t = rounded_product(A[j], codebook(best_p, j));
                        if (t < m) { m = t, flip = j; }
                    }
                    sign ^= 1U << flip;
                }
                for (int j = 0; j < 8; ++j) {
                    const int v  = infernix::ops::kKVCacheVq2Codebook[8 * best_p + j];
                    c[8 * w + j] = static_cast<float>(((sign >> j) & 1U) != 0 ? -v : v);
                }
                code = static_cast<unsigned>(best_p) | ((sign & 0x7FU) << 9);
            }
            codes[2 * w]     = static_cast<std::uint8_t>(code & 0xFFU);
            codes[2 * w + 1] = static_cast<std::uint8_t>(code >> 8);
        }
    } else {
        const float to_units = sigma > 0.0F ? 32.0F / sigma : 0.0F;
        for (int e = 0; e < kRowDim; ++e) {
            const float A  = rounded_product(std::fabs(y[e]), to_units);
            const int m    = (A > 8.0F) + (A > 16.5F) + (A > 25.5F) + (A > 35.0F) + (A > 46.0F) + (A > 59.0F) + (A > 76.5F);
            const bool neg = y[e] < 0.0F;
            int n          = neg ? 7 - m : 8 + m;
            c[e]           = static_cast<float>(neg ? -q4_level(m) : q4_level(m));
            if (sigma == 0.0F) { n = 7, c[e] = -4.0F; }
            codes[e / 2] |= static_cast<std::uint8_t>(n << (4 * (e % 2)));
        }
    }
    const float dot       = row_dot(y, c);
    const std::uint16_t s = __half_as_ushort(__float2half_rn(sigma > 0.0F && dot > 0.0F ? sum_sq / dot : 0.0F));
    std::memcpy(side, &s, 2);
}

} // namespace infernix::test::vq
