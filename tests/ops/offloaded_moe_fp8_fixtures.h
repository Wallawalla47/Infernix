#pragma once

// Block-FP8 expert records (fp8_expert_b128_v1) and the exact expert on the host, which test_offloaded_moe_fp8.cu checks against a bignum sum:
// the reference of the exact route, and the yardstick of the BF16 passes' error (test_offloaded_moe_fp8_b16.cu).

#include "infernix/ops/offloaded_sparse_moe.h"
#include "ops/common/canonical_math.h"
#include "ops/fp8_block/fp8_exact.h"

#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

namespace infernix::test::fp8_experts {

inline constexpr int T = fp8b128::kTile;

// The bank geometry under test: H, I, one gate/up matrix's bytes and tiles, and the record's bytes.
struct Geometry {
    ops::offloaded_moe::ExpertShape shape;
    int H, I;
    std::size_t kGate;
    int kGateTiles;
    std::uint64_t kRecord;
    const char* name;
};
inline Geometry geometry(const ops::offloaded_moe::ExpertShape& shape, const char* name) {
    Geometry g{shape, shape.hidden, shape.intermediate, 0, 0, 0, name};
    g.kGate      = static_cast<std::size_t>(g.I) * g.H;
    g.kGateTiles = (g.I / T) * (g.H / T);
    g.kRecord    = 3 * g.kGate + 3ULL * g.kGateTiles * 2;
    return g;
}

// A random record: codes without NaN, BF16 scales 2^-14..2^-7 (mantissas random), so a row's tile
// exponents differ by up to 7 binades.
inline void random_record(const Geometry& g, std::mt19937& rng, std::uint8_t* r) {
    const std::size_t kGate = g.kGate;
    for (std::size_t i = 0; i < 3 * kGate; ++i) {
        auto c = static_cast<std::uint8_t>(rng());
        if ((c & 0x7F) == 0x7F) { c ^= 0x01; }
        r[i] = c;
    }
    auto* s = reinterpret_cast<std::uint16_t*>(r + 3 * kGate);
    for (int t = 0; t < 3 * g.kGateTiles; ++t) {
        const int exponent = 127 - 14 + static_cast<int>(rng() % 8);
        s[t]               = static_cast<std::uint16_t>((exponent << 7) | (rng() & 0x7F));
    }
}

inline std::vector<std::int32_t> encode(const std::uint16_t* v, int n, int& emax) {
    emax = ops::canon::a16_column_exponent(v, n);
    std::vector<std::int32_t> x(static_cast<std::size_t>(n), 0);
    if (emax != ops::canon::kA16NonFinite) {
        for (int j = 0; j < n; ++j) { x[static_cast<std::size_t>(j)] = ops::canon::a16_value(v[j], emax); }
    }
    return x;
}

// One row's output by the scalar reference.
inline std::uint16_t row_output(const std::uint8_t* codes, const std::uint16_t* tiles, const std::int32_t* x, int k, int emax) {
    const int e = fp8b128::min_exponent(tiles, k / T);
    return fp8b128::output_bf16(fp8b128::row_dot(codes, tiles, x, k, e), e, emax);
}

// The exact expert on the host.
inline std::vector<std::uint16_t> expert(const Geometry& g, const std::uint8_t* record, const std::uint16_t* xv) {
    const int H = g.H, I = g.I, kGateTiles = g.kGateTiles;
    const std::size_t kGate = g.kGate;
    const auto* s = reinterpret_cast<const std::uint16_t*>(record + 3 * kGate);
    int ex = 0;
    const auto x = encode(xv, H, ex);
    std::vector<std::uint16_t> h(static_cast<std::size_t>(I));
    for (int i = 0; i < I; ++i) {
        const std::uint16_t* tiles = s + (i / T) * (H / T);
        const auto yg = row_output(record + static_cast<std::size_t>(i) * H, tiles, x.data(), H, ex);
        const auto yu = row_output(record + kGate + static_cast<std::size_t>(i) * H, tiles + kGateTiles, x.data(), H, ex);
        h[static_cast<std::size_t>(i)] = ops::canon::swiglu_bf16(yg, yu);
    }
    int eh = 0;
    const auto hx = encode(h.data(), I, eh);
    std::vector<std::uint16_t> y(static_cast<std::size_t>(H));
    for (int r = 0; r < H; ++r) {
        y[static_cast<std::size_t>(r)] = row_output(record + 2 * kGate + static_cast<std::size_t>(r) * I,
                                                    s + 2 * kGateTiles + (r / T) * (I / T), hx.data(), I, eh);
    }
    return y;
}

} // namespace infernix::test::fp8_experts
