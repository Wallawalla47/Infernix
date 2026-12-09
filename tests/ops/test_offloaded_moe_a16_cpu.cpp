// Canonical W4A16 arithmetic and the CPU narrow route for experts stored without activation scales
// (docs/maintainer/qwen3_8-flash-next-design.md §16.2.1). Host-only: needs no GPU.
//
// Oracles:
//   - the A16 encoding against exact binary64 rounding of v / 2^(emax - 147), for every BF16 value
//     and every column exponent at or above its own;
//   - the int64 row sums against a direct int64 evaluation from decoded integers (no limbs);
//   - every CPU ISA against the scalar reference, bit for bit;
//   - the BF16 outputs against an FP64 expert oracle on the unencoded BF16 activations.

#include "ops/op_family.h"
#include "ops/common/canonical_math.h"
#include "ops/offloaded_sparse_moe/cpu/w4a16_expert.h"
#include "ops/offloaded_sparse_moe/csf_record.h"
#include "ops/offloaded_moe_fixtures.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <utility>
#include <vector>

namespace canon    = infernix::ops::canon;
namespace moe      = infernix::ops::offloaded_moe;
namespace fixtures = infernix::test::offloaded_moe;
using fixtures::Expert;

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_failures;
    }
}

// ---------------------------------------------------------------------------- encoding

// rne(v / 2^(emax - 147)) in binary64: v and the quotient are exact, and so is the rounding.
double expected_x(std::uint16_t v, int emax) {
    const double q = std::ldexp(static_cast<double>(canon::bf16_to_f32(v)), 147 - emax);
    return std::nearbyint(q); // the default rounding mode is to nearest, ties to even
}

void test_encoding() {
    int bad = 0, exact_bad = 0;
    for (std::uint32_t u = 0; u < 65536; ++u) {
        const auto v = static_cast<std::uint16_t>(u);
        if ((v & 0x7F80U) == 0x7F80U) { continue; } // Inf and NaN
        const int field = (v >> 7) & 0xFF, own = field == 0 ? 1 : field;
        for (int emax = own; emax <= 254; ++emax) {
            const std::int32_t x = canon::a16_value(v, emax);
            if (static_cast<double>(x) != expected_x(v, emax) || std::abs(x) >= (1 << 21)) { ++bad; }
            // Exact while the element is within 2^13 of the column's largest exponent.
            if (emax - own <= 13 && std::ldexp(static_cast<double>(x), emax - 147) != canon::bf16_to_f32(v)) { ++exact_bad; }
        }
    }
    check(bad == 0, "a16_value is rne(v / 2^(emax - 147)) with |X| < 2^21");
    check(exact_bad == 0, "a16_value is exact within 2^13 of the column exponent");

    std::mt19937 rng(1);
    std::uniform_int_distribution<int> any(0, 65535);
    int limb_bad = 0;
    for (int it = 0; it < 200000; ++it) {
        std::uint16_t v[16];
        for (auto& e : v) {
            do { e = static_cast<std::uint16_t>(any(rng)); } while ((e & 0x7F80U) == 0x7F80U);
        }
        const int emax = canon::a16_column_exponent(v, 16);
        const auto b   = canon::a16_block(v, emax);
        int sum        = 0;
        for (int j = 0; j < 16; ++j) {
            sum += b.hi[j];
            if (canon::a16_x(b, j) != canon::a16_value(v[j], emax)) { ++limb_bad; }
        }
        if (sum != b.hi_sum) { ++limb_bad; }
    }
    check(limb_bad == 0, "limbs reconstruct X and hi_sum is their sum");

    std::uint16_t zeros[32] = {};
    check(canon::a16_column_exponent(zeros, 32) == 1, "all-zero column exponent is 1");
    zeros[5] = 0x8000; // -0
    check(canon::a16_column_exponent(zeros, 32) == 1 && canon::a16_value(0x8000, 1) == 0, "-0 encodes as 0");
    zeros[7] = 0x7F80; // +inf
    check(canon::a16_column_exponent(zeros, 32) == canon::kA16NonFinite, "Inf makes the column non-finite");
    zeros[7] = 0xFFC1; // NaN
    check(canon::a16_column_exponent(zeros, 32) == canon::kA16NonFinite, "NaN makes the column non-finite");
    check(canon::a16_row_output(12345, canon::kA16NonFinite, 1.0F) == 0x7FC0, "non-finite column gives NaN");
}

void test_row_output() {
    std::mt19937 rng(2);
    std::uniform_int_distribution<std::int64_t> s_dist(-(std::int64_t{1} << 56), std::int64_t{1} << 56);
    std::uniform_int_distribution<int> e_dist(1, 254);
    std::uniform_real_distribution<float> m_dist(-20.0F, 4.0F);
    int bad = 0;
    for (int it = 0; it < 1'000'000; ++it) {
        const std::int64_t s = it % 7 == 0 ? s_dist(rng) >> (it % 50) : s_dist(rng);
        const int emax       = e_dist(rng);
        const float m        = std::exp2(m_dist(rng));
        const std::uint16_t y = canon::a16_row_output(s, emax, m);
        // Reference: the same three roundings in binary64-then-binary32 form.
        const float t   = static_cast<float>(s);
        const double ud = std::ldexp(static_cast<double>(t), emax - 157);
        // Binary32 overflows from 2^128 - 2^103 (half an ulp above the largest finite value) up.
        const double overflow = std::ldexp(1.0, 128) - std::ldexp(1.0, 103);
        const float u = std::fabs(ud) >= overflow ? std::copysign(INFINITY, static_cast<float>(t))
                                                  : static_cast<float>(ud); // one rounding
        const float w   = u * m;
        if (y != canon::f32_to_bf16_rn(w)) { ++bad; }
    }
    check(bad == 0, "a16_row_output = bf16(fl32(fl32(S) * 2^(emax - 157)) * m)");
}

// ---------------------------------------------------------------------------- experts
//
// Every expert check runs at both registered geometries (w4a4_expert.h): Qwen3.8-Flash-Next's
// H 2560 / I 640 and Qwen3.5-122B-A10B's H 3072 / I 1024.

constexpr moe::ExpertShape kShapes[] = {moe::kFlashNextShape, moe::kQwen3_5_122BShape};

std::vector<std::uint16_t> run(moe::CpuIsa isa, const moe::ExpertShape& shape, const Expert& e,
                               const std::vector<std::uint16_t>& x, int ncols) {
    const auto h = static_cast<std::size_t>(shape.hidden);
    std::vector<std::uint16_t> y(static_cast<std::size_t>(ncols) * h);
    const std::uint16_t* xp[moe::kMaxColumns];
    std::uint16_t* yp[moe::kMaxColumns];
    for (int c = 0; c < ncols; ++c) {
        xp[c] = &x[static_cast<std::size_t>(c) * h];
        yp[c] = &y[static_cast<std::size_t>(c) * h];
    }
    moe::expert_forward_a16(isa, shape, e.record.data(), e.scales, ncols, xp, yp);
    return y;
}

// Weight (doubled code times scaled block scale) of row `row` at k in a matrix of `blocks` blocks.
std::int64_t weight_int(const std::uint8_t* matrix, int blocks, int row, int k) {
    const int rg = row / 16, r = row % 16, b = k / 16, kk = k % 16;
    const std::uint8_t* unit = matrix + (static_cast<std::size_t>(rg) * blocks + b) * moe::kUnitBytes;
    const std::uint8_t byte  = unit[32 * (kk / 4) + 4 * (r % 8) + kk % 4];
    const unsigned code      = r < 8 ? (byte & 15U) : (byte >> 4);
    return static_cast<std::int64_t>(canon::e2m1_x2(code)) * canon::e4m3_scaled(unit[128 + r]);
}

void test_row_sums(const moe::ExpertShape& shape, int ncols);

// The exact row sums over every row group at 3 columns, and at 6-8, which the AVX2 and AVX-VNNI kernels run as two
// column groups a row group (rg16_row_sums_a16).
void test_row_sums(const moe::ExpertShape& shape) {
    for (const int ncols : {3, 6, 7, 8}) { test_row_sums(shape, ncols); }
}

void test_row_sums(const moe::ExpertShape& shape, int ncols) {
    std::mt19937 rng(3);
    const Expert e  = fixtures::random_a16_expert(rng, shape);
    const int hidden = shape.hidden, blocks = shape.gate_up_blocks(), groups = shape.gate_up_row_groups();
    const auto x    = fixtures::wide_range_activations(rng, ncols, hidden);
    std::vector<moe::A16CpuBlock> xb(static_cast<std::size_t>(ncols) * blocks);
    std::vector<std::uint8_t> xn(xb.size());
    const moe::A16CpuBlock* xp[moe::kMaxColumns];
    const std::uint8_t* xnp[moe::kMaxColumns];
    int emax[moe::kMaxColumns];
    for (int c = 0; c < ncols; ++c) {
        const std::size_t at = static_cast<std::size_t>(c) * blocks;
        emax[c] = moe::encode_a16(&x[static_cast<std::size_t>(c) * hidden], hidden, &xb[at], &xn[at]);
        xp[c]   = &xb[at];
        xnp[c]  = &xn[at];
    }
    std::vector<std::int64_t> s(static_cast<std::size_t>(groups) * 16 * ncols);
    for (moe::CpuIsa isa : {moe::CpuIsa::kScalar, moe::CpuIsa::kAvx2, moe::CpuIsa::kAvxVnni, moe::CpuIsa::kAvx512Vnni}) {
        if (!moe::cpu_isa_supported(isa)) { continue; }
        moe::rg16_row_sums_a16(isa, {e.record.data(), blocks}, 0, groups, xp, xnp, ncols, s.data());
        int bad = 0;
        for (int row = 0; row < groups * 16; ++row) {
            for (int c = 0; c < ncols; ++c) {
                std::int64_t ref = 0;
                for (int k = 0; k < hidden; ++k) {
                    ref += weight_int(e.record.data(), blocks, row, k) *
                           canon::a16_value(x[static_cast<std::size_t>(c) * hidden + k], emax[c]);
                }
                if (ref != s[static_cast<std::size_t>(row) * ncols + c]) { ++bad; }
            }
        }
        std::printf("row sums H %d N %d %-12s %s\n", hidden, ncols, moe::cpu_isa_name(isa),
                    bad == 0 ? "exact" : "WRONG");
        check(bad == 0, "int64 row sums equal the direct integer dot products");
    }
}

void test_isa_equality(const moe::ExpertShape& shape) {
    std::mt19937 rng(42);
    for (moe::CpuIsa isa : {moe::CpuIsa::kAvx2, moe::CpuIsa::kAvxVnni, moe::CpuIsa::kAvx512Vnni}) {
        std::printf("CPU ISA %-12s %s\n", moe::cpu_isa_name(isa), moe::cpu_isa_supported(isa) ? "tested" : "not supported on this host (skipped)");
    }
    const int hidden = shape.hidden;
    for (int trial = 0; trial < 4; ++trial) {
        const Expert e = fixtures::random_a16_expert(rng, shape);
        for (int ncols = 1; ncols <= moe::kMaxColumns; ++ncols) {
            const auto x   = trial % 2 ? fixtures::wide_range_activations(rng, ncols, hidden)
                                       : fixtures::random_activations(rng, ncols, hidden);
            const auto ref = run(moe::CpuIsa::kScalar, shape, e, x, ncols);
            for (moe::CpuIsa isa : {moe::CpuIsa::kAvx2, moe::CpuIsa::kAvxVnni, moe::CpuIsa::kAvx512Vnni}) {
                if (!moe::cpu_isa_supported(isa)) { continue; }
                check(run(isa, shape, e, x, ncols) == ref, "ISA output bit-identical to the scalar reference");
            }
            if (ncols > 1) {
                const std::vector<std::uint16_t> x0(x.begin(), x.begin() + hidden);
                const auto y0 = run(moe::best_cpu_isa(), shape, e, x0, 1);
                check(std::equal(y0.begin(), y0.end(), ref.begin()), "column result independent of batch width");
            }
        }
    }
}

void test_split_invariance(const moe::ExpertShape& shape) {
    std::mt19937 rng(9);
    const Expert e  = fixtures::random_a16_expert(rng, shape);
    const int ncols = 3;
    const int hidden = shape.hidden, intermediate = shape.intermediate;
    const int x_blocks = shape.gate_up_blocks(), h_blocks = shape.h_blocks();
    const auto x    = fixtures::wide_range_activations(rng, ncols, hidden);
    const auto ref  = run(moe::CpuIsa::kScalar, shape, e, x, ncols);
    const moe::CpuIsa isa = moe::best_cpu_isa();
    std::vector<moe::A16CpuBlock> xb(static_cast<std::size_t>(ncols) * x_blocks), hb(static_cast<std::size_t>(ncols) * h_blocks);
    std::vector<std::uint8_t> xn(xb.size()), hn(hb.size());
    const std::uint8_t* xnp[8];
    const std::uint8_t* hnp[8];
    std::vector<std::uint16_t> hv(static_cast<std::size_t>(ncols) * intermediate), y(static_cast<std::size_t>(ncols) * hidden);
    const moe::A16CpuBlock* xp[8];
    const moe::A16CpuBlock* hp[8];
    std::uint16_t* hvp[8];
    std::uint16_t* yp[8];
    int xe[8], he[8];
    for (int c = 0; c < ncols; ++c) {
        const std::uint16_t* xc = &x[static_cast<std::size_t>(c) * hidden];
        xe[c] = canon::a16_column_exponent(xc, hidden);
        // Encoded in uneven block slices, as the worker team does.
        const int cuts[] = {0, 7, 64, 101, x_blocks};
        for (int i = 0; i + 1 < 5; ++i) {
            moe::encode_a16_blocks(xc, xe[c], cuts[i], cuts[i + 1], &xb[static_cast<std::size_t>(c) * x_blocks],
                                   &xn[static_cast<std::size_t>(c) * x_blocks]);
        }
        xp[c]  = &xb[static_cast<std::size_t>(c) * x_blocks];
        xnp[c] = &xn[static_cast<std::size_t>(c) * x_blocks];
        hnp[c] = &hn[static_cast<std::size_t>(c) * h_blocks];
        hvp[c] = &hv[static_cast<std::size_t>(c) * intermediate];
        hp[c]  = &hb[static_cast<std::size_t>(c) * h_blocks];
        yp[c]  = &y[static_cast<std::size_t>(c) * hidden];
    }
    const int ucuts[] = {h_blocks, 29, 13, 3, 0};
    for (int i = 0; i + 1 < 5; ++i) {
        moe::gate_up_units_a16(isa, shape, e.record.data(), e.scales, xp, xnp, xe, ncols, ucuts[i + 1], ucuts[i], hvp);
    }
    for (int c = 0; c < ncols; ++c) {
        he[c] = moe::encode_a16(hvp[c], intermediate, &hb[static_cast<std::size_t>(c) * h_blocks],
                                &hn[static_cast<std::size_t>(c) * h_blocks]);
    }
    const int rcuts[] = {shape.down_row_groups(), 111, 57, 1, 0};
    for (int i = 0; i + 1 < 5; ++i) {
        moe::down_rows_a16(isa, shape, e.record.data(), e.scales, hp, hnp, he, ncols, rcuts[i + 1], rcuts[i], yp);
    }
    check(y == ref, "worker splits do not change a bit");
}

// The expert output against FP64 on the unencoded BF16 activations, with the canonical BF16
// boundaries (y_gate, y_up, h) reproduced from the oracle's own values.
void test_fp64_oracle(const moe::ExpertShape& shape) {
    std::mt19937 rng(21);
    const int hidden = shape.hidden, intermediate = shape.intermediate;
    for (int trial = 0; trial < 3; ++trial) {
        const Expert e = fixtures::random_a16_expert(rng, shape);
        const auto x   = trial == 2 ? fixtures::wide_range_activations(rng, 1, hidden)
                                    : fixtures::random_activations(rng, 1, hidden);
        const auto y   = run(moe::CpuIsa::kScalar, shape, e, x, 1);
        const std::uint8_t* gu = e.record.data();
        const std::uint8_t* dn = e.record.data() + shape.gate_up_bytes();
        std::vector<double> h(static_cast<std::size_t>(intermediate));
        std::vector<std::uint16_t> hq(static_cast<std::size_t>(intermediate));
        for (int i = 0; i < intermediate; ++i) {
            double g = 0, u = 0;
            for (int k = 0; k < hidden; ++k) {
                const double xv = canon::bf16_to_f32(x[static_cast<std::size_t>(k)]);
                g += static_cast<double>(weight_int(gu, shape.gate_up_blocks(), 2 * i, k)) * xv;
                u += static_cast<double>(weight_int(gu, shape.gate_up_blocks(), 2 * i + 1, k)) * xv;
            }
            g *= std::ldexp(1.0, -10) * e.scales.alpha_gate;
            u *= std::ldexp(1.0, -10) * e.scales.alpha_up;
            const float gb = canon::bf16_to_f32(canon::f32_to_bf16_rn(static_cast<float>(g)));
            const float ub = canon::bf16_to_f32(canon::f32_to_bf16_rn(static_cast<float>(u)));
            h[static_cast<std::size_t>(i)]  = gb / (1.0 + std::exp(-static_cast<double>(gb))) * ub;
            hq[static_cast<std::size_t>(i)] = canon::f32_to_bf16_rn(static_cast<float>(h[static_cast<std::size_t>(i)]));
        }
        int bad = 0;
        for (int row = 0; row < hidden; ++row) {
            double acc = 0, mag = 0;
            for (int k = 0; k < intermediate; ++k) {
                const double t = static_cast<double>(weight_int(dn, shape.down_blocks(), row, k)) *
                                 canon::bf16_to_f32(hq[static_cast<std::size_t>(k)]);
                acc += t;
                mag += std::fabs(t);
            }
            const double scale = std::ldexp(1.0, -10) * e.scales.alpha_down;
            const double ref   = acc * scale;
            const double got   = canon::bf16_to_f32(y[static_cast<std::size_t>(row)]);
            // One BF16 rounding of the output and a few BF16 ulps of propagated y_gate/y_up/h rounding
            // differences (the oracle's and the route's BF16 boundaries can round different ways).
            const double tol = std::ldexp(std::fabs(ref), -7) + mag * scale * std::ldexp(1.0, -7) + 1e-30;
            if (std::fabs(got - ref) > tol) { ++bad; }
        }
        std::printf("FP64 oracle H %d trial %d: %d of %d outputs outside tolerance\n", hidden, trial, bad, hidden);
        check(bad == 0, "expert output within BF16 rounding of the FP64 oracle");
    }
}

void test_non_finite(const moe::ExpertShape& shape) {
    std::mt19937 rng(5);
    const int hidden = shape.hidden;
    const Expert e = fixtures::random_a16_expert(rng, shape);
    auto x         = fixtures::random_activations(rng, 2, hidden);
    x[100]         = 0x7F80; // column 0: +inf
    const auto y   = run(moe::best_cpu_isa(), shape, e, x, 2);
    bool col0_nan = true, col1_finite = true;
    for (int i = 0; i < hidden; ++i) {
        col0_nan    = col0_nan && y[static_cast<std::size_t>(i)] == 0x7FC0;
        col1_finite = col1_finite && (y[static_cast<std::size_t>(hidden + i)] & 0x7F80) != 0x7F80;
    }
    check(col0_nan, "a non-finite column gives NaN outputs");
    check(col1_finite, "other columns are unaffected by a non-finite column");
}

using fixtures::kGoldenA16_1;
using fixtures::kGoldenA16_4;

std::uint64_t golden_hash(moe::CpuIsa isa, int ncols) {
    const auto g = fixtures::golden_a16_case(ncols);
    const auto y = run(isa, moe::kFlashNextShape, g.expert, g.x, ncols);
    const auto nonzero = std::count_if(y.begin(), y.end(), [](std::uint16_t v) { return (v & 0x7FFF) != 0; });
    check(nonzero > static_cast<long>(y.size() * 9 / 10), "golden outputs are not degenerate");
    return fixtures::output_hash(y);
}

void test_golden() {
    for (moe::CpuIsa isa : {moe::CpuIsa::kScalar, moe::CpuIsa::kAvx2, moe::CpuIsa::kAvxVnni, moe::CpuIsa::kAvx512Vnni}) {
        if (!moe::cpu_isa_supported(isa)) { continue; }
        const std::uint64_t h1 = golden_hash(isa, 1), h4 = golden_hash(isa, 4);
        if (h1 != kGoldenA16_1 || h4 != kGoldenA16_4) {
            std::fprintf(stderr, "golden A16 %s: %016llx %016llx\n", moe::cpu_isa_name(isa),
                         static_cast<unsigned long long>(h1), static_cast<unsigned long long>(h4));
        }
        check(h1 == kGoldenA16_1 && h4 == kGoldenA16_4, "golden A16 expert output hash");
    }
}

// ---------------------------------------------------------------------------- narrow blocks
//
// The CPU kernels hold a block's X in the canonical limbs (line 1) and, where every Y = X / 2^shift fits
// [-32767, 32767], Y in two limbs (line 0, the narrow form), with a narrow flag a block; a call takes the two limbs
// block by block where all of its columns are narrow, the three for all otherwise.

// Columns whose blocks have controlled binade spreads: per block a level below the column's largest exponent and a
// spread of 0..10 binades among its elements (some zero), so a column mixes narrow and wide blocks and the columns of
// a call disagree block by block. Element 0 of block 0 holds the column's largest exponent.
std::vector<std::uint16_t> spread_activations(std::mt19937& rng, int ncols, int n) {
    std::uniform_int_distribution<int> level(0, 12), spread(0, 10), mant(0, 127), sign(0, 1), zero(0, 7);
    std::vector<std::uint16_t> x(static_cast<std::size_t>(ncols) * n);
    for (int c = 0; c < ncols; ++c) {
        for (int b = 0; b < n / 16; ++b) {
            const int top = 130 - (b == 0 ? 0 : level(rng)), s = spread(rng);
            std::uniform_int_distribution<int> drop(0, s);
            for (int j = 0; j < 16; ++j) {
                const int e = b == 0 && j == 0 ? 130 : top - drop(rng);
                const bool z = !(b == 0 && j == 0) && zero(rng) == 0;
                x[static_cast<std::size_t>(c) * n + 16 * b + j] =
                    z ? 0 : static_cast<std::uint16_t>((sign(rng) << 15) | (e << 7) | mant(rng));
            }
        }
    }
    return x;
}

// The encoding: every X in the canonical limbs (canon::a16_block's bytes and bias); the narrow flag set exactly when
// the block's X share a power of two leaving them within [-32767, 32767], and then shift = that power and
// Y = nlo + 256 nmid = X / 2^shift with its bias word.
void test_narrow_encoding() {
    std::mt19937 rng(11);
    int bad = 0, narrow = 0, wide = 0, edge = 0;
    const auto check_block = [&](const std::uint16_t* v, int emax) {
        std::uint8_t flag = 2;
        const moe::A16CpuBlock b = moe::a16_cpu_block(v, emax, flag);
        const canon::A16Block w  = canon::a16_block(v, emax);
        std::uint32_t bits = 0, peak = 0;
        for (int j = 0; j < 16; ++j) {
            const std::int32_t x = canon::a16_x(w, j);
            bits |= static_cast<std::uint32_t>(std::abs(x));
            peak = std::max(peak, static_cast<std::uint32_t>(std::abs(x)));
            if (moe::a16_cpu_x(b, j) != x || b.lo[j] != w.lo[j] || b.mid[j] != w.mid[j] || b.hi[j] != w.hi[j]) { ++bad; }
        }
        if (b.wide_bias != 12 * w.hi_sum) { ++bad; }
        int tz = 0;
        while (bits != 0 && (bits >> tz & 1U) == 0) { ++tz; }
        const bool fits = (peak >> tz) <= 32767U;
        if (flag > 1 || fits != (flag == 1)) { ++bad; }
        if (flag == 1) {
            ++narrow;
            int sum = 0;
            if (b.shift != tz) { ++bad; }
            for (int j = 0; j < 16; ++j) {
                const std::int64_t y = b.nlo[j] + 256 * static_cast<std::int64_t>(b.nmid[j]);
                if (y * (std::int64_t{1} << b.shift) != canon::a16_x(w, j) || std::abs(y) > 32767) { ++bad; }
                sum += b.nmid[j];
            }
            if (b.narrow_bias != 12 * sum) { ++bad; }
            if ((peak >> tz) >= 16384U) { ++edge; }
        } else {
            ++wide;
        }
    };
    // A block's narrow flag and (narrow) shift.
    const auto form = [](const std::uint16_t* u, int emax) {
        std::uint8_t f = 0;
        const moe::A16CpuBlock b = moe::a16_cpu_block(u, emax, f);
        return std::pair<int, int>{f, f != 0 ? b.shift : -1};
    };
    for (int it = 0; it < 20000; ++it) {
        const auto x = spread_activations(rng, 1, 64);
        const int emax = canon::a16_column_exponent(x.data(), 64);
        for (int b = 0; b < 4; ++b) { check_block(&x[static_cast<std::size_t>(16 * b)], emax); }
    }
    // Hand-made blocks at the boundary (an element of exponent field e and mantissa M = 128 + m has
    // X = rne(M * 2^13 / 2^(emax - e))).
    const auto bf = [](int e, int m, bool neg = false) { return static_cast<std::uint16_t>((neg ? 0x8000 : 0) | (e << 7) | m); };
    std::uint16_t v[16] = {};
    check_block(v, 1); // all zero: narrow, shift 0
    check(form(v, 1) == std::pair<int, int>{1, 0}, "an all-zero block is narrow with shift 0");
    v[0] = bf(134, 0x7F); // X = 255 * 2^13
    v[1] = bf(127, 0x01); // X = 129 * 2^6: shift 6, the peak 255 * 2^7 = 32640 fits
    check_block(v, 134);
    check(form(v, 134) == std::pair<int, int>{1, 6}, "a block of peak 32640 above its shift is narrow");
    for (int top = 127; top <= 141; ++top) { // the largest element 0..14 binades above the others
        for (const bool neg : {false, true}) {
            std::uint16_t u[16] = {};
            u[3]  = bf(top, 0x7F, neg);
            u[9]  = bf(127, 0x01, !neg);
            u[12] = bf(127, 0x00);
            check_block(u, 141);
            check_block(u, top);
        }
    }
    std::uint16_t lone[16] = {};
    lone[15] = bf(130, 0x00, true); // X = -2^20 at emax 130: narrow with shift 20
    check_block(lone, 130);
    check(form(lone, 130) == std::pair<int, int>{1, 20}, "a lone power of two is narrow at its own shift");
    std::uint16_t nan_col[16] = {};
    nan_col[2] = 0x7FC1;
    check_block(nan_col, canon::kA16NonFinite);
    std::printf("narrow encoding: %d narrow, %d wide blocks, %d narrow at |X| / 2^shift >= 2^14\n", narrow, wide, edge);
    check(bad == 0, "narrow form reconstructs X, is taken exactly where it fits, with its bias words");
    check(narrow > 1000 && wide > 1000 && edge > 100, "the narrow-encoding test covers both forms and the boundary");
    // Every finite BF16 value at every column exponent it allows: X equals canon::a16_value (the encoder's SIMD X).
    int value_bad = 0;
    long long values = 0;
    for (int first = 0; first < 0x10000; first += 16) {
        const int field = (first >> 7) & 0xFF;
        if (field == 0xFF) { continue; }
        std::uint16_t u[16];
        for (int j = 0; j < 16; ++j) { u[j] = static_cast<std::uint16_t>(first + j); } // one exponent field
        for (int emax = std::max(field, 1); emax <= 254; ++emax) {
            std::uint8_t f = 0;
            const moe::A16CpuBlock blk = moe::a16_cpu_block(u, emax, f);
            for (int j = 0; j < 16; ++j) { value_bad += moe::a16_cpu_x(blk, j) != canon::a16_value(u[j], emax); }
            values += 16;
        }
    }
    std::printf("encoder X: %lld BF16 values x exponents, %d wrong\n", values, value_bad);
    check(value_bad == 0, "the encoder's X equal canon::a16_value for every finite BF16 value and column exponent");
}

// Every ISA's exact row sums on columns mixing narrow and wide blocks, at 1-8 columns (the grouped 6-8 too), against
// the direct integer dot products; and the share of narrow blocks the fixtures' activations give, for the record.
void test_narrow_row_sums(const moe::ExpertShape& shape) {
    std::mt19937 rng(13);
    const Expert e   = fixtures::random_a16_expert(rng, shape);
    const int hidden = shape.hidden, blocks = shape.gate_up_blocks(), groups = shape.gate_up_row_groups();
    const int ncols  = moe::kMaxColumns;
    const auto x     = spread_activations(rng, ncols, hidden);
    std::vector<moe::A16CpuBlock> xb(static_cast<std::size_t>(ncols) * blocks);
    std::vector<std::uint8_t> xn(xb.size());
    const moe::A16CpuBlock* xp[moe::kMaxColumns];
    const std::uint8_t* xnp[moe::kMaxColumns];
    int emax[moe::kMaxColumns], narrow = 0;
    for (int c = 0; c < ncols; ++c) {
        const std::size_t at = static_cast<std::size_t>(c) * blocks;
        emax[c] = moe::encode_a16(&x[static_cast<std::size_t>(c) * hidden], hidden, &xb[at], &xn[at]);
        xp[c]   = &xb[at];
        xnp[c]  = &xn[at];
    }
    for (const std::uint8_t f : xn) { narrow += f; }
    std::vector<std::int64_t> ref(static_cast<std::size_t>(groups) * 16 * ncols);
    for (int row = 0; row < groups * 16; ++row) {
        for (int c = 0; c < ncols; ++c) {
            std::int64_t s = 0;
            for (int k = 0; k < hidden; ++k) {
                s += weight_int(e.record.data(), blocks, row, k) * canon::a16_value(x[static_cast<std::size_t>(c) * hidden + k], emax[c]);
            }
            ref[static_cast<std::size_t>(row) * ncols + c] = s;
        }
    }
    // The same record compressed (CSF): its walks decode the scales inline or convert them ahead for the column groups.
    std::vector<std::uint8_t> compressed = e.record;
    std::vector<std::uint32_t> table(static_cast<std::size_t>(moe::csf::Geometry::of(shape).table_words()));
    (void)moe::csf::compress_record(shape, compressed.data(), compressed.data(), table.data());
    std::vector<std::int64_t> s(ref.size());
    for (moe::CpuIsa isa : {moe::CpuIsa::kScalar, moe::CpuIsa::kAvx2, moe::CpuIsa::kAvxVnni, moe::CpuIsa::kAvx512Vnni}) {
        if (!moe::cpu_isa_supported(isa)) { continue; }
        for (const bool csf : {false, true}) {
            const moe::Rg16Matrix m = csf ? moe::Rg16Matrix{compressed.data(), blocks, table.data(), 0}
                                          : moe::Rg16Matrix{e.record.data(), blocks};
            int bad = 0;
            for (int n = 1; n <= ncols; ++n) {
                moe::rg16_row_sums_a16(isa, m, 0, groups, xp, xnp, n, s.data());
                for (int row = 0; row < groups * 16; ++row) {
                    for (int c = 0; c < n; ++c) { bad += s[static_cast<std::size_t>(row) * n + c] != ref[static_cast<std::size_t>(row) * ncols + c]; }
                }
            }
            std::printf("mixed-form row sums H %d N 1-8 %-12s %-8s %s (%d of %d blocks narrow)\n", hidden,
                        moe::cpu_isa_name(isa), csf ? "CSF" : "expanded", bad == 0 ? "exact" : "WRONG", narrow,
                        static_cast<int>(xb.size()));
            check(bad == 0, "mixed narrow / wide blocks: int64 row sums equal the direct integer dot products");
        }
    }
    for (const bool wide_range : {false, true}) {
        const auto f = wide_range ? fixtures::wide_range_activations(rng, 1, hidden) : fixtures::random_activations(rng, 1, hidden);
        std::vector<moe::A16CpuBlock> fb(static_cast<std::size_t>(blocks));
        std::vector<std::uint8_t> fn(fb.size());
        (void)moe::encode_a16(f.data(), hidden, fb.data(), fn.data());
        const auto k = std::count(fn.begin(), fn.end(), std::uint8_t{1});
        std::printf("narrow blocks, %s activations H %d: %d of %d\n", wide_range ? "wide-range" : "Gaussian", hidden,
                    static_cast<int>(k), blocks);
    }
}

// The walks' row-group scratch holds 192 units (csf::kMaxChunkUnits): a matrix with 192 units a row (K 3,072, the
// 122B's gate/up) is walked on every ISA and column count, the grouped calls (6-8 columns on AVX2 / AVX-VNNI) too; one
// with 193 is refused before any walk (it wrote past the scratch: rg16_linear's 269- and 288-unit vision rows).
void test_unit_bound() {
    constexpr int kWidest = moe::csf::kMaxChunkUnits;
    std::vector<std::uint8_t> units(static_cast<std::size_t>(kWidest + 1) * moe::kUnitBytes, 0);
    std::vector<moe::A16CpuBlock> blocks(static_cast<std::size_t>(moe::kMaxColumns) * (kWidest + 1));
    std::vector<std::uint8_t> flags(blocks.size(), 0); // every block wide (zero limbs)
    std::vector<const moe::A16CpuBlock*> acts(moe::kMaxColumns);
    std::vector<const std::uint8_t*> narrow(moe::kMaxColumns);
    for (int c = 0; c < moe::kMaxColumns; ++c) {
        acts[c]   = &blocks[static_cast<std::size_t>(c) * (kWidest + 1)];
        narrow[c] = &flags[static_cast<std::size_t>(c) * (kWidest + 1)];
    }
    std::vector<std::int64_t> out(16 * moe::kMaxColumns, -1);
    for (moe::CpuIsa isa : {moe::CpuIsa::kScalar, moe::CpuIsa::kAvx2, moe::CpuIsa::kAvxVnni, moe::CpuIsa::kAvx512Vnni}) {
        if (!moe::cpu_isa_supported(isa)) { continue; }
        for (const int ncols : {1, 6, 8}) {
            bool walked = true, refused = false;
            try {
                moe::rg16_row_sums_a16(isa, {units.data(), kWidest}, 0, 1, acts.data(), narrow.data(), ncols, out.data());
            } catch (const std::invalid_argument&) { walked = false; }
            walked = walked && std::all_of(out.begin(), out.begin() + 16 * ncols, [](std::int64_t s) { return s == 0; });
            try {
                moe::rg16_row_sums_a16(isa, {units.data(), kWidest + 1}, 0, 1, acts.data(), narrow.data(), ncols, out.data());
            } catch (const std::invalid_argument&) { refused = true; }
            check(walked, "a matrix of 192 units a row is walked (zero sums of zero units)");
            check(refused, "a matrix of 193 units a row is refused");
        }
    }
}

} // namespace

INFERNIX_OP_TEST(offloaded_moe_a16_cpu) {
    test_encoding();
    test_narrow_encoding();
    test_row_output();
    for (const moe::ExpertShape& shape : kShapes) {
        test_row_sums(shape);
        test_narrow_row_sums(shape);
        test_isa_equality(shape);
        test_split_invariance(shape);
        test_fp64_oracle(shape);
        test_non_finite(shape);
    }
    test_golden();
    test_unit_bound();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("all offloaded_moe A16 CPU checks passed\n");
    return 0;
}
