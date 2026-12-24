// The DSpine2 drafter's Ops (include/infernix/ops/dspine2.h) against naive FP64 oracles of their formulas, at the
// drafter's shapes (H = 2048, blocks of 7 rows, 1-8 lanes). Exact Ops (the context ring, positions, clusters, gathers,
// the top-K, the transpose) are compared exactly; floating-point Ops against an FP64 evaluation of their stated
// formula from the same represented inputs, rounding to BF16 where the contract stores BF16.
#include "infernix/ops/dspine2.h"
#include "infernix/ops/bf16_p12.h"

#include "core/arena.h"
#include "core/weight_view.h"
#include "ops/op_family.h"
#include "ops/op_tester.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace infernix;
using namespace infernix::test;

namespace {

constexpr int H = ops::kDSpine2Hidden;
constexpr int S = ops::kDSpine2Rows;
constexpr int F = ops::kDSpine2FeatureRows;

// BF16 outputs: one or two roundings of an FP32 evaluation (an intermediate BF16 rounding may land one unit apart from
// the FP64 one), as a relative L2 and the largest error against the largest reference value.
constexpr ReductionCriterion kBf16{3.0e-3, 0.0, 1.0 / 128.0};
// Chains of BF16 roundings (a norm over rounded sums, a rotation of rounded values, a product of rounded factors).
constexpr ReductionCriterion kBf16Chain{6.0e-3, 0.0, 1.0 / 64.0};
// FP32 outputs of sums, exponentials and log-sum-exps.
constexpr ReductionCriterion kFp32{1.0e-5, 0.0, 1.0e-4};
constexpr ReductionCriterion kFp32Loose{2.0e-4, 0.0, 2.0e-3};

double bfr(double x) { return static_cast<double>(bf16_to_f32(f32_to_bf16(static_cast<float>(x)))); }
double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }
double silu(double x) { return x * sigmoid(x); }

std::vector<float> uniform(std::size_t n, std::uint32_t seed, float lo, float hi) {
    std::vector<float> v(n);
    fill_uniform(v, seed, lo, hi);
    round_to_bf16(v);
    return v;
}
std::vector<float> uniform_f32(std::size_t n, std::uint32_t seed, float lo, float hi) {
    std::vector<float> v(n);
    fill_uniform(v, seed, lo, hi);
    return v;
}
DeviceBuffer device_i32(const std::vector<int>& v) { return to_device_i32(v); }
std::vector<double> as_double(const std::vector<float>& v) { return {v.begin(), v.end()}; }

int check(const std::string& label, const std::vector<double>& got, const std::vector<double>& ref,
          const ReductionCriterion& c) {
    return verify_reduction(label, got, ref, c);
}
int check_exact(const std::string& label, const std::vector<int>& got, const std::vector<int>& ref) {
    if (got == ref) return 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        if (got[i] != ref[i]) {
            std::cerr << label << ": mismatch at " << i << " got " << got[i] << " ref " << ref[i] << '\n';
            break;
        }
    }
    return 1;
}
int check_bits(const std::string& label, const DeviceBuffer& d, const std::vector<float>& ref) {
    const auto got = from_device<std::uint16_t>(d, ref.size());
    for (std::size_t i = 0; i < ref.size(); ++i) {
        if (got[i] != f32_to_bf16(ref[i])) {
            std::cerr << label << ": mismatch at " << i << '\n';
            return 1;
        }
    }
    return 0;
}

// rms-normalized x times w (FP64), no unit offset: the Ops' norm.
std::vector<double> rms_norm(const double* x, const float* w, int n, double eps) {
    double sq = 0;
    for (int i = 0; i < n; ++i) sq += x[i] * x[i];
    const double inv = 1.0 / std::sqrt(sq / n + eps);
    std::vector<double> out(n);
    for (int i = 0; i < n; ++i) out[i] = x[i] * inv * w[i];
    return out;
}

// The normalized Sylvester Hadamard of order 256 (entries +-1/16), the KV codecs' rotation (its own inverse).
std::vector<double> hadamard(const std::vector<double>& x) {
    std::vector<double> y(256, 0.0);
    for (int i = 0; i < 256; ++i) {
        double s = 0;
        for (int j = 0; j < 256; ++j) s += (std::popcount(static_cast<unsigned>(i & j)) & 1 ? -x[j] : x[j]);
        y[i] = s / 16.0;
    }
    return y;
}

double e4m3(std::uint8_t code) {
    const int sign = code >> 7, e = (code >> 3) & 15, m = code & 7;
    const double v = e == 0 ? std::ldexp(m / 8.0, -6) : std::ldexp(1.0 + m / 8.0, e - 7);
    return sign ? -v : v;
}
double e2m1(unsigned code) {
    static constexpr double kMag[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    return (code & 8U) ? -kMag[code & 7U] : kMag[code & 7U];
}

// ---- the context ring --------------------------------------------------------------------------------------------

int test_context() {
    constexpr int capacity = 64, lanes = 3, W = 5, B = 2;
    const std::vector<float> features = uniform(static_cast<std::size_t>(F) * W * B, 7, -2.0F, 2.0F);
    const std::vector<int> positions{60, 61, 62, 63, 64, 0, 1, 2, 0, 0};
    const std::vector<int> counts{5, 3}, slots{2, 0};
    DeviceBuffer d_features = to_device_bf16(features), d_positions = device_i32(positions),
                 d_counts = device_i32(counts), d_slots = device_i32(slots);
    DeviceBuffer d_k(static_cast<std::size_t>(lanes) * capacity * (F / 2) * 2),
        d_v(static_cast<std::size_t>(lanes) * capacity * (F / 2) * 2);
    d_k.fill(0);
    d_v.fill(0);
    const ops::DSpine2Ring ring{.k = d_k.p, .v = d_v.p, .capacity = capacity, .padded_capacity = capacity};
    ops::dspine2_store_context(Tensor(d_features.p, DType::BF16, {F, W, B}), Tensor(d_positions.p, DType::I32, {W, B}),
                               Tensor(d_counts.p, DType::I32, {B}), Tensor(d_slots.p, DType::I32, {B}), ring, nullptr);
    // Lane 0 (slot 2) at a = 65: positions 62, 63, 64; lane 1 (slot 0) at a = 2: -1, 0, 1.
    const std::vector<int> frontiers{65, 2};
    DeviceBuffer d_front = device_i32(frontiers);
    DeviceBuffer d_taps(6ULL * H * B * 2), d_boundary(static_cast<std::size_t>(H) * 3 * B * 2 * 2), d_valid(3ULL * B * 4),
        d_iq(512ULL * B * 5 * 2), d_prev(4ULL * B);
    Tensor taps(d_taps.p, DType::BF16, {6 * H, B}), boundary(d_boundary.p, DType::BF16, {H, 3, B, 2}),
        valid(d_valid.p, DType::I32, {3, B}), iq(d_iq.p, DType::BF16, {512, B, 5}), prev(d_prev.p, DType::I32, {B});
    ops::dspine2_gather_context(ring, Tensor(d_front.p, DType::I32, {B}), Tensor(d_slots.p, DType::I32, {B}), taps,
                                boundary, valid, iq, prev, nullptr);
    cuda_synchronize();
    // The host ring: the column of (lane, position) is the latest stored one.
    const auto column = [&](int b, int position) -> const float* {
        for (int j = W - 1; j >= 0; --j) {
            if (j < counts[static_cast<std::size_t>(b)] && positions[static_cast<std::size_t>(b * W + j)] == position)
                return features.data() + (static_cast<std::size_t>(b) * W + j) * F;
        }
        return nullptr;
    };
    std::vector<float> taps_ref(6ULL * H * B), boundary_ref(static_cast<std::size_t>(H) * 3 * B * 2, 0.0F),
        iq_ref(512ULL * B * 5, 0.0F);
    std::vector<int> valid_ref(3 * B), prev_ref(B);
    constexpr int kTaps[6] = {0, 1, 2, 3, 5, 7};
    for (int b = 0; b < B; ++b) {
        const int a = frontiers[static_cast<std::size_t>(b)];
        prev_ref[static_cast<std::size_t>(b)] = a - 1;
        for (int t = 0; t < 3; ++t) {
            const int position = a - 3 + t;
            valid_ref[static_cast<std::size_t>(b * 3 + t)] = position >= 0;
            const float* col = position >= 0 ? column(b, position) : nullptr;
            for (int p = 0; p < 2; ++p) {
                const int tap = p == 0 ? 4 : 6;
                for (int d = 0; d < H; ++d) {
                    boundary_ref[((static_cast<std::size_t>(p) * B * 3) + b * 3 + t) * H + d] = col ? col[tap * H + d] : 0.0F;
                }
            }
        }
        const float* last = column(b, a - 1);
        for (int i = 0; i < 6; ++i)
            for (int d = 0; d < H; ++d) taps_ref[(static_cast<std::size_t>(b) * 6 + i) * H + d] = last[kTaps[i] * H + d];
        for (int l = 0; l < 5; ++l)
            for (int r = 0; r < 512; ++r) iq_ref[(static_cast<std::size_t>(l) * B + b) * 512 + r] = last[8 * H + l * 512 + r];
    }
    return check_bits("dspine2_gather_context taps6", d_taps, taps_ref) +
           check_bits("dspine2_gather_context boundary", d_boundary, boundary_ref) +
           check_bits("dspine2_gather_context index_q", d_iq, iq_ref) +
           check_exact("dspine2_gather_context valid", from_device_i32(d_valid, 3 * B), valid_ref) +
           check_exact("dspine2_gather_context previous", from_device_i32(d_prev, B), prev_ref);
}

// ---- norms and elementwise ---------------------------------------------------------------------------------------

int test_norm_concat() {
    constexpr int N = 5;
    const auto x0 = uniform(static_cast<std::size_t>(H) * N, 11, -3.0F, 3.0F);
    const auto x1 = uniform(1024ULL * N, 12, -1.0F, 1.0F); // rows [0, 512) of each 1024-element column
    const auto w0 = uniform(H, 13, 0.5F, 1.5F), w1 = uniform(512, 14, -1.0F, 1.0F);
    DeviceBuffer dx0 = to_device_bf16(x0), dx1 = to_device_bf16(x1), dw0 = to_device_bf16(w0), dw1 = to_device_bf16(w1);
    const ops::DSpine2NormSegment segs[2] = {{.x = dx0.p, .stride = H, .weight = dw0.p, .rows = H},
                                             {.x = dx1.p, .stride = 1024, .weight = dw1.p, .rows = 512}};
    DeviceBuffer dout(static_cast<std::size_t>(H + 512) * N * 2);
    Tensor out(dout.p, DType::BF16, {H + 512, N});
    const double eps = 1e-6;
    ops::dspine2_norm_concat(segs, 2, N, static_cast<float>(eps), out, nullptr);
    cuda_synchronize();
    std::vector<double> ref;
    for (int n = 0; n < N; ++n) {
        std::vector<double> a(x0.begin() + n * H, x0.begin() + (n + 1) * H), b(x1.begin() + n * 1024, x1.begin() + n * 1024 + 512);
        for (double v : rms_norm(a.data(), w0.data(), H, eps)) ref.push_back(bfr(v));
        for (double v : rms_norm(b.data(), w1.data(), 512, eps)) ref.push_back(bfr(v));
    }
    int failures = check("dspine2_norm_concat", from_device_bf16(dout, ref.size()), ref, kBf16);
    // dspine2_norms: each segment into its own output at its own column stride (x0 twice: two weights).
    const auto w2 = uniform(H, 15, -2.0F, 2.0F);
    DeviceBuffer dw2 = to_device_bf16(w2), da(static_cast<std::size_t>(H) * 2 * N * 2), db(512ULL * N * 2);
    da.fill(0);
    const ops::DSpine2NormSegment three[3] = {segs[0], {.x = dx0.p, .stride = H, .weight = dw2.p, .rows = H}, segs[1]};
    auto* a = static_cast<std::uint16_t*>(da.p);
    const ops::DSpine2NormOutput outs[3] = {{a, 2LL * H}, {a + H, 2LL * H}, {db.p, 512}};
    ops::dspine2_norms(three, outs, 3, N, static_cast<float>(eps), nullptr);
    cuda_synchronize();
    std::vector<double> ra, rb;
    for (int n = 0; n < N; ++n) {
        std::vector<double> x(x0.begin() + n * H, x0.begin() + (n + 1) * H), y(x1.begin() + n * 1024, x1.begin() + n * 1024 + 512);
        for (double v : rms_norm(x.data(), w0.data(), H, eps)) ra.push_back(bfr(v));
        for (double v : rms_norm(x.data(), w2.data(), H, eps)) ra.push_back(bfr(v));
        for (double v : rms_norm(y.data(), w1.data(), 512, eps)) rb.push_back(bfr(v));
    }
    return failures + check("dspine2_norms [H,2N] pair", from_device_bf16(da, ra.size()), ra, kBf16) +
           check("dspine2_norms [512,N]", from_device_bf16(db, rb.size()), rb, kBf16);
}

int test_elementwise() {
    int failures = 0;
    constexpr int G = 3, D = 512, N = 4;
    {
        const auto x = uniform(static_cast<std::size_t>(G) * D * N, 21, -6.0F, 6.0F);
        DeviceBuffer dx = to_device_bf16(x), dout(x.size() * 2);
        Tensor out(dout.p, DType::BF16, {D, N, G});
        ops::dspine2_silu_regroup(Tensor(dx.p, DType::BF16, {G * D, N}), G, out, nullptr);
        cuda_synchronize();
        std::vector<double> ref(x.size());
        for (int n = 0; n < N; ++n)
            for (int g = 0; g < G; ++g)
                for (int d = 0; d < D; ++d)
                    ref[(static_cast<std::size_t>(g) * N + n) * D + d] = bfr(silu(x[(static_cast<std::size_t>(n) * G + g) * D + d]));
        failures += check("dspine2_silu_regroup", from_device_bf16(dout, ref.size()), ref, kBf16);
    }
    {
        const auto x = uniform(2ULL * D * N, 22, -6.0F, 6.0F);
        DeviceBuffer dx = to_device_bf16(x), dout(static_cast<std::size_t>(D) * N * 2);
        Tensor out(dout.p, DType::BF16, {D, N});
        ops::dspine2_silu_mul_halves(Tensor(dx.p, DType::BF16, {2 * D, N}), out, nullptr);
        cuda_synchronize();
        std::vector<double> ref(static_cast<std::size_t>(D) * N);
        for (int n = 0; n < N; ++n)
            for (int d = 0; d < D; ++d)
                ref[static_cast<std::size_t>(n) * D + d] = bfr(silu(x[static_cast<std::size_t>(n) * 2 * D + d]) * x[static_cast<std::size_t>(n) * 2 * D + D + d]);
        failures += check("dspine2_silu_mul_halves", from_device_bf16(dout, ref.size()), ref, kBf16);
    }
    {
        const auto a = uniform(static_cast<std::size_t>(H) * N, 23, -4.0F, 4.0F), b = uniform(static_cast<std::size_t>(H) * N, 24, -4.0F, 4.0F);
        DeviceBuffer da = to_device_bf16(a), db = to_device_bf16(b), dout(a.size() * 2);
        Tensor out(dout.p, DType::BF16, {H, N});
        ops::dspine2_add(Tensor(da.p, DType::BF16, {H, N}), Tensor(db.p, DType::BF16, {H, N}), out, nullptr);
        cuda_synchronize();
        std::vector<float> ref(a.size());
        for (std::size_t i = 0; i < a.size(); ++i) ref[i] = static_cast<float>(bfr(double(a[i]) + b[i]));
        failures += check_bits("dspine2_add", dout, ref); // one rounding of an exact FP32 sum
    }
    {
        constexpr int R = 37, C = 70;
        const auto x = uniform(static_cast<std::size_t>(R) * C, 25, -1.0F, 1.0F);
        DeviceBuffer dx = to_device_bf16(x), dout(x.size() * 2);
        Tensor out(dout.p, DType::BF16, {R, C});
        ops::dspine2_transpose(Tensor(dx.p, DType::BF16, {C, R}), out, nullptr);
        cuda_synchronize();
        std::vector<float> ref(x.size());
        for (int r = 0; r < R; ++r)
            for (int c = 0; c < C; ++c) ref[static_cast<std::size_t>(c) * R + r] = x[static_cast<std::size_t>(r) * C + c];
        failures += check_bits("dspine2_transpose", dout, ref);
    }
    return failures;
}

int test_context_mix(int B) {
    const auto taps = uniform(6ULL * H * B, 31, -2.0F, 2.0F), base = uniform(static_cast<std::size_t>(H) * B, 32, -1.0F, 1.0F);
    const auto fusion = uniform_f32(30, 33, -2.0F, 2.0F), norm = uniform(H, 34, 0.5F, 1.5F);
    DeviceBuffer dt = to_device_bf16(taps), db = to_device_bf16(base), df = to_device_f32(fusion), dn = to_device_bf16(norm),
                 dout(static_cast<std::size_t>(H) * B * 5 * 2);
    Tensor out(dout.p, DType::BF16, {H, B, 5});
    const double eps = 1e-6;
    ops::dspine2_context(Tensor(dt.p, DType::BF16, {6 * H, B}), Tensor(db.p, DType::BF16, {H, B}),
                         Tensor(df.p, DType::FP32, {6, 5}), Tensor(dn.p, DType::BF16, {H}), static_cast<float>(eps), out,
                         nullptr);
    cuda_synchronize();
    std::vector<double> ref(static_cast<std::size_t>(H) * B * 5);
    for (int i = 0; i < 5; ++i) {
        double m = -1e300, sum = 0, probs[6];
        for (int t = 0; t < 6; ++t) m = std::max(m, double(fusion[static_cast<std::size_t>(i * 6 + t)]));
        for (int t = 0; t < 6; ++t) sum += std::exp(fusion[static_cast<std::size_t>(i * 6 + t)] - m);
        for (int t = 0; t < 6; ++t) probs[t] = bfr(std::exp(fusion[static_cast<std::size_t>(i * 6 + t)] - m) / sum);
        for (int b = 0; b < B; ++b) {
            std::vector<double> raw(H);
            for (int d = 0; d < H; ++d) {
                double r = 0;
                for (int t = 0; t < 6; ++t) r += probs[t] * taps[(static_cast<std::size_t>(b) * 6 + t) * H + d];
                raw[static_cast<std::size_t>(d)] = bfr(base[static_cast<std::size_t>(b) * H + d] + bfr(r));
            }
            const auto y = rms_norm(raw.data(), norm.data(), H, eps);
            for (int d = 0; d < H; ++d) ref[(static_cast<std::size_t>(i) * B + b) * H + d] = bfr(y[static_cast<std::size_t>(d)]);
        }
    }
    return check("dspine2_context B=" + std::to_string(B), from_device_bf16(dout, ref.size()), ref, kBf16Chain);
}

int test_init_block(int B) {
    const auto e = uniform(static_cast<std::size_t>(H) * B, 41, -0.05F, 0.05F), mtp = uniform(static_cast<std::size_t>(H) * B, 42, -1.0F, 1.0F);
    const auto tail = uniform(static_cast<std::size_t>(H) * B * 6, 43, -1.0F, 1.0F), slot = uniform(6ULL * H, 44, -1.0F, 1.0F);
    const auto ctx = uniform(static_cast<std::size_t>(H) * B, 45, -1.0F, 1.0F), norm = uniform(H, 46, 0.5F, 1.5F);
    DeviceBuffer de = to_device_bf16(e), dm = to_device_bf16(mtp), dt = to_device_bf16(tail), ds = to_device_bf16(slot),
                 dc = to_device_bf16(ctx), dn = to_device_bf16(norm), dh(static_cast<std::size_t>(H) * S * B * 2),
                 dhn(static_cast<std::size_t>(H) * S * B * 2);
    Tensor h(dh.p, DType::BF16, {H, S, B}), hn(dhn.p, DType::BF16, {H, S, B});
    const double eps = 1e-6;
    ops::dspine2_init_block(Tensor(de.p, DType::BF16, {H, B}), Tensor(dm.p, DType::BF16, {H, B}),
                            Tensor(dt.p, DType::BF16, {H, B, 6}), Tensor(ds.p, DType::BF16, {H, 6}),
                            Tensor(dc.p, DType::BF16, {H, B}), Tensor(dn.p, DType::BF16, {H}), static_cast<float>(eps), h, hn,
                            nullptr);
    cuda_synchronize();
    std::vector<double> href, hnref;
    for (int b = 0; b < B; ++b) {
        double sq = 0;
        for (int d = 0; d < H; ++d) sq += double(e[static_cast<std::size_t>(b) * H + d]) * e[static_cast<std::size_t>(b) * H + d];
        const double r = std::sqrt(std::max(sq / H, 1e-6));
        for (int s = 0; s < S; ++s) {
            std::vector<double> x(H);
            for (int d = 0; d < H; ++d) {
                const std::size_t at = static_cast<std::size_t>(b) * H + d;
                const double v = s == 0 ? bfr(double(e[at]) + mtp[at])
                                        : bfr(r * (double(slot[static_cast<std::size_t>(s - 1) * H + d]) +
                                                   tail[(static_cast<std::size_t>(s - 1) * B + b) * H + d]));
                x[static_cast<std::size_t>(d)] = bfr(v + ctx[at]);
            }
            const auto y = rms_norm(x.data(), norm.data(), H, eps);
            for (int d = 0; d < H; ++d) {
                href.push_back(x[static_cast<std::size_t>(d)]);
                hnref.push_back(bfr(y[static_cast<std::size_t>(d)]));
            }
        }
    }
    return check("dspine2_init_block h", from_device_bf16(dh, href.size()), href, kBf16Chain) +
           check("dspine2_init_block hn", from_device_bf16(dhn, hnref.size()), hnref, kBf16Chain);
}

int test_conv(int B) {
    const int N = S * B;
    const auto x = uniform(static_cast<std::size_t>(H) * N, 51, -2.0F, 2.0F), coef = uniform(512ULL * N, 52, -0.5F, 0.5F);
    const auto base = uniform(4ULL * H, 53, -1.0F, 1.0F), steer = uniform(static_cast<std::size_t>(H) * N, 54, -1.0F, 1.0F);
    const auto residual = uniform(static_cast<std::size_t>(H) * N, 55, -2.0F, 2.0F), norm = uniform(H, 56, 0.5F, 1.5F);
    DeviceBuffer dx = to_device_bf16(x), dc = to_device_bf16(coef), db = to_device_bf16(base), dst = to_device_bf16(steer),
                 dr = to_device_bf16(residual), dn = to_device_bf16(norm), dout(x.size() * 2), dq(x.size() * 2),
                 dkv(x.size() * 2), dnorm(x.size() * 2);
    Tensor tx(dx.p, DType::BF16, {H, N}), tc(dc.p, DType::BF16, {512, N}), tb(db.p, DType::BF16, {H, 2, 2}),
        ts(dst.p, DType::BF16, {H, N}), out(dout.p, DType::BF16, {H, N}), q(dq.p, DType::BF16, {H, N}),
        kv(dkv.p, DType::BF16, {H, N}), res(dr.p, DType::BF16, {H, N}), tn(dn.p, DType::BF16, {H}),
        nout(dnorm.p, DType::BF16, {H, N});
    ops::dspine2_conv_prepare(tx, tc, tb, &ts, out, &q, &kv, nullptr);
    const double eps = 1e-6;
    ops::dspine2_conv_finish(tx, tc, tb, res, &tn, static_cast<float>(eps), &nout, nullptr);
    cuda_synchronize();
    const auto y = [&](int which, int col, int d) {
        const int s = col % S, g = d / 16;
        const double c0 = coef[static_cast<std::size_t>(col) * 512 + which * 256 + g];
        const double c1 = coef[static_cast<std::size_t>(col) * 512 + which * 256 + 128 + g];
        double v = (base[static_cast<std::size_t>(which * 2) * H + d] + c0) * x[static_cast<std::size_t>(col) * H + d];
        if (s > 0) v += (base[static_cast<std::size_t>(which * 2 + 1) * H + d] + c1) * x[static_cast<std::size_t>(col - 1) * H + d];
        return v;
    };
    std::vector<double> oref, qref, kvref, rref, nref;
    for (int col = 0; col < N; ++col) {
        std::vector<double> r(H);
        for (int d = 0; d < H; ++d) {
            const double o = bfr(y(0, col, d)), st = steer[static_cast<std::size_t>(col) * H + d];
            oref.push_back(o);
            qref.push_back(bfr(o + st));
            kvref.push_back(bfr(o + 0.5 * st));
            r[static_cast<std::size_t>(d)] = bfr(residual[static_cast<std::size_t>(col) * H + d] + bfr(y(1, col, d)));
            rref.push_back(r[static_cast<std::size_t>(d)]);
        }
        for (double v : rms_norm(r.data(), norm.data(), H, eps)) nref.push_back(bfr(v));
    }
    const std::string l = " B=" + std::to_string(B);
    return check("dspine2_conv_prepare out" + l, from_device_bf16(dout, oref.size()), oref, kBf16) +
           check("dspine2_conv_prepare q" + l, from_device_bf16(dq, qref.size()), qref, kBf16Chain) +
           check("dspine2_conv_prepare kv" + l, from_device_bf16(dkv, kvref.size()), kvref, kBf16Chain) +
           check("dspine2_conv_finish residual" + l, from_device_bf16(dr, rref.size()), rref, kBf16Chain) +
           check("dspine2_conv_finish out" + l, from_device_bf16(dnorm, nref.size()), nref, kBf16Chain);
}

// ---- the QSA reader ------------------------------------------------------------------------------------------------

int test_qsa_prepare(int B) {
    const int N = S * B, QR = 10240;
    const auto query = uniform(static_cast<std::size_t>(QR) * N, 61, -2.0F, 2.0F), kvin = uniform(1024ULL * N, 62, -2.0F, 2.0F);
    const auto qn = uniform(256, 63, -0.5F, 0.5F), kn = uniform(256, 64, -0.5F, 0.5F), qs = uniform(16ULL * 256, 65, -0.5F, 0.5F);
    std::vector<int> frontiers(static_cast<std::size_t>(B));
    for (int b = 0; b < B; ++b) frontiers[static_cast<std::size_t>(b)] = 37 + 911 * b;
    DeviceBuffer dq = to_device_bf16(query), dkv = to_device_bf16(kvin), dqn = to_device_bf16(qn), dkn = to_device_bf16(kn),
                 dqs = to_device_bf16(qs), dfr = device_i32(frontiers), dqo(4096ULL * N * 2), dko(512ULL * N * 2);
    Tensor qo(dqo.p, DType::BF16, {256, 16, N}), ko(dko.p, DType::BF16, {256, 2, N});
    const double eps = 1e-6;
    ops::dspine2_qsa_prepare(Tensor(dq.p, DType::BF16, {QR, N}), Tensor(dkv.p, DType::BF16, {1024, N}),
                             Tensor(dfr.p, DType::I32, {B}), Tensor(dqn.p, DType::BF16, {256}), Tensor(dkn.p, DType::BF16, {256}),
                             Tensor(dqs.p, DType::BF16, {256, 16}), static_cast<float>(eps), qo, ko, nullptr);
    cuda_synchronize();
    const auto prepare = [&](const float* src, const float* w, int position, const float* scale) {
        double sq = 0;
        for (int d = 0; d < 256; ++d) sq += double(src[d]) * src[d];
        const double inv = 1.0 / std::sqrt(sq / 256 + eps);
        std::vector<double> n(256), r(256);
        for (int d = 0; d < 256; ++d) n[static_cast<std::size_t>(d)] = bfr(src[d] * inv * (1.0 + w[d]));
        r = n;
        for (int i = 0; i < 32; ++i) {
            const double freq = 1.0 / std::pow(1.0e7, 2.0 * i / 64.0), angle = position * freq;
            const double c = std::cos(angle), s = std::sin(angle);
            r[static_cast<std::size_t>(i)]      = bfr(n[static_cast<std::size_t>(i)] * c - n[static_cast<std::size_t>(i + 32)] * s);
            r[static_cast<std::size_t>(i + 32)] = bfr(n[static_cast<std::size_t>(i + 32)] * c + n[static_cast<std::size_t>(i)] * s);
        }
        if (scale != nullptr)
            for (int d = 0; d < 256; ++d) r[static_cast<std::size_t>(d)] = bfr(r[static_cast<std::size_t>(d)] * bfr(1.0 + scale[d]));
        return r;
    };
    std::vector<double> qref, kref;
    for (int col = 0; col < N; ++col) {
        const int position = frontiers[static_cast<std::size_t>(col / S)] + col % S;
        for (int h = 0; h < 16; ++h)
            for (double v : prepare(query.data() + static_cast<std::size_t>(col) * QR + h * 512, qn.data(), position, qs.data() + h * 256))
                qref.push_back(v);
        for (int g = 0; g < 2; ++g)
            for (double v : prepare(kvin.data() + static_cast<std::size_t>(col) * 1024 + g * 256, kn.data(), position, nullptr))
                kref.push_back(v);
    }
    const std::string l = " B=" + std::to_string(B);
    return check("dspine2_qsa_prepare q" + l, from_device_bf16(dqo, qref.size()), qref, kBf16Chain) +
           check("dspine2_qsa_prepare k" + l, from_device_bf16(dko, kref.size()), kref, kBf16Chain);
}

int test_qsa_positions() {
    constexpr int B = 4;
    std::mt19937 rng(71);
    const std::vector<int> frontiers{100, 3000, 2050, 5000};
    std::vector<int> selected(512ULL * B, 0), counts{0, 0, -1, 0};
    for (int b : {1, 3}) {
        std::vector<int> blocks(static_cast<std::size_t>(frontiers[static_cast<std::size_t>(b)] / 4));
        std::iota(blocks.begin(), blocks.end(), 0);
        std::shuffle(blocks.begin(), blocks.end(), rng);
        const int n = b == 1 ? 400 : 512;
        blocks.resize(static_cast<std::size_t>(n));
        std::sort(blocks.begin(), blocks.end());
        std::copy(blocks.begin(), blocks.end(), selected.begin() + static_cast<std::ptrdiff_t>(b) * 512);
        counts[static_cast<std::size_t>(b)] = n;
    }
    DeviceBuffer ds = device_i32(selected), dc = device_i32(counts), df = device_i32(frontiers), dp(2048ULL * B * 4),
                 dl(4ULL * B);
    Tensor positions(dp.p, DType::I32, {2048, B}), lengths(dl.p, DType::I32, {B});
    ops::dspine2_qsa_positions(Tensor(ds.p, DType::I32, {512, B}), Tensor(dc.p, DType::I32, {B}), Tensor(df.p, DType::I32, {B}),
                               positions, lengths, nullptr);
    cuda_synchronize();
    std::vector<int> pref(2048ULL * B, -1), lref(B);
    for (int b = 0; b < B; ++b) {
        const int a = frontiers[static_cast<std::size_t>(b)];
        int* out = pref.data() + static_cast<std::ptrdiff_t>(b) * 2048;
        if (a <= 2048) {
            for (int i = 0; i < a; ++i) out[i] = i;
            lref[static_cast<std::size_t>(b)] = a;
            continue;
        }
        std::vector<int> kept;
        const int n = counts[static_cast<std::size_t>(b)] < 0 ? a / 4 : counts[static_cast<std::size_t>(b)];
        for (int i = 0; i < n; ++i) {
            const int block = counts[static_cast<std::size_t>(b)] < 0 ? i : selected[static_cast<std::size_t>(b) * 512 + i];
            for (int p = 0; p < 4; ++p)
                if (block * 4 + p < a - 512) kept.push_back(block * 4 + p);
        }
        if (kept.size() > 1536) kept.resize(1536);
        for (int i = 0; i < 512; ++i) kept.push_back(a - 512 + i);
        std::copy(kept.begin(), kept.end(), out);
        lref[static_cast<std::size_t>(b)] = static_cast<int>(kept.size());
    }
    return check_exact("dspine2_qsa_positions positions", from_device_i32(dp, pref.size()), pref) +
           check_exact("dspine2_qsa_positions lengths", from_device_i32(dl, B), lref);
}

// One target layer's K/V in `storage`, generated as decoded values (rotated where the storage rotates them) and the
// original-domain rows the oracle attends.
struct TargetKV {
    KvCacheStorage storage;
    int pages = 0;
    DeviceBuffer k, v, ks, vs;
    std::vector<double> keys, values; // original domain [position][g][256]
};

TargetKV make_kv(KvCacheStorage storage, int positions, std::uint32_t seed) {
    TargetKV t;
    t.storage = storage;
    t.pages   = (positions + 63) / 64;
    const std::size_t rows = static_cast<std::size_t>(t.pages) * 2 * 64; // page-major: (page * 2 + g) * 64 + slot
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> uni(-1.0F, 1.0F);
    t.keys.assign(static_cast<std::size_t>(t.pages) * 64 * 2 * 256, 0.0);
    t.values = t.keys;
    const auto row_index = [](int position, int g) { return (static_cast<std::size_t>(position / 64) * 2 + g) * 64 + position % 64; };
    const auto put = [&](std::vector<double>& out, int position, int g, std::vector<double> decoded, bool rotated) {
        if (rotated) decoded = hadamard(decoded);
        std::copy(decoded.begin(), decoded.end(), out.begin() + (static_cast<std::ptrdiff_t>(position) * 2 + g) * 256);
    };
    const bool key_fp8 = storage == KvCacheStorage::Fp8E4M3Row256 || storage == KvCacheStorage::Fp8KeyNvfp4Value;
    const bool val_fp8 = storage == KvCacheStorage::Fp8E4M3Row256;
    const bool key_nv  = storage == KvCacheStorage::Nvfp4Group16;
    const bool val_nv  = storage == KvCacheStorage::Nvfp4Group16 || storage == KvCacheStorage::Fp8KeyNvfp4Value;
    if (storage == KvCacheStorage::BFloat16) {
        std::vector<std::uint16_t> k(rows * 256), v(rows * 256);
        for (int p = 0; p < t.pages * 64; ++p)
            for (int g = 0; g < 2; ++g) {
                std::vector<double> kd(256), vd(256);
                for (int d = 0; d < 256; ++d) {
                    const float kf = bf16_to_f32(f32_to_bf16(uni(rng))), vf = fp16_to_f32(f32_to_fp16_saturated(uni(rng)));
                    k[row_index(p, g) * 256 + d] = f32_to_bf16(kf);
                    v[row_index(p, g) * 256 + d] = f32_to_fp16_saturated(vf);
                    kd[static_cast<std::size_t>(d)] = kf, vd[static_cast<std::size_t>(d)] = vf;
                }
                put(t.keys, p, g, kd, false);
                put(t.values, p, g, vd, false);
            }
        t.k = to_device(k), t.v = to_device(v);
        return t;
    }
    // A plane of codes and its scales for one role.
    const auto role = [&](bool fp8, bool nv, bool int8, std::vector<double>& out, bool rotated, DeviceBuffer& codes_out,
                          DeviceBuffer& scales_out) {
        const int code_bytes = nv ? 128 : 256, scale_bytes = nv ? 16 : fp8 ? 2 : 8;
        std::vector<std::uint8_t> codes(rows * code_bytes), scales(rows * scale_bytes);
        for (int p = 0; p < t.pages * 64; ++p)
            for (int g = 0; g < 2; ++g) {
                const std::size_t r = row_index(p, g);
                std::vector<double> dec(256);
                if (int8) {
                    for (int grp = 0; grp < 4; ++grp) {
                        const std::uint16_t sh = f32_to_fp16_saturated(0.001F + 0.02F * std::abs(uni(rng)));
                        std::memcpy(&scales[r * 8 + grp * 2], &sh, 2);
                        for (int d = grp * 64; d < grp * 64 + 64; ++d) {
                            const int c = static_cast<int>(std::lround(uni(rng) * 127.0F));
                            codes[r * 256 + d] = static_cast<std::uint8_t>(static_cast<std::int8_t>(c));
                            dec[static_cast<std::size_t>(d)] = c * double(fp16_to_f32(sh));
                        }
                    }
                } else if (fp8) {
                    const std::uint16_t sh = f32_to_fp16_saturated(0.01F + 0.05F * std::abs(uni(rng)));
                    std::memcpy(&scales[r * 2], &sh, 2);
                    for (int d = 0; d < 256; ++d) {
                        std::uint8_t c = static_cast<std::uint8_t>(rng() & 0xFFU);
                        if ((c & 0x7FU) == 0x7FU) c &= 0xFEU; // no NaN code
                        codes[r * 256 + d] = c;
                        dec[static_cast<std::size_t>(d)] = e4m3(c) * fp16_to_f32(sh);
                    }
                } else {
                    for (int grp = 0; grp < 16; ++grp) {
                        std::uint8_t sc = static_cast<std::uint8_t>(0x20U + (rng() % 0x20U)); // positive normal E4M3
                        scales[r * 16 + grp] = sc;
                        for (int d = grp * 16; d < grp * 16 + 16; ++d) {
                            const unsigned c = rng() & 0xFU;
                            std::uint8_t& byte = codes[r * 128 + d / 2];
                            byte = static_cast<std::uint8_t>((byte & (d & 1 ? 0x0F : 0xF0)) | (c << (4 * (d & 1))));
                            dec[static_cast<std::size_t>(d)] = e2m1(c) * e4m3(sc);
                        }
                    }
                }
                put(out, p, g, dec, rotated);
            }
        codes_out = to_device(codes), scales_out = to_device(scales);
    };
    const bool int8 = storage == KvCacheStorage::Int8Group64;
    role(key_fp8, key_nv, int8, t.keys, true, t.k, t.ks);
    role(val_fp8, val_nv, int8, t.values, val_nv, t.v, t.vs);
    return t;
}

int test_qsa_attention(KvCacheStorage storage, int B) {
    const int N = S * B;
    const std::vector<int> lengths_host = [&] {
        std::vector<int> l(static_cast<std::size_t>(B));
        for (int b = 0; b < B; ++b) l[static_cast<std::size_t>(b)] = b == 0 ? 300 : b == 1 ? 2048 : 1 + 517 * b % 2048;
        return l;
    }();
    constexpr int kPositions = 3200; // the target's committed positions (pages of every lane's table)
    TargetKV kv = make_kv(storage, kPositions, 81 + static_cast<std::uint32_t>(storage));
    // Each lane's attended positions: distinct, any order; its table maps logical page i to physical (i + 7 b) % P.
    std::mt19937 rng(82);
    std::vector<int> positions(2048ULL * B, -1), tables(static_cast<std::size_t>(kv.pages) * B);
    for (int b = 0; b < B; ++b) {
        std::vector<int> all(kPositions);
        std::iota(all.begin(), all.end(), 0);
        std::shuffle(all.begin(), all.end(), rng);
        std::copy(all.begin(), all.begin() + lengths_host[static_cast<std::size_t>(b)], positions.begin() + static_cast<std::ptrdiff_t>(b) * 2048);
        for (int i = 0; i < kv.pages; ++i) tables[static_cast<std::size_t>(b) * kv.pages + i] = (i + 7 * b) % kv.pages;
    }
    const auto q = uniform(4096ULL * N, 83, -1.0F, 1.0F), bk = uniform(512ULL * N, 84, -1.0F, 1.0F);
    const auto kvin = uniform(1024ULL * N, 85, -1.0F, 1.0F), query = uniform(8192ULL * N, 86, -3.0F, 3.0F);
    const auto sink = uniform_f32(16, 87, -2.0F, 2.0F);
    std::vector<int> rows(static_cast<std::size_t>(B));
    std::iota(rows.begin(), rows.end(), 0);
    DeviceBuffer dq = to_device_bf16(q), dbk = to_device_bf16(bk), dkvin = to_device_bf16(kvin), dquery = to_device_bf16(query),
                 dsink = to_device_f32(sink), dpos = device_i32(positions), dlen = device_i32(lengths_host),
                 dtab = device_i32(tables), drows = device_i32(rows),
                 dscratch(ops::dspine2_qsa_attention_scratch_bytes(B)), dao(4096ULL * N * 2), dstats(32ULL * N * 4);
    ops::DSpine2TargetKV target;
    const bool bf16      = storage == KvCacheStorage::BFloat16;
    const bool nv_key    = storage == KvCacheStorage::Nvfp4Group16;
    const bool nv_value  = nv_key || storage == KvCacheStorage::Fp8KeyNvfp4Value;
    const DType code     = bf16 ? DType::BF16 : storage == KvCacheStorage::Int8Group64 ? DType::I8 : DType::U8;
    target.kv.k_pages    = Tensor(kv.k.p, code, {nv_key ? 128 : 256, 64, 2, kv.pages});
    target.kv.v_pages    = Tensor(kv.v.p, bf16 ? DType::FP16 : code, {nv_value ? 128 : 256, 64, 2, kv.pages});
    if (!bf16) {
        target.kv.k_scale_pages = Tensor(kv.ks.p, storage == KvCacheStorage::Int8Group64 ? DType::FP16 : nv_key ? DType::U8 : DType::FP16,
                                         {storage == KvCacheStorage::Int8Group64 ? 4 : nv_key ? 16 : 1, 64, 2, kv.pages});
        target.kv.v_scale_pages = Tensor(kv.vs.p, DType::U8, {1, 64, 2, kv.pages});
    }
    target.kv.head_dim     = 256;
    target.kv.num_kv_heads = 2;
    target.kv.storage      = storage;
    target.block_tables    = Tensor(dtab.p, DType::I32, {kv.pages, B});
    target.table_rows      = Tensor(drows.p, DType::I32, {B});
    Tensor ao(dao.p, DType::BF16, {4096, N}), stats(dstats.p, DType::FP32, {32, N});
    ops::dspine2_qsa_attention(Tensor(dq.p, DType::BF16, {256, 16, N}), Tensor(dbk.p, DType::BF16, {256, 2, N}),
                               Tensor(dkvin.p, DType::BF16, {1024, N}), Tensor(dquery.p, DType::BF16, {8192, N}), target,
                               Tensor(dpos.p, DType::I32, {2048, B}), Tensor(dlen.p, DType::I32, {B}),
                               Tensor(dsink.p, DType::FP32, {16}), dscratch.p, ao, stats, nullptr);
    cuda_synchronize();
    std::vector<double> aref(4096ULL * N), sref(32ULL * N);
    for (int col = 0; col < N; ++col) {
        const int b = col / S, s = col % S;
        for (int h = 0; h < 16; ++h) {
            const int g = h / 8;
            const float* qh = q.data() + (static_cast<std::size_t>(col) * 16 + h) * 256;
            std::vector<double> logits;
            std::vector<const double*> vrows;
            std::vector<std::vector<double>> block_v;
            for (int i = 0; i < lengths_host[static_cast<std::size_t>(b)]; ++i) {
                const int logical = positions[static_cast<std::size_t>(b) * 2048 + i];
                const int physical = tables[static_cast<std::size_t>(b) * kv.pages + logical / 64] * 64 + logical % 64;
                const double* key = kv.keys.data() + (static_cast<std::size_t>(physical) * 2 + g) * 256;
                double dot = 0;
                for (int d = 0; d < 256; ++d) dot += double(qh[d]) * key[d];
                logits.push_back(dot / 16.0);
                vrows.push_back(kv.values.data() + (static_cast<std::size_t>(physical) * 2 + g) * 256);
            }
            const std::size_t target_count = logits.size();
            for (int j = 0; j <= s; ++j) {
                const std::size_t c2 = static_cast<std::size_t>(b) * S + j;
                double dot = 0;
                for (int d = 0; d < 256; ++d) dot += double(qh[d]) * bk[(c2 * 2 + g) * 256 + d];
                logits.push_back(dot / 16.0);
                std::vector<double> v(256);
                for (int d = 0; d < 256; ++d) v[static_cast<std::size_t>(d)] = kvin[c2 * 1024 + 512 + g * 256 + d];
                block_v.push_back(v);
            }
            double m = -1e300;
            for (double l : logits) m = std::max(m, l);
            double sum = 0;
            for (double l : logits) sum += std::exp(l - m);
            const double lse_kv = m + std::log(sum), sk = sink[static_cast<std::size_t>(h)];
            const double top = std::max(lse_kv, sk), lse = top + std::log(std::exp(lse_kv - top) + std::exp(sk - top));
            const double gate = sigmoid(query[static_cast<std::size_t>(col) * 8192 + h * 512 + 256]);
            for (int d = 0; d < 256; ++d) {
                double o = 0;
                for (std::size_t i = 0; i < logits.size(); ++i) {
                    const double v = i < target_count ? vrows[i][d] : block_v[i - target_count][static_cast<std::size_t>(d)];
                    o += std::exp(logits[i] - lse) * v;
                }
                const double gd = sigmoid(query[static_cast<std::size_t>(col) * 8192 + h * 512 + 256 + d]);
                aref[(static_cast<std::size_t>(col) * 16 + h) * 256 + d] = bfr(o * gd);
            }
            (void)gate;
            sref[static_cast<std::size_t>(col) * 32 + h]      = sigmoid(sk - lse_kv);
            sref[static_cast<std::size_t>(col) * 32 + 16 + h] = 2.0 * sigmoid(0.2 * lse_kv) - 1.0;
        }
    }
    const std::string l = std::string(" ") + std::to_string(static_cast<int>(storage)) + " B=" + std::to_string(B);
    return check("dspine2_qsa_attention ao" + l, from_device_bf16(dao, aref.size()), aref, kBf16) +
           check("dspine2_qsa_attention stats" + l, from_device_f32(dstats, sref.size()), sref, kFp32Loose);
}

// ---- the GDN reader ------------------------------------------------------------------------------------------------

int test_gdn_conv(int B, bool l2) {
    const int C = 256, row = 64, P = row + C + 32;
    const auto proj = uniform(static_cast<std::size_t>(P) * 10 * B, 91, -1.0F, 1.0F), w = uniform(4ULL * C, 92, -1.0F, 1.0F);
    std::vector<int> valid(3ULL * B, 1);
    valid[0] = 0; // lane 0's a - 3 is before the context
    DeviceBuffer dp = to_device_bf16(proj), dw = to_device_bf16(w), dv = device_i32(valid), dout(static_cast<std::size_t>(C) * S * B * 4);
    Tensor out(dout.p, DType::FP32, {C, S * B});
    ops::dspine2_gdn_conv(Tensor(dp.p, DType::BF16, {P, 10 * B}), row, C, Tensor(dv.p, DType::I32, {3, B}),
                          Tensor(dw.p, DType::BF16, {4, C}), l2, out, nullptr);
    cuda_synchronize();
    std::vector<double> ref(static_cast<std::size_t>(C) * S * B);
    for (int b = 0; b < B; ++b) {
        for (int s = 0; s < S; ++s) {
            std::vector<double> y(C);
            for (int c = 0; c < C; ++c) {
                double acc = 0;
                for (int j = 0; j < 4; ++j) {
                    const int tpos = s - 3 + j; // < 0: boundary row 3 + tpos
                    double x;
                    if (tpos < 0) {
                        const int t = 3 + tpos;
                        x = valid[static_cast<std::size_t>(b * 3 + t)] ? double(proj[(static_cast<std::size_t>(S) * B + b * 3 + t) * P + row + c]) : 0.0;
                    } else {
                        x = proj[(static_cast<std::size_t>(b) * S + tpos) * P + row + c];
                    }
                    acc += x * w[static_cast<std::size_t>(c) * 4 + j];
                }
                y[static_cast<std::size_t>(c)] = silu(acc);
            }
            if (l2) {
                for (int head = 0; head < C / 128; ++head) {
                    double sq = 0;
                    for (int c = 0; c < 128; ++c) sq += y[static_cast<std::size_t>(head * 128 + c)] * y[static_cast<std::size_t>(head * 128 + c)];
                    for (int c = 0; c < 128; ++c) y[static_cast<std::size_t>(head * 128 + c)] /= std::sqrt(sq + 1e-6);
                }
            }
            std::copy(y.begin(), y.end(), ref.begin() + (static_cast<std::ptrdiff_t>(b) * S + s) * C);
        }
    }
    return check("dspine2_gdn_conv l2=" + std::to_string(l2), from_device_f32(dout, ref.size()), ref, kFp32);
}

int test_gdn_read(int B, bool wy, bool fp16) {
    const int N = S * B, P = 4096 + 64 + 128;
    const int z_row = 0, a_row = wy ? 4096 : -1, b_row = wy ? 4096 + 32 : -1;
    const auto q = uniform_f32(2048ULL * N, 101, -0.1F, 0.1F), k = uniform_f32(2048ULL * N, 102, -0.1F, 0.1F);
    const auto v = uniform_f32(4096ULL * N, 103, -1.0F, 1.0F), gates = uniform(static_cast<std::size_t>(P) * N, 104, -2.0F, 2.0F);
    const auto a_log = uniform_f32(32, 105, -2.0F, 0.5F), dt_bias = uniform_f32(32, 106, -1.0F, 1.0F), norm = uniform(128, 107, 0.5F, 1.5F);
    const int slots_count = B + 2;
    const std::int64_t stride = 128LL * 128 * 32 + 64; // a padded slot
    std::vector<float> states = uniform_f32(static_cast<std::size_t>(stride) * slots_count, 108, -1.0F, 1.0F);
    if (fp16) round_to_fp16(states);
    std::vector<int> slots(static_cast<std::size_t>(B));
    for (int b = 0; b < B; ++b) slots[static_cast<std::size_t>(b)] = (b * 3 + 1) % slots_count;
    DeviceBuffer dq = to_device_f32(q), dk = to_device_f32(k), dv = to_device_f32(v), dg = to_device_bf16(gates),
                 dal = to_device_f32(a_log), ddt = to_device_f32(dt_bias), dn = to_device_bf16(norm), dsl = device_i32(slots),
                 dout(4096ULL * N * 2);
    DeviceBuffer dst = fp16 ? to_device(fp16_saturated_bits(states)) : to_device_f32(states);
    Tensor tq(dq.p, DType::FP32, {2048, N}), tk(dk.p, DType::FP32, {2048, N}), tv(dv.p, DType::FP32, {4096, N}),
        tal(dal.p, DType::FP32, {32}), tdt(ddt.p, DType::FP32, {32}), out(dout.p, DType::BF16, {4096, N});
    ops::DSpine2TargetState state{.base = dst.p, .fp16 = fp16, .slot_stride = stride, .slots = Tensor(dsl.p, DType::I32, {B})};
    ops::dspine2_gdn_read(tq, wy ? &tk : nullptr, wy ? &tv : nullptr, Tensor(dg.p, DType::BF16, {P, N}), z_row, a_row, b_row,
                          wy ? &tal : nullptr, wy ? &tdt : nullptr, state, Tensor(dn.p, DType::BF16, {128}), out, nullptr);
    cuda_synchronize();
    const double scale = 1.0 / std::sqrt(128.0);
    std::vector<double> ref(4096ULL * N);
    for (int b = 0; b < B; ++b) {
        const float* base = states.data() + static_cast<std::size_t>(slots[static_cast<std::size_t>(b)]) * stride;
        for (int h = 0; h < 32; ++h) {
            const int kh = h / 2;
            const auto Sm = [&](int vd, int kc) { return bfr(base[(static_cast<std::size_t>(h) * 128 + vd) * 128 + kc]); };
            const auto Q = [&](int s, int e) { return double(q[(static_cast<std::size_t>(b) * S + s) * 2048 + kh * 128 + e]); };
            const auto K = [&](int s, int e) { return double(k[(static_cast<std::size_t>(b) * S + s) * 2048 + kh * 128 + e]); };
            std::vector<std::array<double, 128>> o(S);
            double G[S], beta[S];
            if (wy) {
                double run = 0;
                for (int s = 0; s < S; ++s) {
                    const std::size_t col = static_cast<std::size_t>(b) * S + s;
                    const double x = gates[col * P + a_row + h] + dt_bias[static_cast<std::size_t>(h)];
                    const double sp = x > 20.0 ? x : std::log1p(std::exp(x));
                    run += -std::exp(a_log[static_cast<std::size_t>(h)]) * sp;
                    G[s] = run;
                    beta[s] = sigmoid(gates[col * P + b_row + h]);
                }
            }
            for (int vd = 0; vd < 128; ++vd) {
                double rq[S], rk[S], delta[S];
                for (int s = 0; s < S; ++s) {
                    rq[s] = rk[s] = 0;
                    for (int kc = 0; kc < 128; ++kc) {
                        rq[s] += bfr(Q(s, kc)) * Sm(vd, kc);
                        rk[s] += bfr(K(s, kc)) * Sm(vd, kc);
                    }
                }
                if (!wy) {
                    for (int s = 0; s < S; ++s) o[static_cast<std::size_t>(s)][static_cast<std::size_t>(vd)] = rq[s] * scale;
                    continue;
                }
                const auto kk = [&](int i, int j) { double a = 0; for (int e = 0; e < 128; ++e) a += K(i, e) * K(j, e); return a; };
                const auto qk = [&](int i, int j) { double a = 0; for (int e = 0; e < 128; ++e) a += Q(i, e) * scale * K(j, e); return a; };
                for (int i = 0; i < S; ++i) {
                    const double vi = v[(static_cast<std::size_t>(b) * S + i) * 4096 + h * 128 + vd];
                    double x = (vi - rk[i] * std::exp(G[i])) * beta[i];
                    for (int j = 0; j < i; ++j) x -= kk(i, j) * beta[i] * std::exp(G[i] - G[j]) * delta[j];
                    delta[i] = x;
                }
                for (int i = 0; i < S; ++i) {
                    double x = rq[i] * scale * std::exp(G[i]);
                    for (int j = 0; j <= i; ++j) x += qk(i, j) * (j < i ? std::exp(G[i] - G[j]) : 1.0) * delta[j];
                    o[static_cast<std::size_t>(i)][static_cast<std::size_t>(vd)] = x;
                }
            }
            for (int s = 0; s < S; ++s) {
                const std::size_t col = static_cast<std::size_t>(b) * S + s;
                double sq = 0;
                for (int vd = 0; vd < 128; ++vd) sq += o[static_cast<std::size_t>(s)][static_cast<std::size_t>(vd)] * o[static_cast<std::size_t>(s)][static_cast<std::size_t>(vd)];
                const double inv = 1.0 / std::sqrt(sq / 128 + 1e-6);
                for (int vd = 0; vd < 128; ++vd) {
                    const double z = gates[col * P + z_row + h * 128 + vd];
                    ref[col * 4096 + h * 128 + vd] = bfr(o[static_cast<std::size_t>(s)][static_cast<std::size_t>(vd)] * inv * norm[static_cast<std::size_t>(vd)] * sigmoid(z));
                }
            }
        }
    }
    return check(std::string("dspine2_gdn_read ") + (wy ? "inblock" : "readonly") + (fp16 ? " fp16" : " fp32") +
                     " B=" + std::to_string(B),
                 from_device_bf16(dout, ref.size()), ref, kBf16);
}

int test_clsm(int B) {
    const int N = S * B, P = 300, h_row = 100;
    const auto gates = uniform(static_cast<std::size_t>(P) * N, 111, -2.0F, 2.0F), stats = uniform_f32(32ULL * N, 112, -1.0F, 1.0F);
    const auto sd = uniform_f32(128ULL * 32, 113, -0.5F, 0.5F), bias = uniform_f32(128, 114, -0.5F, 0.5F);
    const auto go = uniform(static_cast<std::size_t>(H) * N, 115, -2.0F, 2.0F), dyn = uniform(static_cast<std::size_t>(H) * N, 116, -2.0F, 2.0F);
    const auto bs = uniform_f32(H, 117, 0.5F, 1.5F), ao = uniform(static_cast<std::size_t>(H) * N, 118, -2.0F, 2.0F);
    DeviceBuffer dg = to_device_bf16(gates), dsts = to_device_f32(stats), dsd = to_device_f32(sd), db = to_device_f32(bias),
                 dlat(128ULL * N * 2), dgo = to_device_bf16(go), ddy = to_device_bf16(dyn), dbs = to_device_f32(bs),
                 dao = to_device_bf16(ao);
    Tensor lat(dlat.p, DType::BF16, {128, N}), tao(dao.p, DType::BF16, {H, N});
    ops::dspine2_clsm_latent(Tensor(dg.p, DType::BF16, {P, N}), h_row, Tensor(dsts.p, DType::FP32, {32, N}),
                             Tensor(dsd.p, DType::FP32, {32, 128}), Tensor(db.p, DType::FP32, {128}), lat, nullptr);
    ops::dspine2_clsm_apply(Tensor(dgo.p, DType::BF16, {H, N}), Tensor(ddy.p, DType::BF16, {H, N}), Tensor(dbs.p, DType::FP32, {H}),
                            tao, nullptr);
    cuda_synchronize();
    std::vector<double> lref, aref;
    for (int c = 0; c < N; ++c) {
        for (int j = 0; j < 128; ++j) {
            double s = bias[static_cast<std::size_t>(j)];
            for (int i = 0; i < 32; ++i) s += double(stats[static_cast<std::size_t>(c) * 32 + i]) * sd[static_cast<std::size_t>(j) * 32 + i];
            lref.push_back(bfr(silu(gates[static_cast<std::size_t>(c) * P + h_row + j] + s)));
        }
        for (int d = 0; d < H; ++d) {
            const std::size_t at = static_cast<std::size_t>(c) * H + d;
            aref.push_back(bfr(ao[at] + bfr(go[at] * (bs[static_cast<std::size_t>(d)] + 0.5 * std::tanh(dyn[at])))));
        }
    }
    return check("dspine2_clsm_latent", from_device_bf16(dlat, lref.size()), lref, kBf16) +
           check("dspine2_clsm_apply", from_device_bf16(dao, aref.size()), aref, kBf16Chain);
}

// ---- the bridge ----------------------------------------------------------------------------------------------------

// A [V, H] table as BF16 rows or Q8_G32_FP16 RowSplit (codes [V, 2048], FP16 scales [V, 64]), and its decoded rows.
using Format = ops::DSpine2RowFormat;
constexpr std::array kFormats{Format::Bf16, Format::Q8, Format::P12};

std::string format_name(Format f) { return f == Format::Q8 ? "q8" : f == Format::P12 ? "p12" : "bf16"; }

struct Table {
    DeviceBuffer values, scales;
    WeightParent parent; // bf16_p12: the packed planes' parent
    ops::DSpine2TableRows rows;
    std::vector<double> decoded;
};

// A [V, H] table of BF16 rows (P12: those rows packed by bf16_p12_pack, the loader's packing, and bound as the loader
// binds them) or of Q8_G32 codes and scales; `decoded` is its represented values.
Table make_table(int V, Format format, std::uint32_t seed) {
    Table t;
    t.decoded.resize(static_cast<std::size_t>(V) * H);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> uni(-1.0F, 1.0F);
    if (format == Format::P12) {
        // Values over several binades (some rows' exponents escape the 15-code window).
        std::vector<float> v = uniform(static_cast<std::size_t>(V) * H, seed, -0.1F, 0.1F);
        for (std::size_t i = 0; i < v.size(); i += 61) v[i] *= 4096.0F;
        DeviceBuffer source = to_device_bf16(v);
        t.decoded           = as_double(v);
        for (double& x : t.decoded) x = bfr(x);
        DeviceBuffer scratch(ops::bf16_p12_pack_scratch_bytes(V)), count(4);
        ops::bf16_p12_count(source.p, V, H, scratch.p, static_cast<std::uint32_t*>(count.p), nullptr);
        cuda_synchronize();
        const std::uint32_t escapes = from_device_i32(count, 1).front();
        if (escapes == 0) throw std::runtime_error("the P12 fixture has no escapes");
        t.parent.geometry = bf16_p12_geometry(V, H, escapes);
        t.values          = DeviceBuffer(t.parent.geometry.bytes);
        ops::bf16_p12_pack(source.p, V, H, escapes, scratch.p, t.values.p, nullptr);
        cuda_synchronize();
        t.parent.data = t.parent.device = static_cast<const std::byte*>(t.values.p);
        const WeightView view{{static_cast<std::uint64_t>(V), static_cast<std::uint64_t>(H)},
                              {{&t.parent, 0, static_cast<std::uint64_t>(V) * H}}};
        t.rows = ops::dspine2_table_rows(native_weight(view));
        return t;
    }
    if (format == Format::Q8) {
        std::vector<std::int8_t> codes(static_cast<std::size_t>(V) * H);
        std::vector<std::uint16_t> scales(static_cast<std::size_t>(V) * (H / 32));
        for (int r = 0; r < V; ++r)
            for (int g = 0; g < H / 32; ++g) {
                const std::uint16_t s = f32_to_fp16_saturated(0.0005F + 0.002F * std::abs(uni(rng)));
                scales[static_cast<std::size_t>(r) * (H / 32) + g] = s;
                for (int d = g * 32; d < g * 32 + 32; ++d) {
                    const int c = static_cast<int>(std::lround(uni(rng) * 127.0F));
                    codes[static_cast<std::size_t>(r) * H + d] = static_cast<std::int8_t>(c);
                    t.decoded[static_cast<std::size_t>(r) * H + d] = c * double(fp16_to_f32(s));
                }
            }
        t.values = to_device(codes), t.scales = to_device(scales);
        t.rows = {.values = t.values.p, .scales = t.scales.p, .format = Format::Q8, .rows = V, .row_pad = H};
    } else {
        std::vector<float> v = uniform(static_cast<std::size_t>(V) * H, seed, -0.1F, 0.1F);
        t.values = to_device_bf16(v);
        t.decoded = as_double(v);
        t.rows = {.values = t.values.p, .scales = nullptr, .format = Format::Bf16, .rows = V, .row_pad = H};
    }
    return t;
}

int test_row_dots(Format format) {
    constexpr int V = 5000, M = 64, N = 6;
    Table table = make_table(V, format, 121);
    const auto x = uniform(static_cast<std::size_t>(H) * N, 122, -1.0F, 1.0F);
    std::mt19937 rng(123);
    const std::int64_t ids_stride = M + 5, out_stride = M + 3;
    std::vector<int> ids(static_cast<std::size_t>(ids_stride) * N, 0);
    for (int n = 0; n < N; ++n)
        for (int i = 0; i < M; ++i) ids[static_cast<std::size_t>(n * ids_stride + i)] = (i % 9 == 4) ? -1 : static_cast<int>(rng() % V);
    DeviceBuffer dids = device_i32(ids), dx = to_device_bf16(x), dout(static_cast<std::size_t>(out_stride) * N * 4);
    dout.fill(0);
    Tensor out(dout.p, DType::FP32, {static_cast<std::int32_t>(out_stride), N});
    ops::dspine2_row_dots(table.rows, Tensor(dids.p, DType::I32, {static_cast<std::int32_t>(ids_stride), N}), M, ids_stride,
                          Tensor(dx.p, DType::BF16, {H, N}), out, out_stride, nullptr);
    cuda_synchronize();
    const auto got_all = from_device_f32(dout, static_cast<std::size_t>(out_stride) * N);
    std::vector<double> got, ref;
    int failures = 0;
    for (int n = 0; n < N; ++n)
        for (int i = 0; i < M; ++i) {
            const int id = ids[static_cast<std::size_t>(n * ids_stride + i)];
            const double g = got_all[static_cast<std::size_t>(n * out_stride + i)];
            if (id < 0) {
                failures += !(std::isinf(g) && g < 0);
                continue;
            }
            double dot = 0;
            for (int d = 0; d < H; ++d) dot += table.decoded[static_cast<std::size_t>(id) * H + d] * x[static_cast<std::size_t>(n) * H + d];
            got.push_back(g);
            ref.push_back(dot);
        }
    if (failures) std::cerr << "dspine2_row_dots: an id of -1 did not give -inf\n";
    return failures + check("dspine2_row_dots " + format_name(format), got, ref, kFp32);
}

int test_gather(Format format) {
    constexpr int V = 3000, N = 9;
    Table table = make_table(V, format, 131);
    const std::vector<int> ids{0, 17, 2999, 5, 5, 1024, 77, 2048, 1};
    DeviceBuffer dids = device_i32(ids), dout(static_cast<std::size_t>(H) * N * 2);
    Tensor out(dout.p, DType::BF16, {H, N});
    ops::dspine2_gather_rows(table.rows, Tensor(dids.p, DType::I32, {N}), out, nullptr);
    cuda_synchronize();
    std::vector<double> ref;
    for (int id : ids)
        for (int d = 0; d < H; ++d) ref.push_back(bfr(table.decoded[static_cast<std::size_t>(id) * H + d]));
    int failures = check("dspine2_gather_rows " + format_name(format), from_device_bf16(dout, ref.size()), ref, kBf16);
    // The gather ids of a row_dots over gathered rows.
    constexpr int M = 5, C = 3;
    const std::int64_t stride = 7;
    std::vector<int> in(static_cast<std::size_t>(stride) * C, 99);
    for (int c = 0; c < C; ++c)
        for (int i = 0; i < M; ++i) in[static_cast<std::size_t>(c * stride + i)] = (i + c) % 3 == 0 ? -1 : 10 * c + i;
    DeviceBuffer din = device_i32(in), dg(4ULL * M * C), dl(4ULL * M * C);
    Tensor gather(dg.p, DType::I32, {M * C}), local(dl.p, DType::I32, {M * C});
    ops::dspine2_gather_ids(Tensor(din.p, DType::I32, {static_cast<std::int32_t>(stride), C}), M, stride, C, gather, local, nullptr);
    cuda_synchronize();
    std::vector<int> gref, lref;
    for (int c = 0; c < C; ++c)
        for (int i = 0; i < M; ++i) {
            const int id = in[static_cast<std::size_t>(c * stride + i)];
            gref.push_back(id >= 0 ? id : 0);
            lref.push_back(id >= 0 ? c * M + i : -1);
        }
    if (format == Format::Bf16) {
        failures += check_exact("dspine2_gather_ids gather", from_device_i32(dg, gref.size()), gref) +
                    check_exact("dspine2_gather_ids local", from_device_i32(dl, lref.size()), lref);
    }
    return failures;
}

int test_norm_senders(int B) {
    const auto x = uniform(static_cast<std::size_t>(H) * S * B, 141, -2.0F, 2.0F), w = uniform(H, 142, 0.5F, 1.5F);
    DeviceBuffer dx = to_device_bf16(x), dw = to_device_bf16(w), dout(static_cast<std::size_t>(H) * 6 * B * 2);
    Tensor out(dout.p, DType::BF16, {H, 6 * B});
    ops::dspine2_norm_senders(Tensor(dx.p, DType::BF16, {H, S * B}), Tensor(dw.p, DType::BF16, {H}), 1e-6F, out, nullptr);
    cuda_synchronize();
    std::vector<double> ref;
    for (int b = 0; b < B; ++b)
        for (int s = 0; s < 6; ++s) {
            std::vector<double> c(x.begin() + (static_cast<std::ptrdiff_t>(b) * S + s) * H, x.begin() + (static_cast<std::ptrdiff_t>(b) * S + s + 1) * H);
            for (double v : rms_norm(c.data(), w.data(), H, 1e-6)) ref.push_back(bfr(v));
        }
    return check("dspine2_norm_senders", from_device_bf16(dout, ref.size()), ref, kBf16);
}

int test_bridge_clusters() {
    constexpr int N = 4;
    std::vector<float> logits = uniform(1024ULL * N, 151, -4.0F, 4.0F);
    // Ties: column 1's two best are equal (the lower cluster first), column 2's best three are equal.
    logits[1024 + 10] = logits[1024 + 700] = 9.0F;
    logits[2048 + 5] = logits[2048 + 3] = logits[2048 + 900] = 8.0F;
    std::vector<int> ids(1024ULL * 256), novel(1024ULL * 256);
    std::mt19937 rng(152);
    for (std::size_t i = 0; i < ids.size(); ++i) {
        ids[i]   = static_cast<int>(rng() % 248320);
        novel[i] = (rng() % 5) != 0;
    }
    DeviceBuffer dl = to_device_bf16(logits), di = device_i32(ids), dn = device_i32(novel), dout(512ULL * N * 4);
    Tensor out(dout.p, DType::I32, {512, N});
    ops::dspine2_bridge_clusters(Tensor(dl.p, DType::BF16, {1024, N}), Tensor(di.p, DType::I32, {256, 1024}),
                                 Tensor(dn.p, DType::I32, {256, 1024}), out, nullptr);
    cuda_synchronize();
    std::vector<int> ref;
    for (int n = 0; n < N; ++n) {
        std::vector<int> order(1024);
        std::iota(order.begin(), order.end(), 0);
        const float* l = logits.data() + static_cast<std::size_t>(n) * 1024;
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            const float va = bf16_to_f32(f32_to_bf16(l[a])), vb = bf16_to_f32(f32_to_bf16(l[b]));
            return va > vb || (va == vb && a < b);
        });
        for (int k = 0; k < 512; ++k) {
            const std::size_t at = static_cast<std::size_t>(order[static_cast<std::size_t>(k / 256)]) * 256 + k % 256;
            ref.push_back(novel[at] ? ids[at] : -1);
        }
    }
    return check_exact("dspine2_bridge_clusters", from_device_i32(dout, ref.size()), ref);
}

int test_bridge_softmax() {
    constexpr int N = 3, hop = 2;
    const auto core = uniform(8192ULL * N, 161, -3.0F, 3.0F);
    std::vector<float> dyn = uniform_f32(512ULL * N, 162, -3.0F, 3.0F);
    for (int i = 0; i < 512 * N; i += 7) dyn[static_cast<std::size_t>(i)] = -INFINITY;
    const auto raw = uniform_f32(4, 163, -1.0F, 1.0F);
    DeviceBuffer dc = to_device_bf16(core), dd = to_device_f32(dyn), dr = to_device_f32(raw), dpc(8192ULL * N * 2), dpd(512ULL * N * 2);
    Tensor pc(dpc.p, DType::BF16, {8192, N}), pd(dpd.p, DType::BF16, {512, N});
    ops::dspine2_bridge_softmax(Tensor(dc.p, DType::BF16, {8192, N}), Tensor(dd.p, DType::FP32, {512, N}),
                                Tensor(dr.p, DType::FP32, {4}), hop, pc, pd, nullptr);
    cuda_synchronize();
    std::vector<double> rc, rd;
    const double beta = 0.5 + 11.5 * sigmoid(raw[hop]);
    for (int n = 0; n < N; ++n) {
        double m = -1e300, sum = 0;
        for (int i = 0; i < 8192; ++i) m = std::max(m, core[static_cast<std::size_t>(n) * 8192 + i] * beta);
        for (int i = 0; i < 512; ++i) m = std::max(m, dyn[static_cast<std::size_t>(n) * 512 + i] * beta);
        for (int i = 0; i < 8192; ++i) sum += std::exp(core[static_cast<std::size_t>(n) * 8192 + i] * beta - m);
        for (int i = 0; i < 512; ++i) sum += std::isinf(dyn[static_cast<std::size_t>(n) * 512 + i]) ? 0.0 : std::exp(dyn[static_cast<std::size_t>(n) * 512 + i] * beta - m);
        for (int i = 0; i < 8192; ++i) rc.push_back(bfr(std::exp(core[static_cast<std::size_t>(n) * 8192 + i] * beta - m) / sum));
        for (int i = 0; i < 512; ++i) {
            const float v = dyn[static_cast<std::size_t>(n) * 512 + i];
            rd.push_back(std::isinf(v) ? 0.0 : bfr(std::exp(v * beta - m) / sum));
        }
    }
    return check("dspine2_bridge_softmax core", from_device_bf16(dpc, rc.size()), rc, kBf16) +
           check("dspine2_bridge_softmax dynamic", from_device_bf16(dpd, rd.size()), rd, kBf16);
}

int test_bridge_embed(Format format, int B) {
    const int V = 4000, Ns = 6 * B;
    Table table = make_table(V, format, 171);
    const auto e = uniform(static_cast<std::size_t>(H) * B, 172, -1.0F, 1.0F), core = uniform(static_cast<std::size_t>(H) * Ns, 173, -0.5F, 0.5F);
    std::vector<float> p = uniform(512ULL * Ns, 174, 0.0F, 0.01F);
    std::vector<int> ids(512ULL * Ns);
    std::mt19937 rng(175);
    for (std::size_t i = 0; i < ids.size(); ++i) {
        ids[i] = i % 11 == 3 ? -1 : static_cast<int>(rng() % V);
        if (i % 13 == 5) p[i] = 0.0F;
    }
    DeviceBuffer de = to_device_bf16(e), dc = to_device_bf16(core), dp = to_device_bf16(p), di = device_i32(ids),
                 dsc(ops::dspine2_bridge_embed_scratch_bytes(B)), dout(static_cast<std::size_t>(H) * S * B * 2);
    Tensor out(dout.p, DType::BF16, {H, S, B});
    ops::dspine2_bridge_embed(Tensor(de.p, DType::BF16, {H, B}), Tensor(dc.p, DType::BF16, {H, Ns}), Tensor(dp.p, DType::BF16, {512, Ns}),
                              Tensor(di.p, DType::I32, {512, Ns}), table.rows, dsc.p, out, nullptr);
    cuda_synchronize();
    std::vector<double> ref;
    for (int b = 0; b < B; ++b)
        for (int s = 0; s < S; ++s)
            for (int d = 0; d < H; ++d) {
                if (s == 0) {
                    ref.push_back(e[static_cast<std::size_t>(b) * H + d]);
                    continue;
                }
                const int n = b * 6 + s - 1;
                double dyn = 0;
                for (int i = 0; i < 512; ++i) {
                    const int id = ids[static_cast<std::size_t>(n) * 512 + i];
                    if (id >= 0) dyn += double(p[static_cast<std::size_t>(n) * 512 + i]) * table.decoded[static_cast<std::size_t>(id) * H + d];
                }
                ref.push_back(bfr(core[static_cast<std::size_t>(n) * H + d] + dyn));
            }
    return check("dspine2_bridge_embed " + format_name(format) + " B=" + std::to_string(B),
                 from_device_bf16(dout, ref.size()), ref, kBf16);
}

int test_spine(int B, int hop) {
    const int N = S * B;
    const auto en = uniform(2560ULL * N, 181, -1.0F, 1.0F), hn = uniform(1536ULL * N, 182, -1.0F, 1.0F);
    const auto gb = uniform_f32(4ULL * 512, 183, -1.0F, 1.0F), rb = uniform_f32(3ULL * 512, 184, -1.0F, 1.0F);
    const auto u0 = uniform_f32(512ULL * N, 185, -1.0F, 1.0F);
    DeviceBuffer den = to_device_bf16(en), dhn = to_device_bf16(hn), dgb = to_device_f32(gb), drb = to_device_f32(rb),
                 du = to_device_f32(u0), dum(512ULL * N * 2), dst(1024ULL * N * 2);
    Tensor u(du.p, DType::FP32, {512, N}), um(dum.p, DType::BF16, {512, N}), st(dst.p, DType::BF16, {1024, N});
    ops::dspine2_spine(Tensor(den.p, DType::BF16, {2560, N}), Tensor(dhn.p, DType::BF16, {1536, N}), Tensor(dgb.p, DType::FP32, {512, 4}),
                       Tensor(drb.p, DType::FP32, {512, 3}), hop, u, um, st, nullptr);
    cuda_synchronize();
    std::vector<double> uref(512ULL * N), umref(512ULL * N), stref(1024ULL * N);
    for (int b = 0; b < B; ++b)
        for (int h = 0; h < 8; ++h)
            for (int i = 0; i < S; ++i) {
                const std::size_t ci = static_cast<std::size_t>(b) * S + i;
                std::vector<double> sc(static_cast<std::size_t>(i + 1));
                double m = -1e300;
                for (int j = 0; j <= i; ++j) {
                    const std::size_t cj = static_cast<std::size_t>(b) * S + j;
                    double dot = 0;
                    for (int e = 0; e < 64; ++e) dot += double(hn[ci * 1536 + h * 64 + e]) * en[cj * 2560 + h * 64 + e];
                    sc[static_cast<std::size_t>(j)] = dot / 8.0 - 0.25 * std::exp2(h / 7.0) * (i - j);
                    m = std::max(m, sc[static_cast<std::size_t>(j)]);
                }
                double sum = 0;
                for (double v : sc) sum += std::exp(v - m);
                for (int e = 0; e < 64; ++e) {
                    const int d = h * 64 + e;
                    double agg = 0;
                    for (int j = 0; j <= i; ++j) agg += std::exp(sc[static_cast<std::size_t>(j)] - m) / sum * en[(static_cast<std::size_t>(b) * S + j) * 2560 + 512 + d];
                    const double g = sigmoid(double(hn[ci * 1536 + 512 + d]) + en[ci * 2560 + 1536 + d] + gb[static_cast<std::size_t>(hop) * 512 + d]);
                    const double msg = g * (agg + en[ci * 2560 + 1024 + d]);
                    const double val = hop > 0 ? sigmoid(rb[static_cast<std::size_t>(hop - 1) * 512 + d]) * u0[ci * 512 + d] + msg : msg;
                    uref[ci * 512 + d] = val;
                    umref[ci * 512 + d] = bfr(val * (1.0 + std::tanh(hn[ci * 1536 + 1024 + d])));
                    stref[ci * 1024 + d] = en[ci * 2560 + 2048 + d];
                    stref[ci * 1024 + 512 + d] = bfr(val);
                }
            }
    const std::string l = " B=" + std::to_string(B) + " hop=" + std::to_string(hop);
    return check("dspine2_spine u" + l, from_device_f32(du, uref.size()), uref, kFp32Loose) +
           check("dspine2_spine u_mod" + l, from_device_bf16(dum, umref.size()), umref, kBf16) +
           check("dspine2_spine steer_in" + l, from_device_bf16(dst, stref.size()), stref, kBf16);
}

int test_bridge_write(int B) {
    const int N = S * B, hop = 1;
    const std::int64_t ctx_stride = H * 2;
    const auto wproj = uniform(static_cast<std::size_t>(H) * N, 191, -1.0F, 1.0F), h0 = uniform(static_cast<std::size_t>(H) * N, 192, -2.0F, 2.0F);
    const auto ctx = uniform(static_cast<std::size_t>(ctx_stride) * B, 193, -1.0F, 1.0F), norm = uniform(H, 194, 0.5F, 1.5F);
    const auto ws = uniform_f32(4, 195, 0.1F, 1.0F);
    DeviceBuffer dw = to_device_bf16(wproj), dh = to_device_bf16(h0), dc = to_device_bf16(ctx), dn = to_device_bf16(norm),
                 dws = to_device_f32(ws), dhn(static_cast<std::size_t>(H) * N * 2);
    Tensor th(dh.p, DType::BF16, {H, N}), thn(dhn.p, DType::BF16, {H, N});
    ops::dspine2_bridge_write(Tensor(dw.p, DType::BF16, {H, N}), Tensor(dws.p, DType::FP32, {4}), hop,
                              Tensor(dc.p, DType::BF16, {H, B}), ctx_stride, Tensor(dn.p, DType::BF16, {H}), 1e-6F, th, thn, nullptr);
    cuda_synchronize();
    std::vector<double> href, hnref;
    for (int c = 0; c < N; ++c) {
        double sq = 0;
        for (int d = 0; d < H; ++d) sq += double(h0[static_cast<std::size_t>(c) * H + d]) * h0[static_cast<std::size_t>(c) * H + d];
        const double rmsh = std::sqrt(std::max(sq / H, 1e-30));
        std::vector<double> x(H);
        for (int d = 0; d < H; ++d) {
            double v = bfr(h0[static_cast<std::size_t>(c) * H + d] + rmsh * ws[hop] * wproj[static_cast<std::size_t>(c) * H + d]);
            v = bfr(v + ctx[static_cast<std::size_t>(c / S) * ctx_stride + d]);
            x[static_cast<std::size_t>(d)] = v;
            href.push_back(v);
        }
        for (double v : rms_norm(x.data(), norm.data(), H, 1e-6)) hnref.push_back(bfr(v));
    }
    return check("dspine2_bridge_write h", from_device_bf16(dh, href.size()), href, kBf16Chain) +
           check("dspine2_bridge_write hn", from_device_bf16(dhn, hnref.size()), hnref, kBf16Chain);
}

// ---- pass 1 and the tail -------------------------------------------------------------------------------------------

int test_topk(int K, int valid, int N) {
    const int rows = valid + 13;
    std::vector<float> logits = uniform_f32(static_cast<std::size_t>(rows) * N, 201 + K, -10.0F, 10.0F);
    // Ties across groups and, with more than one column, a column of repeated values.
    for (int i = 0; i < rows; i += 97) logits[static_cast<std::size_t>(i)] = 9.5F;
    for (int i = 0; i < rows && N > 1; ++i) logits[static_cast<std::size_t>(rows) + i] = static_cast<float>(i % 50);
    DeviceBuffer dl = to_device_f32(logits), dsc(ops::dspine2_topk_scratch_bytes(valid, N, K)), dids(4ULL * K * N);
    Tensor ids(dids.p, DType::I32, {K, N});
    ops::dspine2_topk(Tensor(dl.p, DType::FP32, {rows, N}), valid, K, dsc.p, ids, nullptr);
    cuda_synchronize();
    std::vector<int> ref;
    for (int n = 0; n < N; ++n) {
        std::vector<int> order(static_cast<std::size_t>(valid));
        std::iota(order.begin(), order.end(), 0);
        const float* x = logits.data() + static_cast<std::size_t>(n) * rows;
        std::partial_sort(order.begin(), order.begin() + K, order.end(),
                          [&](int a, int b) { return x[a] > x[b] || (x[a] == x[b] && a < b); });
        ref.insert(ref.end(), order.begin(), order.begin() + K);
    }
    return check_exact("dspine2_topk K=" + std::to_string(K) + " valid=" + std::to_string(valid),
                       from_device_i32(dids, ref.size()), ref);
}

// Listed rows: distinct rows, ties (the lower row first), a NaN (as -inf), and a column with fewer live entries than k
// (its later ranks repeat rank 0).
int test_topk_listed(int K, int cap, int N) {
    std::vector<int> rows(static_cast<std::size_t>(cap) * N), counts(static_cast<std::size_t>(N));
    std::vector<float> logits = uniform_f32(static_cast<std::size_t>(cap) * N, 261 + K, -8.0F, 8.0F);
    std::mt19937 rng(262);
    for (int n = 0; n < N; ++n) {
        counts[static_cast<std::size_t>(n)] = n == N - 1 ? K / 2 : cap - n * 3;
        std::vector<int> pool(5000);
        std::iota(pool.begin(), pool.end(), 0);
        std::shuffle(pool.begin(), pool.end(), rng);
        for (int i = 0; i < cap; ++i) rows[static_cast<std::size_t>(n) * cap + i] = pool[static_cast<std::size_t>(i)];
        for (int i = 0; i < cap; i += 9) logits[static_cast<std::size_t>(n) * cap + i] = 3.25F;
        logits[static_cast<std::size_t>(n) * cap + 5] = std::numeric_limits<float>::quiet_NaN();
    }
    DeviceBuffer dr = device_i32(rows), dl = to_device_f32(logits), dn = device_i32(counts), dids(4ULL * K * N);
    Tensor ids(dids.p, DType::I32, {K, N});
    ops::dspine2_topk_listed(Tensor(dr.p, DType::I32, {cap, N}), Tensor(dl.p, DType::FP32, {cap, N}),
                             Tensor(dn.p, DType::I32, {N}), K, ids, nullptr);
    cuda_synchronize();
    std::vector<int> ref;
    for (int n = 0; n < N; ++n) {
        const int count = counts[static_cast<std::size_t>(n)];
        std::vector<int> order(static_cast<std::size_t>(count));
        std::iota(order.begin(), order.end(), 0);
        const float* x = logits.data() + static_cast<std::size_t>(n) * cap;
        const int* r   = rows.data() + static_cast<std::size_t>(n) * cap;
        const auto value = [&](int i) { return std::isnan(x[i]) ? -INFINITY : x[i]; };
        std::sort(order.begin(), order.end(),
                  [&](int a, int b) { return value(a) > value(b) || (value(a) == value(b) && r[a] < r[b]); });
        for (int i = 0; i < K; ++i) ref.push_back(r[order[static_cast<std::size_t>(i < count ? i : 0)]]);
    }
    return check_exact("dspine2_topk_listed K=" + std::to_string(K) + " cap=" + std::to_string(cap),
                       from_device_i32(dids, ref.size()), ref);
}

int test_tail_input(int B, Format head_format, bool by_lane) {
    constexpr int step = 3;
    // The tokens' rows: the embedding a P12 table, the head one of `head_format`; or (by_lane) each lane's rows
    // gathered beforehand into BF16 tables of B rows.
    constexpr int V = 3000;
    const Table embed = make_table(V, Format::P12, 219), head = make_table(V, head_format, 220);
    std::vector<int> tokens(static_cast<std::size_t>(B));
    for (int b = 0; b < B; ++b) tokens[static_cast<std::size_t>(b)] = (b * 1237 + 11) % V;
    std::vector<float> e(static_cast<std::size_t>(H) * B), w(static_cast<std::size_t>(H) * B);
    for (int b = 0; b < B; ++b)
        for (int d = 0; d < H; ++d) {
            const std::size_t at = static_cast<std::size_t>(tokens[static_cast<std::size_t>(b)]) * H + d;
            e[static_cast<std::size_t>(b) * H + d] = static_cast<float>(bfr(embed.decoded[at]));
            w[static_cast<std::size_t>(b) * H + d] = static_cast<float>(bfr(head.decoded[at]));
        }
    const auto ein = uniform(static_cast<std::size_t>(H) * S * B, 213, -0.1F, 0.1F), u = uniform_f32(512ULL * S * B, 214, -1.0F, 1.0F);
    const auto n1 = uniform(H, 215, 0.5F, 1.5F), n2 = uniform(512, 216, 0.5F, 1.5F), n3 = uniform(H, 217, 0.5F, 1.5F), n4 = uniform(H, 218, 0.5F, 1.5F);
    DeviceBuffer de = to_device_bf16(e), dw = to_device_bf16(w), dein = to_device_bf16(ein), du = to_device_f32(u),
                 d1 = to_device_bf16(n1), d2 = to_device_bf16(n2), d3 = to_device_bf16(n3), d4 = to_device_bf16(n4),
                 dtok = device_i32(tokens), dinn(2560ULL * B * 2), dgu(3ULL * H * B * 2);
    dgu.fill(0);
    Tensor innov(dinn.p, DType::BF16, {2560, B}), gu(dgu.p, DType::BF16, {3 * H, B});
    ops::DSpine2TailRows rows{.embed = embed.rows, .head = head.rows};
    if (by_lane) {
        rows.embed = {.values = de.p, .format = Format::Bf16, .rows = B, .row_pad = H};
        rows.head  = {.values = dw.p, .format = Format::Bf16, .rows = B, .row_pad = H};
        rows.embed_by_lane = rows.head_by_lane = true;
    }
    ops::dspine2_tail_input(rows, Tensor(dtok.p, DType::I32, {B}), Tensor(dein.p, DType::BF16, {H, S * B}),
                            Tensor(du.p, DType::FP32, {512, S * B}), step, Tensor(d1.p, DType::BF16, {H}), Tensor(d2.p, DType::BF16, {512}),
                            Tensor(d3.p, DType::BF16, {H}), Tensor(d4.p, DType::BF16, {H}), 1e-6F, innov, gu, nullptr);
    cuda_synchronize();
    std::vector<double> iref, gref;
    const auto gu_all = from_device_bf16(dgu, 3ULL * H * B);
    std::vector<double> gu_got;
    for (int b = 0; b < B; ++b) {
        const std::size_t col = static_cast<std::size_t>(b) * S + step;
        std::vector<double> diff(H), sp(512), ev(H), wv(H);
        for (int d = 0; d < H; ++d) {
            diff[static_cast<std::size_t>(d)] = bfr(double(e[static_cast<std::size_t>(b) * H + d]) - ein[col * H + d]);
            ev[static_cast<std::size_t>(d)] = e[static_cast<std::size_t>(b) * H + d];
            wv[static_cast<std::size_t>(d)] = w[static_cast<std::size_t>(b) * H + d];
        }
        for (int d = 0; d < 512; ++d) sp[static_cast<std::size_t>(d)] = bfr(u[col * 512 + d]);
        for (double v : rms_norm(diff.data(), n1.data(), H, 1e-6)) iref.push_back(bfr(v));
        for (double v : rms_norm(sp.data(), n2.data(), 512, 1e-6)) iref.push_back(bfr(v));
        for (double v : rms_norm(ev.data(), n3.data(), H, 1e-6)) gref.push_back(bfr(v));
        for (double v : rms_norm(wv.data(), n4.data(), H, 1e-6)) gref.push_back(bfr(v));
        for (int r = H; r < 3 * H; ++r) gu_got.push_back(gu_all[static_cast<std::size_t>(b) * 3 * H + r]);
    }
    const std::string l = " head " + format_name(head_format) + (by_lane ? " by lane" : "");
    return check("dspine2_tail_input innov" + l, from_device_bf16(dinn, iref.size()), iref, kBf16Chain) +
           check("dspine2_tail_input gu_in" + l, gu_got, gref, kBf16);
}

int test_add_norm(int B, bool stepped) {
    const int step = stepped ? 2 : -1;
    const std::int64_t out_stride = 3LL * H;
    const auto x = uniform(static_cast<std::size_t>(H) * (stepped ? S : 1) * B, 221, -2.0F, 2.0F);
    const auto delta = uniform(static_cast<std::size_t>(H) * B, 222, -2.0F, 2.0F), norm = uniform(H, 223, 0.5F, 1.5F);
    DeviceBuffer dx = to_device_bf16(x), dd = to_device_bf16(delta), dn = to_device_bf16(norm), dm(static_cast<std::size_t>(H) * B * 2),
                 dout(static_cast<std::size_t>(out_stride) * B * 2);
    Tensor m(dm.p, DType::BF16, {H, B}), out(dout.p, DType::BF16, {static_cast<std::int32_t>(out_stride), B});
    ops::dspine2_add_norm(Tensor(dx.p, DType::BF16, {H, (stepped ? S : 1) * B}), step, Tensor(dd.p, DType::BF16, {H, B}),
                          Tensor(dn.p, DType::BF16, {H}), 1e-6F, m, out, out_stride, nullptr);
    cuda_synchronize();
    const auto out_all = from_device_bf16(dout, static_cast<std::size_t>(out_stride) * B);
    std::vector<double> mref, oref, ogot;
    for (int b = 0; b < B; ++b) {
        const std::size_t xc = stepped ? static_cast<std::size_t>(b) * S + step : static_cast<std::size_t>(b);
        std::vector<double> v(H);
        for (int d = 0; d < H; ++d) {
            v[static_cast<std::size_t>(d)] = bfr(double(x[xc * H + d]) + delta[static_cast<std::size_t>(b) * H + d]);
            mref.push_back(v[static_cast<std::size_t>(d)]);
            ogot.push_back(out_all[static_cast<std::size_t>(b) * out_stride + d]);
        }
        for (double y : rms_norm(v.data(), norm.data(), H, 1e-6)) oref.push_back(bfr(y));
    }
    const std::string l = stepped ? " stepped" : "";
    return check("dspine2_add_norm m" + l, from_device_bf16(dm, mref.size()), mref, kBf16) +
           check("dspine2_add_norm out" + l, ogot, oref, kBf16Chain);
}

int test_tail_attention(int B) {
    const auto qkv = [&](int step) { return uniform(3ULL * H * B, 231 + static_cast<std::uint32_t>(step), -1.0F, 1.0F); };
    DeviceBuffer dcache(2ULL * H * S * B * 4), dao(static_cast<std::size_t>(H) * B * 2);
    dcache.fill(0);
    Tensor cache(dcache.p, DType::FP32, {2, H, S, B}), ao(dao.p, DType::BF16, {H, B});
    std::vector<std::vector<float>> all;
    int failures = 0;
    for (int step = 0; step < S; ++step) {
        all.push_back(qkv(step));
        DeviceBuffer dq = to_device_bf16(all.back());
        ops::dspine2_tail_attention(Tensor(dq.p, DType::BF16, {3 * H, B}), step, cache, ao, nullptr);
        cuda_synchronize();
        std::vector<double> ref(static_cast<std::size_t>(H) * B);
        for (int b = 0; b < B; ++b)
            for (int h = 0; h < 16; ++h) {
                const auto at = [&](int s, int part, int e) { return double(all[static_cast<std::size_t>(s)][static_cast<std::size_t>(b) * 3 * H + part * H + h * 128 + e]); };
                if (step == 0) {
                    for (int e = 0; e < 128; ++e) ref[static_cast<std::size_t>(b) * H + h * 128 + e] = bfr(at(0, 2, e));
                    continue;
                }
                std::vector<double> sc(static_cast<std::size_t>(step + 1));
                double m = -1e300;
                for (int j = 0; j <= step; ++j) {
                    double dot = 0;
                    for (int e = 0; e < 128; ++e) dot += at(step, 0, e) * at(j, 1, e);
                    sc[static_cast<std::size_t>(j)] = dot / std::sqrt(128.0) - 0.25 * std::exp2(h / 15.0) * (step - j);
                    m = std::max(m, sc[static_cast<std::size_t>(j)]);
                }
                double sum = 0;
                for (double v : sc) sum += std::exp(v - m);
                for (int e = 0; e < 128; ++e) {
                    double o = 0;
                    for (int j = 0; j <= step; ++j) o += std::exp(sc[static_cast<std::size_t>(j)] - m) / sum * at(j, 2, e);
                    ref[static_cast<std::size_t>(b) * H + h * 128 + e] = bfr(o);
                }
            }
        failures += check("dspine2_tail_attention step " + std::to_string(step), from_device_bf16(dao, ref.size()), ref, kBf16);
    }
    return failures;
}

int test_pick(int B, bool sampled, int K = 64) {
    constexpr int step = 2, drafts_out = 5, C = ops::kDSpine2Candidates;
    std::vector<float> scores = uniform_f32(static_cast<std::size_t>(K) * B, 241, -5.0F, 5.0F);
    scores[3] = scores[9] = 7.0F; // a tie for lane 0's best: the lower rank first
    std::vector<int> cand(static_cast<std::size_t>(K) * S * B);
    for (std::size_t i = 0; i < cand.size(); ++i) cand[i] = static_cast<int>(1000 + i * 7);
    std::vector<ops::SamplingConfig> configs(static_cast<std::size_t>(B));
    for (int b = 0; b < B; ++b) {
        configs[static_cast<std::size_t>(b)].temperature = sampled ? 0.7F : 0.0F;
        configs[static_cast<std::size_t>(b)].top_k       = b == 1 ? 5 : 20;
        configs[static_cast<std::size_t>(b)].top_p       = b == 2 ? 0.8F : 1.0F;
        configs[static_cast<std::size_t>(b)].min_p       = b == 3 ? 0.05F : 0.0F;
        configs[static_cast<std::size_t>(b)].seed        = 1234 + b;
    }
    std::vector<int> frontiers(static_cast<std::size_t>(B));
    for (int b = 0; b < B; ++b) frontiers[static_cast<std::size_t>(b)] = 100 + b;
    DeviceBuffer ds = to_device_f32(scores), dc = device_i32(cand), dcfg = to_device(configs), dfr = device_i32(frontiers),
                 ddr(4ULL * drafts_out * B), doc(4ULL * C * drafts_out * B), dq(4ULL * C * drafts_out * B),
                 dconf(4ULL * drafts_out * B), dcur(4ULL * B), dlat(4ULL * C * drafts_out * B);
    Tensor drafts(ddr.p, DType::I32, {drafts_out, B}), oc(doc.p, DType::I32, {C, drafts_out, B}),
        q(dq.p, DType::FP32, {C, drafts_out, B}), conf(dconf.p, DType::FP32, {drafts_out, B}), cur(dcur.p, DType::I32, {B}),
        lat(dlat.p, DType::FP32, {C, drafts_out, B});
    ops::dspine2_pick(Tensor(ds.p, DType::FP32, {K, B}), Tensor(dc.p, DType::I32, {K, S * B}), step, drafts_out,
                      static_cast<const ops::SamplingConfig*>(dcfg.p), Tensor(dfr.p, DType::I32, {B}), drafts, oc, q, &conf, cur,
                      nullptr, &lat);
    cuda_synchronize();
    const auto got_c = from_device_i32(doc, static_cast<std::size_t>(C) * drafts_out * B);
    const auto got_q = from_device_f32(dq, static_cast<std::size_t>(C) * drafts_out * B);
    const auto got_l = from_device_f32(dlat, static_cast<std::size_t>(C) * drafts_out * B);
    const auto got_d = from_device_i32(ddr, static_cast<std::size_t>(drafts_out) * B);
    const auto got_f = from_device_f32(dconf, static_cast<std::size_t>(drafts_out) * B);
    const auto got_cur = from_device_i32(dcur, B);
    int failures = 0;
    std::vector<int> cref, cgot;
    std::vector<double> qref, qgot, lref, lgot, fref, fgot;
    for (int b = 0; b < B; ++b) {
        std::vector<int> order(K);
        std::iota(order.begin(), order.end(), 0);
        const float* sc = scores.data() + static_cast<std::size_t>(b) * K;
        std::stable_sort(order.begin(), order.end(), [&](int x, int y) { return sc[x] > sc[y] || (sc[x] == sc[y] && x < y); });
        const std::size_t row = static_cast<std::size_t>(b) * drafts_out + step;
        double law[C], wsum = 0, mx = sc[order[0]];
        for (int r = 0; r < C; ++r) {
            cref.push_back(cand[(static_cast<std::size_t>(b) * S + step) * K + order[static_cast<std::size_t>(r)]]);
            cgot.push_back(got_c[row * C + r]);
            lref.push_back(sc[order[static_cast<std::size_t>(r)]]);
            lgot.push_back(got_l[row * C + r]);
            wsum += std::exp(sc[order[static_cast<std::size_t>(r)]] - mx);
        }
        if (!sampled) {
            for (int r = 0; r < C; ++r) law[r] = r == 0 ? 1.0 : 0.0;
        } else {
            const ops::SamplingConfig& cfg = configs[static_cast<std::size_t>(b)];
            double p[C], total = 0, pmax = 0;
            for (int r = 0; r < C; ++r) total += std::exp((sc[order[static_cast<std::size_t>(r)]] - mx) / cfg.temperature);
            for (int r = 0; r < C; ++r) {
                p[r] = std::exp((sc[order[static_cast<std::size_t>(r)]] - mx) / cfg.temperature) / total;
                pmax = std::max(pmax, p[r]);
            }
            double kept_sum = 0, before = 0;
            bool keep[C];
            for (int r = 0; r < C; ++r) {
                keep[r] = r < std::min(cfg.top_k, C) && (cfg.top_p >= 1.0F || before <= cfg.top_p);
                if (cfg.min_p > 0.0F) keep[r] = keep[r] && p[r] >= cfg.min_p * pmax;
                keep[r] = keep[r] || r == 0;
                before += p[r];
                if (keep[r]) kept_sum += p[r];
            }
            for (int r = 0; r < C; ++r) law[r] = keep[r] ? p[r] / kept_sum : 0.0;
        }
        int drawn_rank = -1;
        for (int r = 0; r < C; ++r) {
            qref.push_back(law[r]);
            qgot.push_back(got_q[row * C + r]);
            if (got_c[row * C + r] == got_d[row]) drawn_rank = r;
        }
        // The draw: the best for greedy rows; a kept rank for sampled ones.
        if (drawn_rank < 0 || (!sampled && drawn_rank != 0) || (sampled && law[drawn_rank] <= 0.0) || got_cur[static_cast<std::size_t>(b)] != got_d[row]) {
            std::cerr << "dspine2_pick lane " << b << ": the draft is not a kept candidate\n";
            ++failures;
        }
        if (drawn_rank >= 0) {
            // A sampled row reports the draw's expected probability, whichever token it drew.
            double expected = 0;
            for (int r = 0; r < C; ++r) expected += law[r] * std::exp(sc[order[static_cast<std::size_t>(r)]] - mx) / wsum;
            fref.push_back(sampled ? expected : std::exp(sc[order[static_cast<std::size_t>(drawn_rank)]] - mx) / wsum);
            fgot.push_back(got_f[row]);
        }
    }
    const std::string l = sampled ? " sampled" : " greedy";
    return failures + check_exact("dspine2_pick candidates" + l, cgot, cref) +
           check("dspine2_pick lattice" + l, lgot, lref, kFp32) + check("dspine2_pick q" + l, qgot, qref, kFp32Loose) +
           check("dspine2_pick confidence" + l, fgot, fref, kFp32Loose);
}

} // namespace

INFERNIX_OP_TEST(dspine2) {
    if (cuda_unavailable()) {
        std::cout << "SKIP: CUDA device unavailable\n";
        return 77;
    }
    int failures = 0;
    try {
        failures += test_context();
        failures += test_norm_concat();
        failures += test_elementwise();
        failures += test_context_mix(1) + test_context_mix(3);
        failures += test_init_block(2);
        failures += test_conv(1) + test_conv(3);
        failures += test_qsa_prepare(2);
        failures += test_qsa_positions();
        for (KvCacheStorage storage : {KvCacheStorage::BFloat16, KvCacheStorage::Int8Group64, KvCacheStorage::Fp8E4M3Row256,
                                       KvCacheStorage::Nvfp4Group16, KvCacheStorage::Fp8KeyNvfp4Value}) {
            failures += test_qsa_attention(storage, 3);
        }
        failures += test_qsa_attention(KvCacheStorage::BFloat16, 8);
        failures += test_gdn_conv(2, true) + test_gdn_conv(2, false);
        failures += test_gdn_read(2, false, false) + test_gdn_read(2, true, false) + test_gdn_read(1, true, true);
        failures += test_clsm(2);
        for (const Format f : kFormats) failures += test_row_dots(f) + test_gather(f);
        failures += test_norm_senders(2);
        failures += test_bridge_clusters();
        failures += test_bridge_softmax();
        failures += test_bridge_embed(Format::Bf16, 1) + test_bridge_embed(Format::Q8, 2) + test_bridge_embed(Format::P12, 1);
        failures += test_spine(2, 0) + test_spine(2, 2);
        failures += test_bridge_write(2);
        failures += test_topk(64, 248077, 7) + test_topk(128, 131072, 3) + test_topk(64, 2000, 2) + test_topk(64, 64, 1);
        failures += test_topk_listed(64, 128, 7) + test_topk_listed(128, 128, 7) + test_topk_listed(128, 256, 3) +
                    test_topk_listed(64, 64, 2);
        for (const Format f : kFormats) failures += test_tail_input(3, f, false);
        failures += test_tail_input(2, Format::Q8, true);
        failures += test_add_norm(2, true) + test_add_norm(2, false);
        failures += test_tail_attention(2);
        failures += test_pick(4, false) + test_pick(4, true) + test_pick(2, true, 128) + test_pick(3, false, 128);
    } catch (const std::exception& error) {
        std::cerr << "dspine2 threw: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0) {
        std::cerr << "dspine2 failures=" << failures << '\n';
        return 1;
    }
    std::cout << "dspine2: PASS\n";
    return 0;
}
