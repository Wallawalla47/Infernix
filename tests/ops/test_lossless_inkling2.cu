// The lossless route's Inkling 2 operations (include/infernix/ops/lossless_inkling2.h) against
// lossless_inkling2_oracle.py's exact results: run as python lossless_inkling2_oracle.py <this executable>, which
// passes the case file (per case: op, dims, inputs, expected bits). Every output must match.
//
// The noise twin: first noise_scalar.cuh's forms and wide.cuh's sqrt_noise on 2^20 operand pairs against their exact
// values (each result the nearest value or its neighbour on the exact value's side, never another, and as many moved
// as their discarded fractions sum to, within 5 standard deviations; a product and a sum alike in either order). Then
// each case again with a seed (ops::lossless_set_noise; LosslessNoiseUnit::Inkling2, linear_planes' Linear, and this
// file's own unit for the sqrt case): every output within kNoiseSteps units in the last place of its exact result
// (each rounding of an operation's chain moves at most one), an attention probability, a mix's and a message gate's
// output within the bound their inputs give (probs_bounds, mix_bounds, gate_bounds: a unit of a logit, of a norm or of
// 1 - tanh(f) can move the result by many of its own), some outputs moved in every rounding operation, none in the
// quantizers and copies (and
// the router's ids counted, not bounded: a key one unit away may reorder near-equal keys), and with the noise confined
// to the other groups the exact bits.

#include "ops/op_family.h"
#include "core/arena.h"
#include "core/device.h"
#include "infernix/ops/lossless_inkling2.h"
#include "infernix/ops/lossless_linear.h"
#include "infernix/ops/lossless_ops.h"
#include "ops/lossless/noise_scalar.cuh"
#include "ops/lossless/wide.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace infernix;

// This file's copy of the noise twin's seed (its sqrt case's and the scalar forms'; defined at the end).
namespace infernix::ops::lossless {
void set_noise_seed_inkling2_test(unsigned long long seed, float scale);
} // namespace infernix::ops::lossless

namespace {

std::vector<std::uint32_t> read_u32(std::ifstream& in, std::size_t n) {
    std::vector<std::uint32_t> v(n);
    in.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * 4));
    return v;
}

DeviceBuffer upload16(const std::vector<std::uint32_t>& v, std::size_t at_least = 0) {
    std::vector<std::uint16_t> h(std::max(v.size(), at_least), 0);
    for (std::size_t i = 0; i < v.size(); ++i) { h[i] = static_cast<std::uint16_t>(v[i]); }
    DeviceBuffer d(std::max<std::size_t>(h.size() * 2, 4));
    if (!h.empty()) { d.copy_from_host(h.data(), h.size() * 2); }
    return d;
}

DeviceBuffer upload32(const std::vector<std::uint32_t>& v, std::size_t at_least = 0) {
    std::vector<std::uint32_t> h(std::max(v.size(), at_least), 0);
    std::copy(v.begin(), v.end(), h.begin());
    DeviceBuffer d(std::max<std::size_t>(h.size() * 4, 4));
    if (!h.empty()) { d.copy_from_host(h.data(), h.size() * 4); }
    return d;
}

std::vector<std::uint32_t> download16(const DeviceBuffer& d, std::size_t n) {
    std::vector<std::uint16_t> h(n);
    d.copy_to_host(h.data(), n * 2);
    return std::vector<std::uint32_t>(h.begin(), h.end());
}

std::vector<std::uint32_t> download32(const DeviceBuffer& d, std::size_t n) {
    std::vector<std::uint32_t> h(n);
    d.copy_to_host(h.data(), n * 4);
    return h;
}

// A [rows, columns] tensor over a buffer whose columns are `ld` elements apart.
Tensor strided(void* p, DType dtype, int rows, int columns, int ld) {
    Tensor t(p, dtype, {rows, columns});
    t.nb[1] = static_cast<std::int64_t>(ld) * static_cast<std::int64_t>(dtype_size(dtype));
    t.nb[2] = t.nb[1] * columns;
    t.nb[3] = t.nb[2];
    return t;
}

float bits_float(std::uint32_t b) {
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}

const char* kNames[] = {"rmsnorm", "mix",   "message_gate", "clip",         "conv",   "dynamic_conv",
                        "sigmoid_gate", "add", "probs",     "router",       "four_over_six", "mxfp8",
                        "swiglu",  "combine", "softcap", "sqrt_magnitude", "ring_load", "ring_store", "keys_load",
                        "keys_store", "linear_planes"};

// wide.cuh's sqrt_magnitude over ProductSum-sized magnitudes (the clips' norms): case i's 20 words, then its unit.
__global__ void sqrt_cases(const std::uint32_t* words, int n, std::uint32_t* out) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) { return; }
    std::uint32_t mag[ops::lossless::kProductSumWords];
    for (int w = 0; w < ops::lossless::kProductSumWords; ++w) { mag[w] = words[static_cast<std::size_t>(i) * 21 + w]; }
    const int unit = static_cast<int>(words[static_cast<std::size_t>(i) * 21 + 20]);
    out[i]         = __float_as_uint(ops::lossless::sqrt_magnitude(mag, unit));
}

// The noise twin's pass (see the top): a seed, the bound, and the operations that round nothing.
constexpr std::uint64_t kNoiseSeed = 0x5EEDULL;
constexpr long long kNoiseSteps    = 16; // a chain of at most eight roundings, two units each
// The quantizers and the copies round nothing.
bool exact_op(std::uint32_t op) { return op == 10 || op == 11 || (op >= 16 && op <= 19); }
// The mix, the message gate and the probabilities are bounded by their inputs (mix_bounds, gate_bounds, probs_bounds).
bool derived_bound(std::size_t op) { return op == 1 || op == 2 || op == 8; }

// ------------------------------------------------------------------------------------------ the scalar forms

// Per operand pair (x, y): x y, y x, x + y, y + x, x / y, 1 / y, bf16(x) (the low 16 bits), x / 3 (binary64) to
// binary32, sqrt(|x|).
constexpr int kScalarForms = 9;
const char* kScalarNames[kScalarForms] = {"mul", "mul (swapped)", "add", "add (swapped)", "div", "rcp", "bf16", "f32 of binary64",
                                          "sqrt"};

__global__ void scalar_noise_cases(const float* xs, const float* ys, int n, std::uint32_t* out) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) { return; }
    namespace l = ops::lossless;
    const float x = xs[i], y = ys[i], m = fabsf(x);
    std::uint32_t* o = out + static_cast<std::size_t>(i) * kScalarForms;
    o[0] = __float_as_uint(l::mul_n(x, y));
    o[1] = __float_as_uint(l::mul_n(y, x));
    o[2] = __float_as_uint(l::add_n(x, y));
    o[3] = __float_as_uint(l::add_n(y, x));
    o[4] = __float_as_uint(l::div_n(x, y));
    o[5] = __float_as_uint(l::rcp_n(y));
    o[6] = l::bf16_n(x);
    o[7] = __float_as_uint(l::f32_n(static_cast<double>(x) / 3.0));
    o[8] = __float_as_uint(l::sqrt_noise(__fsqrt_rn(m), sqrt(static_cast<double>(m))));
}

double bf16_bits_value(std::uint32_t b) { return static_cast<double>(bits_float(b << 16)); }
float f32_step(float r, int side) { return std::nextafter(r, side > 0 ? INFINITY : -INFINITY); }
std::uint32_t bf16_step(std::uint32_t b, int side) {
    const bool neg = (b & 0x8000U) != 0;
    const std::uint32_t mag = b & 0x7FFFU;
    if ((side > 0) != neg) { return b + 1U; }
    return mag == 0 ? (side > 0 ? 0x0001U : 0x8001U) : b - 1U;
}

// The forms' exact values against the nearest results r (without a seed) and the noisy ones: the residual
// (exact - r; its sign the side, its size over the gap to that side's neighbour the fraction).
int scalar_noise_checks() {
    constexpr int n = 1 << 20;
    std::mt19937_64 rng(0x1A2B3C4DULL);
    std::uniform_real_distribution<double> unit(1.0, 2.0);
    std::uniform_int_distribution<int> exponent(-20, 20), coin(0, 1), sixteenth(0, 15);
    std::vector<float> xs(n), ys(n);
    for (int i = 0; i < n; ++i) {
        xs[i] = static_cast<float>(std::ldexp(unit(rng), exponent(rng))) * (coin(rng) != 0 ? -1.0F : 1.0F);
        ys[i] = static_cast<float>(std::ldexp(unit(rng), exponent(rng))) * (coin(rng) != 0 ? -1.0F : 1.0F);
        if (sixteenth(rng) == 0) { ys[i] = std::ldexp(coin(rng) != 0 ? -1.0F : 1.0F, exponent(rng)); } // exact x y, x / y
    }
    DeviceBuffer dx(n * 4), dy(n * 4), dout(static_cast<std::size_t>(n) * kScalarForms * 4);
    dx.copy_from_host(xs.data(), n * 4);
    dy.copy_from_host(ys.data(), n * 4);
    const auto run = [&](std::uint64_t seed) {
        ops::lossless::set_noise_seed_inkling2_test(seed, 1.0F);
        scalar_noise_cases<<<(n + 255) / 256, 256>>>(static_cast<const float*>(dx.p), static_cast<const float*>(dy.p), n,
                                                     static_cast<std::uint32_t*>(dout.p));
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        return download32(dout, static_cast<std::size_t>(n) * kScalarForms);
    };
    const std::vector<std::uint32_t> nearest = run(0), noisy = run(kNoiseSeed);
    ops::lossless::set_noise_seed_inkling2_test(0, 1.0F);
    int failures = 0;
    for (int f = 0; f < kScalarForms; ++f) {
        std::size_t inexact = 0, moved = 0, wrong = 0, unmatched = 0;
        double expected = 0.0, variance = 0.0;
        for (int i = 0; i < n; ++i) {
            const std::size_t at = static_cast<std::size_t>(i) * kScalarForms + f;
            const double x = xs[i], y = ys[i];
            const std::uint32_t rb = nearest[at], nb = noisy[at];
            if (f == 1 || f == 3) { unmatched += nb != noisy[at - 1]; } // the same exact value, the same draw
            double residual = 0.0, gap = 0.0; // exact - r, and the neighbour's distance on its side
            std::uint32_t other = rb;
            if (f == 6) {
                residual = x - bf16_bits_value(rb);
                if (residual != 0.0) {
                    other = bf16_step(rb, residual > 0.0 ? 1 : -1);
                    gap   = std::fabs(bf16_bits_value(other) - bf16_bits_value(rb));
                }
            } else {
                const double r = bits_float(rb);
                if (f <= 1) {
                    residual = x * y - r; // x y exact in binary64, and within a unit of r: the difference exact
                } else if (f <= 3) {
                    const double hi = x + y, bb = hi - x, lo = (x - (hi - bb)) + (y - bb); // two_sum: x + y = hi + lo
                    residual = (hi - r) + lo;
                } else if (f == 4) {
                    residual = (x - r * y) / y; // x - r y exact (r y in 48 bits, within a unit of x)
                } else if (f == 5) {
                    residual = (1.0 - r * y) / y;
                } else if (f == 7) {
                    residual = x / 3.0 - r;
                } else {
                    const double m = std::fabs(x), square = r * r; // exact
                    residual = square == m ? 0.0 : std::sqrt(m) - r;
                    if (residual == 0.0 && square != m) { residual = (m > square ? 1.0 : -1.0) * 0x1p-80 * r; }
                }
                if (residual != 0.0) {
                    const float o = f32_step(bits_float(rb), residual > 0.0 ? 1 : -1);
                    std::memcpy(&other, &o, 4);
                    gap = std::fabs(static_cast<double>(o) - r);
                }
            }
            if (residual == 0.0) {
                wrong += nb != rb;
                continue;
            }
            ++inexact;
            const double fraction = std::fabs(residual) / gap;
            expected += fraction;
            variance += fraction * (1.0 - fraction);
            if (nb == other) {
                ++moved;
            } else if (nb != rb) {
                if (wrong < 3) { std::printf("noise %s [%d]: x %a y %a: got 0x%x, nearest 0x%x, other 0x%x\n", kScalarNames[f], i, x, y, nb, rb, other); }
                ++wrong;
            }
        }
        const double deviation = (static_cast<double>(moved) - expected) / std::sqrt(std::max(variance, 1.0));
        const bool ok = wrong == 0 && unmatched == 0 && std::fabs(deviation) <= 5.0;
        std::printf("noise %s: %zu of %zu inexact results moved, their fractions sum to %.1f (%+.2f sd)%s%s%s\n",
                    kScalarNames[f], moved, inexact, expected, deviation,
                    wrong != 0 ? (" (FAIL: " + std::to_string(wrong) + " not the nearest or the exact value's other neighbour)").c_str() : "",
                    unmatched != 0 ? (" (FAIL: " + std::to_string(unmatched) + " differ from the unswapped order)").c_str() : "",
                    std::fabs(deviation) > 5.0 ? " (FAIL: the rate)" : "");
        failures += ok ? 0 : 1;
    }
    return failures;
}

// -------------------------------------------------------------------------------- the derived bounds

// A first-order bound on how far the noise twin moves an output from the exact one: each rounding of the chain at most
// two units of its value from the exact chain's (the nearest value's half and the noise's step, with the difference
// its input carries, |RN(a) - RN(b)| <= |a - b| + 1 unit), propagated through the operation; then the output's units
// (a little below its magnitude), and two more.
constexpr double kUnitsPerRounding = 2.0;

// The binary32 unit in the last place at magnitude x (the subnormals' below 2^-126; 2^-149 at 0).
double f32_ulp(double x) {
    x = std::fabs(x);
    return x < 0x1p-126 ? 0x1p-149 : std::ldexp(1.0, std::ilogb(x) - 23);
}
long long f32_units(double error, double value) {
    return 2 + static_cast<long long>(std::ceil(error / f32_ulp(0.99 * std::fabs(value))));
}

// message_gate (case 2): out = (1 - tanh(f)) x + tanh(g) m, every operation rounded.
std::vector<long long> gate_bounds(const std::vector<std::vector<std::uint32_t>>& inputs, const std::vector<std::uint32_t>& expected) {
    std::vector<long long> bound(expected.size(), 0);
    const double u = kUnitsPerRounding;
    for (std::size_t i = 0; i < expected.size(); ++i) {
        const double f = std::tanh(static_cast<double>(bits_float(inputs[0][i])));
        const double g = std::tanh(static_cast<double>(bits_float(inputs[1][i])));
        const double x = bits_float(inputs[2][i]), m = bits_float(inputs[3][i]);
        const double a = 1.0 - f, pa = a * x, pg = g * m;
        const double da = u * f32_ulp(f) + u * f32_ulp(a);
        const double dp = std::fabs(x) * da + u * f32_ulp(pa), dq = std::fabs(m) * u * f32_ulp(g) + u * f32_ulp(pg);
        bound[i] = f32_units(dp + dq + u * f32_ulp(pa + pg), bits_float(expected[i]));
    }
    return bound;
}

// mix (case 1): per column t, n_j = x_j r_j (r_j = rsqrt(mean(x_j^2) + 1e-6)), l_j = (q . n_j) H^-1/2, p = softmax(l),
// out = sum_j p_j n_j; a norm's relative error 5 roundings' (the squares, the mean, + eps, half of those through the
// root, its own), n's one more.
std::vector<long long> mix_bounds(const std::vector<std::uint32_t>& d, const std::vector<std::vector<std::uint32_t>>& inputs,
                                  const std::vector<std::uint32_t>& expected) {
    const int H = static_cast<int>(d[0]), T = static_cast<int>(d[1]), S = static_cast<int>(d[2]), Q = static_cast<int>(d[3]);
    const double u = kUnitsPerRounding, e = 0x1p-23, scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(H)));
    const double rel_n = u * e * (0.5 * 3.0 + 1.0) + u * e; // r's (the mean's three roundings halved, its own), then n's
    std::vector<long long> bound(expected.size(), 0);
    std::vector<double> n(static_cast<std::size_t>(S) * H);
    for (int t = 0; t < T; ++t) {
        for (int j = 0; j < S; ++j) {
            const bool fp32 = d[4 + j] != 0;
            double squares = 0.0;
            for (int i = 0; i < H; ++i) {
                const std::uint32_t b = inputs[j][static_cast<std::size_t>(t) * H + i];
                const double x = fp32 ? bits_float(b) : bf16_bits_value(b);
                n[static_cast<std::size_t>(j) * H + i] = x;
                squares += x * x;
            }
            const double r = 1.0 / std::sqrt(squares / H + 1e-6);
            for (int i = 0; i < H; ++i) { n[static_cast<std::size_t>(j) * H + i] *= r; }
        }
        for (int k = 0; k < Q; ++k) {
            double l[8], dl[8], pr[8], top = -INFINITY;
            for (int j = 0; j < S; ++j) {
                double dot = 0.0, magnitude = 0.0;
                for (int i = 0; i < H; ++i) {
                    const double term = bits_float(inputs[S][static_cast<std::size_t>(k) * H + i]) * n[static_cast<std::size_t>(j) * H + i];
                    dot += term;
                    magnitude += std::fabs(term);
                }
                l[j]  = dot * scale;
                dl[j] = scale * (rel_n * magnitude + u * f32_ulp(dot)) + u * f32_ulp(l[j]);
                top   = std::max(top, l[j]);
            }
            double total = 0.0, spread = 0.0;
            for (int j = 0; j < S; ++j) { total += pr[j] = std::exp(l[j] - top); }
            for (int j = 0; j < S; ++j) {
                pr[j] /= total;
                spread += pr[j] * dl[j];
            }
            for (int i = 0; i < H; ++i) {
                double out = 0.0, error = 0.0;
                for (int j = 0; j < S; ++j) {
                    const double nj = n[static_cast<std::size_t>(j) * H + i];
                    const double dp = pr[j] * (dl[j] + spread) * 1.01 + u * f32_ulp(pr[j]);
                    out += pr[j] * nj;
                    error += dp * std::fabs(nj) + pr[j] * rel_n * std::fabs(nj);
                }
                const std::size_t at = (static_cast<std::size_t>(k) * T + t) * H + i;
                bound[at] = f32_units(error + u * f32_ulp(out), bits_float(expected[at]));
            }
        }
    }
    return bound;
}

// ------------------------------------------------------------------------------- the probabilities' bound

// The BF16 unit in the last place at magnitude x (0 at 0; the subnormals' below 2^-126).
double bf16_ulp(double x) {
    x = std::fabs(x);
    if (x == 0.0) { return 0.0; }
    return x < 0x1p-126 ? 0x1p-133 : std::ldexp(1.0, std::ilogb(x) - 7);
}

// Each attention probability's bound (case 8) in BF16 units of its exact value. The twin moves logit j by at most
// delta_j: a unit of each of its BF16 roundings (the scaled score's; the relative bias's and their sum's within the
// extent; the bias's products are exact), taken a little above their magnitude. ln p_j then moves by at most
// delta_j + L, L = ln(1 + sum_k p_k (e^delta_k - 1)) the normalizer's (the sink unmoved), and the quotient's binary32
// and BF16 roundings add a unit each. Off the visible keys (zeros, and the scores past `keys` as they were): 0.
std::vector<long long> probs_bounds(const std::vector<std::uint32_t>& d, const std::vector<std::vector<std::uint32_t>>& inputs,
                                    const std::vector<std::uint32_t>& expected) {
    const int keys = static_cast<int>(d[0]), ld = static_cast<int>(d[1]), T = static_cast<int>(d[2]);
    const int begin = static_cast<int>(d[3]), window = static_cast<int>(d[4]), head = static_cast<int>(d[5]);
    const int heads = static_cast<int>(d[6]), rel = static_cast<int>(d[7]), extent = static_cast<int>(d[8]);
    const int count = static_cast<int>(d[10]);
    const double scale = bits_float(d[9]);
    std::vector<long long> bound(expected.size(), 0);
    for (int column = 0; column < T * count; ++column) {
        const int t = column % T, h = head + column / T, P = begin + t;
        const int lo = window > 0 ? std::max(0, P - window + 1) : 0, hi = std::min(P, keys - 1);
        if (hi < lo) { continue; }
        std::vector<double> delta(static_cast<std::size_t>(hi - lo + 1));
        double normalizer = 0.0;
        for (int j = lo; j <= hi; ++j) {
            const std::size_t at = static_cast<std::size_t>(column) * ld + j;
            const double product = bf16_bits_value(inputs[0][at]) * scale;
            double dj = bf16_ulp(1.02 * product);
            if (P - j < extent) {
                double bias = 0.0;
                for (int c = 0; c < rel; ++c) {
                    bias += bf16_bits_value(inputs[1][static_cast<std::size_t>(t * heads + h) * rel + c]) *
                            bf16_bits_value(inputs[2][static_cast<std::size_t>(c) * extent + (P - j)]);
                }
                dj += bf16_ulp(1.02 * bias) + bf16_ulp(1.02 * (std::fabs(product) + std::fabs(bias)));
            }
            delta[static_cast<std::size_t>(j - lo)] = dj;
            normalizer += bf16_bits_value(expected[at]) * (1.0 + 0x1p-7) * std::expm1(dj);
        }
        const double L = std::log1p(normalizer);
        for (int j = lo; j <= hi; ++j) {
            const std::size_t at = static_cast<std::size_t>(column) * ld + j;
            const double g = delta[static_cast<std::size_t>(j - lo)] + L;
            const double pj = bf16_bits_value(expected[at]) * (1.0 + 0x1p-7) + 0x1p-134;
            bound[at] = 3 + static_cast<long long>(std::ceil(pj * std::expm1(g) / std::max(bf16_ulp(pj * std::exp(-g)), 0x1p-133)));
        }
    }
    return bound;
}

// An output's position in its format's order (sign-magnitude, `bits` wide), and whether it is a NaN.
long long ordered(std::uint32_t b, int bits) {
    const std::uint32_t sign = bits == 16 ? 0x8000U : 0x80000000U;
    const long long mag      = static_cast<long long>(b & (sign - 1U));
    return (b & sign) != 0 ? -mag : mag;
}
bool is_nan(std::uint32_t b, int bits) {
    return bits == 16 ? ((b & 0x7F80U) == 0x7F80U && (b & 0x7FU) != 0) : ((b & 0x7F800000U) == 0x7F800000U && (b & 0x7FFFFFU) != 0);
}

struct NoiseTally {
    std::size_t outputs = 0, moved = 0, ids_moved = 0, beyond = 0, elsewhere = 0;
    long long worst = 0;
    double closest = 0.0; // the largest share of its bound an output's distance reached
};

} // namespace

INFERNIX_OP_TEST(lossless_inkling2) {
    if (argc != 2) {
        std::cerr << "usage: test_lossless_inkling2 <cases.bin> (run through lossless_inkling2_oracle.py)\n";
        return 2;
    }
    std::ifstream in(argv[1], std::ios::binary);
    int failures = 0;
    NoiseTally tallies[sizeof(kNames) / sizeof(kNames[0])];
    failures += scalar_noise_checks();
    while (in.peek() != std::char_traits<char>::eof()) {
        const auto head = read_u32(in, 2);
        const std::uint32_t op = head[0];
        const auto d = read_u32(in, head[1]);
        const auto ninputs = read_u32(in, 1)[0];
        const auto sizes = read_u32(in, ninputs);
        const auto nexpected = read_u32(in, 1)[0];
        std::vector<std::vector<std::uint32_t>> inputs;
        for (const auto s : sizes) { inputs.push_back(read_u32(in, s)); }
        const auto expected = read_u32(in, nexpected);
        if (!in || op >= sizeof(kNames) / sizeof(kNames[0])) {
            std::cerr << "FAIL could not read the cases\n";
            return 1;
        }
        const auto I = [&](int i) { return static_cast<int>(d[i]); };
        // The softmaxes (mix, probs) run twice: their binary64 route, and every element through the double-double
        // fallback (lossless_inkling2_force_exact_fallback), each against the same exact results.
        const auto run_case = [&]() -> std::vector<std::uint32_t> {
        std::vector<std::uint32_t> got;
        switch (op) {
        case 0: { // rmsnorm: width, rows, x_fp32, weighted, out_fp32, out_ld
            const int width = I(0), rows = I(1), ld = I(5);
            const bool x32 = d[2] != 0, weighted = d[3] != 0, o32 = d[4] != 0;
            DeviceBuffer x = x32 ? upload32(inputs[0]) : upload16(inputs[0]);
            DeviceBuffer w = upload16(inputs[1]);
            DeviceBuffer out(static_cast<std::size_t>(ld) * rows * (o32 ? 4 : 2));
            Tensor tx(x.p, x32 ? DType::FP32 : DType::BF16, {width, rows}), tw(w.p, DType::BF16, {width});
            Tensor to = strided(out.p, o32 ? DType::FP32 : DType::BF16, width, rows, ld);
            ops::lossless_inkling2_rmsnorm(tx, weighted ? &tw : nullptr, 1e-6F, to, nullptr);
            CUDA_CHECK(cudaDeviceSynchronize());
            const auto all = o32 ? download32(out, static_cast<std::size_t>(ld) * rows)
                                 : download16(out, static_cast<std::size_t>(ld) * rows);
            for (int r = 0; r < rows; ++r) {
                got.insert(got.end(), all.begin() + static_cast<std::ptrdiff_t>(r) * ld,
                           all.begin() + static_cast<std::ptrdiff_t>(r) * ld + width);
            }
            break;
        }
        case 1: { // mix: H, T, sources, queries, kinds...
            const int H = I(0), T = I(1), S = I(2), Q = I(3);
            std::vector<DeviceBuffer> src;
            std::vector<Tensor> ts;
            for (int j = 0; j < S; ++j) {
                const bool fp32 = d[4 + j] != 0;
                src.push_back(fp32 ? upload32(inputs[j]) : upload16(inputs[j]));
                ts.emplace_back(src.back().p, fp32 ? DType::FP32 : DType::BF16, std::initializer_list<std::int32_t>{H, T});
            }
            DeviceBuffer q = upload32(inputs[S]);
            std::vector<DeviceBuffer> outs;
            std::vector<Tensor> to;
            for (int k = 0; k < Q; ++k) {
                outs.emplace_back(static_cast<std::size_t>(H) * T * 4);
                to.emplace_back(outs.back().p, DType::FP32, std::initializer_list<std::int32_t>{H, T});
            }
            std::vector<const Tensor*> sp;
            for (auto& t : ts) { sp.push_back(&t); }
            std::vector<Tensor*> op_out;
            for (auto& t : to) { op_out.push_back(&t); }
            Tensor tq(q.p, DType::FP32, {H, Q});
            ops::lossless_inkling2_mix(sp, tq, op_out, nullptr);
            CUDA_CHECK(cudaDeviceSynchronize());
            for (int k = 0; k < Q; ++k) {
                const auto v = download32(outs[k], static_cast<std::size_t>(H) * T);
                got.insert(got.end(), v.begin(), v.end());
            }
            break;
        }
        case 2: { // message gate: n
            const int n = I(0);
            DeviceBuffer f = upload32(inputs[0]), g = upload32(inputs[1]), x = upload32(inputs[2]), m = upload32(inputs[3]);
            DeviceBuffer out(static_cast<std::size_t>(n) * 4);
            Tensor tf(f.p, DType::FP32, {n}), tg(g.p, DType::FP32, {n}), tx(x.p, DType::FP32, {n}), tm(m.p, DType::FP32, {n}),
                to(out.p, DType::FP32, {n});
            ops::lossless_inkling2_message_gate(tf, tg, tx, tm, to, nullptr);
            CUDA_CHECK(cudaDeviceSynchronize());
            got = download32(out, n);
            break;
        }
        case 3: { // clip: D, heads, T, scaled, logscale, threshold, alpha, floor
            const int D = I(0), heads = I(1), T = I(2);
            const bool scaled = d[3] != 0, logscale = d[4] != 0;
            DeviceBuffer x = upload16(inputs[0]), s = upload16(inputs[1]), p = upload32(inputs[2]);
            DeviceBuffer out(static_cast<std::size_t>(D) * heads * T * 2);
            Tensor tx(x.p, DType::BF16, {D * heads, T}), ts(s.p, DType::BF16, {D, heads}), tp(p.p, DType::I32, {T}),
                to(out.p, DType::BF16, {D * heads, T});
            ops::LosslessLogScale ls;
            if (logscale) {
                ls.positions = &tp;
                ls.alpha     = bits_float(d[6]);
                ls.floor     = static_cast<float>(d[7]);
            }
            ops::lossless_inkling2_clip(tx, scaled ? &ts : nullptr, heads, bits_float(d[5]), ls, to, nullptr);
            CUDA_CHECK(cudaDeviceSynchronize());
            got = download16(out, static_cast<std::size_t>(D) * heads * T);
            break;
        }
        case 4: { // conv: C, T, k
            const int C = I(0), T = I(1), k = I(2);
            DeviceBuffer x = upload16(inputs[0]), w = upload16(inputs[1]), out(static_cast<std::size_t>(C) * T * 2);
            Tensor tx(x.p, DType::BF16, {C, T}), tw(w.p, DType::BF16, {C, k}), to(out.p, DType::BF16, {C, T});
            ops::lossless_inkling2_conv(tx, tw, to, nullptr);
            CUDA_CHECK(cudaDeviceSynchronize());
            got = download16(out, static_cast<std::size_t>(C) * T);
            break;
        }
        case 5: { // dynamic conv: C, heads, T, k
            const int C = I(0), heads = I(1), T = I(2), k = I(3);
            DeviceBuffer x = upload16(inputs[0]), dyn = upload16(inputs[1]), w = upload16(inputs[2]);
            DeviceBuffer out(static_cast<std::size_t>(C) * T * 2);
            Tensor tx(x.p, DType::BF16, {C, T}), td(dyn.p, DType::BF16, {heads * k, T}), tw(w.p, DType::BF16, {C, k}),
                to(out.p, DType::BF16, {C, T});
            ops::lossless_inkling2_dynamic_conv(tx, td, tw, heads, to, nullptr);
            CUDA_CHECK(cudaDeviceSynchronize());
            got = download16(out, static_cast<std::size_t>(C) * T);
            break;
        }
        case 6: { // sigmoid gate: n
            const int n = I(0);
            DeviceBuffer o = upload16(inputs[0]), g = upload16(inputs[1]), out(static_cast<std::size_t>(n) * 2);
            Tensor to_(o.p, DType::BF16, {n, 1}), tg(g.p, DType::BF16, {n, 1}), tout(out.p, DType::BF16, {n, 1});
            ops::lossless_inkling2_sigmoid_gate(to_, tg, tout, nullptr);
            CUDA_CHECK(cudaDeviceSynchronize());
            got = download16(out, n);
            break;
        }
        case 7: { // add: n, a32, b32, o32, via
            const int n = I(0);
            const bool a32 = d[1] != 0, b32 = d[2] != 0, o32 = d[3] != 0, via = d[4] != 0;
            DeviceBuffer a = a32 ? upload32(inputs[0]) : upload16(inputs[0]);
            DeviceBuffer b = b32 ? upload32(inputs[1]) : upload16(inputs[1]);
            DeviceBuffer out(static_cast<std::size_t>(n) * (o32 ? 4 : 2));
            Tensor ta(a.p, a32 ? DType::FP32 : DType::BF16, {n}), tb(b.p, b32 ? DType::FP32 : DType::BF16, {n}),
                to(out.p, o32 ? DType::FP32 : DType::BF16, {n});
            ops::lossless_inkling2_add(ta, tb, to, nullptr, via);
            CUDA_CHECK(cudaDeviceSynchronize());
            got = o32 ? download32(out, n) : download16(out, n);
            break;
        }
        case 8: { // probs: keys, ld, T, begin, window, head, heads, rel, extent, scale, heads in the call
            const int keys = I(0), ld = I(1), T = I(2), heads = I(6), rel = I(7), extent = I(8), count = I(10);
            DeviceBuffer s = upload16(inputs[0]), r = upload16(inputs[1]), tab = upload16(inputs[2]), sk = upload16(inputs[3]);
            Tensor ts(s.p, DType::BF16, {ld, T * count}), tr(r.p, DType::BF16, {rel * heads, T}),
                tt(tab.p, DType::BF16, {rel, extent}), tk(sk.p, DType::BF16, {heads, T});
            ops::LosslessInkling2Probs a;
            a.scores      = &ts;
            a.ld          = ld;
            a.keys        = keys;
            a.query_begin = I(3);
            a.window      = I(4);
            a.head        = I(5);
            a.head_count  = count;
            a.heads       = heads;
            a.relative    = &tr;
            a.table       = &tt;
            a.sinks       = &tk;
            a.scale       = bits_float(d[9]);
            ops::lossless_inkling2_attention_probs(a, nullptr);
            CUDA_CHECK(cudaDeviceSynchronize());
            got = download16(s, static_cast<std::size_t>(ld) * T * count);
            break;
        }
        case 9: { // router: E, k, T, scaling
            const int E = I(0), k = I(1), T = I(2);
            DeviceBuffer l = upload32(inputs[0]), b = upload32(inputs[1]);
            DeviceBuffer w(static_cast<std::size_t>(k) * T * 4), id(static_cast<std::size_t>(k) * T * 4);
            Tensor tl(l.p, DType::FP32, {E, T}), tb(b.p, DType::FP32, {E}), tw(w.p, DType::FP32, {k, T}), ti(id.p, DType::I32, {k, T});
            ops::lossless_inkling2_router(tl, tb, k, bits_float(d[3]), tw, ti, nullptr);
            CUDA_CHECK(cudaDeviceSynchronize());
            got = download32(w, static_cast<std::size_t>(k) * T);
            const auto ids = download32(id, static_cast<std::size_t>(k) * T);
            got.insert(got.end(), ids.begin(), ids.end());
            break;
        }
        case 10:
        case 11: { // quantizers: K, T, columns
            const int K = I(0), T = I(1), C = I(2);
            DeviceBuffer x = upload16(inputs[0]), cols = upload32(inputs[1]);
            DeviceBuffer out(static_cast<std::size_t>(K) * C * 2), outer(static_cast<std::size_t>(C) * 4);
            Tensor tx(x.p, DType::BF16, {K, T}), to(out.p, DType::BF16, {K, C}), tou(outer.p, DType::FP32, {C});
            if (op == 10) {
                ops::lossless_inkling2_quantize_four_over_six(tx, static_cast<const std::int32_t*>(cols.p), C, to, tou, nullptr);
            } else {
                ops::lossless_inkling2_quantize_mxfp8(tx, static_cast<const std::int32_t*>(cols.p), C, to, nullptr);
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            got = download16(out, static_cast<std::size_t>(K) * C);
            if (op == 10) {
                const auto o = download32(outer, C);
                got.insert(got.end(), o.begin(), o.end());
            }
            break;
        }
        case 12: { // swiglu: I, C, gate cap, up cap
            const int In = I(0), C = I(1);
            DeviceBuffer gu = upload16(inputs[0]), g = upload32(inputs[1]), out(static_cast<std::size_t>(In) * C * 2);
            Tensor tgu(gu.p, DType::BF16, {2 * In, C}), tg(g.p, DType::FP32, {C}), to(out.p, DType::BF16, {In, C});
            ops::lossless_inkling2_swiglu(tgu, tg, bits_float(d[2]), bits_float(d[3]), to, nullptr);
            CUDA_CHECK(cudaDeviceSynchronize());
            got = download16(out, static_cast<std::size_t>(In) * C);
            break;
        }
        case 13: { // combine: H, T, k, entries
            const int H = I(0), T = I(1), k = I(2), entries = I(3);
            DeviceBuffer y = upload16(inputs[0]), sc = upload32(inputs[1]), out(static_cast<std::size_t>(H) * T * 2);
            Tensor ty(y.p, DType::BF16, {H, entries}), ts(sc.p, DType::I32, {T * k}), to(out.p, DType::BF16, {H, T});
            ops::lossless_inkling2_combine(ty, ts, k, to, nullptr);
            CUDA_CHECK(cudaDeviceSynchronize());
            got = download16(out, static_cast<std::size_t>(H) * T);
            break;
        }
        case 14: { // softcap: n, cap
            const int n = I(0);
            DeviceBuffer x = upload32(inputs[0]), out(static_cast<std::size_t>(n) * 4);
            Tensor tx(x.p, DType::FP32, {n}), to(out.p, DType::FP32, {n});
            ops::lossless_inkling2_softcap(tx, bits_float(d[1]), to, nullptr);
            CUDA_CHECK(cudaDeviceSynchronize());
            got = download32(out, n);
            break;
        }
        case 15: { // sqrt_magnitude: per case 20 magnitude words and the unit (two's complement)
            const int n = I(0);
            DeviceBuffer w = upload32(inputs[0]), out(static_cast<std::size_t>(n) * 4);
            sqrt_cases<<<(n + 127) / 128, 128>>>(static_cast<const std::uint32_t*>(w.p), n, static_cast<std::uint32_t*>(out.p));
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
            got = download32(out, n);
            break;
        }
        case 16: { // ring_load: rows, C, first, count, columns, ld (the whole destination compared)
            const int rows = I(0), C = I(1), columns = I(4), ld = I(5);
            DeviceBuffer ring = upload16(inputs[0]), out = upload16(inputs[1]);
            Tensor to = strided(out.p, DType::BF16, C, columns, ld);
            ops::lossless_inkling2_ring_load(static_cast<const std::uint16_t*>(ring.p), rows, I(2), I(3), to, nullptr);
            CUDA_CHECK(cudaDeviceSynchronize());
            got = download16(out, static_cast<std::size_t>(ld) * columns);
            break;
        }
        case 17: { // ring_store: rows, C, first, T, ld
            const int rows = I(0), C = I(1), T = I(3), ld = I(4);
            DeviceBuffer x = upload16(inputs[0]), ring = upload16(inputs[1]);
            const Tensor tx = strided(x.p, DType::BF16, C, T, ld);
            ops::lossless_inkling2_ring_store(tx, I(2), static_cast<std::uint16_t*>(ring.p), rows, nullptr);
            CUDA_CHECK(cudaDeviceSynchronize());
            got = download16(ring, static_cast<std::size_t>(rows) * C);
            break;
        }
        case 18: { // keys_load: heads, ring pages (0: a pool), pages, first, count, stride
            const int heads = I(0), ring_pages = I(1), stride = I(5);
            DeviceBuffer k = upload16(inputs[0]), v = upload16(inputs[1]), table = upload32(inputs[2]);
            DeviceBuffer kh = upload16(inputs[3]), vt = upload16(inputs[4]);
            ops::LosslessInkling2Keys s;
            s.k          = static_cast<std::uint16_t*>(k.p);
            s.v          = static_cast<std::uint16_t*>(v.p);
            s.table      = ring_pages != 0 ? nullptr : static_cast<const std::int32_t*>(table.p);
            s.ring_pages = ring_pages;
            s.heads      = heads;
            s.dim        = 128;
            Tensor tk(kh.p, DType::BF16, {128, stride, heads}), tv(vt.p, DType::BF16, {stride, 128, heads});
            ops::lossless_inkling2_keys_load(s, I(3), I(4), stride, tk, tv, nullptr);
            CUDA_CHECK(cudaDeviceSynchronize());
            const std::size_t n = static_cast<std::size_t>(heads) * 128 * stride;
            got = download16(kh, n);
            const auto values = download16(vt, n);
            got.insert(got.end(), values.begin(), values.end());
            break;
        }
        case 19: { // keys_store: heads, ring pages (0: a pool), pages, first, T, ld
            const int heads = I(0), ring_pages = I(1), pages = I(2), T = I(4), ld = I(5);
            DeviceBuffer xk = upload16(inputs[0]), xv = upload16(inputs[1]), table = upload32(inputs[2]);
            DeviceBuffer k = upload16(inputs[3]), v = upload16(inputs[4]);
            ops::LosslessInkling2Keys s;
            s.k          = static_cast<std::uint16_t*>(k.p);
            s.v          = static_cast<std::uint16_t*>(v.p);
            s.table      = ring_pages != 0 ? nullptr : static_cast<const std::int32_t*>(table.p);
            s.ring_pages = ring_pages;
            s.heads      = heads;
            s.dim        = 128;
            const Tensor tk = strided(xk.p, DType::BF16, heads * 128, T, ld), tv = strided(xv.p, DType::BF16, heads * 128, T, ld);
            ops::lossless_inkling2_keys_store(tk, tv, I(3), s, nullptr);
            CUDA_CHECK(cudaDeviceSynchronize());
            const std::size_t n = static_cast<std::size_t>(ring_pages != 0 ? ring_pages : pages) * heads * 64 * 128;
            got = download16(k, n);
            const auto values = download16(v, n);
            got.insert(got.end(), values.begin(), values.end());
            break;
        }
        case 20: { // lossless_linear_planes: K, rows, stride, planes, plane columns, FP32 out, out rows (the whole out compared)
            const int K = I(0), rows = I(1), stride = I(2), planes = I(3), plane_columns = I(4), out_rows = I(6);
            const bool fp32 = d[5] != 0;
            DeviceBuffer x = upload16(inputs[0]), w = upload16(inputs[1]), tile_planes = upload32(inputs[2]);
            DeviceBuffer out = fp32 ? upload32(inputs[3]) : upload16(inputs[3]);
            const int columns = planes * plane_columns;
            Tensor tx(x.p, DType::BF16, {K, columns}), tp(tile_planes.p, DType::I32, {planes});
            Tensor to(out.p, fp32 ? DType::FP32 : DType::BF16, {out_rows, columns});
            Weight weight{};
            weight.qtype    = QType::BF16;
            weight.layout   = QuantLayout::Contiguous;
            weight.ndim     = 2;
            weight.n        = planes * stride;
            weight.k        = K;
            weight.shape[0] = weight.padded_shape[0] = weight.n;
            weight.shape[1] = weight.padded_shape[1] = K;
            weight.qdata    = w.p;
            weight.payload  = w.p;
            WorkspaceArena arena(ops::lossless_linear_planes_workspace_bytes(weight, planes, stride, plane_columns, rows) + 4096);
            ops::lossless_linear_planes(tx, weight, tp, stride, plane_columns, rows, to, arena, nullptr);
            CUDA_CHECK(cudaDeviceSynchronize());
            const std::size_t n = static_cast<std::size_t>(out_rows) * columns;
            got = fp32 ? download32(out, n) : download16(out, n);
            break;
        }
        default: break; // the op was checked against kNames on reading
        }
        return got;
        };
        const int passes = op == 1 || op == 8 ? 2 : 1;
        for (int pass = 0; pass < passes; ++pass) {
        ops::lossless_inkling2_force_exact_fallback(pass == 1);
        const std::vector<std::uint32_t> got = run_case();
        const bool undecided = ops::lossless_inkling2_take_undecided();
        std::size_t wrong = 0;
        for (std::size_t i = 0; i < expected.size(); ++i) {
            if (i >= got.size() || got[i] != expected[i]) {
                if (wrong < 5) {
                    std::printf("%s [%zu]: got 0x%x want 0x%x\n", kNames[op], i, i < got.size() ? got[i] : 0U, expected[i]);
                }
                ++wrong;
            }
        }
        std::printf("%s%s (dims", kNames[op], pass == 1 ? " (double-double fallback)" : "");
        for (const auto v : d) { std::printf(" %u", v); }
        std::printf("): %zu of %zu outputs correctly rounded%s\n", expected.size() - wrong, expected.size(),
                    undecided ? ", an element left undecided" : "");
        failures += wrong != 0 || undecided;
        }
        ops::lossless_inkling2_force_exact_fallback(false);
        // The noise twin, then the noise in the other groups only.
        ops::lossless_set_noise(kNoiseSeed, ops::kAllLosslessNoiseUnits, 1.0F);
        ops::lossless::set_noise_seed_inkling2_test(kNoiseSeed, 1.0F);
        const std::vector<std::uint32_t> noisy = run_case();
        ops::lossless::set_noise_seed_inkling2_test(0, 1.0F);
        ops::lossless_set_noise(kNoiseSeed,
                                ops::kAllLosslessNoiseUnits & ~(static_cast<std::uint32_t>(ops::LosslessNoiseUnit::Inkling2) |
                                                                static_cast<std::uint32_t>(ops::LosslessNoiseUnit::Linear)),
                                1.0F);
        const std::vector<std::uint32_t> elsewhere = run_case();
        ops::lossless_set_noise_seed(0);
        (void)ops::lossless_inkling2_take_undecided();
        NoiseTally& tally         = tallies[op];
        const std::vector<long long> limits = op == 8   ? probs_bounds(d, inputs, expected)
                                              : op == 1 ? mix_bounds(d, inputs, expected)
                                              : op == 2 ? gate_bounds(inputs, expected)
                                                        : std::vector<long long>{};
        const std::size_t floats  = op == 9 ? expected.size() / 2 : expected.size(); // the router's ids follow its weights
        int bits                  = 16;
        for (std::size_t i = 0; i < floats; ++i) { bits = expected[i] > 0xFFFFU ? 32 : bits; }
        for (std::size_t i = 0; i < expected.size(); ++i) {
            ++tally.outputs;
            const std::uint32_t want = expected[i];
            if (i >= elsewhere.size() || elsewhere[i] != want) { ++tally.elsewhere; }
            if (i >= noisy.size()) {
                ++tally.beyond;
                continue;
            }
            const std::uint32_t was = noisy[i];
            if (was == want || (i < floats && is_nan(was, bits) && is_nan(want, bits))) { continue; }
            ++tally.moved;
            if (i >= floats) {
                ++tally.ids_moved;
                continue;
            }
            // The binary32 derived bounds are on the value (an output near 0 may change sign): its distance in units
            // a little below the exact output's magnitude, as f32_units counts the bound.
            const long long steps = is_nan(was, bits) || is_nan(want, bits) ? kNoiseSteps + 1
                                    : (op == 1 || op == 2)
                                        ? static_cast<long long>(std::ceil(std::fabs(static_cast<double>(bits_float(was)) - bits_float(want)) /
                                                                           f32_ulp(0.99 * std::fabs(bits_float(want)))))
                                        : std::llabs(ordered(was, bits) - ordered(want, bits));
            tally.worst = std::max(tally.worst, steps);
            const long long limit = limits.empty() ? kNoiseSteps : limits[i];
            tally.closest = std::max(tally.closest, static_cast<double>(steps) / static_cast<double>(std::max(limit, 1LL)));
            if (steps > limit) {
                if (tally.beyond < 3) {
                    std::printf("%s noise [%zu]: got 0x%x, exact 0x%x (%lld units)\n", kNames[op], i, was, want, steps);
                }
                ++tally.beyond;
            }
        }
    }
    for (std::size_t op = 0; op < sizeof(kNames) / sizeof(kNames[0]); ++op) {
        const NoiseTally& t = tallies[op];
        if (t.outputs == 0) { continue; }
        const bool engaged = exact_op(static_cast<std::uint32_t>(op)) ? t.moved == 0 : t.moved > 0;
        std::printf("%s noise twin: %zu of %zu outputs moved (%.1f %%%s), at most %lld units from the exact result, at most "
                    "%.0f %% of %s; %zu differ with the noise in other groups%s\n",
                    kNames[op], t.moved, t.outputs, 100.0 * static_cast<double>(t.moved) / static_cast<double>(t.outputs),
                    op == 9 ? (", " + std::to_string(t.ids_moved) + " of them ids").c_str() : "", t.worst, 100.0 * t.closest,
                    derived_bound(op) ? "its derived bound" : "the 16 units", t.elsewhere,
                    engaged ? "" : (exact_op(static_cast<std::uint32_t>(op)) ? " (FAIL: an exact op moved)" : " (FAIL: none moved)"));
        failures += t.beyond != 0 || t.elsewhere != 0 || !engaged;
    }
    if (failures != 0) {
        std::cerr << "FAIL " << failures << " cases or noise checks differ from the exact results\n";
        return 1;
    }
    return 0;
}

// This file's copy of the noise twin's seed (noise.cuh): its sqrt case's and the scalar forms'.
INFERNIX_LOSSLESS_NOISE_UNIT(inkling2_test)
