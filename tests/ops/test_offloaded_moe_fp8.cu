// Block-FP8 expert banks (fp8_expert_b128_v1) through the layer route of offloaded_sparse_moe
// (moe_route, moe_dispatch, moe_experts; docs/maintainer/qwen3_8-flash-next-design.md §16.2.2, §19.3.25).
//
// Records are random E4M3FN codes (no NaN) with random positive BF16 tile scales spanning several
// binades, in a pinned host bank, some copied into device frames whose pitch exceeds the record
// stride. Misses are read zero-copy, staged through 3 or 64 slots, forked, or computed by the CPU
// route through the miss service; calls of 1, 3, 9, 16, 40 and 300 columns, at both geometries the bank
// format has routes at (moe::fp8_shape: Flash-Next's 2560 / 640 and Qwen4-35B-A3B's 2048 / 512). Oracle:
// each routed (column, expert) pair on the host by the scalar reference of ops/fp8_block/fp8_exact.h (x
// and h A16-encoded, gate/up rounded to BF16, SwiGLU, the down rows); that reference is itself checked
// on sampled rows against an independent bignum sum of decoded values. Every output must be
// bit-equal in every configuration. Calls of 40 and 300 columns run the tensor-core tiles for jobs
// of more than 8 columns; calls of 9 and 16 columns (kFp8NarrowCallColumns) run every job on the narrow
// kernels, an expert routed in every column among them (a job past eight columns, in passes).
//
// `--bench [tokens] [35b] [a8|pair]` times one layer's expert call of a prefill chunk (512 experts, top-10, every
// record resident; with 35b, Qwen4-35B-A3B's geometry with 256 experts, top-8; with a8 or pair, on the one- or
// two-term MXFP8 wide route) instead.
//
// The MXFP8 wide routes (WideA16::kA8, --a8-activations: one term; WideA16::kFp8Pair, expert-fp8-pair: two) run calls
// of 40 and 300 columns at both geometries, x with a hot channel (300x) and an all-zero 32-value group in every other
// column: jobs of at most 8 columns (GPU or CPU-served) bit-equal to the exact expert, wider jobs against an FP64
// oracle over the MXFP8 activations.

#include "ops/op_family.h"
#include "infernix/ops/offloaded_sparse_moe.h"
#include "ops/fp8_block/fp8_exact.h"
#include "ops/offloaded_sparse_moe/cpu/miss_service.h"
#include "ops/offloaded_sparse_moe/cuda/wide_expert.h"
#include "ops/miss_service_count.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

namespace moe = infernix::ops::offloaded_moe;
using infernix::DType;
using infernix::QType;
using infernix::Tensor;
using infernix::test::cuda_check;
namespace canon = infernix::ops::canon;
namespace fp8   = infernix::fp8b128;

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_failures;
    }
}

template <class T> T* device_copy(const std::vector<T>& v) {
    T* p = nullptr;
    cuda_check(cudaMalloc(&p, v.size() * sizeof(T)), "cudaMalloc");
    cuda_check(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "cudaMemcpy");
    return p;
}

constexpr int T = fp8::kTile;

// The bank geometry under test: H, I, one gate/up matrix's bytes and tiles, and the record's bytes.
struct Geometry {
    moe::ExpertShape shape;
    int H, I;
    std::size_t kGate;
    int kGateTiles;
    std::uint64_t kRecord;
    const char* name;
};
Geometry geometry(const moe::ExpertShape& shape, const char* name) {
    Geometry g{shape, shape.hidden, shape.intermediate, 0, 0, 0, name};
    g.kGate      = static_cast<std::size_t>(g.I) * g.H;
    g.kGateTiles = (g.I / T) * (g.H / T);
    g.kRecord    = 3 * g.kGate + 3ULL * g.kGateTiles * 2;
    return g;
}

// A random record: codes without NaN, BF16 scales 2^-14..2^-7 (mantissas random), so a row's tile
// exponents differ by up to 7 binades.
void random_record(const Geometry& g, std::mt19937& rng, std::uint8_t* r) {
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

std::vector<std::int32_t> encode(const std::uint16_t* v, int n, int& emax) {
    emax = canon::a16_column_exponent(v, n);
    std::vector<std::int32_t> x(static_cast<std::size_t>(n), 0);
    if (emax != canon::kA16NonFinite) {
        for (int j = 0; j < n; ++j) { x[static_cast<std::size_t>(j)] = canon::a16_value(v[j], emax); }
    }
    return x;
}

// One row's output by the scalar reference.
std::uint16_t row_output(const std::uint8_t* codes, const std::uint16_t* tiles, const std::int32_t* x, int k, int emax) {
    const int e = fp8::min_exponent(tiles, k / T);
    return fp8::output_bf16(fp8::row_dot(codes, tiles, x, k, e), e, emax);
}

// The exact expert on the host.
std::vector<std::uint16_t> expert(const Geometry& g, const std::uint8_t* record, const std::uint16_t* xv) {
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
        h[static_cast<std::size_t>(i)] = canon::swiglu_bf16(yg, yu);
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

// ---- the MXFP8 wide routes (WideA16::kA8, kFp8Pair): MXFP8 activations, FP32 sums.

double e4m3_signed(std::uint8_t c) {
    const double v = static_cast<double>(canon::e4m3_value(c & 0x7FU));
    return (c & 0x80U) != 0 ? -v : v;
}

// `terms` MXFP8 terms of n values (canon::mxfp8_group per 32, each term on what the previous left, in binary32),
// decoded exactly: the activation values the route multiplies.
std::vector<double> mxfp8_values(const std::uint16_t* v, int n, int terms) {
    std::vector<double> out(static_cast<std::size_t>(n), 0.0);
    for (int g = 0; g < n / 32; ++g) {
        float rest[32];
        for (int j = 0; j < 32; ++j) { rest[j] = canon::bf16_to_f32(v[32 * g + j]); }
        for (int t = 0; t < terms; ++t) {
            const canon::Mxfp8Group q = canon::mxfp8_group(rest);
            const double scale        = std::ldexp(1.0, q.exponent == 0 ? -127 : static_cast<int>(q.exponent) - 127);
            for (int j = 0; j < 32; ++j) {
                const double value = e4m3_signed(q.code[j]) * scale;
                out[static_cast<std::size_t>(32 * g + j)] += value;
                rest[j] = static_cast<float>(static_cast<double>(rest[j]) - value); // exact
            }
        }
    }
    return out;
}

// One row in FP64 over MXFP8 activations: sum and absolute sum (the FP32 summation bound's scale).
void row_a8(const std::uint8_t* codes, const std::uint16_t* tiles, const std::vector<double>& x, int k, double& sum,
            double& magnitude) {
    sum = magnitude = 0.0;
    for (int j = 0; j < k; ++j) {
        const double p = e4m3_signed(codes[j]) * static_cast<double>(canon::bf16_to_f32(tiles[j / T])) *
                         x[static_cast<std::size_t>(j)];
        sum += p;
        magnitude += std::fabs(p);
    }
}

// The 8-bit route's expert on the host in FP64 with its BF16 and MXFP8 boundaries: each output's FP64 value and
// absolute sum (h from the oracle's own BF16 gate/up).
void expert_a8(const Geometry& g, const std::uint8_t* record, const std::uint16_t* xv, int terms, double* y,
               double* magnitude) {
    const int H = g.H, I = g.I, kGateTiles = g.kGateTiles;
    const std::size_t kGate = g.kGate;
    const auto* s           = reinterpret_cast<const std::uint16_t*>(record + 3 * kGate);
    const auto x            = mxfp8_values(xv, H, terms);
    std::vector<std::uint16_t> h(static_cast<std::size_t>(I));
    for (int i = 0; i < I; ++i) {
        const std::uint16_t* tiles = s + (i / T) * (H / T);
        double yg = 0, yu = 0, m = 0;
        row_a8(record + static_cast<std::size_t>(i) * H, tiles, x, H, yg, m);
        row_a8(record + kGate + static_cast<std::size_t>(i) * H, tiles + kGateTiles, x, H, yu, m);
        h[static_cast<std::size_t>(i)] =
            canon::swiglu_bf16(canon::f32_to_bf16_rn(static_cast<float>(yg)), canon::f32_to_bf16_rn(static_cast<float>(yu)));
    }
    const auto hx = mxfp8_values(h.data(), I, terms);
    for (int r = 0; r < H; ++r) {
        row_a8(record + 2 * kGate + static_cast<std::size_t>(r) * I, s + 2 * kGateTiles + (r / T) * (I / T), hx, I, y[r],
               magnitude[r]);
    }
}

// ---- the independent check of the scalar reference: a bignum sum of decoded values.

// value * 2^(32 i) per limb; every added term < 2^56.
struct Big {
    std::vector<std::int64_t> limbs = std::vector<std::int64_t>(8, 0);
    void add(std::int64_t term) {
        limbs[0] += term & 0xFFFFFFFF;
        limbs[1] += term >> 32;
        for (std::size_t i = 0; i + 1 < limbs.size(); ++i) {
            const std::int64_t carry = limbs[i] >> 32;
            limbs[i] -= carry << 32;
            limbs[i + 1] += carry;
        }
    }
    // Round-to-nearest-even binary32 of value * 2^k (normal results only), by bits.
    float to_float(int k) const {
        std::vector<std::int64_t> v = limbs;
        const bool negative = v.back() < 0;
        if (negative) {
            Big t;
            for (auto& l : v) { l = -l; }
            t.limbs = v;
            t.add(0);
            v = t.limbs;
        }
        std::vector<int> bits;
        for (const auto l : v) {
            for (int j = 0; j < 32; ++j) { bits.push_back(static_cast<int>((l >> j) & 1)); }
        }
        int msb = static_cast<int>(bits.size()) - 1;
        while (msb >= 0 && bits[static_cast<std::size_t>(msb)] == 0) { --msb; }
        if (msb < 0) { return negative ? -0.0F : 0.0F; }
        const int lsb = std::max(0, msb - 23);
        double mant = 0;
        for (int i = msb; i >= lsb; --i) { mant = mant * 2 + bits[static_cast<std::size_t>(i)]; }
        if (lsb > 0) {
            const bool half = bits[static_cast<std::size_t>(lsb - 1)] != 0;
            bool sticky = false;
            for (int i = 0; i < lsb - 1; ++i) { sticky = sticky || bits[static_cast<std::size_t>(i)] != 0; }
            if (half && (sticky || std::fmod(mant, 2.0) != 0.0)) { mant += 1; }
        }
        const double value = std::ldexp(mant, lsb + k);
        return static_cast<float>(negative ? -value : value);
    }
};

// e4m3fn(c) * 2^9 by floating-point decoding (not fp8_int's bit form).
std::int64_t decoded_int(std::uint8_t c) {
    const int e = (c >> 3) & 15, m = c & 7;
    const double v = e == 0 ? std::ldexp(m, -9) : std::ldexp(1.0 + m / 8.0, e - 7);
    return static_cast<std::int64_t>(std::ldexp(c & 0x80 ? -v : v, 9));
}

// The row's binary32 output, each term w * mant(s) * X * 2^(E(s) - E_lowest) summed as a bignum.
float bignum_row(const std::uint8_t* codes, const std::uint16_t* tiles, const std::int32_t* x, int k, int emax) {
    int lowest = 255;
    for (int t = 0; t < k / T; ++t) { lowest = std::min(lowest, (tiles[t] >> 7) & 0xFF); }
    Big sum;
    for (int j = 0; j < k; ++j) {
        const std::uint16_t s = tiles[j / T];
        const std::int64_t mant = (s & 0x7F) | 0x80;
        sum.add(decoded_int(codes[j]) * mant * x[j] * (std::int64_t{1} << (((s >> 7) & 0xFF) - lowest)));
    }
    return sum.to_float(lowest + emax - 290);
}

void check_reference(const Geometry& g, std::mt19937& rng) {
    const int H = g.H, I = g.I;
    const std::size_t kGate = g.kGate;
    std::vector<std::uint8_t> record(g.kRecord);
    random_record(g, rng, record.data());
    std::normal_distribution<float> n(0.0F, 1.0F);
    std::vector<std::uint16_t> xv(H);
    for (auto& v : xv) { v = canon::f32_to_bf16_rn(n(rng)); }
    int emax = 0;
    const auto x = encode(xv.data(), H, emax);
    const auto* s = reinterpret_cast<const std::uint16_t*>(record.data() + 3 * kGate);
    int bad = 0;
    for (int i = 0; i < I; i += 7) {
        const std::uint16_t* tiles = s + (i / T) * (H / T);
        const int e = fp8::min_exponent(tiles, H / T);
        const float ref = fp8::output_f32(fp8::row_dot(record.data() + static_cast<std::size_t>(i) * H, tiles, x.data(), H, e), e, emax);
        const float big = bignum_row(record.data() + static_cast<std::size_t>(i) * H, tiles, x.data(), H, emax);
        bad += std::memcmp(&ref, &big, 4) != 0;
    }
    char what[128];
    std::snprintf(what, sizeof what, "%s: the scalar FP8 reference differs from the bignum sum of decoded values", g.name);
    check(bad == 0, what);
}

// `route` kA8 or kFp8Pair: an MXFP8 wide route: jobs of at most kMaxColumns columns, GPU or CPU-served, stay
// bit-equal to the exact expert; wider jobs are checked against expert_a8 in FP64.
void run(const Geometry& g, int columns, std::mt19937& rng, moe::WideA16 route = moe::WideA16::kExact) {
    const bool a8 = route != moe::WideA16::kExact;
    const int H = g.H, I = g.I;
    const std::uint64_t kRecord = g.kRecord;
    constexpr int experts = 24, top_k = 4;
    const std::uint64_t stride = (kRecord + 4095) / 4096 * 4096;
    const std::uint64_t pitch  = stride + 8192; // the frame pool's pitch exceeds the record stride
    std::uint8_t* host = nullptr;
    cuda_check(cudaHostAlloc(reinterpret_cast<void**>(&host), stride * experts, cudaHostAllocMapped), "cudaHostAlloc");
    std::memset(host, 0, stride * experts);
    for (int e = 0; e < experts; ++e) { random_record(g, rng, host + e * stride); }
    std::uint8_t* host_device = nullptr;
    cuda_check(cudaHostGetDevicePointer(reinterpret_cast<void**>(&host_device), host, 0), "cudaHostGetDevicePointer");
    std::vector<std::int32_t> frames(experts, -1);
    int resident = 0;
    for (int e = 0; e < experts; e += 3) { frames[static_cast<std::size_t>(e)] = resident++; }
    std::uint8_t* d_frames_base = nullptr;
    cuda_check(cudaMalloc(&d_frames_base, pitch * std::max(resident, 1)), "cudaMalloc");
    for (int e = 0; e < experts; ++e) {
        if (frames[static_cast<std::size_t>(e)] >= 0) {
            cuda_check(cudaMemcpy(d_frames_base + frames[static_cast<std::size_t>(e)] * pitch, host + e * stride, stride,
                                  cudaMemcpyHostToDevice), "cudaMemcpy");
        }
    }
    auto* d_frames = device_copy(frames);

    std::normal_distribution<float> n(0.0F, 1.0F);
    std::vector<float> logits(static_cast<std::size_t>(experts + 1) * columns);
    for (auto& v : logits) { v = n(rng); }
    if (columns > 64) {
        for (int t = 0; t < columns; ++t) {
            logits[static_cast<std::size_t>(t) * (experts + 1) + 1] += 3.0F;
            logits[static_cast<std::size_t>(t) * (experts + 1) + 2] += 2.0F;
        }
    } else if (columns > moe::kMaxColumns && columns <= 16) {
        // A narrow-only call's job past eight columns: expert 1 in every column.
        for (int t = 0; t < columns; ++t) { logits[static_cast<std::size_t>(t) * (experts + 1) + 1] += 8.0F; }
    }
    auto* d_logits = device_copy(logits);
    std::int32_t* d_ids = nullptr;
    float *d_weights = nullptr, *d_gate = nullptr;
    cuda_check(cudaMalloc(&d_ids, sizeof(std::int32_t) * top_k * columns), "cudaMalloc");
    cuda_check(cudaMalloc(&d_weights, sizeof(float) * top_k * columns), "cudaMalloc");
    cuda_check(cudaMalloc(&d_gate, sizeof(float) * columns), "cudaMalloc");
    infernix::ops::MoeRouting routing{Tensor(d_ids, DType::I32, {top_k, columns}), Tensor(d_weights, DType::FP32, {top_k, columns}),
                                      Tensor(d_gate, DType::FP32, {columns})};
    infernix::ops::moe_route(Tensor(d_logits, DType::FP32, {experts + 1, columns}), top_k, routing, nullptr);
    void* d_dispatch = nullptr;
    cuda_check(cudaMalloc(&d_dispatch, infernix::ops::moe_dispatch_bytes(experts, top_k * columns)), "cudaMalloc");
    auto dispatch = infernix::ops::carve_moe_dispatch(d_dispatch, experts, top_k * columns);

    std::vector<std::uint16_t> x(static_cast<std::size_t>(H) * columns);
    for (auto& v : x) { v = canon::f32_to_bf16_rn(n(rng)); }
    if (a8) {
        // Real activations' shapes the MXFP8 groups meet: a hot channel 300x the others (its group's scale) and, in
        // every other column, an all-zero group (a zero scale).
        for (int t = 0; t < columns; ++t) {
            std::uint16_t* col = &x[static_cast<std::size_t>(t) * H];
            col[5]             = canon::f32_to_bf16_rn(300.0F * canon::bf16_to_f32(col[5]));
            if (t % 2 == 0) { std::fill(col + 64, col + 96, std::uint16_t{0}); }
        }
    }
    auto* d_x = device_copy(x);
    std::vector<std::int32_t> ids(static_cast<std::size_t>(top_k) * columns);
    cuda_check(cudaMemcpy(ids.data(), d_ids, ids.size() * sizeof(std::int32_t), cudaMemcpyDeviceToHost), "cudaMemcpy");
    std::vector<std::uint16_t> expected(static_cast<std::size_t>(H) * top_k * columns);
    {
        std::atomic<int> next{0};
        const auto work = [&] {
            for (int i = next++; i < columns * top_k; i = next++) {
                const int t = i / top_k;
                const int e = ids[static_cast<std::size_t>(i)];
                const auto y = expert(g, host + e * stride, &x[static_cast<std::size_t>(t) * H]);
                std::memcpy(&expected[static_cast<std::size_t>(i) * H], y.data(), H * sizeof(std::uint16_t));
            }
        };
        std::vector<std::thread> threads;
        for (unsigned w = 0; w < std::max(1U, std::thread::hardware_concurrency()); ++w) { threads.emplace_back(work); }
        for (auto& th : threads) { th.join(); }
    }
    // The MXFP8 route's wide entries (an expert of more than kMaxColumns columns in a wide call) and their oracle.
    const int terms = moe::wide::fp8_a8_terms(route);
    std::vector<int> counts(experts, 0);
    for (const std::int32_t e : ids) { ++counts[static_cast<std::size_t>(e)]; }
    const auto wide_entry = [&](std::size_t i) {
        return a8 && columns > moe::kMaxColumns && counts[static_cast<std::size_t>(ids[i])] > moe::kMaxColumns;
    };
    std::vector<double> a8_y, a8_magnitude;
    if (a8) {
        a8_y.assign(expected.size(), 0.0);
        a8_magnitude.assign(expected.size(), 0.0);
        std::atomic<int> next{0};
        const auto work = [&] {
            for (int i = next++; i < columns * top_k; i = next++) {
                if (!wide_entry(static_cast<std::size_t>(i))) { continue; }
                const int t = i / top_k;
                expert_a8(g, host + ids[static_cast<std::size_t>(i)] * stride, &x[static_cast<std::size_t>(t) * H], terms,
                          &a8_y[static_cast<std::size_t>(i) * H], &a8_magnitude[static_cast<std::size_t>(i) * H]);
            }
        };
        std::vector<std::thread> threads;
        for (unsigned w = 0; w < std::max(1U, std::thread::hardware_concurrency()); ++w) { threads.emplace_back(work); }
        for (auto& th : threads) { th.join(); }
    }

    const int max_jobs = std::min(experts, top_k * columns);
    std::uint8_t* d_staging = nullptr;
    cuda_check(cudaMalloc(&d_staging, pitch * 64), "cudaMalloc");
    void* d_workspace = nullptr;
    const moe::WideA16 wide_a16 = route;
    cuda_check(cudaMalloc(&d_workspace, infernix::ops::moe_experts_workspace_bytes(g.shape, max_jobs, top_k * columns, columns,
                                                                                  moe::ExpertActivation::kA16, wide_a16)),
               "cudaMalloc");
    std::vector<moe::ExpertScales> scales(experts);
    auto* d_scales = device_copy(scales);
    std::uint16_t* d_out = nullptr;
    cuda_check(cudaMalloc(&d_out, expected.size() * sizeof(std::uint16_t)), "cudaMalloc");
    cudaStream_t fork_stream = nullptr, split_stream = nullptr;
    cudaEvent_t fork_events[2]{}, split_events[2]{};
    cuda_check(cudaStreamCreateWithFlags(&fork_stream, cudaStreamNonBlocking), "stream");
    cuda_check(cudaStreamCreateWithFlags(&split_stream, cudaStreamNonBlocking), "stream");
    for (auto& e : fork_events) { cuda_check(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "event"); }
    for (auto& e : split_events) { cuda_check(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "event"); }

    // The CPU route (ops/offloaded_sparse_moe/cpu/fp8_expert.h through the ggml team) serving misses.
    std::vector<moe::ExpertScales> no_scales(experts);
    const moe::GgmlExpertFormat format{.gate_up = QType::FP8_E4M3FN_B128, .down = QType::FP8_E4M3FN_B128,
                                       .gate_row_bytes = static_cast<std::uint32_t>(H),
                                       .down_row_bytes = static_cast<std::uint32_t>(I)};
    moe::CpuMissService service({{.records = host, .record_stride = stride, .scales = no_scales.data(), .ggml = format}},
                                {.workers = 4, .max_jobs = 8, .max_columns = 64, .pcie_divisor = 2, .cpus = {},
                                 .activation = moe::ExpertActivation::kA16, .shape = g.shape});

    struct Config {
        int slots;
        bool fork;
        bool cpu;
        const char* name;
        // A forked call's misses staged in two launches (MoeExpertSource::split_stream): the first copies
        // the gate/up codes and the tile scales after the down rows, the second the down rows.
        bool split = false;
    };
    const Config configs[] = {{0, false, false, "zero-copy"},        {3, false, false, "3 staging slots"},
                              {64, false, false, "64 staging slots"}, {64, true, false, "forked"},
                              {64, true, false, "forked, split staging", true},
                              {64, false, true, "CPU-served misses"}, {64, true, true, "forked, CPU-served misses"},
                              {64, true, true, "forked, split staging, CPU-served misses", true}};
    for (const auto& config : configs) {
        // The fork takes narrow calls only: up to kFp8NarrowCallColumns on the exact route, kMaxColumns on the MXFP8 ones.
        if (config.fork && columns > (a8 ? moe::kMaxColumns : 16)) { continue; }
        if (config.cpu && columns > 64) { continue; }
        infernix::ops::moe_dispatch(routing, experts, dispatch, nullptr, nullptr);
        cuda_check(cudaMemset(d_out, 0xFF, expected.size() * sizeof(std::uint16_t)), "cudaMemset");
        infernix::ops::MoeExpertSource source{.frame_base    = d_frames_base,
                                              .frames        = d_frames,
                                              .host_records  = host_device,
                                              .record_stride = stride,
                                              .scales        = d_scales,
                                              .staging_base  = config.slots > 0 ? d_staging : nullptr,
                                              .staging_slots = config.slots};
        source.activation   = moe::ExpertActivation::kA16;
        source.shape        = g.shape;
        source.frame_stride = pitch;
        source.wide_a16     = wide_a16;
        source.ggml         = {.gate_up_format = QType::FP8_E4M3FN_B128,
                               .down_format    = QType::FP8_E4M3FN_B128,
                               .gate_row_bytes = static_cast<std::uint32_t>(H),
                               .down_row_bytes = static_cast<std::uint32_t>(I),
                               .record_bytes   = kRecord + (16 - kRecord % 16) % 16};
        if (config.fork) {
            source.fork_stream    = fork_stream;
            source.fork_events[0] = fork_events[0];
            source.fork_events[1] = fork_events[1];
        }
        if (config.split) {
            source.split_stream    = split_stream;
            source.split_events[0] = split_events[0];
            source.split_events[1] = split_events[1];
        }
        if (config.cpu) {
            service.wake();
            source.cpu = service.channel(0);
        }
        Tensor tx(d_x, DType::BF16, {H, columns});
        Tensor out(d_out, DType::BF16, {H, top_k * columns});
        const std::uint64_t served = service.served_experts();
        const std::uint64_t forks  = infernix::ops::testing::moe_forked_calls(columns);
        infernix::ops::moe_experts(tx, dispatch, source, top_k, max_jobs, d_workspace, out, nullptr);
        cuda_check(cudaDeviceSynchronize(), "moe_experts");
        if (config.fork) {
            char lost[160];
            std::snprintf(lost, sizeof lost, "%s fp8 experts at %d columns, %s: the call did not take the fork", g.name,
                          columns, config.name);
            check(infernix::ops::testing::moe_forked_calls(columns) == forks + 1, lost);
        }
        if (config.cpu) {
            char none[160];
            std::snprintf(none, sizeof none, "%s fp8 experts at %d columns, %s: the CPU served no expert", g.name, columns,
                          config.name);
            check(infernix::test::served_experts_past(service, served) > served, none);
        }
        std::vector<std::uint16_t> actual(expected.size());
        cuda_check(cudaMemcpy(actual.data(), d_out, actual.size() * sizeof(std::uint16_t), cudaMemcpyDeviceToHost), "cudaMemcpy");
        // Narrow entries (every entry off the 8-bit route) bit-equal to the exact expert. Wide entries on the 8-bit
        // route: each output within 2 BF16 ulps of the FP64 oracle plus 2^-14 of its absolute sum (the FP32 sums'
        // order), except outputs of entries whose h took a different code from a one-ulp gate/up difference (at most
        // 1 % of them); their RMS error against the oracle rounded to BF16 (the route's output boundary, y =
        // bf16_rn(total), through binary32) at most 1e-3 of the oracle's RMS. (Against the unrounded oracle the RMS is
        // the BF16 rounding's own, about 1.7e-3, whatever the sums.)
        std::size_t bad = 0, wide = 0, beyond = 0;
        double err2 = 0.0, ref2 = 0.0, exact_err2 = 0.0;
        for (std::size_t i = 0; i < actual.size(); ++i) {
            const std::size_t entry = i / static_cast<std::size_t>(H);
            if (!wide_entry(entry)) {
                bad += actual[i] != expected[i];
                continue;
            }
            ++wide;
            const double ref = a8_y[i], got = static_cast<double>(canon::bf16_to_f32(actual[i]));
            const double ulp = std::ldexp(1.0, std::max(std::ilogb(std::fabs(ref) + 1e-300), -126) - 7);
            beyond += std::fabs(got - ref) > 2.0 * ulp + std::ldexp(a8_magnitude[i], -14);
            const double rounded = static_cast<double>(canon::bf16_to_f32(canon::f32_to_bf16_rn(static_cast<float>(ref))));
            err2 += (got - rounded) * (got - rounded);
            ref2 += ref * ref;
            const double exact = static_cast<double>(canon::bf16_to_f32(expected[i]));
            exact_err2 += (got - exact) * (got - exact);
        }
        char what[256];
        std::snprintf(what, sizeof what, "%s fp8 experts at %d columns, %s: %zu of %zu narrow outputs differ", g.name,
                      columns, config.name, bad, actual.size() - wide);
        check(bad == 0, what);
        if (a8) {
            const double rms = ref2 > 0 ? std::sqrt(err2 / ref2) : 0.0;
            std::snprintf(what, sizeof what,
                          "%s fp8 mxfp8 (%d terms) at %d columns, %s: %zu wide outputs, %zu beyond the bound, RMS error %.2e of "
                          "the BF16-rounded oracle's, %.2e of the exact route's output",
                          g.name, terms, columns, config.name, wide, beyond, rms,
                          ref2 > 0 ? std::sqrt(exact_err2 / ref2) : 0.0);
            std::printf("%s\n", what);
            check(columns <= moe::kMaxColumns || wide > 0, "the MXFP8 route's call has wide entries");
            check(beyond * 100 <= wide && rms <= 1e-3, what);
        }
    }
    cudaFree(d_out);
    cudaFree(d_scales);
    cudaFree(d_workspace);
    cudaFree(d_staging);
    cudaFree(d_x);
    cudaFree(d_dispatch);
    cudaFree(d_ids);
    cudaFree(d_weights);
    cudaFree(d_gate);
    cudaFree(d_logits);
    cudaFree(d_frames);
    cudaFree(d_frames_base);
    cudaFreeHost(host);
    cudaStreamDestroy(fork_stream);
    cudaStreamDestroy(split_stream);
    for (auto e : fork_events) { cudaEventDestroy(e); }
    for (auto e : split_events) { cudaEventDestroy(e); }
}

// --bench: one prefill chunk of a real geometry (Flash-Next: 512 experts, top-10, 4,096 tokens: about 80
// columns per expert; Qwen4-35B-A3B: 256 experts, top-8) with every record resident (16 random records
// repeated), timed over repeated moe_experts calls.
void bench(const Geometry& g, int experts, int top_k, int columns, std::mt19937& rng, moe::WideA16 route) {
    const int H = g.H, I = g.I;
    const std::uint64_t kRecord = g.kRecord;
    constexpr int distinct = 16, reps = 5;
    const std::uint64_t stride = (kRecord + 4095) / 4096 * 4096;
    std::vector<std::uint8_t> records(stride * distinct, 0);
    for (int e = 0; e < distinct; ++e) { random_record(g, rng, records.data() + e * stride); }
    std::uint8_t* d_frames_base = nullptr;
    cuda_check(cudaMalloc(&d_frames_base, stride * experts), "cudaMalloc");
    for (int e = 0; e < experts; ++e) {
        cuda_check(cudaMemcpy(d_frames_base + e * stride, records.data() + (e % distinct) * stride, stride, cudaMemcpyHostToDevice),
                   "cudaMemcpy");
    }
    std::vector<std::int32_t> frames(experts);
    for (int e = 0; e < experts; ++e) { frames[static_cast<std::size_t>(e)] = e; }
    auto* d_frames = device_copy(frames);
    std::normal_distribution<float> n(0.0F, 1.0F);
    std::vector<float> logits(static_cast<std::size_t>(experts + 1) * columns);
    for (auto& v : logits) { v = n(rng); }
    auto* d_logits = device_copy(logits);
    std::int32_t* d_ids = nullptr;
    float *d_weights = nullptr, *d_gate = nullptr;
    cuda_check(cudaMalloc(&d_ids, sizeof(std::int32_t) * top_k * columns), "cudaMalloc");
    cuda_check(cudaMalloc(&d_weights, sizeof(float) * top_k * columns), "cudaMalloc");
    cuda_check(cudaMalloc(&d_gate, sizeof(float) * columns), "cudaMalloc");
    infernix::ops::MoeRouting routing{Tensor(d_ids, DType::I32, {top_k, columns}), Tensor(d_weights, DType::FP32, {top_k, columns}),
                                      Tensor(d_gate, DType::FP32, {columns})};
    infernix::ops::moe_route(Tensor(d_logits, DType::FP32, {experts + 1, columns}), top_k, routing, nullptr);
    void* d_dispatch = nullptr;
    cuda_check(cudaMalloc(&d_dispatch, infernix::ops::moe_dispatch_bytes(experts, top_k * columns)), "cudaMalloc");
    auto dispatch = infernix::ops::carve_moe_dispatch(d_dispatch, experts, top_k * columns);
    infernix::ops::moe_dispatch(routing, experts, dispatch, nullptr, nullptr);
    std::vector<std::uint16_t> x(static_cast<std::size_t>(H) * columns);
    for (auto& v : x) { v = canon::f32_to_bf16_rn(n(rng)); }
    auto* d_x = device_copy(x);
    void* d_workspace = nullptr;
    const moe::WideA16 wide_a16 = route;
    cuda_check(cudaMalloc(&d_workspace, infernix::ops::moe_experts_workspace_bytes(g.shape, experts, top_k * columns, columns,
                                                                                  moe::ExpertActivation::kA16, wide_a16)),
               "cudaMalloc");
    std::vector<moe::ExpertScales> scales(experts);
    auto* d_scales = device_copy(scales);
    std::uint16_t* d_out = nullptr;
    cuda_check(cudaMalloc(&d_out, sizeof(std::uint16_t) * H * top_k * columns), "cudaMalloc");
    // Every expert is resident, so the host records (required by the source) are never read.
    infernix::ops::MoeExpertSource source{.frame_base = d_frames_base, .frames = d_frames, .host_records = d_frames_base,
                                          .record_stride = stride, .scales = d_scales, .staging_base = nullptr,
                                          .staging_slots = 0};
    source.activation   = moe::ExpertActivation::kA16;
    source.shape        = g.shape;
    source.frame_stride = stride;
    source.wide_a16     = wide_a16;
    source.ggml         = {.gate_up_format = QType::FP8_E4M3FN_B128, .down_format = QType::FP8_E4M3FN_B128,
                           .gate_row_bytes = static_cast<std::uint32_t>(H), .down_row_bytes = static_cast<std::uint32_t>(I),
                           .record_bytes = (kRecord + 15) / 16 * 16};
    Tensor tx(d_x, DType::BF16, {H, columns});
    Tensor out(d_out, DType::BF16, {H, top_k * columns});
    cudaEvent_t start, stop;
    cuda_check(cudaEventCreate(&start), "event");
    cuda_check(cudaEventCreate(&stop), "event");
    infernix::ops::moe_experts(tx, dispatch, source, top_k, experts, d_workspace, out, nullptr); // warm-up
    cuda_check(cudaEventRecord(start), "event");
    for (int r = 0; r < reps; ++r) { infernix::ops::moe_experts(tx, dispatch, source, top_k, experts, d_workspace, out, nullptr); }
    cuda_check(cudaEventRecord(stop), "event");
    cuda_check(cudaEventSynchronize(stop), "event");
    float ms = 0.0F;
    cuda_check(cudaEventElapsedTime(&ms, start, stop), "event");
    ms /= reps;
    const double macs = static_cast<double>(top_k) * columns * 3.0 * I * H;
    std::printf("%s fp8 experts%s x %d tokens: %8.3f ms per layer call, %6.1f effective TOPS\n", g.name,
                route == moe::WideA16::kA8 ? " (mxfp8, 1 term)" : route == moe::WideA16::kFp8Pair ? " (mxfp8, 2 terms)" : "",
                columns, ms,
                2.0 * macs / (ms * 1e-3) / 1e12);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    for (void* p : {static_cast<void*>(d_out), static_cast<void*>(d_scales), d_workspace, static_cast<void*>(d_x), d_dispatch,
                    static_cast<void*>(d_ids), static_cast<void*>(d_weights), static_cast<void*>(d_gate),
                    static_cast<void*>(d_logits), static_cast<void*>(d_frames), static_cast<void*>(d_frames_base)}) {
        cudaFree(p);
    }
}

} // namespace

INFERNIX_OP_TEST(offloaded_moe_fp8) {
    std::mt19937 rng(20261011);
    const Geometry flash_next = geometry(moe::kFlashNextShape, "Flash-Next");
    const Geometry qwen4_35b  = geometry(moe::kQwen4_35BShape, "Qwen4-35B-A3B");
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
        try {
            bool q35 = false;
            moe::WideA16 route = moe::WideA16::kExact;
            for (int i = 3; i < argc; ++i) {
                q35 = q35 || std::strcmp(argv[i], "35b") == 0;
                if (std::strcmp(argv[i], "a8") == 0) { route = moe::WideA16::kA8; }
                if (std::strcmp(argv[i], "pair") == 0) { route = moe::WideA16::kFp8Pair; }
            }
            bench(q35 ? qwen4_35b : flash_next, q35 ? 256 : 512, q35 ? 8 : 10, argc > 2 ? std::atoi(argv[2]) : 4096, rng,
                  route);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "bench: %s\n", e.what());
            return 1;
        }
        return 0;
    }
    for (const Geometry* g : {&flash_next, &qwen4_35b}) {
        check_reference(*g, rng);
        for (const int columns : {1, 3, 9, 16, 40, 300}) { run(*g, columns, rng); }
        // The MXFP8 wide routes keep their tiles from nine columns (16: a wide job among narrow ones).
        for (const moe::WideA16 route : {moe::WideA16::kA8, moe::WideA16::kFp8Pair}) {
            for (const int columns : {16, 40, 300}) { run(*g, columns, rng, route); }
        }
    }
    if (g_failures != 0) {
        std::fprintf(stderr, "%d fp8 expert checks failed\n", g_failures);
        return 1;
    }
    std::printf("fp8 experts: every geometry, width and placement bit-equal to the exact host expert\n");
    return 0;
}
