// The q8-dual-int8 route on the Qwen3.6-35B-A3B's Q8 mixer projections (RX-693), through the public Ops:
//   linear_add  [2048, 4096]  (the GDN and attention output projections: residual += W x),
//   attn_input_proj [9216, 2048]  (q 4096, k 512, gate 4096, v 512),
//   gdn_input_proj  [12288, 2048] (qkv 8192, z 4096) and Mistral 5's [18432, 3072] (qkv 16896, z 1536),
// at widths 1-16 and prompt widths, against an FP64 oracle over independently decoded weights.
//
// Criteria, fixed before the first run:
//   O  every sampled output within 0.5 BF16 ulp of the FP64 value (the residual added in FP64 for linear_add) plus
//      the encoding bound 2^-15 sum_g amax_g sum_{k in g} |w_k| (half a step of 2^(E-15), amax < 2^E) and the FP32 chain bound (K/32 + 3) 2^-23 sum |w x|;
//   C  every output element of the call was written (no sentinel left), each segment of the split outputs, and the
//      call's outputs lie within 2 % of the output RMS of the exact route's (a mislaid segment or tile fails this);
//   I  invariance: tokens [5, 42) of a wide call equal, bit for bit, the same tokens run as a call of 37 columns;
//   X  a column-invariant policy takes the exact route's bits under the dual routes (the route refuses it), and
//      without the route flag the bits are the exact route's (flag off = no change);
//   W  the workspace the Op reports with the flag covers the encoded activations (> 0) and is 0 without it.
// Needs the GPU (ctest label gpu).

#include "ops/op_family.h"

#include "core/arena.h"
#include "core/device.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "infernix/ops/attn_input_proj.h"
#include "infernix/ops/gdn_input_proj.h"
#include "infernix/ops/linear.h"
#include "infernix/ops/linear_add.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace infernix;
using namespace infernix::ops;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

double bf16_ulp(double v) {
    const double a = std::fabs(v);
    if (a == 0.0) { return std::ldexp(1.0, -133); }
    int e = 0;
    std::frexp(a, &e);
    return std::ldexp(1.0, e - 8);
}

struct Matrix {
    int n = 0, k = 0;
    std::vector<std::int8_t> q;
    std::vector<__half> s;
    void* dq = nullptr;
    void* ds = nullptr;
    Weight weight;

    Matrix(int rows, int cols, std::uint32_t seed) : n(rows), k(cols) {
        std::mt19937 rng(seed);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::uniform_int_distribution<int> qd(-127, 127);
        q.resize(static_cast<std::size_t>(n) * k);
        s.resize(static_cast<std::size_t>(n) * (k / 32));
        for (auto& v : q) { v = static_cast<std::int8_t>(qd(rng)); }
        for (auto& v : s) { v = __float2half(std::ldexp(0.5f + 0.5f * std::fabs(nd(rng)), -10)); }
        CUDA_CHECK(cudaMalloc(&dq, q.size()));
        CUDA_CHECK(cudaMalloc(&ds, s.size() * 2));
        CUDA_CHECK(cudaMemcpy(dq, q.data(), q.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ds, s.data(), s.size() * 2, cudaMemcpyHostToDevice));
        weight.qtype            = QType::Q8_G32_FP16;
        weight.layout           = QuantLayout::RowSplit;
        weight.scale_dtype      = DType::FP16;
        weight.group_size       = 32;
        weight.group            = 32;
        weight.ndim             = 2;
        weight.n                = n;
        weight.k                = k;
        weight.shape[0]         = n;
        weight.shape[1]         = k;
        weight.padded_shape[0]  = n;
        weight.padded_shape[1]  = k;
        weight.qdata            = dq;
        weight.scales           = ds;
        weight.payload          = dq;
    }
    ~Matrix() { cudaFree(dq), cudaFree(ds); }
    Matrix(const Matrix&)            = delete;
    Matrix& operator=(const Matrix&) = delete;

    // FP64 sum and the allowed error (O) of output row `row` for token column `x` (k values).
    void reference(int row, const __nv_bfloat16* x, double& value, double& bound) const {
        double sum = 0.0, abs_sum = 0.0, encode = 0.0;
        for (int g = 0; g < k / 32; ++g) {
            double amax = 0.0, wabs = 0.0;
            const double scale = static_cast<double>(__half2float(s[static_cast<std::size_t>(row) * (k / 32) + g]));
            for (int i = 0; i < 32; ++i) {
                const int kk      = g * 32 + i;
                const double w    = static_cast<double>(q[static_cast<std::size_t>(row) * k + kk]) * scale;
                const double xv   = static_cast<double>(__bfloat162float(x[kk]));
                sum += w * xv;
                abs_sum += std::fabs(w * xv);
                amax = std::max(amax, std::fabs(xv));
                wabs += std::fabs(w);
            }
            encode += amax * wabs * std::ldexp(1.0, -15);
        }
        value = sum;
        bound = encode + (k / 32 + 3) * std::ldexp(1.0, -23) * abs_sum;
    }
};

struct Device {
    void* p = nullptr;
    std::size_t bytes = 0;
    explicit Device(std::size_t n) : bytes(n) { CUDA_CHECK(cudaMalloc(&p, std::max<std::size_t>(n, 256))); }
    ~Device() { cudaFree(p); }
    Device(const Device&)            = delete;
    Device& operator=(const Device&) = delete;
};

std::vector<__nv_bfloat16> random_bf16(std::size_t count, std::uint32_t seed, float scale) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<__nv_bfloat16> v(count);
    for (auto& e : v) { e = __float2bfloat16_rn(scale * nd(rng)); }
    return v;
}

void upload(Device& d, const std::vector<__nv_bfloat16>& v) {
    CUDA_CHECK(cudaMemcpy(d.p, v.data(), v.size() * 2, cudaMemcpyHostToDevice));
}

std::vector<__nv_bfloat16> download(const Device& d, std::size_t count) {
    std::vector<__nv_bfloat16> v(count);
    CUDA_CHECK(cudaMemcpy(v.data(), d.p, count * 2, cudaMemcpyDeviceToHost));
    return v;
}

std::vector<int> sample_rows(int n, const std::vector<int>& extra) {
    std::vector<int> rows{0, 1, 2, 63, 64, 127, 128, n - 2, n - 1};
    rows.insert(rows.end(), extra.begin(), extra.end());
    for (int r = 5; r < n; r += 97) { rows.push_back(r); }
    std::sort(rows.begin(), rows.end());
    rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
    rows.erase(std::remove_if(rows.begin(), rows.end(), [&](int r) { return r < 0 || r >= n; }), rows.end());
    return rows;
}

std::vector<int> sample_tokens(int t) {
    std::vector<int> tokens{0, t / 3, t / 2, t - 1};
    if (t > 1) { tokens.push_back(1); }
    std::sort(tokens.begin(), tokens.end());
    tokens.erase(std::unique(tokens.begin(), tokens.end()), tokens.end());
    return tokens;
}

bool same_bits(const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b, std::size_t count,
               std::size_t a_offset = 0, std::size_t b_offset = 0) {
    return std::memcmp(a.data() + a_offset, b.data() + b_offset, count * 2) == 0;
}

// O for one output: |got - value| <= 0.5 ulp(value) + bound.
void check_output(double got, double value, double bound, const std::string& what) {
    const double allowed = 0.5 * bf16_ulp(value) + bound;
    check(std::fabs(got - value) <= allowed, what + ": got " + std::to_string(got) + " ref " + std::to_string(value) +
                                                 " allowed " + std::to_string(allowed));
}

// C's second half: every element within 2 % of the RMS of `exact`'s outputs (a mislaid tile or segment fails).
void check_close_to_exact(const std::vector<__nv_bfloat16>& got, const std::vector<__nv_bfloat16>& exact,
                          const std::string& what) {
    double rms = 0.0;
    for (const auto v : exact) { rms += static_cast<double>(__bfloat162float(v)) * __bfloat162float(v); }
    rms = std::sqrt(rms / static_cast<double>(exact.size()));
    std::size_t bad = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double a = __bfloat162float(got[i]), b = __bfloat162float(exact[i]);
        if (!std::isfinite(a) || std::fabs(a - b) > 0.02 * rms + bf16_ulp(b)) { ++bad; }
    }
    check(bad == 0, what + ": " + std::to_string(bad) + " of " + std::to_string(got.size()) + " elements off the exact route");
}

constexpr std::uint16_t kSentinel = 0xFFFF; // a BF16 NaN: no result is ever this

void fill_sentinel(Device& d, std::size_t count) {
    std::vector<std::uint16_t> v(count, kSentinel);
    CUDA_CHECK(cudaMemcpy(d.p, v.data(), count * 2, cudaMemcpyHostToDevice));
}

// ---- linear_add [2048, 4096] -------------------------------------------------------------------------------------
void case_linear_add(const Matrix& m, int t, std::uint32_t seed) {
    const std::string tag = "linear_add [2048,4096] T=" + std::to_string(t);
    const auto x          = random_bf16(static_cast<std::size_t>(t) * m.k, seed, 1.0f);
    const auto residual   = random_bf16(static_cast<std::size_t>(t) * m.n, seed + 1, 8.0f);
    Device dx(x.size() * 2), dres(residual.size() * 2);
    upload(dx, x);

    const auto run = [&](LinearPolicy policy, LinearRoutes routes, int tokens, int token0) {
        Device scratch(linear_add_workspace_capacity_bytes(QType::Q8_G32_FP16, m.n, m.k, policy, 1, t, routes) + 256);
        WorkspaceArena arena(DeviceSpan{scratch.p, scratch.bytes});
        CUDA_CHECK(cudaMemcpy(dres.p, residual.data() + static_cast<std::size_t>(token0) * m.n,
                              static_cast<std::size_t>(tokens) * m.n * 2, cudaMemcpyHostToDevice));
        Tensor in = Tensor(dx.p, DType::BF16, {m.k, t}).slice(1, token0, tokens);
        Tensor out(dres.p, DType::BF16, {m.n, tokens});
        linear_add(in, m.weight, out, policy, arena, nullptr, routes);
        CUDA_CHECK(cudaDeviceSynchronize());
        return download(dres, static_cast<std::size_t>(tokens) * m.n);
    };
    const auto exact = run(LinearPolicy::A16Only, LinearRoutes::Exact, t, 0);
    const auto dual  = run(LinearPolicy::A16Only, LinearRoutes::Q8DualInt8, t, 0);
    // O
    for (const int token : sample_tokens(t)) {
        for (const int row : sample_rows(m.n, {})) {
            double value = 0.0, bound = 0.0;
            m.reference(row, x.data() + static_cast<std::size_t>(token) * m.k, value, bound);
            value += static_cast<double>(__bfloat162float(residual[static_cast<std::size_t>(token) * m.n + row]));
            check_output(__bfloat162float(dual[static_cast<std::size_t>(token) * m.n + row]), value, bound,
                         tag + " row " + std::to_string(row) + " token " + std::to_string(token));
        }
    }
    // C
    check_close_to_exact(dual, exact, tag);
    // I
    if (t >= 42) {
        const auto sub = run(LinearPolicy::A16Only, LinearRoutes::Q8DualInt8, 37, 5);
        check(same_bits(sub, dual, 37 * static_cast<std::size_t>(m.n), 0, 5 * static_cast<std::size_t>(m.n)),
              tag + ": a 37-column sub-call differs from the same columns of the full call");
    }
    // X
    const auto invariant_exact = run(LinearPolicy::A16ColumnInvariant, LinearRoutes::Exact, t, 0);
    const auto invariant_dual  = run(LinearPolicy::A16ColumnInvariant, LinearRoutes::Q8DualInt8, t, 0);
    check(same_bits(invariant_exact, invariant_dual, invariant_exact.size()),
          tag + ": a column-invariant policy took the dual route");
    // W
    check(linear_add_workspace_capacity_bytes(QType::Q8_G32_FP16, m.n, m.k, LinearPolicy::A16Only, 1, t,
                                              LinearRoutes::Q8DualInt8) > 0 &&
              linear_add_workspace_capacity_bytes(QType::Q8_G32_FP16, m.n, m.k, LinearPolicy::A16Only, 1, t) == 0 &&
              linear_add_workspace_capacity_bytes(QType::Q8_G32_FP16, m.n, m.k, LinearPolicy::A16ColumnInvariant, 1, t,
                                                  LinearRoutes::Q8DualInt8) == 0,
          tag + ": workspace bytes");
}

// ---- attn_input_proj [9216, 2048] ---------------------------------------------------------------------------------
void case_attention(const Matrix& m, int t, std::uint32_t seed) {
    const std::string tag = "attn_input_proj [9216,2048] T=" + std::to_string(t);
    const auto x          = random_bf16(static_cast<std::size_t>(t) * m.k, seed, 1.0f);
    Device dx(x.size() * 2);
    upload(dx, x);
    constexpr int kQ = 4096, kK = 512;
    Device dq(static_cast<std::size_t>(kQ) * t * 2), dg(static_cast<std::size_t>(kQ) * t * 2),
        dk(static_cast<std::size_t>(kK) * t * 2), dv(static_cast<std::size_t>(kK) * t * 2);
    struct Out {
        std::vector<__nv_bfloat16> q, gate, k, v;
    };
    const auto run = [&](LinearPolicy policy, LinearRoutes routes, int tokens, int token0) {
        Device scratch(attn_input_proj_workspace_capacity_bytes(QType::Q8_G32_FP16, m.n, m.k, policy, 1, t, routes) + 256);
        WorkspaceArena arena(DeviceSpan{scratch.p, scratch.bytes});
        fill_sentinel(dq, static_cast<std::size_t>(kQ) * t);
        fill_sentinel(dg, static_cast<std::size_t>(kQ) * t);
        fill_sentinel(dk, static_cast<std::size_t>(kK) * t);
        fill_sentinel(dv, static_cast<std::size_t>(kK) * t);
        Tensor in = Tensor(dx.p, DType::BF16, {m.k, t}).slice(1, token0, tokens);
        Tensor q(dq.p, DType::BF16, {kQ, tokens}), gate(dg.p, DType::BF16, {kQ, tokens}),
            k(dk.p, DType::BF16, {kK, tokens}), v(dv.p, DType::BF16, {kK, tokens});
        attn_input_proj(in, m.weight, q, gate, k, v, policy, arena, nullptr, nullptr, routes);
        CUDA_CHECK(cudaDeviceSynchronize());
        return Out{download(dq, static_cast<std::size_t>(kQ) * tokens), download(dg, static_cast<std::size_t>(kQ) * tokens),
                   download(dk, static_cast<std::size_t>(kK) * tokens), download(dv, static_cast<std::size_t>(kK) * tokens)};
    };
    const Out exact = run(LinearPolicy::A16Only, LinearRoutes::Exact, t, 0);
    const Out dual  = run(LinearPolicy::A16Only, LinearRoutes::Q8DualInt8, t, 0);
    // C: no sentinel left in any output
    const auto written = [&](const std::vector<__nv_bfloat16>& v, const char* name) {
        std::size_t unwritten = 0;
        for (const auto e : v) {
            std::uint16_t bits;
            std::memcpy(&bits, &e, 2);
            unwritten += bits == kSentinel;
        }
        check(unwritten == 0, tag + ": " + name + " has " + std::to_string(unwritten) + " unwritten elements");
    };
    written(dual.q, "q"), written(dual.gate, "gate"), written(dual.k, "k"), written(dual.v, "v");
    check_close_to_exact(dual.q, exact.q, tag + " q"), check_close_to_exact(dual.gate, exact.gate, tag + " gate");
    check_close_to_exact(dual.k, exact.k, tag + " k"), check_close_to_exact(dual.v, exact.v, tag + " v");
    // O: the parent's rows [0,4096) q, [4096,4608) k, [4608,8704) gate, [8704,9216) v
    const auto at = [&](int row, int token) -> float {
        if (row < 4096) { return __bfloat162float(dual.q[static_cast<std::size_t>(token) * kQ + row]); }
        if (row < 4608) { return __bfloat162float(dual.k[static_cast<std::size_t>(token) * kK + row - 4096]); }
        if (row < 8704) { return __bfloat162float(dual.gate[static_cast<std::size_t>(token) * kQ + row - 4608]); }
        return __bfloat162float(dual.v[static_cast<std::size_t>(token) * kK + row - 8704]);
    };
    for (const int token : sample_tokens(t)) {
        for (const int row : sample_rows(m.n, {4095, 4096, 4097, 4607, 4608, 4609, 8703, 8704, 8705})) {
            double value = 0.0, bound = 0.0;
            m.reference(row, x.data() + static_cast<std::size_t>(token) * m.k, value, bound);
            check_output(at(row, token), value, bound, tag + " row " + std::to_string(row) + " token " + std::to_string(token));
        }
    }
    // I
    if (t >= 42) {
        const Out sub = run(LinearPolicy::A16Only, LinearRoutes::Q8DualInt8, 37, 5);
        check(same_bits(sub.q, dual.q, 37 * static_cast<std::size_t>(kQ), 0, 5 * static_cast<std::size_t>(kQ)) &&
                  same_bits(sub.gate, dual.gate, 37 * static_cast<std::size_t>(kQ), 0, 5 * static_cast<std::size_t>(kQ)) &&
                  same_bits(sub.k, dual.k, 37 * static_cast<std::size_t>(kK), 0, 5 * static_cast<std::size_t>(kK)) &&
                  same_bits(sub.v, dual.v, 37 * static_cast<std::size_t>(kK), 0, 5 * static_cast<std::size_t>(kK)),
              tag + ": a 37-column sub-call differs from the same columns of the full call");
    }
    // X
    const Out ie = run(LinearPolicy::A16ColumnInvariant, LinearRoutes::Exact, t, 0);
    const Out id = run(LinearPolicy::A16ColumnInvariant, LinearRoutes::Q8DualInt8, t, 0);
    check(same_bits(ie.q, id.q, ie.q.size()) && same_bits(ie.gate, id.gate, ie.gate.size()) &&
              same_bits(ie.k, id.k, ie.k.size()) && same_bits(ie.v, id.v, ie.v.size()),
          tag + ": a column-invariant policy took the dual route");
    // W
    check(attn_input_proj_workspace_capacity_bytes(QType::Q8_G32_FP16, m.n, m.k, LinearPolicy::A16Only, 1, t,
                                                   LinearRoutes::Q8DualInt8) > 0 &&
              attn_input_proj_workspace_capacity_bytes(QType::Q8_G32_FP16, m.n, m.k, LinearPolicy::A16Only, 1, t) == 0,
          tag + ": workspace bytes");
}

// ---- gdn_input_proj [12288, 2048] and [18432, 3072] ---------------------------------------------------------------
void case_gdn(const Matrix& m, int kQkv, int t, std::uint32_t seed) {
    const std::string tag = "gdn_input_proj [" + std::to_string(m.n) + "," + std::to_string(m.k) + "] T=" + std::to_string(t);
    const auto x          = random_bf16(static_cast<std::size_t>(t) * m.k, seed, 1.0f);
    Device dx(x.size() * 2);
    upload(dx, x);
    const int kZ = m.n - kQkv;
    Device dqkv(static_cast<std::size_t>(kQkv) * t * 2), dz(static_cast<std::size_t>(kZ) * t * 2);
    struct Out {
        std::vector<__nv_bfloat16> qkv, z;
    };
    const auto run = [&](LinearPolicy policy, LinearRoutes routes, int tokens, int token0) {
        Device scratch(gdn_input_proj_workspace_capacity_bytes(QType::Q8_G32_FP16, m.n, m.k, policy, 1, t, routes) + 256);
        WorkspaceArena arena(DeviceSpan{scratch.p, scratch.bytes});
        fill_sentinel(dqkv, static_cast<std::size_t>(kQkv) * t);
        fill_sentinel(dz, static_cast<std::size_t>(kZ) * t);
        Tensor in = Tensor(dx.p, DType::BF16, {m.k, t}).slice(1, token0, tokens);
        Tensor qkv(dqkv.p, DType::BF16, {kQkv, tokens}), z(dz.p, DType::BF16, {kZ, tokens});
        gdn_input_proj(in, m.weight, qkv, z, policy, arena, nullptr, routes);
        CUDA_CHECK(cudaDeviceSynchronize());
        return Out{download(dqkv, static_cast<std::size_t>(kQkv) * tokens), download(dz, static_cast<std::size_t>(kZ) * tokens)};
    };
    const Out exact = run(LinearPolicy::A16Only, LinearRoutes::Exact, t, 0);
    const Out dual  = run(LinearPolicy::A16Only, LinearRoutes::Q8DualInt8, t, 0);
    check_close_to_exact(dual.qkv, exact.qkv, tag + " qkv"), check_close_to_exact(dual.z, exact.z, tag + " z");
    const auto at = [&](int row, int token) -> float {
        return row < kQkv ? __bfloat162float(dual.qkv[static_cast<std::size_t>(token) * kQkv + row])
                          : __bfloat162float(dual.z[static_cast<std::size_t>(token) * kZ + row - kQkv]);
    };
    for (const int token : sample_tokens(t)) {
        for (const int row : sample_rows(m.n, {kQkv - 1, kQkv, kQkv + 1})) {
            double value = 0.0, bound = 0.0;
            m.reference(row, x.data() + static_cast<std::size_t>(token) * m.k, value, bound);
            check_output(at(row, token), value, bound, tag + " row " + std::to_string(row) + " token " + std::to_string(token));
        }
    }
    if (t >= 42) {
        const Out sub = run(LinearPolicy::A16Only, LinearRoutes::Q8DualInt8, 37, 5);
        check(same_bits(sub.qkv, dual.qkv, 37 * static_cast<std::size_t>(kQkv), 0, 5 * static_cast<std::size_t>(kQkv)) &&
                  same_bits(sub.z, dual.z, 37 * static_cast<std::size_t>(kZ), 0, 5 * static_cast<std::size_t>(kZ)),
              tag + ": a 37-column sub-call differs from the same columns of the full call");
        // A request resumed from the prefix cache computes one prompt column alone.
        const Out one = run(LinearPolicy::A16Only, LinearRoutes::Q8DualInt8, 1, t - 1);
        check(same_bits(one.qkv, dual.qkv, kQkv, 0, (t - 1) * static_cast<std::size_t>(kQkv)) &&
                  same_bits(one.z, dual.z, kZ, 0, (t - 1) * static_cast<std::size_t>(kZ)),
              tag + ": the last column alone differs from the full call");
    }
    const Out ie = run(LinearPolicy::A16ColumnInvariant, LinearRoutes::Exact, t, 0);
    const Out id = run(LinearPolicy::A16ColumnInvariant, LinearRoutes::Q8DualInt8, t, 0);
    check(same_bits(ie.qkv, id.qkv, ie.qkv.size()) && same_bits(ie.z, id.z, ie.z.size()),
          tag + ": a column-invariant policy took the dual route");
    check(gdn_input_proj_workspace_capacity_bytes(QType::Q8_G32_FP16, m.n, m.k, LinearPolicy::A16Only, 1, t,
                                                  LinearRoutes::Q8DualInt8) > 0 &&
              gdn_input_proj_workspace_capacity_bytes(QType::Q8_G32_FP16, m.n, m.k, LinearPolicy::A16Only, 1, t) == 0,
          tag + ": workspace bytes");
}

} // namespace

INFERNIX_OP_TEST(q8_dual_int8_routes) {
    const Matrix out_proj(2048, 4096, 20261216);
    const Matrix attention(9216, 2048, 20261217);
    const Matrix gdn(12288, 2048, 20261218);
    const Matrix gdp(18432, 3072, 20261220);
    std::uint32_t seed = 7001;
    // Verification and drafting widths (1-16), a partial token tile, a prompt chunk and a wide call.
    for (const int t : {1, 2, 5, 8, 16, 37, 300, 2048}) {
        case_linear_add(out_proj, t, seed++);
        case_attention(attention, t, seed++);
        case_gdn(gdn, 8192, t, seed++);
        case_gdn(gdp, 16896, t, seed++);
    }
    if (failures == 0) { std::printf("PASS q8-dual-int8 routes (linear_add, attn_input_proj, gdn_input_proj)\n"); }
    return failures == 0 ? 0 : 1;
}
