// The q8-dual-int8 GEMM (ops/linear/q8/q8_dual_int8*.cuh): Q8G32 weights x activations encoded as two int8 limbs per
// value (Limbs 2: a 16-bit fixed point per 32-value group under a power-of-two scale) or one (Limbs 1: the 8-bit form),
// on int8 tensor cores, into a BF16 output, at Qwen4-35B-A3B's dense prefill shapes. Every check runs the linear route
// (launch_q8_dual_int8_linear: the 8-bit form on the tokens-as-A TMA kernel where rows and K are multiples of 128, else
// the TMA-fed ring; N 260 takes the ring's partial row tile).
//
// Oracle: FP64 sums of the stored weights (int8 code times its FP16 group scale, decoded independently) and either the
// BF16 x as given (ref) or the values the encoding represents (ref_enc: the host's own encoding of x by the rule in
// q8_dual_int8_encode.cuh). Criteria, fixed before the first run:
//   B  every sampled output within 0.5 BF16 ulp of |got| + (K/32 + 3) 2^-23 sum |w x_enc| of ref_enc (the FP32 chain over
//      K's groups, each group's exact integer sum rounded once into f = 256 h + l, times one rounded scale product);
//   X  every sampled output equal, bit for bit, to the host's FP32 evaluation of that arithmetic (exact group sums of
//      the codes and the encoded integers, each rounded once to FP32, times fl(s_g 2^(E_g - top)), fmaf in ascending
//      K, rounded to BF16), both forms: the kernel's accumulator-bias conversion is exact;
//   A  Limbs 2: the RMS error against ref at most that of the current Q8 route (the row-split ring, BF16 MMA over the
//      weights decoded to BF16) on the same outputs (reported for Limbs 1, which is the 8-bit form);
//   I  invariance: a sub-call over tokens [5, 42) (37 tokens: a partial token tile at another offset) gives those
//      tokens the full call's bits; rows past a whole 128-row tile (N = 260) are covered by the shape list;
//   F  a token holding an Inf: NaN in every one of its outputs, every other token's bits unchanged against the call
//      without the Inf, both forms;
//   R  every output of the full call, both forms, equal bit for bit to the ring with its cp.async feed (the
//      hyper-connection down projection's kernel), which X samples only;
//   S  (Windows) the same full call with every TMA launch reading its staged descriptors (the fallback for a misaligned
//      parameter block) gives the same bits;
//   G  [12288, 2048]: the GDN input projection's split output (qkv rows, z rows), and [9856, 2048]: the QSA group's six
//      segments (linear_qsa_group), hold the full call's bits, both forms;
//   adversarial x: a 1000x outlier group, an all-zero group, a group of values near 1e-35 (the exponent clamp at -94), and a
//   token whose values span 2^-20 .. 2^4 inside its groups.
// --bench: CUDA-event timings (warm, 20 calls) of the ring, the linear route at both forms (with and without the dual
// form's encode) and the cp.async-fed ring at 4,096 tokens for the 35B's shapes.

#include "ops/op_family.h"

#include "core/device.h"
#include "ops/linear/common/epilogue.cuh"
#include "ops/linear/common/output.cuh"
#include "ops/linear/common/rowsplit_ring_linear.cuh"
#include "ops/linear/q8/q8_dual_int8_encode.cuh"
#include "ops/linear/q8/q8_dual_int8_linear.cuh"
#include "ops/linear/q8/q8_ring_codec.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace infernix::ops::detail;

int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

float bf16_round(float f) { return __bfloat162float(__float2bfloat16_rn(f)); }
double bf16_ulp(double v) {
    const double a = std::fabs(v);
    if (a == 0.0) return std::ldexp(1.0, -133);
    int e = 0;
    std::frexp(a, &e); // a = m 2^e, m in [0.5, 1)
    return std::ldexp(1.0, e - 8);
}

// The host's encoding of one token's K values (q8_dual_int8_encode.cuh's rule): the represented values.
std::vector<double> host_encode(const std::vector<float>& x, int k, int padded_k, int limbs, bool& finite_all) {
    std::vector<double> out(padded_k, 0.0);
    finite_all = true;
    for (int g = 0; g < padded_k / 32; ++g) {
        float amax = 0.0f;
        bool finite = true;
        for (int i = 0; i < 32; ++i) {
            const int kk = g * 32 + i;
            const float v = kk < k ? x[kk] : 0.0f;
            amax = std::fmax(amax, std::fabs(v));
            finite = finite && std::isfinite(v);
        }
        finite_all = finite_all && finite;
        int E = 0;
        if (finite && amax > 0.0f) {
            std::uint32_t bits;
            std::memcpy(&bits, &amax, 4);
            E = std::max(-94, static_cast<int>((bits >> 23) & 0xFF) - 126);
        }
        const int top = limbs == 2 ? 15 : 7;
        for (int i = 0; i < 32; ++i) {
            const int kk = g * 32 + i;
            const float v = kk < k ? x[kk] : 0.0f;
            long q = finite ? std::lrint(std::ldexp(static_cast<double>(v), top - E)) : 0;
            q = limbs == 2 ? std::max(-32768L, std::min(32767L, q)) : std::max(-128L, std::min(127L, q));
            out[kk] = std::ldexp(static_cast<double>(q), E - top);
        }
    }
    return out;
}

// The host's FP32 evaluation of the GEMM's arithmetic for one output (criterion X).
float host_chain(const std::vector<float>& x, const std::int8_t* q, const __half* s, int k, int limbs) {
    const int top = limbs == 2 ? 15 : 7;
    float acc = 0.0f;
    for (int g = 0; g < k / 32; ++g) {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::fmax(amax, std::fabs(x[g * 32 + i]));
        int E = 0;
        if (amax > 0.0f) {
            std::uint32_t bits;
            std::memcpy(&bits, &amax, 4);
            E = std::max(-94, static_cast<int>((bits >> 23) & 0xFF) - 126);
        }
        std::int64_t sum = 0;
        for (int i = 0; i < 32; ++i) {
            long v = std::lrint(std::ldexp(static_cast<double>(x[g * 32 + i]), top - E));
            v = limbs == 2 ? std::max(-32768L, std::min(32767L, v)) : std::max(-128L, std::min(127L, v));
            sum += static_cast<std::int64_t>(q[g * 32 + i]) * v;
        }
        const float scale = __half2float(s[g]) * std::ldexp(1.0f, E - top);
        acc = std::fma(static_cast<float>(sum), scale, acc);
    }
    return acc;
}

struct Problem {
    int n = 0, k = 0, t = 0;
    std::vector<std::int8_t> q;
    std::vector<__half> s;
    std::vector<__nv_bfloat16> x;
    std::int8_t* dq = nullptr;
    __half* ds = nullptr;
    __nv_bfloat16* dx = nullptr;
};

Problem make_problem(int n, int k, int t, std::uint32_t seed) {
    Problem p;
    p.n = n, p.k = k, p.t = t;
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_int_distribution<int> qd(-127, 127);
    p.q.resize(static_cast<std::size_t>(n) * k);
    p.s.resize(static_cast<std::size_t>(n) * (k / 32));
    p.x.resize(static_cast<std::size_t>(t) * k);
    for (auto& v : p.q) v = static_cast<std::int8_t>(qd(rng));
    for (auto& v : p.s) v = __float2half(std::ldexp(0.5f + 0.5f * std::fabs(nd(rng)), -10));
    for (auto& v : p.x) v = __float2bfloat16_rn(nd(rng));
    const auto set = [&](int tok, int kk, float v) {
        if (tok < t && kk < k) p.x[static_cast<std::size_t>(tok) * k + kk] = __float2bfloat16_rn(v);
    };
    for (int kk = 96; kk < 128; ++kk) set(1, kk, kk == 100 ? 1000.0f : nd(rng));
    for (int kk = 160; kk < 192; ++kk) set(2, kk, 0.0f);
    for (int kk = 32; kk < 64; ++kk) set(6, kk, 1e-35f * nd(rng));
    for (int kk = 0; kk < k; ++kk) set(4, kk, std::ldexp(nd(rng), -(kk % 24)));
    CUDA_CHECK(cudaMalloc(&p.dq, p.q.size()));
    CUDA_CHECK(cudaMalloc(&p.ds, p.s.size() * 2));
    CUDA_CHECK(cudaMalloc(&p.dx, p.x.size() * 2));
    CUDA_CHECK(cudaMemcpy(p.dq, p.q.data(), p.q.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(p.ds, p.s.data(), p.s.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(p.dx, p.x.data(), p.x.size() * 2, cudaMemcpyHostToDevice));
    return p;
}

void free_problem(Problem& p) {
    cudaFree(p.dq), cudaFree(p.ds), cudaFree(p.dx);
}

Q8LinearOperands operands(const Problem& p, const __nv_bfloat16* x, int tokens) {
    return {x, reinterpret_cast<const std::uint8_t*>(p.dq), reinterpret_cast<const std::uint8_t*>(p.ds), p.n, p.k, tokens,
            p.k};
}

// The linear route over tokens [token0, token0 + tokens) into `output`.
template <class Output>
void run_route(const Problem& p, int limbs, int token0, int tokens, Output output, void* planes_mem, cudaStream_t s) {
    const Q8DualInt8Planes planes = carve_q8_dual_int8_planes(planes_mem, p.k, tokens, limbs);
    const __nv_bfloat16* x = p.dx + static_cast<std::size_t>(token0) * p.k;
    if (limbs == 2) launch_q8_dual_int8_encode<2>(x, p.k, p.k, tokens, planes, s);
    else launch_q8_dual_int8_encode<1>(x, p.k, p.k, tokens, planes, s);
    const auto ops = operands(p, x, tokens);
    if (limbs == 2) launch_q8_dual_int8_linear<2>(ops, planes.view(), output, LinearIdentityEpilogue{}, s);
    else launch_q8_dual_int8_linear<1>(ops, planes.view(), output, LinearIdentityEpilogue{}, s);
}

// out [tokens][n]
void run_dual(const Problem& p, int limbs, int token0, int tokens, __nv_bfloat16* out, void* planes_mem, cudaStream_t s) {
    run_route(p, limbs, token0, tokens, LinearBf16Output{out, p.n}, planes_mem, s);
}

// The GEMM of the encoded planes on the cp.async-fed ring, split as the route splits a call (criterion R, --bench).
template <int Limbs>
void run_cp_async_gemm(const Problem& p, const Q8DualInt8Planes& planes, int tokens, __nv_bfloat16* out, cudaStream_t s) {
    const auto ops  = operands(p, p.dx, tokens);
    const int tail  = q8_dual_int8_tail_tokens(p.n, tokens), large = tokens - tail;
    const LinearBf16Output output{out, p.n};
    if (large > 0) launch_q8_dual_int8_tiles<Q8DualInt8Tile, Limbs>(ops, planes.view(), output, LinearIdentityEpilogue{}, 0, large, s);
    if (tail > 0) {
        launch_q8_dual_int8_tiles<Q8DualInt8TailTile, Limbs>(ops, planes.view(), output, LinearIdentityEpilogue{}, large, tail, s);
    }
}

void run_cp_async(const Problem& p, int limbs, __nv_bfloat16* out, void* planes_mem, cudaStream_t s) {
    const Q8DualInt8Planes planes = carve_q8_dual_int8_planes(planes_mem, p.k, p.t, limbs);
    if (limbs == 2) {
        launch_q8_dual_int8_encode<2>(p.dx, p.k, p.k, p.t, planes, s);
        run_cp_async_gemm<2>(p, planes, p.t, out, s);
    } else {
        launch_q8_dual_int8_encode<1>(p.dx, p.k, p.k, p.t, planes, s);
        run_cp_async_gemm<1>(p, planes, p.t, out, s);
    }
}

void run_ring(const Problem& p, __nv_bfloat16* out, cudaStream_t s) {
    launch_rowsplit_ring_linear<Q8RingFormat, RowSplitRingTile128, kRowSplitRingStages, kRowSplitRingProducerWarps>(
        p.dx, Q8RingFormat::Weights{reinterpret_cast<const std::uint8_t*>(p.dq), reinterpret_cast<const std::uint8_t*>(p.ds)},
        p.n, p.k, p.k, p.t, LinearBf16Output{out, p.n}, LinearIdentityEpilogue{}, s);
}

std::vector<__nv_bfloat16> download(const __nv_bfloat16* d, std::size_t count) {
    std::vector<__nv_bfloat16> h(count);
    CUDA_CHECK(cudaMemcpy(h.data(), d, count * 2, cudaMemcpyDeviceToHost));
    return h;
}

bool same_bits(__nv_bfloat16 a, __nv_bfloat16 b) {
    std::uint16_t x, y;
    std::memcpy(&x, &a, 2), std::memcpy(&y, &b, 2);
    return x == y;
}

void verify_shape(int n, int k, int t, std::uint32_t seed) {
    Problem p = make_problem(n, k, t, seed);
    cudaStream_t s = nullptr;
    __nv_bfloat16 *d2, *d1, *dr, *dsub;
    CUDA_CHECK(cudaMalloc(&d2, static_cast<std::size_t>(t) * n * 2));
    CUDA_CHECK(cudaMalloc(&d1, static_cast<std::size_t>(t) * n * 2));
    CUDA_CHECK(cudaMalloc(&dr, static_cast<std::size_t>(t) * n * 2));
    CUDA_CHECK(cudaMalloc(&dsub, static_cast<std::size_t>(t) * n * 2));
    void* planes = nullptr;
    CUDA_CHECK(cudaMalloc(&planes, q8_dual_int8_planes_bytes(k, t, 2)));
    run_dual(p, 2, 0, t, d2, planes, s);
    run_dual(p, 1, 0, t, d1, planes, s);
    run_ring(p, dr, s);
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto h2 = download(d2, static_cast<std::size_t>(t) * n);
    const auto h1 = download(d1, static_cast<std::size_t>(t) * n);
    const auto hr = download(dr, static_cast<std::size_t>(t) * n);
    const std::string tag = "[" + std::to_string(n) + "," + std::to_string(k) + "] x " + std::to_string(t);

    // B and A on sampled outputs (the adversarial tokens first).
    std::mt19937 rng(seed ^ 0x9E3779B9u);
    std::uniform_int_distribution<int> nd(0, n - 1), td(0, t - 1);
    double se2 = 0, se1 = 0, ser = 0, worst2 = 0, worst1 = 0;
    bool exact2 = true, exact1 = true;
    int samples = 0;
    for (int i = 0; i < 3000; ++i) {
        const int row = nd(rng), tok = i < 64 ? i % std::min(t, 8) : td(rng);
        std::vector<float> xs(k);
        for (int kk = 0; kk < k; ++kk) xs[kk] = __bfloat162float(p.x[static_cast<std::size_t>(tok) * k + kk]);
        bool fin2 = true, fin1 = true;
        const auto e2 = host_encode(xs, k, k, 2, fin2);
        const auto e1 = host_encode(xs, k, k, 1, fin1);
        double ref = 0, ref2 = 0, ref1 = 0, abs2 = 0, abs1 = 0;
        for (int kk = 0; kk < k; ++kk) {
            const double w = static_cast<double>(p.q[static_cast<std::size_t>(row) * k + kk]) *
                             static_cast<double>(__half2float(p.s[static_cast<std::size_t>(row) * (k / 32) + kk / 32]));
            ref += w * xs[kk];
            ref2 += w * e2[kk], abs2 += std::fabs(w * e2[kk]);
            ref1 += w * e1[kk], abs1 += std::fabs(w * e1[kk]);
        }
        const double g2 = __bfloat162float(h2[static_cast<std::size_t>(tok) * n + row]);
        const double g1 = __bfloat162float(h1[static_cast<std::size_t>(tok) * n + row]);
        const double gr = __bfloat162float(hr[static_cast<std::size_t>(tok) * n + row]);
        if (!fin2) continue; // no non-finite token here (F covers it)
        const std::int8_t* qr = p.q.data() + static_cast<std::size_t>(row) * k;
        const __half* sr      = p.s.data() + static_cast<std::size_t>(row) * (k / 32);
        exact2 = exact2 && same_bits(h2[static_cast<std::size_t>(tok) * n + row], __float2bfloat16_rn(host_chain(xs, qr, sr, k, 2)));
        exact1 = exact1 && same_bits(h1[static_cast<std::size_t>(tok) * n + row], __float2bfloat16_rn(host_chain(xs, qr, sr, k, 1)));
        const double chain = (k / 32 + 3) * std::ldexp(1.0, -23);
        const double b2 = 0.5 * bf16_ulp(g2) + chain * abs2, b1 = 0.5 * bf16_ulp(g1) + chain * abs1;
        worst2 = std::fmax(worst2, std::fabs(g2 - ref2) / b2);
        worst1 = std::fmax(worst1, std::fabs(g1 - ref1) / b1);
        se2 += (g2 - ref) * (g2 - ref), se1 += (g1 - ref) * (g1 - ref), ser += (gr - ref) * (gr - ref);
        ++samples;
    }
    check(exact2, tag + " X: a dual-int8 output differs from the host's evaluation of its arithmetic");
    check(exact1, tag + " X: an 8-bit output differs from the host's evaluation of its arithmetic");
    check(worst2 <= 1.0, tag + " B: dual-int8 output outside its bound (worst " + std::to_string(worst2) + ")");
    check(worst1 <= 1.0, tag + " B: 8-bit output outside its bound (worst " + std::to_string(worst1) + ")");
    const double rms2 = std::sqrt(se2 / samples), rms1 = std::sqrt(se1 / samples), rmsr = std::sqrt(ser / samples);
    check(rms2 <= rmsr, tag + " A: dual-int8 RMS above the current route's");
    std::printf("%s: bound worst dual %.3f / 8-bit %.3f; RMS vs FP64: dual %.4e, 8-bit %.4e, current %.4e (dual/current %.3f)\n",
                tag.c_str(), worst2, worst1, rms2, rms1, rmsr, rms2 / rmsr);

    // I: sub-calls over tokens [5, 42), and of 1, 2 and 3 tokens (a forced token's or a streamed call's widths), both
    // forms.
    if (t >= 42) {
        for (const int limbs : {2, 1}) {
            const auto& full = limbs == 2 ? h2 : h1;
            for (const auto [first, count] : {std::pair{5, 37}, std::pair{9, 1}, std::pair{10, 2}, std::pair{11, 3}}) {
                run_dual(p, limbs, first, count, dsub, planes, s);
                CUDA_CHECK(cudaDeviceSynchronize());
                const auto hs = download(dsub, static_cast<std::size_t>(count) * n);
                bool same = true;
                for (int tok = 0; tok < count && same; ++tok)
                    for (int row = 0; row < n; ++row)
                        same = same && same_bits(hs[static_cast<std::size_t>(tok) * n + row],
                                                 full[static_cast<std::size_t>(tok + first) * n + row]);
                check(same, tag + " I: a sub-call of " + std::to_string(count) + " tokens changed a token's bits (" +
                                std::to_string(limbs) + " limbs)");
            }
        }
    }

    // R: every output of the full call against the cp.async-fed ring; S: the same call through staged descriptors.
    const auto same_all = [](const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b) {
        for (std::size_t i = 0; i < a.size(); ++i)
            if (!same_bits(a[i], b[i])) return false;
        return true;
    };
    for (const int limbs : {2, 1}) {
        const auto& full = limbs == 2 ? h2 : h1;
        const std::string form = " (" + std::to_string(limbs) + " limbs)";
        run_cp_async(p, limbs, dsub, planes, s);
        CUDA_CHECK(cudaDeviceSynchronize());
        check(same_all(download(dsub, static_cast<std::size_t>(t) * n), full),
              tag + " R: an output differs from the cp.async-fed ring's" + form);
#ifdef _WIN32
        infernix::tma_descriptor_force_staging(true);
        run_dual(p, limbs, 0, t, dsub, planes, s);
        CUDA_CHECK(cudaDeviceSynchronize());
        infernix::tma_descriptor_force_staging(false);
        check(same_all(download(dsub, static_cast<std::size_t>(t) * n), full),
              tag + " S: staged descriptors changed an output" + form);
#endif
        // G: the GDN input projection's split output (rows [0, 8192) into qkv, [8192, 12288) into z; the 8-bit form's
        // paired row stores), the full call's bits.
        if (n == 12288) {
            __nv_bfloat16 *qkv, *z;
            CUDA_CHECK(cudaMalloc(&qkv, static_cast<std::size_t>(t) * 8192 * 2));
            CUDA_CHECK(cudaMalloc(&z, static_cast<std::size_t>(t) * 4096 * 2));
            run_route(p, limbs, 0, t, LinearBf16SegmentedOutput<8192, 4096>{qkv, z}, planes, s);
            CUDA_CHECK(cudaDeviceSynchronize());
            const auto hq = download(qkv, static_cast<std::size_t>(t) * 8192);
            const auto hz = download(z, static_cast<std::size_t>(t) * 4096);
            bool same = true;
            for (int tok = 0; tok < t && same; ++tok)
                for (int row = 0; row < n; ++row) {
                    const auto v = row < 8192 ? hq[static_cast<std::size_t>(tok) * 8192 + row]
                                              : hz[static_cast<std::size_t>(tok) * 4096 + row - 8192];
                    same = same && same_bits(v, full[static_cast<std::size_t>(tok) * n + row]);
                }
            check(same, tag + " G: the split output differs from the full output" + form);
            cudaFree(qkv), cudaFree(z);
        }
        // G: the QSA group projection's six segments ([9856, 2048]: query, gate, key, value, index query, index key;
        // linear_qsa_group's route), the full call's bits.
        if (n == 9856) {
            constexpr int rows[6] = {4096, 4096, 512, 512, 512, 128};
            __nv_bfloat16* seg[6];
            for (int i = 0; i < 6; ++i) CUDA_CHECK(cudaMalloc(&seg[i], static_cast<std::size_t>(t) * rows[i] * 2));
            run_route(p, limbs, 0, t,
                      LinearBf16SegmentedOutput<4096, 4096, 512, 512, 512, 128>{{seg[0], seg[1], seg[2], seg[3], seg[4], seg[5]}},
                      planes, s);
            CUDA_CHECK(cudaDeviceSynchronize());
            bool same = true;
            for (int i = 0, begin = 0; i < 6; begin += rows[i], ++i) {
                const auto h = download(seg[i], static_cast<std::size_t>(t) * rows[i]);
                for (int tok = 0; tok < t && same; ++tok)
                    for (int r = 0; r < rows[i]; ++r)
                        same = same && same_bits(h[static_cast<std::size_t>(tok) * rows[i] + r],
                                                 full[static_cast<std::size_t>(tok) * n + begin + r]);
            }
            check(same, tag + " G: the QSA group's segments differ from the full output" + form);
            for (auto* d : seg) cudaFree(d);
        }
    }

    // F: an Inf in token 3, both forms.
    if (t > 3) {
        const std::size_t at = static_cast<std::size_t>(3) * k + 77;
        const __nv_bfloat16 inf = __float2bfloat16_rn(INFINITY), saved = p.x[at];
        CUDA_CHECK(cudaMemcpy(p.dx + at, &inf, 2, cudaMemcpyHostToDevice));
        for (const int limbs : {2, 1}) {
            const auto& full = limbs == 2 ? h2 : h1;
            run_dual(p, limbs, 0, t, dsub, planes, s);
            CUDA_CHECK(cudaDeviceSynchronize());
            const auto hf = download(dsub, static_cast<std::size_t>(t) * n);
            bool nan_ok = true, others_ok = true;
            for (int tok = 0; tok < t; ++tok)
                for (int row = 0; row < n; ++row) {
                    const auto v = hf[static_cast<std::size_t>(tok) * n + row];
                    if (tok == 3) nan_ok = nan_ok && std::isnan(__bfloat162float(v));
                    else others_ok = others_ok && same_bits(v, full[static_cast<std::size_t>(tok) * n + row]);
                }
            const std::string form = " (" + std::to_string(limbs) + " limbs)";
            check(nan_ok, tag + " F: a non-finite token's output is not NaN" + form);
            check(others_ok, tag + " F: a non-finite token changed another token's outputs" + form);
        }
        CUDA_CHECK(cudaMemcpy(p.dx + at, &saved, 2, cudaMemcpyHostToDevice));
    }
    cudaFree(d2), cudaFree(d1), cudaFree(dr), cudaFree(dsub), cudaFree(planes);
    free_problem(p);
}

void bench_shape(int n, int k, int t) {
    Problem p = make_problem(n, k, t, 7);
    cudaStream_t s = nullptr;
    __nv_bfloat16* out;
    CUDA_CHECK(cudaMalloc(&out, static_cast<std::size_t>(t) * n * 2));
    void* planes = nullptr;
    CUDA_CHECK(cudaMalloc(&planes, q8_dual_int8_planes_bytes(k, t, 2)));
    const Q8DualInt8Planes p2 = carve_q8_dual_int8_planes(planes, k, t, 2), p1 = carve_q8_dual_int8_planes(planes, k, t, 1);
    const auto timed = [&](auto&& fn) {
        for (int i = 0; i < 3; ++i) fn();
        cudaEvent_t a, b;
        cudaEventCreate(&a), cudaEventCreate(&b);
        cudaEventRecord(a, s);
        for (int i = 0; i < 20; ++i) fn();
        cudaEventRecord(b, s);
        CUDA_CHECK(cudaEventSynchronize(b));
        float ms = 0;
        cudaEventElapsedTime(&ms, a, b);
        cudaEventDestroy(a), cudaEventDestroy(b);
        return ms * 1000.0f / 20.0f;
    };
    const LinearBf16Output output{out, n};
    const float ring = timed([&] { run_ring(p, out, s); });
    const float enc2 = timed([&] { launch_q8_dual_int8_encode<2>(p.dx, k, k, t, p2, s); });
    const float enc1 = timed([&] { launch_q8_dual_int8_encode<1>(p.dx, k, k, t, p1, s); });
    const double tf = 2.0 * n * k * t / 1e6;
    std::printf("[%d,%d] x %d: ring %.1f us (%.0f TF); encode dual %.1f us, 8-bit %.1f us\n", n, k, t, ring, tf / ring, enc2,
                enc1);
    const float g2 = timed([&] {
        launch_q8_dual_int8_linear<2>(operands(p, p.dx, t), p2.view(), output, LinearIdentityEpilogue{}, s);
    });
    const float g1 = timed([&] {
        launch_q8_dual_int8_linear<1>(operands(p, p.dx, t), p1.view(), output, LinearIdentityEpilogue{}, s);
    });
    const float c2 = timed([&] { run_cp_async_gemm<2>(p, p2, t, out, s); });
    const float c1 = timed([&] { run_cp_async_gemm<1>(p, p1, t, out, s); });
    std::printf("   dual %.1f us (%.0f TF, %.2fx ring; %.2fx with encode) | 8-bit %.1f us (%.2fx ring)\n", g2, tf / g2,
                ring / g2, ring / (g2 + enc2), g1, ring / g1);
    std::printf("   cp.async-fed ring: dual %.1f us (route %.3fx its time), 8-bit %.1f us (route %.3fx)\n", c2, g2 / c2, c1,
                g1 / c1);
    cudaFree(out), cudaFree(planes);
    free_problem(p);
}

} // namespace

INFERNIX_OP_TEST(q8_dual_int8) {
    const bool bench = argc > 1 && std::string(argv[1]) == "--bench";
    const int shapes[][2] = {{12288, 2048}, {9856, 2048}, {2048, 4096}, {260, 8192}, {8192, 256}, {1024, 2048}, {2048, 512}};
    if (bench) {
        // --bench N K T: one problem only (a profiler's single launch: the production tile, two limbs, after a warm-up).
        if (argc >= 5) {
            const int n = std::atoi(argv[2]), k = std::atoi(argv[3]), t = std::atoi(argv[4]);
            Problem p = make_problem(n, k, t, 7);
            __nv_bfloat16* out;
            CUDA_CHECK(cudaMalloc(&out, static_cast<std::size_t>(t) * n * 2));
            void* planes = nullptr;
            CUDA_CHECK(cudaMalloc(&planes, q8_dual_int8_planes_bytes(k, t, 2)));
            const Q8DualInt8Planes p2 = carve_q8_dual_int8_planes(planes, k, t, 2);
            launch_q8_dual_int8_encode<2>(p.dx, k, k, t, p2, nullptr);
            for (int i = 0; i < 4; ++i) {
                launch_q8_dual_int8_linear<2>(operands(p, p.dx, t), p2.view(), LinearBf16Output{out, n},
                                              LinearIdentityEpilogue{}, nullptr);
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            cudaFree(out), cudaFree(planes);
            free_problem(p);
            return 0;
        }
        for (const auto& sh : shapes) bench_shape(sh[0], sh[1], 4096);
        return 0;
    }
    std::uint32_t seed = 20261205;
    for (const auto& sh : shapes) verify_shape(sh[0], sh[1], sh[0] * sh[1] > 8'000'000 ? 512 : 300, seed++);
    verify_shape(2048, 4096, 4096, seed++); // a full-width call
    if (failures == 0) {
        std::printf("PASS q8-dual-int8 (bound, exact arithmetic, accuracy, invariance, feeds, split output, non-finite)\n");
    }
    return failures == 0 ? 0 : 1;
}
