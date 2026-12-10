// The GDN causal convolution fused into the q8-dual-int8 projection's epilogue (ops/gdn_input_proj/q8/q8_gdn_conv_prefill.cuh)
// at Qwen4-35B-A3B's Q8 [12288, 2048] parent, both limb counts.
//
// The fused result is the composed route's, bit for bit: the production GEMM into the BF16 qkv and z, then
// ops::causal_conv1d_silu_split over qkv (its q, k, v and new state). Criteria, fixed before the first run:
//   E  q, k, v, z and the conv state equal, bit for bit, the composed route's, from a nonzero incoming state with the
//      state updated in place (as the model calls it), at widths 1, 2, 3, 37, 300, 2000 and 4,096, on the GEMM planner's
//      tiling and on forced tail tilings (all tail, a short tail, a long one) that put seams at 32-token tiles; and the
//      same with an Inf in one token (NaN in its outputs and the next three);
//   O  an FP64 evaluation of the convolution and SiLU over the BF16 projection the composed GEMM wrote (the convolution's
//      represented inputs) and the incoming state: every q/k/v value within 0.5 BF16 ulp of the ideal plus 2^-20 of
//      sum |w x| + |ideal| (the FP32 four-tap sum and the SiLU's exp and division), the new state exactly the last
//      three projected values.
//   L  with a LoRA term (two limbs): the composed adapter route (the GEMM, lora_term_add on qkv and z, the convolution)
//      bit for bit, as verify_lora_cases describes.
// --bench: CUDA-event timings of the composed route against the fused one at 4,096 and 2,048 columns, arms rotated over
// five rounds, the first round discarded; and the same with a rank-32 LoRA term.

#include "ops/op_family.h"

#include "core/device.h"
#include "core/tensor.h"
#include "infernix/ops/causal_conv1d_silu.h"
#include "infernix/ops/lora_term_add.h"
#include "ops/gdn_input_proj/q8/q8_gdn_conv_prefill.h"
#include "ops/linear/common/epilogue.cuh"
#include "ops/linear/common/output.cuh"
#include "ops/linear/q8/q8_dual_int8_encode.cuh"
#include "ops/linear/q8/q8_dual_int8_linear.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <utility>
#include <string>
#include <vector>

namespace {

using namespace infernix;
using namespace infernix::ops::detail;

constexpr int kN = 12288, kK = 2048, kC = 8192, kMaxT = 4096;

int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

double bf16_ulp(double v) {
    const double a = std::fabs(v);
    if (a == 0.0) return std::ldexp(1.0, -133);
    int e = 0;
    std::frexp(a, &e);
    return std::ldexp(1.0, e - 8);
}

struct Problem {
    std::int8_t* dq        = nullptr;
    __half* ds             = nullptr;
    __nv_bfloat16* dx      = nullptr; // [kMaxT][kK]
    __nv_bfloat16* dconv   = nullptr; // [4][kC]
    __nv_bfloat16* dstate0 = nullptr; // [3][kC], the incoming state
    std::vector<__nv_bfloat16> x, conv, state0;
};

Problem make_problem(std::uint32_t seed) {
    Problem p;
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_int_distribution<int> qd(-127, 127);
    std::vector<std::int8_t> q(static_cast<std::size_t>(kN) * kK);
    std::vector<__half> s(static_cast<std::size_t>(kN) * (kK / 32));
    for (auto& v : q) v = static_cast<std::int8_t>(qd(rng));
    // Scales that put the projected values at O(1) to O(10) so the SiLU sees both its tails.
    for (auto& v : s) v = __float2half(std::ldexp(0.5f + 0.5f * std::fabs(nd(rng)), -10));
    p.x.resize(static_cast<std::size_t>(kMaxT) * kK);
    for (auto& v : p.x) v = __float2bfloat16_rn(nd(rng));
    p.conv.resize(static_cast<std::size_t>(4) * kC);
    for (auto& v : p.conv) v = __float2bfloat16_rn(nd(rng) * 0.5f);
    p.state0.resize(static_cast<std::size_t>(3) * kC);
    for (auto& v : p.state0) v = __float2bfloat16_rn(nd(rng) * 3.0f);
    CUDA_CHECK(cudaMalloc(&p.dq, q.size()));
    CUDA_CHECK(cudaMalloc(&p.ds, s.size() * 2));
    CUDA_CHECK(cudaMalloc(&p.dx, p.x.size() * 2));
    CUDA_CHECK(cudaMalloc(&p.dconv, p.conv.size() * 2));
    CUDA_CHECK(cudaMalloc(&p.dstate0, p.state0.size() * 2));
    CUDA_CHECK(cudaMemcpy(p.dq, q.data(), q.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(p.ds, s.data(), s.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(p.dx, p.x.data(), p.x.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(p.dconv, p.conv.data(), p.conv.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(p.dstate0, p.state0.data(), p.state0.size() * 2, cudaMemcpyHostToDevice));
    return p;
}

void free_problem(Problem& p) { cudaFree(p.dq), cudaFree(p.ds), cudaFree(p.dx), cudaFree(p.dconv), cudaFree(p.dstate0); }

Q8LinearOperands operands(const Problem& p, int tokens) {
    return {p.dx, reinterpret_cast<const std::uint8_t*>(p.dq), reinterpret_cast<const std::uint8_t*>(p.ds), kN, kK, tokens, kK};
}

// One call's buffers (capacity kMaxT tokens).
struct Buffers {
    __nv_bfloat16 *qkv, *z, *q, *k, *v, *state, *state2;
    void* workspace;
    std::size_t workspace_bytes;
};

Buffers make_buffers() {
    Buffers b{};
    const std::size_t t = kMaxT;
    CUDA_CHECK(cudaMalloc(&b.qkv, t * kC * 2));
    CUDA_CHECK(cudaMalloc(&b.z, t * 4096 * 2));
    CUDA_CHECK(cudaMalloc(&b.q, t * 2048 * 2));
    CUDA_CHECK(cudaMalloc(&b.k, t * 2048 * 2));
    CUDA_CHECK(cudaMalloc(&b.v, t * 4096 * 2));
    CUDA_CHECK(cudaMalloc(&b.state, 3 * kC * 2));
    CUDA_CHECK(cudaMalloc(&b.state2, 3 * kC * 2));
    // Large enough for any tiling of kMaxT tokens: the planes and the rim of one slot a 32-token tile.
    b.workspace_bytes = q8_dual_int8_planes_bytes(kK, kMaxT, 2) + 256 + (kMaxT / 32 + 2) * 6 * kC * 2 + 4096;
    CUDA_CHECK(cudaMalloc(&b.workspace, b.workspace_bytes));
    return b;
}

void free_buffers(Buffers& b) { cudaFree(b.qkv), cudaFree(b.z), cudaFree(b.q), cudaFree(b.k), cudaFree(b.v), cudaFree(b.state), cudaFree(b.state2), cudaFree(b.workspace); }

void poison(Buffers& b, int t) {
    CUDA_CHECK(cudaMemset(b.qkv, 0xFF, static_cast<std::size_t>(t) * kC * 2));
    CUDA_CHECK(cudaMemset(b.z, 0xFF, static_cast<std::size_t>(t) * 4096 * 2));
    CUDA_CHECK(cudaMemset(b.q, 0xFF, static_cast<std::size_t>(t) * 2048 * 2));
    CUDA_CHECK(cudaMemset(b.k, 0xFF, static_cast<std::size_t>(t) * 2048 * 2));
    CUDA_CHECK(cudaMemset(b.v, 0xFF, static_cast<std::size_t>(t) * 4096 * 2));
}

void reset_state(const Problem& p, Buffers& b) {
    CUDA_CHECK(cudaMemcpy(b.state, p.dstate0, 3 * kC * 2, cudaMemcpyDeviceToDevice));
}

// The composed route: encode, the production GEMM into qkv and z, causal_conv1d_silu_split in place on the state.
template <int Limbs>
void run_composed(const Problem& p, Buffers& b, int t, cudaStream_t s) {
    const Q8DualInt8Planes planes = carve_q8_dual_int8_planes(b.workspace, kK, t, Limbs);
    launch_q8_dual_int8_encode<Limbs>(p.dx, kK, kK, t, planes, s);
    launch_q8_dual_int8_linear<Limbs>(operands(p, t), planes.view(), LinearBf16SegmentedOutput<8192, 4096>{b.qkv, b.z},
                                      LinearIdentityEpilogue{}, s);
    Tensor qkv(b.qkv, DType::BF16, {kC, t}), conv(p.dconv, DType::BF16, {kC, 4}), state(b.state, DType::BF16, {kC, 3});
    Tensor q(b.q, DType::BF16, {2048, t}), k(b.k, DType::BF16, {2048, t}), v(b.v, DType::BF16, {4096, t});
    ops::causal_conv1d_silu_split(qkv, conv, state, state, q, k, v, s);
}

template <int Limbs>
void run_fused(const Problem& p, Buffers& b, int t, int forced_tail, cudaStream_t s) {
    q8_gdn_conv_prefill(operands(p, t), Limbs, {p.dconv, b.state, b.state, b.q, b.k, b.v, b.z}, b.workspace,
                        b.workspace_bytes, s, forced_tail);
}

template <class T>
std::vector<T> download(const T* d, std::size_t count) {
    std::vector<T> h(count);
    CUDA_CHECK(cudaMemcpy(h.data(), d, count * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}

struct Result {
    std::vector<__nv_bfloat16> q, k, v, z, state, qkv;
};

Result snapshot(const Buffers& b, int t, bool with_qkv) {
    Result r;
    r.q     = download(b.q, static_cast<std::size_t>(t) * 2048);
    r.k     = download(b.k, static_cast<std::size_t>(t) * 2048);
    r.v     = download(b.v, static_cast<std::size_t>(t) * 4096);
    r.z     = download(b.z, static_cast<std::size_t>(t) * 4096);
    r.state = download(b.state, 3 * kC);
    if (with_qkv) r.qkv = download(b.qkv, static_cast<std::size_t>(t) * kC);
    return r;
}

template <class T>
std::size_t differing(const std::vector<T>& a, const std::vector<T>& b) {
    std::size_t n = 0;
    for (std::size_t i = 0; i < a.size(); ++i) n += std::memcmp(&a[i], &b[i], sizeof(T)) != 0;
    return n;
}

// O: the FP64 convolution of the composed route's BF16 projection.
void check_oracle(const Problem& p, const Result& composed, const Result& fused, int t, const std::string& tag) {
    const auto bits = [](__nv_bfloat16 v) { return static_cast<double>(__bfloat162float(v)); };
    double worst = 0;
    std::size_t checked = 0;
    for (int c = 0; c < kC; c += (c < 64 ? 1 : 37)) {
        for (int tok = 0; tok < t; ++tok) {
            double sum = 0, abs_sum = 0;
            for (int j = 0; j < 4; ++j) {
                const int u = tok - 3 + j;
                const double x = u < 0 ? bits(p.state0[static_cast<std::size_t>(3 + u) * kC + c])
                                       : bits(composed.qkv[static_cast<std::size_t>(u) * kC + c]);
                const double w = bits(p.conv[static_cast<std::size_t>(j) * kC + c]);
                sum += w * x, abs_sum += std::fabs(w * x);
            }
            const double ideal = sum / (1.0 + std::exp(-sum));
            const __nv_bfloat16 got_bf =
                c < 2048 ? fused.q[static_cast<std::size_t>(tok) * 2048 + c]
                         : c < 4096 ? fused.k[static_cast<std::size_t>(tok) * 2048 + c - 2048]
                                    : fused.v[static_cast<std::size_t>(tok) * 4096 + c - 4096];
            const double got   = bits(got_bf);
            const double bound = 0.5 * bf16_ulp(ideal) + std::ldexp(abs_sum + std::fabs(ideal), -20);
            worst = std::max(worst, std::fabs(got - ideal) / bound);
            ++checked;
        }
    }
    check(worst <= 1.0, tag + " O: a convolution output is outside its bound (worst " + std::to_string(worst) + " of the bound)");
    // The new state: the last three projected values (the incoming state's for a shorter call), exactly.
    bool state_ok = true;
    for (int s = 0; s < 3; ++s) {
        const int u = t - 3 + s;
        for (int c = 0; c < kC; ++c) {
            const __nv_bfloat16 want = u < 0 ? p.state0[static_cast<std::size_t>(3 + u) * kC + c]
                                             : composed.qkv[static_cast<std::size_t>(u) * kC + c];
            state_ok = state_ok && std::memcmp(&want, &fused.state[static_cast<std::size_t>(s) * kC + c], 2) == 0;
        }
    }
    check(state_ok, tag + " O: the new state is not the last three projected values");
    std::printf("%s: oracle worst %.3f of its bound over %zu outputs\n", tag.c_str(), worst, checked);
}

template <int Limbs>
void verify(const Problem& p, Buffers& b, int t, int forced_tail, bool inf_token, bool oracle) {
    const std::string tag = std::string("[") + std::to_string(Limbs) + " limb, T " + std::to_string(t) + ", tail " +
                            (forced_tail < 0 ? "planner" : std::to_string(forced_tail)) + (inf_token ? ", Inf" : "") + "]";
    cudaStream_t s = nullptr;
    const std::size_t inf_at = static_cast<std::size_t>(std::min(40, t - 1)) * kK + 77;
    __nv_bfloat16 saved{};
    if (inf_token) {
        CUDA_CHECK(cudaMemcpy(&saved, p.dx + inf_at, 2, cudaMemcpyDeviceToHost));
        const __nv_bfloat16 inf = __float2bfloat16_rn(INFINITY);
        CUDA_CHECK(cudaMemcpy(p.dx + inf_at, &inf, 2, cudaMemcpyHostToDevice));
    }
    poison(b, t);
    reset_state(p, b);
    run_composed<Limbs>(p, b, t, s);
    CUDA_CHECK(cudaDeviceSynchronize());
    const Result composed = snapshot(b, t, true);
    poison(b, t);
    reset_state(p, b);
    run_fused<Limbs>(p, b, t, forced_tail, s);
    CUDA_CHECK(cudaDeviceSynchronize());
    const Result fused = snapshot(b, t, false);
    // The disjoint-state form: the incoming state is left as it was and the outgoing one equals the in-place result.
    reset_state(p, b);
    q8_gdn_conv_prefill(operands(p, t), Limbs, {p.dconv, b.state, b.state2, b.q, b.k, b.v, b.z}, b.workspace, b.workspace_bytes,
                        s, forced_tail);
    CUDA_CHECK(cudaDeviceSynchronize());
    check(differing(download(b.state2, 3 * kC), fused.state) == 0 &&
              differing(download(b.state, 3 * kC), download(p.dstate0, 3 * kC)) == 0,
          tag + " E: the disjoint-state form differs");
    if (inf_token) CUDA_CHECK(cudaMemcpy(p.dx + inf_at, &saved, 2, cudaMemcpyHostToDevice));
    const std::size_t dq = differing(composed.q, fused.q), dk = differing(composed.k, fused.k),
                      dv = differing(composed.v, fused.v), dz = differing(composed.z, fused.z),
                      ds = differing(composed.state, fused.state);
    check(dq + dk + dv + dz + ds == 0,
          tag + " E: fused differs from the composed route (q " + std::to_string(dq) + ", k " + std::to_string(dk) + ", v " +
              std::to_string(dv) + ", z " + std::to_string(dz) + ", state " + std::to_string(ds) + " values)");
    if (oracle && !inf_token) check_oracle(p, composed, fused, t, tag);
}

template <int Limbs>
void verify_widths(const Problem& p, Buffers& b) {
    for (const int t : {1, 2, 3, 37, 300, 2000, 4096}) verify<Limbs>(p, b, t, -1, false, t <= 2000 || Limbs == 2);
    // Forced tilings: all 32-token tiles; a short tail; a long one; a partial last 32 tile after large tiles.
    for (const auto [t, tail] : {std::pair{1, 1}, std::pair{3, 3}, std::pair{37, 37}, std::pair{300, 300}, std::pair{300, 172},
                                 std::pair{2000, 464}, std::pair{4096, 4096}, std::pair{4096, 1024}, std::pair{1000, 232}}) {
        verify<Limbs>(p, b, t, tail, false, t <= 300);
    }
    verify<Limbs>(p, b, 300, -1, true, false);
    verify<Limbs>(p, b, 300, 172, true, false);
}

// L: a LoRA term of the parent's rows after the projection's rounding (two limbs, the Op's `lora`): the composed route
// with lora_term_add on qkv and z between the GEMM and the convolution, bit for bit (q, k, v, z and the state), on the
// planner's tilings and forced ones, ranks 16, 32 and 64 (kLoraRoundedMaxRank; a wider adapter is not registered),
// the q/k/v and z modules in two segments of their own U slots and scales or q/k/v unadapted, and with an Inf token.
struct LoraCase {
    const char* name;
    int rank;
    bool qkv_adapted;
};

struct LoraTerm {
    __nv_bfloat16* b = nullptr; // [kN][rank]
    __nv_bfloat16* u = nullptr; // [kMaxT][2 rank]: slot 0 the q/k/v module's, slot 1 z's
    ops::LoraAddend addend{};
    static constexpr float kQkvScale = 2.0F, kZScale = 0.5F;
};

LoraTerm make_lora(const LoraCase& c, std::uint32_t seed) {
    LoraTerm term;
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> bd(-0.05F, 0.05F), ud(-3.0F, 3.0F);
    std::vector<__nv_bfloat16> b(static_cast<std::size_t>(kN) * c.rank), u(static_cast<std::size_t>(kMaxT) * 2 * c.rank);
    for (auto& v : b) v = __float2bfloat16_rn(bd(rng));
    for (auto& v : u) v = __float2bfloat16_rn(ud(rng));
    CUDA_CHECK(cudaMalloc(&term.b, b.size() * 2));
    CUDA_CHECK(cudaMalloc(&term.u, u.size() * 2));
    CUDA_CHECK(cudaMemcpy(term.b, b.data(), b.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(term.u, u.data(), u.size() * 2, cudaMemcpyHostToDevice));
    ops::LoraAddend& a = term.addend;
    a.b                = term.b;
    a.rank             = c.rank;
    a.u                = term.u;
    a.u_rows           = 2 * c.rank;
    a.segments         = 2;
    a.segment[0]       = {kC, c.qkv_adapted ? 0 : -1, c.qkv_adapted ? LoraTerm::kQkvScale : 0.0F};
    a.segment[1]       = {kN, c.rank, LoraTerm::kZScale};
    return term;
}

void verify_lora(const Problem& p, Buffers& b, const LoraCase& c, const LoraTerm& term, int t, int forced_tail,
                 bool inf_token) {
    const std::string tag = std::string("[LoRA ") + c.name + ", T " + std::to_string(t) + ", tail " +
                            (forced_tail < 0 ? "planner" : std::to_string(forced_tail)) + (inf_token ? ", Inf" : "") + "]";
    cudaStream_t s = nullptr;
    const std::size_t inf_at = static_cast<std::size_t>(std::min(40, t - 1)) * kK + 77;
    __nv_bfloat16 saved{};
    if (inf_token) {
        CUDA_CHECK(cudaMemcpy(&saved, p.dx + inf_at, 2, cudaMemcpyDeviceToHost));
        const __nv_bfloat16 inf = __float2bfloat16_rn(INFINITY);
        CUDA_CHECK(cudaMemcpy(p.dx + inf_at, &inf, 2, cudaMemcpyHostToDevice));
    }
    // Composed: the GEMM, lora_term_add on qkv and z, then the convolution.
    poison(b, t);
    reset_state(p, b);
    {
        const Q8DualInt8Planes planes = carve_q8_dual_int8_planes(b.workspace, kK, t, 2);
        launch_q8_dual_int8_encode<2>(p.dx, kK, kK, t, planes, s);
        launch_q8_dual_int8_linear<2>(operands(p, t), planes.view(), LinearBf16SegmentedOutput<8192, 4096>{b.qkv, b.z},
                                      LinearIdentityEpilogue{}, s);
        ops::LoraTermArgs args{};
        args.columns = t;
        args.rank    = c.rank;
        const auto* bb = reinterpret_cast<const std::uint16_t*>(term.b);
        const auto* uu = reinterpret_cast<const std::uint16_t*>(term.u);
        if (c.qkv_adapted) {
            args.targets[args.count++] = {.b = bb, .u = uu, .y = b.qkv, .rows = kC, .y_stride = kC,
                                          .scale = LoraTerm::kQkvScale, .u_stride = 2 * c.rank};
        }
        args.targets[args.count++] = {.b = bb + static_cast<std::size_t>(kC) * c.rank, .u = uu + c.rank, .y = b.z,
                                      .rows = 4096, .y_stride = 4096, .scale = LoraTerm::kZScale, .u_stride = 2 * c.rank};
        ops::lora_term_add(args, s);
        Tensor qkv(b.qkv, DType::BF16, {kC, t}), conv(p.dconv, DType::BF16, {kC, 4}), state(b.state, DType::BF16, {kC, 3});
        Tensor q(b.q, DType::BF16, {2048, t}), k(b.k, DType::BF16, {2048, t}), v(b.v, DType::BF16, {4096, t});
        ops::causal_conv1d_silu_split(qkv, conv, state, state, q, k, v, s);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    const Result composed = snapshot(b, t, false);
    poison(b, t);
    reset_state(p, b);
    q8_gdn_conv_prefill(operands(p, t), 2, {p.dconv, b.state, b.state, b.q, b.k, b.v, b.z}, b.workspace,
                        b.workspace_bytes, s, forced_tail, &term.addend);
    CUDA_CHECK(cudaDeviceSynchronize());
    const Result fused = snapshot(b, t, false);
    if (inf_token) CUDA_CHECK(cudaMemcpy(p.dx + inf_at, &saved, 2, cudaMemcpyHostToDevice));
    const std::size_t dq = differing(composed.q, fused.q), dk = differing(composed.k, fused.k),
                      dv = differing(composed.v, fused.v), dz = differing(composed.z, fused.z),
                      ds = differing(composed.state, fused.state);
    check(dq + dk + dv + dz + ds == 0,
          tag + " L: fused differs from the composed route (q " + std::to_string(dq) + ", k " + std::to_string(dk) +
              ", v " + std::to_string(dv) + ", z " + std::to_string(dz) + ", state " + std::to_string(ds) + " values)");
    // The term moved the outputs (a check that the comparison is not of two unadapted calls).
    if (!inf_token && t == 300 && forced_tail < 0) {
        poison(b, t);
        reset_state(p, b);
        run_fused<2>(p, b, t, -1, s);
        CUDA_CHECK(cudaDeviceSynchronize());
        const Result plain = snapshot(b, t, false);
        check(differing(plain.z, fused.z) > 0 && (!c.qkv_adapted || differing(plain.q, fused.q) > 0),
              tag + " L: the term changed no output");
        check(c.qkv_adapted || differing(plain.q, fused.q) + differing(plain.k, fused.k) +
                                       differing(plain.v, fused.v) + differing(plain.state, fused.state) ==
                                   0,
              tag + " L: an unadapted q/k/v segment changed");
    }
}

void verify_lora_cases(const Problem& p, Buffers& b) {
    const LoraCase cases[] = {{"rank 16", 16, true}, {"rank 32", 32, true}, {"rank 64", 64, true},
                              {"rank 32, q/k/v unadapted", 32, false}};
    std::uint32_t seed = 20261210;
    for (const LoraCase& c : cases) {
        LoraTerm term = make_lora(c, seed++);
        for (const int t : {1, 2, 37, 300, 2000, 4096}) verify_lora(p, b, c, term, t, -1, false);
        for (const auto [t, tail] : {std::pair{300, 172}, std::pair{2000, 464}, std::pair{4096, 1024}, std::pair{37, 37}}) {
            verify_lora(p, b, c, term, t, tail, false);
        }
        verify_lora(p, b, c, term, 300, -1, true);
        cudaFree(term.b), cudaFree(term.u);
    }
    std::printf("L: LoRA after the rounding checked (%zu cases)\n", std::size(cases));
}

// The timings.
struct Arm {
    const char* name;
    std::function<void()> run;
};

void bench(const Problem& p, Buffers& b, int t, int limbs) {
    cudaStream_t s = nullptr;
    const Q8DualInt8Planes planes = carve_q8_dual_int8_planes(b.workspace, kK, t, limbs);
    const auto composed = [&] { limbs == 2 ? run_composed<2>(p, b, t, s) : run_composed<1>(p, b, t, s); };
    const auto fused    = [&] { limbs == 2 ? run_fused<2>(p, b, t, -1, s) : run_fused<1>(p, b, t, -1, s); };
    const auto encode   = [&] {
        limbs == 2 ? launch_q8_dual_int8_encode<2>(p.dx, kK, kK, t, planes, s) : launch_q8_dual_int8_encode<1>(p.dx, kK, kK, t, planes, s);
    };
    const auto gemm = [&] {
        const auto out = LinearBf16SegmentedOutput<8192, 4096>{b.qkv, b.z};
        limbs == 2 ? launch_q8_dual_int8_linear<2>(operands(p, t), planes.view(), out, LinearIdentityEpilogue{}, s)
                   : launch_q8_dual_int8_linear<1>(operands(p, t), planes.view(), out, LinearIdentityEpilogue{}, s);
    };
    const auto conv = [&] {
        Tensor qkv(b.qkv, DType::BF16, {kC, t}), cw(p.dconv, DType::BF16, {kC, 4}), state(b.state, DType::BF16, {kC, 3});
        Tensor q(b.q, DType::BF16, {2048, t}), k(b.k, DType::BF16, {2048, t}), v(b.v, DType::BF16, {4096, t});
        ops::causal_conv1d_silu_split(qkv, cw, state, state, q, k, v, s);
    };
    reset_state(p, b);
    const Arm arms[] = {{"composed (encode+GEMM+conv)", composed}, {"fused (encode+GEMM+conv epilogue+seams)", fused},
                        {"encode", encode}, {"GEMM (qkv, z)", gemm}, {"conv (split)", conv}};
    constexpr int kArms = 5, kRounds = 5, kCalls = 20;
    float sum[kArms] = {}, lo[kArms], hi[kArms];
    for (int a = 0; a < kArms; ++a) lo[a] = 1e30f, hi[a] = 0;
    for (int r = 0; r < kRounds; ++r) {
        for (int i = 0; i < kArms; ++i) {
            const int a = (i + r) % kArms;
            for (int w = 0; w < 3; ++w) arms[a].run();
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0), cudaEventCreate(&e1);
            cudaEventRecord(e0, s);
            for (int c = 0; c < kCalls; ++c) arms[a].run();
            cudaEventRecord(e1, s);
            CUDA_CHECK(cudaEventSynchronize(e1));
            float ms = 0;
            cudaEventElapsedTime(&ms, e0, e1);
            cudaEventDestroy(e0), cudaEventDestroy(e1);
            const float us = ms * 1000.0f / kCalls;
            if (r > 0) sum[a] += us, lo[a] = std::min(lo[a], us), hi[a] = std::max(hi[a], us);
        }
    }
    std::printf("[%d limb, T %d] (mean of rounds 2-%d; min..max)\n", limbs, t, kRounds);
    for (int a = 0; a < kArms; ++a)
        std::printf("   %-42s %8.1f us  (%.1f..%.1f)\n", arms[a].name, sum[a] / (kRounds - 1), lo[a], hi[a]);
    std::printf("   fused - composed: %+.1f us\n", (sum[1] - sum[0]) / (kRounds - 1));
}

// A rank-32 LoRA term (both segments adapted): the composed adapter route (GEMM, lora_term_add, convolution) against the
// fused one, with the unadapted routes beside them; arms rotated over five rounds, the first discarded.
void bench_lora(const Problem& p, Buffers& b, int t) {
    cudaStream_t s          = nullptr;
    const LoraCase c        = {"rank 32", 32, true};
    LoraTerm term           = make_lora(c, 20261211);
    const auto* bb          = reinterpret_cast<const std::uint16_t*>(term.b);
    const auto* uu          = reinterpret_cast<const std::uint16_t*>(term.u);
    const auto composed_lora = [&] {
        const Q8DualInt8Planes planes = carve_q8_dual_int8_planes(b.workspace, kK, t, 2);
        launch_q8_dual_int8_encode<2>(p.dx, kK, kK, t, planes, s);
        launch_q8_dual_int8_linear<2>(operands(p, t), planes.view(), LinearBf16SegmentedOutput<8192, 4096>{b.qkv, b.z},
                                      LinearIdentityEpilogue{}, s);
        ops::LoraTermArgs args{};
        args.columns               = t;
        args.rank                  = c.rank;
        args.targets[args.count++] = {.b = bb, .u = uu, .y = b.qkv, .rows = kC, .y_stride = kC,
                                      .scale = LoraTerm::kQkvScale, .u_stride = 2 * c.rank};
        args.targets[args.count++] = {.b = bb + static_cast<std::size_t>(kC) * c.rank, .u = uu + c.rank, .y = b.z,
                                      .rows = 4096, .y_stride = 4096, .scale = LoraTerm::kZScale, .u_stride = 2 * c.rank};
        ops::lora_term_add(args, s);
        Tensor qkv(b.qkv, DType::BF16, {kC, t}), conv(p.dconv, DType::BF16, {kC, 4}), state(b.state, DType::BF16, {kC, 3});
        Tensor q(b.q, DType::BF16, {2048, t}), k(b.k, DType::BF16, {2048, t}), v(b.v, DType::BF16, {4096, t});
        ops::causal_conv1d_silu_split(qkv, conv, state, state, q, k, v, s);
    };
    const auto fused_lora = [&] {
        q8_gdn_conv_prefill(operands(p, t), 2, {p.dconv, b.state, b.state, b.q, b.k, b.v, b.z}, b.workspace,
                            b.workspace_bytes, s, -1, &term.addend);
    };
    const auto fused = [&] { run_fused<2>(p, b, t, -1, s); };
    const auto composed = [&] { run_composed<2>(p, b, t, s); };
    reset_state(p, b);
    const Arm arms[] = {{"composed + LoRA (GEMM, term pass, conv)", composed_lora},
                        {"fused + LoRA (term in the epilogue)", fused_lora},
                        {"fused, no adapter", fused},
                        {"composed, no adapter", composed}};
    constexpr int kArms = 4, kRounds = 5, kCalls = 20;
    float sum[kArms] = {}, lo[kArms], hi[kArms];
    for (int a = 0; a < kArms; ++a) lo[a] = 1e30f, hi[a] = 0;
    for (int r = 0; r < kRounds; ++r) {
        for (int i = 0; i < kArms; ++i) {
            const int a = (i + r) % kArms;
            for (int w = 0; w < 3; ++w) arms[a].run();
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0), cudaEventCreate(&e1);
            cudaEventRecord(e0, s);
            for (int k = 0; k < kCalls; ++k) arms[a].run();
            cudaEventRecord(e1, s);
            CUDA_CHECK(cudaEventSynchronize(e1));
            float ms = 0;
            cudaEventElapsedTime(&ms, e0, e1);
            cudaEventDestroy(e0), cudaEventDestroy(e1);
            const float us = ms * 1000.0f / kCalls;
            if (r > 0) sum[a] += us, lo[a] = std::min(lo[a], us), hi[a] = std::max(hi[a], us);
        }
    }
    std::printf("[LoRA rank 32, 2 limb, T %d] (mean of rounds 2-%d; min..max)\n", t, kRounds);
    for (int a = 0; a < kArms; ++a)
        std::printf("   %-42s %8.1f us  (%.1f..%.1f)\n", arms[a].name, sum[a] / (kRounds - 1), lo[a], hi[a]);
    std::printf("   fused + LoRA - composed + LoRA: %+.1f us; fused + LoRA - fused: %+.1f us\n",
                (sum[1] - sum[0]) / (kRounds - 1), (sum[1] - sum[2]) / (kRounds - 1));
    cudaFree(term.b), cudaFree(term.u);
}

} // namespace

INFERNIX_OP_TEST(q8_gdn_conv_prefill) {
    const bool run_bench = argc > 1 && std::string(argv[1]) == "--bench";
    Problem p            = make_problem(20261206);
    Buffers b            = make_buffers();
    if (run_bench) {
        for (const int limbs : {2, 1})
            for (const int t : {4096, 2048}) bench(p, b, t, limbs);
        for (const int t : {4096, 2048}) bench_lora(p, b, t);
    } else {
        verify_widths<2>(p, b);
        verify_widths<1>(p, b);
        verify_lora_cases(p, b);
        if (failures == 0) std::printf("PASS q8-gdn-conv-prefill (bit-identical to the composed route; FP64 oracle)\n");
    }
    free_buffers(b);
    free_problem(p);
    return failures == 0 ? 0 : 1;
}
