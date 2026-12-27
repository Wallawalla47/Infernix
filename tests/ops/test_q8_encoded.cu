// The producers of the q8-dual-int8 route's activations (include/infernix/ops/q8_encode.h) against their definition: the
// producer's own Op (gated_rmsnorm, sigmoid_mul, silu_mul) to BF16, then linear() under the route (which encodes that
// result and runs the GEMM). At Qwen4-35B-A3B's shapes: the GDN and QSA output projections [2048, 4096] Q8 (32 rows of
// 128 a token for the gated norm) and the shared expert's down [2048, 512] (silu_mul over the two halves of one
// [1024, T] gate/up projection, strided columns); both forms where the route admits them (two limbs:
// LinearRoutes::Q8DualInt8, K 2,048 or more; one: Q8Int8), both norm gates, widths 1, 2, 37, 300 and 4,096. Criteria,
// fixed before the first run (exact transforms, so exact comparison):
//   P  the planes the producer writes equal, byte for byte, those the route's encode kernel writes from the Op's BF16
//      output (the codes, the group scales and the bad flags of every token);
//   L  linear_q8_encoded's output equals linear()'s, bit for bit;
//   X  the producers leave their inputs unchanged.
// Tokens carry the encoding's edge cases: an outlier group, all-zero rows (an all-zero group), a gate that drives the
// result below the exponent clamp (2^-94), a wide dynamic range inside a group, and tokens holding an Inf or a NaN (the
// planes' bad flag: every code zero, NaN in the token's outputs).
// --bench: CUDA-event timings at 4,096 columns, one limb, of each producer then the GEMM against the Op then linear().

#include "ops/op_family.h"

#include "core/arena.h"
#include "core/device.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "infernix/ops/gated_rmsnorm.h"
#include "infernix/ops/linear.h"
#include "infernix/ops/q8_encode.h"
#include "infernix/ops/sigmoid_mul.h"
#include "infernix/ops/silu_mul.h"
#include "ops/linear/q8/q8_dual_int8_encode.cuh"
#include "ops/op_tester.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace infernix;
using namespace infernix::ops;
using namespace infernix::test;

constexpr int kN = 2048;
constexpr float kEps = 1.0e-6F;

enum class Producer { GatedNorm, SigmoidMul, SiluMul };

int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

template <class T>
T* upload(const std::vector<T>& host) {
    T* device = nullptr;
    CUDA_CHECK(cudaMalloc(&device, host.size() * sizeof(T)));
    CUDA_CHECK(cudaMemcpy(device, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
    return device;
}

template <class T>
std::vector<T> download(const void* device, std::size_t count) {
    std::vector<T> host(count);
    CUDA_CHECK(cudaMemcpy(host.data(), device, count * sizeof(T), cudaMemcpyDeviceToHost));
    return host;
}

void* device_alloc(std::size_t bytes) {
    void* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, bytes));
    return p;
}

struct Q8Matrix {
    Weight weight;
    void* codes  = nullptr;
    void* scales = nullptr;
};

Q8Matrix make_weight(int k, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> qd(-127, 127);
    std::normal_distribution<float> nd(0.0F, 1.0F);
    std::vector<std::int8_t> q(static_cast<std::size_t>(kN) * k);
    std::vector<__half> s(static_cast<std::size_t>(kN) * (k / 32));
    for (auto& v : q) { v = static_cast<std::int8_t>(qd(rng)); }
    for (auto& v : s) { v = __float2half(std::ldexp(0.5F + 0.5F * std::fabs(nd(rng)), -10)); }
    Q8Matrix m;
    m.codes                  = upload(q);
    m.scales                 = upload(s);
    m.weight.qtype           = QType::Q8_G32_FP16;
    m.weight.group_size      = 32;
    m.weight.group           = 32;
    m.weight.layout          = QuantLayout::RowSplit;
    m.weight.ndim            = 2;
    m.weight.shape[0]        = k;
    m.weight.shape[1]        = kN;
    m.weight.padded_shape[0] = kN;
    m.weight.padded_shape[1] = k; // the padded K
    m.weight.n               = kN;
    m.weight.k               = k;
    m.weight.qdata           = m.codes;
    m.weight.scales          = m.scales;
    return m;
}

__nv_bfloat16 bf(float v) { return __float2bfloat16_rn(v); }

// The producer's inputs, each [k, T]: x (the norm's input, sigmoid_mul's x, silu_mul's up) and z (the norm's gate,
// sigmoid_mul's and silu_mul's gate), and the norm's weight. Token patterns (pattern -1: by token index).
struct Inputs {
    std::vector<__nv_bfloat16> x, z, weight;
};

Inputs make_inputs(int k, int tokens, int forced_pattern, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0F, 1.0F);
    Inputs in;
    in.x.resize(static_cast<std::size_t>(tokens) * k);
    in.z.resize(in.x.size());
    in.weight.resize(128);
    for (auto& v : in.weight) { v = bf(0.25F + 1.5F * std::fabs(nd(rng))); }
    for (int t = 0; t < tokens; ++t) {
        const int pattern = forced_pattern >= 0 ? forced_pattern : t % 8;
        for (int i = 0; i < k; ++i) {
            float x = 3.0F * nd(rng), z = 2.0F * nd(rng);
            switch (pattern) {
            case 1: x = i == 100 ? 1000.0F : x; break;
            case 2: x = i / 128 % 5 == 0 ? 0.0F : x; break; // whole rows zero
            case 3: z = -87.0F; break;                      // the gate underflows the result toward 2^-94 and below
            case 5: x = i == 377 ? std::numeric_limits<float>::infinity() : x; break;
            case 6: z = i == 449 ? std::numeric_limits<float>::quiet_NaN() : z; break;
            case 7: x = std::ldexp(x, -(i % 24)); break;
            default: break;
            }
            in.x[static_cast<std::size_t>(t) * k + i] = bf(x);
            in.z[static_cast<std::size_t>(t) * k + i] = bf(z);
        }
    }
    return in;
}

// A byte-for-byte comparison of the planes' contents for `tokens` columns (the padding past T is not written).
bool planes_equal(const ops::detail::Q8DualInt8Planes& a, const ops::detail::Q8DualInt8Planes& b, int k, int tokens, int limbs,
                  std::string& why) {
    const std::size_t plane = static_cast<std::size_t>(tokens) * k;
    const auto hi_a = download<std::int8_t>(a.hi, plane), hi_b = download<std::int8_t>(b.hi, plane);
    if (std::memcmp(hi_a.data(), hi_b.data(), plane) != 0) {
        why = "hi plane";
        return false;
    }
    if (limbs == 2) {
        const auto lo_a = download<std::uint8_t>(a.lo, plane), lo_b = download<std::uint8_t>(b.lo, plane);
        if (std::memcmp(lo_a.data(), lo_b.data(), plane) != 0) {
            why = "lo plane";
            return false;
        }
    }
    const auto bad_a = download<std::uint8_t>(a.bad, tokens), bad_b = download<std::uint8_t>(b.bad, tokens);
    if (std::memcmp(bad_a.data(), bad_b.data(), tokens) != 0) {
        why = "bad flags";
        return false;
    }
    const int groups = k / 32, stride = a.exp_stride;
    if (limbs == 2) {
        const auto s_a = download<std::uint32_t>(a.token_scales, static_cast<std::size_t>(groups) * stride);
        const auto s_b = download<std::uint32_t>(b.token_scales, static_cast<std::size_t>(groups) * stride);
        for (int g = 0; g < groups; ++g) {
            for (int t = 0; t < tokens; ++t) {
                if (s_a[static_cast<std::size_t>(g) * stride + t] != s_b[static_cast<std::size_t>(g) * stride + t]) {
                    why = "group scale g=" + std::to_string(g) + " t=" + std::to_string(t);
                    return false;
                }
            }
        }
    } else {
        const std::size_t words = static_cast<std::size_t>(groups) * stride * 2;
        const auto s_a = download<std::int32_t>(a.hi_bias, words), s_b = download<std::int32_t>(b.hi_bias, words);
        for (int g = 0; g < groups; ++g) {
            for (int t = 0; t < tokens; ++t) {
                const std::size_t at = static_cast<std::size_t>(g) * stride * 2 + (t >> 1) * 4 + (t & 1);
                if (s_a[at] != s_b[at] || s_a[at + 2] != s_b[at + 2]) {
                    why = "group bias g=" + std::to_string(g) + " t=" + std::to_string(t);
                    return false;
                }
            }
        }
    }
    return true;
}

// The device buffers of one case. silu_mul's gate and up are the two halves of one [2k, T] buffer `gate_up` (column t:
// z's k values, then x's), as the shared expert's gate/up projection writes them.
struct Case {
    const Q8Matrix* matrix = nullptr;
    Producer producer      = Producer::GatedNorm;
    int k = 0, tokens = 0, limbs = 0;
    LinearRoutes routes = LinearRoutes::Exact;
    __nv_bfloat16 *dx = nullptr, *dz = nullptr, *dw = nullptr, *gate_up = nullptr;
    void *reference = nullptr, *out_ref = nullptr, *out_new = nullptr, *scratch = nullptr, *ref_planes = nullptr,
         *planes = nullptr;
    std::size_t scratch_bytes = 0, plane_bytes = 0;

    Case(const Q8Matrix& m, Producer p, const Inputs& in, int t, int l)
        : matrix(&m), producer(p), k(m.weight.k), tokens(t), limbs(l) {
        routes = limbs == 2 ? LinearRoutes::Q8DualInt8 : LinearRoutes::Q8Int8;
        dx     = upload(in.x);
        dz     = upload(in.z);
        dw     = upload(in.weight);
        if (producer == Producer::SiluMul) {
            std::vector<__nv_bfloat16> joined(in.x.size() * 2);
            for (int c = 0; c < tokens; ++c) {
                std::memcpy(&joined[static_cast<std::size_t>(c) * 2 * k], &in.z[static_cast<std::size_t>(c) * k], k * 2);
                std::memcpy(&joined[static_cast<std::size_t>(c) * 2 * k + k], &in.x[static_cast<std::size_t>(c) * k],
                            k * 2);
            }
            gate_up = upload(joined);
        }
        reference     = device_alloc(in.x.size() * 2);
        out_ref       = device_alloc(static_cast<std::size_t>(kN) * tokens * 2);
        out_new       = device_alloc(static_cast<std::size_t>(kN) * tokens * 2);
        scratch_bytes = linear_workspace_capacity_bytes(QType::Q8_G32_FP16, kN, k, LinearPolicy::A16Only, tokens, tokens,
                                                        routes);
        scratch       = device_alloc(scratch_bytes);
        plane_bytes   = ops::detail::q8_dual_int8_planes_bytes(k, tokens, limbs);
        ref_planes    = device_alloc(plane_bytes);
        planes        = device_alloc(plane_bytes);
        CUDA_CHECK(cudaMemset(out_ref, 0xA5, static_cast<std::size_t>(kN) * tokens * 2));
        CUDA_CHECK(cudaMemset(out_new, 0x5A, static_cast<std::size_t>(kN) * tokens * 2));
        CUDA_CHECK(cudaMemset(ref_planes, 0, plane_bytes));
        CUDA_CHECK(cudaMemset(planes, 0, plane_bytes));
    }
    ~Case() {
        cudaFree(dx), cudaFree(dz), cudaFree(dw), cudaFree(gate_up), cudaFree(reference), cudaFree(out_ref);
        cudaFree(out_new), cudaFree(scratch), cudaFree(ref_planes), cudaFree(planes);
    }
    Case(const Case&)            = delete;
    Case& operator=(const Case&) = delete;

    Tensor gate_half() const { return Tensor(gate_up, DType::BF16, {2 * k, tokens}).slice(0, 0, k); }
    Tensor up_half() const { return Tensor(gate_up, DType::BF16, {2 * k, tokens}).slice(0, k, k); }

    // The definition: the Op to BF16 in `reference`, then linear() into out_ref.
    void run_reference(RmsGate gate, DeviceExecutionView execution) {
        Tensor product(reference, DType::BF16, {k, tokens});
        if (producer == Producer::GatedNorm) {
            const std::int32_t rows = (k / 128) * tokens;
            Tensor x(dx, DType::BF16, {128, rows}), z(dz, DType::BF16, {128, rows}), w(dw, DType::BF16, {128});
            Tensor normed(reference, DType::BF16, {128, rows});
            gated_rmsnorm(x, w, z, gate, kEps, normed, execution);
        } else if (producer == Producer::SigmoidMul) {
            CUDA_CHECK(cudaMemcpyAsync(reference, dx, static_cast<std::size_t>(k) * tokens * 2, cudaMemcpyDeviceToDevice,
                                       execution.stream));
            Tensor g(dz, DType::BF16, {k, tokens});
            sigmoid_mul(g, product, execution.stream);
        } else {
            silu_mul(gate_half(), up_half(), product, execution.stream);
        }
        Tensor out(out_ref, DType::BF16, {kN, tokens});
        WorkspaceArena workspace(DeviceSpan{scratch, scratch_bytes});
        linear(product, matrix->weight, out, LinearPolicy::A16Only, workspace, execution.stream, routes);
    }

    // The producer, then the GEMM from its planes into out_new.
    void run_producer(RmsGate gate, cudaStream_t stream) {
        Tensor encoded(planes, DType::I32, {static_cast<std::int32_t>(plane_bytes / 4)});
        if (producer == Producer::GatedNorm) {
            const std::int32_t rows = (k / 128) * tokens;
            Tensor x(dx, DType::BF16, {128, rows}), z(dz, DType::BF16, {128, rows}), w(dw, DType::BF16, {128});
            gated_rmsnorm_q8_encoded(x, w, z, gate, kEps, matrix->weight, routes, encoded, stream);
        } else if (producer == Producer::SigmoidMul) {
            Tensor x(dx, DType::BF16, {k, tokens}), g(dz, DType::BF16, {k, tokens});
            sigmoid_mul_q8_encoded(g, x, matrix->weight, routes, encoded, stream);
        } else {
            silu_mul_q8_encoded(gate_half(), up_half(), matrix->weight, routes, encoded, stream);
        }
        Tensor out(out_new, DType::BF16, {kN, tokens});
        linear_q8_encoded(encoded, matrix->weight, out, routes, stream);
    }
};

std::string describe(Producer producer, int limbs, RmsGate gate, int tokens, int pattern) {
    std::string s = producer == Producer::GatedNorm
                        ? std::string("gated norm ") + (gate == RmsGate::Silu ? "silu" : "sigmoid")
                        : producer == Producer::SigmoidMul ? std::string("sigmoid mul")
                                                           : std::string("silu mul");
    s += limbs == 2 ? ", two limbs" : ", one limb";
    s += " T=" + std::to_string(tokens);
    if (pattern >= 0) { s += " pattern " + std::to_string(pattern); }
    return s;
}

void run_case(const Q8Matrix& m, DeviceExecutionView execution, Producer producer, int limbs, RmsGate gate, int tokens,
              int forced_pattern, std::uint32_t seed) {
    const std::string label = describe(producer, limbs, gate, tokens, forced_pattern);
    const int k             = m.weight.k;
    const Inputs in         = make_inputs(k, tokens, forced_pattern, seed);
    Case c(m, producer, in, tokens, limbs);
    check(linear_q8_encoded_supported(m.weight, LinearPolicy::A16Only, c.routes), label + ": supported");
    check(!linear_q8_encoded_supported(m.weight, LinearPolicy::A16ColumnInvariant, c.routes),
          label + ": column-invariant not supported");
    check(!linear_q8_encoded_supported(m.weight, LinearPolicy::A16Only, LinearRoutes::Exact),
          label + ": no route not supported");
    check(linear_q8_encoded_bytes(m.weight, tokens, c.routes) == c.plane_bytes, label + ": planes' bytes");

    c.run_reference(gate, execution);
    // The reference planes: the route's encode kernel over the Op's BF16 result.
    const ops::detail::Q8DualInt8Planes ref_planes = ops::detail::carve_q8_dual_int8_planes(c.ref_planes, k, tokens, limbs);
    const auto* reference                     = static_cast<const __nv_bfloat16*>(c.reference);
    if (limbs == 2) {
        ops::detail::launch_q8_dual_int8_encode<2>(reference, k, k, tokens, ref_planes, execution.stream);
    } else {
        ops::detail::launch_q8_dual_int8_encode<1>(reference, k, k, tokens, ref_planes, execution.stream);
    }
    c.run_producer(gate, execution.stream);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::string why;
    const ops::detail::Q8DualInt8Planes new_planes = ops::detail::carve_q8_dual_int8_planes(c.planes, k, tokens, limbs);
    check(planes_equal(ref_planes, new_planes, k, tokens, limbs, why), label + ": planes differ: " + why);
    const auto a = download<std::uint16_t>(c.out_ref, static_cast<std::size_t>(kN) * tokens);
    const auto b = download<std::uint16_t>(c.out_new, static_cast<std::size_t>(kN) * tokens);
    std::size_t differing = 0;
    int nan_tokens        = 0;
    for (int t = 0; t < tokens; ++t) {
        bool nan = false;
        for (int n = 0; n < kN; ++n) {
            const std::size_t at = static_cast<std::size_t>(t) * kN + n;
            if (a[at] != b[at]) { ++differing; }
            nan = nan || (a[at] & 0x7FFF) > 0x7F80;
        }
        nan_tokens += nan ? 1 : 0;
    }
    check(differing == 0, label + ": " + std::to_string(differing) + " outputs differ from linear()'s");
    const bool poisoned = forced_pattern == 5 || forced_pattern == 6 || (forced_pattern < 0 && tokens > 5);
    if (poisoned) { check(nan_tokens > 0, label + ": a non-finite token's outputs are NaN"); }
    const auto x_after = download<__nv_bfloat16>(c.dx, in.x.size());
    const auto z_after = download<__nv_bfloat16>(c.dz, in.z.size());
    check(std::memcmp(x_after.data(), in.x.data(), in.x.size() * 2) == 0 &&
              std::memcmp(z_after.data(), in.z.data(), in.z.size() * 2) == 0,
          label + ": inputs unchanged");
    std::printf("  %-44s outputs identical, planes identical (%d NaN tokens)\n", label.c_str(), nan_tokens);
}

// --bench: each producer then the GEMM against its Op then linear(), at 4,096 columns, one limb; the arms alternate over
// seven rounds of 20 calls, the first round discarded; medians of the per-call means.
void bench(const Q8Matrix& wide, const Q8Matrix& narrow, DeviceExecutionView execution) {
    constexpr int kTokens = 4096, kRounds = 7, kCalls = 20;
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    for (const Producer producer : {Producer::GatedNorm, Producer::SigmoidMul, Producer::SiluMul}) {
        const Q8Matrix& m = producer == Producer::SiluMul ? narrow : wide;
        const Inputs in   = make_inputs(m.weight.k, kTokens, 0, 99);
        Case c(m, producer, in, kTokens, 1);
        const std::function<void()> arms[2] = {[&] { c.run_reference(RmsGate::Silu, execution); },
                                               [&] { c.run_producer(RmsGate::Silu, execution.stream); }};
        std::vector<float> means[2];
        for (int round = 0; round < kRounds; ++round) {
            for (int arm = 0; arm < 2; ++arm) {
                const int which = (round + arm) % 2;
                arms[which]();
                CUDA_CHECK(cudaEventRecord(start, execution.stream));
                for (int i = 0; i < kCalls; ++i) { arms[which](); }
                CUDA_CHECK(cudaEventRecord(stop, execution.stream));
                CUDA_CHECK(cudaEventSynchronize(stop));
                float ms = 0.0F;
                CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
                if (round > 0) { means[which].push_back(1000.0F * ms / kCalls); }
            }
        }
        for (auto& v : means) { std::sort(v.begin(), v.end()); }
        std::printf("bench %-12s K=%d T=%d one limb: Op + linear() %.1f us, producer + GEMM %.1f us (median of %zu)\n",
                    describe(producer, 1, RmsGate::Silu, kTokens, -1).substr(0, 11).c_str(), m.weight.k, kTokens,
                    means[0][means[0].size() / 2], means[1][means[1].size() / 2], means[0].size());
    }
    cudaEventDestroy(start), cudaEventDestroy(stop);
}

} // namespace

INFERNIX_OP_TEST(q8_encoded) {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    DeviceContext device;
    const auto execution = device.execution_view().on_stream(nullptr);
    const Q8Matrix wide  = make_weight(4096, 20261206);
    const Q8Matrix narrow = make_weight(512, 20261207);
    if (argc > 1 && std::string(argv[1]) == "--bench") {
        bench(wide, narrow, execution);
    } else {
        std::uint32_t seed = 7000;
        for (const Producer producer : {Producer::GatedNorm, Producer::SigmoidMul, Producer::SiluMul}) {
            const Q8Matrix& m = producer == Producer::SiluMul ? narrow : wide;
            // Two limbs need K of 2,048 or more (q8_dual_int8_admits): silu_mul's [2048, 512] has the one-limb form only.
            const std::vector<int> forms = producer == Producer::SiluMul ? std::vector<int>{1} : std::vector<int>{1, 2};
            const std::vector<RmsGate> gates =
                producer == Producer::GatedNorm ? std::vector<RmsGate>{RmsGate::Silu, RmsGate::Sigmoid}
                                                : std::vector<RmsGate>{RmsGate::Silu};
            for (const int limbs : forms) {
                for (const RmsGate gate : gates) {
                    for (const int tokens : {1, 2, 37, 300, 4096}) {
                        run_case(m, execution, producer, limbs, gate, tokens, -1, seed++);
                    }
                    // One column of each edge pattern (a width-one call has only pattern 0 above).
                    for (const int pattern : {1, 2, 3, 5, 6, 7}) {
                        run_case(m, execution, producer, limbs, gate, 1, pattern, seed++);
                    }
                }
            }
        }
        // The two-limb form of the narrow projection is not offered.
        check(!linear_q8_encoded_supported(narrow.weight, LinearPolicy::A16Only, LinearRoutes::Q8DualInt8),
              "[2048, 512] two limbs not supported");
    }
    cudaFree(wide.codes), cudaFree(wide.scales), cudaFree(narrow.codes), cudaFree(narrow.scales);
    if (argc > 1) { return 0; }
    std::printf("%s q8_encoded\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
