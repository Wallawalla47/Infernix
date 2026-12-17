// linear_add_q8_encoded (the Qwen3.6-35B-A3B's mixer output projections under --fast-path q8-dual-int8) at the model's
// [2048, 4096] shape. Needs the GPU.
//
// The gated norm's (GDN output projection) and the sigmoid gate's (attention output projection) planes, then residual += W x in the
// GEMM's epilogue, equal bit for bit linear_add() under LinearRoutes::Q8DualInt8 on the producer Op's BF16 result, at widths 1, 2,
// 37, 300, 2048 and the encoding's edge-case tokens (an outlier group, all-zero rows, an underflowing gate, a wide dynamic range, an
// Inf and a NaN: the planes' bad flags); the supported predicate is true under the two-limb route at [2048, 4096] only.
// The GDN input projection's convolution epilogue is the existing op test's (`q8_gdn_conv_prefill`: bit for bit the composed route).

#include "ops/op_family.h"

#include "core/arena.h"
#include "core/device.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "infernix/ops/gated_rmsnorm.h"
#include "infernix/ops/linear.h"
#include "infernix/ops/linear_add.h"
#include "infernix/ops/q8_encode.h"
#include "infernix/ops/sigmoid_mul.h"
#include "ops/op_tester.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace infernix;
using namespace infernix::ops;
using namespace infernix::test;

constexpr float kEps = 1.0e-6F;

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
    CUDA_CHECK(cudaMalloc(&p, std::max<std::size_t>(bytes, 256)));
    return p;
}

__nv_bfloat16 bf(float v) { return __float2bfloat16_rn(v); }

struct Q8Matrix {
    Weight weight;
    void* codes  = nullptr;
    void* scales = nullptr;
    int n = 0, k = 0;

    Q8Matrix(int rows, int cols, std::uint32_t seed) : n(rows), k(cols) {
        std::mt19937 rng(seed);
        std::uniform_int_distribution<int> qd(-127, 127);
        std::normal_distribution<float> nd(0.0F, 1.0F);
        std::vector<std::int8_t> q(static_cast<std::size_t>(n) * k);
        std::vector<__half> s(static_cast<std::size_t>(n) * (k / 32));
        for (auto& v : q) { v = static_cast<std::int8_t>(qd(rng)); }
        for (auto& v : s) { v = __float2half(std::ldexp(0.5F + 0.5F * std::fabs(nd(rng)), -10)); }
        codes                    = upload(q);
        scales                   = upload(s);
        weight.qtype             = QType::Q8_G32_FP16;
        weight.layout            = QuantLayout::RowSplit;
        weight.scale_dtype       = DType::FP16;
        weight.group_size        = 32;
        weight.group             = 32;
        weight.ndim              = 2;
        weight.n                 = n;
        weight.k                 = k;
        weight.shape[0]          = n;
        weight.shape[1]          = k;
        weight.padded_shape[0]   = n;
        weight.padded_shape[1]   = k;
        weight.qdata             = codes;
        weight.scales            = scales;
        weight.payload           = codes;
    }
    ~Q8Matrix() { cudaFree(codes), cudaFree(scales); }
    Q8Matrix(const Q8Matrix&)            = delete;
    Q8Matrix& operator=(const Q8Matrix&) = delete;
};

enum class Producer { GatedNorm, SigmoidMul };

// The producer's inputs, each [k, T]: x and z, and the norm's weight (the patterns of test_q8_encoded.cu; -1: by token).
struct Inputs {
    std::vector<__nv_bfloat16> x, z, weight;
    std::vector<__nv_bfloat16> residual; // [2048, T]
};

Inputs make_inputs(int k, int rows, int tokens, int forced_pattern, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0F, 1.0F);
    Inputs in;
    in.x.resize(static_cast<std::size_t>(tokens) * k);
    in.z.resize(in.x.size());
    in.weight.resize(128);
    in.residual.resize(static_cast<std::size_t>(tokens) * rows);
    for (auto& v : in.weight) { v = bf(0.25F + 1.5F * std::fabs(nd(rng))); }
    for (auto& v : in.residual) { v = bf(8.0F * nd(rng)); }
    for (int t = 0; t < tokens; ++t) {
        const int pattern = forced_pattern >= 0 ? forced_pattern : t % 8;
        for (int i = 0; i < k; ++i) {
            float x = 3.0F * nd(rng), z = 2.0F * nd(rng);
            switch (pattern) {
            case 1: x = i == 100 ? 1000.0F : x; break;
            case 2: x = i / 128 % 5 == 0 ? 0.0F : x; break;
            case 3: z = -87.0F; break;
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

void run_encoded_case(const Q8Matrix& m, DeviceExecutionView execution, Producer producer, int tokens, int forced_pattern,
                      std::uint32_t seed) {
    const std::string label = std::string(producer == Producer::GatedNorm ? "gated norm" : "sigmoid mul") + " + linear_add T=" +
                              std::to_string(tokens) + (forced_pattern >= 0 ? " pattern " + std::to_string(forced_pattern) : "");
    const int k             = m.k;
    const LinearRoutes routes = LinearRoutes::Q8DualInt8;
    const Inputs in         = make_inputs(k, m.n, tokens, forced_pattern, seed);
    __nv_bfloat16 *dx = upload(in.x), *dz = upload(in.z), *dw = upload(in.weight);
    __nv_bfloat16 *res_ref = upload(in.residual), *res_new = upload(in.residual);
    void* product_mem = device_alloc(in.x.size() * 2);
    const std::size_t plane_bytes = linear_q8_encoded_bytes(m.weight, tokens, routes);
    void* planes                  = device_alloc(plane_bytes);
    CUDA_CHECK(cudaMemset(planes, 0, plane_bytes));
    const std::size_t scratch_bytes =
        linear_add_workspace_capacity_bytes(QType::Q8_G32_FP16, m.n, m.k, LinearPolicy::A16Only, tokens, tokens, routes);
    void* scratch = device_alloc(scratch_bytes);

    check(linear_add_q8_encoded_supported(m.weight, LinearPolicy::A16Only, routes), label + ": supported");

    // The definition: the producer Op to BF16, then linear_add() under the route.
    Tensor product(product_mem, DType::BF16, {k, tokens});
    if (producer == Producer::GatedNorm) {
        const std::int32_t rows = (k / 128) * tokens;
        Tensor x(dx, DType::BF16, {128, rows}), z(dz, DType::BF16, {128, rows}), w(dw, DType::BF16, {128});
        Tensor normed(product_mem, DType::BF16, {128, rows});
        gated_rmsnorm(x, w, z, kEps, normed, execution);
    } else {
        CUDA_CHECK(cudaMemcpyAsync(product_mem, dx, static_cast<std::size_t>(k) * tokens * 2, cudaMemcpyDeviceToDevice,
                                   execution.stream));
        Tensor g(dz, DType::BF16, {k, tokens});
        sigmoid_mul(g, product, execution.stream);
    }
    {
        Tensor out(res_ref, DType::BF16, {m.n, tokens});
        WorkspaceArena workspace(DeviceSpan{scratch, scratch_bytes});
        linear_add(product, m.weight, out, LinearPolicy::A16Only, workspace, execution.stream, routes);
    }
    // The fused form: the producer writes the planes, the GEMM adds into the residual.
    {
        Tensor encoded(planes, DType::I32, {static_cast<std::int32_t>(plane_bytes / 4)});
        if (producer == Producer::GatedNorm) {
            const std::int32_t rows = (k / 128) * tokens;
            Tensor x(dx, DType::BF16, {128, rows}), z(dz, DType::BF16, {128, rows}), w(dw, DType::BF16, {128});
            gated_rmsnorm_q8_encoded(x, w, z, RmsGate::Silu, kEps, m.weight, routes, encoded, execution.stream);
        } else {
            Tensor x(dx, DType::BF16, {k, tokens}), g(dz, DType::BF16, {k, tokens});
            sigmoid_mul_q8_encoded(g, x, m.weight, routes, encoded, execution.stream);
        }
        Tensor out(res_new, DType::BF16, {m.n, tokens});
        linear_add_q8_encoded(encoded, m.weight, out, routes, execution.stream);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto a = download<std::uint16_t>(res_ref, in.residual.size());
    const auto b = download<std::uint16_t>(res_new, in.residual.size());
    std::size_t differing = 0, nonfinite = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        differing += a[i] != b[i];
        nonfinite += (a[i] & 0x7FFF) >= 0x7F80;
    }
    check(differing == 0, label + ": " + std::to_string(differing) + " residual elements differ from linear_add()'s");
    const bool poisoned = forced_pattern == 5 || forced_pattern == 6 || (forced_pattern < 0 && tokens > 5);
    if (poisoned) { check(nonfinite > 0, label + ": a non-finite token's outputs are not finite"); }
    std::printf("  %-52s residual identical (%zu non-finite elements)\n", label.c_str(), nonfinite);
    cudaFree(dx), cudaFree(dz), cudaFree(dw), cudaFree(res_ref), cudaFree(res_new), cudaFree(product_mem), cudaFree(planes),
        cudaFree(scratch);
}

} // namespace

INFERNIX_OP_TEST(linear_add_q8_encoded) {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    DeviceContext device;
    const auto execution = device.execution_view().on_stream(nullptr);
    const Q8Matrix out_proj(2048, 4096, 20261217);
    const Q8Matrix attention(9216, 2048, 20261218);
    std::uint32_t seed = 8000;
    for (const Producer producer : {Producer::GatedNorm, Producer::SigmoidMul}) {
        for (const int tokens : {1, 2, 37, 300, 2048}) { run_encoded_case(out_proj, execution, producer, tokens, -1, seed++); }
        for (const int pattern : {1, 2, 3, 5, 6, 7}) { run_encoded_case(out_proj, execution, producer, 1, pattern, seed++); }
    }
    // Which weights the encoded add takes: the two-limb route's [2048, 4096] only.
    const Q8Matrix small(2048, 2048, 20261220);
    check(!linear_add_q8_encoded_supported(out_proj.weight, LinearPolicy::A16ColumnInvariant, LinearRoutes::Q8DualInt8),
          "a column-invariant policy takes no encoded add");
    check(!linear_add_q8_encoded_supported(out_proj.weight, LinearPolicy::A16Only, LinearRoutes::Exact), "no route, no encoded add");
    check(!linear_add_q8_encoded_supported(out_proj.weight, LinearPolicy::A16Only, LinearRoutes::Q8Int8), "one limb takes no encoded add");
    check(!linear_add_q8_encoded_supported(small.weight, LinearPolicy::A16Only, LinearRoutes::Q8DualInt8),
          "[2048, 2048] takes no encoded add");
    check(!linear_add_q8_encoded_supported(attention.weight, LinearPolicy::A16Only, LinearRoutes::Q8DualInt8),
          "[9216, 2048] takes no encoded add");
    std::printf("%s linear_add_q8_encoded\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
