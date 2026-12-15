#include "infernix/ops/add_bias.h"
#include "infernix/ops/bias_residual_add.h"
#include "infernix/ops/residual_add.h"
#include "infernix_bench_common.h"
#include "ops/kernel/bias_residual_add.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

using namespace infernix;
using namespace infernix::bench;

namespace {

template <int Block, int Per>
void launch_variant(const DeviceBuffer& y, const DeviceBuffer& bias, DeviceBuffer& x, int d, int rows,
                    cudaStream_t stream) {
    const auto total = static_cast<std::uint32_t>(static_cast<std::size_t>(d) * rows / 8);
    const unsigned grid = (total + Block * Per - 1) / (Block * Per);
    ops::bias_residual_add_bf16x8_kernel<Block, Per>
        <<<grid, Block, 0, stream>>>(static_cast<const ops::Bf16x8Pack*>(y.p),
                                     static_cast<const ops::Bf16x8Pack*>(bias.p), static_cast<ops::Bf16x8Pack*>(x.p),
                                     static_cast<std::uint32_t>(d / 8), total);
    CUDA_CHECK(cudaGetLastError());
}

struct Arm {
    std::string name;
    std::function<void(cudaStream_t)> run;
    std::vector<double> batches;
};

void run(int d, int rows, int batches) {
    const std::size_t n = static_cast<std::size_t>(d) * rows;
    DeviceBuffer y      = make_bf16(n, 101U);
    DeviceBuffer x      = make_bf16(n, 103U);
    DeviceBuffer bias   = make_bf16(d, 105U);
    Tensor ty(y.p, DType::BF16, {d, rows}), tx(x.p, DType::BF16, {d, rows}), tb(bias.p, DType::BF16, {d});

    std::vector<Arm> arms;
    arms.push_back({"pair (add_bias+residual_add)", [&](cudaStream_t s) {
                        ops::add_bias(tb, ty, s);
                        ops::residual_add(ty, tx, s);
                    }, {}});
    arms.push_back({"fused op (256 x 1 pack)", [&](cudaStream_t s) { ops::bias_residual_add(ty, tb, tx, s); }, {}});
    arms.push_back({"fused 128 x 1", [&](cudaStream_t s) { launch_variant<128, 1>(y, bias, x, d, rows, s); }, {}});
    arms.push_back({"fused 256 x 2", [&](cudaStream_t s) { launch_variant<256, 2>(y, bias, x, d, rows, s); }, {}});
    arms.push_back({"fused 128 x 2", [&](cudaStream_t s) { launch_variant<128, 2>(y, bias, x, d, rows, s); }, {}});
    arms.push_back({"fused 128 x 4", [&](cudaStream_t s) { launch_variant<128, 4>(y, bias, x, d, rows, s); }, {}});

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    cudaEvent_t a, b;
    CUDA_CHECK(cudaEventCreate(&a));
    CUDA_CHECK(cudaEventCreate(&b));
    const auto timed = [&](Arm& arm, int inner) {
        CUDA_CHECK(cudaEventRecord(a, stream));
        for (int i = 0; i < inner; ++i) { arm.run(stream); }
        CUDA_CHECK(cudaEventRecord(b, stream));
        CUDA_CHECK(cudaEventSynchronize(b));
        float ms = 0.0F;
        CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
        return static_cast<double>(ms) * 1000.0 / inner;
    };
    for (auto& arm : arms) {
        for (int i = 0; i < 20; ++i) { arm.run(stream); }
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const double probe = timed(arms[0], 8);
    const int inner    = std::max(1, std::min(512, static_cast<int>(1500.0 / std::max(probe, 1.0))));
    for (int batch = 0; batch < batches; ++batch) {
        for (std::size_t k = 0; k < arms.size(); ++k) {
            Arm& arm = arms[(k + static_cast<std::size_t>(batch)) % arms.size()]; // rotating start
            arm.batches.push_back(timed(arm, inner));
        }
    }
    std::printf("[d=%d rows=%d inner=%d]\n", d, rows, inner);
    for (auto& arm : arms) {
        std::sort(arm.batches.begin(), arm.batches.end());
        std::printf("  %-30s median %8.2f us  min %8.2f  max %8.2f\n", arm.name.c_str(), arm.batches[batches / 2],
                    arm.batches.front(), arm.batches.back());
    }
    CUDA_CHECK(cudaEventDestroy(a));
    CUDA_CHECK(cudaEventDestroy(b));
    CUDA_CHECK(cudaStreamDestroy(stream));
}

} // namespace

int main(int argc, char** argv) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("SKIP: no usable CUDA device\n");
        return 0;
    }
    int d = 1152, batches = 9;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--d") && i + 1 < argc) {
            d = std::atoi(argv[++i]);
        } else if (!std::strcmp(argv[i], "--batches") && i + 1 < argc) {
            batches = std::atoi(argv[++i]);
        } else {
            std::fprintf(stderr, "usage: %s [--d D (multiple of 8)] [--batches N]\n", argv[0]);
            return 2;
        }
    }
    if (d <= 0 || d % 8 != 0 || batches <= 0) {
        std::fprintf(stderr, "d must be a positive multiple of 8\n");
        return 2;
    }
    for (const int rows : {256, 1024, 4096, 16384, 65536}) { run(d, rows, batches); }
    return 0;
}
