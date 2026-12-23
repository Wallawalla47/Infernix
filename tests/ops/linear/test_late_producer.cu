// A projection reads its input after the kernel that writes it has ended, also where it starts beside that kernel: in captured
// graphs many projections are programmatic dependents of their producer, so that their weights are on the way before it ends.
// Whether the input's loads stay behind the wait is the compiler's doing too: it moved four of them above it in the Q8 kernel of
// Mistral 5's drafter's stem [3072, 6144], whose drafts then read the step before (22 December 2026). The Ops' own tests launch
// nothing in front of the Op and cannot see that; infernix_pdl_wait_check finds it in the machine code.
//
// A graph here is a kernel that lets its dependents start at once, waits and only then writes the input, and the projection behind
// it. Two such graphs with different inputs take turns on one buffer, so an early read finds the other graph's input. Every output
// must be the plain call's, bit for bit.
//
//   infernix_late_producer_test [part of a case's name]

#include "core/arena.h"
#include "core/pdl.cuh"
#include "infernix/ops/linear.h"
#include "ops/linear/linear_test_common.h"
#include "ops/op_family.h"
#include "ops/op_tester.h"
#include "ops/quantized_weight.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <exception>
#include <iostream>
#include <string>
#include <vector>

namespace {

using namespace infernix;
using namespace infernix::test;

constexpr int kRounds         = 3;
constexpr long long kLateness = 60'000; // cycles, some 25 us: longer than a projection takes to its first products

// One block a column, as a short norm in front of a projection.
__global__ void late_producer_kernel(const __nv_bfloat16* source, __nv_bfloat16* x, int k) {
    pdl::enter(); // at most half of the SMs' blocks: the next kernel may start
    const long long begin = clock64();
    while (clock64() - begin < kLateness) {}
    for (int i = static_cast<int>(threadIdx.x); i < k; i += static_cast<int>(blockDim.x)) {
        const std::int64_t at = static_cast<std::int64_t>(blockIdx.x) * k + i;
        x[at]                 = source[at];
    }
}

struct Case {
    const char* name;
    QType qtype;
    std::int32_t n, k;
    ops::LinearPolicy policy;
    std::vector<int> widths;
};

std::vector<std::uint16_t> values(std::int32_t k, int columns, std::uint32_t seed) {
    std::vector<std::uint16_t> out(static_cast<std::size_t>(k) * columns);
    for (std::size_t i = 0; i < out.size(); ++i) {
        std::uint32_t v = seed ^ static_cast<std::uint32_t>(i) * 0x9e3779b9U;
        v ^= v >> 16;
        v *= 0x7feb352dU;
        v ^= v >> 15;
        out[i] = f32_to_bf16(static_cast<float>(static_cast<int>(v & 0x3ffU) - 512) / 256.0F);
    }
    return out;
}

struct Graph {
    cudaGraph_t graph    = nullptr;
    cudaGraphExec_t exec = nullptr;
    ~Graph() {
        if (exec != nullptr) { cudaGraphExecDestroy(exec); }
        if (graph != nullptr) { cudaGraphDestroy(graph); }
    }
};

quantized_weight::PackedWeight weight_of(const Case& c) {
    switch (c.qtype) {
    case QType::BF16: return linear::make_bf16_weight(c.n, c.k, 911U);
    case QType::NVFP4: return linear::make_nvfp4_weight(c.n, c.k, 911U);
    case QType::FP8_E4M3FN_ROW_BF16: return linear::make_fp8_weight(c.n, c.k, 911U);
    default: return linear::make_q8_g32_fp16_weight(c.n, c.k, 911U);
    }
}

int check(const Case& c, cudaStream_t stream) {
    const auto host = weight_of(c);
    DeviceBuffer payload(host.payload.size());
    payload.copy_from_host(host.payload.data(), host.payload.size());
    const Weight weight = host.device_weight(payload.p);
    const int widest    = *std::max_element(c.widths.begin(), c.widths.end());
    DeviceBuffer x(static_cast<std::size_t>(c.k) * widest * 2), y(static_cast<std::size_t>(c.n) * widest * 2);
    DeviceBuffer sources[2] = {DeviceBuffer(x.bytes), DeviceBuffer(x.bytes)};
    for (int s = 0; s < 2; ++s) { sources[s].copy_from_host(values(c.k, widest, 17U + 1000U * s).data(), x.bytes); }
    DeviceBuffer scratch(std::max<std::size_t>(ops::linear_workspace_capacity_bytes(c.qtype, c.n, c.k, c.policy, 1, widest), 256));
    int failures = 0;
    for (const int columns : c.widths) {
        const Tensor input(x.p, DType::BF16, {c.k, columns});
        Tensor output(y.p, DType::BF16, {c.n, columns});
        const auto call = [&] {
            WorkspaceArena workspace(DeviceSpan{scratch.p, scratch.bytes});
            ops::linear(input, weight, output, c.policy, workspace, stream);
        };
        const std::size_t cells = static_cast<std::size_t>(c.n) * columns;
        const auto result       = [&] {
            std::vector<std::uint16_t> out(cells);
            cuda_check(cudaStreamSynchronize(stream), "synchronize");
            cuda_check(cudaMemcpy(out.data(), y.p, cells * 2, cudaMemcpyDeviceToHost), "read back");
            return out;
        };
        std::vector<std::uint16_t> expected[2];
        Graph graphs[2];
        for (int s = 0; s < 2; ++s) {
            cuda_check(cudaMemcpyAsync(x.p, sources[s].p, static_cast<std::size_t>(c.k) * columns * 2, cudaMemcpyDeviceToDevice, stream), "input");
            call();
            expected[s] = result();
            cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin capture");
            late_producer_kernel<<<columns, 256, 0, stream>>>(static_cast<const __nv_bfloat16*>(sources[s].p), static_cast<__nv_bfloat16*>(x.p), c.k);
            cuda_check(cudaGetLastError(), "producer");
            call();
            cuda_check(cudaStreamEndCapture(stream, &graphs[s].graph), "end capture");
            cuda_check(cudaGraphInstantiate(&graphs[s].exec, graphs[s].graph, 0), "instantiate");
        }
        int wrong = 0;
        for (int round = 0; round < 2 * kRounds; ++round) {
            cuda_check(cudaMemsetAsync(y.p, 0x5a, cells * 2, stream), "clear");
            cuda_check(cudaGraphLaunch(graphs[round % 2].exec, stream), "launch");
            if (result() != expected[round % 2]) { ++wrong; }
        }
        if (wrong != 0) {
            std::cerr << c.name << " [" << c.n << ", " << c.k << "] at " << columns << " columns: " << wrong << " of " << 2 * kRounds
                      << " graph launches differ from the plain call\n";
            ++failures;
        }
    }
    return failures;
}

} // namespace

INFERNIX_OP_TEST(late_producer) {
    using enum ops::LinearPolicy;
    const std::vector<Case> cases{
        // Mistral 5's Q8 read-outs, drafter's stem and dense tiles.
        {"Q8", QType::Q8_G32_FP16, 3072, 6144, A16ColumnInvariant, {1, 2, 4, 5, 8, 12}},
        {"Q8", QType::Q8_G32_FP16, 3072, 1536, A16ColumnInvariant, {1, 4, 8}},
        {"Q8", QType::Q8_G32_FP16, 3072, 768, A16ColumnInvariant, {1, 4, 8}},
        {"Q8", QType::Q8_G32_FP16, 4608, 3072, A16ColumnInvariant, {1, 4, 8, 16, 32}},
        {"Q8", QType::Q8_G32_FP16, 12288, 3072, A16ColumnInvariant, {4, 16}},
        {"Q8", QType::Q8_G32_FP16, 3072, 12288, A16ColumnInvariant, {4, 16}},
        {"Q8", QType::Q8_G32_FP16, 18432, 3072, A16ColumnInvariant, {1, 4, 16}},
        {"Q8", QType::Q8_G32_FP16, 5120, 6144, A16Only, {1, 2, 8, 16}},
        {"BF16", QType::BF16, 3072, 768, A16ColumnInvariant, {1, 4, 8}},
        {"BF16", QType::BF16, 3072, 1536, A16ColumnInvariant, {1, 4, 8}},
        {"NVFP4", QType::NVFP4, 5120, 6144, A16Only, {1, 2, 4, 8, 16, 24, 32, 64}},
        {"NVFP4", QType::NVFP4, 16384, 5120, A16Only, {1, 2, 8, 16, 24, 32, 64}},
        {"NVFP4", QType::NVFP4, 6656, 4096, A16ColumnInvariant, {1, 8, 16, 24, 32, 64}},
        {"NVFP4", QType::NVFP4, 34816, 5120, AllowA4, {8, 16, 64}},
        {"FP8", QType::FP8_E4M3FN_ROW_BF16, 5120, 6144, A16Only, {1, 2, 4, 8, 16, 24, 32, 64}},
        {"FP8", QType::FP8_E4M3FN_ROW_BF16, 16384, 5120, A16Only, {1, 4, 8, 16, 32, 64}},
        {"FP8", QType::FP8_E4M3FN_ROW_BF16, 5120, 6144, AllowA8, {17, 32, 64, 128}},
    };
    const std::string part = argc > 1 ? argv[1] : "";
    cudaStream_t stream    = nullptr;
    try {
        cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
        int failures = 0, run = 0;
        for (const Case& c : cases) {
            if (std::string(c.name).find(part) == std::string::npos) { continue; }
            failures += check(c, stream);
            ++run;
        }
        cudaStreamDestroy(stream);
        std::cout << (failures == 0 ? "OK" : "FAIL") << " projections behind a late producer: " << run << " shapes\n";
        return failures == 0 && run != 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "late producer: " << error.what() << '\n';
        return 1;
    }
}
