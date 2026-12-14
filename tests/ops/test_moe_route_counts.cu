// moe_route_counts (candidates RX-99): every expert's count equals both the dispatch offsets' difference of
// moe_route_dispatch on the same logits and an independent host top-k (value descending, lower id on ties, NaN ranked
// as -inf, -0 equal to +0, BF16-rounded first under RouterLogits::kBf16). Shapes: 512 experts top-10 and 256 top-8,
// FP32 and BF16 selection, 1 to 4,099 columns; logit patterns: discrete random values (NaN, -inf and signed-zero ties
// included), expert ids modulo 29 repeated, and the same winners in every column. Run twice on one workspace (the call
// clears its stripes) and under graph replay.
#include "ops/op_family.h"
#include "infernix/ops/offloaded_sparse_moe.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace infernix;
using namespace infernix::test;

namespace {

float bf16_round(float v) { return bf16_to_f32(f32_to_bf16(v)); }

std::vector<std::int32_t> host_counts(const std::vector<float>& logits, int experts, int columns, int top_k, bool bf16) {
    std::vector<std::int32_t> counts(static_cast<std::size_t>(experts), 0);
    std::vector<std::pair<float, int>> ranked(static_cast<std::size_t>(experts));
    for (int t = 0; t < columns; ++t) {
        for (int e = 0; e < experts; ++e) {
            float v = logits[static_cast<std::size_t>(t) * (experts + 1) + e];
            if (bf16) { v = bf16_round(v); }
            if (std::isnan(v)) { v = -std::numeric_limits<float>::infinity(); }
            if (v == 0.0F) { v = 0.0F; } // -0 ranks as +0
            ranked[static_cast<std::size_t>(e)] = {v, e};
        }
        std::stable_sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
            return a.first > b.first || (a.first == b.first && a.second < b.second);
        });
        for (int k = 0; k < top_k; ++k) { ++counts[static_cast<std::size_t>(ranked[static_cast<std::size_t>(k)].second)]; }
    }
    return counts;
}

std::vector<float> make_logits(int experts, int columns, int pattern, std::uint32_t seed) {
    std::vector<float> logits(static_cast<std::size_t>(columns) * (experts + 1));
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> pick(0, 15);
    const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
    for (int t = 0; t < columns; ++t) {
        for (int e = 0; e <= experts; ++e) {
            float v = 0.0F;
            if (pattern == 0) {
                // Discrete values: many ties, NaN, -inf, +inf and both zeros.
                const int r = pick(rng);
                v = r == 0 ? nan : r == 1 ? -inf : r == 2 ? -0.0F : r == 3 ? 0.0F : r == 4 ? inf
                                                                                    : static_cast<float>(r - 8) * 0.375F;
                if (t % 97 == 5) { v = nan; } // an all-NaN column
            } else if (pattern == 1) {
                v = static_cast<float>((e % 29) - 14) * 0.25F + static_cast<float>(t % 3) * 1e-3F;
            } else {
                v = e < 16 ? 4.0F - static_cast<float>(e) * 0.125F : -1.0F - static_cast<float>(e) * 1e-3F;
            }
            logits[static_cast<std::size_t>(t) * (experts + 1) + e] = v;
        }
    }
    return logits;
}

int run_case(int experts, int top_k, int columns, int pattern, bool bf16, bool graph) {
    const std::string label = "route counts E=" + std::to_string(experts) + " k=" + std::to_string(top_k) +
                              " T=" + std::to_string(columns) + " pattern=" + std::to_string(pattern) +
                              (bf16 ? " bf16" : " fp32") + (graph ? " graph" : "");
    const auto logits = make_logits(experts, columns, pattern, 1234U + static_cast<std::uint32_t>(columns * 7 + pattern));
    DeviceBuffer d_logits = to_device(logits);
    const Tensor logits_tensor(d_logits.p, DType::FP32, {experts + 1, columns});
    const ops::RouterLogits precision = bf16 ? ops::RouterLogits::kBf16 : ops::RouterLogits::kFp32;

    // The dispatch's offsets on the same logits.
    DeviceBuffer ids(static_cast<std::size_t>(top_k) * columns * 4), weights(static_cast<std::size_t>(top_k) * columns * 4),
        gate(static_cast<std::size_t>(columns) * 4);
    ops::MoeRouting routing{Tensor(ids.p, DType::I32, {top_k, columns}), Tensor(weights.p, DType::FP32, {top_k, columns}),
                            Tensor(gate.p, DType::FP32, {columns})};
    DeviceBuffer dispatch_bytes(ops::moe_dispatch_bytes(experts, top_k * columns));
    ops::MoeDispatch dispatch = ops::carve_moe_dispatch(dispatch_bytes.p, experts, top_k * columns);
    ops::moe_route_dispatch(logits_tensor, top_k, routing, dispatch, nullptr, nullptr, precision);
    std::vector<std::int32_t> offsets(static_cast<std::size_t>(experts) + 1);
    cuda_check(cudaMemcpy(offsets.data(), dispatch.offsets, offsets.size() * 4, cudaMemcpyDeviceToHost), "cudaMemcpy");

    DeviceBuffer counts(static_cast<std::size_t>(experts) * 4);
    GuardedDeviceBuffer workspace(ops::moe_route_counts_workspace_bytes(experts));
    std::vector<std::int32_t> got;
    for (int call = 0; call < 2; ++call) {
        if (graph) {
            cudaStream_t stream = nullptr;
            cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
            cudaGraph_t captured;
            cudaGraphExec_t executable;
            cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "cudaStreamBeginCapture");
            ops::moe_route_counts(logits_tensor, top_k, static_cast<std::int32_t*>(counts.p), workspace.data(), stream,
                                  precision);
            cuda_check(cudaStreamEndCapture(stream, &captured), "cudaStreamEndCapture");
            cuda_check(cudaGraphInstantiate(&executable, captured, nullptr, nullptr, 0), "cudaGraphInstantiate");
            cuda_check(cudaGraphLaunch(executable, stream), "cudaGraphLaunch");
            cuda_check(cudaGraphLaunch(executable, stream), "cudaGraphLaunch");
            cuda_check(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
            cuda_check(cudaGraphExecDestroy(executable), "cudaGraphExecDestroy");
            cuda_check(cudaGraphDestroy(captured), "cudaGraphDestroy");
            cuda_check(cudaStreamDestroy(stream), "cudaStreamDestroy");
        } else {
            ops::moe_route_counts(logits_tensor, top_k, static_cast<std::int32_t*>(counts.p), workspace.data(), nullptr,
                                  precision);
        }
        cuda_synchronize();
        got = from_device<std::int32_t>(counts, static_cast<std::size_t>(experts));
    }
    const auto oracle = host_counts(logits, experts, columns, top_k, bf16);
    int failures = 0;
    std::int64_t total = 0;
    for (int e = 0; e < experts; ++e) {
        const std::int32_t dispatched = offsets[static_cast<std::size_t>(e) + 1] - offsets[static_cast<std::size_t>(e)];
        total += got[static_cast<std::size_t>(e)];
        if (got[static_cast<std::size_t>(e)] != dispatched || got[static_cast<std::size_t>(e)] != oracle[static_cast<std::size_t>(e)]) {
            if (failures < 3) {
                std::cerr << label << ": expert " << e << " counted " << got[static_cast<std::size_t>(e)]
                          << ", dispatch " << dispatched << ", host " << oracle[static_cast<std::size_t>(e)] << '\n';
            }
            ++failures;
        }
    }
    if (total != static_cast<std::int64_t>(top_k) * columns) {
        std::cerr << label << ": counts sum to " << total << '\n';
        ++failures;
    }
    failures += workspace.verify_guards(label);
    return failures == 0 ? 0 : 1;
}

} // namespace

INFERNIX_OP_TEST(moe_route_counts) {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures = 0;
    for (const auto [experts, top_k] : {std::pair{512, 10}, std::pair{256, 8}}) {
        for (const int columns : {1, 7, 256, 1024, 4099}) {
            for (int pattern = 0; pattern < 3; ++pattern) {
                for (const bool bf16 : {false, true}) {
                    failures += run_case(experts, top_k, columns, pattern, bf16, columns == 1024 && pattern == 0);
                }
            }
        }
    }
    std::cout << (failures == 0 ? "OK" : "FAIL") << " moe_route_counts\n";
    return failures == 0 ? 0 : 1;
}
