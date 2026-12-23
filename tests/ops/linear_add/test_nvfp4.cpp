#include "ops/op_family.h"
#include "core/weight.h"
#include "infernix/ops/linear_add.h"
#include "core/device.h"

#include "ops/op_tester.h"
#include "ops/quantized_weight.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <span>
#include <string>
#include <vector>

namespace {

using namespace infernix;
using namespace infernix::test;

constexpr double kBf16UnitRoundoff = 1.0 / 256.0;
constexpr ReductionCriterion kA16Tolerance{
    kBf16UnitRoundoff,
    kBf16UnitRoundoff,
    2.0 * kBf16UnitRoundoff,
};
constexpr ReductionCriterion kA4Tolerance{0.16, kBf16UnitRoundoff, 0.16};
// The A4 residual profile: tight enough that one term (A4's error) fails it.
constexpr ReductionCriterion kA4ResidualTolerance{2.5e-2, kBf16UnitRoundoff, 5.0e-2};

struct Invocation {
    std::int32_t tokens;
    ops::LinearPolicy policy;
    ops::LinearRoutes routes = ops::LinearRoutes::Exact;
};

std::vector<std::int32_t> sampled_indices(std::int32_t extent) {
    std::vector<std::int32_t> result;
    for (const std::int32_t index :
         {0, 1, extent / 4, extent / 2, (3 * extent) / 4, extent - 2, extent - 1}) {
        if (index >= 0 && index < extent &&
            std::find(result.begin(), result.end(), index) == result.end()) {
            result.push_back(index);
        }
    }
    return result;
}

// The A4 criteria (and the A4 residual profile's, from 5 columns) are distribution-level verdicts on the 4-bit
// activations' noise, so they are judged on 31 rows spread over the output, at every token, as the GDN input
// projection's are (9d47f62ca): seven rows of seven tokens put the relative L2 error anywhere from about 0.05 to
// 0.23 there and failed about a third of widths. The A16 criteria keep the seven-by-seven sample.
constexpr std::int32_t kA4SampleRows = 31;

std::vector<std::int32_t> spread_indices(std::int32_t extent, std::int32_t count) {
    std::vector<std::int32_t> result;
    for (std::int32_t i = 0; i < count; ++i) {
        const auto index = static_cast<std::int32_t>(static_cast<std::int64_t>(i) * (extent - 1) /
                                                     std::max<std::int32_t>(1, count - 1));
        if (result.empty() || result.back() != index) { result.push_back(index); }
    }
    return result;
}

std::vector<std::uint16_t> make_activation(std::int32_t rows, std::int32_t tokens,
                                           std::uint32_t seed) {
    std::vector<std::uint16_t> result(static_cast<std::size_t>(rows) * tokens);
    for (std::int32_t token = 0; token < tokens; ++token) {
        for (std::int32_t row = 0; row < rows; ++row) {
            std::uint32_t value = seed ^ (static_cast<std::uint32_t>(row) * 0x9e3779b9U) ^
                                  (static_cast<std::uint32_t>(token) * 0x85ebca6bU);
            value ^= value >> 16;
            value *= 0x7feb352dU;
            value ^= value >> 15;
            const float represented =
                static_cast<float>(static_cast<int>(value & 0xffU) - 128) * (1.0F / 256.0F);
            result[static_cast<std::size_t>(token) * rows + row] = f32_to_bf16(represented);
        }
    }
    return result;
}

std::vector<std::uint16_t> make_residual(std::int32_t rows, std::int32_t tokens,
                                         std::uint32_t seed) {
    std::vector<std::uint16_t> result(static_cast<std::size_t>(rows) * tokens);
    for (std::int32_t token = 0; token < tokens; ++token) {
        for (std::int32_t row = 0; row < rows; ++row) {
            const std::uint32_t coordinate = static_cast<std::uint32_t>(row) * 23U +
                                             static_cast<std::uint32_t>(token) * 41U + seed * 7U;
            const float represented =
                static_cast<float>(static_cast<int>(coordinate & 0xffU) - 128) * (1.0F / 128.0F);
            result[static_cast<std::size_t>(token) * rows + row] = f32_to_bf16(represented);
        }
    }
    return result;
}

int verify_preserved(const GuardedDeviceBuffer& device, std::span<const std::uint8_t> expected,
                     std::string_view label) {
    std::vector<std::uint8_t> actual(expected.size());
    device.copy_to_host(actual.data(), actual.size());
    if (std::equal(actual.begin(), actual.end(), expected.begin(), expected.end())) { return 0; }
    std::cerr << label << ": payload was modified\n";
    return 1;
}

int run_shape(std::int32_t n, std::int32_t k, std::uint32_t seed) {
    const std::int32_t first_a4 = k == 6144 ? 17 : 8;
    const std::array invocations{
        Invocation{1, ops::LinearPolicy::A16Only},
        Invocation{4, ops::LinearPolicy::A16Only},
        Invocation{5, ops::LinearPolicy::A16Only},
        Invocation{8, ops::LinearPolicy::A16Only},
        Invocation{12, ops::LinearPolicy::A16Only},
        Invocation{16, ops::LinearPolicy::A16Only},
        Invocation{17, ops::LinearPolicy::A16Only},
        Invocation{24, ops::LinearPolicy::A16Only},
        Invocation{25, ops::LinearPolicy::A16Only},
        Invocation{32, ops::LinearPolicy::A16Only},
        Invocation{33, ops::LinearPolicy::A16Only},
        Invocation{48, ops::LinearPolicy::A16Only},
        Invocation{49, ops::LinearPolicy::A16Only},
        Invocation{64, ops::LinearPolicy::A16Only},
        Invocation{65, ops::LinearPolicy::A16Only},
        Invocation{128, ops::LinearPolicy::A16Only},
        Invocation{129, ops::LinearPolicy::A16Only},
        Invocation{1024, ops::LinearPolicy::A16Only},
        // The column-invariant route: one schedule at every T, sliced beyond its widest tile.
        Invocation{1, ops::LinearPolicy::A16ColumnInvariant},
        Invocation{2, ops::LinearPolicy::A16ColumnInvariant},
        Invocation{5, ops::LinearPolicy::A16ColumnInvariant},
        Invocation{9, ops::LinearPolicy::A16ColumnInvariant},
        Invocation{17, ops::LinearPolicy::A16ColumnInvariant},
        Invocation{32, ops::LinearPolicy::A16ColumnInvariant},
        Invocation{33, ops::LinearPolicy::A16ColumnInvariant},
        Invocation{40, ops::LinearPolicy::A16ColumnInvariant},
        Invocation{65, ops::LinearPolicy::A16ColumnInvariant},
        Invocation{129, ops::LinearPolicy::A16ColumnInvariant},
        Invocation{first_a4, ops::LinearPolicy::AllowA4},
        Invocation{17, ops::LinearPolicy::AllowA4},
        Invocation{8, ops::LinearPolicy::AllowA4},
        Invocation{16, ops::LinearPolicy::AllowA4},
        Invocation{32, ops::LinearPolicy::AllowA4},
        Invocation{64, ops::LinearPolicy::AllowA4},
        Invocation{96, ops::LinearPolicy::AllowA4},
        Invocation{128, ops::LinearPolicy::AllowA4},
        Invocation{129, ops::LinearPolicy::AllowA4},
        // The MMA tiles of 129-512 columns at their cuts (176 / 177, 256 / 257), full and ragged, and
        // the first width of the TMA tile.
        Invocation{176, ops::LinearPolicy::AllowA4},
        Invocation{177, ops::LinearPolicy::AllowA4},
        Invocation{256, ops::LinearPolicy::AllowA4},
        Invocation{257, ops::LinearPolicy::AllowA4},
        Invocation{384, ops::LinearPolicy::AllowA4},
        Invocation{512, ops::LinearPolicy::AllowA4},
        Invocation{513, ops::LinearPolicy::AllowA4},
        // 1023, 1024 and 1025 straddle this route's floor. 1024 was the narrowest width it
        // took before; 1025 is the first ragged one it takes now, and its last M tile holds a
        // single real token, which is the emptiest grid this route ever runs.
        Invocation{1023, ops::LinearPolicy::AllowA4},
        Invocation{1024, ops::LinearPolicy::AllowA4},
        Invocation{1025, ops::LinearPolicy::AllowA4},
        Invocation{1088, ops::LinearPolicy::AllowA4},
        // The A4 residual profile: A16 below 5 columns (9 at K = 6144), then each residual tile and a ragged
        // last tile; 128 also replays under a CUDA Graph.
        Invocation{4, ops::LinearPolicy::AllowA4Residual},
        Invocation{5, ops::LinearPolicy::AllowA4Residual},
        Invocation{7, ops::LinearPolicy::AllowA4Residual},
        Invocation{8, ops::LinearPolicy::AllowA4Residual},
        Invocation{9, ops::LinearPolicy::AllowA4Residual},
        Invocation{13, ops::LinearPolicy::AllowA4Residual},
        Invocation{16, ops::LinearPolicy::AllowA4Residual},
        Invocation{17, ops::LinearPolicy::AllowA4Residual},
        Invocation{32, ops::LinearPolicy::AllowA4Residual},
        Invocation{33, ops::LinearPolicy::AllowA4Residual},
        Invocation{64, ops::LinearPolicy::AllowA4Residual},
        Invocation{65, ops::LinearPolicy::AllowA4Residual},
        Invocation{128, ops::LinearPolicy::AllowA4Residual},
        Invocation{129, ops::LinearPolicy::AllowA4Residual},
        // batched-decode's down tiles (8 K-warps at K=17408, 5-16 columns): the A16 criterion.
        Invocation{5, ops::LinearPolicy::A16Only, ops::LinearRoutes::WideDownTile},
        Invocation{8, ops::LinearPolicy::A16Only, ops::LinearRoutes::WideDownTile},
        Invocation{12, ops::LinearPolicy::A16Only, ops::LinearRoutes::WideDownTile},
        Invocation{16, ops::LinearPolicy::A16Only, ops::LinearRoutes::WideDownTile},
        Invocation{9, ops::LinearPolicy::AllowA4, ops::LinearRoutes::WideDownTile},
    };
    // The invocation list is what drives the host buffers, so take the bound from it rather than
    // from a literal that silently caps it.
    const std::int32_t kMaximumTokens =
        std::max_element(
            invocations.begin(), invocations.end(),
            [](const Invocation& a, const Invocation& b) { return a.tokens < b.tokens; })
            ->tokens;
    quantized_weight::PatternedWeightOptions options;
    options.weight_scale_divisor = 0.125F;
    options.input_scale_divisor  = 3.5F;
    quantized_weight::PackedWeight host_weight =
        quantized_weight::make_patterned_weight(QType::NVFP4, n, k, seed, options);
    const std::vector<std::int32_t> rows = sampled_indices(n);
    const std::vector<float> materialized_weight =
        quantized_weight::materialize_rows_fp32(host_weight, rows);
    const std::vector<std::int32_t> a4_rows = spread_indices(n, kA4SampleRows);
    const std::vector<float> a4_weight      = quantized_weight::materialize_rows_fp32(host_weight, a4_rows);
    const std::vector<std::uint16_t> activation = make_activation(k, kMaximumTokens, seed + 1U);
    const std::vector<std::uint16_t> initial_residual = make_residual(n, kMaximumTokens, seed + 2U);

    GuardedDeviceBuffer device_activation(activation.size() * sizeof(std::uint16_t));
    device_activation.copy_from_host(activation.data(), device_activation.bytes());
    GuardedDeviceBuffer device_weight(host_weight.payload.size());
    device_weight.copy_from_host(host_weight.payload.data(), host_weight.payload.size());
    const Weight weight = host_weight.device_weight(device_weight.data());

    int failures = 0;
    for (const Invocation invocation : invocations) {
        const std::size_t output_words = static_cast<std::size_t>(n) * invocation.tokens;
        GuardedDeviceBuffer output(output_words * sizeof(std::uint16_t));
        output.copy_from_host(initial_residual.data(), output.bytes());
        Tensor x(device_activation.data(), DType::BF16, {k, invocation.tokens});
        Tensor residual(output.data(), DType::BF16, {n, invocation.tokens});
        const std::size_t capacity = ops::linear_add_workspace_capacity_bytes(
            QType::NVFP4, n, k, invocation.policy, invocation.tokens, invocation.tokens);
        WorkspaceArena workspace(std::max<std::size_t>(capacity, 256));
        ops::linear_add(x, weight, residual, invocation.policy, workspace, nullptr, invocation.routes);
        cuda_check(cudaDeviceSynchronize(), "synchronize NVFP4 linear_add");

        if (invocation.tokens == 128) {
            cudaStream_t stream;
            cudaGraph_t graph;
            cudaGraphExec_t executable;
            CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            ops::linear_add(x, weight, residual, invocation.policy, workspace, stream, invocation.routes);
            CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
            CUDA_CHECK(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
            for (int replay = 0; replay < 2; ++replay) {
                CUDA_CHECK(cudaMemcpyAsync(output.data(), initial_residual.data(), output.bytes(),
                                           cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaGraphLaunch(executable, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
            }
            CUDA_CHECK(cudaGraphExecDestroy(executable));
            CUDA_CHECK(cudaGraphDestroy(graph));
            CUDA_CHECK(cudaStreamDestroy(stream));
        }

        const bool a4           = invocation.policy == ops::LinearPolicy::AllowA4;
        const bool a4_residual  = invocation.policy == ops::LinearPolicy::AllowA4Residual;
        const int residual_from = k == 6144 ? 9 : 5; // below, A16 and its criterion
        const std::string label = "NVFP4 linear_add [" + std::to_string(n) + "," +
                                  std::to_string(k) + "] " +
                                  (a4 ? "A4" : (a4_residual ? "A4 residual" : "A16")) +
                                  " T=" + std::to_string(invocation.tokens) +
                                  (invocation.routes == ops::LinearRoutes::WideDownTile ? " wide-down-tile" : "");
        if (workspace.peak_used() != capacity) {
            std::cerr << label << ": workspace query/execution high-water mismatch\n";
            ++failures;
        }
        failures += output.verify_guards(label);

        std::vector<std::uint16_t> actual_bits(output_words);
        output.copy_to_host(actual_bits.data(), output.bytes());
        const bool statistical = a4 || (a4_residual && invocation.tokens >= residual_from);
        const std::vector<std::int32_t>& check_rows = statistical ? a4_rows : rows;
        const std::vector<float>& check_weight      = statistical ? a4_weight : materialized_weight;
        std::vector<std::int32_t> tokens;
        if (statistical) {
            tokens.resize(static_cast<std::size_t>(invocation.tokens));
            std::iota(tokens.begin(), tokens.end(), 0);
        } else {
            tokens = sampled_indices(invocation.tokens);
        }
        std::vector<double> actual;
        std::vector<double> expected;
        actual.reserve(check_rows.size() * tokens.size());
        expected.reserve(check_rows.size() * tokens.size());
        for (std::size_t sampled_row = 0; sampled_row < check_rows.size(); ++sampled_row) {
            const std::int32_t row = check_rows[sampled_row];
            const float* weight_row =
                check_weight.data() + sampled_row * static_cast<std::size_t>(k);
            for (const std::int32_t token : tokens) {
                double sum = 0.0;
                const std::uint16_t* activation_row =
                    activation.data() + static_cast<std::size_t>(token) * k;
                for (std::int32_t column = 0; column < k; ++column) {
                    sum += static_cast<double>(weight_row[column]) *
                           static_cast<double>(bf16_to_f32(activation_row[column]));
                }
                const std::size_t index = static_cast<std::size_t>(token) * n + row;
                actual.push_back(static_cast<double>(bf16_to_f32(actual_bits[index])));
                expected.push_back(sum + static_cast<double>(bf16_to_f32(initial_residual[index])));
            }
        }
        failures += verify_reduction(label, actual, expected,
                                     a4 ? kA4Tolerance
                                        : (a4_residual && invocation.tokens >= residual_from ? kA4ResidualTolerance
                                                                                 : kA16Tolerance));
        // Repeat and compare with a copy streaming beside the calls (op-development.md: pipelined routes): the A4
        // MMA tiles (16, 257) and the TMA tile from 513 columns (513, 1088). The add is in place, so each run starts
        // from the initial residual.
        if (a4 && (invocation.tokens == 16 || invocation.tokens == 257 || invocation.tokens == 513 ||
                   invocation.tokens == 1088)) {
            failures += verify_repeatable(
                label + " repeated", 3, nullptr,
                [&] {
                    CUDA_CHECK(cudaMemcpyAsync(output.data(), initial_residual.data(), output.bytes(),
                                               cudaMemcpyHostToDevice, nullptr));
                    ops::linear_add(x, weight, residual, invocation.policy, workspace, nullptr, invocation.routes);
                },
                {{output.data(), output.bytes()}});
        }
    }

    failures += device_activation.verify_guards("NVFP4 linear_add activation");
    failures += device_weight.verify_guards("NVFP4 linear_add weight");
    failures += verify_preserved(
        device_activation,
        std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(activation.data()),
                                      activation.size() * sizeof(std::uint16_t)),
        "NVFP4 linear_add activation");
    failures += verify_preserved(device_weight, host_weight.payload, "NVFP4 linear_add weight");
    return failures;
}

} // namespace

INFERNIX_OP_TEST(linear_add_nvfp4) {
    if (infernix::test::cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures = 0;
    failures += run_shape(5120, 6144, 811U);
    failures += run_shape(5120, 17408, 821U);
    std::cout << (failures == 0 ? "OK" : "FAIL") << " NVFP4 linear_add\n";
    return failures == 0 ? 0 : 1;
}
