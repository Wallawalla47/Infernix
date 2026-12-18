#include "infernix/ops/gated_rmsnorm.h"
#include "ops/op_family.h"
#include "core/device.h"
#include "ops/norm_test_common.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

using namespace infernix;
using namespace infernix::test;
using namespace infernix::test::norm;

namespace {

constexpr ReductionCriterion gated_rmsnorm_bf16_criterion() {
    return {/*relative_l2*/ 1.85e-3, /*gross_absolute*/ 4.5e-5,
            /*gross_relative_to_max_reference*/ 2.8e-3};
}

std::vector<double> gated_rmsnorm_oracle(const std::vector<float>& input,
                                         const std::vector<float>& weight,
                                         const std::vector<float>& gate, const Shape& shape) {
    std::vector<double> output(input.size());
    const auto row_count = static_cast<std::int64_t>(shape.rows) * shape.tokens;
    for (std::int64_t row = 0; row < row_count; ++row) {
        const std::size_t base = static_cast<std::size_t>(row) * shape.d;
        double sum_squares     = 0.0;
        for (std::int32_t column = 0; column < shape.d; ++column) {
            const double value = input[base + column];
            sum_squares += value * value;
        }
        const double inverse = 1.0 / std::sqrt(sum_squares / static_cast<double>(shape.d) + kEps);
        for (std::int32_t column = 0; column < shape.d; ++column) {
            const double gate_value = gate[base + column];
            const double silu       = gate_value / (1.0 + std::exp(-gate_value));
            output[base + column]   = static_cast<double>(input[base + column]) * inverse *
                                    static_cast<double>(weight[column]) * silu;
        }
    }
    return output;
}

int run_case(DeviceExecutionView execution, const char* label, const Shape& shape,
             std::uint32_t seed, float input_scale = 4.0F, bool bf16x2_unaligned = false,
             bool graph = false) {
    const std::size_t count = shape.elements();
    std::vector<float> input(count), weight(shape.d), gate(count);
    fill_uniform(input, seed, -input_scale, input_scale);
    fill_uniform(weight, seed + 1U, 0.25F, 1.75F);
    fill_uniform(gate, seed + 2U, -5.0F, 5.0F);
    gate.front() = 0.0F;
    gate.back()  = -0.0F;
    round_to_bf16(input);
    round_to_bf16(weight);
    round_to_bf16(gate);
    std::vector<double> reference = gated_rmsnorm_oracle(input, weight, gate, shape);

    DeviceInput device_input  = make_input(input, bf16x2_unaligned);
    DeviceInput device_weight = make_input(weight, bf16x2_unaligned);
    DeviceInput device_gate   = make_input(gate, bf16x2_unaligned);
    const std::size_t leading = bf16x2_unaligned ? sizeof(std::uint16_t) : 0;
    GuardedDeviceBuffer output(leading + count * sizeof(std::uint16_t));
    output.fill(0xff);
    void* output_data = static_cast<std::uint8_t*>(output.data()) + leading;

    Tensor input_tensor = tensor_for(device_input.data, shape);
    Tensor weight_tensor(device_weight.data, DType::BF16, {shape.d});
    Tensor gate_tensor   = tensor_for(device_gate.data, shape);
    Tensor output_tensor = tensor_for(output_data, shape);
    ops::gated_rmsnorm(input_tensor, weight_tensor, gate_tensor, kEps, output_tensor, execution);
    cuda_synchronize();

    if (graph) {
        cudaStream_t stream;
        cudaGraph_t captured;
        cudaGraphExec_t executable;
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        ops::gated_rmsnorm(input_tensor, weight_tensor, gate_tensor, kEps, output_tensor,
                           execution.on_stream(stream));
        CUDA_CHECK(cudaStreamEndCapture(stream, &captured));
        CUDA_CHECK(cudaGraphInstantiate(&executable, captured, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphLaunch(executable, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        for (std::size_t i = 0; i < gate.size(); ++i) {
            gate[i]                                                   = -gate[i];
            device_gate.expected[i + leading / sizeof(std::uint16_t)] = f32_to_bf16(gate[i]);
        }
        CUDA_CHECK(cudaMemcpyAsync(device_gate.storage.p, device_gate.expected.data(),
                                   device_gate.storage.bytes, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaGraphLaunch(executable, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaGraphExecDestroy(executable));
        CUDA_CHECK(cudaGraphDestroy(captured));
        CUDA_CHECK(cudaStreamDestroy(stream));
        reference = gated_rmsnorm_oracle(input, weight, gate, shape);
    }

    int failures = verify_reduction(label, from_device_bf16(output_data, count), reference,
                                    gated_rmsnorm_bf16_criterion());
    failures += verify_output_storage(std::string(label) + " output", output, bf16x2_unaligned);
    failures += verify_preserved(std::string(label) + " preserves input", device_input);
    failures += verify_preserved(std::string(label) + " preserves weight", device_weight);
    failures += verify_preserved(std::string(label) + " preserves gate", device_gate);
    return failures;
}

// gated_rmsnorm_gate_first's criterion: the forms' relative L2, with a gross limit that admits the BF16 output's own
// rounding wherever the largest output sits. Half a BF16 step is up to 2^-8 (3.9e-3) of a value just above a power of
// two, and gating first puts the largest outputs there (first run, 2026-12-18: 8.0308 stored as 8, correctly rounded,
// 3.8e-3 of it, over the forms' 2.8e-3).
constexpr ReductionCriterion gate_first_criterion() {
    return {/*relative_l2*/ 1.85e-3, /*gross_absolute*/ 4.5e-5, /*gross_relative_to_max_reference*/ 4.0e-3};
}

// gated_rmsnorm_gate_first at Mistral 5's GDP shape: rows of 64 over 24 heads and T tokens, each head its own weights.
// The oracle gates first: u = x * SiLU(z), normalized over the row, times the row's head weights, in FP64.
int run_gate_first_case(DeviceExecutionView execution, int tokens, std::uint32_t seed, float input_scale = 4.0F) {
    constexpr int kD = 64, kHeads = 24;
    const std::string label = "gated_rmsnorm_gate_first [64,24," + std::to_string(tokens) + "]";
    const std::size_t count = static_cast<std::size_t>(kD) * kHeads * tokens;
    std::vector<float> input(count), weight(static_cast<std::size_t>(kD) * kHeads), gate(count);
    fill_uniform(input, seed, -input_scale, input_scale);
    fill_uniform(weight, seed + 1U, 0.25F, 1.75F);
    fill_uniform(gate, seed + 2U, -5.0F, 5.0F);
    round_to_bf16(input);
    round_to_bf16(weight);
    round_to_bf16(gate);
    std::vector<double> reference(count);
    for (std::size_t row = 0; row < count / kD; ++row) {
        const std::size_t base = row * kD, head = row % kHeads;
        std::vector<double> u(kD);
        double sum_squares = 0.0;
        for (int d = 0; d < kD; ++d) {
            const double z = gate[base + d];
            u[d]           = static_cast<double>(input[base + d]) * (z / (1.0 + std::exp(-z)));
            sum_squares += u[d] * u[d];
        }
        const double inverse = 1.0 / std::sqrt(sum_squares / kD + kEps);
        for (int d = 0; d < kD; ++d) { reference[base + d] = u[d] * inverse * weight[head * kD + d]; }
    }
    DeviceInput device_input  = make_input(input, false);
    DeviceInput device_weight = make_input(weight, false);
    DeviceInput device_gate   = make_input(gate, false);
    GuardedDeviceBuffer output(count * sizeof(std::uint16_t));
    output.fill(0xff);
    Tensor x(device_input.data, DType::BF16, {kD, kHeads, tokens});
    Tensor w(device_weight.data, DType::BF16, {kD, kHeads});
    Tensor z(device_gate.data, DType::BF16, {kD, kHeads, tokens});
    Tensor out(output.data(), DType::BF16, {kD, kHeads, tokens});
    ops::gated_rmsnorm_gate_first(x, w, z, kEps, out, execution);
    cuda_synchronize();
    int failures = verify_reduction(label, from_device_bf16(output.data(), count), reference,
                                    gate_first_criterion());
    failures += verify_output_storage(label + " output", output, false);
    failures += verify_preserved(label + " preserves input", device_input);
    failures += verify_preserved(label + " preserves weight", device_weight);
    failures += verify_preserved(label + " preserves gate", device_gate);

    // Refusals: 128-element rows, and weight rows that do not divide the row count.
    const auto refused = [&](const char* what, const Tensor& xt, const Tensor& wt) {
        try {
            Tensor o = out;
            ops::gated_rmsnorm_gate_first(xt, wt, xt, kEps, o, execution);
        } catch (const std::invalid_argument&) {
            return 0;
        }
        std::cerr << label << ": accepted " << what << '\n';
        return 1;
    };
    if (tokens == 7) {
        failures += refused("128-element rows", Tensor(device_input.data, DType::BF16, {128, kHeads / 2, tokens}),
                            Tensor(device_weight.data, DType::BF16, {128, kHeads / 2}));
        failures += refused("5 weight rows for 168 rows", x, Tensor(device_weight.data, DType::BF16, {kD, 5}));
    }
    return failures;
}

} // namespace

INFERNIX_OP_TEST(gated_rmsnorm) {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }

    DeviceContext device;
    // Fixture initialization uses the default stream; keep the eager call ordered with it.
    const auto execution = device.execution_view().on_stream(nullptr);
    int failures         = 0;
    failures += run_case(execution, "gated_rmsnorm [128,48,1]", {128, 48}, 1401U);
    for (int columns : {2, 7, 16, 48, 56, 57, 64, 96, 128}) {
        const std::string label = "gated_rmsnorm target [128,48," + std::to_string(columns) + "]";
        failures += run_case(execution, label.c_str(), {128, 48, columns}, 1420U + columns, 4.0F,
                             false, columns == 56 || columns == 57 || columns == 128);
    }
    failures += run_case(execution, "gated_rmsnorm [128,32,7]", {128, 32, 7}, 1402U);
    failures += run_case(execution, "gated_rmsnorm [128,32,128]", {128, 32, 128}, 1403U);
    failures += run_case(execution, "gated_rmsnorm near-zero [128,32]", {128, 32}, 1404U, 1.0e-5F);
    failures +=
        run_case(execution, "gated_rmsnorm unaligned [128,48]", {128, 48}, 1405U, 4.0F, true);
    for (const int tokens : {1, 7, 64, 257}) { failures += run_gate_first_case(execution, tokens, 1500U + tokens); }
    failures += run_gate_first_case(execution, 33, 1600U, 1.0e-5F); // near-zero rows
    std::cout << (failures ? "FAIL" : "OK") << " gated_rmsnorm\n";
    return failures ? 1 : 0;
}
