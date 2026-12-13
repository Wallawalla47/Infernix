#include "infernix/ops/add_bias.h"
#include "ops/op_family.h"
#include "ops/op_tester.h"

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace infernix;
using namespace infernix::test;

namespace {

constexpr PointwiseCriterion add_bias_bf16_criterion() {
    return {/*absolute*/ 0.0, /*relative*/ 3.95e-3};
}

std::vector<std::uint16_t> encode_bf16(const std::vector<float>& values) {
    std::vector<std::uint16_t> bits(values.size());
    for (std::size_t index = 0; index < values.size(); ++index) {
        bits[index] = f32_to_bf16(values[index]);
    }
    return bits;
}

std::vector<double> add_bias_oracle(const std::vector<float>& bias,
                                    const std::vector<float>& input) {
    std::vector<double> expected(input.size());
    for (std::size_t index = 0; index < input.size(); ++index) {
        expected[index] =
            static_cast<double>(input[index]) + static_cast<double>(bias[index % bias.size()]);
    }
    return expected;
}

int run_case(const char* label, std::int32_t rows, std::int32_t columns, std::uint32_t seed) {
    const std::size_t count = static_cast<std::size_t>(rows) * columns;
    std::vector<float> bias(rows), input(count);
    fill_uniform(bias, seed, -2.0f, 2.0f);
    fill_uniform(input, seed + 1, -8.0f, 8.0f);
    round_to_bf16(bias);
    round_to_bf16(input);

    const auto expected   = add_bias_oracle(bias, input);
    const auto bias_bits  = encode_bf16(bias);
    const auto input_bits = encode_bf16(input);
    GuardedDeviceBuffer device_bias(bias_bits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_input(input_bits.size() * sizeof(std::uint16_t));
    device_bias.copy_from_host(bias_bits.data(), device_bias.bytes());
    device_input.copy_from_host(input_bits.data(), device_input.bytes());

    Tensor bias_tensor(device_bias.data(), DType::BF16, {rows});
    Tensor input_tensor(device_input.data(), DType::BF16, {rows, columns});
    ops::add_bias(bias_tensor, input_tensor, nullptr);
    cuda_synchronize();

    int failures = verify_pointwise(label, from_device_bf16(device_input.data(), count), expected,
                                    add_bias_bf16_criterion());
    failures +=
        verify_exact("add_bias bias unchanged",
                     from_device<std::uint16_t>(device_bias.data(), bias_bits.size()), bias_bits);
    failures += device_bias.verify_guards("add_bias bias");
    failures += device_input.verify_guards("add_bias input");
    return failures;
}

// A zero dimension before a negative one is still refused (the element count used to stop at the zero, CU-23).
// Tensor's constructor refuses both, so the dimensions are written after it, as a view's arithmetic could.
int run_negative_after_zero_case() {
    try {
        Tensor bias(nullptr, DType::BF16, {1});
        Tensor x(nullptr, DType::BF16, {1, 1});
        bias.ne[0] = 0;
        x.ne[0]    = 0;
        x.ne[1]    = -1;
        ops::add_bias(bias, x, nullptr);
    } catch (const std::invalid_argument&) {
        return 0;
    }
    std::cout << "add_bias accepted a negative dimension after a zero one\n";
    return 1;
}

} // namespace

INFERNIX_OP_TEST(add_bias) {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }

    int failures = 0;
    failures += run_case("add_bias [1152,1]", 1152, 1, 101u);
    failures += run_case("add_bias [3456,64]", 3456, 64, 201u);
    failures += run_case("add_bias [4304,257]", 4304, 257, 301u);
    // The BF16x2 route (an even width that is not a multiple of 8) and the scalar route (odd).
    failures += run_case("add_bias [1154,33]", 1154, 33, 401u);
    failures += run_case("add_bias [1151,7]", 1151, 7, 501u);
    failures += run_negative_after_zero_case();
    std::cout << (failures ? "FAIL" : "OK") << " add_bias\n";
    return failures ? 1 : 0;
}
