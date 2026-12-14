#include "infernix/ops/target_logprobs.h"
#include "ops/op_family.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

using namespace infernix;
using namespace infernix::test;

namespace {

constexpr ReductionCriterion kTargetLogprobsFp32Criterion{
    /*relative_l2=*/2.0e-5,
    /*gross_absolute=*/2.0e-4,
    /*gross_relative_to_max_reference=*/0.0,
};

// Column-major [T,C]: target t of column c at c*T+t.
std::vector<std::int32_t> make_targets(std::int32_t valid_rows, std::int32_t columns,
                                       std::int32_t per_column) {
    std::vector<std::int32_t> targets(static_cast<std::size_t>(columns) * per_column);
    for (std::size_t index = 0; index < targets.size(); ++index) {
        if (index % 4 == 0) {
            targets[index] = 0;
        } else if (index % 4 == 1) {
            targets[index] = valid_rows - 1;
        } else {
            targets[index] = static_cast<std::int32_t>((static_cast<std::uint64_t>(index + 1) *
                                                        7919u) %
                                                       static_cast<std::uint32_t>(valid_rows));
        }
    }
    return targets;
}

std::vector<std::uint16_t> make_random_logits(std::int32_t physical_rows, std::int32_t valid_rows,
                                              std::int32_t columns) {
    std::vector<std::uint16_t> logits(static_cast<std::size_t>(physical_rows) * columns);
    for (std::int32_t column = 0; column < columns; ++column) {
        const std::size_t base = static_cast<std::size_t>(column) * physical_rows;
        for (std::int32_t row = 0; row < valid_rows; ++row) {
            const std::uint32_t mixed = static_cast<std::uint32_t>(row) * 1664525u +
                                        static_cast<std::uint32_t>(column + 1) * 1013904223u;
            const float value = -24.0f + static_cast<float>(mixed % 6144u) * (1.0f / 128.0f);
            logits[base + static_cast<std::size_t>(row)] = f32_to_bf16(value);
        }
        for (std::int32_t row = valid_rows; row < physical_rows; ++row) {
            logits[base + static_cast<std::size_t>(row)] = f32_to_bf16(96.0f);
        }
    }
    return logits;
}

std::vector<std::uint16_t> make_uniform_logits(std::int32_t physical_rows, std::int32_t valid_rows,
                                               std::int32_t columns, float value) {
    std::vector<std::uint16_t> logits(static_cast<std::size_t>(physical_rows) * columns,
                                      f32_to_bf16(value));
    for (std::int32_t column = 0; column < columns; ++column) {
        const std::size_t base = static_cast<std::size_t>(column) * physical_rows;
        for (std::int32_t row = valid_rows; row < physical_rows; ++row) {
            logits[base + static_cast<std::size_t>(row)] = f32_to_bf16(112.0f);
        }
    }
    return logits;
}

std::vector<std::uint16_t> make_shift_logits(std::int32_t physical_rows, std::int32_t valid_rows,
                                             std::int32_t columns, float shift) {
    std::vector<std::uint16_t> logits(static_cast<std::size_t>(physical_rows) * columns);
    for (std::int32_t column = 0; column < columns; ++column) {
        const std::size_t base = static_cast<std::size_t>(column) * physical_rows;
        for (std::int32_t row = 0; row < valid_rows; ++row) {
            const int centered = (row * 37 + column * 11) % 65 - 32;
            const float value  = static_cast<float>(centered) * 0.25f + shift;
            logits[base + static_cast<std::size_t>(row)] = f32_to_bf16(value);
        }
        for (std::int32_t row = valid_rows; row < physical_rows; ++row) {
            logits[base + static_cast<std::size_t>(row)] = f32_to_bf16(120.0f);
        }
    }
    return logits;
}

std::vector<std::uint16_t> make_extreme_logits(std::int32_t physical_rows, std::int32_t valid_rows,
                                               std::int32_t columns) {
    std::vector<std::uint16_t> logits(static_cast<std::size_t>(physical_rows) * columns);
    constexpr float values[] = {-80.0f, -32.0f, -1.0f, 0.0f, 1.0f, 32.0f, 80.0f};
    for (std::int32_t column = 0; column < columns; ++column) {
        const std::size_t base = static_cast<std::size_t>(column) * physical_rows;
        for (std::int32_t row = 0; row < valid_rows; ++row) {
            const auto index = static_cast<std::size_t>(row + column) % std::size(values);
            logits[base + static_cast<std::size_t>(row)] = f32_to_bf16(values[index]);
        }
        for (std::int32_t row = valid_rows; row < physical_rows; ++row) {
            logits[base + static_cast<std::size_t>(row)] = f32_to_bf16(120.0f);
        }
    }
    return logits;
}

std::vector<double> target_logprobs_oracle(const std::vector<std::uint16_t>& logits,
                                           const std::vector<std::int32_t>& targets,
                                           std::int32_t physical_rows, std::int32_t valid_rows,
                                           std::int32_t per_column) {
    std::vector<double> expected(targets.size());
    const std::size_t columns = targets.size() / static_cast<std::size_t>(per_column);
    for (std::size_t column = 0; column < columns; ++column) {
        const std::size_t base = column * static_cast<std::size_t>(physical_rows);
        double maximum         = -std::numeric_limits<double>::infinity();
        for (std::int32_t row = 0; row < valid_rows; ++row) {
            maximum = std::max(maximum, static_cast<double>(bf16_to_f32(logits[base + row])));
        }
        double sum = 0.0;
        for (std::int32_t row = 0; row < valid_rows; ++row) {
            sum += std::exp(static_cast<double>(bf16_to_f32(logits[base + row])) - maximum);
        }
        for (std::int32_t target = 0; target < per_column; ++target) {
            const std::size_t index = column * static_cast<std::size_t>(per_column) +
                                      static_cast<std::size_t>(target);
            expected[index] = static_cast<double>(bf16_to_f32(logits[base + targets[index]])) -
                              maximum - std::log(sum);
        }
    }
    return expected;
}

std::vector<double> fp32_as_double(const void* device, std::size_t count) {
    const auto values = from_device<float>(device, count);
    return {values.begin(), values.end()};
}

int run_case(const std::string& label, std::int32_t physical_rows, std::int32_t valid_rows,
             std::int32_t columns, const std::vector<std::uint16_t>& logits,
             std::int32_t per_column = 1) {
    const auto targets  = make_targets(valid_rows, columns, per_column);
    const auto expected =
        target_logprobs_oracle(logits, targets, physical_rows, valid_rows, per_column);

    GuardedDeviceBuffer device_logits(logits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_targets(targets.size() * sizeof(std::int32_t));
    GuardedDeviceBuffer device_output(targets.size() * sizeof(float));
    device_logits.copy_from_host(logits.data(), device_logits.bytes());
    device_targets.copy_from_host(targets.data(), device_targets.bytes());
    device_output.fill(0xcd);

    Tensor logits_tensor(device_logits.data(), DType::BF16, {physical_rows, columns});
    Tensor targets_tensor(device_targets.data(), DType::I32, {per_column, columns});
    Tensor output_tensor(device_output.data(), DType::FP32, {per_column, columns});
    ops::target_logprobs(logits_tensor, targets_tensor, valid_rows, output_tensor, nullptr);
    cuda_synchronize();

    int failures = verify_reduction(label, fp32_as_double(device_output.data(), targets.size()),
                                    expected, kTargetLogprobsFp32Criterion);
    failures +=
        verify_exact((label + " preserves logits").c_str(),
                     from_device<std::uint16_t>(device_logits.data(), logits.size()), logits);
    failures +=
        verify_exact((label + " preserves targets").c_str(),
                     from_device<std::int32_t>(device_targets.data(), targets.size()), targets);
    failures += device_logits.verify_guards(label + " logits guards");
    failures += device_targets.verify_guards(label + " target guards");
    failures += device_output.verify_guards(label + " output guards");
    return failures;
}

// FP32 logits (the Qwen3.8-Flash-Next head's) with detail below BF16 precision, so a kernel that read
// them as BF16 would miss the criterion; the oracle evaluates the formula in FP64 from the FP32 values.
int run_case_fp32(const std::string& label, std::int32_t physical_rows, std::int32_t valid_rows,
                  std::int32_t columns, std::int32_t per_column = 1) {
    std::vector<float> logits(static_cast<std::size_t>(physical_rows) * columns);
    for (std::int32_t column = 0; column < columns; ++column) {
        const std::size_t base = static_cast<std::size_t>(column) * physical_rows;
        for (std::int32_t row = 0; row < physical_rows; ++row) {
            const std::uint32_t mixed = static_cast<std::uint32_t>(row) * 2654435761u +
                                        static_cast<std::uint32_t>(column + 1) * 40503u;
            logits[base + static_cast<std::size_t>(row)] =
                row < valid_rows ? -20.0f + static_cast<float>(mixed % 1000003u) * (24.0f / 1000003.0f) : 90.0f;
        }
    }
    const auto targets = make_targets(valid_rows, columns, per_column);
    std::vector<double> expected(targets.size());
    for (std::int32_t column = 0; column < columns; ++column) {
        const std::size_t base = static_cast<std::size_t>(column) * physical_rows;
        double maximum         = -std::numeric_limits<double>::infinity();
        for (std::int32_t row = 0; row < valid_rows; ++row) { maximum = std::max(maximum, static_cast<double>(logits[base + row])); }
        double sum = 0.0;
        for (std::int32_t row = 0; row < valid_rows; ++row) { sum += std::exp(static_cast<double>(logits[base + row]) - maximum); }
        for (std::int32_t target = 0; target < per_column; ++target) {
            const std::size_t index = static_cast<std::size_t>(column) * per_column + target;
            expected[index] = static_cast<double>(logits[base + targets[index]]) - maximum - std::log(sum);
        }
    }
    GuardedDeviceBuffer device_logits(logits.size() * sizeof(float));
    GuardedDeviceBuffer device_targets(targets.size() * sizeof(std::int32_t));
    GuardedDeviceBuffer device_output(targets.size() * sizeof(float));
    device_logits.copy_from_host(logits.data(), device_logits.bytes());
    device_targets.copy_from_host(targets.data(), device_targets.bytes());
    device_output.fill(0xcd);
    Tensor logits_tensor(device_logits.data(), DType::FP32, {physical_rows, columns});
    Tensor targets_tensor(device_targets.data(), DType::I32, {per_column, columns});
    Tensor output_tensor(device_output.data(), DType::FP32, {per_column, columns});
    ops::target_logprobs(logits_tensor, targets_tensor, valid_rows, output_tensor, nullptr);
    cuda_synchronize();
    int failures = verify_reduction(label, fp32_as_double(device_output.data(), targets.size()), expected,
                                    kTargetLogprobsFp32Criterion);
    failures += verify_exact((label + " preserves logits").c_str(), from_device<float>(device_logits.data(), logits.size()),
                             logits);
    failures += device_logits.verify_guards(label + " logits guards");
    failures += device_output.verify_guards(label + " output guards");
    return failures;
}

// RX-109: near-certain columns at the real vocabulary (248,077 of 248,320 rows, the padding at +100), each output
// checked on its own against FP64 x_t - M - log1p(sum of exp(x - M) over the other rows). A shared relative L2 lets
// the ordinary log-probabilities hide a near-zero one; the old reduction reported 0 for -2.3e-8 and -4.0e-5 and lost
// 3 % of -3.4e-6. The winner moves across thread boundaries (row 0, 255, 256 and the last), ties (two zeros, and -0.0
// beside +0.0) and an ordinary spread column control. BF16 and FP32 storage.
struct NearCertainColumn {
    std::int32_t winner;
    std::int32_t second; // a tied maximum, or -1
    float second_value;
    float other;
    float sparse; // every 256th row other than the winner's, when not NaN
    bool spread;  // the ordinary control: row r at -((571 r + 53) mod 2000) / 80
};

int run_near_certain_cases(DType dtype) {
    constexpr std::int32_t kPhysical = 248320, kValid = 248077, kPerColumn = 3;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const std::vector<NearCertainColumn> specs = {
        {0, -1, 0.0f, -30.0f, nan, false},         {0, -1, 0.0f, -80.0f, -17.0f, false},
        {0, -1, 0.0f, -25.0f, nan, false},         {255, -1, 0.0f, -30.0f, nan, false},
        {256, -1, 0.0f, -30.0f, nan, false},       {kValid - 1, -1, 0.0f, -30.0f, nan, false},
        {7, 300, 0.0f, -30.0f, nan, false},        {5, 900, 0.0f, -30.0f, nan, false},
        {0, -1, 0.0f, 0.0f, nan, true},
    };
    const auto columns = static_cast<std::int32_t>(specs.size());
    std::vector<float> values(static_cast<std::size_t>(kPhysical) * columns);
    std::vector<std::int32_t> targets(static_cast<std::size_t>(columns) * kPerColumn);
    for (std::int32_t c = 0; c < columns; ++c) {
        const NearCertainColumn& s = specs[static_cast<std::size_t>(c)];
        float* col                 = values.data() + static_cast<std::size_t>(c) * kPhysical;
        for (std::int32_t r = 0; r < kPhysical; ++r) {
            if (r >= kValid) {
                col[r] = 100.0f;
            } else if (s.spread) {
                col[r] = -static_cast<float>((571 * r + 53) % 2000) / 80.0f;
            } else {
                col[r] = !std::isnan(s.sparse) && r % 256 == 0 ? s.sparse : s.other;
            }
        }
        col[s.winner] = c == 7 ? -0.0f : 0.0f; // column 7: -0.0 beside +0.0
        if (s.second >= 0) { col[s.second] = s.second_value; }
        std::int32_t* t = targets.data() + static_cast<std::size_t>(c) * kPerColumn;
        t[0]            = s.winner;
        t[1]            = s.second >= 0 ? s.second : (s.winner + 1) % kValid;
        t[2]            = (s.winner + 4099) % kValid;
    }
    if (dtype == DType::BF16) {
        for (float& v : values) { v = bf16_to_f32(f32_to_bf16(v)); }
    }
    std::vector<double> expected(targets.size());
    for (std::int32_t c = 0; c < columns; ++c) {
        const float* col = values.data() + static_cast<std::size_t>(c) * kPhysical;
        double maximum   = -std::numeric_limits<double>::infinity();
        std::int32_t first = 0;
        for (std::int32_t r = 0; r < kValid; ++r) {
            if (static_cast<double>(col[r]) > maximum) { maximum = col[r], first = r; }
        }
        double tail = 0.0;
        for (std::int32_t r = 0; r < kValid; ++r) {
            if (r != first) { tail += std::exp(static_cast<double>(col[r]) - maximum); }
        }
        for (std::int32_t k = 0; k < kPerColumn; ++k) {
            const std::size_t i = static_cast<std::size_t>(c) * kPerColumn + k;
            expected[i]         = static_cast<double>(col[targets[i]]) - maximum - std::log1p(tail);
        }
    }
    std::vector<std::uint8_t> bytes;
    if (dtype == DType::BF16) {
        std::vector<std::uint16_t> half(values.size());
        for (std::size_t i = 0; i < values.size(); ++i) { half[i] = f32_to_bf16(values[i]); }
        bytes.assign(reinterpret_cast<const std::uint8_t*>(half.data()),
                     reinterpret_cast<const std::uint8_t*>(half.data()) + half.size() * 2);
    } else {
        bytes.assign(reinterpret_cast<const std::uint8_t*>(values.data()),
                     reinterpret_cast<const std::uint8_t*>(values.data()) + values.size() * 4);
    }
    GuardedDeviceBuffer device_logits(bytes.size());
    GuardedDeviceBuffer device_targets(targets.size() * sizeof(std::int32_t));
    GuardedDeviceBuffer device_output(targets.size() * sizeof(float));
    device_logits.copy_from_host(bytes.data(), bytes.size());
    device_targets.copy_from_host(targets.data(), device_targets.bytes());
    device_output.fill(0xcd);
    Tensor logits_tensor(device_logits.data(), dtype, {kPhysical, columns});
    Tensor targets_tensor(device_targets.data(), DType::I32, {kPerColumn, columns});
    Tensor output_tensor(device_output.data(), DType::FP32, {kPerColumn, columns});
    ops::target_logprobs(logits_tensor, targets_tensor, kValid, output_tensor, nullptr);
    cuda_synchronize();
    const auto got  = from_device<float>(device_output.data(), targets.size());
    const std::string label = std::string("target_logprobs near-certain ") + (dtype == DType::BF16 ? "BF16" : "FP32");
    int failures = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double error = std::fabs(static_cast<double>(got[i]) - expected[i]);
        if (!(error <= 2.0e-5 * std::fabs(expected[i]) + 1.0e-30)) {
            std::cerr << label << ": column " << i / kPerColumn << " target " << targets[i] << " got " << got[i]
                      << " want " << expected[i] << '\n';
            ++failures;
        }
    }
    failures += device_logits.verify_guards(label + " logits guards");
    failures += device_output.verify_guards(label + " output guards");
    return failures;
}

template <class Function>
int expect_invalid(const char* label, Function&& function) {
    try {
        function();
    } catch (const std::invalid_argument&) { return 0; } catch (const std::exception& error) {
        std::cerr << label << ": expected invalid_argument, got " << error.what() << '\n';
        return 1;
    }
    std::cerr << label << ": expected invalid_argument\n";
    return 1;
}

int run_validation_cases() {
    DeviceBuffer logits_data(8 * 3 * sizeof(std::uint16_t));
    DeviceBuffer targets_data(3 * sizeof(std::int32_t));
    DeviceBuffer output_data(3 * sizeof(float));
    Tensor logits(logits_data.p, DType::BF16, {8, 3});
    Tensor targets(targets_data.p, DType::I32, {1, 3});
    Tensor output(output_data.p, DType::FP32, {1, 3});

    int failures = 0;
    failures += expect_invalid("target_logprobs rejects valid_rows=0",
                               [&] { ops::target_logprobs(logits, targets, 0, output, nullptr); });
    failures += expect_invalid("target_logprobs rejects valid_rows>physical_rows",
                               [&] { ops::target_logprobs(logits, targets, 9, output, nullptr); });
    failures += expect_invalid("target_logprobs rejects target shape mismatch", [&] {
        Tensor wrong_targets(targets_data.p, DType::I32, {1, 2});
        ops::target_logprobs(logits, wrong_targets, 8, output, nullptr);
    });
    failures += expect_invalid("target_logprobs rejects output target-count mismatch", [&] {
        Tensor wrong_output(output_data.p, DType::FP32, {3, 1});
        ops::target_logprobs(logits, targets, 8, wrong_output, nullptr);
    });
    failures += expect_invalid("target_logprobs rejects I32 logits", [&] {
        Tensor wrong_logits(logits_data.p, DType::I32, {8, 3});
        ops::target_logprobs(wrong_logits, targets, 8, output, nullptr);
    });
    failures += expect_invalid("target_logprobs rejects output dtype", [&] {
        Tensor wrong_output(output_data.p, DType::BF16, {1, 3});
        ops::target_logprobs(logits, targets, 8, wrong_output, nullptr);
    });
    failures += expect_invalid("target_logprobs rejects non-contiguous logits", [&] {
        Tensor strided_logits = logits;
        strided_logits.nb[1] += 2;
        ops::target_logprobs(strided_logits, targets, 8, output, nullptr);
    });
    failures += expect_invalid("target_logprobs rejects null output", [&] {
        Tensor null_output(nullptr, DType::FP32, {1, 3});
        ops::target_logprobs(logits, targets, 8, null_output, nullptr);
    });
    failures += expect_invalid("target_logprobs rejects output alias", [&] {
        Tensor alias_output(logits_data.p, DType::FP32, {1, 3});
        ops::target_logprobs(logits, targets, 8, alias_output, nullptr);
    });
    failures += expect_invalid("target_logprobs rejects non-matrix logits", [&] {
        Tensor rank_three = logits;
        rank_three.ne[2]  = 2;
        ops::target_logprobs(rank_three, targets, 8, output, nullptr);
    });
    return failures;
}

} // namespace

INFERNIX_OP_TEST(target_logprobs) {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }

    int failures = 0;
    failures += run_case("target_logprobs full vocabulary C=3", 248320, 248077, 3,
                         make_random_logits(248320, 248077, 3));
    failures += run_case("target_logprobs non-aligned rows C=1025", 523, 509, 1025,
                         make_random_logits(523, 509, 1025));
    failures += run_case("target_logprobs full vocabulary T=32", 248320, 248077, 5,
                         make_random_logits(248320, 248077, 5), 32);
    failures += run_case("target_logprobs T=300 beyond one CTA pass", 523, 509, 7,
                         make_random_logits(523, 509, 7), 300);
    failures += run_case("target_logprobs uniform logits", 263, 257, 1024,
                         make_uniform_logits(263, 257, 1024, 3.5f));
    failures +=
        run_case("target_logprobs one valid row", 13, 1, 7, make_uniform_logits(13, 1, 7, -7.0f));
    failures += run_case("target_logprobs extreme finite logits", 263, 257, 17,
                         make_extreme_logits(263, 257, 17));
    failures += run_case("target_logprobs base for constant shift", 257, 257, 31,
                         make_shift_logits(257, 257, 31, 0.0f));
    failures += run_case("target_logprobs shifted logits", 257, 257, 31,
                         make_shift_logits(257, 257, 31, 32.0f));
    failures += run_case_fp32("target_logprobs FP32 full vocabulary C=3", 248320, 248077, 3);
    failures += run_case_fp32("target_logprobs FP32 T=40 C=257", 523, 509, 257, 40);
    failures += run_near_certain_cases(DType::BF16);
    failures += run_near_certain_cases(DType::FP32);
    failures += run_validation_cases();

    std::cout << (failures ? "FAIL" : "OK") << " target_logprobs\n";
    return failures ? 1 : 0;
}
