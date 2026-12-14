#include "infernix/ops/top_logprobs.h"
#include "ops/op_family.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

using namespace infernix;
using namespace infernix::test;

namespace {

constexpr ReductionCriterion kTopLogprobsFp32Criterion{
    /*relative_l2=*/2.0e-5,
    /*gross_absolute=*/2.0e-4,
    /*gross_relative_to_max_reference=*/0.0,
};

// Padding rows get a value above every valid one, so selecting one fails the exact ids check.
constexpr float kPaddingValue = 120.0f;

std::vector<std::uint16_t> make_logits(std::int32_t physical_rows, std::int32_t valid_rows,
                                       std::int32_t columns, float (*value)(std::int32_t row,
                                                                           std::int32_t column)) {
    std::vector<std::uint16_t> logits(static_cast<std::size_t>(physical_rows) * columns);
    for (std::int32_t column = 0; column < columns; ++column) {
        const std::size_t base = static_cast<std::size_t>(column) * physical_rows;
        for (std::int32_t row = 0; row < physical_rows; ++row) {
            logits[base + static_cast<std::size_t>(row)] =
                f32_to_bf16(row < valid_rows ? value(row, column) : kPaddingValue);
        }
    }
    return logits;
}

// About 6144 distinct values on a 1/128 grid, rounded to BF16: frequent ties in long columns.
float random_value(std::int32_t row, std::int32_t column) {
    const std::uint32_t mixed = static_cast<std::uint32_t>(row) * 1664525u +
                                static_cast<std::uint32_t>(column + 1) * 1013904223u;
    return -24.0f + static_cast<float>(mixed % 6144u) * (1.0f / 128.0f);
}

float uniform_value(std::int32_t, std::int32_t) { return 3.5f; }

float extreme_value(std::int32_t row, std::int32_t column) {
    constexpr float values[] = {-80.0f, -32.0f, -1.0f, 0.0f, 1.0f, 32.0f, 80.0f};
    return values[static_cast<std::size_t>(row + column) % std::size(values)];
}

// Zeros of both signs are equal values and rank by row.
float signed_zero_value(std::int32_t row, std::int32_t column) {
    switch ((row + column) % 3) {
    case 0: return -0.0f;
    case 1: return 0.0f;
    default: return -1.0f;
    }
}

// FP32 logits (the Qwen3.8-Flash-Next head's): values 2^-20 apart that BF16 would merge, so reading
// them as BF16 breaks the exact ids.
std::vector<float> make_fp32_logits(std::int32_t physical_rows, std::int32_t valid_rows, std::int32_t columns) {
    std::vector<float> logits(static_cast<std::size_t>(physical_rows) * columns);
    for (std::int32_t column = 0; column < columns; ++column) {
        const std::size_t base = static_cast<std::size_t>(column) * physical_rows;
        for (std::int32_t row = 0; row < physical_rows; ++row) {
            const std::uint32_t mixed = static_cast<std::uint32_t>(row) * 2654435761u +
                                        static_cast<std::uint32_t>(column + 1) * 40503u;
            logits[base + static_cast<std::size_t>(row)] =
                row < valid_rows ? 1.0f + static_cast<float>(mixed % 4096u) * 0x1p-20f : kPaddingValue;
        }
    }
    return logits;
}

double logit_value(std::uint16_t bf16) { return static_cast<double>(bf16_to_f32(bf16)); }
double logit_value(float fp32) { return static_cast<double>(fp32); }

struct Expected {
    std::vector<std::int32_t> ids;
    std::vector<double> logprobs;
};

template <class Storage>
Expected oracle(const std::vector<Storage>& logits, std::int32_t physical_rows,
                std::int32_t valid_rows, std::int32_t columns, std::int32_t count) {
    Expected expected;
    std::vector<std::int32_t> rows(static_cast<std::size_t>(valid_rows));
    for (std::int32_t column = 0; column < columns; ++column) {
        const std::size_t base = static_cast<std::size_t>(column) * physical_rows;
        const auto value       = [&](std::int32_t row) {
            return logit_value(logits[base + static_cast<std::size_t>(row)]);
        };
        double maximum = -std::numeric_limits<double>::infinity();
        for (std::int32_t row = 0; row < valid_rows; ++row) { maximum = std::max(maximum, value(row)); }
        double sum = 0.0;
        for (std::int32_t row = 0; row < valid_rows; ++row) { sum += std::exp(value(row) - maximum); }
        const double lse = maximum + std::log(sum);
        std::iota(rows.begin(), rows.end(), 0);
        std::stable_sort(rows.begin(), rows.end(),
                         [&](std::int32_t lhs, std::int32_t rhs) { return value(lhs) > value(rhs); });
        for (std::int32_t rank = 0; rank < count; ++rank) {
            expected.ids.push_back(rows[static_cast<std::size_t>(rank)]);
            expected.logprobs.push_back(value(rows[static_cast<std::size_t>(rank)]) - lse);
        }
    }
    return expected;
}

template <class Storage>
int run_case(const std::string& label, std::int32_t physical_rows, std::int32_t valid_rows,
             std::int32_t columns, std::int32_t count, const std::vector<Storage>& logits) {
    const Expected expected = oracle(logits, physical_rows, valid_rows, columns, count);
    const std::size_t outputs = static_cast<std::size_t>(count) * columns;
    constexpr DType kLogits   = sizeof(Storage) == 4 ? DType::FP32 : DType::BF16;

    GuardedDeviceBuffer device_logits(logits.size() * sizeof(Storage));
    GuardedDeviceBuffer device_ids(outputs * sizeof(std::int32_t));
    GuardedDeviceBuffer device_output(outputs * sizeof(float));
    device_logits.copy_from_host(logits.data(), device_logits.bytes());
    device_ids.fill(0xcd);
    device_output.fill(0xcd);

    Tensor logits_tensor(device_logits.data(), kLogits, {physical_rows, columns});
    Tensor ids_tensor(device_ids.data(), DType::I32, {count, columns});
    Tensor output_tensor(device_output.data(), DType::FP32, {count, columns});
    ops::top_logprobs(logits_tensor, valid_rows, ids_tensor, output_tensor, nullptr);
    cuda_synchronize();

    const auto output = from_device<float>(device_output.data(), outputs);
    int failures      = verify_exact((label + " ids").c_str(),
                                     from_device<std::int32_t>(device_ids.data(), outputs), expected.ids);
    failures += verify_reduction(label, std::vector<double>(output.begin(), output.end()),
                                 expected.logprobs, kTopLogprobsFp32Criterion);
    failures +=
        verify_exact((label + " preserves logits").c_str(),
                     from_device<Storage>(device_logits.data(), logits.size()), logits);
    failures += device_logits.verify_guards(label + " logits guards");
    failures += device_ids.verify_guards(label + " ids guards");
    failures += device_output.verify_guards(label + " output guards");
    return failures;
}

// RX-109: near-certain columns at the real vocabulary through both selections (K = 1, the K-pass one; K = 8, the radix
// one), each output against FP64 x - M - log1p(sum of exp(x - M) over the rows but the first maximum), checked on its
// own: the old shared reduction gave the winner 0 for -2.3e-8 and -4.0e-5. Ties of zeros (one -0.0) rank by row.
int run_near_certain_case(DType dtype, std::int32_t count) {
    constexpr std::int32_t kPhysical = 248320, kValid = 248077, kColumns = 5;
    std::vector<float> values(static_cast<std::size_t>(kPhysical) * kColumns);
    for (std::int32_t c = 0; c < kColumns; ++c) {
        float* col = values.data() + static_cast<std::size_t>(c) * kPhysical;
        for (std::int32_t r = 0; r < kPhysical; ++r) {
            float v = c == 1 ? (r % 256 == 0 ? -17.0f : -80.0f) : (c == 2 ? -25.0f : -30.0f);
            if (c == 4) { v = -30.0f - static_cast<float>(r % 7); }
            col[r] = r < kValid ? v : kPaddingValue;
        }
        const std::int32_t winner = c == 3 ? 300 : 0;
        col[winner]               = 0.0f;
        if (c == 3) { col[7] = -0.0f; } // a tie of zeros: row 7 ranks first
    }
    if (dtype == DType::BF16) {
        for (float& v : values) { v = bf16_to_f32(f32_to_bf16(v)); }
    }
    std::vector<std::int32_t> want_ids;
    std::vector<double> want;
    std::vector<std::int32_t> rows(static_cast<std::size_t>(kValid));
    for (std::int32_t c = 0; c < kColumns; ++c) {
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
        std::iota(rows.begin(), rows.end(), 0);
        std::stable_sort(rows.begin(), rows.end(), [&](std::int32_t a, std::int32_t b) { return col[a] > col[b]; });
        for (std::int32_t k = 0; k < count; ++k) {
            const std::int32_t row = rows[static_cast<std::size_t>(k)];
            want_ids.push_back(row);
            want.push_back(static_cast<double>(col[row]) - maximum - std::log1p(tail));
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
    const std::size_t outputs = static_cast<std::size_t>(count) * kColumns;
    GuardedDeviceBuffer device_logits(bytes.size());
    GuardedDeviceBuffer device_ids(outputs * sizeof(std::int32_t));
    GuardedDeviceBuffer device_output(outputs * sizeof(float));
    device_logits.copy_from_host(bytes.data(), bytes.size());
    device_ids.fill(0xcd);
    device_output.fill(0xcd);
    Tensor logits_tensor(device_logits.data(), dtype, {kPhysical, kColumns});
    Tensor ids_tensor(device_ids.data(), DType::I32, {count, kColumns});
    Tensor output_tensor(device_output.data(), DType::FP32, {count, kColumns});
    ops::top_logprobs(logits_tensor, kValid, ids_tensor, output_tensor, nullptr);
    cuda_synchronize();
    const std::string label = std::string("top_logprobs near-certain ") + (dtype == DType::BF16 ? "BF16" : "FP32") +
                              " K=" + std::to_string(count);
    int failures   = verify_exact((label + " ids").c_str(), from_device<std::int32_t>(device_ids.data(), outputs), want_ids);
    const auto got = from_device<float>(device_output.data(), outputs);
    for (std::size_t i = 0; i < outputs; ++i) {
        const double error = std::fabs(static_cast<double>(got[i]) - want[i]);
        if (!(error <= 2.0e-5 * std::fabs(want[i]) + 1.0e-30)) {
            std::cerr << label << ": column " << i / count << " rank " << i % count << " got " << got[i] << " want "
                      << want[i] << '\n';
            ++failures;
        }
    }
    failures += device_ids.verify_guards(label + " ids guards");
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
    DeviceBuffer ids_data(4 * 3 * sizeof(std::int32_t));
    DeviceBuffer output_data(4 * 3 * sizeof(float));
    Tensor logits(logits_data.p, DType::BF16, {8, 3});
    Tensor ids(ids_data.p, DType::I32, {4, 3});
    Tensor output(output_data.p, DType::FP32, {4, 3});

    int failures = 0;
    failures += expect_invalid("top_logprobs rejects valid_rows=0",
                               [&] { ops::top_logprobs(logits, 0, ids, output, nullptr); });
    failures += expect_invalid("top_logprobs rejects valid_rows>physical_rows",
                               [&] { ops::top_logprobs(logits, 9, ids, output, nullptr); });
    failures += expect_invalid("top_logprobs rejects K>valid_rows",
                               [&] { ops::top_logprobs(logits, 3, ids, output, nullptr); });
    failures += expect_invalid("top_logprobs rejects a column mismatch", [&] {
        Tensor wrong_ids(ids_data.p, DType::I32, {6, 2});
        ops::top_logprobs(logits, 8, wrong_ids, output, nullptr);
    });
    failures += expect_invalid("top_logprobs rejects an output shape mismatch", [&] {
        Tensor wrong_output(output_data.p, DType::FP32, {3, 3});
        ops::top_logprobs(logits, 8, ids, wrong_output, nullptr);
    });
    failures += expect_invalid("top_logprobs rejects I32 logits", [&] {
        Tensor wrong_logits(logits_data.p, DType::I32, {8, 3});
        ops::top_logprobs(wrong_logits, 8, ids, output, nullptr);
    });
    failures += expect_invalid("top_logprobs rejects output dtype", [&] {
        Tensor wrong_output(output_data.p, DType::BF16, {4, 3});
        ops::top_logprobs(logits, 8, ids, wrong_output, nullptr);
    });
    failures += expect_invalid("top_logprobs rejects non-contiguous logits", [&] {
        Tensor strided_logits = logits;
        strided_logits.nb[1] += 2;
        ops::top_logprobs(strided_logits, 8, ids, output, nullptr);
    });
    failures += expect_invalid("top_logprobs rejects aliased outputs", [&] {
        Tensor alias_output(ids_data.p, DType::FP32, {4, 3});
        ops::top_logprobs(logits, 8, ids, alias_output, nullptr);
    });
    return failures;
}

} // namespace

INFERNIX_OP_TEST(top_logprobs) {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }

    int failures = 0;
    failures += run_case("top_logprobs full vocabulary K=32", 248320, 248077, 3, 32,
                         make_logits(248320, 248077, 3, random_value));
    failures += run_case("top_logprobs non-aligned rows C=1025 K=5", 523, 509, 1025, 5,
                         make_logits(523, 509, 1025, random_value));
    failures += run_case("top_logprobs uniform logits rank by row", 263, 257, 64, 17,
                         make_logits(263, 257, 64, uniform_value));
    failures += run_case("top_logprobs one valid row", 13, 1, 7, 1,
                         make_logits(13, 1, 7, uniform_value));
    failures += run_case("top_logprobs K=valid_rows", 41, 37, 9, 37,
                         make_logits(41, 37, 9, random_value));
    failures += run_case("top_logprobs extreme finite ties", 263, 257, 17, 20,
                         make_logits(263, 257, 17, extreme_value));
    failures += run_case("top_logprobs signed zeros rank by row", 70, 64, 5, 30,
                         make_logits(70, 64, 5, signed_zero_value));
    failures += run_case("top_logprobs FP32 full vocabulary K=32", 248320, 248077, 3, 32,
                         make_fp32_logits(248320, 248077, 3));
    failures += run_case("top_logprobs FP32 below BF16 spacing C=129 K=8", 523, 509, 129, 8,
                         make_fp32_logits(523, 509, 129));
    // K above kTopLogprobsSerialMaximum (6) up to kTopLogprobsSelectMaximum (1024) takes the radix
    // selection; K=1025 the K-pass selection again. The boundary, and the DFlash2 candidate head's
    // K=16 over 16 columns of the full vocabulary.
    failures += run_case("top_logprobs K-pass boundary FP32 K=6", 248320, 248077, 4, 6,
                         make_fp32_logits(248320, 248077, 4));
    failures += run_case("top_logprobs radix boundary FP32 K=7", 248320, 248077, 4, 7,
                         make_fp32_logits(248320, 248077, 4));
    failures += run_case("top_logprobs radix DFlash2 head FP32 C=16 K=16", 248320, 248077, 16, 16,
                         make_fp32_logits(248320, 248077, 16));
    failures += run_case("top_logprobs radix DFlash2 head C=16 K=16", 248320, 248077, 16, 16,
                         make_logits(248320, 248077, 16, random_value));
    failures += run_case("top_logprobs radix full vocabulary K=256", 248320, 248077, 3, 256,
                         make_logits(248320, 248077, 3, random_value));
    failures += run_case("top_logprobs radix FP32 full vocabulary K=256", 248320, 248077, 3, 256,
                         make_fp32_logits(248320, 248077, 3));
    failures += run_case("top_logprobs radix uniform logits rank by row K=256", 263, 257, 4, 256,
                         make_logits(263, 257, 4, uniform_value));
    failures += run_case("top_logprobs radix C=1025 K=64", 523, 509, 1025, 64,
                         make_logits(523, 509, 1025, random_value));
    failures += run_case("top_logprobs radix K=valid_rows=1024", 1031, 1024, 3, 1024,
                         make_logits(1031, 1024, 3, extreme_value));
    failures += run_case("top_logprobs radix K=1024", 4099, 4093, 5, 1024,
                         make_logits(4099, 4093, 5, random_value));
    failures += run_case("top_logprobs K-pass beyond the radix buffer K=1025", 1031, 1029, 2, 1025,
                         make_logits(1031, 1029, 2, random_value));
    for (const DType dtype : {DType::BF16, DType::FP32}) {
        failures += run_near_certain_case(dtype, 1);
        failures += run_near_certain_case(dtype, 8);
    }
    failures += run_validation_cases();

    std::cout << (failures ? "FAIL" : "OK") << " top_logprobs\n";
    return failures ? 1 : 0;
}
