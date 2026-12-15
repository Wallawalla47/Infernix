#include "infernix/ops/layer_norm.h"
#include "ops/op_family.h"
#include "ops/norm_test_common.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace infernix;
using namespace infernix::test;

namespace {

constexpr std::int32_t kVisionWidth = 1152;
constexpr float kEps                = 1.0e-6F;

constexpr ReductionCriterion layer_norm_bf16_criterion() {
    return {/*relative_l2*/ 1.9e-3, /*gross_absolute*/ 2.0e-4,
            /*gross_relative_to_max_reference*/ 2.7e-3};
}

std::vector<double> layer_norm_oracle(const std::vector<float>& x, const std::vector<float>& weight,
                                      const std::vector<float>& bias, std::int32_t rows,
                                      std::int32_t width, double eps) {
    std::vector<double> output(x.size());
    for (std::int32_t row = 0; row < rows; ++row) {
        const std::size_t base = static_cast<std::size_t>(row) * width;
        double mean            = 0.0;
        for (std::int32_t column = 0; column < width; ++column) {
            mean += static_cast<double>(x[base + column]);
        }
        mean /= static_cast<double>(width);

        double squared_deviation = 0.0;
        for (std::int32_t column = 0; column < width; ++column) {
            const double centered = static_cast<double>(x[base + column]) - mean;
            squared_deviation += centered * centered;
        }
        const double inverse = 1.0 / std::sqrt(squared_deviation / static_cast<double>(width) + eps);
        for (std::int32_t column = 0; column < width; ++column) {
            output[base + column] = (static_cast<double>(x[base + column]) - mean) * inverse *
                                        static_cast<double>(weight[column]) +
                                    static_cast<double>(bias[column]);
        }
    }
    return output;
}

// The input rows of a case. Extreme: RX-112's boundary rows (alternating +-1e19 in BF16, unit weight, zero bias),
// whose FP32 moments overflow; with more than one row, only the first is extreme (a row's retry is its own).
// HugeConstant: the first row all 3e38 (its sum overflows, its deviations are zero: the output is the bias).
enum class Kind { Random, NearConstant, Bump, LargeMean, Extreme, HugeConstant };

struct Case {
    const char* label;
    std::int32_t rows;
    std::uint32_t seed;
    std::int32_t width = kVisionWidth;
    Kind kind          = Kind::Random;
    bool unaligned     = false;
    float eps          = kEps;
};

std::vector<std::uint16_t> run_words(const Case& c, const norm::DeviceInput& dx, const norm::DeviceInput& dw,
                                     const norm::DeviceInput& db, GuardedDeviceBuffer& output, void* output_data) {
    const std::int32_t width = c.width;
    Tensor tx(dx.data, DType::BF16, {width, c.rows});
    Tensor tw(dw.data, DType::BF16, {width});
    Tensor tb(db.data, DType::BF16, {width});
    Tensor tout(output_data, DType::BF16, {width, c.rows});
    output.fill(0xff);
    ops::layer_norm(tx, tw, tb, c.eps, tout, nullptr);
    cuda_synchronize();
    return from_device<std::uint16_t>(output_data, static_cast<std::size_t>(width) * c.rows);
}

int run_case(const Case& c) {
    const std::int32_t width = c.width;
    const std::int32_t rows  = c.rows;
    const std::size_t n      = static_cast<std::size_t>(width) * rows;
    std::vector<float> x(n), weight(width), bias(width);
    fill_uniform(x, c.seed, -4.0F, 4.0F);
    fill_uniform(weight, c.seed + 1U, -1.5F, 1.5F);
    fill_uniform(bias, c.seed + 2U, -1.0F, 1.0F);
    for (std::int32_t row = 0; row < rows; ++row) {
        const std::size_t base = static_cast<std::size_t>(row) * width;
        for (std::int32_t column = 0; column < width; ++column) {
            switch (c.kind) {
            case Kind::NearConstant: x[base + column] = 1.0F + static_cast<float>((column % 5) - 2) / 128.0F; break;
            case Kind::Bump: x[base + column] = column == (row * 7 + 3) % width ? 1.0F + 1.0F / 128.0F : 1.0F; break;
            case Kind::LargeMean: x[base + column] = 64.0F + x[base + column] * 0.25F; break;
            default: break;
            }
        }
    }
    if (c.kind == Kind::Extreme) {
        for (std::int32_t column = 0; column < width; ++column) { x[column] = column % 2 == 0 ? 1e19F : -1e19F; }
        std::fill(weight.begin(), weight.end(), 1.0F);
        std::fill(bias.begin(), bias.end(), 0.0F);
    }
    if (c.kind == Kind::HugeConstant) {
        for (std::int32_t column = 0; column < width; ++column) { x[column] = 3.0e38F; }
    }
    round_to_bf16(x);
    round_to_bf16(weight);
    round_to_bf16(bias);
    const std::vector<double> reference = layer_norm_oracle(x, weight, bias, rows, width, c.eps);

    norm::DeviceInput device_x      = norm::make_input(x, c.unaligned);
    norm::DeviceInput device_weight = norm::make_input(weight, c.unaligned);
    norm::DeviceInput device_bias   = norm::make_input(bias, c.unaligned);
    const std::size_t leading       = c.unaligned ? sizeof(std::uint16_t) : 0;
    GuardedDeviceBuffer output(leading + n * sizeof(std::uint16_t));
    void* output_data = static_cast<std::uint8_t*>(output.data()) + leading;

    const std::string label = c.label;
    const std::vector<std::uint16_t> words = run_words(c, device_x, device_weight, device_bias, output, output_data);
    std::vector<double> got(words.size());
    for (std::size_t i = 0; i < words.size(); ++i) { got[i] = double(bf16_to_f32(words[i])); }
    int failures = verify_reduction(label, got, reference, layer_norm_bf16_criterion());
    failures += norm::verify_output_storage(label + " output", output, c.unaligned);
    failures += norm::verify_preserved(label + " preserves x", device_x);
    failures += norm::verify_preserved(label + " preserves weight", device_weight);
    failures += norm::verify_preserved(label + " preserves bias", device_bias);
    return failures;
}

// A row's result depends on the row alone: the rows of one launch equal the same rows launched in pieces at other
// positions (so other block mates, grid positions and tails).
int run_chunk_case(const char* label, std::int32_t width, std::uint32_t seed, float eps) {
    constexpr std::int32_t rows = 37;
    const std::size_t n         = static_cast<std::size_t>(width) * rows;
    std::vector<float> x(n), weight(width), bias(width);
    fill_uniform(x, seed, -4.0F, 4.0F);
    fill_uniform(weight, seed + 1U, -1.5F, 1.5F);
    fill_uniform(bias, seed + 2U, -1.0F, 1.0F);
    for (std::int32_t column = 0; column < width; ++column) { x[static_cast<std::size_t>(5) * width + column] = 3.0e38F * (column % 2 ? -1.0F : 1.0F); }
    round_to_bf16(x);
    round_to_bf16(weight);
    round_to_bf16(bias);
    norm::DeviceInput dx = norm::make_input(x, false), dw = norm::make_input(weight, false), db = norm::make_input(bias, false);
    DeviceBuffer whole_buffer(n * 2), piece_buffer(n * 2);
    Tensor tw(dw.data, DType::BF16, {width}), tb(db.data, DType::BF16, {width});
    whole_buffer.fill(0xff);
    piece_buffer.fill(0xff);
    {
        Tensor tx(dx.data, DType::BF16, {width, rows}), tout(whole_buffer.p, DType::BF16, {width, rows});
        ops::layer_norm(tx, tw, tb, eps, tout, nullptr);
    }
    for (const auto& piece : {std::pair<int, int>{0, 1}, {1, 6}, {7, 30}}) {
        const std::size_t offset = static_cast<std::size_t>(piece.first) * width;
        Tensor tx(static_cast<std::uint16_t*>(dx.data) + offset, DType::BF16, {width, piece.second});
        Tensor tout(static_cast<std::uint16_t*>(piece_buffer.p) + offset, DType::BF16, {width, piece.second});
        ops::layer_norm(tx, tw, tb, eps, tout, nullptr);
    }
    cuda_synchronize();
    return verify_exact((std::string(label) + " chunking").c_str(), from_device<std::uint16_t>(piece_buffer, n),
                        from_device<std::uint16_t>(whole_buffer, n));
}

// A zero dimension before a negative one is still refused (the element count used to stop at the zero, CU-23).
// Tensor's constructor refuses both, so the dimensions are written after it, as a view's arithmetic could.
int run_negative_after_zero_case() {
    try {
        Tensor weight(nullptr, DType::BF16, {1}), bias(nullptr, DType::BF16, {1});
        Tensor x(nullptr, DType::BF16, {1, 1}), out(nullptr, DType::BF16, {1, 1});
        for (Tensor* t : {&weight, &bias, &x, &out}) { t->ne[0] = 0; }
        x.ne[1]   = -1;
        out.ne[1] = -1;
        ops::layer_norm(x, weight, bias, 1e-5F, out, nullptr);
    } catch (const std::invalid_argument&) {
        return 0;
    }
    std::cout << "layer_norm accepted a negative dimension after a zero one\n";
    return 1;
}

} // namespace

INFERNIX_OP_TEST(layer_norm) {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }

    int failures = 0;
    // Qwen3.5/3.6 vision tower (D 1152, epsilon 1e-6) and Inkling 2's (D 1024, epsilon 1e-5, chunks of 4096 rows).
    for (const std::int32_t width : {1152, 1024}) {
        const std::string tag = width == 1152 ? "vision [1152," : "Inkling [1024,";
        const float eps       = width == 1152 ? 1.0e-6F : 1.0e-5F;
        const std::uint32_t s = width == 1152 ? 3100U : 3300U;
        for (const std::int32_t rows : {1, 3, 256, 4096}) {
            const std::string label = "layer_norm " + tag + std::to_string(rows) + "]";
            failures += run_case({label.c_str(), rows, s + static_cast<std::uint32_t>(rows), width, Kind::Random, false, eps});
        }
        failures += run_case({(std::string("layer_norm near-constant ") + tag + "4]").c_str(), 4, s + 11U, width, Kind::NearConstant, false, eps});
        failures += run_case({(std::string("layer_norm bump ") + tag + "9]").c_str(), 9, s + 12U, width, Kind::Bump, false, eps});
        failures += run_case({(std::string("layer_norm large mean ") + tag + "6]").c_str(), 6, s + 13U, width, Kind::LargeMean, false, eps});
        // RX-112: rows whose squared deviations overflow FP32 (unscaled moments give relative error 1), alone and beside
        // ordinary rows, and on the unaligned fallback; a constant row whose sum overflows.
        failures += run_case({(std::string("layer_norm overflowing moments ") + tag + "1]").c_str(), 1, s + 21U, width, Kind::Extreme, false, eps});
        failures += run_case({(std::string("layer_norm overflowing moments ") + tag + "4]").c_str(), 4, s + 22U, width, Kind::Extreme, false, eps});
        failures += run_case({(std::string("layer_norm overflowing moments unaligned ") + tag + "3]").c_str(), 3, s + 23U, width, Kind::Extreme, true, eps});
        failures += run_case({(std::string("layer_norm huge constant row ") + tag + "3]").c_str(), 3, s + 24U, width, Kind::HugeConstant, false, eps});
        // Alignment is not part of the public contract; this exercises the generic fallback at the registered widths.
        failures += run_case({(std::string("layer_norm unaligned ") + tag + "7]").c_str(), 7, s + 31U, width, Kind::Random, true, eps});
        failures += run_chunk_case(width == 1152 ? "layer_norm [1152] chunks" : "layer_norm [1024] chunks", width, s + 41U, eps);
    }
    // Another width takes the generic kernel (as does unaligned storage at the widths above).
    failures += run_case({"layer_norm generic [768,5]", 5, 3501U, 768, Kind::Random, false, 1.0e-5F});

    failures += run_negative_after_zero_case();
    std::cout << (failures ? "FAIL" : "OK") << " layer_norm correctness\n";
    return failures ? 1 : 0;
}
