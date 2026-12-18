#include "context_cost_measure.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace cost = infernix::bench::context_cost;

namespace {

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << "FAIL: " << message << '\n';
    return 1;
}

double exact_time(double batch, double runs, double bytes) {
    return 1200.0 * batch + 275.0 * runs + 0.018 * bytes;
}

// The runtime's restore model: batch + bytes / bandwidth (the copy count is no input to it).
double transfer_time(std::uint64_t bytes) { return 1200.0 + 0.018 * static_cast<double>(bytes); }

} // namespace

int main() {
    int failures                      = 0;
    const cost::SampleSummary summary = cost::summarize_samples({90.0, 100.0, 110.0, 100.0, 105.0});
    failures += check(summary.median_ns == 100.0 && summary.mad_ns == 5.0 &&
                          summary.minimum_ns == 90.0 && summary.maximum_ns == 110.0,
                      "sample summary did not compute median/MAD/extrema");

    struct Shape {
        double runs;
        double bytes;
        bool validation;
    };

    const std::vector<Shape> shapes{
        {1, 4096, false},    {4, 65536, false},    {16, 1048576, false},
        {2, 8388608, false}, {8, 33554432, false}, {12, 67108864, false},
        {3, 524288, true},   {7, 4194304, true},   {10, 16777216, true},
    };
    std::vector<cost::RegressionPoint> points;
    for (std::size_t index = 0; index < shapes.size(); ++index) {
        const Shape shape = shapes[index];
        points.push_back(cost::RegressionPoint{
            .label      = "point-" + std::to_string(index),
            .features   = {1.0, shape.runs, shape.bytes, 0.0},
            .elapsed_ns = exact_time(1.0, shape.runs, shape.bytes),
            .validation = shape.validation,
        });
    }
    const cost::FitResult fit = cost::fit_nonnegative_model(
        points, {"batch_ns", "additional_run_ns", "ns_per_byte_q32"},
        {cost::CoefficientEncoding::IntegerNanoseconds,
         cost::CoefficientEncoding::IntegerNanoseconds, cost::CoefficientEncoding::Q32Nanoseconds});
    failures += check(fit.accepted, "exact held-out model was rejected");
    failures +=
        check(fit.quantized_coefficients.size() == 3 && fit.quantized_coefficients[0] == 1200 &&
                  fit.quantized_coefficients[1] == 275,
              "integer coefficients were not recovered");
    failures +=
        check(fit.validation.p95_relative_error < 1.0e-6 && fit.validation.ordering_failures == 0,
              "quantized held-out predictions are inaccurate");

    const std::vector<cost::RegressionPoint> inconsistent_training{
        {.label = "training-fast", .features = {1.0}, .elapsed_ns = 1.0, .validation = false},
        {.label = "training-slow", .features = {1.0}, .elapsed_ns = 100.0, .validation = false},
        {.label = "held-out", .features = {1.0}, .elapsed_ns = 1.0, .validation = true},
    };
    const cost::FitResult inconsistent_fit = cost::fit_nonnegative_model(
        inconsistent_training, {"fixed_ns"}, {cost::CoefficientEncoding::IntegerNanoseconds}, 0.20);
    failures +=
        check(!inconsistent_fit.accepted && inconsistent_fit.training.p95_relative_error > 0.20 &&
                  inconsistent_fit.validation.p95_relative_error <= 0.20,
              "training error was not part of fit acceptance");

    struct TransferShape {
        std::uint32_t operations;
        std::uint64_t bytes;
        bool validation;
    };

    const std::vector<TransferShape> transfer_shapes{
        {1, 4096, false},    {4, 65536, false},     {16, 262144, false},    {64, 1048576, false},
        {4, 8388608, false}, {32, 33554432, false}, {256, 67108864, false}, {8, 524288, true},
        {24, 4194304, true}, {128, 16777216, true}, {16, 50331648, true},
    };
    std::vector<cost::TransferRegressionPoint> transfer_points;
    for (std::size_t index = 0; index < transfer_shapes.size(); ++index) {
        const TransferShape shape = transfer_shapes[index];
        transfer_points.push_back(cost::TransferRegressionPoint{
            .label           = "transfer-" + std::to_string(index),
            .payload_bytes   = shape.bytes,
            .copy_operations = shape.operations,
            .elapsed_ns      = transfer_time(shape.bytes),
            .validation      = shape.validation,
        });
    }
    // The transfer fit is the runtime's two-term restore model (RX-1283): the batch cost and the byte cost, with no
    // coefficient for the copy count, whatever counts the points carry.
    const cost::FitResult transfer_fit = cost::fit_transfer_cost(transfer_points);
    failures += check(transfer_fit.accepted, "exact transfer model was rejected");
    failures += check(transfer_fit.quantized_coefficients.size() == 2 &&
                          transfer_fit.coefficient_names == std::vector<std::string>{"batch_ns", "ns_per_byte_q32"} &&
                          transfer_fit.quantized_coefficients[0] == 1200 &&
                          transfer_fit.validation.p95_relative_error < 0.03 &&
                          transfer_fit.validation.ordering_failures == 0,
                      "transfer model coefficients or held-out predictions are inaccurate");
    // The copy counts of the points do not enter the fit.
    std::vector<cost::TransferRegressionPoint> recounted = transfer_points;
    for (cost::TransferRegressionPoint& point : recounted) { point.copy_operations = 1 + point.copy_operations % 7; }
    failures += check(cost::fit_transfer_cost(recounted).quantized_coefficients == transfer_fit.quantized_coefficients,
                      "transfer fit depends on the points' copy counts");

    // A large bandwidth-dominated point must not hide the batch cost of the small ones: both coefficients survive
    // exact points a billion-fold apart in size.
    const std::vector<cost::TransferRegressionPoint> separated_scale_points{
        {.label = "small", .payload_bytes = 1, .copy_operations = 1, .elapsed_ns = transfer_time(1), .validation = false},
        {.label = "mid", .payload_bytes = 100'000, .copy_operations = 1, .elapsed_ns = transfer_time(100'000),
         .validation = false},
        {.label = "large", .payload_bytes = 1'000'000'000, .copy_operations = 8,
         .elapsed_ns = transfer_time(1'000'000'000), .validation = false},
        {.label = "held-small", .payload_bytes = 10'000, .copy_operations = 4, .elapsed_ns = transfer_time(10'000),
         .validation = true},
        {.label = "held-large", .payload_bytes = 500'000'000, .copy_operations = 4,
         .elapsed_ns = transfer_time(500'000'000), .validation = true},
    };
    const cost::FitResult separated_scale_fit = cost::fit_transfer_cost(separated_scale_points, 0.01);
    failures += check(separated_scale_fit.accepted && separated_scale_fit.validation.p95_relative_error < 0.01 &&
                          separated_scale_fit.quantized_coefficients[0] != 0 &&
                          separated_scale_fit.quantized_coefficients[1] != 0,
                      "transfer fit lost a coefficient across separated scales");

    // The calibration corpus is read whole or refused (RX-411): a malformed field, in the middle or at EOF, must
    // not shorten the corpus to its readable prefix.
    const auto parses = [](const std::string& text, std::size_t count) {
        try {
            return cost::parse_token_corpus(text, "corpus").size() == count;
        } catch (const std::exception&) { return false; }
    };
    const auto refused = [](const std::string& text) {
        try {
            (void)cost::parse_token_corpus(text, "corpus");
        } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    failures += check(parses("1 2 3 4", 4) && parses("1\n2\r\n3\t4\n\n", 4) && parses("  7  ", 1) &&
                          parses("2147483647", 1) && parses("0", 1),
                      "clean token corpus (no final newline, mixed whitespace, limits) was refused");
    failures += check(refused("") && refused(" \n\t ") && refused("1 2 abc 4") && refused("1 2 3 abc") &&
                          refused("1 2 3x 4") && refused("1 2 3.5 4") && refused("1 2 -3 4") &&
                          refused("1 2 2147483648 4") && refused("1 2 3 2147483648") &&
                          refused("1 2 99999999999999999999 4") && refused("1 2 99999999999999999999") &&
                          refused("1 2 +3"),
                      "malformed or out-of-range token corpus was accepted as its readable prefix");

    return failures == 0 ? 0 : 1;
}
