#include "ops/op_family.h"
#include "core/weight.h"
#include "infernix/ops/linear.h"

#include "core/decode_graph.h"
#include "core/device.h"
#include "ops/direct_bf16_weight.h"
#include "ops/op_tester.h"
#include "ops/linear/linear_test_common.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <initializer_list>
#include <limits>
#include <set>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace infernix;
using namespace infernix::test;
using namespace infernix::test::direct_bf16_weight;

constexpr ReductionCriterion kA16Tolerance{1.0 / 256.0, 1.0 / 256.0, 2.0 / 256.0};

// The activation pattern of one column does not depend on the call's T, so an oracle computed for
// the first tokens of a long call serves every shorter call too.
std::uint16_t activation_bit(std::int32_t column, std::int32_t token) {
    const int centered = ((column * 29 + token * 71 + 17) & 0xff) - 128;
    return f32_to_bf16(static_cast<float>(centered) * (1.0F / 512.0F));
}

std::vector<std::uint16_t> make_activation_bits(std::int32_t hidden, std::int32_t tokens) {
    std::vector<std::uint16_t> result(static_cast<std::size_t>(hidden) * tokens);
    for (std::int32_t token = 0; token < tokens; ++token) {
        for (std::int32_t column = 0; column < hidden; ++column) {
            result[static_cast<std::size_t>(token) * hidden + column] =
                activation_bit(column, token);
        }
    }
    return result;
}

std::vector<float> materialize(std::span<const std::uint16_t> bits) {
    std::vector<float> result(bits.size());
    for (std::size_t index = 0; index < bits.size(); ++index) {
        result[index] = bf16_to_f32(bits[index]);
    }
    return result;
}

std::vector<double> oracle_all_rows(const HostWeight& weight, std::span<const float> activation) {
    std::vector<double> result(static_cast<std::size_t>(weight.n));
    const unsigned available   = std::max(1U, std::thread::hardware_concurrency());
    const std::int32_t threads = std::min(weight.n, static_cast<std::int32_t>(available));
    std::vector<std::thread> workers;
    workers.reserve(static_cast<std::size_t>(threads));
    for (std::int32_t thread = 0; thread < threads; ++thread) {
        const std::int32_t begin =
            static_cast<std::int32_t>((static_cast<std::int64_t>(weight.n) * thread) / threads);
        const std::int32_t end = static_cast<std::int32_t>(
            (static_cast<std::int64_t>(weight.n) * (thread + 1)) / threads);
        workers.emplace_back([&, begin, end] {
            for (std::int32_t row = begin; row < end; ++row) {
                result[static_cast<std::size_t>(row)] = dot_fp64(weight, row, activation);
            }
        });
    }
    for (std::thread& worker : workers) { worker.join(); }
    return result;
}

std::vector<std::int32_t> sampled_rows(std::int32_t rows) {
    std::vector<std::int32_t> result{0, 1, rows / 4, rows / 2, (3 * rows) / 4, rows - 2, rows - 1};
    if (rows == 14336) {
        result.insert(result.end(), {1023, 6143, 6144, 7167, 7168, 13311, 13312});
    }
    std::sort(result.begin(), result.end());
    result.erase(std::unique(result.begin(), result.end()), result.end());
    return result;
}

std::vector<std::int32_t> sampled_tokens(std::int32_t tokens) {
    if (tokens <= 32) {
        std::vector<std::int32_t> result(static_cast<std::size_t>(tokens));
        for (std::int32_t token = 0; token < tokens; ++token) {
            result[static_cast<std::size_t>(token)] = token;
        }
        return result;
    }
    std::vector<std::int32_t> result{0, 1, tokens / 2, tokens - 2, tokens - 1};
    std::sort(result.begin(), result.end());
    result.erase(std::unique(result.begin(), result.end()), result.end());
    return result;
}

int run_bf16_linear_case(DeviceWeight& weight, std::int32_t tokens, bool replay = false) {
    const std::int32_t rows                    = weight.host.n;
    const std::int32_t hidden                  = weight.host.k;
    std::vector<std::uint16_t> activation_bits = make_activation_bits(hidden, tokens);
    std::vector<float> activation              = materialize(activation_bits);
    DeviceBuffer device_activation             = to_device(activation_bits);
    GuardedDeviceBuffer guarded_output(static_cast<std::size_t>(rows) * tokens *
                                       sizeof(std::uint16_t));
    guarded_output.fill(0xff);

    Tensor x(device_activation.p, DType::BF16, {hidden, tokens});
    Tensor output(guarded_output.data(), DType::BF16, {rows, tokens});
    DeviceArena workspace(256);
    ops::linear(x, weight.view(), output, ops::LinearPolicy::A16Only, workspace, nullptr);
    cuda_synchronize();

    if (replay) {
        DeviceContext context;
        DecodeGraphDefinition definition;
        DecodeGraphExecutable graph;
        definition.capture(context.stream, [&] {
            ops::linear(x, weight.view(), output, ops::LinearPolicy::A16Only, workspace,
                        context.stream);
        });
        graph.instantiate(definition);
        graph.launch(context.stream);
        cuda_synchronize();
        for (auto& bits : activation_bits) bits ^= 0x8000;
        activation = materialize(activation_bits);
        device_activation.copy_from_host(activation_bits.data(), device_activation.bytes);
        guarded_output.fill(0xff);
        cuda_synchronize();
        graph.launch(context.stream);
        cuda_synchronize();
    }
    const std::string suffix = " T=" + std::to_string(tokens) + (replay ? " graph" : " eager");
    int failures             = guarded_output.verify_guards("BF16_A16 Linear output" + suffix);
    const std::vector<std::uint16_t> output_bits =
        from_device<std::uint16_t>(guarded_output.data(), static_cast<std::size_t>(rows) * tokens);
    for (std::size_t index = 0; index < output_bits.size(); ++index) {
        const std::uint16_t bits = output_bits[index];
        if (!std::isfinite(bf16_to_f32(bits))) {
            std::cerr << "BF16_A16 Linear output" << suffix << " element " << index
                      << " is not finite\n";
            ++failures;
            break;
        }
    }

    std::vector<double> actual;
    std::vector<double> expected;
    if (tokens == 1) {
        const std::vector<double> complete =
            oracle_all_rows(weight.host, std::span<const float>(activation));
        actual.reserve(rows);
        for (const std::uint16_t bits : output_bits) { actual.push_back(bf16_to_f32(bits)); }
        expected = complete;
    } else {
        const std::vector<std::int32_t> sampled       = sampled_rows(rows);
        const std::vector<std::int32_t> token_samples = sampled_tokens(tokens);
        actual.reserve(sampled.size() * token_samples.size());
        expected.reserve(actual.capacity());
        for (const std::int32_t row : sampled) {
            for (const std::int32_t token : token_samples) {
                actual.push_back(
                    bf16_to_f32(output_bits[static_cast<std::size_t>(token) * rows + row]));
                expected.push_back(dot_fp64(
                    weight.host, row,
                    std::span<const float>(
                        activation.data() + static_cast<std::size_t>(token) * hidden, hidden)));
            }
        }
    }
    failures += verify_reduction("BF16_A16 Linear [" + std::to_string(rows) + "," +
                                     std::to_string(hidden) + "]" + suffix,
                                 actual, expected, kA16Tolerance);
    const std::vector<std::uint16_t> activation_after =
        from_device<std::uint16_t>(device_activation, activation_bits.size());
    if (activation_after != activation_bits) {
        std::cerr << "BF16_A16 Linear" << suffix << " modified its activation\n";
        ++failures;
    }
    failures += weight.verify_preserved("BF16_A16 Linear weight" + suffix);
    return failures;
}

// The candidate selectors' hidden projections: Qwen3.8-27B's [256, 5120] and Muse Glimmer 1.5's [256, 6656].
int run_selector_linear(int k) {
    constexpr int n = 256, max_t = 2048;
    DeviceWeight weight(make_patterned(n, k, 419U));
    const auto bits       = make_activation_bits(k, max_t);
    const auto activation = materialize(bits);
    std::vector<double> oracle(n * max_t);
    std::vector<std::thread> workers;
    const int threads = std::min(32U, std::max(1U, std::thread::hardware_concurrency()));
    for (int worker = 0; worker < threads; ++worker)
        workers.emplace_back([&, worker] {
            for (int index = worker; index < n * max_t; index += threads) {
                const int token = index / n, row = index % n;
                oracle[index] = dot_fp64(weight.host, row,
                                         std::span<const float>(activation.data() + token * k, k));
            }
        });
    for (auto& worker : workers) worker.join();
    DeviceBuffer input = to_device(bits);
    auto negative      = bits;
    for (auto& value : negative) value ^= 0x8000;
    DeviceContext context;
    int failures   = 0;
    const auto run = [&](int tokens, bool replay) {
        const auto capacity = ops::linear_workspace_capacity_bytes(
            QType::BF16, n, k, ops::LinearPolicy::A16Only, tokens, tokens);
        DeviceArena scratch(std::max<std::size_t>(capacity, 256));
        GuardedDeviceBuffer output_buffer(static_cast<std::size_t>(n) * tokens * 2);
        Tensor x(input.p, DType::BF16, {k, tokens});
        Tensor output(output_buffer.data(), DType::BF16, {n, tokens});
        const auto launch = [&] {
            ops::linear(x, weight.view(), output, ops::LinearPolicy::A16Only, scratch,
                        context.stream);
        };
        DecodeGraphDefinition definition;
        DecodeGraphExecutable graph;
        cuda_synchronize();
        if (replay) {
            definition.capture(context.stream, launch);
            graph.instantiate(definition);
        }
        const std::string label =
            "BF16 selector T=" + std::to_string(tokens) + (replay ? " graph" : " eager");
        for (int phase = 0; phase < (replay ? 2 : 1); ++phase) {
            const auto& represented = phase == 0 ? bits : negative;
            if (phase) input.copy_from_host(represented.data(), input.bytes);
            output_buffer.fill(0xff);
            cuda_synchronize();
            if (replay)
                graph.launch(context.stream);
            else
                launch();
            cuda_synchronize(context.stream);
            failures += output_buffer.verify_guards(label);
            if (scratch.peak_used() > capacity || scratch.used() != 0) {
                std::cerr << label << ": workspace query/scope mismatch\n";
                ++failures;
            }
            const auto actual_bits = from_device<std::uint16_t>(output_buffer.data(), n * tokens);
            std::vector<double> actual(actual_bits.size()),
                expected(oracle.begin(), oracle.begin() + n * tokens);
            for (std::size_t i = 0; i < actual.size(); ++i) actual[i] = bf16_to_f32(actual_bits[i]);
            if (phase)
                for (auto& value : expected) value = -value;
            failures += verify_reduction(label, actual, expected, kA16Tolerance);
            if (from_device<std::uint16_t>(input, bits.size()) != represented) {
                std::cerr << label << ": modified input\n";
                ++failures;
            }
        }
        if (replay) input.copy_from_host(bits.data(), input.bytes);
    };
    for (int tokens = 1; tokens <= 120; ++tokens) run(tokens, false);
    for (int tokens : {121, 127, 128,  129,  159,  160,  161,  162,  256,  639,  640,
                       641, 642, 1023, 1024, 1025, 1026, 1279, 1280, 1281, 1282, 2048})
        run(tokens, false);
    for (int tokens : {1,   7,   8,   15,  16,  63,  64,  65,   76,   77,   80,   81,
                       119, 120, 129, 160, 161, 640, 641, 1024, 1025, 1280, 1281, 2048})
        run(tokens, true);
    failures += weight.verify_preserved("BF16 selector weight");
    return failures;
}

// FP64 oracle for the listed tokens of the fixed activation pattern, result[i * n + row] for
// tokens[i]: every complete dot product accumulated naively in FP64. Rows are taken eight at a time
// so one token's activation stays in cache while it meets eight weight rows.
std::vector<double> oracle_tokens(const HostWeight& weight, std::span<const std::int32_t> requested) {
    const std::int32_t n = weight.n, k = weight.k;
    const auto columns   = static_cast<std::size_t>(k);
    // activation_bit repeats in the token with period 256 (token * 71 mod 256; 71 is odd), so each
    // distinct activation column is evaluated once and its outputs copied to every token that has it.
    std::vector<std::int32_t> tokens;
    for (const std::int32_t token : requested) tokens.push_back(token & 0xff);
    std::sort(tokens.begin(), tokens.end());
    tokens.erase(std::unique(tokens.begin(), tokens.end()), tokens.end());
    std::vector<double> w(weight.bits.size());
    for (std::size_t index = 0; index < w.size(); ++index) {
        w[index] = bf16_to_f32(weight.bits[index]);
    }
    std::vector<double> x(tokens.size() * columns);
    for (std::size_t token = 0; token < tokens.size(); ++token) {
        for (std::int32_t column = 0; column < k; ++column) {
            x[token * columns + column] = bf16_to_f32(activation_bit(column, tokens[token]));
        }
    }
    std::vector<double> result(tokens.size() * static_cast<std::size_t>(n));
    constexpr std::int32_t kRows = 8;
    const std::int32_t blocks    = (n + kRows - 1) / kRows;
    std::atomic<std::int32_t> next{0};
    const auto work = [&] {
        for (std::int32_t block = next++; block < blocks; block = next++) {
            const std::int32_t first = block * kRows, count = std::min(kRows, n - first);
            const double* rows       = w.data() + static_cast<std::size_t>(first) * columns;
            for (std::size_t token = 0; token < tokens.size(); ++token) {
                const double* activation = x.data() + token * columns;
                double sums[kRows]       = {};
                for (std::int32_t column = 0; column < k; ++column) {
                    for (std::int32_t row = 0; row < count; ++row) {
                        sums[row] += rows[row * columns + column] * activation[column];
                    }
                }
                for (std::int32_t row = 0; row < count; ++row) {
                    result[token * static_cast<std::size_t>(n) + first + row] = sums[row];
                }
            }
        }
    };
    std::vector<std::thread> workers;
    const unsigned threads = std::max(1U, std::thread::hardware_concurrency());
    for (unsigned thread = 0; thread < threads; ++thread) workers.emplace_back(work);
    for (std::thread& worker : workers) worker.join();
    std::vector<double> expanded(requested.size() * static_cast<std::size_t>(n));
    for (std::size_t i = 0; i < requested.size(); ++i) {
        const auto distinct = static_cast<std::size_t>(
            std::lower_bound(tokens.begin(), tokens.end(), requested[i] & 0xff) - tokens.begin());
        std::copy_n(result.begin() + static_cast<std::ptrdiff_t>(distinct * n), n,
                    expanded.begin() + static_cast<std::ptrdiff_t>(i * n));
    }
    return expanded;
}

// One call at T tokens compared against the oracle at `checked` tokens (oracle[i * n + row] for
// checked[i]). A replay captures the call in a graph, negates the activation and launches again.
int run_vision_case(const DeviceWeight& weight, std::int32_t tokens,
                    std::span<const std::int32_t> checked, std::span<const double> oracle,
                    bool replay, cudaStream_t stream) {
    const std::int32_t rows = weight.host.n, hidden = weight.host.k;
    auto activation_bits    = make_activation_bits(hidden, tokens);
    DeviceBuffer device_activation = to_device(activation_bits);
    const std::size_t outputs      = static_cast<std::size_t>(rows) * tokens;
    GuardedDeviceBuffer guarded_output(outputs * sizeof(std::uint16_t));
    guarded_output.fill(0xff);
    Tensor x(device_activation.p, DType::BF16, {hidden, tokens});
    Tensor output(guarded_output.data(), DType::BF16, {rows, tokens});
    DeviceArena workspace(256);
    const auto launch = [&] {
        ops::linear(x, weight.view(), output, ops::LinearPolicy::A16Only, workspace, stream);
    };
    double sign = 1.0;
    if (replay) {
        DecodeGraphDefinition definition;
        DecodeGraphExecutable graph;
        definition.capture(stream, launch);
        graph.instantiate(definition);
        graph.launch(stream);
        cuda_synchronize(stream);
        for (auto& bits : activation_bits) bits ^= 0x8000;
        device_activation.copy_from_host(activation_bits.data(), device_activation.bytes);
        guarded_output.fill(0xff);
        graph.launch(stream);
        sign = -1.0;
    } else {
        launch();
    }
    cuda_synchronize(stream);

    const std::string label = "BF16_A16 vision Linear [" + std::to_string(rows) + "," +
                              std::to_string(hidden) + "] T=" + std::to_string(tokens) +
                              (replay ? " graph" : " eager");
    int failures = guarded_output.verify_guards(label);
    const auto output_bits = from_device<std::uint16_t>(guarded_output.data(), outputs);
    for (std::size_t index = 0; index < outputs; ++index) {
        if (!std::isfinite(bf16_to_f32(output_bits[index]))) {
            std::cerr << label << ": element " << index << " is not finite\n";
            ++failures;
            break;
        }
    }
    std::vector<double> actual, expected;
    actual.reserve(checked.size() * rows);
    expected.reserve(checked.size() * rows);
    for (std::size_t index = 0; index < checked.size(); ++index) {
        for (std::int32_t row = 0; row < rows; ++row) {
            const std::size_t at = static_cast<std::size_t>(checked[index]) * rows + row;
            actual.push_back(bf16_to_f32(output_bits[at]));
            expected.push_back(sign * oracle[index * rows + row]);
        }
    }
    failures += verify_reduction(label, actual, expected, kA16Tolerance);
    if (from_device<std::uint16_t>(device_activation, activation_bits.size()) != activation_bits) {
        std::cerr << label << ": modified its activation\n";
        ++failures;
    }
    failures += weight.verify_preserved(label + " weight");
    return failures;
}

// The BF16 vision tower projections of Qwen3.8-Flash-Next and Qwen3.5 (and Quasar's merger
// [5120,4608]), Flash-Next's BF16 text prefill projections and Mistral 5's GDP gating rows are
// registered problems. Calls up to T = 4100 compare every output with the FP64 oracle; T = 16384
// and 65536 compare complete columns at tile seams and both ends. [4304,1152] and [1152,4304]
// exercise the N and K tails of the tail-capable TMA route, [96,2560] and [96,3072] problems
// narrower than one tile.
int run_vision_bf16_linear() {
    constexpr std::int32_t kFullTokens = 4100;
    const std::vector<std::pair<int, int>> shapes = {
        {13952, 2560}, // Flash-Next QSA query, gate, key, value and index projections (one group)
        {96, 2560},    // Flash-Next GDN a/b projections
        {96, 3072},    // Mistral 5 GDP decay and beta rows
        {1152, 1536}, // patch embedding
        {3456, 1152}, // fused QKV
        {1152, 1152}, // attention output
        {4304, 1152}, // MLP fc1: N tail
        {1152, 4304}, // MLP fc2: K tail
        {4608, 4608}, // merger fc1
        {2560, 4608}, // merger fc2 (Flash-Next)
        {5120, 4608}, // merger fc2 (Quasar)
    };
    std::vector<std::int32_t> first_tokens(kFullTokens);
    for (std::int32_t token = 0; token < kFullTokens; ++token) first_tokens[token] = token;
    const auto first = [&](std::int32_t tokens) {
        return std::span<const std::int32_t>(first_tokens).first(static_cast<std::size_t>(tokens));
    };
    DeviceContext context;
    int failures = 0;
    for (const auto& [n, k] : shapes) {
        const DeviceWeight weight(make_patterned(n, k, 424U));
        const std::vector<double> oracle = oracle_tokens(weight.host, first_tokens);
        for (const std::int32_t tokens :
             {1,   2,    3,    8,    9,    15,   16,   17,   31,   32,   33,   63,   64,
              65,  127,  128,  129,  255,  256,  257,  383,  384,  385,  511,  512,  513,
              767, 768,  769,  1023, 1024, 1025, 1151, 1152, 1153, 2047, 2048, 2049, 2303,
              2304, 2305, 4095, 4096, 4100}) {
            failures +=
                run_vision_case(weight, tokens, first(tokens), oracle, false, context.stream);
        }
        for (const std::int32_t tokens : {1, 9, 65, 1025, 4100}) {
            failures += run_vision_case(weight, tokens, first(tokens), oracle, true, context.stream);
        }
        // Mistral 5's [96,3072] seams the list above misses: its selector changes route after 1,536 and 3,072.
        if (n == 96 && k == 3072) {
            for (const std::int32_t tokens : {1535, 1536, 1537, 3071, 3072, 3073}) {
                failures += run_vision_case(weight, tokens, first(tokens), oracle, false, context.stream);
            }
        }
        for (const std::int32_t tokens : {16384, 65536}) {
            std::vector<std::int32_t> checked{0,    1,          127,          128,
                                              4095, 4096,       4097,         tokens / 2,
                                              tokens - 257,     tokens - 256, tokens - 2,
                                              tokens - 1};
            std::sort(checked.begin(), checked.end());
            checked.erase(std::unique(checked.begin(), checked.end()), checked.end());
            failures += run_vision_case(weight, tokens, checked, oracle_tokens(weight.host, checked),
                                        false, context.stream);
        }
    }
    return failures;
}

int run_general_bf16_linear() {
    // Shapes outside the specialised table route to the general runtime-shape GEMM fallback. Cover
    // the minimal tile, non-tile-aligned extents (the row/column boundary guards), multi-tile
    // grids, and the QAT full-precision vocab head's real shape.
    int failures = 0;
    const std::vector<std::pair<int, int>> shapes = {
        {32, 32},   // exactly one 32x32 tile
        {50, 70},   // not a multiple of 32 in either extent
        {63, 33},   // odd extents
        {128, 256}, // multiple tiles
        {248320, 5120},  // QAT bf16 lm_head [vocab, hidden]
    };
    for (const auto& [n, k] : shapes) {
        DeviceWeight weight(make_patterned(n, k, 421U));
        for (int tokens : {1, 2, 32, 33, 128}) {
            failures += run_bf16_linear_case(weight, tokens);
        }
    }
    // Qwen3.8-Flash-Next's BF16 projections (hyper-connection down/up, GDN, QSA, shared expert,
    // PLE). Decode-sized calls (T <= 8) take the small-T path (a row per warp for N <= 256, as the GDN
    // control [96, 2560], at every width); T = 9 and 64 the tile GEMM.
    const std::vector<std::pair<int, int>> qwen4_shapes = {
        {324, 10240}, {320, 10240}, {10240, 320}, {16384, 2560}, {96, 2560},
        {2560, 6144}, {13952, 2560}, {1280, 2560}, {2560, 640}, {12800, 2560},
    };
    for (const auto& [n, k] : qwen4_shapes) {
        DeviceWeight weight(make_patterned(n, k, 423U));
        for (int tokens : {1, 2, 3, 5, 8, 9, 64}) { failures += run_bf16_linear_case(weight, tokens); }
        if (n <= 256) {
            for (int tokens : {4, 6, 7}) { failures += run_bf16_linear_case(weight, tokens); }
        }
        failures += run_bf16_linear_case(weight, 1, true);
        failures += run_bf16_linear_case(weight, 8, true);
    }
    return failures;
}

int run_width_invariance(int n, int k, int widest_columns, std::initializer_list<int> widths, std::uint32_t seed);

// A DSpine drafter's bridge shapes (shapes/dspine_bridge.cu): the skinny GEMV in launches of 16 columns up to 128,
// against the reference at the widths a round makes (a row's 2..16 columns, up to eight rows) and past them, eager
// and replayed; and a column's bits are the same at every width from 1 to 128.
int run_dspine_bridge() {
    int failures = 0;
    for (const auto& [n, k] : std::vector<std::pair<int, int>>{{1024, 5120}, {1536, 1024}, {5120, 512}}) {
        DeviceWeight weight(make_patterned(n, k, 431U));
        for (int tokens : {1, 2, 8, 9, 12, 15, 16, 17, 32, 33, 64, 128, 129}) {
            failures += run_bf16_linear_case(weight, tokens);
        }
        failures += run_bf16_linear_case(weight, 16, true);
        failures += run_bf16_linear_case(weight, 48, true);
    }
    failures += run_width_invariance(1024, 5120, 128, {1, 8, 9, 15, 16, 17, 33, 64, 127}, 433U);
    failures += run_width_invariance(5120, 512, 128, {1, 9, 16, 40, 100}, 437U);
    return failures;
}

int run_bf16_linear() {
    int failures = 0;
    DeviceWeight attention_weight(make_patterned(14336, 5120, 401U));
    DeviceWeight output_weight(make_patterned(5120, 6144, 409U));
    for (DeviceWeight* weight : {&attention_weight, &output_weight}) {
        for (int tokens = 1; tokens <= 33; ++tokens) {
            failures += run_bf16_linear_case(*weight, tokens);
        }
        for (int tokens :
             {63, 64, 65, 66, 95, 96, 97, 98, 127, 128, 129, 130, 191, 192, 193, 194, 1024, 1536}) {
            failures += run_bf16_linear_case(*weight, tokens);
        }
        for (int tokens : {3, 7, 13, 19, 23, 25, 29, 33, 64, 65, 97, 129, 193}) {
            failures += run_bf16_linear_case(*weight, tokens, true);
        }
    }
    for (const int k : {5120, 6656}) { failures += run_selector_linear(k); }
    failures += run_vision_bf16_linear();
    failures += run_general_bf16_linear();
    failures += run_dspine_bridge();
    return failures;
}

// NInfer's text geometries. Infernix's BF16 selectors serve any column count, the vision shapes too
// (run_vision_bf16_linear covers those against the oracle), so no geometry has a restricted domain.
struct Geometry {
    int n, k;
    std::initializer_list<int> boundaries;
};

constexpr std::array kNewGeometries{
    // Nano served GDP parent and output, latent down and up.
    Geometry{18432, 3072, {8, 16, 32, 64, 256, 512, 4096, 16384}},
    Geometry{3072, 1536, {8, 16, 128, 256, 1024, 4096, 16384}},
    Geometry{768, 3072, {8, 16, 64, 128, 256, 512, 1024, 4096, 8192, 16384}},
    Geometry{3072, 768, {8, 16, 64, 128, 256, 2048, 4096, 16384}},
    Geometry{48, 2560, {1, 8, 12, 16, 128}},
    Geometry{96, 2560, {1, 4, 16, 128, 512}},
    Geometry{1664, 2560, {1, 16, 48, 64, 96, 128, 512}},
    Geometry{324, 10240, {1, 8, 48, 96, 128, 512}},
    Geometry{320, 10240, {1, 8, 48, 96, 128, 512}},
    Geometry{10240, 320, {1, 16, 48, 64, 128}},
    Geometry{12800, 2560, {1, 8, 16, 32, 48, 64, 96, 128, 512}},
    Geometry{248320, 2560, {1, 8, 16, 32, 64, 96}},
    Geometry{13952, 2560, {1, 8, 16, 32, 48, 64, 96, 128, 512}},
    Geometry{2560, 6144, {1, 8, 16, 32, 64, 96, 128, 512}},
    Geometry{2560, 2560, {1, 8, 32, 48, 64, 96, 128, 512, 2048}},
    // Qwen4-35B-A3B's Dense8 BF16 projections: T <= 8 the small-T kernels, wider calls one TMA schedule (whose bits
    // must not depend on the width: run_bf16_linear_case checks each width against the oracle).
    Geometry{9856, 2048, {1, 8, 9, 16, 64, 128, 333, 512}},
    Geometry{10240, 2048, {1, 8, 9, 16, 64, 129, 512}},
    Geometry{64, 2048, {1, 4, 8, 9, 64, 129, 512, 2048}},
    Geometry{12288, 2048, {1, 8, 9, 64, 200, 512}},
    Geometry{2048, 4096, {1, 8, 9, 64, 200, 512}},
    Geometry{1024, 2048, {1, 8, 9, 64, 200, 512}},
    Geometry{2048, 512, {1, 8, 9, 64, 200, 512}},
    // The bit-exact artifact's hyper-connection mixers (down and injection rows as one matrix, the final mixer's down,
    // the up).
    Geometry{260, 8192, {1, 8, 9, 64, 513, 1025}},
    Geometry{256, 8192, {1, 8, 9, 64, 65}},
    Geometry{8192, 256, {1, 8, 9, 64, 200, 512}},
    // Infernix's Qwen3.8-Flash-Next shapes.
    Geometry{16384, 2560, {1, 8, 32, 64, 128, 256, 512}},
    Geometry{1280, 2560, {1, 8, 64, 128, 384, 512}},
    Geometry{2560, 640, {1, 8, 32, 192, 384, 512}},
};

infernix::test::quantized_weight::PackedWeight cancellation_weight(int n, int k, std::uint32_t seed) {
    auto result = infernix::test::linear::make_bf16_weight(n, k, seed);
    for (int row = 0; row < n; ++row) {
        for (int column = 0; column < k; column += 2) {
            const auto offset = (static_cast<std::size_t>(row) * k + column) * 2;
            auto value =
                infernix::test::quantized_weight::detail::load_u16_le(result.payload, offset);
            if (column == k - 2 && (value & 0x7fff) == 0) value = 0x3d80;
            infernix::test::quantized_weight::detail::store_u16_le(result.payload, offset, value);
            infernix::test::quantized_weight::detail::store_u16_le(result.payload, offset + 2, value);
        }
    }
    return result;
}

int run_new_bf16_geometry(const Geometry& shape) {
    using namespace infernix::test::linear;
    const int step    = 1;
    const int maximum = std::numeric_limits<int>::max();
    const bool wide   = shape.n == 2560 && shape.k == 2560;
    int failures      = 0;
    for (const auto policy :
         {ops::LinearPolicy::A16Only, ops::LinearPolicy::AllowA8, ops::LinearPolicy::AllowA4}) {
        if (ops::linear_workspace_capacity_bytes(QType::BF16, shape.n, shape.k, policy, step,
                                                 maximum) != 0) {
            std::cerr << "BF16: expected zero workspace across the admitted column domain\n";
            ++failures;
        }
        const std::vector<std::pair<int, int>> invalid{{0, step}, {-1, step}, {8, 4}};
        for (auto [lo, hi] : invalid) {
            try {
                (void)ops::linear_workspace_capacity_bytes(QType::BF16, shape.n, shape.k, policy,
                                                           lo, hi);
                std::cerr << "BF16: accepted an invalid column domain\n";
                ++failures;
            } catch (const std::invalid_argument&) {}
        }
    }
    failures += verify_workspace_envelopes(QType::BF16, shape.n, shape.k);
    std::set<int> points;
    if (shape.n <= 640) {
        for (int t = step; t <= 128; t += step) points.insert(t);
    } else {
        for (int t : {1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128})
            points.insert(t);
    }
    points.insert({129, 256, 512, 1024, 1025});
    if (wide) points.insert({2048, 4096});
    for (int end : shape.boundaries)
        for (int t : {end - step, end, end + step})
            if (t >= step && t <= maximum && t % step == 0) points.insert(t);
    std::vector<Invocation> calls;
    for (int t : points) calls.push_back({t});
    std::set<int> anchors{step, 4, 8, 128, 512, 1024};
    if (wide) anchors.insert({2048, 4096});
    for (int t : anchors) {
        calls.push_back({t, CallForm::Policy, ops::LinearPolicy::A16Only, true});
        calls.push_back({t, CallForm::A16Convenience});
    }
    for (int end : shape.boundaries) {
        for (int t : {end, end + step})
            if (t >= step && t <= maximum && t % step == 0)
                calls.push_back({t, CallForm::Policy, ops::LinearPolicy::A16Only, true});
        if (end >= step && end % step == 0) calls.push_back({end, CallForm::A16Convenience});
    }
    calls.push_back({17, CallForm::Policy, ops::LinearPolicy::AllowA8});
    calls.push_back({64, CallForm::Policy, ops::LinearPolicy::AllowA4});
    // The column-invariant route (the skinny GEMV at every width), where the problem registers it.
    if (ops::linear_column_invariant_route(QType::BF16, shape.n, shape.k)) {
        for (int t : {1, 9, 16, 17, 40}) calls.push_back({t, CallForm::Policy, ops::LinearPolicy::A16ColumnInvariant});
    }
    const std::uint32_t seed = static_cast<std::uint32_t>(shape.n + shape.k + 431);
    failures += run_shape("BF16_A16", ActivationCompute::A16, make_bf16_weight,
                          {shape.n, shape.k, seed,
                           shape.n <= 640 ? Comparison::Full : Comparison::Sampled, true, calls});
    if (shape.n > 640) {
        std::set<int> full_points{step, 4, 8};
        std::vector<Invocation> full;
        for (int t : full_points) full.push_back({t});
        failures += run_shape("BF16_A16 full", ActivationCompute::A16, make_bf16_weight,
                              {shape.n, shape.k, seed + 1, Comparison::Full, true, full});
    }
    if (shape.n <= 640 || shape.k == 320 || shape.k % 64 != 0) {
        std::set<int> tail_points{step, 4, 8, 128};
        std::vector<Invocation> tail;
        for (int t : tail_points) tail.push_back({t});
        tail.push_back({128, CallForm::Policy, ops::LinearPolicy::A16Only, true});
        failures += run_shape("BF16_A16 K tail", ActivationCompute::A16, make_bf16_weight,
                              {shape.n, shape.k, seed + 2,
                               shape.n <= 640 ? Comparison::Full : Comparison::Sampled, true, tail,
                               ActivationPattern::KTail});
    }
    if (shape.n <= 96) {
        const std::array cancel{Invocation{1}, Invocation{4}, Invocation{8}, Invocation{128},
                                Invocation{8, CallForm::Policy, ops::LinearPolicy::A16Only, true}};
        failures += run_shape("BF16_A16 cancellation", ActivationCompute::A16, cancellation_weight,
                              {shape.n, shape.k, seed + 3, Comparison::Full, true, cancel,
                               ActivationPattern::Cancellation});
    }
    return failures;
}

int run_new_bf16(int selected_n = 0, int selected_k = 0) {
    int failures = 0;
    bool found   = selected_n == 0;
    for (const auto& shape : kNewGeometries) {
        if (selected_n && (shape.n != selected_n || shape.k != selected_k)) continue;
        found = true;
        failures += run_new_bf16_geometry(shape);
    }
    if (!found) throw std::invalid_argument("BF16 test: unknown geometry");
    return failures;
}

// The general runtime-shape GEMM (recipe C's QSA indexer [640, 2560] among its shapes): each output is one fmaf chain
// over K in order whatever the tile and the call's width (candidates NQ-06), so a call's columns equal the same
// columns of a call of another width, partial tiles included. Past the skinny route (T > 8), against a 4,096-column
// call, bit for bit.
int run_general_tile_widths() {
    // 9-64 columns take the chain kernel, past them the tile: every width gives a column the same bits.
    if (const int failures = run_width_invariance(640, 2560, 4096, {9, 12, 16, 17, 31, 32, 33, 48, 63, 64, 65, 1023,
                                                                     1024, 1087, 1088, 1089, 2048, 3000},
                                                  467U)) {
        return failures;
    }
    // A K that is not a multiple of the tile's 32 (the zero-padded tail) and an odd row count.
    return run_width_invariance(203, 2568, 256, {9, 16, 40, 64, 65}, 479U);
}

// Qwen4-35B-A3B's BF16 shapes (shapes/qwen4_35b.cu) change schedule with the width past 8 columns, all of them tiles
// not split along K: a call's columns equal the same columns of a 4,096-column call, bit for bit, on each side of
// every seam (a prompt column's bits must not depend on its chunk).
int run_qwen4_35b_widths() {
    int failures = 0;
    std::uint32_t seed = 491U;
    for (const auto& [n, k] : std::vector<std::pair<int, int>>{{9856, 2048}, {12288, 2048}, {2048, 4096}, {1024, 2048},
                                                               {2048, 512}, {260, 8192}, {256, 8192}, {8192, 256},
                                                               {64, 2048}, {10240, 2048}}) {
        failures += run_width_invariance(n, k, 4096, {9, 16, 32, 33, 64, 65, 128, 129, 256, 257, 512, 513, 1024, 1025,
                                                      2048, 2049, 3000},
                                         seed += 2U);
    }
    return failures;
}

// The column-invariant route (A16ColumnInvariant) of [n, k]: every
// column of a call of each width equals that column's one-column A16 call bit for bit (the skinny GEMV's bits, which
// decode rounds of 1-8 columns give it). Columns 0..widest_columns - 1.
int run_column_invariance(int n, int k, int widest_columns, std::initializer_list<int> widths, std::uint32_t seed) {
    const auto host = infernix::test::linear::make_bf16_weight(n, k, seed);
    std::vector<std::uint16_t> activation(static_cast<std::size_t>(k) * widest_columns);
    std::uint32_t state = seed;
    for (auto& bits : activation) {
        state = state * 1664525U + 1013904223U;
        bits  = infernix::test::f32_to_bf16(static_cast<float>(static_cast<std::int32_t>(state >> 8) - (1 << 23)) /
                                            static_cast<float>(1 << 23));
    }
    void *weight = nullptr, *x = nullptr, *y = nullptr;
    infernix::test::cuda_check(cudaMalloc(&weight, host.payload.size()), "weight");
    infernix::test::cuda_check(cudaMalloc(&x, activation.size() * 2), "activation");
    infernix::test::cuda_check(cudaMalloc(&y, static_cast<std::size_t>(n) * widest_columns * 2), "output");
    infernix::test::cuda_check(cudaMemcpy(weight, host.payload.data(), host.payload.size(), cudaMemcpyHostToDevice),
                               "upload weight");
    infernix::test::cuda_check(cudaMemcpy(x, activation.data(), activation.size() * 2, cudaMemcpyHostToDevice),
                               "upload activation");
    const infernix::Weight w = host.device_weight(weight);
    DeviceArena workspace(256);
    const auto run = [&](int first, int t, ops::LinearPolicy policy) {
        infernix::Tensor input(static_cast<std::uint16_t*>(x) + static_cast<std::size_t>(first) * k, infernix::DType::BF16,
                               {k, t});
        infernix::Tensor output(y, infernix::DType::BF16, {n, t});
        infernix::ops::linear(input, w, output, policy, workspace, nullptr);
        std::vector<std::uint16_t> out(static_cast<std::size_t>(n) * t);
        infernix::test::cuda_check(cudaMemcpy(out.data(), y, out.size() * 2, cudaMemcpyDeviceToHost), "read columns");
        return out;
    };
    std::vector<std::uint16_t> single(static_cast<std::size_t>(n) * widest_columns);
    for (int column = 0; column < widest_columns; ++column) {
        const std::vector<std::uint16_t> one = run(column, 1, ops::LinearPolicy::A16ColumnInvariant);
        std::copy(one.begin(), one.end(), single.begin() + static_cast<std::ptrdiff_t>(column) * n);
    }
    int failures = 0;
    for (int t : widths) {
        const std::vector<std::uint16_t> out = run(0, t, ops::LinearPolicy::A16ColumnInvariant);
        std::size_t differing = 0;
        for (std::size_t i = 0; i < out.size(); ++i) differing += out[i] != single[i];
        if (differing != 0) {
            std::cerr << "BF16_A16 [" << n << "," << k << "] A16ColumnInvariant T=" << t << ": " << differing
                      << " outputs differ from one-column calls'\n";
            ++failures;
        }
    }
    cudaFree(weight);
    cudaFree(x);
    cudaFree(y);
    return failures;
}

// Full bit comparisons against one column at a time across the grid
// and tail boundaries. Check represented inputs against FP64 on the
// wider calls too, including the last parallel width and its successor.
int run_width_invariance(int n, int k, int widest_columns, std::initializer_list<int> widths, std::uint32_t seed);

int run_prompt_grids() {
    using namespace infernix::test::linear;
    int failures = 0;
    std::uint32_t seed = 8637;
    // Nano's tensor-core prompt schedules: both sides of every seam of the five selectors against one 16,384-column call.
    for (const auto& [n, k] : std::vector<std::pair<int, int>>{{18432, 3072}, {3072, 1536}, {768, 3072}, {3072, 768},
                                                                {96, 3072}}) {
        failures += run_width_invariance(n, k, 16384, {1, 2, 15, 16, 17, 32, 33, 64, 65, 128, 129, 256, 257, 512, 513,
                                                       1024, 1025, 1536, 1537, 2048, 2049, 3072, 3073, 4096, 4097, 8192,
                                                       8193, 16383}, seed++);
    }
    for (const auto& [n, k] : std::vector<std::pair<int, int>>{{18432, 3072}, {3072, 1536}, {768, 3072},
                                                                {3072, 768}, {96, 3072}, {132, 3072}}) {
        failures += run_column_invariance(n, k, 1025, {16, 17, 22, 39, 40, 63, 64, 65, 97, 255, 256, 257,
                                                      1023, 1024, 1025}, seed++);
        std::vector<Invocation> calls;
        for (int t : {17, 39, 40, 64, 65, 256, 257, 1024, 1025, 4096, 8192, 16383, 16384, 16385}) {
            calls.push_back({t, CallForm::Policy, ops::LinearPolicy::A16ColumnInvariant, t == 65 || t == 4096});
        }
        failures += run_shape("BF16 invariant prompt", ActivationCompute::A16, make_bf16_weight,
                              {n, k, seed++, Comparison::Sampled, true, calls});
    }
    return failures;
}

// A16ColumnInvariant on a BF16 problem whose one-column route is the skinny GEMV (Qwen4-35B-A3B's shapes here) runs
// that GEMV in launches of up to 16 columns instead of one launch a column: every width keeps the one-column bits; a
// problem whose one-column route is another (a DSpine bridge's own GEMV) registers no such route.
int run_column_invariant_widths() {
    int failures       = 0;
    std::uint32_t seed = 811U;
    for (const auto& [n, k] : std::vector<std::pair<int, int>>{{9856, 2048}, {12288, 2048}, {2048, 4096}, {1024, 2048},
                                                               {2048, 512}, {260, 8192}, {256, 8192}, {8192, 256},
                                                               {64, 2048}, {10240, 2048}}) {
        if (!ops::linear_column_invariant_route(QType::BF16, n, k)) {
            std::cerr << "BF16_A16 [" << n << "," << k << "]: no column-invariant route\n";
            ++failures;
            continue;
        }
        failures += run_column_invariance(n, k, 40, {1, 5, 8, 9, 12, 15, 16, 17, 33, 40}, seed += 2U);
    }
    if (ops::linear_column_invariant_route(QType::BF16, 1024, 5120)) {
        std::cerr << "BF16_A16 [1024,5120]: a column-invariant route registered over the bridge's own GEMV\n";
        ++failures;
    }
    return failures;
}

// A call's columns against the same columns of a `widest`-column call of [n, k], bit for bit, at each width.
int run_width_invariance(int n, int k, int widest_columns, std::initializer_list<int> widths, std::uint32_t seed) {
    const int kWidest = widest_columns;
    const auto host   = infernix::test::linear::make_bf16_weight(n, k, seed);
    std::vector<std::uint16_t> activation(static_cast<std::size_t>(k) * kWidest);
    std::uint32_t state = seed;
    for (auto& bits : activation) {
        state = state * 1664525U + 1013904223U;
        bits  = infernix::test::f32_to_bf16(static_cast<float>(static_cast<std::int32_t>(state >> 8) - (1 << 23)) /
                                            static_cast<float>(1 << 23));
    }
    void *weight = nullptr, *x = nullptr, *y = nullptr;
    infernix::test::cuda_check(cudaMalloc(&weight, host.payload.size()), "weight");
    infernix::test::cuda_check(cudaMalloc(&x, activation.size() * 2), "activation");
    infernix::test::cuda_check(cudaMalloc(&y, static_cast<std::size_t>(n) * kWidest * 2), "output");
    infernix::test::cuda_check(cudaMemcpy(weight, host.payload.data(), host.payload.size(), cudaMemcpyHostToDevice),
                               "upload weight");
    infernix::test::cuda_check(cudaMemcpy(x, activation.data(), activation.size() * 2, cudaMemcpyHostToDevice),
                               "upload activation");
    const infernix::Weight w = host.device_weight(weight);
    const auto run = [&](int t) {
        infernix::Tensor input(x, infernix::DType::BF16, {k, t});
        infernix::Tensor output(y, infernix::DType::BF16, {n, t});
        infernix::ops::linear(input, w, output, nullptr);
        std::vector<std::uint16_t> out(static_cast<std::size_t>(n) * t);
        infernix::test::cuda_check(cudaMemcpy(out.data(), y, out.size() * 2, cudaMemcpyDeviceToHost), "read columns");
        return out;
    };
    const std::vector<std::uint16_t> widest = run(kWidest);
    int failures = 0;
    for (int t : widths) {
        const std::vector<std::uint16_t> out = run(t);
        std::size_t differing = 0;
        for (std::size_t i = 0; i < out.size(); ++i) differing += out[i] != widest[i];
        if (differing != 0) {
            std::cerr << "BF16_A16 [" << n << "," << k << "] T=" << t << ": " << differing
                      << " outputs differ from a " << kWidest << "-column call's\n";
            ++failures;
        }
    }
    cudaFree(weight);
    cudaFree(x);
    cudaFree(y);
    return failures;
}

} // namespace

INFERNIX_OP_TEST(linear_bf16_a16) {
    if (infernix::test::cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }

    try {
        int n = 0, k = 0;
        const bool prompt = argc == 2 && std::string_view(argv[1]) == "--prompt-grids";
        if (argc == 4 && std::string_view(argv[1]) == "--shape") {
            n = std::stoi(argv[2]);
            k = std::stoi(argv[3]);
            if (n <= 0 || k <= 0) throw std::invalid_argument("BF16 test: positive N/K required");
        } else if (!prompt && argc != 1) {
            throw std::invalid_argument("usage: infernix_ops_linear_test linear_bf16_a16 [--shape N K | --prompt-grids]");
        }
        int failures = n == 0 ? run_prompt_grids() : 0;
        if (!prompt) {
            if (n == 0) {
                failures += run_bf16_linear() + run_general_tile_widths() + run_qwen4_35b_widths() +
                            run_column_invariant_widths();
            }
            failures += run_new_bf16(n, k);
        }
        std::cout << (failures == 0 ? "OK" : "FAIL") << " BF16_A16 Linear\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "BF16_A16 Linear: " << error.what() << '\n';
        return 1;
    }
}
