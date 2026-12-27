// nvfp4_f16.h, the BF16 activations of Muse Glimmer 1.5's replies on FP16 tensor cores, on its MLP's NVFP4 matrices:
//
//   - against the FP64 product of the exactly decoded weights and the activations as given: the outputs' relative L2 error stays within 7.5 % of what rounding
//     the exact values to BF16 costs by itself. Three 4-bit terms (--a16-activations before 26 December 2026) must miss that. The limit was 4 % while an
//     FP16 sum held 64 products (1.9 % measured); sums of 256 take less of the board's power and measure 6.6 %;
//   - each column has the same bits at every width and in any company, across the tiles, whose K slices are joined in a block or on several SMs;
//   - the fused MLP against its two projections and the SwiGLU as separate launches, at every width, and in a graph, where its launches overlap;
//   - an infinity or a NaN stays in its column, and a value past the columns' bound is cut there.
#include "ops/linear/linear_test_common.h"
#include "ops/op_family.h"
#include "ops/op_tester.h"
#include "ops/quantized_weight.h"

#include "core/arena.h"
#include "core/device.h"
#include "ops/linear/nvfp4/nvfp4_column_terms.h"
#include "ops/linear/nvfp4/nvfp4_f16.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace infernix;
using namespace infernix::test;
using namespace infernix::test::linear;
namespace od = ops::detail;

// Normal values whose magnitude changes by up to eleven binades between groups of 16, as an activation's features differ.
std::vector<std::uint16_t> activations(std::int32_t k, std::int32_t columns, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    std::uniform_int_distribution<int> binade(-8, 3);
    std::vector<std::uint16_t> x(static_cast<std::size_t>(k) * columns);
    for (std::size_t g = 0; g < x.size(); g += 16) {
        const float gain = std::ldexp(1.0F, binade(rng));
        for (std::size_t j = 0; j < 16; ++j) { x[g + j] = f32_to_bf16(normal(rng) * gain); }
    }
    return x;
}
constexpr float kLargest = 56.0F; // seven standard deviations of the largest group

struct Problem {
    quantized_weight::PackedWeight host;
    DeviceBuffer payload;
    Weight weight;
    Problem(std::int32_t n, std::int32_t k, std::uint32_t seed) : host(make_nvfp4_mul_weight(n, k, seed)), payload(host.payload.size()) {
        payload.copy_from_host(host.payload.data(), payload.bytes);
        weight = host.device_weight(payload.p);
    }
};

struct Join {
    DeviceBuffer parts, arrivals;
    explicit Join(int tokens) : parts(od::nvfp4_f16_parts_bytes(tokens)), arrivals(od::kNvfp4F16Arrivals * 4) {
        cuda_check(cudaMemset(arrivals.p, 0, arrivals.bytes), "arrivals");
    }
    [[nodiscard]] od::Nvfp4F16Join view() const { return {static_cast<float*>(parts.p), static_cast<std::uint32_t*>(arrivals.p)}; }
};

std::vector<std::uint16_t> read(const DeviceBuffer& from, std::size_t values) {
    cuda_check(cudaDeviceSynchronize(), "launches");
    std::vector<std::uint16_t> got(values);
    cuda_check(cudaMemcpy(got.data(), from.p, values * 2, cudaMemcpyDeviceToHost), "read");
    return got;
}

std::vector<std::uint16_t> run(const Weight& w, const DeviceBuffer& input, DeviceBuffer& output, DeviceArena& arena, const Join& join, float unit, int first, int tokens) {
    const Tensor x(static_cast<std::uint16_t*>(input.p) + static_cast<std::size_t>(first) * w.k, DType::BF16, {w.k, tokens});
    Tensor y(output.p, DType::BF16, {w.n, tokens});
    cuda_check(cudaMemset(output.p, 0xff, output.bytes), "poison");
    arena.reset();
    const auto columns = od::allocate_nvfp4_f16_columns(arena, tokens, w.k, unit);
    od::encode_nvfp4_f16_columns(x, columns, nullptr);
    od::linear_nvfp4_f16(columns, w, y, join.view(), nullptr);
    try {
        return read(output, static_cast<std::size_t>(w.n) * tokens);
    } catch (const std::exception& error) { throw std::runtime_error("[" + std::to_string(w.n) + ", " + std::to_string(w.k) + "] T=" + std::to_string(tokens) + ": " + error.what()); }
}

const std::vector<int> kWidths{1, 2, 3, 8, 9, 15, 16, 17, 31, 32, 33, 47, 48, 49, 64, 65, 80, 96, 97, 112, 127, 128, 129, 200, 256, 300};
constexpr int kWidest = 310; // three launches, the last ragged

int run_matrix(std::int32_t n, std::int32_t k, std::uint32_t seed) {
    Problem p(n, k, seed);
    const auto bits = activations(k, kWidest, seed + 1);
    DeviceBuffer input(bits.size() * 2), output(static_cast<std::size_t>(n) * kWidest * 2);
    input.copy_from_host(bits.data(), input.bytes);
    DeviceArena arena(od::nvfp4_f16_columns_bytes(kWidest, k) + od::nvfp4_column_terms_bytes(kWidest, k, od::kNvfp4FineTerms) + 1024);
    const Join join(kWidest);
    const float unit        = od::nvfp4_f16_bounded_unit(kLargest);
    const std::string label = "muse f16 [" + std::to_string(n) + "," + std::to_string(k) + "]";
    const auto widest       = run(p.weight, input, output, arena, join, unit, 0, kWidest);

    std::vector<std::int32_t> rows;
    for (int i = 0; i < 48; ++i) { rows.push_back(static_cast<std::int32_t>((n - 1LL) * i / 47)); }
    for (int r : {1, 7, 8, 15, 16, 31, 32, 63, 64, 127, 128}) { rows.insert(rows.end(), {r, n - 1 - r}); }
    std::sort(rows.begin(), rows.end());
    rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
    const auto weight = quantized_weight::materialize_rows_fp32(p.host, rows);
    const auto m      = static_cast<std::int32_t>(rows.size());
    constexpr int kOracle = 40;
    const auto column_of  = [](int c) { return static_cast<std::size_t>(c) * (kWidest - 1) / (kOracle - 1); };
    std::vector<float> x(static_cast<std::size_t>(k) * kOracle);
    for (int c = 0; c < kOracle; ++c) {
        for (int i = 0; i < k; ++i) { x[static_cast<std::size_t>(c) * k + i] = bf16_to_f32(bits[column_of(c) * k + i]); }
    }
    std::vector<double> exact(static_cast<std::size_t>(m) * kOracle);
    cpu_linear_gemm_fp64(weight.data(), x.data(), exact.data(), m, k, kOracle);
    const auto error = [&](const std::vector<std::uint16_t>* outputs) { // of the outputs, or of the exact values rounded
        double wrong = 0, all = 0;
        for (int c = 0; c < kOracle; ++c) {
            for (int r = 0; r < m; ++r) {
                const double e = exact[static_cast<std::size_t>(c) * m + r];
                const double v = outputs ? bf16_to_f32((*outputs)[column_of(c) * n + rows[r]]) : bf16_to_f32(f32_to_bf16(static_cast<float>(e)));
                wrong += (v - e) * (v - e), all += e * e;
            }
        }
        return std::sqrt(wrong / all);
    };
    arena.reset();
    const Tensor all(input.p, DType::BF16, {k, kWidest});
    Tensor y(output.p, DType::BF16, {n, kWidest});
    const auto terms = od::allocate_nvfp4_column_terms(arena, kWidest, k, od::kNvfp4FineTerms);
    od::encode_nvfp4_column_terms(all, terms, od::kNvfp4ColumnTermsTiled, 0.F, nullptr);
    od::linear_nvfp4_column_terms(terms, p.weight, y, nullptr);
    const auto three = read(output, static_cast<std::size_t>(n) * kWidest);
    const double floor = error(nullptr), ours = error(&widest), theirs = error(&three);
    std::cout << label << ": relative L2 " << ours << ", " << ours / floor << " times the output rounding's own; three 4-bit terms " << theirs / floor << " times\n";
    int failures = 0;
    constexpr double kLimit = 1.075;
    if (!(ours <= kLimit * floor)) { std::cerr << "FAIL: " << label << ": not the precision of BF16 activations\n", ++failures; }
    if (!(theirs > kLimit * floor)) { std::cerr << "FAIL: " << label << ": the criterion cannot tell three 4-bit terms from BF16 values\n", ++failures; }

    for (const int t : kWidths) {
        const int first = t < 64 ? 5 : 0; // off column zero, so that a dependence on the place shows as well
        const auto part = run(p.weight, input, output, arena, join, unit, first, t);
        if (std::memcmp(part.data(), widest.data() + static_cast<std::size_t>(first) * n, part.size() * 2) != 0) {
            std::cerr << "FAIL: " << label << " T=" << t << ": a column depends on the call's width\n", ++failures;
        }
    }
    // A column with an infinity, one with a NaN, and one with a value past the bound among finite ones.
    auto odd = std::vector<std::uint16_t>(bits.begin(), bits.begin() + static_cast<std::ptrdiff_t>(k) * 40);
    odd[static_cast<std::size_t>(k) * 3 + 77] = 0x7F80, odd[static_cast<std::size_t>(k) * 21 + k - 1] = 0x7FC0;
    odd[static_cast<std::size_t>(k) * 30 + 5] = f32_to_bf16(4.0e30F);
    input.copy_from_host(odd.data(), odd.size() * 2);
    const auto got = run(p.weight, input, output, arena, join, unit, 0, 40);
    for (int c = 0; c < 40; ++c) {
        const auto* const column = got.data() + static_cast<std::size_t>(c) * n;
        const auto finite        = std::count_if(column, column + n, [](std::uint16_t v) { return (v & 0x7F80) != 0x7F80; });
        const bool same          = std::memcmp(column, widest.data() + static_cast<std::size_t>(c) * n, static_cast<std::size_t>(n) * 2) == 0;
        // A weight of zero times an infinity is a NaN as well, so no output of such a column is finite.
        if (c == 3 || c == 21 ? finite != 0 : c == 30 ? finite != n : !same) {
            std::cerr << "FAIL: " << label << ": column " << c << " beside non-finite ones: " << finite << " finite outputs\n", ++failures;
        }
    }
    return failures;
}

int run_mlp(std::uint32_t seed) {
    constexpr int kH = 6656, kI = 19968;
    Problem gate_up(2 * kI, kH, seed), down(kH, kI, seed + 1);
    const auto bits = activations(kH, kWidest, seed + 2);
    DeviceBuffer input(bits.size() * 2), wide(std::size_t{2} * kI * kWidest * 2), product(std::size_t{kI} * kWidest * 2), output(std::size_t{kH} * kWidest * 2);
    input.copy_from_host(bits.data(), input.bytes);
    DeviceArena arena(od::nvfp4_f16_columns_bytes(kWidest, kH) + od::nvfp4_f16_columns_bytes(kWidest, kI) + 1024);
    const Join join(kWidest);
    const float unit = od::nvfp4_f16_bounded_unit(kLargest), product_unit = od::nvfp4_f16_calibrated_unit(down.weight), most = 6.F * 448.F * down.weight.input_scale;
    int exponent = 0, failures = 0;
    if (std::frexp(product_unit, &exponent) != 0.5F || !(most * product_unit > 0.25F) || !(most * product_unit < 1.F)) {
        std::cerr << "FAIL: the product's unit\n";
        return 1;
    }
    const auto packed = run(gate_up.weight, input, wide, arena, join, unit, 0, kWidest);
    const auto round  = [](float v) { return bf16_to_f32(f32_to_bf16(v)); };
    std::vector<std::uint16_t> activated(std::size_t{kI} * kWidest);
    for (std::size_t t = 0; t < kWidest; ++t) {
        for (std::size_t i = 0; i < kI; ++i) {
            const float gate = bf16_to_f32(packed[t * 2 * kI + i]), up = bf16_to_f32(packed[t * 2 * kI + kI + i]);
            activated[t * kI + i] = f32_to_bf16(round(gate / (1.F + std::exp(-gate))) * up);
        }
    }
    product.copy_from_host(activated.data(), product.bytes);
    const auto want = run(down.weight, product, output, arena, join, product_unit, 0, kWidest);
    std::vector<std::uint16_t> widest;
    for (int i = static_cast<int>(kWidths.size()); i >= 0; --i) { // the widest first
        const int t = i == static_cast<int>(kWidths.size()) ? kWidest : kWidths[static_cast<std::size_t>(i)];
        const Tensor x(input.p, DType::BF16, {kH, t});
        Tensor y(output.p, DType::BF16, {kH, t});
        cuda_check(cudaMemset(output.p, 0xff, output.bytes), "poison");
        arena.reset();
        const auto in   = od::allocate_nvfp4_f16_columns(arena, t, kH, unit);
        const auto room = od::allocate_nvfp4_f16_columns(arena, std::min(t, od::kNvfp4F16Tokens), kI, product_unit);
        cuda_check(cudaMemset(room.x, 0xff, std::size_t{kI} * static_cast<std::size_t>(room.stride) * 2), "poison");
        od::encode_nvfp4_f16_columns(x, in, nullptr);
        od::rounded_mlp_nvfp4_f16(in, gate_up.weight, down.weight, room, y, join.view(), nullptr);
        const auto got = read(output, std::size_t{kH} * t);
        if (widest.empty()) {
            widest = got;
            double difference = 0, size = 0;
            for (std::size_t v = 0; v < got.size(); ++v) {
                const double a = bf16_to_f32(got[v]), b = bf16_to_f32(want[v]);
                difference += (a - b) * (a - b), size += b * b;
            }
            const double distance = std::sqrt(difference / size); // the host's exponential may round a value the other way
            std::cout << "muse f16 fused MLP: relative L2 " << distance << " from its projections\n";
            if (!(distance < 1.0e-3)) { std::cerr << "FAIL: the fused MLP differs from its projections\n", ++failures; }
        } else if (!std::equal(got.begin(), got.end(), widest.begin())) {
            std::cerr << "FAIL: the fused MLP's bits at T=" << t << " depend on the call's width\n", ++failures;
        }
    }
    // In a graph, as a reply runs it: the down projection then starts on what the gate and up projection has written while that still runs. Two inputs in turn
    // through the same product: a chunk read too early would be the other one's.
    cudaStream_t stream = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    constexpr int kFirst[2] = {3, 170}, kLayers = 6;
    for (const int t : {1, 8, 16, 17, 32, 48, 64, 96, 128}) {
        arena.reset();
        const auto in   = od::allocate_nvfp4_f16_columns(arena, t, kH, unit);
        const auto room = od::allocate_nvfp4_f16_columns(arena, t, kI, product_unit);
        cudaGraph_t graph       = nullptr;
        cudaGraphExec_t replies = nullptr;
        cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "capture");
        for (int layer = 0; layer < kLayers; ++layer) {
            const Tensor x(static_cast<std::uint16_t*>(input.p) + static_cast<std::size_t>(kFirst[layer % 2]) * kH, DType::BF16, {kH, t});
            Tensor y(static_cast<std::uint16_t*>(output.p) + static_cast<std::size_t>(layer % 2) * t * kH, DType::BF16, {kH, t});
            od::encode_nvfp4_f16_columns(x, in, stream);
            od::rounded_mlp_nvfp4_f16(in, gate_up.weight, down.weight, room, y, join.view(), stream);
        }
        cuda_check(cudaStreamEndCapture(stream, &graph), "captured");
        cuda_check(cudaGraphInstantiate(&replies, graph), "graph");
        for (int run = 0; run < 20; ++run) {
            cuda_check(cudaMemsetAsync(output.p, 0xff, std::size_t{kH} * 2 * t * 2, stream), "poison");
            cuda_check(cudaGraphLaunch(replies, stream), "launch");
            cuda_check(cudaStreamSynchronize(stream), "replay");
            const auto got = read(output, std::size_t{kH} * 2 * t);
            for (int half = 0; half < 2; ++half) {
                const auto* const part = got.data() + static_cast<std::size_t>(half) * t * kH;
                if (!std::equal(part, part + static_cast<std::size_t>(t) * kH, widest.begin() + static_cast<std::ptrdiff_t>(kFirst[half]) * kH)) {
                    std::cerr << "FAIL: the fused MLP in a graph, T=" << t << ", run " << run << ": other bits than one launch after another\n", ++failures;
                }
            }
        }
        cuda_check(cudaGraphExecDestroy(replies), "graph"), cuda_check(cudaGraphDestroy(graph), "graph");
    }
    cuda_check(cudaStreamDestroy(stream), "stream");
    return failures;
}

} // namespace

INFERNIX_OP_TEST(linear_nvfp4_f16) {
    if (!cuda_available()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures = 0;
    try {
        failures += run_matrix(39936, 6656, 1821U);
        failures += run_matrix(6656, 19968, 1831U);
        failures += run_mlp(1841U);
    } catch (const std::exception& error) {
        std::cerr << "Muse NVFP4 f16: " << error.what() << '\n';
        return 1;
    }
    std::cout << (failures == 0 ? "OK" : "FAIL") << " Muse NVFP4 matrices with BF16 activations\n";
    return failures == 0 ? 0 : 1;
}
