// nvfp4_terms_tile.h, the two 4-bit terms of Muse Glimmer 1.5's replies on the tiles made for few columns, on its MLP's NVFP4 matrices:
//
//   - against the FP64 product of the exactly decoded weights and the terms this test encodes itself (column_terms_oracle.h): the outputs' relative L2 error is
//     what rounding the exact values to BF16 costs by itself, within 2 % for the gate and up projection and 8 % for the down projection, whose codes are not always
//     the nearest. The first term alone and the unquantized activations must miss that;
//   - the gate and up projection has the bits of nvfp4_column_terms.h's tiles, the down projection their precision and, but for the order of its sums, their values;
//   - each column has the same bits at every width and in any company, across the tiles;
//   - the fused MLP against its two projections and the SwiGLU as separate launches, at every width, and in a graph, where its launches overlap;
//   - an infinity or a NaN stays in its column.
#include "ops/linear/column_terms_oracle.h"
#include "ops/linear/linear_test_common.h"
#include "ops/op_family.h"
#include "ops/op_tester.h"
#include "ops/quantized_weight.h"

#include "core/arena.h"
#include "core/device.h"
#include "ops/linear/nvfp4/nvfp4_column_terms.h"
#include "ops/linear/nvfp4/nvfp4_static_a4.h"
#include "ops/linear/nvfp4/nvfp4_terms_tile.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace infernix;
using namespace infernix::test;
using namespace infernix::test::linear;
namespace od = ops::detail;

// Normal values whose magnitude changes by up to eleven binades between groups of 16, as an activation's features differ; every seventh column is very small and
// another one very large, as each has a scale of its own.
std::vector<std::uint16_t> activations(std::int32_t k, std::int32_t columns, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    std::uniform_int_distribution<int> binade(-8, 3);
    std::vector<std::uint16_t> x(static_cast<std::size_t>(k) * columns);
    for (std::size_t g = 0; g < x.size(); g += 16) {
        const std::size_t column = g / static_cast<std::size_t>(k);
        const float gain         = std::ldexp(1.0F, binade(rng) + (column % 7 == 3 ? -40 : column % 7 == 5 ? 30 : 0));
        for (std::size_t j = 0; j < 16; ++j) { x[g + j] = f32_to_bf16(normal(rng) * gain); }
    }
    return x;
}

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

// Columns `first` on, each under its own scale (`fixed` 0) or a fixed one, times w.
std::vector<std::uint16_t> run(const Weight& w, const DeviceBuffer& input, DeviceBuffer& output, DeviceArena& arena, const Join& join, float fixed, int first, int tokens) {
    const Tensor x(static_cast<std::uint16_t*>(input.p) + static_cast<std::size_t>(first) * w.k, DType::BF16, {w.k, tokens});
    Tensor y(output.p, DType::BF16, {w.n, tokens});
    cuda_check(cudaMemset(output.p, 0xff, output.bytes), "poison");
    arena.reset();
    const auto columns = od::allocate_nvfp4_term_records(arena, tokens, w.k);
    od::encode_nvfp4_term_records(x, columns, fixed, nullptr);
    od::linear_nvfp4_term_records(columns, w, y, join.view(), nullptr);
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
    DeviceArena arena(od::nvfp4_term_records_bytes(kWidest, k) + od::nvfp4_column_terms_bytes(kWidest, k) + 1024);
    const Join join(kWidest);
    const std::string label = "muse term tiles [" + std::to_string(n) + "," + std::to_string(k) + "]";
    const auto widest       = run(p.weight, input, output, arena, join, 0.F, 0, kWidest);

    std::vector<std::int32_t> rows;
    for (int i = 0; i < 48; ++i) { rows.push_back(static_cast<std::int32_t>((n - 1LL) * i / 47)); }
    for (int r : {1, 7, 8, 15, 16, 31, 32, 63, 64, 127, 128}) { rows.insert(rows.end(), {r, n - 1 - r}); }
    std::sort(rows.begin(), rows.end());
    rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
    const auto weight = quantized_weight::materialize_rows_fp32(p.host, rows);
    const auto m      = static_cast<std::int32_t>(rows.size());
    int failures      = 0;
    const auto theirs = [&] { // nvfp4_column_terms.h's tiles, from the same codes
        const Tensor all(input.p, DType::BF16, {k, kWidest});
        Tensor y(output.p, DType::BF16, {n, kWidest});
        arena.reset();
        const auto planes = od::allocate_nvfp4_column_terms(arena, kWidest, k);
        od::encode_nvfp4_column_terms(all, planes, od::kNvfp4ColumnTermsTiled, 0.F, nullptr, k == 19968);
        od::linear_nvfp4_column_terms(planes, p.weight, y, nullptr);
        return read(output, static_cast<std::size_t>(n) * kWidest);
    }();
    std::size_t other = 0;
    for (std::size_t i = 0; i < theirs.size(); ++i) { other += theirs[i] != widest[i]; }
    std::cout << label << ": " << other << " of " << theirs.size() << " outputs have other bits than nvfp4_column_terms.h's\n";
    // The gate and up projection's sums have the same order. The down projection's three slices, summed apart, round four outputs in a thousand to the other neighbour.
    if (k == 6656 ? other != 0 : !(static_cast<double>(other) < 0.01 * static_cast<double>(theirs.size()))) { std::cerr << "FAIL: " << label << ": other values than nvfp4_column_terms.h's\n", ++failures; }
    // One magnitude of columns a comparison, or the largest alone would decide it.
    for (const int kind : {0, 3, 5}) {
        std::vector<int> columns;
        for (int c = 0; c < kWidest && columns.size() < 40; c += kind == 0 ? 3 : 1) {
            if (kind == 0 ? c % 7 != 3 && c % 7 != 5 : c % 7 == kind) { columns.push_back(c); }
        }
        const auto count = static_cast<int>(columns.size());
        std::vector<float> plain(static_cast<std::size_t>(k) * count), first(plain.size()), second(plain.size());
        for (int c = 0; c < count; ++c) {
            const auto at = static_cast<std::size_t>(c) * k;
            for (int i = 0; i < k; ++i) { plain[at + i] = bf16_to_f32(bits[static_cast<std::size_t>(columns[c]) * k + i]); }
            represented_terms(&plain[at], k, &first[at], &second[at]);
        }
        std::vector<double> whole(static_cast<std::size_t>(m) * count), one(whole.size()), exact(whole.size());
        cpu_linear_gemm_fp64(weight.data(), plain.data(), whole.data(), m, k, count);
        cpu_linear_gemm_fp64(weight.data(), first.data(), one.data(), m, k, count);
        cpu_linear_gemm_fp64(weight.data(), second.data(), exact.data(), m, k, count);
        for (std::size_t i = 0; i < exact.size(); ++i) { exact[i] += one[i]; }
        const auto error = [&](auto&& value) {
            double wrong = 0, all = 0;
            for (int c = 0; c < count; ++c) {
                for (int r = 0; r < m; ++r) {
                    const auto at  = static_cast<std::size_t>(c) * m + r;
                    const double v = value(c, r, at);
                    wrong += (v - exact[at]) * (v - exact[at]), all += exact[at] * exact[at];
                }
            }
            return std::sqrt(wrong / all);
        };
        const auto rounded = [](double v) { return static_cast<double>(bf16_to_f32(f32_to_bf16(static_cast<float>(v)))); };
        const double floor = error([&](int, int, std::size_t at) { return rounded(exact[at]); });
        const double ours  = error([&](int c, int r, std::size_t) { return static_cast<double>(bf16_to_f32(widest[static_cast<std::size_t>(columns[c]) * n + rows[r]])); });
        const double old   = error([&](int c, int r, std::size_t) { return static_cast<double>(bf16_to_f32(theirs[static_cast<std::size_t>(columns[c]) * n + rows[r]])); });
        const double less = error([&](int, int, std::size_t at) { return rounded(one[at]); }), more = error([&](int, int, std::size_t at) { return rounded(whole[at]); });
        std::cout << label << " columns " << kind << ": relative L2 " << ours << ", " << ours / floor << " times the output rounding's own; nvfp4_column_terms.h's " << old / floor << " times, one term " << less / floor
                  << " times, the unquantized activations " << more / floor << " times\n";
        // For K = 19968 the codes come from one reciprocal a term and group, which gives a value between two codes the farther one at times: 5 % above rounding alone,
        // for these tiles and for nvfp4_column_terms.h's alike.
        const double kLimit = k == 6656 ? 1.02 : 1.08;
        if (!(ours <= kLimit * floor)) { std::cerr << "FAIL: " << label << ": not the product of two terms\n", ++failures; }
        if (!(ours <= 1.01 * old)) { std::cerr << "FAIL: " << label << ": less exact than nvfp4_column_terms.h's tiles\n", ++failures; }
        if (!(less > kLimit * floor) || !(more > kLimit * floor)) { std::cerr << "FAIL: " << label << ": the criterion cannot tell two terms from that\n", ++failures; }
    }

    for (const int t : kWidths) {
        const int first = t < 64 ? 5 : 0; // off column zero, so that a dependence on the place shows as well
        const auto part = run(p.weight, input, output, arena, join, 0.F, first, t);
        if (std::memcmp(part.data(), widest.data() + static_cast<std::size_t>(first) * n, part.size() * 2) != 0) {
            std::cerr << "FAIL: " << label << " T=" << t << ": a column depends on the call's width\n", ++failures;
        }
    }
    auto odd = std::vector<std::uint16_t>(bits.begin(), bits.begin() + static_cast<std::ptrdiff_t>(k) * 40);
    odd[static_cast<std::size_t>(k) * 3 + 77] = 0x7F80, odd[static_cast<std::size_t>(k) * 21 + k - 1] = 0x7FC0;
    input.copy_from_host(odd.data(), odd.size() * 2);
    const auto got = run(p.weight, input, output, arena, join, 0.F, 0, 40);
    for (int c = 0; c < 40; ++c) {
        if (c != 3 && c != 21 && std::memcmp(got.data() + static_cast<std::size_t>(c) * n, widest.data() + static_cast<std::size_t>(c) * n, static_cast<std::size_t>(n) * 2) != 0) {
            std::cerr << "FAIL: " << label << ": column " << c << " has other bits beside non-finite ones\n", ++failures;
        }
    }
    return failures;
}

int run_mlp(std::uint32_t seed) {
    constexpr int kH = 6656, kI = 19968;
    Problem gate_up(2 * kI, kH, seed), down(kH, kI, seed + 1);
    auto bits = activations(kH, kWidest, seed + 2);
    for (std::size_t i = 0; i < bits.size(); ++i) { // no very large or small columns: the product shares one scale
        const std::size_t c = i / kH;
        if (c % 7 == 3 || c % 7 == 5) { bits[i] = f32_to_bf16(bf16_to_f32(bits[i]) * (c % 7 == 3 ? 0x1p40F : 0x1p-30F)); }
    }
    DeviceBuffer input(bits.size() * 2), wide(std::size_t{2} * kI * kWidest * 2), product(std::size_t{kI} * kWidest * 2), output(std::size_t{kH} * kWidest * 2);
    input.copy_from_host(bits.data(), input.bytes);
    DeviceArena arena(od::nvfp4_term_records_bytes(kWidest, kH) + od::nvfp4_term_records_bytes(kWidest, kI) + 1024);
    const Join join(kWidest);
    const float scale = od::nvfp4_static_terms_scale(down.weight);
    int failures      = 0;
    const auto packed = run(gate_up.weight, input, wide, arena, join, 0.F, 0, kWidest);
    const auto round  = [](float v) { return bf16_to_f32(f32_to_bf16(v)); };
    std::vector<std::uint16_t> activated(std::size_t{kI} * kWidest);
    for (std::size_t t = 0; t < kWidest; ++t) {
        for (std::size_t i = 0; i < kI; ++i) {
            const float gate = bf16_to_f32(packed[t * 2 * kI + i]), up = bf16_to_f32(packed[t * 2 * kI + kI + i]);
            activated[t * kI + i] = f32_to_bf16(round(gate / (1.F + std::exp(-gate))) * up);
        }
    }
    product.copy_from_host(activated.data(), product.bytes);
    const auto want = run(down.weight, product, output, arena, join, scale, 0, kWidest);
    std::vector<std::uint16_t> widest;
    for (int i = static_cast<int>(kWidths.size()); i >= 0; --i) { // the widest first
        const int t = i == static_cast<int>(kWidths.size()) ? kWidest : kWidths[static_cast<std::size_t>(i)];
        const Tensor x(input.p, DType::BF16, {kH, t});
        Tensor y(output.p, DType::BF16, {kH, t});
        cuda_check(cudaMemset(output.p, 0xff, output.bytes), "poison");
        arena.reset();
        const auto in   = od::allocate_nvfp4_term_records(arena, t, kH);
        const auto room = od::allocate_nvfp4_term_records(arena, std::min(t, od::kNvfp4TermTileTokens), kI);
        cuda_check(cudaMemset(room.x, 0xff, std::size_t{kI} / 128 * static_cast<std::size_t>(room.stride) * od::kNvfp4TermRecordBytes), "poison");
        od::encode_nvfp4_term_records(x, in, 0.F, nullptr);
        od::rounded_mlp_nvfp4_term_records(in, gate_up.weight, down.weight, room, y, join.view(), nullptr);
        const auto got = read(output, std::size_t{kH} * t);
        if (widest.empty()) {
            widest = got;
            double difference = 0, size = 0;
            for (std::size_t v = 0; v < got.size(); ++v) {
                const double a = bf16_to_f32(got[v]), b = bf16_to_f32(want[v]);
                difference += (a - b) * (a - b), size += b * b;
            }
            const double distance = std::sqrt(difference / size); // the host's exponential may round a value the other way
            std::cout << "muse term tiles' fused MLP: relative L2 " << distance << " from its projections\n";
            if (!(size > 0) || !(distance < 1.0e-3)) { std::cerr << "FAIL: the fused MLP differs from its projections\n", ++failures; }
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
        const auto in   = od::allocate_nvfp4_term_records(arena, t, kH);
        const auto room = od::allocate_nvfp4_term_records(arena, t, kI);
        cudaGraph_t graph       = nullptr;
        cudaGraphExec_t replies = nullptr;
        cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "capture");
        for (int layer = 0; layer < kLayers; ++layer) {
            const Tensor x(static_cast<std::uint16_t*>(input.p) + static_cast<std::size_t>(kFirst[layer % 2]) * kH, DType::BF16, {kH, t});
            Tensor y(static_cast<std::uint16_t*>(output.p) + static_cast<std::size_t>(layer % 2) * t * kH, DType::BF16, {kH, t});
            od::encode_nvfp4_term_records(x, in, 0.F, stream);
            od::rounded_mlp_nvfp4_term_records(in, gate_up.weight, down.weight, room, y, join.view(), stream);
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

INFERNIX_OP_TEST(linear_nvfp4_terms_tile) {
    if (!cuda_available()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures = 0;
    try {
        failures += run_matrix(39936, 6656, 1851U);
        failures += run_matrix(6656, 19968, 1861U);
        failures += run_mlp(1871U);
    } catch (const std::exception& error) {
        std::cerr << "Muse NVFP4 term tiles: " << error.what() << '\n';
        return 1;
    }
    std::cout << (failures == 0 ? "OK" : "FAIL") << " Muse NVFP4 matrices with two 4-bit terms on the tiles of replies\n";
    return failures == 0 ? 0 : 1;
}
