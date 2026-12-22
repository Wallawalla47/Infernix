// The DFlash2 drafters' NVFP4 projections with 4-bit activations: linear_swiglu_terms at the three drafters' gate/up parents and
// attn_input_proj_terms at Muse Glimmer 1.5's Q/K/V parent.
//
// Oracle: the FP64 product of the exactly decoded weights with the columns' two terms, which this file encodes itself
// (column_terms_oracle.h), and for gate/up the FP64 SwiGLU of it. The products of the first term alone and of the unquantized
// activations must miss the criterion. A column's bits are the same at every width, wherever the call begins.
#include "ops/linear/column_terms_oracle.h"
#include "ops/linear/linear_test_common.h"
#include "ops/op_family.h"
#include "ops/op_tester.h"
#include "ops/quantized_weight.h"

#include "core/arena.h"
#include "core/device.h"
#include "infernix/ops/attn_input_proj.h"
#include "infernix/ops/linear_swiglu.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace infernix;
using namespace infernix::test;
using namespace infernix::test::linear;

constexpr ReductionCriterion kCriterion{1.0 / 256.0, 1.0 / 256.0, 2.0 / 256.0};
constexpr int kWidest = 143; // past one tensor-map tile, with a ragged last one

// Normal values whose groups span ten binades, the columns of three magnitudes.
std::vector<std::uint16_t> activations(std::int32_t k, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    std::uniform_int_distribution<int> binade(-7, 2);
    std::vector<std::uint16_t> x(static_cast<std::size_t>(k) * kWidest);
    for (std::size_t g = 0; g < x.size(); g += 16) {
        const auto column = g / static_cast<std::size_t>(k);
        const float gain  = std::ldexp(1.0F, binade(rng) + (column % 7 == 3 ? -9 : column % 7 == 5 ? 2 : 0));
        for (std::size_t j = 0; j < 16; ++j) { x[g + j] = f32_to_bf16(normal(rng) * gain); }
    }
    return x;
}

// One call over columns [first, first + columns) of the input: its [outputs, columns] BF16 values.
using Call = std::function<std::vector<std::uint16_t>(const Weight&, const DeviceBuffer& input, int first, int columns)>;

// `value` of an output from the projection p at its rows, and which rows those are.
struct Readout {
    std::function<std::vector<std::int32_t>(std::int32_t output)> rows;
    std::function<double(const double* p)> value;
};

int check(const std::string& label, std::int32_t n, std::int32_t k, std::int32_t outputs, std::uint32_t seed, const Call& call, const Readout& read) {
    quantized_weight::PatternedWeightOptions options;
    options.weight_scale_divisor = 1.0F; // projections of up to a few units, the SwiGLU's bend
    options.input_scale_divisor  = 1.0F;
    const auto host = quantized_weight::make_patterned_weight(QType::NVFP4, n, k, seed, options);
    DeviceBuffer payload(host.payload.size());
    payload.copy_from_host(host.payload.data(), payload.bytes);
    const Weight weight = host.device_weight(payload.p);
    const auto bits     = activations(k, seed + 1);
    DeviceBuffer input(bits.size() * sizeof(bits[0]));
    input.copy_from_host(bits.data(), input.bytes);
    const auto widest = call(weight, input, 0, kWidest);

    std::vector<std::int32_t> sampled, rows;
    for (int i = 0; i < 40; ++i) { sampled.push_back(static_cast<std::int32_t>((outputs - 1LL) * i / 39)); }
    for (const int r : {1, 31, 32, 63, 64, 127, 128}) { sampled.insert(sampled.end(), {r, outputs - 1 - r}); }
    for (const std::int32_t output : sampled) {
        for (const std::int32_t row : read.rows(output)) { rows.push_back(row); }
    }
    const auto per     = rows.size() / sampled.size();
    const auto decoded = quantized_weight::materialize_rows_fp32(host, rows);
    const auto m       = static_cast<std::int32_t>(rows.size());
    std::vector<float> plain(static_cast<std::size_t>(k) * kWidest), first(plain.size()), second(plain.size());
    for (std::size_t i = 0; i < plain.size(); ++i) { plain[i] = bf16_to_f32(bits[i]); }
    for (int c = 0; c < kWidest; ++c) {
        const auto at = static_cast<std::size_t>(c) * k;
        represented_terms(&plain[at], k, &first[at], &second[at]);
    }
    std::vector<double> whole(static_cast<std::size_t>(m) * kWidest), one(whole.size()), both(whole.size());
    cpu_linear_gemm_fp64(decoded.data(), plain.data(), whole.data(), m, k, kWidest);
    cpu_linear_gemm_fp64(decoded.data(), first.data(), one.data(), m, k, kWidest);
    cpu_linear_gemm_fp64(decoded.data(), second.data(), both.data(), m, k, kWidest);
    for (std::size_t i = 0; i < both.size(); ++i) { both[i] += one[i]; }

    int failures = 0;
    for (const int kind : {0, 3, 5}) { // one magnitude a comparison, or the largest alone would decide it
        std::vector<double> got, want, term, unquantized;
        for (int c = 0; c < kWidest; ++c) {
            if (kind == 0 ? c % 7 == 3 || c % 7 == 5 : c % 7 != kind) { continue; }
            for (std::size_t s = 0; s < sampled.size(); ++s) {
                const std::size_t at = static_cast<std::size_t>(c) * m + s * per;
                got.push_back(bf16_to_f32(widest[static_cast<std::size_t>(c) * outputs + sampled[s]]));
                want.push_back(read.value(&both[at]));
                term.push_back(read.value(&one[at]));
                unquantized.push_back(read.value(&whole[at]));
            }
        }
        // Each output in units of its largest value, or the few whose products add up would decide alone.
        for (std::size_t s = 0; s < sampled.size(); ++s) {
            double top = 0;
            for (std::size_t i = s; i < want.size(); i += sampled.size()) { top = std::max(top, std::abs(want[i])); }
            for (std::size_t i = s; top > 0 && i < want.size(); i += sampled.size()) { got[i] /= top, want[i] /= top, term[i] /= top, unquantized[i] /= top; }
        }
        const std::string name = label + " columns " + std::to_string(kind);
        failures += verify_reduction(name, got, want, kCriterion);
        const auto size = static_cast<std::int64_t>(want.size());
        for (const auto* other : {&term, &unquantized}) {
            const auto stats = compute_reduction_stats(other->data(), want.data(), size);
            std::cout << name << (other == &term ? ": one term" : ": the unquantized activations") << " are " << stats.relative_l2 << " from two terms\n";
            if (reduction_passes(stats, size, kCriterion)) {
                std::cerr << "FAIL: " << name << ": the criterion cannot tell two terms from that\n";
                ++failures;
            }
        }
    }
    for (const int t : {1, 2, 7, 8, 15, 16, 17, 24, 32, 33, 48, 56, 64, 65, 96, 112, 128, 129}) {
        const int begin  = std::min(5, kWidest - t);
        const auto other = call(weight, input, begin, t);
        int differing    = 0;
        for (int c = 0; c < t; ++c) {
            differing += std::memcmp(other.data() + static_cast<std::size_t>(c) * outputs, widest.data() + static_cast<std::size_t>(begin + c) * outputs,
                                     static_cast<std::size_t>(outputs) * sizeof(other[0])) != 0;
        }
        if (differing != 0) {
            std::cerr << "FAIL: " << label << " T=" << t << ": " << differing << " columns depend on the call's width\n";
            ++failures;
        }
    }
    return failures;
}

std::vector<std::uint16_t> read_back(const DeviceBuffer& from, std::size_t values) {
    cuda_check(cudaDeviceSynchronize(), "projection");
    std::vector<std::uint16_t> out(values);
    cuda_check(cudaMemcpy(out.data(), from.p, values * sizeof(out[0]), cudaMemcpyDeviceToHost), "read");
    return out;
}

int run_gate_up(std::int32_t n, std::int32_t k, std::uint32_t seed) {
    const std::int32_t m = n / 2;
    DeviceBuffer output(static_cast<std::size_t>(m) * kWidest * 2);
    const Call call = [&](const Weight& w, const DeviceBuffer& input, int first, int columns) {
        // The workspace the Op asks for, and no more.
        DeviceArena arena(ops::linear_swiglu_terms_workspace_bytes(k, columns));
        const Tensor x(static_cast<std::uint16_t*>(input.p) + static_cast<std::size_t>(first) * k, DType::BF16, {k, columns});
        Tensor y(output.p, DType::BF16, {m, columns});
        cuda_check(cudaMemset(output.p, 0xff, output.bytes), "poison");
        ops::linear_swiglu_terms(x, w, y, arena, nullptr);
        return read_back(output, static_cast<std::size_t>(m) * columns);
    };
    const Readout swiglu{[m](std::int32_t i) { return std::vector<std::int32_t>{i, m + i}; },
                         [](const double* p) { return p[0] / (1.0 + std::exp(-p[0])) * p[1]; }};
    return check("gate/up terms [" + std::to_string(n) + "," + std::to_string(k) + "]", n, k, m, seed, call, swiglu);
}

int run_attention_input(std::uint32_t seed) {
    constexpr std::int32_t n = 6144, k = 6656;
    const std::array<std::int32_t, 3> parts{4096, 1024, 1024};
    std::array<DeviceBuffer, 3> output{DeviceBuffer(static_cast<std::size_t>(parts[0]) * kWidest * 2), DeviceBuffer(static_cast<std::size_t>(parts[1]) * kWidest * 2),
                                       DeviceBuffer(static_cast<std::size_t>(parts[2]) * kWidest * 2)};
    const Call call = [&](const Weight& w, const DeviceBuffer& input, int first, int columns) {
        DeviceArena arena(ops::attn_input_proj_terms_workspace_bytes(k, columns));
        const Tensor x(static_cast<std::uint16_t*>(input.p) + static_cast<std::size_t>(first) * k, DType::BF16, {k, columns});
        Tensor q(output[0].p, DType::BF16, {parts[0], columns}), key(output[1].p, DType::BF16, {parts[1], columns}), value(output[2].p, DType::BF16, {parts[2], columns});
        for (const DeviceBuffer& b : output) { cuda_check(cudaMemset(b.p, 0xff, b.bytes), "poison"); }
        ops::attn_input_proj_terms(x, w, q, key, value, arena, nullptr);
        std::vector<std::uint16_t> joined(static_cast<std::size_t>(n) * columns);
        std::size_t row = 0;
        for (std::size_t p = 0; p < parts.size(); ++p) {
            const auto part = read_back(output[p], static_cast<std::size_t>(parts[p]) * columns);
            for (int c = 0; c < columns; ++c) {
                std::copy_n(part.begin() + static_cast<std::ptrdiff_t>(c) * parts[p], parts[p], joined.begin() + static_cast<std::ptrdiff_t>(c) * n + static_cast<std::ptrdiff_t>(row));
            }
            row += static_cast<std::size_t>(parts[p]);
        }
        return joined;
    };
    const Readout plain{[](std::int32_t i) { return std::vector<std::int32_t>{i}; }, [](const double* p) { return p[0]; }};
    return check("Q/K/V terms [6144,6656]", n, k, n, seed, call, plain);
}

} // namespace

INFERNIX_OP_TEST(linear_nvfp4_drafter_terms) {
    if (!cuda_available()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures = 0;
    try {
        failures += run_gate_up(39936, 6656, 2201U);
        failures += run_gate_up(34816, 5120, 2211U);
        failures += run_gate_up(13824, 2304, 2221U);
        failures += run_attention_input(2241U);
    } catch (const std::exception& error) {
        std::cerr << "NVFP4 drafter terms: " << error.what() << '\n';
        return 1;
    }
    std::cout << (failures == 0 ? "OK" : "FAIL") << " NVFP4 drafter projections in two terms\n";
    return failures == 0 ? 0 : 1;
}
