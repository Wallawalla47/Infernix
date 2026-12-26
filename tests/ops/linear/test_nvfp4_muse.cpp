// Muse Glimmer 1.5 30B's NVFP4 problems through ops::linear, in ModelOpt's multiplier form:
//
//   - the attention input parent [8704,6656] and output [6656,4096], 16-bit activations, against the FP64 product of
//     the exactly decoded dense weights at widths selecting each route;
//   - the statically calibrated MLP gate/up [39936,6656] and down [6656,19968] against an FP64 product whose
//     activations this file encodes itself (E4M3 group scale amax / (6 s), E2M1 codes, both nearest-even). The
//     quantizer is represented arithmetic here, so the routes meet the 16-bit criterion against it, and the product of
//     the unquantized activations must not;
//   - each MLP column's bits are the same at every width, and the attention problems' under A16ColumnInvariant;
//   - the attention problems under AllowA4Residual (two 4-bit terms of column-scaled activations), against the FP64 product
//     of the terms this file encodes itself, at the criterion above, which the first term alone and the unquantized
//     activations must both miss; with every column's bits the same at every width and in any company; the drafter's MLP
//     problems the same way;
//   - the calibrated MLP problems in two terms the same way, all four of the target's problems in three, whose criterion two terms
//     miss and the unquantized activations meet, and the fused MLP of either count against its projections;
//   - the calibrated MLP problems refuse a policy that does not admit 4-bit activations, and the DFlash2 drafter's
//     uncalibrated matrices of those shapes, with its feature projection [6656,33280], run 16-bit ones.
#include "ops/linear/column_terms_oracle.h"
#include "ops/linear/linear_test_common.h"
#include "ops/op_family.h"
#include "ops/op_tester.h"
#include "ops/quantized_weight.h"

#include "core/arena.h"
#include "core/device.h"
#include "infernix/ops/linear_swiglu.h"
#include "ops/linear/nvfp4/nvfp4_column_terms.h"
#include "ops/linear/nvfp4/nvfp4_static_a4.h"
#include "ops/linear_swiglu/nvfp4/nvfp4_rounded_mlp_fused.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace infernix;
using namespace infernix::test;
using namespace infernix::test::linear;

constexpr ReductionCriterion kRepresented{1.0 / 256.0, 1.0 / 256.0, 2.0 / 256.0};

// Normal values whose groups span twelve binades, so group scales, and saturated and flushed groups, all occur.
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

struct Problem {
    quantized_weight::PackedWeight host;
    DeviceBuffer payload;
    Weight weight;

    Problem(std::int32_t n, std::int32_t k, std::uint32_t seed, WeightGenerator make = make_nvfp4_mul_weight)
        : host(make(n, k, seed)), payload(host.payload.size()) {
        payload.copy_from_host(host.payload.data(), payload.bytes);
        weight = host.device_weight(payload.p);
    }
};

std::vector<std::uint16_t> run(const Weight& w, const DeviceBuffer& input, DeviceBuffer& output, DeviceArena& arena,
                               ops::LinearPolicy policy, int first, int columns) {
    const Tensor x(static_cast<std::uint16_t*>(input.p) + static_cast<std::size_t>(first) * w.k, DType::BF16,
                   {w.k, columns});
    Tensor y(output.p, DType::BF16, {w.n, columns});
    cuda_check(cudaMemset(output.p, 0xff, output.bytes), "poison");
    arena.reset();
    ops::linear(x, w, y, policy, arena, nullptr);
    cuda_check(cudaDeviceSynchronize(), "linear");
    std::vector<std::uint16_t> got(static_cast<std::size_t>(w.n) * columns);
    cuda_check(cudaMemcpy(got.data(), output.p, got.size() * sizeof(got[0]), cudaMemcpyDeviceToHost), "read");
    return got;
}

std::vector<std::int32_t> sampled_rows(std::int32_t n) {
    std::vector<std::int32_t> rows;
    for (int i = 0; i < 48; ++i) { rows.push_back(static_cast<std::int32_t>((n - 1LL) * i / 47)); }
    // Both halves of a 128-row scale tile's interleave, at the first and last tile.
    for (int r : {1, 31, 32, 33, 63, 64, 96, 127, 128}) { rows.insert(rows.end(), {r, n - 1 - r}); }
    std::sort(rows.begin(), rows.end());
    rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
    return rows;
}

// Calls of every listed width: each column equals, bit for bit, that column of the widest call.
int check_widths(const std::string& label, const Weight& w, const DeviceBuffer& input, DeviceBuffer& output,
                 DeviceArena& arena, ops::LinearPolicy policy, const std::vector<int>& widths,
                 const std::vector<std::uint16_t>& widest) {
    int failures = 0;
    for (const int t : widths) {
        // The call's first column sits off column zero, so a tile-position dependence shows as well.
        const int first = t < 64 ? 5 : 0;
        const auto got  = run(w, input, output, arena, policy, first, t);
        int differing   = 0;
        for (int c = 0; c < t; ++c) {
            differing += std::memcmp(got.data() + static_cast<std::size_t>(c) * w.n,
                                     widest.data() + static_cast<std::size_t>(first + c) * w.n,
                                     static_cast<std::size_t>(w.n) * sizeof(got[0])) != 0;
        }
        if (differing) {
            std::cerr << "FAIL: " << label << " T=" << t << ": " << differing << " columns depend on the call's width\n";
            ++failures;
        }
    }
    return failures;
}

int run_static_a4(std::int32_t n, std::int32_t k, std::uint32_t seed) {
    constexpr int kWidest = 1040; // past the tensor-map routes' first width, with a ragged last tile
    Problem p(n, k, seed);
    const auto bits = activations(k, kWidest, seed + 1);
    DeviceBuffer input(bits.size() * sizeof(bits[0])), output(static_cast<std::size_t>(n) * kWidest * 2);
    input.copy_from_host(bits.data(), input.bytes);
    DeviceArena arena(ops::linear_workspace_capacity_bytes(QType::NVFP4, n, k, ops::LinearPolicy::AllowA4, 1, kWidest));
    const std::string label = "muse static W4A4 [" + std::to_string(n) + "," + std::to_string(k) + "]";

    int failures = 0;
    for (const auto policy : {ops::LinearPolicy::A16Only, ops::LinearPolicy::A16ColumnInvariant}) {
        const Tensor x(input.p, DType::BF16, {k, 1});
        Tensor y(output.p, DType::BF16, {n, 1});
        arena.reset();
        bool refused = false;
        try {
            ops::linear(x, p.weight, y, policy, arena, nullptr);
        } catch (const std::invalid_argument&) { refused = true; }
        if (!refused) {
            std::cerr << "FAIL: " << label << " ran without its static activation quantizer\n";
            ++failures;
        }
    }

    const auto widest = run(p.weight, input, output, arena, ops::LinearPolicy::AllowA4, 0, kWidest);
    const auto rows   = sampled_rows(n);
    const auto weight = quantized_weight::materialize_rows_fp32(p.host, rows);
    constexpr int kOracle = 96;
    std::vector<float> plain(static_cast<std::size_t>(k) * kOracle), represented(plain.size());
    for (int c = 0; c < kOracle; ++c) {
        const std::size_t column = static_cast<std::size_t>(c) * (kWidest - 1) / (kOracle - 1) * k;
        for (int i = 0; i < k; ++i) { plain[static_cast<std::size_t>(c) * k + i] = bf16_to_f32(bits[column + i]); }
    }
    for (std::size_t g = 0; g < plain.size(); g += 16) {
        represented_group(&plain[g], kNvfp4MulInputScale, &represented[g]);
    }
    const auto m = static_cast<std::int32_t>(rows.size());
    std::vector<double> want(static_cast<std::size_t>(m) * kOracle), unquantized(want.size()), got(want.size());
    cpu_linear_gemm_fp64(weight.data(), represented.data(), want.data(), m, k, kOracle);
    cpu_linear_gemm_fp64(weight.data(), plain.data(), unquantized.data(), m, k, kOracle);
    for (int c = 0; c < kOracle; ++c) {
        const std::size_t column = static_cast<std::size_t>(c) * (kWidest - 1) / (kOracle - 1) * n;
        for (int r = 0; r < m; ++r) { got[static_cast<std::size_t>(c) * m + r] = bf16_to_f32(widest[column + rows[r]]); }
    }
    failures += verify_reduction(label + " T=" + std::to_string(kWidest), got, want, kRepresented);
    const auto mutant = compute_reduction_stats(got.data(), unquantized.data(), static_cast<std::int64_t>(got.size()));
    if (reduction_passes(mutant, static_cast<std::int64_t>(got.size()), kRepresented)) {
        std::cerr << "FAIL: " << label << ": the oracle cannot tell W4A4 from W4A16\n";
        ++failures;
    }
    // One oracle-checked call plus bit equality qualifies every narrower route.
    return failures + check_widths(label, p.weight, input, output, arena, ops::LinearPolicy::AllowA4,
                                   {1, 2, 3, 5, 8, 9, 16, 17, 32, 33, 64, 65, 128, 129, 192, 193, 255, 256, 257, 384,
                                    385, 512, 513, 1023, 1024, 1025}, widest);
}

int run_attention(std::int32_t n, std::int32_t k, std::uint32_t seed) {
    std::vector<Invocation> calls;
    for (int t : {1, 2, 3, 8, 9, 16, 17, 24, 25, 32, 33, 48, 64, 65, 128, 129, 300, 1025}) {
        calls.push_back({t, CallForm::Policy, ops::LinearPolicy::A16Only});
    }
    for (int t : {1, 8, 16, 32, 64, 65}) { calls.push_back({t, CallForm::Policy, ops::LinearPolicy::A16ColumnInvariant}); }
    int failures = 0;
    for (const auto pattern : {ActivationPattern::Dense, ActivationPattern::Cancellation, ActivationPattern::KTail}) {
        failures += run_shape("muse attention A16", ActivationCompute::A16, make_nvfp4_mul_weight,
                              {n, k, seed, Comparison::Sampled, true, calls, pattern});
    }
    constexpr int kWidest = 130;
    Problem p(n, k, seed + 3);
    const auto bits = activations(k, kWidest, seed + 4);
    DeviceBuffer input(bits.size() * sizeof(bits[0])), output(static_cast<std::size_t>(n) * kWidest * 2);
    input.copy_from_host(bits.data(), input.bytes);
    DeviceArena arena(256);
    const auto policy = ops::LinearPolicy::A16ColumnInvariant;
    const auto widest = run(p.weight, input, output, arena, policy, 0, kWidest);
    return failures + check_widths("muse attention [" + std::to_string(n) + "," + std::to_string(k) + "] invariant",
                                   p.weight, input, output, arena, policy, {1, 2, 5, 8, 9, 16, 17, 24, 32, 33, 48, 64, 65, 96, 128},
                                   widest);
}

int run_terms(std::int32_t n, std::int32_t k, std::uint32_t seed, WeightGenerator make = make_nvfp4_mul_weight,
              const std::vector<int>& widths = {1, 2, 5, 8, 9, 15, 16, 17, 24, 32, 33, 48, 64, 65, 96, 128, 129, 192, 193, 256, 257, 512, 1023, 1024, 1025}) {
    const int kWidest = widths.back() + 15;
    const auto policy = ops::LinearPolicy::AllowA4Residual;
    Problem p(n, k, seed, make);
    auto bits = activations(k, kWidest, seed + 1);
    // Columns of very different sizes: their scale is their own. One is zero, one holds a lone large value.
    for (int c = 0; c < kWidest; ++c) {
        const float gain = c % 7 == 3 ? 0x1p-40F : c % 7 == 5 ? 0x1p30F : 1.F;
        for (int i = 0; i < k; ++i) {
            auto& v = bits[static_cast<std::size_t>(c) * k + i];
            v       = c == 11 ? std::uint16_t{0} : f32_to_bf16(bf16_to_f32(v) * gain);
        }
    }
    bits[static_cast<std::size_t>(22) * k + 100] = f32_to_bf16(900.F);
    DeviceBuffer input(bits.size() * sizeof(bits[0])), output(static_cast<std::size_t>(n) * kWidest * 2);
    input.copy_from_host(bits.data(), input.bytes);
    DeviceArena arena(ops::linear_workspace_capacity_bytes(QType::NVFP4, n, k, policy, 1, kWidest));
    const std::string label = "muse A4 terms [" + std::to_string(n) + "," + std::to_string(k) + "]";
    const auto widest = run(p.weight, input, output, arena, policy, 0, kWidest);
    const auto rows   = sampled_rows(n);
    const auto weight = quantized_weight::materialize_rows_fp32(p.host, rows);
    const auto m      = static_cast<std::int32_t>(rows.size());
    int failures      = 0;
    // One magnitude of columns a comparison, or the largest alone would decide it.
    for (const int kind : {0, 3, 5}) {
        std::vector<int> columns;
        for (int c = 0; c < kWidest && columns.size() < 48; ++c) {
            if ((kind == 0 ? c % 7 != 3 && c % 7 != 5 : c % 7 == kind) && c != 22) { columns.push_back(c); }
        }
        const auto count = static_cast<int>(columns.size());
        std::vector<float> plain(static_cast<std::size_t>(k) * count), first(plain.size()), second(plain.size());
        for (int c = 0; c < count; ++c) {
            const auto at = static_cast<std::size_t>(c) * k;
            for (int i = 0; i < k; ++i) { plain[at + i] = bf16_to_f32(bits[static_cast<std::size_t>(columns[c]) * k + i]); }
            represented_terms(&plain[at], k, &first[at], &second[at]);
        }
        std::vector<double> whole(static_cast<std::size_t>(m) * count), one(whole.size()), want(whole.size()), got(whole.size());
        cpu_linear_gemm_fp64(weight.data(), plain.data(), whole.data(), m, k, count);
        cpu_linear_gemm_fp64(weight.data(), first.data(), one.data(), m, k, count);
        cpu_linear_gemm_fp64(weight.data(), second.data(), want.data(), m, k, count);
        for (std::size_t i = 0; i < want.size(); ++i) { want[i] += one[i]; }
        for (int c = 0; c < count; ++c) {
            for (int r = 0; r < m; ++r) {
                got[static_cast<std::size_t>(c) * m + r] = bf16_to_f32(widest[static_cast<std::size_t>(columns[c]) * n + rows[r]]);
            }
        }
        failures += verify_reduction(label + " columns " + std::to_string(kind), got, want, kRepresented);
        const auto size = static_cast<std::int64_t>(want.size());
        for (const auto* other : {&one, &whole}) {
            const auto stats = compute_reduction_stats(other->data(), want.data(), size);
            std::cout << label << " columns " << kind << (other == &one ? ": one term" : ": the unquantized activations") << " are "
                      << stats.relative_l2 << " from two terms\n";
            if (reduction_passes(stats, size, kRepresented)) {
                std::cerr << "FAIL: " << label << ": the criterion cannot tell two terms from that\n";
                ++failures;
            }
        }
    }
    // Under a scale fixed beforehand: a column's own, given as that, has its own's bits, and a coarser one still meets the
    // criterion's reach, as the scale only bounds how far below it a group keeps its precision.
    for (const int c : {0, 6}) { // of magnitude 2^3 or a little more
        const Tensor x(static_cast<std::uint16_t*>(input.p) + static_cast<std::size_t>(c) * k, DType::BF16, {k, 1});
        std::vector<std::uint16_t> column(bits.begin() + static_cast<std::ptrdiff_t>(c) * k, bits.begin() + static_cast<std::ptrdiff_t>(c + 1) * k);
        float top = 0;
        for (const std::uint16_t v : column) { top = std::max(top, std::abs(bf16_to_f32(v))); }
        const float own = std::ldexp(1.F, 10 - std::ilogb(top));
        for (const float scale : {own, own / 64.F}) {
            Tensor y(output.p, DType::BF16, {n, 1});
            arena.reset();
            const auto planes = ops::detail::allocate_nvfp4_column_terms(arena, 1, k);
            const bool tiled  = ops::detail::nvfp4_column_terms_row_major(p.weight) < 1;
            ops::detail::encode_nvfp4_column_terms(x, planes, tiled ? ops::detail::kNvfp4ColumnTermsTiled : ops::detail::Nvfp4ScaleLayout::RowMajor, scale, nullptr);
            ops::detail::linear_nvfp4_column_terms(planes, p.weight, y, nullptr);
            cuda_check(cudaDeviceSynchronize(), "fixed scale");
            std::vector<std::uint16_t> got(static_cast<std::size_t>(n));
            cuda_check(cudaMemcpy(got.data(), output.p, got.size() * 2, cudaMemcpyDeviceToHost), "read");
            double difference = 0, size = 0;
            for (int r = 0; r < n; ++r) {
                const double a = bf16_to_f32(got[static_cast<std::size_t>(r)]), b = bf16_to_f32(widest[static_cast<std::size_t>(c) * n + static_cast<std::size_t>(r)]);
                difference += (a - b) * (a - b), size += b * b;
            }
            const double distance = std::sqrt(difference / size);
            std::cout << label << " column " << c << " under scale " << scale << ": relative L2 " << distance << " from its own scale's\n";
            if (scale == own ? distance != 0.0 : !(distance < 1.0 / 256.0)) {
                std::cerr << "FAIL: " << label << ": a scale fixed beforehand\n";
                ++failures;
            }
        }
    }
    return failures + check_widths(label, p.weight, input, output, arena, policy, widths, widest);
}

constexpr std::array kTermWidths{1, 2, 5, 15, 16, 17, 31, 32, 33, 63, 64, 65, 96, 127, 128, 129, 192, 256, 257, 511, 1024, 1025};

// Columns `first` on of `input` as `terms` terms, each column under its own scale (`scale` 0) or a fixed one, times w.
std::vector<std::uint16_t> run_encoded(const Weight& w, const DeviceBuffer& input, DeviceBuffer& output, DeviceArena& arena, int terms, float scale, int first, int columns, bool reciprocal = false) {
    namespace od = ops::detail;
    const Tensor x(static_cast<std::uint16_t*>(input.p) + static_cast<std::size_t>(first) * w.k, DType::BF16, {w.k, columns});
    Tensor y(output.p, DType::BF16, {w.n, columns});
    cuda_check(cudaMemset(output.p, 0xff, output.bytes), "poison");
    arena.reset();
    const auto planes = od::allocate_nvfp4_column_terms(arena, columns, w.k, terms);
    cuda_check(cudaMemset(planes.codes, 0xff, static_cast<std::size_t>(planes.code_plane) * terms), "poison"); // a padded tile's rest must not matter
    od::encode_nvfp4_column_terms(x, planes, columns > od::nvfp4_column_terms_row_major(w) ? od::kNvfp4ColumnTermsTiled : od::Nvfp4ScaleLayout::RowMajor, scale, nullptr, reciprocal);
    od::linear_nvfp4_column_terms(planes, w, y, nullptr);
    cuda_check(cudaDeviceSynchronize(), "terms");
    std::vector<std::uint16_t> got(static_cast<std::size_t>(w.n) * columns);
    cuda_check(cudaMemcpy(got.data(), output.p, got.size() * 2, cudaMemcpyDeviceToHost), "read");
    return got;
}

// Three terms: the 16-bit class.
int run_fine_terms(std::int32_t n, std::int32_t k, std::uint32_t seed) {
    constexpr int kWidest = 1040, kThree = ops::detail::kNvfp4FineTerms;
    Problem p(n, k, seed);
    const auto bits = activations(k, kWidest, seed + 1);
    DeviceBuffer input(bits.size() * 2), output(static_cast<std::size_t>(n) * kWidest * 2);
    input.copy_from_host(bits.data(), input.bytes);
    DeviceArena arena(ops::detail::nvfp4_column_terms_bytes(kWidest, k, kThree));
    const std::string label = "muse three A4 terms [" + std::to_string(n) + "," + std::to_string(k) + "]";
    const auto widest = run_encoded(p.weight, input, output, arena, kThree, 0.F, 0, kWidest);
    const auto rows   = sampled_rows(n);
    const auto weight = quantized_weight::materialize_rows_fp32(p.host, rows);
    const auto m      = static_cast<std::int32_t>(rows.size());
    constexpr int kOracle = 48;
    std::array<std::vector<float>, 4> x; // the terms, then the unquantized column
    for (auto& v : x) { v.resize(static_cast<std::size_t>(k) * kOracle); }
    const auto column_of = [](int c) { return static_cast<std::size_t>(c) * (kWidest - 1) / (kOracle - 1); };
    for (int c = 0; c < kOracle; ++c) {
        const auto at = static_cast<std::size_t>(c) * k;
        for (int i = 0; i < k; ++i) { x[3][at + i] = bf16_to_f32(bits[column_of(c) * k + i]); }
        represented_terms<3>(&x[3][at], k, {&x[0][at], &x[1][at], &x[2][at]});
    }
    std::array<std::vector<double>, 4> y;
    std::vector<double> two(static_cast<std::size_t>(m) * kOracle), three(two.size()), got(two.size());
    for (std::size_t i = 0; i < 4; ++i) {
        y[i].resize(two.size());
        cpu_linear_gemm_fp64(weight.data(), x[i].data(), y[i].data(), m, k, kOracle);
    }
    for (std::size_t i = 0; i < two.size(); ++i) { two[i] = y[0][i] + y[1][i], three[i] = two[i] + y[2][i]; }
    for (int c = 0; c < kOracle; ++c) {
        for (int r = 0; r < m; ++r) { got[static_cast<std::size_t>(c) * m + r] = bf16_to_f32(widest[column_of(c) * n + rows[r]]); }
    }
    int failures    = verify_reduction(label, got, three, kRepresented);
    const auto size = static_cast<std::int64_t>(got.size());
    const auto less = compute_reduction_stats(two.data(), three.data(), size), whole = compute_reduction_stats(got.data(), y[3].data(), size);
    std::cout << label << ": two terms are " << less.relative_l2 << " from three, the kernel " << whole.relative_l2 << " from the unquantized activations\n";
    if (reduction_passes(less, size, kRepresented) || !reduction_passes(whole, size, kRepresented)) {
        std::cerr << "FAIL: " << label << ": not the 16-bit class, or the criterion cannot tell two terms from three\n";
        ++failures;
    }
    for (const int t : kTermWidths) {
        const int first = t < 64 ? 5 : 0;
        const auto part = run_encoded(p.weight, input, output, arena, kThree, 0.F, first, t);
        if (std::memcmp(part.data(), widest.data() + static_cast<std::size_t>(first) * n, part.size() * 2) != 0) {
            std::cerr << "FAIL: " << label << " T=" << t << ": a column depends on the call's width\n";
            ++failures;
        }
    }
    return failures;
}

// rounded_mlp_terms_nvfp4 against its projections as separate launches, the SwiGLU between them computed here, at every width.
int run_terms_mlp(int terms, std::uint32_t seed) {
    namespace od = ops::detail;
    constexpr int kH = 6656, kI = 19968, kWidest = 1040;
    Problem gate_up(2 * kI, kH, seed), down(kH, kI, seed + 1);
    const float scale = od::nvfp4_static_terms_scale(down.weight), most = 6.F * 448.F * down.weight.input_scale;
    int exponent      = 0;
    if (std::frexp(scale, &exponent) != 0.5F || !(6.F * 448.F / scale >= 4.F * most) || !(6.F * 448.F / scale <= 8.F * most)) {
        std::cerr << "FAIL: the product's scale\n";
        return 1;
    }
    const auto bits = activations(kH, kWidest, seed + 2);
    DeviceBuffer input(bits.size() * 2), wide(std::size_t{2} * kI * kWidest * 2), product(std::size_t{kI} * kWidest * 2), output(std::size_t{kH} * kWidest * 2);
    input.copy_from_host(bits.data(), input.bytes);
    DeviceArena arena(od::nvfp4_column_terms_bytes(kWidest, kH, terms) + od::nvfp4_column_terms_bytes(kWidest, kI, terms) + 1024);
    const auto packed = run_encoded(gate_up.weight, input, wide, arena, terms, 0.F, 0, kWidest);
    const auto round  = [](float v) { return bf16_to_f32(f32_to_bf16(v)); };
    std::vector<std::uint16_t> activated(std::size_t{kI} * kWidest);
    for (std::size_t t = 0; t < kWidest; ++t) {
        for (std::size_t i = 0; i < kI; ++i) {
            const float gate = bf16_to_f32(packed[t * 2 * kI + i]), up = bf16_to_f32(packed[t * 2 * kI + kI + i]);
            activated[t * kI + i] = f32_to_bf16(round(gate / (1.F + std::exp(-gate))) * up);
        }
    }
    product.copy_from_host(activated.data(), product.bytes);
    const auto want = run_encoded(down.weight, product, output, arena, terms, scale, 0, kWidest, true);
    std::vector<std::uint16_t> widest;
    int failures = 0;
    for (int i = static_cast<int>(kTermWidths.size()); i >= 0; --i) { // the widest first
        const int t = i == static_cast<int>(kTermWidths.size()) ? kWidest : kTermWidths[static_cast<std::size_t>(i)];
        const Tensor x(input.p, DType::BF16, {kH, t});
        Tensor y(output.p, DType::BF16, {kH, t});
        cuda_check(cudaMemset(output.p, 0xff, output.bytes), "poison");
        arena.reset();
        const auto in = od::allocate_nvfp4_column_terms(arena, t, kH, terms), room = od::allocate_nvfp4_column_terms(arena, t, kI, terms);
        cuda_check(cudaMemset(room.codes, 0xff, static_cast<std::size_t>(room.code_plane) * terms), "poison");
        od::encode_nvfp4_column_terms(x, in, t > od::kRoundedMlpTermsRowMajor ? od::kNvfp4ColumnTermsTiled : od::Nvfp4ScaleLayout::RowMajor, 0.F, nullptr);
        od::rounded_mlp_terms_nvfp4(in, gate_up.weight, down.weight, room, y, nullptr);
        cuda_check(cudaDeviceSynchronize(), "fused MLP in terms");
        std::vector<std::uint16_t> got(std::size_t{kH} * t);
        cuda_check(cudaMemcpy(got.data(), output.p, got.size() * 2, cudaMemcpyDeviceToHost), "read");
        if (widest.empty()) {
            widest = got;
            double difference = 0, size = 0;
            for (std::size_t v = 0; v < got.size(); ++v) {
                const double a = bf16_to_f32(got[v]), b = bf16_to_f32(want[v]);
                difference += (a - b) * (a - b), size += b * b;
            }
            const double distance = std::sqrt(difference / size);
            std::cout << "muse fused MLP in " << terms << " terms: relative L2 " << distance << " from its projections\n";
            if (!(distance < 1.0e-3)) {
                std::cerr << "FAIL: the fused MLP in terms differs from its projections\n";
                ++failures;
            }
        } else if (!std::equal(got.begin(), got.end(), widest.begin())) {
            std::cerr << "FAIL: the fused MLP's bits in " << terms << " terms at T=" << t << " depend on the call's width\n";
            ++failures;
        }
    }
    return failures;
}

// rounded_mlp_fused_nvfp4 against the two projections as separate calls, with the SwiGLU between them computed here. The host's
// exponential may round a value differently, so the comparison has a bound; the model's real test compares bits.
int run_fused_mlp(std::uint32_t seed) {
    constexpr int kH = 6656, kI = 19968, kWidest = 1160; // both of the down projection's tiles, ragged
    Problem gate_up(2 * kI, kH, seed), down(kH, kI, seed + 1);
    const auto bits = activations(kH, kWidest, seed + 2);
    DeviceBuffer input(bits.size() * sizeof(bits[0])), wide(std::size_t{2} * kI * kWidest * 2), product(std::size_t{kI} * kWidest * 2),
        output(std::size_t{kH} * kWidest * 2);
    input.copy_from_host(bits.data(), input.bytes);
    DeviceArena arena(std::max(ops::rounded_mlp_fused_nvfp4_workspace_bytes(kWidest),
                               std::max(ops::linear_workspace_capacity_bytes(QType::NVFP4, 2 * kI, kH, ops::LinearPolicy::AllowA4, 1, kWidest),
                                        ops::linear_workspace_capacity_bytes(QType::NVFP4, kH, kI, ops::LinearPolicy::AllowA4, 1, kWidest))));
    const auto packed = run(gate_up.weight, input, wide, arena, ops::LinearPolicy::AllowA4, 0, kWidest);
    const auto round  = [](float v) { return bf16_to_f32(f32_to_bf16(v)); };
    std::vector<std::uint16_t> activated(std::size_t{kI} * kWidest);
    for (std::size_t t = 0; t < kWidest; ++t) {
        for (std::size_t i = 0; i < kI; ++i) {
            const float gate = bf16_to_f32(packed[t * 2 * kI + i]), up = bf16_to_f32(packed[t * 2 * kI + kI + i]);
            activated[t * kI + i] = f32_to_bf16(round(gate / (1.F + std::exp(-gate))) * up);
        }
    }
    product.copy_from_host(activated.data(), product.bytes);
    const auto want = run(down.weight, product, output, arena, ops::LinearPolicy::AllowA4, 0, kWidest);
    int failures    = 0;
    std::vector<std::pair<int, std::vector<std::uint16_t>>> narrow;
    for (const int t : {1, 2, 15, 16, 17, 32, 33, 64, 65, 100, 128, 129, 192, 193, 255, 256, 300, 1024, 1152, 1153, kWidest}) {
        const Tensor x(input.p, DType::BF16, {kH, t});
        Tensor y(output.p, DType::BF16, {kH, t});
        cuda_check(cudaMemset(output.p, 0xff, output.bytes), "poison");
        arena.reset();
        if (t % 2 == 0 && t <= ops::detail::kRoundedMlpEncodedTokens) { // an input encoded beforehand
            const auto codes = ops::detail::allocate_nvfp4_a4_workspace(arena, t, kH);
            ops::detail::launch_nvfp4_a4_quantize(x, gate_up.weight, codes, ops::detail::Nvfp4ScaleLayout::RowMajor, nullptr, true);
            ops::detail::rounded_mlp_fused_nvfp4_encoded(codes, gate_up.weight, down.weight, y, arena, nullptr);
        } else {
            ops::rounded_mlp_fused_nvfp4(x, gate_up.weight, down.weight, y, arena, nullptr);
        }
        cuda_check(cudaDeviceSynchronize(), "fused MLP");
        std::vector<std::uint16_t> got(std::size_t{kH} * t);
        cuda_check(cudaMemcpy(got.data(), output.p, got.size() * 2, cudaMemcpyDeviceToHost), "read");
        double difference = 0, size = 0;
        std::size_t differing = 0;
        for (std::size_t i = 0; i < got.size(); ++i) {
            const double a = bf16_to_f32(got[i]), b = bf16_to_f32(want[i]);
            difference += (a - b) * (a - b), size += b * b, differing += got[i] != want[i];
        }
        if (t < 256) { // every width has the bits of the widest one, whose tile the product's comparison above covers
            narrow.emplace_back(t, got);
        } else if (t == 256) {
            for (const auto& [width, bits] : narrow) {
                if (!std::equal(bits.begin(), bits.end(), got.begin())) {
                    std::cerr << "FAIL: the fused MLP's bits at T=" << width << " depend on the call's width\n";
                    ++failures;
                }
            }
        }
        const double distance = std::sqrt(difference / size);
        std::cout << "muse fused MLP T=" << t << ": " << differing << " of " << got.size() << " outputs differ, relative L2 " << distance << '\n';
        if (!(distance < 1.0e-3)) {
            std::cerr << "FAIL: the fused MLP differs from its projections\n";
            ++failures;
        }
    }
    return failures;
}

quantized_weight::PackedWeight make_uncalibrated(std::int32_t n, std::int32_t k, std::uint32_t seed) {
    quantized_weight::PatternedWeightOptions options;
    options.weight_scale_divisor = 0.125F;
    options.input_scale_divisor  = 1.0F;
    return quantized_weight::make_patterned_weight(QType::NVFP4, n, k, seed, options);
}

int run_drafter(std::int32_t n, std::int32_t k, std::uint32_t seed, int widest) {
    std::vector<Invocation> calls;
    for (int t : {1, 2, 3, 8, 9, 15, 16, 17, 32, 33, 48, 64, 65, 112, 128, 129, 300, 1025}) {
        if (t <= widest) { calls.push_back({t, CallForm::Policy, ops::LinearPolicy::A16Only}); }
    }
    if (n == 8960) { // three 4-bit terms from 129 columns: 16 bits' precision, so their criterion
        for (int t : {128, 129, 255, 256, 257, 1000, 1024, 1025}) { calls.push_back({t, CallForm::Policy, ops::LinearPolicy::AllowA4Residual}); }
    }
    int failures = 0;
    for (const auto pattern : {ActivationPattern::Dense, ActivationPattern::KTail}) {
        failures += run_shape("muse drafter A16", ActivationCompute::A16, make_uncalibrated,
                              {n, k, seed, Comparison::Sampled, true, calls, pattern});
    }
    return failures;
}

} // namespace

INFERNIX_OP_TEST(linear_nvfp4_muse) {
    if (!cuda_available()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures = 0;
    try {
        failures += run_fused_mlp(1601U);
        failures += run_attention(8704, 6656, 1501U);
        failures += run_attention(6656, 4096, 1511U);
        failures += run_terms(8704, 6656, 1581U);
        failures += run_terms(6656, 4096, 1591U);
        failures += run_terms(6656, 33280, 1611U);
        for (const int terms : {2, 3}) { failures += run_terms_mlp(terms, 1700U + static_cast<std::uint32_t>(terms)); }
        failures += run_terms(39936, 6656, 1711U);
        failures += run_terms(6656, 19968, 1721U);
        failures += run_fine_terms(39936, 6656, 1731U);
        failures += run_fine_terms(6656, 19968, 1741U);
        failures += run_fine_terms(8704, 6656, 1751U);
        failures += run_fine_terms(6656, 4096, 1761U);
        // The drafter's MLP in its blocks of several lanes.
        const std::vector<int> blocks{16, 33, 48, 64, 65, 112, 128};
        failures += run_terms(39936, 6656, 1621U, make_uncalibrated, blocks);
        failures += run_terms(6656, 19968, 1631U, make_uncalibrated, blocks);
        failures += run_static_a4(39936, 6656, 1521U);
        failures += run_static_a4(6656, 19968, 1531U);
        failures += run_drafter(39936, 6656, 1541U, 129);
        failures += run_drafter(6656, 19968, 1551U, 129);
        failures += run_drafter(6656, 33280, 1561U, 1025);
        failures += run_drafter(8960, 1536, 1571U, 1025); // the vision tower's
    } catch (const std::exception& error) {
        std::cerr << "Muse NVFP4 Linear: " << error.what() << '\n';
        return 1;
    }
    std::cout << (failures == 0 ? "OK" : "FAIL") << " Muse NVFP4 linear problems\n";
    return failures == 0 ? 0 : 1;
}
