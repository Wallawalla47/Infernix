// ops::dspine2_linear: the DSpine2 drafter's projections finished in their own launch, at every fused shape and route
// width (one to eight lanes). Each is compared with a naive FP64 evaluation of its formula from the decoded weight and
// the represented inputs, and bit for bit with ops::linear followed by the elementwise Op it replaces. The one schedule that
// adds in another order than ops::linear's ([4096, 6144] at one column) may differ where a projected value lies next to a tie of
// its BF16 rounding, and nowhere else.
#include "infernix/ops/dspine2.h"
#include "infernix/ops/linear.h"

#include "core/arena.h"
#include "ops/linear/linear_test_common.h"
#include "ops/op_family.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

namespace {

using namespace infernix;
using namespace infernix::test;
using namespace infernix::test::linear;
using Kind = ops::DSpine2Finish::Kind;

// A BF16 rounding of the projection, then one or two of the finished value.
constexpr ReductionCriterion kCriterion{6.0e-3, 0.0, 1.0 / 64.0};

double bfr(double x) { return static_cast<double>(bf16_to_f32(f32_to_bf16(static_cast<float>(x)))); }
double silu(double x) { return x / (1.0 + std::exp(-x)); }

struct Case {
    const char* name;
    WeightGenerator generator;
    std::int32_t n, k;
    Kind kind;
    std::int32_t groups;
    std::vector<std::int32_t> columns;
};

std::vector<float> values(std::size_t count, std::uint32_t seed, float scale) {
    std::vector<float> v(count);
    fill_uniform(v, seed, -scale, scale);
    round_to_bf16(v);
    return v;
}

int run(const Case& c, std::uint32_t seed) {
    const auto packed = c.generator(c.n, c.k, seed);
    DeviceBuffer payload = to_device(packed.payload);
    const Weight w       = packed.device_weight(payload.p);
    const std::int32_t most = *std::max_element(c.columns.begin(), c.columns.end());
    std::vector<std::int32_t> every(static_cast<std::size_t>(c.n));
    std::iota(every.begin(), every.end(), 0);
    const std::vector<float> decoded = quantized_weight::materialize_rows_fp32(packed, every);
    // Activations that put the projection's values at a few units, where the SiLU and the gate bend.
    double mean = 0.0;
    for (std::size_t i = 0; i < static_cast<std::size_t>(c.k); ++i) mean += std::pow(decoded[i], 2);
    const auto scale = static_cast<float>(3.0 / std::sqrt(std::max(mean, 1e-30)));
    const std::vector<float> x = values(static_cast<std::size_t>(c.k) * most, seed + 1, scale);
    std::vector<double> product(static_cast<std::size_t>(c.n) * most);
    cpu_linear_gemm_fp64(decoded.data(), x.data(), product.data(), c.n, c.k, most);
    const bool paired       = c.kind == Kind::SwiGlu;
    const std::int32_t rows = paired ? c.n / 2 : c.n;
    const std::vector<float> addend  = values(static_cast<std::size_t>(rows) * most, seed + 2, 2.0F);
    const std::vector<float> initial = values(static_cast<std::size_t>(rows) * most, seed + 3, 2.0F);
    std::vector<float> base(static_cast<std::size_t>(rows));
    fill_uniform(base, seed + 4, 0.0F, 1.0F);
    DeviceBuffer dx = to_device_bf16(x), da = to_device_bf16(addend), db = to_device(base);
    const Tensor base_scale(db.p, DType::FP32, {rows});

    int failures = 0;
    for (const std::int32_t T : c.columns) {
        const std::string label = std::string("dspine2_linear ") + c.name + " T=" + std::to_string(T);
        if (!ops::dspine2_linear_fused(w, T, c.kind)) {
            std::cerr << label << ": no fused route\n";
            ++failures;
            continue;
        }
        const std::size_t count = static_cast<std::size_t>(rows) * T;
        const Tensor input(dx.p, DType::BF16, {c.k, T});
        const Tensor a(da.p, DType::BF16, {rows, T});
        const ops::DSpine2Finish finish{.kind       = c.kind,
                                        .a          = c.kind == Kind::Add || c.kind == Kind::Clsm ? &a : nullptr,
                                        .base_scale = c.kind == Kind::Clsm ? &base_scale : nullptr,
                                        .groups     = c.groups};
        // The fused call (the CLSM gate updates its output in place) and the two-step form.
        const std::vector<float> start(initial.begin(), initial.begin() + static_cast<std::ptrdiff_t>(count));
        DeviceBuffer fused = to_device_bf16(start), apart = to_device_bf16(start);
        Tensor out(fused.p, DType::BF16, {rows, T}), expected(apart.p, DType::BF16, {rows, T});
        ops::dspine2_linear(input, w, finish, out, nullptr);
        DeviceBuffer plain(2ULL * static_cast<std::size_t>(c.n) * T);
        Tensor y(plain.p, DType::BF16, {c.n, T});
        DeviceArena workspace(std::max<std::size_t>(
            ops::linear_workspace_capacity_bytes(w.qtype, c.n, c.k, ops::LinearPolicy::A16Only, T, T), 256));
        ops::linear(input, w, y, ops::LinearPolicy::A16Only, workspace, nullptr);
        switch (c.kind) {
        case Kind::Silu: ops::dspine2_silu_regroup(y, c.groups, expected, nullptr); break;
        case Kind::Add: ops::dspine2_add(a, y, expected, nullptr); break;
        case Kind::Clsm: ops::dspine2_clsm_apply(a, y, base_scale, expected, nullptr); break;
        case Kind::SwiGlu: ops::dspine2_silu_mul_halves(y, expected, nullptr); break;
        }
        cuda_synchronize();
        const auto got_bits = from_device<std::uint16_t>(fused, count), two_step = from_device<std::uint16_t>(apart, count);
        // Whether FP32 sums of row r's products in two orders may round to different BF16 values.
        const auto next_to_tie = [&](std::int32_t r) {
            double size = 0.0;
            for (std::int32_t k = 0; k < c.k; ++k) {
                size += std::abs(static_cast<double>(decoded[static_cast<std::size_t>(r) * c.k + k]) * x[static_cast<std::size_t>(k)]);
            }
            const double p = product[static_cast<std::size_t>(r)], off = std::ldexp(size, -22);
            return bfr(p - off) != bfr(p + off);
        };
        const bool other_order = c.kind == Kind::SwiGlu && c.k == 6144 && T == 1;
        std::size_t differ     = 0;
        for (std::size_t i = 0; i < count; ++i) {
            if (got_bits[i] == two_step[i]) continue;
            const auto r = static_cast<std::int32_t>(i);
            if (!other_order || !(next_to_tie(r) || next_to_tie(rows + r))) ++differ;
        }
        if (differ != 0) {
            std::cerr << label << ": " << differ << " of " << count << " values differ from the two-step form\n";
            ++failures;
        }
        std::vector<double> got(count), reference(count);
        const std::int32_t group = c.n / c.groups;
        for (std::int32_t t = 0; t < T; ++t) {
            for (std::int32_t r = 0; r < rows; ++r) {
                const double p = product[static_cast<std::size_t>(t) * c.n + r];
                std::size_t at = static_cast<std::size_t>(t) * rows + r;
                double ref     = 0.0;
                switch (c.kind) {
                case Kind::Silu:
                    ref = silu(p);
                    at  = (static_cast<std::size_t>(r / group) * T + t) * group + r % group;
                    break;
                case Kind::Add: ref = addend[at] + p; break;
                case Kind::Clsm: ref = initial[at] + bfr(addend[at] * (base[r] + 0.5 * std::tanh(p))); break;
                case Kind::SwiGlu: ref = silu(p) * product[static_cast<std::size_t>(t) * c.n + rows + r]; break;
                }
                reference[at] = ref;
                got[at]       = bf16_to_f32(got_bits[at]);
            }
        }
        failures += verify_reduction(label, got, reference, kCriterion);
    }
    return failures;
}

} // namespace

INFERNIX_OP_TEST(dspine2_linear) {
    if (!infernix::test::linear::cuda_available()) {
        std::cout << "SKIP: CUDA device unavailable\n";
        return 77;
    }
    const std::vector<std::int32_t> lanes{1, 2, 3, 4, 5, 8}, rows{7, 14, 21, 28, 35, 49, 56}, senders{6, 12, 24, 48};
    const std::vector<Case> cases{
        {"q8 aux_down", make_q8_g32_fp16_weight, 512, 10240, Kind::Silu, 1, lanes},
        {"q8 aux_up", make_q8_g32_fp16_weight, 2048, 512, Kind::Add, 1, lanes},
        {"q8 adapt_down", make_q8_g32_fp16_weight, 256, 2048, Kind::Silu, 1, rows},
        {"q8 adapt_up", make_q8_g32_fp16_weight, 2048, 256, Kind::Add, 1, rows},
        {"q8 clsm_gate_up", make_q8_g32_fp16_weight, 2048, 128, Kind::Clsm, 1, rows},
        {"q8 read_up", make_q8_g32_fp16_weight, 2048, 384, Kind::Add, 1, senders},
        {"q8 innov_down", make_q8_g32_fp16_weight, 384, 2560, Kind::Silu, 1, lanes},
        {"nvfp4 slot_down", make_nvfp4_weight, 3072, 4096, Kind::Silu, 6, lanes},
        {"nvfp4 tail_output", make_nvfp4_weight, 2048, 2048, Kind::Add, 1, lanes},
        {"nvfp4 gate_up", make_nvfp4_weight, 12288, 2048, Kind::SwiGlu, 1, rows},
        {"nvfp4 tail_gate_up", make_nvfp4_weight, 4096, 6144, Kind::SwiGlu, 1, lanes},
    };
    int failures = 0;
    try {
        std::uint32_t seed = 901;
        for (const Case& c : cases) failures += run(c, seed += 10);
    } catch (const std::exception& error) {
        std::cerr << "dspine2_linear threw: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0) {
        std::cerr << "dspine2_linear failures=" << failures << '\n';
        return 1;
    }
    std::cout << "dspine2_linear: PASS\n";
    return 0;
}
