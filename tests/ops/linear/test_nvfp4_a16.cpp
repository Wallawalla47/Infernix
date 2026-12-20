#include "ops/op_family.h"
#include "ops/linear/linear_test_common.h"
#include "core/arena.h"
#include "core/weight_view.h"

#include <algorithm>
#include <array>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace infernix;
using namespace infernix::test::linear;

// Draft prefill writes the K/V slice. A proposal recomputes it in
// the full QKV parent. Move the same token through different tile
// positions and compare every output bit across the width cutovers.
int check_nano_columns(int n, int k, unsigned seed) {
    constexpr int widest = 129;
    const auto host = make_nvfp4_weight(n, k, seed);
    DeviceBuffer packed(host.payload.size());
    packed.copy_from_host(host.payload.data(), packed.bytes);
    const auto full = host.device_weight(packed.p);
    std::vector<std::uint16_t> inputs(widest * k);
    for (auto& word : inputs) {
        seed = 1664525U * seed + 1013904223U;
        word = static_cast<std::uint16_t>(0x3c00U + (seed % 1024U) + ((seed >> 16) & 0x8000U));
    }
    DeviceBuffer x(inputs.size() * 2), y(widest * n * 2);
    x.copy_from_host(inputs.data(), x.bytes);
    DeviceArena work(256);
    const auto run = [&](const Weight& w, int start, int t) {
        Tensor a(static_cast<std::uint16_t*>(x.p) + start * k, DType::BF16, {k, t});
        Tensor b(y.p, DType::BF16, {w.n, t});
        ops::linear(a, w, b, ops::LinearPolicy::A16ColumnInvariant, work, nullptr);
        std::vector<std::uint16_t> result(t * w.n);
        y.copy_to_host(result.data(), result.size() * 2);
        return result;
    };
    const auto gold = run(full, 0, widest);
    WeightParent parent{weight_geometry(QType::NVFP4, QuantLayout::BlockScaleK16M128x4,
                                        std::array<std::uint64_t, 2>{unsigned(n), unsigned(k)}),
                        static_cast<const std::byte*>(packed.p), full.weight_scale_divisor};
    const auto slice = n == 4608 ? native_weight({{512, 3072}, {{&parent, 4096 * 3072, 4608 * 3072}}}, 1.0F) : full;
    if (n == 4608) {
        for (int i = 0; i < 4; ++i) {
            auto bad = slice;
            if (i == 0) { bad.scales = full.scales; }
            if (i == 1) { --bad.payload_bytes; }
            if (i >= 2) {
                // Paired pointers inside a tile and a tile past
                // the last legal start both fail before launch.
                const int shift = i == 2 ? -64 : 128;
                bad.qdata = static_cast<const std::byte*>(bad.qdata) + shift * (k / 2);
                bad.scales = static_cast<const std::byte*>(bad.scales) + shift * (k / 16);
            }
            try { (void)run(bad, 0, 1); }
            catch (const std::invalid_argument&) { continue; }
            throw std::runtime_error("invalid NVFP4 submatrix accepted");
        }
    }
    for (int t : {1, 7, 8, 9, 16, 17, 31, 32, 33, 64, 65, 128}) {
        const int start = widest - t;
        const auto narrow = run(slice, start, t);
        for (int c = 0; c < t; ++c) {
            const auto first = narrow.begin() + c * slice.n;
            if (!std::equal(first, first + slice.n, gold.begin() + (start + c + 1) * n - slice.n)) {
                std::cerr << "Nano NVFP4 [" << n << "," << k << "] T=" << t << " column " << c << " changed\n";
                return 1;
            }
        }
    }
    return 0;
}

int nano_projection_cases() {
    std::vector<Invocation> cases;
    for (int t : {1, 2, 7, 8, 9, 16, 17, 32, 33, 64, 65, 512, 4096}) {
        cases.push_back({t, CallForm::Policy, ops::LinearPolicy::A16ColumnInvariant, t == 7 || t == 65});
    }
    int failures = 0;
    unsigned seed = 891;
    for (auto [n, k] : {std::pair{3072, 6144}, std::pair{4608, 3072}, std::pair{512, 3072},
                        std::pair{128, 3072}, std::pair{3072, 4096}, std::pair{4096, 3072},
                        std::pair{768, 3072}, std::pair{3072, 768},
                        // The DFlash2 drafter's: attention output, MLP gate/up and down, feature projection.
                        std::pair{3072, 3072}, std::pair{24576, 3072}, std::pair{3072, 12288},
                        std::pair{3072, 15360}}) {
        failures += run_shape("Nano NVFP4_A16", ActivationCompute::A16, make_nvfp4_weight,
                              {n, k, seed++, Comparison::Sampled, true, cases});
        failures += check_nano_columns(n, k, seed + 123);
        failures += verify_workspace_envelopes(QType::NVFP4, n, k);
    }
    return failures;
}

int run_nvfp4_a16() {
    std::vector<Invocation> invocations;
    for (int t = 1; t <= 33; ++t) invocations.push_back({t});
    for (int t : {63, 64, 65, 95, 96, 97, 127, 128, 129, 512, 1024}) invocations.push_back({t});
    for (int t : {3, 7, 11, 15, 19, 23, 27, 31, 33})
        invocations.push_back({t, CallForm::Policy, ops::LinearPolicy::A16Only, true});
    invocations.push_back({1, CallForm::A16Convenience});
    invocations.push_back({33, CallForm::Policy, ops::LinearPolicy::AllowA8});
    int failures = 0;
    failures += run_shape("NVFP4_A16", ActivationCompute::A16, make_nvfp4_weight,
                          {14336, 5120, 701U, Comparison::Sampled, true, invocations});
    failures += run_shape("NVFP4_A16", ActivationCompute::A16, make_nvfp4_weight,
                          {16384, 5120, 703U, Comparison::Sampled, true, invocations});
    failures += run_shape("NVFP4_A16", ActivationCompute::A16, make_nvfp4_weight,
                          {34816, 5120, 704U, Comparison::Sampled, true, invocations});
    failures += run_shape("NVFP4_A16", ActivationCompute::A16, make_nvfp4_weight,
                          {5120, 6144, 705U, Comparison::Sampled, true, invocations});
    failures += run_shape("NVFP4_A16", ActivationCompute::A16, make_nvfp4_weight,
                          {5120, 17408, 707U, Comparison::Sampled, true, invocations});
    // A DSpine drafter's NVFP4 projections (A16 only): attention output, features.
    failures += run_shape("NVFP4_A16", ActivationCompute::A16, make_nvfp4_weight,
                          {5120, 4096, 711U, Comparison::Sampled, true, invocations});
    failures += run_shape("NVFP4_A16", ActivationCompute::A16, make_nvfp4_weight,
                          {5120, 25600, 713U, Comparison::Sampled, true, invocations});
    // Inkling 2 Mini's DFlash2 drafter's NVFP4 MLP (K = 2304 and 6912: sliced-K blocks of 256).
    failures += run_shape("NVFP4_A16", ActivationCompute::A16, make_nvfp4_weight,
                          {13824, 2304, 715U, Comparison::Sampled, true, invocations});
    failures += run_shape("NVFP4_A16", ActivationCompute::A16, make_nvfp4_weight,
                          {2304, 6912, 717U, Comparison::Sampled, true, invocations});
    // Qwen4-35B-A3B's DFlash2 drafter's NVFP4 MLP (K = 2048 and 6144: the 8-K-warp sliced-K blocks of 512).
    failures += run_shape("NVFP4_A16", ActivationCompute::A16, make_nvfp4_weight,
                          {12288, 2048, 719U, Comparison::Sampled, true, invocations});
    failures += run_shape("NVFP4_A16", ActivationCompute::A16, make_nvfp4_weight,
                          {2048, 6144, 721U, Comparison::Sampled, true, invocations});
    for (auto [n, k] : {std::pair{14336, 5120}, std::pair{16384, 5120}, std::pair{34816, 5120},
                        std::pair{5120, 6144}, std::pair{5120, 17408}, std::pair{5120, 4096},
                        std::pair{5120, 25600}, std::pair{13824, 2304}, std::pair{2304, 6912},
                        std::pair{12288, 2048}, std::pair{2048, 6144}}) {
        failures += verify_workspace_envelopes(QType::NVFP4, n, k);
    }
    return failures;
}

} // namespace

INFERNIX_OP_TEST(linear_nvfp4_a16) {
    if (!infernix::test::linear::cuda_available()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    try {
        const bool nano_only = argc == 2 && std::string_view(argv[1]) == "--mistral5";
        const int failures = (nano_only ? 0 : run_nvfp4_a16()) + nano_projection_cases();
        std::cout << (failures == 0 ? "OK" : "FAIL") << " NVFP4_A16 Linear\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "NVFP4_A16 Linear: " << error.what() << '\n';
        return 1;
    }
}
