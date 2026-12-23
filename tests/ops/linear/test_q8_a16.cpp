#include "ops/op_family.h"
#include "ops/linear/linear_test_common.h"
#include "ops/op_tester.h"
#include "core/arena.h"
#include "infernix/ops/linear_add.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <exception>
#include <iostream>
#include <string_view>
#include <utility>
#include <vector>

namespace {
using namespace infernix::test::linear;

struct Geometry {
    std::int32_t n;
    std::int32_t k;
    std::uint32_t seed;
};

constexpr std::array kGeometries{
    Geometry{1024, 2048, 257U},  Geometry{1024, 5120, 223U},  Geometry{2048, 4096, 251U},
    Geometry{2048, 4608, 271U},  Geometry{2048, 16384, 283U}, Geometry{4608, 4608, 277U},
    Geometry{5120, 4608, 281U},  Geometry{5120, 6144, 239U},  Geometry{5120, 10240, 211U},
    Geometry{5120, 17408, 241U}, Geometry{5120, 25600, 293U}, Geometry{6144, 5120, 227U},
    Geometry{9216, 2048, 263U},  Geometry{12288, 2048, 269U}, Geometry{14336, 5120, 229U},
    Geometry{17408, 5120, 243U}, Geometry{34816, 5120, 233U}, Geometry{248320, 5120, 197U},
    // Qwen3.8-Flash-Next's dense Q8 classes on the register-streamed route: hyper-connection
    // down (+inject), final mixer down, hyper-connection up (K 320, padded to 384), GDN projection,
    // GDN and QSA output, shared expert gate/up and down, PLE projection, the MTP attention group
    // and the MTP embedding/hidden projections.
    Geometry{324, 10240, 301U},  Geometry{320, 10240, 307U},  Geometry{10240, 320, 311U},
    Geometry{16384, 2560, 313U}, Geometry{2560, 6144, 317U},  Geometry{1280, 2560, 337U},
    Geometry{2560, 640, 347U},   Geometry{12800, 2560, 349U}, Geometry{13952, 2560, 353U},
    Geometry{2560, 2560, 359U},
    // Its DFlash2 drafter's feature projection (sliced-K routes to 96 columns), and Inkling 2 Mini's.
    Geometry{2560, 12800, 383U}, Geometry{2304, 9216, 389U},
    // Shapes NInfer tunes for its own 2560-wide groupings (not Flash-Next recipe B packings).
    Geometry{6144, 2560, 367U},  Geometry{10240, 2560, 373U}, Geometry{12288, 2560, 379U},
    // A DSpine drafter's attention output (n5120_k6144's schedules).
    Geometry{5120, 4096, 389U},
    // Qwen4-35B-A3B's Dense8 problems on Flash-Next's routes at its widths: hyper-connection down (+inject), final
    // mixer down, hyper-connection up, shared expert down, the MTP projections, the DFlash2 feature projection.
    Geometry{260, 8192, 491U},   Geometry{256, 8192, 499U},   Geometry{8192, 256, 503U},
    Geometry{2048, 512, 509U},   Geometry{2048, 2048, 521U},  Geometry{2048, 10240, 523U},
    // Its QSA parent [9,856, 2,048] as the --a8-activations Q8 copy that decode and verification read.
    Geometry{9856, 2048, 587U},
    // Its DSpine2 drafter's bridge: the core head and the core embedding (the copy's sliced-K routes).
    Geometry{8192, 2048, 601U},  Geometry{2048, 8192, 607U},
    // An unregistered geometry on the runtime-shape route (predicated SIMT, then MMA tiles).
    Geometry{2560, 4096, 331U}};

int q8_a16_conformance() {
    int failures = 0;
    for (const auto& shape : kGeometries) {
        std::vector<Invocation> calls;
        // Cover live-column tails and the transitions from K-split to tiled contractions.
        for (int t : {1,  2,  3,  4,  5,  7,  8,  9,  15,  16,  17,  23,  24,  25,
                      31, 32, 33, 39, 40, 41, 44, 47, 48,  49,  55,  56,  57,  63,
                      64, 65, 79, 80, 81, 95, 96, 97, 127, 128, 129, 256, 1024}) {
            calls.push_back({t});
        }
        if (shape.n == 2048 && shape.k == 4096) {
            for (int t : {895, 896, 897}) calls.push_back({t});
        }
        if (shape.n == 6144 && shape.k == 5120) {
            for (int t : {191, 192, 193}) calls.push_back({t});
        }
        if (shape.k == 4608) {
            for (int t : {6, 11, 12, 13, 14, 19, 20, 21, 27, 28, 29}) calls.push_back({t});
            if (shape.n == 2048) {
                for (int t : {870, 871, 872}) calls.push_back({t});
            }
            if (shape.n == 4608) {
                for (int t : {255, 257}) calls.push_back({t});
            }
        }
        if (shape.n == 9216 && shape.k == 2048) {
            for (int t : {12, 13, 14}) calls.push_back({t});
        }
        if (shape.n == 248320) {
            calls.push_back({34});
            // The column-invariant route: one 8-K-warp family at every T, sliced beyond 32.
            for (int t : {1, 2, 5, 8, 9, 16, 17, 33, 40, 65, 129}) {
                calls.push_back(
                    {t, CallForm::Policy, infernix::ops::LinearPolicy::A16ColumnInvariant});
            }
        }
        if (shape.n == 2048 && shape.k == 16384) {
            for (int t : {383,  384,  385,  479,  480,  481,  639,  640,  641,  703,
                          704,  705,  959,  960,  961,  1343, 1344, 1345, 1679, 1680,
                          1681, 2015, 2016, 2017, 2111, 2112, 2113, 4096}) {
                calls.push_back({t});
            }
        }
        for (int t : {1, 8, 16, 32, 48, 64, 65, 128}) {
            calls.push_back({t, CallForm::Policy, infernix::ops::LinearPolicy::A16Only, true});
        }
        for (int t : {1, 16, 64, 128}) calls.push_back({t, CallForm::A16Convenience});
        calls.push_back({17, CallForm::Policy, infernix::ops::LinearPolicy::AllowA8});
        calls.push_back({64, CallForm::Policy, infernix::ops::LinearPolicy::AllowA4});
        // The q8-sliced-k fast routes (LinearRoutes::Q8SlicedK) meet the same criterion on every route and
        // at each seam of the two fast tables; other shapes run their exact route under Fast.
        const bool fast_shape = (shape.n == 16384 && shape.k == 2560) || (shape.n == 2560 && shape.k == 6144);
        // The hyper-connection projections' sliced-K routes past 64 columns, at each seam of their tables.
        const bool hc_shape = shape.k == 10240 && (shape.n == 324 || shape.n == 320);
        for (int t : fast_shape ? std::vector<int>{1,  2,  3,  5,  7,  8,  9,  15, 16, 17, 23,  24,  25,  31,
                                                   32, 33, 39, 40, 41, 47, 48, 49, 50, 51, 62,  63,  64,  65,
                                                   95, 96, 97, 127, 128, 129, 256, 511, 512, 513, 4096}
                     : hc_shape ? std::vector<int>{1,   8,   64,  65,   100,  256,  257,  300,  512,  513, 960,
                                                   961, 1152, 1153, 1344, 1345, 1920, 2048, 2049, 3200, 3800,
                                                   4096, 5000}
                                : std::vector<int>{1, 8, 64}) {
            calls.push_back({t, CallForm::Policy, infernix::ops::LinearPolicy::A16Only, false,
                             infernix::ops::LinearRoutes::Q8SlicedK});
        }
        for (int t : {1, 5, 40}) {
            calls.push_back({t, CallForm::Policy, infernix::ops::LinearPolicy::A16Only, true,
                             infernix::ops::LinearRoutes::Q8SlicedK});
        }
        failures += run_shape("Q8_A16", ActivationCompute::A16, make_q8_g32_fp16_weight,
                              {shape.n, shape.k, shape.seed, Comparison::Sampled, true, calls});
    }
    return failures;
}

// Speculative verification relies on this for one row (design §11.3): an output column is
// bit-identical whether it is computed alone or beside other columns, up to 8 columns on every route
// (the register-streamed and SIMT routes reduce a column identically, so a shape may mix them by
// width), and as far as each Flash-Next shape keeps the register-streamed route beyond 8 (passes,
// token slices and K-split warps): 64 for the hyper-connection and final-mixer downs, 48 for the
// shared expert gate/up, 16 for its down (Flash-Next's and Qwen4-35B-A3B's).
int q8_a16_column_invariance() {
    int failures = 0;
    for (const auto& [shape, kColumns] :
         {std::pair{Geometry{324, 10240, 401U}, 64},  std::pair{Geometry{320, 10240, 403U}, 64},
          std::pair{Geometry{10240, 320, 419U}, 8},   std::pair{Geometry{16384, 2560, 421U}, 8},
          std::pair{Geometry{2560, 6144, 431U}, 8},   std::pair{Geometry{1280, 2560, 433U}, 48},
          std::pair{Geometry{2560, 640, 439U}, 16},   std::pair{Geometry{12800, 2560, 443U}, 8},
          std::pair{Geometry{13952, 2560, 449U}, 8},  std::pair{Geometry{2560, 2560, 457U}, 8},
          std::pair{Geometry{2560, 12800, 461U}, 8}, std::pair{Geometry{2304, 9216, 467U}, 8},
          std::pair{Geometry{260, 8192, 541U}, 64},  std::pair{Geometry{256, 8192, 547U}, 64},
          std::pair{Geometry{8192, 256, 557U}, 8},   std::pair{Geometry{2048, 512, 563U}, 16},
          std::pair{Geometry{2048, 2048, 569U}, 8},  std::pair{Geometry{2048, 10240, 571U}, 8},
          std::pair{Geometry{2048, 4096, 577U}, 8},
          std::pair{Geometry{9856, 2048, 593U}, 16},
          std::pair{Geometry{8192, 2048, 611U}, 16}, std::pair{Geometry{2048, 8192, 613U}, 16},
          std::pair{Geometry{2560, 4096, 409U}, 8}}) {
        const auto host = make_q8_g32_fp16_weight(shape.n, shape.k, shape.seed);
        std::vector<std::uint16_t> activation(static_cast<std::size_t>(shape.k) * kColumns);
        std::uint32_t state = shape.seed;
        for (auto& bits : activation) {
            state = state * 1664525U + 1013904223U;
            bits  = infernix::test::f32_to_bf16(
                static_cast<float>(static_cast<std::int32_t>(state >> 8) - (1 << 23)) /
                static_cast<float>(1 << 23));
        }
        const std::size_t out_bytes = static_cast<std::size_t>(shape.n) * kColumns * 2;
        void *weight = nullptr, *x = nullptr, *y = nullptr;
        infernix::test::cuda_check(cudaMalloc(&weight, host.payload.size()), "weight");
        infernix::test::cuda_check(cudaMalloc(&x, activation.size() * 2), "activation");
        infernix::test::cuda_check(cudaMalloc(&y, out_bytes), "output");
        infernix::test::cuda_check(
            cudaMemcpy(weight, host.payload.data(), host.payload.size(), cudaMemcpyHostToDevice),
            "upload weight");
        infernix::test::cuda_check(
            cudaMemcpy(x, activation.data(), activation.size() * 2, cudaMemcpyHostToDevice),
            "upload activation");
        const infernix::Weight w = host.device_weight(weight);
        std::vector<std::uint16_t> alone(static_cast<std::size_t>(shape.n) * kColumns);
        for (int column = 0; column < kColumns; ++column) {
            infernix::Tensor input(static_cast<std::uint16_t*>(x) +
                                     static_cast<std::size_t>(column) * shape.k,
                                 infernix::DType::BF16, {shape.k, 1});
            infernix::Tensor output(y, infernix::DType::BF16, {shape.n, 1});
            infernix::ops::linear(input, w, output, nullptr);
            infernix::test::cuda_check(
                cudaMemcpy(alone.data() + static_cast<std::size_t>(column) * shape.n, y,
                           static_cast<std::size_t>(shape.n) * 2, cudaMemcpyDeviceToHost),
                "read single column");
        }
        for (int t = 2; t <= kColumns; ++t) {
            infernix::Tensor input(x, infernix::DType::BF16, {shape.k, t});
            infernix::Tensor output(y, infernix::DType::BF16, {shape.n, t});
            infernix::ops::linear(input, w, output, nullptr);
            std::vector<std::uint16_t> together(static_cast<std::size_t>(shape.n) * t);
            infernix::test::cuda_check(
                cudaMemcpy(together.data(), y, together.size() * 2, cudaMemcpyDeviceToHost),
                "read columns");
            std::size_t differing = 0;
            for (std::size_t i = 0; i < together.size(); ++i) differing += together[i] != alone[i];
            if (differing != 0) {
                std::cerr << "Q8_A16 [" << shape.n << "," << shape.k << "] T=" << t << ": "
                          << differing << " outputs differ from the columns computed alone\n";
                ++failures;
            }
        }
        cudaFree(weight);
        cudaFree(x);
        cudaFree(y);
    }
    return failures;
}

// Mistral 5 Nano's dense projections as Q8 under A16ColumnInvariant (shapes/mistral5.cu, decode) and A16Only (MMA tiles,
// prompts): the oracle at each tile seam, then every width's columns against the same columns of one wide call.
int q8_mistral5_invariant(infernix::ops::LinearPolicy kPolicy) {
    constexpr int kWide    = 1040;
    int failures = 0;
    for (const auto& shape : {Geometry{4608, 3072, 601U}, Geometry{4096, 3072, 607U}, Geometry{512, 3072, 613U},
                              Geometry{12288, 3072, 617U}, Geometry{3072, 4096, 619U}, Geometry{3072, 12288, 631U},
                              Geometry{3072, 1536, 641U}, Geometry{768, 3072, 643U}, Geometry{3072, 768, 647U},
                              Geometry{3072, 6144, 653U}}) {
        std::vector<Invocation> calls;
        for (int t : {1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 512}) {
            calls.push_back({t, CallForm::Policy, kPolicy});
        }
        failures += run_shape("Q8_A16 Nano", ActivationCompute::A16, make_q8_g32_fp16_weight,
                              {shape.n, shape.k, shape.seed, Comparison::Sampled, true, calls});
        const auto host = make_q8_g32_fp16_weight(shape.n, shape.k, shape.seed);
        std::vector<std::uint16_t> activation(static_cast<std::size_t>(shape.k) * kWide);
        std::uint32_t state = shape.seed;
        for (auto& bits : activation) {
            state = state * 1664525U + 1013904223U;
            bits  = infernix::test::f32_to_bf16(
                static_cast<float>(static_cast<std::int32_t>(state >> 8) - (1 << 23)) / static_cast<float>(1 << 23));
        }
        infernix::DeviceBuffer weight(host.payload.size()), x(activation.size() * 2), scratch(1 << 20);
        infernix::DeviceBuffer y(static_cast<std::size_t>(shape.n) * kWide * 2);
        weight.copy_from_host(host.payload.data(), weight.bytes);
        x.copy_from_host(activation.data(), x.bytes);
        const infernix::Weight w = host.device_weight(weight.p);
        const auto columns = [&](int first, int count) {
            infernix::Tensor input(static_cast<std::uint16_t*>(x.p) + static_cast<std::size_t>(first) * shape.k,
                                   infernix::DType::BF16, {shape.k, count});
            infernix::Tensor output(y.p, infernix::DType::BF16, {shape.n, count});
            infernix::WorkspaceArena work(infernix::DeviceSpan{scratch.p, scratch.bytes});
            infernix::ops::linear(input, w, output, kPolicy, work, nullptr);
            infernix::test::cuda_check(cudaDeviceSynchronize(), "columns");
            std::vector<std::uint16_t> out(static_cast<std::size_t>(shape.n) * count);
            y.copy_to_host(out.data(), out.size() * 2);
            return out;
        };
        if (shape.k == 6144) { continue; } // the drafter's stem: its wide calls take another split of K
        const auto wide = columns(0, kWide);
        for (int t : {1, 2, 4, 5, 8, 9, 16, 17, 32, 33, 64, 65, 128, 512}) {
            const int first = kWide - t - 3;
            const auto part = columns(first, t);
            if (!std::equal(part.begin(), part.end(), wide.begin() + static_cast<std::ptrdiff_t>(first) * shape.n)) {
                std::cerr << "Q8_A16 Nano [" << shape.n << "," << shape.k << "] T=" << t
                          << ": columns differ from a " << kWide << "-column call\n";
                ++failures;
            }
        }
    }
    return failures;
}

// Prefill widths of the hyper-connection down [324, 10240]: its MMA tiles past 96 columns accumulate every output over
// K in one order, so a call's columns equal the same columns of a call of another width whichever tile each width
// takes (candidates NQ-08 chose tiles by width). Each width's columns against a 16,384-column call, bit for bit.
int q8_a16_hc_wide_widths() {
    constexpr int kWidest = 16384;
    const Geometry shape{324, 10240, 463U};
    const auto host = make_q8_g32_fp16_weight(shape.n, shape.k, shape.seed);
    std::vector<std::uint16_t> activation(static_cast<std::size_t>(shape.k) * kWidest);
    std::uint32_t state = shape.seed;
    for (auto& bits : activation) {
        state = state * 1664525U + 1013904223U;
        bits  = infernix::test::f32_to_bf16(static_cast<float>(static_cast<std::int32_t>(state >> 8) - (1 << 23)) /
                                            static_cast<float>(1 << 23));
    }
    void *weight = nullptr, *x = nullptr, *y = nullptr;
    infernix::test::cuda_check(cudaMalloc(&weight, host.payload.size()), "weight");
    infernix::test::cuda_check(cudaMalloc(&x, activation.size() * 2), "activation");
    infernix::test::cuda_check(cudaMalloc(&y, static_cast<std::size_t>(shape.n) * kWidest * 2), "output");
    infernix::test::cuda_check(cudaMemcpy(weight, host.payload.data(), host.payload.size(), cudaMemcpyHostToDevice),
                               "upload weight");
    infernix::test::cuda_check(cudaMemcpy(x, activation.data(), activation.size() * 2, cudaMemcpyHostToDevice),
                               "upload activation");
    const infernix::Weight w = host.device_weight(weight);
    const auto run = [&](int t) {
        infernix::Tensor input(x, infernix::DType::BF16, {shape.k, t});
        infernix::Tensor output(y, infernix::DType::BF16, {shape.n, t});
        infernix::ops::linear(input, w, output, nullptr);
        std::vector<std::uint16_t> out(static_cast<std::size_t>(shape.n) * t);
        infernix::test::cuda_check(cudaMemcpy(out.data(), y, out.size() * 2, cudaMemcpyDeviceToHost), "read columns");
        return out;
    };
    const std::vector<std::uint16_t> widest = run(kWidest);
    int failures = 0;
    for (int t : {97, 1024, 1025, 1500, 2048, 2049, 3072, 3800, 4096, 4097, 5000, 6000, 7500, 8192, 11000, 12288}) {
        const std::vector<std::uint16_t> out = run(t);
        std::size_t differing = 0;
        for (std::size_t i = 0; i < out.size(); ++i) differing += out[i] != widest[i];
        if (differing != 0) {
            std::cerr << "Q8_A16 [324,10240] T=" << t << ": " << differing << " outputs differ from a " << kWidest
                      << "-column call's\n";
            ++failures;
        }
    }
    cudaFree(weight);
    cudaFree(x);
    cudaFree(y);
    return failures;
}
// ops::linear_add_supported answers as linear_add's registrations (a DSpine drafter's projections that it misses
// project, then add): format, layout and shape, with no data pointer.
int linear_add_registration() {
    using infernix::QType;
    using infernix::QuantLayout;
    const struct {
        QType qtype;
        QuantLayout layout;
        std::int32_t n, k;
        bool expected;
    } cases[] = {
        {QType::Q8_G32_FP16, QuantLayout::RowSplit, 5120, 17408, true},
        {QType::Q8_G32_FP16, QuantLayout::RowSplit, 2048, 4096, true},
        {QType::Q8_G32_FP16, QuantLayout::RowSplit, 5120, 4096, false},
        {QType::Q8_G32_FP16, QuantLayout::Contiguous, 5120, 17408, false},
        {QType::NVFP4, QuantLayout::BlockScaleK16M128x4, 5120, 17408, true},
        {QType::NVFP4, QuantLayout::BlockScaleK16M128x4, 5120, 4096, false},
        {QType::NVFP4, QuantLayout::RowSplit, 5120, 6144, false},
        {QType::BF16, QuantLayout::Contiguous, 5120, 6144, true},
        {QType::BF16, QuantLayout::Contiguous, 5120, 4096, false},
    };
    int failures = 0;
    for (const auto& c : cases) {
        if (infernix::ops::linear_add_supported(c.qtype, c.layout, c.n, c.k) != c.expected) {
            std::cerr << "linear_add_supported [" << c.n << "," << c.k << "] answered "
                      << (c.expected ? "unsupported" : "supported") << '\n';
            ++failures;
        }
    }
    return failures;
}
} // namespace

INFERNIX_OP_TEST(linear_q8_a16) {
    if (!infernix::test::linear::cuda_available()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    try {
        const int failures =
            argc > 1 && std::string_view(argv[1]) == "--nano"
                ? q8_mistral5_invariant(infernix::ops::LinearPolicy::A16ColumnInvariant) +
                      q8_mistral5_invariant(infernix::ops::LinearPolicy::A16Only)
                : linear_add_registration() + q8_a16_conformance() + q8_a16_column_invariance() +
                      q8_a16_hc_wide_widths() +
                      q8_mistral5_invariant(infernix::ops::LinearPolicy::A16ColumnInvariant) +
                      q8_mistral5_invariant(infernix::ops::LinearPolicy::A16Only);
        std::cout << (failures == 0 ? "OK" : "FAIL") << " Q8_A16 Linear\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "Q8_A16 Linear: " << error.what() << '\n';
        return 1;
    }
}
