#include "ops/op_family.h"
#include "ops/linear/linear_test_common.h"

#include <utility>
#include <vector>
#include <exception>
#include <iostream>

namespace {

using namespace infernix;
using namespace infernix::test::linear;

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
        const int failures = run_nvfp4_a16();
        std::cout << (failures == 0 ? "OK" : "FAIL") << " NVFP4_A16 Linear\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "NVFP4_A16 Linear: " << error.what() << '\n';
        return 1;
    }
}
