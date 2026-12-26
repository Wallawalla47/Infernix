// Qwen3.8-Flash-Next fast-path selection (models/qwen4/program/fast_paths.h): where each fast
// path's kernels run, which configurations the registry qualifies it for, how a configuration is
// described, the routes --a8-activations gives it, and the selection and refusals a model's
// configuration (the stored formats its loader records) gives.

#include "models/qwen4/config.h"
#include "models/qwen4/program/fast_paths.h"

#include <cstdint>
#include <initializer_list>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using infernix::FastPath;
using infernix::KvCacheStorage;
using infernix::QType;
using infernix::models::qwen4::DenseKernels;
using infernix::models::qwen4::FastPathConfiguration;

int check(bool condition, const std::string& message) {
    if (condition) { return 0; }
    std::cerr << "FAIL: " << message << '\n';
    return 1;
}

} // namespace

int main() {
    namespace q = infernix::models::qwen4;
    int failures = 0;

    const infernix::EngineOptions options;
    const FastPathConfiguration dense8{DenseKernels::Q8, true, KvCacheStorage::Int8Group64};
    failures += check(q::fast_path_applies(FastPath::Q8SlicedK, dense8, options), "q8-sliced-k runs on Q8 dense weights");
    for (const DenseKernels dense : {DenseKernels::Bf16, DenseKernels::Fp8Row, DenseKernels::Ggml}) {
        failures += check(!q::fast_path_applies(FastPath::Q8SlicedK, {dense, true, KvCacheStorage::Int8Group64}, options),
                          "q8-sliced-k has no kernels for other dense formats");
    }
    // The Qwen3.8-27B attention paths have no Flash-Next kernels.
    failures += check(!q::fast_path_applies(FastPath::PromptPv8, dense8, options), "prompt-pv8 does not apply");
    failures += check(!q::fast_path_applies(FastPath::DecodeSplit64, dense8, options), "decode-split64 does not apply");

    failures += check(q::describe(dense8) == "Q8 dense, 4-bit expert activations, int8 KV",
                      "configuration description changed");
    failures += check(q::describe({DenseKernels::Fp8Row, false, KvCacheStorage::BFloat16}) ==
                          "FP8 dense, 16-bit expert activations, bf16 KV",
                      "configuration description changed");
    // Every GGUF block format is one dense kernel family, so every GGUF import shares a configuration.
    for (const QType qtype : {QType::GGML_Q4_K, QType::GGML_Q6_K, QType::GGML_IQ3_S, QType::GGML_IQ4_XS}) {
        failures += check(q::dense_kernels(qtype) == DenseKernels::Ggml, "a GGUF block format is not the GGUF family");
    }
    failures += check(q::dense_kernels(QType::Q8_G32_FP16) == DenseKernels::Q8 &&
                          q::dense_kernels(QType::FP8_E4M3FN_ROW_BF16) == DenseKernels::Fp8Row &&
                          q::dense_kernels(QType::BF16) == DenseKernels::Bf16,
                      "a dense format maps to the wrong kernel family");
    failures += check(q::describe({DenseKernels::Ggml, false, KvCacheStorage::Int8Group64}) ==
                          "GGUF dense, 16-bit expert activations, int8 KV",
                      "GGUF configuration description changed");

    failures += check(q::fast_path_applies(FastPath::GdnConvFused, dense8, options), "gdn-conv-fused runs on Q8 dense weights");
    failures += check(!q::fast_path_applies(FastPath::GdnConvFused, {DenseKernels::Bf16, true, KvCacheStorage::Int8Group64}, options),
                      "gdn-conv-fused has no kernels for BF16 dense weights");
    failures += check(q::fast_path_applies(FastPath::QsaPrepareFused, dense8, options), "qsa-prepare-fused runs on INT8 KV");
    failures += check(!q::fast_path_applies(FastPath::QsaPrepareFused, {DenseKernels::Q8, true, KvCacheStorage::Q4KeyVq2Value}, options),
                      "qsa-prepare-fused has no K4V2 kernel");

    // The kernel paths are qualified with Q8 dense weights and 4-bit experts on every KV format their
    // kernels serve: qsa-prepare-fused has none for K4V2.
    for (const KvCacheStorage kv : {KvCacheStorage::BFloat16, KvCacheStorage::Int8Group64, KvCacheStorage::Fp8E4M3Row256,
                                    KvCacheStorage::Nvfp4Group16, KvCacheStorage::Fp8KeyNvfp4Value,
                                    KvCacheStorage::Q4KeyVq2Value}) {
        const FastPathConfiguration config{DenseKernels::Q8, true, kv};
        failures += check(q::fast_path_qualified(FastPath::Q8SlicedK, config) &&
                              q::fast_path_qualified(FastPath::GdnConvFused, config),
                          "the dense kernel paths are qualified on every KV format");
        failures += check(q::fast_path_qualified(FastPath::QsaPrepareFused, config) ==
                              q::fast_path_applies(FastPath::QsaPrepareFused, config, options),
                          "qsa-prepare-fused is qualified exactly where its kernel runs");
    }
    // Dense8 at 16-bit expert activations (--a16-activations, --a8-activations) keeps Dense8's paths: they change
    // no expert kernel.
    for (const KvCacheStorage kv : {KvCacheStorage::BFloat16, KvCacheStorage::Int8Group64, KvCacheStorage::Fp8E4M3Row256,
                                    KvCacheStorage::Nvfp4Group16, KvCacheStorage::Fp8KeyNvfp4Value,
                                    KvCacheStorage::Q4KeyVq2Value}) {
        for (const FastPath path : {FastPath::Q8SlicedK, FastPath::GdnConvFused, FastPath::QsaPrepareFused,
                                    FastPath::AdaptiveSpeculation, FastPath::DFlash2Pairs, FastPath::FreeCacheResume,
                                    FastPath::Preemption, FastPath::SampledMtpDrafts}) {
            failures += check(q::fast_path_qualified(path, {DenseKernels::Q8, false, kv}) ==
                                  q::fast_path_qualified(path, {DenseKernels::Q8, true, kv}),
                              "Dense8's paths are registered alike at either expert activation precision");
        }
    }
    failures += check(!q::fast_path_applies(FastPath::ExpertA4Residual, {DenseKernels::Q8, false, KvCacheStorage::Int8Group64},
                                            options),
                      "Dense8's 16-bit expert banks take no two-term A4 activations");
    // fp8-a8-pair runs on recipe C (FP8 dense, 16-bit expert activations) where its own decode gate
    // passed; INT8, which fails its tail, by the owner's decision (2026-10-24).
    for (const KvCacheStorage kv : {KvCacheStorage::BFloat16, KvCacheStorage::Int8Group64, KvCacheStorage::Fp8E4M3Row256,
                                    KvCacheStorage::Nvfp4Group16, KvCacheStorage::Fp8KeyNvfp4Value,
                                    KvCacheStorage::Q4KeyVq2Value})
        failures += check(q::fast_path_qualified(FastPath::Fp8A8Pair, {DenseKernels::Fp8Row, false, kv}),
                          "fp8-a8-pair is registered on recipe C with every KV format");
    failures += check(!q::fast_path_qualified(FastPath::Fp8A8Pair, {DenseKernels::Fp8Row, true, KvCacheStorage::Int8Group64}),
                      "fp8-a8-pair is not qualified with 4-bit expert activations");

    // The request-coupling paths are qualified with Q8 dense weights and 4-bit experts on every KV
    // format: speculation and cache resume by their joint arm, preemption by its increment arm.
    for (const KvCacheStorage kv : {KvCacheStorage::BFloat16, KvCacheStorage::Int8Group64, KvCacheStorage::Fp8E4M3Row256,
                                    KvCacheStorage::Nvfp4Group16, KvCacheStorage::Fp8KeyNvfp4Value,
                                    KvCacheStorage::Q4KeyVq2Value}) {
        const FastPathConfiguration config{DenseKernels::Q8, true, kv};
        for (const FastPath path : {FastPath::AdaptiveSpeculation, FastPath::FreeCacheResume, FastPath::Preemption}) {
            failures += check(q::fast_path_qualified(path, config),
                              "the request-coupling paths are qualified on every KV format");
        }
    }

    q::FastPathSelection selection{.configuration = dense8, .paths = {}};
    const auto exact = selection.forward();
    failures += check(exact.dense_routes == infernix::ops::LinearRoutes::Exact && !exact.gdn_conv_fused &&
                          !exact.qsa_prepare_fused,
                      "the exact route without a selected path");
    selection.paths = {FastPath::Q8SlicedK, FastPath::GdnConvFused, FastPath::QsaPrepareFused};
    const auto fast = selection.forward();
    failures += check(fast.dense_routes == infernix::ops::LinearRoutes::Q8SlicedK && fast.gdn_conv_fused &&
                          fast.qsa_prepare_fused,
                      "each selected path sets its Forward flag");
    // q8-sliced-k's reduction order depends on the round's width; the fused kernels are per column.
    failures += check(!selection.request_invariant(), "q8-sliced-k couples a request to its round");
    selection.paths = {FastPath::GdnConvFused, FastPath::QsaPrepareFused};
    failures += check(selection.request_invariant(), "the fused kernels keep a request invariant");
    // gdn-conv-fused gives plain decode other bits than verification: where rows verify beside other lanes, a row
    // verifies in its own rounds and decodes plain beside others. qsa-prepare-fused prepares every call's columns alike.
    selection.verifying_lanes = true;
    failures += check(!selection.request_invariant(), "gdn-conv-fused couples a verifying lane to the others");
    selection.paths = {FastPath::QsaPrepareFused};
    failures += check(selection.request_invariant(), "qsa-prepare-fused keeps a verifying lane invariant");
    selection.verifying_lanes = false;

    // expert-a4-residual acts only on W4A16 experts (recipe C), and routes an expert by its column
    // count in the call, which batched rounds share between requests.
    const FastPathConfiguration recipe_c{DenseKernels::Fp8Row, false, KvCacheStorage::Int8Group64};
    failures += check(q::fast_path_applies(FastPath::ExpertA4Residual, recipe_c, options),
                      "expert-a4-residual runs on W4A16 experts");
    failures += check(!q::fast_path_applies(FastPath::ExpertA4Residual, dense8, options),
                      "expert-a4-residual does not apply to W4A4 experts");
    for (const DenseKernels dense : {DenseKernels::Ggml, DenseKernels::Bf16}) {
        failures += check(!q::fast_path_applies(FastPath::ExpertA4Residual, {dense, false, KvCacheStorage::Int8Group64}, options),
                          "expert-a4-residual has no kernel for GGUF or block-FP8 experts");
    }
    failures += check(exact.expert_a4_terms == 0, "the exact route keeps W4A16 experts exact");
    selection.paths = {FastPath::ExpertA4Residual};
    failures += check(selection.forward().expert_a4_terms == 2, "expert-a4-residual takes two terms");
    failures += check(!selection.request_invariant(), "expert-a4-residual couples a request to its round");
    // expert-a4-residual-3, its more precise form, applies where it does and takes precedence.
    for (const auto& configuration : {recipe_c, dense8, FastPathConfiguration{DenseKernels::Mxfp8, false, KvCacheStorage::Int8Group64},
                                      FastPathConfiguration{DenseKernels::Mxfp8, true, KvCacheStorage::Int8Group64}}) {
        failures += check(q::fast_path_applies(FastPath::ExpertA4Residual3, configuration, options) ==
                              q::fast_path_applies(FastPath::ExpertA4Residual, configuration, options),
                          "expert-a4-residual-3 applies exactly where expert-a4-residual does");
    }
    selection.paths = {FastPath::ExpertA4Residual, FastPath::ExpertA4Residual3};
    failures += check(selection.forward().expert_a4_terms == 3 && selection.forward().expert_a4_h_terms == 3,
                      "expert-a4-residual-3 takes three terms, first");
    failures += check(!selection.request_invariant(), "expert-a4-residual-3 couples a request to its round");
    // expert-a4-residual-3h2 (three x terms, two h terms) is Qwen4-35B-A3B's opt-in: no Flash-Next configuration; where
    // selected it takes the place of either other form.
    for (const auto& configuration : {recipe_c, dense8, FastPathConfiguration{DenseKernels::Mxfp8, false, KvCacheStorage::Int8Group64}}) {
        failures += check(!q::fast_path_applies(FastPath::ExpertA4Residual3H2, configuration, options),
                          "expert-a4-residual-3h2 does not apply to Qwen3.8-Flash-Next");
    }
    selection.paths = {FastPath::ExpertA4Residual, FastPath::ExpertA4Residual3, FastPath::ExpertA4Residual3H2};
    failures += check(selection.forward().expert_a4_terms == 3 && selection.forward().expert_a4_h_terms == 2,
                      "expert-a4-residual-3h2 takes three x terms and two h terms, first");
    failures += check(!selection.request_invariant(), "expert-a4-residual-3h2 couples a request to its round");
    selection.paths = {FastPath::ExpertA4Residual};
    failures += check(selection.forward().expert_a4_h_terms == 2, "expert-a4-residual takes two h terms");
    // fp8-a8-pair admits a dense call by its width, which batched rounds share.
    selection.paths = {FastPath::Fp8A8Pair};
    failures += check(!selection.request_invariant(), "fp8-a8-pair couples a request to its round");
    // fp8-a8-pair-block32 runs where fp8-a8-pair does and also on FP4-Local's MXFP8 dense (whose group
    // scales feed the same block-scaled MMA), is qualified wherever fp8-a8-pair is (row FP8 only; the owner's
    // decision of 2026-10-25: tied in speed and more precise), couples requests the same way, and sets its own
    // route flag (the linear dispatch gives it precedence when both are selected).
    const FastPathConfiguration mxfp8{DenseKernels::Mxfp8, false, KvCacheStorage::Int8Group64};
    for (const auto& configuration : {recipe_c, dense8, FastPathConfiguration{DenseKernels::Ggml, false, KvCacheStorage::Int8Group64}}) {
        failures += check(q::fast_path_applies(FastPath::Fp8A8PairBlock32, configuration, options) ==
                              q::fast_path_applies(FastPath::Fp8A8Pair, configuration, options),
                          "fp8-a8-pair-block32 applies exactly where fp8-a8-pair does");
    }
    failures += check(q::fast_path_applies(FastPath::Fp8A8PairBlock32, mxfp8, options) &&
                          !q::fast_path_applies(FastPath::Fp8A8Pair, mxfp8, options),
                      "fp8-a8-pair-block32 does not serve MXFP8 dense weights");
    for (const KvCacheStorage kv : {KvCacheStorage::BFloat16, KvCacheStorage::Int8Group64, KvCacheStorage::Fp8E4M3Row256,
                                    KvCacheStorage::Nvfp4Group16, KvCacheStorage::Fp8KeyNvfp4Value,
                                    KvCacheStorage::Q4KeyVq2Value}) {
        for (const DenseKernels dense : {DenseKernels::Fp8Row, DenseKernels::Mxfp8}) {
            failures += check(q::fast_path_qualified(FastPath::Fp8A8PairBlock32, {dense, false, kv}) ==
                                  q::fast_path_qualified(FastPath::Fp8A8Pair, {dense, false, kv}),
                              "fp8-a8-pair-block32 is qualified exactly where fp8-a8-pair is");
        }
    }
    selection.paths = {FastPath::Fp8A8PairBlock32};
    failures += check(!selection.request_invariant(), "fp8-a8-pair-block32 couples a request to its round");
    failures += check(selection.forward().dense_routes == infernix::ops::LinearRoutes::Fp8A8PairBlock32,
                      "fp8-a8-pair-block32 sets its own dense route flag");
    selection.paths = {FastPath::Fp8A8Pair, FastPath::Fp8A8PairBlock32};
    failures += check(selection.forward().dense_routes ==
                          (infernix::ops::LinearRoutes::Fp8A8Pair | infernix::ops::LinearRoutes::Fp8A8PairBlock32),
                      "both pair paths set both flags");
    selection.paths = {FastPath::ExpertA4Residual};
    // Every KV format, BF16 by its precise-reference gates on FP4-Local (the same expert kernels as recipe C).
    for (const auto kv : {KvCacheStorage::BFloat16, KvCacheStorage::Int8Group64, KvCacheStorage::Fp8E4M3Row256,
                          KvCacheStorage::Nvfp4Group16, KvCacheStorage::Fp8KeyNvfp4Value,
                          KvCacheStorage::Q4KeyVq2Value}) {
        failures += check(q::fast_path_qualified(FastPath::ExpertA4Residual, {DenseKernels::Fp8Row, false, kv}),
                          "expert-a4-residual is qualified on recipe C with every KV format");
        failures += check(q::fast_path_qualified(FastPath::ExpertA4Residual, {DenseKernels::Mxfp8, false, kv}),
                          "expert-a4-residual is qualified on NVIDIA FP4-Local (16-bit experts) with every KV format");
    }
    failures += check(!q::fast_path_applies(FastPath::ExpertA4Residual,
                                            {DenseKernels::Mxfp8, true, KvCacheStorage::Int8Group64}, options),
                      "expert-a4-residual does not apply to FP4-Local's 4-bit expert activations");
    failures += check(!q::fast_path_qualified(FastPath::ExpertA4Residual,
                                              {DenseKernels::Q8, false, KvCacheStorage::Int8Group64}),
                      "expert-a4-residual is qualified only where its kernels were gated and timed");
    // Qwen4-35B-A3B (hidden 2,048): the two-term prompt route applies on both artifacts (Dense8's Q8 dense, the
    // bit-exact BF16) with every KV format and is registered on neither (--a8-activations takes it); the three-term form
    // is registered on both with every KV format (the owner's rule, 2026-12-06: Dense8, then the bit-exact artifact once
    // timed); the narrow decode form (Flash-Next's geometry only) does not apply.
    for (const auto kv : {KvCacheStorage::BFloat16, KvCacheStorage::Int8Group64, KvCacheStorage::Fp8E4M3Row256,
                          KvCacheStorage::Nvfp4Group16, KvCacheStorage::Fp8KeyNvfp4Value,
                          KvCacheStorage::Q4KeyVq2Value}) {
        for (const DenseKernels dense : {DenseKernels::Q8, DenseKernels::Bf16}) {
            const FastPathConfiguration moe35b{dense, false, kv, q::kQwen4MoeHidden};
            failures += check(q::fast_path_applies(FastPath::ExpertA4Residual, moe35b, options) &&
                                  !q::fast_path_qualified(FastPath::ExpertA4Residual, moe35b),
                              "expert-a4-residual applies on Qwen4-35B-A3B with every KV format and is not registered");
            failures += check(q::fast_path_applies(FastPath::ExpertA4Residual3, moe35b, options) &&
                                  q::fast_path_qualified(FastPath::ExpertA4Residual3, moe35b),
                              "expert-a4-residual-3 is registered on both Qwen4-35B-A3B NVFP4 artifacts (every KV format)");
            failures += check(q::fast_path_applies(FastPath::ExpertA4Residual3H2, moe35b, options) &&
                                  !q::fast_path_qualified(FastPath::ExpertA4Residual3H2, moe35b),
                              "expert-a4-residual-3h2 applies on Qwen4-35B-A3B with every KV format and is registered "
                              "nowhere");
            // Qwen4-35B-A3B FP8 shares the bit-exact artifact's configuration; its block-FP8 banks have no A4 route.
            FastPathConfiguration fp8_banks = moe35b;
            fp8_banks.fp8_experts           = true;
            failures += check(!q::fast_path_applies(FastPath::ExpertA4Residual, fp8_banks, options) &&
                                  !q::fast_path_applies(FastPath::ExpertA4Residual3, fp8_banks, options) &&
                                  !q::fast_path_applies(FastPath::ExpertA4Residual3H2, fp8_banks, options),
                              "no A4 residual route applies to Qwen4-35B-A3B's block-FP8 experts");
            failures += check(!q::fast_path_applies(FastPath::ExpertA4ResidualDecode, moe35b, options),
                              "expert-a4-residual-decode does not apply at Qwen4-35B-A3B's geometry");
            // gdn_input_proj_conv_snapshot's routes form has no [12288, 2048] parent: forcing gdn-conv-fused there failed
            // at the startup capture; now it does not apply.
            failures += check(!q::fast_path_applies(FastPath::GdnConvFused, moe35b, options),
                              "gdn-conv-fused does not apply at Qwen4-35B-A3B's geometry");
            failures += check(q::fast_path_qualified(FastPath::RouterMma, moe35b),
                              "router-mma is qualified on Qwen4-35B-A3B with every KV format");
        }
    }
    // expert-a4-residual-decode, the narrow form (GPU narrow kernels and the CPU engine), serves the same
    // banks, sets its own flag, couples a request to its round (an expert's route follows its column
    // count) and is a candidate only: no configuration registers it.
    for (const auto& configuration : {recipe_c, dense8, FastPathConfiguration{DenseKernels::Mxfp8, false, KvCacheStorage::Int8Group64},
                                      FastPathConfiguration{DenseKernels::Mxfp8, true, KvCacheStorage::Int8Group64},
                                      FastPathConfiguration{DenseKernels::Ggml, false, KvCacheStorage::Int8Group64}}) {
        failures += check(q::fast_path_applies(FastPath::ExpertA4ResidualDecode, configuration, options) ==
                              q::fast_path_applies(FastPath::ExpertA4Residual, configuration, options),
                          "expert-a4-residual-decode applies exactly where expert-a4-residual does");
    }
    failures += check(!exact.expert_a4_narrow, "the exact route keeps W4A16 experts' narrow calls exact");
    selection.paths = {FastPath::ExpertA4ResidualDecode};
    failures += check(selection.forward().expert_a4_narrow && selection.forward().expert_a4_terms == 0,
                      "expert-a4-residual-decode sets the narrow flag alone");
    failures += check(!selection.request_invariant(), "expert-a4-residual-decode couples a request to its round");
    selection.paths = {FastPath::ExpertA4Residual, FastPath::ExpertA4ResidualDecode};
    failures += check(selection.forward().expert_a4_narrow && selection.forward().expert_a4_terms == 2,
                      "expert-a4-residual-decode combines with expert-a4-residual");
    for (const auto kv : {KvCacheStorage::BFloat16, KvCacheStorage::Int8Group64, KvCacheStorage::Fp8E4M3Row256,
                          KvCacheStorage::Nvfp4Group16, KvCacheStorage::Fp8KeyNvfp4Value,
                          KvCacheStorage::Q4KeyVq2Value}) {
        for (const DenseKernels dense : {DenseKernels::Fp8Row, DenseKernels::Mxfp8}) {
            failures += check(!q::fast_path_qualified(FastPath::ExpertA4ResidualDecode, {dense, false, kv}),
                              "expert-a4-residual-decode is an unqualified candidate (--fast-path only)");
        }
    }

    // sampled-mtp-drafts acts on the MTP drafter only; gdn-f16-accumulate on every artifact's GDN
    // prefill, per call, so it keeps a request invariant.
    infernix::EngineOptions mtp = options;
    mtp.speculative.backend     = infernix::SpeculativeBackend::Mtp;
    failures += check(q::fast_path_applies(FastPath::SampledMtpDrafts, dense8, mtp) &&
                          !q::fast_path_applies(FastPath::SampledMtpDrafts, dense8, options),
                      "sampled-mtp-drafts applies with the MTP drafter only");
    for (const auto kv : {KvCacheStorage::BFloat16, KvCacheStorage::Int8Group64, KvCacheStorage::Fp8E4M3Row256,
                          KvCacheStorage::Nvfp4Group16, KvCacheStorage::Fp8KeyNvfp4Value,
                          KvCacheStorage::Q4KeyVq2Value}) {
        failures += check(q::fast_path_qualified(FastPath::SampledMtpDrafts, {DenseKernels::Q8, true, kv}),
                          "sampled-mtp-drafts is qualified on Dense8 with every KV format");
    }
    // The other Flash-Next configurations: IQ3_S (GGUF dense, 16-bit experts), the official FP8 (BF16
    // dense, 16-bit experts), recipe A (BF16 dense, 4-bit experts) and recipe C (FP8 dense).
    const DenseKernels kGgml = DenseKernels::Ggml;
    const DenseKernels kBf16 = DenseKernels::Bf16;
    for (const auto kv : {KvCacheStorage::BFloat16, KvCacheStorage::Int8Group64, KvCacheStorage::Fp8E4M3Row256,
                          KvCacheStorage::Nvfp4Group16, KvCacheStorage::Fp8KeyNvfp4Value,
                          KvCacheStorage::Q4KeyVq2Value}) {
        const FastPathConfiguration iq3s{kGgml, false, kv};
        const FastPathConfiguration fp8{kBf16, false, kv};
        const FastPathConfiguration recipe_a{kBf16, true, kv};
        // Sampled drafts change no logit: every configuration whose drafter they were timed on or by.
        for (const FastPathConfiguration& config : {iq3s, fp8, recipe_a, FastPathConfiguration{DenseKernels::Fp8Row, false, kv}}) {
            failures += check(q::fast_path_qualified(FastPath::SampledMtpDrafts, config),
                              "sampled-mtp-drafts is qualified on every Flash-Next configuration");
        }
        for (const FastPathConfiguration& config : {iq3s, fp8, recipe_a, FastPathConfiguration{DenseKernels::Fp8Row, false, kv}}) {
            for (const FastPath path : {FastPath::AdaptiveSpeculation, FastPath::FreeCacheResume, FastPath::Preemption}) {
                failures += check(q::fast_path_qualified(path, config),
                                  "the coupling paths are qualified on IQ3_S, FP8, recipe A and recipe C");
            }
        }
        // NVIDIA FP4-Local, both expert activation precisions: speculation and cache resume by its joint
        // gate, preemption by its increment.
        for (const bool a4 : {false, true}) {
            for (const FastPath path : {FastPath::AdaptiveSpeculation, FastPath::FreeCacheResume, FastPath::Preemption}) {
                failures += check(q::fast_path_qualified(path, {DenseKernels::Mxfp8, a4, kv}),
                                  "the coupling paths are qualified on NVIDIA FP4-Local");
            }
        }
        // FP16 GDN: faster on IQ3_S and FP8 prefill, not on Dense8's (IQ3_S with BF16 KV since it passed
        // its prefill gate against the precise reference).
        failures += check(q::fast_path_qualified(FastPath::GdnF16Accumulate, iq3s) &&
                              q::fast_path_qualified(FastPath::GdnF16Accumulate, fp8) &&
                              !q::fast_path_qualified(FastPath::GdnF16Accumulate, {DenseKernels::Q8, true, kv}),
                          "gdn-f16-accumulate is registered where it was measured faster and passed");
    }
    failures += check(exact.gdn_arithmetic == infernix::ops::GdnChunkArithmetic::Compensated,
                      "the exact route keeps the GDN prefill on its compensated arithmetic");
    selection.paths = {FastPath::GdnF16Accumulate};
    failures += check(q::fast_path_applies(FastPath::GdnF16Accumulate, recipe_c, options) &&
                          selection.forward().gdn_arithmetic == infernix::ops::GdnChunkArithmetic::Fp16Accumulate,
                      "gdn-f16-accumulate applies to every artifact and sets its Forward flag");
    failures += check(selection.request_invariant(), "gdn-f16-accumulate keeps a request invariant");

    // ggml-bf16-prefill acts on GGUF dense projections only, sets the BF16 route flag, and couples a
    // prompt's arithmetic to where its calls start.
    failures += check(q::fast_path_applies(FastPath::GgmlBf16Prefill, {kGgml, false, KvCacheStorage::Int8Group64}, options),
                      "ggml-bf16-prefill runs on GGUF dense weights");
    for (const DenseKernels dense : {DenseKernels::Q8, DenseKernels::Bf16, DenseKernels::Fp8Row}) {
        failures += check(!q::fast_path_applies(FastPath::GgmlBf16Prefill, {dense, false, KvCacheStorage::Int8Group64}, options),
                          "ggml-bf16-prefill has no route for non-GGUF dense weights");
    }
    failures += check(!infernix::ops::has_route(exact.prefill_routes, infernix::ops::LinearRoutes::GgmlBf16Wide),
                      "the exact route keeps GGUF projections exact");
    selection.paths = {FastPath::GgmlBf16Prefill};
    failures += check(selection.forward().prefill_routes == infernix::ops::LinearRoutes::GgmlBf16Wide &&
                          selection.forward().dense_routes == infernix::ops::LinearRoutes::Exact,
                      "ggml-bf16-prefill sets its route flag for prefill calls only");
    failures += check(!selection.request_invariant(), "ggml-bf16-prefill couples a prompt to its call boundaries");
    for (const auto kv : {KvCacheStorage::BFloat16, KvCacheStorage::Int8Group64, KvCacheStorage::Fp8E4M3Row256,
                          KvCacheStorage::Nvfp4Group16, KvCacheStorage::Fp8KeyNvfp4Value,
                          KvCacheStorage::Q4KeyVq2Value}) {
        failures += check(q::fast_path_qualified(FastPath::GgmlBf16Prefill, {kGgml, false, kv}),
                          "ggml-bf16-prefill is qualified on GGUF imports with every KV format");
    }

    // Two-row rounds are adaptive-speculation's with the MTP drafter and dflash2-pairs' with DFlash2,
    // each only with its drafter, so MTP's qualifications never select DFlash2 pairs. dflash2-pairs is
    // registered on every configuration, and it couples the rows of its rounds.
    infernix::EngineOptions dflash2 = options;
    dflash2.speculative.backend     = infernix::SpeculativeBackend::DFlash2;
    failures += check(q::fast_path_applies(FastPath::DFlash2Pairs, dense8, dflash2) &&
                          !q::fast_path_applies(FastPath::DFlash2Pairs, dense8, mtp) &&
                          !q::fast_path_applies(FastPath::DFlash2Pairs, dense8, options),
                      "dflash2-pairs applies with the DFlash2 drafter only");
    failures += check(!q::fast_path_applies(FastPath::AdaptiveSpeculation, dense8, dflash2),
                      "adaptive-speculation (MTP pairs) does not apply with the DFlash2 drafter");
    for (const auto kv : {KvCacheStorage::BFloat16, KvCacheStorage::Int8Group64, KvCacheStorage::Fp8E4M3Row256,
                          KvCacheStorage::Nvfp4Group16, KvCacheStorage::Fp8KeyNvfp4Value,
                          KvCacheStorage::Q4KeyVq2Value}) {
        for (const DenseKernels dense : {DenseKernels::Q8, DenseKernels::Bf16, DenseKernels::Fp8Row, DenseKernels::Ggml,
                                         DenseKernels::Mxfp8}) {
            // Every Flash-Next artifact's configuration (the owner's decision, 2026-10-24): Q8 with 4-bit
            // experts (Dense8), GGUF and FP8 with 16-bit (IQ3_S, recipe C), BF16 and MXFP8 with both.
            for (const bool a4 : {false, true}) {
                if (dense == DenseKernels::Fp8Row && a4) { continue; }
                if (dense == DenseKernels::Q8 && !a4) { continue; }
                if (dense == DenseKernels::Ggml && a4) { continue; }
                failures += check(q::fast_path_qualified(FastPath::DFlash2Pairs, {dense, a4, kv}),
                                  "dflash2-pairs is registered on " + q::describe({dense, a4, kv}));
            }
        }
    }
    selection.paths = {FastPath::DFlash2Pairs};
    failures += check(!selection.request_invariant(), "dflash2-pairs couples the rows of a two-row round");
    failures += check(infernix::parse_fast_path("dflash2-pairs") == FastPath::DFlash2Pairs, "dflash2-pairs parses");
    // mtp-rows is the several-row rounds' entry for the MTP drafter: it applies with MTP and two or more lanes only
    // (dflash2-rows is DFlash2's), and it couples the rows of its rounds.
    {
        infernix::EngineOptions mtp_lanes   = mtp;
        mtp_lanes.max_concurrency           = 4;
        infernix::EngineOptions mtp_one     = mtp;
        mtp_one.max_concurrency             = 1;
        infernix::EngineOptions dflash2_lanes = dflash2;
        dflash2_lanes.max_concurrency       = 4;
        failures += check(q::fast_path_applies(FastPath::MtpRows, dense8, mtp_lanes) &&
                              !q::fast_path_applies(FastPath::MtpRows, dense8, mtp_one) &&
                              !q::fast_path_applies(FastPath::MtpRows, dense8, dflash2_lanes),
                          "mtp-rows applies with the MTP drafter and several lanes only");
        failures += check(!q::fast_path_applies(FastPath::DFlash2Rows, dense8, mtp_lanes),
                          "dflash2-rows does not apply with the MTP drafter");
        selection.paths = {FastPath::MtpRows};
        failures += check(!selection.request_invariant(), "mtp-rows couples the rows of its rounds");
        failures += check(infernix::parse_fast_path("mtp-rows") == FastPath::MtpRows, "mtp-rows parses");
    }
    // prefill-groups acts with several lanes only (a group is two or more prompts) and couples a grouped prompt's
    // expert jobs to the other prompts'.
    infernix::EngineOptions lanes = options;
    lanes.max_concurrency         = 4;
    infernix::EngineOptions one   = options;
    one.max_concurrency           = 1;
    failures += check(q::fast_path_applies(FastPath::PrefillGroups, dense8, lanes) &&
                          !q::fast_path_applies(FastPath::PrefillGroups, dense8, one),
                      "prefill-groups applies with two or more lanes only");
    for (const auto kv : {KvCacheStorage::BFloat16, KvCacheStorage::Int8Group64, KvCacheStorage::Fp8E4M3Row256,
                          KvCacheStorage::Nvfp4Group16, KvCacheStorage::Fp8KeyNvfp4Value,
                          KvCacheStorage::Q4KeyVq2Value}) {
        // Registered where it was timed: QAD Dense8's configuration (MXFP8 dense, 4-bit experts), every format.
        failures += check(q::fast_path_qualified(FastPath::PrefillGroups, {DenseKernels::Mxfp8, true, kv}) &&
                              !q::fast_path_qualified(FastPath::PrefillGroups, {DenseKernels::Q8, true, kv}) &&
                              !q::fast_path_qualified(FastPath::PrefillGroups, {DenseKernels::Mxfp8, false, kv}) &&
                              !q::fast_path_qualified(FastPath::PrefillGroups, {DenseKernels::Fp8Row, false, kv}),
                          "prefill-groups is registered on MXFP8 dense with 4-bit experts only, " +
                              q::describe({DenseKernels::Mxfp8, true, kv}));
    }
    selection.paths = {FastPath::PrefillGroups};
    failures += check(!selection.request_invariant(), "prefill-groups couples the prompts of a group");
    failures += check(infernix::parse_fast_path("prefill-groups") == FastPath::PrefillGroups, "prefill-groups parses");
    // f16-accumulate-prefill acts on the 8-bit-code dense projections (recipe C's row FP8, FP4-Local's
    // MXFP8, Dense8's Q8) only, sets its route flag, couples a prompt to its call boundaries, and is
    // qualified only where it measured faster (FP4-Local, INT8 KV; the owner's decision, 2026-10-25) and on the
    // KV formats below INT8's precision (the owner's decision, 2026-11-01).
    for (const DenseKernels dense : {DenseKernels::Fp8Row, DenseKernels::Mxfp8}) {
        failures += check(q::fast_path_applies(FastPath::F16AccumulatePrefill, {dense, false, KvCacheStorage::Int8Group64},
                                               options),
                          "f16-accumulate-prefill runs on FP8 and MXFP8 dense weights");
    }
    for (const DenseKernels dense : {DenseKernels::Bf16, DenseKernels::Ggml, DenseKernels::Nvfp4, DenseKernels::Q8}) {
        failures += check(!q::fast_path_applies(FastPath::F16AccumulatePrefill, {dense, false, KvCacheStorage::Int8Group64},
                                                options),
                          "f16-accumulate-prefill has no route for 16-bit, GGUF or Q8 dense weights");
    }
    failures += check(!infernix::ops::has_route(exact.prefill_routes, infernix::ops::LinearRoutes::F16Accumulate),
                      "the exact route keeps FP8 and MXFP8 projections exact");
    selection.paths = {FastPath::F16AccumulatePrefill};
    failures += check(selection.forward().prefill_routes == infernix::ops::LinearRoutes::F16Accumulate &&
                          selection.forward().dense_routes == infernix::ops::LinearRoutes::Exact,
                      "f16-accumulate-prefill sets its route flag for prefill calls only");
    failures += check(!selection.request_invariant(), "f16-accumulate-prefill couples a prompt to its call boundaries");
    for (const DenseKernels dense : {DenseKernels::Fp8Row, DenseKernels::Mxfp8}) {
        for (const bool a4 : {false, true}) {
            for (const auto kv : {KvCacheStorage::BFloat16, KvCacheStorage::Int8Group64, KvCacheStorage::Fp8E4M3Row256,
                                  KvCacheStorage::Nvfp4Group16, KvCacheStorage::Fp8KeyNvfp4Value,
                                  KvCacheStorage::Q4KeyVq2Value}) {
                const bool measured = dense == DenseKernels::Mxfp8 && kv != KvCacheStorage::BFloat16;
                failures += check(q::fast_path_qualified(FastPath::F16AccumulatePrefill, {dense, a4, kv}) == measured,
                                  "f16-accumulate-prefill is qualified on FP4-Local (16- and 4-bit expert activations) "
                                  "with INT8 KV and below only");
            }
        }
    }

    // screened-lm-head screens generation's BF16 and 8-bit heads (a GGUF head has no exact rescore), is
    // qualified only where it measured faster (FP4-Local, INT8 KV; the owner's decision, 2026-10-25; its 4-bit expert
    // activations since 2026-11-02) and on the KV formats below INT8's precision (2026-11-01), couples a request to
    // the rows of its rounds, and changes no Forward flag (the Program decides it per round).
    for (const DenseKernels dense : {DenseKernels::Q8, DenseKernels::Bf16, DenseKernels::Fp8Row, DenseKernels::Mxfp8}) {
        failures += check(q::fast_path_applies(FastPath::ScreenedLmHead, {dense, false, KvCacheStorage::Int8Group64}, options),
                          "screened-lm-head applies to generation with a non-GGUF head");
    }
    failures += check(!q::fast_path_applies(FastPath::ScreenedLmHead, {kGgml, false, KvCacheStorage::Int8Group64}, options),
                      "screened-lm-head has no exact rescore for a GGUF head");
    {
        infernix::EngineOptions scoring;
        scoring.purpose = infernix::EnginePurpose::CausalScoring;
        failures += check(!q::fast_path_applies(FastPath::ScreenedLmHead, dense8, scoring),
                          "screened-lm-head does not apply to causal scoring");
    }
    for (const DenseKernels dense : {DenseKernels::Q8, DenseKernels::Bf16, DenseKernels::Fp8Row, DenseKernels::Mxfp8}) {
        for (const bool a4 : {false, true}) {
            for (const auto kv : {KvCacheStorage::BFloat16, KvCacheStorage::Int8Group64, KvCacheStorage::Fp8E4M3Row256,
                                  KvCacheStorage::Nvfp4Group16, KvCacheStorage::Fp8KeyNvfp4Value,
                                  KvCacheStorage::Q4KeyVq2Value}) {
                // NVIDIA NVFP4 Dense8 (Q8 dense, 4-bit expert activations, its screen fitted at load) since 2026-12-14.
                const bool measured = (dense == DenseKernels::Mxfp8 || (dense == DenseKernels::Q8 && a4)) &&
                                      kv != KvCacheStorage::BFloat16;
                failures += check(q::fast_path_qualified(FastPath::ScreenedLmHead, {dense, a4, kv}) == measured,
                                  "screened-lm-head is qualified on FP4-Local (16- and 4-bit expert activations) and "
                                  "NVIDIA NVFP4 Dense8 with INT8 KV and below only");
            }
        }
    }
    selection.paths = {FastPath::ScreenedLmHead};
    failures += check(!selection.request_invariant(), "screened-lm-head couples a request to its rounds' rows");
    failures += check(selection.forward().dense_routes == infernix::ops::LinearRoutes::Exact,
                      "screened-lm-head sets no dense route");
    failures += check(infernix::parse_fast_path("screened-lm-head") == FastPath::ScreenedLmHead,
                      "screened-lm-head parses");

    // fp16-gdn-state applies to every artifact (36 GDN layers each), is qualified nowhere, keeps a request
    // invariant (its roundings follow the request's own calls) and sets no Forward flag (the Program's
    // state pool carries it).
    for (const DenseKernels dense : {DenseKernels::Q8, DenseKernels::Bf16, DenseKernels::Fp8Row, DenseKernels::Mxfp8,
                                     DenseKernels::Ggml, DenseKernels::Nvfp4}) {
        failures += check(q::fast_path_applies(FastPath::Fp16GdnState, {dense, false, KvCacheStorage::Int8Group64}, options) &&
                              !q::fast_path_qualified(FastPath::Fp16GdnState, {dense, false, KvCacheStorage::Int8Group64}),
                          "fp16-gdn-state is an unqualified candidate on every artifact");
    }
    selection.paths = {FastPath::Fp16GdnState};
    failures += check(selection.request_invariant(), "fp16-gdn-state coupled requests");
    failures += check(selection.forward().dense_routes == infernix::ops::LinearRoutes::Exact,
                      "fp16-gdn-state sets a dense route");
    failures += check(infernix::parse_fast_path("fp16-gdn-state") == FastPath::Fp16GdnState, "fp16-gdn-state parses");

    // block-verification: DFlash2 and MTP chains (the program accepts them through the sparse rule),
    // unqualified, and a row's acceptance reads only that row.
    {
        infernix::EngineOptions dflash2 = options;
        dflash2.speculative.backend     = infernix::SpeculativeBackend::DFlash2;
        infernix::EngineOptions mtp     = options;
        mtp.speculative.backend         = infernix::SpeculativeBackend::Mtp;
        infernix::EngineOptions none    = options;
        none.speculative.backend        = infernix::SpeculativeBackend::None;
        const FastPathConfiguration dense{DenseKernels::Q8, false, KvCacheStorage::Int8Group64};
        failures += check(q::fast_path_applies(FastPath::BlockVerification, dense, dflash2) &&
                              q::fast_path_applies(FastPath::BlockVerification, dense, mtp) &&
                              !q::fast_path_applies(FastPath::BlockVerification, dense, none) &&
                              !q::fast_path_qualified(FastPath::BlockVerification, dense),
                          "block-verification is an unqualified candidate on drafted chains");
        selection.paths = {FastPath::BlockVerification};
        failures += check(selection.request_invariant(), "block-verification coupled requests");
    }

    // --a8-activations' routes (A8Routes): decode routes on a GGUF import's dense projections and on GGUF and
    // NVFP4 W4A16 experts (not W4A4 or block-FP8 ones, nor beside expert-a4-residual-decode's two A4 terms),
    // prefill routes on GGUF and MXFP8 dense projections and on the same experts (whose wide route needs the
    // narrow one); an artifact with none of them refuses the flag.
    {
        using infernix::ops::LinearRoutes;
        const auto routes = [](DenseKernels dense, bool a4, QType experts, std::size_t ggml_projections,
                               bool a4_narrow = false) {
            return q::a8_activation_routes({dense, a4, KvCacheStorage::Int8Group64}, experts, ggml_projections,
                                           a4_narrow);
        };
        const q::A8Routes iq3s = routes(kGgml, false, QType::GGML_IQ3_S, 120);
        failures += check(iq3s.ggml_projections == 120 && iq3s.ggml_dense && iq3s.ggml_experts &&
                              iq3s.ggml_dense_prefill && iq3s.experts_prefill && !iq3s.nvfp4_experts &&
                              !iq3s.mxfp8_dense,
                          "a GGUF import takes its dense projections' and experts' decode and prefill routes");
        const q::A8Routes fp4_local = routes(DenseKernels::Mxfp8, false, QType::NVFP4_MUL, 0);
        failures += check(fp4_local.nvfp4_experts && fp4_local.experts_prefill && fp4_local.mxfp8_dense &&
                              !fp4_local.ggml_experts && !fp4_local.ggml_dense && !fp4_local.ggml_dense_prefill,
                          "FP4-Local takes its W4A16 experts' decode and prefill routes and its MXFP8 dense prefill route");
        const q::A8Routes fp4_local_a4 = routes(DenseKernels::Mxfp8, true, QType::NVFP4_MUL, 0);
        failures += check(fp4_local_a4.any() && !fp4_local_a4.nvfp4_experts && !fp4_local_a4.experts_prefill &&
                              fp4_local_a4.mxfp8_dense,
                          "FP4-Local with 4-bit expert activations takes the MXFP8 prefill route only");
        const q::A8Routes recipe_c_a8 = routes(DenseKernels::Fp8Row, false, QType::NVFP4_MUL, 0);
        failures += check(recipe_c_a8.nvfp4_experts && recipe_c_a8.experts_prefill && !recipe_c_a8.mxfp8_dense,
                          "recipe C takes its W4A16 experts' routes (its FP8 dense prefill is fp8-a8-pair's)");
        failures += check(!routes(DenseKernels::Fp8Row, false, QType::NVFP4_MUL, 0, true).any(),
                          "expert-a4-residual-decode's two A4 terms keep the W4A16 experts' narrow calls, and so "
                          "their wide calls off the 8-bit route");
        struct Refused {
            DenseKernels dense;
            bool a4;
            QType experts;
        };
        for (const Refused& refused : {Refused{DenseKernels::Q8, true, QType::NVFP4_MUL},
                                       Refused{kBf16, false, QType::FP8_E4M3FN_B128},
                                       Refused{kBf16, true, QType::NVFP4_MUL}}) {
            failures += check(!routes(refused.dense, refused.a4, refused.experts, 0).any(),
                              "Dense8 and recipe A on their 4-bit expert route, and the official FP8 import, have no "
                              "8-bit activation route");
        }
        // Under --a8-activations, Dense8's and recipe A's W4A4 banks load as 16-bit banks (parse_config), whose
        // 8-bit route they then take; their Q8 and BF16 dense projections keep their routes.
        const q::A8Routes dense8_a16 = routes(DenseKernels::Q8, false, QType::NVFP4_MUL, 0);
        failures += check(dense8_a16.nvfp4_experts && dense8_a16.experts_prefill && !dense8_a16.mxfp8_dense &&
                              !dense8_a16.ggml_dense && !dense8_a16.ggml_dense_prefill,
                          "Dense8 with 16-bit expert banks takes their experts' 8-bit decode and prefill routes only");
        // The decode flags; the MXFP8 pair replaces f16-accumulate-prefill, in prefill calls only.
        auto fp4_local_fast =
            q::FastPathSelection{.configuration = {DenseKernels::Mxfp8, false, KvCacheStorage::Int8Group64},
                                 .paths         = {FastPath::F16AccumulatePrefill}}
                .forward();
        fp4_local.apply(fp4_local_fast);
        failures += check(fp4_local_fast.prefill_routes == LinearRoutes::Fp8A8PairBlock32 &&
                              fp4_local_fast.dense_routes == LinearRoutes::Exact && fp4_local_fast.a8_experts &&
                              fp4_local_fast.a8_experts_wide,
                          "--a8-activations on FP4-Local: the block32 pair in place of the FP16 prefill route");
        auto iq3s_fast = q::FastPathSelection{.configuration = {kGgml, false, KvCacheStorage::Int8Group64},
                                              .paths         = {FastPath::GgmlBf16Prefill}}
                             .forward();
        iq3s.apply(iq3s_fast);
        failures += check(iq3s_fast.dense_routes == LinearRoutes::GgmlA8 &&
                              iq3s_fast.prefill_routes == (LinearRoutes::GgmlBf16Wide | LinearRoutes::GgmlA8Wide) &&
                              iq3s_fast.a8_experts && iq3s_fast.a8_experts_wide,
                          "--a8-activations on a GGUF import: GgmlA8 on every call, GgmlA8Wide (ahead of the BF16 "
                          "tiles) on prefill calls, the experts' 8-bit routes");
        failures += check(iq3s.decode_routes() && fp4_local.decode_routes() && recipe_c_a8.decode_routes() &&
                              !fp4_local_a4.decode_routes(),
                          "a decode route: the GGUF and W4A16 experts' (and dense) 8-bit routes; none with MXFP8 alone");
        failures += check(fp4_local_a4.describe().find("decode and verification: none") != std::string::npos &&
                              recipe_c_a8.describe().find("prefill: the routed experts") != std::string::npos,
                          "the startup line names what takes 8-bit activations in decode and in prefill");
    }

    // The selection from a model's configuration: the stored formats the loader records (TextConfig), so a start
    // and Engine::plan refuse a candidate or --a8-activations before any weight is read.
    {
        const auto model = [](QType dense, bool a16_experts, QType experts, std::uint32_t ggml_projections) {
            q::Config out;
            out.text.hidden_size      = 2560; // Qwen3.8-Flash-Next, whose geometry the registry qualifies
            out.text.dense_format     = dense;
            out.text.moe.a16_experts  = a16_experts;
            out.text.expert_format    = experts;
            out.text.ggml_projections = ggml_projections;
            return out;
        };
        const auto refusal = [](const q::Config& config, const infernix::EngineOptions& asked) {
            try {
                (void)q::select_fast_paths(config, false, asked);
            } catch (const std::invalid_argument& error) { return std::string(error.what()); }
            return std::string();
        };
        infernix::EngineOptions int8 = options;
        int8.kv_cache                = KvCacheStorage::Int8Group64;
        const q::Config gguf_import  = model(QType::GGML_IQ3_S, true, QType::GGML_IQ3_S, 160);
        const q::Config fp8_import   = model(QType::BF16, true, QType::FP8_E4M3FN_B128, 0);
        const q::Config fp4_local    = model(QType::FP8_E4M3FN_G32_E8M0, true, QType::NVFP4_MUL, 0);
        const q::Config nvfp4_dense8 = model(QType::Q8_G32_FP16, false, QType::NVFP4_MUL, 0);
        failures += check(q::fast_path_configuration(gguf_import, int8) ==
                                  FastPathConfiguration{kGgml, false, KvCacheStorage::Int8Group64} &&
                              q::fast_path_configuration(nvfp4_dense8, int8) ==
                                  FastPathConfiguration{DenseKernels::Q8, true, KvCacheStorage::Int8Group64},
                          "the configuration is the stored dense format's family and the experts' activations");
        infernix::EngineOptions packed = options;
        packed.kv_cache                = KvCacheStorage::Bf16Packed;
        failures += check(q::fast_path_configuration(fp4_local, packed).kv == KvCacheStorage::BFloat16,
                          "packed BF16 KV is qualified as bf16");
        infernix::EngineOptions q8_sliced = int8;
        q8_sliced.fast_path_candidates    = {FastPath::Q8SlicedK};
        failures += check(refusal(nvfp4_dense8, q8_sliced).empty() &&
                              q::select_fast_paths(nvfp4_dense8, false, q8_sliced).selected(FastPath::Q8SlicedK),
                          "a candidate that applies is selected");
        failures += check(refusal(gguf_import, q8_sliced).find("does not apply to GGUF dense") != std::string::npos,
                          "a candidate that does not apply is refused, naming the configuration");
        // Qualifications are per geometry: Qwen4-35B-A3B (hidden 2048, 16-bit expert activations) has the
        // request-coupling paths and one kernel path, expert-a4-residual (its prompt experts' two terms); its other
        // kernels are the exact counterparts (a kernel candidate still applies by its kernels, for qualification runs);
        // a 2,048-wide configuration nothing registered selects nothing.
        q::Config qwen4_35b        = model(QType::Q8_G32_FP16, true, QType::NVFP4_MUL, 0);
        qwen4_35b.text.hidden_size = 2048;
        q::Config qwen4_35b_exact  = model(QType::BF16, true, QType::NVFP4_MUL, 0);
        qwen4_35b_exact.text.hidden_size = 2048;
        {
            infernix::EngineOptions served = int8;
            served.max_concurrency         = 4;
            served.context_cache.enabled   = true;
            infernix::EngineOptions dflash2 = served, mtp = served;
            dflash2.speculative.backend     = infernix::SpeculativeBackend::DFlash2;
            mtp.speculative.backend         = infernix::SpeculativeBackend::Mtp;
            for (const q::Config* config : {&qwen4_35b, &qwen4_35b_exact}) {
                // Both artifacts' prompt experts take expert-a4-residual-3 (owner's rule, 12-06) and both take
                // screened-lm-head (Dense8's Q8 head's screen, the bit-exact artifact's BF16 head's); Dense8 also takes
                // q8-dual-int8 (its Q8 dense), the bit-exact artifact has no Q8 projections.
                const bool dense8 = config == &qwen4_35b;
                const std::size_t dense8_paths = dense8 ? 2 : 1; // q8-dual-int8 (Dense8), expert-a4-residual-3
                const q::FastPathSelection with_dflash2 = q::select_fast_paths(*config, true, dflash2);
                const q::FastPathSelection with_mtp     = q::select_fast_paths(*config, true, mtp);
                failures += check(with_dflash2.selected(FastPath::DFlash2Pairs) &&
                                      with_dflash2.selected(FastPath::DFlash2Rows) &&
                                      with_dflash2.selected(FastPath::FreeCacheResume) &&
                                      with_dflash2.selected(FastPath::Preemption) &&
                                      with_mtp.selected(FastPath::AdaptiveSpeculation) &&
                                      !with_mtp.selected(FastPath::DFlash2Rows) &&
                                      with_mtp.selected(FastPath::MtpRows) &&
                                      !with_dflash2.selected(FastPath::MtpRows) &&
                                      !with_dflash2.selected(FastPath::ExpertA4Residual) &&
                                      !with_mtp.selected(FastPath::ExpertA4Residual) &&
                                      with_dflash2.selected(FastPath::ExpertA4Residual3) &&
                                      with_mtp.selected(FastPath::ExpertA4Residual3) &&
                                      with_dflash2.selected(FastPath::RouterMma) &&
                                      with_dflash2.selected(FastPath::QsaPrepareFused) &&
                                      !with_dflash2.selected(FastPath::Q8SlicedK) &&
                                      !with_dflash2.selected(FastPath::GdnF16Accumulate) &&
                                      with_dflash2.selected(FastPath::Q8DualInt8) == dense8 &&
                                      with_dflash2.selected(FastPath::ScreenedLmHead) &&
                                      with_mtp.paths.size() == 7 + dense8_paths &&
                                      with_dflash2.paths.size() == 7 + dense8_paths,
                                  "Qwen4-35B-A3B selects the request-coupling paths (dflash2-rows with DFlash2, mtp-rows with MTP) and the "
                                  "kernel paths screened-lm-head, q8-dual-int8 (Dense8), expert-a4-residual-3, "
                                  "router-mma and qsa-prepare-fused");
                // Without the bound screen (an artifact converted without --screen-heads) the head stays exact.
                failures += check(!q::select_fast_paths(*config, false, dflash2).selected(FastPath::ScreenedLmHead),
                                  "Qwen4-35B-A3B's screened-lm-head needs the head's screen");
                failures += check(with_dflash2.forward().expert_a4_terms == 3 &&
                                      with_dflash2.forward().expert_a4_h_terms == 3 &&
                                      !with_dflash2.forward().expert_a4_narrow,
                                  "Qwen4-35B-A3B's prompt experts take three A4 terms on both NVFP4 artifacts; decode has "
                                  "no A4 form");
                // --a8-activations: its own two-term prompt route (A8Routes) in place of Dense8's registered three
                // terms; a candidate keeps three.
                infernix::EngineOptions a8 = dflash2;
                a8.a8_activations          = true;
                const q::FastPathSelection with_a8 = q::select_fast_paths(*config, true, a8);
                auto a8_flags                      = with_a8.forward();
                q::a8_activation_routes(*config, with_a8).apply(a8_flags);
                infernix::EngineOptions a8_three = a8;
                a8_three.fast_path_candidates    = {FastPath::ExpertA4Residual3};
                const q::FastPathSelection with_a8_three = q::select_fast_paths(*config, true, a8_three);
                auto a8_three_flags                      = with_a8_three.forward();
                q::a8_activation_routes(*config, with_a8_three).apply(a8_three_flags);
                failures += check(!with_a8.selected(FastPath::ExpertA4Residual3) && a8_flags.expert_a4_terms == 2 &&
                                      with_a8.paths.size() + 1 == with_dflash2.paths.size() &&
                                      with_a8_three.selected(FastPath::ExpertA4Residual3) &&
                                      a8_three_flags.expert_a4_terms == 3,
                                  "--a8-activations takes two A4 terms on Qwen4-35B-A3B, three only as a candidate");
                // `--fast-path expert-a4-residual` asks for two terms: Dense8's registered three step aside.
                infernix::EngineOptions two = dflash2;
                two.fast_path_candidates    = {FastPath::ExpertA4Residual};
                const q::FastPathSelection with_two = q::select_fast_paths(*config, true, two);
                failures += check(with_two.selected(FastPath::ExpertA4Residual) &&
                                      !with_two.selected(FastPath::ExpertA4Residual3) &&
                                      with_two.forward().expert_a4_terms == 2,
                                  "a --fast-path expert-a4-residual request takes two A4 terms on Qwen4-35B-A3B");
                // `--fast-path expert-a4-residual-3h2`: three x terms and two h terms, in place of the registered three
                // terms, under --a8-activations too; never selected unasked.
                infernix::EngineOptions h2 = dflash2, a8_h2 = a8;
                h2.fast_path_candidates    = {FastPath::ExpertA4Residual3H2};
                a8_h2.fast_path_candidates = {FastPath::ExpertA4Residual3H2};
                const q::FastPathSelection with_h2    = q::select_fast_paths(*config, true, h2);
                const q::FastPathSelection with_a8_h2 = q::select_fast_paths(*config, true, a8_h2);
                auto a8_h2_flags                      = with_a8_h2.forward();
                q::a8_activation_routes(*config, with_a8_h2).apply(a8_h2_flags);
                failures += check(with_h2.selected(FastPath::ExpertA4Residual3H2) &&
                                      !with_h2.selected(FastPath::ExpertA4Residual3) &&
                                      with_h2.forward().expert_a4_terms == 3 && with_h2.forward().expert_a4_h_terms == 2 &&
                                      a8_h2_flags.expert_a4_terms == 3 && a8_h2_flags.expert_a4_h_terms == 2 &&
                                      !with_dflash2.selected(FastPath::ExpertA4Residual3H2) &&
                                      a8_flags.expert_a4_h_terms == 2,
                                  "a --fast-path expert-a4-residual-3h2 request takes three x and two h A4 terms on "
                                  "Qwen4-35B-A3B, --a8-activations included; it is never selected unasked");
                // --a16-activations: the 16-bit class (owner, 2026-12-12; design §9.4, row 8a). The three-term prompt
                // experts (16-bit error in less time) stay registered and every other path with them; the lossier A4
                // routes (two terms, three x with two h) neither apply nor are selected, and asking for one is refused,
                // naming the option; --no-fast-path expert-a4-residual-3 gives the prompt experts 16-bit activations;
                // --reproducible selects nothing (exact A16 everywhere).
                infernix::EngineOptions a16 = dflash2;
                a16.expert_a16_activations  = true;
                const q::FastPathSelection with_a16 = q::select_fast_paths(*config, true, a16);
                failures += check(!q::fast_path_applies(FastPath::ExpertA4Residual, with_a16.configuration, a16) &&
                                      q::fast_path_applies(FastPath::ExpertA4Residual3, with_a16.configuration, a16) &&
                                      !q::fast_path_applies(FastPath::ExpertA4Residual3H2, with_a16.configuration, a16) &&
                                      !with_a16.selected(FastPath::ExpertA4Residual) &&
                                      with_a16.paths == with_dflash2.paths && with_a16.forward().expert_a4_terms == 3 &&
                                      with_a16.forward().expert_a4_h_terms == 3 && !with_a16.forward().expert_a4_narrow,
                                  "--a16-activations keeps Qwen4-35B-A3B's 16-bit-class paths: the default's, three A4 "
                                  "prompt-expert terms among them");
                for (const FastPath a4_route : {FastPath::ExpertA4Residual, FastPath::ExpertA4Residual3H2}) {
                    infernix::EngineOptions asked = a16;
                    asked.fast_path_candidates    = {a4_route};
                    failures += check(refusal(*config, asked).find("--a16-activations") != std::string::npos,
                                      "a lossier A4-residual candidate beside --a16-activations is refused, naming the "
                                      "option");
                }
                infernix::EngineOptions a16_without_three = a16;
                a16_without_three.fast_path_exclusions    = {FastPath::ExpertA4Residual3};
                const q::FastPathSelection a16_prompts    = q::select_fast_paths(*config, true, a16_without_three);
                failures += check(!a16_prompts.selected(FastPath::ExpertA4Residual3) &&
                                      a16_prompts.forward().expert_a4_terms == 0 &&
                                      a16_prompts.paths.size() + 1 == with_dflash2.paths.size(),
                                  "--no-fast-path expert-a4-residual-3 beside --a16-activations gives the prompt experts "
                                  "16-bit activations and keeps every other path");
                infernix::EngineOptions a16_reproducible = a16;
                a16_reproducible.fast_paths              = false;
                const q::FastPathSelection reproducible = q::select_fast_paths(*config, true, a16_reproducible);
                failures += check(reproducible.paths.empty() && reproducible.forward().expert_a4_terms == 0,
                                  "--reproducible with --a16-activations selects no path (exact A16 everywhere)");
            }
            // dflash2-rows is registered at Qwen4-35B-A3B's 2,048 only: Flash-Next's configurations keep two-row rounds.
            infernix::EngineOptions flash_dflash2 = served;
            flash_dflash2.speculative.backend     = infernix::SpeculativeBackend::DFlash2;
            const q::Config flash_dense8          = model(QType::Q8_G32_FP16, false, QType::NVFP4_MUL, 0);
            const q::FastPathSelection flash      = q::select_fast_paths(flash_dense8, true, flash_dflash2);
            failures += check(flash.selected(FastPath::DFlash2Pairs) && !flash.selected(FastPath::DFlash2Rows),
                              "Flash-Next keeps dflash2-pairs and does not select dflash2-rows");
            // mtp-rows, unlike dflash2-rows, is registered on Flash-Next (owner, 2026-12-08) beside adaptive-speculation.
            infernix::EngineOptions flash_mtp = served;
            flash_mtp.speculative.backend     = infernix::SpeculativeBackend::Mtp;
            const q::FastPathSelection flash_with_mtp = q::select_fast_paths(flash_dense8, true, flash_mtp);
            failures += check(flash_with_mtp.selected(FastPath::AdaptiveSpeculation) &&
                                  flash_with_mtp.selected(FastPath::MtpRows),
                              "Flash-Next selects mtp-rows with MTP");
        }
        // Qwen4-35B-A3B Dense8 with --expert-a4-activations: W4A4 prompt calls on 16-bit banks (MoeConfig::a4_prompts),
        // whose decode and verification are the 16-bit configuration's, so it selects that configuration's paths but
        // the registered three-term prompt experts (its prompt experts run W4A4).
        {
            q::Config q35_prompt_a4         = qwen4_35b;
            q35_prompt_a4.text.moe.a4_prompts = true;
            infernix::EngineOptions served   = int8;
            served.max_concurrency           = 4;
            served.context_cache.enabled     = true;
            served.speculative.backend       = infernix::SpeculativeBackend::DFlash2;
            for (const infernix::EngineOptions& asked : {int8, served}) {
                const q::FastPathSelection prompt_a4 = q::select_fast_paths(q35_prompt_a4, true, asked);
                const q::FastPathSelection a16       = q::select_fast_paths(qwen4_35b, true, asked);
                std::vector<FastPath> a16_but_three = a16.paths;
                std::erase(a16_but_three, FastPath::ExpertA4Residual3);
                failures += check(!prompt_a4.configuration.a4_experts && a16.selected(FastPath::ExpertA4Residual3) &&
                                      prompt_a4.paths == a16_but_three && prompt_a4.selected(FastPath::Q8DualInt8) &&
                                      prompt_a4.forward().expert_a4_terms == 0,
                                  "Qwen4-35B-A3B's W4A4 prompt calls keep the 16-bit configuration and its paths but "
                                  "expert-a4-residual-3");
            }
            // The option's prompts take --a8-activations' 8-bit dense routes on Dense8's Q8 projections (one int8 code
            // per value, ahead of q8-dual-int8's two) and Q8 hyper-connection mixers, and nothing else; the bit-exact
            // artifact (BF16 dense) and the 16-bit default take none.
            const q::FastPathSelection selected = q::select_fast_paths(q35_prompt_a4, true, int8);
            const q::A8Routes dense             = q::a4_prompt_dense_routes(q35_prompt_a4, selected.configuration);
            infernix::models::qwen4::execution::ForwardFastPaths flags = selected.forward();
            dense.apply(flags);
            q::Config bitexact_prompt_a4         = qwen4_35b_exact;
            bitexact_prompt_a4.text.moe.a4_prompts = true;
            failures += check(dense.q8_dense_prefill && dense.hc_prefill && !dense.a4r_experts_prefill &&
                                  !dense.nvfp4_experts && !dense.mxfp8_dense && !dense.fp8_experts_wide &&
                                  infernix::ops::has_route(flags.prefill_routes, infernix::ops::LinearRoutes::Q8Int8) &&
                                  flags.a8_hc_prefill && !flags.a8_experts && !dense.qsa_parent_q8 && !flags.qsa_parent_q8 &&
                                  !q::a4_prompt_dense_routes(bitexact_prompt_a4,
                                                             q::select_fast_paths(bitexact_prompt_a4, true, int8).configuration)
                                       .any() &&
                                  !q::a4_prompt_dense_routes(qwen4_35b, q::select_fast_paths(qwen4_35b, true, int8).configuration)
                                       .any(),
                              "--expert-a4-activations takes the 8-bit dense and mixer prompt routes on Dense8 alone");
        }
        {
            // Check kernel applicability on synthetic widths too. Nano added a 3072-wide
            // screen to the shared Op. This check does not qualify a new Qwen4 model.
            infernix::EngineOptions screened = int8;
            screened.fast_path_candidates    = {FastPath::ScreenedLmHead};
            q::Config shared_width           = nvfp4_dense8;
            shared_width.text.hidden_size    = 3072;
            q::Config other_width            = nvfp4_dense8;
            other_width.text.hidden_size     = 4096;
            failures += check(refusal(qwen4_35b, screened).empty() && refusal(nvfp4_dense8, screened).empty() &&
                                  refusal(shared_width, screened).empty() &&
                                  refusal(other_width, screened).find("does not apply") != std::string::npos,
                              "screened-lm-head applies at the screen kernels' head widths only");
            screened.fast_path_candidates = {FastPath::Bf16PromptMma};
            failures += check(refusal(shared_width, screened).find("does not apply") != std::string::npos,
                              "a shared screen width cannot enable Nano prompt projections on Qwen4");
        }
        // Its NVFP4 experts have no qualified W4A8 route (Flash-Next's 2,560-wide experts only); --a8-activations takes
        // the Dense8 35B's wide Q8 dense projections in prefill (one int8 limb, ahead of q8-dual-int8's two) and, on
        // either 35B NVFP4 artifact, the experts' prompt calls on expert-a4-residual's two A4 terms where no fast path
        // gave them terms; nothing on Flash-Next's Q8 dense.
        {
            const q::Config flash_a16 = model(QType::Q8_G32_FP16, true, QType::NVFP4_MUL, 0); // 16-bit expert inputs
            q::Config q35_a16         = flash_a16;
            q35_a16.text.hidden_size  = 2048;
            q::Config bitexact        = model(QType::BF16, true, QType::NVFP4_MUL, 0);
            bitexact.text.hidden_size = 2048;
            const q::A8Routes flash   = q::a8_activation_routes(flash_a16, q::select_fast_paths(flash_a16, false, int8));
            const q::A8Routes q35     = q::a8_activation_routes(q35_a16, q::select_fast_paths(q35_a16, false, int8));
            const q::FastPathSelection bitexact_paths = q::select_fast_paths(bitexact, false, int8);
            const q::A8Routes bx      = q::a8_activation_routes(bitexact, bitexact_paths);
            failures += check(flash.nvfp4_experts && !q35.nvfp4_experts && !flash.q8_dense_prefill &&
                                  q35.q8_dense_prefill && q35.any() && !flash.a4r_experts_prefill &&
                                  q35.a4r_experts_prefill && bx.a4r_experts_prefill && !bx.q8_dense_prefill &&
                                  !bx.nvfp4_experts,
                              "the W4A16 experts' 8-bit route is Flash-Next's geometry only; the 35B's Q8 dense prefill "
                              "(Dense8) and two-term prompt experts (both artifacts)");
            infernix::models::qwen4::execution::ForwardFastPaths flags;
            q35.apply(flags);
            failures += check(infernix::ops::has_route(flags.prefill_routes, infernix::ops::LinearRoutes::Q8Int8) &&
                                  !infernix::ops::has_route(flags.dense_routes, infernix::ops::LinearRoutes::Q8Int8),
                              "the 35B's Q8 int8 route is a prefill route");
            // The Engine gives an --a8-activations without a decode route the default's decode scheduling (the shared
            // expert's early fork): both 35B artifacts' routes are prompt routes, Flash-Next's experts decode on theirs.
            failures += check(!q35.decode_routes() && !bx.decode_routes() && flash.decode_routes(),
                              "--a8-activations has no decode route on the 35B, its experts' on Flash-Next");
            // Both artifacts' defaults take three A4 terms; --a8-activations gives both artifacts' two terms (Dense8
            // also its Q8 int8 route), and leaves expert-a4-residual-3's three where a candidate asked for them.
            infernix::EngineOptions int8_a8 = int8;
            int8_a8.a8_activations          = true;
            failures += check(bitexact_paths.forward().expert_a4_terms == 3 &&
                                  q::select_fast_paths(q35_a16, false, int8).forward().expert_a4_terms == 3,
                              "both 35B NVFP4 artifacts' default prompt experts take three A4 terms");
            const q::FastPathSelection bx_a8_paths = q::select_fast_paths(bitexact, false, int8_a8);
            auto bx_flags                          = bx_a8_paths.forward();
            failures += check(bx_flags.expert_a4_terms == 0 && !bx_a8_paths.selected(FastPath::ExpertA4Residual3),
                              "under --a8-activations the bit-exact 35B selects no A4 prompt-expert path");
            bx.apply(bx_flags);
            failures += check(bx_flags.expert_a4_terms == 2 && bx_flags.expert_a4_h_terms == 2 &&
                                  bx_flags.prefill_routes == infernix::ops::LinearRoutes::Exact,
                              "--a8-activations on the bit-exact 35B: two A4 terms, its BF16 dense routes unchanged");
            const q::FastPathSelection q35_paths = q::select_fast_paths(q35_a16, false, int8_a8);
            auto d8_flags = q35_paths.forward();
            failures += check(d8_flags.expert_a4_terms == 0 && !q35_paths.selected(FastPath::ExpertA4Residual) &&
                                  !q35_paths.selected(FastPath::ExpertA4Residual3),
                              "under --a8-activations Dense8 selects no A4 prompt-expert path");
            q35.apply(d8_flags);
            failures += check(d8_flags.expert_a4_terms == 2 &&
                                  infernix::ops::has_route(d8_flags.prefill_routes, infernix::ops::LinearRoutes::Q8Int8),
                              "--a8-activations on Dense8: two A4 terms and the one-limb Q8 int8 dense route");
            failures += check(q35.hc_prefill && !bx.hc_prefill && !flash.hc_prefill && d8_flags.a8_hc_prefill &&
                                  !bx_flags.a8_hc_prefill &&
                                  q35.describe().find("the hyper-connection mixers") != std::string::npos,
                              "--a8-activations' hyper-connection prefill route: Dense8's Q8 mixers only");
            // Decode and verification read Dense8's QSA parents through their 8-bit copies, on 16-bit activations: a
            // weight route that decode_routes() leaves out (the shared expert keeps its early fork).
            failures += check(q35.qsa_parent_q8 && !bx.qsa_parent_q8 && !flash.qsa_parent_q8 && d8_flags.qsa_parent_q8 &&
                                  !bx_flags.qsa_parent_q8 && !q35.decode_routes(),
                              "--a8-activations' QSA parent route: Dense8 only, not an 8-bit activation decode route");
            auto three = q::FastPathSelection{.configuration = bitexact_paths.configuration,
                                              .paths         = {FastPath::ExpertA4Residual3}}
                             .forward();
            bx.apply(three);
            failures += check(three.expert_a4_terms == 3, "--a8-activations keeps expert-a4-residual-3's three terms");
        }
        // expert-fp8-pair: Qwen4-35B-A3B FP8's block-FP8 prompt experts on two MXFP8 terms, by default. The bit-exact
        // NVFP4 35B shares its registry entries (the same dense and KV kernels) but not its banks, and Flash-Next's FP8
        // import (2,560 wide) has no such tiles. --a8-activations takes one term instead; --reproducible keeps the
        // exact limbs (a coupling path).
        {
            q::Config q35_fp8         = fp8_import;
            q35_fp8.text.hidden_size  = 2048;
            q::Config bitexact        = model(QType::BF16, true, QType::NVFP4_MUL, 0);
            bitexact.text.hidden_size = 2048;
            const q::FastPathSelection fp8_paths = q::select_fast_paths(q35_fp8, false, int8);
            failures += check(fp8_paths.configuration.fp8_experts && fp8_paths.selected(FastPath::ExpertFp8Pair) &&
                                  fp8_paths.forward().expert_fp8_pair && !fp8_paths.request_invariant(),
                              "expert-fp8-pair runs by default on the FP8 35B and couples requests");
            // expert-fp8-decode: on by default there alone, coupling requests; off on its own, and with --reproducible.
            infernix::EngineOptions plain_decode = int8, exact_decode = int8;
            plain_decode.fast_path_exclusions = {FastPath::ExpertFp8Decode, FastPath::ExpertFp8Pair};
            exact_decode.fast_paths           = false;
            failures += check(fp8_paths.selected(FastPath::ExpertFp8Decode) && fp8_paths.forward().expert_fp8_decode &&
                                  !q::select_fast_paths(q35_fp8, false, plain_decode).forward().expert_fp8_decode &&
                                  !q::select_fast_paths(q35_fp8, false, exact_decode).forward().expert_fp8_decode &&
                                  !q::select_fast_paths(bitexact, false, int8).selected(FastPath::ExpertFp8Decode) &&
                                  !q::select_fast_paths(fp8_import, false, int8).selected(FastPath::ExpertFp8Decode),
                              "expert-fp8-decode runs by default on the FP8 35B alone");
            plain_decode.fast_path_exclusions = {FastPath::ExpertFp8Pair};
            const auto decode_alone           = q::select_fast_paths(q35_fp8, false, plain_decode);
            failures += check(decode_alone.selected(FastPath::ExpertFp8Decode) && !decode_alone.request_invariant(), "expert-fp8-decode alone couples requests");
            // It shares the bit-exact NVFP4 artifact's registry key, whose three A4 terms do not reach its banks.
            failures += check(!fp8_paths.selected(FastPath::ExpertA4Residual3) && fp8_paths.forward().expert_a4_terms == 0,
                              "the FP8 35B selects no A4 prompt-expert path");
            // --weights dense8: 8-bit dense layers beside the same expert tiles, whose route must not be lost with the
            // dense format; its own prompt activations stay 16-bit (Dense8's 8-bit default is the NVFP4 experts').
            q::Config q35_dense8         = q35_fp8;
            q35_dense8.text.dense_format = QType::Q8_G32_FP16;
            const q::FastPathSelection dense8_paths = q::select_fast_paths(q35_dense8, true, int8);
            failures += check(dense8_paths.selected(FastPath::ExpertFp8Pair) && dense8_paths.selected(FastPath::ExpertFp8Decode) && dense8_paths.selected(FastPath::Q8DualInt8) &&
                                  dense8_paths.selected(FastPath::ScreenedLmHead) && dense8_paths.selected(FastPath::RouterMma) &&
                                  !dense8_paths.selected(FastPath::ExpertA4Residual3) && !q::a8_activations_by_default(q35_dense8),
                              "the FP8 35B with 8-bit dense layers keeps expert-fp8-pair and takes Dense8's dense paths");
            failures += check(q::select_fast_paths(q35_fp8, true, int8).selected(FastPath::ScreenedLmHead) &&
                                  !fp8_paths.selected(FastPath::ScreenedLmHead),
                              "the FP8 35B's BF16 head takes screened-lm-head where the loader bound its screen");
            failures += check(!q::select_fast_paths(bitexact, false, int8).selected(FastPath::ExpertFp8Pair) &&
                                  !q::select_fast_paths(fp8_import, false, int8).selected(FastPath::ExpertFp8Pair),
                              "expert-fp8-pair: neither the bit-exact NVFP4 35B nor Flash-Next's FP8 import");
            // expert-fp8-pair-2h1: only where asked for, then in place of expert-fp8-pair.
            infernix::EngineOptions one_h = int8;
            one_h.fast_path_candidates    = {FastPath::ExpertFp8Pair2H1};
            const auto two_and_one        = q::select_fast_paths(q35_fp8, false, one_h);
            failures += check(!fp8_paths.selected(FastPath::ExpertFp8Pair2H1) && !fp8_paths.forward().expert_fp8_2h1 &&
                                  two_and_one.selected(FastPath::ExpertFp8Pair2H1) && !two_and_one.selected(FastPath::ExpertFp8Pair) &&
                                  two_and_one.forward().expert_fp8_pair && two_and_one.forward().expert_fp8_2h1 &&
                                  refusal(bitexact, one_h).find("does not apply") != std::string::npos,
                              "expert-fp8-pair-2h1 is an opt-in that takes expert-fp8-pair's place");
            one_h.a8_activations = true;
            failures += check(refusal(q35_fp8, one_h).find("--a8-activations") != std::string::npos,
                              "--a8-activations refuses expert-fp8-pair-2h1");
            infernix::EngineOptions asked = int8;
            asked.fast_path_candidates    = {FastPath::ExpertFp8Pair};
            failures += check(refusal(bitexact, asked).find("does not apply") != std::string::npos &&
                                  refusal(fp8_import, asked).find("does not apply") != std::string::npos &&
                                  refusal(q35_fp8, asked).empty(),
                              "--fast-path expert-fp8-pair is refused off the FP8 35B");
            infernix::EngineOptions off = int8;
            off.fast_path_exclusions    = {FastPath::ExpertFp8Pair};
            failures += check(!q::select_fast_paths(q35_fp8, false, off).selected(FastPath::ExpertFp8Pair) &&
                                  refusal(bitexact, off).find("not selected") != std::string::npos,
                              "--no-fast-path expert-fp8-pair: off on the FP8 35B, refused where it is not selected");
            infernix::EngineOptions reproducible = int8;
            reproducible.fast_paths              = false;
            failures += check(!q::select_fast_paths(q35_fp8, false, reproducible).selected(FastPath::ExpertFp8Pair),
                              "--reproducible keeps the FP8 35B's prompt experts exact");
            // --a8-activations: the one-term flag beside the pair's (the Forward takes one term first).
            const q::A8Routes fp8_a8 = q::a8_activation_routes(q35_fp8, fp8_paths);
            auto flags               = fp8_paths.forward();
            fp8_a8.apply(flags);
            failures += check(fp8_a8.fp8_experts_wide && flags.fp8_a8_experts_wide && flags.expert_fp8_pair,
                              "--a8-activations on the FP8 35B sets its one-term route");
        }
        // q8-dual-int8: Qwen4-35B-A3B's Q8 dense only, a prefill route, coupling nothing (every prefill call of an
        // admitted problem takes it whatever its width).
        {
            const FastPathConfiguration q35_q8{DenseKernels::Q8, false, KvCacheStorage::Int8Group64, q::kQwen4MoeHidden};
            const FastPathConfiguration q35_bf16{DenseKernels::Bf16, false, KvCacheStorage::Int8Group64, q::kQwen4MoeHidden};
            failures += check(q::fast_path_applies(FastPath::Q8DualInt8, q35_q8, int8) &&
                                  !q::fast_path_applies(FastPath::Q8DualInt8, q35_bf16, int8) &&
                                  !q::fast_path_applies(FastPath::Q8DualInt8, {DenseKernels::Q8, true, KvCacheStorage::Int8Group64}, int8),
                              "q8-dual-int8 applies to Qwen4-35B-A3B's Q8 dense only");
            q::FastPathSelection dual{.configuration = q35_q8, .paths = {FastPath::Q8DualInt8}};
            dual.verifying_lanes = true;
            const auto flags = dual.forward();
            failures += check(infernix::ops::has_route(flags.prefill_routes, infernix::ops::LinearRoutes::Q8DualInt8) &&
                                  flags.dense_routes == infernix::ops::LinearRoutes::Exact && dual.request_invariant(),
                              "q8-dual-int8 sets a prefill route and couples nothing");
        }
        // Lanes verify beside others with a drafter or n-gram copies and more than one lane.
        {
            infernix::EngineOptions lanes = int8;
            lanes.max_concurrency         = 4;
            infernix::EngineOptions drafter = lanes, copies = lanes, one = int8;
            drafter.speculative.backend           = infernix::SpeculativeBackend::DFlash2;
            copies.speculative.ngram_draft_tokens = 4;
            one.max_concurrency                   = 1;
            one.speculative.backend               = infernix::SpeculativeBackend::Mtp;
            failures += check(!q::select_fast_paths(nvfp4_dense8, false, lanes).verifying_lanes &&
                                  q::select_fast_paths(nvfp4_dense8, false, drafter).verifying_lanes &&
                                  q::select_fast_paths(nvfp4_dense8, false, copies).verifying_lanes &&
                                  !q::select_fast_paths(nvfp4_dense8, false, one).verifying_lanes,
                              "lanes verify beside others with a drafter or n-gram copies and two or more lanes");
        }
        // A qualified screened-lm-head runs only where the loader bound the LM head's screen.
        failures += check(!q::select_fast_paths(fp4_local, false, int8).selected(FastPath::ScreenedLmHead) &&
                              q::select_fast_paths(fp4_local, true, int8).selected(FastPath::ScreenedLmHead),
                          "screened-lm-head needs its bound screen");
        // Qwen4-35B-A3B: Dense8's Q8 head and the bit-exact artifact's BF16 head through their screens (both measured
        // 2026-12-05), on INT8 KV and the narrower formats; BF16 KV keeps the exact head.
        infernix::EngineOptions bf16_kv = int8;
        bf16_kv.kv_cache                = KvCacheStorage::BFloat16;
        failures += check(q::select_fast_paths(qwen4_35b, true, int8).selected(FastPath::ScreenedLmHead) &&
                              !q::select_fast_paths(qwen4_35b, false, int8).selected(FastPath::ScreenedLmHead) &&
                              q::select_fast_paths(qwen4_35b_exact, true, int8).selected(FastPath::ScreenedLmHead) &&
                              !q::select_fast_paths(qwen4_35b_exact, false, int8).selected(FastPath::ScreenedLmHead) &&
                              !q::select_fast_paths(qwen4_35b_exact, true, bf16_kv).selected(FastPath::ScreenedLmHead),
                          "Qwen4-35B-A3B (Dense8 and bit-exact) screens its head where the artifact carries the screen");
        // --no-fast-path (leave-one-out arms): the named path leaves the selection and every other stays; a path the
        // configuration does not select, or one also asked for as a candidate, is refused.
        {
            const q::FastPathSelection full = q::select_fast_paths(fp4_local, true, int8);
            infernix::EngineOptions without = int8;
            without.fast_path_exclusions    = {FastPath::ScreenedLmHead};
            const q::FastPathSelection left = q::select_fast_paths(fp4_local, true, without);
            bool others = left.paths.size() + 1 == full.paths.size();
            for (const FastPath path : left.paths) { others = others && full.selected(path); }
            failures += check(!left.selected(FastPath::ScreenedLmHead) && others,
                              "an excluded path leaves the selection, the others stay");
            const auto refused = [](const q::Config& config, bool screen, const infernix::EngineOptions& asked) {
                try {
                    (void)q::select_fast_paths(config, screen, asked);
                } catch (const std::invalid_argument& error) { return std::string(error.what()); }
                return std::string();
            };
            failures += check(refused(fp4_local, false, without).find("not selected") != std::string::npos,
                              "an excluded path the configuration does not select (no bound screen) is refused");
            infernix::EngineOptions both = without;
            both.fast_path_candidates    = {FastPath::ScreenedLmHead};
            failures += check(refused(fp4_local, true, both).find("candidate") != std::string::npos,
                              "a path both asked for and excluded is refused");
        }
        // --a8-activations reads the experts' format and the GGUF projections from the configuration.
        const q::A8Routes gguf = q::a8_activation_routes(gguf_import, q::select_fast_paths(gguf_import, false, int8));
        failures += check(gguf.ggml_projections == 160 && gguf.ggml_dense && gguf.ggml_experts && !gguf.nvfp4_experts,
                          "a GGUF import's 8-bit routes from its configuration");
        failures += check(!q::a8_activation_routes(fp8_import, q::select_fast_paths(fp8_import, false, int8)).any(),
                          "the official FP8 import (BF16 dense, block-FP8 experts) has no 8-bit route: refused");
        const q::A8Routes local = q::a8_activation_routes(fp4_local, q::select_fast_paths(fp4_local, false, int8));
        failures += check(local.nvfp4_experts && local.mxfp8_dense && local.ggml_projections == 0,
                          "FP4-Local's W4A16 experts and MXFP8 dense take their 8-bit routes");
        // Qwen4-35B-A3B Dense8's default route takes --a8-activations' routes (owner, 2026-12-12), which the resolved
        // options record; no other artifact's does, and each option that sets the activations otherwise keeps them
        // off: --a16-activations (the 16-bit class), --expert-a4-activations and the reproducible, lossless and
        // reference routes.
        {
            const auto resolved = [](const q::Config& config, infernix::EngineOptions asked) {
                q::resolve_a8_activations(config, asked);
                return asked.a8_activations;
            };
            q::Config fp8_35b         = fp8_import;
            fp8_35b.text.hidden_size  = 2048;
            q::Config gguf_35b        = gguf_import;
            gguf_35b.text.hidden_size = 2048;
            infernix::EngineOptions reproducible = int8;
            reproducible.fast_paths              = false;
            infernix::EngineOptions lossless     = reproducible;
            lossless.lossless                    = true;
            infernix::EngineOptions reference    = int8;
            reference.reference                  = true;
            infernix::EngineOptions a16          = int8;
            a16.expert_a16_activations           = true;
            infernix::EngineOptions a4           = int8;
            a4.expert_a4_activations             = true;
            infernix::EngineOptions asked        = int8;
            asked.a8_activations                 = true;
            failures += check(q::a8_activations_by_default(qwen4_35b) && resolved(qwen4_35b, int8),
                              "Qwen4-35B-A3B Dense8's default route takes 8-bit activations");
            // The start replans its load (the 8-bit prompt copies) only where the resolution turned them on.
            infernix::EngineOptions unasked = int8;
            infernix::EngineOptions again   = asked;
            failures += check(q::resolve_a8_activations(qwen4_35b, unasked) && !q::resolve_a8_activations(qwen4_35b, again) &&
                                  !q::resolve_a8_activations(qwen4_35b_exact, unasked = int8),
                              "the resolution says whether it turned the 8-bit routes on");
            for (const q::Config* other : std::initializer_list<const q::Config*>{
                     &qwen4_35b_exact, &fp8_35b, &gguf_35b, &nvfp4_dense8, &fp4_local, &gguf_import}) {
                failures += check(!q::a8_activations_by_default(*other) && !resolved(*other, int8) && resolved(*other, asked),
                                  "no other artifact takes 8-bit activations unasked; asking for them still does");
            }
            for (const infernix::EngineOptions* keeps : {&reproducible, &lossless, &reference, &a16, &a4}) {
                failures += check(!resolved(qwen4_35b, *keeps),
                                  "an option that sets Dense8's activations otherwise keeps its 8-bit default off");
            }
        }
    }

    std::cout << (failures == 0 ? "PASS" : "FAIL") << " Qwen3.8-Flash-Next fast-path selection\n";
    return failures == 0 ? 0 : 1;
}
