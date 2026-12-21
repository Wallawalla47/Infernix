// Qwen3.8-Flash-Next fast-path selection (EngineOptions::fast_paths): which numerics-changing routes
// run for an artifact (its stored formats), from the registry of configurations each passed the
// acceptance gate in (docs/maintainer/model-quality.md section 6.7).
#include "models/qwen4/program/fast_paths.h"

#include "core/temporary_switches.h"
#include "models/qwen4/config.h"
#include "infernix/ops/screened_head.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace infernix::models::qwen4 {
namespace {

struct Qualification {
    FastPath path;
    FastPathConfiguration configuration;
};

// Every configuration a fast path passed the acceptance gate in; the evidence is in
// docs/maintainer/model-quality.md section 6.7. A path runs only in a listed configuration.
constexpr std::array kQualified{
    // NVIDIA NVFP4 Dense8, INT8 KV: MTP at concurrency 2, and off-grid and endpoint cache resumes
    // (2026-10-14).
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Q8, true, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Q8, true, KvCacheStorage::Int8Group64}},
    // Preemption with Replay under a 388-page pool that certainly runs short (2026-10-14).
    Qualification{FastPath::Preemption, {DenseKernels::Q8, true, KvCacheStorage::Int8Group64}},
    // The other formats (2026-10-16/17, 256 segments): MTP at concurrency 2 with every request resuming
    // from a warm 3,000-token entry, against the exact route; preemption by its increment over the
    // qualified paths under the same short pool (model-quality.md 6.1). FP8 and K8V4 failed the
    // joint arm narrowly at 256 segments and passed it at 1,024 (2026-10-17).
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Q8, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Q8, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::Preemption, {DenseKernels::Q8, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Q8, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Q8, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::Preemption, {DenseKernels::Q8, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Q8, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Q8, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::Preemption, {DenseKernels::Q8, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Q8, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Q8, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::Preemption, {DenseKernels::Q8, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Q8, true, KvCacheStorage::Vq2}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Q8, true, KvCacheStorage::Vq2}},
    Qualification{FastPath::Preemption, {DenseKernels::Q8, true, KvCacheStorage::Vq2}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Q8, true, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Q8, true, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::Preemption, {DenseKernels::Q8, true, KvCacheStorage::Q4KeyVq2Value}},
    // NInfer's Q8 dense tables, fused GDN convolution and fused QSA prepare, jointly: prefill (quick
    // corpus, four chunk sizes) and decode (plain at concurrency 8, MTP at 2) (2026-10-15).
    Qualification{FastPath::Q8SlicedK, {DenseKernels::Q8, true, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::GdnConvFused, {DenseKernels::Q8, true, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::QsaPrepareFused, {DenseKernels::Q8, true, KvCacheStorage::Int8Group64}},
    // The same three on the other formats qsa_prepare serves: prefill (quick corpus, 896 and 7,168
    // tokens) on each, decode plain on BF16 (the lowest floor) and NVFP4 (the lossiest KV) (2026-10-15).
    Qualification{FastPath::Q8SlicedK, {DenseKernels::Q8, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::Q8SlicedK, {DenseKernels::Q8, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::Q8SlicedK, {DenseKernels::Q8, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::Q8SlicedK, {DenseKernels::Q8, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::GdnConvFused, {DenseKernels::Q8, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::GdnConvFused, {DenseKernels::Q8, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::GdnConvFused, {DenseKernels::Q8, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::GdnConvFused, {DenseKernels::Q8, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::QsaPrepareFused, {DenseKernels::Q8, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::QsaPrepareFused, {DenseKernels::Q8, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::QsaPrepareFused, {DenseKernels::Q8, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::QsaPrepareFused, {DenseKernels::Q8, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    // VQ2 and K4V2 keep the composed QSA prepare; the dense paths leave attention and the KV cache alone,
    // so they are registered from the INT8 increments (model-quality.md 6.1, step 3).
    Qualification{FastPath::Q8SlicedK, {DenseKernels::Q8, true, KvCacheStorage::Vq2}},
    Qualification{FastPath::Q8SlicedK, {DenseKernels::Q8, true, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::GdnConvFused, {DenseKernels::Q8, true, KvCacheStorage::Vq2}},
    Qualification{FastPath::GdnConvFused, {DenseKernels::Q8, true, KvCacheStorage::Q4KeyVq2Value}},
    // Recipe C (FP8 dense, W4A16 experts): two-term A4 expert activations. Prefill (quick corpus,
    // 896 and 7,168 tokens) on every format, decode (MTP at concurrency 2, 256 segments) on INT8, the
    // passing format with the lowest floor; the path leaves attention and the KV cache alone, so the
    // others are registered from the INT8 increments (model-quality.md 6.1, step 3). BF16 KV failed
    // against the old reference, recipe C's exact route itself (floor 0) (2026-10-15); the same kernels'
    // BF16 gates on NVIDIA FP4-Local against the precise reference pass (below; 6.1, item 1), and the KV
    // format does not enter them, so recipe C's timing holds there too (2026-10-21).
    Qualification{FastPath::ExpertA4Residual, {DenseKernels::Fp8Row, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::ExpertA4Residual, {DenseKernels::Fp8Row, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::ExpertA4Residual, {DenseKernels::Fp8Row, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::ExpertA4Residual, {DenseKernels::Fp8Row, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::ExpertA4Residual, {DenseKernels::Fp8Row, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::ExpertA4Residual, {DenseKernels::Fp8Row, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::ExpertA4Residual, {DenseKernels::Fp8Row, false, KvCacheStorage::Q4KeyVq2Value}},
    // Recipe C: fp8-a8-pair (power-of-two column scales) beside two-term expert-a4-residual,
    // decode gated on each format directly (MTP at concurrency 2, 2026-10-17), since INT8, the
    // lowest floor, fails its tail. Prefill passes on every format; FP8, NVFP4 and K4V2 by their
    // 1,024-segment decode gates, K8V4 and VQ2 by 256 (model-quality.md 6.7). BF16 against the
    // precise reference (2026-10-21): prefill passes (KL excess bound 4.5e-4), decode at 256 segments a
    // near pass, at 1,024 a pass (TV excess bound 2.7e-3, top-1 3.4e-3, KL 4.2e-3, p99.9 KL ratio 0.84).
    Qualification{FastPath::Fp8A8Pair, {DenseKernels::Fp8Row, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::Fp8A8Pair, {DenseKernels::Fp8Row, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::Fp8A8Pair, {DenseKernels::Fp8Row, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::Fp8A8Pair, {DenseKernels::Fp8Row, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::Fp8A8Pair, {DenseKernels::Fp8Row, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::Fp8A8Pair, {DenseKernels::Fp8Row, false, KvCacheStorage::Q4KeyVq2Value}},
    // INT8 KV by the owner's decision (2026-10-24), although its decode tail failed (above): every KV format.
    Qualification{FastPath::Fp8A8Pair, {DenseKernels::Fp8Row, false, KvCacheStorage::Int8Group64}},
    // fp8-a8-pair-block32: the same terms with per-32-value block scales, wherever fp8-a8-pair is registered
    // (the dispatch takes it first), by the owner's decision of 2026-10-25 (a path tied in speed with the default
    // but more precise becomes the default ahead of its gate). Not less precise anywhere: a value is carried
    // exactly within 2^14 of its 32-value block's maximum instead of its column's (test_fp8_a8.cpp's
    // derivation), the same E4M3 products and FP32 sums. Speed: recipe C, INT8 KV, pp4096 and pp16384 within
    // 0.03 % of the pair route (4 blocks each, the control's repeat within 0.2 %); the op within +-2 % at the five
    // Flash-Next FP8 problems; determinism: every call and graph replay reproduces its bits (2026-10-25).
    Qualification{FastPath::Fp8A8PairBlock32, {DenseKernels::Fp8Row, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::Fp8A8PairBlock32, {DenseKernels::Fp8Row, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::Fp8A8PairBlock32, {DenseKernels::Fp8Row, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::Fp8A8PairBlock32, {DenseKernels::Fp8Row, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::Fp8A8PairBlock32, {DenseKernels::Fp8Row, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::Fp8A8PairBlock32, {DenseKernels::Fp8Row, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::Fp8A8PairBlock32, {DenseKernels::Fp8Row, false, KvCacheStorage::Q4KeyVq2Value}},
    // NVIDIA NVFP4 Dense8: sampled MTP drafts (2026-10-17). They change no logit, so the gate is the
    // sampler's distribution (2,000 seeded requests per arm, chi-square per position against plain
    // decoding, INT8 KV) and greedy identity (INT8, NVFP4), which no KV format affects; speed on
    // INT8 (MTP 4, T 1.0 / top-p 0.95 / top-k 20, geomean +2.7 %, 5 of 6 cells).
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Q8, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Q8, true, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Q8, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Q8, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Q8, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Q8, true, KvCacheStorage::Vq2}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Q8, true, KvCacheStorage::Q4KeyVq2Value}},
    // GSQ-RCO IQ3_S (GGUF dense, 16-bit expert activations): the coupling paths by the kernel rule
    // (real tests on the exact route, one INT8 joint decode gate at 256 segments, 2026-10-17; the other
    // formats take Dense8's verdicts), timed on INT8 (2026-10-18): second-turn resume 1.65 -> 0.11 s,
    // two-row MTP 160 -> 200 tok/s. Sampled drafts change no logit (6.1): math +18.8 %, story +22.4 %,
    // code +4.1 % (overlapping). FP16 GDN (qualified on the 27B, every Flash-Next artifact): pp16384
    // +0.21 %, every run ahead; it touches no attention or KV. BF16 KV failed against the old reference,
    // the IQ3_S exact route itself there (floor 0); against the precise reference (2026-10-20) the joint
    // prefill gate with ggml-bf16-prefill passes on BF16, INT8 and VQ2, and a path that changes only
    // chunked GDN calls is decided by its prefill gate (model-quality.md 6.1), so BF16 is registered too.
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Ggml, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Ggml, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Ggml, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Ggml, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Ggml, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Ggml, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Ggml, false, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Ggml, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Ggml, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Ggml, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Ggml, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Ggml, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Ggml, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Ggml, false, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Ggml, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Ggml, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Ggml, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Ggml, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Ggml, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Ggml, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Ggml, false, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::GdnF16Accumulate, {DenseKernels::Ggml, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::GdnF16Accumulate, {DenseKernels::Ggml, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::GdnF16Accumulate, {DenseKernels::Ggml, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::GdnF16Accumulate, {DenseKernels::Ggml, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::GdnF16Accumulate, {DenseKernels::Ggml, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::GdnF16Accumulate, {DenseKernels::Ggml, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::GdnF16Accumulate, {DenseKernels::Ggml, false, KvCacheStorage::Q4KeyVq2Value}},
    // GGUF imports: the BF16 prefill tiles (2026-10-19). Prefill gate (quick corpus, 896 and 7,168
    // tokens) on every format jointly with the qualified paths: KL excess bounds 3.7e-4 to 7.8e-4 on
    // INT8, FP8, NVFP4, K8V4, VQ2 and K4V2; decode plain on INT8 (the passing format with the lowest
    // floor), 256 segments: TV bound 9.3e-4. BF16 KV failed against the old reference, which was the
    // exact route itself there (floor 0); against the precise reference (2026-10-20) the joint prefill
    // gate with gdn-f16-accumulate passes on BF16 (KL excess -1.4e-4, bound 4.2e-5), INT8 and VQ2. The
    // path changes no decode kernel. Timed on INT8 against the exact route: pp32768 +33 %, pp65536
    // +44 % (design §19.3.29); no KV format enters its kernels.
    Qualification{FastPath::GgmlBf16Prefill, {DenseKernels::Ggml, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::GgmlBf16Prefill, {DenseKernels::Ggml, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::GgmlBf16Prefill, {DenseKernels::Ggml, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::GgmlBf16Prefill, {DenseKernels::Ggml, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::GgmlBf16Prefill, {DenseKernels::Ggml, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::GgmlBf16Prefill, {DenseKernels::Ggml, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::GgmlBf16Prefill, {DenseKernels::Ggml, false, KvCacheStorage::Q4KeyVq2Value}},
    // Official FP8 (BF16 dense, 16-bit expert activations): the same tests (2026-10-17/18): second-turn
    // resume 3.9-5.7 -> 0.26-0.51 s; sampled drafts math +20.4 %, story +15.6 % (every run ahead), code
    // -13.0 % (overlapping: one exact run at 52.5 against 39.7-40.1 for the other three); FP16 GDN
    // pp16384 +0.33 %, every run ahead (narrowly).
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Bf16, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Bf16, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Bf16, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Bf16, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Bf16, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Bf16, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Bf16, false, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Bf16, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Bf16, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Bf16, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Bf16, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Bf16, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Bf16, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Bf16, false, KvCacheStorage::Q4KeyVq2Value}},
    // BF16 KV: its decode gate against the exact kernels failed (2026-10-19, TV excess bound 4.9e-3 of
    // 4e-3); against the precise reference its prefill gate passes (2026-10-21, KL excess -1.6e-4,
    // bound 1.6e-4; a path acting only in chunked GDN calls is decided by its prefill gate).
    Qualification{FastPath::GdnF16Accumulate, {DenseKernels::Bf16, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::GdnF16Accumulate, {DenseKernels::Bf16, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::GdnF16Accumulate, {DenseKernels::Bf16, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::GdnF16Accumulate, {DenseKernels::Bf16, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::GdnF16Accumulate, {DenseKernels::Bf16, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::GdnF16Accumulate, {DenseKernels::Bf16, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::GdnF16Accumulate, {DenseKernels::Bf16, false, KvCacheStorage::Q4KeyVq2Value}},
    // Preemption on IQ3_S and FP8, timed where it acts (2026-10-18): eight brief requests at once asking
    // for 4,096 tokens each under an 8,192-token pool, IQ3_S 118 -> 131 tok/s (+11.3 %), FP8 26.7 -> 28.3
    // (+5.9 %), every run ahead; with requests that use their whole max_tokens under a short pool it costs
    // about 3 % on IQ3_S (Replay redoes work). FP8 adaptive-speculation: three ABBA blocks, +2.6, +3.8
    // and +7.3 %, every block ahead (FP8 decode is SSD-bound and noisy, so twelve runs).
    Qualification{FastPath::Preemption, {DenseKernels::Ggml, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::Preemption, {DenseKernels::Ggml, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::Preemption, {DenseKernels::Ggml, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::Preemption, {DenseKernels::Ggml, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::Preemption, {DenseKernels::Ggml, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::Preemption, {DenseKernels::Ggml, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::Preemption, {DenseKernels::Ggml, false, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::Preemption, {DenseKernels::Bf16, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::Preemption, {DenseKernels::Bf16, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::Preemption, {DenseKernels::Bf16, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::Preemption, {DenseKernels::Bf16, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::Preemption, {DenseKernels::Bf16, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::Preemption, {DenseKernels::Bf16, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::Preemption, {DenseKernels::Bf16, false, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Bf16, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Bf16, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Bf16, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Bf16, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Bf16, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Bf16, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Bf16, false, KvCacheStorage::Q4KeyVq2Value}},
    // Recipe A (BF16 dense, NVFP4 W4A4 experts), registered without its own runs at the owner's request
    // (2026-10-18) from the configurations closest to it: free-cache-resume from FP8's timing (same dense
    // kernels), adaptive-speculation from Dense8's and IQ3_S's (4-bit experts streamed as Dense8's; the
    // gain is MTP kept at two rows), preemption from IQ3_S's and FP8's (requests admitted under a short
    // pool), sampled drafts by their distribution test (6.1). Its exact-route equivalences and joint gate
    // were not run on the artifact itself.
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Bf16, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Bf16, true, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Bf16, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Bf16, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Bf16, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Bf16, true, KvCacheStorage::Vq2}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Bf16, true, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Bf16, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Bf16, true, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Bf16, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Bf16, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Bf16, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Bf16, true, KvCacheStorage::Vq2}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Bf16, true, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::Preemption, {DenseKernels::Bf16, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::Preemption, {DenseKernels::Bf16, true, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::Preemption, {DenseKernels::Bf16, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::Preemption, {DenseKernels::Bf16, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::Preemption, {DenseKernels::Bf16, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::Preemption, {DenseKernels::Bf16, true, KvCacheStorage::Vq2}},
    Qualification{FastPath::Preemption, {DenseKernels::Bf16, true, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Bf16, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Bf16, true, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Bf16, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Bf16, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Bf16, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Bf16, true, KvCacheStorage::Vq2}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Bf16, true, KvCacheStorage::Q4KeyVq2Value}},
    // Recipe C (FP8-row dense): sampled drafts change no logit (6.1); speed from IQ3_S's and FP8's
    // timing (the gain is the drafts' acceptance, not the dense kernels).
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Fp8Row, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Fp8Row, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Fp8Row, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Fp8Row, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Fp8Row, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Fp8Row, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Fp8Row, false, KvCacheStorage::Q4KeyVq2Value}},
    // Recipe C: the coupling paths by the kernel rule (6.1, item 2) once its exact route became
    // request-invariant (the TMA proxy fence, 2026-10-20): the prefix-cache and preemption real tests pass
    // with the candidates, and the INT8 joint decode gate (MTP 4 at concurrency 2, warm 3,000-token
    // resumes, 256 segments, precise reference) passes (TV bound 1.2e-3, p99.9 KL ratio 0.81; 2026-10-21).
    // The other formats take Dense8's verdicts. Two concurrent requests, INT8, ABBA: 114.2 -> 118.6 tok/s
    // (+3.8 %), every run ahead; cache resume from FP8's timing and preemption from IQ3_S's and FP8's
    // (rule 4: the same mechanisms).
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Fp8Row, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Fp8Row, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Fp8Row, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Fp8Row, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Fp8Row, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Fp8Row, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Fp8Row, false, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Fp8Row, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Fp8Row, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Fp8Row, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Fp8Row, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Fp8Row, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Fp8Row, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Fp8Row, false, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::Preemption, {DenseKernels::Fp8Row, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::Preemption, {DenseKernels::Fp8Row, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::Preemption, {DenseKernels::Fp8Row, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::Preemption, {DenseKernels::Fp8Row, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::Preemption, {DenseKernels::Fp8Row, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::Preemption, {DenseKernels::Fp8Row, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::Preemption, {DenseKernels::Fp8Row, false, KvCacheStorage::Q4KeyVq2Value}},
    // NVIDIA FP4-Local (MXFP8 dense, 16-bit experts by default, 4-bit with --expert-a4-activations): sampled
    // drafts by the same rule (no logit changes; 6.1), with IQ3_S's and FP8's timings as the nearest.
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Mxfp8, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Mxfp8, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Mxfp8, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Mxfp8, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Mxfp8, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Mxfp8, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Mxfp8, false, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Mxfp8, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Mxfp8, true, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Mxfp8, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Mxfp8, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Mxfp8, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Mxfp8, true, KvCacheStorage::Vq2}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Mxfp8, true, KvCacheStorage::Q4KeyVq2Value}},
    // NVIDIA FP4-Local: the coupling paths by the kernel rule (6.1, item 2), at both expert
    // activation precisions: the MXFP8 and expert kernels pass their Op criteria, the prefix-cache and
    // preemption real tests pass with the candidates (2026-10-20), and the INT8 joint decode gate (MTP 4
    // at concurrency 2, warm 3,072-token resumes, 256 segments) passes: 16-bit experts with
    // expert-a4-residual against the precise reference (TV bound 8.3e-4, p99.9 KL ratio 1.16; 2026-10-21),
    // 4-bit against the 16-bit reference (TV bound 2.0e-5; its nonzero-floor verdict stands). The other
    // formats take Dense8's verdicts. Two concurrent requests, INT8, ABBA: 16-bit +49.8 %, 4-bit +29.3 %;
    // cache resume from FP8's timing (rule 4: the same mechanism, prefill not repeated).
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Mxfp8, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Mxfp8, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Mxfp8, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Mxfp8, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Mxfp8, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Mxfp8, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Mxfp8, false, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Mxfp8, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Mxfp8, true, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Mxfp8, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Mxfp8, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Mxfp8, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Mxfp8, true, KvCacheStorage::Vq2}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Mxfp8, true, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Mxfp8, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Mxfp8, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Mxfp8, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Mxfp8, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Mxfp8, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Mxfp8, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Mxfp8, false, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Mxfp8, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Mxfp8, true, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Mxfp8, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Mxfp8, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Mxfp8, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Mxfp8, true, KvCacheStorage::Vq2}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Mxfp8, true, KvCacheStorage::Q4KeyVq2Value}},
    // Preemption by its forced-preemption increment against the precise reference (2026-10-21; 8,200-token
    // prompts, a 388-page pool at concurrency 8, INT8 KV, 96 pauses and 792,480 replayed tokens per run):
    // 16-bit TV bound 1.5e-4, 4-bit 1.7e-4, p99.9 ratio 1.00 at both. The other formats take Dense8's
    // increments; timing from IQ3_S's and FP8's (requests admitted under a short pool; rule 4).
    Qualification{FastPath::Preemption, {DenseKernels::Mxfp8, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::Preemption, {DenseKernels::Mxfp8, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::Preemption, {DenseKernels::Mxfp8, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::Preemption, {DenseKernels::Mxfp8, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::Preemption, {DenseKernels::Mxfp8, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::Preemption, {DenseKernels::Mxfp8, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::Preemption, {DenseKernels::Mxfp8, false, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::Preemption, {DenseKernels::Mxfp8, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::Preemption, {DenseKernels::Mxfp8, true, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::Preemption, {DenseKernels::Mxfp8, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::Preemption, {DenseKernels::Mxfp8, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::Preemption, {DenseKernels::Mxfp8, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::Preemption, {DenseKernels::Mxfp8, true, KvCacheStorage::Vq2}},
    Qualification{FastPath::Preemption, {DenseKernels::Mxfp8, true, KvCacheStorage::Q4KeyVq2Value}},
    // NVIDIA FP4-Local at its default 16-bit expert activations: two-term A4 expert activations, the
    // kernels recipe C's gates approved (the same NVFP4 W4A16 banks; model-quality.md 6.1, item 1), on the
    // formats they passed. BF16 KV against the precise reference (2026-10-21): prefill (quick corpus, 896
    // and 7,168 tokens) KL bound 4.6e-4, p99.9 ratio 1.03; decode (MTP at concurrency 2, 256 segments) TV
    // bound 8.0e-4, p99.9 ratio 0.97. Timed on INT8 (2026-10-20, ABBA): pp32768 8,387 -> 11,299 tok/s
    // (+34.7 %, every run ahead), pp8192 +0.2 %, decode unchanged (one request's expert calls stay at
    // eight columns or fewer); the KV format does not enter the expert kernels.
    Qualification{FastPath::ExpertA4Residual, {DenseKernels::Mxfp8, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::ExpertA4Residual, {DenseKernels::Mxfp8, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::ExpertA4Residual, {DenseKernels::Mxfp8, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::ExpertA4Residual, {DenseKernels::Mxfp8, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::ExpertA4Residual, {DenseKernels::Mxfp8, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::ExpertA4Residual, {DenseKernels::Mxfp8, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::ExpertA4Residual, {DenseKernels::Mxfp8, false, KvCacheStorage::Q4KeyVq2Value}},
    // dflash2-pairs on every configuration and KV format by the owner's decision (2026-10-24), ahead of
    // its gate (not run): measured on Dense8 with the DFlash2 companion, two requests, INT8 KV, decode
    // +28 % median, 4 of 4 blocks (2026-10-24); the other configurations are not timed.
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Q8, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Q8, true, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Q8, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Q8, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Q8, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Q8, true, KvCacheStorage::Vq2}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Q8, true, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Ggml, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Ggml, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Ggml, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Ggml, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Ggml, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Ggml, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Ggml, false, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Bf16, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Bf16, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Bf16, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Bf16, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Bf16, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Bf16, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Bf16, false, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Bf16, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Bf16, true, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Bf16, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Bf16, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Bf16, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Bf16, true, KvCacheStorage::Vq2}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Bf16, true, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Fp8Row, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Fp8Row, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Fp8Row, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Fp8Row, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Fp8Row, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Fp8Row, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Fp8Row, false, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Mxfp8, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Mxfp8, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Mxfp8, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Mxfp8, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Mxfp8, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Mxfp8, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Mxfp8, false, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Mxfp8, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Mxfp8, true, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Mxfp8, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Mxfp8, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Mxfp8, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Mxfp8, true, KvCacheStorage::Vq2}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Mxfp8, true, KvCacheStorage::Q4KeyVq2Value}},
    // NVIDIA NVFP4 Dense8 at 16-bit expert activations (--a16-activations, and --a8-activations, which takes its
    // 8-bit route from there): Dense8's verdicts by the kernel rule (model-quality.md 6.1, item 2), not run on
    // this configuration itself (2026-10-31). The paths change only the dense, attention, GDN and scheduling
    // kernels, which are Dense8's at either expert precision; the experts' W4A16 kernels are the ones recipe C
    // and FP4-Local qualified. Without these entries the option dropped every path (the agentic replay's cache
    // reuse 84 -> 63 %, endpoints unpublished).
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Q8, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Q8, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Q8, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Q8, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Q8, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Q8, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Q8, false, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Q8, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Q8, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Q8, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Q8, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Q8, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Q8, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Q8, false, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Q8, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Q8, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Q8, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Q8, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Q8, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Q8, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Q8, false, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::Preemption, {DenseKernels::Q8, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::Preemption, {DenseKernels::Q8, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::Preemption, {DenseKernels::Q8, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::Preemption, {DenseKernels::Q8, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::Preemption, {DenseKernels::Q8, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::Preemption, {DenseKernels::Q8, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::Preemption, {DenseKernels::Q8, false, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Q8, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Q8, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Q8, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Q8, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Q8, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Q8, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::SampledMtpDrafts, {DenseKernels::Q8, false, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::Q8SlicedK, {DenseKernels::Q8, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::Q8SlicedK, {DenseKernels::Q8, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::Q8SlicedK, {DenseKernels::Q8, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::Q8SlicedK, {DenseKernels::Q8, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::Q8SlicedK, {DenseKernels::Q8, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::Q8SlicedK, {DenseKernels::Q8, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::Q8SlicedK, {DenseKernels::Q8, false, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::GdnConvFused, {DenseKernels::Q8, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::GdnConvFused, {DenseKernels::Q8, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::GdnConvFused, {DenseKernels::Q8, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::GdnConvFused, {DenseKernels::Q8, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::GdnConvFused, {DenseKernels::Q8, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::GdnConvFused, {DenseKernels::Q8, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::GdnConvFused, {DenseKernels::Q8, false, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::QsaPrepareFused, {DenseKernels::Q8, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::QsaPrepareFused, {DenseKernels::Q8, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::QsaPrepareFused, {DenseKernels::Q8, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::QsaPrepareFused, {DenseKernels::Q8, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::QsaPrepareFused, {DenseKernels::Q8, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    // On by the owner's decision of 2026-10-25 (a new path measured faster goes on by default before its
    // quality gate; the owner may turn it off once the gating regime is settled), in the configuration
    // measured, each against the default route (ABBA, RTX 5090, 2026-10-25):
    // NVIDIA FP4-Local, INT8 KV: screened-lm-head, plain decode (pp1024+tg256) +7.5 % (4 of 4 blocks, worst
    // +7.2 %), MTP 3 with --lm-head-draft +3.7 % (4 of 4, worst +3.3 %); it runs where the artifact carries the
    // LM head's screen (select_fast_paths). f16-accumulate-prefill, pp32768 +5.3 % with the route's row raster
    // and B fragments (3 of 3), pp4096 neutral. The KV formats below INT8's precision (FP8, NVFP4, K8V4, VQ2,
    // K4V2) take them too by the owner's decision of 2026-11-01: neither path's kernels read the KV cache.
    Qualification{FastPath::ScreenedLmHead, {DenseKernels::Mxfp8, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::ScreenedLmHead, {DenseKernels::Mxfp8, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::ScreenedLmHead, {DenseKernels::Mxfp8, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::ScreenedLmHead, {DenseKernels::Mxfp8, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::ScreenedLmHead, {DenseKernels::Mxfp8, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::ScreenedLmHead, {DenseKernels::Mxfp8, false, KvCacheStorage::Q4KeyVq2Value}},
    // FP4-Local with --expert-a4-activations (the same head and screen): screened-lm-head measured faster on INT8 KV
    // (RTX 5090, 2026-11-02, interleaved runs, DFlash2 auto with --lm-head-draft unless plain): plain decode
    // 117.3 -> 125.0 tok/s (+6.6 %, 2 of 2), the struct fixture 378.3 -> 386.9 (+2.3 %, 3 of 3, the same text and
    // rounds: 20.24 -> 19.79 ms a round); without it the exact BF16 head took 706 us of a 9.5 ms round after a 16K
    // prompt (the screen 135 us). The formats below INT8's precision by the owner's rule above.
    // NVIDIA's NVFP4-QAD Dense8 has this configuration with an 8-bit head (q8_g32_fp16, whose rescore reads its rows by
    // warps) and its screen: measured faster there too (RTX 5090, 2026-11-18, INT8 KV, pp2048 + tg128, on-off-off-on x 2,
    // against --no-fast-path screened-lm-head): plain decode 151.4-152.3 -> 153.5-154.7 tok/s (+1.43 %), DFlash2 with
    // automatic draft lengths 221.1-222.1 -> 224.4-225.2 (+1.46 %), prefill level (+0.41 % and -0.10 %, overlapping).
    Qualification{FastPath::ScreenedLmHead, {DenseKernels::Mxfp8, true, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::ScreenedLmHead, {DenseKernels::Mxfp8, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::ScreenedLmHead, {DenseKernels::Mxfp8, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::ScreenedLmHead, {DenseKernels::Mxfp8, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::ScreenedLmHead, {DenseKernels::Mxfp8, true, KvCacheStorage::Vq2}},
    Qualification{FastPath::ScreenedLmHead, {DenseKernels::Mxfp8, true, KvCacheStorage::Q4KeyVq2Value}},
    // NVIDIA NVFP4 Dense8 (Q8 dense, its row-split q8_g32_fp16 head stored without a screen: the load fits one,
    // ops::screened_head_fit, 178.8 MB): screened-lm-head measured faster against the exact head (RTX 5090,
    // 2026-12-14, INT8 KV, decode_quality_gen 16 x (512 + 256) greedy, the BF16 P12 n-gram volume, two rounds in
    // reversed order, decode-phase seconds): plain one lane 33.26 / 33.12 -> 32.88 / 32.85 (-1.1 %, -0.8 %), DFlash2
    // auto one lane 27.40 / 26.81 -> 26.94 / 26.78 (-1.7 %, -0.1 %), two lanes 46.71 / 46.10 -> 45.03 / 44.72 (-3.6 %,
    // -3.0 %), with the screen's 178.8 MB taken from the expert cache (65 fewer frames). The greedy ids differ from the
    // exact head's in 4 (plain) to 14 (DFlash2) of 16 segments, as the stored screen's do on NVIDIA's NVFP4-QAD Dense8
    // (5 of 16, plain) and as the exact head's own plain and DFlash2 routes do (15-16 of 16); judged against the
    // lossless route (infernix_decode_quality_judge, 4,096 tokens a run) the mean regret is 0.053 -> 0.062 plain,
    // 0.087 -> 0.083 and 0.066 -> 0.037 with DFlash2 at one and two lanes. The formats below INT8's precision by the
    // owner's rule of 2026-11-01.
    Qualification{FastPath::ScreenedLmHead, {DenseKernels::Q8, true, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::ScreenedLmHead, {DenseKernels::Q8, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::ScreenedLmHead, {DenseKernels::Q8, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::ScreenedLmHead, {DenseKernels::Q8, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::ScreenedLmHead, {DenseKernels::Q8, true, KvCacheStorage::Vq2}},
    Qualification{FastPath::ScreenedLmHead, {DenseKernels::Q8, true, KvCacheStorage::Q4KeyVq2Value}},
    // Qwen4-35B-A3B Dense8 (row-split q8_g32_fp16 head and its 2-bit screen at 2,048): screened-lm-head measured faster
    // against the exact head (RTX 5090, 2026-12-05, INT8 KV, DFlash2 auto with the proposal head, decode_quality_gen
    // 16 x (512 + 256), two rounds in reversed order; decode-phase seconds summed over requests): one lane greedy
    // 7.058 / 7.071 -> 6.950 / 6.950 (-1.5 %, -1.7 %), eight lanes greedy 25.67 / 25.75 -> 24.92 / 24.86 (-2.9 %,
    // -3.5 %), the greedy ids identical in all four; sampled rounds take the exact head (one, two, four and eight lanes
    // level). The formats below INT8's precision by the owner's rule of 2026-11-01 (the head's kernels do not read the
    // KV cache).
    Qualification{FastPath::ScreenedLmHead, {DenseKernels::Q8, false, KvCacheStorage::Int8Group64, kQwen4MoeHidden}},
    Qualification{FastPath::ScreenedLmHead, {DenseKernels::Q8, false, KvCacheStorage::Fp8E4M3Row256, kQwen4MoeHidden}},
    Qualification{FastPath::ScreenedLmHead, {DenseKernels::Q8, false, KvCacheStorage::Nvfp4Group16, kQwen4MoeHidden}},
    Qualification{FastPath::ScreenedLmHead,
                  {DenseKernels::Q8, false, KvCacheStorage::Fp8KeyNvfp4Value, kQwen4MoeHidden}},
    Qualification{FastPath::ScreenedLmHead, {DenseKernels::Q8, false, KvCacheStorage::Vq2, kQwen4MoeHidden}},
    Qualification{FastPath::ScreenedLmHead, {DenseKernels::Q8, false, KvCacheStorage::Q4KeyVq2Value, kQwen4MoeHidden}},
    // Qwen4-35B-A3B's bit-exact NVFP4 and FP8 artifacts (BF16 dense, the BF16 head and its 2-bit screen at 2,048):
    // screened-lm-head measured faster against the exact head (RTX 5090, 2026-12-05, INT8 KV, decode_quality_gen
    // 16 x (512 + 256) greedy, wall seconds, A B B A): the FP8 artifact (experts in RAM, its FP8 n-gram volume) plain one
    // lane 25.45-25.52 -> 24.19-24.23 (-4.9 %), DFlash2 auto one lane 13.98-14.02 -> 13.53-13.59 (-3.2 %), plain eight
    // lanes 9.75-9.82 -> 9.59-9.66 (-1.6 %), dflash2-rows four lanes 9.73-9.74 -> 9.36-9.43 (-3.1 % to -3.8 %); the
    // bit-exact artifact (the BF16 P12 n-gram volume) plain one lane 19.72 -> 18.22-18.23 (-7.6 %). The greedy ids equal
    // the exact head's on every segment of every run. The formats below INT8's precision by the owner's rule of
    // 2026-11-01.
    Qualification{FastPath::ScreenedLmHead, {DenseKernels::Bf16, false, KvCacheStorage::Int8Group64, kQwen4MoeHidden}},
    Qualification{FastPath::ScreenedLmHead, {DenseKernels::Bf16, false, KvCacheStorage::Fp8E4M3Row256, kQwen4MoeHidden}},
    Qualification{FastPath::ScreenedLmHead, {DenseKernels::Bf16, false, KvCacheStorage::Nvfp4Group16, kQwen4MoeHidden}},
    Qualification{FastPath::ScreenedLmHead,
                  {DenseKernels::Bf16, false, KvCacheStorage::Fp8KeyNvfp4Value, kQwen4MoeHidden}},
    Qualification{FastPath::ScreenedLmHead, {DenseKernels::Bf16, false, KvCacheStorage::Vq2, kQwen4MoeHidden}},
    Qualification{FastPath::ScreenedLmHead, {DenseKernels::Bf16, false, KvCacheStorage::Q4KeyVq2Value, kQwen4MoeHidden}},
    Qualification{FastPath::F16AccumulatePrefill, {DenseKernels::Mxfp8, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::F16AccumulatePrefill, {DenseKernels::Mxfp8, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::F16AccumulatePrefill, {DenseKernels::Mxfp8, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::F16AccumulatePrefill, {DenseKernels::Mxfp8, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::F16AccumulatePrefill, {DenseKernels::Mxfp8, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::F16AccumulatePrefill, {DenseKernels::Mxfp8, false, KvCacheStorage::Q4KeyVq2Value}},
    // FP4-Local with --expert-a4-activations (the same MXFP8 dense kernels): f16-accumulate-prefill measured faster on
    // INT8 KV (RTX 5090, 2026-11-02, interleaved): pp32768 11,891 -> 12,567 tok/s (+5.7 %, 2 of 2); pp1024 and pp4096
    // within their spread. The formats below INT8's precision by the owner's rule above.
    Qualification{FastPath::F16AccumulatePrefill, {DenseKernels::Mxfp8, true, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::F16AccumulatePrefill, {DenseKernels::Mxfp8, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::F16AccumulatePrefill, {DenseKernels::Mxfp8, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::F16AccumulatePrefill, {DenseKernels::Mxfp8, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::F16AccumulatePrefill, {DenseKernels::Mxfp8, true, KvCacheStorage::Vq2}},
    Qualification{FastPath::F16AccumulatePrefill, {DenseKernels::Mxfp8, true, KvCacheStorage::Q4KeyVq2Value}},
    // prefill-groups on NVIDIA's NVFP4-QAD Dense8 (MXFP8 dense, 4-bit experts; FP4-Local --expert-a4-activations shares
    // the configuration), by the owner's decision (2026-11-29) ahead of a gate, where measured faster by the whole
    // workload's time: -pg 32,128;200,128 at 2 and 4 requests, plain and DFlash2, two ABBA rounds (RTX 5090), the
    // makespan lower in 16 of 16 cell-rounds on BF16 KV (-2.4 to -8.2 %) and on INT8 KV (-1.8 to -7.6 %). The formats
    // below INT8's precision by the owner's rule of 2026-11-01 (the path changes no KV arithmetic).
    Qualification{FastPath::PrefillGroups, {DenseKernels::Mxfp8, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::PrefillGroups, {DenseKernels::Mxfp8, true, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::PrefillGroups, {DenseKernels::Mxfp8, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::PrefillGroups, {DenseKernels::Mxfp8, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::PrefillGroups, {DenseKernels::Mxfp8, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::PrefillGroups, {DenseKernels::Mxfp8, true, KvCacheStorage::Vq2}},
    Qualification{FastPath::PrefillGroups, {DenseKernels::Mxfp8, true, KvCacheStorage::Q4KeyVq2Value}},
    // Qwen4-35B-A3B (hidden 2,048; Dense8's Q8 dense and the bit-exact artifact's BF16, 16-bit expert activations):
    // the request-coupling paths on every KV format by the owner's decision (2026-12-04), ahead of a gate, as
    // Flash-Next's were; one quality run with them all on follows (against SGLang on the same checkpoint; postponed by
    // the owner, 2026-12-04). Measured: two
    // lanes of DFlash2 (sampled, 16 segments of 512 + 256 tokens, Dense8, INT8 KV, RTX 5090, 2026-12-04) 7.82 / 7.74 s
    // with dflash2-pairs against 9.87 / 9.83 s without (27 % faster).
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Q8, false, KvCacheStorage::BFloat16, kQwen4MoeHidden}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Q8, false, KvCacheStorage::Int8Group64, kQwen4MoeHidden}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Q8, false, KvCacheStorage::Fp8E4M3Row256, kQwen4MoeHidden}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Q8, false, KvCacheStorage::Nvfp4Group16, kQwen4MoeHidden}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Q8, false, KvCacheStorage::Fp8KeyNvfp4Value, kQwen4MoeHidden}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Q8, false, KvCacheStorage::Vq2, kQwen4MoeHidden}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Q8, false, KvCacheStorage::Q4KeyVq2Value, kQwen4MoeHidden}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Bf16, false, KvCacheStorage::BFloat16, kQwen4MoeHidden}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Bf16, false, KvCacheStorage::Int8Group64, kQwen4MoeHidden}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Bf16, false, KvCacheStorage::Fp8E4M3Row256, kQwen4MoeHidden}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Bf16, false, KvCacheStorage::Nvfp4Group16, kQwen4MoeHidden}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Bf16, false, KvCacheStorage::Fp8KeyNvfp4Value, kQwen4MoeHidden}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Bf16, false, KvCacheStorage::Vq2, kQwen4MoeHidden}},
    Qualification{FastPath::AdaptiveSpeculation, {DenseKernels::Bf16, false, KvCacheStorage::Q4KeyVq2Value, kQwen4MoeHidden}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Q8, false, KvCacheStorage::BFloat16, kQwen4MoeHidden}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Q8, false, KvCacheStorage::Int8Group64, kQwen4MoeHidden}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Q8, false, KvCacheStorage::Fp8E4M3Row256, kQwen4MoeHidden}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Q8, false, KvCacheStorage::Nvfp4Group16, kQwen4MoeHidden}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Q8, false, KvCacheStorage::Fp8KeyNvfp4Value, kQwen4MoeHidden}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Q8, false, KvCacheStorage::Vq2, kQwen4MoeHidden}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Q8, false, KvCacheStorage::Q4KeyVq2Value, kQwen4MoeHidden}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Bf16, false, KvCacheStorage::BFloat16, kQwen4MoeHidden}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Bf16, false, KvCacheStorage::Int8Group64, kQwen4MoeHidden}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Bf16, false, KvCacheStorage::Fp8E4M3Row256, kQwen4MoeHidden}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Bf16, false, KvCacheStorage::Nvfp4Group16, kQwen4MoeHidden}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Bf16, false, KvCacheStorage::Fp8KeyNvfp4Value, kQwen4MoeHidden}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Bf16, false, KvCacheStorage::Vq2, kQwen4MoeHidden}},
    Qualification{FastPath::DFlash2Pairs, {DenseKernels::Bf16, false, KvCacheStorage::Q4KeyVq2Value, kQwen4MoeHidden}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Q8, false, KvCacheStorage::BFloat16, kQwen4MoeHidden}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Q8, false, KvCacheStorage::Int8Group64, kQwen4MoeHidden}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Q8, false, KvCacheStorage::Fp8E4M3Row256, kQwen4MoeHidden}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Q8, false, KvCacheStorage::Nvfp4Group16, kQwen4MoeHidden}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Q8, false, KvCacheStorage::Fp8KeyNvfp4Value, kQwen4MoeHidden}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Q8, false, KvCacheStorage::Vq2, kQwen4MoeHidden}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Q8, false, KvCacheStorage::Q4KeyVq2Value, kQwen4MoeHidden}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Bf16, false, KvCacheStorage::BFloat16, kQwen4MoeHidden}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Bf16, false, KvCacheStorage::Int8Group64, kQwen4MoeHidden}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Bf16, false, KvCacheStorage::Fp8E4M3Row256, kQwen4MoeHidden}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Bf16, false, KvCacheStorage::Nvfp4Group16, kQwen4MoeHidden}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Bf16, false, KvCacheStorage::Fp8KeyNvfp4Value, kQwen4MoeHidden}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Bf16, false, KvCacheStorage::Vq2, kQwen4MoeHidden}},
    Qualification{FastPath::FreeCacheResume, {DenseKernels::Bf16, false, KvCacheStorage::Q4KeyVq2Value, kQwen4MoeHidden}},
    Qualification{FastPath::Preemption, {DenseKernels::Q8, false, KvCacheStorage::BFloat16, kQwen4MoeHidden}},
    Qualification{FastPath::Preemption, {DenseKernels::Q8, false, KvCacheStorage::Int8Group64, kQwen4MoeHidden}},
    Qualification{FastPath::Preemption, {DenseKernels::Q8, false, KvCacheStorage::Fp8E4M3Row256, kQwen4MoeHidden}},
    Qualification{FastPath::Preemption, {DenseKernels::Q8, false, KvCacheStorage::Nvfp4Group16, kQwen4MoeHidden}},
    Qualification{FastPath::Preemption, {DenseKernels::Q8, false, KvCacheStorage::Fp8KeyNvfp4Value, kQwen4MoeHidden}},
    Qualification{FastPath::Preemption, {DenseKernels::Q8, false, KvCacheStorage::Vq2, kQwen4MoeHidden}},
    Qualification{FastPath::Preemption, {DenseKernels::Q8, false, KvCacheStorage::Q4KeyVq2Value, kQwen4MoeHidden}},
    Qualification{FastPath::Preemption, {DenseKernels::Bf16, false, KvCacheStorage::BFloat16, kQwen4MoeHidden}},
    Qualification{FastPath::Preemption, {DenseKernels::Bf16, false, KvCacheStorage::Int8Group64, kQwen4MoeHidden}},
    Qualification{FastPath::Preemption, {DenseKernels::Bf16, false, KvCacheStorage::Fp8E4M3Row256, kQwen4MoeHidden}},
    Qualification{FastPath::Preemption, {DenseKernels::Bf16, false, KvCacheStorage::Nvfp4Group16, kQwen4MoeHidden}},
    Qualification{FastPath::Preemption, {DenseKernels::Bf16, false, KvCacheStorage::Fp8KeyNvfp4Value, kQwen4MoeHidden}},
    Qualification{FastPath::Preemption, {DenseKernels::Bf16, false, KvCacheStorage::Vq2, kQwen4MoeHidden}},
    Qualification{FastPath::Preemption, {DenseKernels::Bf16, false, KvCacheStorage::Q4KeyVq2Value, kQwen4MoeHidden}},
    // Qwen4-35B-A3B's rounds of two to four rows (dflash2-rows; its resident experts), measured faster on Dense8 with
    // INT8 KV (RTX 5090, 2026-12-04; infernix_decode_quality_gen, 16 segments of 512 + 256 tokens, wall seconds
    // without it -> with it, two runs each): two lanes sampled at temperature 1 7.51-7.53 -> 7.13-7.18 s, greedy
    // 7.01-7.02 -> 6.49; three lanes greedy 7.54-7.55 -> 6.29-6.30; eight lanes sampled 4.60 -> 4.59-4.61 (rounds of
    // eight rows decode plain). Before the startup capture held the rows rounds' graphs (the rows arm captured them at
    // their first use): three lanes sampled 7.61-7.65 -> 6.49-6.50, four 6.49-6.51 -> 5.65, four greedy 6.49-6.50 ->
    // 5.55. Each round then proposing only the drafts it can verify (in exact arithmetic the full block's first),
    // against the full block: four lanes 5.63 -> 5.41 sampled and 5.52 -> 5.32 greedy, three 6.50 -> 6.18, two
    // 7.16-7.19 -> 7.08. Rounds wider than 8 columns lost (a route step: 8.9 ms a round at 8 columns, 11.7 at 9), so
    // the path caps a round at 8. Greedy output equalled plain decode on all 16 measured segments at two to four
    // lanes. Registered by the owner's rule for request-coupling paths (2026-12-04). With offloaded experts (the FP8
    // artifact, BF16 dense; 2026-12-05) the path takes rounds of up to seven rows, one draft a row past four
    // (program_impl.h, kRowsOffloadedMaxRows: there two lanes took 4.3 %, three 17.5 %, four 15.8 %, five 6 %, six
    // 1.6 % and seven 0.8 % less time, eight level); the 8-column cap above holds with resident experts. Since
    // 2026-12-06 rounds of eight rows draft too where their 16-column calls keep the fork route (the exclusive expert
    // layout: eight lanes 6.9 % less time than plain rounds of eight). Its offloaded rounds of five to eight rows
    // verify past 8 columns on other kernels of the same precision, so greedy output there is not plain decoding's
    // (2026-12-06, 16 x (512 + 256), INT8 KV: against decoding without the path, other tokens on 16 of 16 segments
    // at six lanes and 15 at seven, six lanes against seven on 13, decoding without it the same at six and seven lanes
    // on all 16; coherent near-tie choices; rounds of eight rows against plain decoding 14 of 16, plain the same at
    // six and eight lanes on all 16).
    Qualification{FastPath::DFlash2Rows, {DenseKernels::Q8, false, KvCacheStorage::BFloat16, kQwen4MoeHidden}},
    Qualification{FastPath::DFlash2Rows, {DenseKernels::Q8, false, KvCacheStorage::Int8Group64, kQwen4MoeHidden}},
    Qualification{FastPath::DFlash2Rows, {DenseKernels::Q8, false, KvCacheStorage::Fp8E4M3Row256, kQwen4MoeHidden}},
    Qualification{FastPath::DFlash2Rows, {DenseKernels::Q8, false, KvCacheStorage::Nvfp4Group16, kQwen4MoeHidden}},
    Qualification{FastPath::DFlash2Rows, {DenseKernels::Q8, false, KvCacheStorage::Fp8KeyNvfp4Value, kQwen4MoeHidden}},
    Qualification{FastPath::DFlash2Rows, {DenseKernels::Q8, false, KvCacheStorage::Vq2, kQwen4MoeHidden}},
    Qualification{FastPath::DFlash2Rows, {DenseKernels::Q8, false, KvCacheStorage::Q4KeyVq2Value, kQwen4MoeHidden}},
    Qualification{FastPath::DFlash2Rows, {DenseKernels::Bf16, false, KvCacheStorage::BFloat16, kQwen4MoeHidden}},
    Qualification{FastPath::DFlash2Rows, {DenseKernels::Bf16, false, KvCacheStorage::Int8Group64, kQwen4MoeHidden}},
    Qualification{FastPath::DFlash2Rows, {DenseKernels::Bf16, false, KvCacheStorage::Fp8E4M3Row256, kQwen4MoeHidden}},
    Qualification{FastPath::DFlash2Rows, {DenseKernels::Bf16, false, KvCacheStorage::Nvfp4Group16, kQwen4MoeHidden}},
    Qualification{FastPath::DFlash2Rows, {DenseKernels::Bf16, false, KvCacheStorage::Fp8KeyNvfp4Value, kQwen4MoeHidden}},
    Qualification{FastPath::DFlash2Rows, {DenseKernels::Bf16, false, KvCacheStorage::Vq2, kQwen4MoeHidden}},
    Qualification{FastPath::DFlash2Rows, {DenseKernels::Bf16, false, KvCacheStorage::Q4KeyVq2Value, kQwen4MoeHidden}},
    // Qwen4-35B-A3B's MTP rounds of two or more rows (mtp-rows: one verify call for every row's MTP chain, the drafts
    // per row chosen each round from the cut's calibrated acceptance against the measured round costs, a plain round
    // where drafting does not pay; the rows caps of dflash2-rows above), in place of pair rounds and plain rounds of
    // three or more rows. Measured (RTX 5090, 2026-12-08; infernix_decode_quality_gen, INT8 KV, 16 segments of 512 +
    // 256 tokens, --spec mtp with --draft-tokens auto, generated tok/s without it -> with it, two runs each,
    // alternating arms). Dense8: greedy two lanes 729-734 -> 792-804, three 623-628 -> 841, four 756-759 -> 958, six
    // 870-872 -> 937-939, eight 1,076-1,093 -> 1,075-1,076 (level; rounds of eight rows are plain at the resident
    // 8-column cap); sampled at temperature 1 two 627 -> 654-669, three 592-604 -> 767-770, four 715-717 -> 873-882,
    // six 839-840 -> 906-909, eight 1,042-1,046 -> 1,048-1,062. The bit-exact artifact: greedy two 623 -> 677-683, four
    // 633-636 -> 843, eight 936-946 -> 926-935 (-1.1 %, the ranges apart; its rounds there all but 16 of ~4,060 plain;
    // level in a rerun the same day, 922-926 -> 924-925); sampled two 511-513 -> 534-538, four 575-584 -> 739-740,
    // eight 878-882 -> 877-879. The FP8 artifact (offloaded experts, rounds of up to eight rows): greedy two 370-371 ->
    // 389, four 361-363 -> 438-440, eight 419-421 -> 482; sampled two 313-314 -> 324-328, four 343 -> 409-415, eight
    // 409-411 -> 461. Greedy tokens against decoding without it (16 segments): Dense8 14, 14, 15, 16 and 16 equal at
    // two, three, four, six and eight lanes, the bit-exact artifact 12, 15 and 16 at two, four and eight, FP8 15, 15
    // and 2 at two, four and eight (dflash2-rows also 2: rounds past 8 columns verify on other kernels), first apart
    // between the 11th and 192nd token. Of the 12 segments parting at two to four lanes, 7 give one-lane decoding's
    // tokens (decoding without the path parted from it there) and 5 their own, coherent near-tie choices. Registered by
    // the owner's rule for request-coupling paths (2026-12-04).
    Qualification{FastPath::MtpRows, {DenseKernels::Q8, false, KvCacheStorage::BFloat16, kQwen4MoeHidden}},
    Qualification{FastPath::MtpRows, {DenseKernels::Q8, false, KvCacheStorage::Int8Group64, kQwen4MoeHidden}},
    Qualification{FastPath::MtpRows, {DenseKernels::Q8, false, KvCacheStorage::Fp8E4M3Row256, kQwen4MoeHidden}},
    Qualification{FastPath::MtpRows, {DenseKernels::Q8, false, KvCacheStorage::Nvfp4Group16, kQwen4MoeHidden}},
    Qualification{FastPath::MtpRows, {DenseKernels::Q8, false, KvCacheStorage::Fp8KeyNvfp4Value, kQwen4MoeHidden}},
    Qualification{FastPath::MtpRows, {DenseKernels::Q8, false, KvCacheStorage::Vq2, kQwen4MoeHidden}},
    Qualification{FastPath::MtpRows, {DenseKernels::Q8, false, KvCacheStorage::Q4KeyVq2Value, kQwen4MoeHidden}},
    Qualification{FastPath::MtpRows, {DenseKernels::Bf16, false, KvCacheStorage::BFloat16, kQwen4MoeHidden}},
    Qualification{FastPath::MtpRows, {DenseKernels::Bf16, false, KvCacheStorage::Int8Group64, kQwen4MoeHidden}},
    Qualification{FastPath::MtpRows, {DenseKernels::Bf16, false, KvCacheStorage::Fp8E4M3Row256, kQwen4MoeHidden}},
    Qualification{FastPath::MtpRows, {DenseKernels::Bf16, false, KvCacheStorage::Nvfp4Group16, kQwen4MoeHidden}},
    Qualification{FastPath::MtpRows, {DenseKernels::Bf16, false, KvCacheStorage::Fp8KeyNvfp4Value, kQwen4MoeHidden}},
    Qualification{FastPath::MtpRows, {DenseKernels::Bf16, false, KvCacheStorage::Vq2, kQwen4MoeHidden}},
    Qualification{FastPath::MtpRows, {DenseKernels::Bf16, false, KvCacheStorage::Q4KeyVq2Value, kQwen4MoeHidden}},
    // Qwen3.8-Flash-Next's MTP rounds of two or more rows (mtp-rows), on every configuration adaptive-speculation (its
    // two-row MTP rounds) is registered on, by the owner's decision (2026-12-08). Measured on the QAD Dense8 artifact
    // (RTX 5090, 2026-12-08; infernix_decode_quality_gen, INT8 KV, 16 segments of 512 + 256 tokens, MTP auto, generated
    // tok/s without it -> with it): two lanes greedy 171-174 -> 174-175, sampled 164-167 -> 165-166; four greedy 153-154
    // -> 165-167, sampled 142-144 -> 158-160; six greedy 143.7-147.6 -> 143.2-146.8, sampled 139.4-141.2 ->
    // 140.7-142.5; eight greedy 140.5-140.9 -> 136.0-137.1 (-3.0 %, in two sessions), sampled 130.9-131.0 ->
    // 134.1-134.6. At eight lanes its fixed parts (36 more startup graphs, 23 of 8,859 expert-cache frames) left the
    // expert cache's hit rate and the tokens as they were where its rounds were kept from drafting (61.3-61.4 % against
    // 61.4 %); drafting gave other greedy tokens on 13-14 of 16 segments, whose text hit the cache 60.6-60.7 %: the
    // greedy loss comes with that text (qwen4_35b_a3b-design.md §12.1). Greedy output depends on the requests beside a
    // row (rounds of five to seven rows verify past 8 columns on other kernels).
    Qualification{FastPath::MtpRows, {DenseKernels::Q8, true, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::MtpRows, {DenseKernels::Q8, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::MtpRows, {DenseKernels::Q8, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::MtpRows, {DenseKernels::Q8, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::MtpRows, {DenseKernels::Q8, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::MtpRows, {DenseKernels::Q8, true, KvCacheStorage::Vq2}},
    Qualification{FastPath::MtpRows, {DenseKernels::Q8, true, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::MtpRows, {DenseKernels::Ggml, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::MtpRows, {DenseKernels::Ggml, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::MtpRows, {DenseKernels::Ggml, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::MtpRows, {DenseKernels::Ggml, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::MtpRows, {DenseKernels::Ggml, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::MtpRows, {DenseKernels::Ggml, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::MtpRows, {DenseKernels::Ggml, false, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::MtpRows, {DenseKernels::Bf16, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::MtpRows, {DenseKernels::Bf16, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::MtpRows, {DenseKernels::Bf16, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::MtpRows, {DenseKernels::Bf16, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::MtpRows, {DenseKernels::Bf16, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::MtpRows, {DenseKernels::Bf16, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::MtpRows, {DenseKernels::Bf16, false, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::MtpRows, {DenseKernels::Bf16, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::MtpRows, {DenseKernels::Bf16, true, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::MtpRows, {DenseKernels::Bf16, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::MtpRows, {DenseKernels::Bf16, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::MtpRows, {DenseKernels::Bf16, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::MtpRows, {DenseKernels::Bf16, true, KvCacheStorage::Vq2}},
    Qualification{FastPath::MtpRows, {DenseKernels::Bf16, true, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::MtpRows, {DenseKernels::Fp8Row, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::MtpRows, {DenseKernels::Fp8Row, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::MtpRows, {DenseKernels::Fp8Row, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::MtpRows, {DenseKernels::Fp8Row, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::MtpRows, {DenseKernels::Fp8Row, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::MtpRows, {DenseKernels::Fp8Row, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::MtpRows, {DenseKernels::Fp8Row, false, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::MtpRows, {DenseKernels::Mxfp8, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::MtpRows, {DenseKernels::Mxfp8, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::MtpRows, {DenseKernels::Mxfp8, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::MtpRows, {DenseKernels::Mxfp8, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::MtpRows, {DenseKernels::Mxfp8, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::MtpRows, {DenseKernels::Mxfp8, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::MtpRows, {DenseKernels::Mxfp8, false, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::MtpRows, {DenseKernels::Mxfp8, true, KvCacheStorage::BFloat16}},
    Qualification{FastPath::MtpRows, {DenseKernels::Mxfp8, true, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::MtpRows, {DenseKernels::Mxfp8, true, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::MtpRows, {DenseKernels::Mxfp8, true, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::MtpRows, {DenseKernels::Mxfp8, true, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::MtpRows, {DenseKernels::Mxfp8, true, KvCacheStorage::Vq2}},
    Qualification{FastPath::MtpRows, {DenseKernels::Mxfp8, true, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::MtpRows, {DenseKernels::Q8, false, KvCacheStorage::BFloat16}},
    Qualification{FastPath::MtpRows, {DenseKernels::Q8, false, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::MtpRows, {DenseKernels::Q8, false, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::MtpRows, {DenseKernels::Q8, false, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::MtpRows, {DenseKernels::Q8, false, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::MtpRows, {DenseKernels::Q8, false, KvCacheStorage::Vq2}},
    Qualification{FastPath::MtpRows, {DenseKernels::Q8, false, KvCacheStorage::Q4KeyVq2Value}},
    // Qwen4-35B-A3B's NVFP4 prompt experts on three A4 terms (expert-a4-residual-3: the wide prompt calls' x and h as
    // three NVFP4 terms each on the FP4 tensor cores; decode and verification calls keep the exact route,
    // Forward::expert_wide_a16), in place of the 16-bit prompt class (every prompt expert on BF16 tensor cores with FP32
    // sums), by the owner's rule of 2026-12-06: registered if about the 16-bit route's quality and faster than the
    // fastest 16-bit route. Measured on each NVFP4 artifact (RTX 5090, 2026-12-06; infernix-serve, INT8 KV, drafting
    // off, one generated token, arms A B B A, the median of the per-prompt changes; a request's wall time varies by up
    // to ~30 % between runs at the short sizes). Dense8 (Q8 dense): KL at 4,096-token windows (stride 3,072, 112,641
    // positions, INT8 KV) against the bit-exact artifact on --lossless with BF16 KV: the 16-bit route 0.019344 (top-1
    // 0.94309), three terms 0.019360 (0.94281), two 0.019709 (0.9421); against Dense8's 16-bit route: three terms
    // 0.011463 (0.9574), two 0.012275 (0.9555). Speed against the 16-bit route with the TMA feeds and the exact combine
    // fold: 12 prompts of ~8K tokens +7.43 % (12 of 12 faster, +2.18..+11.26; an earlier window +6.93 %, 12 of 12); 100
    // prompts each of ~1K tokens +5.39 % (63 of 100), ~600 +2.36 % (58 of 100) and ~300 -0.31 % (49 of 100; the arm
    // means +1.4 %): level there within the resolution. The bit-exact artifact (BF16 dense; the FP8 artifact shares its
    // key, and fast_path_applies keeps the A4 routes off its block-FP8 banks): KL on the same windows 0.018876 (top-1
    // 0.9445) against its 16-bit route's 0.018633 (0.9443); speed against its 16-bit route with the exact combine fold
    // (the same binary, decision rule fixed before the run): ~8K +7.72 % (12 of 12, +4.70..+10.95), ~1K +0.81 % (52 of
    // 100; each prompt's faster run of the two arms +6.79 %, 75 of 100), ~600 +4.70 % (69 of 100) and ~300 +3.25 % (60
    // of 100). `--a8-activations` takes two terms in their place (A8Routes::a4r_experts_prefill:
    // three there measured 6.04 % slower, 0 of 12 faster, at ~8K tokens; KL against the lossless reference 0.022850
    // against two terms' 0.023478) and `--expert-a4-activations` its W4A4 prompt calls (select_fast_paths). Earlier, on
    // Dense8 against the exact integer limbs (2026-12-04; infernix_bench, 3 repetitions after a warm-up, arms D A A3 A3 A
    // D): two terms pp4096 15,888 -> 21,400-21,419 tok/s (+34.8 %), pp16384 15,737 -> 20,680-20,696 (+31.5 %); three
    // terms 20,479-20,482 and 19,800-19,817.
    Qualification{FastPath::ExpertA4Residual3, {DenseKernels::Q8, false, KvCacheStorage::BFloat16, kQwen4MoeHidden}},
    Qualification{FastPath::ExpertA4Residual3, {DenseKernels::Q8, false, KvCacheStorage::Int8Group64, kQwen4MoeHidden}},
    Qualification{FastPath::ExpertA4Residual3, {DenseKernels::Q8, false, KvCacheStorage::Fp8E4M3Row256, kQwen4MoeHidden}},
    Qualification{FastPath::ExpertA4Residual3, {DenseKernels::Q8, false, KvCacheStorage::Nvfp4Group16, kQwen4MoeHidden}},
    Qualification{FastPath::ExpertA4Residual3,
                  {DenseKernels::Q8, false, KvCacheStorage::Fp8KeyNvfp4Value, kQwen4MoeHidden}},
    Qualification{FastPath::ExpertA4Residual3, {DenseKernels::Q8, false, KvCacheStorage::Vq2, kQwen4MoeHidden}},
    Qualification{FastPath::ExpertA4Residual3, {DenseKernels::Q8, false, KvCacheStorage::Q4KeyVq2Value, kQwen4MoeHidden}},
    Qualification{FastPath::ExpertA4Residual3, {DenseKernels::Bf16, false, KvCacheStorage::BFloat16, kQwen4MoeHidden}},
    Qualification{FastPath::ExpertA4Residual3,
                  {DenseKernels::Bf16, false, KvCacheStorage::Int8Group64, kQwen4MoeHidden}},
    Qualification{FastPath::ExpertA4Residual3,
                  {DenseKernels::Bf16, false, KvCacheStorage::Fp8E4M3Row256, kQwen4MoeHidden}},
    Qualification{FastPath::ExpertA4Residual3,
                  {DenseKernels::Bf16, false, KvCacheStorage::Nvfp4Group16, kQwen4MoeHidden}},
    Qualification{FastPath::ExpertA4Residual3,
                  {DenseKernels::Bf16, false, KvCacheStorage::Fp8KeyNvfp4Value, kQwen4MoeHidden}},
    Qualification{FastPath::ExpertA4Residual3, {DenseKernels::Bf16, false, KvCacheStorage::Vq2, kQwen4MoeHidden}},
    Qualification{FastPath::ExpertA4Residual3,
                  {DenseKernels::Bf16, false, KvCacheStorage::Q4KeyVq2Value, kQwen4MoeHidden}},
    // Qwen4-35B-A3B Dense8's wide Q8 dense projections of prefill calls on int8 tensor cores, each activation a 16-bit
    // fixed point per 32 values as two int8 limbs (q8-dual-int8; RMS error against the FP64 sums 0.58-0.92x the exact
    // route's, infernix_q8_dual_int8_test). infernix_bench, Dense8, INT8 KV, production drafting, 3 repetitions after a
    // warm-up, arms D X A A X D (2026-12-05): pp4096 22,078-22,090 -> 22,630-22,767 tok/s (+2.5-3.1 %), pp16384
    // 21,258-21,289 -> 21,798-21,809 (+2.4-2.6 %); a second window, arms D N A A N D (N: --no-fast-path q8-dual-int8),
    // pp4096 21,987-22,080 -> 22,754-22,768 (+3.1-3.6 %), pp16384 21,254-21,271 -> 21,855-21,873 (+2.7-2.9 %). It
    // couples nothing: every prefill call of an admitted problem
    // takes it. Registered by the owner's fast-path rule; every KV format (the dense projections do not read the KV).
    Qualification{FastPath::Q8DualInt8, {DenseKernels::Q8, false, KvCacheStorage::BFloat16, kQwen4MoeHidden}},
    Qualification{FastPath::Q8DualInt8, {DenseKernels::Q8, false, KvCacheStorage::Int8Group64, kQwen4MoeHidden}},
    Qualification{FastPath::Q8DualInt8, {DenseKernels::Q8, false, KvCacheStorage::Fp8E4M3Row256, kQwen4MoeHidden}},
    Qualification{FastPath::Q8DualInt8, {DenseKernels::Q8, false, KvCacheStorage::Nvfp4Group16, kQwen4MoeHidden}},
    Qualification{FastPath::Q8DualInt8, {DenseKernels::Q8, false, KvCacheStorage::Fp8KeyNvfp4Value, kQwen4MoeHidden}},
    Qualification{FastPath::Q8DualInt8, {DenseKernels::Q8, false, KvCacheStorage::Vq2, kQwen4MoeHidden}},
    Qualification{FastPath::Q8DualInt8, {DenseKernels::Q8, false, KvCacheStorage::Q4KeyVq2Value, kQwen4MoeHidden}},
    // Qwen4-35B-A3B FP8's block-FP8 prompt experts on two MXFP8 terms per activation (expert-fp8-pair; fast_path_applies
    // admits block-FP8 banks only, so the bit-exact NVFP4 artifact sharing these entries never takes it). Op level
    // (infernix_offloaded_moe_fp8_test with a 300x channel and a zero group, RTX 5090, 2026-12-05): RMS error
    // 1.1e-6..4.8e-5 of the BF16-rounded FP64 oracle and 5.0e-5..1.3e-4 against the exact limb route; the expert pass
    // at 4,096 tokens 6.37 -> 3.09 ms (2.06x), at 16,384 20.63 -> 9.25 ms (2.23x). End to end (infernix_bench, INT8 KV,
    // own FP8 n-gram volume, -r 3, fresh process and expert state, arms X P P X): pp4096 4,806-4,808 -> 4,873-4,877
    // tok/s (+1.4 %), pp16384 11,110-11,125 -> 16,367-16,390 (+47.3 %). Perplexity quick set (INT8 KV) 4.7109 against
    // the exact route's 4.7094, KL 1.14e-2, top-1 96.1 % (two precise routes differ by ~1.8e-2 on these windows).
    // Registered by the owner's fast-path rule; every KV format (the expert tiles do not read the KV).
    Qualification{FastPath::ExpertFp8Pair, {DenseKernels::Bf16, false, KvCacheStorage::BFloat16, kQwen4MoeHidden}},
    Qualification{FastPath::ExpertFp8Pair, {DenseKernels::Bf16, false, KvCacheStorage::Int8Group64, kQwen4MoeHidden}},
    Qualification{FastPath::ExpertFp8Pair, {DenseKernels::Bf16, false, KvCacheStorage::Fp8E4M3Row256, kQwen4MoeHidden}},
    Qualification{FastPath::ExpertFp8Pair, {DenseKernels::Bf16, false, KvCacheStorage::Nvfp4Group16, kQwen4MoeHidden}},
    Qualification{FastPath::ExpertFp8Pair,
                  {DenseKernels::Bf16, false, KvCacheStorage::Fp8KeyNvfp4Value, kQwen4MoeHidden}},
    Qualification{FastPath::ExpertFp8Pair, {DenseKernels::Bf16, false, KvCacheStorage::Vq2, kQwen4MoeHidden}},
    Qualification{FastPath::ExpertFp8Pair, {DenseKernels::Bf16, false, KvCacheStorage::Q4KeyVq2Value, kQwen4MoeHidden}},
    // Qwen4-35B-A3B's kernel fast-path sweep (the owner's decision 7 and fast-path rule, 2026-12-04/05; Dense8, INT8 KV,
    // RTX 5090, arms D X X D). router-mma (the prefill router [257, 2048] on BF16 tensor cores: products exact in FP32,
    // another summation order), infernix_bench with production drafting, 3 repetitions after a warm-up: pp4096
    // 21,396-21,448 -> 21,950-22,040 tok/s (+2.7 %), pp16384 20,681-20,701 -> 21,216-21,222 (+2.5 %).
    // qsa-prepare-fused (the QSA decode prepare in one kernel per KV format; its decode gate passed on Flash-Next at
    // 1,024 segments), decode_quality_gen 16 x (512 + 256): plain one request 15.17 -> 14.87-14.91 s (-1.9 %, the same
    // steps); DFlash2 one request 9.32 -> 8.56-8.61 and four requests 4.83 -> 4.75-4.77, with other text (its rounding
    // changes the sampled tokens). The bit-exact artifact takes Dense8's timing (the same router and QSA kernels).
    // Not registered: q8-sliced-k (level to 0.4 % slower), gdn-f16-accumulate (pp4096 +2.1 %, pp16384 +2.2 %, but the
    // compensated chunk arithmetic's state error 6.0e-5 against its 9.8e-4: the owner's call, as on FP4-Local),
    // fp16-gdn-state (plain decode -1.0 %, the recurrent state rounded to FP16 every step: a precision question first).
    Qualification{FastPath::RouterMma, {DenseKernels::Q8, false, KvCacheStorage::BFloat16, kQwen4MoeHidden}},
    Qualification{FastPath::RouterMma, {DenseKernels::Q8, false, KvCacheStorage::Int8Group64, kQwen4MoeHidden}},
    Qualification{FastPath::RouterMma, {DenseKernels::Q8, false, KvCacheStorage::Fp8E4M3Row256, kQwen4MoeHidden}},
    Qualification{FastPath::RouterMma, {DenseKernels::Q8, false, KvCacheStorage::Nvfp4Group16, kQwen4MoeHidden}},
    Qualification{FastPath::RouterMma, {DenseKernels::Q8, false, KvCacheStorage::Fp8KeyNvfp4Value, kQwen4MoeHidden}},
    Qualification{FastPath::RouterMma, {DenseKernels::Q8, false, KvCacheStorage::Vq2, kQwen4MoeHidden}},
    Qualification{FastPath::RouterMma, {DenseKernels::Q8, false, KvCacheStorage::Q4KeyVq2Value, kQwen4MoeHidden}},
    Qualification{FastPath::RouterMma, {DenseKernels::Bf16, false, KvCacheStorage::BFloat16, kQwen4MoeHidden}},
    Qualification{FastPath::RouterMma, {DenseKernels::Bf16, false, KvCacheStorage::Int8Group64, kQwen4MoeHidden}},
    Qualification{FastPath::RouterMma, {DenseKernels::Bf16, false, KvCacheStorage::Fp8E4M3Row256, kQwen4MoeHidden}},
    Qualification{FastPath::RouterMma, {DenseKernels::Bf16, false, KvCacheStorage::Nvfp4Group16, kQwen4MoeHidden}},
    Qualification{FastPath::RouterMma, {DenseKernels::Bf16, false, KvCacheStorage::Fp8KeyNvfp4Value, kQwen4MoeHidden}},
    Qualification{FastPath::RouterMma, {DenseKernels::Bf16, false, KvCacheStorage::Vq2, kQwen4MoeHidden}},
    Qualification{FastPath::RouterMma, {DenseKernels::Bf16, false, KvCacheStorage::Q4KeyVq2Value, kQwen4MoeHidden}},
    Qualification{FastPath::QsaPrepareFused, {DenseKernels::Q8, false, KvCacheStorage::BFloat16, kQwen4MoeHidden}},
    Qualification{FastPath::QsaPrepareFused, {DenseKernels::Q8, false, KvCacheStorage::Int8Group64, kQwen4MoeHidden}},
    Qualification{FastPath::QsaPrepareFused, {DenseKernels::Q8, false, KvCacheStorage::Fp8E4M3Row256, kQwen4MoeHidden}},
    Qualification{FastPath::QsaPrepareFused, {DenseKernels::Q8, false, KvCacheStorage::Nvfp4Group16, kQwen4MoeHidden}},
    Qualification{FastPath::QsaPrepareFused,
                  {DenseKernels::Q8, false, KvCacheStorage::Fp8KeyNvfp4Value, kQwen4MoeHidden}},
    Qualification{FastPath::QsaPrepareFused, {DenseKernels::Bf16, false, KvCacheStorage::BFloat16, kQwen4MoeHidden}},
    Qualification{FastPath::QsaPrepareFused, {DenseKernels::Bf16, false, KvCacheStorage::Int8Group64, kQwen4MoeHidden}},
    Qualification{FastPath::QsaPrepareFused,
                  {DenseKernels::Bf16, false, KvCacheStorage::Fp8E4M3Row256, kQwen4MoeHidden}},
    Qualification{FastPath::QsaPrepareFused,
                  {DenseKernels::Bf16, false, KvCacheStorage::Nvfp4Group16, kQwen4MoeHidden}},
    Qualification{FastPath::QsaPrepareFused,
                  {DenseKernels::Bf16, false, KvCacheStorage::Fp8KeyNvfp4Value, kQwen4MoeHidden}},
};

const char* dense_name(DenseKernels dense) {
    switch (dense) {
    case DenseKernels::Q8: return "Q8";
    case DenseKernels::Bf16: return "BF16";
    case DenseKernels::Fp8Row: return "FP8";
    case DenseKernels::Nvfp4: return "NVFP4";
    case DenseKernels::Ggml: return "GGUF";
    case DenseKernels::Mxfp8: return "MXFP8";
    case DenseKernels::Other: return "other";
    }
    return "other";
}

const char* kv_name(KvCacheStorage kv) {
    switch (kv) {
    case KvCacheStorage::BFloat16: return "bf16";
    case KvCacheStorage::Int8Group64: return "int8";
    case KvCacheStorage::Fp8E4M3Row256: return "fp8";
    case KvCacheStorage::Nvfp4Group16: return "nvfp4";
    case KvCacheStorage::Fp8KeyNvfp4Value: return "k8v4";
    case KvCacheStorage::Vq2: return "vq2";
    case KvCacheStorage::Q4KeyVq2Value: return "k4v2";
    case KvCacheStorage::Bf16Packed: return "bf16p";
    }
    return "unknown";
}

} // namespace

DenseKernels dense_kernels(QType qtype) noexcept {
    switch (qtype) {
    case QType::Q8_G32_FP16: return DenseKernels::Q8;
    // bf16_p12 decodes to the BF16 weights and runs the BF16 kernels' arithmetic on them.
    case QType::BF16:
    case QType::BF16_P12: return DenseKernels::Bf16;
    case QType::FP8_E4M3FN_ROW_BF16: return DenseKernels::Fp8Row;
    case QType::FP8_E4M3FN_G32_E8M0: return DenseKernels::Mxfp8;
    case QType::NVFP4: return DenseKernels::Nvfp4;
    case QType::GGML_Q2_0:
    case QType::GGML_Q4_K:
    case QType::GGML_Q5_K:
    case QType::GGML_Q6_K:
    case QType::GGML_IQ2_S:
    case QType::GGML_IQ3_XXS:
    case QType::GGML_IQ3_S:
    case QType::GGML_IQ4_XS:
    case QType::GGML_IQ4_NL: return DenseKernels::Ggml;
    default: return DenseKernels::Other;
    }
}

std::string describe(const FastPathConfiguration& configuration) {
    std::string text = std::string(dense_name(configuration.dense)) + " dense, " +
                       (configuration.a4_experts ? "4-bit" : "16-bit") + " expert activations, " +
                       kv_name(configuration.kv) + " KV";
    // The registry's configurations are Flash-Next's geometry; another is named.
    if (configuration.hidden != kFlashNextHidden) { text += ", hidden " + std::to_string(configuration.hidden); }
    if (configuration.fp8_experts) { text += ", block-FP8 experts"; }
    return text;
}

FastPathConfiguration fast_path_configuration(const Config& config, const EngineOptions& options) {
    // The dense layers share one kernel family; the GDN q/k/v/z projection is the one the fast routes serve.
    // Packed BF16 KV gives attention bf16's K and V bits (and the fused prepare stores them through the packed
    // codec): it is qualified as bf16.
    return {.dense      = dense_kernels(config.text.dense_format),
            .a4_experts = !config.text.moe.a16_experts,
            .kv         = options.kv_cache == KvCacheStorage::Bf16Packed ? KvCacheStorage::BFloat16 : options.kv_cache,
            .hidden     = config.text.hidden_size,
            .fp8_experts = config.text.expert_format == QType::FP8_E4M3FN_B128};
}

bool fast_path_applies(FastPath path, const FastPathConfiguration& configuration,
                       const EngineOptions& options) {
    switch (path) {
    // The request-coupling behaviours: two-row speculative rounds, free cache resume, preemption.
    // Flash-Next's decode is already request-invariant at every batch, so the batched-decode and
    // attention paths have nothing to change.
    case FastPath::AdaptiveSpeculation: return options.speculative.backend == SpeculativeBackend::Mtp;
    // The same two-row rounds with the DFlash2 drafter: its own entry, since a configuration's
    // qualification names no drafter and adaptive-speculation's MTP verdicts do not cover it. The DSpine2 drafter
    // runs the same rounds (DFlash2's round machinery, its own proposal; execution/dspine2.h).
    case FastPath::DFlash2Pairs:
        return options.speculative.backend == SpeculativeBackend::DFlash2 ||
               options.speculative.backend == SpeculativeBackend::DSpine;
    // Rounds of several rows with DFlash2 or DSpine2 (ProgramOptions::row_speculation; up to four rows with resident
    // experts, seven with offloaded ones): several lanes.
    case FastPath::DFlash2Rows:
        return (options.speculative.backend == SpeculativeBackend::DFlash2 ||
                options.speculative.backend == SpeculativeBackend::DSpine) &&
               options.max_concurrency > 1;
    // The same rounds of several rows with the MTP drafter (row_speculation with MTP bound): its own entry, as
    // adaptive-speculation is MTP's and dflash2-rows DFlash2's.
    case FastPath::MtpRows:
        return options.speculative.backend == SpeculativeBackend::Mtp && options.max_concurrency > 1;
    case FastPath::FreeCacheResume: return options.context_cache.enabled;
    case FastPath::Preemption: return true;
    // Prefill groups across width-routed expert jobs: several prompts at once.
    case FastPath::PrefillGroups: return options.max_concurrency > 1;
    case FastPath::PromptPv16:
    case FastPath::PromptInt8Scores: return false; // Inkling 2's and Muse Glimmer 1.5's prompt attention only
    // Qwen4-35B-A3B's wide Q8 dense projections (the problems ops/linear/q8/q8_dual_int8_ops.h admits).
    case FastPath::Q8DualInt8: return configuration.dense == DenseKernels::Q8 && configuration.hidden == kQwen4MoeHidden;
    case FastPath::BatchedDecode:
    case FastPath::BatchedA8Decode:
    case FastPath::BatchedA4Decode:
    case FastPath::BatchedA4ResidualDecode:
    case FastPath::BatchedA8ResidualDecode:
    case FastPath::BatchedA8SubsetDecode:
    case FastPath::SingleColumnDecode:
    case FastPath::BatchSplitAttention: return false;
    case FastPath::PromptPv8:
    case FastPath::DecodeSplit64: return false; // Qwen3.8-27B attention kernels only
    // Flash-Next chooses its draft lengths and prefill widths itself; groupwise Q4 is not a dense format.
    case FastPath::AdaptiveMtp:
    case FastPath::AdaptiveDFlash:
    case FastPath::IdleWidePrefill:
    case FastPath::Q4W4A8:
    case FastPath::Q5KSplitMma: return false;
    // The drafter's sampled proposals (the program checks the sparse acceptance's token domain).
    case FastPath::SampledMtpDrafts: return options.speculative.backend == SpeculativeBackend::Mtp;
    // The GDN layers normalize Q/K; their chunked calls serve prefill.
    case FastPath::GdnF16Accumulate: return true;
    // Recipe C's row-FP8 dense projections run 16-bit activations (A16Only). The block32 pair also
    // serves NVIDIA FP4-Local's MXFP8 dense, its weights' group scales in the same block-scaled MMA (a
    // different kernel, so a separate qualification).
    case FastPath::Fp8A8Pair: return configuration.dense == DenseKernels::Fp8Row;
    case FastPath::Fp8A8PairBlock32:
        return configuration.dense == DenseKernels::Fp8Row || configuration.dense == DenseKernels::Mxfp8;
    case FastPath::Q8SlicedK: return configuration.dense == DenseKernels::Q8;
    // The routes form of gdn_input_proj_conv_snapshot registers Flash-Next's [16384, 2560] parent only; Qwen4-35B-A3B's
    // [12288, 2048] has none, so forcing the path there failed at the startup capture (2026-12-05): it does not apply.
    case FastPath::GdnConvFused: return configuration.dense == DenseKernels::Q8 && configuration.hidden == kFlashNextHidden;
    // The wide route of NVFP4 W4A16 experts: recipe C's weight-only export (FP8-row dense) and NVIDIA
    // FP4-Local's banks at their default 16-bit activations (MXFP8 dense). GGUF and block-FP8 experts
    // also take 16-bit activations but have no such kernel.
    // Its narrow form (decode and verification widths, GPU kernels and CPU engine) serves the same banks; registered
    // nowhere: it decoded slower than the default route (FP4-Local -10.8 % in the 2026-10-25 pass, Dense8 -9..-10 %).
    // Qwen4-35B-A3B's experts run 16-bit activations too (RadixArk's static input scales unused by default), whatever
    // its dense format; its prompt calls take the wide A4 residual routes (two or three terms) at its registered geometry
    // (2048 / 512), its decode and verification calls the exact route (Forward::expert_wide_a16). The narrow (decode)
    // form is Flash-Next's geometry only. --a16-activations there keeps the 16-bit class (owner, 2026-12-12;
    // qwen4_35b_a3b-design.md §9.4, plan row 8a): the three-term route, whose error measured that of 16-bit
    // activations (Dense8 KL 0.019360 against 0.019344, the bit-exact artifact 0.018876 against 0.018633) in less time,
    // applies under it; the two-term route (the 8-bit class) and three x terms with two h terms do not.
    // (Flash-Next's --a16-activations only runs W4A4 banks as 16-bit banks, where expert-a4-residual stays registered:
    // qwen3_8-flash-next-design.md §16.2.1.)
    // Block-FP8 banks (Qwen4-35B-A3B FP8, which shares the bit-exact artifact's configuration) have no A4 route.
    // expert-a4-residual-3h2 (three x terms, two h terms) is Qwen4-35B-A3B's opt-in only.
    case FastPath::ExpertA4Residual3H2:
        return !configuration.a4_experts && configuration.hidden == kQwen4MoeHidden && !configuration.fp8_experts &&
               !options.expert_a16_activations;
    case FastPath::ExpertA4Residual:
    case FastPath::ExpertA4Residual3:
        if (!configuration.a4_experts && configuration.hidden == kQwen4MoeHidden) {
            return !configuration.fp8_experts && (path == FastPath::ExpertA4Residual3 || !options.expert_a16_activations);
        }
        [[fallthrough]];
    case FastPath::ExpertA4ResidualDecode:
        return !configuration.a4_experts && configuration.hidden == kFlashNextHidden &&
               (configuration.dense == DenseKernels::Fp8Row || configuration.dense == DenseKernels::Mxfp8);
    // The GGUF imports' dense projections (ops::ggml_linear's BF16 prefill tiles).
    case FastPath::GgmlBf16Prefill: return configuration.dense == DenseKernels::Ggml;
    // The E4M3-code dense projections at 16-bit activations: recipe C's row FP8 and NVIDIA FP4-Local's MXFP8;
    // the official FP8 import's dense weights are BF16. Dense8's Q8 has no route (1.6-1.9 % slower on its
    // pp32K/64K prefill, removed 2026-10-28).
    case FastPath::F16AccumulatePrefill:
        return configuration.dense == DenseKernels::Fp8Row || configuration.dense == DenseKernels::Mxfp8;
    // Block-FP8 experts' prompt jobs on two MXFP8 terms (ops::offloaded_moe::WideA16::kFp8Pair): the geometry
    // fp8_expert_a8.cuh's tiles are built for, Qwen4-35B-A3B FP8's 2,048 / 512. Flash-Next's official FP8 import
    // (2,560 / 512) has no such tiles.
    case FastPath::ExpertFp8Pair: return configuration.fp8_experts && configuration.hidden == kQwen4MoeHidden;
    case FastPath::PromptA4Residual: return false; // Muse Glimmer 1.5's
    case FastPath::Q8DualInt8Input: return false; // Qwen3.6-35B-A3B only (the Qwen3.5 family's input projections)
    case FastPath::Bf16PromptMma:
    case FastPath::Mxfp4Bf16Prompt: return false; // Mistral 5 only
    // Qwen3.5's dense causal attention only (Flash-Next attends through QSA).
    case FastPath::Bf16PromptSplit: return false;
    // Every Flash-Next artifact's BF16 router (512 experts plus the shared expert's score).
    case FastPath::RouterMma: return true;
    // Generation's head through its 2-bit screen (a GGUF import's head has no exact rescore). The head
    // is not part of the configuration: as a candidate the loader refuses an artifact without the screen
    // (--screen-heads) or with a head other than BF16 or row-split q8_g32_fp16 (every non-GGUF recipe
    // stores one of those); qualified, it runs where the loader bound the screen (select_fast_paths).
    case FastPath::ScreenedLmHead:
        // Applicability follows the shared screen kernels. Qualification is model-specific.
        return options.purpose == EnginePurpose::Generation && configuration.dense != DenseKernels::Ggml &&
               ops::screened_head_width(static_cast<std::int32_t>(configuration.hidden));
    // Every Flash-Next artifact's 36 GDN layers.
    case FastPath::Fp16GdnState: return true;
    // Chains whose drafts carry their proposal laws: DFlash2's (--draft-model), DSpine2's (its tail's filtered law
    // over the 16 rescored candidates, in DFlash2's frame) and MTP's under sampled-mtp-drafts.
    case FastPath::BlockVerification:
        return options.speculative.backend == SpeculativeBackend::DFlash2 ||
               options.speculative.backend == SpeculativeBackend::DSpine ||
               options.speculative.backend == SpeculativeBackend::Mtp;
    case FastPath::UniverTrees: return false; // Qwen3.5's tree rounds only
    case FastPath::GdnTreeClosedForm: return false; // Qwen3.5's tree rounds only
    case FastPath::GumbelSampling: return false;    // Qwen3.5's drafters only (candidates ZH-01)
    case FastPath::QsaPrepareFused:
        // ops::qsa_prepare_supports's KV formats (bf16 and bf16p, int8, fp8, nvfp4, k8v4); VQ2 and K4V2
        // append inside qsa_attention and keep the composed prepare.
        return configuration.kv == KvCacheStorage::Int8Group64 || configuration.kv == KvCacheStorage::BFloat16 ||
               configuration.kv == KvCacheStorage::Fp8E4M3Row256 || configuration.kv == KvCacheStorage::Nvfp4Group16 ||
               configuration.kv == KvCacheStorage::Fp8KeyNvfp4Value;
    }
    return false;
}

bool fast_path_qualified(FastPath path, const FastPathConfiguration& configuration) {
    return std::any_of(kQualified.begin(), kQualified.end(), [&](const Qualification& entry) {
        return entry.path == path && entry.configuration.same_kernels(configuration);
    });
}

bool screened_lm_head_qualified_with(KvCacheStorage kv, std::uint32_t hidden) noexcept {
    // Packed BF16 KV is qualified as bf16 (fast_path_configuration).
    const KvCacheStorage qualified = kv == KvCacheStorage::Bf16Packed ? KvCacheStorage::BFloat16 : kv;
    return std::any_of(kQualified.begin(), kQualified.end(), [&](const Qualification& entry) {
        return entry.path == FastPath::ScreenedLmHead && entry.configuration.kv == qualified &&
               entry.configuration.hidden == hidden;
    });
}

bool FastPathSelection::selected(FastPath path) const noexcept {
    return std::find(paths.begin(), paths.end(), path) != paths.end();
}

bool FastPathSelection::request_invariant() const noexcept {
    return std::none_of(paths.begin(), paths.end(), [this](FastPath path) {
        // gdn-conv-fused feeds plain decode's GDN convolution the FP32 projection and verification its BF16 rounding:
        // where rows verify beside other lanes, a row verifies in its own rounds and decodes plain beside others, so
        // its bits depend on the other requests (NVIDIA Dense8 with DFlash2, 2026-12-02).
        if (path == FastPath::GdnConvFused) { return verifying_lanes; }
        // q8-sliced-k picks its reduction order by the round's column count, so a decode column's bits
        // depend on the other requests of its round.
        // expert-a4-residual (either term count, and its narrow form) and expert-fp8-pair route an expert, and
        // fp8-a8-pair (either scale grain) a dense problem, by its column count in the call, which batched rounds
        // and grouped prompts share between requests. ggml-bf16-prefill routes a prompt's GGUF projections by its calls' widths, whose
        // boundaries prefix-cache resumes move; f16-accumulate-prefill likewise its FP8 and MXFP8 projections,
        // and router-mma the router. screened-lm-head screens a round only when every row of it may be screened.
        // prefill-groups gives a grouped prompt's expert jobs the other prompts' entries.
        // q8-dual-int8 couples nothing: it routes by the projection's shape, not the call's width, so every prefill
        // call of an admitted problem takes it, grouped or resumed (its qualification above).
        // gdn-f16-accumulate couples nothing: without free-cache-resume a prompt's calls start on the prefill chunk
        // grid, and the chunked GDN gives the same bits for calls cut there (64-token multiples) as for one call, in
        // either arithmetic (test_gated_delta_net split_bits_case, the Flash-Next and 27B geometries).
        return path == FastPath::AdaptiveSpeculation || path == FastPath::DFlash2Pairs || path == FastPath::DFlash2Rows ||
               path == FastPath::MtpRows ||
               path == FastPath::FreeCacheResume || path == FastPath::Preemption || path == FastPath::Q8SlicedK ||
               path == FastPath::ExpertA4Residual || path == FastPath::ExpertA4Residual3 ||
               path == FastPath::ExpertA4Residual3H2 || path == FastPath::ExpertA4ResidualDecode ||
               path == FastPath::ExpertFp8Pair ||
               path == FastPath::Fp8A8Pair || path == FastPath::Fp8A8PairBlock32 ||
               path == FastPath::GgmlBf16Prefill || path == FastPath::F16AccumulatePrefill ||
               path == FastPath::RouterMma || path == FastPath::ScreenedLmHead || path == FastPath::PrefillGroups;
    });
}

execution::ForwardFastPaths FastPathSelection::forward() const noexcept {
    ops::LinearRoutes routes = ops::LinearRoutes::Exact;
    if (selected(FastPath::Q8SlicedK)) { routes = routes | ops::LinearRoutes::Q8SlicedK; }
    if (selected(FastPath::Fp8A8Pair)) { routes = routes | ops::LinearRoutes::Fp8A8Pair; }
    // Where several are set the FP8 dispatch takes f16-accumulate, then the block-scaled pair, then the pair.
    if (selected(FastPath::Fp8A8PairBlock32)) { routes = routes | ops::LinearRoutes::Fp8A8PairBlock32; }
    // The prefill paths: prefill calls only.
    ops::LinearRoutes prefill = ops::LinearRoutes::Exact;
    if (selected(FastPath::GgmlBf16Prefill)) { prefill = prefill | ops::LinearRoutes::GgmlBf16Wide; }
    if (selected(FastPath::F16AccumulatePrefill)) { prefill = prefill | ops::LinearRoutes::F16Accumulate; }
    if (selected(FastPath::Q8DualInt8)) { prefill = prefill | ops::LinearRoutes::Q8DualInt8; }
    return {.dense_routes       = routes,
            .prefill_routes     = prefill,
            .gdn_conv_fused     = selected(FastPath::GdnConvFused),
            .qsa_prepare_fused  = selected(FastPath::QsaPrepareFused),
            .expert_a4_terms    = selected(FastPath::ExpertA4Residual3H2) || selected(FastPath::ExpertA4Residual3) ? 3
                                  : selected(FastPath::ExpertA4Residual)                                         ? 2
                                                                                                                 : 0,
            .expert_a4_h_terms  = selected(FastPath::ExpertA4Residual3H2)  ? 2
                                  : selected(FastPath::ExpertA4Residual3) ? 3
                                  : selected(FastPath::ExpertA4Residual)  ? 2
                                                                          : 0,
            .expert_a4_narrow   = selected(FastPath::ExpertA4ResidualDecode),
            .expert_fp8_pair    = selected(FastPath::ExpertFp8Pair),
            .gdn_arithmetic    = selected(FastPath::GdnF16Accumulate) ? ops::GdnChunkArithmetic::Fp16Accumulate
                                                                       : ops::GdnChunkArithmetic::Compensated,
            .router_mma        = selected(FastPath::RouterMma)};
}

FastPathSelection select_fast_paths(const Config& config, bool output_head_screen, const EngineOptions& options) {
    FastPathSelection out{.configuration   = fast_path_configuration(config, options),
                          .paths           = {},
                          .verifying_lanes = options.max_concurrency > 1 &&
                                             (options.speculative.backend != SpeculativeBackend::None ||
                                              options.speculative.ngram_draft_tokens != 0)};
    for (const FastPath path : options.fast_path_candidates) {
        if ((path == FastPath::ExpertA4Residual || path == FastPath::ExpertA4Residual3H2) &&
            out.configuration.hidden == kQwen4MoeHidden && options.expert_a16_activations) {
            throw std::invalid_argument(std::string("fast path ") + fast_path_name(path) +
                                        ": --a16-activations keeps Qwen4-35B-A3B's prompt experts in the 16-bit class "
                                        "(three A4 terms, or 16-bit activations with --no-fast-path "
                                        "expert-a4-residual-3)");
        }
        if (!fast_path_applies(path, out.configuration, options)) {
            throw std::invalid_argument(std::string("fast path ") + fast_path_name(path) +
                                        " does not apply to " + describe(out.configuration));
        }
    }
    for (const FastPath path : kFastPaths) {
        const bool candidate = std::find(options.fast_path_candidates.begin(),
                                         options.fast_path_candidates.end(),
                                         path) != options.fast_path_candidates.end();
        // A qualified screened-lm-head needs the screen the loader bound (artifacts converted with
        // --screen-heads); without it the configuration keeps the exact head. Qwen4-35B-A3B's registered three-term
        // prompt experts step aside where an option gives the prompt experts its own route: --a8-activations' two
        // terms (A8Routes), --expert-a4-activations' W4A4 prompt calls (MoeConfig::a4_prompts), a `--fast-path
        // expert-a4-residual` or `expert-a4-residual-3h2` request for another A4 route. A candidate keeps the three
        // terms.
        const auto asked = [&](FastPath other) {
            return std::find(options.fast_path_candidates.begin(), options.fast_path_candidates.end(), other) !=
                   options.fast_path_candidates.end();
        };
        const bool own_prompt_experts = path == FastPath::ExpertA4Residual3 && out.configuration.hidden == kQwen4MoeHidden &&
                                        (options.a8_activations || config.text.moe.a4_prompts ||
                                         asked(FastPath::ExpertA4Residual) || asked(FastPath::ExpertA4Residual3H2));
        const bool qualified = options.fast_paths && !own_prompt_experts &&
                               fast_path_applies(path, out.configuration, options) &&
                               fast_path_qualified(path, out.configuration) &&
                               (path != FastPath::ScreenedLmHead || output_head_screen);
        const bool excluded = std::find(options.fast_path_exclusions.begin(), options.fast_path_exclusions.end(),
                                        path) != options.fast_path_exclusions.end();
        if (excluded && (candidate || !qualified)) {
            throw std::invalid_argument(std::string("--no-fast-path ") + fast_path_name(path) +
                                        (candidate ? ": also asked for as a candidate (--fast-path)"
                                                   : ": not selected for " + describe(out.configuration)));
        }
        if ((candidate || qualified) && !excluded) { out.paths.push_back(path); }
    }
    return out;
}

A8Routes a8_activation_routes(const FastPathConfiguration& configuration, QType expert_format,
                              std::size_t ggml_projections, bool expert_a4_narrow, bool a4_native) noexcept {
    const bool nvfp4 = expert_format == QType::NVFP4_MUL;
    A8Routes out{.ggml_projections = ggml_projections};
    // One line per route (design §19.3.31); a route measured slower than the one it replaces is withdrawn on its line.
    // Decode: IQ3_S's dense kernel sums 62 ms 8-bit against 145 ms exact (2026-10-27).
    out.ggml_dense = ggml_projections != 0;
    // Decode: IQ3_S's expert kernels 195 against 274 ms, its CPU team 69,454 against 30,585 columns/s.
    out.ggml_experts = !nvfp4 && expert_format != QType::FP8_E4M3FN_B128;
    // Decode: Ornith-122B's W4A8 expert kernels 630 against 906 ms, FP4-Local's CPU team 80,926 against 29,371
    // columns/s (W4A4 banks keep their 4-bit route).
    // Flash-Next's 2,560-wide experts only: the W4A8 expert kernels are not qualified at Qwen4-35B-A3B's 2,048 x 512.
    out.nvfp4_experts = nvfp4 && !configuration.a4_experts && !expert_a4_narrow && configuration.hidden == kFlashNextHidden;
    // Prefill: a GGUF import's dense projections on the 8-bit tiles; not yet measured end to end.
    out.ggml_dense_prefill = ggml_projections != 0;
    // Prefill: FP4-Local's MXFP8 dense on the block-scaled pair; not yet measured end to end.
    out.mxfp8_dense = configuration.dense == DenseKernels::Mxfp8;
    // Prefill: the experts' wide calls on the 8-bit tiles (beside their narrow route); not yet measured end to end.
    out.experts_prefill = out.ggml_experts || out.nvfp4_experts;
    // Prefill: Qwen4-35B-A3B's wide Q8 dense projections on int8 tensor cores, one int8 code per value under a
    // power-of-two scale per 32 (ops::LinearRoutes::Q8Int8): 1.31-1.45x the row-split ring at 4,096 columns at the op
    // level (RTX 5090, 2026-12-05); not yet measured end to end.
    out.q8_dense_prefill = configuration.dense == DenseKernels::Q8 && configuration.hidden == kQwen4MoeHidden;
    // Prefill: Qwen4-35B-A3B's experts on expert-a4-residual's two A4 terms (owner 2026-12-05: the 8-bit class route of
    // both artifacts, whose defaults keep them on BF16 tensor cores). On the bit-exact artifact (RTX 5090, INT8 KV,
    // DFlash2 auto, infernix_bench, arms D A A D, 2026-12-05) pp4096 21,285-21,291 tok/s and pp16384 20,579-20,583
    // against the 16-bit route's 18,734-18,741 and 18,240-18,264 (+13.6 %, +12.8 %).
    out.a4r_experts_prefill = nvfp4 && configuration.hidden == kQwen4MoeHidden && !configuration.a4_experts;
    // Prefill: Qwen4-35B-A3B FP8's experts' wide prompt jobs on one MXFP8 term per activation (the 8-bit class), in
    // place of expert-fp8-pair's two. infernix_bench (RTX 5090, INT8 KV, the artifact's FP8 n-gram volume, a fresh
    // process and expert state per run, 3 repetitions after a warm-up, 2026-12-05), --a8-activations (on this artifact
    // only this route: the hyper-connection Q8 repack is GGUF-only) against the exact limbs: pp4096 4,810 / 4,819 ->
    // 4,932 / 4,932 tok/s (+2.4-2.6 %), pp16384 11,123 / 11,116 -> 19,386 / 19,377 (+74.2-74.4 %); against two terms
    // (expert-fp8-pair, same session: 4,873 / 4,872 and 16,404 / 16,402) +1.2 % and +18.2 %. Perplexity quick set
    // (4,096-token windows, INT8 KV): KL 1.82e-2 from the exact route, top-1 agreement 0.950 (two terms 1.14e-2,
    // 0.961; the bit-exact NVFP4 artifact's --a8-activations 1.25e-2, 0.959).
    out.fp8_experts_wide = expert_format == QType::FP8_E4M3FN_B128 && configuration.hidden == kQwen4MoeHidden;
    // Prefill: Dense8's Q8 hyper-connection mixers on one int8 code per 32 values (the down GEMM's operand and m on int8
    // tensor cores, the up GEMM too). With the mixers' NInfer-structure prefill route (hyper_connection_prefill.cu),
    // Dense8 --a8-activations against the build before both (infernix_bench, INT8 KV, DFlash2 auto, B N N B, RTX 5090,
    // 2026-12-05): pp4096 28,125 / 28,067 -> 28,669 / 28,678 tok/s (+2.0 %), pp16384 26,564 / 26,562 -> 27,065 /
    // 27,068 (+1.9 %); the mix alone (op bench, 4,096 / 16,384 columns) 263.3 / 1,098.0 us against the 16-bit
    // route's 278.6 / 1,195.2.
    out.hc_prefill = configuration.dense == DenseKernels::Q8 && configuration.hidden == kQwen4MoeHidden;
    // Decode and verification: Dense8's BF16 QSA parents [9,856, 2,048] through their Q8 copies (16-bit activations).
    // Op bench (RTX 5090, 2026-12-12): 1 / 4 / 8 / 12 / 16 columns 23.7 / 23.7 / 24.3 / 26.6 / 26.7 -> 13.0 / 12.9 /
    // 13.2 / 14.7 / 15.6 us; 64 columns level (26.9 / 26.9). Against the BF16 parents, Dense8 default route, INT8 KV,
    // one server start an arm in alternating order: plain decode +4.2 to +4.4 % on code / edit / math / prose prompts,
    // DFlash2 decode at one lane +1.4 / +2.1 / -2.9 / +6.8 % (code, math and prose took other tokens and acceptance;
    // a verified column cost 2.0 / 2.3 / 2.7 % less on code / edit / math, 0.4 % more on prose; edit, at equal
    // acceptance, is the clean effect), four lanes level (+1.4 %, inside the 1.8 % between identical runs) at equal
    // accepted tokens; WikiText-2 64 x (512 + 256) at one
    // lane, DFlash2 auto, three processes an arm alternating: decode 31.69-31.76 -> 31.37-31.44 s (+1.0 %; 2.8 % less
    // a round, 1.7 % fewer accepted drafts). Perplexity sets' KL from the FP8 reference 0.066930 / 0.050128 ->
    // 0.066850 / 0.049648 (512 / 4,096 tokens), SGLang's 0.070627 / 0.053554. Adopted by the owner with the math
    // prompt's loss (2026-12-12).
    out.qsa_parent_q8 = configuration.dense == DenseKernels::Q8 && configuration.hidden == kQwen4MoeHidden;
    // NVIDIA's W4A4 banks: the 8-bit expert routes in prompt calls alone, decode and verification on 16-bit
    // activations as under MoeConfig::a16_decode (owner, 2026-12-05). TEMPORARY: with INFERNIX_TMP_A16_DECODE only
    // (candidates DP-02): until 16-bit decode is measured at least as fast, --a8-activations keeps its 8-bit decode.
    out.nvfp4_prompts_only = nvfp4 && a4_native && temporary_switches::flag("INFERNIX_TMP_A16_DECODE");
    return out;
}

A8Routes a8_activation_routes(const Config& config, const FastPathSelection& fast) {
    return a8_activation_routes(fast.configuration, config.text.expert_format, config.text.ggml_projections,
                                fast.selected(FastPath::ExpertA4ResidualDecode), config.text.moe.a4_native);
}

A8Routes a4_prompt_dense_routes(const Config& config, const FastPathConfiguration& configuration) noexcept {
    A8Routes out;
    // Qwen4-35B-A3B's W4A4 prompt calls (MoeConfig::a4_prompts): Dense8's wide Q8 dense projections of prompt calls on
    // --a8-activations' one int8 code per value (owner, 2026-12-05: the 4-bit option's prompts are never more precise
    // than the 8-bit option's), so the option takes the fastest prompt route on its own: the hyper-connection mixers'
    // 8-bit prefill route too. The bit-exact artifact's BF16 dense projections and mixers have no 8-bit route.
    out.q8_dense_prefill =
        config.text.moe.a4_prompts && configuration.dense == DenseKernels::Q8 && configuration.hidden == kQwen4MoeHidden;
    out.hc_prefill = out.q8_dense_prefill;
    return out;
}

bool a8_activations_by_default(const Config& config) noexcept {
    // Dense8 against its previous default (three A4 prompt-expert terms, q8-dual-int8's two limbs, 16-bit mixer
    // operands), RTX 5090, INT8 KV, 2026-12-11: prompts +24.9 / +27.6 / +23.3 % at ~1K / 8K / 64K tokens; plain decode
    // level once the shared expert keeps its early fork (the routes are prompt routes); DFlash2 decode within ~1 % on
    // code, edit and math prompts but -7.6 % on a prose prompt (its 8-bit prompt state lowered acceptance); perplexity
    // sets' KL from the FP8 reference 0.068791 / 0.052546 against 0.066477 / 0.049695, SGLang's 0.070627 / 0.053554.
    // The VRAM cost: the 10 BF16 attention parents' 8-bit copies (205 MiB), which decode and verification read too
    // (qsa_parent_q8).
    return config.text.hidden_size == kQwen4MoeHidden && dense_kernels(config.text.dense_format) == DenseKernels::Q8 &&
           config.text.expert_format == QType::NVFP4_MUL && !config.text.moe.a4_native && config.text.ggml_projections == 0;
}

bool resolve_a8_activations(const Config& config, EngineOptions& options) noexcept {
    if (options.a8_activations || !a8_activations_by_default(config) || !options.fast_paths || options.lossless ||
        options.reference || options.expert_a16_activations || options.expert_a4_activations) {
        return false;
    }
    options.a8_activations = true;
    return true;
}

void A8Routes::apply(execution::ForwardFastPaths& fast) const noexcept {
    if (ggml_dense) { fast.dense_routes = fast.dense_routes | ops::LinearRoutes::GgmlA8; }
    fast.a8_experts      = ggml_experts || nvfp4_experts;
    fast.a8_experts_wide = experts_prefill && fast.a8_experts; // the wide route needs the narrow one
    fast.a8_experts_prompts_only = nvfp4_prompts_only && nvfp4_experts;
    // ggml_linear takes the 8-bit tiles ahead of ggml-bf16-prefill's, whose flag stays (the GGUF experts' wide calls
    // take its BF16 tiles without experts_prefill).
    if (ggml_dense_prefill) { fast.prefill_routes = fast.prefill_routes | ops::LinearRoutes::GgmlA8Wide; }
    // The 8-bit pair replaces f16-accumulate-prefill, which the dispatch would otherwise take first from 256 columns.
    if (mxfp8_dense) {
        constexpr auto kF16 = static_cast<std::uint16_t>(ops::LinearRoutes::F16Accumulate);
        fast.prefill_routes = static_cast<ops::LinearRoutes>(static_cast<std::uint16_t>(fast.prefill_routes) & ~kF16) |
                              ops::LinearRoutes::Fp8A8PairBlock32;
    }
    // The one-limb int8 route takes precedence over q8-dual-int8 in the dispatch.
    if (q8_dense_prefill) { fast.prefill_routes = fast.prefill_routes | ops::LinearRoutes::Q8Int8; }
    // Two terms where no expert-a4-residual path gave any (expert-a4-residual-3's and -3h2's stay).
    if (a4r_experts_prefill && fast.expert_a4_terms == 0) {
        fast.expert_a4_terms   = 2;
        fast.expert_a4_h_terms = 2;
    }
    fast.fp8_a8_experts_wide = fp8_experts_wide;
    fast.a8_hc_prefill       = hc_prefill;
    fast.qsa_parent_q8       = qsa_parent_q8;
}

std::string A8Routes::describe() const {
    const auto add = [](std::string& list, const std::string& item) {
        list += (list.empty() ? "" : ", ") + item;
    };
    std::string decode, prefill;
    if (ggml_dense) {
        add(decode, std::to_string(ggml_projections) + " GGUF dense projections (calls of up to 31 columns)");
    }
    if (ggml_experts || (nvfp4_experts && !nvfp4_prompts_only)) {
        add(decode, "the routed experts (calls of up to 128 columns) with their CPU-served misses");
    }
    if (qsa_parent_q8) { add(decode, "the attention parents' 8-bit weight copies (16-bit activations)"); }
    if (nvfp4_experts && nvfp4_prompts_only) {
        add(prefill, "the routed experts (prompt calls of up to 128 columns) with their CPU-served misses");
    }
    if (ggml_dense_prefill) {
        add(prefill, std::to_string(ggml_projections) + " GGUF dense projections (calls of 32 or more columns)");
    }
    if (mxfp8_dense) { add(prefill, "the MXFP8 dense projections (two E4M3 terms per 32 values, fp8-a8-pair-block32)"); }
    if (experts_prefill) { add(prefill, "the routed experts (calls of more than 128 columns)"); }
    if (q8_dense_prefill) { add(prefill, "the wide Q8 dense projections (int8 codes per 32 values, int8 tensor cores)"); }
    if (a4r_experts_prefill) { add(prefill, "the routed experts (two A4 terms per activation, expert-a4-residual's route)"); }
    if (fp8_experts_wide) {
        add(prefill, "the routed experts' prompt jobs of more than 8 columns (one MXFP8 term per activation on FP8 "
                     "tensor cores, in place of expert-fp8-pair's two; narrower jobs exact)");
    }
    if (hc_prefill) { add(prefill, "the hyper-connection mixers (int8 codes per 32 values, int8 tensor cores)"); }
    return "decode and verification: " + (decode.empty() ? std::string("none") : decode) +
           "; prefill: " + (prefill.empty() ? std::string("none") : prefill);
}

} // namespace infernix::models::qwen4
