// Fast-path selection (EngineOptions::fast_paths): which numerics-changing routes run for a loaded
// model, from the registry of configurations each passed the acceptance gate in
// (docs/maintainer/model-quality.md section 6.7).
#include "models/qwen3_5/program/planning/fast_paths.h"

#include "artifact/binder.h"
#include "infernix/ops/linear.h"
#include "models/qwen3_5/load.h"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string_view>
#include <variant>

namespace infernix::models::qwen3_5 {
namespace {

struct Qualification {
    FastPath path;
    FastPathConfiguration configuration;
};

// The gate/up formats the rows below were measured on: the NVFP4 27Bs' and the groupwise Q4 27B's (the 35B-A3B
// and the offloaded 122Bs have no dense MLP: GateUpFormat::NoDenseMlp, a row's default).
constexpr GateUpFormat kNvfp4 = GateUpFormat::Nvfp4;
constexpr GateUpFormat kQ4    = GateUpFormat::GroupwiseQ4;

// Every configuration a fast path passed the acceptance gate in; the evidence is in
// docs/maintainer/model-quality.md section 6.7. A path runs only in a listed configuration.
constexpr std::array kQualified{
    Qualification{FastPath::DecodeSplit64, {24, ActivationClass::A4, KvCacheStorage::Int8Group64, kNvfp4}},
    Qualification{FastPath::PromptPv8, {24, ActivationClass::A4, KvCacheStorage::Int8Group64, kNvfp4}},
    Qualification{FastPath::PromptPv8, {24, ActivationClass::A4, KvCacheStorage::Nvfp4Group16, kNvfp4}},
    Qualification{FastPath::PromptPv8, {24, ActivationClass::A4, KvCacheStorage::Fp8KeyNvfp4Value, kNvfp4}},
    Qualification{FastPath::PromptPv8, {24, ActivationClass::A4, KvCacheStorage::Vq2, kNvfp4}},
    Qualification{FastPath::PromptPv8, {24, ActivationClass::A4, KvCacheStorage::Q4KeyVq2Value, kNvfp4}},
    // The request-coupling paths, qualified jointly per KV format at concurrency 8, DFlash2 with
    // n-gram copies at concurrency 4, and off-grid and endpoint cache resumes (2026-10-14).
    Qualification{FastPath::BatchedDecode, {24, ActivationClass::A4, KvCacheStorage::Int8Group64, kNvfp4}},
    Qualification{FastPath::BatchedDecode, {24, ActivationClass::A4, KvCacheStorage::Nvfp4Group16, kNvfp4}},
    Qualification{FastPath::BatchedDecode, {24, ActivationClass::A4, KvCacheStorage::Fp8KeyNvfp4Value, kNvfp4}},
    Qualification{FastPath::BatchedDecode, {24, ActivationClass::A4, KvCacheStorage::Q4KeyVq2Value, kNvfp4}},
    Qualification{FastPath::BatchSplitAttention, {24, ActivationClass::A4, KvCacheStorage::Int8Group64, kNvfp4}},
    Qualification{FastPath::BatchSplitAttention, {24, ActivationClass::A4, KvCacheStorage::Nvfp4Group16, kNvfp4}},
    Qualification{FastPath::BatchSplitAttention,
                  {24, ActivationClass::A4, KvCacheStorage::Fp8KeyNvfp4Value, kNvfp4}},
    Qualification{FastPath::BatchSplitAttention, {24, ActivationClass::A4, KvCacheStorage::Q4KeyVq2Value, kNvfp4}},
    Qualification{FastPath::AdaptiveSpeculation, {24, ActivationClass::A4, KvCacheStorage::Int8Group64, kNvfp4}},
    Qualification{FastPath::AdaptiveSpeculation, {24, ActivationClass::A4, KvCacheStorage::Nvfp4Group16, kNvfp4}},
    Qualification{FastPath::AdaptiveSpeculation,
                  {24, ActivationClass::A4, KvCacheStorage::Fp8KeyNvfp4Value, kNvfp4}},
    Qualification{FastPath::AdaptiveSpeculation, {24, ActivationClass::A4, KvCacheStorage::Q4KeyVq2Value, kNvfp4}},
    Qualification{FastPath::FreeCacheResume, {24, ActivationClass::A4, KvCacheStorage::Int8Group64, kNvfp4}},
    Qualification{FastPath::FreeCacheResume, {24, ActivationClass::A4, KvCacheStorage::Nvfp4Group16, kNvfp4}},
    Qualification{FastPath::FreeCacheResume, {24, ActivationClass::A4, KvCacheStorage::Fp8KeyNvfp4Value, kNvfp4}},
    Qualification{FastPath::FreeCacheResume, {24, ActivationClass::A4, KvCacheStorage::Q4KeyVq2Value, kNvfp4}},
    // Two-term A4 residual MLP activations in wide rounds, jointly with the coupling paths above
    // (DFlash2 with n-gram copies at concurrency 4, 2026-10-14).
    Qualification{FastPath::BatchedA4ResidualDecode,
                  {24, ActivationClass::A4, KvCacheStorage::Int8Group64, kNvfp4}},
    Qualification{FastPath::BatchedA4ResidualDecode,
                  {24, ActivationClass::A4, KvCacheStorage::Nvfp4Group16, kNvfp4}},
    Qualification{FastPath::BatchedA4ResidualDecode,
                  {24, ActivationClass::A4, KvCacheStorage::Fp8KeyNvfp4Value, kNvfp4}},
    Qualification{FastPath::BatchedA4ResidualDecode,
                  {24, ActivationClass::A4, KvCacheStorage::Q4KeyVq2Value, kNvfp4}},
    // Two-term A8 residual activations in the FP8 input projections' wide rounds: gated on INT8
    // and NVFP4 KV (the least headroom), K8V4 and K4V2 by their bounds plus INT8's increment
    // (2026-10-15).
    Qualification{FastPath::BatchedA8ResidualDecode,
                  {24, ActivationClass::A4, KvCacheStorage::Int8Group64, kNvfp4}},
    Qualification{FastPath::BatchedA8ResidualDecode,
                  {24, ActivationClass::A4, KvCacheStorage::Nvfp4Group16, kNvfp4}},
    Qualification{FastPath::BatchedA8ResidualDecode,
                  {24, ActivationClass::A4, KvCacheStorage::Fp8KeyNvfp4Value, kNvfp4}},
    Qualification{FastPath::BatchedA8ResidualDecode,
                  {24, ActivationClass::A4, KvCacheStorage::Q4KeyVq2Value, kNvfp4}},
    // Wider prefill steps while no lane waits to decode: the idle width (3,584) against 896- and
    // 1,792-token chunks, prefill gate, quick corpus (2026-10-15; BF16, FP8 and VQ2 2026-10-16).
    Qualification{FastPath::IdleWidePrefill, {24, ActivationClass::A4, KvCacheStorage::BFloat16, kNvfp4}},
    Qualification{FastPath::IdleWidePrefill, {24, ActivationClass::A4, KvCacheStorage::Int8Group64, kNvfp4}},
    Qualification{FastPath::IdleWidePrefill, {24, ActivationClass::A4, KvCacheStorage::Fp8E4M3Row256, kNvfp4}},
    Qualification{FastPath::IdleWidePrefill, {24, ActivationClass::A4, KvCacheStorage::Nvfp4Group16, kNvfp4}},
    Qualification{FastPath::IdleWidePrefill, {24, ActivationClass::A4, KvCacheStorage::Fp8KeyNvfp4Value, kNvfp4}},
    Qualification{FastPath::IdleWidePrefill, {24, ActivationClass::A4, KvCacheStorage::Vq2, kNvfp4}},
    Qualification{FastPath::IdleWidePrefill, {24, ActivationClass::A4, KvCacheStorage::Q4KeyVq2Value, kNvfp4}},
    // Preemption with Replay under a two-lane pool at concurrency 8 (2026-10-14).
    Qualification{FastPath::Preemption, {24, ActivationClass::A4, KvCacheStorage::Int8Group64, kNvfp4}},
    Qualification{FastPath::Preemption, {24, ActivationClass::A4, KvCacheStorage::Nvfp4Group16, kNvfp4}},
    Qualification{FastPath::Preemption, {24, ActivationClass::A4, KvCacheStorage::Fp8KeyNvfp4Value, kNvfp4}},
    Qualification{FastPath::Preemption, {24, ActivationClass::A4, KvCacheStorage::Q4KeyVq2Value, kNvfp4}},
    // VQ2 KV: every request-coupling path and both residual profiles, jointly in the plain, spec,
    // cache and preemption arms (2026-10-15).
    Qualification{FastPath::BatchedDecode, {24, ActivationClass::A4, KvCacheStorage::Vq2, kNvfp4}},
    Qualification{FastPath::BatchSplitAttention, {24, ActivationClass::A4, KvCacheStorage::Vq2, kNvfp4}},
    Qualification{FastPath::AdaptiveSpeculation, {24, ActivationClass::A4, KvCacheStorage::Vq2, kNvfp4}},
    Qualification{FastPath::FreeCacheResume, {24, ActivationClass::A4, KvCacheStorage::Vq2, kNvfp4}},
    Qualification{FastPath::BatchedA4ResidualDecode, {24, ActivationClass::A4, KvCacheStorage::Vq2, kNvfp4}},
    Qualification{FastPath::BatchedA8ResidualDecode, {24, ActivationClass::A4, KvCacheStorage::Vq2, kNvfp4}},
    Qualification{FastPath::Preemption, {24, ActivationClass::A4, KvCacheStorage::Vq2, kNvfp4}},
    // BF16 and FP8 KV: the same paths, jointly in the spec, cache and preemption arms at 512
    // segments (the preemption arm also covers eight requests per round; 2026-10-15).
    Qualification{FastPath::BatchedDecode, {24, ActivationClass::A4, KvCacheStorage::BFloat16, kNvfp4}},
    Qualification{FastPath::BatchSplitAttention, {24, ActivationClass::A4, KvCacheStorage::BFloat16, kNvfp4}},
    Qualification{FastPath::AdaptiveSpeculation, {24, ActivationClass::A4, KvCacheStorage::BFloat16, kNvfp4}},
    Qualification{FastPath::FreeCacheResume, {24, ActivationClass::A4, KvCacheStorage::BFloat16, kNvfp4}},
    Qualification{FastPath::BatchedA4ResidualDecode,
                  {24, ActivationClass::A4, KvCacheStorage::BFloat16, kNvfp4}},
    Qualification{FastPath::BatchedA8ResidualDecode,
                  {24, ActivationClass::A4, KvCacheStorage::BFloat16, kNvfp4}},
    Qualification{FastPath::Preemption, {24, ActivationClass::A4, KvCacheStorage::BFloat16, kNvfp4}},
    Qualification{FastPath::BatchedDecode, {24, ActivationClass::A4, KvCacheStorage::Fp8E4M3Row256, kNvfp4}},
    Qualification{FastPath::BatchSplitAttention,
                  {24, ActivationClass::A4, KvCacheStorage::Fp8E4M3Row256, kNvfp4}},
    Qualification{FastPath::AdaptiveSpeculation,
                  {24, ActivationClass::A4, KvCacheStorage::Fp8E4M3Row256, kNvfp4}},
    Qualification{FastPath::FreeCacheResume, {24, ActivationClass::A4, KvCacheStorage::Fp8E4M3Row256, kNvfp4}},
    Qualification{FastPath::BatchedA4ResidualDecode,
                  {24, ActivationClass::A4, KvCacheStorage::Fp8E4M3Row256, kNvfp4}},
    Qualification{FastPath::BatchedA8ResidualDecode,
                  {24, ActivationClass::A4, KvCacheStorage::Fp8E4M3Row256, kNvfp4}},
    Qualification{FastPath::Preemption, {24, ActivationClass::A4, KvCacheStorage::Fp8E4M3Row256, kNvfp4}},
    // FP16-accumulate chunked GDN, jointly with the paths above: prefill gate (quick corpus, 896
    // and 1,792) on every KV format, decode (plain, 256 segments) on INT8 and BF16 (2026-10-17).
    Qualification{FastPath::GdnF16Accumulate, {24, ActivationClass::A4, KvCacheStorage::BFloat16, kNvfp4}},
    Qualification{FastPath::GdnF16Accumulate, {24, ActivationClass::A4, KvCacheStorage::Int8Group64, kNvfp4}},
    Qualification{FastPath::GdnF16Accumulate, {24, ActivationClass::A4, KvCacheStorage::Fp8E4M3Row256, kNvfp4}},
    Qualification{FastPath::GdnF16Accumulate, {24, ActivationClass::A4, KvCacheStorage::Nvfp4Group16, kNvfp4}},
    Qualification{FastPath::GdnF16Accumulate, {24, ActivationClass::A4, KvCacheStorage::Fp8KeyNvfp4Value, kNvfp4}},
    Qualification{FastPath::GdnF16Accumulate, {24, ActivationClass::A4, KvCacheStorage::Vq2, kNvfp4}},
    Qualification{FastPath::GdnF16Accumulate, {24, ActivationClass::A4, KvCacheStorage::Q4KeyVq2Value, kNvfp4}},
    // The groupwise Qwen3.8-27B (24 heads, 16-bit activations, groupwise Q4 gate/up) by composition
    // (model-quality.md 6.1, 2026-10-18): prompt-pv8 changes only the prompt attention kernels it
    // shares, at the same 24-head shapes and with no added cost, with the NVFP4 27B, whose gates it
    // passed with a clear prefill gain (+1.6-5.7 %), so it takes that verdict and timing.
    Qualification{FastPath::PromptPv8, {24, ActivationClass::A16, KvCacheStorage::Int8Group64, kQ4}},
    Qualification{FastPath::PromptPv8, {24, ActivationClass::A16, KvCacheStorage::Nvfp4Group16, kQ4}},
    Qualification{FastPath::PromptPv8, {24, ActivationClass::A16, KvCacheStorage::Fp8KeyNvfp4Value, kQ4}},
    Qualification{FastPath::PromptPv8, {24, ActivationClass::A16, KvCacheStorage::Vq2, kQ4}},
    Qualification{FastPath::PromptPv8, {24, ActivationClass::A16, KvCacheStorage::Q4KeyVq2Value, kQ4}},
    // The groupwise 27B, its own evidence (2026-10-18). idle-wide-prefill with prompt-pv8 and gdn-f16-accumulate:
    // prefill gate (quick corpus, INT8, 896/1,792 against 3,584) passes; pp16384 +3.31 % and +0.12 %,
    // every run ahead; the other KV formats take the NVFP4 27B's per-format verdicts (6.1). decode-split64:
    // the NVFP4 27B's kernel and shapes, +0.25 % at 512-token prompts here, level at 4,096.
    Qualification{FastPath::DecodeSplit64, {24, ActivationClass::A16, KvCacheStorage::Int8Group64, kQ4}},
    Qualification{FastPath::IdleWidePrefill, {24, ActivationClass::A16, KvCacheStorage::BFloat16, kQ4}},
    Qualification{FastPath::IdleWidePrefill, {24, ActivationClass::A16, KvCacheStorage::Int8Group64, kQ4}},
    Qualification{FastPath::IdleWidePrefill, {24, ActivationClass::A16, KvCacheStorage::Fp8E4M3Row256, kQ4}},
    Qualification{FastPath::IdleWidePrefill, {24, ActivationClass::A16, KvCacheStorage::Nvfp4Group16, kQ4}},
    Qualification{FastPath::IdleWidePrefill, {24, ActivationClass::A16, KvCacheStorage::Fp8KeyNvfp4Value, kQ4}},
    Qualification{FastPath::IdleWidePrefill, {24, ActivationClass::A16, KvCacheStorage::Vq2, kQ4}},
    Qualification{FastPath::IdleWidePrefill, {24, ActivationClass::A16, KvCacheStorage::Q4KeyVq2Value, kQ4}},
    Qualification{FastPath::GdnF16Accumulate, {24, ActivationClass::A16, KvCacheStorage::BFloat16, kQ4}},
    Qualification{FastPath::GdnF16Accumulate, {24, ActivationClass::A16, KvCacheStorage::Int8Group64, kQ4}},
    Qualification{FastPath::GdnF16Accumulate, {24, ActivationClass::A16, KvCacheStorage::Fp8E4M3Row256, kQ4}},
    Qualification{FastPath::GdnF16Accumulate, {24, ActivationClass::A16, KvCacheStorage::Nvfp4Group16, kQ4}},
    Qualification{FastPath::GdnF16Accumulate, {24, ActivationClass::A16, KvCacheStorage::Fp8KeyNvfp4Value, kQ4}},
    Qualification{FastPath::GdnF16Accumulate, {24, ActivationClass::A16, KvCacheStorage::Vq2, kQ4}},
    Qualification{FastPath::GdnF16Accumulate, {24, ActivationClass::A16, KvCacheStorage::Q4KeyVq2Value, kQ4}},
    // Qwen3.6-35B-A3B (16 heads, 16-bit activations), its own evidence
    // (2026-10-18): the same prefill gate passes; idle-wide-prefill pp16384 +16.9 % (other KV formats
    // from the NVFP4 27B's verdicts), prompt-pv8 +0.24 % on INT8 KV (its 16-head shapes are its own,
    // so each other format is timed before it is listed). gdn-f16-accumulate's +0.05 % was within
    // run-to-run spread, so it is not listed.
    Qualification{FastPath::IdleWidePrefill, {16, ActivationClass::A16, KvCacheStorage::BFloat16}},
    Qualification{FastPath::IdleWidePrefill, {16, ActivationClass::A16, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::IdleWidePrefill, {16, ActivationClass::A16, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::IdleWidePrefill, {16, ActivationClass::A16, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::IdleWidePrefill, {16, ActivationClass::A16, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::IdleWidePrefill, {16, ActivationClass::A16, KvCacheStorage::Vq2}},
    Qualification{FastPath::IdleWidePrefill, {16, ActivationClass::A16, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::PromptPv8, {16, ActivationClass::A16, KvCacheStorage::Int8Group64}},
    // The 35B's prompt-pv8 on the other formats it serves, each timed (pp16384, 2026-10-18): NVFP4
    // +1.51 %, K8V4 +1.59 %, VQ2 +0.15 %, K4V2 +0.27 %, every run ahead.
    Qualification{FastPath::PromptPv8, {16, ActivationClass::A16, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::PromptPv8, {16, ActivationClass::A16, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::PromptPv8, {16, ActivationClass::A16, KvCacheStorage::Vq2}},
    Qualification{FastPath::PromptPv8, {16, ActivationClass::A16, KvCacheStorage::Q4KeyVq2Value}},
    // The groupwise 27B's and the 35B-A3B's request-coupling paths, once their reproducible routes became
    // request-invariant (2026-10-22): each timed faster alone (ABBA, serve: free-cache-resume second-turn
    // TTFT -95.6 % and -58.8 %, preemption +203 % and +109 % aggregate, adaptive-speculation +1.18 % and
    // +7.96 % with MTP), then gated jointly per KV format (concurrency 4, prefix reuse, a 16,640-token pool,
    // DFlash2 with n-gram copies and MTP, 256 segments against the lossless decode references).
    Qualification{FastPath::AdaptiveSpeculation, {24, ActivationClass::A16, KvCacheStorage::BFloat16, kQ4}},
    Qualification{FastPath::AdaptiveSpeculation, {24, ActivationClass::A16, KvCacheStorage::Int8Group64, kQ4}},
    Qualification{FastPath::AdaptiveSpeculation, {24, ActivationClass::A16, KvCacheStorage::Fp8E4M3Row256, kQ4}},
    Qualification{FastPath::AdaptiveSpeculation, {24, ActivationClass::A16, KvCacheStorage::Nvfp4Group16, kQ4}},
    Qualification{FastPath::AdaptiveSpeculation, {24, ActivationClass::A16, KvCacheStorage::Fp8KeyNvfp4Value, kQ4}},
    Qualification{FastPath::AdaptiveSpeculation, {24, ActivationClass::A16, KvCacheStorage::Vq2, kQ4}},
    Qualification{FastPath::AdaptiveSpeculation, {24, ActivationClass::A16, KvCacheStorage::Q4KeyVq2Value, kQ4}},
    Qualification{FastPath::FreeCacheResume, {24, ActivationClass::A16, KvCacheStorage::BFloat16, kQ4}},
    Qualification{FastPath::FreeCacheResume, {24, ActivationClass::A16, KvCacheStorage::Int8Group64, kQ4}},
    Qualification{FastPath::FreeCacheResume, {24, ActivationClass::A16, KvCacheStorage::Fp8E4M3Row256, kQ4}},
    Qualification{FastPath::FreeCacheResume, {24, ActivationClass::A16, KvCacheStorage::Nvfp4Group16, kQ4}},
    Qualification{FastPath::FreeCacheResume, {24, ActivationClass::A16, KvCacheStorage::Fp8KeyNvfp4Value, kQ4}},
    Qualification{FastPath::FreeCacheResume, {24, ActivationClass::A16, KvCacheStorage::Vq2, kQ4}},
    Qualification{FastPath::FreeCacheResume, {24, ActivationClass::A16, KvCacheStorage::Q4KeyVq2Value, kQ4}},
    Qualification{FastPath::Preemption, {24, ActivationClass::A16, KvCacheStorage::BFloat16, kQ4}},
    Qualification{FastPath::Preemption, {24, ActivationClass::A16, KvCacheStorage::Int8Group64, kQ4}},
    Qualification{FastPath::Preemption, {24, ActivationClass::A16, KvCacheStorage::Fp8E4M3Row256, kQ4}},
    Qualification{FastPath::Preemption, {24, ActivationClass::A16, KvCacheStorage::Nvfp4Group16, kQ4}},
    Qualification{FastPath::Preemption, {24, ActivationClass::A16, KvCacheStorage::Fp8KeyNvfp4Value, kQ4}},
    Qualification{FastPath::Preemption, {24, ActivationClass::A16, KvCacheStorage::Vq2, kQ4}},
    Qualification{FastPath::Preemption, {24, ActivationClass::A16, KvCacheStorage::Q4KeyVq2Value, kQ4}},
    // The groupwise 27B's one-column rounds on batched-decode's routes (2026-10-22): one request decodes
    // +14.5 % (end to end +13.9 %), four +0.05 % (ABBA, INT8, pp512 + tg512), gated per KV format on plain
    // one-request decode (every round one column), 256 segments against the lossless decode reference.
    Qualification{FastPath::SingleColumnDecode, {24, ActivationClass::A16, KvCacheStorage::BFloat16, kQ4}},
    Qualification{FastPath::SingleColumnDecode, {24, ActivationClass::A16, KvCacheStorage::Int8Group64, kQ4}},
    Qualification{FastPath::SingleColumnDecode, {24, ActivationClass::A16, KvCacheStorage::Fp8E4M3Row256, kQ4}},
    Qualification{FastPath::SingleColumnDecode, {24, ActivationClass::A16, KvCacheStorage::Nvfp4Group16, kQ4}},
    Qualification{FastPath::SingleColumnDecode, {24, ActivationClass::A16, KvCacheStorage::Fp8KeyNvfp4Value, kQ4}},
    Qualification{FastPath::SingleColumnDecode, {24, ActivationClass::A16, KvCacheStorage::Vq2, kQ4}},
    Qualification{FastPath::SingleColumnDecode, {24, ActivationClass::A16, KvCacheStorage::Q4KeyVq2Value, kQ4}},
    Qualification{FastPath::AdaptiveSpeculation, {16, ActivationClass::A16, KvCacheStorage::BFloat16}},
    Qualification{FastPath::AdaptiveSpeculation, {16, ActivationClass::A16, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::AdaptiveSpeculation, {16, ActivationClass::A16, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::AdaptiveSpeculation, {16, ActivationClass::A16, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::AdaptiveSpeculation, {16, ActivationClass::A16, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::AdaptiveSpeculation, {16, ActivationClass::A16, KvCacheStorage::Vq2}},
    Qualification{FastPath::AdaptiveSpeculation, {16, ActivationClass::A16, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::FreeCacheResume, {16, ActivationClass::A16, KvCacheStorage::BFloat16}},
    Qualification{FastPath::FreeCacheResume, {16, ActivationClass::A16, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::FreeCacheResume, {16, ActivationClass::A16, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::FreeCacheResume, {16, ActivationClass::A16, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::FreeCacheResume, {16, ActivationClass::A16, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::FreeCacheResume, {16, ActivationClass::A16, KvCacheStorage::Vq2}},
    Qualification{FastPath::FreeCacheResume, {16, ActivationClass::A16, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::Preemption, {16, ActivationClass::A16, KvCacheStorage::BFloat16}},
    Qualification{FastPath::Preemption, {16, ActivationClass::A16, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::Preemption, {16, ActivationClass::A16, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::Preemption, {16, ActivationClass::A16, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::Preemption, {16, ActivationClass::A16, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::Preemption, {16, ActivationClass::A16, KvCacheStorage::Vq2}},
    Qualification{FastPath::Preemption, {16, ActivationClass::A16, KvCacheStorage::Q4KeyVq2Value}},
    // --draft-tokens auto's policy with the learned round cost (2026-10-18, INT8 KV). It changes no
    // kernel: each round's verify width is one a fixed --draft-tokens K already runs, through routes
    // qualified at every such width (6.1, item 3), so it is decided by speed alone. Against the best
    // single fixed length overall (NVFP4 27B: 5; 35B-A3B: 3), geometric mean over the default route at
    // concurrency 1, 2 and 4, sampled CLI text and (35B) the exact route: +2.1 % and +2.0 %; the
    // exceptions are in model-quality.md 6.7. The KV format changes only the round cost the policy
    // learns, so every format takes the INT8 timing.
    Qualification{FastPath::AdaptiveMtp, {24, ActivationClass::A4, KvCacheStorage::BFloat16, kNvfp4}},
    Qualification{FastPath::AdaptiveMtp, {24, ActivationClass::A4, KvCacheStorage::Int8Group64, kNvfp4}},
    Qualification{FastPath::AdaptiveMtp, {24, ActivationClass::A4, KvCacheStorage::Fp8E4M3Row256, kNvfp4}},
    Qualification{FastPath::AdaptiveMtp, {24, ActivationClass::A4, KvCacheStorage::Nvfp4Group16, kNvfp4}},
    Qualification{FastPath::AdaptiveMtp, {24, ActivationClass::A4, KvCacheStorage::Fp8KeyNvfp4Value, kNvfp4}},
    Qualification{FastPath::AdaptiveMtp, {24, ActivationClass::A4, KvCacheStorage::Vq2, kNvfp4}},
    Qualification{FastPath::AdaptiveMtp, {24, ActivationClass::A4, KvCacheStorage::Q4KeyVq2Value, kNvfp4}},
    Qualification{FastPath::AdaptiveMtp, {16, ActivationClass::A16, KvCacheStorage::BFloat16}},
    Qualification{FastPath::AdaptiveMtp, {16, ActivationClass::A16, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::AdaptiveMtp, {16, ActivationClass::A16, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::AdaptiveMtp, {16, ActivationClass::A16, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::AdaptiveMtp, {16, ActivationClass::A16, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::AdaptiveMtp, {16, ActivationClass::A16, KvCacheStorage::Vq2}},
    Qualification{FastPath::AdaptiveMtp, {16, ActivationClass::A16, KvCacheStorage::Q4KeyVq2Value}},
    // --draft-tokens auto's policy for the block drafters (2026-10-22, INT8 KV). Like adaptive-mtp it
    // changes no kernel: each round verifies leading drafts of a block a fixed --draft-tokens K
    // proposes, at widths a fixed K verifies (6.1, item 3). Against the configuration's best single
    // fixed length (NVFP4 27B DFlash2 7, 35B-A3B DFlash 3) at concurrency 1, 2 and 4 on code and
    // sampled docs, geometric means +1.6 % and +6.1 % (model-quality.md 6.7, with the exceptions).
    // The KV format changes only the round's absolute time, so every format takes the INT8 timing.
    Qualification{FastPath::AdaptiveDFlash, {24, ActivationClass::A4, KvCacheStorage::BFloat16, kNvfp4}},
    Qualification{FastPath::AdaptiveDFlash, {24, ActivationClass::A4, KvCacheStorage::Int8Group64, kNvfp4}},
    Qualification{FastPath::AdaptiveDFlash, {24, ActivationClass::A4, KvCacheStorage::Fp8E4M3Row256, kNvfp4}},
    Qualification{FastPath::AdaptiveDFlash, {24, ActivationClass::A4, KvCacheStorage::Nvfp4Group16, kNvfp4}},
    Qualification{FastPath::AdaptiveDFlash, {24, ActivationClass::A4, KvCacheStorage::Fp8KeyNvfp4Value, kNvfp4}},
    Qualification{FastPath::AdaptiveDFlash, {24, ActivationClass::A4, KvCacheStorage::Vq2, kNvfp4}},
    Qualification{FastPath::AdaptiveDFlash, {24, ActivationClass::A4, KvCacheStorage::Q4KeyVq2Value, kNvfp4}},
    Qualification{FastPath::AdaptiveDFlash, {16, ActivationClass::A16, KvCacheStorage::BFloat16}},
    Qualification{FastPath::AdaptiveDFlash, {16, ActivationClass::A16, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::AdaptiveDFlash, {16, ActivationClass::A16, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::AdaptiveDFlash, {16, ActivationClass::A16, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::AdaptiveDFlash, {16, ActivationClass::A16, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::AdaptiveDFlash, {16, ActivationClass::A16, KvCacheStorage::Vq2}},
    Qualification{FastPath::AdaptiveDFlash, {16, ActivationClass::A16, KvCacheStorage::Q4KeyVq2Value}},
    // batched-a8-decode (wide rounds' FP8 projections at the artifact's single-term 8-bit activations,
    // ahead of the two-term residual profile) by the owner's decision (2026-10-24), although it failed its
    // decode gate in the speculative arm on INT8 (model-quality.md 6.7): every KV format.
    Qualification{FastPath::BatchedA8Decode, {24, ActivationClass::A4, KvCacheStorage::BFloat16, kNvfp4}},
    Qualification{FastPath::BatchedA8Decode, {24, ActivationClass::A4, KvCacheStorage::Int8Group64, kNvfp4}},
    Qualification{FastPath::BatchedA8Decode, {24, ActivationClass::A4, KvCacheStorage::Fp8E4M3Row256, kNvfp4}},
    Qualification{FastPath::BatchedA8Decode, {24, ActivationClass::A4, KvCacheStorage::Nvfp4Group16, kNvfp4}},
    Qualification{FastPath::BatchedA8Decode, {24, ActivationClass::A4, KvCacheStorage::Fp8KeyNvfp4Value, kNvfp4}},
    Qualification{FastPath::BatchedA8Decode, {24, ActivationClass::A4, KvCacheStorage::Vq2, kNvfp4}},
    Qualification{FastPath::BatchedA8Decode, {24, ActivationClass::A4, KvCacheStorage::Q4KeyVq2Value, kNvfp4}},
    // On by the owner's decision of 2026-10-25 (a new path measured faster goes on by default before its
    // quality gate; the owner may turn it off once the gating regime is settled), in the configuration
    // measured, each against the default route (ABBA, RTX 5090, 2026-10-25, MTP 3, pp1280+tg256):
    // groupwise 27B, INT8 KV: q5-ksplit-mma decode +4.5 % (3 of 3 blocks, +4.48 to +4.54 %), fp16-gdn-state
    // decode +0.7 % (3 of 3, at least +0.70 %); pp4096 neutral for both. NVFP4 27B, INT8 KV: fp16-gdn-state
    // decode +0.7 % (3 of 3, at least +0.67 %), pp8192 neutral. Not the 35B-A3B (fp16-gdn-state one block
    // -3 %, q5-ksplit-mma neutral). The KV formats below INT8's precision (FP8, NVFP4, K8V4, VQ2, K4V2) take them
    // too by the owner's decision of 2026-11-01: neither path's kernels read the KV cache.
    Qualification{FastPath::Q5KSplitMma, {24, ActivationClass::A16, KvCacheStorage::Int8Group64, kQ4}},
    Qualification{FastPath::Q5KSplitMma, {24, ActivationClass::A16, KvCacheStorage::Fp8E4M3Row256, kQ4}},
    Qualification{FastPath::Q5KSplitMma, {24, ActivationClass::A16, KvCacheStorage::Nvfp4Group16, kQ4}},
    Qualification{FastPath::Q5KSplitMma, {24, ActivationClass::A16, KvCacheStorage::Fp8KeyNvfp4Value, kQ4}},
    Qualification{FastPath::Q5KSplitMma, {24, ActivationClass::A16, KvCacheStorage::Vq2, kQ4}},
    Qualification{FastPath::Q5KSplitMma, {24, ActivationClass::A16, KvCacheStorage::Q4KeyVq2Value, kQ4}},
    Qualification{FastPath::Fp16GdnState, {24, ActivationClass::A16, KvCacheStorage::Int8Group64, kQ4}},
    Qualification{FastPath::Fp16GdnState, {24, ActivationClass::A16, KvCacheStorage::Fp8E4M3Row256, kQ4}},
    Qualification{FastPath::Fp16GdnState, {24, ActivationClass::A16, KvCacheStorage::Nvfp4Group16, kQ4}},
    Qualification{FastPath::Fp16GdnState, {24, ActivationClass::A16, KvCacheStorage::Fp8KeyNvfp4Value, kQ4}},
    Qualification{FastPath::Fp16GdnState, {24, ActivationClass::A16, KvCacheStorage::Vq2, kQ4}},
    Qualification{FastPath::Fp16GdnState, {24, ActivationClass::A16, KvCacheStorage::Q4KeyVq2Value, kQ4}},
    Qualification{FastPath::Fp16GdnState, {24, ActivationClass::A4, KvCacheStorage::Int8Group64, kNvfp4}},
    Qualification{FastPath::Fp16GdnState, {24, ActivationClass::A4, KvCacheStorage::Fp8E4M3Row256, kNvfp4}},
    Qualification{FastPath::Fp16GdnState, {24, ActivationClass::A4, KvCacheStorage::Nvfp4Group16, kNvfp4}},
    Qualification{FastPath::Fp16GdnState, {24, ActivationClass::A4, KvCacheStorage::Fp8KeyNvfp4Value, kNvfp4}},
    Qualification{FastPath::Fp16GdnState, {24, ActivationClass::A4, KvCacheStorage::Vq2, kNvfp4}},
    Qualification{FastPath::Fp16GdnState, {24, ActivationClass::A4, KvCacheStorage::Q4KeyVq2Value, kNvfp4}},
    // gdn-tree-closed-form by the owner's rule of 2026-10-25 (a path measured faster goes on before its gate), where
    // measured (ABBA, RTX 5090, INT8 KV, greedy pp1280+tg256, fixed trees of 16, 6 blocks): NVFP4 27B DFlash2
    // decode +1.19 % (6 of 6, at least +1.01 %; rounds 1.0-1.3 % shorter), 35B-A3B DFlash rounds 1.0-1.7 % shorter in
    // 6 of 6 (decode +1.6 % where the greedy text matched; elsewhere the changed text moved the round count). Only
    // the GDN record changes, so every KV format.
    Qualification{FastPath::GdnTreeClosedForm, {24, ActivationClass::A4, KvCacheStorage::BFloat16, kNvfp4}},
    Qualification{FastPath::GdnTreeClosedForm, {24, ActivationClass::A4, KvCacheStorage::Int8Group64, kNvfp4}},
    Qualification{FastPath::GdnTreeClosedForm, {24, ActivationClass::A4, KvCacheStorage::Fp8E4M3Row256, kNvfp4}},
    Qualification{FastPath::GdnTreeClosedForm, {24, ActivationClass::A4, KvCacheStorage::Nvfp4Group16, kNvfp4}},
    Qualification{FastPath::GdnTreeClosedForm, {24, ActivationClass::A4, KvCacheStorage::Fp8KeyNvfp4Value, kNvfp4}},
    Qualification{FastPath::GdnTreeClosedForm, {24, ActivationClass::A4, KvCacheStorage::Vq2, kNvfp4}},
    Qualification{FastPath::GdnTreeClosedForm, {24, ActivationClass::A4, KvCacheStorage::Q4KeyVq2Value, kNvfp4}},
    Qualification{FastPath::GdnTreeClosedForm, {16, ActivationClass::A16, KvCacheStorage::BFloat16}},
    Qualification{FastPath::GdnTreeClosedForm, {16, ActivationClass::A16, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::GdnTreeClosedForm, {16, ActivationClass::A16, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::GdnTreeClosedForm, {16, ActivationClass::A16, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::GdnTreeClosedForm, {16, ActivationClass::A16, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::GdnTreeClosedForm, {16, ActivationClass::A16, KvCacheStorage::Vq2}},
    Qualification{FastPath::GdnTreeClosedForm, {16, ActivationClass::A16, KvCacheStorage::Q4KeyVq2Value}},
    // expert-a4-residual on the Qwen3.5-122B-A10B (32 heads, 8-bit FP8 activations, offloaded NVFP4 W4A16 experts)
    // by the owner's rule of 2026-10-25 (a path measured faster goes on before its gate): Ornith-1.5-122B MTP
    // decode +2.0 % (ABBA, RTX 5090, 2026-10-28, 4 of 4 pairs, worst +1.69 %). Only the experts' wide calls change,
    // so every KV format.
    Qualification{FastPath::ExpertA4Residual, {32, ActivationClass::A8, KvCacheStorage::BFloat16, GateUpFormat::NoDenseMlp, true}},
    Qualification{FastPath::ExpertA4Residual, {32, ActivationClass::A8, KvCacheStorage::Int8Group64, GateUpFormat::NoDenseMlp, true}},
    Qualification{FastPath::ExpertA4Residual, {32, ActivationClass::A8, KvCacheStorage::Fp8E4M3Row256, GateUpFormat::NoDenseMlp, true}},
    Qualification{FastPath::ExpertA4Residual, {32, ActivationClass::A8, KvCacheStorage::Nvfp4Group16, GateUpFormat::NoDenseMlp, true}},
    Qualification{FastPath::ExpertA4Residual, {32, ActivationClass::A8, KvCacheStorage::Fp8KeyNvfp4Value, GateUpFormat::NoDenseMlp, true}},
    Qualification{FastPath::ExpertA4Residual, {32, ActivationClass::A8, KvCacheStorage::Vq2, GateUpFormat::NoDenseMlp, true}},
    Qualification{FastPath::ExpertA4Residual, {32, ActivationClass::A8, KvCacheStorage::Q4KeyVq2Value, GateUpFormat::NoDenseMlp, true}},
    // free-cache-resume on the Qwen3.5-122B-A10B by the same rule: infernix-serve, Ornith-1.5-122B, INT8 KV, a
    // 15,027-token first turn and a short continuing one (2026-11-03, two servers an arm, ABBA): continuing-turn TTFT
    // 1.69 / 1.65 / 1.69 / 1.65 s (the 16,384-token grid holds no point below the first turn: 0 % reused) -> 0.44 /
    // 0.35 / 0.44 / 0.37 s (99.1 % reused). Where a cache resumes does not depend on the KV format, so every format.
    Qualification{FastPath::FreeCacheResume, {32, ActivationClass::A8, KvCacheStorage::BFloat16, GateUpFormat::NoDenseMlp, true}},
    Qualification{FastPath::FreeCacheResume, {32, ActivationClass::A8, KvCacheStorage::Int8Group64, GateUpFormat::NoDenseMlp, true}},
    Qualification{FastPath::FreeCacheResume, {32, ActivationClass::A8, KvCacheStorage::Fp8E4M3Row256, GateUpFormat::NoDenseMlp, true}},
    Qualification{FastPath::FreeCacheResume, {32, ActivationClass::A8, KvCacheStorage::Nvfp4Group16, GateUpFormat::NoDenseMlp, true}},
    Qualification{FastPath::FreeCacheResume, {32, ActivationClass::A8, KvCacheStorage::Fp8KeyNvfp4Value, GateUpFormat::NoDenseMlp, true}},
    Qualification{FastPath::FreeCacheResume, {32, ActivationClass::A8, KvCacheStorage::Vq2, GateUpFormat::NoDenseMlp, true}},
    Qualification{FastPath::FreeCacheResume, {32, ActivationClass::A8, KvCacheStorage::Q4KeyVq2Value, GateUpFormat::NoDenseMlp, true}},
    // preemption by the same rule: infernix-serve, Ornith-1.5-122B, INT8 KV, a 16,640-token pool, four concurrent
    // 3,027-token prompts reserving 4,096 output tokens and answering in 98-152 (2026-11-03, two servers an arm,
    // ABBA, the same replies): wall 9.25 / 9.28 s -> 8.88 / 8.95 s (+3.8 % aggregate), the third and fourth
    // requests' TTFT 5.4 / 7.0 s -> 3.1 / 4.2 s (held extents let two in at once). Where a request is admitted does
    // not depend on the KV format, so every format.
    Qualification{FastPath::Preemption, {32, ActivationClass::A8, KvCacheStorage::BFloat16, GateUpFormat::NoDenseMlp, true}},
    Qualification{FastPath::Preemption, {32, ActivationClass::A8, KvCacheStorage::Int8Group64, GateUpFormat::NoDenseMlp, true}},
    Qualification{FastPath::Preemption, {32, ActivationClass::A8, KvCacheStorage::Fp8E4M3Row256, GateUpFormat::NoDenseMlp, true}},
    Qualification{FastPath::Preemption, {32, ActivationClass::A8, KvCacheStorage::Nvfp4Group16, GateUpFormat::NoDenseMlp, true}},
    Qualification{FastPath::Preemption, {32, ActivationClass::A8, KvCacheStorage::Fp8KeyNvfp4Value, GateUpFormat::NoDenseMlp, true}},
    Qualification{FastPath::Preemption, {32, ActivationClass::A8, KvCacheStorage::Vq2, GateUpFormat::NoDenseMlp, true}},
    Qualification{FastPath::Preemption, {32, ActivationClass::A8, KvCacheStorage::Q4KeyVq2Value, GateUpFormat::NoDenseMlp, true}},
    // prompt-pv8 at the 122B's GQA group of 16, by the same rule: Ornith-1.5-122B, pp65536 from one expert state, two
    // rotated runs a format, every run ahead (2026-11-03): INT8 KV 6,588.0 -> 6,678.0 tok/s (+1.37 %), NVFP4 6,810.4
    // -> 6,971.6 (+2.37 %), K8V4 6,750.3 -> 6,934.2 (+2.73 %), VQ2 6,406.4 -> 6,448.7 (+0.66 %), K4V2 6,365.7 ->
    // 6,421.6 (+0.88 %); runs of one arm within 0.1 %. gdn-f16-accumulate was level there (+0.01 %): not registered.
    Qualification{FastPath::PromptPv8, {32, ActivationClass::A8, KvCacheStorage::Int8Group64, GateUpFormat::NoDenseMlp, true}},
    Qualification{FastPath::PromptPv8, {32, ActivationClass::A8, KvCacheStorage::Nvfp4Group16, GateUpFormat::NoDenseMlp, true}},
    Qualification{FastPath::PromptPv8, {32, ActivationClass::A8, KvCacheStorage::Fp8KeyNvfp4Value, GateUpFormat::NoDenseMlp, true}},
    Qualification{FastPath::PromptPv8, {32, ActivationClass::A8, KvCacheStorage::Vq2, GateUpFormat::NoDenseMlp, true}},
    Qualification{FastPath::PromptPv8, {32, ActivationClass::A8, KvCacheStorage::Q4KeyVq2Value, GateUpFormat::NoDenseMlp, true}},
    // NVIDIA's NVFP4 Qwen3.8-27B artifacts under --a16-activations (24 heads, 16-bit activations, NVFP4 gate/up: a
    // 16-bit 27B of another gate/up format, such as the Q6 gate/up recipe or a Q8_0 GGUF import, is not this
    // configuration and none of these was measured on one), by the owner's rule of 2026-11-19 (a fast path enabled
    // elsewhere goes on wherever it measures faster, ahead of its gate), measured on NVIDIA's NVFP4-QAD bit-exact
    // conversion (RTX 5090, INT8 KV, two rotated rounds against the configuration without the path, model-quality.md
    // 6.7): batched-decode plain decode +14.5/+14.8 % at one request and +12.1/+12.4 % at four, decode-split64 +0.5 %
    // and fp16-gdn-state +1.0 % beside it, idle-wide-prefill pp16384 +4.6/+4.7 %, gdn-f16-accumulate +0.9/+1.1 %,
    // prompt-pv8 +0.22/+0.22 % (pp4096 level), adaptive-speculation DFlash2 +2.0 % (one request) and +3.2 % (two),
    // free-cache-resume continuing-turn TTFT 0.13-0.33 s -> 0.04-0.06 s, preemption wall -2.4 % (the same replies).
    // Each path's other KV formats are the NVFP4 27B's (the same kernels and shapes, 6.1); fp16-gdn-state BF16 by its
    // own timing below. Not registered: single-column-decode (batched-decode's routes, +0.1 % at four requests),
    // batch-split-attention (-0.04/-0.2 % at four), adaptive-mtp (-2.8 % and -1.6 % against five fixed drafts at one
    // and four requests), gumbel-sampling (-0.5 to -2.0 %), adaptive-dflash (with the NVFP4 27B's round costs: +38 %
    // and +4.9 % against seven fixed drafts on the bench's repeating text, but on five real prompts (greedy, 256
    // tokens, ABBA) the fixed seven were faster on four, +3.2 % summed (the worst prompt -11.6 %), and on the code and
    // docs slices that qualified it on the default route -2.2 % and +3.9 %).
    Qualification{FastPath::BatchedDecode, {24, ActivationClass::A16, KvCacheStorage::BFloat16, kNvfp4}},
    Qualification{FastPath::BatchedDecode, {24, ActivationClass::A16, KvCacheStorage::Int8Group64, kNvfp4}},
    Qualification{FastPath::BatchedDecode, {24, ActivationClass::A16, KvCacheStorage::Fp8E4M3Row256, kNvfp4}},
    Qualification{FastPath::BatchedDecode, {24, ActivationClass::A16, KvCacheStorage::Nvfp4Group16, kNvfp4}},
    Qualification{FastPath::BatchedDecode, {24, ActivationClass::A16, KvCacheStorage::Fp8KeyNvfp4Value, kNvfp4}},
    Qualification{FastPath::BatchedDecode, {24, ActivationClass::A16, KvCacheStorage::Vq2, kNvfp4}},
    Qualification{FastPath::BatchedDecode, {24, ActivationClass::A16, KvCacheStorage::Q4KeyVq2Value, kNvfp4}},
    Qualification{FastPath::DecodeSplit64, {24, ActivationClass::A16, KvCacheStorage::Int8Group64, kNvfp4}},
    Qualification{FastPath::Fp16GdnState, {24, ActivationClass::A16, KvCacheStorage::BFloat16, kNvfp4}},
    Qualification{FastPath::Fp16GdnState, {24, ActivationClass::A16, KvCacheStorage::Int8Group64, kNvfp4}},
    Qualification{FastPath::Fp16GdnState, {24, ActivationClass::A16, KvCacheStorage::Fp8E4M3Row256, kNvfp4}},
    Qualification{FastPath::Fp16GdnState, {24, ActivationClass::A16, KvCacheStorage::Nvfp4Group16, kNvfp4}},
    Qualification{FastPath::Fp16GdnState, {24, ActivationClass::A16, KvCacheStorage::Fp8KeyNvfp4Value, kNvfp4}},
    Qualification{FastPath::Fp16GdnState, {24, ActivationClass::A16, KvCacheStorage::Vq2, kNvfp4}},
    Qualification{FastPath::Fp16GdnState, {24, ActivationClass::A16, KvCacheStorage::Q4KeyVq2Value, kNvfp4}},
    Qualification{FastPath::PromptPv8, {24, ActivationClass::A16, KvCacheStorage::Int8Group64, kNvfp4}},
    Qualification{FastPath::PromptPv8, {24, ActivationClass::A16, KvCacheStorage::Nvfp4Group16, kNvfp4}},
    Qualification{FastPath::PromptPv8, {24, ActivationClass::A16, KvCacheStorage::Fp8KeyNvfp4Value, kNvfp4}},
    Qualification{FastPath::PromptPv8, {24, ActivationClass::A16, KvCacheStorage::Vq2, kNvfp4}},
    Qualification{FastPath::PromptPv8, {24, ActivationClass::A16, KvCacheStorage::Q4KeyVq2Value, kNvfp4}},
    Qualification{FastPath::IdleWidePrefill, {24, ActivationClass::A16, KvCacheStorage::BFloat16, kNvfp4}},
    Qualification{FastPath::IdleWidePrefill, {24, ActivationClass::A16, KvCacheStorage::Int8Group64, kNvfp4}},
    Qualification{FastPath::IdleWidePrefill, {24, ActivationClass::A16, KvCacheStorage::Fp8E4M3Row256, kNvfp4}},
    Qualification{FastPath::IdleWidePrefill, {24, ActivationClass::A16, KvCacheStorage::Nvfp4Group16, kNvfp4}},
    Qualification{FastPath::IdleWidePrefill, {24, ActivationClass::A16, KvCacheStorage::Fp8KeyNvfp4Value, kNvfp4}},
    Qualification{FastPath::IdleWidePrefill, {24, ActivationClass::A16, KvCacheStorage::Vq2, kNvfp4}},
    Qualification{FastPath::IdleWidePrefill, {24, ActivationClass::A16, KvCacheStorage::Q4KeyVq2Value, kNvfp4}},
    Qualification{FastPath::GdnF16Accumulate, {24, ActivationClass::A16, KvCacheStorage::BFloat16, kNvfp4}},
    Qualification{FastPath::GdnF16Accumulate, {24, ActivationClass::A16, KvCacheStorage::Int8Group64, kNvfp4}},
    Qualification{FastPath::GdnF16Accumulate, {24, ActivationClass::A16, KvCacheStorage::Fp8E4M3Row256, kNvfp4}},
    Qualification{FastPath::GdnF16Accumulate, {24, ActivationClass::A16, KvCacheStorage::Nvfp4Group16, kNvfp4}},
    Qualification{FastPath::GdnF16Accumulate, {24, ActivationClass::A16, KvCacheStorage::Fp8KeyNvfp4Value, kNvfp4}},
    Qualification{FastPath::GdnF16Accumulate, {24, ActivationClass::A16, KvCacheStorage::Vq2, kNvfp4}},
    Qualification{FastPath::GdnF16Accumulate, {24, ActivationClass::A16, KvCacheStorage::Q4KeyVq2Value, kNvfp4}},
    Qualification{FastPath::AdaptiveSpeculation, {24, ActivationClass::A16, KvCacheStorage::BFloat16, kNvfp4}},
    Qualification{FastPath::AdaptiveSpeculation, {24, ActivationClass::A16, KvCacheStorage::Int8Group64, kNvfp4}},
    Qualification{FastPath::AdaptiveSpeculation, {24, ActivationClass::A16, KvCacheStorage::Fp8E4M3Row256, kNvfp4}},
    Qualification{FastPath::AdaptiveSpeculation, {24, ActivationClass::A16, KvCacheStorage::Nvfp4Group16, kNvfp4}},
    Qualification{FastPath::AdaptiveSpeculation, {24, ActivationClass::A16, KvCacheStorage::Fp8KeyNvfp4Value, kNvfp4}},
    Qualification{FastPath::AdaptiveSpeculation, {24, ActivationClass::A16, KvCacheStorage::Vq2, kNvfp4}},
    Qualification{FastPath::AdaptiveSpeculation, {24, ActivationClass::A16, KvCacheStorage::Q4KeyVq2Value, kNvfp4}},
    Qualification{FastPath::FreeCacheResume, {24, ActivationClass::A16, KvCacheStorage::BFloat16, kNvfp4}},
    Qualification{FastPath::FreeCacheResume, {24, ActivationClass::A16, KvCacheStorage::Int8Group64, kNvfp4}},
    Qualification{FastPath::FreeCacheResume, {24, ActivationClass::A16, KvCacheStorage::Fp8E4M3Row256, kNvfp4}},
    Qualification{FastPath::FreeCacheResume, {24, ActivationClass::A16, KvCacheStorage::Nvfp4Group16, kNvfp4}},
    Qualification{FastPath::FreeCacheResume, {24, ActivationClass::A16, KvCacheStorage::Fp8KeyNvfp4Value, kNvfp4}},
    Qualification{FastPath::FreeCacheResume, {24, ActivationClass::A16, KvCacheStorage::Vq2, kNvfp4}},
    Qualification{FastPath::FreeCacheResume, {24, ActivationClass::A16, KvCacheStorage::Q4KeyVq2Value, kNvfp4}},
    Qualification{FastPath::Preemption, {24, ActivationClass::A16, KvCacheStorage::BFloat16, kNvfp4}},
    Qualification{FastPath::Preemption, {24, ActivationClass::A16, KvCacheStorage::Int8Group64, kNvfp4}},
    Qualification{FastPath::Preemption, {24, ActivationClass::A16, KvCacheStorage::Fp8E4M3Row256, kNvfp4}},
    Qualification{FastPath::Preemption, {24, ActivationClass::A16, KvCacheStorage::Nvfp4Group16, kNvfp4}},
    Qualification{FastPath::Preemption, {24, ActivationClass::A16, KvCacheStorage::Fp8KeyNvfp4Value, kNvfp4}},
    Qualification{FastPath::Preemption, {24, ActivationClass::A16, KvCacheStorage::Vq2, kNvfp4}},
    Qualification{FastPath::Preemption, {24, ActivationClass::A16, KvCacheStorage::Q4KeyVq2Value, kNvfp4}},
    // BF16 KV, by the same rule where timed faster (2026-11-19, ABBA, pp2048 + tg256): fp16-gdn-state on the NVFP4 27B
    // plain decode +0.81/+0.32 % and MTP +0.64/+0.68 %, on the groupwise 27B +0.42/+0.60 %; q5-ksplit-mma on the
    // groupwise 27B's MTP decode +0.12/+0.09 % (prefill beside it +0.5 %). gumbel-sampling was slower on the groupwise
    // 27B (-0.31/-0.31 %): not registered there.
    Qualification{FastPath::Fp16GdnState, {24, ActivationClass::A4, KvCacheStorage::BFloat16, kNvfp4}},
    Qualification{FastPath::Fp16GdnState, {24, ActivationClass::A16, KvCacheStorage::BFloat16, kQ4}},
    Qualification{FastPath::Q5KSplitMma, {24, ActivationClass::A16, KvCacheStorage::BFloat16, kQ4}},
    // The NVFP4 27B under --a8-activations (24 heads, 8-bit activations at every width, NVFP4 gate/up), by the same rule and on the same conversion and workloads (2026-11-19): idle-wide-prefill
    // pp16384 +6.4/+6.7 %, gdn-f16-accumulate +0.7/+1.1 %, fp16-gdn-state plain decode +0.4 %, decode-split64 (alone
    // +0.08/+0.14 %, within the spread; jointly with fp16-gdn-state +0.6 % at one request and +1.7 % at four; the same
    // attention kernels as under --a16-activations, +0.5 % there), adaptive-speculation DFlash2 +1.8 % (one request) and +2.9 % (two),
    // free-cache-resume continuing-turn TTFT 0.05-0.14 s -> 0.04-0.06 s, preemption wall 5.00-5.04 -> 4.72-4.73 s. Not
    // registered: batched-decode and single-column-decode (level: the 8-bit projections keep their route at every
    // width), batch-split-attention (-0.1 %), prompt-pv8 (level), adaptive-mtp (-4.2 % and -1.5 % against five fixed
    // drafts), gumbel-sampling (-0.4 %), adaptive-dflash (+43 % and +5.6 % on the bench's repeating text, but on five
    // real prompts the fixed seven drafts were faster on three, +16.4 % summed (+4.6 % without the one prompt whose
    // texts diverged; the worst -10.7 %), against -3.5 % and -2.8 % on the code and docs slices). fp16-gdn-state's
    // BF16 KV by its BF16 timings above (its kernels do not read the KV cache).
    Qualification{FastPath::IdleWidePrefill, {24, ActivationClass::A8, KvCacheStorage::BFloat16, kNvfp4}},
    Qualification{FastPath::IdleWidePrefill, {24, ActivationClass::A8, KvCacheStorage::Int8Group64, kNvfp4}},
    Qualification{FastPath::IdleWidePrefill, {24, ActivationClass::A8, KvCacheStorage::Fp8E4M3Row256, kNvfp4}},
    Qualification{FastPath::IdleWidePrefill, {24, ActivationClass::A8, KvCacheStorage::Nvfp4Group16, kNvfp4}},
    Qualification{FastPath::IdleWidePrefill, {24, ActivationClass::A8, KvCacheStorage::Fp8KeyNvfp4Value, kNvfp4}},
    Qualification{FastPath::IdleWidePrefill, {24, ActivationClass::A8, KvCacheStorage::Vq2, kNvfp4}},
    Qualification{FastPath::IdleWidePrefill, {24, ActivationClass::A8, KvCacheStorage::Q4KeyVq2Value, kNvfp4}},
    Qualification{FastPath::GdnF16Accumulate, {24, ActivationClass::A8, KvCacheStorage::BFloat16, kNvfp4}},
    Qualification{FastPath::GdnF16Accumulate, {24, ActivationClass::A8, KvCacheStorage::Int8Group64, kNvfp4}},
    Qualification{FastPath::GdnF16Accumulate, {24, ActivationClass::A8, KvCacheStorage::Fp8E4M3Row256, kNvfp4}},
    Qualification{FastPath::GdnF16Accumulate, {24, ActivationClass::A8, KvCacheStorage::Nvfp4Group16, kNvfp4}},
    Qualification{FastPath::GdnF16Accumulate, {24, ActivationClass::A8, KvCacheStorage::Fp8KeyNvfp4Value, kNvfp4}},
    Qualification{FastPath::GdnF16Accumulate, {24, ActivationClass::A8, KvCacheStorage::Vq2, kNvfp4}},
    Qualification{FastPath::GdnF16Accumulate, {24, ActivationClass::A8, KvCacheStorage::Q4KeyVq2Value, kNvfp4}},
    Qualification{FastPath::Fp16GdnState, {24, ActivationClass::A8, KvCacheStorage::BFloat16, kNvfp4}},
    Qualification{FastPath::Fp16GdnState, {24, ActivationClass::A8, KvCacheStorage::Int8Group64, kNvfp4}},
    Qualification{FastPath::Fp16GdnState, {24, ActivationClass::A8, KvCacheStorage::Fp8E4M3Row256, kNvfp4}},
    Qualification{FastPath::Fp16GdnState, {24, ActivationClass::A8, KvCacheStorage::Nvfp4Group16, kNvfp4}},
    Qualification{FastPath::Fp16GdnState, {24, ActivationClass::A8, KvCacheStorage::Fp8KeyNvfp4Value, kNvfp4}},
    Qualification{FastPath::Fp16GdnState, {24, ActivationClass::A8, KvCacheStorage::Vq2, kNvfp4}},
    Qualification{FastPath::Fp16GdnState, {24, ActivationClass::A8, KvCacheStorage::Q4KeyVq2Value, kNvfp4}},
    Qualification{FastPath::AdaptiveSpeculation, {24, ActivationClass::A8, KvCacheStorage::BFloat16, kNvfp4}},
    Qualification{FastPath::AdaptiveSpeculation, {24, ActivationClass::A8, KvCacheStorage::Int8Group64, kNvfp4}},
    Qualification{FastPath::AdaptiveSpeculation, {24, ActivationClass::A8, KvCacheStorage::Fp8E4M3Row256, kNvfp4}},
    Qualification{FastPath::AdaptiveSpeculation, {24, ActivationClass::A8, KvCacheStorage::Nvfp4Group16, kNvfp4}},
    Qualification{FastPath::AdaptiveSpeculation, {24, ActivationClass::A8, KvCacheStorage::Fp8KeyNvfp4Value, kNvfp4}},
    Qualification{FastPath::AdaptiveSpeculation, {24, ActivationClass::A8, KvCacheStorage::Vq2, kNvfp4}},
    Qualification{FastPath::AdaptiveSpeculation, {24, ActivationClass::A8, KvCacheStorage::Q4KeyVq2Value, kNvfp4}},
    Qualification{FastPath::FreeCacheResume, {24, ActivationClass::A8, KvCacheStorage::BFloat16, kNvfp4}},
    Qualification{FastPath::FreeCacheResume, {24, ActivationClass::A8, KvCacheStorage::Int8Group64, kNvfp4}},
    Qualification{FastPath::FreeCacheResume, {24, ActivationClass::A8, KvCacheStorage::Fp8E4M3Row256, kNvfp4}},
    Qualification{FastPath::FreeCacheResume, {24, ActivationClass::A8, KvCacheStorage::Nvfp4Group16, kNvfp4}},
    Qualification{FastPath::FreeCacheResume, {24, ActivationClass::A8, KvCacheStorage::Fp8KeyNvfp4Value, kNvfp4}},
    Qualification{FastPath::FreeCacheResume, {24, ActivationClass::A8, KvCacheStorage::Vq2, kNvfp4}},
    Qualification{FastPath::FreeCacheResume, {24, ActivationClass::A8, KvCacheStorage::Q4KeyVq2Value, kNvfp4}},
    Qualification{FastPath::Preemption, {24, ActivationClass::A8, KvCacheStorage::BFloat16, kNvfp4}},
    Qualification{FastPath::Preemption, {24, ActivationClass::A8, KvCacheStorage::Int8Group64, kNvfp4}},
    Qualification{FastPath::Preemption, {24, ActivationClass::A8, KvCacheStorage::Fp8E4M3Row256, kNvfp4}},
    Qualification{FastPath::Preemption, {24, ActivationClass::A8, KvCacheStorage::Nvfp4Group16, kNvfp4}},
    Qualification{FastPath::Preemption, {24, ActivationClass::A8, KvCacheStorage::Fp8KeyNvfp4Value, kNvfp4}},
    Qualification{FastPath::Preemption, {24, ActivationClass::A8, KvCacheStorage::Vq2, kNvfp4}},
    Qualification{FastPath::Preemption, {24, ActivationClass::A8, KvCacheStorage::Q4KeyVq2Value, kNvfp4}},
    Qualification{FastPath::DecodeSplit64, {24, ActivationClass::A8, KvCacheStorage::Int8Group64, kNvfp4}},
    // gumbel-sampling below INT8's precision, by the owner's decision of 2026-11-01 (a path registered on INT8 KV runs
    // on every format below its precision when its kernels do not read the KV cache: sampling does not).
    Qualification{FastPath::GumbelSampling, {24, ActivationClass::A4, KvCacheStorage::Fp8E4M3Row256, kNvfp4}},
    Qualification{FastPath::GumbelSampling, {24, ActivationClass::A4, KvCacheStorage::Nvfp4Group16, kNvfp4}},
    Qualification{FastPath::GumbelSampling, {24, ActivationClass::A4, KvCacheStorage::Fp8KeyNvfp4Value, kNvfp4}},
    Qualification{FastPath::GumbelSampling, {24, ActivationClass::A4, KvCacheStorage::Vq2, kNvfp4}},
    Qualification{FastPath::GumbelSampling, {24, ActivationClass::A4, KvCacheStorage::Q4KeyVq2Value, kNvfp4}},
    // Gumbel-max sampling on the NVFP4 27B's MTP rounds (2026-11-16, the owner's registration where it was timed
    // faster: +8.5 %; model-quality.md 6.7 holds the timing and that its distribution test is still to run).
    Qualification{FastPath::GumbelSampling, {24, ActivationClass::A4, KvCacheStorage::Int8Group64, kNvfp4}},
    // q8-dual-int8 (the mixers' output projections) and q8-dual-int8-input (the GDN and attention input projections) on the
    // Qwen3.6-35B-A3B's prompt calls (RX-693): ENABLED UNQUALIFIED by the owner's decision of 2026-12-17, as a path measured
    // faster whose activations are 16-bit (two-term int8, the A16 class; no model-level gate has run for it). Measured
    // (RTX 5090, qwen3_6_35b_a3b.ninfer, INT8 KV, prefill tok/s, ABBA of 4-6 blocks, every pair better, spread at most 0.3 %):
    // against the exact route both paths gave +5.1 % at pp4096 and +3.7 % at pp16384 (the input path alone +4.2 % and
    // +3.3 %, the output path alone +0.8 % and +0.4 %, which is unresolved), and the producers' fused forms (the conv in
    // the GDN projection's epilogue, the output projections fed the gated norm's / sigmoid gate's planes: the same bits)
    // added +2.6 % and +2.4 % on top. The projections do not read the KV cache, so every KV format takes them (the owner's
    // decision of 2026-11-01 above); Bf16Packed is qualified as BFloat16. q8_dual_int8_geometry restricts the rows to
    // resident 16-head MoE models with Q8 mixer projections. model-quality.md 6.7 holds the measurement.
    Qualification{FastPath::Q8DualInt8, {16, ActivationClass::A16, KvCacheStorage::BFloat16}},
    Qualification{FastPath::Q8DualInt8, {16, ActivationClass::A16, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::Q8DualInt8, {16, ActivationClass::A16, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::Q8DualInt8, {16, ActivationClass::A16, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::Q8DualInt8, {16, ActivationClass::A16, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::Q8DualInt8, {16, ActivationClass::A16, KvCacheStorage::Vq2}},
    Qualification{FastPath::Q8DualInt8, {16, ActivationClass::A16, KvCacheStorage::Q4KeyVq2Value}},
    Qualification{FastPath::Q8DualInt8Input, {16, ActivationClass::A16, KvCacheStorage::BFloat16}},
    Qualification{FastPath::Q8DualInt8Input, {16, ActivationClass::A16, KvCacheStorage::Int8Group64}},
    Qualification{FastPath::Q8DualInt8Input, {16, ActivationClass::A16, KvCacheStorage::Fp8E4M3Row256}},
    Qualification{FastPath::Q8DualInt8Input, {16, ActivationClass::A16, KvCacheStorage::Nvfp4Group16}},
    Qualification{FastPath::Q8DualInt8Input, {16, ActivationClass::A16, KvCacheStorage::Fp8KeyNvfp4Value}},
    Qualification{FastPath::Q8DualInt8Input, {16, ActivationClass::A16, KvCacheStorage::Vq2}},
    Qualification{FastPath::Q8DualInt8Input, {16, ActivationClass::A16, KvCacheStorage::Q4KeyVq2Value}},
};
// Every row names the gate/up format it was measured on, or that its model has no dense MLP: a row keyed Other would
// match a dense model of a format nobody measured (a 27B, or a 16-head dense Qwen3.5 beside the 35B-A3B's rows).
static_assert(std::none_of(kQualified.begin(), kQualified.end(), [](const Qualification& entry) {
    return entry.configuration.gate_up == GateUpFormat::Other;
}));

// The Qwen3.6-35B-A3B class the q8-dual-int8 routes were built for (docs: RX-693): resident experts, a MoE (no dense MLP),
// 16 query heads, 16-bit activations and Q8 mixer projections. The Op admits only the shapes its kernels cover
// (q8_dual_int8_admits), so a Q8 recipe of other shapes keeps its exact projections.
bool q8_dual_int8_geometry(const FastPathConfiguration& configuration) {
    return configuration.q8_dense && configuration.query_heads == 16 &&
           configuration.activations == ActivationClass::A16 && configuration.gate_up == GateUpFormat::NoDenseMlp &&
           !configuration.offloaded_experts;
}

// The NVFP4 Qwen3.8-27B artifacts (24 heads, NVFP4 gate/up), whatever activation precision a flag gives them
// (--a16-activations, --a8-activations): the same drafters and target shapes, so adaptive drafting takes their
// round costs. A 27B of another gate/up format keeps the generic constants.
bool nvfp4_27b(const FastPathConfiguration& configuration) {
    return configuration.query_heads == 24 && configuration.gate_up == GateUpFormat::Nvfp4 &&
           !configuration.offloaded_experts;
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

const char* activation_name(ActivationClass activations) {
    switch (activations) {
    case ActivationClass::A4: return "4-bit";
    case ActivationClass::A8: return "8-bit";
    case ActivationClass::A16: return "16-bit";
    }
    return "unknown";
}

} // namespace

std::string describe(const FastPathConfiguration& configuration) {
    const char* gate_up = configuration.gate_up == GateUpFormat::GroupwiseQ4 ? ", Q4 gate/up"
                          : configuration.gate_up == GateUpFormat::Nvfp4     ? ", NVFP4 gate/up"
                                                                             : "";
    return std::to_string(configuration.query_heads) + " heads, " +
           activation_name(configuration.activations) + " activations, " +
           kv_name(configuration.kv) + " KV" + gate_up +
           (configuration.offloaded_experts ? ", offloaded experts" : "");
}

FastPathConfiguration fast_path_configuration(const Model& model, const EngineOptions& options) {
    const auto& attention = model.config().text.attention;
    return fast_path_configuration(model.weight_data(), model.weights().text,
                                   attention ? static_cast<std::uint32_t>(attention->num_attention_heads) : 0U,
                                   model.offloaded_experts(), options);
}

FastPathConfiguration fast_path_configuration(const LoadPlan& plan, const EngineOptions& options) {
    const auto& attention = plan.config().text.attention;
    const ConfigurationWeights weights{
        .count      = plan.weight_count(),
        .name       = [&plan](std::size_t index) { return std::string_view(plan.parameter(WeightId{index}).name); },
        .uses       = [&plan](std::size_t index) { return plan.uses(WeightId{index}); },
        .geometries = [&plan](WeightId id) { return plan.stored_geometries(id); }};
    return configuration_of(weights, plan.weights().text,
                            attention ? static_cast<std::uint32_t>(attention->num_attention_heads) : 0U,
                            plan.offloaded_experts(), options);
}

FastPathConfiguration fast_path_configuration(std::span<const BoundWeight> bound, const TextWeights& text,
                                              std::uint32_t query_heads, bool offloaded_experts,
                                              const EngineOptions& options) {
    const ConfigurationWeights weights{
        .count = bound.size(),
        .name  = [bound](std::size_t index) { return std::string_view(bound[index].name); },
        .uses  = [bound](std::size_t index) { return std::span<const WeightUse>(bound[index].uses); },
        .geometries = [bound](WeightId id) {
            std::vector<WeightGeometry> out;
            if (id.index >= bound.size()) { return out; } // an unbound id (a model without that projection)
            for (const WeightRegion& part : bound[id.index].view.parts) {
                if (part.parent == nullptr) { return std::vector<WeightGeometry>{}; }
                out.push_back(part.parent->geometry);
            }
            return out;
        }};
    return configuration_of(weights, text, query_heads, offloaded_experts, options);
}

// One derivation for the Model's materialized views and the LoadPlan's bindings (RX-1063): the stored format of each
// weight's parents is the artifact's, so the configuration is the same before the upload as after it.
FastPathConfiguration configuration_of(const ConfigurationWeights& weights, const TextWeights& text,
                                       std::uint32_t query_heads, bool offloaded_experts,
                                       const EngineOptions& options) {
    ActivationClass activations = ActivationClass::A16;
    // Text-decoder weights only: drafter and vision weights change proposals and encodings, not
    // the precision of the decoder's own arithmetic.
    for (std::size_t index = 0; index < weights.count; ++index) {
        if (!weights.name(index).starts_with("text/")) { continue; }
        for (const WeightUse& use : weights.uses(index)) {
            if (ops::allows_a4(use.policy)) {
                activations = ActivationClass::A4;
            } else if ((ops::allows_a8(use.policy) || ops::a8_only(use.policy)) &&
                       activations == ActivationClass::A16) {
                activations = ActivationClass::A8;
            }
        }
    }
    // Whether every part of a weight's view lies in a parent the predicate accepts.
    const auto stored_as = [&](WeightId id, auto&& accepts) {
        const std::vector<WeightGeometry> parents = weights.geometries(id); // empty: unbound, or no parts
        return !parents.empty() && std::all_of(parents.begin(), parents.end(), accepts);
    };
    // The groupwise recipes: RowSplit Q4_G64_FP16.
    const auto groupwise_q4 = [](const WeightGeometry& geometry) {
        return geometry.format == QType::Q4_G64_FP16 && geometry.layout == QuantLayout::RowSplit;
    };
    // NVFP4, with a divisor or ModelOpt's multiplier, in any layout.
    const auto nvfp4 = [](const WeightGeometry& geometry) {
        return geometry.format == QType::NVFP4 || geometry.format == QType::NVFP4_MUL;
    };
    // The mixers' output projections (the prompt routes of the Q8 recipes read them): every layer's in RowSplit Q8.
    const auto row_split_q8 = [](const WeightGeometry& geometry) {
        return geometry.format == QType::Q8_G32_FP16 && geometry.layout == QuantLayout::RowSplit;
    };
    bool q8_dense = !text.layers.empty();
    for (const BlockWeights& layer : text.layers) {
        const WeightId output = std::visit([](const auto& mixer) { return mixer.output; }, layer.mixer);
        q8_dense              = q8_dense && stored_as(output, row_split_q8);
    }
    // A text layer whose dense MLP gate and up are both in the format decides it (orcarouter's NVFP4 27B keeps FP8 in
    // its last eight MLPs).
    bool q4_gate_up = false, nvfp4_gate_up = false, dense_mlp = false;
    for (const BlockWeights& layer : text.layers) {
        if (const auto* dense = std::get_if<DenseWeights>(&layer.ffn)) {
            dense_mlp     = true;
            q4_gate_up    = q4_gate_up || (stored_as(dense->gate, groupwise_q4) && stored_as(dense->up, groupwise_q4));
            nvfp4_gate_up = nvfp4_gate_up || (stored_as(dense->gate, nvfp4) && stored_as(dense->up, nvfp4));
        }
    }
    return {.query_heads       = query_heads,
            .activations       = activations,
            // Packed BF16 KV gives attention bf16's K and V bits: it is qualified as bf16.
            .kv                = options.kv_cache == KvCacheStorage::Bf16Packed ? KvCacheStorage::BFloat16
                                                                                 : options.kv_cache,
            .gate_up           = !dense_mlp      ? GateUpFormat::NoDenseMlp
                                 : q4_gate_up    ? GateUpFormat::GroupwiseQ4
                                 : nvfp4_gate_up ? GateUpFormat::Nvfp4
                                                 : GateUpFormat::Other,
            .offloaded_experts = offloaded_experts,
            .q8_dense          = q8_dense};
}

bool fast_path_applies(FastPath path, const FastPathConfiguration& configuration,
                       const EngineOptions& options) {
    switch (path) {
    case FastPath::BatchedDecode:
    case FastPath::SingleColumnDecode:
    case FastPath::BatchSplitAttention:
    case FastPath::Preemption: return true;
    case FastPath::BatchedA8Decode:
    case FastPath::BatchedA8ResidualDecode:
    case FastPath::BatchedA8SubsetDecode: return configuration.activations != ActivationClass::A16;
    case FastPath::BatchedA4Decode:
    case FastPath::BatchedA4ResidualDecode: return configuration.activations == ActivationClass::A4;
    case FastPath::AdaptiveSpeculation: return options.speculative.backend != SpeculativeBackend::None;
    case FastPath::FreeCacheResume: return options.context_cache.enabled;
    case FastPath::PromptPv8:
        switch (configuration.kv) {
        case KvCacheStorage::Int8Group64: return !options.original_int8_prefill_kernel;
        case KvCacheStorage::Nvfp4Group16: return !options.original_nvfp4_prefill_kernel;
        case KvCacheStorage::Fp8KeyNvfp4Value:
        case KvCacheStorage::Vq2:
        case KvCacheStorage::Q4KeyVq2Value: return true;
        case KvCacheStorage::BFloat16:
        case KvCacheStorage::Bf16Packed:
        case KvCacheStorage::Fp8E4M3Row256: return false;
        }
        return false;
    case FastPath::DecodeSplit64:
        return configuration.kv == KvCacheStorage::Int8Group64 && configuration.query_heads == 24;
    case FastPath::Q8SlicedK:
    case FastPath::GdnConvFused:
    case FastPath::QsaPrepareFused: return false; // Qwen3.8-Flash-Next kernels only
    case FastPath::PromptPv16:
    case FastPath::PromptInt8Scores: return false; // Inkling 2's and Muse Glimmer 1.5's prompt attention only
    // The resident 16-head MoE with Q8 mixer projections (the Qwen3.6-35B-A3B groupwise recipe): its prompt calls' output
    // projections (q8-dual-int8) and input projections (q8-dual-int8-input) on int8 tensor cores; qualified in kQualified.
    case FastPath::Q8DualInt8:
    // Not on the reproducible route (options.fast_paths off): its prompt projections keep their exact arithmetic.
    case FastPath::Q8DualInt8Input: return options.fast_paths && q8_dual_int8_geometry(configuration);
    case FastPath::Bf16PromptMma:
    case FastPath::Mxfp4Bf16Prompt: return false; // Mistral 5 only
    case FastPath::ExpertFp8Pair: return false;    // Qwen4-35B-A3B FP8's block-FP8 experts only
    // It is --draft-tokens auto's policy, and runs only where speculation is adaptive
    // (adaptive-speculation selected), see ExecutionSchedule::adaptive_mtp. A fixed --draft-tokens N
    // drafts N.
    case FastPath::AdaptiveMtp:
        return options.speculative.backend == SpeculativeBackend::Mtp && options.speculative.draft_tokens_auto;
    // The same for the block drafters: --draft-tokens auto's DFlash and DFlash2 policy, acting only
    // where speculation is adaptive (ExecutionSchedule::adaptive_dflash).
    case FastPath::AdaptiveDFlash:
        return is_masked_draft_backend(options.speculative.backend) && options.speculative.draft_tokens_auto;
    // Causal scoring has no idle steps (each window's chunks are the caller's); the path is a no-op
    // there, which lets the gate name it while its fast run prefills at --fast-chunk.
    case FastPath::IdleWidePrefill: return true;
    // The FP8 sites of the Qwen3.8-27B recipes already permit single-term A8 at prefill widths.
    case FastPath::Fp8A8Pair:
    case FastPath::Fp8A8PairBlock32: return false;
    // The W4A8 gate/up kernel runs only on groupwise Q4 weights (the text MLP's linear_swiglu).
    case FastPath::Q4W4A8: return configuration.gate_up == GateUpFormat::GroupwiseQ4;
    // The offloaded experts' wide calls (Qwen3.5-122B-A10B: every offloaded bank is NVFP4 W4A16, its
    // shared expert one more job of the call). Two terms are registered on the 122B (kQualified); three
    // run only as a --fast-path candidate.
    case FastPath::ExpertA4Residual:
    case FastPath::ExpertA4Residual3: return configuration.offloaded_experts;
    // The narrow form is Flash-Next's geometry only (its CPU engine and narrow A4 kernels); three x terms with two h
    // terms are Qwen4-35B-A3B's opt-in.
    case FastPath::ExpertA4ResidualDecode:
    case FastPath::ExpertA4Residual3H2:
    case FastPath::PromptA4Residual: return false; // Muse Glimmer 1.5's
    // Qwen3.8-Flash-Next's two-row DFlash2 rounds; Qwen3.5's several-row DFlash2 rounds are
    // adaptive-speculation's.
    case FastPath::DFlash2Pairs:
    case FastPath::DFlash2Rows:  // Qwen4-35B-A3B's several-row DFlash2 rounds
    case FastPath::MtpRows: return false; // the qwen4 family's several-row MTP rounds
    // Prompts admitted together prefill their last passes in one call (KJ-02): text prompts of resident models
    // without MTP, two or more lanes. A looping loop adapter (--loop-adapter, two or more passes; 0 is the default
    // 3) is not: the group's call runs the stored layers' order, not a depth's visits with their entry and mixers.
    case FastPath::PrefillGroups:
        return options.max_concurrency > 1 && !configuration.offloaded_experts &&
               options.speculative.backend != SpeculativeBackend::Mtp &&
               (options.loop_adapter_path.empty() || options.loop_passes == 1);
    // MTP rounds with resident experts and no n-gram copies (its sparse proposal rides the MTP
    // drafts' window; --ngram-draft-tokens auto keeps copies off beside MTP). A candidate only: timed
    // 2026-11-03 (sampled MTP auto, -p 512 -n 1024, top-k 20 top-p 0.95, BF16 KV, 4 ABBA blocks; its
    // distribution check and the invariance test pass) the 35B-A3B was slower on every workload (T 0.7
    // 0.953x and 0.967x, T 1.0 0.869x: +0.94 ms a round) and the NVFP4 27B mixed (0.744x, 1.117x,
    // 1.017x at the same round time): the default route's rejection test accepts a draw from the
    // head's top four less often than the argmax where the target is peaked.
    case FastPath::SampledMtpDrafts:
        return options.speculative.backend == SpeculativeBackend::Mtp && !configuration.offloaded_experts &&
               options.speculative.ngram_draft_tokens == 0;
    // Every Text GDN layer normalizes Q/K, and its chunked calls serve prefill.
    case FastPath::GdnF16Accumulate: return true;
    // The groupwise recipes' Q5 output and down projections; their artifacts compute with 16-bit
    // activations (on an A16 artifact without Q5 linear_add weights the path changes nothing).
    case FastPath::Q5KSplitMma: return configuration.activations == ActivationClass::A16;
    case FastPath::GgmlBf16Prefill: return false; // Qwen3.8-Flash-Next's GGUF imports only
    // Qwen3.8-Flash-Next's FP8 and MXFP8 dense projections only (the Qwen3.8-27B FP8 sites already take
    // single-term A8 at prefill widths).
    case FastPath::F16AccumulatePrefill: return false;
    // BF16 KV prompt attention; qualified nowhere yet, so it runs only as a candidate.
    case FastPath::Bf16PromptSplit: return configuration.kv == KvCacheStorage::BFloat16;
    // The offloaded MoE layers' BF16 router (the Qwen3.5-122B-A10B: 256 experts plus the shared expert's
    // score at H 3,072); the resident MoE models route their prefill through SparseMoe's own MMA router.
    case FastPath::RouterMma: return configuration.offloaded_experts;
    case FastPath::ScreenedLmHead: return false; // Qwen3.8-Flash-Next's screened head only
    // Every Qwen3.5 artifact has GDN layers; qualified on the 27Bs with INT8 KV (kQualified).
    case FastPath::Fp16GdnState: return true;
    // Chains whose drafts carry their proposal laws: DFlash2's, and MTP's under sampled-mtp-drafts
    // (without it MTP drafts argmax chains, which the block rule cannot improve and the greedy-draft
    // verifier serves). Qualified nowhere yet, so it runs only as a candidate.
    case FastPath::BlockVerification:
        return options.speculative.backend == SpeculativeBackend::DFlash2 ||
               options.speculative.backend == SpeculativeBackend::Mtp;
    // Fixed-table tree rounds whose drafter builds the tree (DFlash2, DFlash): automatic widths
    // derive a narrower width's tokens from the wider tree's walk, which UniVer's decision does not
    // share, and MTP's chain is drawn before its siblings. Qualified nowhere yet: a candidate only.
    case FastPath::UniverTrees:
        return (options.speculative.backend == SpeculativeBackend::DFlash2 ||
                options.speculative.backend == SpeculativeBackend::DFlash) &&
               !options.speculative.draft_tree_auto &&
               std::any_of(options.speculative.draft_tree_nodes.begin(),
                           options.speculative.draft_tree_nodes.end(), [](std::uint32_t n) { return n != 0; });
    // Every engine with tree rounds, fixed or automatic: only their GDN records change. Qualified on the
    // NVFP4 27B and the 35B-A3B (kQualified).
    case FastPath::GdnTreeClosedForm:
        return options.speculative.draft_tree_auto ||
               std::any_of(options.speculative.draft_tree_nodes.begin(),
                           options.speculative.draft_tree_nodes.end(), [](std::uint32_t n) { return n != 0; });
    // MTP rounds: sampled drafts verified by equality with the target's Gumbel-max draw, drawn under the same
    // keys. Not DFlash2 or DFlash: on the NVFP4 27B equality accepted fewer DFlash2 drafts a round than
    // rejection sampling at the same round time (-3.6 %), and the configuration key does not name the drafter.
    case FastPath::GumbelSampling: return options.speculative.backend == SpeculativeBackend::Mtp;
    }
    return false;
}

bool fast_path_qualified(FastPath path, const FastPathConfiguration& configuration) {
    return std::any_of(kQualified.begin(), kQualified.end(), [&](const Qualification& entry) {
        return entry.path == path && entry.configuration == configuration;
    });
}

SpeculativeBackend auto_speculative_backend(bool offloaded_experts, const BundledDrafters& drafters) noexcept {
    // Offloaded experts (Qwen3.5-122B-A10B, Ornith-1.5-122B, which bundle MTP and DFlash2): MTP's two gated
    // drafts were 14 % faster than plain decode at one request (auto_fixed_draft_tokens), while DFlash2's auto
    // decodes plain there (auto_drafts_nothing), so its drafter is not worth binding.
    if (offloaded_experts) { return drafters.mtp ? SpeculativeBackend::Mtp : SpeculativeBackend::None; }
    // Resident: DFlash2 where bundled (the Qwen3.8-27Bs: groupwise at one request DFlash2's 7 drafts 54 % faster
    // than MTP's 3 on code and 40 % on docs; NVFP4 DFlash2 7 ahead of MTP 3 in every category of
    // docs/performance/qwen3.8-27b.md but Story, level there; re-timed 2026-11-19 on the NVFP4-QAD conversion:
    // MTP's five drafts, fixed or adaptive, 25-30 % behind DFlash2 auto on chat and code, model-quality.md 6.7),
    // then MTP (the Qwen3.6-35B-A3B: MTP auto 8-28 %
    // faster than DFlash auto with several requests and on sampled docs, model-quality.md 6.7; the Qwen3.6-27Bs
    // bundle MTP alone), then DFlash.
    if (drafters.dflash2) { return SpeculativeBackend::DFlash2; }
    if (drafters.mtp) { return SpeculativeBackend::Mtp; }
    if (drafters.dflash) { return SpeculativeBackend::DFlash; }
    return SpeculativeBackend::None;
}

bool auto_drafts_nothing(bool offloaded_experts, SpeculativeBackend backend) noexcept {
    // Qwen3.5-122B-A10B (the Qwen3.5 artifact with offloaded experts): each verify column brings its
    // own expert misses, about 10 ms a column against 13.8 ms a plain token (2026-10-22, one request,
    // bf16 KV, warm cache, 256 tokens of one prompt): DFlash2 1/2/4/7/15 65.8/61.3/57.1/35.2/19.2 tok/s
    // against plain 72.5 with the drafter loaded; without one the expert cache also keeps the drafter's
    // VRAM. MTP's confidence gate verifies only the drafts worth their misses, and its drafts beat plain
    // decode (auto_fixed_draft_tokens). DFlash2's adaptive-dflash (forced; 2026-10-25, Ornith-1.5-122B, INT8
    // KV) was 13.5 % faster than plain decode at one request (geometric mean of eight bench-corpus pairs)
    // but 15.6 % slower at two (sampled docs, decode tok/s; batched rounds plain at one draft 18.3 %), so it
    // decodes without its drafter.
    return offloaded_experts && backend != SpeculativeBackend::Mtp;
}

std::uint32_t auto_fixed_draft_tokens(const FastPathConfiguration& configuration,
                                      SpeculativeBackend backend) noexcept {
    // Offloaded experts (Qwen3.5-122B-A10B, Ornith-1.5-122B): MTP drafts two behind its confidence gate,
    // 2026-10-25 (RTX 5090, INT8 KV, one request, 256 tokens of three bench-corpus prompts, ABBA, greedy
    // and temperature 1.0): against plain decode two gated drafts were a geometric mean 14.0 % faster over
    // eight pairs (greedy +11 % to +26 %, sampled -1.1 % to +25 %), one draft 8.7 %, adaptive-mtp at a
    // ceiling of 2 tied (13.9 %; greedy worst +1.2 %) and of 3 13.3 %; with two requests on sampled docs two
    // gated drafts were about 6 % slower than plain decode (each row's verify columns bring their own
    // misses; skipping the drafter in batched rounds would need a round kind of its own). DFlash2 decodes
    // without its drafter
    // (auto_drafts_nothing); a fixed length is reached only with a forced policy: one draft, its fastest.
    if (configuration.offloaded_experts) { return backend == SpeculativeBackend::Mtp ? 2 : 1; }
    // The block drafters' fastest single fixed lengths overall (code and sampled docs; 2026-10-20 at
    // one request, the NVFP4 27B 2026-10-21/22 also at two and four): the 27B's DFlash2 7 (15 is
    // 12.4 % faster than 7 on code at one request but 1-19 % slower batched, a geometric mean 6.1 %
    // behind), the 35B-A3B's DFlash 3.
    // DSpine takes DFlash2's: its rounds verify the same chains. Its own batch lengths and width costs were measured
    // 2026-11-26 and none beat DFlash2's (docs/maintainer/dspine.md, Verification and rounds).
    if (is_masked_draft_backend(backend)) {
        return configuration.query_heads == 24 ? 7 : 3;
    }
    // 2026-10-18 sweeps (INT8 KV; tg512 at concurrency 1, 2 and 4 and sampled text, model-quality.md
    // 6.7): the NVFP4 27B is fastest overall at 5, the groupwise 27B and the 35B-A3B at 3. The KV
    // format changes the round cost only slightly, so every format takes these. The groupwise 27B's
    // adaptive-mtp, re-timed 2026-10-25 on code and docs at one, two and four requests, won on code
    // (+10 % at one request) and lost on docs and at four requests (-1.5 %, -4.8 %): it keeps 3.
    // The NVFP4 27B under --a16-activations and --a8-activations too (2026-11-19, the NVFP4-QAD conversion, one
    // request, INT8 KV): five drafts +37 % and +35 % against three.
    if (nvfp4_27b(configuration)) { return 5; }
    return 3;
}

std::uint32_t dflash_auto_ceiling(const FastPathConfiguration& configuration, SpeculativeBackend backend) noexcept {
    (void)backend;
    return configuration.query_heads == 24 ? 15U : 7U;
}

detail::DFlashWidthCosts dflash_width_costs(const FastPathConfiguration& configuration,
                                    SpeculativeBackend backend) noexcept {
    (void)backend;
    // Measured 2026-10-20 (RTX 5090, INT8 KV, one request; fixed lengths 3, 7 and 15 against plain
    // decoding, then the policy's cost tried around the fit on code and sampled docs): the NVFP4
    // 27B verifies a draft at about 0.01 of a plain round (0.02 chose best), the 35B-A3B's experts
    // make a draft 0.13-0.15. The groupwise 27B's (nearly free to 7 drafts and 0.05 past them after
    // a block proposal of 0.69) serve a forced --fast-path adaptive-dflash only: it is not
    // registered there.
    if (nvfp4_27b(configuration)) {
        return {.proposal = 0.18, .per_draft = 0.02, .per_draft_wide = 0.02};
    }
    if (configuration.query_heads == 24) { return {.proposal = 0.69, .per_draft = 0.003, .per_draft_wide = 0.05}; }
    // Offloaded experts (Qwen3.5-122B-A10B; 2026-10-22, one request, bf16 KV): a verified draft
    // brings its own expert misses, ~10 ms against a 13.8 ms plain round (0.72), and DFlash2's block
    // proposal ~0.12 (its one-draft rounds at 25.4 ms). Not registered there: these serve a forced
    // adaptive-dflash (the A/B of design §12.2).
    if (configuration.offloaded_experts) { return {.proposal = 0.12, .per_draft = 0.72, .per_draft_wide = 0.72}; }
    return {.proposal = 0.2, .per_draft = 0.15, .per_draft_wide = 0.15};
}

std::uint32_t dflash_batch_drafts(const FastPathConfiguration& configuration, SpeculativeBackend backend) noexcept {
    (void)backend;
    // Measured 2026-10-21/22 (RTX 5090, INT8 KV, two and four requests, code and sampled docs): the
    // NVFP4 27B's split rounds (a 15-draft proposal, a host wait, then the chosen width) ran 1-8 %
    // slower than fixed 7-draft rounds whatever widths they chose, the proposal and the wait costing
    // 0.5-0.9 ms a batched round, so its batched rounds run plain at 7 (re-timed 2026-11-19 on the NVFP4-QAD
    // conversion: fixed 5 and 9 everywhere lost two-request code by 8 %). The 35B-A3B's chosen batch
    // widths ran -1.2 to +11.2 % against plain rounds of 3 (+3.8 % geometric mean) and 3-36 % ahead
    // of plain rounds of 5, so it keeps them.
    if (nvfp4_27b(configuration)) { return 7; }
    return 0;
}

NgramSettings auto_ngram_settings(const FastPathConfiguration& configuration, SpeculativeBackend backend,
                                  bool adaptive_drafts) noexcept {
    // Measured 2026-10-22 (RTX 5090, INT8 KV; 24 repository files rewritten with one identifier
    // renamed, 512 greedy tokens each, against code and sampled docs): beside the NVFP4 27B's
    // adaptive DFlash2 rounds, copies of up to 63 drafts lifted one request from 612 to 1,304 tok/s
    // (31 drafts: 1,088), within the spread on code and docs; with two requests 63 and 31 copied
    // alike (1,405 and 1,396 against 776) but 63-draft copy rounds cost the batch's other rows 6.3 %
    // on code (31: 1.6 %), so batched copies stop at 31. Minimum matches 8 and 16 moved the copy
    // workload +4.1 % and -3.5 % with the opposite effect on code's wrong copies, so it stays 12.
    // The 35B-A3B's DFlash copies did not pay (15 drafts +0.5 %, 31 drafts -4.1 %).
    // Re-timed 2026-11-19 (the NVIDIA NVFP4-QAD bit-exact artifact, ABBA): batched copies of 63 now copy 8.6 %
    // faster than 31 but cost code 1.1 % and sampled docs 1-5 % at two requests (the NVIDIA NVFP4 artifact +6.6,
    // -1.6, -1.8 %; a copy rewrite beside a code slice -0.6 %), within the run-to-run spread over the workloads:
    // the owner kept 31 (model-quality.md 6.7, adaptive-dflash).
    // The 4-bit class only: the copy windows were not timed under --a16-activations or --a8-activations.
    // DSpine takes DFlash2's copies (its rounds verify copies on the same sparse frame; a one-row copy round runs
    // no drafter); not swept beside DSpine on its own.
    if (nvfp4_27b(configuration) && configuration.activations == ActivationClass::A4 &&
        is_sparse_draft_backend(backend) && adaptive_drafts) {
        return {.window = 63, .batch_window = 31, .min_match = 12};
    }
    return {};
}

bool FastPathSelection::selected(FastPath path) const noexcept {
    return std::find(paths.begin(), paths.end(), path) != paths.end();
}

bool FastPathSelection::request_invariant() const noexcept {
    return std::none_of(paths.begin(), paths.end(), couples_requests);
}

FastPathSelection select_fast_paths(const Model& model, const EngineOptions& options) {
    return select_fast_paths(fast_path_configuration(model, options), options);
}

FastPathSelection select_fast_paths(const FastPathConfiguration& configuration, const EngineOptions& options) {
    FastPathSelection out{.configuration = configuration, .paths = {}};
    for (const FastPath path : options.fast_path_candidates) {
        if (!fast_path_applies(path, out.configuration, options)) {
            throw std::invalid_argument(std::string("fast path ") + fast_path_name(path) +
                                        " does not apply to " + describe(out.configuration));
        }
    }
    for (const FastPath path : kFastPaths) {
        const bool candidate = std::find(options.fast_path_candidates.begin(),
                                         options.fast_path_candidates.end(),
                                         path) != options.fast_path_candidates.end();
        const bool qualified = options.fast_paths &&
                               fast_path_applies(path, out.configuration, options) &&
                               fast_path_qualified(path, out.configuration);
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

A8Routes a8_activation_routes(const FastPathConfiguration& configuration) noexcept {
    // One line per route (design §19.3.31); a route measured slower than the one it replaces is withdrawn on its line.
    // The NVFP4 27B artifacts' projections take 8-bit activations at every width through their Uses instead
    // (LinearPolicy::A8Only, LoadOptions::a8_dense: the Engine decides it from the directory), a precision option
    // whatever its speed.
    A8Routes out;
    // Decode: Ornith-1.5-122B's W4A8 expert kernels 630 against 906 ms, its CPU team 47,490 against 15,831 columns/s.
    out.experts = configuration.offloaded_experts;
    // Prefill: the experts' wide calls on the 8-bit tiles (beside their narrow route); not yet measured end to end.
    out.experts_prefill = out.experts;
    // Prefill: the groupwise Qwen3.8-27B, INT8 KV, pp4096 +11.7 %, pp16384 +11.5 % (q4-w4a8, 2026-10-15).
    out.q4_gate_up = configuration.gate_up == GateUpFormat::GroupwiseQ4;
    return out;
}

std::string A8Routes::describe() const {
    std::string prefill = experts_prefill ? "the routed experts (calls of more than 128 columns)" : "";
    if (q4_gate_up) {
        prefill += std::string(prefill.empty() ? "" : ", ") + "the MLP gate/up (int8 per token, calls of 256 or more columns)";
    }
    return std::string("decode and verification: ") +
           (experts ? "the routed experts (calls of up to 128 columns) with their CPU-served misses" : "none") +
           "; prefill: " + (prefill.empty() ? std::string("none") : prefill);
}


PromptDenseRoutes prompt_dense_routes(const FastPathSelection& selection) noexcept {
    PromptDenseRoutes routes;
    if (selection.selected(FastPath::Q8DualInt8)) { routes.output = ops::LinearRoutes::Q8DualInt8; }
    if (selection.selected(FastPath::Q8DualInt8Input)) { routes.input = ops::LinearRoutes::Q8DualInt8; }
    return routes;
}

std::string prompt_dense_signature(const FastPathSelection& selection) {
    const PromptDenseRoutes routes = prompt_dense_routes(selection);
    // The exact route adds no term: a state saved before this term existed was computed by it, so it still restores.
    if (!routes.any()) { return {}; }
    return std::string(";prompt_dense=q8dual:") +
           (routes.output != ops::LinearRoutes::Exact && routes.input != ops::LinearRoutes::Exact ? "out+in"
            : routes.output != ops::LinearRoutes::Exact                                           ? "out"
                                                                                                  : "in");
}

} // namespace infernix::models::qwen3_5
