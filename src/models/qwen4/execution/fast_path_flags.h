#pragma once

#include "infernix/ops/gated_delta_net.h"
#include "infernix/ops/linear.h"

namespace infernix::models::qwen4::execution {

// The fast paths the Forward runs (models/qwen4/program/fast_paths.h selects them): each field
// is false or Exact on the reproducible route (--reproducible).
struct ForwardFastPaths {
    // Not a fast path with a name, the 16-bit experts' prompt class on the default route (qwen4_35b_a3b-design.md §9.4):
    // a Program whose routed experts stay resident (no CPU-served or fetched miss) runs a prefill call's
    // NVFP4 W4A16 experts at a geometry the BF16 prompt route is built for (ops::offloaded_moe::b16_shape) on that
    // route (ops::offloaded_moe::WideA16::kBf16), every job of the call, unless expert_a4_terms or a8_experts_wide take
    // the call. Decode and verification keep the exact route. The Engine sets it (resident banks, the default route):
    // an offloaded bank's prompts take the exact limbs, and the reproducible route must not depend on the placement.
    bool expert_b16_prompt = false;
    // Likewise without a name, the same class in decode and verification: a Program of resident NVFP4 W4A16 banks at Qwen4-35B-A3B's
    // geometry computes their experts on BF16 tensor cores (ops::offloaded_moe::NarrowA16::kBf16) instead of in exact integers, in the
    // calls whose jobs hold at most eight columns (up to 32 columns, moe_split_columns; wider ones stay exact). A column's bits do not
    // depend on the call's width up to there. The reproducible route keeps the exact sums, which its prompt and replay calls give too.
    bool expert_b16_decode = false;
    // The dense projections' fast-route flags of every call: q8-sliced-k (GDN q/k/v/z, GDN and QSA output),
    // fp8-a8-pair or fp8-a8-pair-block32 (recipe C's FP8 rows) and --a8-activations' GgmlA8 (a GGUF import's
    // calls of 1-31 columns). Each flag reaches only the problems that register it.
    ops::LinearRoutes dense_routes = ops::LinearRoutes::Exact;
    // The flags prefill calls add (Forward::dense_routes; never a decode or verification round, whatever its
    // width): ggml-bf16-prefill (GGUF imports), f16-accumulate-prefill (FP8 and MXFP8) and --a8-activations'
    // prefill routes (A8Routes::apply in program/fast_paths.h).
    ops::LinearRoutes prefill_routes = ops::LinearRoutes::Exact;
    // gdn-conv-fused: the GDN projection and its causal convolution in one kernel (FP32 current token).
    bool gdn_conv_fused = false;
    // qsa-prepare-fused: one QSA prepare kernel (norms, rotations, K/V and index-key appends).
    bool qsa_prepare_fused = false;
    // expert-a4-residual (2) or expert-a4-residual-3 (3): W4A16 experts' wide calls take the A4
    // residual route of that many NVFP4 terms per x row (ops::offloaded_moe::WideA16::kA4Residual,
    // kA4Residual3, design §19.3.23); 0 keeps them exact. No effect on W4A4 experts.
    int expert_a4_terms = 0;
    // The A4 residual route's terms per h row: expert_a4_terms, but 2 under expert-a4-residual-3h2 (three x terms,
    // ops::offloaded_moe::WideA16::kA4Residual3H2). Set with expert_a4_terms.
    int expert_a4_h_terms = 0;
    // expert-a4-residual-decode: W4A16 experts' narrow calls (at most eight columns per expert), on the
    // GPU and in the CPU expert engine, take two NVFP4 terms per x and h row with exact sums
    // (ops::offloaded_moe::NarrowA16::kA4Residual); false keeps them exact. No effect on W4A4 experts.
    bool expert_a4_narrow = false;
    // expert-fp8-pair: block-FP8 experts' prompt calls (eager chunks) run their jobs of more than eight columns on
    // MXFP8 tensor-core tiles with two terms per activation (ops::offloaded_moe::WideA16::kFp8Pair), unless
    // fp8_a8_experts_wide takes them; their narrow jobs and CPU-served misses stay exact. Decode and verification keep
    // the exact route.
    bool expert_fp8_pair = false;
    // expert-fp8-pair-2h1, set with it: one term for h (ops::offloaded_moe::WideA16::kFp8Pair2H1).
    bool expert_fp8_2h1 = false;
    // expert-fp8-decode: decode and verification calls of at most 16 columns run Qwen4-35B-A3B's block-FP8 experts on BF16 tensor cores
    // (ops::offloaded_moe::NarrowA16::kBf16, narrow_b16_fp8.cuh); the CPU-served misses stay exact, so an entry's rounding depends on where
    // its expert lies. With every expert in RAM such calls stage no miss (ops::MoeExpertSource::misses_in_place): the CPU service computes them,
    // and the GPU reads over the link what that has no room for; those of at most eight columns make their route, dispatch and CPU plan in the
    // router's kernel (ops::moe_front).
    bool expert_fp8_decode = false;
    // gdn-f16-accumulate: the chunked GDN calls' arithmetic.
    ops::GdnChunkArithmetic gdn_arithmetic = ops::GdnChunkArithmetic::Compensated;
    // router-mma: prefill calls of at least kRouterMmaMinColumns take the tensor-core router.
    bool router_mma = false;
    // --a8-activations (LOSSY, opt-in; not a qualified fast path; A8Routes in program/fast_paths.h): the routed
    // experts' calls of at most 128 columns take the 8-bit activation expert kernels and CPU route: GGUF banks
    // (ops::MoeGgmlBank::a8), NVFP4 W4A16 banks (ops::offloaded_moe::NarrowA16::kA8, unless
    // expert-a4-residual-decode). The flag's dense routes ride dense_routes and prefill_routes.
    bool a8_experts = false;
    // --a8-activations' prefill route of the same banks (with a8_experts): their calls of more than 128 columns
    // stay on 8-bit activations (ops::offloaded_moe::WideA16::kA8), in place of expert-a4-residual's A4 terms,
    // ggml-bf16-prefill's BF16 tiles or the exact route.
    bool a8_experts_wide = false;
    // --a8-activations' route of block-FP8 banks (Qwen4-35B-A3B FP8): in prompt calls, the jobs of more than eight
    // columns on MXFP8 tensor-core tiles with one term per activation (ops::offloaded_moe::WideA16::kA8), in place
    // of expert-fp8-pair's two; the narrow jobs and CPU-served misses stay exact.
    bool fp8_a8_experts_wide = false;
    // --a8-activations' hyper-connection prefill route (A8Routes::hc_prefill): Qwen4-35B-A3B's Q8 mixers' down GEMM in
    // prefill calls takes one int8 code per 32 activation values (ops::LinearRoutes::Q8Int8 to hyper_connection_mix).
    bool a8_hc_prefill = false;
    // --a8-activations' QSA parent route (A8Routes::qsa_parent_q8): decode and verification calls read each attention
    // block's BF16 parent through its Q8 copy (AttentionParameters::q8_projection), on 16-bit activations.
    bool qsa_parent_q8 = false;
    // a8_experts and a8_experts_wide in prompt calls (eager chunks) alone: NVIDIA's W4A4 banks run as 16-bit banks
    // under --a8-activations, whose decode and verification calls keep the exact 16-bit route (owner, 2026-12-05).
    bool a8_experts_prompts_only = false;
};

// The flags of a prompt-form call over a reply's own tokens (ForwardBatch::reply_tokens): `fast` without what computes prompts below the 16-bit class
// that decoding keeps. Its experts take 16-bit activations (expert_b16_prompt, else the exact route), its Q8 projections two int8 limbs (q8-dual-int8) and
// its mixers 16-bit operands, also where prompts run --a8-activations' routes, Dense8's default. (An artifact whose banks are 8- or 4-bit in decoding
// has no such call.)
[[nodiscard]] constexpr ForwardFastPaths reply_class(ForwardFastPaths fast) noexcept {
    fast.expert_a4_terms   = 0;
    fast.expert_a4_h_terms = 0;
    fast.prefill_routes    = static_cast<ops::LinearRoutes>(static_cast<std::uint16_t>(fast.prefill_routes) &
                                                            ~static_cast<std::uint16_t>(ops::LinearRoutes::Q8Int8));
    fast.a8_hc_prefill     = false;
    return fast;
}

// router-mma's narrowest call: prefill chunks and walk calls, never decode or verification rounds.
inline constexpr std::int32_t kRouterMmaMinColumns = 256;

} // namespace infernix::models::qwen4::execution
