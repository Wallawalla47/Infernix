#pragma once

#include "infernix/kv_format.h"

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace infernix {

using TokenId = std::int32_t;

inline constexpr std::uint32_t kMaximumConcurrency               = 8;
inline constexpr std::size_t kMaximumExplicitPromptCacheMarkers  = 4;
// Aggregate encoded image/video payload retained by one prompt, independent of item count.
inline constexpr std::size_t kMaximumPromptMediaBytes = 256ULL << 20;
inline constexpr std::size_t kDefaultMediaCacheBytes  = 1ULL << 30;
inline constexpr std::size_t kDefaultMediaLiveBytes   = 2ULL << 30;
// Physical Host memory Infernix leaves free for the OS and other programs after its weights, experts,
// n-gram table and caches, when --ram-free-mib is not given: 4 GiB since 2026-11-13 (the owner's choice, once the RAM
// plans counted the CUDA kernel images, 4.5 GiB they had missed, so that the 8 GiB reserve of before actually stayed
// free); 8 GiB from 2026-10-26 (with 2 GiB a desktop paged once Qwen3.8-Flash-Next's experts and n-gram table took the
// rest, which the missed images made 2.4-3.8 GiB less than planned).
inline constexpr std::uint64_t kDefaultRamFreeBytes = 4ULL << 30;
// Prompt-attention split workspace when --prefill-split-workspace-mib is not given.
inline constexpr std::uint32_t kDefaultPrefillSplitWorkspaceMiB = 256;
inline constexpr std::uint32_t kMaximumPrefillSplitWorkspaceMiB = 16384;
// Pinned Host slab pool of a Qwen3.5 Program planned without the Engine and without a size (tests and
// tools that build a Program directly). The Engine always resolves the size (ContextCacheOptions).
inline constexpr std::size_t kDefaultHybridHostCacheBytes = 8ULL << 30;
// How long the prefix cache holds a conversation's state after a reply ending in a tool call,
// when --cache-tool-hold-secs is not given (Qwen3.5): longer than most tools take to run.
inline constexpr std::chrono::milliseconds kDefaultToolCallHold{30'000};
// How long the Engine must have been idle before it prefills a finished turn's history for the
// conversation's next request, when --cache-next-turn-ms is not given (TensorFold's measured
// quiet period: a request sent the moment a reply ended was not delayed).
inline constexpr std::chrono::milliseconds kDefaultNextTurnPrefillQuiet{150};

// The vocabulary head's logits (EngineOptions::logits_dtype), which the sampler, greedy argmax, draft
// acceptance, constraints and scoring read.
enum class LogitsDtype : std::uint8_t {
    // The head's sums without a final rounding (the default).
    FP32,
    // Each logit rounded once to BF16, the dtype Hugging Face Transformers returns them in: near-equal
    // logits become exact ties, which selection breaks by token id. For comparisons.
    BF16,
};
// A fast path: a route whose arithmetic differs from the default route's, run only under
// EngineOptions::fast_paths and only for the configurations it is qualified for
// (docs/maintainer/model-quality.md section 6.7 lists each with its evidence).
enum class FastPath : std::uint8_t {
    // Prompt attention runs P*V in 8 bits where the KV format's prompt kernel has that form: the
    // fast INT8 kernel rounds each probability times its key's V group scale to a u8 code per
    // 64-key tile; the fast NVFP4 kernel (over more than 768 visible keys) and K8V4's tiled kernel
    // round probabilities and decoded V to E4M3; the K4V2 prompt kernel uses its integer
    // form over the tile's INT8 V rows. The default route runs FP16 P*V. Muse Glimmer 1.5's kernel over INT8 KV is as the fast INT8 one.
    PromptPv8,
    // INT8 KV with 24 query heads: single-column decode rows split their keys from 64 rather than
    // 128 (a different softmax merge order).
    DecodeSplit64,
    // Qwen3.8-Flash-Next with Q8 dense weights: the GDN q/k/v/z [16384,2560] and the GDN and QSA
    // output [2560,6144] projections run NInfer's GEMV, sliced-K and grouped sliced-K routes
    // (ops::LinearRoutes::Q8SlicedK), which accumulate in a different order, so a column's bits depend on
    // how many columns share the call: it couples a request's decode to the other requests of its
    // round (LoadSummary::request_invariant is false with it).
    Q8SlicedK,
    // Qwen3.8-Flash-Next with Q8 dense weights: the GDN projection feeds its causal convolution the
    // current token's FP32 q/k/v instead of their BF16 rounding (one fused kernel; the convolution
    // history stays the BF16 state).
    GdnConvFused,
    // Qwen3.8-Flash-Next: one kernel per QSA layer normalizes and rotates Q, K and the index query,
    // appends K/V and the index keys, keeping FP32 between those steps instead of BF16.
    QsaPrepareFused,
    // FP8 weights whose permission is 16-bit activations: prefill-width projections carry the
    // activation as two E4M3 terms on the 8-bit Tensor Core path (ops::LinearRoutes::Fp8A8Pair).
    Fp8A8Pair,
    // The same projections and widths as fp8-a8-pair, with each term's power-of-two scale per 32
    // values of K instead of per column, applied by the block-scaled MMA
    // (ops::LinearRoutes::Fp8A8PairBlock32): every value within 2^14 of its block's maximum is carried
    // exactly. It takes precedence where both are selected. It also serves MXFP8 dense weights (NVIDIA
    // FP4-Local), whose group scales are the MMA's weight scales.
    Fp8A8PairBlock32,
    // Groupwise Q4 gate/up weights: prefill-width projections quantize activations to int8 per token
    // and fold each group's weight scale into its accumulator (ops::LinearRoutes::Q4W4A8).
    Q4W4A8,
    // Qwen3.8-Flash-Next MTP, and Qwen3.5 MTP with resident experts and no n-gram copies: a sampled
    // request's drafts are drawn from the draft head's four most probable tokens under the request's
    // sampler and verified by speculative rejection sampling against that proposal
    // (ops::speculative_sample_sparse_drafts), and its rounds verify every draft (no --spec-min-p
    // cut). The output distribution stays the sampler's; a seeded sampled request's text changes,
    // greedy requests are unchanged. Without it the drafts are the head's argmax (one-hot proposals).
    // Qualified on Flash-Next only. A candidate on Qwen3.5 and Mistral 5 (without a
    // draft confidence cut, including full-vocabulary target sampling on Nano).
    SampledMtpDrafts,
    // Chunked Gated DeltaNet calls (prefill and other calls of 16 or more tokens) store the
    // normalized Q/K in FP16 and run the state products with FP16 operands, accumulating each pair
    // of k16 products in FP16 before the FP32 carry (ops::GdnChunkArithmetic::Fp16Accumulate).
    // Without it they keep BF16/TF32 operands with FP32 accumulators.
    GdnF16Accumulate,
    // Groupwise Q5 output and MLP down projections (linear_add [5120,6144] and [5120,17408]):
    // decode and verification calls run eight K warps with the pairwise reduction (NInfer's K-split
    // residual kernel, ops::LinearRoutes::Q5KSplit) instead of the exact route's four, a different
    // FP32 summation order. The column-invariant route stays column-invariant (one reduction at every
    // width). Without it they keep the exact route's tiles.
    Q5KSplitMma,
    // The paths below couple a request's arithmetic to the other requests of the Engine. Without
    // them a request's outputs depend only on the request, the artifact, the options and the build
    // (LoadSummary::request_invariant); they apply where the exact route is request-invariant.
    //
    // Decode and verify projections choose their route by the round's column count (single-column
    // GEMVs, small-T SIMT, MMA tiles), all at 16-bit activations, and the GDN input projection
    // rounds to BF16 at more than one row. Without it every width runs one column-invariant
    // 16-bit-activation route per projection.
    BatchedDecode,
    // With batched-decode, wide decode and verify rounds of FP8 projections take the artifact's
    // 8-bit activations (from 5 columns, or 17 in wide verification). Without it they stay at 16
    // bits.
    BatchedA8Decode,
    // With batched-decode, wide decode and verify rounds of NVFP4 projections take the artifact's
    // 4-bit activations (the MLP gate/up from 5 columns, down from 8). Without it they stay at 16 bits.
    BatchedA4Decode,
    // With batched-decode, decode and verify rounds of 5 or more columns (9 for the mixers) take the A4 residual
    // profile in the NVFP4 MLP, GDN input and mixer output projections where the artifact permits 4-bit activations: each
    // column as a sum of NVFP4 terms, each encoding what the earlier ones left
    // (ops::LinearPolicy::AllowA4Residual). batched-a4-decode takes precedence. Without either they
    // stay at 16 bits.
    BatchedA4ResidualDecode,
    // With batched-decode, wide decode and verify rounds (17+ columns) of the FP8 attention and GDN
    // input projections and gate/up take the A8 residual profile where the artifact permits 8-bit
    // activations: each token as two E4M3 terms, the second encoding what the first left
    // (ops::LinearPolicy::AllowA8Residual); output and down projections stay at 16 bits.
    // batched-a8-decode takes precedence. Without either they stay at 16 bits.
    BatchedA8ResidualDecode,
    // With batched-decode, wide decode and verify rounds take the artifact's one-term 8-bit
    // activations in a subset of the FP8 projections only: rounds of 65+ columns, the attention and
    // GDN input projections and the dense MLP gate/up of every layer (qwen3_5 kA8SubsetMinColumns,
    // execution::precision_decode_text). The others keep their route
    // (the A8 residual profile where batched-a8-residual-decode is selected, else 16 bits).
    // batched-a8-decode takes precedence. The narrower rung of batched-a8-decode, which failed its
    // decode gate (docs/maintainer/model-quality.md, 6.7).
    BatchedA8SubsetDecode,
    // Without batched-decode: decode and verify calls of a single column (one request's plain
    // decode step alone in its round) run batched-decode's single-column routes, while every wider
    // round keeps the column-invariant route. A request's step then depends on whether another
    // request shares its round. The drafters keep their column-invariant copies. Where
    // batched-decode is selected it changes nothing.
    SingleColumnDecode,
    // W4A16 experts (weight-only exports: Qwen3.8-Flash-Next's, and Qwen3.5-122B-A10B's offloaded routed and
    // shared experts): calls of more than eight columns per
    // expert (prefill, wide verification) take each x and h row as the A4 residual profile of two
    // NVFP4 terms with an FP32 row scale, on the FP4 Tensor Cores, instead of the exact integer limb
    // route. A column's result then depends on its expert's column count in the call, which other
    // requests' columns share in batched rounds. Without it W4A16 experts are exact on every route.
    ExpertA4Residual,
    // The more precise form of expert-a4-residual: three NVFP4 terms per x and h row instead of two,
    // about a quarter of the two-term activation error for roughly a quarter of its prefill gain. It
    // takes precedence where both are selected. Inkling 2 (with --a16-activations): its NVFP4 layers'
    // prompt experts take each column's BF16 x and h as three NVFP4 terms with that row's own scale
    // (request-invariant) instead of BF16 tensor-core inputs; its MXFP8 layers keep W8A16.
    ExpertA4Residual3,
    // Qwen4-35B-A3B's prompt experts between the two: expert-a4-residual-3's three NVFP4 terms per x row
    // with two per h row (the down GEMM's third term and its encode go). An opt-in candidate, registered
    // nowhere; where selected it takes the place of either.
    ExpertA4Residual3H2,
    // Qwen3.8-Flash-Next W4A16 experts: experts of at most eight columns in a call (decode and
    // verification, short prompts) take each x and h row as expert-a4-residual's two NVFP4 terms with
    // an FP32 row scale, their products summed exactly (int64) on the GPU narrow kernels and in the CPU
    // expert engine alike, instead of the exact integer limb route. A column's result then depends on
    // its expert's column count in the call (wider experts follow expert-a4-residual or stay exact).
    ExpertA4ResidualDecode,
    // Decode attention sizes each row's key partition from the round's batch. Without it a row's
    // partition depends only on its own keys.
    BatchSplitAttention,
    // Speculative rounds size their verify width and topology from all rows' proposals: DFlash2
    // tree tables and controller, the round's longest n-gram copy. Without it each round verifies
    // the configured chain at a fixed width.
    AdaptiveSpeculation,
    // With adaptive-speculation and --draft-tokens auto (draft_tokens_auto), Qwen3.8-27B / 35B MTP
    // rounds choose their draft length from the rows' learned acceptance and the round costs (one
    // common length for several rows). Without it they draft the configured length.
    AdaptiveMtp,
    // With adaptive-speculation and --draft-tokens auto, Qwen3.8-27B / 35B DFlash and DFlash2
    // all-neural rounds propose the whole block, then verify the width the drafts' calibrated
    // probabilities make fastest (one width for several rows, each row its own extent). Without it
    // they verify the configured length.
    AdaptiveDFlash,
    // Qwen3.8-Flash-Next with a DFlash2 drafter (--spec dflash2): rounds of two decoding rows
    // speculate. One proposal serves both rows and the round verifies one width for both (at most
    // two drafts per row), with --draft-tokens auto the width that maximizes both rows' expected
    // tokens from their drafts' calibrated probabilities per round time. The shared width couples
    // the rows (adaptive-speculation's mechanism for the MTP drafter). Without it two rows decode
    // plain, as three or more do.
    DFlash2Pairs,
    // Qwen4-35B-A3B with its routed experts resident and the bundled DFlash2 drafter: rounds of two to four decoding
    // rows speculate, one proposal for every row and one verify call of at most 8 columns (the narrow routes' widest
    // call), each round's draft count per row chosen from the rows' calibrated draft probabilities against the
    // measured cost of such rounds (none, a plain round, where drafting does not pay). It takes over two-row rounds
    // from dflash2-pairs. The shared width couples the rows. Without it rounds of three or more rows decode plain.
    DFlash2Rows,
    // The qwen4 family with its MTP drafter (--spec mtp): rounds of two or more decoding rows speculate within
    // dflash2-rows' row and column bounds, every row drafting one chain length chosen before drafting from the rows'
    // per-position acceptance against the measured cost of such rounds (none, a plain round, where drafting does not
    // pay); greedy rows keep their cumulative cut. It takes over two-row rounds from adaptive-speculation. The shared
    // length couples the rows. Without it rounds of three or more rows decode plain.
    MtpRows,
    // The prefix cache resumes from any tap or endpoint and splits prefill at taps and sibling
    // boundaries. Without it prefill splits and the cache publishes and resumes only on the
    // prefill chunk grid, and decode-computed endpoints are not published.
    FreeCacheResume,
    // KV pages grow with each unit and a short pool pauses residents, which replay their generated
    // tokens as prefill. Without it a request holds its whole KV extent from admission.
    Preemption,
    // Prefill steps take a wider chunk while no request is waiting to decode (the chunk boundaries,
    // and with them the prefill arithmetic, depend on load).
    IdleWidePrefill,
    // Qwen3.8-Flash-Next GGUF imports: dense projections of prefill calls of 32 or more columns run on
    // BF16 tensor cores (each code exact in BF16, x as stored, FP32 sums of each sub-block scaled by
    // d * sub; ops::LinearRoutes::GgmlBf16Wide) instead of the exact A16 integer tiles, and the GGUF
    // expert banks' MoE calls of 512 or more columns the same arithmetic, each K stage of an expert's
    // codes decoded into shared memory (offloaded_moe::wide::kGgmlStageDecodeMinColumns; an expert taking
    // at most eight of a call's columns keeps the exact narrow kernels). A prompt's arithmetic then
    // depends on where its calls start, on how the layer walk groups its chunks into MoE calls (a group's
    // total columns choose the experts' route) and on how many of a call's columns each expert takes (a
    // narrower tail call stays exact), all of which a prefix-cache resume changes: a resumed prompt reads
    // within this route's error of its cold run rather than equal to it. Without it every GGUF projection
    // and expert is exact.
    GgmlBf16Prefill,
    // Qwen3.8-Flash-Next with row-FP8 (recipe C) or MXFP8 (NVIDIA FP4-Local) dense weights: dense
    // projections of prefill calls of 256 or more columns run on FP16 Tensor Cores at twice the
    // FP32-accumulation rate (ops::LinearRoutes::F16Accumulate): each E4M3 code exact in FP16, each
    // activation column exact in FP16 under a power-of-two scale (apart from values more than 2^17 below
    // its maximum), FP16 sums over 32-value K chunks carried in FP32. Like ggml-bf16-prefill, a prompt's
    // arithmetic then depends on where its calls start (a narrower tail call stays exact). Without it
    // every FP8 and MXFP8 projection is exact.
    F16AccumulatePrefill,
    // Qwen3.5 BF16 KV: prompt-route attention (calls of more than 256 columns) splits every query
    // tile's keys into the equal shares that fill whole waves of the SMs and merges their FP32
    // partials (a different softmax merge order). Without it each query tile runs all its keys in one
    // CTA.
    Bf16PromptSplit,
    // Qwen3.8-Flash-Next: the MoE router logits of prefill calls of 256 or more columns (the routed
    // experts' rows) on BF16 Tensor Cores with FP32 accumulation (ops::projection_fp32_router_mma; capy-flash
    // e0c0a5b5), exact products summed in the tile's order. Like ggml-bf16-prefill, a prompt's routing then
    // depends on where its calls start. Without it the router runs the FP32 SIMT dot products.
    RouterMma,
    // Qwen3.8-Flash-Next artifacts with a BF16 or 8-bit LM head converted with its 2-bit screen
    // (--screen-heads): a decode or verification round of at most 16 columns whose every row is
    // greedy, without penalties, a grammar or a token constraint, scores the whole vocabulary from the screen and
    // computes only the rows within 5 logits of each column's best screen score (at most 64) with the
    // exact head's arithmetic (ops::screened_head_logits). Those rows' logits carry the exact head's
    // bits and the others the screen's scores, so a column's token is the exact head's unless the
    // screen misses its row. Other rounds run the exact head, so a request's tokens depend on the
    // rows it shares its rounds with. Without it every round runs the exact head.
    ScreenedLmHead,
    // Every GDN model: the state pool stores each request's GDN recurrent state as FP16 instead of FP32,
    // halving the state's DRAM traffic in every decode, verification and prefill call (and its pool and
    // prefix-cache images). Each call widens the stored state exactly, runs its FP32 arithmetic and
    // rounds the state it publishes once to nearest FP16 (saturating at its largest finite value), so a
    // request's state carries one rounding per call. FP16 keeps 10 mantissa bits where BF16 keeps 7
    // (DAMP, arXiv 2608.27513: Qwen3.6-35B-A3B AIME 84.58 with an FP16 state, 79.71 with BF16, 85.46
    // FP32). Calls follow the request alone on the reproducible route, so its output stays
    // request-invariant. Without it the state is FP32.
    Fp16GdnState,
    // Speculative rounds whose drafts carry their proposal laws (DFlash2, sampled-mtp-drafts): a
    // sampled row's chain is accepted by block verification (Sun et al., arXiv 2403.10444;
    // ops::speculative_accept_sparse_drafts) instead of token by token. Its output distribution is the
    // target's either way and its expected accepted length is at least the token rule's, but a
    // seeded request draws other text. Greedy rows, tree rows and the reproducible route's Gumbel
    // rows are unchanged; a row's acceptance reads only that row.
    BlockVerification,
    // Tree rounds of a fixed --draft-tree-nodes table whose drafter builds its own trees (DFlash2,
    // DFlash): sampled rows' trees take each node's top ranks and at most one draw from the rest of
    // its law, and are verified by UniVer (Weng, Hu, Yairi, arXiv 2605.04543) instead of recursive
    // rejection without replacement. The output distribution is the target's either way; the drawn
    // text differs. Greedy rows, chain rows and automatic widths are unchanged.
    UniverTrees,
    // Tree rounds (any drafter, fixed or automatic widths): each GDN layer's verification record
    // computes every tree column in closed form from the row's initial state and its ancestors'
    // deltas, one solve level per depth (ops::GdnTreeRecordRoute::ClosedForm; TreeWY, arXiv
    // 2608.20961), instead of walking the tree column by column. FP32 in another order: outputs
    // within rounding of the walk, not bit-identical; records unchanged.
    GdnTreeClosedForm,
    // Qwen3.5 with speculation: positive-temperature requests draw by Gumbel-max (ops::SamplingConfig::gumbel_max)
    // as the reproducible route does, so speculation verifies each sampled draft by equality with the target's own
    // draw, and the drafters draw their drafts under the same keys (candidates ZH-01: candidate selectors, coupled
    // MTP argmax drafts). The output distribution stays the sampler's; a seeded sampled request's text
    // changes, greedy requests are unchanged. Without it sampled drafts are verified by rejection sampling.
    GumbelSampling,
    // Qwen3.8-Flash-Next: prompts admitted together also prefill their last units in one call (a prefill group,
    // engine-architecture "Prefill groups") where the call's routed-expert jobs take their kernels by their entry
    // counts (W4A4 experts' FP4 tensor-core route past 8 entries, expert-a4-residual's terms, ggml-bf16-prefill's
    // tiles): an expert's job then holds every grouped prompt's entries, so a prompt's bits depend on the prompts it
    // prefills with. Where no expert kernel goes by width a group keeps every prompt's bits and runs on every route.
    // Without it such prompts prefill one call each.
    PrefillGroups,
    // Inkling 2 prompt calls (BF16 and INT8 KV): P x V accumulates each 64-key unit in FP16 before it joins the row's FP32
    // sum, where the default route accumulates in FP32 throughout. Columns stay independent of their call.
    PromptPv16,
    // Inkling 2 and Muse Glimmer 1.5 prompt calls over INT8 KV (full-attention visits, global layers): the scores' products on int8 tensor cores over the pool's own key
    // codes, each row's query quantized to int8 per 64 values, where the default route decodes the keys to BF16.
    PromptInt8Scores,
    // Qwen4-35B-A3B and Qwen3.6-35B-A3B (candidate there: its [2048,4096] output projections) with Q8 dense weights: the wide
    // dense projections of prefill calls (ops::LinearRoutes::Q8DualInt8)
    // run on int8 tensor cores with each activation as a 16-bit fixed point per 32 values (two int8 limbs under a
    // power-of-two scale: exact for every value within 2^8 of its group's largest) and each 32-value group's exact
    // integer sum times its weight scale added to an FP32 chain, instead of BF16 MMA over weights rounded to BF16.
    // Every prefill call of an admitted problem takes it whatever its width (a token's bits do not depend on the
    // call); decode and verification keep the exact route. Mistral 5 Nano: the Q8 sparse attention and FFN matrices
    // of 2,048 or more inputs and 1,024 or more outputs, in prompts and scoring.
    Q8DualInt8,
    // Qwen4-35B-A3B FP8 (block-FP8 routed experts): in prompt calls an expert's job of more than eight columns runs on
    // FP8 tensor cores (block-scaled E4M3 x E4M3 MMA, FP32 sums per 128-value weight scale tile) with each activation
    // (x, and h between the projections) as two MXFP8 terms per 32 values (E4M3 codes under a power-of-two scale, the
    // second encoding what the first left), instead of the exact integer limb tiles. Narrow jobs and CPU-served misses
    // stay exact, so a column's bits depend on its expert's column count in the call, which grouped prompts share;
    // decode and verification keep the exact route.
    ExpertFp8Pair,
    // Qwen3.6-35B-A3B (Q8 dense weights): the prompt calls' input projections (GDN [12288,2048], attention [9216,2048]) on
    // q8-dual-int8's int8 tensor cores as Q8DualInt8 takes the output projections ([2048,4096]); the same arithmetic,
    // its own switch so the two arms measure apart. Prompt calls only; the prefix-cache signature names it.
    Q8DualInt8Input,
    // Nano served weights. Prompt and scoring calls of every width run the GDP and latent BF16 projections on tensor
    // cores, in one reduction order, so chunk boundaries do not change a prompt's result. Decode, verification and
    // replayed output tokens keep their own order.
    Bf16PromptMma,
    // Nano. Prompt and scoring calls run the routed MXFP4 experts on BF16 tensor cores: exact weights and BF16 x and h
    // with one FP32 sum over K, instead of exact integer sums of 16-bit fixed-point inputs. A column's result depends on
    // neither the call's width nor its other columns. Decode, verification and replayed output tokens stay exact.
    Mxfp4Bf16Prompt,
    // Muse Glimmer 1.5: the W4A16 attention projections take each column's activations as two NVFP4 terms under a power-of-two scale,
    // on the FP4 Tensor Cores (ops/linear/nvfp4/nvfp4_column_terms.h), in every call and at every width: a token's bits do not
    // depend on the call. The prefix-cache signature names the route.
    AttentionA4Residual,
    // Muse Glimmer 1.5: the output head's activations as three NVFP4 terms under the column's own power-of-two scale, on the FP4 Tensor
    // Cores (ops::rg16_head_terms) instead of exact 16-bit sums, in every call: a token's logits do not depend on the call.
    HeadA4Residual3,
};

inline constexpr std::array<FastPath, 52> kFastPaths{
    FastPath::PromptPv8,           FastPath::DecodeSplit64,
    FastPath::Q8SlicedK,           FastPath::GdnConvFused,
    FastPath::QsaPrepareFused,     FastPath::Fp8A8Pair,
    FastPath::Fp8A8PairBlock32,
    FastPath::Q4W4A8,              FastPath::SampledMtpDrafts,
    FastPath::GdnF16Accumulate,    FastPath::Q5KSplitMma,
    FastPath::BatchedDecode,       FastPath::BatchedA8Decode,
    FastPath::BatchedA4Decode,     FastPath::BatchedA4ResidualDecode,
    FastPath::BatchedA8ResidualDecode, FastPath::BatchedA8SubsetDecode,
    FastPath::SingleColumnDecode,
    FastPath::ExpertA4Residual,    FastPath::ExpertA4Residual3,
    FastPath::ExpertA4Residual3H2, FastPath::ExpertA4ResidualDecode,
    FastPath::ExpertFp8Pair,
    FastPath::BatchSplitAttention, FastPath::AdaptiveSpeculation,
    FastPath::AdaptiveMtp,         FastPath::AdaptiveDFlash,
    FastPath::DFlash2Pairs,        FastPath::DFlash2Rows,
    FastPath::MtpRows,
    FastPath::FreeCacheResume,
    FastPath::Preemption,          FastPath::IdleWidePrefill,
    FastPath::GgmlBf16Prefill,     FastPath::F16AccumulatePrefill,
    FastPath::Bf16PromptSplit,     FastPath::RouterMma,
    FastPath::ScreenedLmHead,      FastPath::Fp16GdnState,
    FastPath::BlockVerification,   FastPath::UniverTrees,
    FastPath::GdnTreeClosedForm,   FastPath::GumbelSampling,
    FastPath::PrefillGroups,       FastPath::PromptPv16,
    FastPath::PromptInt8Scores,    FastPath::Q8DualInt8,
    FastPath::Q8DualInt8Input,     FastPath::Bf16PromptMma,
    FastPath::Mxfp4Bf16Prompt,     FastPath::AttentionA4Residual,
    FastPath::HeadA4Residual3};

[[nodiscard]] constexpr const char* fast_path_name(FastPath path) noexcept {
    switch (path) {
    case FastPath::PromptPv8: return "prompt-pv8";
    case FastPath::DecodeSplit64: return "decode-split64";
    case FastPath::BatchedDecode: return "batched-decode";
    case FastPath::BatchedA8Decode: return "batched-a8-decode";
    case FastPath::BatchedA4Decode: return "batched-a4-decode";
    case FastPath::BatchedA4ResidualDecode: return "batched-a4-residual-decode";
    case FastPath::BatchedA8ResidualDecode: return "batched-a8-residual-decode";
    case FastPath::BatchedA8SubsetDecode: return "batched-a8-subset-decode";
    case FastPath::SingleColumnDecode: return "single-column-decode";
    case FastPath::ExpertA4Residual: return "expert-a4-residual";
    case FastPath::ExpertA4Residual3: return "expert-a4-residual-3";
    case FastPath::ExpertA4Residual3H2: return "expert-a4-residual-3h2";
    case FastPath::ExpertA4ResidualDecode: return "expert-a4-residual-decode";
    case FastPath::BatchSplitAttention: return "batch-split-attention";
    case FastPath::AdaptiveSpeculation: return "adaptive-speculation";
    case FastPath::AdaptiveMtp: return "adaptive-mtp";
    case FastPath::AdaptiveDFlash: return "adaptive-dflash";
    case FastPath::DFlash2Pairs: return "dflash2-pairs";
    case FastPath::DFlash2Rows: return "dflash2-rows";
    case FastPath::MtpRows: return "mtp-rows";
    case FastPath::FreeCacheResume: return "free-cache-resume";
    case FastPath::Preemption: return "preemption";
    case FastPath::Q8SlicedK: return "q8-sliced-k";
    case FastPath::GdnConvFused: return "gdn-conv-fused";
    case FastPath::QsaPrepareFused: return "qsa-prepare-fused";
    case FastPath::IdleWidePrefill: return "idle-wide-prefill";
    case FastPath::Fp8A8Pair: return "fp8-a8-pair";
    case FastPath::Fp8A8PairBlock32: return "fp8-a8-pair-block32";
    case FastPath::Q4W4A8: return "q4-w4a8";
    case FastPath::SampledMtpDrafts: return "sampled-mtp-drafts";
    case FastPath::GdnF16Accumulate: return "gdn-f16-accumulate";
    case FastPath::Q5KSplitMma: return "q5-ksplit-mma";
    case FastPath::GgmlBf16Prefill: return "ggml-bf16-prefill";
    case FastPath::F16AccumulatePrefill: return "f16-accumulate-prefill";
    case FastPath::Bf16PromptSplit: return "bf16-prompt-split";
    case FastPath::RouterMma: return "router-mma";
    case FastPath::ScreenedLmHead: return "screened-lm-head";
    case FastPath::Fp16GdnState: return "fp16-gdn-state";
    case FastPath::BlockVerification: return "block-verification";
    case FastPath::UniverTrees: return "univer-trees";
    case FastPath::GdnTreeClosedForm: return "gdn-tree-closed-form";
    case FastPath::GumbelSampling: return "gumbel-sampling";
    case FastPath::PrefillGroups: return "prefill-groups";
    case FastPath::PromptPv16: return "prompt-pv16";
    case FastPath::PromptInt8Scores: return "prompt-int8-scores";
    case FastPath::Q8DualInt8: return "q8-dual-int8";
    case FastPath::ExpertFp8Pair: return "expert-fp8-pair";
    case FastPath::Q8DualInt8Input: return "q8-dual-int8-input";
    case FastPath::Bf16PromptMma: return "bf16-prompt-mma";
    case FastPath::Mxfp4Bf16Prompt: return "mxfp4-bf16-prompt";
    case FastPath::AttentionA4Residual: return "attention-a4-residual";
    case FastPath::HeadA4Residual3: return "head-a4-residual-3";
    }
    return "unknown";
}

// The fast path named by fast_path_name, or empty.
[[nodiscard]] constexpr std::optional<FastPath> parse_fast_path(std::string_view name) noexcept {
    for (const FastPath path : kFastPaths) {
        if (name == fast_path_name(path)) { return path; }
    }
    return std::nullopt;
}

enum class EnginePurpose : std::uint8_t {
    Generation,
    CausalScoring,
};

// Mistral 5 trunk weight representation. Exact refers to the stored
// weights and does not select correctly rounded execution. Automatic
// selects Exact for lossless and Served for ordinary and reference
// execution. Default names the explicit MXFP8 + Q8 set.
// Mistral 5's dense matrices: all large ones in Q8, the ones the checkpoint trained for 8 bits in Q8, or as stored.
enum class Mistral5Weights : std::uint8_t { Dense8, Mixed8, Exact, Automatic };
enum class Mistral5ReferenceExperts : std::uint8_t { Mxfp8, Bf16 };

enum class KvCapacityMode : std::uint8_t {
    Explicit,
    Automatic,
};

struct KvCapacityPolicy {
    KvCapacityMode mode           = KvCapacityMode::Explicit;
    std::uint32_t explicit_tokens = 2048;

    [[nodiscard]] static constexpr KvCapacityPolicy
    explicit_capacity(std::uint32_t tokens) noexcept {
        return KvCapacityPolicy{KvCapacityMode::Explicit, tokens};
    }

    [[nodiscard]] static constexpr KvCapacityPolicy automatic() noexcept {
        return KvCapacityPolicy{KvCapacityMode::Automatic, 0};
    }
};

// The head a drafter ranks its candidates with: the model's full head (Full), screened where a screen applies, or
// the artifact's proposal head (Optimized, --lm-head-draft: tools.convert --proposal's most frequent tokens, or
// Inkling 2's shortlist from its stored ranking). Drafts only: verification keeps the output.
enum class ProposalHead : std::uint8_t {
    Full,
    Optimized,
    // Startup resolves it, per artifact, to the head measured fastest (Engine::options() then reports Full or
    // Optimized): Optimized where the artifact carries a proposal head and a drafter that takes it runs, except the
    // Qwen3.8-27B FP8 and NVFP4 heads under DFlash2 and DSpine, whose screened full head decoded 1.7-1.8 % faster
    // (docs/maintainer/dflash.md), Qwen3.8-Flash-Next and Inkling 2 under DFlash2 (chat prompts, 2026-12-13: the
    // proposal head 0.8 % slower on Dense8 and level on FP4-Local and IQ3_S; Inkling's shortlist 1.2 % slower over
    // eight, 1-5.4 % faster in English but 24 % slower on a translation whose words it mostly lacks), and the
    // offloaded-expert Qwen3.5 artifacts (the 122B's MTP rounds gained nothing); Full everywhere else.
    Auto,
};

// Where the Vision tower's weights live between encodes (--vision-offload).
enum class VisionOffload : std::uint8_t { Auto, On, Off };

enum class SpeculativeBackend : std::uint8_t {
    None,
    Mtp,
    DFlash,
    DFlash2,
    DSpark, // Inkling 2's DFlash-style block drafter with its Markov head (the artifact's dspark component)
    // A DSpine drafter (Tencent DSpine): a standalone artifact (SpeculativeOptions::draft_model) beside a
    // Qwen3.5-family model, verified as DFlash2's proposals are (docs/maintainer/dspine.md).
    DSpine,
};

// Automatic tree verification considers, besides the chain, trees of these many columns
// (anchor included) for all-neural rounds of at most kDraftTreeAutoMaxBatch rows.
inline constexpr std::uint32_t kDraftTreeAutoMaxBatch = 4;

[[nodiscard]] constexpr std::array<std::uint32_t, 2>
draft_tree_auto_widths(std::uint32_t draft_tokens) noexcept {
    return {draft_tokens + 5U, draft_tokens + 9U};
}

struct SpeculativeOptions {
    SpeculativeBackend backend = SpeculativeBackend::None;
    // --spec auto (backend None until the Engine resolves it; requires draft_tokens_auto and no
    // draft_min_p): startup chooses, among the drafters the artifact can run, the one measured fastest
    // overall: Qwen3.8-Flash-Next DFlash2 with a draft_model, else MTP; Inkling 2 DFlash2 with a
    // draft_model, else its bundled DSpark, else the one DFlash2 companion beside the artifact; a
    // Qwen3.5-family artifact with offloaded experts MTP; any other Qwen3.5-family artifact DFlash2,
    // then MTP, then DFlash, as bundled. Without one the Engine decodes plain. Engine::options() then
    // reports false and the chosen backend.
    bool backend_auto = false;
    // Startup-fixed K: MTP 1..7 (Qwen3.5/3.6 1..5); DFlash and DFlash2 1..15 (query width K+1).
    // With draft_tokens_auto it is the most a round may draft; 0 there takes the model's most
    // (Qwen3.8-Flash-Next 7, Qwen3.5/3.6 5), which Engine::options() reports.
    std::uint32_t draft_tokens = 0;
    // MTP (--draft-tokens auto): each round chooses its draft length, 0..draft_tokens, from the
    // request's learned acceptance; Qwen3.8-Flash-Next's one-row rounds also verify only the drafts
    // before their cumulative acceptance cut. DFlash and DFlash2: each all-neural round proposes the whole
    // block of draft_tokens and verifies as many as the drafts' calibrated probabilities make
    // fastest. On Qwen3.5/3.6 these are the adaptive-mtp and adaptive-dflash fast paths; where
    // they do not run, startup makes it the configuration's fastest fixed length (Engine::options()
    // then reports false and that length). False: every round drafts and verifies draft_tokens
    // (fewer only near the output limit; draft_min_p defaults to 0).
    bool draft_tokens_auto = false;
    ProposalHead proposal_head = ProposalHead::Auto;
    // Qwen3.8-Flash-Next and Inkling 2 DFlash2 (--draft-model): the companion artifact holding the
    // drafter (tools.convert --components dflash2), loaded beside the main artifact (Inkling 2 then
    // loads no DSpark). Qwen3.5/3.6 artifacts bundle their DFlash and DFlash2 drafters and refuse it
    // for those. DSpine (Qwen3.5 family): the standalone drafter artifact (component dspine), which
    // --spec dspine requires.
    std::filesystem::path draft_model;
    // Optional target-verified copy proposals with MTP, DFlash or DFlash2.
    // Zero disables the proposer; enabled draft width is 1..63 and minimum match 4..64.
    std::uint32_t ngram_draft_tokens = 0;
    std::uint32_t ngram_min_match    = 12;
    // Copy proposals of rounds of several requests hold at most this many drafts (0: up to
    // ngram_draft_tokens); --ngram-draft-tokens auto sets it where a wide copy costs a batch's other
    // rows more than it saves. Qwen3.5 family only.
    std::uint32_t ngram_batch_draft_tokens = 0;
    // --ngram-draft-tokens was given, 0 included. Without it --spec auto chooses a window as auto does, beside
    // DFlash2 and Mistral 5 Nano's MTP (Muse Glimmer: on one to four lanes).
    bool ngram_draft_tokens_set = false;
    // --ngram-draft-tokens auto (every family but Inkling 2): startup sets ngram_draft_tokens
    // and ngram_min_match to the configuration's measured copy window and minimum match for its
    // drafter, or 0 (no copies) where none was measured faster, including wherever speculation is
    // fixed (every round would verify the n-gram window). Engine::options() then reports false and
    // the resolved values.
    bool ngram_draft_tokens_auto = false;
    // --spec-min-p (MTP, Qwen3.8-Flash-Next DFlash2): a one-row round verifies its drafts up to the
    // first whose drafter probability is below this value; 0 verifies every draft. In [0, 1]; unset
    // is 0. Qwen3.8-Flash-Next MTP takes it with a fixed draft length only (with draft_tokens_auto its
    // argmax chains stop at a cumulative acceptance cut, and startup refuses it); other backends
    // refuse it.
    std::optional<float> draft_min_p;
    // DFlash2, DFlash or MTP tree verification by batch size: entry c-1 is the column count (anchor
    // included, draft_tokens+2..32) a neural round of c rows verifies per row as a draft tree built
    // from the drafter's candidates (DFlash2's lattice, DFlash's most probable tokens per
    // position, leaves beside MTP's sampled drafts); zero keeps that batch size on chain
    // verification. All zero disables trees.
    std::array<std::uint32_t, kMaximumConcurrency> draft_tree_nodes{};
    // Automatic tree verification (draft_tree_nodes all zero): each all-neural round
    // verifies a chain or one of draft_tree_auto_widths, whichever measured round time and
    // same-text acceptance favour at its batch size and context length. A target whose GDN input
    // projections cannot verify trees resolves this to false (chain verification).
    bool draft_tree_auto = false;
    // Chains also where automatic draft lengths would verify trees by themselves (Qwen3.8-27B NVFP4 with DFlash2): a table of
    // zeros asked for by name.
    bool draft_trees_off = false;
    // Most root-to-leaf paths a tree row may hold, 2..8 (neural and n-gram trees alike).
    std::uint32_t draft_tree_paths = 8;
    // N-gram trees (docs/maintainer/tree-verification.md, "N-gram trees"): the columns, anchor
    // included, of a copy round whose copy sources continue differently within the tree's depth. Such a
    // row verifies the best source's copy as its main chain (at most min(15, N-2) drafts deep) and the
    // other sources' continuations as branches of one tree; every draft is a deterministic proposal, so
    // greedy rows emit the target's argmax continuation and sampled rows its processed distribution.
    // 0 (the default) keeps copy rounds on chain verification; enabled 4..32 (Qwen3.8-Flash-Next 4..16).
    // Requires ngram drafting.
    std::uint32_t ngram_tree_nodes = 0;
    // CPU-only retention, separate from KV. Zero keeps request-local drafting.
    std::size_t ngram_archive_bytes = 0;
    std::size_t ngram_session_bytes = 128ULL << 20;
};

enum class StartupPhase : std::uint8_t {
    EngineStartup,
    CudaInitialize,
    ArtifactInspect,
    TargetPlan,
    WeightsMaterialize,
    // A companion drafter's weights (--draft-model), read after the model's own.
    DraftWeightsMaterialize,
    WeightsStagingPin,
    TargetFinalize,
    FrontendInitialize,
    ProgramInitialize,
    HostContextPin,
    CudaGraphPrepare,
    PrefixCacheLoad,
    EngineFinalize,
};

enum class StartupStatus : std::uint8_t {
    Begin,
    Progress,
    Complete,
    Failed,
};

enum class StartupProgressUnit : std::uint8_t {
    None,
    Bytes,
};

struct StartupEvent {
    StartupPhase phase                = StartupPhase::EngineStartup;
    StartupStatus status              = StartupStatus::Begin;
    StartupProgressUnit progress_unit = StartupProgressUnit::None;
    std::uint64_t current             = 0;
    std::uint64_t total               = 0;
    std::uint64_t elapsed_ns          = 0;
};

struct StartupObserver {
    // Startup diagnostics never participate in Engine control flow. Callback exceptions are
    // ignored by the publishing boundary so a logging failure cannot invalidate model startup.
    std::function<void(const StartupEvent& event)> callback;
};

enum class DiagnosticLevel : std::uint8_t {
    Debug,
    Info,
    Warning,
    Error,
};

// One runtime diagnostic from the Engine worker or its shutdown, or a core CUDA failure reported
// from any thread.
struct Diagnostic {
    DiagnosticLevel level = DiagnosticLevel::Info;
    std::string message;
};

struct DiagnosticObserver {
    // Receives every diagnostic, from the worker thread, the Engine's helper threads (the startup
    // constraint warm-up, expert offload workers), the destructor, or a core CUDA failure on any
    // thread, so it must be thread-safe; the product decides which levels to show. A callback on the
    // worker thread may call the Engine's memory_summary and reset_memory_peaks. Without a
    // callback, Info and above go to stderr. Callback exceptions are ignored so a logging failure
    // cannot disturb execution.
    std::function<void(const Diagnostic& diagnostic)> callback;
    // Whether the callback would show a diagnostic of this level now (it may change while the Engine
    // runs). The Engine builds a Debug diagnostic's text only when this says yes. Empty: every level.
    // Called on the worker thread, so it must be cheap and thread-safe.
    std::function<bool(DiagnosticLevel level)> enabled;
};

// Abandons the Host tier save of a stopping Engine (HybridPrefixCacheOptions::persistent_file)
// from any thread, also while the Engine is being destroyed. Copies share one state: the product
// keeps a copy from the options it passes, beyond the Engine's lifetime.
class PrefixCacheSaveControl {
public:
    enum class Abandon : std::uint8_t {
        // Nothing replaced the previous file; a save in progress deleted its unfinished file.
        Unsaved,
        // The save had already completed.
        Saved,
        // The save did not stop within the timeout; its unfinished file may remain.
        StillWriting,
    };

    PrefixCacheSaveControl();

    // Stops a save in progress, or one not begun yet, from replacing the previous file. Waits at
    // most `timeout` for a save in progress to stop and delete its unfinished file.
    Abandon abandon(std::chrono::milliseconds timeout) const noexcept;

    // The Engine's side. A save writes only after begin() returns true, polls abandoned() while
    // it writes, and then calls end() with whether it replaced the file.
    [[nodiscard]] bool begin() const noexcept;
    [[nodiscard]] bool abandoned() const noexcept;
    void end(bool saved) const noexcept;

private:
    struct State;
    std::shared_ptr<State> state_;
};

// How a snapshot's linear-attention recurrent state (FP32 on the Device) is stored on the Host
// tier. Fp32 is exact; Fp24 (sign, exponent and the 15 high mantissa bits, rounded to nearest
// even) and Bf16 shrink the Host image, and a snapshot restored from the Host then resumes from a
// rounded state. Device snapshots stay exact.
enum class HybridHostStatePrecision : std::uint8_t { Fp32, Fp24, Bf16 };

// What a benchmark's requests are, in the route trace (Engine::mark_route_trace_phase): its CUDA-graph priming requests,
// a test's warm-up repetitions, or its measured ones.
enum class RouteTracePhase : std::uint32_t { Prime = 0, Warmup = 1, Measured = 2 };

// Prefix-cache tuning. Every field is optional: Engine construction derives the unset ones from
// max_concurrency, prefill_chunk and whether a Host tier exists (ContextCacheOptions::host_capacity_bytes,
// sized automatically when unset, 0 disables it), and Engine::options() reports the effective values.
struct HybridPrefixCacheOptions {
    // Device StateImage slots holding inactive snapshots (and tap/endpoint staging). Total Device
    // StateImage capacity is max_concurrency + device_snapshot_slots. Default: one per request
    // lane plus one staging slot with a Host tier, plus two without one (Device slots are then
    // the only snapshot storage).
    std::optional<std::uint32_t> device_snapshot_slots;
    // New prefill state snapshots one request may create. Default 8 with a Host tier, 2 without.
    std::optional<std::uint32_t> max_new_taps;
    // Geometric ladder base G: ladder taps target prompt_tokens - G * 2^k. Default
    // max(4096, 2 * prefill_chunk): ladder taps land on prefill chunk boundaries.
    std::optional<std::uint32_t> tap_ladder_tokens;
    // Ladder taps closer than this to another snapshot on the same path are skipped. Default
    // max(1024, prefill_chunk).
    std::optional<std::uint32_t> tap_min_gap_tokens;
    // Opt-in persistence of the Host tier: saved to this file when the Engine shuts down cleanly
    // and restored from it at startup, but only when it was written for the same artifact, KV and
    // state formats and `persistent_identity` (the product binary's build). Empty disables it.
    std::filesystem::path persistent_file;
    // Empty: the running executable's path, size and time stand for the build.
    std::string persistent_identity;
    // Lets the product abandon the save at shutdown (infernix-serve: Ctrl+C during the stop).
    PrefixCacheSaveControl persistent_save;
    // With `persistent_file`: also save the Host tier this often while the Engine runs (zero: only
    // at shutdown). A save runs at the first worker boundary once the interval has passed, also
    // while requests run (it pauses generation for its duration), and only when the Host tier has
    // been written since the last save. Like the shutdown save it writes `<file>.tmp` and replaces
    // the file only once complete; stopping the Engine abandons a periodic save in progress.
    std::chrono::seconds persistent_save_interval{0};
    // Queue holds: the snapshot each queued request would resume from, and its path, are evicted
    // after every other cache entry, the request furthest back in the queue first; new snapshots
    // and Host block writes that would need a held snapshot's slabs are skipped instead. False
    // restores plain LRU/GDSF eviction.
    bool queue_holds = true;
    // Tool-call holds: after a request ends with a tool call, the snapshot its next turn resumes
    // from and its path are held like a queued request's (after every queued one) for this long,
    // since the client usually returns within the tool's run time. Zero disables them. Default
    // kDefaultToolCallHold on Qwen3.5; Qwen3.8-Flash-Next has none.
    std::optional<std::chrono::milliseconds> tool_call_hold;
    // Idle-time prefill of a finished turn (hybrid-prefix-cache-spec §7.9): once the Engine has had
    // nothing to run for this long after Engine::prefill_next_turn, it prefills that conversation's
    // history as the next request will render it, as an internal request that yields to any real one
    // at its next unit boundary. Zero disables it. Default kDefaultNextTurnPrefillQuiet with the cache.
    std::optional<std::chrono::milliseconds> next_turn_prefill_quiet;
    // Host form of snapshot recurrent state (Qwen3.5). Changing it changes the Host image size.
    HybridHostStatePrecision host_state_precision = HybridHostStatePrecision::Fp32;
};

// The prefix cache: a content-addressed block tree with sparse state snapshots
// (docs/maintainer/hybrid-prefix-cache-spec.md).
struct ContextCacheOptions {
    // Controls cross-request history reads and writes. Disabled, every request starts from the
    // root and a preempted request recovers by Replay, as it does with the cache on.
    bool enabled = true;
    HybridPrefixCacheOptions hybrid;
    // The pinned Host slab pool that cached KV blocks and state snapshots share (0 disables the Host tier;
    // 0 when the cache is disabled). This does not bound total process RAM. Unset (the default,
    // --host-context-mib auto): the Engine gives it all the RAM the model's own plan (the experts and the n-gram
    // table first) leaves beyond ram_free_bytes, within what the process may still page-lock, in 256 MiB steps
    // and at least 1 GiB (runtime/engine/expert_memory.h). Engine::options() reports the resolved size.
    std::optional<std::size_t> host_capacity_bytes;
    // Resolved by the Engine, a caller's value ignored: an automatic Host tier with ram_resize page-locks
    // host_capacity_bytes at the start and may grow to this once other programs free RAM (the RAM other programs
    // held at the start, within what the process may page-lock; expert_memory.h). Empty: the start's size is the most.
    std::optional<std::size_t> host_growth_capacity_bytes;
    // The SSD tier below the Host tier (docs/maintainer/hybrid-prefix-cache-spec.md §5.7): a scratch
    // file of ssd_capacity_bytes (rounded down to whole Host slabs) created in ssd_directory at startup,
    // read and written unbuffered, and removed when the process ends. 0 (the default) disables it; it
    // needs the cache and a Host tier. Every model's prefix cache supports it.
    std::uint64_t ssd_capacity_bytes = 0;
    std::filesystem::path ssd_directory;
    // The SSD tier's write budget: this many bytes written an hour on average, as a bucket of one hour's bytes
    // that refills continuously at that rate (so a full bucket can pass up to twice it within one hour, and a
    // snapshot larger than the bucket is written only from full) and keeps its level across restarts in
    // ssd_directory (saved every minute and at exit). While it is
    // more than half full every snapshot the Host tier gives up is written; below that only those
    // expected to save the most prefill. 0 (the default) resolves to kDefaultSsdWriteBytesPerHour;
    // kSsdWritesUnlimited writes everything.
    static constexpr std::uint64_t kSsdWritesUnlimited          = ~std::uint64_t{0};
    static constexpr std::uint64_t kDefaultSsdWriteBytesPerHour = 8ULL << 30U;
    std::uint64_t ssd_write_bytes_per_hour = 0;
};

struct ContextCostOptions {
    // Empty selects generic defaults plus any matching values compiled into the binary. A
    // nonempty runtime preset independently overrides its matching machine transfer and
    // artifact-prefill components; absent entries retain the preceding numerical layer.
    std::filesystem::path preset_path;
};

// Where Qwen3.8-Flash-Next's n-gram table lives while serving.
enum class NgramResidency : std::uint8_t {
    Auto,   // the whole table in RAM when the RAM ledger still keeps every expert resident, else Volume
    Ram,    // the whole table read into pinned RAM at startup
    Volume, // rows read from the volume on demand through a small row cache
};

// The CLI spelling: auto, ram or volume.
inline NgramResidency parse_ngram_residency(std::string_view value) {
    if (value == "auto") { return NgramResidency::Auto; }
    if (value == "ram") { return NgramResidency::Ram; }
    if (value == "volume") { return NgramResidency::Volume; }
    throw std::invalid_argument("--ngram-residency must be auto, ram or volume");
}

// Which offloaded routed experts (Qwen3.8-Flash-Next, the Qwen3.5-122B-A10B) keep a copy in Host RAM when VRAM
// cannot hold them all.
enum class ExpertRamLayout : std::uint8_t {
    Exclusive, // only the experts VRAM does not hold, plus shadows for what a prefill borrows (the SSD tier)
    Full,      // every expert, whenever the RAM ledger allows it (else the SSD tier with the ledger's share)
};

// The CLI spelling: exclusive or full.
inline ExpertRamLayout parse_expert_ram_layout(std::string_view value) {
    if (value == "exclusive") { return ExpertRamLayout::Exclusive; }
    if (value == "full") { return ExpertRamLayout::Full; }
    throw std::invalid_argument("--expert-ram-layout must be exclusive or full");
}

inline const char* expert_ram_layout_name(ExpertRamLayout layout) {
    return layout == ExpertRamLayout::Exclusive ? "exclusive" : "full";
}

// The layout without --expert-ram-layout, by model: Qwen3.8-Flash-Next exclusive (Full's decode speed with 4-6 GiB
// less RAM, design §19.3.7, 2026-10-29), the Qwen3.5-122B-A10B full (exclusive's 3.9 GiB less RAM cost 1.0 % of its
// decode after a 32K prompt and 0.4 % of prefill, 2026-10-30; its design §11.3).
inline constexpr const char* kExpertRamLayoutDefaults = "exclusive for Qwen3.8-Flash-Next, full for the 122B and Mistral 5";

struct EngineOptions {
    std::filesystem::path artifact_path;
    // A LoRA adapter applied at runtime (--lora): a Hugging Face PEFT adapter's directory, or its
    // adapter_model.safetensors with adapter_config.json beside it. Every projection it targets computes
    // W x + s B (A x) under the route's rounding rules (docs/lora.md). Qwen3.5 dense models,
    // Qwen4-35B-A3B, Inkling 2 and Mistral 5 Nano.
    std::filesystem::path lora_path;
    // A recurrent-depth loop adapter applied at runtime (--loop-adapter, docs/looped-qwen.md): the directory of a
    // Looped Qwen adapter's ckpt_*.safetensors and ckpt_*.json, or that .safetensors. The core layers run loop_passes
    // times (0: the adapter's own num_passes; 1: the base model). Qwen3.8-27B, Qwen3.8-Flash-Next and Qwen4-35B-A3B.
    std::filesystem::path loop_adapter_path;
    std::uint32_t loop_passes = 0;
    // Prompt split (--loop-prompt-split): prompt calls run the core once and give the later passes that pass's state;
    // decode and verification run every pass. Prompts then cost about the base model's; the output changes (an opt-in).
    // Qwen4 loop adapters without low-rank updates (Qwen4-35B-A3B).
    bool loop_prompt_split = false;
    // LoopCD-Hidden (--loop-cd-omega): with a loop adapter of two or more passes, the last pass's output moves away from
    // the previous pass's by this weight (RMS-matched) for requests that think; 0 is off. The release uses 0.15.
    float loop_cd_omega = 0;
    // Per-request depth: loop_passes is the deepest a request may run (the visits are allocated for it); a request that
    // names no depth (its loop_passes field) runs loop_default_passes (0: loop_passes). Reasoning effort never picks
    // the depth: only loop_passes does.
    std::uint32_t loop_default_passes = 0;
    std::filesystem::path chat_template_path;
    // Qwen3.8-Flash-Next's per-layer n-gram embedding volume. Empty uses `<artifact>.ngram`.
    std::filesystem::path ngram_volume_path;
    // Ablation sidecar, every model (docs/ablate.md): one .safetensors file of a direction and its
    // per-layer alpha tables. Empty (no --ablate): nothing loads, nothing hooks, behavior
    // byte-identical to the standard engine.
    std::filesystem::path ablate_sidecar_path;
    // --dynamic-ablation on (with a gated sidecar, docs/ablate.md): each request runs on the stock model
    // unless the sidecar's gate, read at the end of each of its prompt's user messages, sends it to the cut
    // (GenerationResult::ablation_gate), which the conversation then keeps. Off: --ablate cuts every request.
    bool dynamic_ablation = false;
    // With dynamic_ablation, apply lora_path only to selected requests. ablate_sidecar_path supplies
    // the detector alone (standalone gate or gated direction sidecar). Output projections on dense Qwen, Qwen4-35B-A3B, Muse and Nano.
    bool dynamic_lora = false;
    NgramResidency ngram_residency = NgramResidency::Auto;
    // Offloaded experts (Qwen3.8-Flash-Next, Qwen3.5-122B-A10B): the saved expert-cache state, read at
    // startup to fill the VRAM expert cache before the first request (warm start), written at stop and
    // every 10 minutes between requests. Without a usable file (none given, a first start, another
    // artifact's) the cache is seeded from the model's built-in calibrated expert order instead (half the
    // frames on the 122B), and only a given file is saved.
    std::filesystem::path expert_state_path;
    // --expert-state off: no file and no seed, so the expert cache starts empty (cold benchmarks); it wins over
    // expert_state_path, which is then neither read nor written.
    bool expert_state_off = false;
    // Offloaded experts' stripe (tools/flash_next/expert_stripe.py): the tail of every routed
    // expert record on a second drive, read beside each record's head in the artifact when the SSD
    // expert tier serves the experts. Empty: whole records from the artifact.
    std::filesystem::path expert_stripe_path;
    // Offloaded experts (Qwen3.8-Flash-Next, Qwen3.5-122B-A10B): writes the internal per-round route
    // trace (runtime/expert_offload/route_trace.h) to this file, truncating it at startup. Empty
    // (default): no trace is written and the run is numerically unchanged. Programs without
    // offloaded experts ignore it. Engine::mark_route_trace_phase marks a benchmark's phases in it.
    std::filesystem::path route_trace_path;
    std::size_t grammar_cache_bytes    = 256ULL * 1024 * 1024;
    // Message the model receives when it hits its thinking budget, closed as the chat template
    // closes thinking (a close the message already ends with gives way to the template's).
    // Empty preserves the model's built-in end-of-thinking control suffix.
    std::string thinking_budget_message;
    EnginePurpose purpose              = EnginePurpose::Generation;
    int device                         = 0;
    std::uint32_t max_context          = 2048; // Logical ceiling of one request or score window.
    // --max-context auto: the Engine raises max_context at startup to the largest context whose smallest
    // reservation resolves beside the weights (as Engine::plan reports it), bounded by the model's positions,
    // so one request may fill the KV pool. Qwen3.5-family generation whose experts stay in VRAM (offloaded
    // experts and Qwen3.8-Flash-Next share the VRAM with their expert cache, which it would starve).
    // max_context is the search's starting point; options() then report the resolved value.
    bool max_context_auto              = false;
    // Startup-fixed runtime YaRN override, finite [1,4]; 1 preserves native RoPE.
    // Extends only the allowed ceiling, never max_context itself or artifact metadata.
    float rope_yarn_factor             = 1.0F;
    KvCapacityPolicy kv_capacity       = KvCapacityPolicy::explicit_capacity(2048);
    // Device memory startup sizing leaves free for the display and other programs; empty selects the
    // automatic value, 1 GiB with a display attached (or unknown) and 256 MiB headless
    // (expert_offload::display_headroom). Qwen3.5: what --kv-capacity auto leaves after the KV cache
    // (requires it). Offloaded experts: what the expert cache leaves once every fixed allocation is made.
    std::optional<std::size_t> vram_headroom_bytes;
    // Windows: also size into the physical VRAM the OS budget withholds (~0.6 GiB on an RTX 5090),
    // measured at startup (--vram-past-budget): the expert cache with offloaded experts, else the KV
    // pool of --kv-capacity auto (every startup reading, the Program's spill check and the reported
    // free VRAM count it). That memory may be moved to system memory when another program needs
    // VRAM: an expert cache shrinks then, a KV pool stays (slower until the VRAM frees).
    bool vram_past_budget = false;
    // Qwen3.8-Flash-Next and Mistral 5 Nano, approximate (--expert-tail-skip R, 1..9, 0 off).
    // Nano needs CPU assistance and limits skips to jobs of at most eight entries. In decode and verification
    // rounds, a routed expert not resident in VRAM that every token of the round routes at top-10
    // rank R or lower (0-based, the smallest router weights) is neither copied nor computed; it adds
    // zero and the other experts keep their weights. Faster decode when experts miss VRAM, at the
    // cost of changed and slightly worse output that depends on the expert cache's contents. Strata
    // does the same by default at rank 7 (STRATA_ROUTE_TAIL_SKIP=7).
    std::uint32_t expert_tail_skip = 0;
    std::uint32_t max_concurrency      = 1;
    // Decision lanes: the last `decision_lanes` of the max_concurrency lanes admit only decision
    // requests (ExecutionOptions::decision), so a decision never waits for a generating request to
    // finish. Less than max_concurrency; 0 reserves none. Decisions are queued first and get the
    // next prefill turn whether or not lanes are reserved (resource-scheduling §5.4).
    std::uint32_t decision_lanes       = 0;
    // Prefill groups (--prefill-groups on|off): prompts admitted together prefill their last units in one prompt call
    // where the Program admits them (engine-architecture "Prefill groups": Inkling 2, Qwen3.8-Flash-Next). Off: one
    // prompt per call, each request's first token as it would come alone after the requests before it.
    bool prefill_groups                = true;
    std::uint32_t max_pending_requests = 16;
    std::uint32_t pending_timeout_ms   = 30000;
    // Prompt tokens per prefill call, a multiple of 128; 0 takes the model's default: 16,384 for
    // Qwen3.8-Flash-Next (its exact-route prefill measured identical across chunks), 1,024
    // otherwise.
    std::uint32_t prefill_chunk        = 0;
    // INT8 KV prefills with the fast prompt-attention kernel and rounds prefill_chunk down to whole
    // prompt-attention waves. True selects the original INT8 prompt kernel at the requested chunk;
    // it requires the INT8 KV cache.
    bool original_int8_prefill_kernel  = false;
    // Workspace (MiB, [0,16384]) the FP32 partials of one prompt-attention launch may take when
    // it splits its keys across SMs (the INT8 and NVFP4 fast prompt kernels, FP8 and K8V4).
    // Larger budgets speed up prompt chunks of about 1-2K tokens over long cached context and take
    // device memory from the KV cache; BF16 KV and the original INT8/NVFP4 kernels ignore it.
    std::uint32_t prefill_split_workspace_mib = kDefaultPrefillSplitWorkspaceMiB;
    // NVFP4 KV prefills over more than 768 visible keys with the fast prompt-attention kernel
    // (block-scaled FP4 QK). True selects the tiled NVFP4 prompt kernel; it requires the NVFP4
    // KV cache.
    bool original_nvfp4_prefill_kernel = false;
    // The lossless route (--lossless; docs/maintainer/lossless-route.md), the quality gates'
    // reference on Qwen3.5/3.6/3.8 (Qwen3_5ForCausalLM and Qwen3_5MoeForCausalLM): the model's
    // Hugging Face forward operation by operation, each correctly rounded to the dtype it has
    // there (weights decoded exactly, sums exact, transcendental functions correctly rounded), so
    // every output is a function of the request and the artifact alone; logits in logits_dtype (each
    // exact sum correctly rounded to it), no fast path.
    // CausalScoring scores each window in one pass (prefill_chunk covering max_context); Generation
    // (Qwen3.5/3.6/3.8 and Qwen3.8-Flash-Next) takes text requests with bf16 KV (V stored as BF16) and
    // no speculation. Mistral 5 accepts split text windows and plain generation with
    // exact weights, BF16 K and V and FP32 logits.
    bool lossless                      = false;
    // The design reference (--reference; docs/maintainer/lossless-route.md §3b), the quality gate's second
    // reference: the lossless route (it requires `lossless`) with the configuration's declared lossy steps
    // applied exactly: each projection input's activation quantization that its artifact's Use permits (and
    // a routed-expert bank's W4A4, FP4-Local's with expert_a4_activations), and the KV format's codec.
    // CausalScoring only; its output is a function of the request, the artifact and those steps.
    bool reference                     = false;
    // The noise twin (IQS-2's noise floor, docs/maintainer/model-quality.md §6): nonzero makes every
    // rounding of the lossless route (or the design reference) a stochastic rounding of the same exact value,
    // seeded by this value: an ideal BF16 implementation off by at most one unit in the last place at each
    // rounding. CausalScoring with `lossless` only; 0 (the default) is the lossless route itself. The seed,
    // groups and scale are device state shared by the process's lossless Engines on that device: while one
    // holds a setting (until it and every handle of it ends), a lossless Engine with another is refused with
    // std::invalid_argument before it changes anything; Engines of the same setting share it.
    std::uint64_t lossless_noise_seed  = 0;
    // The attribution of the noise (ops::LosslessNoiseUnit): the bit mask of the operation groups the noise
    // applies to (default all) and its strength in (0, 1] (default full), both with a nonzero seed only.
    std::uint32_t lossless_noise_units = 0x1FFU; // every group (ops::kAllLosslessNoiseUnits)
    float lossless_noise_scale         = 1.0F;
    // Qwen4-family artifacts whose routed experts offer 4-bit activations as an option
    // (nvidia/Qwen3.8-Flash-Next-FP4-Local, and Qwen4-35B-A3B on resident experts, both with calibrated static input
    // scales): run the routed experts W4A4 with their stored activation scales (--expert-a4-activations) instead of
    // the default expert route. Mistral 5 Nano uses dynamic MXFP4 in prompt and scoring calls when its banks
    // permit it. Only FP4-Local offers this option in the design reference. Lossless execution refuses it.
    bool expert_a4_activations         = false;
    // 16-bit activations where the checkpoint specifies fewer bits (--a16-activations): Qwen3.8-Flash-Next routed
    // experts that are W4A4 by their checkpoint (NVIDIA's NVFP4 recipes A and B, Dense8, NVFP4-QAD) run the
    // arithmetic of the weight-only banks (design §16.2.1); on a Qwen3.5-family artifact every text projection
    // binds A16Only (NVIDIA's NVFP4 27B layers instead of 4-bit, its FP8 layers instead of 8-bit activations); on an
    // Inkling 2 artifact the routed experts' NVFP4 and MXFP8 layers take 16-bit activations (w4a4_sparse_moe.h's
    // ExpertActivation::A16), deterministic and request-invariant, which the reproducible route accepts.
    // Changes the output; the engine warns at launch that the default follows the checkpoint's specification and is
    // recommended. On Qwen4-35B-A3B it keeps the 16-bit class (owner, 2026-12-12): the prompt experts' three A4 terms
    // (expert-a4-residual-3, whose error measured that of 16-bit activations at less time; --no-fast-path
    // expert-a4-residual-3 gives them 16-bit activations), q8-dual-int8's two limbs in the dense projections and 16-bit
    // operands in the hyper-connection mixers, in place of Dense8's default 8-bit routes (a8_activations); the
    // bit-exact artifact's default is that route already. Artifacts that already run 16-bit activations accept it
    // unchanged; --expert-a4-activations, --a8-activations and the lossless route refuse it.
    bool expert_a16_activations        = false;
    // The 8-bit activation routes (--a8-activations; approximate), each where it measured faster than the route it
    // replaces (or is being measured; docs/maintainer/qwen3_8-flash-next-design.md §19.3.31). Opt-in on every artifact
    // but Qwen4-35B-A3B's Dense8, whose default route takes them (owner, 2026-12-12: prompts +23-28 %, KL from Qwen's
    // FP8 model still below SGLang's) unless --a16-activations, --expert-a4-activations or the reproducible, lossless or
    // reference route; the Engine's resolved options (Engine::options()) then hold true. Decode and verification
    // calls: int8 codes with an FP32 scale per 32 values (llama.cpp's Q8_1 form) in a GGUF import's dense projections
    // (calls of 1-31 columns) and in routed experts (GGUF and NVFP4 W4A16 banks, calls of at most 128 columns) with
    // their CPU-served misses (the CPU returns the GPU's bits).
    // Prefill calls: on the same codec, a GGUF import's dense projections (calls of 32 or more columns) and the
    // same routed experts (calls of more than 128 columns, in place of expert-a4-residual's A4 terms where that
    // runs); a groupwise Q4 MLP gate/up's int8 activations per token (q4-w4a8's route, calls of 256 or more
    // columns); MXFP8 dense projections' two E4M3 terms per 32 values (fp8-a8-pair-block32's route, in place of
    // f16-accumulate-prefill). Flash-Next routed experts that are W4A4 by their checkpoint (Dense8, recipe A) take
    // the 8-bit route in place of their 4-bit one (the engine warns at launch, as for expert_a16_activations).
    // Qwen4-35B-A3B (prompt calls alone): the NVFP4 experts on two A4 terms, Dense8's wide Q8 dense projections and
    // hyper-connection mixers on one int8 code per value (int8 tensor cores), and FP8 experts' wide jobs on one MXFP8
    // term; Dense8's BF16 attention parents through 8-bit copies made at load, which its decode and verification calls
    // read too (on 16-bit activations). Every other call keeps its route. An artifact with none of these (the Qwen3.6-35B-A3B and the official
    // Qwen3.8-Flash-Next FP8 import), the reproducible route and the lossless route refuse it.
    // Nano uses one MXFP8 term per group of 32 on checkpoint-scaled dense and routed
    // expert products, including decode. The expert misses on this route run on the GPU.
    bool a8_activations                = false;
    // 8-bit weights (--q8-weights; approximate, opt-in, never a default): BF16 projections converted at load to Q8
    // (int8 codes, an FP16 scale per 32 values; include/infernix/ops/q8_g32.h) where that measured faster, and their
    // BF16 copies freed. Inkling 2: each attention's fused input projections (query, relative, gate, key, value, sink
    // and the dynamic-conv taps) and the head (in place of its lossless bf16_p12 packing); the activations stay 16-bit.
    // Every route stays column- and request-invariant. Other artifacts, the reproducible route and the lossless route
    // refuse it.
    bool q8_weights                    = false;
    Mistral5Weights mistral5_weights   = Mistral5Weights::Automatic;
    // Explicit only with reference. The pinned SM120 fork uses BF16
    // expert inputs. The declared Blackwell arithmetic uses MXFP8.
    std::optional<Mistral5ReferenceExperts> mistral5_reference_experts;
    // Qwen3.5-family artifacts (--embedding-host): keep the token embedding in pinned host memory and
    // gather its rows zero-copy, as artifacts with offloaded experts already do, so its VRAM (1.18 GiB on
    // the 27B) goes to the KV and prefix caches. Same bits; a prefill chunk reads its rows over the link.
    bool embedding_host                = false;
    // The 2-bit head screens (--no-head-screens: false). With them a head ranks or scores the vocabulary from a 2-bit
    // copy and computes only the near-best rows exactly: the Qwen3.8-27B drafter's screened full head (FP8, NVFP4 and
    // row-split Q8 heads under DFlash2 and DSpine, fitted at load), Muse Glimmer 1.5's likewise under DFlash2, Qwen4's MTP proposal-head screen and its LM head's
    // (the screened-lm-head fast path, artifacts converted with --screen-heads). False: every head is computed whole.
    // A drafter's screen never changes the output (verification decides), only its speed; without the LM head's
    // screen the default route does not select screened-lm-head, and asking for it (--fast-path) is refused.
    // Mistral 5 can screen indexed proposals without a confidence cut. Inkling 2's is its LM head's, fitted at load: for
    // screened-lm-head, and for a DFlash2 drafter without a shortlist.
    bool head_screens                  = true;
    // Run every fast path qualified for this configuration (model geometry, activation precision
    // and KV format): routes whose arithmetic differs from the reproducible route but whose measured cost
    // stays within Infernix's numerical acceptance policy (docs/maintainer/model-quality.md
    // section 6; the registry is 6.7). LoadSummary::fast_paths reports the selection. False
    // (--reproducible) runs the reproducible route: on a given engine build and GPU a request's output
    // depends only on the request (with its seed), the artifact and these options, not on other requests,
    // concurrency, cache state or resource pressure; other engine versions may give other bits. The
    // lossless route (`lossless`), whose bits never change, requires it.
    bool fast_paths                    = true;
    // Qualification only (the quality tools, never a product route): also run these fast paths
    // whether or not they are qualified for this configuration, so their cost can be measured.
    // Each must apply to the configuration (its kernel must run in it).
    std::vector<FastPath> fast_path_candidates;
    // Measurement only (leave-one-out arms on the default route): leave these out of the fast paths `fast_paths`
    // selects. Each must be one the configuration selects (not a candidate as well); the reproducible route refuses
    // them.
    std::vector<FastPath> fast_path_exclusions;
    KvCacheStorage kv_cache            = KvCacheStorage::BFloat16;
    // No --kv-dtype: the model's own default replaces kv_cache (Muse Glimmer 1.5: Int8Group64, BFloat16 on the lossless
    // route and the design reference; Mistral 5 Nano's design reference: Fp8Blocked; every other start keeps
    // kv_cache). Engine::options() then holds the format.
    bool kv_cache_auto                 = false;
    // Inkling 2's sliding-window rings (--kv-window-dtype): BFloat16, Bf16Packed or Int8Group64. Empty (auto): BFloat16
    // under kv_cache BFloat16, Bf16Packed under Bf16Packed, Int8Group64 under every other format. Other artifacts
    // refuse a value.
    std::optional<KvCacheStorage> kv_window_cache;
    // The head's logits on every route (--logits-dtype): FP32, or BF16 for comparisons with engines and
    // references that round them; a startup choice (the round buffers and CUDA Graphs are planned for it).
    LogitsDtype logits_dtype           = LogitsDtype::FP32;
    SpeculativeOptions speculative;
    std::size_t media_cache_bytes = kDefaultMediaCacheBytes;
    std::size_t media_live_bytes  = kDefaultMediaLiveBytes;
    // --ram-free-mib: physical Host memory everything Infernix plans in RAM (weights, experts, the n-gram table,
    // the prefix cache's Host tier, buffers) leaves free for the OS and other programs; startup refuses a lock
    // that would take it, the n-gram table goes to RAM only beside it, and an automatic Host tier sizes from
    // what is left beyond it.
    std::uint64_t ram_free_bytes = kDefaultRamFreeBytes;
    // --ram-resize auto|off: the RAM tiers (the prefix cache's Host tier; the expert tier's slots and records) give
    // memory back, while requests run as well as between them, once less than max(ram_free_bytes / 2, 2 GiB) of
    // physical memory is available, until ram_free_bytes (at least a GiB more) is again, and take it back in pieces,
    // up to their startup sizes (an automatic Host tier up to ContextCacheOptions::host_growth_capacity_bytes), once
    // more than that plus 1 GiB has stayed available for 10 s (runtime::expert_offload::RamMonitor). Off: every tier
    // keeps its startup size.
    bool ram_resize = true;
    // Offloaded experts (--cpu-rates saved|measure): the CPU expert team's rates come from the saved quiet settle of
    // this machine and configuration beside the expert state (<expert state>.cpu-rates) when it exists, with no
    // readings at startup (true, the default); false takes the readings at every start, confirmed against the saved
    // ones (each waits up to 20 s for a quiet CPU).
    bool cpu_rates_saved = true;
    // Qwen3.8-Flash-Next (--expert-ram-mib): at most this much Host RAM for the routed experts.
    // Less than every expert needs selects the SSD tier: the experts not in RAM are read from the
    // artifact when used. Empty: what the RAM ledger leaves after the reserve and every other pin.
    std::optional<std::uint64_t> expert_ram_bytes;
    // Offloaded experts (--expert-ram-layout), without expert_ram_bytes: Exclusive keeps in RAM only the experts VRAM
    // does not hold (plus shadows for a prefill's loan and the KV growth), Full a copy of every expert. Empty: the
    // model's default (kExpertRamLayoutDefaults).
    std::optional<ExpertRamLayout> expert_ram_layout;
    // Offloaded NVFP4 experts (--expert-csf; Qwen3.8-Flash-Next, Qwen3.5-122B-A10B): the experts' host copies (the
    // pinned banks, or the SSD tier's RAM slots) hold their block scales as CSF records, ~5 % fewer bytes for each
    // promotion, staged miss, prefill stream copy and CPU walk; every output is the same. Prompts are faster (2-5 %,
    // 2026-11-09), decode 0.6-2 % slower (the CPU-served misses decode the scales). Off: the records as stored.
    bool expert_csf = false;
    // Qwen3.8-Flash-Next (--expert-pin-mib): at most this much of the experts' RAM page-locked for
    // the GPU; the rest stays in RAM unpinned and the CPU serves it. Empty: what Windows lets the
    // process page-lock (the GPU's shared memory) after every other pin; no limit elsewhere.
    std::optional<std::uint64_t> expert_pin_bytes;
    // Zero selects a bounded worker count from the detected host concurrency.
    std::uint32_t media_preprocess_threads = 0;
    bool enable_vision                     = false;
    // Vision offload keeps the vision tower in pinned system RAM instead of device memory and
    // streams it through borrowed device memory per encode window. Auto: on with offloaded experts
    // (Qwen3.8-Flash-Next, Qwen3.5-122B-A10B: the expert cache lends the window's memory), off for
    // the other Qwen3.5 artifacts.
    VisionOffload vision_offload = VisionOffload::Auto;
    // Upper bound on merged tokens per vision item; zero leaves the compiled limit.
    std::uint32_t vision_max_merged_tokens = 32768;
    bool use_cuda_graph                    = true;
    ContextCacheOptions context_cache;
    ContextCostOptions context_cost;
    StartupObserver startup_observer;
    DiagnosticObserver diagnostic_observer;
};

enum class SamplingMode : std::uint8_t {
    Thinking,
    NonThinking,
};

// Immutable model-owned values used when a request does not override a sampling field. Seed is
// deliberately excluded: it is an execution choice rather than a model recommendation.
struct SamplingPreset {
    float temperature       = 0.0F;
    std::int32_t top_k      = 0;
    float top_p             = 1.0F;
    float min_p             = 0.0F;
    float presence_penalty  = 0.0F;
    float frequency_penalty = 0.0F;
};

struct ModelSamplingDefaults {
    SamplingPreset thinking;
    SamplingPreset non_thinking;
    // At top_k 0 the model can sample the whole vocabulary. Mistral 5
    // applies min_p and top_p on that domain, including draft verification.
    // Inkling 2 takes that route only with top_p 1 and min_p 0. Families
    // without it resolve top_k 0 to the sampler's 20-candidate cap.
    bool full_vocabulary = false;

    [[nodiscard]] constexpr const SamplingPreset& for_mode(SamplingMode mode) const noexcept {
        return mode == SamplingMode::Thinking ? thinking : non_thinking;
    }
};

// Public request-side overrides. std::nullopt means "use the registered model/mode default";
// explicit zero remains a real override (including temperature=0 for exact argmax).
struct SamplingOverrides {
    std::optional<float> temperature;
    std::optional<std::int32_t> top_k;
    std::optional<float> top_p;
    std::optional<float> min_p;
    std::optional<float> presence_penalty;
    std::optional<float> frequency_penalty;
    std::optional<std::uint64_t> seed;
};

// Complete parameters after Engine resolution. Target runtimes consume only this type.
struct ResolvedSamplingParameters {
    float temperature       = 0.0F;
    std::int32_t top_k      = 20; // [1,20]; 0 (no limit) only on a family whose defaults declare full_vocabulary
    float top_p             = 1.0F;
    float min_p             = 0.0F;
    float presence_penalty  = 0.0F;
    float frequency_penalty = 0.0F;
    std::uint64_t seed      = 0;
};

enum class OutputChannel : std::uint8_t {
    Content,
    Reasoning,
};

struct StopString {
    std::string text;
    OutputChannel channel  = OutputChannel::Content;
    bool include_in_output = false;
};

struct StopPolicy {
    std::vector<TokenId> token_ids;
    std::vector<StopString> strings;
    bool include_model_defaults = true;
    bool publish_stop_token     = false;
};

// What the reasoning-loop guard does when the open thinking keeps repeating whole passages (every
// 512 thinking tokens, the share of the last 2,000 words inside a 12-word passage seen three times
// reaches 25 %).
enum class ReasoningLoopAction : std::uint8_t {
    Off,      // no check
    Stop,     // end the request there (FinishReason::OutputLimit)
    Conclude, // inject the thinking-close control (as a reached thinking budget does) and let the
              // model answer; Stop when the remaining output budget cannot hold it and one token
};

struct ThinkingControlOptions {
    // Positive maximum accepted model-origin tokens while the Qwen thinking phase remains open.
    // Omitted means unlimited. Injected target-control tokens consume the total output budget but
    // not this model-origin budget.
    std::optional<std::uint32_t> budget;
    ReasoningLoopAction loop = ReasoningLoopAction::Off;
    // false (default): the model's end-of-turn tokens take no probability while the thinking phase is open, so a turn
    // cannot end inside its thinking with an empty reply (a constrained request's grammar refuses them there already);
    // true: they keep their probability.
    bool end_turn_in_thinking = false;
};

// Most tokens one prompt readout may name.
inline constexpr std::uint32_t kMaximumReadoutTokens = 256;

// Constrained generation limits: output steps, tokens one step may permit, and distinct
// multi-token sets one request may use (a one-token step forces that token and needs no set).
// 4096 steps let one request force the scored half of an 8192-token llama.cpp KL-divergence chunk
// through the decode path (infernix-certify decode --llama-base).
inline constexpr std::uint32_t kMaximumConstraintSteps   = 4096;
inline constexpr std::uint32_t kMaximumConstraintChoices = 16;
inline constexpr std::uint32_t kMaximumConstraintSets    = 4;
// Most tokens one constrained step may observe.
inline constexpr std::uint32_t kMaximumObservedTokens    = 256;

// Output step i may only produce a token of steps[i]; a one-token step forces it. Generation
// stops after the last step at the latest, so requested_output_tokens must not exceed the step
// count. Sampling still chooses among the permitted tokens (greedy picks the most probable).
struct TokenConstraint {
    std::vector<std::vector<TokenId>> steps;
    // Empty, or one list per step: distinct tokens (at most kMaximumObservedTokens) whose
    // log-probabilities under the step's whole next-token distribution its ConstrainedDraw
    // reports. Measurement only: observing never changes what a step may produce.
    std::vector<std::vector<TokenId>> observe;
    // Measurement only: every step's ConstrainedDraw also carries the step's whole logits row (the head's full
    // width, as ScoreResult::logits rows, before the mask). The Qwen3.5 family copies rows on eager rounds only:
    // its Engine needs use_cuda_graph off (the engine comparison's decode arm, infernix-certify).
    bool capture_logits = false;

    // No steps: the unconstrained default, which carries no observe list and no capture_logits (a request naming
    // either without steps is refused, whatever its output budget).
    [[nodiscard]] bool empty() const noexcept { return steps.empty(); }
};

// One constrained output token and the model's distribution over its step's permitted tokens.
struct ConstrainedDraw {
    TokenId token = 0;
    // Renormalized over the step's permitted tokens, in the step's order (temperature 1, before
    // penalties).
    std::vector<float> probabilities;
    // The permitted tokens' share of the whole next-token distribution.
    float mass = 0.0F;
    // Its natural log (at most 0), computed in the log domain: finite where `mass` underflows FP32, so a forced
    // token's log-probability stays exact however improbable the token (DR-329).
    float log_mass = 0.0F;
    // For a step with an observe list: the log-probabilities of its tokens in their order, and
    // the step's largest log-probability (both over the whole distribution, temperature 1, from
    // the logits the sampler reads, before penalties). Empty and 0 otherwise.
    std::vector<float> observed_logprobs;
    float top_logprob = 0.0F;
    // With TokenConstraint::capture_logits: the step's logits (FP32, or BF16 widened exactly), one per head row
    // (the scoring vocabulary, padding past the token domain included). Empty otherwise.
    std::vector<float> logits;
};

struct ExecutionOptions {
    SamplingOverrides sampling;
    std::uint32_t requested_output_tokens = 0;
    bool allow_prefix_reuse               = true;
    ThinkingControlOptions thinking;
    // Distinct public tokens whose log-probabilities at the prompt's next position the request
    // reports as GenerationResult::readout, at most kMaximumReadoutTokens. Empty requests none.
    std::vector<TokenId> readout_tokens;
    // Restricts each output token to its step's permitted set. Empty constrains nothing.
    TokenConstraint constraint;
    // A short decision (one /v1/decide question): queued ahead of other waiting requests, may take
    // a decision lane (EngineOptions::decision_lanes), takes the next prefill turn, is paused under
    // resource pressure only when no other request can be and, on the Qwen3.5 family, publishes no
    // endpoint snapshot into the prefix cache (its prompt blocks and taps are published as usual).
    bool decision = false;
};

struct OutputOptions {
    bool raw                     = false;
    bool preserve_special_tokens = false;
    // Presentation constraint supplied by the protocol adapter. It bounds only Qwen's emitted
    // function-name grammar; it does not require the name to match a currently declared tool.
    std::uint32_t tool_name_max_length = 128;
    // Opt-in recovery of complete Qwen calls whose wrapper or suffix markup is malformed; see the
    // tool-call parser tolerant mode. Off preserves the strict all-or-nothing behavior.
    bool tolerant_tool_calls = false;
};

enum class OutputConstraintKind : std::uint8_t { Grammar, JsonObject, JsonSchema, Choice, Regex };

// Constrains generated content; Chat reasoning retains the model's framing. Source is owning
// GBNF, JSON Schema or regex text. Choice owns literal alternatives; JsonObject has no payload.
struct OutputConstraint {
    OutputConstraintKind kind = OutputConstraintKind::Grammar;
    std::string source;
    std::vector<std::string> choices;

    [[nodiscard]] static OutputConstraint grammar(std::string source) {
        return {OutputConstraintKind::Grammar, std::move(source), {}};
    }

    [[nodiscard]] static OutputConstraint json_object() {
        return {OutputConstraintKind::JsonObject, {}, {}};
    }

    [[nodiscard]] static OutputConstraint json_schema(std::string source) {
        return {OutputConstraintKind::JsonSchema, std::move(source), {}};
    }

    [[nodiscard]] static OutputConstraint choice(std::vector<std::string> values) {
        return {OutputConstraintKind::Choice, {}, std::move(values)};
    }

    [[nodiscard]] static OutputConstraint regex(std::string pattern) {
        return {OutputConstraintKind::Regex, std::move(pattern), {}};
    }

    bool operator==(const OutputConstraint&) const = default;
};

enum class ToolChoiceMode : std::uint8_t { Auto, None, Required };
// Basic protects every tool call. Automatic applies constraints only for strict tools or an
// explicit selection/count policy.
enum class ToolConstraintMode : std::uint8_t { Automatic, Basic };

// Declarations belong to PromptOptions. Selection and cardinality affect this generation only.
struct ToolChoice {
    ToolChoiceMode mode = ToolChoiceMode::Auto;
    std::optional<std::vector<std::string>> allowed_names;
    bool parallel                  = true;
    ToolConstraintMode constraints = ToolConstraintMode::Basic;
};

struct NgramSessionHints {
    // Explicit local conversation identity, at most 256 bytes. Never inferred from
    // prompt similarity or the KV session key. Empty means request-local drafting.
    std::string key;
    bool reset = false;
    std::string parent;
    std::uint64_t parent_generation = 0;
    // Retention-enabled requests mix the sampling seed with fresh request entropy:
    // prior generated proposals must not reuse the random draws that produced them.
};

struct RequestOptions {
    std::optional<OutputConstraint> constraint;
    ToolChoice tool_choice;
    ExecutionOptions execution;
    StopPolicy stop;
    OutputOptions output;
    NgramSessionHints ngram_session;
};

enum class MediaKind : std::uint8_t {
    Image,
    Video,
};

enum class ImageResizePolicy : std::uint8_t {
    Downsize,
    RejectOversized,
};

struct OwnedMedia {
    MediaKind kind = MediaKind::Image;
    std::vector<std::uint8_t> bytes;
    std::string media_type;
    std::string source_name;
    ImageResizePolicy image_resize_policy = ImageResizePolicy::Downsize;
    // An image's longest side is scaled to at most this many pixels, aspect kept, before the model's
    // own resize (OpenAI's detail 'low' = 512); 0 = the model's native geometry.
    std::uint32_t image_max_long_side = 0;
};

struct ToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;
};

// Model-origin structured output. Protocol adapters own any wire-level call identifier.
struct GeneratedToolCall {
    std::string name;
    std::string arguments_json;
};

// Diagnostics for model-origin tool-call markup. Free generation uses schema-guided value
// normalization and can return malformed markup as text. Constrained calls use the model's
// parameter encoding contract and publish only complete calls.
enum class ToolCallParseFallbackReason : std::uint8_t {
    None,
    MalformedStructure,
    DuplicateParameter,
    InvalidToolName,
    UndeclaredTool,
    TrailingContent,
    // Tolerant recovery discarded a trailing suffix after an otherwise complete call, or kept a
    // call whose closing tags were cut off at the region end. A structured response was still
    // produced, so this is surfaced for transparency, not as a fallback-to-text failure.
    TruncatedTail,
};

[[nodiscard]] inline constexpr const char*
tool_call_parse_fallback_reason_name(ToolCallParseFallbackReason reason) noexcept {
    switch (reason) {
    case ToolCallParseFallbackReason::None:
        return "none";
    case ToolCallParseFallbackReason::MalformedStructure:
        return "malformed_structure";
    case ToolCallParseFallbackReason::DuplicateParameter:
        return "duplicate_parameter";
    case ToolCallParseFallbackReason::InvalidToolName:
        return "invalid_tool_name";
    case ToolCallParseFallbackReason::UndeclaredTool:
        return "undeclared_tool";
    case ToolCallParseFallbackReason::TrailingContent:
        return "trailing_content";
    case ToolCallParseFallbackReason::TruncatedTail:
        return "truncated_tail";
    }
    return "malformed_structure";
}

struct ToolCallParseDiagnostics {
    bool marker_seen                              = false;
    std::uint32_t structured_call_count           = 0;
    std::uint32_t empty_arguments_omitted         = 0;
    std::uint32_t schema_mismatch_arguments       = 0;
    std::uint32_t duplicate_parameters_repaired   = 0;
    // Calls whose only parameter, `arguments`, which their tool does not declare, held the whole argument
    // object and was unwrapped.
    std::uint32_t arguments_unwrapped             = 0;
    // Published calls whose arguments leave out a property their declared tool's schema requires (counted, never
    // completed: Basic protection keeps a call's form, not its schema).
    std::uint32_t required_arguments_missing      = 0;
    // Calls read from an XML notation the model was not given (Inkling 2: `<invoke name="NAME">` calls that make up a
    // whole text block).
    std::uint32_t notation_calls                  = 0;
    ToolCallParseFallbackReason fallback_reason   = ToolCallParseFallbackReason::None;
    // Tolerant tool-call mode turned output the strict parser rejects into structured calls.
    bool tolerant_recovered = false;
    // Tolerant tool-call mode took the structured calls from a turn that ended inside its thinking.
    bool recovered_from_reasoning = false;

    [[nodiscard]] friend constexpr bool
    operator==(const ToolCallParseDiagnostics&, const ToolCallParseDiagnostics&) noexcept = default;
};

// Wire-independent conversation authority. Protocol adapters preserve these roles and their
// ordering; a target frontend owns any model-specific role lowering.
enum class ChatRole : std::uint8_t {
    System,
    Developer,
    User,
    Assistant,
    Tool,
};

// Whether the active chat template renders an instruction role at each conversation position,
// found by rendering each position once while the template loads. Agent clients legitimately send
// instructions where a checkpoint template refuses them: Claude Code appends a mid-conversation
// system entry, and OpenAI clients carry a leading `developer` turn. Preparation then renders the
// turn's text under a role the template does render, never changing text, part count or position.
//
// The two instruction roles are treated differently on purpose. `system` is the role the Qwen
// templates themselves use for instructions, so a template that refuses it at every position is
// stating its own rule and the request fails as that template asks; only a positional rule (the
// checkpoint guard, which allows a system turn first and nowhere else) is worked around.
// `developer` is an instruction alias from the client protocols that many Qwen checkpoint
// templates have no branch for at all, so it is always rendered under a role the template has.
struct ChatTemplateRoleSupport {
    // Renders a System turn as the first message. False together with a false late_system is a
    // template's own rule about instructions, which preparation leaves alone.
    bool leading_system = true;
    // Renders a System turn after the first message. Otherwise, and only while it does render one
    // first, preparation renders that turn as a User turn.
    bool late_system = true;
    // Renders a developer turn after the first message. Otherwise preparation renders it as a User
    // turn.
    bool late_developer = true;
    // Renders a developer turn as the first message. Otherwise preparation renders it as a System
    // turn when the template opens with one, and as a User turn otherwise.
    bool leading_developer = true;

    // True when preparation lowers a System turn that arrived after the first message.
    [[nodiscard]] constexpr bool lowers_late_system() const noexcept {
        return !late_system && leading_system;
    }

    [[nodiscard]] friend constexpr bool
    operator==(const ChatTemplateRoleSupport&, const ChatTemplateRoleSupport&) noexcept = default;
};

enum class MessagePartKind : std::uint8_t {
    Text,
    Media,
    // Tool declarations a message makes available mid-conversation (a tool search's result, an Anthropic tool
    // addition): `tool_jsons`, in the OpenAI function form PromptOptions::tool_jsons uses. Each model renders them in
    // its own wording; the names become callable through PromptOptions::deferred_tool_jsons.
    LoadedTools,
};

struct MessagePart {
    MessagePartKind kind = MessagePartKind::Text;
    std::string text;
    OwnedMedia media;
    std::vector<std::string> tool_jsons; // MessagePartKind::LoadedTools
};

struct ChatMessage {
    ChatRole role = ChatRole::User;
    std::vector<MessagePart> parts;
    std::string reasoning_content;
    std::vector<ToolCall> tool_calls;
    std::string tool_call_id;
};

enum class ReasoningEffort : std::uint8_t {
    None,
    Minimal,
    Low,
    Medium,
    High,
    XHigh,
    Max,
};

[[nodiscard]] constexpr std::string_view reasoning_effort_name(ReasoningEffort effort) noexcept {
    switch (effort) {
    case ReasoningEffort::None:
        return "none";
    case ReasoningEffort::Minimal:
        return "minimal";
    case ReasoningEffort::Low:
        return "low";
    case ReasoningEffort::Medium:
        return "medium";
    case ReasoningEffort::High:
        return "high";
    case ReasoningEffort::XHigh:
        return "xhigh";
    case ReasoningEffort::Max:
        return "max";
    }
    return {};
}

enum class PromptContinuationMode : std::uint8_t {
    NewAssistantTurn,
    ContinueFinalAssistant,
    // The conversation's history as its next request will render it: the messages end with the
    // finished assistant reply, which renders as history before the next turn (a tool result when
    // the reply calls tools, else a user turn), and the prompt ends with that turn's <|im_start|>.
    // Prefilled by the Engine's idle-time pass (Engine::prefill_next_turn); text only.
    NextTurnHistory,
};

struct PromptOptions {
    PromptContinuationMode continuation = PromptContinuationMode::NewAssistantTurn;
    std::optional<bool> enable_thinking;
    std::optional<ReasoningEffort> reasoning_effort;
    // A model with a loop adapter: the passes over its core this request runs (1 .. EngineOptions::loop_passes); unset
    // runs the Engine's default depth (EngineOptions::loop_default_passes).
    std::optional<std::uint32_t> loop_passes;
    std::optional<bool> preserve_thinking;
    // JSON object of template parameters. Unset typed fields leave template defaults intact.
    std::string chat_template_kwargs_json;
    bool add_vision_id = false;
    std::vector<std::string> tool_jsons;
    // Declarations the prompt does not list (deferred tools). Tool-call parsing, selection and
    // constraints cover them after tool_jsons, in this order, while the template's tool section
    // omits them; a message that loads one carries its definition in its own content.
    std::vector<std::string> deferred_tool_jsons;
    // Names of listed declarations (tool_jsons) the output contract leaves out: tools the conversation withdrew or
    // redefined after the tool section listed them (Anthropic tool_removal / tool_addition in a mid-conversation
    // system message). The tool section still lists them as the conversation first saw them; a redefinition's newer
    // declaration is in deferred_tool_jsons under the same name.
    std::vector<std::string> withdrawn_tool_names;
    // The client knows tools the request does not declare (it defers tools behind its own search, as
    // Claude Code does with its MCP tools): a well-formed call to an undeclared name stays a call for
    // the client to judge instead of turning into text. The prompt does not change.
    bool open_tool_names = false;
    // On the constrained tool route, a non-strict tool that declares parameters may name only those
    // (each once, in any order), and a value keeps a quoted `\n</parameter>\n<parameter=NAME>` whose
    // NAME the call cannot take as its text (infernix-serve --tool-parameter-names declared). Off: names
    // stay open. The prompt does not change.
    bool declared_parameter_names = false;
    // The prompt ends inside the reply's answer, so its next token is the answer's first (/v1/decide reads a decision
    // there and generates a primitive from there). A Qwen template's generation prompt with thinking off already ends
    // there, so Qwen requires enable_thinking false and renders nothing more; Inkling 2, whose lowest effort still
    // thinks, ends the prompt with the answer's opener `<|message_model|><|content_text|>`. With a new assistant turn
    // only (both refuse another); Inkling 2 also refuses an output constraint or a tool policy beside it (its output
    // session would have to start inside the answer), where Qwen's answer region takes them as a thinking-off turn does.
    bool open_answer = false;
    // The request's JSON output format (OutputConstraintKind::JsonObject or JsonSchema, as RequestOptions::constraint
    // carries it; unset for text and for other constraints), for a model whose prompt states it: Mistral 5 renders it
    // as its json_schema model setting. The Qwen and Inkling prompts do not change.
    std::optional<OutputConstraint> response_format;
};

enum class PromptCacheMarkerKind : std::uint8_t {
    SharedStablePrefix,
    PrivateLongAnchor,
};

enum class SharedCandidateEvidence : std::uint8_t {
    None               = 0,
    ExplicitBoundary   = 1U << 0U,
    RequestedAutomatic = 1U << 1U,
    DefaultAutomatic   = 1U << 2U,
    EngineStructural   = 1U << 3U,
};

[[nodiscard]] constexpr SharedCandidateEvidence operator|(SharedCandidateEvidence left,
                                                          SharedCandidateEvidence right) noexcept {
    return static_cast<SharedCandidateEvidence>(static_cast<std::uint8_t>(left) |
                                                static_cast<std::uint8_t>(right));
}

constexpr SharedCandidateEvidence& operator|=(SharedCandidateEvidence& left,
                                              SharedCandidateEvidence right) noexcept {
    left = left | right;
    return left;
}

[[nodiscard]] constexpr bool has_shared_candidate_evidence(SharedCandidateEvidence value,
                                                           SharedCandidateEvidence evidence) {
    return (static_cast<std::uint8_t>(value) & static_cast<std::uint8_t>(evidence)) != 0;
}

enum class PromptCacheMarkerLocation : std::uint8_t {
    MessageBoundary,
    MessagePartBoundary,
    LeadingInstructionBoundary,
    ToolBoundary,
};

struct PromptCacheMarker {
    std::uint32_t after_message_count  = 0;
    PromptCacheMarkerKind kind         = PromptCacheMarkerKind::SharedStablePrefix;
    SharedCandidateEvidence evidence   = SharedCandidateEvidence::ExplicitBoundary;
    PromptCacheMarkerLocation location = PromptCacheMarkerLocation::MessageBoundary;
    // Byte count within the untrimmed leading System/Developer message.
    std::uint32_t leading_instruction_bytes = 0;
    std::uint32_t after_tool_count          = 0;
    // For MessagePartBoundary, after_message_count identifies the containing message using a
    // one-based count and this value identifies the number of serialized parts within it.
    std::uint32_t after_message_part_count = 0;

    [[nodiscard]] friend constexpr bool operator==(PromptCacheMarker,
                                                   PromptCacheMarker) noexcept = default;
};

// Where the rendered prompt has reusable structure: the prefix cache places state snapshots
// (taps) at these frontiers.
struct ContextCacheHints {
    std::vector<PromptCacheMarker> markers;
    // Protocols with their own automatic/explicit write policy disable the Engine's structural
    // candidates (the tool-definition boundary).
    bool allow_engine_automatic_shared_prefixes = true;
};

struct PromptInput {
    std::vector<ChatMessage> messages;
    PromptOptions options;
    ContextCacheHints context_cache;
};

// A chat rendered with the artifact's template and tokenized. generated[i] is 1 when token i belongs to an
// assistant message (after its "<|im_start|>assistant" header, through its "<|im_end|>"), the tokens the model
// itself writes, and 0 for the system prompt, tool schemas, user turns and tool responses: text the model is
// never trained to predict and whose predictions are meaningless (and numerically fragile).
struct ChatTokens {
    std::vector<TokenId> ids;
    std::vector<std::uint8_t> generated;
    // False when the template's assistant turns could not all be located in the rendered chat (a custom template
    // without the family's turn delimiters): generated is then all 0 and attributes nothing, and a consumer that
    // scores the model's own tokens must refuse the chat rather than score none of it (DR-780).
    bool generated_marked = true;
};

enum class RequestErrorKind : std::uint8_t {
    InvalidToolConstraint,
    InvalidGrammar,
    InvalidChoice,
    InvalidRegex,
    InvalidJsonSchema,
    UnsupportedJsonSchema,
    UnsatisfiableJsonSchema,
    ConstraintDeadEnd,
    ContextLengthExceeded,
    ThinkingBudgetCapacityInsufficient,
    MediaBudgetExceeded,
    InvalidMedia,
    Overloaded,
    QueueTimeout,
    Cancelled,
    Unavailable,
};

enum class RequestErrorSource : std::uint8_t { OutputConstraint, Tools };

// A prompt longer than the Engine's max_context. Counting stops at a bound past the limit, so
// prompt_tokens is exact only when `exact`; otherwise the prompt has more than prompt_tokens.
// With `vision`, the counts are the prompt's images and videos together (their vision tokens)
// against the processor's per-prompt vision budget: an aggregate overflow a client recovers from by
// compacting, as from a long prompt (a single item over Vision capacity stays MediaBudgetExceeded).
struct ContextLengthDetails {
    std::uint64_t prompt_tokens = 0;
    std::uint32_t max_context   = 0;
    bool exact                  = true;
    bool vision                 = false;
};

// The Engine is stopping and refuses a call it had not yet accepted (offline scoring): the shutdown, not a fault of
// the request or the model. Callers answer it as unavailable.
class EngineStopping final : public std::runtime_error {
public:
    explicit EngineStopping(const std::string& message) : std::runtime_error(message) {}
};

class RequestError final : public std::invalid_argument {
public:
    RequestError(RequestErrorKind kind, std::string message, std::string pointer = {},
                 RequestErrorSource source = RequestErrorSource::OutputConstraint)
        : std::invalid_argument(std::move(message)), kind_(kind), pointer_(std::move(pointer)),
          source_(source) {}

    // RequestErrorKind::ContextLengthExceeded with its counts.
    explicit RequestError(ContextLengthDetails details)
        : std::invalid_argument("prepared prompt has " + std::string(details.exact ? "" : "more than ") +
                                std::to_string(details.prompt_tokens) +
                                (details.vision ? " vision tokens, exceeding the prompt vision budget "
                                                : " tokens, exceeding Engine max_context ") +
                                std::to_string(details.max_context)),
          kind_(RequestErrorKind::ContextLengthExceeded), source_(RequestErrorSource::OutputConstraint),
          context_length_(details) {}

    [[nodiscard]] RequestErrorKind kind() const noexcept { return kind_; }

    [[nodiscard]] RequestErrorSource source() const noexcept { return source_; }

    [[nodiscard]] const std::string& pointer() const noexcept { return pointer_; }

    [[nodiscard]] const std::optional<ContextLengthDetails>& context_length() const noexcept {
        return context_length_;
    }

private:
    RequestErrorKind kind_;
    std::string pointer_;
    RequestErrorSource source_;
    std::optional<ContextLengthDetails> context_length_;
};

// A submitted image's or video's display size in pixels, before any Vision resizing.
struct MediaGeometry {
    std::int32_t width  = 0;
    std::int32_t height = 0;

    [[nodiscard]] friend bool operator==(MediaGeometry, MediaGeometry) noexcept = default;
};

// How Vision sizes an image, for a caller that renders images itself (PDF pages): an image whose sides are
// multiples of token_edge and whose area lies within [min_pixels, max_pixels] enters unresized, as
// (width / token_edge) * (height / token_edge) vision tokens. One prompt's images and videos hold at most
// prompt_tokens together. All zero without vision.
struct VisionImageBudget {
    std::uint64_t prompt_tokens = 0;
    std::uint32_t token_edge    = 0;
    std::uint64_t min_pixels    = 0;
    std::uint64_t max_pixels    = 0;
};

struct PromptSummary {
    bool starts_in_reasoning    = false;
    // The model may open reasoning in its output although the prompt does not start in it, whatever the request's
    // thinking options (Inkling 2: its thinking blocks open mid-turn, and its lowest effort still thinks), so the
    // turn's thinking controls (ThinkingControlOptions) apply to every request. False for the Qwen families, whose
    // prompts start in reasoning exactly when they think.
    bool opens_reasoning        = false;
    // Output positions a thinking budget needs past itself: what closes a thinking block the budget ends (the
    // frontend's control, --thinking-budget-message or its canonical one, and Inkling 2's block header) and one model
    // token after it. A budget that leaves the output limit fewer cannot be honoured: OutputSession's
    // validate_generation_capacity refuses it, so a server settles budgets with it (settle_thinking_budget).
    std::uint32_t thinking_close_tokens = 0;
    std::uint32_t prompt_tokens = 0;
    bool has_media              = false;
    // One entry per media item, in prompt order.
    std::vector<MediaGeometry> media;
};

struct PromptPreparationStats {
    double seconds                       = 0.0;
    double media_preprocess_seconds      = 0.0;
    double media_preprocess_work_seconds = 0.0;
    double tokenize_seconds              = 0.0;
    std::size_t media_items              = 0;
    std::size_t media_bytes              = 0;
    std::uint64_t raw_patches            = 0;
    std::uint64_t vision_tokens          = 0;
    std::size_t patch_bytes              = 0;
    std::size_t media_cache_hits         = 0;
    std::size_t media_cache_misses       = 0;
    std::size_t media_singleflight_waits = 0;
    std::size_t built_patch_bytes        = 0;
    std::size_t reused_patch_bytes       = 0;
    // Instruction turns whose role preparation lowered because the active chat template cannot
    // render them where they arrived (see ChatTemplateRoleSupport). 0 when the template renders
    // every instruction position it received.
    std::size_t instruction_role_lowerings = 0;
};

struct MediaCacheSummary {
    std::size_t capacity_bytes       = 0;
    std::size_t live_capacity_bytes  = 0;
    std::size_t retained_bytes       = 0;
    std::size_t live_bytes           = 0;
    std::size_t entries              = 0;
    std::size_t inflight             = 0;
    std::size_t queued_tasks         = 0;
    std::size_t active_tasks         = 0;
    std::uint32_t preprocess_threads = 0;
    std::uint64_t hits               = 0;
    std::uint64_t misses             = 0;
    std::uint64_t singleflight_waits = 0;
    std::uint64_t evictions          = 0;
    // Built media not retained: larger than the cache, or (rarely) its retention failed to allocate.
    std::uint64_t oversize_bypasses  = 0;
};

enum class FinishReason : std::uint8_t {
    None,
    OutputLimit,
    ContextCapacity,
    StopToken,
    StopString,
    Cancelled,
};

struct OutputDelta {
    OutputChannel channel = OutputChannel::Content;
    std::string text;
};

// One step of a tool call as the constrained tool route generates it (calls of free tool output
// arrive whole, in GenerationResult::tool_calls). A call's first delta names its tool; every delta
// carries the next bytes of its arguments JSON, and the call's last one is marked complete. A
// call's deltas concatenate to the arguments_json the result holds for it; a call cut by the output
// limit, the context or a cancellation never completes and stays out of the result.
struct ToolCallDelta {
    std::uint32_t index = 0; // the call's position among the turn's calls
    std::string name;        // the tool's name, on the call's first delta only
    std::string arguments;
    bool complete = false;
};

// Exact prompt accounting selected at admission. Streaming consumers receive this once before any
// OutputDelta, after the prefix choice and materialization reservation are committed and before
// transfer/prefill execution.
struct GenerationStart {
    PromptSummary prompt;
    std::uint32_t reused_prompt_tokens = 0;
};

// Cumulative prompt frontier published only after the corresponding Program work has completed.
// The Engine owns the request-relative clock and accounting; protocol adapters choose names and
// units for the wire representation.
struct PromptProgress {
    std::uint32_t total_prompt_tokens     = 0;
    std::uint32_t reused_prompt_tokens    = 0;
    std::uint32_t processed_prompt_tokens = 0;
    std::uint64_t elapsed_ns              = 0;
};

// Cumulative timing snapshot at one stable output-commit boundary. Generated tokens count model
// and Engine-injected tokens accepted into the sequence, independently of whether the Frontend has
// enough visible bytes to publish an OutputDelta for that boundary.
struct GenerationTimingObservation {
    std::uint32_t generated_tokens      = 0;
    std::uint64_t prompt_elapsed_ns     = 0;
    std::uint64_t generation_elapsed_ns = 0;
};

class OutputSink {
public:
    virtual ~OutputSink()                                   = default;
    virtual void start(GenerationStart start)               = 0;
    virtual void progress(PromptProgress progress)          = 0;
    virtual void timing(GenerationTimingObservation timing) = 0;
    virtual void publish(OutputDelta delta)                 = 0;
    // Published after the content that precedes the call, in generation order.
    virtual void tool_call(ToolCallDelta delta)             = 0;
};

enum class OutputConsumerMode : std::uint8_t {
    Aggregate,
    Streaming,
};

enum class GenerationSchedulingTransition : std::uint8_t {
    PauseStarted,
    Paused,
    RestoreStarted,
    Restored,
    ReplayComplete,
    RecoveryComplete,
    Terminal,
};

// A paused request recovers by Replay from the deepest state the prefix cache holds.
enum class GenerationRecoveryRoute : std::uint8_t { None, Replay };

// Sparse lifecycle observations captured by the Engine worker and delivered by wait() on the
// consumer thread. Counter deltas between boundaries, less the request's own deltas, measure
// other requests' completed work during recovery. Decode includes forced control tokens.
struct GenerationSchedulingObservation {
    GenerationSchedulingTransition transition = GenerationSchedulingTransition::PauseStarted;
    GenerationRecoveryRoute route             = GenerationRecoveryRoute::None;
    std::uint64_t engine_request_id           = 0;
    std::uint64_t steady_ns                   = 0;
    std::uint64_t elapsed_ns                  = 0;
    std::uint64_t preemption_index            = 0;
    std::uint64_t global_prefill_tokens       = 0;
    std::uint64_t global_decode_tokens        = 0;
    std::uint64_t global_replayed_tokens      = 0;
    std::uint64_t request_prefill_tokens      = 0;
    std::uint64_t request_decode_tokens       = 0;
    std::uint64_t request_replayed_tokens     = 0;
};

using GenerationSchedulingObserver = std::function<void(const GenerationSchedulingObservation&)>;

// Emitted once on the first accepted model/control token, delivered by wait() in either consumer
// mode. Submission elapsed includes queueing and binding; preparation is reported separately.
struct GenerationFirstTokenObservation {
    double prepare_seconds              = 0.0;
    double elapsed_since_submit_seconds = 0.0;
    double queue_wait_seconds           = 0.0;
};

using GenerationFirstTokenObserver = std::function<void(const GenerationFirstTokenObservation&)>;

// A request's latest position, for a live view of the requests in flight (a server's metrics). The
// Engine worker publishes it at admission, after each completed prefill unit and at each committed
// output, and keeps only the newest: wait() delivers it on the consumer thread, in either consumer
// mode, at its next wakeup (within about 10 ms), so a consumer sees the latest state rather than
// every step. Nothing is published before admission. processed_prompt_tokens counts the reused
// prefix, as PromptProgress does; generated_tokens counts accepted tokens, as
// GenerationTimingObservation does.
struct GenerationProgressObservation {
    // The Engine's request id (GenerationResult::engine_request_id, RequestMonitorEntry's).
    std::uint64_t engine_request_id       = 0;
    std::uint32_t prompt_tokens           = 0;
    std::uint32_t reused_prompt_tokens    = 0;
    std::uint32_t processed_prompt_tokens = 0;
    std::uint32_t generated_tokens        = 0;
};

using GenerationProgressObserver = std::function<void(const GenerationProgressObservation&)>;

// Observation affects only request publication. It never changes model execution, output
// semantics, scheduling, or cache selection. Live output timings and prompt progress require a
// Streaming consumer; phase timings and the scheduling, first-token and progress observers also
// support Aggregate consumers.
struct GenerationObservationOptions {
    bool phase_timings   = false;
    bool live_timings    = false;
    bool prompt_progress = false;
    // Optional for either consumer mode. No scheduling events are retained when unset.
    GenerationSchedulingObserver scheduling;
    GenerationFirstTokenObserver first_token;
    // Optional for either consumer mode; nothing is published when unset.
    GenerationProgressObserver progress;
};

class CancellationView {
public:
    CancellationView() = default;
    explicit CancellationView(std::function<bool()> requested);

    [[nodiscard]] bool requested() const;

private:
    std::function<bool()> requested_;
};

// Deadline and cancellation apply to all host-side prompt preparation work. Empty values mean
// unbounded preparation.
struct PreparationControl {
    std::chrono::steady_clock::time_point deadline;
    CancellationView cancellation;
};

// Request-stage wall timings retained for end-to-end latency/rate reporting. Prefill/decode are
// Program execution elapsed time and include Device completion waits: prefill is the prompt's calls
// and the commit of its first token, decode each later round's decode and commit calls (the Engine's
// work between them is not counted); total also includes queueing and other request lifetime. They
// are not Host-work phases. GenerationEngineTiming below is the direct, mutually-exclusive Host
// observation contract.
struct GenerationTimings {
    double prepare_seconds     = 0.0;
    double first_token_seconds = 0.0;
    double vision_seconds      = 0.0;
    double prefill_seconds     = 0.0;
    double decode_seconds      = 0.0;
    // decode_seconds with each compact-batch unit's elapsed time divided among the requests it
    // served. Unlike decode_seconds, summing it over concurrent requests counts each unit once, so
    // summed decode tokens over summed shares is aggregate decode throughput.
    double decode_share_seconds = 0.0;
    // Prompt wall time begins at the successful initial binding attempt and ends at the first
    // accepted output token. Generation spans the first through last accepted output token and
    // therefore has N-1 token intervals.
    double prompt_wall_seconds     = 0.0;
    double generation_wall_seconds = 0.0;
    // The longest wall time between two successive output commits (a speculative round commits several tokens at
    // once): the longest pause the consumer saw after its first token, a preemption's included. Observed with
    // phase timings, as generation_wall_seconds is; unset for fewer than two commits.
    std::optional<double> max_output_gap_seconds;
    double total_seconds           = 0.0;
    // Vision offload: duration and traffic of the encode window that streamed the vision tower
    // from system RAM through borrowed device memory.
    double vision_offload_window_seconds       = 0.0;
    double vision_offload_evict_seconds        = 0.0;
    double vision_offload_restore_seconds      = 0.0;
    std::uint64_t vision_offload_evicted_bytes = 0;
    std::uint64_t vision_offload_staged_bytes  = 0;
};

// Wall elapsed time directly observed in Engine-owned regions. "Exposed" values are latency
// exposure: every active request delayed by one compact-batch unit observes that unit's full
// elapsed time, so values from concurrent requests must not be summed. Device wait is reported
// separately from Host-active work.
struct GenerationEngineTiming {
    double queue_wait_seconds                    = 0.0;
    double engine_boundary_exposed_seconds       = 0.0;
    double program_submit_exposed_seconds        = 0.0;
    double program_post_exposed_seconds          = 0.0;
    double engine_commit_output_exposed_seconds  = 0.0;
    double engine_maintenance_exposed_seconds    = 0.0;
    double device_wait_exposed_seconds           = 0.0;
    double constraint_draft_wait_exposed_seconds = 0.0;
    double decode_host_exposed_seconds           = 0.0;
    double decode_device_wait_exposed_seconds    = 0.0;
    std::uint64_t prefill_units                  = 0;
    std::uint64_t decode_rounds                  = 0;
    std::uint64_t control_units                  = 0;
};

// Request-owned scheduling observations. Restore counters count completed restorations: a
// snapshot restore resumed from a prefix-cache snapshot at the paused frontier itself, a replay
// restore recomputed past the deepest cached state. A request paused before its first prefill
// chunk restores nothing and counts as neither. replayed_tokens counts tokens actually
// recomputed, including previously generated output; these tokens are separate from initial
// prompt prefill and delivered output. paused_ns covers pause preparation, waiting and binding
// restoration, excluding replay computation.
struct GenerationSchedulingStats {
    std::uint64_t preemptions       = 0;
    std::uint64_t snapshot_restores = 0;
    std::uint64_t replay_restores   = 0;
    std::uint64_t replayed_tokens   = 0;
    std::uint64_t paused_ns         = 0;
};

// Request-owned execution work. GPU stream intervals overlap Host submission and completion
// waits; they are evidence about Device work, not an additional wall-time component.
struct GenerationWorkTiming {
    double submit_seconds = 0.0;
    double wait_seconds   = 0.0;
    double post_seconds   = 0.0;
    double gpu_seconds    = 0.0;
};

// Frozen immediately before the first nonempty public output delta is published. This boundary
// differs from the first accepted model token and from the client's first HTTP output. Elapsed
// starts at Engine submission, excluding Frontend preparation. Initial queue, initial binding,
// paused time and the remaining resident interval partition this Engine wall time.
struct GenerationFirstOutputTiming {
    double elapsed_seconds         = 0.0;
    // From the binding's start, at the end of an Engine cycle, to its completion at the next cycle's start: it
    // includes the round the other lanes run in between (about 0.1 s at 100K-token contexts beside it), not only
    // the binding's own work.
    double initial_binding_seconds = 0.0;
    GenerationEngineTiming engine;
    GenerationWorkTiming prefill;
    GenerationWorkTiming replay;
    GenerationSchedulingStats scheduling;
    std::uint32_t computed_prefill_tokens = 0;
};

struct SpeculativeStats {
    SpeculativeBackend backend    = SpeculativeBackend::None;
    bool enabled                  = false;
    std::uint32_t draft_window    = 0;
    std::uint64_t rounds          = 0;
    std::uint64_t drafted_tokens  = 0;
    std::uint64_t accepted_tokens = 0;
    std::uint64_t fallback_steps  = 0;
    std::vector<std::uint64_t> accepted_per_position;
    // Qwen3.5-family MTP, DFlash and DFlash2: entry k-1 counts the all-neural rounds (fallback
    // steps excluded) that verified k drafts. Every one verifies the configured window (fewer near
    // the output limit) unless adaptive-mtp or adaptive-dflash chooses it per round. Empty for other
    // models.
    std::vector<std::uint64_t> rounds_by_draft_length;
    std::uint64_t ngram_rounds                  = 0;
    std::uint64_t ngram_drafted_tokens          = 0;
    std::uint64_t ngram_accepted_tokens         = 0;
    std::uint64_t ngram_archive_rounds          = 0;
    std::uint64_t ngram_archive_drafted_tokens  = 0;
    std::uint64_t ngram_archive_accepted_tokens = 0;
    // Tree-verified rounds, those whose accepted path left the main chain, and the drafts those
    // paths accepted after leaving it (what the main chain alone would not have accepted).
    std::uint64_t tree_rounds               = 0;
    std::uint64_t tree_side_rounds          = 0;
    std::uint64_t tree_side_accepted_tokens = 0;
    // N-gram trees (--ngram-tree-nodes): the rounds in which a copy row verified its sources' tree (part
    // of ngram_rounds), those whose accepted path left the main chain (the best source's copy) for another
    // source, and the drafts those paths accepted after leaving it.
    std::uint64_t ngram_tree_rounds               = 0;
    std::uint64_t ngram_tree_side_rounds          = 0;
    std::uint64_t ngram_tree_side_accepted_tokens = 0;
    // Every verified round in order (fallback steps excluded): the drafts it verified, how many it
    // accepted and whether they were n-gram (copy) drafts. Qwen3.5-family MTP and DFlash rounds and
    // Qwen3.8-Flash-Next rounds; empty for other models.
    struct RoundStep {
        std::uint16_t drafted  = 0;
        std::uint16_t accepted = 0;
        bool ngram             = false;
    };
    std::vector<RoundStep> round_steps;
};

struct ThinkingBudgetStats {
    std::optional<std::uint32_t> configured_budget;
    // Model-origin tokens accepted while capped thinking remained open.
    std::uint32_t model_thinking_tokens = 0;
    // Complete tokenizer-derived target-control suffix committed by Engine.
    std::uint32_t injected_tokens = 0;
    bool applied                  = false;
    // The reasoning-loop guard fired: after this many model-origin thinking tokens, at this
    // repeated-passage coverage (ThinkingControlOptions::loop decided the action). loop_run_on_chars is
    // the hyphen-joined run-on that fired it, in characters, or 0 when repeated passages or a periodic
    // tail did.
    bool loop_detected               = false;
    std::uint32_t loop_thinking_tokens = 0;
    float loop_coverage              = 0.0F;
    std::uint32_t loop_run_on_chars  = 0;
};

enum class ConstraintCacheAccess : std::uint8_t { Hit, Built, Waited };
enum class ConstraintOutputBranch : std::uint8_t { Undecided, Content, Tools };

// State describes the committed output language, including an assistant continuation prefix.
// Work includes speculative lookahead that was subsequently rolled back. Times are subintervals
// of existing request timings, not extra latency to add to them.
struct ConstraintObservation {
    ConstraintOutputBranch branch   = ConstraintOutputBranch::Undecided;
    bool complete                   = false;
    bool terminated                 = false;
    // The request's grammars (a Qwen tool request's: its values grammar and its JSON answer's, Hit with neither):
    // Built when one was built, else Waited when one waited for another request's compile.
    ConstraintCacheAccess cache     = ConstraintCacheAccess::Hit;
    bool timings_collected          = false;
    double prepare_seconds          = 0.0;
    // A new grammar's token-mask compile when it ran beside the prefill (not part of prepare; with a
    // values grammar, the longer of the two), and how long the request's first mask waited for them.
    double compile_seconds          = 0.0;
    double wait_seconds             = 0.0;
    double mask_seconds             = 0.0;
    double matcher_seconds          = 0.0;
    std::uint64_t mask_positions    = 0;
    std::uint64_t mask_upload_bytes = 0;
};

// A root start, or a prefix-cache snapshot: a previous generation's endpoint, or a prefill tap.
enum class PrefixReusePath : std::uint8_t {
    Root,
    HybridEndpoint,
    HybridSnapshot,
};

enum class AdmissionFallbackReason : std::uint8_t {
    None,
    SourceInvalid,
    CapacityLimit,
    IsolatedCapacity,
};

struct GenerationAdmissionStats {
    std::uint32_t preferred_reused_tokens = 0;
    // Subset of initial queue wait, not additional TTFT: the time from the request's first source quote to its
    // binding. A request is quoted only once a lane is free for it, so waiting for a lane is not in it.
    double source_wait_seconds              = 0.0;
    AdmissionFallbackReason fallback_reason = AdmissionFallbackReason::None;
};

struct NgramArchiveStats {
    bool enabled              = false;
    bool bound                = false;
    bool published            = false;
    std::uint64_t generation  = 0;
    std::size_t sources       = 0;
    std::size_t session_bytes = 0;
    std::size_t total_bytes   = 0;
    // Effective seed after request-domain separation; archive state is also needed for replay.
    std::optional<std::uint64_t> sampling_seed;
};

// The next-token distribution after the whole prompt, read before the first output token.
struct PromptReadout {
    // log p(readout_tokens[i] | prompt) over the model's public tokens, in request order.
    std::vector<float> logprobs;
    // The unrestricted most probable next token and its log-probability.
    TokenId top_token = 0;
    float top_logprob = 0.0F;
};

// Offloaded experts (Qwen3.8-Flash-Next, Qwen3.5-122B-A10B): the routed-expert lookups, and those its VRAM expert
// cache served, during one request's interval (the engine's counters read at the request's start and end). With one
// lane in use that is the request's own; with several lanes each request's interval includes the others' lookups.
// A diagnostic: it drives no scheduling.
struct ExpertCacheStats {
    std::uint64_t routed = 0;
    std::uint64_t hits   = 0;
    // Of those, the lookups of decode and verification rounds.
    std::uint64_t decode_routed = 0;
    std::uint64_t decode_hits   = 0;
};

// An offloaded-expert model (Qwen3.8-Flash-Next, Qwen3.5-122B-A10B): the VRAM expert cache's
// cumulative counters since startup and its current size (RuntimeStats::expert_cache, exported by
// /metrics). Absent for models without one.
struct ExpertCacheTotals {
    std::uint32_t frames     = 0; // frames backed now, one routed expert each
    std::uint64_t routed     = 0; // routed (layer, expert) uses
    std::uint64_t hits       = 0; // of those, served from a frame
    std::uint64_t promotions = 0; // experts copied into frames by the cache policy
    std::uint64_t landed     = 0; // staged misses adopted into frames
    std::uint64_t duplicate_landings = 0; // live staged copies already loading or resident in another frame
    std::uint64_t cpu_served = 0; // misses computed by the CPU expert team
};

// --dynamic-ablation on (docs/ablate.md): a request's refusal-gate decision. The gate scores each of the prompt's user
// turns at its end on the stock model (an agent's tool turns follow the user turn they serve); `score` is the highest,
// and the request ran with the sidecar's cut when it reached the threshold of the request's form, one turn that does
// keeping the conversation cut. It prefilled `cut_prefill_tokens` prompt positions again with the cut (the prompt past
// the cut state the prefix cache held, each position once: a resume's rebuild within that pass is not counted again),
// after `stock_prefill_tokens` positions of a stock pass past its reused prefix, up to the turn that cut it (none when
// the conversation's earlier turn cut it at admission, so its one pass is the cut's). The request's
// computed_prefill_tokens counts the prompt once, as the cut pass completed it; the server's prefill counters count both
// passes. A probe that read a non-finite hidden state adds nothing (and warns); a request whose every turn did reports a
// NaN score and runs stock.
struct AblationGateDecision {
    double score                       = 0.0; // the highest score of the prompt's user turns (NaN: none finite)
    double threshold                   = 0.0;
    bool cut                           = false;
    std::uint32_t cut_prefill_tokens   = 0;
    std::uint32_t stock_prefill_tokens = 0; // 0 for a stock request
    // The first user turn whose score reached the threshold (by its index among the prompt's user messages, 0 the
    // first): none for a stock request, and for a cut one whose earlier turns the decision table no longer holds.
    std::optional<std::uint32_t> turn;
};

struct GenerationResult {
    // Unique within this Engine instance; diagnostic correlation only.
    std::uint64_t engine_request_id = 0;
    PromptSummary prompt;
    std::vector<TokenId> generated_token_ids;
    std::string content;
    std::string reasoning;
    std::vector<GeneratedToolCall> tool_calls;
    ToolCallParseDiagnostics tool_call_parse;
    std::uint32_t reasoning_tokens = 0;
    FinishReason finish_reason     = FinishReason::None;
    std::optional<std::string> matched_stop_string;
    std::uint32_t reused_prompt_tokens = 0;
    // Completed initial prefill, excluding cached tokens and separately counted replay work.
    std::uint32_t computed_prefill_tokens = 0;
    PrefixReusePath prefix_reuse_path     = PrefixReusePath::Root;
    // With the prefix cache: the longest prompt prefix it held as full blocks at admission, whether a
    // snapshot made it reusable or not. Above reused_prompt_tokens, the blocks were there but no state
    // to resume from them was (an evicted or unsaved snapshot), so the rest was prefilled again.
    std::uint32_t cached_block_tokens = 0;
    GenerationTimings timings;
    GenerationEngineTiming engine_timing;
    GenerationSchedulingStats scheduling;
    GenerationAdmissionStats admission;
    std::optional<GenerationFirstOutputTiming> first_output_timing;
    SpeculativeStats speculative;
    NgramArchiveStats ngram_archive;
    ThinkingBudgetStats thinking;
    // Present for models that cache routed experts in VRAM (Qwen3.8-Flash-Next, Qwen3.5-122B-A10B)
    // and requests that finished normally.
    std::optional<ExpertCacheStats> expert_cache;
    // With the prefix cache, for a request that finished normally: the prompt tokens past its reused
    // prefix whose state its snapshots made reusable for a later request (Anthropic's
    // cache_creation_input_tokens). Absent without the cache or for a prompt that does not publish.
    std::optional<std::uint32_t> cache_created_prompt_tokens;
    // Present exactly when the request named readout tokens and its prompt completed.
    std::optional<PromptReadout> readout;
    // One entry per generated token of a constrained request, in output order.
    std::vector<ConstrainedDraw> constrained_draws;
    std::optional<ConstraintObservation> constraint;
    // --dynamic-ablation on: the request's gate decision; absent without the option, for a prompt the gate does not
    // read (raw tokens) and for a request that ended before its probe.
    std::optional<AblationGateDecision> ablation_gate;
};

struct ArenaMemorySummary {
    std::size_t capacity_bytes  = 0;
    std::size_t used_bytes      = 0;
    std::size_t peak_used_bytes = 0;
};

// Logical regions within the one physical workspace allocation. These byte values describe
// layout and live extents and must not be added to workspace.capacity_bytes.
struct VisionWorkspaceMemorySummary {
    std::uint32_t aggregate_prompt_tokens = 0;
    std::uint32_t max_item_tokens         = 0;
    std::size_t general_capacity_bytes    = 0;
    std::size_t encode_peak_bytes         = 0;
    std::size_t handoff_offset_bytes      = 0;
    std::size_t handoff_capacity_bytes    = 0;
    std::size_t handoff_active_bytes      = 0;
    std::size_t handoff_peak_bytes        = 0;
};

// Most tokens Engine::score_tokens returns per scored position for each distribution output.
inline constexpr std::uint32_t kMaximumScoreTopTokens = 256;

// Distribution outputs of Engine::score_tokens beyond every target token's log-probability. All
// log-probabilities are over the model's public tokens.
struct ScoreOptions {
    // The top_k most probable tokens of every scored position, in [0,kMaximumScoreTopTokens].
    std::uint32_t top_k = 0;
    // The log-probabilities of candidates_per_position given tokens at every scored position, in
    // [0,kMaximumScoreTopTokens]: candidates holds them position-major (scored positions x
    // candidates_per_position). Every candidate must be a public token: the call is refused otherwise
    // (std::invalid_argument, before any forward, on every family).
    std::uint32_t candidates_per_position = 0;
    std::vector<TokenId> candidates;
    // Scored positions (0-based within the scored range, strictly ascending, at most
    // kMaximumScoreLogitPositions) whose whole logits vector ScoreResult::logits returns, for exact
    // comparisons (IQS-2 reference conformance).
    std::vector<std::uint32_t> logits_positions;
    // Every layer's hidden state at the last prompt token (the position before first_target, whose next-token
    // distribution is scored position 0): ScoreResult::hidden_states (tools/ablate's capture). Not on the lossless
    // route.
    bool prompt_hidden_states = false;
    // With prompt_hidden_states on a templated prompt: the hidden states at the end of the prompt's last user message
    // (the Qwen templates' <|im_end|> or Nano's [/INST]). A prompt without a closed user message is refused.
    bool hidden_states_at_last_user_end = false;
    // Only the most probable token of every scored position (equal logits: the lowest id), found on the device, in
    // ScoreResult::top_ids (one a position, logprobs and top_logprobs empty): a token-frequency measurement over
    // millions of positions (tools/freq_corpus). Excludes top_k, candidates and logits_positions.
    bool argmax_only = false;
    // The prompt part (tokens before first_target) is a chat template's rendering (/v1/score's apply_chat_template):
    // under --dynamic-ablation on Inkling 2's gate reads the end of each of its user messages and decides whether the
    // window is scored with the sidecar's cut (ScoreResult::ablation_gate). A raw prompt, and every prompt on the Qwen
    // models (whose scoring Engines run no gate), is scored on the stock model.
    // `prompt_thinking`: the rendering's thinking switch (the gate's threshold for that form).
    bool prompt_templated = false;
    bool prompt_thinking  = false;
};

inline constexpr std::uint32_t kMaximumScoreLogitPositions = 256;

struct ScoreResult {
    // log p(tokens[i] | tokens[0..i)) for every scored position i.
    std::vector<float> logprobs;
    // Position-major (scored positions x top_k): most probable first, equal logits by ascending
    // token id.
    std::vector<TokenId> top_ids;
    std::vector<float> top_logprobs;
    // Position-major (scored positions x candidates_per_position), in the candidates' order.
    std::vector<float> candidate_logprobs;
    // One vocabulary-sized row per ScoreOptions::logits_positions entry, in that order: the FP32 logits
    // as scoring computed them.
    std::vector<float> logits;
    // ScoreOptions::prompt_hidden_states: [layers][hidden_size], layer-major, the BF16 values widened exactly. Row L
    // is the hidden state layer L hands on at the last prompt token: on Qwen3.5 the residual after layer L; on
    // Qwen3.8-Flash-Next (four hyper-connection streams) layer L + 1's mixer input, and for the last layer its MoE
    // input; on Inkling 2 the residual after physical layer L on its last visit (a core layer's on the third pass); on Muse
    // Glimmer 1.5 the residual after layer L.
    // Empty otherwise.
    std::vector<float> hidden_states;
    std::uint32_t hidden_state_layers = 0; // hidden_states' rows (0 when empty)
    // --dynamic-ablation on, a templated prompt (ScoreOptions::prompt_templated): its gate decision; with cut true
    // every value above is the cut model's.
    std::optional<AblationGateDecision> ablation_gate;
};

// Offloaded routed experts (Qwen3.5-122B-A10B): the VRAM expert cache's frames now and at startup,
// the staging slots misses are copied through, and the host RAM holding expert records (with the SSD
// tier the rest are read from the artifact on use).
struct ExpertCacheMemorySummary {
    std::uint32_t frames         = 0;
    std::uint32_t startup_frames = 0;
    std::uint64_t routed_experts = 0; // layers x experts
    std::uint64_t frame_bytes    = 0; // one frame
    std::uint64_t staging_bytes  = 0;
    bool ssd_tier                = false;
    std::uint64_t host_ram_bytes = 0;
    // An elastic text KV (it grows from the frames): its backed and total pages and the device bytes
    // mapped for them now; 0 pages when the KV is a fixed part of the sequence memory.
    std::uint32_t kv_backed_pages   = 0;
    std::uint32_t kv_capacity_pages = 0;
    std::uint64_t kv_backed_bytes   = 0;
};

// The memory a Program holds now, by category (RuntimeStats::memory; serving.md, the JSON telemetry's `memory`).
// Each figure is what is allocated (reserved, which is what the OS counts as used); the `*_used` figures are the
// occupied share inside a part. The parts of one kind never overlap. The CUDA context, the driver's own allocations
// and buffers no part names are not counted: the process's own usage less the parts.
struct MemoryUsage {
    struct Device {
        std::uint64_t weights       = 0; // the model's device weights, the drafter's excepted
        std::uint64_t drafter       = 0; // a separate drafter's weights, and the drafters' columns, rings and pools
        std::uint64_t adapter       = 0; // a LoRA adapter's factors (--lora; its per-call U is in `workspace`) and an
                                         // ablation sidecar's direction (--ablate)
        std::uint64_t experts       = 0; // the VRAM expert cache's frames that hold experts
        std::uint32_t expert_frames = 0;
        std::uint64_t kv            = 0; // the KV cache's backed pages and tables, less `prefix`'s pages
        std::uint64_t kv_used       = 0; // of them, pages holding requests' tokens
        std::uint64_t mtp_kv        = 0; // the MTP drafter's own KV page pool (Qwen3.5 with --spec mtp), not in `kv`
        std::uint64_t state         = 0; // recurrent (GDN) state, per-request rows and records, call inputs and outputs
        std::uint64_t prefix        = 0; // the prefix cache's device snapshots and the KV pages only it holds
        std::uint64_t workspace     = 0; // activation workspace, with frames the expert cache lends to prefill and vision
        std::uint64_t cuda_graphs   = 0; // CUDA Graph executables (measured when they were prepared)
        // Device memory the start planned for the Program and the Program did not allocate (its plan's CUDA graph
        // allowance and estimates beyond what it took): kept for its later allocations, free on the device meanwhile.
        // Inkling 2 reports it; 0 elsewhere.
        std::uint64_t reserved      = 0;
        std::uint64_t staging       = 0; // copy staging and tables (expert misses, the expert cache's tables)
    } device;
    struct Host {
        std::uint64_t experts        = 0; // expert records in RAM
        std::uint64_t expert_records = 0;
        std::uint64_t prefix         = 0; // the prefix cache's Host tier
        std::uint64_t prefix_used    = 0; // of it, slabs holding entries
        std::uint64_t weights        = 0; // weights kept in RAM (pinned mirrors and escapes, the embedding, a vision tower)
        std::uint64_t ngram          = 0; // the Qwen4 family's n-gram table in RAM, or its row cache
        std::uint64_t ngram_used     = 0; // of it, the rows it holds (all of a table in RAM; a row cache's filled slots)
        std::uint64_t ngram_archive  = 0; // the n-gram drafter's conversation archive (--ngram-archive-mib)
        std::uint64_t staging        = 0; // pinned staging buffers
    } host;
    struct Ssd {
        std::uint64_t prefix         = 0; // the prefix cache's SSD tier file
        std::uint64_t prefix_used    = 0;
        std::uint64_t experts        = 0; // expert records read from the artifact on use (not in RAM)
        std::uint64_t expert_records = 0;
        // The n-gram table's rows read from its volume on use (--ngram-residency volume): the table less the rows its
        // RAM row cache holds. 0 when the table is in RAM.
        std::uint64_t ngram = 0;
    } ssd;
    std::uint64_t vram_headroom = 0; // device memory the Engine keeps free for the display and other programs
};

// One reading of the Engine's device memory (Engine::device_memory): the card's total and free bytes (cudaMemGetInfo;
// under a Windows video-memory budget past it, or with several devices, the budget less this process's use) and,
// where the OS reports them (Windows WDDM, WSL2), this process's own use of the device's memory and of the system
// memory it page-locked for the device.
struct DeviceMemoryReading {
    std::uint64_t total_bytes = 0;
    std::uint64_t free_bytes  = 0;
    std::optional<std::uint64_t> process_bytes;
    std::optional<std::uint64_t> process_pinned_bytes;
};

struct MemorySummary {
    int device                                = 0;
    std::uint32_t max_context                 = 0;
    KvCapacityMode kv_capacity_mode           = KvCapacityMode::Explicit;
    std::uint32_t kv_capacity                 = 0; // Resolved page-aligned Main KV capacity.
    std::uint32_t kv_capacity_page_groups     = 0;
    std::uint32_t kv_capacity_max_page_groups = 0;
    KvCacheStorage kv_cache                   = KvCacheStorage::BFloat16;
    ArenaMemorySummary weights;
    // Beside the weights' arena: the DFlash2 drafter's proposal-head screen, and a LoRA adapter's factors (--lora).
    std::size_t draft_screen_bytes = 0;
    std::size_t adapter_bytes      = 0;
    ArenaMemorySummary sequence;
    ArenaMemorySummary workspace;
    std::optional<VisionWorkspaceMemorySummary> vision_workspace;
    std::size_t minimum_runtime_reservation_bytes = 0;
    std::size_t kv_capacity_increment_bytes       = 0;
    std::size_t runtime_reservation_bytes         = 0;
    std::size_t available_after_weights_bytes     = 0;
    std::size_t available_after_startup_bytes     = 0;
    std::size_t vram_headroom_bytes               = 0;
    std::size_t planned_slack_bytes               = 0;
    std::size_t workspace_logical_peak_bytes      = 0;
    // The CUDA Graph memory the KV sizing set aside. Qwen4 with resident experts and a topped-up pool
    // (--kv-capacity auto): the startup capture's measured bytes plus the reserve kept for the graphs not yet captured.
    std::size_t cuda_graph_allowance_bytes        = 0;
    // Device memory CUDA Graph preparation actually took at startup (instantiating, uploading and
    // launching every executable), in the driver's allocation granularity: Qwen3.5 reads this
    // process's own device memory where the OS reports it (Windows, WSL2) and free memory before
    // minus after elsewhere; Qwen3.8-Flash-Next reads free memory. 0 without CUDA Graphs, and also
    // when the graphs fit in memory the driver already held (StartupPhase::CudaGraphPrepare reports
    // the preparation itself).
    std::size_t cuda_graph_measured_bytes         = 0;
    // The graphs past cuda_graph_allowance_bytes take device memory back from an elastic expert-frame pool (Qwen3.8-
    // Flash-Next: a fixed 128 MiB reserve, the frames shrinking by chunks for the rest, by design), so a measured
    // figure above the allowance is not a shortfall.
    bool cuda_graph_excess_absorbed               = false;
    std::size_t kv_payload_bytes                  = 0;
    // With offloaded experts (beside runtime_reservation_bytes, which excludes them). A Qwen4-35B-A3B start that
    // keeps its routed experts resident reports one too, of 0 frames.
    std::optional<ExpertCacheMemorySummary> expert_cache;
};

// Engine::plan's device: the free memory it planned against is read live, so another process's use
// counts as used.
struct EnginePlanGpu {
    std::string name;
    std::uint64_t total_bytes = 0;
    std::uint64_t free_bytes  = 0;
    // The OS's video-memory budget for this process (Windows WDDM), when it reports one.
    std::optional<std::uint64_t> budget_bytes;
};

// Why the KV reservation beside the weights does not fit (the Qwen3.5 family's sizing): the reservation the start needs
// (the minimum one for an automatic capacity, the requested one for an explicit capacity), the automatic headroom it
// keeps free, and the device memory left after the weights.
struct EnginePlanShortfall {
    std::uint64_t required_bytes  = 0;
    std::uint64_t headroom_bytes  = 0;
    std::uint64_t available_bytes = 0;
};

// Engine::plan's device memory. Empty optionals are quantities the architecture does not have.
struct EnginePlanVram {
    // The dense weights' device arena (with offloaded experts: everything but the routed experts).
    std::uint64_t weights_bytes = 0;
    // The KV cache's payload and token capacity as the start would size them (0 when nothing fits).
    std::uint64_t kv_bytes  = 0;
    std::uint32_t kv_tokens = 0;
    // A KV cache a start sizes once its CUDA graphs are captured (Qwen4 resident experts, --kv-capacity auto): kv_tokens
    // and kv_bytes are its floor, which the fit counts, and this the most tokens it can reach (the graph reserve's
    // unspent part backing pages). Empty elsewhere: kv_tokens is the start's.
    std::optional<std::uint32_t> kv_tokens_max;
    // An elastic KV pool (Qwen4 with offloaded experts, no --kv-top-up): kv_bytes is the pool at --max-context, the
    // ceiling it can grow to by borrowing from the expert cache, while the start maps only this (the base pages, what
    // planned_bytes counts). Empty elsewhere: kv_bytes is what the start maps.
    std::optional<std::uint64_t> kv_mapped_bytes;
    // The least device memory the Program needs beside the weights at these options (its persistent
    // buffers, the smallest KV a start accepts, its workspace and CUDA Graph allowance).
    std::uint64_t minimum_reservation_bytes = 0;
    // Qwen3.5 family: each further KV page group's bytes and tokens (the capacity curve's slope).
    std::optional<std::uint64_t> bytes_per_page_group;
    std::optional<std::uint32_t> page_group_tokens;
    std::optional<std::uint64_t> workspace_bytes;
    std::optional<std::uint64_t> graph_allowance_bytes;
    // Offloaded experts: the VRAM expert cache's frames and bytes.
    std::optional<std::uint64_t> expert_cache_bytes;
    std::optional<std::uint32_t> expert_frames;
    // Beside the weights' arena: the DFlash2 drafter's proposal-head screen (Qwen3.5 family), and the adapters, a
    // LoRA adapter's factors (--lora, Qwen3.5 dense) and an ablation sidecar's direction (--ablate, every model); their
    // per-call workspace is in workspace_bytes. Empty when the start has none.
    std::optional<std::uint64_t> draft_screen_bytes;
    // --spec dspine's head-write table (the drafter's rank x the vocabulary in BF16), read every round (DR-581).
    std::optional<std::uint64_t> dspine_head_write_bytes;
    std::optional<std::uint64_t> adapter_bytes;
    // Left free for the display and other programs (--vram-headroom-mib or the automatic headroom).
    std::uint64_t headroom_bytes = 0;
    // Everything planned on the device (weights, the draft screen, the adapter, the Program's reservation, expert
    // frames), and what the free memory leaves beside it and the headroom (0 when it does not fit).
    std::uint64_t planned_bytes = 0;
    std::uint64_t left_bytes    = 0;
    // Set when the plan does not fit because the KV reservation does not (resolve_kv_capacity's refusal).
    std::optional<EnginePlanShortfall> shortfall;
};

enum class EnginePlanExpertTier : std::uint8_t {
    // No routed expert is read from the artifact: every one is in RAM, or with the exclusive RAM
    // layout in RAM or in the VRAM expert cache.
    Full,
    Ssd, // RAM holds part of the experts; the rest is read from the artifact on use
};

// Engine::plan's Host memory.
struct EnginePlanRam {
    std::uint64_t total_bytes     = 0;
    std::uint64_t available_bytes = 0;
    // The reserve left free for the system (--ram-free-mib).
    std::uint64_t ram_free_bytes = 0;
    // Offloaded experts: the RAM the routed experts take.
    std::optional<std::uint64_t> experts_bytes;
    // The weights the load pins in RAM (offloaded experts, the token embedding, an offloaded vision
    // tower and the pinned mirror of the device weights its window evicts); empty when it pins none.
    std::optional<std::uint64_t> pinned_bytes;
    // The prefix cache's Host tier; empty without the prefix cache.
    std::optional<std::uint64_t> host_context_bytes;
    // Qwen3.8-Flash-Next's n-gram table: its bytes in RAM (the whole table, or the row cache of a table
    // read from its volume) and where it is read from.
    std::optional<std::uint64_t> ngram_bytes;
    std::optional<NgramResidency> ngram_residency; // Ram or Volume once resolved
    std::optional<EnginePlanExpertTier> tier;
    // Offloaded experts: the RAM layout the start takes (--expert-ram-layout, or the model's default).
    std::optional<ExpertRamLayout> expert_ram_layout;
    // Everything planned in RAM, and what available memory leaves beside it and the reserve.
    std::uint64_t planned_bytes = 0;
    std::uint64_t left_bytes    = 0;
};

// Counts only the BF16 elements actually converted, excluding unchanged
// prefixes and alignment gaps. Encoded bytes include scales. The Q8
// head is separate from the Q8 projections. Plans have no elapsed time.
struct WeightConversionSummary {
    std::string weight_set;
    std::uint64_t matrices = 0;
    std::uint64_t mxfp8_parameters = 0;
    std::uint64_t q8_projection_parameters = 0;
    std::uint64_t q8_head_parameters = 0;
    std::uint64_t bf16_bytes = 0;
    std::uint64_t encoded_bytes = 0;
    std::optional<double> seconds;
};

// Engine::plan: the Engine's startup sizing of a set of options on this machine, made as a start
// makes it (the same option checks, RAM ledger, VRAM checks and capacity curves) but without reading
// the weights into device or pinned memory or allocating the Program, its KV cache, workspace,
// expert frames or CUDA Graphs. What a start measures only once those exist (the free memory after
// the weights, the CUDA Graphs' actual cost, the expert frames of a Qwen3.5 model with offloaded
// experts) is estimated from the plan.
struct EnginePlan {
    // Whether a start would pass its memory checks now; `error` holds the refusing check's own
    // message otherwise.
    bool fits = true;
    std::string error;
    std::string architecture;
    EnginePlanGpu gpu;
    EnginePlanVram vram;
    EnginePlanRam ram;
    std::optional<WeightConversionSummary> weights_converted_at_load; // Mistral 5, including zero for exact
    // The largest --max-context whose smallest reservation (and for Qwen3.8-Flash-Next, one expert
    // frame) fits beside the weights with the other options as given; empty when not computed.
    std::optional<std::uint32_t> max_context;
};

// A count and total of durations, and the longest since Engine::reset_execution_maxima().
struct DurationCounter {
    std::uint64_t count    = 0;
    std::uint64_t total_ns = 0;
    std::uint64_t max_ns   = 0;

    void add(std::uint64_t ns) noexcept {
        ++count;
        total_ns += ns;
        if (ns > max_ns) { max_ns = ns; }
    }
};

// The Engine worker's execution units by kind, each from its call to its return (Host work and
// Device waits together): the maximum shows stalls the totals hide, and decode_by_batch[b - 1]
// (decode rounds of b rows) the cost of the batch size.
struct RuntimeExecutionLatency {
    DurationCounter prefill; // one prefill step of a request
    DurationCounter replay;  // one Replay step
    DurationCounter control; // one control batch
    DurationCounter decode;  // one decode round
    std::array<DurationCounter, kMaximumConcurrency> decode_by_batch;
};

// Worker-owned monotonic nanosecond counters. Top-level Host phases are mutually exclusive;
// device_wait_ns is blocked wall time and is intentionally excluded from their sum. Detail values
// are subsets of a top-level phase and must not be added to Host-active time again.
struct RuntimeHostWorkStats {
    std::uint64_t engine_boundary_ns       = 0;
    std::uint64_t program_submit_ns        = 0;
    std::uint64_t program_post_ns          = 0;
    std::uint64_t engine_commit_output_ns  = 0;
    std::uint64_t engine_maintenance_ns    = 0;
    std::uint64_t device_wait_ns           = 0;
    std::uint64_t constraint_draft_wait_ns = 0;

    std::uint64_t decode_host_ns         = 0;
    std::uint64_t decode_device_wait_ns  = 0;
    std::uint64_t prefill_host_ns        = 0;
    std::uint64_t prefill_device_wait_ns = 0;
    std::uint64_t control_host_ns        = 0;
    std::uint64_t control_device_wait_ns = 0;
    std::uint64_t prefill_units          = 0;
    std::uint64_t control_units          = 0;

    std::uint64_t stats_publication_ns          = 0;
    std::uint64_t stats_publication_invocations = 0;
    // Prefill units (of prefill_units) that ran in another lane's prompt call: a prefill group's companions
    // (engine-architecture "Prefill order"; Inkling 2).
    std::uint64_t prefill_shared_units = 0;
};

// Monotonic execution counters, boundary-consistent current gauges, and explicitly named last
// decision observations. Consumers derive interval counters by subtracting two snapshots. A finished
// request's counters are in the snapshot before its result is returned.
struct RuntimeStats {
    RuntimeHostWorkStats host_work;
    RuntimeExecutionLatency execution;
    // Full prompt counted once when initial binding succeeds; includes reused tokens.
    std::uint64_t prompt_tokens = 0;
    // All committed output tokens, including the first token and Engine-injected control tokens.
    std::uint64_t generated_tokens = 0;
    // Native verification work, using the same acceptance semantics as SpeculativeStats.
    std::uint64_t speculative_rounds          = 0;
    std::uint64_t speculative_draft_tokens    = 0;
    std::uint64_t speculative_accepted_tokens = 0;
    std::uint64_t speculative_fallback_steps  = 0;
    // Initial prompt tokens evaluated by prefill. Reused prefix-cache tokens and replay
    // recomputation are excluded; replayed_tokens separately counts that additional model work.
    // --dynamic-ablation: a request the gate cut counts both passes (its stock pass, and its cut
    // pass's every position, those of the stock pass's reused prefix included).
    std::uint64_t computed_prefill_tokens = 0;
    // Tokens committed by decode rounds; the first token emitted by prefill is excluded.
    std::uint64_t committed_decode_tokens = 0;
    // --dynamic-ablation on: finished requests whose gate was read, and those of them it sent to the cut.
    std::uint64_t ablation_gate_probes = 0;
    std::uint64_t ablation_gate_cuts   = 0;
    // Decode batch executions and the sum of their batch sizes.
    std::uint64_t decode_rounds             = 0;
    std::uint64_t decode_row_rounds         = 0;
    std::uint32_t running_requests          = 0;
    std::uint32_t prefilling_requests       = 0;
    std::uint32_t decode_ready_requests     = 0;
    std::uint32_t waiting_requests          = 0;
    std::uint32_t paused_requests           = 0;
    std::uint32_t replaying_requests        = 0;
    std::uint32_t materializing_requests    = 0;
    std::uint32_t terminal_pending_requests = 0;
    // The Engine request holding the service turn (the request every unit waits on while it cannot
    // run; 0 when no request holds it), and how long the Engine has had requests and made no
    // progress: no unit, control row or context transaction completed (0 while it progresses or is
    // idle). A Warning names the scheduler state once that passes 30 s.
    std::uint64_t progress_owner_request_id = 0;
    double no_progress_seconds              = 0.0;
    // Stalls the Engine healed after two minutes by failing the running and paused requests (cumulative).
    std::uint64_t no_progress_recoveries = 0;
    // Units that ran out of device memory, recovered by failing the running and paused requests while the
    // Engine kept serving (cumulative).
    std::uint64_t device_memory_recoveries = 0;
    // Units whose workspace arena was too small for them (a plan that missed an allocation, ArenaExhausted),
    // recovered the same way (cumulative). Any is a defect to report.
    std::uint64_t workspace_overflow_recoveries = 0;
    std::uint64_t preemptions               = 0;
    std::uint64_t snapshot_restores         = 0;
    std::uint64_t replay_restores           = 0;
    std::uint64_t replayed_tokens           = 0;

    // Initial bindings from the root and from a prefix-cache snapshot.
    std::uint64_t root_selections               = 0;
    std::uint64_t prefix_selections             = 0;
    std::uint64_t reused_prompt_tokens          = 0;
    std::uint32_t last_selected_frontier_tokens = 0;

    // StateImage copies from a snapshot into a lane (state_forks; at initial binding too:
    // materialization_state_forks), Host snapshot restores and private partial-tail page copies.
    std::uint64_t state_forks                 = 0;
    std::uint64_t materialization_state_forks = 0;
    std::uint64_t state_restores              = 0;
    std::uint64_t partial_tail_cow_pages      = 0;

    std::uint32_t device_state_occupied_slots      = 0;
    std::uint32_t device_main_kv_occupied_pages    = 0;
    std::uint32_t device_backend_kv_occupied_pages = 0;

    // The VRAM expert cache of an offloaded-expert model (including Mistral 5 generation);
    // absent otherwise.
    std::optional<ExpertCacheTotals> expert_cache;

    // What the Program holds now, by category (MemoryUsage).
    MemoryUsage memory;

    // The prefix cache; zero when it is disabled. Block and snapshot gauges are absolute; the
    // rest are cumulative event counters.
    std::uint32_t hybrid_cached_blocks           = 0; // Device-resident tree blocks
    std::uint32_t hybrid_evictable_blocks        = 0;
    std::uint32_t hybrid_tree_blocks             = 0; // Device or Host
    std::uint32_t hybrid_snapshots               = 0;
    std::uint64_t hybrid_host_capacity_bytes     = 0;
    std::uint64_t hybrid_host_used_bytes         = 0;
    std::uint64_t hybrid_snapshot_hits           = 0;
    std::uint64_t hybrid_reused_tokens           = 0;
    std::uint64_t hybrid_blocks_inserted         = 0;
    std::uint64_t hybrid_blocks_reattached       = 0;
    std::uint64_t hybrid_blocks_duplicate        = 0;
    std::uint64_t hybrid_taps_created            = 0;
    std::uint64_t hybrid_taps_skipped            = 0;
    std::uint64_t hybrid_endpoints_created       = 0;
    // Publication refusals: taps skipped for want of a Device snapshot slot (of taps_skipped),
    // endpoints that passed their gates but were not published, snapshot images and blocks
    // refused Host slabs (they stay Device-only), Device snapshot slots taken from an owner, slot
    // requests refused, and the slots free now.
    std::uint64_t hybrid_taps_skipped_no_slot      = 0;
    std::uint64_t hybrid_taps_retried              = 0; // flexible taps taken a boundary later after a skip for room
    std::uint64_t hybrid_endpoints_skipped         = 0;
    std::uint64_t hybrid_host_image_write_refusals = 0;
    std::uint64_t hybrid_host_block_write_refusals = 0;
    std::uint64_t hybrid_device_slot_evictions     = 0;
    std::uint64_t hybrid_device_slot_refusals      = 0;
    std::uint32_t hybrid_free_device_snapshot_slots = 0;
    std::uint64_t hybrid_host_image_writes       = 0;
    std::uint64_t hybrid_host_block_writes       = 0;
    std::uint64_t hybrid_host_image_restores     = 0;
    std::uint64_t hybrid_host_block_restores     = 0;
    // Of those, blocks copied for a queued request (the FIFO head or the one behind it) before its admission.
    std::uint64_t hybrid_prefetched_blocks       = 0;
    std::uint64_t hybrid_host_write_bytes        = 0;
    std::uint64_t hybrid_host_restore_bytes      = 0;
    // The copy calls behind those bytes, a restore's each a batch of copies (Qwen3.5's Host tier; zero for other
    // caches).
    std::uint64_t hybrid_host_write_copies       = 0;
    std::uint64_t hybrid_host_restore_copies     = 0;
    std::uint64_t hybrid_evicted_blocks          = 0;
    std::uint64_t hybrid_host_snapshot_evictions = 0;
    std::uint64_t hybrid_host_dead_reclaims      = 0;
    std::uint64_t hybrid_unbacked_node_losses    = 0;
    // Queue holds (HybridPrefixCacheOptions::queue_holds): the snapshots held for queued
    // requests now, held entries whose Device copy was evicted, held snapshots lost, and Host
    // writes refused because only held snapshots were left to evict.
    std::uint32_t hybrid_held_snapshots          = 0;
    std::uint64_t hybrid_held_device_evictions   = 0;
    std::uint64_t hybrid_held_snapshot_losses    = 0;
    std::uint64_t hybrid_held_host_refusals      = 0;
    // Host releases whose move copies could not be posted (each waits before it is planned again).
    std::uint64_t hybrid_host_move_refusals      = 0;
    // Holds placed after a reply ending in a tool call (HybridPrefixCacheOptions::tool_call_hold).
    std::uint64_t hybrid_tool_call_holds         = 0;
    // The SSD tier (ContextCacheOptions::ssd_capacity_bytes; zero without one): its size and bytes
    // in use, the snapshots only it holds, bytes written and read, images and blocks written, Host
    // copies given up because it holds them, promotions (reads into the Host tier), SSD-only
    // snapshots lost, and failed transfers. Gauges are absolute, the rest cumulative.
    std::uint64_t hybrid_ssd_capacity_bytes       = 0;
    std::uint64_t hybrid_ssd_used_bytes           = 0;
    std::uint32_t hybrid_ssd_only_snapshots       = 0;
    std::uint64_t hybrid_ssd_write_bytes          = 0;
    std::uint64_t hybrid_ssd_read_bytes           = 0;
    std::uint64_t hybrid_ssd_image_writes         = 0;
    std::uint64_t hybrid_ssd_block_writes         = 0;
    std::uint64_t hybrid_ssd_host_image_demotions = 0;
    std::uint64_t hybrid_ssd_host_block_demotions = 0;
    std::uint64_t hybrid_ssd_promotions           = 0;
    // Times a promotion found no Host room while write-backs were in flight and waited for them to land.
    std::uint64_t hybrid_ssd_promotion_room_waits = 0;
    std::uint64_t hybrid_ssd_snapshot_evictions   = 0;
    std::uint64_t hybrid_ssd_failures             = 0;
    double hybrid_ssd_read_bytes_per_second       = 0.0; // the last promotion of 16 MB or more
    // The write budget (ContextCacheOptions::ssd_write_bytes_per_hour; 0: none): bytes it still allows
    // now, the snapshots it passed over (once each, cumulative), and the write policy's own time.
    std::uint64_t hybrid_ssd_budget_bytes_per_hour  = 0;
    std::uint64_t hybrid_ssd_budget_available_bytes = 0;
    std::uint64_t hybrid_ssd_declined_snapshots     = 0;
    // Images written to the SSD as lossless codec streams, and the SSD bytes that saved (cumulative).
    std::uint64_t hybrid_ssd_packed_images      = 0;
    std::uint64_t hybrid_ssd_packed_saved_bytes = 0;
    std::uint64_t hybrid_ssd_policy_nanoseconds = 0;
    // SSD image fates by snapshot kind (tap, endpoint, output boundary, boundary), cumulative: images
    // written and the bytes of their image and path, image reads, written images read at least once,
    // written images superseded or dropped from the SSD before any read, and retained snapshots the
    // Host tier evicted without an SSD copy.
    struct HybridSsdKindStats {
        std::uint64_t writes            = 0;
        std::uint64_t written_bytes     = 0;
        std::uint64_t reads             = 0;
        std::uint64_t first_reads       = 0;
        std::uint64_t superseded_unread = 0;
        std::uint64_t dropped_unread    = 0;
        std::uint64_t host_losses       = 0;
    };
    std::array<HybridSsdKindStats, 4> hybrid_ssd_by_kind{};
    // Idle-time prefill of finished turns (HybridPrefixCacheOptions::next_turn_prefill_quiet): passes
    // started, run to their end, yielded to a request at a unit boundary, skipped because the cache
    // already held all but a few of their tokens, and turns dropped before a pass started (a
    // request or a newer turn came first, or preparation failed); and the prompt tokens the passes
    // computed (also in computed_prefill_tokens).
    std::uint64_t next_turn_prefills_started          = 0;
    std::uint64_t next_turn_prefills_completed        = 0;
    std::uint64_t next_turn_prefills_yielded          = 0;
    std::uint64_t next_turn_prefills_skipped          = 0;
    std::uint64_t next_turn_prefills_dropped          = 0;
    std::uint64_t next_turn_prefill_tokens            = 0;
};

// Where a request the Engine holds stands (Engine::request_monitor).
enum class RequestMonitorPhase : std::uint8_t {
    Queued,    // waiting for admission
    Binding,   // its binding restores cached state into a lane
    Prefill,   // computing its prompt
    Replay,    // a resume recomputing its history toward the paused frontier
    Pausing,   // releasing its lane under resource pressure
    Paused,    // holds no lane; resumed in its service turn
    Decode,    // generating
    Control,   // committing forced control tokens
    Finishing, // the model finished; its output is being delivered
};

// One request the Engine holds, as its last runtime-stats publication saw it.
struct RequestMonitorEntry {
    std::uint64_t engine_request_id = 0;
    RequestMonitorPhase phase          = RequestMonitorPhase::Queued;
    std::optional<std::uint32_t> lane;
    // The Engine's own idle-time prefill of a finished turn (no client).
    bool background = false;
    // A decision (ExecutionOptions::decision).
    bool decision = false;
    // It owns the current service turn (resource pressure), and a resumed request still protects
    // its recovery capacity.
    bool progress_owner   = false;
    bool recovery_pending = false;
    // Replay: the request's latest resume recomputes history (else it restored its state or was never paused).
    GenerationRecoveryRoute recovery_route = GenerationRecoveryRoute::None;
    std::uint32_t prompt_tokens            = 0;
    // Admitted requests: the prompt prefix its binding reused, and the prompt tokens computed since.
    std::uint32_t reused_prompt_tokens   = 0;
    std::uint32_t computed_prompt_tokens = 0;
    std::uint64_t output_tokens          = 0;
    std::uint64_t preemptions            = 0;
    std::uint64_t snapshot_restores      = 0;
    std::uint64_t replay_restores        = 0;
    std::uint64_t replayed_tokens        = 0;
    double age_seconds                   = 0.0; // since submission
    double paused_seconds                = 0.0; // in total, the current pause included
    // Since its last committed progress (prompt prefilled, history replayed, output committed);
    // none before any.
    std::optional<double> since_progress_seconds;
    // From its first admission to its first output token (to now while it has none); none before admission.
    // Its pauses and the other lanes' units in between included: the request's own prefill rate is
    // computed_prompt_tokens over it.
    std::optional<double> prefill_seconds;
    // From its first output token to its latest; none before a second, or for a request that observes no wall
    // timings (GenerationObservationOptions::phase_timings or live_timings; every server request does). Its
    // decode rate is (output_tokens - 1) over it, pauses included.
    std::optional<double> decode_seconds;
};

// The requests the Engine holds: residents in lane order, the one binding, the paused ones, then
// the queue in FIFO order (at most `kListedQueued`; `queued_not_listed` counts the rest).
struct RequestMonitor {
    static constexpr std::size_t kListedQueued = 32;
    std::vector<RequestMonitorEntry> requests;
    std::uint64_t progress_owner_request_id = 0; // 0: no service turn
    double no_progress_seconds              = 0.0;
    std::uint32_t queued_not_listed         = 0;
};

enum class ContextCostPresetSource : std::uint8_t {
    GenericDefault,
    CompiledDefault,
    External,
};

[[nodiscard]] inline constexpr const char*
context_cost_preset_source_name(ContextCostPresetSource source) noexcept {
    switch (source) {
    case ContextCostPresetSource::GenericDefault:
        return "generic-default";
    case ContextCostPresetSource::CompiledDefault:
        return "compiled-default";
    case ContextCostPresetSource::External:
        return "external";
    }
    return "unknown";
}

struct ContextCostSummary {
    ContextCostPresetSource transfer_source = ContextCostPresetSource::GenericDefault;
    ContextCostPresetSource prefill_source  = ContextCostPresetSource::GenericDefault;
    std::string hardware_class;
    std::string prefill_signature;
    std::filesystem::path preset_path;
};

// Static facts about the loaded model, independent of the current request context and memory
// layout. The Model supplies the architecture dimension facts (vocab_size, embedding_size,
// native_context) and its registered identity; the Engine adds the artifact-measured facts
// (parameters, weight_bytes). Serving renders these into the OpenAI /v1/models model object and
// its llama.cpp-compatible `meta` field. The effective per-request context ceiling is a property
// of the running instance, not of the model, and is reported separately (meta n_ctx).
struct ModelMetadata {
    std::string model_id;    // Registered model identity (serving public alias default).
    std::string weights_id;  // Dominant loaded weights format name (meta ftype).
    std::uint64_t vocab_size     = 0; // Tokenizer token domain (meta n_vocab).
    std::uint64_t embedding_size = 0; // Model embedding width (meta n_embd).
    std::uint64_t native_context = 0; // Model native/training context (meta n_ctx_train).
    std::uint64_t parameters     = 0; // Total logical weight elements (meta n_params).
    std::uint64_t weight_bytes   = 0; // Encoded weight payload bytes (meta size).
};

struct LoadSummary {
    // Whether a drafter ranks its candidates through a 2-bit head screen (EngineOptions::head_screens): the
    // Qwen3.8-27B or Muse Glimmer 1.5 drafter's screened full head, or Qwen4's or Mistral 5's screened proposal head.
    // head_screens asks for one; this
    // says one was bound (the artifact's head and drafter take it).
    bool draft_head_screen = false;
    std::string architecture;
    std::string model_name;
    // EngineOptions::lora_path: the adapter applied, as "<directory>: <modules, rank, scale, factor type, base>";
    // empty without one.
    std::string lora_adapter;
    // EngineOptions::loop_adapter_path: the loop adapter applied, as "<directory>: <passes, layers, ranks>"; empty
    // without one.
    std::string loop_adapter;
    // EngineOptions::ablate_sidecar_path: the sidecar applied, as "<sidecar file>: <format, direction, lanes cut,
    // provenance>" (the startup log's line); empty without one.
    std::string ablate_sidecar;
    // EngineOptions::dynamic_ablation: the sidecar's cut applies only to the requests its gate sends to it.
    bool dynamic_ablation = false;
    std::string cuda_sync_mode;
    std::vector<std::string> weight_formats;
    std::optional<WeightConversionSummary> weights_converted_at_load;
    std::string prefill_signature;
    // A start on an EngineHost that took the model an earlier Engine on the host kept (Inkling 2, the Qwen3.5 family's
    // resident models, Qwen4 and Nano). There is no read or upload for the weights on the shelf.
    // The new Program's own expert tier can still read records and report those bytes.
    bool weights_reused                = false;
    double load_seconds                = 0.0;
    double upload_seconds              = 0.0;
    std::uint64_t artifact_bytes_read  = 0;
    std::uint64_t host_to_device_bytes = 0;
    std::uint64_t peak_staging_bytes   = 0;
    std::size_t device_object_count    = 0;
    std::size_t host_object_count      = 0;
    ContextCostSummary context_cost;
    // The configuration fast paths are qualified by (for example "24 heads, 4-bit activations,
    // int8 KV"), the fast paths this Engine runs (fast_path_name; empty when none is qualified or
    // they are disabled), and whether EngineOptions::fast_paths was off.
    std::string fast_path_configuration;
    std::vector<std::string> fast_paths;
    bool fast_paths_disabled = false;
    // Every fast path whose kernels run in this configuration with these options, qualified or not:
    // the ones EngineOptions::fast_path_candidates may name (the quality tools measure each alone).
    std::vector<std::string> fast_paths_applicable;
    // The temporary A/B switches (INFERNIX_TMP_*) this process read, as "NAME=value | ...".
    std::string temporary_switches;
    // Whether a request's output depends only on the request, the artifact, the options and the
    // build: no request-coupling fast path (FastPath::BatchedDecode and after) runs, and no
    // Qwen3.5 DFlash or DFlash2 drafter (whose batched draft calls are not yet column-invariant).
    bool request_invariant          = false;
    // Text projections whose format and shape register no dedicated column-invariant route, so the
    // request-invariant decode and verification run each once per column (much slower, same output
    // guarantee), as "role format [rows,cols] xN" (Qwen3.5 family; empty when every one has one).
    // A nonempty list marks an unsupported artifact; startup logs it as a warning.
    std::vector<std::string> column_by_column_projections;
    // Effective prefill chunk (tokens), and the width a prefill step takes while no request waits
    // to decode when idle-wide-prefill runs: the widest that fit the memory plan, or the chunk when
    // none wider fit. Zero when idle-wide-prefill is not selected (Qwen3.5 family only).
    std::uint32_t prefill_chunk      = 0;
    std::uint32_t idle_prefill_width = 0;
    // Qwen3.8-Flash-Next's SSD expert tier at startup: the expert records its fill read from the artifact, and those
    // it kept from the last Engine of the same EngineHost (no read). Both 0 without the tier.
    std::uint64_t expert_ram_records_read = 0;
    std::uint64_t expert_ram_records_kept = 0;

    // Hybrid prefix cache restored from its persistent file at startup.
    struct PrefixCacheRestore {
        bool attempted = false;
        bool restored  = false;
        // Why nothing was restored (no file yet, incompatible file, I/O error).
        std::string message;
        std::uint64_t blocks    = 0;
        std::uint64_t snapshots = 0;
        std::uint64_t bytes     = 0;
        double seconds          = 0.0;
        // What the file holds and the Host tier bytes all of it takes, against this Engine's
        // tier. When the tier is smaller, only the snapshots it values most were restored.
        std::uint64_t saved_blocks        = 0;
        std::uint64_t saved_snapshots     = 0;
        std::uint64_t required_host_bytes = 0;
        std::uint64_t host_bytes          = 0;
        // With an SSD tier: the restored entries whose copy came back on it (the previous run's SSD
        // file, kept beside the prefix cache file), and why the file's SSD copies were not used.
        std::uint64_t ssd_blocks    = 0;
        std::uint64_t ssd_snapshots = 0;
        std::string ssd_message;
    } prefix_cache;
};

} // namespace infernix
