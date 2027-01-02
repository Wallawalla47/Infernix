#pragma once

// The fast paths: routes whose arithmetic differs from the --reproducible route's, and their names. A part of infernix/types.h.

#include <array>
#include <cstdint>
#include <optional>
#include <string_view>

namespace infernix {

// A fast path: a route whose arithmetic differs from the reproducible route's. EngineOptions::fast_paths (on by
// default; --reproducible turns it off) runs each one registered for the loaded configuration
// (docs/maintainer/model-quality.md section 6.7 lists each with its evidence).
enum class FastPath : std::uint8_t {
    // Prompt attention runs P*V in 8 bits where the KV format's prompt kernel has that form: the
    // fast INT8 kernel rounds each probability times its key's V group scale to a u8 code per
    // 64-key tile; the fast NVFP4 kernel (over more than 768 visible keys) and K8V4's tiled kernel
    // round probabilities and decoded V to E4M3; the K4V2 prompt kernel uses its integer
    // form over the tile's INT8 V rows. Without it these kernels run FP16 P*V. Muse Glimmer 1.5's kernel over INT8 KV is as the
    // fast INT8 one. Registered, so on by default, for Qwen3.5 configurations that include the NVFP4 and groupwise 27B,
    // the 35B-A3B and the offloaded 122Bs (6.7).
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
    // Qwen4-35B-A3B with the bundled DFlash2 drafter: rounds of several decoding rows speculate, one proposal for every
    // row and one verify call, the drafts chosen from the rows' calibrated draft probabilities against the measured cost
    // of such rounds (none, a plain round, where drafting does not pay). With resident experts and --draft-tokens auto
    // two to eight rows share up to 16 columns, every row its own number of drafts; with a fixed --draft-tokens up to
    // four rows share 8 columns; with offloaded experts up to seven rows (eight where the verify call allows), one draft
    // a row past four. It takes over two-row rounds from dflash2-pairs. The shared round couples the rows. Without it
    // rounds of three or more rows decode plain.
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
    // Prompt calls over INT8 KV (Inkling 2's full-attention visits, Muse Glimmer 1.5's global layers, every Qwen3.5
    // configuration's prompt kernel): the scores' products on int8 tensor cores over the pool's own key codes, each row's
    // query quantized to int8 per 64 values. Without it Inkling 2 and Muse Glimmer 1.5 decode the keys to BF16, and
    // Qwen3.5 takes the query as 16-bit integers in two INT8 limbs.
    PromptInt8Scores,
    // Qwen4-35B-A3B and Qwen3.6-35B-A3B (there its [2048,4096] output projections) with Q8 dense weights: the wide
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
    // The same with one MXFP8 term for h beside two for x, in place of expert-fp8-pair where asked for; never selected by default.
    ExpertFp8Pair2H1,
    // Qwen4-35B-A3B FP8: decode and verification calls of at most 16 columns run the block-FP8 experts that lie in VRAM on BF16 tensor cores
    // (weights exact, x and h in BF16, one FP32 sum) instead of exact integer sums. The CPU service computes the others exactly, so an entry's
    // rounding depends on where its expert lies, and with it on earlier requests. With every expert in RAM such calls copy none to the GPU.
    ExpertFp8Decode,
    // Qwen3.6-35B-A3B (Q8 dense weights): the prompt calls' input projections (GDN [12288,2048], attention [9216,2048]) on
    // q8-dual-int8's int8 tensor cores as Q8DualInt8 takes the output projections ([2048,4096]); the same arithmetic,
    // its own switch so the two arms measure apart. Prompt calls only; the prefix-cache signature names it.
    Q8DualInt8Input,
    // Nano served weights. Prompt and scoring calls of every width run the GDP and latent BF16 projections on tensor
    // cores, in one reduction order, so chunk boundaries do not change a prompt's result. Decode, verification and
    // replayed output tokens keep their own order.
    Bf16PromptMma,
    // Nano. Prompt and scoring calls run the routed MXFP4 experts on 8-bit tensor cores: exact weights and BF16 x and h as two MXFP8
    // terms each, with one FP32 sum over K, instead of exact integer sums of 16-bit fixed-point inputs. Where the CPU shares a call's missing
    // experts, calls of up to 1,535 columns keep the exact sums for every expert and, with up to four lanes, wider ones up to
    // 14,336 for the experts that at most 16 of the columns read. Decode, verification and replayed output tokens stay exact.
    Mxfp4Bf16Prompt,
    // Nano, beside mxfp4-bf16-prompt. Calls of 129 to 1,535 columns too keep the exact sums only for the experts that at most 16
    // of their columns read. Scoring takes it as well, and then computes every window whole.
    Mxfp4Bf16ShortPrompt,
    // Muse Glimmer 1.5: the W4A16 attention projections take each column's activations as two NVFP4 terms under a power-of-two scale,
    // on the FP4 Tensor Cores (ops/linear/nvfp4/nvfp4_column_terms.h), in every call and at every width: a token's bits do not
    // depend on the call. The prefix-cache signature names the route.
    AttentionA4Residual,
    // Muse Glimmer 1.5: the output head's activations as three NVFP4 terms under the column's own power-of-two scale, on the FP4 Tensor
    // Cores (ops::rg16_head_terms) instead of exact 16-bit sums, in every call: a token's logits do not depend on the call.
    HeadA4Residual3,
    // Muse Glimmer 1.5, the NVFP4 weights: decoding, verification and recomputed replies take the MLP's two inputs as two NVFP4 terms
    // on tiles made for few columns (ops/linear/nvfp4/nvfp4_terms_tile.h), prompts as the release's one. Closer to the BF16 weights and as fast
    // (2026-12-26, the tiles 2026-12-27). A cached reply then holds other bits than a prompt that repeats it (free-cache-resume).
    ReplyMlpA4Residual,
    // Muse Glimmer 1.5, the NVFP4 weights: the MLP of decoding, verification and recomputed replies takes its inputs as the BF16 values they are, on FP16
    // Tensor Cores with FP16 accumulation (ops/linear/nvfp4/nvfp4_f16.h), and their attention projections two NVFP4 terms. By itself under --a16-activations,
    // where it is closer to the exact products than three terms and faster; elsewhere a choice (2026-12-27). A cached reply holds other bits than a prompt that
    // repeats it (free-cache-resume).
    ReplyMlpBf16,
    // Qwen4-35B-A3B with its experts in VRAM: a reply that reprints a long text verifies up to 127 copied tokens in one prompt call, where it
    // otherwise takes copy rounds of at most 16 columns on decoding's kernels. Its tokens are still the model's own draws, on the prompt kernels in decoding's 16-bit class:
    // a reply's text can part from the one that copy rounds give (runtime/speculative/block_copies.h). The NVFP4 artifacts' default since 2026-12-28.
    BlockCopies,
    // Muse Glimmer 1.5: a prompt's last call takes the reply's likeliest header (` to=self<|message|>`, which no client is shown) after the prompt and
    // verifies it as drafts, so the reply's first text comes with the prompt's call and not a decode round later. Its tokens are still the
    // model's own draws, but the header and the token after it are computed on the prompt's kernels. The NVFP4 weights' default since 2026-12-30.
    PromptHeaders,
};

inline constexpr std::array<FastPath, 58> kFastPaths{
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
    FastPath::ExpertFp8Pair,       FastPath::ExpertFp8Pair2H1,
    FastPath::ExpertFp8Decode,
    FastPath::BatchSplitAttention, FastPath::AdaptiveSpeculation,
    FastPath::AdaptiveMtp,         FastPath::AdaptiveDFlash,
    FastPath::DFlash2Pairs,        FastPath::DFlash2Rows,
    FastPath::MtpRows,
    FastPath::FreeCacheResume,
    FastPath::Preemption,          FastPath::IdleWidePrefill,
    FastPath::GgmlBf16Prefill,     FastPath::F16AccumulatePrefill,
    FastPath::Bf16PromptSplit,     FastPath::RouterMma,
    FastPath::Fp16GdnState,
    FastPath::BlockVerification,   FastPath::UniverTrees,
    FastPath::GdnTreeClosedForm,   FastPath::GumbelSampling,
    FastPath::PrefillGroups,       FastPath::PromptPv16,
    FastPath::PromptInt8Scores,    FastPath::Q8DualInt8,
    FastPath::Q8DualInt8Input,     FastPath::Bf16PromptMma,
    FastPath::Mxfp4Bf16Prompt,     FastPath::Mxfp4Bf16ShortPrompt,
    FastPath::AttentionA4Residual,
    FastPath::HeadA4Residual3,     FastPath::ReplyMlpA4Residual,
    FastPath::ReplyMlpBf16,        FastPath::BlockCopies,
    FastPath::PromptHeaders};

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
    case FastPath::ExpertFp8Pair2H1: return "expert-fp8-pair-2h1";
    case FastPath::ExpertFp8Decode: return "expert-fp8-decode";
    case FastPath::Q8DualInt8Input: return "q8-dual-int8-input";
    case FastPath::Bf16PromptMma: return "bf16-prompt-mma";
    case FastPath::Mxfp4Bf16Prompt: return "mxfp4-bf16-prompt";
    case FastPath::Mxfp4Bf16ShortPrompt: return "mxfp4-bf16-short-prompt";
    case FastPath::AttentionA4Residual: return "attention-a4-residual";
    case FastPath::HeadA4Residual3: return "head-a4-residual-3";
    case FastPath::ReplyMlpA4Residual: return "reply-mlp-a4-residual";
    case FastPath::ReplyMlpBf16: return "reply-mlp-bf16";
    case FastPath::BlockCopies: return "block-copies";
    case FastPath::PromptHeaders: return "prompt-headers";
    }
    return "unknown";
}

// Whether a path computes in the 8-bit class: an operand as one 8-bit value or two 4-bit terms (0.7 to 0.9 % rms off the 35B's hidden states), or in fewer bits.
// The 16-bit class is BF16 or FP16, packed or not, two 8-bit terms (no error there) and three 4-bit terms (0.08 %, where BF16's own rounding is 0.11 %).
// EngineOptions::expert_a16_activations runs none of these paths, on any model (the owner, 2026-12-27). attention-a4-residual is not among them: it takes three
// terms under that option.
[[nodiscard]] constexpr bool eight_bit_class(FastPath path) noexcept {
    switch (path) {
    case FastPath::PromptPv8:
    case FastPath::PromptInt8Scores:
    case FastPath::BatchedA8Decode:
    case FastPath::BatchedA8SubsetDecode:
    case FastPath::BatchedA4Decode:
    case FastPath::BatchedA4ResidualDecode:
    case FastPath::ExpertA4Residual:
    case FastPath::ExpertA4Residual3H2:
    case FastPath::ExpertA4ResidualDecode:
    case FastPath::ExpertFp8Pair2H1:
    case FastPath::Q4W4A8:
    case FastPath::ReplyMlpA4Residual: return true;
    default: return false;
    }
}

// The fast path named by fast_path_name, or empty.
[[nodiscard]] constexpr std::optional<FastPath> parse_fast_path(std::string_view name) noexcept {
    for (const FastPath path : kFastPaths) {
        if (name == fast_path_name(path)) { return path; }
    }
    return std::nullopt;
}

} // namespace infernix
