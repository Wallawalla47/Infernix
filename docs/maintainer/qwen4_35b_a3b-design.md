# Qwen4-35B-A3B in Infernix: design and implementation plan

Draft 2026-12-04. Design only: nothing here is implemented, and this document does not authorize implementation.
Scope: `Qwen4MoeForConditionalGeneration` (Qwen/Qwen4-35B-A3B, released 2026-12-03), RadixArk NVFP4 first. The dense
Qwen4-27B is deferred until it is released (§22). When committed this file belongs in `docs/maintainer/`.
Tags: [P] primary source read (code, config, tensor headers), [M] measured in Infernix, [E] estimate from the model in §8,
[U] unconfirmed. Research reports behind this plan are in `.local/qwen4-27b-plan/` (A: Qwen3.8-27B feature inventory,
B/B2: Flash-Next reuse maps, C: NInfer, D: Strata/Basalt, E/E2: upstream PRs and checkpoints, F: TokenSpeed,
G: SGLang).

---

## 0. Requirements (the acceptance contract)

| # | Owner requirement (2026-12-04) | Where it is met |
|---|---|---|
| R1 | Every feature Qwen3.8-27B has: all KV cache dtypes, constrained decoding, high-speed concurrency, all APIs, `--lm-head-draft` and decode screens, ablation sidecars, auto max KV and max context, the best speeds with MTP and other drafters | §16 parity table (one row per feature, each with its test) |
| R2 | Fastest implementation in the world on one RTX 5090, with quality in line with llama.cpp (no substantial quality sacrifice) | §2, §8, §14 |
| R3 | Faster than Infernix's current Qwen3.5-family 35B (Qwen3.6-35B-A3B) | §2: fixed battery with predicted pass or fail per row |
| R4 | RadixArk/Qwen4-35B-A3B-NVFP4 is the first supported checkpoint | §6.1 |
| R5 | The FP8 n-gram PLE table first, other formats later, bf16_p12 in particular | §7 (FP8 volume byte for byte; bf16_p12 second) |
| R6 | The PLE table either resident in RAM or read from the SSD | §7.2, §7.3 |
| R7 | Tensor cores wherever possible, highly optimised from the very first implementation, no slow version to optimise later | §9 (every op names its tensor-core route and tile plan); §17 (no milestone ships a placeholder kernel) |
| R8 | Build in the lessons of past Infernix kernel and speed work | §4.3 (L1-L27 applied, each with its consequence here) |
| R9 | Study TokenSpeed, SGLang (which serves the RadixArk checkpoint), the other engines, NInfer, Strata and Basalt | §4.1-4.2 |
| R10 | Advisor-checked key choices; quick, methodical implementation | §1, §17 |
| R11 | Qwen4-27B work deferred until the model is released | §22 |
| R12 | Dynamic ablation for the 35B (owner, 2026-12-04) | §15A |
| R13 | Owner decisions of 2026-12-04 (§19): Dense8 primary with a bit-exact artifact built at the same time; 8-bit activations only where appreciably faster than 16-bit (dense layers 16-bit, as in Qwen's own FP8 release), opt-ins for the other precisions; reference KV semantics (no FP4 round trip); LoRA later; publication only when ready, tested and best in the world for the quality | §6, §9.4, §19 |
| R14 | Decode: the fastest tok/s at llama.cpp-level quality; `--spec auto` picks MTP or DFlash2 by measurement, in an optimised auto configuration | §12.1 |
| R15 | Take any new Qwen4 learnings from NInfer, Strata and Basalt (checked 2026-12-04 ~03:40 GMT) | §4.1 |

---

## 1. Decisions at a glance

| # | Decision | Why (short) | Alternatives rejected (§21) |
|---|---|---|---|
| D1 | The 35B joins the existing `qwen4` model family: same mathematics as Qwen3.8-Flash-Next at other widths. The converter accepts `Qwen4MoeForConditionalGeneration` and writes Qwen4's official artifact architecture `Qwen4MoeForCausalLM` (`qwen4_moe_text`, vision `qwen4_moe_vision`; owner 2026-12-04, before publication), which the registry resolves to the same `qwen4` implementation as Flash-Next's `Qwen4ExpForCausalLM`; the geometry comes from the config. The internal family was renamed from `qwen4_exp` to `qwen4` on 2026-12-07, once Qwen4's architecture was final; the stored architecture names (`Qwen4ExpForCausalLM`, `qwen4_exp_text`, `qwen4_exp_vision`, `Qwen4ExpMTP`, GGUF `qwen4exp`) are read unchanged | B2: Flash-Next's model code (config, hash, PLE, HC, QSA, GDN, MTP, vision, frontend) is width-generic; only Op registrations are keyed on Flash-Next widths | a new family or architecture name (duplicates the mathematics and frontend) |
| D2 | An explicit **resident expert mode inside the existing `qwen4` Program**, chosen by the bindings (routed banks bound `Residency::Device`). The offloaded mode is unchanged. Changed 2026-12-04 from the planned separate resident Program (§5.1 has the evidence) | The Program's offload machinery is entangled with its generic parts (156 `residency_->` lines in `program_impl.h`); a separate Program would duplicate ~5,500-6,500 lines, resident mode changes ~450 and moves ~400 | a separate resident Program; running the unchanged offload Program with an all-resident cache |
| D3 | Experts use Flash-Next's NVFP4 `rg16` kernels (`offloaded_sparse_moe`), which are templated on `ExpertGeometry` and use ModelOpt static scales. They are instantiated at 2048/512 and bound resident; Inkling 2's `w4a4_sparse_moe` is the precedent for the resident contract and its prompt routes. **Activation default by the owner's rule, per route class (§9.4):** 8-bit only where appreciably faster than 16-bit. The prediction from Infernix's own Inkling 2 measurements was 8-bit-class two-term FP4 for prompt calls and exact A16 for decode and verify; the owner set A16 prompts on both artifacts (2026-12-05: BF16 tensor cores; Dense8's dense prompt projections on q8-dual-int8's 16-bit limbs); since 2026-12-06 both NVFP4 artifacts' prompt experts take three A4 terms (`expert-a4-residual-3`: about the 16-bit route's quality and faster, §9.4). `--reproducible` runs A16 too (exact limbs in decode and verification, BF16 tensor cores in prompts); `--lossless` its own correctly rounded kernels. Opt-ins: `--a8-activations` (two-term FP4 prompt experts, Dense8's dense Q8 prompts on one int8 limb) and `--expert-a4-activations` (canonical W4A4 on the checkpoint's static input scales) | the record format decides the kernel lineage: `sparse_moe` (Qwen3.6's) reads only row-split Q4/Q5/Q6/Q8 banks, so it would requantize the checkpoint | requantizing to `sparse_moe` banks (not RadixArk's bits) |
| D4 | Two RadixArk recipes, built together (owner, 2026-12-04). **Dense8** is the primary implementation: 8-bit dense, HC and head, with the experts and n-gram table byte for byte. **Exact** is bit-exact to RadixArk's weights: BF16 dense, HC and head bound as `bf16_p12` at load. The activation choice (D3) applies to both. Dense8's KLD is reported; it is not a precondition | Dense8 is the Flash-Next precedent and like-for-like with Qwen3.6's Q8 dense; exact is the quality anchor | – |
| D5 | Hyper-connections: fused two-kernel mixer templated on H, instantiated at H 2048, rank 256 (the Flash-Next fused route is 2560-only); combine fused into the next stage's norm and into the attention and expert epilogues | 81 mixers a token at Flash-Next's 8.5-10 µs each would be 0.7-0.8 ms of a ~3 ms token; this is the first rung of §8 | composed mixer route (three-plus kernels a mixer) |
| D6 | QSA at 16Q/2KV: an exact group-8 decode instance (keys as the MMA M side, the 8 query heads of a KV head on N = 8), radix top-512, the target's top-k shared across MTP draft steps, and all eight KV storages. KV semantics follow the reference implementations (Transformers, llama.cpp): no FP4 round trip (owner, 2026-12-04) | group 8 runs today only on the padded `kMaxGroup = 16` instance (`qsa.cu:1369-1379`) | gather into a BF16 scratch and run a generic decode (SGLang's SM120 path) |
| D7 | GDN 16K/32V: a fused replay-conv instance at 16/32 (today's fused kernel is 16/48 only, `forward.cpp:1320`); Qwen3.5-35B's GDN decode and chunked prefill kernels; FP32 state exact, FP16 state a candidate | the 35B's GDN geometry is Qwen3.6's | BF16 state by default (SGLang does this; unqualified) |
| D8 | PLE table: RadixArk's FP8 table as a format-1 volume byte for byte. RAM mode is Flash-Next's existing locked-RAM path, which meets R6. SSD mode is Flash-Next's host row cache, 64-deep read ring and gated uploads. A device-hash + UVA-gather variant of RAM mode is a candidate that must win its op bench and an end-to-end ABBA. `bf16_p12` comes second | R5/R6 with code that exists. Flash-Next measured device-side PLE as not worth building (§12.5). The 35B's ~50-70 µs layer 0 (against Flash-Next's 0.5 ms) is the reason to re-measure, not to assume | a VRAM table (20.5 GB does not fit beside the weights) |
| D9 | Speculation: 4-stream MTP (bundled in every checkpoint), RadixArk DFlash2 companion (bundled in both RadixArk artifacts), n-gram copy proposals, trees through QSA, calibrated per-request lengths. `--spec auto` picks whichever measures fastest per lane count, in one optimised auto configuration (§12.1) | L21; DFlash2 accepts 4.35 tokens at T = 1 (card), MTP 3.3 (SGLang 5090) | verifying every draft every round (L21: lost on MoE) |
| D10 | Heads: Q4 proposal head (131,072 rows) and a load-time screened full head, both at K 2048; `--screen-heads` 2-bit copies at K 2048 | R1; today every screen and top-k head is 5120/2560-only and `load.cpp:715` silently drops the screen at other widths | – |
| D11 | Capacity: the resident Program publishes a `SequenceCapacityCurve`; `--max-context auto` up to 1,048,576 tokens | R1; NVFP4 KV is 6.9 KiB a token, so 1M tokens is 6.9 GiB (§13) | – |
| D12 | Numerics: Flash-Next's §16.5 precision boundaries (BF16 residual streams, FP32 router and head logits, one rounding a norm); the fast-path registry gets a geometry key so no Flash-Next row applies to the 35B | measured on Flash-Next (router: BF16 − FP32 = +0.008 ± 0.008 nats, code +0.022) | – |
| D13 | Quality: KLD against a BF16 reference (llama.cpp's BF16 GGUF logits, cross-checked against Transformers), side by side with llama.cpp's own quants on the same corpus | R2's bar is llama.cpp | – |
| D15 | Ablation: static `--ablate` on Flash-Next's fused cut-inject kernels; `--dynamic-ablation on` ported from Inkling 2 (per-request gate at user-turn ends, sticky conversations, per-lane cut flag in the decode graphs); `tools/ablate` support and a fitted sidecar with a gate (§15A) | owner request (R12); the engine pieces exist on Flash-Next (static cut) and Inkling 2 (gate) | – |
| D14 | Frontend: a native implementation of the official segment encoder (`encoding_qwen4.py`: control tokens only from the template, never from data), tiktoken vocabulary with `ignore_merges`, tool calls read by Infernix's parser and checked against `qwen4_detector.py` | the Jinja file is a compatibility copy whose ids can differ (README-tokenizer) | rendering the compatibility Jinja template by default |

---

## 2. Baselines, battery and predictions

"Faster" is judged on every row below, with these workloads and metrics fixed before implementation. A row predicted
to fail stays in the table if it fails. Predictions come from §8 [E]; nothing for Qwen4 is measured yet.

**Baselines.**

| Engine / model | Measurement | Value |
|---|---|---|
| Infernix, Qwen3.6-35B-A3B `groupwise-int` (Q8 dense, Q6 head, Q4/Q5 experts) | `infernix_bench`, default route, INT8 KV, one lane, 2026-11-23 [M] (`docs/ablate.md`) | pp1280 23,159.5 tok/s; pp4096 24,891.3; tg256 **414.01** |
| same | context profile, 2026-09-07 build (stale: predates `adaptive-mtp` and later decode work) | decode 338 / 298 / 261 / 213 tok/s at 7.7K / 64.5K / 130K / 260K prompt; prefill 17.7K → 5.2K tok/s |
| same | MTP3, C = 1, 2026-09-07 build (stale) | code 677, structured 780, translation 659, story 465 tok/s |
| SGLang, RadixArk NVFP4 on RTX 5090 (cookbook) | 8K in / 1K out, C = 1, MTP 3/1/4, W4A16 Marlin experts, context cap 16K | 248.74 tok/s end to end, TPOT 2.25 ms, TTFT 1.38 s, 27.7 GiB |
| llama.cpp on RTX 5090 (Unsloth card) | Qwen4-35B-A3B GGUF | 175 tok/s plain; 224 with MTP n = 1 |
| TokenSpeed, vLLM | – | no SM120 route measured for Qwen4 (F, E2) |

**Battery.** Each Qwen4 row runs the Dense8 recommendation and the exact artifact; the Qwen3.6 rows are re-run on the
same build where the published figure is stale (B3-B5), since the comparison needs one build.

| Row | Workload and metric | Qwen3.6 comparator | Qwen4 prediction | Predicted |
|---|---|---|---|---|
| B1 | tg256 plain decode, short prompt, default route, INT8 KV, one lane | 414.01 tok/s | Dense8 as built 305-324 (317-337 with the QSA group in Q8), Dense8 with a Q6 head (Qwen3.6's head width) 326-345, exact 262-280 | **FAIL** (−17 to −23 % at like-for-like precision) |
| B2 | pp1280 and pp4096 | 23,160 / 24,891 tok/s | **Two-term FP4 prompt experts (predicted default)**: on Inkling 2 within ~5 % of single-term W4A4 (cross-configuration) and 25 % faster than int8 A8 at equal KLD, against ~14 % more FLOPs from the hyper-connections here: ±10 %. **A16 prompts**: −5 to −15 % | two-term: undecided; A16: FAIL likely (all low confidence) |
| B3 | recommended configuration, served corpus at C = 1 (code, structured, translation, story) | re-measure on the same build | MTP ~700-750, DFlash2 ~700-780 tok/s on uniform-routing verify costs | undecided (low confidence) |
| B4 | plain decode at 64K / 128K / 260K prompt | re-measure (est. ~355 / ~311 / ~249 from 414 plus the 09-07 KV slope) | ~310-335 at every length (QSA reads ≤ 2,051 keys a query) | FAIL at 64K, about even at 128K, **PASS** at 260K |
| B5 | prefill rate and TTFT at 64K-260K | 11.8K → 5.2K tok/s (09-07) | QSA prefill stays near its short-prompt rate | **PASS** by a wide margin |
| B6 | largest context at C = 1, and C = 2-8 decode saturation | 262,144 native | 1,048,576 with K4V2 KV (4.9 GiB); NVFP4 (6.9 GiB) is marginal against ~7-9 GiB free; INT8 ~600-700K | **PASS** on capacity (above 262K with every 4- to 8-bit storage); throughput undecided |

**The B1 shortfall is structural.** Qwen4 does more work per token than Qwen3.6 at the same precision:

- **Bytes.** The 81 hyper-connection mixers are 0.34B parameters, read every token. The QSA indexer and the PLE
  projections add more. Together that is +15 % bytes.
- **Fixed cost.** The mixers, the QSA indexer and top-k and the PLE layer add an estimated 0.25-0.39 ms to Qwen3.6's
  0.73-0.90 ms (§8).
- **Not even 4-bit dense closes it.** The ladder in §8 shows that a 4-bit dense recipe reaches only ~373-396 tok/s.
  Plain short-context decode above 414 tok/s needs the fixed cost cut below Qwen3.6's own. That takes a persistent
  per-layer decode kernel, which is rung 4 of the ladder and was not achieved by Infernix's earlier megakernel
  prototype (L17).

---

## 3. Model facts

### 3.1 Configuration [P: `config.json`, `model.safetensors.index.json`, RadixArk headers]

| Item | Value |
|---|---|
| Architecture | `Qwen4MoeForConditionalGeneration`, model type `qwen4_moe` (subclasses `qwen4_exp` in Transformers) |
| Hidden, layers | 2,048; 40 = 30 Gated DeltaNet + 10 QSA (`full_attention_interval` 4: layers 4, 8, …, 40) |
| GDN | 16 key heads, 32 value heads, head dim 128, conv kernel 4 |
| QSA | 16 query / 2 KV heads, head dim 256, sigmoid output gate (q_proj interleaves query and gate per head), partial rotary 0.25, interleaved MRoPE [11, 11, 10], θ 1e7; indexer 4 heads × 128 plus one key head, block ratio 4, budget 2,048 = top-512 blocks plus the open tail (≤ 3 tokens): ≤ 2,051 keys |
| Hyper-connections | 4 streams, rank 256, BF16 streams of 4 × 2,048; per layer an attention and an MLP mixer; final mixer, no final norm |
| MoE | 256 experts, top-8, intermediate 512, `norm_topk_prob` true (Transformers default; absent from the json); shared expert 512 with a sigmoid gate |
| PLE | layer 2 (1-based; 0-based layer 1, GDN), PLE index 0; 16 heads (8 bigram, 8 trigram) × 128 values; table 160,003,584 rows |
| MTP | one layer: QSA attention + 256-expert MoE + hyper-connections + final mixer; `fc_embedding`, `fc_hidden` [2048, 2048] (`fc_hidden` per stream), `pre_fc_norm_hidden` over 4H; shares embedding and head |
| Vocabulary | 248,320, untied embedding and head; eos 248,044, generation eos [248,046, 248,044] |
| Context | `max_position_embeddings` 1,048,576 |
| Vision | Qwen3-VL tower, 27 layers, width 1,152, output 2,048, no deepstack |
| Parameters | experts 32.2B, other text 1.79B (of which hyper-connections 0.34B), embedding + head 1.02B, MTP 0.86B, n-gram table 20.5B |

### 3.2 What differs from Flash-Next

Only widths and counts: H 2,560 → 2,048, 48 → 40 layers, 512/top-10 → 256/top-8 experts of 640 → 512, GDN 16/48 → 16/32,
QSA 24Q/2KV → 16Q/2KV (group 12 → 8), hyper-connection rank 320 → 256, n-gram base 20M/divisor 128 → 10M/divisor 512,
row width 160 → 128 values. The mathematics (GatedResidual mixing and injection, PLE gate and dilated conv, QSA
indexer and selection, MTP stem) is the same code in Transformers (`qwen4_moe` subclasses `qwen4_exp`) and in SGLang
(one `qwen4.py` serves both).

### 3.3 Checkpoint facts verified 2026-12-04 (HTTP range reads of the RadixArk headers)

- **Hash.** The stored `layer_multipliers` [23,703,573,157,769, 20,109,073,645,365, 8,052,911,324,071] equal
  Infernix's `NgramHash` rule with seed 1234 and PLE index 0 (not model layer 1). The stored head vocabularies are the
  16 primes from 10,000,019, and the stored offsets are their prefix sums. They pad to 160,003,584 rows at divisor
  512. The converter's `_check_ngram_buffers` already compares them.
- **N-gram table.** 128 tensors `ngram_embedding.shard_k.weight`, each F8_E4M3 [1,250,028, 128], with one F32
  `weight_scale` of 0.005126953125. That value is 21 × 2⁻¹², which is exact in the BF16 volume-header word and in the
  artifact's BF16 `ngram_scale`.
- **Experts.** Routed experts are stored per expert (`mlp.experts.N.{gate,up,down}_proj`). Each has a `weight` (U8,
  packed E2M1), a `weight_scale` (F8_E4M3 per 16), a `weight_scale_2` (F32) and an `input_scale` (F32, static; for
  example layer 0 expert 0 down = 0.007487). This is the per-expert form the converter's `ExpertBankSource` reads. By
  contrast, Qwen's BF16 repository fuses its experts.
- **MTP experts** are fused BF16 tensors (`mtp.layers.0.mlp.experts.gate_up_proj`, `down_proj`). This is the form
  `qwen4.py:410-426` already handles.
- **Router.** The router is a BF16 `mlp.gate.weight`. Transformers computes `F.linear` in BF16, rounding the logits
  to BF16, then applies an FP32 softmax, top-k and renormalization. Infernix keeps FP32 logits (D12, Flash-Next
  §16.5).
- **Drafter.** The DFlash2 drafter has `fc.weight` [2,048, 10,240]: five taps of 2,048 values each, not the 4-stream
  residual. Its candidate-selector codebooks are 2 × [248,320, 256] BF16 (254 MB), its attention is
  `q_proj` [2,048, 2,048] and `k_proj`/`v_proj` [256, 2,048], its MLP is 6,144, and its dynamic convs have
  `base_kernel` [2, 2, 2,048] and `kernel_projection` [512, 2,048].

### 3.4 Semantic questions

- **Q1: FP4 round trip of QSA K and V. Not adopted (owner, 2026-12-04).** Infernix keeps the reference
  implementations' KV semantics (Transformers, llama.cpp): no round trip. NVFP4 remains one of the eight opt-in KV
  storages, with its own measured quality delta (§14.5).
  - **Background.** SGLang PR #55182 rounds K and V through FP4 (E2M1, block 16) for every Qwen4 type, even with a
    BF16 cache, calling it "QAT-matching". Transformers, Qwen's card and the RadixArk card say nothing of it.
  - **One consequence to watch.** RadixArk trained its DFlash2 drafter on SGLang features. If DFlash2's acceptance
    falls short of the card, this is a candidate cause.
- **Q2: which vector does the DFlash2 tap read? Reopened 2026-12-04; acceptance decides.**
  - **SGLang main captures nothing for Qwen4.** `Qwen4ExpModel.forward` passes `captured_last_layer_outputs`, but
    the layers drop it. The VL wrapper's `set_dflash_layers_to_capture` maps each id to `val + 1`.
  - **Two competing patches.**
    - PR #38642 (closed) takes layer id + 1's own `attn_hyper_connection.mix` of the completed streams: the
      2,048-wide mixer input.
    - PR #45142 (open, written for incoai's Flash-Next drafter) takes the mean of the 4 streams after layer id,
      with no shift.
  - **The checkpoint does not say which.** RadixArk's card requires its private fork (`radixark/sglang-day0-qwen4`
    @ e5465283), so its training tap is unknown.
  - **Infernix runs both.**
    - `DFlash2Tap::StreamMean` is the Flash-Next form.
    - `DFlash2Tap::MixerInput` copies layer L + 1's mixer input into the features where the mixer forms it: a strided
      device copy, no kernel, in every forward path.
    - A temporary switch picked one for the measurement (removed once decided).
    - The recipe then records the winner as the drafter config's `feature_tap`.
  - **Acceptance target.** About 4.66 tokens a round greedy and 4.35 at T = 1 (the card's GB300 numbers, pooled).
  - **Decided 2026-12-04: `MixerInput`.** Greedy, 7 drafts a round, the Dense8 artifact with the NVFP4 drafter MLP,
    RTX 5090, four prompts (a word problem, code, algebra, prose): acceptance length 6.00 / 4.72 / 6.23 / 2.80 (mean
    4.94) against `StreamMean`'s 3.46 / 3.40 / 4.96 / 2.17 (mean 3.50); higher on every prompt and near the card's
    pooled 4.66 (other prompts and hardware). The converter records `feature_tap: mixer_input` for a drafter of
    `Qwen4MoeForCausalLM`; Flash-Next's drafters keep the stream mean.
- **Q2b: the drafter is causal.** Its config says `is_causal: true` and its card says "5 causal GQA layers".
  - **SGLang's mask** (`models/dflash.py`): block row i attends to the context and to rows 0..i; the window is
    (sliding_window − 1, 0).
  - **Incoai's Flash-Next drafter** is bidirectional within the block.
  - **The converter** records `causal: true`, and the drafter runs `SlidingWindowMask::Causal`.
- **Q3: router rounding.** Resolved: FP32 (D12).
- **Q4: `norm_topk_prob`.** Resolved: true, the Transformers default.

---

## 4. Prior art: what is taken, what is not

### 4.1 Other engines

The table below was checked about 03:00-04:00 GMT on 2026-12-04. The external implementations survey of ~20:00 GMT
([Flash-Next design §23](qwen3_8-flash-next-design.md#23-external-implementations-survey-2026-12-04)) holds what
changed since: each engine's state (§23.1), corrections applied here (§23.2), kernel numbers to bench against
(§23.3), test candidates (§23.4, taken into §14.2 below) and speed comparators (§23.5).

| Source | Taken | Not taken, and why |
|---|---|---|
| **SGLang** (G; main @ 41b48d9d3 + PR #55182; serves the RadixArk checkpoint) | Layer order and HC algebra (combine reuses the stage's normed streams; combine fused with the next norm when no PLE intervenes); weight-free indexer (Σ relu(q·k)/√128 over FP32-mean pooled keys, top-512 + tail = 2,051 keys); index sharing across MTP draft steps; PLE prefetch one layer ahead with a zero-copy UVA gather from a pinned table; the 5090 recipe as a speed and capacity comparator; Q1 and Q2 above | SM120 attention by gathering into a BF16 scratch (an extra pass); Marlin W4A16 experts and FlashInfer kernels (Infernix has its own NVFP4 kernels); BF16 GDN state by default; 16-32K context caps (VRAM: no PLE offload of the embedding is needed in Infernix's plan, §13) |
| **TokenSpeed** (F; PRs #4147/#4148, the gfx950 Qwen4-Exp monokernel #3904/#3957) | HC fusion set (combine + next norm with the residual loaded before the PDL wait, norm + down + inject rows as one GEMM, up + sigmoid + mix reading each stream once; 1/4 folded into weights because it is exact); NVFP4 KV byte contract (inline 128 + 16 B a d256 head row, NaN scale for non-finite groups); QSA row-grouped block scoring and 128-token attention splits; per-stage FP64 references and rows-equal-one-row tests; monokernel tuning rules for rung 4 (§8: weight loads before polls, next-stage early issue, poll early-published inputs first) | SM100-only and gfx950-only kernels (tcgen05, TMEM, 227 KiB shared memory per CTA); TokenSpeed has no SM120 route or 5090 number for Qwen4 |
| **vLLM** (#71659 draft, #71737 recipe) | NVFP4 KV + FP8 indexer keys as the reference recipe; `index_share_for_mtp_iteration`; fused HC kernel split (down + SiLU, up + gate + mix) | AMD monokernel; FlashInfer PrimTS (SM100/103) |
| **llama.cpp** (#33626 and the ggml-org GGUFs) | The quality bar: its BF16 GGUF as the KLD reference source (cross-checked), its Q4_K_M / Q6_K / Q8_0 KLD on the same corpus, its 5090 speed as a comparator; GGUF bit-exact import through Flash-Next's importer (llama.cpp quality by construction) | Its kernels |
| **Basalt** (D; #1242 merged 12-04: Qwen4 on its Flash-Next engine, tiny-model parity only) | Radix top-k select, an exact two-pass indexer scorer, fused QSA decode and int8 HC copies as ideas to compare against | Nothing measured at real weights yet |
| **Strata PR #7774** (opened 2026-12-04 02:52Z, open; 3× V100, Unsloth Q4_K_M GGUF) | The GGUF facts for the importer: (1) Unsloth's file has `block_count` 41 with the MTP block in-file (`nextn_predict_layers` 1), so the trunk is `block_count − nextn_predict_layers`; (2) llama.cpp fuses `attn_qkv_gate` [2048, 12288], `ssm_beta_alpha` [2048, 64] and `hc_*_down_inject` [8192, 260], which match Infernix's QSA parent, GDN a/b and HC down\|inject parents; (3) the MTP GGUF sidecar uses `nextn.hc_head_down/up/norm`, not Flash-Next's `fc_*` layout; (4) tokenizer `pre = qwen4` is qwen35 + `ignore_merges`; (5) Unsloth's engram table is IQ4_NL (11.5 GB) in shard 2; (6) Strata had pinned the QSA group to 12, the same group-8 gap as §9.2. 1M context with KV mostly in pinned host memory (`--kv-resident 20480` cells in VRAM, 3.09 GiB pinned, not a per-token figure: §13): QSA's ≤ 2,051-key reads make host-resident KV viable (§13, P4 candidate). Its numbers: decode 100-104 tok/s, prefill 2.6K (4K) / 4.6K (16K) tok/s, a 1M-token prompt at 2,883 tok/s | MTP not yet ported; V100 numbers are not comparable to a 5090 |
| **Basalt** #1257 (open 03:31Z) and #1242 | RadixArk's FP8 table scale is F32 [1], which stopped Basalt's converter. Infernix's `NgramTable.scale()` already accepts F32 or BF16 [1] and checks BF16 exactness (`tools/convert/qwen4.py:619-626`). Basalt converts RadixArk (42.2 GiB, 120 s) and serves it on an RTX 5080 (16 GB) with correct greedy spot answers; no speed or quality numbers | – |
| **NInfer** (checked 03:40 GMT; superseded by the survey, below) | At 03:40 nothing new. By ~19:00: `Neroued/ninfer` master carries Qwen4-35B-A3B (commits 04:14Z-18:48Z): NVFP4 experts with calibrated A4 allowed; projections, HC, shared expert, embedding and head in row-scaled FP8 with A8 allowed; the PLE table NF4 (10.7 GiB) in RAM; ~20.5 GiB resident, FP8 KV, MTP depth 3 with a full-vocabulary Q4 A16 proposal head, no DFlash2. No speed or quality numbers | A recipe comparator; nothing measured to compare |
| **Local Inference Lab** `Qwen4-35B-A3B-NVFP4` (03:23Z, ModelOpt, post-training) | Third-party evidence: experts NVFP4, GDN/QSA projections MXFP8 (W8A8), the rest BF16, FP8 table, FP8 KV; 23.4 GiB of GPU weights. A possible later artifact (Infernix runs MXFP8 dense for FP4-Local) and a second source of post-training NVFP4 experts for the amalgam experiment | It does not change the dense-activation rule, which follows Qwen's own release |
| **NInfer** (C; master 11-11) | The Qwen4-27B op preparations (HC H 5120, FP8 hc_mix at rank 640, 4-head QSA, partitioned top-512 indexer, compact sparse GQA, hc_combine_norm, ReplaySSM fold) are 27B-shaped: they inform §9's kernel structure, not its shapes | No NInfer Qwen4 model or 35B shapes exist |

### 4.2 What no engine has on SM120 (the opening for "fastest")

Written ~04:00 GMT; the survey (§23.2) corrected the first three points the same day.

- **Hyper-connections.** At ~04:00 no engine had an SM120 fused mixer at H 2,048 (SGLang ran a persistent Triton
  kernel with non-deterministic atomics or a `torch.compile` chain). Since then SGLang #55375/#55378 (deterministic
  SM120 kernels for the HC mix and the layer boundary) and vLLM #71783 (CuTe SM120 HC up + gate + mix) are open, none
  merged.
- **QSA decode.** At ~04:00 no engine read the QSA decode's KV through its 2,051 indices in place. SGLang #55371
  (open) now reads in place on SM120 with FP4 dequantization in registers; TokenSpeed still gathers first.
- **W4A4 experts.** No engine runs native W4A4 resident experts with per-expert static scales: SGLang collapses them
  to one scalar per layer on CUTLASS (opt-in, `flashinfer_cutlass`), and its 5090 default is W4A16 Marlin (its new
  SM120 expert kernel #55373 is W4A16 too). This is not a present difference: the 35B's own default is exact W4A16
  and its A4 kernels are not built at 2,048 × 512, so on this model every engine defaults to W4A16 (the owner
  confirmed W4A16 as the default, 2026-12-04).
- **SSD tier.** No engine reads the PLE table from SSD with gated reads. SGLang has a sparse mmap file; TokenSpeed
  has no SSD tier.
- **Context.** No engine fits more than 16-32K context on the 5090 (SGLang's recipe). vLLM's 5090 recipe (#71847, open, 32K) found NVFP4 KV slower than FP8 there (TPOT 4.27 against
  3.94 ms at 32,704 tokens) and holding fewer tokens (56,880 against 59,941; its description, not re-run): a caution
  for any claim that NVFP4 KV decodes faster.

### 4.3 Infernix lessons that bind this design (Inkling 2 design §3.2, L1-L27)

| Lesson | Consequence here |
|---|---|
| L1 kernel floor ~1.4 µs + bytes / 1.67 TB/s; empty graph kernel 2.82 µs | §8's model; ≤ 2 kernels a mixer, ≤ ~14 kernels a GDN layer |
| L2 ≥ 32 KB of loads in flight per SM decides T ≤ 8 speed | every decode GEMV, mixer and expert kernel sized for it |
| L3 a partial second wave costs 25-30 % | grids fixed per (B, T) at startup to whole waves; few-row matrices (router 257 rows, HC inject rows) one row per warp |
| L4 `bf16_p12` 1.26× at T = 1-4 | the exact recipe binds BF16 dense, HC and head as `bf16_p12`; the P12 direct and TMA kernels get the 35B shapes (the QSA parent [9,856, 2,048] is faster only to 4 columns, level at 5-7 and slower from 8, so it stays BF16, §21) |
| L5 a norm in a GEMV prologue was 2-4× slower | the hyper-connection norm is its own pass inside the mixer's first kernel, not a GEMV prologue; projections read finished BF16 inputs |
| L6 epilogues writing consumers' layouts +1.8 % | QSA parent projection writes q, gate, k, v, indexer q/k in their consumers' layouts |
| L7 PDL pair boundaries ~0 µs | every decode chain is PDL; streaming kernels trigger after their main loop |
| L8 ptxas hoists `LDG.E.CONSTANT` above `griddepcontrol.wait` | coherent loads for producer data; the PDL SASS audit covers every new kernel |
| L9-L12 narrow W4A4 doubled-code s8 MMA; encode x once per column; down as a PDL dependent with its weights loaded before the wait; padding columns route no expert | the expert kernels at 2048/512 keep these structures (§9.4) |
| L13 prefill grouped `mxf4nvf4` pipeline (1 producer + 8 consumer warps, 3 × 43 KB stages, 2 CTAs/SM) | the wide expert route at 2048/512 is that pipeline re-tiled (§9.4) |
| L14 routing for ≤ 32 columns in one CTA; router weights before the PDL wait | router (257 × 2048, FP32) + top-8 + shared gate in one kernel |
| L15 small-key-set decode attention is latency-bound; tensor-core decode attention pays from ~8 query rows | QSA group 8 (8 query heads per KV head) is exactly the tensor-core threshold: M64N8 decode (§9.2) |
| L16 width-dependent routes break speculation/plain equality and prefix restores | one arithmetic class per width band on the reproducible route; Q8 MMA cliff T 9-64 avoided by tile choice |
| L17 megakernels lost in the model despite micro wins | the persistent-kernel rung (§8 R4) is a measured experiment after the per-kernel route, not the first implementation |
| L18 L2 bulk prefetch competes with the kernel's own stream | no next-weight prefetch; a weight re-read soon comes from L2 |
| L19 ~99 KB shared memory per CTA, > ~50 KB means one CTA an SM; spills 22-31 % slower | every tile plan states its shared bytes; SASS spill check |
| L20 TMA producers need `fence.proxy.async.shared::cta` | every TMA ring fences; `verify_repeatable` with a side stream |
| L21 per-request calibrated draft lengths won +8-11 % on MoE | MTP and DFlash2 use calibrated lengths from day one |
| L22 all (B, T) graphs at startup; no graph per unused width | graph set fixed at startup |
| L23 prefill bit-identical across chunk widths allows wide chunks | the resident Program keeps Flash-Next's width-invariant prefill so chunks can widen while no lane decodes |
| L24 8-bit activations for dense decode lost 15-27 % | dense decode projections stay A16 |
| L25 `bf16p` KV holds 1.31× the tokens at level speed | `bf16p` is one of the eight KV storages from the start |
| L26 timing pitfalls (event quantization, first-run slow, clocks) | benches follow `docs/performance/methodology.md`; first runs discarded |
| L27 measure an op prototype before quoting an end-to-end gain | every fusion choice names its op bench (§9) |

---

## 5. Architecture

### 5.1 Model family and Program (D1, D2)

- **Model (`src/models/qwen4/`, shared).**
  - **Config.** `config.cpp` accepts `Qwen4MoeForCausalLM`. It takes every width from the config, with no
    Flash-Next constants, and drops today's "exactly Flash-Next" assumptions (B: `config.cpp:137-266`).
  - **Parameters and Forward.** Binding (`parameters.cpp`) and the `Forward` block functions (HC, PLE, QSA, GDN,
    MTP) stay shared.
  - **MoE stage.** `Forward`'s existing MoE stage reads resident banks in place: an all −1 frame table, no staging
    slots, no CPU channel, no landing, no route log, no expert stream, and the records' host pointer set to the device
    bank (the kernels' existing in-place path; its bits are qualified by op oracle).
  - **Frontend.** The frontend becomes the Qwen4 segment encoder (§15).
- **Resident expert mode in the existing Program (changed 2026-12-04).**
  - **Why not a separate Program.** The plan called for one. Counting the coupling changed that:
    - `program_impl.h` has 156 `residency_->` lines, 57 `tier_->` and 14 `cpu_service_->`.
    - The offload services thread through admission, prefill walks, wide workspaces, vision windows and memory
      reporting.
    - A separate Program would duplicate ~5,500-6,500 lines. Resident mode changes ~450 and moves ~400 (read-only
      review `.local/qwen4-35b/review-residency.md`; the advisor agreed).
  - **Binding.** The loader binds the routed banks `Residency::Device`, as it already binds a shared-expert bank.
  - **`ExpertResidency`'s resident mode.**
    - `frames() == 0` is kept, since it already means "nothing to lend" to the prefill walk, the wide workspace, the
      vision window and elastic KV.
    - Every per-round method is a no-op: the route-log copy, the host policy, promotions and seeding.
  - **The Program.**
    - The constructor's offload block moves unchanged behind one call that resident mode skips: CPU miss service,
      fetch channel, SSD tier, warm start, VRAM monitor and elastic frames.
    - `plan_device` allocates KV whole.
    - The vision window gets its own memory instead of lent frames.
    - The wide-workspace fallback stops warning per prompt.
    - Engine planning rejects the expert RAM, CSF and tail-skip options.
  - **In the graphs.** No residency work remains in the decode or verify graphs except a per-layer one-CTA job-record
    resolver. It is measured, and resolved once at startup if it costs.
  - **Acceptance.** Flash-Next's real tests give identical output before and after the constructor move. The in-place
    expert path passes the op oracles.
  - **New.** It publishes a `SequenceCapacityCurve` (§13); today `qwen4` sizes KV as max context × lanes.
  - **Unaffected.** Flash-Next and any future offloaded 35B artifact (Qwen FP8 / BF16) keep the offloaded mode.
- **Keyed by residency, not architecture.** Every default keyed on `Architecture::Qwen4` becomes residency-keyed:
  - the `--max-context auto` refusal (`model_instance.cpp:98-104`)
  - `--vision-offload auto` (`load_options.h:138-141`)
  - the a8 / hc-q8-repack rows (`load_options.h:179-181`)
  - the 16K prefill chunk
  - LoRA refusal
  - the launcher family classification (`artifact_scan.cpp:111`)
  - the DFlash2 target-architecture check (`config.cpp:376-382`)
  - the n-gram `auto` residency rule (§7.4)
- **Instance constants.**
  - `call_route_fraction` becomes `top_k / experts` (8/256), not the 10/512 literal (`qwen4_instance.cpp:420`).
  - `screenable_proposal` accepts 2048.
  - The fast-path key gains geometry (§14.4).

### 5.2 Per-token dataflow (decode, one column; prefill is the same with T columns)

```text
embed (Q8 or BF16) → 4 identical BF16 streams [4, 2048]
layer 0 (GDN): attn-HC mix → GDN block → combine(+next norm) → mlp-HC mix → MoE → combine(+next norm)
layer 1 (GDN, PLE): PLE add to the streams (rows gathered while layer 0 runs) → attn-HC mix → GDN → … → MoE → …
layers 2-39: GDN ×3 then QSA, repeated; QSA = parent projection (q|gate|k|v|iq|ik) → prepare (norm, MRoPE,
  KV write, pooled-key update) → indexer score + top-512 → sparse attention ≤ 2,051 keys → gate → o_proj
final mixer (no norm) → head logits FP32 → sampler; MTP or DFlash2 drafts from the taps (§12)
```

---

## 6. Artifacts and recipes

### 6.1 Phase A artifacts (RadixArk first, R4)

| Artifact | Contents | Per-token bytes [E] | Resident weights [E] | Status |
|---|---|---:|---:|---|
| **RadixArk exact** | experts NVFP4 `rg16` byte for byte with their static input scales; dense, HC, router, shared expert, head and MTP dense BF16 word-exact (bound as `bf16_p12` at load, L4); embedding BF16 (or `--embedding-host`); MTP experts re-quantized `q4_g64_fp16` draft-only (0.43 GB; output unchanged, acceptance only; Flash-Next's drafter precedent); n-gram FP8 volume byte for byte | 4.06 GB | ~22.7 GB (+0.43 GB with MTP experts) | built together with Dense8 (owner); the quality anchor |
| **RadixArk Dense8** (`qwen4_35b_a3b_nvfp4_dense8`) | recipe B's classes in `q8_g32_fp16`: GDN q/k/v/z/output, QSA output, shared experts, HC mixers, PLE projections, final mixer, head. The router, shared-expert gate, GDN a/b, embedding and the QSA q/gate/k/v/indexer parent (one group with the selection-sensitive indexer) stay BF16 (not packed at load: as `bf16_p12` the parent is faster only to 4 columns, level at 5-7 and slower from 8, §21) | 3.24 GB | ~21.4 GB (+0.43 GB with MTP experts) | **primary implementation** (owner, O2); KLD reported. Candidate variant: the QSA group in Q8 (−0.19 GB a token), adopted only if KLD and top-k selection agreement stay within bounds |
| **GGUF bit-exact** (ggml-org Q4_K_M / Q6_K / Q8_0; Unsloth UD) | Flash-Next's GGUF importer (`tools/convert --gguf`), Qwen4 tensor names (llama.cpp merges down + inject; `eh_proj`); engram tables separate | 2.52 GB (Q4_K_M-like) | ~17-20 GB | P3: llama.cpp quality by construction |
| RadixArk DFlash2 companion | 5 layers Q8 (0.42 GB), selector codebooks Q8, fc [2048, 10240] Q8, `target_config` written by the converter. **Bundled** into both RadixArk artifacts, so `--spec auto` can choose it (§12.1) | – | 0.42 GB (bound only when it drafts) | P2 |
| Amalgam (P3 experiment) | RadixArk Dense8 with the experts of a few sensitive layers taken from Qwen's FP8 release (FP8 block-128, the official W8A8 experts). Layers chosen by measured KLD gain per VRAM: each layer +352 MB VRAM and ~0.36 % more decode bytes. Needs FP8 block-128 expert kernels at 2048/512 (on main with the FP8 artifact below, GPU and CPU, offloaded banks) and the Qwen FP8 checkpoint (downloaded 2026-12-05 for that artifact). Built only if the exact-artifact KLD column (§14.5) shows quality left to buy | +0.4 % a layer | +0.35 GB a layer | P3, measured |
| Local Inference Lab NVFP4 | MXFP8 dense, NVFP4 experts, post-training | – | 23.4 GiB | later candidate |
| Proposal head | Q4 [131,072, 2048] + INT32 token table (`--proposal`) | – | 0.15 GB | P2 |
| Vision | BF16 tower as RadixArk stores it (resident, loaded only with `--vision`; compute-bound once per image, so the checkpoint's precision is kept) | – | 0.83 GiB (measured in the converted artifact) | P2 |

Outside Phase A:

- **Qwen FP8 (`qwen4_35b_a3b_fp8`, owner 2026-12-05).** Qwen/Qwen4-35B-A3B-FP8 bit-exact: routed experts
  `fp8_e4m3fn_b128` word for word (the checkpoint's F32 tile scales, every one a BF16 value, stored as BF16), every BF16
  tensor kept, MTP drafter re-quantized (Q4 experts, Q8 projections), RadixArk's DFlash2 drafter with its NVFP4 MLP,
  vision, proposal head and screens; its own n-gram volume holds Qwen's FP8 table (RadixArk's differs from it, so
  `--ngram-reuse` refuses that one). 40.1 GB; its 30 GiB of experts do not fit beside the model, so it runs on the
  offloaded Program as Flash-Next's FP8 artifact does (RAM layouts, SSD tier, CPU-served misses, vision offload,
  `--ngram-residency`). The FP8 expert kernels (GPU narrow, wide and lossless; the CPU engine's block-FP8 route and
  team) take the expert geometry as a parameter (`ExpertShape`: Flash-Next's 2560/640 or this model's 2048/512),
  qualified against their exact oracles at both. `verify_artifact` matched every expert, tensor and n-gram row.
  Measured on the artifact (2026-12-05, RTX 5090):
  - **Against an FP64 reference over 48 tokens** (`tools.flash_next.reference`, BF16 boundaries): the last
    position's logits have KL 1.45e-5 and the same top-1.
  - **Block residuals:** they stay within 0.3-0.6 % while the routes match. A routing near-tie then swaps one expert
    (every first departure takes the reference's 9th-11th expert, a median 0.007 logits below its 8th), and the
    error grows to a median of about 16 % by block 30. The ≤ ~1 % residual criterion fixed before the comparison is
    therefore not met as stated.
  - **With the reference forced onto Infernix's routes** (`--force-routes`): the medians run 0.46 % at block 0,
    1.11 % at block 20 and 1.22 % at block 39; logits KL is 4.75e-8. That is as far apart as the two FP64 references
    that round at different BF16 points are from each other (0.48 → 1.27 %).
  - **Greedy outputs:** identical between the two RAM layouts, with and without the SSD tier and vision offload, with
    the n-gram table in RAM or read from its volume (each table), and drafted (MTP, DFlash2, the proposal head)
    against plain. `--reproducible` gives the same ids from a warm or an empty cache.
  - **Expert order:** the built-in calibrated order (`calibrated_order_35b.inc`) is ranked from route traces of the
    collection task set (infernix-serve's warm-up requests left out). On a first request after a fresh start it
    decoded 46-48 % faster than an empty cache plain and 67-97 % faster with DFlash2 (two held-out prompts, greedy,
    512 tokens; VRAM hits 95.8-97.5 % against 89.4-91.5 %; [guide](../qwen4-35b-a3b.md#experts-in-ram)).
  - With one resident DFlash2 lane and no dynamic gate, a single forced input at a thinking close
    can use the existing unscreened decode graph. It computes one unused head. The program takes
    the target features from the decode region for the drafter, with no draw or acceptance step.
    The standard 23-token control instead gets one dedicated graph for a headless forward if the
    chunk holds it and the call ends within the first 2,048 positions. The graph reads the staged
    tokens and positions, retaining the eager call's feature storage. Other spans, calls with
    pending layer waits and starts without the corresponding graph use the eager path.
  - With resident experts and one greedy row, automatic DFlash2 length stops before a predicted `<|im_end|>`,
    leaving it to the target's bonus draw. A nonempty offer keeps its first draft to use the staged
    verification. The output session still decides when to stop.
  - **Drafting:** DFlash2 against MTP, both at `--draft-tokens auto` with the proposal head (16 x 512 + 256 tokens,
    temperature 1, fresh processes from the built-in order): 1.106-1.118 at one lane, 1.059-1.068 at two,
    1.003-1.006 at four and 1.015-1.019 at eight, so `resolve_auto_speculative_backend`'s DFlash2 holds on offloaded
    experts. One lane: DFlash2 `auto` 249.7-251.7 tok/s, 7 drafts a round 213.2-213.5, plain greedy 164.2-164.6.
    Rounds of three or more rows then decoded plain. Since 2026-12-05 `dflash2-rows` runs on the offloaded experts too
    (rounds of up to four rows within 8 columns, five to seven rows at one draft a row; eight plain): two, three and
    four lanes 4.3-17.5 % sooner than without it, five and six 6.0 % and 1.6 % sooner than rounds of at most four rows,
    seven rows drafting 0.3-1.3 % sooner than plain, eight lanes level ([guide](../qwen4-35b-a3b.md#drafting);
    per-lane figures in model-quality 6.7's `dflash2-rows` row). It costs 3-11 expert-cache frames of about 8,200 and
    3-14 more startup graphs (4-18 MiB). Its rounds of five to seven rows verify past 8 columns (the experts' exact
    route, other kernels of the same precision elsewhere), so their greedy output is not plain decoding's
    (2026-12-06, 16 x (512 + 256), INT8 KV: against decoding without the path, whose rounds were all but 4 and 185
    plain, other tokens on 16 of 16 segments at six lanes and 15 at seven; six lanes against seven 13, where
    decoding without it gave the same tokens at six and seven lanes on all 16; coherent near-tie choices; rounds of
    eight rows against plain decoding 14 of 16, plain the same at six and eight lanes on all 16).
  - **Rounds of up to 16 columns (2026-12-06).** A profile of eight-row rounds at 16 columns against plain rounds of
    eight (nsys node traces, steady rounds 11.6 -> 16.8 ms) put the step in the FP8 experts (two serial staging passes
    of 64 jobs where 128 were routed, no fork; their wide tiles, planned and launched every pass, nearly empty: 0.73 ms
    a round), the BF16 projections, the hyper-connection mix (81 calls of each kernel a round) and the routers. The
    changes, each bit-identical except the PLE projection's: the block-FP8 narrow kernels take every job of a call
    of up to 16 columns (`ops::moe_narrow_call_columns`; the MXFP8 routes keep 8), the routers keep one row a warp to
    16 columns (25.5 -> 16.7 us a call at 16), the PLE projection [10240, 2048] of the BF16-dense artifacts takes the
    registered BF16 schedules past 8 columns, prompts included (9-16 columns 72-111 -> 31 us, 512 904 -> 103, 4,096
    6,623 -> 792; oracle-checked, but other bits on the default route there: plain greedy decoding on the FP8 artifact
    gave other tokens than the engine before on 15 of 16 segments, and a build with only this shape entry reverted
    gave the engine before's tokens on all 16, so the other changes leave them unchanged; the policy is the
    artifact's A16Only on every route, so the reproducible route's prompt chunks change bits too, while its decode and
    verification calls, at most 8 columns a row, keep the skinny GEMV, and it stays request-invariant: its
    reproducible digest not run), and the hyper-connection
    up kernel divides by multiply-high and, at rank 256, widens its weights once (2.4-7.3 %
    a call at 2-16 columns, the same hashes). Staging is sized by `DeviceLayout::fork_columns`: with no SSD tier or
    the exclusive layout's, a rows round's verify call within the bank's widest narrow call keeps the fork route (112
    slots at seven lanes, 128 at eight; the narrow call asked of the decode calls' exact route, which expert-fp8-pair
    and `--a8-activations` leave alone: the first build asked the prompt route's and kept 64, which the fork test's
    `rows` case caught), and where 16 columns fork, rounds of eight rows draft (`rows_max_rows`). The
    SSD tier's layout keeps 64 slots (there the larger staging and its ring took RAM and frames from the cache:
    Qwen3.8-Flash-Next's FP8 import with n-gram 7 ran 48.6-49.8 tok/s against 51.2 with 64; `plan_device`) and its
    rounds of eight rows decode plain. Timed A/Bs and the remaining gaps (no single A/B
    against the engine before; the narrow calls measured without the fork; the eight-lane staging gain not
    explained; the final build untimed, its default checked to reproduce the timed arms' rounds and accepted drafts
    at seven and eight lanes) are in [Drafting](../qwen4-35b-a3b.md#drafting); greedy rounds of eight rows part from
    plain decoding on 14 of 16 segments ([Routes](../qwen4-35b-a3b.md#routes-and-precision)). Resident experts with
    DFlash2 and `--draft-tokens auto` take rounds of five and six rows at one draft a row since 2026-12-08
    (`kRowsResidentMaxRows`; 10 and 12 columns, the experts on their exact route: the narrow kernels, then the limb
    route, the same bits; the dense projections on the Exact route, whose 8-bit activation routes take prompt calls only).
    A row count without a measured prior (five to eight rows) leaves every 8th round plain until it has its own plain
    cycles (`rows_propose`), and its gain average restarts then (`RowsCycles::gain_rounds`), so the prior's guess does
    not price drafting for good. Dense8, sampled: five lanes +2.9 %, six level, seven and eight level; rounds of seven
    and eight rows drafting lost (0.977 and 0.938) although they drafted about as much as before the gate, so they
    decode plain; the bit-exact artifact's +2.0 % and +2.7 % at seven and eight lanes with eight rows are given up for
    one ceiling ([Drafting](../qwen4-35b-a3b.md#drafting)). A fixed `--draft-tokens` and mtp-rows keep rounds within
    8 columns.
  - **Decode on tensor cores (`expert-fp8-decode`, 2026-12-26; measurements in the [registry](model-quality.md#67-fast-path-registry)).**
    Calls of up to 16 columns run the jobs whose records lie in a frame on BF16 tensor cores (`narrow_b16_fp8.cuh`). The CPU
    service computes the others, exactly. Where every expert is in RAM (`ProgramImpl::misses_in_place`) such a call has neither
    link share nor staging nor landing: a miss read over the link inside a kernel holds its blocks while they wait. Up to
    eight columns the router's kernel plans it (`moe_front`, as resident experts' calls). The cache fills by the policy's
    admissions, two a layer a round while it has room (`ExpertResidency::kFillPerLayer`), and a returned loan reloads nothing:
    its victims all at once were a queue of 140 ms before the next prompt call. With the exclusive layout or
    the SSD tier a call keeps its fetch channel, its shares, the fork and the landings. Unless an expert may be on the SSD alone, a
    drafted column is priced at 0.12 of a plain round and the next layer's dense weights are asked for ahead (`fp8_in_memory`).
- BF16 experts on the offloaded Program would need BF16 expert kernels at 2048/512; not planned. The NVIDIA NVFP4
  artifact would follow if NVIDIA publishes one.

**Dense8 at load (`--weights dense8`, 2026-12-25).** Nano's option on this model: opt-in, since the FP8 and bit-exact
artifacts are the ones chosen for quality (owner). `models/qwen4/load.cpp dense8_objects` names the set, a Dense8
artifact's Q8 classes and the QSA input parent; `quantize_q8_objects` converts them on the GPU from their transient BF16
copies with `q8_g32_canonical_v1`, the converter's rounding, before BF16 packing takes the rest. Everything that follows the
dense format reads it as loaded (`LoadPlan::Impl::loaded_form`): the fast paths' configuration, the head's screen, the
drafter's head kernel and the VRAM plan, so the routes are Dense8's. The parent is converted rather than copied (`parent_q8`):
no route of the option reads its BF16 words. `expert-fp8-pair` is registered for Q8 dense layers too, or the FP8
artifact's prompts would fall back to the exact limbs. The option was asked for after the comparison with Basalt, whose
8-bit pack also rounds its dense layers. `infernix_qwen4_dense8_weights_real_test` holds the bit-exact artifact's converted
matrices to the Dense8 artifact's words.

### 6.2 Converter work (`tools/convert/qwen4.py`)

- **Architecture.** `ARCHITECTURES` gains `Qwen4MoeForConditionalGeneration`. The text config maps `qwen4_moe_text`
  to the artifact's `qwen4_exp_text` with `architectures: [Qwen4MoeForCausalLM]`.
- **Hash buffers.** `_check_ngram_buffers` with PLE index 0 (verified, §3.3).
- **Experts.** RadixArk per-expert NVFP4 goes through `ExpertBankSource` into `nvfp4_expert_rg16_v1` records at
  2048/512. Each record is 1,769,472 B = 432 × 4,096 (B2 1.9), with the input scales kept as the A4 activation scales.
  Qwen's fused BF16 main-layer experts get a fused source for the later BF16 / FP8 artifacts.
- **Recipes.** `qwen4_35b_a3b_radix_exact` and `qwen4_35b_a3b_radix_dense8`. Each per-role format names its
  activation permission (dense A16Only; experts AllowA4).
- **N-gram volume.** Written from the 128 FP8 shards byte for byte, as `*.infernix.ngram`, format tag 1 with BF16
  scale word 0x3BA8, the BF16 encoding of 21 × 2⁻¹².
- **Companion.** The DFlash2 companion form writes `target_config` and maps the RadixArk tensor names.
- **N-gram scale.** RadixArk stores the FP8 table's scale as F32 [1]. The converter already reads F32 or BF16 and checks
  the value is exact in BF16 (it is: 21 × 2⁻¹²).
- **GGUF import (P3)**, per Strata #7774's findings:
  - the trunk is `block_count − nextn_predict_layers`; the in-file MTP block and ggml-org's separate `mtp-*.gguf`
    sidecars (layout `nextn.hc_head_*`) both map to the MTP stem
  - the fused `attn_qkv_gate`, `ssm_beta_alpha` and `hc_*_down_inject` map to Infernix's own fused parents without
    splitting
  - Unsloth's IQ4_NL engram table becomes a format-2 n-gram volume

---

## 7. The PLE n-gram table: FP8 first, in RAM or on SSD (R5, R6)

### 7.1 Formats and order

| Order | Format (volume tag) | Row | Rows / 4 KiB block | Volume | Source | Exactness |
|---|---|---:|---:|---:|---|---|
| 1 (Phase A) | FP8 E4M3FN, one per-tensor scale (1) | 128 B | 32 (no waste) | 20.48 GB | RadixArk's 128 shards byte for byte | the checkpoint's own table |
| 2 (built 2026-12-04) | `bf16_p12` (6) | 208 B (128 sign-and-mantissa + 64 exponent-offset + 16 tail) | 19 | 34.49 GB | Qwen's BF16 table repacked losslessly (`tools/flash_next/ngram_bf16.py`, `ngram_p12.py`) from the BF16 n-gram shards | exact BF16 (Qwen's unquantized table) |
| later | BF16 (3), Q8_0 (5), IQ4_NL (2), NVFP4 (4) | 256 / 136 / 72 / 72 B | 16 / 30 / 56 / 56 | 41.0 / 21.8 / 11.5 / 11.5 GB | Qwen BF16 shards; GGUF / Unsloth engram tables | as the source |

**`bf16_p12` at 128 values.**

- **Row layout.** Each row stores W = 128 sign-and-mantissa bytes and W/2 = 64 bytes of 4-bit exponent offsets from
  the row's base, then a 16-byte tail: base, escape count and up to 4 escapes of 3 bytes. That is 208 B a row.
- **Fit.** 128 is even and ≤ 255, so the format and `ple_embed_bf16_p12` fit as they are.
- **Escape bound: holds.** Built 2026-12-04 from Qwen's BF16 shards (revision `849378c8`, shards 1-11 and 33's hash
  buffers): every one of the 160,003,584 rows packed within 4 escapes, and `--verify --rows all` decoded every row to
  the BF16 volume's words (the BF16 volume itself matched the shards on 2,000,000 sampled rows). Volume id
  `c68675fd9abcbe938c991d11b106b622`, 34,493,411,328 bytes. `ngram_p12` now takes any whole-row BF16 source and leaves
  a block's 144-byte tail zero.
- **RadixArk's FP8 table against Qwen's BF16 table.** Same per-tensor scale (BF16 `0x3ba8`), and every FP8 code is the
  nearest E4M3 code of v / s in FP32 (25.6 million values checked). The converter's ModelOpt rule, which rounds v / s
  to BF16 first (it reproduces NVIDIA's Flash-Next table), gives another code for 2.8 % of them (one E4M3 step, about
  10 %), so `--ngram-reuse` refuses RadixArk's volume for a conversion from Qwen's BF16 checkpoint. No artifact is
  affected: both RadixArk artifacts store the checkpoint's FP8 words.
- **Bound to no artifact.** `bf16_p12` serves only as a run-time replacement through `resolve_ngram_volume`. The
  prefix-cache file's signature names the volume, as for Flash-Next.

### 7.2 RAM mode

- **Baseline (meets R6 with existing code).** Flash-Next's RAM residency (`--ngram-residency ram`). The volume is read
  at Program start into locked host memory (`ResidentHostBuffer`). Rows are hashed on the host and copied into the
  pinned io: before the launch for prefill and forced tokens, and through gated uploads for verify rounds.
  - **Why this is enough for plain decode.** The host holds the sampled token before it launches the next graph, so
    the hash and the 2 KB copy happen before that launch.
  - **The risk.** In verify rounds the draft columns' rows wait on the host turnaround. Flash-Next hides that behind a
    0.5 ms layer 0; the 35B's layer 0 is ~50-70 µs [E].
  - **The measurement.** n-gram-cold MTP and DFlash2 rounds, gate wait per round (S0 counters).
- **Candidate: device hash + UVA gather.** Flash-Next §12.5 measured device-side PLE as not worth building there:
  21-37 µs of after-draft idle, no gated round waiting on the volume. It is built for the 35B only if the baseline's
  gate wait shows up in the measurement above, and adopted only if it wins its op bench and an end-to-end ABBA. Its
  design:
- **The table.** It is read once at Program start into a page-locked, device-mapped host allocation:
  - 20.48 GB for FP8, 34.5 GB for P12.
  - The Windows page-lock ceiling is 76 GiB, and the 35B pins no experts.
  - It is counted in the host ledger; startup stops if it does not fit.
- **The hash.** It runs on the device. One small kernel at the top of layer 0 computes the 16 row ids per column from
  the ids already on the device (sampled or verify tokens and the 2-token history in the PLE state). It uses the same
  integer arithmetic as `NgramHash::row_ids`: splitmix64 multipliers as constants, exact u64 products, modulo by the
  16 primes. Its oracle is the host hash, exact.
- **The gather.**
  - **How it reads.** `ple_embed` reads its rows straight from the mapped table over PCIe (UVA): 16 × 128 B a column.
    It is issued on a side stream at the start of layer 0 and joined before layer 1's PLE.
  - **Inside the graphs.** It sits in every decode and verify graph, so no host thread is involved and there are no
    gate words.
  - **Prefill.** A 4K chunk reads 65,536 rows (8.4 MB), about 0.5-1 ms over PCIe Gen5 ×8 with random 128 B reads [E].
    That is negligible beside the chunk's ~150-200 ms.
  - **Measured by its own op bench (L27).** The bench measures decode latency at 1, 4 and 8 columns. Acceptance: the
    rows arrive before layer 1 at every (B, T) without delaying layer 0.
- **Exactness.** The rows and the decode (`bf16_rn(fp8 · scale)`) equal those of the SSD path, bit for bit. A test
  compares the two paths on prefill, decode and verify.

### 7.3 SSD mode (Flash-Next's machinery at 128-byte rows)

- **Reused as is.** `NgramVolume` with the host-hashed direct-mapped row cache: 2²⁰ rows, 134 MB at 128 B. Also the
  64-deep polled read ring for 4 KiB blocks (S1), prefill reads before the launch, and gated uploads for verify and
  missed decode rows (`upload_pinned_when`, S2).
- **The exposure is larger than on Flash-Next.** A decode token's 16 compulsory rows are about 16 random 4 KiB reads.
  At queue depth 16 they take ~15-30 µs on NVMe [E]. That is a meaningful share of a 50-70 µs layer 0, against
  Flash-Next's 0.5 ms.
- **Measured before acceptance.** S0 counters and the per-request line show n-gram-cold plain and drafted decode.
  ABBA runs compare against RAM mode. Acceptance: greedy ids identical, with the slowdown disclosed. The SSD mode
  exists for machines without the RAM; it is not the fast route.
- **Device hashing does not pay here.** The host still issues the reads, so the host hash stays.

### 7.4 Selection rule

- `--ngram-residency auto|ram|volume` stays.
- `auto` is re-keyed for resident-expert Programs: RAM if the table fits the host ledger with `--ram-free-mib`
  headroom, else volume. Today's rule assumes pinned expert banks beside the table.
- On this machine (95.8 GiB RAM) `auto` picks RAM for FP8, P12 and BF16.
- `--ngram-volume PATH` selects any format's volume (`resolve_ngram_volume`).

---

## 8. Performance model and the speed ladder

### 8.1 Calibration [M + E]

- **Qwen3.6's bytes.** Qwen3.6-35B `groupwise-int` reads 2.53 GB a token: dense Q8, head Q6, experts Q4/Q5
  (`official_recipes.py:164`). At 414.01 tok/s (2.415 ms), its fixed cost is 0.73 ms at 90 % bandwidth efficiency
  (18 µs a layer) or 0.90 ms at 100 % (23 µs a layer).
- **Qwen4's extra fixed cost.** On top of Qwen3.6's: 81 fused mixers at 2.5-4.0 µs of non-bandwidth time each, the
  QSA indexer and top-k at 4-6 µs a QSA layer, and the PLE layer at 6-10 µs. That totals 0.25-0.39 ms. Combines add no
  launches: they are fused into the next norm and into the epilogues (D5).
- **The calculation.** The planning script `perfmodel35.py` (kept with the implementation tracker in
  `.local/qwen4-35b/`) reproduces the table below.

| Recipe | Per-token bytes | Plain decode [E] | vs 414 |
|---|---:|---:|---:|
| RadixArk exact (BF16 dense, HC, head as `bf16_p12`) | 4.06 GB | 262-280 tok/s | −32 to −37 % |
| RadixArk Dense8 (Q8 dense, HC, head) | 3.05 GB | 317-337 | −19 to −23 % |
| RadixArk Dense8 as built (the QSA q/gate/k/v/indexer parent BF16) | 3.24 GB | 305-324 | −22 to −26 % |
| Dense8 with a Q6 head (Qwen3.6's head width) | 2.92 GB | 326-345 | −17 to −21 % |
| Dense6: Q6 dense, HC and head [owner decision] | 2.49 GB | 359-379 | −8 to −13 % |
| GGUF Q4_K_M-like (q4k dense and experts, HC BF16, head q6k) | 2.52 GB | 357-376 | −9 to −14 % |
| Dense4: NVFP4 W4A16 dense, Q8 HC and head [owner decision] | 2.32 GB | 373-396 | −4 to −10 % |

Comparators: SGLang on the 5090 runs ~2.25 ms a token in its MTP rounds. llama.cpp decodes 175 tok/s plain. The
Dense8 prediction is ~1.8-1.9× llama.cpp's plain decode.

### 8.2 Ladder for plain short-context decode (B1)

| Rung | Lever | Saves [E] | When |
|---|---|---|---|
| R1 | Fused HC (2 kernels a mixer, combines fused), PDL weights-first chain, whole-wave grids, router + top-8 + shared gate in one CTA, QSA group-8 tensor-core decode, GDN 16/32 fused replay | already in the predictions above (without it the HC alone would cost 0.7-0.8 ms more) | P1, from the start (R7) |
| R2 | Q6 head (changes the output, so it needs the KLD gate) | ~0.05 ms | P3, owner decision |
| R3 | Sub-8-bit dense recipes (Dense6, Dense4) gated against llama.cpp Q4_K_M's KLD | 0.3-0.4 ms | P3, owner decision (O2) |
| R4 | Persistent per-layer decode kernel (TokenSpeed's gfx950 design ported to `mma.sync`: mailboxes with tagged 64-bit words, weight loads before polls, next-stage early issue; one GDN and one QSA program) | 0.3-0.6 ms if it behaves as on gfx950 (−35 % TPOT at C = 1 there); Infernix's MoE-front megakernel lost 1.8-9 % (L17) | P4, measured experiment |

Only R4 plus R3, or R4 alone at its upper end, puts Dense8-class plain decode above 414 tok/s. Drafted decode (B3),
long context (B4, B5) and capacity (B6) do not depend on R2-R4.

**First measured attribution (2026-12-04, RTX 5090, Dense8, plain greedy decode of 256 tokens, INT8 KV, nsys).** Wall
3.66 ms a token (272.9 tok/s); GPU busy ~4.0 ms a token with the prompt and load-time kernels. Exposed time (each
kernel's interval no other kernel overlaps, µs a token): GDN q/k/v/z Q8 GEMV [12,288, 2,048] 527 (~75 % of DRAM
bandwidth), the BF16 QSA group [9,856, 2,048] 334 (~88 %), the Q8 head 326 (~87 %), GDN and QSA output Q8 [2,048, 4,096]
304 (~47 %), the hyper-connection up 153 (of 542 summed), expert down rows 107, GDN state update 74. The stage kernel,
route dispatch, router projection, shared expert and hyper-connection down are mostly overlapped (each under 12 µs
exposed). Exact-route levers in order: the [2,048, 4,096] Q8 route (up to ~200 µs), the GDN q/k/v/z GEMV (~100 µs),
the hyper-connection up. Levers that change bits (fast paths, qualification first): the QSA group in Q8 (~130 µs),
the head screen at K 2,048 (~230 µs). Drafted (DFlash2, mixer-input tap, NVFP4 MLP, four prompts): 423-964 tok/s at
acceptance 2.8-6.3.

### 8.3 Drafted rounds [E]

The verify cost of a MoE model grows with the union of routed experts across the verified columns. Assuming uniform
routing, the expected distinct experts a layer are 30.5 at T = 4 and 57.4 at T = 8. That is 2.2 GB and 4.1 GB of
expert bytes, against 0.57 GB at T = 1. Correlated routing across adjacent tokens shrinks the union, so these are upper
bounds.

- **DFlash2.** A round of 8 columns at an acceptance of 4.35 is ~5.9 ms, giving ~735 tok/s.
- **MTP.** A round of 3 drafts at 3.3 tokens is ~4.5 ms, giving ~740 tok/s.
- **Calibrated lengths.** Per-request lengths calibrated by confidence (L21) cut wasted columns. The real figures
  come from B3.

---

## 9. Kernels and Ops (R7: optimised and tensor-core from the first implementation)

**Rule for every item below.**

- **What lands.** Each Op lands with its production kernel. That kernel uses tensor cores wherever the arithmetic
  allows and runs a whole-wave grid per (B, T). It has a PDL entry and exit, an independent oracle test at the 35B
  shape for every route (default, reproducible, lossless) and an op bench.
- **Decode GEMVs.** At T = 1 these are bandwidth-bound. Their route is whichever registered narrow kernel the op
  bench measures fastest: the `bf16_p12` direct MMA, the Q8 MMA, or SIMT where it wins at one column. Tensor-core
  tiles start where they pay: from ~4 columns, every verify width and all prefill.
- **No placeholders.** No milestone ships a composed or placeholder route as a stand-in for a fused one.

### 9.1 Hyper-connections (H 2048, 4 streams, rank 256): the first speed item (D5)

- **Kernel A, norm + down.**
  - **Norm.** Per column, the grouped (1+w) RMSNorm of the 4 streams: FP32 inside, one BF16 rounding. It writes
    4 rstd values a column.
  - **Projection.** It projects n onto [256 down rows + 4 inject rows] × 8,192, the 1/4 folded into the weights
    (exact). It then applies SiLU to the down rows.
  - **Decode.** Weight rows on the MMA M side, columns on N = 8. For few columns it reads the 4.4 MB (Q8) or 6.6 MB
    (`bf16_p12`) of weights with ≥ 32 KB in flight per SM (L2).
  - **Prefill.** A TMA tensor-core GEMM over T.
  - **L5 consequence.** The norm is a separate pass inside the kernel over the 16 KB column, not a GEMV prologue.
- **Kernel B, up + sigmoid + mix.**
  - **What it computes.** g = sigmoid(up(t)) and mixed = Σ_s g_s ⊙ n_s / 4. n is recomputed from the streams and the
    saved rstd, which costs less than writing it. The output is BF16 [2048] a column.
  - **Prefill row order.** The converter stores up rows interleaved by hidden index (all 4 streams of a hidden chunk
    adjacent). One tile's epilogue then holds the 4 streams it sums. This is TokenSpeed's packed up weight, done at
    conversion.
- **Combine.** x_s += 2·sigmoid(inject_s)·block_out.
  - **Fused into the epilogues** of the block's output: QSA `o_proj`, GDN `out_proj`, and `moe_combine_inject`
    (whose HC injection already exists, `moe_layer.cu:3538`).
  - **Feeds the next norm.** Each epilogue CTA writes per-stream sum-of-squares partials, so the next kernel A
    finishes the norm without re-reading the streams for statistics.
- **With an ablation sidecar.** A cut needs the dot over a lane's whole output before the inject, so a combine fused
  into a projection epilogue cannot apply it. A lane that a loaded sidecar cuts runs Flash-Next's fused cut-inject
  kernels instead (`hyper_connection_cut_inject`, `moe_combine_cut_inject`). That is one extra pass a cut lane, the
  same cost class as Qwen3.6's measured ~3 µs a lane. Under `--dynamic-ablation on` the decode graphs run the
  cut-inject kernels for every lane that has a cut. A per-column flag makes stock columns skip the cut and keep the
  plain inject's bits (§15A). The cost is measured in P2.
- **Template.** Flash-Next's fused 2560 mixer (`hyper_connection_mix_fused.cu`), templated on H, chunk count and
  shared bytes. It is instantiated at 2048/256 and its tests are extended from 2560/320 (`test_hyper_connection.cpp:64`).
- **Decode on tensor cores (one to sixteen columns; `hyper_connection_mix_mma.cu`; Q8 matrices 2026-12-22, `bf16_p12` 2026-12-26).** Dense8's
  mixers, here and on Flash-Next. The fused route held Rn in 64 to 80 KB of shared memory and up to 184 registers a thread,
  so no block of the next kernel fitted beside one of its own. Now every value is formed where it is read, a block holds
  21 to 37 KB, and the weights leave for it before the wait. x and m are BF16 pairs, a group of 32 codes is two exact products
  an operand, and a cluster of eight blocks sums W_down's rows over all of K, so the second kernel reads 8 KB at 8 columns, not
  33. A column's bits are the same in every call of 1 to 16 columns. The fused route's criteria against the FP64 oracle hold
  (`infernix_hyper_connection_test`, both widths). In a drafted round the mixers' own time on the critical path fell from 711 to
  440 µs of 4.4 ms (node trace, RTX 5090). `bf16_p12` matrices take the same kernels: eight weights are eight code bytes and a word of
  exponent nibbles, decoded to the checkpoint's BF16 words. Plain BF16 matrices (a mixer that `--lora` merged into) keep the fused route.
- **Oracle.** An FP64 mixer reference with the BF16 rounding points of Flash-Next §16.5.
- **Bench.** `infernix_hyper_connection_bench` at 2048/256, T = 1-8 and the prefill widths. The target is ≤ 4 µs of
  non-bandwidth time a mixer at T = 1. Above that, §8's predictions drop by up to 0.13 ms a token.
- **Prefill route (past 96 columns, `hyper_connection_prefill.cu`; NInfer's structure since 2026-12-05).** Three
  launches a mix:
  - *Norm.* One CTA a column (eight features of every stream a thread) applies the attention lane's pending inject
    for the MLP mix (`hyper_connection_inject_mix`: the inject's bits, the residual read once; a cut lane keeps the
    separate inject), forms each stream's inverse RMS, f = (R r)(1 + w) in FP32, the injects from FP32 dots of the
    injection rows' exact values over f (Q8 code × scale, BF16, bf16_p12 decoded; the down GEMM no longer runs a fifth
    64-row tile for the 4 injection rows, 20 % of its MMAs), and the down GEMM's operand: BF16 Rn, or under
    `--a8-activations` (Dense8's Q8 mixers, `A8Routes::hc_prefill`) q8-dual-int8's one int8 code per 32 values of f.
  - *Down.* z = W_down Rn over the 256 rank rows on BF16 TMA tiles (W_down decoded once a call: Q8 as bf16(code ×
    scale), bf16_p12 unpacked, BF16 in place), m = bf16(SiLU(z / 4)) from the FP32 sum (z no longer rounded to BF16).
    `--a8-activations`: the Q8 codes on int8 tensor cores (the q8-dual-int8 ring), m encoded in the epilogue as one
    int8 code per 32 rank values.
  - *Up + collapse.* u = W_up m on persistent CTAs whose 64-row tiles are the 4 streams of 16 features (striped
    rows), the collapse in registers from the FP32 u (no BF16 rounding) with a fast sigmoid (`__expf`, `__fdividef`;
    the accurate one cost about 60 µs a mix at 4,096 columns in an epilogue that shares issue slots with the MMAs):
    x = bf16(mean_s sigmoid(u_s) Rn_s). `--a8-activations`: int8 tensor cores, persistent, f recomputed from R, r and w.
  Every column's bits are independent of the call's width and other columns (op test: a wide call's first 97 and last
  129 columns alone give its bits). Against the FP64 oracle (`infernix_hyper_connection_test`, 97 to 16,384 columns):
  RMS error 1.84-1.85e-3 of RMS x on every 16-bit form against the composed route's 2.69e-3 (0.68x); `--a8` 4.3e-3
  (1.6x the composed route's); injects within 1e-5 relative. Bits changed on the default and reproducible routes of
  both artifacts (model-quality.md §6.8). Op bench (RTX 5090, 48 layers' weights, median a mix; before → after):
  Dense8 attention mix 297.5 → 278.6 µs at 4,096 columns, 1,272.5 → 1,195.2 at 16,384; the MLP mix (inject + norm,
  then the mix) about 366 → 340.2 at 4,096 and about 1,617 → 1,425.0 at 16,384 (before: `inject_norm` 147.9 / 596.7
  plus the mix less its norm, an estimate); bf16_p12 299.4 → 272.9 and 1,269.1 → 1,185.7; split bf16_p12 301.0 →
  274.8 and 1,274.8 → 1,190.6; `--a8` 263.3 / 1,098.0 (MLP 307.9 / 1,270.3). At 4,096 columns: norm 93 µs (its
  bytes, 128 MB, are ~70 µs of DRAM), down 84 µs (17.2 GFLOP: the BF16 FP32-accumulate peak's 82), up + collapse
  94 µs. 97-256 columns unchanged within 0.4 µs.
  - *Norm occupancy (2026-12-06).* Unbounded, the norm took 180 registers, so one CTA (8 warps) an SM ran it at
    16.7 % occupancy and 40 % of DRAM bandwidth (ncu: 108 µs at 4,096 columns, `--a8` routes). It is compiled for two
    CTAs an SM on the BF16 operand and three on the int8 one (registers change no bits; the hashes matched). Op bench a
    mix at 4,096 columns, three rotated runs: `--a8` 250.8 → 224.0 µs, BF16 272.9 → 269.8.
  - *Rejected:* q8-dual-int8's two int8 limbs as Dense8's down operand. Their RMS error equals the BF16 operand's
    (m's BF16 rounding dominates) and the down GEMM took 115-117 µs on its best tiles (411 on the linear's 128 × 128
    plus tail plan) against BF16's 84 at 4,096 columns: two k32 integer MMAs and a per-group FP32 epilogue a 32-value
    group cost more than one BF16 k16 pair at this 256-row shape. NInfer's per-token FP8 activations (its
    `AllowA8` default) stay out of the 16-bit routes. An earlier recompute-f collapse on the BF16 route (no Rn read)
    cost 160 µs against the Rn-read 94 µs.
  - *End to end* (`infernix_bench -p 4096,16384 -r 3 --warmup 1 --spec dflash2 --draft-tokens auto --lm-head-draft
    --kv-dtype int8`, B N N B after a discarded run, 2026-12-05): Dense8 pp4096 22,037 / 22,043 → 22,074 / 22,204 tok/s (+0.5 %), pp16384 21,179 / 21,122 → 21,310 / 21,319 (+0.8 %; a run on the route's first commit read +0.8 % at both widths); the bit-exact artifact 20,531 / 20,560 → 20,771 / 20,758 (+1.1 %) and 19,835 / 19,884 → 20,058 / 20,061 (+1.0 %); Dense8 `--a8-activations` (the int8 mixers too) 28,125 / 28,067 → 28,669 / 28,678 (+2.0 %) and 26,564 / 26,562 → 27,065 / 27,068 (+1.9 %). The route it replaced (the mixers decoded to BF16 copies, the gates in down's store, the inject and norm in one pass; 2026-12-05) had given Dense8 +2.2 % and the bit-exact artifact +4.2 % at pp4096 over the composed route.

### 9.2 QSA, 16Q/2KV, d256, group 8 (D6)

- **Parent projection [9,856, 2,048].** Rows: q 4,096 | gate 4,096 | k 512 | v 512 | indexer q 512 | indexer k 128.
  - One registered problem each for Q8 and `bf16_p12`, replacing today's `project` + `split_rows` fallback.
  - The epilogue writes every output in its consumer's layout (L6).
- **Prepare** (`qsa_prepare`, kv_heads 2 already in its domain). Q/K norm, partial interleaved MRoPE, KV write into
  the selected storage, indexer q norm and RoPE, and the pooled-key update: the FP32 mean of 4 raw keys, then BF16,
  norm and RoPE at the group start.
- **Indexer.**
  - **Scores.** Σ_h relu(q_h·k_b) as a tensor-core product. Pooled keys sit on the M side, the 4 heads × the
    verified columns of one request on N (rows of a request share a key tile, TokenSpeed).
  - **Top-512.** 4 × 8-bit radix passes in shared memory, then partitioned by block range for long contexts.
  - **Ties.** Deterministic, lower block id wins (Flash-Next).
  - **MTP drafts** reuse the target's top-k (index sharing). That changes acceptance only, never output.
- **Sparse decode.**
  - **MMA mapping.** Keys on the M side, the 8 query heads of a KV head on N = 8 (`mma.sync` m16n8k16, BF16): Q·Kᵀ
    as K·q. P·V uses Vᵀ through `ldmatrix.trans`. This is the M64N8 mapping of the SM120 decode kernel in the
    RTX PRO 6000 SGLang fork (G).
  - **Splits.** 128-key splits (17 for 2,051 keys), cp.async 64-key tiles and register accumulators (L15), then an
    LSE merge fused with the sigmoid gate.
  - **Storages.** Each of the 7 KV storages decodes in registers. K4V2, NVFP4 and K8V4 read their exact INT8 recent window.
  - **As built.** Flash-Next's `attention_kernel` serves decode and verification, not the MMA mapping above: one
    CTA a (split, KV head, column), 64-token splits, 512 threads. Past one wave (three or more columns at a full
    selection), INT8, FP8, NVFP4 and FP8/NVFP4 KV launch two 256-thread CTAs an SM instead (2026-12-12). One thread
    folds all 8 heads of its dimension, with the same arithmetic and the same bits.
    - **Op bench, INT8, 8K, 3-8 columns:** 20.3-34.8 → 18.4-28.7 µs.
    - **Long-context round:** 191.9 → 153.9 µs of attention per DFlash2 round at ~3.2K tokens.
    - **End to end, DFlash2 (timed, fwd+rev, two runs an arm):** +0.4 to +1.2 % in the five categories (code, edit,
      math, prose and a ~3K-token document), with identical accepted counts.
    - **A/B floor:** the same two builds differ by +0.6 % in plain decode of the ~3K-token document, in both orders,
      although the launch never runs there (66 CTAs at one column). This build difference is unattributed, and only
      edit (+1.2 %) stands above it.
    - **Short contexts:** the grid follows the selection budget, not the context, so a 3-column call launches it even
      at a few hundred tokens. Each split then holds its share of the keys: about 19 at 600 tokens, one partial
      tile.
    - **Unchanged:** other plain categories (±0.3 %) and TTFT (server side ±1 ms at 1K and 8K).
    - Rejected variants are in §21.
- **Sparse prefill.** BF16, packed BF16 and INT8 KV take two 8-head kernels (2026-12-05). Both use NInfer's
  `qsa_shared_kv` MMA mapping: keys on the MMA's 16 rows, the 8 heads on n = 8. Flash-Next's per-column
  `qsa_prompt` pads the 8 heads to 16 rows. The other storages keep `qsa_prompt`.
  - **Columns before position 4,096: the shared-stage kernel** (`ops/qsa/qsa_prompt_shared.cu`).
    - One CTA per 8 consecutive columns and one KV head. The columns' block union is staged once, one warp a column.
    - Width-invariance is kept. A warp never iterates the union: it forms its column's own tiles through per-lane
      `ldmatrix` row addresses. Its blocks come in ascending order, four a tile, restarting at every span (16 blocks
      for INT8, 8 for BF16). Slots that are not the column's read a zero row.
  - **Later columns: column8** (`ops/qsa/qsa_prompt_column8.cu`). This is `qsa_prompt`'s structure with the 8-head
    mapping:
    - one CTA per (column, KV head);
    - per-warp tiles of the column's list, merged in warp order;
    - two CTAs an SM for INT8, three for BF16 (the query rows pass through the stages).
  - **Routing.** Which kernel serves a column, and its arithmetic, depend on the column alone. A column's bits so
    stay independent of its neighbours and of the call's start.
  - **Why the split at 4,096.** The span restarts cost tiles where selections are sparse. On selections captured
    from a 16K prefill:
    - 1.07x the list's tiles in the first 4K chunk, and 1.49x in the last;
    - the 8 columns' i-th tiles rarely coincide (26.7 distinct blocks of 32 a round at 16K), so a list-order shared
      kernel was rejected (1.1-1.6x slower than `qsa_prompt`).
  - **Speed.** Op bench on those selections, 4,096-column chunks, attention only, cold L2:
    - INT8: 1.74 -> 1.07 ms in the first chunk, 2.26 -> 1.74 ms at 4K-16K;
    - BF16: 2.15 -> 1.09 ms in the first chunk, 2.95 -> 2.66-2.71 ms at 4K-16K.
  - **Not taken from NInfer.** Its INT8 keys decoded as code × scale rounded to FP16. Ours keep exact codes with
    FP32 group-scale partials, as `qsa_prompt` does.
  - **Oracle.** Errors equal `qsa_prompt`'s within 1e-6 relative L2.
- **Oracle.** QSA oracle runs at 16/2 for all 8 storages (today's tests fix 24 heads, `test_qsa.cpp:88-89`), plus
  an FP64 attention reference over the selected sets and an exact top-k oracle.

### 9.3 GDN 16K/32V (D7)

- **Shared with Qwen3.5-35B.** Input projection Q8 [12,288, 2,048] (registered, `gdn_input_proj.h:75`), a/b
  [64, 2,048] BF16 (`gdn_gating_proj.h:59`), conv, recurrent decode, tensor-core chunked prefill and the tree closed
  form. All are Qwen3.5-35B's at the same geometry.
- **New.** A fused replay-conv instance at 16/32 for verify rounds. Today it is 16/48 only
  (`gated_delta_net_replay_record_conv`).
- **Output.** `out_proj` [2,048, 4,096] with the combine epilogue (§9.1).
- **Oracle.** Today's GDN and replay tests at 16/32.
- **The heads' norm in the recurrence's kernel (`GdnHeadNorm`, 2026-12-22).** A decode or verification call's recurrence kernel ends with the
  gated RMSNorm of its own heads, joined over the blocks that hold a column's heads, and gives `gated_rmsnorm`'s bits. The norm's kernel took
  3.3 µs of each of the 30 recurrence layers at four columns.
- **The input projection at 9 to 16 columns (2026-12-22).** The sliced-K tile of eight K warps ran four blocks of 16,384 registers an SM, which
  filled the register file, so the gating projection launched beside it waited 9 to 19 µs for a place. A tile of four warps that keeps two
  sums a warp (`Q8A16SlicedKMmaSchedule`'s `Chains`) gives the eight K slices' bits with half the registers: 18.4 against 20.2 µs cold, 14.3
  against 16.4 with its weights in L2, and the layer 2 to 2.7 µs shorter (four requests, node timelines, RTX 5090).

### 9.4 MoE (D3)

- **One kernel in front of the experts (`moe_front`, 2026-12-22).** In a call of at most 16 columns on resident experts the router, the shared
  expert's score, the top 8, the dispatch and the experts' encoded input come from one grid, with the bits of the four kernels it replaces:
  33 blocks for each eight columns take the router's rows, one plans, one a column encodes (none where the experts read x as it is). One block
  of rows for all 16 columns was slower than the separate kernels (11.6 against 8.8 µs). The planner also writes a
  64-byte line a job, its record, scales and columns, so an expert block reads one line where it read five tables. Wider calls, adapters that
  add to the router's logits, and offloaded banks keep the separate kernels.
- **Weights ahead of the chain (`l2_prefetch`, 2026-12-22).** Between a recurrence layer's input projection and its experts the memory idles for
  about half of the layer: the recurrence, the mixers and the router read little. So from the end of a layer's experts on, eight blocks of
  `prefetch.global.L2` instructions on a stream of their own bring what the next layer's chain reads once its input projection is through: its
  mixer's output projection and the input projection of the layer after it, 36 of the layer's 49 MB of dense weights. A small kernel's own reads
  queue behind a prefetch that is under way, so from five columns on the mixers' small matrices, the router and the gating projection come with
  it; up to four the experts are over too soon for more. The experts' weights leave L2 first (an evict-first policy on their copies), else
  they push these out. The prefetch is itself a consumer that waits for the experts, which starts it about a microsecond sooner than an event.
  Started behind the mixers instead it lost (81 to 103 µs a layer at 5 to 7 columns), and twelve or sixteen blocks lengthened every width. The
  same step did not pay on Flash-Next (uploads push the lines out), on the 27B and Nano (their projections compute for as long as the memory
  takes) or on Muse (2 % longer rounds beside its 4-bit terms).
- **The recurrence's serial steps (2026-12-22).** A decode or verification column's update, norm and read-out waited on one long chain of shuffles. A
  transition's sums fold together, a column's read-out runs beside the next column's transition, a query's and a key's norms take one fold of
  four, SiLU has no branch on the values that occur, and every read of the state comes before the first write (the compiler moves no load across
  a store). The down pass of the experts and the input projection let their successor's blocks take their places early. The same bits.
- **A recurrence layer** of 1 to 8 columns after all of this, median µs of node timelines (RTX 5090): 50.1 55.7 59.6 63.5 67.5 72.8 80.4 84.0; before the
  last three points 52.5 57.3 63.0 66.7 71.5 76.7 84.3 87.9, and without the prefetch 55.5 / 64.2 / 77.9 / 99.1 at 1, 2, 4 and 8. With four requests, 16
  columns: 149.5 → 139.7.

- **Router.** [257, 2,048], 256 experts plus the shared-gate row, in FP32 (`projection_fp32`). Top-8, renormalization
  and the shared sigmoid run in one CTA, router weights loaded before the PDL wait (L14).

**The owner's rule (2026-12-04, two messages).**

- A4 only if the model was trained in 4-bit or A4 is clearly the proper inference approach.
- Otherwise 8-bit, but only where it is appreciably faster than 16-bit; 16-bit where it is not.
- Dense layers take 8-bit activations only if Qwen's own FP8 release does.
- Opt-ins for the other precisions.

**What the sources say.**

- **Qwen's own quantized release** (`Qwen/Qwen4-35B-A3B-FP8`) quantizes only the routed experts (main and MTP), as
  W8A8 FP8 with dynamic activations: `activation_scheme: dynamic`, 128×128 weight blocks.
  - **Every dense module stays BF16, weights and activations:** GDN, QSA, indexer, shared expert, router, HC, PLE
    projections, head and embedding.
  - **So dense activations stay 16-bit in decode.** `--a8-activations` takes prompts only on Qwen4-35B-A3B and is Dense8's
    default since 2026-12-12 (owner; bullet in the expert-activation rules below). L24 measured 8-bit dense decode 15-27 %
    slower anyway.
  - **Dense weights.** The release keeps dense weights BF16 too. Dense8's 8-bit dense weights remain the owner's
    decision (O2). They buy ~20 % of plain decode (317-337 against 262-280 tok/s, §8). That is the appreciable speed
    the rule asks for, and the exact artifact keeps the BF16 option.
- **RadixArk's W4A4** is post-training quantization with calibrated static input scales (ModelOpt 0.48,
  `local_hessian`, 512 × 2,048 Nemotron tokens). Local Inference Lab's new checkpoint is also post-training.
- **SGLang's RTX 5090 recipe** runs W4A16 (Marlin).
- **No source says the model was trained in 4-bit.** So A4 is an opt-in, not the default.

**Can 8-bit be faster than 16-bit?** No isolated measurement of 8-bit against 16-bit experts exists yet; P1's bench
provides it. What Infernix has measured on Inkling 2's resident NVFP4 experts (RTX 5090, `inkling2_mini-design.md`
§10-§11, 2026-11-23 and 12-01), with what each comparison actually varies:

| Comparison on Inkling 2 | Measured | What it isolates |
|---|---|---|
| Decode: `--a8-activations` (Q8 dense weights; 8-bit dense and expert inputs) against `--q8-weights` (Q8 dense weights; 16-bit dense inputs; the checkpoint's W4A4 experts) | one column 4.56 against 4.47-4.52 ms a round; eight columns 9.47 against 9.16 ms; tg128 215-217 against 219-221 tok/s | **Confounded.** Dense input precision and expert arithmetic change together, and L24's dense slowdown alone could explain the 1-3 %. It is not an expert 8-bit against 16-bit measurement |
| Prompt experts, int8 A8 → two-term FP4, dense side unchanged (both `--a8-activations`) | 4,096 columns 271.3 → 203.2 ms; KLD 0.01067 against 0.01065-0.01066 | **Clean.** Two-term FP4 is 25 % faster than int8 A8 at equal KLD |
| Prompt experts, exact A16 limbs → BF16 tensor cores, dense side unchanged (both `--a16-activations`) | 4,096 columns 386.5 → 280.9 ms | **Clean.** This is A16's fastest prompt route |
| 203.2 ms (`--a8-activations`) against 280.9 ms (`--a16-activations`) | 28 % less time | **Cross-configuration.** Dense weights and inputs differ too |

**Decode experts, measured (2026-12-04).** `infernix_offloaded_moe_wide_bench --tokens 1,2,4,8 --cold --staging-slots 0
--placement frames --graph` (one layer's routed experts as a decode or verification round replays them, L2 flushed,
RTX 5090), the 16-bit route (`--activation a16`) against the 8-bit one (`a8`) at the 35B's 2048/512 (`--geometry 35b`),
and against the two-term FP4 decode route (`--narrow a4r`, fast path `expert-a4-residual-decode`) at Flash-Next's
2560/640, the only geometry it is built for:

| Columns | 35B 16-bit | 35B int8 A8 | Flash-Next 16-bit | Flash-Next int8 A8 | Flash-Next two-term FP4 |
|---|---|---|---|---|---|
| 1 | 18.5 µs | 18.5 µs | 26.7 µs | 30.8 µs | 45.7 µs |
| 2 | 26.7 | 28.7 | 43.0 | 47.1 | 68.2 |
| 4 | 43.0 | 45.1 | 71.7 | 77.9 | 121.4 |
| 8 | 63.5 | 71.7 | 116.8 | 127.0 | 191.2 |

The 16-bit route is the fastest at every width (repeated 16-bit runs gave the same medians and hashes). The two-term
decode kernels (one pass per column on SIMT half2 products) take 64-71 % longer than the 16-bit row-pair and tensor-core
kernels, so they are not ported to 2048/512; int8 A8 is level at one column and 5-13 % slower from two. Decode and
verification stay exact A16, as predicted.

**Prompt experts, measured (2026-12-04).** `infernix_bench` (Dense8, INT8 KV, production drafting, 3 repetitions after
a warm-up, arms D A A3 A3 A D), the default exact A16 limbs against `--fast-path expert-a4-residual` (two terms) and
`expert-a4-residual-3` (three): pp4096 15,888 / 21,400-21,419 / 20,479-20,482 tok/s; pp16384 15,737 / 20,680-20,696 /
19,800-19,817. Two terms are 34.8 % and 31.5 % faster and three 28.9 % and 25.9 %, past the 5 % bar; two terms are
registered (the owner's fast-path rule of 2026-12-04: registered where measured faster, with no significant precision
loss, no certification run). That comparison ran against the limb route; A16's fastest prompt route, BF16 tensor cores
(Inkling 2's `b16.cu` design, built at 2048/512 on 2026-12-05, below), was re-measured against both (the same
command and conditions, untimed GPU shared with other sessions, so indicative; arms L B D D B L, one build: L
`--a16-activations` on the limbs through a temporary switch, removed since, B `--a16-activations` on BF16 tensor
cores, D the default two-term route): pp4096 L 15,935-15,949, B 18,841-18,853 (+18.2 % over L), D 21,445-21,466
tok/s; pp16384 L 15,749-15,763, B 18,364-18,367 (+16.5 %), D 20,691-20,701. Two terms stay 13.9 % (pp4096) and
12.7 % (pp16384) faster than A16's fastest route, past the 5 % bar, so the prompt class keeps two-term FP4 by
default; `--a16-activations` and `--reproducible` take the BF16 route. Op bench (one layer's routed experts in
frames, `infernix_offloaded_moe_wide_bench --geometry 35b --staging-slots 0`, limbs / BF16 / two terms): 9 columns
77-88 / 67 / 115 µs, 64 301-303 / 245 / 302, 256 486-487 / 374 / 384, 1,024 1,085-1,088 / 626 / 423, 4,096
2,334-2,346 / 1,454-1,462 / 780, 16,384 8,289-8,299 / 5,120-5,123 / 2,629.

**Prompt experts, 2026-12-05 and 2026-12-06.** The owner set A16 prompts on both artifacts on 2026-12-05 (BF16 tensor
cores; the bit-exact artifact first, then Dense8), the two-term route becoming `--a8-activations`' and an opt-in. The
owner's rule of 2026-12-06: three A4 terms in place of the 16-bit prompt experts where their quality is about the
16-bit route's and they are faster than the fastest 16-bit route. On Dense8, KL from the bit-exact artifact's lossless
route (4,096-token windows, stride 3,072, 112,641 positions, INT8 KV): 16-bit 0.019344 (top-1 94.31 %), three terms
0.019360 (94.28 %), two 0.019709 (94.21 %); from Dense8's 16-bit route, three terms 0.011463 and two 0.012275. Against
the 16-bit prompt experts with the TMA-fed `q8-dual-int8` and the exact combine fold (infernix-serve, INT8 KV,
drafting off, one generated token, arms A B B A, median of the per-prompt changes, RTX 5090): ~8K tokens +7.43 % (12
of 12 prompts), ~1K +5.39 % (63 of 100), ~600 +2.36 % (58 of 100), ~300 -0.31 % (49 of 100: level within the
resolution). `expert-a4-residual-3` is registered on Dense8, and on the bit-exact artifact once timed (KL 0.018876,
top-1 94.45 %, against its 16-bit route's 0.018633 and 94.43 %; the same conditions, both arms one binary: ~8K
+7.72 % (12 of 12), ~1K +0.81 % (52 of 100; each prompt's faster run +6.79 %, 75 of 100), ~600 +4.70 % (69 of 100),
~300 +3.25 % (60 of 100)); the FP8 artifact's block-FP8 banks take no A4 route. Under `--a8-activations` two terms stay: three are 6.04 % slower
there at ~8K (0 of 12). The A4 routes take prompt calls only: before 2026-12-06 a verification call's experts of more
than eight columns took them too, against "decode and verification stay exact A16" above.

Narrowing three terms' cost against two (2026-12-06; prompts at ~8K, the same conditions: two terms +13.65 % over
16-bit, three +7.43 %):

- **Three x terms, two h terms:** +11.71 % over 16-bit. It keeps 62.6 % of three terms' KL gain over two from Dense8's
  16-bit route (bar 75 %) with top-1 0.12 points below three terms (bar 0.1); from the lossless route KL 0.019445
  (top-1 94.25 %). The owner kept three terms as the default (2026-12-06) and this route as an opt-in,
  `--fast-path expert-a4-residual-3h2` (`WideA16::kA4Residual3H2`: the three-term gate/up GEMM and the two-term down
  GEMM, no kernel of its own), registered nowhere; where asked it takes the place of the other A4 routes, under
  `--a8-activations` too. Under `--a8-activations` it is 4.28 % slower than two terms (three: 6.04 %; KL from the
  lossless route 0.023230 against two terms' 0.023478), so two terms stay that option's route.
- **Two x terms, three h terms:** recovers 61 % of the op time but keeps only 28 % of the KL gain: rejected.
- **x terms gathered by the gate/up producer per token row** (one bulk copy a row a stage, instead of written per
  entry): two designs, both 1.3-6.3 % slower at the op level, rejected. The three-term instances spill, but the
  unspilled two-term ones lose too.
- **Unordered FP32 atomic expert sum** in place of the exact combine fold: the producer's atomics cost 86-95 µs a
  layer against the fold's 58 µs saving in the consumer, a net 28-37 µs a layer slower: rejected.
- **A 2:4-sparse third term** (sm_120a sparse block-scaled FP4 MMA): rejected on structure before building. ptxas
  accepts `mma.sp` `kind::mxf4nvf4` with scale vectors of 2X and 4X only, at most one scale per 32 K, while the NVFP4
  weights carry one per 16 K.

**Predictions for the 35B [E].**

- **Decode and verify.** Each expert reads its 4-bit weights once a token whatever the activation width, so these
  calls are bound by weight bandwidth. 8-bit only adds the encode. Predicted: 8-bit not appreciably faster, so
  **16-bit (exact A16)**.
- **Prompt calls.** Two-term FP4 runs on the FP4 tensor cores, which are faster than BF16. Predicted: appreciably
  faster than A16's BF16 route, so **two-term FP4**, an 8-bit-class precision run on FP4 hardware.

**The rule, fixed before any 35B measurement.** It is applied per route class on the same build, artifact (Dense8)
and battery.

- **Prompt calls.**
  - **Two-term FP4** if it passes the numerical acceptance policy against exact A16, as a registered fast path, and
    pp4096 is ≥ 5 % faster than A16's fastest prompt route (BF16 tensor cores).
  - **Otherwise int8 A8**, if it passes the same policy and is ≥ 5 % faster.
  - **Otherwise A16.**
- **Decode and verify calls.**
  - **A8** only if plain tg256 and the recommended drafted decode (B3) are both ≥ 3 % faster than A16, with no
    battery row slower beyond run-to-run spread.
  - **Otherwise A16 (exact)**, the predicted outcome.
- **Comparator.** A16's fastest route at each width, not only the exact limb route.
- **Reporting.** The result is reported per class, even if it differs from the prediction.
- **Thresholds.** The 5 % and 3 % are this plan's reading of "appreciably faster". The owner can change them before
  anything is measured.

**Qwen's FP8 format.**

- **The experts as Qwen stores them** (FP8 block-128, 32.2 GB, 39.7 GB GPU-resident in vLLM's recipe) do not fit
  beside the rest of the model on 32 GB. They would double the experts' bytes a token, so they would be slower.
- **Qwen's FP8 activation codec** (dynamic E4M3 per token and 128 values) for NVFP4 weights is [U]: no such expert
  kernel exists in Infernix. NVFP4's per-16 weight scales do not fit inside one k32 FP8 MMA step. It is not assumed
  faster or more precise than the measured routes above.
- **An amalgam** that takes some layers' experts from Qwen's FP8 release is legitimate under the owner's condition:
  RadixArk's and Local Inference Lab's NVFP4 experts are post-training quantized, not quantization-trained. It is a
  P3 experiment (§6.1).

**Invariance.**

- **A16** is the same at every width within a class. A16's decode class (narrow kernels and the limb wide route) gives
  identical bits at every width, and its prompt class (the BF16 route, every job of a prompt call) one arithmetic at
  every width, so a token never depends on prefill chunk width or on the columns other lanes route to the same expert
  (a one-token prompt call is decode-form: below).
- **W4A4 is too at 2048/512, for shared-scale banks (since 2026-12-05).** Its narrow kernels (`narrow_a4_fp4.cuh`)
  run the wide GEMM's arithmetic, so a narrow job's outputs are the wide route's to the bit (op test criterion W).
  Before, they summed exactly in int64 while the wide GEMM summed in the tensor core's FP32 order, as on Flash-Next
  (`wide_expert.h`), so an expert's bits followed its entry count in the call. Flash-Next and split-scale banks keep
  that split (`moe_routes_by_width` stays true for W4A4 banks; the route goes by the reference call's counts,
  `route_offsets`).
- **Prompt and decode classes differ by contract.**
  - **Prompt class.** Each prompt arithmetic (two-term FP4, int8 A8, A16) runs one arithmetic at every prompt width,
    as Inkling 2's prompt route does. A prompt column's bits never depend on the call.
  - **Decode class.** Decode and verify keep their own arithmetic.
  - **Consequence.** This is request-invariant but not prompt/decode-equivalent.
  - **Tests.** Resumed-equals-cold, equal bits across chunk widths, and plain equals verify.
- **Int8 A8 has two width classes.** Calls of ≤ 128 columns run every job on the 8-bit narrow kernels; wider calls run
  int8 tiles. The class follows the reference call's width (`route_columns`), so a chunk tail, a short prompt or a
  prefix-cache resume takes the class the full chunk would.
- **`--reproducible`** runs A16 in both classes on the exact limbs (the owner's decision, 2026-12-20). From 2026-12-05 its
  prefill calls ran the BF16 tensor-core prompt route (below) where the experts were resident, while offloaded experts,
  which have no such route, ran the limbs. A start falls back to offloaded experts when other programs hold the VRAM
  (`ResidentExpertsRefused`), so a request's output followed the free VRAM at launch (other tokens from the 27th).
  `infernix_qwen4_expert_placement_real_test` holds the two placements to the same bits. **`--lossless`** keeps its own correctly rounded kernels.
- **Dense8's default prompt class is int8 A8 and two-term FP4 (owner, 2026-12-12).** Dense8's default route takes
  `--a8-activations`' prompt routes (`models::qwen4::resolve_a8_activations`). It reads the stored formats from the
  first load plan, since config.json does not say them, and the start then replans with the 8-bit parent copies; the
  resolved options record it. Against the 16-bit class (RTX 5090, INT8 KV, 2026-12-11):
  - **Prompts:** +27.6 % at ~8K tokens, +23.3 % at ~64K.
  - **KL from Qwen's FP8 model:** 0.068791 against 0.066477 (512-token windows) and 0.052546 against 0.049695 (4,096),
    below SGLang's 0.070627 and 0.053554.
  - **Decode:** level, plain and DFlash2, except one prose prompt (−7.6 %, acceptance).
  - **VRAM:** 205 MiB more for the 8-bit parent copies.
  - **Decode reads the 8-bit parents too (`A8Routes::qsa_parent_q8`, owner, 2026-12-12).** Decode and verification read
    the QSA parents [9,856, 2,048] through those copies on 16-bit activations (`select_q8_n9856_k2048`: 23.7-26.7 →
    12.9-15.6 µs at 1-16 columns, level at 64). It is a weight route, so the shared expert keeps its early fork.
    Against the BF16 parents: plain decode +4.2 to +4.4 % on code, edit, math and prose prompts; one-lane DFlash2 +1.4 /
    +2.1 / +6.8 % on code, edit and prose but −2.9 % on math, whose text and acceptance changed (403 of 569 drafts
    accepted against 395 of 523; a verified column 2.7 % cheaper, its rounds 10.6 % longer each; code / edit 2.0 /
    2.3 % cheaper a column, prose 0.4 % dearer); four lanes level (+1.4 %, inside the 1.8 % between identical runs);
    64 WikiText-2 segments of 512 + 256 tokens at one lane +1.0 % (three processes an arm, ranges apart: 2.8 % less a
    round, 1.7 % fewer accepted drafts). KL 0.066850 against 0.066930 (512) and 0.049648 against 0.050128 (4,096).
    It failed its pre-registered bar (every category faster, plain and drafted) on math alone; the owner adopted it
    with that prompt's loss, as long as everything else was faster.

  `--a16-activations` keeps the 16-bit class on both NVFP4 artifacts: three A4 prompt-expert terms (16-bit's error in
  less time, below), two int8 limbs and 16-bit mixer operands. `--no-fast-path expert-a4-residual-3` beside it gives
  the prompt experts the BF16 route, which `--a16-activations` meant from 2026-12-05 to 2026-12-12.
- **Which calls are prompt calls.** Calls the Forward runs eagerly (`Forward::check_call`): prefill chunks of two or more
  columns, prefill groups, scoring windows, and forced tokens of two or more (a thinking control's tokens, each row in
  its own one-row call of its own length, so its width depends on that request alone). A one-token call (a prompt's one-token last call, a one-token prompt) is a decode-form call
  and takes the decode class; its place is fixed by the prompt's length and the chunk grid, so the reproducible route
  stays request-invariant. The prefix cache already publishes only prefill-computed state without free cache resume.
- **Fast paths.** A route whose bits depend on placement or co-routed columns is a fast path, never a default. On
  FP4-Local, CPU-served experts computing exactly beside GPU A4 terms broke resumed-equals-cold; nothing here is
  CPU-served.

- **Arithmetic two-term FP4 (prompt class).** Each row's 16-value blocks are scaled and encoded as two NVFP4 blocks,
  the second holding the first's remainder. They run on the block-scaled `mxf4nvf4` grouped GEMM with the second term
  as an extra K step. This is Inkling 2's `wide.cu` two-term route, re-tiled for 2048/512.
- **Arithmetic int8 A8 (`--a8-activations`).** x and h are quantized per 32-value slice to int8 codes with an FP32
  scale.
  - **Block products.** P_b = Σ c2(w) q_j is the exact int32 product of a 16-value weight block.
  - **Sum.** acc = fma(P_b · S_b, d_s, acc) over the blocks in order, then y = bf16(fl32(fl32(acc · 2⁻¹⁰) · m))
    (`nvfp4_a8.h`).
  - **Narrow route.** The 8-bit narrow kernels, for calls of ≤ 128 columns.
  - **Wide route.** Int8 tensor-core tiles (`wide_expert_a8.cuh`) for wider prompt calls.
- **Arithmetic A16 (the predicted decode default; `--a16-activations` for prompts too; the reproducible and lossless
  routes).**
  - **Decode and verify kernels.** Flash-Next's exact W4A16: x and h as 21-bit fixed point per column, exact integer
    tensor-core sums. The same bits at every width and on every kernel. `--reproducible`, `--lossless` and offloaded experts take them in every
    call, the default route with resident experts past 32 columns (and past 8 where the call cannot split its larger experts).
  - **Resident experts' decode and verify kernels on the default route (`NarrowA16::kBf16`, `cuda/narrow_b16_mma.cuh`, 2026-12-22).** The exact
    gate/up kernel issues 509 instructions a warp for eight 144-byte units, 16 of them tensor-core products, and took 26 µs for the 24 experts
    of four columns, whose weights are there in 16. On BF16 tensor cores a unit is one product: x and h as stored, a weight exactly c · S in
    BF16, an output's 16-element blocks in four FP32 chains, by half and by parity of K, added in a fixed order. So a column's bits depend
    neither on its job's other columns nor on the call's width up to 32 columns. Two blocks an SM with a ring of three stages up to three
    columns, three with two stages from four on. A recurrence layer of 2 / 4 / 6 columns: 57.6 / 67.3 / 77.3 µs against 59.1 / 71.9 / 81.7
    exact (node timelines, RTX 5090). Served replies of 512 tokens, one request, the same engine with and without them (A B B A): JSON 1,644 to 1,710 tok/s, an
    essay 543 to 577, conversation 652 to 658; sampled, 1,656 to 1,688, 520 to 579 and 641 to 715 (the texts differ). Oracle and model-level check: model-quality.md §6.8.
  - **Prompt calls.** Under `--reproducible` (since 2026-12-20) the same exact sums, resident or offloaded. On the default route with resident experts and without the A4 terms: BF16 tensor cores with one chain over K's 16-blocks in order (Inkling 2's `b16.cu` form), built
    2026-12-05 as `WideA16::kBf16` (`ops/offloaded_sparse_moe/cuda/wide_expert_b16.cu`, templated on the expert
    geometry, instantiated at 2048/512). Every job of a prompt call takes it, whatever its column count (the shared
    job too), so neither the narrow kernels nor a job's column count enter a prompt column's bits: x and h as stored,
    each weight exactly c · S in BF16, the hardware's FP32 accumulate, y = bf16(acc · 2^10 · α), h =
    `canon::swiglu_bf16`, a non-finite accumulator giving the canonical NaN. Tiles of 16 columns (calls of up to 256
    columns, two CTAs an SM) or 64 (one an SM) give the same bits. Resident banks only (no CPU or fetch channel).
    Oracle (`infernix_offloaded_moe_b16_test`, 9 to 16,384 columns, skewed popularity, the shared expert last): see
    model-quality.md §6.8.
- **Arithmetic W4A4 (`--expert-a4-activations`; built 2026-12-05, opt-in, never a default).** The checkpoint's
  static input scales, canonical A4 as on Flash-Next (Flash-Next §16.2). Flash-Next's kernels are templated on the
  expert geometry (`a4_shape`: 2560/640 and 2048/512), not copied; resident banks only (the CPU engine that serves an
  offloaded bank's misses computes W4A4 at 2560/640 alone, so an offloaded 35B start with the option is refused), and
  the design reference's A4 inputs (`--lossless --reference`) stay Flash-Next's.
  - **Prompt calls only (since 2026-12-05, the owner's decision).** The option is a prompt-class arithmetic: the banks
    stay 16-bit (`MoeConfig::a16_experts`, A16 scalars), `MoeConfig::a4_prompts` keeps the checkpoint's W4A4 scalars
    beside them (`ExpertBank::prompt_scales`, `MoeParameters::prompt_scales`), and a prompt call (an eager chunk,
    `Forward::expert_call_activation`) runs every job on the W4A4 routes below. Decode and verification keep the
    16-bit decode class (the exact narrow kernels and limbs), so generated tokens' experts are the default's. W4A4 in
    every call measured too little at decode to keep (Dense8, INT8 KV, DFlash2 auto, decode_quality_gen 16 x (512 +
    256), decode phase): one lane 0.3-0.6 % slower sampled and level greedy, two lanes about 2 % and four about 4 %
    faster a round. Consequences: the fast-path configuration is the 16-bit one (`a4_experts` names the banks; the
    4-bit-expert 35B rows were removed); saved prefix-cache states record `prompt_experts=w4a4`; `--lossless` keeps
    its own kernels (the option has no effect there, as before). Flash-Next's FP4-Local keeps W4A4 in every call
    (NVIDIA's specification). The same 16-bit decode on Flash-Next's W4A4 banks and Inkling 2 measured 17-34 % slower
    at their drafters' verify widths (2026-12-05), so they keep their 4-bit decode until faster 16-bit decode kernels
    exist. Since 2026-12-05 the option's prompt calls also take `--a8-activations`' 8-bit dense route on Dense8
    (`a4_prompt_dense_routes`: the wide Q8 dense projections on one int8 code per value, and since the mixers' 8-bit
    prefill route also the Q8 hyper-connection mixers (`hc_prefill`); not under `--reproducible`), so the 4-bit option
    is never more precise or slower in prompts than the 8-bit one. With the mixers (the merged build against 23a8527e3; Dense8, INT8 KV, DFlash2 auto, O N N O): pp4096 29,759-29,980 → 30,650-30,731 tok/s (+2.7 %), pp16384 28,163-28,202 → 28,791-28,834 (+2.2 %); with `--a8-activations` added 30,591-30,683 and 28,741-28,828 (level). With it (Dense8, INT8 KV,
    DFlash2 auto, RTX 5090, 2026-12-05, one build, P/PA/PA/P after a discarded warm-up): pp4096 29,130-29,185 and
    pp16384 27,522-27,528 tok/s, the same as with `--a8-activations` added (29,139-29,151 and 27,512-27,547), so the
    remaining gap to it is closed; the reproducible route's prompt bits stay equal across call widths
    (prefill_width_real, 24 comparisons). The route admits a projection by its shape alone, so every prompt width takes
    it, and it is the one-limb instance of the kernel whose two-limb default that test covers. Measured before that
    change, on an earlier build (before the hyper-connection prefill squash, Dense8 prompts +2.0 %) (Dense8, INT8 KV,
    DFlash2 auto, RTX 5090, 2026-12-05): prompts pp4096 26,162-26,213 and pp16384 24,795-24,821 tok/s (the 16-bit
    default 21,822-21,876 and 20,972-20,988; with `--a8-activations` 28,604-28,609 and 27,007-27,027); eight-lane
    decode level with the default's (25.64-25.82 against 25.67-25.90 s); with one and two lanes the generated text
    differs, so acceptance does, at the default's time per step (one lane sampled 4.72 against 4.79 ms).
  - **Narrow route.** Jobs of at most 8 columns, in calls of any width: the tensor-core narrow kernels (s8 MMA on
    doubled codes, L9; x encoded once a column from 2 columns, L10), 16 gate/up and 32 down CTAs a job. (Flash-Next
    keeps a wider call's narrow jobs on the one-column kernels, its measured choice; at 2048/512 they made a
    512-column call 769 us against 429 us here, the same output hashes.) A bank whose experts' gate and up scales
    differ takes the one-column kernels (36,864-byte gate/up slices, two CTAs an SM). Both sum exactly in int64: the
    canonical arithmetic's bits. Since 2026-12-05 a shared-scale bank's narrow jobs take the block-scaled FP4 kernels
    instead (`narrow_a4_fp4.cuh`, the same CTA shapes without the K split): x and h in the W4A4 plane layout, each
    output one chain of m16n8k64 steps from the wide kernel's own B fragments (`rg16_fragments.cuh`), y =
    bf16_rn(acc alpha), so a narrow job gives the wide route's bits. Op bench (frames, cold L2, CUDA graph): 1 / 2 / 4 /
    8 columns 22.5 / 30.7 / 43.0 / 65.5 -> 18.5 / 28.7 / 38.9 / 63.5 us, 128 / 512-column calls -4.6 / -2 %; the
    output hashes equalled the int64 kernels' at every width on the bench's records.
  - **Wide route.** The grouped `mxf4nvf4.block_scale` m16n8k64 pipeline (L13) at G = 2048/512: 8 gate/up and 16 down
    128-row blocks, 16 and 4 K tiles; 64-token warp tiles from 512 columns an expert. The A4(h) row reuses the entry's
    h block row (896 bytes), the A4(x) row is 1,152 bytes. A bank whose experts each have one gate (= up) input scale
    (`a4_shared_input`) writes the A4(x) rows by column: one CTA reads a column once and writes the row of each of
    its dispatched entries at that entry's own expert's scale, quantizing again only where the scale differs from the
    entry before it. Narrow entries' rows are written too, so the FP4 narrow kernels skip their encode. NVIDIA's and
    RadixArk's checkpoints have one scale for a layer's routed experts, so a column is quantized once; QUASAR's has one
    per expert, so it is quantized up to eight times from the one read (until 2027-01-01 the by-column encode needed
    the layer-wide scale, and a per-expert bank took the per-entry encode, 113 us a layer at pp4096 by nsys; the same
    bytes either way). The gate/up epilogue encodes A4(h) on the conversion instructions (the canonical
    E4M3 and E2M1 encoders' codes for every non-NaN binary32, NaN mapped to theirs) and skips the 16-column MMA tiles
    past a tile's valid columns; Flash-Next's instances keep their code.
  - **Bits.** Wide, and narrow on a shared-scale bank, in FP32 tensor-core order (one arithmetic at every width);
    a split-scale bank's narrow exact (see Invariance); qualified against the FP64 oracle.
  - **Qualification (2026-12-05, RTX 5090).** `infernix_offloaded_moe_a4_geometries_test`: 32 experts top 8 plus the
    shared expert as the call's last job, resident / frames / 64 staging slots, 1-8, 24, 65, 160, 1,024, 4,096 and
    16,384 columns, a bank with split gate/up scales, a bank with one gate and one down input scale for every routed
    expert (the per-column A4(x) encode; 2 to 16,384 columns), +Inf and NaN inputs; Flash-Next's geometry as the oracle's
    control. Every narrow entry equals the canonical arithmetic bit for bit; every wide output lies inside the FP32
    bound of the exact down sums over its own A4(h); wide A4(h) equal the canonical A4(h) (relative L2 0 at 2048/512,
    one entry 0.0045 at Flash-Next's 4,096); end to end against the FP64 chain the wide entries' mean relative L2 is
    1.60-1.67e-3, equal to the canonical arithmetic's, worst 2.3e-3; every placement and rerun bit-identical.
  - **Speed, op level (indicative: untimed slot, no quiet lock; RTX 5090, 2026-12-05).**
    `infernix_offloaded_moe_wide_bench --geometry 35b`, medians of two interleaved runs each. Decode (`--tokens 1,2,4,8
    --cold --staging-slots 0 --placement frames --graph`): W4A4 22.5 / 30.8 / 43.0 / 65.6 us against the 16-bit
    default's 18.5 / 24.6 / 43.0 / 63.5 (22 % and 25 % slower at 1 and 2 columns, level at 4, 3 % slower at 8; the
    A4 encode of x and h is on the critical path, the weight bytes are the same). Prompt calls (`--staging-slots 0
    --placement frames`): W4A4 390-392 / 415 / 429 / 448-457 / 673-677 / 2,153 us at 128 / 256 / 512 / 1,024 / 4,096 /
    16,384 columns against the default two-term FP4 route's 357-359 / 383-384 / 417-418 / 423-431 / 779-785 /
    2,619-2,620 (9 %, 8 %, 3 % and 4-6 % slower up to 1,024 columns; 13-14 % and 18 % faster at 4,096 and 16,384) and
    the exact limbs' 782-791 / 1,092 / 2,338-2,347 / 8,322-8,324 at 512 / 1,024 / 4,096 / 16,384. So W4A4 is not
    faster at decode and is faster only on wide prompt calls; the rule (A4 only if trained in 4-bit) keeps it an
    opt-in either way. No end-to-end measurement.
  - **Prompt-call speed work (2026-12-05, RTX 5090, CUDA 13.4, timed slots).** Diagnosis (nsys pp4096 per layer:
    gate/up GEMM 320 us, down 172 us, A4(x) encode 113 us; ncu of the gate/up kernel): the K loop ran its LSU pipe at
    64 % and the tensor pipe at 33 % (a warp per K tile: 16 MMAs beside ~44 LDS, 27 LOP3, 21 PRMT for the rg16 B
    decode), the instructions outside the K loop (the epilogue's canonical SwiGLU and A4(h), tile setup, the producer)
    were half the kernel's executed instructions, and the WarpTile64 instance at 16,384 columns ran 21 % occupancy
    (145 registers). Landed: the per-column A4(x) encode, the
    conversion-instruction encoders and the idle-tile skips above; the narrower calls' GEMM takes `ScheduleA4Skip`.
    Op bench (`--geometry 35b --staging-slots 0 --placement frames --layer-input-scales --distinct 256`: every expert its
    own record, best of three interleaved runs; the bits equal at every width): 376 / 411 / 437 / 664 / 2,140 us at 128
    / 512 / 1,024 / 4,096 / 16,384 columns before, 319 / 362 / 384 / 566 / 1,746 after (-15 %, -12 %, -12 %, -15 %,
    -18 %); the per-column encode is -11 to -15 % alone, the encoders -0.5 to -4 % (the most at 16,384; +1 % at
    1,024), the skip -1 % at 4,096. The two-term route on the same records: 353 / 414 / 427 / 775 / 2,619 (W4A4 now
    takes 10 %, 13 %, 10 %, 27 % and 33 % less time). The GEMM schedules tried (`ScheduleA4Skip`'s comment) were
    within ±2 % or slower. No single pipe
    limits the K loop (its top stalls are the LDS queue, fixed-latency dependencies and stage waits); why the tensor
    pipe stays near a third busy is not established. A trivial epilogue (a probe, not shipped)
    would save only 7 % at 4,096 and 13 % at 16,384. End to end (`infernix_bench`, Dense8, INT8 KV, `--spec dflash2
    --draft-tokens auto --lm-head-draft -p 4096,16384 -r 3 --warmup 1`, B N N B): `--expert-a4-activations`
    25,830 -> 26,615 tok/s at pp4096 (+3.0 %) and 24,573 -> 25,207 at pp16384 (+2.6 %); with `--a8-activations` too
    28,344 -> 29,179 (+2.9 %) and 26,797 -> 27,506 (+2.6 %), against `--a8-activations` alone (two-term FP4 experts)
    27,338 and 25,847 in the same window. `--prefill-chunk 8192` / `16384` with the option: pp16384 25,333 / 25,766
    (+0.5 % / +2.2 % against the default 4,096 chunk), pp4096 26,273 / 25,758 (-1.3 % / -3.2 %); the old kernels gain
    the same at pp16384 (+0.9 % / +2.5 %).
  - **A scale per expert (QUASAR's checkpoint, 2027-01-01).** 132 to 198 of a layer's 256 gate input scales differ. Each
    code of the by-column encode is a multiplication by the scale's shared reciprocal with one FMA correction
    (`canon::a4_quotient`), compared with the division on 11.8e9 quotients and at the range's edges (criterion Q of
    `infernix_offloaded_moe_a4_geometries_test`: none differs); criterion X compares every A4(x) row with the canonical
    one at its own expert's scale. The engine's 25,500 scored prompt positions are the same with the per-entry encode and
    with this one, byte for byte. Op bench (`--geometry 35b --activation a4 --staging-slots 0 --placement frames
    --distinct 256`, medians of two interleaved runs, us):

    | Columns | own scales, before | after | layer scale (`--layer-input-scales`), before | after |
    |---|---|---|---|---|
    | 128 | 370 / 356 | 286 / 286 | 286 / 288 | 280 / 282 |
    | 1,024 | 412 / 409 | 358 / 327 | 327 / 329 | 369 / 319 |
    | 4,096 | 693 / 692 | 583 / 584 | 581 / 582 | 566 / 574 |
    | 16,384 | 2,021 / 1,992 | 1,931 / 1,779 | 1,791 / 1,785 | 1,808 / 1,819 |

    So an expert's own scale costs what a layer's does, and the layer-wide case reads 1 to 3 % less at 4,096 columns and
    1 to 2 % more at 16,384. Below 128 columns the runs of one build vary by more than the builds differ. End to end
    (QUASAR, INT8 KV, `-p 4096,16384 -r 4`, three processes an arm): 28,034 -> 28,746 tok/s at pp4096 and 27,529 -> 28,203
    at pp16384 (+2.5 %), against NVIDIA's artifact with the option at 28,860 and 28,336 (memory at 15,801 MHz).
  - **QUASAR's weights against NVIDIA's and its card's claims (2027-01-02).** Reference: Qwen's BF16 release in FP32 by
    Hugging Face Transformers 5.27.1, with the routed experts of each checkpoint exchanged into it (no Infernix code).
    - *The card reproduces.* WikiText-2, 48 chunks of 2,048 tokens, 4-bit inputs: BF16 perplexity 7.18 (card 7.19),
      RadixArk KL 0.0868 (0.0869) and perplexity 7.27 (7.27), QUASAR 0.0806 (0.0816) and 6.88 (6.87) with one input
      scale a layer, the widest of its experts' (what vLLM's TRT-LLM and CUTLASS backends do); with each expert's own,
      0.0838. NVIDIA's checkpoint, which the card leaves out: 0.0882. Without input quantization the order turns: QUASAR
      0.0558, NVIDIA 0.0543, RadixArk 0.0539 (QUASAR +2.9 % [+0.0005, +0.0027] and +3.6 %).
    - *NVIDIA's weights are not trained.* On layers 0, 13, 26 and 39 every code of NVIDIA's (and RadixArk's) is the
      nearest to Qwen's BF16 weight at the stored scale, but for ties (0.02 %); of QUASAR's, 1.9 to 2.9 % are not.
      Relative weight error: NVIDIA 8.1 to 8.2 %, RadixArk 8.5 to 9.1 %, QUASAR 8.6 to 9.5 %.
    - *Chat.* 32 WildChat conversations of 2,048 tokens, 4-bit inputs: QUASAR's KL is 10 % below RadixArk's (the card:
      12 %, on a set it does not name) and 14 % below NVIDIA's. About three quarters of every checkpoint's KL there
      comes from the third of the tokens that the user wrote, which the model never writes: BF16's perplexity on them is
      171, QUASAR's 75. On the assistant's tokens the KL gaps to NVIDIA are -8.0 % with 4-bit inputs and -2.2 % without
      quantized inputs, neither resolved.
    - *Long contexts.* Five plain documents of 32,768 tokens (source, manual, novel, WikiText; 71,645 tokens), the same
      tokens scored after 2,048 to 4,095 tokens and after everything before them (up to 32,767): QUASAR - NVIDIA without
      quantized inputs +3.9 % and +3.7 %, with 4-bit inputs -4.2 % and -3.4 %; no change in KL resolved. Two long user
      messages, scored as plain text and then inside the user's turn: BF16's perplexity 3.2 and about 280, KL 0.035 and
      0.75 for QUASAR, 0.034 and 0.87 for NVIDIA. So its advantage in chat formats follows the turn and not the length.
      Assistant text at these lengths is only 1,943 tokens (no difference resolved).
    - *Repeatability.* One chunk scored again with another batch size: its mean KL repeats to 0.0001 without quantized
      inputs, but moves by up to 9 % with 4-bit ones (QUASAR 0.0841 and 0.0768), since rounding flips amplify the FP32
      differences. The 4-bit gaps therefore rest on many chunks; the intervals, taken over chunks, contain this noise.
    - *With `--weights dense8`* (72,165 tokens, INT8 KV, 8-bit prompts): KL 0.0563 against 0.0548 for NVIDIA's Dense8
      artifact (+0.0015 [+0.0002, +0.0029]), 0.0491 against 0.0495 on 4,096-token passages (not resolved).
  - **Real tests with the option (Dense8, INT8 KV, 2026-12-05).** Passed: `resume_width` (reproducible route), `prefill_width`
    (1,024 / 3,072 / 6,144-token chunks give equal readouts), the
    reproducible half of `resume_cold` (resumed equals cold), `preemption`, the forward test's `--decode-widths`
    (every decode width 1-8 equals the solo row) and `--trim-last-layer` (every trimmed call equals the untrimmed).
    Failed, consistent with the configuration's fast paths rather than the kernels: the default halves of
    `resume_cold` and `prefix_cache` ("next-turn prefill") expect resumes off the chunk grid, which need
    `free-cache-resume`. Every 35B row of the fast-path registry then named 16-bit experts, and selection needs an exact
    configuration match, so with the option none was selected. Since 2026-12-05 (the owner: W4A4 as fast as possible
    with DFlash2) the 4-bit-expert configurations registered `router-mma`, `qsa-prepare-fused`, `q8-dual-int8`,
    `dflash2-pairs`, `dflash2-rows`, `free-cache-resume` and `preemption` (measured on Dense8: prompts +9.4 % /
    +8.4 %, DFlash2 two lanes 9.14 -> 6.38 s and four 6.03 -> 4.76 s; model-quality.md §6.7 and the guide); with the
    option prompt-only (above) it takes the 16-bit configuration's rows instead. The forward `--decode-widths` and
    `--trim-last-layer` runs predate the move of wide calls' narrow jobs to the tensor-core kernels (same bits by the
    op test and the bench hashes; not rerun at the model level). The forward test's default check (600 random token ids: prefill's
    top token against decode's) flips a near tie (top-2 0.13-0.16 apart): max |decode - prefill| 1.55 (INT8 KV) and
    1.64 (BF16) against the 16-bit default's 1.49 and 0.70, whose top token happened to agree.
  - **The checkpoint's input scales** (read from both artifacts' `expert_input_scales`, 40 layers x 256 experts):
    gate equals up for all 10,240 experts (so every bank takes the tensor-core narrow kernels and the wide route),
    and every layer holds one gate/up value and one down value for all its experts: ModelOpt's calibration amax,
    synced across a layer's experts. Gate/up 0.00164 (layer 0) to 0.00809 (layer 39); down 0.00439 to 0.0774. The
    shared expert is dense (Q8 or BF16) and has none: under the option it stays 16-bit. Precision (analysis, not
    measured on activations): a block's E4M3 scale saturates at 448, so any x element above 2,688 g (4.4 in layer 0,
    21.7 in layer 39) or h element above 2,688 g_down (11.8 to 208) is clipped to 6 d, with no per-token or
    per-expert headroom since the scale is static and layer-wide; a block whose largest magnitude is below 6 g 2^-6
    (1.5e-4 in layer 0) gets a subnormal scale with fewer than three significant bits, and below about 6 g 2^-10 it
    quantizes to zero. Within range each element keeps E2M1's 1-bit mantissa under its block's E4M3 scale, the
    usual NVFP4 activation error: lossier than the default 16-bit activations by construction.
- **Every arithmetic shares this structure.** SwiGLU stays in registers. Down runs as a PDL dependent with its weights
  loaded before the wait (L11). Padding columns route no expert (L12).
- **Default.** Decided per class in P1 by the rule above. Predicted: two-term FP4 prompts and exact A16 decode.
- **Shared expert.** Gate|up [1,024, 2,048] and down [2,048, 512] (Q8 or `bf16_p12`) run on the shared side stream,
  joined in `moe_combine_inject`.
- **Oracle.**
  - NVFP4 weights decoded independently with their stored scales (an exact decode), against an FP64 GEMM.
  - The A4 quantizer against `tools/flash_next/a4_reference.py`.
  - The lossless route's exact expert oracle at 2048/512.
- **Bench.** `w4a4_sparse_moe` / `offloaded_sparse_moe` op benches at 2048/512: T = 1-64 for decode, 512-16K for
  prefill.

### 9.5 Dense linears at K 2,048

**Problems** registered per (format, N, K) for Q8 (Dense8) and `bf16_p12` (exact):

| Problem [N, K] | Use |
|---|---|
| [9,856, 2,048] | QSA parent |
| [12,288, 2,048] | GDN qkvz |
| [2,048, 4,096] | GDN / QSA output, combine epilogue |
| [1,024, 2,048] | shared gate\|up |
| [2,048, 512] | shared down |
| [10,240, 2,048] | PLE key\|value parent |
| [260, 8,192] and [8,192, 256] | HC down\|inject and up |
| [2,048, 2,048] × 2 | MTP `fc_embedding`, `fc_hidden` |
| [248,320, 2,048] | head: Q8 / Q6 / `bf16_p12`, FP32 logits |
| [131,072, 2,048] | Q4 proposal head with top-16 |

**Routes and grids.**

- **Narrow decode routes:** T = 1-8.
- **Prefill:** TMA tensor-core GEMMs, TMA rings fenced (L20).
- **`--reproducible`:** every problem has a column-invariant route.
- **Grids:** whole waves on 170 SMs (L3).
- **The 8-bit dense prompt route (`--a8-activations`, `--expert-a4-activations` on Dense8; 2026-12-06).** Beside the
  wide projections it covers:
  - the shared expert, gate/up projected on int8 tensor cores and then SwiGLU from BF16 gate and up (the fused
    BF16-rate call took 123 us a layer at 4,096 columns), and its [2,048, 512] down, since the one-limb kernel admits
    K >= 512 (41.1 against the row-split ring's 57.5 us at 4,096 columns);
  - the QSA parent through a Q8 copy made at load (`Parameters`' parent_q8, about 215 MiB): Dense8 stores it in BF16,
    which decode and verification read through the same copy since 2026-12-12 (§9.4's `qsa_parent_q8`; 745 us a
    4,096-column call on BF16 tensor cores).
  Both changes left the routes' prompt KLD within its interval (WikiText-2, 200 chunks against the lossless NVFP4
  reference: `--expert-a4-activations` 0.0731 -> 0.0736, `--a8-activations` 0.0330 -> 0.0333).
- **The TMA feeds of the q8-dual-int8 linear (2026-12-06, op bench, the same bits).** At [12,288, 2,048] x 4,096
  (one limb, 606 µs) timing stubs put about 280 µs in the MMAs, 130 µs in the per-group epilogue and the rest in the
  ring: the ring without the producers' copies ran 30 % faster, and an int8 m16n8k32 MMA issues at the rate of
  NInfer's block-scaled FP8 MMA (16.1 cycles a sub-partition), so NInfer's ~310 µs is an int8 target. Two changes,
  each taking every output's sums in the same order:
  - the ring's stages filled by TMA from one producer warp instead of cp.async from four (q8_dual_int8.cuh's
    `TmaFeed`): two limbs 0.939-0.960x the time at the four real shapes (paired medians of 25 rounds, every round
    faster), one limb 0.940-0.965x;
  - the 8-bit form on a tokens-as-A kernel of the FP8 TMA structure with the ring's 128 x 128 tile (four warps over
    rows by two over tokens, K steps of 128, two stages, the bias words staged by the producer, a step's B fragments
    before its MMAs; q8_int8_tma.cuh) where rows and K are multiples of 128: 0.852-0.873x the cp.async ring's time at
    the four shapes and 0.835x at 2,000 columns.
  The hyper-connection's fused down projection keeps the cp.async feed (not measured on TMA).
- **Rejected (2026-12-06, op bench, same bits).** Tile, stage and CTA-per-SM choices of the one-limb ring at
  [2,048, 4,096] (none of 17 faster). The first one-limb kernels on the FP8 TMA structure: 128 x 256 tiles, K steps of
  128 and the bias words read from global memory a group ahead, 11-26 % slower (long-scoreboard stalls on the bias
  loads, spills); K steps of 64, three stages and the bias words staged, still +7.6 % at [12,288, 2,048] x 4,096
  (634.9 against 590.1 µs; the 128 x 128 tile above replaced both). The group scale's power of two added to its
  exponent on the integer pipe (one FP32 instruction an output fewer): slower at every shape, as an IMAD issues only on
  the FMA-heavy pipe while FMUL and FFMA dual-issue (the dual form's half repeats 2026-12-05's rejection). On the cp.async
  ring a timing stub with one scale per 128 (or 64) values instead of 32 ran 13.6-15.6 % (4-8 %) faster; on the
  tokens-as-A kernel an int32 chain over all of K without the per-group epilogue took 401 against 531 µs, so the
  epilogue is about a quarter of the 8-bit kernel's time.

### 9.6 PLE (D8)

- **Candidate only (§7.2).** The device hash kernel and a UVA source variant of `ple_embed` for FP8 and `bf16_p12`
  rows, built only if the baseline's gate wait shows up in the measurement.
- **Shared.** `ple_gate`, `ple_conv_inject` and `ple_conv_commit` are width-generic (`ple.cu:313-326`).
- **Oracle.** A 16 × 128 row case added to `test_ple.cpp` (today 16 × 160 only), and the device hash against
  `NgramHash` exact.

### 9.7 Heads, proposal and screens (D10)

- **Head.** FP32 logits.
- **Proposal head (`--lm-head-draft`).** `linear_topk` Q4 at H 2,048.
- **Decode screen.** `screened_head_fit` builds a load-time 2-bit copy of the full head; `screened_head_topk` gets a
  K 2,048 instance (today K 5,120 only, `screened_head.h:129`).
- **`--screen-heads`.** `screened_head_top/logits` at K 2,048.
- **Load-time fix.** `load.cpp:715` must refuse a screen it cannot run, rather than drop it silently.

### 9.8 MTP, DFlash2, vision, lossless

- **MTP.**
  - **Stem.** Flash-Next's 4-stream stem (`forward.cpp:2205-2377`): `fc_embedding(norm(embed))` + `fc_hidden` per
    stream on the 4H-normed streams.
  - **Layer.** Its own QSA layer with an indexer, a 256-expert resident MoE (`resident_moe_experts`, Q8 row-split,
    H ≤ 4,096, I ≤ 2,048), hyper-connections and the final mixer.
- **DFlash2.**
  - **Ops to instantiate** at H 2,048, Hq 16, Hkv 2, d 128 (B2 1.12): `sliding_window_attention`,
    `context_kv_materialize` (K/V [256, 2,048]), `dynamic_grouped_conv`, `rmsnorm_pack_tail`, `attn_input_proj` Q8
    [2,560, 2,048], the feature projection Q8 [2,048, 10,240], and `candidate_selector` at rank 256 over the
    [248,320, 256] codebooks.
  - **Already registered:** `linear_swiglu` Q8 [12,288, 2,048].
- **Vision.** The Qwen3-VL tower in BF16 as stored (0.83 GiB), device-resident by default or offloaded through the
  resident encode window (§15B); its merger fc2 is [2,048, 4,608]. The BF16 vision linears at these shapes get their
  oracle runs with the 35B's `vision_golden_real`.
- **Lossless.** HC, GDN, QSA, linear, router and PLE lossless kernels are shape-generic and get their first runs at
  these shapes. Lossless experts at 2048/512 need their exact oracle instantiation.

---

## 10. Decode pipeline

- **One column chain a layer.**
  - **GDN layer, ~11 kernels:** mixer A, mixer B, qkvz projection, conv + gating, recurrent, `out_proj` + combine,
    mixer A, mixer B, router, expert gate|up, expert down + combine-inject. The shared expert runs on a side stream.
  - **QSA layer, ~14 kernels:** the same, with parent projection, prepare, indexer score, top-512, sparse attention
    and merge + gate in place of the GDN middle.
  - **Total.** About 480 kernels a token. At Qwen3.6's measured ~2 µs a kernel of fixed time that is the
    0.25-0.39 ms of extra fixed cost in §8.
- **PDL everywhere, weights first.** Every kernel issues its weight loads before `griddepcontrol.wait` and triggers
  its dependent after its main loop (L7, L11). The SASS audit for hoisted constant loads covers every new kernel (L8).
- **Graphs.** One CUDA Graph per (lanes B = 1-8, columns T), all captured at startup (L22). That covers plain
  decode, MTP verify widths, DFlash2 block 8 and n-gram copy widths. If the device-hash candidate of §7.2 is
  adopted, its hash and UVA gather become graph nodes.
- **Rounds.** A round is graph → sampler → drafter graph → verify graph, with the n-gram rows supplied as §7
  describes. Decision lanes, FIFO ingress, preemption and Replay are the Flash-Next Program's.
- **The DFlash2 commit forks (resident experts, 2026-12-12).** A graphed commit with the drafter's context runs the
  GDN fold, the QSA tails and the PLE commit on a side branch beside the context's ring writes, which read none of
  them; the graph joins both. The commit after its gate took 67-85 instead of 80-107 µs at W2-8 (node traces), and
  DFlash2 decode on Dense8 gained +0.20 / +0.47 / +0.46 / +0.36 % on code / edit / math / prose (six server starts an
  arm in both orders, the same tokens; every pair's mean +0.37 ± 0.22 %, code's own interval including zero); four
  lanes were level. The offloaded expert cache's configurations keep the serial commit (not measured).

## 11. Prefill

- **Chunks.** QSA prefill is width-invariant (L23), so chunks widen while no lane decodes (up to 16K, Flash-Next's
  rule). Beside decoding lanes the resident Program uses the idle-wide policy (1K steps, widened while nothing
  waits).
- **Kernels.**
  - **Experts:** the wide route of §9.4.
  - **HC:** GEMMs with the fused epilogues of §9.1.
  - **GDN:** tensor-core chunked prefill.
  - **QSA:** the sparse prompt kernel, attending ≤ 2,051 keys a query, so prefill cost per token stays near flat with
    context (B5).
  - **PLE rows:** a host copy from RAM, or a read from SSD, before the launch.
  - **QSA selection:** an eager prompt call passes the host bound of its positions (`QsaBatch::context_bound`), so
    the score rows and groups follow the blocks the call can reach rather than `max_context`: one score and one select
    launch a layer for a 4,096-token chunk near the start of a context (359 -> 91 us a layer call; 2,509 -> 2,044 us at
    positions 60,000-64,095), the same selected blocks (2026-12-06).
- **No mid-prompt sync (resident experts).** A non-last prompt call synchronized the device and then applied its
  routes to the expert residency; resident banks keep no route log or frames, so (without a route trace or the busy
  KV shrink) the host stages the next call while the device runs this one. The sync had left the GPU idle about 4 ms
  at every 4,096-token chunk boundary (nsys 2026-12-06: the device wait, then the next chunk's 2.2 ms of n-gram rows).
  The host still waits for the call before this one (an event recorded after each such call), so at most two prompt
  calls are in flight and a decode round enqueued next waits behind at most those two.
- **Last-chunk handoff.** The final chunk's last token goes to the decode graph as Flash-Next does.
- **An echoing client's turn is one prompt call (2026-12-23).** A turn's last 6 or 7 tokens used to run as a call of
  their own (below about 600 columns, as one pair call with the head), to leave a snapshot where a client that does not
  send a reply back token for token resumes its next turn: at the API's automatic marker, which stands for the
  generation opener ([hybrid prefix cache](hybrid-prefix-cache-spec.md#71-tap-planning), section 7.1). A request that
  resumed at its latest reply's endpoint, with an earlier reply's reasoning in its history (or thinking off), shows that
  its client does send replies back so. Its next turn will resume at its own endpoint, and with resident experts it
  takes no snapshot before that.
  - **Measured** through `infernix-serve` (Dense8, INT8 KV, `--spec auto --draft-tokens auto --preserve-thinking`, two
    lanes, one request at a time; a tool-calling conversation of 28 turns, 2.6K to 55K tokens; two starts a build in the
    order new, old, old, new; RTX 5090, memory at 13,801 MHz under load; the Engine's time to the first token). All 28
    turns are faster, by 7.2 to 15.9 ms, median 10.7 ms or 12 %:

    | New tokens | Turns | Before | After |
    |---|---:|---:|---:|
    | 161-172 | 4 | 45.7 ms | 34.3 ms |
    | 564-588 | 4 | 60.4 ms | 48.9 ms |
    | 922-964 | 4 | 67.6 ms | 58.2 ms |
    | 1,663-1,736 | 8 | 86.7 ms | 76.6 ms |
    | 2,779-2,898 | 4 | 117.0 ms | 105.6 ms |
    | 4,866-5,069 | 4 | 186.9 ms | 177.4 ms |

    A client that drops the reasoning (21 turns) keeps its calls and its times: median difference 0.4 ms, -7.9 to 6.4.
  - **Cost (not timed).** When a reply does not come back as generated after all, or a turn is cancelled and sent again,
    the next request resumes one turn earlier and computes that turn's new tokens again. The snapshot it needs stays
    retained until the turn after resumes at this one's endpoint (`keep_behind`, hybrid prefix cache section 9.3). The
    first form superseded it at once, so in a full Host tier it was the first to go and such a request recomputed the
    conversation: after 15 turns (17,269 tokens, `--host-context-mib 1500`) it reused nothing and took 586 ms, against
    13 ms before the change (IC-D63, fixed the same day). In the agent replays of 18
    December 23 of 1,080 continuing turns (2.1 %) resumed at a snapshot instead of a reply's end, and about 20 of 1,320
    requests sent a prompt again.
  - **Reach.** The rule applies to 1,063 of the 1,077 turns of those replays that resumed at a reply's end (the condition
    applied to their logs). Unchanged: a conversation's first turn, a client that drops reasoning while thinking is on,
    decisions, breakpoints the client names, and offloaded experts.
  - **Bits.** On the default route the turn's last tokens now run in its wide call, so its text can change: 50 of 52
    greedy replies were equal between the builds, 51 between two starts of the old one. `--reproducible` gave the
    same tokens, resumes and calls in all 36 requests; there, and with `--lossless`, taps sit on the call grid and the
    rule does not apply.

## 12. Speculation (D9)

- **MTP (all artifacts).**
  - **Lengths.** Draft length per request is calibrated by confidence deciles (L21), `--draft-tokens auto` up to 5.
  - **Selection.** The MTP QSA reuses the target's top-k.
  - **KV.** Its own pool.
  - **Sampling.** Rejection sampling on the default route, Gumbel-max on the reproducible route.
- **DFlash2 (RadixArk's drafter, bundled in both artifacts).**
  - **Storage.** It is the artifact's `dflash2` component (`--components text,vision,mtp,dflash2 --source
    dflash2=PATH`), stored as Inkling 2 Mini's recommended companion stores its drafter (owner 2026-12-04: a lower
    quantisation, as recent drafters have): each layer's MLP (gate/up [12288, 2048] and down [2048, 6144]) NVFP4 at
    16-bit activations (`nvfp4_mse`), the other projections Q8, and 45 BF16 tensors (norms, base kernels, kernel and
    selector projections, codebooks).
  - **Kept NVFP4 (owner, 2026-12-04).** Against the Q8 MLP, greedy at the mixer-input tap, four prompts A B B A:
    acceptance 6.00 / 4.72 / 6.23 / 2.80 against 6.00 / 4.77 / 6.31 / 2.78 (mean -0.5 %); decode speed not measured
    faster (best runs -0.8 to +1.5 %; three NVFP4 runs 5-11 % slow, unexplained). Kept for the smaller artifact and
    the VRAM it leaves the KV cache (the MLP's weights about 106 MB against 189 MB); the drafter's kernels are the
    next speed item.
  - **NVFP4 MLP execution.** The gate/up parent runs the NVFP4 linear into a [2I] matrix, then SwiGLU; the down runs
    `linear_dynamic_grouped_conv_add`'s NVFP4 route (the NVFP4 linear, then the conv finish). Both NVFP4 linear
    shapes are registered for the drafter (A16 only; K = 2048 and 6144 are multiples of 512, so the 8-K-warp sliced-K
    schedules apply). A Q8 MLP (a companion of recipe `qwen3_8_flash_next_dflash2`) still runs the fused Q8 Ops.
  - **Uses.** The text head and the proposal head list `dflash2/final_hidden`, so `--lm-head-draft` drafts from the
    proposal head.
  - **Precision.** The exact artifact stores the drafter the same way: a drafter changes acceptance, never output.
  - **Loading.** `--spec dflash2` binds it from the artifact. An explicit `--draft-model` companion takes its place.
  - **Taps.** Five 2,048-wide taps, each layer L + 1's hyper-connection mixer input (Q2: measured).
  - **Mask.** Causal within the block (Q2b).
  - **Block and drafts.** Block 8 (anchor + 7 masks), so `--draft-tokens` 1-7 with an adaptive width.
  - **Screen.** The decode screen (§9.7) scores the candidate rows.
  - **One drafter loaded at a time.** An unselected component is never bound: MTP's 0.43 GB of experts are not
    loaded when DFlash2 drafts, and DFlash2's ~0.5 GB is not loaded when MTP drafts.
  - **Ops at this geometry (owed).** The drafter's fused ops are registered for the Flash-Next drafter only:
    - `sliding_window_attention` needs a profile for 16 query heads and 2 KV heads (group 8).
    - `context_kv_materialize` needs hidden 2,048 with 256-wide K/V.
    - `attn_input_proj`, the dynamic grouped convs (H 2,048, 128 groups) and the candidate selector need checks at
      H 2,048.
  - **Block verification (candidate).** SGLang's `--speculative-use-block-verification` (Sun et al., arXiv
    2403.10444, Algorithm 2) keeps the target distribution and accepts at least as many tokens at T > 0 as per-token
    rejection. It is a speed lever for sampled chains, to be measured after the drafter runs.
- **N-gram copy proposals.** The CPU per-request index. `auto` is set by measurement, as it was for the Qwen3.8-27B
  (63/31 drafts) and as it was rejected on Qwen3.6-35B.
- **Trees.** Through QSA, after the design is traced: each node needs its ancestors' pooled-key groups and its own
  top-k. That lands in P3. Chains come first.
- **`--spec auto`.** Picks DFlash2 or MTP by measurement (§12.1); lossless gives plain decode.

### 12.1 The optimised auto configuration (R14: the fastest tok/s)

- **Goal.** The fastest output tok/s at llama.cpp-level quality. The drafter changes speed, never output (greedy is
  identical; sampled output follows rejection sampling).
- **Measurement fixed before it runs.**
  - **Corpus.** The served corpus of B3: 3 long-reasoning and 12 scenario fixtures (code, story, translation,
    structured), 5 seeds each.
  - **Sampling.** The card's presets: thinking T 1.0 / p 0.95 / k 20; non-thinking T 0.7 / p 0.8 / k 20 /
    presence 1.5.
  - **Lanes.** C = 1, 2, 4, 8.
  - **Metric.** Wall-clock output tok/s per request and corpus makespan.
  - **Configuration.** Dense8 with the chosen activations, INT8 KV.
- **Candidates.**
  - MTP with calibrated per-request lengths (`adaptive-mtp`) and index sharing, with and without `--lm-head-draft`.
  - DFlash2 with an adaptive width and the decode screen.
  - Each with and without n-gram copy proposals.
- **DFlash2 is judged only at full strength.** It may lose only after its acceptance matches the card's (GB300
  pooled ~4.35 at T = 1, MT-Bench ~2.8) on comparable prompts. Below that, the fixable causes are checked first: the
  tap offset (Q2) and SGLang's FP4-rounded K/V features (Q1 background).
- **The auto rule.** The artifact bundles both drafters (MTP from the checkpoint, DFlash2 from RadixArk's drafter),
  so auto can choose either. It resolves once at startup from the lane count, since lanes are fixed at startup.
  - **First measurement (2026-12-04, one request): `--spec auto` takes the bundled DFlash2.** CLI, greedy, 512
    tokens, INT8 KV, the screened NVFP4 Dense8 artifact, three prompts (GSM8K-style word problem, Python code, a
    quadratic), each arm twice in A B ... B A order, RTX 5090. Decode tok/s per prompt (both runs): plain 271.7-272.8
    / 271.9-272.0 / 263.1-271.8; MTP auto 412.8-426.6 / 409.4-409.8 / 456.4-456.7 (AL 2.38-2.87); MTP auto with
    `--lm-head-draft` (screened proposal head) 356.5-363.6 / 477.8 / 494.1-521.2; DFlash2 auto 845.2-846.3 /
    752.2-754.5 / 813.9-911.0 (AL 4.41-5.55); DFlash2 auto with `--lm-head-draft` 935.7-938.7 / 723.4-740.5 /
    925.1-926.6; fixed 7 drafts with it 959.0-959.5 / 740.6-740.8 / 959.3-961.0 (AL 4.78-6.31). DFlash2 is 1.8-2.2x
    MTP on every prompt. `--lm-head-draft` against DFlash2's full head: +10.8 %, -2.8 %, +1.6 to +14 % (the full
    head's two runs on the third prompt differ by 11 %). Some second runs read low (11:33:45-11:34:10 and
    11:45:40-11:47:10: the 1-draft arm 330.2 against 426.2, plain 263.1 against 271.8) with no other session's job
    running; they stay in the ranges above.
  - **DFlash2's draft costs at resident experts.** The fixed lengths 1 / 3 / 5 / 7 took 1.21-1.23 / 1.41-1.44 /
    1.60-1.61 / 1.74-1.79 plain rounds (round time = AL / decode speed against plain): 0.09 a verified draft and 0.13
    of proposal, against Flash-Next's 0.31 and 0.1 (offloaded experts make each verified column pay its misses). The
    calibrated length with Flash-Next's costs left 0-4 % to fixed 7 drafts; the Program now uses 0.09 / 0.13 where
    experts are resident. Verified (12:20, same prompts, fixed 7 as the control, which repeated its earlier
    958.9-960.6 / 737.9-741.1 / 877.2-960.1): auto with the proposal head 966.0-974.1 / 796.7-797.1 / 962.2-964.1
    tok/s, against 935.7-938.7 / 723.4-740.5 / 925.1-926.6 with Flash-Next's costs (+3.5 %, +8.9 %, +4.0 %) and
    at or above fixed 7 on each prompt (+1.0 %, +7.8 %, +0.2 %). The two-row costs (dflash2-pairs) keep
    Flash-Next's. A later run (15:09) read the word problem 30 % slow (618 / 693 tok/s) with the same text and
    acceptance; re-measured at 15:27 with the machine quiet, auto with the proposal head gave 998.8 / 998.4 tok/s
    (6.31 tokens a round) against plain's 273.3 / 271.8, so the slow run was outside load.
  - **Across lanes (2026-12-04 12:38, sampled).** `infernix_decode_quality_gen`, temperature 1 (top-k 20, top-p 0.95),
    16 segments of 512 prompt and 256 new tokens from English reference text and Infernix code, an Engine of C lanes
    kept busy, A B B A (wall seconds for the 4,096 tokens): C = 1 DFlash2 auto 9.97 / 10.00, MTP auto (full head, up
    to 7) 12.88 / 12.97 (DFlash2 29 % faster); C = 2 DFlash2 9.87 / 9.83, MTP 9.94 / 9.90 (both decode plain beside
    another row: 4,011 and 4,027 plain steps), DFlash2 with the `dflash2-pairs` candidate 7.82 / 7.74 (27 % faster
    than without it); C = 4 DFlash2 6.54 / 6.62, MTP 6.67 / 6.66, pairs 6.59 / 6.58 (rounds of three or more rows
    decode plain). DFlash2 is the auto choice at every lane count measured.
  - **Request-coupling paths registered (owner, 2026-12-04).** `dflash2-pairs`, `adaptive-speculation`, `preemption`
    and `free-cache-resume` are registered for the 35B's Dense8 and bit-exact configurations on every KV format, ahead
    of a gate, as for Flash-Next; one quality run with them all on follows (model-quality 6.7), against SGLang on the
    same checkpoint (§14.5; postponed by the owner, 2026-12-04). Two-row rounds now draft.
  - **Wide prompt calls beside replies (2026-12-28).** A prompt call of 1,024 columns or more is divided by layers while another
    request replies: the layer walk of the offloaded experts (`prefill_walk.cpp`) as a span of one call, a decode round after about a
    quarter of a 4,096-token call. Its bits are the whole call's. The residuals wait in a buffer of about 85 MiB, which a server with
    several lanes keeps. A prompt alone, and the last call of a prompt that ends at the generation opener, run undivided.
  - **Batched drafting (`dflash2-rows`, 2026-12-04).** Measured first with temporary switches (rounds of up to C rows
    at a fixed K drafts a row; `infernix_decode_quality_gen`, Dense8, INT8 KV, sampled at temperature 1, 16 segments
    of 512 + 256 tokens, wall seconds for the 4,096 tokens, two runs each within 0.3 %):

    | Lanes | plain | auto before | K = 1 | K = 2 | K = 4 | K = 7 |
    |---|---|---|---|---|---|---|
    | 2 | 9.58 | 7.51 (pairs) | 7.88 | 7.28 | 9.66 | 11.55 |
    | 3 | 8.10 | 7.62 | 6.57 | 7.72 | 8.51 | 10.28 |
    | 4 | 6.36 | 6.51 | 5.47 | 6.79 | 7.91 | 8.78 |
    | 8 | 4.53 | 4.59 | 5.37 | 5.55 | 5.98 | 6.90 |

    Read by columns a round (rounds = row-rounds / lanes), the cost is a step, not acceptance: 2 columns 4.7 ms, 3 6.0,
    4 6.2-6.4, 6 7.3-8.1, 8 8.9-9.0, then 9 11.7, 10 11.5, 12 13.6, 16 17.4 ms; first-draft acceptance was 66 % in
    every arm. Past 8 columns the calls leave the narrow decode routes (Q8 SIMT, the experts' narrow and fork
    routes, the fused hyper-connection mix). So `dflash2-rows` (its own fast path, registered at 2,048) forms rounds of
    two to four rows within 8 columns (with offloaded experts, since 2026-12-05, also five to seven rows at one draft a
    row: §6.1's FP8 artifact), chooses each round's drafts per row
    from the rows' calibrated probabilities against the measured cycle of rounds of that many rows at that width
    (priors from this table until measured), and leaves a row count plain without a proposal while its rounds expect,
    in the long run, less than 0.95 of a plain round's tokens per time (a slow average, weight 0.02; probing every 8th
    round; no gate in the first 64 drafted rounds, while the calibration warms up; a plain round chosen after a
    proposal is charged the proposal spent). It takes over two-row rounds from `dflash2-pairs`. Each round's proposal
    computes only the drafts its rows can verify (rows_ceiling: three a row at two rows, one at three or four): the
    drafter is causal within its block (row i sees rows 0..i, the dynamic convolution its predecessor, the selector
    walks left to right), so in exact arithmetic those are the full block's first drafts (the drafter's kernels are not
    column-invariant between 8 and 32 columns, so bits may differ). The startup capture holds every rows round's
    verify, commit and proposal graph. Final A/B against the same build without the path (16 segments of 512 + 256
    tokens, wall seconds, two runs each): two lanes sampled 7.51-7.53 -> 7.13-7.18, greedy 7.01-7.02 -> 6.49; three
    lanes greedy 7.54-7.55 -> 6.29-6.30; eight lanes sampled 4.60 -> 4.59-4.61 (rounds of eight decode plain); then
    the shorter proposal against the full block: four lanes 5.63 -> 5.41 sampled and 5.52 -> 5.32 greedy, three
    6.50 -> 6.18, two 7.16-7.19 -> 7.08 (at two lanes the same rounds and accepted drafts; at three and four the
    rounds' widths, chosen from measured costs, differed slightly). Four lanes now beat the earlier fixed one draft a
    row (5.47), which the full-block proposal had trailed by 3 %. Greedy output equalled plain decode on all 16
    measured segments at two, three and four lanes (within 8 columns; §6.1 for the offloaded five to seven rows). A single row of 8 columns took about 6.3 ms against 8.9 for 4 x 2 or 8 x 1 (different
    workloads: greedy against sampled; unconfirmed like for like): every multi-row round pays per-row costs.
    Widening the narrow routes to 16 columns would let rounds of 3-4 rows verify 2-3 drafts and rounds of 5-8 rows
    draft at all (phase-2 kernel work; done for the FP8 artifact's offloaded experts on 2026-12-06, §6.1, where rounds
    of five to eight rows take one draft a row, and for resident experts on 2026-12-22, below). Auto at 4 and 8 lanes was 1.3-2.4 % slower than plain without drafting;
    attributed to the drafter's per-round catch-up by inference only.
  - **Rounds of up to eight rows and 16 columns on resident experts (2026-12-22, DFlash2 with `--draft-tokens auto`).**
    Past 8 columns a call left its decode form in three places, and none does now. The mixers run on tensor cores to 16
    columns (§9.1). The GDN control rows keep their narrow kernel: the prompt tile is one block for the 64 rows, which could
    not start before the parent projection's blocks had left and ended 18.7 µs after them. An NVFP4 expert that more than 8
    columns take gets several jobs of at most 8 (`moe_split_columns`), so the call plans no wide tiles, stages nothing and runs one
    pass with the narrow kernels' bits. Every row count may take 16 columns, priced by its own measured cycles. Served
    (Dense8, INT8 KV, greedy replies of 256 tokens, two servers an arm against the release before, with that day's other
    changes in it): four requests +12 to +15 %, eight +17 to +21 % (1,156 → 1,384 and 1,208 → 1,434 tok/s). Rounds past 8
    columns still take other kernels in attention, so a greedy reply may part from plain decoding's at a near-tie.
  - **Packed rounds (2026-12-23, resident experts, DFlash2 with `--draft-tokens auto`).** A round of one width gives every
    row the longest row's columns, so a request whose drafts are safe waits for the others or makes them verify columns that
    are worth nothing. A packed round's call holds up to 16 columns that each verify something: every request's anchor and
    drafts follow the previous request's, and every request takes its own number of drafts.
    - *The call* is a plain round of as many rows: each column has its request's state slot, block table row, window row
      and position. Only the Ops that need a request's columns together read where they begin
      ([`packed_rows.h`](../../include/infernix/ops/packed_rows.h)): the GDN's recurrence, head norm and fold, QSA's pooled
      keys, selection and tail commit, the n-gram convolution and its commit, the draft acceptance. They read it on the
      device, so one captured graph serves every division of its total. Each request gets the bits of a call of its own
      (`infernix_ops_recurrent_test packed_rows`; past 8 columns, of a call as wide, whose attention splits its sums alike).
    - *The totals* are few, so a start captures no more graphs than rectangles took (18 shapes for 19): 4, 6, 8, 12 and 16
      columns at two requests; 6, 12 and 16 at three; 8, 12 and 16 at four and five; 12 and 16 at six; 16 at seven and eight.
      Against every possible total they lose at most 0.3 % of the expected speed (3,560 logged rounds).
    - *The division* (`packed_round.h`): a request offers the tokens it is expected to emit with k drafts, from its drafts'
      calibrated probabilities or from its copy's bucket. A table over the requests finds the best division of every total
      exactly, and the round takes the total with the most expected tokens for its measured cycle, a plain round among
      them. The proposal makes 7 drafts a request up to four requests, then 6, 5, 4 and 3. Expected and emitted tokens a
      round agree: 5.33 and 5.38 at two requests, 7.70 and 7.79 at three, 14.69 and 14.69 at eight.
    - *Speed*, served, against the engine before with its rounds of one width (Dense8, INT8 KV, ten prompts, half the
      replies greedy and half drawn at temperature 0.7, two servers an arm, A B B A, RTX 5090):

      | Requests at once | One width | Packed | | A reply's time | In a batch: a reply's | the batch's |
      |---:|---:|---:|---:|---:|---:|---:|
      | 2 | 1,131 tok/s | 1,146 tok/s | +1.4 % | -1.4 % | -2.5 % | -0.1 % |
      | 3 | 1,278 tok/s | 1,311 tok/s | +2.6 % | -3.5 % | -12.3 % | -5.5 % |
      | 4 | 1,441 tok/s | 1,528 tok/s | +6.0 % | -5.5 % | -10.4 % | -0.4 % |
      | 6 | 1,486 tok/s | 1,682 tok/s | +13.2 % | -13.3 % | -20.0 % | -6.2 % |
      | 8 | 1,658 tok/s | 1,722 tok/s | +3.8 % | -7.5 % | -10.0 % | +1.4 % |

      The rates and the first times are under continuous load (as many clients, each asking again once it is answered; 128
      replies of up to 384 tokens), the last two columns batches of as many requests (up to 448 tokens); times are means
      over the replies. The columns go where they are worth most: at three to eight requests JSON, code and lists decoded
      20 to 150 % faster, explanations and C++ between 11 % slower and 32 % faster, free prose between 8 % faster and 21 %
      slower (the slow end at six and eight clients). A batch ends with its slowest reply, so as a whole it gains little.
    - *Quality*, greedy replies of 320 tokens after 144 passages of 512 (books, encyclopaedia, Python, C++), every token
      judged by the lossless route: plain decoding lies 0.0148 nats a token below its choice and over 1 nat at 3.2 tokens in
      1,000; rounds of two, three, five and eight requests 0.0126 to 0.0153 nats and at 2.4 to 3.5 in 1,000.
  - **With Qwen's new MTP heads (2026-12-08): DFlash2 stays the auto choice at every lane count.** Build 6e56de6db
    plus the family rename, `infernix_decode_quality_gen`, 16 segments of 512 prompt and 256 new tokens from English
    reference text and Infernix code, prefill chunk 4,096, the artifacts' n-gram tables, greedy and sampled (temperature
    1, top-k 20, top-p 0.95), an Engine of C lanes, wall tok/s for the 4,096 tokens, RTX 5090. Screen on Dense8 at one
    lane (one run an arm; the current default repeated as a control): sampled DFlash2 auto 479.1-480.5, with the full
    head 470.5, fixed 7 drafts 420.4, with `--spec-min-p` 0.05 / 0.1 / 0.2 / 0.3 481.6-482.5 / 468.0 / 463.4 / 463.6;
    MTP auto up to 7 453.0-456.1, up to 4 439.3, with the full head 387.5, without the cumulative cut 443.1, fixed 2-5
    drafts 396.2-424.8, fixed 3-4 with `--spec-min-p` 0.1-0.5 414.3-437.5. Greedy (the control's identical-draft runs
    550.5-561.3, a 2 % spread): DFlash2 auto with the full head 547.8, with `--spec-min-p` 0.05-0.3 549.2-566.3
    and MTP auto 539.5-552.5 lie within about 2 % of it; MTP without the cut 536.6, fixed 3-5 drafts 522.0-530.8, up
    to 4 520.5, fixed 2 486.7, full head 468.0, DFlash2 fixed 7 493.2; plain 290.0 (sampled 276.2). The cut is worth about 2 % in both modes. The new heads accept above
    the cut's bins (Basalt's table, left as it was): verified argmax drafts without the cut, greedy / sampled, p < 0.3
    0.26 / 0.15 (table 0.12), 0.3-0.5 0.44 / 0.33 (0.26), 0.5-0.7 0.54 / 0.42 (0.43), 0.7-0.8 0.62 / 0.59 (0.51),
    0.8-0.9 0.78 / 0.63 (0.59), 0.9-0.95 0.84 / 0.78 (0.66), 0.95-0.99 0.89 / 0.83 (0.79), above 0.99 0.98 / 0.98
    (0.96). Then four arms A B C D D C B A at C = 1, 2, 4, 8 on Dense8, bit-exact and FP8 (each artifact's first run
    discarded); a difference counts only where the two arms' run ranges do not overlap:

    | Artifact | C | DFlash2 auto greedy / sampled | MTP auto, against it | MTP with the bins refitted to greedy, against it | DFlash2 + `--spec-min-p` 0.05, against it |
    |---|---|---|---|---|---|
    | Dense8 | 1 | 551-552 / 479-480 | -1.6 % / -6.5 % | -0.3 % / -5.0 % | -0.2 % / +0.7 % |
    | Dense8 | 2 | 755-757 / 675-676 | -4.3 % / -8.2 % | -2.5 % / -7.5 % | level / -0.8 % |
    | Dense8 | 4 | 927-941 / 871-886 | -20.5 % / -17.2 % | -20.3 % / -18.6 % | level / level |
    | Dense8 | 8 | 1,082-1,084 / 1,047-1,048 | -0.7 % / level | -0.9 % / level | level / +0.3 % |
    | bit-exact | 1 | 456 / 390-391 | -0.8 % / -7.0 % | +2.9 % / -4.1 % | +2.1 % / -1.3 % |
    | bit-exact | 2 | 646 / 542-563 | -3.1 % / -7.1 % | -3.6 % / -7.5 % | -0.1 % / +2.4 % |
    | bit-exact | 4 | 813-827 / 761 | -24.6 % / -22.5 % | -24.6 % / -22.4 % | level / +0.0 % (761 both) |
    | bit-exact | 8 | 949-950 / 893-897 | -0.6 % / level | -1.1 % / level | +0.6 % / +0.8 % |
    | FP8 | 1 | 306-308 / 246-247 | level / level | level / +3.3 % | level / -1.8 % |
    | FP8 | 2 | 387-388 / 342-343 | -2.2 % / -5.7 % | -3.0 % / -9.1 % | +0.7 % / level |
    | FP8 | 4 | 447 / 412-413 | -19.1 % / -16.1 % | -19.3 % / -16.0 % | -0.6 % / level |
    | FP8 | 8 | 488 / 467 | -12.9 % / -10.8 % | -12.3 % / -10.6 % | level / level |

    MTP auto never beats DFlash2 auto. What each arm drafted (the harness's round and plain-step counts) qualifies
    the table: MTP drafts only in rounds of one or two rows, so at four and eight lanes it decoded plain on every
    artifact (about 4,045 of 4,096 tokens as plain steps), and its -10 to -25 % there is plain decode against
    DFlash2's batched rounds; on Dense8 and bit-exact DFlash2 also decoded plain at eight lanes (9-17 rounds; rounds
    of five to eight rows do not draft at resident experts, `dflash2-rows`), so those cells compare plain decode with
    itself, while FP8's offloaded experts draft them at one draft a row (+11-13 %). The two-run ranges overstate
    resolution: in 11 of the 12 greedy cells `--spec-min-p` 0.05 never cut a draft (rounds and plain steps equal to
    DFlash2 auto's), so those pairs ran the same work, yet differ by up to 2.1 % (bit-exact one lane 456 / 456
    against 462 / 470), and the non-overlap rule calls some of them faster or slower.
    The cut's 8 faster (0.0-2.4 %), 6 slower
    (0.1-1.8 %) and 10 level cells are therefore no effect, and the auto configuration is unchanged. The refitted
    bins beat the current ones at one lane in all six cells (+0.7 to +3.8 %), a real gain for `--spec mtp
    --draft-tokens auto` at one request; at two lanes they were 2 faster and 3 slower (by 0.4-3.6 %) of 6, and at
    four and eight lanes MTP decodes plain. The table is shared with Qwen3.8-Flash-Next's MTP; it was adopted
    after the held-out and Flash-Next measurement below. Greedy output at one lane equalled
    plain decode on all 16 segments for every arm (stage 1b, 21 runs). C = 3 and 5-7 were not measured. On the CLI's
    chat prompts (one lane, 2026-12-08, [the guide](../qwen4-35b-a3b.md)) DFlash2 decodes 1.5-2.3 times as fast as MTP.
  - **The refitted bins and `mtp-rows` (2026-12-08).** Same harness, held-out text for the bins (Project Gutenberg
    and NInfer passages the table was not fitted on), arms alternating, two runs each. The refitted table (now the one
    `kMtpCumulativeBins`, shared with Qwen3.8-Flash-Next, whose heads measured alike without the cut: 0.29 / 0.41 /
    0.60 / 0.65 / 0.79 / 0.84 / 0.87 / 0.99 over 2,962 drafts on QAD Dense8) against Basalt's at one lane: Dense8
    greedy 527-529 against 515-527 tok/s (+1.4 %, ranges overlapping; the first two runs void, a peer's build ran
    beside them, rerun), sampled -0.7 %; FP8 greedy +2.0 %, sampled -0.4 %, all level; Flash-Next greedy +2.9 % with
    the ranges apart (+1.8 % for a table fitted to Flash-Next's own heads; on the fitting text +0.4 % and +0.9 %,
    level). `mtp-rows` (MTP rounds of two or more rows within `dflash2-rows`' caps, the drafts per row from the cut's
    calibrated acceptance against the measured round costs; model-quality 6.7's row) against MTP auto without it:

    | Artifact | MTP auto greedy / sampled, C = 2 / 3 / 4 / 6 / 8 | with `mtp-rows`, against it | DFlash2 auto, against `mtp-rows` |
    |---|---|---|---|
    | Dense8 greedy | 729-734 / 623-628 / 756-759 / 870-872 / 1,076-1,093 | +9.1 / +34.5 / +26.4 / +7.7 / -0.8 % (level) | -5.3 / -3.7 / -2.9 / +1.3 / +1.0 % |
    | Dense8 sampled | 627 / 592-604 / 715-717 / 839-840 / 1,042-1,046 | +5.5 / +28.5 / +22.6 / +8.1 / +1.1 % | +2.6 / -1.6 / -0.8 / +0.1 / -0.1 % |
    | bit-exact greedy | 623 / - / 633-636 / - / 936-946 | +9.2 / - / +32.8 / - / -1.1 % | -4.2 / - / -2.4 / - / +1.3 % |
    | bit-exact sampled | 511-513 / - / 575-584 / - / 878-882 | +4.6 / - / +27.6 / - / -0.3 % (level) | +2.7 / - / +0.9 / - / +0.7 % |
    | FP8 greedy | 370-371 / - / 361-363 / - / 419-421 | +4.9 / - / +21.3 / - / +14.8 % | -0.8 / - / +0.6 / - / -0.1 % |
    | FP8 sampled | 313-314 / - / 343 / - / 409-411 | +4.0 / - / +20.1 / - / +12.4 % | +6.0 / - / -0.5 / - / -0.2 % |

    At eight resident lanes rounds of eight rows decode plain under the 4-row cap (16-17 rounds of ~4,060); the
    bit-exact artifact's -1.1 % there has its ranges apart (926-935 against 936-946); a rerun (same build, 2026-12-08
    17:56, two runs an arm) gave 924-925 against 922-926, level, the whole cell 1.5-2 % below the first run's, and the
    same with the rounds kept from drafting (924-940) and with the rows shapes left out of the startup capture (84 ->
    59 graphs: 922-923), all with plain decoding's tokens on 16 of 16 segments: within the spread. A temporary switch
    lifting the resident cap to 8 rows (BQ-01's ceiling) gave at six lanes +12.0 / +8.6 % (Dense8) and at eight -0.9 /
    -1.2 % (Dense8) and +5.2 / +2.8 % (bit-exact), greedy / sampled. BQ-01 (`91151d175`, 2026-12-08) landed rounds of
    five and six rows for DFlash2 with `--draft-tokens auto` (`kRowsResidentMaxRows`; seven and eight rows lost on Dense8,
    0.977 and 0.938, and decode plain); `mtp-rows` keeps its rounds within 8 columns. Greedy tokens against MTP
    auto (16 segments): Dense8 14 / 14 / 15 equal at C = 2 / 3 / 4, bit-exact 12 / 15 at C = 2 / 4, first apart
    between the 11th and 175th token; MTP auto's own two runs parted on one segment at C = 2, and DFlash2 parted from
    MTP auto at C = 4 on the same segment and token as `mtp-rows`. Qwen3.8-Flash-Next (QAD Dense8, its n-gram table):
    C = 2 +1.4 % / level, C = 4 +8.0 / +11.5 %, C = 8 -3.0 % greedy (102 of ~4,000 rounds drafted) and +2.1 % sampled;
    C = 6 level (three runs each), C = 8 greedy -3.0 % again (three runs each) and sampled +2.7 %: registered there
    all the same by the owner's decision (2026-12-08), with these results in front of them. On Flash-Next at C = 2
    (pair rounds, greedy, held-out text) the refitted rates were level with Basalt's (196.6 against 196.6-197.8
    tok/s). `--reproducible` (Dense8, MTP auto) gave the same tokens at C = 1, 4 and 8 greedy and C = 1 and 4 sampled.
    Where Flash-Next's C = 8 greedy loss comes from (2026-12-08 17:56-18:10, two runs an arm, timing not resolved: the
    runs drifted 130 -> 138 tok/s): with `mtp-rows`' rounds kept from drafting (its 114 startup graphs against 78,
    8,836 expert-cache frames against 8,859) the tokens equalled decoding without it on 16 of 16 segments and the
    cache hit 61.3-61.4 % of routed experts against 61.4 %; with its rounds drafting (~110 rounds, ~90 drafts
    accepted) the tokens differed on 13-14 of 16 and the cache hit 60.6-60.7 %, with ~1-2 % more misses served on the
    CPU. The path's fixed parts leave the cache as it was; the loss comes with the drafted rounds and the text they
    lead to (sampled, where both arms' text is random, +2.7 %). **`--spec auto` stays DFlash2 at every lane count
    (owner, 2026-12-08), though the drafters now cross:** MTP with `mtp-rows` is 2-6 % faster greedy at C = 2-4 on the
    NVFP4 artifacts and 1-2 % faster sampled at C = 3-4 on Dense8; DFlash2 is 3-6 % faster sampled at C = 2, 4-5 %
    faster sampled at one lane on the NVFP4 artifacts (3 % slower on FP8) and 1.5-2.3 times as fast on the CLI's chat
    prompts at one lane (chat prompts at C >= 2 not measured); the cells left are within 2 %. The owner kept one
    drafter on general experience rather than give MTP a lane-count range of its own at C = 3-4.
  - **Still owed:** the served corpus (B3); the drafters at C = 5-8, now that DFlash2 drafts rounds of five and six
    rows at resident experts (BQ-01) and `mtp-rows` does not.
  - **One drafter.** The winner per lane count becomes the registered choice; if the two cross, each lane-count range
    gets its own.
  - **Lengths and companions.** `--draft-tokens auto`, the n-gram copy setting and the head choice come from the same
    measurement.
  - **Memory.** Only the chosen drafter's weights are bound.
- **Launcher and docs.** The launcher's defaults and the recommended configuration in `docs/cli.md` use the same auto
  choice.

## 13. KV formats, capacity and memory

- **Per-token KV** for the 10 QSA layers plus the MTP layer, including the BF16 pooled indexer keys
  (704 B a token, 11 layers):

| Storage | Per token | 262K | 1M (1,048,576) |
|---|---:|---:|---:|
| BF16 (K BF16, V FP16) | 22.7 KiB | 5.7 GiB | 22.7 GiB |
| `bf16p` | 17.5 KiB | 4.4 GiB | 17.5 GiB |
| INT8-G64 | 12.0 KiB | 3.0 GiB | 12.0 GiB |
| FP8-row256 | 11.8 KiB | 2.9 GiB | 11.8 GiB |
| K8V4 | 9.3 KiB | 2.3 GiB | 9.3 GiB |
| NVFP4-G16 | 6.9 KiB | 1.7 GiB | 6.9 GiB |
| K4V2 | 4.9 KiB | 1.2 GiB | 4.9 GiB |

- **Other state per sequence.** GDN state is 61 MiB a sequence, FP32 (FP16 is a candidate, as `fp16-gdn-state` on
  Qwen3.5). StateImages also hold the PLE conv state (4 × 2,048 channels × 9 columns) and the QSA pending-group ring.
- **Weights in VRAM** [E]: RadixArk Dense8 ~21.4 GB, plus 0.43 GB with MTP experts or 0.42 GB with DFlash2. RadixArk
  exact ~22.7 GB plus the same.
- **What remains on 32 GB** after the OS budget and ~2 GiB of workspaces and graphs: about 7-9 GiB for KV [E].
  - **1M tokens at C = 1:** fits with K4V2 (4.9 GiB); marginal with NVFP4 (6.9 GiB), decided by
    the planner on the real numbers.
  - **Other storages:** ~600-700K with INT8, ~350K with BF16.
- **Auto sizing.** The resident Program's `SequenceCapacityCurve` and a planner like `plan_qwen3_5_context` resolve
  `--kv-capacity auto` and `--max-context auto`. The upper bound is the model's native 1,048,576 positions (plain
  RoPE), which is also the engine's most: `--rope-yarn-factor` does not raise it. Capacity is
  fixed at startup and never shrinks. `--plan` and the launcher's "Will it fit?" use the same planner.
- **Host-resident KV (P4 candidate, from Strata #7774).** Strata holds 1M context with most K/V in pinned host memory
  and a 20,480-cell resident window. It can, because QSA reads ≤ 2,051 keys a query. Its "3.09 GiB for 1M tokens"
  is not a comparison: its own INT8 table gives 10,560 B a token plus 1,280 B of indexer, about 10.3 GiB at 1M (the
  3.09 GiB is likely the pinned share of its 3-GPU split [U]; survey §23.2). For Infernix this would raise
  context or concurrency beyond VRAM. The selected blocks change slowly between adjacent tokens, so only new blocks
  cross PCIe. Measured only if B6 needs more than VRAM-resident KV gives.
- **Indexer keys** stay BF16 (exact). FP8 indexer keys (SGLang and vLLM default) are a fast-path candidate. They
  halve the indexer scan, which at 1M context is ~67 MB per QSA layer a token.

## 14. Numerics and quality (D12, D13)

### 14.1 Precision boundaries

Flash-Next §16.5 applies: BF16 residual streams (FP32 streams measured worse), FP32 router and head logits, one BF16
rounding per norm, GDN gated norm with one rounding, BF16 QSA v / gate / gated product, FP32-mean pooled keys rounded
to BF16, FP32 indexer scores.

### 14.2 Op qualification

Follows `docs/maintainer/op-development.md`:

- Every new instantiation runs against its naive FP32/FP64 oracle at the 35B shape.
- Packed inputs (NVFP4, Q8, `bf16_p12`, FP8 rows) are decoded independently with their stored scales.
- Exact codecs (`bf16_p12`, the GGUF import, the device hash) use exact oracles.
- Production routes are qualified directly against the oracle.

**Tests to add, from bugs other engines found (survey §23.4, 2026-12-04; none written or run yet):**

- **QSA pending ring at verify widths.** SGLang #54413: a pending ring of `ratio` rows corrupted compressed keys when
  the verify width exceeded it. Infernix commits only accepted columns (`qsa_commit_tails`), which probably avoids it
  [U]. Test: verification of 4, 8 and 12 columns gives equal output on the reproducible route.
- **Padded rows on index-sharing MTP steps.** vLLM #71919: padding rows read a stale `valid_count` on draft steps that
  skip top-k. Check Infernix's padded columns on the same steps.
- **Segmented indexer append.** Basalt f16feaf7: a multi-segment append rotated later segments' keys with the first
  row's position, and the pooled key of a block completed in that window was wrong. Test a multi-segment append whose
  segments complete a pooled block.
- **Root boundary with Qwen4's reasoning-effort turn.** Basalt c97d9d66: the encoder's own short system turn put the
  prefix cache's root boundary below its minimum, so no root checkpoint was taken. Check Infernix's root-boundary rule
  against the Qwen4 template (§15).
- **MTP stem.** NInfer `7525a87e`, Basalt, Strata and vLLM read the pre-mixer 4-stream residual with a global RMSNorm
  over the full 4H width before `fc_hidden`. Confirm Infernix's MTP stem matches (§9.8).

### 14.3 Routes

- **Reproducible.** Deterministic and request-invariant:
  - every projection has a column-invariant route
  - deterministic top-k ties
  - no atomics in reductions
  - verify equals decode
  - rows equal one row (TokenSpeed's tests)

  Its bits are not promised across versions.
- **Lossless.** Every operation correctly rounded against exact oracles; bits fixed; refuses speculation.
- **Expert arithmetic on these routes.** Both run the exact A16 arithmetic. The default route's arithmetic is decided
  per route class by the rule in §9.4.

### 14.4 Fast-path registry

- **Geometry key.** The key gains {hidden, query heads, experts, expert intermediate}. No Flash-Next row applies to
  the 35B (B2 1.15).
- **Candidates,** each qualified under the numerical acceptance policy for the kernels it changes and registered
  only where measured faster:
  - **Speculation and scheduling:** `adaptive-speculation`, `adaptive-mtp`, `adaptive-dflash`, `free-cache-resume`,
    `preemption`, `idle-wide-prefill`, `prompt-pv8`.
  - **Arithmetic:**
    - the prompt class's expert arithmetic (two-term FP4 or int8 A8 against A16), qualified as the prompt route under
      the §9.4 rule
    - Q8 HC
    - FP8 indexer keys
    - FP16 GDN state
    - `gdn-tree-closed-form`
    - int8 prompt scores

### 14.5 Model-level quality (R2: "in line with llama.cpp")

- **Owner, 2026-12-04: the engine comparison uses SGLang, and the quality runs wait.** llama.cpp's Q4_K_M quantizes
  Qwen's BF16 weights itself, so its KLD against Infernix's lossless reference mixes other weights with engine
  arithmetic. SGLang serves RadixArk's NVFP4 checkpoint on the RTX 5090 (PR #55182; Marlin W4A16 experts on SM12x,
  the PLE table in host RAM), so against the same reference (the bit-exact artifact's lossless route, WikiText-2,
  `tools/quality/engine_compare.py`) it measures engine arithmetic alone. It replaces llama.cpp in the comparison;
  the runs are postponed until the owner resumes them. Prepared: `engine_compare`'s `infernix` engine kind (another
  artifact's default route as an engine) and the 35B configuration's Infernix arms; still to write: an SGLang rows
  adapter (full logits from its process, as `vllm_rows.py` does for vLLM).
- **Two kinds of check, kept apart.**
  - **Same-weights correctness** (the P1 exit). Per-block FP64 checks (`tools/flash_next/block_check.py`) and
    Transformers-module checks (`upstream_check.py`: Transformers modules in BF16 with RadixArk's own weights, one
    layer at a time). Plus the default route against the lossless route on the same artifact, within the existing
    bounds. An artifact with NVFP4 experts cannot match BF16 weights within rounding, so BF16 logits are not a
    correctness gate.
  - **Checkpoint quality** (a reported column, not an exit gate). KLD against BF16 logits, and paired ΔNLL against
    the real text.
- **BF16 logits.**
  - **Source.** llama.cpp `llama-perplexity --kl-divergence-base` on ggml-org's BF16 GGUF (111 GB, experts in RAM),
    over a fixed corpus: code, document and chat segments as in Flash-Next §16.5, plus `perplexity-1m` windows.
  - **Feasibility [U].** 111 GB against 95.8 GiB of RAM means paging from D:'s NVMe, at a speed not measured.
  - **Fallback.** Fewer tokens. If that is still impractical, the Q8_0 GGUF (59.4 GB, fits in RAM) as a
    near-reference, with its own deviation disclosed.
  - **Cross-check** against layer-streamed Transformers BF16 on CPU over 3 short sequences: top-1 agreement and KL at
    the rounding level. It loads one layer's weights at a time. A whole-model load (113 GB) does not fit in RAM [U].
    This validates llama.cpp's day-old Qwen4 code.
- **Compared on the same corpus.**
  - Infernix RadixArk exact and Dense8, each with the default expert arithmetic, A16, int8 A8 and W4A4
  - Infernix GGUF imports
  - llama.cpp Q4_K_M, Q6_K, Q8_0 (ggml-org's own KLD on 20 × 512 tokens: Q8_0 0.036, Q6_K 0.048, Q4_K_M 0.125)
- **Criteria.**
  - Each Infernix GGUF import's KLD equals llama.cpp's on the same file within honest rounding (arithmetic parity).
  - **R2's check.** Dense8 with the default expert arithmetic has KLD ≤ llama.cpp Q4_K_M's (the size-comparable quant). A shortfall
    is reported to the owner, not hidden by changing the comparison.
  - **Fast paths** keep the existing statistical bounds unchanged ("no wider bounds").
  - Dense8's and exact's KLD, at each expert arithmetic, are reported side by side. They are
    not preconditions for Dense8 being primary (O2).
- **KV storages.** Each of the 8 storages gets its perplexity delta against BF16 KV (every KV format qualified).

## 15. Frontend, tools, APIs, constrained decoding, vision

- **Tokenizer.** `tiktoken.model` plus `tokenizer-compat/tokenizer.json` (qwen35 pre-tokenizer + `ignore_merges`).
  Golden test against tiktoken on the tokenizer corpus.
- **Chat encoding.** A native port of the official segment encoder `encoding_qwen4.py`:
  - roles system / user / assistant / tool (`<|im_start|>tool`)
  - compact `<think>…</think>`
  - the system line "Reasoning effort is set to {xhigh|high|low|off}." (default high)
  - `preserve_thinking` on by default
  - multimodal placeholders
  - control tokens only from the encoder, never from data

  Golden-tested against the Python encoder over conversations with tools, images and preserved thinking. Exact
  prefix-reuse boundaries come from its segments.
- **Option mapping.** `--reasoning-effort` maps none → off, low → low, medium/high → high, max → xhigh, and
  `--no-thinking` → off. Thinking budgets and the reasoning loop work as today.
- **Tools.** Qwen3-Coder XML tool calls, read by Infernix's parser as for the other Qwen models and checked against
  the `qwen4_detector.py` golden turns. `tool_choice`, strict and tolerant modes work as today.
- **Sampling presets** from `generation_config.json` and the card: thinking T 1.0 / p 0.95 / k 20; non-thinking
  T 0.7 / p 0.8 / k 20 / presence 1.5. Generation eos [248,046, 248,044].
- **Constrained decoding.** XGrammar over the 248,320-token vocabulary, unchanged otherwise.
- **APIs.** Every endpoint Infernix serves today: chat, responses, messages, decide, score, models, metrics, slots and
  monitor. No model adds completions, embeddings or tokenize endpoints, and this one does not either.
- **Vision.** Images, video and PDF through the Qwen3-VL tower; resident by default on this Program (§15B).

## 15B. Vision and video on the resident Program (owner, 2026-12-04: vision in the artifact, `--vision-offload` supported, video planned)

- **In the artifact.** Both artifacts carry the `vision` component (the 27-layer tower and merger, stored as the recipe
  stores it) and its resources (`preprocessor_config.json`, `video_preprocessor_config.json`). An engine binds the
  tower only with `--vision`; without it the tower costs nothing.
- **Why the Flash-Next path does not carry over.**
  - **Lending.** Flash-Next borrows the encode window from its expert cache: the handoff (the encoded columns that
    live until the prompt's last prefill call) and the layer-major pass with the offloaded tower's staging.
  - **Resident mode has no cache.** It has nothing to lend (`frames() == 0`).
  - **Admission failed before the window below.** `plan_vision_window` refuses a zero frame pitch, so a resident
    engine with `--vision` refused every image or video until the resident encode window (built 2026-12-04).
- **The resident encode window.**
  - **Owner.** The Program allocates one arena at startup, and `plan_device` counts it. KV sizing and
    `--max-context auto` therefore leave room for it, and `Engine::plan` reports it.
  - **Size.**
    - The handoff of the 32,768-token aggregate envelope (2 × 2,048 × 32,768 B = 128 MiB).
    - The pass of the worst admissible mix (`resident_vision_window_bound`): every encoded item keeps a residual and
      position ids for the whole pass (each allocation 256-byte aligned) beside the stage scratch of the largest item,
      so the worst mix is one item at the item cap (`--vision-max-merged`, at most 16,384 merged tokens = 65,536
      patches) with one-token items filling the aggregate. The window the start allocates is the smaller of this and
      the single-largest-item pass it reserved before (RX-86, 2026-12-14): a smaller item cap reserves less and leaves
      the KV the rest (a 4,096 cap: 593.6 MiB instead of 954.5 on the 35B). At the default cap the bound would be
      148 MiB more, taken from the KV of every start, text alone included, for one mix (two 16,384-token items in a
      prompt) that the window refuses cleanly instead; the old size stays the ceiling.
    - All are capped by `--max-context`, since no item or prompt holds more visual tokens than the context.
    - The offloaded tower's staging region when `--vision-offload on`.
  - **Computed before load.** The pass bytes come from the vision weights' stored formats, through a form of
    `plan_vision_pass` that takes the weight geometries rather than bound parameters. The Program then checks the
    exact pass against the arena.
  - **Placement.** Unchanged:
    - placement W runs the whole pass from the prefill workspace when it fits and is short
    - placement L steps the pass layer-major from the arena between prefill calls
    - the handoff always comes from the arena
  - **Concurrency.** One lane encodes at a time. A second lane's media binding waits while the arena is held, as
    Flash-Next's binding waits on lent frames, and is not refused. A single item beyond the envelope is refused at
    admission as today.
  - **Release.** Leases on the arena are released, never given back to an expert cache. Resident mode never calls
    `split` or `give_back`.
- **`--vision-offload`.** Residency-keyed (§5.1).
  - **`auto` = off on the resident 35B.** The tower stays device-resident: no PCIe traffic per encode and the
    fastest TTFT. Its bytes count in the dense weights.
  - **`on`.** The tower stays in pinned RAM and streams through the arena's staging region layer by layer (the
    existing `VisionWeightStream`), returning its VRAM to KV.
  - **Same bits.** Both run the same arithmetic on the same stored formats, so their outputs are bit-identical.
    That is tested.
- **Video (plan).**
  - **The reference.**
    - Qwen4's processor (`processing_qwen4.py`) vendors Transformers' `Qwen3VLProcessor`, and the video processor is
      `Qwen3VLVideoProcessor`.
    - Frames are sampled by fps within min/max frame counts and the size bounds of `video_preprocessor_config.json`
      (shortest edge 4,096 px, longest 25,165,824 px over the clip).
    - Patches are 16 × 16 with a temporal patch of 2 (frame pairs) and a 2 × 2 merge.
    - Each frame pair is rendered as `<t seconds><|vision_start|><|video_pad|>×(h·w/4)<|vision_end|>`, with `t`
      the midpoint of the pair (the processor's `timestamp_anchor` default) at one decimal.
    - Positions are the 3-axis interleaved RoPE over each pair's grid, with the timestamps carried as text.
  - **Already present in Infernix.** The Qwen3.5 / Flash-Next frontend implements this form:
    - FFmpeg decoding
    - fps, min and max frames read from `video_preprocessor_config.json` with the processor's defaults
    - midpoint timestamps (`qwen3_5/frontend/processor.cpp` `video_timestamps`)
    - frame pairs as attention segments in the tower
    - the 3-axis positions
  - **Work, in order.**
    1. **Diff the processors.** Compare `processing_qwen4.py` with the Qwen3.5 processor Infernix mirrors: sampling
       defaults when the config omits fps and frame counts (Qwen4's omits them), timestamp anchor and format, the
       per-frame token count, the size bounds and the smart-resize rounding. Record each difference and port it.
       **Done 2026-12-04.** Equal: sampling (2 fps, 4-768 frames: the config omits them and both take
       `Qwen3VLVideoProcessor`'s defaults), size bounds (read from the config), midpoint timestamps at one decimal,
       h·w/4 tokens a frame pair. One difference, ported: Qwen4's processor splices the frame groups in place of the
       template's `<|video_pad|>` alone (in token space), so the template's outer `<|vision_start|>` ...
       `<|vision_end|>` stays around them; the Qwen3.5 family's processor (transformers up to 5.9) replaces the whole
       wrapper. The frontend keys this on the video config's `processor_class` (`Qwen4VLProcessor`:
       `ProcessorOptions::video_keeps_wrapper`), with a frontend test. The chat template itself: Python's Jinja renders
       it as the reference encoder does in 11 cases; `infernix_qwen4_chat_golden_real_test` checks the frontend's
       own renderer and encoding against the encoder's text and ids in 15.
    2. **Golden test `video_golden_real` on the 35B.** For fixed clips (short, long, odd sizes, variable fps), the
       token ids, grids, timestamps and 3-axis positions must equal `processing_qwen4.py`'s. The tower's merged
       outputs per frame pair are checked against the FP64 oracle (the image tower's criterion).
    3. **Envelope and admission.** A video's tokens count against the 32,768-token aggregate.
       - **Frame budget (a decision).** Either reduce frames by the processor's rule (fps down to `min_frames`)
         before refusing, or refuse as Flash-Next does today. Measure against the reference and decide.
       - **Errors.** The request error names the budget, as for images.
    4. **Resident window.** The arena covers the largest video item (16,384 merged tokens), which needs no change.
       Long clips step layer-major (placement L) so other lanes keep decoding.
    5. **Prefix cache.** A video item is one reuse unit: a frontier never resumes inside it (the existing rule).
       Multi-turn conversations re-encode only items past the reused prefix.
    6. **APIs.** The existing surfaces: OpenAI `video_url`, Responses `input_video`, and video inside tool results
       per `docs/serving.md`. The Anthropic messages API has no video type, unchanged.
    7. **Quality.** Video QA on a few public clips against Transformers' outputs (greedy agreement and per-token KL
       on forced continuations). Images likewise with `vision_golden_real`.
    8. **Speed.**
       - **Measures.** Tower throughput (patches/s) at the 35B's resident placement, and TTFT for a 30 s and a 2 min
         clip at the default fps, against SGLang's Qwen4 numbers where published.
       - **Levers, only if measured slow.** Batching frame pairs across items in one pass, and the tower's
         attention per segment.
  - **Not planned.** No audio track: Qwen4-35B-A3B has no audio encoder.
- **Tests.**
  - `vision_golden_real` and `video_golden_real` on the 35B.
  - A resident-arena accounting test: `Engine::plan` and startup agree, and `--max-context auto` leaves the arena.
  - Two lanes with images: the second waits and both finish.
  - `--vision-offload on` against `off`: bit-identical outputs.
  - The existing vision serving schema tests.

## 15A. Ablation sidecars and dynamic ablation (D15, R12)

### 15A.1 Static `--ablate` (reuse)

- **Lanes and geometry.** Lanes `attn` (the attention or GDN block output) and `mlp` (the MoE output) on each of the
  40 layers, cut before the hyper-connection inject. direction 2,048 wide. The sidecar format is
  the common one ([docs/ablate.md](../ablate.md#the-sidecar-file)), unchanged.
- **The cut is fused into the inject today** (`hyper_connection_cut_inject`, `moe_combine_cut_inject`). A cut lane
  removes the direction from what all four streams receive.
- **Refusals.** Refused with `--lossless`, as everywhere. Drafters are not cut.

### 15A.2 `--dynamic-ablation on` (port of Inkling 2's contract, `docs/ablate.md`)

- **The decision.**
  - Every request starts on the stock model.
  - At the end of each user message in its prompt, the engine reads the gate's score. The segment encoder (§15)
    marks those turn ends exactly; tool results, assistant prefills and answer openers are not user turns.
  - Score = Σ_l w_l · dot(row_l, h_l), summed in FP64 over the BF16 values in index order. h_l is layer l + 1's mixer
    input at that column: the 2,048-wide vector Flash-Next's `/v1/score` returns as `hidden_states`.
  - Thresholds come by form: reasoning effort `off`, or any other effort.
  - A score at or above the threshold on any user turn sends the request to the cut. The conversation stays cut from
    that turn on.
- **A cut request.** Its lane's cut flag switches on. Its prompt is prefilled again with the cut, from the deepest
  cut state the prefix cache holds. Its first token comes from the cut model. Nothing reaches the client before the
  decision.
- **Engine work.**
  - **A per-column cut flag** (one byte a lane) in the cut-inject kernels, so one set of decode graphs serves cut and
    stock columns. Stock columns skip the cut and keep the plain kernels' bits.
  - **The turn-end probe:** the existing prompt-hidden-state readout at turn-end columns, and one stream
    synchronization per user turn whose score is not yet known.
  - **The turn-score table** (16,384 turns), saved with `--prefix-cache-file` (format 8 carries the scores).
  - **Cut-tagged prefix keys** for blocks and StateImage snapshots. The snapshots include the PLE conv state and the
    QSA pending-group ring, so stock and cut states never mix.
  - **Reporting:** the request log's `ablation_gate` record, the `/metrics` probe and cut counters, and the console
    line.
  - **Refusals:** without `--ablate`, with a sidecar that has no gate, and with `--lossless`. On the reproducible
    route the decision depends on the request alone.
- **`tools/ablate` support.** `qwen4` gains:
  - the direction fit at hidden 2,048 over 40 layers and two lanes
  - the gate fit, by the existing method (`docs/ablate-fitting.md`): harmful, harmless and 160 generic instructions,
    bare and under four agent contexts; layer weights from the inverse harmful-minus-harmless gap; thresholds per form
    from the validation harmful prompts
  - the gate written into the sidecar
- **A fitted sidecar with a gate** (P3). Validated by the same pre-registered rules as Inkling 2's published
  refusal-cut sidecar, and published only under O7.
- **Costs measured in P2:**
  - the probe synchronizations per user turn
  - the cut request's second prefill (from the deepest cut state)
  - decode with the cut-inject kernels on every cut lane (stock columns skip the cut)

### 15A.3 Status (2026-12-05)

- **Built** (engine `models/qwen4/program/dynamic_ablation.cpp`, shared gate code `models/ablate/gate`):
  - The probe reads the turn ends inside the prompt calls that hold them (`ForwardBatch::hidden_columns`), so a stock
    request runs the calls it runs without the option. Exceptions: a call holding more than 64 unread turn ends ends
    after the 64th; an undecided request joins no prefill group or layer walk, and runs a pair call apart only when a
    turn end lies in its tail.
  - The lane switch (`ops::DirectionCut::lane_on`, by the call's slots) is read only by graph-captured rounds and by
    eager calls that mix cut and stock lanes. An eager call of one kind runs the plain injects or the cuts.
  - Cut keys: `ablate::cut_extras` on the prompt's blocks and the trailing extra, a pause's ledger included. A cut
    request takes no snapshot below 64 tokens, and an undecided one no source past its next unread turn end.
  - The restart is in place: it releases the stock pass's pins and pages and binds the deepest cut source a lane may
    take without an SSD read, or else a root start. If the pool cannot hold the whole prompt, reserve_units grows it
    (the Engine then reclaims or pauses as for any growth).
  - Turn scores go into the prefix cache file's family bytes. `/v1/score` takes
    `hidden_states_position: last_user_end` for fitting. `/v1/score` itself is not gated on the 35B.
  - `tools/ablate` fits the gate for `qwen4_moe_text`: default rows 15-35, not measured.
  - Flash-Next (2026-12-09): the same Program code. Its template renders tool results as a user message of
    `<tool_response>` blocks, so the turn scan (`models/ablate/turns.h`, shared with the Qwen3.8-27B) skips a user
    message holding that token (an added token the frontend never matches inside message text). An undecided lane keeps
    the layer walk: each chunk's batch captures its probe columns into its slice of the probe buffer, a span holds at
    most 64 of them (walk_span_end), a probing group runs the full last layer (no K/V-only form: the last row is the
    MoE input), and walk_step reads the gate once the span is enqueued, before its routes and anything sampled. A cut
    restarts as after a chunk-major call; it discards the span's work after the deciding chunk (at most 65,536
    tokens), where ending spans at each unread end would re-stream the offloaded experts for every undecided prompt.
    Default gate rows 18-42 (the proportion), not measured.
  - Refused with `--lossless`, without `--ablate` and without a gate.
- **Tests**: `infernix_qwen4_dynamic_ablation_test` (host) and `infernix_direction_cut_test`'s lane switch at
  2,048 (stock columns equal the plain injects' bits, cut columns the cuts'). `infernix_qwen4_dynamic_ablation_real_test`
  covers stock and cut requests against the no-sidecar and always-on runs on the reproducible route, beside each
  other, under DFlash2, after a restart with saved scores, with raw and templated requests of the same tokens sharing
  no cached state, and a continued conversation cut at admission by its first turn (sticky). It checks the reported
  score against the scoring Engine's hidden states (scored stock under the option), the refusals without a gate and
  with `--lossless`, and on the default route the pair-call probe and an 80-turn prompt (one call split after its
  64th turn end). All pass (Dense8, INT8 KV, RTX 5090, 2026-12-05). `ablate_real`, `prefix_cache_real`,
  `resume_cold_real`, `prefill_group_real` and `preemption_real` pass too.
- **Open**:
  - The costs above are not measured.
  - No fitted sidecar.
  - Not exercised: a media prompt through a cut restart, a pause or Replay of a cut request, the restart's KV-shortage
    fallback, and forced (control) tokens on a cut lane.

## 16. Feature parity with Qwen3.8-27B (R1)

Status: **reuse** (works once the forward does), **build** (new work here), **N/A** (with the reason), **owner**
(decision O#).

| # | Feature (27B inventory, report A) | Status for the 35B | Test |
|---|---|---|---|
| 1 | All 7 KV dtypes (`bf16`, `bf16p`, `int8`, `fp8`, `nvfp4`, `k8v4`, `k4v2`) | build: QSA 16/2 decode and prompt instances per storage, MTP KV | QSA oracle per storage; perplexity per storage |
| 2 | `--kv-capacity auto`, `--max-context auto` (to 1M), `--vram-headroom-mib`, `--vram-past-budget`, `--embedding-host`, `--plan` | build (curve, planner); reuse the options. `--max-context auto` written 2026-12-04 (resident experts only: the largest context whose KV pool, shared by the lanes, fits; offloaded experts keep refusing it; not yet run) | planner unit test; startup log; `--plan` report |
| 3 | Lanes 1-8, decision lanes, FIFO ingress with bypass, preemption + Replay, free-cache resume | reuse (Flash-Next Program pieces). 2026-12-04: `preemption`, `free-cache-resume` and the pair rounds (`dflash2-pairs`, `adaptive-speculation`) are request-coupling fast paths; registered for the 35B ahead of a gate by the owner's decision (2026-12-04). Before that, without `free-cache-resume` a resume landed on the prefill-chunk grid, which made every prompt shorter than Flash-Next's 16,384-token chunk unresumable (`media_reask`, `finish_beside_binding`, `prefix_cache`, `resume_cold` failed); resident Qwen4 now defaults to a 4,096-token chunk (prefill +1.7 % at 4K prompts, -2.4 % at 16K, 4 GB of workspace freed) | `engine_preemption_real`, `invariance_real` on the 35B artifact |
| 4 | Hybrid prefix cache (device / host / SSD tiers, persistence, taps, holds) | reuse, with the PLE conv state and QSA ring in StateImage | `hybrid_prefix_real`, `resume_cold_real` |
| 5 | CUDA Graphs per (B, T); `--no-cuda-graph` | reuse; `--no-cuda-graph` build (Flash-Next refuses it) | graph-count test; eager run equals graph run |
| 6 | `--reproducible` | build. 2026-12-04: the forward's decode-width check (`infernix_qwen4_forward_real_test TOKENS --decode-widths`) found the one problem whose route changed arithmetic with the call's width: the GDN input projection Q8 [12288,2048] (Qwen3.6-35B's routes: DecodeR8Direct at one column, split-K MMA at 2-96), which made `startup_capture`, `preemption`, `queued_growth` and the vision contention case leave their solo ids. Decode and verification calls of up to 16 columns now take its column-invariant schedule (the same split-K reduction; only the one-column kernel changes). Verified 2026-12-04 15:02: the decode-width check passes (every width 1-8 bit for bit), and `startup_capture`, `preemption`, `queued_growth` and `vision_lend` pass; the invariant schedule costs nothing (one column 19.04-19.49 us against DecodeR8Direct's 19.58, graph-timed, cold L2; 2-16 columns the same kernels). Every other 35B problem passed (Q8 tables, HC, QSA, router, experts, the trimmed last layer) | `--decode-widths`, `startup_capture_real`, `preemption_real`, `queued_growth_real`, `vision_lend_real` |
| 7 | `--lossless` | works (2026-12-04): `lossless_real` (deterministic, width- and selection-invariant scoring) and `lossless_generation_real` (the cache form equals the window form) pass on the screened Dense8; the lossless tile products checked at K 2,048 and 512 against the exact oracle (`infernix_lossless_linear_test`). The default and reproducible routes' KL against it: `quality_35b.ps1` | `lossless_real`, `lossless_generation_real`, `lossless_linear` |
| 8 | `--logits-dtype`, `--fast-path`, `--no-fast-path` | reuse (registry with the geometry key) | fast-path unit test |
| 8a | Expert activations by the owner's rule per route class (§9.4; A16 prompts and decode on both artifacts since 2026-12-05). Opt-ins: `--a8-activations` (int8 A8 in both classes, dense Q8 problems included), `--a16-activations` (A16 in both classes, exact limbs in decode and verification, BF16 tensor cores in prompts since 2026-12-05, where the reproducible route returned to the exact limbs on 2026-12-20; the lossless route keeps its own kernels), `--expert-a4-activations` (canonical W4A4 on the checkpoint's static scales, in prompt calls since 2026-12-05; decode and verification stay A16). Dense activations stay 16-bit by default, as in Qwen's FP8 release | build the four expert arithmetics at 2048/512 and the K 2,048 dense A8 problems. **Prompt class decided (2026-12-05): A16 on both artifacts** (BF16 tensor cores with FP32 sums; the owner moved the bit-exact artifact, then Dense8, whose dense prompt projections take `q8-dual-int8`'s 16-bit limbs). **2026-12-06: both NVFP4 artifacts' prompt experts on three A4 terms** (`expert-a4-residual-3`, registered by the owner's rule: on Dense8 KL 0.019360 against the 16-bit route's 0.019344 from the lossless route, prompts +7.43 % at ~8K tokens, level at ~300; on the bit-exact artifact +7.72 % at ~8K; §9.4; `expert-a4-residual-3h2` an opt-in); the A4 routes take prompt calls only. **Owner 2026-12-12: Dense8's default route takes `--a8-activations`' prompt routes** (two A4 terms, one-limb int8 dense, int8 mixers; prompts +24.9 / +27.6 / +23.3 % at ~1K / 8K / 64K tokens, KL from Qwen's FP8 model 0.068791 / 0.052546 against 0.066477 / 0.049695 and SGLang's 0.070627 / 0.053554, plain decode level, drafted prose -7.6 %, 205 MiB VRAM; §9.4); `--a16-activations` keeps the 16-bit class there (three A4 terms, two limbs), and `--no-fast-path expert-a4-residual-3` beside it the BF16 prompt experts. The two-term FP4 route (`expert-a4-residual`, Dense8's default from 2026-12-04 to 2026-12-05) is `--a8-activations`' on both: on the bit-exact artifact +13.6 % / +12.8 % there with the BF16 tiles of 2026-12-05 (bit-exact default pp4096 18,734-18,741, pp16384 18,240-18,264, +59.8 % / +58.0 % over the runtime-shape mixers); Dense8: pp4096 15,888 -> 21,400-21,419 tok/s, pp16384 15,737 -> 20,680-20,696, Dense8 INT8 KV; three terms slower; registered by the owner's fast-path rule, no certification run; 2026-12-05: still 13.9 % / 12.7 % faster than A16's fastest prompt route, BF16 tensor cores, which `--a16-activations` and `--reproducible` now take for prompts: pp4096 +18.2 % and pp16384 +16.5 % over the limbs, indicative). **Decode class decided: exact A16** (op bench, §9.4: int8 A8 never faster, two-term decode kernels 64-71 % slower at Flash-Next's geometry, not ported). **`--expert-a4-activations` built (2026-12-05):** canonical W4A4 at 2048/512 on resident banks, Flash-Next's narrow, one-column and wide kernels templated on the geometry, qualified against the FP64 oracle (§9.4), offered by the launcher as an opt-in; no model-level quality run yet. `--a8-activations` (2026-12-05): both artifacts' experts' prompt calls on two A4 terms, and Dense8's wide Q8 dense projections of prompt calls on int8 tensor cores, one int8 code per value under a power-of-two scale per 32; the experts' int8 W4A8 kernels are not used (qualified at Flash-Next's width only and slower here); the launcher offers it for both artifacts. **Dense prompt projections (2026-12-05): `q8-dual-int8` registered on Dense8** (two int8 limbs per value, a 16-bit fixed point per 32 values on int8 tensor cores; more precise than the BF16 route and prompts +2.4-3.6 %) | route oracle tests per arithmetic; resumed-equals-cold and chunk-width tests; KLD per arithmetic (§14.5) |
| 9 | `--spec auto / mtp / dflash2 / off`, `--draft-tokens N / auto`, `--spec-min-p` | build (calibration, auto choice) | `spec_auto` startup test; B3 |
| 10 | `--spec dflash` (v1), `--spec dspine` | N/A: no DFlash v1 or DSpine drafter exists for Qwen4 (built when one exists) | – |
| 11 | Tree verification (`--draft-tree-nodes`, `--draft-tree-paths`) | built 2026-12-07: DFlash2 trees in one-request rounds as path rows, since QSA has no tree form ([tree verification](tree-verification.md#qwen4-dflash2-trees)), each shape's verification a CUDA Graph captured at startup on resident experts; offloaded experts verify at most 8 columns a tree round, uncaptured (2026-12-08: Flash-Next's 16-column trees failed the tree test's quality bounds, 7.2 nats against the chains' 3.2; its dense routes are column-invariant only up to 8 columns); `--draft-tree-nodes auto` gives each tree what its branches hold in those columns; MTP trees refused (leaves only, each a whole path row) | `infernix_qwen4_ngram_tree_real_test` with `INFERNIX_QWEN4_DFLASH2` |
| 12 | N-gram copy proposals incl. `auto` | build `auto` by measurement | `ngram_*_real` |
| 13 | `--lm-head-draft` | build (Q4 proposal head at K 2,048) | proposal-head test; acceptance unchanged in output |
| 14 | Decode screen (screened full head), `--screen-heads` | built (written 2026-12-04, measured 2026-12-05): the screen kernels are templated on the head width (`ScreenWidth<2560>` and `<2048>`, `ops::screened_head_width`), so the MTP drafter's proposal head binds its screen at 2,048 with `--lm-head-draft`, and `--screen-heads` takes `Qwen4MoeForCausalLM`. Measured against the unscreened heads on Dense8 (above) | `screened_head` op test at both widths; drafting A/B |
| 15 | Ablation sidecars (`--ablate`, attention and MLP lanes, 40 layers, a direction 2,048 wide) | reuse; check `tools/ablate` at hidden 2,048 [U] | `ablate_real` on the 35B |
| 16 | Dynamic ablation (`--dynamic-ablation on`, gate in the sidecar) | built 2026-12-05 (§15A.3): engine port and `tools/ablate` support; a fitted sidecar with a gate is owed (owner) | a stock request under the option equals the no-sidecar run bit for bit (reproducible); a cut request equals the always-on run from its first token; sticky conversation; prefix-cache separation; restart with saved scores |
| 17 | Constrained decoding (GBNF, choice, regex, JSON object or schema, all HTTP forms) | reuse | `constraint_real`, `grammar_real` |
| 18 | Tools (`tool_choice` forms, parallel, strict, custom and deferred tools, tolerant parsing) | reuse (owner, 2026-12-05): Infernix's parser, as for the other Qwen models; `--tolerant-tool-calls on|off` means what it means there, on for this model by default for now. A port of the release's `qwen4_detector.py` read the calls with `off` from 2026-12-04 (never in a release) and is removed: the release's reading is a parity check, its differences listed (serving.md) | `infernix_qwen4_tool_calls_test`: Infernix's parser (strict, tolerant, constrained) against 28 golden turns of the detector (`generate_qwen4_tool_call_golden.py`); `tools_real` |
| 19 | Thinking controls (effort, budgets, preserve, restore, reasoning loop, early-close guidance) | reuse: the compat template renders as the segment encoder does, text and ids, in 15 cases (`infernix_qwen4_chat_golden_real_test`, passing 2026-12-04). It found one defect, fixed: `reasoning_effort: none` raised in Qwen4's template (its efforts are xhigh/high/low/off); the frontend now probes whether a template accepts 'none' and otherwise renders thinking off alone | frontend goldens; `reasoning_loop` test |
| 20 | APIs (chat, responses, messages, decide, score, models, metrics, slots, monitor, SSE details) | reuse | serving schema tests on the 35B |
| 21 | Causal scoring (`--causal-scoring`, `infernix-perplexity`, `infernix-certify`) | reuse | `score_real` |
| 22 | Vision (images, video, PDF), `--vision-offload`, media caches | the resident encode window and residency-keyed offload (§15B); video verified against `processing_qwen4.py` | `vision_golden_real`, `video_golden_real` on the 35B; offload on/off bit identity |
| 23 | LoRA (`--lora`, HF PEFT) | later (owner, 2026-12-04, O6): not in Phases P0-P3 | – |
| 24 | Launcher (family classification, option rules, defaults, catalog, "Will it fit?", Ablation page, adapter matching) | build. Written 2026-12-04: family `qwen4-35b-a3b` by hidden 2,048 with resident experts, `--max-context auto` default; since 2026-12-05 it offers `--expert-a4-activations` (canonical W4A4) and `--a8-activations` (both artifacts: the two-term prompt experts, and Dense8's one-limb Q8 dense prompt projections), not `--a16-activations` (the experts run 16-bit by default); the catalog lists both artifacts (Dense8 recommended), each offering both n-gram volumes with its repository's own recommended, and the web UI names BF16 P12 and Q8_0 volumes. "Will it fit?" is `infernix-serve --plan`, which plans the resident Program | `test_launcher`, option-coverage test |
| 25 | `--rope-yarn-factor` | reuse (QSA RoPE) | startup bound test |
| 26 | Host-tier GDN state precision `--cache-host-state` | reuse | prefix-cache tests |
| 27 | `--use-original-*-prefill-kernel`, `--prefill-split-workspace-mib` | N/A (27B prompt kernels) | – |
| 28 | Recommended configuration, deploy `.bat`, benches, performance and quality pages | build | docs links; `git diff --check` |
| 29 | PLE n-gram table: FP8 first, `bf16_p12` second, RAM or SSD (R5, R6) | build (§7) | RAM equals SSD rows test; volume oracle; ABBA disclosure |

## 17. Milestones (35B only; every milestone ships optimised kernels, R7)

- **P0, day 0-1.**
  - **Setup.** The downloads (§18, running). Work in a worktree on branch `feat/qwen4-35b`.
  - **References.** Update llama.cpp to a build with Qwen4 (#33626, merged 2026-12-03) and record its BF16 reference
    logits. Run the Transformers CPU cross-check.
  - **Settle Q2** (§3.4).
  - **Exit:** reference logits stored; Q2 decided with evidence.
- **P1, core; rough 6-10 working days [E].**
  - **Model and artifacts.** Converter and both RadixArk recipes; the FP8 volume; config, registry and the resident
    Program.
  - **Kernels.** §9.1-9.6 and the vision tower at the 35B shapes, at production quality, with oracles and benches.
  - **Serving path.** Frontend and tokenizer; plain decode, prefill, lanes and graphs; the 8 KV storages; RAM and SSD
    table modes.
  - **Exit:**
    - every op oracle passes
    - per-block FP64 and Transformers-module checks on RadixArk's weights pass
    - default route against lossless route within bounds
    - reproducible invariance (chunk widths, lanes, resume; resumed-equals-cold for each prompt arithmetic) passes
    - the per-class activation decision of §9.4, from the A16 / int8 A8 / two-term FP4 / W4A4 bench at decode,
      verify and prefill widths and the KLD gate, reported per class
    - battery rows B1, B2 and B4 measured on both artifacts
- **P2, features; rough 6-9 days [E].**
  - **Speculation.** MTP and DFlash2 (taps per Q2) with calibrated lengths, n-gram copies, proposal head and screens.
  - **Serving features.** `--max-context auto`, prefix cache, constraints, tools, thinking and APIs.
  - **Rest of parity.** Vision, static and dynamic ablation (engine and `tools/ablate` support, §15A), launcher.
  - **Exit:** every §16 row except 11 and 23 passes its test; B3, B5 and B6 measured; the §12.1 auto configuration
    measured and registered.
- **P3, quality and second wave; rough 5-8 days [E].**
  - **Gates.** §14.5; fast-path qualification (§14.4).
  - **Imports and formats.** GGUF imports, the `bf16_p12` table, trees.
  - **Ablation sidecar.** A fitted refusal-cut sidecar with a gate (§15A).
  - **Amalgam experiment** (§6.1), only if the exact-artifact KLD column shows quality left to buy. It needs the Qwen
    FP8 checkpoint download.
  - **Docs.** Model guide, performance page, quality page, README and `docs/cli.md` recommended settings.
  - **Publication** to Hugging Face only when the owner approves (O7).
  - **Exit:** the battery reported in full with its failures.
- **Later (owner, 2026-12-04).** LoRA (§16 row 23).
- **P4, speed ladder.** R4 persistent decode kernel experiment; R2 and R3 recipes if O2 allows.

## 18. Downloads (all approved by the owner, 2026-12-04; started 03:13 GMT)

**Status at 03:40 GMT.**

- **Done, exit 0:** every item; the run ended at 03:39:58.
- **llama.cpp:** its archives extracted. `llama-server.exe`, `llama-perplexity.exe`, `ggml-cuda.dll` and
  `cudart64_13.dll` are present (809 MB). Whether CUDA 13.5 runs on the installed driver is untested.
- **Y: files** are full size: Q6_K 51,009,596,832 B and Q8_0 59,402,710,432 B.
- **Not yet listed or approved:** Qwen/Qwen4-35B-A3B-FP8 (60.2 GB), needed only for the P3 amalgam experiment.

Script `.local/qwen4-35b-downloads/run.ps1`, log `download.log` beside it. Items run in order. Each lands in its own
new folder, and the script skips any item that would leave less than 10 GB free on its drive.

| Item | Size | Destination | Phase | Purpose |
|---|---:|---|---|---|
| RadixArk/Qwen4-35B-A3B-Dflash2 | 0.79 GB | `D:\Infernix-staging\qwen4-35b\RadixArk-Qwen4-35B-A3B-Dflash2` | P0 | companion (done 03:13, exit 0) |
| RadixArk/Qwen4-35B-A3B-NVFP4 | 46.92 GB | `D:\Infernix-staging\qwen4-35b\RadixArk-Qwen4-35B-A3B-NVFP4` | P0 | source of both RadixArk artifacts and the FP8 volume |
| llama.cpp b12973 (ggml-org release, CUDA 13.5 x64 + cudart) | 0.66 GB (executable) | `E:\llama-b12973-bin-win-cuda-13.5-x64` | P0 | reference and comparator; CUDA 13.5 against the installed driver is unconfirmed (the 12.4 build is the fallback) |
| ggml-org Q4_K_M GGUF + `mtp-…-Q4_K_M` sidecar | 36.01 + 1.29 GB | `C:\Infernix-staging\qwen4-35b\ggml-org-GGUF` | P0/P3 | llama.cpp KLD and speed (with MTP); bit-exact import |
| ggml-org BF16 GGUF | 111.09 GB | `D:\Infernix-staging\qwen4-35b\ggml-org-GGUF` | P0 | BF16 reference logits (fast NVMe for the mmap'd experts) |
| Qwen/Qwen4-35B-A3B shards 1-11 (n-gram table) + config + index | 42.06 GB | `C:\Infernix-staging\qwen4-35b\Qwen-Qwen4-35B-A3B-bf16-ngram` | P3 | `bf16_p12` table |
| ggml-org Q6_K and Q8_0 GGUFs | 51.01 / 59.40 GB | `Y:\qwen4-35b\ggml-org-GGUF` (Y: is a network share, `\\192.168.1.222\SSDStore`) | P3 | llama.cpp KLD columns |

- **Outputs.** The FP8 volume (20.48 GB) goes on G: (Optane, 84 GB free), which serves the SSD mode best. The
  converted artifacts (~22 + ~23 GB) go on D:.
- **Build tree.** The worktree build tree (26-62 GiB) goes on E: or C:, whichever has room when P1 starts. Peers' build
  trees and worktrees share both drives, and the E: share is kept well below its free space.
- **Space.** D: ends near 16 GB free after the BF16 GGUF and the artifacts. Deleting the GGUF after the reference
  logits are stored is the owner's call.

## 19. Owner decisions

All decided 2026-12-04.

| # | Decision | Owner's answer |
|---|---|---|
| O1 | Plain short-context decode (B1) is predicted to fail against 414 tok/s at like-for-like precision | accepted: speed may be slightly slower because of the model's differences; the battery is still reported in full |
| O2 | Primary artifact precision | Dense8 is the primary implementation; a bit-exact artifact is built at the same time |
| O3 | Activation defaults | A4 only if the model was trained in 4-bit or A4 is clearly the proper inference approach (not the case). 8-bit only where it is appreciably faster than 16-bit, otherwise 16-bit. Dense layers 8-bit only if Qwen's FP8 release does (it keeps them BF16, so 16-bit). Qwen's FP8 format or an FP8 amalgam where faster or better and not quantization-trained against. Opt-ins for the other precisions. Applied per route class in §9.4 |
| O4 | FP4 round trip of K and V | not adopted: keep reference-implementation quality, as llama.cpp does |
| O5 | Downloads | all approved (running, §18) |
| O6 | LoRA | later |
| O7 | Publishing to Hugging Face | only when everything is ready and tested and the speeds are the best in the world for the quality |

## 20. Risks

- **Speed.** B1 fails as predicted. The fused mixer may not reach ≤ 4 µs. Group-8 decode may be latency-bound below
  prediction. Mitigation: op benches before integration (L27) and the §8.2 ladder.
- **Semantics.** Q2's tap offset could cost DFlash2's acceptance; it is settled in P0. RadixArk's drafter may expect
  SGLang's FP4-rounded K/V features (Q1), which Infernix does not reproduce.
- **A8 speed.** A8 may measure slower than A16 at decode (L24's dense result). It is reported, not hidden.
- **llama.cpp.** Its day-old Qwen4 code may be wrong. The Transformers cross-check catches gross errors.
- **`bf16_p12` table.** It may need a wider tail (more than 4 escapes).
- **VRAM.** With vision and both drafters on 32 GB, the planner refuses a configuration that does not fit, rather
  than failing at run time.
- **SSD mode.** Decode slowdown from compulsory row reads is real. It is disclosed and RAM mode is recommended.

## 21. Rejected alternatives

| Alternative | Why rejected |
|---|---|
| Run the 35B on the unchanged offloaded mode with every expert cached | the cache cannot hold every expert (`max_frames = layers × experts − 1`) and its per-round residency bookkeeping would run every round (B2 §2) |
| A separate resident Program (the plan until 2026-12-04) | duplicates ~5,500-6,500 lines of generic Program logic; an explicit resident mode inside the existing Program changes ~450 (§5.1) |
| `sparse_moe` (Qwen3.6's resident MoE) for the experts | reads only row-split Q4/Q5/Q6/Q8 banks: RadixArk's NVFP4 bits would be requantized; only an `AddResidual` epilogue (no HC injection) |
| A new model family for the 35B | duplicates mathematics, binding and frontend that `qwen4` already owns |
| A composed HC route as the first implementation | 3+ kernels a mixer × 81: the largest single speed loss; R7 forbids slow first versions |
| Gather-to-scratch QSA decode (SGLang SM120) | an extra pass over the selected KV every layer |
| A VRAM-resident n-gram table | 20.5 GB does not fit beside ~21 GB of weights |
| A persistent decode megakernel as the first implementation | L17: Infernix's prototype lost in the model; it comes after the per-kernel route, measured |
| Taking the 4-stream residual as the DFlash2 tap (E2's reading) | the drafter's `fc.weight` is [2,048, 10,240]: five 2,048-wide taps |

**Speed experiments rejected during the 2026-12-04..07 campaign.** Recorded from the campaign log
(`.local/qwen4-35b/OPT_PLAN.md`), RTX 5090. Read this list before proposing a variant.

| Experiment | Result |
|---|---|
| q8-dual-int8: group scale applied by an IMAD exponent add on the integer pipe | rejected twice: T1 (12-05) +0.7-1.6 % slower; EX1 on the TMA ring (12-06) slower at every shape. IMAD shares the FMA-heavy pipe beside the MMAs |
| q8-dual-int8: ping-pong warpgroups turned by named barriers | at [12288,2048] × 4,096: chained limbs 924-930 µs, separate limbs 1,001, against the route's 825-841. `mma.sync` is synchronous, so the turns serialize the MMA phases |
| q8-dual-int8: 8-bit form through the accumulator bias (magic float) on both limbs | slower than I2F on the two-limb form; kept for the 8-bit form only (`b19b3981b`) |
| A 640-thread CTA at `setmaxnreg` 120/24 | deadlocked: the allocation waits for registers the producers never release. There is now a static assert on the budget |
| Q8 GDN input projection schedule variants 2/3 | 21 µs against 19.04 µs (variants 0/1) |
| Expert gate/up as a PDL dependent | +0.4-0.6 % slower |
| BF16 prompt experts on a 64×128 3-stage 2-CTA shape | +19 % slower (1,904 against 1,594 µs) |
| MA1: unordered FP32 atomic routed-expert sum (NInfer's form) against MC1's exact combine fold | net +28-37 µs a layer slower |
| A gather of the routed rows in the wide A4-residual expert kernels | rejected after two designs:<br>- bulk copies: +12-29 % slower (same hashes, 64 small copies a stage)<br>- 16-byte `cp.async` producer copies: still slower |
| A 2:4-sparse third A4 term | rejected after a ptxas probe: the sparse block-scaled MMA takes at most one scale per 32 K, and the NVFP4 weights carry one per 16 |
| Three A4 terms under `--a8-activations` (a8r3) | −6.04 % against two terms |
| Four-over-six scales for the two-term route | would cut the error by 10-16 % (simulated; ceiling 21 %): not worth four encoders and requalification |
| A launch-time FP8 repack of the dense weights under A4 | estimated +5-11 % prefill for ~1.2-1.4 GB of VRAM and 3.7× the weight error; the owner chose the exact levers (`d77afeccb`) |

**Speed experiments rejected during the 2026-12-11/12 campaign** (Dense8, INT8 KV, RTX 5090; kept: the HC one-column
K1a and up collapse, the single-trip HC partial loads, the decode thread on performance cores, the `--a8-activations`
shared-expert fork and the QSA decode attention's 256-thread launch, §9.2).

| Experiment | Result |
|---|---|
| `bf16_p12` for the BF16 QSA parent [9,856, 2,048] (a P12 route on the BF16 route's tiles, so the BF16 route's bits at every width) | correct (the bits checked at 1-300 columns), but faster only at 1-4 columns (1.11-1.18×, 25.7 → 23.1 µs at one); level at 5-7, slower at 8 (35.4 / 29.8 against 27.2 µs) and on every packed TMA tile past 8 columns: 50-54 against 29-31 µs at 9-128 on the BF16 route's 128 × 64 tile (34-44 µs on the best other tile at 32-128), 1.15× at 512-8,192 (`bf16_p12_sweep --shape 9856x2048`, 2026-12-12). Estimated +0.9 % plain decode, about zero drafted, −0.7 % long-prompt TTFT and slower multi-lane decode; not registered. The prompt route must keep one K order (resumed = cold), so the faster stream kernels cannot serve 9-64 columns |
| HC decode fold (the down kernel's pending mix applied in K1a, D1) | plain +2.7 % against +3.2 % without it, drafted −1 to −4.6 % (each K1a CTA recomputes the pending rows) |
| HC K1a with 4 warps of 2 rows (V1) | 8-17 % slower than 8 warps of 1 at two or more columns, without spills (the 2026-10-16 v4 note's slowdown recurs) |
| Gated RMSNorm before the output projection: 128-thread blocks, or its weights read before the PDL wait | plain decode kernel time flat (2,912.0 / 2,914.0 / 2,914.5 µs a token): its own time fell 114 → 89 µs, which the next projection's wait absorbed |
| QSA decode attention, two 512-thread CTAs an SM at 8 heads a KV head | the 64-register cap spills (33 stores, 46 loads on INT8); the 256-thread launch replaced it |
| Hyper-connection mixers on tensor cores | not issue-bound: at verify widths the v4 kernels run 7 µs at FMA 8-9 %, SM 11 %, memory 16 %, stalled on long scoreboard (ncu) |
| Router-chain fusion, L2 weight self-prefetch | tried on Flash-Next (its design §19.3.33, §19.3.20c); a PDL boundary ends 0.6-0.9 µs after its producer |
| QSA decode and verification attention on tensor cores (§9.2's M64N8 mapping) | not built. The SIMT kernel is latency-bound, not issue-bound (ncu: 12.7 µs at one column, 66 CTAs, SM 19 %, occupancy 33 %; 23.2 µs at four, 1.55 waves). The 256-thread launch took the occupancy instead; the estimated remaining gain was ≤ ~1.5 %, drafted at long contexts only |
| GDN gated RMSNorm folded into the output projection's operand load | not built: the norm's own time is absorbed by the projection's wait (the row above), leaving ≤ ~1 % from one fewer boundary |
| The router's narrow calls split by column (one or two columns a CTA, the same sums a column) | the op won (1.4-1.6× at 2-8 columns on [257, 2,048], the same bits), but DFlash2 decode moved −0.17 to +0.03 % (2026-12-12): the MoE layer is at its DRAM floor from the router's start, so an earlier expert gate/up start (−1 to −1.7 µs) did not move the layer's end, and the dispatch lost its co-residency beside the router's CTAs. Router + dispatch fusion, aimed at the same earlier start, was dropped on the same evidence |
| The GDN verification recurrence as masked 16-column chunk products (a `gdn-verify-chunked` fast path; bit-changing, so never on the reproducible route) | built and measured on the Dense8 artifact, DFlash2 7, 128-token prompts (2026-12-17). The first version was slower than `record_conv` (47.1 ms / 7,650 calls against 37.4 ms / 4,770, about +57 % a round). Its best variant (conv fused, two columns a lane) ran 7.33 µs a layer-round against `record_conv`'s 7.82 (−6.3 %, an op bench removed with it), but a round took the same time end to end (159 against 128 rounds for the same 256 tokens, tok/s ratio 1.2425 = 159/128: per round 0.9998). Its +24 % decode was the changed token stream's acceptance, not speed; not kept |

## 22. Qwen4-27B: deferred

All 27B work waits until the model is released (owner, 2026-12-04). What carries over then:

- the shared `qwen4` model code
- the resident Program (a dense-FFN stage in place of the MoE)
- every Op templated on H in §9 (re-instantiated at the 27B's widths)
- the frontend
- the quality harness

The 27B-specific findings stay in reports B and C (NInfer's 27B op preparations, the HC norm limit of 4,096 that a
5,120-wide model must lift). Nothing is built for it now.

## 23. Sources

- **Primary (2026-12-03/04).**
  - **Qwen.** `Qwen/Qwen4-35B-A3B` (config, generation config, index, README, tokenizer README,
    `encoding_qwen4.py`, `qwen4_detector.py`).
  - **RadixArk.** `RadixArk/Qwen4-35B-A3B-NVFP4` (README, `hf_quant_config.json`, index, tensor headers read by
    range request) and `RadixArk/Qwen4-35B-A3B-Dflash2` (config, tensor header).
  - **Upstream code.** Transformers PR 51678 (`qwen4`, `qwen4_moe`); llama.cpp PR 33626 (merged 2026-12-03) and the
    ggml-org and Unsloth GGUF cards; SGLang main @ 41b48d9d3 and PR 55182 plus the cookbook; TokenSpeed PRs
    4147/4148/3904/3957; vLLM PRs 71659/71737; Basalt PR 1242.
- **Infernix.**
  - **Design docs.** `docs/maintainer/qwen3_8-flash-next-design.md` (§12 n-gram volume and RAM residency, §16.5
    precision boundaries); `docs/maintainer/inkling2_mini-design.md` (§3.2 lessons); `engine-architecture.md`.
  - **Measurements.** `docs/ablate.md` (Qwen3.6-35B 414.01 tok/s) and `docs/performance/qwen3.6-35b-a3b.md`.
  - **Code.** `tools/convert/official_recipes.py`, `src/models/qwen4/*`, `src/ops/kv_cache/nvfp4_group16_codec.cuh`.
- **Research reports.** A, B, B2, C, D, E, E2, F, G in this folder, and the planning arithmetic in the session
  scratchpad (`budget35.py`, `perfmodel35.py`).
