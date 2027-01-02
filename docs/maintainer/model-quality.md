# Model-Level Numerical Quality

Op qualification ([Op development](op-development.md#6-qualification)) proves each kernel against a
naive FP32/FP64 oracle. This reference covers the step after it: whether a whole model, run
through the public Engine, still produces the same output distribution, how to measure that
without being misled by noise, and the results recorded so far. It applies to every change that
alters arithmetic at model scale: kernels, fusions, routes, quantization and chunking.

## 1. Rounding noise at model scale

On artifacts with 4-bit (NVFP4) activations, a change that only reorders arithmetic still moves
the output distribution measurably. A 1-ulp difference near an E2M1 rounding boundary flips a
whole FP4 step, and 64 layers compound it. The prefill chunk size is the cleanest example: it
changes only the order of operations (the GDN state is FP32, the convolution history keeps the
BF16 projections one pass uses, and activation divisors are static), yet:

| Official Qwen3.8-27B NVFP4 artifact, 409,687-token corpus, 14,336-token windows | Against one pass per window |
|---|---|
| Chunks of 256, 1024, 4096 or 7168 tokens (INT8 KV; 256 and 1024 also BF16 KV) | KL divergence 0.025-0.033, top-1 agreement about 0.960, perplexity -0.6 % to +0.8 % with no trend in the chunk size |
| BF16 KV against INT8 KV, both one pass | KL 0.026 (the same size) |
| Q6 artifact (16-bit activations), 256-token chunks | KL 0.0021, top-1 agreement 0.991 (15 times smaller) |

Two NVFP4 runs differ from each other more (KL about 0.026) than either differs from the same
weights run with 16-bit activations at the 4-bit sites (KL about 0.020): each run scatters around the 16-bit answer,
and the chunk size only picks the scatter. So:

- A perplexity difference under about 1 % between two NVFP4 builds or settings is noise unless it
  holds at several chunk sizes. Compare means over at least five or six chunk sizes, paired by
  chunk size, and report the spread.
- Prefer KL divergence to a fixed reference over perplexity: it measures the distance from the
  intended distribution, not whether noise happened to favour the corpus.
- The best reference for a given weight set is the same artifact on the lossless route
  (`EngineOptions::lossless`: every operation of the model correctly rounded;
  [definition](lossless-route.md)), scored in one pass with BF16 KV.
- Exact outputs (for example BF16 KV prefill, where no Infernix kernel differs from NInfer) must
  still match exactly; noise tolerance applies only to paths whose arithmetic changed.

## 2. Tools

| Tool | Measures |
|---|---|
| `infernix-perplexity --prefill-chunk N` | perplexity at a chosen prefill pass size ([guide](../perplexity.md)) |
| `infernix-perplexity --lossless --save-top-tokens FILE` | a reference distribution over a perplexity corpus |
| `infernix-perplexity --kl-reference FILE` | KL divergence and top-1 agreement against a saved reference |
| `infernix_decode_quality_gen` / `infernix_decode_quality_judge` | end-to-end greedy decode through the production speculative path, judged token by token against a reference ([benchmarks](../../bench/README.md#decode-quality)) |
| `infernix-certify` | references, noise twins, teacher-forced prefill and decode arms, and reference-conformance captures. A position's top-1 agrees in every arm when the evaluated top token is the reference's or the reference's ties it at the top (exact ties, common with `--logits-dtype bf16`, are matches; since 2026-11-26 the prefill arm, which had compared ids, counts them as the decode arm does) |
| `tools/quality/iqs.py`, `certify.py`, `iqs_e2e.py`, `shadow/` | decisions over stored runs, the certification run, its end-to-end checks and its reference conformance |
| `infernix-certify reference --format llama-kld`, `prefill`/`decode --llama-base`, `llama-compare`, `llama-rows` | the exact reference as llama.cpp's `_logits_` base file, which `llama-perplexity --kl-divergence` scores llama.cpp against, and arms scored against it with llama.cpp's definitions and summary (`apps/certify/llama_kld.h`): Infernix on the prompt path (each chunk in one pass) and the decode path (the first half prefilled, the rest forced through decode steps in one request), another engine's logits rows |
| `tools/quality/llama_kld.py` | those arms' published statistics (perplexity, mean KLD, KLD 99.9 %, top-1 agreement) with chunk-bootstrap intervals, paired differences (mean KLD and KLD 99.9 % only between arms of one KL definition, full or observed tokens plus one bucket), and llama-perplexity's printout read line by line (an inf or nan is never the same) |
| `tools/quality/engine_compare.py` | one weight set's comparison as an ordered, resumable run: the reference, noise twins, Infernix with fast paths off, its defaults, each fast path alone, other engines; and its report |

A reference's parts must describe one reference: each records its identity (the artifact's files, the entry and every
continuation file its directory declares, by name, size and modification time, the route, KV and logits types, the noise seed, units and scale, the activation option and the
prefill signature) in its metadata (`PART.json`, which every reader of a reference needs), and parts that disagree
are refused. Parts written before 2026-12-14 record no identity and are checked on the settings they do record, the
artifact's file name among them (`verify` says the provenance is incomplete; a noisy one needs its `--noise-units`
and `--noise-scale` named). `verify` refuses a window outside the corpus set and a run that compares
none. A reference row whose log-probabilities exceed 0, or whose top probabilities sum above 1, by more than FP32
rounding (10^-3) is refused, as is such a pair in a divergence, and so is a row whose unlisted target's probability
brings the sum above that. The llama.cpp arms refuse a row holding NaN or +inf (a
finite logit `--round-logits bf16` carried past BF16's largest) and one whose logits share an offset so large that
llama.cpp's FP32 arithmetic loses its normalization (more than 10^-3 nats, possible only where the largest logit is
32,768 or more in magnitude), naming the row.

For Mistral 5 Nano, `infernix-certify reference` uses exact weights and BF16 KV on
the lossless route. With `--design`, it defaults to `mixed8` weights,
FP8-blocked KV and MXFP8 expert inputs. Use `--design --weights dense8`
to measure the set with every large matrix in Q8. `--reference-experts bf16` selects the
expert arithmetic used by the patched upstream run on this machine.
`--kv-dtype bf16` selects the uncompressed control. The effective weight set
and reference expert arithmetic are recorded in the reference identity and
load report. `verify` restores these settings from the reference. Different
weight or arithmetic selections cannot be joined as parts of a single
reference. Keep the reference metadata with every arm. When pooling
separately run Nano arms, `iqs.py` checks their reference identities
in addition to the evaluated configuration. A prefill or decode arm can choose its own `--weights` and KV
storage. Exact prefill comparisons use `--lossless`, plus `--design` when
measuring the design reference. A Nano noise floor requires the full
seeded prefill twin of the arm's unperturbed reference. Keep the same
reference identity, weights, expert arithmetic, KV, logits and prefill
signature on the twin. The evaluated route can differ from that reference.
Thinned and per-unit runs diagnose sources of drift and cannot set budgets.

For the Nano IQS plan use a `mistral5` entry in `LOCAL.json` with
`path` set to the text and MTP artifact. The `--only` keys
`mistral5`, `mistral5-exact` and `mistral5-q8` select the mixed8,
exact and dense8 weights. They share the original lossless
capture and replay. Mixed8 and dense8 use separate BF16 KV design
references with MXFP8 expert inputs. The mixed8 configuration also
measures the blocked codec against that same design on BF16 KV, then
judges native blocked and INT8 runs against blocked serving arithmetic
and its full twin. This INT8 comparison includes the change of codec.
The planner has no exact INT8 Nano reference.

`python -m tools.quality.certify plan --artifacts LOCAL.json --build
BUILD --store STORE --out RUN --only mistral5 --mode release
--reference-windows 8` divides each main reference and twin into
eight-window invocations. Every invocation has its own range in the
filename. The smaller parts cover the same documents and keep the
same scored mask. This option does not bound whole candidate arms
or acquire a GPU reservation. A plan alone cannot qualify the model.
The independent whole-capture G1 comparison is required.

For every family, the certificate is of one build and one set of
artifact files. A step that runs again starts without its earlier
results. A result in the run that another build, artifact or command
made, or that a failed step left, is listed as unusable, and the
certificate fails until `run` has made it again. Build files count by
size and time, so make the certificate before the build tree is
rebuilt. The G1 capture is made by the run's build in
`RUN/conformance`, and the shadow's result counts only for that
capture. The store's references record the artifact files they were
made from. An artifact converted again under the same path is refused
with the stored items named. Move those folders away or use another
`--store`. A functional suite fails when a selected test skips,
unless the plan expects that skip for the artifact. The check's
detail names the tests that did not run.

Nano decode arms with `--spec mtp` use the Engine's automatic head
selection. Specify `--lm-head-draft` for a stored shortlist or
`--no-lm-head-draft` for the full-head control. Check
`effective_draft_head`, `draft_head_screen` and the speculative counters.
An observed singleton constraint verifies real proposals against the
known next token and records the original distribution for the committed
prefix. Other masks can still force ordinary decode. A trace with no
speculative rounds cannot qualify verification. Acceptance on a fixed
history does not measure the acceptance rate in free generation.

For a KV design disclosure, `fp8-blocked` uses the same 8-bit ceilings
as `fp8`. Isolate KV changes by keeping the weight set and activation
arithmetic fixed across the two sides of that comparison.

Nano renders IQS chat windows with its native encoder. The corpus's
thinking-off requests use low effort because the checkpoint has no
off mode. For histories without call IDs, the evaluator assigns
non-rendered IDs in call and result order. The surplus tool messages
in IQS-1 `tools-5` have no corresponding calls. For Nano the evaluator
ends the input at the preceding assistant and requires that this
prefix already covers all 4,096 requested positions. It never pads
the window. Pair references by their rendered token fingerprints.

Perplexity scoring runs prefill only; decode kernels, speculative verification and n-gram drafting
need the decode tools. The generator uses only Engine API that NInfer also has, so the
same source builds in an NInfer checkout for a like-for-like comparison.

## 3. Recorded results

Measured on 2026-10-05 on an RTX 5090 (CUDA 13.4, Windows), Gold-Star-Infer at `f40fca5f` against
NInfer `68c54356` plus the Windows port (with only a `--prefill-chunk` option added to its
perplexity tool), official Qwen3.8-27B NVFP4 artifact unless stated. The reference in these runs
lifted only the 4-bit (MLP) sites to 16-bit activations; sites that run 8-bit activations (FP8
projections) kept them. `a16_activations` (16-bit activations at every site; replaced on 2026-10-20
by the precise reference route and on 2026-10-21 by the lossless route) lifted those too, so it
was a stricter reference: the KL figures in sections 1, 3.1 and 3.4 are against the narrower one, and
the decode comparison (3.3) was repeated with `a16_activations`.

### 3.1 Where the activation error comes from

Only the MLP runs 4-bit activations on these artifacts. Each group alone at 16-bit activations,
KL to the reference at one pass / 4096-token chunks, with uncached prefill time for the corpus:

| 16-bit activations at | KL | Top-1 agreement | Prefill time |
|---|---|---|---|
| none (production) | 0.0200 / 0.0231 | 0.966 | 1.0x |
| attention, GDN, output projections (no 4-bit sites) | unchanged (bit-identical) | | 1.0x |
| MLP gate and up | 0.0146 / 0.0134 | 0.974 | 2.6x |
| MLP down | 0.0169 / 0.0184 | 0.969 | 1.4x |
| every 4-bit site (the reference here) | 0 | 1 | 3.0x |

`a16_activations` also lifted the 8-bit sites, so it was at least as slow as the last row.

### 3.2 Infernix against NInfer, prefill

Perplexity at six chunk sizes (512, 1024, 2048, 3584, 7168 and one 14,336-token pass), paired by
chunk size:

| KV | Infernix mean | NInfer mean | Infernix - NInfer | By chunk size |
|---|---|---|---|---|
| BF16 | 2.33446 | 2.33446 | 0 | identical at all six |
| INT8 | 2.32850 | 2.33129 | -0.12 % | Infernix lower at 5 of 6; t = -1.4, not significant |
| NVFP4 | 2.33694 | 2.33643 | +0.02 % | Infernix lower at 3 of 6; spread 0.54 %; worst +0.89 % at 1024 |

Infernix changes no arithmetic shared by every KV format, and its INT8 and NVFP4 prompt-attention
kernels are as accurate as NInfer's within this resolution.

### 3.3 Infernix against NInfer, decode

32 corpus segments of 1,536 tokens, 384 greedy tokens each (12,288 tokens per build), DFlash2 with
7 drafts and the proposal head, INT8 KV, judged on each build's own prefixes. The same generated
tokens were judged twice: by the study's reference (4-bit sites at 16 bits) and by the committed
`infernix_decode_quality_judge` (`a16_activations`, every site at 16 bits):

| Build | Agreement, 4-bit sites lifted | Regret | Agreement, `a16_activations` | Regret |
|---|---|---|---|---|
| NInfer | 0.9736 | 0.0080 | 0.9743 | 0.0073 |
| Infernix | 0.9736 | 0.0086 | 0.9762 | 0.0072 |
| Infernix with n-gram drafting (15 drafts, min match 12) | 0.9729 | 0.0087 | 0.9764 | 0.0071 |

Greedy decode chooses the reference's top token at least as often as NInfer's under both
references; the differences are a few tenths of a percent and change order between them, so they
are within noise. Builds share their first
54-68 generated tokens on average before rounding noise makes them diverge; Infernix with and
without n-gram drafting shares 267 of 384.

### 3.4 Rejected: adaptive (4 or 6) activation block scaling

Each 16-value activation block chooses the scale that maps its largest magnitude to 6 or to 4,
whichever reconstructs the block with less squared error. On the official artifact, over seven
chunk sizes, KL to the reference fell 4.3 % (not significant) and top-1 agreement rose 0.10
points at all seven, with perplexity unchanged. On the production NVIDIA artifact KL rose 12 %
(0.0191 to 0.0214) and perplexity 0.6 %. With `infernix_bench` (3 alternating passes, INT8 KV,
DFlash2), prefill was 0.4-0.75 % slower at 16K, 64K and 2K prompts in every pass and decode about
0.4 % slower per round. Not adopted: `quantize_nvfp4_k16` keeps the single amax-to-6 scale.

Also rejected for the same trade-off: 16-bit MLP activations in prefill (table 3.1). An 8-bit
activation path would need FP4 x FP8 block-scaled MMA, which takes UE8M0 scales per 32 values,
not NVFP4's E4M3 scales per 16.

### 3.5 Rejected: truncated QSA index planes

QSA selects the blocks a query attends to by scoring every complete 4-token block against its pooled
index key, one 128-wide BF16 key per block per QSA layer (256 B per block, 13 planes per lane, 832 B
per token; [the design record](qwen3_8-flash-next-design.md#96-long-context-qsa-kv-host-tier) owns the
plane's geometry). A coarser plane would read fewer bytes and return frames to the expert cache if the
key's low-order bits carried little ranking information. The idea comes from Fathom (arXiv
2609.17652), which stores a uniform 4-bit key channel-major as bit planes and picks a per-query read
depth by water-filling; its 1.67x is for an index in pinned **host** memory, and its own
device-resident control is no faster. This engine's pooled plane is device memory in every page
space, so only the byte and agreement questions remain. Fedor Suchkov evaluated them on the
`kido5217/Infernix` fork ([issue #5](https://github.com/kido5217/Infernix/issues/5), map
[#36](https://github.com/kido5217/Infernix/issues/36)) against the pre-registered bar of
[#39](https://github.com/kido5217/Infernix/issues/39) — selected-set agreement with the full-BF16
top-512 selection, per layer per step, must reach a cross-layer mean of 0.95, with no layer below
0.90 and a best-to-worst layer spread of at most 0.10 — on keys, selections and FP32 scores captured
from the engine at 16K and 140K contexts on an RTX 5090 (140K is the bar's >= 128K point;
[#40](https://github.com/kido5217/Infernix/issues/40); prototype and raw per-layer output on that
fork's unmerged branch `proto/qsa-index-truncation`,
[#41](https://github.com/kido5217/Infernix/issues/41)):

| store per block | bytes | vs BF16 | mean agreement, >= 128K | worst layer |
|---|---|---|---|---|
| BF16 leading 12 bits | 192 | 1.33x | 0.9618 | 0.9485 |
| BF16 leading 10 bits | 160 | 1.6x | 0.8575 | |
| BF16 leading 8 bits | 128 | 2.0x | 0.5203 | |
| uniform 4-bit code (3 planes) | 64 | 4.0x | 0.8421 | |
| uniform 4-bit code (4 planes) | 80 | 3.2x | **0.9213** | **0.8951** |
| uniform 4-bit code (2 planes) | 48 | 5.3x | 0.6997 | |
| uniform 4-bit code (1 plane) | 32 | 8.0x | 0.4491 | |

Not adopted. The 4-bit store is the arm the bar gated, and it fails both agreement conditions; the
only *byte-saving* arm that meets the three numeric conditions is the 12-bit BF16 cut, which saves
1.33x — about 0.9 % of the expert cache at 256K with four lanes, and far less at shorter contexts —
while requiring the pooled plane's layout to change and every reader (the pooling writer, the
Program's plane allocation, selection, attention and prompt) to unpack it. At 16K the 4-bit store
does clear the bar (0.9536 mean, worst layer 0.9209); the failure is at long context, where the
saving would matter. Fathom prices bit extraction at one to two integer operations per bit read, four times the per-bit cost of a
nibble scan, and this engine's own scan curve (2x time over 16x bytes from 8K to 128K) is the
signature of a latency-dominated scan rather than a bandwidth-bound one — so a smaller plane's byte
saving is plausible as a time saving but unevidenced, and it was not required to be.

The water-filling read depth that motivated the per-query budget degenerates on this index: the
budget the bar hands it is the depth rule's own maximum, so the constraint never binds and depth 4
lands on every channel. That is a measured property of the rule on these keys, not an implementation
shortcut.

Support would require a representation that reaches 0.95 agreement at a materially larger byte
saving (at least 3x), or index-plane pressure the deployed contexts do not have: the plane is 208 MiB
per lane at 256K and 832 MiB at 1M, against an expert pool of roughly 8,300 frames ([the design
record](qwen3_8-flash-next-design.md) §4.2). The bar's numbers come from a CPU-only prototype over
captures from the fork's engine revision `51601ea2` (2026-10-13, a descendant of this repository's
`7a876856`), not from the GPU measurement the rest of this section describes; scan time was not
measured and was deliberately non-gating.

## 4. Qwen3.8-Flash-Next: NVFP4 artifact against the Unsloth UD-Q4_K_XL GGUF

This compares Infernix's Flash-Next artifact, which imports NVIDIA's NVFP4 checkpoint
(`nvidia/Qwen3.8-Flash-Next-NVFP4`) bit-exactly
([design §6.1](qwen3_8-flash-next-design.md#61-recipes-qwen3_8_flash_next_nvfp4-a-and-qwen3_8_flash_next_nvfp4_dense8-b)),
with `unsloth/Qwen3.8-Flash-Next-GGUF` `UD-Q4_K_XL`. That GGUF is the file the Strata engine runs
on this machine. The quality figures were measured. The speed figures are **estimates, not
measurements**: no UD-Q4_K_XL support exists in Infernix.

### 4.1 Measured quality

Teacher-forced on identical token ids
([design §16.5](qwen3_8-flash-next-design.md#165-precision-boundaries-and-measured-quality-2026-10-04-rtx-5090)),
recorded 2026-10-07. Infernix ran recipe B (`c2e3735ba`) with INT8 KV; Strata 0.1.40 ran UD-Q4_K_XL
with INT8 KV. The texts were 2,557 positions of code, a document and a chat transcript, all ≤ 1,024
tokens.

| | Perplexity (Infernix / Strata) | ΔNLL (Infernix − Strata) | Top-1 agreement | KL(Strata ‖ Infernix) mean / p99 |
|---|---:|---:|---:|---:|
| Code | 1.9050 / 1.8994 | +0.003 ± 0.013 | 95.7 % | 0.023 / 0.30 |
| Document | 9.7812 / 9.7209 | +0.006 ± 0.014 | 86.4 % | 0.052 / 0.59 |
| Chat | 3.4774 / 3.8520 | **−0.102 ± 0.023** | 90.7 % | 0.106 / 1.64 |
| All | 4.6635 / 4.8435 | **−0.038 ± 0.011** | | |

Infernix ties Strata on code and the document and is better on chat. Recipe B (8-bit dense) cost
+0.008 ± 0.010 nats against recipe A on an earlier checkpoint with the same BF16 dense weights;
recipe A was not converted from NVIDIA's checkpoint. The figures recorded here before 2026-10-07
(recipe A 4.564 against Strata 0.1.39's 4.864) were measured on `RadixArk/Qwen3.8-Flash-Next-NVFP4`,
whose routed experts carry a different calibration.

**This compares engines as well as weights.** Several of Strata's numerical choices differ from
Infernix's:
- It rounds 195 of the file's Q8_0 tensors to BF16 when it packs them: every hyper-connection
  up/down matrix, `output_hc_*` and the PLE value projection (`--compat-bf16`).
- It keeps an FP32 residual stream. In Infernix that measured +0.030 ± 0.009 nats worse.
- It quantizes expert activations to Q8_1.

How much of the chat gap comes from the weights alone has not been measured.

### 4.2 What the file contains

These facts come from the GGUF headers (4 shards, 111.3 GB).

| Tensor class | GGUF format | Infernix recipe B |
|---|---|---|
| Routed experts | Q4_K gate/up (Q5_K in layer 2); Q5_1 down (Q8_0 in layers 2, 4, 30, 46, 47). 71.73 GiB | NVFP4, 63.3 GiB |
| Bytes per expert | 3,072,000; 3,584,000 in the Q8_0-down layers; 3,993,600 in layer 2. **+13 %** on average | 2,764,800 |
| All dense projections, `lm_head`, embedding | Q8_0: the same codes and FP16 scale per 32 as `q8_g32_fp16`, so the same bytes | `q8_g32_fp16` |
| Router, GDN a/b, HC inject | F32 holding exact BF16 values | BF16 |
| QSA indexer | BF16 | BF16 |
| PLE n-gram table | IQ4_NL, 28.8 GB (90 B per row) | FP8, 51.2 GB |
| MTP layer, vision tower | **absent** | present |

At 4.5 bits per weight, Q4_K is the same size as NVFP4. The dense path has the same bytes in both
artifacts. The differences are the larger down projections, plus the format of the arithmetic.

Average bits per weight of the text decoder (176.944 G weights in each; scales counted, vision and
the MTP drafter excluded since the GGUF files hold neither):

| | Routed experts | Dense and other | PLE n-gram table | All | Without the n-gram table |
|---|---:|---:|---:|---:|---:|
| `nvidia/Qwen3.8-Flash-Next-NVFP4` | 4.50 | 16.00 | 8.00 | 5.83 | 4.95 |
| Infernix recipe B + n-gram volume | 4.50 | 10.34 | 8.19 (4 KiB block padding) | 5.73 | 4.73 |
| Unsloth UD-Q4_K_XL | 5.10 | 8.90 | 4.50 | 5.03 | 5.25 |

### 4.3 Conclusion

- **Quality.** A bit-exact UD-Q4_K_XL artifact in Infernix would likely land near Strata's quality,
  perhaps slightly above it, because Infernix can run every Q8_0 tensor exactly. It would likely
  stay below the NVFP4 artifacts, particularly on chat. This is unmeasured. Before such an
  artifact could be adopted, it would have to pass the same §16.5 comparison.
- **Speed** (estimates, against recipe B on the RTX 5090; nothing measured). Offloading narrows
  the gap. The causes are:
  - 13 % more bytes per expert;
  - about 12 % fewer VRAM frames (roughly 9,400 → 8,300), so more misses, each carrying more
    bytes;
  - expert GEMMs in prefill would run on INT8 tensor cores (half the FP4 rate) instead of
    `mxf4nvf4`.

  | Workload | Estimated slowdown |
  |---|---|
  | Warm decode (dense-path-bound, identical bytes) | ~5-10 % |
  | Cold or first-time decode and MTP verification (miss- and link-bound) | ~10-25 % |
  | Link-bound prefill | ~12-15 % |
  | GPU-bound long-prompt prefill | ~5-15 % |

  Strata's 72-80 tok/s on this file therefore reflects its engine, not the format.
- **Overall.** Such an artifact would probably be both slower and lower quality than recipe B.
  Its value would be a like-for-like comparison with Strata and a smaller n-gram table on disk.
  It is not built.

### 4.4 What support would require

Neither path below is built.

- **Converter.**
  - The existing GGUF source (`tools/convert/sources/gguf.py`) dequantizes to FP32. Using it here
    would quantize the values a second time, so a bit-exact artifact needs an encoded import of
    the raw blocks instead.
  - A `qwen4exp` name map, which must undo llama.cpp's export transforms (for example, `ssm_a`
    stored as −exp(A_log)). It is verified against the NVIDIA checkpoint's unquantized tensors.
  - Q8_0 copies into `q8_g32_fp16` exactly, provided no code is −128.
  - New formats `q4_k`, `q5_k`, `q5_1` and `iq4_nl`, each with an exact decode oracle.
  - An expert record layout for the mixed formats.
  - MTP and vision taken from the NVIDIA checkpoint.
- **Runtime.**
  - A second implementation family in `offloaded_sparse_moe`, which today is fixed to the NVFP4
    record (`kRecordBytes`). It needs:
    - a GPU narrow route;
    - a GPU wide route (INT8 MMA);
    - AVX-VNNI CPU miss kernels;
    - canonical arithmetic (integer A8 block products and a fixed-order epilogue), so placement
      invariance still holds.
  - Frame-pool size classes for the three record sizes.
  - IQ4_NL row decoding in the PLE gather.
  - About 72.4 GiB of pinned RAM instead of 64.5 GiB. About 77 GiB must be free at startup, or
    81 GiB with `infernix-serve`. Alternatively, the SSD expert tier.
  - Rough size of the work: 2-3 weeks, mostly the expert kernels.
- **Native GGUF loading.**
  - Loading this one file in place, as Strata does, is feasible. It is an explicit product change:
    `.ninfer` is the only artifact, and runtime repacking is forbidden. The 2-byte-aligned 34-byte
    Q8_0 blocks would slow the dense kernels unless repacked.
  - The preferred form is a thin `.ninfer`. It would reference the GGUF's byte ranges for the
    experts and the PLE table and embed only the repacked dense weights and the MTP layer. It adds
    about 6 GB on disk instead of about 106 GB. Each expert matrix is a whole number of 4 KiB
    pages, but tensor bases are only 32-byte aligned, so reads need aligned over-reads.
  - Arbitrary GGUFs would need every ggml type on every kernel route, plus each architecture's
    export conventions. That is not recommended.

## 5. Repeating the measurements

```bat
rem the reference, one pass per window
infernix-perplexity model.ninfer --text corpus.txt --context 14336 --stride 7168 --kv-dtype bf16 ^
  --prefill-chunk 14336 --lossless --save-top-tokens ref.top
rem a build or setting under test, at several chunk sizes
infernix-perplexity model.ninfer --text corpus.txt --context 14336 --stride 7168 --kv-dtype int8 ^
  --prefill-chunk 4096 --kl-reference ref.top
```

INT8, NVFP4, FP8 and K8V4 KV round the chunk down to whole 896-token prompt-attention waves, so
use a window that is a multiple of 896 (14,336 is 16 waves) to keep the one-pass reference one
pass. The decode-quality commands are in [the benchmark guide](../../bench/README.md#decode-quality).

## 6. Numerical acceptance policy and fast paths

This section is the policy for every change that alters model output: when a numerically different
route may ship and what it must show. 6.1 defines the routes and how a fast path qualifies; 6.7 and
6.8 record the paths and the exact-route changes with their evidence. The model-level quality
standard a path is certified against is under revision and is not published here.

### 6.0 Classes of precision

How far a form of an activation lies from its 16-bit value, rms over the rms of the values, on 1,500 hidden states of Qwen4-35B-A3B (2026-12-27):

| Form | Error | Class |
|---|---:|---|
| BF16 or FP16, as they are or packed to 12 bits; two 8-bit terms (E4M3) | none | 16-bit |
| three 4-bit terms (NVFP4) | 0.08 %, where BF16's own rounding is 0.11 % | 16-bit |
| one INT8 value, a scale per 32 | 0.73 % | 8-bit |
| two 4-bit terms | 0.85 % | 8-bit |
| one 8-bit term (E4M3) | 2.7 % | 8-bit |
| one 4-bit term | 9.2 % | 4-bit |

- **`--a16-activations` is 16-bit class arithmetic in every call of every model** (the owner, 2026-12-27). No path of the 8-bit class runs beside it, by
  default or by name (`eight_bit_class`, `include/infernix/types/fast_path.h`). The KV cache's format stays a choice of its own (`--kv-dtype`): attention then
  reads 8-bit keys and values with 16-bit arithmetic.
- **A default may compute in the 8-bit class what the checkpoint specifies in 16 bits where that is noticeably faster**, about 4 %, than the fastest 16-bit
  class form, often three 4-bit terms, and judged on the best 8-bit kernel, not on the first. That is mostly so in prompts. Replies are bound by memory
  bandwidth, and BF16 kernels are about as fast there.

Measured for that rule on 2026-12-28 (`infernix_bench`, INT8 KV, one request, RTX 5090, every setting once forwards and once backwards, passes at most 1 % apart), prompts in tok/s:

| Model, what differs | Tokens | 8-bit class | 16-bit class | Gain | Default |
|---|---:|---:|---:|---:|---|
| Qwen3.8-27B NVFP4, attention (`prompt-int8-scores` and `prompt-pv8`) | 16,384 | 13,493 | 12,991 | +3.9 % | 8 bits |
| | 65,536 | 9,787 | 8,934 | +9.6 % | |
| Qwen3.6-35B-A3B, the same | 16,384 | 25,934 | 25,249 | +2.7 % | 8 bits |
| | 65,536 | 20,221 | 18,702 | +8.1 % | |
| Ornith-1.5-122B, the same | 16,384 | 5,211 | 5,189 | +0.4 % | 8 bits |
| | 65,536 | 6,778 | 6,463 | +4.9 % | |
| Ornith-1.5-122B, the experts on two terms against three | 16,384 | 5,213 | 5,200 | +0.3 % | 16 bits |
| Flash-Next FP4-Local, the experts on two terms against three | 16,384 | 8,120 | 8,101 | +0.2 % | 8 bits |
| | 65,536 | 13,198 | 12,457 | +5.9 % | |
| Muse Glimmer 1.5 NVFP4, the attention projections on two terms against three | 8,192 | 15,496 | 14,192 | +9.2 % | 8 bits |
| | 32,768 | 13,514 | 12,507 | +8.1 % | |

Four prompts of 16,384 tokens at once on the 27B: +3.7 %.

### 6.1 The reproducible route and the fast paths

- **The reproducible route** (called the exact route until 2026-10-21; the dated records below keep
  that name) is what runs with `--reproducible` (`EngineOptions::fast_paths`
  false). For a fixed artifact, Engine options (including the prefill chunk and the seed) and
  request, its output is bit-identical from run to run **on a given engine build and GPU** (another
  engine version may give other bits: a fix, a precision change or a speed change may alter them, and
  says so where it lands), and it is
  **request-invariant** on every artifact: concurrency, the other requests, lane assignment,
  prefix-cache contents and resource pressure do not change a request's output. Qwen3.5 decodes and
  verifies every projection under `LinearPolicy::A16ColumnInvariant`: on the problem's dedicated
  column-invariant route, or, where its format and shape register none, on its exact one-column
  route once per column. Such an artifact is unsupported: it decodes very slowly, and startup
  warns `UNSUPPORTED ARTIFACT: decode and verification will run VERY SLOWLY` naming the
  projections. Every official and published 27B/35B artifact has a dedicated route for every
  projection. The MTP drafter and its proposal head run their batched draft calls under the same
  policy: a sampled request accepts or rejects against its drafts, so they must not depend on the
  other rows either. The DFlash and DFlash2 drafters run their context appends on the exact route one
  row per call, and their proposals too where a draft can move a request's text: a sampled row under the
  rejection rule. A greedy row, and one that draws by Gumbel-max (below), only compares its drafts with the
  token the target gives, so since 2026-12-22 such rows draft in one call. The drafters' attention takes the
  context capacity as its envelope rather than the
  round's longest row, whose length would otherwise pick its split route; so where a row drafts alone its drafts
  depend only on that row. (Before 2026-10-21 the round's envelope reached them: a sampled request
  admitted beside a longer one drafted with another split order and diverged within five tokens,
  while greedy requests stayed identical.)
  Qwen3.8-Flash-Next decodes rounds of up to eight rows on routes whose column results do not
  depend on the round's width up to eight columns (dense projections, router, hyper-connections,
  QSA attention, the narrow expert route). Recipe C's exact route diverged from run to run: its FP8
  shared expert's A16 GEMM, refilled by TMA, released shared-memory stages without the async-proxy
  fence, and when a forked expert call's staged pass shared the SMs a refill overwrote stages still
  being read (op-development.md 4.3). Its producer now stages with cp.async and every TMA-fed GEMM
  fences; its forced-decode audit then passes at one, four and eight requests, under MTP and from a
  warm prefix (below), as IQ3_S's and the FP8 import's do at one and eight. Its real tests are still
  to be rerun.
  **Speculation does not change its output** (the owner's decision of 2026-10-21): a greedy request
  accepts a draft exactly when it is the verify column's argmax, which is the decode column's; a
  sampled request draws every token by Gumbel-max (`SamplingConfig::gumbel_max`: the truncated
  support's token maximizing log p + g, with g a Gumbel variate keyed by the seed, the produced
  token's position and the token id, finite since 2026-11-24: the top 24-bit draw had made it infinite, about
  one draw in 800,000 over a 20-entry support), so a verify column returns the token plain decoding draws
  there and a draft is accepted exactly when it equals it. The default route keeps speculative
  rejection sampling (same distribution, other text for a seed). The real test
  `infernix_qwen3_5_speculation_invariance_real_test` checks MTP, DFlash2 and DFlash2 with n-gram
  proposals (or the drafters it is given) against one plain run, greedy and sampled, also with
  presence penalty 1.5 and frequency penalty 0.3 for those three drafters, and that a raw
  one-token prompt verifies drafts too.
  Prompt and decode need not agree with each other. An option
  whose effect depends on load (lossy Host-tier prefix state, whose use depends on eviction) is
  refused with `--reproducible` at startup, never silently overridden. A
  change that alters any exact-route output bit is a *numerics change*: a defect fix, a precision change
  or a speed change (the owner's decision of 2026-10-25). It keeps the route deterministic and
  request-invariant, every Op it changes meets its criterion against its oracle
  ([op development](op-development.md)), and the configuration's prefill and decode arms run once
  on the reproducible route for that change against the stored reference, recorded beside the
  previous build's (a fix or precision change does not raise the point estimates of mean KL or flip rate,
  or the corpus NLL; a speed change records what it costs); the release note declares it and the
  golden reproducible hashes are recorded again (6.8 records each one). The reference runs its own
  kernels on every model, so an exact-route change leaves it unchanged. A faster route that couples
  requests or falls below an Op's criterion is a fast path instead. Prompt
  attention on the exact route runs P×V in FP16 for every
  KV format; until 2026-10-13 NVFP4, K8V4 and VQ2 KV (VQ2 removed 2026-12-21) defaulted to their 8-bit forms, which are now
  the prompt-pv8 fast path. The fast INT8 and NVFP4 prompt kernels, measured when adopted, remain
  part of the exact route.
- **The fast paths** (`infernix::FastPath`) are routes whose arithmetic differs from the exact
  route's. By default (no `--reproducible`) the Engine runs every fast path qualified for the
  loaded **configuration**, the kernels the artifact runs and its KV format. On Qwen3.5 that is the
  attention geometry, the activation class (the narrowest activation precision any text-decoder
  linear permits: 4, 8 or 16 bits), the KV format and whether the text MLP gate/up is groupwise Q4
  (the format q4-w4a8 runs on); on Qwen3.8-Flash-Next it is the dense kernel family of the GDN
  q/k/v/z projection (Q8, BF16, row FP8, NVFP4 or GGUF, every GGUF block format being one family),
  whether the routed experts take 4-bit activations, and the KV format. A configuration names
  kernels, never a checkpoint, so every artifact that runs the same kernels shares its paths. A path runs only
  in the configurations the registry (6.7) lists, so each configuration gets the fast paths that
  meet its own budget and no others; startup logs how many run and whether outputs stay
  request-invariant (`fast paths | on (N) | ...`), `--log-level debug` names them and the
  configuration (`fast paths | <names> | qualified for <configuration>`), and
  `LoadSummary::fast_paths` reports it. A fast path stays deterministic for a fixed configuration
  and keeps every invariant the exact route guarantees: exact token constraints, sampling and
  speculative acceptance; Replay recovery and prefix-cache equivalence; masked-prefix and
  live-length invariance of attention; and whatever invariance an Op contract states. The
  request-coupling paths (6.7) give up request invariance, and only that. Only
  approximate arithmetic changes: reduction order, split schedules, private precision. A fast path
  never changes an exact codec, a stored representation, or the artifact.

A fast path is qualified for a configuration only when all three hold there:

1. **Op qualification.** Its kernels pass their suite's named criterion against the independent
   oracle over the full conformance domain ([Op development](op-development.md#6-qualification)).
   A fast path that changes an Op's arithmetic profile gets its own named criterion with a
   numerical derivation, under the same rules as any other route.
2. **Path fidelity, jointly.** The configuration's arms on the default route, which runs every path
   already qualified there **together with** the candidate (the measurement tools' `--fast-path
   NAME` adds a candidate before it is listed), meet the model-level quality standard against the
   stored reference (`tools/quality/certify.py`), on every KV format of the representative's family
   when the path changes attention or KV arithmetic. Paths that each fit the budget therefore cannot
   add up past it. Every route is judged against the reference alone: the reproducible route is an
   implementation like any other, never a baseline (owner, 2026-10-24).
3. **A resolved speedup** at the scope it claims, measured as any performance change
   ([Op development](op-development.md#7-performance-evidence), `bench/README.md`): alternating
   rounds, the gain ahead in every round. A fast path with no measured gain is removed.

**Approval follows the kernels a path changes** (since 2026-10-18). A configuration is the set of
kernels an artifact runs, never a checkpoint: another training instance, derivative or conversion
that runs the same kernels on the same formats inherits every qualification (the Swift and
Uncensored NVFP4 Dense8 conversions take Dense8's), and the next release certification measures it
with every other artifact. A registration made from a similar configuration's timing needs (a) the
kernels the path changes to run at the same shapes in both, (b) no cost the two would pay
differently (workspace taken from the expert cache or KV pool, more CUDA graphs, host work), (c) a
source gain clear of its run-to-run spread with room to spare, and (d) for a request-coupling path,
the same mechanism of gain (prefill not repeated, MTP kept at two rows, requests admitted under a
short pool). Each 6.7 entry names the configuration whose timing it takes. A kernel's gain at other
shapes does not carry: `gdn-f16-accumulate` gained 0.24 % on the 27B and nothing on Flash-Next.

A path that changes no logit (`sampled-mtp-drafts`: drafts from the head's top tokens, verified by
rejection sampling; `block-verification`: sampled chains with proposal laws accepted by block
verification, Sun et al., arXiv 2403.10444; `univer-trees`: sampled fixed-table trees of top ranks
and residual draws verified by UniVer, arXiv 2605.04543; `gumbel-sampling`: sampled requests drawn by
Gumbel-max, their drafts verified by equality under the same keys) is decided by its distribution test
(`iqs_e2e.py specdist`); it may be registered on every configuration whose drafter it runs on (the table says where each is).

Each of the four prompts has its own before/after counters. For N samples, exposure profile 1
requires at least N drafted tokens and max(4, ceil(N / 4)) accepted tokens per speculative
cohort. The plain arm must have zero of both. These thresholds check coverage. They do not measure statistical power. Sparse or rejection-only cohorts are inconclusive. Invalid or decreasing counters
fail the check. A cached result must supply the same profile and prompt evidence. A pass means
the test detected no significant difference at its stated threshold.

That test notices only large errors at its default of 1,600 samples a prompt (400 until 2026-12-26). In a
simulation of its decision rule on made-up laws (one drafted token after a first one, three wrong acceptance
rules), 1,600 samples found a law 8 % away in total variation distance in 12 to 100 % of runs, by how many of
the prompts test a drafted token and how open their first one is, and one 3 % away in at most 2 %; 400 found
them in 1 to 23 % and at most 1 %. Finding it in 90 % of runs takes, in samples a prompt, for the hardest of
those laws:

| Prompts that test a drafted token | 8 % | 3 % |
|---|---|---|
| all four: first token settled, second open over about ten values | 1,300 | 9,700 |
| all four: first token open over five values, second over ten after each | 2,300 | 16,000 |
| one, first token settled | 2,900 | 19,000 |
| one, first token open | 4,100 | 29,000 |

A prompt whose first token decides the string, or whose strings are all different, tests almost nothing.
The four built-in prompts have the shape of the first row since 27 December 2026: 200 samples each on the
NVFP4 27B gave 27, 76, 43 and 16 different answers behind one settled first token. The ones before them, of
which the results below up to that day are, gave one to three (2, 1, 0 and 1 degrees of freedom, 6.7,
`gumbel-sampling`). On another model, look first: it may settle more. The check sends eight requests a
sample: 3,200 at 400 samples, which with both model loads took about two minutes on the NVFP4 27B on an
RTX 5090 (2026-11-16 and -25). At that rate the default takes at most 8 minutes a configuration and 10,000
samples at most 50. `certify.py plan --specdist-samples N` sets the number.

For Mistral 5, `certify.py` passes `--mistral5` to `iqs_e2e.py`.
Chat requires reasoning. Identity and the four-token distribution check use low effort.
Each category in the latter is the ordered pair of reasoning and answer text, including
empty channels. Long generation retains the model's thinking default. The task check
uses low effort with a thinking budget of 256 for GSM8K and one for MMLU, within
the existing 400 and eight generated tokens respectively. Only answer text is scored.
Both arms receive identical request settings apart from the independent seeds in
the distribution check. A default run with greedy proposals cannot qualify sampled
proposals. Run the candidate on the speculative arm and give both arms the same target sampler.

**A failing path** (owner, 2026-10-20): a certification that fails a registered path removes it from
that configuration; a candidate that fails is not registered there. Either way the next more precise
variant of the path that keeps most of its speed (more residual terms, a narrower width range, the
fast arithmetic only where its gain is measured, a more precise reduction) is implemented, measured
with the same arms and timed. A failed run is never repeated to look for a pass.

### 6.7 Fast-path registry

Each entry records what the fast path changes, where its kernels run, the configurations it is
qualified for, and the evidence that admitted it. The entries up to 2026-10-22 were admitted under
the earlier gates: the excess of the default route over the reproducible route against the
lossless or precise reference (`tools/quality/fast_path_gate.py`, since removed), with the budgets of
2026-10-16 (mean KL 1.5e-3, top-1 disagreement 0.5 points, TV 4e-3). Their records stay as that
evidence. The first certification under the current standard decides every registered path again
against the stored reference; a path stays registered until a certification fails it (6.1). The
configurations are the ones `models/qwen3_5/program/planning/fast_paths.cpp` lists (`kQualified`); a configuration not listed
runs the path's exact counterpart. Qwen3.8-Flash-Next has four of the request-coupling paths
below and its own kernel paths, among them `expert-a4-residual`
(`models/qwen4/program/fast_paths.cpp` lists their configurations). Since 2026-10-18 a
registration follows the kernels (6.1, items 1-4): the entries name the gate and the timing each
configuration takes. A Qwen4 configuration includes the model geometry (its hidden width), since another width
runs other instances of the kernels. Qwen4-35B-A3B (2048; Q8 dense for Dense8, BF16 for the bit-exact artifact,
16-bit expert activations) has the four request-coupling paths (`adaptive-speculation`, `dflash2-pairs`,
`free-cache-resume`, `preemption`), on every KV format, by the owner's decision (2026-12-04) ahead of a gate. One
quality run follows with them all on (postponed by the owner, 2026-12-04; against SGLang on the same checkpoint when it resumes). Timed: two DFlash2 lanes (sampled, Dense8,
INT8 KV) finished 27 % sooner with `dflash2-pairs`. Its own fifth, `dflash2-rows` (DFlash2 rounds of two to eight rows
within 16 columns with resident experts and `--draft-tokens auto`, else of two to four within 8; with the FP8 artifact's offloaded experts up to seven rows, one draft a row
past four, and since 2026-12-06 eight where its 16-column calls keep the fork route), is registered on the same configurations where it measured faster: two, three and four lanes 5-17 %
sooner than without it (Dense8, INT8 KV, sampled and greedy, 2026-12-04); on the FP8 artifact two, three and four
lanes 4.3-17.5 % sooner than without it, five and six 6.0 % and 1.6 % sooner than rounds of at most four rows, seven
rows drafting 0.3-1.3 % sooner than plain, eight lanes level (2026-12-05), and with the exclusive expert layout's
eight-row rounds 6.9 % sooner than plain rounds of eight (2026-12-06); its greedy rounds of five to seven rows do not give plain decoding's tokens (the table's row). A sixth, `mtp-rows` (since 2026-12-08), gives MTP the same rounds of two or more rows within the same caps, on the same configurations: 4-35 % more tok/s at two to six lanes on Dense8, the bit-exact and FP8 artifacts, greedy and sampled (12-15 % at eight on FP8), level at eight resident lanes (the table's row). Its kernel paths are the 35B rows of the table below; every other 35B path runs its
exact counterpart.

**Re-scored under the single budgets (2026-10-16).** Every saved gate run in `profiles/quality`
was decided again by `fast_path_gate.py` with that day's budgets. Every registered configuration
still passes, and no failed candidate passes: the bounded criteria of every registered path stay
within budget (the closest, Flash-Next Dense8's kernel paths with BF16 KV, decode top-1 at 0.92;
27B prompt-pv8 with decode-split64, decode top-1 0.84), and the failed `batched-a4-decode`,
`batched-a8-decode` (spec top-1 at 1.11), `q4-w4a8` and the rejected two-term A8 mixes still fail.
At decode KL and NLL caps of twice the KL budget (3e-3), the 27B request-coupling arms on K8V4
(plain, cache) and VQ2 (plain, cache, spec) failed on those point estimates alone, inside their
standard error, which set the caps at 1e-2. Spec arms were scored against the exact run of
their configuration in plain decode, which the request-invariant exact route makes the same
tokens. The recipe C gates (`expert-a4-residual`, `fp8-a8-pair`) are re-scored in their entries.

The configurations by the artifacts that have them: **NVFP4 27B** (24 heads, 4-bit activations, NVFP4 gate/up:
the official, NVIDIA, quasar and uncensored Qwen3.8-27B NVFP4 artifacts), **groupwise 27B** (24
heads, 16-bit activations, Q4 gate/up), **35B-A3B** (16 heads, 16-bit activations), **the NVFP4 27B under
`--a16-activations`** (24 heads, 16-bit activations, NVFP4 gate/up: no artifact has it natively) and **under
`--a8-activations`** (24 heads, 8-bit activations, NVFP4 gate/up); for
Qwen3.8-Flash-Next **Dense8** (Q8 dense, 4-bit experts: NVIDIA, uncensored and Swift NVFP4
Dense8), **IQ3_S** (GGUF dense, 16-bit experts: every GGUF import), **FP8** (BF16 dense, 16-bit
experts: the official FP8 import), **recipe A** (BF16 dense, 4-bit experts) and **recipe C** (FP8
dense, 16-bit experts). "Every format" is BF16, INT8, FP8, NVFP4, K8V4 and K4V2 KV. The
groupwise 27B and the 35B-A3B became request-invariant on the reproducible route in 2026-10 (6.1), so
their request-coupling paths are listed like the others (since 2026-10-22). The NVFP4 27B variants select identical paths (each startup's
`fast paths |` line, 2026-10-18). The text MLP's gate/up format is part of the configuration (`GateUpFormat`): a 27B
of another gate/up format (the `qwen3_8_27b_q6` recipe's Q6, a Q8_0 GGUF import) has the heads and precision of the
NVFP4 27B under `--a16-activations` but none of its paths or drafting constants, which were not measured there
(2026-11-19 audit, WA-1; until then the flag's rows reached those artifacts by default).

| Fast path | Kernels run with | Qualified configurations |
|---|---|---|
| `decode-split64` | INT8 KV, 24 query heads | NVFP4 27B, groupwise 27B and the NVFP4 27B under `--a16-activations` or `--a8-activations`, INT8 KV |
| `prompt-int8-scores` (Qwen3.5 family) | INT8 KV: the prompt kernel (calls of more than 256 columns) takes each query as INT8 codes, a scale per 64 values. Without it (`--no-fast-path`, `--reproducible`, `--a16-activations`) as 16-bit integers in two INT8 limbs, whose products with the stored keys stay exact, and FP16 values; `prompt-pv8` then does not run either. Until 2026-12-27 INT8 codes were the only form, on every route and in replies too; calls of up to 256 columns (decoding, verification, short prompt calls) now always take 16 bits | every configuration with INT8 KV. Op test (`infernix_softmax_attention_test --kv-dtype int8`, FP64 oracle over the exactly decoded keys and values): 16-bit queries meet BF16 attention's criterion (relative L2 2.8e-3), INT8 codes INT8's (2.0e-2). One attention call of 3,584 columns after 12,288 to 126,976 tokens, RTX 5090, ABC CBA, 2026-12-27, against 16-bit queries with FP16 values: INT8 scores alone -16.3 to -18.3 % time at 24 heads and -16.8 to -18.2 % at 16, with `prompt-pv8` -22.3 to -23.4 % and -20.7 to -24.0 %. Whole prompts: the table in 6.0. Whole replies with 16-bit queries against INT8 codes (512 tokens after 4,096, ABBA, 2026-12-28), ms a token or drafted round: NVFP4 27B -0.1 % with one request, +0.2 % with eight, with seven DFlash2 drafts +0.3 % and +0.2 % (one and four requests); Qwen3.6-35B-A3B +0.5 % and +0.4 %, with three MTP drafts +0.5 % and +0.1 % |
| `prompt-pv8` | INT8 KV (fast prompt kernel, beside `prompt-int8-scores`), NVFP4 KV (fast kernel), K8V4, K4V2 KV | NVFP4 27B, groupwise 27B and 35B-A3B, with INT8, NVFP4, K8V4 or K4V2 KV, none under `--a16-activations` (6.0); 32 heads, 8-bit activations, offloaded experts (Qwen3.5-122B-A10B and Ornith-1.5-122B) with INT8, NVFP4, K8V4 or K4V2 KV, by the owner's rule ahead of its gate, where measured faster: Ornith pp65536 INT8 +1.37 %, NVFP4 +2.37 %, K8V4 +2.73 %, VQ2 +0.66 %, K4V2 +0.88 % (2026-11-03, 2 of 2 runs each, an arm's runs within 0.1 %; `gdn-f16-accumulate` level there, +0.01 %) |
| `batched-decode`, `batch-split-attention` | every Qwen3.5 artifact | 24 heads, 4-bit activations, with every KV format (BF16, INT8, FP8, NVFP4, K8V4, K4V2); `batched-decode` also the NVFP4 27B under `--a16-activations`, every format (2026-11-19, below; `batch-split-attention` was level to slower there) |
| `single-column-decode` | Qwen3.5 artifacts without `batched-decode`: decode and verify calls of one column | groupwise 27B, every format (2026-10-22, below); not the 35B-A3B (1 % slower at four requests) |
| `batched-a8-decode`, `batched-a4-decode` | the same, with 8-bit (FP8) or 4-bit (NVFP4) activations | `batched-a8-decode`: 24 heads, 4-bit activations, every KV format, by the owner's decision (2026-10-24) although it fails (below); `batched-a4-decode`: none (fails, below) |
| `batched-a4-residual-decode` | the same, with 4-bit (NVFP4) activations: the MLP, since 2026-12-22 the GDN input and mixer output projections and the NVFP4 head (below) | 24 heads, 4-bit activations, with every KV format (BF16, INT8, FP8, NVFP4, K8V4, K4V2) |
| `batched-a8-residual-decode` | the same, with 8-bit (FP8) input-projection activations | 24 heads, 4-bit activations, with every KV format (BF16, INT8, FP8, NVFP4, K8V4, K4V2) |
| `adaptive-speculation` | the same, with speculative decoding | 24 heads, 4-bit activations, with every KV format (BF16, INT8, FP8, NVFP4, K8V4, K4V2); groupwise 27B and 35B-A3B, every format (2026-10-22, below); the NVFP4 27B under `--a16-activations` or `--a8-activations`, every format (2026-11-19, below) |
| `free-cache-resume` | the same, with the prefix cache | 24 heads, 4-bit activations, with every KV format (BF16, INT8, FP8, NVFP4, K8V4, K4V2); groupwise 27B and 35B-A3B, every format (2026-10-22, below); the NVFP4 27B under `--a16-activations` or `--a8-activations`, every format (2026-11-19, below); 32 heads, 8-bit activations, offloaded experts (the 122Bs), every format, by the owner's rule ahead of its gate, where measured faster: Ornith continuing-turn TTFT after a 15,027-token turn 1.65-1.69 s -> 0.35-0.44 s (2026-11-03, INT8 KV, 4 of 4 conversations; where a cache resumes does not depend on the KV format) |
| `preemption` | every Qwen3.5 artifact | 24 heads, 4-bit activations, with every KV format (BF16, INT8, FP8, NVFP4, K8V4, K4V2); groupwise 27B and 35B-A3B, every format (2026-10-22, below); the NVFP4 27B under `--a16-activations` or `--a8-activations`, every format (2026-11-19, below); 32 heads, 8-bit activations, offloaded experts (the 122Bs), every format, by the owner's rule ahead of its gate, where measured faster: Ornith, a 16,640-token pool, four 3,027-token prompts reserving 4,096 tokens, wall 9.25-9.28 s -> 8.88-8.95 s, the queued requests' TTFT 5.4 / 7.0 s -> 3.1 / 4.2 s (2026-11-03, INT8 KV, 2 of 2 servers, the same replies) |
| Qwen3.8-Flash-Next: `adaptive-speculation` (MTP), `free-cache-resume`, `preemption`; `mtp-rows` since 2026-12-08 (its configurations are `adaptive-speculation`'s, the Qwen4-35B-A3B `mtp-rows` row's measurements) | every Flash-Next artifact | Dense8 (4- and 16-bit expert activations), IQ3_S, FP8, recipe A, recipe C (since 2026-10-21) and NVIDIA FP4-Local (16- and 4-bit expert activations), every format |
| Qwen3.8-Flash-Next: `q8-sliced-k`, `gdn-conv-fused`, `qsa-prepare-fused` | Q8 dense weights (`qsa-prepare-fused`: BF16, INT8, FP8, NVFP4 or K8V4 KV) | Q8 dense, 4-bit experts, every KV format (`qsa-prepare-fused`: the five it serves); Q8 dense, 16-bit experts (Dense8 under `--a16-activations` or `--a8-activations`), below |
| `fp8-a8-pair` | row-FP8 dense weights (recipe C) | FP8 dense, 16-bit experts, every KV format (INT8 fails its decode tail, below; registered by the owner's decision, 2026-10-24) |
| `fp8-a8-pair-block32` | the same, its two terms scaled per 32-value block (it takes precedence over `fp8-a8-pair`) | wherever `fp8-a8-pair` is, by the owner's decision (2026-10-25) ahead of its gate: tied in speed (recipe C, INT8 KV, pp4096 and pp16384 within 0.03 %, 4 blocks) and never less precise (a value is exact within 2^14 of its block's maximum instead of its column's); its route runs on FP4-Local's MXFP8 dense prefill under the `--a8-activations` opt-in only |
| `q5-ksplit-mma`, `fp16-gdn-state` (Qwen3.5) | the groupwise artifacts' Q5 projections; every GDN state pool | by the owner's decision (2026-10-25) ahead of their gates, where measured faster with INT8 KV (MTP 3 decode, 3 blocks): groupwise 27B `q5-ksplit-mma` +4.5 % and `fp16-gdn-state` +0.7 %, NVFP4 27B `fp16-gdn-state` +0.7 %; not the 35B-A3B (no gain beyond spread). The same configurations with FP8, NVFP4, K8V4 and K4V2 KV by the owner's decision (2026-11-01: a path registered on INT8 KV runs on every format below its precision; neither path reads the KV cache), and with BF16 KV where timed faster (2026-11-19, below); `fp16-gdn-state` also the NVFP4 27B under `--a16-activations` or `--a8-activations`, every format |
| `q4-w4a8` | groupwise Q4 MLP gate/up | none (fails, below); its route runs under the `--a8-activations` opt-in only |
| `idle-wide-prefill` | Qwen3.8-27B / Qwen3.6-35B-A3B generation engines | NVFP4 27B, groupwise 27B, 35B-A3B and the NVFP4 27B under `--a16-activations` or `--a8-activations`, every format |
| `adaptive-mtp` | Qwen3.8-27B / Qwen3.6-35B-A3B with MTP and `--draft-tokens auto` | NVFP4 27B and 35B-A3B, every format |
| `adaptive-dflash` | Qwen3.8-27B / Qwen3.6-35B-A3B with DFlash or DFlash2 and `--draft-tokens auto` | NVFP4 27B and 35B-A3B, every format (2026-10-22, below); not the groupwise 27B, nor the NVFP4 27B under `--a16-activations` or `--a8-activations` (slower than seven fixed drafts on real prompts, 2026-11-19, below) |
| `gdn-tree-closed-form` | tree rounds' GDN records of at most 16 columns (wider rows walk) | NVFP4 27B and 35B-A3B, every format, by the owner's decision (2026-10-25) ahead of its gate, where measured faster (ABBA, INT8 KV, greedy pp1280+tg256, fixed trees of 16, 6 blocks): NVFP4 27B DFlash2 decode +1.19 % (6 of 6, at least +1.01 %), 35B-A3B DFlash rounds 1.0-1.7 % shorter in 6 of 6 (decode +1.6 % where the greedy text matched); its kernel 0.65-0.93 of the walk's time at 1-4 rows (`gdn_replay_bench --component tree`) |
| Qwen3.6-35B-A3B: `q8-dual-int8` (the mixers' output projections) and `q8-dual-int8-input` (the GDN and attention input projections) | prompt calls (prefill only; never decode, verification or the drafters) of the Q8 mixer projections ([2048, 4096] outputs, [12288, 2048] GDN input, [9216, 2048] attention input): the Q8 codes on int8 tensor cores against the activations' two int8 limbs (the same codec as Qwen4's `q8-dual-int8`), FP32 accumulation, the residual added in the epilogue; the output projections take the gated norm's and the sigmoid gate's int8 planes straight from those kernels and the GDN input projection runs the causal convolution in its epilogue (the same bits as the composed forms, `linear_add_q8_encoded` and `q8_gdn_conv_prefill`); a Q8 recipe of other shapes keeps its exact projections | 16 heads, 16-bit activations, resident experts, Q8 mixer projections, every KV format, **enabled unqualified by the owner's decision (2026-12-17)** as paths measured faster whose activations are 16-bit (two-term int8): no model-level numerical gate has run for them, and none of their kernels reads the KV cache (the 2026-11-01 rule). Measured faster (ABBA, RTX 5090, `qwen3_6_35b_a3b.ninfer`, INT8 KV, prefill tok/s, 4-6 blocks, every pair better, spread at most 0.3 %): against the exact route both paths +5.1 % at pp4096 and +3.7 % at pp16384 (the input path alone +4.2 % and +3.3 %, +2.5 % at pp256; the output path alone +0.8 % and +0.4 %, under 1 % and unresolved), and the fused producer forms above +2.6 % at pp4096 and +2.4 % at pp16384 on top of both paths (the convolution alone +1.9 %; the encoded output planes alone +0.4 %, unresolved). Checks that passed: the op oracle tests (`q8_dual_int8_routes`, `linear_add_q8_encoded`, `q8_gdn_conv_prefill`), generated ids equal between the fused and composed forms, refusal under `--reproducible`, prefix-cache resume in process. A token's bits do not depend on its call's width (op oracle, token invariance across sub-calls), so the paths couple no requests; they differ from the exact route's arithmetic, so the persistent prefix cache names the routes (`;prompt_dense=q8dual:out+in`); `--reproducible` runs the exact projections |
| `gumbel-sampling` | sampled requests of Qwen3.5 engines drafting with MTP (Gumbel-max draws, drafts verified by equality and drawn under the same keys; not DFlash2 or DFlash, below) | 24 heads, 4-bit activations, INT8 KV and (2026-11-19, the owner's rule of 2026-11-01: sampling reads no KV) FP8, NVFP4, K8V4 and K4V2 KV, MTP rounds (the NVFP4 27B with `--spec mtp`), by my decision (2026-11-16) ahead of its distribution test, where it was timed faster: timed 2026-11-16 against the default route (sampled 0.7, 6 conversations x 4 turns x 200 tokens, one lane, INT8 KV, ABBAABBA; texts differ by seed): NVFP4 27B `--spec mtp` +8.5 % (4 of 4), NVFP4 27B DFlash2 (`auto`) -3.6 % (4 of 4: equality accepts 2.08-2.25 drafts a round where rejection sampling accepts 2.23-2.39, at the same round time), 35B-A3B MTP (`auto`) -0.6 % (3 of 4); its distribution test (`iqs_e2e.py specdist`, 2026-11-16: the NVFP4 27B, INT8 KV, `--spec mtp --draft-tokens auto` against `--spec off`, 400 four-token samples a prompt at temperature 1, eight lanes, gumbel-sampling in the MTP arm's startup list) passed: p 0.408, 0.042, 1 and 0.342 against 0.00025, with 2, 1, 0 and 1 degrees of freedom, so it has little power (the third prompt's samples fell into one category) |
| `block-verification` | sampled chain rounds (DFlash2, sampled MTP) | none: re-timed after its keys were made round-unique (2026-10-25, ABBA, sampled, 6 blocks): Dense8 MTP no resolved difference (median +1.9 %, worst -14.9 %), Dense8 DFlash2 `auto` -14.2 % (6 of 6 worse), NVFP4 27B DFlash2 7 no resolved difference (median -0.1 %, worst -4.8 %) |
| `batched-a8-subset-decode` | with `batched-decode`, rounds of 65 or more columns: one-term 8-bit activations in the attention and GDN input projections and the dense MLP gate/up only, the narrower rung of `batched-a8-decode` | none: a candidate (`--fast-path batched-a8-subset-decode`) |
| Qwen3.8-Flash-Next: `expert-a4-residual-decode` | W4A16 expert calls of at most eight columns (decode, verification, short prompts): x and h as two NVFP4 terms, products summed exactly on the GPU and the CPU | none: a candidate (`--fast-path expert-a4-residual-decode`) |
| `bf16-prompt-split` (Qwen3.5) | BF16 KV, prompt attention calls of more than 256 columns: each query tile's keys in equal shares whose FP32 partials merge | none: a candidate (`--fast-path bf16-prompt-split`) |
| `univer-trees` | fixed `--draft-tree-nodes` tree rounds of DFlash2 or DFlash: sampled rows' trees verified by UniVer; it changes no logit, and the sampled text differs | none: a candidate (`--fast-path univer-trees`) |
| `expert-a4-residual-3` (Qwen3.5) | Qwen3.5-122B-A10B's offloaded NVFP4 W4A16 experts, expert calls of more than eight columns, their inputs as three NVFP4 terms | 32 heads, 8-bit (FP8) activations, offloaded experts (Qwen3.5-122B-A10B and Ornith-1.5-122B), every KV format, since 2026-12-28 (6.0): Ornith, INT8 KV, `infernix_bench`, ABC CBA, RTX 5090, 16,384-token prompts 5,199.7 tok/s against 5,101.8 with 16-bit values and 5,213.0 with two terms; MTP replies of one request 111.4, 110.8 and 110.7, level. `expert-a4-residual` (two terms, the 8-bit class) was the default until then (MTP decode +2.0 % over 16-bit values, 2026-10-28) and is a candidate |
| Qwen3.8-Flash-Next: `expert-a4-residual` | artifacts with NVFP4 W4A16 experts (recipe C; NVIDIA FP4-Local at its default 16-bit expert activations), expert calls of more than eight columns | FP8 dense (recipe C) and MXFP8 dense (FP4-Local, by recipe C's kernel verdicts and its own timing), 16-bit expert activations, every KV format (BF16 by FP4-Local's gates against the precise reference, below) |
| Qwen3.8-Flash-Next: `expert-a4-residual-3` | the same calls as `expert-a4-residual`, three NVFP4 terms per x and h row (its more precise form, design §19.3.23; it takes precedence where both are selected) | FP4-Local, the QAD artifacts and recipe C under `--a16-activations`, every KV format (2026-12-27: the 16-bit class, 6.0). Elsewhere two terms run, which pass on every configuration and format (2026-10-21), and three are a candidate (`--fast-path expert-a4-residual-3`); they cost 7-8 points of prefill speed (below) |
| Qwen3.8-Flash-Next: `sampled-mtp-drafts` | MTP rounds with a sampled request | every Flash-Next configuration, every format (distribution and greedy identity, below; no logit changes) |
| Qwen3.8-Flash-Next: `dflash2-pairs` | two-row rounds with the DFlash2 drafter (`--spec dflash2 --draft-model`) | every Flash-Next configuration, every format, by the owner's decision (2026-10-24) ahead of its gate (not run); timed on Dense8, two requests, INT8 KV: decode +28 % median, 4 of 4 blocks. Qwen4-35B-A3B's Dense8 and bit-exact configurations, every format, by the owner's decision (2026-12-04) ahead of its gate, with `adaptive-speculation`, `free-cache-resume` and `preemption`; timed on Dense8 (bundled DFlash2), two lanes, sampled, INT8 KV: 27 % faster |
| Qwen4-35B-A3B: `expert-a4-residual` | prompt expert calls of more than eight columns on the 2,048 × 512 W4A16 experts: x and h as two NVFP4 terms each on the FP4 tensor cores (the wide two-term route, op oracle `test_offloaded_moe_a4_residual_geometries` at this geometry) | Not registered (owner, 2026-12-05: both Qwen4-35B-A3B artifacts default to 16-bit prompt experts on BF16 tensor cores, Dense8 after the bit-exact artifact; both take `expert-a4-residual-3` since 2026-12-06, next row; the route is `--a8-activations`' and a `--fast-path` opt-in). Prompt calls only since 2026-12-06 (a verification call's experts of more than eight columns took it before; they keep the exact route). KL from the bit-exact artifact's lossless route (4,096-token windows, stride 3,072, 112,641 positions, INT8 KV): 0.019709, top-1 94.21 %, against the 16-bit route's 0.019344 and 94.31 % (Dense8). Registered on Dense8 from 2026-12-04 to 2026-12-05 by the owner's rule for fast paths (registered where measured faster, no significant precision loss; no certification run): Dense8, INT8 KV, `infernix_bench` with production drafting, 3 repetitions after a warm-up, arms D A A3 A3 A D: pp4096 15,888 -> 21,400-21,419 tok/s (+34.8 %), pp16384 15,737 -> 20,680-20,696 (+31.5 %); `expert-a4-residual-3` 20,479-20,482 and 19,800-19,817, slower than two terms, not registered. Under `--a8-activations` on the bit-exact (BF16 dense) artifact (INT8 KV, arms D A A D with the BF16 tiles of 2026-12-05: pp4096 18,734-18,741 -> 21,285-21,291, +13.6 %; pp16384 18,240-18,264 -> 20,579-20,583, +12.8 %; before those tiles, arms B R R B: 11,728 -> 12,689-12,700 and 11,544-11,547 -> 12,419-12,426) |
| Qwen4-35B-A3B: `expert-a4-residual-3` | prompt expert calls of more than eight columns on the 2,048 × 512 W4A16 experts: x and h as three NVFP4 terms each on the FP4 tensor cores, each term holding what the ones before it left (op oracle `test_offloaded_moe_a4_residual_geometries` at this geometry); decode and verification calls keep the exact route | both NVFP4 artifacts (Dense8's Q8 dense, the bit-exact artifact's BF16; not the FP8 artifact's block-FP8 banks, which share the bit-exact artifact's key), every KV format, by the owner's rule of 2026-12-06 (about the 16-bit route's quality and faster than the fastest 16-bit route), in place of the 16-bit prompt experts; under `--a16-activations` too (the 16-bit class, owner 2026-12-12: on Dense8, whose default takes `--a8-activations`' routes since, that option runs it; `--no-fast-path expert-a4-residual-3` gives the 16-bit prompt experts); not under `--a8-activations` (two terms there: three measured 6.04 % slower at ~8K tokens, 0 of 12 prompts faster), `--expert-a4-activations` or `--reproducible`. KL from the bit-exact artifact's lossless route (4,096-token windows, stride 3,072, 112,641 positions, INT8 KV): 0.019360, top-1 94.28 %, against the 16-bit route's 0.019344 and 94.31 %; from Dense8's 16-bit route 0.011463 (two terms 0.012275). Speed against the 16-bit prompt experts with the same build's other kernels (TMA-fed q8-dual-int8, the exact combine fold; infernix-serve, INT8 KV, drafting off, one generated token, arms A B B A, median of the per-prompt changes, RTX 5090, 2026-12-06): ~8K tokens +7.43 % (12 of 12 prompts, +2.18..+11.26; an earlier window +6.93 %, 12 of 12), ~1K +5.39 % (63 of 100), ~600 +2.36 % (58 of 100), ~300 -0.31 % (49 of 100, arm means +1.4 %: level within the resolution); the bit-exact artifact (BF16 dense, the same binary both arms, decision rule fixed before the run): ~8K +7.72 % (12 of 12, +4.70..+10.95), ~1K +0.81 % (52 of 100; each prompt's faster run of the two arms +6.79 %, 75 of 100), ~600 +4.70 % (69 of 100), ~300 +3.25 % (60 of 100), KL 0.018876, top-1 94.45 % against its 16-bit route's 0.018633 and 94.43 % |
| Qwen4-35B-A3B: `expert-fp8-decode` | decode and verification calls of at most 16 columns on the FP8 artifact's 2,048 x 512 block-FP8 experts: the jobs whose records lie in VRAM on BF16 tensor cores (`narrow_b16_fp8.cuh`: weights exact in BF16, x and h in BF16, one FP32 chain an output); the CPU service computes the misses on the exact limbs, so an entry's rounding depends on where its expert lies (a request-coupling path). With every expert in RAM (`ExpertLayout::decode_lands` false) such calls stage nothing and leave no miss to the GPU while the service has room, and the router's kernel plans those of at most eight columns; a returned loan reloads nothing, decode rounds bring in up to two missed experts a layer while the cache has room | The FP8 artifact, both dense formats, every KV format (the experts' kernels read neither). Op oracle `test_offloaded_moe_fp8_b16` (FP64 over the route's BF16 boundaries). infernix-serve, INT8 KV, DFlash2 auto, RTX 5090, 2026-12-26, rules fixed before each run: one request, seven replies a start, two starts an arm: a round 6.93 -> 6.29 ms with the arithmetic; the misses read in place over the link lost (6.39) and were moved to the CPU: 6.32 -> 6.09, planned in the router's kernel 5.90. As first built the returned loans' reload held up long prompts (first tokens 3 to 4 % later, the next request's 34 -> 178 ms); with the present refill they are level (0.0 to +0.2 %, 36 ms). With against without the CPU-only misses and the plan, 95 prompts-and-seeds twice: +4.8 % tok/s [+4.1, +5.7], edits +2.1 % [+0.9, +3.5]. Decode KL from the artifact's own lossless route (283 texts of 512 tokens, 72,165 positions, the mean of four kinds) .0256 -> .0256, paired difference -.0001 [-.0006, +.0005]; from Qwen's BF16 model .0238 -> .0240 [-.0003, +.0008] |
| Qwen4-35B-A3B: `expert-fp8-pair-2h1` | `expert-fp8-pair`'s calls with h as one MXFP8 term beside x's two (`WideA16::kFp8Pair2H1`) | Opt-in, FP8 artifact. Op oracle `test_offloaded_moe_fp8`. First token of uncached prompts, INT8 KV, two starts an arm, 2026-12-26: 16K 918 -> 839 ms, 48K 2,747 -> 2,490, 64K 3,549 -> 3,214, 96K 5,848 -> 5,314 (-8.6 to -9.4 %); on the 256-row tiles since 2026-12-27 -3.2 to -4.8 % (12,000 to 98,000 tokens). Prompt KL from the artifact's own lossless route on the same 283 texts .0257 -> .0273, +.0016 [+.0009, +.0023]; from Qwen's BF16 model .0238 -> .0265, +.0026 [+.0020, +.0033] |
| Qwen4-35B-A3B: `expert-a4-residual-3h2` | the same calls as `expert-a4-residual-3` on the NVFP4 artifacts, x as three NVFP4 terms and h as two (the three-term gate/up GEMM, the two-term down GEMM and h encode; op oracle `test_offloaded_moe_a4_residual_geometries` at this geometry) | none: an opt-in (`--fast-path expert-a4-residual-3h2`, the owner's choice of 2026-12-06 to keep three terms as the default), in place of the other A4 routes where asked, `--a8-activations` included. Dense8, KL from the bit-exact artifact's lossless route (4,096-token windows, stride 3,072, INT8 KV): 0.019445, top-1 94.25 % (three terms 0.019360, two 0.019709); from Dense8's 16-bit route 0.011767, keeping 62.6 % of three terms' gain over two. Speed against the 16-bit prompt experts (infernix-serve, INT8 KV, ~8K tokens, 12 prompts, arms A B B A, RTX 5090, 2026-12-06): +11.71 % (12 of 12), three terms +7.43 %, two +13.65 %; under `--a8-activations` 4.28 % slower than two terms (0 of 12 faster; KL 0.023230 against 0.023478). Shorter prompts not measured |
| Qwen4-35B-A3B: `expert-fp8-pair` | prompt expert calls on the FP8 artifact's 2,048 x 512 block-FP8 experts: jobs of more than eight columns on block-scaled E4M3 x E4M3 tensor-core tiles (`fp8_expert_a8.cuh`), x and h as two MXFP8 terms per 32 values (the second encoding what the first left), FP32 sums per 128-value weight scale tile added into an FP32 total in ascending K; narrower jobs and CPU-served misses on the exact limbs (a request-coupling path) | The FP8 artifact (BF16 dense, or Q8 with `--weights dense8`: the expert tiles are the same; block-FP8 experts; `FastPathConfiguration::fp8_experts` gates it, so the bit-exact NVFP4 artifact, which shares the registry's configuration, never takes it), every KV format, by the owner's rule for fast paths (2026-12-05). Op oracle (`test_offloaded_moe_fp8`, FP64 over the MXFP8 activations with the route's BF16 boundaries, 40- and 300-column calls at both geometries, a hot channel and zero groups): RMS error 1.1e-6..4.8e-5 of the BF16-rounded oracle, 5.0e-5..1.3e-4 against the exact route, at most 255 of 3.07M outputs beyond the per-output bound (1 % allowed); narrow and CPU-served outputs bit-equal to the exact expert; the expert pass at 4,096 tokens 6.37 -> 3.09 ms, at 16,384 20.63 -> 9.25 ms; since 2026-12-27 on blocks of 256 weight rows (the same bits) 1.57 and 4.96 ms. End to end (`infernix_bench`, INT8 KV, arms X P P X): pp4096 4,806-4,808 -> 4,873-4,877 tok/s (+1.4 %), pp16384 11,110-11,125 -> 16,367-16,390 (+47.3 %). Perplexity quick set (INT8 KV): 4.7109 against the exact route's 4.7094, KL 1.14e-2 from it, top-1 96.1 % (two precise routes differ by ~1.8e-2 on these windows). One term per activation (the 8-bit class) is `--a8-activations`' route, not a fast path |
| Qwen4-35B-A3B: `router-mma`, `qsa-prepare-fused` | prefill router calls of 64+ columns on the BF16 tensor-core tile (products exact in FP32, another summation order); the QSA decode prepare in one kernel per KV format (the BF16, INT8, FP8, NVFP4 and K8V4 formats it serves) | Qwen4-35B-A3B's Dense8 and bit-exact configurations (the same router and QSA kernels; the bit-exact artifact takes Dense8's timing), by the owner's rule for fast paths, from the 35B kernel fast-path sweep (2026-12-05; Dense8, INT8 KV, arms D X X D): `router-mma` pp4096 21,396-21,448 -> 21,950-22,040 tok/s (+2.7 %), pp16384 20,681-20,701 -> 21,216-21,222 (+2.5 %); `qsa-prepare-fused` (its decode gate passed on Flash-Next at 1,024 segments) plain decode one request 15.17 -> 14.87-14.91 s (-1.9 %, the same steps), DFlash2 one and four requests 9.32 -> 8.56-8.61 and 4.83 -> 4.75-4.77 with other text. Not registered: `q8-sliced-k` (level to 0.4 % slower), `gdn-f16-accumulate` (pp4096 +2.1 %, pp16384 +2.2 %; the owner's call on its state precision, as on FP4-Local), `fp16-gdn-state` (plain decode -1.0 %; a precision question first); `gdn-conv-fused` does not apply (its routes form has no [12288, 2048] parent) |
| Qwen4-35B-A3B: `q8-dual-int8` | prefill calls of the wide Q8 dense projections (K >= 2,048, N >= 1,024: the GDN input [12288, 2048], the [2048, 4096] outputs and the shared expert's gate\|up [1024, 2048]; Dense8's QSA parent [9856, 2048] is BF16; since 2026-12-12 Dense8's default takes `--a8-activations`' one-limb form instead, and `--a16-activations` keeps these two limbs) on int8 tensor cores: each activation a 16-bit fixed point per 32 values (two int8 limbs under a power-of-two scale, exact within 2^8 of its group's largest), each group's exact int32 sum rounded once to FP32 and added times the group's weight scale in ascending K; every prefill call of those problems at any width (a token's bits do not depend on the call) | Dense8, every KV format, by the owner's rule for fast paths (2026-12-05). Op oracle (`infernix_q8_dual_int8_test`, FP64 sums over independently decoded weights, seven 35B problems, adversarial tokens): every output within 0.5 BF16 ulp + (K/32 + 3) 2^-23 sum \|w x_enc\| of the sums over its encoded values; RMS error against the FP64 sums over the BF16 values 0.58-0.92x the exact route's (BF16 MMA over weights rounded to BF16); sub-calls of 1, 2, 3 and 37 tokens bit-identical; a non-finite token's outputs NaN, the others unchanged. Model: `prefill_width` with it as a candidate bit-identical across 1,024 / 3,072 / 6,144-token chunks (24 comparisons). Speed (infernix_bench, Dense8, INT8 KV, production drafting, 3 repetitions after a warm-up, arms D X A A X D): pp4096 22,078-22,090 -> 22,630-22,767 tok/s (+2.5-3.1 %), pp16384 21,258-21,289 -> 21,798-21,809 (+2.4-2.6 %); a second window (arms D N A A N D, the path off in N): pp4096 21,987-22,080 -> 22,754-22,768 (+3.1-3.6 %), pp16384 21,254-21,271 -> 21,855-21,873 (+2.7-2.9 %); op level 1.15-1.20x the row-split ring with its encode at 4,096 columns. Warp-specialized kernel (2026-12-05: a producer warpgroup that only copies and hands its registers to eight consumer warps; the same bits): op at 4,096 columns [12288, 2048] 823-841 -> 787-788 us, [2048, 4096] 318-324 -> 302 us; same-build arms B N N B pp4096 23,067-23,090 -> 23,588-23,614 tok/s (+2.2-2.4 %), pp16384 22,170-22,188 -> 22,583-22,611 (+1.9 %), with the mixer change of the same commit. The 8-bit form's group sums scaled through the MMA accumulator input and a 128 x 32 tail tile for a nearly empty last wave (2026-12-05; the same values, criterion X of the op test: bit for bit against the host's evaluation of the arithmetic): op at 4,096 columns, two rounds, dual [12288, 2048] 785-786 -> 780 us, [2048, 4096] 301 -> 265 us (the tail tile), [1024, 2048] 78.8-78.9 -> 78.1-78.4 us; 8-bit 546-547 -> 515-520, 198 -> 177, 53.5-53.6 -> 51.3 us. The 8-bit form (`--a8-activations`' route, not this fast path; 2026-12-06) also takes K >= 512 (the shared expert's down [2048, 512]), the shared expert's gate\|up as a projection with SwiGLU from BF16 gate and up, and an 8-bit copy of Dense8's QSA parent made at load for prefill calls; this fast path (two limbs) keeps K >= 2,048 and the BF16 parent. The model-level arms against the stored references are owed with the postponed quality runs |
| Qwen4-35B-A3B: `dflash2-rows` | DFlash2 rounds of two to four rows, one proposal for every row and one verify call of at most 8 columns (with resident experts and `--draft-tokens auto`, since 2026-12-08, also rounds of five and six rows at one draft a row, 10 and 12 columns: Dense8, 16 x (512 + 256), sampled, A B B A, tok/s against rounds of at most four, five lanes 793.2-809.4 -> 823.2-826.5, six 908.3-908.4 -> 909.7-910.1, seven and eight level, rounds of seven and eight rows drafting 0.977 and 0.938 of it, so plain; greedy output at five and six lanes not measured; with offloaded experts also rounds of five to seven rows at one draft a row, up to 14 columns, and since 2026-12-06 of eight rows, 16 columns, where the staging lets those calls keep the fork route: the exclusive expert layout), the drafts per row chosen each round from the rows' calibrated draft probabilities against the measured round costs, a plain round where drafting does not pay; it takes over two-row rounds from `dflash2-pairs` | Qwen4-35B-A3B's Dense8 and bit-exact configurations, every format, by the owner's rule for request-coupling paths (2026-12-04), where measured faster: Dense8, INT8 KV, 16 segments of 512 + 256 tokens, wall seconds without it -> with it: two lanes sampled at temperature 1 7.51-7.53 -> 7.13-7.18 s, greedy 7.01-7.02 -> 6.49; three lanes greedy 7.54-7.55 -> 6.29-6.30; eight lanes sampled 4.60 -> 4.59-4.61 (rounds of eight rows decode plain); a round then proposing only the drafts it can verify (in exact arithmetic the causal drafter's first drafts) against the full block: four lanes 5.63 -> 5.41 s sampled and 5.52 -> 5.32 greedy, three 6.50 -> 6.18, two 7.16-7.19 -> 7.08; before the startup capture held the rows rounds' graphs (each captured at its first use, in the rows arm only): three lanes sampled 7.61-7.65 -> 6.49-6.50, four 6.49-6.51 -> 5.65, four greedy 6.49-6.50 -> 5.55; greedy output equal to plain decode on every segment. The FP8 artifact (BF16 dense, offloaded experts; its FP8 n-gram volume, INT8 KV, the same workload sampled at temperature 1, A B B A, 2026-12-05): against pair rounds and plain rounds of three or more rows, two lanes 12.64-12.65 -> 12.10-12.11 s, three 13.26-13.33 -> 10.96-10.99, four 11.84-11.86 -> 9.97-9.99 (greedy 11.90-11.97 -> 9.67); against rounds of at most four rows, five lanes 10.76-10.83 -> 10.14-10.15 and six 10.19-10.21 -> 10.03-10.04; seven rows drafting against plain 10.14-10.16 -> 10.03-10.11; eight lanes level (9.77-9.79 without the path, 9.79-9.80 with rounds of up to six rows); on the exclusive expert layout with the 16-column narrow calls (2026-12-06), rounds of eight rows against plain rounds of eight on the fork route 9.59-9.62 -> 8.92-8.97; a single 16-column cap for every row count 1.3 % slower at four lanes than 8 columns and 0.6 % slower at eight than plain rounds. Greedy at four lanes: both runs with the path gave the tokens of one of the two runs without it on all 16 segments (those two differed on one segment: the requests beside a request couple its rounds). Greedy on the FP8 artifact's rounds of five to seven rows (their verify calls past 8 columns run other kernels of the same 16-bit precision; the experts keep their exact route), 16 x (512 + 256), INT8 KV, 2026-12-06: other tokens than decoding without the path (all but 4 and 185 of its rounds plain) on 16 of 16 segments at six lanes and 15 at seven, and six lanes against seven on 13, where decoding without it gave the same tokens at six and seven lanes on all 16; coherent text where they part (near-tie choices), 74 % of the drafts accepted at six lanes; rounds of eight rows (eight lanes, 16 columns) against plain decoding 14 of 16, first between the 8th and 223rd of 256 tokens, plain decoding the same at six and eight lanes on all 16. The screened head's equal tokens were measured at up to 8 columns only. Since 2026-12-22 resident experts with DFlash2 and `--draft-tokens auto` take rounds of up to eight rows and up to 16 columns at every row count ([design](qwen4_35b_a3b-design.md#121-the-optimised-auto-configuration-r14-the-fastest-toks)): Dense8, INT8 KV, greedy replies of 256 tokens, A B B A against the release before, with that day's other changes in it, four requests +12 to +15 %, eight +17 to +21 %. Since 2026-12-23 these rounds are packed, every request with its own number of drafts ([design](qwen4_35b_a3b-design.md#121-the-optimised-auto-configuration-r14-the-fastest-toks)): the same kernels, served under continuous load two, three, four, six and eight clients +1.4, +2.6, +6.0, +13.2 and +3.8 % (Dense8, INT8 KV); greedy replies of 320 tokens after 144 passages, judged by the lossless route: mean regret 0.0148 nats a token plain, 0.0126 to 0.0153 at two, three, five and eight requests; tokens over 1 nat 3.2 in 1,000 plain, 2.4 to 3.5 |
| Qwen4-35B-A3B: `mtp-rows` | MTP rounds of two or more rows within `dflash2-rows`' caps (resident experts: up to four rows within 8 columns; offloaded: up to eight at one draft a row past four), one verify call for every row's MTP chain, the drafts per row chosen each round from the cumulative cut's calibrated acceptance against the measured round costs, a plain round where drafting does not pay (a plain round every 8th while plain rounds are unmeasured); it takes over pair rounds and the plain rounds of three or more rows from `adaptive-speculation` | Qwen4-35B-A3B's Dense8 and bit-exact configurations (the FP8 artifact shares the latter's), every format, by the owner's rule for request-coupling paths (2026-12-04), where measured faster (RTX 5090, 2026-12-08; `infernix_decode_quality_gen`, INT8 KV, 16 segments of 512 + 256 tokens, MTP auto, generated tok/s without it -> with it, two runs each, arms alternating): Dense8 greedy two lanes 729-734 -> 792-804, three 623-628 -> 841, four 756-759 -> 958, six 870-872 -> 937-939, eight 1,076-1,093 -> 1,075-1,076 (level: rounds of eight rows decode plain); sampled at temperature 1 two 627 -> 654-669, three 592-604 -> 767-770, four 715-717 -> 873-882, six 839-840 -> 906-909, eight 1,042-1,046 -> 1,048-1,062; bit-exact greedy two 623 -> 677-683, four 633-636 -> 843, eight 936-946 -> 926-935 (-1.1 %, the ranges apart, all but 16 of its ~4,060 rounds plain; a rerun the same day gave 922-926 -> 924-925, level, the cell 1.5-2 % below the first run's), sampled two 511-513 -> 534-538, four 575-584 -> 739-740, eight 878-882 -> 877-879; FP8 greedy two 370-371 -> 389, four 361-363 -> 438-440, eight 419-421 -> 482, sampled two 313-314 -> 324-328, four 343 -> 409-415, eight 409-411 -> 461. Greedy tokens against decoding without it, 16 segments: Dense8 14, 14, 15, 16 and 16 equal at two, three, four, six and eight lanes, bit-exact 12, 15 and 16 at two, four and eight, FP8 15, 15 and 2 at two, four and eight (where `dflash2-rows` also gave 2: rounds of five to eight rows verify past 8 columns on other kernels), first apart between the 11th and 192nd of 256 tokens. Of the 12 segments parting at two to four lanes, 7 give the tokens of one-lane decoding (decoding without the path is the one apart: its batched rounds parted from one-lane decoding there; its own two runs parted on one segment at two lanes) and 5 tokens of their own; all coherent near-tie choices where they part. The path's own runs equal at three and four lanes. Qwen3.8-Flash-Next is registered on every configuration `adaptive-speculation` is, by the owner's decision (2026-12-08) with the 8-lane greedy loss below in front of them: on QAD Dense8 (greedy / sampled) +1.4 % / level at two lanes, +8.0 / +11.5 % at four, level at six (143.2-146.8 against 143.7-147.6 tok/s; sampled 140.7-142.5 against 139.4-141.2, three runs each), and at eight greedy 3.0 % slower in two sessions (136.0-137.1 against 140.5-140.9; 102 of ~4,000 rounds drafted), sampled 2.7 % faster (134.1-134.6 against 130.9-131.0). The `--reproducible` route gave the same tokens at one, four and eight lanes greedy and at one and four sampled (Dense8, 2026-12-08). At eight lanes on Flash-Next the path's fixed parts (36 more startup graphs, 23 of 8,859 expert-cache frames) left the cache's hit rate as it was where its rounds were kept from drafting (61.3-61.4 % against 61.4 %, the same tokens), while drafting gave other greedy tokens on 13-14 of 16 segments and 60.6-60.7 %: the greedy loss there comes with its drafted rounds and their text |
| Qwen4-35B-A3B: `block-copies` | a reply's copies of 47 to 127 tokens in rounds of one request, each verified in one prompt call (`block_round.cpp`) in decoding's 16-bit class whatever class prompts run in (`execution::reply_class`: 16-bit expert activations, two int8 limbs, 16-bit mixer operands). Round times and the other requests decide which copies run as blocks (a request-coupling path) | Dense8 and the bit-exact configurations, every KV format but `bf16p`, experts in VRAM, by the owner's decision (2026-12-28) ahead of a gate. Not judged by the gate's KL. A kernel trace of a Dense8 request shows the prompt's 8-bit kernels in the prompt alone and the 16-bit ones in the blocks. 36 edits with a known result (Dense8, INT8 KV, greedy and sampled): 35 answers the same with and without the path, 30 right with it and 29 without; four edits on each of 15 other settings: all right, the same answers. Speed (RTX 5090, 2026-12-28, two starts an arm): edits of 3,000 and 12,000 tokens +48 and +63 % on Dense8, +86 and +101 % on the bit-exact artifact, ordinary replies level ([copies](../ngram.md#block-copies)) |
| Qwen4-35B-A3B with `--expert-a4-activations` | the 16-bit-expert rows above: since 2026-12-05 the option runs W4A4 in prompt calls only, so its banks, decode, verification and configuration are the 16-bit ones (no rows of its own) | Dense8 and the bit-exact artifact, as the 16-bit rows. From 2026-12-05 until the option became prompt-only the same day, the 4-bit-expert configurations registered `router-mma`, `qsa-prepare-fused`, `q8-dual-int8`, `dflash2-pairs`, `dflash2-rows`, `free-cache-resume` and `preemption` (measured on Dense8, INT8 KV, one window, W4A4 alone against W4A4 with them as candidates: pp4096 23,860-23,866 -> 26,075-26,119 tok/s, pp16384 22,830-22,836 -> 24,734-24,763; decode_quality_gen 16 x (512 + 256), sampled, seconds for 4,096 tokens: one lane 9.10 -> 9.00, two 9.14 -> 6.38, four 6.03 -> 4.76, eight 4.07 -> 4.02); those rows were removed with the 4-bit decode |
| Qwen4-35B-A3B from QUASAR's checkpoint | no kernel of its own: the bit-exact artifact's configuration (BF16 dense, 16-bit banks) | the bit-exact artifact's rows: `expert-a4-residual-3`, `router-mma`, `qsa-prepare-fused`, `dflash2-pairs`, `dflash2-rows`, `mtp-rows`, `adaptive-speculation`, `block-copies`, `free-cache-resume`, `preemption`. Checked on its conversion (2027-01-01, RTX 5090 with memory at 15,801 MHz) by a rule fixed before the runs: the 16-bit class's registered paths together against `--reproducible` on the same KV format, both scored against the artifact's own lossless route (WikiText-2, 512-token chunks, the second half scored, 95 % intervals by chunk): mean KL at most +0.0030, top-1 no worse than -0.50 points, ln perplexity at most +0.0050, each at the interval's end. Prompts (100 chunks): all six KV formats pass (KL -0.0003 to +0.0007, worst end +0.0011). Replies under DFlash2, first at 50 chunks: KL and top-1 pass everywhere, but ln perplexity FAILED on INT8 (+0.0042, end +0.0071), BF16 (+0.0030, +0.0066) and K8V4 (+0.0036, +0.0067), in intervals about 0.003 to either side. All six formats were then run over 200 chunks (the first 50 among them) with the rule unchanged and that verdict declared final beforehand: all pass (KL -0.0002 to +0.0003, worst end +0.0006; top-1 -0.09 to +0.20 points; ln perplexity worst on INT8, +0.0018 [+0.0003, +0.0033], a small rise the sample resolves). Four DFlash2 lanes on INT8 passed at 50 chunks; four MTP lanes gave the single lane's INT8 rows, so they failed there with it and were not run at 200. 4-bit prompts (`--expert-a4-activations`) are another precision class, reported and not judged: prompts KL 0.0539 against 0.0187 for `--reproducible` and 0.0191 for `--a8-activations`, top-1 -3.7 points; replies after a 4-bit prompt 0.0237 against 0.0186. From Qwen's FP8 model computed losslessly (200 chunks): lossless 0.0650, 16-bit prompts 0.0659, 8-bit 0.0662, 4-bit 0.0959 (NVIDIA's artifact with 4-bit prompts 0.1003). Left out one at a time (INT8 KV, three processes an arm): prompts of 4,096 and 16,384 tokens without `expert-a4-residual-3` -4.6 and -4.4 %, without `router-mma` -2.3 and -2.8 %; plain decode without `qsa-prepare-fused` -1.5 %; two lanes without `dflash2-rows` -7.8 %, without `dflash2-pairs` too -21 %; four lanes without `dflash2-rows` -46 %, MTP without `mtp-rows` -25 %; `adaptive-speculation` level with one lane (it acts on shared rounds). `block-copies`, `free-cache-resume` and `preemption` were not timed here; their real-model cases pass. Not registered, as on the other 35B artifacts: `gdn-f16-accumulate` (+0.9 to +1.2 % on prompts, KL level on INT8 and BF16; its state precision is the owner's call, above), `sampled-mtp-drafts` (level at four lanes) |
| Qwen3.8-Flash-Next: `f16-accumulate-prefill` | FP8 and MXFP8 dense prefill calls of 256+ columns | NVIDIA FP4-Local (MXFP8 dense, 16-bit experts), INT8 KV, by the owner's decision (2026-10-25) ahead of its gate: pp32768 +5.3 % (3 of 3), pp4096 neutral. FP4-Local with `--expert-a4-activations` (4-bit experts, the same head and dense kernels) since 2026-11-02, where measured faster on INT8 KV: pp32768 +5.7 % (2 of 2), pp1024 and pp4096 within their spread. `f16-accumulate-prefill` on NVIDIA's NVFP4-QAD Dense8 ("MXFP8 dense, 4-bit expert activations, int8 KV": its 96 MXFP8 dense tensors; its 208 Q8 tensors keep their exact route), certified 2026-11-26 (`tools/quality/certify.py`'s steps for that one artifact, iqs-1 main set, 64 windows, 226,061 scored positions, INT8 KV against the INT8 design reference and its noise twin): every bound within 55-60 % of its budget (C1 mean KL 0.0447 / 0.0795, C2 flips 9.11 / 15.39 %, C3 1.64 / 2.88, C4 0.0268 / 0.0484), and its paired increment over the route without it at or below zero on every statistic (mean KL −0.00013, bound +0.00038 against 0.25 × the floor's 0.0099); timed faster (RTX 5090, CUDA runtime 13.5, `infernix_bench` INT8 KV, A A B B A A B with the first run discarded): pp32768 +5.6 % (13,014 against 12,322 tok/s, every run ahead), pp4096 no resolved difference. Both configurations with FP8, NVFP4, K8V4 and K4V2 KV by the owner's decision (2026-11-01: a path registered on INT8 KV runs on every format below its precision; the path does not read the KV cache); not recipe C (no gain beyond spread); Dense8's Q8 route was removed (2026-10-28: pp32768 0.984x, pp65536 0.981x) |
| Inkling 2: `prompt-int8-scores` | prompt calls over INT8 KV, the full-attention visits: the scores' dots on int8 tensor cores over the pool's own key codes, each row's query quantized to int8 per 64 values (`inkling2/attention_prompt.cu`); deterministic and request-invariant | Inkling 2's default route with `--kv-dtype int8` (not A16, A8 or `--q8-weights`), by the owner's decision (2026-12-02) on the quality below; `--reproducible` and `--no-fast-path prompt-int8-scores` leave it out, and `--fast-path prompt-int8-scores` runs it on the other INT8 KV routes. INT8 KV only. Op test (FP64 oracle over the quantized q and the exact code x scale keys): worst 0.596 of the bound (the default kernel 0.580), chunked and repeated calls bit for bit. Speed (forward test, ABBA): 4,096 columns -0.63 %, 3,968 after 32,768 positions 264.1 → 245.7 ms (-7.0 %). Quality (paired, against the INT8 default): 611 chunks mean KLD -1.3e-4 [-3.6e-4, +7.3e-5], perplexity -0.002 [-0.009, +0.005]; 249 windows of 32,768 tokens perplexity +0.015 % [-0.034, +0.065] (a moving-block bootstrap of 5 windows) |
| Inkling 2: `expert-a4-residual-3` | prompt calls on the NVFP4 layers' routed experts under `--a16-activations`: each column's BF16 x and h as three NVFP4 terms (each holding what the ones before it left, with the row's own amax scale: request-invariant) on the FP4 tensor cores, one FP32 chain over the terms' K64 steps (`w4a4_sparse_moe/wide.cu` block_terms; schedules by call width: narrow terms up to 128 columns, the residual schedule to 511, 64-column warp tiles to 1,023, the 128 × 192 tall tiles from 1,024, the same bits); the MXFP8 layers keep W8A16 | Inkling 2's `--a16-activations` route (not `--a8-activations`, `--q8-weights`, `--lossless` or `--reference`), by the owner's decision (2026-12-08: about the 16-bit route's quality and faster), in place of the BF16 tensor-core prompt experts; `--reproducible` and `--no-fast-path expert-a4-residual-3` leave it out. Op test `test_w4a4_terms.inl` (FP64 over the represented rows; plane rows equal to the encoder's definition bit for bit; a column alone equals the column in 300- to 4,096-column calls, every schedule). Quality (certify, 611 chunks, BF16 KV and logits, against the lossless reference): mean KLD 0.010237 against the BF16 inputs' 0.010377, paired −0.000139 [−0.000226, −0.000058]; perplexity and top-1 agreement not distinguishable; against the default 4-bit prompts −0.00347 [−0.00366, −0.00329], top-1 +0.70 points. Speed (forward test, INT8 KV, call ms, mean of 2 runs, RTX 5090): 1,024 columns 84.3 → 67.8 (-19.6 %), 4,096 275.8 → 215.8 (-21.8 %), 4,096 after 32,768 positions 370.3 → 307.0 (-17.1 %); the default 4-bit prompts 53.1 / 168.4 / 263.2 |
| Muse Glimmer 1.5: `attention-a4-residual` (until 2026-12-22 `prompt-a4-residual`, prompts only) | every call's two attention projections (Q, K, V and gate; output): each column's BF16 activations as two NVFP4 terms, the second holding what the first left, under a power-of-two scale (the input's the column's own, the output's one of its layer's), on the FP4 tensor cores at every width (`ops/linear/nvfp4/nvfp4_column_terms.h`; above 128 columns the TMA GEMM of `nvfp4_column_terms_tma.cu`, the same bits). Deterministic, and independent of the call's width, its other columns and prompt chunks and groups | Muse Glimmer 1.5's default route; `--reproducible` and `--no-fast-path attention-a4-residual` leave it out. Op test `infernix_linear_nvfp4_muse_test` (FP64 over the represented activations; a column alone equals the column in wider calls). Prompts, 2026-12-19 (rule before the run: perplexity within 0.2 % of the 16-bit route's overall and 1 % in every domain): `infernix-perplexity --quick`, 63 windows of 4,096 tokens, 250,718 scored tokens, BF16 KV, RTX 5090: 4.8248 against 4.8226 (+0.05 %); by domain English reference +0.18 %, long-form English +0.06 %, Chinese -0.24 %, code +0.21 %; a third term bought nothing (+0.09 %). Time to first token after 32,768 tokens 4,010 → 2,987 ms. Approved by the owner as a default, 2026-12-20. Generated tokens, 2026-12-22 (rule before the run: decode mean KL from exact arithmetic within 10 % of 16 bits' and top-1 within 0.5 points): alone on top of `--reproducible`, KL 0.0363 against 0.0355, top-1 93.3 % against 93.5 % (INT8 KV, eight lanes, eight windows of 2,048 tokens). A whole target call of 1 / 8 / 32 / 64 / 128 columns took 10.07 / 10.36 / 12.45 / 16.09 / 22.95 ms before and 9.92 / 10.00 / 10.30 / 11.08 / 14.10 ms after, with the head's three terms and the narrow MLP's two launches; at 128 columns each of the three alone 17.62, 20.77 and 21.67 ms. End to end: [bring-up §5.2](muse-glimmer-1.5-bring-up.md#52-speed) |
| Muse Glimmer 1.5: `head-a4-residual-3` | every call's output head: each column's BF16 activations as three NVFP4 terms under its own power-of-two scale, on the FP4 tensor cores (`ops::rg16_head_terms`), one read of the matrix for up to 128 columns, instead of exact 16-bit sums in passes of 64. Independent of the call's width and its other columns | Muse Glimmer 1.5's default route; `--reproducible` and `--no-fast-path head-a4-residual-3` leave it out. Op test `infernix_rg16_linear_test` (FP64 over the represented activations; within 2^-8 of the unquantized ones). The rule of 2026-12-22 as above: KL 0.0355, top-1 93.5 % alone, against 0.0355 and 93.5 %; 0.0355 and 93.2 % on the default route, against 0.0365 and 93.0 % on the one before. Perplexity with both, 250,718 tokens, INT8 KV: 4.8308 against 4.8260 (+0.10 %), by domain 0.00 to +0.23 % (code). The head's time at 1 / 16 / 64 / 128 columns: 496 / 603 / 1,820 / 3,647 → 432 / 435 / 629 / 1,111 us |
| Muse Glimmer 1.5: `reply-mlp-a4-residual` | the MLP of decoding, verification and recomputed replies on the NVFP4 weights: both inputs as two NVFP4 terms, as `--a8-activations` (below) gives prompts, on tiles made for few columns (`ops/linear/nvfp4/nvfp4_terms_tile.h`, 2026-12-27), while prompts keep the release's one. More precise than the release's arithmetic, at the same speed without a drafter. A reply's bits do not depend on the call's width or its other columns; a cached reply differs from a prompt that repeats it (`free-cache-resume`) | Muse Glimmer 1.5's default route with the NVFP4 weights since 2026-12-26, the owner's decision for quality; `--reproducible` and `--no-fast-path reply-mlp-a4-residual` leave it out. 300 passages, replies: mean KL from the BF16 weights 0.0306 without it, 0.0204 with it (difference 0.0102, 95 % interval 0.0095 to 0.0109), the same top token 94.5 and 95.6 %; 0.0192 with prompts on two terms as well. The tiles of 2026-12-27 sum the down projection's K in three slices: mean KL 0.0204 and 95.6 % as before (difference 0.00001, −0.00005 to 0.00008); op test `infernix_linear_nvfp4_terms_tile_test` (FP64 over the represented terms, the prompts' tiles, every width, and graphs whose launches overlap). Drafted on the same rounds +2.5, +3.1, +3.8 and +4.1 % for 1, 2, 4 and 8 requests, plain +0.8 to +1.7 % ([bring-up §5.6](muse-glimmer-1.5-bring-up.md#56-more-than-4-bits-in-the-mlp)) |
| Muse Glimmer 1.5: `reply-mlp-bf16` | the MLP of decoding, verification and recomputed replies on the NVFP4 weights: both inputs as their BF16 values, exact in FP16, on FP16 tensor cores with FP16 accumulation over 256 products (`ops/linear/nvfp4/nvfp4_f16.h`), and in the same calls' attention projections three NVFP4 terms under `--a16-activations` (two until 2026-12-27) or two, while prompts keep their own. More precise than three terms: the outputs' error is 1.07 times what rounding them to BF16 costs alone, against 1.09 (1.02 with sums of 64 products, 2026-12-26). A reply's bits do not depend on the call's width or its other columns; a cached reply differs from a prompt that repeats it (`free-cache-resume`) | Muse Glimmer 1.5's `--a16-activations` route with the NVFP4 weights, 2026-12-27 (first form 2026-12-26): faster than the three terms and closer to the exact products; `--reproducible` and `--no-fast-path reply-mlp-bf16` leave it out. Elsewhere a choice (`--fast-path reply-mlp-bf16`), not the default: against two terms no closer that shows, 1.7 to 3.7 % slower drafted, 11 % more power in a plain reply. Op test `infernix_linear_nvfp4_f16_test` (FP64 over the represented weights; the three terms miss its criterion; every width, and graphs whose launches overlap, give the same bits). 300 passages, replies: mean KL from the BF16 weights 0.0191, the same top token 95.7 %, against 0.0191 and 95.7 % with three terms; 0.0204 and 95.5 % beside the default's prompts, whose own replies have 0.0204 and 95.6 %. Speed against three terms: plain +2.0 to +2.3 %, drafted on the same rounds +4.5, +5.2, +6.7 and +8.7 % for 1, 2, 4 and 8 requests ([bring-up §5.6](muse-glimmer-1.5-bring-up.md#56-more-than-4-bits-in-the-mlp)) |
| Muse Glimmer 1.5: `--a8-activations` and `--a16-activations` | every call's MLP on the NVFP4 weights: both inputs as two or three NVFP4 terms on the FP4 tensor cores (`ops/linear_swiglu/nvfp4/nvfp4_rounded_mlp_fused.cu`) in place of the release's one under its calibrated scale; with three the attention projections take three too; replies with two run on the tiles of `reply-mlp-a4-residual`. More precise than the default, not less. Independent of the call's width, its other columns and prompt chunks and groups | Opt-ins, no default. Op test `infernix_linear_nvfp4_muse_test` (FP64 over the represented activations; two terms miss the three-term criterion, which the unquantized activations meet). 300 passages, mean KL from the BF16 weights, prompts and replies: 0.0302 and 0.0306 with the release's 4 bits, 0.0192 and 0.0192 with two terms, 0.0191 and 0.0191 with three. First token 1.45 to 1.55 and 1.9 to 2.1 times the default's up to 32,768 tokens, 1.32 and 1.63 times at 131,072; plain replies as fast and 1 % slower. ([bring-up §5.6](muse-glimmer-1.5-bring-up.md#56-more-than-4-bits-in-the-mlp)) |
| Muse Glimmer 1.5: `prompt-headers` | the reply's three header tokens (` to`, `=self`, `<|message|>`) verified in the prompt's last call, in the prompt's arithmetic: on the NVFP4 weights the MLP of those columns has the release's 4-bit inputs in place of a reply's 8-bit class; with `--reproducible` it changes no token. Deterministic and request-invariant | The NVFP4 weights' default route since 2026-12-30, approved by the owner if its quality check is level; `--reproducible` and `--no-fast-path prompt-headers` leave it out. The first text comes a decode round sooner. Rule, written before the run: over a reply KL at most +3 %, capped KL +2 %, other top choices +0.15 points, the first visible token's top choice at most 2 points less often the reference's. 300 passages whose replies open with the header, against the BF16 weights in FP32: KL +1.0 % [+0.1, +2.1], capped +0.6 %, the same top token 98.11 % both ways; the first visible token's KL +24 %, its top choice 86.7 and 86.3 %. With the 8-bit weights capped KL +2.2 % [−2.3, +6.7] missed the limit: there it runs only where `--fast-path` names it ([measurements](muse-glimmer-1.5-bring-up.md#52-speed)). `infernix_muse_glimmer_program_real_test`: the tokens of plain generation with a header kept, kept in part or refused, under masks, drafted beside other lanes, paused and from a cached prefix |
| Muse Glimmer 1.5: `prompt-int8-scores` and `prompt-pv8` | prompt calls' global-layer attention over INT8 KV (`muse_glimmer/execution/target_attention_mma.cu`), each selectable alone. `prompt-int8-scores`: the scores' dots on int8 tensor cores over the pool's own key codes, each row's query quantized to int8 per 64 values. `prompt-pv8`: a 64-key unit's probabilities times a 64-value group's value scales as uint8 codes against the row's largest, their products with the value codes exact in INT32. Decoding, and a paused request's generated tokens when they are recomputed, take two bytes of the query and of the probabilities on the same tensor cores (the 16-bit class; until 2026-12-29 BF16 scores and FP16 products). Replies on 300 passages, 2026-12-30: mean KL from the BF16 weights 0.02040 before and 0.02036 with the two bytes (difference −0.00004, 95 % interval −0.00011 to 0.00002), the same top token 95.55 and 95.59 %. Deterministic, and a row's bits depend on its position, query and keys alone, so independent of prompt chunks and groups; not request-invariant: decoding computes the same positions another way, so tokens after a cached answer can differ from those after the same text in a prompt | Muse Glimmer 1.5's default route (`--kv-dtype int8`, the model's default); `--reproducible` and `--no-fast-path` leave them out. INT8 KV only. Op test `infernix_muse_glimmer_target_attention_mma_test` (FP64 oracle): the scores over the quantized query and the exact code × scale keys meet the BF16 kernel's criterion (relative L2 at most 1.7e-3); the value products do not (2.1e-3, worst output 0.85 % of the largest), and have a criterion of their own, set after that failure: relative L2 4.0e-3 and 1 % of the largest output, where the repository's criterion for INT8 attention allows 2.0e-2 and 4 %. The rule, written before the run: perplexity at most 0.2 % above the INT8 route without them overall and 1 % in each domain, and the first token after 32,768 tokens at least 2 % sooner. `infernix-perplexity --quick`, 250,718 tokens, RTX 5090, 2026-12-20: windows of 4,096 tokens 4.8273 against 4.8288 (-0.03 %; the scores alone 4.8264, the products alone 4.8217), of 32,768 tokens 4.2997 against 4.2958 (+0.09 %; by domain Chinese +0.14 %, English reference +0.11 %, long-form English +0.07 %, code +0.04 %); mean KL from that route 0.0311 and 0.0259, top-1 agreement 0.935 and 0.941. Speed, time to first token: 4,096 tokens 281.2 → 279.6 ms, 32,768 tokens 2,856 → 2,663 ms (the scores alone 2,715, the products alone 2,773), 131,072 tokens 18,723 → 15,420 ms (one run each). Approved by the owner as a default, 2026-12-20 |
| Muse Glimmer 1.5 with 8-bit weights: `prompt-int8-scores` and `prompt-pv8` | the same two paths beside `q8_g128_fp16` weights, whose error is a sixtieth of the NVFP4 weights' and so no longer hides theirs | This artifact's default with INT8 KV, as on NVFP4. The rule, written before the run: perplexity within 0.2 % of the same artifact with `--kv-dtype bf16 --reproducible` overall and 1 % in each domain, and a mean KL from it of at most 0.001. `infernix-perplexity --quick`, windows of 2,048 tokens, 250,718 tokens, RTX 5090, 2026-12-23: 5.0026 against 5.0024 (+0.003 %; by domain -0.01 to +0.01 %), KL 0.0005, top-1 99.2 % |
| Muse Glimmer 1.5 with 8-bit weights: `--a8-activations` | prompt calls' attention and MLP matrices with one signed byte an input under an FP32 scale, the largest / 127 of each 128 values, on INT8 tensor cores (`ops/linear/q8_g128`), instead of 16-bit fixed point as two bytes; decoding, verification and the head keep 16 bits. Exact group sums, so independent of chunks and groups; not request-invariant, as decoding computes the same positions another way | An opt-in, no default. Op test `infernix_q8_g128_test` (the contract's arithmetic bit for bit and FP64 over the represented inputs). The rule, written before the run: perplexity within 0.2 % of the 16-bit route overall and 1 % in each domain. The same run: 5.0046 against 5.0026 (+0.04 %; by domain +0.02 to +0.07 %), KL from the BF16 weights 0.0022 against 0.0008. First token after 32,768 tokens 5,835 -> 4,094 ms ([bring-up §5.5](muse-glimmer-1.5-bring-up.md#55-the-8-bit-weights)) |
| Inkling 2, Mistral 5 Nano and Muse Glimmer 1.5: `free-cache-resume` | the prefix cache keeps the state after a finished or paused reply, under the keys a later prompt with the reply has; a resumed turn's bits are then decoding's, not those of a prompt that repeats the reply (on Muse Glimmer 1.5 they differ over INT8 KV with `prompt-int8-scores` or `prompt-pv8`, and in every KV format with `reply-mlp-a4-residual`; elsewhere the cache keeps replies on every route, exactly) | The three models' default routes, every weight set and KV format it applies to, by the owner's rule ahead of its gate, where measured faster (RTX 5090, `infernix-serve`, 2026-12-23; first token of a next turn after a reply of up to 400 tokens sent back whole, against the same build without the path, two starts an arm): Inkling 2 53 -> 33 ms, Nano 234-240 -> 32 ms, Muse 47 -> 18 ms, each in every start; no difference where the client leaves the reasoning out. Four clients with requests nobody continues, against the build before (four starts an arm, Nano two), tok/s: Inkling 2 796.5 -> 824.8 and Muse 1,689.8 -> 1,714.1, both by the rounds' results and inputs taken off the copy engine in the same change (without the path 825.4 and 1,727.4), Nano 257.4 -> 256.2 (within its spread). Costs: 190 MiB of VRAM on Inkling 2 with BF16 windows (2.1 % of `auto`'s KV pool at four lanes). `--reproducible`, `--lossless` and `--no-fast-path free-cache-resume` leave it out. No quality gate has run |
| Inkling 2: `prompt-pv16` | prompt calls: each 64-key unit's P V accumulates in FP16 before it joins the row's FP32 sum, in every pool's instance (a sliding visit's too); deterministic and request-invariant. Range: a unit's partial sums up to 64 terms with p ≤ 1, so a V element above about 1,000 in magnitude (64 × 1,024 reaches FP16's 65,504) under a flat unit can overflow and make the row non-finite; nothing guards it (the measured models' V stays far below; opt-in only) | Registered nowhere: opt-in only by the owner's decision (2026-12-01). Op test: within its bound (2^-9 of the largest \|v\| more). Speed: 4,096 columns -1.6 %, 3,968 after 32,768 positions 264.2 → 250.1 ms (-5.3 %). Quality alone: 249 windows of 32,768 tokens perplexity +0.061 % [+0.015, +0.113] (resolved); 611 chunks no detectable change. With `prompt-int8-scores`: 264.4 → 231.2 ms (-12.6 %), perplexity +0.026 % [-0.023, +0.078], 611 chunks perplexity -0.0085 [-0.0156, -0.0015] |
| Mistral 5 Nano `prefill-groups` | Each lane computes its own mixer and retains its solo expert arithmetic. Compatible text prompt units share the transfer and computation of each layer's experts. | Dense8 generation with INT8 KV, default activations, multiple lanes, no dynamic gate and more than 128 uncached tokens per request. The real-model test checks all three draws against solo logits, including cache restores. [Nano design §16.10](mistral5_nano-design.md#1610-concurrent-requests-29-december) reports throughput, first tokens and pauses. |
| Qwen3.5: `prefill-groups` | prompts admitted together prefill their passes in one call: each lane's mixer on its own columns, one MLP over the group's columns, whose dense kernels go by the call's width (`ops/linear.h`), and one head over the finishing lanes (engine architecture, "Prefill groups"); text prompts of resident models, no MTP | Registered nowhere: a `--fast-path prefill-groups` candidate. Its line, written before the A/B: register a model's configuration only if every grouped run grouped and the whole workload's time fell in every cell-round (`infernix_bench -pg 32,128;200,128 -r 4`, INT8 KV, 2 and 4 requests, plain and the shipped drafter, two ABBA rounds, RTX 5090, 2026-11-29). NVFP4-QAD 27B: 6 of 8 (plain −1.2 to −2.6 %, DFlash2 at 4 requests −6.3 and −6.7 %, at 2 requests +1.1 and +1.4 %). 35B-A3B: its `--spec auto` drafter is MTP, which groups do not take, so its DFlash ran instead: 7 of 8 (plain −2.6 to −7.1 %, DFlash at 4 requests −5.1 and −5.3 %, at 2 requests +0.1 and −0.0 %). The mean time to first token fell 25 to 44 % in every cell. `infernix_qwen3_5_prefill_group_real_test` (NVFP4-QAD 27B): grouped readouts within 0.08 of the ungrouped runs', every next turn resuming as they do |
| Qwen3.8-Flash-Next: `prefill-groups` | prompts admitted together prefill their last units in one call where the call's routed-expert jobs take their kernels by their entry counts (W4A4 experts past 8 entries; Flash-Next design §19.3.57): an expert's job then holds every grouped prompt's entries | NVIDIA's NVFP4-QAD Dense8 (MXFP8 dense, 4-bit expert activations; FP4-Local with `--expert-a4-activations` shares it), by the owner's decision (2026-11-29) ahead of its gate, where measured faster by the whole workload's time (`infernix_bench -pg 32,128;200,128`, 2 and 4 requests, plain and DFlash2, two ABBA rounds, RTX 5090): the makespan lower in 16 of 16 cell-rounds on BF16 KV (−2.4 to −8.2 %) and on INT8 KV (−1.8 to −7.6 %); prefill-only bursts finish sooner for their last prompt (−12 to −58 %) while the mean first token rises (+3 to +17 % in five of eight BF16 cells). FP8, NVFP4, K8V4 and K4V2 KV by the owner's rule of 2026-11-01. With the path forced on that artifact, eight grouped prompts' readouts, replies and next-turn resumes equalled their alone runs (`infernix_qwen4_prefill_group_real_test`). Not NVIDIA Dense8 (Q8 dense), recipe A or the `expert-a4-residual` configurations (not timed) |
| Qwen3.8-Flash-Next: `ggml-bf16-prefill` | GGUF dense projections in prefill calls of 32+ columns, GGUF expert calls of 512+ columns (the stage-decode tiles since 2026-10-28; the planes from 14,336 columns before, which the gates measured) | IQ3_S, every format (BF16 KV since 2026-10-20, against the precise reference; below) |
| `gdn-f16-accumulate` | chunked GDN calls (16+ tokens) of every Qwen3.5-family and Flash-Next artifact | NVFP4 27B, groupwise 27B, FP8, IQ3_S and the NVFP4 27B under `--a16-activations` or `--a8-activations` (2026-11-19, below), every format (FP8 with BF16 KV by its prefill gate against the precise reference, 2026-10-21; IQ3_S with BF16 since 2026-10-20, below); not the 35B-A3B, Dense8 or FP4-Local (no gain beyond spread, below; recipe C and recipe A are timed in the 2026-10-20 queue; FP4-Local re-timed against the compensated arithmetic on 2026-11-09 and kept off by the owner's decision, below) |
| `mxfp4-bf16-prompt`, `bf16-prompt-mma`, `q8-dual-int8` | Mistral 5 Nano: prompts and scoring, never decode or verification | Every weight set (`exact` has no Q8 matrix for `q8-dual-int8`), INT8 KV, 16-bit activations (`runtime/engine/mistral5_instance.cpp`, since 2026-12-20). Qualified together on `mixed8` against Mistral's 8-bit reference setup and the exact model. Without `q8-dual-int8` two of the limits are missed against the exact model ([design](mistral5_nano-design.md) §16.1). On `dense8`, where the GDP input takes `q8-dual-int8` too, the change from no paths against the exact model is flips +.16 points (limit +.15, missed by .01), clipped KL +1.5 % and seven-window KL -3.3 %. Enabled there because the owner chose the set and its prompts at 4K and 16K are 5 % and 0.3 % faster than `mixed8`'s (§8). Since 2026-12-22 these calls also run the recurrence in chunks of 16 delta steps on tensor cores. Against the build before, `dense8` and `exact` hold every limit; `mixed8` misses two on the first eight texts and holds all on sixteen (design §16.7). The mixed sums of 2026-12-29 (rule before the run, against the build before, reference `--lossless`): 24 texts, 244,576 positions, KL +1.3 % [−0.5, +3.3], capped at 0.1 a position +0.6 %, other top choices +0.04 points (limits +3 %, +2 %, 0.15 points, held on the sixteen new texts alone too; the first eight alone showed +4.2 %). Since 2026-12-30 `mxfp4-bf16-prompt` takes each BF16 activation as two MXFP8 terms (design §16.16). Same texts, limits and reference, against the BF16 kernel: KL +0.4 % [−1.4, +2.4] with every expert on it, −2.3 % [−4.4, −0.5] with mixed sums, which then stand at −1.1 % [−3.3, +1.2] against the build before the night |
| `mxfp4-bf16-short-prompt` | Mistral 5 Nano, beside `mxfp4-bf16-prompt`: prompt and scoring calls of 129 to 1,535 tokens | Not registered: runs only where `--fast-path` names it. The 16-bit class, and the arithmetic of the wider calls, but it replaces exact sums of 16-bit inputs, so its default is the owner's decision. First tokens of such turns 12 to 18 % sooner (design §16.15) |

**The output head of a reply is exact (2026-12-27).** A round computes, with the head itself, every token that its
draws can read. On Qwen4-35B-A3B with its 16-bit head (the NVFP4 artifact) and every expert in VRAM, a 5-bit copy of
the head first gives an upper bound of every logit, and the round leaves out only tokens whose bound lies below the
k-th best exact logit (`ops/certified_head.h`, which holds the proof: Cauchy-Schwarz over the copy's error in groups
of 64 weights, and eight times the room that the FP32 roundings can take). There is no limit on how many tokens are
computed. Greedy draws, draws from at most twenty tokens, presence penalties, thinking's bans and grammars take it; a
draw from the whole vocabulary, a frequency penalty, token constraints, an adapted head and prompts compute the whole
head. It is no fast path and couples no requests: `--reproducible` runs it too, with the same tokens.

Mistral 5 Nano's 8-bit head needs no copy (2026-12-28). It is stored by bits: the top five of every code together, which
bound the logit, and the low three apart, which join them where a token is computed. That holds the same weights and
takes 26 MB more than the head row by row. Its whole head, for the other draws, has the same bits as before. A round took
2.6 % less than with the whole head (one request) and 2.7 % less (two), with the same tokens
([figures](mistral5_nano-design.md#169-the-exact-head-28-december)).

Evidence: the op test (`infernix_ops_sampling_test certified_head`) holds every bound and every kept row to the whole
head's on columns made to break them (along a row's own quantization error, clones, zeros, NaN, infinities, masks) and
fails when the bound is halved. On the 35B's real head all 28,923 recorded columns, 7.2 billion logits, had no wrong
or missing one. Replies were the whole head's token for token in every comparison whose rounds repeat (RTX 5090, INT8
KV: 32 replies with seven fixed drafts, 32 on `--reproducible`, 22 with three drafts, 40,483 tokens; and the 44 of the
real case `certified_head`, which ask for penalties, thinking, tools, grammars and min-p, also four at once). A round
took 3.2 % less: 4.97 against 5.14 ms (one request, three fixed drafts, 22 agent replies, the same 10,250 tokens in
every start, A B B A; starts of one kind differ by up to 3.2 %). The copy takes 350 MB: the KV pool of the 32 GB card
held 610,000 tokens instead of 648,000, and the start took 0.3 s longer. It may take a sixteenth of the room that the
weights leave, and a start that does not fit with it is planned again without.

Elsewhere it gained nothing, so those models compute the whole head: Dense8's 8-bit head (3.90 against 3.90 ms a
round); Inkling 2 (8.84 against 8.83 ms: 2,500 to 33,000 tokens a column lie above the bar, on the 35B 250 to 800);
offloaded experts, whose cache gives up the room (the FP8 35B 6.24 against 6.27 ms, Qwen3.8-Flash-Next NVFP4-QAD 11.77
against 11.77 ms, within the spread of their starts). The heads of the NVFP4 27B and 122B, of Muse Glimmer 1.5's NVFP4
weights and of Qwen3.6-35B-A3B have 4 or 6 bits a weight against the copy's 5.5: not built there.

Until 2026-12-27 a fast path, `screened-lm-head`, gave each column the 128 best tokens of a 2-bit copy without such a
bound, by default on several models. Verification makes up for a miss in a drafter's screen; nothing did there, and
two kinds of miss were found: near-level neighbours in one item of 16 rows (2026-11-18), and the digits in sampled
replies (2026-12-22 to 2026-12-27). A path that can keep a token from being drawn is no rounding difference, so it was
removed.

**`sampled-mtp-drafts`: drafts drawn from the draft head's top four tokens (Flash-Next, qualified
2026-10-17).** It changes no logit: a sampled request's drafts are drawn from the head's four most
probable tokens under its sampler and verified by sparse rejection sampling against that proposal,
and its rounds verify every draft (no cumulative cut). The output distribution stays the
sampler's, but a seeded request's text changes, so it cannot be the exact route; greedy requests
keep the argmax drafts. Its gate is therefore the distribution, not the model-level arms
(`tests/models/qwen4/test_speculative_sampling_real.cpp`, Dense8, INT8 KV, exact route otherwise):
2,000 seeded requests x 8 tokens per arm at T 1.0 / top-p 0.95 / top-k 20, two-sample chi-square
against plain decoding at each position and jointly for the first two tokens (family alpha 1e-3,
Bonferroni 1.1e-4): sampled drafts least p 0.21 (7,115 rounds, 5,717 of 12,545 drafts accepted),
one-hot drafts (positive control) 0.037, plain decoding at T 0.8 (power) 1.2e-29. Greedy output
equals the one-hot route on INT8 and NVFP4 KV, and no KV format enters the draft or its
proposal, so every format is registered. Speed (INT8 KV, MTP 4 with the proposal head, 1,536
tokens, cold expert cache, against the default route): AIME 153.5 -> 154.6 / 155.8 -> 165.4,
code 144.4 -> 150.8 / 147.6 -> 153.1, story 137.1 -> 139.9 / 141.0 -> 139.7 tok/s (seeds 7 / 43):
geomean +2.7 %, 5 of 6 cells faster, worst -0.9 % (each arm decodes its own text). The switch
prototype measured +9.1 % (6 of 6) on a warm cache; greedy MTP decode is unchanged (150.3 against
150.3 tok/s). The other configurations (2026-10-18; INT8 KV, `--draft-tokens auto` with the
proposal head, T 1.0, seed 7, 1,024 tokens, the exact route against the exact route plus the path,
ABBA): IQ3_S math 166.4 -> 197.6 (+18.8 %), story 130.4 -> 159.6 (+22.4 %), code 155.8 -> 162.2
tok/s (+4.1 %, overlapping); FP8 math 48.0 -> 57.8 (+20.4 %), story 41.7 -> 48.2 (+15.6 %), every
run ahead, code 46.1 -> 40.1 (-13.0 %, overlapping: one exact run at 52.5 against 39.7-40.1 for the
other three; FP8 decode is SSD-bound and its runs vary by up to 30 %). Tokens per round did not
rise with it (IQ3_S math 2.84 and 2.63 exact against 2.42 and 2.78 with the path), so the gain is
not explained by acceptance alone and was not attributed further. Recipe A, recipe C and NVIDIA
FP4-Local (MXFP8 dense, with 16- and with 4-bit expert activations) are registered by the rule for a
path that changes no logit (6.1), with these as the nearest timings.

NVIDIA's NVFP4-QAD artifacts (exact and Dense8, Flash-Next design §6.1.3; 2026-11-17) have FP4-Local's
`--expert-a4-activations` configuration (MXFP8 dense, 4-bit expert activations) and take its registered paths
without a gate of their own (6.1: approval follows the kernels a path changes). Their shared experts run as the
routed experts' call's last job, on the same exact W4A4 expert kernels, and the Dense8 artifact's Q8 mixers and head
are recipe B's kernels; no path registered for that configuration changes either. With `--a16-activations` they have
FP4-Local's default configuration (MXFP8 dense, 16-bit expert activations), where `expert-a4-residual` is
registered: there it also takes the shared expert's prefill calls (the shared job of every call of more than eight
columns), which FP4-Local's MXFP8 shared expert never ran on, so that pairing is inherited, not gated.

**`gdn-f16-accumulate`: FP16-accumulate chunked GDN (qualified on the 27B, 2026-10-17).** See
`ops::GdnChunkArithmetic::Fp16Accumulate`. Op: 1.20x at the 27B's shapes, and closer to the FP64
oracle than the exact route (output relative RMS 2.08e-3 against 3.60e-3, state 8.6e-4 against
2.6e-3). Since 2026-11-12 (candidates KR-S4) its shared state snapshot is stored as saturated FP16 and
read with `ldmatrix`, with the same bits (output and final-state hashes equal at 16 / 48 and 16 / 32
heads): the op another 13.2-15.0 % faster at 1K-32K tokens; IQ3_S prefill +0.14..+0.40 % (pp4096 /
16384 / 32768, two ABBA blocks, every block ahead). The qualification below is unaffected. Prefill (INT8 KV, default route against default + the path, ABBA): 27B pp4096 12,956 ->
12,986 and pp16384 11,965 -> 11,994 tok/s (+0.24 %, both runs of each arm ahead); Flash-Next
Dense8 pp16384 6,574 -> 6,564 (-0.15 %, ranges overlap), pp65536 11,186 -> 11,214 (+0.26 %), so it
is not registered on Dense8. Exact route against exact route plus the path, pp16384, INT8 KV
(2026-10-18): IQ3_S 4,227.5 -> 4,236.4 (+0.21 %), FP8 2,529.8 -> 2,538.2 (+0.33 %, the lower fast run
0.3 tok/s above the higher exact one), groupwise 27B +0.12 %, every run ahead in each; 35B-A3B
+0.05 %, within spread, not registered. IQ3_S and FP8 take the NVFP4 27B's gates below (one gate
per kernel, 6.1 item 1), the groupwise 27B its own prefill gate (under `idle-wide-prefill`); the
path touches no attention or KV, so every format is registered with the INT8 timing. **IQ3_S with
BF16 KV was removed (2026-10-19):** gated there alone (under `ggml-bf16-prefill`, below) it fails the
prefill gate (KL bound 7.5e-3 of 1.5e-3; the IQ3_S exact route with BF16 KV is the reference, floor 0)
and the decode gate (TV bound 4.6e-3 of 4e-3); the 27B's BF16 floor is not 0, and there it passed.
`ggml-bf16-prefill` fails the same cell by the same amount: at floor 0 any change of IQ3_S's
arithmetic does. Against the precise reference (2026-10-20) the prefill cell passes (under
`ggml-bf16-prefill`); the decode cell (TV floor 0.029 against the exact kernels) is to be gated
against it. FP8 with BF16 KV failed the same decode gate against the exact kernels (2026-10-19, plain,
256 segments; floor KL 7.4e-3, TV 0.032; TV excess bound 4.9e-3 of 4e-3, top-1 bound 0.85 points of
0.5). Against the precise reference its prefill gate passes (2026-10-21, quick corpus, chunks 896
and 7,168, floor KL 6.7e-3): KL excess -1.6e-4 (bound 1.6e-4), top-1 +0.01 points (bound 0.05), NLL
3.1e-4, p99.9 KL ratio 0.97, both context buckets within budget; a path acting only in chunked GDN
calls is decided by its prefill gate (as IQ3_S's), so it stays registered.
Gates on the official 27B NVFP4, jointly with the qualified paths (the path
touches no attention or KV: reduced prefill gate on every format, decode on INT8 and on BF16, the
lowest floor):

| 27B, KV | Prefill KL excess (bound) / 1.5e-3 | Prefill top-1 excess, points (bound) | Corpus NLL excess / 3e-3 |
|---|---|---|---|
| BF16 | -5.0e-4 (3.8e-5) | +0.01 (0.07) | 9.1e-4 |
| INT8 | 7.6e-5 (3.8e-4) | +0.05 (0.10) | -3.9e-4 |
| FP8 | -1.6e-4 (2.9e-4) | +0.08 (0.14) | -3.6e-4 |
| NVFP4 | 5.8e-4 (1.0e-3) | +0.04 (0.11) | -9.5e-4 |
| K8V4 | 3.8e-4 (9.0e-4) | +0.05 (0.09) | 5.9e-4 |
| VQ2 | 9.1e-5 (3.0e-4) | +0.00 (0.05) | -6.9e-4 |
| K4V2 | -1.1e-4 (3.9e-4) | -0.02 (0.04) | 1.6e-3 |

Decode, plain, 256 segments: INT8 TV excess 2.6e-4 (bound 5.2e-4) / 4e-3, top-1 +0.05 points
(0.23) / 0.5, KL 6.3e-5; BF16 TV -2.8e-4 (2.6e-5), top-1 -0.12 points (0.07), KL -1.4e-4. Every
tail and context criterion passes. These are joint excesses over the exact route, so they do not
isolate the path's own effect; BF16 KV, where the qualified paths add least, shows every estimate
below zero.

**The request-coupling paths.** These were the default behaviour until the exact route became
request-invariant (2026-10-14). Each makes a request's arithmetic depend on the other requests of
the Engine, and each acts only where the artifact can be request-invariant
(`FastPath` documents each; `ExecutionSchedule` holds the flag each clears):
- `batched-decode`: decode and verify projections pick a route by the round's width (single-column
  GEMVs, small-T SIMT, MMA tiles) at 16-bit activations; the GDN input projection rounds to BF16
  above one row.
- `batched-a8-decode` and `batched-a4-decode`: with `batched-decode`, wide rounds take the
  artifact's 8-bit activations in FP8 projections (from 5 columns, or 17 in wide verification) and
  4-bit activations in NVFP4 projections (the MLP gate/up from 5, down from 8). Each **fails**
  the decode gate on the official 27B NVFP4 with INT8 KV (2026-10-14; 1,024 segments, against the
  2.43e-3 TV and 0.22-point top-1 budgets of a 2.43e-2 floor, jointly with the qualified paths
  that act in the arm), so both stay off and wide rounds run 16-bit activations:

  | Path, arm | TV excess (bound) | Top-1 excess, points (bound) | KL excess / cap | NLL excess |
  |---|---|---|---|---|
  | both, plain | 1.62e-2 (1.70e-2) | +1.84 (1.99) | 1.11e-2 / 8.6e-3 | -1.0e-3 |
  | `batched-a4-decode`, plain | 1.57e-2 (1.64e-2) | +1.81 (1.96) | 1.08e-2 / 8.6e-3 | -1.4e-3 |
  | `batched-a8-decode`, plain | 9.6e-4 (1.46e-3) | +0.04 (0.15) | -9.5e-4 / 8.6e-3 | -7.4e-3 |
  | `batched-a8-decode`, spec | 3.85e-3 (4.38e-3) | +0.43 (0.55) | 1.2e-3 / 8.6e-3 | -5.9e-3 |

  The plain arm (concurrency 8 with a four-lane pool) passes 8-bit activations because few of its
  rounds are wide enough to take them; DFlash2 with n-gram copies at concurrency 4 verifies 32
  columns, and fails. The 4-bit activations alone add two thirds of the floor at every prompt
  length. Perplexity cannot see either: the NLL excess is negative in every arm.
- `batched-a4-residual-decode`: with `batched-decode`, wide rounds of the NVFP4 projections
  (the MLP's gate/up and down from 5 columns, the GDN input and the mixers' output from 9) quantize each column's activations into NVFP4 terms that
  sum to it, the first being the 4-bit encoding and each later one the NVFP4 encoding of what the
  earlier ones left (`LinearPolicy::AllowA4Residual`), and multiply every term by the same weight
  tile into one accumulator. Weight traffic is the 4-bit route's; the activation error is roughly
  the 4-bit route's raised to the term count. An NVFP4 head takes three terms from 17 columns, under
  each column's own scale, which is 16 bits' precision to about a BF16 value's rounding.
- `batched-a8-residual-decode`: with `batched-decode`, wide rounds of the FP8 attention and GDN
  input projections and MLP gate/up (from 17 columns) quantize each column into two E4M3 terms,
  the first the 8-bit encoding at the column's scale and the second what it left at a sixteenth of
  that scale (`LinearPolicy::AllowA8Residual`); each term has its own accumulator, summed exactly
  before the scales apply. Its error is about the 8-bit route's squared. Output and down
  projections keep 16-bit activations: two terms never beat A16 on their 5,120 outputs.
- `expert-a4-residual` (Qwen3.8-Flash-Next with W4A16 experts): expert calls of more than eight
  columns (prefill, wide verification) take each x and h row as two terms of the same A4 residual
  profile, with an FP32 row scale of amax / (6 · 448) in place of an input scale (the export has
  none), on the FP4 Tensor Cores (design §19.3.23). Without it W4A16 experts run the exact integer
  limb route. An expert's route depends on its column count in the call, which other requests'
  columns share in batched rounds.
- `single-column-decode` (Qwen3.5, without `batched-decode`): decode and verify calls of one column
  (a request's plain decode step alone in its round) run `batched-decode`'s single-column routes and
  down-projection tiles; every wider round keeps the column-invariant route, and the drafters keep
  their column-invariant copies. A step's route depends on whether another request shares its round.
- `batch-split-attention`: decode attention sizes a row's key partition from the batch. Since
  2026-11-08 (candidates YD-02) the INT8, FP8, NVFP4 and K8V4 grouped kernels share a launch's split
  slots between its rows in proportion to their visible keys (each live row at least one), so a long
  row among short ones takes most of them; rows of equal length keep the earlier counts. The kernels
  and their per-split arithmetic are the same; only how many splits a row takes changes, within the
  range the row-invariant partition and the earlier batch target already span. Since 2026-11-10 the
  BF16 grouped kernel (and so the packed `bf16p` storage's) does the same with its own partition, in
  calls of three or more rows (two rows measured no gain): the splits the rows would run are shared
  by their visible keys, a row never more than one split per 64 keys. A round that verifies each
  column as a one-column call shares among that column's lanes, so a column still equals its
  one-token decode of the same batch. In the INT8, FP8, NVFP4 and K8V4 kernels this held only while a
  launch's eight rows were whole columns: with three or five lanes a launch's rows spanned columns and shared
  splits across them, so a column's counts depended on its neighbours (candidates ZK-01, 2026-11-12). Their share
  group is now the batch (a column's lanes), and the rows route's launches hold whole columns
  (`kRowsPerCall / batch * batch` rows), as the BF16 kernel's did; the column-invariant cases at three and five
  uneven lanes pass on all five KV formats and fail on the former grouping. Bits of those uneven three- and
  five-lane rounds change.
- `adaptive-speculation`: DFlash2 tree tables and controller, and a round's longest n-gram copy,
  set every row's verify width.
- `free-cache-resume`: prefill splits at taps and sibling boundaries, and resumes from any tap or
  endpoint (including decode-computed state).
- `preemption`: KV grows per unit, and a short pool pauses residents, which replay their generated
  tokens as prefill.

Qwen3.8-Flash-Next decodes request-invariant at every batch already (its plain and single-row MTP
output was identical across concurrency 1-8 and to plain decode, 2026-10-14), so only four apply
(`ProgramOptions` holds them): `adaptive-speculation` is its two-row MTP rounds, which share one
draft length chosen from both rows (without it two rows decode plain, as three or more do);
`mtp-rows` (since 2026-12-08) takes rounds of two or more rows in their place (the table's row);
`free-cache-resume` is prefill calls, taps and resumes off the prefill-chunk grid, sibling
coalescing off it, and endpoints and blocks holding decode-computed state; `preemption` as above.
Without it the exact route taps, coalesces and resumes only on the prefill-chunk grid, so a resumed
prefill runs the cold prefill's calls. Until 2026-10-27 it used the 16-token GDN grid, assuming every
prefill route width-invariant; several are not (GDN: the decode update at one column, the recurrent
kernel to 15, the chunked kernel from 16; Q8 dense SIMT to 8 columns, MMA tiles beyond; BF16 dense by
width; QSA attention split or unsplit; the hyper-connection mix fused at decode widths), and a resume
at a prompt's end left the cold bits (`infernix_qwen4_resume_cold_real_test`: mean |dlogprob|
0.0011). Width-invariant prefill routes would restore 16-token resumes (planned). Wide calls over one
grid already are: prompts whose calls of 1,024 to 12,288 tokens start on the same grid and end in the
same last call gave the same bits on every Flash-Next configuration and KV format
(`infernix_qwen4_prefill_width_real_test`, 2026-10-31; design, the prefill chunk fit).
Its kernel path `q8-sliced-k` (below) couples requests too: its routes depend on the round's width;
so does `ggml-bf16-prefill`, whose routes depend on a prompt's call boundaries and MoE grouping.

**Evidence** (2026-10-14, RTX 5090, CUDA 13.4; official 27B NVFP4 and Qwen3.8-Flash-Next NVIDIA
NVFP4 Dense8; 1,024 segments of the decode corpus, 65,536 forced positions per route). Each
configuration was first shown request-invariant on 96 segments (the exact route bit-identical at
concurrency 8 with a four-lane pool, under DFlash2 with n-gram copies at 4, or Flash-Next MTP at 2,
and resuming from a warm request), so its one exact run is every arm's default. The arms ran
jointly, each with every path that acts there: **plain**, concurrency 8 with a four-lane pool
(`batched-decode`, `batch-split-attention`, and `preemption`, which acted only in its own arm
below); **spec**,
DFlash2 with 7 drafts and n-gram copies at concurrency 4 (adding `adaptive-speculation`;
Flash-Next: MTP with 4 drafts at concurrency 2); **cache**, each segment resuming at 3,000 tokens
from a warm request, its whole prompt for shorter ones, so off the chunk grid or from its endpoint
(adding `free-cache-resume`; 1,023,000 prompt tokens reused per run). Bounds are one-sided 95 %:

| Model, KV | Arm | TV excess (bound) / budget | Top-1 excess, points (bound) / budget | KL excess / cap |
|---|---|---|---|---|
| 27B, INT8 | plain | -1.7e-4 (3.3e-4) / 2.4e-3 | -0.06 (0.05) / 0.22 | -1.2e-3 / 8.6e-3 |
| 27B, INT8 | spec | -2.1e-4 (3.3e-4) / 2.4e-3 | -0.10 (0.01) / 0.22 | -1.3e-3 / 8.6e-3 |
| 27B, INT8 | cache | -2.0e-4 (3.6e-4) / 2.4e-3 | -0.10 (0.01) / 0.22 | -3.0e-3 / 8.6e-3 |
| 27B, NVFP4 | plain | 2.5e-4 (5.8e-4) / 2.9e-3 | +0.09 (0.19) / 0.28 | 1.3e-3 / 8.8e-3 |
| 27B, NVFP4 | spec | 2.3e-4 (5.5e-4) / 2.9e-3 | +0.13 (0.23) / 0.28 | 1.7e-3 / 8.8e-3 |
| 27B, NVFP4 | cache | 6.5e-5 (5.4e-4) / 2.9e-3 | +0.01 (0.12) / 0.28 | 2.6e-4 / 8.8e-3 |
| 27B, K8V4 | plain | 3.2e-4 (6.8e-4) / 2.7e-3 | -0.04 (0.07) / 0.26 | 3.7e-3 / 8.2e-3 |
| 27B, K8V4 | spec | 2.5e-4 (6.3e-4) / 2.7e-3 | -0.05 (0.07) / 0.26 | 2.0e-3 / 8.2e-3 |
| 27B, K8V4 | cache | 5.8e-4 (1.0e-3) / 2.7e-3 | -0.08 (0.04) / 0.26 | 4.0e-3 / 8.2e-3 |
| 27B, K4V2 | plain | 3.1e-4 (6.9e-4) / 2.6e-3 | -0.09 (0.02) / 0.24 | -1.2e-3 / 8.9e-3 |
| 27B, K4V2 | spec | 2.2e-4 (5.8e-4) / 2.6e-3 | -0.08 (0.02) / 0.24 | -1.5e-3 / 8.9e-3 |
| 27B, K4V2 | cache | 1.1e-4 (4.2e-4) / 2.6e-3 | -0.00 (0.10) / 0.24 | -4.5e-3 / 8.9e-3 |
| Flash-Next, INT8 | plain | 0 (identical: nothing preempted) / 5.0e-3 | 0 / 0.50 | 0 / 2.1e-2 |
| Flash-Next, INT8 | spec | 6.0e-5 (1.1e-4) / 5.0e-3 | +0.01 (0.01) / 0.50 | 1.0e-4 / 2.1e-2 |
| Flash-Next, INT8 | cache | 3.4e-4 (1.0e-3) / 5.0e-3 | +0.08 (0.20) / 0.50 | 1.5e-3 / 2.1e-2 |

**Preemption** has its own arm, since the four-lane pool never ran short: concurrency 8 with a
two-lane pool (16,640 tokens), jointly with `batched-decode` and `batch-split-attention`. On the 27B
every fast run paused and replayed (342 preemptions; 1,115,648 tokens replayed on INT8), the exact
route stayed bit-identical to its plain run under the same pool, and every criterion passes:

| 27B, KV | TV excess (bound) / budget | Top-1 excess, points (bound) / budget | KL excess / cap | p99.9 KL ratio |
|---|---|---|---|---|
| INT8 | -1.3e-4 (3.9e-4) / 2.4e-3 | -0.07 (0.04) / 0.22 | -3.1e-3 / 8.6e-3 | 0.93 |
| NVFP4 | 2.3e-5 (3.4e-4) / 2.9e-3 | +0.05 (0.16) / 0.28 | 2.5e-3 / 8.8e-3 | 1.19 |
| K8V4 | -6.3e-5 (2.7e-4) / 2.7e-3 | -0.09 (0.01) / 0.26 | -4.3e-4 / 8.2e-3 | 1.07 |
| K4V2 | 1.5e-4 (4.7e-4) / 2.6e-3 | -0.04 (0.06) / 0.24 | 1.2e-4 / 8.9e-3 | 1.08 |

Flash-Next's run under the same pool never preempted: it binds a request's whole prompt plus one
round, so only decode growth can run short, and 64 forced tokens rarely need a page. Its arm makes a
shortage certain instead: every prompt 8,200 tokens (a binding takes 129 pages and decode crosses
into a 130th), a 388-page pool (three bindings and one spare page) at concurrency 8, 256 segments
(16,384 forced positions per route). The fast run paused 96 times and replayed 792,480 tokens; the
exact run, holding whole extents, never paused. It passes: TV excess -8.7e-5 (bound 1.0e-4) against
5.0e-3, top-1 -0.04 points (bound 0.05) against 0.50, KL excess 3.7e-5 against a 1.9e-2 cap, p99.9 KL
ratio 0.93.

**Flash-Next on the other KV formats** (2026-10-16, RTX 5090, CUDA 13.4, NVIDIA NVFP4 Dense8, 256
segments, the single budgets of 2026-10-16). Two arms per format, each fast run with the format's qualified
kernel paths. **Joint**: MTP with 4 drafts at concurrency 2, every segment resuming at 3,000 tokens
(its whole prompt for shorter ones) from a warm request (`adaptive-speculation`,
`free-cache-resume`, `preemption`; 255,000 prompt tokens reused per run), against one plain exact
run at concurrency 8, the format's default for every arm (the exact route is request-invariant).
**Preemption increment**: the forced-preemption arm above, with the qualified paths alone in the
default role (6.1). Bounds are one-sided 95 %:

| KV | Arm | TV excess (bound) / 4.0e-3 | Top-1 excess, points (bound) / 0.50 | KL excess / 1.0e-2 | NLL excess / 1.0e-2 | p99.9 KL ratio / 1.25 | Verdict |
|---|---|---|---|---|---|---|---|
| BF16 | joint | -2.3e-4 (6.1e-4) | -0.17 (0.18) | -1.2e-4 | -2.2e-3 | 0.97 | pass |
| BF16 | preemption increment | -2.9e-4 (1.9e-4) | -0.16 (0.07) | -8.0e-4 | 2.0e-3 | 0.93 | pass |
| FP8 | joint | -6.9e-5 (7.2e-4) | +0.45 (**0.83**) | -1.4e-4 | -4.3e-3 | 1.08 | **fails** |
| FP8 | preemption increment | -3.7e-4 (1.9e-4) | -0.12 (0.13) | -8.1e-4 | -1.6e-3 | 0.95 | pass |
| NVFP4 | joint | 6.4e-4 (1.5e-3) | +0.01 (0.39) | 6.9e-4 | -1.2e-3 | 1.03 | pass |
| NVFP4 | preemption increment | 1.9e-4 (7.7e-4) | +0.04 (0.28) | -5.6e-4 | -4.9e-4 | 0.96 | pass |
| K8V4 | joint | 3.8e-4 (1.2e-3) | +0.09 (**0.51**) | 1.1e-3 | 1.7e-4 | **1.33** | **fails** |
| K8V4 | preemption increment | 4.3e-4 (9.4e-4) | -0.08 (0.16) | 1.7e-5 | 3.0e-3 | 0.98 | pass |
| VQ2 | joint | 1.4e-4 (8.3e-4) | -0.02 (0.36) | 5.3e-4 | 7.0e-4 | 1.23 | pass |
| VQ2 | preemption increment | -3.7e-5 (4.8e-4) | -0.01 (0.22) | 1.2e-3 | 9.9e-5 | 1.07 | pass |
| K4V2 | joint | -1.8e-4 (5.7e-4) | +0.10 (0.46) | 5.0e-5 | -2.7e-3 | 1.02 | pass |
| K4V2 | preemption increment | 3.6e-4 (8.2e-4) | -0.08 (0.13) | 1.1e-3 | 4.4e-4 | 1.03 | pass |

Every prompt-length bucket passes. At 256 segments `adaptive-speculation` and `free-cache-resume`
pass on BF16, NVFP4, VQ2 and K4V2 and fail narrowly on FP8 and K8V4; `preemption` (which acts only
in its own arm) passes on all six. The joint fast run also holds the format's kernel paths, whose
decode was gated on BF16 and NVFP4 only. Attribution
(2026-10-16, the joint arm's conditions, 256 segments; top-1 in points, bound in parentheses):

| KV | Run | TV excess (bound) | Top-1 excess (bound) / 0.50 | p99.9 KL ratio / 1.25 | Verdict |
|---|---|---|---|---|---|
| FP8 | kernel paths alone vs exact | -4.5e-5 (7.7e-4) | +0.26 (**0.69**) | 1.08 | fails |
| FP8 | `qsa-prepare-fused` alone vs exact | -2.7e-4 (4.9e-4) | +0.12 (**0.56**) | 0.94 | fails |
| FP8 | coupling paths over the kernel paths | -2.4e-5 (7.8e-4) | +0.18 (**0.55**) | 1.00 | fails |
| K8V4 | kernel paths alone vs exact | -1.3e-4 (6.9e-4) | -0.09 (0.32) | **1.36** | fails |
| K8V4 | `qsa-prepare-fused` alone vs exact | 8.9e-4 (1.8e-3) | +0.34 (**0.75**) | **1.36** | fails |
| K8V4 | coupling paths over the kernel paths | 5.1e-4 (1.2e-3) | +0.18 (**0.54**) | 0.98 | fails |

KL and NLL pass everywhere. The kernel paths, registered on FP8 and K8V4 from prefill and from
decode on BF16 and NVFP4 only, fail their first decode measurement on these formats, through
`qsa-prepare-fused`, which has its own kernel per KV format; the coupling paths' increment fails
top-1 narrowly on both. At 256 segments the top-1 bound sits 0.35-0.44 points above its estimate on
every format, so these are small positive estimates (+0.12 to +0.34) that the sample cannot clear.
`qsa-prepare-fused`'s own decode gate at 1,024 segments (plain at concurrency 8, the shared INT8
coupling reference) settles it: it passes on FP8 (TV bound -2.5e-5, top-1 bound -0.002 points, KL
excess -5.3e-3, NLL -1.8e-2, p99.9 ratio 0.94) and K8V4 (TV bound 6.2e-5, top-1 bound 0.14 points,
KL -2.7e-3, NLL -9.4e-3, p99.9 ratio 1.10), so its registrations stand. The exact route gives the
same bits under MTP at concurrency 2 as plain at concurrency 8 on FP8 and K8V4 too (96 segments).
The joint arm at 1,024 segments (2026-10-17, against those exact runs; 1,023,000 prompt tokens
reused per run) passes on both formats, every excess estimate negative: FP8 TV bound 8.9e-4, top-1
bound 0.075 points, p99.9 ratio 1.04; K8V4 TV bound -3.6e-4, top-1 bound 0.10 points, p99.9 ratio
1.05. `adaptive-speculation` and `free-cache-resume` are qualified on FP8 and K8V4 by this
verdict, which replaces the 256-segment one. Before the increment rule, the BF16 forced-preemption arm against the exact route failed
(TV bound 4.57e-3, KL excess 1.23e-2, p99.9 ratio 1.63), and the kernel paths alone failed it the same
way; its exact route was bit-identical with and without the short pool and across reruns (6.1).

**Flash-Next IQ3_S, FP8, recipe A and recipe C** (2026-10-17/18, the kernel rule of 6.1 item 2).
On IQ3_S (GSQ-RCO IQ3_S) and FP8 (the official FP8 import) the prefix-cache and preemption real
tests pass on the exact route with the candidates (bit-level resume and Replay equivalences), and
one INT8 joint decode gate each (MTP 4 at concurrency 2, every segment resuming from a warm
3,000-token entry, 256 segments, `adaptive-speculation` + `free-cache-resume` + `preemption`)
passes; the other formats take Dense8's per-format verdicts above:

| Artifact | TV excess (bound) / 4.0e-3 | Top-1 excess, points (bound) / 0.50 | KL excess / 1.0e-2 | NLL excess / 1.0e-2 | p99.9 KL ratio / 1.25 |
|---|---|---|---|---|---|
| IQ3_S | 4.4e-4 (6.4e-4) | -0.03 (0.09) | 2.4e-4 | -9.6e-5 | 1.12 |
| FP8 | 3.7e-4 (5.6e-4) | +0.13 (0.26) | 1.2e-4 | 7.6e-4 | 1.02 |

Speed, each path alone against the exact route (INT8 KV, `infernix-serve`, MTP `auto`, ABBA):
- `free-cache-resume` (three conversations, time to each second turn's first token): IQ3_S
  1.65-1.67 and 0.66 s -> 0.10-0.12 s for the second and third (the first, 1.66 s, is cold in both
  arms), FP8 3.8-5.7 s -> 0.26-0.51 s.
- `adaptive-speculation` (two concurrent requests): IQ3_S 160 -> 200 tok/s (+25 %), every run
  ahead; FP8, whose SSD-bound decode varies run to run, over three ABBA blocks of 2 + 2 runs:
  +2.6, +3.8 and +7.3 % (37.4 -> 39.2 tok/s overall), every block ahead.
- `preemption`: with four requests that run to their 512-token limit under a 1,280-token pool it
  costs IQ3_S 3.0 % (158.4 -> 153.5 tok/s, every run behind; Replay redoes work) and FP8 is mixed.
  Where it acts in practice, eight brief requests asking for 4,096 tokens each under an
  8,192-token pool (the exact route holds whole extents and admits about two at once): IQ3_S 118.1
  -> 131.3 tok/s (+11.3 %), FP8 26.7 -> 28.3 (+5.9 %), every run ahead. It is registered for that
  regime, which agent clients produce (`max_tokens` 64,000 on short turns).

Recipe A (BF16 dense, 4-bit experts) is registered for the three coupling paths and sampled drafts
without runs of its own, at the owner's request (2026-10-18): `free-cache-resume` takes FP8's timing
(the same dense kernels), `adaptive-speculation` Dense8's and IQ3_S's (4-bit experts streamed as
Dense8's), `preemption` IQ3_S's and FP8's, and the quality verdicts Dense8's. Its exact-route
equivalences were not run on the artifact.

Dense8 at 16-bit expert activations (Q8 dense, 16-bit experts: NVIDIA's W4A4 banks loaded as 16-bit
banks under `--a16-activations`, and `--a8-activations`, which takes its 8-bit route from there) is
registered for Dense8's paths (`adaptive-speculation`, `dflash2-pairs`, `free-cache-resume`,
`preemption`, `sampled-mtp-drafts`, `q8-sliced-k`, `gdn-conv-fused`, `qsa-prepare-fused`) by the
kernel rule (6.1, item 2), without runs of its own (2026-10-31): those paths change only the dense,
attention, GDN and scheduling kernels, which are Dense8's at either expert precision, and the experts'
W4A16 kernels are the ones recipe C and FP4-Local qualified. Without these entries the options dropped
every path: the agentic replay reused 63 % of prompt tokens from the cache instead of 84 % (no endpoint
snapshots) and decoded 21 % fewer rounds a second. Recipe C first failed (2026-10-18): its real tests
diverged on the exact route at token 29 (a resumed request against a cold one, and concurrent
against solo), so its exact route was not request-invariant, and its joint gate failed the p99.9 KL
ratio (1.33) against the 16-bit reference. A bisect (2026-10-20, plain decode at
one request, INT8 KV, two identical runs of 48 forced segments per arm) found its plain decode
nondeterministic: 5-9 segments differed while the shared expert ran beside a forked expert call's
staged pass, and none when the shared expert waited for that pass, ran before the routed experts or
ran with no fork, the three bit-identical to each other. Landing, promotions, the CPU-served misses
and L1-cached job records were not the cause (each switched off left 8-33 differing). The shared
expert first waited for the staged pass (which hid the race). The cause (found 2026-10-20 with the
FP4-Local session and tile-ai/tilelang #3529): the shared expert's FP8 A16 GEMM refilled its
shared-memory stages with TMA, and its consumer warps released a stage after `ldmatrix` and
`ld.shared` reads without `fence.proxy.async`, so with the staged pass's kernels on the same SMs a
refill could overwrite a stage still being read; `infernix_fp8_moe_overlap_test` reproduces it
(recipe C's FP8 [1280,2560] and [2560,640] beside staged W4A16 and W4A4 calls: the old kernel
fails, so does the TMA producer without the fence, the fenced one and a cp.async producer pass),
and every other TMA-fed route (BF16 A16, FP8 A8, FP8 A8 pair, NVFP4 A4) now fences: in the same
harness the unfenced FP8 A8 route differed in 7-147 of 200 overlapped calls and the fenced one in
none (`infernix_tma_moe_overlap_test`), while the unfenced BF16 A16, pair and NVFP4 A4 routes never
differed there. The producer now stages with
cp.async (the consumer and every output bit unchanged), and the wait is gone. Without it (48 forced
segments, INT8 KV) recipe C is bit-identical between two runs at one request and at eight, at one,
four and eight requests, MTP at one and four, from a warm 3,072-token prefix at a 1,024-token
chunk, and with the waiting build; the unfenced TMA producer differs in 6 of 48 segments between two
identical runs, the fenced one in none. Before that, with the wait, the exact-route audit (96 forced segments, INT8 KV) finds no
segment differing between two identical runs at one request, at four requests, under a
16,384-token KV pool at four requests, or between MTP at one and four requests. At eight requests
(48 segments, INT8 KV, the same ordering), two identical runs agree with each other and with one
request on recipe C, IQ3_S and the FP8 import; on recipe C and IQ3_S so do runs with the shared expert
on the main stream or before the routed experts. (`infernix_decode_quality_forced` now waits up to an
hour for admission: the FP8 import's prefills read about 100 GiB from the SSD expert tier, and its
eight-request runs had expired at the default 30 s.) The first warm-prefix arm proved nothing: the
exact route resumes only at prefill-chunk boundaries, and with the tool's 4,096-token chunk no
3,000- or 3,072-token prefix, nor any 512- or 2,048-token prompt, held one (`reused_prompt_tokens`
0). At a 1,024-token chunk for both runs, a warm 3,072-token prefix is reused (49,152 tokens over the
16 long segments) and no segment differs from the cold run, which itself equals the 4,096-token-chunk
run. With the fence (2026-10-21) its prefix-cache and preemption real tests pass with the candidates,
and the INT8 joint decode gate (MTP 4 at concurrency 2, every segment resuming from a warm
3,000-token entry, 255,000 prompt tokens reused per run, 256 segments, precise reference, floor TV
0.037) passes: TV excess 8.4e-4 (bound 1.2e-3), top-1 +0.07 points (bound 0.31), KL 3.4e-4, NLL
3.8e-4, p99.9 KL ratio 0.81, every prompt bucket within its budget. No fast run preempted, so
`preemption` rests on the preemption real test's Replay equivalence and the kernel rule (6.1, item 2:
Replay runs the exact route's own prefill kernels), as on IQ3_S and FP8; no forced-preemption
increment arm was run on recipe C. The three coupling paths are registered on every format, the other
formats taking Dense8's verdicts. Speed, `adaptive-speculation` alone against the exact route (two
concurrent requests, INT8 KV, MTP `auto`, 512 tokens each, `infernix-serve`, ABBA): 114.3 / 114.1 ->
118.6 / 118.6 tok/s (+3.8 %), every run ahead; `free-cache-resume` takes FP8's timing and
`preemption` IQ3_S's and FP8's (6.1, item 4).

NVIDIA FP4-Local (MXFP8 dense, 2026-10-20/21): after the TMA proxy-fence fix (design §6.1.2) its exact
route is deterministic and request-invariant alone and at eight concurrent requests (BF16 KV, 48
segments), and the prefix-cache and preemption real tests pass with the candidates at both expert
activation precisions. One INT8 joint decode gate per expert activation precision, as IQ3_S's and
FP8's (MTP 4 at concurrency 2, every segment resuming from a warm 3,072-token entry, a 9,728-token
pool, 256 segments; fast role the coupling paths with the configuration's qualified paths,
`expert-a4-residual` at 16 bits):

| Expert activations | Reference | TV excess (bound) / 4.0e-3 | Top-1 excess, points (bound) / 0.50 | KL excess / 1.0e-2 | NLL excess / 1.0e-2 | p99.9 KL ratio / 1.25 | Verdict |
|---|---|---|---|---|---|---|---|
| 4-bit | 16-bit | 6.0e-6 (2.0e-5) | +0.01 (0.03) | -6.1e-6 | -1.3e-4 | 1.00 | pass |
| 16-bit | 16-bit | 1.2e-3 (1.6e-3) | +0.13 (0.35) | 4.4e-4 | -9.0e-4 | **1.27** | fails |
| 16-bit | precise | 4.8e-4 (8.3e-4) | 0.00 (0.22) | 2.2e-4 | -9.0e-4 | 1.16 | pass |

The 4-bit pass, against the 16-bit reference with a nonzero floor (TV 0.070), stands. Against that
reference the 16-bit cell failed only its tail ratio, not one outlier: each route's 24 largest KLs
lay in 23 segments, the ratio was 1.31 and 1.19 on alternate halves of the segments, and it came from
the 512-token prompts (1.47; 2,048: 1.12; 8,192: 0.97). Against the precise reference (floor TV
0.033, KL 7.0e-3) it passes, so the 1,024-segment run approved for it was not needed. No fast run
preempted (the pool left about 800 tokens beside an 8,320-token lane), so `preemption` is decided by
its forced-preemption increment (6.1; INT8 KV, precise reference, 2026-10-21), which passes at both
precisions: each fast run paused 96 times and replayed 792,480 tokens, the default runs never paused;
16-bit TV excess 4.8e-5 (bound 1.5e-4), top-1 +0.02 points (0.07), KL 9.7e-5, NLL -3.2e-4, p99.9 ratio
1.00 (floor TV 0.038); 4-bit TV -6.8e-6 (1.7e-4), top-1 -0.04 points (0.04), KL -1.8e-4, NLL -5.1e-5,
p99.9 ratio 1.00 (floor TV 0.074). The three coupling paths are registered at both precisions on every
format, the other formats taking Dense8's verdicts (6.1, item 2). Speed,
`adaptive-speculation` alone against the exact route (two concurrent requests, INT8 KV, MTP `auto`,
256 tokens, ABBA): 16-bit 84.0 / 84.1 -> 125.7 / 126.1 tok/s (+49.8 %), 4-bit 125.6 / 125.3 -> 162.1 /
162.2 (+29.3 %), every run ahead; `free-cache-resume` takes FP8's timing and `preemption` IQ3_S's and
FP8's (6.1, item 4: the same mechanisms, prefill not repeated and requests admitted under a short
pool).

Every prompt-length bucket and p99.9 KL ratio passes too (largest ratio 1.13, 27B K8V4 spec). The
closest bound is 27B NVFP4 spec's top-1 at 82 % of its budget. Speed (official 27B, INT8 KV, 2,048
prompt, 256 output tokens, three rounds; the qualified set against the exact route): plain decode
81.83 vs 73.17 tok/s at one request (+11.8 %), +11.0 % at two, +6.9 % at four and +0.3 % at eight
(the 4- and 8-bit activations the old route used there are not qualified); DFlash2 with n-gram
copies 853 vs 523 tok/s at two requests (+63 %) and 583 vs 329 at four (+77 %). VQ2, BF16 and
FP8 KV were qualified later (below).

**The groupwise 27B's and the 35B-A3B's request-coupling paths** (2026-10-22, RTX 5090, CUDA 13; against
the lossless decode references, 256 segments). Once their reproducible routes became request-invariant,
each coupling path was timed alone against the default route (ABBA, serve scenarios; a path is gated when
faster in both pairs somewhere and slower in both nowhere): `free-cache-resume` second-turn time to first
token -95.6 % (groupwise 27B) and -58.8 % (35B), `preemption` aggregate throughput under a short pool
+203 % and +109 %, `adaptive-speculation` +1.18 % (groupwise, MTP; DFlash2 +0.52 %, mixed) and +7.96 %
(35B, MTP). `batched-decode` and `batch-split-attention` were mixed or behind (groupwise plain decode
+12.8 % at one request but -7.1 % prefill and -19.1 % decode at four requests), so they are not gated.
The three paths were gated jointly (concurrency 4, prefix reuse with 3,000 warm tokens, a 16,640-token
pool so the fast run preempts, groupwise DFlash2 with n-gram copies, 35B MTP; the reproducible route as the
default arm): INT8 KV TV excess 1.07e-4 (groupwise, p99.9 ratio 1.15) and 8.6e-5 (35B). On the other six
formats both pass (`.local/gpu-queue/stage2a`): the largest TV excess bound 5.7e-4 (35B NVFP4; groupwise at
most 1.4e-4), the largest top-1 bound 0.24 points (35B BF16; groupwise 0.22, VQ2), p99.9 ratios 0.87-1.12;
every fast run preempted (21-28 times) and resumed 192,000 prompt tokens from the prefix cache. The three
paths are registered for both artifacts on every format.

**`single-column-decode`** (2026-10-22, RTX 5090, CUDA 13): `batched-decode`'s routes in one-column rounds
only, since `batched-decode` itself was +12.8 % at one request but -19.1 % at four on the groupwise 27B.
`batched-decode`'s apparent -7.1 % prefill was no prefill work: nsys traces show the same 747 prefill
kernels in both routes, with the three compute-bound weight GEMMs uniformly slower after the faster decode.
Timed alone against the default route (ABBA, INT8 KV, pp512 + tg512, three repetitions): groupwise 27B
decode +14.5 % at one request and +0.05 % at four, end to end +13.9 % and +0.06 % (ahead in both pairs).
Its prefill (-6.4 % at one request, -0.4 % at four) follows the board's power limit (517.5 W): sampled
clocks put the faster decode at 513-515 W with the SM clock power-capped near 2,470 MHz (the default route
decodes at ~480 W near 2,880 MHz), and the next prefill starts at that clock. 35B-A3B: +0.55 % at one
request but -1.0 % at four (both pairs, unexplained; its decode never reached the power cap), so it is not
registered there. Gated on the groupwise 27B per KV format on plain one-request decode (every round one
column, the path's whole effect), 256 segments, against the lossless decode reference, with the
reproducible route as the base arm (INT8 the stored plain arm; the other six new plain runs, each
bit-identical to step 2a's n-gram joint base runs): all seven pass, the largest TV excess bound 1.65e-4
(NVFP4), the largest top-1 bound 0.16 points (VQ2), p99.9 ratios 0.84-1.13 (K4V2 the highest). Registered
for the groupwise 27B on every format.

**`batched-a4-residual-decode`** (2026-10-14, the same artifact, corpus and arms): two NVFP4 terms
per column, from 9 columns in the MLP. Its op error against the 16-bit oracle is 0.9 % relative L2
on the [5120, 17408] down projection (one-term A4 6-12 %, A16 0.16 %); the gate/up suite's tiny
activations put its second term's scales near E4M3's subnormal range, so its error there (1.6-2.2 %)
does not fall with a third term. The plain arm never reaches 9 columns, so it also re-qualifies
`batched-decode` after its [5120, 17408] down tile changed (8 K-warps at 5-16 columns, 35.6-51.8
against 41.6-60.8 us). That tile is `batched-decode`'s own route (`ops::LinearRoutes::WideDownTile`,
decode and verification rounds only): until 2026-10-18 it also served exact-route prefill calls of
5-16 columns, an unqualified exact-route numerics change since `4fe28055`, and those now run the
release's 4 K-warp tiles again. Every arm passes, jointly with the paths above:

| 27B, KV | Arm | TV excess (bound) / budget | Top-1 excess, points (bound) / budget | KL excess / cap |
|---|---|---|---|---|
| INT8 | plain | -2.2e-4 (3.1e-4) / 2.4e-3 | -0.10 (0.01) / 0.22 | -9.1e-4 / 8.6e-3 |
| INT8 | spec | 4.2e-5 (5.2e-4) / 2.4e-3 | -0.04 (0.06) / 0.22 | -8.3e-4 / 8.6e-3 |
| NVFP4 | plain | 2.3e-4 (5.5e-4) / 2.9e-3 | +0.09 (0.19) / 0.28 | 1.1e-3 / 8.8e-3 |
| NVFP4 | spec | 4.7e-4 (7.8e-4) / 2.9e-3 | +0.12 (0.22) / 0.28 | 2.1e-3 / 8.8e-3 |
| K8V4 | plain | 2.6e-4 (6.3e-4) / 2.7e-3 | -0.04 (0.07) / 0.26 | 2.8e-3 / 8.2e-3 |
| K8V4 | spec | 4.9e-4 (8.5e-4) / 2.7e-3 | +0.01 (0.13) / 0.26 | 2.8e-3 / 8.2e-3 |
| K4V2 | plain | 2.4e-4 (6.0e-4) / 2.6e-3 | -0.08 (0.03) / 0.24 | -1.8e-3 / 8.9e-3 |
| K4V2 | spec | 4.4e-4 (8.1e-4) / 2.6e-3 | -0.08 (0.02) / 0.24 | -1.2e-3 / 8.9e-3 |

Against the spec arms without it, the residual route adds about 2.5e-4 TV excess (a tenth of the
budget). Speed (INT8 KV, as above, the qualified set with and without it; the old route's 4- and
8-bit activations for reference): plain decode at eight requests 70.3 tok/s either way (64.7 before
the down tile, 72.6 on the old route); DFlash2 with n-gram copies 1,787 vs 1,280 tok/s at one request
(+40 %), 1,217 vs 852 at two (+43 %) and 887 vs 604 at four (+47 %), against the old route's 1,995,
1,650 and 1,286. Three terms ran 1,696, 1,074 and 783 and were not needed.

**The recommended 27B's other projections** (2026-12-22, NVIDIA's NVFP4-QAD, INT8 KV, DFlash2, RTX 5090). It stores 38 layers' GDN
input and output projections and the head in NVFP4; until then these ran 16-bit activations in wide rounds, as the path had kernels for the
MLP only. (The other 26 layers' FP8 projections take one 8-bit term there, `batched-a8-decode`.) The rule written before the run: decoding at four
lanes keeps its mean KL from the model computed exactly within 10 % and its top-1 agreement within 0.5 points, and real decoding is faster
at two, four and eight lanes and no slower at one. KL 0.02375 → 0.02393 and 0.02411, top-1 94.7 % → 94.6 and 94.7 % (two runs with it: which rows share a round changes from run to run).
Greedy decoding of 64 texts, against the same build without the change: +3.0 % at one lane, +4.9 % at two, +19.0 % at four and +24.2 % at eight; the time a
round takes fell by 1.3, 5.6, 16.4 and 17.7 %. Over the first 16 of the texts alone it was +1.3, -0.2, +18.8 and +27.8 %: the change moves which words
are written, so one text's rate can go either way. At four lanes the mixers gave 14.9 % and the head 3.7 %.

**`batched-a8-residual-decode`** (2026-10-15, the same artifact, corpus and arms): two E4M3 terms
per column in the FP8 attention and GDN input projections from 17 columns (the official 27B's MLP
is NVFP4, and its output projections keep 16-bit activations). Its op error is 0.14-0.22 % relative
L2 against the FP64 oracle (one-term A8 2.5-2.8 %). It passed under the KV-independent rule
(6.1), jointly with every path above: on INT8 the plain arm never reaches 17 columns (its verdict
is the qualified arm's to the bit), and the spec arm adds 2.2e-5 TV and 6.2e-5 KL excess; NVFP4
KV, the format with least headroom, passes its spec arm with the closest margin of any registered
path; K8V4 and K4V2 are registered by their qualified bounds plus the INT8 increment (closest: K8V4
spec top-1, 1.28e-3 of 2.65e-3):

| 27B, KV | Arm | TV excess (bound) / budget | Top-1 excess, points (bound) / budget | KL excess / cap |
|---|---|---|---|---|
| INT8 | plain | -2.2e-4 (3.1e-4) / 2.4e-3 | -0.10 (0.01) / 0.22 | -9.1e-4 / 8.6e-3 |
| INT8 | spec | 6.4e-5 (5.6e-4) / 2.4e-3 | -0.07 (0.04) / 0.22 | -7.7e-4 / 8.6e-3 |
| NVFP4 | spec | 4.4e-4 (7.5e-4) / 2.9e-3 | +0.14 (0.24) / 0.28 | 2.3e-3 / 8.8e-3 |

The same change retiled the two-term NVFP4 kernels above 32 columns without changing their
arithmetic (each output's K order is the tile's; op error identical at every width): gate/up
takes one token tile per round to 128 columns (64x128 to 64, 96x128 to 96, single-stage 128x128
to 128; 74, 95-101 and 134-138 us against 85, 138-142 and 144 us), and the [5120, 17408] down
projection keeps 32-token tiles to 64 columns (44-46 against 59-63 us). Speed (INT8 KV, 2,048
prompt, 256 output tokens, three rounds; DFlash2 with n-gram copies at one, two and four requests,
and plain decode at eight): the retiled qualified set ran 1,788, 1,288 and 922 tok/s and 70.4
(1,787, 1,217, 887 and 70.3 before); with two-term A8 1,915, 1,548 and 1,034 and 70.4, against the
old route's 1,995, 1,650, 1,286 and 72.6 (-4.0, -6.2, -19.6 and -3.0 %).

**Rejected** (2026-10-15): one-term A4 gate/up beside two-term down, with "four over six" block
scales (each 16-value block keeps the better of its max-to-6 and max-to-4 encodings). The scale
choice halves one-term op error (gate/up 9.8 to 5.0 %, down 7-9 to 5-7 % relative L2), and the mix
ran 1,944, 1,575 and 1,109 tok/s with two-term A8 (+1.5, +1.7 and +7.2 %), but it fails the INT8
spec arm: TV excess 1.14e-2 (bound 1.20e-2) against 2.4e-3 and top-1 +1.17 points against 0.22,
about two thirds of what one-term A4 in the whole MLP adds.

**What else was tried for wide rounds** (2026-10-15, the same artifact):
- Two-term NVFP4 MMA tiles at 65-128 columns with 32x64 warp tiles (one weight fragment feeding
  both terms of two token fragments), with 128-wide K stages three deep, or with both: none beat
  the tiles above by more than 2 % (gate/up 129.6-136.4 against 131.7-135.8 us at 97-128 columns,
  slower at 65-96; down no faster).
- The warp-specialized TMA route with two activation planes (three 128-K stages over one
  128-token tile, which the MMA tile's shared memory held one of) takes gate/up at 97-128
  columns: 101-103 against 128-138 us, with identical op error at every width (the same K order
  per output). DFlash2 with n-gram copies ran 1,051 against 1,025 tok/s at four requests (+2.5 %,
  within one run-to-run standard deviation of 28-30) and 1,534 against 1,538 at two.
- Two-term FP8 input projections take 32x128 tiles at 65-104 columns (attention: 58-62 against
  78-83 us at 65-96, 89-91 against 105 at 97-104) and at 65-96 (GDN: 87-91 against 91-99), with
  identical op error at every width. End to end nothing measurable changed at two and four
  requests (1,551 and 1,037 against 1,548 and 1,034 tok/s; their rounds are rarely that wide).
- A per-token activation scale for one-term A4 (no clipping, the widest E4M3 range). On real
  activations (DFlash2 with n-gram copies, four requests) the artifact's static scale leaves no
  block subnormal and clips 0.046 % of gate/up blocks (all but five by at most 2x) and 0.001 % of
  down blocks. Removing the clipping with a 4x or 16x wider static range moves one-term A4's INT8
  spec TV excess from 1.73e-2 to 1.72e-2 and 1.68e-2 and its top-1 excess from +2.02 to +1.92 and
  +1.86 points, against 2.4e-3 and 0.22: one-term's failure is the 4-bit grid itself, so the
  per-token scale was not built.

**VQ2 KV** (2026-10-15, the same artifact, corpus and arms; 1,024 segments): the exact route is
request-invariant there (96 segments bit-identical at concurrency 8, under DFlash2 with n-gram
copies at 4, resuming from a warm request, and under the two-lane pool), and every path that acts
passes jointly in each arm (the fast run paused and replayed 342 times in the preemption arm).
Its NLL excess is the largest of any format (2.8-7.4e-3, the cache arm's at 76 % of its budget):

| 27B, VQ2 | TV excess (bound) / budget | Top-1 excess, points (bound) / budget | KL excess / cap | NLL excess / budget |
|---|---|---|---|---|
| plain | 1.6e-4 (5.7e-4) / 3.0e-3 | -0.00 (0.11) / 0.28 | 2.6e-3 / 9.7e-3 | 5.1e-3 / 9.7e-3 |
| spec | 4.7e-4 (9.0e-4) / 3.0e-3 | +0.02 (0.14) / 0.28 | 3.7e-3 / 9.7e-3 | 4.5e-3 / 9.7e-3 |
| cache | 1.1e-4 (4.9e-4) / 3.0e-3 | -0.05 (0.06) / 0.28 | -1.2e-4 / 9.7e-3 | 7.4e-3 / 9.7e-3 |
| preemption | 2.6e-4 (6.8e-4) / 3.0e-3 | -0.04 (0.07) / 0.28 | 1.8e-3 / 9.7e-3 | 2.8e-3 / 9.7e-3 |

**BF16 and FP8 KV** (2026-10-15, the same artifact, corpus and paths), shortened at the user's
request: 512 segments (the first 512 of the same reference; bounds about 1.4 times wider than at
1,024) and no separate plain arm (the preemption arm runs eight requests per round as well). The
exact route is request-invariant on both (96 segments bit-identical under DFlash2 with n-gram
copies at 4, resuming from a warm request, and under the two-lane pool). Every arm passes, but
these formats' low floors make the KL and NLL budgets tight (2.4-2.5e-3), and the cache arm sits
close to them on point estimates whose 95 % bounds exceed the budget (BF16 KL 2.34e-3 of 2.47e-3,
FP8 NLL 2.345e-3 of 2.359e-3) while its TV excess is nil: a 1,024-segment cache arm would settle
whether `free-cache-resume` keeps that margin.

| 27B, KV | Arm | TV excess (bound) / budget | Top-1 excess, points (bound) / budget | KL excess / cap | NLL excess / budget |
|---|---|---|---|---|---|
| BF16 | spec | 1.8e-4 (2.9e-4) / 2.3e-3 | +0.03 (0.11) / 0.21 | 6.0e-5 / 2.5e-3 | 1.0e-3 / 2.5e-3 |
| BF16 | cache | -0.9e-5 (1.8e-4) / 2.3e-3 | +0.03 (0.12) / 0.21 | 2.3e-3 / 2.5e-3 | 2.1e-3 / 2.5e-3 |
| BF16 | preemption | -1.1e-4 (4.4e-5) / 2.3e-3 | -0.04 (0.03) / 0.21 | 3.8e-6 / 2.5e-3 | 3.1e-5 / 2.5e-3 |
| FP8 | spec | 3.0e-4 (4.2e-4) / 2.4e-3 | -0.09 (-0.00) / 0.22 | 2.0e-3 / 2.4e-3 | -7.7e-5 / 2.4e-3 |
| FP8 | cache | -0.0e-5 (1.6e-4) / 2.4e-3 | -0.04 (0.06) / 0.22 | 1.2e-3 / 2.4e-3 | 2.3e-3 / 2.4e-3 |
| FP8 | preemption | -2.2e-5 (9.7e-5) / 2.4e-3 | +0.01 (0.09) / 0.22 | 1.8e-3 / 2.4e-3 | -1.1e-3 / 2.4e-3 |

The preemption arms paused and replayed 85 (BF16) and 170 (FP8) times. With BF16 the default KV
of the CLI and server, the default route now runs the qualified fast paths.

**Qualification.** These act only above one request, so the decode gate runs them with
`--concurrency`, `--kv-tokens` (a short pool), or `--prefix-reuse --warm-tokens` (an off-grid
resume) on both routes. Where a path is not listed, the default route runs its request-invariant
counterpart, which costs decode throughput (27B: 10 % at one request, 6-12 % at two to eight),
prefix-cache reuse (no endpoints, so a conversation's next turn resumes from its last grid tap
and recomputes the previous output, unless the idle-time next-turn prefill already computed it on
the grid, [hybrid prefix cache](hybrid-prefix-cache-spec.md) §7.9) or admission (whole extents held
without `preemption`).

**`decode-split64`: INT8 KV decode attention, 64-key splits.** Measured on 2026-10-13 on an RTX
5090 (CUDA 13.4, Windows).
- **Selected by:** `CausalAttentionExecutionEnvelope::decode_split64` (`make_int8_kv_causal_plan`).
- **Scope:** INT8-G64 KV with 24 query heads (Qwen3.8-27B), single-column rows: plain decode, and
  the MTP drafter's single-column steps. Under speculative decoding those steps change only
  proposals, never output.
- **What changes:** each key split covers at least 64 keys instead of 128, so a short row spreads
  over twice as many CTAs. Only the softmax merge order changes.
- **Op qualification:** 29 cases in `run_int8_decode_split64_cases`:
  - 1 to 32,769 keys around split and tile boundaries, appended and cached, on fragmented pages;
  - an envelope far past the populated keys;
  - graph replay across short and long envelopes;
  - batched decode of up to 8 rows with mixed lengths.

  The worst case uses 8.6 % of the int8-g64 relative-L2 limit and 8.2 % of its gross cap; the
  default schedule's single-column cases reach 31 %.
- **Model-level acceptance** (official 27B NVFP4 artifact, INT8 KV):
  - prefill gate: bit-identical, so it passes trivially;
  - teacher-forced plain decode (KL gate): KL excess −5.6e-4, bound 9.6e-5, against a 1.67e-3
    budget; top-1 excess −0.006 points, bound 0.089, against 0.196; every other criterion passes.
    The NLL gate it first passed (excess −3.7e-4, bound 5.6e-4) was superseded.
- **Speed:** plain decode, INT8 KV, three alternating rounds:

  | Prompt | Default → fast path | Rounds |
  |---|---|---|
  | 512 tokens | 81.76 → 82.06 tok/s, +0.37 % | every round ahead |
  | 4,096 tokens | +0.05 % | unresolved |
  | 16,384 tokens | no change | |

  The attention Op itself takes 16.2 → 13.7 µs at 512 keys and 16.0 → 14.2 µs at 2,048 keys, and
  is unchanged from 4,096. Longer rows already saturate the split target, so they keep their
  partition.
- **Groupwise 27B** (24 heads, 16-bit activations, 2026-10-18): the same kernel at the same shapes,
  so it takes this gate (6.1 item 1); timed on the artifact, +0.25 % at 512-token prompts with every
  run ahead and level at 4,096, so it is registered on INT8 KV.

**`prompt-pv8`: 8-bit P×V in prompt attention.**
- **Selected by:** `CausalAttentionExecutionEnvelope::fast_prompt_pv8`.
- **What changes**, by KV format:
  - INT8 (fast prompt kernel): each row's probabilities, scaled by the V group scale, become 8-bit
    codes per 64-key tile against the exact stored V codes; probabilities below half a code step of
    their tile's largest round to zero.
  - NVFP4 (fast kernel, over more than 768 visible keys) and K8V4: probabilities against each
    tile's own row maximum and decoded V under a per-tile power-of-two shift are rounded to E4M3,
    on block-scaled E4M3 Tensor Cores with FP32 accumulation.
  - K4V2: the VQ prompt kernel's integer form over the tile's INT8 V rows.
- **Op qualification:** each form has its own named criterion in the attention suite
  (`attention_criterion` with 8-bit P×V).
- **History.** Until 2026-10-13 NVFP4, K8V4 and VQ2 KV ran these forms by default, adopted on
  measurements against a BF16-KV reference on a model with 16-bit activations: NVFP4 and K8V4
  within 1.1× FP16 P×V's KL at every context length, VQ2 within 1.03×, all three removing 5-7 % of
  end-to-end long-prompt prefill time (up to a fifth of prompt attention). INT8 doubled FP16's KL
  at 64K context (up to 5 % faster prefill) and K4V2 raised it 1.09× (1.11× at 32-64K; 5.3-7.2 %
  faster at 64K-128K), so those stayed FP16. These measurements predate this policy and do not
  qualify a configuration.
- **Model-level acceptance** (2026-10-13, RTX 5090, CUDA 13.4; official 27B NVFP4 artifact; the
  full prefill protocol: 144 windows, 4.18 million positions per route, chunks of 896,
  1,792, 3,584 and 7,168 tokens). Every prefill criterion passes for every KV format; KL and
  top-1 are excess over the exact route with their one-sided 95 % bounds:

  | KV | Floor KL | KL excess (bound) / budget | Top-1 excess, points (bound) / budget | Corpus NLL excess / cap | p99.9 KL ratio |
  |---|---|---|---|---|---|
  | INT8 | 0.0155 | 2.1e-4 (4.4e-4) / 1.55e-3 | 0.024 (0.046) / 0.43 | 8.9e-4 / 3.9e-3 | 1.019 |
  | NVFP4 | 0.0174 | 4.3e-4 (8.7e-4) / 1.74e-3 | 0.007 (0.027) / 0.47 | −3.2e-4 / 4.4e-3 | 1.018 |
  | K8V4 | 0.0165 | 2.7e-4 (6.4e-4) / 1.65e-3 | −0.001 (0.020) / 0.45 | −4e-6 / 4.1e-3 | 1.024 |
  | VQ2 | 0.0203 | 4.6e-4 (8.6e-4) / 2.03e-3 | 0.020 (0.041) / 0.50 | 1.2e-3 / 5.1e-3 | 1.043 |
  | K4V2 | 0.0169 | 1.2e-4 (3.3e-4) / 1.69e-3 | −0.005 (0.014) / 0.45 | 2.1e-4 / 4.2e-3 | 1.017 |

  The worst bound is half its budget (NVFP4 KL, 0.50; VQ2 0.43). Every context bucket's excess
  is under a fifth of its cap (largest INT8 at 2-4K, 1.1e-3 against 5.8e-3). An earlier partial
  run (INT8 KV, 896 and 3,584 tokens only) gave KL excess 4.7e-5 (bound 3.7e-4).

  NVFP4, K8V4 and K4V2 KV select no decode fast path, and prompt-pv8 changes only prompt
  kernels, so the prefill criteria decide them. INT8 KV also runs `decode-split64`, so the pair
  needs the decode criteria too, and it **fails** them. Under the first, NLL-based decode gate:
  NLL excess 2.4e-3 with bound 1.19e-2 against a 1.55e-3 budget. Under the KL decode gate,
  first protocol: KL excess −1.19e-3 with bound 3.12e-3 against 1.67e-3, and top-1 excess 0.22
  points with bound 0.42 against 0.196. Under the current protocol (1,024 segments of the decode
  corpus): KL excess −4.6e-4 with bound 3.27e-3 against 3e-3 (109 %). Under the total-variation
  decode criterion that replaced KL, on the same runs, every criterion passes: TV excess
  −1.8e-4 with bound 3.0e-4 against 2.43e-3, top-1 excess −0.09 points with bound 0.017. The
  criterion changed after this pair had failed; the A/A and NVFP4-KV controls validate it
  on two protocols. prompt-pv8 was qualified for INT8 KV on 2026-10-14 on that evidence, by the
  user's decision, which also weighed how far inside other engines' acceptance criteria the pair
  sits: prefill KL excess 1.4 % of the floor (bound 2.8 %), decode TV bound 12 % of its budget.
- **Speed** (`infernix_bench`, prefill chunk 4,096, three repetitions per run, two runs per route
  in exact / fast / fast / exact order; every fast run beats every exact run):

  | KV | 16,384-token prompt | 65,536-token prompt |
  |---|---|---|
  | INT8 | 11,662 → 11,849 tok/s, +1.6 % | 8,514 → 8,801 tok/s, +3.4 % |
  | NVFP4 | 11,970 → 12,157 tok/s, +1.6 % | 9,247 → 9,669 tok/s, +4.6 % |
  | K8V4 | 11,926 → 12,126 tok/s, +1.7 % | 9,059 → 9,506 tok/s, +4.9 % |
  | VQ2 | 11,263 → 11,471 tok/s, +1.9 % | 7,987 → 8,437 tok/s, +5.6 % |
  | K4V2 | 11,300 → 11,530 tok/s, +2.0 % | 7,939 → 8,393 tok/s, +5.7 % |

  The path acts only in the prompt (tiled) attention kernels; decode throughput was not measured.
- **Groupwise 27B** (24 heads, 16-bit activations): the same kernels at the same shapes, so it
  takes these gates and timings on the same five formats (6.1 items 1 and 4); its own prefill gate
  with the path passes (under `idle-wide-prefill`).
- **35B-A3B** (16 heads, 16-bit activations; 2026-10-18): its own prefill gate with the path passes
  (under `idle-wide-prefill`), and its 16-head shapes are its own, so each format was timed
  (pp16384, ABBA, every run ahead): INT8 +0.24 %, NVFP4 +1.51 %, K8V4 +1.59 %, VQ2 +0.15 %, K4V2
  +0.27 %.

**`adaptive-mtp`: MTP draft length chosen per round (qualified 2026-10-18 on the NVFP4 27B and the
35B-A3B).**
- **Selected by:** `--spec mtp --draft-tokens auto` on Qwen3.8-27B / Qwen3.6-35B-A3B, where it is
  registered (it is `auto`'s policy: a fixed `--draft-tokens N` refuses it); it acts where
  speculation is adaptive (`adaptive-speculation` selected, or an artifact that cannot be
  request-invariant). Where it does not act (another configuration, or `--reproducible`),
  `auto` drafts the configuration's fastest single length every round: 5 on the NVFP4 27B, 3 on the
  groupwise 27B, the 35B-A3B and unmeasured configurations (`auto_fixed_draft_tokens`). The policy is
  `models/qwen3_5/program/speculative/mtp_draft_policy.h`.
- **What changes:** the ceiling N is 5. Each all-neural round of one row runs a
  draft length K in 1..N, and a round of several rows one common K among 1, 2, 3 and N, whichever
  maximizes the rows' expected committed tokens per unit of round time. Expected tokens come from
  each request's decayed per-position acceptance (carried through preemption and Replay with the
  request). A round's time is learned from the rounds themselves: a decayed (0.98 per cycle) fit of
  start-to-start cycle time against K per batch size, used once it has 24 cycles and some spread of
  K, with cycles more than three times the fit's prediction (host gaps) left out; before that a
  round of K drafts costs 1 + 0.2 K plain rounds. The learned cost depends on measured times, so the
  choices no longer repeat exactly run to run (two identical exact-route runs on the 27B: 152.0 and
  139.4 tok/s). Every 16 choices the next longer K runs for two rounds so its acceptance stays
  measured. A choice reads only earlier rounds: drafts, acceptance and sampling are unchanged; only
  the verification width varies by round, and every width is one a fixed `--draft-tokens K` already
  runs through routes qualified at that width, so the path changes no kernel arithmetic and is
  decided by speed (6.1 item 3). Copy (n-gram) rounds keep their widths and propose at N.
- **Cost:** one Forward/Finish graph pair per extra (K, batch size): K < N for one row, K in 1..3
  for every batch size (+2 MiB 64 KiB of graph allowance each; 1.0-1.5 MiB measured 2026-11-13).
- **Speed** (2026-10-18, RTX 5090, INT8 KV, `infernix_bench` tg512 on the bench corpus at
  concurrency 1, 2 and 4 on the default route, two runs per setting; `infernix` sampled text, math,
  story and code at seeds 7 and 43, 1,024 tokens; tok/s):

  | Artifact | Setting | Fixed 3 | Fixed 5 | `auto` |
  |---|---|---|---|---|
  | NVFP4 27B | concurrency 1 | 142.5 | 139.0 | **147.1** |
  | NVFP4 27B | concurrency 2 | **137.5** | 133.3 | 134.8 |
  | NVFP4 27B | concurrency 4 | 136.3 | 141.2 | **142.8** |
  | NVFP4 27B | sampled text, six runs summed | 875.5 | 895.5 | **899.3** |
  | 35B-A3B | concurrency 1 | 776.9 | 794.3 | **803.1** |
  | 35B-A3B | concurrency 2 | **575.0** | 504.1 | 564.3 |
  | 35B-A3B | concurrency 4 | 348.6 | 302.9 | **368.3** |
  | 35B-A3B | sampled text, six runs summed | 3,781 | 3,494 | **3,900** |
  | 35B-A3B | exact route, tg512 (fixed 4: 756.4) | 775.9 | 794.2 | **825.3** |
  | 35B-A3B | exact route, pp2048+tg512 (fixed 4: **800.9**) | 746.9 | 730.0 | 713.8 |

  Against the best single fixed length overall (the 27B's 5, the 35B's 3), the geometric mean over
  these settings is +2.1 % and +2.0 %. It is not the fastest everywhere: at concurrency 2 it is
  1.9-2.0 % behind fixed 3 on both, and on the 35B's predictable pp2048+tg512 text it chose short
  drafts too often ([0, 144, 138, 24, 171] rounds at K = 1..5) and trails fixed 4 by 10.9 %. The
  27B's exact-route sweep ran `auto` with `adaptive-speculation` (needed there for the policy to
  act) against fixed lengths without it, so it is not used. The other KV formats take the INT8
  timing: a format changes only the round cost the policy learns. The groupwise 27B, timed the same
  way (2026-10-18), is not registered: against fixed 3, its best single length overall, `auto` is
  +2.7 % at one request (146.9 against 143.0, from runs of 163.8 and 130.0), -4.7 % at two, -2.0 %
  at four and +3.6 % on sampled text (762 against 736 summed), a geometric mean of -0.15 %. The two
  one-request runs show the learned cost can settle on a worse length in one run than another (also
  the 27B's 152.0 and 139.4 above). Re-timed 2026-10-25 (`infernix_decode_quality_gen`, 24 slices of
  1,280 tokens of Infernix's code continued greedily and of its docs sampled, 384 tokens each, one,
  two and four requests, A B B A, decode tok/s): against fixed 3 `auto` is +10.3 / +4.4 / -4.8 % on
  code and -1.5 / +0.2 / +0.6 % on docs (geometric mean +1.4 %); with its batched rounds at a fixed 3
  they equal fixed 3 (within 0.2 % at two and four requests on the bench corpus), leaving code's
  +10.3 % against docs' -1.5 % at one request. Not
  a consistent gain, so the groupwise 27B keeps fixed 3. (Three bench-corpus prompts had shown
  +4 to +25 %: two of them continue near-deterministically, where longer drafts always pay.) Earlier (2026-10-15, the fixed cost model, bench corpus at 5.9 of
  6 accepted): 1.0-4.1 % slower than five fixed drafts, from its probe rounds.

**`adaptive-dflash`: the block drafters' verify width chosen per round from the proposal (qualified
2026-10-22 on the NVFP4 27B and the 35B-A3B).**
- **Selected by:** `--spec dflash|dflash2 --draft-tokens auto` on Qwen3.8-27B / Qwen3.6-35B-A3B, where
  it is registered (it is `auto`'s policy: a fixed `--draft-tokens N` refuses it); it acts where
  speculation is adaptive (`adaptive-speculation` selected). Where it does not act (the groupwise
  27B, `--reproducible`), `auto` verifies the configuration's fastest single fixed length every
  round: 7 on the 27B, 3 on the 35B-A3B (`auto_fixed_draft_tokens`). The policy is
  `models/qwen3_5/program/speculative/dflash_width_policy.h`
  ([DFlash](dflash.md#automatic-verify-width-qwen38-27b--qwen36-35b-a3b)).
- **What changes:** an all-neural chain round of one row proposes the whole block (15 drafts on the
  27B, 7 on the 35B-A3B) with each draft's probability under the drafter, then verifies the width
  with the most expected tokens per round time among 2-8, 10, 12, 14 and 16 columns (up to the
  block's), its leading min(W - 1, limit) drafts. Expected tokens come from the request's
  calibration of its drafts' probability deciles (Qwen3.8-Flash-Next's policy,
  `runtime/speculative/draft_length.h`), a round's time from the configuration's measured costs in
  plain rounds: NVFP4 27B 1 + 0.18 + 0.02 per draft, 35B-A3B 1 + 0.2 + 0.15 per draft per row
  (the groupwise 27B's 0.69 and 0.003 per draft to 7, 0.05 past them, serve a forced
  `--fast-path adaptive-dflash`). Every eighth choice of a row runs the next wider width. Rounds of
  several rows: the NVFP4 27B runs them as plain 7-draft rounds (one graph, `dflash_batch_drafts`),
  the 35B-A3B chooses among 2, 4 and 8 columns with each draft costed once per row. A choice reads the
  round's own proposal, never the target's draws, so acceptance and sampling are unchanged; every
  width is one a fixed `--draft-tokens K` verifies, through routes qualified at that width, so the
  path changes no kernel arithmetic and is decided by speed (6.1 item 3). The choices depend only on
  the proposals and the request's own rounds, not on measured time, so a workload repeats run to
  run. Since 2026-12-22 the NVFP4 27B's rounds of one or two requests verify free trees of DFlash2's
  block in the chains' place ([tree verification](tree-verification.md#free-trees)): 16 columns, 8 from
  65,536 tokens of context, by the context alone. A tree's columns run the routes of a chain of its
  width, its recurrence `gdn-tree-closed-form`.
- **Cost:** a one-row round's proposal and verification are two graphs with a host wait between;
  one proposal graph per drafter profile for the batch sizes that split, one verify/finish pair per
  width and batch size it serves (2 MiB 64 KiB of graph allowance each; 1.0-1.5 MiB measured 2026-11-13).
- **Correctness:** greedy streams against the target's own greedy choice at every position
  (`infernix_qwen3_5_dflash{2,}_block*_greedy_real_test`, six prompts of 160 tokens): NVFP4 27B
  one request 17 of 960 positions disagree (worst margin 0.50 nats; fixed chains 3.0-3.3 % on this
  test), two streams with `--ngram-draft-tokens auto` 20 of 960 (worst 0.50), six copy-heavy
  rewrite prompts at two streams 0 of 960 (27 copy rounds); 35B-A3B one request 55 of 960 against 48
  for fixed 7-draft chains (2026-10-21), two streams with plain 3-draft batches 54 of 960 (worst
  1.63).
- **Speed** (RTX 5090, INT8 KV, main 560b4e51, `infernix_decode_quality_gen` with N workers keeping
  N requests decoding: 1,280-token slices of Infernix's code continued greedily and of its Markdown
  docs sampled at temperature 1 with top-k 20 and top-p 0.95, 384 tokens each; 24 slices on the
  27B, 48 on the 35B-A3B; wall-clock tok/s):

  | Artifact | Requests | Text | Fixed 3 | Fixed 7 | Fixed 15 | MTP `auto` | `auto` |
  |---|---|---|---:|---:|---:|---:|---:|
  | NVFP4 27B | 1 | code | | 280.8 | 315.6 | | **329.5** |
  | NVFP4 27B | 1 | docs, sampled | | 176.3 | **178.9** | | 178.3 |
  | NVFP4 27B | 2 | code | | 507.6 | 504.4 | | **513.7** |
  | NVFP4 27B | 2 | docs, sampled | | **321.1** | 282.3 | | 314.7 |
  | NVFP4 27B | 4 | code | | **775.1** | 662.7 | | 725.1 |
  | NVFP4 27B | 4 | docs, sampled | | 508.0 | 409.8 | | **508.3** |
  | 35B-A3B | 1 | code | 615.0 | | | 655.4 | **686.4** |
  | 35B-A3B | 1 | docs, sampled | 391.2 | | | **441.3** | 428.6 |
  | 35B-A3B | 2 | code | 818.6 | | | **898.8** | 833.2 |
  | 35B-A3B | 2 | docs, sampled | 529.5 | | | **654.9** | 554.0 |
  | 35B-A3B | 4 | code | 940.4 | | | **1,070.5** | 926.6 |
  | 35B-A3B | 4 | docs, sampled | 611.9 | | | **872.1** | 679.3 |

  Against the configuration's best single fixed length overall (the 27B's 7, the 35B-A3B's 3) the
  geometric mean over these settings is +1.6 % and +6.1 % (against the 27B's 15: +8.2 %). It is not
  the fastest everywhere. The 27B's batched rounds are fixed 7's rounds (equal time per row-round
  within 0.5 %), so its batched differences are the texts the streams diverge into: four requests on
  code -6.5 % over these 24 slices, -0.5 % over 72 (791.7 against 795.9); two requests on sampled
  docs -2.0 %. The 35B-A3B is 1.5 % behind fixed 3 with four requests on code. MTP `auto` is the
  35B-A3B's faster drafter with several requests (+8-28 %) and on sampled docs. Long context, one
  request on code (four 64K and 128K-token prompts, decode tok/s): the 27B's `auto` 279.3 and 214.8
  against fixed 7's 269.9 and 216.0 and fixed 15's 261.1 and 204.6 (the policy narrows its widths
  as the context grows). The other KV formats take the INT8 timing: a format changes only the
  absolute round time, not the widths' order.

  Rejected: the 27B's split batched rounds (2026-10-21: a 15-draft proposal and a host wait cost
  0.5-0.9 ms a batched round, 1-8 % behind fixed 7 whatever widths they verified, also with a fixed
  8-column batch width); plain batched rounds of 3 or 5 drafts on the 35B-A3B (its chosen widths are
  -1.2 to +11.2 % against plain 3, geometric mean +3.8 %, and 3-36 % ahead of plain 5); the
  35B-A3B's 15-draft block (756.4 / 448.7 at one request: its 16-column proposal costs more than its
  drafts add); costs 0.01 and 0.005 per draft on the 27B (334.0 and 344.3 on code against 361.4 at
  0.02, decode tok/s); registering the groupwise 27B (one request: `auto` 300.0 / 171.3 against
  fixed 7's 300.8 / 184.6; re-timed 2026-10-25 on code and docs at one, two and four requests,
  decode tok/s: the 15-draft block +8.1 % on code and -4.8 % on docs at one request, its batched
  widths -4.6 to -14.5 %; batched rounds plain at 7 equal fixed 7 (-0.2 to +1.4 %); a 7-draft block
  equals fixed 7 at one request (-0.2 / +0.1 %): no variant is a consistent gain); a lower copy floor (one-row copies of 8-15 drafts replacing the block:
  no round changed on the copy workload); DFlash2 trees on the block: 15 drafts with 20- and
  24-column trees ran 1.3 / 2.5 % and 1.3 % behind the chain (same-text estimate -1.3 / -1.9 % and
  -1.0 %), and `auto` with automatic trees chose trees in 704 of 1,547 code rounds and 122 of 3,119
  docs rounds (-1.2 % / +2.2 %) because the tree controller sees a chain round only when the policy
  verifies the whole block, so automatic trees resolve to chains beside the policy. At 7 drafts
  automatic trees gain +11.5 % on code and +6.1 % on sampled docs against the 7-draft chain, and
  on sampled docs 7 drafts with trees (187.1) beat `auto` (178.3): trees chosen by the width policy
  on a short main chain are the open follow-up. A fixed MTP draft cost in place of `adaptive-mtp`'s
  learned fit did not help (NVFP4 27B at 0.06: 263.1 / 144.2 against 263.2 / 150.5 decode tok/s;
  35B-A3B at 0.19: 729.2 / 466.3 against 735.5 / 470.0), so `adaptive-mtp` keeps its fit.
  Measurement note: the earlier in-order gen tool let finished requests keep their lanes until the
  oldest one completed, so batched occupancy followed the finishing order (four requests on sampled
  docs: 3.40 rows a round for `auto` against 3.60 for fixed 7, 464 against 478 tok/s); every batched
  number above is from the worker tool.
- **Re-timed 2026-11-19** (the owner's request to set the NVFP4 27B's `--draft-tokens auto` and
  `--ngram-draft-tokens auto` to the fastest settings; RTX 5090, INT8 KV, main 397f8cd1, the NVIDIA
  NVFP4-QAD bit-exact artifact with `--lm-head-draft`): five chat prompts through the CLI (prose,
  tables, code, a serving question and a 72-token question; greedy, 256 tokens), the code and docs
  slices above (384 tokens), and 24 copy-heavy rewrites (`copy_prompts.py`, greedy, 512 tokens), at
  one request (decode tok/s; the chat cell is the geometric mean of its prompts) and two (wall tok/s).
  Ratios to today's `auto` (one-row adaptive widths, plain 7-draft batches, copies of 63 drafts, 31 in
  batches), one round an arm except the two ABBA rows; `auto` itself ran 244 / 420 / 351 / 234 / 339
  tok/s on the chat prompts, 439 (code), 203 (docs) and 1,730 (copies) at one request, 588, 330 and
  1,432 at two:

  | Arm | Chat | Code | Docs | Copies | Code, 2 | Docs, 2 | Copies, 2 |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | `auto` without copies | 0.974 | 0.909 | 0.989 | 0.416 | 0.983 | 1.010 | 0.579 |
  | fixed 5 / 7 / 9 drafts, no copies | 0.927 / 0.984 / 0.997 | 0.760 / 0.860 / 0.893 | 0.975 / 1.007 / 0.950 | | 0.905 / 0.992 / 0.907 | 1.045 / 1.022 / 0.931 | |
  | fixed 11 / 15 drafts, no copies | 0.960 / 0.906 | 0.892 / 0.882 | 0.953 / 0.909 | | 0.936 / 0.900 | 0.859 / 0.838 | |
  | MTP, five fixed drafts / `adaptive-mtp` | 0.742 / 0.745 | 0.705 / 0.695 | 0.954 / 0.947 | | 0.850 / 0.851 | 1.017 / 0.995 | |
  | 7 drafts, automatic trees, copies 63 / 31 (ABBA) | 1.092 | 0.975 | 0.982 | 0.941 | 1.019 | 0.993 | 0.996 |
  | one-row copies of 31 | 0.990 | 0.980 | 1.001 | 0.766 | | | |
  | batched copies of 63 (ABBA) | = | = | = | = | 0.990 | 0.969 | 1.086 |

  Nothing changed. Against `auto` without copies the fixed lengths are 7.8, 0.9, 1.1, 2.3 and 6.0 %
  behind over the one-request chat, code and docs cells; batches stay plain at 7 (5 and 9 lose the
  two-request code by 8 %); MTP stays behind DFlash2; seven drafts with automatic trees tie over the
  seven cells (0.999; rounds 0.996 and 1.002). Batched copies of 63 now copy 8.6 % faster than 31 (in
  October they copied alike) at a cost of 1.1 % on code and 1-5 % on the sampled docs; on the NVIDIA
  NVFP4 artifact in NInfer form +6.6, -1.6 and -1.8 %, and with a copy rewrite beside a code slice
  -0.6 %: +0.6 % and +0.4 % over the seven cells, inside `auto`'s own 0.48 % between the confirm
  rounds, so the owner kept 31. At two requests a run lands on one of a few texts (the scheduling sets
  each round's batch, so its bits), each repeating its speed within 0.1 %: a two-request cell's spread
  (4 % on the sampled docs) is the choice of text. The chat prompts' texts are not compared: the CLI
  keeps only the visible answer, which 256 tokens of these prompts reach only on the short question.

**`idle-wide-prefill`: wider prefill steps while no request waits to decode (qualified
2026-10-15).**
- **Selected by:** `--fast-path idle-wide-prefill` on Qwen3.8-27B / Qwen3.6-35B-A3B generation
  engines; the rules are `models/qwen3_5/program/planning/idle_prefill.h`.
- **What changes:** a staged prefill step whose permit is reserved while no other lane is
  generating (Active or Pending) takes the idle width instead of one chunk. Startup plans 4096,
  2048 and 1024 tokens, each clamped and rounded to whole prompt-attention waves as the chunk is
  (3584 and 1792 on the RTX 5090 with 24 heads), then down to a multiple of the chunk, and keeps
  the widest whose larger prefill buffers and workspace keep the KV capacity (an explicit one
  whole, an automatic one down to every lane's full context); the debug `fast paths |` startup
  line reports it. Beside a lane that waits to decode the step stays one chunk, so that lane's stall
  is unchanged. Only the pass boundaries move, and every boundary stays on the chunk grid from the
  step's start: a wide step ends where a chunk-wide prefill would realize the lane's next flexible
  prefix-cache tap, and exact taps split it where they split a chunk, so snapshots land at the same
  positions. A binding's first step takes the idle width too when no other lane is generating and
  the free KV pages alone (no eviction) hold its wide extent plus every reused block as if restored
  from the Host tier (2026-10-16; before, it kept one chunk). A Vision prompt, a recovering request
  and Replay keep the chunk, as does a step whose extra KV pages are neither free nor evictable
  cache.
- **Cost:** prefill buffers and workspace at the idle width (with automatic KV capacity, fewer
  cached KV pages); a request admitted during a wide step waits up to one wide step.
- **Speed** (2026-10-15, RTX 5090, official Qwen3.8-27B NVFP4, INT8 KV, `infernix_bench`, one
  24,576-token prompt alone): 10,547.6 → 11,533.4 tok/s (+9.3 %). The upstream measurement (NInfer
  5bcef9e2c): 35B-A3B 1.41 → 1.26 s, 27B NVFP4 3.28 → 3.06 s, with the decode stall behind a
  13.8k-token prompt unchanged. The wide first step (2026-10-16, same machine and artifact,
  `infernix_bench` ABBA, two runs per arm, spread under 0.6 %): pp1024 11,744 → 14,013 tok/s
  (+19.3 %), pp2048 +11.5 %, pp3072 +5.2 %, pp4096 +0.5 %, pp8192 +1.8 %. Its steps are the
  idle-width steps the evidence below already gated.
- **Evidence** (2026-10-15, RTX 5090, official Qwen3.8-27B NVFP4, quick corpus, its own a16
  reference). Scoring engines plan no idle width, so the gate runs the step the path takes: every
  fast run prefills at the idle width (`--fast-chunk 3584`, jointly with the qualified paths)
  against the exact route at the 896- and 1,792-token chunks below it (36 windows, 0.52 million
  positions per route). Every criterion passes:

  | KV | KL excess (bound) / budget | Top-1 excess, points (bound) / budget | NLL excess | p99.9 KL ratio |
  |---|---|---|---|---|
  | INT8 | 4.0e-4 (7.3e-4) / 1.2e-3 | +0.03 (0.09) / 0.41 | 5.1e-4 | 1.05 |
  | NVFP4 | 3.3e-4 (6.7e-4) / 1.4e-3 | +0.02 (0.09) / 0.45 | −3.4e-4 | 1.01 |
  | K8V4 | 2.8e-4 (9.4e-4) / 1.3e-3 | +0.05 (0.12) / 0.43 | −1.5e-3 | 1.04 |
  | K4V2 | −3.1e-4 (1.9e-4) / 1.4e-3 | −0.02 (0.04) / 0.44 | 1.3e-3 | 1.02 |
  | BF16 (2026-10-16) | −1.0e-3 (1.2e-4) / 1.3e-3 | −0.02 (0.07) / 0.50 | 1.6e-3 | 0.86 |
  | FP8 (2026-10-16) | −3.6e-4 (2.2e-4) / 1.3e-3 | +0.03 (0.11) / 0.50 | 9.8e-5 | 0.89 |
  | VQ2 (2026-10-16) | −1.1e-4 (1.6e-4) / 1.6e-3 | +0.04 (0.09) / 0.50 | −9.7e-4 | 1.05 |

  BF16, FP8 and VQ2 ran the same protocol a day later (the same reference; the top-1 budget is the
  absolute floor's 0.5 points by then, though each bound is within the old 10 % budget too).
  A first run with `--fast-path idle-wide-prefill` at each chunk was void: the scoring engine
  never widened a step, so its fast runs measured only the qualified paths. The evaluation then
  needed `evaluate-prefill --fast-chunk` (fixed the same day: the pair check had required equal
  chunks).
- **Groupwise 27B and 35B-A3B** (2026-10-18, their own evidence; both 16-bit activations, neither
  request-invariant). The same prefill gate on INT8 KV, the idle width (3,584) against the 896- and
  1,792-token chunks, jointly with `prompt-pv8` and `gdn-f16-accumulate`, passes on both:

  | Artifact | KL excess (bound) / 1.5e-3 | Top-1 excess, points (bound) / 0.50 | NLL excess | p99.9 KL ratio / 1.25 |
  |---|---|---|---|---|
  | Groupwise 27B | 2.7e-4 (4.5e-4) | +0.15 (0.18) | 3.4e-4 | 1.75 (passes: the fast p99.9 KL, 0.025, is below the 0.05 floor) |
  | 35B-A3B | 5.9e-4 (7.6e-4) | +0.26 (0.31) | -1.0e-4 | 1.23 |

  Speed, pp16384 ABBA, every run ahead: groupwise 27B +3.31 %, 35B-A3B +16.9 %. The other formats
  take the NVFP4 27B's per-format verdicts above (the path changes the step width, not a kernel).
- **Qualified:** NVFP4 27B, groupwise 27B and 35B-A3B, with every KV format.

**`q8-sliced-k`, `gdn-conv-fused`, `qsa-prepare-fused`: Qwen3.8-Flash-Next dense kernels (qualified 2026-10-15).**
- **What changes:** `q8-sliced-k` runs NInfer's GEMV, sliced-K and grouped sliced-K tables for the
  Q8 [16384, 2560] GDN projection and the [2560, 6144] GDN and QSA output projections, where they
  are faster than the exact routes (above T = 128, and at T = 321-384 and 449-511 on [16384,
  2560], they keep the exact routes), and since 2026-11-03 sliced-K tiles for the hyper-connection
  [324, 10240] and [320, 10240] projections at 65-1,344 and 65-2,048 columns (candidates NQ-01: the
  q8 oracle test at every route seam; no model-level arm was run for them). Their reduction order
  depends on the call's width, so it couples a request's decode to the other requests of its round
  (`request_invariant` is false).
  `gdn-conv-fused` feeds plain decode's GDN convolution the projection's FP32 q/k/v; and
  `qsa-prepare-fused` keeps FP32 between the QSA layer's norm, rotation and append steps. With them
  MTP output no longer equals plain decode. Verification keeps the composed GDN convolution, and
  without the pair paths a row verifies in rounds of its own and decodes plain beside other rows, so
  where rows verify (a drafter or n-gram copies, two or more lanes) `gdn-conv-fused` couples a
  request to the others (`request_invariant` false there; found 2026-12-02).
- **Evidence** (RTX 5090, CUDA 13.4, Qwen3.8-Flash-Next NVIDIA NVFP4 Dense8, INT8 KV, the three
  jointly with the qualified paths; the exact route was bit-identical to the 2026-10-14 controls,
  so their exact run is the decode default):

  | Arm | KL or TV excess (bound) / budget | Top-1 excess, points (bound) / budget | Other |
  |---|---|---|---|
  | prefill, quick corpus, chunks 896-7,168 | KL −4.2e-4 (−1.1e-4) / 3.0e-3 | −0.06 (0.02) / 0.50 | NLL −2.2e-3, p99.9 KL ratio 0.96 |
  | decode plain, concurrency 8, four-lane pool | TV −1.0e-3 (8.0e-4) / 5.0e-3 | −0.13 (0.16) / 0.50 | KL −2.2e-3 / 2.1e-2, p99.9 ratio 1.01 |
  | decode MTP, concurrency 2 | TV −8.6e-4 (9.4e-4) / 5.0e-3 | −0.18 (0.12) / 0.50 | KL −3.3e-3 / 2.1e-2, p99.9 ratio 1.02 |

  Every prompt-length and context bucket passes.
- **The other KV formats** (2026-10-15, the same artifact, the three jointly). `qsa-prepare-fused`
  prepares every K/V append, so it is gated on each format it serves. Two reductions, chosen by
  the user to save GPU time:
  - Prefill runs at the 896- and 7,168-token chunks only, not all four (INT8 KV's floor was
    identical at 1,792 and 3,584, and none of the paths changes the chunk schedule).
  - Decode runs on BF16 (the lowest floor) and NVFP4 (the lossiest KV it serves) only, at 256
    segments with their own reference. FP8 and K8V4 rest on their prefill gates: a decode append
    is a prefill append's arithmetic, since `infernix_qsa_test` shows `qsa_prepare`'s columns
    bit-identical alone, batched and in a 896-token chunk on every format it serves.

  | KV | Arm | KL or TV excess (bound) / budget | Top-1 excess, points (bound) / budget | Other |
  |---|---|---|---|---|
  | BF16 | prefill | KL −1.3e-4 (3.1e-4) / 3.0e-3 | +0.06 (0.12) / 0.50 | perplexity ratio 0.9998, p99.9 KL ratio 0.94 |
  | FP8 | prefill | KL 2.7e-4 (7.1e-4) / 3.0e-3 | 0.00 (0.08) / 0.50 | perplexity ratio 0.9985, p99.9 KL ratio 1.00 |
  | NVFP4 | prefill | KL −3.6e-4 (4.8e-4) / 3.0e-3 | −0.05 (0.04) / 0.50 | perplexity ratio 0.9992, p99.9 KL ratio 0.95 |
  | K8V4 | prefill | KL 1.0e-4 (8.1e-4) / 3.0e-3 | −0.01 (0.08) / 0.50 | perplexity ratio 1.0009, p99.9 KL ratio 1.00 |
  | BF16 | decode plain c8 | TV −1.8e-4 (6.0e-4) / 5.0e-3 | +0.10 (**0.46**) / 0.50 | KL −1.8e-5, p99.9 KL ratio 0.94 |
  | NVFP4 | decode plain c8 | TV −3.3e-4 (5.4e-4) / 5.0e-3 | −0.21 (0.17) / 0.50 | KL −1.9e-4, p99.9 KL ratio **1.244** / 1.25 |

  Every criterion and bucket passes. Two are close: BF16's top-1 bound (92 % of its budget; the
  estimate is +0.10 points, the interval wide at 256 segments) and NVFP4's p99.9 KL ratio, which
  at 16,384 positions per route rests on about 16 of them. The BF16 floor (prefill KL 0.0316,
  decode TV 0.084) keeps its budgets at the ceilings, like INT8's. On VQ2 and K4V2 KV, where
  `qsa-prepare-fused` has no kernel, `q8-sliced-k` and `gdn-conv-fused` are registered from the
  INT8 increments (6.1, step 3): no other path is qualified there, and the increments' upper
  bounds (prefill KL 1.1e-4 below zero; decode TV 8.0e-4 and 9.4e-4) fit any budget above INT8's.
  Those formats' floors were not measured; their KV is lossier than INT8's, so they are taken to
  be at least INT8's.
- **Speed** (`infernix_bench`, two rounds): plain decode +1.4 %, MTP (four drafts) +3.4 to
  +4.2 %, prefill +0.3 to +1.0 % (qwen3_8-flash-next-design.md §19.3.22).
- **`qsa-prepare-fused` elsewhere** (2026-10-18; it serves every dense format, and Dense8's gates
  cover its kernel): timed alone against the exact route (INT8 KV, ABBA) it is not faster on IQ3_S
  (pp16384 +0.15 %; plain decode after a 2,048-token prompt 122.4 -> 121.8 tok/s, -0.47 %, every
  run behind) or FP8 (pp16384 -0.04 %, MTP decode +0.47 %, both overlapping), so it is not
  registered there. Its MTP timings move with the text it changes, not with its own cost: IQ3_S MTP
  4 tg512 ran 241.8 -> 198.3 tok/s (-18.0 %, 450 -> 489 rounds), while Dense8 (beside `q8-sliced-k`
  and `gdn-conv-fused`) ran 116.3 -> 139.3 (+19.8 %, 579 -> 447 rounds; one exact run cold at 104.8),
  each arm's rounds also taking different expert-cache time on its own text. Dense8's plain decode,
  where acceptance cannot enter, is 102.4 -> 102.6 tok/s (+0.23 %, every run ahead) and its pp16384
  level (-0.88 %, overlapping, from one exact run at 7,034 against 6,911-6,913 for the other three),
  so the Dense8 registration stands.
- **Not qualified:** 16-bit expert activations, and other dense formats (no kernels).

**`expert-a4-residual`: two-term A4 activations in recipe C's wide expert calls (qualified
2026-10-15).**
- **What changes:** expert calls of more than eight columns on W4A16 experts take x and h as two
  NVFP4 terms of the A4 residual profile with an FP32 row scale, on the FP4 Tensor Cores, instead of
  the exact limb route (design §19.3.23).
- **History:** two terms first failed the INT8 prefill gate on mean KL (excess bound 8.92e-4
  against the then budget of 6.11e-4, four chunk sizes). Three terms on both sides, the only
  variant of a one-chunk screen within that budget, then passed every gate below except BF16 KV
  (prefill KL bound 4.24e-4, decode top-1 bound 2.95e-3 of 3.31e-3, pp32768/65536 +25.7/+26.9 %).
  With the absolute floor, and the single budgets that replaced it, two terms pass, and they replaced three, which cost 7-8 points of
  prefill speed.
- **Op qualification:** `infernix_offloaded_moe_wide_test` X1 against the exact canonical
  arithmetic: mean relative L2 0.31-0.41 % per case, worst entry 2.0 % (bounds 2^-7 and 2^-5).
- **Artifact:** orcarouter Qwen3.8-Flash-Next Uncensored NVFP4, converted with recipe C (FP8 dense,
  W4A16 experts), the protocol reduced as the user approved (prefill quick corpus at 896 and 7,168
  tokens; decode MTP at concurrency 2 over 256 segments; the reference and exact runs shared).
- **INT8 KV:** prefill KL excess 7.82e-4 (95 % bound 9.07e-4; budget 1.0e-3 when gated, 1.5e-3
  since 2026-10-16), top-1 excess 1.89e-3 (bound 2.41e-3 of 5.0e-3), perplexity ratio 0.99967,
  p99.9 KL ratio 1.08; decode TV excess 9.9e-4 (bound 1.37e-3 of 4.0e-3), top-1 excess 2.08e-3
  (bound 4.41e-3 of 5.0e-3, the closest), p99.9 KL ratio 1.09, every prompt length.
- **The other formats (prefill):** FP8, K8V4, NVFP4, K4V2 and VQ2 pass (KL bounds 7.3e-4, 3.8e-4,
  4.6e-4, 6.6e-4 and 6.1e-4; floors 7.5e-3, 1.21e-2, 1.49e-2, 1.53e-2 and 2.17e-2, all above
  INT8's 6.11e-3); they take INT8's decode verdict (6.1), INT8 being the passing format with the
  lowest floor.
- **BF16 KV failed against the 16-bit reference and passes against the precise one:** recipe C's
  exact route with BF16 KV was that reference itself (16-bit activations everywhere, chunking
  bit-exact), so its floor was 0 and no format noise absorbed any of the path's error. The fast
  route's whole divergence (KL 6.8e-3, top-1 2.9 %, about INT8 KV's own; three terms 6.35e-3)
  counted as excess, 4.5 times the 1.5e-3 budget. Against the precise reference (2026-10-21, NVIDIA
  FP4-Local, the same expert kernels; 6.1, item 1) the exact route has a floor (prefill KL 5.2e-3,
  decode TV 0.033) and the path passes both gates: prefill (quick corpus, 896 and 7,168 tokens, 36
  windows) KL excess 3.6e-4 (bound 4.6e-4), top-1 8.6e-4 (1.3e-3), NLL 5.6e-4, p99.9 ratio 1.03;
  decode (MTP at concurrency 2, 256 segments) TV excess 4.4e-4 (bound 8.0e-4), top-1 7.9e-4
  (3.1e-3), KL 2.7e-4, p99.9 ratio 0.97. It is registered on BF16 KV for FP4-Local and recipe C; the
  KV format does not enter the expert kernels, so each one's timing holds there.
- **Speed:** `infernix_bench` INT8 KV, chunk 4,096, ABBA (2026-10-14/15, before main 952587ce,
  whose changes leave recipe C's route alone): pp4096 1,631 → 1,637 tok/s (level), pp16384 6,175 →
  6,380 (+3.3 %), pp32768 6,620 → 8,803 (+33 %), pp65536 6,730 → 9,067 (+35 %); short prompts are
  bound by the expert stream over the x8 link.
- **NVIDIA FP4-Local (2026-10-20):** its 16-bit expert activations run the same NVFP4 W4A16 banks
  through the same kernels, so it takes recipe C's verdicts (6.1, item 1: the gates follow the
  kernels a path changes), on the same formats, and its own BF16 gates against the precise reference
  (above) add BF16 KV to both. Timed on its own (`infernix_bench`, INT8 KV, n-gram rows from the volume, three
  repetitions, the default route against it plus the path, ABBA): pp32768 8,389 / 8,385 → 11,301 /
  11,298 tok/s (+34.7 %, every run ahead), pp8192 3,352 → 3,358 (+0.2 %, every run ahead), tg256
  plain 109.7 / 110.0 → 109.8 / 109.9 (level). One request's expert calls stay at eight columns or
  fewer in decode (MTP rounds: five), so the path does not act there; the MTP figures (151.4 /
  161.6 → 146.6 / 150.5) follow `--draft-tokens auto`, whose rounds averaged 2.29-3.02 tokens in
  identical configurations, and are not a measurement of the path.

**`fp8-a8-pair`: two E4M3 activation terms in recipe C's FP8 projections (recipe C with BF16, FP8, NVFP4, K8V4 or K4V2 KV).**
- **What changes:** prefill-width calls of Flash-Next's row-FP8 dense problems carry each 16-bit
  activation as two E4M3 terms on the 8-bit Tensor Core path, admitted per problem where faster
  than the exact route (cold L2, graph): [16384, 2560] from T = 33, [13312, 2560] from 97,
  [2560, 6144] and [2560, 640] from 513, [1280, 2560] from 1,025 (0.65-0.93 of the exact route
  beyond, except [2560, 6144] at T = 1,040-1,088: 1.18).
- **Arithmetic (since 2026-10-17):** both terms' per-column scales are powers of two (the least
  2^s with max * 2^-s <= 448), so x * 2^-s is exact, the high term keeps a BF16 value's top four
  significant bits and the low term the remaining four: the pair represents every value within
  2^14 of its column maximum exactly (smaller ones to 2^-20 of the maximum). The earlier
  max/448 scales were not powers of two and left about 2^-8 relative error per value. The GEMM is
  unchanged; op speed is within 0-1.6 % of the earlier pair (0.70-0.79 of the exact route at
  4,096 columns). A variant with a power-of-two scale per 32 values of K, applied by the
  block-scaled MMA, was nondeterministic on [2560, 6144] (about one 128 x 128 tile in a hundred
  differed between identical calls, cause not found) and was dropped.
- **Op qualification:** `infernix_linear_fp8_a8_test`: the quantizer against the exact oracle
  (bit-exact decoding wherever a value is within 2^14 of its column maximum, on every problem and
  the outlier activations), determinism across repeated calls in both tile widths, and the A16
  criterion at every problem's admission seams and tiles, outliers and K tails.
- **Model level with power-of-two scales (2026-10-17, beside two-term `expert-a4-residual`):**
  prefill (quick corpus, 896 and 7,168 tokens) passes on every format but BF16 (INT8 KL excess
  8.7e-4, bound 9.8e-4, against 8.0e-4 for `expert-a4-residual` alone; FP8 bound 8.2e-4, NVFP4
  6.7e-4, K8V4 3.9e-4, VQ2 9.5e-4, K4V2 9.1e-4). BF16 fails by construction, as
  `expert-a4-residual` does (the exact route is the reference; KL excess 6.4e-3: any change of
  bits moves near-tie expert routing). The INT8 decode gate over 1,024 segments fails on its tail
  alone: p99.9 KL ratio 1.270 against 1.25; TV bound 2.0e-3, top-1 bound 4.50e-3 of 5.0e-3, NLL
  excess 9.8e-3 under the 1.0e-2 cap. Its increment over `expert-a4-residual` alone passes every
  criterion (TV bound 5.7e-4, top-1 bound 1.6e-3, NLL 8.5e-3, p99.9 ratio 1.08); the joint tail
  fails on the 1.18 that `expert-a4-residual` already uses. Speed beside it (ABBA, as below):
  pp32768 8,752 → 9,221 tok/s (+5.4 %), pp65536 9,011 → 9,556 (+6.0 %).
- **Decode on each format (2026-10-17).** INT8's tail failure would pass to every format by 6.1's
  rule, so the other formats whose prefill passed ran their own decode gate (MTP at concurrency 2,
  256 segments, beside two-term `expert-a4-residual`; the reference shared, each format's exact run
  its own):

  | KV | TV excess (bound) / 4.0e-3 | Top-1 excess (bound) / 5.0e-3 | NLL excess / 1.0e-2 | p99.9 KL ratio / 1.25 | Verdict |
  |---|---|---|---|---|---|
  | FP8 | 3.7e-4 (7.9e-4) | -1.4e-3 (1.1e-3) | 1.2e-3 | **1.316** | fails |
  | NVFP4 | 3.8e-4 (9.2e-4) | 1.5e-3 (**4.44e-3**) | 9.3e-4 | 1.12 | passes, close |
  | K8V4 | 4.5e-4 (9.2e-4) | -1.5e-3 (1.3e-3) | -1.1e-3 | 1.08 | passes |
  | VQ2 | 1.7e-4 (6.6e-4) | -4.9e-4 (2.3e-3) | 9.4e-4 | 1.04 | passes |
  | K4V2 | 9.6e-5 (5.3e-4) | -7.3e-4 (1.7e-3) | -5.2e-4 | **1.18** | passes, close |

  FP8's tail rests on about 16 positions with a small default p99.9 (0.247 against 0.326), and
  NVFP4's top-1 and K4V2's tail are within 11 % of their limits, so those three ran the decode gate
  over 1,024 segments (the shared 1,024-segment reference), whose verdicts replace these:

  | KV | TV excess (bound) / 4.0e-3 | Top-1 excess (bound) / 5.0e-3 | NLL excess / 1.0e-2 | p99.9 KL ratio / 1.25 | Verdict |
  |---|---|---|---|---|---|
  | FP8 | 2.4e-3 (3.84e-3) | 1.7e-3 (3.9e-3) | 6.7e-4 | 1.12 | passes |
  | NVFP4 | 3.7e-4 (2.3e-3) | 5.3e-4 (3.2e-3) | -5.1e-3 | 1.15 | passes |
  | K4V2 | 1.8e-3 (3.3e-3) | 2.0e-3 (4.3e-3) | 7.1e-3 | 0.93 | passes |

  `fp8-a8-pair` is registered on FP8, NVFP4, K8V4 and K4V2 (FP8's TV bound, 0.96 of its
  budget, is the closest margin), and since 2026-10-21 on BF16: against the precise reference its
  prefill gate beside `expert-a4-residual` passes (quick corpus, 896 and 7,168 tokens: KL excess bound
  4.5e-4, top-1 1.6e-3, p99.9 KL ratio 1.03), its decode gate (MTP at concurrency 2) was a near pass at
  256 segments and passes at 1,024 (TV excess bound 2.7e-3, top-1 3.4e-3, KL 4.2e-3, NLL excess
  -2.6e-3, p99.9 KL ratio 0.84; prompts 512 / 2,048 / 8,192 TV excess -1.5e-4 / 1.6e-3 / 2.7e-3). Speed beside `expert-a4-residual` was measured on INT8 KV (+5.4 /
  +6.0 % at 32K / 64K above); the other formats were not timed. It is request-coupling: a dense
  call takes the pair route from its problem's admission width, which batched rounds share.
- **A third h term for `expert-a4-residual` (2 + 3, tried 2026-10-17, not kept).** Recipe C, INT8
  KV, ABBA: two terms alone 8,736 / 8,997 tok/s (pp32768 / pp65536), 2 + 3 alone 8,548 / 8,801
  (-2.2 %), 2 + 3 with `fp8-a8-pair` 9,016 / 9,334 (+3.2 % / +3.7 % over two terms alone). Its
  prefill gate beside `fp8-a8-pair` passes on every format but BF16 with less error (INT8 KL
  excess 6.8e-4 against 8.7e-4 at 2 + 2), but its INT8 decode gate over 1,024 segments fails more
  clearly than 2 + 2's: top-1 bound 5.66e-3, p99.9 ratio 1.56 (TV excess 2.6e-3 against 8.2e-4).
  The decode result runs against the prefill one and is not explained; run-to-run variation of
  the wide expert route was not measured. Two terms stay.
- **Model level with max/448 scales (2026-10-15/16):** gated on the orcarouter recipe C artifact jointly with
  `expert-a4-residual` at three terms (the variant qualified then), the reduced protocol as above.
  Prefill passes on every format but BF16 (INT8 KL bound 6.61e-4 of 1.0e-3, against 4.24e-4 for
  three-term `expert-a4-residual` alone). The INT8 decode gate fails on its tail: p99.9 KL ratio
  1.35 against 1.25 (three terms alone 1.07); TV and top-1 pass (top-1 bound 4.29e-3 of 5.0e-3).
  Beside two-term `expert-a4-residual` (2026-10-16, INT8 KV): prefill KL excess 1.006e-3 (bound
  1.14e-3), which failed the 1.0e-3 budget it was gated under and passes the single 1.5e-3 budget,
  every other criterion passing; decode fails its tail again (p99.9 KL ratio 1.266 against 1.25),
  TV and top-1 passing. The p99.9 of 256 segments rests on about 16 positions, so the INT8 decode
  gate was repeated over 1,024 segments (65,536 forced positions per route), its verdict alone
  counting: it fails three criteria (2026-10-16). Top-1 disagreement excess bound 5.31e-3 against
  5.0e-3, forced-token NLL excess 1.23e-2 against the 1.0e-2 cap, p99.9 KL ratio 1.261 against
  1.25; TV excess bound 3.36e-3 of 4.0e-3, KL excess 2.8e-3 of 1.0e-2 and every prompt length pass
  (floor: KL 2.11e-2, TV 3.91e-2, top-1 3.67 points). The fuller sample confirmed the tail and
  moved top-1 and NLL past their limits, so it is not a small-sample artifact. Attribution over
  the same segments (2026-10-16): two-term `expert-a4-residual` alone passes (TV bound 2.38e-3,
  top-1 bound 4.41e-3, NLL excess 1.2e-3, p99.9 ratio 1.18), and `fp8-a8-pair`'s increment over it
  passes every criterion but NLL (1.11e-2 against the 1.0e-2 cap, bound 2.0e-2; TV bound 1.98e-3,
  top-1 bound 2.57e-3, p99.9 ratio 1.07). The joint failure is `fp8-a8-pair`'s NLL shift on top of
  the top-1 and tail budget `expert-a4-residual` already uses. A bit-exact alternative cannot
  recover its speed: the exact route's BF16 MMAs run at 227-243 TFLOP/s
  at 2,048-16,384 columns, the Tensor Core pipe 91.7 % busy (ncu, [16384, 2560] at 4,096), level
  with the BF16 GEMM of the same shape, so the gain is the FP8 Tensor Core rate (0.69-0.78 of the
  exact route's time at 4,096 columns). Speed beside two-term
  `expert-a4-residual` (`infernix_bench`, INT8 KV, chunk 4,096, ABBA): pp32768 8,732 → 9,277 tok/s
  (+6.2 %), pp65536 9,022 → 9,619 (+6.6 %). The other formats were not gated with these scales.

**`ggml-bf16-prefill`: BF16 tensor-core tiles in Flash-Next's GGUF prefill (IQ3_S with INT8, FP8,
NVFP4, K8V4 or K4V2 KV, qualified 2026-10-19; BF16 KV, 2026-10-20).**
- **What changes:** eager prefill calls of 32 or more columns run the GGUF dense projections
  (`ops::ggml_linear`, `LinearRoutes::GgmlBf16Wide`) as BF16 m16n8k16 MMAs with FP32 accumulation over
  the exact route's decoded planes: each code is exact in BF16, x is read as stored, each
  sub-block's FP32 sum is scaled by d · sub (exact in binary32), the K-quants subtract
  dmin · min · Σx, and κ applies at the end. The GGUF expert banks' MoE calls of 512 or more
  columns (`WideA16::kGgmlBf16`, `kGgmlStageDecodeMinColumns`) run the same arithmetic on the
  stage-decode tiles, which decode each K stage of an expert's codes into shared memory: the bits of
  the expert planes the gates below measured in calls of 14,336 or more columns (planes removed
  2026-10-28, Flash-Next design §19.3.29). The exact route rounds every activation column to 21-bit integers and sums
  exactly; this one keeps x exact and rounds the sums. A prompt's bits depend on its call boundaries
  and the layer walk's MoE grouping, so it couples requests (`request_invariant` is false). Decode,
  verification and drafting keep their kernels (graph calls never take it).
- **Op qualification:** `infernix_ggml_linear_test` against an FP64 oracle with the bound
  (3 K / 32 + 64) · 2⁻²⁴ · Σ|wx| (plus 2⁻⁸ |ref| for BF16 outputs) on every GGUF format, K, width,
  input permutation and the tiled layout; calls under 32 columns keep the exact bits. With FP32
  outputs its largest error is 1.4-5.9e-7 of Σ|wx|, the exact route's 2.2e-7 to 6.4e-6; with BF16
  outputs 99.8-100 % of outputs equal the exact route's. `infernix_offloaded_moe_ggml_test` holds
  the expert route to the exact one (every column within 2⁻⁶ normwise; 99.77-99.86 % of outputs
  equal) and a binary64 chain on sampled (token, slot) pairs, at 14,373 columns.
- **Prefill gate** (RTX 5090, CUDA 13.4, the GSQ-RCO IQ3_S import, quick corpus, 14,336-token windows
  at chunks 896 and 7,168, so the walk's MoE groups reach the expert tiles; jointly with the
  qualified paths, of which `gdn-f16-accumulate` acts in prefill):

  | KV | Floor KL / top-1 | KL excess (bound) / 1.5e-3 | Top-1 excess, points (bound) / 0.5 | NLL excess | p99.9 KL ratio | Result |
  |---|---|---|---|---|---|---|
  | BF16 | 0 / 0 | 5.7e-3 (7.0e-3) | +2.58 (2.88) | 3.9e-4 | ∞ (floor 0) | fails |
  | INT8 | 5.3e-3 / 2.48 % | 4.9e-4 (5.5e-4) | +0.11 (0.16) | 2.5e-5 | 1.11 | passes |
  | FP8 | 6.6e-3 / 2.80 % | 4.6e-4 (6.5e-4) | +0.08 (0.13) | 1.6e-4 | 1.13 | passes |
  | K8V4 | 1.09e-2 / 3.68 % | 2.5e-4 (5.4e-4) | −0.03 (0.03) | 7.1e-4 | 1.03 | passes |
  | NVFP4 | 1.36e-2 / 4.08 % | 3.5e-4 (7.3e-4) | +0.01 (0.08) | 5.6e-4 | 1.02 | passes |
  | K4V2 | 1.40e-2 / 3.96 % | 4.0e-4 (7.8e-4) | +0.01 (0.07) | 2.9e-4 | 1.09 | passes |
  | VQ2 | 2.00e-2 / 4.68 % | 0.6e-4 (3.7e-4) | +0.05 (0.10) | 3.2e-4 | 0.99 | passes |

  Every context bucket passes on the six. BF16 KV fails, and not through this path alone: the IQ3_S
  exact route with BF16 KV is the reference itself (floor 0), so any change of its arithmetic counts
  whole, and every change measured there moves it by about the same amount. Against the reference
  (mean KL, top-1 agreement, NLL change): `gdn-f16-accumulate` alone 5.9e-3, 97.38 %, +5.2e-4; this
  path alone (after `gdn-f16-accumulate` was removed there, below) 5.5e-3, 97.43-97.44 %, −0.9e-4 and
  −4.8e-4 at the two chunks; both together 5.6-5.7e-3, 97.40-97.45 %, +3.0e-4 / +4.7e-4. Either one
  takes about what INT8 KV's quantization takes (its floor, 5.3e-3), and the second adds nothing
  measurable (its increment over the first: KL −1.9e-4, bound 1.2e-4): most likely near-tied expert
  routing that any perturbation flips, as for `expert-a4-residual` (not measured). An increment
  measured first suggested the excess was `gdn-f16-accumulate`'s alone; the path's own run shows it
  is not. With floor 0 the absolute budgets (1.5e-3) admit no change of IQ3_S's arithmetic on BF16 KV.
- **Against the precise reference** (2026-10-20; the same artifact, corpus, chunks and joint
  set, 36 windows, 522,334 positions per route), the cell is decided on fidelity instead:

  | KV | Floor KL / top-1 | KL excess (bound) / 1.5e-3 | Top-1 excess, points (bound) / 0.5 | NLL excess | p99.9 KL ratio | Result |
  |---|---|---|---|---|---|---|
  | BF16 | 5.66e-3 / 2.60 % | −1.4e-4 (4.2e-5) | −0.05 (−0.01) | 3.9e-4 | 1.00 | passes |
  | INT8 | 5.74e-3 / 2.62 % | −0.8e-4 (−0.7e-5) | −0.02 (0.03) | 2.5e-5 | 0.93 | passes |
  | VQ2 | 2.01e-2 / 4.69 % | −1.8e-4 (8.3e-5) | −0.00 (0.05) | 3.2e-4 | 1.02 | passes |

  Every context bucket passes on the three. BF16 KV is registered for this path, whose kernels see
  no KV format and which changes no decode kernel (the decode criteria are not required), with
  INT8's timing. `gdn-f16-accumulate` is registered on IQ3_S with BF16 KV on the same footing
  (2026-10-20): it changes only chunked GDN calls, which decode reaches only through the prompt's
  state, and the prefill gate's later positions carry that state through many chunks; its BF16
  decode gate had failed against the old reference (above), whose exact-kernel scoring is the very
  arithmetic the path replaces, while at Op level the path is closer to FP64 than the exact route.
- **Decode gate** (plain, 256 segments, prompts of 512-8,192 tokens, whose prefill takes the dense
  tiles but not the expert tiles): INT8, the passing format with the lowest floor, passes (TV excess
  5.4e-4, bound 9.3e-4 of 4e-3; top-1 +0.10 points, bound 0.32; KL 2.4e-4; NLL −2.9e-4; p99.9 KL
  ratio 1.09; every prompt length). BF16, run as well, fails on a nonzero floor (TV 0.029): TV excess
  3.9e-3 (bound 4.34e-3 of 4e-3), top-1 +0.51 points (bound 0.75), p99.9 KL ratio 1.47, the excess
  in the 2,048- and 8,192-token prompts (TV 6.0e-3 and 5.3e-3, against 4.3e-4 at 512). The same
  holds for each path alone: `gdn-f16-accumulate` TV excess 4.2e-3 (bound 4.6e-3), top-1 +0.62
  points (0.84); this path alone 4.0e-3 (bound 4.45e-3), +0.48 points (0.70), p99.9 KL ratio 1.17,
  again in the 2,048- and 8,192-token prompts: a fixed set of fragile segments. No decode,
  verification or drafting kernel changes, so the decode criteria are not required (6.1, item 2).
- **`gdn-f16-accumulate` removed from IQ3_S with BF16 KV** (2026-10-19, the owner's decision): alone
  it fails both gates there (above); its registration rested on the 27B's gates (one gate per
  kernel), whose BF16 floors are not 0. IQ3_S with BF16 KV now runs both paths' exact counterparts.
- **Speed** (`infernix_bench`, INT8 KV, three rotated rounds, design §19.3.29): against the exact
  route, pp32768 3,839 → 5,113 tok/s (+33.2 %), pp65536 4,809 → 6,924 (+44.0 %), every round ahead;
  the dense tiles alone +20.5 % / +25.9 %. The other formats take INT8's timing (6.1, item 4): the
  path's kernels see no KV format, at the same shapes and widths. Server time to first token,
  `windows-2026.10.18` against this build (the path together with design §19.3.29's exact items;
  the README workload, INT8 KV): 128K 29.3-29.5 → 19.7-19.9 s, 250K 58.8-58.9 →
  39.2-39.4 s, 8K 2.16-2.17 → 1.62-1.65 s. Decode is unchanged: on the same text (the exact route, a
  fixed draft length, ABBA) the branch's second session ran 182.6 tok/s against the release's 182.3
  and 183.6; its first, right after a build, ran 174.5 (design §19.3.29).
- **Not qualified:** BF16 KV (above); other dense families (no kernels).

**`q4-w4a8`: int8 activations in the groupwise Q4 MLP gate/up (fails; not qualified).**
- **Selected by:** `--fast-path q4-w4a8` on artifacts whose text MLP gate/up is RowSplit
  `Q4_G64_FP16` (the official Qwen3.8-27B groupwise recipe; `GateUpFormat::GroupwiseQ4`),
  through `ExecutionSchedule::linear_routes` to `ops::linear_swiglu` with `LinearRoutes::Q4W4A8`.
- **What changes:** calls of at least 256 columns (prefill chunks; decode and verification stay
  narrower and keep their bits) quantize each token's activation to int8 against its own absmax and
  run an `mma.s8` kernel over the sign-extended Q4 codes: each 64-element group's dot product is
  exact in integers, its FP16 weight scale is folded in FP32, and the token scale applies at the
  end. The artifact's gate/up permits only 16-bit activations; the path overrides that permission
  for its calls, which is what the gate must show to be cheap. Within the route a column's bits do
  not depend on T or its place in the call.
- **Op qualification:** `infernix_linear_swiglu_q4_w4a8_test`, the int8 per-token criterion
  (relative L2 4e-2; its derivation is in the suite), at T 1-4,096, graph replay, exact bits below
  the threshold, and the A16 criterion on inputs int8 represents exactly. Passes (2026-10-15).
- **Cost:** 5,124 bytes of workspace per column of a gate/up call (37 MB at a 7,168-token chunk),
  below the exact route's 44.6 MB materialized-projection reservation up to about 8,700 columns.
- **Speed** (2026-10-15, RTX 5090, official Qwen3.8-27B groupwise artifact, INT8 KV,
  `infernix_bench`): prefill 3,349.7 → 3,741.8 tok/s at 4,096 tokens (+11.7 %) and 3,250.8 →
  3,624.5 at 16,384 (+11.5 %); decode 91.00 → 90.97 tok/s (unchanged: its calls are narrower than
  the threshold). Op level (cold L2, graph), the gate/up call at 0.71-0.80 of the exact route from
  T = 256. The upstream measurement (giveen/ninfer-ext b8a4ec826): 202 → 313 TFLOP/s at T = 1,024
  and 183 → 331 at 4,096.
- **Model-level acceptance: fails** (2026-10-15, quick corpus, the artifact's own a16 reference,
  four chunk sizes, 36 windows, 1.04 million positions per route). The artifact runs 16-bit
  activations, so its floor is small, and int8 per-token activations add several times it:

  | KV | Floor KL / top-1 | KL excess (bound) / budget | Top-1 excess, points (bound) / budget | NLL excess (perplexity ratio) |
  |---|---|---|---|---|
  | INT8 | 7.6e-4 / 0.93 % | 4.2e-3 (4.7e-3) / 1.0e-4 | +2.02 (2.24) / 0.09 | 2.5e-3 (1.0025) |
  | NVFP4 | 3.5e-3 / 2.24 % | 3.7e-3 (4.0e-3) / 3.5e-4 | +1.25 (1.38) / 0.22 | 1.3e-3 (1.0013) |

  Every criterion fails in both formats (p99.9 KL ratio 11.9 and 2.1), so the path runs in no
  configuration. Its route runs under `--a8-activations` (2026-10-27: the lossy opt-in, never a fast path
  or a default; [design §19.3.31](qwen3_8-flash-next-design.md)), on the groupwise 27B's prefill calls.

**Flag-forced configurations and BF16 extensions (2026-11-19, the owner's rule of that day: a fast path enabled
somewhere goes on wherever it measures faster, ahead of its gate).** RTX 5090, CUDA 13; NVIDIA's NVFP4-QAD 27B bit-exact
conversion with `--a16-activations` (16-bit everywhere: its own configuration, which no artifact has natively), INT8
KV, `infernix_bench` pp2048 + tg256 (prefill pp4096 and pp16384), each path alone and the candidates jointly against
the configuration without them, two rotated rounds, ratios paired within a round; the speculative arms at offsets 0 and
50000 of the bench corpus, where nearly every draft is accepted (DFlash2 7.97 of 8 at seven drafts, MTP 5.95 of 6 at
five): the best case for long drafts, so the speculative verdicts were re-decided on five real prompts (below):

| Path | Workload | Change (round 1 / round 2) | Registered |
|---|---|---|---|
| `batched-decode` | plain decode, 1 / 4 requests | +14.5 / +14.8 %, +12.1 / +12.4 % | yes |
| `single-column-decode` | plain decode, 1 / 4 requests | +14.8 % (`batched-decode`'s), +0.0 / +0.2 % | no (`batched-decode`) |
| `decode-split64`, `fp16-gdn-state` | beside `batched-decode`, 1 request | +0.5 %, +1.0 % | yes |
| `batch-split-attention` | beside `batched-decode`, 4 requests | -0.2 / -0.04 % | no |
| `idle-wide-prefill`, `gdn-f16-accumulate`, `prompt-pv8` | pp16384 (pp4096) | +4.6 / +4.7 % (+3.7 / +3.9), +0.9 / +1.1 % (+0.6 / +0.8), +0.22 / +0.22 % (level) | yes |
| `adaptive-speculation` | DFlash2 auto, 1 / 2 requests | +2.0 / +2.0 %, +3.2 / +3.2 % | yes |
| `adaptive-dflash` (the NVFP4 27B's round costs) | beside it, 1 / 2 requests | +38 % against seven fixed drafts, +4.9 % | no (real prompts, below) |
| `adaptive-mtp` | MTP, 1 / 4 requests, against five fixed drafts | -2.8 %, -1.6 % | no |
| `gumbel-sampling` | sampled MTP (0.7) | -0.5 to -2.0 % | no |
| `free-cache-resume` | `infernix-serve`, three 7-22K-token conversations, continuing-turn TTFT | 0.13-0.33 s -> 0.04-0.06 s (every conversation, ABBA) | yes |
| `preemption` | `infernix-serve`, a 16,640-token pool, four 3K prompts reserving 4,096 tokens | wall 5.99-6.00 -> 5.85-5.86 s, the same replies | yes |

MTP's `--draft-tokens auto` length there is five (+37 % against three; `auto_fixed_draft_tokens`). Each registered
path takes the NVFP4 27B's KV formats (the same kernels and shapes, 6.1). The prefill of the same pp + tg runs read about
1 % lower beside the faster decode (the power-cap clock carry-over measured for `batched-decode`, above). BF16 KV (ABBA,
pp2048 + tg256): `fp16-gdn-state` on the NVFP4 27B plain decode +0.81 / +0.32 % and MTP +0.64 / +0.68 % (that plain
run's prefill -1.48 / -0.61 %, its MTP run's +0.09 / +0.31 %), on the groupwise 27B +0.42 / +0.60 %; `q5-ksplit-mma`
on the groupwise 27B MTP +0.12 / +0.09 %: registered. `gumbel-sampling` on the groupwise 27B's sampled MTP -0.31 /
-0.31 %: not registered. Already decided and not re-timed: `batch-split-attention` alone on the groupwise 27B and the
35B-A3B (2026-10-22, level or behind), the 35B-A3B's `fp16-gdn-state`, `single-column-decode` and `gdn-f16-accumulate`,
the groupwise 27B's `batched-decode`, `adaptive-mtp` and `adaptive-dflash`.

Under `--a8-activations` (the same conversion and workloads; every NVFP4 and FP8 projection 8-bit at every width):
`idle-wide-prefill` pp4096 +5.7 / +6.0 % and pp16384 +6.4 / +6.7 %, `gdn-f16-accumulate` +0.6 / +1.3 % and +0.7 /
+1.1 %, `fp16-gdn-state` plain decode +0.40 / +0.44 %, `decode-split64` (alone +0.08 / +0.14 %, within the
spread; jointly +0.6 % at one request, +1.7 %
at four), `adaptive-speculation` DFlash2 +1.7 / +1.8 % and +2.9 / +2.9 % (one and two requests), `free-cache-resume`
continuing-turn TTFT 0.05-0.14 s -> 0.04-0.06 s (every conversation ahead), `preemption` wall 5.00-5.04 -> 4.72-4.73 s
(the replies differ by arm: the flag withdraws request invariance; 2,277 against 2,254 characters): registered on every
format (`decode-split64` INT8). Not registered: `batched-decode` and `single-column-decode` (-0.1 to +0.1 %: the 8-bit
projections keep their route at every width), `batch-split-attention` (-0.1 %), `prompt-pv8` (level), `adaptive-mtp`
(-4.2 % and -1.5 % against five fixed drafts), `gumbel-sampling` (-0.4 %), `adaptive-dflash` (+43 % against seven fixed
drafts and +5.6 % on the bench text, but slower on real prompts, below); five MTP drafts are +35 % against three, so
`--draft-tokens auto` drafts five there too.

The speculative verdicts on real prompts (the same conversion, INT8 KV, the CLI, five chat prompts: prose, tables, code
and a serving question of 1,763-2,491 tokens, and a 72-token question; greedy, 256 tokens, 2026-11-19). MTP, one run an
arm, decode tok/s summed over the five: under `--a16-activations` five fixed drafts 1,245.7, `adaptive-mtp` 1,193.9
(ahead only on the serving question), three fixed drafts 1,073.3; under `--a8-activations` 1,104.2, 1,074.4 and 941.5:
five fixed drafts stay `auto`'s length. DFlash2 `--draft-tokens auto` with the proposal head (`--lm-head-draft`) and
`adaptive-dflash` (A) against `--no-fast-path adaptive-dflash`, the fixed seven drafts (B), ABBA (the two rounds within
0.1 %). Whether the arms wrote the same text is known only for the question: the CLI keeps the visible answer, which
256 tokens reach on that prompt alone, and there the answers are identical under `--a16-activations` and differ under
`--a8-activations`. On the code and docs slices below, whose tokens are kept, the arms' texts differ, so these ratios
mix the policy with the text it leads to:

| Activations | Prose | Tables | Code | Serving | Question | Summed |
|---|---:|---:|---:|---:|---:|---:|
| `--a16-activations`, A tok/s | 210.2 | 354.2 | 282.4 | 198.3 | 450.2 | 1,495.2 |
| B / A | 1.206 | 1.018 | 1.119 | 1.086 | 0.884 | 1.032 |
| `--a8-activations`, A tok/s | 223.6 | 272.4 | 280.9 | 211.7 | 281.6 | 1,270.0 |
| B / A | 1.025 | 1.301 | 0.932 | 0.894 | 1.575 (texts differ) | 1.164 |

On `adaptive-dflash`'s qualification workload (`infernix_decode_quality_gen`, 24 slices of 1,280 tokens of Infernix's
code continued greedily and of its docs sampled at temperature 1, 384 tokens each, one request, ABBA) the fixed seven
were -2.2 % (code) and +3.9 % (docs) under `--a16-activations`, -3.5 % and -2.8 % under `--a8-activations` (wall
tok/s; the rounds within 0.1 %). `adaptive-dflash` was decided on the real prompts, the criterion set before these
runs, and is not registered under either flag: its losses there reach -17 to -37 % (the largest on the `--a8-activations` question, whose answers differ), the fixed length's -11.6 %, and a
policy whose sign changes with the workload is not measured faster. `--draft-tokens auto` with DFlash2 verifies seven
drafts there (`auto_fixed_draft_tokens`); its round costs stay the NVFP4 27B's for a forced `--fast-path
adaptive-dflash`. Open: the policy's round costs measured under each flag (the 8-bit code and docs wins suggest they
differ from the 4-bit route's). The default route on the same five prompts, for the record and not re-decided (its
qualification is the 2026-10-22 code and docs runs above): the fixed seven +1.6 % summed, ahead on three (prose
-2.7 %, tables +8.4 %, code +7.0 %, serving +2.9 %, question -7.5 %, where the arms' answers differ; the other
prompts' texts are not compared). The default route's settings were re-timed the same day on more workloads
(`adaptive-dflash` above): nothing changed.

### 6.8 Exact-route numerics changes

A change to exact-route bits (6.1) is recorded here with its gate, and so is the acceptance of a
reference ([lossless route](lossless-route.md)).

**Mistral 5 Nano BF16 prompt arithmetic (2026-12-19, default since
2026-12-20).** `--reproducible` or `--no-fast-path` gives the arm
without it.
GDP input, gates and output and latent down and up use BF16 tensor
cores at every prompt width in generation and scoring. The weights
and BF16 output boundaries stay fixed. Each output is one FP32 chain
over K whatever the width, so chunking does not change a result.
Replayed output tokens keep decode's kernels. `mxfp4-bf16-prompt` is
the same for the routed experts (exact weights, BF16 inputs, one FP32
chain, BF16 outputs). Since 2026-12-29 its calls of 1,536 to 14,336
columns keep the exact sums for experts that at most 16 of the columns
read, on the GPU or the CPU (design §16.15). `q8-dual-int8` runs the wide Q8 attention and FFN
matrices on two int8 limbs per activation, as Qwen4-35B-A3B does.
The prefill signature distinguishes the routes. All three are unavailable under
`--reproducible` and `--lossless`. They are registered with INT8 KV and A16
activations only, `q8-dual-int8` where the weight set has Q8 matrices. Criteria and results are in the
[design](mistral5_nano-design.md), §16.1.

**Mistral 5 Nano Q8 GDP parent (2026-12-18, experimental).** The
BF16-output 18432 × 3072 column-invariant projection, packed or split,
now rounds decoded weights to BF16 for tensor cores and sums four fixed
K partitions in FP32. This changes reproducible bits across builds. The
lossless route uses a separate projection. The independent projection and
GDP oracles passed on RTX 5090, as did solitary vs grouped columns, public
split prefill, replay, plain vs drafted draws and eight-lane pressure.
At 4096 prompt tokens, throughput rose 14–23% over SIMT. On the repeated
128-token prompt, median plain decode fell 0.2% and K1 rose 1.0%.
On 3404 scored targets with BF16 KV, PPL rose 7.72653 to 7.72773.
Mean top-256 KL against lossless and the serving reference decreased by
0.000066 and 0.000037, while top-1 agreement fell 0.47 and 0.24 percentage
points. The [design](mistral5_nano-design.md#93-gdp-parent-projection-conv-and-output)
describes the projection. This pilot leaves corpus qualification open.

**Qwen3.8-Flash-Next precise reference (accepted 2026-10-20; the gate reference since, by the
owner's decision).** Its three checks:
1. *More precise:* on the official FP8 import's blocks, with identical inputs, the mean relative
   error against the binary64 evaluation at the same BF16 points (`tools/flash_next/reference.py
   --bf16-boundaries`) falls from the exact route's to the reference's: projections 4.7e-3 → 3.6e-4,
   MoE 2.0e-3 → 6.2e-5, whole block 2.4e-3 → 4.2e-4; attention's largest error is about unchanged
   (5.7e-3 → 5.3e-3). Model-level KL cannot rank the two (it saturates), hence the block check.
2. *Still has teeth:* VQ2 KV measured as if it were a fast path (IQ3_S prefill, quick corpus) fails
   every criterion: KL excess 1.4e-2 against the 1.5e-3 budget.
3. *Sane floors:* the IQ3_S exact route's prefill floors against it are KL 5.7e-3 on BF16 and INT8
   KV and 2.0e-2 on VQ2, nonzero, where the exact-kernel reference gave BF16 KV a floor of 0.

**Faster reference arithmetic (2026-10-20).** The reference route spent over 99 % of its GPU time in
binary64 dot products (Nsight Systems over one gate window, RTX 5090, CUDA 13.4: recipe C 538 s, routed
experts 57.5 % and dense projections 42 %; IQ3_S 492 s, 59 % and 40 %), which the RTX 5090 runs at 1/64
of its binary32 rate. They now form each product exactly in binary32 (BF16 x times a weight of at most
16 significant bits; Q8 and dense NVFP4 weights split by an FMA; GGUF codes, with each sub-block's scale
and offset applied to its sums) and sum in double-binary32 arithmetic (Sum2 blocks of 32 terms joined by
AccurateDWPlusDW): within (4096 + 2 K) u² of the exact sum relative to the terms' magnitudes, against
binary64's 2 K 2^-53.
- Op oracles: all 255,750 outputs of `infernix_precise_linear_test` (every dense and GGUF format, BF16
  and FP32 outputs, widths 1-37) are correctly rounded, none lies within the route's error of a tie,
  and none differs from the binary64 loop; every routed-expert output of the four bank kinds equals the
  correctly rounded oracle, bit-identical in every placement.
- Against the binary64 reference on the IQ3_S prefill gate's corpus (quick, 14,336/7,168, BF16 KV,
  261,167 positions): 21 of 36 windows are bit-identical throughout. In the other 15 a rounding falls
  differently once (first differing scored position 0 to 6,003) and the difference propagates through
  later layers and tokens: 75.3 % of positions keep bit-identical target log-probabilities and top-64
  lists, KL from the binary64 reference is 1.47e-4, top-1 agreement 99.79 %, corpus NLL 1.226203
  against 1.226187. Two references that each round correctly except within their own error of a tie
  differ wherever an exact value lies inside either error band; over the window's billions of
  roundings a few do. Which op rounds differently first was not traced.
- Check 1 on the FP8 import is unchanged: KL against the binary64 evaluation 1.6477e-2, as before, and
  the block errors against it equal the binary64 reference's to three digits (projections 3.59e-4,
  MoE 6.2e-5, whole block 4.18e-4).
- Speed: recipe C's window takes 82 s of GPU time (538 s, 6.5x: NVFP4 experts 5.9x gate/up and 7.3x
  down, FP8 projections 9.9x, Q8 4.0x) and IQ3_S's 153 s (492 s, 3.2x: GGUF experts 3.3x gate/up and
  3.9x down, GGUF projections 2.8x, BF16 5.5x); the GGUF decoders are now the slowest part. The IQ3_S
  gate corpus scored at 98.3 tok/s (38.6 before) with the first version of the kernels, before the
  decode improvements the window profiles measure.
The owner adopted this arithmetic as the gate reference on 2026-10-20, with the IQ3_S prefill gate
(checks 2 and 3 and the `ggml-bf16-prefill` BF16 verdict) re-run against it the same evening (quick
corpus, 36 windows, chunks 896 and 7,168, `ggml-bf16-prefill` + `gdn-f16-accumulate`; the reference
pass took 37 minutes): the floors are BF16 5.67e-3, INT8 5.74e-3 and VQ2 2.01e-2 (check 3; 5.7e-3,
5.7e-3 and 2.0e-2 under the binary64 sums), VQ2's default runs as the candidate against BF16's still
fail every criterion (check 2: KL excess 1.44e-2, bound 1.68e-2, p99.9 ratio 3.64), and the joint
paths pass on BF16 (KL excess -1.43e-4, bound 4.1e-5; top-1 -0.04 points, bound 0.009; p99.9 ratio
1.007), INT8 (KL -7.9e-5, bound -6.0e-6) and VQ2 (KL -1.77e-4, bound 8.2e-5), as they did under the
binary64 sums.

**35B-A3B router logits in BF16 (2026-10-22, owner-approved).** The sparse MoE router rounds each
logit (and the shared expert's gate logit) to BF16 before the top-8 choice and the softmax, as the model
computes them (lossless-route.md §2: `l = bf16(x W_router)`); the reproducible route had kept the FP32
sums. Gate, main's reproducible route as base, against the lossless references (quick corpus, chunk 896;
decode at four requests, 256 segments): prefill KL excess -5.2e-4 (bound -1.6e-4) on BF16 KV and -6.1e-4
(-3.8e-4) on INT8, top-1 -0.10 points, corpus NLL -2.6e-4 and -3.7e-6, p99.9 ratio 0.84 and 0.88; decode
TV -9.5e-4 (bound -7.0e-4), top-1 -0.12 points, p99.9 ratio 0.73. It lowers the route's processing cost
against the design reference from 4.24e-3 to 3.72e-3; the MoE block's other BF16 rounding points
gave no further gain (tested the same day). Speed (ABBA, INT8 KV, one request): plain decode -0.01 %
(mixed), prefill +0.06 to +0.14 %, 16,384-token prompt decode +0.21 %; MTP decode -3.6 % on the bench's
one prompt came from that text's acceptance (597 rounds against 576, time per round unchanged), and over
16 prompts of the bench corpus the pooled acceptance length is 2.219 against 2.172 (+2.1 %; per prompt
+0.030, standard error 0.035; ahead on 9, behind on 6), so it costs nothing.

**35B-A3B Q8 shared-expert prefill (`15602c92`, NInfer `610f79e9d`).** The Q8 gate/up and down
prefill kernels of `Qwen3.6-35B-A3B` apply each 32-wide group's FP16 scale to the FP32 partial sum
and pass the SiLU output as a BF16 high/low pair, where the old route rounded each code × scale to
BF16 before the MMA. Against the FP64 oracle the worst relative L2 error fell 3× (Q4/Q5) and 5× (Q8);
prefill got 2.3-2.6 % slower, decode is unchanged. It shipped without the model-level gate 6.1 asks
for; the gate was run on 2026-10-18 (`compare-prefill`, the build before `15602c92` as base and the
current one as candidate, both `--reproducible`; `qwen3_6_35b_a3b.ninfer`, the quick corpus,
14,336-token windows at stride 7,168, chunks 896-7,168, 36 windows, 1,044,668 positions per route).
The reference route runs the same shared-expert kernels as the route that writes it, so the gate ran
against each build's reference:

| KV | Reference from | KL excess (bound) | Top-1 excess (bound) | Corpus NLL excess | p99.9 KL ratio | Verdict |
|---|---|---:|---:|---:|---:|---|
| INT8 | base build | 5.8e-5 (1.7e-4) | 2.1e-4 (3.8e-4) | -6.3e-5 | 1.01 | pass |
| INT8 | new build | -3.4e-5 (2.4e-5) | -3.0e-4 (-1.1e-4) | -6.3e-5 | 1.00 | pass |
| BF16 | base build | 7.7e-4 (1.0e-3) | 5.0e-3 (5.5e-3) | -3.0e-5 | 1.38 | fails top-1 and tail |
| BF16 | new build | -9.2e-4 (-7.0e-4) | -5.1e-3 (-4.5e-3) | -3.0e-5 | 0.72 | pass |

The KL and top-1 excesses change sign with the reference and are about equal in size, so they
measure which route the reference shares, not fidelity; BF16 KV shows it most because no KV
quantization hides it (the new build's BF16 KL against the old reference, 3.19e-3, is its INT8 KL).
The corpus NLL, which no reference enters, is lower with the new route in both formats, as the Op
oracle predicts. Under 6.1's rule for a change to the reference route, the new route is the more
precise one (its Op error is lower), so the new-build rows decide: every excess estimate is at most
zero and every criterion passes on both formats. The change stays on the exact route as a
precision fix, and the new route is the reference.

**Compensated chunked GDN (2026-11-09, candidates NQ-10, the owner's request to keep the error lower while
keeping as much speed as possible).** The chunked GDN prefill (`ops::gated_delta_net`, calls of 16+ tokens)
keeps the represented BF16 Q/K in its packet, with each token's inverse norms applied in FP32 after the
products, and carries the FP32 operands its prediction, control-matrix and state-update products round as
high/low pairs (after ninferpro `dbf36e6`'s compensated route); the readout keeps S in BF16. It is the
reproducible route's arithmetic on every Qwen3.5-family and Flash-Next artifact and the default route's
wherever `gdn-f16-accumulate` does not run (FP4-Local, the 35B-A3B, Dense8, recipe C). Against the Op's
FP64 oracle over every case of its test (Q/K heads 1-96, T 16-16,385, continuations, the stress inputs, and
weak decay at 32,769 and 131,073 tokens, which stay within the maxima): worst output relative L2 4.44e-3 →
2.45e-3 (raw Q/K 3.24e-3 → 2.46e-3), worst state 3.56e-3 → 6.0e-5 (raw 2.35e-3 → 3.4e-6). Cost: the Op takes 1.41-1.43x the uncompensated route's time (35B and
27B / FP4-Local heads, 4,096 and 16,384 tokens; `gdn-f16-accumulate` 0.86-0.97x); FP4-Local prefill (ABBA
x3, INT8 KV) pp2048 and pp16384 level, pp32768 -1.03 to -1.10 % (3 of 3). Not taken: S as a BF16 pair in
the readout too (output 1.69e-3, the state unchanged; 1.51-1.59x the Op time and pp32768 -1.41 to -1.58 %);
without the prediction pair (state 3.4e-4, 1.25x); the raw packet and update pair alone (state 9.8e-4,
1.07-1.12x). The model-level prefill and decode arms against the stored references and the golden
reproducible hashes have not been run for it (owed). `gdn-f16-accumulate` re-timed on FP4-Local against it
(2026-11-09, ABBA x3, INT8 KV): pp2048 and pp16384 level, pp32768 +1.19 to +1.42 %. Not registered there (the
owner's decision, 2026-11-09): FP4-Local's long prompts keep the compensated arithmetic (state 6.0e-5 against
`gdn-f16-accumulate`'s 9.8e-4).

**Chunked GDN on NInfer's warp-local structure (2026-12-05, a speed change that moves the default and
reproducible bits of every Qwen3.5-family, Qwen4 and Flash-Next artifact's chunked GDN calls).** The recurrence
takes NInfer's structure (a producer warp and a four-stage packet ring, consumer warps owning eight value columns
of every key in registers, movmatrix-transposed operands), prepare forms each Q/K head's Gram matrices once and
runs inside the recurrence kernel's spare CTAs, and the Compensated arithmetic changes: S in the prediction as a
BF16 pair (was a TF32 pair), the control-matrix products in FP32 FMAs (were TF32 pairs), the update's BF16 pair and
the readout's BF16 S unchanged (the owner's decision: the BF16 pair's +16 % worst raw-state error for 13 % of
the Op). Against the Op's FP64 oracle over its test: worst output 2.45e-3 / raw 2.46e-3 (unchanged), worst state
6.0e-5 / raw 3.9e-6 (was 6.0e-5 / 3.4e-6). `gdn-f16-accumulate` keeps its bits. Not taken: NInfer's single-term
arithmetic (single BF16 S and Delta, single TF32 control products; state 2.66e-3, raw output 3.67e-3, both beyond
the Op's limits). Op (RTX 5090, `gated_delta_net_bench --force-chunked`, cold L2, two rounds): 16/32 heads
51.8 → 33.3 us at 512 tokens, 346.8 → 203.4 at 4,096, 1,408 → 795 at 16,384; 16/48 heads 78.4 → 45.7,
563.7 → 309.9, 2,245 → 1,211. Qwen4-35B-A3B Dense8 prefill (INT8 KV, DFlash2, B N N B x3): pp4096
21,948 / 21,962 → 22,442 / 22,450 tok/s (+2.2 %), pp16384 21,123 / 21,183 → 21,611 / 21,614 (+2.2 %).

**Chunked GDN in FP16 pairs (2026-12-08, a precision and speed fix that moves the default and reproducible bits
of every artifact's chunked GDN calls again).** The release suite of windows-2026.12.07 found the BF16-pair form
above drifting in real models although it met the Op oracle: Flash-Next QAD Dense8 resume_cold 0.197 / 0.229 mean
|Δ log p| against its bound 0.115 (the 2026-12-02 kernel 0.024), the Dense8 n-gram tree test a 5.46-nat regret
(limit 5) and the Qwen3.6-35B-A3B DFlash tree test a 1.52-nat first difference (limit 1.5); the 2026-12-02 chunked
code passed all three. The prediction's residual V - K S is a small difference of large terms, so S's ~16 bits there are
amplified; the oracle's random inputs never converge to that regime. Restored precision, measured: a TF32 pair for
S passed every test (resume_cold 0.017) at +26 % / +28 % of the Op (16/32 and 16/48 heads, 4,096 tokens); a
three-term BF16 split passed (0.037; trees passed with separate accumulators) at +10 % / +14 %. A profile (Nsight
Compute, 16/32 heads) showed the consumer warps bound by the tensor pipe, an FP32-accumulate MMA ~32 cycles a
scheduler on the RTX 5090 (interleaving the readout and output products with the FP32 control products changed
nothing). The form taken: prepare publishes Q/K in FP16, each row scaled by the power of two that puts its norm in
(1/2, 1] (exact; NInfer's scale split, into FP16), the remaining factor in the control rows; S in the prediction
and the scaled Delta in the update as FP16 pairs, high accumulated in FP32 and the remainder, scaled by 2^8, in
FP16 at half the MMA cost; the readout takes S rounded to FP16 (was BF16); `gdn-f16-accumulate` reads the same
exact packet (its bits change, state 9.8e-4 -> 9.3e-4). FP64 oracle, worst over its test (limits unchanged):
output 1.86e-3 / raw 2.04e-3 (was 2.45e-3 / 2.46e-3), state 3.0e-5 (was 6.0e-5), raw state 5.3e-7 (was 3.9e-6)
except 3.9e-6 on new rows of near-zero norm (elements below FP16's normal range relative to the row); new
large-state cases (state to 1,310, V to 4,096) and a two-kernel case (96 value heads) pass. S or Delta beyond
65504 is outside the supported range (the high half saturates, the scaled remainder and its FP16 partial sum can
overflow). Op (RTX 5090,
`gated_delta_net_bench --chunked-only --qk-norm fused`, cold L2, one round against the BF16-pair form in the same
session): 16/32 heads 31.3 → 29.8 us at 512 tokens, 203.4 → 189.1 at 4,096, 799.8 → 797.3 at 16,384 (there both
forms run at the rate prepare feeds the fused kernel); 16/48 heads 45.7 → 42.2, 307.8 → 285.3, 1,200.9 → 1,121.4.
Real tests passed, on the Compensated form: Flash-Next QAD Dense8 resume_cold (0.074 for both drafters, bound 0.109:
passing, though above the TF32 pair's 0.017 and the 2026-12-02 kernel's 0.024, single runs each), resume_width,
prefill_width and the n-gram tree (worst regret 2.02); Flash-Next FP4-Local resume_cold (0.014, bound 0.1; 2.2x
its prefill-made 0.006, where Dense8's 0.074 is 2.7x and the TF32 pair's run 1.0x), resume_width and prefill_width;
the Qwen3.6-35B-A3B DFlash n-gram tree (closest first
difference 1.33 nats, limit 1.5); the 27B NVFP4 invariance and speculation invariance tests (both; their
reproducible arms). The 27B NVFP4's default route runs `gdn-f16-accumulate` (registered there), so its resume_cold
(0.057 / 0.050, bound 0.12) and three n-gram tree tests qualify that path on the new packet. End-to-end prefill was
not re-measured (the Op is faster at every shape timed); `gdn-f16-accumulate`'s Op time was not re-measured (its
prepare differs by a power-of-two mask and two multiplies a row, its recurrence not at all).

**Flash-Next resume_cold against the exact model (2026-12-09, a test change).** On Flash-Next NVIDIA Dense8 the
default route's decode-made resume stayed 0.173 (MTP) / 0.186 (DFlash2) mean |Δ log p| from a cold recompute, over
the old bound max(0.1, 4 x 0.0076); QAD Dense8 and FP4-Local passed. Against the lossless route on the same 16 tokens
the resumed continuation was 0.105 from the exact model and the cold one 0.165 (the reproducible route as reference:
0.112 / 0.188); a prefill-made resume and its cold run were both 0.023 from it. The decode-made state is the more
exact of the two, and the gap was the route's own distance from the exact model, which this model's own decoded text
makes larger than the fixed calibration prompt's. On the shipped kernel the gap was prompt-dependent (0.173 / 0.104 /
0.018 on three themes) and broad (14 of 16 tokens above 0.03); a leave-one-out over the artifact's seven selected
fast paths found none that carried it (those that kept the tokens left it at 0.167 to 0.173; the two that changed
the decoded text cannot be compared). Four chunked-GDN precision variants (the prediction's low term FP32-accumulated
or carried each step, the readout FP16-accumulated, a three-term FP16 ceiling at +40 % / +56 % of the Op) changed
the decoded text too, so the old statistic could not rank them, and the Op's FP64 oracle saw no difference; none was
kept. The test now checks what it was written for (a stale state: 3.99): the resumed continuations' mean |error|
against the exact model is within max(2 x, 0.05) of the cold continuations', over eight prompts since 2026-12-20 (one
prompt and 1.5 x before, which failed 3 of 32 healthy probes on Qwen4-35B-A3B Dense8 with the experts in VRAM and 10 of
32 in RAM). With 64 generated tokens missing from every resumed state it reads 4.3 x and fails; with them missing on one
prompt of the eight it reads 1.2 x and passes. It no longer reacts to the chunked
prefill's precision, which the old form caught on 2026-12-08 (above); the n-gram tree limits, which tripped on the
same regression, and the Op oracle still gate it, and the test prints both distances from the exact model.

**Qwen4-35B-A3B's q8 vocabulary head on tensor cores (2026-12-04, a speed change).** A `q8_g32_fp16` head with K =
2,048 and at least 32,768 rows (Qwen4-35B-A3B Dense8's [248320, 2048]) takes each 32-element group's dot product of
the codes and the BF16 x on the BF16 tensor cores (32 exact products summed in FP32) times the group's scale, instead
of FP32 FMAs of dequantized weights (`projection_fp32_q8_mma.cu`). Its bits change on every route of that artifact,
deterministic and column-invariant at every width. `infernix_projection_fp32_test` (FP64 oracle, the head's shape and
a 40,007-row case, 1-17 columns): worst error 1.3e-4 of the FP32 bound (the SIMT kernels' 1.0e-4 to 1.4e-4), column 0
equal to the one-column call at 3, 8, 9, 16 and 17. Speed: the call 324.7 / 325.6 / 327.5 us at 1 / 8 / 16 columns
against 303.6 / 490.2 / 1,115.3 (RTX 5090); Dense8, INT8 KV, 16 x (512 + 256): plain decode level, DFlash2 0.9 %
(one request) and 2.0 % (four) faster, with the same rounds and accepted drafts. The model-level prefill and decode arms
against the stored references and the golden reproducible hashes have not been run for it (owed with the postponed
quality runs).

**Qwen4-35B-A3B BF16 prompt experts (2026-12-05; off the reproducible route since 2026-12-20, next paragraph).** The
reproducible route's prompt class until then (and `--a16-activations`' prompts until 2026-12-12, with
`--no-fast-path expert-a4-residual-3` since) runs the routed and shared experts of every prefill call on BF16 tensor cores (`WideA16::kBf16`,
`ops/offloaded_sparse_moe/cuda/wide_expert_b16.cu`; qwen4_35b_a3b-design.md §9.4) in place of the exact integer
limbs: x and h as stored, each weight exactly c · S in BF16, one FP32 chain per output over K's 16-element blocks in
order, y = bf16(acc · 2^10 · α). Every job of a prompt call takes it, whatever its column count, so the route stays
deterministic and request-invariant; a prompt token's bits now differ from the limb route's (FP32 sums instead of the
exact sum rounded once) and from the same position computed by decode, which the prefix cache already keeps apart
(only prefill-computed state on the chunk grid without free cache resume). Decode, verification and `--lossless` are
unchanged. Oracle (`infernix_offloaded_moe_b16_test`, 32 experts of skewed popularity, top 8, the shared expert as the
call's last job, 9 to 16,384 columns, 224 sampled entries a call against FP64 sums over independently decoded
weights): h within 0.23-0.39 of 2^-6 max |h|; every output within 0.999 of half a BF16 ulp + (K/16 + 5) 2^-23
Σ|w h| over the route's own h; RMS error against the FP64 chain 0.955-1.000x the exact route's (the CPU engine's bits);
the same bits on a rerun, with every record staged, and for a column in sub-calls of 1, 5 and 24 columns (4,096 and
16,384); an Inf column's outputs the canonical NaN, the others unchanged. Op bench (RTX 5090, one layer's routed
experts in frames, 256 experts top 8, indicative): 4,096 columns 2,334-2,346 → 1,454-1,462 µs, 16,384 8,289-8,299 →
5,120-5,123 µs, 256 486-487 → 374 µs, 9 77-88 → 67 µs; end to end (`infernix_bench`, Dense8, INT8 KV, DFlash2
auto, `--a16-activations`, two runs each, untimed GPU) pp4096 15,935-15,949 → 18,841-18,853 tok/s, pp16384
15,749-15,763 → 18,364-18,367; `--reproducible` (no drafter) pp4096 18,951 tok/s, the BF16 route's rate. The model-level arms (prefill and decode against the lossless
reference, the golden reproducible hashes) are owed.

**Qwen4-35B-A3B BF16 decode experts (2026-12-22, the default route with resident experts; `--reproducible` and `--lossless` unchanged).**
Decode and verification calls of up to 32 columns run the routed experts on BF16 tensor cores (`NarrowA16::kBf16`,
`ops/offloaded_sparse_moe/cuda/narrow_b16_mma.cuh`; qwen4_35b_a3b-design.md §9.4) instead of in exact integers: the prompt class's arithmetic
with the sum in four chains instead of one. Oracle (`infernix_offloaded_moe_b16_test`, the prompt route's criteria, 1 to 32 columns, 8 to 192
sampled entries a call against FP64 sums): h within 0.19 to 0.34 of 2^-6 max |h|; every output within 0.999 of half a BF16 ulp + (K/16 + 5)
2^-23 Σ|w h| over the route's own h; RMS error against the FP64 chain 0.991 to 1.000 times the exact route's; the same bits on a rerun, with the
bank read in place and for a column in calls of 1, 2, 5, 8 and 24 columns; an Inf column gives the canonical NaN and changes no other column.
Decode against Dense8's own lossless reference (16,384 scored positions, DFlash2, four requests, INT8 KV): mean KLD 0.033674 ± 0.000929 with
the exact kernels and 0.033684 ± 0.000844 with these, the same top token at 92.92 and 92.97 % of the positions, perplexity 7.2749 and 7.2933
(the reference's 7.3091).

**Packed BF16 mixers in decode on tensor cores (2026-12-26, a change of the default and reproducible decode bits of the artifacts
that keep the checkpoint's BF16 mixers: Qwen4-35B-A3B FP8 and bit-exact, Qwen3.8-Flash-Next bit-exact).** Calls of 1 to 16
columns on `bf16_p12` mixers run `hyper_connection_mix_mma.cu` too, on the checkpoint's exact BF16 weights. Wider calls and
`--lossless` are unchanged, and so is a mixer that `--lora` changes: the merge leaves plain BF16, which keeps the fused route, so
an adapter that adds zero there no longer gives the base model's bits. A column's bits are the same at every width.
`infernix_hyper_connection_test` holds the route to the fused one's criteria against the FP64 oracle at both hidden sizes.
Mean KL divergence of decode from Qwen's BF16 model (283 texts of 512 tokens, 72,165 positions, the mean of four kinds, INT8 KV, one request with DFlash2) .0514 → .0515 on the bit-exact artifact (paired difference +.0001, 95 % interval −.0007 to +.0009) and .0238 → .0240 on FP8 with `expert-fp8-decode` in it (+.0002, −.0003 to +.0008). A decode round of one request with DFlash2 (infernix-serve, INT8 KV, RTX 5090, two starts an arm, seven replies a
start): bit-exact 4.653, 4.653 → 4.522, 4.529 ms (−2.7 %; −1.4 to −2.2 % on the replies whose text was the same in both arms); FP8
5.898, 6.153 → 5.977, 5.938 ms (−1.1 %, less than the 4.3 % between the two old starts). Tokens a round on the bit-exact
artifact +0.2 % (160 replies with the old mixers, 320 with the new; 95 % interval −0.9 to +1.4). Flash-Next was not
compared at model level.

**Q8 mixers in decode on tensor cores (2026-12-22, a change of the default and reproducible decode bits of the Dense8
artifacts of Qwen4-35B-A3B and Qwen3.8-Flash-Next).** Calls of 1 to 16 columns run `hyper_connection_mix_mma.cu`
(qwen4_35b_a3b-design.md §9.1). Wider calls, `--lossless` and artifacts with BF16 or `bf16_p12` mixers were unchanged (the
packed ones followed on 2026-12-26, below). A
column's bits are the same at every width. `infernix_hyper_connection_test` holds the route to the fused one's criteria against
the FP64 oracle at both hidden sizes. Forced decoding against Dense8's own lossless reference (Qwen4-35B-A3B, 16,320 positions,
DFlash2, four requests, INT8 KV), the build of 21 December against this one: with `--reproducible` mean KLD 0.032954 → 0.032519
(difference −0.00044, 95 % interval −0.00146 to +0.00068), on the default route 0.034496 → 0.033363 (−0.00113, −0.00319 to
+0.00052, with the BF16 experts above in it); the same top token at 92.98 → 93.11 and 93.10 → 92.76 % of the positions (± 0.20).
Flash-Next was not compared at model level.

**Inkling 2's global attention in 21 splits (2026-12-22, a change of the default and reproducible bits past 1,344 tokens of
context).** A row's 64-key units fold in 21 groups, not 32 ([Inkling design](inkling2_mini-design.md)); up to 21 units each is a
group of its own as before. `infernix_inkling2_attention_test` holds both to the oracle's criteria. Forced decoding of 512-token
chunks against the lossless model gives the same log-probabilities as the build before at all 12,240 positions on both routes.
Longer contexts were not compared at model level.

**Inkling 2's draws (2026-12-22, other tokens for the same seed on every route but `--lossless`).** Requests with top-k, top-p or min-p draw by
Gumbel noise, as those over the whole vocabulary did, so that a drafter can share it. The law is unchanged (the distribution
test of `infernix_gumbel_speculation_test`).

**Qwen4-35B-A3B exact prompt experts under `--reproducible` (2026-12-20, a change of that route's bits on the NVFP4
artifacts).** Resident experts' prefill calls run the exact integer limbs again, as offloaded ones always did, so a start
that falls back to experts in RAM gives the same output. Every kernel is one already qualified (the exact W4A16 narrow and
wide routes, one arithmetic at every width). The default and `--lossless` routes are unchanged.
`infernix_qwen4_expert_placement_real_test` (NVIDIA Dense8 and bit-exact, INT8 KV, DFlash2, 2026-12-20): 256
log-probabilities after prompts of 40, 700, 4,096, 4,396 and 9,000 tokens are bit-identical with the experts in VRAM and
in RAM, each on its default prefill chunk, and two chat prompts' 160 greedy ids equal, alone and together; on the code
before, every comparison of the two placements differed (the ids from tokens 28 and 27). The price is prompt speed
(`infernix_bench --reproducible`, Dense8, INT8 KV, no drafter, RTX 5090, old/new/new/old, three repetitions an arm):
pp4096 22,756-22,757 → 18,527-18,535 tok/s (−18.6 %), pp16384 22,450-22,459 → 17,989-18,025 (−19.8 %). The workspace
is unchanged. Its distance from the lossless reference was not measured again.

**Qwen4-35B-A3B hyper-connection prefill route (2026-12-05, a speed and precision change of both 35B artifacts'
default and reproducible bits).** Past 96 columns the mixers keep their private intermediates in FP32 (f, z, u; the
injects as FP32 dots of the injection rows' exact values over f) where the composed route rounded Rn, z, m and u to
BF16; the GEMM operands Rn and m stay BF16 (qwen4_35b_a3b-design.md §9.1, prefill route). Deterministic, and a
column's bits do not depend on the call's width or other columns past 96 columns; calls of up to 96 columns, decode,
verification and `--lossless` are unchanged. `infernix_hyper_connection_test` (FP64 oracle, Dense8's Q8 form, BF16,
bf16_p12 and the bit-exact artifact's split bf16_p12 form, 97 to 16,384 columns): RMS error 1.84-1.85e-3 of RMS x
against the composed route's 2.69e-3, worst output 0.21-0.31 of the composed route's bound, injects within 1e-5
relative. Speed: infernix_bench (INT8 KV, DFlash2 auto, B N N B, 2026-12-05) Dense8 pp4096 +0.5 %, pp16384 +0.8 %; the bit-exact artifact +1.1 %, +1.0 %. The model-level arms (prefill against the lossless reference, the golden reproducible hashes)
have not been run for it.
