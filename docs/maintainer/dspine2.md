# DSpine2

DSpine2 ([Tencent](https://github.com/Tencent/DSpine), model
[tencent/Qwen4-35B-A3B-DSpine2-b8](https://huggingface.co/tencent/Qwen4-35B-A3B-DSpine2-b8), Apache-2.0) is
Tencent's drafter for Qwen4-35B-A3B. Unlike [DSpine](dspine.md) (a masked block over a ring of tapped residuals),
it reads the target's own state at the drafted point: the paged K/V of its attention layers 23, 27, 31, 35 and 39
at the positions their QSA indexers select (2048 at most, the last 512 always), the Gated DeltaNet states of layers
34 and 38, and the mixer inputs of seven layers at the last three positions. Five layers of 2048 draft a block of
seven tokens; a "QSP" bridge of four hops writes candidate-cluster embeddings between them, and a causal tail
corrector rescores the target head's candidates step by step.

Infernix runs it from its own artifact beside a Qwen4-35B-A3B artifact: `--spec dspine --draft-model PATH`, or
`--spec auto --draft-model PATH` naming a DSpine2 artifact (`resolve_auto_speculative_backend`). Nothing finds one
beside the model, so without `--draft-model` the 35B keeps its bundled DFlash2 drafter. The drafter's proposal runs
inside the Program's DFlash2 round machinery (`dspine2_round_config`), so its drafts carry DFlash2's layout:
calibrated `--draft-tokens auto`, `dflash2-pairs` and `dflash2-rows`, `block-verification`, `--draft-tree-nodes`
trees, `--lm-head-draft`, n-gram copies beside it and every route DFlash2 takes run unchanged.

| Code | Owns |
|---|---|
| [`tools/convert/dspine2.py`](../../tools/convert/dspine2.py) | the artifact: its config, the reference's load-time folds and its refusals |
| [`models/qwen4/config.cpp`](../../src/models/qwen4/config.cpp) `parse_dspine2_config` | the drafter artifact's config |
| [`models/qwen4/load.cpp`](../../src/models/qwen4/load.cpp) `bind_dspine2` | its bindings beside the model's |
| [`models/qwen4/execution/parameters.cpp`](../../src/models/qwen4/execution/parameters.cpp) | its operands and the tables derived from the target's head and embedding |
| [`models/qwen4/execution/dspine2.cpp`](../../src/models/qwen4/execution/dspine2.cpp) | one proposal: entry, layers, bridge, pass 1, tail, trees |
| [`ops/dspine2.h`](../../include/infernix/ops/dspine2.h) | the drafter's own Ops (each with its reference step and rounding points) |
| [`tools/dspine2`](../../tools/dspine2) | the PyTorch model-level oracle (`reference.py`) and its replay of dumped target states (`accept.py`) |

## The artifact

The artifact's only component is `dspine2`, architecture `Qwen4DSpine2DraftModel`; it stores neither the token
embedding nor the head, which bind from the model at load. The converter folds what Tencent's loader folds (each
product formed in FP64 and rounded to BF16 once) and concatenates the projections that read one input, so every
projection the engine runs is one stored matrix; the in-block GDN layers' `conv_input` gains 64 zero rows (10,432 to
10,496, a geometry the NVFP4 linear takes). It refuses, before anything is written, a checkpoint whose config asks for
other mathematics than the reference at `eeca6fc78f8f` implements; the cluster centroids, which the reference does not
read at inference, are not stored.

```bash
python3 -m tools.convert \
  --model /path/to/Qwen4-35B-A3B-DSpine2-b8 \
  --components dspine2 \
  --recipe qwen4_35b_a3b_dspine2_nvfp4 \
  --name Qwen4-35B-A3B-DSpine2-NVFP4-Infernix \
  --out models/Qwen4-35B-A3B-DSpine2-NVFP4-Infernix.infernix
```

| Recipe | Projections | Size |
|---|---|---|
| `qwen4_35b_a3b_dspine2_nvfp4` (recommended) | every one of the 14 shapes the NVFP4 linear registers for it NVFP4 (MSE scales, 16-bit activations), the rest Q8 | 389 MB |
| `qwen4_35b_a3b_dspine2_nvfp4_mlp` | the layers' MLP NVFP4, the rest Q8 | 570 MB |
| `qwen4_35b_a3b_dspine2_q8` | every one `q8_g32_fp16` | 664 MB |
| `qwen4_35b_a3b_dspine2_bf16` | the checkpoint's BF16 | 2.27 GB |

The format changes acceptance and speed, never output: the target verifies every draft. Dense8, INT8 KV, eight lanes,
`--draft-tokens auto`, 2 x 256 tokens a worker (2026-12-18, RTX 5090), tok/s:

| Recipe | 1 greedy | 2 | 4 | 8 | 1 sampled | 8 sampled |
|---|---|---|---|---|---|---|
| NVFP4 | 627.7 | 522.1 | 861.2 | 1294.1 | 652.8 | 1266.4 |
| NVFP4-MLP | 637.5 | 544.0 | 856.9 | 1285.3 | 647.4 | 1261.6 |
| Q8 | 622.3 | 544.4 | 858.5 | 1283.8 | 582.8 | 1263.6 |

(These ran before `dflash2-pairs` and `dflash2-rows` took DSpine2, so two to eight lanes decoded plain.) The three
are level greedy; Q8 lost 11 % sampled at one lane, and NVFP4 leaves the most VRAM for KV cache, so it is the
recommended format. Pooled acceptance over four varied prompts was 2.97 tokens a round with NVFP4 (DFlash2 2.96).

## Where it reads the target

The Program keeps a ring of 64 positions a lane of one feature column each (`F = 8 H + 5 x 512 = 18,944` BF16 rows:
the mixer inputs of layers 20, 24, 28, 32, 34, 36 and 38, the final mixer output and the five index queries),
written by the round's materialize call. A proposal reads, per lane:

- the target's paged K/V of the five attention layers at the positions its QSA indexer selects, read in place in any
  storage but the vector-quantized ones: BF16, `bf16p`, INT8, FP8, NVFP4 and `k8v4` (`dspine2_qsa_attention`; rotated
  keys and values are read by rotating the query and the merged output instead, as the codecs' normalized Hadamard is
  its own inverse). `vq2` and `k4v2` are refused at startup;
- the GDN states of layers 34 and 38, FP32 or FP16 (`fp16-gdn-state`), read in place;
- the target's head (pass 1: its 2-bit screen where bound, else the full head; with `--lm-head-draft` the proposal
  head, its rows mapped to token ids) and its token embedding. A `bf16_p12` head or a GGUF row-major head is gathered
  by row into BF16; a GGUF head of 16-row tiles is refused.

At load the Parameters derive three Q8 tables from the target's head and embedding: the bridge's core head rows
`[8192, H]`, its core embedding transposed `[H, 8192]`, and the embedding's rows `[V, H]` (about 575 MB together).

## A round

One proposal runs ~370 kernels in one CUDA Graph per row count. On an RTX 5090 (Dense8, INT8 KV, the NVFP4
artifact, one lane, nsys, 2026-12-18) it took 1.74 ms against DFlash2's 0.36 ms plus its 0.09 ms context, before a
verify graph of ~4.8 ms for both; at two, three and four rows 2.31, 2.57 and 2.72 ms. Its largest costs: the Q8
small linears (58 launches, 324 us, latency-bound), the NVFP4 linears (~470 us), the screened pass 1 (121 us), the
QSA reader (85 us) and ~280 other small kernels. `kResidentDSpine2ProposalCost` (0.51 plain rounds) prices it in the
calibrated draft length; a two-row round prices it on its own measured cycles (no prior), and rounds of three or
more rows decode plain (below).

## Speed against DFlash2

Qwen4-35B-A3B NVFP4 Dense8, INT8 KV, RTX 5090, 2026-12-18, tok/s (DFlash2: the bundled drafter, `--spec auto`; DSpine2:
the NVFP4 artifact, `--draft-tokens auto`):

| Workload | DFlash2 | DSpine2 | Tokens a round (DFlash2 / DSpine2) |
|---|---|---|---|
| 1 lane greedy, short prompts | 910.8 | 621.6-668.1 | 4.4-4.9 / 3.9-4.4 |
| 1 lane sampled | 799.5 | 621.5-661.5 | |
| 8 lanes greedy | 1274.8 | 1249.0-1294.1 | |
| 1 lane, 8,233-token C++ prompt | 471.6 | 393.0 | 2.12 / 2.56 |
| 1 lane, 10,640-token guide | 586.9 | 565.5 | 2.67 / 3.88 |

On short prompts its acceptance equals DFlash2's and its proposal costs four times as much; on long contexts it
accepts 21-45 % more drafts (it reads the target's own attention), which narrows but did not close the gap. It was
not faster than DFlash2 in any measured case, so the launcher never makes it a default and the recommended
configuration keeps DFlash2; `--spec auto` takes it only where `--draft-model` names it.

Measured choices (same conditions):

- `--draft-tokens auto` against a fixed 7: 621.5-658.4 against 557.7-607.7 tok/s at one lane (A B B A), so auto
  stays.
- The drafting head: the full head (screened) 668.1 greedy / 661.5 sampled against `--lm-head-draft` 598.7 / 665.1
  at one lane, so without either flag the full head drafts.
- `--draft-tree-nodes auto`: 675.1 greedy / 642.5 sampled against chains 668.1 / 661.5 (DFlash2 929.5 / 863.2 with
  trees), so trees stay opt-in as for DFlash2.
- Rounds of several requests: two-row rounds draft (`dflash2-rows`: 653-666 greedy / 646-661 sampled tok/s at two
  workers, against `dflash2-pairs` alone 587 / 560 and plain 520 / 547); rounds of three or more rows decoded faster
  plain (three workers 701-706 drafting against 721 plain, four 767-769 / 795-796 against 857 / 849-860), so with
  `--draft-tokens auto` they decode plain (`rows_propose`; checked after: 724 at three, 856 / 850 at four).
- The bit-exact artifact's BF16 head packed to `bf16_p12` (and gathered by the drafter) against kept BF16:
  512.2-547.4 against 514.9-535.9 tok/s, the same acceptance, 254 MB less VRAM: it is packed.
- KV storages, fixed 7 drafts, pooled tokens a round: INT8 3.07, FP8 3.33, NVFP4 2.95, `k8v4` 3.05, `bf16p` 3.25,
  FP16 GDN states 3.13.

## Verification

- `infernix_dspine2_test` (`tests/ops/test_dspine2.cpp`): every Op of `ops/dspine2.h` against a naive FP64 oracle of
  its formula at the drafter's shapes, the QSA reader in BF16, INT8, FP8, NVFP4 and `k8v4` storage (`bf16p` is
  checked by the acceptance above only).
- `tests/convert/test_dspine2.py`: the published config converts; another mathematics is refused; the folds.
- The model level: `tools/dspine2/accept.py` replays the bit-exact target's dumped states (server template, four
  prompts) through `reference.py` (K = 64 candidates, NVFP4 fake quantization): 3.98 / 4.55 / 2.12 / 2.39 tokens a
  round (pooled 2.94) against the engine's 3.87 / 5.11 / 1.97 / 2.79 (pooled 3.16) on the same target with BF16 KV
  and fixed 7 drafts. Per prompt they differ by up to 15 % (the texts diverge after the first rejection), pooled the
  engine is not below the oracle.
