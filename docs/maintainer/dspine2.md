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
- the target's head and its token embedding. Pass 1 takes the head's 2-bit screen where one is bound
  (`screened_head_rows`: the screen lists at least K rows a column, at most 128, and those alone are rescored exactly;
  the candidates are the K best of their exact logits), else the full head's logits (with `--lm-head-draft` the
  proposal head's, its rows mapped to token ids) and their K best. The tail reads its token's head row and embedding
  row in place: BF16, `bf16_p12` and Q8 tables directly (the embedding from the target's pinned host copy), a GGUF
  row-major table gathered into BF16 first; a GGUF head of 16-row tiles is refused.

At load the Parameters derive three Q8 tables from the target's head and embedding: the bridge's core head rows
`[8192, H]`, its core embedding transposed `[H, 8192]`, and the embedding's rows `[V, H]` (about 575 MB together).
The embedding copy is the one large cost: the target keeps its embedding in pinned host memory, and each bridge hop
mixes 512 dynamic rows for each of six senders a lane (about 12 MB of rows a lane a hop), which over the link would
cost more than the whole proposal.

## A round

One proposal runs ~350 kernels in one CUDA Graph per row count. Independent branches run on a side stream, the
Program's shared-expert stream, which is idle between Forward calls (`DSpine2SideStream`):

- the QSA selection runs beside the entry;
- a GDN layer's reader (its input projection, convolutions, state read and output) runs beside the QSA reader and the
  adapter;
- in each hop, the state norm and projection run beside the senders' read, and the router, clusters and dynamic
  logits run beside the core head;
- pass 1 runs beside the tail's first step up to its candidates' dots.

Each branch takes its linears' workspace from a span of the arena held until it joins.

On an RTX 5090 (Dense8, INT8 KV, the NVFP4 artifact, one lane, nsys, 2026-12-18) it took 1.28 ms against DFlash2's
0.36 ms plus its 0.09 ms context, before a verify graph of ~4.8 ms for both; at two rows (three drafts) 1.67 ms.
Before the kernel and branch work below it took 1.74 ms and 2.30 ms.

That work, in order of what it saved at one lane:

- the bitonic top-K over the vocabulary's logits went: pass 1 lists and rescores at least K rows and sorts those
  (`screened_head_rows`, `dspine2_topk_listed`);
- the hops' core head and core embedding moved to the sliced-K Q8 route at six columns: 20 and 21 µs to 10 and 14 µs;
- the side-stream branches;
- `pick` became one rank pass; `row_dots` became chunked loads; `bridge_embed_finish` became wide; the spine went
  from one CTA a lane to one a (lane, head);
- `tail_input` reads the token's embedding and head rows in place, two kernels fewer a step;
- the norms load their weights before the reduction; the QSA split's softmax became a warp per row.

Its largest remaining costs: the head's screen in pass 1 (116 µs, the target's screened-head kernel), the NVFP4
linears at 1-7 columns (~430 µs, near the DRAM rate), the Q8 linears (~250 µs, latency-bound at 6-7 columns), the QSA
reader's splits (78 µs) and about 200 small kernels.

`kResidentDSpine2ProposalCost` (0.37 plain rounds) prices the proposal in the calibrated draft length. Rounds of two
and three rows price it at 0.31 of a plain round until their own cycles are measured; rounds of four or more decode
plain (below).

## Speed against DFlash2

Qwen4-35B-A3B NVFP4 Dense8, INT8 KV, RTX 5090, 2026-12-18. DFlash2 is the bundled drafter (`--spec auto`); DSpine2 is
the NVFP4 artifact with `--draft-tokens auto`. Speeds are tok/s; ranges are 2-4 runs of 2 x 256 tokens a worker.

| Workload | DFlash2 | DSpine2 | DSpine2 before the speed work | Tokens a round (DFlash2 / DSpine2) |
|---|---|---|---|---|
| 1 lane greedy, short prompts | 844.8-936.4 | 638.2-683.8 | 621.5-667.4 | 4.3-4.8 / 3.9-4.4 |
| 1 lane sampled | 753.8-870.3 | 631.0-688.7 | 611.7-665.2 | 3.8-4.3 / 3.9-4.1 |
| 2 lanes greedy / sampled | | 689.2-734.1 / 674.9 | 656.7 / 652.2 | |
| 3 lanes greedy / sampled | | 751.1-753.1 / 740.7 | 678.2-722.8 (plain) | |
| 1 lane, 8,233-token C++ prompt | 453.1 | 433.6 | 393.0 | 2.12 / 2.61 |
| 1 lane, 10,640-token guide | 564.1 | 628.5 | 565.5 | 2.67 / 4.00 |

The DFlash2 and DSpine2 columns come from the same sessions. "Before the speed work" is the committed build, run
interleaved with the new one (A B B A) at one and two lanes, and from earlier the same day for the long prompts.

At one lane on short prompts the new build is 5.1 % faster greedy and 5.5 % faster sampled (means of four runs each),
with the same tokens a round. On short prompts its acceptance equals DFlash2's and its proposal still costs about
three times as much, so DFlash2 stays about 25 % faster. On long contexts DSpine2 accepts 23-50 % more drafts, since
it reads the target's own attention. It is now 11 % faster than DFlash2 on the 10,640-token guide and 4 % slower on
the 8,233-token code prompt. It is not faster on the common short-prompt case, so the launcher never makes it a
default, the recommended configuration keeps DFlash2, and `--spec auto` takes it only where `--draft-model` names it.

Measured choices (same conditions; the first four with the proposal before the speed work):

- `--draft-tokens auto` against a fixed 7: 621.5-658.4 against 557.7-607.7 tok/s at one lane (A B B A), so auto
  stays.
- The drafting head: the full head (screened) 668.1 greedy / 661.5 sampled against `--lm-head-draft` 598.7 / 665.1
  at one lane, so without either flag the full head drafts.
- `--draft-tree-nodes auto`: 675.1 greedy / 642.5 sampled against chains 668.1 / 661.5 (DFlash2 929.5 / 863.2 with
  trees), so trees stay opt-in as for DFlash2.
- Rounds of several requests: two-row rounds draft (`dflash2-rows`: 653-666 greedy / 646-661 sampled tok/s at two
  workers, against `dflash2-pairs` alone 587 / 560 and plain 520 / 547). With the old proposal, rounds of three or more
  rows decoded faster plain (three workers 701-706 drafting against 721 plain; four 767-769 / 795-796 against 857 /
  849-860). With the new one, three-row rounds draft and four or more decode plain (`rows_propose`, `--draft-tokens
  auto`, A B B A). Three workers drafted at 712.2-739.7 against 678.2-722.8 plain (+3.6 %). Four workers drafted at
  796.7-824.3 against 816.8-857.9 plain (−3.0 %).
- The bit-exact artifact's BF16 head packed to `bf16_p12` against kept BF16: 512.2-547.4 against 514.9-535.9 tok/s,
  with the same acceptance and 254 MB less VRAM, so it is packed. The drafter now reads the packed rows in place
  (534.0 / 535.4 tok/s greedy / sampled after the speed work).
- The tables' memory: the 540 MB Q8 embedding copy stays (above). Pass 1's listed form needs no `[V, N]` logits; the
  arena still plans them, because the unscreened and `--lm-head-draft` heads take that form, and the arena is sized
  by the largest of the Program's users.
- The proposal's cost priors after the speed work (0.37 a one-row round, 0.31 of a plain round at two and three rows)
  against the earlier ones (0.51, 0.48): 640.7-670.1 greedy / 658.2-670.8 sampled at one lane against 638.2-683.8 /
  631.0-688.7, level.
- KV storages, fixed 7 drafts, pooled tokens a round: INT8 3.07, FP8 3.33, NVFP4 2.95, `k8v4` 3.05, `bf16p` 3.25,
  FP16 GDN states 3.13.

## Verification

- `infernix_dspine2_test` (`tests/ops/test_dspine2.cpp`): every Op of `ops/dspine2.h` against a naive FP64 oracle of
  its formula at the drafter's shapes, the QSA reader in BF16, INT8, FP8, NVFP4 and `k8v4` storage (`bf16p` is
  checked by the acceptance above only); the row readers (`row_dots`, `gather_rows`, `bridge_embed`, `tail_input`)
  over BF16, Q8 and `bf16_p12` tables (the last packed by the loader's `bf16_p12_pack`, with escapes), `tail_input`
  by token and by lane, the listed top-K exactly (ties, a NaN, a column with fewer live rows than K) and the pick at
  K 64 and 128.
- `infernix_screened_head_test`: `screened_head_rows` (pass 1's form) on BF16 and Q8 heads at 64 ranks of 128 rows and
  at one: counts, distinct rows and padding, every listed logit against its FP64 dot, and the listed set against
  every row's FP64 screen score (the margin's or the ranks' best, up to the FP32 error of the cut).
- `tests/convert/test_dspine2.py`: the published config converts; another mathematics is refused; the folds.
- The model level: `tools/dspine2/accept.py` replays the bit-exact target's dumped states (server template, four
  prompts) through `reference.py` (K = 64 candidates, NVFP4 fake quantization): 3.98 / 4.55 / 2.12 / 2.39 tokens a
  round (pooled 2.94) against the engine's 3.87 / 5.11 / 1.97 / 2.79 (pooled 3.16) on the same target with BF16 KV
  and fixed 7 drafts. Per prompt they differ by up to 15 % (the texts diverge after the first rejection), pooled the
  engine is not below the oracle.
