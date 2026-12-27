# DSpine2

DSpine2 ([Tencent](https://github.com/Tencent/DSpine), model
[tencent/Qwen4-35B-A3B-DSpine2-b8](https://huggingface.co/tencent/Qwen4-35B-A3B-DSpine2-b8/tree/52c91fbb36fb9e9e6de6300869b931fd9b18c97e), revision `52c91fbb`, Apache-2.0) is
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
| `qwen4_35b_a3b_dspine2_bf16` | the checkpoint's BF16 | 1.25 GB |

The recommended artifact is published as [Qwen4-35B-A3B-DSpine2-NVFP4-Infernix](https://huggingface.co/wallawalla47/Qwen4-35B-A3B-DSpine2-NVFP4-Infernix).
The format changes acceptance and speed only: the target verifies every draft. Dense8, INT8 KV, eight lanes,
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
  its own inverse). `k4v2` is refused at startup;
- the GDN states of layers 34 and 38, FP32 or FP16 (`fp16-gdn-state`), read in place;
- the target's head and its token embedding. Pass 1 takes the head's 2-bit screen where one is bound
  (`screened_head_rows`: the screen lists at least K rows a column, at most 128, and those alone are rescored exactly;
  the candidates are the K best of their exact logits), else the full head's logits and their K best. With
  `--lm-head-draft` the proposal head's 2-bit screen lists its shortlist's rows (131,072 tokens) and the text head
  scores the listed ones, so only that screen and the rows' token ids are loaded, not the proposal head's own rows.
  Without its screen (`--no-head-screens`, an artifact converted without it) or beside a GGUF text head, which cannot
  score rows in place, pass 1 runs the whole proposal head. The tail reads its token's head row and embedding
  row in place: BF16, `bf16_p12` and Q8 tables directly (the embedding from the target's pinned host copy), a GGUF
  row-major table gathered into BF16 first; a GGUF head of 16-row tiles is refused.

At load the Parameters derive three Q8 tables from the target's head and embedding: the bridge's core head rows
`[8192, H]`, its core embedding transposed `[H, 8192]`, and the embedding's rows `[V, H]` (about 575 MB together).
The embedding copy is the one large cost: the target keeps its embedding in pinned host memory, and each bridge hop
mixes 512 dynamic rows for each of six senders a lane (about 12 MB of rows a lane a hop), which over the link would
cost more than the whole proposal.

## A round

One proposal runs about 310 kernels in one CUDA Graph per row count. Two things keep the gaps between them small:

- **Fused projections** (`dspine2_linear`): the SiLU, residual add, CLSM gate or SwiGLU after a projection runs where
  the projection stores its value. The value is rounded to BF16 first, so the result is bit for bit the projection
  followed by the elementwise Op. One schedule adds in another order than the projection's own (NVFP4 [4096, 6144] at
  one lane), where a value next to a BF16 tie may round to the other side. The fused form covers the drafter's Q8 and
  NVFP4 shapes at one to eight lanes, 45 kernels a proposal with the NVFP4 artifact; another format, and the bridge's Q8
  SwiGLU, take the two Ops.
- **Programmatic launches**: every DSpine2 kernel starts with `pdl::enter()` and is captured as a programmatic
  dependent of the kernel before it. An input another kernel writes therefore carries no `const __restrict__`
  ([Op development](op-development.md)).

Independent branches run on a side stream, the
Program's shared-expert stream, which is idle between Forward calls (`DSpine2SideStream`):

- the QSA selection runs beside the entry;
- a GDN layer's reader (its input projection, convolutions, state read and output) runs beside the QSA reader and the
  adapter;
- in each hop, the state norm and projection run beside the senders' read, and the router, clusters and dynamic
  logits run beside the core head;
- pass 1 runs beside the tail's first step up to its candidates' dots.

Each branch takes its linears' workspace from a span of the arena held until it joins.

**Stopping the tail early.** The tail drafts one token a step, about 50 µs each, and the calibrated length often
verifies only some of the seven. A one-row proposal with `--draft-tokens auto` is therefore a gated graph chain
(`run_proposal`, `tail_gates`). After drafts 3 and 4 a gate (`graph_gate_draft_length`) asks whether some longer draft is
expected to beat every length made so far in tokens per time. It uses the lane's calibrated acceptance for the drafts
made and assumes 0.7 for each later one. If none is, the remaining steps do not run. The gate marks the stop with a NaN
confidence, and the host takes the drafts before it and prices the skipped steps out of the round. A gate costs about
14 µs of device time. A fixed `--draft-tokens`, and rounds of two and three rows, draft the whole block.

**Choosing the length of a sampled row.** The tail computes each draft from the ones before it as they were drawn, so there is no
pilot chain to read, as DFlash2 and DSpine have. A sampled row's confidence at a step is the draw's expected probability,
`sum_r q(r) q_1(r)` over the step's 16 candidates: it depends on the earlier drafts, not on this one. The verified length is then
chosen draft by draft (`sequential_draft_length`): whether draft j + 1 is verified follows from the first j + 1 confidences alone,
with 0.7 for every later one, and the walk stops at the first draft that does not pay. A length chosen from all confidences at once
would verify a draft or not because of what followed from its own value, which skews the output's law
([dflash.md](dflash.md#confidence-of-a-sampled-row)). Greedy rows, and rounds without a sampled one, keep the best length over the
whole block.

**Candidates.** Pass 1 keeps 128 candidates a position for the tail to rescore (`DSpine2Config::candidates`; the
checkpoint's own is 1,024). It kept 64 until 2026-12-20; 128 takes the same time.

**Context only where a round can draft.** With resident experts and `--draft-tokens auto`, rounds of four or more rows
decode plain, so they write no drafter context (`keeps_context`) and no verify or proposal graph is made for them. A lane
drafts again once the ring holds its last three positions without a gap (`drafter_live`, `Lane::dflash_run`). A prefix
snapshot taken across a gap saves no draft frontier.

On an RTX 5090 (Dense8, INT8 KV, the NVFP4 artifact, one lane, nsys) all seven steps take 1.22 ms (2026-12-19) against DFlash2's
0.36 ms plus its 0.09 ms context, before a verify graph of ~4.87 ms for both. It took 1.74 ms first and 1.28 ms after
the work of 2026-12-18 (at two rows and three drafts 2.30 and 1.67 ms; not profiled since).

The work of 2026-12-18, in order of what it saved at one lane:

- the bitonic top-K over the vocabulary's logits went: pass 1 lists and rescores at least K rows and sorts those
  (`screened_head_rows`, `dspine2_topk_listed`);
- the hops' core head and core embedding moved to the sliced-K Q8 route at six columns: 20 and 21 µs to 10 and 14 µs;
- the side-stream branches;
- `pick` became one rank pass; `row_dots` became chunked loads; `bridge_embed_finish` became wide; the spine went
  from one CTA a lane to one a (lane, head);
- `tail_input` reads the token's embedding and head rows in place, two kernels fewer a step;
- the norms load their weights before the reduction; the QSA split's softmax became a warp per row.

The work of 2026-12-19 took it from 1,282 to 1,220 µs at one lane (seven drafts, whole-graph nsys traces), about 1 % of
a round. Programmatic launches saved 42 µs and the fused projections 7. A SIMT schedule for the tail's fused gate/up
saved 10: two warps a row, each with a gate row and its up row. The GPU moved between two speeds in some captures,
also within one: in the slower state the verify graph takes ~5,020 µs and the proposal 7-8 % longer, in the old build
(1,386 µs) as in the new (1,309 µs). The cause is not established; the figures here are from the faster state. Tried
and not kept:

- the tail's embedding row from the device's Q8 copy instead of the target's host table: 10 µs less, but end to end
  one lane decoded 1.5-2.5 % slower greedy and 1-4 % faster sampled, so no gain was shown;
- the same SIMT schedule for the tail's query/key/value projection: 2 µs.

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

By lanes, with the build of 2026-12-19, on an eight-lane server (`--max-context 16384`, four short prompts, 256 tokens
a request; means of two runs in the order DSpine2, plain, DFlash2 and back), tok/s greedy / sampled:

| Requests | DSpine2 | DFlash2 | No drafter (`--spec off`) |
|---|---|---|---|
| 1 | 524 / 512 | 607 / 610 | 336 / 333 |
| 2 | 689 / 701 | 826 / 796 | 564 / 562 |
| 3 | 713 / 725 | 951 / 927 | 731 / 726 |
| 4 | 854 / 847 (plain rounds) | 1023 / 989 | 872 / 869 |
| 5 | 986 / 981 (plain rounds) | 1078 / 1040 | 1005 / 997 |
| 6 | 1094 / 1081 (plain rounds) | 1165 / 1133 | 1115 / 1101 |
| 7 | 1193 / 1176 (plain rounds) | 1194 / 1183 | 1222 / 1196 |
| 8 | 1286 / 1258 (plain rounds) | 1278 / 1266 | 1307 / 1278 |
| 1, 8,233-token C++ prompt, greedy | 458 | 470 | 328 |
| 1, 10,640-token guide, greedy | 646 | 590 | 327 |

On these prompts DSpine2 gains over no drafter at one and two requests only. At three it is level (one of its two
greedy runs was 696 against 731), and from four on its plain rounds run 1.5-2.5 % under a server without a drafter,
which stores no drafter context. DFlash2 is 14-33 % faster than DSpine2 at one to four requests and 5-9 % at five and
six. The speeds are not comparable with the table above, whose runs used two of the four prompts. KV capacity: 698,432 tokens against
DFlash2's 724,416 and 802,304 without a drafter.

Against the build before it (one to three requests, A B B A, the same day), the new one was 1.2 % faster greedy at one
request and 1.8 % and 1.2 % on the long prompts; sampled, and at two and three requests, it was within 0.7 %. (That
build lacked the tail's SIMT schedule, worth 0.2 % of a round.)

The work of 2026-12-20 (the tail's gates, 128 candidates, no context in rounds of four or more) against the build above,
on an eight-lane server, the four short prompts, 256 tokens a request, tok/s greedy / sampled. Means of two runs, in the
order before, gates alone, new and back; a cell's two runs differed by up to 2.8 %:

| Requests | Before | Gates alone (64 candidates) | New | New against before |
|---|---|---|---|---|
| 1 | 518 / 522 | 530 / 534 | 536 / 527 | +3.4 % / +1.0 % |
| 2 | 687 / 686 | | 697 / 696 | +1.4 % / +1.5 % |
| 3 | 734 / 735 | | 737 / 735 | +0.4 % / −0.1 % |
| 1, 8,233-token C++ prompt, greedy | 453 | 459 | 464 | +2.4 % |
| 1, 10,640-token guide, greedy | 657 | 661 | 678 | +3.2 % |

128 candidates so gained 1-3 % over 64 but for sampled short prompts, where they ran 1.3 % slower, inside the spread of
the runs. Rounds without drafter context (means of two runs, gates after drafts 3 and 5) ran 839 / 849 tok/s at four
requests against 827 / 837 before, 1104 / 1098 against 1096 / 1080 at six and 1298 / 1277 against 1294 / 1256 at eight;
without a drafter 858 / 868, 1118 / 1099 and 1303 / 1283 (one run). The eight-lane server's KV capacity rose from 698,432
to 701,504 tokens. DFlash2 was not run again, so against the table above it stays 13-29 % faster than DSpine2 at one to
three requests on short prompts.

On the agentic replay (`bench/agentic_ab`, seed 43, scale 1.0; the build of 2026-12-18), DSpine2 decodes faster than DFlash2 one request at a
time. The replay sends 130 requests of 25K-125K-token prompts, averaging 42-44K and about 90 % served from cache,
with `--max-context 262144` and two lanes. The arms ran in the order DFlash2, DSpine2, DFlash2, from one build, once
greedy and once sampled (2026-12-18; DSpine2 against the second DFlash2 arm):

| Metric | Greedy | Sampled |
|---|---|---|
| Output tok/s, one request decoding | 579 against 537 (+7.9 %) | 533 against 500 (+6.6 %) |
| Decode rounds/s, one request decoding | 164.5 against 211.5 (−22.2 %) | 159.3 against 213.8 (−25.5 %) |
| Tokens a round, one request decoding | 3.52 against 2.54 (+38.6 %) | 3.35 against 2.34 (+43.0 %) |
| Output tok/s, all decoding at the run's batching | 687 against 627 (+9.4 %) | 576 against 594 (−3.1 %) |
| Average TTFT, continuing turns | +5.5 % | −14.1 % |

- **Order effect:** the two DFlash2 arms differed by 0.1-0.5 % on the rate rows.
- **TTFT:** it moved 7.4 % between the two DFlash2 arms of the sampled run, so it is queueing noise here.
- **Prompt length:** by prompt length, the requests decoding alone ran 3-30 % faster under 32K tokens, −0 to +4 % at
  32-64K and +4-8 % at 64K and over. The groups hold 6-13 requests each.
- **Greedy text:** the greedy arms did not write the same text, because the verify widths change the numerics.
  DSpine2's greedy arm wrote 117,243 tokens against 92,891, so its wall time (+12.6 %) is not comparable.
- **KV capacity:** its weights and tables cost the KV pool 27,584 tokens: 756,864 against 784,448 (−3.5 %).

The sampled replay again with the build of 2026-12-20 (DSpine2, then DFlash2, one run each, the same seed):

| Metric | DSpine2 against DFlash2 |
|---|---|
| Output tok/s, one request decoding | 546 against 501 (+9.1 %) |
| Decode rounds/s, one request decoding | 165.7 against 211.7 (−21.7 %) |
| Tokens a round, one request decoding | 3.30 against 2.37 (+39.4 %) |
| Output tok/s, all decoding at the run's batching | 586 against 581 (+0.8 %) |
| Average TTFT, all turns / continuing turns | +1.9 % / −0.6 % |
| Median / 90th-percentile TTFT | −9.6 % / +13.8 % |
| KV capacity | 756,800 against 784,448 tokens (−3.5 %) |

DSpine2's rounds ran 4.0 % faster than in the sampled replay of 2026-12-18 (165.7 against 159.3 a second), with DFlash2's
1.0 % slower. By prompt length, the requests decoding alone ran 17 % faster than DFlash2's under 32K tokens, 11 % at
32-64K and 6 % at 64K and over (6-9 requests a group). The round speed covers the work of both 2026-12-19 and 2026-12-20, which the replay did not separate. The greedy
replay was not repeated.

With the routed experts in RAM (the FP8 artifact with its own n-gram volume, INT8 KV, four lanes, `--max-context 32768`,
256 tokens a request, 2026-12-20; DFlash2 as the launcher's `auto` with the proposal head), tok/s greedy / sampled, means of
two runs. DSpine2's ran about 15 minutes after DFlash2's, not interleaved:

| Requests | DFlash2 | DSpine2 | DSpine2 against DFlash2 |
|---|---|---|---|
| 1 | 324 / 320 | 298 / 302 | −8.0 % / −5.7 % |
| 2 | 463 / 449 | 423 / 407 | −8.6 % / −9.3 % |
| 4 | 605 / 542 | 523 / 496 | −13.5 % / −8.3 % |
| 1, after 8,233 tokens of C++, greedy | 258 | 276 | +6.7 % |
| 1, after a 10,640-token guide, greedy | 306 | 348 | +13.9 % |

Tokens a round were 2.50-2.55 against 2.37-2.48 at one request, 2.31-2.37 against 1.84-1.91 after the C++ and 3.16-3.20
against 2.33-2.35 after the guide. Its round prices are estimates there (`kDSpine2ProposalCost`) and rounds of up to seven
requests draft, as DFlash2's do; neither was tuned. Until `drafter_bytes` was fixed that day the FP8 artifact did not start
with this drafter. On NVIDIA's Dense8 artifact (one run each, one request) it decoded 543 / 525 against 630 / 609, and 486 and
602 against 500 and 556 after the two long prompts.

Measured choices (same conditions; the first four with the proposal before the speed work):

- `--draft-tokens auto` against a fixed 7: 621.5-658.4 against 557.7-607.7 tok/s at one lane (A B B A), so auto
  stays.
- The drafting head: without either flag the full head drafts, through its screen. `--lm-head-draft` scored every row of
  the proposal head at first (598.7 greedy / 665.1 sampled against 668.1 / 661.5). Through its screen (2026-12-19) its
  proposal is the shorter one (1,172 µs against 1,220; unscreened 1,418), and on short prompts it decoded 1-3 % faster
  greedy at one request. After the long prompts it accepted fewer drafts and decoded 1-5 % (C++) and 4-8 % (guide)
  slower, so the full head stays the default.
- `--draft-tree-nodes auto`: 675.1 greedy / 642.5 sampled against chains 668.1 / 661.5 (DFlash2 929.5 / 863.2 with
  trees), so trees stay opt-in as for DFlash2.
- Rounds of several requests: two-row rounds draft (`dflash2-rows`: 653-666 greedy / 646-661 sampled tok/s at two
  workers, against `dflash2-pairs` alone 587 / 560 and plain 520 / 547). With the old proposal, rounds of three or more
  rows decoded faster plain (three workers 701-706 drafting against 721 plain; four 767-769 / 795-796 against 857 /
  849-860). With the new one, three-row rounds draft and four or more decode plain (`rows_propose`, `--draft-tokens
  auto`, A B B A). Three workers drafted at 712.2-739.7 against 678.2-722.8 plain (+3.6 %). Four workers drafted at
  796.7-824.3 against 816.8-857.9 plain (−3.0 %). With the build of 2026-12-19 (A B B A, eight lanes, greedy / sampled)
  drafting cost 7.6 / 4.8 % at four workers, 6.8 / 3.2 % at five, 5.6 / 3.5 % at six, and was level at seven and eight,
  so the gate stays.
- The bit-exact artifact's BF16 head packed to `bf16_p12` against kept BF16: 512.2-547.4 against 514.9-535.9 tok/s,
  with the same acceptance and 254 MB less VRAM, so it is packed. The drafter now reads the packed rows in place
  (534.0 / 535.4 tok/s greedy / sampled after the speed work).
- The tables' memory: the 540 MB Q8 embedding copy stays (above). Pass 1's listed form needs no `[V, N]` logits; the
  arena still plans them, because the unscreened and `--lm-head-draft` heads take that form, and the arena is sized
  by the largest of the Program's users.
- The proposal's cost priors after the speed work (0.37 a one-row round, 0.31 of a plain round at two and three rows)
  against the earlier ones (0.51, 0.48): 640.7-670.1 greedy / 658.2-670.8 sampled at one lane against 638.2-683.8 /
  631.0-688.7, level.
- The tail's gates (2026-12-20, one lane). Replaying 3,085 recorded rounds of seven drafts, gates after drafts 3 and 4
  with 0.7 for each later draft gave +1.9 % tokens per time, the best single gate +1.8 % and the best of every set tried
  +2.1 %. On the device one gate after draft 3 (0.8) rarely stopped and cost 11 µs a proposal (1,231 against 1,220 µs);
  gates after 3 and 5 took 1,172 µs. The chosen pair was timed end to end only (above).
- KV storages, fixed 7 drafts, pooled tokens a round: INT8 3.07, FP8 3.33, NVFP4 2.95, `k8v4` 3.05, `bf16p` 3.25,
  FP16 GDN states 3.13.

## Verification

- `infernix_dspine2_test` (`tests/ops/test_dspine2.cpp`): every Op of `ops/dspine2.h` against a naive FP64 oracle of
  its formula at the drafter's shapes, the QSA reader in BF16, INT8, FP8, NVFP4 and `k8v4` storage (`bf16p` is
  checked by the acceptance above only); the row readers (`row_dots`, `gather_rows`, `bridge_embed`, `tail_input`)
  over BF16, Q8 and `bf16_p12` tables (the last packed by the loader's `bf16_p12_pack`, with escapes), `tail_input`
  by token and by lane, the listed top-K exactly (ties, a NaN, a column with fewer live rows than K) and the pick at
  K 64 and 128.
- `infernix_dspine2_linear_test` (`tests/ops/linear/test_dspine2_linear.cpp`): the fused projections at every shape,
  finish and route width of one to eight lanes, against an FP64 evaluation from the decoded weights and bit for bit
  against `ops::linear` followed by the elementwise Op (but for a value next to a tie in that one schedule).
- `infernix_screened_head_test`: `screened_head_rows` (pass 1's form) on BF16 and Q8 heads at 64 ranks of 128 rows and
  at one: counts, distinct rows and padding, every listed logit against its FP64 dot, and the listed set against
  every row's FP64 screen score (the margin's or the ranks' best, up to the FP32 error of the cut). The form without
  logits (`--lm-head-draft`) lists the same rows.
- `infernix_decode_graph_gated_test`: chains gated on the draft length stop on the device where the host's
  `graph_gate_draft_length` does. Assuming every later draft accepted at no cost a step, the rule never stops short of
  the length `calibrated_draft_length` gives the whole block (20,000 random cases).
- `infernix_pdl_wait_check`: no DSpine2 kernel loads a producer's output before its wait (Windows and Linux
  SASS).
- `infernix_qwen4_wide_plan_dspine2_real_test` (`INFERNIX_QWEN4_DSPINE2`, Qwen4-35B-A3B's FP8 artifact): the engine starts
  with the experts in RAM and every wide prompt call stays within its plan.
- `tests/convert/test_dspine2.py`: the published config converts; another mathematics is refused; the folds.
- The model level: `tools/dspine2/accept.py` replays the bit-exact target's dumped states (server template, four
  prompts) through `reference.py` (K = 64 candidates, NVFP4 fake quantization): 3.98 / 4.55 / 2.12 / 2.39 tokens a
  round (pooled 2.94) against the engine's 3.87 / 5.11 / 1.97 / 2.79 (pooled 3.16) on the same target with BF16 KV
  and fixed 7 drafts. Per prompt they differ by up to 15 % (the texts diverge after the first rejection), pooled the
  engine is not below the oracle. The engine drafted from 64 candidates then too; the replay was not repeated at 128.
