---
library_name: infernix
pipeline_tag: image-text-to-text
inference: false
license: apache-2.0
license_link: https://www.apache.org/licenses/LICENSE-2.0
base_model:
  - Qwen/Qwen4-35B-A3B
base_model_relation: quantized
tags:
  - infernix
  - qwen4
  - qwen4_moe
  - fp8
  - moe
  - expert-offload
  - mtp
  - dflash2
  - speculative-decoding
  - blackwell
  - rtx-5090
  - multimodal
  - conversational
  - cuda
---

# Qwen4-35B-A3B FP8 for Infernix (bit-exact, experts in RAM)

> **AI disclaimer:** this artifact, its conversion recipe, the engine that runs it and most of this
> card were made with AI (mostly Claude Opus 5.5). It is hobby work and is likely to be neither
> complete nor entirely accurate.

> [!NOTE]
> **Engine version:** this artifact needs [Infernix](https://github.com/Wallawalla47/Infernix) from commit
> [`f07ff163c`](https://github.com/Wallawalla47/Infernix/commit/f07ff163c) (2026-12-05) or later, which added its FP8
> Qwen4-35B-A3B support. Older builds refuse the artifact at startup. The faster prompt route (`expert-fp8-pair`)
> and `--a8-activations` came with [`82581da76`](https://github.com/Wallawalla47/Infernix/commit/82581da76)
> (2026-12-05); builds between the two run every prompt on exact expert sums. Drafting for three to seven requests
> at once and the screened LM head came with [`93934e15b`](https://github.com/Wallawalla47/Infernix/commit/93934e15b)
> (2026-12-05); drafting for eight requests at once and faster rounds of five to seven with
> [`ae03f1ba0`](https://github.com/Wallawalla47/Infernix/commit/ae03f1ba0) (2026-12-06; the commits just before it
> read a hyper-connection input too early).

Qwen's official FP8 checkpoint of [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B),
[Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8), packed for
[Infernix](https://github.com/Wallawalla47/Infernix), a C++/CUDA engine that runs it on **one RTX 5090** (32 GB). Its
30 GiB of FP8 routed experts do not fit the card beside the rest of the model, so they stay in RAM (or on the SSD)
behind a VRAM expert cache, as Infernix runs Qwen3.8-Flash-Next. One artifact, in two files, holds the text model,
its MTP drafter, RadixArk's [DFlash2 drafter](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), the vision
tower, a proposal head for `--lm-head-draft` and 2-bit copies of the heads. The model's PLE n-gram table is a separate
volume; this repository holds the checkpoint's own FP8 table.

**The conversion is bit-exact:** every weight of the main model and the vision tower is Qwen's, unchanged
([What is stored](#what-is-stored)). Only the drafters, which never change a lone request's output, are
re-quantized.

> **Faster alternatives:** [Qwen4-35B-A3B-NVFP4-Infernix](https://huggingface.co/Wallawalla47/Qwen4-35B-A3B-NVFP4-Infernix)
> and [Qwen4-35B-A3B-NVFP4-Dense8-Infernix](https://huggingface.co/Wallawalla47/Qwen4-35B-A3B-NVFP4-Dense8-Infernix)
> hold RadixArk's NVFP4 quantization, whose experts all fit in VRAM. This artifact keeps Qwen's own FP8 weights at
> the cost of serving the experts VRAM does not hold from RAM.

## Files

| File | Bytes | What it is |
|---|---:|---|
| `Qwen4-35B-A3B-FP8-Infernix-00001-of-00002.infernix` | 32,000,000,000 | the artifact's first file: give this one to Infernix |
| `Qwen4-35B-A3B-FP8-Infernix-00002-of-00002.infernix` | 8,110,240,000 | its second file, opened from beside the first |
| `Qwen4-35B-A3B-FP8-Infernix-00001-of-00002.infernix.conversion.json` | 709,646 | the converter's per-tensor report |
| `Qwen4-35B-A3B-FP8-Infernix.ngram` | 20,480,462,848 | the PLE n-gram table: Qwen's FP8 codes and BF16 scale, word for word |
| `config.json` | | not read by Infernix; lets the Hub count downloads |
| `LICENSE`, `NOTICE` | | the Apache License 2.0; the changes made in this conversion |

```text
hf download Wallawalla47/Qwen4-35B-A3B-FP8-Infernix --local-dir <nvme dir>
```

## PLE n-gram tables

Qwen4-35B-A3B's per-layer embeddings read a 160,003,584-row n-gram table. It is not in the artifact: Infernix reads
it from a volume file, given with `--ngram-volume`, and keeps it in RAM when it fits (`--ngram-residency`). Put the
volume on an NVMe drive. Any of the published volumes runs any Qwen4-35B-A3B artifact:

| Table | File | Bytes | Where |
|---|---|---:|---|
| **Qwen FP8**, one BF16 scale for the table: the table this checkpoint stores, word for word | `Qwen4-35B-A3B-FP8-Infernix.ngram` | 20,480,462,848 | this repository |
| **BF16 P12**: Qwen's unquantized BF16 table, every value bit for bit, packed losslessly into 12 bits | `Qwen4-35B-A3B-BF16-P12.ngram` | 34,493,411,328 | [Qwen4-35B-A3B-NVFP4-Infernix](https://huggingface.co/Wallawalla47/Qwen4-35B-A3B-NVFP4-Infernix/blob/main/Qwen4-35B-A3B-BF16-P12.ngram) |

```text
hf download Wallawalla47/Qwen4-35B-A3B-NVFP4-Infernix Qwen4-35B-A3B-BF16-P12.ngram --local-dir <nvme dir>
```

On this artifact the BF16 P12 table was run in a functional check only (it gives slightly different greedy text, as
on the NVFP4 artifacts); its quality and speed were measured on the NVFP4 artifacts, where the two kinds of table
scored the same.

## Requirements

- **GPU:** built and tuned on an NVIDIA RTX 5090 (Blackwell, `sm_120a`, 32 GB). Other cards have not been tested.
- **VRAM:** the dense weights, drafters, KV cache and the expert cache share the card. With the command below the
  cache held 8,499 of the 10,240 experts (3.0 MiB each); the KV cache grows into the cache's frames as contexts need
  it. `infernix-serve --plan plan.json` reports what fits on your machine.
- **RAM:** by default (`--expert-ram-layout exclusive`) RAM holds the experts VRAM does not: on a 96 GB machine with
  71 GiB free the plan took 26.0 GiB for them (8,400 in RAM, the other 1,840 read from the artifact until VRAM holds
  them), 19.1 GiB for the FP8 n-gram table, and left 25.9 GiB free. `--expert-ram-layout full` keeps every expert in
  RAM (31.1 GiB). With less RAM, `--expert-ram-mib` caps the experts and `--ngram-residency volume` reads the table's
  rows from the drive through a cache.
- **Disk:** 40.1 GB for the artifact and 20.5 GB for the FP8 n-gram volume (34.5 GB for BF16 P12), on an NVMe drive:
  experts not in RAM are read from the artifact.
- **Engine:** [Infernix](https://github.com/Wallawalla47/Infernix) at the version above, through its launcher,
  `infernix-serve` or `infernix`. I run it on Windows; the engine also builds on Linux, where I have not run this
  model.

## Run

```bat
infernix-serve.exe Qwen4-35B-A3B-FP8-Infernix-00001-of-00002.infernix --ngram-volume <nvme dir>\Qwen4-35B-A3B-FP8-Infernix.ngram ^
  --max-context 262144 --kv-dtype int8 --spec auto --draft-tokens auto --lm-head-draft
```

- `--max-context` is fixed at startup; the KV cache takes pages from the expert cache as contexts grow.
- `--kv-dtype int8` stores the KV cache in 8 bits, about half the memory of the default `bf16`.
- `--spec auto` drafts with the bundled DFlash2 drafter; `--draft-tokens auto` verifies as many of its 7 drafts a
  round as their calibrated probabilities make worthwhile; `--lm-head-draft` drafts from the proposal head (the
  131,072 most frequent tokens). For a request decoding alone, drafting changes the speed, never the output.
- Add `--vision` for images and video (the tower waits in pinned RAM and borrows expert-cache frames to encode), and
  `--max-concurrency N` (1 to 8) for several lanes.
- The engine saves the expert cache's state beside the artifact (`.expert-state`) and starts warm from it; without
  one it fills VRAM in a built-in expert order calibrated for this model.

Checked on this artifact on 2026-12-05 (RTX 5090, 96 GB RAM), greedy: the same tokens with either RAM layout, with
experts read from the SSD, and with the n-gram table in RAM or read from the volume; drafted runs (MTP, DFlash2, the
proposal head) gave the plain runs' tokens; on `--reproducible` eight requests at once gave each request's tokens
alone; images were answered with the tower in VRAM and offloaded alike. These were functional checks, not
benchmarks.

It serves the OpenAI Chat Completions and Responses APIs and the Anthropic Messages API. The
[Qwen4-35B-A3B guide](https://github.com/Wallawalla47/Infernix/blob/main/docs/qwen4-35b-a3b.md) covers the routes,
reasoning effort, tools, images and video, experts in RAM, and conversion.

## Drafting

16 segments of 512 prompt + 256 new tokens of English text and code, sampled at temperature 1, this artifact, INT8 KV,
its FP8 n-gram table, `--draft-tokens auto` with the proposal head, RTX 5090, each run a fresh process, two runs an
arm (wall-clock throughput, 2026-12-05):

| Lanes | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DFlash2 (`--spec auto`), tok/s | 254.7-255.4 | 338.9-343.7 | 373.9-374.3 | 406.6-410.0 | 403.4-403.8 | 407.8-408.4 | 405.0-408.5 | 417.8-418.5 |
| Time against the rounds before | | -4.3 % | -17.5 % | -15.8 % | -6.0 % | -1.6 % | -0.3 % to -1.3 % | level |

Requests decoding together draft together (`dflash2-rows`): one proposal for all of them and one verification of up
to 8 tokens' worth for up to four requests, one draft each for five to eight (eight since 2026-12-06, below). The
second row compares each lane count with the rounds it replaced, in A B B A runs on one build (two to four lanes an
hour earlier, on the engine before its latest merge; the first row is the later build): two-request
rounds of `dflash2-pairs` at two lanes; at three and four, rounds without drafting; at five and six, rounds of up to
four requests; at seven, seven requests without drafting; at eight, the engine without `dflash2-rows` (that pair ran
with rounds of up to six requests).

On 2026-12-06 rounds of more than 8 tokens got their own decode routes (the experts' calls of up to 16 tokens on the
narrow kernels, with staging that keeps them on the fork route where RAM holds every expert, as in the command
above), and rounds of eight requests draft one token each. Each step against the one before it, on the same workload
and one build (wall seconds for the 4,096 tokens, A B B A, the arms set by temporary switches): narrow calls of up
to 16 tokens -2.6 % at five lanes, -2.0 % at six, -3.7 % at seven; the staging level at five, -1.6 % at six, -3.2 %
at seven, -1.5 % at eight; rounds of eight requests -6.9 % at eight (9.59-9.62 -> 8.92-8.97 s, 456.7-459.2 tok/s).
The arms' staging was set by switch (113 and 129 slots against the engine's 112 and 128); the final build, untimed,
reproduced their rounds and accepted drafts exactly.
Rounds of five to eight requests verify more than 8 tokens at once, on other kernels of the same 16-bit
precision, so greedy output there is not token for token that of plain decoding, and it depends on how many
requests decode together: on 16 greedy segments it differed on 14 at eight requests from plain decoding, and on 16
at six requests and 15 at seven from decoding without `dflash2-rows` (which still drafted 4 and 185 rounds); the
text stays coherent where it parts, at near-tie word choices. `--reproducible` keeps each request's output
independent of the others.
These are real-text segments; short predictable prompts accept more drafts. With experts in RAM every verified draft
routes experts of its own, so drafting gains less than on the NVFP4 artifacts.

Earlier the same day, before requests beyond two drafted together, DFlash2 was the faster drafter at every lane count,
so `--spec auto` takes it: against MTP 249.7-251.7 / 225.1-225.7 tok/s at one lane, 331.7-332.9 / 311.8-313.1 at two,
346.7-347.5 / 345.4-345.5 at four, 420.1-421.0 / 413.3-414.0 at eight; at one lane 7 drafts every round gave
213.2-213.5 and plain greedy decoding 164.2-164.6. (The one-lane figures above differ from these with the engine's
prompt routes, which the wall clock includes.)

**First request after a fresh start:** without a saved expert state the cache starts from the built-in expert order.
Against an empty cache, on two prompts that were not among the traced requests (greedy, 512 tokens), the first
request decoded at 171.9-173.4 tok/s against 116.1-118.8 plain, and 294.9-405.9 against 177.2-206.4 with DFlash2.

## Quality

Against an FP64 reference of the model (the checkpoint's own weights, CPU), on 48 tokens: the last position's logits
KL 1.45e-5, the same top token. The router meets near-ties on such text (its 8th and 9th experts within 0.04
logits), where the reference and Infernix can pick different experts; with Infernix's routes given to the reference,
the logits' KL was 4.75e-8.

Perplexity on Infernix's perplexity corpus (quick set: one stream per domain, 261,161 scored tokens, 4,096-token
windows at a 2,048-token stride), INT8 KV, the FP8 n-gram table, against this artifact with exact prompt experts
(`--no-fast-path expert-fp8-pair`) as the reference (2026-12-05):

| Artifact and route | Perplexity | KL divergence from the reference | Same top token |
|---|---:|---:|---:|
| this artifact, exact prompt experts (the reference) | 4.7094 | | |
| **this artifact, default (`expert-fp8-pair` in prompts)** | **4.7109** | 0.0114 | 96.1 % |
| this artifact, `--a8-activations` | 4.7053 | 0.0182 | 95.0 % |
| [Qwen4-35B-A3B-NVFP4-Infernix](https://huggingface.co/Wallawalla47/Qwen4-35B-A3B-NVFP4-Infernix), default | 4.7198 | | |

Tiny differences grow along 4,096-token windows: two precise routes differ by a KL of about 0.018 on these texts (the
NVFP4 artifact's default against its own lossless route: 0.0184), so a KL of this size is not by itself a sign of a
less precise route.

## Routes and precision

- **Default:** the routed experts run Qwen's FP8 weights on 16-bit activations; every other projection runs its BF16
  weights. In prompts, an expert's calls of more than 8 tokens take `expert-fp8-pair`: each activation as two MXFP8
  terms (an E4M3 code under a power-of-two scale per 32 values, the second holding what the first left) on FP8
  tensor cores, with FP32 sums; those expert calls run 2.1-2.2x faster, so a 16,384-token prompt prefills 47 % faster
  (16.4k against 11.1k tok/s with exact sums; a 4,096-token prompt 1.4 %, INT8 KV, 2026-12-05). Decode,
  draft verification, narrower calls and the experts served from RAM by the CPU keep exact sums. Greedy rounds score
  the LM head through its 2-bit screen and rescore the closest rows exactly (`screened-lm-head`; INT8 KV and
  narrower): greedy decoding 1.6-4.9 % faster, the same tokens in every measured run. Since 2026-12-06 the per-layer
  embedding projection runs tensor-core tiles in calls of more than 8 tokens (a 512-token prompt chunk's call 8.8x
  faster), which round differently: greedy text differs from earlier builds (15 of 16 segments with plain decoding),
  and on `--reproducible` its prompts' bits change too. Requests decoding together draft
  together, and are preempted and replayed under KV pressure; these request-coupling paths are fast paths, so a
  request's output can depend on the requests beside it.
- **`--reproducible`:** deterministic and request-invariant: a request's output never depends on other requests
  (exact expert sums in prompts too; several requests at once decode without drafting there).
- **`--a8-activations`** (opt-in, 8-bit): one MXFP8 term per activation in those prompt calls in place of two. Against
  the exact prompt route a 16,384-token prompt prefilled 74 % faster (19.4k against 11.1k tok/s; 18 % faster than
  the default's two terms) and a 4,096-token prompt 2.5 % faster (1.2 %), with the KL in [Quality](#quality). Decode
  stays 16-bit.
- **`--lossless`:** every operation correctly rounded (text, `--kv-dtype bf16`, no drafter; much slower): the
  output depends only on the request, the artifact and the n-gram table.
- **Ablation:** `--ablate FILE` and `--dynamic-ablation on` (a sidecar's cut applied only to the requests its gate
  sends to it) run on this artifact as on the NVFP4 ones; no sidecar has been fitted for this model yet
  ([Ablation sidecars](https://github.com/Wallawalla47/Infernix/blob/main/docs/qwen4-35b-a3b.md#ablation-sidecars)).
- Not supported: 4-bit expert activations (`--expert-a4-activations`): the FP4 tensor-core rate needs both operands in
  FP4, and on FP8 weights a 4-bit activation runs at the 8-bit rate. Not supported yet: LoRA adapters, tree
  verification.

## What is stored

Converted with Infernix's recipe `qwen4_35b_a3b_fp8` (components text, vision, MTP and DFlash2, plus the proposal
head and `--screen-heads`). `python -m tools.flash_next.verify_artifact` compared the artifact with Qwen's checkpoint
and RadixArk's drafter (2026-12-05):

- **No mismatch:** 10,240 expert records, 1,469 tensors, and all 160,003,584 rows of the FP8 n-gram volume.
- **Re-quantized:** only the drafters: the MTP drafter's 788 parameters and the DFlash2 drafter's 46.

| Part | Stored as |
|---|---|
| Routed experts (256 a layer, 40 layers) | Qwen's E4M3FN codes and 128 x 128 tile scales unchanged (each F32 scale, all BF16 values, as its BF16 word), one record per expert |
| Every other tensor of the text model and the vision tower | Qwen's BF16 and FP32 values unchanged |
| MTP drafter (drafting only) | projections 8-bit (`q8_g32_fp16`), routed experts 4-bit (`q4_g64_fp16`) |
| DFlash2 drafter (drafting only) | MLP NVFP4 on 16-bit activations, other projections 8-bit |
| Proposal head, head screens (drafting only) | the head's rows of the 131,072 most frequent tokens in 4 bits (`q4_g64_fp16`); 2-bit copies of both heads |
| PLE n-gram table | the FP8 volume: Qwen's FP8 codes and per-tensor BF16 scale, word for word |

## Provenance

Converted with `tools.convert` (recipe `qwen4_35b_a3b_fp8`, `--components text,vision,mtp,dflash2`,
`--proposal --screen-heads`) from Qwen's revision `4d35041fcd017a5608bd83bb65388757919d029c` (FP8) and RadixArk's
revision `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7` (DFlash2). The `artifact_id` is
`20c7cba3dafb44fab0f4fb5cc245c14e`; the FP8 n-gram volume's id is `763d4998a911c477dd2683131a643986`. The conversion
report and the artifact's own provenance record the paths of the machine that converted it.

## License

Qwen4-35B-A3B and its FP8 checkpoint are licensed under the
[Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0) by the Qwen team (`LICENSE`), and RadixArk's DFlash2
drafter is distributed here under the same licence, as RadixArk's other DFlash2 drafters are published. `NOTICE` lists
the changes made here.
The Infernix engine has its own license in its repository.
