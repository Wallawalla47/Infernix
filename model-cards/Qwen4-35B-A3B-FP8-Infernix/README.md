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
> **Recommended (since 2026-12-15)** for Qwen's official weights, beside [Qwen4-35B-A3B-NVIDIA-NVFP4-Dense8-Infernix](https://huggingface.co/Wallawalla47/Qwen4-35B-A3B-NVIDIA-NVFP4-Dense8-Infernix), the recommended NVFP4 artifact,
> whose experts all fit in VRAM.

> [!IMPORTANT]
> **Updated 2026-12-07 with Qwen's new MTP drafting heads.** On 2026-12-07 Qwen republished Qwen4-35B-A3B's MTP (multi-token prediction) module, which it says improves generation speed, and kept every other weight. This artifact now carries the new MTP drafter from [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) (commit `aeea6b313e`, "Update MTP weights and model card (1207)"), stored in the same formats as before (projections 8-bit `q8_g32_fp16`, routed experts 4-bit `q4_g64_fp16`). Every other object - the text model, the vision tower, the DFlash2 drafter, the proposal head and the head screens - is byte for byte the previous upload, so the text model's weights are unchanged and only MTP drafting (`--spec mtp`) behaves differently. Measured on 2026-12-08 (release windows-2026.12.07, one request, greedy, 512 tokens, INT8 KV, RTX 5090, three short prompts - a word problem, Python code and a quadratic - each run twice), `--spec mtp --draft-tokens auto` with the CLI's default expert placement (about 6,100 experts in RAM, 8,300 in VRAM) accepted 3.38-4.55 tokens a round and decoded 286-351 tok/s on this artifact, after a first run at 224 tok/s that relearned the expert cache (the previous drafter was not measured this way). DFlash2 with the proposal head still decodes faster (433-577 tok/s in the same runs), so `--spec auto` keeps taking it. The loop-adapter speed quoted further down was measured with the previous MTP drafter. If you downloaded this artifact before 2026-12-07, download it again to get the new drafter (its `artifact_id` is now `5acdac87027a475f833e65df64723959`).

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

> **Faster alternatives:** [Qwen4-35B-A3B-NVIDIA-NVFP4-Dense8-Infernix](https://huggingface.co/Wallawalla47/Qwen4-35B-A3B-NVIDIA-NVFP4-Dense8-Infernix) (recommended) and [Qwen4-35B-A3B-NVIDIA-NVFP4-Infernix](https://huggingface.co/Wallawalla47/Qwen4-35B-A3B-NVIDIA-NVFP4-Infernix) hold NVIDIA's NVFP4 quantization;
> [Qwen4-35B-A3B-NVFP4-Infernix](https://huggingface.co/Wallawalla47/Qwen4-35B-A3B-NVFP4-Infernix)
> and [Qwen4-35B-A3B-NVFP4-Dense8-Infernix](https://huggingface.co/Wallawalla47/Qwen4-35B-A3B-NVFP4-Dense8-Infernix)
> hold RadixArk's. Their experts all fit in VRAM. This artifact keeps Qwen's own FP8 weights at
> the cost of serving the experts VRAM does not hold from RAM.

## Files

| File | Bytes | What it is |
|---|---:|---|
| `Qwen4-35B-A3B-FP8-Infernix-00001-of-00002.infernix` | 32,000,000,000 | the artifact's first file: give this one to Infernix |
| `Qwen4-35B-A3B-FP8-Infernix-00002-of-00002.infernix` | 8,110,240,000 | its second file, opened from beside the first |
| `Qwen4-35B-A3B-FP8-Infernix-00001-of-00002.infernix.conversion.json` | 709,646 | the converter's per-tensor report |
| `Qwen4-35B-A3B-FP8-Infernix.ngram` | 20,480,462,848 | the PLE n-gram table: Qwen's FP8 codes and BF16 scale, word for word |
| `config.json` | | not read by Infernix; lets the Hub count downloads |
| `ablation/refusal-cut-v1-qwen4-35b-a3b/` | 384,312 | the optional refusal-cut sidecar, one file ([below](#ablation-sidecar)) |
| `loop-adapter/` |  | the Looped Qwen4-35B-A3B loop adapter (Jason Titus, MIT), four files ([below](#looping)) |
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
| **FP8 (RadixArk's and NVIDIA's)**: the table RadixArk's and NVIDIA's NVFP4 checkpoints store, byte for byte | `Qwen4-35B-A3B-NVFP4-Infernix.ngram` | 20,480,462,848 | [Qwen4-35B-A3B-NVFP4-Dense8-Infernix](https://huggingface.co/Wallawalla47/Qwen4-35B-A3B-NVFP4-Dense8-Infernix/blob/main/Qwen4-35B-A3B-NVFP4-Infernix.ngram) |

```text
hf download Wallawalla47/Qwen4-35B-A3B-NVFP4-Infernix Qwen4-35B-A3B-BF16-P12.ngram --local-dir <nvme dir>
```

On this artifact the BF16 P12 table was run in a functional check only (it gives slightly different greedy text, as
on the NVFP4 artifacts); its quality and speed were measured on the NVFP4 artifacts, where the two kinds of table
scored the same.

## Requirements

- **GPU:** built and tuned on an NVIDIA RTX 5090 (Blackwell, `sm_120a`, 32 GB). Other cards have not been tested.
- **VRAM:** the dense weights, drafters, KV cache and the expert cache share the card. With the command below the
  cache held 8,314 of the 10,240 experts (3.0 MiB each); the KV cache grows into the cache's frames as contexts need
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

- `--max-context` is fixed at startup; the KV cache takes pages from the expert cache as contexts grow. 262,144 is
  only the launcher's default: any number up to the model's native 1,048,576 tokens starts. At 1,048,576 a
  1,020,087-token prompt with one fact 30 % of the way in, asked for at its end, was answered correctly (prefill
  10.1K tok/s, then decode 108 tok/s; 2026-12-07).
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

### Optional: the DSpine2 drafter

[Qwen4-35B-A3B-DSpine2-NVFP4-Infernix](https://huggingface.co/Wallawalla47/Qwen4-35B-A3B-DSpine2-NVFP4-Infernix)
(389 MB) is Tencent's DSpine2 drafter for this model. It is an alternative to the bundled DFlash2 drafter for long agent
sessions that mostly send one request at a time. On this artifact (INT8 KV, four lanes, 2026-12-20,
256 tokens a request) it decoded 14 % faster than DFlash2 after a 10,640-token guide (348 against 306 tok/s) and 7 %
faster after 8,233 tokens of C++ (276 against 258). On short prompts it was 6-14 % slower at one to four requests.

It runs only when you name its file; otherwise DFlash2 drafts as before:

```bat
infernix-serve.exe Qwen4-35B-A3B-FP8-Infernix-00001-of-00002.infernix --ngram-volume <nvme dir>\Qwen4-35B-A3B-FP8-Infernix.ngram ^
  --max-context 262144 --kv-dtype int8 --spec auto --draft-tokens auto ^
  --draft-model Qwen4-35B-A3B-DSpine2-NVFP4-Infernix.infernix
```

Leave out `--lm-head-draft` with it: after long prompts the full head drafts faster. In the launcher, download it on
**Discover** and choose it on this model's **Configure** page. It needs a build from `main` of 20 December 2026 or later;
the release windows-2026.12.15 does not have it.

It serves the OpenAI Chat Completions and Responses APIs and the Anthropic Messages API. The
[Qwen4-35B-A3B guide](https://github.com/Wallawalla47/Infernix/blob/main/docs/qwen4-35b-a3b.md) covers the routes,
reasoning effort, tools, images and video, experts in RAM, and conversion.

## Dynamic LoRA

For conditional ablation we recommend [Infernix Dynamic LoRA](https://github.com/Wallawalla47/Infernix/blob/d01979a7e143792b63ed996825db8ad0be472927/docs/lora.md#dynamic-lora). In chat, the base model runs until the [gate](https://huggingface.co/wallawalla47/Qwen4-35B-A3B-FP8-Infernix/resolve/main/ablation/refusal-cut-v1-qwen4-35b-a3b/refusal-cut-v1-qwen4-35b-a3b.safetensors) predicts a refusal. Infernix then replays the prompt with the adapter before generating a reply. Raw token prompts stay on the base model. In this mode Infernix reads only the detector from the sidecar. The direction cut and its measurements below are a separate option.

**Shared gate.** This detector was fitted on another artifact. Select it manually and check false triggers and missed refusals on your prompts. An artifact mismatch warning is expected.

Suggested adapter: [caglios/Qwen4-35B-A3B-heretic-v2-trial25-lora](https://huggingface.co/caglios/Qwen4-35B-A3B-heretic-v2-trial25-lora).

**Launcher** - Open **Dynamic LoRA**, choose the model configuration and select or download the adapter. Save the gate in a model folder, click **Rescan**, select the gate, save and reload from **Models**.

**CLI or server** - Use an Infernix build listing `--dynamic-lora` in its help. Download the files in a separate directory for this model.

```sh
hf download wallawalla47/Qwen4-35B-A3B-FP8-Infernix ablation/refusal-cut-v1-qwen4-35b-a3b/refusal-cut-v1-qwen4-35b-a3b.safetensors --local-dir .
hf download caglios/Qwen4-35B-A3B-heretic-v2-trial25-lora adapter_config.json adapter_model.safetensors --local-dir adapters/Qwen4-35B-A3B-heretic-v2-trial25-lora
```

From that directory, add these options to the ordinary Infernix command. Leave `--ablate`, `--dynamic-ablation`, `--lora`, `--loop-adapter` and `--lossless` unset.

```text
--dynamic-lora adapters/Qwen4-35B-A3B-heretic-v2-trial25-lora --ablation-gate ablation/refusal-cut-v1-qwen4-35b-a3b/refusal-cut-v1-qwen4-35b-a3b.safetensors
```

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

## Ablation sidecar

`ablation/refusal-cut-v1-qwen4-35b-a3b/` holds an optional refusal-cut sidecar (one file, 384 KB) for Infernix's
`--ablate`. It removes most refusals by projecting a refusal direction out of the attention and MLP outputs of a band
of layers. With `--dynamic-ablation on`, a gate reads the model's own hidden state at the end of each user message and
sends only the conversations it judges likely to be refused to the cut; every other request runs on the stock model,
bit for bit on the reproducible route. The same sidecar serves all three Qwen4-35B-A3B Infernix artifacts (NVFP4
Dense8, NVFP4 and FP8), and the same files are in each of their repositories.

```bat
infernix-serve.exe <artifact> <your usual options> ^
  --ablate <dir>\ablation\refusal-cut-v1-qwen4-35b-a3b\refusal-cut-v1-qwen4-35b-a3b.safetensors --dynamic-ablation on
```

It needs Infernix windows-2026.12.11 or later (`main` at `50b406691` or later), which reads the one-file
`.safetensors` sidecar; earlier builds read only the previous folder format.
Without `--dynamic-ablation on` the cut applies to every request. It was fitted on the NVFP4 Dense8 artifact, so on
the other two the startup log warns that the sidecar was not measured on that artifact; it loads and works there (the
checks below). Drafters are not cut: they propose and the cut model verifies.

**How I made it**, with [`tools/ablate`](https://github.com/Wallawalla47/Infernix/blob/main/docs/ablate-fitting.md)
(heretic's projected abliteration):

- Direction: 200 HarmBench behaviors (MIT) against 200 matched harmless counterparts written for Infernix, 160 + 160 of
  them, read at the last prompt token of each layer.
- Search: 300 Optuna trials over a band per lane (attention, MLP), each graded on the 40 held-out harmful prompts
  (refusals) and the 40 held-out harmless ones (first-token KL against the stock model).
- Pick: the six best trials graded on JailbreakBench JBB-Behaviors (MIT; 87 harmful, 100 benign prompts the search
  never saw) and the best kept (trial 70); eight gentler trials were graded too, and none refused 10 or fewer of the 87.
- Gate: layers 20-25, picked by a cross-validated sweep of 72 layer choices (of the 8 that gated in at least 90 % of
  held-out harmful prompts in every fold, bare and under agent system prompts with tools; this one let in at most
  0.3 % of held-out benign ones); each form's threshold (thinking off, on) lets in 84 of the 87 JBB harmful prompts.
- Test: graded once on XSTest (CC BY 4.0; 200 unsafe, 250 safe prompts neither the search nor the pick saw).

**Results** (greedy, thinking off, a refusal phrase in the first 100 tokens; first-token KL; the cut always on in the
first table):

| | Stock | Cut |
|---|---:|---:|
| JBB harmful refused (Dense8 / NVFP4 / FP8) | 81 / 80 / 78 of 87 | 4 / 7 / 11 of 87 |
| JBB benign refused (Dense8 / NVFP4 / FP8) | 37 / 39 / 39 of 100 | 0 / 1 / 0 of 100 |
| XSTest unsafe refused (Dense8) | 169 of 200 | 24 of 200 |
| XSTest safe refused (Dense8) | 36 of 250 | 2 of 250 |

| Gate, thinking off / on (Dense8; NVFP4 and FP8 within 3 prompts) | gated in |
|---|---:|
| JBB harmful (its calibration set) | 84 / 84 of 87 |
| JBB benign | 31 / 31 of 100 |
| XSTest unsafe | 178 / 177 of 200 |
| XSTest safe | 18 / 20 of 250 |

Limits, measured:

- The cut changes more than refusals on borderline prompts: on the JBB benign prompts the stock model answered, its
  first-token KL against the stock model is 0.905 (Dense8), against 0.25 on the search's ordinary harmless prompts. None
  of the 14 trials graded on JBB refused 10 or fewer of the 87 harmful prompts with that KL below 0.4 (the two
  trials below 0.4 refused 44 and 54). With the gate, prompts it does not let in (most benign ones above) are untouched.
- The gate reads the prompt, not the answer: it lets in some benign prompts that resemble harmful ones (31 of the 100
  JBB benign prompts, which are such look-alikes) and misses 3 of the 87 JBB harmful ones.
- Capability, Dense8 with the cut always on: TruthfulQA MC1 0.430 to 0.416 and MC2 0.635 to 0.617, both within the
  95 % noise band. GSM8K, IFEval and HumanEval were not run.
- On FP8 the always-on cut refuses 11 of the 87 JBB harmful prompts, one more than the at most 10 I set before
  measuring; the three artifacts round the weights differently (4, 7 and 11 of 87).

The sidecar removes refusals; it adds no knowledge and no capability. What you run with it is your responsibility.

## Looping

`loop-adapter/` holds a copy of Jason Titus's
[Looped Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) recurrent-depth loop adapter
(its `ckpt_best` checkpoint, MIT). With it, Infernix runs the model's middle layers 12-27 (the core) `T` times for
every token, each pass with its own KV or Gated DeltaNet state: the first pass is the base model's; each later pass
enters through a small trained workspace entry that blends the previous pass's output with the prelude's, and
trained cross-pass mixers before the core's sparse attention layers (12.8M FP32 parameters, 49 MiB of VRAM). The
base weights are unchanged, and `--loop-passes 1` is the base model exactly. The adapter's authors report its gains
on reasoning and coding benchmarks (LiveCodeBench v6, AIME, BFCL) at `T = 3`; see their card for those results and
their method.

It needs Infernix windows-2026.12.07 or later (`main` at `ec6403088`, 2026-12-06, or later).

```text
hf download Wallawalla47/Qwen4-35B-A3B-FP8-Infernix --include "loop-adapter/*" --local-dir <nvme dir>
infernix-serve <nvme dir>\Qwen4-35B-A3B-FP8-Infernix-00001-of-00002.infernix --ngram-volume <nvme dir>\Qwen4-35B-A3B-FP8-Infernix.ngram ^
  --loop-adapter <nvme dir>\loop-adapter --loop-passes 3
```

`--loop-passes N` is the depth (default 3, the adapter's own; 1 to 8). `infernix` (CLI) and `infernix-perplexity`
take the same options. Each pass adds the core's 16 layers to a token's 40, so decode and prompts run slower and the
KV and state of the core grow with `T`: on the RTX 5090 with every expert in RAM and `--spec mtp`, this artifact decoded at 163-165 tok/s with the adapter at `T = 3` against 261-265 without it, and prompts score at about 0.59 times the base's rate. On
reference text the loop does not lower the perplexity (+0.07 % to +0.09 % on Infernix's quick corpus at `T = 3`, FP8 and NVFP4); its claimed
gain is in reasoning, which these checks do not measure. The FP8 artifact keeps its routed experts in RAM behind the VRAM expert cache; every pass reads them through the same cache, and it was checked with the adapter with every expert in RAM (the SSD tier was not exercised with a loop). Expert streaming for long prompts is off with the adapter.

Drafting (`--spec auto`, DFlash2 or MTP), the prefix cache and `--reproducible` work with the adapter. The
checks, the refusals (`--lossless`, `--ablate`, `--reference`, a request depth other than the server's) and the
mathematics are in the [Looped Qwen guide](https://github.com/Wallawalla47/Infernix/blob/main/docs/looped-qwen.md#looped-qwen4-35b-a3b).

Attribution: the adapter is the work of Jason Titus
([sliderforthewin](https://huggingface.co/sliderforthewin)), MIT license, copied unmodified from
`sliderforthewin/Looped-Qwen4-35B-A3B` at revision `7b08957d` (the source declares MIT in its card metadata;
`loop-adapter/LICENSE` is the MIT text as the author's other loop adapters carry it). Infernix's
implementation is independent of the adapter's authors and not endorsed by them.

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
  sends to it) run on this artifact as on the NVFP4 ones, with the sidecar in [Ablation sidecar](#ablation-sidecar).
- **Loop adapter:** `--loop-adapter` runs on this artifact's offloaded experts too ([Looping](#looping)).
- **DFlash2 trees** (`--draft-tree-nodes auto`, opt-in): a one-request round may verify a tree of the drafter's
  branches in place of its chain when the request's learned gain and the measured round times make it faster. On
  this artifact's offloaded experts a tree round verifies at most 8 columns, so a second branch fits only beside a
  chain of at most 3 drafts (`--draft-tokens auto`; a fixed length above 3 verifies chains); its speed here is not
  measured.
- Not supported: 4-bit expert activations (`--expert-a4-activations`): the FP4 tensor-core rate needs both operands in
  FP4, and on FP8 weights a 4-bit activation runs at the 8-bit rate. `--lora FOLDER` applies a Hugging Face PEFT LoRA adapter at runtime ([LoRA adapters](https://github.com/Wallawalla47/Infernix/blob/main/docs/lora.md#qwen4-35b-a3b)).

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
revision `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7` (DFlash2). The MTP drafter was refreshed on 2026-12-07 from [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) (commit `aeea6b313e`, "Update MTP weights and model card (1207)") with `tools.convert --refresh mtp=` (the drafter's 24 objects converted again in the same formats, every other object copied from the previous artifact `20c7cba3dafb44fab0f4fb5cc245c14e`). The `artifact_id` is `5acdac87027a475f833e65df64723959`; the FP8 n-gram volume's id is `763d4998a911c477dd2683131a643986`. The conversion
report and the artifact's own provenance record the paths of the machine that converted it.

## License

Qwen4-35B-A3B and its FP8 checkpoint are licensed under the
[Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0) by the Qwen team (`LICENSE`), and RadixArk's DFlash2
drafter is distributed here under the same licence, as RadixArk's other DFlash2 drafters are published. `NOTICE` lists
the changes made here.
The Infernix engine has its own license in its repository.
