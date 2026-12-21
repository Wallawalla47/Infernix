---
library_name: infernix
pipeline_tag: image-text-to-text
inference: false
license: apache-2.0
license_link: https://www.apache.org/licenses/LICENSE-2.0
base_model:
  - RadixArk/Qwen4-35B-A3B-NVFP4
base_model_relation: quantized
tags:
  - infernix
  - qwen4
  - qwen4_moe
  - nvfp4
  - moe
  - mtp
  - dflash2
  - speculative-decoding
  - blackwell
  - rtx-5090
  - multimodal
  - conversational
  - cuda
---

# Qwen4-35B-A3B NVFP4 Dense8 for Infernix

> **AI disclaimer:** this artifact, its conversion recipe, the engine that runs it and most of this
> card were made with AI (mostly Claude Opus 5.5). It is hobby work and is likely to be neither
> complete nor entirely accurate.

> [!NOTE]
> **Recommended Qwen4-35B-A3B artifacts (since 2026-12-15):** [Qwen4-35B-A3B-NVIDIA-NVFP4-Dense8-Infernix](https://huggingface.co/Wallawalla47/Qwen4-35B-A3B-NVIDIA-NVFP4-Dense8-Infernix), NVIDIA's own NVFP4 quantization of the same
> model converted the same way, and [Qwen4-35B-A3B-FP8-Infernix](https://huggingface.co/Wallawalla47/Qwen4-35B-A3B-FP8-Infernix) for Qwen's official FP8 weights. This artifact stays available: NVIDIA's
> checkpoint and RadixArk's differ only in the routed experts' calibration, and in my measurements RadixArk's were
> slightly closer to Qwen's official model (KL 0.7-2.5 % lower on the same routes) at the same plain decode speed.
> The FP8 n-gram volume in the RadixArk Dense8 repository is also the table NVIDIA's checkpoint stores, byte for byte,
> and serves the NVIDIA artifacts too.

> [!IMPORTANT]
> **Updated 2026-12-07 with Qwen's new MTP drafting heads.** On 2026-12-07 Qwen republished Qwen4-35B-A3B's MTP (multi-token prediction) module, which it says improves generation speed, and kept every other weight. This artifact now carries the new MTP drafter from [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) (commit `b5e5f103d0`, which synced Qwen's BF16 MTP tensors bit for bit from Qwen/Qwen4-35B-A3B commit `e45bb9529f`), stored in the same formats as before (projections 8-bit `q8_g32_fp16`, routed experts 4-bit `q4_g64_fp16`). Every other object - the text model, the vision tower, the DFlash2 drafter, the proposal head and the head screens - is byte for byte the previous upload, so the text model's weights are unchanged and only MTP drafting (`--spec mtp`) behaves differently. Measured on 2026-12-08 (release windows-2026.12.07, one request, greedy, 512 tokens, INT8 KV, RTX 5090, three short prompts - a word problem, Python code and a quadratic - each run twice), `--spec mtp --draft-tokens auto` accepted 3.36-4.96 tokens a round and decoded 557-657 tok/s on this artifact; the previous drafter accepted 2.38-2.87 and decoded 409-457 tok/s on the same prompts (2026-12-04, an engine up to 5 % slower at drafting). DFlash2 with the proposal head still decodes faster (926-1,200 tok/s in the same runs), so `--spec auto` keeps taking it. The MTP speeds in the drafting section were measured with the previous drafter. If you downloaded this artifact before 2026-12-07, download it again to get the new drafter (its `artifact_id` is now `72a2ef967fdd4b38949b9355a78418b9`).

> [!NOTE]
> **Engine version:** this artifact needs [Infernix](https://github.com/Wallawalla47/Infernix) built from
> GitHub `main` at commit `d592f0fab` or later. No Windows release runs it yet. Older builds refuse it at startup
> (they do not know `Qwen4MoeForCausalLM`). The loop adapter ([below](#loop-adapter)) needs `7faa18ab7` or later.

Qwen's [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), in RadixArk's
[NVFP4 quantization](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4), packed for
[Infernix](https://github.com/Wallawalla47/Infernix), a C++/CUDA engine that runs it on **one RTX 5090** (32 GB) with
every routed expert resident in VRAM. One file holds the text model, its MTP drafter, RadixArk's
[DFlash2 drafter](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), the vision tower, a proposal head for
`--lm-head-draft` and 2-bit copies of the heads. The model's PLE n-gram table is a separate volume; this repository
holds the FP8 one.

This is the faster and smaller of the two Infernix conversions of RadixArk's checkpoint ("Dense8"). RadixArk's NVFP4 experts and FP8 n-gram
table are kept bit-exact, and the dense projections the checkpoint keeps in BF16 are stored in 8 bits.

> **Bit-exact alternative:**
> [Qwen4-35B-A3B-NVFP4-Infernix](https://huggingface.co/Wallawalla47/Qwen4-35B-A3B-NVFP4-Infernix) keeps every weight
> of the main model and vision tower exactly as RadixArk stores it, and holds the lossless BF16 P12 n-gram table.
> On the prompts below it decoded 213 tok/s plain against this artifact's 272, and 835-853 tok/s drafted on the word
> problem against 977-979, at the same quality (perplexity 4.7195 against 4.7177, BF16 KV). Choose it when every
> weight must be RadixArk's unchanged.

## Files

| File | Bytes | What it is |
|---|---:|---|
| `Qwen4-35B-A3B-NVFP4-Dense8-Infernix.infernix` | 24,018,005,248 | the artifact |
| `Qwen4-35B-A3B-NVFP4-Dense8-Infernix.infernix.conversion.json` | 760,025 | the converter's per-tensor report |
| `Qwen4-35B-A3B-NVFP4-Infernix.ngram` | 20,480,462,848 | the PLE n-gram table in FP8 (RadixArk's), the recommended table for this artifact |
| `config.json` | | not read by Infernix; lets the Hub count downloads |
| `ablation/refusal-cut-v1-qwen4-35b-a3b/` | 384,312 | the optional refusal-cut sidecar, one file ([below](#ablation-sidecar)) |
| `loop-adapter/` |  | the Looped Qwen4-35B-A3B loop adapter (Jason Titus, MIT), four files ([below](#looping)) |
| `LICENSE`, `NOTICE` | | the Apache License 2.0; the changes made in this conversion |

```text
hf download Wallawalla47/Qwen4-35B-A3B-NVFP4-Dense8-Infernix --local-dir <nvme dir>
```

## PLE n-gram tables

Qwen4-35B-A3B's per-layer embeddings read a 160,003,584-row n-gram table. It is not in the artifact: Infernix reads
it from a volume file in random 4 KiB blocks, given with `--ngram-volume`. Put the volume on an NVMe drive. Three
volumes of the table are published, and any of them runs any Qwen4-35B-A3B artifact:

| Table | File | Bytes | Where |
|---|---|---:|---|
| **FP8**, one scale for the table: the table RadixArk's checkpoint stores (and NVIDIA's, byte for byte), **recommended for this artifact** | `Qwen4-35B-A3B-NVFP4-Infernix.ngram` | 20,480,462,848 | this repository |
| **BF16 P12**: Qwen's unquantized BF16 table, every value bit for bit, packed losslessly into 12 bits | `Qwen4-35B-A3B-BF16-P12.ngram` | 34,493,411,328 | [Qwen4-35B-A3B-NVFP4-Infernix](https://huggingface.co/Wallawalla47/Qwen4-35B-A3B-NVFP4-Infernix/blob/main/Qwen4-35B-A3B-BF16-P12.ngram) |
| **Qwen FP8**: Qwen's own FP8 quantization of the same table (the same scale; it divides in BF16, so 2.8 % of values sit one FP8 step away) | `Qwen4-35B-A3B-FP8-Infernix.ngram` | 20,480,462,848 | [Qwen4-35B-A3B-FP8-Infernix](https://huggingface.co/Wallawalla47/Qwen4-35B-A3B-FP8-Infernix/blob/main/Qwen4-35B-A3B-FP8-Infernix.ngram) |

```text
hf download Wallawalla47/Qwen4-35B-A3B-NVFP4-Dense8-Infernix Qwen4-35B-A3B-NVFP4-Infernix.ngram --local-dir <nvme dir>
hf download Wallawalla47/Qwen4-35B-A3B-NVFP4-Infernix Qwen4-35B-A3B-BF16-P12.ngram --local-dir <nvme dir>
```

Either table gives this artifact the same quality and speed in my measurements (2026-12-04): perplexity 4.7207 with
the FP8 table and 4.7186 with BF16 P12 (INT8 KV, the quick set in [Quality](#quality)), and drafted decode of 977-979,
800-804 and 998-1,000 tok/s on the three prompts in [Drafting](#drafting) with FP8 against 980-984, 831-834 and 957
with BF16 P12. The tables give slightly different greedy text, so acceptance moves with the prompt either way. The
FP8 table is the smaller download and the one this artifact was converted, verified and measured with; BF16 P12
holds Qwen's original values, and Infernix decodes them exactly: scored with the BF16 P12 volume and with an unpacked BF16 volume, the bit-exact artifact gave the same perplexity to every digit and a KL of 0.

## Requirements

- **GPU:** built and tuned on an NVIDIA RTX 5090 (Blackwell, `sm_120a`, 32 GB). Other cards have not been tested.
- **VRAM:** the weights take 19.5 GiB with every routed expert resident, 20.1 GiB with the drafters and proposal head
  the command in [Run](#run) loads. What is left holds the KV cache: `--max-context auto` with `--kv-dtype int8` takes
  767,040 tokens (8.0 GiB) beside them on my card (no display attached, two lanes). `infernix-serve --plan plan.json`
  reports what fits on your machine without loading.
- **RAM:** Infernix keeps the n-gram table in RAM when it fits: 19.1 GiB for the FP8 table (32.1 GiB for BF16 P12),
  plus the prefix cache's share. With less RAM, or `--ngram-residency volume`, it reads rows from the drive through a cache.
- **Disk:** 24.0 GB for the artifact, plus 20.5 GB for the FP8 n-gram volume on an NVMe drive.
- **Engine:** [Infernix](https://github.com/Wallawalla47/Infernix) at the version above, through its launcher,
  `infernix-serve` or `infernix`. I run it on Windows; the engine also builds on Linux, where I have not run this
  model.

## Run

```bat
infernix-serve.exe Qwen4-35B-A3B-NVFP4-Dense8-Infernix.infernix --ngram-volume <nvme dir>\Qwen4-35B-A3B-NVFP4-Infernix.ngram ^
  --max-context auto --kv-dtype int8 --spec dflash2 --draft-tokens auto --lm-head-draft
```

- `--max-context auto` takes the largest context one request can hold in the free VRAM, up to the model's native
  1,048,576 tokens; the lanes share that pool.
- `--kv-dtype int8` stores the KV cache in 8 bits, about half the memory of the default `bf16`.
- `--spec dflash2` drafts with the bundled DFlash2 drafter (`--spec auto` picks it too); `--draft-tokens auto` verifies
  as many of its 7 drafts a round as their calibrated probabilities make worthwhile; `--lm-head-draft` drafts from the
  proposal head (the 131,072 most frequent tokens). For a request decoding alone, drafting changes the speed,
  never the output; requests drafting together (a fast path) can get slightly different output.
- Add `--vision` for images and video, and `--max-concurrency N` (1 to 8) for several lanes.

This command, with `--max-concurrency 2` added, was checked on this artifact on 2026-12-04 (RTX 5090, 96 GB RAM,
the engine version above), greedy with thinking on:

- **Startup:** `--max-context auto` took 799,552 tokens (8.3 GiB of INT8 KV beside 19.9 GiB of weights and drafters);
  no warnings. On `main` at `c71d04301` (2026-12-06, no display attached) it takes 767,040 tokens (8.0 GiB beside
  20.1 GiB), and `--plan` reports the same context and KV pool as the start.
- **One request** of 1,024 tokens decoded at 670 tok/s (62 % of the drafts accepted).
- **Two at once** decoded at 426 and 460 tok/s each, drafting in pairs (the build before `dflash2-rows`).
- **The first request again** gave its output exactly (4,183 characters of reasoning and answer).
- **A 13,252-token prompt** prefilled at 12.3k tok/s (first token in 1.1 s).

This was a functional check, not a benchmark.

### Optional: the DSpine2 drafter

[Qwen4-35B-A3B-DSpine2-NVFP4-Infernix](https://huggingface.co/Wallawalla47/Qwen4-35B-A3B-DSpine2-NVFP4-Infernix)
(389 MB) is Tencent's DSpine2 drafter for this model. It is an alternative to the bundled DFlash2 drafter for long agent
sessions that mostly send one request at a time. On this artifact (INT8 KV, 2026-12-20) it decoded 9 % faster than
DFlash2 one request at a time in a sampled agentic replay with prompts of 25K-125K tokens (546 against 501 tok/s),
and was level over all of the replay's decoding (+0.8 %). On short prompts it was 12-23 % slower at one to four
requests, and level at eight. It leaves about 3.5 % less KV cache.

It runs only when you name its file; otherwise DFlash2 drafts as before:

```bat
infernix-serve.exe Qwen4-35B-A3B-NVFP4-Dense8-Infernix.infernix --ngram-volume <nvme dir>\Qwen4-35B-A3B-NVFP4-Infernix.ngram ^
  --max-context auto --kv-dtype int8 --spec auto --draft-tokens auto ^
  --draft-model Qwen4-35B-A3B-DSpine2-NVFP4-Infernix.infernix
```

Leave out `--lm-head-draft` with it: after long prompts the full head drafts faster. In the launcher, download it on
**Discover** and choose it on this model's **Configure** page. It needs a build from `main` of 20 December 2026 or later;
the release windows-2026.12.15 does not have it.

It serves the OpenAI Chat Completions and Responses APIs and the Anthropic Messages API. The
[Qwen4-35B-A3B guide](https://github.com/Wallawalla47/Infernix/blob/main/docs/qwen4-35b-a3b.md) covers the routes,
reasoning effort, tools, images and video, and conversion.

## Dynamic LoRA

For conditional ablation we recommend [Infernix Dynamic LoRA](https://github.com/Wallawalla47/Infernix/blob/d01979a7e143792b63ed996825db8ad0be472927/docs/lora.md#dynamic-lora). In chat, the base model runs until the [gate](https://huggingface.co/wallawalla47/Qwen4-35B-A3B-NVFP4-Dense8-Infernix/resolve/main/ablation/refusal-cut-v1-qwen4-35b-a3b/refusal-cut-v1-qwen4-35b-a3b.safetensors) predicts a refusal. Infernix then replays the prompt with the adapter before generating a reply. Raw token prompts stay on the base model. In this mode Infernix reads only the detector from the sidecar. The direction cut and its measurements below are a separate option.

**Shared gate.** This detector was fitted on another artifact. Select it manually and check false triggers and missed refusals on your prompts. An artifact mismatch warning is expected.

Suggested adapter: [JoseCarlosGarcia95/Qwen4-35B-A3B-Abliterated-LoRA](https://huggingface.co/JoseCarlosGarcia95/Qwen4-35B-A3B-Abliterated-LoRA).

**Launcher** - Open **Dynamic LoRA**, choose the model configuration and select or download the adapter. Save the gate in a model folder, click **Rescan**, select the gate, save and reload from **Models**.

**CLI or server** - Use an Infernix build listing `--dynamic-lora` in its help. Download the files in a separate directory for this model.

```sh
hf download wallawalla47/Qwen4-35B-A3B-NVFP4-Dense8-Infernix ablation/refusal-cut-v1-qwen4-35b-a3b/refusal-cut-v1-qwen4-35b-a3b.safetensors --local-dir .
hf download JoseCarlosGarcia95/Qwen4-35B-A3B-Abliterated-LoRA adapter_config.json adapter_model.safetensors --local-dir adapters/Qwen4-35B-A3B-Abliterated-LoRA
```

From that directory, add these options to the ordinary Infernix command. Leave `--ablate`, `--dynamic-ablation`, `--lora`, `--loop-adapter` and `--lossless` unset.

```text
--dynamic-lora adapters/Qwen4-35B-A3B-Abliterated-LoRA --ablation-gate ablation/refusal-cut-v1-qwen4-35b-a3b/refusal-cut-v1-qwen4-35b-a3b.safetensors
```

## Drafting

One request, greedy, 512 tokens, this artifact, INT8 KV, the FP8 n-gram table, RTX 5090, three prompts, each run twice
(2026-12-04, the engine version above):

| Prompt | Plain (`--spec off`) | Recommended (`--spec dflash2 --draft-tokens auto --lm-head-draft`) | Tokens a round |
|---|---:|---:|---:|
| a word problem | 271.8-273.3 tok/s | 977.1-978.5 tok/s | 6.31 |
| Python code | 272.2-272.3 | 799.5-804.2 | 4.69 |
| a quadratic | 272.3-273.2 | 997.6-999.7 | 6.23 |

Earlier the same day, before a fix that made every decode width compute a column alike (which also sped drafting by
up to 5 %), MTP drafting (`--spec mtp --draft-tokens auto`) decoded 409-457 tok/s on these prompts and DFlash2 without
the proposal head 752-911: DFlash2 decodes about twice as fast as MTP, so `--spec auto` takes it. These prompts are
short and predictable; real text accepts fewer drafts and decodes slower. The drafted runs give the plain runs' text
on every prompt.

## Quality

Perplexity on Infernix's perplexity corpus (quick set: one stream per domain, 261,161 scored tokens, 4,096-token
windows at a 2,048-token stride), against the bit-exact artifact's lossless route (every operation correctly rounded)
as the reference (2026-12-04, FP8 n-gram table):

| Artifact and route | Perplexity | KL divergence from the reference | Same top token |
|---|---:|---:|---:|
| bit-exact, `--lossless` (the reference) | 4.7157 | | |
| bit-exact, default, `bf16` KV | 4.7195 | 0.0184 | 94.9 % |
| **this artifact, default, `bf16` KV** | **4.7177** | 0.0192 | 94.8 % |
| **this artifact, default, `int8` KV** | **4.7207** | 0.0193 | 94.8 % |
| this artifact, `--lossless` | 4.7184 | 0.0176 | 95.1 % |

Storing the dense projections in 8 bits cost no measurable quality on these texts. With the BF16 P12 n-gram table in
place of FP8 this artifact scored 4.7186 (`int8` KV), and the bit-exact one 4.7193 (`bf16` KV). These runs used the
then-default 16-bit prompt experts; against them the three-term default since 2026-12-06 measured KL 0.019360 against
0.019344 on another window set ([Routes and precision](#routes-and-precision)).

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

## Loop adapter

Jason Titus's [Looped Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) recurrent-depth
adapter (MIT) runs at runtime beside this artifact: layers 12-27 run `--loop-passes` times a token (3 by default, up to
8; 1 is the base model) through its trained entry and four cross-pass mixers. Download its `ckpt_best` files and name
the `.safetensors` with `--loop-adapter`:

```bat
hf download sliderforthewin/Looped-Qwen4-35B-A3B ckpt_best.safetensors ckpt_best.json --local-dir <dir>\Looped-Qwen4-35B-A3B
infernix-serve.exe <artifact> <your usual options> --loop-adapter <dir>\Looped-Qwen4-35B-A3B\ckpt_best.safetensors --loop-passes 3
```

In the launcher: **Configure → Loop adapter**. Every request runs the server's depth. Each pass keeps its own KV and
state, so the same context takes about 1.7 times the KV memory at depth 3, and decode is slower: on the bit-exact
NVFP4 artifact with `--spec dflash2`, 377-382 tok/s at depth 3 against 671-675 without the adapter (one request,
`--reproducible`). On reference text it did not lower perplexity here (+0.09 % at depth 3), and on the base model's own
chat answers it lowered it slightly (up to 0.66 %); the release's reported 4.5 % was not reproduced. It does not
combine with `--ablate` or `--lossless`. Details:
[Looped Qwen4-35B-A3B](https://github.com/Wallawalla47/Infernix/blob/main/docs/looped-qwen.md#looped-qwen4-35b-a3b).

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
hf download Wallawalla47/Qwen4-35B-A3B-NVFP4-Dense8-Infernix --include "loop-adapter/*" --local-dir <nvme dir>
infernix-serve <nvme dir>\Qwen4-35B-A3B-NVFP4-Dense8-Infernix.infernix --ngram-volume <nvme dir>\Qwen4-35B-A3B-NVFP4-Infernix.ngram ^
  --loop-adapter <nvme dir>\loop-adapter --loop-passes 3
```

`--loop-passes N` is the depth (default 3, the adapter's own; 1 to 8). `infernix` (CLI) and `infernix-perplexity`
take the same options. Each pass adds the core's 16 layers to a token's 40, so decode and prompts run slower and the
KV and state of the core grow with `T`: on the RTX 5090, NVFP4 with `--spec dflash2` decoded at 377-382 tok/s with the adapter at `T = 3` against 671-675 without it, and prompts score at about 0.57 times the base's rate. On
reference text the loop does not lower the perplexity (+0.07 % to +0.09 % on Infernix's quick corpus at `T = 3`, FP8 and NVFP4); its claimed
gain is in reasoning, which these checks do not measure.

Drafting (`--spec auto`, DFlash2 or MTP), the prefix cache and `--reproducible` work with the adapter. The
checks, the refusals (`--lossless`, `--ablate`, `--reference`, a request depth other than the server's) and the
mathematics are in the [Looped Qwen guide](https://github.com/Wallawalla47/Infernix/blob/main/docs/looped-qwen.md#looped-qwen4-35b-a3b).

Attribution: the adapter is the work of Jason Titus
([sliderforthewin](https://huggingface.co/sliderforthewin)), MIT license, copied unmodified from
`sliderforthewin/Looped-Qwen4-35B-A3B` at revision `7b08957d` (the source declares MIT in its card metadata;
`loop-adapter/LICENSE` is the MIT text as the author's other loop adapters carry it). Infernix's
implementation is independent of the adapter's authors and not endorsed by them.

## Routes and precision

- **Default:** the routed experts run RadixArk's NVFP4 weights. Prompts take the 8-bit-class routes (Dense8's default
  since 2026-12-12, the same as `--a8-activations`): the experts on two NVFP4 terms per activation, the 8-bit dense
  projections and hyper-connection mixers on 8-bit activations. Against the 16-bit class (`--a16-activations`) prompts
  ran 24.9 % faster at ~1K tokens, 27.6 % at ~8K and 23.3 % at ~64K, at KL 0.068791 against 0.066477 from Qwen's FP8
  model on WikiText-2 (200 windows of 512 tokens; RTX 5090, INT8 KV, 2026-12-11).
  Decode and draft verification keep 16-bit activations. Requests decoding together draft together: rounds of two
  to four requests share one DFlash2
  proposal and one verify call (`dflash2-rows`), the drafts per request chosen each round from their calibrated
  probabilities against the rounds' measured cost. Requests are also preempted and replayed under KV pressure,
  and resume the prefix cache at any position. These request-coupling paths are registered ahead of a quality gate,
  so a request's output can depend on the requests beside it. Against the same build without `dflash2-rows`
  (Dense8, INT8 KV, 16 requests of 512 + 256 tokens), two requests at a time finished 5-8 % sooner, three 17 % and four 13-17 %
  (the bit-exact artifact at four sampled: 17 %); rounds of five or more requests decode without drafting.
- **`--reproducible`:** deterministic and request-invariant: a request's output never depends on other requests
  (prompt experts on 16-bit activations).
- **`--a16-activations`:** the 16-bit class in prompts (the default until 2026-12-12): an expert's calls of more than 8
  tokens take `expert-a4-residual-3` (each activation as three NVFP4 terms, each holding what the ones before it left;
  against the bit-exact artifact's lossless route KL 0.019360 and top-1 agreement 94.28 % where 16-bit prompt experts
  read 0.019344 and 94.31 %), and the dense projections run 16-bit activations.
- **`--a8-activations`:** names the default's 8-bit-class prompt routes explicitly.
- **`--expert-a4-activations`** (opt-in, lossier): prompt experts W4A4 with RadixArk's static input scales, as the
  checkpoint's ModelOpt export specifies; decode stays 16-bit.
- **`--dynamic-ablation on`** with the sidecar: see [Ablation sidecar](#ablation-sidecar).
- **`--lossless`:** every operation correctly rounded (text, `--kv-dtype bf16`, no drafter; much slower).
- **DFlash2 trees** (`--draft-tree-nodes auto`, opt-in): a one-request round may verify a tree of the drafter's
  branches in place of its chain when the request's learned gain and the measured round times make it faster;
  measured no faster than chains on this model, so off by default.
- **`--lora FOLDER`:** a Hugging Face PEFT LoRA adapter applied at runtime ([LoRA adapters](https://github.com/Wallawalla47/Infernix/blob/main/docs/lora.md#qwen4-35b-a3b)).
- Not supported yet: int8 (W4A8) expert activations. Rounds of five or more requests
  decode without drafting.

The [guide's routes section](https://github.com/Wallawalla47/Infernix/blob/main/docs/qwen4-35b-a3b.md#routes-and-precision)
has the measurements behind each route.

## What is stored

Converted with Infernix's recipe `qwen4_35b_a3b_nvfp4_dense8` (components text, vision, MTP and DFlash2, plus the
proposal head and `--screen-heads`). `python -m tools.flash_next.verify_artifact` compared the artifact with RadixArk's
checkpoint and drafter (2026-12-04):

- **No mismatch:** 10,240 expert records, 944 tensors, and a 200,000-row sample of the n-gram volume.
- **Re-quantized:** 525 text-model parameters (the 8-bit classes below), the MTP drafter's 788 and the DFlash2
  drafter's 46.

| Part | Stored as |
|---|---|
| Routed experts (256 a layer, 40 layers) | RadixArk's NVFP4 codes, E4M3 block scales, FP32 multipliers and activation input scales unchanged, one record per expert |
| GDN input and output projections, QSA output projection, shared experts, hyper-connection mixers, PLE projections, final mixer, output head | 8-bit (`q8_g32_fp16`: one FP16 scale per 32 weights) from RadixArk's BF16 |
| QSA query/gate/key/value/indexer group, routers, token embedding, norms, convolutions, vision tower | RadixArk's BF16 and FP32 values |
| MTP drafter (drafting only) | projections 8-bit, routed experts 4-bit (`q4_g64_fp16`) |
| DFlash2 drafter (drafting only) | MLP NVFP4 on 16-bit activations, other projections 8-bit |
| Proposal head, head screens (drafting only) | the head's rows of the 131,072 most frequent tokens; 2-bit copies of both heads |
| PLE n-gram table | the FP8 volume: RadixArk's rows unchanged |

## Provenance

Converted with `tools.convert` (recipe `qwen4_35b_a3b_nvfp4_dense8`, `--components text,vision,mtp,dflash2`,
`--proposal --screen-heads`) from RadixArk's revisions `7d83fac3c8f038eebf69d6373e332853fb5001a7` (NVFP4) and
`cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7` (DFlash2). The MTP drafter was refreshed on 2026-12-07 from [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) (commit `b5e5f103d0`, which synced Qwen's BF16 MTP tensors bit for bit from Qwen/Qwen4-35B-A3B commit `e45bb9529f`) with `tools.convert --refresh mtp=` (the drafter's 24 objects converted again in the same formats, every other object copied from the previous artifact `ad00e148e6074467973006b2f8b00442`). The `artifact_id` is `72a2ef967fdd4b38949b9355a78418b9`. The
conversion report and the artifact's own provenance record the paths of the machine that converted it.

## License

Qwen4-35B-A3B is licensed under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0) by the Qwen team
(`LICENSE`), and RadixArk publishes its quantization and drafter under the same licence. `NOTICE` lists the changes
made here. The Infernix engine has its own license in its repository.
