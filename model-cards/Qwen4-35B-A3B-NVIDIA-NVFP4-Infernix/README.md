---
library_name: infernix
pipeline_tag: image-text-to-text
inference: false
license: apache-2.0
license_link: https://www.apache.org/licenses/LICENSE-2.0
base_model:
  - nvidia/Qwen4-35B-NVFP4
base_model_relation: quantized
tags:
  - infernix
  - qwen4
  - qwen4_moe
  - nvfp4
  - nvidia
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

# Qwen4-35B-A3B NVIDIA NVFP4 for Infernix (bit-exact)

> **AI disclaimer:** this artifact, its conversion recipe, the engine that runs it and most of this
> card were made with AI (mostly Claude Opus 5.5). It is hobby work and is likely to be neither
> complete nor entirely accurate.

> [!NOTE]
> **Engine version:** checked on [Infernix](https://github.com/Wallawalla47/Infernix) `main` at `755e91aa7`
> (2026-12-15). It uses the recipe, formats and kernels of
> [Qwen4-35B-A3B-NVFP4-Infernix](https://huggingface.co/Wallawalla47/Qwen4-35B-A3B-NVFP4-Infernix), so a build that
> runs that artifact has everything this one needs.

Qwen's [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), in NVIDIA's own
[NVFP4 quantization](https://huggingface.co/nvidia/Qwen4-35B-NVFP4) (NVIDIA Model Optimizer, published 2026-12-14),
packed for [Infernix](https://github.com/Wallawalla47/Infernix), a C++/CUDA engine that runs it on **one RTX 5090**
(32 GB) with every routed expert resident in VRAM. One file holds the text model, Qwen's MTP drafter, RadixArk's
[DFlash2 drafter](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), the vision tower, a proposal head for
`--lm-head-draft` and 2-bit copies of the heads. The model's PLE n-gram table is a separate volume, **not in this
repository**: NVIDIA's table is byte for byte the one already published ([PLE n-gram tables](#ple-n-gram-tables)).

**The conversion is bit-exact:** every weight of NVIDIA's main model and vision tower is stored unchanged
([What is stored](#what-is-stored)). Only the drafters, which never change a lone request's output, are re-quantized,
and the MTP drafter is Qwen's republished one ([Provenance](#provenance)).

> **Which Qwen4-35B-A3B NVFP4 artifact?** NVIDIA's checkpoint and RadixArk's differ only in the routed experts: each
> calibrated its own NVFP4 quantization of Qwen's weights, and every other tensor, the n-gram table included, is the
> same in both. In my measurements ([Quality](#quality)) NVIDIA's experts are slightly further from Qwen's official
> model than RadixArk's (KL +1.8 % with both computed exactly). Plain decode runs at the same speed; drafted speed
> moves with how many drafts each prompt accepts. Choose this artifact when you want
> NVIDIA's quantization exactly as NVIDIA publishes it.
>
> **Faster alternative:**
> [Qwen4-35B-A3B-NVIDIA-NVFP4-Dense8-Infernix](https://huggingface.co/Wallawalla47/Qwen4-35B-A3B-NVIDIA-NVFP4-Dense8-Infernix)
> stores the dense projections in 8 bits (2.0 GB smaller): 340 tok/s plain against this artifact's 235, for 3-6 %
> more KL.

## Files

| File | Bytes | What it is |
|---|---:|---|
| `Qwen4-35B-A3B-NVIDIA-NVFP4-Infernix.infernix` | 25,975,725,312 | the artifact |
| `Qwen4-35B-A3B-NVIDIA-NVFP4-Infernix.infernix.conversion.json` | 714,628 | the converter's per-tensor report |
| `config.json` | | not read by Infernix; lets the Hub count downloads |
| `LICENSE`, `NOTICE` | | the Apache License 2.0; the changes made in this conversion |

```text
hf download Wallawalla47/Qwen4-35B-A3B-NVIDIA-NVFP4-Infernix --local-dir <nvme dir>
hf download Wallawalla47/Qwen4-35B-A3B-NVFP4-Dense8-Infernix Qwen4-35B-A3B-NVFP4-Infernix.ngram --local-dir <nvme dir>
```

## PLE n-gram tables

Qwen4-35B-A3B's per-layer embeddings read a 160,003,584-row n-gram table. It is not in the artifact: Infernix reads
it from a volume file, given with `--ngram-volume`, and keeps it in RAM when it fits (`--ngram-residency`). Put the
volume on an NVMe drive.

NVIDIA's checkpoint stores the table in FP8 with one scale (`0.005126953125`) shared by its 128 shards. It is not a
trained table: I compared all 160,003,584 rows (2026-12-15) and they are **byte for byte RadixArk's FP8 table**, already
published as `Qwen4-35B-A3B-NVFP4-Infernix.ngram`, and equal to Qwen's BF16 table quantized per tensor (scale =
largest magnitude / 448, FP32 division, round to nearest) with no exception. So this repository holds no volume of its
own; the artifact is bound to that volume, and any of the published Qwen4-35B-A3B volumes runs it:

| Table | File | Bytes | Where |
|---|---|---:|---|
| **FP8 (NVIDIA's and RadixArk's)**: the table this checkpoint stores, byte for byte (recommended; the artifact is bound to it) | `Qwen4-35B-A3B-NVFP4-Infernix.ngram` | 20,480,462,848 | [Qwen4-35B-A3B-NVFP4-Dense8-Infernix](https://huggingface.co/Wallawalla47/Qwen4-35B-A3B-NVFP4-Dense8-Infernix/blob/main/Qwen4-35B-A3B-NVFP4-Infernix.ngram) |
| **BF16 P12**: Qwen's unquantized BF16 table, every value bit for bit, packed losslessly into 12 bits | `Qwen4-35B-A3B-BF16-P12.ngram` | 34,493,411,328 | [Qwen4-35B-A3B-NVFP4-Infernix](https://huggingface.co/Wallawalla47/Qwen4-35B-A3B-NVFP4-Infernix/blob/main/Qwen4-35B-A3B-BF16-P12.ngram) |
| **Qwen FP8**: Qwen's own FP8 quantization of the same table (the same scale; it divides in BF16, so 2.8 % of values sit one FP8 step away) | `Qwen4-35B-A3B-FP8-Infernix.ngram` | 20,480,462,848 | [Qwen4-35B-A3B-FP8-Infernix](https://huggingface.co/Wallawalla47/Qwen4-35B-A3B-FP8-Infernix/blob/main/Qwen4-35B-A3B-FP8-Infernix.ngram) |

If you already run one of the Qwen4-35B-A3B artifacts, the volume you have runs this one. I checked this artifact with
the FP8 volume and with BF16 P12 (which holds the original values); the Qwen FP8 volume was checked on the Dense8
sibling, where it gave the recommended volume's greedy text on the check prompt.

## Requirements

- **GPU:** built and tuned on an NVIDIA RTX 5090 (Blackwell, `sm_120a`, 32 GB). Other cards have not been tested.
- **VRAM:** the same as the RadixArk bit-exact artifact (the same objects at the same sizes): about 21.7 GiB of
  weights and drafters with every routed expert resident; the rest holds the KV cache (`--max-context auto`).
  `infernix-serve --plan plan.json` reports what fits on your machine without loading.
- **RAM:** Infernix keeps the n-gram table in RAM when it fits: 19.1 GiB for an FP8 table (32.1 GiB for BF16 P12).
  With less RAM, or `--ngram-residency volume`, it reads rows from the drive through a cache.
- **Disk:** 26.0 GB for the artifact, plus 20.5 GB for the FP8 n-gram volume, on an NVMe drive.
- **Engine:** [Infernix](https://github.com/Wallawalla47/Infernix) at the version above, through its launcher,
  `infernix-serve` or `infernix`. I run it on Windows; the engine also builds on Linux, where I have not run this
  model.

## Run

```bat
infernix-serve.exe Qwen4-35B-A3B-NVIDIA-NVFP4-Infernix.infernix --ngram-volume <nvme dir>\Qwen4-35B-A3B-NVFP4-Infernix.ngram ^
  --max-context auto --kv-dtype int8 --spec auto --draft-tokens auto --lm-head-draft
```

- `--max-context auto` takes the largest context one request can hold in the free VRAM, up to the model's native
  1,048,576 tokens; the lanes share that pool.
- `--kv-dtype int8` stores the KV cache in 8 bits, about half the memory of the default `bf16`.
- `--spec auto` drafts with the bundled DFlash2 drafter; `--draft-tokens auto` verifies as many of its 7 drafts a
  round as their calibrated probabilities make worthwhile; `--lm-head-draft` drafts from the proposal head. `--spec mtp`
  drafts with the MTP head instead. For a request decoding alone, drafting changes the speed, never the output.
- Add `--vision` for images and video, and `--max-concurrency N` (1 to 8) for several lanes.

### Optional: the DSpine2 drafter

[Qwen4-35B-A3B-DSpine2-NVFP4-Infernix](https://huggingface.co/Wallawalla47/Qwen4-35B-A3B-DSpine2-NVFP4-Infernix)
(389 MB) is Tencent's DSpine2 drafter for this model. It is an alternative to the bundled DFlash2 drafter for long agent
sessions that mostly send one request at a time. On the [RadixArk Dense8 artifact](https://huggingface.co/Wallawalla47/Qwen4-35B-A3B-NVFP4-Dense8-Infernix) (INT8 KV, 2026-12-20) it decoded 9 % faster than
DFlash2 one request at a time in a sampled agentic replay with prompts of 25K-125K tokens (546 against 501 tok/s),
and was level over all of the replay's decoding (+0.8 %). On short prompts it was 12-23 % slower at one to four
requests, and level at eight. It leaves about 3.5 % less KV cache.

It runs only when you name its file; otherwise DFlash2 drafts as before:

```bat
infernix-serve.exe Qwen4-35B-A3B-NVIDIA-NVFP4-Infernix.infernix --ngram-volume <nvme dir>\Qwen4-35B-A3B-NVFP4-Infernix.ngram ^
  --max-context auto --kv-dtype int8 --spec auto --draft-tokens auto ^
  --draft-model Qwen4-35B-A3B-DSpine2-NVFP4-Infernix.infernix
```

Leave out `--lm-head-draft` with it: after long prompts the full head drafts faster. In the launcher, download it on
**Discover** and choose it on this model's **Configure** page. It needs a build from `main` of 20 December 2026 or later;
the release windows-2026.12.15 does not have it.

It serves the OpenAI Chat Completions and Responses APIs and the Anthropic Messages API. The
[Qwen4-35B-A3B guide](https://github.com/Wallawalla47/Infernix/blob/main/docs/qwen4-35b-a3b.md) covers the routes,
reasoning effort, tools, images and video, and conversion; everything there applies to this artifact.

## Dynamic LoRA

For conditional ablation we recommend [Infernix Dynamic LoRA](https://github.com/Wallawalla47/Infernix/blob/d01979a7e143792b63ed996825db8ad0be472927/docs/lora.md#dynamic-lora). In chat, the base model runs until the [gate](https://huggingface.co/wallawalla47/Qwen4-35B-A3B-NVIDIA-NVFP4-Infernix/resolve/main/ablation/gate-v1/gate.safetensors) predicts a refusal. Infernix then replays the prompt with the adapter before generating a reply. Raw token prompts stay on the base model.

Suggested adapter: [caglios/Qwen4-35B-A3B-heretic-v2-trial25-lora](https://huggingface.co/caglios/Qwen4-35B-A3B-heretic-v2-trial25-lora).

**Launcher** - Open **Dynamic LoRA**, choose the model configuration and select or download the adapter. Save the gate in a model folder, click **Rescan**, select the gate, save and reload from **Models**.

**CLI or server** - Use an Infernix build listing `--dynamic-lora` in its help. Download the files in a separate directory for this model.

```sh
hf download wallawalla47/Qwen4-35B-A3B-NVIDIA-NVFP4-Infernix ablation/gate-v1/gate.safetensors --local-dir .
hf download caglios/Qwen4-35B-A3B-heretic-v2-trial25-lora adapter_config.json adapter_model.safetensors --local-dir adapters/Qwen4-35B-A3B-heretic-v2-trial25-lora
```

From that directory, add these options to the ordinary Infernix command. Leave `--ablate`, `--dynamic-ablation`, `--lora`, `--loop-adapter` and `--lossless` unset.

```text
--dynamic-lora adapters/Qwen4-35B-A3B-heretic-v2-trial25-lora --ablation-gate ablation/gate-v1/gate.safetensors
```

## Speed

One request, greedy, thinking off, at most 512 tokens, INT8 KV, the FP8 n-gram volume in RAM, RTX 5090, Infernix
`755e91aa7`, 2026-12-15, decode speed as `infernix` reports it. The word problem and the code prompt ran three times,
interleaved with the RadixArk bit-exact artifact on the same build (median, then the range). Every drafted run gave the
plain run's text exactly, and every repeat its first run's.

| Prompt | Plain | `--spec auto` (DFlash2 + proposal head) |
|---|---:|---:|
| a word problem (160 tokens) | 235 tok/s (235.0-235.5) | 620 (619-620) |
| the same, RadixArk bit-exact | 235 (235.0-235.3) | 649 (569-649) |
| Python code (512 tokens) | 235 (234.6-234.9) | 852 (851.5-852.1) |
| the same, RadixArk bit-exact | 229 (228.5-235.2) | 809 (801-881) |

A first, uninterleaved pass (one run an arm, this artifact only) gave `--spec mtp` 441, 580 and 732 tok/s on the word
problem, the code prompt and a quadratic, and the quadratic 235 plain and 947 with `--spec auto`.

Plain decode runs the same kernels as the RadixArk artifact on weights of the same formats; on the code prompt
RadixArk's ran 228.5-228.8 tok/s twice and 235.2 once (not investigated). Drafted speed follows how many drafts the
model accepts on each prompt, which moves with the weights in either direction (-4 % and +5 % here). Prompt (prefill)
speed was not measured; this artifact runs the same prompt routes on the same formats. These are short, predictable
prompts, not a benchmark of real text.

## Quality

KL divergence from Qwen's official model on the README's measure: Qwen's
[FP8 checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) computed losslessly by Infernix (every operation
correctly rounded) as the reference, WikiText-2 test, 200 chunks of 512 tokens, the second half of each chunk scored
(51,000 positions), INT8 KV, BF16 logits, `infernix-certify` on `755e91aa7`. Lower is closer to the official model;
"paired" is NVIDIA minus RadixArk on the same positions, with its standard error over the 200 chunks.

| Arm | NVIDIA (this checkpoint) | RadixArk | Paired difference |
|---|---:|---:|---:|
| **the checkpoint computed losslessly** (`--lossless`, BF16 KV) | **0.06587** | 0.06468 (build `54cd15f44`) | +1.84 % (z 1.9) |
| **this artifact, prompts** (default route) | **0.06617** | 0.06541 | +1.17 % (z 1.2) |
| **this artifact, decode** (DFlash2, one request) | **0.06607** | 0.06555 | +0.80 % (z 0.8) |
| the Dense8 artifact, prompts | 0.07001 | 0.06874 | +1.85 % (z 2.1) |
| the Dense8 artifact, decode | 0.06826 | 0.06663 | +2.45 % (z 2.4) |

Perplexity on the same positions (the reference's is 7.4431): 7.4821 computed losslessly, 7.4876 in prompts and 7.4930
in decode on this artifact; 7.4750, 7.4726 and 7.4809 for RadixArk's. Every arm points the same way, two of the five
at about two standard errors: NVIDIA's quantization is a little further from Qwen's FP8 model than RadixArk's on this
text. On this artifact Infernix's default route adds 0.5 % KL to the lossless computation in prompts and 0.3 % in
decode. NVIDIA reports its checkpoint level with Qwen's BF16 model on GPQA Diamond, AA-LCR, IFBench, SciCode,
Terminal-Bench 2.1 and MMMU-Pro (their card); I have not run those benchmarks.

## Routes and precision

As for [Qwen4-35B-A3B-NVFP4-Infernix](https://huggingface.co/Wallawalla47/Qwen4-35B-A3B-NVFP4-Infernix#routes-and-precision):

- **Default:** the routed experts run NVIDIA's NVFP4 weights; prompt calls of more than 8 tokens take
  `expert-a4-residual-3` (three NVFP4 terms per activation), decode and draft verification 16-bit activations; every
  other projection runs its BF16 weights (bound as `bf16_p12` at load, exact). Requests decoding together draft
  together and can be preempted and replayed: these request-coupling paths are fast paths, so a request's output can
  depend on the requests beside it.
- **`--reproducible`:** deterministic and request-invariant.
- **`--a16-activations`**, **`--a8-activations`** (opt-in): prompt experts on 16-bit or two-term activations.
- **`--expert-a4-activations`** (opt-in, lossier): prompt experts W4A4 with NVIDIA's static input scales, as the
  checkpoint's ModelOpt export specifies (NVIDIA evaluated the checkpoint this way); decode stays 16-bit. On the
  Dense8 sibling it read KL 0.1039 against 0.0700 for that artifact's default prompt route.
- **`--lossless`:** every operation correctly rounded (`--kv-dtype bf16`, no drafter; much slower).

## What is stored

Converted with Infernix's recipe `qwen4_35b_a3b_nvfp4` (components text, vision, MTP and DFlash2, plus the proposal
head and `--screen-heads`). `python -m tools.flash_next.verify_artifact` compared the artifact with NVIDIA's checkpoint
(its `mtp.*` tensors Qwen's republished ones, below), RadixArk's drafter and the FP8 n-gram volume (2026-12-15):

- **No mismatch:** 10,240 expert records (with their input scales), 1,469 tensors, and a 200,000-row sample of the FP8
  n-gram volume (all 160,003,584 rows were compared with NVIDIA's shards separately, above).
- **Re-quantized:** only the drafters: the MTP drafter's 788 parameters and the DFlash2 drafter's 46.

Compared object by object with the RadixArk bit-exact artifact, every object is the same bytes except the 40 expert
banks, their 40 input-scale tables, and two resources: NVIDIA ships Qwen's current chat template and tokenizer config
(byte for byte those of the Qwen FP8 artifact), where RadixArk's artifacts carry the earlier ones. The three check
prompts tokenized to the same prompts on both.

| Part | Stored as |
|---|---|
| Routed experts (256 a layer, 40 layers) | NVIDIA's NVFP4 codes, E4M3 block scales, FP32 multipliers and activation input scales unchanged, one record per expert |
| Every other tensor of the text model and the vision tower | NVIDIA's BF16 and FP32 values unchanged |
| MTP drafter (drafting only) | Qwen's 2026-12-07 drafter: projections 8-bit (`q8_g32_fp16`), routed experts 4-bit (`q4_g64_fp16`) |
| DFlash2 drafter (drafting only) | MLP NVFP4 on 16-bit activations, other projections 8-bit |
| Proposal head, head screens (drafting only) | the head's rows of the 131,072 most frequent tokens; 2-bit copies of both heads |
| PLE n-gram table | not in this repository: bound to the FP8 volume `Qwen4-35B-A3B-NVFP4-Infernix.ngram` (id `0bfafffa06824e8117e6fa576d1642c4`), the checkpoint's table byte for byte |

## Provenance

Converted with `tools.convert` (recipe `qwen4_35b_a3b_nvfp4`, `--components text,vision,mtp,dflash2`,
`--proposal --screen-heads`, `--ngram-reuse` of the FP8 volume) at Infernix `main` `755e91aa7`, from NVIDIA's revision
`8e5a3e908c39c939720386f56dccabdcc4da79d1` and RadixArk's DFlash2 revision `162f0a55c9d0649a91eaf7d4514df15f6c5c95c8`.

**The MTP drafter is Qwen's republished one, not the one in NVIDIA's checkpoint.** NVIDIA's `mtp.*` tensors are the
MTP drafter Qwen published before 2026-12-07 (byte for byte RadixArk's revision `7d83fac3`). Qwen republished it on
2026-12-07, and on the RadixArk artifacts the new drafter accepted 3.2-5.0 tokens a round where the old one accepted
2.4-2.9. So the drafter was converted again with `tools.convert --refresh mtp=` from Qwen/Qwen4-35B-A3B revision
`c93e56b88723044caa5fb44d752795e41f7a0cc8` (its 24 objects in the same formats; every other object copied from the
conversion of NVIDIA's checkpoint as published). A drafter changes how fast a request decodes, never its output. The
`artifact_id` is `d5b4e33ba7a44228bd28f7b3b491e11d`. The conversion report and the artifact's own provenance record
the paths of the machine that converted it.

## License

Qwen4-35B-A3B is licensed under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0) by the Qwen team
(`LICENSE`); NVIDIA publishes its quantization, and RadixArk its drafter, under the same licence. `NOTICE` lists the
changes made here. The Infernix engine has its own license in its repository.
