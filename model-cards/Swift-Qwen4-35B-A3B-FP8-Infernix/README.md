---
library_name: infernix
pipeline_tag: image-text-to-text
inference: false
license: apache-2.0
license_link: https://www.apache.org/licenses/LICENSE-2.0
base_model:
  - ukisai/Swift-Qwen4-35B-A3B
base_model_relation: quantized
tags:
  - infernix
  - qwen4
  - qwen4_moe
  - swift
  - fp8
  - moe
  - expert-offload
  - mtp
  - dflash2
  - speculative-decoding
  - reasoning
  - blackwell
  - rtx-5090
  - multimodal
  - conversational
  - cuda
---

# Swift Qwen4-35B-A3B FP8 for Infernix (bit-exact, experts in RAM)

> **AI disclaimer:** this artifact, its conversion recipe, the engine that runs it and most of this
> card were made with AI (mostly Claude Opus 5.5). It is hobby work and is likely to be neither
> complete nor entirely accurate.

> [!NOTE]
> **Engine version:** this artifact needs [Infernix](https://github.com/Wallawalla47/Infernix) release
> windows-2026.12.11 (`main` at `3c059182d`) or later, the build it was checked on. Its format, recipe and kernels
> are those of [Qwen4-35B-A3B-FP8-Infernix](https://huggingface.co/Wallawalla47/Qwen4-35B-A3B-FP8-Infernix).

UkisAI's [Swift Qwen4-35B-A3B (FP8)](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-FP8), a reasoning-efficient
fine-tune of [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) that UkisAI reports thinks with markedly
fewer tokens than the base model (their card has the method and benchmarks), packed for
[Infernix](https://github.com/Wallawalla47/Infernix), a C++/CUDA engine that runs it on **one RTX 5090** (32 GB). Its
30 GiB of FP8 routed experts do not fit the card beside the rest of the model, so they stay in RAM (or on the SSD)
behind a VRAM expert cache, as Infernix runs Qwen3.8-Flash-Next. One artifact, in two files, holds the text model,
its MTP drafter, RadixArk's [DFlash2 drafter](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), the vision
tower, a proposal head for `--lm-head-draft` and 2-bit copies of the heads. The model's PLE n-gram table is a separate
volume, **not in this repository**: use one of the published Qwen4-35B-A3B volumes ([PLE n-gram tables](#ple-n-gram-tables)).

**The conversion is bit-exact:** every weight of Swift's main model and vision tower is stored unchanged
([What is stored](#what-is-stored)). Only the drafters, which propose tokens for the model to verify, are
re-quantized.

This is the same conversion as [Qwen4-35B-A3B-FP8-Infernix](https://huggingface.co/Wallawalla47/Qwen4-35B-A3B-FP8-Infernix)
(the same recipe, options, drafters and file layout), from Swift's checkpoint in place of Qwen's. Swift's FP8 checkpoint
is built on Qwen's: its n-gram table is Qwen's byte for byte, and in the tensors I sampled its routed experts,
router, shared experts, hyper-connections and vision tower are Qwen's bytes while its attention projections (Gated
DeltaNet and sparse attention) are Swift's own BF16 values, as UkisAI describes ([Provenance](#provenance)).

## Files

| File | Bytes | What it is |
|---|---:|---|
| `Swift-Qwen4-35B-A3B-FP8-Infernix-00001-of-00002.infernix` | 32,000,000,000 | the artifact's first file: give this one to Infernix |
| `Swift-Qwen4-35B-A3B-FP8-Infernix-00002-of-00002.infernix` | 8,110,240,000 | its second file, opened from beside the first |
| `Swift-Qwen4-35B-A3B-FP8-Infernix-00001-of-00002.infernix.conversion.json` | 737,681 | the converter's per-tensor report |
| `config.json` | | not read by Infernix; lets the Hub count downloads |
| `ablation/refusal-cut-v1-qwen4-35b-a3b/` | 384,312 | the optional refusal-cut sidecar, one file ([below](#ablation-sidecar)) |
| `loop-adapter/` |  | the Looped Qwen4-35B-A3B loop adapter (Jason Titus, MIT), four files ([below](#looping)) |
| `LICENSE`, `NOTICE` | | the Apache License 2.0; the changes made in this conversion |

```text
hf download Wallawalla47/Swift-Qwen4-35B-A3B-FP8-Infernix --local-dir <nvme dir>
hf download Wallawalla47/Qwen4-35B-A3B-FP8-Infernix Qwen4-35B-A3B-FP8-Infernix.ngram --local-dir <nvme dir>
```

## PLE n-gram tables

Qwen4-35B-A3B's per-layer embeddings read a 160,003,584-row n-gram table. It is not in the artifact: Infernix reads
it from a volume file, given with `--ngram-volume`, and keeps it in RAM when it fits (`--ngram-residency`). Put the
volume on an NVMe drive. Swift's n-gram table is byte for byte Qwen's, so this repository holds no volume of its own;
the artifact is bound to Qwen's FP8 volume, and any of the published Qwen4-35B-A3B volumes runs it:

| Table | File | Bytes | Where |
|---|---|---:|---|
| **Qwen FP8**, one BF16 scale for the table: the table this checkpoint stores, word for word (recommended; the artifact is bound to it) | `Qwen4-35B-A3B-FP8-Infernix.ngram` | 20,480,462,848 | [Qwen4-35B-A3B-FP8-Infernix](https://huggingface.co/Wallawalla47/Qwen4-35B-A3B-FP8-Infernix/blob/main/Qwen4-35B-A3B-FP8-Infernix.ngram) |
| **BF16 P12**: Qwen's unquantized BF16 table, every value bit for bit, packed losslessly into 12 bits | `Qwen4-35B-A3B-BF16-P12.ngram` | 34,493,411,328 | [Qwen4-35B-A3B-NVFP4-Infernix](https://huggingface.co/Wallawalla47/Qwen4-35B-A3B-NVFP4-Infernix/blob/main/Qwen4-35B-A3B-BF16-P12.ngram) |
| **RadixArk FP8**: RadixArk's re-quantization of the BF16 table (NVIDIA's NVFP4 checkpoint stores the same table, byte for byte) | `Qwen4-35B-A3B-NVFP4-Infernix.ngram` | 20,480,462,848 | [Qwen4-35B-A3B-NVFP4-Dense8-Infernix](https://huggingface.co/Wallawalla47/Qwen4-35B-A3B-NVFP4-Dense8-Infernix/blob/main/Qwen4-35B-A3B-NVFP4-Infernix.ngram) |

If you already run Qwen4-35B-A3B-FP8-Infernix, its volume is the one to give this artifact. I checked this artifact
with the Qwen FP8 volume only; the other two were measured on the base model's artifacts, where they scored the same.

## Requirements

- **GPU:** built and tuned on an NVIDIA RTX 5090 (Blackwell, `sm_120a`, 32 GB). Other cards have not been tested.
- **VRAM:** the dense weights, drafters, KV cache and the expert cache share the card. In the checks below
  (`--max-context 32768`, INT8 KV) the cache held 8,543 of the 10,240 experts (3.0 MiB each).
  `infernix-serve --plan plan.json` reports what fits on your machine.
- **RAM:** as for Qwen4-35B-A3B-FP8-Infernix: by default (`--expert-ram-layout exclusive`) RAM holds the experts VRAM
  does not (about 26 GiB on a 96 GB machine), plus 19.1 GiB for the FP8 n-gram table when it is kept in RAM.
  `--expert-ram-mib` caps the experts and `--ngram-residency volume` reads the table's rows from the drive.
- **Disk:** 40.1 GB for the artifact and 20.5 GB for the FP8 n-gram volume (34.5 GB for BF16 P12), on an NVMe drive:
  experts not in RAM are read from the artifact.
- **Engine:** [Infernix](https://github.com/Wallawalla47/Infernix) at the version above, through its launcher,
  `infernix-serve` or `infernix`. I run it on Windows; the engine also builds on Linux, where I have not run this
  model.

## Run

```bat
infernix-serve.exe Swift-Qwen4-35B-A3B-FP8-Infernix-00001-of-00002.infernix --ngram-volume <nvme dir>\Qwen4-35B-A3B-FP8-Infernix.ngram ^
  --max-context 262144 --kv-dtype int8 --spec auto --draft-tokens auto --lm-head-draft
```

- `--max-context` is fixed at startup; the KV cache takes pages from the expert cache as contexts grow. Any number up to
  the model's native 1,048,576 tokens starts.
- `--kv-dtype int8` stores the KV cache in 8 bits, about half the memory of the default `bf16`.
- `--spec auto` drafts with the bundled DFlash2 drafter; `--draft-tokens auto` verifies as many of its 7 drafts a
  round as their calibrated probabilities make worthwhile; `--lm-head-draft` drafts from the proposal head (the
  131,072 most frequent tokens). `--spec mtp` drafts with the MTP head instead.
- Add `--vision` for images and video, and `--max-concurrency N` (1 to 8) for several lanes.
- UkisAI benchmarked and trained Swift at `xhigh` reasoning effort; Infernix takes the effort per request as for the
  base model ([Qwen4-35B-A3B guide](https://github.com/Wallawalla47/Infernix/blob/main/docs/qwen4-35b-a3b.md)).
- The engine saves the expert cache's state beside the artifact (`.expert-state`) and starts warm from it; without
  one it fills VRAM in a built-in expert order calibrated for the base model (Swift's experts are Qwen's, its router
  too).

### Optional: the DSpine2 drafter

[Qwen4-35B-A3B-DSpine2-NVFP4-Infernix](https://huggingface.co/Wallawalla47/Qwen4-35B-A3B-DSpine2-NVFP4-Infernix)
(389 MB) is Tencent's DSpine2 drafter for this model. It is an alternative to the bundled DFlash2 drafter for long agent
sessions that mostly send one request at a time. On the base [FP8 artifact](https://huggingface.co/Wallawalla47/Qwen4-35B-A3B-FP8-Infernix) (INT8 KV, four lanes, 2026-12-20,
256 tokens a request) it decoded 14 % faster than DFlash2 after a 10,640-token guide (348 against 306 tok/s) and 7 %
faster after 8,233 tokens of C++ (276 against 258). On short prompts it was 6-14 % slower at one to four requests.

It runs only when you name its file; otherwise DFlash2 drafts as before:

```bat
infernix-serve.exe Swift-Qwen4-35B-A3B-FP8-Infernix-00001-of-00002.infernix --ngram-volume <nvme dir>\Qwen4-35B-A3B-FP8-Infernix.ngram ^
  --max-context 262144 --kv-dtype int8 --spec auto --draft-tokens auto ^
  --draft-model Qwen4-35B-A3B-DSpine2-NVFP4-Infernix.infernix
```

Leave out `--lm-head-draft` with it: after long prompts the full head drafts faster. In the launcher, download it on
**Discover** and choose it on this model's **Configure** page. It needs a build from `main` of 20 December 2026 or later;
the release windows-2026.12.15 does not have it.

It serves the OpenAI Chat Completions and Responses APIs and the Anthropic Messages API. The
[Qwen4-35B-A3B guide](https://github.com/Wallawalla47/Infernix/blob/main/docs/qwen4-35b-a3b.md) covers the routes,
reasoning effort, tools, images and video, experts in RAM, and conversion; everything there applies to this artifact.

## Dynamic LoRA

For conditional ablation we recommend [Infernix Dynamic LoRA](https://github.com/Wallawalla47/Infernix/blob/d01979a7e143792b63ed996825db8ad0be472927/docs/lora.md#dynamic-lora). In chat, the base model runs until the [gate](https://huggingface.co/wallawalla47/Swift-Qwen4-35B-A3B-FP8-Infernix/resolve/main/ablation/refusal-cut-v1-qwen4-35b-a3b/refusal-cut-v1-qwen4-35b-a3b.safetensors) predicts a refusal. Infernix then replays the prompt with the adapter before generating a reply. Raw token prompts stay on the base model. In this mode Infernix reads only the detector from the sidecar. The direction cut and its measurements below are a separate option.

**Shared gate.** This detector was fitted on another artifact. Select it manually and check false triggers and missed refusals on your prompts. An artifact mismatch warning is expected.

Use a PEFT adapter trained for this Swift checkpoint. Put `adapter_config.json` and `adapter_model.safetensors` in `adapters/my-adapter`.

**Launcher** - Open **Dynamic LoRA**, choose the model configuration and select or download the adapter. Save the gate in a model folder, click **Rescan**, select the gate, save and reload from **Models**.

**CLI or server** - Use an Infernix build listing `--dynamic-lora` in its help. Download the files in a separate directory for this model.

```sh
hf download wallawalla47/Swift-Qwen4-35B-A3B-FP8-Infernix ablation/refusal-cut-v1-qwen4-35b-a3b/refusal-cut-v1-qwen4-35b-a3b.safetensors --local-dir .
```

From that directory, add these options to the ordinary Infernix command. Leave `--ablate`, `--dynamic-ablation`, `--lora`, `--loop-adapter` and `--lossless` unset.

```text
--dynamic-lora adapters/my-adapter --ablation-gate ablation/refusal-cut-v1-qwen4-35b-a3b/refusal-cut-v1-qwen4-35b-a3b.safetensors
```

## Checks

Functional checks on 2026-12-13 (Infernix windows-2026.12.11, RTX 5090, 96 GB RAM, `--max-context 32768`, INT8 KV,
the Qwen FP8 n-gram volume, one request at a time, greedy, three short prompts - a time-difference question, a Python
function capped at 384 tokens, a quadratic - each a fresh server process with no saved expert state). These are
checks, not benchmarks: the speeds are single short requests on a cold cache.

| Arm | Greedy output against plain decoding | Wall-clock tok/s (3 prompts) |
|---|---|---:|
| plain (`--spec off`) | | 145-184 |
| `--spec dflash2 --lm-head-draft` | the same on all 3 | 287-453 |
| `--spec auto --lm-head-draft --vision` (DFlash2) | the same on all 3; a red test image answered "Red" | 256-466 |
| `--spec mtp` | the same on 2; on the Python prompt it parts in the thinking text (character 505 of 1,292) | 219-326 |
| `--ablate ... --dynamic-ablation on` (with `--spec auto`) | the same on 2; parts at the same place and to the same text as `--spec mtp` | 259-469 |
| `--loop-adapter ... --loop-passes 3` (with `--spec mtp`) | differs, as expected (a different computation); correct answers on all 3 | 115-209 |

The two partings are the engine's, not this artifact's: the base
[Qwen4-35B-A3B-FP8-Infernix](https://huggingface.co/Wallawalla47/Qwen4-35B-A3B-FP8-Infernix), run the same way on the
same build, kept plain decoding's output with neither `--spec mtp` nor the ablate arm on the Python prompt either
(both parting at the same character, to the same text as each other), and kept it on the other two. With the default
fast paths a drafted or ablated server's greedy text can part from plain decoding's where two words score almost the
same (I did not check these arms on `--reproducible`).

## Drafting

The drafters are the base model's: Swift's MTP head is byte for byte Qwen's (the MTP weights Qwen republished on
2026-12-07), and RadixArk's DFlash2 drafter was trained against the base Qwen4-35B-A3B. Swift changes the attention
weights, so the drafts may be accepted less often than on the base model; I have not measured acceptance or speed on
this artifact beyond the checks above, so the base FP8 artifact's
[drafting figures](https://huggingface.co/Wallawalla47/Qwen4-35B-A3B-FP8-Infernix#drafting) do not carry over.
`--spec auto` takes DFlash2, as on the base model; in the short checks above DFlash2 ran with the proposal head and MTP
without it, so they do not compare the two drafters.

## Ablation sidecar

`ablation/refusal-cut-v1-qwen4-35b-a3b/` holds a copy of the optional refusal-cut sidecar for Infernix's `--ablate`
published with the base Qwen4-35B-A3B artifacts (one file, 384 KB). It removes refusals by projecting a refusal
direction out of the attention and MLP outputs of a band of layers; with `--dynamic-ablation on`, a gate reads the
model's hidden state at the end of each user message and sends only the conversations it judges likely to be refused
to the cut. Its fitting and its measured results (on the base model) are on the
[base FP8 artifact's card](https://huggingface.co/Wallawalla47/Qwen4-35B-A3B-FP8-Infernix#ablation-sidecar).

```bat
infernix-serve.exe <artifact> <your usual options> ^
  --ablate <dir>\ablation\refusal-cut-v1-qwen4-35b-a3b\refusal-cut-v1-qwen4-35b-a3b.safetensors --dynamic-ablation on
```

**It was fitted on the base model, not on Swift.** Swift's attention weights differ from Qwen's, so the refusal
direction, the band and the gate's thresholds were not measured on this model: the startup log warns that the sidecar
was not fitted on this artifact. On this artifact I checked only that it loads and serves (the table above); its
refusal and gate rates here are not measured. The sidecar removes refusals; it adds no knowledge and no capability.
What you run with it is your responsibility.

## Looping

`loop-adapter/` holds a copy of Jason Titus's
[Looped Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) recurrent-depth loop adapter
(its `ckpt_best` checkpoint, MIT), the same files as in the base FP8 repository. With it, Infernix runs the model's
middle layers 12-27 `T` times for every token; `--loop-passes 1` is the model without the loop.

```text
infernix-serve <nvme dir>\Swift-Qwen4-35B-A3B-FP8-Infernix-00001-of-00002.infernix --ngram-volume <nvme dir>\Qwen4-35B-A3B-FP8-Infernix.ngram ^
  --loop-adapter <nvme dir>\loop-adapter --loop-passes 3
```

**The adapter was trained on the base Qwen4-35B-A3B, not on Swift**, whose attention weights differ; its authors'
reported gains are for the base model. On this artifact I checked only that it loads and answers the three check
prompts correctly at `T = 3` (table above). Each pass adds the core's 16 layers to a token's 40, so it decodes and
prefills slower. The [Looped Qwen guide](https://github.com/Wallawalla47/Infernix/blob/main/docs/looped-qwen.md#looped-qwen4-35b-a3b)
has the options and the mathematics.

Attribution: the adapter is the work of Jason Titus
([sliderforthewin](https://huggingface.co/sliderforthewin)), MIT license, copied unmodified from
`sliderforthewin/Looped-Qwen4-35B-A3B` at revision `7b08957d` (`loop-adapter/README.md` and `loop-adapter/LICENSE`).
Infernix's implementation is independent of the adapter's authors and not endorsed by them.

## Routes and precision

As for [Qwen4-35B-A3B-FP8-Infernix](https://huggingface.co/Wallawalla47/Qwen4-35B-A3B-FP8-Infernix#routes-and-precision):

- **Default:** the routed experts run the FP8 weights on 16-bit activations; every other projection runs its BF16
  weights. Long prompt calls take the faster `expert-fp8-pair` route (two MXFP8 terms per activation, FP32 sums);
  decode, draft verification and the experts served from RAM by the CPU keep exact sums. Requests decoding together
  draft together and can be preempted and replayed: these request-coupling paths are fast paths, so a request's
  output can depend on the requests beside it.
- **`--reproducible`:** deterministic and request-invariant.
- **`--a8-activations`** (opt-in): one MXFP8 term per activation in long prompt calls.
- **`--lossless`:** every operation correctly rounded (`--kv-dtype bf16`, no drafter; much slower).
- Not supported: `--expert-a4-activations`. LoRA adapters (`--lora`) apply as on the base model, unchecked on this artifact.

The quality and speed figures on the base FP8 card were measured on Qwen's weights; I have not measured this
artifact's perplexity or KL. Its routes and kernels are the same, and its weights are Swift's unchanged.

## What is stored

Converted with Infernix's recipe `qwen4_35b_a3b_fp8` (components text, vision, MTP and DFlash2, plus the proposal
head and `--screen-heads`). `python -m tools.flash_next.verify_artifact` compared the artifact with Swift's checkpoint,
RadixArk's drafter and the Qwen FP8 n-gram volume (2026-12-13):

- **No mismatch:** 10,240 expert records, 1,469 tensors, and all 160,003,584 rows of the FP8 n-gram volume.
- **Re-quantized:** only the drafters: the MTP drafter's 788 parameters and the DFlash2 drafter's 46.

| Part | Stored as |
|---|---|
| Routed experts (256 a layer, 40 layers) | the checkpoint's E4M3FN codes and 128 x 128 tile scales unchanged (each F32 scale, all BF16 values, as its BF16 word), one record per expert |
| Every other tensor of the text model and the vision tower | Swift's BF16 and FP32 values unchanged |
| MTP drafter (drafting only) | projections 8-bit (`q8_g32_fp16`), routed experts 4-bit (`q4_g64_fp16`) |
| DFlash2 drafter (drafting only) | MLP NVFP4 on 16-bit activations, other projections 8-bit |
| Proposal head, head screens (drafting only) | the head's rows of the 131,072 most frequent tokens in 4 bits (`q4_g64_fp16`); 2-bit copies of both heads |
| PLE n-gram table | not in this repository: bound to the Qwen FP8 volume (id `763d4998a911c477dd2683131a643986`), which is the checkpoint's table word for word |

## Provenance

Converted with `tools.convert` (recipe `qwen4_35b_a3b_fp8`, `--components text,vision,mtp,dflash2`,
`--proposal --screen-heads`, `--ngram-reuse` of the Qwen FP8 volume) at Infernix `main` `93f3372a3`, from UkisAI's
revision `c9ab7645f3b6189146df38466aa398f662292976` (Swift FP8) and RadixArk's revision
`162f0a55c9d0649a91eaf7d4514df15f6c5c95c8` (DFlash2; its weights are byte for byte the revision the base FP8 artifact
was converted from). The `artifact_id` is `ead6145e508d4a69aff3aa968e4f964c`. The conversion report and the
artifact's own provenance record the paths of the machine that converted it.

How Swift's checkpoint relates to Qwen's ([Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8),
revision `96ea0a85`): its `config.json`, tokenizer, processor files and safetensors index are byte for byte Qwen's,
and 28 of its 33 weight shards are byte-identical to Qwen's, among them every shard of the n-gram table. In the five
that differ, sampled tensors show routed experts and their scales, the router, a shared expert, hyper-connection
weights, the vision tower and the MTP head byte for byte Qwen's (the MTP head is the one Qwen republished on
2026-12-07), while the Gated DeltaNet and sparse-attention projections are Swift's own, as UkisAI's card describes.

## License

Swift Qwen4-35B-A3B (FP8) is UkisAI's derivative of Qwen4-35B-A3B-FP8 (Copyright 2026 Alibaba Cloud), both under the
[Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0) (`LICENSE`); RadixArk's DFlash2 drafter is published
under the Apache License 2.0. The loop adapter is MIT (`loop-adapter/LICENSE`). `NOTICE` lists the changes made here.
The Infernix engine has its own license in its repository.
