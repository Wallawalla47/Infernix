---
library_name: infernix
pipeline_tag: image-text-to-text
inference: false
license: other
license_name: nvidia-open-model-agreement
license_link: https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-agreement/
base_model:
  - nvidia/Qwen3.8-Flash-Next-FP4-Local
base_model_relation: quantized
tags:
  - infernix
  - qwen3.8
  - qwen4_exp
  - nvfp4
  - mxfp8
  - moe
  - mtp
  - blackwell
  - rtx-5090
  - multimodal
  - conversational
  - cuda
---

# Qwen3.8-Flash-Next NVIDIA FP4-Local for Infernix

> **AI disclaimer:** this artifact, its conversion recipe, the engine that runs it and most of this
> card were made with AI (mostly Claude Opus 5.5). It is hobby work and is likely to be neither
> complete nor entirely accurate.

NVIDIA's [Qwen3.8-Flash-Next-FP4-Local](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-FP4-Local),
a quantization-aware distillation of Qwen3.8-Flash-Next (48 layers, 512 routed experts per layer,
top 10, an MTP drafter and vision), packed for [Infernix](https://github.com/Wallawalla47/Infernix), a
C++/CUDA engine that runs it on **one RTX 5090** (32 GB). The 24,576 routed experts live in pinned
host RAM, a VRAM cache holds the hot ones, the CPU computes part of each layer's misses, and the
29 GB PLE n-gram table is read from an NVMe drive.

The conversion is bit-exact: NVIDIA's NVFP4 experts and block scales, MXFP8 projections and NVFP4
n-gram table are kept as the checkpoint stores them.

## Files

| File | Bytes | What it is |
|---|---:|---|
| `Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-00001-of-00003.infernix` | 32,000,000,000 | model, part 1 of 3 (also holds the table of contents) |
| `Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-00002-of-00003.infernix` | 32,000,000,000 | model, part 2 of 3 |
| `Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-00003-of-00003.infernix` | 13,375,571,200 | model, part 3 of 3 |
| `Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix.ngram` | 29,127,258,112 | PLE n-gram volume (read in random 4 KiB blocks), NVIDIA's NVFP4 rows |
| `Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-00001-of-00003.infernix.conversion.json` | 883,511 | conversion report: sources, methods and formats per object |
| `loop-adapter/` |  | the Looped Qwen3.8-Flash-Next loop adapter (Jason Titus, after alesha-pro; MIT), four files ([below](#looping)) |
| `LICENSE`, `NOTICE` | | the Qwen Community License 1.0; attribution and the NVIDIA agreement |

Keep the three model parts in one directory and give Infernix part 1, as with a split GGUF. Put the
n-gram volume on an NVMe drive and pass it with `--ngram-volume`. Any of the other
[Qwen3.8-Flash-Next n-gram tables](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-NVIDIA-NVFP4-Dense8-Infernix#ple-n-gram-tables)
also runs this model.

This version (2026-10-24) needs an Infernix build from GitHub `main` at commit `51bdd498` or later, which
runs the vision MLPs in NVFP4; with an older build, update Infernix first.

## DFlash2 drafting

This model can draft with **[Qwen3.8-Flash-Next-DFlash2-Infernix](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-DFlash2-Infernix)**
(776 MB), Inco AI's [DFlash2 drafter](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2) packed
for Infernix. It decodes 8-11 % faster than the model's own MTP drafter with `--draft-tokens auto`
(26 % on sampled code). Download it next to the model and pass it with `--spec dflash2 --draft-model`:

```text
hf download Wallawalla47/Qwen3.8-Flash-Next-DFlash2-Infernix Qwen3.8-Flash-Next-DFlash2-Infernix.infernix --local-dir <dir>
infernix-serve <this model's part 1>.infernix --spec dflash2 \
  --draft-model <dir>/Qwen3.8-Flash-Next-DFlash2-Infernix.infernix --draft-tokens auto
```

It needs an Infernix build whose `--help` lists `--draft-model`; builds from 2026-10-31 also find it
in the model's folder by themselves when no `--spec` is given. See the drafter's card for details.

## What is bit-exact and what is converted

Converted with Infernix's recipe `qwen3_8_flash_next_fp4_local` (components text, vision and MTP,
plus a proposal head and `--screen-heads`). `python -m tools.flash_next.verify_artifact` compared the
artifact with the checkpoint: 24,576 experts, 1,616 tensors and 320,001,536 n-gram rows with no mismatch
and no tensor rounded.

- **Routed experts:** NVIDIA's NVFP4 codes, block scales (the checkpoint stores them in a lossless
  compressed encoding, which the converter restores), FP32 multipliers and activation scales. By
  default they run with BF16 activations, as NVIDIA serves the checkpoint;
  `--expert-a4-activations` runs them with 4-bit activations at NVIDIA's calibrated scales, which
  changes the output. Only this artifact offers the choice.
- **GDN, attention (indexer included) and shared-expert projections:** NVIDIA's MXFP8 words, run
  with BF16 activations; the GDN a/b projections and the vision attention are their exact BF16
  values; the trained FP32 norms stay FP32.
- **Vision MLPs and merger:** NVIDIA's NVFP4 codes, block scales and FP32 multipliers, run with BF16
  activations and exact sums (the experts' default arithmetic).
- **N-gram table:** every NVFP4 row, byte for byte.
- **Converted:** only the MTP drafter (1,556 tensors, re-quantized as for the other imports).
- **Added:** the MTP drafter's proposal head (`--lm-head-draft`) and 2-bit copies of the LM head and
  the proposal head (273 MB, the artifact's last objects) for Infernix's experimental screened heads,
  which score every row from the copy and compute only the best ones exactly; nothing else reads them.

## Run

```text
infernix-serve Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-00001-of-00003.infernix \
  --ngram-volume Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix.ngram --kv-dtype int8 \
  --max-context 262144 --max-concurrency 2 \
  --spec dflash2 --draft-model Qwen3.8-Flash-Next-DFlash2-Infernix.infernix --draft-tokens auto --lm-head-draft \
  --vram-past-budget
```

`--vram-past-budget` (Windows) also gives the expert cache the ~0.6 GiB of VRAM the per-process
budget withholds; leave it out when another program needs that memory. Infernix builds from
2026-10-31 speculate even without `--spec` (`--spec auto`): with DFlash2 when its drafter is the only
one in the model's folder, else with MTP.

The DFlash2 drafter is
[Qwen3.8-Flash-Next-DFlash2-Infernix](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-DFlash2-Infernix);
`--lm-head-draft` decodes 3.0 % faster than drafting with this model's BF16 text head. `infernix`
takes the same arguments. See the
[Qwen3.8-Flash-Next guide](https://github.com/Wallawalla47/Infernix/blob/main/docs/qwen3_8-flash-next.md#nvidia-fp4-local-checkpoint)
for the options, KV formats and requirements.

## Dynamic LoRA

For conditional ablation we recommend [Infernix Dynamic LoRA](https://github.com/Wallawalla47/Infernix/blob/d01979a7e143792b63ed996825db8ad0be472927/docs/lora.md#dynamic-lora). In chat, the base model runs until the [gate](https://huggingface.co/wallawalla47/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix/resolve/main/ablation/gate-v1/gate.safetensors) predicts a refusal. Infernix then replays the prompt with the adapter before generating a reply. Raw token prompts stay on the base model.

I suggest [loraforge/qwen3.8-flash-next-orcarouter-r1](https://huggingface.co/loraforge/qwen3.8-flash-next-orcarouter-r1) (rank 1, 303 MiB). I compared it on the [QAD Dense8 artifact](https://huggingface.co/wallawalla47/Qwen3.8-Flash-Next-NVIDIA-NVFP4-QAD-Dense8-Infernix) with four strengths of another public adapter, and it changed the model's ordinary answers least: with the gate, 3 of 131 harmful requests were still refused (127 without it) and 6 of 60 harmless ones (21 without it), all where the gate did not fire. The adapter is someone else's work: read its page and its licence. It changes the routed experts, which needs a Windows release after `windows-2026.12.21` or a current build of `main`. I have not tested it on this conversion.

**Launcher** - Open **Dynamic LoRA**, choose the model configuration and select or download the adapter. Save the gate in a model folder, click **Rescan**, select the gate, save and reload from **Models**.

**CLI or server** - Use an Infernix build listing `--dynamic-lora` in its help. Download the files in a separate directory for this model.

```sh
hf download wallawalla47/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix ablation/gate-v1/gate.safetensors --local-dir .
hf download loraforge/qwen3.8-flash-next-orcarouter-r1 adapter_config.json adapter_model.safetensors --local-dir adapters/qwen3.8-flash-next-orcarouter-r1
```

From that directory, add these options to the ordinary Infernix command. Leave `--ablate`, `--dynamic-ablation`, `--lora`, `--loop-adapter` and `--lossless` unset.

```text
--dynamic-lora adapters/qwen3.8-flash-next-orcarouter-r1 --ablation-gate ablation/gate-v1/gate.safetensors
```

## Quality and speed (RTX 5090, 2026-10-20)

On the 1M-token perplexity corpus (quick, 4K context, BF16 KV, exact route) the model scores 3.4865
with its default 16-bit expert activations and 3.5024 with `--expert-a4-activations`, against 3.4854
for the official FP8 conversion and 3.5114 for NVIDIA's NVFP4 Dense8.

| Measure (INT8 KV, one request) | 16-bit expert activations | `--expert-a4-activations` |
|---|---:|---:|
| Prefill, 8K prompt | 3,352 tok/s | |
| Prefill, 32K prompt | 11,299 tok/s | 11,985 tok/s |
| Decode, plain | 110 tok/s | 135 tok/s |
| Decode, MTP | 150-162 tok/s | 216 tok/s |

Decode with the DFlash2 drafter (`--draft-tokens auto --lm-head-draft`, 2026-10-25, one request, INT8
KV, 384-token continuations of 1,280-token slices of code and docs): 220 tok/s on code (greedy), 147
tok/s on docs (sampled at temperature 1). The 2026-10-24 version changes only the vision MLPs and adds
the head screens: its text path gives the previous version's logits bit for bit, and it scores the
same 3.4865.

## Looping

`loop-adapter/` holds a copy of the
[Looped Qwen3.8-Flash-Next](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-Flash-Next) recurrent-depth loop
adapter: Jason Titus's merged release (`ckpt_final`, MIT), which continues alesha-pro's
[Looped-Qwen3.8-Flash-Next](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next) RLVR adapter (MIT). With
it, Infernix runs layers 16-31 (the core) `T` times for every token, each pass with its own KV or Gated DeltaNet
state. The first pass is the base model's; each later pass enters through a trained workspace entry and cross-pass
mixers, and both the core's later passes and the coda (layers 32-39) add rank-16 updates to their projections,
routers and shared experts. The base weights are unchanged, and `--loop-passes 1` is the base model exactly. The
adapter's authors report gains on AIME 2025 and GPQA Diamond with fewer thinking tokens at `T = 2`; see their card
for those results and their method.

It needs an Infernix build from `main` at commit `ec6403088` (2026-12-06) or later; no release has it yet.

```text
hf download Wallawalla47/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix --include "loop-adapter/*" --local-dir <nvme dir>
infernix-serve <nvme dir>\Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix-00001-of-00003.infernix --ngram-volume <nvme dir>\Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix.ngram ^
  --loop-adapter <nvme dir>\loop-adapter --loop-passes 2
```

`--loop-passes N` is the depth (default 2, the adapter's own; 1 to 8). `infernix` (CLI) and `infernix-perplexity`
take the same options. Each pass adds the core's 16 layers to a token's 48, and the adapted layers run their
projections unfused, so decode and prompts run slower: on the RTX 5090 the NVFP4 Dense8 artifact with `--spec auto`
(DFlash2) decoded at about 0.61 times the base at `T = 2` (119-141 against 218-231 tok/s) and scored prompts at about
half its rate. On reference text the loop raises the perplexity: on the first 40 KB of WikiText (4,096-token windows, stride 2,048, INT8 KV, `--reproducible`), this artifact's mean NLL went from 0.640639 without the adapter to 0.721187 at `T = 2` (+0.0805 nats a token). NInfer measured the same rise (+0.085 nats on
its UD-IQ2_XS artifact); the adapter's claimed gain is in reasoning, which these checks do not measure. `--loop-passes
1` gave the base model's numbers to the last digit (checked on IQ3_S), and `--reproducible` answers stay the same alone and beside other
requests (checked on Dense8). Drafting (DFlash2) and the expert RAM and SSD tiers work with the adapter (the SSD tier checked by perplexity on FP8);
`--loop-prompt-split` does not (the adapter's low-rank updates refuse it). On the NVIDIA NVFP4 QAD artifacts, which store
the shared expert in the expert bank, the passes the adapter updates run that shared expert as separate projections of
the same stored weights with 16-bit activations (44 MiB more VRAM; the base passes keep its 4-bit activations); that
needs a build from `main` at `9ba9761b9` (2026-12-07) or later. `--ablate` with the loop needs that build too.

The checks, the refusals and the mathematics are in the
[Looped Qwen guide](https://github.com/Wallawalla47/Infernix/blob/main/docs/looped-qwen.md#looped-qwen38-flash-next).

Attribution: the adapter is the work of Jason Titus ([sliderforthewin](https://huggingface.co/sliderforthewin)),
building on alesha-pro's ([alesha-pro](https://huggingface.co/alesha-pro)) adapter; MIT license (Copyright (c) 2026
Jason Titus), copied unmodified from `sliderforthewin/Looped-Qwen3.8-Flash-Next` at revision `a54edcdd`;
`loop-adapter/LICENSE` is its license file. Infernix's implementation is independent of the adapter's authors and not
endorsed by them.

## License

Use of this model is governed by the
[NVIDIA Open Model Agreement](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-agreement/);
the Qwen3.8-Flash-Next base model is governed by the Qwen Community License 1.0 (`LICENSE`). The
Infernix engine has its own license in its repository.
