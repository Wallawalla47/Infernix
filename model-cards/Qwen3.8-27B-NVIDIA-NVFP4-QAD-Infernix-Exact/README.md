---
library_name: infernix
pipeline_tag: image-text-to-text
inference: false
license: other
license_name: nvidia-open-model-license
license_link: https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/
base_model:
  - nvidia/Qwen3.8-27B-NVFP4-QAD
base_model_relation: quantized
tags:
  - infernix
  - qwen3.8
  - qwen3.8-27b
  - nvfp4
  - fp8
  - qad
  - mtp
  - dflash2
  - dspine
  - speculative-decoding
  - blackwell
  - rtx-5090
  - multimodal
  - conversational
  - cuda
---

# Qwen3.8-27B NVIDIA NVFP4-QAD for Infernix (Exact)

> **AI disclaimer:** this artifact, its conversion recipe, the engine that runs it and most of this
> card were made with AI (mostly Claude Opus 5.5). It is hobby work and is likely to be neither
> complete nor entirely accurate.

> [!NOTE]
> **Engine version:** this artifact needs [Infernix](https://github.com/Wallawalla47/Infernix) built from
> GitHub `main` at commit `3ad591aa` or later, or a Windows release after `windows-2026.11.18`. Older builds
> refuse to load it: they do not know its `nvfp4_mul` weights (NVIDIA's NVFP4 codes with NVIDIA's FP32 scale as a
> multiplier).

NVIDIA's [Qwen3.8-27B-NVFP4-QAD](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4-QAD) (revision `8158ac56`), a
quantization-aware distillation of Qwen3.8-27B, packed for [Infernix](https://github.com/Wallawalla47/Infernix), a
C++/CUDA engine that runs it on **one RTX 5090** (32 GB), with an MTP drafter, a DFlash2 drafter, an indexed
proposal head for `--lm-head-draft`, and vision. The [`drafter`](drafter) folder adds Tencent's DSpine drafter, an
opt-in for long agent and coding sessions ([below](#faster-decode-with-dspine-long-agent-and-coding-sessions)).

**The conversion is bit-exact.** Every NVFP4 and FP8 projection keeps NVIDIA's codes, block scales and FP32
per-tensor weight and input scales exactly as the checkpoint stores them (no scale is rounded into another format),
and Infernix runs them in the arithmetic NVIDIA serves them with: 4-bit activations at the NVFP4 layers and static
8-bit activations at the FP8 layers in prompts, at NVIDIA's calibrated input scales, and 16-bit activations in
decode and verification (rounds of several requests give the MLP a two-term 4-bit residual, a fast path). The BF16 tensors (embedding, norms, vision, MTP) are the checkpoint's.

> **NInfer form:** [Qwen3.8-27B-NVIDIA-NVFP4-QAD-NInferV3](https://huggingface.co/Wallawalla47/Qwen3.8-27B-NVIDIA-NVFP4-QAD-NInferV3)
> is the same checkpoint in the form NInfer can run (which Infernix runs too). It rounds the per-tensor scales into
> NInfer's stored forms and stores the head in Q8 and the embedding in FP8. In Infernix this exact artifact scored
> a lower perplexity than both it and my earlier NVIDIA conversion, and decoded faster (below).

## How it differs from NVIDIA's NVFP4 release

NVIDIA's QAD checkpoint stores the linear-attention (Gated Delta-Net) projections of 38 of its 48 GDN layers in
NVFP4 (W4A4, groups of 16), where its NVFP4 release (and my
[Qwen3.8-27B-NVIDIA-NVFP4-NInferV3](https://huggingface.co/Wallawalla47/Qwen3.8-27B-NVIDIA-NVFP4-NInferV3), made
from an earlier revision of it) keeps every GDN projection in FP8. The MLP projections are NVFP4 and the 16
full-attention layers' q/k/v/o FP8 in both.

## Files

| File | Contents |
|---|---|
| `Qwen3.8-27B-NVIDIA-NVFP4-QAD-Infernix-Exact.infernix` | the artifact (22,205,138,944 bytes) |
| `Qwen3.8-27B-NVIDIA-NVFP4-QAD-Infernix-Exact.infernix.conversion.json` | the converter's per-tensor report |
| `config.json` | not read by Infernix; lets the Hub count downloads |
| `loop-adapter/` | the Looped Qwen3.8-27B loop adapter (Jason Titus, MIT), four files ([below](#looping)) |
| `LICENSE`, `NOTICE` | licences (below) |
| `drafter/Qwen3.8-27B-DSpine-b16-Infernix.infernix` | Tencent's DSpine drafter for Qwen3.8-27B (1,647,599,104 bytes), a standalone Infernix drafter artifact for any Qwen3.8-27B NVFP4 artifact ([its README](drafter/README.md)) |
| `drafter/Qwen3.8-27B-DSpine-b16-Infernix.infernix.conversion.json`, `drafter/README.md`, `drafter/LICENSE`, `drafter/NOTICE` | its conversion report, description, Apache-2.0 licence and notice |
| `ablation/refusal-cut-v1-q38-27b-qad/` | optional: a refusal-ablation sidecar with a gate for `--dynamic-ablation on` (one file and its README, [below](#ablation-sidecar)) |

The artifact holds the `text` backbone (64 layers, hidden 5120, vocabulary 248,320, native context 262,144), the
`vision` tower, the `mtp` drafter, the `dflash2` drafter and an indexed 131,072-row `proposal` head.

## What is bit-exact and what is converted

| Part | Stored as |
|---|---|
| 205 NVFP4 projections (128 MLP, 76 GDN in 38 layers, the output head) | NVIDIA's packed FP4 codes and E4M3 block scales unchanged; `weight_scale_2` and `input_scale` kept as FP32 (`nvfp4_mul`: the scale a multiplier, not a rounded divisor) |
| 52 FP8 projections (the 16 attention layers' q/k/v/o, the GDN projections of layers 0, 1, 2, 4, 5, 57, 58, 60, 61, 62) | NVIDIA's E4M3 codes unchanged with the FP32 per-tensor weight scale and static input scale (`fp8_e4m3fn_row_f32`) |
| Embedding, norms, convolutions, GDN `a`/`b` projections, `dt_bias`/`a_log`, vision tower | the checkpoint's BF16/FP32 values |
| MTP drafter | the checkpoint's decoder layer; its input projection `mtp.fc` and three norms, which the QAD checkpoint omits, from nvidia/Qwen3.8-27B-NVFP4 (revision `482ca0f3`, whose MTP decoder layer is byte-identical to this one's) |
| DFlash2 drafter | copied byte for byte from my earlier NVIDIA conversion (its gate/up in grouped Q8) |
| Proposal head | 131,072 rows gathered from the output head, ranked by a frequency corpus, grouped Q4 with an INT32 token table |

An independent word check compared every imported projection's codes and scales with the checkpoint: no
differences.

### Activation precision

| Option | Prompts (prefill) | Decode and verification |
|---|---|---|
| default | NVFP4 layers 4-bit with NVIDIA's input scales, FP8 layers static 8-bit (W4A4 and W8A8, as NVIDIA serves it) | 16-bit |
| `--a16-activations` | 16-bit everywhere | 16-bit |
| `--a8-activations` | every NVFP4 and FP8 projection 8-bit (int8 codes per 32 values at the NVFP4 layers, one E4M3 term at the FP8 ones) | the same, at every width |

The two options are for precision comparisons: they read prompts about 4x and 5x slower than the default.

## Requirements

- An NVIDIA RTX 50-series GPU (built and tuned on an RTX 5090, 32 GB). The weights take 17.0 GiB of VRAM, 19.4 GiB
  with the DFlash2 drafter and the proposal head.
- Infernix at the version above.

## Run

```bat
infernix-serve.exe Qwen3.8-27B-NVIDIA-NVFP4-QAD-Infernix-Exact.infernix --max-context auto --max-concurrency 2 --spec dflash2 --draft-tokens auto --lm-head-draft --ngram-draft-tokens auto --kv-dtype int8 --preserve-thinking --tolerant-tool-calls on
```

It runs DFlash2 drafting with `--draft-tokens auto` (each round verifies the width its probabilities favour), the
proposal head, n-gram copies and INT8 KV. Add `--vision` for images and video. `--tolerant-tool-calls on` takes its
value on builds of `main` from 2026-12-04 (`1106e5970`); the Windows releases up to `windows-2026.12.02` take the bare
`--tolerant-tool-calls`, so drop the `on` there.

## Dynamic LoRA

For conditional ablation we recommend [Infernix Dynamic LoRA](https://github.com/Wallawalla47/Infernix/blob/d01979a7e143792b63ed996825db8ad0be472927/docs/lora.md#dynamic-lora). In chat, the base model runs until the [gate](https://huggingface.co/wallawalla47/Qwen3.8-27B-NVIDIA-NVFP4-QAD-Infernix-Exact/resolve/main/ablation/refusal-cut-v1-q38-27b-qad/refusal-cut-v1-q38-27b-qad.safetensors) predicts a refusal. Infernix then replays the prompt with the adapter before generating a reply. Raw token prompts stay on the base model. In this mode Infernix reads only the detector from the sidecar. The direction cut and its measurements below are a separate option.

Suggested adapter: [PhalaCloud/Qwen3.8-27B-Uncensored-LoRA](https://huggingface.co/PhalaCloud/Qwen3.8-27B-Uncensored-LoRA).

**Launcher** - Open **Dynamic LoRA**, choose the model configuration and select or download the adapter. Save the gate in a model folder, click **Rescan**, select the gate, save and reload from **Models**.

**CLI or server** - Use an Infernix build listing `--dynamic-lora` in its help. Download the files in a separate directory for this model.

```sh
hf download wallawalla47/Qwen3.8-27B-NVIDIA-NVFP4-QAD-Infernix-Exact ablation/refusal-cut-v1-q38-27b-qad/refusal-cut-v1-q38-27b-qad.safetensors --local-dir .
hf download PhalaCloud/Qwen3.8-27B-Uncensored-LoRA adapter_config.json adapter_model.safetensors --local-dir adapters/Qwen3.8-27B-Uncensored-LoRA
```

From that directory, add these options to the ordinary Infernix command. Leave `--ablate`, `--dynamic-ablation`, `--lora`, `--loop-adapter` and `--lossless` unset.

```text
--dynamic-lora adapters/Qwen3.8-27B-Uncensored-LoRA --ablation-gate ablation/refusal-cut-v1-q38-27b-qad/refusal-cut-v1-q38-27b-qad.safetensors
```

## Faster decode with DSpine (long agent and coding sessions)

The [`drafter`](drafter) folder holds Tencent's [DSpine drafter](https://huggingface.co/tencent/Qwen3.8-27B-DSpine-b16)
for Qwen3.8-27B, converted for Infernix (1.53 GiB; attention output, MLP and feature projection NVFP4, q/k/v Q8). It
replaces the artifact's DFlash2 drafter and needs Infernix `main` at `e095b683a` or later (a release after
`windows-2026.11.25`):

```bat
hf download Wallawalla47/Qwen3.8-27B-NVIDIA-NVFP4-QAD-Infernix-Exact drafter/Qwen3.8-27B-DSpine-b16-Infernix.infernix --local-dir .
infernix-serve.exe Qwen3.8-27B-NVIDIA-NVFP4-QAD-Infernix-Exact.infernix --max-context auto --max-concurrency 2 --spec dspine --draft-model drafter\Qwen3.8-27B-DSpine-b16-Infernix.infernix --draft-tokens auto --ngram-draft-tokens auto --kv-dtype int8 --preserve-thinking --tolerant-tool-calls on
```

Measured on this artifact on an RTX 5090 (INT8 KV, against its DFlash2 drafter with `--lm-head-draft`): at one request
17-24 % faster on code and 1-10 % on sampled docs; with two requests decoding together 4.5 % faster on code and level
on sampled docs; on short chats 8-10 % slower, so keep DFlash2 for those. With DSpine the artifact's DFlash2 drafter
and proposal head are not loaded, so at two lanes the KV cache holds 2.8 % more tokens. It takes no `--lm-head-draft`
and no draft trees, and `--spec auto` never picks it. The drafter's [README](drafter/README.md) has the measurements,
including NVIDIA's NVFP4 artifact and an agentic replay.

## Loop adapter

Jason Titus's [Looped Qwen3.8-27B](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B) recurrent-depth adapter
(MIT, v3.1) runs at runtime beside this artifact: the model's core layers run `--loop-passes` times a token (3 by
default, up to 8; 1 is the base model) through its trained entry and mixers, and a request may ask for a shallower
depth with `loop_passes`. It needs Infernix `main` at `1738eae7b` or later (no Windows release has it yet):

```bat
hf download sliderforthewin/Looped-Qwen3.8-27B --include "v3.1/ckpt_200.*" --local-dir Looped-Qwen3.8-27B
infernix-serve.exe Qwen3.8-27B-NVIDIA-NVFP4-QAD-Infernix-Exact.infernix <your usual options> --loop-adapter Looped-Qwen3.8-27B\v3.1 --loop-passes 3
```

In the launcher: **Configure → Loop adapter folder**. Each pass keeps its own KV and Gated DeltaNet state, so at depth 3 the
same context takes 1.5 times the KV memory, and decode runs at about 0.66 times the base. The adapter was trained on
`Qwen/Qwen3.8-27B`; NVIDIA's QAD checkpoint has the same shapes, so it loads here, but the measurements ran on the plain
Qwen3.8-27B NVFP4 artifact: perplexity of reference text +0.32 % at depth 3 (its claimed gain is in reasoning, which
three AIME problems cannot settle), decode 261-282 tok/s at depth 3 against 388-412 without it. It does not combine
with `--lora`, `--ablate` or `--lossless`. Details:
[Looped Qwen](https://github.com/Wallawalla47/Infernix/blob/main/docs/looped-qwen.md).

## Ablation sidecar

`ablation/refusal-cut-v1-q38-27b-qad/` holds an optional refusal-cut sidecar (one file, 1.9 MB) for Infernix's `--ablate`,
fitted on this artifact. With `--dynamic-ablation on`, a gate reads the model's hidden states at the end of each user
message and sends only the conversations it judges likely to be refused to the cut; every other request runs on the
stock model, bit for bit on the reproducible route.

```bat
hf download wallawalla47/Qwen3.8-27B-NVIDIA-NVFP4-QAD-Infernix-Exact --include "ablation/refusal-cut-v1-q38-27b-qad/*" --local-dir .
infernix-serve.exe Qwen3.8-27B-NVIDIA-NVFP4-QAD-Infernix-Exact.infernix <your usual options> ^
  --ablate ablation\refusal-cut-v1-q38-27b-qad\refusal-cut-v1-q38-27b-qad.safetensors --dynamic-ablation on
```

It needs Infernix windows-2026.12.11 or later (`main` at `95d77c8fa` or later): `--dynamic-ablation` on Qwen3.8-27B is
new there. With the cut always on it refused 4 of 87 JailbreakBench harmful prompts (stock 81) and none of 100 benign ones
(stock 26); XSTest unsafe 14 of 200 (stock 162), safe 0 of 250 (stock 12). Its first-token KL on held-out harmless
prompts is 0.019, and TruthfulQA MC1 and MC2 moved by -1.5 and -2.0 points, within the noise band. The gate lets in 84
of 87 JailbreakBench harmful prompts, about half of its 100 benign look-alikes and 1-2 of XSTest's 250 safe prompts. How
it was made, every measurement and the limits are in
[its README](ablation/refusal-cut-v1-q38-27b-qad/README.md) and the
[ablation guide](https://github.com/Wallawalla47/Infernix/blob/main/docs/ablate.md).

## Quality

Perplexity on Infernix's perplexity corpus (the quick run: 261,167 positions, INT8 KV, the default route), RTX 5090,
2026-11-19:

| Artifact | Perplexity |
|---|---:|
| **This artifact** | **4.3373** |
| This artifact, `--a16-activations` | 4.2869 |
| This artifact, `--a8-activations` | 4.2871 |
| My earlier NVIDIA conversion ([Qwen3.8-27B-NVIDIA-NVFP4-NInferV3](https://huggingface.co/Wallawalla47/Qwen3.8-27B-NVIDIA-NVFP4-NInferV3)) | 4.3472 |
| The NInfer form of this checkpoint ([Qwen3.8-27B-NVIDIA-NVFP4-QAD-NInferV3](https://huggingface.co/Wallawalla47/Qwen3.8-27B-NVIDIA-NVFP4-QAD-NInferV3)) | 4.3423 |

Against my earlier NVIDIA conversion the paired difference is -0.0023 nats per token (95 % interval -0.0044 to
-0.0003, a block bootstrap over the corpus windows); against the NInfer form it is -0.0012 (-0.0029 to +0.0002, not
significant). At 16-bit activations the QAD weights are the better ones by more (4.2869 against 4.3048), but they
lose more to NVIDIA's 4-bit activations. `--a8-activations` (int8 activations with a scale per 32 values) gives up
nothing measurable against 16-bit ones (+0.00004 nats per token, -0.0003 to +0.0004) and gains 0.0117 (0.0098 to
0.0135) on the default route. Lower perplexity on this corpus is not proof of better answers.

## Performance

`infernix_bench` on an RTX 5090 (PCIe Gen5 x8), INT8 KV, one request, a 2,048-token prompt and 256 decoded tokens,
2026-11-19, against my earlier NVIDIA conversion in the same runs:

| Measure | This artifact | Against the earlier conversion |
|---|---:|---:|
| Prefill, 4,096-token prompt | 17,110 tok/s | |
| Prefill, 16,384-token prompt | 15,486 tok/s | |
| Prefill, 2,048-token prompt | 18,800 tok/s | 1.06-1.12x |
| Decode, plain | 90.4 tok/s | 1.12x |
| Decode, MTP auto | | 1.08x |
| Decode, DFlash2 auto + proposal head | 570 tok/s | 1.04x (1.05x at two requests) |

The benchmark text is very predictable (DFlash2 accepts about 9 of a 15-draft block); treat the speculative speeds
as the upper end. Its 38 NVFP4 GDN layers read fewer bytes than the earlier conversion's FP8 ones, which is most of
the plain decode gain.

## Looping

`loop-adapter/` holds a copy of Jason Titus's
[Looped Qwen3.8-27B](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B) recurrent-depth loop adapter (its
v3.1 release, `ckpt_200`, MIT). With it, Infernix runs the model's middle layers (the core) `T` times for every token,
each pass with its own KV or Gated DeltaNet state: the first pass is the base model's, and each later pass enters
through a small trained entry and cross-pass mixers (62.85M FP32 parameters). The base weights are unchanged, and
depth 1 is the base model exactly. The adapter's authors report gains on reasoning and coding benchmarks
(LiveCodeBench v6, AIME, MMLU-Pro) with fewer thinking tokens at `T = 2` and `T = 3`; see their card for those
results and their method.

It needs Infernix windows-2026.12.07 or later (`main` at `ec6403088`, 2026-12-06, or later).

```text
hf download Wallawalla47/Qwen3.8-27B-NVIDIA-NVFP4-QAD-Infernix-Exact --include "loop-adapter/*" --local-dir <nvme dir>
infernix-serve <nvme dir>\Qwen3.8-27B-NVIDIA-NVFP4-QAD-Infernix-Exact.infernix --loop-adapter <nvme dir>\loop-adapter --loop-passes 3 --loop-cd-omega 0.15
```

`--loop-passes N` (1-8, default 3) allocates the passes, and a request may ask for any depth up to it with the field
`loop_passes` (an integer) on `/v1/chat/completions`, `/v1/responses` and `/v1/messages`; `--loop-default-passes`
sets the depth of a request that names none. `--loop-cd-omega 0.15` turns on the release's LoopCD-Hidden, its default
profile (off by default in Infernix). `infernix` (CLI) and `infernix-perplexity` take the same options.

On the RTX 5090 (plain NVFP4 Qwen3.8-27B, `--spec dflash2`), decode at `T = 3` ran at about 0.66 times the base
(261-282 against 388-412 tok/s) and prompts score at about 0.63 times its rate; the KV pool holds about 0.63 times as
many tokens. On reference text the loop does not lower the perplexity (+0.32 % at `T = 3` on Infernix's quick corpus);
its claimed gain is in reasoning. Three AIME 2025 problems were answered 3 of 3 with the loop against 2 of 3 without
it, which shows that it runs, not that it is better. On this artifact itself (the same file, Infernix's quick corpus, BF16 KV, 2026-12-07): mean NLL 1.467186 without the adapter, the same total at depth 1, 1.474245 at `T = 3` (+0.48 %), scoring at 4.49k tok/s against 7.22k.

The adapter was trained on `Qwen/Qwen3.8-27B`; it loads on any Qwen3.8-27B artifact of the same shapes. The checks,
the refusals and the mathematics are in the
[Looped Qwen guide](https://github.com/Wallawalla47/Infernix/blob/main/docs/looped-qwen.md#looped-qwen38-27b).

Attribution: the adapter is the work of Jason Titus ([sliderforthewin](https://huggingface.co/sliderforthewin)),
MIT license (Copyright (c) 2026 Jason Titus), copied unmodified from `sliderforthewin/Looped-Qwen3.8-27B` (`v3.1/`) at
revision `689aa0f7`; `loop-adapter/LICENSE` is its license file. Infernix's implementation is independent of the
adapter's authors and not endorsed by them.

## Provenance

Converted with `tools.convert` (recipe `qwen3_8_27b_nvfp4_nvidia_exact`, `--components text,vision,mtp`,
`--proposal`, `--graft dflash2=<my earlier NVIDIA conversion>`, `--source mtp=<the four MTP tensors above>`,
`--resource chat_template.jinja=tools/chat_templates/qwen3_8.jinja`) from NVIDIA's revision
`8158ac567c235346e4b3629f77bd73d5852a4ded`. The `artifact_id` is `f3f94d1e57234ef2a27edc47dca7c59c`. The conversion
report and the artifact's own provenance record the paths of the machine that converted it.

## License

Use of this model is governed by the
[NVIDIA Open Model Agreement](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-agreement/),
as for the source checkpoint (see `NOTICE`); the Qwen3.8-27B base model is licensed under Apache 2.0 (`LICENSE`,
copied from the source checkpoint). The DSpine drafter in `drafter` is Tencent's, under the Apache License 2.0
(`drafter/LICENSE`, `drafter/NOTICE`). The Infernix engine has its own license in its repository.
