---
library_name: infernix
pipeline_tag: text-generation
inference: false
license: apache-2.0
base_model:
  - tencent/Qwen4-35B-A3B-DSpine2-b8
base_model_relation: quantized
tags:
  - infernix
  - qwen4
  - qwen4_moe
  - dspine
  - dspine2
  - nvfp4
  - speculative-decoding
  - draft-model
  - blackwell
  - rtx-5090
  - cuda
---

# Qwen4-35B-A3B DSpine2 drafter (NVFP4) for Infernix

> **AI disclaimer:** this artifact, its conversion recipe, the engine that runs it and most of this
> card were made with AI (mostly Claude Opus 5.5). It is hobby work and is likely to be neither
> complete nor entirely accurate.

Tencent's [DSpine2 drafter for Qwen4-35B-A3B](https://huggingface.co/tencent/Qwen4-35B-A3B-DSpine2-b8), quantized
to NVFP4 and packed for [Infernix](https://github.com/Wallawalla47/Infernix), a C++/CUDA engine that runs
Qwen4-35B-A3B on **one RTX 5090**. It is not a model by itself: Infernix loads it beside a Qwen4-35B-A3B artifact
(`--draft-model`), and in each decoding round it proposes up to seven tokens, which the full model then verifies, so
every token is still the full model's choice. On the default route the text can part from undrafted text where two words
score almost the same; `--reproducible` keeps a request's output the same whatever runs beside it.

> **This drafter is optional.** Every Qwen4-35B-A3B artifact for Infernix already bundles RadixArk's DFlash2 drafter,
> which stays the default. DSpine2 is for **long agent contexts, mostly one request at a time**: there it decoded 9 %
> faster than DFlash2. On short prompts it is 6-23 % slower ([Performance](#performance)). Infernix uses it only when
> you name it.

One copy serves every Qwen4-35B-A3B artifact for Infernix:
[NVIDIA NVFP4 Dense8](https://huggingface.co/Wallawalla47/Qwen4-35B-A3B-NVIDIA-NVFP4-Dense8-Infernix) (recommended),
[NVIDIA NVFP4](https://huggingface.co/Wallawalla47/Qwen4-35B-A3B-NVIDIA-NVFP4-Infernix),
[NVFP4 Dense8](https://huggingface.co/Wallawalla47/Qwen4-35B-A3B-NVFP4-Dense8-Infernix),
[NVFP4](https://huggingface.co/Wallawalla47/Qwen4-35B-A3B-NVFP4-Infernix),
[FP8](https://huggingface.co/Wallawalla47/Qwen4-35B-A3B-FP8-Infernix) and
[Swift FP8](https://huggingface.co/Wallawalla47/Swift-Qwen4-35B-A3B-FP8-Infernix).
It reads the main artifact's token embedding and output head, so this file holds only the drafter's own layers.

## Files

| File | Bytes | What it is |
|---|---:|---|
| `Qwen4-35B-A3B-DSpine2-NVFP4-Infernix.infernix` | 388,878,852 | the drafter (an Infernix companion artifact) |
| `Qwen4-35B-A3B-DSpine2-NVFP4-Infernix.infernix.conversion.json` | 78,392 | conversion report: methods and formats per object |
| `config.json` | | metadata only, so the Hub counts downloads; Infernix does not read it |
| `LICENSE`, `NOTICE` | | Tencent's licence file (Apache License 2.0); attribution and changes |

## Get Infernix

Infernix is on GitHub: [Wallawalla47/Infernix](https://github.com/Wallawalla47/Infernix). **DSpine2 needs a build from
`main` of 20 December 2026 or later.** The release `windows-2026.12.15` is older and refuses this file; the first
[release](https://github.com/Wallawalla47/Infernix/releases) after it will run it. Until then, build the source as its
README describes.

You also need a Qwen4-35B-A3B artifact and its n-gram volume; the model cards linked above list them.

## Use

### In the launcher

1. On **Discover**, download **Qwen4-35B-A3B DSpine2 drafter**, or tick it when you download a Qwen4-35B-A3B model.
2. On **Models**, open the model's **Configure** page and choose the file under **Speculative decoding → DSpine2
   drafter**.
3. Save and load. Choosing **None** returns to the bundled DFlash2 drafter.

### On the command line

```text
hf download Wallawalla47/Qwen4-35B-A3B-DSpine2-NVFP4-Infernix Qwen4-35B-A3B-DSpine2-NVFP4-Infernix.infernix --local-dir <dir>
```

```bat
infernix-serve.exe Qwen4-35B-A3B-NVIDIA-NVFP4-Dense8-Infernix.infernix --ngram-volume <nvme dir>\Qwen4-35B-A3B-NVFP4-Infernix.ngram ^
  --max-context auto --kv-dtype int8 --spec auto --draft-tokens auto ^
  --draft-model <dir>\Qwen4-35B-A3B-DSpine2-NVFP4-Infernix.infernix
```

- `--draft-model FILE` is what turns it on: `--spec auto` (the default) then drafts with DSpine2, as `--spec dspine`
  does. Without `--draft-model` Infernix keeps the bundled DFlash2 drafter, even when this file lies beside the model.
- `--draft-tokens auto` (recommended) chooses each round's draft length from the drafter's own probabilities,
  calibrated per request. `--draft-tokens N` (1-7) verifies N every round; a fixed 7 was slower.
- Leave out `--lm-head-draft`, which the recommended DFlash2 command has. With DSpine2 it was 1-3 % faster on short
  prompts but 1-8 % slower after long ones, which are what this drafter is for.
- `--max-concurrency N` works from 1 to 8. With `--draft-tokens auto` on the NVFP4 artifacts (experts in VRAM), rounds of one to three
  requests draft, and rounds of four or more decode without drafts, which was faster.
- The `vq2` and `k4v2` KV formats are refused; every other KV format works.

It takes about 1 GB of VRAM (its weights, and tables it derives from the model's head and embedding). DFlash2 is not
loaded beside it, so on the NVFP4 artifacts the KV cache is about 3.5 % smaller than with DFlash2.

## Dynamic LoRA

This is a drafter. Configure [Dynamic LoRA](https://github.com/Wallawalla47/Infernix/blob/d01979a7e143792b63ed996825db8ad0be472927/docs/lora.md#dynamic-lora) on the target model using its gate and adapter. The drafter needs neither file.

## Quantization

Converted from Tencent's checkpoint (revision `52c91fbb36fb9e9e6de6300869b931fd9b18c97e`) with Infernix's recipe
`qwen4_35b_a3b_dspine2_nvfp4`:

| Tensors | Format |
|---|---|
| The 46 large projections (attention queries, MLP, Gated DeltaNet inputs, context and tail): 88 % of the values | NVFP4: 4-bit, scales chosen for the least squared error, run with 16-bit activations |
| 58 smaller projections | `q8_g32_fp16`: 8-bit codes, one FP16 scale per 32 weights |
| Norms, convolution kernels, scales, biases and token tables | not quantized |

I compared this format with two larger ones (the NVFP4 Dense8 artifact, INT8 KV, 2026-12-18, an earlier build of the
drafter's code; one run each, tok/s):

| Format | Size | One request, greedy | One request, sampled |
|---|---:|---:|---:|
| **NVFP4 (this file)** | 389 MB | 628 | 653 |
| NVFP4 in the MLP only, the rest 8-bit | 570 MB | 638 | 647 |
| 8-bit | 664 MB | 622 | 583 |

The three are level when greedy, and NVFP4 leaves the most VRAM for the KV cache. Unquantized weights would be 1.25 GB;
in an offline check their acceptance was within 1 % of NVFP4's. I did not try formats smaller than NVFP4.

## Performance

RTX 5090, Infernix, the [NVFP4 Dense8](https://huggingface.co/Wallawalla47/Qwen4-35B-A3B-NVFP4-Dense8-Infernix) artifact,
INT8 KV, `--draft-tokens auto`.

**Agent work with long contexts.** A sampled replay of a coding-agent workload: 130 requests with prompts of 25K-125K
tokens, about 90 % of them served from the prefix cache, `--max-context 262144`, two lanes (2026-12-20, one run each):

| | DFlash2 (bundled) | **DSpine2** | Difference |
|---|---:|---:|---:|
| Decode, one request at a time | 501 tok/s | **546 tok/s** | +9.1 % |
| Decode, all rounds (one or two requests) | 581 tok/s | 586 tok/s | +0.8 % |
| Tokens a round, one request | 2.37 | 3.30 | +39 % |
| Average time to first token | | | +1.9 % (slower) |
| KV cache | 784,448 tokens | 756,800 tokens | −3.5 % |

**Short prompts, by concurrent requests.** Four short prompts, 256 tokens a request, tok/s greedy / sampled, means of two
runs. DSpine2's figures at one to three requests are from 2026-12-20; the others are from 2026-12-19:

| Requests | DFlash2 (bundled) | DSpine2 | No drafter |
|---:|---:|---:|---:|
| 1 | **607 / 610** | 536 / 527 | 336 / 333 |
| 2 | **826 / 796** | 697 / 696 | 564 / 562 |
| 3 | **951 / 927** | 737 / 735 | 731 / 726 |
| 4 | **1023 / 989** | 854 / 847 | 872 / 869 |
| 8 | 1278 / 1266 | 1286 / 1258 | **1307 / 1278** |

**One long prompt, greedy:** after a 10,640-token guide DSpine2 decoded 678 tok/s against DFlash2's 590; after 8,233 tokens
of C++ 464 against 470.

**With the experts in RAM:** the same prompts on [Qwen4-35B-A3B-FP8-Infernix](https://huggingface.co/Wallawalla47/Qwen4-35B-A3B-FP8-Infernix),
four lanes, `--max-context 32768`, tok/s greedy / sampled (2026-12-20, means of two runs; DSpine2 ran about 15 minutes after
DFlash2, not interleaved):

| Requests | DFlash2 (bundled) | DSpine2 | Difference |
|---|---:|---:|---:|
| 1 | 324 / 320 | 298 / 302 | −8.0 % / −5.7 % |
| 2 | 463 / 449 | 423 / 407 | −8.6 % / −9.3 % |
| 4 | 605 / 542 | 523 / 496 | −13.5 % / −8.3 % |
| 1, after 8,233 tokens of C++, greedy | 258 | 276 | +6.7 % |
| 1, after a 10,640-token guide, greedy | 306 | 348 | +13.9 % |

On the recommended [NVIDIA NVFP4 Dense8](https://huggingface.co/Wallawalla47/Qwen4-35B-A3B-NVIDIA-NVFP4-Dense8-Infernix) artifact, one run each at
one request: short prompts 543 / 525 tok/s against DFlash2's 630 / 609, after the guide 602 against 556, after the C++
486 against 500. I have run it on both Dense8 artifacts, RadixArk's bit-exact NVFP4 and
the official FP8, but not on NVIDIA's bit-exact NVFP4 or the Swift artifact. The agent replay ran on RadixArk's Dense8 only.

## How it works

DSpine2 reads the model's own state where a round starts: the keys and values of five attention layers at the positions
the model's sparse attention selects, and the state of two Gated DeltaNet layers. Five layers of its own then draft a
block of seven tokens, and a small causal corrector rescores the candidates one position at a time. That is why it accepts
more drafts than DFlash2 on long contexts, and why a proposal takes longer (1.22 ms for all seven against about
0.45 ms). See [Tencent's repository](https://github.com/Tencent/DSpine) and Infernix's
[DSpine2 reference](https://github.com/Wallawalla47/Infernix/blob/main/docs/maintainer/dspine2.md).

## License

Apache License 2.0, as the source checkpoint ([LICENSE](LICENSE), Tencent's own file); see `NOTICE` for the attribution and
the changes made in this conversion. The main model it drafts for has its own licence.
