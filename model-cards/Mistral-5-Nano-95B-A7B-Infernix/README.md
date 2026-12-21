---
library_name: infernix
pipeline_tag: image-text-to-text
inference: false
license: other
license_name: mistral-5-ecosystem-open-weight-license
license_link: LICENSE.md
base_model:
  - mistralai/NemoChonk-Nano-95B-A7B-Preview
base_model_relation: quantized
tags:
  - infernix
  - mistral
  - mistral-5
  - nemochonk
  - moe
  - mxfp4
  - mtp
  - speculative-decoding
  - blackwell
  - rtx-5090
  - multimodal
  - conversational
  - cuda
---

# Mistral 5 Nano 95B-A7B for Infernix

> **AI disclaimer:** this artifact, its conversion recipe, the engine that runs it and most of this
> card were made with AI (mostly Claude Opus 5.5). It is hobby work and is likely to be neither
> complete nor entirely accurate.

> [!NOTE]
> **Engine version:** this artifact needs [Infernix](https://github.com/Wallawalla47/Infernix) built from GitHub
> `main` of 20 December 2026 or later, or a Windows release after `windows-2026.12.15`. Older builds do not
> support this model.

Mistral's [Mistral 5 Nano Preview (NemoChonk Nano 95B-A7B)](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview),
packed for [Infernix](https://github.com/Wallawalla47/Infernix), a C++/CUDA engine that runs it on **one RTX 5090** (32 GB)
with its experts in system RAM. The two files hold everything: the text model, the vision encoder for images, and the MTP
layer for speculative decoding. This is my conversion, not Mistral's, and Mistral has not reviewed it.

**The published weights are kept.** The routed experts stay in Mistral's own MXFP4 codes and scales, and the dense matrices are
stored in BF16 as published. The engine chooses the precision of the dense matrices when it loads the model (below). Only the
drafter is quantized further, which changes speed and never the output.

## Files

| File | Bytes | What it is |
|---|---:|---|
| `Mistral-5-Nano-95B-A7B-Infernix-00001-of-00002.infernix` | 32,000,000,000 | the artifact; give this file to Infernix |
| `Mistral-5-Nano-95B-A7B-Infernix-00002-of-00002.infernix` | 30,908,175,616 | its second part, kept in the same folder |
| `config.json` | | not read by Infernix; lets the Hub count downloads |
| `LICENSE.md`, `NOTICE` | | Mistral's licence; the source and the changes made here |

```text
hf download wallawalla47/Mistral-5-Nano-95B-A7B-Infernix --local-dir <dir>
```

## Run

```bat
infernix-serve.exe Mistral-5-Nano-95B-A7B-Infernix-00001-of-00002.infernix --max-context 262144 --kv-dtype int8
```

It serves the OpenAI Chat Completions and Responses APIs and the Anthropic Messages API. Add `--vision` for images, and
`--max-concurrency N` (1 to 8) to run several requests at once. The 8-bit dense matrices and MTP drafting are the defaults.
The Infernix launcher starts the same configuration from a web page.

- **Sampling.** Requests without settings of their own use Mistral's: temperature 1.0, top-p 1.0, min-p 0.005.
- **Reasoning.** The model always reasons, at low, high (the default) or max effort.
- **Drafting does not change the output.** The full model checks every drafted token, greedy or sampled.

The [Mistral 5 Nano guide](https://github.com/Wallawalla47/Infernix/blob/main/docs/mistral5-nano.md) covers the weight sets, KV
formats, long contexts, images and making this file yourself.

## Dynamic LoRA

For conditional ablation we recommend [Infernix Dynamic LoRA](https://github.com/Wallawalla47/Infernix/blob/d01979a7e143792b63ed996825db8ad0be472927/docs/lora.md#dynamic-lora). In chat, the base model runs until the [gate](https://huggingface.co/wallawalla47/Mistral-5-Nano-95B-A7B-Infernix/resolve/main/ablation/gate-v1/gate.safetensors) predicts a refusal. Infernix then replays the prompt with the adapter before generating a reply. Raw token prompts stay on the base model.

The suggested adapter targets a different quantization. The gate missed roughly half of the XSTest challenge prompts in evaluation.

Suggested adapter: [abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-3.02bpw-Abliteration-LoRA](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-3.02bpw-Abliteration-LoRA).

**Launcher** - Open **Dynamic LoRA**, choose the model configuration and select or download the adapter. Save the gate in a model folder, click **Rescan**, select the gate, save and reload from **Models**.

**CLI or server** - Use an Infernix build listing `--dynamic-lora` in its help. Download the files in a separate directory for this model.

```sh
hf download wallawalla47/Mistral-5-Nano-95B-A7B-Infernix ablation/gate-v1/gate.safetensors --local-dir .
hf download abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-3.02bpw-Abliteration-LoRA adapter_config.json adapter_model.safetensors --local-dir adapters/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-3.02bpw-Abliteration-LoRA
```

From that directory, add these options to the ordinary Infernix command. Leave `--ablate`, `--dynamic-ablation`, `--lora`, `--loop-adapter` and `--lossless` unset.

```text
--dynamic-lora adapters/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-3.02bpw-Abliteration-LoRA --ablation-gate ablation/gate-v1/gate.safetensors
```

## Requirements

- **GPU:** built and tuned on an NVIDIA RTX 5090 (Blackwell, `sm_120a`, 32 GB). Other cards have not been tested.
- **RAM:** 46.1 GiB of page-locked memory for the experts and the embedding, so 64 GB is the practical minimum. With less, the
  engine reads part of the experts from the drive, which is slower.
- **Disk:** 62.9 GB, on an NVMe drive.
- **Engine:** Infernix at the version above, on Windows. I have not run this model on Linux.

## Performance

RTX 5090 on PCIe Gen5 x8, Windows 11, one request, INT8 KV, the settings above (20 December 2026).

| Prompt | First token |
|---|---:|
| 4,096 tokens | 1.54 s |
| 16,384 tokens | 1.75 s |
| 1,039,413 tokens | 6 min 51 s |

| Reply of up to 384 tokens, sampled at Mistral's settings | Decode, 8K context |
|---|---:|
| Text to JSON | 533 tok/s |
| New code | 403 tok/s |
| Summary | 360 tok/s |
| Explanation with thinking | 303 tok/s |

A prompt of 4K tokens takes nearly as long as one of 16K because both bring most of the experts over PCIe once. Reserving a
context of 262,144 tokens in place of 8,192 made decode 1.5 to 2.5 % slower, because the KV cache takes VRAM from the expert cache.

The full context works. In a prompt of 1,039,413 tokens the model found all five codes hidden between 2 % and 97 % of the way
through. The first token took 6 min 51 s and the reply ran at 193 tok/s (one run).

## Precision and quality

`--weights` chooses how many of the dense matrices run in 8 bits. The experts are the same in every set.

| `--weights` | In 8 bits | Mean KL from the exact model | Decode, thinking / code |
|---|---|---:|---:|
| `dense8` (default) | all large dense matrices | 0.035 | 303 / 403 tok/s |
| `mixed8` | attention and feed-forward | 0.031 | 274 / 375 tok/s |
| `exact` | none | 0.030 | 218 / 305 tok/s |

Measured against `--lossless`, the published weights with every operation rounded once, on 28,626 tokens of eight texts: the top
choice differs on 3.5 % of tokens with `dense8`, 3.0 % with `mixed8` and 2.9 % with `exact`. Most of the mean KL comes from one
chat text. Without it the means are 0.0023, 0.0021 and 0.0019. The loss on the texts themselves changed by at most 0.0023 nats a
token in every set.

Beside llama.cpp (BF16 dense weights, the same experts) on 512 tokens of four texts: `dense8` has the exact model's top choice on
498, `mixed8` on 496 and llama.cpp on 497 in batches or 499 one token at a time. llama.cpp's mean KL is lower, 0.009 and 0.013
against 0.020 and 0.022, again mostly from the chat text. I have not compared this model with SGLang.

I have not run Mistral's benchmarks on this conversion. The
[design document](https://github.com/Wallawalla47/Infernix/blob/main/docs/maintainer/mistral5_nano-design.md) has more
measurements.

## What is stored

| Part | Stored as |
|---|---|
| Routed experts | Mistral's MXFP4 codes and scales, unchanged |
| Attention, recurrent (GDP) and feed-forward matrices, embedding, output head | BF16, as published, with the checkpoint's 8-bit scales beside the matrices that have them |
| Vision encoder | as published |
| MTP drafter | projections in Q8, its experts in Q2, plus a Q4 head over 131,072 likely tokens |
| 2-bit screen of the output head | finds the candidate tokens, which are then scored with the full head |
| Tokenizer and chat format | Mistral's, unchanged |

## Limits

- Video and audio are not supported, and neither are Infernix's loop adapters.
- `--lossless` is for text with `--kv-dtype bf16 --spec off`, and is much slower.

## License and use

The model is licensed by Mistral under the Mistral 5 Ecosystem Open-Weight License (`LICENSE.md`; attribution notice:
2026 - Mistral), and so is this conversion. Read it before commercial use: offering the model as a service, or use by a company
whose revenue exceeds 1 billion US dollars over any 12 months, needs a separate licence from Mistral. Read
[Mistral's card](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) for its evaluations and intended use. The
Infernix engine has its own license in its repository.
