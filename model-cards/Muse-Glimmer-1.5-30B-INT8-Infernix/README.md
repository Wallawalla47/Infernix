---
library_name: infernix
pipeline_tag: image-text-to-text
inference: false
license: apache-2.0
license_link: https://www.apache.org/licenses/LICENSE-2.0
base_model:
  - meta-models/Muse-Glimmer-1.5-30B
base_model_relation: quantized
tags:
  - infernix
  - muse-glimmer
  - muse-glimmer-1.5
  - int8
  - 8-bit
  - dflash2
  - speculative-decoding
  - blackwell
  - rtx-5090
  - multimodal
  - conversational
  - cuda
---

# Muse Glimmer 1.5 30B INT8 for Infernix

> **AI disclaimer:** this artifact, its conversion recipe, the engine that runs it and most of this
> card were made with AI (mostly Claude Opus 5.6). It is hobby work and is likely to be neither
> complete nor entirely accurate.

> [!NOTE]
> **Engine version:** this artifact needs [Infernix](https://github.com/Wallawalla47/Infernix) built from GitHub
> `main` at commit `e73d415c9` or later, or Windows release `windows-2026.12.25` or later. Older builds do not
> read its 8-bit format.

Meta's [Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) with 8-bit weights, for
[Infernix](https://github.com/Wallawalla47/Infernix), a C++/CUDA engine that runs it on **one RTX 5090** (32 GB). It is for
quality: on my tests it answers almost exactly as Meta's 16-bit release does, at 0.55 to 0.7 times the speed of the
[4-bit version](https://huggingface.co/wallawalla47/Muse-Glimmer-1.5-30B-NVFP4-Infernix). One file holds everything: the text
model, the vision encoder for images and video, and Meta's
[DFlash2 drafter](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) for speculative decoding.

This is my conversion, not Meta's, and Meta has not reviewed it.

## Which version

| RTX 5090, INT8 KV | This one (8-bit) | [NVFP4](https://huggingface.co/wallawalla47/Muse-Glimmer-1.5-30B-NVFP4-Infernix) (4-bit) |
|---|---:|---:|
| Perplexity (Meta's BF16 weights: 5.000) | **5.003** | 5.177 |
| Distance from the BF16 weights (mean KL) | **0.0008** | 0.0475 |
| Same most likely token as the BF16 weights | **99.0 %** | 91.9 % |
| Decode with the drafter, one request | 257 tok/s | **447 tok/s** |
| Decode without it | 57 tok/s | **98 tok/s** |
| First token after 32,768 tokens | 5.8 s (4.1 s with `--a8-activations`) | **2.4 s** |
| Longest context with the drafter | 354,497 tokens | **1,048,576 tokens** |

## Files

| File | Bytes | What it is |
|---|---:|---|
| `Muse-Glimmer-1.5-30B-INT8-Infernix.infernix` | 33,244,800,768 | the artifact: text model, vision encoder and drafter |
| `ablation/gate-v1/gate.safetensors` | 31,320 | optional: the gate for [dynamic LoRA](#dynamic-lora) |
| `config.json` | | not read by Infernix; lets the Hub count downloads |
| `LICENSE`, `NOTICE` | | the Apache License 2.0; the sources and the changes made here |
| `USAGE_POLICY.md` | | Meta's Muse Glimmer Usage Policy |

```text
hf download wallawalla47/Muse-Glimmer-1.5-30B-INT8-Infernix Muse-Glimmer-1.5-30B-INT8-Infernix.infernix --local-dir <dir>
```

## Run

```bat
infernix-serve.exe Muse-Glimmer-1.5-30B-INT8-Infernix.infernix --max-context auto --kv-dtype int8 --spec dflash2 --draft-tokens auto --ngram-draft-tokens auto
```

It serves the OpenAI Chat Completions and Responses APIs and the Anthropic Messages API. Add `--vision` for images and
video, and `--max-concurrency N` (1 to 8) to run several requests at once. `--max-context auto` takes the largest context
the free VRAM holds (without it the server uses 8,192 tokens). The Infernix launcher does the same from a web page.

- **Faster prompts.** Prompts and replies are computed with 16-bit activations. `--a8-activations` reads prompts with 8-bit
  ones: a long prompt about 30 % sooner, at a mean KL of 0.0022 from the BF16 weights instead of 0.0008.
- **Sampling.** Requests without settings of their own use Meta's: temperature 1.0, top-p 0.95, top-k 64.
- **Reasoning.** The model always reasons. Its efforts are `low`, `medium`, `high` and `xhigh`; `--no-thinking` means `low`
  unless a request names an effort.
- **Drafting does not change the output.** The full model checks every drafted token, greedy or sampled.

The [Muse Glimmer 1.5 guide](https://github.com/Wallawalla47/Infernix/blob/main/docs/muse-glimmer.md#8-bit-weights) covers
the options, images and video, LoRA adapters, reproducible output and making this file yourself from Meta's releases.

## Requirements

- **GPU:** built and tuned on an NVIDIA RTX 5090 (Blackwell, `sm_120a`, 32 GB). Other cards have not been tested.
- **VRAM:** the weights take about 27 GiB with the drafter, so close other programs that use the GPU.
- **RAM:** about 2.5 GiB for the token embedding, which stays there, and 1.4 GiB more for the vision encoder with `--vision`.
- **Disk:** 33.2 GB.
- **Engine:** Infernix at the version above, on Windows. I have not run this model on Linux.

The longest context on my card, with INT8 KV:

| Setup | Tokens |
|---|---:|
| Without the drafter | 743,808 |
| With the drafter | 354,497 |
| With the drafter and `--vision` | 255,937 |
| With the drafter, four requests at once, shared | 281,537 |

With `--vision` the encoder's weights stay in RAM and stream to the GPU for each image. `--vision-offload off` keeps them in
VRAM, which leaves only 34,241 tokens.

## What is stored

| Part | Stored as |
|---|---|
| Attention, MLP and output head | signed 8-bit integers, made here from Meta's BF16 weights. Each group of 128 weights in a row has its own scale, the group's largest value / 127 |
| Token embedding and norms | Meta's BF16 values |
| Vision encoder | Meta's quantization from its NVFP4 release, unchanged: MXFP8, and NVFP4 for each MLP's first matrix |
| DFlash2 drafter | Meta's NVFP4 drafter, unchanged. It uses the model's own embedding and output head |
| Tokenizer, chat template, generation and processor configs | unchanged |

I chose this format by measuring: over 64 windows of eight kinds of text its KL from the BF16 weights was 0.0046, against
0.0184 for MXFP8, a common 8-bit format. The vision encoder is not 8-bit throughout, and I have measured only the text
model's quality.

## Performance

RTX 5090 on PCIe Gen5 x8, stock memory clock, Windows 11, INT8 KV, greedy (23 December 2026).

| Prompt | First token | With `--a8-activations` | Decode, no drafter | Decode, DFlash2 |
|---:|---:|---:|---:|---:|
| 256 tokens | 46 ms | 32 ms | 57 tok/s | 257 tok/s |
| 4,096 | 0.67 s | 0.45 s | 56 tok/s | 246 tok/s |
| 32,768 | 5.8 s | 4.1 s | 55 tok/s | |
| 131,072 (one run) | 27.8 s | | | |

The drafted rates are means over 24 places of one long English text. After prompts of 1,024 tokens, four requests decoded at
617 tok/s together (five texts) and eight at 971 (three texts).

Drafted rates depend on what the model writes. Through the server, with replies of 512 tokens, medians of four prompts each:

| Reply | Greedy | Sampled |
|---|---:|---:|
| Conversation | 151 tok/s | 143 tok/s |
| Essay | 167 tok/s | 150 tok/s |
| Code | 207 tok/s | 218 tok/s |
| JSON | 294 tok/s | 254 tok/s |

## Quality

Perplexity and KL over 250,718 tokens of mixed text in windows of 2,048 tokens. The KL is from Meta's BF16 weights computed
in FP32. Lower is better for both.

| | Perplexity | Mean KL (nats) | Same most likely token |
|---|---:|---:|---:|
| Meta's BF16 weights in FP32 | 5.0004 | | |
| The same in BF16 arithmetic, as Transformers runs them | 5.0002 | 0.0004 | 99.4 % |
| **This artifact, default** | 5.0026 | 0.0008 | 99.0 % |
| `--reproducible` | 5.0030 | 0.0008 | 99.1 % |
| `--a8-activations` | 5.0046 | 0.0022 | 98.3 % |
| The NVFP4 artifact, default | 5.1771 | 0.0475 | 91.9 % |

Meta trained its NVFP4 weights for 4 bits, so their distance from the BF16 weights is not all loss. Chat and tool-call text is
more sensitive than prose or code, for this artifact and for plain BF16 arithmetic alike. I have not run Meta's benchmarks on
this conversion. The
[design document](https://github.com/Wallawalla47/Infernix/blob/main/docs/maintainer/muse-glimmer-1.5-bring-up.md#55-the-8-bit-weights)
has the full measurements.

## Dynamic LoRA

The model refuses some requests. With [dynamic LoRA](https://github.com/Wallawalla47/Infernix/blob/main/docs/lora.md#dynamic-lora) a
small [gate](https://huggingface.co/wallawalla47/Muse-Glimmer-1.5-30B-INT8-Infernix/resolve/main/ablation/gate-v1/gate.safetensors)
reads each user turn. Where it predicts a refusal, Infernix replays the prompt with a LoRA adapter before it answers; every other
conversation runs the unchanged model at its own speed. The replay delays that first token.

I suggest [MuXodious/Muse-Glimmer-1.5-30B-SCA-LoRA](https://huggingface.co/MuXodious/Muse-Glimmer-1.5-30B-SCA-LoRA) (7.4 MiB). Of four
adapters that work it changed the model's ordinary answers least. On JailbreakBench the model refused 1 of 174 harmful requests
with it and 160 without; on XSTest, 50 of 200 unsafe prompts and 146, because the gate misses about half of those. Harmless
requests that sound harmful often take the adapter too. The
[gate's page](https://huggingface.co/wallawalla47/Muse-Glimmer-1.5-30B-INT8-Infernix/tree/main/ablation/gate-v1) has all the
measurements.

```text
hf download wallawalla47/Muse-Glimmer-1.5-30B-INT8-Infernix ablation/gate-v1/gate.safetensors --local-dir .
hf download MuXodious/Muse-Glimmer-1.5-30B-SCA-LoRA adapter_config.json adapter_model.safetensors --local-dir adapters/Muse-Glimmer-1.5-30B-SCA-LoRA
```

Add `--dynamic-lora adapters/Muse-Glimmer-1.5-30B-SCA-LoRA --ablation-gate ablation/gate-v1/gate.safetensors` to the command above,
or pick both on the launcher's **Dynamic LoRA** page. Leave `--lora`, `--ablate`, `--dynamic-ablation` and `--lossless` unset. The
adapter is someone else's work: read its page and its licence.

## Limits

- Audio is not supported, and neither are Infernix's loop adapters.
- The gate for dynamic LoRA in the NVFP4 repository was made for that artifact. Use this repository's with this one.
- `--lossless` is for text with `--kv-dtype bf16` and without the drafter, and is much slower.

## License and use

Muse Glimmer 1.5 is licensed under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0) by Meta;
`NOTICE` lists the sources and the changes made here. Meta's card says that use must also follow its
[Usage Policy](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/USAGE_POLICY.md) (a copy is in this
repository) and that the model is not intended for people under 18. Read
[Meta's card](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) for its evaluations, safety testing and
limitations. The Infernix engine has its own license in its repository.
