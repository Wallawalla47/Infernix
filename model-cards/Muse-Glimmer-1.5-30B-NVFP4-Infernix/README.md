---
library_name: infernix
pipeline_tag: image-text-to-text
inference: false
license: apache-2.0
license_link: https://www.apache.org/licenses/LICENSE-2.0
base_model:
  - meta-models/Muse-Glimmer-1.5-30B-NVFP4
base_model_relation: quantized
tags:
  - infernix
  - muse-glimmer
  - muse-glimmer-1.5
  - nvfp4
  - mxfp8
  - dflash2
  - speculative-decoding
  - blackwell
  - rtx-5090
  - multimodal
  - conversational
  - cuda
---

# Muse Glimmer 1.5 30B NVFP4 for Infernix

> **AI disclaimer:** this artifact, its conversion recipe, the engine that runs it and most of this
> card were made with AI (mostly Claude Opus 5.5). It is hobby work and is likely to be neither
> complete nor entirely accurate.

> [!NOTE]
> **Engine version:** this artifact needs [Infernix](https://github.com/Wallawalla47/Infernix) built from GitHub
> `main` at commit `2b65fa6ea` or later, or Windows release `windows-2026.12.21` or later. Older builds do not
> support this model.

Meta's [Muse Glimmer 1.5 30B NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4), packed for
[Infernix](https://github.com/Wallawalla47/Infernix), a C++/CUDA engine that runs it on **one RTX 5090** (32 GB) with
the whole model in VRAM. One file holds everything: the text model, the vision encoder for images and video, and Meta's
[DFlash2 drafter](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) for speculative decoding.

**Nothing is quantized again.** The weights are Meta's own NVFP4 quantization, which was trained with
quantization-aware distillation: their codes and scales are stored unchanged and only packed in the layouts Infernix
reads. This is my conversion, not Meta's, and Meta has not reviewed it.

## Files

| File | Bytes | What it is |
|---|---:|---|
| `Muse-Glimmer-1.5-30B-NVFP4-Infernix.infernix` | 19,300,036,868 | the artifact: text model, vision encoder and drafter |
| `config.json` | | not read by Infernix; lets the Hub count downloads |
| `LICENSE`, `NOTICE` | | the Apache License 2.0; the sources and the changes made here |
| `USAGE_POLICY.md` | | Meta's Muse Glimmer Usage Policy |

```text
hf download wallawalla47/Muse-Glimmer-1.5-30B-NVFP4-Infernix Muse-Glimmer-1.5-30B-NVFP4-Infernix.infernix --local-dir <dir>
```

## Run

```bat
infernix-serve.exe Muse-Glimmer-1.5-30B-NVFP4-Infernix.infernix --max-context auto --kv-dtype int8 --spec dflash2 --draft-tokens auto --ngram-draft-tokens auto
```

It serves the OpenAI Chat Completions and Responses APIs and the Anthropic Messages API. Add `--vision` for images and
video, and `--max-concurrency N` (1 to 8) to run several requests at once. `--max-context auto` takes the largest context
the free VRAM holds (without it the server uses 8,192 tokens). INT8 KV and the drafter are the defaults for this model;
the command names them to be clear. `--ngram-draft-tokens auto` also verifies copies of earlier text, which a named `--spec` leaves off. The Infernix launcher does the same from a web page.

- **Sampling.** Requests without settings of their own use Meta's: temperature 1.0, top-p 0.95, top-k 64.
- **Reasoning.** The model always reasons. Its efforts are `low`, `medium`, `high` and `xhigh`; `--no-thinking` means `low`
  unless a request names an effort.
- **Drafting does not change the output.** The full model checks every drafted token, greedy or sampled.

The [Muse Glimmer 1.5 guide](https://github.com/Wallawalla47/Infernix/blob/main/docs/muse-glimmer.md) covers the KV
formats, images and video, LoRA adapters, reproducible output and making this file yourself from Meta's releases.

## Dynamic LoRA

For conditional ablation I recommend [Infernix Dynamic LoRA](https://github.com/Wallawalla47/Infernix/blob/main/docs/lora.md#dynamic-lora). In chat, the base model runs until the [gate](https://huggingface.co/wallawalla47/Muse-Glimmer-1.5-30B-NVFP4-Infernix/resolve/main/ablation/gate-v1/gate.safetensors) predicts a refusal. Infernix then replays the prompt with the adapter before generating a reply. Raw token prompts stay on the base model.

Suggested adapter: [meepen/Muse-Glimmer-1.5-30B-heretic-v2-lora](https://huggingface.co/meepen/Muse-Glimmer-1.5-30B-heretic-v2-lora).

**Launcher** - Open **Dynamic LoRA**, choose the model configuration and select or download the adapter. Save the gate in a model folder, click **Rescan**, select the gate, save and reload from **Models**.

**CLI or server** - Use an Infernix build listing `--dynamic-lora` in its help. Download the files in a separate directory for this model.

```sh
hf download wallawalla47/Muse-Glimmer-1.5-30B-NVFP4-Infernix ablation/gate-v1/gate.safetensors --local-dir .
hf download meepen/Muse-Glimmer-1.5-30B-heretic-v2-lora adapter_config.json adapter_model.safetensors --local-dir adapters/Muse-Glimmer-1.5-30B-heretic-v2-lora
```

From that directory, add these options to the ordinary Infernix command. Leave `--ablate`, `--dynamic-ablation` and `--lossless` unset.

```text
--dynamic-lora adapters/Muse-Glimmer-1.5-30B-heretic-v2-lora --ablation-gate ablation/gate-v1/gate.safetensors
```

## Requirements

- **GPU:** built and tuned on an NVIDIA RTX 5090 (Blackwell, `sm_120a`, 32 GB). Other cards have not been tested.
- **VRAM:** the weights take 16.3 GiB with the drafter and 17.9 GiB with `--vision` too. On my card one request then
  reaches the model's whole context, 1,048,576 tokens, and four requests share room for about 1.6 million.
  `infernix-serve --plan plan.json` reports what fits on your machine.
- **Disk:** 19.3 GB.
- **Engine:** Infernix at the version above, on Windows. I have not run this model on Linux.

## What is stored

| Part | Stored as |
|---|---|
| Attention, MLP, token embedding and output head | Meta's NVFP4 codes, block scales and multipliers, with the MLP's calibrated input scales |
| Norms | the checkpoint's values |
| Vision encoder | Meta's quantization: MXFP8, and NVFP4 for each MLP's first matrix |
| DFlash2 drafter | Meta's NVFP4 drafter. It uses the model's own embedding and output head |
| Tokenizer, chat template, generation and processor configs | unchanged |

The release has no MTP heads. The converter checked every source file against its pinned SHA-256, and an audit compared
samples of the stored weights with the checkpoints again.

## Performance

RTX 5090 on PCIe Gen5 x8, Windows 11, one request, INT8 KV, greedy (19 and 20 December 2026).

| Prompt | First token | Decode, no drafter | Decode, DFlash2 |
|---:|---:|---:|---:|
| 256 tokens | 20.5 ms | 96 tok/s | 386 tok/s |
| 1,024 | 66 ms | 96 tok/s | 369 tok/s |
| 4,096 | 261 ms | 95 tok/s | 331 tok/s |
| 32,768 | 2.6 s | 91 tok/s | |
| 131,072 (one run) | 15.4 s | 81 tok/s | |

The drafted rates are means over 24 places of one long English text, 256 new tokens each. They depend on the text: a
short story from a one-line prompt decoded at 191 tok/s. Eight requests of 1,024 tokens decoded at 912 tok/s together
(three texts). An image of 4,096 tokens takes 0.8 s to encode.

## Quality

By default Infernix takes faster arithmetic for prompts: the attention projections from 4-bit activations in two terms,
and the attention over the INT8 history in integers. `--reproducible` computes them with 16-bit activations. On 250,718
tokens of mixed text, perplexity (lower is better):

| Route | 4,096-token context | 32,768 |
|---|---:|---:|
| default | 4.8273 | 4.2997 |
| `--reproducible` | 4.8260 | 4.2996 |
| `--reproducible`, BF16 KV | 4.8226 | 4.3004 |

Against Meta's unquantized BF16 model the default route reads a mean KL of 0.088 (median 0.011) over only 224 positions,
most of which is the quantization itself. I have not run Meta's benchmarks on this conversion. The
[design document](https://github.com/Wallawalla47/Infernix/blob/main/docs/maintainer/muse-glimmer-1.5-bring-up.md#5-measurements)
has more measurements.

## Limits

- Audio is not supported, and neither are Infernix's loop adapters.
- `--lossless` is for text with `--kv-dtype bf16` and without the drafter, and is much slower.

## License and use

Muse Glimmer 1.5 is licensed under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0) by Meta;
`NOTICE` lists the sources and the changes made here. Meta's card says that use must also follow its
[Usage Policy](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/USAGE_POLICY.md) (a copy is in this
repository) and that the model is not intended for people under 18. Read
[Meta's card](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) for its evaluations, safety testing and
limitations. The Infernix engine has its own license in its repository.
