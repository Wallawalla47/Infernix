---
library_name: ninfer
pipeline_tag: image-text-to-text
license: apache-2.0
url: https://github.com/Wallawalla47/Infernix
base_model: QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4
base_model_relation: quantized
tags:
  - Qwen3.8
  - nvfp4
  - fp4
  - w4a4
  - 4bit
  - quantization
  - quantized
  - quantization-aware-training
  - quasar
  - blackwell
  - compressed-tensors
  - infernix
  - ninfer
  - qwen3.8-27b
  - 4-bit precision
  - multimodal
  - vision
  - reasoning
  - thinking
  - long-context
  - agentic
  - mtp
  - speculative-decoding
---

# Qwen3.8-27B-Quasar-NinferV3

**A single-file NInfer V3 (`.ninfer`) artifact of
[QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4](https://huggingface.co/QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4),
built for an NVIDIA RTX 5090 (sm_120a), for [Infernix](https://github.com/Wallawalla47/Infernix)
(recommended) and [NInfer](https://github.com/Neroued/ninfer). No conversion step at load time:
point `infernix-serve` (or `ninfer-serve`) at the `.ninfer` file and run.**

This repository is the quantized/derivative NInfer form of the QUASAR checkpoint above: the
QAT-trained NVFP4 weights are carried over bit-exactly, and two speculative-decoding
components (DFlash2 draft model, indexed proposal head) are added so the artifact runs with
the engines' fastest decode paths.

**Recommended engine: [Infernix](https://github.com/Wallawalla47/Infernix)**, my engine grown from
NInfer, which replaces my earlier [ninfer-custom](https://github.com/Wallawalla47/ninfer-custom)
fork. In an agentic coding replay on the 27B it served 90 % of prompt tokens from its prefix cache
and reached the first token in about half NInfer's average time, and it prefills long prompts
1.3-1.5× faster, at the same quality
([benchmarks](https://github.com/Wallawalla47/Infernix#qwen38-27b-infernix-vs-ninfer), measured on
NInfer's official 27B artifact). It also runs Qwen3.8-Flash-Next. The artifact still works with
[NInfer](https://github.com/Neroued/ninfer) itself and with ninfer-custom.

## What is in the file

| Component | Contents |
|---|---|
| `text` | Qwen3.5-family hybrid backbone: 64 layers (Gated Delta-Net linear attention + full attention every 4th layer), hidden 5120, vocab 248,320, native context 262,144 |
| `vision` | qwen3_5_vision tower (depth 27) for image/video input |
| `mtp` | Qwen3.5 MTP companion for MTP speculative decoding |
| `dflash2` | 5-layer sliding-attention draft model (window 2048, selector rank 256 / top-16) — the `--spec dflash2` path |
| `proposal` | **Indexed 131,072-row proposal head** gathered from the QUASAR output head — enables cheap copy/proposal drafting via `--lm-head-draft` |

Format census of the 1,006 prepared weight objects: **256 NVFP4**, 646 BF16, 6 Q8 (grouped
absolute-max, scale-32, FP16 scales), 96 FP32, 1 Q4, 1 INT32 index table. (The file holds
1,590 objects in total; the remainder is the grafted dflash2 draft, kept in the reference
artifact's original storage formats, plus small resource tables.)

## How it was created

The artifact was built with
[`tools/convert/quasar_nvfp4.py`](https://github.com/Wallawalla47/ninfer-custom/blob/master/tools/convert/quasar_nvfp4.py)
from the [`master` branch](https://github.com/Wallawalla47/ninfer-custom/tree/master)
of [Wallawalla47/ninfer-custom](https://github.com/Wallawalla47/ninfer-custom)
(`qwen3_8_27b_nvfp4-quasar-proposal.ninfer.conversion.json`, included here, is the full
per-tensor conversion report). Sources and treatment:

1. **QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4** (the base model, compressed-tensors
   `nvfp4-pack` format) — the dominant source. Every quantised linear projection (GDN
   query/key/value/z, MLP gate/up, full-attention projections — all 256 NVFP4 objects) is
   **imported in its encoded NVFP4 form, bit-exact** (`import_encoded`): the QAT-trained
   packed FP4 weights and their block scales are carried over unchanged, with no
   requantisation round-trip. At runtime these drive NInfer's W4A4 NVFP4 kernels, which
   dequantise weights on the fly against the stored scales and quantise activations in-kernel.
2. **Official NInfer artifact** (`qwen3_8_27b_nvfp4-official.ninfer`, artifact id
   `3aec71e9…`) — its **dflash2** component is **grafted verbatim** into this artifact so the
   DFlash2 speculative path runs on the QUASAR backbone.
3. **Indexed proposal head** — 131,072 rows gathered from the QUASAR output head (lm_head),
   ranked by a frequency corpus, stored as grouped Q4 (`q4_g64_fp16`, `grouped_absmax`)
   plus an INT32 token-id table; this is what `--lm-head-draft` serves copy-heavy
   proposals from.
4. **Requantised, upcast and kept-as-source tensors** — the MTP companion transformer
   layer (input projection, attention, MLP) and the shared `lm_head` are requantised to
   grouped Q8 (`q8_g32_fp16`): the engine's fused MTP op hard-requires Q8 with n=1024,
   and because the MTP tower shares the main model's `text/output_head`, the main model's
   logits move to the fast n248320_k5120 Q8 kernel as well. The GDN a/b projections were
   NVFP4 in the source, but the v3 NVFP4 storage layout requires 128-row tiles and these
   are 48-row tensors, so the converter dequantises them to BF16 — an upcast (the same
   values the trained FP4 codes represent, stored in a wider format), not a
   re-quantisation. The token embedding, norms, state initialisers and the vision tower
   stay in their source BF16/FP32 formats.

No tensor is dequantised and then re-quantised: the 256 NVFP4 objects are a direct import
of the trained packed weights, so the base model's quality is preserved by construction.
The only true re-quantisation is the BF16 → Q8 move for the MTP layer and shared
`lm_head` above (engine op requirement), and the one format change that loses nothing is
the GDN a/b NVFP4 → BF16 upcast.

## How to run

Requires an NVIDIA RTX 50-series GPU (built and tuned on an RTX 5090; the weights take ~20 GB of
VRAM). Prebuilt Windows executables of Infernix are on its
[releases page](https://github.com/Wallawalla47/Infernix/releases/latest) and need an NVIDIA driver
of 580 or later; on Linux, build from source
([quick start](https://github.com/Wallawalla47/Infernix#quick-start-linux)).

```bat
infernix-serve.exe qwen3_8_27b_nvfp4-quasar-proposal.ninfer --host 127.0.0.1 --port 8080 --max-context 240000 --max-concurrency 2 --spec dflash2 --draft-tokens auto --ngram-draft-tokens auto --kv-dtype int8 --preserve-thinking --host-context-mib 52000 --pending-timeout-ms 900000 --prefill-chunk 4096 --kv-capacity auto --vram-headroom-mib 0 --log-colours on --ngram-archive-mib 2048 --ngram-session-mib 256 --ngram-native-sessions --request-log-jsonl log.json --default-thinking-budget 16384 --thinking-budget-message "Considering the limited time available to the user, I must stop thinking now. Time to act:" --tolerant-tool-calls
```

It runs DFlash2 speculative decoding (`--draft-tokens auto`: a block of 15 drafts verified at the
width their probabilities favour, 7 in rounds of several requests) and n-gram copy drafting, int8 KV, and the hybrid prefix cache with a
52,000 MiB tier in system RAM (`--host-context-mib`). `--kv-capacity auto` sizes the KV pool to the
free VRAM. Lower `--host-context-mib` on a machine with less system RAM, and on a single 32 GB GPU
stop any other resident model first. Add `--prefix-cache-file PATH` to keep the prefix cache across
restarts. `infernix-serve.exe --help` lists every option.

**Faster decode with DSpine for long agent and coding sessions (Infernix only):** download Tencent's DSpine drafter, converted for Infernix ([`drafter/Qwen3.8-27B-DSpine-b16-Infernix.infernix`](https://huggingface.co/Wallawalla47/Qwen3.8-27B-NVIDIA-NVFP4-QAD-Infernix-Exact/tree/main/drafter) in the [QAD-Exact repository](https://huggingface.co/Wallawalla47/Qwen3.8-27B-NVIDIA-NVFP4-QAD-Infernix-Exact), 1.53 GiB; `hf download Wallawalla47/Qwen3.8-27B-NVIDIA-NVFP4-QAD-Infernix-Exact drafter/Qwen3.8-27B-DSpine-b16-Infernix.infernix --local-dir .`), and replace the drafting options with `--spec dspine --draft-model drafter/Qwen3.8-27B-DSpine-b16-Infernix.infernix --draft-tokens auto --ngram-draft-tokens auto` (Infernix `main` at `e095b683a` or later). On short chats it is 8-10 % slower than DFlash2. Measured on NVIDIA's NVFP4 checkpoints, where at one request it decoded 12-24 % faster than the DFlash2 drafter on code and 1-10 % on sampled docs; this fine-tune's acceptance is unmeasured, so DFlash2 stays the recommendation here.

**With NInfer:** the artifact also runs on [NInfer](https://github.com/Neroued/ninfer) and on
[ninfer-custom](https://github.com/Wallawalla47/ninfer-custom) with `ninfer-serve` and the same
command, but with `--draft-tokens 7 --lm-head-draft --ngram-draft-tokens 15` for the drafting; drop any option that engine's `ninfer-serve --help` does not list.

**Tested** on 2026-10-09 on an RTX 5090 (Windows) with the Infernix `windows-2026.10.09` release:
the command above (on another port, with `--draft-tokens 7 --lm-head-draft --ngram-draft-tokens 15`) started with this artifact and served a chat request, a
streamed request, a tool call, and Anthropic Messages and Responses requests.

- **Images and video:** add `--vision`. `--vision-offload on` keeps the vision tower in system RAM
  instead of VRAM, which frees about 0.8 GiB of VRAM for the KV cache.
- **Longer context:** beyond the native 262,144 tokens with `--rope-yarn-factor F` (F from 1 to 4,
  up to 1M tokens).

On this artifact, DFlash2 with 7 draft tokens decoded 36.3% faster on average than MTP with 4
draft tokens across 1k–240k contexts (A/B of 2026-09-17, on ninfer-custom).


## Dynamic LoRA

Infernix supports [Dynamic LoRA](https://github.com/Wallawalla47/Infernix/blob/main/docs/lora.md#dynamic-lora) for this architecture. No gate is published here for this conversion. To enable conditional ablation, [fit a gate](https://github.com/Wallawalla47/Infernix/blob/main/docs/ablate-fitting.md#export-a-gate) on this exact artifact and pair it with a compatible PEFT adapter trained for this checkpoint. Until then, use the ordinary launch command.

---

## Original model card (copied verbatim from QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4)

> The following is the README of the source checkpoint
> [`QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4`](https://huggingface.co/QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4),
> copied from its source repository for reference.

---
library_name: transformers
pipeline_tag: image-text-to-text
license: apache-2.0
base_model: Qwen/Qwen3.8-27B
base_model_relation: quantized
tags:
  - Qwen3.8
  - nvfp4
  - fp4
  - w4a4
  - 4bit
  - quantization
  - quantized
  - quantization-aware-training
  - quasar
  - blackwell
  - compressed-tensors
  - vllm
  - sglang
  - qwen3.8-27b
  - 4-bit precision
  - multimodal
  - vision
  - reasoning
  - thinking
  - long-context
  - agentic
  - mtp
  - speculative-decoding
---

# Qwen3.8-27B NVFP4, trained with QUASAR

**19.7 GB · 496/496 transformer linears in NVFP4 (W4A4) · 0.909 GPQA-Diamond vs. 0.914 BF16 · serves directly with vLLM.**

**Among the public NVFP4 builds compared below, QUASAR is both the smallest and the highest-scoring: 90.9 GPQA-Diamond and 100% AIME'26.**

**Independent evaluation:** A third-party [NVFP4 shootout on the official Qwen3.8-27B repo](https://huggingface.co/Qwen/Qwen3.8-27B/discussions/192) compares QUASAR against other public NVFP4 checkpoints under the same evaluation and serving setup.

**Smaller sibling — Qwen3.5-4B:** [W4A16 / vLLM](https://huggingface.co/QUASAR-QAT/Qwen3.5-4B-QUASAR-NVFP4) · [W4A4 / Blackwell](https://huggingface.co/QUASAR-QAT/Qwen3.5-4B-QUASAR-NVFP4-W4A4) · [Q4_0 GGUF / llama.cpp](https://huggingface.co/QUASAR-QAT/Qwen3.5-4B-QUASAR-Q4_0-GGUF) · [collection](https://huggingface.co/collections/QUASAR-QAT/quasar-qat-models-6aa3452a0caa78ce72bbbe0f) · [paper](https://arxiv.org/abs/2608.13966)

More QUASAR checkpoints: [Gemma 4 collection](https://huggingface.co/collections/QUASAR-QAT/quasar-native-4-bit-gemma-4-6aa3561770e6e4001271bf1e) · [Muse-Glimmer collection](https://huggingface.co/collections/QUASAR-QAT/quasar-native-4-bit-muse-glimmer-6aa4736ca711a87d471e807d) · [paper](https://arxiv.org/abs/2608.13966).

`QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4` is a 4-bit NVFP4 version of
[`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B), produced with
[**QUASAR**](https://arxiv.org/abs/2608.13966), a quantization-aware training (QAT) method.

QUASAR trains the NVFP4 weights directly against the frozen BF16 model, then exports standard NVFP4 weights with no custom inference path. This lets us quantize all 496 transformer linears—including attention and gated delta-net—to NVFP4 while preserving near-BF16 quality: the smallest of the compared public NVFP4 builds, while scoring highest among them on both GPQA-Diamond and AIME'26.

📄 Paper: [QUASAR: Lowering the Loss Floor of Quantization-Aware Training with Loss-Aware
Reconstruction](https://arxiv.org/abs/2608.13966)

## How to run

Compatible with vLLM, with no conversion step:

```bash
pip install "vllm>=0.27"

vllm serve QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4 \
  --max-model-len 262144 \
  --gpu-memory-utilization 0.85 \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 2}'
```

On a 32 GB card such as an RTX 5090, lower the context to `--max-model-len 65536`.

Requires an NVIDIA GPU with FP4 support (Blackwell, compute capability 10.0+).

## Quality and size comparison

Two other public NVFP4 builds of this model, evaluated under the same setup (GPQA-Diamond: 2 runs, n=396; AIME'26: 3 repeats, n=90). **Bold = best among the NVFP4 builds.**

| Model | Size | NVFP4 linears | GPQA-D | AIME'26 |
|---|---:|---:|---:|---:|
| **QUASAR (this model)** | **19.7 GB** | **496/496** | **90.91** | **100.0** |
| [BF16 original](https://huggingface.co/Qwen/Qwen3.8-27B) | 55.6 GB | — | 91.41 | 100.0 |
| [Unsloth NVFP4](https://huggingface.co/unsloth/Qwen3.8-27B-NVFP4) | 23.4 GB | 168/496 | 89.39 | 97.78 |
| [Inferact NVFP4](https://huggingface.co/Inferact/Qwen3.8-27B-NVFP4) | 26.4 GB | 304/496 | 87.63 | 96.67 |

## Training

One epoch of loss-aware NVFP4 quantization-aware distillation against the frozen BF16
teacher: global batch size 32, learning rate 1e-6, 2446 steps.

## Citation

[arxiv.org/abs/2608.13966](https://arxiv.org/abs/2608.13966)

```bibtex
@article{counathe2026quasar,
  title={QUASAR: Lowering the Loss Floor of Quantization-Aware Training with Loss-Aware Reconstruction},
  author={Counathe, Vincent and Athiwaratkun, Ben and De Sa, Christopher and Zhang, Tianyi},
  journal={arXiv preprint arXiv:2608.13966},
  year={2026}
}
```
