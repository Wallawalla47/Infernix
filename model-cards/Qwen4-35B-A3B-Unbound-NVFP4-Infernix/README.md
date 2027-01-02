---
library_name: infernix
pipeline_tag: image-text-to-text
inference: false
license: apache-2.0
license_link: https://www.apache.org/licenses/LICENSE-2.0
base_model:
  - nokeepai/Qwen4-35B-A3B-Unbound
base_model_relation: quantized
tags:
  - infernix
  - qwen4_moe
  - unbound
  - nvfp4
  - moe
  - blackwell
  - speculative-decoding
  - conversational
  - reasoning
  - cuda
  - multimodal
  - dflash2
  - mtp
  - rtx-5090
---

# Qwen4-35B-A3B-Unbound v2.0 · NVFP4 for Infernix

> **AI disclaimer** — AI assisted with the engine, recipe, artifact and card. This is a hobby project. Check outputs before relying on them.

[Qwen4-35B-A3B-Unbound by nokeep](https://nokeep.ai), converted directly from the [v2.0 BF16 checkpoint](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound/tree/0da84d87f50cf834a8bcec7496d6b5f0ebed5306) for [Infernix](https://github.com/Wallawalla47/Infernix). This is a 40-layer multimodal mixture-of-experts model with 256 routed experts per layer and eight selected per token. It needs Infernix `main` at `f8ffd24a1` (1 January 2027) or later, or a Windows release after `windows-2026.12.29.1`, which is older.

**This artifact defaults to `--weights dense8`.** Both modes use the same artifact. `--weights exact` keeps the stored BF16 dense weights. `--weights dense8` converts the large dense projections and output head to 8 bits while loading to save VRAM. This can change the output. Neither mode changes the quantized experts or PLE table. Lossless runs use Exact.

## Files

| File | Bytes | Purpose |
|---|---:|---|
| `Qwen4-35B-A3B-Unbound-NVFP4-Infernix.infernix` | 25,975,725,056 | Open this file |
| `Qwen4-35B-A3B-Unbound-NVFP4-Infernix.infernix.conversion.json` | 664,254 | Converter report |
| `config.json` | | Hub download tracking. Infernix reads the artifact directly. |
| `LICENSE`, `NOTICE` | | License, attribution and conversion changes |

Download the complete repository into its own directory. The single artifact contains both dense weight options.

```sh
hf download Wallawalla47/Qwen4-35B-A3B-Unbound-NVFP4-Infernix --local-dir .
```

## PLE n-gram tables

**Download one separate Qwen4-35B-A3B PLE n-gram volume.** Reuse an existing one if you have it. BF16 P12 is recommended for fidelity and matches the table bound at conversion. The smaller FP8 tables use different rounding and may change outputs. Pass the chosen filename explicitly with `--ngram-volume`.

| Table | Size | Download command |
|---|---:|---|
| [BF16 P12, lossless](https://huggingface.co/Wallawalla47/Qwen4-35B-A3B-NVFP4-Infernix/blob/main/Qwen4-35B-A3B-BF16-P12.ngram) | 34.49 GB | `hf download Wallawalla47/Qwen4-35B-A3B-NVFP4-Infernix Qwen4-35B-A3B-BF16-P12.ngram --local-dir .` |
| [Qwen FP8](https://huggingface.co/Wallawalla47/Qwen4-35B-A3B-FP8-Infernix/blob/main/Qwen4-35B-A3B-FP8-Infernix.ngram) | 20.48 GB | `hf download Wallawalla47/Qwen4-35B-A3B-FP8-Infernix Qwen4-35B-A3B-FP8-Infernix.ngram --local-dir .` |
| [RadixArk / NVIDIA FP8](https://huggingface.co/Wallawalla47/Qwen4-35B-A3B-NVFP4-Dense8-Infernix/blob/main/Qwen4-35B-A3B-NVFP4-Infernix.ngram) | 20.48 GB | `hf download Wallawalla47/Qwen4-35B-A3B-NVFP4-Dense8-Infernix Qwen4-35B-A3B-NVFP4-Infernix.ngram --local-dir .` |

## Requirements and startup

All routed experts can stay in VRAM on a 32 GB RTX 5090 when space permits. Allow 25.98 GB for the artifact plus the chosen table. Use a local NVMe drive.

Run from the directory containing the artifact and the selected volume. This example uses BF16 P12.

```sh
infernix-serve Qwen4-35B-A3B-Unbound-NVFP4-Infernix.infernix --ngram-volume Qwen4-35B-A3B-BF16-P12.ngram --max-context 8192 --kv-dtype int8 --spec auto --draft-tokens auto --lm-head-draft
```

Add `--weights exact` to switch modes. Add `--vision` for image or video input. Leave n-gram residency on automatic to use RAM when available. `--ngram-residency volume` saves host memory at the cost of disk reads, which can slow long prompts. `--ngram-residency ram` keeps the table resident and needs about 32.1 GiB for BF16 P12 or 19.1 GiB for FP8.

## Dynamic LoRA

This checkpoint already complies with requests the stock model declines. Run it as shown above without a gate or an extra uncensoring adapter. For conditional behavior, start with the original instruct model and use [Infernix Dynamic LoRA](https://github.com/Wallawalla47/Infernix/blob/main/docs/lora.md#dynamic-lora) with a gate fitted to that model.

## Conversion

The `qwen4_35b_a3b_bf16_to_nvfp4` recipe stores the routed experts as E2M1 codes with one E4M3 scale per 16 weights and an FP32 multiplier per matrix. The converter sets each matrix multiplier to its maximum absolute weight divided by 1792 and minimizes squared reconstruction error over the representable block scales. Only the 30,720 activation scales come from [nokeep’s NVFP4 export](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-NVFP4/tree/c80ef73e93444ba26afbda5a25b99cff0420bc59). They enable optional `--expert-a4-activations` for prompts.

The dense text layers, embeddings and vision tower retain source precision. The artifact includes the MTP drafter (Q8 projections and Q4 routed experts), [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8) (NVFP4 MLP and Q8 attention projections), a 131,072-row proposal head and 2-bit head screens.

## Checks

The converter replayed all 10,240 routed experts and compared the resulting records byte for byte. The verifier also checked 1,468 source tensors, the input policies and 1,024 randomly sampled BF16 P12 rows. All checks passed. The replay tests reproducibility. It does not independently check the lossy MTP and DFlash2 weights, the proposal head or the screens.

On Windows with an RTX 5090 (32 GB), 96 GB of RAM and CUDA 13.4, automatic loading and explicit `--weights dense8` produced the same 64 greedy token IDs on a short Python prompt with DFlash2 and BF16 P12. All three runs produced the correct function and hit the 64-token limit during the explanation. Exact also produced the same 64 IDs on this prompt. The modes can differ on other inputs.

With MTP, vision and `Qwen4-35B-A3B-NVFP4-Infernix.ngram`, the model read a chart title, counted three red circles and located the blue square to the left of the green triangle.

## Weight fidelity

Compared with [nokeep’s NVFP4 release](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-NVFP4/tree/c80ef73e93444ba26afbda5a25b99cff0420bc59), this conversion reduced total squared error against BF16 by **26.32%**. The relative L2 error (square root of summed squared error divided by summed squared BF16 weights) was **8.1300%** here and **9.4717%** upstream.

The sample covers gate, up and down matrices of experts 0, 127 and 255 in layers 0, 9, 19, 29 and 39. Both files were decoded with their stored scales. 45 of 45 matrices had lower error, with reductions ranging from 24.97% to 27.13%. This measures stored expert weights only. It does not measure the effect of Dense8, answer quality or inference speed.

## Provenance

Artifact ID `fab522e332404ebfb53c8958bf3d1d9c`. Built with `tools.convert`, `--components text,vision,mtp,dflash2 --proposal --screen-heads` and `--ngram-reuse` of the BF16 P12 volume. The conversion report includes the build machine’s local paths. The proposal ranking was matched by common tokens. Rare token counts may be inaccurate and can reduce draft acceptance.

## Attribution and use

Derived from [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B). Keep [LICENSE](LICENSE) and [NOTICE](NOTICE) with redistributions. See NOTICE for nokeep’s attribution terms. Unbound can comply with requests the stock model declines. Apply appropriate safeguards before connecting tools or exposing it to other users.
