---
library_name: infernix
pipeline_tag: image-text-to-text
inference: false
license: apache-2.0
license_link: https://www.apache.org/licenses/LICENSE-2.0
base_model:
  - RadixArk/Qwen4-35B-A3B-NVFP4
base_model_relation: quantized
tags:
  - infernix
  - qwen4
  - qwen4_moe
  - nvfp4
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

# Qwen4-35B-A3B NVFP4 for Infernix (bit-exact)

> **AI disclaimer:** this artifact, its conversion recipe, the engine that runs it and most of this
> card were made with AI (mostly Claude Opus 5.5). It is hobby work and is likely to be neither
> complete nor entirely accurate.

> [!NOTE]
> **Engine version:** this artifact needs [Infernix](https://github.com/Wallawalla47/Infernix) built from
> GitHub `main` at commit `d592f0fab` or later. No Windows release runs it yet. Older builds refuse it at startup
> (they do not know `Qwen4MoeForCausalLM`).

Qwen's [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), in RadixArk's
[NVFP4 quantization](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4), packed for
[Infernix](https://github.com/Wallawalla47/Infernix), a C++/CUDA engine that runs it on **one RTX 5090** (32 GB) with
every routed expert resident in VRAM. One file holds the text model, its MTP drafter, RadixArk's
[DFlash2 drafter](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), the vision tower, a proposal head for
`--lm-head-draft` and 2-bit copies of the heads. The model's PLE n-gram table is a separate volume; this repository
holds the BF16 P12 one, Qwen's unquantized table packed losslessly.

**The conversion is bit-exact:** every weight of the main model and the vision tower is RadixArk's, unchanged
([What is stored](#what-is-stored)). Only the drafters, which never change a lone request's output, are
re-quantized.

> **Faster alternative:**
> [Qwen4-35B-A3B-NVFP4-Dense8-Infernix](https://huggingface.co/Wallawalla47/Qwen4-35B-A3B-NVFP4-Dense8-Infernix) stores
> the dense projections in 8 bits (2.0 GB smaller) and holds the FP8 n-gram table. On the prompts below it decoded 272
> tok/s plain against this artifact's 213 (28 % faster), and 977-979 tok/s drafted on the word problem against 835-853,
> at the same quality (perplexity 4.7177 against 4.7195, BF16 KV).

## Files

| File | Bytes | What it is |
|---|---:|---|
| `Qwen4-35B-A3B-NVFP4-Infernix.infernix` | 25,975,725,312 | the artifact |
| `Qwen4-35B-A3B-NVFP4-Infernix.infernix.conversion.json` | 756,543 | the converter's per-tensor report |
| `Qwen4-35B-A3B-BF16-P12.ngram` | 34,493,411,328 | the PLE n-gram table: Qwen's BF16 values bit for bit, packed into 12 bits |
| `config.json` | | not read by Infernix; lets the Hub count downloads |
| `LICENSE`, `NOTICE` | | the Apache License 2.0; the changes made in this conversion |

```text
hf download Wallawalla47/Qwen4-35B-A3B-NVFP4-Infernix --local-dir <nvme dir>
```

## PLE n-gram tables

Qwen4-35B-A3B's per-layer embeddings read a 160,003,584-row n-gram table. It is not in the artifact: Infernix reads
it from a volume file in random 4 KiB blocks, given with `--ngram-volume`. Put the volume on an NVMe drive. Two
volumes of the table are published, and either runs either Qwen4-35B-A3B artifact:

| Table | File | Bytes | Where |
|---|---|---:|---|
| **BF16 P12**: Qwen's unquantized BF16 table, every value bit for bit, packed losslessly into 12 bits | `Qwen4-35B-A3B-BF16-P12.ngram` | 34,493,411,328 | this repository |
| **FP8**, one scale for the table: the table RadixArk's checkpoint stores, bit-exact to this artifact's checkpoint | `Qwen4-35B-A3B-NVFP4-Infernix.ngram` | 20,480,462,848 | [Qwen4-35B-A3B-NVFP4-Dense8-Infernix](https://huggingface.co/Wallawalla47/Qwen4-35B-A3B-NVFP4-Dense8-Infernix/blob/main/Qwen4-35B-A3B-NVFP4-Infernix.ngram) |

```text
hf download Wallawalla47/Qwen4-35B-A3B-NVFP4-Infernix Qwen4-35B-A3B-BF16-P12.ngram --local-dir <nvme dir>
hf download Wallawalla47/Qwen4-35B-A3B-NVFP4-Dense8-Infernix Qwen4-35B-A3B-NVFP4-Infernix.ngram --local-dir <nvme dir>
```

Either table gives this artifact the same quality and speed in my measurements (2026-12-04): perplexity 4.7193 with
BF16 P12 and 4.7195 with FP8 (BF16 KV, the quick set in [Quality](#quality)); plain decode 213.0-213.7 tok/s with BF16
P12 against 212.8-213.8 with FP8 on three prompts; drafted decode (DFlash2 with the proposal head) 846-851, 618 and 846
tok/s with BF16 P12 against 835-853, 639-640 and 763 with FP8 on a word problem, Python code and a quadratic. The
tables give slightly different greedy text, so acceptance moves with the prompt either way (6.31 / 4.22 / 6.08 tokens a
round with BF16 P12, 6.31 / 4.37 / 5.43 with FP8). BF16 P12 holds Qwen's original values; the FP8 table is RadixArk's
quantization of them, the one this checkpoint stores, and the smaller download. Infernix's decode of the BF16 P12 rows
is exact: scored with the BF16 P12 volume and with an unpacked BF16 volume, this artifact gave the same perplexity to every digit and a KL of 0.

## Requirements

- **GPU:** built and tuned on an NVIDIA RTX 5090 (Blackwell, `sm_120a`, 32 GB). Other cards have not been tested.
- **VRAM:** the weights take 20.8 GiB with every routed expert resident (21.4 GiB with DFlash2 and the proposal head
  bound); what is left holds the KV cache. `infernix-serve --plan plan.json` reports what fits on your machine.
- **RAM:** Infernix keeps the n-gram table in RAM when it fits: 32.1 GiB for the BF16 P12 table (19.1 GiB for FP8),
  plus the prefix cache's share. With less RAM, or `--ngram-residency volume`, it reads rows from the drive through a cache.
- **Disk:** 26.0 GB for the artifact, plus 34.5 GB for the BF16 P12 n-gram volume (or 20.5 GB for the FP8 one) on
  an NVMe drive.
- **Engine:** [Infernix](https://github.com/Wallawalla47/Infernix) at the version above, through its launcher,
  `infernix-serve` or `infernix`. I run it on Windows; the engine also builds on Linux, where I have not run this
  model.

## Run

```bat
infernix-serve.exe Qwen4-35B-A3B-NVFP4-Infernix.infernix --ngram-volume <nvme dir>\Qwen4-35B-A3B-BF16-P12.ngram ^
  --max-context auto --kv-dtype int8 --spec dflash2 --draft-tokens auto --lm-head-draft
```

- `--max-context auto` takes the largest context one request can hold in the free VRAM; the lanes share that pool.
- `--kv-dtype int8` stores the KV cache in 8 bits, about half the memory of the default `bf16`.
- `--spec dflash2` drafts with the bundled DFlash2 drafter (`--spec auto` picks it too); `--draft-tokens auto` verifies
  as many of its 7 drafts a round as their calibrated probabilities make worthwhile; `--lm-head-draft` drafts from the
  proposal head (the 131,072 most frequent tokens). For a request decoding alone, drafting changes the speed,
  never the output; requests drafting together (a fast path) can get slightly different output.
- Add `--vision` for images and video, and `--max-concurrency N` (1 to 8) for several lanes.

This command, with `--max-concurrency 2` added, was checked on this artifact on 2026-12-04 (RTX 5090, 96 GB RAM,
the engine version above), greedy with thinking on:

- **Startup:** `--max-context auto` took 663,168 tokens (6.9 GiB of INT8 KV beside 21.4 GiB of weights and drafters);
  the BF16 P12 table was read into RAM (32.1 GiB; the FP8 table takes 19.1 GiB); no warnings.
- **One request** of 1,024 tokens decoded at 549 tok/s (60 % of the drafts accepted).
- **Two at once** decoded at 363 and 381 tok/s each, drafting in pairs (the build before `dflash2-rows`).
- **The first request again** gave its output exactly (4,174 characters of reasoning and answer).
- **A 13,252-token prompt** prefilled at 4.9k tok/s (first token in 2.7 s): the BF16 dense projections prefill
  slower than Dense8's 8-bit ones (12.3k tok/s on the same prompt).

This was a functional check, not a benchmark.

It serves the OpenAI Chat Completions and Responses APIs and the Anthropic Messages API. The
[Qwen4-35B-A3B guide](https://github.com/Wallawalla47/Infernix/blob/main/docs/qwen4-35b-a3b.md) covers the routes,
reasoning effort, tools, images and video, and conversion.

## Quality

Perplexity on Infernix's perplexity corpus (quick set: one stream per domain, 261,161 scored tokens, 4,096-token
windows at a 2,048-token stride), against this artifact's lossless route (every operation correctly rounded) as the
reference (2026-12-04):

| Artifact, route and n-gram table | Perplexity | KL divergence from the reference | Same top token |
|---|---:|---:|---:|
| this artifact, `--lossless`, FP8 table (the reference) | 4.7157 | | |
| **this artifact, default, `bf16` KV, FP8 table** | **4.7195** | 0.0184 | 94.9 % |
| **this artifact, default, `bf16` KV, BF16 P12 table** | **4.7193** | 0.0189 | 94.9 % |
| Dense8, default, `bf16` KV, FP8 table | 4.7177 | 0.0192 | 94.8 % |
| Dense8, default, `int8` KV, FP8 table | 4.7207 | 0.0193 | 94.8 % |
| Dense8, default, `int8` KV, BF16 P12 table | 4.7186 | 0.0197 | 94.8 % |

The reference was scored with the FP8 table, so the BF16 P12 rows' KL includes the tables' difference. The two tables
score the same on these texts.

## Drafting

One request, greedy, 512 tokens, this artifact, INT8 KV, the BF16 P12 table, RTX 5090, three prompts, each run twice
(2026-12-04, the engine version above):

| Prompt | Plain (`--spec off`) | Recommended (`--spec dflash2 --draft-tokens auto --lm-head-draft`) | Tokens a round |
|---|---:|---:|---:|
| a word problem | 213.0-213.5 tok/s | 845.7-850.8 tok/s | 6.31 |
| Python code | 213.3-213.5 | 617.5-618.2 | 4.22 |
| a quadratic | 213.3-213.7 | 846.0-846.4 | 6.08 |

These prompts are short and predictable; real text accepts fewer drafts and decodes slower. For a request decoding
alone, drafting never changes the output.

## Routes and precision

- **Default:** the routed experts run RadixArk's NVFP4 weights on 16-bit activations; every other projection runs its
  BF16 weights. Requests decoding together draft together: rounds of two to four requests share one DFlash2
  proposal and one verify call (`dflash2-rows`), the drafts per request chosen each round from their calibrated
  probabilities against the rounds' measured cost. Requests are also preempted and replayed under KV pressure,
  and resume the prefix cache at any position. These request-coupling paths are registered ahead of a quality gate,
  so a request's output can depend on the requests beside it. Against the same build without `dflash2-rows`
  (Dense8, INT8 KV, 16 requests of 512 + 256 tokens), two requests at a time finished 5-8 % sooner, three 17 % and four 13-17 %
  (the bit-exact artifact at four sampled: 17 %); rounds of five or more requests decode without drafting.
- **`--reproducible`:** deterministic and request-invariant: a request's output never depends on other requests.
- **`--lossless`:** every operation correctly rounded (text, `--kv-dtype bf16`, no drafter; much slower): the
  output depends only on the request, the artifact and the n-gram table.
- Not supported yet: 4-bit (`--expert-a4-activations`) and 8-bit (`--a8-activations`) expert activations, LoRA
  adapters, `--dynamic-ablation`, tree verification. Rounds of five or more requests decode without drafting.

## What is stored

Converted with Infernix's recipe `qwen4_35b_a3b_nvfp4` (components text, vision, MTP and DFlash2, plus the proposal
head and `--screen-heads`). `python -m tools.flash_next.verify_artifact` compared the artifact with RadixArk's
checkpoint and drafter (2026-12-04):

- **No mismatch:** 10,240 expert records, 1,469 tensors, and a 200,000-row sample of the FP8 n-gram volume.
- **Re-quantized:** only the drafters: the MTP drafter's 788 parameters and the DFlash2 drafter's 46.

| Part | Stored as |
|---|---|
| Routed experts (256 a layer, 40 layers) | RadixArk's NVFP4 codes, E4M3 block scales, FP32 multipliers and activation input scales unchanged, one record per expert |
| Every other tensor of the text model and the vision tower | RadixArk's BF16 and FP32 values unchanged |
| MTP drafter (drafting only) | projections 8-bit (`q8_g32_fp16`), routed experts 4-bit (`q4_g64_fp16`) |
| DFlash2 drafter (drafting only) | MLP NVFP4 on 16-bit activations, other projections 8-bit |
| Proposal head, head screens (drafting only) | the head's rows of the 131,072 most frequent tokens; 2-bit copies of both heads |
| PLE n-gram table | the BF16 P12 volume: Qwen's BF16 rows, every value bit for bit (`ngram_p12 --verify --rows all` decoded all 160,003,584 rows to the BF16 volume's words, which matched Qwen's shards on 2,000,000 sampled rows) |

## Provenance

Converted with `tools.convert` (recipe `qwen4_35b_a3b_nvfp4`, `--components text,vision,mtp,dflash2`,
`--proposal --screen-heads`) from RadixArk's revisions `7d83fac3c8f038eebf69d6373e332853fb5001a7` (NVFP4) and
`cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7` (DFlash2). The `artifact_id` is `91ea31f1cae64f21bd9a04d85b67917e`. The
BF16 P12 volume was written by `tools.flash_next.ngram_bf16` and `tools.flash_next.ngram_p12` from the n-gram table
of Qwen's BF16 checkpoint (revision `849378c8db0d4537b7c6731738147378729d8920`, shards 1-11 and 33); its volume id is
`c68675fd9abcbe938c991d11b106b622`. The conversion report and the artifact's own provenance record the paths of the machine that converted
it.

## License

Qwen4-35B-A3B is licensed under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0) by the Qwen team
(`LICENSE`), and RadixArk publishes its quantization and drafter under the same licence. `NOTICE` lists the changes
made here. The Infernix engine has its own license in its repository.
