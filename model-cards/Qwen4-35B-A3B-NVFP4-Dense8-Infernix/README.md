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

# Qwen4-35B-A3B NVFP4 Dense8 for Infernix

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
holds the FP8 one.

This is the faster and smaller of the two Infernix conversions ("Dense8"). RadixArk's NVFP4 experts and FP8 n-gram
table are kept bit-exact, and the dense projections the checkpoint keeps in BF16 are stored in 8 bits.

> **Bit-exact alternative:**
> [Qwen4-35B-A3B-NVFP4-Infernix](https://huggingface.co/Wallawalla47/Qwen4-35B-A3B-NVFP4-Infernix) keeps every weight
> of the main model and vision tower exactly as RadixArk stores it, and holds the lossless BF16 P12 n-gram table.
> On the prompts below it decoded 213 tok/s plain against this artifact's 272, and 835-853 tok/s drafted on the word
> problem against 977-979, at the same quality (perplexity 4.7195 against 4.7177, BF16 KV). Choose it when every
> weight must be RadixArk's unchanged.

## Files

| File | Bytes | What it is |
|---|---:|---|
| `Qwen4-35B-A3B-NVFP4-Dense8-Infernix.infernix` | 24,018,005,248 | the artifact |
| `Qwen4-35B-A3B-NVFP4-Dense8-Infernix.infernix.conversion.json` | 760,025 | the converter's per-tensor report |
| `Qwen4-35B-A3B-NVFP4-Infernix.ngram` | 20,480,462,848 | the PLE n-gram table in FP8 (RadixArk's), the recommended table for this artifact |
| `config.json` | | not read by Infernix; lets the Hub count downloads |
| `LICENSE`, `NOTICE` | | the Apache License 2.0; the changes made in this conversion |

```text
hf download Wallawalla47/Qwen4-35B-A3B-NVFP4-Dense8-Infernix --local-dir <nvme dir>
```

## PLE n-gram tables

Qwen4-35B-A3B's per-layer embeddings read a 160,003,584-row n-gram table. It is not in the artifact: Infernix reads
it from a volume file in random 4 KiB blocks, given with `--ngram-volume`. Put the volume on an NVMe drive. Two
volumes of the table are published, and either runs either Qwen4-35B-A3B artifact:

| Table | File | Bytes | Where |
|---|---|---:|---|
| **FP8**, one scale for the table: the table RadixArk's checkpoint stores, **recommended for this artifact** | `Qwen4-35B-A3B-NVFP4-Infernix.ngram` | 20,480,462,848 | this repository |
| **BF16 P12**: Qwen's unquantized BF16 table, every value bit for bit, packed losslessly into 12 bits | `Qwen4-35B-A3B-BF16-P12.ngram` | 34,493,411,328 | [Qwen4-35B-A3B-NVFP4-Infernix](https://huggingface.co/Wallawalla47/Qwen4-35B-A3B-NVFP4-Infernix/blob/main/Qwen4-35B-A3B-BF16-P12.ngram) |

```text
hf download Wallawalla47/Qwen4-35B-A3B-NVFP4-Dense8-Infernix Qwen4-35B-A3B-NVFP4-Infernix.ngram --local-dir <nvme dir>
hf download Wallawalla47/Qwen4-35B-A3B-NVFP4-Infernix Qwen4-35B-A3B-BF16-P12.ngram --local-dir <nvme dir>
```

Either table gives this artifact the same quality and speed in my measurements (2026-12-04): perplexity 4.7207 with
the FP8 table and 4.7186 with BF16 P12 (INT8 KV, the quick set in [Quality](#quality)), and drafted decode of 977-979,
800-804 and 998-1,000 tok/s on the three prompts in [Drafting](#drafting) with FP8 against 980-984, 831-834 and 957
with BF16 P12. The tables give slightly different greedy text, so acceptance moves with the prompt either way. The
FP8 table is the smaller download and the one this artifact was converted, verified and measured with; BF16 P12
holds Qwen's original values, and Infernix decodes them exactly: scored with the BF16 P12 volume and with an unpacked BF16 volume, the bit-exact artifact gave the same perplexity to every digit and a KL of 0.

## Requirements

- **GPU:** built and tuned on an NVIDIA RTX 5090 (Blackwell, `sm_120a`, 32 GB). Other cards have not been tested.
- **VRAM:** the weights take 19.4 GiB with every routed expert resident. What is left holds the KV cache:
  `--max-context auto` with `--kv-dtype int8` took 799,552 tokens (8.3 GiB) beside them and the drafters on my card
  ([Run](#run)). `infernix-serve --plan plan.json` reports what fits on your machine.
- **RAM:** Infernix keeps the n-gram table in RAM when it fits: 19.1 GiB for the FP8 table (32.1 GiB for BF16 P12),
  plus the prefix cache's share. With less RAM, or `--ngram-residency volume`, it reads rows from the drive through a cache.
- **Disk:** 24.0 GB for the artifact, plus 20.5 GB for the FP8 n-gram volume on an NVMe drive.
- **Engine:** [Infernix](https://github.com/Wallawalla47/Infernix) at the version above, through its launcher,
  `infernix-serve` or `infernix`. I run it on Windows; the engine also builds on Linux, where I have not run this
  model.

## Run

```bat
infernix-serve.exe Qwen4-35B-A3B-NVFP4-Dense8-Infernix.infernix --ngram-volume <nvme dir>\Qwen4-35B-A3B-NVFP4-Infernix.ngram ^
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

- **Startup:** `--max-context auto` took 799,552 tokens (8.3 GiB of INT8 KV beside 19.9 GiB of weights and drafters);
  no warnings.
- **One request** of 1,024 tokens decoded at 670 tok/s (62 % of the drafts accepted).
- **Two at once** decoded at 426 and 460 tok/s each, drafting in pairs (the build before `dflash2-rows`).
- **The first request again** gave its output exactly (4,183 characters of reasoning and answer).
- **A 13,252-token prompt** prefilled at 12.3k tok/s (first token in 1.1 s).

This was a functional check, not a benchmark.

It serves the OpenAI Chat Completions and Responses APIs and the Anthropic Messages API. The
[Qwen4-35B-A3B guide](https://github.com/Wallawalla47/Infernix/blob/main/docs/qwen4-35b-a3b.md) covers the routes,
reasoning effort, tools, images and video, and conversion.

## Drafting

One request, greedy, 512 tokens, this artifact, INT8 KV, the FP8 n-gram table, RTX 5090, three prompts, each run twice
(2026-12-04, the engine version above):

| Prompt | Plain (`--spec off`) | Recommended (`--spec dflash2 --draft-tokens auto --lm-head-draft`) | Tokens a round |
|---|---:|---:|---:|
| a word problem | 271.8-273.3 tok/s | 977.1-978.5 tok/s | 6.31 |
| Python code | 272.2-272.3 | 799.5-804.2 | 4.69 |
| a quadratic | 272.3-273.2 | 997.6-999.7 | 6.23 |

Earlier the same day, before a fix that made every decode width compute a column alike (which also sped drafting by
up to 5 %), MTP drafting (`--spec mtp --draft-tokens auto`) decoded 409-457 tok/s on these prompts and DFlash2 without
the proposal head 752-911: DFlash2 decodes about twice as fast as MTP, so `--spec auto` takes it. These prompts are
short and predictable; real text accepts fewer drafts and decodes slower. The drafted runs give the plain runs' text
on every prompt.

## Quality

Perplexity on Infernix's perplexity corpus (quick set: one stream per domain, 261,161 scored tokens, 4,096-token
windows at a 2,048-token stride), against the bit-exact artifact's lossless route (every operation correctly rounded)
as the reference (2026-12-04, FP8 n-gram table):

| Artifact and route | Perplexity | KL divergence from the reference | Same top token |
|---|---:|---:|---:|
| bit-exact, `--lossless` (the reference) | 4.7157 | | |
| bit-exact, default, `bf16` KV | 4.7195 | 0.0184 | 94.9 % |
| **this artifact, default, `bf16` KV** | **4.7177** | 0.0192 | 94.8 % |
| **this artifact, default, `int8` KV** | **4.7207** | 0.0193 | 94.8 % |
| this artifact, `--lossless` | 4.7184 | 0.0176 | 95.1 % |

Storing the dense projections in 8 bits cost no measurable quality on these texts. With the BF16 P12 n-gram table in
place of FP8 this artifact scored 4.7186 (`int8` KV), and the bit-exact one 4.7193 (`bf16` KV).

## Routes and precision

- **Default:** the routed experts run RadixArk's NVFP4 weights on 16-bit activations; every other projection runs its
  stored weights on 16-bit activations. Requests decoding together draft together: rounds of two to four requests share one DFlash2
  proposal and one verify call (`dflash2-rows`), the drafts per request chosen each round from their calibrated
  probabilities against the rounds' measured cost. Requests are also preempted and replayed under KV pressure,
  and resume the prefix cache at any position. These request-coupling paths are registered ahead of a quality gate,
  so a request's output can depend on the requests beside it. Against the same build without `dflash2-rows`
  (Dense8, INT8 KV, 16 requests of 512 + 256 tokens), two requests at a time finished 5-8 % sooner, three 17 % and four 13-17 %
  (the bit-exact artifact at four sampled: 17 %); rounds of five or more requests decode without drafting.
- **`--reproducible`:** deterministic and request-invariant: a request's output never depends on other requests.
- **`--lossless`:** every operation correctly rounded (text, `--kv-dtype bf16`, no drafter; much slower).
- Not supported yet: 4-bit (`--expert-a4-activations`) and 8-bit (`--a8-activations`) expert activations, LoRA
  adapters, `--dynamic-ablation`, tree verification. Rounds of five or more requests decode without drafting.

## What is stored

Converted with Infernix's recipe `qwen4_35b_a3b_nvfp4_dense8` (components text, vision, MTP and DFlash2, plus the
proposal head and `--screen-heads`). `python -m tools.flash_next.verify_artifact` compared the artifact with RadixArk's
checkpoint and drafter (2026-12-04):

- **No mismatch:** 10,240 expert records, 944 tensors, and a 200,000-row sample of the n-gram volume.
- **Re-quantized:** 525 text-model parameters (the 8-bit classes below), the MTP drafter's 788 and the DFlash2
  drafter's 46.

| Part | Stored as |
|---|---|
| Routed experts (256 a layer, 40 layers) | RadixArk's NVFP4 codes, E4M3 block scales, FP32 multipliers and activation input scales unchanged, one record per expert |
| GDN input and output projections, QSA output projection, shared experts, hyper-connection mixers, PLE projections, final mixer, output head | 8-bit (`q8_g32_fp16`: one FP16 scale per 32 weights) from RadixArk's BF16 |
| QSA query/gate/key/value/indexer group, routers, token embedding, norms, convolutions, vision tower | RadixArk's BF16 and FP32 values |
| MTP drafter (drafting only) | projections 8-bit, routed experts 4-bit (`q4_g64_fp16`) |
| DFlash2 drafter (drafting only) | MLP NVFP4 on 16-bit activations, other projections 8-bit |
| Proposal head, head screens (drafting only) | the head's rows of the 131,072 most frequent tokens; 2-bit copies of both heads |
| PLE n-gram table | the FP8 volume: RadixArk's rows unchanged |

## Provenance

Converted with `tools.convert` (recipe `qwen4_35b_a3b_nvfp4_dense8`, `--components text,vision,mtp,dflash2`,
`--proposal --screen-heads`) from RadixArk's revisions `7d83fac3c8f038eebf69d6373e332853fb5001a7` (NVFP4) and
`cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7` (DFlash2). The `artifact_id` is `ad00e148e6074467973006b2f8b00442`. The
conversion report and the artifact's own provenance record the paths of the machine that converted it.

## License

Qwen4-35B-A3B is licensed under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0) by the Qwen team
(`LICENSE`), and RadixArk publishes its quantization and drafter under the same licence. `NOTICE` lists the changes
made here. The Infernix engine has its own license in its repository.
