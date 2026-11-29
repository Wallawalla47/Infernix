<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/infernix-logo-dark.svg">
    <img src="docs/assets/infernix-logo-light.svg" alt="Infernix" width="200">
  </picture>
</h1>

> **AI disclaimer:** everything added since the fork from NInfer, including most of this README, was
> written with AI (mostly Claude Opus 5.5 and Qwen3.8-27B running on Infernix). It is likely to be
> neither complete nor entirely accurate. This is hobby development.

Infernix is a C++/CUDA inference engine that serves Qwen models and Thinking Machines' Inkling 2 Mini on one NVIDIA RTX 5090. It began as a fork of [NInfer](https://github.com/Neroued/ninfer) by
[Neroued](https://github.com/Neroued) and reads NInfer's `.ninfer` artifacts as well as its own
`.infernix` files.

## Headline results

One RTX 5090 on PCIe Gen5 x8, 2026-11-27/28. Every engine ran its latest release, natively on Windows,
with its own recommended settings and drafter and the same 84 GiB RAM budget; in the agentic replay every
engine also had the same system RAM for itself and its prompt cache. **Context**: one request, ~8K to
~250K tokens. **Replay**: an agentic coding workload, two requests at a time. Full tables and methods:
[Benchmarks](#benchmarks).

**Speed without precision shortcuts.** Infernix keeps every activation at the precision the checkpoint
specifies (16 bits where the others round to 8), runs every routed expert and computes every logit of the
output head. On NVIDIA's NVFP4 weights it reaches the first token 1.2-1.5× sooner than Strata and Basalt and
finishes the agentic workload 22 % sooner than Basalt and 57 % sooner than Strata, though Basalt decodes 16 %
faster on short contexts. On the IQ3_S GGUF Basalt, which computes with fewer bits there (8-bit activations,
an 8-bit copy of the hyper-connection matrices, logits from a 2-bit copy of the head), decodes 1.2-1.6× as
fast, and Infernix takes 10 % longer over the replay on average while reaching its first tokens 43 % sooner.
llama.cpp, on the same GGUF with its experts in RAM, takes 4.1-4.5 times as long as either. On the 27B
Infernix finishes the agentic workload in half the time NInfer takes on the same artifact, and level with
Ignis on its own conversion, whose shipped defaults compute the KV cache and prompt attention with fewer
bits. Measured quality on IQ3_S, FP4-Local and the 27B, against the exact model: [Quality](#quality)
(NVIDIA's NVFP4 weights not yet).

| Infernix vs | First token | Decode | Replay: mean first token | Replay: wall time |
|---|---|---|---|---|
| **Qwen3.8-Flash-Next, NVIDIA's NVFP4 weights** | | | | |
| [Strata](https://github.com/Niko1221/Strata) v0.2.22 | 1.3-1.5× sooner | +4-11 % | 2.6 s vs 12.6 s | 5.0 vs 11.6 min |
| [Basalt](https://github.com/jesdga95/basalt) v0.5.7 | 1.2-1.4× sooner¹ | Basalt 16 % faster at 8K, level from 128K | 2.6 s vs 5.7 s | 5.0 vs 6.4 min |
| **Qwen3.8-Flash-Next, ISTA-DASLab's IQ3_S GGUF** | | | | |
| Strata v0.2.22 | 1.3× sooner at 8K, Strata 4-6 % sooner from 128K | −4 to +1 % | 2.4 s vs 10.1 s | 4.8 vs 9.1 min |
| Basalt v0.5.7 | level at 8K, Basalt 1.25-1.3× sooner from 128K² | Basalt 1.2-1.6× faster² | 2.4 s vs 4.2 s | Basalt sooner: 4.4 vs 4.8 min² |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) b12810 | 5.5-6× sooner | 4.6-7× faster | 2.4 s vs 13.3 s | 4.8 vs 19.9 min |
| **Qwen3.8-27B** | | | | |
| [NInfer](https://github.com/Neroued/ninfer) `40dec5ff3` (the same NVFP4 artifact) | 13 % sooner at 8K, 1.8-2.5× from 128K | +14-48 % (own drafters), +1-2 % without | 1.7 s vs 4.6 s | 11.3 vs 22.5 min |
| [Ignis](https://github.com/gpillon/ignis) v0.11.1 (its own NVFP4 conversion)³ | Ignis 8 % sooner at 8K, 1.3× from 128K | −3 % at 8K, +2-10 % from 128K | 1.7 s vs 2.4 s | level: 11.3 vs 11.4 min |

1. Basalt reads its n-gram table from the SSD here (`ple-io direct`): in RAM it does not fit beside its
   experts. With its experts at 8 bits as Strata and Basalt run them in decode (`--a8-activations`),
   Infernix runs as many or more decode rounds a second as Basalt, but reads long prompts 33-34 % slower
   than at its default: 5.5 min in the replay.
2. All four hold the GGUF's weights as published, but Strata, Basalt and llama.cpp compute their matrix
   multiplies with **8-bit activations**, and Basalt also reads the BF16 hyper-connection matrices from an
   **8-bit copy** and takes its logits from a **2-bit copy** of the output head (the best 64 rescored
   exactly); Infernix keeps 16-bit activations, the BF16 matrices and the GGUF's head. At 8 bits
   (`--a8-activations`) Infernix reads prompts within 7 % of Basalt and finishes the replay in 4.1 min;
   Basalt still decodes 1.2-1.5× as fast.
3. Ignis reads only NInfer's older container format, so it ran its own conversion, at its shipped
   defaults: an `hq-e8-2b` KV cache, FP8 weights outside the NVFP4 layers and FP8 attention in prompts,
   where Infernix and NInfer keep INT8 KV and 16-bit attention. Its quality was not measured.

### Activation precision

Infernix computes each model at the activation precision its checkpoint specifies; options change
it:

| Weights | Default | Options |
|---|---|---|
| NVIDIA NVFP4 Flash-Next (Dense8 and the bit-exact conversion) | Routed experts **4-bit** (W4A4 with NVIDIA's calibrated scales), because NVIDIA's checkpoint specifies it; everything else 16-bit | `--a8-activations`: experts 8-bit. `--a16-activations`: experts 16-bit on the stored 4-bit weights |
| NVIDIA FP4-Local Flash-Next (and Huihui's abliterated FP4-Local) | 16-bit, as NVIDIA serves it | `--expert-a4-activations`: experts 4-bit. `--a8-activations`: experts 8-bit |
| NVIDIA NVFP4-QAD Flash-Next (Dense8 and the bit-exact conversion) | Routed and shared experts **4-bit** (W4A4 with NVIDIA's scales), as NVIDIA serves it; MXFP8 projections and everything else 16-bit | `--a16-activations`: experts 16-bit (perplexity 3.4138 against 3.4422, decode within 1 %). `--a8-activations`: experts 8-bit (3.4139 on the default route, with `expert-a4-residual`) |
| Uncensored NVFP4 Flash-Next | 16-bit (weight-only NVFP4 experts) | `--a8-activations`: experts 8-bit |
| IQ3_S GGUF Flash-Next | 16-bit everywhere | `--a8-activations`: dense projections and experts 8-bit, as Strata and Basalt |
| Qwen3.8-27B NVFP4 | Prompts **4-bit** at the NVFP4 layers and **8-bit** at the FP8 ones, as the artifact specifies (NInfer the same); decode and verification 16-bit (wide rounds of several requests: the MLP two-term 4-bit residual, fast path batched-a4-residual-decode). NVIDIA's NVFP4-QAD bit-exact conversion: the same, with NVIDIA's calibrated input scales (W4A4 and static W8A8, as NVIDIA serves it) | `--a16-activations`: 16-bit everywhere. `--a8-activations`: every NVFP4 and FP8 projection 8-bit at every width, for precision comparisons. On the NVFP4-QAD conversion (RTX 5090, INT8 KV): prompts 3.9x slower than the default and 1.3x faster than `--a16-activations` (pp16384 15.5K / 3.96K / 3.0K tok/s, each with its fast paths), plain decode 5 % slower (85.7 against 90.2 tok/s) |
| Inkling 2 Mini | Routed experts **4-bit** at the NVFP4 layers (the checkpoint's four-over-six rule) and **8-bit** at the MXFP8 layers, as the model was trained; everything else 16-bit | `--a16-activations`: experts 16-bit. `--a8-activations` (approximate, implies `--q8-weights`): the NVFP4 experts, attention projections and head 8-bit; the MXFP8 experts keep their 8-bit arithmetic, the message gates and router 16-bit |

On NVIDIA's NVFP4 weights Strata and Basalt run the experts at 8 bits in decode, and Basalt every other
quantized projection too ([what each engine computes](#qwen38-flash-next-nvfp4-infernix-vs-strata-and-basalt)).
The options on Dense8 (RTX 5090, one request; 2026-11-27):

| Experts' activations | First token at ~8K / ~128K / ~250K | Decode rounds a second | Agentic replay |
|---|---|---|---|
| 4-bit (default) | 1.9 / 12.2 / 24.5 s | 81 / 75 / 57 | 5.0 min |
| 8-bit, `--a8-activations` | 5 % sooner / 34 % / 33 % later | 1-9 % more | decode level, uncached prompts 18 % slower: 5.5 min |
| 16-bit, `--a16-activations` | level / 41 % / 40 % later | level to 8 % more | not run |

Only the 4-bit route reads prompts on the RTX 5090's FP4 tensor cores, which makes it the fastest
for agents. Both options change the output; their quality is not measured yet.

## Why Infernix

### Qwen3.8-Flash-Next on one RTX 5090

The 24,576 routed experts (63 GiB at NVFP4) live in pinned RAM, the hot ones cached in VRAM; each
layer's misses are split between the CPU and the PCIe link, and the 52 GB n-gram table is read from
NVMe.

- **Soonest first token** on NVIDIA's NVFP4 weights: 1.2-1.5× sooner than Strata and Basalt from 8K to
  250K tokens; 22-57 % less wall time than either in an agentic replay
  ([benchmarks](#qwen38-flash-next-nvfp4-infernix-vs-strata-and-basalt)).
- **Activations as the checkpoint specifies**: 16-bit wherever it keeps BF16 (all of them on GGUF),
  where Strata and Basalt use 8 bits ([activation precision](#activation-precision)).
- **DFlash2 drafting** with Inco AI's drafter
  ([Qwen3.8-Flash-Next-DFlash2-Infernix](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-DFlash2-Infernix),
  776 MB, any conversion): 5-17 % faster than MTP at one request
  ([benchmarks](#qwen38-flash-next-dflash2-against-mtp)).
- **Long context**: 262K tokens natively, 1M with YaRN; a 250K prompt prefills in about 24 s.
- **Less RAM than the model?** An SSD expert tier reads what does not fit.
- **Uncensored too**:
  [Qwen3.8-Flash-Next-Uncensored-NVFP4-Infernix](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-Uncensored-NVFP4-Infernix)
  keeps orcarouter's abliterated NVFP4 experts and FP8 projections bit-exact (perplexity 4.772), and
  [Huihui-Qwen3.8-Flash-Next-abliterated-FP4-Local-Infernix](https://huggingface.co/Wallawalla47/Huihui-Qwen3.8-Flash-Next-abliterated-FP4-Local-Infernix)
  NVIDIA FP4-Local with Huihui's abliteration, every weight bit-exact (perplexity 3.4939 against
  FP4-Local's 3.4865).

Setup and tuning: the [Qwen3.8-Flash-Next guide](docs/qwen3_8-flash-next.md).

### Qwen3.8-27B: faster prefill and decode

Against NInfer on the same artifact and Ignis on its own conversion
([benchmarks](#qwen38-27b-infernix-vs-ninfer-and-ignis)):

- **Hybrid prefix cache** for Qwen's linear-attention layers (64-token KV blocks, recurrent-state
  snapshots, GPU, RAM and file tiers): in an agentic replay it serves 91 % of the prompt tokens (NInfer
  the same, Ignis 86 %), and the median first token comes 50-66 % sooner than Ignis's and NInfer's.
- **Faster prefill**: 1.8-2.5× NInfer's on long prompts (Ignis, which computes prompt attention in FP8,
  is 1.3× faster still from 128K).
- **Faster decode**: DFlash2 with n-gram copy drafts, 14-48 % ahead of NInfer's MTP from 8K to 230K
  (2.1× in the replay) and level with Ignis's DFlash2; draft trees (`--draft-tree-nodes`) are an option
  on top.
- **DSpine drafting** with Tencent's drafter
  ([in the QAD artifact's repo](https://huggingface.co/Wallawalla47/Qwen3.8-27B-NVIDIA-NVFP4-QAD-Infernix-Exact/tree/main/drafter),
  1.53 GiB, any 27B NVFP4 artifact) for long agent and coding sessions: at one request it decodes
  12-17 % faster than DFlash2 on code and 0-4 % on sampled prose; with two to eight decoding together,
  2-8 % faster on code and −2 to +10 % on sampled prose; on short chats 5-6 % slower
  ([benchmarks](#qwen38-27b-dspine-against-dflash2)).
- **Smaller KV**: `k4v2` and `vq2` hold 2.7 and 4 times the context of INT8.

### Inkling 2 Mini on one RTX 5090

Thinking Machines' looped 24-layer model (48 layer visits a token), resident in VRAM:

- **The checkpoint's weights, bit-exact**, computed by default in the arithmetic the model was trained
  with: NVFP4 experts on 4-bit four-over-six activations, MXFP8 experts on 8-bit activations.
- **Optional 8-bit routes**: `--a8-activations` runs the NVFP4 experts, attention projections and head on
  8 bits, and `--q8-weights` makes only the attention projections and head 8-bit weights, leaving about
  770 MiB more VRAM for the KV cache. Both change the output slightly
  ([measured quality](docs/inkling2-mini.md#routes-and-precision)).
- **DSpark drafting** with the model's own drafter, or **DFlash2 drafting** with incoai's drafter as a companion
  artifact (faster than DSpark on short prompts, slower on long contexts and in agentic use, and 10 % more KV
  capacity: [measured](docs/inkling2-mini.md#speed-and-memory-against-dspark); download it from the repository's
  [`drafter`](https://huggingface.co/wallawalla47/Inkling-2-Mini-Infernix/tree/main/drafter) folder), each with an optional shortlist
  (`--lm-head-draft`) built from a token ranking I measured with Inkling itself. Verification decides every
  token, so the output does not change.
- **Images, one to eight lanes, every KV format, the prefix cache** and the lossless route. With
  `--kv-dtype int8` (recommended) the 40 sliding-window visits store their windows in 8 bits as well.
- **Not yet**: video, assistant prefill, n-gram drafting and `/v1/decide`'s generated number types
  ([the full list](docs/inkling2-mini.md#not-supported-yet)).

Download: [wallawalla47/Inkling-2-Mini-Infernix](https://huggingface.co/wallawalla47/Inkling-2-Mini-Infernix).
Setup, limits and options: the [Inkling 2 Mini guide](docs/inkling2-mini.md).

### Built for agents

- **APIs**: OpenAI Chat Completions and Responses, Anthropic Messages and streaming, with the options
  Claude Code, Qwen Code, Codex, Zed and GitHub Copilot send.
- **Tool calling**: the XML forms agents emit, recovery of broken calls (`--tolerant-tool-calls`),
  and deferred tools (`defer_loading`, regex/BM25 tool search, `tool_reference`) that keep large MCP
  catalogs out of the prompt.
- **Constrained decoding**: JSON object and Schema, strict tool arguments, GBNF, regex and choice
  grammars, with every model and drafter.
- **Thinking control**: budgets with a wrap-up message, effort levels and a repetition guard
  (`--reasoning-loop`).
- **Concurrency and resilience**: one to eight requests share one KV pool, with preemption under memory
  pressure (on Inkling 2 Mini a paused request's output stays bit for bit the same); the prefix cache
  persists across restarts; a failed Flash-Next expert read fails only the requests running then.
- **`/v1/decide`**: decisions from token probabilities (yes/no, choice, score, number, scalar, point
  and box). Questions queue and prefill ahead of generating requests, within a bound, and
  `--decision-lanes N` reserves lanes for them so they need not wait for a generation to finish.

### And also

- **Speculative decoding**: MTP, DFlash, DFlash2 (Inkling 2 Mini's as a companion artifact), DSpine
  (Qwen3.8-27B), DSpark (Inkling 2 Mini) and n-gram drafting with exact sampling, on by default with the
  drafter measured fastest for each model (`--spec auto`; DSpine runs only when named, `--spec dspine
  --draft-model FILE`).
- **KV formats**: `int8`, `bf16`, `fp8`, `nvfp4`, `k8v4`, `vq2` and `k4v2`.
- **Vision**: images and video (Inkling 2 Mini: images only); the vision encoder can stay in system
  RAM.
- **Documents**: PDFs (page text, and page images with vision, read with PDFium), plain-text documents and
  search results, with Anthropic citations
  ([serving](docs/serving.md#documents-pdfs-and-citations)).
- **Conversion**: Hugging Face, NVIDIA ModelOpt, Quasar and GGUF sources; Q4-Q8, FP8, NVFP4 and
  mixed recipes.
- **LoRA adapters**: `--lora` applies a Hugging Face PEFT adapter to the Qwen3.8-27B and Inkling 2 artifacts at runtime,
  read from its own files ([LoRA adapters](docs/lora.md)).
- **Windows and Linux**: native MSVC and GCC builds, WSL2 included.

## Benchmarks

RTX 5090 (32 GB) on **PCIe Gen5 x8**, Core i9-13900K, 96 GB DDR5, Windows 11; Gen5 x16 reads
Flash-Next's prompts up to twice as fast ([measured](#pcie-gen5-x8-against-x16)). TTFT: time to the
first token; bold: best in its row. Methods and every engine's settings are at the end of each
section and [below](#how-the-benchmarks-were-run).

### Qwen3.8-Flash-Next NVFP4: Infernix vs Strata and Basalt

Infernix runs the [Dense8 conversion](#models) of NVIDIA's checkpoint with Inco AI's DFlash2 drafter;
Strata and Basalt run NVIDIA's checkpoint as their own packs (Basalt's DQ8 pack: dense layers 8-bit,
as in Dense8) with the model's MTP drafter.

**Context length** (one request):

| Context | TTFT: Infernix | Strata | Basalt | Decode tok/s: Infernix | Strata | Basalt |
|---|---:|---:|---:|---:|---:|---:|
| ~8K | **1.91 s** | 2.89 s | 2.68 s | 184 | 176 | **214** |
| ~128K | **12.21 s** | 15.90 s | 15.40 s | 178 | 161 | **179** |
| ~250K | **24.47 s** | 31.30 s | 29.97 s | **204** | 186 | 202 |

Decode rounds a second (the engine's speed, whatever the drafts let through): Infernix 81 / 75 / 57,
Strata 69 / 65 / 61, Basalt 65 / 75 / 57. At ~250K Strata runs the most rounds; Infernix's higher
tok/s there comes from accepting more tokens a round.

**Agentic replay** (two requests at a time, three seeds, the same system RAM for every engine):

| Metric | Strata | Basalt | Infernix | Infernix 8-bit experts† | Infernix vs Strata | vs Basalt |
|---|---:|---:|---:|---:|---:|---:|
| Mean TTFT | 12.6 s (12.1-13.5) | 5.7 s (5.4-5.9) | **2.6 s** (2.3-2.8) | 3.1 s (3.0-3.2) | −80 % | −54 % |
| Median TTFT | 8.58 s | 3.12 s | **1.58 s** | 1.82 s | −81 % | −49 % |
| 90th-percentile TTFT | 27.2 s | 13.4 s | **6.8 s** | 8.3 s | −75 % | −49 % |
| Mean TTFT, new long prompts | 11.9 s | 9.0 s | **6.0 s** | 7.7 s | −48 % | −31 % |
| Prompt tokens from cache | 39.0 % | 83.5 % | **84.6 %** | 84.4 % | +45.6 pt | +1.2 pt |
| Prefill tok/s, no cache hit | 5,274 | 6,330 | **8,085-8,213** | 6,594 | +56 % | +28 % |
| Output tok/s, one request | 117 (113-120) | **187** (175-196) | 175 (167-180) | 178 (177-178) | +50 % | −6 % |
| Output tok/s, batched | 67 | 142 | **169** (168-169) | 168 (160-174) | 2.5× | +19 % |
| Decode rounds/s, one request | 52.3 | **75.6** | 65.6 | 68.8 | +26 % | −13 % |
| Tokens per round | 2.24 | 2.47 | **2.68** | 2.59 | +20 % | +9 % |
| Wall time | 11.6 min (11.0-12.4) | 6.4 min (5.9-7.0) | **5.0 min** (4.6-5.4) | 5.5 min (5.2-5.8) | −57 % | −22 % |

Bold and the comparison columns are the engines' defaults. † `--a8-activations`: the routed experts at
8 bits, as Strata and Basalt run them in decode (every other activation stays 16-bit). Against Basalt
it reaches the first token 46 % sooner on average, decodes 5 % slower at one request and 18 % faster
batched, and finishes 14 % sooner; against Infernix's default its uncached prompts read 18 % slower and
it finishes 10 % later.

- **First tokens**: the prefix cache reuses what the others re-read (whole prompts re-prefilled on
  continuing turns per seed: Strata 14-21 of 41, Basalt 0, Infernix 0). Basalt reads its n-gram table
  from the SSD here (`ple-io direct`: in RAM it does not fit beside its experts).
- **Decode**: Basalt's engine runs 15 % more rounds a second at one request, where Infernix decodes 6 %
  slower; Infernix accepts more drafts a round and leads by 19 % while two requests decode.

**What each engine computes** (from each engine's documentation and source; not switchable unless noted):

| | Infernix (Dense8) | Strata v0.2.22 | Basalt v0.5.7 (DQ8) |
|---|---|---|---|
| Routed experts' activations (4-bit in the checkpoint) | 4-bit with NVIDIA's calibrated scales, as the checkpoint specifies (8 or 16 by option) | 8-bit in decode; 4-bit in prompts (its default on an RTX 5090; `STRATA_PREFILL_NVFP4=w4a8` makes them 8-bit) | 8-bit in decode and prompt chunks under 1,024 tokens; 4-bit in longer chunks |
| Other activations (BF16 in the checkpoint) | 16-bit | 16-bit for the routers, gates, indexer, n-gram and hyper-connection projections; 8-bit into its 8-bit dense projections (from its kernels; not documented) | **8-bit** into every quantized projection in decode; 16-bit in prompts |
| Dense layers (BF16 in the checkpoint) | 8-bit (the bit-exact conversion keeps BF16) | 8-bit | 8-bit |
| Hyper-connection mixers (BF16 in the checkpoint) | 8-bit weights, 16-bit activations (bit-exact: BF16) | BF16 | an **8-bit copy** |
| Output head (BF16 in the checkpoint) | 8-bit, every logit computed | 8-bit, every logit computed | 8-bit, screened (exact by Basalt's proof) |
| n-gram table (FP8 in the checkpoint) | FP8 | FP8 | re-rounded to 8-bit |

None of these engines has a default here below the checkpoint's precision that could be turned off
(Strata's 4-bit prompt experts are the checkpoint's own precision, as Infernix's are). Quality (KL
divergence against an exact reference) is measured on IQ3_S, FP4-Local and the 27B in
[Quality](#quality), not yet on these NVFP4 weights.

**Context length with 8-bit or 16-bit expert activations** (options; the comparison above is the
default):

| Infernix | TTFT ~8K / ~128K / ~250K | Decode tok/s | Decode rounds/s |
|---|---:|---:|---:|
| 4-bit experts (default) | 1.91 / 12.21 / 24.47 s | 184 / 178 / 204 | 81 / 75 / 57 |
| `--a8-activations` | 1.81 / 16.37 / 32.59 s | 191 / 186 / 261 | 87 / 76 / 63 |
| `--a16-activations` | 1.89 / 17.20 / 34.15 s | 202 / 192 / 269 | 82 / 75 / 62 |
| Basalt (as above) | 2.68 / 15.40 / 29.97 s | 214 / 179 / 202 | 65 / 75 / 57 |

At 8 bits Infernix runs as many or more decode rounds a second as Basalt, but reads long prompts 33-34 %
slower than at its default, later than Basalt from ~128K. Its tok/s at ~250K rises more than its rounds
(261 against 204) because its text and drafts differ. The 4-bit default stays the faster choice for
agents (replay 5.0 against 5.5 min).

*Settings*: Infernix `--spec auto` (DFlash2 with the drafter), draft length auto, `--lm-head-draft`,
`--vram-past-budget`. Strata: its setup's configuration for this PC (`--spec 4 --spec-min-p 0.5`, its
MTP, `--kv-resident 32768`, `--pool-workers 15`, KV streaming) and `--batch-mtp` in the two-request
replay. Basalt: its DQ8 pack, MTP windows of 8, n-gram table on the SSD. Basalt loads its model during
its first request; every session starts with an uncounted warm-up.

### Qwen3.8-Flash-Next IQ3_S: Infernix vs Strata, Basalt and llama.cpp

All four run ISTA-DASLab's GSQ-RCO `IQ3_S` GGUF: Infernix its [bit-exact conversion](#models) with the
DFlash2 drafter, Strata and llama.cpp the GGUF itself, Basalt its IQ3_S pack.

**Context length** (one request):

| Context | TTFT: Infernix | Strata | Basalt | llama.cpp | Decode tok/s: Infernix | Strata | Basalt | llama.cpp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ~8K | 1.31 s | 1.67 s | **1.30 s** | 7.15 s | 226 | 224 | **362** | 46 |
| ~128K | 17.86 s | 16.84 s | **13.74 s** | 107.50 s | 193 | 191 | **305** | 42 |
| ~250K | 35.59 s | 34.16 s | **28.50 s** | 217.18 s | 263 | 273 | **326** | 37 |

Decode rounds a second: Infernix 89 / 88 / 68, Strata 96 / 93 / 68, Basalt 130 / 123 / 103. Basalt
decodes 1.2-1.6× as fast as Infernix and reads long prompts 1.25-1.3× as fast; Strata reads them 4-6 %
faster than Infernix from ~128K. llama.cpp keeps the experts in RAM behind a 14 GiB MoE cache in VRAM
and copies each miss over the link (its tuner put no share of them on the CPU): 5.5-6× slower to the
first token and 4.6-7× slower to decode.

**Agentic replay: Infernix, Basalt, llama.cpp and Strata on one GGUF** (two requests at a time, three seeds,
the same system RAM for every engine):

| Metric | Strata | Basalt | llama.cpp | Infernix | Infernix 8-bit† | vs Strata | vs Basalt | vs llama.cpp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Mean TTFT | 10.1 s (9.3-11.6) | 4.2 s (3.6-4.5) | 13.3 s (12.6-14.2) | **2.4 s** (2.0-2.7) | 2.1 s (2.0-2.4) | −76 % | −43 % | −82 % |
| Median TTFT | 8.46 s | 2.37 s | 5.99 s | **1.33 s** | 1.19 s | −83 % | −42 % | −78 % |
| 90th-percentile TTFT | 22.2 s | 10.3 s | 37.1 s | **5.5 s** | 5.2 s | −75 % | −43 % | −85 % |
| Mean TTFT, new long prompts | 12.4 s | 8.2 s | 48.7 s | **7.3 s** | 5.9 s | −37 % | −8 % | −85 % |
| Prompt tokens from cache | 49.7 % | 76.7 % | 83.8 % | **84.4 %** | 84.7 % | +34.7 pt | +7.7 pt | +0.6 pt |
| Prefill tok/s, no cache hit | 6,268 | **8,551-8,593** | 960 | 6,935-7,028 | 8,260 | +14 % | −19 % | 7.2× |
| Output tok/s, one request | 171 (163-180) | **307** (302-310) | 48 (47-49) | 190 (183-194) | 214 (208-222) | +11 % | −38 % | 4.0× |
| Output tok/s, batched | 97 | **239** | 41 | 185 (178-193) | 203 (191-212) | +91 % | −22 % | 4.5× |
| Decode rounds/s, one request | 74.5 | **126.4** | 47.7 | 71.2 | 83.4 | −4 % | −44 % | +49 % |
| Tokens per round | 2.30 | 2.43 | 1.01 | **2.67** | 2.58 | +16 % | +10 % | 2.6× |
| Wall time | 9.1 min (8.8-9.4) | **4.4 min** (3.8-4.7) | 19.9 min (18.3-21.0) | 4.8 min (4.0-5.2) | 4.1 min (3.8-4.5) | −48 % | +10 % | −76 % |

Bold and the comparison columns are the engines' defaults. † `--a8-activations`: every matrix multiply's
activations at 8 bits, as the others compute them; against Basalt it reaches the first token 48 % sooner,
decodes 30 % slower at one request and 15 % slower batched, and finishes 6 % sooner on average (−19 to +17 %
by seed).

- **First tokens**: Infernix's prefix cache served 84 % of the prompt tokens and re-read no whole prompt;
  Basalt served 77 % (two of 41 main-session turns re-prefilled whole), Strata 50 % (ten). llama.cpp's prompt
  cache served nearly as much as Infernix's, but it prefills the rest at about 960 tok/s with the experts
  in RAM, so its new long prompts take 49 s on average.
- **Decode**: Basalt's engine runs 1.8× Infernix's rounds a second with its 8-bit arithmetic; Infernix decodes
  38 % slower at one request and 22 % slower batched, and takes 10 % longer over the workload on average. That
  last moves with how much text each run sampled (seed 42: Basalt wrote 30K tokens, Infernix 42K; −15 to +35 %
  by seed). llama.cpp's n-gram self-speculation accepted almost nothing here (1.01 tokens a round).
- **Seeds**: Infernix's seed 42 ran on the release (`97c216b9`); on its candidate one request of that seed was
  refused (HTTP 503, the KV pool defect the release fixes). Seeds 43 and 44 are the candidate's.

**What each engine computes** (not switchable unless noted). All four hold the GGUF's weights as
published (Basalt's pack copies them byte for byte); the differences are in what they compute:

| | Infernix | Strata v0.2.22 | Basalt v0.5.7 | llama.cpp b12810 |
|---|---|---|---|---|
| Activations in matrix multiplies | 16-bit (8 by option) | **8-bit** | **8-bit** in decode; in prompts the experts 8-bit, dense 16-bit | **8-bit** (its quantized kernels round them to Q8_1) |
| Hyper-connection matrices (BF16 in the GGUF) | BF16 | BF16 (8-bit by option) | an **8-bit copy** | BF16 |
| Experts that run | every routed expert | every routed expert (route tail skip off by default since v0.2.17) | every routed expert | every routed expert |
| Output head (Q6_K in the GGUF) | the GGUF's, every logit | the GGUF's, every logit | logits from a **2-bit copy**, the best 64 rescored exactly (+1.5 % KL divergence by Basalt's measure) | the GGUF's, every logit |

The 8-bit activations of Strata, Basalt and llama.cpp cannot be turned off.

**Infernix with 8-bit activations** (`--a8-activations`, the others' arithmetic; an option, not the
comparison above):

| | TTFT ~8K / ~128K / ~250K | Decode tok/s | Decode rounds/s |
|---|---:|---:|---:|
| Infernix (16-bit, default) | 1.31 / 17.86 / 35.59 s | 226 / 193 / 263 | 89 / 88 / 68 |
| Infernix `--a8-activations` | 1.22 / 14.64 / 29.06 s | 248 / 233 / 263 | 100 / 101 / 79 |
| Basalt (as above) | 1.30 / 13.74 / 28.50 s | 362 / 305 / 326 | 130 / 123 / 103 |

At the same 8 bits Infernix reads prompts within 7 % of Basalt; Basalt still decodes 1.2-1.5× as fast.

*Settings*: Infernix as on NVFP4, its IQ4_NL n-gram table on the SSD. Strata: its setup's
`--spec 4 --spec-min-p 0.5 --pool-workers 15`, every expert in RAM, `--prefill auto`, and `--batch-mtp`
in the replay. Basalt: n-gram table in RAM. llama.cpp: `llama-server` with the experts in RAM (`-cmoe`)
behind a 14 GiB MoE cache in VRAM (`--moe-cache-mib 14336`, from its own MoE-cache tuner), Q8_0 KV,
flash attention, `-b`/`-ub 4096` (its fastest prompt batch that fits: 8192 ran out of memory) and its
n-gram self-speculation (`--spec-type ngram-mod`, n-match 24, drafts of 48-64: the GGUF has no MTP layer
and Inco AI's DFlash2 drafter does not run on this model in llama.cpp yet); two slots sharing one
262,144-token KV cache (`-np 2 -kvu`) in the replay.

### Qwen3.8-Flash-Next: DFlash2 against MTP

Decode tok/s at one request (two runs of each drafter in ABBA order; repeats within 4 %, 5 % for Dense8's greedy
code with MTP, whose two runs wrote different texts, below):

| Conversion | Text | Plain | MTP | **DFlash2** | DFlash2 vs MTP |
|---|---|---:|---:|---:|---:|
| NVIDIA Dense8 | code, greedy | 132 | 210 | **236** | +12 % |
| NVIDIA Dense8 | code, sampled | | 190 | **216** | +14 % |
| NVIDIA Dense8 | docs, greedy | 129 | 178 | **186** | +5 % |
| NVIDIA Dense8 | docs, sampled | 128 | 161 | **176** | +9 % |
| GSQ-RCO IQ3_S | code, greedy | 127 | 247 | **287** | +16 % |
| GSQ-RCO IQ3_S | docs, greedy | | 196 | **216** | +10 % |
| GSQ-RCO IQ3_S | docs, sampled | | 171 | **201** | +17 % |

DFlash2 drafts seven tokens in one pass with a probability for each, and `auto` verifies only those
worth their cost in expert misses. Its cache holds about as many experts as MTP's (Dense8 9,257 against
9,166; IQ3_S 12,720 against 12,816). On IQ3_S greedy output is the same with either drafter. On Dense8 the
default route's fast paths let the text move with the verify windows and timing: the two drafters' greedy
texts differ, and so did the two MTP runs on code (3.48 and 3.41 tokens a round), so those rows compare
somewhat different texts (`--reproducible` fixes the text). Sampling keeps its distribution.

*Settings*: both `--draft-tokens auto --lm-head-draft`, with `--spec mtp` or `--spec dflash2
--draft-model FILE`. 24 prompts of 1,280 tokens from Infernix's sources (code) and Markdown docs at
`08dda308`, each continued for 384 tokens, greedy or sampled (temperature 1.0, top-k 20, top-p 0.95);
INT8 KV; `infernix_decode_quality_gen` of the release (2026-11-28), every run from the same starting expert
cache. Dense8's greedy code ran again after a discarded warm-up run: in the first session it ran while the
previous runs' memory was still being freed (62-74 GiB free at its starts, 81-85 later), and both drafters ran
6-8 % slower (MTP 197, DFlash2 218).

### Qwen3.8-27B: Infernix vs NInfer and Ignis

Infernix and NInfer serve NInfer's [Qwen3.8-27B-nvfp4-NInfer](https://huggingface.co/neroued/Qwen3.8-27B-nvfp4-NInfer),
so both compute the same arithmetic (4-bit activations at its NVFP4 layers in prompts, as the artifact
specifies), each with its own recommended drafter. Ignis\* reads only NInfer's older container format, so it
runs its own conversion ([gpillon/Qwen3.8-27B-nvfp4full-dflash2-NInfer](https://huggingface.co/gpillon/Qwen3.8-27B-nvfp4full-dflash2-NInfer))
at its shipped defaults.

**Context length** (one request):

| Context | TTFT: Infernix | NInfer | Ignis\* | Drafting tok/s: Infernix | NInfer | Ignis\* | No drafting tok/s: Infernix | NInfer | Ignis\* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ~8K | 0.61 s | 0.70 s | **0.56 s** | 220 | 179 | **227** | 76 | 75 | **90** |
| ~128K | 17.90 s | 31.76 s | **14.07 s** | **194** | 170 | 176 | 64 | 63 | **65** |
| ~230K | 46.10 s | 114.52 s | **34.91 s** | **187** | 126 | 184 | **57** | 56 | 53 |

Against NInfer on the same artifact Infernix reads long prompts 1.8-2.5× as fast and decodes 14-48 % faster
with drafting (up to ~128K both engines run the same decode rounds a second, 63 and 53: the lead is its
drafter; at ~230K 47 against 41); without drafting the two are within 2 %. Ignis reaches the first token
sooner at every length (1.3× at ~128K and ~230K) and decodes 18 % faster without drafting at ~8K (7 % slower
at ~230K); with drafting it is 3 % faster at ~8K and 2-9 % slower from ~128K.

\* Ignis ran at its shipped defaults, which compute below the others: an `hq-e8-2b` KV cache (its formats are
that and BF16; the others ran INT8), FP8 weights for the layers its conversion keeps out of NVFP4, and FP8
attention in prompts. Its quality was not measured.

**Agentic replay** (two requests at a time, five seeds, the same system RAM for every engine):

| Metric | NInfer | Ignis\* | Infernix | Infernix 8-bit† | Infernix vs NInfer | vs Ignis |
|---|---:|---:|---:|---:|---:|---:|
| Mean TTFT | 4.6 s (4.2-5.2) | 2.4 s (1.7-3.3) | **1.7 s** (1.5-1.8) | 2.5 s (2.4-2.6) | −63 % | −26 % |
| Median TTFT | 1.39 s | 0.96 s | **0.47 s** | 0.76 s | −66 % | −50 % |
| 90th-percentile TTFT | 11.2 s | 5.5 s | **4.6 s** | 6.3 s | −58 % | −14 % |
| Mean TTFT, continuing turns | 4.16 s | 2.30 s | **1.47 s** | 2.03 s | −64 % | −32 % |
| Mean TTFT, new long prompts | 16.8 s | **6.0 s** | 6.4 s | 12.8 s | −62 % | +7 % |
| Prompt tokens from cache | **91.0 %** | 86.4 % | **91.0 %** | 90.9 % | −0.0 pt | +4.6 pt |
| Prefill tok/s, no cache hit | 5,997-6,146 | **11,622** | 9,411-9,450 | 4,378 | +54 % | −19 % |
| Output tok/s, one request | 91 (83-104) | **196** (184-207) | 192 (187-194) | 192 (173-231) | 2.1× | −2 % |
| Output tok/s, batched | 129 | 239 | **245** (229-253) | 209 | +92 % | +3 % |
| Decode rounds/s, one request | 36.2 | **59.2** | 58.5 | 56.3 | +64 % | −1 % |
| Tokens per round | 2.52 | **3.31** | 3.28 | 3.41 | +30 % | −1 % |
| Wall time | 22.5 min (20.3-26.6) | 11.4 min (9.9-12.6) | **11.3 min** (10.4-12.2) | 14.7 min (13.6-17.0) | −50 % | −0.5 % |

Bold and the comparison columns are the engines' defaults. † `--a8-activations`: its uncached prompts read at
less than half the default's speed (4,378 against 9,450 tok/s) and it finishes 30 % later.

- **Ignis** finishes level with Infernix (−17 to +11 % by seed) with the faster prompt path (23 % more tok/s on
  uncached prompts; it computes their attention in FP8) and the same decode. Infernix's prefix cache serves
  4.6 points more of the prompt tokens (Ignis prefilled 37 % more), so its first tokens come 26 % sooner on
  average and in half the time at the median.
- **NInfer** keeps as much in its cache as Infernix but decodes at half the rate here, and the gap grows with the
  context: its server's own decode rates fall from about 150-170 tok/s early in a seed to 56-78 tok/s late (its
  ~230K context row above: 126 tok/s; its `1882c6adb` decoded 169 there on this PC on 2026-10-31).

**8-bit activations** (`--a8-activations`: every NVFP4 and FP8 projection at 8 bits at every width; an
option, not the comparison above):

| Infernix | TTFT ~8K / ~128K / ~230K | Drafting tok/s | Decode rounds/s | No drafting tok/s |
|---|---:|---:|---:|---:|
| Default (4-bit prompts) | 0.61 / 17.90 / 46.10 s | 220 / 194 / 187 | 63 / 53 / 47 | 76 / 64 / 57 |
| `--a8-activations` | 1.57 / 33.78 / 75.03 s | 191 / 172 / 154 | 60 / 52 / 47 | 73 / 62 / 55 |

At 8 bits prompts read 1.6-2.6× slower (they leave the RTX 5090's FP4 tensor cores) and decode rounds are
up to 5 % slower; plain decode is 3-4 % slower.

*Settings*: INT8 KV (Ignis `hq-e8-2b`), 240,000 tokens, two lanes. NInfer `master` at
[`40dec5ff3`](https://github.com/Neroued/ninfer/commit/40dec5ff3) (2026-11-25) with a Windows port (Win32
I/O, an IOCP read queue, MSVC fixes), run as its RTX 5090 example: MTP 3 with the optimized proposal head,
automatic capacity, 256 MiB headroom, 1,024-token prefill chunks. Infernix: DFlash2 on its screened full
head, draft length auto, n-gram drafts. Ignis v0.11.1: its RTX 5090 profile (DFlash2, 7 drafts) with
thinking budget and loop guard off and the context pinned to 240,000. No engine caps thinking.

### Qwen3.8-27B: DSpine against DFlash2

Output tok/s over each whole run (wall clock, the prompts' prefill included), Tencent's DSpine drafter
([`drafter/` of the QAD-Exact repo](https://huggingface.co/Wallawalla47/Qwen3.8-27B-NVIDIA-NVFP4-QAD-Infernix-Exact/tree/main/drafter))
against each artifact's own DFlash2 drafter on its screened full head, the recommended setting (two passes in
reverse order, each row's two arms in one session; passes within 4 % of each other, 5.6 % for QAD's four-request code
with DSpine):

| Artifact | Prompt | Requests | Code: DFlash2 | **DSpine** | Change | Docs, sampled: DFlash2 | **DSpine** | Change |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| NVIDIA NVFP4 | 1,280 | 1 | 390.1 | **435.8** | +11.7 % | 185.4 | **193.0** | +4.1 % |
| NVIDIA NVFP4 | 1,280 | 2 | 595.3 | **642.1** | +7.9 % | **340.1** | 336.2 | −1.2 % |
| NVIDIA NVFP4 | 1,280 | 4 | 873.7 | **887.5** | +1.6 % | 516.5 | **527.5** | +2.1 % |
| NVIDIA NVFP4 | 1,280 | 8 | 962.8 | **983.8** | +2.2 % | **743.5** | 729.6 | −1.9 % |
| NVIDIA NVFP4-QAD | 1,280 | 1 | 396.3 | **462.5** | +16.7 % | 208.0 | 208.0 | 0.0 % |
| NVIDIA NVFP4-QAD | 1,280 | 2 | 603.3 | **628.8** | +4.2 % | 324.9 | **342.3** | +5.4 % |
| NVIDIA NVFP4-QAD | 1,280 | 4 | 810.3 | **844.7** | +4.2 % | 482.8 | **502.0** | +4.0 % |
| NVIDIA NVFP4-QAD | 1,280 | 8 | 881.7 | **898.5** | +1.9 % | 681.4 | **685.4** | +0.6 % |

Against DFlash2 with `--lm-head-draft`, the recommended setting until 2026-11-27, DSpine's lead was larger: at one
request +11.8 % (NVIDIA) and +23.1 % (QAD) on code and +6.6 % and +6.5 % on sampled docs, at two to eight requests
+4.8 to +8.7 % on code and −1.5 to +7.7 % on sampled docs; the screened full head is what closed most of it
([DFlash2](docs/maintainer/dflash.md)). At three, five and six requests on QAD-Exact DSpine led by +2.0 to +3.9 % on
code and +1.4 to +9.5 % on sampled docs.

In the agentic replay (NVIDIA NVFP4, 210K context, four lanes; seed 44 run in both orders; against DFlash2 with
`--lm-head-draft`, which on this artifact decoded within 0.1 % of the screened full head at one request on code and
2.5 % slower on sampled docs) DSpine decoded 12.9 %, 15.0 % and 14.2 % faster while one request decoded, and 13.1 %,
0.1 % and 7.5 % faster at the run's own batching; its rounds took 0-3 % longer, and it accepted 13-18 % more tokens a
round. Workload wall time moved −14.0 %, −10.2 % and +11.0 %, with how much text each arm happened to sample. On short
chats it is slower: 24 thinking-on chat requests of about 20 tokens on the QAD artifact (400 tokens each, greedy, two
passes) decoded 5.5 % slower (6.1 % on the reproducible route, where both decode the same text); against
`--lm-head-draft` and before QAD's head was screened, 8.3-8.8 % with thinking off or on, greedy or sampled, and ten
served chat requests 10 %. There DSpine accepts about what DFlash2 does at a slightly dearer round.

DSpine conditions each draft on the one before it within the block, so more of a long block is accepted: at one
request 32 % of its accepted code drafts lie past the seventh, against DFlash2's 24 %. Batched rounds verify at most
seven drafts, where its acceptance on sampled prose matches DFlash2's, while its rounds still cost slightly more
(its 8,192-position ring and the code bridge). It keeps the target's last 8,192 positions per layer (160 MiB a lane
against DFlash2's 40 MiB): on the NVFP4 artifact at four lanes the KV cache holds 244,352 tokens against 253,504
(−3.6 %), and on the QAD artifact about the same at two lanes (313,152 tokens against 314,688, −0.5 %: `--spec
dspine` leaves the artifact's own DFlash2 drafter unloaded) but 8.9 % less at eight (244,544 against 268,480, which
also caps `--max-context auto` there). Both screen the full head (357.6 MB). Prefill is 1 % slower.
Greedy output is the same with either drafter; sampling keeps its distribution.

*Settings*: DFlash2 `--draft-tokens auto --ngram-draft-tokens auto` (its screened full head, the recommended setting
since 2026-11-27); DSpine `--spec dspine --draft-model FILE --draft-tokens auto --ngram-draft-tokens auto` (its NVFP4
conversion: on identical text it is 0.9-2.2 % faster than the Q8 one, with 0.4-1.0 % fewer accepted drafts). 24
prompts (48 at eight requests) from Infernix's sources and Markdown docs at `08dda308`, each continued for 384 tokens,
greedy or sampled (temperature 1.0, top-k 20, top-p 0.95), N requests decoding at a time; INT8 KV;
`infernix_decode_quality_gen`, 2026-11-27 (the full head screened in passes of up to 32 columns; QAD's one- and
two-request rows ran on the build before them, whose kernels at those widths are the same: on the new build its
one-request runs drafted the same tokens and ran 0.1-0.2 % faster). The two drafters' texts diverge (their
verify widths change the target's arithmetic), which moves a cell of 24 prompts by about ±3 %, the size of most
differences at two to eight requests. DSpine's own batch lengths and width costs were measured and none
beat DFlash2's ([DSpine](docs/maintainer/dspine.md)).

### PCIe Gen5 x8 against x16

Measured by [siganos](https://github.com/Wallawalla47/Infernix/issues/45) with only the link width
changed. Prompts gain the most; decode only 2-7 %.

| Workload | Requests | x8 | x16 | x16 / x8 |
|---|---:|---:|---:|---:|
| Decode (`tg512`), plain | 1 | 112.8 | 115.2 | 1.02× |
| Decode, MTP 4 drafts, `--lm-head-draft` | 1 | 158.9 | 170.1 | 1.07× |
| Decode, DFlash2 `auto`, `--lm-head-draft` | 1 | 225.9 | 230.1 | 1.02× |
| Decode, plain | 2 | 91.4 | 95.8 | 1.05× |
| Decode, DFlash2 `auto` (difference within noise) | 2 | 111.8 | 119.2 | 1.07× |
| Prompt (`pp4096`), `--prefill-chunk 4096` | 1 | 2,426 | 4,277 | 1.76× |
| Prompt, `--prefill-chunk 1024` | 1 | 2,170 | 4,319 | 1.99× |
| Host-to-device copy | | 28.9 GB/s | 57.8 GB/s | 2.00× |

*Setup*: RTX 5090, Ryzen 9 7950X, 94 GiB DDR5, Linux, Infernix `5fd177ea`, Qwen3.8-Flash-Next NVIDIA
NVFP4 Dense8, INT8 KV, `infernix_bench` (means of 3-5 runs, tok/s per request).

### How the benchmarks were run

- **Versions**: Infernix [`windows-2026.11.27`](https://github.com/Wallawalla47/Infernix/releases/tag/windows-2026.11.27).
  The context-length sessions and the Flash-Next replays ran its candidate
  [`2c18e6f8`](https://github.com/Wallawalla47/Infernix/commit/2c18e6f8). It refused one request of the IQ3_S replay
  (seed 42) with HTTP 503: an idle Engine's KV pool did not grow when the device refused the memory its free-memory
  reading offered. The release fixes that ([`97c216b9`](https://github.com/Wallawalla47/Infernix/commit/97c216b9)),
  and that seed, the llama.cpp comparison, the 27B replays and the drafter table ran on it. On that seed the fix
  changed the replay's wall time by +2.9 % against a 16 % spread between two runs of the candidate. The other
  engines were each the latest release on 2026-11-27: Strata v0.2.22, Basalt v0.5.7, llama.cpp b12810, Ignis v0.11.1,
  and NInfer `master` at `40dec5ff3` (it publishes no releases).
- **Client**: every engine served the OpenAI API natively on Windows to the same client, which times
  the first token from sending the request to the first streamed token (GPU power limit 575 W; the
  card's clocks checked before every timed step, and from 2026-11-28 its boost under load after it).
- **Context length**: greedy, 1,024 output tokens; three ~8K prompts and two each of ~128K and
  ~250K (~230K on the 27B). Two Infernix sessions bracket the others' one each (pooled).
- **Agentic replay** ([`bench/agentic_ab`](bench/agentic_ab/README.md)): three coding-agent sessions
  and eleven subagents with tool calls, compactions, retries and aborts, up to eight requests in
  flight, temperature 1.0, 68-70 requests per seed on Flash-Next and 130 on the 27B (its sessions at full
  length); every engine replays the same observations two
  requests at a time and completed every request. Cells are means over seeds (range in brackets);
  comparison columns the mean of per-seed differences. The prefill row covers the prompts every run
  prefilled cold, a set that moves with each run's cache.
- **The same system RAM in the replays**: each engine's prefix or conversation cache got what its own
  memory left of one common level, 78 GiB on Flash-Next and 70 GiB on the 27B (whose engines pin their
  host caches, which Windows caps at about 76 GiB here), so how well an engine uses memory for its cache is
  part of the result. Each engine's footprint with its cache off was measured first (two lanes, a warm-up and
  two 8K prompts); its cache = the level less that footprint. Strata sizes its caches itself under a memory
  limit, which was set to the level. Measured use during the workloads (the drop in available RAM, median
  per run): 72-79 GiB on Flash-Next for every engine except Strata on IQ3_S (65 GiB: it did not fill its
  limit) and llama.cpp (69 GiB, peaks of 77-79); 71-74 GiB on the 27B.
- **Rules for every engine**: its own recommended configuration for this PC and its own drafter;
  INT8 KV (Ignis: its own format); 262,144 tokens on Flash-Next; for the context-length runs an 8 GiB
  conversation or prefix cache; an 84 GiB RAM budget of the 96 (a server above it is stopped; none was);
  n-gram tables on the same kind of drive (Samsung 990 PRO); no thinking caps; every draft verified; and
  every switchable option that computes below the checkpoint's precision or changes which experts run
  turned off (Ignis excepted: its shipped defaults).

## Quality

How far each engine's output is from the exact model, with llama.cpp's KL-divergence statistics on
WikiText-2 (580 chunks of 512 tokens, 147,900 scored positions; the same PC, 2026-11-28). The
reference is Infernix's lossless route on the same weights (every operation correctly rounded).
**Honest rounding** is that route with every rounding made stochastic: an ideal implementation off by
at most one unit in the last place at every rounding, so its distance from the reference is the
model's own sensitivity to rounding. Lower KLD and higher top-1 agreement are closer to the exact
model; × rounding is the mean KLD over honest rounding's. Full results with 95 % intervals,
definitions and how to repeat the runs: [Quality](docs/quality.md).

**Qwen3.8-27B NVFP4**: NInfer's official artifact for every engine (vLLM, which cannot load it: Unsloth's
checkpoint with the artifact's embedding, the same model); BF16 KV.

| Path | Engine | Mean KLD | × rounding | KLD 99.9 % | Top-1 agreement | PPL vs reference |
|---|---|---:|---:|---:|---:|---|
| — | Honest rounding | 0.00160 | 1.0 | 0.046 | 98.15 % | +0.07 % [+0.03, +0.10] |
| Prompt | Infernix | 0.01690 | 10.5 | 0.655 | 94.47 % | +0.69 % [+0.56, +0.82] |
| Prompt | NInfer `40dec5ff3` | 0.01660 | 10.4 | 0.660 | 94.48 % | +0.67 % [+0.50, +0.84] |
| Prompt | vLLM 0.34.0 | 0.01788 | 11.2 | 0.698 | 94.26 % | +0.72 % [+0.58, +0.86] |
| Decode | Infernix (DFlash2 + n-gram drafts) | 0.00437 | 2.73 | 0.202 | 97.38 % | −0.12 % [−0.23, −0.01] |
| Decode | NInfer (MTP, 3 drafts) | 0.00436 | 2.72 | 0.205 | 97.51 % | −0.02 % [−0.10, +0.06] |
| Decode | vLLM (MTP, 3 drafts) | 0.01770 | 11.0 | 0.697 | 94.21 % | +0.85 % [+0.70, +1.00] |

**Qwen3.8-Flash-Next IQ3_S**: ISTA-DASLab's GSQ-RCO GGUF for every engine (Infernix's import of it,
Strata's and Basalt's own packs); 8-bit KV (INT8, llama.cpp Q8_0).

| Path | Engine | Mean KLD | × rounding | KLD 99.9 % | Top-1 agreement | PPL vs reference |
|---|---|---:|---:|---:|---:|---|
| — | Honest rounding | 0.01601 | 1.00 | 0.577 | 95.36 % | +0.04 % [−0.08, +0.15] |
| Prompt | Infernix | 0.01465 | 0.91 | 0.496 | 95.59 % | +0.08 % [−0.03, +0.19] |
| Prompt | llama.cpp b12810 | 0.01526 | 0.95 | 0.529 | 95.48 % | −0.07 % [−0.18, +0.03] |
| Decode | Infernix (DFlash2 drafts) | 0.01443 | 0.90 | 0.472 | 95.59 % | −0.04 % [−0.15, +0.07] |
| Decode | llama.cpp (forced 4-token windows) | 0.01531 | 0.96 | 0.527 | 95.40 % | −0.01 % [−0.12, +0.09] |
| Decode | Strata v0.2.22 (its MTP verify windows) | 0.01517 | 0.95 | 0.506 | 95.45 % | −0.03 % [−0.15, +0.08] |
| Decode | Basalt v0.5.7 (verify windows of 4) | 0.01922 | 1.20 | 0.579 | 95.29 % | +0.47 % [+0.33, +0.60] |

**Qwen3.8-Flash-Next NVIDIA FP4-Local**: NVIDIA's quantization-aware-distilled FP4 checkpoint as Infernix
converts it (NVFP4 experts with 16-bit activations, MXFP8 dense layers); INT8 KV. Measured on 200 chunks
(51,000 scored positions) rather than the 580 of the tables above, so its intervals are wider; Infernix
only.

| Path | Engine | Mean KLD | × rounding | KLD 99.9 % | Top-1 agreement | PPL vs reference |
|---|---|---:|---:|---:|---:|---|
| — | Honest rounding | 0.01475 | 1.00 | 0.526 | 95.60 % | +0.15 % [−0.03, +0.33] |
| Prompt | Infernix | 0.01354 | 0.92 | 0.450 | 95.96 % | −0.02 % [−0.20, +0.15] |
| Decode | Infernix (DFlash2 drafts) | 0.01335 | 0.90 | 0.483 | 96.04 % | +0.08 % [−0.11, +0.26] |

- **27B prompt path**: every engine sits at 10-11× honest rounding with perplexity up about 0.7 %.
  This is the artifact's prompt path, not any one engine's: it computes with quantized activations
  (4-bit in the NVFP4 layers, 8-bit in the FP8 layers).
- **27B decode path**: Infernix and NInfer keep 16-bit activations when decoding and fall to 2.7×,
  with perplexity within 0.12 % of the reference's. vLLM stays at its prompt path's 11×, consistent with
  4-bit activations on every path.
- **IQ3_S**: honest rounding is 10× the 27B's here, because a small rounding difference can change
  which experts the router picks. Infernix, llama.cpp and Strata come in slightly below it, most likely
  because rounding to nearest has less error than stochastic rounding. Basalt is at 1.20× and the only
  IQ3_S engine whose perplexity rises measurably (+0.47 %). Strata (1.45× in the previous measurement) now
  runs every routed expert by default: its route tail skip has been off since v0.2.17.
- **FP4-Local**: both paths are below honest rounding (0.90-0.92×), for the same reasons as on IQ3_S.
  Infernix's two default speed paths on this model are within rounding: the prompt path's
  `expert-a4-residual` adds 0.00017 mean KLD (at most 0.13× honest rounding), and the decode path's
  screened output head adds nothing measurable.
- **Perplexity hides noise**: rounding errors raise some tokens' probabilities and lower others about
  equally, so they cancel in perplexity. On the 27B the prompt path is 10× further from the exact model
  than honest rounding by KL divergence, yet its perplexity moves only 0.7 %.

*Method*: the **prompt** rows read each chunk in one forward. The **decode** rows prefill each chunk's
first half and generate the rest in one request with the engine's own speculative decoding, the
text's tokens forced: a draft is accepted only when it equals the text, so every row is computed on
the real text by the engine's decode and verify kernels. Every row's logits are rounded to BF16
before scoring. *PPL vs reference* is the engine's perplexity as a change from the reference's on the
same positions (reference: 7.035 on the 27B, 4.647 on IQ3_S, 4.164 on FP4-Local); absolute
perplexities are not quoted, because every engine runs the same weights and their intervals mostly
measure which text was sampled.
Each engine ran its latest version with its own default or recommended configuration; small patches
only take the logits out. Strata and Basalt compute no logits on their prompt paths, so they have
decode rows only, and Strata reads each whole chunk through its verify windows. Versions, settings,
patches and configurations: [Quality](docs/quality.md#engines).

## Infernix Launcher (beta)

> **Beta:** the launcher is new and still changing. Please report problems as
> [issues](https://github.com/Wallawalla47/Infernix/issues).

<p align="center">
  <img src="docs/assets/launcher-dashboard.png" alt="The launcher's dashboard: the loaded model, its inference gauges and the computer's load" width="720">
</p>

`infernix-launcher` puts a web interface and one API endpoint in front of `infernix-serve`, so models
run without command lines:

- **Models**: finds the `.infernix` and `.ninfer` models, DFlash2 drafters and n-gram volumes on your
  drives, and downloads the published ones (resumable, checksummed).
- **Configurations**: each model starts from its recommended settings; change any option, keep
  several named configurations, and check whether one fits your GPU and RAM before loading it.
- **One endpoint for every model**: coding tools connect once (OpenAI-compatible `/v1`,
  Anthropic-compatible `/v1/messages`) and see every model; the launcher loads whichever one a
  request names. **Connect** has settings for Claude Code, Codex, Zed, Qwen Code and Hermes.
- **Watching it run**: live gauges for decode and prefill speed, cache hits and system load, the
  server's console, an event log, token usage by model and client, and a chat with image input.
- **Watchdog**: restarts a server that crashes or locks up, and explains a load that does not fit,
  with suggested changes.
- **Ablation**: makes a refusal-ablation sidecar ([`--ablate`](docs/ablate.md)) for one of your models:
  downloads a public prompt set (licences shown), runs the fitter on your GPU and adds the sidecar to the
  model's configuration choices, beside its LoRA adapters and drafter.

To use it, build as in the quick start below and run `infernix-launcher.exe` from the folder of
`infernix-serve.exe`: it opens `http://127.0.0.1:1234` in your browser. Add your model folders (or
download a model) under **Models**, press **Load**, and point your tools at the addresses on
**Connect**. Settings and configurations persist in `infernix-launcher.json` beside the launcher. The
[launcher guide](docs/launcher.md) covers everything else.

## Quick start (Windows)

Prerequisites: Visual Studio 2026 (or 2022, MSVC 14.44) with its C++ CMake tools (they bring Ninja),
the CUDA 13.4 toolkit (CMake refuses an older one; later ones are untested, and 13.5's device link may need over 46 GB of RAM:
[build system](docs/maintainer/build-system.md)), and FFmpeg, libjpeg-turbo and curl from vcpkg (`x64-windows`, at `C:\vcpkg`;
`vcpkg install libjpeg-turbo:x64-windows` adds libjpeg-turbo to an existing tree), and Python 3.11 or
later for the PDFium download below; adjust the paths at
the top of `build_native.bat`. It builds with Ninja Multi-Config (about 30 % faster than the Visual
Studio generator); a `build-windows` tree from the Visual Studio generator is configured afresh on its
next build.

PDF documents need PDFium: `tools\deps\fetch_pdfium.py` downloads the pinned prebuilt release
(bblanchon/pdfium-binaries), checks its SHA-256 and unpacks it into `build-deps\pdfium`, where
`build_native.bat` finds it (`--archive FILE` unpacks a copy you already downloaded; set `PDFIUM_ROOT`
to use a tree elsewhere). Without it the build succeeds and PDFs are refused.

```bat
py -3 -I tools\deps\fetch_pdfium.py
build_native.bat configure
build_native.bat build
```

The configure step confirms it with `infernix: PDF documents through PDFium 159.0.8152.0 (...)`. A
`build-windows` configured before the download keeps refusing PDFs until `build_native.bat configure`
runs again.

The server is `build-windows\apps\Release\infernix-serve.exe`, with its DLLs (`pdfium.dll` among them) beside it.

**The easy way: the launcher.** Run `infernix-launcher.exe`, beside the server: see
[Infernix Launcher](#infernix-launcher-beta).

To run the server directly instead, Qwen3.8-Flash-Next ([guide](docs/qwen3_8-flash-next.md#run)) with the
recommended conversion, NVIDIA's NVFP4-QAD Dense8. It needs a build from `main` at `eac2b3d8` or later, or a Windows
release after `windows-2026.11.07`:

```bat
infernix-serve.exe Qwen3.8-Flash-Next-NVIDIA-NVFP4-QAD-Dense8-Infernix-00001-of-00003.infernix --ngram-volume Qwen3.8-Flash-Next-NVIDIA-NVFP4-Infernix.ngram --kv-dtype int8 --max-context 262144 --spec dflash2 --draft-model Qwen3.8-Flash-Next-DFlash2-Infernix.infernix --draft-tokens auto --lm-head-draft --max-concurrency 2 --vram-past-budget
```

Its repository carries no n-gram volume. Download NVIDIA's FP8 volume, the table it stores (NVIDIA
kept it frozen through QAD), from
[Qwen3.8-Flash-Next-NVIDIA-NVFP4-Infernix](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-NVIDIA-NVFP4-Infernix/blob/main/Qwen3.8-Flash-Next-NVIDIA-NVFP4-Infernix.ngram),
or use the one you have. The drafter is
[Qwen3.8-Flash-Next-DFlash2-Infernix](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-DFlash2-Infernix).
Without it, `--spec mtp --draft-tokens auto --lm-head-draft` uses the model's own MTP drafter, about
10 % slower; builds from 2026-10-31 choose between the two by themselves (see below).
`--vram-past-budget` (Windows) also gives the expert cache the ~0.6 GiB of VRAM the per-process budget
withholds, as in the benchmarks; leave it out when another program needs that memory.

These conversions take the same options, n-gram volume and drafter:

- the bit-exact QAD conversion (`Qwen3.8-Flash-Next-NVIDIA-NVFP4-QAD-Infernix-00001-of-00003.infernix`);
- NVIDIA's NVFP4 Dense8, the conversion the benchmarks below measured, which runs on older builds and releases;
- the uncensored conversion.

```bat
infernix-serve.exe Qwen3.8-Flash-Next-NVIDIA-NVFP4-Dense8-Infernix-00001-of-00003.infernix --ngram-volume Qwen3.8-Flash-Next-NVIDIA-NVFP4-Infernix.ngram --kv-dtype int8 --max-context 262144 --spec dflash2 --draft-model Qwen3.8-Flash-Next-DFlash2-Infernix.infernix --draft-tokens auto --lm-head-draft --max-concurrency 2 --vram-past-budget
```

```bat
infernix-serve.exe Qwen3.8-Flash-Next-Uncensored-NVFP4-Infernix-00001-of-00003.infernix --ngram-volume Qwen3.8-Flash-Next-NVIDIA-NVFP4-Infernix.ngram --kv-dtype int8 --max-context 262144 --spec dflash2 --draft-model Qwen3.8-Flash-Next-DFlash2-Infernix.infernix --draft-tokens auto --lm-head-draft --max-concurrency 2 --vram-past-budget
```

Huihui's abliterated FP4-Local takes them too, with NVIDIA FP4-Local's n-gram volume (the table it
stores; its repository has none, so download the volume from
[Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix/blob/main/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix.ngram),
or use one you have):

```bat
infernix-serve.exe Huihui-Qwen3.8-Flash-Next-abliterated-FP4-Local-Infernix-00001-of-00003.infernix --ngram-volume Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix.ngram --kv-dtype int8 --max-context 262144 --spec dflash2 --draft-model Qwen3.8-Flash-Next-DFlash2-Infernix.infernix --draft-tokens auto --lm-head-draft --max-concurrency 2 --vram-past-budget
```

Qwen3.8-27B on a 32 GB RTX 5090:

```bat
infernix-serve.exe Qwen3.8-27B-NVIDIA-NVFP4-QAD-Infernix-Exact.infernix --max-context auto --max-concurrency 2 --spec dflash2 --draft-tokens auto --ngram-draft-tokens auto --kv-dtype int8 --preserve-thinking --tolerant-tool-calls
```

For long agent and coding sessions, Tencent's DSpine drafter (`drafter/Qwen3.8-27B-DSpine-b16-Infernix.infernix` in
[the artifact's repo](https://huggingface.co/Wallawalla47/Qwen3.8-27B-NVIDIA-NVFP4-QAD-Infernix-Exact/tree/main/drafter))
decodes faster (one request: 17 % on code, level on sampled docs; two to eight requests: 2-4 % on code, 1-10 % on
sampled docs) with about the same KV cache at two lanes (−0.5 %: the artifact's own DFlash2 drafter is then not
loaded) but 8.9 % less at eight; on short chats it is 5-6 % slower
([benchmarks](#qwen38-27b-dspine-against-dflash2)):

```bat
hf download Wallawalla47/Qwen3.8-27B-NVIDIA-NVFP4-QAD-Infernix-Exact drafter/Qwen3.8-27B-DSpine-b16-Infernix.infernix --local-dir .
```

```bat
infernix-serve.exe Qwen3.8-27B-NVIDIA-NVFP4-QAD-Infernix-Exact.infernix --max-context auto --max-concurrency 2 --spec dspine --draft-model drafter\Qwen3.8-27B-DSpine-b16-Infernix.infernix --draft-tokens auto --ngram-draft-tokens auto --kv-dtype int8 --preserve-thinking --tolerant-tool-calls
```

Ornith-1.5-122B (experts in about 70 GiB of RAM; [guide](docs/qwen3_5-122b.md)):

```bat
infernix-serve.exe Ornith-1.5-122B-NVFP4-Infernix-00001-of-00003.infernix --max-context 262144 --max-concurrency 2 --kv-dtype int8 --spec mtp --draft-tokens auto
```

The uncensored conversion (`Ornith-1.5-122B-UNCENSORED-NVFP4-Infernix-00001-of-00003.infernix`) takes the same
options.

Inkling 2 Mini ([guide](docs/inkling2-mini.md#run); add `--vision` for images):

```bat
infernix-serve.exe Inkling-2-Mini-Infernix.infernix --max-context auto --kv-dtype int8 --spec dspark --draft-tokens auto --lm-head-draft
```

That runs the checkpoint's own arithmetic, with an 8-bit KV cache. Add `--a8-activations` for 8-bit activations, or `--q8-weights` for 8-bit
attention and head weights alone ([what each changes](docs/inkling2-mini.md#routes-and-precision)).

**Recommended settings per model** (each with `--kv-dtype int8` unless its row says otherwise; the
drafter flags are the fastest measured overall, and `auto` picks the draft length):

| Model | Drafting | What `--draft-tokens auto` does there |
|---|---|---|
| Qwen3.8-Flash-Next, every conversion | `--spec dflash2 --draft-model Qwen3.8-Flash-Next-DFlash2-Infernix.infernix --draft-tokens auto --lm-head-draft`, plus `--ngram-volume` (the conversion's own, NVIDIA FP4-Local's for Huihui's FP4-Local, or the FP8 volume, [models](#qwen38-flash-next)) and, on Windows, `--vram-past-budget` | verifies the drafts of a 7-token block that their calibrated probabilities make worthwhile; without the drafter, `--spec mtp --draft-tokens auto --lm-head-draft` (0-7 drafts a round, about 10 % slower) |
| Qwen3.8-27B NVFP4 (NVIDIA, Quasar, Uncensored, Swift, NInfer's nvfp4) | `--spec dflash2 --draft-tokens auto --ngram-draft-tokens auto` (its screened full head: 1.7-1.8 % faster than `--lm-head-draft` over one to eight requests on NVIDIA's NVFP4 and NVFP4-QAD, since 2026-11-27); for long agent and coding sessions, `--spec dspine --draft-model Qwen3.8-27B-DSpine-b16-Infernix.infernix --draft-tokens auto --ngram-draft-tokens auto` ([drafter](#qwen38-27b)) | a 15-draft block verified at the width its probabilities favour (batched rounds: 7), n-gram copies of up to 63 tokens. DSpine (measured on NVIDIA's NVFP4 and NVFP4-QAD): at one request 12-17 % faster on code and 0-4 % on sampled docs, at two to eight 2-8 % on code and −2 to +10 % on sampled docs, but 5-6 % slower on short chats |
| Qwen3.8-27B groupwise (NInfer's `Qwen3.8-27B-NInfer`) | `--spec dflash2 --draft-tokens auto --lm-head-draft` | 7 drafts every round (its per-round policies were no faster); at one request 54 % faster than MTP's 3 on code, 40 % on docs |
| Qwen3.6-35B-A3B | `--spec mtp --draft-tokens auto --lm-head-draft` | the per-round MTP length, 1-5 (DFlash `auto` is faster only on code at one request) |
| Qwen3.6-27B (NVFP4, groupwise) | `--spec mtp --draft-tokens auto --lm-head-draft` | the per-round MTP length where its configuration registers `adaptive-mtp` (startup reports it), else 3 every round |
| Ornith-1.5-122B (and its UNCENSORED conversion) | `--spec mtp --draft-tokens auto` | 2 confidence-gated drafts: 14 % faster than plain decode at one request, about 6 % slower while two decode together; DFlash2's `auto` decodes plain |
| Inkling 2 Mini | `--spec dspark --draft-tokens auto --lm-head-draft`; for short prompts, with the [DFlash2 companion](docs/inkling2-mini.md#dflash2-drafting) downloaded from the artifact repository's `drafter` folder, `--spec dflash2 --draft-model drafter\Inkling-2-Mini-DFlash2-NVFP4-MLP-Infernix.infernix --draft-tokens auto --lm-head-draft` | the calibrated number of drafts, up to 7; requests decoding together draft together, the round's drafts shared out by how likely each request's are to be accepted. DFlash2 ran 15-27 % faster than DSpark one request at a time on short prompts and 16-19 % at four and eight requests, but 7 % slower on a 122K-token prefix and 2.4 % slower over the agentic replay (wall time, three seeds) |

For long conversations on the 27Bs, whose KV cache two long conversations outgrow, add `--embedding-host`:
the token embedding moves to pinned RAM and its VRAM (1.18 GiB on the 27B, about 37K tokens of INT8 KV) becomes
KV cache, with the same output. Leave `--prefill-chunk` at its default: prefill already takes 4,096-token steps
while nothing else runs, and a larger chunk makes every other request wait longer and takes KV cache for its
workspace. On an RTX 5090, two agent conversations of 185K and 100K tokens on the 27B NVFP4 at four lanes reached
their first token in 0.5 s on average (0.7 s at worst) with these settings, against 2.5 s (16.5 s) with
`--prefill-chunk 4096` and neither option, where the two did not fit the KV cache together. The 35B-A3B's KV cache
already holds about 850K tokens at four lanes, so there `--embedding-host` only costs its prompts' row reads (cold
prefill 0.5-0.8 % slower).

Without `--spec`, `infernix-serve` and `infernix` speculate as `--spec auto --draft-tokens auto`: they make the
table's drafter choice by themselves from the artifact's drafters and report it at startup; DSpine runs only with
`--spec dspine`. On Flash-Next that is
DFlash2 when `--draft-model` names its drafter or the drafter's companion artifact is the only one in the model's
folder, else MTP; without a drafter, and on `--lossless`, they decode plain. `--spec off` decodes plain;
`--lm-head-draft`, `--draft-model` and `--ngram-draft-tokens auto` are still given where the table lists them.

Flash-Next keeps in RAM only the routed experts VRAM does not hold by default (`--expert-ram-layout
exclusive`); `--expert-ram-layout full` keeps a copy of every expert, 4-6 GiB more RAM on Dense8 and IQ3_S at
the same decode and prefill speed ([guide](docs/qwen3_8-flash-next.md)). The Qwen3.5-122B-A10B keeps every
expert in RAM by default; `--expert-ram-layout exclusive` holds 3.9 GiB less at about 1 % of decode after long
prompts ([guide](docs/qwen3_5-122b.md)). `--expert-csf` keeps the offloaded NVFP4 experts' RAM copies with compressed block scales (same output): prompts 2-5 % faster, decode 0.6-2 % slower, so it is off by default.

`--prefix-cache-file PATH` keeps the prefix cache across restarts (Ctrl+C twice saves it and exits).
`infernix-serve.exe --help` lists every option; `--config FILE` reads them from a TOML file
([configuration file](docs/serving.md#configuration-file), example
[`infernix.example.toml`](infernix.example.toml)).

Another PC needs an RTX 50-series GPU and NVIDIA driver 580 or later (no CUDA toolkit): copy the
DLLs beside `infernix-serve.exe` and install the Visual C++ redistributable if missing.
`packaging\windows\package_release.ps1` packs the server, DLLs and licences into a release zip
([third-party notices](packaging/windows/THIRD_PARTY_NOTICES.md)); it stops on a build without PDFium.

## Quick start (Linux)

64-bit Linux and WSL2 (tested on Ubuntu 24.04, CUDA 13.4, GCC 13.3). Prerequisites: CUDA 13.4
(CMake refuses an older toolkit: CUDA 13.2 miscompiles sm_120a code; later ones are untested), CMake 3.28+, a C++20
compiler, Ninja, `pkg-config`, the FFmpeg, libjpeg-turbo and curl development packages, and Python 3.11
or later for the PDFium download:

```bash
sudo apt-get install -y build-essential cmake ninja-build pkg-config libavformat-dev libavcodec-dev libavutil-dev libswscale-dev libjpeg-turbo8-dev libcurl4-openssl-dev
python3 -I tools/deps/fetch_pdfium.py   # PDF documents (PDFium); prints the tree for PDFIUM_ROOT
cmake --preset release -DPDFIUM_ROOT="$PWD/build-deps/pdfium/chromium-8152/linux-x64"
cmake --build build -j
```

Without `PDFIUM_ROOT` the build succeeds and PDFs are refused; the configure step confirms PDFium as on
Windows. The server is `build/apps/infernix-serve`, with the same options, and the launcher
`build/apps/infernix-launcher`. The server loads `libpdfium.so` from the PDFium tree: keep that tree
in place, or put the library on the loader path (the Dockerfile copies it to `/usr/local/lib`) when
moving the server. Under WSL2 use the Windows NVIDIA
driver (install none inside WSL) and copy models into the Linux filesystem; `/mnt/` reads are slow.
Ubuntu 24.04's FFmpeg (6.1) decodes every image format but animated WebP, which needs FFmpeg 8; an
animated WebP sent to such a build is refused with a message saying so. Under WSL2 Infernix plans RAM
against the Linux VM's memory (`.wslconfig`'s `memory=`), which Windows cannot see it use: an
automatic Host prefix cache fills the VM down to `--ram-free-mib` (on a 96 GB machine with an 88 GiB VM,
the 27B pinned 75 GiB), so keep the VM's limit below what Windows can spare or set `--host-context-mib`.

The [`Dockerfile`](Dockerfile) builds the same server in a CUDA 13.4 image for Docker or Podman, with
the NVIDIA Container Toolkit installed on the host. Mount the folder that holds the model and
publish the port:

```bash
docker build -t infernix .
```

```bash
docker run --rm --gpus device=0 -v /models:/models -p 8080:8080 infernix infernix-serve /models/<artifact>.infernix --host 0.0.0.0 --port 8080
```

Podman takes the same commands, with `--device nvidia.com/gpu=0` in place of `--gpus device=0`.

## Models

Each repository's model card gives its files, requirements, recommended command, quality and speed.
`python -m tools.convert` converts your own checkpoints of these architectures
([weight conversion](docs/weight-conversion.md)).

### Qwen3.8-Flash-Next

| Repository | Converted from | What it is |
|---|---|---|
| **[Qwen3.8-Flash-Next-NVIDIA-NVFP4-QAD-Dense8-Infernix](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-NVIDIA-NVFP4-QAD-Dense8-Infernix)** (**recommended**) | [nvidia/Qwen3.8-Flash-Next-NVFP4-QAD](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4-QAD) | NVIDIA's quantization-aware distillation with NVFP4 shared experts and MXFP8 GDN, attention and indexer projections. Experts, MXFP8 words and FP8 n-gram table are bit-exact; the hyper-connection mixers, PLE projections and `lm_head` are in 8 bits, as in Dense8. Experts run W4A4 as NVIDIA serves it. Perplexity 3.4385 on the quick corpus (BF16 KV), against 3.5095 for NVIDIA NVFP4 Dense8 on the same build and 3.5066 for FP4-Local at the same 4-bit expert arithmetic; decode 2-7 % faster than the bit-exact QAD conversion. Against NVIDIA NVFP4 Dense8 on one build (benchmark text, three interleaved runs): DFlash2 decode 3.1 % slower (272 against 281 tok/s), MTP decode 3.5 % faster, prefill level. Its repository has no n-gram volume: use the FP8 one. Needs `main` at `eac2b3d8` or later (a release after `windows-2026.11.07`). |
| [Qwen3.8-Flash-Next-NVIDIA-NVFP4-QAD-Infernix](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-NVIDIA-NVFP4-QAD-Infernix) | [nvidia/Qwen3.8-Flash-Next-NVFP4-QAD](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4-QAD) | The same checkpoint with every weight exactly as NVIDIA stores it. Perplexity 3.4422, or 3.4138 with `--a16-activations` (16-bit expert activations). |
| [Qwen3.8-Flash-Next-NVIDIA-NVFP4-Dense8-Infernix](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-NVIDIA-NVFP4-Dense8-Infernix) | [nvidia/Qwen3.8-Flash-Next-NVFP4](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4) | NVIDIA's NVFP4 experts and FP8 n-gram table bit-exact, dense projections in 8 bits: about 22 % faster than the bit-exact conversion at the same quality (perplexity 4.654 against 4.666); the one [benchmarked](#qwen38-flash-next-nvfp4-infernix-vs-strata-and-basalt). |
| [Qwen3.8-Flash-Next-NVIDIA-NVFP4-Infernix](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-NVIDIA-NVFP4-Infernix) | [nvidia/Qwen3.8-Flash-Next-NVFP4](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4) | Every weight exactly as NVIDIA stores it. |
| [Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-Infernix](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-Infernix) | [ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) (`IQ3_S`) | Every GGUF tensor bit-exact in exact integer arithmetic, plus MTP and vision. Fastest decode (146 tok/s plain, 260 with MTP, against NVIDIA NVFP4 Dense8's 110 and 143), experts in 46.9 GiB of RAM; slower long prefill (4,324 against 10,933 tok/s at 131K). |
| [Qwen3.8-Flash-Next-FP8-Infernix](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-FP8-Infernix) | [Qwen/Qwen3.8-Flash-Next-FP8](https://huggingface.co/Qwen/Qwen3.8-Flash-Next-FP8) | Qwen's FP8 checkpoint bit-exact with its BF16 n-gram table: the most accurate and the slowest (about 44 tok/s plain; its 112.6 GiB of experts need the SSD tier on 96 GB). |
| [Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix) | [nvidia/Qwen3.8-Flash-Next-FP4-Local](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-FP4-Local) | NVIDIA's quantization-aware-distilled FP4 checkpoint bit-exact (NVFP4 experts, MXFP8 dense, its own NVFP4 n-gram volume), 16-bit expert activations as NVIDIA serves it (`--expert-a4-activations`: 4-bit, changes the output). Perplexity 3.4865 against FP8's 3.4854 (quick corpus). |
| [Qwen3.8-Flash-Next-Uncensored-NVFP4-Infernix](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-Uncensored-NVFP4-Infernix) | [orcarouter/Qwen3.8-Flash-Next-Uncensored-NVFP4](https://huggingface.co/orcarouter/Qwen3.8-Flash-Next-Uncensored-NVFP4) | Abliterated (refusals removed; see its card): weight-only NVFP4 experts and FP8 projections bit-exact, other dense classes 8-bit as Dense8. Perplexity 4.772. |
| [Huihui-Qwen3.8-Flash-Next-abliterated-FP4-Local-Infernix](https://huggingface.co/Wallawalla47/Huihui-Qwen3.8-Flash-Next-abliterated-FP4-Local-Infernix) | [edp1096/Huihui-Qwen3.8-Flash-Next-abliterated-FP4-Local](https://huggingface.co/edp1096/Huihui-Qwen3.8-Flash-Next-abliterated-FP4-Local) | NVIDIA FP4-Local with Huihui's abliteration (refusals removed; see its card) transferred into 96 of its MXFP8 projections, converted bit-exactly as FP4-Local and run with FP4-Local's n-gram volume. Perplexity 3.4939 against FP4-Local's 3.4865 (quick corpus). |
| [Swift-1.5-Qwen3.8-Flash-Next-NVFP4-Dense8-Infernix](https://huggingface.co/Wallawalla47/Swift-1.5-Qwen3.8-Flash-Next-NVFP4-Dense8-Infernix) | [ukisai/Swift-1.5-Qwen3.8-Flash-Next-NVFP4](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-NVFP4) | UkisAI's fine-tune that thinks in fewer tokens, converted like Dense8. Smoke-tested; quality and speed not measured. |

Every conversion can draft with **[Qwen3.8-Flash-Next-DFlash2-Infernix](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-DFlash2-Infernix)**
(**recommended**, 776 MB), Inco AI's [DFlash2 drafter](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2)
in 8 bits (`--spec dflash2 --draft-model FILE --draft-tokens auto`), 5-17 % faster than MTP
([benchmarks](#qwen38-flash-next-dflash2-against-mtp)). On the 1M-token perplexity corpus (4,096
context, INT8 KV) FP8 scores 3.487, NVIDIA NVFP4 Dense8 3.508 and IQ3_S 3.522.

Every conversion also needs a PLE n-gram volume (`--ngram-volume`) on an NVMe drive. Any of the
five runs any conversion; **the FP8 volume is recommended**, except for the two FP4-Local
conversions (NVIDIA's and Huihui's), which store NVIDIA FP4-Local's NVFP4 table and recommend its
volume:

| Volume | Format | Bytes | Repository |
|---|---|---:|---|
| [`Qwen3.8-Flash-Next-NVIDIA-NVFP4-Infernix.ngram`](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-NVIDIA-NVFP4-Infernix/blob/main/Qwen3.8-Flash-Next-NVIDIA-NVFP4-Infernix.ngram) (**recommended**) | FP8, one scale (NVIDIA's) | 52,429,058,048 | [NVIDIA-NVFP4-Infernix](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-NVIDIA-NVFP4-Infernix), copy in [Dense8](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-NVIDIA-NVFP4-Dense8-Infernix) |
| [`Qwen3.8-Flash-Next-BF16.ngram`](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-FP8-Infernix/blob/main/Qwen3.8-Flash-Next-BF16.ngram) | BF16 (Qwen's) | 109,227,196,416 | [FP8-Infernix](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-FP8-Infernix) |
| [`Qwen3.8-Flash-Next-BF16-P12.ngram`](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-FP8-Infernix/blob/main/Qwen3.8-Flash-Next-BF16-P12.ngram) | BF16 P12: the BF16 values bit for bit in 12.8 bits each | 81,920,397,312 | [FP8-Infernix](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-FP8-Infernix) |
| [`Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-Infernix.ngram`](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-Infernix/blob/main/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-Infernix.ngram) | IQ4_NL, 4.5 bits (the GGUF's) | 29,127,258,112 | [GSQ-RCO-IQ3_S-Infernix](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-Infernix) |
| [`Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix.ngram`](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix/blob/main/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix.ngram) (**recommended for the FP4-Local conversions**) | NVFP4, 4.5 bits (NVIDIA FP4-Local's) | 29,127,258,112 | [NVIDIA-FP4-Local-Infernix](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix) |

The NVFP4 and NVFP4-QAD conversions were measured with the FP8 table, IQ3_S with its IQ4_NL table,
FP8 with BF16, both FP4-Local conversions with FP4-Local's NVFP4 table; the uncensored, Huihui,
Swift and NVFP4-QAD repositories carry none
([n-gram table formats](docs/qwen3_8-flash-next.md#n-gram-table-formats)). IQ3_S and FP8 need
Infernix `windows-2026.10.18` or later, the uncensored conversion `windows-2026.10.09.2`, the
NVFP4-QAD conversions `main` at `eac2b3d8` or later (a release after `windows-2026.11.07`), the DFlash2
drafter a build whose `--help` lists `--draft-model`, the BF16 P12 volume `main` at `fed37c0e` or later
(a release after `windows-2026.11.20`); older builds accept only an artifact's own n-gram table or BF16.
The BF16 P12 volume gives the same output as the BF16 one in three quarters of the space; it reads as
many blocks per token ([BF16 P12](docs/qwen3_8-flash-next.md#bf16-p12-n-gram-table)).

### Qwen3.8-27B

| Repository | Converted from | What it is |
|---|---|---|
| **[Qwen3.8-27B-NVIDIA-NVFP4-QAD-Infernix-Exact](https://huggingface.co/Wallawalla47/Qwen3.8-27B-NVIDIA-NVFP4-QAD-Infernix-Exact)** (**recommended**) | [nvidia/Qwen3.8-27B-NVFP4-QAD](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4-QAD) | NVIDIA's quantization-aware-distilled NVFP4 checkpoint, bit-exact (Infernix only), with MTP, the DFlash2 drafter and a proposal head; it runs at NVIDIA's served precision (4-bit and static 8-bit prompts, 16-bit decode). Against the NVIDIA NVFP4 conversion below: perplexity 4.3373 against 4.3472, plain decode 1.12x, DFlash2 1.04x (RTX 5090, INT8 KV). |
| [Qwen3.8-27B-NVIDIA-NVFP4-QAD-NInferV3](https://huggingface.co/Wallawalla47/Qwen3.8-27B-NVIDIA-NVFP4-QAD-NInferV3) | [nvidia/Qwen3.8-27B-NVFP4-QAD](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4-QAD) | The same checkpoint in NInfer's form (NInfer and Infernix), a Q8 head and FP8 embedding; same drafters and head. |
| [Qwen3.8-27B-NVIDIA-NVFP4-NInferV3](https://huggingface.co/Wallawalla47/Qwen3.8-27B-NVIDIA-NVFP4-NInferV3) | [nvidia/Qwen3.8-27B-NVFP4](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4) | NVIDIA's NVFP4 checkpoint with a DFlash2 drafter and a proposal head for `--lm-head-draft`. |
| [Qwen3.8-27B-Quasar-NVFP4-NInferV3](https://huggingface.co/Wallawalla47/Qwen3.8-27B-Quasar-NVFP4-NInferV3) | [QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4](https://huggingface.co/QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4) | The QAT-trained NVFP4 model, same drafter and head. |
| [Qwen3.8-27B-Uncensored-NVFP4-NInferV3](https://huggingface.co/Wallawalla47/Qwen3.8-27B-Uncensored-NVFP4-NInferV3) | [orcarouter/Qwen3.8-27B-Uncensored-NVFP4](https://huggingface.co/orcarouter/Qwen3.8-27B-Uncensored-NVFP4) | Abliterated (safety alignment largely removed; see its card), same drafter and head. |
| [Swift-Qwen3.8-27B-NVFP4-NInferV3](https://huggingface.co/Wallawalla47/Swift-Qwen3.8-27B-NVFP4-NInferV3) | [ukisai/Swift-Qwen3.8-27B-NVFP4](https://huggingface.co/ukisai/Swift-Qwen3.8-27B-NVFP4) | UkisAI's token-efficient fine-tune, converted like the NVIDIA artifact. Smoke-tested; quality and speed not measured. |
| [neroued/Qwen3.8-27B-nvfp4-NInfer](https://huggingface.co/neroued/Qwen3.8-27B-nvfp4-NInfer) | [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | NInfer's official NVFP4 artifact, the one [benchmarked](#qwen38-27b-infernix-vs-ninfer-and-ignis). |
| [neroued/Qwen3.8-27B-NInfer](https://huggingface.co/neroued/Qwen3.8-27B-NInfer) | [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | NInfer's official `groupwise-int` artifact. |

Every 27B NVFP4 artifact can also draft with
**[`drafter/Qwen3.8-27B-DSpine-b16-Infernix.infernix`](https://huggingface.co/Wallawalla47/Qwen3.8-27B-NVIDIA-NVFP4-QAD-Infernix-Exact/tree/main/drafter)**
in the QAD-Exact repository (1.53 GiB), Tencent's [DSpine drafter](https://huggingface.co/tencent/Qwen3.8-27B-DSpine-b16)
with its MLP, attention output and feature projection in NVFP4 (`--spec dspine --draft-model FILE --draft-tokens auto
--ngram-draft-tokens auto`; Infernix only, `main` at `e095b683a` or later; the figures include the full head's
screen, on `main` from 2026-11-27). At one request it decodes 12-17 % faster than the artifact's DFlash2 drafter (on
its screened full head) on code and 0-4 % on sampled docs; with two to eight requests decoding together, 2-8 % on
code and −2 to +10 % on sampled docs; on short chats 5-6 % slower, so it suits long agent and coding sessions
([benchmarks](#qwen38-27b-dspine-against-dflash2)). Measured on NVIDIA's NVFP4 and NVFP4-QAD artifacts; the
fine-tunes' acceptance is unmeasured.

### Qwen3.6

| Repository | Converted from | What it is |
|---|---|---|
| [neroued/Qwen3.6-27B-NInfer](https://huggingface.co/neroued/Qwen3.6-27B-NInfer) | [Qwen/Qwen3.6-27B](https://huggingface.co/Qwen/Qwen3.6-27B) | NInfer's official `groupwise-int` artifact. |
| [neroued/Qwen3.6-27B-nvfp4-NInfer](https://huggingface.co/neroued/Qwen3.6-27B-nvfp4-NInfer) | [Qwen/Qwen3.6-27B](https://huggingface.co/Qwen/Qwen3.6-27B) | NInfer's official NVFP4 artifact. |
| [neroued/Qwen3.6-35B-A3B-NInfer](https://huggingface.co/neroued/Qwen3.6-35B-A3B-NInfer) | [Qwen/Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) | NInfer's official `groupwise-int` MoE artifact, with a DFlash drafter. |

The `neroued` artifacts are NInfer's (loaded unchanged); their model cards are versioned in
[`model-cards/`](model-cards/) with the others.

### Qwen3.5-122B-A10B

A 122B mixture-of-experts model on one 32 GB GPU: the routed experts (60.75 GiB) live in host RAM
behind a VRAM expert cache, as for Flash-Next ([guide](docs/qwen3_5-122b.md)).

| Repository | Converted from | What it is |
|---|---|---|
| **[Ornith-1.5-122B-NVFP4-Infernix](https://huggingface.co/Wallawalla47/Ornith-1.5-122B-NVFP4-Infernix)** | [ornith-ai/Ornith-1.5-122B-NVFP4](https://huggingface.co/ornith-ai/Ornith-1.5-122B-NVFP4) | Every computed weight as the checkpoint stores it (NVFP4 experts, FP8 projections), plus the MTP drafter, the [DFlash2 drafter](https://huggingface.co/incoai/Ornith-1.5-122B-DFlash2) re-quantized, vision, a Q4 proposal head and the card's sampling defaults. About 64-97 tok/s plain decode depending on the text, 6,500 tok/s prefill at 32K; `--spec mtp --draft-tokens auto` (2 gated drafts) decodes 14 % faster at one request, and the decode split of 2026-10-30 adds 8-9 % to that on real code (3 % plain) ([performance](docs/qwen3_5-122b.md#performance-rtx-5090-one-request-bf16-kv-default-route)). |
| **[Ornith-1.5-122B-UNCENSORED-NVFP4-Infernix](https://huggingface.co/Wallawalla47/Ornith-1.5-122B-UNCENSORED-NVFP4-Infernix)** | [dealignai/Ornith-1.5-122B-UNCENSORED-NVFP4](https://huggingface.co/dealignai/Ornith-1.5-122B-UNCENSORED-NVFP4) | The refusal-removed export, every computed weight as it stores it (NVFP4 experts; per-row FP8 projections, shared experts and head), with the same drafters, vision, proposal head and its card's sampling defaults (temperature 0.6, presence penalty 0). Same prefill and decode as the original at the same settings ([guide](docs/qwen3_5-122b.md#ornith-15-122b-uncensored-nvfp4)). |

### Inkling 2 Mini

Thinking Machines' looped model, resident in VRAM ([guide](docs/inkling2-mini.md)).

| Repository | Converted from | What it is |
|---|---|---|
| **[Inkling-2-Mini-Infernix](https://huggingface.co/wallawalla47/Inkling-2-Mini-Infernix)** | [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | The checkpoint's NVFP4 and MXFP8 experts and BF16 weights bit-exact, with its DSpark drafter, vision tower and a token ranking for `--lm-head-draft`; one file of about 20.3 GB. Plain decode at 212 tok/s on an RTX 5090 (default route, one request); DSpark speeds depend on the text and are in the guide. Needs `main` at `a487ad24f` or later. The `drafter` folder adds incoai's DFlash2 drafter as a companion (515 MB, `--spec dflash2 --draft-model`; `main` at `6dbeb011d` or later). Apache 2.0. |

## Documentation

[Launcher](docs/launcher.md), [CLI](docs/cli.md), [serving](docs/serving.md), [Qwen3.8-Flash-Next](docs/qwen3_8-flash-next.md),
[Qwen3.5-122B-A10B](docs/qwen3_5-122b.md), [Inkling 2 Mini](docs/inkling2-mini.md), [perplexity](docs/perplexity.md),
[performance](docs/performance.md), [quality](docs/quality.md) and the [documentation map](docs/README.md).

## Contributing

Issues and pull requests of any kind are welcome: bug reports, questions, measurements on other GPUs
and machines (PCIe x16 especially), fixes, features and documentation.

## Support

Infernix is developed with Claude Code. To help pay for that subscription, you can
[sponsor me on GitHub](https://github.com/sponsors/Wallawalla47).

## Thanks

Infernix exists because of **[Neroued](https://github.com/Neroued)**, who created NInfer and built
the engine, artifact format and kernels this project grew from — thank you; please support NInfer's
creator [on Ko-fi](https://ko-fi.com/neroued). Thank you also to
**[Niko1221](https://github.com/Niko1221)**, creator of [Strata](https://github.com/Niko1221/Strata),
whose engine set the bar for Qwen3.8-Flash-Next on one GPU, whose transcription of the model's
mathematics and published measurements guided this implementation, and whose community's ideas
(including wangmeng's reasoning-loop recovery and eddoursul's host-thread placement) shaped several
features here.

And to everyone whose issues, pull requests, forks and research Infernix has drawn on:
[Michael Dementii](https://github.com/MichaelDementii),
[Minnnn](https://github.com/Minnnn),
[DuncanBetts](https://github.com/DuncanBetts),
[Valerio Dolci](https://github.com/ValerioDolci),
[Thireus](https://github.com/Thireus),
[remesis](https://github.com/remesis),
[Valeriy Selitskiy (iamwavecut)](https://github.com/iamwavecut),
[Hector Ramon Jimenez (hecrj)](https://github.com/hecrj),
[giveen](https://github.com/giveen),
[bingchengcc](https://github.com/bingchengcc),
[pkochubey](https://github.com/pkochubey),
[paq85](https://github.com/paq85),
[Macasacker](https://github.com/Macasacker),
[Sha1rholder](https://github.com/Sha1rholder),
[adubkov](https://github.com/adubkov),
[Gideon Zenz (gzenz)](https://github.com/gzenz),
[cometkim (Hyeseong Kim)](https://github.com/cometkim),
[Woesch-Nich](https://github.com/Woesch-Nich),
[Hundsbuah](https://github.com/Hundsbuah),
[lonelystarCX](https://github.com/lonelystarCX),
[gpillon](https://github.com/gpillon) (ignis),
[CaptainArni](https://github.com/CaptainArni),
[David Oelfke](https://github.com/Doelfke),
Fedor Suchkov, Yunado,
[IST-DASLab](https://github.com/IST-DASLab) (llmq), the authors of HyperQuant and Four Over Six,
the Qwen team for the models, and NVIDIA for the NVFP4 checkpoints.
