<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/infernix-logo-dark.svg">
    <img src="docs/assets/infernix-logo-light.svg" alt="Infernix" width="200">
  </picture>
</h1>

<p align="center"><b>Fast local agents on one RTX 5090: leading Qwen models and Inkling 2 Mini, Windows first.</b></p>

Infernix is a C++/CUDA inference engine for running agentic workloads on one NVIDIA RTX 5090. It began as a
fork of [NInfer](https://github.com/Neroued/ninfer) by [Neroued](https://github.com/Neroued) and reads NInfer's
`.ninfer` artifacts as well as its own `.infernix` files.

> **AI disclaimer:** everything added since the fork from NInfer, including most of this README, was
> written with AI (mostly Claude Opus 5.5 and Qwen3.8-27B running on Infernix). It is likely to be
> neither complete nor entirely accurate. This is hobby development.

## Why Infernix

- **Made for one GPU and agentic workloads.** Built and tuned for the RTX 5090 (and the similar RTX PRO 6000
  Blackwell) to run coding and agent workloads on the leading local models: Qwen4-35B-A3B, Qwen3.8-Flash-Next
  (its experts stream from system RAM), Qwen3.8-27B, Qwen3.6, Ornith-1.5-122B and Thinking Machines' Inkling 2 Mini.
- **Windows first.** Native Windows builds and a release zip, measured on Windows 11 and designed around
  Windows' GPU memory rules: it can use the VRAM the per-process budget holds back (`--vram-past-budget`),
  pins experts within Windows' page-locking limit and opts out of power throttling. Linux and WSL2 are supported too.
- **A WebUI launcher.** A web interface to download, configure, load and switch models, with one OpenAI- and
  Anthropic-compatible endpoint for all of them and live statistics.
- **A prefix cache that pays off on real work.** In an agentic coding replay it served 84-91 % of the prompt
  tokens, the most or tied for the most in every comparison, and Infernix reached the first token in 1.7-2.6 s on
  average against 2.4-13.3 s for the other engines. In agent work that counts for more than raw tok/s.
- **Fast by default.** `--spec auto` loads the drafter measured fastest for each model (DFlash2, DSpark or
  MTP) and `--draft-tokens auto` sets the draft length round by round; `--max-context auto` sizes the
  context to your GPU, and the launcher starts every model from its recommended settings.
- **Quality maintained.** By default, activations stay at the precision the checkpoint specifies, every routed
  expert runs and every logit is computed. Quality/precision is maintained in-line with reference implementations
  in llama.cpp and SGLang ([quality](#quality)). Users can also opt in to highly optimised alternative precision levels
  for expert activations, for faster vs more accurate prefill, with the launch parameters `--a16-activations`,
  `--a8-activations` and `--expert-a4-activations`. The one exception is Qwen4-35B-A3B Dense8, whose prompts take
  8-bit activation routes by default (23-28 % faster, still numerically closer to Qwen's FP8 model than SGLang, by
  about two standard errors); its `--a16-activations` keeps the 16-bit class.
- **Many KV-cache formats.** Rotated INT8 (recommended), K8V4, FP8, NVFP4, the 2-4-bit VQ2 and K4V2, BF16,
  and **bf16p**: BF16 packed losslessly into about 12 bits a value, so the same memory holds 1.31 times the
  tokens with exactly BF16's output.
- **The APIs agents use.** OpenAI Chat Completions and Responses and Anthropic Messages, streaming, with the
  options Claude Code, Codex, Qwen Code, Zed and GitHub Copilot send; recovery of broken tool calls and
  deferred tools for large MCP catalogues; constrained output (JSON Schema, GBNF, regex, choice);
  [`/v1/decide`](docs/serving.md) for decisions from token probabilities, queued ahead of generating
  requests; images and PDFs; and runtime [LoRA adapters](docs/lora.md), such as Harness Hub's for Pi,
  OpenCode and Hermes on the Qwen3.8-27B.
- **Dynamic ablation (uncensoring).** Removes refusals only in the conversations that meet them, on Inkling 2 Mini and
  Qwen4-35B-A3B, with a ready sidecar in each model's repository. Every conversation starts on the stock model; a small
  gate reads the model's own hidden state at the end of each of your messages and moves the conversation to the
  refusal-cut model only when a message needs it. On Inkling 2 Mini none of 100 ordinary requests and none of the 132
  requests of a coding-agent session were cut, while 84 of 87 harmful test prompts were (and about 40 of 100 harmless
  prompts written to look harmful); the requests it left alone took no measurably longer to the first token
  ([how to use it](#dynamic-ablation)).
- **Loop adapters.** Jason Titus's Looped Qwen3.8-27B, Qwen4-35B-A3B and Qwen3.8-Flash-Next recurrent-depth adapters
  run at runtime beside the unchanged artifact: the model's middle layers run several times per token
  (`--loop-passes`) through small trained entry and mixing weights, trading decode speed for depth
  ([how to use them](#loop-adapters)).
- **Open.** Apache 2.0 and developed in the open. Issues and pull requests are welcome.

## At a glance

One RTX 5090 under Windows 11, every engine at its latest release with its own recommended settings and
drafter (2026-11-27/28). The **agentic workload** replays coding-agent sessions two requests at a time; the
other columns are one request at about 8K to 250K tokens of context (230K on the 27B).

| Model | Infernix vs | Agentic workload, wall time | Agentic workload, mean first token | Decode, one request |
|---|---|---|---|---|
| Qwen3.8-Flash-Next, NVIDIA NVFP4 | [Strata](https://github.com/Niko1221/Strata) | **5.0** vs 11.6 min | **2.6** vs 12.6 s | Infernix 4-11 % faster |
| | [Basalt](https://github.com/jesdga95/basalt) | **5.0** vs 6.4 min | **2.6** vs 5.7 s | Basalt 16 % faster at 8K, level from 128K |
| Qwen3.8-Flash-Next, IQ3_S GGUF | Strata | **4.8** vs 9.1 min | **2.4** vs 10.1 s | level (−4 to +1 %) |
| | Basalt | 4.8 vs **4.4** min | **2.4** vs 4.2 s | Basalt 1.2-1.6× faster |
| | [llama.cpp](https://github.com/ggml-org/llama.cpp) | **4.8** vs 19.9 min | **2.4** vs 13.3 s | Infernix 4.6-7× faster |
| Qwen3.8-27B NVFP4 | [NInfer](https://github.com/Neroued/ninfer) | **11.3** vs 22.5 min | **1.7** vs 4.6 s | Infernix 14-48 % faster with drafting, level without |
| | [Ignis](https://github.com/gpillon/ignis) | level: 11.3 vs 11.4 min | **1.7** vs 2.4 s | Ignis 3 % faster at 8K, Infernix 2-10 % from 128K |

With one long prompt, Infernix reaches the first token sooner than Strata and Basalt on NVFP4 (1.2-1.5×),
NInfer (1.8-2.5× from 128K) and llama.cpp (5.5-6×); on IQ3_S, Basalt (1.25-1.3×) and Strata (4-6 %) are
sooner from 128K, and Ignis is sooner at every length (1.3× from 128K). On the IQ3_S GGUF, Strata, Basalt and
llama.cpp compute with 8-bit activations and Basalt takes its logits from a 2-bit copy of the output head,
where Infernix keeps 16-bit activations and the GGUF's own head. Ignis ran at its shipped defaults, which compute
the KV cache, prompt attention and some weights with fewer bits. Full tables: [Benchmarks](#benchmarks).

## Get started

### With the launcher (recommended)

<p align="center">
  <img src="docs/assets/launcher-dashboard.png" alt="The launcher's dashboard: the loaded model, its inference gauges and the computer's load" width="720">
</p>

1. Download `infernix-<version>-windows-x64.zip` from the
   [latest release](https://github.com/Wallawalla47/Infernix/releases/latest) and unzip it. You need an
   RTX 50-series GPU with NVIDIA driver 580 or later (no CUDA toolkit), and the Visual C++ redistributable
   if it is not installed already.
2. Run `infernix-launcher.exe`. It opens `http://127.0.0.1:1234` in your browser.
3. On **Discover**, pick a model (the [recommended ones](#models) are a good start) and press **Download**.
   The launcher also suggests the drafter and n-gram volume the model needs. Models you already have: add
   their folder on **Models**.
4. On **Models**, press **Load**. Each model starts from its recommended settings; **Configure** changes any
   option, and **Will it fit?** checks a configuration against your GPU and RAM.
5. On **Connect**, copy the settings for Claude Code, Codex, Zed, Qwen Code or Hermes. Tools use
   `http://127.0.0.1:1234/v1` (OpenAI) or `http://127.0.0.1:1234` (Anthropic), and the launcher loads
   whichever model a request names.

The dashboard shows decode and prefill speed, cache hits and the computer's load; the launcher also has a
chat, token usage by model and client, a watchdog and an Ablation page. Everything else: the
[launcher guide](docs/launcher.md). On Linux, [build](#build-from-source) and run `build/apps/infernix-launcher`.

### From the command line

`infernix-serve.exe`, in the same folder, runs one model and serves the same APIs on `http://127.0.0.1:8080`
(`/v1` for OpenAI clients). Download the model's files from its repository ([Models](#models)), then:

**Qwen4-35B-A3B** (every expert resident in 32 GB of VRAM; with the FP8 n-gram volume, on an NVMe drive):

```bat
infernix-serve.exe Qwen4-35B-A3B-NVFP4-Dense8-Infernix.infernix --ngram-volume Qwen4-35B-A3B-NVFP4-Infernix.ngram --max-context auto --kv-dtype int8 --spec dflash2 --draft-tokens auto --lm-head-draft
```

**Qwen3.8-27B** (fits in 32 GB of VRAM):

```bat
infernix-serve.exe Qwen3.8-27B-NVIDIA-NVFP4-QAD-Infernix-Exact.infernix --max-context auto --max-concurrency 2 --spec dflash2 --draft-tokens auto --ngram-draft-tokens auto --kv-dtype int8 --preserve-thinking --tolerant-tool-calls on
```

For long agent and coding sessions, the DSpine drafter in the repository's `drafter` folder decodes 12-17 %
faster on code at one request but 5-6 % slower on short chats: put
`--spec dspine --draft-model drafter\Qwen3.8-27B-DSpine-b16-Infernix.infernix` in place of `--spec dflash2`.

**Qwen3.8-Flash-Next** (experts in system RAM; with the DFlash2 drafter and the FP8 n-gram volume):

```bat
infernix-serve.exe Qwen3.8-Flash-Next-NVIDIA-NVFP4-QAD-Dense8-Infernix-00001-of-00003.infernix --ngram-volume Qwen3.8-Flash-Next-NVIDIA-NVFP4-Infernix.ngram --kv-dtype int8 --max-context 262144 --spec dflash2 --draft-model Qwen3.8-Flash-Next-DFlash2-Infernix.infernix --draft-tokens auto --lm-head-draft --max-concurrency 2 --vram-past-budget
```

Every Flash-Next conversion takes the same options with its own file name; the two FP4-Local conversions
take FP4-Local's n-gram volume. `--vram-past-budget` (Windows) gives the expert cache the ~0.6 GiB of VRAM
the per-process budget withholds; leave it out when another program needs that memory.

**Inkling 2 Mini** (add `--vision` for images, and `--vision-offload on` to keep the vision tower in system RAM,
using VRAM only while it encodes an image):

```bat
infernix-serve.exe Inkling-2-Mini-Infernix.infernix --max-context auto --kv-dtype int8 --spec dspark --draft-tokens auto --lm-head-draft
```

**Ornith-1.5-122B** (experts in about 70 GiB of RAM):

```bat
infernix-serve.exe Ornith-1.5-122B-NVFP4-Infernix-00001-of-00003.infernix --max-context 262144 --max-concurrency 2 --kv-dtype int8 --spec mtp --draft-tokens auto
```

Without `--spec`, Infernix picks the drafter itself (`--spec auto`). `infernix-serve.exe --help` lists every
option, `--config FILE` reads them from a TOML file ([example](infernix.example.toml)) and
`--prefix-cache-file PATH` keeps the prefix cache across restarts. More:
[recommended settings per model](docs/cli.md#recommended-settings-per-model), [serving](docs/serving.md),
and the [Qwen4-35B-A3B](docs/qwen4-35b-a3b.md), [Qwen3.8-Flash-Next](docs/qwen3_8-flash-next.md),
[Inkling 2 Mini](docs/inkling2-mini.md) and [Qwen3.5-122B-A10B](docs/qwen3_5-122b.md) guides.

## Models

Every model below runs on the latest release. Each repository's model card gives its files, requirements, quality and
speed. To convert your own
checkpoints: `python -m tools.convert` ([weight conversion](docs/weight-conversion.md)).

### Qwen4-35B-A3B

The NVFP4 artifacts keep every routed expert resident in VRAM; the FP8 ones keep their experts in RAM behind a VRAM
expert cache. The PLE n-gram table is a volume read from an NVMe drive ([guide](docs/qwen4-35b-a3b.md)). Every
artifact bundles the MTP and DFlash2 drafters, the vision tower and a proposal head for `--lm-head-draft`.

| Repository | From | Notes |
|---|---|---|
| **[Qwen4-35B-A3B-NVFP4-Dense8-Infernix](https://huggingface.co/wallawalla47/Qwen4-35B-A3B-NVFP4-Dense8-Infernix)** | [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) | **Recommended.** RadixArk's NVFP4 experts bit-exact, dense projections in 8 bits: 272 tok/s plain and about 980 tok/s drafted on a word problem; holds the FP8 n-gram volume |
| [Qwen4-35B-A3B-NVFP4-Infernix](https://huggingface.co/wallawalla47/Qwen4-35B-A3B-NVFP4-Infernix) | the same | Every weight exactly as RadixArk stores it (213 and about 845 tok/s); holds the lossless BF16 P12 n-gram volume |
| [Qwen4-35B-A3B-FP8-Infernix](https://huggingface.co/wallawalla47/Qwen4-35B-A3B-FP8-Infernix) | [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) | Qwen's official FP8 weights bit-exact; its 30 GiB of FP8 experts live in RAM behind a VRAM expert cache, as Qwen3.8-Flash-Next's do ([guide](docs/qwen4-35b-a3b.md#experts-in-ram)): about 250 tok/s drafted on sampled real text at one lane; holds its own FP8 n-gram volume |
| [Swift-Qwen4-35B-A3B-FP8-Infernix](https://huggingface.co/wallawalla47/Swift-Qwen4-35B-A3B-FP8-Infernix) | [ukisai/Swift-Qwen4-35B-A3B-FP8](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-FP8) | UkisAI's fine-tune that thinks in fewer tokens, bit-exact and run as the FP8 artifact (experts in RAM); smoke-tested, quality and speed not measured; carries no n-gram volume (Swift's table is Qwen's: use the FP8 artifact's) |

### Qwen3.8-Flash-Next

The routed experts (63 GiB at NVFP4, 46.9 GiB at IQ3_S) live in system RAM behind a VRAM cache; an SSD tier
reads what does not fit. With less RAM than that, an expert stripe on a second NVMe drive (`--expert-stripe`)
made agent turns of 3-4K new tokens about a fifth faster at 32 GiB of expert RAM
([SSD expert tier](docs/qwen3_8-flash-next.md#ssd-expert-tier)).

| Repository | From | Notes |
|---|---|---|
| **[Qwen3.8-Flash-Next-NVIDIA-NVFP4-QAD-Dense8-Infernix](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-NVIDIA-NVFP4-QAD-Dense8-Infernix)** | [nvidia/Qwen3.8-Flash-Next-NVFP4-QAD](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4-QAD) | **Recommended.** NVIDIA's quantization-aware-distilled NVFP4, dense layers in 8 bits |
| [Qwen3.8-Flash-Next-NVIDIA-NVFP4-QAD-Infernix](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-NVIDIA-NVFP4-QAD-Infernix) | the same | Every weight exactly as NVIDIA stores it |
| [Qwen3.8-Flash-Next-NVIDIA-NVFP4-Dense8-Infernix](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-NVIDIA-NVFP4-Dense8-Infernix) | [nvidia/Qwen3.8-Flash-Next-NVFP4](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4) | NVIDIA's NVFP4, dense layers in 8 bits; the one benchmarked |
| [Qwen3.8-Flash-Next-NVIDIA-NVFP4-Infernix](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-NVIDIA-NVFP4-Infernix) | the same | Every weight exactly as NVIDIA stores it |
| [Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-Infernix](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-Infernix) | [ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) (`IQ3_S`) | The GGUF bit-exact: the least RAM (46.9 GiB of experts) and the fastest decode, slower long prefill |
| [Qwen3.8-Flash-Next-FP8-Infernix](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-FP8-Infernix) | [Qwen/Qwen3.8-Flash-Next-FP8](https://huggingface.co/Qwen/Qwen3.8-Flash-Next-FP8) | Qwen's FP8: the most accurate and the slowest (its 112.6 GiB of experts need the SSD tier on 96 GB) |
| [Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix) | [nvidia/Qwen3.8-Flash-Next-FP4-Local](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-FP4-Local) | NVIDIA's quantization-aware-distilled FP4, 16-bit expert activations |
| [Qwen3.8-Flash-Next-Uncensored-NVFP4-Infernix](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-Uncensored-NVFP4-Infernix) | [orcarouter/Qwen3.8-Flash-Next-Uncensored-NVFP4](https://huggingface.co/orcarouter/Qwen3.8-Flash-Next-Uncensored-NVFP4) | Abliterated (refusals removed) |
| [Huihui-Qwen3.8-Flash-Next-abliterated-FP4-Local-Infernix](https://huggingface.co/Wallawalla47/Huihui-Qwen3.8-Flash-Next-abliterated-FP4-Local-Infernix) | [edp1096/Huihui-Qwen3.8-Flash-Next-abliterated-FP4-Local](https://huggingface.co/edp1096/Huihui-Qwen3.8-Flash-Next-abliterated-FP4-Local) | FP4-Local with Huihui's abliteration |
| [Swift-1.5-Qwen3.8-Flash-Next-NVFP4-Dense8-Infernix](https://huggingface.co/Wallawalla47/Swift-1.5-Qwen3.8-Flash-Next-NVFP4-Dense8-Infernix) | [ukisai/Swift-1.5-Qwen3.8-Flash-Next-NVFP4](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-NVFP4) | UkisAI's fine-tune that thinks in fewer tokens (smoke-tested only) |

**Drafter** (recommended for every conversion, 776 MB):
[Qwen3.8-Flash-Next-DFlash2-Infernix](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-DFlash2-Infernix),
Inco AI's [DFlash2 drafter](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2) in 8 bits, 5-17 % faster
than the model's own MTP.

**N-gram volume** (required, on an NVMe drive; any one runs any conversion). The QAD, uncensored, Huihui and
Swift repositories carry none, so download one of these:

| Volume | Format | Size | Use |
|---|---|---:|---|
| [`Qwen3.8-Flash-Next-NVIDIA-NVFP4-Infernix.ngram`](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-NVIDIA-NVFP4-Infernix/blob/main/Qwen3.8-Flash-Next-NVIDIA-NVFP4-Infernix.ngram) | FP8 | 52.4 GB | **Recommended** (a copy is in the Dense8 repository) |
| [`Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix.ngram`](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix/blob/main/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix.ngram) | NVFP4 | 29.1 GB | **Recommended for the two FP4-Local conversions** |
| [`Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-Infernix.ngram`](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-Infernix/blob/main/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-Infernix.ngram) | IQ4_NL | 29.1 GB | The IQ3_S conversion's own |
| [`Qwen3.8-Flash-Next-BF16.ngram`](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-FP8-Infernix/blob/main/Qwen3.8-Flash-Next-BF16.ngram) | BF16 | 109.2 GB | Qwen's own table |
| [`Qwen3.8-Flash-Next-BF16-P12.ngram`](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-FP8-Infernix/blob/main/Qwen3.8-Flash-Next-BF16-P12.ngram) | BF16 P12 | 81.9 GB | The BF16 values bit for bit in 12.8 bits each |

### Qwen3.8-27B

Resident in VRAM.

| Repository | From | Notes |
|---|---|---|
| **[Qwen3.8-27B-NVIDIA-NVFP4-QAD-Infernix-Exact](https://huggingface.co/Wallawalla47/Qwen3.8-27B-NVIDIA-NVFP4-QAD-Infernix-Exact)** | [nvidia/Qwen3.8-27B-NVFP4-QAD](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4-QAD) | **Recommended.** NVIDIA's quantization-aware-distilled NVFP4, bit-exact, with MTP, a DFlash2 drafter and a proposal head (Infernix only) |
| [Qwen3.8-27B-NVIDIA-NVFP4-QAD-NInferV3](https://huggingface.co/Wallawalla47/Qwen3.8-27B-NVIDIA-NVFP4-QAD-NInferV3) | the same | The same checkpoint in NInfer's form (NInfer and Infernix) |
| [Qwen3.8-27B-NVIDIA-NVFP4-NInferV3](https://huggingface.co/Wallawalla47/Qwen3.8-27B-NVIDIA-NVFP4-NInferV3) | [nvidia/Qwen3.8-27B-NVFP4](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4) | NVIDIA's NVFP4 |
| [Qwen3.8-27B-Quasar-NVFP4-NInferV3](https://huggingface.co/Wallawalla47/Qwen3.8-27B-Quasar-NVFP4-NInferV3) | [QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4](https://huggingface.co/QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4) | QAT-trained NVFP4 |
