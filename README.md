<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/infernix-logo-dark.svg">
    <img src="docs/assets/infernix-logo-light.svg" alt="Infernix" width="200">
  </picture>
</h1>

<p align="center"><b>Fast local agents on one RTX 5090, Windows first.</b></p>

Infernix is a C++/CUDA inference engine for running agentic workloads on one NVIDIA RTX 5090. It began as a
fork of [NInfer](https://github.com/Neroued/ninfer) by [Neroued](https://github.com/Neroued) and reads NInfer's
`.ninfer` artifacts as well as its own `.infernix` files.

It runs, newest first: **Muse Glimmer 1.5 30B**, **Mistral 5 Nano 95B**, **Qwen4-35B-A3B**, **Inkling 2 Mini**,
**Qwen3.8-Flash-Next**, **Qwen3.8-27B**, Qwen3.6 and Ornith-1.5-122B ([models and downloads](#models)).

> **AI disclaimer:** everything added since the fork from NInfer, including most of this README, was
> written with AI (mostly Claude Opus 5.5/5.6 and Qwen3.8-27B running on Infernix). It is likely to be
> neither complete nor entirely accurate. This is hobby development.

## At a glance

**The newest models on one RTX 5090, 24-29 December 2026.** The agentic workload replays coding-agent sessions with tool calls. Lower is better
except for speed; bold is the best of its group.

| | Agentic workload | First token, mean | Reply speed, one request | Distance from the original (KLD) |
|---|---:|---:|---:|---:|
| **[Muse Glimmer 1.5 30B](#muse-glimmer-15-30b-infernix-vs-basalt-vllm-ninfer-all-and-sglang)**, 4-bit weights | | | | |
| Infernix | **4.1 min** | **0.42 s** | **333 tok/s** | **0.020** |
| Basalt | 5.2 min | 0.92 s | 281 tok/s | 0.022 |
| vLLM | 5.8 min | 1.15 s | 203 tok/s | 0.032 |
| NInfer-all | 6.4 min | 1.09 s | 171 tok/s | **0.020** |
| SGLang | 7.1 min | 1.12 s | 190 tok/s | **0.020** |
| **[Mistral 5 Nano](#mistral-5-nano-infernix-vs-basalt-and-ninfer-all)**, 4-bit experts in RAM | | | | |
| Infernix | **5.6 min** | **1.23 s** | 372 tok/s | **0.0015** |
| Basalt | 7.2 min | 3.02 s | **375 tok/s** | 0.0061 |
| NInfer-all | 11.2 min | 3.90 s | 132 tok/s | 0.0043 |
| **[Qwen4-35B-A3B](#qwen4-35b-a3b-infernix-vs-basalt-ninfer-sglang-and-vllm)**, 4-bit weights | | | | |
| Infernix Dense8 | **3.8 min** | **0.23 s** | **611 tok/s** | 0.053 |
| Infernix non-Dense8 | 4.3 min | 0.30 s | 483 tok/s | **0.051** |
| Basalt | 4.3 min | 0.58 s | 554 tok/s | 0.054 |
| NInfer | 4.6 min | 0.27 s | 456 tok/s | 0.089 |
| SGLang | 7.0 min | 0.95 s | 253 tok/s | 0.087 |
| vLLM | 5.6 min | 0.72 s | 293 tok/s | 0.083 |
| **Qwen4-35B-A3B**, 8-bit weights | | | | |
| Infernix FP8 | 5.5 min | 0.88 s | 403 tok/s | **0.024** |
| Infernix FP8, 8-bit dense layers | **4.7 min** | **0.73 s** | **477 tok/s** | 0.025 |
| Basalt 8-bit | 5.2 min | 1.66 s | 384 tok/s | 0.027 |
| SGLang FP8 | 19.2 min | 4.24 s | 103 tok/s | 0.040 |

**Distance from the original (KLD)** is how far an engine's next-word probabilities are from those of the model maker's own release (the mean KL divergence over about 300 texts).
0 is identical. Compare it within a group only.

- **Muse Glimmer 1.5:** Infernix finishes first and writes fastest, with replies as close to Meta's model as the best. SGLang reads prompts more precisely.
- **Mistral 5 Nano:** Infernix finishes first and is the closest to Mistral's weights. A single reply is about as fast as Basalt's; with two at once each of Infernix's is 33 % faster.
- **Qwen4-35B-A3B, 4-bit:** Infernix writes fastest and gives its first token first, about level with Basalt in quality. Its whole workload took 12 % less time than
  Basalt's, with 6 % less text; Basalt was faster with one of the five seeds. Basalt and NInfer read new prompts 10-12 % faster.
- **Qwen4-35B-A3B, 8-bit:** Basalt stores the dense layers in 8 bits too, which Qwen's FP8 release keeps at 16. With the same choice (`--weights dense8`, an option) Infernix takes
  9 % less time and writes 24 % faster. By default it keeps the 16 bits and is the closest to Qwen's model: replies 5 % faster than Basalt's, the whole workload 6 % longer, with 30 % more text.
- **TrueTok**, a public benchmark, on Qwen4-35B-A3B: Infernix Dense8 and Basalt score level (83.5 % and 83.8 %), at 1,154 and 978 tok/s.

Infernix's 4-bit Qwen4-35B-A3B rows are from `windows-2026.12.29` itself, its others from builds of 23 to 28 December, whose changes are all in that release. [Benchmarks](#benchmarks) has every table, also for
[Inkling 2 Mini](#inkling-2-mini-infernix-vs-ninfer-basalt-and-llamacpp), [Qwen3.8-Flash-Next](#qwen38-flash-next-nvfp4-infernix-vs-strata-and-basalt) and
[Qwen3.8-27B](#qwen38-27b-infernix-vs-ninfer-and-ignis), last compared in November 2026.

## Why Infernix

- **Built for agents on one GPU.** Tuned for the RTX 5090 (and the similar RTX PRO 6000 Blackwell). Models too big for its
  VRAM keep their experts in system RAM, or on the SSD.
- **Windows first.** Native builds and a release zip, designed around Windows' GPU memory rules. Linux and WSL2 work too.
- **A launcher.** A web page to download, set up, load and switch models, with one OpenAI- and Anthropic-compatible
  address for all of them.
- **A prefix cache that pays off.** In agentic replays it served 84-91 % of the prompt tokens, so most turns start
  almost at once. With `--prefix-cache-file` it survives a restart.
- **Fast without tuning.** It picks the fastest measured drafter for each model (`--spec auto`), the draft length
  (`--draft-tokens auto`) and the longest context your GPU holds (`--max-context auto`).
- **Quick with repeated text.** What the conversation already holds is copied, and every token still verified: on Muse Glimmer 1.5 file
  edits ran 1.2-2.3 times as fast. Lists are continued the same way: a long JSON list was written
  22-73 % faster on four of five models ([figures](docs/ngram.md)).
- **Quality kept.** Every expert runs, and every word that the model could write stays possible. Activations keep at least the checkpoint's precision,
  with two exceptions: Qwen4-35B-A3B Dense8's dense layers read prompts at 8 bits (`--a16-activations` for 16), and Mistral 5 Nano's
  largest dense matrices are converted to 8 bits while loading (`--weights exact` keeps them). Measured
  [against each model's reference](#quality).
- **Repeatable or exact on request.** With `--reproducible` a request gets the same answer every time on the same build and GPU,
  whatever else is running. `--lossless` rounds every operation of the model correctly, for text and much more slowly.
- **Many KV-cache formats.** Rotated INT8 (recommended), K8V4, FP8, NVFP4, K4V2, BF16 and **bf16p**, which packs BF16
  without loss so the same memory holds 1.31 times the tokens.
- **The APIs agents use.** OpenAI Chat Completions and Responses and Anthropic Messages, with what Claude Code, Codex, Qwen
  Code, Zed and GitHub Copilot send; repair of broken tool calls; deferred tools for large MCP catalogues; constrained output
  (JSON Schema, GBNF, regex, choice); images, video and PDFs; and [`/v1/decide`](docs/serving.md) for quick decisions.
- **Adapters at run time.** [LoRA adapters](docs/lora.md), [loop adapters](#loop-adapters) that trade speed for depth, and
  [dynamic ablation](#dynamic-ablation), which switches an adapter on only for likely refusals.
- **Open.** Apache 2.0. Issues and pull requests are welcome.

## Get started

### With the launcher (recommended)

<p align="center">
  <img src="docs/assets/launcher-dashboard.png" alt="The launcher's dashboard: the loaded model, its inference gauges and the computer's load" width="720">
</p>

1. Download `infernix-<version>-windows-x64.zip` from the
   [latest release](https://github.com/Wallawalla47/Infernix/releases/latest) and unzip it. You need an
   RTX 50-series GPU with NVIDIA driver 580 or later (no CUDA toolkit). Keep the zip's files together: the
   programs need the DLLs beside them.
2. Run `infernix-launcher.exe`. It opens `http://127.0.0.1:1234` in your browser.
3. On **Discover**, pick a model (the [recommended ones](#models) are a good start) and press **Download**. It shows
   which models run on your PC.
   The launcher also suggests the drafter and n-gram volume the model needs. Models you already have: add
   their folder on **Models**.
4. On **Models**, press **Load**. Each model starts from its recommended settings; **Configure** changes any
   option, and **Will it fit?** checks a configuration against your GPU and RAM.
5. On **Connect**, copy the settings for Claude Code, Codex, Zed, Qwen Code or Hermes. Tools use
   `http://127.0.0.1:1234/v1` (OpenAI) or `http://127.0.0.1:1234` (Anthropic), and the launcher loads
   whichever model a request names.

The dashboard shows decode and prefill speed, cache hits and the computer's load; the launcher also has a
chat, token usage by model and client, a watchdog and Dynamic LoRA setup. Everything else: the
[launcher guide](docs/launcher.md). On Linux, [build](#build-from-source) and run `build/apps/infernix-launcher`.

### From the command line

`infernix-serve.exe`, in the same folder, runs one model and serves the same APIs on `http://127.0.0.1:8080` (`/v1` for
OpenAI clients). Download the model's files from its repository ([Models](#models)), then run its command. Add `--vision`
for images.

<details><summary><b>Muse Glimmer 1.5 30B</b></summary>

```bat
infernix-serve.exe Muse-Glimmer-1.5-30B-NVFP4-Infernix.infernix --max-context auto --kv-dtype int8 --spec dflash2 --draft-tokens auto --ngram-draft-tokens auto
```

`Muse-Glimmer-1.5-30B-INT8-Infernix.infernix`, the 8-bit version, takes the same options; it is closer to Meta's 16-bit model and slower
([comparison](#muse-glimmer-15-30b)).

</details>

<details><summary><b>Mistral 5 Nano</b> (experts in about 46 GiB of RAM)</summary>

```bat
infernix-serve.exe Mistral-5-Nano-95B-A7B-Infernix-00001-of-00002.infernix --max-context 262144 --kv-dtype int8 --spec auto
```

</details>

<details><summary><b>Qwen4-35B-A3B</b></summary>

Put the FP8 n-gram volume on an NVMe drive.

```bat
infernix-serve.exe Qwen4-35B-A3B-NVIDIA-NVFP4-Dense8-Infernix.infernix --ngram-volume Qwen4-35B-A3B-NVFP4-Infernix.ngram --max-context auto --kv-dtype int8 --spec dflash2 --draft-tokens auto --lm-head-draft --ngram-draft-tokens auto
```

For long agent sessions with one request at a time there is also Tencent's
[DSpine2 drafter](docs/qwen4-35b-a3b.md#tencents-dspine2-drafter): put
`--spec auto --draft-tokens auto --draft-model Qwen4-35B-A3B-DSpine2-NVFP4-Infernix.infernix` in place of the options from `--spec` on.

</details>

<details><summary><b>Inkling 2 Mini</b></summary>

```bat
infernix-serve.exe Inkling-2-Mini-Infernix.infernix --max-context auto --kv-dtype int8 --spec dspark --draft-tokens auto --lm-head-draft
```

With `--vision`, `--vision-offload on` keeps the vision tower in system RAM until an image comes.

</details>

<details><summary><b>Qwen3.8-Flash-Next</b> (experts in system RAM)</summary>

It takes the DFlash2 drafter and the FP8 n-gram volume.

```bat
infernix-serve.exe Qwen3.8-Flash-Next-NVIDIA-NVFP4-Dense8-Infernix-00001-of-00003.infernix --ngram-volume Qwen3.8-Flash-Next-NVIDIA-NVFP4-Infernix.ngram --kv-dtype int8 --max-context 262144 --spec dflash2 --draft-model Qwen3.8-Flash-Next-DFlash2-Infernix.infernix --draft-tokens auto --max-concurrency 2 --vram-past-budget
```

Every conversion takes the same options with its own file name; the two FP4-Local ones take FP4-Local's n-gram volume.
`--vram-past-budget` (Windows) uses about 0.6 GiB of VRAM that Windows holds back: leave it out if another program needs it.

</details>

<details><summary><b>Qwen3.8-27B</b></summary>

```bat
infernix-serve.exe Qwen3.8-27B-NVIDIA-NVFP4-QAD-Infernix-Exact.infernix --max-context auto --max-concurrency 2 --spec dflash2 --draft-tokens auto --ngram-draft-tokens auto --kv-dtype int8 --preserve-thinking --tolerant-tool-calls on
```

For long agent and coding sessions with one request at a time there is also the
[DSpine drafter](docs/performance/engine-comparison.md#qwen38-27b-dspine-against-dflash2) in the repository's `drafter` folder: put
`--spec dspine --draft-model drafter\Qwen3.8-27B-DSpine-b16-Infernix.infernix` in place of `--spec dflash2`.

</details>

<details><summary><b>Ornith-1.5-122B</b> (experts in about 70 GiB of RAM)</summary>

```bat
infernix-serve.exe Ornith-1.5-122B-NVFP4-Infernix-00001-of-00003.infernix --max-context 262144 --max-concurrency 2 --kv-dtype int8 --spec mtp --draft-tokens auto
```

</details>

`infernix-serve.exe --help` lists every option, `--config FILE` reads them from a file ([example](infernix.example.toml))
and `--prefix-cache-file PATH` keeps the prefix cache across restarts. More:
[recommended settings per model](docs/cli.md#recommended-settings-per-model) and [serving](docs/serving.md).

## Models

Newest first; **bold** is recommended. Each repository's card gives its files, requirements, quality and speed. To convert your own checkpoint:
[weight conversion](docs/weight-conversion.md).

### Muse Glimmer 1.5 30B

Meta's dense model, resident in VRAM ([guide](docs/muse-glimmer.md)). Choose NVFP4 for speed and long contexts, and INT8 to stay as close as possible to Meta's 16-bit model.

| Repository | From | Notes |
|---|---|---|
| **[Muse-Glimmer-1.5-30B-NVFP4-Infernix](https://huggingface.co/wallawalla47/Muse-Glimmer-1.5-30B-NVFP4-Infernix)** | [meta-models/Muse-Glimmer-1.5-30B-NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) | Meta's NVFP4 weights unchanged, with the vision tower and Meta's [DFlash2 drafter](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant); one file of 19.3 GB. Up to 1,048,576 tokens of context |
| [Muse-Glimmer-1.5-30B-INT8-Infernix](https://huggingface.co/wallawalla47/Muse-Glimmer-1.5-30B-INT8-Infernix) | [meta-models/Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) | [8-bit weights](docs/muse-glimmer.md#8-bit-weights) from Meta's BF16 release: perplexity 5.003 against BF16's 5.000 and NVFP4's 5.177. The same vision tower and drafter; one file of 33.2 GB. Up to 354,497 tokens of context |

### Mistral 5 Nano

Mistral's 95B mixture of experts with about 7B active, for text and images, with its experts in system RAM
([guide](docs/mistral5-nano.md)). It needs about 46 GiB of free RAM (64 GB installed).

| Repository | From | Notes |
|---|---|---|
| **[Mistral-5-Nano-95B-A7B-Infernix](https://huggingface.co/wallawalla47/Mistral-5-Nano-95B-A7B-Infernix)** | [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) | Mistral's MXFP4 experts and 16-bit dense weights as published, with the vision encoder and the MTP drafter; two files of 62.9 GB in all. Mistral's licence requires a separate licence for hosted services and for companies with more than 1 billion US dollars of yearly revenue |

### Qwen4-35B-A3B

NVFP4 fits in VRAM. FP8 keeps its experts in system RAM. Each artifact includes the MTP and DFlash2 drafters
and the vision tower ([guide](docs/qwen4-35b-a3b.md)). Download one n-gram volume from the table below as well.

| Repository | From | Notes |
|---|---|---|
| **[Qwen4-35B-A3B-NVIDIA-NVFP4-Dense8-Infernix](https://huggingface.co/wallawalla47/Qwen4-35B-A3B-NVIDIA-NVFP4-Dense8-Infernix)** | [nvidia/Qwen4-35B-NVFP4](https://huggingface.co/nvidia/Qwen4-35B-NVFP4) | **Recommended.** NVIDIA's NVFP4 experts bit-exact, dense projections in 8 bits |
| **[Qwen4-35B-A3B-FP8-Infernix](https://huggingface.co/wallawalla47/Qwen4-35B-A3B-FP8-Infernix)** | [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) | **Recommended for quality.** Qwen's official FP8 weights bit-exact, with 30 GiB of experts in RAM ([guide](docs/qwen4-35b-a3b.md#experts-in-ram)): [slower](#qwen4-35b-a3b-infernix-vs-basalt-ninfer-sglang-and-vllm), and faster with `--weights dense8`, in `windows-2026.12.29` and later |
| [Qwen4-35B-A3B-NVIDIA-NVFP4-Infernix](https://huggingface.co/wallawalla47/Qwen4-35B-A3B-NVIDIA-NVFP4-Infernix) | [nvidia/Qwen4-35B-NVFP4](https://huggingface.co/nvidia/Qwen4-35B-NVFP4) | Every weight exactly as NVIDIA stores it |
| [Qwen4-35B-A3B-NVFP4-Dense8-Infernix](https://huggingface.co/wallawalla47/Qwen4-35B-A3B-NVFP4-Dense8-Infernix) | [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) | RadixArk's NVFP4 experts bit-exact, dense projections in 8 bits |
| [Qwen4-35B-A3B-NVFP4-Infernix](https://huggingface.co/wallawalla47/Qwen4-35B-A3B-NVFP4-Infernix) | [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) | Every weight exactly as RadixArk stores it |
| [Swift-Qwen4-35B-A3B-FP8-Infernix](https://huggingface.co/wallawalla47/Swift-Qwen4-35B-A3B-FP8-Infernix) | [ukisai/Swift-Qwen4-35B-A3B-FP8](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-FP8) | UkisAI's fine-tune that thinks in fewer tokens, bit-exact, experts in RAM (smoke-tested only) |
| [Qwen4-35B-A3B-Unbound-NVFP4-Infernix](https://huggingface.co/wallawalla47/Qwen4-35B-A3B-Unbound-NVFP4-Infernix) | [Unbound v2.0 BF16](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound) | 26.0 GB, one file. NVFP4 experts in VRAM. Defaults to `--weights dense8` |
| [Qwen4-35B-A3B-Unbound-FP8-Infernix](https://huggingface.co/wallawalla47/Qwen4-35B-A3B-Unbound-FP8-Infernix) | [Unbound v2.0 BF16](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound) | 40.1 GB, two files. FP8 experts in RAM behind a VRAM cache. Defaults to `--weights exact` |

[Qwen4-35B-A3B-Unbound by nokeep](https://nokeep.ai) needs a build with [Unbound support](docs/qwen4-35b-a3b.md#unbound-v20).
Both artifacts keep BF16 dense weights on disk. Choose `--weights exact` to keep them or `--weights dense8` to convert
the large projections and output head to 8 bits at load. Use the BF16 P12 table below for the original PLE values.

**N-gram volume (PLE)** — choose **one** for all your Qwen4-35B-A3B conversions. Store it on an NVMe drive
and pass its path with `--ngram-volume`. Both FP8 files are the same size, but they use
[different rounding](docs/qwen4-35b-a3b.md#n-gram-tables).

| Volume | Format | Size | Use |
|---|---|---:|---|
| [`Qwen4-35B-A3B-NVFP4-Infernix.ngram`](https://huggingface.co/wallawalla47/Qwen4-35B-A3B-NVFP4-Dense8-Infernix/blob/main/Qwen4-35B-A3B-NVFP4-Infernix.ngram) | FP8 | 20.5 GB | **Recommended for NVIDIA and RadixArk NVFP4**, including both Dense8 conversions |
| [`Qwen4-35B-A3B-FP8-Infernix.ngram`](https://huggingface.co/wallawalla47/Qwen4-35B-A3B-FP8-Infernix/blob/main/Qwen4-35B-A3B-FP8-Infernix.ngram) | FP8 | 20.5 GB | **Recommended for Qwen FP8 and Swift FP8**. Matches Qwen’s official FP8 table |
| [`Qwen4-35B-A3B-BF16-P12.ngram`](https://huggingface.co/wallawalla47/Qwen4-35B-A3B-NVFP4-Infernix/blob/main/Qwen4-35B-A3B-BF16-P12.ngram) | BF16 P12 | 34.5 GB | Preserves every value of Qwen’s original BF16 table with lossless packing |

**DSpine2 drafter** (optional, any Qwen4-35B-A3B artifact, 389 MB, for long agent sessions at one request):
[Qwen4-35B-A3B-DSpine2-NVFP4-Infernix](https://huggingface.co/wallawalla47/Qwen4-35B-A3B-DSpine2-NVFP4-Infernix),
Tencent's [DSpine2](https://huggingface.co/tencent/Qwen4-35B-A3B-DSpine2-b8/tree/52c91fbb36fb9e9e6de6300869b931fd9b18c97e) (its first version) in NVFP4. In the launcher, download it on
**Discover** and choose it on the model's **Configure** page; without it the bundled DFlash2 drafter runs.

### Inkling 2 Mini

Thinking Machines' looped model, resident in VRAM ([guide](docs/inkling2-mini.md)).

| Repository | From | Notes |
|---|---|---|
| **[Inkling-2-Mini-Infernix](https://huggingface.co/wallawalla47/Inkling-2-Mini-Infernix)** | [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | The checkpoint bit-exact, with its DSpark drafter, vision tower and a token ranking for `--lm-head-draft`; one file of about 20.3 GB |

**DFlash2 drafter** (515 MB): incoai's drafter in the repository's
[`drafter`](https://huggingface.co/wallawalla47/Inkling-2-Mini-Infernix/tree/main/drafter) folder, faster than
DSpark on short prompts and slower on long contexts and in agentic use
([measured](docs/inkling2-mini.md#speed-and-memory-against-dspark)).

### Qwen3.8-Flash-Next

The experts (63 GiB at NVFP4, 46.9 GiB at IQ3_S) live in system RAM; what does not fit is read from the SSD, which a second
NVMe drive can speed up ([SSD expert tier](docs/qwen3_8-flash-next.md#ssd-expert-tier), [guide](docs/qwen3_8-flash-next.md)).

| Repository | From | Notes |
|---|---|---|
| **[Qwen3.8-Flash-Next-NVIDIA-NVFP4-Dense8-Infernix](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-NVIDIA-NVFP4-Dense8-Infernix)** | [nvidia/Qwen3.8-Flash-Next-NVFP4](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4) | **Recommended.** NVIDIA's NVFP4, dense layers in 8 bits; the one benchmarked. Holds the FP8 n-gram volume |
| [Qwen3.8-Flash-Next-NVIDIA-NVFP4-Infernix](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-NVIDIA-NVFP4-Infernix) | the same | Every weight exactly as NVIDIA stores it |
| **[Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix)** | [nvidia/Qwen3.8-Flash-Next-FP4-Local](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-FP4-Local) | **Recommended for quality.** NVIDIA's quantization-aware-distilled FP4, 16-bit expert activations: closer to Qwen's FP8 model than NVFP4 Dense8 ([KL divergence](docs/qwen3_8-flash-next.md#nvidia-fp4-local-checkpoint) 0.042 against 0.049) and 3 % slower for one request. Holds its own, smaller n-gram volume |
| [Qwen3.8-Flash-Next-NVIDIA-NVFP4-QAD-Dense8-Infernix](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-NVIDIA-NVFP4-QAD-Dense8-Infernix) | nvidia/Qwen3.8-Flash-Next-NVFP4-QAD (not public at the moment) | NVIDIA's experimental quantization-aware-distilled NVFP4, dense layers in 8 bits: lower perplexity, but [further from Qwen's model](docs/qwen3_8-flash-next.md#nvidia-nvfp4-qad-checkpoint) |
| [Qwen3.8-Flash-Next-NVIDIA-NVFP4-QAD-Infernix](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-NVIDIA-NVFP4-QAD-Infernix) | the same | Every weight exactly as NVIDIA stores it |
| [Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-Infernix](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-Infernix) | [ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) (`IQ3_S`) | The GGUF bit-exact: the least RAM (46.9 GiB of experts) and the fastest decode, slower long prefill |
| [Qwen3.8-Flash-Next-FP8-Infernix](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-FP8-Infernix) | [Qwen/Qwen3.8-Flash-Next-FP8](https://huggingface.co/Qwen/Qwen3.8-Flash-Next-FP8) | Qwen's FP8: the most accurate and the slowest (its 112.6 GiB of experts need the SSD tier on 96 GB) |
| [Qwen3.8-Flash-Next-Uncensored-NVFP4-Infernix](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-Uncensored-NVFP4-Infernix) | [orcarouter/Qwen3.8-Flash-Next-Uncensored-NVFP4](https://huggingface.co/orcarouter/Qwen3.8-Flash-Next-Uncensored-NVFP4) | Abliterated (refusals removed) |
| [Huihui-Qwen3.8-Flash-Next-abliterated-FP4-Local-Infernix](https://huggingface.co/Wallawalla47/Huihui-Qwen3.8-Flash-Next-abliterated-FP4-Local-Infernix) | [edp1096/Huihui-Qwen3.8-Flash-Next-abliterated-FP4-Local](https://huggingface.co/edp1096/Huihui-Qwen3.8-Flash-Next-abliterated-FP4-Local) | FP4-Local with Huihui's abliteration |
| [Swift-1.5-Qwen3.8-Flash-Next-NVFP4-Dense8-Infernix](https://huggingface.co/Wallawalla47/Swift-1.5-Qwen3.8-Flash-Next-NVFP4-Dense8-Infernix) | [ukisai/Swift-1.5-Qwen3.8-Flash-Next-NVFP4](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-Flash-Next-NVFP4) | UkisAI's fine-tune that thinks in fewer tokens (smoke-tested only) |

**Drafter** (recommended for every conversion, 776 MB):
[Qwen3.8-Flash-Next-DFlash2-Infernix](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-DFlash2-Infernix),
Inco AI's [DFlash2 drafter](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2) in 8 bits, faster than the
model's own MTP.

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
| [Qwen3.8-27B-Uncensored-NVFP4-NInferV3](https://huggingface.co/Wallawalla47/Qwen3.8-27B-Uncensored-NVFP4-NInferV3) | [orcarouter/Qwen3.8-27B-Uncensored-NVFP4](https://huggingface.co/orcarouter/Qwen3.8-27B-Uncensored-NVFP4) | Abliterated (safety alignment largely removed) |
| [Swift-Qwen3.8-27B-NVFP4-NInferV3](https://huggingface.co/Wallawalla47/Swift-Qwen3.8-27B-NVFP4-NInferV3) | [ukisai/Swift-Qwen3.8-27B-NVFP4](https://huggingface.co/ukisai/Swift-Qwen3.8-27B-NVFP4) | UkisAI's token-efficient fine-tune (smoke-tested only) |
| [neroued/Qwen3.8-27B-nvfp4-NInfer](https://huggingface.co/neroued/Qwen3.8-27B-nvfp4-NInfer) | [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | NInfer's official NVFP4 artifact; the one benchmarked |
| [neroued/Qwen3.8-27B-NInfer](https://huggingface.co/neroued/Qwen3.8-27B-NInfer) | the same | NInfer's official `groupwise-int` artifact |

**DSpine drafter** (any 27B NVFP4 artifact, 1.53 GiB, for long agent and coding sessions):
[`drafter/Qwen3.8-27B-DSpine-b16-Infernix.infernix`](https://huggingface.co/Wallawalla47/Qwen3.8-27B-NVIDIA-NVFP4-QAD-Infernix-Exact/tree/main/drafter)
in the QAD-Exact repository, Tencent's [DSpine drafter](https://huggingface.co/tencent/Qwen3.8-27B-DSpine-b16)
with parts in NVFP4 (`--spec dspine --draft-model FILE`).

### Qwen3.6

| Repository | From | Notes |
|---|---|---|
| [neroued/Qwen3.6-27B-NInfer](https://huggingface.co/neroued/Qwen3.6-27B-NInfer) | [Qwen/Qwen3.6-27B](https://huggingface.co/Qwen/Qwen3.6-27B) | NInfer's official `groupwise-int` artifact |
| [neroued/Qwen3.6-27B-nvfp4-NInfer](https://huggingface.co/neroued/Qwen3.6-27B-nvfp4-NInfer) | the same | NInfer's official NVFP4 artifact |
| [neroued/Qwen3.6-35B-A3B-NInfer](https://huggingface.co/neroued/Qwen3.6-35B-A3B-NInfer) | [Qwen/Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) | NInfer's official `groupwise-int` MoE artifact, with a DFlash drafter |

The `neroued` artifacts are NInfer's, loaded unchanged; every card's source is versioned in
[`model-cards/`](model-cards/).

### Qwen3.5-122B-A10B

The routed experts (60.75 GiB) live in system RAM behind a VRAM cache ([guide](docs/qwen3_5-122b.md)).

| Repository | From | Notes |
|---|---|---|
| **[Ornith-1.5-122B-NVFP4-Infernix](https://huggingface.co/Wallawalla47/Ornith-1.5-122B-NVFP4-Infernix)** | [ornith-ai/Ornith-1.5-122B-NVFP4](https://huggingface.co/ornith-ai/Ornith-1.5-122B-NVFP4) | The checkpoint's weights as stored, with its MTP drafter, the [DFlash2 drafter](https://huggingface.co/incoai/Ornith-1.5-122B-DFlash2), vision and a proposal head |
| **[Ornith-1.5-122B-UNCENSORED-NVFP4-Infernix](https://huggingface.co/Wallawalla47/Ornith-1.5-122B-UNCENSORED-NVFP4-Infernix)** | [dealignai/Ornith-1.5-122B-UNCENSORED-NVFP4](https://huggingface.co/dealignai/Ornith-1.5-122B-UNCENSORED-NVFP4) | The refusal-removed export, with the same drafters, vision and proposal head |

### Adapters and sidecars

Each loads at startup beside the unchanged artifact, and the launcher's **Configure** page has a field for each. The
commands below download with `hf` (`pip install -U huggingface_hub`).

#### Dynamic ablation

**Prefer dynamic LoRA when your model has a matching gate and adapter.** The gate checks each
templated user turn. If it fires, Infernix replays the prompt with the adapter before replying and
remembers that decision for follow-ups. Replay adds first-token latency. Raw prompts stay stock.

| Model | Gate download | Suggested LoRA on Hugging Face |
|---|---|---|
| Muse Glimmer 1.5 30B | [NVFP4](https://huggingface.co/wallawalla47/Muse-Glimmer-1.5-30B-NVFP4-Infernix/resolve/main/ablation/gate-v1/gate.safetensors) · [INT8](https://huggingface.co/wallawalla47/Muse-Glimmer-1.5-30B-INT8-Infernix/resolve/main/ablation/gate-v1/gate.safetensors) | [meepen, 59.3 MiB](https://huggingface.co/meepen/Muse-Glimmer-1.5-30B-heretic-v2-lora) for NVFP4 · [MuXodious, 7.4 MiB](https://huggingface.co/MuXodious/Muse-Glimmer-1.5-30B-SCA-LoRA) for INT8 |
| Mistral 5 Nano | [Nano](https://huggingface.co/wallawalla47/Mistral-5-Nano-95B-A7B-Infernix/resolve/main/ablation/gate-v1/gate.safetensors) | [Heretic rank 2, 1.4 MiB](https://huggingface.co/wallawalla47/Mistral-5-Nano-95B-A7B-Infernix/tree/main/ablation/Mistral-5-Nano-Heretic-r2-004), in the model's own repository ([how to use it](#mistral-5-nano-with-heretic)) · [abliter8-ai NemoChonk, 2.22 MiB](https://huggingface.co/abliter8-ai/NemoChonk-Nano-95B-A7B-GSQ-RCO-EXL3-3.02bpw-Abliteration-LoRA) · built for a different quantization |
| Qwen4-35B-A3B | [Qwen4 gate](https://huggingface.co/wallawalla47/Qwen4-35B-A3B-NVFP4-Dense8-Infernix/resolve/main/ablation/refusal-cut-v1-qwen4-35b-a3b/refusal-cut-v1-qwen4-35b-a3b.safetensors) | [JoseCarlosGarcia95, 0.95 MiB](https://huggingface.co/JoseCarlosGarcia95/Qwen4-35B-A3B-Abliterated-LoRA) for NVFP4 Dense8 · [caglios, 66.4 MiB](https://huggingface.co/caglios/Qwen4-35B-A3B-heretic-v2-trial25-lora) for other conversions |
| Inkling 2 Mini | [Inkling gate](https://huggingface.co/wallawalla47/Inkling-2-Mini-Infernix/resolve/main/ablation/refusal-cut-v1-inkling2-mini/refusal-cut-v1-inkling2-mini.safetensors) | [OpenUncensored, 0.83 MiB](https://huggingface.co/OpenUncensored/Inkling-2-Mini-Uncensored-LoRA) |
| Qwen3.8-Flash-Next | [NVFP4 Dense8](https://huggingface.co/wallawalla47/Qwen3.8-Flash-Next-NVIDIA-NVFP4-Dense8-Infernix/resolve/main/ablation/refusal-cut-v2-q38-flash-next-qad/refusal-cut-v2-q38-flash-next-qad.safetensors) · [QAD](https://huggingface.co/wallawalla47/Qwen3.8-Flash-Next-NVIDIA-NVFP4-QAD-Infernix/resolve/main/ablation/refusal-cut-v2-q38-flash-next-qad/refusal-cut-v2-q38-flash-next-qad.safetensors) | [loraforge, 303 MiB](https://huggingface.co/loraforge/qwen3.8-flash-next-orcarouter-r1) |
| Qwen3.8-27B QAD | [27B QAD gate](https://huggingface.co/wallawalla47/Qwen3.8-27B-NVIDIA-NVFP4-QAD-Infernix-Exact/resolve/main/ablation/refusal-cut-v1-q38-27b-qad/refusal-cut-v1-q38-27b-qad.safetensors) | [PhalaCloud, 12.4 MiB](https://huggingface.co/PhalaCloud/Qwen3.8-27B-Uncensored-LoRA) |
| Other Qwen3.5-family models | Local fitted gate required | Bring a matching PEFT adapter |

**More conversions** — Select the gate for the file you actually run.

- Qwen4-35B-A3B NVIDIA · [NVFP4](https://huggingface.co/wallawalla47/Qwen4-35B-A3B-NVIDIA-NVFP4-Infernix/resolve/main/ablation/gate-v1/gate.safetensors) · [NVFP4 Dense8](https://huggingface.co/wallawalla47/Qwen4-35B-A3B-NVIDIA-NVFP4-Dense8-Infernix/resolve/main/ablation/gate-v1/gate.safetensors)
- Flash-Next · [NVIDIA NVFP4](https://huggingface.co/wallawalla47/Qwen3.8-Flash-Next-NVIDIA-NVFP4-Infernix/resolve/main/ablation/gate-v1/gate.safetensors) · [FP4 Local](https://huggingface.co/wallawalla47/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix/resolve/main/ablation/gate-v1/gate.safetensors) · [IQ3_S](https://huggingface.co/wallawalla47/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-Infernix/resolve/main/ablation/gate-v1/gate.safetensors) · [FP8](https://huggingface.co/wallawalla47/Qwen3.8-Flash-Next-FP8-Infernix/resolve/main/ablation/gate-v1/gate.safetensors)
- Qwen3.8-27B NInfer · [NVIDIA NVFP4](https://huggingface.co/wallawalla47/Qwen3.8-27B-NVIDIA-NVFP4-NInferV3/resolve/main/ablation/gate-v1/gate.safetensors) · [NVIDIA QAD (shared from Exact)](https://huggingface.co/wallawalla47/Qwen3.8-27B-NVIDIA-NVFP4-QAD-NInferV3/resolve/main/ablation/gate-v1/gate.safetensors)

**Launcher** — Open **Dynamic LoRA**, pick a configuration and download the recommended adapter
or enter another Hugging Face repository. Save the gate in a model folder, click **Rescan**, check
the pairing and save. Load the configuration from **Models**.

**CLI or server** — Download the gate above as `gate.safetensors`. For example, with Qwen3.8-27B QAD:

```bat
hf download PhalaCloud/Qwen3.8-27B-Uncensored-LoRA adapter_config.json adapter_model.safetensors --local-dir adapters/phala
infernix-serve.exe Qwen3.8-27B-NVIDIA-NVFP4-QAD-Infernix-Exact.infernix --dynamic-lora adapters/phala --ablation-gate gate.safetensors
```

Use a [supported LoRA](docs/lora.md#dynamic-lora) for your exact base and a gate fitted
with your conversion and chat template. Check the artifact ID even if the filenames match.
Some linked files also contain a direction cut. Only the gate is read.
You can also [export a standalone gate](docs/ablate-fitting.md#export-a-gate) from a fitted run.
Leave `--ablate` and `--dynamic-ablation` unset with this pair. A LoRA for every request, such as a coding-agent adapter,
can run beside it with `--lora`: selected conversations then run with both ([details](docs/lora.md#an-always-on-adapter-beside-it)).

##### Mistral 5 Nano with Heretic

The [Heretic adapter](https://huggingface.co/wallawalla47/Mistral-5-Nano-95B-A7B-Infernix/tree/main/ablation/Mistral-5-Nano-Heretic-r2-004) and the gate it runs with are in
[Nano's repository](https://huggingface.co/wallawalla47/Mistral-5-Nano-95B-A7B-Infernix#dynamic-lora). If you downloaded the whole repository, you have both. If not, run the first line in the folder that
holds the two model parts. The second line starts the server there:

```bat
hf download wallawalla47/Mistral-5-Nano-95B-A7B-Infernix ablation/Mistral-5-Nano-Heretic-r2-004/adapter_config.json ablation/Mistral-5-Nano-Heretic-r2-004/adapter_model.safetensors ablation/gate-v1/gate.safetensors --local-dir .
infernix-serve.exe Mistral-5-Nano-95B-A7B-Infernix-00001-of-00002.infernix --max-context 262144 --kv-dtype int8 --spec auto --dynamic-lora ablation/Mistral-5-Nano-Heretic-r2-004 --ablation-gate ablation/gate-v1/gate.safetensors
```

`--dynamic-lora` takes the adapter's folder, `--ablation-gate` the gate's file. In the launcher, click **Rescan** on **Models**, open **Dynamic LoRA**,
choose the Nano configuration, then the folder `ablation/Mistral-5-Nano-Heretic-r2-004` and the gate `ablation/gate-v1/gate.safetensors`, save, and load the model again.
The **Gate** column under **Recent requests** shows which requests ran with the adapter.

It is [stakeval0's Heretic adapter](https://huggingface.co/stakeval0/Mistral-5-Nano-Basalt-Heretic-LoRA-r2), fitted on Basalt's version of Nano and converted for Infernix. It can reduce refusals,
also of unsafe requests. I have not measured its effect on refusals or on the quality of the answers. The gate is not exact either: in
[its test](https://huggingface.co/wallawalla47/Mistral-5-Nano-95B-A7B-Infernix/blob/main/ablation/gate-v1/README.md) it missed about half of the unsafe prompts of XSTest and picked 27 of 100 harmless ones of JailbreakBench.

If you lack a compatible adapter, [dynamic direction cuts](docs/ablate.md#dynamic-ablation) remain available with
`--ablate FILE --dynamic-ablation on`.

#### Loop adapters

Download the adapter into a folder of its own (it must hold one `ckpt_*.safetensors` with its `.json`) and name that
folder with `--loop-adapter`. These repositories carry a copy in `loop-adapter/`: Qwen4-35B-A3B NVFP4,
NVFP4-Dense8, FP8 and Swift FP8 (not the two NVIDIA ones), and Flash-Next NVIDIA NVFP4, Dense8, IQ3_S, FP8 and FP4-Local:

```bat
hf download wallawalla47/Qwen4-35B-A3B-NVFP4-Dense8-Infernix --include "loop-adapter/*" --local-dir .
infernix-serve.exe Qwen4-35B-A3B-NVFP4-Dense8-Infernix.infernix <your usual options> --loop-adapter loop-adapter --loop-passes 3
```

The 27B's is in its author's repository (any Qwen3.8-27B artifact):

```bat
hf download sliderforthewin/Looped-Qwen3.8-27B --include "v3.1/ckpt_200.*" --local-dir Looped-Qwen3.8-27B
infernix-serve.exe <Qwen3.8-27B artifact> <your usual options> --loop-adapter Looped-Qwen3.8-27B\v3.1 --loop-passes 3
```

`--loop-passes N` (1-8, 1 being the base model) sets the depth, by default the adapter's own (3; 2 on Flash-Next); each
pass costs KV memory and decode speed. On the 27B a request may ask for a shallower depth with `loop_passes`; elsewhere
every request runs the server's. `--lora`, `--dynamic-lora` and `--ablate` run beside a loop adapter; `--lossless` refuses it. In the launcher: **Configure → Loop adapter folder** ([Looped Qwen](docs/looped-qwen.md)).

#### LoRA adapters

Use `--lora FOLDER` for an **always-on** Hugging Face PEFT adapter. The folder holds
`adapter_model.safetensors` and `adapter_config.json`. It may change the attention and MLP projections, the routed experts,
the router, the output head and the token embedding of every model
([details](docs/lora.md#what-an-adapter-may-adapt)). For a refusal-removal adapter, use [dynamic ablation](#dynamic-ablation) above.

## Benchmarks

All on one RTX 5090 (32 GB) on **PCIe Gen5 x8** with a Core i9-13900K, 96 GB of DDR5 and Windows 11. Every engine ran the
latest version of its test's day with its own recommended settings and drafter, an 8-bit KV cache unless a table says
otherwise, and the same amount of system RAM. TTFT is the time to the first token; bold is the best in its row. The **agentic
replay** plays back coding-agent sessions with tool calls; its replies are sampled, so times vary between seeds. Full
tables, settings and methods: [engine comparisons](docs/performance/engine-comparison.md).

**Reply speeds** come from the clients' clocks, in the same way for every engine. *One request* is a request that has the engine to itself. *With several at once* counts the replies that were written beside others
(for at least 90 % of their time): *each request* is the speed that one of them gets, *all together* the sum of them. A few replies think for very long: those over 4,000 tokens (about 1 in 70) count in the total
time, but not in the speeds.

### Muse Glimmer 1.5 30B: Infernix vs Basalt, vLLM, NInfer-all and SGLang

*25-28 December 2026: Infernix (`23fcd8fb2`, in `windows-2026.12.29` and later), Basalt 0.11.0 and NInfer-all 2026-12-25.5 on Windows; vLLM and
SGLang development builds in WSL2, since no release of either loads this model yet. All but Infernix INT8 run Meta's own 4-bit (NVFP4) release.*

**Speed.** The agentic replay with a 160,000-token context, four requests at once, 50 GiB of RAM: the mean of three runs.

|  | Infernix | Basalt | vLLM | NInfer-all | SGLang | *Infernix INT8* |
|---|---:|---:|---:|---:|---:|---:|
| Whole workload, minutes | **4.1** | 5.2 | 5.8 | 6.4 | 7.1 | *6.0* |
| Time to first token, mean, s | **0.42** | 0.92 | 1.15 | 1.09 | 1.12 | *0.89* |
| Time to first token, 90 % within, s | **0.52** | 1.90 | 2.47 | 2.07 | 1.09 | *1.11* |
| Reply speed, one request, tok/s | **333** | 281 | 203 | 171 | 190 | *218* |
| Reply speed with several at once, each request, tok/s | **205** | 161 | 187 | 132 | 101 | *130* |
| Reply speed with several at once, all together, tok/s | **580** | 432 | 525 | 368 | 280 | *350* |
| Reading uncached prompts, tok/s | **11,692** | 9,946 | 7,649 | 7,486 | 3,430 | *5,244* |
| Prompt tokens from the cache | **91 %** | 90 % | 89 % | **91 %** | **91 %** | *91 %* |

- **Infernix** finished first with each of the three seeds: 22 % less time than Basalt on average, 29 % less than vLLM, 37 % less than NInfer-all and 42 % less than SGLang.
  Its first token comes in less than half the time of the next best. Its replies are the fastest too: 19 % faster than Basalt's for one request, and with several at once 10 % faster than
  vLLM's, the next best, and 27 % faster than Basalt's.
- **Infernix INT8** is a different trade: 1.7 times the size, 15 % more time than Basalt with the 4-bit release, and almost exactly the answers of Meta's 16-bit model.

**Quality.** The mean KL divergence from Meta's 16-bit release, computed in 32-bit, on 300 texts of 512 tokens; lower is closer. *Prompts* is the average of
the four kinds of text while reading; the other columns are for writing replies.

| | Prompts, mean | Replies, mean | WikiText | Chat | Code | Reasoning | Same top word |
|---|---:|---:|---:|---:|---:|---:|---:|
| Infernix INT8 | 0.0006 | 0.0006 | 0.0007 | 0.0009 | 0.0004 | 0.0004 | 99.3 % |
| SGLang | **0.0192** | **0.0201** | **0.0360** | **0.0260** | **0.0084** | **0.0100** | 95.5 % |
| NInfer-all | 0.0301 | 0.0203 | 0.0365 | **0.0260** | **0.0084** | 0.0104 | 95.5 % |
| Infernix | 0.0302 | 0.0204 | 0.0368 | 0.0262 | **0.0084** | 0.0103 | **95.6 %** |
| Basalt | 0.0272¹ | 0.0216 | 0.0376 | 0.0281 | 0.0093 | 0.0113 | 95.4 % |
| vLLM | 0.0318 | 0.0315 | 0.0561 | 0.0414 | 0.0125 | 0.0160 | 94.4 % |

- **Replies:** Infernix, NInfer-all and SGLang are level to within 0.0003, Basalt is 6 % further away and vLLM 54 %.
- **Prompts:** SGLang is clearly the closest. Infernix, Basalt and NInfer-all read prompts with the 4-bit arithmetic Meta's release asks for, which is part of their
  speed. Infernix's `--a8-activations` brings its prompts to 0.0192 as well, and the first token then takes about 1.5 times as long.
- **Texts:** 75 each of WikiText-2, chat, code and maths reasoning. The chat, code and reasoning replies were written by Infernix INT8.

¹ Basalt gives scores at every 16th prompt position only; Infernix has 0.0286 at those positions, which is level within the test's error.

Full tables, settings and methods: [speed](docs/performance/engine-comparison.md#muse-glimmer-15-30b-infernix-vs-basalt-vllm-ninfer-all-and-sglang) and
[quality](docs/quality.md#muse-glimmer-15-30b).

### Mistral 5 Nano: Infernix vs Basalt and NInfer-all

*25-28 December 2026: Infernix (`1a362f0a2`, in `windows-2026.12.29` and later), Basalt 0.11.0 and NInfer-all 2026-12-25.5, all on Windows from
Mistral's own release with 4-bit experts.*

**Speed.** The agentic replay with a 160,000-token context, two requests at once, 71 GiB of RAM: the mean of three runs.

|  | Infernix | Basalt | NInfer-all |
|---|---:|---:|---:|
| Whole workload, minutes | **5.6** | 7.2 | 11.2 |
| Time to first token, mean, s | **1.23** | 3.02 | 3.90 |
| Time to first token, 90 % within, s | **2.45** | 6.81 | 10.10 |
| Reply speed, one request, tok/s | 372 | **375** | 132 |
| Reply speed with several at once, each request, tok/s | **245** | 185 | 80 |
| Reply speed with several at once, all together, tok/s | **487** | 369 | 159 |
| Reading uncached prompts, tok/s | 8,492 | 8,792 | **9,412** |
| Prompt tokens from the cache | **91 %** | 90 % | 90 % |

- **Infernix** finished first with each of the three seeds: 23 % less time than Basalt on average and 50 % less than NInfer-all. Its first token
  comes in less than half the time, and with two requests at once it writes each 33 % faster than Basalt.
- **Basalt** writes a single reply 1 % faster, and 5 % faster with the few replies over 4,000 tokens counted. Both others read uncached prompts faster, NInfer-all by 11 % and
  Basalt by 4 %, measured on two prompts a run.
- **RAM:** 71 GiB is about the most at which Infernix keeps every expert in RAM on this PC, so all three engines got that much.
- **SGLang** cannot run this model on one 32 GB card yet. vLLM was not tested: it can only read its weights over PCIe at every step.

**Quality.** The mean KL divergence from Mistral's published weights, computed in 32-bit, on 300 texts of 512 tokens; lower is closer.

| | Prompts, mean | Replies, mean | WikiText | Chat | Code | Reasoning | Same top word |
|---|---:|---:|---:|---:|---:|---:|---:|
| Infernix `--weights exact` | **0.0011** | **0.0011** | **0.0012** | **0.0018** | **0.0010** | **0.0005** | **98.8 %** |
| Infernix (default, Dense8) | 0.0015 | 0.0015 | 0.0016 | 0.0023 | 0.0014 | 0.0007 | 98.6 % |
| NInfer-all | 0.0043 | 0.0043 | 0.0039 | 0.0068 | 0.0041 | 0.0023 | 97.6 % |
| Basalt | 0.0076¹ | 0.0061 | 0.0066 | 0.0090 | 0.0053 | 0.0036 | 97.0 % |

- All three are close to the original: the experts are published in 4 bits, so only the other layers and the arithmetic differ.
- Infernix's default stores the large dense layers in 8 bits, as Basalt's pack does.
- **Texts:** 75 each of WikiText-2, chat, code and maths reasoning. The chat, code and reasoning replies were written by Infernix with
  `--weights exact`. The reference is my own 32-bit implementation of Mistral's model code.

¹ Basalt gives scores at every 16th prompt position only; Infernix has 0.0015 at those positions too.

### Qwen4-35B-A3B: Infernix vs Basalt, NInfer, SGLang and vLLM

*24 December 2026: Basalt 0.11.0, NInfer `06013e64`, SGLang 1.0.1 and a vLLM development build
(0.36.0rc1; vLLM 0.36.0, the first release with this architecture, came out a day later). 28 December: Infernix in 8-bit (`23fcd8fb2`, in
`windows-2026.12.29` and later). 29 December: Infernix in 4-bit (`windows-2026.12.29`), and two more runs of each other 4-bit engine in the same versions.*

**Speed.** The agentic replay with a 160,000-token context: the mean of five runs in 4-bit and of three in 8-bit, each with its own seed.

4-bit (NVFP4) weights, four requests at once, 50 GiB of RAM:

|  | Infernix Dense8 | Infernix non-Dense8 | Basalt | NInfer | SGLang | vLLM |
|---|---:|---:|---:|---:|---:|---:|
| Whole workload, minutes | **3.8** | 4.3 | 4.3 | 4.6 | 7.0 | 5.6 |
| Time to first token, mean, s | **0.23** | 0.30 | 0.58 | 0.27 | 0.95 | 0.72 |
| Time to first token, 90 % within, s | **0.41** | 0.50 | 1.29 | 0.56 | 3.14 | 1.35 |
| Reply speed, one request, tok/s | **611** | 483 | 554 | 456 | 253 | 293 |
| Reply speed with several at once, each request, tok/s | **343** | 270 | 328 | 297 | 206 | 210 |
| Reply speed with several at once, all together, tok/s | **1,050** | 825 | 967 | 896 | 531 | 612 |
| Reading uncached prompts, tok/s | 30,515 | 22,632 | **34,218** | 33,602 | 17,302 | 12,533 |
| Prompt tokens from the cache | **91 %** | **91 %** | 90 % | **91 %** | 89 % | 87 % |

8-bit weights with the experts in RAM, two requests at once, 70 GiB of RAM:

|  | Infernix FP8 | Infernix FP8, 8-bit dense layers | Basalt 8-bit | SGLang FP8 |
|---|---:|---:|---:|---:|
| Whole workload, minutes | 5.5 | **4.7** | 5.2 | 19.2 |
| Time to first token, mean, s | 0.88 | **0.73** | 1.66 | 4.24 |
| Time to first token, 90 % within, s | 2.08 | **1.73** | 3.70 | 9.49 |
| Reply speed, one request, tok/s | 403 | **477** | 384 | 103 |
| Reply speed with several at once, each request, tok/s | 277 | **344** | 263 | 59 |
| Reply speed with several at once, all together, tok/s | 546 | **677** | 517 | 116 |
| Reading uncached prompts, tok/s | 19,021 | **20,917** | 20,754 | 2,341 |
| Prompt tokens from the cache | **91 %** | **91 %** | 90 % | 89 % |

The 8-bit setups do not run the same weights. Infernix and SGLang run Qwen's own FP8 release, where only the experts and the n-gram
table are 8-bit. Basalt's pack rounds nearly all other layers to 8 bits too, so it has less to read for each token. The second column is
Infernix with `--weights dense8`, which does the same while it loads; it is off by default, because the answers move a little further from
Qwen's model.

- **4-bit:** Infernix Dense8 took the least time on average, 3.8 minutes, and finished first with four of the five seeds; Basalt did with the other. Basalt
  took 4.3 on average, level with Infernix non-Dense8. Infernix Dense8 wrote 10 % faster than Basalt for one request and, with several at once, 5 % faster each
  and 9 % in all. Part of its lead in time may be chance: it wrote 6 % less text. Basalt and NInfer read uncached prompts 10-12 % faster.
- **8-bit, dense layers in 8 bits in both:** Infernix took 9 % less time than Basalt on average and finished first with two of the three seeds.
  Its replies were 24 % faster for one request and 31 % with two at once; uncached prompts were level.
- **8-bit, Infernix's default:** Infernix took 6 % more time on average, with 30 % more text, and finished first with one of the three seeds. Its
  replies were 5 % faster, for one request and with two at once; Basalt read uncached prompts 9 % faster.
- **The total time is largely chance here.** The model sometimes thinks for 10,000 tokens or more, and one such reply moves a run by a minute or
  more. In 4-bit, Infernix Dense8 took 4.2 minutes in three runs on 28 December, when Basalt's 4.0 was the shortest, and 3.8 in these five, at nearly the same reply speeds.
  One NInfer reply ran into the 64,000-token limit, which added 0.3 minutes to NInfer's average ([details](docs/performance/engine-comparison.md#long-replies)).
- **SGLang** had memory for three requests at once in 4-bit, not four. Its recipes stop at 16K tokens, so the settings for 160K are mine, and someone who
  knows SGLang may do better. One of its 390 FP8 requests failed.

[Ranges, settings and repeated runs](docs/performance/engine-comparison.md#qwen4-35b-a3b-infernix-vs-basalt-ninfer-sglang-and-vllm).

**Quality.** How far each engine's answers are from Qwen's full-precision model, as the mean KL divergence on 283 texts of
512 tokens; lower is closer. *Prompts* is the average of the four kinds of text while reading; the other columns are for
writing replies.

| | Prompts, mean | Replies, mean | WikiText | Chat | Code | Reasoning | Same top word |
|---|---:|---:|---:|---:|---:|---:|---:|
| *8-bit weights* | | | | | | | |
| Infernix FP8 | **0.024** | **0.024** | **0.031** | **0.054** | **0.007** | **0.005** | **95.8 %** |
| Infernix FP8, 8-bit dense layers | 0.025 | 0.025 | 0.033 | 0.056 | **0.007** | **0.005** | 95.7 % |
| Basalt 8-bit | 0.027¹ | 0.027 | 0.035 | 0.059 | 0.009 | **0.005** | 95.4 % |
| SGLang FP8 | 0.039 | 0.040 | 0.048 | 0.087 | 0.013 | 0.011 | 94.4 % |
| *4-bit weights* | | | | | | | |
| Infernix non-Dense8 | **0.051** | **0.051** | **0.067** | **0.113** | **0.013** | **0.013** | **93.8 %** |
| Infernix Dense8 | 0.055 | 0.053 | 0.070 | 0.114 | 0.014 | **0.013** | 93.6 % |
| Basalt | 0.055¹ | 0.054 | 0.075 | 0.114 | 0.015 | **0.013** | 93.5 % |
| vLLM | 0.082 | 0.083 | 0.112 | 0.175 | 0.022 | 0.022 | 92.0 % |
| SGLang | 0.086 | 0.087 | 0.115 | 0.186 | 0.023 | 0.025 | 91.8 % |
| NInfer | 0.092 | 0.089 | 0.114 | 0.190 | 0.026 | 0.025 | 91.6 % |

- **8-bit:** Infernix FP8 is the closest to Qwen's model of everything tested, 10 % closer than Basalt's 8-bit pack in replies. With
  8-bit dense layers it is 6 % closer in replies, and the two are level in prompts.
- **4-bit:** Infernix and Basalt are nearly level on these short texts, and the other three are 1.6-1.7 times as far away. On longer
  prompts (4,096 tokens of WikiText) Infernix Dense8 was 19 % closer than Basalt.
- Intervals, prompts by kind of text and methods: [Quality](docs/quality.md#qwen4-35b-a3b).

¹ Basalt gives scores at every 16th prompt position only. At those positions Infernix has 0.024 (FP8),
0.025 (FP8 with 8-bit dense layers) and 0.055 (Dense8).

**What each engine computes.** The precision of the values passing through the experts (activations) fits most of the
differences between the 4-bit setups. NVIDIA's checkpoint asks for 4 bits, which SGLang and vLLM follow; Infernix uses more
than it asks for.

| | Prompts | Replies |
|---|---|---|
| Infernix FP8, both setups | 16-bit | 16-bit |
| Basalt 8-bit | 8-bit | 16-bit |
| SGLang FP8 | 8-bit | 8-bit |
| Infernix Dense8 (default) | 8-bit class (two 4-bit terms) | 16-bit |
| Infernix non-Dense8 | 16-bit class (three 4-bit terms) | 16-bit |
| Basalt NVFP4 | 4-bit from 1,024 tokens, 8-bit below | 16-bit |
| NInfer | 4-bit | 4-bit while drafting, else 16-bit |
| SGLang NVFP4, vLLM | 4-bit | 4-bit |

**Conditions.** Infernix, SGLang and vLLM read NVIDIA's NVFP4 checkpoint, and Infernix and SGLang Qwen's own FP8 one; Basalt and NInfer make their own weights from Qwen's
full-precision release. SGLang and vLLM ran in WSL2, the others on Windows, NInfer as my own port of it. Each engine used its recommended drafter, but SGLang was scored
without one. The texts are 75 each of WikiText-2, chat and maths reasoning and 58 of code; the chat, code and reasoning replies were written by Qwen's FP8 model running in Infernix.

**TrueTok** (23 December, Infernix `da1511742`): the public benchmark's full test, run on this PC with both engines'
recommended settings.

| | Infernix Dense8 | Basalt |
|---|---:|---:|
| Quality score | 83.5 % | 83.8 % |
| Speed score, one request, tok/s | **1,154** | 978 |
| Four requests, tok/s | **1,230** | 1,139 |
| Reading a new prompt, tok/s | 31,721 | **34,570** |
| Next turn's first token | **34 ms** | 44 ms |
| Whole test, minutes | **31.2** | 36.8 |
| Mean power | 492 W | **388 W** |

The quality scores are level: one run's score moves by about ±2.5 points with the wording of the questions alone.

### Inkling 2 Mini: Infernix vs NInfer, Basalt and llama.cpp

*29-30 November 2026: Infernix against NInfer `22c225b60`, Basalt v0.6.0 and llama.cpp b12844; 70 GiB of RAM each.*

| Each path's speed and quality | NInfer | Basalt | llama.cpp | Infernix |
|---|---:|---:|---:|---:|
| Prefill tok/s, cold 8K / 64K prompt | **24.7K / 20.4K** | 17.4K / 16.3K | 5.1K / 3.3K | 17.3K / 13.4K |
| Prompt path: × honest rounding | 1.12× | 0.72×¹ | 0.99× | 1.01× |
| Decode tok/s, one request | 293 | **387** | 133 | 330 |
| Decode path: × honest rounding | 1.01× | **0.76×** | 0.79× | 1.00× |

| Agentic replay (two at a time, three seeds) | NInfer | Basalt | llama.cpp | Infernix |
|---|---:|---:|---:|---:|
| Mean TTFT | **0.7 s** | 1.3 s | 5.6 s | 0.8 s |
| 90th-percentile TTFT | 1.5 s | 3.4 s | 9.9 s | **1.3 s** |
| Prompt tokens from cache | 89.1 % | 89.2 % | 89.4 % | **89.8 %** |
| Output tok/s, one request | 293 | **387** | 133 | 330 |
| Wall time | 6.0 min | 5.6 min | 17.0 min | **5.5 min** |

- **× honest rounding** is the distance from the exact model, as a multiple of what ideal rounding alone causes; lower is
  closer ([quality](#quality)).
- Each engine reads its own file of the release. Basalt and llama.cpp compute the experts at 8 bits where the checkpoint, and
  Infernix, use 4. NInfer had FP8 KV and no prompt cache in RAM.
- NInfer read uncached prompts 1.5× as fast as Infernix. Wall times vary by up to 20 % between seeds, so they overlap.

1. Basalt's prompt path gives no logits, so this is the first token after a cold prompt, at every 16th position; there
   Infernix is at 0.95×.

### Qwen3.8-Flash-Next NVFP4: Infernix vs Strata and Basalt

*27-28 November 2026: Infernix Dense8 with the DFlash2 drafter against Strata v0.2.22 and Basalt v0.5.7 with MTP.*

| Context | TTFT: Infernix | Strata | Basalt | Decode tok/s: Infernix | Strata | Basalt |
|---|---:|---:|---:|---:|---:|---:|
| ~8K | **1.91 s** | 2.89 s | 2.68 s | 184 | 176 | **214** |
| ~128K | **12.21 s** | 15.90 s | 15.40 s | 178 | 161 | **179** |
| ~250K | **24.47 s** | 31.30 s | 29.97 s | **204** | 186 | 202 |

| Agentic replay (two at a time, three seeds) | Strata | Basalt | Infernix |
|---|---:|---:|---:|
| Mean TTFT | 12.6 s | 5.7 s | **2.6 s** |
| 90th-percentile TTFT | 27.2 s | 13.4 s | **6.8 s** |
| Prompt tokens from cache | 39.0 % | 83.5 % | **84.6 %** |
| Output tok/s, one request | 117 | **187** | 175 |
| Wall time | 11.6 min | 6.4 min | **5.0 min** |

In decode Strata and Basalt run the experts at 8 bits, where the checkpoint and Infernix use 4; Basalt also runs the other
quantized layers at 8 where Infernix keeps 16. Basalt read its n-gram table from the SSD, as it did not fit in RAM beside
its experts. PCIe Gen5 x16 reads Flash-Next's prompts up to twice as fast.

### Qwen3.8-Flash-Next IQ3_S: Infernix vs Strata, Basalt and llama.cpp

*27-28 November 2026: all four on ISTA-DASLab's GSQ-RCO `IQ3_S` GGUF; llama.cpp b12810.*

| Context | TTFT: Infernix | Strata | Basalt | llama.cpp | Decode tok/s: Infernix | Strata | Basalt | llama.cpp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ~8K | 1.31 s | 1.67 s | **1.30 s** | 7.15 s | 226 | 224 | **362** | 46 |
| ~128K | 17.86 s | 16.84 s | **13.74 s** | 107.50 s | 193 | 191 | **305** | 42 |
| ~250K | 35.59 s | 34.16 s | **28.50 s** | 217.18 s | 263 | 273 | **326** | 37 |

| Agentic replay (two at a time, three seeds) | Strata | Basalt | llama.cpp | Infernix |
|---|---:|---:|---:|---:|
| Mean TTFT | 10.1 s | 4.2 s | 13.3 s | **2.4 s** |
| 90th-percentile TTFT | 22.2 s | 10.3 s | 37.1 s | **5.5 s** |
| Prompt tokens from cache | 49.7 % | 76.7 % | 83.8 % | **84.4 %** |
| Output tok/s, one request | 171 | **307** | 48 | 190 |
| Wall time | 9.1 min | **4.4 min** | 19.9 min | 4.8 min |

Strata, Basalt and llama.cpp compute with **8-bit activations** here, and Basalt takes its logits from a 2-bit copy of the
output head; Infernix keeps 16 bits and the GGUF's head. With 8-bit activations (`--a8-activations`) Infernix finishes the
replay in 4.1 min, and Basalt still decodes 1.2-1.5× as fast.

### Qwen3.8-27B: Infernix vs NInfer and Ignis

*27-28 November 2026: Infernix and NInfer `40dec5ff3` on
[the same artifact](https://huggingface.co/neroued/Qwen3.8-27B-nvfp4-NInfer), Ignis\* v0.11.1 on its own conversion.*

| Context | TTFT: Infernix | NInfer | Ignis\* | Drafting tok/s: Infernix | NInfer | Ignis\* | No drafting tok/s: Infernix | NInfer | Ignis\* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ~8K | 0.61 s | 0.70 s | **0.56 s** | 220 | 179 | **227** | 76 | 75 | **90** |
| ~128K | 17.90 s | 31.76 s | **14.07 s** | **194** | 170 | 176 | 64 | 63 | **65** |
| ~230K | 46.10 s | 114.52 s | **34.91 s** | **187** | 126 | 184 | **57** | 56 | 53 |

| Agentic replay (two at a time, five seeds) | NInfer | Ignis\* | Infernix |
|---|---:|---:|---:|
| Mean TTFT | 4.6 s | 2.4 s | **1.7 s** |
| 90th-percentile TTFT | 11.2 s | 5.5 s | **4.6 s** |
| Prompt tokens from cache | **91.0 %** | 86.4 % | **91.0 %** |
| Output tok/s, one request | 91 | **196** | 192 |
| Wall time | 22.5 min | 11.4 min | **11.3 min** |

\* Ignis ran at its shipped defaults, which use fewer bits than the others for the KV cache, prompt attention and some
weights. Its quality was not measured.

### Quality

How far each engine's output is from a reference: the mean KL divergence between their next-token probabilities, where lower
is closer. Muse Glimmer 1.5, Mistral 5 Nano and Qwen4-35B-A3B have a newer test against the model maker's own release, in their sections [above](#muse-glimmer-15-30b-infernix-vs-basalt-vllm-ninfer-all-and-sglang).

The tests below (28-30 November 2026) used WikiText-2, with Infernix's lossless route on the same weights as the reference.
× is the multiple of **honest rounding**, what an ideal implementation would show from rounding alone.

| Weights | Engine | Prompt: mean KLD | Decode: mean KLD | Decode: perplexity vs exact |
|---|---|---:|---:|---:|
| **Inkling 2 Mini**³ (honest rounding 0.01381) | Infernix | 0.01370 (0.99×) | 0.01376 (1.00×) | +0.04 % |
| | NInfer `22c225b60` | 0.01479 (1.07×) | 0.01309 (0.95×) | +0.03 % |
| **Qwen3.8-Flash-Next IQ3_S** (honest rounding 0.01601) | Infernix | 0.01465 (0.91×) | 0.01443 (0.90×) | −0.04 % |
| | llama.cpp b12810 | 0.01526 (0.95×) | 0.01531 (0.96×) | −0.01 % |
| | Strata v0.2.22 | | 0.01517 (0.95×) | −0.03 % |
| | Basalt v0.5.7 | | 0.01922 (1.20×) | +0.47 % |
| **Qwen3.8-Flash-Next FP4-Local**¹ (honest rounding 0.01475) | Infernix | 0.01354 (0.92×) | 0.01335 (0.90×) | +0.08 % |
| **Qwen3.8-27B NVFP4** (honest rounding 0.00160) | Infernix | 0.01690 (10.5×) | 0.00437 (2.73×) | −0.12 % |
| | NInfer `40dec5ff3` | 0.01660 (10.4×) | 0.00436 (2.72×) | −0.02 % |
| | vLLM 0.34.0² | 0.01788 (11.2×) | 0.01770 (11.0×) | +0.85 % |

- **Inkling 2 Mini**: Infernix is at honest rounding. With 8-bit KV, llama.cpp and Basalt decode about 20 % closer, as they run
  the experts at 8 bits; Infernix's `--a16-activations` reaches 0.74× and decodes 6 % slower.
- **Flash-Next**: Infernix, llama.cpp and Strata are at or slightly below honest rounding; Basalt is at 1.20×.
- **27B**: prompts are about 10× honest rounding in every engine, as the artifact itself asks for 4- and 8-bit activations there.
- **Not measured**: NVIDIA's NVFP4 weights of Flash-Next, and Ignis. Strata and Basalt give no prompt logits.

1. Measured on 200 chunks, so its intervals are wider.
2. vLLM ran Unsloth's checkpoint of the same model, as it cannot load NInfer's artifact.
3. All 611 chunks, each engine on its own artifact, with BF16 KV.

Intervals, KV formats and methods: [Quality](docs/quality.md).

## Build from source

### Windows

Prerequisites: Visual Studio 2026 (or 2022, MSVC 14.44) with its C++ CMake tools (they bring Ninja); the CUDA
13.4 toolkit (CMake refuses an older one; later ones are untested: [build system](docs/maintainer/build-system.md)); FFmpeg with dav1d (`ffmpeg[dav1d]`), libjpeg-turbo and curl from vcpkg
(`x64-windows`, at `C:\vcpkg`, of November 2026 or later: older ones' dav1d does not compile with Visual Studio 2026; adjust the paths at the top of `build_native.bat`); and Python 3.11 or later
for the PDFium download.

```bat
py -3 -I tools\deps\fetch_pdfium.py
build_native.bat configure
build_native.bat build
```

The server and launcher are in `build-windows\apps\Release`, with their DLLs beside them. Without PDFium the
build succeeds and PDF documents are refused; `fetch_pdfium.py --archive FILE` unpacks a copy you already
downloaded, and `PDFIUM_ROOT` names a tree elsewhere (run `build_native.bat configure` again after adding it).

To run on another PC, copy the DLLs beside the executables; it needs an RTX 50-series GPU, NVIDIA driver 580
or later and the latest Visual C++ redistributable (with one older than 14.40 the programs end at once, without a
message). The release zip brings that runtime along. `packaging\windows\package_release.ps1` packs the server, launcher,
DLLs and licences into a release zip ([third-party notices](packaging/windows/THIRD_PARTY_NOTICES.md)); it
needs a clean build from a git checkout (or with `INFERNIX_BUILD_ID` set) whose executables carry that exact
revision, with PDFium, and the FFmpeg source and port record of the installed vcpkg tree. It checks them all, and
publishes the release zip and the FFmpeg source zip together or not at all.

<a name="quick-start-linux"></a>

### Linux and WSL2

Tested on Ubuntu 24.04 with CUDA 13.4 and GCC 13.3. Prerequisites: CUDA 13.4 (CMake refuses an older toolkit:
CUDA 13.2 miscompiles sm_120a code), CMake 3.28+, a C++20 compiler, Ninja, `pkg-config`, the FFmpeg,
libjpeg-turbo and curl development packages, and Python 3.11 or later for the PDFium download:

```bash
sudo apt-get install -y build-essential cmake ninja-build pkg-config libavformat-dev libavcodec-dev libavutil-dev libswscale-dev libjpeg-turbo8-dev libcurl4-openssl-dev
python3 -I tools/deps/fetch_pdfium.py   # PDF documents (PDFium); prints the tree for PDFIUM_ROOT
cmake --preset release -DPDFIUM_ROOT="$PWD/build-deps/pdfium/chromium-8152/linux-x64"
cmake --build build -j
```

The server is `build/apps/infernix-serve` and the launcher `build/apps/infernix-launcher`. The server loads
`libpdfium.so` from the PDFium tree, so keep it in place or put the library on the loader path. Ubuntu 24.04's
FFmpeg (6.1) refuses animated WebP images and HEIC photos stored as tiles, both of which need FFmpeg 8.

Under WSL2, use the Windows NVIDIA driver (install none inside WSL) and keep models in the Linux filesystem
(`/mnt/` reads are slow). Infernix plans RAM against the VM's memory (`.wslconfig`'s `memory=`), which Windows
cannot see it use: keep that limit below what Windows can spare, or set `--host-context-mib`.

### Docker

The [`Dockerfile`](Dockerfile) builds the server in a CUDA 13.4 image, for Docker or Podman with the NVIDIA
Container Toolkit on the host. For a release, archive the tracked inputs of one commit and stamp that same
revision. Building from the working directory can send untracked files under directories allowed by
[.dockerignore](.dockerignore). The image records the revision in its org.opencontainers.image.revision label.

```bash
revision=$(git rev-parse HEAD)
git archive "$revision" Dockerfile .dockerignore CMakeLists.txt CMakePresets.json LICENSE apps cmake include src third_party |
  docker build --build-arg INFERNIX_BUILD_ID="$(git describe --always --tags "$revision")" -t infernix -
```

```bash
docker run --rm --gpus device=0 --ulimit memlock=-1 -v /models:/models -p 8080:8080 infernix infernix-serve /models/<artifact>.infernix --host 0.0.0.0 --port 8080
```

Podman takes the same commands, with `--device nvidia.com/gpu=0` in place of `--gpus device=0`. A `--memory` limit
bounds the RAM Infernix plans with; files the container has read or downloaded count as free, as the kernel drops
them when the memory is needed. Under a `--cpus` limit the threads that compute offloaded experts leave four of those
CPUs to the engine. Both need cgroup v2; Infernix does not read cgroup v1 limits.

## Documentation

- **Models:** [Muse Glimmer 1.5](docs/muse-glimmer.md), [Mistral 5 Nano](docs/mistral5-nano.md),
  [Qwen4-35B-A3B](docs/qwen4-35b-a3b.md), [Inkling 2 Mini](docs/inkling2-mini.md),
  [Qwen3.8-Flash-Next](docs/qwen3_8-flash-next.md), [Qwen3.5-122B-A10B](docs/qwen3_5-122b.md)
- **Use:** [launcher](docs/launcher.md), [CLI](docs/cli.md), [serving](docs/serving.md), [LoRA adapters](docs/lora.md),
  [loop adapters](docs/looped-qwen.md), [ablation sidecars](docs/ablate.md)
- **Results:** [performance](docs/performance.md), [engine comparisons](docs/performance/engine-comparison.md),
  [quality](docs/quality.md)
- **Everything else:** the [documentation map](docs/README.md)

## Support

Infernix is developed with Claude Code. To help pay for that subscription, you can
[sponsor me on GitHub](https://github.com/sponsors/Wallawalla47).

## Thanks and contributing

Infernix exists because of **[Neroued](https://github.com/Neroued)**, who created NInfer and built the engine,
artifact format and kernels this project grew from: thank you, and please support NInfer's creator
[on Ko-fi](https://ko-fi.com/neroued). Thank you also to **[Niko1221](https://github.com/Niko1221)**, whose
[Strata](https://github.com/Niko1221/Strata) set the bar for Qwen3.8-Flash-Next on one GPU and guided this
implementation, and to Strata's community, whose ideas (wangmeng's reasoning-loop recovery and eddoursul's
host-thread placement among them) shaped several features here.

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

Issues and pull requests of any kind are welcome: bug reports, questions, measurements on other GPUs and
machines (PCIe x16 especially), fixes, features and documentation.
