# Engine comparisons on one RTX 5090

[Performance index](../performance.md) · [Quality](../quality.md) · [README summary](../../README.md#benchmarks)

Infernix against Strata, Basalt, llama.cpp, NInfer, NInfer-all, Ignis, SGLang and vLLM on the same PC: the full tables, what each engine
computes, the options that change Infernix's precision, and how the runs were made. The README shows excerpts.

## Summary

The newest comparisons, of 24-29 December 2026, have their own sections: [Muse Glimmer 1.5 30B](#muse-glimmer-15-30b-infernix-vs-basalt-vllm-ninfer-all-and-sglang),
[Mistral 5 Nano](#mistral-5-nano-infernix-vs-basalt-and-ninfer-all) and [Qwen4-35B-A3B](#qwen4-35b-a3b-infernix-vs-basalt-ninfer-sglang-and-vllm).
This summary covers the earlier ones.

One RTX 5090 on PCIe Gen5 x8, 2026-11-27/28 (Inkling 2 Mini 2026-11-29/30). Every engine ran its latest release, natively on Windows,
with its own recommended settings and drafter and the same 84 GiB RAM budget; in the agentic replay every
engine also had the same system RAM for itself and its prompt cache. **Context**: one request, ~8K to
~250K tokens. **Replay**: an agentic coding workload, two requests at a time.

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
bits. On Inkling 2 Mini Infernix finishes the replay level with Basalt and NInfer (within the seeds' spread),
though NInfer reads uncached prompts 1.5× as fast and Basalt decodes 15 % faster. Measured quality on IQ3_S,
FP4-Local, the 27B and Inkling 2 Mini, against the exact model: [Quality](../quality.md) (NVIDIA's NVFP4 weights
not yet).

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
| **Inkling 2 Mini** (replay, 2026-11-29; prefill and quality [by path](#speed-and-quality-by-path))⁴ | | | | |
| NInfer `22c225b60` (its own artifact) | | +13 % (one request), −4 % batched | NInfer sooner: 0.8 s vs 0.7 s | 5.5 vs 6.0 min |
| Basalt v0.6.0 (its own pack) | | Basalt 15 % faster | 0.8 s vs 1.3 s | level: 5.5 vs 5.6 min |
| llama.cpp b12844 (ggml-org's NVFP4 GGUF) | | 2.5× faster | 0.8 s vs 5.6 s | 5.5 vs 17.0 min |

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
4. Each engine its own file of the release: NInfer's adds static W4A4 multipliers and runs FP8 KV (its Inkling
   attention has no INT8 profile) with no prompt cache in RAM; Basalt and llama.cpp hold the dense projections in
   Q8_0 where the release keeps them at 16 bits ([below](#inkling-2-mini-infernix-vs-ninfer-basalt-and-llamacpp)).

## Activation precision

Infernix computes each model at the activation precision its checkpoint specifies; options change
it:

| Weights | Default | Options |
|---|---|---|
| Muse Glimmer 1.5 NVFP4 | The MLP **4-bit** in prompts, as Meta's release asks, and an **8-bit class** (two 4-bit terms) in replies (4-bit in `windows-2026.12.25`); attention projections the 8-bit class, the output head a 16-bit class (three terms) | `--a8-activations`: the MLP the 8-bit class in prompts too. `--a16-activations`: MLP and attention projections the 16-bit class, the MLP BF16 in replies ([figures](../muse-glimmer.md#more-precise-activations)) |
| Muse Glimmer 1.5 INT8 | 16-bit | `--a8-activations`: the layers' matrices 8-bit in prompts |
| Mistral 5 Nano | 16-bit, on large dense matrices converted to 8 bits while loading | `--expert-a4-activations`: experts 4-bit in prompts. `--a8-activations`: experts and the dense projections the checkpoint has scales for 8-bit, on the `mixed8` weights |
| NVIDIA NVFP4 Flash-Next (Dense8 and the bit-exact conversion) | Routed experts **4-bit** (W4A4 with NVIDIA's calibrated scales), because NVIDIA's checkpoint specifies it; everything else 16-bit | `--a8-activations`: experts 8-bit. `--a16-activations`: experts 16-bit on the stored 4-bit weights |
| NVIDIA FP4-Local Flash-Next (and Huihui's abliterated FP4-Local) | 16-bit, as NVIDIA serves it | `--expert-a4-activations`: experts 4-bit. `--a8-activations`: experts 8-bit |
| NVIDIA NVFP4-QAD Flash-Next (Dense8 and the bit-exact conversion) | Routed and shared experts **4-bit** (W4A4 with NVIDIA's scales), as NVIDIA serves it; MXFP8 projections and everything else 16-bit | `--a16-activations`: experts 16-bit (perplexity 3.4138 against 3.4422, decode within 1 %). `--a8-activations`: experts 8-bit (3.4139 on the default route, with `expert-a4-residual`) |
| Uncensored NVFP4 Flash-Next | 16-bit (weight-only NVFP4 experts) | `--a8-activations`: experts 8-bit |
| IQ3_S GGUF Flash-Next | 16-bit everywhere | `--a8-activations`: dense projections and experts 8-bit, as Strata and Basalt |
| Qwen3.8-27B NVFP4 | Prompts **4-bit** at the NVFP4 layers and **8-bit** at the FP8 ones, as the artifact specifies (NInfer the same); decode and verification 16-bit; wide rounds take the NVFP4 projections in two 4-bit terms (the MLP from 5 columns, the mixers from 9) and the FP8 ones in one 8-bit term from 17 (fast paths batched-a4-residual-decode and batched-a8-decode). NVIDIA's NVFP4-QAD bit-exact conversion: the same, its NVFP4 head in three terms from 17 columns, and prompts with NVIDIA's calibrated input scales (W4A4 and static W8A8, as NVIDIA serves it) | `--a16-activations`: 16-bit everywhere. `--a8-activations`: every NVFP4 and FP8 projection 8-bit at every width, for precision comparisons. On the NVFP4-QAD conversion (RTX 5090, INT8 KV): prompts 3.9x slower than the default and 1.3x faster than `--a16-activations` (pp16384 15.5K / 3.96K / 3.0K tok/s, each with its fast paths), plain decode 5 % slower (85.7 against 90.2 tok/s) |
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

## Test system

RTX 5090 (32 GB) on **PCIe Gen5 x8**, Core i9-13900K, 96 GB DDR5, Windows 11; Gen5 x16 reads
Flash-Next's prompts up to twice as fast ([measured](#pcie-gen5-x8-against-x16)). TTFT: time to the
first token; bold: best in its row. Methods and every engine's settings are at the end of each
section and [below](#how-the-benchmarks-were-run).

## Muse Glimmer 1.5 30B: Infernix vs Basalt, vLLM, NInfer-all and SGLang

25 December 2026, Infernix's two columns 28 December, on the [test system](#test-system) with the memory clock at its stock 13,801 MHz. The README has the
[summary](../../README.md#muse-glimmer-15-30b-infernix-vs-basalt-vllm-ninfer-all-and-sglang); this section adds the spread, the settings and the limits.

**Workload.** The same agentic replay as [Qwen4-35B-A3B's](#qwen4-35b-a3b-infernix-vs-basalt-ninfer-sglang-and-vllm): seeds 42, 43 and 44, temperature 1.0, a
160,000-token context, one server start a seed. Four requests at once, 50 GiB of RAM for server and prompt cache. No request failed. The model stays in VRAM in every engine.

| Mean (lowest-highest of three seeds) | Infernix | Basalt | vLLM | NInfer-all | SGLang | Infernix INT8 |
|---|---:|---:|---:|---:|---:|---:|
| Wall time, min | 4.1 (3.9-4.2) | 5.2 (4.9-5.5) | 5.8 (5.5-6.2) | 6.4 (6.0-7.2) | 7.1 (6.7-7.6) | 6.0 (5.7-6.3) |
| Mean TTFT, s | 0.42 (0.41-0.44) | 0.92 (0.87-0.96) | 1.15 (1.13-1.18) | 1.09 (1.08-1.11) | 1.12 (1.10-1.13) | 0.89 (0.86-0.90) |
| Median TTFT, s | 0.18 (0.18-0.18) | 0.44 (0.41-0.47) | 0.62 (0.55-0.66) | 0.52 (0.45-0.56) | 0.39 (0.38-0.41) | 0.35 (0.34-0.37) |
| 90th-percentile TTFT, s | 0.52 (0.44-0.59) | 1.90 (1.65-2.25) | 2.47 (2.38-2.55) | 2.07 (1.92-2.23) | 1.09 (0.94-1.27) | 1.11 (0.88-1.23) |
| Output tok/s, one request | 333 (308-371) | 281 (264-313) | 203 (199-207) | 171 (156-178) | 190 (168-203) | 218 (175-248) |
| Output tok/s, several at once, each | 205 (196-220) | 161 (156-164) | 187 (170-211) | 132 (126-139) | 101 (94-112) | 130 (118-140) |
| Output tok/s, several at once, together | 580 (546-634) | 432 (418-455) | 525 (457-612) | 368 (346-393) | 280 (267-305) | 350 (322-381) |
| Replies at once in those moments | 2.8 (2.7-2.9) | 2.7 (2.5-2.8) | 2.8 (2.7-2.9) | 2.8 (2.7-2.8) | 2.8 (2.7-2.8) | 2.7 (2.7-2.7) |
| Output tok/s, all text over all writing time | 349 (335-363) | 278 (272-284) | 252 (233-271) | 206 (179-220) | 184 (180-186) | 213 (210-216) |
| Tokens per round, one request | 4.60 (4.23-5.16) | 4.30 (4.02-4.84) | n/a | 2.99 (2.75-3.18) | n/a | 4.81 (3.80-5.51) |
| Prompt tok/s, no cache hit (matched) | 11,692 (11,646-11,740) | 9,946 (9,915-9,968) | 7,649 (7,634-7,660) | 7,486 (7,455-7,520) | 3,430 (3,417-3,437) | 5,244 (5,227-5,263) |
| matched requests | 2 (2-2) | 2 (2-2) | 2 (2-2) | 2 (2-2) | 2 (2-2) | 2 (2-2) |
| Prompt tokens from cache, % | 91.0 (91.0-91.1) | 89.8 (89.6-89.9) | 89.2 (89.1-89.3) | 90.7 (90.6-90.8) | 91.0 (90.9-91.1) | 90.8 (90.6-90.8) |
| Main turns that re-read the whole prompt | 0 (0-0) | 0 (0-0) | 1 (1-1) | 0 (0-0) | 0 (0-0) | 0 (0-0) |
| Output tokens written | 46,650 (44,851-49,561) | 51,617 (48,955-54,367) | 50,112 (44,595-53,353) | 50,804 (47,327-56,919) | 50,225 (47,317-54,092) | 51,629 (49,015-55,294) |

"Matched requests" are the uncached prompts that qualify in every engine's run of a seed, two a run here, so the prompt speed rests on six prompts in all.

Two rules differ from Qwen4-35B-A3B's table, and hold for every engine:

- **Up to 64 cached tokens count as an uncached prompt.** SGLang finds the 41-44 tokens that open every request in its cache, and the older rule (none cached) then left no prompt to
  compare. I set it after seeing that; it changes only the prompt speed.
- **Replies over 4,000 tokens** count in the wall time, but not in the output speeds and tokens per round ([why](#long-replies)); that holds for the other two models' tables as well.

| Engine | Version | Weights | Settings beyond the context, 8-bit KV and the RAM budget |
|---|---|---|---|
| Infernix | [`23fcd8fb2`](https://github.com/Wallawalla47/Infernix/commit/23fcd8fb2), in `windows-2026.12.29` and later | Meta's NVFP4 as published | `--spec dflash2 --draft-tokens auto` |
| Infernix INT8 | the same | 8-bit, made from Meta's BF16 release | the same |
| Basalt | 0.11.0 | its own pack of Meta's NVFP4, bit for bit | default drafter (DFlash 2); 64 conversations may stay in RAM (default 4) |
| NInfer-all | 2026-12-25.5 | its own file of Meta's NVFP4 | its default drafter |
| vLLM | 0.36.0rc1.dev870 (`fbad252b9`), WSL2 | Meta's NVFP4 | its RTX 5090 recipe's DFlash drafter (15 tokens), KV offloading to RAM |
| SGLang | pull request 59635, WSL2 | Meta's NVFP4 | its RTX 5090 recipe with Meta's drafter (16 tokens), its prompt cache in RAM on |

- **Six sets of Infernix 4-bit runs, and the last counts.** The release (4-bit replies) took 4.80 minutes (4.24-5.42). I then changed the default to more precise replies and ran the three seeds again on
  26 December: 4.73 minutes. In those runs long new prompts took about 1.6 s longer to their first token, because that morning's build made a request that was alone wait for
  its tool grammar to compile. That was a new defect, in no release ([`56d830ab3`](https://github.com/Wallawalla47/Infernix/commit/56d830ab3) fixes it). I decided to fix it and repeat the runs before I had a fixed build, and that repeat was the README's
  first table. It wrote the same number of tokens in each seed as the runs before it, so the two differ by the fix alone. The fourth, on 27 December, tested
  [`7ce9ae28f`](https://github.com/Wallawalla47/Infernix/commit/7ce9ae28f): requests that declare tools, as all of this workload's do, now verify a tree of the drafter's candidates instead of one line of them:

  | | Release, 4-bit replies | New default, with the defect | New default | With trees | 27 December, `f81f8c62a` | 28 December (the table) |
  |---|---:|---:|---:|---:|---:|---:|
  | Wall time, min | 4.80 | 4.73 | 4.68 | 4.12 | 4.28 | 4.09 |
  | Mean TTFT, s | 0.46 | 0.46 | 0.44 | 0.43 | 0.43 | 0.42 |
  | Output tok/s, one request / batched, every reply | 256 / 297 | 252 / 294 | 252 / 293 | 303 / 329 | 292 / 336 | 308 / 343 |
  | Tokens per round, one request, every reply | | | 3.25 | 4.17 | 4.03 | 4.22 |
  | Prompt tok/s, no cache hit | 11,499 | 8,920 | 11,692 | 11,681 | 11,693 | 11,692 |

  Not all of that is the trees. On 96 equal prompts, the build before against the one with them, replies were 6.0 % faster (95 % interval 5.1 to 6.9): 7 % for agent turns full of
  copied text, 9 to 20 % for other text under declared tools, level without tools. The rest is other changes of 26 December and chance, as each run writes its own texts.

  The last two sets followed changes meant for every model. The set of 27 December does not count, because I then
  [removed](https://github.com/Wallawalla47/Infernix/commit/4902ad4ba) an estimate of the output head from other models (below) and ran all seven Infernix setups again on one build.
- **Infernix INT8** took 7.4 minutes on `windows-2026.12.25`, where one tool call never ended and ran to the 64,000-token cap
  ([`4b72b80f2`](https://github.com/Wallawalla47/Infernix/commit/4b72b80f2) fixes how that release held tool calls to their grammar), 6.1 on 27 December and 6.0 now.

  The release's seed 42 also had a reply that never ended, left out of its output speeds in the same way.
- **vLLM and SGLang:** neither vLLM 0.36.0 nor SGLang 1.0.1, the latest releases, loads Muse Glimmer 1.5; both know version 1.0 only. SGLang's recipe drafts up to a 65,000-token context with 16-bit KV;
  here it drafts at 160,000 with 8-bit KV like the others, so its settings are partly mine.
- **RAM.** Each prompt cache was sized so that it and the loaded server fill the budget. Two could not use all of it: vLLM's cache was held to the 43 GiB of shared memory WSL2 gives here, and SGLang
  keeps a second pool for its drafter, which leaves 22.8 GiB for the model's own. Peaks in the runs, in GiB: Infernix 50.6, Infernix INT8 50.4, Basalt 12.1 (it keeps fewer copies of
  each conversation), NInfer-all 50.8, vLLM 49.3, SGLang 49.3. Only vLLM re-read a conversation's whole prompt, once a seed.
- **Not measured:** power and energy, other context lengths, more than four requests at once, and Basalt's 8-bit packs, which its users make from Meta's BF16 release.

## Mistral 5 Nano: Infernix vs Basalt and NInfer-all

26 December 2026, Infernix 28 December, on the [test system](#test-system) with the memory clock at its stock 13,801 MHz. The README has the
[summary](../../README.md#mistral-5-nano-infernix-vs-basalt-and-ninfer-all); this section adds the spread, the settings and the limits.

**Workload.** The same agentic replay as [Qwen4-35B-A3B's](#qwen4-35b-a3b-infernix-vs-basalt-ninfer-sglang-and-vllm): seeds 42, 43 and 44, temperature 1.0, a
160,000-token context, one server start a seed. Two requests at once, 71 GiB of RAM for server and prompt cache. No request failed.

| Mean (lowest-highest of three seeds) | Infernix | Basalt | NInfer-all |
|---|---:|---:|---:|
| Wall time, min | 5.6 (5.5-5.7) | 7.2 (7.0-7.4) | 11.2 (10.0-12.2) |
| Mean TTFT, s | 1.23 (1.20-1.28) | 3.02 (2.87-3.31) | 3.90 (3.55-4.30) |
| Median TTFT, s | 0.81 (0.79-0.84) | 2.17 (1.95-2.31) | 1.74 (1.64-1.86) |
| 90th-percentile TTFT, s | 2.45 (2.09-2.76) | 6.81 (6.14-7.70) | 10.10 (7.51-13.42) |
| Output tok/s, one request | 372 (346-406) | 375 (360-389) | 132 (128-134) |
| Output tok/s, several at once, each | 245 (240-254) | 185 (182-186) | 80 (79-81) |
| Output tok/s, several at once, together | 487 (479-503) | 369 (365-371) | 159 (157-161) |
| Replies at once in those moments | 2.0 (2.0-2.0) | 2.0 (2.0-2.0) | 2.0 (2.0-2.0) |
| Output tok/s, all text over all writing time | 321 (312-330) | 248 (237-261) | 131 (125-135) |
| Tokens per round, one request | 2.43 (2.19-2.73) | 2.26 (2.13-2.34) | 2.27 (2.23-2.30) |
| Prompt tok/s, no cache hit (matched) | 8,492 (8,450-8,575) | 8,792 (8,488-8,980) | 9,412 (9,371-9,437) |
| matched requests | 2 (2-2) | 2 (2-2) | 2 (2-2) |
| Prompt tokens from cache, % | 90.9 (90.8-91.0) | 90.1 (90.0-90.3) | 90.2 (90.2-90.3) |
| Main turns that re-read the whole prompt | 0 (0-0) | 0 (0-0) | 0 (0-0) |
| Output tokens written | 67,701 (61,496-73,534) | 71,911 (69,711-73,640) | 72,962 (58,226-80,971) |

"Matched requests" are the uncached prompts that qualify in every engine's run of a seed, two a run here, so the prompt speed rests on six prompts in all. A
prompt with up to 64 cached tokens counts as uncached for every engine (Qwen4-35B-A3B's table allows none).

| Engine | Version | Weights | Settings beyond the context, 8-bit KV and the RAM budget |
|---|---|---|---|
| Infernix | [`1a362f0a2`](https://github.com/Wallawalla47/Infernix/commit/1a362f0a2), in `windows-2026.12.29` and later | Mistral's release: MXFP4 experts as published; the large dense layers read in 8 bits (Dense8, its default) | `--spec auto` (the MTP drafter) |
| Basalt | 0.11.0 | its own pack: the release's MXFP4 experts bit for bit, the dense projections and the head in MXFP8 | default drafter (MTP); 64 conversations may stay in RAM (default 4) |
| NInfer-all | 2026-12-25.5 | its own file: the release's MXFP4 experts, the dense matrices in MXFP8 | its default drafter (MTP); `--expert-residency host` |

- **RAM.** 71 GiB is about the most at which Infernix keeps every expert in RAM on this PC: beside its prompt cache it leaves 4 GiB free for Windows. I set it after a short
  trial at 78 GiB, before any run that counts: there Infernix read some experts from the SSD, and took 3.8 minutes against Basalt's 2.8 over a third of the
  workload. At 71 GiB every engine held all its experts in RAM, and none re-read a conversation's whole prompt. Peaks in the runs, in GiB: Infernix 71.3, Basalt 61.8,
  NInfer-all 71.3.
- **Four sets of Infernix runs, and the last counts.** Behind long prompts `windows-2026.12.25` spent about 1.7 ms of every round on scoring the context's keys, and it computed
  the whole output head for requests with tools. [`31c5c7425`](https://github.com/Wallawalla47/Infernix/commit/31c5c7425) and [`71eff9f6e`](https://github.com/Wallawalla47/Infernix/commit/71eff9f6e)
  changed that, and I ran the three seeds again on 26 December, having decided before the run that it counts. Its 393 replies have the token counts, lengths and tool calls of the first runs:

  | | Release | 26 December, `80c5188cb` | 28 December, `23fcd8fb2` | 28 December, `1a362f0a2` (the table) |
  |---|---:|---:|---:|---:|
  | Wall time, min | 6.42 (6.22-6.56) | 5.56 (5.46-5.68) | 5.66 (5.54-5.77) | 5.58 (5.48-5.67) |
  | Mean TTFT, s | 1.33 | 1.23 | 1.24 | 1.23 |
  | Output tok/s, one request / batched, every reply | 276 / 261 | 369 / 328 | 359 / 317 | 370 / 324 |
  | Time per round, one request, ms | 8.7 | 6.3 | 6.8 | 6.5 |
  | Prompt tok/s, no cache hit | 8,372 | 8,467 | 8,499 | 8,492 |

  The run of 26 December picked a reply's words from a 2-bit estimate of the output head, which could keep a word out. I removed it, which cost the speed of the third column, and stored the head so that its own upper
  bits prove which words cannot be drawn ([how](../maintainer/mistral5_nano-design.md#169-the-exact-head-28-december)); that won most of it back here. On equal prompts a round still takes 2.7 to 2.8 % longer than on 26 December. I repeated these
  runs because of that change, and decided it before I saw their figures. Basalt takes 6.1 ms a round.
- **One Basalt run was repeated.** During its seed 42 another program searched the disk, so I ran it again and count the repeat, as decided before it ran. The repeat was
  slower: with the first run Basalt's mean is 7.0 minutes, its first token 2.98 s and its reply speed 383 tok/s for one request.
- **SGLang** has the model since 24 December (`bc1feb596`), but on one 32 GB card its experts must be paged from RAM, and none of the kernels that page them computes this
  model's activation function on 4-bit experts. **vLLM** was not tested: without a way to keep experts in RAM and run them there, it would read them over PCIe at every step.
- **Not measured:** power and energy, other context lengths, and more than two requests at once.

## Qwen4-35B-A3B: Infernix vs Basalt, NInfer, SGLang and vLLM

24 December 2026; Infernix's 8-bit setups 28 December; Infernix's 4-bit setups, and seeds 45 and 46 of the other 4-bit engines, 29 December. On the [test system](#test-system) with the memory clock at its stock 13,801 MHz (as logged in every Infernix run). The README has the
[summary](../../README.md#qwen4-35b-a3b-infernix-vs-basalt-ninfer-sglang-and-vllm); this section adds the spread, the settings and the limits.

**Workload.** The agentic replay (`bench/agentic_ab`): coding-agent sessions with tool calls and helpers, replies sampled at temperature
1.0, seeds 42 to 46 in 4-bit and 42 to 44 in 8-bit, a 160,000-token context, one server start a seed. One request of 390 failed in SGLang FP8 (it rejected a
malformed tool call and ended the reply without token counts; the run is kept, that reply's tokens are not counted); none failed elsewhere. Replies are sampled, so
each engine writes different texts of different length: the wall time and the tokens per round move with that, the time to the
first token and the speeds much less. Replies over 4,000 tokens count in the wall time only ([why](#long-replies)).

4-bit weights, four requests at once (SGLang three), 50 GiB of RAM for server and prompt cache:

| Mean (lowest-highest of five seeds) | Infernix Dense8 | Infernix non-Dense8 | Basalt | NInfer | SGLang | vLLM |
|---|---:|---:|---:|---:|---:|---:|
| Wall time, min | 3.8 (3.4-4.2) | 4.3 (3.7-5.3) | 4.3 (3.9-5.2) | 4.6 (3.8-6.5) | 7.0 (5.7-9.1) | 5.6 (5.1-6.4) |
| Mean TTFT, s | 0.23 (0.22-0.25) | 0.30 (0.28-0.32) | 0.58 (0.53-0.61) | 0.27 (0.26-0.31) | 0.95 (0.73-1.41) | 0.72 (0.64-0.81) |
| Median TTFT, s | 0.09 (0.09-0.09) | 0.12 (0.11-0.12) | 0.32 (0.30-0.34) | 0.12 (0.12-0.12) | 0.19 (0.17-0.22) | 0.36 (0.31-0.45) |
| 90th-percentile TTFT, s | 0.41 (0.36-0.48) | 0.50 (0.43-0.55) | 1.29 (1.24-1.34) | 0.56 (0.50-0.65) | 3.14 (2.01-4.73) | 1.35 (1.13-1.71) |
| Output tok/s, one request | 611 (598-619) | 483 (463-510) | 554 (530-586) | 456 (448-459) | 253 (250-258) | 293 (286-299) |
| Output tok/s, several at once, each | 343 (332-356) | 270 (259-276) | 328 (319-338) | 297 (287-310) | 206 (195-210) | 210 (203-215) |
| Output tok/s, several at once, together | 1,050 (1,013-1,074) | 825 (798-856) | 967 (929-1,041) | 896 (861-933) | 531 (503-571) | 612 (592-641) |
| Replies at once in those moments | 3.1 (3.0-3.2) | 3.1 (2.9-3.2) | 2.9 (2.8-3.1) | 3.0 (2.8-3.2) | 2.6 (2.4-2.8) | 2.9 (2.8-3.0) |
| Output tok/s, all text over all writing time | 729 (716-741) | 561 (542-579) | 626 (595-635) | 592 (576-613) | 325 (320-334) | 377 (364-389) |
| Tokens per round, one request | 2.40 (2.34-2.45) | 2.44 (2.35-2.63) | 2.34 (2.21-2.52) | 2.38 (2.35-2.42) | n/a | n/a |
| Prompt tok/s, no cache hit (matched) | 30,515 (30,410-30,630) | 22,632 (22,544-22,753) | 34,218 (33,963-34,409) | 33,602 (33,347-33,869) | 17,302 (16,707-17,917) | 12,533 (10,090-13,733) |
| matched requests | 2 (2-2) | 2 (2-2) | 2 (2-2) | 2 (2-2) | 2 (2-2) | 2 (2-2) |
| Prompt tokens from cache, % | 90.9 (90.6-91.0) | 90.8 (90.6-91.2) | 90.2 (89.8-90.9) | 90.7 (90.2-91.2) | 89.0 (88.5-90.0) | 87.4 (87.3-87.6) |
| Main turns that re-read the whole prompt | 0 (0-0) | 0 (0-0) | 0 (0-0) | 0 (0-0) | 0 (0-0) | 1 (1-1) |
| Output tokens written | 90,750 (73,829-105,720) | 89,872 (75,732-120,722) | 96,107 (76,271-136,944) | 107,705 (81,405-175,771) | 101,795 (77,365-138,695) | 86,641 (75,477-101,886) |

Minutes and output tokens, seed by seed:

| Seed | Infernix Dense8 | Infernix non-Dense8 | Basalt | NInfer | SGLang | vLLM |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 4.13 / 105,720 | 4.01 / 75,732 | 3.99 / 76,271 | 4.94 / 114,698 | 7.91 / 118,379 | 5.06 / 75,477 |
| 43 | 3.44 / 81,528 | 3.70 / 77,854 | 3.93 / 85,556 | 3.84 / 81,821 | 6.12 / 85,812 | 6.43 / 101,886 |
| 44 | 3.49 / 73,829 | 4.26 / 85,124 | 4.07 / 81,389 | 3.91 / 81,405 | 5.70 / 77,365 | 5.34 / 80,912 |
| 45 | 4.16 / 100,736 | 5.28 / 120,722 | 5.24 / 136,944 | 6.53 / 175,771 | 6.30 / 88,725 | 5.69 / 88,136 |
| 46 | 3.76 / 91,937 | 4.18 / 89,927 | 4.35 / 100,373 | 3.94 / 84,832 | 9.06 / 138,695 | 5.28 / 86,792 |

Infernix Dense8 finished first with four of the five seeds, Basalt with seed 42; the order of Infernix non-Dense8, Basalt and NInfer changes with the seed. Text length
explains much of it: in seed 45 one NInfer reply ran on to the 64,000-token cap, written alone for 84 s (0.3 min of NInfer's mean). It counts in the wall time.
A round of one request takes 3.9 ms in Infernix Dense8, 5.0 in non-Dense8, 4.2 in Basalt and 5.2 in NInfer.

8-bit weights, two requests at once, 70 GiB of RAM:

| Mean (lowest-highest of three seeds) | Infernix FP8 | Infernix FP8, 8-bit dense layers | Basalt 8-bit | SGLang FP8 |
|---|---:|---:|---:|---:|
| Wall time, min | 5.5 (4.8-6.1) | 4.7 (4.3-5.3) | 5.2 (5.1-5.3) | 19.2 (16.1-22.0) |
| Mean TTFT, s | 0.88 (0.87-0.90) | 0.73 (0.72-0.74) | 1.66 (1.50-1.86) | 4.24 (4.05-4.58) |
| Median TTFT, s | 0.42 (0.41-0.45) | 0.37 (0.36-0.38) | 0.69 (0.64-0.77) | 1.72 (1.66-1.76) |
| 90th-percentile TTFT, s | 2.08 (1.96-2.19) | 1.73 (1.57-1.96) | 3.70 (3.42-3.99) | 9.49 (8.98-9.90) |
| Output tok/s, one request | 403 (378-416) | 477 (466-486) | 384 (380-389) | 103 (101-105) |
| Output tok/s, several at once, each | 277 (272-280) | 344 (341-347) | 263 (256-271) | 59 (54-62) |
| Output tok/s, several at once, together | 546 (536-555) | 677 (672-686) | 517 (503-534) | 116 (107-122) |
| Replies at once in those moments | 2.0 (2.0-2.0) | 2.0 (2.0-2.0) | 2.0 (2.0-2.0) | 2.0 (2.0-2.0) |
| Output tok/s, all text over all writing time | 400 (385-413) | 521 (508-535) | 387 (384-392) | 88 (81-92) |
| Tokens per round, one request | 2.64 (2.36-2.80) | 2.35 (2.29-2.39) | 2.31 (2.27-2.34) | n/a |
| Prompt tok/s, no cache hit (matched) | 19,021 (18,928-19,129) | 20,917 (20,871-21,008) | 20,754 (20,715-20,776) | 2,341 (2,336-2,344) |
| matched requests | 2 (2-2) | 2 (2-2) | 2 (2-2) | 2 (2-2) |
| Prompt tokens from cache, % | 90.9 (90.7-91.0) | 91.0 (90.8-91.2) | 89.9 (89.9-90.0) | 88.6 (88.4-88.9) |
| Main turns that re-read the whole prompt | 0 (0-0) | 0 (0-0) | 0 (0-0) | 0 (0-0) |
| Output tokens written | 100,658 (75,913-123,434) | 91,839 (74,712-108,709) | 77,501 (70,890-83,504) | 85,895 (69,610-104,770) |

The dense layers differ. Qwen's FP8 release, which Infernix and SGLang run, keeps everything outside the experts and the n-gram table in BF16.
Basalt's MXFP8 pack stores the attention, GDN and shared-expert projections as Q8_0 and the hyper-connections and output head as int8. Every
decode round reads those layers whole, so 16-bit ones cost reply speed. `--weights dense8` makes Infernix convert them to 8 bits while it loads
([what it converts](../qwen4-35b-a3b.md#dense8-at-load---weights-dense8)). A round of one request then takes 4.9 ms in place of 6.6; Basalt's takes 6.0. Infernix also gets
2-15 % more tokens from a round. The option is off by default for the sake of [quality](../quality.md#qwen4-35b-a3b).

"Matched requests" are the uncached prompts that qualify in every engine's run of a seed; the prompt speed is over those only, so it
rests on few requests.

| Engine | Version | Weights | Settings beyond the context, 8-bit KV and the RAM budget |
|---|---|---|---|
| Infernix Dense8, non-Dense8 | [`windows-2026.12.29`](https://github.com/Wallawalla47/Infernix/releases/tag/windows-2026.12.29), the published zip | NVIDIA's NVFP4 | `--spec dflash2 --draft-tokens auto --lm-head-draft` |
| Infernix FP8 | [`23fcd8fb2`](https://github.com/Wallawalla47/Infernix/commit/23fcd8fb2), in `windows-2026.12.29` and later | Qwen's FP8 (dense layers BF16) | `--spec auto --draft-tokens auto --lm-head-draft` (DFlash2, and copies of repeated text); experts in RAM behind the VRAM expert cache |
| Infernix FP8, 8-bit dense layers | the same | the same file, dense layers converted to 8 bits while loading | the same and `--weights dense8` |
| Basalt | 0.11.0 | its own NVFP4 and MXFP8 packs, rounded from Qwen's BF16 (MXFP8: dense layers 8-bit too) | default drafter (DFlash 2); 64 conversations may stay in RAM (default 4) |
| NInfer | `06013e64` with my Windows port | its own NVFP4 | its RTX 5090 settings: DFlash2, 7 draft tokens |
| SGLang | 1.0.1, WSL2 | NVIDIA's NVFP4 | its recipe's MTP drafter (3 steps); `--mem-fraction-static 0.99` and 16 Mamba state slots, which its drafter needs at this context |
| SGLang FP8 | 1.0.1, WSL2 | Qwen's FP8 (dense layers BF16) | MTP; Paged Experts with 120 of 256 experts a layer in VRAM |
| vLLM | 0.36.0rc1.dev701 (`ff37fba7`), WSL2 | NVIDIA's NVFP4 | MTP (3 tokens), KV offloading to RAM |

- **SGLang and three requests:** with four, its KV cache held 142,208 tokens, less than one full context, so it ran with three and
  164,864.
- **SGLang FP8's settings are mine:** its recipe asks for a 16K context. At 160,000 tokens with its drafter, 120 resident experts left 0.09 GiB of VRAM free, and
  its log warns about kernels that load only then. Other settings may be faster; I did not search further.
- **vLLM** 0.35.0, the latest release that day, does not know this checkpoint's architecture; the development build does. 0.36.0 came out on
  25 December and was not run.
- **RAM.** Each prompt cache was sized so that it and the loaded server fill the budget, so some peaks pass it a little. Peaks in the runs, in GiB: Infernix Dense8 50.6, Infernix non-Dense8 51.5, Basalt 44.7, NInfer 50.3, SGLang 54.7 (seeds 45 and 46; 49.3 before), vLLM 51.4, Infernix FP8 71.0, with 8-bit dense layers 70.1, Basalt 8-bit 64.4, SGLang FP8 69.7.
- **Repeated runs.** Two of these runs were repeated, and the repeat counts in each case, as decided before it ran. During Basalt 8-bit seed 42 (7.8 min, then
  5.1) other programs were reading files on the PC, and it took about 4 % longer a decode round than its
  other seeds; a first repeat (5.9) was disturbed too and does not count. vLLM seed 42 (7.8, then 5.1) stalled for about 30 s on each of its first
  two long prompts, for a reason not found; the repeat did not.
- **Four sets of Infernix 4-bit runs, and the last counts.** The first is the README's of 24 December. The second, on 27 December, does not count: until then, and in the earlier tables of this
  model and of Mistral 5 Nano, Infernix picked the words a reply could use from a 2-bit estimate of the output head. That could change a reply, so I
  [removed it](https://github.com/Wallawalla47/Infernix/commit/4902ad4ba), with an exact form in its place where that is faster, and ran all setups again on 28 December. For the fourth, on 29 December, every engine got five seeds instead of three, because the
  length of the replies varies so much. Infernix ran all five on the release, so that they share one build; I decided that before the first of them ran. No run was repeated or left out:

  | Dense8 | 24 December, `1dc8c1175` | 27 December, `f81f8c62a` | 28 December, `23fcd8fb2` | 29 December, five seeds (the table) |
  |---|---:|---:|---:|---:|
  | Wall time, min | 3.59 (3.39-3.89) | 4.02 (3.46-5.05) | 4.22 (3.97-4.67) | 3.80 (3.44-4.16) |
  | Mean TTFT, s | 0.23 | 0.24 | 0.23 | 0.23 |
  | Output tok/s, one request / batched, every reply | 605 / 725 | 653 / 733 | 669 / 725 | 614 / 724 |
  | Time per round, one request, ms | 3.9 | 3.9 | 4.0 | 3.9 |
  | Output tokens written | 84,656 | 101,502 | 111,745 | 90,750 |

  | non-Dense8 | 24 December, `1dc8c1175` | 27 December, `f81f8c62a` | 28 December, `23fcd8fb2` | 29 December, five seeds (the table) |
  |---|---:|---:|---:|---:|
  | Wall time, min | 4.15 (3.82-4.35) | 5.74 (5.19-6.68) | 4.56 (4.40-4.77) | 4.29 (3.70-5.28) |
  | Mean TTFT, s | 0.30 | 0.31 | 0.29 | 0.30 |
  | Output tok/s, one request / batched, every reply | 448 / 550 | 623 / 617 | 504 / 581 | 488 / 570 |
  | Time per round, one request, ms | 5.3 | 5.1 | 5.0 | 5.0 |
  | Output tokens written | 80,501 | 150,718 | 101,205 | 89,872 |

  The time follows the length of the texts; the time per round has stayed within 3 % for Dense8 and fallen by 6 % for non-Dense8. Against the three seeds of 28 December, where Basalt's 4.0 minutes were the shortest, Dense8's
  shorter time comes with 19 % less text; a round took 3.9 ms against 4.0.
- **Five sets of Infernix FP8 runs, and the last counts.** [`182c7f732`](https://github.com/Wallawalla47/Infernix/commit/182c7f732) made its replies faster, and `--spec auto` now copies repeated text beside the
  drafter. I decided before the second set that it replaces the first, whichever way it turned out. The third, on the same day, followed two changes:
  [`3f710a012`](https://github.com/Wallawalla47/Infernix/commit/3f710a012) computes the 8-bit experts of a prompt nearly twice as fast with the same results, and
  [`38a5cf40c`](https://github.com/Wallawalla47/Infernix/commit/38a5cf40c) reads less of the output head in replies with tools:

  | Qwen's FP8 file as published | 24 December, `1dc8c1175` | 27 December, `bb2f6a52e` | 27 December, `38a5cf40c` | 27 December, `f81f8c62a` | 28 December (the table) |
  |---|---:|---:|---:|---:|---:|
  | Wall time, min | 6.00 (5.49-6.98) | 5.65 (5.30-6.07) | 4.91 (4.56-5.43) | 4.78 (4.65-4.96) | 5.50 (4.83-6.11) |
  | Mean / 90th-percentile TTFT, s | 1.03 / 2.38 | 0.99 / 2.53 | 0.84 / 2.01 | 0.86 / 2.31 | 0.88 / 2.08 |
  | Output tok/s, one request / batched, every reply | 277 / 316 | 378 / 406 | 406 / 419 | 383 / 418 | 436 / 444 |
  | Tokens per round, one request, every reply | 2.14 | 2.43 | 2.54 | 2.36 | 2.90 |
  | Time per round, one request, ms | 7.7 | 6.4 | 6.3 | 6.2 | 6.6 |
  | Prompt tok/s, no cache hit | 16,179 | 16,535 | 18,894 | 18,866 | 19,021 |
  | Output tokens written | 82,473 | 94,883 | 80,621 | 76,824 | 100,658 |

  | With 8-bit dense layers | 27 December, `bb2f6a52e` | 27 December, `38a5cf40c` | 27 December, `f81f8c62a` | 28 December (the table) |
  |---|---:|---:|---:|---:|
  | Wall time, min | 4.71 (4.35-5.12) | 4.43 (4.22-4.53) | 4.62 (4.16-5.52) | 4.69 (4.30-5.28) |
  | Mean / 90th-percentile TTFT, s | 0.79 / 2.08 | 0.68 / 1.52 | 0.68 / 1.60 | 0.73 / 1.73 |
  | Output tok/s, one request / batched, every reply | 506 / 527 | 501 / 511 | 520 / 531 | 491 / 532 |
  | Tokens per round, one request, every reply | 2.51 | 2.48 | 2.57 | 2.42 |
  | Time per round, one request, ms | 5.0 | 5.0 | 4.9 | 4.9 |
  | Prompt tok/s, no cache hit | 18,062 | 21,105 | 20,882 | 20,917 |
  | Output tokens written | 92,831 | 84,668 | 92,323 | 91,839 |

  The prompt speeds are the clear gain since 24 December. The wall time moves with the length of the texts. Without the 2-bit estimate the whole 16-bit output head is computed for every word: a round of several requests takes
  2.6 % longer than on `38a5cf40c` with Qwen's file as published, in all three seeds, and as long as before with 8-bit dense layers. The first token comes 0.04-0.05 s later in the last set, because requests waited longer behind
  others' long replies. During the first set other programs were reading files on the PC.
- **Runs kept although files were being read beside them:** Basalt 8-bit seeds 43 and 44, and the start of
  SGLang seed 42. Their speeds match undisturbed runs of the same setup.
- **Not measured:** power and energy of the replay, other context lengths, and the engines' behaviour with more than four requests.

### Reply speeds

The client stamps the first and the last token of every reply, the same way for every engine.

- **One request:** the tokens of the replies during which no other request was in flight, divided by their time.
- **Several at once, each:** the same for replies that were written beside others for at least 90 % of their time. That is the speed a request gets then, the stops for other requests' prompts included.
- **Several at once, together:** that speed times the replies written at once, on average, in their time. It is no upper limit: an engine that starts replies sooner has more of them at once.
- **All text over all writing time:** every token divided by the time in which at least one reply was being written, moments of a single reply included. Until 28 December the README showed this row as
  "several requests", which it is not. The older tables call it "batched".

The clients stamp no tokens in between. Counting the moments in which two or more replies are written, with each reply spread evenly over its time, gives the same fastest engine in every row, but higher leads on Qwen4-35B-A3B
in 4 bits (Infernix Dense8 against Basalt in their runs of 28 and 24 December: 369 and 332 each, 1,004 and 844 together), so the tables use the stricter count.

### Long replies

Qwen4-35B-A3B thinks for a very long time now and then: up to 48,000 tokens before one tool call, and once, in NInfer, up to the cap of 64,000. Muse and Nano stayed below 6,500 tokens in Infernix's runs of 28 December. One such reply decides a run's speeds: it is written alone for up to a minute or more, and often repeats
text that the drafter then copies fast. So for every engine **a reply over 4,000 tokens counts in the wall time, but not in the output speeds and tokens per round**. I set this rule on
27 December, after seeing such replies in Infernix's runs. On Qwen4-35B-A3B it lowers Infernix FP8's speeds the most, on Muse it raises every engine's, and on Nano it lowers Basalt's. The same tables with every reply counted (those that ran into the 64,000-token cap aside, one in Infernix INT8 and one in NInfer):

| Every reply counted | Infernix | Basalt | vLLM | NInfer-all | SGLang | Infernix INT8 |
|---|---:|---:|---:|---:|---:|---:|
| One request, tok/s | 308 | 265 | 188 | 166 | 171 | 201 |
| All text over all writing time, tok/s | 343 | 275 | 241 | 201 | 181 | 214 |

| Every reply counted | Infernix | Basalt | NInfer-all |
|---|---:|---:|---:|
| One request, tok/s | 370 | 390 | 134 |
| All text over all writing time, tok/s | 324 | 262 | 137 |

| Every reply counted | Infernix Dense8 | Infernix non-Dense8 | Basalt | NInfer | SGLang | vLLM |
|---|---:|---:|---:|---:|---:|---:|
| One request, tok/s | 614 | 488 | 548 | 460 | 256 | 295 |
| All text over all writing time, tok/s | 724 | 570 | 636 | 588 | 324 | 379 |

| Every reply counted | Infernix FP8 | Infernix FP8, 8-bit dense layers | Basalt 8-bit | SGLang FP8 |
|---|---:|---:|---:|---:|
| One request, tok/s | 436 | 491 | 384 | 106 |
| All text over all writing time, tok/s | 444 | 532 | 393 | 91 |

**Does Infernix cause them?** Its Qwen4-35B-A3B runs of 28 December held more of them than the other engines' (33 of 1,560 replies over 4,000 tokens, against 27 of 2,606), and more than its own of 24 December (19 of 2,080). I took that for a
possible fault and looked for one, with the build of 24 December against the one in the tables:

- With drafting that draws from the whole output head, 20 of 20 long agent replies are the same token for token in both builds.
- In 984 replies of whole conversations the older build wrote more long ones, 27 against 17; in 240 single prompts 21 of the older's thought for over 3,000 tokens and 25 of the newer's. Both differences are within chance.
- The distance from Qwen's model is the same: 0.0528 for Dense8's replies in both, equal at every position scored.

So the replies are the model's own, and how many of them a run of 130 requests holds is chance. The five seeds in 4-bit agree: 5 in Infernix Dense8, 10 in non-Dense8, 13 in Basalt, 10 in NInfer, 11 in SGLang and 6 in vLLM, of 650
replies each. Compare the time to the first token, the speeds and the time per round; the wall time of three runs says little about differences under some 20 %.

## Qwen3.8-Flash-Next NVFP4: Infernix vs Strata and Basalt

Infernix runs the [Dense8 conversion](../../README.md#models) of NVIDIA's checkpoint with Inco AI's DFlash2 drafter;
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
[Quality](../quality.md), not yet on these NVFP4 weights.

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

## Qwen3.8-Flash-Next IQ3_S: Infernix vs Strata, Basalt and llama.cpp

All four run ISTA-DASLab's GSQ-RCO `IQ3_S` GGUF: Infernix its [bit-exact conversion](../../README.md#models) with the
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

## Qwen3.8-Flash-Next: DFlash2 against MTP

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

## Qwen3.8-27B: Infernix vs NInfer and Ignis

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

## Qwen3.8-27B: DSpine against DFlash2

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
([DFlash2](../maintainer/dflash.md)). At three, five and six requests on QAD-Exact DSpine led by +2.0 to +3.9 % on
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
beat DFlash2's ([DSpine](../maintainer/dspine.md)).

## Inkling 2 Mini: Infernix vs NInfer, Basalt and llama.cpp

2026-11-29, agentic replay (the same rig and workload as the other models': three seeds, two requests at a time,
262,144-token context). Each engine serves Thinking Machines' release
([thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)) from its own file with
its own DSpark drafter and an 8-bit KV cache:

| Engine | File | KV | Prompt cache |
|---|---|---|---|
| Infernix `f874b2f8f` | [Inkling-2-Mini-Infernix](https://huggingface.co/wallawalla47/Inkling-2-Mini-Infernix): the release's weights unchanged | INT8 (the sliding windows too) | 67.8 GiB in RAM |
| NInfer `22c225b60` with a Windows port | [Inkling-2-Mini-NInfer](https://huggingface.co/neroued/Inkling-2-Mini-NInfer): the release's expert codes with offline max-calibrated W4A4 multipliers | FP8, full and sliding-window layers (its Inkling attention has no INT8 profile) | on the GPU only: its Inkling route refuses a host cache |
| Basalt v0.6.0 | its Inkling-2-Mini-NVFP4-MX8 pack: the NVFP4 experts bit for bit; the MXFP8 experts and the attention, gate, convolution and output projections in Q8_0; the head rounded to Q8_0 at load | INT8 | 65.8 GiB conversation cache |
| llama.cpp b12844 | ggml-org's Inkling-2-Mini-NVFP4 GGUF: the release's NVFP4 experts, the rest Q8_0 | Q8_0 | 47.8 GiB (`--cache-ram`) |

Each had 70 GiB of system RAM for itself and its prompt cache (each cache is 70 GiB less its engine's measured
footprint: Infernix 2.2, NInfer 4.0, Basalt 4.1, llama.cpp 22.2 GiB, which holds its memory-mapped model).

| Metric | NInfer | Basalt | llama.cpp | Infernix | Infernix vs NInfer | vs Basalt | vs llama.cpp |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mean TTFT | **0.7 s** (0.7-0.7) | 1.3 s (1.2-1.4) | 5.6 s (5.1-6.2) | 0.8 s (0.8-0.9) | +18 % | −37 % | −85 % |
| Median TTFT | **0.35 s** | 0.67 s | 3.11 s | 0.45 s | +30 % | −33 % | −86 % |
| 90th-percentile TTFT | 1.5 s | 3.4 s | 9.9 s | **1.3 s** | −9 % | −61 % | −86 % |
| Mean TTFT, continuing turns | **0.56 s** | 1.10 s | 4.37 s | 0.64 s | +14 % | −42 % | −85 % |
| Mean TTFT, new long prompts | **3.7 s** | 5.0 s | 31.9 s | 5.1 s | +39 % | +2 % | −84 % |
| Prompt tokens from cache | 89.1 % | 89.2 % | 89.4 % | **89.8 %** | +0.6 pt | +0.5 pt | +0.4 pt |
| Prefill tok/s, no cache hit | **18,833** | 15,831 | 2,655 | 12,158 | −35 % | −23 % | 4.6× |
| Output tok/s, one request | 293 (264-327) | **387** (384-391) | 133 (123-142) | 330 (304-358) | +13 % | −15 % | 2.5× |
| Output tok/s, batched | 319 | **323** | 99 | 307 | −4 % | −5 % | 3.1× |
| Decode rounds/s, one request | 92.9 | **127.0** | 49.1 | 104.2 | +12 % | −18 % | 2.1× |
| Tokens per round | **3.19** | 3.05 | 2.71 | 3.18 | −0 % | +4 % | +17 % |
| Wall time | 6.0 min (5.0-7.2) | 5.6 min (5.5-5.8) | 17.0 min (13.0-19.1) | **5.5 min** (4.8-6.0) | −7 % | −2 % | −68 % |

- **NInfer** reads uncached prompts 1.5× as fast (18,833 against 12,158 tok/s), so its first tokens come sooner on
  average and at the median, though not at the 90th percentile; it computes the experts' activations with its
  artifact's static multipliers and keeps FP8 KV. With this KV (its sliding windows in FP8 too) its prompt path is
  11 % further from the exact model than Infernix's (1.12× against 1.01× honest rounding, the intervals apart) and its
  decode path level with it (1.01× against 1.00×; [below](#speed-and-quality-by-path)). Infernix decodes one request
  13 % faster and finishes 7 % sooner on average, within the seeds' spread (−19 to +20 % by seed).
- **Basalt** decodes fastest (387 tok/s, 127 rounds a second), with the release's 16-bit dense projections at 8
  bits, and reads uncached prompts 1.3× as fast as Infernix; its first tokens come later (1.3 s on average). The
  wall times are level (5.6 against 5.5 min, −24 to +18 % by seed).
- **llama.cpp** ran with micro-batches of 2,048: at 4,096 its drafter's compute buffers do not fit beside the
  model (a 6.3 GB allocation fails). It reads uncached prompts at a fifth of Infernix's rate and takes three times
  as long.

Ratios are of the seeds' means; "no cache hit" counts the requests none of the joined engines found in its cache.

*Settings*: Infernix `--kv-dtype int8 --spec dspark --draft-tokens auto --lm-head-draft` (its build reports
`windows-2026.11.27-46-g091043016-dirty`: that commit with `f874b2f8f`'s change, which adds `--logits-dtype` and
leaves the default route's arithmetic unchanged). NInfer
`--kv-dtype fp8 --swa-kv-dtype fp8 --spec dspark --draft-tokens 7 --prefill-chunk 4096` (its recommended RTX 5090
configuration). Basalt `kv int8`, two slots, its DSpark drafter at its defaults, thinking-loop guard off. llama.cpp
`-fa on -ctk q8_0 -ctv q8_0 -np 2 -kvu -b 4096 -ub 2048 --spec-type draft-dspark` with unsloth's mainline-format
Q8_0 DSpark drafter. Temperature 1.0; wall times vary between seeds with the replies each engine samples.

### Speed and quality by path

2026-11-30, each engine with its replay configuration and file (above). **Cold prefill**: one request at a time to
each engine's server, prompts of about 8K, 32K and 64K tokens of WikiText-2 text, each led by a nonce (no engine reuses
a cached prefix, and every engine reads the same prompts), `max_tokens` 1, three repetitions after a warm-up; tok/s is
the server's prompt tokens over the time to the stream's end, the median of the three. **Quality**: mean KL
divergence from the exact model as a multiple of honest rounding, all 611 WikiText-2 chunks, the same 8-bit KV
([Quality](../quality.md#inkling-2-mini); lower is closer). **Decode**: the replay above (2026-11-29; the
2026-11-30 prompt kernels leave Infernix's decode kernels as they were).

| | NInfer `22c225b60` | Basalt v0.6.0 | llama.cpp b12844 | Infernix (2026-11-30) |
|---|---:|---:|---:|---:|
| Prefill tok/s, 8K / 32K / 64K | **24,739** / **23,832** / **20,394** | 17,403 / 18,107 / 16,265 | 5,065 / 4,320 / 3,344 | 17,269 / 15,694 / 13,404 |
| Prompt path, × honest rounding | 1.12 | 0.72¹ | 0.99 | 1.01 |
| Decode tok/s, one request | 293 | **387** | 133 | 330 |
| Decode path, × honest rounding | 1.01 | **0.76** | 0.79 | 1.00 |

1. Basalt's prompt path writes no logits: its row is the first token after a cold prefill, read through a decode
   window (every 16th position; on those positions Infernix's prompt path is 0.95× and Basalt's decode path 0.72×).

Infernix's figures include three kernel changes of its prompt calls with the same bits
([below](#prompt-kernels-2026-11-30)). The same sweep's other arms:

| Arm | 8K | 32K | 64K |
|---|---:|---:|---:|
| Infernix `31fb96eef` (before them), INT8 KV, three sessions | 16,100-16,533 | 14,884-14,939 | 12,854-12,881 |
| Infernix `31fb96eef`, BF16 KV (one lane of 98,304 positions) | 16,349 | 15,408 | 13,624 |
| Infernix `31fb96eef`, `--a8-activations` (approximate) | 12,983 | 12,211 | 10,786 |
| NInfer, BF16 KV and windows (one lane of 98,304 positions) | 25,042 | 23,244 | 19,140 |

- **NInfer** reads prompts 1.4-1.5× as fast as Infernix. FP8 KV gives it 7 % of that at 64K (19,140 against 20,394
  with BF16 KV); Infernix's INT8 KV costs it 6 % (12,870 against 13,624). In nsys kernel sums over one served 64K cold
  prefill each (Infernix `31fb96eef` INT8, NInfer FP8), Infernix's kernels take 5.01 s and NInfer's 3.17 s: attention
  2.08 against 1.23 s (its full-attention layers 1.57 against 0.94 s, an FP8 matrix multiply with 8-bit queries and
  two-term 8-bit probabilities in NInfer's; the sliding windows 0.46 against 0.25 s), experts 1.30 against 0.78 s
  (the NVFP4 gate/up GEMM 0.65 against 0.40 s), projections 1.15 against 0.83 s and the rest 0.48 against 0.32 s
  (NInfer fuses its loop message gates into one cluster kernel). Its experts take its artifact's static activation
  scales and quantize the SwiGLU product in the gate/up epilogue.
- **Basalt** reads 64K prompts 1.2× as fast as Infernix.
- **`--a8-activations`** reads prompts 16-20 % slower than Infernix's default here, so it is no prefill speed-up on
  Inkling 2.

#### Prompt kernels (2026-11-30)

Measured with the real-model test's prefill profile (one 4,096-column prompt call after a given context, INT8 pools,
two processes an arm in A-B-B-A order): every change gives the same logits and pools bit for bit as before.

| Change | 4,096 columns from 0 / 32,768 / 118,784 | 64 / 256 / 1,024 / 2,048 columns |
|---|---|---|
| The projections' wide tiles 128 × 64 of 4 warps, two CTAs an SM (were 128 × 128 of 8, one) | −4.4 % at 0 (K2 −6.8 ms, W_o −2.2 ms) | |
| `quantize_h` re-reads its row instead of holding it (72 registers, three CTAs an SM) | −0.9 % at 0 | |
| Prompt attention: no per-key mask in a unit every row of a warp sees whole; the rescale only where a row's maximum moved | −0.0 / −0.5 / −1.0 % | |
| All three | −5.2 / −3.6 / −2.9 %¹ | −6.4 / −4.6 / −4.3 / −5.2 % |

1. From 118,784 with the last-wave split below also on (alone −0.3 % there).

Tried and not adopted (each measured the same way): a warp-specialized prompt attention (one producer warp loading
units, nine consumers; 10 % slower from position 0, 2.3-3.8× slower with INT8 pools deep in the context, where one
producer warp cannot decode their keys fast enough, and 6 % slower with BF16 pools), the last wave of attention CTAs
split into small tiles (0 to −0.3 %), the NVFP4 experts on wider warp tiles (+1.9 and +2.7 %), the MXFP8 experts
prefetching their next stage's weights (+0.1 %), three other projection tiles (−1.5 to −2.8 %), and `mlp_entry`
capped at 80 registers for two CTAs an SM (−0.5 % at 4,096 columns, but it spills and also runs in decode, which was
not measured).

## PCIe Gen5 x8 against x16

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

## How the benchmarks were run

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
- **Agentic replay** ([`bench/agentic_ab`](../../bench/agentic_ab/README.md)): three coding-agent sessions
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
