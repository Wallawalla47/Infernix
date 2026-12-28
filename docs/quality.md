# Output quality against the exact model

How closely each engine's next-token distributions match the exact computation of the same weights,
measured with llama.cpp's KL-divergence statistics on WikiText-2. The [README](../README.md#quality)
summarises the results; this page gives them in full with their intervals, defines each statistic,
records every engine's version and settings, and describes how to repeat the measurement.

[Muse Glimmer 1.5 30B](#muse-glimmer-15-30b), [Mistral 5 Nano](#mistral-5-nano) and [Qwen4-35B-A3B](#qwen4-35b-a3b) have a newer test against the model
maker's own release, on more kinds of text; the rest of this page describes the earlier ones.

Measured 2026-11-27/28 (Inkling 2 Mini 2026-11-29/30) on one RTX 5090 (32 GB, PCIe Gen5 x8), Core i9-13900K, 96 GB DDR5,
Windows 11.
NInfer and vLLM ran in WSL2 (Ubuntu) on the same machine; every other engine ran natively on Windows.

## Results

Brackets are 95 % intervals: a bootstrap over chunks (10,000 resamples), or, for llama.cpp's rows,
llama-perplexity's own ± (it gives no interval for the 99.9 % KLD). "× rounding" is the row's mean
KLD divided by honest rounding's.

### Muse Glimmer 1.5 30B

25 December 2026, Infernix's 4-bit row 26 December, by the method of [Qwen4-35B-A3B's test](#qwen4-35b-a3b) with these differences. The reference is Meta's BF16 release computed
by Hugging Face Transformers in FP32. There are 300 passages of 512 tokens, 75 of each kind. The answers in the chat, code and reasoning passages were written by
Infernix INT8. All but Infernix INT8 run Meta's own NVFP4 release, so their weights are the same and only the arithmetic differs.

| | Prompts, mean | Replies, mean | WikiText | Chat | Code | Reasoning | Same top word |
|---|---:|---:|---:|---:|---:|---:|---:|
| Infernix INT8 | 0.0006 | 0.0006 | 0.0007 | 0.0009 | 0.0004 | 0.0004 | 99.3 % |
| SGLang | **0.0192** | **0.0201** | **0.0360** | **0.0260** | **0.0084** | **0.0100** | 95.5 % |
| NInfer-all | 0.0301 | 0.0203 | 0.0365 | **0.0260** | **0.0084** | 0.0104 | 95.5 % |
| Infernix | 0.0302 | 0.0204 | 0.0367 | 0.0262 | 0.0085 | 0.0103 | **95.6 %** |
| Basalt | 0.0272¹ | 0.0216 | 0.0376 | 0.0281 | 0.0093 | 0.0113 | 95.4 % |
| vLLM | 0.0318 | 0.0315 | 0.0561 | 0.0414 | 0.0125 | 0.0160 | 94.4 % |

¹ Basalt's prompt path gives scores at every 16th position only. The last column below compares every engine on those.

| Prompts | WikiText | Chat | Code | Reasoning | Mean | On Basalt's positions |
|---|---:|---:|---:|---:|---:|---:|
| Infernix INT8 | 0.0008 | 0.0010 | 0.0004 | 0.0004 | 0.0006 | 0.0006 |
| SGLang | 0.0350 | 0.0245 | 0.0078 | 0.0094 | 0.0192 | 0.0177 |
| Basalt ¹ | 0.0473 | 0.0364 | 0.0095 | 0.0156 | 0.0272 | 0.0272 |
| NInfer-all | 0.0548 | 0.0386 | 0.0118 | 0.0154 | 0.0301 | 0.0283 |
| Infernix | 0.0545 | 0.0391 | 0.0119 | 0.0151 | 0.0302 | 0.0286 |
| vLLM | 0.0570 | 0.0408 | 0.0127 | 0.0165 | 0.0318 | 0.0307 |

**Paired differences** (95 % intervals, resampling whole passages; negative = the first is closer). Mean of the four kinds:

| | Prompts | Replies |
|---|---:|---:|
| Infernix − Basalt | +0.0014 [−0.0003, +0.0031] | −0.0011 [−0.0014, −0.0008] |
| Infernix − NInfer-all | +0.0000 [−0.0005, +0.0005] | +0.0001 [−0.0001, +0.0003] |
| Infernix − SGLang | +0.0110 [+0.0103, +0.0117] | +0.0003 [+0.0001, +0.0006] |
| Infernix − vLLM | −0.0016 [−0.0021, −0.0011] | −0.0110 [−0.0117, −0.0104] |

**What each engine computes.** Meta's release has 4-bit weights and asks for 4-bit inputs (activations) to its MLPs, the largest matrices. More bits there bring the answers closer:

| MLP inputs | Prompts | Replies |
|---|---|---|
| Infernix (default) | 4-bit | 8-bit class (two 4-bit terms) |
| Infernix INT8 | 16-bit, on 8-bit weights | 16-bit, on 8-bit weights |
| Basalt | 4-bit | 16-bit |
| NInfer-all | 4-bit | 16-bit up to eight tokens a round, 4-bit above |

I did not establish what vLLM and SGLang compute from their code. vLLM's distances are those of 4-bit inputs on both paths, SGLang's those of more precise inputs on both.

**Infernix's options.** The same 300 passages, prompts / replies:

| | Prompts | Replies |
|---|---:|---:|
| the release's 4 bits everywhere (`--no-fast-path reply-mlp-a4-residual`, and the default of `windows-2026.12.25`) | 0.0302 | 0.0306 |
| default | 0.0302 | 0.0204 |
| `--a8-activations` | 0.0192 | 0.0192 |
| `--a16-activations` | 0.0191 | 0.0191 |

What remains at 16 bits is mostly the weights' own four bits. The options cost speed in prompts ([figures](muse-glimmer.md#more-precise-activations)).

**Scored again** on 28 December, on the build of the README's speeds (`23fcd8fb2`): both Infernix files have the same means to four decimals, INT8 the same scores at every position. NVFP4's replies moved by at most 0.0001 in a kind of text (WikiText 0.0368, code 0.0084: the README has these).

**Limits.** SGLang was scored one token at a time, though it drafts in the speed tests; the others drafted, Basalt in windows of 4 tokens. The passages are short; long prompts were not measured for the other engines.

### Mistral 5 Nano

25 December 2026, by the method of [Qwen4-35B-A3B's test](#qwen4-35b-a3b) with these differences. The reference is Mistral's published weights (MXFP4 experts,
BF16 for the rest) computed in FP32 by my own PyTorch version of Mistral's model code, since Transformers does not implement this model; nothing of Infernix computes in it. All three engines land within
0.001 to 0.008 of it, which a mistake in it would hardly allow. There are 300 passages of 512 tokens, 75 of each kind. The answers in the chat, code and
reasoning passages were written by Infernix with `--weights exact`.

| | Prompts, mean | Replies, mean | WikiText | Chat | Code | Reasoning | Same top word |
|---|---:|---:|---:|---:|---:|---:|---:|
| Infernix `--weights exact` | **0.0011** | **0.0011** | **0.0012** | **0.0018** | **0.0010** | **0.0005** | **98.8 %** |
| Infernix (default, Dense8) | 0.0015 | 0.0015 | 0.0016 | 0.0023 | 0.0014 | 0.0007 | 98.6 % |
| NInfer-all | 0.0043 | 0.0043 | 0.0039 | 0.0068 | 0.0041 | 0.0023 | 97.6 % |
| Basalt | 0.0076¹ | 0.0061 | 0.0066 | 0.0090 | 0.0053 | 0.0036 | 97.0 % |

¹ Basalt's prompt path gives scores at every 16th position only. The last column below compares every engine on those.

| Prompts | WikiText | Chat | Code | Reasoning | Mean | On Basalt's positions |
|---|---:|---:|---:|---:|---:|---:|
| Infernix `--weights exact` | 0.0012 | 0.0018 | 0.0010 | 0.0005 | 0.0011 | 0.0012 |
| Infernix (default, Dense8) | 0.0015 | 0.0023 | 0.0014 | 0.0007 | 0.0015 | 0.0015 |
| NInfer-all | 0.0040 | 0.0067 | 0.0041 | 0.0023 | 0.0043 | 0.0043 |
| Basalt ¹ | 0.0083 | 0.0104 | 0.0072 | 0.0045 | 0.0076 | 0.0076 |

**Paired differences** (95 % intervals, resampling whole passages; negative = the first is closer). Mean of the four kinds:

| | Prompts | Replies |
|---|---:|---:|
| Infernix − NInfer-all | −0.0028 [−0.0029, −0.0027] | −0.0028 [−0.0029, −0.0027] |
| Infernix − Basalt | −0.0061 [−0.0067, −0.0056] | −0.0046 [−0.0048, −0.0044] |
| Infernix − Infernix `--weights exact` | +0.0003 [+0.0003, +0.0004] | +0.0004 [+0.0003, +0.0004] |

The order is the same in all four kinds of text and on both paths. All of these distances are small: the experts, most of the model, are published in 4 bits, so every engine
runs them as they are, and what differs is the other layers and the arithmetic. Infernix's default stores the large dense layers in 8 bits, as Basalt's and NInfer-all's files do;
`--weights exact` keeps the published 16.

**Limits.** Infernix's default was scored on `windows-2026.12.25` and again on `1a362f0a2`, the build of the README's speeds: the same scores at every position. The passages are 512 tokens long, so Nano's sparse attention, which
starts to select above 2,048 tokens, is not exercised. Each engine drafts in the decode path as described
for Qwen4-35B-A3B.

### Qwen4-35B-A3B

24 December 2026; Infernix's two FP8 setups 27 December, on `bb2f6a52e`; all four of Infernix's again on 28 December ([below](#scored-again)). Unlike the older sections below, the reference here is not Infernix: it is Qwen's own BF16
release computed by Hugging Face Transformers in FP32. An engine's distance therefore holds everything that separates it from the official model: the rounding of the
weights, the precision of the activations, the 8-bit KV cache and its arithmetic. No engine's logits are rounded before scoring.

**Text.** 283 passages of 512 tokens: 75 each of WikiText-2, chat (IFEval questions) and reasoning (MATH-500), and 58 of code (HumanEval+). The
last three hold a question and an answer written by Qwen's FP8 release running in Infernix, in Qwen's own chat format, and only the tokens the model
wrote count. Both paths score the second half of each passage. *Prompt path*: the passage is read in one pass. *Decode path*: its first half is the prompt, and
the rest is forced one request at a time.

Mean KL divergence from the reference, decode path, and the average prompt path:

| | Prompts, mean | Replies, mean | WikiText | Chat | Code | Reasoning | Same top word |
|---|---:|---:|---:|---:|---:|---:|---:|
| *8-bit weights* | | | | | | | |
| Infernix FP8 | **0.024** | **0.024** | **0.031** | **0.054** | **0.007** | **0.005** | **95.8 %** |
| Infernix FP8, 8-bit dense layers | 0.025 | 0.025 | 0.033 | 0.056 | **0.007** | **0.005** | 95.7 % |
| Basalt 8-bit | 0.027¹ | 0.027 | 0.035 | 0.059 | 0.009 | **0.005** | 95.4 % |
| SGLang FP8 | 0.039 | 0.040 | 0.048 | 0.087 | 0.013 | 0.011 | 94.4 % |
| *4-bit weights* | | | | | | | |
| Infernix non-Dense8 | **0.051** | **0.051** | **0.068** | **0.112** | **0.013** | **0.013** | **93.7 %** |
| Infernix Dense8 | 0.055 | 0.053 | 0.070 | 0.114 | 0.014 | **0.013** | 93.6 % |
| Basalt | 0.055¹ | 0.054 | 0.075 | 0.114 | 0.015 | **0.013** | 93.5 % |
| vLLM | 0.082 | 0.083 | 0.112 | 0.175 | 0.022 | 0.022 | 92.0 % |
| SGLang | 0.086 | 0.087 | 0.115 | 0.186 | 0.023 | 0.025 | 91.8 % |
| NInfer | 0.092 | 0.089 | 0.114 | 0.190 | 0.026 | 0.025 | 91.6 % |

¹ Basalt's prompt path gives scores at every 16th position only. The last column below compares every engine on those.

| Prompts | WikiText | Chat | Code | Reasoning | Mean | On Basalt's positions |
|---|---:|---:|---:|---:|---:|---:|
| Infernix FP8 | 0.0312 | 0.0533 | 0.0060 | 0.0048 | 0.0238 | 0.0237 |
| Infernix FP8, 8-bit dense layers | 0.0332 | 0.0561 | 0.0072 | 0.0050 | 0.0254 | 0.0255 |
| Basalt 8-bit ¹ | 0.0369 | 0.0538 | 0.0099 | 0.0065 | 0.0268 | 0.0268 |
| SGLang FP8 | 0.0477 | 0.0865 | 0.0112 | 0.0100 | 0.0389 | 0.0377 |
| Infernix non-Dense8 | 0.0671 | 0.1118 | 0.0139 | 0.0129 | 0.0514 | 0.0491 |
| Basalt ¹ | 0.0768 | 0.1133 | 0.0168 | 0.0134 | 0.0550 | 0.0550 |
| Infernix Dense8 | 0.0709 | 0.1194 | 0.0148 | 0.0138 | 0.0547 | 0.0552 |
| vLLM | 0.1086 | 0.1769 | 0.0213 | 0.0225 | 0.0824 | 0.0815 |
| SGLang | 0.1148 | 0.1825 | 0.0226 | 0.0259 | 0.0865 | 0.0829 |
| NInfer | 0.1207 | 0.1951 | 0.0262 | 0.0265 | 0.0921 | 0.0879 |

**Paired differences** (95 % intervals, resampling whole passages; negative = the first is closer). Mean of the four kinds:

| | Prompts | Replies |
|---|---:|---:|
| Infernix Dense8 − Basalt NVFP4 | +0.0002 [−0.0050, +0.0051] | −0.0014 [−0.0027, −0.0001] |
| Infernix non-Dense8 − Basalt NVFP4 | −0.0059 [−0.0103, −0.0017] | −0.0028 [−0.0042, −0.0014] |
| Infernix FP8 − Basalt MXFP8 | −0.0030 [−0.0053, −0.0007] | −0.0027 [−0.0035, −0.0018] |
| Infernix FP8, 8-bit dense layers − Basalt MXFP8 | −0.0013 [−0.0034, +0.0010] | −0.0015 [−0.0024, −0.0006] |
| Infernix FP8, 8-bit dense layers − Infernix FP8 | +0.0016 [+0.0009, +0.0023] | +0.0012 [+0.0006, +0.0018] |
| Infernix non-Dense8 − Infernix Dense8 | −0.0033 [−0.0042, −0.0023] | −0.0014 [−0.0023, −0.0005] |
| Infernix Dense8 − vLLM | −0.0276 [−0.0305, −0.0250] | −0.0298 [−0.0321, −0.0276] |
| Infernix Dense8 − SGLang NVFP4 | −0.0317 [−0.0345, −0.0292] | −0.0343 [−0.0369, −0.0319] |
| Infernix Dense8 − NInfer | −0.0374 [−0.0402, −0.0347] | −0.0357 [−0.0386, −0.0331] |

Dense8's small lead over Basalt in replies comes from WikiText alone (−0.0057 [−0.0086, −0.0031]); chat, code and reasoning are level.

Infernix FP8 and Basalt MXFP8 differ in their weights as well as their arithmetic: Qwen's FP8 release keeps the dense layers in BF16, and Basalt's
pack rounds nearly all of them to 8 bits. `--weights dense8` makes Infernix round its own. That gives up a little under half of its lead in replies; in prompts the two are
then level.

<a name="scored-again"></a>
**Scored again** on `23fcd8fb2`, the build of the README's speeds: every setup's prompts and Dense8's replies have the same scores at every position. The means of the other replies are 0.0241 (FP8, as before), 0.0253 (FP8 with 8-bit dense
layers, as before) and 0.0515 (non-Dense8, against 0.0514: +0.0001 [−0.0008, +0.0009], no measurable change; by kind 0.0669, 0.1128, 0.0134 and 0.0129, the same top word in 93.8 %: the README has these). Reply scores move by a few 0.0001 between runs: [the guide](qwen4-35b-a3b.md#dense8-at-load---weights-dense8) has 0.0255 for `--weights dense8` from another run, 0.0253 here.

**Longer prompts.** Basalt reads prompts of 1,024 tokens and more with 4-bit activations, which 512-token passages do not reach. On 24 WikiText passages of 4,096
tokens, at the positions Basalt scores: Infernix FP8 0.0186, non-Dense8 0.0440, Dense8 0.0496, Basalt NVFP4 0.0613.
Dense8 − Basalt is −0.0117 [−0.0160, −0.0074]: 19 % closer. Chat, code and reasoning, and the other setups, were not measured at this length.

**What the weights allow.** NVIDIA's weights computed without rounding (`--lossless`) are at 0.0540 on prompts, so Dense8 (0.0547) and non-Dense8 (0.0514) are
limited by the 4-bit weights, not by the engine; on the long prompts Dense8 is 6 % further than that (0.0495 against 0.0467 at every position).
Dense8's `--a16-activations` reads 0.0519 and 0.0465.

**Limits.**
- In the decode path Infernix and NInfer draft as in the speed tests (Infernix FP8 without the copies of repeated text), and Basalt computes 4 tokens at a time as when it checks drafts. vLLM drafts with
  its MTP drafter (3 tokens) as there. SGLang was scored one token at a time, though it drafts in the speed tests.
- SGLang does not give the same scores twice: two runs over the same four passages read 0.0620 and 0.0602.
- The chat, code and reasoning texts come from one of the scored models (Qwen's FP8, in Infernix). Their replies favour that model's wording, if anyone's.

### Qwen3.8-27B NVFP4

All three engines run one model: NInfer's official artifact
[neroued/Qwen3.8-27B-nvfp4-NInfer](https://huggingface.co/neroued/Qwen3.8-27B-nvfp4-NInfer) (Unsloth's
NVFP4/FP8 weights; SHA256 `74d2c57145e6ff11d1d2faa79594477f9bc903a611af1fb20218189fbbb77d82`). vLLM cannot load
the artifact, so it loads [unsloth/Qwen3.8-27B-NVFP4](https://huggingface.co/unsloth/Qwen3.8-27B-NVFP4) with its
embedding replaced by the artifact's ([below](#vllms-checkpoint)). BF16 KV for every engine. The reference's
perplexity on the scored positions is 7.0353.

| Path | Engine | Mean KLD | × rounding | KLD 99.9 % | Top-1 agreement | PPL vs reference |
|---|---|---|---:|---|---|---|
| — | Honest rounding (noise twin, seed 1) | 0.00160 [0.00141, 0.00186] | 1.0 | 0.046 [0.036, 0.063] | 98.15 % [98.07, 98.22] | +0.07 % [+0.03, +0.10] |
| Prompt | Infernix (default) | 0.01690 [0.01604, 0.01798] | 10.5 | 0.655 [0.588, 0.786] | 94.47 % [94.34, 94.60] | +0.69 % [+0.56, +0.82] |
| Prompt | NInfer `40dec5ff3` | 0.01660 [0.01588, 0.01753] | 10.4 | 0.660 [0.561, 0.794] | 94.48 % [94.34, 94.61] | +0.67 % [+0.50, +0.84] |
| Prompt | vLLM 0.34.0 | 0.01788 [0.01703, 0.01891] | 11.2 | 0.698 [0.613, 0.817] | 94.26 % [94.13, 94.40] | +0.72 % [+0.58, +0.86] |
| Decode | Infernix (default: DFlash2 + n-gram drafts) | 0.00437 [0.00391, 0.00502] | 2.73 | 0.202 [0.168, 0.247] | 97.38 % [97.29, 97.47] | −0.12 % [−0.23, −0.01] |
| Decode | NInfer (MTP, 3 drafts) | 0.00436 [0.00387, 0.00500] | 2.72 | 0.205 [0.162, 0.280] | 97.51 % [97.42, 97.60] | −0.02 % [−0.10, +0.06] |
| Decode | vLLM (MTP, 3 drafts) | 0.01770 [0.01680, 0.01879] | 11.0 | 0.697 [0.578, 0.842] | 94.21 % [94.07, 94.35] | +0.85 % [+0.70, +1.00] |

### Qwen3.8-Flash-Next IQ3_S

All engines run one GGUF's weights:
[ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF)
IQ3_S. llama.cpp loads the GGUF itself, Infernix its import
[Wallawalla47/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-Infernix](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-Infernix)
(with its n-gram volume), Strata and Basalt their own packs built from it. KV is 8-bit for every engine:
INT8 for Infernix, Strata and Basalt, Q8_0 for llama.cpp. The reference's perplexity on the scored
positions is 4.6465.

| Path | Engine | Mean KLD | × rounding | KLD 99.9 % | Top-1 agreement | PPL vs reference |
|---|---|---|---:|---|---|---|
| — | Honest rounding (noise twin, seed 1) | 0.01601 [0.01545, 0.01659] | 1.00 | 0.577 [0.509, 0.636] | 95.36 % [95.21, 95.50] | +0.04 % [−0.08, +0.15] |
| Prompt | Infernix (default) | 0.01465 [0.01409, 0.01522] | 0.91 | 0.496 [0.458, 0.545] | 95.59 % [95.45, 95.74] | +0.08 % [−0.03, +0.19] |
| Prompt | llama.cpp b12810 | 0.01526 [0.01502, 0.01550] | 0.95 | 0.529 | 95.48 % [95.38, 95.59] | −0.07 % [−0.18, +0.03] |
| Decode | Infernix (default: DFlash2 drafts) | 0.01443 [0.01392, 0.01495] | 0.90 | 0.472 [0.435, 0.522] | 95.59 % [95.45, 95.73] | −0.04 % [−0.15, +0.07] |
| Decode | llama.cpp (forced 4-token windows) | 0.01531 [0.01508, 0.01554] | 0.96 | 0.527 | 95.40 % [95.29, 95.50] | −0.01 % [−0.12, +0.09] |
| Decode | Strata v0.2.22 (route tail skip off, its default since v0.2.17) | 0.01517 [0.01463, 0.01573] | 0.95 | 0.506 [0.454, 0.558] | 95.45 % [95.31, 95.59] | −0.03 % [−0.15, +0.08] |
| Decode | Basalt v0.5.7 (verify windows of 4) | 0.01922 [0.01859, 0.01986] | 1.20 | 0.579 [0.522, 0.632] | 95.29 % [95.14, 95.43] | +0.47 % [+0.33, +0.60] |

### Qwen3.8-Flash-Next NVIDIA FP4-Local

Infernix only, on its conversion of NVIDIA's quantization-aware-distilled FP4 checkpoint
[Wallawalla47/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix](https://huggingface.co/Wallawalla47/Qwen3.8-Flash-Next-NVIDIA-FP4-Local-Infernix)
(NVIDIA's NVFP4 experts with 16-bit activations and MXFP8 dense layers, bit-exact; its n-gram volume),
INT8 KV. The first 200 chunks only (51,000 scored positions), so the intervals are wider than the
tables above. Besides the default route, the reproducible route (`--reproducible`: no fast paths) and
each default fast path alone were measured. The reference's perplexity on the scored positions is
4.1642.

| Path | Engine | Mean KLD | × rounding | KLD 99.9 % | Top-1 agreement | PPL vs reference |
|---|---|---|---:|---|---|---|
| — | Honest rounding (noise twin, seed 1) | 0.01475 [0.01388, 0.01566] | 1.00 | 0.526 [0.465, 0.610] | 95.60 % [95.35, 95.85] | +0.15 % [−0.03, +0.33] |
| Prompt | Infernix (`--reproducible`, BF16 KV) | 0.01312 [0.01235, 0.01391] | 0.89 | 0.438 [0.381, 0.508] | 96.01 % [95.76, 96.25] | +0.01 % [−0.16, +0.18] |
| Prompt | Infernix (`--reproducible`) | 0.01318 [0.01242, 0.01399] | 0.89 | 0.440 [0.386, 0.499] | 96.02 % [95.78, 96.27] | +0.05 % [−0.15, +0.24] |
| Prompt | Infernix (default) | 0.01354 [0.01273, 0.01440] | 0.92 | 0.450 [0.380, 0.508] | 95.96 % [95.71, 96.20] | −0.02 % [−0.20, +0.15] |
| Decode | Infernix (`--reproducible`, DFlash2 drafts) | 0.01327 [0.01252, 0.01404] | 0.90 | 0.450 [0.392, 0.481] | 95.95 % [95.71, 96.19] | −0.01 % [−0.20, +0.17] |
| Decode | Infernix (default: DFlash2 drafts) | 0.01335 [0.01254, 0.01420] | 0.90 | 0.483 [0.416, 0.549] | 96.04 % [95.80, 96.27] | +0.08 % [−0.11, +0.26] |

The default route's fast paths on this model, each alone against the same route without it (paired on
the same positions; "worst" divides the upper bound of each statistic's change by honest rounding's
value and takes the largest):

| Fast path | Path | Δ Mean KLD | Δ KLD 99.9 % | Δ Top-1 agreement | Worst / honest rounding |
|---|---|---|---|---|---:|
| `expert-a4-residual` | prompt | +0.00017 [−0.00019, +0.00053] | +0.010 [−0.050, +0.069] | −0.08 pt [−0.24, +0.08] | 0.13 |

### Inkling 2 Mini

Measured 2026-11-29 (Infernix and NInfer, BF16 KV and NInfer's recommended KV) and 2026-11-30 (llama.cpp, Basalt,
NInfer with its replay KV, Infernix's `--a16-activations`). Every engine runs the checkpoint's own weights
([thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini): NVFP4 experts with
4-over-6 activation codes, MXFP8 layers), each from its own file of them: llama.cpp from ggml-org's
`Inkling-2-Mini-NVFP4` GGUF and Basalt from its `Inkling-2-Mini-NVFP4-MX8` pack (both: the release's NVFP4 experts
bit for bit, their dense projections in Q8_0 where the release keeps them in BF16; [Engines](#engines)), Infernix from
[wallawalla47/Inkling-2-Mini-Infernix](https://huggingface.co/wallawalla47/Inkling-2-Mini-Infernix) (SHA256
`4094c11bde9e4af44b30931a3a8d6a72b857a92668dca9b45bfe0a0575321b3b`), NInfer from
[neroued/Inkling-2-Mini-NInfer](https://huggingface.co/neroued/Inkling-2-Mini-NInfer) (SHA256
`ef6f6ae298795023cd513ef9442743dde06be2f38404283bf14af43c9ec910b6`), which keeps the checkpoint's expert codes and
adds offline max-calibrated W4A4 multipliers. All 611 chunks (155,805 scored positions). The reference is Infernix's
lossless route with BF16 KV and the model's BF16 logits (`--logits-dtype bf16`: the head's sums rounded once to BF16,
then its FP32 softcap, as the model computes them); every row here reads BF16 logits. The reference's perplexity on
the scored positions is 6.8907. Infernix's `--reproducible` route equals its default to every printed digit on both
paths (none of its default fast paths changes Inkling's arithmetic), and its decode statistics are the same with
DSpark drafting as one token at a time.

| Path | Engine | Mean KLD | × rounding | KLD 99.9 % | Top-1 agreement | PPL vs reference |
|---|---|---|---:|---|---|---|
| — | Honest rounding (noise twin, seed 1) | 0.01381 [0.01352, 0.01411] | 1.00 | 0.347 [0.325, 0.371] | 95.02 % [94.90, 95.14] | +0.09 % [−0.02, +0.20] |
| Prompt | Infernix (default, BF16 KV) | 0.01370 [0.01339, 0.01402] | 0.99 | 0.362 [0.329, 0.389] | 95.01 % [94.89, 95.12] | +0.10 % [−0.01, +0.21] |
| Prompt | Infernix (default, INT8 KV) | 0.01398 [0.01364, 0.01435] | 1.01 | 0.384 [0.351, 0.421] | 94.94 % [94.82, 95.07] | +0.13 % [+0.02, +0.24] |
| Prompt | NInfer `22c225b60` (BF16 KV) | 0.01479 [0.01445, 0.01515] | 1.07 | 0.391 [0.358, 0.430] | 94.63 % [94.51, 94.76] | +0.18 % [+0.07, +0.29] |
| Prompt | NInfer `22c225b60` (its recommended KV: FP8 full-attention layers) | 0.01495 [0.01463, 0.01529] | 1.08 | 0.411 [0.375, 0.455] | 94.63 % [94.51, 94.74] | +0.18 % [+0.07, +0.29] |
| Decode | Infernix (default since 2026-12-08: 16-bit expert activations; DSpark drafts, BF16 KV)† | 0.01069 [0.01053, 0.01085] | 0.77 | 0.296 | 95.66 % [95.56, 95.76] | −0.19 % [−0.28, −0.10] |
| Decode | Infernix (4-bit expert activations, the default before 2026-12-08; DSpark drafts, BF16 KV) | 0.01376 [0.01346, 0.01407] | 1.00 | 0.402 [0.359, 0.455] | 94.98 % [94.87, 95.10] | +0.04 % [−0.07, +0.16] |
| Decode | Infernix (4-bit expert activations, the default before 2026-12-08; DSpark drafts, INT8 KV) | 0.01377 [0.01347, 0.01409] | 1.00 | 0.349 [0.318, 0.388] | 94.93 % [94.81, 95.05] | +0.07 % [−0.04, +0.18] |
| Decode | NInfer (DSpark, 7 drafts, BF16 KV) | 0.01309 [0.01278, 0.01342] | 0.95 | 0.349 [0.312, 0.392] | 94.95 % [94.83, 95.06] | +0.03 % [−0.08, +0.14] |
| Decode | NInfer (DSpark, 7 drafts, FP8 full-attention KV) | 0.01332 [0.01303, 0.01364] | 0.96 | 0.357 [0.331, 0.397] | 94.81 % [94.69, 94.93] | −0.03 % [−0.14, +0.08] |

Each engine in its [replay](performance/engine-comparison.md#inkling-2-mini-infernix-vs-ninfer-basalt-and-llamacpp)
configuration, 8-bit KV everywhere (2026-11-30; the same reference and twin):

| Path | Engine | Mean KLD | × rounding | KLD 99.9 % | Top-1 agreement | PPL vs reference |
|---|---|---|---:|---|---|---|
| Prompt | Infernix (default, INT8 KV) | 0.01398 [0.01364, 0.01435] | 1.01 | 0.384 [0.351, 0.421] | 94.94 % [94.82, 95.07] | +0.13 % [+0.02, +0.24] |
| Prompt | NInfer `22c225b60` (FP8 KV, sliding windows FP8 too) | 0.01552 [0.01515, 0.01592] | 1.12 | 0.425 [0.385, 0.471] | 94.55 % [94.43, 94.67] | +0.23 % [+0.11, +0.35] |
| Prompt | llama.cpp b12844 (Q8_0 KV) | 0.01370 [0.01339, 0.01402] | 0.99 | 0.371 [0.352, 0.408] | 94.95 % [94.83, 95.07] | +0.04 % [−0.07, +0.16] |
| Prompt* | Basalt v0.6.0 (INT8 KV), the first token after a cold prefill | 0.00998 [0.00961, 0.01036] | 0.72 | 0.207 [0.169, 0.268] | 95.37 % [94.96, 95.78] | −0.03 % [−0.41, +0.36] |
| Decode | Infernix (4-bit expert activations, the default before 2026-12-08; DSpark drafts, INT8 KV) | 0.01377 [0.01347, 0.01409] | 1.00 | 0.349 [0.318, 0.388] | 94.93 % [94.81, 95.05] | +0.07 % [−0.04, +0.18] |
| Decode | NInfer (DSpark, 7 drafts, FP8 KV and windows) | 0.01399 [0.01367, 0.01432] | 1.01 | 0.370 [0.333, 0.403] | 94.78 % [94.66, 94.90] | +0.03 % [−0.08, +0.15] |
| Decode | llama.cpp (forced 4-token windows) | 0.01092 [0.01066, 0.01120] | 0.79 | 0.285 [0.265, 0.322] | 95.60 % [95.49, 95.71] | −0.19 % [−0.28, −0.09] |
| Decode | Basalt (verify windows of 4) | 0.01048 [0.01022, 0.01075] | 0.76 | 0.275 [0.256, 0.314] | 95.63 % [95.52, 95.74] | −0.22 % [−0.32, −0.12] |

\* Basalt's prompt path writes no logits: its row is every 16th scored position as its own request after a cold
prefill (9,776 positions, [Prompt path](#prompt-path)). On those positions the twin is 0.01423, Infernix's prompt path
0.01345 (0.95×) and decode path 0.01387 (0.97×), llama.cpp's 0.01426 / 0.01088, NInfer's 0.01499 / 0.01330 and Basalt's
decode path 0.01022 (0.72×).

Infernix's `--a16-activations` (the routed experts on 16-bit activations; BF16 KV, 2026-11-30), paired against its
default on the same positions:

| Path | Mean KLD | × rounding | Δ against the default | Top-1 agreement | PPL vs reference |
|---|---|---:|---|---|---|
| Prompt | 0.01028 [0.01004, 0.01054] | 0.74 | −0.00342 [−0.00362, −0.00324] | 95.74 % [95.64, 95.85] | −0.21 % [−0.30, −0.11] |
| Decode (DSpark) | 0.01027 [0.01003, 0.01053] | 0.74 | −0.00349 [−0.00366, −0.00331] | 95.73 % [95.62, 95.84] | −0.18 % [−0.28, −0.08] |
| Prompt, three 4-bit terms (`expert-a4-residual-3`, the option's default since 2026-12-08)† | 0.01024 [0.01009, 0.01038] | 0.74 | −0.00347 [−0.00366, −0.00329] | 95.71 % [95.61, 95.81] | −0.18 % [−0.27, −0.09] |

† Measured 2026-12-08 against the same reference (611 chunks, BF16 KV and logits); on that build the 16-bit prompt
row above reads 0.010377 ([design](maintainer/inkling2_mini-design.md) records the change). Intervals: the scorer's ±1.96 standard errors (no
interval for the 99.9 % value); the Δ is paired (`tools.quality.llama_kld`). Against the 16-bit prompt experts of the
same build, the three-term row's paired Δ is −0.000139 [−0.000226, −0.000058]: slightly closer to the reference.
Perplexity and top-1 agreement do not distinguish the two.

### Observations

- **27B prompt path.** All three engines sit at 10.4-11.2× honest rounding, with perplexity up
  0.67-0.72 %. Their intervals overlap, so this is the artifact's prompt path, not any one engine's:
  it computes with quantized activations (4-bit in the NVFP4 layers with the checkpoint's calibrated
  scales, 8-bit in the FP8 layers).
- **27B decode path.** Infernix and NInfer keep 16-bit activations in their decode and verify steps and
  fall to 2.7× honest rounding; their perplexity is within 0.12 % of the reference's (Infernix's interval
  ends just below zero). vLLM stays where its prompt path is (11.0×), consistent with 4-bit activations in
  its NVFP4 layers on every path.
- **IQ3_S floor.** Honest rounding is 10× higher here than on the 27B: a small rounding difference
  can change which experts the router picks, and the change then spreads. Infernix's, llama.cpp's and
  Strata's defaults come in slightly *below* it (0.90-0.96×), most likely because rounding to nearest at
  the same precisions has about half the error variance of stochastic rounding.
- **Basalt** is 1.20× honest rounding, and its +0.47 % perplexity is the only IQ3_S change whose
  interval excludes zero. Basalt computes some parts of the model with fewer bits (the
  [IQ3_S comparison](performance/engine-comparison.md#qwen38-flash-next-iq3_s-infernix-vs-strata-basalt-and-llamacpp) lists
  them: among them an 8-bit copy of the hyper-connection matrices and logits from a 2-bit copy of the head).
- **Strata** is 0.95× honest rounding. In the previous round (v0.2.11) it was 1.45×: its default route tail
  skip (a missed expert that every token of a verify window routes at rank 7 or lower is not computed) left
  out 3.9 million expert computations then. The skip has been off by default since v0.2.17.
- **FP4-Local** sits below honest rounding on both paths (0.89-0.92×), as IQ3_S does. Its two default
  fast paths are within rounding (at most 0.13× honest rounding), and its decode statistics are the
  same with DFlash2 drafting as with one-token decode (to every printed digit), as exact verification
  should leave them.
- **Inkling 2 Mini.** Honest rounding is high here too (0.0138, close to Flash-Next's): an expert choice moved by
  one rounding spreads, as on the other mixture-of-experts models. On 2026-11-30 Infernix's two paths sat at honest
  rounding (0.99-1.00×; its decode path is 0.77× since 2026-12-08, next note), and INT8 KV adds 0.0003 to its prompt path (1.01×) and nothing measurable to its decode path. The
  99.9 % tails are less even: Infernix's INT8-KV prompt tail and BF16-KV decode tail (1.11× and 1.16× honest
  rounding's 0.347, their intervals above it) and NInfer's two prompt tails (1.13-1.19×) sit above it, the other rows
  at it; a 99.9th percentile rests on the heaviest 156 positions, and the twin's on one seed. NInfer's prompt path is
  1.07× (its interval [1.05, 1.10]), 8 % further from the exact model than Infernix's, and 1.08× with its recommended
  FP8 KV. Its decode path is 0.95× ([0.93, 0.97]): 5 % closer than Infernix's decode path, with the intervals just
  apart. The gap is spread over the scored positions (every band of 32 positions from 256 to 511 shows it), so it is
  not long-range attention.
- **Inkling 2 Mini's decode gap was the experts' 4-bit activations.** Since 2026-12-08 Infernix's default decodes and
  verifies with 16-bit expert activations: 0.77× (BF16 KV), against 1.00× for the 4-bit decode it replaced, Basalt's
  0.76× and llama.cpp's 0.79×. Its prompts keep the checkpoint's 4-bit codes by default. The rest of this note is the
  measurement of 2026-11-30 that led to the change. The checkpoint gives its NVFP4 experts 4-bit
  activation codes (its four-over-six rule), and Infernix's default decoded with them, as the model was trained. A
  4-bit code amplifies a small upstream rounding difference into a different code, and the difference then spreads.
  Engines that give those experts more bits in decode land closer to the exact model: llama.cpp (8-bit, q8_1) 0.79×,
  Basalt (8-bit) 0.76×, Infernix's `--a16-activations` 0.74×, and NInfer, whose decode takes 16-bit activations in
  windows with few rows per expert and its calibrated 4-bit scales otherwise, 0.95× (with BF16 KV; 1.01× with its FP8
  sliding windows). The same holds on the prompt path (`--a16-activations` 0.74× there too). It costs speed:
  `--a16-activations` decodes 6 % slower with DSpark (263.7 against 247.5 tok/s, one request, INT8 KV) and reads
  prompts about half as fast (pp4096 10.7K against 20.1K tok/s).
- **Inkling 2 Mini with each engine's replay KV.** Infernix's INT8 rows are its BF16 rows within 0.0003; NInfer's FP8
  sliding windows add 0.0006 to both its paths (1.12× and 1.01×). llama.cpp's prompt path sits at honest rounding
  (0.99×). Basalt's prompt row is the first token after a cold prefill, read through a decode window: on those
  positions it is 0.70× against Infernix's prompt path's 0.95×, close to its own decode path (0.72×), so it shows its
  decode window's 8-bit activations more than its prompt path.
- **Inkling 2 Mini's scoring was corrected on 2026-11-29.** Infernix's rows were first scored from its FP32 logits
  rounded to BF16 by the scorer, which on Inkling 2 rounds after the softcap where the model rounds before it. That
  cost about 0.0003 in mean KLD and 0.22-0.25 pt of top-1 agreement on every Infernix row (1.01-1.03× then); the
  rows above are the engine's own BF16 logits ([Logits](#logits)).
- **Perplexity alone would hide most of this.** Rounding errors raise some tokens' probabilities and lower
  others about equally, so they cancel in perplexity: in the previous round Strata's distributions were 1.45×
  further from the exact model than honest rounding's while its perplexity matched the reference's to two
  decimals. See [PPL vs reference](#ppl-vs-reference).

## What the statistics mean

Every statistic compares, position by position, the engine's next-token distribution with the
reference's for the same preceding text.

- **The reference** is Infernix's lossless route on the same weights: every operation of the model
  correctly rounded at the model's own dtypes ([definition](maintainer/lossless-route.md)), BF16 KV,
  one pass per chunk. It is the model as specified, computed without error.
- **Honest rounding** (the noise twin) is the lossless route with every rounding made stochastic:
  each correctly rounded result goes up or down with probabilities set by the discarded fraction
  ([definition](maintainer/lossless-route.md#5-the-noise-twin)). It is an ideal implementation that is
  off by at most one unit in the last place at every rounding and by nothing else, so its distance
  from the reference is the model's own sensitivity to rounding. An engine near 1× computes as
  faithfully as rounding allows; 10× means ten times that distance.
- **Mean KLD** is the mean over positions of KL(reference ‖ engine): how much probability mass the
  engine moves, on average. Lower is better; 0 means identical distributions.
- **KLD 99.9 %** is the 99.9th percentile of the per-position KLD: how far the worst 0.1 % of
  positions (148 of 147,900) move.
- **Top-1 agreement** is the share of positions where the engine's most likely token is the
  reference's: how often greedy decoding would pick the same token.
- **PPL vs reference** is the engine's perplexity on the text as a change from the reference's:
  100 × (exp(mean(ln p_ref − ln p_engine)) − 1) %, with p the probability given to the text's actual
  next token, on the same positions.

### PPL vs reference

Perplexity measures how well a model predicts the text; here every engine runs the same weights, so
an engine's absolute perplexity is the reference's times the ratio above. The absolute values differ
in the third decimal, and their own intervals (±0.22 on the 27B) measure which text was sampled
rather than the engine, so this page quotes only the paired change. That change shows a systematic
shift: the 27B's quantized prompt path makes the text 0.7 % less likely on average. It cannot show
noise. Rounding errors raise some tokens' probabilities and lower others about equally, so they
cancel in the mean log-likelihood: Strata v0.2.11's IQ3_S row (2026-11-05, its route tail skip on) was
1.45× honest rounding by KLD and 0.00 % by perplexity. KLD, its tail and top-1 agreement measure the distance from the intended distributions,
not whether the noise happened to favour this text, which is why llama.cpp's own quality comparisons
lead with them.

## How it was measured

### Text, chunks and positions

The WikiText-2 raw test set (`wiki.test.raw`), tokenised by each model's tokenizer and cut into 580
chunks of 512 tokens (FP4-Local: the first 200). As in `llama-perplexity --kl-divergence`, each chunk is scored on its second
half: the predictions of tokens 257-511 from positions 256-510, 255 per chunk, 147,900 in all. The
reference is written as llama.cpp's `_logits_` base file (`infernix-certify reference --format
llama-kld`), which holds the tokens and the reference's log-probabilities, so every engine reads the
same tokens and is scored against the same distributions.

### Logits

Every row is scored at BF16 precision: the reference writes BF16 logits; NInfer and vLLM produce BF16
logits; Infernix's rows are its engine's own BF16 logits (`--logits-dtype bf16`: the head's sums rounded once,
then whatever the model computes past the head, as the reference's); Strata's and Basalt's rows are rounded to
BF16 by the scorer (`infernix-certify llama-rows --round-logits bf16`), and llama.cpp's by its patch
(`LLAMA_KLD_ROUND_BF16`). Rounding logits to BF16 is itself a small KLD; applying it to every row keeps
the comparison fair. The Qwen models' rows used the scorer's rounding of Infernix's FP32 logits: with nothing
past their heads, it rounds the head's sums once to BF16 as `--logits-dtype bf16` does. On Inkling 2 it would
round after the softcap, where the model rounds before it (NInfer applies its softcap to BF16 logits and keeps
them in BF16). So on Inkling 2 llama.cpp's and Basalt's FP32 logits, which their heads write already capped, are
rounded at the model's point: each logit's head sum is recovered from the cap in binary64 (30 atanh(y / 30)),
rounded once to BF16 and capped again (`llama-rows --round-logits bf16 --softcap 30`, llama.cpp's patch with
`LLAMA_KLD_SOFTCAP=30`). Checked on Infernix's own FP32 logits (20 chunks, BF16 KV) against its BF16 logits: mean KLD
equal to within 3.4e-9 and every row's top-1 the same, but 11 % of rows differ by more than 1e-6 (at most 9.9e-6;
the recovery's binary64 sum carries about 2^-23 of a logit, so a few logits a row land one BF16 step away). The
check's criterion, set before the run, asked for 99 % of rows within 1e-6, so it failed that criterion; the
differences are four orders of magnitude below those between engines.

### Prompt path

Each chunk is one prompt forward, and the scored rows are that forward's logits: what an engine
computes when it reads a prompt. Strata and Basalt compute no logits on their prompt paths, so on the Qwen
models they have decode rows only. Basalt reads a prompt's last token through a decode window, so on Inkling 2
Mini its nearest row is the first token after a cold prefill: every 16th scored position of a chunk (256, 272,
..., 496) as its own request whose prompt is the chunk's tokens up to that position, with its prompt cache off
(`tools/quality/engines/basalt.py --first-token-stride 16`, `llama-rows --stride 16`). That row holds its
prompt path's keys and values and its decode window's arithmetic for the last token; every other engine's
statistics are also given on the same positions.

### Decode path

Each chunk's first 257 tokens are one prompt, whose last row is the first scored row. The remaining
255 positions are generated in one request with the engine's own speculative decoding, the text's
tokens forced: a draft is accepted only when it equals the text's next token, every committed
position's row is the one the engine computed for the text's actual history, and rows computed
after a rejected draft are discarded and recomputed by the next window. This scores the kernels an
engine decodes with (decode steps and verify windows at its own window sizes) rather than its
prompt kernels. How each engine is forced:

| Engine | Drafting | Forcing |
|---|---|---|
| Infernix | its default drafter (27B: the artifact's DFlash2 plus n-gram copy drafts; IQ3_S and FP4-Local: the DFlash2 companion), automatic draft length | `infernix-certify decode`: each step's row is recorded, then the text token's logit is raised so the engine's own acceptance takes it |
| NInfer | MTP, 3 drafts | the same in its decision step (patch) |
| vLLM | MTP, 3 drafts | a `compute_logits` hook records each row and raises the text token's logit ([`vllm_rows.py`](../tools/quality/engines/vllm_rows.py)) |
| llama.cpp | none in `llama-perplexity` | the patch feeds windows of 4 text tokens (a verify of 3 drafts that are all correct) |
| Basalt | verify windows of 4 | its own `ppl_gate` protocol, with the patch dumping each row |
| Strata | — | it computes logits only in its verify windows and sends any prompt longer than `--short-read` wholly through its batched path, so every token of the chunk is read through its verify windows (as its own quality tool reads them); the first half is not one batch and its MTP drafter is idle |

Infernix's 27B decode rows are recorded on eager rounds (`--no-cuda-graph`); its first 40 chunks with
CUDA graphs gave bit-identical rows.

### Scoring and intervals

Rows go to `infernix-certify llama-rows`, which computes llama-perplexity's per-position statistics
against the base file (`apps/certify/llama_kld.h`); llama.cpp's rows come from llama-perplexity
itself (on Inkling 2 Mini with its patch writing every row's values, `LLAMA_KLD_POSITIONS`, so its intervals are
the same bootstrap as every other row's; its Qwen rows give its own ±). [`tools/quality/llama_kld.py`](../tools/quality/llama_kld.py) turns the per-position values
into the published statistics, with 95 % intervals from 10,000 bootstrap resamples of whole chunks
(seed 20261025). [`tools/quality/engine_compare.py`](../tools/quality/engine_compare.py) runs the
steps in order, resumes after a failure, and writes `report.md` and `report.json`.

## Engines

Each engine ran its latest version on 2026-11-27 (on Inkling 2 Mini, 2026-11-29/30) with its own default or recommended configuration;
the patches only take logits out.

| Engine | Version | Platform | Settings |
|---|---|---|---|
| Infernix | `windows-2026.11.27` (its candidate `2c18e6f8`: the release's later fix changes no arithmetic) | Windows, CUDA 13.4 | default route; 27B BF16 KV; IQ3_S and FP4-Local INT8 KV and the n-gram volume; decode one request with the recommended drafting: 27B `--spec dflash2 --draft-tokens auto --ngram-draft-tokens auto` (its screened full head), Flash-Next `--spec dflash2 --draft-model FILE --draft-tokens auto --lm-head-draft` |
| NInfer | `master` `40dec5ff3` + [patch](../bench/engine_quality/patches/ninfer-40dec5ff3.patch) | WSL2, CUDA 13.4 | prompt: its CausalScoring route; decode: its Generation route, `--spec mtp --draft-tokens 3`, one request, no CUDA graphs; BF16 KV, BF16 logits |
| Infernix (Inkling 2 Mini) | rows and twin: `windows-2026.11.27-48-g05d4bf8d0-dirty`, the tree holding `b78a821c1`'s change (the honest-rounding twin; the other routes compute as `05d4bf8d0`'s); reference: `windows-2026.11.27-46-g091043016-dirty`, holding `f874b2f8f`'s (`--logits-dtype bf16`) | Windows, CUDA 13.4 | default route, BF16 and INT8 KV; decode one request with `--spec dspark --draft-tokens auto --lm-head-draft` |
| NInfer (Inkling 2 Mini) | `master` `22c225b60` + [patch](../bench/engine_quality/patches/ninfer-22c225b60.patch) | WSL2, CUDA 13.4 | prompt: its CausalScoring route; decode: its Generation route, `--spec dspark --draft-tokens 7` (its recommended), one request, eager; BF16 KV, and its recommended FP8 full-attention KV (`examples/configs/rtx5090-inkling2-mini.toml`, sliding-window layers BF16); BF16 logits |
| vLLM | 0.34.0 (pip, torch 2.14, cu130) | WSL2 | its defaults (KV auto = BF16), `enforce_eager`, prefix caching off; decode `speculative_config={"method": "mtp", "num_speculative_tokens": 3}`, one request |
| llama.cpp | b12810 + [patch](../bench/engine_quality/patches/llama.cpp-b12810.patch) | Windows, CUDA 13.4 | `llama-perplexity -c 512 -b 512 -ctk q8_0 -ctv q8_0`, its default placement (`--fit`: experts that do not fit run on the CPU) |
| Strata | v0.2.22 (`b28ca95`, engine 0.1.69) + [patch](../bench/engine_quality/patches/strata-v0.2.22.patch) | Windows, CUDA 13.4 | its setup's IQ3_S configuration for this PC ([config](../bench/engine_quality/configs/strata-qwen3.8-flash-next-iq3_s.json)): INT8 KV, `--expert-cache auto`, `--prefill auto`, `--spec 4 --spec-min-p 0.5` with its MTP head, route tail skip at its default (off since v0.2.17) |
| Basalt | v0.5.7 (`400b411`) + [patch](../bench/engine_quality/patches/basalt-v0.5.7.patch) | Windows, CUDA 13.4 | its GSQ-RCO IQ3_S pack (format 2), `--kv int8`, `ppl_gate` with verify windows of 4 |
| llama.cpp (Inkling 2 Mini) | b12844 (`db11654`) + [patch](../bench/engine_quality/patches/llama.cpp-b12844.patch) | Windows, CUDA 13.4 | ggml-org's `Inkling-2-Mini-NVFP4` GGUF (the release's NVFP4 experts, every other matrix Q8_0), `llama-perplexity -c 512 -b 512 -ngl 99 -fa on -ctk q8_0 -ctv q8_0` (its replay settings' KV); decode in forced windows of 4 (its replay's DSpark verified 3 drafts a window) |
| NInfer (Inkling 2 Mini, replay KV) | as above | WSL2, CUDA 13.4 | its Inkling replay configuration: `--kv-dtype fp8 --swa-kv-dtype fp8` (2026-11-30) |
| Infernix (Inkling 2 Mini, 2026-11-30) | `31fb96eef` with this round's scoring tools | Windows, CUDA 13.4 | `--a16-activations`, BF16 KV, as above |
| Basalt (Inkling 2 Mini) | v0.6.0 (`111b050`) + [patch](../bench/engine_quality/patches/basalt-v0.6.0.patch) | Windows, CUDA 13.4 | its default pack `Inkling-2-Mini-NVFP4-MX8` (the release's NVFP4 and MXFP8 experts bit for bit; the attention, gate, convolution and output projections Q8_0; the head rounded to Q8_0 at load), `--kv int8 --prompt-cache 0`; decode `ppl_gate` with verify windows of 4 (its decode rows are the same at any width, its precision notes say); prompt rows: first tokens after cold prefills ([Prompt path](#prompt-path)) |

TensorSharp, measured on 2026-11-05, is not in this round: its `main` removed the NInfer route and its direct-CUDA
Qwen engines on 2026-11-16 (`8757ac00`), and its latest release (v2026.10.23) never had that route, so no current
TensorSharp reads the 27B artifact.

What each patch does:

- **NInfer** (Inkling 2 Mini, `22c225b60`: the same tool with hooks in Inkling's scoring, decision and DSpark
  steps): `ninfer-kld-rows` reads the base file's chunks and writes each row: on the prompt path
  through its scoring route (`NINFER_SCORE_LOGITS_DUMP`), on the decode path (`--decode`) through hooks
  in its decision step that record the row and raise the text token's logit (`NINFER_DECODE_ROWS_DUMP`).
  Since its packed prefill (`c90f21124`) the prompt's last row comes from a third head projection, which the
  patch hooks too.
- **llama.cpp**: `LLAMA_KLD_ROUND_BF16` rounds the logits to BF16 before scoring (with `LLAMA_KLD_SOFTCAP=C`
  at a softcapped model's point, the head's sums: [Logits](#logits));
  `LLAMA_KLD_DECODE_T=N` scores the second half through forced windows of N tokens instead of the
  prompt batch; `LLAMA_KLD_POSITIONS=FILE` (b12844's patch) writes every scored row's values in
  `infernix-certify`'s positions format.
- **Strata**: `STRATA_LOGPOS_ROWS=FILE` dumps every verify-window row (position, vocabulary, logits).
- **Basalt**: `BASALT_PPL_ROWS=FILE` dumps every row it scores, in its `ppl_gate` protocol and (v0.6.0's patch) in its
  stream scoring (`score=N`), which the first-token rows use.

### vLLM's checkpoint

NInfer's artifact keeps Unsloth's NVFP4 and FP8 words unchanged and stores the embedding as FP8 rows
with one BF16 scale per row; Unsloth's checkpoint stores it in BF16.
[`make_vllm_27b_copy.py`](../bench/engine_quality/make_vllm_27b_copy.py) copies Unsloth's checkpoint and
overwrites only its embedding with BF16(code × scale) of the artifact's rows, the exact product rounded
once. An embedding row's output is BF16 in the model, so this is the same model the artifact holds.

## Repeating the measurement

1. **Weights.** Download the artifacts and checkpoints named above (the 27B `.ninfer`, Unsloth's
   27B checkpoint for vLLM, the IQ3_S GGUF, Infernix's IQ3_S and FP4-Local artifacts with their
   `.ngram` volumes, the DFlash2 companion, and both Inkling 2 Mini artifacts) and
   build Strata's and Basalt's packs of the GGUF with their own tools. Make vLLM's checkpoint:

   ```bash
   python bench/engine_quality/make_vllm_27b_copy.py UNSLOTH_DIR qwen3_8_27b_nvfp4.ninfer vllm-27b
   ```

2. **Engines.** Build `infernix-certify` from this repository. Check out each other engine at its
   version, apply its patch with `git apply` (which also works in llama.cpp's unpacked release tarball),
   and build:

   ```bash
   # llama.cpp b12810 (Windows; vcvars64 and CUDA 13.4 on PATH)
   cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF
   cmake --build build --target llama-perplexity
   ```

   ```bash
   # NInfer 40dec5ff3 (Linux or WSL2)
   cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DNINFER_TARGET=rtx5090 -DNINFER_BUILD_ENGINE=ON -DNINFER_BUILD_APPS=ON -DBUILD_TESTING=OFF -DNINFER_BUILD_BENCHMARKS=OFF
   cmake --build build --target ninfer-kld-rows
   ```

   ```bash
   # Strata v0.2.22 (Windows; vcvars64 and CUDA 13.4: its build works from CUDA 13.3)
   cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DSTRATA_PORTABLE=ON -DSTRATA_BUILD_TESTS=OFF
   cmake --build build --target strata
   ```

   ```bash
   # Basalt v0.5.7 (Windows; CUDA 13.4; Qwen3.8-Flash-Next only)
   cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120 -DBUILD_TESTING=OFF -DBASALT_MODELS=qwen4exp
   cmake --build build --target basalt
   ```

   ```bash
   # Inkling 2 Mini: llama.cpp b12844 (as b12810 above) and Basalt v0.6.0 (Windows; CUDA 13.4; Inkling 2 only)
   cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF
   cmake --build build --target llama-perplexity
   cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120 -DBUILD_TESTING=OFF -DBASALT_MODELS=inkling2
   cmake --build build --target basalt
   ```

   ```bash
   # vLLM 0.34.0 (Linux or WSL2)
   uv venv --python 3.12 vllm-venv
   uv pip install --python vllm-venv/bin/python --torch-backend=cu130 "vllm==0.34.0" numpy
   ```

3. **Configurations.** [`bench/engine_quality/configs/`](../bench/engine_quality/configs/) holds the
   exact configurations of these runs. Their paths are this machine's: edit the artifact, text,
   binary and work paths (and the WSL paths in the NInfer and vLLM command lines).

4. **Run.** From the repository root, with Python 3.11 and numpy:

   ```bash
   python -m tools.quality.engine_compare plan bench/engine_quality/configs/qwen3.8-27b-nvfp4.json
   python -m tools.quality.engine_compare run bench/engine_quality/configs/qwen3.8-27b-nvfp4.json
   python -m tools.quality.engine_compare report bench/engine_quality/configs/qwen3.8-27b-nvfp4.json
   ```

   `plan` lists the steps; `run` executes the ones not yet done (`--only ID,...` selects some) and
   logs each to `WORK/logs`; `report` writes `WORK/report.md` and `report.json`. A test run on a
   few chunks: set `"chunks"` (and a separate `"work"`) in a copy of the configuration. A work
   directory belongs to the inputs that produced it (`WORK/manifest.json`: the artifact's files, the
   text's digest, `infernix-certify --version`'s build id, the settings; and each finished step's
   arguments and the files they name outside `WORK`): a run or report under inputs that differ is
   refused with the reason (use another work directory). A directory from before these identities
   reports only with `report --unverified`, which says so in the report.
   On this machine, with the references and honest-rounding twins of the previous round reused (the same
   artifacts and chunks; the lossless route's bits are fixed by contract), the 27B took 3.7 GPU hours (vLLM's
   eager decode 1.8 of them), IQ3_S 2.8 and FP4-Local's 200 chunks 1.0 (`qwen3.8-flash-next-fp4-local.json`:
   its `"arms": "split"` runs the reproducible and default routes and each fast path alone). Inkling 2 Mini's
   two configurations (`inkling2-mini.json`, then `inkling2-mini-int8.json` in the same work folder, sharing its
   reference and twin) took 4.2 GPU hours: the reference 0.6, Infernix's rows 1.6, NInfer's 1.6, the twin 0.4.

## Limitations

- **One text, one context.** WikiText-2 in 512-token chunks: short contexts in English prose.
  Long contexts, code, chat and thinking were not measured.
- **One honest-rounding seed per model.** The spread between seeds was not measured.
- **Strata's and Basalt's decode rows only**, and Strata's protocol differs as described above.
- **Speculative drafting differs by engine.** It changes which window sizes compute each row, not
  which tokens are scored; acceptance under forced text is low for some drafters, which only means more
  windows.
- **These builds.** Later versions of any engine, Infernix included, were not measured.
