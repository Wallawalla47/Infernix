# Perplexity evaluation

`infernix-perplexity` measures the causal perplexity produced by a v3 `.ninfer` artifact.
It uses the artifact's tokenizer, Text model, selected Main KV representation, final normalization,
and main output head. It is an offline evaluator, not a serving endpoint or a logits-export API.
Only Text weights and resources are loaded; Vision and speculative components are not required.

## Mistral 5 Nano

The text scoring Engine reads the Tekken tokenizer and the trunk of a
`MistralLarge5ForCausalLM` artifact. Ordinary runs use
`--weights dense8`, all large dense matrices in 8 bits. `mixed8`, which
`--reference` and `--a8-activations` select if you choose none,
keeps the recurrent and expert
in/out projections and the head in BF16. `exact`
uses the stored BF16 matrices. The full routed MXFP4 banks and BF16
embedding use 49.53 GB of pinned RAM plus staging and reserve. With
limited RAM the Engine can fetch records from the artifact. An optional
`--expert-stripe FILE` supplies their tails from another drive.
Ordinary scoring uses 16-bit activations and defaults to FP32 logits.
For comparisons `--logits-dtype bf16` rounds each head sum to BF16
before computing the normalization and all token scores. The exact
routes round the exact head sum directly to BF16. Exact selects stored
weights only. For experimental lossless text scoring use
`--lossless --kv-dtype bf16` with `--weights exact` or omit the
weight selection. This also preserves BF16 values in the KV cache.
The experimental `--reference` route accepts all three weight sets.
For Nano its KV default is `fp8-blocked` (four scales per unrotated
K/V pair). Use `--kv-dtype bf16` for the BF16 control. The ordinary
`fp8` codec uses other scaling and rotation. The reference uses
MXFP8 activations for checkpoint-scaled matrices
loaded as MXFP8. Routed expert inputs default to MXFP8. Use
`--weights mixed8 --reference-experts bf16` with `--reference` for
the pinned Mistral fork's SM120 arithmetic. The report includes the
resolved `reference_experts` choice for this route.
[Unbound NVFP4](qwen4-35b-a3b.md#unbound-v20) defaults to `--weights dense8`, and Unbound FP8 defaults to
`--weights exact`. Both accept either choice. Lossless scoring uses the stored weights.
The report's `weights` field records the selection (on Qwen4-35B-A3B too, where `--weights dense8` scores
[a Dense8 version](qwen4-35b-a3b.md#dense8-at-load---weights-dense8) of a 16-bit artifact). The offline Engine
accepts one text window at a time, with a prefill chunk of up to 4,096.
That is the default with every KV format but `fp8-blocked` when the context
is at least that long and the workspace fits; where it does not fit,
2,048, 1,024 or 512 is taken, and otherwise (also with `fp8-blocked`,
`--lossless` or a context below 4,096) 128 or a shorter context. A window
whose first 1,024 tokens or more repeat the previous window's keeps their
state from the second such window on, with the same scores (on the Qwen
models with experts in VRAM and on Inkling 2 the state at a call's end, so
the repeated tokens have to fill a prefill chunk; not with `--lossless`). It uses the full
vocabulary and does not need a proposal head. Outside lossless mode, with `prompt_hidden_states`
the C++ scoring API returns each block's next normalized mixer input,
using the normalized readout for the last block.

```bash
./build/apps/infernix-perplexity models/mistral5-nano.infernix \
  --corpus eval/corpora/perplexity-1m/manifest.json \
  --quick --kv-dtype bf16
```

## Run the fixed corpus

The repository includes `ninfer-ppl-1m-v1`, a fixed set of 16 independent UTF-8 streams covering
English reference text, English long-form text, Chinese reference text, and Infernix C++/CUDA code.
`full` selects all streams; `--quick` selects one stream from each domain.

```bash
./build/apps/infernix-perplexity models/qwen3_8_27b_nvfp4.ninfer \
  --corpus eval/corpora/perplexity-1m/manifest.json \
  --quick \
  --kv-dtype fp8
```

The default evaluation uses a 4,096-token context and a 2,048-token stride. Use `--context` and
`--stride` to change that protocol, or score one UTF-8 file with `--text FILE`. Each window is
prefilled in passes of `--prefill-chunk` tokens (a multiple of 128, default 16384 with offloaded experts,
4096 on Inkling 2, Mistral 5 Nano and Qwen4-35B-A3B with resident experts,
2048 on Muse Glimmer 1.5 and 1024 otherwise; one window a call with `--lossless` on Qwen4), recorded in
`report.json` as `prefill_chunk_tokens`. On Qwen, INT8, NVFP4, FP8 and K8V4 KV round it down to whole
prompt-attention waves (896 tokens on Qwen3.8-27B). The pass size changes only the order of
rounding, but on artifacts with 4-bit activations that order matters more than it seems: on the
official Qwen3.8-27B NVFP4 artifact, chunks of 256-7168 tokens moved perplexity by -0.6 % to
+0.8 % against one pass per window, with no trend in the chunk size, and every chunked run sat at
a KL divergence of 0.025-0.033 from the one-pass run (about 4 % of positions change their top
token), as large as switching the KV cache between BF16 and INT8. The Q6 artifact, with 16-bit
activations, moved 15 times less (KL 0.0021). So treat a perplexity difference under about 1 %
between two NVFP4 builds or settings as noise unless it holds at several chunk sizes.
`--reference` runs the design reference, the quality gate's base arm: the lossless route with the
configuration's declared lossy steps applied exactly (the activation quantization the artifact permits,
FP4-Local's 4-bit experts with `--expert-a4-activations`, and the `--kv-dtype` codec: `bf16` stores V as
FP16, every other format its production codes, read exactly); it implies `--lossless`, and `report.json` records it as
`execution.reference` ([definition](maintainer/lossless-route.md#3b-the-design-reference---reference)).
`--lossless` (Qwen3.5/3.6/3.8, Qwen3.8-Flash-Next, Qwen4-35B-A3B, Mistral 5 Nano, Inkling 2 and Muse Glimmer 1.5)
runs the lossless route, the quality
reference's: every operation of the model's Hugging Face forward pass correctly rounded (Inkling 2's routed experts in
their declared four-over-six NVFP4 and MXFP8 arithmetic), so a score depends on the window's tokens alone; one pass
per window (give `--prefill-chunk` the context; Inkling 2 always scores a window in one pass), BF16 KV, no fast path,
FP32 logits ([definition](maintainer/lossless-route.md)). Inkling 2 takes `--lossless` for text windows, and
`--reference` with `--kv-dtype bf16` (V stored as FP16; its coded KV formats are not built yet). Saved with
`--save-top-tokens`, it is the reference that `--kl-reference` measures other runs against, and
`report.json` records it as `lossless`. [Model-level numerical quality](maintainer/model-quality.md)
has the method and the recorded results. Qwen3.8-Flash-Next reads its n-gram volume from `<model>.ngram` unless
`--ngram-volume FILE` names it, as in `infernix` (and with offloaded experts, Flash-Next's or the 122B's,
`--expert-stripe FILE` as there too). Its windows
prefill through the generation path, the SSD expert tier included, keeping each position's final
residual; the LM head then runs over them in tiles of 64 positions with FP32 logits. The available Main
KV representations are `bf16`, `bf16p`, `int8`, `fp8`, `nvfp4`, `k8v4`, `k4v2` and, on Mistral 5 Nano, `fp8-blocked`;
unlike `infernix` and `infernix-serve`, which default to `bf16` (Muse Glimmer 1.5: `int8`), `infernix-perplexity`
defaults to `fp8`. `int8` scores with the fast
prompt-attention kernel, and `nvfp4` with its fast kernel over more than 768 visible keys, as
`infernix-serve` prefills them by default; `--use-original-int8-prefill-kernel` and
`--use-original-nvfp4-prefill-kernel` score them with the original kernels and require the matching
`--kv-dtype`. As in `infernix-serve`, the fast paths qualified for the artifact's configuration (its kernels and KV format) run
unless `--reproducible` selects the reproducible route; `--lossless` never runs a fast path. `report.json` records the kernels as `original_int8_prefill_kernel` and
`original_nvfp4_prefill_kernel`, and the fast paths that ran as `fast_paths`.

```bash
./build/apps/infernix-perplexity models/qwen3_8_27b.ninfer \
  --text notes.txt \
  --context 16384 --stride 8192 \
  --kv-dtype int8
```

Run `./build/apps/infernix-perplexity --help` for the complete command surface. The evaluator loads
the model once, reads and tokenizes every selected stream before scoring, and writes readable
startup, corpus, scoring, and per-stream summaries to stderr. Interactive weight loading and
scoring use one transient progress line; redirected scoring emits persistent progress every ten
seconds. `--log-level debug` exposes internal startup and stream-begin detail. The final
domain/overall table remains product output on stdout; the independent full-precision machine
report is `report.json` under `profiles/perplexity/` unless `--output` supplies an empty directory.

For KV-format comparisons, the recommended long-context profile is the full corpus with
`--context 65536 --stride 32768` and without `--quick`.

## KL divergence from a reference run

Perplexity only sees each target token's probability, so a numerical change can move it in either
direction, and a few streams can dominate the result. A KL divergence comparison measures how far
each next-token distribution moved. First record a reference, normally with `--kv-dtype bf16`:

```bash
./build/apps/infernix-perplexity models/qwen3_8_27b.ninfer \
  --corpus eval/corpora/perplexity-1m/manifest.json --context 65536 --stride 32768 \
  --kv-dtype bf16 --save-top-tokens ref-bf16-64k.bin
```

`--save-top-tokens FILE` writes each scored position's 256 most probable tokens (the most scoring
returns) and their log-probabilities (about 2.1 GB for the full corpus). Then score the setting
under test with the same corpus, mode, context and stride:

```bash
./build/apps/infernix-perplexity models/qwen3_8_27b.ninfer \
  --corpus eval/corpora/perplexity-1m/manifest.json --context 65536 --stride 32768 \
  --kv-dtype nvfp4 --kl-reference ref-bf16-64k.bin
```

The run scores the reference's tokens at every position and reports KL(reference ‖ this run)
over those tokens plus one bucket for all other tokens. Merging the other tokens can only lower the
divergence, so the result is a lower bound of the full KL divergence, up to rounding: each bucket's
probability is one minus the sum of its side's top probabilities, from FP32 log-probabilities, so on a
near-certain row (the top tokens within about 1e-7 of all the mass) the rounding of that sum decides the
bucket, and a row's value can come out a few times 1e-8 below zero, or up to about 4e-7 where the full
divergence is near 1e-12 (candidates RX-73, a controlled test on rows of that shape). That is far below any
budget the quality tools decide on, so the approximation is kept; `mean_reference_top_mass`
shows how much probability they cover (95 % for 32 tokens on Qwen3.8-27B; references written
before 2026-10-12 hold 32). It also reports top-1 agreement (the same most probable token: the two
runs' top token ids are equal, an exact tie in either broken by token id, as llama-perplexity's "Same top p"
compares them; `infernix-certify`'s arms count a tie at the top as agreement instead) and the
mean target-token NLL change. `report.json` gains a `kl_divergence`
object: overall mean, standard deviation and quantiles, and the same statistics by context length,
the number of tokens before the predicted one, in buckets `[0,1K)`, `[1K,2K)`, `[2K,4K)` and so on.
Each stream and each window carries its own `kl_divergence` (a window's has the overall statistics
without quantiles or buckets), so stream- and window-level paired comparisons are possible. The
evaluator refuses a reference recorded for a different corpus, mode, context or stride, or whose
windows hold different tokens, or that has any byte after its end marker (an appended or concatenated
file; `infernix-certify` refuses the same, candidates RX-362). It reads `--kl-reference` before it creates `--save-top-tokens`, and
refuses, before the model loads, an output (`--save-top-tokens`, `--save-tokens`, or the `.tmp` file
either is written through) that is the same file as an input or as the other output (another spelling of
the path or a link included), or as the report's own files in a named `--output` directory. The inputs
include what the load reads without being named: the artifact's continuation files and n-gram sidecar,
and both files of a `--lora` or `--loop-adapter` selection. After the load it also refuses an output that
is a document of the corpus. Such a command leaves the reference and the corpus as they were.
`--save-top-tokens` is written beside its name and put in place when the run
finishes and the whole `--kl-reference` has been checked, so a run that fails or stops (or a comparison
holding more windows than the run) leaves an earlier file of that name unchanged; the reference
is checked as it is written and read (a row no distribution gives, a repeated token, a stored target
log-probability that disagrees with the row's top tokens is refused). One document of the corpus
under two stream ids is refused. `infernix-certify` checks its `--out` files and their staging files
(`.tmp`, or `.partial` for a llama.cpp arm's rows and summary) the same way
against `--reference`'s parts and the other inputs, and its `reference --design --reference` reads
the parts before it writes.

`report.json` gives every window's `input_hash` and every stream's `token_fingerprint` (FNV-1a of the input tokens), so two
runs can be told to have scored the same tokens, and the execution settings include `loop_passes`,
`loop_default_passes` and `loop_cd_omega` as the Engine resolved them.

`--save-tokens FILE` writes each scored window's input tokens, targets and fingerprint as JSON, so an
external evaluator can write a `--kl-reference` file for the same windows
(`tools/flash_next/fp64_kl_reference.py` does so with the FP64 reference forward of
Qwen3.8-Flash-Next).

`--fast-path NAME` (repeatable) also runs that fast path whether or not it is qualified for the
configuration; it exists to measure a candidate. `--no-fast-path NAME` (repeatable) scores the default route
without one path it selects (a leave-one-out arm; a path not selected fails startup). Qwen3.8-Flash-Next artifacts score through the
same route as generation; `--ngram-volume FILE` names their n-gram volume when it is not
`<artifact>.ngram`.
`--expert-a4-activations` scores nvidia/Qwen3.8-Flash-Next-FP4-Local or Qwen4-35B-A3B with 4-bit expert activations
([FP4-Local](qwen3_8-flash-next.md#nvidia-fp4-local-checkpoint), [Qwen4-35B-A3B](qwen4-35b-a3b.md#routes-and-precision)); `report.json` records it as
`expert_a4_activations`. `--a16-activations` scores the artifacts whose routed experts NVIDIA specifies as W4A4
(NVFP4, NVFP4 Dense8 and NVFP4-QAD) with 16-bit expert activations and NVIDIA's NVFP4 Qwen3.8-27B artifacts with
16-bit activations at every text projection (on Qwen4-35B-A3B Dense8, its 16-bit-class prompt routes), and
`--a8-activations` scores infernix-serve's 8-bit route, which the reproducible and lossless routes refuse (Qwen4-35B-A3B
Dense8 takes it by default); `report.json` records them as `expert_a16_activations` and `a8_activations` (as resolved:
true on a Dense8 default run). `--q8-weights` scores Inkling 2 with infernix-serve's 8-bit weights
(the same refusals), recorded as `q8_weights` (as resolved: `--a8-activations` implies it; the flag as given is
`q8_weights_requested`). `--kv-window-dtype auto|bf16|bf16p|int8` scores Inkling 2 with its
sliding windows in that format, as in `infernix-serve` (`auto`, the default, follows `--kv-dtype`: `int8` under the
default `fp8`), recorded as `kv_window_dtype`. `--lora PATH` scores the model with a LoRA adapter applied
([LoRA adapters](lora.md)); `report.json` names it in `execution.lora_adapter` (`null` without one). `--loop-adapter
PATH` with `--loop-passes N`, `--loop-default-passes D` and `--loop-cd-omega X` scores the model with a loop
adapter (Looped Qwen3.8-27B, or Looped Qwen4-35B-A3B or Qwen3.8-Flash-Next at the adapter's fixed depth:
[Looped Qwen](looped-qwen.md)); `report.json` names it in `execution.loop_adapter`
(`null` without one). `--ablate FILE`
scores the model with an ablation sidecar applied ([Ablation sidecars](ablate.md)); `report.json` names it in
`execution.ablate_sidecar` (`null` without one). The
[numerical acceptance policy](maintainer/model-quality.md#6-numerical-acceptance-policy-and-fast-paths)
uses its own corpus and tool (`infernix-certify`).

## Runtime YaRN override

`--rope-yarn-factor F` accepts finite values in `[1,4]` (default `1`, native RoPE unchanged).
This startup-fixed Engine override does not alter the artifact or converter. It only extends the
allowed ceiling: request longer scoring windows explicitly with `--context`; the default remains
4,096 tokens and the stride remains 2,048. Memory limits still apply. Long-context extrapolation
is not a guarantee of quality. Keep the factor fixed when comparing other numerical settings;
`report.json` records it as `rope_yarn_factor` in the execution configuration.

## Metric

For a stream `x[0..N)`, every token after `x[0]` is scored exactly once. A window `[b,e)` with target
suffix `[s,e)` contributes:

```text
log p(x[i] | x[b], ..., x[i-1])  for i in [s,e)
```

Each window starts from empty State and Main KV, so history before `b` is deliberately excluded.
The reported metric is therefore fixed-window, truncated-context causal perplexity:

```text
mean_nll = -sum(logprob) / scored_tokens
perplexity = exp(mean_nll)
```

A scored log-probability must be finite and not above 0 by more than 1e-3: FP32 rounding can put a
log-probability a few units in the last place above 0, which is used as it is, but anything larger is no
probability and the run stops with an error naming it, rather than reporting an NLL below 0 or a perplexity
below 1 (candidates RX-361). The same tolerance applies to the rows of a `--kl-reference` file and to both target log-probabilities of
every divergence (the reference's and the evaluated one; candidates RX-412). A reference row whose target is
more probable than its recorded top-1 token by more than the same 1e-3 in log-probability is refused too,
since a single token cannot outrank the most probable one (candidates RX-413). And a target outside the
listed tokens adds its probability to theirs: a row where the sum passes 1 by more than 1e-3 is refused. `mean_nll` is
the log-perplexity and is always finite. When `exp(mean_nll)` exceeds the largest double (`mean_nll` above
about 709.78) the report has `"perplexity": null` and `"perplexity_overflow": true` beside the finite
`mean_nll` (in every aggregate: overall, stream, domain and window), and the console shows `inf`
(candidates RX-363); a `null` perplexity with `"perplexity_overflow": false` does not occur.

The first window scores `[1,min(context,N))`. Each later window advances by `stride` targets while
retaining up to `context-stride` preceding tokens as local context. Streams never share history.

## Comparing runs

For a numerical comparison, keep the corpus, context, stride, and execution settings fixed except
the variable being measured. Compare KV formats with the same artifact and weight formats with the
same KV format.

The corpus name is a workload scale, not an exact token count. Exact input and scored-token counts
are runtime results from the current artifact tokenizer and are recorded in each report. Reports
contain unrounded NLL/PPL values for every window, stream, domain, and the token-weighted overall
aggregate.

The schema-v3 report identifies the artifact's architecture, public name, actual weight formats
and prefill signature alongside the workload and numerical results. `artifact.files` lists the files the
Engine opened (the entry and every continuation file the artifact's directory declares) by name, size and
modification time, and `artifact.ngram_volume` the n-gram volume it read (`--ngram-volume`, else a Qwen4
artifact's own sidecar; `null`: none), so two reports of one path scored on different file generations differ.
