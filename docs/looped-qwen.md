# Looped Qwen3.8-27B and Qwen4-35B-A3B (loop adapters)

`--loop-adapter PATH` applies a recurrent-depth loop adapter to a Qwen3.8-27B artifact at runtime: the
[Looped Qwen3.8-27B](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B) adapter (Jason Titus, MIT; reference
code [jasontitus/loopedqwen](https://github.com/jasontitus/loopedqwen)). The artifact is unchanged: the engine reads
the adapter's own files at load. `--loop-passes N` sets the depth (1-8, default 3; 1 is the base model), and
`--loop-cd-omega X` turns on the release's LoopCD-Hidden with weight `X` (0.15 in the release; default 0, off).
`--loop-passes` is also the deepest a request may run: each request can name its own depth (below).

```
infernix-serve qwen3_8_27b_plain_nvfp4full-dflash2.infernix --loop-adapter C:\adapters\looped-qwen38 --loop-passes 3 --loop-cd-omega 0.15
```

Every product command takes the three options: `infernix-serve`, `infernix` (CLI) and `infernix-perplexity`, and
`--loop-default-passes N`.

## Per-request depth

`--loop-passes N` allocates the visits (KV and Gated DeltaNet state) for N passes; a request runs any depth from 1 to
N:

- the request field `loop_passes` (an integer, 1 to N) on `/v1/chat/completions`, `/v1/responses` and `/v1/messages`;
  a larger value is refused (400, `invalid_prompt`; at `--loop-passes 1` only 1 is accepted). A server without a loop
  adapter ignores the field;
- without it, `--loop-default-passes` (default N).

Reasoning effort never changes the depth: `loop_passes` is the one way a request picks it.

A request of depth d runs the core's passes 0 .. d − 1 over the first visits, then the coda, with the gates of a d-pass
run: the remaining-pass rows (`T − 1 − p`) are depth d's, so each shallower depth has its own copies of the core's
low-rank sites with its gates folded in (the depth variants: 3 passes at N = 3, `N (N − 1) / 2` in general, plus
depth 1's coda without its updates) and its own gate rows for the entry and mixers. Depth 1 is the base model.
LoopCD-Hidden runs on depth d's last pass for d ≥ 2.

A round runs rows of one depth: the Engine groups a cycle's decode and control rows by depth and runs the groups in
turn (a group waits at most one round per other group present). CUDA Graphs are captured at the default depth; a
round at another depth runs eagerly. A prompt of a depth other than N carries its depth in its prefix-cache keys,
so states never cross depths: a conversation that changes depth prefills again.

Checked on the 5090 (plain Qwen3.8-27B NVFP4, `--loop-passes 3`, 2026-12-02):

| Check | Result |
|---|---|
| perplexity at depth 3 of 3 (quick corpus) | 1.495518, as before per-request depth |
| depth 2 of 3 (`--loop-default-passes 2`) against `--loop-passes 2` | 1.497262 both, identical |
| depth 1 of 3 against no adapter | 1.490808 both, identical |
| served depth 1 (eager) against the base server | the same 493-token answer, byte for byte |
| `loop_passes: 4` | 400 `invalid_prompt` |
| a 9,856-token prefix at depth 3, then depth 2 | depth 2 reads 0 cached tokens; its second request reads 9,856 |
| depths 1, 2, 3 at once (production's line, 4 lanes) | all three finish, each in its own rounds |

Decode one request at a time on production's line (`--spec dspine`, a short answer): depth 1 340 tok/s (eager: the
base server's graphs give 378), depth 2 ~300, depth 3 ~255 (graphs). Prompt scoring: depth 2 of 3 4,892 tok/s, depth
3 4,119 (this run; 4,379 earlier the same day), depth 1 6,957 (the base 6,945).

## The adapter's files

The adapter is published as MLX safetensors (FP32, 62.85M parameters, 240 MiB) with a JSON beside it:
`v3.1/ckpt_200.safetensors` and `v3.1/ckpt_200.json` (the v3.1 release; v3's `ckpt_final.*` has the same layout).
`--loop-adapter` takes their directory (it must hold exactly one `ckpt_*.safetensors`) or the `.safetensors` file;
the `.json` of the same name must lie beside it. The adapter was trained on `Qwen/Qwen3.8-27B` (revision
`37561816`); on another checkpoint of the same shapes (a fine-tune such as Swift-1.5, or a merged LoRA) it loads but
is untested. An adapter for another layout is refused by name: every tensor must be present with this model's shape,
and none may be left over.

## What it computes

The 64 layers run as prelude 0-23, core 24-39 `T` times, coda 40-63 (at `T = 3`: 96 layer visits per token).

- **Pass 0** is the base model's core.
- **Before each later pass p** the workspace entry replaces the residual: with the anchor `a` (the residual before
  the core's first pass) and `s` (the previous pass's output), `ns = RMSNorm_s(s)`, `na = RMSNorm_a(a)`,
  `ŝ = ns · rms(a) / rms(ns)`, `δ = entry_b (entry_a [ns; na])`, and
  `x = a + tanh(g_state) ⊙ (ŝ − a) + g_mix ⊙ δ`.
- **Before each core layer of a later pass** the cross-pass mixer:
  `x ← x + κ ⊙ x + γ ⊙ mix_b (mix_a RMSNorm(s))`, `s` again the previous pass's output.
- **The core layers' projections** on a later pass (Gated DeltaNet `in_proj_qkv`, `in_proj_a`, `in_proj_b`,
  `out_proj`; attention `q_proj`, `k_proj`, `v_proj`, `o_proj`; MLP `up_proj`, `down_proj`) take a rank-16 LoRA
  `W x + 2 · B diag(1 + pass_delta[p−1] + rem_delta[T−1−p]) A x`, and the coda layers 40-51 the same LoRA without
  the gate when `T > 1`.

Every gate (`g_state`, `g_mix`, `κ`, `γ` and the LoRA's) is its base plus the row of its pass and the row of its
remaining passes, as the reference code indexes them (clamped to the trained rows).

Each visit has its **own KV cache or Gated DeltaNet state**: at `T = 3` the 16 full-attention layers become 24 KV
layers and the 48 linear-attention layers 72 state layers, so the same `--kv-capacity` costs 1.5 times the KV bytes.
The prefix cache keeps every visit's state (checked: a repeated 3,520-token prompt read 3,513 from it and answered the
same). A DFlash2 or DSpine drafter taps each stored layer's output at its last visit; the Gated DeltaNet replay
registers the looped layer counts (48 + 12 (T − 1)) for T = 2..8.

### LoopCD-Hidden (`--loop-cd-omega`)

The release contrasts the last pass with the one before at inference time (its default for thinking requests). With
`m` the last pass's output and `r` the previous pass's (the residual leaving the core at the last two passes), each
column becomes

`h = m + ω (m − r)`, then `m ← h · rms(m) / rms(h)` (RMS-matched, `rms(v) = sqrt(mean(v²) + 1e-6)`),

before the coda. ω is per lane: a request whose prompt opens in reasoning (thinking on) runs with `--loop-cd-omega`,
one with thinking off with 0, so its residual is the plain loop's. Prompts given as token ids (completions,
`infernix-perplexity`) run with ω. Because the two kinds differ in every layer from the core's end on, a thinking-off
prompt's prefix-cache keys carry a mark of their own: it shares no cached state with prompts that run with ω, in
either direction (checked: after a thinking-on request, a thinking-off one with the same 9,856-token cached prefix
read 0 tokens from the cache with `--loop-cd-omega 0.15` and all 9,856 without it; two thinking-off requests share
their prefix as usual). It needs two passes at least (`--loop-passes 1` with a nonzero ω is refused) and enters the
persisted prefix cache's fingerprint. The reference is always the previous pass (the release's `prev`).

### How Infernix runs it

- The entry and mixer are their own Ops (`include/infernix/ops/loop.h`, ported from NInfer-all's loop Ops): FP32
  parameters as stored, statistics and low-rank products in FP32, BF16 output, each checked against a naive FP64
  oracle (`infernix_ops_elementwise_test loop`).
- The LoRA updates are the [LoRA adapter](lora.md) machinery's sites, one set per visit: the pass's gate is folded
  into `B` in FP32 before the factors' BF16 rounding, so a visit's term is exactly what `--lora` computes for an
  adapter whose `B` is the gated one.
- A pass's 16 mixers read the same previous pass output: a call of up to 64 columns (decode, verification) computes
  their low-rank products in one product at the pass's entry (`loop_mix_project`) and lands each mixer from it where
  it stands (`loop_mix_apply`, the bytes `loop_mix` writes); a prompt chunk runs each mixer whole through the tiled
  wide products and expansions (NInfer-all `4a3a7d7e` and `17687f3a`).
- The loop Ops sum a call of more than 64 columns in another order than a narrower one. A verification call's width
  is its round's rows together, so a verification call wider than 64 columns runs the entry and mixers in slices of
  64 columns or fewer: a request's bytes do not depend on the other requests in its round. A prompt chunk follows its
  own request and keeps the wide products.
- LoopCD-Hidden is the `loop_cd_hidden` Op after the last pass's last core visit, reading each column's lane weight
  from the round state (`RoundState::loop_lane_omega`, written when a request binds its lane).
- `--loop-passes 1` binds nothing and runs the base model's kernels.
- Per-request depth: `execution::LoopParameters::depths` holds each depth's steps (the visit whose state a layer uses,
  the operands it runs, the visit a drafter's taps know it by), `TextParameters::loop_blocks` the depth variants'
  operands (their LoRA sites from `LoopAdapter::depth_lora`), and `RoundState::loop_depth` the depth of the forward
  the Program is about to run (`ProgramImpl::select_loop_depth`, which refuses rows of different depths).

## Looped Qwen4-35B-A3B

The same options run [Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B)'s
`ckpt_best_alesha_v3` adapter (the `alesha-v3` checkpoint with its `.json` beside it; reference math
[jasontitus/loopedqwen-next](https://github.com/jasontitus/loopedqwen-next), `loop_math.py`) on a Qwen4-35B-A3B artifact
(family `qwen4_exp`) whose routed experts are resident:

```
infernix-serve qwen4-35b-a3b-nvfp4.infernix --loop-adapter C:\adapters\looped-qwen4-35b\ckpt_best_alesha_v3.safetensors --loop-passes 3
```

The adapter loops layers 12-27 (12 Gated DeltaNet and 4 attention layers) and was trained on the model's 4-stream
hyper-connection residual, so every mean and RMS of the loop is taken per stream of 2,048 values:

- The entry (passes 2 and later) mixes the anchor `a` (the residual entering layer 12) with the previous pass's exit
  `s`: `a + tanh(g_state) (rms_match(norm_s(s), a) - a) + tanh(g_mix) rms_match(delta, a)`, with
  `delta = entry_b entry_a [norm_s(s); norm_a(a)]` (the `delta_rms_match` form; the adapter's `.json` names it). The RMS
  of `delta` comes from `entry_b`'s Gram matrix per stream (computed once at load), so the delta is never staged.
- Four cross-pass mixers (before layers 15, 19, 23 and 27, passes 2 and later) add
  `tanh(kappa) x + tanh(gamma) rms_match(mix_b mix_a norm(m), x)` to the residual `x`, where `m` is the previous
  pass's core exit.
- The gates per pass are the `*_pass` / `*_rem` slots of the 27B's rule (clamped to the trained slots).
- `--loop-cd-omega X` runs LoopCD-Hidden before the coda as the adapter's `.json` configures it (per stream, against
  the first or the previous pass); it applies to every prompt.
- The adapter's 202 LoRA pairs are all zero in the release (its runners drop them), so Infernix runs none of them: an
  adapter with a nonzero `lora_b` is refused, as are DFlash bridges, `layer_tap` mixers and a stream count or width
  other than the model's.

What differs from the 27B:

- One depth: every request runs `--loop-passes` (a request's `loop_passes` other than it is refused, and
  `--loop-default-passes` is not offered). Each extra pass has its own Gated DeltaNet state and attention KV for the
  core, so `--loop-passes 3` holds 18 attention layers' KV per token instead of 10.
- Resident experts only: a start that offloads the experts (they do not fit, or an offload option asks for it)
  refuses the adapter.
- Prompt calls run the loop's operations across all their columns; decode and verification calls run them in slices
  of at most 64 columns, so a row's result does not depend on how many rows share the round.
- Layer-major prompt walks, paired calls and prefill groups are not taken with a loop (the forward runs chunk-major),
  and the lossless route refuses it.
- DFlash2 and MTP read their taps from the last pass.

### Prompt split (`--loop-prompt-split`)

`--loop-prompt-split` runs the prompt at one pass and generation at `--loop-passes`, the Prompt-Split form of
[Loop4-HC v3.0](https://huggingface.co/0xBakeer/Loop4-HC-35B-A3B) (its `LOOP4HC_PROMPT_SPLIT`), on the same adapter:

- Prompt chunks, forced tokens and scored positions (every call that is not a decode or verification round) run the
  core once, the base model's work, and LoopCD-Hidden does not apply to them. Their extra passes would enter with the
  bridges (entry and mixers) off, from the anchor itself, and so compute pass 1's state again: instead, each core layer
  writes its pass-1 state into the later passes' slots (attention layers append their K/V and index keys there with
  their own projection, Gated DeltaNet layers copy their convolution and recurrent states). The generation rounds'
  later passes read the prompt through that state.
- Decode and verification rounds run every pass, bridged, as without the option.
- `--loop-passes` must be 2 or more. The option is part of the prefix cache's key: a cache written with it is not read
  without it.

A prompt then costs about the base model's prefill (the copies add one attention projection per extra pass and
attention layer of the core), and the KV and state the extra passes hold are those of the plain loop. Loop4-HC
reports Prompt-Split at three passes within 0.2 points of its uniform three passes on its own 8-suite benchmark
(80.86 % against 81.02 %, stock 80.29 %), measured on its own adapter, not on `alesha-v3`; Infernix has not measured
its quality with this adapter.

## Not supported yet

- `--lora`, `--ablate` and `--lossless` / `--reference` together with `--loop-adapter` are refused.
- Prefill groups (`--fast-path prefill-groups`, a candidate on the Qwen3.8-27B, not registered by default) do not
  apply with two or more passes: naming the path is refused.
- The release's recalibrated MTP head (`model-mtp.safetensors`, which reads the residual before the final norm) is not
  read; the artifact's own MTP head and DFlash2 drafter are used (NInfer-all measured more accepted drafts with the base
  heads).
- Flash-Next, the 122B and Inkling 2 refuse the loop options; Qwen4-35B-A3B runs them with resident experts (above).

## Measurements

RTX 5090, 2026-12-02, plain Qwen3.8-27B NVFP4 (`qwen3_8_27b_plain_nvfp4full-dflash2.infernix`, the adapter's own base
revision), adapter v3.1 (`ckpt_200`).

**Perplexity** (`infernix-perplexity --quick --kv-dtype bf16`, 261,167 tokens of `ninfer-ppl-1m-v1`):

| Run | Mean NLL | Against the base | Score rate |
|---|---:|---:|---:|
| no adapter | 1.490808 | | 6,973 tok/s |
| `--loop-passes 1` | 1.490808 | identical | 6,993 tok/s |
| `--loop-passes 2` | 1.496824 | +0.40 % | 4,126 tok/s |
| `--loop-passes 3` | 1.495273 | +0.30 % | 2,845 tok/s |
| `--loop-passes 4` | 1.493789 | +0.20 % | 2,219 tok/s |

The loop does not lower the NLL of reference text (NInfer-all found the same on WikiText); its claimed gain is in
reasoning. The rates above are the first port's (`632dc8ab`), whose entry and mixers ran their narrow kernels over
prompt chunks: `T = 3` scored at 0.41 times the base. With the tiled wide products (same day, same corpus):

| Run | Mean NLL | Against the base | Score rate |
|---|---:|---:|---:|
| no adapter | 1.490808 | | 6,965 tok/s |
| `--loop-passes 1` | 1.490808 | identical | 7,050 tok/s |
| `--loop-passes 3` | 1.495518 | +0.32 % | 4,379 tok/s (old build in the same window: 2,906) |
| `--loop-passes 3 --loop-cd-omega 0.15` | 1.496890 | +0.41 % | 4,356 tok/s |

`T = 3` now scores at 0.63 times the base (the 64/96 bound is 0.67); its NLL moved by +0.016 % with the wide products'
other summation order. LoopCD-Hidden raises the NLL of reference text by 0.09 % (NInfer-all: it moves the NLL by less
than the base model's distance from its FP64 reference; its gain is on reasoning, AIME 24 of 30 against 19 there).

**Serving** (`--spec dflash2 --draft-tokens auto --max-concurrency 2 --kv-dtype k4v2`, greedy, one request at a time):
three AIME 2025 I problems (1, 2, 3; answers 70, 117, 16).

| Run | Answers right | Output tokens (thinking) | Decode |
|---|---|---|---|
| no adapter | 2 of 3 (32 for 16) | 840 (626), 1,293 (1,005), 1,561 (1,219) | 388-412 tok/s |
| `--loop-passes 3` | 3 of 3 | 685 (464), 1,558 (1,234), 1,139 (813) | 261-282 tok/s |

Three problems decide nothing about quality; they show that the loop runs, answers correctly and decodes at about
0.66 times the base (the visit bound is 0.67). The KV pool at `T = 3` held 467,264 tokens against the base's 745,280
with the same options.

**A production 27B line** (`--spec dspine` with Tencent's DSpine drafter, `--vision --vision-offload on`,
`--max-concurrency 4 --decision-lanes 1 --kv-dtype k4v2 --kv-capacity auto`, measured on a fork that also passed its scheduling option
`--working-set`; greedy, one request at a time; the same three problems, a 64-pixel image, a 13.8K-token prompt):

| Run | Answers right | Output tokens | Decode | 13.8K prompt, first token |
|---|---|---|---|---|
| no adapter | 3 of 3 | 653, 1,619, 988 | 368-405 tok/s | 1.12 s |
| `--loop-passes 3` | 3 of 3 | 711, 1,433, 1,258 | 267-352 tok/s | 1.86 s (old build: 2.72 s) |
| `--loop-passes 3 --loop-cd-omega 0.15` | 3 of 3 | 643, 1,133, 1,211 | 245-357 tok/s | 1.87 s |

All three start and answer the image ("red"). Decode with the one-product mixers is the old build's within the
noise of different texts (old build: 254-274 tok/s on these problems): decode was already at the visit bound.

### Looped Qwen4-35B-A3B

RTX 5090, 2026-12-06, Qwen4-35B-A3B NVFP4 Dense8 (`Qwen4-35B-A3B-NVFP4-Dense8-Infernix.infernix`), `ckpt_best_alesha_v3`.

**Exactness.** With every gate of the adapter zeroed (`g_state`, `g_mix`, `κ`, `γ`: base and per-pass rows), each pass
enters from the anchor itself and the loop computes the base model three times over. Greedy, `--spec auto` (DFlash2),
four prompts of 38 to 6,508 tokens and up to 200 answer tokens: `--loop-passes 3` and
`--loop-passes 3 --loop-prompt-split` gave the base model's answers token for token, so the later passes' state slots,
and prompt split's copies into them, hold what pass 1 computes.

**Perplexity** (Infernix's `serving.md`, `looped-qwen.md` and `cli.md` as one text, 106,311 scored tokens,
`--context 4096`):

| Run | Mean NLL | Against depth 1 | Score rate |
|---|---:|---:|---:|
| `--loop-passes 1` (the base model) | 1.928482 | | 7,765 tok/s |
| `--loop-passes 2` | 1.929725 | +0.06 % | 5,734 tok/s |
| `--loop-passes 3` | 1.929863 | +0.07 % | 4,618 tok/s |

As on the 27B, the loop does not lower the NLL of reference text; the adapter's own gain (0.1621 to 0.1545 nats at
three passes) is on its held-out validation set.

**Serving** (greedy, `--spec auto` (DFlash2), `--max-context 16384`, `--no-prefix-reuse`, thinking off, one request at a
time):

| Run | 6,508-token prompt | Its 160 answer tokens | Short prompts' decode |
|---|---:|---:|---:|
| no adapter | 19,618 tok/s | 407 tok/s | 665-1,088 tok/s |
| `--loop-passes 3` | 10,291 tok/s | 226 tok/s | 380-608 tok/s |
| `--loop-passes 3 --loop-prompt-split` | 17,946 tok/s | 242 tok/s | 361-568 tok/s |

Prompt split takes the prompt back to 0.91 times the base's rate (the plain loop: 0.52); decode stays the loop's. The
answers of all three agree on the short prompts' facts (1,591; $0.05; an iterative Fibonacci); the long prompt's
summaries differ in wording. `--loop-cd-omega 0.15` with prompt split, thinking on, answers the same prompts coherently.
Neither form's quality has been measured on a benchmark here.
