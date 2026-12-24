# Looped Qwen (loop adapters)

Three recurrent-depth loop adapters run at runtime with `--loop-adapter`: Looped Qwen3.8-27B (below),
[Looped Qwen4-35B-A3B](#looped-qwen4-35b-a3b) and [Looped Qwen3.8-Flash-Next](#looped-qwen38-flash-next). Each is read
from its authors' own files beside the artifact; none is converted into it. Looping needs the adapter: running the core layers again with no trained entry or mixers
(a launch option alone) changes the model without training it to use the extra passes, and the published measurement
of that approach on Qwen4-35B-A3B lost accuracy: three passes over layers 20-23 with the base weights answered 54 of
156 paired GPQA Diamond questions against the single pass's 66, thinking off
([Shokou1/Looped-Qwen4-35B-A3B-3x-q4](https://huggingface.co/Shokou1/Looped-Qwen4-35B-A3B-3x-q4)). Infernix does
not offer it.

## Looped Qwen3.8-27B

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
same). A DFlash2 or DSpine drafter taps each stored layer's output at its last visit, and causal scoring's per-layer
hidden states (`hidden_state_layers`) hold one row per stored layer from the same visit; the Gated DeltaNet replay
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

## Not supported yet

- `--lossless` / `--reference` together with `--loop-adapter` are refused (`--lora`, `--dynamic-lora` and `--ablate` run beside it:
  [LoRA adapters](lora.md), [Ablation sidecars](ablate.md)).
- Prefill groups (`--fast-path prefill-groups`, a candidate on the Qwen3.8-27B, not registered by default) do not
  apply with two or more passes: naming the path is refused.
- The release's recalibrated MTP head (`model-mtp.safetensors`, which reads the residual before the final norm) is not
  read; the artifact's own MTP head and DFlash2 drafter are used (NInfer-all measured more accepted drafts with the base
  heads).
- Qwen3.5-family mixture-of-experts models (the Qwen3.6-35B-A3B and the 122B) and Inkling 2 refuse the loop options;
  Qwen4-35B-A3B's adapter and its limits are in [Looped Qwen4-35B-A3B](#looped-qwen4-35b-a3b).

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
reasoning. On the published NVIDIA artifacts (same corpus and options, 2026-12-07): NVFP4-QAD Exact 1.467186 without the
adapter, the same total at `--loop-passes 1`, 1.474245 at `T = 3` (+0.48 %, 4,490 against 7,220 tok/s); NInfer's NVFP4
`.ninfer` 1.470036, the same total at depth 1, 1.478241 at `T = 3` (+0.56 %, 4,050 against 6,550 tok/s). The rates above are the first port's (`632dc8ab`), whose entry and mixers ran their narrow kernels over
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

## Looped Qwen4-35B-A3B

`--loop-adapter PATH` also applies Jason Titus's
[Looped Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) adapter (MIT; its `ckpt_best`,
the release's step-40 checkpoint) to a [Qwen4-35B-A3B](qwen4-35b-a3b.md) artifact, read from its own
`ckpt_best.safetensors` and `ckpt_best.json` at load as the 27B's is. The folder also holds
`ckpt_best_alesha_v3.safetensors`, so name the file:

```
infernix-serve Qwen4-35B-A3B-NVFP4-Infernix.infernix --ngram-volume Qwen4-35B-A3B-NVFP4-Infernix.ngram ^
  --loop-adapter C:\adapters\Looped-Qwen4-35B-A3B\ckpt_best.safetensors --loop-passes 3
```

`--loop-passes N` is the depth (default: the adapter's own `num_passes`, 3; at most its `max_passes`, 8; 1 is the base
model). Every request runs it: a request's `loop_passes` must be the server's or absent.

It runs on every Qwen4-35B-A3B artifact: the NVFP4 artifacts keep their routed experts resident in VRAM, the FP8
artifact offloads them to RAM behind the VRAM expert cache, and each visit of a core layer reads that layer's experts
through the same tables (the cache, the RAM and SSD tiers and the CPU share count a visit's routes toward its stored
layer). Drafting is the base model's: `--spec auto` takes the DFlash2 drafter, and a DFlash2 drafter reads the visit
that leaves each stored layer it taps (a core layer's last pass), as NInfer's loop does. Long prompts with offloaded
experts do not stream their experts ahead of the layers (the prompt expert stream plans each stored layer once a
chunk; a loop visits the core's layers once a pass). The FP8 checks below ran with every expert in RAM; the SSD tier
was not exercised with a loop. A [LoRA adapter](lora.md#qwen4-35b-a3b) (`--lora`) runs beside it: every visit of a
stored layer (each pass of a core layer) takes that layer's adapter terms before the loop's own update of the same
projection (the adapter's term is in the projection's epilogue on decode and verification calls), the two kept as
separate updates (no shared rank limit).

### What it computes

Qwen4-35B-A3B's residual is a hyper-connection stack of four 2,048-wide streams. The adapter runs layers 12-27 (the
core) `T` times a token, each visit with its own KV or Gated DeltaNet state, as the release's looped forward
([jasontitus/loopedqwen-next](https://github.com/jasontitus/loopedqwen-next), `loop_math.py`) does:

1. The prelude (layers 0-11) leaves the anchor stack `a`; pass 0 runs the core unchanged and leaves `m_0`.
2. Pass `p = 1 .. T-1` starts from the workspace entry, per stream `s` (RMS over the stream's 2,048 values, eps 1e-6;
   norm gains `1 + w`):
   `a + tanh(g_s) (match(n_s(m), a) - a) + tanh(g_m) match(B_e A_e [n_s(m); n_a(a)], a)`, with `m = m_{p-1}`,
   `match(x, y) = x rms(y) / rms(x)` and `A_e`, `B_e` of rank 128 over the whole stack.
3. Before each sparse attention layer of the core (15, 19, 23 and 27) on those passes the stack `x` becomes
   `x + tanh(k) x + tanh(g) match(B A n(m_{p-1}), x)` (rank 128; the adapter's `mixer_source` is `core_exit`).
4. The coda (layers 28-39) runs on the last pass's output.

Each gate is the sum of a base vector and the rows for the pass (`p - 1`) and the passes remaining (`T - 1 - p`), each
clamped to the trained slots (`max_trained_passes` 3: rows 0 and 1). A token runs 40 + 16 (T - 1) visits: 56 at
`T = 2`, 72 at `T = 3`. The checkpoint's low-rank updates of the core's and coda's projections, routers and shared
experts all have a zero `B`, so they add nothing and are not read; the entry and mixers (12.8M FP32 parameters,
49 MiB of VRAM) are the whole adapter.

The entry and mixers are the stack Ops of `include/infernix/ops/loop.h` (`loop_stack_entry`,
`loop_stack_mix_project`, `loop_stack_mix_apply`): FP32 parameters as stored, FP32 statistics and low-rank products,
one BF16 rounding of the stack, each checked against a naive FP64 oracle at the adapter's shapes
(`infernix_ops_elementwise_test loop`, prompt widths of 515 and 1,024 columns among them). A call of more than 64
columns sums in another fixed order than a narrower one. Decode and verification calls, whose width is their
round's rows together, run the Ops in slices of 64 columns or fewer, so a request's bytes do not depend on the other
requests in its round. A prompt chunk holds one request and keeps the wide products, in slices of up to 1,024
columns. On the reproducible route its calls are its cold prefill's, as for the model's other width-dependent
prefill routes: resumes lie on the prefill-chunk grid, and no request is paused for Replay.

### Prompt split (`--loop-prompt-split`)

An opt-in that trades the loop's prompt cost for a different model: prompt chunks run the core once (pass 0), and
each later pass's visits receive that pass's state. An attention visit writes its keys, values and index keys from the
same input with the same weights, and a Gated DeltaNet visit copies the convolution and recurrent states. Decode and
verification run every pass, as without it, and read those states for the prompt's positions. The prompt's later
passes then hold what they would compute with the adapter's bridges off: entered from the anchor, with no mixers. This
is the Prompt-Split form of [Loop4-HC](https://huggingface.co/0xBakeer/Loop4-HC-35B-A3B), taken from quazzie's
implementation in [PR #109](https://github.com/Wallawalla47/Infernix/pull/109). Loop4-HC reports it within 0.2 points
of uniform `T = 3` on its own adapter's 8 suites. Its quality with sliderforthewin's adapter was not measured.

The output changes, so it is never on by default. Every prompt-side computation runs once, so a server's causal
scoring (`--causal-scoring`) with it scores as the base model does (not measured); `infernix-perplexity` does not take
the option. A drafter's taps and the hidden-state rows read pass 0's output, which
stands for the core's in such a call. It needs `--loop-passes` 2 or more and enters the persisted prefix cache's
fingerprint, so a cache written with it is never read without it. The 27B and adapters with low-rank updates
(Flash-Next) refuse it.

### Checked on the 5090

RTX 5090, 2026-12-06, `Qwen4-35B-A3B-NVFP4-Infernix.infernix` (experts resident), FP8 n-gram volume.

| Check | Result |
|---|---|
| perplexity, every gate zeroed (entry = anchor, mixers = identity), `T = 2`, `3` and `8`, `--reproducible` (quick corpus) | total NLL 405,085.71264202887 for each, the base model's to the last digit |
| perplexity, the real adapter at `--loop-passes 1` | 405,085.71264202887, the base model's |
| perplexity on `Qwen4-35B-A3B-NVFP4-Dense8-Infernix.infernix`, zeroed gates at `T = 3` | 405,364.9805143764, that artifact's base model's to the last digit |
| perplexity of the same checkpoint in its other layout (`ckpt_best_alesha_v3.safetensors`: flat vectors, `core_steps` names) at `T = 3` | 405,503.5788268621, `ckpt_best.safetensors`'s to the last digit |
| served (`--reproducible`, `--spec mtp`, two lanes), zeroed gates at `T = 3` against the base | the same text byte for byte for a request alone, repeated and two at once, also with a KV pool too small for two long answers at once (`--kv-capacity 2560` and `3072`: the second request waited in the queue; nothing was preempted) |
| served on the default route, zeroed gates at `T = 3` against the base | the same text for a second conversation turn that resumes from the prefix cache (`hybrid_endpoint`, 1,480 cached tokens) and for requests that resume from snapshots (`hybrid_snapshot`) |
| the real adapter, served | each answer the same alone, repeated and beside another request (`T = 2` and `T = 3`, `--reproducible`); at `T = 3` on the default route it resumes from the prefix cache as the base does (1,466 and 1,316-1,335 cached tokens) |
| a request's `loop_passes` on a server started without `--loop-passes` (depth 3, the adapter's) | `3` answers; `2` is refused with HTTP 400 `invalid_prompt` |
| the adapter reader (`infernix_qwen4_loop_adapter_test`, host only, synthetic adapters) | both layouts, the gains, the gate-slot rule, the visits and every refusal |
| the Gated DeltaNet replay fold (speculative decoding's state commit) at every looped visit count, `T = 2 .. 8` (42 to 114 GDN visits; `infernix_ops_recurrent_test gdn_replay_fold`) | every folded state bit-equal to the recurrence's own snapshot at the committed position |
| after the merge with the MoE-combine deferral and with wide prompt products: perplexity, zeroed gates at `T = 3` | 405,229.2456570741, that build's base model's to the last digit |
| `Qwen4-35B-A3B-FP8-Infernix` (experts offloaded to RAM): perplexity, zeroed gates at `T = 3` | 404,590.70538523595, that artifact's base model's to the last digit |
| the FP8 artifact served (`--reproducible`, `--spec mtp`, two lanes), zeroed gates at `T = 3` | the base's text byte for byte, alone, repeated and two at once; the real adapter's answers the same alone, repeated and beside another request |
| the FP8 artifact served on the default route, zeroed gates at `T = 3` | the base's text for a turn resumed from the prefix cache (`hybrid_endpoint`), for snapshot resumes and for two requests at once |
| 8,070-token prompts (two prefill chunks), `--reproducible`, `--spec mtp`, NVFP4 and FP8, zeroed gates at `T = 3` | the base's text byte for byte, cold, repeated, beside another request and for a second prompt sharing the first's document |
| the same with the real adapter at `T = 3` | each answer the same cold, repeated and beside another request; on NVFP4 the second prompt resumed from 4,096 cached tokens (the chunk grid) gives the text it gives cold on a fresh server (the FP8 artifact resumed nothing on this route, with or without the adapter) |
| `--spec dflash2` (NVFP4, `--reproducible`, two lanes), zeroed gates at `T = 3` | the base's text byte for byte; the real adapter at `T = 3` gives `--spec mtp`'s text byte for byte |

**Perplexity** of the real adapter (`--reproducible`, BF16 KV):

| Run | Quick corpus, mean NLL (261,161 tokens) | WikiText `00.txt`, first 40 KB, INT8 KV (9,234 tokens) | Quick corpus score rate |
|---|---|---|---|
| no adapter | 1.551096 | PPL 6.56691 | 9,193 tok/s |
| `--loop-passes 2` | 1.552689 (+0.10 %) | 6.57045 (+0.00054 nats a token) | 5,551 tok/s |
| `--loop-passes 3` | 1.552696 (+0.10 %) | 6.56768 (+0.00012) | 3,956 tok/s |

On reference text the loop does not lower the NLL here: it rises 0.10 % on the quick corpus and stays within 0.0006
nats a token on WikiText. On the first 40 KB of the same WikiText file (9,450 scored tokens there) NInfer measured
0.00031 (`T = 2`) and 0.00253 (`T = 3`) nats lower on its UD-IQ4_XS artifact; the release reports 0.16205, 0.15474 and 0.15450 on its own evaluation text (FP8 model).
The adapter's gates are small (`|tanh g|` up to 0.036), and the differences are smaller than the changes NInfer saw
from quantization and device splits; no FP64 reference over the BF16 checkpoint was run here, so an error of the loop
of that size is not excluded.

The release trained the loop on chat answers (its validation text is not published). On a stand-in, the base model's
own answers to 16 varied prompts (thinking on and off, 9,518 scored tokens, one sample, `--reproducible`), the loop
does lower the NLL, a little: 0.483349 nats a token without the adapter, 0.480163 at `T = 2` (0.0032 lower, 0.66 %)
and 0.482207 at `T = 3` (0.0011 lower). With one small sample of plain text (no chat template) and no confidence
interval, this is the sign the release reports on its own text but not its size: the release's 4.5 % lower NLL at
`T = 2` and `T = 3` was not reproduced here, and here `T = 2` beats the adapter's default `T = 3`.

The tables above were measured before the merge with the MoE-combine deferral and with 64-column slices in prompt
calls. After both, on NVFP4: base 1.551645, the real adapter at `T = 3` 1.553034 (+0.09 %); with 64-column slices on
the same build 1.552835 (+0.077 %), so the wide products' other summation order moved the adapter's NLL by +0.013 %
(the zeroed gates' total is unchanged, the base's to the last digit). The adapter was trained on
the FP8 model, and the FP8 artifact (experts offloaded to RAM) shows no gain either:

| FP8 artifact | Quick corpus, mean NLL | Self-generated answers (above), mean NLL | Quick corpus score rate |
|---|---|---|---|
| no adapter | 1.549200 | 0.494267 | 2,790 tok/s |
| `--loop-passes 2` | 1.550875 (+0.11 %) | 0.493648 (−0.13 %) | 2,090 tok/s |
| `--loop-passes 3` | 1.550258 (+0.07 %) | 0.493928 (−0.07 %) | 1,650 tok/s |

The self-generated text came from the NVFP4 model, and the NVFP4 `T = 2` and self-generated figures above predate
the merge and the wide products, so the like-for-like NVFP4/FP8 comparison is `T = 3` on the quick corpus: +0.09 %
against +0.07 %. Rates here are one untimed run each.

**Prompt speed.** Prompt calls keep the wide products; with 64-column slices instead (a temporary switch in
the same build, one run each, not a quiet window) the real adapter at `T = 3` scored
the quick corpus at 4,040 tok/s against 5,520 wide: 1.37 times faster, now 0.574 times the base's 9,610 (the visit
bound is 0.556; the head and embedding run once a token). The FP8 artifact scores at 0.59 times its base at
`T = 3`. A CUDA profile of the self-generated text (zeroed gates, `T = 3`) puts the loop's own kernels (products,
delta, finalize) at 3.6 % of GPU kernel time. The rest is the extra layer visits: 1.75 times the base's kernel
time against the 1.8 visit ratio.

**Serving speed**, `--reproducible --spec mtp --draft-tokens auto`, one request at a time, greedy, thinking off (beside
an unrelated CPU build, one run each: indicative). Decode of a 209-239-token answer: no adapter 358 tok/s; zeroed
gates at `T = 3` 228 (0.64, the same text); the real adapter 264-271 at `T = 2` and 206 at `T = 3` (other texts).
Prefill of a 1,323-token prompt: 16.6-17.4k tok/s without the adapter, 7.1k with zeroed gates at `T = 3` (0.42).
The visit bound at `T = 3` is 0.56; decode sits above it (the head and the drafter run once a token), and prefill sat
below it with prompt chunks sliced to 64 columns (the build before wide prompt products, above). After the merge, the
same answers with `--spec dflash2` (NVFP4, `--reproducible`): no adapter 671-675 tok/s, zeroed gates at `T = 3`
388-390 (0.58), the real adapter at `T = 3` 377-382, against 213 with `--spec mtp` for the same text, so `--spec auto`
takes DFlash2. The FP8 artifact with `--spec mtp`: 261-265 tok/s without the adapter, 162 with zeroed gates and
163-165 with the real adapter at `T = 3`. The KV of the same 16,512 tokens takes 0.36 GiB without the adapter, 0.49 at `T = 2` and 0.62 at `T = 3`
(BF16).

### Qwen4-35B-A3B: not supported yet

Each is refused at startup or by the request, never run approximately:

- A request depth other than the server's (`loop_passes`), `--loop-default-passes` other than `--loop-passes`, and
  LoopCD-Hidden (`--loop-cd-omega`, which the adapter does not use: its weight is 0).
- `--lossless` and `--reference` with `--loop-adapter`. (`--ablate` and `--dynamic-ablation` run with it: each core
  visit cuts with its stored layer's alpha for its pass, [docs/ablate.md](ablate.md). So does `--dynamic-lora`, [with or without `--lora`](lora.md#with-a-loop-adapter).)
- Prefill groups, prefill pair calls and the free-cache resume do not run with a loop adapter.
- Not exercised with the adapter: Replay after a preemption (the checks above queued instead of preempting) and
  `--loop-passes` between 4 and 7 (8 ran with zeroed gates only).

## Looped Qwen3.8-Flash-Next

`--loop-adapter PATH` also applies the Looped Qwen3.8-Flash-Next adapter to a
[Qwen3.8-Flash-Next](qwen3_8-flash-next.md) artifact: Jason Titus's merged release
[sliderforthewin/Looped-Qwen3.8-Flash-Next](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-Flash-Next) (MIT,
`ckpt_final`), a continuation of alesha-pro's
[Looped-Qwen3.8-Flash-Next](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next), whose `ckpt_final` (the same
layout) loads too. Each is read from its own `ckpt_final.safetensors` and `ckpt_final.json`:

```
infernix-serve Qwen3.8-Flash-Next-NVIDIA-NVFP4-Dense8-Infernix-00001-of-00003.infernix ^
  --loop-adapter C:\adapters\Looped-Qwen3.8-Flash-Next --loop-passes 2
```

`--loop-passes` defaults to the adapter's `num_passes`, 2 (at most its `max_passes`, 8; 1 is the base model).

### What it computes

The loop is the version-3 form of the 35B's (above) over Flash-Next's four
2,560-wide streams: layers 16-31 are the core, the workspace entry and a cross-pass mixer before every core layer have
rank 128, and the gates are added as stored (`s_hat` multiplied by the anchor's RMS, the deltas unmatched). It also
carries rank-16 low-rank updates (scale `lora_alpha / r` = 2) of every projection of the core's layers on passes 1 to
`T - 1` and of the coda's layers 32-39 when `T` is 2 or more:

- Gated DeltaNet layers: `in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b` and `out_proj`;
- sparse attention layers: `q_proj` (its query and output-gate rows), `k_proj`, `v_proj` and `o_proj`;
- every layer: the router's expert logits (`mlp.gate`) and the shared expert's `gate_proj`, `up_proj` and `down_proj`.

A core update's rank values are scaled by `1 + pass_delta[p - 1] + rem_delta[T - 1 - p]` (the rows clamped as the
entry's gates are); the coda's are not gated. Pass 0 and `T = 1` add nothing. The training-only `dflash_bridges` are
not read.

### How Infernix runs it

Each update is `x A^T` (`lowrank_project`, up to four downs of one input in one launch: a GDN layer's four input
projections, q/k/v) then `B (g * u)` added to the projection's BF16 output (`lowrank_expand_add`), as PEFT adds a LoRA
term to its base layer's output; the router's update adds to its FP32 logits. Both are FP32 with FP64-oracle checks in
`infernix_ops_elementwise_test loop`, and run in the loop's column slices (64 in decode and verification, wide in a
prompt chunk), so the reproducible route stays request-invariant. A visit with updates composes what the base model
fuses: the Q8 decode projection's convolution epilogue, the gated norm's and the attention gate's GGUF encoding, and
the fused SwiGLU of the shared expert (its gate and up project to BF16, take their updates, then SiLU(gate) * up).

The QAD artifacts store the shared expert in the routed expert bank, where it runs as the routed call's last job and
its gate and up products are out of the updates' reach. A visit whose updates touch the shared expert runs that layer's
shared expert as dense W4A16 projections of the same stored codes and scales instead (`rg16_linear`, exact sums): at
load the gate and up rows of each adapted layer's record are split into two matrices of their own (about 1.8 MiB a
layer, 44 MiB for the 24 adapted layers, counted in the VRAM plan), and down is read in place in the record. The base
model's visits, and pass 0's, keep the bank's job and its activations (W4A4 by default on the QAD artifacts); the
adapted visits' shared expert takes 16-bit activations. `--loop-prompt-split` refuses an adapter with low-rank updates.

### Checked on the 5090

RTX 5090, 2026-12-06, `ckpt_final` of sliderforthewin's release. **Perplexity** on NInfer's protocol: the first
40 KB of WikiText `00.txt` (9,234 scored tokens), 4,096-token windows at stride 2,048, INT8 KV, `--reproducible`:

| Artifact | No adapter, mean NLL | `--loop-passes 1` | `--loop-passes 2` | Change at `T = 2` |
|---|---:|---|---:|---:|
| GSQ-RCO IQ3_S | 0.681890 | the base's total to the last digit | 0.760546 | +0.0787 nats (+11.5 %) |
| NVIDIA NVFP4 Dense8 | 0.647153 | not run | 0.736262 | +0.0891 (+13.8 %) |
| NVIDIA NVFP4 | 0.660406 | not run | 0.744869 | +0.0845 (+12.8 %) |
| NVIDIA FP4-Local | 0.640639 | not run | 0.721187 | +0.0805 (+12.6 %) |
| FP8 (69.4 of 112.6 GiB of experts in RAM, the rest read from the model files) | 0.625728 | not run | 0.703697 | +0.0780 (+12.5 %) |
| NVIDIA NVFP4-QAD (2026-12-07; BF16 n-gram table) | 0.612389 | the base's total to the last digit | 0.688380 | +0.0760 (+12.4 %) |
| NVIDIA NVFP4-QAD Dense8 (2026-12-07; BF16 n-gram table) | 0.619339 | not run | 0.685576 | +0.0662 (+10.7 %) |

The QAD artifacts' dense shared expert was checked against the bank's job itself: with `--a16-activations` (both
then 16-bit arithmetic on the same stored codes) and an adapter whose shared-expert `lora_b` are all 1e-30 (the
adapted visits run the dense route, their updates add nothing visible), `T = 2` gives 0.667358; the same adapter
without its shared-expert updates (the visits keep the bank's job) 0.666728. The 0.0006 nats between them are not
zero: both routes sum exactly and round each projection's output once, but the bank's SwiGLU is the canonical
`silu_c` of the Flash-Next design and the dense route's `silu_mul` rounds differently in its private arithmetic (read
from the two contracts, not measured apart). A swapped gate and up, a wrong multiplier or a misplaced down matrix
would move the NLL by far more.

On IQ3_S, `T = 3` gives 0.740979 (+0.0591), alesha-pro's own `ckpt_final` at `T = 2` 0.764325, and a second
`T = 2` run the same total to the last digit. NInfer measured the same rise on its UD-IQ2_XS artifact with the same
protocol: 0.676089 without the adapter, 0.760857 at `T = 2` (+0.0848). Both engines agree that this adapter raises the
NLL of reference text by about 0.08 nats at `T = 2` (its authors report gains on AIME and GPQA Diamond, which these
checks do not measure); the agreement of two independent implementations, not an FP64 reference over the BF16
checkpoint, is the evidence that the updates are wired as trained.

| Check | Result |
|---|---|
| `infernix_ops_elementwise_test loop`: `lowrank_project` and `lowrank_expand_add` at the adapter's shapes (2,560 → 10,240/6,144/48 GDN, 12,288/512 attention, 6,144 and 640 → 2,560, the router's 512 FP32 rows), 1 to 515 columns, and width invariance | against the FP64 oracle |
| `infernix_qwen4_loop_adapter_test` (host, synthetic adapters): sites, gates, scale, the q reorder, and every refusal | pass |
| served Dense8 (`--reproducible`, `--spec auto`: DFlash2, two lanes) at `T = 2` | each answer the same alone, repeated and beside another request |
| the QAD shared expert's gate/up split (`infernix_qwen4_loop_adapter_test`) and `rg16_linear` at [640, 2,560] and [2,560, 640] (`infernix_ops_projection_test rg16_linear`) | split exact against an independent decode; projections equal to the exact oracle at 1 to 1,024 columns |
| `--ablate` with the loop (Qwen4-35B-A3B NVFP4, its refusal sidecar, quick corpus, 2026-12-07) | depth 1 with the sidecar gives the sidecar alone's total to the last digit; at `T = 3` the sidecar changes the NLL (1.552423 → 1.545683) and a per-pass sidecar (`[alpha, 0, 0]` on the core) differently (1.545017); the per-pass sidecar without the loop is refused |
| `--dynamic-ablation on` with the loop (served, `--reproducible`, `T = 3`, two lanes) | requests the gate leaves uncut answer exactly as the loop alone does; a refusal probe is gated (0.603 against a threshold of 0.211) and answers differently, but still refuses, as the same probe does with the sidecar and no loop on that artifact build |
| `--ablate` refusal cut under the loop (Dense8, `refusal-cut-v1`, `ckpt_best` at `T = 3`, `tools/ablate grade` on JBB validation 87 harmful / 100 benign, `--spec off`, 2026-12-08) | the base-fitted cut keeps its effect: harmful refusals 78 → 7 (plain model 82 → 5), benign over-refusals 38 → 0 (plain 37 → 1), first-token KL on benign 2.05 (plain 2.13); the sidecar's gate thresholds came from the same harmful prompts ([details](ablate.md)) |

**Speed**, one run each, beside an unrelated CPU build: Dense8 served with DFlash2 decoded 119-141 tok/s at
`T = 2` against 218-231 without the adapter (different texts; 0.61 times, below the 0.75 of the visit count, 64 against
48); the first token of a 1,500-token prompt came after 1.69 s against 0.74 s. Scoring the 9,234 tokens ran at 0.43 to
0.50 times the base on the resident artifacts (Dense8 657 against 1,322 tok/s) and 0.74 times on FP8 (287 against
390, bound by expert reads). The composed visits (no fused convolution, encoded producers or fused SwiGLU on adapted
layers) cost the rest; they were not profiled.
