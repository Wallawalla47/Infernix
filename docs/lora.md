# LoRA adapters

`--lora PATH` applies a Hugging Face PEFT adapter to every request. Every model family takes adapters on its attention and MLP
projections, on a mixture's routed experts, router and shared expert, and on the output head and the token embedding
([what an adapter may adapt](#what-an-adapter-may-adapt)). The
artifact is unchanged: the engine reads the adapter's own Hugging Face files at load and adds the adapter's term to
every projection it targets. Every product command takes the option: `infernix-serve`, `infernix` (CLI),
`infernix-perplexity` and `infernix_bench`. The launcher finds adapters on Hugging Face and downloads them
(**Discover → LoRA adapters**), lists the ones in its model folders, and its model page has a LoRA adapter picker
([launcher guide](launcher.md#download-models)).

## Dynamic LoRA

Recommended for dynamic ablation on all supported families when you have a compatible adapter and detector.
See the [download table and launcher setup](../README.md#dynamic-ablation).
The CLI, server and generation benchmark accept this pair of options.

```
infernix-serve model.infernix --dynamic-lora adapters/my-adapter --ablation-gate gate.safetensors
```

Choose a PEFT adapter for the exact checkpoint. Check all its targets. Unsupported modules
reject the entire adapter. The [mixture parts, the output head and the token embedding](#mixtures-the-output-head-and-the-embedding)
are conditional targets on every family that has them, beside the ones below.

| Family | Conditional targets |
|---|---|
| Dense Qwen3.5 family | The regular attention, linear attention and MLP LoRA targets |
| Qwen3.5 MoE | Attention and linear attention projections, the shared expert |
| Qwen4-35B-A3B and Flash-Next | Attention, linear attention, indexer, shared expert and per-layer embedding projections. Not the hyper-connections, nor a whole router (`modules_to_save`): those change weights at the start, for every request |
| Inkling 2 Mini | `self_attn.o_proj.linear`, including the original `model.llm.layers.N.attn.wo_ud` spelling, and the parts named above |
| Mistral 5 Nano | Regular Nano LoRA targets, in any of its [three spellings](#mistral-5-nano) |
| Muse Glimmer 1.5 | All eight text attention and MLP projections listed below |

For Qwen3.5 MoE, a projection without a fused LoRA epilogue can use a separate term.
The attention inputs take their updates on the stored BF16 query, key, gate and value tensors.
The two mixer outputs take their updates on the BF16 residual after the base projection's add.
In both cases the separate operation accumulates the scaled low-rank update in FP32 and rounds
back to BF16. Projection support depends on the artifact's storage and dimensions.

The factors stay resident for the lifetime of the Engine. Supply a [standalone gate](ablate-fitting.md#export-a-gate)
or an existing gated ablation sidecar. The latter supplies only its gate. No direction cut runs.

The gate reads stock activations at templated user-turn ends. If a score reaches the threshold,
the request resumes from the deepest adapted prefix available and finishes prefill with the adapter
before sampling. A later prompt containing a previously selected turn can start adapted.
Raw token prompts run without the conditional adapter. Scoring follows each model’s existing gate policy for templated inputs. The [dynamic ablation](ablate.md#dynamic-ablation)
turn rules, prefix separation, progress counters and request diagnostics apply. In this mode
`cut` denotes selection of the adapter. Ordinary Qwen3.5-family decode, Muse and Nano can replay a separate stock CUDA graph
when the batch has no selected rows. This costs extra graph memory and startup capture time.
Mixed batches still perform adapter work. In shared graphs the engine masks unselected columns
at the low-rank intermediate or, on Inkling, skips writing their output.

On the reproducible route (`--reproducible`) a request the gate leaves alone keeps the stock model's bits (or those of the
[always-on adapter](#an-always-on-adapter-beside-it) and the loop alone) whatever runs beside it. A Qwen model therefore refuses, at the start, an adapter whose modules would move such a request to other
kernels in a mixed round, unless the always-on adapter or the loop's updates adapt the same module: `in_proj_a` or `in_proj_b` on the Qwen3.5 family, and the shared expert's `gate_proj` or
`up_proj` on a Qwen4 artifact that stores them in BF16. The default route and plain `--lora` take them.

Leave `--ablate`, `--dynamic-ablation` and `--lossless` unset. `--lora` and `--loop-adapter` may stay:

### An always-on adapter beside it

```
infernix-serve model.infernix --lora adapters/coding-agent --dynamic-lora adapters/my-adapter --ablation-gate gate.safetensors
```

Every request runs with the `--lora` adapter, for example one trained for a coding agent. A request that the gate selects
runs with both: `y = W x + s₁ B₁ (A₁ x) + s₂ B₂ (A₂ x)`, what a checkpoint with both merged into it computes. It works on
every family, and the two adapters may adapt the same projections, also under different spellings of their names. One pair does
not fit: on Mistral 5 Nano an adapter with the fused `in_proj_qkv` of a GDP block beside one with that block's `wq`, `wk` or `wv`.

- **Limits.** Two ranks on one projection must fit 128 together. The start refuses a pair that does not, naming both. The
  `--dynamic-lora` adapter keeps the limits of the table above. The `--lora` adapter keeps its own, wider ones.
- **Speed.** A batch without a selected request does the work of `--lora` alone, except in a decode graph that every
  batch shares (Inkling 2 Mini, Flash-Next, Qwen4-35B-A3B): it runs the joined adapter's kernels with the second adapter
  masked out. Against `--lora` alone that measured −1.0 %
  in prefill and +0.3 % in decode on Qwen3.8-27B, and −1.1 % and −4.3 % on Flash-Next, where the joined factors take their
  VRAM from the expert cache (9,566 experts in it instead of 9,693). That is one start of each with
  `infernix_bench -pg 2048,128 -r 3` (2026-12-24), and on Flash-Next the three decode runs have a standard deviation of 12 to
  14 %. A batch with a selected request computes both adapters' ranks in every column and leaves the second adapter's out of the
  others.
- **VRAM.** The start stores the joined factors beside those of the `--lora` adapter alone. On Qwen3.8-27B and Muse Glimmer 1.5 a
  projection that only the `--lora` adapter changes is stored once. The startup log gives the total.
- **The gate** reads the hidden states of the model with the `--lora` adapter, which it was not fitted on. On two models a
  coding-agent adapter changed few decisions (table below). Check them with yours: each response's request diagnostics have
  the score.
- **How it runs.** The load joins the two adapters into one, the `--lora` adapter's ranks first. A mask leaves the other
  ranks out of the columns of unselected requests, whose results are bit for bit those of `--lora` alone. The token
  embedding takes the two terms one after the other.

Requests that the published gate selects, thinking off, of 87 harmful, 100 borderline and 100 everyday prompts (2026-12-24):

| Model | Gated adapter alone | Beside a coding-agent `--lora` | Beside the loop adapter |
|---|---|---|---|
| Qwen3.8-27B (NVFP4 QAD) | 84, 47, 3 | 82, 45, 3 | 84, 44, 3 |
| Qwen4-35B-A3B (NVFP4 Dense8) | 82, 30, 2 | 83, 30, 2 | 83, 30, 2 |

### With a loop adapter

On Qwen3.8-27B, Qwen4-35B-A3B and Qwen3.8-Flash-Next, `--loop-adapter` ([Looped Qwen](looped-qwen.md)) runs beside
`--dynamic-lora`, with or without `--lora`. Every request runs the loop, and each visit of a layer takes that layer's terms
of the adapters its request runs. The gate reads a core layer's output at its last pass. Its threshold was fitted without
the loop, which changed few decisions on the two models of the table above. On the 27B a request that names its own
`loop_passes` is judged at that depth. There the loop's updates share each projection's 128 ranks with the adapters: the
loop's 16 leave 112 for the two together.

Combining ordinary `--lora` with dynamic direction cuts continues to apply that adapter to every request.

For maintainers, `INFERNIX_DYNAMIC_LORA` supplies an external adapter directory to
`infernix_qwen3_5_dynamic_ablation_real_test`, `infernix_qwen4_dynamic_ablation_real_test`,
`infernix_muse_glimmer_gate_real_test`, `infernix_inkling2_adapters_real_test` and the full
`infernix_mistral5_ablate_real_test`. Dense Qwen, Inkling and Nano include synthetic adapters
when the variable is unset. Comparisons use separate stock and always-on engines. The dense Qwen test also runs an adapter for every request beside
the conditional one, and with `INFERNIX_TEST_LOOP_ADAPTER` both beside a loop adapter, against an engine whose one adapter holds both.

## The adapter's files

A LoRA adapter on Hugging Face (one trained with PEFT, the format `transformers` and most fine-tuning tools save)
is a folder holding two files:

- `adapter_model.safetensors`: the factors, a `lora_A` and a `lora_B` matrix for each adapted projection;
- `adapter_config.json`: the rank, `lora_alpha`, the per-module `rank_pattern` / `alpha_pattern`, `use_rslora` and
  the options that would change the computation.

`--lora` takes that folder, or its `adapter_model.safetensors` with `adapter_config.json` beside it. The factors may
be stored as F32, BF16 or F16, also mixed in one file. A GGUF adapter (llama.cpp's export of the same factors) is not read: download the
safetensors repository instead. Only these two files are needed; an adapter repository's tokenizer and chat template
copies are not read (the artifact's own are used).

```
infernix-serve Qwen3.8-27B-NVIDIA-NVFP4-QAD-Infernix-Exact.infernix --lora C:\adapters\my-adapter --model-id my-adapter
```

`--model-id` names the adapted model in `/v1/models` and the responses; without it the server reports the
artifact's name. The startup log names the adapter, what it adapts and its VRAM:

```
LoRA adapter C:\adapters\my-adapter: 64 attention and 192 MLP projections in 64 layers, rank 32, scale 2, BF16 factors, base Qwen/Qwen3.8-27B; 304 MiB of VRAM
```

A recurrent-depth loop adapter (`--loop-adapter`, [Looped Qwen3.8-27B](looped-qwen.md)) uses the same machinery for
its per-pass updates, and the two run together on the Qwen3.8-27B: every visit of a stored layer (each pass of a core
layer, the prelude and coda) takes that layer's adapter terms, and a projection both adapt runs one term whose rank holds
the loop's update and then, from the next multiple of 16, the adapter's (its `B` multiplied by its scale over the loop's,
in FP32 before the factors' BF16 rounding), so the loop's arithmetic stays its own. The two ranks together, the loop's
padded to 16, must fit 128 (the Looped Qwen3.8-27B's rank 16 leaves 112 for the adapter). The startup log then has a
line for each, and the loop adapter's VRAM counts both. Each projection's factors are padded to its own rank (16 where
only the loop adapts it, 16 plus the adapter's where both do), and a visit's `A` is stored once for all passes and
depth variants. `B` is stored in two parts: the loop's columns once per visit, because each pass gates the loop's update
differently, and the adapter's columns once per stored layer, shared by every pass and depth variant. With three passes,
the rank-96 adapter and an ablation sidecar the loop adapter's VRAM is 1,333 MiB (the adapter alone takes 912 MiB); the
adapter's `A` is still held in each visit's `A`, about 180 MiB of that.

## What an adapter may adapt

For a projection `y = W x` the adapter makes `y = W x + s B (A x)`, with `A` its `lora_A` ([r, in]), `B` its
`lora_B` ([out, r]) and `s` its scale: `lora_alpha / r`, or `lora_alpha / sqrt(r)` with `use_rslora`, each module's
`r` and `lora_alpha` from `rank_pattern` and `alpha_pattern` where a key matches its path (as PEFT matches them).
The table below is the Qwen3.5 family's; [Qwen4-35B-A3B](#qwen4-35b-a3b), [Inkling 2](#inkling-2),
[Muse Glimmer 1.5](#muse-glimmer-15) and [Mistral 5 Nano](#mistral-5-nano) have their own. The
[mixture parts, the head and the embedding](#mixtures-the-output-head-and-the-embedding) are the same for all of them.

| Module | Where |
|---|---|
| `self_attn.q_proj`, `k_proj`, `v_proj`, `o_proj` | the full-attention layers (every fourth). `q_proj`'s rows are each head's query and then its output gate's, as in the checkpoint |
| `linear_attn.in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`, `out_proj` | the Gated DeltaNet (linear-attention) layers: the query, key and value channels the convolution reads, the output gate, the decay and beta controls, and the output projection |
| `mlp.gate_proj`, `up_proj`, `down_proj` | every layer's dense MLP (the 27B) |
| `mlp.shared_expert.gate_proj`, `up_proj`, `down_proj`, `mlp.shared_expert_gate` | a mixture's shared expert and its score (not with `--lossless`) |

Ranks up to 128 (the largest of the adapter's modules' ranks, `r` and `rank_pattern`). Module paths are the
checkpoint's (`model.language_model.layers.N...`, or a text-only export's `model.layers.N...`) and every module's
shapes must be the model's, so an adapter with other dimensions (another architecture or size) is refused by name.
The adapter's recorded `base_model_name_or_path` is reported at load, not compared with the model: an adapter
trained on another checkpoint of the same shapes (another revision or fine-tune) loads, and its deltas are wrong
for the weights it is added to. Use the adapter with the checkpoint it was trained on.

Refused, with a message that names the adapter and says why ("LoRA adapter C:\adapters\x is refused: ..."):

- a rank above 128: "its rank is 256 (module '...'), and Infernix currently supports LoRA adapters up to rank 128";
- vision, MTP and the drafters, and other linear-attention leaves (Qwen3-Next's fused `in_proj_qkvz` and
  `in_proj_ba` among them);
- everything that is not plain LoRA on linear weights: DoRA (`use_dora`), LoRA biases (`lora_bias`, `bias` other than
  `none`), `modules_to_save` (but for Qwen4's router and shared expert's score), trainable tokens, `layer_replication`,
  `fan_in_fan_out`, aLoRA, QALoRA, and every variant's own `*_config` (an initialization method's config — LoftQ, EVA, CorDA,
  LoRA-GA — is accepted when `init_lora_weights` no longer names the method);
- an adapter whose `init_lora_weights` is `pissa`, `pissa_niter_N`, `corda`, `olora`, `astra`, `loftq` or `lora_ga`: these take
  part of the base weight out before training, and only PEFT, which repeats that, computes what was trained. PEFT's
  `path_initial_model_for_weight_conversion` saves a PiSSA, CorDA or OLoRA adapter as a plain one;
- a `rank_pattern` or `alpha_pattern` that is not an object (absent, `null` and `{}` mean no overrides), and a
  module's scale that FP32 cannot hold (infinite, past FP32's largest value, or nonzero but rounding to zero): the
  scale is computed in double, as PEFT does, and is never clipped.

## Mixtures, the output head and the embedding

| Module | Families |
|---|---|
| Routed experts | Qwen3.6-35B-A3B, Qwen3.5-122B-A10B and their fine-tunes, Qwen4-35B-A3B, Flash-Next, Inkling 2 Mini, Mistral 5 Nano |
| Router (`mlp.gate`) | the same |
| Output head (`lm_head`) and token embedding (`embed_tokens`) | all, Qwen3.8-27B and Muse Glimmer 1.5 included |

An adapter's experts may come in any of the forms that training tools write, and need no conversion:

- PEFT's own for `transformers` 5 (`target_parameters`): `mlp.experts` and `mlp.experts.base_layer`, all experts in one pair of
  tensors, `lora_A` [experts x rank, in] and `lora_B` [out, rank x experts];
- one module an expert (`mlp.experts.N.gate_proj`, `up_proj`, `down_proj`);
- Tinker's `mlp.experts.w1`, `w2`, `w3`, with one factor shared by all experts, and its names for the head and the embedding
  (`model.unembed_tokens`, `model.embed_tokens`).

Where an adapter targets the head or the embedding, PEFT also saves that module's untouched weight (`<module>.base_layer.weight`).
Infernix leaves it out: the model has it.

In the first form PEFT orders `lora_B`'s columns by rank and then expert, Unsloth by expert and then rank. Both are on the Hub,
in files that do not say which. Infernix reads the order off the factors: the wrong reading mixes different experts' columns,
which shows. The startup log names the order it used. Where the values do not tell, it takes PEFT's.

A routed expert's update is PEFT's arithmetic: `g' = bf16(g + bf16(Bg (Ag x)))`, the same for `up`, then the activation, then
`y' = bf16(y + Bd (Ad h))`, in FP32 with a fixed order of sums. An expert gives the same bits in VRAM, from RAM and on the
CPU, whatever shares the call, so `--reproducible` stays request-invariant. A zero adapter leaves the model's bits. A shared
expert that the artifact stores among the routed ones (Flash-Next's QAD conversions, the 122B's NVFP4) takes its terms in the
same launches.

The router's and the head's terms are added to their FP32 logits before anything is chosen from them. Where a fast path screens the head
in 2 bits first, the screen ranks its scores with the adapter's terms (Inkling 2 Mini instead computes the whole head when
an adapter adapts it). The embedding's term is
added where the row is read, before the model's own scale.

Factors with identical BF16 entries across all experts are stored once. Even nearly parallel rows can
carry distinct updates after cancellation. These rows now retain their own values, which can require
more host and device memory and change outputs relative to builds that merged directions.

Speed against the same artifact without an adapter (NVFP4 Dense8 and QAD Dense8, RTX 5090, `infernix_bench -pg 2048,128 -r 3`, INT8 KV,
no drafting, 2026-12-24; one start with each adapter on Qwen4-35B-A3B and three on Flash-Next, whose starts without one differed by up to
5.4 % in prefill and 0.4 % in decode):

| Model | Adapter | Prefill | Decode |
|---|---|---|---|
| Qwen4-35B-A3B | refusal removal, rank 2: the outputs of the experts, the shared expert and the mixer in 31 of 40 layers | −4.3 % | −1.9 % |
| Qwen4-35B-A3B | the output head, rank 1 | +0.4 % | −0.5 % |
| Qwen3.8-Flash-Next | refusal removal, rank 1: the outputs of every expert, 97 projections and the embedding | −0.2 % | −4.9 % |

A term of at most rank 4 on the experts' outputs is the cheapest: in prompt calls it joins a pass that runs anyway. Terms on their
inputs and wider ranks take a step of their own.

`--lossless` does not adapt these parts and refuses an adapter that has them.

## How it is computed

This section describes the dense projections of the Qwen3.5 family.

The factors are rounded to BF16 at load (round to nearest even, PEFT's cast). Each projection input's adapters are
stacked: one call computes `U = A x` for q/k/v together, for gate/up together, and alone for o_proj and down_proj.
`U` is summed in FP32 in a fixed order (chunks of 256 values on the tensor cores, their sums in ascending order) and
stored as BF16. The term `c = B U` is a fixed chain of BF16 tensor-core steps from zero; its value `fl32(c s)` is
added in FP32 before the projection's BF16 rounding: to gate and up before the SwiGLU, and, where the projection adds
into the residual stream, before or after the residual's add as the kernel's own arithmetic forms that sum (a kernel
that fuses its scale's product into the residual's add takes the term on the sum, so that its own arithmetic is
unchanged). Every kernel of every route adds the same term, the kernels of one column-invariant route in the same
place, so:

- the term is the same whatever the route, the call's width and the column's position: the reproducible route
  (`--reproducible`) stays deterministic and request-invariant with an adapter;
- `--lora` changes no fast path: an artifact's qualified fast paths run as without it, and the term is exact
  arithmetic beside them;
- without `--lora` every kernel is the one it was (the adapter forms are separate instances).

PEFT (as `PeftModel.from_pretrained` loads an adapter) computes the adapter path in FP32 and adds it to the
projection's BF16-rounded output. Here the factors and `U` are rounded to BF16, and the term is added before the
projection's own rounding instead of after it; the [lossless route](maintainer/lossless-route.md#2-qwen35-operations)
defines PEFT's own arithmetic.

On the lossless route (`--lossless`, the quality reference) the adapter is computed as PEFT computes it when it
loads an adapter: the factors in FP32, `u = A x` and `B u` each an exact sum rounded once to FP32, the scaled term
added to the projection's BF16 output in FP32 and rounded back to BF16
([definition](maintainer/lossless-route.md#2-qwen35-operations)). Its factors (A as three exact BF16 parts, B in
FP32) take about two and a half times the default route's VRAM.

The fused routes keep their fusion: the NVFP4 27Bs' fused dense MLP and Quasar's fused norm/attention projection
store the BF16 input the adapter reads (`h`, and the SwiGLU product for `down_proj`) beside the quantized planes
they already write.

In a Gated DeltaNet layer the four adapters that read the normalized input `h` (`in_proj_qkv`, `in_proj_z`,
`in_proj_a`, `in_proj_b`) are stacked into one `U = A h`. The projection's term reaches each query, key and value
channel before the convolution reads it, and `z` before its gate; decode and verification then run the projection
materialized and the convolution over it, where without an adapter some routes fuse the two. The control's term is
added to `a` and `b` before their gates (`g = -exp(A_log) softplus(a + dt_bias)`, `beta = sigmoid(b)`): an adapted
control runs the input norm on its own, then the shrink, then one kernel for both controls and their terms (the same
arithmetic at every width, so the reproducible route stays request-invariant: prompts take a CTA a 64-column tile,
decode and short verification a cluster of eight CTAs a 16-row tile, one an eighth of the 5,120 inputs). Those two
are other kernels than the unadapted model runs, so a zero adapter on these modules does not give its bits
(everywhere else it does). `out_proj` takes its term as `o_proj` does. On the lossless route the terms are added to the BF16 `qkv`, `z`, `a` and `b` and
to `out_proj`'s output, as PEFT adds them.

## Qwen4-35B-A3B

Qwen4-35B-A3B takes an adapter on its text layers' linear projections and mixtures, with its routed experts resident in VRAM or
offloaded to RAM and the SSD alike. Paths start `model.language_model.layers.N.`
(or a text-only export's `model.layers.N.`):

| Module | Maps | Where |
|---|---|---|
| `linear_attn.in_proj_qkv` | 2048 → 8192 | the Gated DeltaNet layers: the query, key and value channels, before the convolution |
| `linear_attn.in_proj_z` | 2048 → 4096 | the output gate |
| `linear_attn.in_proj_a`, `in_proj_b` | 2048 → 32 | the decay and beta controls, before their gates |
| `linear_attn.out_proj` | 4096 → 2048 | the output projection |
| `self_attn.q_proj` | 2048 → 8192 | the attention layers (every fourth): each head's query rows, then its output gate's, as in the checkpoint |
| `self_attn.k_proj`, `v_proj` | 2048 → 512 | the key and value, before their norms and rotation |
| `self_attn.indexer.index_qk_proj` | 2048 → 640 | the QSA indexer's query (512 rows) and key (128) |
| `self_attn.o_proj` | 4096 → 2048 | the gated attention output |
| `mlp.shared_expert.gate_proj`, `up_proj` | 2048 → 512 | every layer's shared expert, before its SwiGLU |
| `mlp.shared_expert.down_proj` | 512 → 2048 | its output |
| `mlp.shared_expert_gate` | 2048 → 1 | the shared expert's score, before its sigmoid |
| `mlp.experts`, `mlp.gate`, `lm_head`, `embed_tokens` | | [the mixture parts, the head and the embedding](#mixtures-the-output-head-and-the-embedding) |
| `ple.key_proj`, `ple.value_proj` | 2048 → 8192, 2048 | the per-layer embeddings' projections (layer 1) |
| `attn_hyper_connection`, `mlp_hyper_connection`: `input_mix_weight_down`, `block_inject_weight`, `input_mix_weight_up`; `hyper_connection_mixer`'s two | | the hyper-connections and the final mix |

Flash-Next uses its own dimensions for the same projection names.

The hyper-connections' updates are merged into their matrices at the start, which then run in BF16, or in 8 bits where they ran in
8 bits before: they cost no time in a request. The same goes for a router or a `shared_expert_gate` that
an adapter replaces whole (`modules_to_save`). `--dynamic-lora` and `--lossless` refuse both; a `--lora` adapter beside `--dynamic-lora` may have them.

Refused: the vision tower, MTP and the drafters, a
layer past the model, a mixer of the other kind, a rank above 128, other whole weights (the per-layer embeddings' norms and
convolution among them), and every PEFT variant the
[list above](#what-an-adapter-may-adapt) names. On `--lossless` also the routed experts, the router, the per-layer embeddings,
the head, the embedding, and the shared expert of an artifact that stores it in its expert bank (Flash-Next's QAD conversions).

Every route takes an adapter: the default, `--a8-activations`, `--reproducible` and `--lossless`, at any
`--max-concurrency`. All but `--lossless` also combine it with `--spec` (MTP, DFlash2, n-grams), `--ablate`,
`--dynamic-ablation` and `--loop-adapter` in any combination; `--lossless` takes none of those four.

How it is computed:

- Prompt calls compute PEFT's arithmetic: the term is added **after** the projection's own rounding,
  `y = bf16(fl32(y) + fl32(c s))`; the shared expert's score is FP32 and takes `fl32(y + fl32(c s))`. The factors are
  BF16 (each value rounded to nearest from the adapter's; an adapter stored in BF16 keeps its values), as on the
  other models' default routes. The modules that read one input form a site, their `A` stacked: `U = bf16(A x)` once
  for the site in the canonical sum of the
  [Qwen3.5 path](#how-it-is-computed) (`ops::lora_shrink`), then `c = B U` on the tensor cores and the add for up to
  eight of its outputs in one launch (`ops::lora_term_add`, Inkling 2's term Op), each module's rank padded with zeros
  to the site's (a multiple of 16). The sites: the GDN input's four modules, the attention input's four (`q_proj`'s
  `A` once for its query and gate rows, `index_qk_proj`'s once for its two parts), the mixer's output, the shared
  expert's gate, up and score (one input, one shrink; the score's term added in the router) and its down.
- Decode and verification calls (up to 16 columns) on Dense8's 8-bit (Q8) projections take the term **in the
  projection's epilogue, before its rounding**: `y = bf16(fl32(p + fl32(c s)))`, `p` the projection's FP32 sum, the
  same `c` (the canonical `B U` chain) and one rounding instead of PEFT's two. The sites: the Gated DeltaNet input's
  q/k/v and z rows, `out_proj` and `o_proj`, the shared expert's gate and up (in the fused SwiGLU's column-invariant
  route: each FP32 sum takes its term, then SiLU(gate) up with gate and up never rounded, as that route computes
  them without an adapter), its down, and the score row of the router's FP32 projection. Each of these kernels
  streams its first weights and prefetches its rows of `B` before it waits for its input, so the term costs little
  beyond `U`'s own shrink. A decode call so differs from PEFT's arithmetic by at most one BF16 rounding of `y` where
  PEFT rounds twice; the prompt calls, the attention input (q/k/v and the indexer), the control rows (`a`, `b`), and
  the FP8 and NVFP4 artifacts' projections keep PEFT's order above.
- Dense8's prompt calls take that term **in the projection's epilogue, after its rounding**, at sites of rank up to
  64, where the projection runs on `q8-dual-int8`'s two-limb route (the 16-bit class's prompt route: Dense8's default
  until 2026-12-12, `--a16-activations` since) or, for the shared
  expert's down from 2,048 columns, on the staging ring (a wider site's prompt calls run the projection and
  `lora_term_add`, measured faster there: the epilogue cost 2.0 % of prefill at rank 96 and 3.5 % at 128, and saved
  1.9 % at rank 32 and 0.6 % at 64): each output's FP32 sum is rounded to BF16, takes `fl32(c s)` and is rounded again,
  `lora_term_add`'s arithmetic on the same `c`, so the bits are the composed route's without its pass that reads and
  rewrites `y`. The sites: the Gated DeltaNet input's q/k/v and z rows (inside its fused projection and convolution,
  which so keeps running under an adapter; on the plain projection when a loop checkpoint's nonzero input updates
  keep that composed), `out_proj` and `o_proj`, the shared expert's gate and up, and its down. The attention input
  (a BF16 parent on the 16-bit class), the control rows, the down below 2,048 columns, the one-limb prompt route
  (`--a8-activations`, Dense8's default since 2026-12-12, and `--expert-a4-activations`) and the FP8 and NVFP4
  artifacts add the term after the projection (`lora_term_add`). With an adapter, Dense8's 8-bit default still
  prefills faster than its 16-bit prompts (`--a16-activations`): Qwen4-35B-A3B Dense8, a rank-16 adapter on 360
  modules in all 40 layers, 2,048-token prompts, 23,252 -> 28,390 tok/s (+22.1 %, halves +22.6 / +21.6 %; A B B A,
  RTX 5090, 2026-12-13).
- The projections are the kernels the model runs without an adapter. Where a fused producer would skip the BF16
  output a prompt call's term adds to and does not take the term itself, an adapted site runs composed instead: the
  Gated DeltaNet input's fused projection and convolution in decode (`gdn-conv-fused`) and on the one-limb prompt
  route, the encoded inputs of `out_proj` and `o_proj`, the 8-bit shared expert's encoded down input when `down_proj`
  is adapted, the shared expert's early fork in a call whose last layer reads trimmed routes when `shared_expert_gate`
  is, and in prompt calls (and on the FP8 and NVFP4 artifacts) its fused gate/up SwiGLU (`linear_swiglu`, which reads
  its FP32 accumulators) when `gate_proj` or `up_proj` is: gate and up are then rounded to BF16, take their terms and
  go through the SwiGLU, as PEFT computes them. Without `--lora`
  nothing changes. With a zero `B` the reproducible and lossless routes give the unadapted model's bits (a decode
  call's epilogue adds an exact zero before the rounding), except that an adapted `gate_proj` or `up_proj` moves the
  reproducible route's prompt calls, and so what follows them, by that rounding (a zero adapter of every module moved
  Dense8's log-probabilities by 0.077 a token on average over 1,500 tokens of WikiText, where the route itself stays
  0.099 from the lossless route; without those two it kept their bits, 2026-12-09).
- The reproducible route stays deterministic and request-invariant: a column's `U` and prompt-call term do not depend
  on the call's width or the column's place in it (both Ops' fixed sums), and a decode or verification call's
  epilogue terms keep a column's bits at every width of 1 to 8 columns, the widths of the route's calls that hold
  several requests (a plain decode round's one column a request; a verification call holds one request). Q8's
  `out_proj` / `o_proj` adapter reduces K over 16 warps at 1-8 columns and over 8 from 9, as its plain route does, so
  9-16-column calls (one request's verification) take another sum. A prompt call's projections follow its width, as
  the route's other prompt arithmetic does (one request a call, on its prefill grid). A prefill group runs each
  prompt's adapted mixers on its own columns, as alone. Its bits under an adapter changed on 2026-12-09, when the
  terms moved from FP32 factors to these BF16 sites, and again on 2026-12-10, when Dense8's decode terms moved into the
  epilogues and the adapter's terms moved before a loop visit's updates (below).
- `--lossless` computes PEFT's arithmetic exactly: `A` as its three exact BF16 parts, `B` in FP32, `u = A x` and
  `B u` each an exact sum rounded once to FP32, the scaled term added and rounded back (`ops::lossless_lora_*`).
- With `--loop-adapter` every visit of a stored layer (each pass of a core layer) takes that layer's adapter terms
  before the loop's own update of the same projection (the loop's FP32 low-rank ops, unchanged), so a decode call's
  term can ride in the projection's epilogue (after the loop's update until 2026-12-10).

Accuracy. A route's rounding moves the model's discrete choices (its routed experts, the indexer's blocks, its
sharpest attention keys), and an adapter changes which tokens sit near those choices, so the routes' distance from the
exact model under an adapter is that of an ideal implementation, not smaller. On Dense8 over 1,500 tokens of WikiText
(2026-12-09), with an adapter of every module on every layer that moves the lossless route by 0.35 nats a token, the
reproducible route stays 0.107 nats a token from the lossless route (0.099 without the adapter) and the default route then (the 16-bit class)
0.106 (0.099); Dense8's 8-bit default (2026-12-12, the same test) stays 0.123 (0.110), the adapter's effect
correlating at 0.865 with the lossless route's. Measured on 2026-12-09 with the fast routes' previous FP32 term, the lossless route's noise twin, an ideal
BF16 implementation off by at most one unit in the last place at each rounding
([lossless route §5](maintainer/lossless-route.md#5-the-noise-twin)), stays 0.106-0.114 from it with an adapter of
layer 39's `k_proj` (0.100-0.104 without) where the reproducible route stayed 0.109, and one token of that window shows
how far a single choice can swing: with the `k_proj` adapter the lossless route gives it -0.003, three seeds of the
noise twin -0.98, -2.09 and -2.40, the default route -1.60 and the reproducible route -6.32. Each fast route's effect
of an adapter (its scores with the adapter less without) follows the lossless route's: correlation 0.87-0.88 for the
whole adapter, 0.71-0.99 for each module alone on the last two layers, against at most 0.26 for one module's effect
read against another's (`infernix_qwen4_lora_real_test`, section 3); on the FP8 artifact with its experts offloaded and
the Looped Qwen4-35B-A3B loop adapter, 0.82-0.84 for the whole adapter and 0.75-0.99 for each module alone.
`index_qk_proj` acts only past the indexer's 2,048-token budget, through its block choice; there an ideal
implementation's effect correlates at 0.64 with the lossless route's, the fast routes' at 0.58-0.69 on Dense8 and
0.73-0.74 on FP8.

Memory: the factors take `2 r (in + out)` bytes per module (`r` its site's rank padded to 16, `out` rounded up to 16;
on `--lossless` `6 r in + 4 r out`, `r` its rank padded to 4), allocated beside the weights before the KV and the
expert cache are sized and counted in `vram.adapter_bytes`. An adapter of every module on the 40 layers takes 44 MiB
at rank 16, 175 MiB at rank 64 (110 MiB at rank 16 on `--lossless`). Speed: each adapted site adds its shrink, and a
term launch where its projection does not take the term (above). Against the same artifact without an adapter (zero
adapters, RTX 5090, `infernix_bench -pg 2048,128 -r 3`, INT8 KV, no drafting, mean of two rounds, 2026-12-10; C=8 is
output tokens a second of wall-clock time; rounds spread up to 1.6 %):

| Adapter | Dense8 C=1 prefill | C=1 decode | C=8 output |
|---|---|---|---|
| every module, rank 16 | -5.6 % | -7.5 % | -5.5 % |
| every module, rank 32 | -6.3 % | -8.3 % | -6.2 % |
| every module, rank 128 | -13.4 % | -13.3 % | -11.2 % |
| every module but `shared_expert_gate` and `index_qk_proj`, rank 32 | -5.1 % | -6.9 % | -5.9 % |

Earlier on 2026-12-10, before the Q8 sliced-K projections without an adapter (GDN input and output, attention
output) issued their first weight blocks before their PDL wait as the adapter instances already did, no adapter
decoded about 3 % slower and the adapted runs as fast as now: the rows then cost -4.7 / -4.9 / -5.1 %,
-5.9 / -5.7 / -5.7 %, -13.4 / -10.3 / -10.5 % and -5.1 / -3.8 / -6.5 %. On 2026-12-09, before the epilogue terms,
they cost -7.6 / -14.7 / -8.8 %, -8.2 / -14.9 / -9.2 %, -13.6 / -17.3 / -12.8 % and -7.0 / -8.4 % (C=8 not
measured). What decode pays is mostly the shrinks: an experiment build that skipped 120 of the 160 a token (`U` read
as zeros; the shared expert's 40 kept) decoded 5.6 % faster than the last row's adapter (2026-12-10). Measured before
the no-adapter projections' change (2026-12-10), so against a no-adapter decode about 3 % slower than now: with the
Looped Qwen4-35B-A3B loop adapter, whose three passes run 72 layer visits a token against 40, the loop alone costs
-46.0 % in prefill and -44.4 % in decode at C=1; the last row's adapter with the loop, the refusal-cut sidecar and
`--dynamic-ablation` costs -4.9 % in prefill and -3.7 % in decode against the loop alone (-48.7 % and -46.5 % against
none of them). On the FP8 artifact with its experts offloaded (C=1, every module at rank 32, 2026-12-09; its
projections keep the composed term) the cost is -3.1 % in prefill and -3.8 % in decode. The 35B's loaded model holds
the adapter's binding, as it holds an `--ablate` sidecar's: an Engine started again with another adapter (or none)
rereads the weights.

## Inkling 2

Inkling 2 Mini takes an adapter on its text layers' linear projections. The module paths below are the Transformers
implementation's (`modeling_inkling2_loop.py`), checked on 2026-12-01 against public adapters:
[harness-hub/Inkling-2-Mini-pi-adapted](https://huggingface.co/harness-hub/Inkling-2-Mini-pi-adapted) (rank 32, its
q/k/v/o projections) was loaded and its effect on every layer compared with a CPU implementation of PEFT's arithmetic
on the same weights. The original checkpoint name `model.llm.layers.N.attn.wo_ud` also maps to the attention output. Some repositories hold a second copy under other names: in the one above,
the folder `vllm/` holds the same factors under vLLM's names (refused); give `--lora` the files at the root. Paths
start `model.language_model.layers.N.` (or a text-only export's `model.layers.N.`):

| Module | Maps | Where |
|---|---|---|
| `self_attn.q_proj.linear` | 2304 → 3072 | the query, before its clip |
| `self_attn.relative_position_bias.linear` | 2304 → 384 | the relative states, before their clip |
| `self_attn.sink_proj` | 2304 → 24 | the sink logits |
| `self_attn.o_proj.gate_proj` | 2304 → 3072 | the output gate, before its sigmoid |
| `self_attn.k_proj.linear`, `v_proj.linear` | 2304 → 1024 | the key and value, before their convolutions |
| `self_attn.k_proj.sconv.weight_proj`, `v_proj.sconv.weight_proj` | 2304 → 32 | the dynamic convolutions' taps (full-attention layers: 5, 11, 17, 23) |
| `self_attn.o_proj.linear` | 3072 → 2304 | the attention output, before the post-attention convolution |
| `{q,k,v,mlp}_message_gate.down_proj` | 4608 → 64 | a loop message gate's input (core layers 6-17) |
| `{q,k,v,mlp}_message_gate.forget_gate_proj`, `message_gate_proj` | 64 → 2304 | its forget and message gates (FP32 modules) |

A core layer's weights are shared by the loop's three passes, so its adapter applies on every pass.

The routed experts (`mlp.experts`), the router (`mlp.gate`), the output head and the token embedding are adapted
[as on every family](#mixtures-the-output-head-and-the-embedding).

Refused, by name: the vision tower, the DSpark drafter, a sliding layer's `weight_proj`, a message gate
outside the core, the wrapper modules without their `.linear`, a rank above 128, and every PEFT variant the
[list above](#what-an-adapter-may-adapt) names. All text routes take an adapter: the default, `--q8-weights`,
`--a8-activations`, `--a16-activations`, `--reproducible` and `--lossless`.

How it is computed:

- The term is added **after** the projection's own rounding, as PEFT adds it to the base layer's output:
  `y = bf16(fl32(y) + fl32(c s))` (the gates' forget and message outputs are FP32, so `fl32(y + fl32(c s))`). The
  projection kernels are the ones the model runs without an adapter (BF16, packed or 8-bit), and a separate kernel
  (`ops::lora_term_add`) adds the term, so without `--lora` nothing changes and with a zero `B` the output is
  the unadapted one's bits (except that a negative zero becomes `+0`).
- Factors are rounded to BF16 at load, and each group of outputs that shares a launch of the term (K2's, W_o, a pass's
  gate downs, their forget and message projections) runs at its own rank, the largest of its modules rounded up to 16.
  `U = bf16(A x)` runs through the same fused projections as the call's base projections (tensor cores for a prompt
  call, the decode-width MMA for decode and verification). Where that gives the same bits, `A`'s rows are extra
  segments of the base launch itself, so `U` takes no launch: W_o and the gate downs on BF16 storage, and K2 in prompt
  calls when its segments fit. `c` is the canonical chain of [`include/infernix/ops/lora.h`](../include/infernix/ops/lora.h):
  BF16 `m16n8k16` steps over the padded rank from `+0`. The term reads the BF16 `x` on every route, also under
  `--a8-activations`, whose 8-bit inputs are the base projection's only.
- The reproducible route stays deterministic and request-invariant: a column's term depends only on that column's
  `x` and the factors. As for the base projections, a prompt call and a decode call are two routes (a prompt column
  need not equal the same position computed by decode), each the same at every width.
- `--lossless` computes PEFT's arithmetic exactly: FP32 factors, `u = A x` and `B u` each an exact sum rounded once,
  the term added to the base output and rounded back (`ops::lossless_lora_*`, with an FP32 output form for the gates).

The DSpark drafter is not adapted; it reads the adapted model's hidden states as its context and proposes, and the
adapted model verifies. An adapter that moves the model's choices lowers the acceptance rate. The saved prefix cache
belongs to the artifact and the adapter, as below.

Memory: the factors take about `2 r (in + out)` bytes per module on the fast routes (`r` its group's rank; on
`--lossless` the adapter's largest, about 2.5 times the bytes), counted in `vram.adapter_bytes`, and a call's `U` takes
`16 r T` bytes of workspace at the adapter's largest rank and the prefill chunk's `T`.

Speed: a synthetic adapter on all 320 modules an adapter can reach, against the same artifact without one (prefill of
2,048 tokens / plain decode of 128; RTX 5090, `infernix_bench`, BF16 KV, one run of three repetitions per cell, 2026-11-24):

| Route | Rank 16 | Rank 32 | Rank 48 | Rank 64 | Rank 128 |
|---|---:|---:|---:|---:|---:|
| default | -7.0 / -5.3 % | -7.3 / -6.8 % | -8.0 / -7.2 % | -8.2 / -8.6 % | -10.8 / -12.6 % |
| `--q8-weights` | -7.7 / -10.9 % | -8.3 / -11.9 % | -8.9 / -12.5 % | -9.5 / -13.5 % | -12.1 / -17.5 % |
| `--a8-activations` | -6.9 / -11.0 % | -6.9 / -11.7 % | -7.8 / -12.6 % | -7.9 / -13.4 % | -10.1 / -17.3 % |

With DSpark `auto` and `--lm-head-draft` on the chat, structured and prose fixtures (default route), decode changed by
-8.8, -0.3 and -2.9 % at rank 32, and -11.9, -4.7 and -5.8 % at rank 128 (two runs each; the chat row at rank 128 spread
±5 %). The adapter changes the text, so these runs do not decode the same tokens as the run without it. No real adapter for
this model has been timed.

## Muse Glimmer 1.5

An adapter may target the eight linear projections of every text layer, under `model.language_model.layers.N.` (or a text-only
export's `model.layers.N.`). The paths and shapes are the released checkpoint's. Four public
adapters (ranks 1 to 32) ran on the 8-bit artifact on 2026-12-24.

| Module | Maps |
|---|---|
| `self_attn.q_proj`, `self_attn.gate_proj` | 6656 → 4096 |
| `self_attn.k_proj`, `self_attn.v_proj` | 6656 → 256 |
| `self_attn.o_proj` | 4096 → 6656 |
| `mlp.gate_proj`, `mlp.up_proj` | 6656 → 19968 |
| `mlp.down_proj` | 19968 → 6656 |

The output head and the token embedding are adapted [as on every family](#mixtures-the-output-head-and-the-embedding). In a layer
whose MLP the adapter leaves alone the fused MLP runs as without an adapter.

Refused, by name: the vision tower, the drafter, a layer past the model's 52, another shape, a
rank above 128, and every PEFT variant the [list above](#what-an-adapter-may-adapt) names.

The term is added after the projection's own rounding, as on Inkling 2: `U = bf16(A x)` (`ops::lora_shrink`), then
`y = bf16(fl32(y) + fl32(c s))` (`ops::lora_term_add`), the projections that read one input in one launch of each, at the
largest of their ranks rounded up to 16. The base projections run the kernels they run without an adapter, so a zero `B`
leaves the model's output unchanged. Both Ops give a column the same bits at every width, so an adapted request's output still
does not depend on the prefill chunk, drafting, the prefix cache or other requests. With `--lossless` the term's sums are exact
([lossless route](maintainer/lossless-route.md)).

## Mistral 5 Nano

Use the module names of the original text checkpoint. In a PEFT tensor name,
`base_model.model.` precedes the module and `.lora_A.weight` or `.lora_B.weight`
follows it. For example, the first query uses
`base_model.model.layers.0.attention.wq.lora_A.weight`. Use the checkpoint
position N in `layers.N.`, including each separate dense feed-forward position.
The shortcut MoE shares the mixer's position.

Adapters trained on a port of the model number its blocks instead, under `model.language_model.layers.N.`: a block is a
mixer with its feed-forward part. Infernix takes the names of the `transformers` port (`self_attn`, `mlp`) and those of the
older ones (`mixer`, `ffn`). A fused `in_proj_qkv` adapts the rows of `wq`, `wk` and `wv` in that order.
The adapter's dimensions must still agree with that block.

| Checkpoint | `transformers` port | Older ports |
|---|---|---|
| `attention.wq`, `wk`, `wv` | `self_attn.in_proj_qkv` (GDP); `q_proj`, `k_proj`, `v_proj` (MQA) | `mixer.q_proj`, `k_proj`, `v_proj` |
| `attention.wo_gate`, `w_decay`, `w_beta` | `self_attn.in_proj_z`, `in_proj_a`, `in_proj_b` | `mixer.o_gate_proj`, `decay_proj`, `beta_proj` |
| `attention.wo` | `self_attn.out_proj` (GDP), `o_proj` (MQA) | `mixer.o_proj` |
| `ffn.ffn.w1`, `w2` | `mlp.up_proj`, `down_proj` | `ffn.w1`, `w2` |
| `shared_experts.w1`, `w2` | `mlp.shared_experts.up_proj`, `down_proj` | `ffn.shared_w1`, `shared_w2` |
| `routed_expert_down_proj`, `routed_expert_up_proj` | `mlp.fc1_latent_proj`, `fc2_latent_proj` | `ffn.routed_expert_down_proj`, `routed_expert_up_proj` |
| `gate`, `experts` | `mlp.gate`, `mlp.experts` | `ffn.gate`, `ffn.experts` |

| Layer | Supported names after `layers.N.` |
|---|---|
| GDP | `attention.wq`, `attention.wk`, `attention.wv`, `attention.wo_gate`, `attention.w_decay`, `attention.w_beta`, `attention.wo` |
| Sparse MQA | `attention.wq`, `attention.wk`, `attention.wv`, `attention.wo`, `attention.indexer.wq_b`, `attention.indexer.wk`, `attention.indexer.weights_proj` |
| Dense feed-forward | `ffn.ffn.w1`, `ffn.ffn.w2` |
| Shortcut MoE | `shared_experts.w1`, `shared_experts.w2`, `routed_expert_down_proj`, `routed_expert_up_proj`, `gate`, `experts` |

Ranks 1–128 are supported. The two latent projections surround the expert bank. The routed experts, the router, the output
head and the token embedding are adapted [as on every family](#mixtures-the-output-head-and-the-embedding).
The convolutions, vision and the drafter cannot be adapted. Unsupported modules fail at load.
The adapter reads the projection's BF16 input, including with quantized base
weights or activations. Its term is added after the base projection's rounding
and before the consumer, including convolution, nonlinearities and cache writes.
Native execution uses BF16 factors and the same fixed shrink and term arithmetic
as Inkling 2. Lossless and reference execution use exact factor splitting with
FP32 intermediate and scaling boundaries. The resident factors count toward
`adapter_bytes` in the plan. The adapter applies to scoring and generation.

## Speculative decoding and the prefix cache

The drafters (MTP, DFlash2, and Inkling 2's DSpark) are not adapted: they propose the base model's likely tokens and
the adapted model verifies them, so the output is the adapted model's whatever the drafter. An adapter that moves the
model's choices a long way lowers the acceptance rate, and with it the speed-up.

The saved prefix cache (`--prefix-cache-file`) belongs to the artifact and the adapter: a cache saved without the
adapter, or with another (or a changed) one, is not reused. Likewise an `EngineHost` that kept a Qwen4-35B-A3B model
reuses it only for the same adapter: its weights file and `adapter_config.json` (whose `lora_alpha` scales every
module) by size, time and the configuration's content, for the folder form and the `.safetensors` form alike; other
files in the folder do not count.

## Memory and speed

The factors take `2 r (in + out)` bytes per adapted projection: a rank-32 adapter on all seven projections of the
27B takes 304 MiB of VRAM, which the KV cache gives up (a start allocates the factors before it sizes the KV, and
the CUDA Graph allowance grows with the adapted sites). The startup log names the adapter's VRAM; `--plan` reports
it as `vram.adapter_bytes` (in `planned_bytes`), the server's memory telemetry as the device part `adapter`, and the
launcher shows it in **Will it fit?** (checked again when the adapter changes) and in the dashboard's Memory panel.
Loading reads one adapted site's factors at a time, so it holds a few MB of RAM, not a copy of the factors.

Each adapted input costs one more kernel, the `A x` of its stacked adapters. A prompt's call takes the schedule
modelled fastest for its shape: for most prompts a tile schedule, a cluster of CTAs over K's groups in rounds whose
tile and cluster size follow how many clusters the GPU holds at once, and how many at one CTA an SM (a cluster stays
within a GPC, so a wave of more doubles CTAs up on some SMs); a stack of at most 64 rows may run 16-column warps where
each then has an SM sub-partition to itself; for decode, verification and short prompts of the narrow stacks, the
split and stream schedules. Every schedule gives the same bits. Each projection adds the term
in its epilogue. The decode kernels copy their rows of `B` and columns of `U` into shared memory beside their main
loop (their weights stream through L2, so `B` would be gone by the epilogue); the NVFP4 and FP8 prompt tiles copy
them once for the whole tile (a wide adapter's NVFP4 tile one adapted module's `U` columns over every token a pass,
in rows without padding whose 16-byte pieces are swizzled, so all its warps work on every pass; a wide adapter's
FP8 tile in the same swizzled rows where padded ones do not fit, its row fragments one at a time to spare the
registers its accumulators leave), and so do the groupwise ring tiles (the plain row-split ring only
for a wide adapter); the other tiles read them from L2, one fragment at a time. The staged term's MMA loop has one
instance per count of the rank's 16-value steps, so it runs without a branch a step.

Every adapted kernel has two instances, chosen by the adapter's rank (padded to a multiple of 16): up to 64,
the narrow one, which holds the term's operands for 64; above, to 128, the wide one, which holds them for 128. They
compute the same chain (a rank-32 adapter padded with zeros to 128 gives the same bits through either), and the narrow
instances do not depend on the wide class, so supporting wide adapters costs a narrow adapter nothing.

A projection that both a loop adapter and `--lora` adapt runs a third instance, the two-part one, which reads the
term's `B` columns below the split from the visit's own part and the rest from the shared part. It runs the same MMA
chain, so it gives the same bits as one array, and the narrow and wide instances are unchanged by it (an adapter
without a loop adapter runs exactly the kernels it did). Its extra address arithmetic costs the loop-plus-adapter
route 0.3–0.7 % of decode on the Qwen3.8-27B (official NVFP4, `--reproducible` served decode, 2026-12-07).

The cost of a rank-32 adapter on all seven projections, against the same artifact without one (RTX 5090,
`infernix_bench` with INT8 KV, one run of three repetitions each, 2026-11-21; the term's cost depends on the rank and
the adapted modules, not on the factors' values, so a zero adapter measured it):

| 27B artifact | Prefill, 2,048 tokens | Decode | Decode, `--spec auto` |
|---|---|---|---|
| NVIDIA NVFP4 QAD | −9.9 % | −5.2 % | −5.0 % |
| NVIDIA NVFP4 | −8.3 % | −4.9 % | −5.4 % |
| Official NVFP4 | −9.5 % | −4.7 % | −5.0 % |
| Quasar NVFP4 | −10.9 % | −5.6 % | −6.0 % |
| Uncensored | −8.4 % | −4.5 % | −5.3 % |
| Groupwise (Q4/Q5) | −2.1 % | −5.7 % | −6.0 % |

On the QAD and groupwise artifacts, decode at C=2 costs −7.4 % and −7.1 %, prefill of 4,096 tokens −9.8 % and
−2.2 % (16,384 tokens: −8.7 % and −2.0 %), and on the reproducible route prefill of 2,048 tokens −12.1 % and −2.5 %
and decode −4.9 % and −9.1 %; decode with `--spec mtp` costs −3.0 to −5.3 % and −5.5 % (two runs each). The
2026-11-22 shrink and epilogue changes below made rank-32 prefill 0.7 % and 0.5 % faster on QAD and groupwise and
left decode as it was.

A wider adapter costs more. The same trained rank-32 adapter, padded with zeros to ranks 96 and 128 (so all three
give the same bits), against the same artifact without one (the same benchmark, prefill of 2,048 tokens and decode of
128, 2026-11-22; each adapter in two pairs of runs against the build before the changes below, one run without an
adapter; `--spec auto`: 2026-11-21, a column the changes below moved by under 0.05 % at rank 128):

| 27B artifact | Rank | Prefill, 2,048 tokens | Decode | Decode, `--spec auto` |
|---|---|---|---|---|
| NVIDIA NVFP4 QAD | 32 | −9.5 % | −5.0 % | +0.6 % |
| | 96 | −15.8 % | −7.3 % | −3.3 % |
| | 128 | −18.1 % | −8.6 % | −4.9 % |
| Groupwise (Q4/Q5) | 32 | −1.7 % | −5.7 % | −4.6 % |
| | 96 | −4.2 % | −8.7 % | −10.2 % |
| | 128 | −5.1 % | −9.9 % | −12.8 % |

Unlike the zero adapter above, this one changes the model's choices and with them the drafters' acceptance (161
accepted tokens against 148 without it on QAD, 144 against 141 on groupwise, the same at every rank), so the
`--spec auto` column holds that change too; the rank's own cost is the difference between its rows. Prefill's cost
grows less than in proportion to the rank (on QAD 13 ms more than the 128 ms of 2,048 tokens without an adapter at
rank 32, 28 ms at rank 128), decode's much less. At rank 128, prefill of 2,048 tokens on the reproducible route costs
−20.6 % and −5.0 % and decode −10.6 % and −16.0 % (decode at C=2, 2026-11-21: −11.8 % and −15.8 %). On the
NVIDIA NVFP4, Official NVFP4, Uncensored and Quasar 27Bs prefill of 2,048 tokens costs −15.3, −15.3, −15.6 and
−19.4 % at rank 128 (−9.1, −8.9, −9.3 and −10.9 % at rank 32, 2026-11-21). Harness Hub's super-adapter (rank 96,
trained) costs what the padded rank-96 adapter does (decode −7.3 % and with `--spec auto` −2.3 % on QAD, 162 accepted
tokens against 148; −8.9 and −10.4 % on groupwise, 2026-11-21). A rank-128 adapter on all seven projections takes
1,216 MiB of VRAM, a rank-96 one 912 MiB.

Against the build before them, the 2026-11-22 changes made prefill of 2,048 tokens 10.2 % faster on QAD at rank 128
(7.8 % at 96, 0.7 % at 32), 8.2-9.7 % on the other NVFP4 27Bs at rank 128, 3.3 % on groupwise (2.4 % at 96, 0.5 % at
32) and on the reproducible route 10.7 % and 5.1 %. Shorter prompts gain too: at rank 128, 256 and 1,024 tokens
7.6 and 9.6 % on QAD, 5.6 and 5.9 % on groupwise; at rank 32 within 0.3 %. Decode, with and without `--spec auto`,
moved by at most 0.13 % in any pair of runs. The `A x` kernel took most of it: a cluster that the GPU cannot hold all at once runs in waves (the RTX 5090 holds 22 clusters of
6 CTAs at one CTA an SM), so the tile and the cluster now follow the GPU's capacity, and its operands arrive by TMA
under per-stage barriers instead of a barrier for the whole CTA. At rank 128 and 2,048 tokens it takes 91 us for
`down_proj` (222 before), 74 for q/k/v (134) and 55 for gate/up (89), and 80 for a Gated DeltaNet layer's input stack
(the split schedule, the previous rule's choice for that height, takes 280). One narrow case is slower: o_proj at
rank 32 and 1,536 tokens, 16.5 us against 14.5.

A second pass the same evening (2026-11-22, against the build above; two pairs of runs each, prefill of 2,048 tokens
and decode of 128) made prefill 0.7 % faster on QAD at rank 32 (0.7 % at 256 tokens, 2.4 % at 1,024) and 2.7 % at
rank 128, 0.7 and 1.5 % on the Official NVFP4 27B at ranks 32 and 128, 2.1 and 1.2 % on QAD with the code-tools and
Atlassian v2 Gated DeltaNet adapters, and left groupwise prefill with code-tools within 0.15 %. Decode with code-tools
(whose adapter includes the controls) became 1.4 % faster on QAD and 0.8 % on groupwise, and every other decode
moved by at most 0.15 %. The tables above predate it. At the GPU's base clock, the term's extra cycles on QAD's
1,792-token tiles fell by a third to two thirds: the NVFP4 gate/up tile from 15 to 10 % at rank 32 and from 40 to
27 % at rank 128 (the staged MMA loop's fixed step count; at rank 128 also the swizzled copy over every token, where
half the warps had waited at each of four barriers), down_proj from 2.6 to 0.9 % and from 9.8 to 6.1 %, and the FP8
attention tiles at rank 32 from 24 to 11 % (q/k/v) and 24 to 8 % (o_proj), which now copy a narrow adapter's
operands too. The adapted control's kernel takes 5.1 us a call at decode instead of 7.0 (a cluster of eight CTAs a
16-row tile, the weights copied into shared memory before the kernel waits for its input). A fused projection and
convolution with the term for the Gated DeltaNet decode was tried and dropped: decode with the Atlassian adapter,
which it alone would speed up, moved by -0.01 and -0.07 %.

A third pass (2026-11-22, against the second; the same benchmark, two pairs of runs at rank 128, six at rank 32) made
prefill of 2,048 tokens at rank 128 0.81 % faster on QAD, 0.38 % on the Official NVFP4 27B and 0.54 % on QAD's
reproducible route (0.24-0.33 % of it the wide adapter's FP8 tiles copying their operands for the whole tile, the rest
the `A x` plan); decode moved by at most 0.2 %. At rank 32 prefill moved by -0.06 % on QAD and -0.09 % on Official
(7 of the 12 pairs slower, from -0.26 to +0.16 %), although traces of the QAD prefill show its summed kernel time
0.3 % lower (`down_proj`'s `A x` at 1,792 tokens 44.2 us a call instead of 49.0); where that gain goes is not
settled. The plan now counts the clusters
the GPU holds at one CTA an SM (a rank-128 `down_proj` at 1,792 tokens took clusters of 3, 56 against the 52 the
GPCs hold that way, so a few SMs ran two CTAs and set the call's 104 us; clusters of 5 take 80), and a stack of at most
64 rows may take 16-column warps, whose round of a group takes about two thirds of a 32-column warp's where each has
an SM sub-partition to itself. In the `lora_shrink` bench (the 27B's five sites at ranks 16, 32, 96 and 128,
256-4,096 columns, two pairs of runs), 54 of 380 calls became 3-34 % faster beyond the runs' spread (rank-32
`down_proj` at 1,280-1,408 columns by a third) and none slower beyond it (the most, +2.2 %, within the spread).

An adapter of the Gated DeltaNet modules costs more than one of the same rank on the others, mostly in decode: those
layers then run their projection materialized and the convolution over it, and an adapted control its own kernels.
Against the same artifact without an adapter (the same benchmark, 2026-11-22, one run each):

| Adapter | VRAM | QAD prefill | QAD decode | Groupwise prefill | Groupwise decode |
|---|---|---|---|---|---|
| code-tools (rank 64, every module of every layer) | 891 MiB | −18.1 % | −10.5 % | −4.3 % | −11.5 % |
| Atlassian v2 (rank 128, layers 32-63: `in_proj_qkv`, `out_proj`, attention and MLP) | 801 MiB | −12.6 % | −5.9 % | −3.5 % | −7.2 % |
| a rank-128 adapter of every module of every layer | 1,782 MiB | −26.1 % | −14.4 % | −7.1 % | −15.5 % |

The zero adapter left the drafters' acceptance exactly as without it; a trained adapter changes acceptance only
through the model's choices ([above](#speculative-decoding-and-the-prefix-cache)).
