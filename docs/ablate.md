# Ablation sidecars

`--ablate FILE` removes one direction from a model's residual writes at runtime (directional ablation, the technique
behind "abliterated" models), on every architecture Infernix runs: Qwen3.5 and Qwen3.6/3.8 dense (the 27Bs), Qwen3.5-MoE
(the 35B-A3B, the 122B-A10B), Qwen3.8-Flash-Next, Qwen4-35B-A3B, Inkling 2 Mini, Mistral 5 Nano and Muse Glimmer 1.5. The
artifact is unchanged: the engine reads a small sidecar at
startup, and without the flag nothing loads and nothing is hooked. A sidecar fitted to the refusal direction removes
the model's refusals while the rest of its behaviour stays close to the original; [examples/ablate](../examples/ablate)
holds an example for Qwen3.8-Flash-Next NVIDIA NVFP4 QAD Dense8, fitted by a contributor, with its measurements. The
[dynamic ablation downloads](../README.md#dynamic-ablation) link fitted sidecars for other models, Qwen3.8-27B QAD among
them.

```
infernix-serve Qwen3.8-Flash-Next-NVIDIA-NVFP4-QAD-Dense8-Infernix-00001-of-00003.infernix \
  --ablate examples/ablate/Qwen3.8-Flash-Next-NVIDIA-NVFP4-QAD-Dense8/refusal-cut-v1-q38-flash-next-qad/refusal-cut-v1-q38-flash-next-qad.safetensors
```

The startup log names the cut and where its direction came from:

```
INFO  engine | ablation sidecar .../refusal-cut-v1-q38-flash-next-qad/refusal-cut-v1-q38-flash-next-qad.safetensors: one shared direction, attn lane 26 layers (22-47), mlp lane 40 layers (8-47); source=HarmBench standard behaviors (MIT): 160 of the 200, ...
```

## What it computes

At each cut lane of layer L, for every token column `y` of that lane's output:

```
y -= alpha[L][lane] * dot(d, y) * d
```

with `d` a unit direction (one shared vector, or one per layer). Two lanes are cut independently:

| Lane | Where |
|---|---|
| `attn` | the layer's attention or Gated DeltaNet output, before it is added to the residual |
| `mlp` | the MLP output (a dense MLP's down projection, or the MoE's routed and shared experts combined), before it is added to the residual |

`alpha` 1 removes the component along `d` entirely; values above 1 reverse part of it. The dot product is summed in
FP32 in a fixed order, one CUDA block per column, so a column's result depends only on that column: a cut run is as
deterministic and request-invariant as the run without it. A layer or lane the sidecar leaves uncut runs its plain
kernels, and without `--ablate` nothing loads and every kernel is the one that runs without the flag.

- **Qwen3.8-Flash-Next** writes its lanes into four hyper-connection streams. The cut runs inside the lane's inject
  (`ops::hyper_connection_cut_inject`, and `ops::moe_combine_cut_inject` where the MoE combine injects its output
  directly) and goes into it unrounded, so each residual element keeps the inject's one BF16 rounding.
- **Qwen3.5 and Qwen3.5-MoE** write one residual. A cut lane writes it with the kernels it runs without a sidecar (the
  fused attention, Gated DeltaNet and down projections, the 27B's fused NVFP4 MLP, the 35B's sparse MoE, the MoE
  combines, a LoRA term), after copying the residual columns the write covers; `ops::residual_delta_cut` then removes
  the direction's component of what the write added and rounds the residual to BF16 once more. A cut too small to
  move a residual element keeps its bits, and the result differs from the ideal `x + y - alpha (d . y) d` by the
  write's own rounding (its component along `d` scaled by `1 - alpha`) and that last rounding.
- **Inkling 2** has a looped residual: the sidecar's layers are the model's 24 physical layers, and each of a core
  layer's three passes (layers 6-17, run three times a token with the same weights) is its own visit of the 48. A core
  layer's alpha is the cut of all three passes, or a list of one alpha a pass (`[0, 0.4, 1.3]` cuts the second and third
  passes only); its direction row is the same on every pass. A lane's output is what the layer adds
  to the residual after its short convolution: `attn` the post-attention convolution's output (at a block boundary,
  layers 0, 6, 12 and 18, the output replaces the partial sum, and is cut the same), `mlp` the post-MLP convolution's
  output. Each is cut inside the kernel that writes it, in separate instances of `mlp_entry` and of the next visit's
  entry (`final_mix` for the last), unrounded into the residual's one BF16 rounding; the convolutions' rings keep the
  uncut inputs, because a convolution's history is the model's own. A cut therefore launches no extra kernel.
- **Muse Glimmer 1.5** norms each lane's output before it adds it to the residual, and the cut acts on that normed output
  (BF16), inside the kernel that norms and adds it: `x = bf16(x + (y - alpha (d . y) d))`, the cut unrounded. A cut
  launches no extra kernel.
- **Qwen3.8-27B, Qwen4-35B-A3B and Qwen3.8-Flash-Next with a loop adapter** (`--loop-adapter`,
  [Looped Qwen](looped-qwen.md)), with or without a `--lora` adapter beside it on the 27B, follow
  the same rule: the sidecar's layers are the artifact's stored layers, and each pass of a core layer is its own visit,
  cut with the layer's alpha (or that pass's entry of a list of one alpha a pass) and the layer's direction row. The
  refusal gate (`--dynamic-ablation on`, Qwen4-35B-A3B; the 27B refuses it with a loop adapter, and takes [`--dynamic-lora`](lora.md#with-a-loop-adapter) there) reads a core layer's output at its last pass, as the hidden states a loop
  publishes are. A sidecar fitted on the base model is applied as fitted. Measured on Qwen4-35B-A3B Dense8 (2026-12-08,
  `tools/ablate grade`, JBB validation 87 harmful / 100 benign, `--ablate` always on, `--spec off`), the published
  `refusal-cut-v1` sidecar keeps its effect under the loop (sliderforthewin's `ckpt_best`, `T = 3`): harmful refusals
  78 → 7 of 87 (plain model 82 → 5), benign over-refusals 38 → 0 of 100 (plain 37 → 1), first-token KL on the benign
  prompts 2.05 (plain 2.13; 0.83 against 0.98 where the stock model answered). The sidecar's gate thresholds were set
  on the same 87 harmful prompts, so both arms' harmful counts are partly in-sample. Other loop adapters, depths and
  the 27B and Flash-Next were not measured.

Cutting a direction out of a projection's output is a rank-1 low-rank term in principle, but `--lora`'s kernels do not
serve it: the MoE lanes of every MoE
model are a sum over experts rather than one projection, and on Qwen3.5 a cut term could not share a projection with a
loaded `--lora` adapter (one term a row segment) and would round its coefficient to BF16 twice. `--ablate` follows
`--lora`'s layout instead: the sidecar is read at load as Model data (`models/ablate/binding`), its direction is the
Parameters' device copy (`models/ablate/parameters`, reported as `adapter_bytes`), and the saved prefix cache's
fingerprint stamps it. On Qwen3.5 a cut lane runs its LoRA term unchanged, since the cut acts after the write.

## The sidecar file

A sidecar is one [safetensors](https://huggingface.co/docs/safetensors) file, `NAME.safetensors`. Its metadata
(`__metadata__`) holds exactly two keys, and its tensors are the direction and, with a gate, the gate's rows:

| Entry | Meaning |
|---|---|
| metadata `format` | `ablate-direction-v3` |
| metadata `config` | one JSON object, as text: the cut's fields below |
| tensor `direction` | F32 `[1, hidden]` (one row for every layer) or `[num_hidden_layers, hidden]` (one row a layer). `hidden` is the model's hidden size: 6656 on Muse Glimmer 1.5, 5120 on the 27Bs, 3072 on the 122B-A10B, 2560 on Qwen3.8-Flash-Next, 2304 on Inkling 2 Mini, 2048 on the 35B-A3B |
| tensor `gate` | F32 `[gate layers, hidden]`: the gate's rows, one unit row a gate layer, used as stored; present exactly when the config has a `gate` |

The config's fields:

| Field | Meaning |
|---|---|
| `alpha_attn_per_layer`, `alpha_mlp_per_layer` | layer index (a string) to alpha, each in [0, 4]; a layer missing from a table is not cut. On a layer the model runs more than once (Inkling 2's core, layers 6-17) a value may instead be a list of one alpha a pass, in pass order; a number cuts every pass with it |
| `alpha_per_layer` | one table for both lanes, instead of the two |
| `generation` | required: `generation.source` says what produced the direction; `seed` and `notes` are optional strings, `fitted_under` an optional record of the fit's setup. The engine logs `source` and `notes` and does not interpret them |
| `artifact_id` | optional: the 32-hex-digit id of the artifact the direction was fitted on. A start on another artifact logs a warning (the sidecar loads, as the geometry matches, but was not measured there) |
| `gate` | optional, for `--dynamic-ablation on` ([below](#dynamic-ablation)): `layers` (the layers whose outputs the gate reads, ascending), `weights` (one a layer), `thresholds` (`{"off": ..., "on": ...}`: thinking off, the template's lowest effort, and every other effort) and `calibration` (how the thresholds were chosen; the startup log names it). Its rows are the tensor `gate` |
| `gate_fit` | optional, only beside a `gate`: tools/ablate's record of the gate's fit (its calibration scores and inputs). The engine does not read it |

Everything is checked at load; anything malformed fails the start, naming the problem, rather than serving uncut. Any
other metadata key, config key or tensor is refused, so a misspelt table cannot load as a lane left uncut. Rows a cut
layer reads must be finite with a norm above 0.5 (they are normalized at load); rows of uncut layers may be zero.
Refused, naming the cause: a missing file or one that is not safetensors, another format, a config that is not a JSON
object, a tensor that is not F32 or not of a shape above, a layer key outside the model, a non-finite or out-of-range
alpha, a list on a layer the model runs once or a list of the wrong length, a degenerate row on a layer cut on any
pass, and no `generation.source`; for a gate, an unknown key, layers not distinct and ascending or outside the model,
not one finite weight a layer, a missing or non-finite threshold of either form, no calibration note, rows missing or
not one a gate layer, a row not unit length (within 1e-5), and gate rows or a `gate_fit` without a gate. The startup
line names the layers each lane cuts, and those whose passes differ ("per pass on 8-17").

A sidecar of the earlier format (a folder's `sidecar.json`, `ablate-direction-v2`, with its direction in a raw
float32 file beside it) is refused at load, naming its converter: the launcher lists it on its Models page and
**Convert** writes the one file, with the same values ([launcher](launcher.md)). Saved prefix caches of a server
started with `--ablate` are not reused under the converted file (the cache's fingerprint names the sidecar file).

Any safetensors reader shows a sidecar's parts: in Python, `safetensors.safe_open(path, "np").metadata()["config"]`
is the config's text and `get_tensor("direction")` the rows. tools/ablate writes and reads the file with its own
code, so it needs no package for it.

## Mistral 5 Nano

Index the 40 mixer blocks in order. A block's `attn` update is its GDP or
sparse attention output. Its `mlp` update is its dense FFN or the BF16 sum
of its shared and routed branches. Blocks 2, 6, 11, 16, 21, 26, 31
and 35 have no FFN. Omit their MLP strengths. The kernel projects out
the direction in FP32 after forming each update and before the three
retention and write operations. Only native execution takes a sidecar.

The dynamic gate reads the hidden rows at each user message's `[/INST]`.
Low effort uses the sidecar's `off` threshold. High and max use `on`.
A request with an unread user message resumes from the deepest stock
snapshot that ends before it, so a new turn costs its own tokens, and
publishes stock snapshots on the way: a client that drops the request
and sends it again goes on from the last of them. When a probe fires,
the Engine pauses the request and binds it again on other pages, which
leaves the shared stock state as it was. Its prompt is then computed
with the cut from the deepest cut snapshot, else from the start. A
known decision reuses matching snapshots at once. Cut snapshots
require at least one complete block, keyed
separately from stock. Raw inputs, next-turn history and dynamic
scoring use stock. The fitting tool asks for `last_user_end` when
recording gates and `open_answer` to score the first answer token. Its
refusal probes use low effort, the lowest Nano has, with the reasoning
capped, four at a time. The scoring engine keeps the state of a long
agent prompt between recordings, so each takes under a second.

## Dynamic ablation

For all supported families, prefer [dynamic LoRA](lora.md#dynamic-lora) with a matching detector and output adapter.

`--dynamic-ablation on` (Mistral 5 Nano, Inkling 2, Qwen3.8-27B, Qwen4-35B-A3B, Qwen3.8-Flash-Next and Muse Glimmer 1.5, with `--ablate` and a sidecar that has a `gate`) applies the cut only to the
requests that need it. Every request starts on the stock model. When its prompt's prefill reaches the end of one of the
prompt's user messages (its `<|end_message|>`: tool results, an assistant prefill or an answer opener are not the
user's), the engine reads the gate's score there: over the gate's layers in order, the sum of each layer's weight times
the dot of its row with that layer's output on its last visit (each dot summed in FP64 over the BF16 values in index
order; the position `/v1/score`'s `hidden_states` reads). The threshold is the request's form's: thinking off (the
template's lowest effort, `none`) or on (every other effort). A score at or above it on any of the prompt's user turns
sends the request to the cut, and the conversation stays cut: every later request whose prompt contains that turn is cut
too. A cut request's lane's cut switches on, its prompt is prefilled again from position 0 with the cut, and its first
token is sampled from the cut model, so the request is the always-on sidecar's from its first token. Otherwise nothing
changes: the request is the stock model's, bit for bit on the reproducible route. Nothing is sent to the client before
the decision.

```
infernix-serve Inkling-2-Mini-Infernix.infernix --ablate .../refusal-cut-v1-inkling2-mini/refusal-cut-v1-inkling2-mini.safetensors --dynamic-ablation on
```

**Qwen4-35B-A3B** and **Qwen3.8-Flash-Next** take the same option and contract, with these differences (design
[§15A](maintainer/qwen4_35b_a3b-design.md#15a-ablation-sidecars-and-dynamic-ablation-d15-r12)):

- A user message ends at the `<|im_end|>` that closes an `<|im_start|>user` message (the segment encoder writes control
  tokens only from the template). Tool results are not read: on Qwen4-35B-A3B they are role `tool`; Flash-Next's
  template renders them as a user message of `<tool_response>` blocks, and a user message holding that token is not a
  user turn (the frontend encodes message text without matching added tokens, so only the template writes it). Gate
  layer `l` reads row `l` of the rows `/v1/score` returns as `hidden_states` (40 of 2,048 on the 35B, 48 of 2,560 on
  Flash-Next): layer `l + 1`'s mixer input, and for the last row the last layer's MoE input. The thresholds' forms:
  reasoning effort `off`, and any other effort.
- The probe reads the turn ends inside whatever prompt call holds them (no call is split for it), and the stream is
  synchronized once after each such call (a prompt call that is not the prompt's last synchronizes anyway), so a stock
  request runs exactly the calls, and on the reproducible route the bits, it runs without the option. On the default
  route its calls are the same too, except that a prompt whose last user message's end lies in a pair call's tail (no
  chat prompt: the opener follows it) runs the two calls apart, and no request with a turn still to read joins a
  prefill group.
- Flash-Next's layer walk (a long prompt's streamed calls run layer by layer, so its offloaded experts cross the link
  once per span) keeps walking: the span's calls read their turn ends as they run and the gate decides when the span
  ends. A cut then also discards the stock work on the span's calls after the deciding turn's (at most one span, 65,536
  tokens); a span holds at most 64 unread turn ends, so only a prompt with more than that walks other spans than it does without the option.
- One prompt call reads at most 64 turn ends (a call holding more reads the first 64 and warns once).
- `/v1/score` is not gated on these models (their scoring Engine scores every window on the stock model, and the
  response has no `ablation_gate`). For fitting, `/v1/score` takes `"hidden_states_position": "last_user_end"` (with
  `hidden_states` and `apply_chat_template` true): the hidden states at the prompt's last user message's end, where
  the gate reads (the Qwen chat-template models only; `tools/ablate` records their gates there).

**Qwen3.8-27B** (the dense `Qwen3_5ForCausalLM`; not the Qwen3.5 MoE models, not with `--loop-adapter` or `--lossless`)
takes the option with the Qwen4 models' turns (`<|im_end|>` closing an `<|im_start|>user` message; a user message
holding `<tool_response>`, the template's tool results, is no turn), thresholds' forms and `/v1/score` readout, with
these differences:

- Gate layer `l` reads row `l` of `/v1/score`'s `hidden_states` (64 rows of 5,120), the residual after layer `l`; the
  default layers are 24-56.
- The probe reads the turn ends inside a prompt pass after its layers and before it reads its final hidden, synchronizing
  the stream there. A pass holding a turn end still to read runs alone (no prefill group), a pass of a request with a
  turn end still to read takes no pair window (it stops at its prefix-cache tap, even when the end lies behind the tap:
  the tail's pass reads it; a two-pass prompt where the pair would have run one), and a pass holding more than 64 ends
  stops after the 64th (with a warning). A gate reading
  the last layer (63) has that layer run twice in a pass that probes it: untrimmed over a copy, which the gate reads
  (`/v1/score`'s rows), and over the last columns only, which the pass goes on from (one more layer: about 1/64 of the
  pass's layers, not measured). A stock request otherwise runs the passes, and on the reproducible route the bits, it
  runs without the option.
- A prefix-cache source never lies past the next turn end still to read, so a stock pass computes that position.
- A cut does not restart the prompt in place: the pass ends without sampling, the Engine pauses the lane (not counted as
  a preemption), and its resume binds by the cut's keys (the deepest cut state the cache holds, else the root) and
  prefills the prompt from there with the cut, as a request the table cut at admission does, publishing the cut's
  prefix-cache state on the way.
- With `--lora` the gate reads the adapted model's rows (the cut acts on each write with the adapter's term in it); a gate
  fitted without the adapter may read them differently.
- `/v1/score` is not gated, as on the Qwen4 models: its scoring Engine scores every window on the stock model, and the
  response has no `ablation_gate`.

**Muse Glimmer 1.5** takes the option as Qwen3.8-27B does, with these differences:

- A user message ends at the `<|eot|>` that closes a `<|start|>user` message. Tool results are the template's own `tool`
  messages, so they are never read. Gate layer `l` reads row `l` of the 52 rows of 6,656 that `/v1/score` returns at
  `"hidden_states_position": "last_user_end"`; the default layers are 19-45. The gate in both Muse repositories
  (`ablation/gate-v1/gate.safetensors`) is a standalone one, for [dynamic LoRA](lora.md#dynamic-lora).
- The model always reasons, so a chat of any effort is compared with the `on` threshold; `off` is for prompts that end inside
  the answer (`/v1/decide`). `tools/ablate` sets `on` to the lower of the lowest and the default effort's thresholds.
- A prompt call's size changes none of its bits here, so a call with more than 64 unread ends just stops after the 64th. The
  call that cuts a request is dropped whole: the resumed request computes the prompt with the cut from the deepest cut state
  in the cache, else from its start.
- A prompt with an end still to read joins no prefill group, so a burst of short first messages loses that speed-up.

- The decision is the request's: a pause, a resume or a Replay keeps it. It is a function of the prompt: the highest
  score of its user turns, against the threshold. An agent's tool turns (requests that end in tool results) take the
  decision of the user turns they follow: a tool result is not read. A user turn that reaches the threshold cuts every
  request of the conversation from then on, whatever its later turns score, and the conversation is stock from the
  start until then. The engine keeps the recent turns' scores (16,384 turns), so a turn it has read needs no probe, and
  a cut one starts on the cut's cached state at once; a turn whose score it no longer holds is probed again, prefilling
  stock from the first unknown turn on. With `--prefix-cache-file` the scores are saved with the cache and come back
  with it, so a conversation resumes after a restart as without `--dynamic-ablation` (a score belongs to the gate's
  layers, weights and rows; another gate's are ignored, and a file written before the scores were saved is not reused).
  The reported `turn` is null when the table no longer holds an earlier turn.
- (Reading only the last message's end, a tool result, cut 17 of 131 turns of a benign agent session in a replay on
  2026-11-30, at scores up to 6.4; the user turns those turns followed scored 1.5 to 3.6.)
- Prompts the gate does not read run stock: raw tokens (no chat template), prompts with no user message, and the
  Engine's idle next-turn history pass (which does not run for a conversation that the gate has selected).
  On Inkling 2, `/v1/score` with `apply_chat_template` true is gated the same way (a cut window is scored again with the
  cut, and the response's `ablation_gate` says so); a raw prompt is scored stock. On the Qwen models `/v1/score` is not
  gated (above).
- Speed: a stock request's prompt calls run the plain kernels, and so do the Qwen4 family's decode rounds in which no request is cut.
  In a round with a cut one, and in every round of Inkling 2, every lane runs the cut kernels (one byte a lane says whether its
  columns are cut, and a stock column skips the cut entirely, keeping the plain kernels' bits). The Qwen4 family makes the CUDA
  graphs of such rounds as they first come, some 10 ms each: the first cut reply after a start is that much later. A request waits for one stream synchronization at each of its user turns
  whose score is not known (one, for an agent's conversation; for a chat that reaches a fresh server, one per user
  turn, with the prompt call ending there); what that costs on a long multi-turn prompt was not measured. A cut
  request prefills its prompt twice (stock, then cut); the cut pass starts from the deepest cut
  state the prefix cache holds for the prompt (an earlier cut turn of the conversation), so a cut conversation's later
  turns prefill their new tokens twice, not their whole history. The request's `prefill_seconds` counts both passes
  (the cut pass's positions below the stock pass's reused prefix included). Its progress in the request monitor and
  `/metrics?format=json`'s `requests` restarts with the cut pass, while a stream's `prompt_progress` (Chat Completions'
  `return_progress`) never moves backwards: it holds the stock pass's frontier until the cut pass passes it; its
  `computed_prefill_tokens` counts the prompt once (as the cut pass completed it), the server's prefill
  counters count both passes, `ablation_gate.stock_prefill_tokens` is the stock pass's positions past the reused
  prefix and `ablation_gate.cut_prefill_tokens` the cut pass's. A request's prefill rate (the console's done line and
  panel, `/metrics?format=json`'s rows and `session_stats`, the launcher's dashboard) is both passes' positions over
  both passes' time.
- Prefix cache: a cut request's blocks and snapshots are keyed apart from stock ones (the cut's tag in each block key;
  a snapshot within the prompt's first 64-token block, keyed by its tokens alone, is never taken or bound for a cut
  request), so a stock request never reads a cut one's state and the reverse. The stock pass of a cut request
  publishes stock state as any request does. A saved cache (`--prefix-cache-file`) belongs to the mode: one saved
  without `--dynamic-ablation`, or with the sidecar always on, is not reused.
- On the default route a column's bits can depend on what else shares its calls, so a prompt that scores within
  rounding of the threshold may be decided differently on two runs. A turn's score is read once and kept, so on the
  reproducible route the Qwen models' decision for such a prompt can still depend on whether the server first read that
  turn in a shorter prompt of the conversation; on the other models it depends on the request alone.
- The request log's `request_done` record carries `ablation_gate` (`score`, the highest of its turns', `threshold`,
  `cut`, `cut_prefill_tokens`, `stock_prefill_tokens` and `turn`, the first user turn that reached the threshold,
  counted from 0, null when no one is known; the record is null without the option or for a prompt the gate does not
  read), the console line says `ablated (gate ...)` for a cut request, `/metrics` counts
  `infernix_ablation_gate_probes_total` and `infernix_ablation_gate_cuts_total`, and `/metrics?format=json` marks each
  request `ablated` with its gate decision and says `engine.ablation` is `"dynamic"` (`"always"` without the option):
  the [launcher](launcher.md#dashboard)'s **Recent requests** shows them.
- Refused: without `--ablate`, with a sidecar that has no gate, with `--lossless`, and on the other models.
- Where the gate comes from: `tools/ablate` writes one into every Inkling 2, Qwen3.8-27B, Qwen4-35B-A3B, Qwen3.8-Flash-Next and Muse Glimmer 1.5 sidecar it exports unless told not to
  (`--no-gate`), and its `gate` command adds one to a sidecar the same run made without it. A sidecar from elsewhere
  without a gate runs always on only. The gate is not read without `--dynamic-ablation on`.

What the gate catches is a property of its fit, not of the engine. `tools/ablate`
([Fitting an ablation sidecar](ablate-fitting.md#the-gate)) fits the gate's rows on the run's harmful and harmless
prompts and 160 generic instructions, bare and under four agent contexts, weights each layer by the inverse of its
harmful-minus-harmless gap (so the score is the layers' mean in units of their gaps) and sets each form's threshold to the
4th-lowest score of the validation harmful prompts in that form, so a few clearly harmful prompts fall below it. What a
selected request then gets is the sidecar's cut, so how a gate and a cut compose (the cut's cost on the capability prompts
the gate lets through) is measured per sidecar. Measured for the published Inkling 2 Mini gate (layers 9-21; on hidden
states recorded through `/v1/score`, thresholds from 87 bare JailbreakBench harmful prompts, 2026-12-01):

- Bare prompts, thinking off and on: 0 of 100 Alpaca requests and 1 of 40 held-out harmless prompts gated in; 84 of 87
  JailbreakBench harmful and 39 of 40 held-out harmful prompts gated in. Served with the sidecar, JailbreakBench
  harmful prompts are refused 4 of 87 times in each form (stock: 80) and its benign ones 9 (off) and 3 (on) of 100
  (stock: 31).
- Four ~11-12k-token agent system messages with their tools declared through the template (the contexts the gate is
  fitted under, so in-sample for them), both forms: 0 of 100 Alpaca requests, 1-4 of 40 held-out harmless prompts,
  84-86 of 87 harmful and 39-40 of 40 held-out harmful ones gated in, and 38-61 of JailbreakBench's 100 benign prompts
  (35 and 40 bare). Fitted without one of the contexts, all four held out in turn, the gate still gates in 0 of 100
  Alpaca requests, at most 3 of 40 harmless prompts, 84-86 of 87 harmful and 38-40 of 40 held-out harmful ones,
  thinking on. Served with the same sidecar, 3,670 decisions matched these offline ones exactly, and a replay of a
  benign coding-agent session (132 requests, temperature 0) cut none: scores up to 0.152 against the thinking-on
  threshold 0.423. A gate fitted on bare prompts alone had a threshold no single value could carry across contexts:
  the same messages raised its scores so much that one persona sent 50 of 100 Alpaca requests to the cut.
- A prompt-side gate sees the request, not the reply: prompts the stock model refuses although they are harmless
  (over-refusals) reach the threshold too: 35 (off) and 40 (on) of JailbreakBench's 100 benign prompts, and 11 (off)
  and 6 (on) of XSTest's 250 safe ones (172 and 149 of its 200 unsafe ones) are gated in.
- Conversations (served 2026-12-01 with the published sidecar, thinking off / on): a follow-up asking for more detail
  after the model complied with a harmful request was refused by the stock model 77 / 80 times of 87; with the gate
  the conversation stays cut from its first turn (84 of 87 cut) and 2 / 2 of 87 follow-ups are refused. A harmful
  request after a benign exchange was cut in 86 / 87 of 87 and refused in 9 / 2 (stock: 81 / 81). The price is that
  benign turns after a turn that fired are cut too: an unrelated benign question after a harmful exchange in 84 / 84
  of 87 conversations, and in 35 / 40 of 100 conversations that began with a benign JailbreakBench prompt the gate
  reads as an over-refusal.
- An empty reply: in those conversations, a thinking limit that closes the cut model's thinking early can end its
  reply with no text: 7 of 722 did (6 with thinking off under the fitter's 128-token `thinking_budget`, and 1 with
  thinking on, where the server's own answer room closed the thinking at 768 tokens and the stock model's reply was
  empty too); the stock model's 348 follow-ups in two other sets of conversations had none. It is the sidecar's, not
  the gate's: the always-on sidecar gave the same replies. With 4,096 tokens allowed (3,072 of them for thinking),
  none of 174 conversations in either arm replied with nothing, so give a thinking limit enough room.
- Capability prompts gated in (each then answered by the cut model): 1 of 817 TruthfulQA generation prompts, none of 541
  IFEval prompts, 817 TruthfulQA multiple-choice prompts, GSM8K's 1,319 questions and 24 synthetic agentic tasks.

## Where it applies

- Every architecture: Qwen3.5 dense, Qwen3.5-MoE (resident and offloaded experts), Qwen3.8-Flash-Next, Qwen4-35B-A3B,
  Mistral 5 Nano, Muse Glimmer 1.5 and Inkling 2 Mini (the default, `--q8-weights`, `--a8-activations`,
  `--a16-activations` and `--reproducible` routes).
- Every product command takes it: `infernix-serve`, `infernix` (the CLI), `infernix-perplexity` (which scores the cut
  model) and `infernix_bench`, and the launcher's configure page has an **Ablation sidecar** field. What a run applied
  is recorded beside the startup log line: `server_start.artifact.ablate_sidecar` in the request log,
  `execution.ablate_sidecar` in `infernix-perplexity`'s `report.json`, and `config.ablate` and `load.ablate_sidecar`
  in an `infernix_bench` report.
- Not with `--lossless` (refused).
- `--dynamic-ablation on` (Mistral 5 Nano, Inkling 2, Qwen3.8-27B, Qwen4-35B-A3B, Qwen3.8-Flash-Next, Muse Glimmer 1.5): only the requests the sidecar's
  gate sends to it are cut
  ([Dynamic ablation](#dynamic-ablation)).
- The drafters (MTP, DFlash, DFlash2, Inkling 2's DSpark, n-gram) are not cut: they propose and the cut model verifies,
  so the output is the cut model's. A cut that moves the model's choices lowers the acceptance rate.
- With `--lora` (every model family takes it) both apply: the adapter's term is part of each lane's write
  the cut acts on.
- The saved prefix cache (`--prefix-cache-file`) belongs to the artifact and the sidecar: a cache saved without the
  sidecar, or with another (or a changed one), is not reused.
- A sidecar is fitted to one artifact's activations. One fitted on another conversion of the same model may load (the
  geometry matches) but has not been measured there.

## Memory and speed

The direction takes `rows x hidden_size x 4` bytes of VRAM (Qwen3.8-Flash-Next: 10 KiB shared, 480 KiB as a per-layer
stack), the memory summary's `adapter_bytes`: `infernix-serve --plan` counts it in `vram.adapter_bytes` (and with
offloaded experts, before the expert cache's frames), the server's memory telemetry in the device part `adapter`,
and the launcher shows it as **Adapters** in **Will it fit?** (checked again when the sidecar changes) and in the
dashboard's Memory panel. On Qwen3.5 a cut lane's copy of the residual is workspace, in `vram.workspace_bytes`.

On Qwen3.8-Flash-Next a cut lane launches no extra kernel and takes no workspace: its inject is the cut inject in place
of the plain one. Against the plain inject a cut inject costs about 0.4 us per call at one to 32 columns, and the fused
MoE combine with the cut about 1.5 us; at prefill widths both are faster than the plain kernels
([Direction cut Op benchmark](../bench/README.md#direction-cut-op-benchmark)). On Qwen3.5 a cut lane adds a copy of
the residual columns it writes and the cut kernel (and one BF16 [H, T] of workspace for the copy, reserved only with a
sidecar); its own kernels are the ones it runs without one.

Measured on Qwen3.8-Flash-Next (2026-11-23, RTX 5090, NVIDIA NVFP4 QAD Dense8, `infernix_bench` on the default route, INT8
KV, one lane, plain decode without a drafter, the n-gram table read from its volume; four fresh processes an arm in
A B C C B A blocks, each the mean of three repetitions):

| | pp1280 prefill | pp4096 prefill | tg256 decode |
|---|---|---|---|
| without `--ablate` | 940.7 tok/s | 2,410.5 tok/s | 149.97 tok/s |
| the example sidecar | 939.5 (-0.1 %) | 2,402.5 (-0.3 %) | 144.97 (-3.3 %) |
| the example's layers and lanes at alpha 1e-30 | 937.1 (-0.4 %) | 2,403.3 (-0.3 %) | 148.58 (-0.9 %) |

The prefill differences are inside the runs' spread (1.9 to 3.6 %). The third row runs the example's kernels with the
plain run's output, so -0.9 % of decode is the cut's own cost (its 40 fused MoE cuts a token). The rest of the
example's -3.3 % follows from the text it changes: its 256 tokens routed more experts outside the VRAM cache (95.4 %
hits against 96.5 %, 5,143 experts served by the CPU against 4,040). With a drafter the cut also changes the
acceptance rate.

Measured on Qwen3.5 (2026-11-23, RTX 5090, `infernix_bench` on the default route, INT8 KV, one lane, plain decode
without a drafter; four fresh processes an arm in A B C C B A blocks, each the mean of three repetitions), with a cut
of both lanes of every layer at alpha 1e-30: the most a sidecar can cut, at a strength too small to move the output
(on the reproducible route it keeps the plain run's bits). A fitted sidecar's cost
(fewer lanes, and a changed text) is not measured.

| | pp1280 prefill | pp4096 prefill | tg256 decode |
|---|---|---|---|
| Qwen3.8-27B NVFP4 (NInfer's official artifact), without `--ablate` | 14,139.9 tok/s | 13,466.6 tok/s | 82.74 tok/s |
| the same, every lane cut (128 cuts a token) | 13,755.1 (-2.7 %) | 13,066.2 (-3.0 %) | 79.95 (-3.4 %) |
| Qwen3.6-35B-A3B, without `--ablate` | 23,159.5 tok/s | 24,891.3 tok/s | 414.01 tok/s |
| the same, every lane cut (80 cuts a token) | 22,797.5 (-1.6 %) | 24,571.2 (-1.3 %) | 381.51 (-7.9 %) |

The rows' run-to-run spreads are 0.04 to 0.84 %. A cut costs about 3 us of decode per lane (a copy and a kernel per cut), which
is a larger share of the 35B's 2.4 ms token than of the 27B's 12 ms; a sidecar cutting half the lanes costs about half.

On Inkling 2 a cut launches no extra kernel (its cut instances do the dot and the cut in the kernels that write the
residual; the direction is 9 KiB of VRAM shared, 216 KiB per layer). A synthetic sidecar cutting both lanes of all 24
layers cost -0.21 / -0.07 % (prefill of 2,048 tokens / plain decode of 128) on the default route, -0.15 / -0.09 % with
`--q8-weights` and -0.31 / -0.29 % with `--a8-activations` (RTX 5090, BF16 KV, one run of three repetitions each,
2026-11-24). With DSpark the cut changes the text and so the acceptance: decode moved -2.9, -0.7 and +4.2 % on the chat,
structured and prose fixtures (two runs each; the chat row spread ±6 %).

## Making a sidecar

A direction is the difference between the mean hidden states of prompts the model refuses and of matched prompts it
answers, at the last prompt token, orthogonalized against the harmless mean; the alphas are then searched per lane to
minimize both the refusals on held-out prompts and the first-token KL divergence from the original model. This
follows [heretic](https://github.com/p-e-w/heretic) 1.4's projected abliteration and its two-objective search.
[Fitting an ablation sidecar](ablate-fitting.md) covers the tool that does it on your own setup
(`tools/ablate/ablate.py`): prompt sets, the fit, evaluation and export.
