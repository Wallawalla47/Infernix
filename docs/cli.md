# Infernix CLI

`build/apps/infernix` runs one request against one v3 `.infernix` (or `.ninfer`) artifact. Build Infernix and
download an artifact using the [project README](../README.md) before following this guide.

The examples use Qwen3.8-27B NVFP4 with FP8 KV storage.

## Mistral 5 Nano text generation

After [converting the Nano checkpoint](weight-conversion.md#start-with-an-official-recipe),
use the plain text route:

```bash
./build/apps/infernix models/mistral5-nano.infernix \
  --prompt "Name the capital of France." --max-context 8192 --max-new 64
```

`--weights` says which dense matrices run in 8 bits. The artifact stores
them as published and the engine converts them while loading:

| `--weights` | In 8 bits (Q8) | In 16 bits |
| --- | --- | --- |
| `dense8` (the default) | attention, feed-forward, recurrent (GDP) and expert in/out projections, output head | routers and small gates |
| `mixed8` | attention and feed-forward, which the checkpoint trained for 8 bits | the rest |
| `exact` | nothing | everything, as published |

The large 16-bit matrices that decode faster that way are packed without
loss to about 12 bits a value. Every set keeps the published MXFP4 routed
experts. `--reference` and `--a8-activations` use `mixed8` if you choose
none, with the checkpoint's own MXFP8 scales, and `--lossless` uses
`exact`.
The full embedding and expert banks use about 46.12 GiB of page-locked
system memory plus staging and the RAM reserve. See [perplexity](perplexity.md)
for offline scoring.

With a context of at least 4,096 tokens,
generation uses a 4,096-token prefill chunk, and with INT8 KV up to
16,384 tokens (at most the context). Several lanes take more than 4,096
where the expert cache can lend the workspace. The planner steps down
when the workspace would crowd out the KV pool and expert cache. Smaller
contexts and `fp8-blocked` KV use up to 128 tokens by default. Set
`--prefill-chunk` to override the selection, up to 4,096, or up to
16,384 with INT8 KV. Larger chunks increase workspace and may reduce the
expert cache.

The startup log reports how many BF16 parameters were converted to Q8 with
an FP16 scale per 32 values, and how many to MXFP8 with checkpoint scales.
It gives the Q8 head separately, both payload sizes and wall time for the
conversion, including reading and transferring those matrices.

Generation defaults to 16-bit activations and FP32 logits.
For the experimental Blackwell arithmetic comparison, use
`--a8-activations`. Checkpoint-scaled dense projections and the
routed experts then use MXFP8 inputs in prefill and decode.
With `--weights exact` the dense weights stay BF16, so only the
experts use MXFP8 inputs. The GDP, latent projections, vocabulary
head and drafter retain their own formats. Misses the CPU serves round
their inputs the same way. This option disables automatic drafting. Select
`--spec mtp --draft-tokens 1` explicitly to measure the combination.
It can change generated tokens and is incompatible with `--a16-activations`,
`--reproducible`, `--lossless` and `--reference`. Quality and
performance qualification are in progress.
For comparisons, `--logits-dtype bf16` rounds each vocabulary score
before selection, sampling, verification and scoring. This includes
the draft head. The lossless and design routes round exact head sums
directly to BF16. The ordinary route rounds FP32 head sums to BF16.
Readouts and captured logits return those rounded values as FP32.
The engine captures
CUDA graphs for target decode and combined MTP proposal and verification
at startup. Prompt, sampling and commit steps run eagerly. Use `--no-cuda-graph`
for eager execution throughout. Scoring and exact arithmetic use eager
execution regardless of this setting.
Generation uses spare VRAM after KV allocation for a process-local cache
of routed experts. Each GPU frame holds one 3,342,336-byte MXFP4 record.
The engine fixes the frame budget at startup. It keeps the full banks
in pinned memory when they fit. With less memory or an explicit
`--expert-ram-mib` cap it can load individual records from the
artifact on demand. `--expert-pin-mib` limits the pinned share.
The tier needs pinned slots for reads, demotions and staging even
at the smallest setting. Check the plan for a particular budget.
Scoring uses the same storage choices with no VRAM expert frames.
For generation with automatic RAM sizing, `--expert-ram-layout exclusive`
reduces duplication between VRAM and RAM, keeping space for copies
needed during frame loans. The default is `full`.
Use `python -m tools.flash_next.expert_stripe ARTIFACT FILE`
to place a copy of each routed record's tail on a second drive.
Check it with the same command plus `--verify` before specifying
`--expert-stripe FILE`. The stripe must match the artifact.
The one-shot CLI disables prefix reuse. [Serving](serving.md#start-the-server)
can reuse prompts across requests and save the prefix cache across restarts.
The CLI and server default to `<artifact>.expert-state` for warm starts.
The file holds expert popularity and resident IDs. The engine always loads
the actual records from the artifact. With a missing or incompatible file,
Nano uses a built-in ranking of its 28 expert layers. It requests
all frames for the exclusive layout and half of them otherwise. This adds startup transfers to reduce first-prompt
misses. A run that routed tokens saves updated ranks
at shutdown and after ten minutes between requests. `--expert-state off`
disables both startup sources and saving. Use it for cold measurements.
During ordinary generation, a CPU team computes some decode misses
directly from the pinned MXFP4 records. It uses the same A16 expert
arithmetic as the GPU. The engine measures CPU throughput and PCIe
bandwidth to split the work and can reuse CPU rates saved beside
the expert state in `<expert state>.cpu-rates`. State off also disables
rate persistence. Scoring, lossless and reference runs stay on the GPU.
[LoRA adapters](lora.md) and [ablation sidecars](ablate.md) apply at runtime.

For experimental image input, include the Pixtral component at conversion
and start generation with `--vision`. Each image uses 28×28-pixel cells
up to 55 per side, plus a break or end token per row. Set
`--vision-max-merged` to lower the cell budget per image. `--vision-offload auto`
and `on` keep about 3.11 GiB of additional weights pinned in RAM.
The encoder shares the text workspace between rounds and can temporarily
borrow expert frames for larger images. Use `off` to keep these weights
on the GPU. Image input supports plain and MTP generation. Video,
offline scoring, `--lossless` and `--reference` take no images on Nano.
Image-conditioned quality against the reference is still being evaluated.

For arithmetic checks the experimental text route accepts
`--lossless --kv-dtype bf16 --spec off`. It uses the stored weights
and BF16 for both keys and values. Omit `--weights` or select
`--weights exact`. Explicit `dense8` and `mixed8` are rejected.
See [the operation definitions and qualification status](maintainer/lossless-route.md#2d-mistral-5-nano-operations-mistrallarge5forcausallm-draft-2026-12-18).

For the experimental Mistral fork comparison, use `--reference --weights mixed8
--reference-experts bf16 --kv-dtype bf16 --spec off`. This enables MXFP8
activation quantization on checkpoint-scaled dense matrices and keeps
the routed expert inputs in BF16. Omitting `--reference-experts` instead
uses MXFP8 for routed inputs too. The two settings model different GPU
implementations. The reference route is available in the CLI and offline
scoring. Omitting `--kv-dtype` with `--reference` selects `fp8-blocked`.
This stores unrotated K and V in E4M3FN with four FP32 power-of-two
scales per token. Explicit `bf16` keeps both K and V in BF16 for the
reference. The ordinary `fp8` codec is a separate format.

`--spec auto` drafts with the bundled MTP component on one to four
lanes with INT8 KV and a bundled Q2 drafter. It
stays plain with more lanes and in every other profile.
`--spec mtp --draft-tokens auto` asks for the same drafting elsewhere.

With `--draft-tokens auto` a round of one request makes two drafts, and
a third if the drafter was confident enough in those. It verifies the
leading ones that raise the expected tokens per millisecond. Rounds of
two to four requests verify one draft each. Larger rounds run plain.
The choice never changes a token.
`--draft-tokens N` makes and verifies N drafts every round, one to
seven, with one to eight lanes. All eight Nano KV formats apply to the
target. The draft cache stays in BF16. With an artifact converted with
`--proposal`, add `--lm-head-draft` to use the indexed Q4 proposal
head. The confidence cut then uses probabilities over just the
shortlist. Verification, corrections and bonuses still use the full
vocabulary and original sampling settings. Use `--no-lm-head-draft`
for the full-head control. With FP32 logits and no
confidence cut, automatic lengths use the 131072-row indexed proposal
when the artifact has one. Use `--spec off` for plain decoding.

With explicit MTP, `--spec-min-p P` stops a one-request chain before
the first greedy proposal with softmax probability below P. A first
proposal below P gives one ordinary target step. Each probability
check waits for the device, even with target graphs. The default
of zero keeps proposal and verification together in one graph.
Multiple active rows run without this cut, each with its own draft
depth. Grammar rows draft too. Forced-token constraints use plain
steps.

`--spec auto` also copies up to seven tokens a round from the request's
own text, in rounds of one request. Beside one draft a round, copies
made decoding 50-88 % faster on two prompts that reprint a file and
between 1.7 % slower and 2.7 % faster on five others. `--ngram-draft-tokens 0` turns copies off, and
1-15 turns them on elsewhere. Fifteen changed three edits of files by -5 to +8 % against seven and made the answers
after them 0.7 % slower, so seven stay the automatic choice. The tokens stay plain decoding's.
`--ngram-tree-nodes` and `--draft-tree-nodes` verify trees of copies
or MTP drafts. Neither beat the default in the same measurements.

The Nano preset samples at temperature 1 over all
tokens with min-p 0.005 and top-p 1. With `--top-k 0`, min-p and
top-p filter the whole vocabulary during ordinary and MTP draws.
This corrects an earlier top-20 cap and can change seeded outputs.
The reproducible sampler uses
position-keyed Gumbel draws, which
can change sampled text from earlier development builds.

## Text input

```bash
./build/apps/infernix models/qwen3_8_27b_nvfp4.ninfer \
  --prompt "Summarize the difference between prefill and decode." \
  --max-context 32768 \
  --max-new 8192 \
  --kv-dtype fp8 \
  --spec mtp --draft-tokens 3 \
  --lm-head-draft
```

Exactly one of `--prompt` and `--messages` is required. The CLI normally omits `--kv-capacity`, so
the shared Main Text KV pool follows the example's 32,768-token `--max-context`.

Answer content is streamed to stdout, ended by one newline if it lacks one. When the model makes tool
calls (tools supplied in `--messages`), each completed call follows the content as one JSON line on
stdout, `{"type":"function","function":{"name":"...","arguments":"<arguments JSON as a string>"}}`
(the OpenAI chat shape without an id, which `tool_calls` in `--messages` accepts); the CLI executes no
tool, and a call cut by the output limit or the context is not written. If writing to stdout fails
(a full disk, a closed pipe) the generation stops and the CLI exits 1 with an error on stderr. On a terminal the
control characters of the model's text (escape sequences' `ESC`, the bell, a carriage return and the rest of
U+0000-U+001F, U+007F and U+0080-U+009F, newlines and tabs aside) are not written, so that a reply cannot clear the
screen, retitle the window or set the clipboard; a file, a pipe and `--raw-output` get the bytes as they are.
Human-readable startup milestones and runtime errors are
written to stderr without service timestamps. Reasoning and the CLI result report (timings,
throughput, GPU memory, token IDs when requested, and speculative-decoding statistics) also use
stderr as unprefixed product output, so stdout can be redirected independently. On a terminal,
weight materialization is one transient progress line followed by a compact Engine-ready summary.
Redirected stderr contains persistent readable progress for long loads and no carriage returns or
ANSI escapes. `--log-level debug` exposes every startup phase and the engine detail that normal
output leaves out (the same split as [Serve's](serving.md#server-options)). FFmpeg's media-decoding messages are
records prefixed `media |`: FFmpeg errors are warnings and everything milder is `debug`. Option and
local prompt/message input failures remain direct command diagnostics:

```bash
./build/apps/infernix models/qwen3_8_27b_nvfp4.ninfer \
  --prompt "Return one sentence." \
  --max-context 4096 \
  --max-new 64 \
  --kv-dtype fp8 \
  > answer.txt 2> run.log
```

`--chat-template FILE` overrides the artifact's built-in template with a local Jinja file.
Changes to the file take effect after restarting Infernix:

```bash
./build/apps/infernix models/qwen3_8_27b.ninfer \
  --chat-template tools/chat_templates/qwen3_8.jinja --prompt "Hello"
```

`--grammar-file FILE` constrains the answer with a GBNF grammar whose entry rule is `root`:

```bash
printf 'root ::= "yes" | "no"\n' > answer.gbnf
./build/apps/infernix models/qwen3_8_27b_nvfp4.ninfer \
  --prompt "Is 17 prime?" --no-thinking --grammar-file answer.gbnf --max-new 64
```

`--choice TEXT` selects a literal candidate; repeat the flag to supply the candidate set.
`--regex PATTERN` constrains the complete answer to a regular expression:

```bash
./build/apps/infernix models/qwen3_8_27b_nvfp4.ninfer \
  --prompt "Classify this review: the service was excellent." --no-thinking \
  --choice positive --choice neutral --choice negative

./build/apps/infernix models/qwen3_8_27b_nvfp4.ninfer \
  --prompt "Return ticket TASK-0042." --no-thinking --regex '(BUG|TASK)-[0-9]{4}'
```

Candidates preserve exact text; `--choice ''` explicitly permits empty content. `--regex ''`
permits only empty content. See the [language contract](maintainer/constrained-decoding.md#41-gbnf--regex--choice)
for supported regex syntax.

`--json-object` constrains the answer to a JSON object. `--json-schema-file FILE` applies a JSON
Schema. All output constraint options are mutually exclusive:

```bash
printf '%s\n' '{"type":"object","properties":{"answer":{"type":"integer"}},"required":["answer"],"additionalProperties":false}' > answer.schema.json
./build/apps/infernix models/qwen3_8_27b_nvfp4.ninfer \
  --prompt "Return the answer to 6 times 7 as JSON." --no-thinking \
  --json-schema-file answer.schema.json --max-new 64
```

GBNF supports recursive rules, Unicode character classes and repetition. All constraint modes work with
ordinary decoding, MTP, DFlash and DFlash2, and on Qwen3.8-Flash-Next with its MTP and n-gram
copy rounds. Thinking may precede the constrained answer; an output
limit or cancellation can leave it incomplete. JSON modes can accompany tools supplied in messages:
the answer is either JSON or a tool-call sequence. GBNF, choice and regex require no active tools.
Constraints reject custom stops and `--raw-output`. JSON keeps the declared property order, with whitespace only in runs
of at most 32 characters. Describe
the desired content in the prompt; the schema is not added to it automatically. See the
[supported schema subset](maintainer/constrained-decoding.md#42-the-json-and-schema-execution-contract).

Omitted thinking and effort options use the selected template's defaults. `--no-thinking` or
`--reasoning-effort none` requests disabled thinking; other effort values cannot be combined with
`--no-thinking`. The template interprets the selected effort; a value the template rejects renders
as the nearest one it accepts (see [serving](serving.md)). `--greedy` selects exact argmax
decoding independently.

`--thinking-budget N` places a positive upper bound on accepted model-origin tokens while the
new-turn Qwen thinking block remains open. If the model has not emitted `</think>` at that exact
boundary, Engine appends [Qwen's canonical early-close guidance](https://github.com/QwenLM/Qwen3/blob/main/docs/source/getting_started/thinking_budget.md)
and `</think>` to the same resident sequence without sampling, publishes the guidance through the
reasoning stream, then resumes ordinary generation from the updated context. A natural thinking
close, stop condition, cancellation, or total output/context limit at the boundary takes priority
and suppresses this insertion. On a Qwen model the option cannot be combined with `--no-thinking`
(refused once the prompt is prepared); on Inkling 2, whose `--no-thinking` renders its lowest effort
and may still think, the budget caps that thinking ([Inkling 2 Mini](inkling2-mini.md)). It can be
combined with `--reasoning-effort`.

`--reasoning-loop off|stop|conclude` (default `off`) ends the reply (`stop`) or closes the thinking
with the same control span and lets the model answer (`conclude`) when the open thinking keeps
repeating whole passages: every 512 thinking tokens, 25 % of the last 2,000 words inside a 12-word
passage seen three times, or, with every run of digits folded to one (a line rewritten with only a
number changing), 50 % inside one seen 32 times. The check and its limits are described in
[serving](serving.md), under `--reasoning-loop`.

`--max-new` counts every committed generated token, including internally inserted control tokens.
When the effective output capacity extends beyond the thinking budget, it must have room for the
complete tokenizer-derived control suffix plus one post-close model token; an undersized request is
rejected rather than truncating the suffix. Normal output sends the inserted guidance to stderr as
reasoning. `--print-token-ids` includes the inserted IDs, while `--raw-output` preserves the raw
control representation.

For example, this allows at most 512 model-origin thinking tokens while retaining enough total
output capacity for the inserted suffix and the answer:

```bash
./build/apps/infernix models/qwen3_8_27b_nvfp4.ninfer \
  --prompt "Explain speculative decoding, then give a concise conclusion." \
  --max-context 4096 \
  --max-new 1024 \
  --thinking-budget 512 \
  --kv-dtype fp8 \
  --spec mtp --draft-tokens 3 \
  --lm-head-draft
```

## Startup memory profile

GPU residency is frozen when the Engine starts:

- `--spec off` omits MTP/DFlash/DFlash2 weights and state and the optimized proposal head (no `--spec` is `--spec auto`);
- `--spec mtp`, `--spec dflash` (35B-A3B), and `--spec dflash2` (Qwen3.8-27B; Qwen3.8-Flash-Next
  with its companion artifact, `--draft-model`) load only the selected speculative backend, and
  `--spec auto` only the one it chooses;
- a speculative backend with the full proposal head omits the optimized proposal head;
- Vision is disabled by default, omitting its weights and Vision-specific unified-workspace extent;
- `--vision` loads the weights, expands the one Program workspace for Vision encode/handoff, and
  enables image/video input.
- the one-request CLI disables the prefix cache, so it reserves no Device snapshot StateImage
  and no Host tier.

The complete `.ninfer` inventory is still validated. These choices are not lazy loading: an Engine
started without Vision rejects media and cannot enable Vision later. DFlash/DFlash2 and Vision may
be enabled together; these backends apply to generated-text decode after multimodal prefill and does not
accelerate Vision encode. `--spec off` without Vision produces the smallest resident profile.

## Structured messages

`--messages` accepts either a non-empty JSON message array or an object containing `messages`
and an optional `tools` array.

```json
[
  {
    "role": "system",
    "content": "Answer concisely."
  },
  {
    "role": "user",
    "content": [
      {
        "type": "image",
        "image": "examples/cli/media/visual_chart.png"
      },
      {
        "type": "text",
        "text": "Describe the chart."
      }
    ]
  }
]
```

Run message files from the repository root when they contain repository-relative media paths:

```bash
./build/apps/infernix models/qwen3_8_27b_nvfp4.ninfer \
  --messages examples/cli/messages/image_chart.json \
  --max-context 8192 \
  --max-new 128 \
  --kv-dtype fp8 \
  --vision \
  --spec mtp --draft-tokens 3 \
  --lm-head-draft
```

Supported roles are `system`, `developer`, `user`, `assistant`, and `tool`.
The selected template formats these roles. The maintained Qwen templates keep system/developer
messages at their input positions. Where the selected template cannot render one of them at its
position, Infernix lowers that turn's role instead of failing (a later system or developer message
to `user`, a leading developer message to `system`, never a leading system message), keeping the
text, the turn count and the positions, and it states the lowering once at startup. A template that
refuses a system turn at every position states its own rule about instructions, and the request
fails as that template asks. `--chat-template tools/chat_templates/qwen3_8.jinja` renders every turn
under its real role.

Message content may be a string or an ordered array containing:

| Content type | Source field | Accepted source |
|---|---|---|
| text | `text` | string |
| image / image_url | `image` or `image_url` | local path, HTTP(S) URL, or base64 data URI |
| video / video_url | `video` or `video_url` | local path, HTTP(S) URL, or base64 data URI |

`image_url` and `video_url` may be strings or objects containing a string `url`; an `image_url`
object's `detail` is applied as `infernix-serve` applies it (`low` scales the longest side to 512
pixels before the model's own resize; `auto` and `high` keep the native geometry; another value is
refused). A local path may be given as a `file:` URI (`file:///dir/file`, `file:/dir/file`, or with
a `localhost` authority in any letter case). A part's `type`,
when given, must match its source field, and a part carrying the fields of two kinds (a `text`
caption beside an `image`) is refused rather than sent without its media. The file is one JSON
value: a second value or trailing text after it is an error.

Assistant history may include `reasoning_content` and `tool_calls`. A tool result uses role `tool`
and a non-empty `tool_call_id` naming one of the calls of the assistant message before it (each
call at most once). The results of one assistant message's parallel calls are put in the calls'
order, as `infernix-serve` does; they must answer a prefix of those calls (a run that skips an earlier
call is refused), so results after several calls need a different `id` on each call.

See [`examples/cli/`](../examples/cli/) for committed text, image, video, mixed-media, thinking,
long-decode, and long-context inputs.

## Recommended settings per model

Each model's recommended settings (each with `--kv-dtype int8` unless its row says otherwise; the
drafter flags are the fastest measured overall, and `auto` picks the draft length):

| Model | Drafting | What `--draft-tokens auto` does there |
|---|---|---|
| Qwen3.8-Flash-Next, every conversion | `--spec dflash2 --draft-model Qwen3.8-Flash-Next-DFlash2-Infernix.infernix --draft-tokens auto` (the full head, which a start takes without `--lm-head-draft`: the proposal head was level or slower on chat prompts), plus `--ngram-volume` (the conversion's own, NVIDIA FP4-Local's for Huihui's FP4-Local, or the FP8 volume, [models](../README.md#qwen38-flash-next)) and, on Windows, `--vram-past-budget` | verifies the drafts of a 7-token block that their calibrated probabilities make worthwhile; without the drafter, `--spec mtp --draft-tokens auto --lm-head-draft` (0-7 drafts a round, about 10 % slower) |
| Qwen3.8-27B NVFP4 (NVIDIA, Quasar, Uncensored, Swift, NInfer's nvfp4) | `--spec dflash2 --draft-tokens auto --ngram-draft-tokens auto` (its screened full head: 1.7-1.8 % faster than `--lm-head-draft` over one to eight requests on NVIDIA's NVFP4 and NVFP4-QAD, since 2026-11-27); for long agent and coding sessions, `--spec dspine --draft-model Qwen3.8-27B-DSpine-b16-Infernix.infernix --draft-tokens auto --ngram-draft-tokens auto` ([drafter](../README.md#qwen38-27b)) | a 15-draft block verified at the width its probabilities favour (batched rounds: 7), n-gram copies of up to 63 tokens. DSpine (measured on NVIDIA's NVFP4 and NVFP4-QAD): at one request 12-17 % faster on code and 0-4 % on sampled docs, at two to eight 2-8 % on code and −2 to +10 % on sampled docs, but 5-6 % slower on short chats |
| Qwen3.8-27B groupwise (NInfer's `Qwen3.8-27B-NInfer`) | `--spec dflash2 --draft-tokens auto --lm-head-draft` | 7 drafts every round (its per-round policies were no faster); at one request 54 % faster than MTP's 3 on code, 40 % on docs |
| Qwen4-35B-A3B (NVFP4 Dense8 and bit-exact, and FP8) | `--spec dflash2 --draft-tokens auto --lm-head-draft --ngram-draft-tokens auto` (the bundled DFlash2 drafter; `auto` takes both) | verifies the drafts of a 7-token block that their calibrated probabilities make worthwhile, at this model's own costs (a verified draft about 0.09 of a plain round, 0.12 on the FP8 artifact unless some of its experts are read from the SSD). Greedy on three prompts (Dense8, INT8 KV, 2026-12-04): 797-974 tok/s (with Flash-Next's draft costs 723-939, fixed 7 drafts 738-961) against plain 263-273 and MTP 409-457; `--lm-head-draft` against the full head -3 to +11 % |
| Qwen3.6-35B-A3B | `--spec mtp --draft-tokens auto --lm-head-draft` | the per-round MTP length, 1-5 (DFlash `auto` is faster only on code at one request) |
| Qwen3.6-27B (NVFP4, groupwise) | `--spec mtp --draft-tokens auto --lm-head-draft` | the per-round MTP length where its configuration registers `adaptive-mtp` (startup reports it), else 3 every round |
| Ornith-1.5-122B (and its UNCENSORED conversion) | `--spec mtp --draft-tokens auto` | 2 confidence-gated drafts: 14 % faster than plain decode at one request, about 6 % slower while two decode together; DFlash2's `auto` decodes plain |
| Inkling 2 Mini | `--spec dspark --draft-tokens auto --lm-head-draft`; for short prompts, with the [DFlash2 companion](inkling2-mini.md#dflash2-drafting) downloaded from the artifact repository's `drafter` folder, `--spec dflash2 --draft-model drafter\Inkling-2-Mini-DFlash2-NVFP4-MLP-Infernix.infernix --draft-tokens auto` (the whole head: the shortlist is faster in English but 24 % slower on a translation) | the calibrated number of drafts, up to 7; requests decoding together draft together, the round's drafts shared out by how likely each request's are to be accepted. DFlash2 ran 15-27 % faster than DSpark one request at a time on short prompts and 16-19 % at four and eight requests, but 7 % slower on a 122K-token prefix and 2.4 % slower over the agentic replay (wall time, three seeds) |
| Muse Glimmer 1.5 30B | `--spec dflash2 --draft-tokens auto --ngram-draft-tokens auto` (without copies for more than four requests at once) | verifies 3 to 15 of the drafter's tokens, the number that promises the most tokens a second from their probabilities and the measured round times, and drafts nothing while plain rounds are faster ([guide](muse-glimmer.md#run)) |
| Mistral 5 Nano | `--spec auto` (the default: the bundled MTP and copies of up to seven tokens, on one to four lanes) | at one request two drafts a round, then a third when the drafter is confident |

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
`--spec dspine`, and Qwen4-35B-A3B's DSpine2 only where `--draft-model` names its artifact (`auto` then takes it). On
Flash-Next that is
DFlash2 when `--draft-model` names its drafter or the drafter's companion artifact is the only one in the model's
folder, else MTP; without a drafter, and on `--lossless`, they decode plain. `--spec off` decodes plain;
`--draft-model` is still given where the table lists it; copies come with `--spec auto` ([where](ngram.md#automatic-window)). Without `--lm-head-draft` or `--no-lm-head-draft` the server and `infernix` draft from the head measured fastest for the artifact's drafter and report it in `Engine::options()`: the proposal head wherever the artifact carries one and the drafter takes it, except the Qwen3.8-27B FP8 and NVFP4 heads under DFlash2 (their screened full head, 1.7-1.8 % faster), Qwen3.8-Flash-Next and Inkling 2 under DFlash2 (the full head: over chat prompts on 2026-12-13 Flash-Next's proposal head was 0.8 % slower on Dense8 and level on FP4-Local and IQ3_S, and Inkling's shortlist 1.2 % slower, 1-5.4 % faster in English but 24 % slower on a translation, whose French, German and Spanish words lie mostly outside it), DSpine and DSpine2 (the full head: DSpine2's proposal head was 1-3 % faster greedy on short prompts but 1-8 % slower after long ones,
2026-12-19) and the Qwen3.5-122B-A10B (its MTP rounds gained nothing). `--lm-head-draft` forces the proposal head, `--no-lm-head-draft` the full head. Drafts only: the output is unchanged. The
table names `--lm-head-draft` where that is the head chosen.

Flash-Next keeps in RAM only the routed experts VRAM does not hold by default (`--expert-ram-layout
exclusive`); `--expert-ram-layout full` keeps a copy of every expert, 4-6 GiB more RAM on Dense8 and IQ3_S at
the same decode and prefill speed ([guide](qwen3_8-flash-next.md)). The Qwen3.5-122B-A10B keeps every
expert in RAM by default; `--expert-ram-layout exclusive` holds 3.9 GiB less at about 1 % of decode after long
prompts ([guide](qwen3_5-122b.md)). `--expert-csf` keeps the offloaded NVFP4 experts' RAM copies with compressed block scales (same output): prompts 2-5 % faster, decode 0.6-2 % slower, so it is off by default.

## Speculative decoding

Speculative decoding is on by default (`--spec auto`, [above](#recommended-settings-per-model)). Select MTP with one to five draft positions, or the
35B-A3B DFlash or Qwen3.8-27B DFlash2 backend with one to fifteen. Both masked-draft backends
may be combined with `--vision`.
`--lm-head-draft` selects the optimized proposal head and requires a selected backend (without it the head is chosen
per artifact, [above](#recommended-settings-per-model)):

```bash
./build/apps/infernix models/qwen3_6_35b_a3b.ninfer \
  --prompt "Write a short explanation of speculative decoding." \
  --max-context 16384 \
  --max-new 512 \
  --kv-dtype fp8 \
  --spec mtp --draft-tokens 3 \
  --lm-head-draft
```

For DFlash:

```bash
./build/apps/infernix models/qwen3_6_35b_a3b.ninfer \
  --prompt "Write a short explanation of speculative decoding." \
  --max-context 16384 --max-new 512 \
  --kv-dtype fp8 \
  --spec dflash --draft-tokens 7 --lm-head-draft
```

For Qwen3.8-27B artifacts containing the DFlash2 companion weights, select
`--spec dflash2 --draft-tokens 7`, optionally with `--lm-head-draft` and `--vision`.
DFlash2 accepts every draft count from 1 through 15; seven is the checkpoint recommendation.
Qwen3.8-Flash-Next artifacts take their DFlash2 drafter from a separate companion artifact
(`--spec dflash2 --draft-model Qwen3.8-Flash-Next-DFlash2-Infernix.infernix --draft-tokens 7`,
optionally `--lm-head-draft`), with 1 to 7 drafts (`auto`: each round's length from its acceptance,
up to 7); see the [Flash-Next guide](qwen3_8-flash-next.md).
Both `groupwise-int` and `nvfp4` artifacts use the same Engine route, including CUDA Graph,
concurrent requests, sampling penalties, and prefix reuse. An artifact without the companion
weights reports a missing DFlash2 component when selected. Vision, MTP and DFlash follow the same
rule: their weights are required only when that component is enabled at startup.

Only one speculative backend can be enabled per Engine. The published [performance results](performance.md)
use MTP with three draft tokens and DFlash with seven draft tokens (block length eight), both with
the optimized proposal head. DFlash accepts one to fifteen draft tokens; seven forms the measured
block length eight, while fifteen uses the maximum supported block length sixteen.

## Common options

The table lists executable defaults. The examples above select FP8 KV and MTP3.

| Option | Meaning | Default |
|---|---|---:|
| `--config FILE` | read options, and the model path, from a TOML file ([Configuration file](#configuration-file)); command-line options override it, except that a repeatable option's values add to the file's and a flag the file sets stays set | unset |
| `--rope-yarn-factor F` | startup-fixed runtime YaRN factor, finite `[1,4]`, for the target model (DFlash and DFlash2 drafters keep their own RoPE); extends allowed ceiling only. Inkling 2 (no RoPE: relative attention with log-scaled scores reaches its 1,048,576 positions natively), Mistral 5 Nano and Muse Glimmer 1.5 refuse it | `1` |
| `--max-context N\|auto` | per-sequence logical context ceiling; `auto` sizes it at startup to the largest the KV cache holds beside the weights (Qwen3.5-family models whose experts stay in VRAM, Qwen4-35B-A3B and Muse Glimmer 1.5; the KV capacity then defaults to `auto`; Inkling 2: the largest context one request holds, a KV pool of that one context, which the `--max-concurrency` lanes share, on the 64-token page grid, up to 1,048,576 and an explicit `--kv-capacity`) | `2048` |
| `--kv-capacity N\|auto` | explicit shared Main Text KV capacity, or maximize it from remaining GPU memory (with offloaded experts, as on Qwen3.8-Flash-Next, Qwen3.5-122B-A10B and the Qwen4-35B-A3B FP8 artifact, `auto` is `--max-context`, the one generation's context, and the expert cache takes the rest); omitted means `--max-context` | `2048` |
| `--vram-headroom-mib N\|auto` | VRAM in MiB that startup sizing leaves free for the display and other programs (`auto` = 1024 with a display on the GPU or when that is unknown, 512 there with offloaded experts whose cache can resize, 256 without a display). Qwen3.5: after `--kv-capacity auto` sizes the KV pool (requires `auto`). Qwen4-35B-A3B with resident experts: after `--kv-capacity auto` or `--max-context auto` sizes the KV pool, otherwise a margin the start's check keeps. Offloaded experts (Qwen3.8-Flash-Next, Qwen3.5-122B-A10B, the Qwen4-35B-A3B FP8 artifact, Mistral 5 Nano): after the expert cache takes the rest ([details](qwen3_8-flash-next.md#vram)) | `auto` |
| `--vram-past-budget` | Windows: also size into the VRAM the Windows per-process budget withholds (~0.6 GiB on an RTX 5090), measured at startup and never counting other programs' VRAM as free: with offloaded experts (Qwen3.8-Flash-Next, Qwen3.5-122B-A10B, the Qwen4-35B-A3B FP8 artifact) the expert cache (~240 more expert frames), otherwise the KV pool of `--kv-capacity auto`. That memory may be moved to system memory if another program needs VRAM: an expert cache then shrinks, while a KV pool stays and runs slower until the VRAM frees ([details](qwen3_8-flash-next.md#vram)) | off |
| `--expert-tail-skip R` | Artifacts with offloaded experts (Qwen3.8-Flash-Next, Mistral 5 Nano, Qwen3.5-122B-A10B, the Qwen4-35B-A3B FP8 artifact), approximate: trades quality for decode speed. In decode and verification rounds, a routed expert missing from VRAM that every token of the round routes at top-k rank `R` or lower (`1..k-1`, 0-based, with k = 10 on Flash-Next, Qwen4-35B-A3B and Nano and 8 on the 122B; k-1 skips least) is neither copied nor computed: it adds zero and the other experts keep their router weights. On Nano this applies to jobs of up to eight entries with CPU-assisted decode. It can reduce quality and makes outputs depend on cache contents. Prefill is unchanged. Both `--reproducible` and `--lossless` refuse it. Strata does the same by default at rank 7 (`STRATA_ROUTE_TAIL_SKIP=7`) ([details](qwen3_8-flash-next.md#expert-tail-skip)) | off |
| `--prefill-chunk N` | positive text-prefill chunk, in multiples of 128; rounded down to whole prompt-attention waves (896 tokens for the 24-head model on RTX 5090) with INT8, NVFP4, FP8, K8V4 or K4V2 KV unless an original prompt kernel is selected; with offloaded experts it is fitted down to the widest chunk whose prefill workspace the expert cache can lend (Qwen3.5-122B-A10B: with every lane's context full, at startup, with a warning naming both chunks; Qwen3.8-Flash-Next: [guide](qwen3_8-flash-next.md)) | `16384` with offloaded experts (Qwen3.8-Flash-Next, Qwen3.5-122B-A10B, the Qwen4-35B-A3B FP8 artifact), `4096` on Inkling 2 and on Qwen4-35B-A3B with its experts resident, on Mistral 5 Nano the widest that fits (up to `16384` with INT8 KV), `2048` on Muse Glimmer 1.5 (`1..2048`, any number; `256` with `--lossless`), `1024` on the other Qwen models |
| `--max-new N` | requested output-token limit | `128` |
| `--device N` | CUDA device index | `0` |
| `--ram-free-mib N` | physical Host RAM in MiB that everything Infernix keeps in RAM (weights, offloaded experts, the n-gram table, the prefix cache) leaves free for other programs; startup refuses a lock that would take it, and Qwen3.8-Flash-Next plans every allocation against it in its RAM ledger | `4096` |
| `--expert-ram-mib N\|auto` | Offloaded experts (Qwen3.8-Flash-Next, Qwen3.5-122B-A10B, Qwen4-35B-A3B with its experts in RAM, Mistral 5 Nano): Host RAM in MiB for the routed experts; less than all of them need (~64.5 GiB on Flash-Next, 60.75 GiB on the 122B, 44.625 GiB on Nano) keeps that many in RAM and reads the rest from the artifact ([SSD expert tier](qwen3_8-flash-next.md#ssd-expert-tier)); more than is free is an error | `auto` (what the ledger leaves) |
| `--expert-ram-layout exclusive\|full` | Qwen3.8-Flash-Next, Qwen3.5-122B-A10B, Qwen4-35B-A3B and Mistral 5 Nano, when VRAM cannot hold every routed expert: `exclusive` keeps in RAM only the experts VRAM does not hold (plus copies of the ones a prefill borrows and the KV may take), `full` keeps a RAM copy of every expert whenever RAM allows. Same output bits either way. Flash-Next: `full` takes 4-6 GiB more RAM for the Dense8 and IQ3_S experts at 16K on an RTX 5090, at the same decode speed. 122B: `exclusive` holds 56.9 instead of 60.8 GiB of experts and decodes about 1 % slower after a 32K prompt (equal at short ones), prefill 0.4 % slower. Ignored with `--expert-ram-mib N` | `exclusive` (Flash-Next and Qwen4-35B-A3B; the 35B's FP8 artifact takes `full` where RAM holds every expert), `full` (122B, Nano) |
| `--expert-csf` | Qwen3.8-Flash-Next, the Qwen3.5-122B-A10B and Qwen4-35B-A3B, NVFP4 experts offloaded to RAM: their RAM copies (the pinned banks, or the SSD tier's slots) keep the block scales compressed (CSF: 4-bit offsets from per-row bases, ~5 % fewer bytes, about 3 GiB on Flash-Next), so each copy to VRAM and each CPU walk reads less. Same output bits. Measured on an RTX 5090 (2026-11-09): prompts 2-5 % faster on Dense8, FP4-Local and the 122B, decode 0.6-2 % slower (the CPU decodes the scales of the experts it computes) | off |
| `--ngram-volume FILE` | Qwen3.8-Flash-Next and Qwen4-35B-A3B: the PLE n-gram embedding volume, the artifact's own or any FP8, IQ4_NL, Q8_0, NVFP4, BF16 or BF16 P12 volume of the same table in place of its own ([formats](qwen3_8-flash-next.md#n-gram-table-formats)); the file cannot show which checkpoint its table came from, so another volume is taken as this table and the startup log says so; without it the sibling `.ngram` must be the artifact's own table (its format and volume ID), else the start is refused naming this option | the artifact path + `.ngram` |
| `--ngram-residency auto\|ram\|volume` | Qwen3.8-Flash-Next and Qwen4-35B-A3B: where the PLE n-gram table lives. `ram` reads the whole table into Host RAM at startup, locked for the CPU but not page-locked for the GPU (27.1 GiB for a GGUF import's IQ4_NL table, 48.8 GiB for the FP8 table) and never reads the volume again; `volume` reads rows on demand through a 2^20-row cache; `auto` takes RAM only when the RAM ledger still keeps every expert in RAM beside it ([details](qwen3_8-flash-next.md#n-gram-table-in-ram)) | `auto` |
| `--expert-pin-mib N\|auto` | Offloaded experts (Qwen3.8-Flash-Next, Qwen3.5-122B-A10B, Qwen4-35B-A3B with its experts in RAM, Mistral 5 Nano): at most N MiB of the experts' RAM page-locked for the GPU; the rest stays in RAM unpinned and the CPU serves it ([Page-locking limit](qwen3_8-flash-next.md#page-locking-limit)) | `auto` (what Windows lets the GPU page-lock) |
| `--kv-dtype bf16\|bf16p\|int8\|fp8\|nvfp4\|k8v4\|k4v2\|fp8-blocked` | KV-cache storage (`fp8-blocked`: Mistral 5 Nano only); `bf16` stores K as BF16 and V as FP16 (exact for every BF16 value with 2^-17 <= \|v\| < 2^16), and with `--lossless` V as BF16; `bf16p` stores the same values as `bf16` losslessly in 12 bits a value plus an 8-byte side record per row, 23 % fewer bytes (the same memory holds 1.31 times the tokens, in the KV cache and the prefix cache), with the same output as `bf16`; a request whose K or V holds a row with more than 6 values outside its 14-binade exponent window fails with an error (none was seen in the 27B's or 35B-A3B's KV). Inkling 2: the format of its 8 full visits' pools (`bf16`, `bf16p`, `int8`, `fp8` with one scale per 128-value row, `nvfp4`, `k8v4`, and the Hadamard-rotated `k4v2` without the exact recent-key window); its 40 sliding visits' windows follow it, `bf16` and `bf16p` in their own format and every other format as `int8`, unless `--kv-window-dtype` names theirs ([design](maintainer/inkling2_mini-design.md#76-kv-profiles)). Muse Glimmer 1.5: the format of its 13 global layers; its sliding windows stay `bf16` | `bf16`; Muse Glimmer 1.5 `int8` (`bf16` with `--lossless`) |
| `--kv-window-dtype auto\|bf16\|bf16p\|int8` | Inkling 2 only (other artifacts refuse a value): the storage of its 40 sliding visits' windows, the last 1,088 positions of each, a fixed share a lane whatever the context: `bf16` (BF16 K, FP16 V, 170 MiB a lane), `bf16p` (the same values packed losslessly, 138 MiB; a request with a row that has no packed form fails) or `int8` (two scales a row, 88 MiB; changes the output slightly). `auto` follows `--kv-dtype`: `bf16` under `bf16`, `bf16p` under `bf16p`, `int8` under every other format. Every pool format takes every window format; `--lossless` takes `bf16` (or `auto`) only. Measured on an RTX 5090 over `bf16p` pools, `bf16p` windows decode 0.6 % slower than `bf16` windows with one request and 1.8 % with four, and prefill 0.25-0.34 % slower ([design](maintainer/inkling2_mini-design.md#76-kv-profiles)) | `auto` |
| `--logits-dtype fp32\|bf16` | the vocabulary head's logits, which the sampler, greedy selection, draft acceptance, constraints and scoring read, on every route: `fp32`, the head's sums without a final rounding, or `bf16`, each logit rounded once to BF16 as Hugging Face Transformers returns them (near-equal logits then become exact ties, which selection breaks by token id; Inkling 2: the head's sums rounded to BF16, then its FP32 softcap, as Transformers computes it; Muse Glimmer 1.5 likewise); for comparisons with engines and references that round them. With `--lossless` each exact sum is correctly rounded to the chosen dtype | `fp32` |
| `--use-original-int8-prefill-kernel` | prefill INT8 KV with the original prompt-attention kernel, which rounds the query to 8 bits; requires `--kv-dtype int8`, not beside `--a16-activations` | fast kernel |
| `--use-original-nvfp4-prefill-kernel` | prefill NVFP4 KV with the tiled prompt-attention kernel; requires `--kv-dtype nvfp4` | fast kernel over more than 768 visible keys |
| `--prefill-split-workspace-mib N` | workspace in MiB, `0..16384`, for splitting one prompt-attention launch's keys across SMs (INT8, NVFP4, FP8, K8V4 and K4V2 KV); less frees KV cache but slows 1-2K-token chunks over long context (`64`: 17-25 % slower attention over 32K-128K keys; `128`: 2-5 %; `192` and up: under 1 %); `0` turns splitting off. See [serving](serving.md) | `256` |
| `--reproducible` | run the reproducible route. By default every fast path qualified for the loaded artifact's configuration (the kernels it runs and its KV format; artifacts with the same kernels share one) and measured faster there runs: faster kernels (such as 8-bit P×V in prompt attention) whose output is not bit-exact with the reproducible route but whose measured quality cost stays within Infernix's [numerical acceptance policy](maintainer/model-quality.md#6-numerical-acceptance-policy-and-fast-paths). Startup logs the paths selected (`fast paths \| ...`) and whether a request's output is independent of the other requests (`request-invariant`). The reproducible route is deterministic and request-invariant: on a given engine build and GPU, the same request (input, sampling parameters and seed) with the same artifact and options always gives the same output, and concurrency, other requests, the prefix cache's contents and KV pressure do not change it. On Qwen4-35B-A3B's NVFP4 artifacts a start whose experts do not fit in VRAM beside other programs' memory falls back to RAM; since 2026-12-20 that does not change the output either (the prompt experts run the exact 16-bit sums in both places). (Another engine version may give other bits; the lossless route's never change.) (An unsupported artifact, one with a projection that has no column-invariant route, keeps this by decoding that projection one column at a time: startup warns `UNSUPPORTED ARTIFACT` and decode runs very slowly). It then runs decode at the same activation precision at every batch size (16-bit, except routed experts the artifact runs at 4 bits: W4A4 banks without `--a16-activations`, or `--expert-a4-activations`), verifies one fixed-width chain per speculative round (no DFlash2 trees), draws sampled tokens by Gumbel-max keyed by the seed, position and token (so speculation does not change a greedy or sampled request's output, though a seed's text differs from the default route's), resumes from the prefix cache only on the prefill chunk grid, and admits a request only when its whole KV extent (prompt + `max_tokens`) fits, so it is never preempted. On Qwen3.8-Flash-Next its prefill chunk is the one the expert cache lends with every context full, sized as if 3 GiB of VRAM were in use before loading, so other programs' memory at launch does not change it; when they hold more and the cache cannot lend it, a launch warning names the narrower chunk that launch uses, whose output can differ (`--prefill-chunk` at that value pins it); the [fast-path registry](maintainer/model-quality.md#67-fast-path-registry) lists each path, the configurations it is qualified for, and its measured cost and speedup | fast paths on |
| `--lossless` | run the lossless route: every operation of the model's Hugging Face forward pass computed exactly and rounded once to the dtype it has there (weights decoded exactly, sums exact, logits correctly rounded to `--logits-dtype`, FP32 by default), so a request's output depends on the request and the artifact alone: not on the build, the prefill chunk, prefill or decode, other requests, the prefix cache or preemption. Text requests with `--kv-dtype bf16` (whose pages then hold V as BF16) and no speculation; no fast path runs, so it is slower than the reproducible route. Sampled tokens are drawn by Gumbel-max keyed by the seed, position and token ([definition](maintainer/lossless-route.md)) | off |
| `--fast-path NAME` | Nano runs three prompt paths by default with INT8 KV and 16-bit activations. `mxfp4-bf16-prompt` uses tensor cores for the routed experts in prompts and scoring (calls of up to 1,535 tokens, and in calls of up to 14,336 the experts that at most 16 of the tokens read, keep the exact sums, which the CPU can share), `bf16-prompt-mma` for the projections the weight set keeps in BF16, and `q8-dual-int8` runs the wide Q8 projections on int8 tensor cores (not with `--weights exact`, which has none). They round differently from `--reproducible`, by the width of a prompt's calls and by where they begin, so a reply can depend on what the prefix cache holds. Decode and verification keep their usual kernels. With other KV formats they are opt-in, and `--no-fast-path` leaves one out. `block-copies` runs by default on Qwen4-35B-A3B's NVFP4 artifacts with every expert in VRAM and copies on: a reply that reprints a long text verifies up to 127 copied tokens in one prompt call, in decoding's 16-bit class. A draft is still kept only where it is the model's own token, but the call rounds otherwise than a decode round, so a reply can differ from the one without it (`--no-fast-path block-copies`; [copies](ngram.md#block-copies)). `prompt-headers` runs by default on Muse Glimmer 1.5's NVFP4 artifact and is opt-in on the 8-bit one: the prompt's last call also verifies the three tokens that open a reply's reasoning, so its first text comes one decode round sooner. Those tokens and the first visible one then have a prompt's precision, and a reply's text can differ from the one without it (`--no-fast-path prompt-headers`). `mxfp4-bf16-short-prompt` is opt-in on Nano: calls of 129 to 1,535 tokens also keep the exact sums only for experts that few of their tokens read, so a short turn's first token comes 12 to 18 % sooner, in BF16 rounding (the 16-bit class). `sampled-mtp-drafts` is opt-in for generation. It needs MTP without `--spec-min-p`. With positive temperature it samples up to four proposal rows, then verifies by rejection sampling. Seeded text can change. Unlimited top-k verifies against the full filtered vocabulary. Other models can also run this fast path (a name from the [registry](maintainer/model-quality.md#67-fast-path-registry)), qualified for the configuration or not; repeatable. For qualification runs, and to opt in to a path that is registered nowhere (Inkling 2: `prompt-int8-scores` and `prompt-pv16`, [guide](inkling2-mini.md)): a path that cannot apply to the loaded model fails startup | none |
| `--no-fast-path NAME` | leave this fast path out of the default route's selection; repeatable. For leave-one-out measurements of one selected path's speed or cost: a path the configuration does not select, one also given to `--fast-path`, `--reproducible` and `--lossless` fail startup | none |
| `--expert-a4-activations` | [nvidia/Qwen3.8-Flash-Next-FP4-Local](qwen3_8-flash-next.md#nvidia-fp4-local-checkpoint) and [Qwen4-35B-A3B](qwen4-35b-a3b.md#routes-and-precision)'s NVFP4 artifacts (resident experts) run the routed experts with 4-bit NVFP4 activations (W4A4) at the checkpoint's calibrated static activation scales: on FP4-Local in every call instead of its default 16-bit activations, on Qwen4-35B-A3B in prompt calls only instead of the default three A4 terms (`expert-a4-residual-3`; decode and verification keep the 16-bit experts), where Dense8's wide dense projections and hyper-connection mixers of prompt calls take the 8-bit routes of `--a8-activations` too (the BF16 QSA parent through an 8-bit copy made at load; not under `--reproducible`). Mistral 5 Nano uses dynamic MXFP4 groups of 32 at both routed expert inputs for prompts and scoring when the artifact permits `AllowA4`. Its decode and verification retain 16-bit expert inputs. This can reduce quality. On Nano it excludes `--reproducible`, `--lossless` and other activation overrides. | off |
| `--a16-activations` | 16-bit class arithmetic in every call ([classes of precision](maintainer/model-quality.md#60-classes-of-precision)): 16-bit activations where the checkpoint specifies fewer bits, and none of the default route's paths that compute in the 8-bit class (`--fast-path` with one of them is refused beside it). The KV cache keeps its `--kv-dtype`; over `int8` every model then takes its attention's queries and values in 16 bits, over `fp8`, `nvfp4`, `k8v4` and `k4v2` the Qwen3.5 family (27B, Qwen3.6-35B, the 122B) still rounds the query to 8 bits. Qwen3.8-Flash-Next artifacts whose routed experts are NVIDIA's W4A4 NVFP4 (Dense8, recipe A and the NVFP4-QAD artifacts, whose shared experts follow): run them with 16-bit activations, the weight-only banks' exact arithmetic, instead of the 4-bit activations the checkpoint specifies at NVIDIA's calibrated scales. NVIDIA's NVFP4 Qwen3.8-27B artifacts (and NVFP4-QAD's bit-exact conversion): every text projection 16-bit, its NVFP4 layers instead of 4-bit and its FP8 layers instead of 8-bit prompt activations (with its own fast paths, those measured faster under the flag: [model-quality](maintainer/model-quality.md#67-fast-path-registry)). Inkling 2: decode and verification run its routed experts on 16-bit activations under every option but `--lossless` (the exact NVFP4 weights in BF16 on tensor cores with FP32 sums, its MXFP8 layers W8A16: [guide](inkling2-mini.md#routes-and-precision)), so the option moves its prompt experts there too, from the checkpoint's four-over-six NVFP4 and MXFP8 activations: the NVFP4 layers on three 4-bit terms a value (`expert-a4-residual-3`, registered for the option since 2026-12-08; paired mean KLD against BF16 inputs −0.000139 [−0.000226, −0.000058]; `--reproducible` and `--no-fast-path expert-a4-residual-3` keep BF16 activations on tensor cores with FP32 accumulation), the MXFP8 layers W8A16 (E4M3 weights widened exactly to BF16); deterministic and request-invariant, so `--reproducible` accepts it. Measured (inkling2-mini, RTX 5090, INT8 KV, the forward test's prompt call, 2026-12-08): 4,096 tokens 215.8 ms against BF16 inputs' 275.8 and the default's 168.4 ([guide](inkling2-mini.md#routes-and-precision)); BF16 inputs in infernix_bench (2026-12-01): prefill at 8,192 tokens 13,971 tok/s against the default's 20,096, at 32,768 tokens 12,493 against 17,181. Changes the output, and the engine warns at launch: the default follows NVIDIA's specification and reads long prompts faster (Dense8, RTX 5090, 2026-10-31: 128K prompts 16.7 s against 12.2 s; decode rounds 2-6 % faster; [guide](qwen3_8-flash-next.md#a16-activations)). Qwen4-35B-A3B (since 2026-12-12): the 16-bit class. Its experts run 16-bit activations in decode and verification on every route; the option takes Dense8 off its default 8-bit prompt routes (`--a8-activations`', below) onto the 16-bit-class ones: the NVFP4 prompt experts on three A4 terms (`expert-a4-residual-3`, whose error measured the 16-bit prompt experts' in less time: KL 0.019360 against 0.019344 from the lossless route, prompts up to 7.4 % faster), `q8-dual-int8`'s two limbs and the mixers' 16-bit operands. That is the bit-exact artifact's default, and the FP8 artifact's block-FP8 experts already run 16-bit activations, so neither changes. `--no-fast-path expert-a4-residual-3` beside it puts the NVFP4 prompt experts on 16-bit activations (BF16 tensor cores with FP32 sums, as `--reproducible`'s); it refuses a `--fast-path expert-a4-residual` or `expert-a4-residual-3h2` request beside it ([guide](qwen4-35b-a3b.md#routes-and-precision)). Mistral 5 Nano already runs 16-bit activations. There the option leaves out the default prompt paths (`--fast-path`, above). Muse Glimmer 1.5's NVFP4 artifact: the MLP, which the release runs on 4-bit activations, and the attention projections take three 4-bit terms an input, as the output head does by default; in replies the MLP takes the BF16 values themselves (`reply-mlp-bf16`); prompts' attention over an INT8 history runs on 16-bit operands; `--reproducible` accepts it and then keeps 16-bit activations in the attention projections ([guide](muse-glimmer.md#more-precise-activations)); its 8-bit artifact runs 16-bit activations by itself and refuses the option. Qwen3.8-Flash-Next FP4-Local and the weight-only exports, whose experts run 16-bit activations by themselves, then read prompts on three 4-bit terms in place of the default's two (`expert-a4-residual-3`), as the NVFP4-QAD artifacts do; `--expert-a4-activations`, `--a8-activations` and `--lossless` refuse it | off |
| `--a8-activations` | Approximate: 8-bit activations instead of a projection's own arithmetic where that measured faster (a route stays only where it does), and on the NVFP4 Qwen3.8-27B artifacts at every NVFP4 and FP8 projection (below). Decode and verification calls: int8 codes with an FP32 scale per 32 values (as llama.cpp's Q8_1) in a GGUF import's dense projections (calls of up to 31 columns) and in routed experts (GGUF blocks, NVFP4 W4A16 banks; calls of up to 128 columns) with their CPU-served misses. Prefill calls: on the same codec, a GGUF import's dense projections (32 or more columns) and those routed experts (more than 128 columns, in place of `expert-a4-residual`'s A4 terms where that runs); a groupwise Q4 MLP gate/up with int8 activations per token (the groupwise 27B artifacts with Q4 gate/up; 256 or more columns); MXFP8 dense projections with two E4M3 terms per 32 values (NVIDIA FP4-Local). Every call, decode included: a dense artifact whose NVFP4 projections permit 4-bit activations and whose other 4- and 8-bit text projections are NVFP4 or row-scaled FP8 (the NVFP4 Qwen3.8-27B artifacts: NVIDIA's exports and NInfer's official NVFP4, Quasar and Uncensored, all in their form) takes 8-bit activations at every width of every such projection, for precision comparisons rather than speed (NVFP4: the codec above; FP8: one E4M3 term, the static scale where the artifact stores one); the head and the drafters keep their routes. Qwen4-35B-A3B (Dense8's default route since 2026-12-12, the owner's choice: prompts +23-28 %, KL from Qwen's FP8 model still below SGLang's, plain decode level and drafted prose 7.6 % slower before decode read the QSA parent's 8-bit copy (below); an opt-in on the other artifacts; `--a16-activations` and `--expert-a4-activations` keep Dense8 off it): the NVFP4 artifacts' routed experts' prefill calls on `expert-a4-residual`'s two A4 terms in place of the 16-bit class's three; the FP8 artifact's block-FP8 experts' prompt jobs of more than 8 columns on one MXFP8 term per activation (an E4M3 code under a power-of-two scale per 32 values, FP8 tensor cores) in place of `expert-fp8-pair`'s two, their narrower jobs and CPU-served misses exact; Dense8 also its wide Q8 dense projections of prefill calls (N 1,024 or more, K 512 or more: among them the shared expert's gate/up, then SwiGLU from BF16 gate and up) with one int8 code per value under a power-of-two scale per 32 values on int8 tensor cores, in place of q8-dual-int8's two, its BF16 QSA parent through an 8-bit copy made at load (about 205 MiB of VRAM), which decode and verification read too on 16-bit activations (since 2026-12-12: plain decode +4.2-4.4 %, one-lane DFlash2 decode -2.9 to +6.8 % by prompt, KL from Qwen's FP8 model level), and its Q8 hyper-connection mixers' prefill calls on one int8 code per 32 values on int8 tensor cores ([guide](qwen4-35b-a3b.md#routes-and-precision)). Every other call keeps its route: the Q8, FP8, NVFP4 and BF16 dense projections of other artifacts, resident experts, and block-FP8 experts (but the Qwen4-35B-A3B FP8 artifact's above); NVIDIA's W4A4 experts (Dense8, recipe A, and the NVFP4-QAD artifacts' routed and shared experts) take the 8-bit route in place of their 4-bit one, with a launch warning (on Dense8 it decodes 5-9 % faster but reads long prompts 28 % slower). On a GGUF import it also rewrites the BF16 hyper-connection matrices as 8-bit weights at load, lossy too ([guide](qwen3_8-flash-next.md#a8-activations)). Inkling 2: 8-bit activations in prompt calls at every width, as Basalt runs prompts (not only where faster): the attention input and output projections and the head on the `--q8-weights` matrices (the flag implies it) with the codec above on int8 tensor cores, and the NVFP4 layers' routed experts on sums of two 4-bit values instead of the checkpoint's 4-bit four-over-six activations (2026-12-01: against the BF16-activation experts 4,096 columns 265.2 -> 203.3 ms, 128 28.4 -> 24.3, equal KLD); the MXFP8 experts keep their W8A8, the message gates and the router 16-bit activations. Decode and verification keep 16-bit activations, as by default, on the `--q8-weights` matrices. Measured (inkling2-mini, RTX 5090, 2026-11-23, perplexity quick set, bf16 KV, before the BF16-activation prompt experts): PPL 4.0261 against the default's 4.0314, KL from the default 0.0084 (`--q8-weights` alone 0.0106); [design](maintainer/inkling2_mini-design.md). Muse Glimmer 1.5 with 8-bit weights: prompt calls' layer matrices take one 8-bit integer a value, under a power of two for every 128 values, instead of a 16-bit one; decoding, verification and the output head keep 16 bits ([guide](muse-glimmer.md#8-bit-weights)). With NVFP4 weights the option adds bits instead: the MLP, whose inputs take the release's 4 bits in prompts and by default two 4-bit terms, the 8-bit class, in replies, takes the two in prompts too; the attention projections and the head have as many or more by default ([guide](muse-glimmer.md#more-precise-activations)). Changes the output; `--reproducible`, `--lossless` and artifacts with none of these routes refuse it (the Qwen3.6-35B-A3B and Qwen3.8-Flash-Next's official FP8 import among them), and on Inkling 2 `--a16-activations` | off (on for Qwen4-35B-A3B Dense8) |
| `--q8-weights` | Approximate: 8-bit weights where they measured faster. Inkling 2's attention input projections (query, relative, gate, key, value, sink and the dynamic-conv taps, one fused launch a visit), its attention output projection (W_o, since 2026-11-22) and its head become int8 with an FP16 scale per 32 values at load (the head in place of its lossless bf16_p12 packing), and their BF16 copies are freed (2,111 MiB of BF16 become 1,122 MiB: about 770 MiB more VRAM free than the default, whose head is packed); the activations stay 16-bit and every route stays request-invariant. Measured (inkling2-mini, RTX 5090, infernix_bench, 2026-11-21 at 6a3f2657, the 8-bit matrices on the decode-width tensor-core MMA as the default's): decode 184.0 → 198.0 tok/s at one request and 595.9 → 613.3 at eight; at 4dc97419 prefill 16,362 → 16,010 tok/s at 2,048 and 16,276 → 15,928 at 10,000 (−2.1 %); W_o added 2026-11-22: the decode round (forward test, context 128) 4.677 → 4.571 ms at one column, 5.878 → 5.796 at two, 9.428 → 9.256 at eight; on the perplexity corpus's quick set, KL from the BF16 weights 0.011 and the top token unchanged at 96.0 % of positions (with W_o too). Changes the output; `--reproducible`, `--lossless` and other artifacts refuse it | off |
| `--weights SET` | The precision of the dense layers, converted while loading. Qwen4-35B-A3B accepts `exact` (as stored) and [`dense8`](qwen4-35b-a3b.md#dense8-at-load---weights-dense8) (convert large BF16 dense projections and the output head to Q8). [Unbound NVFP4](qwen4-35b-a3b.md#unbound-v20) defaults to Dense8 and Unbound FP8 to Exact. Mistral 5 Nano: `dense8` (the default), `mixed8` or `exact` ([above](#mistral-5-nano-text-generation)). `--lossless` takes `exact` only; other models refuse the option | `dense8` on Unbound NVFP4 and Mistral 5, as stored elsewhere |
| `--embedding-host` | Qwen3.5-family, Inkling 2 and Muse Glimmer 1.5 artifacts: keep the token embedding in pinned host memory and read its rows zero-copy, as artifacts with offloaded experts always do, so its VRAM (1.18 GiB on the 27B, 0.86 GiB on Inkling 2, 0.71 GiB on Muse Glimmer 1.5, whose 8-bit artifact always keeps it there) goes to the KV and prefix caches. Same output; a prompt chunk reads its rows over PCIe (measured 2026-11-15 on an RTX 5090: cold prefill 0.5-0.8 % slower on the 35B-A3B, about 0.3 % on the 27B). With `--vision-offload on` the encode window then borrows only the output head and whichever proposal head and MTP drafter the artifact has, so an image whose window needs more is refused (on the 27B the largest image `--vision-max-merged 12288` admits still fits) | off: in VRAM |
| `--spec auto\|off\|mtp\|dflash\|dflash2\|dspark\|dspine` | speculative backend. `dspine`: the drafter artifact that `--draft-model` names, verified as DFlash2's drafts: beside a Qwen3.5-family model a DSpine drafter, never chosen by `auto`, which takes no tree verification or `--lm-head-draft` ([DSpine](maintainer/dspine.md)); beside Qwen4-35B-A3B Tencent's DSpine2 drafter, which `auto` takes when `--draft-model` names it and which runs everything DFlash2 does (trees, `--lm-head-draft`, rounds of several requests; [DSpine2](maintainer/dspine2.md); it decoded 9 % faster than the bundled DFlash2 one request at a time in an agentic replay with long contexts, and 12-23 % slower on short prompts at one to four requests, 2026-12-20). Inkling 2 Mini: `dspark` drafts with the artifact's bundled DSpark drafter and `dflash2` with the DFlash2 companion `--draft-model` names (`--draft-tokens 1..7`, or `auto`: the calibrated count of 7 drafts a round verifies), requests decoding together drafting together (their drafts shared out by how likely each request's are to be accepted; [Inkling 2 Mini](inkling2-mini.md#dspark-drafting)); greedy and sampled output equal plain decoding's, token for token; `auto` (with `--draft-tokens auto`) drafts with the bundled DSpark drafter (measured faster than plain: on the sampled prose fixture 194.5 against 191.2 tok/s, infernix_bench, 2026-11-22, RTX 5090; and faster than the DFlash2 companion in the agentic replay, where that took 2.4 % more wall time over three seeds, 2026-11-27), with the DFlash2 companion when `--draft-model` names it (served against DSpark, output tok/s by wall: 15-27 % faster one request at a time on short prompts, 16-19 % at four and eight requests, 7 % slower on a 122K-token prefix; [Inkling 2 Mini](inkling2-mini.md#speed-and-memory-against-dspark)) or, for an artifact without DSpark, when it is the only one beside the artifact, plainly when there is neither. `auto` (it implies `--draft-tokens auto`; a fixed length and `--spec-min-p` are refused) takes the drafter measured fastest overall among those the artifact can run ([recommended settings](#recommended-settings-per-model)): on Qwen3.8-Flash-Next DFlash2 when `--draft-model` gives its drafter or the drafter's companion artifact is the only one in the model's folder (with several there, MTP until `--draft-model` names one), else MTP; on Qwen4-35B-A3B, whose artifacts bundle both drafters, its DFlash2 drafter (with Qwen's new MTP heads, 2026-12-08: 1.5-2.3 times MTP's decode speed on the CLI's chat prompts; on reference text and code, with MTP drafting in rounds of several requests too (`mtp-rows`, since 2026-12-08), within 3 % of MTP at one lane greedy and 4-5 % faster sampled on the NVFP4 artifacts (3 % slower on FP8), 3-6 % faster sampled at two lanes, 2-6 % slower greedy at two to four lanes on the NVFP4 artifacts, within 2 % elsewhere; [measurements](maintainer/qwen4_35b_a3b-design.md#121-the-optimised-auto-configuration-r14-the-fastest-toks)); on a Qwen3.5-family artifact with offloaded experts (the 122B-A10B) MTP; on any other Qwen3.5-family artifact DFlash2 (the Qwen3.8-27Bs), then MTP (the Qwen3.6-35B-A3B and 27Bs), then DFlash, as bundled; plain decode without one and on `--lossless`. Startup reports the choice. Without `--spec` the CLI runs `auto` with `--draft-tokens auto`, so a fixed `--draft-tokens N` or `--spec-min-p` needs a named backend; `off` decodes plain | `auto` |
| `--draft-tokens N\|auto` | MTP `1..7` (Qwen3.5/3.6 `1..5`); DFlash/DFlash2/DSpine `1..15` (Qwen3.8-Flash-Next and Qwen4-35B-A3B DFlash2, the 35B's DSpine2 and Inkling 2's drafters `1..7`). `N` drafts and verifies N tokens every round (fewer only near the output limit). `auto` with DFlash or DFlash2: each round drafts the whole block and verifies the number its drafts' calibrated probabilities make fastest; on Qwen3.8-Flash-Next DFlash2 a block of 7 ([guide](qwen3_8-flash-next.md#run)); on Qwen3.5/3.6 the `adaptive-dflash` fast path where that is qualified (the NVFP4 Qwen3.8-27B, a block of 15 whose rounds of several requests verify 7; the Qwen3.6-35B-A3B, a block of 7; [DFlash](maintainer/dflash.md#automatic-verify-width-qwen38-27b--qwen36-35b-a3b)), elsewhere, and with `--reproducible`, the artifact's fastest fixed length every round (7 on the 27B, 3 on the 35B-A3B). On the 122B-A10B, whose verify columns each bring their own expert misses, `auto` with DFlash2 decodes without the drafter (its policy lost to plain decode with two requests; the drafter is not loaded). `auto` (MTP): each round drafts the length the learned acceptance makes fastest, `0..7` on Qwen3.8-Flash-Next (with the cumulative acceptance cut, [design §11.3](maintainer/qwen3_8-flash-next-design.md#113-draft-length)); on Qwen3.5/3.6 it is the `adaptive-mtp` fast path (`1..5`) where that is qualified (the NVFP4 Qwen3.8-27B and Qwen3.6-35B-A3B); elsewhere, and with `--reproducible`, every round drafts the artifact's fastest fixed length (5 on the NVFP4 27B, 2 behind its confidence gate on the 122B-A10B, 3 otherwise), which startup reports | unset |
| `--lm-head-draft` | optimized proposal head. Inkling 2 Mini (with `--spec dspark`, `dflash2` or `auto`): DSpark or the DFlash2 companion drafts from a shortlist of the most frequent tokens, built at load from the artifact's stored ranking (`proposal/token_rank`; an artifact without one is refused). Drafts only: the output is unchanged | the head measured fastest for the artifact's drafter ([above](#recommended-settings-per-model)) |
| `--no-lm-head-draft` | the full head (screened where it is: the Qwen3.8-27B under DFlash2) | as above |
| `--no-head-screens` | On Mistral 5 Nano, score all indexed Q4 rows for MTP. With screens enabled, Nano can rank candidates through the stored 2-bit screen. A confidence cut always scores the full proposal distribution. This switch also disables screens on the Qwen3.8-27B drafter's screened full head (FP8, NVFP4 and row-split Q8 heads under DFlash2 and DSpine), Muse Glimmer 1.5's under DFlash2, Qwen4's MTP proposal head and, for a DSpine2 drafter, its LM head. Inkling 2 then draws its DFlash2 drafts from the whole head. It also leaves out the 5-bit copy of the output head by which replies compute only the tokens that can be drawn, and keeps Mistral 5 Nano's head row by row, which then computes every token. The output is the same either way, only the speed changes. The launcher's Configure page: Head screens off | screens on |
| `--draft-model FILE` | Qwen3.8-Flash-Next and Inkling 2 Mini with `--spec dflash2` (or `auto`, which then takes it): the DFlash2 drafter's companion artifact (`tools.convert --components dflash2`, recipes `qwen3_8_flash_next_dflash2` and `inkling2_mini_dflash2_nvfp4_mlp`, which is published in the `drafter` folder of [wallawalla47/Inkling-2-Mini-Infernix](https://huggingface.co/wallawalla47/Inkling-2-Mini-Infernix/tree/main/drafter)); `auto` without it looks for the companion in the model's folder (on Inkling 2 Mini only for an artifact without its DSpark drafter). On Inkling 2 Mini the bundled DSpark drafter is then not loaded ([guide](inkling2-mini.md#dflash2-drafting)). Qwen3.5/3.6 artifacts bundle their drafters and refuse it for those. A Qwen4 artifact that bundles its DFlash2 drafter (Qwen4-35B-A3B's) runs it with `--spec dflash2` alone; `--draft-model` then names a companion in its place. With `--spec dspine` (required): the DSpine drafter artifact (Qwen3.5 family) or the DSpine2 drafter artifact (Qwen4-35B-A3B: [Qwen4-35B-A3B-DSpine2-NVFP4-Infernix](https://huggingface.co/wallawalla47/Qwen4-35B-A3B-DSpine2-NVFP4-Infernix), recipe `qwen4_35b_a3b_dspine2_nvfp4`), which `auto` takes too when this names it | unset |
| `--spec-min-p P` | `--spec mtp` (and `--spec dflash2` on the Qwen4 models, Qwen3.8-Flash-Next and Qwen4-35B-A3B) only: a one-request round verifies its drafts up to the first whose drafter probability (Qwen3.5/3.6 MTP's draft head, DFlash2's candidate selector; for a sampled DFlash2 row the selector's pilot, the drawn token's probability in expectation over its draw along the chain of best candidates, so the cut never reads a draft's own draw) is below `P`, `0..1`; `0` verifies every draft. On the Qwen4 models' MTP it applies to a fixed `--draft-tokens N` only: with `auto` its one-request argmax rounds verify the drafts before the first whose product of binned acceptance rates falls below an adaptive threshold (0.35 falling toward 0.25 as the request's drafts beat the table; [design §11.3](maintainer/qwen3_8-flash-next-design.md#113-draft-length)), and startup refuses `--spec-min-p` there; its sampled-draft rows verify every draft. On Qwen3.5/3.6 with `--draft-tokens auto` (the `adaptive-mtp` policy) such a round then verifies at that narrower width while its drafter keeps proposing the policy's length; with `--fast-path sampled-mtp-drafts` every draft is verified. With `--reproducible`, greedy output still equals plain decoding; fast paths whose arithmetic depends on the round's width (on Qwen3.8-Flash-Next the default `q8-sliced-k`, `gdn-conv-fused` and `qsa-prepare-fused`, [registry](maintainer/model-quality.md#67-fast-path-registry)) can change near-tie greedy tokens with the verify width. A seeded sampled run may realize differently with the same distribution. See [serving](serving.md) | `0` |
| `--draft-tree-nodes auto\|N` | DFlash2, DFlash or MTP tree verification: each round verifies a small tree of alternative drafts, built on the device from the drafter's candidates (DFlash2's candidate lattice, DFlash's 16 most probable tokens per position, alternatives beside each MTP draft; MTP needs `--fast-path sampled-mtp-drafts`), instead of a single draft, so more drafted tokens are accepted with the same output distribution; any `--kv-dtype`. `auto` (recommended) chooses the single draft or a tree of `draft tokens + 5` or `+ 9` tokens every round from measured speed and acceptance at the current context length, and keeps single drafts (with a warning) on an artifact without tree support and beside `--draft-tokens auto`'s `adaptive-dflash` widths; the NVFP4 27B with DFlash2 and `--draft-tokens auto` verifies [free trees](maintainer/tree-verification.md#free-trees) without this option, and `0` keeps its chains; `N` fixes a tree of `draft tokens + 2..32` tokens and keeps seeded runs reproducible, which `auto` does not; `--reproducible`, and a configuration without adaptive speculation (which verifies chains at a fixed width), refuse `N`; Qwen3.8-Flash-Next and Qwen4-35B-A3B: DFlash2 only (not `--reproducible`, `--lossless`, or `bf16p` KV, which refuse `N`; there `auto` verifies chains with a warning), a one-request round verifying each branch, at most 3 (`--draft-tree-paths`), as its own row within 16 columns with the routed experts in VRAM and within 8 with them offloaded (Flash-Next, the 35B FP8 artifact; a second branch then forms only beside a chain of at most 3 drafts, so a fixed `--draft-tokens` above 3 without `--spec-min-p` refuses `N`, and `auto` verifies chains there with a warning), and taking the tree only when its measured speed and acceptance beat the chain's, so, as with `auto`, a seeded run may differ between runs; `auto` gives each tree as many tokens as its branches hold in those columns (15 for the 35B's 7-draft block in VRAM, as `N` = 16 does; 7 offloaded); measured no faster than chains on the 35B in VRAM ([DFlash2 trees](maintainer/tree-verification.md#qwen4-dflash2-trees)); Muse Glimmer 1.5: `N`, a multiple of 4 in `8..128`, is the most columns one request takes of a round, `auto` (the default) 128; with `--draft-tokens auto` or copies every round verifies a tree a request, of any number of requests, and `N` only bounds it; the output is plain decoding's ([its trees](maintainer/tree-verification.md#muse-glimmer-15-trees)); Inkling 2 Mini: DFlash2 (`--spec dflash2`) only, `N` as the first entry or `auto` (16 tokens; `N` is refused, and `auto` verifies chains with a warning, with DSpark, `--lossless`, `--dynamic-ablation`, `--max-concurrency 8`, `k4v2` and `bf16p` KV and `bf16p` windows), a one-request round verifying each branch, at most 3 and at most 9 − `--max-concurrency` (trees need `--max-concurrency 7` or less), on a lane of its own, the tree taken only when its measured speed and acceptance beat the chain's; its output is plain decoding's, token for token, with or without a tree; measured within about 1 % of chains ([Inkling 2 trees](maintainer/tree-verification.md#inkling-2-trees)); see [tree verification](maintainer/tree-verification.md) | off |
| `--draft-tree-paths N` | most branches (root-to-leaf paths) per tree, `2..8` (Qwen3.8-Flash-Next, Qwen4-35B-A3B and Mistral 5 Nano at most 3; Inkling 2 at most 3 and 9 − `--max-concurrency`; Muse Glimmer 1.5 refuses it: its trees take as many as pay) | `8` |
| `--ngram-draft-tokens N\|auto` | verified n-gram copy proposals per round beside the `--spec` drafter (Qwen3.8-Flash-Next, Qwen4-35B-A3B and Inkling 2: also alone, `1..15`; [Inkling 2](inkling2-mini.md#n-gram-copies); Mistral 5 Nano: also alone, `1..15`, in rounds of one request; Muse Glimmer 1.5: `1..127`), `1..63`; `0` disables. `auto` takes the window measured for the configuration, and `--spec auto` takes it unless this option is given: up to 63 drafts on the NVFP4 27B beside DFlash2 (31 in rounds of several requests) and 127 on Muse Glimmer 1.5 (`--spec auto`: on one to four lanes), 15 on Qwen4-35B-A3B beside DFlash2 (experts in VRAM, or the FP8 artifact's in RAM), 7 on Mistral 5 Nano with one request, 15 on Inkling 2 (`--spec auto` copies beside a drafter it finds); elsewhere copies stay off; see [ngram copy proposals](ngram.md#automatic-window) | `auto` with `--spec auto`, else `0` |
| `--ngram-min-match N` | minimum matched tokens for an n-gram proposal, `4..64`, also for the window `auto` chooses | `12` |
| `--ngram-tree-nodes N` | with `--ngram-draft-tokens`: where a copy round's sources continue differently (several earlier occurrences of the text, such as two versions of a file), verify them as one tree of at most N tokens instead of one copy, so the round continues along whichever source the model follows; same output distribution. `4..32`; Qwen3.8-Flash-Next, Qwen4-35B-A3B and Mistral 5 Nano verify each path of the tree as its own row (at most 3; the two Qwen4 models refuse `k4v2` and `bf16p` KV); Inkling 2 each path on a lane of its own (at most 3 and 9 − `--max-concurrency`; refused as its DFlash2 trees are), its output plain decoding's ([Inkling 2 trees](maintainer/tree-verification.md#inkling-2-trees)); Muse Glimmer 1.5 refuses it: its rounds' trees hold the copies too ([its trees](maintainer/tree-verification.md#muse-glimmer-15-trees)); see [n-gram trees](ngram.md#n-gram-trees) | `0` |
| `--vision` | enable image/video input and load Vision GPU allocations. Inkling 2: images (no video) from an artifact converted with `--components text,dspark,vision`; its tower's weights (0.63 GB) and buffers for an image of `--vision-max-merged` tokens (about 10 KB a patch token: 1.31 GiB at the default 32,768, 0.46 GiB at 10,609, a 4,096-pixel square) stay resident | off |
| `--vision-offload auto\|on\|off` | keep the vision tower in pinned system RAM and borrow Device memory only while encoding; takes effect only with `--vision`. `auto` is on for artifacts with offloaded experts, Qwen3.8-Flash-Next and Qwen3.5-122B-A10B (the expert cache lends the encode memory), and for Muse Glimmer 1.5 with 8-bit weights, and off for the other Qwen3.5 artifacts; for Inkling 2 `auto` is off and `on` keeps its tower's ~0.6 GiB in pinned RAM, streaming it through ~0.1 GiB of Device slots a layer ahead of each image's encode (the same rows; each encode bound by the PCIe link); for Muse Glimmer 1.5 the same, with 1.42 GiB of its 1.61 GiB in RAM and an encode 0.6 % slower | `auto` |
| `--vision-max-merged N` | merged vision tokens per image or video, `64..32768`; larger media is downscaled during preprocessing. Qwen models: the limit holds after the resize's rounding to whole 32-pixel cells (a strip one cell thin gets a shorter long side), and a video of more two-frame groups than `N` is refused with the tokens it needs. Inkling 2: one token per 40-pixel cell; an image within the budget enters unresized (padded to whole cells, as its reference processor does), a larger one is downscaled to the largest whole cells that fit. Muse Glimmer 1.5 fixes 4096 and refuses the option | `32768` |
| `--no-cuda-graph` | disable CUDA Graph decode (Qwen3.5-family and Inkling 2 artifacts; Qwen3.8-Flash-Next refuses it except under `--lossless`, whose rounds already run without graphs) | graphs on |
| `--expert-state FILE\|off` | Offloaded experts (Qwen3.8-Flash-Next, Qwen3.5-122B-A10B, the Qwen4-35B-A3B FP8 artifact and Mistral 5 Nano) use the expert cache's saved state. At startup the engine fills the VRAM expert cache with the experts the file ranks highest (about 1 s for a full cache) and starts their use counts from it; it writes the file when it stops and every 10 minutes between requests (through a new `FILE.<pid>-<n>.tmp` beside it and a rename). A file that cannot be written is a warning in the log; on Windows a path of more than 259 characters needs the system's `LongPathsEnabled` setting. A file from another artifact or of another size is ignored and replaced. Without a usable file Qwen3.8-Flash-Next and the Qwen4-35B-A3B FP8 artifact seed the cache from their built-in calibrated expert orders instead, and with one the SSD tier's RAM takes the experts the file never ranked in that order; the 122B seeds half its frames. Nano requests a full seed for the exclusive layout, half otherwise. `off` starts with an empty cache, no seed, and saves nothing; cold benchmarks need it. Beside it, `FILE.cpu-rates` keeps the CPU expert team's settled rates for this CPU, artifact and team. On Nano, Qwen3.8-Flash-Next and the Qwen4-35B-A3B FP8 artifact a start that finds its entry takes those rates with no readings (`infernix-serve --cpu-rates saved`, the default; the CLI has no `--cpu-rates`: delete the file to measure again); the 122B reads the rates at every start, and when its first two readings agree with the stored ones within 10 % it skips the 4 s settling pause (otherwise it settles in full and, on a quiet CPU, stores its own). A changed machine or configuration is simply a new entry | `<artifact>.expert-state` |
| `--expert-stripe FILE` | Offloaded experts (Qwen3.8-Flash-Next, Qwen3.5-122B-A10B, Mistral 5 Nano) with the SSD expert tier: an expert stripe (`tools/flash_next/expert_stripe.py`) holding the tail of every expert record on a second drive; each record not in RAM is then read in two parts, its head from the artifact and its tail from the stripe, at the same time. The stripe must belong to the artifact. Qwen ignores it when every expert fits in RAM. Nano validates an explicit stripe and uses the tier for its startup reads ([guide](qwen3_8-flash-next.md#ssd-expert-tier)) | none |
| `--chat-template FILE` | use a local Jinja template. Mistral 5 Nano stores none and encodes chats natively; a file replaces that encoding and sees the Hugging Face variables | artifact template |
| `--loop-adapter PATH` | apply a recurrent-depth loop adapter at runtime: a Looped Qwen3.8-27B, Looped Qwen4-35B-A3B or Looped Qwen3.8-Flash-Next adapter's folder, or its `ckpt_*.safetensors` with the `.json` of the same name beside it. Qwen3.5 dense models, Qwen4-35B-A3B and Qwen3.8-Flash-Next ([Looped Qwen](looped-qwen.md); beside `--ablate` on each and `--lora` on the Qwen3.5 dense models and Qwen4-35B-A3B) | none |
| `--loop-passes N` | passes over the loop adapter's core layers, 1-8 (1 is the base model) | 3 (Qwen4-35B-A3B and Qwen3.8-Flash-Next: the adapter's `num_passes`) |
| `--loop-default-passes N` | passes the prompt runs (1 to `--loop-passes`) | `--loop-passes` |
| `--loop-cd-omega X` | LoopCD-Hidden on the loop's last pass with weight `X` (the release uses 0.15); a prompt with thinking off runs without it | 0 (off) |
| `--loop-prompt-split` | prompt chunks run the loop's core once and give the later passes that state; decode runs every pass. Faster prompts, changed output. Qwen4-35B-A3B only ([Prompt split](looped-qwen.md#prompt-split---loop-prompt-split)) | off |
| `--dynamic-lora PATH` | apply a compatible PEFT adapter to selected conversations, requires `--ablation-gate`; a `--lora` adapter and a loop adapter may run beside it ([Dynamic LoRA](lora.md#dynamic-lora)) | none |
| `--ablation-gate FILE` | standalone detector or gated sidecar for `--dynamic-lora` | none |
| `--lora PATH` | apply a LoRA adapter at runtime: a Hugging Face PEFT adapter's folder, or its `adapter_model.safetensors` with `adapter_config.json` beside it. Supported projections depend on the model family. `--lossless` computes it as PEFT does ([LoRA adapters](lora.md)) | none |
| `--ablate FILE` | apply an ablation sidecar at runtime: its `.safetensors` file. Every model; refused with `--lossless` ([Ablation sidecars](ablate.md)) | none |
| `--dynamic-ablation on\|off` | `on` (Mistral 5 Nano, Inkling 2, Qwen3.8-27B, Qwen4-35B-A3B, Qwen3.8-Flash-Next and Muse Glimmer 1.5, a sidecar with a `gate`): the prompt runs on the stock model unless the gate, read at the end of each of its user messages, sends it to the cut ([Dynamic ablation](ablate.md#dynamic-ablation)); `off`: `--ablate` cuts every prompt | `off` |
| `--no-thinking` | disable thinking (Mistral 5 Nano refuses it) | template default |
| `--thinking-budget N` | positive model-origin thinking-token cap; omitted means unlimited | unset |
| `--reasoning-loop off\|stop\|conclude` | end the reply or close the thinking when it keeps repeating whole passages, or one line with only its numbers changing | `off` |
| `--reasoning-effort none\|minimal\|low\|medium\|high\|xhigh\|max` | pass an effort value to the selected template | template default |
| `--greedy` | exact argmax decoding | off |
| `--temperature F` | sampling temperature override | registered model/mode default |
| `--top-p F` | nucleus-threshold override | registered model/mode default |
| `--top-k N` | top-k threshold override (`0..20`; `0..64` on Muse Glimmer 1.5). Zero uses the full vocabulary on Mistral 5 Nano and Muse Glimmer 1.5, and on Inkling 2 with top-p 1 and min-p 0. Elsewhere it samples with 20 | registered model/mode default |
| `--min-p F` | min-p-threshold override | registered model/mode default |
| `--presence-penalty F` | presence-penalty override | registered model/mode default; `0` with an output constraint |
| `--frequency-penalty F` | frequency-penalty override | registered model/mode default (`0`) |
| `--seed N` | sampling seed | `0` |
| `--log-colours on\|off` | colour the statistics output on stderr | on when stderr is a terminal |

When a sampling flag is omitted, Engine selects the general-task preset for the loaded architecture
and rendered prompt mode. The current official models use:

| Model | Prompt mode | Temperature | Top-p | Top-k | Min-p | Presence penalty |
|---|---|---:|---:|---:|---:|---:|
| Qwen3.6-27B | thinking | `1.0` | `0.95` | `20` | `0` | `0` |
| Qwen3.6-27B | non-thinking | `0.7` | `0.80` | `20` | `0` | `1.5` |
| Qwen3.8-27B | thinking | `1.0` | `0.95` | `20` | `0` | `0` |
| Qwen3.8-27B | non-thinking | `0.7` | `0.80` | `20` | `0` | `1.5` |
| Qwen3.6-35B-A3B | thinking | `1.0` | `0.95` | `20` | `0` | `1.5` |
| Qwen3.6-35B-A3B | non-thinking | `0.7` | `0.80` | `20` | `0` | `1.5` |
| Qwen3.8-Flash-Next | thinking | `1.0` | `0.95` | `20` | `0` | `0` |
| Qwen3.8-Flash-Next | non-thinking | `0.7` | `0.80` | `20` | `0` | `1.5` |

Frequency penalty is `0` in every registered preset. Task-specific profiles such as Qwen's
precise-coding profile use explicit sampling overrides.

Repeat `--stop-token-id`, `--stop`, or `--reasoning-stop` to add stop conditions. Use
`--raw-output` to expose the frontend's raw output stream (stdout carries exactly its bytes: no added
terminating newline or tool-call line, and on Windows a redirected stdout is binary, so LF is not turned into CRLF; a
console keeps its text mode; on the Qwen models it ends with the stop token's text) and `--print-token-ids` to include
generated token IDs in diagnostics.

Run `./build/apps/infernix --help` for the exact option contract.

## Configuration file

`--config FILE` reads options from a TOML file keyed by the long option names without the dashes,
in the format `infernix-serve` reads ([serving](serving.md#configuration-file) has the full rules).
Top-level keys and those of a `[cli]` table apply to `infernix`, the `[cli]` table's overriding
the top level's; a `[serve]` table is `infernix-serve`'s and is skipped. `model` names the model
when the command line does not, and repeatable options take arrays:

```toml
model = "models/qwen3_8_27b_nvfp4.ninfer"
kv-dtype = "int8"
spec = "dflash2"
draft-tokens = 7

[cli]
max-context = 32768
max-new = 1024
prompt = "Summarize sparse attention."
stop = ["END", "STOP"]
```

```bash
./build/apps/infernix --config infernix.toml --temperature 0.6
```

Options on the command line override the file; the values of a repeatable option such as `--stop`
add to the file's. The startup log lists the options the file gave.

## CUDA synchronization

`INFERNIX_CUDA_SYNC` selects the CUDA device synchronization schedule at startup for both the CLI
and HTTP server. When unset, it defaults to `spin`, prioritizing low synchronization latency at
the cost of CPU usage while waiting for the GPU. Use `blocking` to let the waiting thread sleep;
the decode performance cost depends on the host. `yield` yields the CPU while waiting, and `auto`
uses CUDA's scheduling heuristic, not an automatic performance benchmark.

For example, `infernix-serve` on an RTX 5090 under Windows, replaying an agentic workload at two
concurrent requests, used 165 % of a CPU core on average with `spin`, 103 % with `yield` and 2 %
with `blocking`. Against `spin`, output tok/s was 1.8 % lower with `yield` and 1.2 % lower with
`blocking`, and mean time to first token moved by at most 0.5 %.

```bash
INFERNIX_CUDA_SYNC=blocking ./build/apps/infernix models/qwen3_8_27b_nvfp4.ninfer --prompt "Hello"
```

The `load detail` record (`--log-level debug`) reports the selected mode. Empty or unrecognized values, or failure to apply
the schedule, fail startup. This controls device scheduling (including stream synchronization);
it does not override individual CUDA event creation flags.

## Context and memory

The Qwen3.6, Qwen3.8 and Qwen3.5-122B artifacts (Qwen3.8-Flash-Next's included) have a native context limit of
262,144 tokens; Qwen4-35B-A3B (plain RoPE) and Inkling 2 Mini (no RoPE) reach 1,048,576 natively, the most the
engine serves, which no YaRN factor raises. The practical allocation
on one RTX 5090 depends on the selected artifact, media workload, output budget, and KV-cache type.
The artifact describes its model configuration and weight representations;
`--rope-yarn-factor F` opts into startup-fixed runtime YaRN with a finite factor in `[1,4]`
(default `1`, native RoPE unchanged). It does not modify the artifact or converter. The factor
extends the allowed context ceiling, but does not enlarge the default `--max-context` or KV pool;
request a larger context explicitly. Memory and selected speculative-backend limits still apply.
This is long-context extrapolation, not a guarantee of answer quality; evaluate your workload.
YaRN applies to the target model only: a DFlash or DFlash2 drafter keeps its own unscaled RoPE, as it
was trained (with the target's factor its draft acceptance collapsed even at 50K tokens: on the
Qwen3.8-27B NVFP4, YaRN 4 decoded 106 against 207 tok/s with it, YaRN 2 135 against 197).

`--kv-dtype` independently selects runtime KV storage. The prepared prompt must fit
`--max-context`; generation stops at the remaining context capacity when necessary.
Per token and KV head, K+V take 1024 bytes as `bf16`, 528 as `int8`, 516 as `fp8`, 402 as `k8v4`,
288 as `nvfp4` and 196 as `k4v2`. `k4v2` stores 4-bit K and 2-bit vector-quantized V (one
16-bit code per 8 rotated values). `nvfp4`, `k8v4` and `k4v2` read the attention
sinks (the first 64 keys) and the most recent 768 keys from a per-sequence INT8 window, about 40 MB per state
slot for the 27B models, which every running request and every Device snapshot slot holds; a prefix-cache snapshot in
RAM or on the SSD takes 30 MB of it. Inkling 2 and Muse Glimmer 1.5 have their own KV layouts and no such window.
`--kv-capacity N` controls the shared physical Main Text KV pool independently and is rounded up to
the 64-token page size. `--kv-capacity auto` loads the selected weights, measures the remaining GPU
memory, and directly chooses the largest legal page capacity for the complete enabled runtime
layout. This includes the selected speculative backend, fixed sequence state, unified workspace,
and CUDA Graph allowance, while leaving the automatic headroom (1 GiB with a display on the GPU, else 256 MiB)
unallocated. On Windows the budget it measures can leave out other programs' VRAM (on an RTX 5090 it
ignored another process's 3 GiB, though it did count 6 GiB); when NVML shows other programs holding
more than the headroom (by over 256 MiB), startup first maps the space in 64 MiB steps,
stops where Windows lowers the budget, and sizes the pool to that, so those programs keep their memory
(about 0.3 s more at startup). An explicit `--max-context` still gets one whole request's context, and
Windows pages the other programs out for the rest, as before. The pool never shrinks after startup or
at request time. The single-request
CLI normally leaves the option omitted so it follows
`--max-context`; the distinction matters primarily to a concurrent Engine or server.
`infernix-serve ... --plan FILE` runs this sizing for a server's options without loading the model
and writes the weights, KV capacity, reservation, RAM plan and the largest `--max-context` that fits
as JSON ([Sizing a start without loading](serving.md#sizing-a-start-without-loading)).

At Engine startup Infernix reserves model weights, persistent sequence state, one phase-reused
Program workspace, and a separate CUDA Graph driver allowance. With Vision enabled, that one
workspace contains a general execution prefix and a fixed item-output handoff region. Vision encode
may reuse the full backing before producing the output; Text/MTP/decode work remains inside the
general prefix while the handoff is live. The capacity is therefore the maximum legal simultaneous
extent, not the sum of Text, Vision scratch, and Vision output allocations. Text prefill uses
`min(--prefill-chunk,--max-context)`; Vision keeps the existing 32,768-token aggregate prompt budget
but plans Device execution for the registered 16,384-token maximum single item. Requests perform no
project-owned device allocation or growth. Context-cache capacity controls are intentionally absent
from this one-request interface; the persistent Engine and server routes own cross-request reuse and
optional Host backing.

All weight, sequence, workspace, and graph allocations are released when the Engine is destroyed.
