# Muse Glimmer 1.5 design

Meta's Muse Glimmer 1.5 30B, from its official NVFP4 release, resident on one RTX 5090 as the `muse_glimmer` family. Preparing the
artifacts and running the model are in the [user guide](../muse-glimmer.md). This document says what the model is, how the
implementation is built, what was measured, and what is still open.

## 1. The artifact

One file holds the text model, the vision tower and the DFlash2 drafter. The drafter can also be a companion file (`--draft-model`)
with the same bytes. The converter checks every input against a pinned SHA-256 and keeps the stored words: E2M1 codes, E4M3 block
scales, FP32 multipliers and the MLP's calibrated input scales. Nothing is requantized.

The release has no MTP heads. The drafter's 2-bit head screen is fitted from the stored head at startup, so no artifact holds one.

## 2. The model

- 52 layers, hidden 6656, MLP 19968, vocabulary 202048, context 1,048,576. 32 query heads share 2 key/value heads of
  dimension 128.
- Layers 3, 7, 11, ... (13 of them) attend to the whole context without a rotary embedding. The other 39 attend to the last
  2,048 positions, with one.
- The MLP's 156 projections are W4A4 with calibrated input scales. The attention projections and the head are W4A16. The
  release stores keys and values in BF16.
- A block norm's gain is `1 + weight`; the final norm's is `weight`.
- The head's logits are scaled and soft-capped in FP32.
- The drafter has 5 noncausal layers over a 16-token block and a 2,048-row window. It reads the target's output after layers
  1, 13, 25, 37 and 49, and uses the target's embedding and head.
- The vision tower has 50 layers of width 1536 (MXFP8 projections, W4A16 for the first MLP matrix) and gives up to 4,096
  tokens an image, or 256 for every two frames of a video.

## 3. Execution

**State.** The 13 global layers keep their rows in the shared page pool (`DeviceKVPagePool`, 64-token pages), through a page
table per lane. The 39 local layers keep theirs in per-lane rings of 2,112 slots: the window and 64 spare rows, 80.4 MiB a
lane whatever the context. A wide prompt call attends to its own local rows in scratch and stores them afterwards, because
they would overwrite rows it still reads.

**KV formats.** By default (`--kv-dtype int8`) the global layers hold INT8-G64 rows: 256 codes and four FP16 scales for K and for V,
6,864 bytes a token instead of 13,312. The local rings stay BF16, as their size does not grow with the context. Decoding expands a
unit's codes in the tile's own shared memory. A prompt call does not expand them (fast paths `prompt-int8-scores` and `prompt-pv8`):
the scores are integer products of the key codes with the query as int8 codes of 64 values, and the output is integer products of
the value codes with a 64-key unit's probabilities as uint8 codes. A row's codes come from that row alone, so its bits do not
depend on the call's width.

The other formats (`bf16p`, `fp8`, `nvfp4`, `k8v4`, `vq2`, `k4v2`) use the shared codecs of rows of 128 values
(`ops/inkling2/kv_codec.cuh`), and the attention expands them in place. `vq2` and `k4v2` hold rows turned by a Hadamard matrix: the query
is turned the same way and the output turned back. A `bf16p` row whose exponents do not fit has no packed form; the request that
wrote it fails, and its cached pages go.

**Calls.** A call is `batch` lanes of `width` consecutive positions. Every host decision (positions, lanes, pages, sampling)
reaches the kernels as device words in one upload, so one captured CUDA graph per (batch, width) runs anywhere in the context.
Decoding uses width 1. A round that chooses its drafts uses rows of four columns, 2 to 32 of them, several of which may continue
one lane; a fixed `--draft-tokens N` uses width N + 1. The graph is in two parts, so the GPU starts the first two layers while the host
launches the rest (`CallGraph`).

A prompt runs in calls of 2,048 tokens, or of 1,024 while other requests are active, so they wait less for their next token. Short
prompts, or short ends of cached ones, share one call (`prefill_joins`), decisions (`/v1/decide`) among them: up to 64 tokens a lane, or 256
where they end before position 2,112, so that the ring overwrites nothing. A lane's tokens fill as many short rows as they need and only its
last row is padded (`program/prompt_group.h`): seven tails of 8 tokens beside one of 64 are 120 columns, not 512. Each request has a readout
of its own. Neither choice changes a bit. After the last layer's keys and values only the rows the output head
reads go on; a call that gives no token ends there.

**Prompt projections.** They run on tensor-map (TMA) tiles of 128 or 256 tokens from 129 columns on. From 256 columns the MLP is two
launches: the gate and up projection's tile applies the SwiGLU, with the model's own BF16 roundings, and writes the product as the down
projection's 4-bit activations (`ops::rounded_mlp_fused_nvfp4`). With an adapter its three steps stay apart. A tile size is chosen for
how full the last round of blocks over the SMs is.

**Attention.** A row's keys are folded in segments, always in the same order, so a thread block can do all of a row's segments or a
few of them with the same result. A call of up to 16 tokens cuts every block over the SMs. A wider one does so with the blocks that do
not fill a round (`cut_blocks`), such as all 32 of a 64-token turn after a long cached conversation. None of this changes a bit, so one
position gives the same output in a call of any width.

**Drafting.** The target writes its keys and values in place: a rejected column needs no rollback, as its rows are written again before
anything reads them. Sampled requests draft too: a column is drawn from the target's own distribution and compared with the draft.

With `--draft-tokens auto` a round verifies a tree a request ([trees](tree-verification.md#muse-glimmer-15-trees)). The drafter's lattice comes
to the host, `DraftTree` orders its paths and the request's copies by probability, and `DraftPolicy` takes the call with the most expected
tokens a second over all lanes, from what each lane accepted and the calls' own times, measured at startup and by every round. The
drafter ranks 3, 7 or 15 of its block's positions, whichever pays. Where plain rounds are faster it stops proposing, and tries the
drafter again after 2, 4, 8 and then every 16 rounds; it leaves single lanes out of a proposal in the same way. A fixed `--draft-tokens N`
verifies chains, whose drafts go from the drafter to the call on the device.

Only the lanes that can verify drafts are in the drafter's batch. A lane whose copied text or plain step promises
nearly as much as its drafts would stays out of it. A request of one token, such as a decision, fills no drafter rows at all, except for a
snapshot. While the host reads a round's draw, the GPU already projects its columns for the drafter (`DFlash2Drafter::project`); the keys
and values enter the drafter's rings once the Engine has decided what each lane accepts, so no rejected column ever reaches a ring or a
snapshot. From 17 columns on the drafter's MLP takes two 4-bit terms, as the prompts' projections do. Up to 16 columns 16 bits run at the
memory's speed too.

The drafter's own keys and values of a prompt are computed behind the first token's draw, so the drafter does not delay it. Only a
call that takes a prefix snapshot fills them first, as the snapshot holds them. Above 256 columns their projection from the target's
outputs uses two 4-bit terms, which can change what is drafted and never what is generated. The rows of short prompts that shared a call
enter the drafter in as few calls as hold them (`fill_contexts`).

The drafter ranks its candidates through a 2-bit copy of the output head and computes exact logits for the survivors
(`--no-head-screens` turns that off); the drafts are the same. `--ngram-draft-tokens` also proposes text copied from the request
itself, up to 63 tokens, when the round policy expects it to beat the drafter. With `--ngram-archive-mib` the copies may also come from
the session's earlier requests, where those match more of the last tokens than the request's own text does.

**The draw.** Every sampled column of a call is drawn on the GPU in one go. Presence and frequency penalties are taken off the logits first
(`ops::apply_token_penalties`): a column's counts are the lane's, which the commit keeps, and the drafts before it in its row, so a
penalised request verifies drafts like any other and gets the tokens it would get one at a time. The drafter's candidates do not see the
penalties: with them fewer drafts were accepted. A row whose winner is all that is read takes it from the head's own kernel, which
soft-caps, compares and writes no logits (`ops::rg16_head`). Rows with a top-k of at most 64 go through `ops::sample_top_k`, which finds the candidates in one
pass over the logits; other rows take the support mask and the general draw. Each row of a call takes its own route, and all give the same
tokens. A step-constrained row (`/v1/decide` with steps) has its
logits constrained and its record written on the GPU as well. It verifies no drafts, because it reports every draw.

**Tokens do not depend on scheduling.** A decode or verification call computes each column with the same bits at any width and
batch (`A16ColumnInvariant`), so drafting, other lanes and preemption do not change a request's tokens. Prompt calls compute the
two attention projections from 4-bit activations in two terms (`AllowA4Residual`, `ops/linear/nvfp4/nvfp4_column_terms.cuh`,
the fast path `prompt-a4-residual`). A column's scale and terms come from that column alone, so its bits do not depend on how a
prompt was cut or grouped either. The prefix cache is the exception: an earlier answer it holds was computed by decoding, and
the same tokens in a prompt are not. `--reproducible` runs prompts with the decode route's 16-bit activations.
When a paused request is recomputed, the positions after its prompt use the decode kernels again, so it continues as it would
have without the pause.

**Prefix cache.** The shared paged cache (`runtime::paged_prefix`) with its Host and SSD tiers, and pressure relief when the
machine runs short of RAM. A continued prompt restores the local rings' rows as well as the global pages. A snapshot before position 2,048
moves only the rows written so far (`LaneImagePart::position_bytes`): 256 tokens in, 14.8 MiB of a lane's 120.4 with the drafter's.

A prompt call is cut for a snapshot only where the snapshot lies more than 64 tokens before the call's end, and only for one the Host store
has room for or values above what it holds (`has_host_image_room`); a nearer one is taken from the rings as the call leaves them. The target's ring keeps 64 positions more than its window for that. The drafter's ring does not: the few oldest
of the 2,048 rows it conditions on may then be newer ones, which can change a draft and never a token.

Snapshots are planned where later prompts are likely to leave this one: at the generation opener, at the end of a leading system turn of 64
tokens or more (with its tools), behind the last image or video, and at the client's cache breakpoints, `/v1/decide`'s behind its evidence
among them. The template's own system text of about 150 tokens is such a turn, so every request without a system message resumes behind it. A breakpoint inside a message lies before any token its text shares with what follows.

A snapshot never ends inside an image or in the rest of the block an image begins in: its key would be the tokens alone, which are
the same for every image of that size.

**Adapters.** `--lora` adds an adapter's terms after each projection, at every width. `--ablate` cuts a sidecar's direction from
each block's normed output inside the fused residual kernel. With `--dynamic-ablation on` the cut reads one byte a lane, so one set
of captured graphs serves cut and stock requests. A prompt call copies the gate's layers at each user message's end
(`TrunkProbe`); when a score reaches the threshold the call is dropped, the Engine pauses the lane, and its resume computes the
prompt with the cut under cache keys of its own.

**The lossless route.** `--lossless` ([definition](lossless-route.md#2c-muse-glimmer-15-operations)) runs the same lane state
through exact operations, in eager calls of 256 columns. Each lane's stored keys are gathered beside the call's own, so one
attention kernel serves both kinds of layer. An adapter's two products are exact sums rounded once. `--reference` adds what the
release's format prescribes, the MLP's 4-bit inputs and V's FP16 storage, each rounded once too (scoring only).

**Scoring.** A scoring call runs the trunk at the full prompt width and the head over 64 columns at a time; log-probabilities and
ranks are computed on the device. A window that begins like the last one goes on from there: the pages stay in the lane, and the rings come back
from a host copy (84 MB) that the first repeat of 1,024 tokens or more saves (`ScoredWindow`).

**Constrained turns.** A turn is a chain of messages to a recipient: the model itself (reasoning), commentary, the user, or a
tool. Schemas, strict tools and forced tool choice compile to one grammar over that chain. Tool calls use the model's own XML
form (`JSONFormat::kAtemXML` in the vendored xgrammar). Anything the model writes outside the form becomes text.
Commentary is published as content, which the release's own response template drops.

**Media.** The frontend decodes, resizes (Lanczos) and cuts patches on the CPU, and keeps them as bytes, a still image's single frame once. The
tower normalizes them on the GPU, where a still's patch gets its second frame, encodes an item when a prompt call first needs its rows, and writes the rows over the text embeddings before layer 0. The
tower never attends across frame groups, so a video is encoded in runs of groups within the buffers of one image. Where prompts with
media alternate, the rows of a run not read yet wait in host memory, so no run is encoded twice. With `--vision-offload on` its weights
lie in pinned RAM, and each of the 50 blocks is copied into one of two device slots while the block before it runs (a 4,096-token image:
795 ms against 790, 198 MiB of weights on the device against 1,650). The prefix cache's block keys include each item's place, size and
patches.

## 4. Limits

The Engine refuses these options by name:

- **Not applicable to this model:** expert, n-gram table and loop-adapter options, `--vision-max-merged` (the processor fixes an
  image's tokens), and `--rope-yarn-factor` (the context is already 1,048,576 tokens).
- **Excluded by the route's definition**, as for every family: `--vision`, drafting and `--ablate` beside `--lossless`.
- **Tree sizes** (`--draft-tree-nodes`) beside `--lossless` or a fixed `--draft-tokens`, which verify none, and `--draft-tree-paths` and
  `--ngram-tree-nodes`, which its trees do not need.

## 5. Measurements

Windows 11, RTX 5090 (PCIe Gen5 x8), CUDA 13.4, `sm_120a`, 19 and 20 December 2026, greedy unless stated otherwise.

### 5.1 Quality

**Against the exact route.** Two windows of 4,096 tokens (7,253 scored) of the repository's documentation, BF16 KV:

| Route | Perplexity | Mean KL from `--lossless` (nats) | Same top token |
|---|---:|---:|---:|
| `--lossless` | 7.5076 | | |
| default: prompts' attention projections from 4-bit activations in two terms | 7.6104 | 0.0174 | 0.935 |
| `--reproducible`: 16-bit activations | 7.6460 | 0.0176 | 0.940 |

**Between the paths.** INT8 KV unless the row says otherwise; each fast path alone on top of the 16-bit prompts of `--reproducible`, then
all three. Perplexity and KL from the 16-bit row over 250,718 tokens (63 windows of 4,096 tokens, 8 of 32,768). KL from exact
arithmetic, 4-bit MLP inputs included, over 8,184 tokens:

| Prompt path | Perplexity, 4,096 | 32,768 | KL from 16-bit, 4,096 | 32,768 | KL from exact arithmetic |
|---|---:|---:|---:|---:|---:|
| 16-bit | 4.8260 | 4.2996 | | | 0.0366 |
| `prompt-a4-residual` | 4.8288 | 4.2958 | 0.0313 | 0.0263 | 0.0385 |
| `prompt-int8-scores` | 4.8252 | 4.3014 | 0.0308 | 0.0258 | 0.0377 |
| `prompt-pv8` | 4.8276 | 4.2983 | 0.0306 | 0.0256 | 0.0382 |
| all three (default) | 4.8273 | 4.2997 | 0.0312 | 0.0261 | 0.0381 |
| 16-bit, `--kv-dtype bf16` | 4.8226 | 4.3004 | 0.0305 | 0.0256 | 0.0380 |

No row's perplexity is more than 0.09 % from the 16-bit one's. Every change moves the output by the same KL, a finer KV format
included, so the figure is not a path's own error: the MLP's 4-bit inputs turn any small difference into other codes. By domain the
default route's perplexity differs from the 16-bit one's by +0.18 % (English reference), +0.06 % (long-form English), −0.24 %
(Chinese) and +0.21 % (code).

**The other KV formats**, perplexity against `bf16`:

| `--kv-dtype` | 4,096 | against `bf16` | 32,768 | against `bf16` |
|---|---:|---:|---:|---:|
| `bf16p` | 4.8248 | the same | | |
| `k8v4` | 4.8233 | −0.03 % | 4.3022 | +0.03 % |
| `fp8` | 4.8309 | +0.13 % | 4.3029 | +0.05 % |
| `nvfp4` | 4.8393 | +0.30 % | 4.3067 | +0.14 % |
| `k4v2` | 4.8545 | +0.61 % | 4.3258 | +0.58 % |
| `vq2` | 4.9678 | +2.96 % | 4.4204 | +2.78 % |

**Against the BF16 model** the release was quantized from, on 224 positions of 12 held-out prompts: mean KL 0.0876 on the default route
and 0.0637 with 16-bit activations, median 0.0105 and 0.0112. A few positions set the means, so 224 positions do not separate the two.

**The vision tower.** The CPU reference the tests use is within 0.003 (relative L2) of the release's own code for the embedded patches and
for everything after the last block. For what one block adds it is within 0.026 on average and 0.040 at worst. The GPU tower's blocks are
within 0.037 of that reference. Fifty blocks multiply any rounding: changing the last bit of the first block's input moves the
reference's own rows by about as much as the GPU tower differs from it (0.26 for a small image, 0.08 for a video).

### 5.2 Speed

One request. The prompts of a row end at the same tokens.

| Prompt | First token, `bf16` | `int8` (default) | Decode, no drafter, `bf16` | `int8` | Decode, DFlash2, `bf16` | `int8` |
|---|---:|---:|---:|---:|---:|---:|
| 256 | 20.5 ms | 20.5 ms | 96.5 tok/s | 96.3 tok/s | 359 tok/s | 386 tok/s |
| 1,024 | 66.5 ms | 66.4 ms | 96.3 tok/s | 96.0 tok/s | | 369 tok/s |
| 2,048 | 121.6 ms | 121.6 ms | 95.8 tok/s | 95.7 tok/s | | |
| 4,096 | 260 ms | 261 ms | 95.5 tok/s | 95.4 tok/s | 315 tok/s | 331 tok/s |
| 32,768 | 2,800 ms | 2,642 ms | 91.9 tok/s | 91.3 tok/s | 264 tok/s | |
| 131,072 (one run) | 18,218 ms | 15,387 ms | 80.9 tok/s | 80.5 tok/s | | |

Only the last column was measured after the last group of speed changes. Those make the `bf16` drafted rates too low and the first
tokens 1 to 2 % too long. The drafted rates are means over 24 texts and depend strongly on the text: single passages gave 177 to 791 tok/s.
The first token comes as soon with the drafter loaded as without it. Without the drafter decoding is near the limit the memory sets:
reading the weights once a token allows about 120 tok/s.

The other KV formats save memory, not time, because only INT8 has integer attention:

| `--kv-dtype` | First token, 4,096 | 32,768 | Decode, no drafter, 4,096 | 32,768 |
|---|---:|---:|---:|---:|
| `bf16p` | 265 ms | 3,001 ms | 94.5 tok/s | 88.8 tok/s |
| `k8v4` | 264 ms | 2,890 ms | 95.2 tok/s | 90.4 tok/s |
| `fp8` | 264 ms | 2,905 ms | 95.2 tok/s | 90.3 tok/s |
| `nvfp4` | 262 ms | 2,844 ms | 95.2 tok/s | 90.4 tok/s |
| `k4v2` | 265 ms | 2,947 ms | 91.9 tok/s | 86.7 tok/s |
| `vq2` | 266 ms | 2,942 ms | 91.8 tok/s | 86.7 tok/s |

A new turn after a cached conversation, the prompt call alone:

| New tokens | after 8,192 | after 32,768 | after 131,072 |
|---|---:|---:|---:|
| 64 | 15.7 ms | 17.9 ms | 26.6 ms |
| 400 | 46.7 ms | 57.7 ms | 104.8 ms |

Several requests with the drafter, 1,024-token prompts and 256 new tokens each, the sum over the requests: 424 tok/s for two, 681 for four
and 1,015 for eight. Eight sampled requests gave 736 tok/s.

Through `infernix-serve` with eight lanes:

| | Time |
|---|---:|
| A decision (`/v1/decide`) of one question | 39 ms |
| A decision of eight questions over one text | 310 ms |
| First token of a first turn of about 400 tokens | 51 ms |
| First token of a second turn that adds a long message | 42 ms |
| First token of a second turn that adds a short one | 31 ms |
| From the start to the first accepted request | 6.5 s |

What the larger changes gave, each against the same build without it or the build before it:

| | Before | After |
|---|---:|---:|
| Prompt attention projections from two 4-bit terms, first token after 32,768 tokens | 4,010 ms | 2,987 ms |
| An INT8 history's attention on integer tensor cores, after 131,072 tokens | 18,723 ms | 15,420 ms |
| A short call's attention blocks cut over the SMs, 64 tokens after 131,072 | 85.3 ms | 26.6 ms |
| The MLP in two launches, after 4,096 tokens | 280.7 ms | 267.3 ms |
| Four 16-token prompts in one call, first token | 52 ms | 18 ms |
| Eight decisions of 64 tokens in one prompt call | 112.3 ms | 36.6 ms |
| A request with a presence penalty, which now drafts, greedy, 12 texts | 94.5 tok/s | 289.3 tok/s |
| The last group of kernel changes, drafted decoding after 4,096 tokens, 24 texts | 311 tok/s | 331 tok/s |
| Draft lengths of their own for eight lanes, 5 texts | 937 tok/s | 1,015 tok/s |
| Vision tower on tensor cores, a 4,096-token image | 24 s | 0.79 s |
| Scoring in whole prompt calls | 712 tok/s | 9,390 tok/s |

Small costs: the cut attention blocks gain nothing where a call fills its rounds or the history is short (400 tokens after 2,048 and 8,192 took
0.2 and 0.7 % longer). `--lossless` takes a prompt at about 45 tokens a second.

Tried and left out:

- Draft trees by default: with 16 nodes the 24 texts gave 358.8 tok/s at 256 tokens and 314.0 at 4,096, against 359.6 and 314.8 without.
  The trees stay an option.
- Copies of the request's own text: 48 to 53 % faster where the text repeats, but 2.2 % slower on ordinary text with eight requests,
  so `--ngram-draft-tokens` is off by default.
- FP16 accumulation of the attention's value products: first token 0.9 % sooner after 32,768 tokens, but one case of its accuracy test
  failed.
- Attention in blocks of 8 or 16 positions: 1 and 8 % slower after 32,768 tokens. Blocks counted from a call's first position: within 1 % either
  way.
- The 128-token tile for the MLP's down projection above 1,152 columns: slower than the 256-token one.
- 8-bit activations for the drafter's MLP, and a third 4-bit term for the prompts' projections: no gain.
- The last two prompt calls cut evenly where the last one would be short: 2 to 5 % slower.
- The drafter's two candidate tables in host memory (197 MiB of VRAM saved): 282.5 tok/s against 292.6.
- A round's price by the sum of its lanes' contexts instead of the longest one: a round of eight takes 34.4 ms after 2,048 tokens and 34.7 after
  32,768, so there is little to price.
- Judged from traces, not built: queueing a prompt call behind the one before it (0.15 % of a prompt), one fused MLP kernel for a round's
  columns (at most 0.9 %), and packing the next attention input in the residual kernel (at most 0.8 % of a prompt).

### 5.3 Memory

The longest context `--max-context auto` finds with the drafter and vision loaded, and 256 MiB left free:

| Requests | BF16 | BF16, `--vision-offload on --embedding-host` | INT8 |
|---|---:|---:|---:|
| 1 | 879,217 | 1,048,576 | 1,048,576 |
| 4 | 838,257 | 1,009,457 | 1,048,576 |
| 8 | 783,665 | 954,801 | 1,048,576 |

The requests share that room. Without drafter and vision one request has the whole 1,048,576 tokens in BF16 too.

### 5.4 Checked on the real weights

- Greedy and sampled requests give the same tokens plain and drafted, alone and with others, paused and recomputed, and
  continued from the prefix cache; so do constrained requests' logits, with BF16 and with INT8 rows.
- `--lossless`: the same bits in calls of 1 to 2,300 tokens, beside other requests, from the prefix cache and after a pause. Its
  kernels are checked against exact arithmetic (73 cases).
- Draft trees, with side paths winning rounds: the same tokens as plain decoding, greedy and sampled.
- Adapters: a zero adapter changes no bit of the logits, by default and with `--lossless`, and another one moves the lossless logits as it
  moves the default route's.
- The coded KV formats' attention meets its FP64 criterion over the decoded rows. The stored rows of `vq2` and `k4v2` equal the host
  encoder's bit for bit.
- Through `infernix-serve`: text, images, video, a scanned PDF, JSON schemas, tool calls, `/v1/decide`, editing a file, a replaced chat
  template, the session archive, and four requests answering the same alone and together.
- The one-file artifact: its objects equal the separate files' bit for bit, and 300 greedy tokens are the same with the bundled drafter,
  with the companion and without one.

### 5.5 Not measured

- Another engine's quality on this release.
- Eight requests that copy or draft trees since the last group of changes.

## 6. Built and not measured

On branch `perf/muse-opt-2026-12-21`, 21 December 2026. **None of this has run on the GPU yet**, so §5's figures are those of the code before
it. The host parts passed their CPU tests. Each row stays only if it is measured faster on its workload without an unexplained loss on the
others; a loser goes with its code. `INFERNIX_TRIAL` (`src/core/trial.h`, temporary) switches the rows with a name for that.

| | Change | Where it should pay | Switch |
|---|---|---|---|
| 1 | A tree a request in every round that drafts, one to eight requests, best nodes first; copies are its branches | drafted decoding | baseline build |
| 2 | Attention projections of 17 to 128 columns on the slice ring instead of sliced tiles (the same bits) | wide rounds | `K1` |
| 3 | Head tile kernel at 32 and 64 columns, 13 groups a block (15 spill inside the loop) | wide rounds | `K2`, `K2G` |
| 4 | The head finds a greedy winner itself and writes no logits | greedy rounds | `K4` |
| 5 | The drafter's MLP from two 4-bit terms from 33 columns on (changes drafts, never tokens) | proposals of three requests or more | `K3` |
| 6 | The drafter ranks 3, 7 or 15 positions | hard text, many requests | baseline build |
| 7 | A sampled request's drafts share the noise of the target's draw, with its top-k, top-p and min-p | sampled decoding | `D5` |
| 8 | Penalties applied to the drafter's candidates | penalised requests | `D8` |
| 9 | A request whose drafts are rarely taken stays out of the proposal | easy and hard text together | baseline build |
| 10 | Each row of a mixed round drawn on its own route | small top-k beside top-p | `S3` |
| 11 | Snapshots at the end of the shared evidence, and at the client's breakpoints | decision groups, long system prompts | `S1` |
| 12 | Unequal short prompts packed into one call, and whole prompts of up to 256 tokens | decisions, bursts of short requests | `S9` |
| 13 | Scoring goes on from the last window's shared beginning | scored continuations | `S2` |
| 14 | A still image's frame stored and sent once | large photos | baseline build |

What is known without the GPU. Building eight trees and choosing their call takes the host 57 us a round (73 with penalties). Packing takes two thirds
of the columns, 21.0 against 31.1 million, over random groups that both ways take. The planned VRAM changes by +31 MiB for one request, +71 for two,
+44 for four and −10 for eight, for the logits of wider calls, and a lane reserves up to one page of 64 tokens more.

What to look for: 1 and 6 can lose where text is so predictable that a chain of 15 is right each time; 5 can lower acceptance; 11 costs the
first request a call more; 12 can lose where fewer columns leave the prompt projections below their 129-column tiles; 13 costs a copy of
84 MB at the first repeat.

Judged and not built:

- **One attention block for two requests that share their pages.** It needs the registers and the products of a block of eight positions, which
  was slower (§5.2). The order of the blocks cannot matter either: a group's all run at once. `muse_route_bench --resume 32768 --group`
  with and without `--shared` tells whether shared pages read faster at all.
- **A second drafter block** behind the first where that one is near certain: in another engine it ran in 1 % of the rounds.
- **Splitting copy-only rounds**: a round of trees already gives each request the rows its copies are worth.

The checks before any of it is kept: the changed Ops against their oracles (`infernix_ops_linear_test`, `_projection_`, `_sampling_`,
`_recurrent_`), `infernix_muse_glimmer_target_attention_mma_test`, `infernix_muse_glimmer_program_real_test`, `--lossless` bits unchanged,
and drafted rates over 24 texts, five warmed pairs, paired medians.
