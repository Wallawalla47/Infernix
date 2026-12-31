# Muse Glimmer 1.5 design

Meta's Muse Glimmer 1.5 30B, from its official NVFP4 release, resident on one RTX 5090 as the `muse_glimmer` family. Preparing the
artifacts and running the model are in the [user guide](../muse-glimmer.md). This document says what the model is, how the
implementation is built, what was measured, and what is still open.

## 1. The artifact

One file holds the text model, the vision tower and the DFlash2 drafter. The drafter can also be a companion file (`--draft-model`)
with the same bytes. The converter checks every input against a pinned SHA-256 and keeps the stored words: E2M1 codes, E4M3 block
scales, FP32 multipliers and the MLP's calibrated input scales. Nothing is requantized.

The release has no MTP heads. The drafter's 2-bit head screen is fitted from the stored head at startup, so no artifact holds one.

A second artifact has the text in 8 bits, quantized from Meta's BF16 release by the recipe `muse_glimmer_1_5_int8`: every matrix as signed 8-bit
integers with an FP16 scale for each 128 values (`q8_g128_fp16`, 8.125 bits a weight), the embedding and norms in BF16. Its tower and
drafter are the NVFP4 release's. Everything below holds for it too unless [section 3.1](#31-8-bit-weights) says otherwise.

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
table per lane. The 39 local layers keep theirs in per-lane rings of 2,176 slots: the window and 128 spare rows, 82.9 MiB a
lane whatever the context. A wide prompt call attends to its own local rows in scratch and stores them afterwards, because
they would overwrite rows it still reads.

**KV formats.** By default (`--kv-dtype int8`) the global layers hold INT8-G64 rows: 256 codes and four FP16 scales for K and for V,
6,864 bytes a token instead of 13,312. The local rings stay BF16, as their size does not grow with the context. No call expands the
codes: the scores are integer products of the key codes with the query in fixed point, and the output is integer products of the value codes
with a 64-key unit's probabilities in fixed point, exact in INT32. Replies, and every call under `--reproducible`, take two bytes of each: the query against the largest of
64 values / 32,639, the probabilities, times the value scales, against the unit's largest scale / 65,535. A prompt call takes one byte (fast paths
`prompt-int8-scores` and `prompt-pv8`). A row's codes come from that row and its keys alone, so its bits do not
depend on the call's width. Its sums are in absolute units: a normalized query and key score at most 63 binades either way, which
FP32 holds, so no later unit rescales what is there.

The other formats (`bf16p`, `fp8`, `nvfp4`, `k8v4`, `k4v2`) use the shared codecs of rows of 128 values
(`ops/inkling2/kv_codec.cuh`), and the attention expands them in place. `k4v2` holds rows turned by a Hadamard matrix: the query
is turned the same way and the output turned back. A `bf16p` row whose exponents do not fit has no packed form; the request that
wrote it fails, and its cached pages go.

**Calls.** A call is `batch` lanes of `width` consecutive positions. Every host decision (positions, lanes, pages, sampling)
reaches the kernels as device words in one upload, so one captured CUDA graph per (batch, width) runs anywhere in the context.
Decoding uses width 1. A round that chooses its drafts uses rows of four columns, 2 to 32 of them, several of which may continue
one lane; a fixed `--draft-tokens N` uses width N + 1. The graph is in two parts, so the GPU starts the first two layers while the host
launches the rest (`CallGraph`).

A prompt runs in calls of 2,048 tokens, beside other requests too (a Program can take 1,024 there, `ProgramSpec::shared_chunk`; a server
starts without it). Measured on 23 December 2026 with four clients and prompts of about 5,000 tokens, `--prefill-chunk 1024` against the
default, four starts each: a reply's longest pause 92 in place of 152 ms, but 8.0 % less text in all and a cold prompt's first token 9 %
later. The faster setting stays the default (IC-D38).

The drafter's context is filled only near the next snapshot a request plans. One added later for a waiting request that shares the prompt
can so hold up to 2,048 rows of an earlier request. Filling every column instead made prompts 0.2 to 1.3 % slower (later in 33 of 36
pairs, median 4.5 ms), and four such requests drafted exactly as well either way. It stays as it is (IC-D44).

Short prompts, or short ends of cached ones, share one call (`prefill_joins`), decisions (`/v1/decide`) among them, unless they verify a header (`prompt-headers`, below): up to 128 tokens a lane, or 256
where they end before position 2,176, so that the ring overwrites nothing. A lane's tokens fill as many short rows as they need and only its
last row is padded (`program/prompt_group.h`): seven tails of 8 tokens beside one of 64 are 120 columns, not 512. Each request has a readout
of its own. Neither choice changes a bit. After the last layer's keys and values only the rows the output head
reads go on; a call that gives no token ends there.

**Projections.** The two attention projections take their activations as two 4-bit terms, the second holding what the first left, on the
4-bit tensor cores (fast path `attention-a4-residual`, `ops/linear/nvfp4/nvfp4_column_terms.h`), and the output head as three
(`head-a4-residual-3`, `ops::rg16_head_terms`). One read of the matrix then serves up to 128 columns, where 16-bit activations need
more time for the arithmetic than for the read from about 24 columns on. A column's scale is a power of two: the input projection's and
the head's its own, the output projection's one of its layer's, from a bound of the values it can hold (`projection_bound`; an adapter
lowers it only where its own bound asks for that).

The kernel before a projection writes its input's codes, which saves a launch: the residual norm those of the attention's and of a narrow
MLP's input, the attention's last kernel those of the output projection. The MLP is two launches at every width: the gate and up
projection's tile applies the SwiGLU, with the model's own BF16 roundings, and writes the product as the down projection's 4-bit
activations (`ops::rounded_mlp_fused_nvfp4`). With an adapter its three steps stay apart. Calls of more than 128 columns run on tensor-map
(TMA) tiles of 128 or 256 tokens. A tile size is chosen for how full the last round of blocks over the SMs is.

**`--a8-activations` and `--a16-activations`** give the MLP's two inputs two or three terms in every call (`ops::detail::rounded_mlp_terms_nvfp4`),
and with three the attention projections take three as well (`TrunkCall::mlp_terms`, `fine_terms`). The gate and up projection's input has a
scale of its own for each column, as the attention's has. The product's cannot: a tile of that projection holds 32 to 64 of a column's 19,968
values when it encodes them. All its columns share a power of two from the release's calibration, under which a term holds 4 to 8 times the
largest value the calibration saw; what passes that goes to the next term. The product's planes lie over the attention's finished rows, so a call
needs no more memory. Every call of a start with `--a8-activations` uses the same count. A reply's calls have tiles of their own (below), so a column has the
same bits in decoding, a draft round and a recomputed reply, but other ones in a prompt.

**In replies `--a16-activations` gives the MLP its inputs' BF16 values** (fast path `reply-mlp-bf16`, 26 and 27 December; `ops::detail::rounded_mlp_nvfp4_f16`, `ReplyTiles::Bf16`):
closer to the exact products than three terms, and faster at the widths of nearly all rounds. The header `nvfp4_f16.h` has the arithmetic, `nvfp4_f16_tile.cuh` the tile. Prompts keep three
terms, which are faster above 64 columns. The replies' attention projections take three as well since 27 December (the option is 16-bit class arithmetic everywhere), two before and by
default: BF16 values are slower there at every width, and the third term costs 2 to 10 µs a layer. The residual step writes the values as the tile's columns (`NextPlanes::Form::F16`). Beside other prompts the path is a choice
(`--fast-path reply-mlp-bf16`).

**By default** (fast path `reply-mlp-a4-residual`, 26 December, the owner's choice for quality) decoding, verification and recomputed replies take two
terms in the MLP and prompts the release's one (`ProgramSpec::reply_terms`). A cached reply then holds other bits than a prompt that repeats it, with
every KV format, so the start counts as one whose prompts differ (`prompts_differ`) and the cache keeps replies as `free-cache-resume`.

**The replies' tiles** (27 December; `ops::detail::rounded_mlp_nvfp4_term_records`, `TrunkCall::tiles`). Wherever a reply's MLP takes two terms, by default and under
`--a8-activations`, its calls run on tiles made for few columns: `nvfp4_reply_tile.cuh` has what they share with those of BF16 values, `nvfp4_terms_tile.cuh` the
arithmetic, `nvfp4_terms_tile.h` the contract. The gate and up projection keeps every bit of the prompts' tiles; the down projection sums three slices of K apart, which
rounds four outputs in a thousand the other way and is no less exact (`infernix_linear_nvfp4_terms_tile_test`). The residual step writes the input as the tile's records
(`NextPlanes::Form::Records`). Rounds may also have 48 or 96 columns (`tree_call_rows`). The tiles' calls of 96 and 128
columns take device memory of their own as they first run, 78 MiB together (50 with BF16 values), however many graphs there are; a graph itself takes about half a MiB
(29 December 2026, `graph_bytes`, which bounds both; `infernix_muse_glimmer_graph_memory_real_test` holds it to that).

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

A tree reserves no node for `<|eot|>`. Its parent can already draw that token, and other continuations can use
the column. The stop policy still decides whether to continue with another round.

With one lane, startup times each tree width twice and keeps the faster measurement. Below 8,192
tokens the first live measurement updates that estimate with the same moving average as subsequent
rounds. A single stall can otherwise make a narrow tree look so expensive it is never tried again.
Longer contexts still learn from their first live call. This costs one extra startup launch per tree
width and changes no verification math.

Only the lanes that can verify drafts are in the drafter's batch. A lane whose copied text or plain step promises
nearly as much as its drafts would stays out of it. A request of one token, such as a decision, fills no drafter rows at all, except for a
snapshot. While the host reads a round's draw, the GPU already projects its columns for the drafter (`DFlash2Drafter::project`); the keys
and values enter the drafter's rings once the Engine has decided what each lane accepts, so no rejected column ever reaches a ring or a
snapshot. From 16 or 17 columns on the drafter's MLP and attention projections take two 4-bit terms, as the target's do. In narrower
calls 16 bits run at the memory's speed too.

The drafter's own keys and values of a prompt are computed behind the first token's draw, so the drafter does not delay it. Only a
call that takes a prefix snapshot fills them first, as the snapshot holds them. Above 256 columns their projection from the target's
outputs uses two 4-bit terms, which can change what is drafted and never what is generated. The rows of short prompts that shared a call
enter the drafter in as few calls as hold them (`fill_contexts`).

**Header drafts** (`prompt-headers`, the NVFP4 weights' default since 30 December 2026, a choice with the 8-bit ones; [measurements](#52-speed)). Nearly every reply opens its reasoning with the same three tokens, ` to`, `=self` and
`<|message|>`, and a client sees text only behind them. The first token came from the prompt's call and the header from the next round. With this path
the prompt's last call holds the header's tokens as three more columns and verifies them as a round verifies drafts: each column's draw is the
target's own, with the purpose and position it has in a round, and the first that differs ends the row. The keys of a refused column lie past
the lane's end, where the next call writes its own. The three columns take the prompt's arithmetic, so on the NVFP4 weights their MLP has 4-bit inputs
where a reply's has the 8-bit class, and a recomputed reply gives them the prompt's kernels again (`Lane::headed`): a reply does not depend on pauses, on the
prompt's calls or on other lanes. A request whose later draws depend on earlier ones (a grammar, penalties, a readout), whose
reasoning is closed at once or whose reply is shorter than the header goes without, and a prompt with a header runs alone, not in a prompt group.

After a control closes reasoning at `<|start|>assistant`, ordinary decode can verify the recipient in one round. On the default route the
output session permits up to three draws here. Reopening reasoning requires at least two tokens for ` to=self` and a separate
`<|message|>`. The frontend checks the vocabulary once at load and reduces the limit to two if one token can spell that recipient.
The model can still choose a tool, an answer or more reasoning. The reproducible route keeps its existing limit.

With one active decode row, adaptive DFlash2 and header verification, a short reasoning close can also carry the proposal
` to=user`. The target checks it using reply arithmetic and stops at the first difference. Only the committed prefix
enters the drafter history. Media, step constraints, penalties and a cut prompt keep their separate calls.
When graphs are enabled without adapters or a gate, one additional graph handles the usual six columns
(the anchor, three control tokens and two recipient tokens). It emits logits for the last three positions.
Other control lengths use the eager call.

The drafter ranks its candidates through a 2-bit copy of the output head and computes exact logits for the survivors
(`--no-head-screens` turns that off); the drafts are the same. `--ngram-draft-tokens` also proposes text copied from the request
itself, up to 127 tokens, when the round policy expects it to beat the drafter. With `--ngram-archive-mib` the copies may also come from
the session's earlier requests, where those match more of the last tokens than the request's own text does.

**The draw.** Every sampled column of a call is drawn on the GPU in one go. Presence and frequency penalties are taken off the logits first
(`ops::apply_token_penalties`): a column's counts are the lane's, which the commit keeps, and the drafts before it in its row, so a
penalised request verifies drafts like any other and gets the tokens it would get one at a time. The drafter's candidates do not see the
penalties: with them fewer drafts were accepted. A row whose winner is all that is read takes it from the head's own kernel, which
soft-caps, compares and writes no logits. Rows with a top-k of at most 64 go through `ops::sample_top_k`, which finds the candidates in one
pass over the logits; other rows take the support mask and the general draw. Each row of a call takes its own route, and all give the same
tokens. A step-constrained row (`/v1/decide` with steps) has its
logits constrained and its record written on the GPU as well. It verifies no drafts, because it reports every draw.

**Tokens do not depend on scheduling.** Every call computes a column with the same bits at any width and batch, in prompts and
decoding alike: the terms' tiles add up a column in one order, and its scale comes from that column or its layer. So drafting, other lanes,
preemption and how a prompt was cut or grouped do not change a request's tokens. What the prefix cache holds can: with INT8 KV a prompt's attention takes
one byte of the query and of the probabilities where a reply's takes two, and with the NVFP4 weights replies take two terms in the MLP and prompts one, so a cached answer's tokens can differ
from the same tokens in a prompt. `--reproducible` computes the attention projections and the head with 16-bit activations and leaves the
prompts' one-byte attention and the replies' second term out. When a paused request is recomputed, the positions after its prompt use the decode kernels again, so it continues
as it would have without the pause.

**Prefix cache.** The shared paged cache (`runtime::paged_prefix`) with its Host and SSD tiers, and pressure relief when the
machine runs short of RAM. A continued prompt restores the local rings' rows as well as the global pages. A snapshot before position 2,048
moves only the rows written so far (`LaneImagePart::position_bytes`): 256 tokens in, 14.8 MiB of a lane's 120.4 with the drafter's.

A prompt call is cut for a snapshot only where the snapshot lies more than 64 tokens before the call's end, and only for one the Host store
has room for or values above what it holds (`has_host_image_room`); a nearer one is taken from the rings as the call leaves them. The target's ring keeps 64 positions more than its window for that. The drafter's ring does not: the few oldest
of the 2,048 rows it conditions on may then be newer ones, which can change a draft and never a token.

A finished reply leaves a snapshot too (`Program::capture_reply`), under the keys a later prompt that holds the reply has, and so does a
pause inside a reply, whose resume then computes nothing again. The state is the one a prompt would compute, bit for bit, under `--reproducible`; on
the default route prompts use other arithmetic than replies, and it is the fast path `free-cache-resume`. The
idle next-turn prefill (`--cache-next-turn-ms`) stays off by default: it renders the reply with its reasoning, which is what the snapshot
already holds. A client that leaves the reasoning out finds neither (2026-12-23: 143 of 3,021 tokens to compute with it and without it).
After a tool call the last two snapshots of the request are held for the client's return
([§9.7](hybrid-prefix-cache-spec.md#97-tool-call-holds)), and while a request waits for a lane its Host-only blocks are copied to
spare pages ([§6.6](hybrid-prefix-cache-spec.md#66-prefetching-for-waiting-requests)).

Snapshots of a prompt are planned where later prompts are likely to leave this one: at the generation opener, at the end of a leading system turn of 64
tokens or more (with its tools), behind the last image or video, and at the client's cache breakpoints, `/v1/decide`'s behind its evidence
among them. The template's own system text of about 150 tokens is such a turn, so every request without a system message resumes behind it. A breakpoint inside a message lies before any token its text shares with what follows.
One more lies where a prompt leaves the cached blocks, and a budget above the default fills the gaps of a long document
([§7.1](hybrid-prefix-cache-spec.md#71-tap-planning)). Of the planned snapshots one call reaches, a history one gives way to the next: taken
at the call's end, it would lie past the opener and shut it out.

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
ranks are computed on the device. A window that begins like the last one goes on from there: the pages stay in the lane, and so do the rings
where they still hold the 2,048 positions before the cut, whatever windows wrote to them since. Otherwise they come back from a host copy
(84 MB) that the first repeat of 1,024 tokens or more saves (`ScoredWindow`), or the window is computed from its start.

**Constrained turns.** A turn is a chain of messages to a recipient: the model itself (reasoning), commentary, the user, or a
tool. Schemas, strict tools and forced tool choice compile to one grammar over that chain. Tool calls use the model's own XML
form (`JSONFormat::kAtemXML` in the vendored xgrammar). A companion beside the grammar refuses a parameter's second use in a call,
which the reader would take for text. Anything the model writes outside the form becomes text, but for what
`--tolerant-tool-calls` recovers (`frontend/tool_calls.h`, [serving](../serving.md#tool-calls-of-muse-glimmer-15)).
Commentary is published as content, which the release's own response template drops.

**Media.** The frontend decodes, resizes (Lanczos) and cuts patches on the CPU, and keeps them as bytes, a still image's single frame once.
The shared media cache (`models/media_cache.h`) holds them for later prompts by the encoded bytes and the request's long side. A prompt's
images build side by side. Its videos build one after the other, because a video's size is known only once it is decoded, and a prompt must not
wait for live bytes it holds itself. The
tower normalizes them on the GPU, where a still's patch gets its second frame, encodes an item when a prompt call first needs its rows, and writes the rows over the text embeddings before layer 0. The
tower never attends across frame groups, so a video is encoded in runs of groups within the buffers of one image. Where prompts with
media alternate, the rows of a run not read yet wait in host memory, so no run is encoded twice. With `--vision-offload on` its weights
lie in pinned RAM, and each of the 50 blocks is copied into one of two device slots while the block before it runs (a 4,096-token image:
795 ms against 790, 198 MiB of weights on the device against 1,650). The prefix cache's block keys include each item's place, size and
patches.

### 3.1 8-bit weights

**Why integers.** On this model's own weights MXFP8 is off by 2.66 % and INT8 in groups of 128 by 0.68 %, in fewer bits: within a group the largest
weight is only two to three times the typical one, so the range FP8 pays for is not used. Groups of 32 give 0.55 % for 4.6 % more
bytes, INT6 in groups of 64 2.47 %. The scale is the group's largest value / 127; searching for a better one gains nothing.

**Arithmetic** (`infernix/ops/q8_g128.h`). A matrix takes its input in 16-bit fixed point, one power of two for each 128 values, which holds
every BF16 value within a factor of 256 of the group's largest exactly. A group's 128 products are summed exactly in INT32 as two INT8
tensor-core products (the input's high and low bytes), rounded once, scaled and added by one FMA, groups in ascending order. No tile, call width or
kernel can change a bit, so drafts, prompts and decoding agree without a route of their own. The 4-bit terms of `attention-a4-residual` and
`head-a4-residual-3` have no place here: with the weight split into two 4-bit halves, three terms are six products on the 4-bit tensor cores, the time
of three of these instead of two.

**Kernels.** Up to 32 columns (64 of the gated product, 128 of the head) the time is the matrix's reading: every thread copies, and a
tile keeps two to eight groups on their way. A matrix of 6,656 or 8,704 rows has fewer blocks than the GPU has SMs, so it needs the most. Wider calls
wait for the tensor cores and run on tiles with a copying warp and tensor maps, prompts' too. The gate and up projection applies the SwiGLU with the
model's BF16 roundings and writes the product as the down projection's input; the norms and the attention write theirs.

**`--a8-activations`** reads prompts with one signed byte an input under the scale largest / 127 of each 128 values, so one product
instead of two, in the attention's matrices and the MLP's. The head, decoding and verification keep 16 bits. In the MLP alone its error
was a third smaller ([section 5.5](#55-the-8-bit-weights)), but the first token after 32,768 tokens came 8 % later (4,434 ms against 4,094).

**Memory.** The embedding stays in pinned RAM (2.7 GB, 13 KB read a token), and with `--vision` the tower is streamed from RAM unless
`--vision-offload off` says otherwise.

## 4. Limits

The Engine refuses these options by name:

- **Not applicable to this model:** expert, n-gram table and loop-adapter options, `--vision-max-merged` (the processor fixes an
  image's tokens), and `--rope-yarn-factor` (the context is already 1,048,576 tokens).
- **Excluded by the route's definition**, as for every family: `--vision`, drafting and `--ablate` beside `--lossless`.
- **Tree sizes** (`--draft-tree-nodes`) beside `--lossless` or a fixed `--draft-tokens`, which verify none, and `--draft-tree-paths` and
  `--ngram-tree-nodes`, which its trees do not need.

## 5. Measurements

Windows 11, RTX 5090 (PCIe Gen5 x8), CUDA 13.4, `sm_120a`, 19 to 21 December 2026, greedy unless stated otherwise.

### 5.1 Quality

**Against the exact route.** Two windows of 4,096 tokens (7,253 scored) of the repository's documentation, BF16 KV:

| Route | Perplexity | Mean KL from `--lossless` (nats) | Same top token |
|---|---:|---:|---:|
| `--lossless` | 7.5076 | | |
| the default until 22 December: prompts' attention projections from two 4-bit terms | 7.6104 | 0.0174 | 0.935 |
| `--reproducible`: 16-bit activations | 7.6460 | 0.0176 | 0.940 |

**Between the paths.** INT8 KV unless the row says otherwise; each fast path alone on top of the 16-bit prompts of `--reproducible`, then
all three. Perplexity and KL from the 16-bit row over 250,718 tokens (63 windows of 4,096 tokens, 8 of 32,768). KL from exact
arithmetic, 4-bit MLP inputs included, over 8,184 tokens:

| Prompt path | Perplexity, 4,096 | 32,768 | KL from 16-bit, 4,096 | 32,768 | KL from exact arithmetic |
|---|---:|---:|---:|---:|---:|
| 16-bit | 4.8260 | 4.2996 | | | 0.0366 |
| two 4-bit terms in the attention projections | 4.8288 | 4.2958 | 0.0313 | 0.0263 | 0.0385 |
| `prompt-int8-scores` | 4.8252 | 4.3014 | 0.0308 | 0.0258 | 0.0377 |
| `prompt-pv8` | 4.8276 | 4.2983 | 0.0306 | 0.0256 | 0.0382 |
| all three | 4.8273 | 4.2997 | 0.0312 | 0.0261 | 0.0381 |
| 16-bit, `--kv-dtype bf16` | 4.8226 | 4.3004 | 0.0305 | 0.0256 | 0.0380 |

No row's perplexity is more than 0.09 % from the 16-bit one's. Every change moves the output by the same KL, a finer KV format
included, so the figure is not a path's own error: the MLP's 4-bit inputs turn any small difference into other codes. By domain the
perplexity of these three together differs from the 16-bit one's by +0.18 % (English reference), +0.06 % (long-form English), −0.24 %
(Chinese) and +0.21 % (code).

**Generated tokens** (22 December), eight lanes, INT8 KV, against exact arithmetic over eight windows of 2,048 tokens. The rule written before the run: mean KL
within 10 % of 16 bits' and the same best token within 0.5 points as often.

| Route | Mean KL | Same top token |
|---|---:|---:|
| `--reproducible`: 16-bit activations and exact head sums in every call | 0.0355 | 93.5 % |
| the same with the projections from two 4-bit terms | 0.0363 | 93.3 % |
| the same with the head from three 4-bit terms | 0.0355 | 93.5 % |
| the default until 22 December: terms in the prompts' projections only | 0.0365 | 93.0 % |
| the default: terms in both, in every call | 0.0355 | 93.2 % |

One standard error is 0.001 of KL and 0.28 points of agreement, so these runs do not separate the routes.

Perplexity over the 63 windows of 4,096 tokens: 4.8260 with `--reproducible`, 4.8308 by default (+0.10 %): Chinese 0.00 %, long-form English
+0.09 %, English reference +0.09 %, code +0.23 %. Mean KL between the two 0.0311, the same top token 0.935, as between any two paths above.

**The other KV formats**, perplexity against `bf16`:

| `--kv-dtype` | 4,096 | against `bf16` | 32,768 | against `bf16` |
|---|---:|---:|---:|---:|
| `bf16p` | 4.8248 | the same | | |
| `k8v4` | 4.8233 | −0.03 % | 4.3022 | +0.03 % |
| `fp8` | 4.8309 | +0.13 % | 4.3029 | +0.05 % |
| `nvfp4` | 4.8393 | +0.30 % | 4.3067 | +0.14 % |
| `k4v2` | 4.8545 | +0.61 % | 4.3258 | +0.58 % |

**Against the BF16 model** the release was quantized from, on 224 positions of 12 held-out prompts: mean KL 0.0876 on the default route of 19 December
and 0.0637 with 16-bit activations, median 0.0105 and 0.0112. A few positions set the means, so 224 positions do not separate the two.

**The vision tower.** The CPU reference the tests use is within 0.003 (relative L2) of the release's own code for the embedded patches and
for everything after the last block. For what one block adds it is within 0.026 on average and 0.040 at worst. The GPU tower's blocks are
within 0.037 of that reference. Fifty blocks multiply any rounding: changing the last bit of the first block's input moves the
reference's own rows by about as much as the GPU tower differs from it (0.26 for a small image, 0.08 for a video).

### 5.2 Speed

One request. The prompts of a row end at the same tokens.

| Prompt | First token, `bf16` | `int8` (default) | Decode, no drafter, `bf16` | `int8` | Decode, DFlash2, `bf16` | `int8` |
|---|---:|---:|---:|---:|---:|---:|
| 256 | 20.5 ms | 20.5 ms | 96.5 tok/s | 99.0 tok/s | | 495 tok/s |
| 1,024 | 66.5 ms | 66.4 ms | 96.3 tok/s | 96.0 tok/s | | 459 tok/s |
| 2,048 | 121.6 ms | 121.6 ms | 95.8 tok/s | 95.7 tok/s | | |
| 4,096 | 260 ms | 261 ms | 95.5 tok/s | 98.0 tok/s | | 421 tok/s |
| 32,768 | 2,800 ms | 2,642 ms | 91.9 tok/s | 91.3 tok/s | | |
| 131,072 (one run) | 18,218 ms | 15,387 ms | 80.9 tok/s | 80.5 tok/s | | |

The last column and `int8` without the drafter after 256 and 4,096 tokens were measured on 22 December, the rest on 19 December. Since then the
first tokens come 1 to 2 % sooner, those of prompts of 64 to 200 tokens 9 to 15 %, and decoding without the drafter is about 2 % faster. The drafted
rates are means over 24 texts and depend strongly on the text.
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

Since the decoder of 21 December a prompt of 32,768 tokens runs 2.6 % faster with `nvfp4` than its row says, and decoding 1.5 %.

A new turn after a cached conversation, the prompt call alone:

| New tokens | after 8,192 | after 32,768 | after 131,072 |
|---|---:|---:|---:|
| 64 | 15.7 ms | 17.9 ms | 26.6 ms |
| 400 | 46.7 ms | 57.7 ms | 104.8 ms |

Several requests with the drafter, 1,024-token prompts and 256 new tokens each, the sum over the requests: 667 tok/s for two, 1,159 for four
and 1,622 for eight. Eight sampled requests gave 1,079 tok/s.

Through `infernix-serve` with eight lanes:

| | Time |
|---|---:|
| A decision (`/v1/decide`) of one question | 39 ms |
| A decision of eight questions over one text | 96 ms |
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
| Trees for every request in every round, with the changes below, drafted decoding after 256 tokens, 24 texts | 386 tok/s | 411 tok/s |
| The same after 4,096 tokens | 332 tok/s | 375 tok/s |
| The same, four requests, 5 texts | 770 tok/s | 902 tok/s |
| The same, eight requests | 1,012 tok/s | 1,199 tok/s |
| A sampled request's drafts share the noise of the target's draw, after 4,096 tokens | 199 tok/s | 221 tok/s |
| The same, eight requests | 781 tok/s | 894 tok/s |
| The drafter's MLP from two 4-bit terms, eight requests | 1,104 tok/s | 1,197 tok/s |
| The head finds a greedy winner itself, four requests | 827 tok/s | 866 tok/s |
| Each row of a round drawn on its own route, eight requests of which one or four use a whole-vocabulary nucleus | 865 and 841 tok/s | 882 and 860 tok/s |
| Eight unequal decisions of 8 to 64 tokens packed into one call | 36.6 ms | 18.3 ms |
| Eight decisions with whole prompts of 100, 160 or 250 tokens in one call | 144, 179, 195 ms | 61, 81, 128 ms |
| A snapshot at the end of the evidence, eight questions over a short text, a 6,000-word text or a picture | 319, 2,538, 1,659 ms | 96, 866, 366 ms |
| A snapshot at the end of the system turn, first token under a repeated one of about 2,400 tokens | 178 ms | 38 ms |
| Scoring that goes on from the last window, 64 tokens after 1,024, 4,096 or 32,768 shared ones | 119, 329, 2,660 ms | 54, 54, 56 ms |
| Vision tower on tensor cores, a 4,096-token image | 24 s | 0.79 s |
| The attention's terms, the head's and the narrow MLP's two launches in every call, drafted decoding after 256 tokens, 24 texts | 420 tok/s | 495 tok/s |
| The same after 1,024 tokens | 418 tok/s | 459 tok/s |
| The same after 4,096 tokens | 374 tok/s | 421 tok/s |
| The same, two requests, 12 texts | 560 tok/s | 667 tok/s |
| The same, four requests, 8 texts | 820 tok/s | 1,159 tok/s |
| The same, eight requests | 1,198 tok/s | 1,622 tok/s |
| The same, eight sampled requests | 894 tok/s | 1,079 tok/s |
| The same without the drafter, one request, after 256 and 4,096 tokens | 97.1, 96.0 tok/s | 99.0, 98.0 tok/s |
| The same, first token after 64, 128 or 200 tokens (after 1,024 0.9 % sooner, after 32,768 0.1 % later) | 13.7, 18.2, 23.4 ms | 12.5, 15.4, 19.9 ms |
| The same, a later scoring window of 64 tokens after 1,024 or 4,096 shared ones | 54.2, 53.7 ms | 47.9, 47.8 ms |
| The vision tower's first MLP matrix from three 4-bit terms, a 4,096-token image | 790 ms | 752 ms |
| Scoring in whole prompt calls | 712 tok/s | 9,390 tok/s |
| Trees for requests with tools (their grammar's masks along each path), one sampled request, 36 agent turns with copies of repeated text | 594 tok/s | 635 tok/s |
| The same, 20 questions asked of an agent (chat, code, data, prose, other languages) | 181 to 563 tok/s | 212 to 611 tok/s |

Small costs: the first request under a new short system message pays for the cut that keeps its snapshot, 49 ms to the first token instead of
33; the ones after it take 22. The cut attention blocks gain nothing where a call fills its rounds or the history is short (400 tokens
after 2,048 and 8,192 took 0.2 and 0.7 % longer). The slice ring from 17 columns on instead of 33 makes four requests 3.9 % and eight 1.6 % faster
and one 1.5 % slower: its 32-column call takes 13.1 ms instead of 14.4, and the round policy then takes it too often for one request, whose larger
trees give about 9 % fewer tokens than it expects. A tree's round under a grammar takes 5 to 8 % longer than the chain's; replies without tools are level
(-0.2 to +0.1 %). `--lossless` takes a prompt at about 45 tokens a second.

Tried and left out:

- Trees of whole paths, each a row of the call, for a single request (the first form of the trees): no gain, 358.8 tok/s against 359.6.
- Penalties on the drafter's candidates: 3.4 % slower greedy and 0.7 % sampled, as fewer drafts were accepted. On a tree's own path: 1.6 % slower.
- A round's call judged by the average rate of the last rounds instead of its own: one request 2.3 % and eight 1.7 % faster, but two 3.0 % and four
  2.3 % slower. With one record of the drafter's laws for all requests instead of one each: 1.9 and 1.7 % faster, two still 2.3 % slower.
- An attention block for two requests that share their cached pages: reading the same pages is no faster than reading different ones (0.1 %).
- A second drafter block behind the first where that one is near certain: in another engine it ran in 1 % of the rounds. Not built.
- Copies of the request's own text on more than four lanes: 2.2 % slower on ordinary text with eight requests, so `--spec auto` takes
  them on one to four lanes only ([measurements](../ngram.md#automatic-window)).
- FP16 accumulation of the attention's value products: first token 0.9 % sooner after 32,768 tokens, but one case of its accuracy test
  failed.
- Attention in blocks of 8 or 16 positions: 1 and 8 % slower after 32,768 tokens. Blocks counted from a call's first position: within 1 % either
  way.
- The 128-token tile for the MLP's down projection above 1,152 columns: slower than the 256-token one.
- 8-bit activations for the drafter's MLP, and a third 4-bit term for the prompts' projections: no gain.
- For the MLP's terms (25 December): adding all first terms of a step before the second ones, no change; four or sixteen warps a block in place
  of eight, 3 to 20 % slower in most calls; for the gate and up projection a tile of 256 tokens, which fits a block's shared memory only when the
  consumers read the weight scales from memory: about 2 % less of its time at 2,048 tokens, none at 1,024 or fewer.
- The last two prompt calls cut evenly where the last one would be short: 2 to 5 % slower.
- The drafter's two candidate tables in host memory (197 MiB of VRAM saved): 282.5 tok/s against 292.6.
- A round's price by the sum of its lanes' contexts instead of the longest one: a round of eight takes 34.4 ms after 2,048 tokens and 34.7 after
  32,768, so there is little to price.
- A tile of 128 columns and 256 rows for the MLP's gate and up projection in rounds of 65 to 128 columns: 125 µs a layer against 94.
- Judged from traces, not built: queueing a prompt call behind the one before it (0.15 % of a prompt).
- Prompt calls wider than 2,048 tokens (29 December), after 27,648 tokens: 3,328 took 1.5 % less, 4,096 2.4 % and 8,192 2.2 %. The projections'
  last waves have fewer empty places, but the power limit then lowers the clock, and a wider call holds up the other requests for longer.
- Shorter prompt calls beside other prompts (29 December), 1,024 tokens in place of 2,048 in the README's replay of four lanes: requests that arrive
  beside a prompt wait 156 ms on average in place of 142, and all prompts take 9 % longer.

**Replies in the prefix cache, 23 December.** After a reply of up to 400 tokens that the client sends back whole, the next turn's first
token takes 18 ms in place of 47; without its reasoning nothing changes (18 ms). Four clients with requests nobody continues: 1,714 tok/s with
replies kept, 1,727 without, 1,690 before (`int8`, four starts each). The gain over the build before comes from the rounds' results, which the
SMs write to the Host past the copy engine; one request alone gained 0.7 % by it.

**A further pass of 21 and 22 December.** Through `infernix-serve`, `int8`, DFlash2, replies of 512 tokens, one server for each build:

| | Before | After |
|---|---:|---:|
| Conversation, greedy; sampled | 351.6; 320.4 tok/s | 366.4; 328.2 tok/s |
| JSON, greedy; sampled | 1,157; 819 | 1,189; 844 |
| Essay, greedy; sampled | 263.1; 244.1 | 276.0; 250.5 |
| Conversation after 10,000 tokens | 259.9 | 280.3 |
| Four requests at once, together | 893; 923 | 925; 954 (means of two servers) |

A block of the 4-bit decode tiles covers two or four rows of tiles, so it copies a call's activations once where it copied them for every
sixteen rows; the tiles waited for those copies, not for the weights. The fused norm waits for memory once. A sampled request's drafts are
drawn from the candidates its own top-p, top-k and min-p leave, not from all sixteen. A copy goes on after a changed line, and a file
that was read with line numbers is a source without them.
Left out: asking the next layer's weights into the L2 cache ahead of their use, which made rounds 2 % longer.

**The prompt form of the global attention, 29 December.** A profile of the kernel over an INT8 history showed its tensor cores busy for 31 % of the
time and 1,593 instructions a warp for every 64 keys, of which 64 were products. Three changes: the sums of `prompt-pv8` are in absolute units, so
the accumulators are no longer rescaled at every unit; the value codes are the product's first operand, so a warp loads them once and not
transposed into two; and a whole unit is staged with constant offsets. µs a launch, main `7fcd14346` against the new form (RTX 5090, 517.5 W,
memory at 15,801 MHz):

| Rows of the call | 256 | 1,024 | 2,048 |
|---|---:|---:|---:|
| From position 2,048 | 80 → 72.5 | 208 → 194 | 402 → 347 |
| From position 26,624 | 555 → 484 | 1,720 → 1,434 | 3,000 → 2,551 |
| From position 61,440 | 1,043 → 873 | 3,584 → 3,218 | 6,700 → 6,051 |

Through `infernix-serve` (24 requests of 129 to 45,000 new tokens, two starts an arm in ABBA order) prompts took 3.1 % less time, every request
between 1 and 6 %. The first token came 2.6 % sooner over all, but 10 % later in the class of 129 to 256 tokens (2 requests) and 2 % later in that of
513 to 1,024 (6): the reply's first round follows other text and drafts. Decoding is unchanged (13.46 ms a round against 13.48). A prompt's
bits change: 16 of the 24 sampled replies part from the old build's. Against FP64 the kernel's relative error past the first 8,192 keys is
1.85e-3 to 1.99e-3, where it was 2.02e-3 to 2.09e-3.

The model's quality did not move. Against the logits of `--reproducible`, on 120 windows of 4,096 tokens, the mean KL divergence is 0.7 % lower than with the
form before (standard error of the paired difference 1.1 %) and the top choice agrees 0.03 points more often (0.055). In windows of
32,768 tokens the KL is 0.02583 against 0.02571 and the perplexity 4.27260 against 4.27222.

**The replies' global attention, night of 29 December.** Behind 28,000 tokens a drafted round of 48 columns spent as long in a global layer's attention (188 µs) as in the
rest of the layer: every call expanded each unit's codes to BF16 and FP16 before its products. The codes now go to the INT8 tensor cores as they are, in the 16-bit class (above). Then the
slowest CTA of a launch set its time, as some had twice the segments of others. Over a global layer a CTA now takes one segment, or
as many short ones as its start pays for, and the card gives a free place the next. µs a launch in a drafted round's calls, `9298db52b` against the new form (RTX 5090, 517.5 W, memory at 15,801 MHz):

| Columns of the round | 8 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|
| Behind 4,096 tokens | 21.6 → 21.4 | 21.8 → 23.4 | 31.5 → 32.2 | 66.3 → 53.3 |
| 28,672 | 45.2 → 39.3 | 76.6 → 60.8 | 137.1 → 93.1 | 324.6 → 168.8 |
| 42,624 | 72.0 → 55.5 | 133.1 → 81.8 | 195.8 → 131.2 | 438.0 → 230.8 |
| 61,440 | 75.1 → 59.4 | 136.1 → 91.8 | 258.0 → 153.9 | 620.7 → 304.8 |
| 98,304 | 133.7 → 96.4 | 249.6 → 162.1 | 374.6 → 250.3 | 970.9 → 462.4 |

A plain reply's one column takes 3 to 22 % less from 28,672 tokens. At 4,096 tokens some narrow calls take up to 10 % longer, 2 µs. Prompts of `--reproducible` gain too (256 rows 9 to 27 %); the
default's prompts keep their one-byte form.

Through `infernix-serve` with 15 drafts every round (`--spec dflash2 --draft-tokens 15`, so each request has 16 columns whatever its text; chains, not the default's trees), ms a round, two starts an arm in ABBA order, which differ by 0.3 % at most:

| Behind | One request | Four at once |
|---|---:|---:|
| 4,000 tokens | 11.738 → 11.772 (+0.3 %) | 15.723 → 15.684 (−0.2 %) |
| 28,000 | 12.401 → 12.222 (−1.4 %) | 17.772 → 17.689 (−0.5 %) |
| 43,000 | 13.070 → 12.503 (−4.3 %) | 18.697 → 18.024 (−3.6 %) |
| 60,000 | 13.186 → 12.769 (−3.2 %) | 20.537 → 19.371 (−5.7 %) |

With the default's drafting the rounds cannot be compared so: the drafter sizes its trees by measured time, and only 5 of 16 seeded replies kept their text. There a round of one request took +1.1, −1.4 and −0.5 % behind 3,000, 28,000 and
60,000 tokens, over rounds of other widths. Prompts and first tokens did not change (0.0 and +0.1 % over 15 requests).

The replies' quality did not move. On the 300 passages of the README's comparison (74,054 positions, drafted, four requests at a time) the mean KL divergence from Meta's BF16 weights is 0.02036 against 0.02040
(difference −0.00004, 95 % interval −0.00011 to 0.00002), and the same token is on top at 95.59 % of the positions against 95.55 % (+0.04 points, −0.01 to +0.10).

Against FP64 the kernel's relative error is 1.5e-3 to 1.7e-3, as before; the oracle now takes the codes times their scales exactly, as the kernel does. The bits of `--reproducible`
over INT8 KV change with it; they depend on the request alone, as before. Left out: a window layer's segments of one unit (5 to 11 % faster at 16 columns, 9 to 22 %
slower at 32 and 64), and segments shared out evenly among the CTAs (above).

**Header drafts** (night of 29 December, same conditions, 24 requests, one lane, two starts an arm in ABBA order). First token of text, ms:

| Uncached tokens (requests) | Without | `prompt-headers` | Change |
|---|---:|---:|---:|
| 129-256 (2) | 67.7 | 45.0 | −33.5 % |
| 257-512 (4) | 68.3 | 50.5 | −26.1 % |
| 513-1,024 (6) | 97.2 | 80.9 | −16.8 % |
| 1,025-1,535 (3) | 114.5 | 100.4 | −12.3 % |
| 1,536-4,096 (7) | 192.4 | 176.9 | −8.1 % |
| 11,754 and 27,648 (2) | 1,468.1 | 1,459.5 | −0.6 % |

It is one round, about 16 ms, and no request lost by it. Prompts took 0.4 % longer. A round took 13.29 ms against 13.20 (+0.7 %) at more tokens a round (6.82 against
6.29, on partly different texts: 15 of the 24 are the same).

*Quality, 30 December.* The rule was written first: over the reply KL at most +3 %, KL capped at 1 a position +2 %, other top choices +0.15 points, and at the first visible token the reference's top choice at most 2 points less often. 300 passages of 518
tokens (100 each of code, maths and chat): a prompt of 256 tokens and a reply that opens with the header, against Meta's 16-bit release in 32-bit. The path's arithmetic is a prompt that ends behind the header, so each passage was scored with the prompt ending in front of it
and behind it, over the same 255 rows:

| | `nvfp4`: without → with | 8-bit weights: without → with |
|---|---:|---:|
| Mean KL | 0.00738 → 0.00745, +1.0 % [+0.1, +2.1] | 0.00030 → 0.00031, +2.2 % [−2.3, +6.7] |
| Capped KL | +0.6 % [0.0, +1.3] | +2.2 % [−2.3, +6.7], **over the limit** |
| Same top token | 98.11 → 98.11 % | 99.65 → 99.65 % |
| First visible token: KL | 0.0226 → 0.0282, +24 % [+15, +35] | 0.00026 → 0.00032, +26 % [+14, +39] |
| First visible token: same top token | 86.7 → 86.3 % | 99.3 → 99.0 % |
| The 32 tokens behind it: KL | +4.7 % [+2.3, +7.2] | +4.0 % [−1.1, +9.5] |

So it is the default with the NVFP4 weights and stays a choice with the 8-bit ones. The cost is real but short: it sits in the first visible token and fades over the next ones.

*Prompts that arrive together* cannot share a call when they carry a header. Different prompts sent at once, four lanes, two starts an arm in ABBA order, first token in ms, without → with:

| Prompts | Tokens each | Mean | Last |
|---:|---:|---:|---:|
| 2 | 250 | 58 → 44 (−24 %) | 75 → 63 (−17 %) |
| 2 | 900 | 114 → 100 (−12 %) | 151 → 138 (−9 %) |
| 2 | 1,850 | 202 → 186 (−8 %) | 269 → 254 (−6 %) |
| 4 | 250 | 88 → 81 (−8 %) | 119 → 136 (+14 %) |
| 4 | 900 | 189 → 173 (−9 %) | 302 → 288 (−5 %) |
| 4 | 1,850 | 324 → 307 (−5 %) | 523 → 507 (−3 %) |

**The agentic replay before and after**, 30 December: the README's workload (four lanes, 160,000 tokens of context, seeds 42 to 44, every request answered), `nvfp4`, main `7fcd14346` against the build with
both forms of the global attention, and the same with `--fast-path prompt-headers --gpu-awake-seconds 60`. The card's memory ran at 15,801 MHz with a power limit of 517.5 W, so these figures do not compare with the
README's (13,801 MHz, 575 W). Means of the three seeds; in brackets the change, then each seed's:

| | Before | After | With both options |
|---|---:|---:|---:|
| Whole workload, minutes | 4.12 | 4.14 (+0.7 %: −1.5, +9.6, −5.6) | 3.83 (−7.0 %: +0.3, −14.1, −8.0) |
| First token, mean, s | 0.452 | 0.433 (−4.2 %: −7.4, −2.2, −3.0) | 0.392 (−13.3 %: −14.1, −14.5, −11.3) |
| First token, median, s | 0.174 | 0.170 (−2.6 %: −13.4, +18.1, −9.8) | 0.154 (−11.9 %: −14.7, +1.5, −20.9) |
| First token, 90 % within, s | 0.657 | 0.567 (−13.7 %: −37.1, +6.5, −4.8) | 0.459 (−30.2 %: −42.9, −28.8, −16.1) |
| Reply speed, one request, tok/s | 356 | 335 (−6.0 %: −14.6, +14.5, −12.9) | 352 (−1.3 %: −4.2, +15.0, −11.6) |
| Reply speed, several at once, each, tok/s | 222 | 244 (+9.9 %: +8.8, +22.9, −0.3) | 248 (+12.1 %: +12.1, +31.4, −4.7) |
| Uncached prompts from 4,096 tokens read alone, tok/s | 11,256 | 11,774 (+4.6 %: +4.6, +5.0, +4.3) | 11,804 (+4.9 %: +4.7, +5.3, +4.6) |
| All computed prompt tokens over prompt time, tok/s | 10,765 | 11,121 (+3.3 %: +3.2, +3.5, +3.2) | 11,532 (+7.1 %: +7.4, +7.0, +7.0) |
| Decode, ms a request's round | 14.418 | 13.963 (−3.2 %: −4.0, −3.1, −2.3) | 14.022 (−2.7 %: −4.6, −1.5, −2.0) |
| Tokens a round | 4.148 | 4.247 (+2.4 %) | 4.309 (+3.9 %) |
| Reply tokens written | 46,994 | 49,860 (+6.1 %) | 42,472 (−9.6 %) |

The replies are sampled: their speed follows what is written (one request alone, −15 to +15 % by seed), and the whole time follows how much. With context, tokens a round, other replies and other prompts held equal (a fit over
the 1,140 requests of at least ten rounds) a round takes 3.8 % less [3.0, 4.6] after, and 3.5 % less [2.7, 4.4] with both options.

On the README's quality passages (300 of 512 tokens, 74,054 positions, against Meta's 16-bit release in 32-bit) the build after has a mean KL of 0.03025 for prompts against the README's 0.03015 (+0.00010 [−0.00036, +0.00056]) and of
0.02036 for replies against 0.02044 (−0.00008 [−0.00028, +0.00012]).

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
- On the default route: the same logits, bit for bit, at every width of a call, and three requests drafted side by side as each alone without a
  drafter. Tokens a request generated give the same logits after them where they come back in a prompt, unless `prompt-int8-scores` and
  `prompt-pv8` run.
- `--lossless`: the same bits in calls of 1 to 2,300 tokens, beside other requests, from the prefix cache and after a pause. Its
  kernels are checked against exact arithmetic (73 cases).
- Draft trees, with side paths winning rounds: the same tokens as plain decoding, greedy and sampled.
- Adapters: a zero adapter changes no bit of the logits, by default and with `--lossless`, and another one moves the lossless logits as it
  moves the default route's.
- The coded KV formats' attention meets its FP64 criterion over the decoded rows. The stored rows of `k4v2` equal the host
  encoder's bit for bit.
- Through `infernix-serve`: text, images, video, a scanned PDF, JSON schemas, tool calls, `/v1/decide`, editing a file, a replaced chat
  template, the session archive, and four requests answering the same alone and together.
- The one-file artifact: its objects equal the separate files' bit for bit, and 300 greedy tokens are the same with the bundled drafter,
  with the companion and without one.

### 5.5 The 8-bit weights

23 December 2026. Perplexity and KL through the Engine over 250,718 tokens (`infernix-perplexity --quick`, windows of 2,048 tokens), the KL from the
BF16 release's weights computed in FP32 on the same windows:

| | Perplexity | Mean KL (nats) | Same top token |
|---|---:|---:|---:|
| The BF16 weights in FP32 | 5.0004 | | |
| The same in BF16 arithmetic, as Transformers runs them | 5.0002 | 0.0004 | 99.4 % |
| **8-bit weights, default (INT8 KV)** | 5.0026 | 0.0008 | 99.0 % |
| `--reproducible` | 5.0030 | 0.0008 | 99.1 % |
| `--reproducible --kv-dtype bf16` | 5.0024 | 0.0007 | 99.1 % |
| `--a8-activations`, in the MLP alone | 5.0036 | 0.0014 | 98.6 % |
| `--a8-activations`, in the attention's matrices too | 5.0046 | 0.0022 | 98.3 % |
| NVFP4 weights, default | 5.1771 | 0.0475 | 91.9 % |
| NVFP4 weights, `--reproducible` | 5.1721 | 0.0469 | 91.9 % |

INT8 KV and the prompts' integer attention move this artifact by KL 0.0005 and its perplexity by 0.003 %. The rule before the run allowed 0.001 and
0.2 % (1 % in a domain), so both stay the default, though they had only been judged on the NVFP4 weights, whose own error hides theirs.

The formats alone, with Transformers' own layers in FP32, over 64 windows of 2,048 tokens of eight kinds of text (KL from the BF16 weights):

| Weights and inputs | All | Prose, code and mathematics | Chat and tool calls |
|---|---:|---:|---:|
| BF16 arithmetic | 0.0076 | 0.0003 | 0.0296 |
| INT8 g128, exact inputs | 0.0045 | 0.0004 | 0.0170 |
| **INT8 g128, 16-bit inputs** | 0.0046 | 0.0004 | 0.0172 |
| INT8 g32 | 0.0041 | 0.0002 | 0.0155 |
| INT8 g128, 8-bit inputs in the MLP | 0.0087 | 0.0010 | 0.0319 |
| INT8 g128, 8-bit inputs everywhere | 0.0163 | 0.0017 | 0.0600 |
| MXFP8 | 0.0184 | 0.0031 | 0.0645 |

Chat and tool-call text is much more sensitive, in about 1 % of its positions, most of them in what the model only reads. There even
the release's own BF16 arithmetic is further from the exact model than the 8-bit weights are. The two limits set before this floor was known were
missed: at most a fifth of MXFP8's KL (it is a quarter) and at most 0.0002 above groups of 32 (it is 0.0004, s.e. 0.0003).

**Speed**, one session for both artifacts, INT8 KV, the memory at 13,801 MHz, greedy (`muse_route_bench`; drafted rates over 24 texts, of several
requests over 5 and 3):

| | 8-bit | 8-bit, `--a8-activations` | NVFP4 |
|---|---:|---:|---:|
| First token after 256 tokens | 46 ms | 32 ms | 19 ms |
| after 4,096 | 666 ms | 449 ms | 245 ms |
| after 32,768 | 5,835 ms | 4,094 ms | 2,431 ms |
| after 131,072 (one run) | 27.8 s | | |
| Decode, no drafter, after 256, 4,096 and 32,768 tokens | 56.8, 56.4, 54.8 tok/s | the same | 98.3, 97.2, 93.0 tok/s |
| Decode, DFlash2, after 256 and 4,096 | 257, 246 tok/s | | 447, 412 tok/s |
| Four requests, eight requests, after 1,024 | 617, 971 tok/s | | 1,118, 1,549 tok/s |

Through `infernix-serve`, replies of 512 tokens, the median of four prompts, greedy and sampled:

| | 8-bit | NVFP4 |
|---|---:|---:|
| Conversation | 151, 143 tok/s | 265, 228 tok/s |
| JSON | 294, 254 | 522, 401 |
| Essay | 167, 150 | 277, 251 |
| Code | 207, 218 | 392, 320 |

A token without the drafter reads 26.9 GB, which takes 15 ms at the memory's full rate and 17.6 in all. A drafted round of one request takes 21.7 ms
against 13.1 and gives 5.59 tokens against 5.84: Meta trained this drafter beside the NVFP4 weights. Prompts run at the card's power limit (575 W,
2.35 GHz).

**Memory**, the longest context of `--max-context auto` with INT8 KV: 743,808 tokens without the drafter, 354,497 with it and 255,937 with the
vision tower as well (streamed; 34,241 with `--vision-offload off`). With four requests at once and the drafter it is 281,537, shared.

**Kernels** at 1, 32, 64 and 128 columns, 16-bit inputs, memory at 14,001 MHz: gate and up 183, 193, 202 and 235 us; down 91, 111, 134 and 169; Q/K/V and
gate 42, 50, 60 and 72; attention output 23, 29, 37 and 44; head 862, 904, 955 and 1,359. Prompts of 4,096 columns: 182 to 192 T products a second with
16-bit inputs, 262 to 311 with 8-bit ones.

Tried and left out: tiles of 48, 96 or 128 rows for the small matrices at 17 to 64 columns (level at best, up to 37 % slower), the copying warp
at 17 to 32 (16 to 22 % slower), and power-of-two scales for the 8-bit inputs (KL 0.0228 instead of 0.0163 over the 64 windows).

**Other drafters**, for this artifact at the same size: Meta's BF16 one and UBTree (`tlwu/Muse-Glimmer-1.5-30B-UBTree`, trained further from it for trees). On
5,738 positions of the 8-bit model's own output a tree of 32 columns accepts, against the NVFP4 drafter's, +0.6 and +0.4 % with Meta's BF16 one
(greedy, sampled; s.e. 0.5 and 0.6) and 0.0 and +1.8 % with UBTree, both in BF16. Stored in NVFP4 with each rounding error compensated from the
drafter's own inputs UBTree loses 0.1 % of that. In the engine it decoded 12 raw texts at 241 tok/s against 250 greedy and 133.5 against 134.0 sampled, and
chat, JSON, essay and code requests at the same rate on average, so the NVFP4 drafter stays.

### 5.6 More than 4 bits in the MLP

25 December 2026, the NVFP4 weights, INT8 KV. **Quality** on the 300 passages of the README's comparison (74,054 positions of encyclopedia text, chat,
code and reasoning; mean KL from the BF16 release's weights in FP32, the mean of the four kinds; `infernix-certify prefill` and `decode`):

| | Prompts | Replies | Same top token |
|---|---:|---:|---:|
| the release's 4 bits: one term in the MLP, two in the attention projections (the default until 26 December) | 0.0302 | 0.0306 | 94.5 % |
| `--a8-activations`: two and two | 0.0192 | 0.0192 | 95.7 % |
| `--a16-activations`, until 26 December in replies as well: three and three | 0.0191 | 0.0191 | 95.7 % |
| `--a16-activations`, 26 and 27 December: BF16 values in the replies' MLP, two terms in their attention projections (three since) | 0.0191 | 0.0191 | 95.7 % |

Against the release's 4 bits the options gain 0.011 (95 % intervals 0.0102 to 0.0122, passages resampled); between them the difference is 0.0001 (−0.0001 to
0.0002). By kind, prompts, default and `--a8-activations`: encyclopedia 0.0545 and 0.0352, chat 0.0391 and 0.0245, code 0.0119 and 0.0078, reasoning
0.0151 and 0.0095.

**More in replies only** (26 December; prompts on the release's 4 bits; the replies' column above, each passage's first 256 tokens as the
prompt and the next 255 as the reply):

| Replies | Mean KL | Same top token | Plain tok/s against 4 bits, 1 to 8 requests |
|---|---:|---:|---:|
| 4 bits | 0.0306 | 94.5 % | |
| two terms: the default since | 0.0204 | 95.6 % | −0.2 to +0.2 % |
| three terms, the attention's too | 0.0203 | 95.5 % | −0.6 to −1.4 % |

The first token takes as long as before. Two terms in replies keep 89 % (87 to 91) of what two terms everywhere gain, and 82 to 86 % in a reply's first 32
tokens, whose context is almost all 4-bit. A third term adds 0.0001.

**After longer prompts** (26 December; drafted replies of four requests at a time, mean KL and the same top token against the artifact with 8-bit weights in
`--lossless`, itself 0.0008 from the BF16 weights; 95 % intervals over documents):

| Prompt tokens | Replies on 4 bits | Default | `--a8-activations` | Share of the `--a8-activations` gain the default keeps |
|---|---:|---:|---:|---:|
| 256 | 0.0768, 90.8 % | 0.0513, 92.3 % | 0.0493, 92.6 % | 93 % (86 to 100) |
| 1,024 | 0.0481, 92.3 % | 0.0321, 93.7 % | 0.0318, 93.5 % | 98 % (93 to 106) |
| 2,048 | 0.0529, 91.7 % | 0.0357, 93.4 % | 0.0346, 93.4 % | 94 % (88 to 100) |
| 3,840 | 0.0673, 91.3 % | 0.0458, 92.5 % | 0.0447, 92.5 % | 95 % (92 to 99) |
| 8,192 to 32,512, seven lengths | 0.0398, 92.3 % | 0.0273, 93.4 % | 0.0249, 93.5 % | 84 % |

The first four rows are 48 documents of six kinds with 128 reply tokens each. The last is only four documents, 256 reply tokens at each length, too few for an
interval; by length the share there is 61 % (16,384 tokens) to 97 % (8,192).

**Memory**: `--plan` gives every setting but `--a16-activations` the same bytes with one and with four requests, and the full 1,048,576 tokens of context.
`--a16-activations` takes 10 to 22 MiB more, since replies take 16-bit values in the MLP.

**First token**, ms, nothing cached, INT8 KV, chunks of 2,048, one start for each setting forwards and one backwards (RTX 5090, memory at the stock 13,801 MHz; "4 bits" is the default):

| Prompt tokens | 4 bits | `--a8-activations` | `--a16-activations` |
|---:|---:|---:|---:|
| 1,024 | 59.6 | 89.7 (+50 %) | 122.1 (+105 %) |
| 4,096 | 243.6 | 376.5 (+55 %) | 516.1 (+112 %) |
| 16,384 | 1,109 | 1,647 (+49 %) | 2,202 (+99 %) |
| 32,768 | 2,419 | 3,512 (+45 %) | 4,612 (+91 %) |
| 131,072 | 14,101 | 18,559 (+32 %) | 22,917 (+63 %) |

**Replies**, tok/s of all requests together after prompts of 1,024 tokens, 26 December (one start for each setting forwards; for one and eight requests one
backwards as well, at most 1.3 % apart):

| Requests | Plain: 4 bits | default (two terms) | `--a16-activations` | DFlash2: 4 bits | default | `--a16-activations` |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 99.4 | 99.6 (+0.1 %) | 98.4 (−1.1 %) | 365 | 385 (+5.6 %) | 384 (+5.4 %) |
| 2 | 196.7 | 196.2 (−0.2 %) | 194.0 (−1.4 %) | 590 | 591 (+0.1 %) | 627 (+6.2 %) |
| 4 | 389.2 | 388.9 (−0.1 %) | 384.6 (−1.2 %) | 992 | 973 (−1.9 %) | 992 (0.0 %) |
| 8 | 770.6 | 772.0 (+0.2 %) | 766.2 (−0.6 %) | 1,558 | 1,532 (−1.7 %) | 1,359 (−12.8 %) |

Drafted replies differ in text between the settings (16, 8, 6 and 4 texts), so their tok/s also depends on how much of each text the drafter guesses, and
the drafter sizes its trees by the rounds' measured time. At eight requests a round has well over 64 columns, where a third term costs the matrix products
most. Replies under `--a8-activations` run the default's kernels.

**Where a reply's time went.** Before that day's change to the encoder, `--a16-activations` cost plain replies 6.5 % (92.9 tok/s) and the default 0.4 to 0.9 %. In a trace
of plain rounds the sixteen-bit class took 505 µs longer than two terms; the largest part, 362 µs, was not in the matrix products but in the residual step,
which encodes each column's next input on one SM, 103 times a round: 10.5 µs with three terms against 7.0 with two. A thread held one or two groups of
16 values and divided them one at a time, each division with a branch of its own. The encoder now takes its groups side by side with a branch-free
quotient (`nvfp4_scaled_quotient`), whose 4-bit codes equal the division's for every FP32 value up to 4,096 over every scale (`infernix_nvfp4_group_scale_test`).
Alone, the step takes 8.3 to 9.0 µs with three terms instead of 12.1 to 14.1, and 7.6 to 8.9 with two instead of 8.5 to 9.2 (1 to 128 columns; 6.7 to 7.6
without any encoding). Every token stayed the same; `--a16-activations` gained 5.4 to 6.3 % plain and 4.1 to 6.7 % drafted.

**BF16 values in the replies' MLP** (`reply-mlp-bf16`, 27 December, RTX 5090 at its stock memory clock and 575 W). The engine's own calls, ms, each repeated 120 times, the median of
the later 60, when the clock has settled:

| Columns | Three terms | BF16 values | Two terms, before their own tiles |
|---:|---:|---:|---:|
| 1 | 9.98 | 9.79 (−1.9 %) | 9.83 |
| 8 | 10.16 | 9.93 (−2.3 %) | 9.99 |
| 16 | 10.31 | 10.09 (−2.2 %) | 10.14 |
| 32 | 11.09 | 10.43 (−6.0 %) | 10.48 |
| 48 | | 11.46 | |
| 64 | 14.61 | 13.24 (−9.4 %) | 11.99 |
| 96 | | 19.91 | |
| 128 | 23.05 | 26.01 (+12.8 %) | 17.43 |

Drafted replies differ in text between the settings, and with it in how much the drafter guesses, so the settings are compared on the same rounds: what each round's trees promised,
recorded in replies of both, under each setting's own call times (prompts of 1,024 tokens; 95 % intervals over blocks of 25 rounds). Plain replies as they ran, one start a setting:

| Requests | Same drafted rounds: BF16 values against three terms | against two terms, before their own tiles | Plain: three terms | BF16 values | Two terms |
|---:|---:|---:|---:|---:|---:|
| 1 | +4.5 % (4.3 to 4.7) | +0.6 % (0.5 to 0.6) | 98.2 | 100.2 | 99.5 |
| 2 | +5.2 % (5.0 to 5.5) | +0.5 % (0.5 to 0.6) | | | |
| 4 | +6.7 % (6.2 to 7.2) | +0.4 % (0.2 to 0.5) | | 392 | 389 |
| 8 | +8.7 % (7.7 to 9.7) | −2.0 % (−2.3 to −1.6) | 761 | 778 | 770 |

Whole drafted replies, tok/s of all requests, against the default's (one start forwards / one backwards; 16, 8, 6 and 4 texts): 354 / 360 against 386 / 386, 586 / 588 against 582 / 589,
1,024 / 1,023 against 978 / 978, 1,496 / 1,492 against 1,532 / 1,532. The texts decide these: with 64 texts one request makes 399 against 403 (−0.9 %, −5.1 to +3.2), from 1.7 % fewer
tokens a round (−5.8 to +2.4) in 0.8 % less time (0.6 to 1.0). Quality, 300 passages, mean KL and the same top token: 0.0191 and 95.7 % under `--a16-activations`, as with three terms; 0.0204 and
95.5 % beside the default's prompts, against the default's 0.0204 and 95.6 %. **The default stays on two terms**: BF16 values are no closer that shows, gained half a percent with up to four
requests, lost 2 % with eight and draw 512 instead of 460 W in a plain reply of one request. Two terms have had tiles of the same design since, and BF16 values are the slower ones at
every load ([below](#the-defaults-tiles)).

- **The board's power is the limit from 32 columns on.** At 575 W the SMs' clock falls until the products take the time. With the first form of the BF16 tile (26 December) it settled at
  2,257 MHz at 48 columns and 2,175 at 64, where two terms hold 2,610 and 2,505; before the clock fell, a layer of 48 columns took both the same 195 us. So the work beside the products
  counts. Sums of 256 products instead of 64 (a quarter of the conversions and additions) and warps of four row blocks instead of two (half the loads of activations) took a layer of
  48 columns from 211 to 200 us, one of 64 from 249 to 230 and one of 32 from 183 to 180, with two terms at 203, 210 and 181. The longer sums round more: 1.07 times the error of rounding
  the output alone, 1.02 before, 1.09 with three terms.
- **Where BF16 values cannot win.** FP16 tensor cores do half the products a second that FP4 ones do with two terms, and a quarter fewer than with three. Up to 48 columns the memory hides it.
- **What two terms left.** Their MLP took 143 us a layer at 32 columns, 162 at 48 and 168 at 64, of which reading the weights is 134 and the products 30 to 61. Other shapes of their tile
  (14 of the gate and up projection, 10 of the down projection) gained 0.6 us at most; tiles built as the BF16 ones take most of it ([below](#the-defaults-tiles)).
- **The hand-over inside the MLP.** The gate and up projection's blocks end up to 20 us apart, and each has written one whole chunk of the down projection's input. Up to 48
  columns the down projection's blocks take the SMs that become free and start on the chunks that are there. That is worth 3 % of a round of 32 columns.
- **Measure under steady load, with the weights of many layers.** A run of 15 ms ends before the clock falls: it had a layer of 64 columns 25 us too fast. Four copies of a matrix in turn, or
  three layers, stay in L2 in part: kernels that looked 5 to 9 % faster were 4 % slower in the engine.
- **Tried and left out:** BF16 values in the attention projections (2 to 12 us a layer more, with the present tile too); the next layer's attention matrices asked for ahead in L2 while the
  MLP computes (9 to 21 us more, with two terms and with BF16 values); two register sets in turn instead of a copy, and sums of 512 products (1 to 6 us more at 32 and 48 columns); more codes on their way at a
  time (4 to 6 % of a layer); blocks that start staggered (no gain). A round may have 48 or 96 columns on the tiles of replies (`tree_call_rows`); with three terms 0 to 4 % of the rounds took
  such a call where it was offered, and replies were no faster.

#### The default's tiles

Two terms in replies on tiles of the BF16 ones' design (27 December, the same card, clock and method). A layer without its attention kernels in a graph of 24 layers under steady load, us, and
the engine's calls, ms:

| Columns | Layer: before | now | | Call: before | now | | BF16 values |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 174.1 | 172.1 | −1.1 % | 9.85 | 9.75 | −1.0 % | 9.78 |
| 8 | 175.5 | 173.1 | −1.4 % | 10.00 | 9.87 | −1.3 % | 9.93 |
| 16 | 176.3 | 175.3 | −0.6 % | 10.15 | 10.13 | −0.2 % | 10.09 |
| 32 | 181.1 | 179.8 | −0.7 % | 10.47 | 10.37 | −0.9 % | 10.42 |
| 48 | 203.0 | 188.0 | −7.4 % | | 10.78 | | 11.42 |
| 64 | 209.7 | 196.3 | −6.4 % | 11.94 | 11.30 | −5.3 % | 12.91 |
| 96 | 266.8 | 238.9 | −10.5 % | | 13.76 | | 19.75 |
| 128 | 304.9 | 277.5 | −9.0 % | 17.29 | 15.78 | −8.7 % | 25.91 |

Drafted, on the same recorded rounds (95 % intervals over blocks of 25 rounds), and plain, one start each:

| Requests | Drafted: against before | BF16 values against the default now | The 48 and 96 columns alone, the same texts | Plain: before | now |
|---:|---:|---:|---:|---:|---:|
| 1 | +2.5 % (2.4 to 2.7) | −1.7 % (−1.9 to −1.6) | +0.8 % | 99.6 | 100.4 |
| 2 | +3.1 % (2.7 to 3.4) | −2.2 % (−2.4 to −2.0) | +2.1 % | | |
| 4 | +3.8 % (3.5 to 4.1) | −2.6 % (−2.9 to −2.4) | +2.4 % | | |
| 8 | +4.1 % (3.9 to 4.2) | −3.7 % (−4.2 to −3.3) | +0.8 % | 769 | 782 |

Whole drafted replies do not show it: their texts change with the down projection's bits. 56, 20 and 12 texts of one, four and eight requests gave 386 against 390, 975 against 981 and 1,518
against 1,498 tok/s, −1.1 % (−6.2 to +4.0), −0.6 % (−4.1 to +2.8) and +1.3 % (−3.1 to +6.2). Quality, 300 passages: mean KL 0.0204 and the same top token in 95.6 % before and now (difference 0.00001,
−0.00005 to 0.00008). A plain reply draws as much power as before (461 W with one request).

- **A block needs its SM to itself.** In the first form of these tiles a layer took 20 us more than its kernels did apart. A block that started on an SM with another kernel's block was slow
  to its end: 6.9 instead of 3.2 us for each of 26 pairs of chunks while the others ran, and the launch waited for the 18 of 156 blocks that this met at 32 columns. The likely reason, which
  fits every measurement but was not seen directly: the SM keeps the split of its memory into shared memory and L1 that the two blocks needed, and in the smaller L1 a pair's codes on their
  way no longer fit at once, so they take two trips. Asking for the weights at the same moment in all blocks did not help. The BF16 tiles escape by their registers, more than half of an
  SM's. The narrowest tile here takes exactly half, so it has eight idle warps for the other half; before the wider ones the residual step lets the next kernel start at its own end when
  its blocks leave fewer than 156 SMs. Asking for more shared memory works as well, from 68 KiB on (60 does not), and starts later.
- **Codes straight into registers.** A lane loads whole groups of 16 values, and pairs of lanes exchange halves: ten instructions a chunk and 8 rows. The tensor-map boxes of the prompts' tiles,
  128 bytes wide, need none, and took 1 to 2 us a layer more up to 32 columns and as long at 64.
- **Tried and left out:** the attention projections on these tiles (1 to 3 us a layer more for Q/K/V at 1 to 64 columns, 6 less at 96 and as long at 128); their own tile with one read of the
  matrix above 64 columns (Q/K/V as long at 96 and 11 us more at 128; the output 2 less and 5 more); six slices of the down projection instead of three (3 to 10 us more). Of their own
  tile's other shapes one of 48 columns gained 1.7 us a layer for both matrices, on the same bits, and serves calls of 33 to 48 columns. Above 64 columns the two still read their matrices
  twice, which is most of what is left there: 66 us a layer beside the MLP at 96 columns against 45 at 64.

**Where a prompt's time goes.** A call of 2,048 tokens, median µs of a kernel with one, two and three terms: gate and up projection 970, 1,917, 2,687; down
projection 489, 877, 1,218; QKV 394, 411, 570 (two terms by default); attention output 161, 175, 248. A further term runs at 84 to 95 % of the
card's FP4 rate, taken as 838 T multiply-adds a second at 2.4 GHz. All that the two-term gate and up projection does after its matrix product (the sums
to shared memory, SwiGLU, the next input's codes) takes 5 to 6 % of its time, spread over the steps.

### 5.7 Not measured

- Another engine's quality on this release.
- Drafted decoding with `--kv-dtype bf16` since the trees.
