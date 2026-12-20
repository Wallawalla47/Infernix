# Muse Glimmer 1.5 design

Meta's Muse Glimmer 1.5 30B, from its official NVFP4 release, resident on one RTX 5090. Preparing the artifacts and running
the model are in the [user guide](../muse-glimmer.md). Sections 1 to 4 say what the model is and how the implementation is
built; section 5 holds the measurements and what is still owed.

## 1. Sources

| Part | Repository and revision | What is used |
|---|---|---|
| Model | `meta-models/Muse-Glimmer-1.5-30B-NVFP4` at `10be8b0abc62ea899ac715f7d9ad29517b203604` | text (four shards) and vision (the fifth) |
| Drafter | `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` at `29586efd3008f8df8f0c6fd573ec283e3cd85e43` | the DFlash2 drafter, NVFP4: the `dflash2` component of the same artifact, or a companion (`--draft-model`) with the same bytes |
| Quality reference | `meta-models/Muse-Glimmer-1.5-30B` (BF16) at `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa` | reference logits only; 51.88 GiB of text weights do not fit the GPU |
| Reference code | Transformers at `db29288bb61f29535a855fa8611cf7c6d4b2c74e` | the arithmetic, the media processor and the chat template |

The release has no MTP heads. The drafter's 2-bit head screen is fitted from the stored head at startup, so no artifact holds one.
The converter checks every file against its pinned SHA-256 and keeps the stored words: E2M1 codes, E4M3 block scales, FP32
multipliers and the MLP's calibrated input scales. Nothing is requantized.

## 2. The model

- 52 layers, hidden 6656, MLP 19968, vocabulary 202048, context 1,048,576. 32 query heads share 2 key/value heads of
  dimension 128.
- Layers 3, 7, 11, ... (13 of them) attend to the whole context without a rotary embedding. The other 39 attend to the last
  2,048 positions, with one.
- The MLP's 156 projections are W4A4 with calibrated input scales. The attention projections and the head are W4A16. The
  release stores keys and values in BF16, and so does the engine.
- A block norm's gain is `1 + weight`; the final norm's is `weight`. Reading the final norm like the others was a defect of
  this work (section 5.1).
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

By default (`--kv-dtype int8`) the global layers hold INT8-G64 rows: 256 codes and four FP16 scales for K and for V, 6,864 bytes a token
instead of 13,312. The attention copies a unit's codes into the tile's own shared memory and expands them there, so a CTA needs no
more memory and two still fit an SM. The local rings stay BF16, as their size does not grow with the context.
A prompt call does not expand them (fast paths `prompt-int8-scores` and `prompt-pv8`): the scores are integer products of the key
codes with the query as int8 codes of 64 values, and the output is integer products of the value codes with a 64-key unit's
probabilities as uint8 codes. An integer tensor core does twice the products a BF16 or FP16 one does. A row's codes
come from that row alone, so its bits do not depend on the call's width here either.

The other formats (`bf16p`, `fp8`, `nvfp4`, `k8v4`, `vq2`, `k4v2`) use the codecs of rows of 128 values Inkling 2 has
(`ops/inkling2/kv_codec.cuh`). `kernels::coded_rows` stores a row's codes and side record, and the attention stages a 64-key unit of
both and expands it in place. `vq2` and `k4v2` hold rows turned by a Hadamard matrix: the query is turned the same way and the output
turned back. A `bf16p` row whose exponents do not fit has no packed form; the request that wrote it fails, and its cached pages go.

**Calls.** A call is `batch` lanes of `width` consecutive positions. Every host decision (positions, lanes, pages, sampling)
reaches the kernels as device words in one upload, so one captured CUDA graph per (batch, width) runs anywhere in the context.
Decoding uses width 1; with the drafter, also one column more than the drafts a round verifies. The graph is in two parts, so the GPU
starts the first two layers while the host launches the rest (`CallGraph`).

A prompt runs in calls of 2,048 tokens, or of 1,024 while other requests are active, so they wait less for their next token. Short
prompts, or short ends of cached ones, of up to 64 tokens share one call (`prefill_joins`), decisions (`/v1/decide`) among them: each
row has a readout of its own. Neither choice changes a bit. After the last
layer's keys and values only the rows the output head reads go on; a call that gives no token ends there.

A prompt call's projections run on tensor-map (TMA) tiles of 128 or 256 tokens from 129 to 256 columns on. From 256 columns the MLP
is two launches: the gate and up projection's tile applies the SwiGLU, with the model's own BF16 roundings, and writes the product
as the down projection's 4-bit activations (`ops::rounded_mlp_fused_nvfp4`). With an adapter its three steps stay apart. A launch
of these tiles runs in rounds of one thread block an SM, 170 at a time, and the attention's in rounds of two, so a tile size is
chosen for how full its last round is.

The attention folds a row's keys in segments, always in the same order, so a thread block can do all of a row's segments or a few of
them with the same result. A call of up to 16 tokens cuts every block over the SMs. A wider one does so with the blocks that do not
fill a round (`cut_blocks`): the four left over from a full call's 1,024, or all 32 of a 64-token turn after a long cached
conversation, which would otherwise leave nine tenths of the GPU idle. Their partial sums use workspace that a narrow call's own
columns leave free. None of this changes a bit, so one position gives the same output in a call of any width.

**Drafting.** The drafts go from the drafter to the verification call on the device. The target writes its keys and values in
place: a rejected column needs no rollback, as its rows are written again before anything reads them. Sampled requests draft
too: a column is drawn from the target's own distribution and compared with the draft.

The drafter always proposes 15 tokens; by default (`--draft-tokens auto`, `program/draft_policy.h`) each round chooses how many
to verify. The choices are the captured widths 1, 4, 6, 8, 11 and 16. The round takes the one that promises the most tokens a
second over its lanes, from the drafts' probabilities, calibrated on what each lane accepted, and the calls' own times, measured
at startup and by every round. Where plain rounds are faster it stops proposing, and tries the drafter again after 2, 4, 8 and
then every 16 rounds.

Lanes of one round may verify different numbers of drafts (`DraftPolicy::split`). The call is then cut into rows of four columns, and a
lane takes as many rows, one after another, as its drafts are worth, up to 16 columns. The calls have 4, 8 or 16 rows, because a call's
time rises in steps at 16, 32 and 64 columns. A round is split where that promises more tokens a second than one length for all.

Only the lanes that can verify drafts are in the drafter's batch, and the policy prices a proposal by their number. A lane whose copied
text promises nearly as much as its drafts would stays out of it (`DraftPolicy::proposers`). A request of one token, such as a decision,
fills no drafter rows at all, except for a snapshot. While the host reads
a round's draw, the GPU already projects its columns for the drafter (`DFlash2Drafter::project`); the keys and values enter the drafter's
rings once the Engine has decided what each lane accepts, so no rejected column ever reaches a ring or a snapshot.

The drafter's own keys and values of a prompt are computed behind the first token's draw: launched while the host waits for that
token and not waited for, so the drafter does not delay it. Only a call that takes a prefix snapshot fills them first, as the snapshot
holds them. Above 256 columns their projection from the target's outputs uses two 4-bit terms, which can change what is drafted
and never what is generated. The rows of short prompts that shared a call enter the drafter in one call too (`append_rows`).

The drafter ranks its candidates through a 2-bit copy of the output head and computes exact logits for the survivors
(`--no-head-screens` turns that off); the drafts are the same. `--ngram-draft-tokens` also proposes text copied from the request
itself, up to 63 tokens, when the round policy expects it to beat the drafter. With `--ngram-archive-mib` the copies may also come from
the session's earlier requests, where those match more of the last tokens than the request's own text does.

**The draw.** Every sampled column of a call is drawn on the GPU in one go. Presence and frequency penalties are taken off the logits first
(`ops::apply_token_penalties`): a column's counts are the lane's, which the commit keeps, and the drafts before it in its row, so a
penalised request verifies drafts like any other and gets the tokens it would get one at a time. When every row is greedy or has a top-k
of at most 64, `ops::sample_top_k` finds the candidates in one pass over the logits and draws from them; other rows, and those beside
them, take the support mask and the general draw. Both give the same tokens. A step-constrained row (`/v1/decide` with steps) has its
logits constrained and its record written on the GPU as well. It still verifies no drafts, because it reports every draw.

**Draft trees.** With `--draft-tree-nodes` or `--ngram-tree-nodes` a round of one request may verify up to three paths of drafts, or
of copies, in one call (`program/trees.cpp`). Each path is a row of the call that continues the same lane, so the state is not copied:
on the local layers a path reads the lane's ring and then its own rows, which stay beside the ring for the round, and on the global
ones it reads through a page-table row of its own, which names the lane's pages except the one or two the round writes. The path
that matches the target's own tokens furthest moves into the lane. The policy takes a tree where it promises more tokens a second
than the chain.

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

A prompt call is cut for a snapshot only where the snapshot lies more than 64 tokens before the call's end; a nearer one is taken from the
rings as the call leaves them. The target's ring keeps 64 positions more than its window for that. The drafter's ring does not: the few oldest
of the 2,048 rows it conditions on may then be newer ones, which can change a draft and never a token.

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
ranks are computed on the device.

**Constrained turns.** A turn is a chain of messages to a recipient: the model itself (reasoning), commentary, the user, or a
tool. Schemas, strict tools and forced tool choice compile to one grammar over that chain. Tool calls use the model's own XML
form (`JSONFormat::kAtemXML` in the vendored xgrammar). Anything the model writes outside the form becomes text.
Commentary is published as content; Meta's response template drops it.

**Media.** The frontend decodes, resizes (Lanczos, as the reference does) and cuts patches on the CPU, and keeps them as bytes.
The tower normalizes them on the GPU, encodes an item when a prompt call first needs its rows, and writes the rows over the
text embeddings before layer 0. Attention is the shared packed kernel (`ops::packed_softmax_attention`) and the first MLP
matrix the shared W4A16 one; the MXFP8 projections are the tower's own. The tower never attends across frame groups, so a video is
encoded in runs of groups within the buffers of one image. Where prompts with media alternate, the rows of a run not read yet wait in host
memory, so no run is encoded twice. With `--vision-offload on` its weights lie in pinned RAM, and each of
the 50 blocks is copied into one of two device slots while the block before it runs (a 4,096-token image: 795 ms against 790,
198 MiB of weights on the device against 1,650). The prefix cache's block keys include each item's place, size and patches.

## 4. Limits

The Engine refuses these options by name:

- **Not applicable to this model:** expert, n-gram table and loop-adapter options, `--vision-max-merged` (the processor fixes an
  image's tokens), and `--rope-yarn-factor` (the context is already 1,048,576 tokens).
- **Excluded by the route's definition**, as for every family: `--vision`, drafting and `--ablate` beside `--lossless`.
- **Trees** beside `--lossless`, `--kv-dtype bf16p` or a fixed `--draft-tokens`.

## 5. Measurements

Windows 11, RTX 5090 (PCIe Gen5 x8), CUDA 13.4, `sm_120a`, 19 and 20 December 2026. Unless a table says otherwise: BF16 keys and
values, the default prompt route, greedy.

### 5.1 Quality

**Against the exact route.** Two windows of 4,096 tokens (7,253 scored) of the repository's documentation, scored by
`infernix-perplexity`. `--lossless` computes what Transformers' code does with every operation rounded once, so this is the
distance the kernels and the 4-bit MLP activations add.

| Route | Perplexity | Mean KL from `--lossless` (nats) | Same top token |
|---|---:|---:|---:|
| `--lossless` | 7.5076 | | |
| default: prompts' attention projections from 4-bit activations in two terms | 7.6104 | 0.0174 | 0.935 |
| `--reproducible`: 16-bit activations | 7.6460 | 0.0176 | 0.940 |

**Between the paths.** One model file, one build, INT8 KV unless the row says otherwise; each fast path alone on top of the 16-bit
prompts of `--reproducible`, then all three. Perplexity and KL from the 16-bit row: `infernix-perplexity --quick`, 250,718 tokens
(63 windows of 4,096 tokens, 8 of 32,768). KL from exact arithmetic: `infernix-certify` on 8 chunks of 2,048 tokens (8,184 scored)
against `--design`, which computes the checkpoint's own arithmetic, 4-bit MLP inputs included, exactly.

| Prompt path | Perplexity, 4,096 | 32,768 | KL from 16-bit, 4,096 | 32,768 | KL from exact arithmetic |
|---|---:|---:|---:|---:|---:|
| 16-bit | 4.8260 | 4.2996 | | | 0.0366 |
| `prompt-a4-residual` | 4.8288 | 4.2958 | 0.0313 | 0.0263 | 0.0385 |
| `prompt-int8-scores` | 4.8252 | 4.3014 | 0.0308 | 0.0258 | 0.0377 |
| `prompt-pv8` | 4.8276 | 4.2983 | 0.0306 | 0.0256 | 0.0382 |
| all three (default) | 4.8273 | 4.2997 | 0.0312 | 0.0261 | 0.0381 |
| 16-bit, `--kv-dtype bf16` | 4.8226 | 4.3004 | 0.0305 | 0.0256 | 0.0380 |
| `prompt-a4-residual`, `--kv-dtype bf16` | 4.8248 | 4.3008 | | | |

No row's perplexity is more than 0.09 % from the 16-bit one's, and none by more than 1.8 standard errors over the windows. Every change
moves the output by the same KL, a KV format finer than the base's included, so the figure is not a path's own error: the MLP's
4-bit inputs turn any small difference into other codes. The last column's spread is of that kind too (the finer BF16 rows score
no better than the default), and eight chunks do not rank the rows.

At 512 tokens (50 chunks, 12,750 scored) against `--lossless`, whose MLP inputs keep 16 bits: default 0.0236, with BF16 KV 0.0231,
16-bit prompts 0.0235 with INT8 and 0.0240 with BF16 KV; tokens scored through the decode route 0.0226 (default) and 0.0231
(`--reproducible`, BF16 KV). NVFP4 KV is the one that measures worse, 0.0263.

The other KV formats:

| `--kv-dtype` | 4,096 | against `bf16` | 32,768 | against `bf16` |
|---|---:|---:|---:|---:|
| `bf16p` | 4.8248 | the same | | |
| `k8v4` | 4.8233 | -0.03 % | 4.3022 | +0.03 % |
| `fp8` | 4.8309 | +0.13 % | 4.3029 | +0.05 % |
| `nvfp4` | 4.8393 | +0.30 % | 4.3067 | +0.14 % |
| `k4v2` | 4.8545 | +0.61 % | 4.3258 | +0.58 % |
| `vq2` | 4.9678 | +2.96 % | 4.4204 | +2.78 % |

By domain the default route's perplexity differs from the 16-bit one's by +0.18 % (English reference), +0.06 % (long-form English),
-0.24 % (Chinese) and +0.21 % (code). INT8 rows move the output by a mean KL of 0.031 at 4,096 tokens and 0.026 at 32,768.

**Against the BF16 checkpoint**, which the release was quantized from: 224 teacher-forced positions of 12 held-out prompts, reference
logits from Transformers. Mean KL 0.0876 on the default route and 0.0637 with 16-bit activations, median 0.0105 and 0.0112; a few
positions set the means, so 224 positions do not separate the two.

**The other engines' arithmetic**, read from their source on 20 December 2026. The release gives the MLP 4-bit inputs and the attention
projections and the head 16-bit ones (`W4A16_NVFP4`).

| | Attention projections, prompts | Attention projections, decoding | MLP |
|---|---|---|---|
| llama.cpp b12973 | 8-bit | 8-bit | 4-bit in prompts, 8-bit in small batches |
| SGLang | 16-bit | 16-bit | 4-bit |
| Infernix, default | two 4-bit terms | 16-bit | 4-bit |
| Infernix, `--reproducible` | 16-bit | 16-bit | 4-bit |

Neither engine's quality has been measured on this release here: llama.cpp b12973 refuses its quantized embedding.

**The vision tower.** Against the pinned Transformers code in FP32 on the same stored weights
(`tools/muse_glimmer/reference/vision_tower_parity.py`), the CPU reference the tests use is within 0.003 (relative L2) for the
embedded patches and for everything after the last block, and within 0.026 on average and 0.040 at worst for what one block adds. The
GPU tower's blocks are within 0.037 of that reference. Fifty blocks multiply any rounding: changing the last bit of the first block's
input moves the reference's own rows by about as much as the GPU tower differs from it (0.26 for a small image, 0.08 for a video).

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

Only the last column (24 texts) was measured after the last group of changes below. They make the `bf16` drafted rates too low and the
first tokens 1 to 2 % too long.

The first token comes as soon with the drafter loaded: 20.7, 66.7, 122.2, 259.7 and 2,641 ms with INT8 rows, on the same text.

The other KV formats save memory, not time: only INT8 has integer attention, and the others are expanded to BF16 in place.

| `--kv-dtype` | First token, 4,096 | 32,768 | Decode, no drafter, 4,096 | 32,768 |
|---|---:|---:|---:|---:|
| `bf16p` | 265 ms | 3,001 ms | 94.5 tok/s | 88.8 tok/s |
| `k8v4` | 264 ms | 2,890 ms | 95.2 tok/s | 90.4 tok/s |
| `fp8` | 264 ms | 2,905 ms | 95.2 tok/s | 90.3 tok/s |
| `nvfp4` | 262 ms | 2,844 ms | 95.2 tok/s | 90.4 tok/s |
| `k4v2` | 265 ms | 2,947 ms | 91.9 tok/s | 86.7 tok/s |
| `vq2` | 266 ms | 2,942 ms | 91.8 tok/s | 86.7 tok/s |

`vq2` and `k4v2` search 512 patterns for every eight values they store. Four warps share a row's search; one warp a row decoded
85.1 and 89.0 tok/s at 4,096 tokens.

The drafted rates are means over 24 texts and depend strongly on the text: single passages gave 177 to 791 tok/s, so means over a few
texts mislead. After 16-bit prompts (`--reproducible`'s) the same texts gave 356, 320 and 272 tok/s; paired over the 72 texts the
default route is 1.4 % slower with a 95 % interval from 8.1 % slower to 5.9 % faster, so no difference is shown, nor its absence.
Without the drafter decoding is near the limit the memory sets: reading the weights once a token allows about 120 tok/s.
Meta quotes 258.6, 226.7 and 162.1 tok/s with its drafter at 128, 32K and 128K tokens of context on the same GPU, without saying on
what text, so the two cannot be compared directly.

A new turn after a cached conversation, the prompt call alone:

| New tokens | after 8,192 | after 32,768 | after 131,072 |
|---|---:|---:|---:|
| 64 | 15.7 ms | 17.9 ms | 26.6 ms |
| 400 | 46.7 ms | 57.7 ms | 104.8 ms |

Requests decoding together, 256-token prompts, drafted, the sum over the requests: 395 tok/s for one (six texts), 801 for four
(three texts), 932 for eight (two texts). Without the drafter eight requests decode 719 tok/s.

What single changes gave, each against the same build without it or the build before it:

| | Before | After |
|---|---:|---:|
| Prompt attention projections from two 4-bit terms, first token after 32,768 tokens | 4,010 ms | 2,987 ms |
| A full call's last attention blocks cut over the SMs, after 131,072 tokens | 19,952 ms | 19,171 ms |
| The two-term projections on the TMA GEMM, after 4,096 tokens | 295.9 ms | 280.0 ms |
| The MLP in two launches, after 4,096 tokens | 280.7 ms | 267.3 ms |
| A short call's attention blocks cut over the SMs, 64 tokens after 131,072 | 85.3 ms | 26.6 ms |
| An INT8 history's attention on integer tensor cores, after 131,072 tokens | 18,723 ms | 15,420 ms |
| The drafter's 2-bit head screen, four requests | 773 tok/s | 801 tok/s |
| The drafter's prompt rows behind the first token's draw, 24 texts of 4,096 tokens | 282.2 ms | 274.5 ms |
| Four 16-token prompts in one call, first token | 52 ms | 18 ms |
| Vision tower on Tensor Cores, a 4,096-token image | 24 s | 0.79 s |
| Scoring in whole prompt calls | 712 tok/s | 9,390 tok/s |

The drafter's prompt rows behind the draw leave a whole request of 256 new tokens as long as it was: over 24 texts and two runs -0.24 and +0.10 % after 256
tokens, -0.34 and -0.28 % after 1,024, -0.16 and -0.09 % after 4,096, with the same text.

The last group of changes was measured together, before and after, alone on the machine and with the same tokens in every case:

| | Before | After | Time |
|---|---:|---:|---:|
| Drafted decoding, 24 texts of 256 tokens (three pairs) | 360 to 365 tok/s | 384 to 386 tok/s | -5.8 to -6.7 % |
| 24 texts of 1,024 tokens (two pairs) | 347, 348 tok/s | 368, 369 tok/s | -6.0, -6.3 % |
| 24 texts of 4,096 tokens | 311 tok/s | 331 tok/s | -6.7 % |
| Eight requests of 1,024 tokens, 3 texts | 889 tok/s | 912 tok/s | -2.6 % |
| First token after 1,024 / 4,096 / 32,768 tokens | 66.8 / 280.9 / 2,655 ms | 65.8 / 276.9 / 2,596 ms | -1.5 / -1.4 / -2.2 % |

Every one of the texts became faster, by 2.3 to 12.6 %. What the group holds:

- The 16-bit GEMM of a round's few columns takes two or four row tiles a block over one copy of the activations
  (`Nvfp4SlicedRowsInstance`), with the same bits. 16 columns: the attention input 37.5 to 25.2 us, its output 19.6 to 15.5, the drafter's
  gate and up projection 139.9 to 94.8, its down projection 78.5 to 62.0 and its feature projection 133.7 to 90.8.
- The candidate selector's projection has an instance of its own instead of the general BF16 kernel.
- The drafter's five context projections are one launch, and begin while the host reads the round's draw.
- The verification graph is in two parts, and the last layer computes only the rows that are read.

Three more changes show only through the server (four lanes; the same build with each switched off):

| | Before | After |
|---|---:|---:|
| A decision (`/v1/decide`, about 380 tokens of prompt), median of 40: its probabilities computed on the GPU | 53.5 ms | 49.9 ms |
| First token of a second turn after about 410 cached tokens, median of 24: only a short snapshot's live rows are copied | 32.5 ms | 29.5 ms |
| 256 tokens of the one request that can draft beside three with a penalty, 6 runs: only its lane is proposed for | 0.708 s | 0.630 s |

The pass of 20 December over the design's proposals kept these. Each is against the same build with that change switched off; the
requests' tokens are the same:

| | Before | After |
|---|---:|---:|
| One request with a presence penalty of 0.5, which now drafts, greedy, 12 texts | 94.5 tok/s | 289.3 tok/s |
| The same, sampled, 8 texts | 94.4 tok/s | 184.7 tok/s |
| One sampled request (temperature 1, top-p 0.95, top-k 64) with the compact draw | 183.3 tok/s | 188.2 tok/s |
| The draw alone, 16 and 128 columns | 241, 785 us | 29, 74 us |
| Eight decisions in one prompt call, 16 and 64 tokens each | 100.4, 112.3 ms | 18.1, 36.6 ms |
| A request of one token, which fills no drafter rows, after 256 / 1,024 / 4,096 tokens | 21.8 / 72.3 / 282.4 ms | 20.4 / 71.4 / 279.0 ms |
| Two requests verifying 16 columns each, four verifying 8 (4 texts): the output head takes 32 columns in two passes of 16 | 391, 579 tok/s | 397, 589 tok/s |
| Three requests that copy from their own text beside one that writes prose, `--ngram-draft-tokens 31`, 24 texts, two pairs | 1,445, 1,442 tok/s | 1,479, 1,476 tok/s |

With eight sampled requests the compact draw went from 694 to 713 tok/s, but the rounds chose other draft lengths there. Prompts with images whose
calls alternate encode each run once (no time measured), and step-constrained decisions make their records on the GPU (no time measured).

Through `infernix-serve` with eight lanes, all of the changes above and one more, two starts without and two with them, medians; the answers were the
same in all 90 comparisons:

| | Before | After |
|---|---:|---:|
| A decision of one question (30) | 50.8, 50.3 ms | 39.0, 38.9 ms |
| A decision of eight questions over one text (20) | 400, 401 ms | 311, 309 ms |
| First token of a first turn of about 400 tokens (20) | 61.8, 61.5 ms | 50.6, 50.5 ms |
| First token of a second turn that adds a long message (20) | 53.2, 53.2 ms | 41.8, 42.0 ms |
| First token of a second turn that adds a short one (20) | 30.5, 30.6 ms | 30.7, 30.5 ms |
| 400 tokens with a presence penalty, which soon repeat themselves (7) | 96 tok/s | 806 tok/s |
| From the start to the first accepted request | 7.8, 7.4 s | 6.5, 6.4 s |

The first-token gains come from the one more change: a snapshot up to 64 tokens before the end of a prompt call no longer needs a call of its
own when the drafter is loaded. The start is shorter because each call is timed once instead of twice; over 56 calls the one time differed from
the better of two by 0.2 % on average and 1.9 % at most.

Lanes with draft lengths of their own, against the build before, with 256 new tokens a request and the same tokens in all 44 comparisons:

| | Before | After | Per text |
|---|---:|---:|---:|
| Eight requests of 1,024 tokens, 5 texts, two pairs | 937, 938 tok/s | 1,015, 1,015 tok/s | +5.1 to +11.1 % |
| Four, 6 texts, two pairs | 662, 665 tok/s | 681, 681 tok/s | +0.8 to +7.6 % |
| Two, 8 texts, two pairs | 417, 416 tok/s | 424, 424 tok/s | -0.2 to +4.4 % |
| Eight sampled, 5 texts, one pair | 728 tok/s | 736 tok/s | +0.2 to +2.9 % |
| Eight of 32,768 tokens, one text | 710 tok/s | 730 tok/s | +2.9 % |

The cut blocks gain nothing where a call fills its rounds or the history is short: 400 tokens after 2,048 and 8,192 took 0.2 and 0.7 %
longer, and a 32,768-token prompt in calls of 1,024 0.2 %.

Tried and left out:

- Draft trees by default: with `--draft-tree-nodes 16` the 24 texts gave 358.8 tok/s at 256 tokens and 314.0 at 4,096, against 359.6 and
  314.8 without. The trees stay an option; they do not change the output.
- Copies of the request's own text: 48 to 53 % faster where the text repeats, but 2.2 % slower on ordinary text with eight requests,
  so `--ngram-draft-tokens` is off by default.
- FP16 accumulation of the attention's value products: first token 0.9 % sooner after 32,768 tokens, 0.4 % after 4,096, decoding
  unchanged; one case of its accuracy test failed.
- Attention in blocks of 8 or 16 positions: 1 and 8 % slower after 32,768 tokens.
- The 128-token tile for the MLP's down projection above 1,152 columns: slower than the 256-token one.
- 8-bit activations for the drafter's MLP, and a third 4-bit term for the prompts' projections: no gain. 4-bit ones for the drafter's MLP
  could save 1 % of a round at most since its GEMMs take several row tiles, before any draft they lose; not run.
- Judged from traces, not built: queueing a prompt call behind the one before it (0.15 % of a prompt is idle between calls), one fused MLP
  kernel for a round's columns (at most 0.9 %), and packing the next attention input in the residual kernel (at most 0.8 % of a prompt).
- Attention blocks of four positions counted from a call's first position instead of the context's start, with the blocks of a short context
  bounded: the round after 1,024 / 32,768 / 131,072 tokens took 12.44 / 13.29 / 15.44 ms against 12.35 / 13.17 / 15.38 with seven drafts, and
  12.85 / 13.77 against 12.91 / 13.79 with fifteen.
- The last two prompt calls cut evenly where the last one would be short: 142.4 ms against 135.1 for 2,049 tokens, 292.0 against 284.4 for
  4,160, and 2,674 against 2,623 for 32,832.
- The drafter's two candidate tables in host memory (197 MiB of VRAM saved): 282.5 tok/s against 292.6, slower on all 8 texts.
- A round's price by the sum of its lanes' contexts instead of the longest one: eight lanes took 34.4 ms a round after 2,048 tokens and 34.7 after
  32,768, so there is little to price.
- INT8 rows without the integer paths, as `--reproducible --kv-dtype int8` still runs them, are no faster than BF16 ones: first token
  1.3 % later after 32,768 tokens and 3.3 % after 131,072 (19 December's kernels).

`--lossless` takes a prompt at about 45 tokens a second.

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
  moves the default route's. The design reference runs with an adapter too.
- The coded KV formats' attention meets its FP64 criterion over the decoded rows. The stored rows of `vq2` and `k4v2` equal the host
  encoder's bit for bit.
- Through `infernix-serve` with `--kv-dtype nvfp4`, trees, a replaced chat template and the session archive: a second request copied from
  the first one's answer and gave the same text as without a session.
- Through `infernix-serve`: text, images, video, a scanned PDF, JSON schemas, tool calls, `/v1/decide`, editing a file, and four requests
  answering the same alone and together.
- The one-file artifact (text, vision, drafter): its objects equal the separate files' bit for bit, and 300 greedy tokens are the same with
  the bundled drafter, with the companion and without one. `infernix-serve` is ready 5.2 s after its start, the head screen's fit included.

### 5.5 Not measured

- Another engine's quality on this release (section 5.1).
- Eight requests that copy or draft trees since the last group of changes.
