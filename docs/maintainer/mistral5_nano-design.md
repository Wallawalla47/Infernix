# Mistral 5 Nano design

Mistral 5 Nano (NemoChonk Nano 95B-A7B Preview, `MistralLarge5ForCausalLM`) on one RTX 5090, as the `mistral5` family. Running
the model is described in the [user guide](../mistral5-nano.md), the options in the [CLI guide](../cli.md#mistral-5-nano-text-generation)
and the making of an artifact in [weight conversion](../weight-conversion.md#start-with-an-official-recipe). This document says what
the model is, how the implementation is built and why, what was measured, and what is still open. Source comments cite its sections
by number.

## 1. Decisions

| Decision | Reason |
|---|---|
| One artifact with the weights as published. The weight set is chosen at load (`--weights`) | Every 8-bit form is an exact function of the stored bytes, so a second 63 GB file would hold nothing new |
| `dense8` is the default set | It decodes fastest and its quality differs little from `mixed8` (section 14.4) |
| The routed experts keep the published MXFP4 codes and scales | A transcode to NVFP4 is not exact: some rows have scales near 2⁻⁶⁰, outside its range |
| Experts in pinned host memory behind a VRAM cache, with the CPU computing some of the misses | 44.6 GiB of expert records do not fit 32 GB |
| A Program of its own on the shared expert-offload runtime | The Qwen4 Program is written around its own state and forward pass. Sharing it would have put family branches throughout, and copying it would have duplicated some 15,000 lines |
| 16-bit activations by default | 8-bit activations sped up long prompts, slowed decoding and raised the KL. They stay an option (`--a8-activations`) |
| The FP8 index keys and queries are part of the model on every route | The checkpoint's configuration declares them, and the top-2,048 selection depends on them |
| The exact routes follow the published native definition, with one rounding where it rounds | A fused kernel's single rounding is another result. It can only be a fast path |
| Equal scores go to the lower id, in routing and in key selection | The result has to be deterministic |

## 2. Setup of the measurements

RTX 5090 on PCIe Gen5 x8, Windows 11, CUDA 13.4, MSVC Release, December 2026. Unless stated otherwise: one request, INT8 KV, a
context of 8,192 tokens, `--spec auto`, replies of up to 384 tokens at temperature 1.0 and min-p 0.005. Compared builds ran in
alternating order.

## 3. The model

### 3.1 Configuration

| Item | Value |
|---|---|
| Size | 95.2 billion parameters, 6.7 billion active a token |
| Hidden size, vocabulary | 3,072; 262,144 (1,000 special tokens, then 261,144 ranks); embedding and head are separate |
| Blocks | 40: 32 with a Gated DeltaProduct (GDP) mixer, 8 with sparse multi-query attention. 28 have a mixture of experts (20 GDP and all 8 sparse), 4 GDP blocks a dense feed-forward of 12,288, 8 GDP blocks neither |
| Names in the checkpoint | `layers.N` counts the 72 symbols of the layer pattern, not the blocks. The experts of a block share their mixer's N, a dense feed-forward has its own |
| GDP | 24 heads, key 128, value 64, three Householder updates a token, a depthwise convolution of width 4 over q, k and v (16,896 channels), SiLU, a norm per 64 values after the gate |
| Sparse attention | 16 query heads over one key/value head of 256, no position encoding, at most 2,048 keys a query |
| Indexer | 4 heads of 128. Query: LayerNorm of the normed input, then `wq_b`. Key: `wk`, then LayerNorm. Score = Σₕ wₕ · ReLU(qₕ · k) / √512 with FP8 q and k, over every position up to the token's own |
| Wide residual | Three BF16 streams, each starting as the embedding. Read: RMSNorm(Σₛ σ(rₛ) Xₛ). Write: Xₛ ← γₛ Xₛ + 2σ(wₛ) U, with γₛ = 1 − 0.1 σ(−ρₛ) |
| Routing | 512 experts. The top 10 of σ(l) + bias; weights σ(l) / Σσ(l) × 3.16 |
| Routed branch | Reads the block's input, not the mixer's output: projection to 768, experts 768 → 4,096 → 768, weighted sum, RMSNorm, projection back to 3,072 |
| Shared expert | 3,072 → 4,096 → 3,072, reads after the mixer's write and is added to the routed branch |
| Activation | relu(16 tanh(x / 16))² |
| MTP | One block, trained for three draft steps, with sparse attention, an indexer and 512 experts of its own. It shares the embedding and head |
| Vision | Pixtral tower: 30 layers of 2,048, patch 14, images up to 1,540 pixels a side, 2 × 2 patches to a cell |
| Norm epsilons | 1e-5; 1e-6 for the indexer's LayerNorms and the GDP's q/k norms |
| Context | 1,048,576 tokens |

### 3.2 Stored formats

- **Experts.** MXFP4: two E2M1 codes a byte and one power-of-two UE8M0 scale per 32 weights. Over every expert the scale words lie
  in 61 to 126. A row's scales span 0 to 2 binades in 99.7 % of rows, but up to 32 in expert 74 of layer 5, which sets the width of
  the exact sums (section 9.8).
- **Dense weights.** BF16. 1.23 billion of the trunk's parameters also carry a power-of-two scale per 32 weights for 8-bit use: the
  attention, shared expert and dense feed-forward matrices and the index query. The GDP, the latent projections and the head have
  none.

### 3.3 Semantic points

- The residual streams, and the sum of routed and shared output, are BF16.
- The routed experts round the clamp to BF16 before squaring it. The shared and dense feed-forwards square in FP32 and round once.
  The two differ on 448 of the 65,536 BF16 inputs.
- The checkpoint declares an FP8 KV cache for the trunk and none for the MTP block. `fp8-blocked` reproduces that row (section 13).
- Every request states its reasoning effort to the model. Unset means `high`.

## 4. What is shared with the other families

| Part | Shared code |
|---|---|
| Expert offload: VRAM cache, RAM and SSD tiers, CPU team, miss planning, warm start | `src/runtime/expert_offload`, `src/ops/offloaded_sparse_moe` |
| GDP | built on the gated delta rule's kernels (`src/ops/linear_attention/gated_delta_net`) |
| Sparse attention and index selection | `src/ops/qsa` |
| Paged KV, prefix cache with host and SSD tiers, media cache, reasoning-loop guard | the shared runtime and model components |
| New | the static wide residual (`src/ops/wide_residual`), MXFP4 experts, the latent combine, the Pixtral tower, and the Tekken tokenizer and chat format |

## 5. Architecture

### 5.1 Family, Program and ownership

- `src/models/mistral5/config` interprets the checkpoint's own parameters and refuses keys whose meaning differs.
- `load` binds logical parameters to the stored objects and applies the chosen weight set (section 6.3).
- `execution` holds the mathematics of a block: GDP, sparse attention, latent experts, feed-forward, MTP and vision.
- `program` owns the mutable state: lanes, KV pages, recurrent slots, graphs, expert frames, prefix cache, drafts and trees.
- `frontend` holds the chat format, constraints, image processing and reply parser. The tokenizer is the `Tekken` pipeline of the
  shared tokenizer.
- `src/runtime/engine/mistral5_instance.cpp` validates options, plans memory and selects fast paths.

The expert cache changes only between rounds, and in decoding on 16-bit activations where an expert is placed changes no bits. A
verification round reads the live recurrent state and commits only the accepted columns. A cancelled or failed row commits none.

### 5.2 Dataflow of a token

```text
embedding (host) → three BF16 streams
each block:
  read → mixer input            (and, with experts, read → routed input)
  expert stream:  router, projection to 768 → top 10 → cached / copied / CPU experts ─┐
  main stream:    GDP or sparse attention → write → read → shared or dense FFN        │
                  combine the routed sum → norm → projection to 3,072 ◄───────────────┘
                  write
final read → head → sampler; the drafter starts from the final hidden row
```

Because the routed branch reads the block's input, its experts are fetched and computed while the mixer runs.

## 6. Artifact and recipe

### 6.1 One artifact, three weight sets

| `--weights` | In 8 bits | In BF16 | Matrices converted at load |
|---|---|---|---:|
| `dense8` (default) | attention, feed-forward, GDP and latent projections, output head | routers, GDP decay and β rows, index keys, norms | 209 |
| `mixed8` | the matrices the checkpoint has 8-bit scales for | the rest | 88 |
| `exact` | none | everything, as stored | 0 |

The routed experts are the same in every set. The large matrices that stay in 16 bits are packed without loss to about 12 bits a value
(`bf16_p12`) where that decodes faster. The trunk takes 4.20 GiB of VRAM with `dense8`, 5.53 with `mixed8` and 6.12 with `exact`.

`--reference` and `--a8-activations` use `mixed8` unless told otherwise, with the checkpoint's own scales. `--lossless` accepts
`exact` only.

The artifact also stores what drafting and screening need:

| Object | Format |
|---|---|
| MTP projections | Q8 |
| MTP experts | Q2, resident in VRAM |
| Proposal head | Q4 over the 131,072 tokens most frequent in a Tekken count, and their ids |
| Screens of the output and proposal heads | 2 bits |

The MTP block as published is not stored. Its forms change which drafts are accepted, never the output.

### 6.2 Converter

`tools/convert/mistral5.py` (recipe `mistral5_nano`) reads the consolidated checkpoint and maps its names to blocks. It keeps the
stored words of the text weights, the experts and the vision tower. `tools/convert/verify_mistral5.py` checks an artifact against the
checkpoint with its own reader and its own inverse of every name.

- **Expert records** (`mxfp4_expert_rg16_v1`, [storage layouts](storage-layouts.md#92-mxfp4_expert_rg16_v1)). An expert's two matrices
  in groups of 16 rows: 256 bytes of codes and 16 scale bytes per 32 columns, 3,342,336 bytes an expert.
- **Refusals.** A scale that is not a power of two or lies outside [3, 246], and a row whose live scales span more than 90 binades, the
  limit of the exact sums.
- **Component rebuild.** `--rebuild-component mtp=` stores the drafter in other formats and leaves every other object's bytes as they
  were. `--refresh` replaces a component in its existing layout.

### 6.3 The load-time 8-bit codec (contract change)

The loader converts a matrix only where the recipe declares the form in the parameter's Use
([artifact container](artifact-container.md#8-use-permissions-and-auxiliary-inputs)). The codecs are exact and versioned:

- `q8_g32_canonical_v1` is the converter's own Q8: the largest magnitude of 32 weights divided by 127 in binary64, rounded to an FP16
  scale of at least 2⁻²⁴, then each weight times the scale's binary32 reciprocal, rounded to nearest even within ±127.
- `mxfp8_stored_v1` rounds each weight to E4M3 with the checkpoint's stored scale.

Non-finite weights are refused. Matrices are converted one after another through bounded staging, so the 16-bit and 8-bit copies of the
whole model are never resident together. `--lossless` never uses this path. A later change of codec may change the output of the 8-bit
sets, but not of the lossless route.

### 6.4 Disclosure

The startup log says how many parameters were converted, to which format, and the sizes before and after. `--plan` reports the same
as `weights_converted_at_load`.

## 7. Memory

| Item | Size | Where |
|---|---:|---|
| Expert records, 28 × 512 | 44.63 GiB | pinned RAM, if it has room |
| Embedding | 1.5 GiB | pinned RAM |
| Vision tower with `--vision` | 3.11 GiB | pinned RAM, or VRAM with `--vision-offload off` |
| Trunk weights; MTP block, proposal head and screens | 4.20 GiB (`dense8`); 1.44 GiB | VRAM |
| GDP state | 24 MiB of recurrence and 3.1 MiB of convolution history a lane | VRAM |
| KV and index keys | section 13 | VRAM |
| Expert cache | what is left: 7,709 of 14,336 experts with `dense8` and 7,255 with `mixed8` at an 8,192-token context | VRAM |

With less RAM, or with `--expert-ram-mib`, the engine reads part of the experts from the artifact, and their tails from a stripe on a
second drive if there is one. A wide prompt borrows its workspace from the expert cache and returns it. Elastic memory control gives
frames back when another program needs VRAM, and takes them again later. Each lane's KV starts with 16,384 tokens of
memory. The rest of the context's holds experts until a request needs it. The KV capacity promised at startup does not change.

## 8. Performance

**23 December 2026** (main `da1511742` with prefix-cache changes that Nano does not run; `infernix_bench` with the prompts and
settings of the table below, seed 5, a warm-up and four runs, RTX 5090; mean and standard deviation of the runs):

| Prompt | `dense8` | `mixed8` | `exact` |
|---|---:|---:|---:|
| Explanation with thinking, decode | 379.8 ± 4.3 tok/s | 338.4 ± 9.0 | 244.1 ± 4.0 |
| New code, decode | 538.9 ± 36.5 tok/s | 485.1 ± 17.0 | 365.7 ± 26.0 |
| Summary, decode | 457.6 ± 15.9 tok/s | | |
| Text to JSON, decode | 699.2 ± 4.9 tok/s | | |

First token with `dense8`, a warm-up and then the same prompt again and again: 1.66, 1.54, 1.50, 1.41, 1.34 s after 4,096 tokens and 1.64,
1.54, 1.51, 1.48, 1.44 s after 16,384 (the second of two starts was within 0.02 s). The guide gives the median of the first three, as on 20
December. An earlier start of the same evening, three runs each, had 1.88, 1.76, 1.69 s and 1.78, 1.67, 1.64 s; why is not known.

**20 December 2026**, before the pass of 21 December ([section 16.6](#166-the-pass-of-21-december)) and the kernels of 22 December:

| Prompt | `dense8` | `mixed8` | `exact` |
|---|---:|---:|---:|
| Explanation with thinking, decode | 303.0 tok/s | 274.0 | 218.5 |
| New code, decode | 403.1 tok/s | 375.5 | 304.7 |
| Summary, decode | 359.6 tok/s | 314.8 | |
| Text to JSON, decode | 532.7 tok/s | 511.8 | |
| Explanation, greedy | 327.9 tok/s | 290.2 | |
| First token after 4,096 tokens | 1.54 s | 1.62 s | 1.68 s |
| First token after 16,384 tokens | 1.76 s | 1.76 s | 2.95 s |

- The `exact` column was measured on a slightly earlier build.
- **Why prompts of 4K and 16K tokens take nearly as long** in the 8-bit sets. Both bring most of the experts over PCIe once. Copies are active for 1.60 of
  a 16K prompt's 1.90 traced seconds.
- **A larger context.** With 262,144 tokens in place of 8,192 and `--max-concurrency 1` the cache starts with 40 fewer frames, and decode was
  0.6 % slower on the thinking prompt, within the spread. With more lanes all of the KV takes its memory at startup, 492 frames of it. That
  had made decode 1.5 % slower on the thinking prompt and 2.5 % on code (one request, two pairs each).
- **One million tokens.** All five codes hidden in a prompt of 1,039,413 tokens were found, one run each way. With INT8 KV and drafting the
  first token took 6 min 51 s and the reply ran at 193.3 tok/s. With BF16 KV and no drafts it was about 11 minutes and 128.5 tok/s.

## 9. Operations

Production kernels are checked against an independent FP32, FP64 or exact oracle at the model's shapes
([op development](op-development.md)).

### 9.1 GDP chunked prefill

A prompt call runs the recurrence directly over its tokens. From 8 tokens on, a warp holds two state rows and takes eight inputs at a time.
The three updates of a token are applied in order, with the decay on the first and the readout after the last. A prompt cut into calls
gives the same bits as one call.

Beside a fast prompt path (section 16.1) the recurrence runs in chunks of 16 delta steps on tensor cores instead (`gated_delta_net/chunked`, the
Qwen families' solver with this operator's packets): 16,384 tokens of one layer took 9.9 ms and take 2.6. A token's bits then
depend on where its call begins, modulo 16 tokens, so `--reproducible` keeps the form above. Against the FP64 recurrence the Op keeps the
limits of the Qwen families' chunked form: a tighter one for the output than the direct form's (3.5e-3 relative against 4.1e-3), a looser
one for the state (1.2e-4 against 1e-5).

### 9.2 GDP decode, verify, replay records and trees

- The batch form updates one column in each of 1 to 8 lanes and computes the gates itself, so decoding needs no gating launch. It takes
  5.5 µs for one lane and 9.6 µs for eight.
- Verification writes no state. It records each column's three keys and values, its gates and its convolution input, 61,824 bytes a column
  and layer.
- The fold replays the committed columns from those records into the lane's state and writes the convolution history.
- A tree's paths each run from the same initial state.

All forms share one transition function, and the tests require equal bits between them. [ReplaySSM](replayssm-gdn.md) gives the theory.

### 9.3 GDP parent projection, conv and output

- **Parent.** One projection of 18,432 rows writes q, k, v and the output gate. It is Q8 with `dense8` and packed BF16 otherwise. Decay and β
  come from a separate BF16 projection of 96 rows.
- **Prompt route.** Prompts run the BF16 form on tensor cores (`bf16-prompt-mma`) and the Q8 form on two int8 limbs per activation
  (`q8-dual-int8`). On the reproducible route the Q8 matrix is rounded to BF16 for the tensor cores and summed in four fixed parts.
- **Convolution.** One depthwise convolution over 16,896 channels in the head-major layout of the recurrence.
- **Output.** `gated_rmsnorm_gate_first` multiplies by SiLU(z), normalizes each head's 64 values and applies that head's weights. The product
  stays FP32 until the output is rounded.

### 9.4 Static wide residual

One kernel writes an update into the three streams and computes one or two normed reads. The write forms
`BF16(FP32(BF16(γ X) + scale · U))`, as the native definition does. Rounding once, straight to BF16, differs where the FP32 sum falls on
a midpoint. The sum of the routed and shared branches is rounded to BF16 first, and the read rounds its weighted sum to BF16 before the
norm. The coefficients are folded at load.

### 9.5 Per-token sparse indexer

- **Keys.** Each token's key is 128 E4M3 codes and one power-of-two scale, 132 bytes a token and layer. The query is rounded the same
  way.
- **Score.** Each head's complete dot product is reduced before its ReLU and multiplied by its signed weight, and the four heads are
  summed after that.
- **Selection.** The visible keys are cut into shards of 8,192. Each shard keeps its best 2,048 by score, then lower id, and the winners
  are merged. A key its shard drops already has 2,048 better ones, so the result is the exact top 2,048. Wide prompts score several
  queries in one launch. With at most 2,048 visible keys no scoring is needed.
- **Calls of up to 16 columns** score 512 keys a block into device memory first and select the shards from there. One block a shard left most
  of the GPU idle, and each pair of keys waited for its own loads. Every warp now has eight pairs on their way. The scores, and so the
  keys, are the same (section 16.8). These calls merge up to five lists at a time using warp scans.
  Wider calls merge four with a raking scan. Each query writes its ids at the first level that covers
  its visible history, even in a graph captured for a longer context.

### 9.6 Sparse MQA attention

One tile holds the 16 query heads and 64 positions on tensor cores. The keys of a column are cut into 32 fixed splits at every width,
so its bits depend neither on the call nor on its place in it. BF16 and INT8 rows have kernels of their own. INT8 codes widen to BF16
exactly, and the rotated query enters as two BF16 terms so that the rotation's rounding is not lost. The other formats use the shared
loaders.

### 9.7 Router and latent projections

The router's logits are FP32. Selection uses σ(l) plus the bias and the weights use σ(l) alone, summed in a fixed order. The ten experts'
outputs are combined in FP32 and rounded to BF16, normed, and projected back to 3,072.

Calls of up to 8 columns take one kernel from the block's input to its experts (`latent_front`): both projections, the selection, the
dispatch, the plan of the CPU's jobs and the encoding of the experts' input. As kernels of their own these took 34 to 50 µs of every
expert layer, and nothing else of the routed branch can start before them. The bits are those of the separate kernels, which adapters, wider calls
and records on the SSD keep.

### 9.8 MXFP4 routed experts

**The exact 16-bit operation** (`src/ops/mxfp4/mxfp4_exact.h`). A column is encoded once as integers with a shared exponent. The sum of a
32-weight block is exact in INT32. A row adds its blocks shifted by their scales, relative to its smallest live one:

- in INT64 while a row's live scales span at most 26 binades;
- in INT128 up to 90 binades.

Only 279 rows of the trunk, all in one expert, need INT128. Deciding it by row costs the others nothing measurable, while INT128 for every row
was 3.0 to 5.2 % slower. The sum is rounded to FP32 and then BF16. The clamped square is a table over the BF16 values.

Every decode and verification call on 16-bit activations and every CPU-computed miss returns these bits, so it does not matter where an
expert is. The CPU kernels use AVX2, AVX-VNNI or AVX-512 VNNI.

**The down matrices lie by hidden unit** (`mxfp4_tall.h`). The clamped square leaves 14 % of a column's 4,096 hidden values nonzero, but 43 %
of the stored groups of four rows hold one. At load the codes one hidden value multiplies are gathered into 64-byte lines, so
the CPU and the narrow GPU kernels read the live lines alone, about a fifth of the matrix for one column. The records keep their size
and the outputs their bits. The SSD tier, `--lossless`, `--reference` and the approximate options read the stored form.

The CPU team serving tall matrices validates all jobs before starting, then handles up to 16 at a time.
The GPU can still hand it up to 512 jobs for one layer. This bounds the scratch for hidden values,
encoded columns, live units and partial sums. At the maximum, those buffers alone take about 20 MiB
instead of 347 MiB on the Windows build, excluding LoRA, weights and the GPU message buffers.
For the down projection, the team reads only the canonical A16 limbs. Each column's encoders pack
its own live units at once. While waiting, x86 workers fetch the scale lines of their own output
rows. The integer sums and the rounding between projections stay the same. A new key in the CPU
rate file causes a fresh calibration on the first load of the tall route.

**Several columns share the work on the weights** (AVX-VNNI and AVX-512 VNNI). In 99.7 % of Nano's
rows the scales span at most two binades. In a row group whose rows all span at most three, a code
times its scale, 2c times 2 to the 0..3, still fits a byte. Such a group's up weights are unpacked
once with the scales in them, for all columns, and its down lines are summed over 32 blocks before
one shift and one 64-bit addition. An input in balanced digits (X = d0 + 256 d1 + 65536 d2, each a
signed byte) leaves out the digits that are zero, a quad of four elements at a time. Other row
groups, one column's up rows, and AVX2 keep the earlier way. The sums are the same integers, so the
bits are too.

**The up matrices stream** at up to 8 columns: one block an SM copies them through a ring of six stages into integer tensor cores, where the
kernel before held 163 registers a thread and an SM ran one short block at a time.

**Prompts.** By default the experts run on BF16 activations with FP32 sums (`mxfp4-bf16-prompt`, the "BF16 kernels" below), except those the CPU
may take (section 11), which keep the exact sums on either side. Since 30 December each activation enters as two MXFP8 terms on the 8-bit tensor
cores (`mxfp4_b16.cu`): four significant bits, then what they left, under one power of two for 32 values. Together they hold a BF16 value whole unless it is
less than 2⁻¹⁴ of its group's largest. The weights enter as stored. `--a8-activations` uses MXFP8
inputs, and `--expert-a4-activations` 4-bit ones in prompts. Both are approximate options. In calls of up to 64 tokens, whose missing
experts the CPU may take, `--a8-activations` rounds the inputs to MXFP8 and then sums exactly, on the GPU as on the CPU: a token's bits
do not depend on where its experts are or on the draft beside it. Longer calls sum in FP32 on the tensor cores.

### 9.9 Dense projections, ReLU², head

- The checkpoint-scaled matrices run as Q8, as MXFP8 with the stored scales (`--reference`, `--a8-activations`) or as BF16. The default
  inputs are BF16.
- The shared and dense feed-forwards apply the clamped square to the FP32 sum.
- The head gives FP32 logits. With `dense8` it is stored by bits (`ops::SplitHead`, `ops/certified_head.h`, which holds
  the proof): a round bounds every logit from the codes' top five bits and computes, from all eight, each token that its
  draws can read. That serves greedy draws, `top_k`, presence penalties, thinking's bans and grammars. A draw from the
  whole vocabulary, a frequency penalty, token constraints and prompts compute every token, with the same bits as the
  head row by row, which `mixed8`, `exact`, `--lossless`, scoring, `--no-head-screens` and an adapter of the head keep.
- Until 2026-12-27 rounds could take their candidates from the head's stored 2-bit screen (`screened-lm-head`). A token
  that the screen ranked too low could not be drawn, so the path was removed; nothing reads the artifact's
  `screen/output_head` any more.
- The proposal head has a screen of its own for drafts. At each automatic depth decision the host
  reads draft IDs with the confidence values. A proposed chat end marker stops further drafting on
  that lane. Verification and the ordinary stop policy still decide what is committed. Raw requests
  have no template marker. The same IDs serve the grammar when all stages have been read.
- A round whose requests have a grammar writes its proposals to the host before it verifies them, so the host fills the
  masks while the trunk runs, and the head, which reads them, follows without a pause.

### 9.10 Vision tower

The tower runs in BF16 with the shared packed attention at head size 128 and a rotary table of its own (rows on even frequencies, columns
on odd). With offload on, each layer is copied into one of two device slots while the layer before it runs. Larger images can borrow
scratch from the expert cache. Both placements give equal bits. How far the tower agrees with the publisher's is in section 14.4.

### 9.11 Lossless and reproducible counterparts (every Op)

**Reproducible.** Every kernel has an order of summation that does not depend on the call: fixed attention splits, fixed partitions of the
wide projections, exact expert sums, and lower ids on ties.

**Lossless.** Each operation is computed exactly and rounded where the [definition](lossless-route.md#2d-mistral-5-nano-operations-mistrallarge5forcausallm-draft-2026-12-18)
rounds: GDP with its gates and norm, the index score and selection, attention, the wide residual, LayerNorm, the clamped square and all
projections. The tests compare the output bits with exact arithmetic.

### 9.12 MTP block

- **Input.** The next token's embedding and the previous hidden row, normed and concatenated. A later step reads the draft's own hidden
  row.
- **History.** Committed positions need only keys, values and index keys, so they skip the attention readout, the experts and the head.
- **Execution.** Proposal and verification are captured graphs. The drafter's experts run beside its dense path.
  With one active decode row and automatic draft length, the last thinking token and a one-token forced close can share one generated-token
  replay call. It records both positions in MTP history and samples once at the close with decode settings. Lossless execution,
  dynamic LoRA, step constraints and calls limited to one column keep separate steps.
  On the first lane of an ungated automatic MTP server, a two-column replay ending within the first 2,048 positions
  uses one additional CUDA graph when graphs are enabled. The caller stages the positions at fixed
  addresses and keeps the embedding and draft history outside the graph. Other lanes and longer contexts keep the
  eager replay call. The memory planner reserves the same allowance as for a decode graph.
- **Formats.** Against BF16 projections with MXFP4 experts, the Q8 and Q2 forms emitted 0.6 to 2.9 % fewer tokens a round greedy and 0.4 to
  1.8 % fewer sampled (ten requests, 1 to 7 drafts). They take 0.99 GB in place of 1.87, and all of it stays in VRAM. A trial of other
  formats uses a component rebuild (section 6.2).

## 10. Shapes

| Matrix | Shape | Calls a token |
|---|---|---:|
| GDP parent q, k, v, gate | 18,432 × 3,072 | 32 |
| GDP decay and β | 96 × 3,072 | 32 |
| GDP output | 3,072 × 1,536 | 32 |
| Attention q, k, v | 4,608 × 3,072 | 8 |
| Attention output | 3,072 × 4,096 | 8 |
| Index query; key and head weights | 512 × 3,072; 132 × 3,072 | 8 |
| Router; projection to 768 | 512 × 3,072; 768 × 3,072 | 28 |
| Experts, ten a token | 4,096 × 768 and 768 × 4,096 | 28 |
| Projection to 3,072 | 3,072 × 768 | 28 |
| Shared expert | 4,096 × 3,072 and 3,072 × 4,096 | 28 |
| Dense feed-forward | 12,288 × 3,072 and 3,072 × 12,288 | 4 |
| Head | 262,144 × 3,072 | 1 |

## 11. Decoding and prefill

**Decoding.** The target and verification widths are captured as CUDA graphs at startup. The GPU routes and publishes the missing experts. The host
splits them between CPU and PCIe by measured rates. While a kernel waits for the CPU it warms the L2 cache with the next weights. The
sampled tokens, counts and faults of a round reach the host in one pinned buffer.

On a multi-lane Dense8 server with INT8 KV, a full pinned bank, CPU assistance, 16-bit activations and a prompt chunk
of at least 512, the fixed staging area covers up to eight decode columns, ten routed experts each. Size it for one
column per lane, two with MTP, with the existing minimum of 32 slots. When this takes more than 32 slots, the Program
overlaps copies with the resident experts in calls that fit one pass and warms L2 during CPU waits. Wider verification
calls still take serial passes. At 80 slots this costs 48 × 3,342,336 bytes (153 MiB) of expert cache.

**Prefill.** With a context of at least 4,096 tokens a chunk is 4,096 tokens (128 with `fp8-blocked` KV), and up to 16,384 with INT8 KV. A lone
request's call takes two such chunks where the expert cache can lend its workspace: each layer's experts then cross PCIe once for
32,768 tokens. A call of 1,536 tokens or more copies each layer's likeliest missing experts ahead of its router, 64 to 320 a layer by
width. That changes time only. In calls of up to 14,336 tokens the CPU takes missing experts that few tokens read, one job
for every eight tokens of an expert. Both sides compute those experts exactly, so an expert's placement changes no bit. Up to 1,535 tokens
every expert has the exact sums and the CPU may take those of up to 32 tokens. In wider calls the experts of at most 16 tokens
have them and the others the BF16 kernels (`PromptExperts::Mixed`). From 512 tokens such a call also copies
experts ahead, by a guess (96 a layer, 192 from 4,096 tokens and 288 from 8,192): while a routed layer computes, its input goes
through the next routed layer's router too, and the experts that more than 16 tokens of the guess read cross PCIe at once (`RouteGuess`). The planner counts them as
the link's work, so the CPU's share stays as it was. The guess chooses copies, never what is computed. For Dense8 with INT8 KV,
a pinned tall bank and A16 experts, if the CPU team's measured single-column rate in bytes/s is at least
twice the link rate, the planner charges three times the bulk transfer cost through 512 columns and twice
through 1,024. On a single lane, calls of up to 128 columns use eight times the bulk cost instead.
The higher estimate leaves more of a short prompt's sparse misses with the CPU, where they can run
in parallel. These are scheduling weights. For multiple lanes the column count is the combined call.
Larger calls and decode use their usual measured rates.

**Prefill groups.** The `prefill-groups` path is automatic for multi-lane Dense8 generation with INT8 KV and the default
activation settings, except under a dynamic gate. `--prefill-groups off` keeps the calls separate. Each request needs
more than 128 uncached tokens. One call takes each lane up to its own next snapshot, or all the way to its first
draw. Finishing and nonfinishing units stay separate, as do requests with media or a prompt readout. No wait is
added to collect a batch. A group uses the same workspace loan, staging buffers and copies ahead as a single call.
The mixers, KV maps, draft history and snapshots belong to each lane. The group selects the expert arithmetic of its
individual units, which must agree. Thus four 800-token units still use the exact products of the CPU-shared route
even though one 3,200-token prompt would take the BF16 kernels. Exact groups stop at 4,096 columns and the Program
checks the loan for their own scratch. BF16 groups can fill the available prompt chunk. Mixed sums (§9.8) go by how many of a
call's tokens an expert takes, so a call that has them holds one request's: sharing a call changes no bit. With more than four lanes prompts of
1,536 tokens or more keep the BF16 sums for every expert and go on sharing calls, which serves many of them at once sooner.

**Two shared boundaries in one prompt.** On a two-lane server with INT8 KV and a pinned expert bank,
`prefill-groups` also lets a text prompt cover two successive shared boundaries in one call while the
other lane is idle. Each section must contain at least 1,536 tokens. Both take the BF16 sums for every
expert, in one call or, beside an active lane, in two.
Both must fit together in the current chunk and stop before sampling. A request that arrives during
the call can wait until the second boundary. No new device storage is reserved.

Each GDP layer reads the request's state, writes the first section's result to the idle slot and reads
that result for the second section, which writes back to the request. The Program orders reuse of
the idle slot behind any outstanding snapshot copy. With MTP, it also saves the first section's last
hidden vector there before the second section advances draft history. Both sections use the original
lane's attention pages. After the call, the two captures read different state images and publish
the same prefix positions as separate calls. Remapping a duplicate block always updates the owner's
page table.

**A prompt's last token.** The next turn resumes at a prompt's last token but one, so that token used to run in a call of its own
behind the snapshot. It now runs in the same call (`Program::tail_tap`): each layer's mixer takes it as a second segment, whose state
goes to a buffer of one lane (`tail_state`), so the lane still holds the snapshot's state when it is copied out. The reply's first
token keeps its arithmetic: only calls whose experts are computed as that token's own call would compute them take it in. By default
these are the calls of up to 1,535 tokens, with `mxfp4-bf16-short-prompt` its wider calls too. Not with images, a dynamic
gate, several snapshots ahead, `--expert-a4-activations` or a KV format with an exact window or failure flags. A group ends at its members' snapshots as before.

**Short text conversations.** On a single lane with free-cache resume, a user question may be
followed by a shortened reply (visible text or a tool call without reasoning) or by the complete
reply. For a shortened history, the final prompt call can take a snapshot one token before the end
when it has 17 to 64 tokens left, a spare tap and no other snapshot planned. This works even after
an earlier call saved a system or tools boundary. The in-call and MTP page checks above still apply.
For a complete history, keep a reply endpoint after 16 new tokens instead of waiting for a full page.
When the history is unknown, including the first question and questions with tools, both positions
are eligible. This can cost extra copies and state images and change fast-route outputs. Reuse still
requires matching tokens. These rules skip tool results, media, continued messages and raw prompts.

## 12. Speculation

- **MTP.** `--spec auto` drafts on one to four lanes with INT8 KV and the bundled drafter. One request gets two drafts a round and a third if
  the first two look good. It verifies the leading drafts that promise the most tokens for the measured time. Rounds of two to four
  requests verify one draft each, or none where the requests' acceptance and the measured times speak against it. Larger ones run plain.
- **Copies.** In rounds of one request, up to seven tokens copied from the request's own text.
- **Copies.** A round of one request verifies up to 15 tokens copied from its history (`--ngram-draft-tokens`), a round of two each
  row's own copy, to 2, 4 or 7 tokens: six graphs, two for each depth. `CopyPolicy` compares the tokens a millisecond of all rows
  with those of the ordinary round, from times of rounds of the same number of requests.
- **Trees.** `--ngram-tree-nodes` and `--draft-tree-nodes` verify up to three paths, each as a row over the same lane. Both are options. With a KV format that has an exact window (`k4v2`, `nvfp4`, `k8v4`), the paths read the lane's window and keep the exact rows of their own columns apart; the accepted path's go to the window (`commit_path`). `bf16p` takes no trees.
- **Output.** A draft is kept only if it equals the target's own draw, whose noise depends on the seed and the position. So the tokens are
  plain decoding's, greedy or sampled. `--fast-path sampled-mtp-drafts` uses rejection sampling instead, which keeps the distribution but
  not the tokens of a seed.

## 13. KV formats, capacity and context

| `--kv-dtype` | Trunk bytes a token | With the drafter | 262,144 tokens | 1,048,576 tokens |
|---|---:|---:|---:|---:|
| `bf16` | 9,248 | 10,404 | 2.54 GiB | 10.16 GiB |
| `bf16p` | 7,328 | 8,484 | 2.07 | 8.29 |
| `int8` | 5,280 | 6,436 | 1.57 | 6.29 |
| `fp8` | 5,184 | 6,340 | 1.55 | 6.19 |
| `fp8-blocked` | 5,280 | 6,436 | 1.57 | 6.29 |
| `nvfp4` | 3,360 | 4,516 | 1.10 | 4.41 |
| `k8v4` | 4,272 | 5,428 | 1.33 | 5.30 |
| `k4v2` | 2,624 | 3,780 | 0.92 | 3.69 |

The figures are calculated. They include the index keys and leave out page rounding. The drafter's rows are always 16-bit.

- **`fp8-blocked`** is the checkpoint's own cache row: unrotated E4M3 keys and values with one power-of-two scale per 128. It is the default of
  `--reference`. The ordinary `fp8` has one scale per 256 values and rotates the keys.
- **One commit for all state.** A lane's recurrence, convolution history, KV and index keys advance together at an accepted token. The
  drafter's rows may trail the trunk, since a row needs the next token.
- **Prefix cache.** Device, host and SSD tiers hold the recurrent state and the pages. An entry is keyed by what writes state, such as the
  artifact, weight set, activations, adapters, KV format and fast paths. A saved cache with another key is not used.

## 14. Numerics and quality

### 14.1 Precision boundaries

| Value | Precision |
|---|---|
| Residual streams, activations between operations | BF16 |
| Router logits and sigmoid; GDP gates and state; index scores | FP32 |
| Head logits | FP32 (`--logits-dtype bf16` rounds them) |
| Index queries and keys | E4M3 with a power-of-two scale |

### 14.2 Op qualification

Kernels are tested against their oracles at the widths where they change tiles. Packed inputs are decoded independently from their
stored scales, and codecs are compared bit for bit. Where two routes promise equal bits, the tests require them: split and whole
prompts, plain and drafted tokens, solo and shared rounds, GPU and CPU experts, and resumed and uninterrupted requests.

### 14.3 Routes

- **Default.** 16-bit activations, the chosen weight set and the registered fast paths.
- **`--reproducible`.** The same without the fast paths. A request's output does not depend on other requests.
- **`--lossless`.** The stored weights, 16-bit activations, the FP8 indexer and BF16 KV, every operation correctly rounded. Text only,
  without drafts.
- **`--reference`.** Lossless arithmetic plus the checkpoint's declared 8-bit steps, each applied exactly: the weight codes of `mixed8`, MXFP8
  inputs of the scaled matrices, `fp8-blocked` KV, and MXFP8 expert inputs (`--reference-experts bf16` keeps those in 16 bits).

### 14.4 Model-level quality

**Against the exact model** (`--lossless`), 28,626 positions of eight texts:

| Weights | Mean KL | Without the chat text | Top choice differs | Change in loss, nats a token |
|---|---:|---:|---:|---:|
| `dense8` | 0.0354 | 0.00233 | 3.48 % | +0.0016 |
| `mixed8` | 0.0313 | 0.00206 | 3.03 % | −0.0006 |
| `exact` | 0.0296 | 0.00186 | 2.91 % | +0.0023 |

Most of the mean KL comes from one chat text, in every set. The [user guide](../mistral5-nano.md#quality) has a comparison with another
engine on 512 positions, where that engine's mean KL was the lower one.

**Against the publisher's implementation.** R1 is that implementation run on two blocks of the model with the full vocabulary
([how to run it](../../tools/mistral5/reference/README.md)). Its rows:

| Row | Dense weights | Expert inputs | KV | Infernix route |
|---|---|---|---|---|
| R1-S8 | MXFP8 | BF16 | FP8 | `--reference --weights mixed8 --reference-experts bf16 --kv-dtype fp8-blocked` |
| R1-SB | MXFP8 | BF16 | BF16 | the same with `--kv-dtype bf16` |
| R1-E8 | BF16 | BF16 | FP8 | `--reference --weights exact --reference-experts bf16 --kv-dtype fp8-blocked` |
| R1-EB | BF16 | BF16 | BF16 | `--lossless` |
| R1-BW | MXFP8 | MXFP8 | any | cannot run on this GPU. That step is checked against an exact oracle |

- On R1-EB all greedy tokens agree (eight generated), with a mean KL near 0.00015. The generated tokens of R1-S8 and R1-SB agree too.
- On R1-E8 the sixth generated token differs. The two candidates are 0.012 apart in the exact logits, and the tokens agree once R1 uses its
  native residual and norm.
- The first differences on R1-EB were traced to R1's fused residual kernel and matrix products. There, Infernix's values equal the exact
  results.
- **Not settled.** Most residual streams still differ by more than R1 differs from itself between prompt and decode. No comparison at full
  depth has been made.
- **Images.** The tower's rows differ from the publisher's by 1.4 to 8.9 % (relative L2) over five image sizes. Single cells of the largest
  differ by more than their own size. The cause is not known, so image input counts as experimental.

## 15. Frontend, tools and APIs

**Tokenizer.** `tekken.json` is read directly. The bytes of a token are authoritative, not its printed form. Pieces merge by the lowest rank,
then the leftmost pair. The golden and a sweep of 345,556 strings equal the publisher's tokenizer. A literal `[INST]` in user text stays
text.

**Chat format.** A native encoder writes the version 15 format: system prompt, tools, model settings, turns, tool results, reasoning and
images. Its goldens cover text, tool, response-format and image conversations. It refuses the messages the publisher's encoder refuses,
with two differences: invalid tool parameter and response schemas are rendered rather than refused, and a tool without parameters gets
`{}`. The frontend first gives a history that the APIs accept and the encoder refuses (an empty reply, a call without a result or an id,
results without their call, a late system message) the nearest form the format has. `--chat-template` renders a Jinja template instead.

**Reasoning.** `minimal` and `low` mean low, `medium` and `high` mean high, `xhigh` and `max` mean max. There is no mode without reasoning,
so `none` is refused. `/v1/decide` opens the answer with an empty `[THINK][/THINK]`, which the model was not trained for.

**Reply parser.** `[THINK]` opens reasoning, `[TOOL_CALLS]name[ARGS]{json}` is a call, and nothing returns to content after a call. Markers count
as tokens, not as text. Infernix departs from the publisher's parser in these cases:

| Case | Publisher | Infernix |
|---|---|---|
| The prompt left `[THINK]` open | starts in content | starts in reasoning |
| Arguments that are not one JSON object | published as raw text | the call is text |
| An empty or undeclared name | published | text, unless the client keeps its own tools and the API takes the name back |
| `name{json}` without `[ARGS]`, or text after the JSON | accepted | only with `--tolerant-tool-calls` |
| A marker inside a name or arguments | its spelling joins the call | the call is text |
| `[TOOL_CALLS]` without callable tools | parsed as a call | text |
| Whitespace | streamed and final replies differ | one rule: trailing whitespace is dropped after reasoning and before a call |
| Call ids | nine characters of its own | the server's ids |

**Constraints.** Grammars, JSON schemas, regular expressions, choices and the tool policies compile over the Tekken vocabulary. Only
token-level rules can write a marker.

**Images.** Cells of 28 × 28 pixels, at most 55 a side. A side above 1,540 pixels scales both, rounded half to even, and the source image is
resized straight to the grid by area averaging in FP32. Transparency is composited over white. The goldens are equal bit for bit.
Three things differ from the publisher's: the decoder applies EXIF orientation, an RGB PNG's transparent colour is honoured, and 16-bit
and CMYK images follow the decoder's conversion. Video is refused.

## 16. Fast paths and trials

### 16.1 Prompt paths

`mxfp4-bf16-prompt`, `bf16-prompt-mma` and `q8-dual-int8` run prompts and scoring by default with INT8 KV and 16-bit activations, never decoding
or verification. The limits were set before the first measurement, as the change from the same build without the paths, against the
8-bit reference. The rows against the exact model were added:

| | Top choice differs (limit +0.15 points) | Clipped KL (+2 %) | KL of seven texts (+3 %) |
|---|---:|---:|---:|
| `mixed8`, against the 8-bit reference | +0.08 | −0.5 % | −0.4 % |
| `mixed8`, against the exact model | +0.12 | −2.6 % | −3.8 % |
| `dense8`, against the exact model | **+0.16** | +1.5 % | −3.3 % |

`dense8` misses the first limit by 0.01 points. The paths are on there all the same, as the set was chosen for its speed. Without
`q8-dual-int8`, `mixed8` misses the first and third limits against the exact model (+0.19 points and +3.5 %).

- **Tensor cores.** The first two paths took the first token after 16,384 tokens from 4.21 to 2.03 s, and after 4,096 from 1.52 to 0.94 s.
  `q8-dual-int8` took another 3 to 4 % off at 16,384 and left 4,096 level. These and the next figures are from builds before section 8's
  and compare only with each other.
- **Copies ahead of the routers** took the first token from 2.05 to 1.68 s at 16,384 tokens and from 0.93 to 0.77 s at 4,096. They push out
  cached experts, so decoding after the prompt was 2 to 5 % slower. The whole request was still 9 to 14 % faster.
- **L2 warming** during CPU waits measured alike with 24 and 48 MiB, and better than without.

### 16.2 Features with a cost

- **Copies** of the request's text made decoding 50 to 88 % faster on two prompts that reprint a file, and between 1.7 % slower and 2.7 %
  faster on five others.
- **Short prompts.** The original grouping trial fit at most 128 tokens in total. Four 30-token prompts waited 103 ms
  for a first token in place of 84, and the total time was level. These short requests still run alone (§11).
- **Free-cache resume** (`free-cache-resume`) keeps decoded state for the next turn. Decode and prompt rows round differently, so an output
  can depend on what the cache holds. It is on by default since 23 December 2026, ahead of its quality gate, as on the Qwen and Inkling
  models. After a reply of up to 400 tokens sent back whole, the next turn's first token takes 32 ms in place of 234 to 240. Four clients
  with requests nobody continues: 256.2 tok/s against 257.4, less than the spread between starts. The idle next-turn prefill stays off
  until it is timed on this model.
- **Trees.** Trees of copies gave no more than copies. MTP trees gave +13 to +14 % on one prompt and −22 % on another.
- **Eight requests** run plain. Mean request time still rose 12.8 % with the drafter loaded, because its memory costs expert frames.
  `--spec auto` therefore loads it for up to four lanes.

### 16.3 Drafting

With `mixed8` on an earlier build, the harmonic mean of five prompts was 200.9 tok/s plain and 344.9 with three MTP drafts. Automatic
lengths gave 10.1 % over one draft a round on seven prompts: +45 % on JSON, +20 % on new code, −1.3 % on an essay. With two requests
the mean time fell by 4.8 % and with four by 1.9 %, while first tokens came 11 to 12 % later.

A replay of 1,715 recorded rounds put the stages used at 333 tok/s, the best of 24 others at 334, and perfect knowledge of every acceptance
at 406. Better confidences could gain more. Other stages cannot.

### 16.4 The last speed pass and the weight sets

What was kept, each on top of the rows above it (`mixed8`, the thinking prompt, from 242 tok/s):

| Change | tok/s | Gain |
|---|---:|---:|
| Proposal screen kernel for one column | 243.8 | +0.8 % |
| Expert loads wait until the next proposal is launched | 243.8 | 0.0 % |
| MTP history as graphs | 245.1 | +0.5 % |
| Results written to pinned memory by one kernel | 246.0 | +0.4 % |
| Sampled draws with min-p take the head screen | 266.5 | +8.3 % |
| The drafter's experts beside its dense path | 269.8 | +1.2 % |

The baseline's two runs differ by 1.0 %, so only the sampled screen stands clear of the spread. Four smaller changes (fused residual
norms, a late settle of the previous round, shared verification staging, a plain stage stream) changed decode by −0.2 to +0.5 % and
were kept without a shown gain. Running every feature on every set, before and after on the thinking and code prompts:

| Weights | Thinking | Code |
|---|---:|---:|
| `dense8` | 247.6 → 303.0 tok/s | 334.6 → 403.1 tok/s |
| `mixed8` | 241.7 → 274.0 | 336.2 → 375.5 |
| `exact` | 174.6 → 218.5 | 173.9 → 304.7 |

The head screen changed none of 32 sampled replies on each set, and greedy tokens were the same over 16 requests of 256 tokens.

### 16.5 CPU expert kernels

The CPU's part of a decode miss was rewritten without changing a bit of its result. It plans each row's exponents and rounds each output with
AVX2, leaves out groups of four activations that are all zero in the down projection, encodes an input column once a round however many
experts read it, and hands out work without barriers. On real inputs 72 to 85 % of the values behind the ReLU² are zero.

Microseconds a round on an i9-13900K with 16 workers (`infernix_mxfp4_team_bench`), 256 different records of random weights read from memory,
the mean of two runs' medians:

| Experts in the round | 1 column, before → after | 3 columns, before → after |
|---:|---:|---:|
| 1 | 94 → 53 | 143 → 73 |
| 2 | 149 → 99 | 206 → 128 |
| 4 | 247 → 189 | 376 → 235 |
| 8 | 458 → 373 | 727 → 455 |
| 16 | 849 → 741 | 1,411 → 893 |

Sixteen real records, part of them in the CPU's caches, took 40 to 58 % less time. With one column and many experts, memory bandwidth is the
limit. The times above are of the CPU kernels alone. In the engine, together with the smaller changes that had
no switch, decode went up 6.9 % on new code, 4.7 % on the summary, 5.4 % after a prompt of 4,096 tokens and 1.8 % on the thinking prompt,
the last within the spread.

### 16.6 The pass of 21 December

One build held each change behind a switch and was timed with and without it, forwards then backwards. The tokens were the same in every
run. What was kept, by itself unless noted:

| Change | Result |
|---|---|
| **Optional snapshots no longer end a prompt call.** They move to a call's own end or go. Boundaries that a later prompt is expected to resume from still end one | First reply to 12,507 served tokens 5.57 → 2.87 s, and to a second conversation on the same system prompt 1.57 → 0.97 s. Seven requests reused as many tokens as before |
| **One lane's spare KV holds experts** (section 7) | At `--max-context 262144`, 7,669 frames in place of 7,217: decode +1.6 to +2.1 %, first tokens of short prompts 32 to 34 % sooner, of 24,000 tokens 0.7 % |
| **The dense path's stream has the highest priority**, above the routed experts' beside it | First token 1.2 % sooner after 16,384 tokens, 5 % after 1,418 and 0.4 % later after 4,096. Decode +0.1 to +2.5 % |
| **The prompt recurrence loads four tokens ahead**, on top of the priority | First token 1.3 % sooner after 16,384 tokens, level after 4,096 |
| **Scoring keeps shared state on the GPU**, for the window that already waits, in the first pass | Two windows with a shared beginning 7.79 → 5.57 s, and 9.63 → 6.48 s with `--reproducible`. 27 MiB. Waiting callers are served in order |

All of them together against the build before (`fc87f5363`), the mean of two runs' medians of three requests:

| Case | Decode, before → after | First token | Whole request |
|---|---:|---:|---:|
| Explanation with thinking | 292.1 → 306.4 tok/s (+4.9 %) | 38 ms, level | −5.2 % |
| New code | 387.1 → 406.4 tok/s (+5.0 %) | 67 ms, level | −4.4 % |
| Summary, 1,418 tokens | 352.4 → 377.0 tok/s (+7.0 %) | 756 → 718 ms (−5.0 %) | −6.0 % |
| Prompt of 4,096 tokens | 280.8 → 291.6 tok/s (+3.8 %) | **931 → 966 ms (+3.8 %)** | **+1.5 %** |
| Prompt of 16,384 tokens | 382.6 → 413.4 tok/s (+8.1 %) | 1,516 → 1,481 ms (−2.3 %) | −3.4 % |
| Thinking, 262,144 tokens reserved | 289.9 → 304.7 tok/s (+5.1 %) | 58 → 38 ms (−34.7 %) | −7.1 % |
| Prompt of 24,000 tokens, 262,144 reserved | 226.3 → 231.2 tok/s (+2.2 %) | 2,420 → 2,355 ms (−2.7 %) | −2.5 % |
| Served: first reply to 12,507 tokens | 172 → 196 tok/s (+14.2 %) | 5,513 → 2,881 ms (−47.7 %) | |
| Served: four further turns | +4.2 to +6.7 % | −3.2 to +0.7 % | |
| Served: a second conversation, same system prompt | +3.1 % | 1,566 → 955 ms (−39.0 %) | |
| Served: returning an edited file, three requests | +2.6 to +7.1 % | −6.8 to −1.1 % | |

Only the prompt of 16,384 tokens alternated with the build before. The other runs followed that build's by about 20 minutes on the same quiet
machine.

**The cost** is the first token after about 4,096 tokens: 4.1 % later on the first request, 3.9 % on the second and 1.0 % on the third. The
faster CPU answers more of the misses while the cache fills, so fewer experts are copied and the next prompt misses 1 to 3 % more. That
explains about half of it. The stream priority adds 0.4 %, and the rest is not attributed.

### 16.7 The pass of 22 December

Timed against the build of 21 December (`3be1523a7`): `dense8`, INT8 KV, one lane, 512-token replies, two pairs of fresh servers in both
orders. Greedy texts changed where a prompt's bits did, which the chunked recurrence and the shared prompt calls bring.

| Case | Before → after |
|---|---:|
| Conversation, greedy; sampled | 291 → 370 tok/s (+27 %); 291 → 334 (+15 %) |
| JSON, greedy; sampled | 350 → 457 (+30 %); 349 → 429 (+23 %) |
| Essay, greedy; sampled | 299 → 387 (+30 %); 293 → 319 (+9 %) |
| First token after 20 to 100 tokens | 142 to 347 → 63 to 206 ms |
| after 200 and 400 tokens | 271 to 423 → 206 to 280 ms |
| after 1,400 and 4,000 tokens | 476 → 419 ms; 646 → 592 |
| after 16,000 and 48,000 tokens | 1.58 → 1.36 s; 5.09 → 4.40 s |
| after 4,000 tokens with `nvfp4` KV | 3.7 to 5.9 → 1.2 to 1.3 s |
| Four lanes: a lone prompt of 16,000 tokens; four at once, all answered | 3.08 → 1.50 s; 10.56 → 5.50 s |
| Three replies beside a prompt of 16,000 tokens, all done | 6.57 → 4.69 s |
| `/v1/decide`, four questions on 1,000 and on 6,000 tokens | 0.9 to 1.5 → 0.7 to 1.0 s; 1.4 to 1.5 → 1.0 |

Worse: while four prompts of 16,000 tokens are read, the first to finish decodes at 3.7 tok/s, not 4.5, and the last at 196, not 267.

What did it:

- **Decoding.** The kernels of sections 9.7 and 9.8, and dense kernels that fetch their weights before the kernel in front has ended, with
  16 to 32 KB on their way an SM. Background copies follow the tokens a round took, up to four a layer, not one.
- **Short prompts.** The CPU's share of their misses (200 and 400 tokens wait 14 to 54 % longer without it; not with `--a8-activations`), and two staging buffers from 129 tokens on (18 to 29 % longer without them).
- **Long prompts.** The chunked recurrence (16,000 and 48,000 tokens wait 11 % longer without it), no promotions between a prompt's wide calls (without that rule 4,000 tokens wait 6.8 % longer, 16,000 2.8 and 48,000 0.6).
- **Several lanes.** Calls of 16,384 tokens there too. A decoding lane waits once for 16,384 tokens, not four times for 4,096, whose calls would
  each bring most of the experts over PCIe again.
- **Shared beginnings.** A request whose prompt starts like one that is being read waits for that one's snapshot (four requests over the same 6,000 tokens are done after 1.37 s, not 3.09; over 2,000 and 20,000 tokens level).
- **Copies.** File listings are sources without their line numbers, and a copy goes on after a change (four edits of source files between 1.8 % slower and 8.7 % faster, one pair).

**The gate of the prompt arithmetic**, against the exact model as in section 16.1, the change from the build of 21 December. Each cell has the
top choices that differ (limit +0.15 points), clipped KL (+2 %) and the KL without the chats (+3 %):

| | The eight texts of section 16.1 | Eight others, one more of each kind | All sixteen |
|---|---:|---:|---:|
| `dense8` | −0.19, −0.8 %, −0.2 % | −0.01, +0.6 %, +2.4 % | −0.10, −0.2 %, +0.9 % |
| `mixed8` | −0.08, **+2.6 %**, **+4.9 %** | +0.08, +1.3 %, −6.4 % | ±0.00, +1.9 %, +0.2 % |
| `exact` | ±0.00, −1.1 %, +0.5 % | +0.07, +0.7 %, +2.3 % | +0.04, −0.2 %, +1.2 % |

`mixed8` misses two limits on the first eight texts. The second eight were added for that reason, for every set. It keeps the limits on them and on
all sixteen, but its clipped KL is probably a little worse (95 % interval +0.3 to +3.6 %).

### 16.8 Replies behind long prompts (26 December)

Until then every decode figure had been measured with short prompts. Behind more than 2,048 tokens a round took 2 ms longer, because the sparse
attention then scores every key (section 9.5): 1.65 of the 2.1 ms a node trace showed were `score_shards`, in the eight sparse blocks and
the draft block. Milliseconds a round by prompt length, one lane, replies of 400 tokens, release
windows-2026.12.25 (two replies a cell) and this change with the screen below (four):

| Prompt tokens | 314 | 1,508 | 2,603 | 6,321 | 20,093 | 62,296 |
|---|---:|---:|---:|---:|---:|---:|
| Before | 5.6 | 5.3 | 6.4 | 7.3 | 7.7 | 7.7 |
| After | 5.0 | 4.9 | 5.2 | 5.2 | 5.1 | 5.3 |

The selection alone, four columns in a graph for 160,000 tokens, cold L2: 79 → 19 µs behind 2,560 tokens, 236 → 33 behind 20,000 and 246 → 68
behind 160,000, with the same ids in all 15 cases.

With the head's screen on two lanes, under tool constraints and with top-k: agent conversations of 19,000 to 67,000 tokens, two lanes, `dense8`,
36 replies of up to 250 tokens (four kinds of sampling with tool constraints, two of them also without), main before the change and after it in both orders.
That screen of the head was removed on 27 December (section 16.9):

| | Before | The selection | And the screen |
|---|---:|---:|---:|
| One request decoding | 8.01 ms a round, 270 tok/s | 5.98, 359 | 5.62, 381 |
| Two requests decoding | 8.24 ms a round | 6.41 | 6.07 |

Every reply had the same tokens in all three builds and both passes. A round was 27.6 to 31.4 % faster by reply. The screen takes 67 of 7,672
expert frames with two lanes. First tokens of fresh prompts of 9,000 to 67,000 tokens were between 1.6 % sooner and 0.6 % later (one pass).

### 16.9 The exact head (28 December)

The 2-bit screen of the output head could keep a token out of a reply, so it went on 27 December (section 9.9), and a round took 5.5 % longer
with the whole head. The head by bits won half of that back, with the grammar masks filled beside the trunk and one upload less a round.
Six agent prompts, INT8 KV, 160,000 tokens of context, two lanes, replies of 1,200 (one request) and 700 tokens (two at once), top-k 20 at
temperature 1, two starts of each build in mirrored order on a quiet PC, RTX 5090:

| | With the 2-bit screen (`80c5188cb`) | Whole head (`23fcd8fb2`) | By bits |
|---|---:|---:|---:|
| One request, a round | 5.69 ms | 6.01 | 5.85 |
| One request, a reply | 364 tok/s | 345 | 355 |
| Two at once, a round | 5.94 ms | 6.27 | 6.10 |
| Two at once, a reply | 266 tok/s | 252 | 259 |

- All 18 replies had the same tokens in the six starts, and starts of one build differed by 0.3 % at most. 62 further replies with every kind of
  draw, tools and required calls, one and two at once, were the whole head's token for token.
- **The operator alone**, real head and recorded columns of drafted rounds, 1, 4, 8 and 16 columns: 391, 433, 498 and 605 µs against 500, 524,
  980 and 1,675 for the whole head row by row. On average 4,544 of the 262,144 rows of a column are computed. The whole head by bits, for the
  other draws, takes 535, 557, 733 and 1,490 µs: 6 to 7 % longer up to four columns and shorter from eight.
- **Why five bits.** Four keep 12,000 rows a column in the median and 49,000 on average, and read as much in the end. A separate 5-bit copy
  would take 555 MB from the expert cache, and the round was no faster with it. Projections onto 64 fixed directions tighten the bound by a sixth
  for 34 MB: not built.
- **What is left** is 0.16 ms a round: the bound reads 580 MB of codes, scales and norms.

### 16.10 Concurrent requests (29 December)

Compared with `9029c8e57` on Windows, RTX 5090, CUDA 13.4, i9-13900K, 16 CPU workers. The server ran
`Mistral-5-Nano-95B-A7B-Infernix-00001-of-00002.infernix`, Dense8, `--kv-dtype int8 --max-context 16384 --host-context-mib 2048`,
one lane per concurrent request, default speculation (automatic MTP through four lanes, plain at eight).
Each fresh server started with the same saved ranking (7,076 experts) and CPU rates. After warm-up each burst
submitted different Python tutorial requests, with 0, 10, 48 or 100 records of pump readings. Each reply ran
192 tokens with low reasoning. Two passes were greedy and the third used temperature 1, top-p 1 and min-p 0.005
with fixed seeds. No prompt tokens were reused. A separate one-lane case used 560 records.

Each cell is the arithmetic mean of the burst measurements, before → after. TTFT is the server's time to the
first token including queueing. Effective prefill is the burst's uncached tokens divided by its last TTFT,
including intervening decode work. Aggregate decode divides the token intervals by the time in decode rounds,
counting each shared round once. Elapsed is client wall time until all responses returned. The gap is the
longest pause in a reply in each burst. The last column averages the server's per-request prefill rates.
Each request is charged the whole shared call, so that number can fall while more prompts finish per second.

Across the 72 paired bursts with two to eight requests, every burst finished sooner (1.8 to 48.1%) and
aggregate decode rose in every pair (5.5 to 39.2%). Mean TTFT fell in 69, rising at worst 1.5%, and effective
prefill improved in 69, falling at worst 3.7%. Giving every burst equal weight, mean TTFT fell 24.5% and
elapsed time fell 27.8%. The earliest reply took 17.5% longer on average, at worst 356 → 763 ms.
The longest gap increased 10.6% on average, at worst 319 → 689 ms by relative change. Per-request prefill
fell 26.9% on average (worst −58.6%). Use `--prefill-groups off` when a shorter interruption matters more.
Aggregate decode includes the effects of grouping on cache contents and how many lanes decode together.

With one lane neither optimization applies. Over 26 pairs including the long control, TTFT rose 0.55%,
effective prefill and decode each fell 0.43%, and elapsed time rose 0.44%. The largest losses were +9.6% TTFT,
−8.7% prefill, −3.5% decode and +3.5% elapsed. The cause of these small average losses is unresolved.
All 362 response messages in the 98 paired bursts matched their controls, including reasoning. This compares
the two Infernix builds. It does not establish parity with the publisher's full model (§14.4).

Each pair ran in both orders. Six paired bursts contribute to each row, two to the 10,144-token control.
The second pair at one and two lanes used the final check for a group without enough resident exact workspace.
The measured calls used the same workspace policy throughout.

| Lanes | Tokens each | Mean TTFT ms | Last TTFT ms | Effective prefill tok/s | Aggregate decode tok/s | Elapsed s | First TTFT ms | Gap ms | Per-request prefill tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 65 | 129 → 134 | 129 → 134 | 503 → 487 | 412 → 409 | 0.61 → 0.62 | 129 → 134 | 9 → 9 | 504 → 488 |
| 1 | 244 | 217 → 219 | 217 → 219 | 1123 → 1113 | 411 → 407 | 0.71 → 0.71 | 217 → 219 | 8 → 8 | 1125 → 1114 |
| 1 | 928 | 344 → 345 | 344 → 345 | 2699 → 2690 | 412 → 412 | 0.83 → 0.83 | 344 → 345 | 7 → 8 | 2701 → 2693 |
| 1 | 1864 | 568 → 567 | 568 → 567 | 3285 → 3289 | 395 → 394 | 1.07 → 1.08 | 568 → 567 | 7 → 7 | 3287 → 3292 |
| 1 | 10144 | 1021 → 1027 | 1021 → 1027 | 9931 → 9880 | 361 → 361 | 1.57 → 1.58 | 1021 → 1027 | 8 → 8 | 9940 → 9889 |
| 2 | 64 | 176 → 170 | 246 → 229 | 524 → 563 | 546 → 590 | 0.95 → 0.89 | 107 → 110 | 128 → 114 | 621 → 643 |
| 2 | 243 | 345 → 312 | 462 → 365 | 1054 → 1391 | 536 → 597 | 1.16 → 1.02 | 229 → 259 | 218 → 111 | 1190 → 1020 |
| 2 | 927 | 531 → 498 | 707 → 586 | 2623 → 3292 | 542 → 596 | 1.40 → 1.24 | 354 → 411 | 342 → 174 | 2807 → 2399 |
| 2 | 1863 | 901 → 742 | 1193 → 841 | 3124 → 4797 | 546 → 598 | 1.90 → 1.50 | 609 → 643 | 569 → 198 | 3176 → 2935 |
| 4 | 65 | 320 → 308 | 516 → 485 | 511 → 544 | 714 → 786 | 1.53 → 1.39 | 128 → 111 | 141 → 133 | 666 → 748 |
| 4 | 244 | 571 → 472 | 907 → 554 | 1077 → 1789 | 688 → 843 | 1.92 → 1.46 | 228 → 274 | 221 → 264 | 1291 → 837 |
| 4 | 928 | 879 → 780 | 1400 → 937 | 2652 → 3993 | 695 → 881 | 2.39 → 1.83 | 351 → 470 | 342 → 453 | 2971 → 1751 |
| 4 | 1864 | 1486 → 938 | 2340 → 1268 | 3186 → 6130 | 745 → 849 | 3.36 → 2.19 | 620 → 719 | 566 → 533 | 3263 → 2689 |
| 8 | 66 | 470 → 427 | 800 → 726 | 663 → 734 | 926 → 1061 | 2.37 → 2.10 | 107 → 103 | 109 → 99 | 825 → 931 |
| 8 | 245 | 964 → 613 | 1690 → 697 | 1159 → 2824 | 826 → 1117 | 3.26 → 2.08 | 221 → 254 | 209 → 412 | 1450 → 648 |
| 8 | 929 | 1495 → 1322 | 2649 → 1641 | 2805 → 4530 | 828 → 1126 | 4.21 → 3.01 | 339 → 521 | 325 → 687 | 3228 → 1619 |
| 8 | 1865 | 2339 → 1331 | 4072 → 1588 | 3664 → 9399 | 930 → 1097 | 5.66 → 3.01 | 570 → 666 | 506 → 888 | 3769 → 2254 |

The original narrow grouping trial (§16.2) and a four-lane trial with 65-token prompts (elapsed +10.2% in one
run) motivated the short-request cutoff. A first version also left 930-token prompts separate because the combined
width selected different arithmetic. Keeping each unit's original arithmetic lets them share a call.

Separate decode trials on an eight-lane server, 512-token replies, one greedy and one sampled burst per width,
included repeated prefixes. Increasing staging alone changed aggregate decode by −1.5 to +0.4% with one or two
requests, +1.5 to +7.2% with four to eight. Adding the copy overlap and L2 warming gave +2.9 to +11.6% over
the original across one, two, four, six and eight requests. These trials do not separate the last two effects.
Extending the exact head screen to min-p 0.005 at temperature 1 gave only +0.5 to +1.9% on the sampled cases
with greedy controls ranging from −0.1 to +1.2%. The min-p change was dropped.

The real-model check `infernix_mistral5_groups_real_test` compares all 262,144 FP32 logits of three draws
bit for bit with solo calls. It covers MTP and plain decoding, both sides of the expert threshold, and prefix
restores. A comparison of a cached prompt with an uncached control initially differed because just one of them
stopped at a snapshot. The test uses the same snapshot policy on both sides with fresh caches.

### 16.11 Two shared boundaries in the agentic replay (29 December)

Compared with `c62fcccff` on the Windows RTX 5090 system of §16.10, CUDA 13.4. Used the
[agentic replay](../../bench/agentic_ab/README.md), scale 1, corpus `a0c806c5`, temperature 1,
top-p 0.95 and top-k 20. Dense8 Nano, INT8 KV, two lanes, 160,000 context, `--spec auto`,
23,808 MiB host cache. Each fresh server started with the same saved 7,207 experts and CPU rates.
Both builds had 7,646 frames and 32 decode graphs. The build stamp predates both runs.

**Matched cold prompts.** For each seed, divide the combined uncached tokens of A and B by their
combined client TTFT. Average the three rates equally. Seed 42 comes from the full run. For 43 and
44 replayed only the opening three requests, treatment first on 43 and control first on 44.

| Seed | Cold tok/s, control → shared | A TTFT (s) | B TTFT (s) | C TTFT (s), 9,751 cached |
|---|---:|---:|---:|---:|
| 42 | 8,629 → 9,686 | 7.656 → 6.860 | 5.797 → 5.125 | 1.094 → 1.093 |
| 43 | 8,596 → 9,644 | 7.719 → 6.938 | 5.797 → 5.109 | 1.141 → 1.109 |
| 44 | 8,740 → 9,803 | 7.813 → 7.062 | 5.891 → 5.156 | 1.078 → 1.109 |

Cold prefill averaged **8,655 → 9,711 tok/s (+12.2%)**. Mean cold TTFT fell from 6.779 to 6.042 s.
Each A prompt took six prefill units instead of seven, each B five instead of six. Every opening
reply matched token for token. C took two units each time. It did not benefit consistently.

**Full replay, seed 42.** One run each, control first. The same 130 turns finished without client
failures. All 61,496 generated token IDs, prompt lengths, prefix hit lengths, tool counts and finish
reasons matched. No reply crossed the comparison's 4,000-token exclusion threshold.

| Metric | Control | Shared boundaries |
|---|---:|---:|
| Wall time (s) | 320.29 | 318.93 |
| Mean / median / p90 client TTFT (s) | 1.1875 / 0.8050 / 2.3502 | 1.1821 / 0.8125 / 2.3693 |
| Continuing mean TTFT (s) | 1.0036 | 1.0089 |
| Sum of request prefill / queue times (s) | 82.92 / 62.67 | 81.67 / 63.22 |
| Decode tok/s, alone / per overlapping reply / all writing time | 382.89 / 242.83 / 339.95 | 384.96 / 242.24 / 339.77 |
| Longest output pause (s) | 1.739 | 1.742 |
| Cache hit rate | 90.95% | 90.95% |

Only two prompts used one fewer prefill unit. Across all requests TTFT fell on 44, tied on 15 and rose
on 71. The largest gain was 796 ms on A's initial request. The largest loss was 250 ms on explore-1's
last turn, including 229 ms more queue time. Server prefill rose on 106 requests, at worst by 203 ms
on C#7. The small overall wall-time and decode changes have no repeatability estimate.

The real-model group test also compares the original prompt and two branches with grouping off and on.
The branches restored 2,243 and 4,515 tokens. All 262,144 logits at each of three forced draws matched
bit for bit on every request, with and without MTP.

**Rejected alternatives.** Adaptive drafting up to three positions on both lanes took 320.75 s on
the same full seed, p90 TTFT 2.441 s, cold prefill 8,599 tok/s and aggregate decode 340.36 tok/s.
It used 45 more frames' worth of memory and four more graphs. Pairing adjacent 16K chunks around the
existing snapshots reduced the first cold prompt by one call but raised its prefill time from 7.60
to 7.71 s. The second stayed near 5.78 s. Both trials reproduced their control tokens.

### 16.12 CPU expert processing (29 December)

Compared with `7040a796e` on the same i9-13900K and RTX 5090, Windows, MSVC 14.52, CUDA 13.4.
The seed 42 control is the shared-boundary run of §16.11. Used the same server options, replay and
initial expert ranking. The new team measured 28,761 experts/s and 71,451 columns/s at startup
against saved rates of 29,458 and 71,843. Both selected 38/256 link share and 7,646 expert frames.

| Full agentic replay, seed 42 | Control | CPU changes |
|---|---:|---:|
| Wall time (s) | 318.93 | 318.14 |
| Mean / median / p90 TTFT (s) | 1.1821 / 0.8125 / 2.3693 | 1.1735 / 0.8205 / 2.4267 |
| Mean continuing TTFT (s) | 1.0089 | 0.9993 |
| Sum of prefill / queue times (s) | 81.67 / 63.22 | 81.35 / 62.57 |
| Matched cold prompt tok/s | 9,686 | 9,712 |
| Decode tok/s, alone / per overlapping reply / all writing time | 384.96 / 242.24 / 339.77 | 383.99 / 242.64 / 339.21 |
| Longest output pause (s) | 1.742 | 1.742 |

TTFT fell on 69 requests, tied on 17 and rose on 44. The largest swings, −1.156 s on explore-2#1
and +0.703 s on B#12, included queue changes of −1.117 s and +0.696 s respectively. Server prefill
fell on 90 requests and rose on 40, at worst by 252 ms. All 130 turns finished. All 61,496 output
tokens, prompt lengths, reused token counts, tool counts and finish reasons matched. One run per
build gives no evidence of a reliable workload-wide speed change.

The CPU test compares mixed-width rounds of 35 jobs with exact products of the original matrices,
including a short final tile. A malformed last job must fail before any output is written. The existing
checks exercise 1, 3 and 16 workers, MXFP8 input rounding, wide rows and the FP64 criteria.

**CPU throughput.** `infernix_mxfp4_team_bench --tall 1 --records 128 --columns 1,2,3,8 --jobs 1,2,4,8,16 --ms 210 --trials 5`,
16 workers, 428 MB of synthetic records. Control, change, change, control. Changes below compare the
means of the two processes' median rates at each shape. All output hashes matched.

| Columns per expert | 1 expert | 2 | 4 | 8 | 16 |
|---:|---:|---:|---:|---:|---:|
| 1 | +7.6% | +23.5% | +17.4% | +19.8% | −1.2% |
| 2 | +1.1% | +0.8% | +0.6% | −1.7% | −2.2% |
| 3 | +5.7% | +3.3% | −0.3% | +1.2% | +2.1% |
| 8 | +2.5% | −0.6% | +0.03% | +1.0% | +1.1% |

One expert of one column went from 27,884 and 28,141 experts/s to 29,836 and 30,448.
At two, four and eight experts of one column, the two control runs differed by 41–52%.
Against the faster control alone, the changes were +2.4%, +0.4% and +0.7%. The large gains
in those cells are unreliable. The team's scratch reduction in §9 applies to the service's
512-job limit. The benchmark itself holds at most 16 jobs.

**Concurrent requests.** One server start per build with the same saved ranking, eight lanes, INT8 KV,
160,000 context and automatic speculation (plain decoding at this lane count). One burst per width
at each of approximately 65, 712 and 1,468 input tokens per request, no cache hits. Sampled 384
output tokens per request at temperature 1, top-p 0.95 and top-k 20. Mean server TTFT across the
three bursts and all generated tokens after the first over their total decode time, counting each
shared round once. All 45 returned messages matched.

| Active requests | Mean TTFT ms | Aggregate decode tok/s | Total wall time s |
|---:|---:|---:|---:|
| 1 | 292 → 284 | 274.54 → 274.77 | 5.20 → 5.17 |
| 2 | 428 → 421 | 469.86 → 469.63 | 6.52 → 6.53 |
| 4 | 727 → 740 | 751.96 → 758.85 | 9.00 → 8.74 |
| 8 | 1,200 → 1,173 | 1,067.17 → 1,068.71 | 13.84 → 13.60 |

Individual bursts ranged from −12.7% to +7.3% in mean TTFT, −2.2% to +2.2% in aggregate decode,
and −9.8% to +10.6% in wall time. Grouping differed. In the two-request bursts the last first token
came 34% earlier at 711 tokens and 42% later at 1,467, changing effective prefill (total fresh
tokens over last TTFT) by +52% and −30%. These differences cannot be attributed to CPU speed alone.

**Trials left out.** On a two-lane server, 12 sampled requests or pairs of 384-token replies
with some prefix hits, pinning each worker to one physical core lost 77% of both solo and paired
throughput. Sharing a physical CPU set among 20 workers changed them by +0.1% and −0.6%.
Forcing a 25% link share lost 2.8% and 8.4%. A 10% share on an intermediate CPU build gave
+0.2% and +0.4% against the original, mean TTFT +9.9%. The measured split stays.
Larger up claims, more down partitions, early reads of activation-dependent lines, a uniform
three-limb up product and a shortcut for rounding small sums gave mixed CPU results.

### 16.13 Sparse selection, router projection and short prefill (29 December)

Control `9bd303fee`, Windows Release, RTX 5090 on PCIe Gen5 x8, CUDA 13.4, Core i9-13900K,
16 CPU workers. The selector benchmark used captured graphs with a 160,000-token bound.
For widths 1, 3, 4 and 8, the arithmetic mean change in median cold time over contexts
2,560 / 12,000 / 24,000 / 50,000 / 68,000 / 100,000 / 160,000 was −6.1%, −4.2%,
−3.7% and −5.6% respectively (45 repeats). The range was −21.1% to +5.6%, with all four
widths slower at 50,000. Narrow graphs use four nodes instead of five at this bound and
1.00 instead of 1.05 MiB of scratch per column. The cap stays at 34 MiB.

At widths 128 and 800, contexts 12,000 / 50,000 / 80,000, the same five-list merge
and warp scans increased cold times by 2.9–14.8%. Keeping four lists and the existing
scan on wide calls gave −1.9% to +0.7% (17 repeats). Selected-id digests agreed in all
34 cases. A warp histogram and larger blocks gave worse or mixed results.

**Router.** For a single BF16 matrix of 512 rows and 3,072 inputs the wide FP32 projection
now uses full row tiles and twelve complete K slices. The last column tile can still be partial.
In a standalone comparison of eight CUDA mappings with the same operands, specializing the
original tile cut time by 12–15% at 256–16,384 columns. At 16,384 it took 1.33 ms against
1.56 ms. A smaller tile took 1.36 ms there but 51 instead of 59 µs at 512. The original
tile keeps one layout across the two kernel variants. The 8 × 8 per-warp tile spilled and
took 2.01 ms at 16,384. In the production Op the specialized call took 1.34 ms. All columns
at 65 and 16,384 matched the narrow mapping bit for bit, with the first and last three also
checked against FP64. The other mapping retains 106 registers, the single matrix uses 104.

**Short calls.** On a two-lane server, 18 uncached prompts with 32-token sampled replies,
three at each of 65, 244, 496, 928, 1,468 and 2,044 tokens. A uniform 1.5×, 2× or 3×
transfer price reduced mean TTFT from 309 ms to 300, 295 and 296 ms. At 3× the 65-token
mean fell 13.1%, the 1,468-token mean fell only 0.8% and the 2,044-token control rose 1.4%.
At 2× and 3× harmonic mean decode fell 1.0% and 0.7%. The size-dependent prices in §11
cost 128 more bytes of mapped host memory per assisted Program.
With all three changes mean TTFT was 299 ms (−12.4%, −9.1%, −9.0%, −5.7%, +0.7%,
+1.4% respectively) and harmonic decode 370.2 against 373.2 tok/s. All 18 messages matched.

**Agentic replay.** Same seed 42 setup as §16.12. The two new runs reused its measured CPU rates,
ranking and frame count. The link probe gave 27.7, 27.7 and 27.2 GB/s. Each run finished 130 turns
without errors. The 61,496 output tokens, prompt and cache counts, tool counts and finish reasons
matched. The hit rate was 90.95%. One run each, so small speed changes have no repeatability estimate.

| Measure | Control | Selection and prices | Including router |
|---|---:|---:|---:|
| Wall time (s) | 318.14 | 317.11 | 317.21 |
| Mean / median / p90 TTFT (s) | 1.1735 / 0.8205 / 2.4267 | 1.1633 / 0.8205 / 2.3988 | 1.1584 / 0.8130 / 2.4132 |
| Continuing TTFT (s) | 0.9993 | 0.9919 | 0.9854 |
| Summed prefill / queue / decode times (s) | 81.35 / 62.57 / 186.87 | 80.31 / 62.22 / 186.09 | 80.11 / 61.87 / 187.04 |
| Matched cold prefill tok/s | 9,712 | 9,687 | 9,649 |
| Decode tok/s, alone / per overlapping reply / all writing time | 383.99 / 242.64 / 339.21 | 388.71 / 244.16 / 343.46 | 385.74 / 243.64 / 341.66 |

With all three changes TTFT fell on 86 turns, tied on 10 and rose on 34. The largest changes,
−734 and +781 ms, included −734 and +777 ms in the queue. Dividing fresh tokens by summed server
prefill time, the 43 turns through 512 tokens went from 1,169 to 1,340 tok/s and the 33 through
1,024 above that from 2,125 to 2,228. The remaining bins (1,025–1,535, 1,536–4,095 and 4,096 up)
lost 0.2%, 1.4% and 0.2%. The router's isolated gain did not translate to a clear replay gain.

**Concurrent requests.** Same eight-lane burst protocol as §16.12. Mean server TTFT at 1, 2, 4 and
8 requests changed from 290 / 410 / 714 / 1,125 to 280 / 410 / 605 / 1,345 ms. Aggregate decode
went from 274.0 / 473.0 / 753.6 / 1,066.2 to 272.5 / 465.0 / 753.9 / 1,060.9 tok/s.
All 45 messages matched. Individual bursts ranged from −34.1% to +40.2% mean TTFT, −30.0% to
+46.1% effective prefill, −2.7% to +0.6% aggregate decode and −7.5% to +11.4% wall time.
Grouping varied, including the eight-way 1,468-token burst with the largest TTFT increase.
That width is outside the new price schedule. These runs do not establish a batched speedup.

**Other trial.** Using rejected draft columns to predict which missing experts to retain
looked promising in an offline replay. Over the first 24 agentic turns it took 56.78 s against
56.95 s with aggregate decode 355.07 against 354.82 tok/s, but median TTFT rose from 0.781
to 0.852 s and p90 from 2.380 to 2.455 s. The control also logged routes. This trial was removed.

### 16.14 The copy engine, the guess and wider copies ahead (night of 29 December)

Control `7fcd14346`, Windows Release, RTX 5090 on PCIe Gen5 x8 with its memory at 15,801 MHz and a power limit of
517.5 W (neither is the README's condition), one lane, seeded replies. 24 fixed requests of 129 to 33,000 uncached
tokens, two server starts an arm in ABBA order. All 24 texts were the same in every start.

Four changes, none of which touches what is computed:

- **Promotions behind the prompt.** A call under 1,536 columns ended by promoting up to ten experts a bank into the
  expert cache, 0.94 GB. The snapshot's tail page, then the prompt's last tokens, waited 34 to 38 ms behind them on the
  one copy engine. The promotions now start once the first token's call is launched.
- **Short rounds stored by the SMs.** A round's routes and landings of up to 1 MiB reach the host from a small kernel
  (`store_pinned_rows`) and wait for no bulk copy.
- **The guess** (`RouteGuess`, §11), for 512 to 1,535 columns. The planner prices a record copied ahead as link work.
  Seen as free, it gave the CPU 57 experts a layer in place of 80, and the call sent more bytes than before.
- **More records copied ahead**: 256 a layer from 7,168 columns and 320 from 12,288, where it was 160 from 4,096 and
  384 from 16,384. A call of 16,383 columns missed the old rule and copied 160.

| Uncached tokens (requests) | Prompt, before | After | Change |
|---|---:|---:|---:|
| 129-256 (2) | 177.5 ms | 161.5 ms | −9.0% |
| 257-512 (4) | 238.3 | 217.4 | −8.8% |
| 513-1,024 (7) | 363.0 | 306.1 | −15.7% |
| 1,025-1,535 (2) | 489.2 | 383.4 | −21.6% |
| 1,536-4,096 (6) | 737.3 | 730.3 | −1.0% |
| 11,700 (1) | 1,199.6 | 1,103.0 | −8.1% |
| 28,000-33,000 (2) | 2,987.1 | 2,645.3 | −11.4% |
| All (24) | 684.4 | 619.9 | −9.4% |

The mean first token went from 703.8 to 636.9 ms (−9.5%), by request between −22% and +1%. Decode took 5.523 ms a
round against 5.457 (+1.2%) at the same 2.16 tokens: the promotions that ran inside the prompt now run beside the first
rounds, about 3 ms a reply after a short prompt and 22 ms after a cold one.

**Records ahead by width** (one start an arm, the same texts), prompt ms:

| Tokens | 64 | 96 | 160 | 256 | 320 | 384 |
|---|---:|---:|---:|---:|---:|---:|
| 3,700 | 869 | 882 | 852 | 900 | | 1,001 |
| 6,400 | 946 | 939 | 907 | 920 | | 1,027 |
| 10,100 | 1,200 | 1,166 | 1,144 | 1,060 | | 1,132 |
| 11,700 | 1,282 | 1,244 | 1,199 | 1,088 | | 1,161 |
| 13,700 | | | | 1,254 | 1,227 | 1,252 |
| 15,700 | | | | 1,336 | 1,238 | 1,266 |

### 16.15 The CPU in long prompt calls (night of 29 December)

A call of 1,536 tokens or more left the CPU idle: its experts ran on the BF16 kernels, whose bits the CPU does not make. One of 6,082 tokens misses
216 experts a layer, many of them read by a few tokens, at 121 µs each on the link. Two changes:

- **Mixed sums.** In calls of 1,536 to 14,336 tokens an expert of at most 16 tokens keeps the exact sums of decoding, whether the GPU or the
  CPU computes it. The others stay on the BF16 kernels. This rounds less than before. A whole chunk of 16,384 tokens took 3 to 5 % longer
  so and keeps the BF16 kernels alone.
  A server of more than four lanes keeps them too (§11, prefill groups).
- **CPU jobs of more than eight tokens.** An expert of 9 to 32 tokens is offered as one job for every eight. The planner prices them as
  it does the others. It helps the shorter calls too, whose bits it does not change.

Control `9cec035bf`, the conditions of section 16.14, 48 fixed requests, two starts an arm in ABBA order. Prompt time, ms:

| Uncached tokens (requests) | Control | Mixed sums | and wider jobs | and `mxfp4-bf16-short-prompt` |
|---|---:|---:|---:|---:|
| 129-256 (3) | 162.4 | 150.9 | 147.2 (−9.4%) | 130.2 (−19.8%) |
| 257-512 (9) | 218.6 | 204.2 | 191.4 (−12.4%) | 159.1 (−27.2%) |
| 513-1,024 (13) | 289.7 | 279.9 | 261.7 (−9.7%) | 233.4 (−19.5%) |
| 1,025-1,535 (6) | 384.1 | 374.7 | 371.6 (−3.3%) | 314.0 (−18.2%) |
| 1,536-4,096 (12) | 741.3 | 421.6 | 380.2 (−48.7%) | 380.8 (−48.6%) |
| 4,097-16,384 (4) | 986.8 | 815.0 | 769.0 (−22.1%) | 770.6 (−21.9%) |
| 28,000 (1) | 2,602.5 | 2,559.6 | 2,541.1 (−2.4%) | 2,534.8 (−2.6%) |
| All (48) | 499.4 | 397.0 | 374.5 (−25.0%) | 352.6 (−29.4%) |

The mean first token went from 516.4 to 392.2 ms (−24.1%), by request between −54% and +5%. The slowest change of a prompt was +8% (one of
1,025 to 1,535 tokens). Decode took 5.377 ms a round against 5.364 (+0.2%). The replies differ from the control's, as the rounding does.

**Quality.** `infernix-perplexity`, windows of 4,096 tokens in one call each, INT8 KV, against the saved logits of `--lossless` (BF16 KV). On the first eight texts the
KL rose by 4.2 % from the build before. So the rule was written down before a second run on sixteen new texts, two of each of eight kinds: on the new texts, and on all together,
at most 0.15 points more positions with another top choice, +3 % KL, and +2 % KL with each position capped at 0.1. Mixed sums against the control, 95 % intervals from resampled windows:

| Texts (positions) | Other top choice | KL | KL, capped | Perplexity |
|---|---:|---:|---:|---:|
| Sixteen new (170,244) | +0.06 points [+0.01, +0.12] | +0.3 % [−1.7, +2.4] | −0.1 % [−2.0, +1.7] | 3.7314 → 3.7305 (`--lossless` 3.7298) |
| First eight (74,332) | −0.02 [−0.10, +0.06] | +4.2 % [+0.9, +8.3] | +2.4 % [+0.1, +4.9] | 3.4400 → 3.4407 |
| All (244,576) | +0.04 [−0.01, +0.08] | +1.3 % [−0.5, +3.3] | +0.6 % [−0.9, +2.1] | |

The rule is met. A rise of up to 3.3 % is not excluded. Every expert on the exact sums would give −1.1 % [−3.0, +0.9] on all texts, so neither form can be told from the control. The mean KL is 0.0016 on the
new texts and 0.0013 to 0.0014 on the first.

`mxfp4-bf16-short-prompt` takes the mixed sums to calls of 129 to 1,535 tokens (the prompt table's last column). Those have the exact sums for every expert by default, so it
rounds more, and stays opt-in. In calls of 1,024, against the exact sums: other top choices +0.03 points [−0.02, +0.08], KL +0.9 % [−0.7, +2.6], capped +0.9 % [−0.5, +2.4] on
all texts, and +0.07 [+0.02, +0.13], +1.4 % and +1.6 % on the new ones.

### 16.16 The CPU's columns, the last token, and prompts that arrive together (night of 29 December)

The conditions of section 16.14.

**CPU kernels for several columns** (§9.8). One core on weights from RAM, time a column against the kernels before: a P-core level at one column, −6 % at two, −21 % at three, −20 % at four, −28 % at
eight; an E-core −1, −1, −14, −18 and −28 %. The team of 16 serves +12, +5 and +36 % more experts a second at 3, 4 and 8 columns. The team's buffers grow from 11 to 20 MiB.

**A prompt's last token in its last call** (§11). 16 fixed requests, two starts an arm in turn A B C C B A, one lane, prompt time in ms; every text the same in all six starts:

| Uncached tokens (requests) | Before both | CPU kernels | Last token joined |
|---|---:|---:|---:|
| 129-256 (2) | 144.1 | 142.4 (−1.2%) | 127.9 (−11.3%) |
| 257-512 (3) | 197.9 | 195.7 (−1.1%) | 180.6 (−8.7%) |
| 513-1,024 (3) | 284.6 | 271.6 (−4.6%) | 266.9 (−6.2%) |
| 1,025-1,535 (2) | 358.5 | 351.6 (−1.9%) | 346.3 (−3.4%) |
| 1,536-4,096 (4) | 364.1 | 354.1 (−2.8%) | 367.9 (+1.0%) |
| 28,000-33,000 (2) | 2,598.7 | 2,599.1 (0.0%) | 2,601.5 (+0.1%) |

Each change was timed alone. The first token of requests up to 4,096 tokens came 2.8 % sooner with the kernels (129 to 256 tokens 5.6 % later, two requests, one of them 11 %) and 4.0 % sooner with
the last token joined. Decode took 5.565 ms a round before, 5.557 and 5.598.

**Prompts that arrive together**, two and four lanes, cold prompts sent at once, main `7fcd14346` against sections 16.14, 16.15 and these kernels, two starts an arm in ABBA order, ms:

| Prompts | Tokens each | Mean first token | Last first token |
|---:|---:|---:|---:|
| 2 | 900 | 718 → 505 (−30%) | 919 → 671 (−27%) |
| 2 | 1,850 | 1,078 → 521 (−52%) | 1,366 → 693 (−49%) |
| 2 | 3,600 | 1,234 → 677 (−45%) | 1,642 → 908 (−45%) |
| 4 | 900 | 702 → 470 (−33%) | 981 → 702 (−28%) |
| 4 | 1,850 | 930 → 581 (−38%) | 1,246 → 1,164 (−7%) |
| 4 | 3,600 | 902 → 703 (−22%) | 1,349 → 1,415 (+5%) |

Mixed sums keep long prompts out of shared calls (§11), so the last of four waits for the others; with more lanes they share calls as before.

**Two MXFP8 terms for the prompt experts** (§9.8), 30 December. The card takes a BF16 product in 32 clocks for 16 of the depth and an MXFP8 one in 16 for 32, a quarter of the rate, so two 8-bit terms need half the time of one
BF16 term. µs a layer's call of routed experts in VRAM, tall form, both forms twice in ABBA order:

| Columns | 128 | 256 | 512 | 1,024 | 2,048 | 4,096 | 16,384 |
|---|---:|---:|---:|---:|---:|---:|---:|
| BF16 | 961 | 1,070 | 1,129 | 1,334 | 1,925 | 3,864 | 11,891 |
| Two terms | 940 (−2%) | 1,022 (−5%) | 1,079 (−4%) | 1,232 (−8%) | 1,608 (−16%) | 3,025 (−22%) | 9,929 (−17%) |

In the engine only long prompts gain, as the link and the CPU bound the shorter calls. 40 fixed requests, two starts an arm: prompts up to 4,096 tokens +0.3% and their first tokens +0.2%, 4,097 to 16,384 tokens −3.5% and −3.6%, 28,000
and 45,000 tokens −4.6% and −4.7%. Decode took 5.563 ms a round against 5.550. Against FP64 the error is BF16's (relative L2 0.00183, the output's own rounding). The gate's 24 texts (244,576 positions, windows of 4,096 tokens, INT8 KV, reference `--lossless`, rule set before the run: KL at most +3%, capped KL +2%, other top choices +0.15 points): with every expert on the kernel +0.4% [−1.4, +2.4],
+0.2% [−1.3, +1.8] and +0.02 points against BF16. With mixed sums, as prompts run, −2.3% [−4.4, −0.5], −1.0% [−2.4, +0.3] and −0.06 points. Mixed sums on this kernel against the build before the night: −1.1% [−3.3, +1.2], −0.4% [−2.0, +1.2] and
−0.02 points, where section 16.15's figures were taken on the BF16 one.

**The agentic replay before and after**, 30 December: the README's workload (two lanes, 160,000 tokens of context, seeds 42 to 44, every request answered), main `7fcd14346` against sections 16.14 to 16.16,
and the same with `--fast-path mxfp4-bf16-short-prompt --gpu-awake-seconds 60`. The card's memory ran at 15,801 MHz with a power limit of 517.5 W, so these figures do not compare with the README's
(13,801 MHz, 575 W). Means of the three seeds; in brackets the change, then each seed's:

| | Before | After | With both options |
|---|---:|---:|---:|
| Whole workload, minutes | 5.37 | 4.74 (−11.7%: −6.9, −15.0, −13.2) | 4.91 (−8.6%: −8.6, −11.3, −6.1) |
| First token, mean, s | 1.180 | 0.908 (−23.0%: −28.9, −25.0, −15.0) | 0.857 (−27.4%: −33.2, −29.0, −19.8) |
| First token, median, s | 0.794 | 0.547 (−31.2%: −32.6, −34.2, −26.2) | 0.472 (−40.6%: −46.2, −40.0, −35.4) |
| First token, 90% within, s | 2.345 | 1.575 (−32.8%: −41.7, −36.5, −18.2) | 1.744 (−25.6%: −34.3, −22.1, −20.5) |
| Reply speed, one request, tok/s | 395 | 389 (−1.6%: −1.0, +9.0, −11.2) | 401 (+1.3%: +2.2, +6.0, −3.5) |
| Reply speed, two at once, each, tok/s | 270 | 268 (−0.7%: +1.1, −1.5, −1.5) | 265 (−1.8%: +2.0, −3.3, −4.1) |
| Uncached prompts from 4,096 tokens read alone, tok/s | 9,695 | 10,440 (+7.7%: +7.8, +7.8, +7.4) | 10,440 (+7.7%: +7.7, +8.0, +7.4) |
| All computed prompt tokens over prompt time, tok/s | 5,332 | 6,977 (+30.9%: +29.1, +34.2, +29.3) | 7,655 (+43.6%: +43.7, +45.2, +41.9) |
| Decode, ms a request's round | 5.754 | 5.835 (+1.4%: +0.2, +1.5, +2.5) | 5.751 (−0.1%: −1.7, +1.0, +0.5) |
| Tokens a round | 1.875 | 1.912 (+2.0%) | 1.922 (+2.5%) |
| Reply tokens written | 67,709 | 62,296 (−8.0%) | 69,090 (+2.0%) |

The replies are sampled, so the texts differ between the arms, and the first arm's gain in whole time is partly its shorter replies. With context, tokens a round, other replies and other prompts held equal (a fit over
the 1,168 requests of at least ten rounds) a round takes 0.7% longer [−0.5, +1.9] after, and 0.4% less [−1.3, +0.4] with both options: no clear change. With the options the slowest tenth of first tokens is later than without them.

On the README's quality passages (300 of 512 tokens, 75,758 positions, against the 32-bit reference) the build after has a mean KL of 0.00145 for prompts against the README's 0.00148 (−0.00003 [−0.00007, +0.00001]). For replies
every score is the same (0.00148). Passages this short keep the exact sums, so the prompt kernels of longer calls are judged by the gate above, not here.

## 17. Tried and left out

| Idea | Result |
|---|---|
| Waiting for the router before the mixer in calls from 1,536 tokens | prompts +0.0 to +0.8 % |
| The guess at 1,536 to 4,096 tokens, where the CPU takes no share | prompts 5.2 % slower |
| The CPU taking experts of few tokens in whole calls of 16,384 | prompts 0.6 to 0.8 % slower: the records copied ahead are already those experts |
| Prompt experts on two MXFP8 terms (§16.16) with the activations by bulk copies, three forms | the kernel 9 % faster to 7 % slower than BF16's, by size: a bulk copy a column a stage took longer than the products |
| Compressing the experts without loss for the link | at most 7.6 % smaller |
| A DFlash2 drafter in place of MTP | 277.9 tok/s against 344.9, ahead only on JSON. Even perfect round lengths would give 358 |
| A retrained MTP block | 1,852 rounds against 1,848 |
| A proposal head of 65,536 rows | 1.6 % slower |
| MTP chains that may go on to 5 or 7 drafts | 366.3 and 368.5 tok/s against 369.9, and 22 and 42 fewer expert frames |
| Half the background copy budget; a high-priority expert stream | −1.1 %; −2.4 % |
| Better confidence models | 0.0 to 0.4 % in replay, not built |
| A fixed 30 % PCIe share for decode misses | better and worse by prompt; the measured split stays |
| Stopping the L2 warming when the CPU has answered | slower in 24 of 30 repeats |
| More CPU workers than 16 (i9-13900K, a set of physical cores) | 20: first tokens up to 4,096 tokens −3.4 %, all prompts −0.7 %, decode +0.3 %, for four more busy cores. 23: prompts +1.7 %, decode +5.1 % |
| Attention graphs bounded to one shard of keys | −1.2 to +1.5 %, little more than the unchanged control |
| Sharing prompt expert weights across more rows | estimated only: the kernel is 13 % of a 16K prompt |
| Copies of up to 31 tokens for a greedy request | three served requests to return an edited file +8, +5 and +27 %. After a prompt of 16,384 tokens decode was 21 to 27 % slower: a wide round needs many experts that the cache does not hold yet |
| Swapping the expert cache by recent use | 17 to 21 % fewer misses in a replay that started empty. On the GPU the first tokens of short prompts came 75 to 91 % later and whole replies took 1.6 to 7.4 % longer |
| The latent projection beside the router; the decode recurrence reading its state early; L2 warming without a CPU wait; redoing only the reached columns after a full screen | decode between −2.1 and +1.8 %, within the spread of up to 3.3 % |
| Sizing the copies ahead of the routers by their use | 90 to 97 % are used anyway. First token 0.6 to 1.2 % later after 4,096 tokens |
| The draft history reading the trunk's rows in place | first token 0.15 % sooner after 24,000 tokens |
| A snapshot before a reply's first tool call | the next turn reused no more tokens |
| Drafts only from spare KV pages | no fewer preemptions |
| A min-p draw that reads only the screened rows | needs a 16-bit head and plain rounds, so the default never takes it. Not timed |

## 18. Open

- The difference from the publisher's tower on images, and the remaining differences of the residual streams (section 14.4).
- A comparison with the publisher's implementation at full depth.
- The quality gates of `free-cache-resume`, `--a8-activations` and `--expert-a4-activations`.
- An ablation sidecar fitted for this model.
- A run on Linux. It builds there and passes the kernel checks, but the model has run on Windows only.
- The speed of the changes of 21 and 22 December (sections 16.6 and 16.7) with `mixed8` and `exact`. They were timed with `dense8`.
- Why the first token after about 4,096 tokens comes later since then. About half of the 3.8 % is explained.
- Drafts and copies with one or two tokens of context left. The test of a full context starts three tokens before its end.
- Draws from the screened rows alone in drafted rounds or with the 8-bit head. The version that section 17 lists covered neither.
