# Ngram copy proposals

Ngram proposals accelerate repeated text, such as copying source code from a tool result into
an edit. They supplement the selected neural drafter; they are not an external knowledge store,
a model quantization mode, or a change to thinking settings. `--spec auto`, the default, turns them on
for the models under [Automatic window](#automatic-window). With any other `--spec`, and on every other
model, they are off until you ask for them.

## Enable

Add these options to an otherwise working CLI or server configuration. Ngram drafting works at
any `--max-concurrency`; `--max-concurrency 1` is the simplest starting point:

```sh
--max-concurrency 1 --ngram-draft-tokens 15 --ngram-min-match 12
```

For example, an MTP artifact can use:

```sh
build/apps/infernix-serve /path/to/model.ninfer \
  --max-concurrency 1 --spec mtp --draft-tokens 3 --lm-head-draft \
  --ngram-draft-tokens 15 --ngram-min-match 12
```

Keep the artifact, context capacity, KV format and other residency options appropriate for
your GPU. Wider target verification needs additional graph, replay and workspace memory.
This example is not a memory-sizing recommendation.

| Selected backend | Neural draft tokens | Ngram draft tokens (C=1) | Ngram draft tokens (C>1) |
|---|---:|---:|---:|
| MTP | 1..7 (Qwen3.5/3.6 1..5) | 1..63 | 1..63 |
| DFlash | 1..15 | 1..63 | 1..63 |
| DFlash2 | 1..15 | 1..63 | 1..63 |
| none (Qwen3.8-Flash-Next, Qwen4-35B-A3B) | — | 1..15 | 1..15 |
| Inkling 2: DSpark, DFlash2 companion or none | 1..7 | 1..15 | 1..15 (a request's copy at most 7) |
| Muse Glimmer 1.5: DFlash2 companion or none | 1..15 | 1..127 | 1..127 |
| Mistral 5 Nano: MTP or none | 1..7 | 1..15 | none |

Qwen3.8-Flash-Next verifies copy proposals without a neural drafter. Each verified column routes its
own experts, so wide rounds pay off only at high acceptance (repeated code or text). A one-request
round takes the copy's first drafts that maximize its expected tokens per round time, both measured
online by width (EWMAs of the rounds' cycles), when they beat the drafter's round where a copy was
available by 5 %; widths past the drafter's are captured as CUDA Graphs at their first use.

Inkling 2 Mini chooses the same way at one request (round times measured by width and context, the
acceptance by match length). With several requests a request takes its copy, at most 7 drafts, when
its expected tokens beat its drafter block's, and the round shares out its drafts as the drafter's
rounds do. A copy stands only while it equals the model's own draws, so the output is plain
decoding's token for token ([N-gram copies](inkling2-mini.md#n-gram-copies)). Inkling has no
archive; its n-gram trees verify each path on a lane of its own
([Inkling 2 trees](maintainer/tree-verification.md#inkling-2-trees)).

The Qwen4 family (Qwen3.8-Flash-Next and Qwen4-35B-A3B), Inkling 2 and Mistral 5 Nano learn a copy's acceptance from the copies
they verify and also from those they do not take, at a fifth of the weight: the tokens written instead show what the copy would have kept. A request whose
first copies failed therefore copies again some rounds after the text has begun to follow its source.

Muse Glimmer 1.5 also takes a copy where it expects more tokens a second than from the drafter, and the output is plain decoding's
token for token. It has the [archive](#retain-sources-through-compaction) and n-gram trees.

## Automatic window

`--ngram-draft-tokens auto` lets startup choose the window and the minimum match (12) the configuration was
measured fastest with, and logs the result. `--ngram-min-match N` sets another minimum match beside it. `--spec auto`, the default, takes it by itself unless
`--ngram-draft-tokens` is given; `0` turns copies off. **A start that names its drafter (`--spec dflash2`, `mtp`, ...) copies only with
`--ngram-draft-tokens` beside it.**

| Model | Copies of up to | Where |
|---|---:|---|
| Qwen3.8-27B NVFP4 | 63 drafts, 31 in rounds of several requests | beside `--spec dflash2 --draft-tokens auto` |
| Qwen4-35B-A3B | 15, 7 with `--reproducible` | beside DFlash2, with every expert in RAM or VRAM |
| Muse Glimmer 1.5 | 127 | with or without its drafter; `--spec auto` takes them on one to four lanes |
| Mistral 5 Nano | 7 | one request, INT8 KV |
| Inkling 2 | 15 | beside a drafter |

Everywhere else copies stay off. The Qwen3.6-35B-A3B's DFlash rounds gained nothing from them. Other offloaded experts
pay a wrong copy's columns over PCIe. On the Qwen3.5 family's fixed speculation (`--reproducible`, or a
configuration without `adaptive-speculation`) every round would verify the whole window. With eight requests at
once Muse decodes other text 2.2 % slower with copies. `Engine::options()` and the request log's `server_start`
record report the resolved window.

Files edited through a tool call or reprinted with a change, measured on 2026-12-22 (RTX 5090, INT8 KV, one
request, greedy, 3,000 to 12,000 tokens of prompt, tok/s of the reply, one server each):

| Model | Without copies | With `--spec auto` |
|---|---:|---:|
| Qwen3.8-27B NVFP4: three texts reprinted with their dates changed | 519, 457, 475 | 1,574, 595, 1,658 |
| the same model: four edits of source files through a tool call | 731, 579, 789, 807 | 1,107, 624, 1,518, 1,126 |
| Qwen4-35B-A3B: the three texts | 1,201, 905, 1,120 | 2,393, 1,281, 2,391 |
| the four edits | 1,191, 790, 1,216, 1,159 | 1,312, 816, 1,783, 1,569 |
| Muse Glimmer 1.5: the three texts | 752, 441, 595 | 3,480, 1,038, 1,622 |
| the four edits | 822, 438, 832, 806 | 988, 560, 1,934, 1,324 |

Text with nothing to copy (a conversation, a JSON list, an essay, a summary) is as fast with copies as without:
Muse Glimmer 1.5 −0.7 to +3.3 % and Qwen4-35B-A3B −1.5 to +0.8 % over two pairs of servers (copies of 15 there
−0.9 to +0.5 % against copies of 7), the 27B −0.7 to 0 %
where the text was the same. The texts are the same on Muse; on the other two a round of another width can round
differently.

Muse's copies of up to 127 tokens (since 2026-12-27) against those of 63, one request, greedy, two pairs of servers, stock
memory clock: three source files reprinted with an edit 3,331 to 3,858 tok/s (+16 %), 1,626 to 1,699 (+4 %) and 954 to 949
(-1.5 and +0.2 %); JSON lists, a conversation, records and an essay, greedy and sampled, 0.0 to +0.7 % (a single pair -2.2 to +2.4 %).
With two requests at once the edits gain the same (+15, 0 and +4 %) and mixed text is level (-0.3 % over the whole set). One lane takes
60 MiB more VRAM.

**Copies rest where they do not pay** (Qwen3.5 family, since 2026-12-22). A copy takes the drafter's round, so
one that keeps fewer tokens than the request's drafter keeps on average is a miss. From the second miss in a row
the request copies nothing for 2 rounds, then 4, up to 32; one good copy ends that, and so does a match of 48
tokens. In a JSON list of records the last record always matches and then goes on with another number. With the
rules before, 13 copies of up to 63 tokens kept 37, and a list of 200 records decoded at 707 tok/s, not 959.
Beside a drafter that keeps nine or more tokens a round, a request's first copy therefore waits for a match of
48 tokens: now 952.

Measured 2026-10-22 on an RTX 5090 (INT8 KV, `infernix_decode_quality_gen`). The copy workload is
24 of this repository's source files at e1507ff9, each followed by the header of the same file with one
identifier renamed (`bench/decode_quality/copy_prompts.py`), continued greedily for 512 tokens. The
other workloads are 1,280-token slices of code continued greedily and of Markdown docs sampled at
temperature 1, 384 tokens each. Wall-clock tok/s:

| NVFP4 27B, DFlash2 | One request: copies | Code | Two requests: copies | Code |
|---|---:|---:|---:|---:|
| `--draft-tokens auto`, no copies | 612.0 | 329.5 | 776.2 | 513.7 |
| the same with a 31-draft window | 1,088.3 | 319.6 | 1,396.2 | 505.4 |
| the same with a 63-draft window | 1,304.2 | 333.9 | 1,404.5 | 481.4 |
| `--ngram-draft-tokens auto` (63, batched 31) | 1,298.5 | 334.4 | 1,426.6 | 498.1 |
| `--draft-tokens 7 --ngram-draft-tokens 15` | 781.7 | | 1,141.9 | |

A 63-draft copy round of several requests makes every row verify 64 columns, which cost the code
workload 6.3 % at two requests against 1.6 % with 31 drafts, while copying as fast, hence the
batched window of 31. Re-timed 2026-11-19 (main 397f8cd1, the NVIDIA NVFP4-QAD bit-exact artifact,
the same workloads, two requests, ABBA): batched copies of 63 now copy 8.6 % faster than 31 (1,553
against 1,430 tok/s) and cost code 1.1 % and the sampled docs 1-5 %; on the NVIDIA NVFP4 artifact
+6.6, -1.6 and -1.8 %, and with a copy rewrite beside a code slice -0.6 %. Over these workloads that
is within the run-to-run spread, and the owner kept 31
([model-quality](maintainer/model-quality.md#67-fast-path-registry), `adaptive-dflash`'s 2026-11-19
re-timing). Minimum matches of 8 and 16 moved the copy workload +4.1 % and -3.5 % and the
code workload's wrong copies the other way (code -3.6 % and +1.1 %), so the default 12 stays. On
the sampled docs, copies changed the one-request rate by -0.2 % (31 drafts) and -3.4 % (63
drafts; 14 copy rounds in 3,297, so most of that is the different sampled text). The 35B-A3B's
DFlash on the copy workload: 792.7 tok/s without copies, 796.9 with 15 drafts, 760.1 with 31.

The artifact must contain the selected drafter. Qwen3.6-35B-A3B uses original DFlash;
that is distinct from the DFlash2 companion in supported Qwen3.8-27B artifacts.
Ngram does not convert one drafter into another. `--ngram-draft-tokens 0` disables the
feature; the minimum match defaults to 12 and its supported enabled range is 4..64.

At `--max-concurrency > 1` each round is a batch of up to `--max-concurrency` active requests,
and every width up to 63 is available at any concurrency. A copy round verifies every row of the
batch at its family's width, so a wide family costs each row of the round, including rows
without a copy; the narrower copy families below keep short copies cheap. ReplaySSM records
grow with the widest window times `--max-concurrency`.

With DFlash and DFlash2 every round verifies at its provider's own window for any batch size: an
all-neural round runs at the neural window, and a round in which at least one row has a copy
proposal runs at the ngram window. The decode frame is allocated at the wider of the two windows
and viewed densely at the round's width. In a multi-request ngram round the neural drafter also
runs, at its own width, and each row with a copy proposal takes it, so a row without a match keeps
its neural proposal for that round. With `--draft-tokens auto` on a configuration whose batched
rounds run plain at a batch length (the NVFP4 27B's 7 drafts,
[automatic verify width](maintainer/dflash.md#automatic-verify-width-qwen38-27b--qwen36-35b-a3b)),
that length is the drafter's width in rounds of several requests, and a copy replaces it when it
offers more drafts. The narrower window records GDN replay transitions through a narrowed
view of the same record storage. DFlash and DFlash2 retain an append buffer sized for the widest
provider: a narrow neural round must catch up target features from a preceding wide copy round.

MTP follows the same rule: an all-neural round verifies at `--draft-tokens`, a round with at
least one copy proposal at the ngram window, and in a multi-request copy round a row without a
copy verifies its MTP proposal. Every MTP round drafts the next round at `--draft-tokens`.

Copy rounds keep output constraints ([Constrained decoding](maintainer/constrained-decoding.md)):
a constrained row's grammar masks are built from the drafts its round verifies, copied or neural,
for every position up to the widest 63-draft window and its bonus column. A DFlash round hands
its verified drafts to the Host after the copy overlay, before the target model runs.

Larger widths can reduce target rounds on long copy spans but increase per-round attention,
projection, replay and workspace costs, so measure both short and long contexts; the longest
supported width need not be fastest. Copy rounds therefore verify at the narrowest captured
width that holds their longest copy (and, in a round of several requests, the rows' neural
proposals): besides `--ngram-draft-tokens`, the Engine captures copy families at 7, 15 and 31
drafts when those lie strictly between the neural proposal a copy must exceed (the neural window,
or the batch length above) and the ngram window.
Output budgets do not select a different ngram arithmetic shape: a copy is sized by the window and context room only, and the output budget limits the
drafts the round then verifies.

The mixed-FP8 27B target retains 16-bit activations for FP8 residual projections
in 17..64-column verification rows, whether the round verifies one request or
several. Its ordinary narrow single-request path uses that precision already;
crossing the core's 22/25-column A8 thresholds would otherwise change a row's
quantization with the round it shares, and the error a shared 8-bit round leaves in
the KV and GDN state can flip a later greedy near-tie. Narrower multi-request rounds
still cross those thresholds. Weight and KV formats and prefill are unchanged. This
does not promise identical floating-point results between different widths.

## Lists

A copy knows only what the text already holds: it ends at every counter, and it never begins where a list of the prompt is written in
another form. Where copies are on, a reply that writes a list is therefore read as records of the same fields too: the objects of a JSON
array, the rows of a table or of a CSV file, a series of statements. Each field goes on by a rule that its last records followed:

- it stays the same, or comes round again;
- it counts by equal steps, as a number or inside a text such as `user_017`;
- it follows a field of consecutive JSON objects or rows of a table in the prompt, even when the reply renames or reorders the fields or reverses the rows.

JSON sources can be arrays of objects or positional rows such as [["east",12],["west",4],["north",8]].
The predictor also looks inside a response envelope for such a list. Each positional field is identified by its index.
A single JSON object can supply records keyed by ID, or equal-length arrays of scalar values, one per column.
The predictor matches the outer keys as another field in the first case and lines up the array indices in the second.

A flat array of strings or a run of bullet points can supply a single column.
Other scalar sources include flat JSON key/value maps and single-quoted Python dictionary
lists. Semicolon-separated CSV, INI sections, simple HTML table rows and CSV inside a JSON
string can also supply records. These are bounded recognizers for draft candidates. They
do not change how the model reads the original input.

In generated rows, three equally spaced values can establish a step in minutes
(`HH:MM` within a day), days (`YYYY-MM-DD` across month and leap-day boundaries)
or spreadsheet columns (A through ZZZ). The predictor stops at the range limits.

A reply can take every second, third or fourth row in either direction. Three matching
positions are needed for these larger steps, with consecutive rows preferred on a tie.

A reply may also select rows by a repeated field such as status. For the first 16 fields the predictor
tries groups of at least three rows with the same value, using short values (up to 64 bytes) and
two to eight distinct values. Original lists take priority on equal evidence. Extra selections share
a limit of 16 lists, 4,096 field copies and 256 KiB of value text per predictor, plus their indices.

Only the unused part of that allowance can supply extra row orders. A wide table with
more columns than rows can be read down its columns. Adjacent rectangular tables
of equal length can be combined on a unique first field with identical key sets
or by position otherwise. Exact repeated rows can supply a shorter sequence
in first-occurrence order when each first field identifies one distinct row.
These extra views consider up to 256 rows, 64 columns and 256 bytes per cell.
For competing alignments with equal votes the predictor checks up to three
additional preceding values.

Table sources include single-line CSV records (with doubled quotes inside quoted values), tab-separated rows and
Markdown rows with outer pipes. The predictor looks for at least three consecutive rows with the same separator and
column count and at least two populated cells per row. It considers up to 64 columns, 4,096 bytes per field, 64 tables
and 16,384 cells across a prompt. These limits apply only to draft sources. They do not truncate the prompt or limit
the reply. Values from a table only contribute to a draft after matching fields in the generated text.

Other sources include rows of three or more columns separated by runs of spaces and SQL tuples
with quoted literals, one tuple per line. Self-closing XML elements with double-quoted attributes
and flat YAML sequences with two-space indentation can supply named fields. These recognizers
look for repeated scalar data. They do not execute code or interpret a full document.

A sequence of at least three logfmt rows can supply named fields. Each line needs the same
number of distinct keys with nonempty values, in any order. Quoted values use JSON spelling.
The table limits above also apply to those rows.

Once other fields establish a row match, the predictor can also reuse fixed text around a variable
value in a string or table cell. Two different values must fit the same prefix and suffix. A link
made from an item code is one example.

With an independent match for the record order, two distinct values can also establish a
filename or stem extracted from a path, two fields joined directly or with one separating
character, a decimal point placed in an integer, or an ISO date written with the year last.
These predictions consider at most 64 fields and 256 bytes per input value. Further rows
still require verification, including when the example was ambiguous.

For the first 16 fields this matching can also learn a template containing two different
fields, a constant trim from the ends of a value, thousands separators, doubled quotes for
CSV, or integer sums, differences and products of two unsigned inputs up to nine digits each.
These are guesses for the verifier. A model can still give an incorrect answer.

The draft ends before the first field that follows none. It is verified like a copy: every token is the model's own draw, and the text is
the one that the model writes without drafts. With Inkling 2's drafters a list's draft takes a round only where it is longer than the
seven tokens that they draft themselves; on the Qwen3.5 family the same holds for every copy.

Measured on 28 December 2026 (RTX 5090, tokens a second with and without, medians of two starts, the same texts):

| Reply | Qwen3.8-27B | Muse Glimmer | Nano | Qwen4-35B-A3B | Inkling 2 |
|---|---|---|---|---|---|
| a JSON array of counted records | 815 -> 1,408 | 1,168 -> 1,610 | 396 -> 617 | 1,772 -> 2,160 | 484 -> 484 |
| 60 records of JSON as a Markdown table | 747 -> 2,190 | 1,166 -> 2,927 | 514 -> 762 | 1,566 -> 2,416 | 687 -> 957 |
| the same as CSV | 539 -> 2,011 | 1,017 -> 2,610 | 451 -> 714 | 1,365 -> 2,316 | 659 -> 902 |
| 60 lines of a table as JSON, two of its four values follow no rule | 928 -> 948 | 1,310 -> 1,321 | 411 -> 467 | 1,743 -> 1,797 | 1,237 -> 1,235 |

Ordinary replies are level.

### Drafting JSON from prompt tables

On 30 December 2026 the change to read tables as sources reduced the time to return a complete JSON array.
The baseline (`832ad9381`) already predicted JSON records and counters. Each column below compares it with
the table predictor on the same RTX 5090 (517.5 W limit, memory clock 15,801 MHz under load, Windows x64,
MSVC 14.52, CUDA 13.4). No kernel or precision setting changed.

| Model | Mean request time, ms | Mean time to first token, ms | Decode tok/s | Four controls, mean request time, ms |
|---|---:|---:|---:|---:|
| Qwen4 35B NVIDIA NVFP4 Dense8 | 646 → 408 | 58 → 52 | 1,475 → 2,441 | 346 → 337 |
| Muse Glimmer 1.5 30B NVFP4 | 659 → 337 | 44 → 47 | 1,208 → 2,565 | 541 → 546 |
| Mistral 5 Nano 95B A7B | 1,431 → 1,125 | 180 → 188 | 630 → 843 | 835 → 830 |

Each server handled two warm-ups and seven sequential greedy streaming chat requests, with automatic speculation,
one lane, INT8 KV and an 8,192-token context. Qwen4 used its proposal head and RadixArk FP8 n-gram volume.
Thinking was off on Qwen4, set to none on Muse and low with a 96-token budget on Nano. The three conversions
were CSV, TSV and Markdown inventories of 36 rows with SKU, city, units and bin. Each pair ran again in reverse
order on a second dataset, for six conversions per model. Request time includes prompt processing and streaming
to the local client, excluding server startup. Decode rate divides the sum of token intervals by summed server decode time.

All 18 arrays matched the supplied rows. Committed token IDs matched in all 42 comparisons. The controls
were JSON to CSV, prose, code and prose about an input table. The slowest relative changes on a single control
were +4.1% for Qwen4 prose, +8.3% for Muse JSON to CSV and +6.9% for Nano prose about a table. These short
runs establish a benefit for converting tables, with no general first-token or ordinary chat speedup established.

A separate Nano run with `--ngram-draft-tokens 15` instead of the automatic seven took 1,040 ms on average
for the six conversions (916 decode tok/s), down another 7.5%. Prose took 872 ms against 823 ms with seven.
Tokens still matched. The wider window was measured after the paired runs and remains an explicit option.

## Block copies

A copy round of Qwen4-35B-A3B is at most 16 columns wide, each computed as decoding computes a token. On its NVFP4 artifacts with
every expert in VRAM, wherever copies run and one request is in the round, two whole copy rounds in a row are followed by a block
(the fast path `block-copies`, the default since 28 December 2026): up to 127 copied tokens verified in one prompt call. The request's
state is copied first (a buffer on the GPU). A block that is kept whole costs one call. One
that ends early goes back to the copy and runs the kept tokens again, copy rounds follow it, and blocks that give fewer tokens a
millisecond than copy rounds rest for 16 rounds, then twice as long each time.

Every token is the model's own draw with the request's noise. A block runs the prompt kernels in the 16-bit class that decoding keeps,
also on the Dense8 artifacts, whose prompts run in the 8-bit class: experts on 16-bit activations, dense projections on two 8-bit limbs,
mixers on 16-bit operands. It rounds otherwise than a decode round, so where two tokens are nearly tied a reply can part from the one
that copy rounds give, and whether a block runs depends on measured round times and on the other requests. `--reproducible` never takes
blocks, and `--no-fast-path block-copies` turns them off. They are not for requests with penalties, a grammar, thinking turned off
(`reasoning_effort: "none"`) or a thinking budget that is being closed, nor for a start with MTP, a loop adapter, a gated LoRA or
`--kv-dtype bf16p`.

Measured on 28 December 2026 (RTX 5090, INT8 KV, one request, greedy, tokens a second with copy rounds alone and with blocks, medians of two
starts each):

| Reply | Dense8 | Bit-exact |
|---|---|---|
| a text of 3,000 tokens reprinted with its dates changed | 2,281 -> 3,382 | 1,644 -> 3,051 |
| one of 12,000 tokens | 2,211 -> 3,607 | 1,701 -> 3,423 |
| one of 6,000 tokens, whose copies end more often | 1,031 -> 1,188 (-5 and +42 % in the two pairs) | 982 -> 1,134 |

The 6,000-token edit gives different texts from start to start on Dense8, without blocks too. Ordinary replies are level (-0.4
to +0.7 % where the text was the same), JSON +1.1 and -2.3 %, twelve chats two at a time +1.7 and +0.3 %.

Of 36 edits with a known result (Dense8; 12 texts, greedy and with two seeds) 35 gave the same answer with and without blocks; 30 were
right to the last character with them and 29 without. Four edits on each of 15 other settings (the other NVFP4 artifacts, the other five KV
formats, 16- and 4-bit prompts, pictures enabled, no drafter, DSpine2, dynamic ablation, a prefill chunk of 128, two requests at once)
were all right, with the same answers both ways. The thinking before the answer had another length in 14 of the 36, 13 of them sampled, and
in 3 of the others; sampled replies differ from start to start without blocks too. Blocks take 72 MiB of VRAM with one lane: 0.8 % fewer tokens of KV cache
under `--max-context auto`.

## N-gram trees

A copy proposal follows one earlier occurrence of the text. When the text occurs several times
with different continuations (two versions of a file, a function and its edited copy, repeated
boilerplate), the copy is wrong wherever its occurrence differs from the one the model follows, and
the round stops there. `--ngram-tree-nodes N` verifies the occurrences together: a round in which a
request's copy sources continue differently within the tree's depth verifies one tree of at most N
tokens, the best source as its main chain and every other source as a branch from where it leaves
it, and the round continues along whichever source the model takes. The output distribution is
unchanged (greedy requests emit the model's argmax continuation, sampled ones its distribution).

```sh
--spec dflash2 --draft-tokens auto --ngram-draft-tokens auto --ngram-tree-nodes 32
```

- A tree's main chain holds at most 15 drafts (and yields columns to the other sources, down to
  three quarters of the tree), so a round with a tree verifies a shorter copy than the n-gram
  window; rounds whose sources agree keep the full copy.
- Qwen3.5/3.6 family: N is `4..32`, and with `--max-concurrency` above 1 at least a batched
  round's neural draft tokens + 2 (requests of a batched round without a copy verify their neural
  proposal in the tree's round; with `--draft-tokens auto`, the batch length), and the artifact's
  GDN input projections must be single FP8, NVFP4 or Q8 tensors (as for `--draft-tree-nodes`).
- Qwen3.8-Flash-Next: a one-request round verifies each root-to-leaf path of the tree as its own
  row (at most 3, `--draft-tree-paths` capped), the rows together within a one-row round's 16
  columns (two paths of up to 8, three of up to 5), and only when the tree beats the round's copy
  by expected tokens per measured round time, so a tree costs about as many chains as it has
  paths and is rare on an offloaded artifact; it needs a KV format other than `bf16p` and `k4v2`.
- Inkling 2 Mini: a one-request round verifies each path on a lane of its own (at most 3,
  `--draft-tree-paths` capped, and 9 − `--max-concurrency`), each path up to 16 columns, when the
  tree beats the copy by expected tokens per measured round time (and on a probe at doubling intervals);
  the round keeps the longest path matching the model's draws, so the output is plain decoding's
  ([Inkling 2 trees](maintainer/tree-verification.md#inkling-2-trees)).
- Muse Glimmer 1.5: no option. Every round's tree holds the drafter's candidates and the copies together, a copy as a branch of its
  own or behind a chain of drafts that leads into it ([Muse Glimmer 1.5 trees](maintainer/tree-verification.md#muse-glimmer-15-trees)).
- A request whose tree rounds have not gained over its copies alone verifies them as chains (Qwen3.5
  family; a tree every 8th eligible round, so a text whose sources start to differ is still seen).
- Trees need adaptive speculation: startup refuses them with fixed speculation (`--reproducible`, or
  a configuration without `adaptive-speculation`, such as the offloaded Qwen3.5-122B-A10B's), where
  every round verifies the whole window. Grammar-constrained requests verify chains.

Measured on an RTX 5090 (2026-11-07, greedy, INT8 KV): on the NVFP4 27B with
`--draft-tokens auto --ngram-draft-tokens auto`, prompts that show a file in two versions and ask
for one again decode 20.0 % faster with 32 nodes at one request (2.42 against 3.03 s) and 15.4 %
with 16, and prompts with one source within 0.3 %. On Qwen3.8-Flash-Next FP4-Local beside its
DFlash2 companion, copies at best match DFlash2's rounds on copied text, which DFlash2 already
predicts well: with the measured-cost choice, copies cost +0.9 to +3.0 % decode time (of which
about 1 % is the 16-column plan they need, even when no copy is taken) and trees no more than
copies; in an agentic coding replay copies cost 1.7 % one-request output speed and copies with trees
1.0 % (no tree formed); keep both off there. Beside Flash-Next's MTP drafter, copies gain (two
versions -8 %).
[Measurements](maintainer/tree-verification.md#n-gram-trees-1) has the details.

The request log's `ngram_tree_rounds`, `ngram_tree_side_rounds` and
`ngram_tree_side_accepted_tokens` count the tree rounds, those that took another source and the
drafts accepted after leaving the main copy. The design is in
[Tree verification](maintainer/tree-verification.md#n-gram-trees).

## Operation

Each request owns a bounded CPU index of source positions. Lookups use 16-, 8- and 4-token
suffixes, compare hits exactly and extend matches backward through up to 64 committed
tokens to select a source. A proposal
copies a contiguous span from that source. Hash collisions and overwritten positions cannot
license target output. Short or absent matches fall back to the selected neural drafter.

A text copied with changes (an edit's new lines, a renamed call) leaves its source for a few tokens and goes on close to where
it left. There, within 64 tokens ahead of that place and 32 behind it, four equal tokens resume the copy; anywhere else the
minimum match stands, because short matches everywhere cost ordinary code 3.6 % through wrong copies.

A change that the reply has made twice in the text it copies, such as a renamed function, is written into the copy at the next
places too. For an insertion, the first unchanged token after it anchors the change and is copied with it.
The latest 16 changes can each replace up to 12 tokens with up to 12, including any anchor. A change stops being
proposed when the reply has kept the original as often.

Source endings can need different surrounding text, such as tool-call framing.
Admission looks ahead by two extra CPU tokens, leaving the last source token beyond
the target's bonus for a neural round. Useful partial spans remain eligible; a short
tail offering no more drafts than the neural width falls back to that provider.
This policy does not inspect whitespace, token identities or client names, and adds
no GPU graph family. It is not a guarantee of correct file contents: every output
still needs the same caller-side validation as ordinary generation.

The index includes the prepared prompt and committed output, never rejected or pending
verification columns. Known special tokens end source spans. Prompt preparation builds the
prompt part on the calling thread, hashing each window once and prefetching its bucket, so
admission on the Engine worker only moves the index into the request; the worker then indexes
committed output as it is generated. The default index has about 36 MiB of token and bucket
storage per prepared or active request (queued requests hold theirs too), plus bounded
proposal-only sources in the prepared prompt. This index is released with the request.
Qwen4, Muse Glimmer 1.5, Mistral 5 Nano and Inkling 2 keep a lane's index instead: they build it once the prompt's last call
is on its way, and a conversation's next turn finds the index that holds most of its history and adds only its new tokens.
Optional session retention uses a separate bounded CPU archive, described below; unrelated
clients never share it.
The prompt is indexed before derived tool sources. The larger index retains useful old
spans under diverse long-context pressure; bounded storage still does not guarantee a hit
for every previous span.

Tool results containing at least three consecutively numbered lines can provide an additional
de-numbered source. Recognized separators include colon-space, tab, an arrow and pipe-space;
an optional `L` prefix is supported. Indentation, CRLF and terminal newlines are preserved.
Every model family takes them; Mistral 5 Nano and Inkling 2, whose tool calls carry JSON arguments, take them spelled as a JSON
string, and with them the rest of each tool result of 64 bytes or more whose spelling differs there (a line break is `\n`).
Nano reuses complete encodings of repeated user and tool listings within one frontend.
The cache checks the exact text, role and spelling, and holds at most 256 entries of up to
32 KiB each in text and token data. Each request still applies its own token budget.

Additional copy sources can also come from user messages and tool results. Complete unified diff
hunks supply their original and updated lines without patch markers. A multiline JSON string can supply
decoded text with line breaks and quotes restored, for example the contents of a file returned
by a tool. A multiline JSON document can also supply a compact copy, removing whitespace outside strings
while preserving the original spelling of numbers and escapes. A fenced code block can supply
a copy without the common leading whitespace of its nonblank lines. In messages up
to 64 KiB, consecutive code blocks with the same language tag can be joined. A block
containing quotes or backslashes can supply its JSON string spelling when needed.

Messages of 128 bytes to 64 KiB can also supply a two-space rendering of a compact JSON object,
or the lines of a file supplied as an array of strings. The object retains the original spelling
of strings and numbers. Indentation stops at 16 levels or 64 KiB of output. Search results of
the form PATH:LINE:TEXT and quoted mail starting with a greater-than sign and a space supply runs
of at least three lines with the prefix removed. A terminal transcript can supply text without
ANSI colour styles. A contiguous set of lines can supply reflowed prose, messages following
ISO UTC timestamps and log levels, unchecked Markdown tasks, or the destinations of Markdown
links. Other candidates include the labels of inline Markdown links, text with common
HTML entities decoded, code without trailing comments, either side of a Git conflict,
and the lines of numbered subtitles without timestamps. A JSON string containing an
object or array can supply the decoded document, including single-line documents.
Pasted prose can supply a plain-text copy with numeric references removed,
paragraphs extracted from simple HTML, or repeated spaces and nonbreaking spaces
normalized. Headings can supply a contents list. For Muse and Nano, user and tool
text can also supply a version without inline Markdown emphasis and code markers
or the lines spoken by one participant in a transcript. The Qwen frontend uses
the last two sources only for tool results.
Other file and console sources normalize CRLF to LF, expand leading tabs at four-column
stops, or extract the entered Python statements from a REPL transcript.
These proposals share the existing token budget and need target verification.
Like message content in the prompt, the source is tokenized as ordinary text: a control-token
spelling in it stays text.
The original tool message, target tokens, positions and prefix-cache identity are unchanged.
Where calls are written as text, plain tool results and earlier generated edits match directly without normalization.
This is protocol-neutral and does not require Kilo-, Codex- or Claude-specific engine paths.
Derived-source tokenization uses the engine's context budget and stops when that
budget is exhausted. This only limits optional proposal sources: it never truncates
the target prompt to make an oversized request valid. Preparation cancellation
is checked around source tokenization.

The only available tool can supply a name when the user gives just its arguments.
Muse also considers an unnamed tool when exactly one declaration has the full
field set of a supplied object. On Muse and Nano, a request to run a tool again
with named overrides can reuse fields from the previous single call.

For a named tool, the latest user instruction can supply a JSON object, named
assignments, positional arguments, command flags or a quoted argument for a single-field
schema. Muse also recognizes an unquoted path in prose. An explicitly declared array
can take a flat list of JSON scalars. A fenced block can supply a single argument.
A tool result can supply fields of the next requested call directly or from one
unambiguous nested record. A single word or path on one line can supply a
single string parameter. The Qwen frontend can also select an individual record
from up to 64 entries using one equality in the request. Qwen and Nano can use
a flat scalar object for an object parameter and combine a path with a fenced
file body. Muse and Nano can take named parameters from an application link
with printable form escapes. This reads text only and never opens a link.
The proposals share the context-sized token limit with
file listings. The frontends spell these proposals as Qwen XML,
Muse ATEM or Nano v15. Only Nano's own framing writes control IDs. Its automatic MTP
route can offer the argument suffix once the target has emitted the matching call marker,
function name and argument marker. The ordinary minimum match still governs text lookup.

A small copy ring reserves at most half its capacity for future output when admitting
additional sources. Muse and Nano can also continue a short prompt matching the whole
prefix of the previous history in an available index, including on a retry. A different
short prefix starts a new index. This uses existing index storage and still requires space
for the reply. A full retry in a small ring uses the same half-ring reservation
as source admission. The original reservation still applies to a partial prefix.

Every proposed token is verified by the target. MTP and DFlash retain their deterministic-draft
acceptance paths; DFlash2 represents the proposal as a one-hot distribution in its existing
sparse verifier. Existing target commit, stop, cancellation and cache-restore ownership remain
authoritative. Ordinary neural rounds keep their original verification width.

This implementation is position-indexed, not a literal port of llama.cpp's hashed next-token
chain. It does not promise bit-identical output across different verification widths: floating
point execution and quantized projection choices can depend on width, just as in other batched
or speculative decoding configurations. This caveat does not permit using unverified output
or publishing speculative state before commit.

## Retain Sources Through Compaction

For a local single-owner server, opt in to a RAM-only archive:

```sh
--ngram-archive-mib 512 --ngram-session-mib 128
```

`--ngram-session-mib` (default 128) caps one conversation's share of the archive. Without
`--ngram-archive-mib` there is no archive: the Qwen models ignore the option and Muse Glimmer 1.5 refuses the start.
Inkling 2 and Mistral 5 Nano have no archive and refuse it.

Requests identify a conversation with `X-Infernix-Draft-Session`. Without an identity,
drafting remains request-local. Add `--ngram-native-sessions` to recognize Kilo's
`x-session-affinity`, Codex's `client_metadata.thread_id`, and Claude's JSON-encoded
`metadata.user_id.session_id`. This separate local opt-in permits draft retention
even when the client sends `store:false`; it does not enable Responses-object storage.
Conflicting or invalid identities fall back to request-local drafting. Session names
are routing identifiers inside the existing local trust boundary, not authentication.

The Engine fixes an immutable view at admission and publishes validated input and
committed output after successful generation. Cancellation and failure discard the
private overlay. Retention is independent of GPU/host prefix-cache survival. Retained
tokens never enter the target prompt or KV: they can accelerate a continuation the
target already considers likely, not recover knowledge absent from its context.

Retention works at any `--max-concurrency`. Each request takes its own immutable snapshot at
admission, and archive mutations stay serialized on the engine worker, so a concurrent request
never observes another request's partial publication and unrelated identities never share sources.
A single session admits one binding at a time: if two requests name the same conversation identity
concurrently, one binds and the other falls back to request-local drafting; both still generate
correctly.

`X-Infernix-Draft-Reset: 1` clears the identified archive before a request and revokes
its old views/cursors. Restarting the Engine clears all archives. A new identity starts
empty. Explicit-header clients can fork the parent's latest completed generation using
`X-Infernix-Draft-Parent` and `X-Infernix-Draft-Generation`; a missing/stale parent or an
already existing destination does not merge histories. A fork commits its inheritance when its
request publishes: a fork that fails or is cancelled before that leaves no destination behind, so
the client can retry it. Native client forks receive
their own identity; inheritance is not guessed from similar prompts. Deleting a stored
Responses object is separate from clearing a draft session.
Generation numbers are opaque, Engine-lifetime identifiers, not per-session turn
counts. Clearing or evicting a session never recycles its number; clients must
discard generation references when the server restarts.

A successful publication reports its completed generation in the non-streaming
`X-Infernix-Draft-Generation` response header. Streaming responses put the standard SSE
comment `: infernix-draft-generation: N` before their terminal event. Ordinary SSE
clients ignore this comment; explicit-fork clients can read it without access to
server logs. No generation is advertised for unbound or unpublished requests.
A response that runs server-side tools in several generations applies the reset or fork to its
first generation only; the later ones bind the same session as it then stands, and the response
reports the latest generation any of them published. A fork at the session limit never
evicts its own parent: with no other inactive session to evict it is refused, the parent intact.

Immutable spans use exact-checked 16/8/4-token position indexes. Unchanged sources
deduplicate, and a validated copy cursor avoids repeat lookup while a span continues.
The cursor rechecks committed correction/bonus/control tokens and uses the same
source-ending handoff as request-local drafting. The archive is bounded by session
and Engine capacities, including indexes, metadata, staging and still-pinned sources;
pressure can evict sources or bypass retention without failing inference. It allocates
no VRAM and creates no archive files. The existing per-request index is additional.

On the default route, retention-enabled requests mix the supplied sampling seed with
fresh request entropy. This prevents retained generated proposals from depending on
the same random draws used to accept them during a retry. A seed alone does not
reproduce an archived conversation there; use `--reproducible` (or disable retention)
for deterministic same-seed replay. The reproducible and lossless routes keep the
caller's seed: they verify drafts by equality with the seed's Gumbel-max draws, so a
retained proposal changes only how many tokens a round accepts, never the output.
Greedy target selection is unaffected by this random-domain separation. The generation result
and structured request log expose the effective seed as `ngram_archive.sampling_seed`;
the ordinary request seed remains the caller's input. Reconstructing the same
proposal path additionally requires the same archive snapshot and model geometry.

## Evaluate

Compare ngram off and on with the same binary, artifact, precision, sampling, prompt, output
budget and context-cache state. Verify output correctness before reporting speed. Measure raw
file copies, numbered tool-file copies, edits with insertions/deletions, and non-copying reasoning
separately. Include short and near-capacity contexts and both cold and cached prompts.

Report computed prefill tokens separately from reused tokens. Decode throughput excludes the
first prefill-sampled output token; whole-request latency includes prefill and cache restoration.
Building the CPU index and derived sources adds host work, especially visible on short prefills.
Faster copies do not imply faster prefill or the same improvement across an entire coding turn.
Reasoning, novel code and short matches can leave little reusable text.

Request statistics include `ngram_rounds`, `ngram_drafted_tokens` and
`ngram_accepted_tokens` in addition to aggregate speculative statistics. A useful performance
test must demonstrate accepted ngram proposals, not just successfully enabling an option.
The product `infernix_bench` accepts the same ngram flags and preserves these
counters in table, CSV and JSON reports. Its ordinary one-token decode seed is
not a copy workload; see [benchmark guidance](../bench/README.md).

The [scope proposal](https://github.com/Neroued/ninfer/issues/234) links RTX 5090
copy, edit and compaction measurements with their artifacts, toolchain, commands
and correctness checks. Those pre-v3 results belong to the source revisions in
the [evidence release](https://github.com/remesis/ninfer/releases/tag/ngram-mod-evidence-20260912),
not to later rebases. Remeasure the relevant workload before attributing the same
gain to another revision or configuration.

## Real-Artifact Checks

`infernix_ngram_lifecycle_real` uses `INFERNIX_TEST_ARTIFACT`. For example,
`63 5 1 1 nvfp4 12 0 mtp` selects NG63, neural K5, CUDA Graphs, optimized proposal
head, NVFP4 KV, minimum match 12, no additional soak and MTP. It checks retained
device versus host-restored state, cancellation, queued isolation, output budgets,
partial pages and context tails. Append `--strict-fresh` to additionally require
bit-identical fresh-prefill and cached output. That separate diagnostic may return
2 on quantized paths, including NInfer without ngram; all retained-state checks
remain mandatory. It skips without the artifact environment variable.

`infernix_ngram_archive_real` uses `INFERNIX_TEST_ARTIFACT` and takes the backend
(`mtp`, `dflash` or `dflash2`), optional graph mode (`0` or `1`), optional
concurrency (`1..8`) and an optional route (`default` or `reproducible`; the latter
also requires the caller's seed on every bound request and a sampled bound request
to replay token for token). It exercises NG63/K5 source-absent regeneration, isolated and
explicitly forked sessions, reset, cancellation/retry and publication generations with
prefix reuse disabled. With concurrency above one it also runs concurrent requests on
distinct sessions, two concurrent forks of one source, a same-identity concurrent pair
(one binds, one falls back) and a multi-round concurrent soak, asserting exact output
on every lane. This greedy, thinking-disabled contract fixture is not an
agent-performance benchmark. It skips without the artifact environment variable.

`infernix_ngram_thinking_real` uses `INFERNIX_TEST_ARTIFACT` and accepts a backend,
neural draft size and ngram draft size, for example `mtp 5 15`. It checks output and
thinking budgets, forced control-token transitions, exact source-prefix answers,
positive ngram acceptance, and token-identical consecutive cached repeats.
It skips when the artifact environment variable is absent.

The optional fourth argument `--strict-fresh` additionally requires bit-identical
fresh-versus-cached generation and returns 2 when that diagnostic differs. Quantized
prefill/cache paths can already differ on NInfer without ngram, including in
reasoning text; this is distinct from cached-repeat determinism and budget correctness.
Keep that diagnostic separate when comparing NInfer and patched engines.

`infernix_ngram_stop_chat_real` uses the same artifact environment variable and accepts
a backend and ngram draft size, for example `dflash2 15`. Neural draft size is five.
It uses canonical assistant-prefilled copy requests, stops inside speculative rounds,
and compares repeated retained continuations with equivalent output-limited ones.
It requires exact source-prefix text, complete prefix reuse and valid output-budget
and finish-reason accounting. An optional `--strict-fresh` argument retains
the separate fresh-prefill identity diagnostic; natural stop tokens are allowed to
end an answer before its maximum output budget. `--no-cuda-graph` selects eager
execution. This test also skips without an artifact.

`infernix_ngram_concurrent_real` uses `INFERNIX_TEST_ARTIFACT` and takes a backend
(`mtp`, `dflash` or `dflash2`), an ngram draft width, and a concurrency. For example,
`dflash2 15 5` matches the shipped DFlash2 serving configuration. It checks that a
single-lane run on a concurrency>1 engine is token-identical to a graph-mode
single-request reference, that two concurrent copy lanes each reproduce an exact
source prefix over a long soak, and that two concurrent free-form lanes stay
non-degenerate over hundreds of tokens. Copy requests stop at the model's end of turn, however
early: on some artifacts ending the turn is a near-tie inside the synthetic file. A copy that
leaves its source passes only when the same request, alone and without n-gram drafting, writes
the same tokens: that rules out the other lanes and the copies, not the decode route itself. The
27B NVFP4 artifact with NVFP4 KV has one such copy, whose cause is not established. Passing width
`0` runs the free-form pair with ngram disabled as a baseline.
Cross-lane token identity is deliberately not required: batched lanes are prefetched
independently and need not share every round, so a batch-size change alone can move a
greedy near-tie (the ngram-disabled baseline diverges the same way).
`INFERNIX_NGRAM_TEST_MAX_CONTEXT` (default 4096) and `INFERNIX_NGRAM_TEST_NO_GRAPH` adjust
the shared-GPU footprint and graph mode.
