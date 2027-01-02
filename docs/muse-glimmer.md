# Muse Glimmer 1.5 30B

Two artifacts are published. Both hold the text model, its vision tower and its DFlash2 drafter in one file:

| Artifact | For | Size |
|---|---|---:|
| [Muse-Glimmer-1.5-30B-NVFP4-Infernix](https://huggingface.co/wallawalla47/Muse-Glimmer-1.5-30B-NVFP4-Infernix) | speed and long contexts | 19.3 GB |
| [Muse-Glimmer-1.5-30B-INT8-Infernix](https://huggingface.co/wallawalla47/Muse-Glimmer-1.5-30B-INT8-Infernix) | quality: almost exactly the BF16 model's answers, at 0.55 to 0.7 times the speed ([8-bit weights](#8-bit-weights)) | 33.2 GB |

This guide describes the NVFP4 one; [8-bit weights](#8-bit-weights) lists what differs for the other. The NVFP4 one holds
Meta's own quantization, only packed for Infernix. Download it and go to [Run](#run):

```text
hf download wallawalla47/Muse-Glimmer-1.5-30B-NVFP4-Infernix Muse-Glimmer-1.5-30B-NVFP4-Infernix.infernix --local-dir <dir>
```

The BF16 release (`meta-models/Muse-Glimmer-1.5-30B`) does not run as it is, with or without vision: its text weights alone take
55.7 GB, and this model's weights stay in VRAM. The 8-bit artifact is made from it.

To make the NVFP4 artifact yourself, follow the next three sections. This workflow prepares the pinned [Meta NVFP4 release][target] and the matching
[official DFlash2 assistant][assistant]. It validates downloaded bytes before
conversion, then reopens and audits the resulting Infernix v3 artifact: one file with
the text model, its vision tower and its DFlash2 drafter.

[target]: https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4/tree/10be8b0abc62ea899ac715f7d9ad29517b203604
[assistant]: https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant/tree/29586efd3008f8df8f0c6fd573ec283e3cd85e43

## Set up

Run from the checked-out Infernix repository. Conversion runs on the CPU; it
does not require a CUDA toolkit or a GPU. Use Python 3.11 or newer with PyTorch
and NumPy. For example, on Linux:

```sh
python3 -m venv .muse-venv
.muse-venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.10.0
.muse-venv/bin/python -m pip install numpy
```

On PowerShell, create the venv with `python3.11 -m venv .muse-venv` (or `py -3.11`) and use
`.\.muse-venv\Scripts\python.exe` instead of `.muse-venv/bin/python`.
The source cache and output must be on filesystems that support hard links
within each directory. On Windows, use a local NTFS volume, not a FAT/exFAT or
network share that cannot create hard links.

Allow at least **45 GiB free** to prepare the artifact on one volume.
The four text shards are about 15.67 GB, the assistant shard is 1.87 GB, and the
vision shard is 1.73 GB, before space for the Infernix artifacts, temporary
files, and dependencies. No Hugging Face account or CLI is required for these public snapshots.

## Prepare

One command builds the artifact. Use the Python from your venv:

```sh
.muse-venv/bin/python -m tools.muse_glimmer.prepare --source-root ./muse-sources --out-dir ./muse-artifacts
```

`--artifact assistant` writes the drafter alone instead, a companion for a model
artifact converted without it (`--spec dflash2 --draft-model FILE`). It reads the
target's pinned config, index and tokenizer assets, not its weights: the drafter
borrows the exact matching target's embedding and output head at runtime. For a model
artifact without vision or without the drafter, use the [converter](weight-conversion.md)
with `--components text`, `text,vision` or `text,dflash2`.

To separate downloads from conversion, or to prepare on a computer with no
network access:

```sh
.muse-venv/bin/python -m tools.muse_glimmer.prepare --source-root ./muse-sources --download-only
.muse-venv/bin/python -m tools.muse_glimmer.prepare --source-root ./muse-sources --out-dir ./muse-artifacts --offline
```

Repeat the same `--artifact` selection in both commands when selecting one. The cache uses revisioned `target-<revision>` and
`assistant-<revision>` subdirectories. You can populate those with existing
original Hugging Face files and use `--offline`; copied Git LFS pointer files
are not weights. For more CPU parallelism, pass `--workers 3`.
`--max-buffered-bytes` limits buffered output for parallel conversion, not
total process memory.

## Resume and receipts

Rerun the same command after interruption. Large downloads resume from
`*.download.part`; a file is published only after exact length and pinned
SHA-256 match. Already present source files are verified instead of replaced.
A wrong file or wrong completed partial is left untouched: move the exact
named file aside and rerun, or use a fresh cache directory. A server or proxy
that refuses the exact HTTPS byte range causes the download to stop, not to
fall back to an unbounded request.

Successful output names are:

- `muse-glimmer-1.5-30b-nvfp4.infernix` (text, vision and the drafter; 19.3 GB)
- `muse-glimmer-1.5-30b-nvfp4-dflash2.infernix` (with `--artifact assistant`: the drafter alone, 1.9 GB)

Each artifact has a `.conversion.json` source and conversion receipt plus a
`.verification.json` with complete output file and conversion-receipt hashes,
and an independent bounded comparison of artifact words with the verified
checkpoint. An existing artifact and receipt are **reopened and verified**,
not regenerated. Keep any continuation files together with the entry and
receipts. A matching output SHA verifies that specific output; UUIDs can differ
between independent conversions of the same weights.

An entry without its conversion report, a leftover continuation without an
entry, or an output that differs from its recorded hashes is refused. Nothing
is silently overwritten. Move the affected output set aside, or select an
empty output directory. If a process was killed and left a
`.muse-glimmer-prepare.lock` in the source or output directory, verify that the
PID recorded there and any child converter have stopped before removing
**only that lock file** and rerunning.

Reopening and hashing can be disk-intensive. The audit verifies binding
structure and samples deterministic rows/scales against the original source;
it does not replace an inference parity test. See
[weight conversion](weight-conversion.md) for direct converter options.

## Run

Muse Glimmer 1.5 needs an SM120 GPU and is tuned on the RTX 5090. The ordinary build runs it; no build option is needed.
On Windows, with the downloaded file (or the one you prepared):

```powershell
$model = '.\Muse-Glimmer-1.5-30B-NVFP4-Infernix.infernix'
infernix $model --spec dflash2 --draft-tokens auto --ngram-draft-tokens auto --prompt 'Explain how a bicycle stays upright.'
infernix-serve $model --spec dflash2 --draft-tokens auto --ngram-draft-tokens auto --vision --max-concurrency 4 --host 127.0.0.1 --port 8080
```

- **Drafter.** `--spec dflash2` (or `auto`) uses the artifact's DFlash2 drafter; `--draft-model FILE` a companion's. A request's output is the same with and without
  it, greedy or sampled; only the speed differs. With `--draft-tokens auto` each round verifies a tree of the drafter's candidates a
  request, as large as its probabilities and the measured round times make worthwhile, and drafts nothing while a plain round is faster.
  Requests with tools get trees too, which makes their replies 7 % (agent turns full of copied text) to 20 % (prose) faster than chains.
  `--draft-tree-nodes N`, a multiple of 4 from 8 to 128, bounds a request's share of a round. `--draft-tokens N`, 1 to 15, verifies a
  chain of N every round instead. The drafter ranks its candidates through a 2-bit copy of the output head, made at startup
  (361 MiB of VRAM); `--no-head-screens` uses the whole head instead.
- **Copied text.** `--ngram-draft-tokens N`, 1 to 127, or `auto` also proposes text the request already contains, such as code
  it is editing, where the last `--ngram-min-match` tokens (12) occurred before. Copies are branches of the same tree. It works with the
  drafter or without it and does not change the output either. File edits decode 1.2 to 4.6 times as fast, long reprints up to
  16 % faster again with copies of 127 tokens instead of 63, other text alike
  ([measurements](ngram.md#automatic-window)). `--spec auto` copies by itself on one to four lanes; with eight requests at once other text
  loses 2.2 %. `--ngram-draft-tokens 0` turns it off. `--ngram-archive-mib` also copies from the session's earlier requests.
- **Requests at once.** `--max-concurrency` takes 1 to 8. The requests share one pool of context memory and the prefix cache
  (`--no-prefix-reuse` turns the cache off; `--host-context-mib` sizes it, from RAM, and takes no 0). The cache keeps prompts and replies: a next turn that sends the last reply back as the
  model wrote it, reasoning included, computes only what is new. A client that leaves the reasoning out has the answer computed
  again, as part of its next prompt.
  After a reply that calls a tool the conversation's state is kept for 30 seconds ahead of everything that waits for nobody
  (`--cache-tool-hold-secs`). A request that waits for its turn has its cached context loaded back into VRAM meanwhile.
- **Context.** Up to 1,048,576 tokens (`--max-context`), as far as the GPU's memory allows; `infernix-serve` with
  `--plan -` prints what fits without loading the model.
- **KV cache.** `--kv-dtype int8` is the default. It takes 6,864 bytes a token instead of `bf16`'s 13,312 in the 13 layers
  that see the whole context, and reads long prompts faster: the first token after 32,768 tokens comes after 2.6 s instead
  of 2.8, and after 131,072 tokens 15.4 s instead of 18.2; to 4,096 tokens there is no difference. Decoding is at most 0.5 %
  slower. On 250,718 tokens its perplexity is 0.05 % higher at 4,096 tokens of context and 0.03 % lower at 32,768. The other
  layers' 2,048-token windows stay BF16, 80 MiB a request. `bf16p`, `fp8`, `nvfp4`, `k8v4` and `k4v2` work too and are for
  memory alone: they read prompts and decode more slowly than `bf16`, and `k4v2` raises the perplexity by 0.6 %
  ([measurements](maintainer/muse-glimmer-1.5-bring-up.md#5-measurements)).
- **Less VRAM.** `--vision-offload on` keeps the vision tower in RAM and frees 1.42 GiB; an image of 4,096 tokens then takes
  795 ms to encode instead of 790. `--embedding-host` keeps the token embedding there (0.71 GiB). Neither changes the output.
- **Images and video.** `--vision` loads the artifact's vision tower. Without it, requests with media are refused. A processed image or
  video is kept for later requests, up to `--media-cache-mib` (1,024) in RAM; `--media-live-mib` bounds what all requests hold.
- **Tool calls.** `--tolerant-tool-calls on` also reads calls the model framed badly or the output limit cut
  ([what it reads](serving.md#tool-calls-of-muse-glimmer-15)). Without it they are text.
- **Reasoning.** The model always reasons: its efforts are `low`, `medium`, `high` and `xhigh`. A request's `none` or `minimal`
  runs as `low` and `max` as `xhigh`, and `--no-thinking` means `low` unless the request names an effort. `/v1/decide` reads
  its answer without reasoning.
- **Adapters.** `--lora` applies a PEFT adapter to the attention and MLP projections, the output head and the token embedding
  ([LoRA adapters](lora.md#muse-glimmer-15)),
  and `--ablate` a sidecar that cuts one direction from the layers' outputs ([ablation sidecars](ablate.md)). With
  `--dynamic-ablation on` only the conversations the sidecar's gate selects are cut. They work together
  and with the drafter. For `--dynamic-lora` both artifacts have a published gate, and the
  [README](../README.md#dynamic-ablation) names an adapter for each.
- **Sampling.** Without other settings a request uses the published temperature 1.0, top-p 0.95 and top-k 64.
- **A sooner first token.** With the 4-bit artifact the prompt's last call also verifies the three tokens that open a reply's reasoning (`prompt-headers`), so a client sees
  the first text about 16 ms sooner: a third of the wait of a turn of 200 tokens, 8 % of one of 2,500. Those three and the first visible token are then computed as a prompt is,
  with the release's 4-bit MLP activations where a reply's have 8 bits. Over whole replies that adds 1 % to the distance from Meta's 16-bit model ([figures](maintainer/muse-glimmer-1.5-bring-up.md#52-speed)).
  `--no-fast-path prompt-headers` turns it off; with the 8-bit artifact it runs only where `--fast-path prompt-headers` asks for it.
- **Reproducible output.** A request's output does not depend on the requests beside it, the prefill chunk or drafting.
  By default the attention projections take 4-bit activations in two terms and the output head in three
  ([fast paths](maintainer/model-quality.md#67-fast-path-registry) `attention-a4-residual` and `head-a4-residual-3`), in prompts
  and decoding alike. With INT8 KV, the default, one thing can still change an output: whether the prefix cache held an earlier
  answer that the prompt now contains. Two more fast paths, `prompt-int8-scores` and `prompt-pv8`, compute a prompt's attention
  over the 8-bit history in integers, and decoding does not; and with every `--kv-dtype` replies of the NVFP4 artifact give the MLP more bits
  than prompts do (`reply-mlp-a4-residual`, with `--a16-activations` `reply-mlp-bf16`, [below](#more-precise-activations)). `--no-fast-path free-cache-resume` keeps replies out of the
  cache and removes that as well. A model that reasons again after a thinking budget closed its
  reasoning may, with a drafter, write a few more reasoning tokens before the budget closes it again. `--reproducible` leaves
  all these paths out and closes the budget at the same token with or without a drafter, and then the prefix cache changes
  nothing either. `--lossless` computes every operation exactly and rounds it once
  ([definition](maintainer/lossless-route.md#2c-muse-glimmer-15-operations)): much slower, for text with `--kv-dtype bf16`,
  without a drafter. `--lora` works with it.

## More precise activations

Meta's NVFP4 release runs the MLP, the largest matrices, on 4-bit activations. Infernix does so in prompts and by default gives replies an
8-bit class there, at no measurable cost without the drafter. Two options give prompts more as well, and are off by default:

| | MLP in prompts | MLP in replies | Attention projections | Distance of replies from the BF16 weights (mean KL) | The same most likely token |
|---|---|---|---|---:|---:|
| `--no-fast-path reply-mlp-a4-residual`: the release's | 4 bits | 4 bits | 8-bit class | 0.0306 | 94.5 % |
| default | 4 bits | 8-bit class | 8-bit class | 0.0204 | 95.6 % |
| `--a8-activations` | 8-bit class | 8-bit class | 8-bit class | 0.0192 | 95.7 % |
| `--a16-activations` | 16-bit class | BF16 | 16-bit class | 0.0191 | 95.7 % |
| the same with `--no-fast-path reply-mlp-bf16` | 16-bit class | 16-bit class | 16-bit class | 0.0191 | 95.7 % |
| `--fast-path reply-mlp-bf16` | 4 bits | BF16 | 8-bit class | 0.0204 | 95.5 % |

The output head has a 16-bit class in every row. A prompt's own distance is 0.0302 by default, 0.0192 and 0.0191 with the options.
Longer prompts keep the gain: over prompts of 256 to 3,840 tokens the replies' distance falls from 0.061 to 0.041 by default and 0.040 with
`--a8-activations`, over 8,192 to 32,512 tokens from 0.040 to 0.027 and 0.025.
The classes are two and three 4-bit terms a value; BF16 is the value itself, as the model computes it, on 16-bit tensor cores. The figures are of 300 passages of encyclopedia text, chat, code and reasoning. What is left is
mostly the weights' own four bits, so the 16-bit class gains nothing that they show. The options cost speed mostly in prompts: on an RTX 5090 at its
stock memory clock the first token takes 1.5 times as long with the 8-bit class and twice as long with the 16-bit class up to 32,768 tokens, 1.3
and 1.6 times at 131,072. Replies without a drafter
are as fast by default as on the release's 4 bits. BF16 in the MLP is as fast there, and with the drafter the same rounds give 2 to 4 % fewer tokens a second than by default. A reply
with BF16 in the MLP draws about 50 W more, 512 against 460 W with one request, and is no closer to the BF16 weights that the figures show, so the default stays on the 8-bit class.

A request's output does not depend on other requests, drafting or how its prompt was cut with any of them. Under `--a16-activations`
with `--no-fast-path reply-mlp-bf16` prompts and replies also have the same bits in the MLP; under `--a8-activations` they have the same precision, but a reply's sums run in another order. A saved prefix cache is not read under another setting. `--reproducible` keeps the release's 4 bits everywhere and takes `--a16-activations`, not
`--a8-activations`; `--lossless` takes neither ([measurements](maintainer/muse-glimmer-1.5-bring-up.md#56-more-than-4-bits-in-the-mlp)).

## 8-bit weights

The second form of this model has its text matrices in 8 bits, from the BF16 release, instead of Meta's 4-bit ones. It needs
`windows-2026.12.25` or later. It is for quality
([measurements](maintainer/muse-glimmer-1.5-bring-up.md#55-the-8-bit-weights)):

| | 8-bit | 4-bit (Meta's NVFP4) |
|---|---:|---:|
| Perplexity (the BF16 weights: 5.000) | 5.003 | 5.177 |
| Distance from the BF16 weights (mean KL) | 0.0008 | 0.0475 |
| The same most likely token as BF16 | 99.0 % | 91.9 % |
| Decoding with the drafter, one request | 257 tok/s | 447 tok/s |
| Decoding without it | 57 tok/s | 98 tok/s |
| First token after 32,768 tokens | 5.8 s, or 4.1 s with `--a8-activations` | 2.4 s |
| Longest context with the drafter | 354,497 tokens, or 255,937 with vision | 1,048,576 |

Download it and run it as the other one:

```text
hf download wallawalla47/Muse-Glimmer-1.5-30B-INT8-Infernix Muse-Glimmer-1.5-30B-INT8-Infernix.infernix --local-dir <dir>
```

All its options and answers are as above but for these:

- **Making it yourself.** The text needs the whole BF16 release (59.6 GB). The vision tower and the drafter are those of the NVFP4 release, whose
  `config.json`, `processor_config.json`, index and fifth shard, and assistant repository, suffice. Leave out what you do not need of `vision` and `dflash2`,
  with its source:

  ```sh
  python -m tools.convert --recipe muse_glimmer_1_5_int8 --model BF16_DIR --components text,vision,dflash2 \
    --source vision=NVFP4_DIR --source dflash2=ASSISTANT_DIR --out Muse-Glimmer-1.5-30B-INT8.infernix
  ```

- **Activations.** Every matrix takes its input in 16 bits, in prompts and in decoding alike, and `attention-a4-residual` and
  `head-a4-residual-3` do not apply. `--a8-activations` reads prompts with 8-bit inputs instead: a long prompt 30 % sooner, at a
  distance from BF16 of 0.0022 instead of 0.0008. What is generated is computed as without it. A cached reply then differs from the same text in a prompt, as with `prompt-int8-scores`.
- **Memory.** The token embedding stays in RAM (2.7 GB, pinned), whatever `--embedding-host` says, and with `--vision` the tower
  too unless you give `--vision-offload off`: in VRAM it leaves 34,241 tokens of context.
- **Drafter.** It is the one converted with the artifact: `--draft-model` files are for the NVFP4 weights.

`--chat-template FILE` replaces the artifact's template; the replacement must write Meta's message markers, which the reply is read by.
Loop adapters are not supported. The program names any option it refuses.
