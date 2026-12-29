# Mistral 5 Nano

Mistral 5 Nano (NemoChonk Nano 95B-A7B Preview) is a mixture of experts with 95 billion parameters, about 7 billion of them
active per token, a context of 1,048,576 tokens, and text and image input. Infernix runs it on one 32 GB GPU: the dense layers
and a cache of routed experts sit in VRAM, and all of the experts sit in RAM in Mistral's own MXFP4 format.

The converted artifact is published as
[Mistral-5-Nano-95B-A7B-Infernix](https://huggingface.co/wallawalla47/Mistral-5-Nano-95B-A7B-Infernix), two files of 62.9 GB in
all with the text model, the vision encoder and the MTP drafter:

```text
hf download wallawalla47/Mistral-5-Nano-95B-A7B-Infernix --local-dir <dir>
```

To convert Mistral's checkpoint yourself, see [weight conversion](weight-conversion.md#start-with-an-official-recipe).

## What it needs

- **GPU:** built and tuned on an NVIDIA RTX 5090 (Blackwell, `sm_120a`, 32 GB).
- **RAM:** the experts and the token embedding take 46.1 GiB of page-locked memory, so 64 GB is the practical minimum. With
  less, or with `--expert-ram-mib`, the engine reads part of the experts from the drive, which is slower.
- **Drive:** 62.9 GB, on an NVMe drive.
- **Engine:** `windows-2026.12.21` or later, better `windows-2026.12.25`: it has a fix for a crash while loading this model that one user
  reported ([#120](https://github.com/Wallawalla47/Infernix/issues/120)).

`infernix-serve <model> --plan -` reports what fits on your machine without loading the model.

## Run

```powershell
$model = '.\Mistral-5-Nano-95B-A7B-Infernix-00001-of-00002.infernix'
infernix-serve $model --max-context 262144 --kv-dtype int8
```

These were the fastest settings measured. All but the KV format are the defaults:

- **Weights.** `--weights dense8` runs the large dense matrices in 8 bits. The artifact stores them as published, in 16 bits,
  and the engine converts them while loading.

  | `--weights` | In 8 bits | In 16 bits | Decode, thinking / code | Mean KL from the exact model |
  | --- | --- | --- | ---: | ---: |
  | `dense8` (default) | all large dense matrices | routers and small gates | 380 / 539 tok/s | 0.035 |
  | `mixed8` | attention and feed-forward | recurrent layers, expert in/out projections, output head | 338 / 485 tok/s | 0.031 |
  | `exact` | none | everything, as published | 244 / 366 tok/s | 0.030 |

  The routed experts stay in Mistral's MXFP4 in every set. The exact model is `--lossless`: the published weights with every
  operation rounded once. A lower KL is closer ([quality](#quality)).
- **Drafting.** `--spec auto` drafts with the model's MTP layer on one to four lanes. One request gets two drafts a round and a
  third when the drafter is confident. Rounds of one or two requests also copy up to seven tokens from each one's own text.
  A draft is kept only if it equals
  the model's own choice, so the output is the same as without drafting, greedy or sampled.
- **KV cache.** `--kv-dtype int8`; without it the server keeps 16-bit KV. With INT8, a context of 1,048,576 tokens takes 6.3 GiB. All of the
  [other formats](serving.md) work, and `fp8-blocked` is the format Mistral's engine uses.
- **Sampling.** Requests without settings of their own use Mistral's: temperature 1.0, top-p 1.0 and min-p 0.005.

`--max-concurrency` takes 1 to 8 requests at once. They share one pool of context memory and the prefix cache, which keeps prompts
and, by default, replies: a next turn that sends the last reply back as the model wrote it, reasoning included, computes only what is
new. The model rounds a reply's state differently from a prompt that repeats it, so an output can then depend on what the cache holds.
`--no-fast-path free-cache-resume` keeps prompts alone, as `--reproducible` and `--lossless` do; only with those two does an output
never depend on the cache, since the default prompt kernels round by where a prompt's calls begin. The cache lives in RAM
(`--host-context-mib`, which takes no 0); `--no-prefix-reuse` turns it off.

With Dense8, INT8 KV and the default activation settings, concurrent text prompts with more than 128 uncached
tokens each can share the transfer of an expert from RAM. Each request still uses its own attention, recurrent
state and prefix snapshots. A group can finish sooner, but the first request may wait longer and a reply
already in progress may pause longer. On a two-lane server with one lane idle, Nano can also process two
long sections of the same prompt together and save a reusable snapshot at the end of each. This helps
chats with long system instructions and tool descriptions. Use `--prefill-groups off` to disable both kinds of sharing.
Images, dynamic gates and `--reproducible` stay separate.

## Speed

RTX 5090 on PCIe Gen5 x8, Windows 11, one request, INT8 KV, the settings above (23 December 2026; the long
prompt on 20 December).

| Prompt | First token |
|---|---:|
| 4,096 tokens | 1.55 s |
| 16,384 tokens | 1.54 s |
| 1,039,413 tokens | 6 min 51 s |

| Reply of up to 384 tokens, sampled at Mistral's settings | Decode, 8K context |
|---|---:|
| Text to JSON | 699 tok/s |
| New code | 539 tok/s |
| Summary | 458 tok/s |
| Explanation with thinking | 380 tok/s |

A prompt of 4K tokens takes nearly as long as one of 16K because both bring most of the experts over PCIe once. With
`--max-concurrency 1` a context of 262,144 tokens costs next to nothing until it fills: the KV cache starts small and its memory
holds experts meanwhile. With more requests at once it is all reserved at startup, which took 1.5 to 2.5 % off decode.

The first tokens are the median of three reads after a warm-up; by the fifth read of the same prompt it is 1.34 and 1.44 s. One of three starts was slower: 1.76 and 1.67 s ([all results](maintainer/mistral5_nano-design.md#8-performance)).

## Long contexts

The full context works. In a prompt of 1,039,413 tokens the model found all five codes hidden between 2 % and 97 % of the way
through. The first token took 6 min 51 s and the reply ran at 193 tok/s (one run).

## Reasoning

The model has three reasoning efforts. `reasoning_effort` (or `--reasoning-effort`) `low` and `minimal` mean Low, `medium` and
`high` mean High, the default, and `xhigh` and `max` mean Max. On the server `--reasoning-effort` sets the effort of requests that name
none. The model cannot turn its reasoning off: `none` and `--no-thinking` are refused.

## Images

Add `--vision`. The encoder's weights (3.1 GiB) stay in RAM unless `--vision-offload off` puts them on the GPU. An image is cut
into cells of 28 × 28 pixels, up to 55 on a side, and takes one token a cell plus one a row. Video is not supported.

## Quality

Measured against `--lossless`, the published weights with every operation rounded once, on 28,626 tokens of eight texts: the top
choice differs on 3.5 % of tokens with `dense8`, 3.0 % with `mixed8` and 2.9 % with `exact`. Most of the mean KL comes from one
chat text. Without it the means are 0.0023, 0.0021 and 0.0019. The loss on the texts themselves changed by at most 0.0023 nats a
token in every set.

Beside llama.cpp (BF16 dense weights, the same experts) on 512 tokens of four texts: `dense8` has the exact model's top choice on
498, `mixed8` on 496 and llama.cpp on 497 in batches or 499 one token at a time. llama.cpp's mean KL is lower, 0.009 and 0.013
against 0.020 and 0.022, again mostly from the chat text. I have not compared this model with SGLang.

`--reproducible` gives the same output whatever else the server does, in 16-bit arithmetic without the fast paths.
`--lossless` (text, `--kv-dtype bf16 --spec off`) computes every operation exactly and rounds it once, and is much slower.

## More

- [Every command-line option](cli.md#mistral-5-nano-text-generation), [serving](serving.md), [scoring text](perplexity.md#mistral-5-nano).
- [LoRA adapters](lora.md#mistral-5-nano) in PEFT format, and [ablation sidecars](ablate.md#mistral-5-nano). No sidecar has been
  published for this model yet.
- [The design document](maintainer/mistral5_nano-design.md) says how the implementation is built, what was measured and what was left out.

The model is licensed under the Mistral 5 Ecosystem Open-Weight License, which requires a separate licence from Mistral for
offering the model as a service and for companies with more than 1 billion US dollars of revenue in any 12 months.
