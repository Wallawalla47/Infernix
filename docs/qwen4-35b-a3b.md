# Qwen4-35B-A3B (`Qwen4MoeForCausalLM`)

Infernix runs Qwen's [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) on one RTX 5090 (32 GB) with every
routed expert resident in VRAM. It converts RadixArk's
[Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) (NVIDIA Model Optimizer NVFP4 experts) into
one `.infernix` file that holds the text model, its MTP drafter, RadixArk's DFlash2 drafter, the vision tower and the
proposal head for `--lm-head-draft`; the n-gram table of the model's per-layer embeddings lives in its own volume
beside it ([n-gram tables](#n-gram-tables)). The model is the same mathematics as [Qwen3.8-Flash-Next](qwen3_8-flash-next.md) at other widths, so one
implementation (model family `qwen4_exp`) runs both; the 35B's experts fit the card, so they are read in place instead
of through Flash-Next's expert cache.

Generation works through `infernix` and `infernix-serve` with MTP or DFlash2 drafting, one to eight lanes and
`--max-context auto`. This guide is the 35B's own; where it says nothing, the [Flash-Next guide](qwen3_8-flash-next.md)
applies. The implementation is in progress: [what is not supported yet](#not-supported-yet) lists the gaps, and the
[design document](maintainer/qwen4_35b_a3b-design.md) gives the plan, the measurements behind each choice and every
feature's status (§16).

## Model

| | |
|---|---|
| Architecture | `Qwen4MoeForConditionalGeneration` in the checkpoint; the artifact's text model is `Qwen4MoeForCausalLM` (`qwen4_moe_text`), run by the `qwen4_exp` family |
| Layers | 40: 30 Gated DeltaNet (16 key and 32 value heads) and 10 Qwen sparse attention (16 query and 2 KV heads of 256, an indexer selecting the attended blocks) |
| Experts | 256 routed experts a layer of 512, 8 per token, and a shared expert of 512; NVFP4 with 16-bit activations by default |
| Residual | 4 hyper-connection streams of 2,048 (rank 256); per-layer n-gram embeddings (PLE) |
| Hidden size, vocabulary | 2,048; 248,320 |
| Context | 262,144 tokens natively |
| Drafters | MTP (bundled); RadixArk's DFlash2 (5 causal layers, blocks of 8: up to 7 drafts a round), bundled |
| Input | text, images and video |
| License | Apache 2.0 |

## Requirements

- **GPU.** Built and tuned on an RTX 5090 (`sm_120a`, 32 GB).
- **VRAM.** The Dense8 artifact's weights take 19.4 GiB with every routed expert resident. What is left holds the KV
  cache: `--max-context auto` with INT8 KV took 799,552 tokens (8.3 GiB) beside the weights and drafters (the
  bit-exact artifact's 21.4 GiB left 663,168 tokens, 6.9 GiB; 2026-12-04, two lanes, DFlash2 with the proposal head).
- **Disk.** 24.0 GB for the Dense8 artifact (26.0 GB bit-exact), and 20.5 GB for the FP8 n-gram volume or 34.5 GB
  for the BF16 P12 one.

## Convert

```bat
py -3.11 -m tools.convert --model RadixArk-Qwen4-35B-A3B-NVFP4 --recipe qwen4_35b_a3b_nvfp4_dense8 ^
  --components text,vision,mtp,dflash2 --source dflash2=RadixArk-Qwen4-35B-A3B-Dflash2 --proposal --screen-heads ^
  --name Qwen4-35B-A3B-NVFP4-Dense8-Infernix --out Qwen4-35B-A3B-NVFP4-Dense8-Infernix.infernix
```

- `qwen4_35b_a3b_nvfp4_dense8` stores the dense projections in Q8 (W8A16): the GDN input and output projections,
  the QSA output projection, the shared experts, the hyper-connection mixers, the PLE projections, the final mixer
  and the head. The QSA
  query/gate/key/value/indexer group, the router and the embedding stay BF16. `qwen4_35b_a3b_nvfp4` keeps every BF16
  tensor (the bit-exact artifact).
- The routed experts keep RadixArk's NVFP4 words in both. They carry their activation scales; 16-bit activations are the
  default (`--expert-a4-activations` runs prompts W4A4: [Routes and precision](#routes-and-precision)).
- The DFlash2 drafter's MLP is stored in NVFP4 at 16-bit activations and its other projections in Q8; its acceptance is
  within 0.5 % of a Q8 MLP's on four prompts, for a smaller artifact and more VRAM for the KV cache.
- `--proposal` adds the proposal head (`--lm-head-draft`) and `--screen-heads` the 2-bit copies of the LM head and the
  proposal head (143 MB and 75 MB, after every other tensor), which only the screened heads read.
- The first conversion also writes the FP8 n-gram volume (`.ngram`); later ones reuse it (`--ngram-reuse`).

## N-gram tables

The PLE n-gram table (160,003,584 rows of 16 heads' 128 values) is read from a volume in random 4 KiB blocks, given
with `--ngram-volume`; either volume runs either artifact:

| Volume | Rows | Bytes | What it holds |
|---|---|---:|---|
| FP8 (`Qwen4-35B-A3B-NVFP4-Infernix.ngram`) | 128 bytes, 32 a block | 20,480,462,848 | RadixArk's FP8 table (one per-tensor scale), word for word |
| BF16 P12 (`Qwen4-35B-A3B-BF16-P12.ngram`) | 208 bytes, 19 a block | 34,493,411,328 | Qwen's BF16 table, every value bit for bit (12 bits a value plus up to four escapes a row) |

RadixArk's FP8 codes are each value's nearest E4M3 code of v / s in FP32 (checked on 25.6 million values). Infernix's
converter, which follows ModelOpt's rule for NVIDIA's checkpoints (v / s rounded to BF16 first), gives another code for
2.8 % of them, so a conversion from Qwen's BF16 checkpoint writes its own FP8 volume rather than reusing RadixArk's. The
BF16 P12 volume is made from the BF16 checkpoint's table (shards 1-11 and the hash buffers of shard 33):

```bat
py -3.11 -m tools.flash_next.ngram_bf16 --model <Qwen4-35B-A3B BF16 table dir> --out Qwen4-35B-A3B-BF16.ngram
py -3.11 -m tools.flash_next.ngram_p12 --source Qwen4-35B-A3B-BF16.ngram --out Qwen4-35B-A3B-BF16-P12.ngram
py -3.11 -m tools.flash_next.ngram_p12 --source Qwen4-35B-A3B-BF16.ngram --out Qwen4-35B-A3B-BF16-P12.ngram --verify --rows all
```

The two volumes measured the same (2026-12-04): perplexity on the quick set 4.7193 (BF16 P12) against 4.7195 (FP8) on
the bit-exact artifact with BF16 KV, and 4.7186 against 4.7207 on Dense8 with INT8 KV; plain decode 213.0-213.7 tok/s
against 212.8-213.8 on the bit-exact artifact. Drafted decode moved with each table's greedy text, either way by prompt
(Dense8, DFlash2 with the proposal head: 980-984 / 831-834 / 957 tok/s with BF16 P12 against 977-979 / 800-804 /
998-1,000 with FP8). The BF16 P12 rows take 63 % more space and as many reads (one 4 KiB block a row).

## Run

```bat
infernix-serve.exe Qwen4-35B-A3B-NVFP4-Dense8-Infernix.infernix --ngram-volume Qwen4-35B-A3B-NVFP4-Infernix.ngram ^
  --max-context auto --kv-dtype int8 --spec dflash2 --draft-tokens auto --lm-head-draft
```

- `--max-context auto` takes the largest context one request can hold in the free VRAM; the lanes share that pool.
- `--kv-dtype int8` stores the KV cache in 8 bits, about half the memory of `bf16`.
- `--spec dflash2` drafts with the bundled DFlash2 drafter (`--spec auto` takes it too). It reads each of its five
  tapped layers' input as the next layer's attention sees it (the hyper-connection mix); the artifact records that
  (`feature_tap: mixer_input`). `--draft-tokens auto` verifies as many of its 7 drafts as their calibrated
  probabilities make worthwhile; `--lm-head-draft` drafts from the artifact's proposal head (the 131,072 most frequent
  tokens).
- Add `--vision` for images and video.

## Drafting

One request, greedy, 512 tokens, INT8 KV, the FP8 n-gram table, RTX 5090, three prompts (a word problem, Python code,
a quadratic), each run twice (2026-12-04, after the decode-width fix below):

| Artifact | Plain | `--spec dflash2 --draft-tokens auto --lm-head-draft` | Tokens a round |
|---|---|---|---|
| Dense8 | 271.8-273.3 tok/s | 977-979 / 800-804 / 998-1,000 tok/s | 6.31 / 4.69 / 6.23 |
| bit-exact | 212.8-213.8 | 835-853 / 639-640 / 763 | 6.31 / 4.37 / 5.43 |

Earlier that day, before the fix that made every decode and verification width compute a column alike (it also sped
drafted decode by up to 5 %), on Dense8 with its head screens:

| Drafting | Decode tok/s | Tokens a round |
|---|---|---|
| plain | 263-273 | 1 |
| `--spec mtp --draft-tokens auto` | 409-457 | 2.38-2.87 |
| `--spec dflash2 --draft-tokens auto` | 752-911 | 4.41-5.55 |
| `--spec dflash2 --draft-tokens auto --lm-head-draft` | 797-974 | 4.69-6.31 |
| `--spec dflash2 --draft-tokens 7 --lm-head-draft` | 741-961 | 4.78-6.31 |

DFlash2 decodes 1.8-2.2 times as fast as MTP on every prompt, so `--spec auto` takes it. `--lm-head-draft` was
10.8 % faster on the word problem, 2.8 % slower on the code and 1.6 % faster or more on the quadratic (measured with
Flash-Next's draft costs). With this model's own costs (a verified draft about 0.09 of a plain round, against
Flash-Next's 0.31) the automatic length decodes 3.5-9 % faster than with Flash-Next's and 0-8 % faster than 7 drafts
every round. Drafting never changes a request's output while it decodes alone: on both artifacts the drafted runs
give the plain runs' text, since
every decode and verification width computes a column alike.

On Dense8 with its head screens, greedy rounds score the LM head through its 2-bit screen and rescore the closest rows
exactly (the `screened-lm-head` fast path, on by default since 2026-12-05). Against the exact head (INT8 KV, DFlash2
auto with the proposal head, 16 requests of 512 + 256 tokens, two rounds, decode phase): one lane 6.95 s against
7.06-7.07 (-1.5 %), eight lanes 24.86-24.92 against 25.67-25.75 (-3 %), the same tokens in all four runs; sampled
rounds keep the exact head (one, two, four and eight lanes level). The drafter on the full text head (`full-head`, in
place of the proposal head) was mixed in the same runs: one lane greedy 1.5 % slower, two lanes sampled 2 % faster,
four lanes 0.5 % slower, eight level; the proposal head stays.

## Routes and precision

- The default route runs the four request-coupling paths Qwen3.8-Flash-Next runs: two-row drafting rounds with
  DFlash2 (`dflash2-pairs`) or MTP (`adaptive-speculation`), preemption under KV pressure, and resuming the prefix
  cache at any position (`free-cache-resume`). They are registered ahead of a quality gate, as Flash-Next's were.
  With them a request's output can depend on the requests beside it. Two DFlash2 lanes finish 27 % sooner.
- A fifth, `dflash2-rows`, drafts rounds of two to four requests with DFlash2: one proposal for all of them and one
  verify call of at most 8 columns (a ninth column costs about four times another: the calls leave the narrow decode
  routes), the drafts per request chosen each round from their calibrated probabilities against the rounds'
  measured cost, and a plain round where drafting would not pay. Rounds of five or more requests decode plain. A
  round's proposal computes only the drafts its rows can verify (three a row in rounds of two, one in rounds of three
  or four): the drafter is causal within its block, so in exact arithmetic they are the full block's first drafts (at
  two lanes the drafts accepted were identical; at three and four the rounds' widths, which follow measured costs,
  differed slightly). Four lanes then finish 3.6-3.9 % sooner than with the full 7-draft block (sampled 5.63 -> 5.41
  s, greedy 5.52 -> 5.32), three 4.9 % (6.50 -> 6.18) and two 1.3-1.6 % (7.16-7.19 -> 7.08). Against the same build without the path (the full
  block then; Dense8, INT8 KV, 16 requests of 512 + 256 tokens, wall seconds):
  - two lanes: sampled at temperature 1 7.51-7.53 -> 7.13-7.18 s, greedy 7.01-7.02 -> 6.49;
  - three lanes greedy: 7.54-7.55 -> 6.29-6.30;
  - eight lanes sampled: 4.60 -> 4.59-4.61;
  - measured before the startup capture held the rows rounds' graphs (the rows arm captured them at their first use):
    three lanes sampled 7.61-7.65 -> 6.49-6.50, four 6.49-6.51 -> 5.65, four greedy 6.49-6.50 -> 5.55.

  Greedy output equalled plain decode on all 16 measured segments at two, three and four lanes (a request's output can
  still depend on the requests beside it: see the next point).
- Three kernel paths. `router-mma`: a prompt's router on BF16 tensor cores (another FP32 summation order; prompts
  2.5-2.7 % faster). `qsa-prepare-fused`: the QSA decode prepare in one kernel (BF16, INT8, FP8, NVFP4 and K8V4 KV;
  plain decode 1.9 % faster). `q8-dual-int8` (Dense8): the wide Q8 dense projections of prompt calls (the GDN input
  projection, the attention and GDN output projections and the shared expert's gate and up, K at least 2,048 and N at
  least 1,024; Dense8 keeps the QSA input projection in BF16, which takes the BF16 route) on int8 tensor
  cores, each activation held as a 16-bit fixed point per 32 values (two int8 limbs under a power-of-two scale: exact
  for every value within 2^8 of its group's largest) and each group's exact integer sum times its weight scale added in
  FP32, instead of BF16 MMA over weights rounded to BF16. More precise than the route it replaces (RMS error against
  FP64 sums 0.58-0.92x) and prompts 2.4-3.6 % faster (two windows, INT8 KV, 2026-12-05); every prompt call of those projections takes it whatever its
  width, so a prompt's bits do not depend on where its calls start. Prompt experts run 16-bit activations by default on both artifacts (the owner's decisions, 2026-12-05: the
  bit-exact artifact first, then Dense8): every expert of a prompt call on BF16 tensor cores with FP32 sums, one
  arithmetic at every width, so a prompt token's bits depend on neither the chunk width nor the other tokens routed to
  its experts; decode and verification keep the exact 16-bit sums. The 8-bit-class two-term route, `expert-a4-residual`
  (x and h as two NVFP4 terms each, the second holding the first's remainder, on the FP4 tensor cores; experts with at
  most 8 of a call's columns keep 16 bits, so an expert's arithmetic follows its column count: a request-coupling
  path), is `--a8-activations`' (below) and a `--fast-path` opt-in. Dense8 prompts read pp4096 21,840-21,846 tok/s and pp16384 20,971-20,987 with it, against 25,359-25,380 and 24,039-24,047 with the two-term route (-13.9 %, -12.8 %; INT8 KV, DFlash2 auto with the proposal head, 2026-12-05, arms N O A A O N). Decode and verification stay 16-bit on
  every route: measured per layer, 8-bit (18.5 / 28.7 / 71.7 us at 1 / 2 / 8 columns against 18.5 / 26.7 / 63.5) and
  the two-term decode kernels (64-71 % slower than 16-bit on Flash-Next's geometry) were never faster. On the bit-exact
  artifact the two-term route reads pp4096 21,285-21,291 tok/s and pp16384 20,579-20,583 against the default's
  18,734-18,741 and 18,240-18,264 (+13.6 %, +12.8 %; INT8 KV, 2026-12-05, arms D A A D).
- The bit-exact artifact's BF16 projections and hyper-connection mixers run on tensor-core tiles chosen by call width
  (since 2026-12-05; the mixers took the runtime-shape GEMM before, 1,976 us a mix at 4,096 columns against 365):
  its prompts read pp4096 18,734-18,741 tok/s and pp16384 18,240-18,264 against 11,728 and 11,544-11,547 (+59.8 %,
  +58.0 %; INT8 KV). Its mixers' bits changed with it, on the default and reproducible routes alike.
- The Dense8 artifact's 8-bit vocabulary head runs on BF16 tensor cores at every width (since 2026-12-04, on every
  route: other bits than before within the same FP32 bound, a column's bits independent of the call's width), at the
  DRAM floor where the earlier kernels slowed with the columns: DFlash2 rounds 1-2 % faster.
- `--a16-activations` changes nothing on this model: its experts already run 16-bit activations in prompts and
  decode. It refuses a `--fast-path expert-a4-residual` request beside it.
- `--reproducible` turns these paths off: a request's output then never depends on the other requests (decoding beside
  others included). A conversation then resumes from the prefix cache only at multiples of the 4,096-token prefill
  chunk.
- `--lossless` computes every operation correctly rounded (text, `--kv-dtype bf16`, no speculation).
- Quality against the bit-exact artifact's lossless route (the perplexity corpus's quick set, 261,161 scored tokens,
  4,096-token windows; 2026-12-04, before `expert-a4-residual`: the default rows ran 16-bit prompt experts, as
  `--reproducible` did before its BF16 prompt experts of 2026-12-05):

  | Artifact and route | Perplexity | KL divergence | Top-1 agreement |
  |---|---|---|---|
  | bit-exact, `--lossless` (the reference) | 4.7157 | – | – |
  | bit-exact, default, `bf16` KV | 4.7195 | 0.0184 | 94.9 % |
  | Dense8, default, `bf16` KV | 4.7177 | 0.0192 | 94.8 % |
  | Dense8, default (and `--reproducible`), `int8` KV | 4.7207 | 0.0193 | 94.8 % |
  | Dense8, `--lossless` | 4.7184 | 0.0176 | 95.1 % |

- `--expert-a4-activations` (opt-in) runs the routed experts' prompt calls W4A4: x and h quantized to NVFP4 with
  RadixArk's calibrated static input scales, as the checkpoint's ModelOpt export specifies. Decode and verification
  keep the default's 16-bit experts (since 2026-12-05), so the prompt's state comes from W4A4 and the generated
  tokens' experts are the default's. W4A4 in every call was measured first and decoded too little faster to keep
  (decode phase, 16 x (512 + 256) tokens, DFlash2 auto: one lane 0.3-0.6 % slower sampled and level greedy, two lanes
  about 2 % and four about 4 % faster a round). It is lossier than the 16-bit default: each activation keeps a 1-bit
  E2M1 mantissa under its 16-value block's E4M3 scale, and the scales are static and shared by all 256 experts of a
  layer, so an input element above 2,688 times the layer's scale is clipped (about 4.4 to 22 for x across the layers,
  12 to 208 for h). The shared expert stays 16-bit (it is a dense projection). It needs the experts resident in VRAM
  (the default; the offload options refuse it), is not combined with `--lossless --reference`, and has no effect under
  `--lossless`. Its quality has not been measured on this model yet; the arithmetic is qualified kernel by kernel
  against an FP64 oracle. Every expert of a prompt call takes one arithmetic at every width (the block-scaled FP4
  tensor cores' FP32 sums), and the option runs the default's fast paths. On Dense8 its prompt calls also run the wide
  Q8 dense projections on `--a8-activations`' 8-bit route (one int8 code per value, since 2026-12-05), so the 4-bit
  option is never more precise or slower in prompts than the 8-bit one; `--reproducible` keeps them exact, and the
  bit-exact artifact's BF16 dense projections have no 8-bit route. With it (Dense8, INT8 KV, DFlash2 auto, RTX 5090,
  2026-12-05, one build, two runs an arm): prompts pp4096 29,130-29,185 tok/s and pp16384 27,522-27,528, the same as
  with `--a8-activations` added (29,139-29,151 and 27,512-27,547). Before that change, on an earlier build (before the
  hyper-connection prefill change that made Dense8 prompts about 2 % faster), against the 16-bit
  default (Dense8, INT8 KV, DFlash2 auto, RTX 5090, 2026-12-05): prompts pp4096 26,162-26,213 tok/s and pp16384
  24,795-24,821 against 21,822-21,876 and 20,972-20,988 (+20 %, +18 %); with `--a8-activations` too 28,604-28,609 and
  27,007-27,027. Decode runs the default's kernels: eight lanes, which barely draft, read the
  same (decode phase of 16 x (512 + 256) tokens: 25.64-25.82 s against 25.67-25.90 s), and with one or two lanes the
  W4A4 prompt state changes the generated text and with it the drafts' acceptance, at the default's time per step
  (one lane sampled 8.26 s against 8.02-8.05 s, with 220 plain steps against 65: 4.72 against 4.79 ms a step; greedy
  7.13-7.14 against 7.06-7.07 s; two lanes 10.87-10.88 against 11.23-11.24 s).
- `--a8-activations` (opt-in, lossy, never on the reproducible route) takes the 8-bit-class prompt routes. On both
  artifacts: the routed experts' prompt calls on `expert-a4-residual`'s two A4 terms in place of the 16-bit default
  (above). On Dense8 also the wide Q8 dense projections of prompt calls with one int8 code per value under a
  power-of-two scale per 32 values, in place of `q8-dual-int8`'s two (RMS error 2-3.3x the exact route's at the op
  level). On Dense8 its prompts read pp4096 27,672-27,683 tok/s and pp16384 26,121-26,137 against the default's 21,840-21,846 and 20,971-20,987 (+26.7 %, +24.6 %; the same arms). The bit-exact artifact's BF16 dense projections keep their route. On both, an expert-a4-residual
  path already selected keeps its terms; the experts' int8 W4A8 kernels are not faster at this geometry, and decode and
  verification keep their arithmetic.

## Images and video

The vision tower is in the artifact and stays in VRAM (`--vision-offload auto`); `--vision-offload on` streams it
through the Program's own encode window. A video is sampled at 2 frames a second (4 to 768 frames), and each frame pair
becomes `<t seconds><|vision_start|>...<|vision_end|>` inside the template's own vision pair, as Qwen4's processor does.

## Reasoning and tools

The artifact renders Qwen's compat chat template, which encodes conversations as the release's reference encoder
(`encoding_qwen4.py`) does: the same text and ids for every thinking control, preserved reasoning, tools and tool
results. Reasoning effort maps none to thinking off, minimal and low to low, medium and high to high, and xhigh and max
to xhigh. Tool calls are Qwen3-Coder XML, read by Infernix's parser as for the other Qwen models: by default
(`--tolerant-tool-calls on`, this model's default for now) with its normalization and recovery, and with
`--tolerant-tool-calls off` in its strict all-or-nothing form. Where it reads output differently from the release's
reference parser (`qwen4_detector.py`) is listed in [serving](serving.md#openai-chat-completions).

## Ablation sidecars

`--ablate FILE` cuts a direction out of the `attn` and `mlp` lanes of any of the 40 layers (`direction_dim` 2,048)
inside the hyper-connection injects, and `--dynamic-ablation on` applies a sidecar's cut only to the requests its gate
sends to it, read at the end of each user message ([Ablation sidecars](ablate.md#dynamic-ablation)). `tools/ablate`
fits both for this model ([Fitting an ablation sidecar](ablate-fitting.md)); no sidecar has been fitted or published for
it yet.

## Not supported yet

- int8 (W4A8) expert activations: `--a8-activations` gives the experts two A4 terms instead (above).
- The `screened-lm-head` fast path on the bit-exact artifact (its BF16 head, unmeasured); `--fast-path
  screened-lm-head` runs it there for measurement only. The proposal head's screen (`--screen-heads`) serves MTP with
  `--lm-head-draft`.
- LoRA adapters, tree verification and GGUF imports.

## Performance

Measured figures are in [Drafting](#drafting); the full battery is still to be run.

## License

Apache 2.0 (the upstream model and RadixArk's quantization).
