# Qwen4-35B-A3B (`Qwen4MoeForCausalLM`)

Infernix runs Qwen's [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) on one RTX 5090 (32 GB) with every
routed expert resident in VRAM. It converts RadixArk's
[Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) (NVIDIA Model Optimizer NVFP4 experts) into
one `.infernix` file that holds the text model, its MTP drafter, RadixArk's DFlash2 drafter, the vision tower and the
proposal head for `--lm-head-draft`; the FP8 n-gram table of the model's per-layer embeddings lives in its own volume
beside it. The model is the same mathematics as [Qwen3.8-Flash-Next](qwen3_8-flash-next.md) at other widths, so one
implementation (model family `qwen4_exp`) runs both; the 35B's experts fit the card, so they are read in place instead
of through Flash-Next's expert cache.

Generation works through `infernix` and `infernix-serve` with MTP or DFlash2 drafting, one to eight lanes and
`--max-context auto`. This guide is the 35B's own; where it says nothing, the [Flash-Next guide](qwen3_8-flash-next.md)
applies. The implementation is in progress: [what is not supported yet](#not-supported-yet) lists the gaps.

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
  cache: `--max-context auto` with INT8 KV took 518,592 tokens (5.4 GiB) beside them on a headless card.
- **Disk.** 23.8 GB for the Dense8 artifact (25.8 GB exact) and 20.5 GB for the FP8 n-gram volume.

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
  default (4-bit activations are [not available yet](#not-supported-yet)).
- The DFlash2 drafter's MLP is stored in NVFP4 at 16-bit activations and its other projections in Q8; its acceptance is
  within 0.5 % of a Q8 MLP's on four prompts, for a smaller artifact and more VRAM for the KV cache.
- `--proposal` adds the proposal head (`--lm-head-draft`) and `--screen-heads` the 2-bit copies of the LM head and the
  proposal head (143 MB and 75 MB, after every other tensor), which only the screened heads read.
- The first conversion also writes the FP8 n-gram volume (`.ngram`); later ones reuse it (`--ngram-reuse`).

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

One request, greedy, 512 tokens, the Dense8 artifact with its head screens, INT8 KV, RTX 5090, three prompts (a word
problem, Python code, a quadratic), each run twice (2026-12-04):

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
every round. Drafting never changes the output: on both artifacts the drafted runs give the plain runs' text, since
every decode and verification width computes a column alike.

## Routes and precision

- The default route runs the four request-coupling paths Qwen3.8-Flash-Next runs: two-row drafting rounds with
  DFlash2 (`dflash2-pairs`) or MTP (`adaptive-speculation`), preemption under KV pressure, and resuming the prefix
  cache at any position (`free-cache-resume`). They are registered ahead of a quality gate, as Flash-Next's were.
  With them a request's output can depend on the requests beside it. Two DFlash2 lanes finish 27 % sooner. Rounds of
  three or more rows still decode plain. Every kernel runs its exact counterpart: no kernel fast path is qualified at
  this model's widths.
- `--reproducible` turns the four off: a request's output then never depends on the other requests (decoding beside
  others included). A conversation then resumes from the prefix cache only at multiples of the 4,096-token prefill
  chunk.
- `--lossless` computes every operation correctly rounded (text, `--kv-dtype bf16`, no speculation).
- Quality against the bit-exact artifact's lossless route (the perplexity corpus's quick set, 261,161 scored tokens,
  4,096-token windows; 2026-12-04):

  | Artifact and route | Perplexity | KL divergence | Top-1 agreement |
  |---|---|---|---|
  | bit-exact, `--lossless` (the reference) | 4.7157 | – | – |
  | bit-exact, default, `bf16` KV | 4.7195 | 0.0184 | 94.9 % |
  | Dense8, default, `bf16` KV | 4.7177 | 0.0192 | 94.8 % |
  | Dense8, default (and `--reproducible`), `int8` KV | 4.7207 | 0.0193 | 94.8 % |
  | Dense8, `--lossless` | 4.7184 | 0.0176 | 95.1 % |

- `--expert-a4-activations` (the experts' 4-bit activations) is refused: those kernels are not built at 2,048 × 512.
- `--a8-activations` finds no 8-bit route on this model.

## Images and video

The vision tower is in the artifact and stays in VRAM (`--vision-offload auto`); `--vision-offload on` streams it
through the Program's own encode window. A video is sampled at 2 frames a second (4 to 768 frames), and each frame pair
becomes `<t seconds><|vision_start|>...<|vision_end|>` inside the template's own vision pair, as Qwen4's processor does.

## Reasoning and tools

The artifact renders Qwen's compat chat template, which encodes conversations as the release's reference encoder
(`encoding_qwen4.py`) does: the same text and ids for every thinking control, preserved reasoning, tools and tool
results. Reasoning effort maps none to thinking off, minimal and low to low, medium and high to high, and xhigh and max
to xhigh. Tool calls are Qwen3-Coder XML. By default (`--tolerant-tool-calls on`, this model's default for now) they are
read by Infernix's normalizing and recovering parser. `--tolerant-tool-calls off` reads them exactly as the release's
reference parser (`qwen4_detector.py`) does: a value that is not of its property's type stays text, and text after the
first `<tool_call>` that is not a complete call is dropped ([serving](serving.md#openai-chat-completions)).

## Not supported yet

- 4-bit (`--expert-a4-activations`) and 8-bit (`--a8-activations`) expert activations.
- The `screened-lm-head` fast path (the LM head scored from its 2-bit screen in greedy rounds) is not qualified at
  this model's width; `--fast-path screened-lm-head` runs it for measurement only. The proposal head's screen
  (`--screen-heads`) serves MTP with `--lm-head-draft`.
- LoRA adapters, `--dynamic-ablation`, tree verification and GGUF imports.

## Performance

Measured figures are in [Drafting](#drafting); the full battery is still to be run.

## License

Apache 2.0 (the upstream model and RadixArk's quantization).
