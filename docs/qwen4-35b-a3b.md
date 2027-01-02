# Qwen4-35B-A3B (`Qwen4MoeForCausalLM`)

Infernix runs Qwen's [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) on one RTX 5090 (32 GB) with every
routed expert resident in VRAM. It converts RadixArk's
[Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) (NVIDIA Model Optimizer NVFP4 experts) into
one `.infernix` file that holds the text model, its MTP drafter, RadixArk's DFlash2 drafter, the vision tower and the
proposal head for `--lm-head-draft`; the n-gram table of the model's per-layer embeddings lives in its own volume
beside it ([n-gram tables](#n-gram-tables)). The model is the same mathematics as [Qwen3.8-Flash-Next](qwen3_8-flash-next.md) at other widths, so one
implementation (model family `qwen4`) runs both; the 35B's experts fit the card, so they are read in place instead
of through Flash-Next's expert cache.

Generation works through `infernix` and `infernix-serve` with MTP or DFlash2 drafting, one to eight lanes and
`--max-context auto`. This guide is the 35B's own; where it says nothing, the [Flash-Next guide](qwen3_8-flash-next.md)
applies. The implementation is in progress: [what is not supported yet](#not-supported-yet) lists the gaps, and the
[design document](maintainer/qwen4_35b_a3b-design.md) gives the plan, the measurements behind each choice and every
feature's status (§16).

## Model

| | |
|---|---|
| Architecture | `Qwen4MoeForConditionalGeneration` in the checkpoint; the artifact's text model is `Qwen4MoeForCausalLM` (`qwen4_moe_text`), run by the `qwen4` family |
| Layers | 40: 30 Gated DeltaNet (16 key and 32 value heads) and 10 Qwen sparse attention (16 query and 2 KV heads of 256, an indexer selecting the attended blocks) |
| Experts | 256 routed experts a layer of 512, 8 per token, and a shared expert of 512; NVFP4 with 16-bit activations by default, or Qwen's FP8 in RAM behind a VRAM expert cache ([the FP8 artifact](#experts-in-ram)) |
| Residual | 4 hyper-connection streams of 2,048 (rank 256); per-layer n-gram embeddings (PLE) |
| Hidden size, vocabulary | 2,048; 248,320 |
| Context | 1,048,576 tokens natively (`max_position_embeddings`, plain RoPE: no YaRN factor needed), as far as the KV cache holds them |
| Drafters | MTP (bundled); RadixArk's DFlash2 (5 causal layers, blocks of 8: up to 7 drafts a round), bundled; Tencent's DSpine2 from its own artifact (`--draft-model`, [below](#tencents-dspine2-drafter)) |
| Input | text, images and video |
| License | Apache 2.0 |

## Requirements

- **GPU.** Built and tuned on an RTX 5090 (`sm_120a`, 32 GB).
- **VRAM.** The Dense8 artifact's weights take 19.7 GiB with every routed expert resident, of which 205 MiB are its
  default route's 8-bit attention parent copies (19.5 GiB under `--a16-activations`). They take 20.3 GiB with the bundled drafters
  and the proposal head that `--spec auto --lm-head-draft` loads. The experts stay resident when the free VRAM holds
  them beside the KV cache and the workspace, with half the default prompt chunk if need be, and no offload option is given;
  otherwise the start warns and runs with the experts offloaded instead of refusing (slower: they then
  stream from RAM). What is left holds the KV cache. With INT8 KV,
  `--max-context auto` took (2026-12-06, an RTX 5090 without a display, two lanes, the default 4,096-token prefill
  chunk):
  - 752,320 tokens on Dense8's default route, measured under `--a8-activations`, which is the default since 2026-12-12;
  - 767,040 tokens (8.0 GiB) on the 16-bit class (`--a16-activations`, the default until then);
  - 779,584 with 16-bit prompt experts (`--a16-activations --no-fast-path expert-a4-residual-3`);
  - 760,640 under `--expert-a4-activations`;
  - on the bit-exact artifact (21.7 GiB of weights), 608,960 tokens (6.4 GiB) by default, and 621,504 with 16-bit
    prompt experts.

  `infernix-serve --plan` gave the same 15,104-token gap between Dense8's default (765,760) and `--a16-activations`
  (780,864) on 2026-12-12. The workspace grows with `--prefill-chunk` (about 0.33 MiB a token on the three-term A4
  prompt route), so `--prefill-chunk 16384` left 384,384 tokens on the 16-bit class (bit-exact 225,920). It reads uncached
  prompts of 12,000 to 98,000 tokens 4 to 11 % faster on Dense8 (mostly 4 to 5 %; `--prefill-chunk 8192` 1 to 6 %; one request, INT8 KV,
  2026-12-27), which pays where long prompts matter more than the prefix cache's room. `--plan`
  reports the same context without loading
  ([Sizing a start without loading](serving.md#sizing-a-start-without-loading)). At that context a 740,951-token prompt
  with one fact 30 % of the way in, asked for at its end, was answered correctly (prefill 14.0K tok/s, 2026-12-07).
  With a set `--max-context`, `--kv-capacity auto` (the default) sizes the KV pool the lanes share the same way,
  never below one `--max-context`: lanes that together outgrow it are paused and resumed. At 262,144 tokens and four
  lanes (INT8 KV, `--spec auto --lm-head-draft`, `--vision --vision-offload on`, `--vram-headroom-mib 128
  --vram-past-budget`) it took 734,528 tokens (7.7 GiB, on the 16-bit class, the default then), where four whole contexts (1,048,576 tokens, 11.2 GiB) do not
  fit, and served four requests at once, one with an image (2026-12-11). The pool is sized beside the CUDA graphs' whole
  reserve (688 MiB there), and once the startup capture has made every graph a round replays (86 MiB) it backs what
  that left, keeping 128 MiB and any graphs still to come at first use: 686,848 tokens grew to 734,528. `--plan`
  reports both ends (`kv_tokens`, `kv_tokens_max`); an explicit `--kv-capacity` is allocated as given.
- **RAM (the FP8 artifact).** By default 26.0 GiB for the experts VRAM does not hold and 19.1 GiB for the FP8 n-gram
  table ([experts in RAM](#experts-in-ram)); less with `--expert-ram-mib` or `--ngram-residency volume`.
- **Disk.** 24.0 GB for the Dense8 artifact (26.0 GB bit-exact, 40.1 GB FP8), and 20.5 GB for the FP8 n-gram volume
  or 34.5 GB for the BF16 P12 one.

## Convert

Use the converter's Python 3.11 environment ([weight conversion](weight-conversion.md);
with a python.org installation on Windows the command is `py -3.11`):

```bat
python3.11 -m tools.convert --model RadixArk-Qwen4-35B-A3B-NVFP4 --recipe qwen4_35b_a3b_nvfp4_dense8 ^
  --components text,vision,mtp,dflash2 --source dflash2=RadixArk-Qwen4-35B-A3B-Dflash2 --proposal --screen-heads ^
  --name Qwen4-35B-A3B-NVFP4-Dense8-Infernix --out Qwen4-35B-A3B-NVFP4-Dense8-Infernix.infernix
```

- `qwen4_35b_a3b_nvfp4_dense8` stores the dense projections in Q8 (W8A16): the GDN input and output projections,
  the QSA output projection, the shared experts, the hyper-connection mixers, the PLE projections, the final mixer
  and the head. The QSA
  query/gate/key/value/indexer group, the router and the embedding stay BF16. `qwen4_35b_a3b_nvfp4` keeps every BF16
  tensor (the bit-exact artifact).
- The routed experts keep RadixArk's NVFP4 words in both. They carry their activation scales; decode runs 16-bit activations,
  and prompts take 8-bit-class routes on Dense8 and 16-bit-class ones on the bit-exact artifact by default
  (`--expert-a4-activations` runs prompts W4A4: [Routes and precision](#routes-and-precision)).
- The DFlash2 drafter's MLP is stored in NVFP4 at 16-bit activations and its other projections in Q8; its acceptance is
  within 0.5 % of a Q8 MLP's on four prompts, for a smaller artifact and more VRAM for the KV cache.
- `--proposal` adds the proposal head (`--lm-head-draft`) and `--screen-heads` the 2-bit copies of the LM head and the
  proposal head (143 MB and 75 MB, after every other tensor), which only the screened heads read.
- The first conversion also writes the FP8 n-gram volume (`.ngram`); later ones reuse it (`--ngram-reuse`).
- Qwen republished the MTP drafter on 2026-12-07 (`Update MTP weights (1207)`; every other tensor kept its bytes) and
  RadixArk synced it the same day. Rather than converting again, an artifact converted before then takes the new
  drafter with `--refresh mtp=OLD.infernix` added to its original command (no `--ngram-out`): the MTP drafter's 24
  objects are converted from the updated checkpoint in the same formats and every other object is copied
  ([Weight conversion](weight-conversion.md)). The three published artifacts were refreshed this way.

### NVIDIA's NVFP4 checkpoint

[nvidia/Qwen4-35B-NVFP4](https://huggingface.co/nvidia/Qwen4-35B-NVFP4) (published 2026-12-14) has RadixArk's
tensor names, shapes and ModelOpt quantization config, so the same two recipes convert it (artifacts
`Qwen4-35B-A3B-NVIDIA-NVFP4-Infernix` and `-NVIDIA-NVFP4-Dense8-Infernix`). Its routed experts are NVIDIA's own
calibration (codes, block scales and input scales differ from RadixArk's; the FP32 multipliers match); its other
tensors (but `mtp.*`, below) and its FP8 n-gram table are RadixArk's byte for byte, so its artifacts bind the existing
FP8 volume with
`--ngram-reuse Qwen4-35B-A3B-NVFP4-Infernix.ngram` rather than writing a second copy. The checkpoint carries the MTP
drafter Qwen published before 2026-12-07; the published artifacts take Qwen's republished one with `--refresh mtp=`
from a source whose index maps the `mtp.*` tensors to Qwen's BF16 shards. Against Qwen's FP8 model computed losslessly
(the README's WikiText-2 measure), NVIDIA's experts read 0.7-2.5 % higher KL than RadixArk's on the same routes.

### QUASAR's NVFP4 checkpoint

```bat
python3.11 -m tools.convert --model Qwen4-35B-A3B-QUASAR-NVFP4 --recipe qwen4_35b_a3b_nvfp4 ^
  --components text,vision,mtp,dflash2 --source dflash2=RadixArk-Qwen4-35B-A3B-Dflash2 --proposal --screen-heads ^
  --ngram-reuse Qwen4-35B-A3B-NVFP4-Infernix.ngram ^
  --name Qwen4-35B-A3B-QUASAR-NVFP4-Infernix --out Qwen4-35B-A3B-QUASAR-NVFP4-Infernix.infernix
```

[QUASAR-QAT/Qwen4-35B-A3B-QUASAR-NVFP4](https://huggingface.co/QUASAR-QAT/Qwen4-35B-A3B-QUASAR-NVFP4) (revision
`f4b982a6`) has RadixArk's layout with routed experts from quantization-aware training. Its other weights are RadixArk's
and NVIDIA's (every other object of the text model and vision tower equals the NVIDIA artifact's), it carries Qwen's
MTP drafter of 2026-12-07, and its n-gram table equals the published FP8 volume in all 160,003,584 rows, so the
artifact binds that volume.

- The experts keep their NVFP4 codes and block scales. The file is in `compressed-tensors`' format, whose per-matrix
  scales divide; the artifact stores the multiplier, the FP32 value nearest to 1/g, and 1/multiplier gives back g for
  all 30,720 matrices, so nothing is lost.
- **Activation scales.** QUASAR gives each expert its own input scales (132 to 198 different values among a layer's 256
  gate scales), where RadixArk and NVIDIA give a layer one. The engine quantizes each prompt column at the scale of
  every expert it goes to.
- **Precision** as with NVIDIA's weights: prompts take 16-bit activations as stored and 8-bit ones with `--weights
  dense8`; `--expert-a4-activations` runs them with the 4-bit inputs the checkpoint is published for. Replies run BF16
  activations under every option.
- **Against NVIDIA's artifact** (2027-01-02, INT8 KV, RTX 5090 with memory at 13,801 MHz). KL and top-1 agreement from
  Qwen's BF16 release computed in FP32 by Hugging Face Transformers, over 72,165 tokens of WikiText, chat, code and
  reasoning; prompt speed at 16,384 tokens:

  | Prompt activations | QUASAR: KL, top-1, tok/s | NVIDIA: KL, top-1, tok/s |
  |---|---|---|
  | 16-bit (default) | 0.0530, 93.27 %, 24,370 | 0.0515, 93.75 %, 24,355 |
  | 8-bit (`--a8-activations`) | 0.0533, 93.32 %, 25,667 | 0.0514, 93.73 %, 25,648 |
  | 4-bit (`--expert-a4-activations`) | 0.0761, 92.06 %, 27,452 | 0.0792, 92.17 %, 27,595 |

  QUASAR's training pays with 4-bit inputs only, where it lies 4 to 6 % closer to Qwen's model than NVIDIA's; with 8 or
  16 bits it lies 3 to 4 % further on these texts and about level on passages of 4,096 tokens. The two read prompts
  equally fast. The card's larger margins are against other checkpoints, with 4-bit inputs in replies too, and on chat
  largely on the user's own messages ([design](maintainer/qwen4_35b_a3b-design.md#94-moe-d3)). With `--weights dense8`
  (8-bit prompts by default) it reads 16,384-token prompts at 33,356 tok/s, NVIDIA's Dense8 artifact at 33,362, with KL
  0.0563 and top-1 93.25 % against 0.0548 and 93.50 %.

### The FP8 artifact (Qwen's official FP8 checkpoint)

```bat
python3.11 -m tools.convert --model Qwen4-35B-A3B-FP8 --recipe qwen4_35b_a3b_fp8 ^
  --components text,vision,mtp,dflash2 --source dflash2=RadixArk-Qwen4-35B-A3B-Dflash2 --proposal --screen-heads ^
  --name Qwen4-35B-A3B-FP8-Infernix --out Qwen4-35B-A3B-FP8-Infernix.infernix ^
  --ngram-out Qwen4-35B-A3B-FP8-Infernix.ngram
```

- `qwen4_35b_a3b_fp8` converts [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) bit-exact: the
  routed experts keep their E4M3FN codes and 128 x 128 tile scales (`fp8_e4m3fn_b128`, run with 16-bit activations,
  [their sums](#routes-and-precision) by route), and every BF16 tensor keeps its dtype. The checkpoint stores the tile scales as F32 values that are all
  BF16 values; the import takes each as its BF16 word and refuses any that is not.
- Only the drafters are re-quantized, as in the RadixArk artifacts: the MTP drafter's experts in Q4 and its
  projections in Q8, and RadixArk's DFlash2 drafter with its MLP in NVFP4 and its other projections in Q8.
- The 30 GiB of FP8 experts do not fit a 32 GB card beside the rest of the model, so they stay in RAM (or on the SSD)
  behind a VRAM expert cache, as [Qwen3.8-Flash-Next's](qwen3_8-flash-next.md) do ([experts in RAM](#experts-in-ram)).
- 40.1 GB in two files (`python3.11 -m tools.artifact.rename Qwen4-35B-A3B-FP8-Infernix.infernix
  Qwen4-35B-A3B-FP8-Infernix.infernix --numbered` names them `-00001-of-00002` and `-00002-of-00002`), plus its 20.5 GB
  n-gram volume.
  `tools.flash_next.verify_artifact` checks a conversion word for word against the checkpoint: all 10,240 experts,
  1,469 tensors and 160,003,584 n-gram rows matched (2026-12-05).

### Unbound v2.0

[Qwen4-35B-A3B-Unbound by nokeep](https://nokeep.ai) uses the same 35B architecture.
Start both conversions from the [v2.0 BF16 checkpoint](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound/tree/0da84d87f50cf834a8bcec7496d6b5f0ebed5306),
including `tokenizer-compat/`. Keep [RadixArk's DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8)
in its own directory. The NVFP4 recipe also reads the 30,720 routed expert `input_scale` scalars from
[nokeep's matching NVFP4 export](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-NVFP4/tree/c80ef73e93444ba26afbda5a25b99cff0420bc59).
Give `calibration` that checkpoint or a safetensors file containing those FP32 scalars under their original names.

```bat
hf download Wallawalla47/Qwen4-35B-A3B-NVFP4-Infernix Qwen4-35B-A3B-BF16-P12.ngram --local-dir .
python3.11 -m tools.convert --model Qwen4-35B-A3B-Unbound --recipe qwen4_35b_a3b_bf16_to_nvfp4 ^
  --source calibration=Qwen4-35B-A3B-Unbound-NVFP4 --ngram-reuse Qwen4-35B-A3B-BF16-P12.ngram ^
  --components text,vision,mtp,dflash2 --source dflash2=Qwen4-35B-A3B-Dflash2 --proposal --screen-heads ^
  --name Qwen4-35B-A3B-Unbound-NVFP4-Infernix --out Qwen4-35B-A3B-Unbound-NVFP4-Infernix.infernix
python3.11 -m tools.convert --model Qwen4-35B-A3B-Unbound --recipe qwen4_35b_a3b_bf16_to_fp8 ^
  --ngram-reuse Qwen4-35B-A3B-BF16-P12.ngram ^
  --components text,vision,mtp,dflash2 --source dflash2=Qwen4-35B-A3B-Dflash2 --proposal --screen-heads ^
  --name Qwen4-35B-A3B-Unbound-FP8-Infernix --out Qwen4-35B-A3B-Unbound-FP8-Infernix.infernix
python3.11 -m tools.artifact.rename Qwen4-35B-A3B-Unbound-FP8-Infernix.infernix Qwen4-35B-A3B-Unbound-FP8-Infernix.infernix --numbered
```

Both recipes keep the dense weights and vision tower at source precision. They use the same MTP,
DFlash2, proposal and screen formats as the stock conversions. The separate BF16 P12 table preserves
the original PLE values. Both smaller FP8 tables also work with an explicit `--ngram-volume`.

| Artifact | Routed expert conversion | Default at load |
|---|---|---|
| [NVFP4](../model-cards/Qwen4-35B-A3B-Unbound-NVFP4-Infernix/README.md) | Each gate, up and down matrix has an FP32 multiplier of max absolute weight divided by 1792. Each 16-weight group uses the E4M3 scale minimizing squared error for that multiplier. The calibration enables optional `--expert-a4-activations`. | `--weights dense8` |
| [FP8](../model-cards/Qwen4-35B-A3B-Unbound-FP8-Infernix/README.md) | Each 128 × 128 tile uses E4M3FN codes and the best of 128 consecutive BF16 scales by squared error, starting at the rounded maximum absolute weight divided by 448. | `--weights exact` |

Override either default with `--weights dense8` or `--weights exact`. Exact keeps the stored dense
weights. Both choices retain the quantized experts. Lossless execution always uses Exact.
Keep the upstream NOTICE with redistributions. The fine-tune can answer requests that stock Qwen4 declines.

### Dense8 at load (`--weights dense8`)

The FP8 and bit-exact artifacts keep the layers beside the routed experts in the 16 bits Qwen released them in, for the
answers closest to Qwen's model. `--weights dense8` runs a Dense8 version of the same file: while it loads, the engine
converts those layers to 8 bits and frees the 16-bit copies. Decode reads them whole in every round, so rounds take less
time, and the VRAM they leave goes to the expert cache or the KV cache. The answers are slightly less exact.
The stock artifacts default to `--weights exact`. [Unbound NVFP4](#unbound-v20) selects Dense8 automatically.

- Converted: the matrices a Dense8 artifact stores in Q8 (above), in the converter's own rounding, and the QSA input group,
  which a Dense8 artifact keeps in BF16 and reads through an 8-bit copy. The bit-exact artifact's converted matrices
  are the words of the Dense8 artifact made from the same checkpoint; its QSA input group may round a few values another
  way than that artifact's copy. The GDN control projections, the router and the embedding stay BF16, and the
  routed experts, the drafters and the n-gram table are untouched. The matrices take 3.3 GiB in BF16 and 1.8 GiB in Q8, and
  the head 0.95 and 0.50 GiB; without the option most of them are packed without loss to about 12 bits a value.
- What it costs on the FP8 artifact: mean KL divergence from Qwen's BF16 model rises from 0.0238 to 0.0255 in decode (+0.0017,
  95 % interval 0.0010 to 0.0024; the same top token at 95.7 % of positions against 95.8 %). Basalt 0.11.0's 8-bit pack, whose
  dense layers are 8-bit too, measures 0.0268 there. (283 texts of 512 tokens: WikiText, chat, code and reasoning, the mean of
  the four kinds; INT8 KV, one request with DFlash2, 2026-12-25.)
- What it brings on the FP8 artifact (without copies of repeated text, else at its defaults, INT8 KV, DFlash2, RTX 5090, 2026-12-26): 577 -> 741 tok/s with one
  request over conversation, JSON, prose and edits of files (+22 to +30 % by kind), 595 -> 705 with two; the first token of
  uncached prompts of 12,000 to 98,000 tokens 9 to 11 % sooner (2026-12-27); about 630 more experts in VRAM.
- The routes are a Dense8 artifact's. On the bit-exact artifact that includes its 8-bit-class prompt activations by
  default (`--a16-activations` keeps the 16-bit class); the FP8 artifact keeps its own, 16-bit ones.
- `--reproducible` takes it (the conversion is the same at every start). `--lossless` refuses it, and so does an artifact
  whose dense layers are neither BF16 nor Q8. On a Dense8 artifact it changes nothing. A saved prefix cache is not shared
  between a start with the option and one without.
- The launcher offers it as **Dense layers** in the model's launch parameters; `infernix-perplexity` and `infernix-certify`
  take the option too, and `infernix_bench` as `--weight-set`.

## N-gram tables

The PLE n-gram table (160,003,584 rows of 16 heads' 128 values) is read from a volume in random 4 KiB blocks, given
with `--ngram-volume`; any of the volumes runs any of the artifacts:

| Volume | Rows | Bytes | What it holds |
|---|---|---:|---|
| FP8 (`Qwen4-35B-A3B-NVFP4-Infernix.ngram`) | 128 bytes, 32 a block | 20,480,462,848 | RadixArk's FP8 table (one per-tensor scale), word for word |
| BF16 P12 (`Qwen4-35B-A3B-BF16-P12.ngram`) | 208 bytes, 19 a block | 34,493,411,328 | Qwen's BF16 table, every value bit for bit (12 bits a value plus up to four escapes a row) |
| Qwen FP8 (`Qwen4-35B-A3B-FP8-Infernix.ngram`) | 128 bytes, 32 a block | 20,480,462,848 | Qwen's official FP8 table (one per-tensor BF16 scale), word for word; the FP8 artifact's own |

RadixArk's FP8 codes are each value's nearest E4M3 code of v / s in FP32 (checked on 25.6 million values). Infernix's
converter, which follows ModelOpt's rule for NVIDIA's checkpoints (v / s rounded to BF16 first), gives another code for
2.8 % of them, so a conversion from Qwen's BF16 checkpoint writes its own FP8 volume rather than reusing RadixArk's. The
BF16 P12 volume is made from the BF16 checkpoint's table (shards 1-11 and the hash buffers of shard 33):

```bat
python3.11 -m tools.flash_next.ngram_bf16 --model <Qwen4-35B-A3B BF16 table dir> --out Qwen4-35B-A3B-BF16.ngram
python3.11 -m tools.flash_next.ngram_p12 --source Qwen4-35B-A3B-BF16.ngram --source-width 128 --out Qwen4-35B-A3B-BF16-P12.ngram
python3.11 -m tools.flash_next.ngram_p12 --source Qwen4-35B-A3B-BF16.ngram --source-width 128 --out Qwen4-35B-A3B-BF16-P12.ngram --verify --rows all
```

The two volumes measured the same (2026-12-04): perplexity on the quick set 4.7193 (BF16 P12) against 4.7195 (FP8) on
the bit-exact artifact with BF16 KV, and 4.7186 against 4.7207 on Dense8 with INT8 KV; plain decode 213.0-213.7 tok/s
against 212.8-213.8 on the bit-exact artifact. Drafted decode moved with each table's greedy text, either way by prompt
(Dense8, DFlash2 with the proposal head: 980-984 / 831-834 / 957 tok/s with BF16 P12 against 977-979 / 800-804 /
998-1,000 with FP8). The BF16 P12 rows take 63 % more space and as many reads (one 4 KiB block a row).

On Windows and WSL2 the GPU waits at most 1 s for the host to publish n-gram rows, including during plain
decode with `--spec off`. If it times out, the Engine fails the affected work and clears the prefix
cache once the host read returns. The drive can take longer to respond. A long prompt call on a drive
too slow for that wait reads its rows before the GPU starts it. See
[diagnosing slow n-gram reads](qwen3_8-flash-next.md#diagnosing-slow-n-gram-reads) for logging options.

## Run

```bat
infernix-serve.exe Qwen4-35B-A3B-NVFP4-Dense8-Infernix.infernix --ngram-volume Qwen4-35B-A3B-NVFP4-Infernix.ngram ^
  --max-context auto --kv-dtype int8 --spec dflash2 --draft-tokens auto --lm-head-draft --ngram-draft-tokens auto
```

- `--max-context auto` takes the largest context one request can hold in the free VRAM; the lanes share that pool.
  Where other programs hold so much of the card that fewer than 32,768 tokens would fit beside the experts, the experts go to RAM
  instead, with a context of 262,144 tokens, and the log says so; if they do not fit there either, the start keeps the small context.
  Measured on 2026-12-27 on an RTX 5090 with the VRAM of a 24 GB card left to it (`--vram-headroom-mib 8443`, one request, INT8 KV, `--spec auto`,
  Dense8): with the experts in VRAM `--max-context auto` gives 56,512 tokens and prompts are read 2,048 tokens at a time; conversations, essays
  and JSON lists decode 22 to 54 % faster than with the experts in RAM (18 GiB, 16.8 GiB of them cached in VRAM), edits of a file 1.4 to 2.7 times
  as fast, since the copies are longer there. The first token of a 12,000-token prompt comes 10 % later. A card that really has 24 GB was not tried.
- `--kv-dtype int8` stores the KV cache in 8 bits, about half the memory of `bf16`.
- `--max-concurrency` is 1 unless given. For agents that start subagents take 4: in an agent replay (three sessions at once and eleven subagents, 130 requests, two
  seeds; Dense8, 160,000 tokens of context, RTX 5090, 2026-12-26) the first token came after 0.23 s on average with four lanes and
  0.42 s with two (the median 0.09 and 0.13 s), as fewer requests wait for a lane. A reply is written more slowly beside others: 426
  against 508 tok/s. From its request to its end one took 1.9 against 2.1 s.
- `--spec dflash2` drafts with the bundled DFlash2 drafter (`--spec auto` takes it too). It reads each of its five
  tapped layers' input as the next layer's attention sees it (the hyper-connection mix); the artifact records that
  (`feature_tap: mixer_input`). `--draft-tokens auto` verifies as many of its 7 drafts as their calibrated
  probabilities make worthwhile; `--lm-head-draft` drafts from the artifact's proposal head (the 131,072 most frequent
  tokens), which a start that drafts also takes without it (`--no-lm-head-draft`: the full head).
- `--ngram-draft-tokens auto` also verifies copies of earlier text, which a named `--spec` leaves off.
- Add `--vision` for images and video.

## Experts in RAM

The FP8 artifact's routed experts (10,240 records of 3.0 MiB) are offloaded as Qwen3.8-Flash-Next's: VRAM holds an
expert cache, RAM holds the experts it does not, and a round that routes an expert in neither reads it from the
artifact (the [SSD expert tier](qwen3_8-flash-next.md#ssd-expert-tier)). Decode and verification serve VRAM misses
on the CPU expert engine; prompts stream the experts they need over the link.

```bat
infernix-serve.exe Qwen4-35B-A3B-FP8-Infernix-00001-of-00002.infernix --ngram-volume Qwen4-35B-A3B-FP8-Infernix.ngram ^
  --max-context 262144 --kv-dtype int8 --spec auto --draft-tokens auto --lm-head-draft
```

Every expert-offload option of the Flash-Next guide applies, with the same defaults:

- `--expert-ram-layout exclusive` keeps in RAM only the experts VRAM does not hold, plus copies of the ones a prefill borrows
  from VRAM; `full` keeps a RAM copy of every expert (31.1 GiB with the page-locking overhead), which decode's fastest form
  needs (`expert-fp8-decode`, [below](#routes-and-precision)). Without the option the engine takes `full` where RAM holds it
  beside the n-gram table and the prefix cache, else `exclusive`. With `--reproducible` outputs are the same bits in both.
- `--expert-ram-mib N` caps the experts' RAM; the rest are read from the artifact when used.
- `--ngram-residency auto|ram|volume` places the n-gram table, as on Flash-Next: `auto` takes it into RAM while the
  experts keep their planned RAM beside it.
- `--vision-offload auto` is on: the tower stays in pinned RAM and the expert cache lends its encode window. With
  `--vision` that left the cache 8,695 frames against 8,412 with the tower in VRAM (0.84 GiB), and the answers matched.
- `--max-context` is fixed at startup. The launcher's default is 262,144, as Flash-Next's; any number up to the
  model's 1,048,576 starts (`--max-context auto` is refused: the KV cache would take the expert cache's VRAM).
  `--kv-capacity auto` takes all of it. The KV cache grows into the expert cache's frames as contexts need it: at
  262,144 with `--spec auto`, a short greedy request held 64 of the 4,096 KV pages beside 8,499 expert frames, and gave
  the same tokens as plain decoding in a 4,096-token context. At 1,048,576 (two lanes, INT8 KV, 2026-12-07) the start
  kept 8,256 expert frames (24.2 GiB) and a KV cache that grows to 21.9 GiB, and a prompt with one fact 30 % of the way
  in, asked for at its end, was answered correctly at 440,162 tokens (prefill 13.3K tok/s, then decode 154 tok/s with
  76 % of decode's experts in VRAM) and at 1,020,087 (prefill 10.1K tok/s, decode 108 tok/s, 59 %).
- The engine saves the expert cache's state to `<artifact>.expert-state` and warm-starts from it. Without a saved
  state it fills VRAM in the 35B's built-in calibrated expert order. That order was ranked from the routes of 32
  requests, run plain, with MTP and with DFlash2: the 18 task fixtures and 14 agent turns of
  `tools.expert_cache_replay.collect_traces`. Rounds of at most 64 columns were counted (decode, verification and
  narrow prompt chunks), and each request was weighed equally. On a first request after a fresh start it decoded
  46-97 % faster than an empty cache (below).

On a 96 GB machine with 71 GiB free, the default plan took 26.0 GiB for the experts (8,400 in RAM; the other 1,840 in
the artifact until VRAM holds them), the FP8 n-gram table in RAM (19.1 GiB) and left 25.9 GiB free (2026-12-05).

The built-in order against an empty cache, on a first request (each run a fresh process without a saved state, so
the cache starts with the order's 4,241-4,347 highest-ranked experts or empty), greedy, 512 tokens, INT8 KV, two
prompts that were not among the traced requests (a C++ task and a probability question), each arm run twice
(2026-12-05):

| Prompt | Drafting | Built-in order | Empty cache |
|---|---|---|---|
| C++ | plain | 172.8-173.4 tok/s (97.5 % VRAM hits) | 117.9-118.8 tok/s (91.4 %) |
| C++ | DFlash2, `--draft-tokens auto` | 294.9-296.8 (96.9 %) | 177.2-177.3 (91.4 %) |
| probability | plain | 171.9-172.2 (97.1 %) | 116.1-116.7 (91.5 %) |
| probability | DFlash2, `--draft-tokens auto` | 405.0-405.9 (95.8 %) | 204.6-206.4 (89.4 %) |

A later start reads the saved state instead, which follows the requests the server has run.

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
every round. On both artifacts these drafted runs gave the plain runs' text. That does not hold for every request on the
default route: a round of more than 8 columns runs other attention kernels, so a greedy reply can part from plain
decoding's at a near-tie, and because the width follows measured times, from its own in another run (2027-01-01,
DFlash2: 1 to 4 of 24 greedy replies between two runs of a server; MTP: none). `--reproducible` always gives the same
output.

The MTP figures above are the MTP drafter as first published. With Qwen's republished MTP heads (2026-12-07, see
[Convert](#convert)), on release windows-2026.12.07 (2026-12-08, the same prompts and settings, each run twice; Dense8
and bit-exact with the n-gram tables above, FP8 with its FP8 table and the CLI's default expert placement, its first
run after the update relearning the expert cache at 224 tok/s and left out):

| Artifact | `--spec mtp --draft-tokens auto` | Tokens a round | `--spec dflash2 --draft-tokens auto --lm-head-draft` |
|---|---|---|---|
| Dense8 | 557-657 tok/s | 3.36-4.96 | 926-1,200 tok/s |
| bit-exact | 405-481 | 3.19-4.73 | 764-918 |
| FP8 | 286-351 | 3.38-4.55 | 433-577 |

On Dense8 the new heads accept 3.36-4.96 tokens a round where the old ones accepted 2.38-2.87 (part of the speed gain
is the decode-width fix). DFlash2 still decodes 1.5-2.3 times as fast as MTP on every prompt and artifact, so
`--spec auto` keeps taking it. Continuing reference text and code (16 passages of 512 + 256 tokens) the two are
closer: at one request DFlash2 is within 3 % of MTP greedy, 4-5 % faster sampled on the NVFP4 artifacts and 3 %
slower sampled on FP8. Since 2026-12-08 MTP drafts for two or more requests at a time too (the `mtp-rows` fast path, [Routes and
precision](#routes-and-precision)), where it used to decode plain from three requests on: against DFlash2 it is 2-6 %
faster greedy at two to four requests on the NVFP4 artifacts and level on FP8, and sampled 3-6 % slower at two and
within 2 % from three; at eight both decode plain on the NVFP4 artifacts and draft level on FP8. MTP's draft cut now
uses rates refitted to the new heads, which Qwen3.8-Flash-Next's heads match: up to 4 % faster at one request, and on
text it was not fitted to 1-2 % greedy (level sampled) on this model and 3 % on Flash-Next. A `--spec-min-p` cut on
DFlash2 gave no gain
([measurements](maintainer/qwen4_35b_a3b-design.md#121-the-optimised-auto-configuration-r14-the-fastest-toks)).

Every token that a reply can take is computed with the output head itself. On the bit-exact artifact, whose head has
16 bits, a round first bounds every logit with a 5-bit copy of the head and leaves out only the tokens that no draw
can reach; a few hundred of the 248,320 are left to compute as a rule. Replies are the whole head's token for token,
on every route ([evidence](maintainer/model-quality.md#67-fast-path-registry)). That takes 3.2 % off a round (4.97
against 5.14 ms, one request, INT8 KV, RTX 5090) and 350 MB of VRAM; `--no-head-screens` leaves the copy out. Dense8's
and the FP8 artifact's rounds were no faster with it and compute the whole head. The drafter on the full text head
(`full-head`, in place of the proposal head) was mixed on Dense8: one lane greedy 1.5 % slower, two lanes sampled 2 %
faster, four lanes 0.5 % slower, eight level; the proposal head stays.

The proposal head's screen (`--screen-heads`) serves MTP with `--lm-head-draft`.

With the experts in VRAM (the NVFP4 artifacts) and `--draft-tokens auto`, two to eight requests that decode at once
share *packed* rounds since 2026-12-23: a round verifies up to 16 tokens in all, and each request takes as many of its
own drafts as are worth verifying, so a request that is easy to predict uses the places a harder one leaves free. Against
the engine before, which gave every request of a round the same number of drafts, served on Dense8 (INT8 KV, ten prompts,
half the replies greedy and half drawn at temperature 0.7, two servers an arm, A B B A, RTX 5090):

| Requests at once | One number for all | Packed | | A reply's time | In a batch: a reply's | the batch's |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 1,131 tok/s | 1,146 tok/s | +1.4 % | -1.4 % | -2.5 % | -0.1 % |
| 3 | 1,278 tok/s | 1,311 tok/s | +2.6 % | -3.5 % | -12.3 % | -5.5 % |
| 4 | 1,441 tok/s | 1,528 tok/s | +6.0 % | -5.5 % | -10.4 % | -0.4 % |
| 6 | 1,486 tok/s | 1,682 tok/s | +13.2 % | -13.3 % | -20.0 % | -6.2 % |
| 8 | 1,658 tok/s | 1,722 tok/s | +3.8 % | -7.5 % | -10.0 % | +1.4 % |

The rates and the first times are under continuous load (as many clients, each asking again once it is answered), the last
two columns batches of as many requests; times are means over the replies. Requests that are easy to predict gain most:
beside two to seven others JSON, code and lists decoded 20 to 150 % faster, free prose between 8 % faster and 21 % slower,
the slow end beside five and seven others. A batch ends with its slowest reply, so as a whole it gains little. One request
alone is unchanged. The bit-exact artifact takes the same rounds; it was not timed.

On the FP8 artifact (experts in RAM; the Run command of [Experts in RAM](#experts-in-ram), INT8 KV, its own FP8
n-gram volume, `--draft-tokens auto` and the proposal head), 16 segments of 512 prompt + 256 new tokens of English
text and Infernix code, sampled at temperature 1, each run a fresh process starting from the built-in expert order,
two runs an arm (wall-clock throughput, 2026-12-05). The drafters, measured before `dflash2-rows` reached this
artifact (rounds of three or more requests then decoded plain):

| Lanes | DFlash2 (`--spec auto`) | MTP | DFlash2, 7 drafts a round | Plain (greedy) |
|---:|---|---|---|---|
| 1 | 249.7-251.7 tok/s (2.06 tokens a round) | 225.1-225.7 (1.82-1.83) | 213.2-213.5 (2.56) | 164.2-164.6 |
| 2 | 331.7-332.9 (1.83) | 311.8-313.1 (1.57) | | |
| 4 | 346.7-347.5 | 345.4-345.5 | | |
| 8 | 420.1-421.0 | 413.3-414.0 | | |

DFlash2 was faster than MTP in every pair of runs: 10.6-11.8 % at one lane, 5.9-6.8 % at two, 0.3-0.6 % at four and
1.5-1.9 % at eight, so `--spec auto` takes it here too. MTP's expert pool leaves the expert cache 100 fewer frames
(8,327 against 8,427 at four lanes, 8,227 against 8,317 at eight) and 0.2 points fewer VRAM hits (96.4 % against
96.6 %, 93.7 % against 93.9 %). Every verified draft also routes its own experts, so drafting gains less than with
resident experts (1.52 times plain at one lane, where plain decoding is greedy and the drafted arms sampled).

With `dflash2-rows` on this artifact (since 2026-12-05: rounds of up to seven requests, see
[Routes and precision](#routes-and-precision)) the default decodes, on the same workload (measured 23:20-23:47):

| Lanes | DFlash2 (`--spec auto`) | Against | Time |
|---:|---:|---|---:|
| 1 | 254.7-255.4 tok/s | (one request: no rows rounds) | |
| 2 | 338.9-343.7 | two-row rounds of `dflash2-pairs` | -4.3 % |
| 3 | 373.9-374.3 | plain rounds of three | -17.5 % |
| 4 | 406.6-410.0 | plain rounds of four | -15.8 % |
| 5 | 403.4-403.8 | rows rounds of at most four (plain rounds of five) | -6.0 % |
| 6 | 407.8-408.4 | rows rounds of at most four | -1.6 % |
| 7 | 405.0-408.5 | plain rounds of seven | -0.3 % to -1.3 % |
| 8 | 417.8-418.5 | without `dflash2-rows` (418.3-419.2) | level |

Each comparison ran A B B A on one build. The two-, three- and four-lane comparisons ran earlier that evening
(21:34-22:18, the same rounds of up to four rows on the engine before the latest merge; greedy four lanes -19 %); the
eight-lane runs held rounds of up to six rows (seven rows' drafting, measured at seven lanes in the same window, is
not in them); greedy output at five to seven lanes is not plain decoding's
([Routes and precision](#routes-and-precision)). The one-lane figures differ from the table above with the engine as well (the prompt routes merged
since, which the wall clock includes), not with `dflash2-rows`.

On 2026-12-06 the rounds past 8 columns got their own decode routes: the FP8 experts' narrow kernels take calls of up
to 16 columns, the routers keep their one-row-a-warp mapping, the hyper-connection mix's up kernel widens its
weights once, and the per-layer embedding projection takes tensor-core tiles past 8 columns, prompt chunks included
(a 512-token chunk's call 904 -> 103 us; prefill end to end not measured). That projection's tiles round differently,
so greedy output differs from the engine before (the FP8 artifact's plain decoding on 15 of 16 segments; the
bit-exact artifact runs the same projection, not measured; Dense8 stores it in Q8); the other steps keep every bit.
`--reproducible` takes the same tiles in its prompt chunks, so its prompt bits change too (its outputs not measured);
it stays deterministic and request-invariant, and its decode and verification calls, at most 8 columns a row, keep
theirs. With the exclusive expert layout (RAM holds every expert VRAM does not) the staging also covers the rows rounds' verify calls, which then keep the fork route, and rounds
of eight requests draft. Each step against the one before it on one build (the same workload, wall seconds for the
4,096 tokens, A B B A, temporary switches for the arms):

| Step | Lanes | Before | After | Time |
|---|---:|---:|---:|---:|
| FP8 narrow calls of up to 16 columns (instead of 8) | 5 | 9.92-9.93 s | 9.67 | -2.6 % |
| | 6 | 9.76-9.78 | 9.56-9.59 | -2.0 % |
| | 7 | 9.89-9.90 | 9.52-9.54 | -3.7 % |
| Staging for the rows calls (113 slots instead of 64) | 5 | 9.67-9.71 | 9.71-9.72 | +0.2 % (level) |
| | 6 | 9.56-9.61 | 9.42-9.43 | -1.6 % |
| | 7 | 9.52-9.60 | 9.25-9.26 | -3.2 % |
| | 8 (rounds of eight rows plain) | 9.72-9.73 | 9.56-9.60 | -1.5 % |
| | 1 and 4 requests on eight lanes | 16.26-16.45 / 9.81-9.83 | 16.29-16.31 / 9.78-9.80 | level |
| Rounds of eight requests (129 slots) | 8 | 9.59-9.62 | 8.92-8.97 | -6.9 % |

Eight lanes now decode 456.7-459.2 tok/s (417.8-418.5 the evening before, on the engine of that day: not an A/B).
The arms set the staging by switch (113 and 129 slots); the engine sizes it at top_k x 16 columns, 112 slots at seven
lanes and 128 at eight (this model has no shared expert bank), which fork the same calls: the final build, untimed,
reproduced the eight- and seven-lane arms' rounds and accepted drafts exactly with the same seeds. The eight-lane staging
gain is not explained: 64 slots already hold a plain round of eight requests (8 x 8 jobs), and its 137 drafted
requests as the batch drains, at the seven-lane saving a round (0.6-0.9 ms over 409 rounds), account for at most
0.09-0.12 s of its 0.12-0.17 s. The 16-column narrow calls were measured with 64 staging slots (without the fork),
and the cost check at one and four requests with 113 slots (eight lanes take 128). The time of every step in one A/B
against the engine before 2026-12-06 was not measured.

N-gram copies (`--ngram-draft-tokens`, alone or beside DFlash2; with every expert in RAM or VRAM `--spec auto` and `auto` copy up to
15 tokens, [measurements](ngram.md#automatic-window); on the FP8 artifact edits of files run 71 % and reprinted listings 31 % faster
with them, code 0.6 % slower and other text 2 to 7 % faster: INT8 KV, RTX 5090, 105 prompts twice, 2026-12-26), with the experts in VRAM
long copies in [blocks](ngram.md#block-copies) of up to 127 tokens, and their trees (`--ngram-tree-nodes`) run as on
Qwen3.8-Flash-Next ([n-gram trees](ngram.md#n-gram-trees)); with the experts in VRAM their tree rounds replay CUDA
Graphs captured at startup, as DFlash2 trees' do. `--draft-tree-nodes N` (with `--spec dflash2`, `N` from
`draft tokens + 2` to 32) or `auto` lets a one-request round verify a tree of DFlash2 drafts in place of its chain: the
chain is the tree's main chain, and up to `--draft-tree-paths` (at most 3) branches from the drafter's candidate lattice
each run as their own row over the request's state, 16 columns together with the routed experts in VRAM (the NVFP4
artifacts on a 32 GB card) and 8 with them offloaded (the FP8 artifact; uncaptured, and a second branch fits only beside
a chain of at most 3 drafts, so a fixed `--draft-tokens` above 3 refuses `N` and `auto` verifies chains there). `auto` gives each tree as many tokens as its branches hold in those columns: 15 for the
7-draft block in VRAM, the tree an `N` of 16 gives, so its plan and rounds are that option's; where trees cannot run
(`--reproducible`, `--lossless`, `bf16p` KV, the MTP drafter) it verifies chains with a startup warning,
where an `N` is refused. A round takes the tree only when the request's learned tree gain and the measured round times
make it faster than the chain ([DFlash2 trees](maintainer/tree-verification.md#qwen4-dflash2-trees)); rounds of several
requests verify chains.
On Dense8 at a 32K context the option plans 34 MiB more VRAM at one lane (`--plan`; 56 MiB at four lanes, measured
before the plan stopped reserving a node a tree's columns cannot hold, which saved 2 MiB at one lane), and its graph
allowance grows 20 MiB to 276 MiB for the CUDA Graphs of its tree rounds' 22 shapes, captured at startup (one lane: 54
MiB less left free, the largest context 423,296 tokens against 426,048; the startup graphs took 102 MiB against the
chains' 40, inside the allowance); `auto` plans the same bytes as `16`. Without the option the plan and every round are unchanged. On
copy-heavy prompts and prose continuations (2026-12-08, one greedy request) no tree beat the chain: the option's probes
verified 4 trees in about 900 rounds, decode 0.35 % slower on the copies with the chain's text, and 5.2 % slower on
prose, whose greedy text differed from the chain's in 3 of 8 segments, which accepted fewer drafts.

### Tencent's DSpine2 drafter

[tencent/Qwen4-35B-A3B-DSpine2-b8](https://huggingface.co/tencent/Qwen4-35B-A3B-DSpine2-b8/tree/52c91fbb36fb9e9e6de6300869b931fd9b18c97e) (the first version, revision `52c91fbb`) drafts blocks of seven
tokens from the target's own state (its attention K/V at the positions its indexer selects and two Gated DeltaNet
states) through five layers, a bridge of candidate clusters and a causal tail corrector
([DSpine2](maintainer/dspine2.md)). It runs from its own artifact, published as
[Qwen4-35B-A3B-DSpine2-NVFP4-Infernix](https://huggingface.co/wallawalla47/Qwen4-35B-A3B-DSpine2-NVFP4-Infernix)
(389 MB; the launcher's **Discover** page lists it) and converted with
`tools.convert --components dspine2 --recipe qwen4_35b_a3b_dspine2_nvfp4`, the smallest of the four recipes and as fast as
any:

```bash
infernix-serve Qwen4-35B-A3B-NVFP4-Dense8-Infernix.infernix --ngram-volume Qwen4-35B-A3B-NVFP4-Infernix.ngram \
  --max-context auto --kv-dtype int8 --spec dspine --draft-tokens auto \
  --draft-model Qwen4-35B-A3B-DSpine2-NVFP4-Infernix.infernix
```

`--spec auto` takes it too when `--draft-model` names it; without `--draft-model` the bundled DFlash2 drafter runs as
before. Everything DFlash2 runs works with it: the calibrated draft length, rounds of two and three requests (rounds
of four or more decode plain, measured faster), block verification, `--draft-tree-nodes`, `--lm-head-draft`, n-gram copies, FP16
GDN states and every KV storage but `k4v2`, which it refuses. It takes about 575 MB of VRAM beside its
weights for tables derived from the head and embedding.

It is an option for long agent contexts, not the default drafter. On Dense8 with INT8 KV (RTX 5090, short prompts) it decoded about 12 % slower than
DFlash2 greedy at one request (536 tok/s on 2026-12-20 against DFlash2's 607 the day before) and 12-23 % slower at two to
four: a whole proposal costs 1.22 ms against 0.45, so with `--draft-tokens auto` it stops early where more drafts would
not pay. It beats decoding without a drafter at one and two requests, is level at three, and from four on decodes plain.
After long prompts it decoded 464 and 678 tok/s against DFlash2's 470 and 590 (prompts of 8,233 and 10,640 tokens). On
the sampled agentic replay (2026-12-20, prompts of 25K-125K tokens at `--max-context 262144`, two lanes) it decoded 9.1 %
faster one request at a time and 0.8 % faster at the replay's own batching, and it left 3.5 % less KV
([measurements](maintainer/dspine2.md#speed-against-dflash2)). On the FP8 artifact, whose experts are in RAM, it was 6-14 %
slower on short prompts at one to four requests, and 7 % and 14 % faster after those two long prompts.

## Routes and precision

- The default route runs the four request-coupling paths Qwen3.8-Flash-Next runs: two-row drafting rounds with
  DFlash2 (`dflash2-pairs`) or MTP (`adaptive-speculation`), preemption under KV pressure, and resuming the prefix
  cache at any position (`free-cache-resume`). They are registered ahead of a quality gate, as Flash-Next's were.
  With them a request's output can depend on the requests beside it. Two DFlash2 lanes finish 27 % sooner.
- A fifth, `dflash2-rows`, drafts rounds of several requests with DFlash2: one proposal for all of them and one
  verify call, the drafts chosen each round from their calibrated probabilities against the rounds' measured cost, and a
  plain round where drafting would not pay. With resident experts (Dense8, the bit-exact artifact) and `--draft-tokens
  auto`, rounds of two to eight requests verify up to 16 columns, every request its own number of drafts (packed rounds,
  since 2026-12-23: [Drafting](#drafting)). Rounds past 8 columns verify on other kernels of the same 16-bit precision, so
  a greedy reply can part from plain decoding's at a near-tie; judged by the lossless route both are equally close to the
  exact model ([measurements](maintainer/qwen4_35b_a3b-design.md#121-the-optimised-auto-configuration-r14-the-fastest-toks)).
  With a fixed `--draft-tokens`, or MTP as the drafter, rounds of up to four requests verify at most 8 columns, one
  number of drafts for all, and larger ones decode plain. On the FP8 artifact's offloaded experts (since 2026-12-05) rounds of up to four requests keep
  the 8 columns and rounds of five to seven take one draft a request (up to 14 columns), which measured faster there
  than plain rounds of five to seven, while a single 16-column cap for every row count (more drafts a request at four
  or fewer) lost 1.3 % at four lanes. Since 2026-12-06 its experts' narrow kernels take calls of up to 16 columns, and
  with the exclusive expert layout the staging covers those calls' jobs (with every expert in RAM they stage none, since 2026-12-26), so
  rounds of eight requests take one draft a request too (16 columns; 6.9 % less time at eight lanes
  than plain rounds of eight). With the SSD tier's layout (RAM short of the experts VRAM does not hold) the staging
  keeps 64 slots and rounds of eight requests decode plain (a 16-column eight-row round there measured 0.6 % slower
  than plain, before the 16-column narrow calls). Rounds of five to eight requests verify past 8 columns on other kernels
  of the same 16-bit precision (the experts keep their exact route; the 8-bit expert routes take prompts
  only), so greedy decoding there does not give plain decoding's tokens and depends on how many requests
  decode together: on 16 greedy segments (512 + 256 tokens, INT8 KV, 2026-12-06) it gave other tokens than
  decoding without `dflash2-rows` (all but 4 and 185 of whose rounds were plain) on all 16 at six lanes and on 15
  at seven, and the six- and seven-lane runs parted on 13, where decoding without it gave the same tokens at six
  and seven lanes on all 16. With rounds of eight requests (eight lanes, 16 columns) 14 of the 16 parted from plain
  decoding (no drafting), first between the 8th and the 223rd of their 256 tokens, while plain decoding gave the
  same tokens at six and eight lanes on all 16. The text
  stays coherent where they part (near-tie word choices), and 74 % of the drafts were accepted at six lanes.
  `--reproducible` keeps a request's output independent of the others. The measured gains on that artifact are in
  [Drafting](#drafting); the path costs it 3-11 expert-cache frames of about 8,200 and 3-14 more startup graphs
  (4-18 MiB), the larger staging another 67 frames at eight lanes (8,183 -> 8,116) and its rounds of eight rows four
  more startup graphs (76 -> 80, 8 MiB). Qwen3.8-Flash-Next does not take
  the path by default (its configurations are not registered; shared-length DFlash2 rounds of three or four rows lost
  there, 0.78 times at four); `--fast-path dflash2-rows` now forms these rounds there too, unmeasured. A Dense8 or
  bit-exact artifact whose experts do not fit in VRAM would take the offloaded rule too, also unmeasured. A
  round's proposal computes only drafts its rows can verify: the drafter is causal within its block, so in exact
  arithmetic they are the full block's first drafts.
- A sixth, `mtp-rows` (since 2026-12-08), forms the same rounds with the MTP drafter, within the same caps: every
  row's MTP chain verified in one call, the drafts per request chosen each round from the draft cut's calibrated
  acceptance against the rounds' measured cost, and a plain round where drafting would not pay. Before it MTP drafted
  in rounds of one or two requests only. Against MTP without it (16 requests of 512 + 256 tokens, INT8 KV, generated
  tok/s, two runs each): Dense8 greedy 9 % faster at two lanes, 34 % at three, 26 % at four, 8 % at six, level at
  eight (rounds of eight requests decode plain at resident experts); sampled 6 %, 28 %, 23 %, 8 % and 1 %; the
  bit-exact artifact greedy 9 % and 33 % at two and four, at eight 1.1 % slower in one session and level in a rerun
  (all but 16 of its rounds there plain), sampled 5 %, 28 % and level; FP8 (rounds of up to eight requests) greedy
  5 %, 21 % and 15 % at two, four and eight, sampled 4 %, 20 % and 12 %. Greedy output is not always plain decoding's:
  against MTP without it, 14 or 15 of 16 segments equal at two to four lanes on Dense8 and FP8, 12 and 15 on the
  bit-exact artifact at two and four, all 16 at six and eight resident lanes, and 2 on FP8 at eight (as with
  `dflash2-rows`: rounds of five to eight requests verify past 8 columns on other kernels). Of the 12 segments parting
  at two to four lanes, 7 give one-lane decoding's tokens (MTP's batched rounds without the path were the ones apart)
  and 5 their own, all coherent near-tie word choices. `--reproducible` keeps a request's output independent of the
  others. Qwen3.8-Flash-Next takes it too since 2026-12-08 (+8-12 % at four lanes there, level at six, and at eight 3 %
  slower greedy, 3 % faster sampled; the owner's decision).
- Three kernel paths. `router-mma`: a prompt's router on BF16 tensor cores (another FP32 summation order; prompts
  2.5-2.7 % faster). `qsa-prepare-fused`: the QSA decode prepare in one kernel (BF16, INT8, FP8, NVFP4 and K8V4 KV;
  plain decode 1.9 % faster). `q8-dual-int8` (Dense8): the wide Q8 dense projections of prompt calls (the GDN input
  projection, the attention and GDN output projections and the shared expert's gate and up, K at least 2,048 and N at
  least 1,024; Dense8 keeps the QSA input projection in BF16, which takes the BF16 route) on int8 tensor
  cores, each activation held as a 16-bit fixed point per 32 values (two int8 limbs under a power-of-two scale: exact
  for every value within 2^8 of its group's largest) and each group's exact integer sum times its weight scale added in
  FP32, instead of BF16 MMA over weights rounded to BF16. More precise than the route it replaces (RMS error against
  FP64 sums 0.58-0.92x) and prompts 2.4-3.6 % faster (two windows, INT8 KV, 2026-12-05); every prompt call of those projections takes it whatever its
  width, so a prompt's bits do not depend on where its calls start. The 16-bit prompt experts (`--a16-activations` with
  `--no-fast-path expert-a4-residual-3`; `--reproducible` from 2026-12-05 to 2026-12-20; the bit-exact artifact's default from 2026-12-05 until
  the three A4 terms below; the FP8 artifact's
  block-FP8 experts take `expert-fp8-pair`, below) run every expert of a prompt call on BF16 tensor cores with FP32
  sums, one arithmetic at every width, so a prompt token's bits depend on neither the chunk width nor the other tokens
  routed to its experts; decode and verification keep the exact 16-bit sums. Both NVFP4 artifacts' prompt experts take `expert-a4-residual-3` in
  the 16-bit class (by default on the bit-exact artifact since 2026-12-06; on Dense8 by default from 2026-12-06 to
  2026-12-12 and with `--a16-activations` since, its default taking `--a8-activations`' routes below; by the owner's
  rule: about the 16-bit route's quality and faster than the fastest 16-bit route): x and h as three NVFP4 terms each,
  each term holding what the ones before it left, on the FP4 tensor cores. Experts with at most 8 of a call's columns
  keep 16 bits, so an expert's arithmetic follows its column count (a request-coupling path; `--reproducible` runs the
  exact 16-bit sums in prompts too, and `--no-fast-path expert-a4-residual-3` the 16-bit prompt experts where the path runs: on Dense8 beside
  `--a16-activations`, since alone it is refused there, where the default runs two terms). Against the bit-exact artifact's lossless route (4,096-token windows, stride 3,072, 112,641
  positions, INT8 KV), on Dense8 it reads KL 0.019360 and top-1 agreement 94.28 % against the 16-bit route's 0.019344
  and 94.31 % (KL 0.0115 from Dense8's 16-bit route), on the bit-exact artifact 0.018876 and 94.45 % against 0.018633
  and 94.43 %. Its prompts against the 16-bit prompt experts with the same build's other kernels (infernix-serve, INT8
  KV, drafting off, one generated token, arms A B B A, the median of the per-prompt changes, RTX 5090, 2026-12-06):
  Dense8 +7.4 % at ~8K tokens (12 of 12 prompts faster), +5.4 % at ~1K (63 of 100), +2.4 % at ~600 (58 of 100) and
  level at ~300 (-0.3 %, 49 of 100); the bit-exact artifact +7.7 % at ~8K (12 of 12), +0.8 % at ~1K (52 of 100; each
  prompt's faster run +6.8 %, 75 of 100), +4.7 % at ~600 (69 of 100) and +3.3 % at ~300 (60 of 100). Below ~1K tokens
  these are within the resolution of requests of 40-80 ms, which vary by up to ~30 % between runs. The two-term route,
  `expert-a4-residual` (KL 0.019709, top-1 94.21 % on Dense8), is `--a8-activations`' (below) and a `--fast-path`
  opt-in. Between the two, `--fast-path expert-a4-residual-3h2` takes x as three terms and h as two (Dense8: KL
  0.019445, top-1 94.25 %; prompts +11.7 % over the 16-bit route at ~8K tokens, where three terms gave +7.4 % and two
  +13.7 %; shorter prompts not measured), in place of the other A4 routes, under `--a8-activations` too. With the 16-bit prompt experts Dense8 prompts
  read pp4096 21,840-21,846 tok/s and pp16384 20,971-20,987, against 25,359-25,380 and 24,039-24,047 with the two-term
  route (-13.9 %, -12.8 %; INT8 KV, DFlash2 auto with the proposal head, 2026-12-05, arms N O A A O N). The A4 routes
  take prompt calls only (since 2026-12-06; before, a verification call's experts with more than 8 of its columns took
  them too). Decode and verification stay 16-bit on
  every route: measured per layer, 8-bit (18.5 / 28.7 / 71.7 us at 1 / 2 / 8 columns against 18.5 / 26.7 / 63.5) and
  the two-term decode kernels (64-71 % slower than 16-bit on Flash-Next's geometry) were never faster. On the bit-exact
  artifact the two-term route reads pp4096 21,285-21,291 tok/s and pp16384 20,579-20,583 against the default's
  18,734-18,741 and 18,240-18,264 (+13.6 %, +12.8 %; INT8 KV, 2026-12-05, arms D A A D).
- `expert-fp8-pair` (the FP8 artifact): in a prompt call, an expert with more than 8 of the call's columns runs on
  FP8 tensor cores (block-scaled E4M3 x E4M3 MMA, FP32 sums per 128-value weight scale tile), each activation (x, and
  h between the projections) as two MXFP8 terms per 32 values: E4M3 codes under a power-of-two scale, the second
  holding what the first left, which holds nearly every BF16 input exactly. Experts with at most 8 of the call's
  columns and the ones the CPU serves keep the exact limb route, so an expert's arithmetic follows its column count (a
  request-coupling path: `--reproducible` keeps the exact limbs). At the op level, with a 300x channel and a zero group
  among the inputs, its RMS error is 1.1e-6 to 4.8e-5 of the FP64 oracle rounded to BF16 (at least 35 times below the
  BF16 output's own rounding) and 5.0e-5 to 1.3e-4 of the exact route's output, and the experts' pass is 2.06x faster
  at 4,096 tokens and 2.23x at 16,384. Prompts read pp4096 4,873-4,877 tok/s and pp16384 16,367-16,390 against the
  exact limbs' 4,806-4,808 and 11,110-11,125 (+1.4 %, +47.3 %; INT8 KV, the artifact's FP8 n-gram volume, 2026-12-05,
  arms X P P X). On the perplexity quick set (INT8 KV) it scores 4.7109 against the exact route's 4.7094, KL 1.14e-2
  and the same top token at 96.1 % of positions; two precise routes differ by a KL of about 1.8e-2 on these
  4,096-token windows (the bit-exact NVFP4 artifact's default against its lossless route: 0.0184). Decode and
  verification run `expert-fp8-decode`. Since 2026-12-27 a block of the tiles takes 256 weight rows instead of 64, with the same
  bits: the experts' pass of a layer takes 1.57 ms instead of 3.08 at 4,096 tokens and 4.96 instead of 9.10 at 16,384, and
  uncached prompts of 12,000 to 98,000 tokens read 17 to 19 % faster (17,419 -> 20,440 tok/s at the longest; 20 to 22 % with
  `--weights dense8`, 19,269 -> 23,029; INT8 KV).
- `expert-fp8-decode` (the FP8 artifact, since 2026-12-26): decode and verification calls of at most 16 columns run the experts
  that lie in VRAM on BF16 tensor cores (each weight exact, x and h in BF16, one FP32 sum) instead of exact integer
  sums. The CPU engine computes the others exactly, so an expert's rounding follows where it lies, which the requests before
  decided: a request-coupling path, which `--reproducible` leaves out and `--no-fast-path expert-fp8-decode` turns off. With
  every expert in RAM such a call copies none to the GPU, and up to eight columns the router's kernel plans it. A round of
  one request with DFlash2 takes 5.90 ms instead of 6.93 (seven replies, INT8 KV, RTX 5090, 2026-12-26). Mean KL divergence
  of decode from the artifact's own lossless route 0.0256 either way (paired difference -0.0001, 95 % interval -0.0006 to
  +0.0005; the 283 texts of [Dense8 at load](#dense8-at-load---weights-dense8)).
- `--fast-path expert-fp8-pair-2h1` (the FP8 artifact, opt-in): `expert-fp8-pair` with h as one term beside x's two. The first token of
  uncached prompts of 12,000 to 98,000 tokens comes 3 to 5 % sooner (with the tiles of 2026-12-27; 8.6 to 9.4 % with the
  smaller ones before). Mean KL divergence of prompts from Qwen's BF16 model, on the 283 texts of
  [Dense8 at load](#dense8-at-load---weights-dense8): 0.0265 against 0.0238 (+0.0026, 95 % interval 0.0020 to 0.0033), and 0.0273
  together with `--weights dense8`, where Basalt 0.11.0's 8-bit pack measures 0.0268. `--a8-activations` (below) takes one term for both;
  with `--weights dense8` it measures 0.0344.
- The bit-exact artifact's BF16 projections and hyper-connection mixers run on tensor-core tiles chosen by call width
  (since 2026-12-05; the mixers took the runtime-shape GEMM before, 1,976 us a mix at 4,096 columns against 365):
  its prompts read pp4096 18,734-18,741 tok/s and pp16384 18,240-18,264 against 11,728 and 11,544-11,547 (+59.8 %,
  +58.0 %; INT8 KV). Its mixers' bits changed with it, on the default and reproducible routes alike.
- Both artifacts' hyper-connection mixers take NInfer's prefill structure in prompt calls of more than 96 columns
  (since 2026-12-05, on every route): one kernel forms the norm, the injects and the attention lane's pending inject,
  and the intermediates stay FP32 between the two GEMMs, which is more precise than before (RMS error 0.68x against
  FP64 at the op level). The prompt bits change on the default and reproducible routes; a token's bits still do not
  depend on the call's width, and decode, verification and calls of up to 96 columns keep their routes. Prompts
  (INT8 KV, DFlash2 auto, RTX 5090, before → after, two runs an arm): Dense8 pp4096 22,037-22,043 → 22,074-22,204 tok/s (+0.5 %) and pp16384 21,122-21,179 → 21,310-21,319 (+0.8 %); the bit-exact artifact pp4096
  20,531-20,560 → 20,758-20,771 tok/s (+1.1 %) and pp16384 19,835-19,884 → 20,058-20,061 (+1.0 %).
- The unscaled RoPE rotations (attention, index queries, stored and pooled keys) form their angles in FP64, reduced by
  whole turns, as the YaRN route always did (since 2026-12-14, candidates RX-94/95). The FP32 angles they replace
  failed the FP64 Op criterion beyond about 218K positions of the 1M native context. The default and reproducible routes'
  bits change; the lossless route's do not.
- The per-layer embedding gate takes its sign and size from an FP64 dot where its FP32 dot is within its own error of
  zero (since 2026-12-14, candidates RX-119): a balanced dot gated 0.5078 where the exact gate is 0.5, and an exact zero
  took sign +1. Elsewhere the FP32 dot and its bits stand. The default and reproducible routes' bits change only for the
  gate values that take the FP64 path (none of 11,136 on a 2,784-token prompt); the lossless route keeps its own kernel.
- A prompt call's MoE combine stays inside the next layer's hyper-connection mix when the DFlash2 drafter is bound
  (since 2026-12-14, candidates RX-121; the drafter reads mixer inputs, formed after it): Dense8 prompts with DFlash2
  +1.6-1.8 % at 2K-16K tokens. Same bits.
- The Dense8 artifact's 8-bit vocabulary head runs on BF16 tensor cores at every width (since 2026-12-04, on every
  route: other bits than before within the same FP32 bound, a column's bits independent of the call's width), at the
  DRAM floor where the earlier kernels slowed with the columns: DFlash2 rounds 1-2 % faster.
- `--a16-activations` keeps the 16-bit class (since 2026-12-12, the owner's choice): on Dense8 it runs the 16-bit-class
  prompt routes in place of its default 8-bit ones (`--a8-activations`, below), that is the three A4 prompt-expert
  terms (`expert-a4-residual-3`, whose error measured the 16-bit prompt experts' in less time, above), `q8-dual-int8`'s
  two limbs and the mixers' 16-bit operands, without the 205 MiB 8-bit copies. That is the bit-exact artifact's
  default already, and the FP8 artifact's experts run 16-bit activations in prompts and decode, so neither changes.
  `--no-fast-path expert-a4-residual-3` beside it runs the prompt experts on 16-bit activations (BF16 tensor cores).
  It refuses `--a8-activations`, `--expert-a4-activations` and a `--fast-path expert-a4-residual` or
  `expert-a4-residual-3h2` request beside it. Before 2026-12-12 it ran the 16-bit prompt experts on both NVFP4
  artifacts.
- `--reproducible` turns these paths off: a request's output then never depends on the other requests (decoding beside
  others included). A conversation then resumes from the prefix cache only at multiples of the 4,096-token prefill
  chunk. Its prompt experts run the exact 16-bit sums of decode (since 2026-12-20; BF16 tensor cores from 2026-12-05
  until then), in VRAM and in RAM alike: a start falls back to experts in RAM when other programs hold the VRAM, and
  before that change the fallback gave a request other text. Its prompts are 19-20 % slower for it
  (Dense8, 4,096 and 16,384 tokens; [measurement](maintainer/model-quality.md#68-exact-route-numerics-changes)).
- `--lossless` computes every operation correctly rounded (text, `--kv-dtype bf16`, no speculation).
- Quality against the bit-exact artifact's lossless route (the perplexity corpus's quick set, 261,161 scored tokens,
  4,096-token windows; 2026-12-04, before `expert-a4-residual`: the default rows ran 16-bit prompt experts, as
  `--reproducible` did before 2026-12-05 and does again since 2026-12-20; the three A4 terms of 2026-12-06, both NVFP4
  artifacts' defaults then and `--a16-activations` on Dense8 since 2026-12-12, are compared on other windows above):

  | Artifact and route | Perplexity | KL divergence | Top-1 agreement |
  |---|---|---|---|
  | bit-exact, `--lossless` (the reference) | 4.7157 | – | – |
  | bit-exact, default, `bf16` KV | 4.7195 | 0.0184 | 94.9 % |
  | Dense8, default, `bf16` KV | 4.7177 | 0.0192 | 94.8 % |
  | Dense8, default (and `--reproducible`), `int8` KV | 4.7207 | 0.0193 | 94.8 % |
  | Dense8, `--lossless` | 4.7184 | 0.0176 | 95.1 % |

- `--expert-a4-activations` (opt-in) runs the routed experts' prompt calls W4A4: x and h quantized to NVFP4 with
  the checkpoint's calibrated static input scales, as its export specifies, in place of the default's
  three A4 terms. Decode and verification keep the default's 16-bit experts (since 2026-12-05), so the prompt's state
  comes from W4A4 and the generated tokens' experts are the default's. W4A4 in every call was measured first and
  decoded too little faster to keep (decode phase, 16 x (512 + 256) tokens, DFlash2 auto: one lane 0.3-0.6 % slower
  sampled and level greedy, two lanes about 2 % and four about 4 % faster a round). It is lossier than the 16-bit
  prompt experts and the three A4 terms: each activation keeps a 1-bit
  E2M1 mantissa under its 16-value block's E4M3 scale, and the scales are static and shared by all 256 experts of a
  layer, so an input element above 2,688 times the layer's scale is clipped (about 4.4 to 22 for x across the layers,
  12 to 208 for h). The shared expert stays 16-bit (it is a dense projection). It needs the experts resident in VRAM
  (the default; the offload options refuse it), and is refused with `--lossless` and `--reference`.
  Its quality has not been measured on this model yet; the arithmetic is qualified kernel by kernel
  against an FP64 oracle. Every expert of a prompt call takes one arithmetic at every width (the block-scaled FP4
  tensor cores' FP32 sums), and the option runs the default's fast paths. On Dense8 its prompt calls also run the wide
  Q8 dense projections and the hyper-connection mixers on `--a8-activations`' 8-bit routes (one int8 code per value,
  since 2026-12-05; with the attention parents' 205 MiB 8-bit copy, counted by the VRAM sizing), so the 4-bit option is never more precise or slower in prompts than the 8-bit one; `--reproducible`
  keeps them exact, and the bit-exact artifact's BF16 dense projections and mixers have no 8-bit route. With the mixers too (the build before them against the one with them, the same conditions, O N N O, 2026-12-05): pp4096 29,759-29,980 → 30,650-30,731 tok/s (+2.7 %) and pp16384 28,163-28,202 → 28,791-28,834 (+2.2 %), the same as with `--a8-activations` added (30,591-30,683 and 28,741-28,828). With
  the dense projections only (Dense8, INT8 KV, DFlash2 auto, RTX 5090,
  2026-12-05, one build, two runs an arm): prompts pp4096 29,130-29,185 tok/s and pp16384 27,522-27,528, the same as
  with `--a8-activations` added (29,139-29,151 and 27,512-27,547). Before that change, on an earlier build (before the
  hyper-connection prefill change that made Dense8 prompts about 2 % faster), against the 16-bit prompt experts,
  then the default (Dense8, INT8 KV, DFlash2 auto, RTX 5090, 2026-12-05): prompts pp4096 26,162-26,213 tok/s and pp16384
  24,795-24,821 against 21,822-21,876 and 20,972-20,988 (+20 %, +18 %); with `--a8-activations` too 28,604-28,609 and
  27,007-27,027. Decode runs the default's kernels: eight lanes, which barely draft, read the
  same (decode phase of 16 x (512 + 256) tokens: 25.64-25.82 s against 25.67-25.90 s), and with one or two lanes the
  W4A4 prompt state changes the generated text and with it the drafts' acceptance, at the default's time per step
  (one lane sampled 8.26 s against 8.02-8.05 s, with 220 plain steps against 65: 4.72 against 4.79 ms a step; greedy
  7.13-7.14 against 7.06-7.07 s; two lanes 10.87-10.88 against 11.23-11.24 s).
- `--a8-activations` takes the 8-bit-class prompt routes: Dense8's default since 2026-12-12 (the owner's choice; the
  resolved options and the launch log say so), an opt-in on the bit-exact and FP8 artifacts, never on the
  reproducible or lossless route; `--a16-activations` and `--expert-a4-activations` keep Dense8 off it. Dense8 against
  its 16-bit-class route (`--a16-activations` since; RTX 5090, INT8 KV, 2026-12-11):
  - Prompts (cold one-request prompts through `infernix-serve`, the median of three after a warm-up, the two arms
    one after the other on one build): 22,963 against 18,382 tok/s at ~1K tokens (45 against 57 ms; requests this
    short vary by up to ~30 %), 32,697 against 25,622 at ~8K and 30,135 against 24,441 at ~64K (+24.9 %, +27.6 %,
    +23.3 %).
  - KL from Qwen's FP8 model on WikiText-2 (200 windows of 512 tokens, 25 of 4,096; the 2026-12-07 build): prompt
    positions 0.068791 against 0.066477 and 0.052546 against 0.049695, below SGLang's 0.070627 and 0.053554; decode
    positions 0.067139 against 0.066411 and 0.050123 against 0.049885.
  - Plain decode level: 336.8-340.9 against 336.6-341.0 tok/s across code, edit, math and prose prompts (two runs of
    each, arms in both orders), since the shared expert's early fork was kept under the option (2026-12-11; before,
    it cost plain decode 3.6 %).
  - DFlash2 decode within about 1 % on code, edit and math prompts, but 7.6 % slower on a prose prompt, whose 8-bit
    prompt state changed its drafts' acceptance (259 against 272 of 594 drafts). These arms ran in different
    windows, between which the same build varied by about 1 %.
  - 205 MiB of VRAM for the attention parents' 8-bit copies (below): about 15,000 fewer tokens of INT8 context under
    `--max-context auto` ([Requirements](#requirements)).
  - Since a later change the same day, decode and verification read the attention parents through those 8-bit copies
    too, on 16-bit activations (the projection 23.7-26.7 → 12.9-15.6 µs at 1-16 columns). Against the BF16 parents
    (one server start an arm, alternating): plain decode +4.2 to +4.4 % on code, edit, math and prose prompts; DFlash2
    decode at one lane +1.4 / +2.1 / +6.8 % on code, edit and prose but 2.9 % slower on math, whose generated text and
    drafts' acceptance changed (a verified column cost 2.7 % less there, but its rounds came out wider); four lanes
    level (+1.4 %, inside the 1.8 % between identical runs) at equal accepted tokens; over
    64 WikiText-2 segments (512 + 256 tokens, one lane) +1.0 % (decode 31.37-31.44 against 31.69-31.76 s, three
    processes an arm: 2.8 % less a round, 1.7 % fewer accepted drafts). KL from Qwen's FP8 model 0.066850 against
    0.066930 (512 tokens) and 0.049648 against 0.050128 (4,096).

  On the FP8 artifact: the experts of `expert-fp8-pair` (above) on one MXFP8 term per activation instead of two, the experts with
  at most 8 of a call's columns and the CPU-served ones still exact. Its prompts read pp4096 4,932 tok/s and pp16384
  19,377-19,386 against the exact limbs' 4,810-4,819 and 11,116-11,123 (+2.5 %, +74 %) and two terms' 4,872-4,873
  and 16,402-16,404 (+1.2 %, +18 %; INT8 KV, a fresh process and expert state a run, 2026-12-05). Perplexity quick set
  (INT8 KV): 4.7053 against the exact route's 4.7094, KL 0.0182 from it and top-1 agreement 95.0 % (two terms 0.0114
  and 96.1 %; the bit-exact artifact's `--a8-activations` 0.0125 and 95.9 % from its default). Mean KL divergence of its prompts
  from Qwen's BF16 model, on the 283 texts of [Dense8 at load](#dense8-at-load---weights-dense8), is 0.0285 against 0.0238 with
  two terms (+0.0047, 95 % interval 0.0039 to 0.0055; with `--weights dense8` 0.0254; 2026-12-26). On both NVFP4
  artifacts: the routed experts' prompt calls on `expert-a4-residual`'s two A4 terms in place of the 16-bit class's three
  (above). Three terms there measured 6.0 % slower than two at ~8K tokens (0 of 12 prompts faster; KL from the lossless
  route 0.0229 against 0.0235), three x terms with two h terms 4.3 % slower (KL 0.0232); a `--fast-path` request for
  either keeps its terms. On Dense8 also the wide Q8 dense projections of prompt calls with one int8 code per value under a
  power-of-two scale per 32 values, in place of `q8-dual-int8`'s two (RMS error 2-3.3x the exact route's at the op
  level), among them the shared expert's gate/up and down projections and, through an 8-bit copy made at load (205 MiB
  of VRAM, which `--max-context auto` and `infernix-serve --plan` count beside the weights, so the context is ~15,000
  tokens smaller; Dense8 stores the parent in BF16, and decode and verification read the copy too, above), the attention
  blocks' parent projection; and its hyper-connection mixers' prompt calls with one int8 code per 32 values on int8 tensor cores (RMS
  error 2.3x the 16-bit mixers' at the op level; with the mixers' prefill structure above, pp4096 28,067-28,125 →
  28,669-28,678 tok/s and pp16384 26,562-26,564 → 27,065-27,068, +2.0 % and +1.9 %, 2026-12-05). On Dense8 its prompts
  read pp4096 27,672-27,683 tok/s and pp16384 26,121-26,137 against the 16-bit prompt experts' (the default then) 21,840-21,846 and 20,971-20,987
  (+26.7 %, +24.6 %; the same arms, before the mixers' 8-bit route). The bit-exact artifact's BF16 dense projections
  and mixers keep their routes. On both NVFP4 artifacts, an expert-a4-residual
  path requested with `--fast-path` keeps its terms (Dense8's registered three give way to two); the experts' int8 W4A8 kernels are not faster at this geometry, and decode and
  verification keep their 16-bit activations (Dense8's attention parents on their 8-bit copies, above).

## Images and video

The vision tower is in the artifact and stays in VRAM (`--vision-offload auto`); `--vision-offload on` streams it
through the Program's own encode window. A video is sampled at 2 frames a second (4 to 768 frames), and each frame pair
becomes `<t seconds><|vision_start|>...<|vision_end|>` inside the template's own vision pair, as Qwen4's processor does.

## Reasoning and tools

The artifact renders Qwen's compat chat template, which encodes conversations as the release's reference encoder
(`encoding_qwen4.py`) does: the same text and ids for every thinking control, preserved reasoning, tools and tool
results. Reasoning effort maps none to thinking off, minimal and low to low, medium and high to high, and xhigh and max
to xhigh. With thinking off the model can miss an earlier turn. Told "Remember the secret word PINEAPPLE. Reply with
exactly: NOTE", answering "NOTE" and then asked "What was the secret word? Reply with just the word.", the NVFP4
Dense8 artifact gave the word in 1 of 16 such conversations (16 words, greedy, `reasoning_effort: none`) and in all 16
with `low` (RTX 5090, 2026-12-13); with a longer reply and another turn before the question, it gave it in all 16 with
thinking off too. The prompt is the reference encoder's and other engines report the same (Hugging Face
`Qwen/Qwen4-35B-A3B` discussion #121: 11 of 16 greedy), so it is the model's behaviour: where a conversation relies on
its earlier turns, use `low` or above. The template closes reasoning tightly, `<think>reasoning</think>answer` with no line breaks around the marker
(the encoder trims both sides), and Infernix reads that close from the template when it loads: a reached thinking budget
commits Qwen's early-close guidance, or `--thinking-budget-message`, followed by `</think>` alone (a message that ends
with `</think>`, with or without line breaks around it, has it replaced by the bare marker), and a constrained turn
(tools or a JSON answer) begins its answer right after the close token, where the Qwen3.5-family models require
`\n\n`. Tool calls are Qwen3-Coder XML, read by Infernix's parser as for the other Qwen models: by default
(`--tolerant-tool-calls on`, this model's default for now) with its normalization and recovery, and with
`--tolerant-tool-calls off` in its strict all-or-nothing form. Where it reads output differently from the release's
reference parser (`qwen4_detector.py`) is listed in [serving](serving.md#openai-chat-completions).

## Ablation sidecars

`--ablate FILE` cuts a direction out of the `attn` and `mlp` lanes of any of the 40 layers (a direction 2,048 wide)
inside the hyper-connection injects, and `--dynamic-ablation on` applies a sidecar's cut only to the requests its gate
sends to it, read at the end of each user message ([Ablation sidecars](ablate.md#dynamic-ablation)). `tools/ablate`
fits both for this model ([Fitting an ablation sidecar](ablate-fitting.md)). A standalone refusal gate for
[Dynamic LoRA](lora.md#dynamic-lora), `ablation/gate-v1/gate.safetensors`, is in the NVFP4, NVFP4-Dense8, FP8 and
Swift FP8 repositories ([downloads](../README.md#dynamic-ablation)); it cuts nothing by itself. Both options also run
with the [loop adapter](#loop-adapter): a sidecar names the 40 stored layers, a single alpha cuts every pass of a
looped layer and a list gives one alpha a pass, and the gate reads its layers' last pass
([Ablation sidecars](ablate.md)). Both run on the FP8 artifact's offloaded experts as on the resident ones: there
(2026-12-05) a negligible cut
kept the stock readouts' bits and 32 greedy tokens at 700-3,100-token prompts, a cut of one lane alone moved every
first-token readout, a strong cut moved decode at least half as much as prefill and kept its bits across prefill-chunk
splits; the gate cut requests at their user turn by probe and by its decision table, kept a stock request's bits
beside a cut one, cut a restarted engine's repeated request from its saved turn score, and read all 80 user turns of
one prompt call.

## LoRA adapters

`--lora FOLDER` applies a Hugging Face PEFT LoRA adapter at runtime on every artifact, its experts resident or
offloaded: the Gated DeltaNet and attention projections (the QSA indexer's `index_qk_proj` included), the shared and the
routed experts, the router, the hyper-connections, the per-layer embeddings' projections, the output head and the token
embedding, up to rank 128. It runs on every route (`--lossless` computes it as
PEFT does, for the attention, Gated DeltaNet and shared expert's projections). All routes but `--lossless`
combine it with drafting, `--ablate`, `--dynamic-ablation` and the [loop adapter](#loop-adapter), and every route takes any
`--max-concurrency`. The modules, the arithmetic and the memory are in [LoRA adapters](lora.md#qwen4-35b-a3b).

## Loop adapter

`--loop-adapter` runs Jason Titus's Looped Qwen4-35B-A3B recurrent-depth adapter at runtime: layers 12-27 run
`--loop-passes` times a token (3 by default) through its trained workspace entry and four cross-pass mixers. It runs on
every artifact (the NVFP4 artifacts' resident experts and the FP8 artifact's offloaded ones) with MTP or DFlash2
drafting; what it computes, the checks and the
measured perplexity and speed are in [Looped Qwen4-35B-A3B](looped-qwen.md#looped-qwen4-35b-a3b).

## Not supported yet

- int8 (W4A8) expert activations: `--a8-activations` gives the experts two A4 terms instead (above).
- 4-bit activations for the FP8 artifact's block-FP8 experts: `--expert-a4-activations` does not apply to them (the
  start refuses it). No such route was built: on the RTX 5090 the block-scaled E2M1 x E4M3 MMA issues at the rate of
  E4M3 x E4M3 (16 clocks an instruction, measured; the FP4 rate needs both operands in FP4, and these weights are
  8-bit), so 4-bit activations would compute no faster than `--a8-activations`' one term.
- Tree verification of MTP drafts (the start refuses it) and GGUF imports.

## Performance

Measured figures are in [Drafting](#drafting); the full battery is still to be run.

## License

Apache 2.0 (the upstream model and RadixArk's quantization).
