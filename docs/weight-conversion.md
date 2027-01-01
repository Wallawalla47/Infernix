# Weight conversion

Infernix's converter creates `.infernix` artifacts from local weights and a Python recipe; the
container is the one NInfer named `.ninfer`, and Infernix loads either extension, so the examples
below that write `.ninfer` work unchanged with `--out <name>.infernix`. A recipe
can reuse an official conversion, change selected layers or projections, combine sources, or call
your own conversion method. The artifact contains the resulting configuration, encoded weights,
logical bindings and frontend resources.

Run the commands below from the repository root.

For Qwen4-35B-A3B BF16 sources such as nokeep's Unbound v2.0, see the
[NVFP4 and block FP8 recipes](qwen4-35b-a3b.md#unbound-v20). Both retain BF16 dense weights for the load-time choice.

## Upgrade an existing v2 artifact

The offline upgrade tool supports the official Qwen3.6/3.8-27B groupwise-int and NVFP4 artifacts,
and Qwen3.6-35B-A3B groupwise-int. Update your checkout to the current `main` and
[rebuild Infernix](../README.md#build-from-source), then run with Python 3.11:

```bash
python3 tools/upgrade_ninfer_v2_to_v3.py \
  models/qwen3_8_27b_nvfp4.ninfer \
  models/qwen3_8_27b_nvfp4.v3.ninfer
```

The output must use a new path. After upgrading, use it directly or rename it to replace the
original file. Stored weight values and formats are preserved. The upgrade also installs the
matching template from `tools/chat_templates/`. Published SHA-256 checksums apply only to
downloaded files.

## Start with an official recipe

Source-weight conversion requires a Python 3.11 environment with PyTorch and NumPy. It uses CUDA
by default (the CPU for Muse Glimmer); `--device cpu` selects CPU conversion, and `--workers N` converts up to N weight objects
at once on the CPU (written in order; each in-flight object, at most 2N, is held whole in RAM, and
`--max-buffered-bytes`, default 8 GiB, bounds their total; a larger object converts alone). The
input paths below are placeholders for your local checkpoint directories. A Safetensors checkpoint
is read through its `model.safetensors.index.json`; without one, `model.safetensors`, or else every
`*.safetensors` file in the directory (a tensor stored in two of them is rejected).

For Mistral 5 Nano, use the consolidated NemoChonk-Nano-95B-A7B-Preview
checkpoint with its original `params.json`, `tekken.json`, shard index and
four Safetensors shards. The following builds the full development
artifact and checks the stored tensors against that checkpoint.

```bash
source_dir=/path/to/NemoChonk-Nano-95B-A7B-Preview
python3.11 -m tools.convert --model "$source_dir" --recipe mistral5_nano \
  --components text,mtp,vision --device cpu --out models/mistral5-nano.infernix
python3.11 -m tools.convert.verify_mistral5 --model "$source_dir" \
  --artifact models/mistral5-nano.infernix
```

Keep the entry file and its part together. The full artifact tested on
this branch occupies about 62.4 GB. The verifier checks the MXFP4
expert codes and scales and reconstructs the lossy draft payloads
independently. The [public text route](cli.md#mistral-5-nano-text-generation)
uses the text component, the bundled MTP drafter (the default drafter) and, with `--vision`, the vision component.
The artifact keeps the published dense matrices. The Engine converts the
large ones to 8 bits while loading, and `--weights mixed8` or `exact`
keeps some or all of them in 16 bits.

To try an indexed draft head on the same model, bind a
[Tekken training ranking](../tools/freq_corpus/README.md#mistral-5-nano-assistant-text-counts)
to that checkpoint. Reuse the original artifact's MTP and trunk.

```bash
python3.11 -m tools.convert --model "$source_dir" --recipe mistral5_nano \
  --components text,mtp,vision --device cpu --proposal \
  --ranking OUT/ranking.train.counts.i64 --proposal-rows 131072 \
  --rebuild-heads models/mistral5-nano.infernix --out models/nano-indexed.infernix
python3.11 -m tools.convert.verify_mistral5 --model "$source_dir" \
  --artifact models/nano-indexed.infernix
```

`--rebuild-heads` writes a new artifact. It compares the source
vocabulary matrix with the retained BF16 head, regenerates only
the requested proposal and screens, and verifies the copied
objects byte for byte. Keep the same components and MTP formats.
Use `--screen-heads` to add the two-bit copies. When updating
an existing proposal or screens, specify all the heads to keep.
The verifier checks the ID map, Q4 codes and scales, and any
screens against the vocabulary matrix.

For Qwen3.6-27B floating-point source weights:

```bash
python3 -m tools.convert \
  --model /path/to/Qwen3.6-27B \
  --recipe qwen3_6_27b \
  --components text,vision,mtp \
  --resource chat_template.jinja=tools/chat_templates/qwen3_6.jinja \
  --proposal \
  --name qwen3.6-27b \
  --out models/qwen3_6_27b.ninfer
```

`--components` defaults to `text`. Include only the optional components you want to distribute.
`--proposal` adds the indexed proposal head used by speculative decoding. Its rows are the most
frequent tokens of a token ranking, the repository's by default
(`--ranking tools/freq_corpus/fixtures/ranking/ranking.train.counts.i64`), and it keeps 131,072 of
them by default (`--proposal-rows`). The ordinary full-vocabulary output head is retained.

The built-in recipes are ordinary Python functions in
[`official_recipes.py`](../tools/convert/official_recipes.py):

| Recipe | Main representation choices | Additional source |
|---|---|---|
| `mistral5_nano` | BF16 text matrices, checkpoint MXFP8 scales and native MXFP4 routed experts | None |
| `muse_glimmer_1_5_nvfp4` | Meta's NVFP4 release as stored, with its MXFP8 vision tower and DFlash2 drafter ([guide](muse-glimmer.md)) | `dflash2` for the drafter |
| `muse_glimmer_1_5_int8` | Meta's BF16 release with every text matrix in `q8_g128_fp16` (the scale of a group of 128 its largest value / 127), the embedding and norms in BF16; the NVFP4 release's vision tower and drafter as stored ([guide](muse-glimmer.md#8-bit-weights)) | `vision` (the NVFP4 release) for the tower, `dflash2` for the drafter |
| `qwen3_6_27b` | Q4/Q5 projections, Q6 vocabulary weights | None |
| `qwen3_8_27b` | Q4/Q5 projections, Q8 vocabulary weights | None |
| `qwen3_8_27b_q6` | Q4/Q5 projections, Q6 MLP gate/up, Q8 vocabulary weights | None |
| `qwen3_6_35b_a3b` | Q4 experts, Q5/Q6 expert down, Q8 shared/projection weights | None |
| `qwen3_6_27b_nvfp4` | Imported NVFP4, selected BF16 projections, Q8 vocabulary weights | `quantized` |
| `qwen3_8_27b_nvfp4` | Imported NVFP4/FP8, FP8 embedding generated from BF16 | `quantized` |
| `qwen3_8_27b_nvfp4_nvidia` | NVIDIA's ModelOpt mixed NVFP4/FP8 27B exports (`nvidia/Qwen3.8-27B-NVFP4`, and `-NVFP4-QAD`, whose GDN projections are NVFP4 in 38 of 48 layers) in the formats of NInfer's official 27B artifacts: every text projection imported in its stored encoding, NVFP4 (A4 permitted) or per-tensor FP8 (A8 permitted), their FP32 scales as a divisor and BF16 row scales (below); FP8 embedding from BF16, Q8 vocabulary weights (A16) re-quantized from the NVFP4 head; an MTP stem the checkpoint lacks from `mtp` (below); a selected DFlash2 drafter stores its MLP gate/up as NVFP4 (`nvfp4_mse`, A16) and the rest as Q8 | `quantized`; `mtp` when the checkpoint has no MTP stem |
| `qwen3_8_27b_nvfp4_nvidia_exact` | The same exports bit-exact (below): NVFP4 as `nvfp4_mul` with NVIDIA's multiplier and input scale (W4A4), FP8 as `fp8_e4m3fn_row_f32` with its static input scale (W8A8), the NVFP4 head as `nvfp4_mul`, every BF16 tensor (embedding, vision) kept; only the drafters re-quantized | `quantized`; `mtp` when the checkpoint has no MTP stem |
| `qwen3_8_27b_nvfp4_orcarouter` | orcarouter GPTQ layout: imported NVFP4 MLP for layers 0–55, imported FP8 for the last eight layers' MLP and every attention/GDN projection, FP8 embedding and vocabulary weights from BF16 | `quantized` |
| `qwen3_8_flash_next_nvfp4` | Qwen3.8-Flash-Next recipe A: every tensor as NVIDIA stores it (routed experts as exact `nvfp4_mul` banks, the FP8 n-gram table in its own volume); only the MTP drafter re-quantized (Q8 projections, Q4 experts) ([guide](qwen3_8-flash-next.md)) | None |
| `qwen3_8_flash_next_nvfp4_dense8` | Recipe B (Dense8): recipe A plus Q8 for the dense projection classes that dominate per-token weight reads (GDN, QSA output, shared experts, hyper-connection mixers, PLE projections, `lm_head`) | None |
| `qwen3_8_flash_next_nvfp4_qad` | NVIDIA's Qwen3.8-Flash-Next-NVFP4-QAD, bit-exact: routed experts as recipe A's W4A4 `nvfp4_mul` banks, the NVFP4 shared experts as one-record banks of the same layout (W4A4, run as the routed call's last job), MXFP8 GDN/QSA/indexer projections as `fp8_e4m3fn_g32_e8m0`, every BF16 tensor kept, recipe A's FP8 n-gram volume (`--ngram-reuse`); only the drafter re-quantized ([guide](qwen3_8-flash-next.md#nvidia-nvfp4-qad-checkpoint)) | None |
| `qwen3_8_flash_next_nvfp4_qad_dense8` | The same, plus `q8_g32_fp16` for the classes still BF16: hyper-connection mixers, PLE projections, final mixer and `lm_head` | None |
| `qwen3_8_flash_next_fp4_local` | NVIDIA's QAD Qwen3.8-Flash-Next-FP4-Local, bit-exact: `nvfp4_mul` expert banks (NVFP4-CSF scales restored) with their calibrated activation scales, run W4A16 by default and W4A4 with `--expert-a4-activations`, MXFP8 GDN/QSA/shared-expert projections as `fp8_e4m3fn_g32_e8m0`, the NVFP4 vision MLPs and merger as dense `nvfp4_mul` in `nvfp4_rg16_v1`, FP32 norms kept, the NVFP4 n-gram table in its own volume; only the drafter re-quantized ([guide](qwen3_8-flash-next.md#nvidia-fp4-local-checkpoint)) | None |

These names select conversion choices. Runtime execution is selected from the architecture,
configuration and actual bindings stored in the artifact. `--name` sets the public model name;
it does not select kernels.

`qwen3_8_27b_q6` differs from `qwen3_8_27b` in one place: the MLP gate and up projections carry Q6
instead of Q4. Those two parameters are 43% of the text weights, and at 4.25 bits per weight Q4
leaves precision unused there (11.5% relative weight error against 2.6% for Q6 at 6.25 bits per
weight). The vocabulary endpoints deliberately stay Q8, which at 8.5 bits per weight already
outranks Q6.

```bash
python3 -m tools.convert \
  --model /path/to/Qwen3.8-27B \
  --recipe qwen3_8_27b_q6 \
  --components text,vision,mtp \
  --resource chat_template.jinja=tools/chat_templates/qwen3_8.jinja \
  --proposal \
  --name qwen3.8-27b-q6 \
  --out models/qwen3_8_27b_q6.ninfer
```

Measured with `infernix-perplexity` over a 47,917-token corpus at `--context 4096 --stride 2048`
with `--kv-dtype int8`, this artifact scores 1.520765 against 1.524538 for `qwen3_8_27b` and
1.530857 for `qwen3_8_27b_nvfp4`.

The FFN evaluates a Q6 gate/up pair through its existing materialized decomposition (the generic
`linear` op followed by `silu_mul`) rather than the fused `linear_swiglu` op, which has no Q6
variant. That decomposition costs nothing measurable: forcing the fused Q4 route through the same
decomposition moves the corpus perplexity from 1.524538 to 1.524618.

For a Qwen3.8-27B NVFP4/FP8 artifact with DFlash2:

```bash
python3 -m tools.convert \
  --model /path/to/Qwen3.8-27B \
  --recipe qwen3_8_27b_nvfp4 \
  --source quantized=/path/to/Qwen3.8-27B-NVFP4 \
  --source dflash2=/path/to/Qwen3.8-27B-DFlash2 \
  --components text,vision,mtp,dflash2 \
  --resource chat_template.jinja=tools/chat_templates/qwen3_8.jinja \
  --proposal \
  --name qwen3.8-27b \
  --out models/qwen3_8_27b_nvfp4.ninfer
```

MTP and Vision use the main source. DFlash and DFlash2 use the corresponding named source, supplied
as `--source dflash=PATH` or `--source dflash2=PATH`. An artifact may contain several optional
components; the Engine loads only the ones selected at startup, including at most one speculative
backend. Component availability and startup selection are independent.

A drafter can instead be copied byte for byte from an existing artifact of the same target
geometry: `--graft dflash2=ARTIFACT` (or `dflash=`) keeps that artifact's stored objects, bindings
and Uses, and the new artifact's own heads read the drafter's final hidden state, as a converted
drafter's. The copy is refused unless its bindings and Uses are exactly those of a drafter of its
config over the new target. A grafted drafter is not also named in `--components` or `--source`.

When upstream republishes one component and keeps every other tensor (Qwen4-35B-A3B's MTP drafter on
2026-12-07), `--refresh mtp=ARTIFACT` converts only that component's objects again and copies every
other object of the existing artifact byte for byte. Give the recipe, components, sources and options
the artifact was converted with (its `.conversion.json` records them): every refreshed object must
keep its id, format, layout and shape, and each refreshed parameter its binding and Uses, or nothing
is written. An object a kept parameter or kept Use also reads (an activation divisor shared between the
drafter and the main model, for example) cannot be refreshed alone: name every component that reads
it. `--refresh text=ARTIFACT` also converts the copies of the text head again, the proposal head and the
2-bit head screens, and is refused without the `--proposal` and `--screen-heads` options they were made
with. The new artifact keeps the existing directory, n-gram binding and grafts, records the
refresh under `provenance.refreshed`, and gets its own `artifact_id`. Several components are named
with commas (`--refresh mtp,dflash2=ARTIFACT`); each must also be in `--components`.
For NVIDIA's QAD 27B, whose export keeps the MTP decoder layer but omits its stem (`mtp.fc` and the
three MTP norms; the layer is byte for byte `nvidia/Qwen3.8-27B-NVFP4`'s), the stem comes from a
Safetensors file holding those four tensors. Its bit-exact conversion:

```bash
python3 -m tools.convert \
  --model /path/to/Qwen3.8-27B-NVFP4-QAD \
  --recipe qwen3_8_27b_nvfp4_nvidia_exact \
  --source quantized=/path/to/Qwen3.8-27B-NVFP4-QAD \
  --source mtp=/path/to/mtp-stem.safetensors \
  --graft dflash2=/path/to/qwen3_8_27b_nvfp4-nvidia.ninfer \
  --components text,vision,mtp \
  --resource chat_template.jinja=tools/chat_templates/qwen3_8.jinja \
  --proposal \
  --device cpu --workers 8 \
  --name qwen3.8-27b-nvidia-nvfp4-qad \
  --out models/Qwen3.8-27B-NVIDIA-NVFP4-QAD-Infernix.infernix
```

`qwen3_8_27b_nvfp4_nvidia_exact` keeps every word and FP32 scale NVIDIA stores: NVFP4 as `nvfp4_mul` in
`block_scale_k16_m128x4_v1` (its `weight_scale_2` the multiplier, its `input_scale` the A4 inputs'
activation scale), per-tensor FP8 as `fp8_e4m3fn_row_f32` (`weight_scale` in every row, `input_scale`
the static A8 scale), the NVFP4 head likewise, and the BF16 embedding and vision tower as stored; only
the drafters are re-quantized. The engine runs these with NVIDIA's served arithmetic: 4-bit NVFP4 and
static 8-bit FP8 prompt activations (fl32(1 / `input_scale`) encodes, fl32(`input_scale` ×
`weight_scale_2`) scales an NVFP4 product), 16-bit decode, and `--a16-activations` for 16-bit
everywhere. Its artifact is Infernix-only: NInfer has neither form at these shapes.

`qwen3_8_27b_nvfp4_nvidia` writes the formats of NInfer's official 27B artifacts instead. Its NVFP4 and FP8 words are imported as
stored, but two of their FP32 scales are not: an NVFP4 matrix keeps the FP32-rounded reciprocal of
`weight_scale_2` as its divisor, and an FP8 matrix its per-tensor `weight_scale` rounded to BF16 in
every row (on the QAD checkpoint only 2 of 306 NVFP4 global scales are powers of two, and BF16
rounding rescales 89 of its 94 FP8 matrices, by up to 0.33 %), and it re-quantizes the head to Q8
(16-bit activations: NInfer serves the vocabulary projection in Q8, Q6 or FP8, and Q8 scored 0.0026
nats/token closer to the exact head than row-scaled FP8 on the QAD's quick corpus, for 0.5 % of NInfer's
decode), the embedding to row-scaled FP8 and the vision tower to grouped formats.

A Qwen3.8-Flash-Next DFlash2 drafter is converted on its own, into a companion artifact that runs
beside any Flash-Next artifact (`--spec dflash2 --draft-model FILE`): `--components dflash2` alone,
with `--model` naming any Flash-Next checkpoint for its config and tokenizer (no weights are read
from it):

```bash
python3 -m tools.convert \
  --model /path/to/Qwen3.8-Flash-Next-FP8 \
  --source dflash2=/path/to/Qwen3.8-Flash-Next-DFlash2 \
  --components dflash2 \
  --recipe qwen3_8_flash_next_dflash2 \
  --name Qwen3.8-Flash-Next-DFlash2-Infernix \
  --out models/Qwen3.8-Flash-Next-DFlash2-Infernix.infernix
```

The recipe stores the drafter as NInfer's official Qwen3.8-27B artifact stores its DFlash2:
`q8_g32_fp16` projections (absmax scales; the context K/V projections share the block's K/V words),
BF16 dynamic-convolution kernel projections, selector projection and codebooks, norms and base
kernels. The drafter reuses the main artifact's token embedding and its text or proposal head, so
the companion holds none of them (776 MB). See [container §4.3](maintainer/artifact-container.md#43-companion-artifacts).

A DSpine drafter (Tencent's `Qwen3.8-27B-DSpine-b16`) converts from its own checkpoint into a standalone artifact
that runs beside a Qwen3.8-27B artifact (`--spec dspine --draft-model FILE`, [DSpine](maintainer/dspine.md)):
`--components dspine`, `--model` naming the drafter's checkpoint:

```bash
python3 -m tools.convert \
  --model /path/to/Qwen3.8-27B-DSpine-b16 \
  --components dspine \
  --recipe qwen3_8_27b_dspine_nvfp4 \
  --name Qwen3.8-27B-DSpine-b16-Infernix \
  --out models/Qwen3.8-27B-DSpine-b16-Infernix.infernix
```

The converter derives the code bridge's projection (the gate, predecessor-gate and value weights, one below the
other) and its sender table (each token's normalized code times the predecessor-gate and value weights, formed in
FP64 and rounded to BF16 once) from the checkpoint. `qwen3_8_27b_dspine_q8` stores every layer projection and the
feature projection `q8_g32_fp16`, the context K/V sharing the layer's K/V words, and the bridge BF16 (2.27 GiB:
NInfer-all's `dspine_q8` byte for byte but for the sender table's rounding, in 0.006 % of its bytes).
`qwen3_8_27b_dspine_nvfp4_mlp` stores the layers' MLP in NVFP4 (16-bit activations; 1.64 GiB), and
`qwen3_8_27b_dspine_nvfp4` the attention output, MLP and feature projection too (1.53 GiB); both keep the fused
query/key/value in Q8, which the drafter's query/key/value Op and the fused context materialization read.
`qwen3_8_27b_dspine_nvfp4` is the recommended one: on an RTX 5090 it decoded fastest of the three in every measured
case (0.9-2.2 % faster than Q8, 0-0.5 % faster than NVFP4-MLP) and leaves the most VRAM for KV cache, with 0.4-1.0 %
fewer accepted drafts than Q8 on varied text. The drafter only proposes tokens the model verifies, so its format
changes acceptance and speed, never output.

Tencent's DSpine2 drafter of Qwen4-35B-A3B ([tencent/Qwen4-35B-A3B-DSpine2-b8](https://huggingface.co/tencent/Qwen4-35B-A3B-DSpine2-b8/tree/52c91fbb36fb9e9e6de6300869b931fd9b18c97e), revision
`52c91fbb`; the repository has held another version since 25 December 2026, which the converter refuses)
converts from its own checkpoint into a standalone artifact that runs beside any Qwen4-35B-A3B artifact
(`--spec dspine --draft-model FILE`, [DSpine2](maintainer/dspine2.md)):

```bash
python3 -m tools.convert \
  --model /path/to/Qwen4-35B-A3B-DSpine2-b8 \
  --components dspine2 \
  --recipe qwen4_35b_a3b_dspine2_nvfp4 \
  --name Qwen4-35B-A3B-DSpine2-NVFP4-Infernix \
  --out models/Qwen4-35B-A3B-DSpine2-NVFP4-Infernix.infernix
```

It stores neither the embedding nor the head (the model's bind at load). The converter folds the reference's gates and
scales into their projections (each product formed in FP64 and rounded to BF16 once), concatenates the projections
that read one input, and refuses a checkpoint whose config asks for other mathematics than Tencent's reference.
`qwen4_35b_a3b_dspine2_nvfp4` (recommended, 389 MB, published as
[Qwen4-35B-A3B-DSpine2-NVFP4-Infernix](https://huggingface.co/wallawalla47/Qwen4-35B-A3B-DSpine2-NVFP4-Infernix)) stores the 14 projection shapes the NVFP4 linear registers for it
in NVFP4 (MSE scales, 16-bit activations) and the rest Q8; `_nvfp4_mlp` only the MLP (570 MB), `_q8` every projection
Q8 (664 MB) and `_bf16` the checkpoint's values (1.25 GB). On an RTX 5090 the three quantized ones decoded within 2 %
of each other greedy, and Q8 11 % slower sampled at one request; NVFP4 leaves the most VRAM for KV cache.

Inkling 2 Mini's DFlash2 drafter ([incoai/Inkling-2-Mini-DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2))
converts the same way into a companion of any Inkling 2 Mini artifact (`--spec dflash2 --draft-model FILE`), with
`--model` naming an Inkling 2 Mini checkpoint or a folder holding only its `config.json` and tokenizer (no weights
are read from it) and the recipe `inkling2_mini_dflash2_nvfp4_mlp` (the recommended one, published in the `drafter`
folder of [wallawalla47/Inkling-2-Mini-Infernix](https://huggingface.co/wallawalla47/Inkling-2-Mini-Infernix/tree/main/drafter)):

```bash
python3 -m tools.convert \
  --model /path/to/Inkling-2-Mini \
  --source dflash2=/path/to/Inkling-2-Mini-DFlash2 \
  --components dflash2 \
  --recipe inkling2_mini_dflash2_nvfp4_mlp \
  --name Inkling-2-Mini-DFlash2-NVFP4-MLP-Infernix \
  --out models/Inkling-2-Mini-DFlash2-NVFP4-MLP-Infernix.infernix
```

The drafter's blocks start from the main artifact's normed token embeddings and draft from its text head or the
`--lm-head-draft` shortlist, so the companion holds neither. The converter checks the drafter's `target_config`
(architecture, hidden size, vocabulary, layers and the loop's 48 visits) against the checkpoint's, and the engine
checks it against the artifact's at load. `inkling2_mini_dflash2_nvfp4_mlp` stores every layer's MLP (gate/up and
down) in NVFP4 (`nvfp4_mse`, run with 16-bit activations) and the rest as the Flash-Next recipe does (515 MB);
`inkling2_mini_dflash2` stores it all that way, the MLP in `q8_g32_fp16` (635 MB). Against the Q8 companion the
NVFP4-MLP one took the same wall time over the agentic replay (-0.08 %), leaves 1.3 % more KV tokens and drafts 2-3 %
faster, but accepts slightly fewer drafts: on short prompts it ran 0.9-1.8 % slower
([measured](inkling2-mini.md#speed-and-memory-against-dspark)).

## Change part of a recipe

Save the following as `my_recipe.py`:

```python
from tools.convert.official_recipes import qwen3_6_27b


def configure(model, recipe, sources):
    qwen3_6_27b(model, recipe, sources)
    recipe.assign(
        "text/layers/0/mlp/down",
        format="q6_g64_fp16",
        method="grouped_absmax",
    )
```

Run it with the same source and component selection:

```bash
python3 -m tools.convert \
  --model /path/to/Qwen3.6-27B \
  --recipe my_recipe.py \
  --components text,vision,mtp \
  --proposal \
  --out models/my_qwen.ninfer
```

The default entry function is `configure`; `--recipe my_recipe.py:customize` selects another
function. Alternatively, use an official `--recipe` and put only the changes in an `--override`
file. Overrides run after the base recipe and optional proposal-head setup.

`model.parameters` maps logical names to their shape, source and mathematical inputs. To see the
available names for your selected components, a recipe can print them:

```python
for name, parameter in model.parameters.items():
    print(name, parameter.shape, parameter.inputs)
```

`recipe.assign` accepts one name, a list of names, or shell-style patterns such as
`text/layers/*/mlp/down`. A selector that matches nothing fails. Assignments run in Python order;
later assignments replace only the explicitly supplied choices. Changing `format` does not
automatically change `method`. Use `layout="auto"` to select the registered layout for the format
when overriding an earlier explicit layout choice.

The principal choices are:

| Argument | Meaning |
|---|---|
| `format` | Persistent numeric format |
| `layout` | Physical encoding; inferred from format unless explicitly set |
| `method` | Built-in method name or Python callable |
| `source` | Logical values or encoded rows from the selected source |
| `parameters` | JSON-serializable numerical parameters passed to the method |
| `rows=(begin, end)` | Override complete leading-axis rows in a half-open range |
| `activation_policy` | Permission for activation precision at the parameter's mathematical inputs |

For example, `rows=(0, 128)` can give the first 128 rows a different format. This creates multiple
physical parts when necessary. The container can represent that result; the intended Op must also
support consuming those parts. Current native projections generally require a contiguous parent
region, so arbitrary splits of one projection are not automatically executable.

## Formats, methods and activation precision

The converter currently writes these formats:

| Format | Built-in method for floating-point input | Import of already encoded input |
|---|---|---|
| `bf16`, `fp32`, `int32` | `cast_direct`, `cast_exact` | Direct words through the source reader |
| `q2_g64_fp16`, `q4_g64_fp16`, `q5_g64_fp16`, `q6_g64_fp16`, `q8_g32_fp16`, `q8_g128_fp16` | `grouped_absmax` (`grouped_mse` for some drafters) | Supply a custom method/source if needed |
| `fp8_e4m3fn_row_bf16` | `fp8_row_maxabs` | `import_encoded` |
| `fp8_e4m3fn_g32_e8m0` (MXFP8) | None | `import_encoded` (ModelOpt MXFP8 sources) |
| `nvfp4` | `nvfp4_absmax`, `nvfp4_mse` | `import_encoded` |
| `nvfp4_mul`, `fp8_e4m3fn_row_f32` | None | Exact imports of NVIDIA's words and FP32 scales |
| `mxfp4_e2m1_g32_e8m0`, `fp8_e4m3fn_b128` | None | Exact expert-bank imports |
| `ggml_*` blocks | None | GGUF blocks stored as they are |

`grouped_absmax` stores one FP16 scale per group and signed integer codes. `fp8_row_maxabs` first
rounds input values to BF16, then produces E4M3FN codes and one BF16 multiplier per row.
Conversion rejects a row if the stored code times its multiplier would overflow the embedding gather's BF16 output.
`nvfp4_absmax` maps each 16-value group's largest magnitude to the largest E2M1 code (6) through
an E4M3FN group scale, with one FP32 divisor for the whole parent; `nvfp4_mse` evaluates every
positive finite E4M3FN group scale and keeps the one with the least squared reconstruction error
(ModelOpt's NVFP4 weight-MSE scale sweep), so it is never worse, group by group, than any fixed
max-magnitude target at the same divisor. Both round codes to nearest with ties to even. They quantize weights only: an `AllowA4` use still needs its activation
divisor supplied through `recipe.use`, so for an uncalibrated parent use `A16Only`.
`import_encoded` preserves compatible code and scale words, including NVFP4's matrix weight divisor.
For value conversion, the NVFP4 reader evaluates the represented E2M1 code times the block
scale divided by the FP32 divisor in binary64. A BF16 cast rounds once from that value.
At a rounding boundary this can change converted weights. Encoded imports retain their source words.
It does not dequantize and requantize them. `cast_direct` rounds exact binary64 source values (an
MXFP8 or weight-only NVFP4 matrix's) to BF16 once, to nearest even. `cast_exact` converts the same way
but fails when any stored value differs from its source value, as an FP32 tensor that BF16 cannot hold
would; the bit-exact NVIDIA 27B recipe (`qwen3_8_27b_nvfp4_nvidia_exact`) stores its kept tensors with it.

The exact numeric and packing rules are in [numeric formats](maintainer/tensor-formats.md) and
[storage layouts](maintainer/storage-layouts.md). Source format names alone do not establish
compatibility: scale direction, granularity, code meaning and axis order must also match.

Activation permissions are independent of the stored weight format:

| Policy | Permitted activation paths |
|---|---|
| `A16Only` | A16 |
| `AllowA8` | A16, A8 |
| `AllowA4` | A16, A8, A4 |

They permit choices; they do not force a kernel to use the lowest precision. A fused operation that
shares one activation across several projections must respect the intersection of their
permissions. `recipe.use(parameter, input_name, ...)` can set one mathematical input independently;
the names are available in `parameter.inputs`.

An NVFP4 A4 input requires a positive finite activation divisor. `import_encoded` obtains it from
the selected source, or a recipe supplies it through
`recipe.use(..., auxiliaries={"activation_input_divisor": value})`. Shared weights retain separate
Use records; sharing weights does not share calibration implicitly.

## Fused parents and logical projections

The Qwen adapter exposes Q, K, gate and V separately, even when they came from fused source tensors.
It also supplies finite packing groups for attention, GDN, MLP and MoE. Compatible selections are
packed into a shared parent automatically by the built-in methods.

For the Dense groupwise recipe, attention Q/K form one Q4 parent and gate/V form one Q5 parent.
The native fused Op receives two weights. To use the supported single-parent FP8 form, an override
can assign all four projections together:

```python
def configure(model, recipe, sources):
    for layer, kind in enumerate(model.config["layer_types"]):
        if kind != "full_attention":
            continue
        prefix = f"text/layers/{layer}/attention/"
        recipe.assign(
            [prefix + role for role in ("query", "key", "gate", "value")],
            format="fp8_e4m3fn_row_bf16",
            layout="auto",
            method="fp8_row_maxabs",
            activation_policy="AllowA8",
        )
```

Use this file as `--override` after `qwen3_6_27b` or `qwen3_8_27b`. It leaves the other parameters
under that recipe. The adapter handles source Q/gate row order; the override works with logical
projections. Changing their representation can change numerical results and the physical kernels.

For explicit organization, `recipe.group([names...])` concatenates compatible selections in the
given order, `recipe.separate(names)` disables automatic grouping for those parameters, and
`recipe.share(parameter, target)` binds equal-shaped parameters to the same physical data.
Explicit groups must be disjoint and use unsplit selections with matching format, layout, method
and method parameters. NVFP4 parents also require a common weight divisor. Automatic grouping is
limited to built-in methods; custom methods can request explicit groups.

Keep the vision tower's attention `query`, `key` and `value` (and their biases) in one group, in one
format: the native vision encoder takes them as one packed parent with a joined bias, so a recipe that
separates them, or gives them different formats or packing, converts but does not load.

Grouping chooses storage. Model execution code chooses the supported fused implementation. The
loader uploads the stored representation, without repacking an inconvenient arrangement.

## Read another source

`--model` supplies the main config, default resources and the source named `base`. Add other
Safetensors sources with repeated `--source NAME=PATH`; they are opened when used. Single-file
Safetensors and indexed shards are supported. Additional tensor-only sources can omit model config;
sources carrying config are checked against the relevant model geometry.

To replace a logical parameter from another compatible checkpoint in a recipe:

```python
name = "text/layers/0/mlp/down"
recipe.assign(
    name,
    source=model.source(name, sources["alternate"]),
    format="q6_g64_fp16",
    method="grouped_absmax",
)
```

Supply `--source alternate=/path/to/alternate-checkpoint`. `model.source` applies the architecture's
source-name and axis mapping, including Q/gate extraction. The built-in compressed-tensors reader
understands the implemented per-row FP8 and NVFP4 code/scale conventions. It can expose decoded
values for another quantizer or encoded rows for exact import.

For another file format or quantization convention, provide a `LogicalSource`. Its value reader
accepts flat C-order element bounds and returns exactly that range. For example, a recipe can read
a logical matrix from a NumPy file stored beside the recipe:

```python
from pathlib import Path
import numpy as np
import torch
from tools.convert.sources.logical import LogicalSource


def configure(model, recipe, sources):
    name = "text/layers/0/mlp/down"
    path = Path(__file__).with_name("mlp-down.npy")
    data = np.load(path, mmap_mode="r")
    if tuple(data.shape) != model.parameters[name].shape or not data.flags.c_contiguous:
        raise ValueError("mlp-down.npy must have the logical shape and C-order storage")

    def read_values(begin, end):
        values = data.reshape(-1)[begin:end].astype(np.float32, copy=True)
        return torch.from_numpy(values)

    source = LogicalSource(tuple(data.shape), str(path), read_values)
    recipe.assign(name, source=source, format="q6_g64_fp16", method="grouped_absmax")
```

Use this as an override. The NumPy file must already follow the logical row/column order. For an
unfamiliar quantized source, its reader performs the corresponding decoding before returning
values. To preserve existing compatible encoded words, also provide `read_encoded` returning
`EncodedRows`, and the format's required divisor accessors. Their definitions are in
[`sources/logical.py`](../tools/convert/sources/logical.py).

## Import a GGUF bit-exactly

`--gguf` imports a llama.cpp GGUF's stored blocks as they are, with no dequantization and
re-quantization, so the artifact runs exactly the weights llama.cpp runs from that file. Two
architectures are supported: Qwen3.8-Flash-Next (see
[its guide](qwen3_8-flash-next.md#gguf-import-ista-daslab-gsq-rco-iq3_s)), and Qwen3.5 dense
(`qwen35`) GGUFs in `Q8_0`, text only. For the second, `--model` needs only the checkpoint's
config and tokenizer files:

```bash
python -m tools.convert --model /path/to/Qwen3.8-27B-config-only \
  --gguf /path/to/Qwen3.8-27B-Q8_0.gguf --recipe qwen3_5_gguf_q8_0 \
  --device cpu --out out/qwen3_8_27b_gguf_q8_0.infernix
```

Each Q8_0 block becomes the identical `q8_g32_fp16` word, including the token embedding and
the head. The F32 gating projections and every vector keep their exact values.
[`tools/convert/qwen3_5_gguf.py`](../tools/convert/qwen3_5_gguf.py) undoes llama.cpp's export
transforms and checks each one: the `+1` on the norms, the gated delta-net's tiled value-head
order (rows and whole output-projection column blocks), `-exp(A_log)`, and the squeezed
convolution. The GGUF's metadata must agree with the config. The MTP block and any mmproj are
not imported, and the recipe refuses other ggml formats.

Both architectures take the tokenizer from `--model` but the embedding and head rows from the GGUF,
so the importer compares the GGUF's `tokenizer.ggml.tokens` with that tokenizer ID by ID and refuses
any difference (a same-size vocabulary in another order would otherwise pair rows with the wrong
tokens). llama.cpp's trailing `[PAD<id>]` rows and byte tokens (`<0xNN>`) are read as such, and the
GGUF's bos, eos, padding and unknown IDs must name the tokens of those roles in
`tokenizer_config.json`. A GGUF without a `gpt2` token list is refused: use a GGUF written by
`convert_hf_to_gguf.py` from the same checkpoint, or the Hugging Face checkpoint itself. Repeated
`--gguf` files must be one complete llama.cpp split (`split.no`, `split.count`,
`split.tensors.count` agree and no index repeats), given in any order; a single file needs none.

This was checked on bartowski's Qwen3.8-27B `Q8_0` against Qwen's BF16 checkpoint:

- Sampled rows of every matrix role equal llama.cpp's Q8_0 quantization of the checkpoint's
  rows in Hugging Face order.
- `A_log` and `dt_bias` are exact on all 48 delta-net layers.
- The norms, convolutions and gating projections of seven layers are exact, except two gamma
  elements below 2^-16 that llama.cpp's binary32 `1 + g` rounded. The import keeps the GGUF's
  values there.

## Convert from a GGUF quant instead of the full checkpoint

The base `--model` checkpoint only needs to supply `config.json` and the frontend
resources (tokenizer, chat template, generation config); it does not need every
weight tensor present. If you already have a GGUF export of the model -- F16, or a
ggml quant level such as `Q8_0` or `Q4_K_M` -- an override recipe can read the actual
tensor values from that file instead of downloading the multi-gigabyte Safetensors
checkpoint again. Keep only the checkpoint's small config/tokenizer files locally, and
pass the GGUF file as a named `--source`:

```bash
python3 -m tools.convert \
  --model /path/to/checkpoint-config-only \
  --recipe qwen3_6_27b \
  --source quantized=/path/to/model-Q4_K_M.gguf \
  --override use_gguf_source.py \
  --out models/my_qwen.ninfer
```

`tools/convert/sources/gguf.py` reads the GGUF file (via the `gguf` package --
`pip install gguf`; it performs the actual block dequantization, since GGUF's quant
byte layouts are intricate enough that reusing the maintained ggml-org reader beats
reimplementing them) and exposes its tensors as FP32 values. Because GGUF tensor
names never match the HF Safetensors names a recipe's `source_name`s are written
against (`model.layers.0.self_attn.q_proj.weight` vs. `blk.0.attn_q.weight`), and
some architectures reorder tensors on export, `HFAliasSource` wraps a `GGUFSource`
with an explicit `{hf_name: gguf_name}` map (plus optional per-tensor transforms)
so it satisfies the same interface a recipe already expects from `sources["..."]`.

`use_gguf_source.py`:

```python
from tools.convert.sources.gguf import (HFAliasSource, qwen35_linear_attention_name_map,
                                        standard_dense_name_map)


def configure(model, recipe, sources):
    gguf_source = sources["quantized"]  # opened as a GGUFSource because the path ends in .gguf
    config = model.config
    prefix = "model.language_model."  # "model." for a text-only (non-vision) checkpoint
    name_map, transforms, shapes = standard_dense_name_map(
        config["num_hidden_layers"], tie_word_embeddings=config["tie_word_embeddings"], text_prefix=prefix)
    # The gated delta-net layers of the Qwen3.5 family, three of every four.
    for index, kind in enumerate(config["layer_types"]):
        if kind == "linear_attention":
            maps = qwen35_linear_attention_name_map(
                index, num_k_heads=config["linear_num_key_heads"], num_v_heads=config["linear_num_value_heads"],
                head_k_dim=config["linear_key_head_dim"], head_v_dim=config["linear_value_head_dim"], text_prefix=prefix)
            for whole, layer in zip((name_map, transforms, shapes), maps):
                whole.update(layer)
    quantized = HFAliasSource(gguf_source, name_map, transforms=transforms, shapes=shapes)
    for name, parameter in model.parameters.items():
        if parameter.source_factory is None:
            continue
        recipe.assign(name, source=model.source(name, quantized))
```

Parameters whose HF source name isn't in `name_map` (mixture-of-experts routing,
MTP, vision, ...) fail with a clear "no GGUF tensor mapped for ..." error rather
than silently reading the wrong bytes; extend `name_map`/`transforms` for those
before assigning them too. Where `--model` holds the checkpoint's weights as well,
you can also leave them with that source, by only looping over the names you've mapped.

### MTP, vision, and DFlash2 from GGUF

`--components text,vision,mtp,dflash2` works with GGUF sources too, matching a
normal multi-component conversion, though each component needs its own wiring:

- **MTP** is usually exported as a *separate* GGUF file (llama.cpp names these
  `mtp-*.gguf`), not fused into the main model's file. It appears as one more
  transformer layer appended after the base model's real layers (layer 64 for a
  64-layer model), reusing the same attention/MLP/norm tensor roles
  `standard_dense_name_map` already covers, plus four MTP-specific tensors.
  `qwen35_mtp_name_map(gguf_layer_index, hf_prefix=...)` builds that map --
  `hf_prefix="mtp."` when the MTP tensors are fused into the main checkpoint's
  state dict, or `hf_prefix=""` for a standalone MTP-only checkpoint whose
  tensors have no prefix. Pass it its own `--source mtp_quantized=mtp-*.gguf`
  and wrap that in its own `HFAliasSource`.

- **Vision** is exported as a separate `mmproj-*.gguf` file (GGUF architecture
  `clip`, not the text model's `qwen35`/`qwen35moe`) covering the ViT tower and
  the projector MLP. `qwen35_vision_name_map(depth, hidden_size=..., patch_size=...,
  temporal_patch_size=..., ...)` builds its name map from the checkpoint's own
  `vision_config`. It also needs a `--source vision_quantized=mmproj-*.gguf`.
  One tensor needs more than a name/value transform: the patch-embed Conv3d
  kernel's temporal dimension is split across two separate GGUF tensors
  (`v.patch_embd.weight` / `.weight.1`), which `HFAliasSource`'s `composites`
  argument reassembles by reading both from the underlying `GGUFSource` and
  stacking them -- see its docstring if you need the same pattern elsewhere.

- **DFlash2** needs no GGUF-specific code at all in the cases seen so far: it's
  a small enough draft head that a plain Safetensors checkpoint for it is the
  normal way to get one, and `tools.convert` already reads that natively via
  `--source dflash2=PATH` plus `--components ...,dflash2` -- the same mechanism
  `qwen3_8_27b_nvfp4`'s example in this doc already uses. An override recipe
  only needs to touch `dflash2/*` parameters if you actually have a GGUF export
  of the draft head to source them from instead.

All three name maps above were checked against a real checkpoint/GGUF pair on
this machine the same way `qwen35_linear_attention_name_map` was (see its
docstring): every tensor's dequantized GGUF value was compared back to the
original Safetensors value. MTP's own norm tensors turned out to need **no**
+1 shift (unlike the base model's layers -- verified, not assumed), vision
needs no shift at all (it's LayerNorm, not RMSNorm), and the patch-embed
temporal split reassembles to the exact original kernel. None of the three
cover mixture-of-experts tensors, and the vision map doesn't cover deepstack
layers (no checkpoint with those to verify against was available).

This keeps every format/method choice the base recipe already made (`qwen3_6_27b`
here); only the byte source for each parameter's values changes. Formats needing
higher source fidelity than the GGUF file provides will simply re-quantize its
already-lossy values -- e.g. re-deriving `q4_g64_fp16` from a `Q4_K_M` source
compounds two rounds of quantization error. Prefer the highest-fidelity GGUF you
have (F16 or `Q8_0`/`Q6_K`) as the source when the target format is more precise
than the GGUF's own quant level.

`standard_dense_name_map` only covers ordinary attention/MLP/norm tensors, and
`qwen35_linear_attention_name_map` one gated delta-net layer. Run
`python3 -m tools.convert.sources.gguf /path/to/model.gguf` to list every tensor
name, shape and ggml type in your file, and extend the map for anything it doesn't
cover -- mixture-of-experts routing/shared-expert tensors or MTP/nextn tensors.
Verify a full conversion's outputs (`tools.artifact.inspect`, then the
normal CLI/serving smoke test) before relying on it -- name-mapping mistakes for a
component this map doesn't cover fail as a missing-tensor error, but a wrong
element ordering for a component it does claim to cover would not.

## Write a conversion method

A method receives a `PrepareRequest` and returns `request.job(produce=...)`. Preparation validates
the target and determines auxiliary values. The `produce` function reads bounded source regions
and writes values or codes/scales through `TensorOutput`; the writer owns placement and file I/O.

This example adds explicit clipping before the existing grouped quantizer. It demonstrates the
method interface; the clipping threshold is a numerical choice made by the recipe author.

```python
import math
import torch
from tools.artifact.formats import QuantFormat, get_format
from tools.convert.quantization.groupwise import quantize_matrix


def clipped_grouped(request):
    if len(request.target.shape) != 2 or not isinstance(
        get_format(request.target.format), QuantFormat
    ):
        raise ValueError("clipped_grouped requires a grouped-integer matrix")
    limit = float(request.parameters["clip"])
    if not math.isfinite(limit) or limit <= 0 or request.rows_per_chunk <= 0:
        raise ValueError("clip and rows_per_chunk must be positive")
    n, k = request.target.shape

    def produce(output):
        for begin in range(0, n, request.rows_per_chunk):
            end = min(n, begin + request.rows_per_chunk)
            values = request.values(begin * k, end * k).reshape(end - begin, k)
            if not bool(torch.isfinite(values).all()):
                raise ValueError("source contains non-finite values")
            encoded = quantize_matrix(
                values.clamp(-limit, limit),
                request.target.format,
                device=request.device,
            )
            output.write_codes(begin, encoded.codes, encoded.scales)

    return request.job(produce=produce)


def configure(model, recipe, sources):
    recipe.assign(
        "text/layers/0/mlp/down",
        format="q6_g64_fp16",
        method=clipped_grouped,
        parameters={"clip": 1.0},
    )
```

Use this as an override. `request.values` traverses the prepared logical inputs in parent order,
including explicit groups. `output.write_codes` performs the registered packing and validates
codes/scales; the method should not duplicate that byte-layout logic. Direct output uses
`output.write_values`. Keep source blocks and temporary device tensors bounded to the method's
working set. `--rows-per-chunk` defaults to 512; custom methods own how they use it.

## Resources, files and inspection

Text includes `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja` and
`generation_config.json`. Vision adds its image and video processor configs. Resources come from
`--model`; `--resource ROLE=PATH` replaces a selected resource:

```text
--resource chat_template.jinja=/path/to/chat_template.jinja
```

`--resource sampling.json=PATH` adds the optional text resource `sampling.json`: a checkpoint's
recommended sampling presets, which the runtime uses as its defaults in place of the
architecture's (process flags and request fields still override them). It holds a `thinking` and a
`non_thinking` preset, each with `temperature` [0,2], `top_k` [1,20], `top_p` [0,1], `min_p` [0,1],
`presence_penalty` and `frequency_penalty` [-2,2], and optionally `repetition_penalty` (only 1: the
sampler has none), plus an optional `source` string. The converter and the runtime refuse a missing,
unknown or out-of-range value. [ornith-1.5-122b.json](../tools/convert/sampling/ornith-1.5-122b.json)
is Ornith-1.5-122B's model-card set and
[ornith-1.5-122b-uncensored.json](../tools/convert/sampling/ornith-1.5-122b-uncensored.json)
dealignai's Ornith-1.5-122B-UNCENSORED-NVFP4's.

The official conversion examples select these maintained templates:

| Model | Template | Defaults |
|---|---|---|
| Qwen3.6 Dense/MoE | [qwen3_6.jinja](../tools/chat_templates/qwen3_6.jinja) | thinking on; closed-turn reasoning omitted |
| Qwen3.8 27B and Flash-Next | [qwen3_8.jinja](../tools/chat_templates/qwen3_8.jinja) | thinking on; effort `xhigh`; closed-turn reasoning retained |

Use your own Jinja file to change the artifact's default template. A startup
[`--chat-template FILE`](cli.md#text-input) overrides the stored template.
`generation_config.json` is preserved; sampling presets remain determined by the architecture
and explicit application/request settings.

The default maximum file size is 32,000,000,000 bytes, including framing. Smaller artifacts remain
one file. Larger artifacts use an entry such as `models/my_qwen.ninfer` plus
`my_qwen.ninfer.part-0001`, `my_qwen.ninfer.part-0002`, and so on in the same directory. Pass only the
entry path to Infernix and keep all its recorded parts together. `--max-file-bytes` changes the limit.

Conversion writes `models/my_qwen.ninfer.conversion.json` alongside the artifact, recording sources,
methods, formats, component configs, files and timing. A method that measures what it converts adds that to
its `methods` entry as `report` (an MXFP4 expert bank: each expert matrix's scale spread), and a refresh
keeps the entries of the objects it copies. Existing output files are not overwritten. The
report is staged under a name of its own before the artifact is published, and a file already beside the
artifact is never touched; a Qwen4 artifact's n-gram volume is written just before its model is
published, so a failed conversion leaves neither. `--ngram-out` must not name the model, its report or
the volume's own `.tmp` staging file.
The report is useful for reproducing a recipe; the Engine reads the artifact itself.

```bash
python3 -m tools.artifact.inspect models/my_qwen.ninfer --objects --bindings
python3 -m tools.artifact.inspect models/my_qwen.ninfer --json
```

Inspection reads directory facts without running inference.

```bash
python3 -m tools.artifact.rename models/my_qwen.ninfer my_qwen.infernix
```

Renaming moves a whole file set in place, for example a `.ninfer` artifact to `.infernix`: the parts
take the new entry's names and the entry's file table is rewritten inside its existing directory
space, so no payload moves. `--numbered` names the files as numbered shards instead,
`my_qwen-00001-of-00003.infernix` (the entry, the file to open) to `my_qwen-00003-of-00003.infernix`.
The conversion report follows, with only its `output` and `files` entries (the moved files' paths)
updated; its provenance is copied as it is. The report is read and staged before anything moves, so an
unreadable report refuses the rename and the set stays as it was. Other sidecars (an n-gram volume, a
saved expert state) are listed and keep their names.

Conversion rejects missing logical coverage, invalid source geometry, unsupported encodings and
invalid method output. Actual Op
support is checked by consumers during preparation, resource queries, warmup or execution. A
valid file may need additional Op support before its chosen combination can run. Exercise the
phases and optional components you intend to use through the normal [CLI](cli.md) or
[serving](serving.md) route.
