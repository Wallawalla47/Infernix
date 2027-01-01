# Mistral 5 Nano reference (R1)

R1 runs Mistral's own vLLM fork on cut-down checkpoints on the RTX 5090 (WSL Ubuntu), and captures block outputs and
full-vocabulary logits for Infernix's per-block and logit checks. The rows it serves are listed in the
[design's R1 coverage matrix](../../../docs/maintainer/mistral5_nano-design.md#144-model-level-quality).

| File | Runs where | What it does |
|---|---|---|
| `build_slices.py` | Windows or WSL, Python 3.11 | Keeps the full vocabulary and selected blocks (default `4,5`, a GDP-only block and the first sparse MQA with its MoE). Writes `served/` with `qscale_weight` and `exact/` without it, each with an index and a `slice.json` manifest containing the weights' SHA-256. Reads a local checkpoint (`--source`) or Hugging Face ranges |
| `install_r1.sh` | WSL | Installs the fork at commit `16916ca8d880553d3fa46e40715654c1b6d2f2c3` from its precompiled base wheel (`5443de9e…`) with torch 2.14.0+cu130 |
| `run_r1.sh` | WSL | Copies a slice layout to the WSL disk and runs `r1_capture.py`, saving the command line, log, `report.json`, `ids.json` and `captures.pt` |
| `r1_capture.py` | WSL, the fork's venv | Applies the two SM120 patches (sparse-MQA capability; MXFP4 experts on the fork's Hopper path, MXFP4 × BF16), runs prefill + greedy decode, the extended prefill, and with `--repeat` the extended prefill again |
| `capture_checks.py` | CPU, NumPy | Checks row geometry and finite values, then measures per-stream errors, KL and top-1 agreement. Provides the isolated native wide-read control |
| `r1_prompt_ids.json` | – | The spike's 3,000 prompt ids (tekken v15, BOS first; text from the fork's Markdown docs), so later rows score the same tokens |

## Full-vocabulary comparison

From the repository root in WSL, build the two M1 layouts and convert the served layout once.
Both layouts keep the original `tekken.json` and all 262,144 rows of the embedding and output head.
The text configuration requires the original `mtp` settings. Neither slice includes MTP or vision weights.

```bash
source_dir=/mnt/e/Infernix-Models/sources/NemoChonk-Nano-95B-A7B-Preview
out=/mnt/e/Infernix/.local/nemochonk/slices/m1
python3.11 -I tools/mistral5/reference/build_slices.py "$source_dir" "$out" --source "$source_dir"
python3.11 -m tools.convert --model "$out/served" --recipe mistral5_nano --components text \
    --device cpu --out "$out/m1.infernix"
python3.11 -m tools.convert.verify_mistral5 --model "$out/served" --artifact "$out/m1.infernix"
```

Use this artifact for both Infernix weight sets. Only the fork loads the scale-stripped `exact/` layout.
After installing the fork with `tools/mistral5/reference/install_r1.sh /mnt/e/path/to/fork-clone`, capture R1-SB.

```bash
tools/mistral5/reference/run_r1.sh "$out/served" "$out/R1-SB" \
    --ids tools/mistral5/reference/r1_prompt_ids.json --kv-cache-dtype bfloat16 --repeat
tools/mistral5/reference/run_r1.sh "$out/served" "$out/R1-SB-native" \
    --ids tools/mistral5/reference/r1_prompt_ids.json --kv-cache-dtype bfloat16 --repeat \
    --native-wide-reads
```

Leave `VLLM_BATCH_INVARIANT` unset. The second run selects the native branch
only in the pinned fork's `wide_residual.wide_reads`. Check that
`native_gate_checks` is positive on that run. Keep both baselines. If their
greedy continuations differ, compare only positions with the same input history.

The report's `comparison` uses zero-based absolute input positions.
For N prompt tokens and G actual generated tokens, the first prediction
is at N−1 and the last at N+G−2. The pinned GPU runner samples the last
position first and then evaluates all prompt positions in chunks.
The report separates the additional sample from the prompt rows. It checks
every block at every input, including the initial prompt, and compares
the G decode logits with their corresponding extended prefill rows.
KL uses extended prefill as the reference. `repeat_vs_prefill` measures
repeat spread across the whole extended input. A missing repeat leaves
that comparison open.

Pass mixer positions in execution order. For the dense FFN check, build in a separate directory with
`--positions 0,4,5`. The pattern becomes `M-M*E`. The dense FFN has its own tensor position (1), while
the shortcut MoE moves with its mixer from position 5 to 3. Both suffixes occupy a DSA sharing slot.

## Diagnose the served A16 route

Use the same full-vocabulary slice for conversion and R1. Run the opt-in
Engine test in the checkout containing the native build. With the shell
variables above, one example on Linux is

```bash
export INFERNIX_TEST_MISTRAL5_SLICE="$out/m1.infernix"
export INFERNIX_TEST_MISTRAL5_R1="$out/R1-SB"
export INFERNIX_TEST_MISTRAL5_TRACE="$out/engine-sb"
build/tests/infernix_mistral5_pair_real_test
python3.11 -m tools.mistral5.upstream_check --source "$out/served" \
    --r1 "$INFERNIX_TEST_MISTRAL5_R1" --engine "$INFERNIX_TEST_MISTRAL5_TRACE" \
    --out "$out/served-a16-vs-sb.json"
```

Repeat with R1-SB-native and fresh trace and result paths. The test
requires a repeat capture. Scoring and forced decode must each match their
own block-by-block run bit for bit. The first draw must match scoring.
Native Mixed8 uses different Q8 reduction orders for prompt and decode,
so the test records later differences and requires a bitwise repeat of
forced decode. Exact weights and the lossless and reference routes still
require equality with scoring at every step. The reader checks the slice
digest, verifies the artifact against the source and reports the first
free-running mismatch. It continues comparing logits on the frozen
history after that point. Positions include the two sides of the
2,048-key transition when present.

For the BF16 dense control, repeat the R1-SB and R1-SB-native commands
with `"$out/exact"` as the fork input and R1-EB and R1-EB-native as
the output directories. Point the test at each new capture with a fresh
trace directory. Keep the same artifact and `--source "$out/served"`.
The test selects exact weights from the capture layout. The reader
hashes the served tensors after omitting only the scale entries and
checks that the result equals the fork's scale-stripped checkpoint.

For the lossless comparison set `INFERNIX_TEST_MISTRAL5_LOSSLESS=1`
for the Engine test with R1-EB, keeping a separate trace directory.
Unset it for A16. The fork's ordinary BF16 arithmetic can differ from
correctly rounded operations. This comparison alone cannot establish
correct rounding.

For M1 set `INFERNIX_TEST_MISTRAL5_REFERENCE=1` and leave the
lossless test switch unset. Use R1-SB and R1-SB-native in separate
fresh directories. The public Engine and tapped calls must resolve
to `mixed8` weights, BF16 KV and explicitly selected BF16 expert inputs.
The default MXFP8 expert activation route is a different comparison.

For R1-S8 (served) and R1-E8 (exact), use those respective slice
directories with `--kv-cache-dtype fp8_ds_mla --repeat`. Set
`INFERNIX_TEST_MISTRAL5_REFERENCE=1` and leave the lossless switch
unset. Each test uses the BF16 expert input override and the
`fp8-blocked` trunk cache. R1-E8 uses BF16 dense operands, while
R1-S8 converts the matrices with checkpoint scales to MXFP8.
Use `--source "$out/served"` for both artifact checks. Keep separate
capture and trace directories for each pairing. The projected V
control with `--probe-sparse` requires BF16 KV.

For first-block attribution, use a fresh capture with `--probe-gdp --repeat`
on a GDP-first slice and at most 128 prompt plus generated inputs. The
hooks start after generation, so they never sample unused fused decode
buffers. Run the paired test in M1 or lossless mode. The comparator adds
`first_gdp` with the two prefills and Engine trace at six boundaries.
Compare the generated IDs and untapped post-block streams to the original
capture before drawing conclusions. A boundary difference includes all
upstream errors and does not isolate its own arithmetic.

After the comparator verifies the pairing, run
`python tests/models/mistral5/check_gdp_trace.py --source SERVED --r1 CAPTURE --engine TRACE`
with Python 3.11. The CPU oracle checks every input feature and samples
the later operations on their actual Engine operands. Each triple is
the count checked, bit differences from the Engine, and numerical
differences from the fork. The alternate RMSNorm cast order is a
diagnostic control only.

The fork can still dispatch a fused RMSNorm inside its native wide
reads. Add `--native-wide-norm` to `--native-wide-reads --repeat --probe-gdp`
in a fresh capture for the separate `-native-norm` control. Only the
wide readout calls the pinned fork's IR native RMSNorm implementation.
It casts to the gain dtype before multiplication. Keep the original
controls and their own histories and repeat envelopes.

For the 4,5 pair, add `--probe-sparse` to a fresh repeat capture.
Run the same paired test and comparator. They report differences in
the actual ten expert IDs as sets, stream errors grouped by agreement,
and the effect of FP16 storage on each implementation's V values.
Use BF16 KV for the V control on both reference and lossless runs. Treat the
FP16 counts as a storage control, and the association between route
changes and stream errors as observational.

After verifying that pair, run
`python tests/models/mistral5/check_sparse_trace.py --source SERVED --r1 CAPTURE --engine TRACE`.
It evaluates the exact shortcut mixture, RMSNorm, router projection,
sigmoid and biased top ten on each set of saved post-GDP streams at
position zero and every route exchange. The gaps are between ranks
ten and eleven. The fork-side calculation is a counterfactual on its
inputs. Only Infernix must match that definition.

The sparse probe also records normalized gate inputs and the FP32
logits consumed by the fork's routing function. The checker reports
the expert IDs after changing only the norm to one BF16 cast after
gain (`single`), projecting the fork's actual normalized features
exactly (`on_gate`), and selecting directly on the fork's recorded
logits (`on_logits`). The `double_diff` and `single_diff` counts
compare each normalization to the fork's BF16 gate input. These
controls separate routing differences from upstream residual drift.

The two default diagnostics use A16 activations in Infernix. For R1-SB the fork
uses MXFP8 activations on selected projections. Treat every envelope
exceedance as a finding requiring attribution. This does not qualify
the design reference, the lossless route or full-model quality.

## Second-engine check on blocks 4 and 5

The standalone probe uses ggml-org/llama.cpp at
`80ca635e13fe0baadbb82861e5937b0400ce7ba2`. Build a CPU-only Release
library with `GGML_CUDA=OFF` and `BUILD_SHARED_LIBS=ON`. Compile
`llama_capture.cpp` as C++20 with the checkout's `include` and
`ggml/include`, linking to that build's llama and ggml-base libraries.
Use a clean Git checkout so ggml reports its commit. Leave the same
`nano-llama-capture` executable on PATH for comparison. The wrapper
hashes each physical GGUF shard, the probe and all outputs and records
the linked build, actual context, precision, vocabulary and forced rows.
Each check prints digest time. A completed full check writes
`llama-audit.json` for native comparisons. Recreate any older captures.
Use the pinned checkout's own converter under Python 3.11.

```sh
python -B "$LLAMA/convert_hf_to_gguf.py" "$SLICE/exact" --mistral-format \
    --outtype bf16 --outfile "$WORK/m1.gguf"
python -B -c 'import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
print(*(d["prompt"] + d["generated"][:-1]))' \
    "$SLICE/engine-R1-EB-lossless/engine.json" > "$WORK/history.txt"
python3.11 -B -m tools.mistral5.reference.llama_receipt "$WORK/m1.gguf" "$WORK/history.txt" "$WORK/capture"
PYTHONPATH="$LLAMA/gguf-py" python -B -m tools.mistral5.reference.llama_check \
    "$SLICE" "$WORK/m1.gguf" "$WORK/capture"
```

Run the checker from the repository root with the matching R1-EB
and Engine captures in `SLICE/R1-EB` and `SLICE/engine-R1-EB-lossless`.
Use a new capture directory each time. The probe bypasses text
rendering, records every token spelling separately and evaluates
the same history as a batch and as singleton steps with BF16 KV.
It uses eight CPU threads and disables flash attention. The checker
validates the source digest, GGUF tensor mapping including every
expert code and scale, and the paired inputs. It reports top-1
differences, maximum absolute error and KL from each reference
distribution to llama.cpp. The forced suffix in the fork and Engine
starts after batched prefill, while the probe's singleton run
processes even the prompt token by token.

This is an arithmetic diagnostic on the exact slice. The served
checkpoint's weight scales, MTP, image tower, chat encoding and
generation speed require separate comparisons.

### Full text trunk

Use the same checkout and CPU probe. Set `SOURCE` to the original
checkpoint directory and `ARTIFACT` to its Infernix conversion.
Use a fresh `WORK` directory. The pinned converter keeps BF16 values
and omits the projection scales, so the control is exact-weight
lossless scoring. The four histories are frozen IQS-1 prefixes.

```sh
python -B "$LLAMA/convert_hf_to_gguf.py" "$SOURCE" --mistral-format \
    --outtype bf16 --outfile "$WORK/trunk.gguf"
infernix-certify capture "$ARTIFACT" --corpus eval/corpora/iqs-1/manifest.json \
    --out "$WORK/exact" --windows 0,8,16,24 --tokens 129 --every 1
python -B - "$WORK" <<'PY'
import json, pathlib, subprocess, sys
d = pathlib.Path(sys.argv[1])
for s in json.loads((d / "exact.json").read_text(encoding="utf-8"))["sequences"]:
    ids = d / (s["id"] + ".ids")
    ids.write_text(" ".join(map(str, s["tokens"])), encoding="ascii")
    from tools.mistral5.reference.llama_receipt import capture
    capture(d / "trunk.gguf", ids, d / s["id"])
PY
PYTHONPATH="$LLAMA/gguf-py" python -B -m tools.mistral5.reference.llama_check \
    --full "$SOURCE" "$WORK/trunk.gguf" "$WORK"
```

The checker accounts for the 40 text blocks including standalone
dense FFNs, validates the omitted scales and matches token histories
and spellings. For each history it compares the first 128 next-token
distributions. KL is from the first engine to the second. ΔNLL is
second minus first on the actual next ID, in nats. This short comparison
does not test long-context retrieval or certify a serving profile.

### Locating chat drift

The full-model prefix diagnostic takes the same `exact.json`. It
checks the chat history in window 24 with a second forward pass
that records each block's three residual streams and every routed
expert ID. The marker file is written after all 128 vocabulary rows
agree with Engine scoring. Use a fresh directory for each mode.

```sh
for mode in reference hopper a16 a8 exact; do
    infernix_mistral5_pair_real_test --prefix "$ARTIFACT" "$WORK/exact.json" \
        "$TRACES/$mode" "$mode"
done
python -B -m tests.models.mistral5.check_prefix_trace "$SOURCE" "$ARTIFACT" \
    "$WORK" "$TRACES" --other a16 a8 hopper exact
python -B -m tests.models.mistral5.check_prefix_trace "$SOURCE" "$ARTIFACT" \
    "$WORK" "$TRACES" --base exact --other reference --llama
```

`reference` uses the served matrices with MXFP8 expert inputs and
`hopper` uses BF16 expert inputs. Both use exact products.
`a16` and `a8` use the same weights with native products. These
four paths use FP8-blocked KV. `exact` uses lossless arithmetic
on the stored BF16 matrices and BF16 KV. The final command also
requires the llama.cpp chat capture and checks the lossless trace
against `exact.f32` first.

Each JSON line reports the first differing block, the number of
expert substitutions ignoring rank, and KL from the base to the
other output. Layer RMS is taken over the position and stream
relative L2 errors. A changed route can amplify earlier differences.
The trace alone cannot identify which arithmetic was correct.

## Native generation on the audited histories

After the full weight, vocabulary and logit audit, use its exact
capture as the input. Run the public Engine for both profiles.
Use a fresh output directory for each. The same 512 distributions
must agree bit for bit between scoring, plain generation and
generation with one MTP draft on each profile. The request observes
every target logit and forces the next ID. Neither corrections nor
bonuses can change the next history.

```bash
for profile in exact served; do
    infernix_mistral5_pair_real_test --native "$artifact" "$folder/exact.json" "$out/$profile" "$profile"
    python3.11 -B -c "import json,sys; from pathlib import Path; from tools.mistral5.reference.llama_check import compare_native; [print('native',json.dumps(r,allow_nan=False)) for r in compare_native(Path(sys.argv[1]),Path(sys.argv[2]))]" "$folder" "$out/$profile"
done
```

The exact profile uses BF16 weights and KV. The served profile
uses the checkpoint's scale planes and INT8 KV. Both use A16
expert inputs. Only the former matches the weight and cache
formats of this llama.cpp conversion. Compare the served result
as a separate diagnostic. Neither run estimates free generation
throughput.

## Historical spike

The 2026-12-17 spike used a vocabulary prefix. Its logits have a different softmax denominator.
Reproduce its weights with `--positions 4,5 --vocab 32768` in a separate directory. Prefix slices omit
`tekken.json` and are for the fork alone.

| Layout | SHA-256 of `consolidated.safetensors` |
|---|---|
| `served` | `8eb0a3f25dd23d5401adc63ef51e240968cf94e030e84b100e8ce504245be430` |
| `exact` | `18d8e576bcff906a3ae5ff349e35bbd9145fcd396ac773b81d69680bc6567956` |
