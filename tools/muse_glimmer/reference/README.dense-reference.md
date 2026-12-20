# Independent Muse Glimmer 1.5 dense-logit reference

Quality only; do not run alongside another GPU benchmark. This runner needs
the dense quality plan/scorer in this directory. Verification and provenance
do not import an inference engine, start WSL, or use a GPU.

**Exact source roles.** Use [Meta's vLLM draft PR #75696](https://github.com/vllm-project/vllm/pull/75696)
fork commit `9a768a06047ee64ea7c9b8598d4f3c67e3174162` for official NVFP4
`10be8b0abc62ea899ac715f7d9ad29517b203604` (17,401,429,896 bytes across five
shards). Gold is [Transformers Muse](https://github.com/huggingface/transformers/blob/db29288bb61f29535a855fa8611cf7c6d4b2c74e/src/transformers/models/muse_glimmer/modeling_muse_glimmer.py#L1209)
commit `db29288bb61f29535a855fa8611cf7c6d4b2c74e` on official BF16
`4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa` (59,553,432,752 bytes across 12
shards). [Meta's pinned guide](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa/GETTING_STARTED.md)
names open draft PRs; stable engines knowing the architecture name need not
support the 1.5 packed embeddings. These are runtime smoke recipes, not
evidence that the pinned stacks have already run on this machine.

## First real row: Ubuntu WSL2, NVIDIA RTX 5090

Wait for an exclusive GPU lease. In Ubuntu, check
`/usr/lib/wsl/lib/nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv`.
Use the Windows-provided WSL driver, not a Linux kernel NVIDIA driver. Prepare
a dedicated editable Python 3.11+ checkout using the [pinned build setup](https://github.com/ruanslv/vllm/tree/9a768a06047ee64ea7c9b8598d4f3c67e3174162/docker).
The fork Dockerfile defaults to CUDA 13.2.1 and its build pyproject pins Torch
2.14.0; budget for the compatible CUDA/Rust/C++ build toolchain or editable
environment. A wheel-only install is intentionally rejected by the runner.

```bash
set -euo pipefail
CHECKOUT="$HOME/src/muse-vllm-reference"
VENV="$HOME/.venvs/muse-vllm-9a768a0"
uv venv --python 3.12 "$VENV"
source "$VENV/bin/activate"
git clone https://github.com/ruanslv/vllm.git "$CHECKOUT"
git -C "$CHECKOUT" checkout --detach 9a768a06047ee64ea7c9b8598d4f3c67e3174162
# In the dedicated CUDA/Torch environment, install the exact checkout editable:
#   cd "$CHECKOUT" && uv pip install -e . --torch-backend=cu132
python -c 'import vllm,sys; print(sys.executable, vllm.__file__)'

REF="$PWD/tools/muse_glimmer/reference/capture_dense_reference.py"
MODEL="$HOME/models/Muse-Glimmer-1.5-30B-NVFP4"
OUT="$HOME/muse-quality-reference"
mkdir -p "$OUT"
python "$REF" verify-source --precision nvfp4 --model "$MODEL" --receipt "$OUT/NVFP4.weights.json"
timeout --signal=INT --kill-after=45s 15m env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  VLLM_LOGGING_LEVEL=DEBUG python "$REF" capture --role external --model "$MODEL" \
  --receipt "$OUT/NVFP4.weights.json" --engine-checkout "$CHECKOUT" \
  --gpu-memory-utilization 0.72 --smoke --out "$OUT/vllm.smoke.json" 2>&1 | tee "$OUT/vllm.smoke.log"
```

The smoke holds out one of 13 raw IDs. The model sees exactly the first 12.
It must yield a finite 202,048-element FP32 row (808,192 bytes), not decoded
text or top-k. The separate smoke schema **cannot** pass as a held-out
capture. The runner requests TP1, one sequence, BF16 activation storage,
source-default nonquantized/BF16 KV, no drafter, 4,096 context, eager mode and
initial 0.72 VRAM cap (a starting budget, not measured usage). It records
which kernels actually serve the 52 quantized MLPs, rejecting Marlin
weight-only / emulation fallback on those layers for this reference role.
The external gate explicitly selects CUTLASS for W4A4 and Marlin for W4A16.
An alternate W4A4 backend (including fallback) is not this reference role.
Inspect the returned backend/version/memory metadata and log; do not claim
the observed build fits until it passes the smoke.

`raw_logits` means before sampling, but after the [native gain-then-cap](https://github.com/ruanslv/vllm/blob/9a768a06047ee64ea7c9b8598d4f3c67e3174162/vllm/model_executor/models/muse_glimmer.py#L1919).
`logprobs=-1` returns IDs for the whole vocabulary; the runner restores ID
order and rejects gaps, duplicate IDs and masked/nonfinite values. No
semantic processor is run on the exported row. Do not re-apply gain or cap.

To capture the full suite, first obtain role JSON with `provenance --role
external` plus the same model and receipt; freeze all role IDs in the plan.
Then use `--plan "$OUT/quality-plan.json" --expect-plan-sha256 <frozen SHA>`
instead of `--smoke`. Serial sparse prefixes bound peak output memory. If
repeated prefixes matter, compare overlapping short and SWA-boundary rows
cold vs reused, then opt into the *separate* `--prefix-cache` route on both
`provenance` and `capture`. This is not a throughput result. Full receipt
hashing is one-time per unchanged local copy. Re-run after moving/replacing
weights; don't hash during storage-sensitive work.

## BF16 gold on the same host if memory allows

BF16 needs about 55.46 GiB just for full weights. The verified machine has a
32,607 MiB RTX 5090 and about 95.8 GiB RAM total, but only about 30 GiB RAM
was free at preflight. Do not try full GPU residence. An explicit GPU/CPU
offload budget is provisional until proven; if the machine is busy, defer
or use a larger GPU. CPU-only requires separate explicit `--allow-cpu-only`
and enough free RAM for the entire model. Do not substitute smaller
precision to fit.

```bash
HF_CHECKOUT="$HOME/src/muse-transformers-reference"
HF_VENV="$HOME/.venvs/muse-transformers-db29288"
uv venv --python 3.12 "$HF_VENV"
source "$HF_VENV/bin/activate"
git clone https://github.com/huggingface/transformers.git "$HF_CHECKOUT"
git -C "$HF_CHECKOUT" checkout --detach db29288bb61f29535a855fa8611cf7c6d4b2c74e
# In a separate environment with compatible Torch:
#   uv pip install -e "$HF_CHECKOUT" accelerate safetensors numpy
GOLD="$HOME/models/Muse-Glimmer-1.5-30B"
hf download meta-models/Muse-Glimmer-1.5-30B \
  --revision 4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa --local-dir "$GOLD"
python "$REF" verify-source --precision bf16 --model "$GOLD" --receipt "$OUT/BF16.weights.json"
python "$REF" capture --role gold --model "$GOLD" --receipt "$OUT/BF16.weights.json" \
  --engine-checkout "$HF_CHECKOUT" --gpu-memory 24GiB --cpu-memory 40GiB \
  --offload-dir "$OUT/bf16-offload" --smoke --out "$OUT/transformers.smoke.json"
```

For the full suite, `logits_to_keep=[t-1,...]` performs one causal forward per
case and computes only selected output rows. No repeated long BF16 forwards,
no all-sequence vocabulary matrix, and no sampling. Verify overlapping rows
against short prefix scoring before the held-out run. The native calibrated
gain and cap remain in the model.

## Secondary SGLang and llama.cpp

Meta's [SGLang draft PR #59492](https://github.com/sgl-project/sglang/pull/59492)
is open, exact `ruanslv/sglang@871b8b40bbc70334b8384e1d7f8f60dcc05a7b00`.
Pin Torch 2.15.0/CUDA 13.4 and FlashInfer 0.7.7 per its pyproject; request
`--language-model-only --kv-cache-dtype bf16 --context-length 4096` and omit
speculation for text-only. Start two distinct optional diagnostic routes:
`--fp4-gemm-backend marlin` and `--fp4-gemm-backend flashinfer_cutlass`.
Auto on SM120 picks Marlin, which [bypasses MLP activation FP4](https://github.com/ruanslv/sglang/blob/871b8b40bbc70334b8384e1d7f8f60dcc05a7b00/python/sglang/srt/layers/quantization/modelopt_quant.py#L2293).
CUTLASS keeps checkpoint-calibrated W4A4 for MLP; the separate W4A16 method
still uses Marlin. [FlashInfer 0.7.7](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.7/flashinfer/gemm/gemm_base.py#L10098)
supports CUTLASS but **not** TRT-LLM FP4 GEMM on SM120. This runner does
not yet collect SGLang. Its native hook should tap [full post-model FP32](https://github.com/ruanslv/sglang/blob/871b8b40bbc70334b8384e1d7f8f60dcc05a7b00/python/sglang/srt/layers/logits_processor.py#L1651)
at the selected prefills, not rely on HTTP top-logprobs.

[Meta's official llama.cpp GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/916bf4e6737f6e99751310a7d4c569f21da516aa)
is INT4 Q4_K (text file 15,686,273,440 bytes,
SHA-256 `ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91`).
It is a useful secondary engine-plus-checkpoint comparison at [llama.cpp
v1.2.0](https://github.com/ggml-org/llama.cpp/releases/tag/v1.2.0),
`7b923e60af99239b876f33c192b736623ab573cf`, not exact ModelOpt NVFP4.
`llama_get_logits_ith` is a possible full-row transport for that distinct
route; do not use llama-perplexity's compressed KL base as the common
dense BF16 gold. No 5090 speed or quality result is implied by these routes.

### Resumable verified reference download

The repository's no-overwrite downloader is preferable to starting a fresh
copy after an interrupted BF16 download. From the repo root, the plan form
does not access the network or create a directory:

```text
python -m tools.muse_glimmer.reference.fetch_reference_assets --precision bf16 --source-root SOURCE_ROOT --plan
python -m tools.muse_glimmer.reference.fetch_reference_assets --precision bf16 --source-root SOURCE_ROOT --receipt NEW_BF16_RECEIPT.json
```

Omit the actual download during other GPU/build measurements: the official
snapshot takes about 59.58 GB including its small metadata files. The helper
does not overwrite an existing file or receipt, and validates all shard
hashes before publishing a receipt. Use the model directory printed by the
tool. A source receipt is specific to its filesystem view. If files were
downloaded on Windows but captured in WSL, run `verify-source` from WSL and
save a fresh receipt for that Linux mount; do not reuse the Windows path and
file-identity fields in a Linux capture.

### Optional teacher-alignment proof

For an actual boot smoke, append `--causal-proof exact` to the standalone
`capture --smoke` command, not a held-out capture. Two raw scoring rows
(query indices 8 and 11) precede the changed teacher `ids[12]` (771 →
1977). A passing receipt audits every FP32 word in the 202,048-token
row, with no top-K. The vLLM runner sends each exact `ids[:t]`
independently and audits the engine's echo; the native mutation and HF
selective-forward control really include the teacher and following text
in their longer forward, but cannot let these invisible tokens change
earlier logits. The two same-length future-bearing forwards must be
bit-identical. Their teacher NLL difference must equal the unchanged
row's original-minus-alternative teacher logit. If those teacher logits
tie, the fixture cannot prove a lookup difference and reports blocked.

HF input lengths can choose different BF16 kernels. Only if declared
**before** running may the standalone HF smoke instead use
`--causal-proof bf16-shape-1ulp`: one BF16 ULP is allowed for
short-prefix versus full-context shape only, both captures must
represent actual BF16 words, and the same-shape teacher mutation remains
bit-exact. This is not a quality decision and the score stage is
unchanged. The result appears in the smoke capture's
`observed_execution.causal_alignment`.

For a native CUDA control, make a request from the same binary/backend
pin used by the resident batch. Keep the standard scalar BF16 cache
attention for this deliberately tiny probe; an experimental attention
backend which refuses to report unexercised kernels is not eligible.

```text
python causal_alignment_probe.py native-request --native-build PIN_JSON --exporter EXE --signature muse.nvfp4.text.packed-scalar.v1 --out smoke.request.json
EXE --batch TARGET_ARTIFACT smoke.request.json NEW_RAW_DIRECTORY scalar
python causal_alignment_probe.py native-check --native-build PIN_JSON --exporter EXE --signature muse.nvfp4.text.packed-scalar.v1 --raw NEW_RAW_DIRECTORY --out smoke.causality.json
```

Execute the middle line only with the protected GPU lease. Its three
cases share the verified resident target but reset causal state; the
Python step verifies their actual raw IDs, query indices, artifact,
route, CUDA and ordered dense receipts before computing the proof.

### Resume the independent held-out capture across GPU leases

The full-run default remains unchanged. For the frozen cold reference
or BF16 gold role, use a persistent **role-specific** shard directory
on local storage instead of `--out` during GPU work:

```text
python capture_dense_reference.py capture <the same frozen role/model/receipt/checkout arguments> --plan PLAN --expect-plan-sha256 HASH --shard-dir ROLE_SHARDS --max-cases 2
python capture_dense_reference.py shard-status --role ROLE --plan PLAN --expect-plan-sha256 HASH --shard-dir ROLE_SHARDS
python capture_dense_reference.py assemble-shards --role ROLE --plan PLAN --expect-plan-sha256 HASH --shard-dir ROLE_SHARDS --out FINAL.json
```

In a lease, `--case NAME` may be repeated to choose its exact frozen cases
(e.g. one long case before budgeting two). Without it, pending cases are
visited in the original plan order. A restarted process validates and
skips every completed requested case; if none are pending, it opens no
model. Time each completed case from the progress receipt and leave
time for process startup and cleanup. If the lease is interrupted, only
the in-flight case is repeated: its hidden partial directory cannot
supply a score or displace a committed result. Never reuse the same
shard directory for another role, model, plan or execution profile.

There is no score truncation, tolerance change, or duplicate teacher
submission in the finalized manifest. Each atomically published case
records the exact plan, role, official receipt and raw ID/position row
identity, all full-vocabulary post-softcap bytes, the measured case time
and the observed runtime/kernel identity. Later leases must use the
same environment and placement. Shard mode deliberately refuses the
vLLM warm `--prefix-cache` profile: restarting it would change cache
history. Offline assembly requires all committed cases, checks every
shape/finite support/hash, and writes the ordinary dense-capture schema
in frozen order. It is not a quality pass. Put the assembled JSON and
binary outside the role shard directory; together both copies use about
345 MiB per role. A broken or tampered committed case fails closed rather
than being overwritten.

The 224 frozen cold vLLM prefixes total 139,306 input tokens, including
33,596 per long case; transporting full logits also creates about
45.3 million ID/value results. Even ignoring all startup and transport,
a single 18-minute lease would need about 129 effective prefix tok/s.
HF selective scoring does one forward per case (10,082 input tokens
total), but loading the 59.55 GB official BF16 model and CPU/GPU
placement can dominate; test one long case before choosing a lease size.
These are exact workload counts, not measured rates.

### Explicit CUDA-resident text / CPU-staged BF16 gold

For the 32-GiB RTX 5090 use the stock pinned conditional model with full,
verified immutable BF16 shards, not a stripped checkpoint or a different
attention implementation. The text-only call skips vision forward.
Storing the vision tower, adapter and projection on CPU saves their
3,843,691,520 bytes from CUDA without changing a text operation.
Accelerate's mixed map stores remaining text weights on CPU and
temporarily executes each layer on CUDA0; it is not a CPU-arithmetic
fallback. The explicit route refuses disk offload and requires the
observed CUDA hooks, untied head, 627 BF16 text tensors, actual nested
eager 39-local/13-global attention, separate CPU/GPU budgets, and BF16
output before FP32 transport. Stock FP32 rotary, normalization,
softmax reductions, and intentional buffers remain intact.

Start with **20** resident decoder blocks, plus untied head, embedding,
rotary and final norm permanently on CUDA. This maps 23.038 GiB of weights
to the GPU, stages 32.425 GiB on CPU including unused nontext weights, and
requires at least 5 GiB additional free CUDA space (an allowance, not a
measured peak). A 32-GiB name is not enough if that free margin is not
available. Do not increase residency until the longest case actually
fits and improves wall time. All original shard hashes must already be
verified. This route does not delete or rewrite vision data or offload
anything onto disk.

Use the same placement flag in provenance before freezing the plan; it
creates a distinct route, not an in-place change to a prior capture.
One example after full BF16 verification (under the existing GPU lease
for the capture commands):

```bash
python "$REF" provenance --role gold --model "$GOLD" --receipt "$BF16_RECEIPT" \
  --hf-text-resident-layers 20
python "$REF" capture --role gold --model "$GOLD" --receipt "$BF16_RECEIPT" \
  --engine-checkout "$HF_CHECKOUT" --hf-text-resident-layers 20 \
  --gpu-memory 24GiB --cpu-memory 40GiB --smoke --causal-proof exact \
  --out "$OUT/bf16-cuda20-smoke.json"
python "$REF" capture --role gold --model "$GOLD" --receipt "$BF16_RECEIPT" \
  --engine-checkout "$HF_CHECKOUT" --hf-text-resident-layers 20 \
  --gpu-memory 24GiB --cpu-memory 40GiB --plan "$PLAN" --expect-plan-sha256 "$PLAN_SHA" \
  --shard-dir "$OUT/bf16-cuda20" --case coast-record --max-cases 1
```

Record actual GPU name/SM, torch/Accelerate versions, device map, load
wall time and the first completed long-case duration before budgeting
the next lease. If BF16 prefix/full shape kernels differ in a smoke,
the only alternative is the independently predeclared one-BF16-ULP shape
control already documented; it does not relax same-shape teacher
mutation or held-out comparison.

The four longest cases each execute the same shape: 2,367 input tokens,
24 selected logits rows, 52 blocks, 32 query heads. Source-derived work
per long case is ~119.19 TFLOP in text linear/head products plus
~4.77 TFLOP for eager dense QK/PV; a single score plane is 341.96 MiB
in BF16 and a FP32 softmax plane 683.92 MiB. The 32 CPU-stored decoder
blocks require up to ~30.97 GB in weights crossing to CUDA each
forward; storage page faults and per-module copy overhead are distinct
from compute. The short smoke also pays this CPU-to-CUDA weight staging.
These counts set the first experiment but are not measured latency.
The reference emits only the selected BF16 head rows, not all prompt
vocabulary scores. No SDPA, FlashAttention, lower precision, altered
masks, text rewrite, or approximate score is used to fit a lease.

See the [stock multimodal text branch](https://github.com/huggingface/transformers/blob/db29288bb61f29535a855fa8611cf7c6d4b2c74e/src/transformers/models/muse_glimmer/modeling_muse_glimmer.py#L959-L997),
[selective head and calibrated cap](https://github.com/huggingface/transformers/blob/db29288bb61f29535a855fa8611cf7c6d4b2c74e/src/transformers/models/muse_glimmer/modeling_muse_glimmer.py#L1106-L1114),
and [Accelerate mixed-map execution](https://github.com/huggingface/accelerate/blob/v1.13.0/src/accelerate/big_modeling.py#L366-L405).

### Separate one-real-decode diagnostic (not held-out quality)

This script is not called by the startup smoke, frozen prefill suite, or
device quality gate. Use it only after the ordinary external boot works
and under its own coordinated GPU lease. It uses the same pinned
verified NVFP4 artifact and explicit CUTLASS W4A4/Marlin W4A16 setup,
with one CUDA worker and one sequence, BF16 KV, eager execution, no
prefix cache or speculation, and the non-FlashInfer sampler.

```bash
VLLM_USE_FLASHINFER_SAMPLER=0 python capture_vllm_decode_smoke.py \
  --model "$NVFP4" --receipt "$NVFP4_RECEIPT" --engine-checkout "$VLLM_CHECKOUT" \
  --out "$OUT/vllm-decode-only.json"
```

The prefix is raw text token IDs; use `--prefix RAW_IDS.json` to match
a native test's exact prefix and `--anchor-a/--anchor-b` to match its first
forced IDs. Increase `--batch-tokens` for longer prefixes so both the
prefix and the optional prefix-plus-anchor fit one scheduler slice
(default 512, maximum 4,096). The first raw row is produced at query
`len(prefix)-1` and predicts the first trace token. The worker commits
that forced token, then the second raw row comes from query
`len(prefix)` on a real one-token decode. A different forced anchor
must alter that second distribution without altering the prefill row.
A different second forced token, which is merely the terminal output,
cannot alter either score row. The emitted IDs must equal both
requested trace tokens; there is no requirement to match model greedies.

Source check at vLLM `9a768a06047ee64ea7c9b8598d4f3c67e3174162`:
[input processor](https://github.com/ruanslv/vllm/blob/9a768a06047ee64ea7c9b8598d4f3c67e3174162/vllm/v1/engine/input_processor.py#L249-L269)
normalizes the explicit trace/length and disables stop handling;
[GPU sampler](https://github.com/ruanslv/vllm/blob/9a768a06047ee64ea7c9b8598d4f3c67e3174162/vllm/v1/worker/gpu/sample/sampler.py#L139-L170)
overwrites sampled IDs only after inference, then gathers unprocessed
raw logits; the worker's
[post-update and decode input](https://github.com/ruanslv/vllm/blob/9a768a06047ee64ea7c9b8598d4f3c67e3174162/vllm/v1/worker/gpu/input_batch.py#L410-L451)
feed the previously committed token into the next model step. The smoke
validates the actual live worker class, sampler, trace state,
one-token query length, KV dtype, no-draft state, and exact emitted IDs.
The output contains every one of the 202,048 finite post-softcap
logits, restored to token-ID order. It is a slot/cause diagnostic,
not a latency benchmark or proof that a particular attention kernel
was selected in a device profiler.

Optional `--cold-prefill-control` separately sends each prefix plus
anchor as a fresh non-traced prompt. Direct full-row KL and top-1
agreement are reported for diagnosis, not a pass/fail threshold;
prefill and decode can legitimately round differently. The sidecar
has the distinct smoke schema and is refused by the held-out quality
gate. For BF16 gold prefill the standard pinned Transformers capture
already sends all selected `t-1` rows for a case in one forward;
do not use this NVFP4 trace runner as BF16 gold.
