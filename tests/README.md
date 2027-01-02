# Tests

The retained tests protect current artifact (`.infernix` and `.ninfer`), numerical operator, model,
runtime-transaction, benchmark-report, and external protocol behavior. Op qualification and CUDA implementation rules
are defined in [Op development](../docs/maintainer/op-development.md); product execution and
ownership contracts are defined in [Engine architecture](../docs/maintainer/engine-architecture.md).

## Organization

- `artifact/` — v3 framing, directory/binding records, codecs, sharding, selected-object
  materialization and Python-writer/C++-reader interoperability;
- `convert/` — source interpretation, Qwen logical mapping, recipe overrides/sharing, optional
  components, resources, proposals and numerical conversion methods;
- `models/<family>/` (`qwen3_5`, `qwen4`, `inkling2`, `mistral5`, `muse_glimmer`) — config/binding, frontend,
  state/context stores, workspace, drafting and opt-in real Engine integration;
- `models/conformance/` — the same Engine and frontend scenarios on every family;
- `ops/` — semantic Op qualification with independent mathematical or state-transition oracles;
  Linear and fused Linear suites are separated by their supported weight/activation paths;
- `runtime/` — scheduler fairness, cache resource policy, capacity and context-cost calculations;
- `bench/ttft/` — HTTP measurements, campaign orchestration and workload construction;
- root C++ tests — core storage, public API, serving protocols, logging, benchmark reports and
  causal-scoring evaluation;
- root `test_*.py` — corpus measurement consumption, and the schema-version agreement between
  what Serve writes and what each Python reader accepts (the per-language consumer tests build
  their fixtures from their own constant, so only that pin can see a one-sided bump);
- `test_ablate_tools.py` — `tools/ablate` (fitting refusal-ablation sidecars) end to end on CPU,
  against the fake engine in `ablate_fakes.py`; skipped without the tool's `requirements.txt`.

Tests are grouped by observable risk, not by mirroring every source file or class.
`CMakeLists.txt` includes explicit registrations from `cmake/`, `artifact/`, each folder of `models/`
and `ops/`. Registration helpers live in `cmake/InfernixTests.cmake`; included manifests keep
executables and CTest working directories under `build/tests/`.
`ops/op_tester.h` and `ops/op_check.h` own only reusable device/guard and comparison mechanics.
Concrete numerical criteria remain named by the semantic Op suite; there are no cross-Op tolerance
presets.

`ops/quantized_weight.h` is the common packed-weight fixture for Q4/Q5/Q6/Q8, FP8 and NVFP4 Op tests. It
owns deterministic payload generation, device `Weight` views, row views, and independent logical
weight decoding.

## Build and run

Select a Python environment with the dependencies for the tests first. The maintained environment
uses Python 3.11; CMake finds Python 3 without restricting its minor version.
`Python3_EXECUTABLE` selects the interpreter used by interop and frontend tests explicitly.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
  -DPython3_EXECUTABLE="$(command -v python3)"
cmake --build build -j
ctest --test-dir build -j 8 --output-on-failure
```

Alternatively, `cmake --preset dev` enables products, tests and benchmarks together.
After building, `ctest --preset dev` runs the same CTest suite with the same concurrency. See
[Build system](../docs/maintainer/build-system.md) for local interpreter presets.

### GPU sessions

CTest reserves the GPU once for a run containing GPU tests. The `infernix_gpu_session` setup
fixture waits for the preceding session before a GPU test starts. The reservation lasts until
CTest exits, including the gaps between executables. CPU tests can still run while the fixture
waits. CPU-only selections and `ctest -N` take no reservation. Keep fixture setup enabled.
The fixture adds one entry to GPU reports. Eligible tests within the run still share the card
at the requested `-j` setting.

The smoke sweeps, operator memory checks, certification runs, reproducibility comparisons
and benchmark campaigns take the same reservation around their model runs. For a direct
test executable, a one-off CLI experiment or a sequence of commands, wrap the **outermost**
driver so ownership covers startup, teardown and every interval between launches. For example,
from the checkout root on Windows run (with `py -3.11` where there is no `python3.11` command)

```powershell
python3.11 -m tools.gpu_session -- build-windows/tests/Release/infernix_device_test.exe
python3.11 -m tools.gpu_session -- pwsh -File .local/my-model-batch.ps1
```

On Linux use `python3.11 -m tools.gpu_session -- COMMAND ...`. In Python, import
`gpu_session` from `tools` and place the batch inside `with gpu_session.session():`.
Wait for all children before leaving the
session and preserve the inherited environment when starting a nested campaign.

Admission takes an exclusive Windows handle or Linux flock on
`.local/gpu/gpu.lock` in the main checkout, shared by linked worktrees. Each participating
driver holds a shared handle for its lifetime. An admission lock serializes changes of owner.
The marker identifies the group but grants no reservation on its own. The wrapper passes the
handle to its command, so killing the wrapper cannot release a still-running child's reservation.
Separate checkouts
on the same host can set `INFERNIX_GPU_LOCK` to the same absolute path. This assumes one
test GPU. The file persists after release. Never delete it or use its existence to decide
whether the card is busy. Ordinary product launches, older builds without the fixture,
and other programs cannot be excluded unless they use the same protocol. Avoid simultaneous
native Windows and WSL GPU runs.

### Scheduling within CTest

`tests/CMakeLists.txt` applies these rules to
every registered entry after all registrations: an entry whose name contains `_real` (it loads a
real artifact and holds most of the device and its pinned host memory) gets `RUN_SERIAL`, the
`gpu;real` labels and skip code 77, and every entry without its own `TIMEOUT` gets one (900 s, or
3600 s for `_real` entries), so a hung wait fails its entry instead of stalling the run. A `_real` entry registered `CPU`
reads a real model's resource files and no device (Nano's and Inkling 2's tokenizer, frontend and grammar tests): it is
labelled `cpu;real`, so `ctest -L cpu` runs it too, and it skips without its files.
`ctest -LE real` runs everything else. Every entry is labelled `cpu` or `gpu` (`infernix_add_test`'s
required `CPU` / `GPU`; an entry added with `add_test` appends its label, and the op families' entries are
`gpu`), and configuring fails on an entry with neither: `ctest -L cpu` (or `-LE gpu`) runs only entries that need no
CUDA device. An entry is `cpu` only when it passes with no device visible
(`CUDA_VISIBLE_DEVICES=-1`) and touches none. The real-artifact tests of a model family may link into one
executable, `infernix_<family>_real_cases` (`tests/real_family.h`; the Flash-Next and Qwen3.5 tests do), which runs
one case or several in order in one process (`infernix_qwen4_real_cases prefix_cache + resume_cold mtp`;
`--list` names the cases). Each case keeps its entry under its
old name, labelled `real_case`, for a rerun of that case alone; the family's group entries (label `real`)
run every case once, a few groups a family, so a Flash-Next case after a group's first starts its Engines
on the warm EngineHost instead of paying a cold start (~25 s) in a process of its own, and a Qwen3.5 case takes
the model the case before it left (the Qwen3.5 groups are split by the artifact their cases read). A member
runs once a process unless it is defined with `INFERNIX_REAL_TEST_REPEATABLE` (it keeps no state between
runs), which a group may run once for each argument list. A group prints
`-- case <name>: PASSED|FAILED|SKIPPED (<s> s)` per case and goes on after a failure; it fails if any case
fails and skips (77) only if every case skips. Configuring fails if a case is in no group or in two. The
whole real suite is `ctest -L real -LE real_case` (`-L real` alone runs the groups and every case again).
Tests that need a scratch file name it with
`unique_temp_path()` (`tests/test_temp_path.h`, the process id in the name), so concurrent runs from
other build trees or worktrees never share one. Assertions about elapsed time wait for the observed
event with a generous bound rather than assuming a fixed sleep is enough on a loaded machine; a check
that two threads or the host and the device met waits on a flag or count the other side sets, never
on a sleep. A few non-real entries run alone (`RUN_SERIAL`): the idle-latency checks, whose bounds of a
few milliseconds hold only with the GPU to themselves, and entries whose memory or synchronization
counts need it, each with its reason beside its registration. The twelve softmax attention entries,
whose oracles use every host thread, take turns in three resource-lock chains (`tests/ops/tests.cmake`)
balanced by their times at `-j 8`; together they and the serial entries set the run's length.
`RUN_SERIAL` orders entries within one `ctest` run. The session reservation orders cooperating runs.

The chat-template reference test uses Python Jinja2.

Run a focused target for a localized change:

```bash
cmake --build build --parallel --target infernix_ops_sampling_test
ctest --test-dir build -R infernix_sampling_test --output-on-failure
```

The op tests under `tests/ops` link into one executable per family (`infernix_ops_<family>_test`:
`elementwise`, `recurrent`, `sampling`, `attention`, `projection`, `offloaded_moe`, `lossless`,
`linear`, `linear_fused`, `lora`, `inkling2`) instead of one each, which saves a link of the Ops library per test. Each
test keeps its own entry point (`INFERNIX_OP_TEST(name)`, `tests/ops/op_family.h`) and its CTest
entries and names (`infernix_<name>_test`). The executable runs one test by name with that test's own
arguments, `infernix_ops_<family>_test <name> [arguments]`, and `--list` names the family's tests.

Enable uniform floating-point error records when establishing or reviewing an Op criterion:

```bash
INFERNIX_OP_REPORT_STATS=1 \
  ctest --test-dir build -V -R '^infernix_(rmsnorm|softmax_attention)_test$'
```

Every participating comparison emits one `OP_ERROR_STATS` record containing the stable case label,
actual error, active limit, and error-to-limit ratio. The switch changes reporting only; the same
statistics still drive the normal verdict. Passing tests remain quiet without it.

An adapter on a mixture's experts has its own tests. `infernix_offloaded_moe_lora_0_test` to `_3_test` run every offloaded expert route (W4A16,
W4A4, block FP8, MXFP4, GGUF; Flash-Next's, Qwen4-35B-A3B's, the 122B's and Nano's shapes) with experts in VRAM, staged, on the CPU and
split between them, against the CPU engine's one-column result with the same factors: bit for bit where the route is exact,
otherwise within the route's own error, with the adapter's effect along the exact one. It includes a shared expert stored
as the call's last job, lane masks, CUDA Graph replays, a zero `B` and a check that the call writes no operand. Where a route's
own down pass adds the down terms, it must give the separate step's bits.
`infernix_combine_lora_test` holds the combine that adds them in wide calls to that step bit for bit, and
`infernix_hyper_connection_test` the prompt route's combined mix.
`infernix_sparse_moe_lora_test` holds the resident mixture to a merged-weight oracle that the unadapted output fails.
`infernix_expert_lora_test` and `infernix_expert_lora_cpu_test` check the shared arithmetic. On the host,
`infernix_artifact_peft_experts_test` covers the published forms and both orders of a fused `lora_B`,
`infernix_expert_lora_bank_test` the packed factors, and `infernix_token_lora_test` the head's and the embedding's terms.
`infernix_screened_head_test` also checks a screened head with an adapter's terms: a row that only its term lifts must be found.
On a real Qwen4-35B-A3B, `infernix_qwen4_real_cases lora mixture` runs an adapter of every layer's experts, the router, the
per-layer embeddings, the head and the embedding: a zero one keeps the outcome, eight prompts together give each one's
alone, drafting gives plain decoding's, and the decode path's effect follows the prefill path's. `lora pair` runs `--lora`
beside `--dynamic-lora`, each adapting what the other leaves alone, with selected and other requests together. `lora kinds`
gates one kind of module at a time: a request that the gate leaves alone gives the outcome without an adapter.
Three further runs are not part of the release suite: `lora kinds-more` (the writers and each part of the mixture),
`infernix_mistral5_ablate_real_test --kinds` (Nano's embedding, head, router and experts, on the full checkpoint) and
`infernix_inkling2_adapters_real_test kinds` (Inkling 2's experts, router and embedding).

The `lora` family covers `--lora` ([LoRA adapters](../docs/lora.md)). `infernix_lora_mma_position_test`
checks the hardware assumption the canonical term rests on: a BF16 tensor-core MMA element's result does not depend
on its position in the fragment or on which operand role carries its inputs. `infernix_lora_test` checks
`lora_shrink` against an FP64 oracle and its canonical bits (a column's `U` whatever the call's width and schedule),
at the 27B's and Qwen4-35B-A3B's stacked shapes (the shared down's K of 512, a partial group, included), then every
adapted Op, format and route at the 27B's shapes on zero base weights, where the output is the term
alone against its FP64 oracle (through the SwiGLU, the residual add and the four-way attention split; an unadapted
segment must stay exactly zero; rank 128, the wide instances, on every family; ranks 48, 64, 80 and 96 on the routes
that stage the term's operands in shared memory), that a rank-32 adapter padded with zeros to 128 gives the narrow
instances' bits through the wide ones on every route, that a column's bits under `A16ColumnInvariant` do not depend
on the call's width with the term, and that a zero `B` (PEFT's initial adapter) on non-zero weights returns the
no-adapter call's bits on every route. The fused dense MLP and fused-norm attention tests compare their adapter forms
bit for bit with the separate Ops, at ranks 32 and 128 (both instance classes). `infernix_lora_test` also checks the
Gated DeltaNet control's adapted kernel (`gdn_gating_proj` with the terms on `a` and `b` before their gates, ranks 32
and 128 and an adapter of `a` alone) against an FP64 oracle and its column bits, and `infernix_lora_gdn_test` the
Gated DeltaNet input projection's term (NVFP4, row-scaled FP8 and the Q4/Q5 pair at the 27B shapes): against the
no-term call plus the FP64 term at every route and policy, a zero `B`'s bits, `A16ColumnInvariant` column bits, and
the snapshot and record forms bit for bit against the projection with the term and the convolution over it. On the
host, `infernix_artifact_peft_lora_test` covers the safetensors reader and PEFT configuration handling (patterns,
rsLoRA, every refusal) and `infernix_qwen3_5_lora_binding_test` the module binding (the Gated DeltaNet modules
included), ranks to 128, its refusals (a rank above 128 by its wording) and the merge with a loop adapter's updates
(the update's factors bit for bit, the adapter's from the next multiple of 16 with its scale folded, a merged rank
above 128 refused). `infernix_lora_term_add_test` checks the term Op that adds after the projection's rounding
(`lora_term_add`, Inkling 2's and Qwen4-35B-A3B's) against an FP64 oracle at both models' output shapes (Inkling 2's
K2, W_o, the gates' down and their FP32 forget and message rows, a partial 16-row group for the sink; Qwen4-35B-A3B's
sites reading their stacked `U`, the shared expert's one-row FP32 score included) at ranks 16 to 128: a zero `B` keeps
`y`'s bits, rows outside a target stay, and a column equals the column computed alone. For Qwen4-35B-A3B's Dense8
routes, `infernix_lora_test` also checks the decode and verification adapter instances that add the term before the
projection's rounding (the Q8 GDN input, `out_proj` / `o_proj`, the shared expert's gate/up SwiGLU and down, the
router's score row) against the FP64 oracle on zero weights at widths to 16 columns and beyond, a zero `B`'s bits, a
column's bits at every width its route keeps them (8 columns for `out_proj` / `o_proj`, 16 to 100 for the others) and
the instance classes; and the prompt calls' term after the rounding in the projection's epilogue (`linear_lora_rounded`
on q8-dual-int8's two limbs and on the staging ring, `gdn_input_proj_lora_rounded`) bit for bit against `linear()` then
`lora_term_add`, at ranks 16 to 64 (a wider adapter is not registered), widths across the tail tiles, an Inf column
and a zero `B`. `infernix_q8_gdn_conv_prefill_test` checks the fused projection and convolution with that term bit for
bit against the projection, `lora_term_add` on q/k/v and z, then the convolution. On Inkling 2,
`infernix_inkling2_lora_binding_test` the PEFT module binding and its refusals (host only);
`infernix_inkling2_dspark_config_test` (host only) that a DSpark drafter of any geometry or norm epsilon but Inkling 2
Mini's, which its kernels are built for, is refused at load;
`infernix_lossless_lora_test` also the FP32 output form against its exact oracle; and
`infernix_inkling2_adapters_real_test` (a real artifact, generated adapter and sidecar) that a zero adapter keeps the
logits' bits on the default, reproducible and lossless routes. With the argument `dynamic` it runs only its gate section:
`--dynamic-ablation`, `--dynamic-lora`, and `--lora` beside it.

`--loop-adapter` ([Looped Qwen3.8-27B](../docs/looped-qwen.md)): `infernix_loop_test` (the `elementwise` family) checks
the workspace entry, the cross-pass mixer (alone, and a pass's mixers from one product, byte for byte as the mixer alone
writes them), LoopCD-Hidden and their low-rank products against FP64 oracles at the 27B adapter's shapes, at decode,
verification and prompt widths. It also checks that a column's bytes do not change with the width of a call of up to
64 columns, and every refusal. On Qwen4-35B-A3B ([Looped Qwen4-35B-A3B](../docs/looped-qwen.md#looped-qwen4-35b-a3b))
it also checks the hyper-connection stack's entry and mixers (`loop_stack_*`) against FP64 oracles at that adapter's
shapes; `infernix_qwen4_loop_adapter_test` (host only, synthetic adapters) the adapter reader in both layouts, the
gate-slot rule, the visits and every refusal; `infernix_qwen3_5_frontend_test` a request's `loop_passes` against a
per-request and a fixed depth; and `infernix_ops_recurrent_test gdn_replay_fold` the replay fold at the looped visit
counts.

Packed rounds ([design](../docs/maintainer/qwen4_35b_a3b-design.md#121-the-optimised-auto-configuration-r14-the-fastest-toks)):
`infernix_packed_rows_test` holds every Op that takes a call whose sequences have different numbers of columns to a call of
each sequence alone, bit for bit, eager and as a captured graph replayed with other divisions; `infernix_qwen4_packed_round_test`
(host only) the choice and division of a round's columns to an exhaustive search. `infernix_qwen4_shared_rounds_real_test`
(`INFERNIX_QWEN4_ARTIFACT`, `INFERNIX_QWEN4_DFLASH2`) decodes eight texts alone and two, three, five and eight at once
(Qwen3.8-Flash-Next: two), scores every stream on its own prefix by the lossless route, and runs short requests that end on a
KV page's last position beside a long one.

`--ablate` ([Ablation sidecars](../docs/ablate.md)): `infernix_direction_cut_test` checks the cut injects (the plain
lane form and the fused MoE combine) at Flash-Next's shapes and the single-stream cut after a lane's write
(`residual_delta_cut`) at the Qwen3.5 family's against an FP64 oracle (the latter also against the lane's ideal
mathematics, with residual elements in the thousands), a column's bits whatever the call's width or the column's
position, graph replay, that an inactive cut is the plain kernel bit for bit (a negligible one too, for the cut after
the write) and that the fused combine equals `moe_combine` followed by the cut inject. On the host, `infernix_artifact_ablate_sidecar_test` covers the sidecar reader and every refusal.
`infernix_inkling2_visit_cut_test` checks Inkling 2's cut instances (the attn lane in `mlp_entry`, the mlp lane in the
tail of `visit_entry` / `final_mix`) against an FP64 oracle over the plain instance's conv output: a negligible alpha keeps
the plain bits, the rings hold the uncut input; `infernix_inkling2_adapters_real_test` the same through the Engine, the
24 hidden-state rows at any prefill chunk and the refusal with `--lossless`; also `--dynamic-ablation on`
([Dynamic ablation](../docs/ablate.md#dynamic-ablation)): an ungated reply is the stock model's and a gated one the
always-on sidecar's, alone, beside others and over a shared prefix; tool turns take their user turn's decision; a
conversation stays cut from the first user turn that fires, with the decision table empty or warm; scores are the
weighted sums of the recorded hidden states; `/v1/score` windows follow the same rule, and the turn scores survive a
restart through the prefix cache file.
`infernix_inkling2_engine_vision_real_test` also checks that the table tells two pictures with the same text apart.
`infernix_qwen3_5_dynamic_ablation_real_test` (the dense 27B, `INFERNIX_TEST_ARTIFACT`, the reproducible route, with
its `mtp` and `dflash2` entries) checks the same contract there: a cut ends the probing pass, pauses the lane without a
preemption and resumes it by the cut's keys (from the root for a prompt cut in its first pass, from another request's
cut snapshot over a shared system prefix), and the request keeps the always-on sidecar's bits.
`infernix_mistral5_ablate_turns_real_test` (Mistral 5 Nano, the reproducible route) checks that a new user message
reuses the conversation's cached state before the gate has read it, that a prompt dropped on the way is resumed from
the snapshot it left, that a gate firing over cached state leaves that state to others, and that the next turn of a gated
conversation reuses the state its adapter pass left, each reply but the last with an uncached run's
bits; `INFERNIX_TEST_MISTRAL5_FAST=1` runs the same requests on the default route without comparing bits.
`infernix_qwen4_ablate_real_test` (Flash-Next, the reproducible route) checks that a negligible cut keeps the
plain run's bits on every cut path, that cuts of the last layer's lanes and of layer 0's move the first-token
readouts, that a strong cut's decode agrees with its own prefill, and that a cut prompt reads the same bits at two
prefill chunks of one grid. `infernix_qwen3_5_ablate_real_test` (with its `_moe_` and `_offloaded_` entries: the 27B,
the 35B-A3B and the 122B-A10B, the reproducible route) checks the sidecar's layer range, that a negligible cut on
every lane keeps the plain run's bits (readouts and greedy tokens), that single-lane cuts of the last and first layers
move the readouts, the decode path's cut, that a strong cut keeps its bits across repeats, on two lanes and under each
drafter (with drafts accepted), CausalScoring with a sidecar, and (with `INFERNIX_TEST_LORA` on the 27B) that a
negligible cut keeps an adapter run's bits; with `INFERNIX_TEST_LOOP_ADAPTER` too, the loop adapter beside a sidecar
(a negligible cut keeps the looped run's bits, a per-pass list cuts only its pass) and beside the adapter (a zero-B copy
keeps the looped run's bits, one pass gives the adapter run's readouts). `infernix_qwen3_5_dynamic_ablation_real_test` runs
`--lora` beside `--dynamic-lora`, and with `INFERNIX_TEST_LOOP_ADAPTER` both beside that loop adapter. `infernix_qwen3_5_invariance_real_test` takes
`INFERNIX_TEST_LORA` and `INFERNIX_TEST_ABLATE` (a sidecar) beside `INFERNIX_TEST_LOOP_ADAPTER`, alone or together.
`infernix_http_scoring_routes_test` covers a `--causal-scoring`
server's routes over loopback HTTP (generation refused, `/v1/score` answered) and `infernix_score_schema_test` the
`/v1/score` request and response.

`infernix_softmax_attention_test --causal-only` runs both D256 geometries and all five KV types;
`--kv-dtype bf16|int8|fp8|nvfp4|k8v4` selects the same complete causal suite for one type, and
`--non-causal-only` runs only the packed and context sections. CTest registers the latter as
`infernix_softmax_attention_test` and the causal suite as one entry per KV type
(`infernix_softmax_attention_<type>_test`, and `infernix_softmax_attention_wide_<type>_test` for
`--wide-only`), so `ctest -j` runs the KV types concurrently; together the entries run exactly the
cases of one unsharded invocation. `--geometry d256-h24-kv4|d256-h16-kv2|d256-h32-kv2` and
`--columns LO-HI` keep only the causal cases of that geometry and of calls of LO to HI columns per
row; a temporary switch's entry uses them to run only the calls its switch reaches.

The lossless route's exact Python oracles (`tests/ops/lossless_cr_oracle.py`, which evaluates on every
core, and `lossless_ops_oracle.py`) keep their deterministic output in `build/tests/oracle-cache/`, keyed by
their sources and the Python version, so a tree computes it once per oracle change.

`infernix_offloaded_moe_layer_test --no-idle` runs every layer check except the idle-service latency
bounds, which `--idle-only` runs: CTest runs the former beside other tests and the latter alone
(`infernix_offloaded_moe_layer_idle*_test`), since a bound of a few milliseconds holds only with the
GPU to itself. `--idle-only` builds the one- and eight-column layers alone: the bound is on the CPU
service's wake-up, not on a layer's shape.

`infernix_gdn_replay_fold_test --wide-only` likewise splits into one CTest entry per width and layer
profile (`infernix_gdn_replay_fold_wide_w<width>_l<layers>_test`, from `--width 33|48|64 --layers
48|30`) plus `infernix_gdn_replay_fold_wide_batched_test` (`--batched`). All seven together peak at
about 17 GB of device memory on an RTX 5090.

The caches with an exact recent-key window (`k4v2`, `nvfp4`, `k8v4`) have their own suites. `infernix_kv_cache_vq_test`
compares every stored `k4v2` code and row scale, and every format's window slots and tags, with independent host encoders
(`kv_cache_vq_reference.h`), checks untouched bytes, and moves tree-compacted slots between state
slots. `infernix_vq_attention_k4v2_test`, `infernix_vq_attention_nvfp4_test` and `infernix_vq_attention_k8v4_test` (one
program, `--kv`) check every
geometry against an FP64 oracle
of the per-query read rule (sinks and keys at most 768 positions before the query as exact INT8-G64
rows, every other key from its stored codes): grouped decode and verification widths, batched rows with partial valid columns, tree
masks, prompt chunks with key splits, cached-only calls, stale window slots, and the window a wide
call commits from staging. Each batch row's window lives in a different state slot from its KV table
row.
The suite covers prefill, decode/spec widths, batched prefixes, cache effects, and Graph replay and
updates with changing live lengths. Numerical cases include small, unit-RMS and RMS1.8 Q/K inputs.
The FP64 oracle retains internal Q quantization error; the INT8/FP8 compute budgets account for
that accepted approximation. The default invocation also runs packed and context attention.
Large causal reference calculations spread their query rows over the host threads while
preserving each output's FP64 accumulation order, and a batch case evaluates its requests'
references concurrently when they use distinct cache rows; small cases remain serial. Fixture
values are the serial mt19937 stream mapped in parallel, so they equal a serial fill exactly. Cache fixtures populate the reachable KV
prefix while reserving the full execution-envelope page table. The runner reports elapsed time
per KV type.

`infernix_qsa_test` checks Qwen3.8-Flash-Next's QSA at the real geometry against FP64 oracles:
index queries, pooled keys read back from the paged plane, the raw-key tails exactly (including
rewriting the last position of a block completed inside a call or a verification commit, as the
MTP drafter does), chunking invariance, block selection (exact, on a value grid where FP32 scores
are exact), and attention over decoded `bf16` and `int8` K/V across the dense/selected boundary.
`--part index|bf16|int8|fp8|nvfp4|k8v4|k4v2` runs one independent part (the index queries and
pooled keys, one scalar KV storage's attention and fused prepare, or the vector-quantized storage);
CTest registers one entry per part (`infernix_qsa_<part>_test`), and together they run every case
of one unsharded invocation.

`infernix_ple_test` checks the PLE n-gram injection Ops: `ple_embed` exactly (an E4M3 code times a
BF16 scale is exact in FP32, so each output is the FP64 product rounded once, every non-NaN code
included), and `ple_gate` and `ple_conv_inject` (residual update and history shift, in place, into
another slot, and with no destination) against the FP64 formula within one BF16 rounding.

`infernix_qsa_select_test` qualifies QSA block selection (`ops::detail::qsa_select`) against three
oracles: the one-CTA-per-column kernel it replaced, kept verbatim in the test (counts and selected
ids bitwise equal, FP32 scores bitwise equal where both keep them); the exact top-k of the
production kernel's own scores (equal scores to the lower block id, ids ascending); and an FP64
score oracle (FP32 scores within an accumulation bound, no unselected block above a selected one
beyond the bounds). Cases span 0.5K-131K blocks per column, both sides of the 512-block budget, 1-9
rows and widths up to 1,024 columns (groups of 128), index heads 1-4, ratios 4-128, exact,
zero-score and near ties, bins beyond the candidate buffer, and CUDA Graph replays with new
positions over garbage scratch.

Linear tests are independently runnable by weight and activation-compute profile:

```bash
cmake --build build --parallel --target infernix_ops_linear_test
ctest --test-dir build -R '^infernix_linear_(q4|q5|q6|q8)_a16_test$' --output-on-failure
```

For a change confined to one Q8 geometry, use the same public conformance cases with
`./build/tests/infernix_ops_linear_test linear_q8_a16 --shape N K`. The default CTest invocation still
covers all registered Q8 geometries.

For a change confined to a newly supported BF16 geometry, use
`./build/tests/infernix_ops_linear_test linear_bf16_a16 --shape N K`. These cases use the common full-K FP64
oracle with exact BF16 weights, complete output checks for small N, route boundaries, changed-input
Graph replay, both public overloads, workspace domains, and preservation/guard checks. The small
control projections also cover terminal-K pulses and paired cancellation.

All Linear files use `ops/linear/linear_test_common.{h,cpp}` and the same
`ops/quantized_weight.h` fixture as the fused projection tests. The fixture produces the complete
packed GPU payload and exact-decodes the logical float rows used by the one
`cpu_linear_gemm_fp64()` reference. The reference performs naive double accumulation and never
reproduces a production route's activation quantization, staging, reduction tree, or BF16 output
rounding. Each activation compute path selects one centrally defined comparison tolerance for its
whole suite; private kernel, schedule, launcher, and T selection do not change it. Individual test
files call public `linear()` and contain no private selector, launcher, schedule, or kernel
assertions.

The Q8 suite includes `[2560,6144]`, `[6144,2560]`, `[10240,2560]`, `[12288,2560]`, and
`[16384,2560]`: full-output FP64 comparisons at T=1/4/8,
sampled-output checks at larger extents including 512/1024 and 129/1025, production boundaries,
changed-input Graph replay, both public overloads, permissive policies, input/weight preservation,
output guards, and valid/invalid workspace intervals.

The Linear, LinearAdd and LinearSwiGLU common `.cpp` implementations each compile once into a
test support library. Both those libraries and the Op test executables receive the oracle's
`-fno-fast-math` and `-ffp-contract=off` options on GNU/Clang C++ compilers.

Run the native Python suites with the project Python environment from the repository root
(`pytest.ini` collects every `test_*.py` under `tests` except those CTest runs itself, which it names;
`tests/test_test_registration.py` fails when a test file would run in neither place):

```bash
python3 -m pytest
```

With `pytest-xdist` installed, `python3 -m pytest -n auto` runs them in parallel. The suites under
`tests/text` and `tests/models/qwen3_5` drive built probe binaries and run through CTest.

The Python suites exercise conversion, encoded output and measurement tools without model inference.
The maintained environment uses Python 3.11 with the dependencies for those suites. C++ binding and Engine tests
cover consumption of their resulting representation.

The launcher's web UI checks its pure helpers (duration formatting, the routes' wildcard rule, repository
links) with `npm test` in `apps/launcher/web`, after `npm ci` there; no browser is needed.

The real loading test reads `INFERNIX_TEST_ARTIFACT`, or accepts an explicit artifact path and optional component
selection:

```bash
./build/tests/infernix_qwen3_5_loading_real_test \
  --artifact out/qwen3_6_27b.ninfer --vision --speculative mtp --proposal optimized
```

Add `--host-only` to check semantic binding without uploading weights. This does not construct a
Program or establish native Op support. `--vision --vision-offload` checks the overlay window the
offloaded Vision tower borrows from the device weights, and `--embedding-host` that the token
embedding stays in pinned host memory; together they cover the combination the server runs with
`--vision-offload on --embedding-host`.

The C++ prefix/MTP integration test is separately opt-in because it loads the full artifact and
runs the real engine:

```bash
INFERNIX_TEST_ARTIFACT=$PWD/out/qwen3_6_27b.ninfer \
  ctest --test-dir build -R infernix_qwen3_5_prefix_real_test --output-on-failure
```

The causal-scoring integration test uses the same artifact variable and checks a full 1,024-column
score tile, overlapping target suffixes, and repeated-window State/KV isolation; its entry
`infernix_qwen3_5_score_offloaded_real_test` runs the same checks on `INFERNIX_TEST_OFFLOADED_ARTIFACT`
(the 122B-A10B, whose scoring keeps the offloaded default chunk of 16,384) on `--reproducible`: the checks that
the prompt's hidden states do not move with the tokens after it need column-invariant kernels, which the 122B's
MoE default route does not have (another target token moves its deep layers by up to 0.4 relative L2):

```bash
INFERNIX_TEST_ARTIFACT=$PWD/out/qwen3_8_27b_nvfp4.ninfer \
  ctest --test-dir build -R infernix_qwen3_5_score_real_test --output-on-failure
```

The Qwen3.5 real tests take one artifact of each kind, so that one CTest run covers all of them
(`tests/models/qwen3_5/real_test_artifact.h`): `INFERNIX_TEST_ARTIFACT` names a dense artifact holding MTP and
DFlash2 (the NVFP4 27B), `INFERNIX_TEST_MOE_ARTIFACT` a MoE artifact holding DFlash (the 35B-A3B: the MoE test and
every DFlash test), and `INFERNIX_TEST_OFFLOADED_ARTIFACT` an offloaded MoE artifact (the 122B-A10B). A test whose
variable is not set skips.

```bash
INFERNIX_TEST_ARTIFACT=$PWD/out/qwen3_8_27b_nvfp4.ninfer \
INFERNIX_TEST_MOE_ARTIFACT=$PWD/out/qwen3_6_35b_a3b.ninfer \
INFERNIX_TEST_OFFLOADED_ARTIFACT=$PWD/out/ornith_122b-00001-of-00003.infernix \
  ctest --test-dir build -L real -LE real_case --output-on-failure
```

`infernix_qwen3_5_moe_real_test` runs the 35B-A3B's MoE route; its entry
`infernix_qwen3_5_moe_offloaded_real_test` runs the 122B-A10B's offloaded experts: the first engine in the
exclusive RAM layout (`--expert-ram-layout exclusive`), the 262,144-token configuration in the default full layout
with the elastic KV grown from the expert frames.

`infernix_qwen4_dense8_weights_real_test` loads the dense weights of the bit-exact Qwen4-35B-A3B artifact
(`INFERNIX_QWEN4_BF16_ARTIFACT`) with `--weights dense8` and compares every converted matrix with the Dense8 artifact's
(`INFERNIX_QWEN4_ARTIFACT`), codes and scales word for word, so both must come from one checkpoint (RadixArk's two, or
NVIDIA's two); with `INFERNIX_QWEN4_FP8_ARTIFACT` it checks that artifact's
plan too.

The Qwen3.8-Flash-Next (`qwen4`) artifact tests read `INFERNIX_QWEN4_ARTIFACT` instead (the first
shard of a `.infernix` artifact) and, when the n-gram volume is not beside it,
`INFERNIX_QWEN4_NGRAM`:

```bash
INFERNIX_QWEN4_ARTIFACT=D:/out/qwen3_8_flash_next-00001-of-00003.infernix \
INFERNIX_QWEN4_NGRAM=G:/out/qwen3_8_flash_next.ninfer.ngram \
  ctest --test-dir build -L real -LE real_case -R "infernix_qwen4_" --output-on-failure
```

That runs the family's groups (`infernix_qwen4_{long,core,hooks,fp4,dflash2}_group_real_test`, listed with
their cases in `tests/models/qwen4/tests.cmake`) and its entries of their own (the `SOLO` cases there), such as
`speculative_sampling`, `engine_host` (a cold start against warm ones), `memory_exhausted` (it exhausts the device),
`lora`, `expert_placement` and the cases that skip by design on most artifacts (`wide_plan_a4`, `fork_route_rows`,
`dynamic_ablation`). One case alone:
`ctest --test-dir build -L real_case -R infernix_qwen4_decide_real_test`, or
`infernix_qwen4_real_cases decide` with the variables set.

A further Flash-Next artifact of another layout (the release suite's NVIDIA NVFP4 Dense8, whose shared expert takes
the dense path the QAD artifact skips) runs `ctest -L artifact_pass` instead: the
`infernix_qwen4_artifact_pass{,_candidate,_dflash2}_real_test` groups, the cases that compare outputs, numerics or
memory forecasts, and `infernix_qwen4_expert_store_real_test` (that artifact's own expert records).
Scheduling, lifecycle and test-switch cases run on the first artifact only.

They cover the forward pass (decoding against the prompt route, a decode row's bits at one to eight rows a call, a prompt's
trimmed last layer), scoring through the Engine against the forward's own logits, the SSD tier's records, the route
trace, VRAM pressure, the prefix cache, preemption, `/v1/decide` and recovery from a failed expert read. The forward and
scoring entries read their text from `tests/fixtures/qwen4/forward.ids`; the reference the scoring entry compares with
(0.3 GB) is written by a fixture entry before it and removed after it. Against the FP64 reference the forward is compared
by hand: the program's `--logits` with `tools/flash_next/reference.py` and `compare_logits.py`. The route trace entry
needs offloaded experts: it runs on Qwen3.8-Flash-Next and on Qwen4-35B-A3B's FP8 artifact, and skips on the NVFP4
artifacts of Qwen4-35B-A3B, whose experts all stay in VRAM.

On Windows `infernix_qwen4_expert_fault_real_test` also runs plain decode with the n-gram table on
the volume. It delays publication of one round's rows by seven tenths of the GPU's wait (half of Windows' reset
time) to check the warning, then past the wait on a different request to check the GPU timeout. The next request must reuse no prefix and return
the cold baseline's token IDs on the same Engine. It then holds back a gated prompt call's rows
as long: the call fails, and with an assumed drive of 20,000 reads per second the same delay is never
taken, because the call reads its rows before the launch, and the token IDs are those of the gated call.

`infernix_qwen4_vision_lend_real_test` (an artifact with the vision tower) uses a test hook that limits the
expert frames a Vision window may be lent (the image request waits or is refused alone with
`media_budget_exceeded`). The hybrid prefix test's `pair-window`,
`pair-window-dflash2` and `pair-window-mtp` scenarios (`INFERNIX_HYBRID_REAL_SCENARIO`) compare a chat turn whose opener tap is taken inside
its last pass with the cut one (the testing seam `set_pair_windows`), then sweep device-memory faults over
paired turns, and `pair-window-restore` pairs a turn while its resume is still restoring from the Host
(hybrid spec §7.10). Its `decision-lanes` scenario holds both general lanes of three with generating requests: an
ordinary request stays queued beside the free decision lane, and four decisions in turn (more than the Engine's
three lanes) each take it and answer while the generations still hold theirs, none charging the waiting request's
FIFO allowance or queueing behind it, and publish no endpoint snapshot (an ordinary request of its shape does: the
positive control). Four scenarios exercise the Engine's own failure paths through test hooks (candidates EA-03, EA-06,
EA-11, EA-13): `next-turn-fault` fails the idle-time pass's allocation once (the pass is dropped, the Engine serves on
and a later pass starts), `admission-cutoff` polls a queued stream's admission at and past its cutoff (each poll
returns at once), `completion-monitor` reads the request monitor while a finishing request's client is not yet woken
(its row keeps its output count), and `expiry-fault` fails the queue expiry sweep's allocation with two requests about
to expire (every client is answered; the Engine fails, as for any host allocation failure on its worker).
`infernix_qwen4_no_progress_real_test` also fails the heal's state description once (the heal still runs).
`infernix_qwen4_memory_exhausted_real_test` and `infernix_qwen3_5_memory_exhausted_real_test` (the
dense `INFERNIX_TEST_ARTIFACT`) make the N-th CUDA call of the Engine's work report no device memory, over a
sweep of N from binding through prefill into decode (`tests/memory_exhausted_recovery.h`): the request in
flight fails with the retryable out-of-memory error, or completes with its reference tokens; the next
request and an extension of the failed one (nothing of it may be cached after a shortage) return their cold tokens; a queued request
completes; and eight failures in a row stop the Engine. After each swept failure no cached block stays
pinned and no Device state slot is left reserved. `INFERNIX_TEST_OOM_SWEEP_STRIDE=S` adds every S-th count
up to 4181 to the sweep (28: 166 counts, about 5 minutes on the NVFP4 27B and 15 on FP4-Local).
The sweep runs three times, once for each way a shortage can strike (`testing::MemoryFault`): after the call's work is enqueued,
in the call's place, so that its work never runs, and at the next wait or poll behind a launch or copy that was left out
without a word, as when Windows cannot page a buffer in. The last two do the sweep alone, over nine counts.
`infernix_qwen4_workspace_overflow_real_test` and `infernix_qwen3_5_workspace_overflow_real_test` run the same
case with the argument `workspace`: the N-th workspace arena allocation of the Engine's work overflows
(`ArenaExhausted`, as a plan that missed an allocation does, GitHub #115), and the request in flight fails with
the internal `workspace arena exhausted` error instead, and nine such failures in a row leave the Engine serving
(an overflow that fails a request does not count toward the eight); the other steps are the same, except the
finish and abort faults, which only the device shortage injects. `infernix_inkling2_workspace_overflow_real_test`
(`INFERNIX_INKLING2_ARTIFACT`) runs it on Inkling 2, where a request makes one workspace allocation and its decode
rounds none. On Qwen4 the finish faults are reported, not required: its finish issues device work only when the
request's rounds met the n-gram gate, which a table held in RAM never closes.
`infernix_qwen4_wide_plan_real_test` (scenarios: the expert banks, the SSD tier, MTP, two lanes, causal
scoring, `--a8-activations`, the packed BF16 KV cache, a chat prompt's pair call, `--reproducible`, every other KV
storage, a 48K prompt's 32,768-column MoE group, and a walk whose chunks a structural tap cuts below the prefill
chunk), `infernix_qwen4_wide_plan_dflash2_real_test` (DFlash2, with `INFERNIX_QWEN4_DFLASH2` naming the
drafter; skipped without it), `infernix_qwen4_wide_plan_dspine2_real_test` (DSpine2 on Qwen4-35B-A3B's FP8 artifact, the
one that keeps its experts in RAM, with `INFERNIX_QWEN4_DSPINE2` naming the drafter; skipped without it) and
`infernix_qwen4_wide_plan_a4_real_test` (the expert-A4 routes, which only FP4-Local's W4A16 banks take)
record every prefill call that runs in the wide workspace lent from the expert frames
(`testing::record_wide_scopes`) and print its arena, the forward's plan for it (`Forward::plan_run` and its
siblings, which sizes the arena) and its peak; a scope without a plan, given less than it, or peaking past
it fails. An entry runs its scenarios one after another in one process (the executable takes any list of
them), each with its own verdict line, and a failed scenario does not stop the rest.
`infernix_qwen4_prefill_group_real_test` (`INFERNIX_QWEN4_ARTIFACT`, and `INFERNIX_QWEN4_DFLASH2` for its
DFlash2 pass) submits four token prompts and then three chat prompts (each a pair call with the generation opener's
tap) behind a 900-token prompt on a four-lane Engine, so they are admitted together and prefill in prefill groups
(Flash-Next design §19.3.57), and compares each prompt's readout (256 log-probabilities and the top token), its
12-token greedy reply and its next turn's resume against the same prompts run one at a time on a fresh Engine.
Both arms leave out the default-route fast paths that couple a decode round's columns (`q8-sliced-k`,
`fp8-a8-pair`, `fp8-a8-pair-block32`, `dflash2-pairs`, and `gdn-conv-fused`, whose plain decode
has other bits than verification while a DFlash2 row verifies alone and decodes plain beside others; those the
configuration selects, read from a first Engine's load summary and printed): under them a reply decoded beside
other lanes differs from its alone run's with no group formed (NVIDIA Dense8, 2026-12-02).
It is judged by the Program's startup line (`prefill groups: ...`). Where groups are exact (the FP8 import and the
GGUF imports on the default route, any W4A16 artifact under `--reproducible`), a group must form, the chat group must
run a pair call on the default route, and readouts and replies must equal the alone runs' bit for bit; where only
exact groups may form (W4A4 experts as on Dense8 and QAD, the `expert-a4-residual` configurations) no group may form;
`infernix_qwen4_prefill_group_candidate_real_test` (the case's `candidate` argument) adds the `prefill-groups`
fast path as a candidate, so groups form there and their differences are counted; it skips where its probe Engine
does not select the path (its Engines are then the case without it). `INFERNIX_QWEN4_REPRODUCIBLE=1`
runs the reproducible route (FP4-Local: exact groups, judged bit for bit). With `INFERNIX_QWEN4_DFLASH2` the raw and
chat scenarios run again under DFlash2.
`infernix_qwen3_5_prefill_group_real_test` (`INFERNIX_TEST_ARTIFACT`) runs two scenarios on Qwen3.5 with the
`prefill-groups` fast path as a candidate (its groups couple: the MLP runs over the group's columns): four token prompts
against the same prompts one at a time, and three chat prompts of about 200 tokens (each prompt's last pass a pair
window) against the same submission on an Engine with prefill groups off, then each chat's next turn. Groups must form;
readout differences are counted and one more than 1.0 from its reference fails; replies are counted, never judged
(concurrent requests decode in batched rounds, whose kernels go by the batch); every next turn must resume as many
prompt tokens as its reference's (the pair window's tap taken inside the group's call). `INFERNIX_PREFILL_GROUPS_CANDIDATE=0`
(no path) or `INFERNIX_PREFILL_GROUPS_OFF=1` (`--prefill-groups off`): no group may form, and every readout equals its
reference's bit for bit. `INFERNIX_PREFILL_GROUP_SPEC=dflash2` runs both scenarios with the artifact's DFlash2 drafter.
Not covered: a grammar-constrained request in a group, and a discarded row of a group's first-token batch.

These tests start their Engines on one `EngineHost` per process (`tests/models/engine_host.h`).
Each start after the first takes the SSD expert tier's page-locked slots, and the expert records the
last Engine left in them, instead of page-locking 59 GiB and reading 51 GiB again, and the CPU expert
team's rates an earlier start of the same configuration settled (together about 22-26 s of a 30-34-s
Dense8 start). Everything else in a start runs as without the host.
`infernix_qwen4_engine_host_real_test` checks that Engines on a reused host give the
reproducible-route tokens of an Engine without one, keep most of the records the last left, and that a
start of the last Engine's weights takes its model and sizes a fresh start's expert cache. The
hand-run tools (forward, score, route trace) and that test's reference Engine start without a host.

The Inkling 2 and Qwen3.5-family Engine tests start theirs on the same kind of host
(`infernix::test::start_engine`): a start of the same weights as the last Engine's (the same artifact and drafter,
8-bit weights and other load options; any `--lora` or `--ablate`) takes its resident model instead of reading and
uploading it again (about 3 s of an 18-21 GiB start), binding its own adapter and sidecar, and reports
`LoadSummary::weights_reused`; a start of other weights frees it first. Their tests order Engines of the same
weights together where the checks allow. `INFERNIX_TEST_FRESH_STARTS=1` starts every Engine without the host
(each loads its weights), to compare a run's output with and without the reuse; the Inkling engine test checks
that the reuse engages (a variant's graphs Engine takes its reference's weights) unless it is set.

Most of Mistral 5 Nano's Engine tests do the same. A load of its weights takes about 13 s, 46 GiB of page-locked experts
included, and any other drafter, proposal head, weight set, adapter or sidecar is another model. `Engine::plan` reads the free
memory and does not count what the host keeps as free, so these tests make their plans before their first start or release the
host first (`infernix::test::engine_host().release()`), then start the Engines of the same weights one after another.
`prefill_wide` starts without the host: it compares the expert frames of a plan and its start exactly.

Without their artifact variable, CTest marks these real Engine tests as skipped. Real-artifact targets
carry the `real` label and `RUN_SERIAL` so CTest runs them alone. Run directly invoked GPU
integration tests serially. `INFERNIX_PREFIX_REAL_SCENARIO` selects a focused prefix scenario such as
`vision`, `late-instructions` or `concurrent`; the default is `all`. These integration checks
use behavior and state accounting rather than another numerical path's generated tokens as a golden.

The `attention` scenario checks the selected KV type, chunked prefill, concurrent Graph decode
across a resource tier, prefix continuation, and workspace bounds:

```bash
INFERNIX_TEST_ARTIFACT=$PWD/out/qwen3_6_27b.ninfer \
INFERNIX_PREFIX_REAL_SCENARIO=attention INFERNIX_TEST_KV_DTYPE=fp8 \
INFERNIX_TEST_SPECULATIVE=mtp INFERNIX_TEST_BATCH=2 \
  ./build/tests/infernix_qwen3_5_real_cases prefix
```

KV choices are `bf16`, `int8`, `fp8`, `nvfp4`, `k8v4` and `k4v2`; backend choices are
`none`, `mtp`, `dflash`, and `dflash2`, requiring an artifact with the selected component. Batch
defaults to 2; `INFERNIX_TEST_DRAFT_TOKENS` overrides the default MTP3 or DFlash7 block. The
DFlash2-specific integration executable, the n-gram lifecycle test (fifth argument) and the hybrid
prefix test (`INFERNIX_HYBRID_KV_DTYPE`) accept the same KV names and reject unknown ones.

Continuation and pressure recovery have dedicated entries:

```bash
INFERNIX_TEST_ARTIFACT=$PWD/out/qwen3_8_27b_nvfp4.ninfer \
  ctest --test-dir build -R infernix_qwen3_5_agent_continuation_real_test --output-on-failure

INFERNIX_TEST_ARTIFACT=$PWD/out/qwen3_8_27b_nvfp4.ninfer \
INFERNIX_TEST_BACKEND=dflash2 \
  ctest --test-dir build -R infernix_qwen3_5_preemption_real_test --output-on-failure

INFERNIX_TEST_ARTIFACT=$PWD/out/qwen3_8_27b_nvfp4.ninfer \
  ./build/tests/infernix_qwen3_5_native_transactions_test dflash2

INFERNIX_TEST_ARTIFACT=$PWD/out/qwen3_6_35b_a3b.infernix \
  ./build/tests/infernix_qwen3_5_real_cases invariance mtp

INFERNIX_TEST_ARTIFACT=$PWD/out/qwen3_8_27b_nvfp4.ninfer \
  ctest --test-dir build -R infernix_qwen3_5_resume_cold_real_test --output-on-failure

INFERNIX_TEST_ARTIFACT=$PWD/out/qwen3_8_27b_nvfp4.ninfer \
  ctest --test-dir build -R infernix_serve_shutdown_real_test --output-on-failure
```

`infernix_qwen3_5_native_transactions_test` also pauses a request before its first prefill chunk (an empty
replay must be granted and complete at once), and runs the prefix cache's pause lifecycle on a Device-only
cache: decode, prefill and long-prompt prefill pauses whose resumes must recompute exactly the tokens
`pause_replay_tokens` predicted (none where the pause publishes the lane's state; with `dflash2` the long
prompt's pause replays from its deepest tap, YE-01), a resume binding cancelled while its restore is staged
and then resumed again, shutdown cleanup during a staged resume, each leaving no Device-pinned block, and the
tap retry (with every Device snapshot slot held the long prompt's first planned tap is skipped; once they
return, the next boundary must take it, one skip and one retry counted, and a prompt departing past it must
resume there). `infernix_serve_shutdown_real_test` starts `infernix-serve` and
stops it (Ctrl+Break on Windows, SIGTERM elsewhere) while a client streams: the stream must end with an error
event, the prefix cache file must be saved and the process must exit 0 within 30 s.

The invariance entry checks the exact route's request invariance with sampled decoding: each
request alone against all four at once in reverse submission order, a warm off-grid prefix against
the cold request, and a KV pool for two extents serving four requests without preemption. Its
positional speculation is `none`, `mtp`, `dflash` or `dflash2` (the artifact must hold that
drafter).

`infernix_qwen3_5_speculation_invariance_dspine_real_test` runs the speculation-invariance test's `dspine` and
`dspine-ngram` drafters on the 27B (`INFERNIX_TEST_ARTIFACT`) with the DSpine drafter artifact
`INFERNIX_TEST_DSPINE_DRAFTER` names (skipped without it): every prompt's plain tokens, greedy and with presence
penalty 1.5.

The resume entries (`infernix_qwen3_5_resume_cold_real_test` and
`infernix_qwen4_resume_cold_real_test`, arguments `mtp dflash2`; Qwen4's DFlash2 case is its own entry,
`infernix_qwen4_resume_cold_dflash2_real_test`) decode 256 tokens with the
drafter, then compare the continuation resumed from the prefix cache with a cold run: on the
reproducible route the tokens and the teacher-forced log-probabilities of the 16 tokens past the
decoded text are bit-identical; on the default route, which resumes from the decode-computed
endpoint, Qwen3.5's mean log-probability difference stays within max(0.5, 4 x) that of a resume from a
prefill-made state, and Qwen4's resumed continuations are no less accurate than the cold ones: against the lossless
route (the exact model, one scoring call over the same tokens), their mean |error| over eight prompts (every second of the 16 tokens) is within
max(2 x, 0.05) of the cold ones', each prompt's printed (one prompt at 1.5 x failed healthy states until 2026-12-20;
the mean catches a fault of every prompt's state, and on one prompt only a gross one;
`INFERNIX_EXPERT_RAM_MIB` runs a Qwen4-35B-A3B NVFP4 artifact with its experts in RAM). Comparing resumed with cold directly measured the route's own distance from the exact model
on Flash-Next NVIDIA Dense8 (0.173 apart, 0.105 and 0.165 from exact; model-quality.md, 2026-12-09). A stale state measured 3.99; the NVFP4 27B's
decode-computed states differ from prefill-made ones by up to 0.185 over ten texts, since its prompt path
takes 4-bit activations and its decode path 16 (the test's comment has the measurements). The Qwen4 DFlash2 entry
runs only with `INFERNIX_QWEN4_DFLASH2`, and reports a skip without it: each Flash-Next test with a DFlash2 case
(resume, startup capture, fork route, wide plan) registers it as an entry of its own, since a skipped case inside an
entry that ran others read as a pass.
Run directly, these entries and the startup-capture one need their arguments: with none they fail (exit 2), and
when every named case is skipped they report a skip (77), never a pass with nothing checked.

`infernix_qwen4_startup_capture_real_test` (arguments `plain mtp`, and `dflash2` in
`infernix_qwen4_startup_capture_dflash2_real_test`; Flash-Next design §19.3.37; the
first-use Engine turns startup capture off through `testing::set_startup_capture`) runs two prompts, alone and then together, through an
Engine that captures each CUDA graph at its first use and one that captures the graph set at startup: on the
reproducible route the ids must be equal; on both routes no graph may be captured after the startup capture. It
prints each Engine's construction time and free VRAM. It reads `INFERNIX_QWEN4_ARTIFACT`, `INFERNIX_QWEN4_NGRAM`,
`INFERNIX_QWEN4_DFLASH2` (dflash2 skips without it) and `INFERNIX_QWEN4_KV`.

`infernix_qwen4_expert_placement_real_test` runs the reproducible route on an NVFP4 Qwen4-35B-A3B artifact with its routed
experts in VRAM and then in RAM (`INFERNIX_EXPERT_RAM_MIB`, default 18,600): 256 log-probabilities after prompts of 40 to
9,000 tokens must be equal bit for bit, and two chat prompts' greedy ids equal, alone and together. It skips where the
experts do not stay in VRAM (Flash-Next, FP8, or a card other programs fill) and drafts with `INFERNIX_QWEN4_DFLASH2`.

`infernix_qwen4_fork_route_real_test` (argument `mtp`; `dflash2` in
`infernix_qwen4_fork_route_dflash2_real_test`) starts an Engine per drafter with seven drafts and
two lanes on the default expert layout and runs a code prompt alone and two together: at every width every decode or
verification expert call of at most eight columns that has the fork route's side stream must take it (its jobs within
the staging slots), and an eight-column call must have. It prints the counts per width. The rule needs every routed
expert in RAM or VRAM: a drafter whose start was short of RAM (the rest read from the artifact, 64 staging slots by
design) is skipped and reported, so give it the RAM of an exclusive-layout start (about 60 GiB free). It reads
`INFERNIX_QWEN4_ARTIFACT`, `INFERNIX_QWEN4_NGRAM` and `INFERNIX_QWEN4_DFLASH2` (dflash2 skips without it); run it on
a shared-bank artifact (NVFP4-QAD) and a dense-shared one. Its `rows` case (`infernix_qwen4_fork_route_rows_real_test`)
runs Qwen4-35B-A3B's FP8 artifact in the exclusive layout with `INFERNIX_QWEN4_DFLASH2=bundled` on eight lanes and eight requests:
dflash2-rows' rounds of up to eight rows verify in one call of up to 16 columns, every call of 1-16 columns must keep
the fork and a 16-column call must have taken it, and a lone request's staged misses must land in the expert cache; an artifact whose expert calls past 8 columns cannot fork (not a
block-FP8 bank on its exact route) is skipped and reported.

The entries above compare requests inside one Engine. `tools/reproducible_digest.py` compares two processes: it
starts `infernix-serve --reproducible` twice with launch arguments of your choice (`--a`, `--b`: repeatable, one
argument per use, so a path with spaces stays whole; fewer expert frames through `--vram-headroom-mib`, another
`--ram-free-mib`, `--max-concurrency`), sends process B other requests first
(`--b-warmup`) and, with `--b-concurrent`, the compared requests at once, and compares the SHA-256 digests of each
compared request's committed token ids from the request log. It prints how many prompt tokens each of B's compared requests restored from the prefix cache, says which restored none after a warm-up (those checked no warm prefix), and with `--b-require-warm-prefix` fails the run then. Each process starts from its own copy of
`--expert-state` (or `off`; `--b-cold`: B without it), and the ports default to 18431-18432. It exits 1 when a
digest differs. The route resumes from the prefix cache only on the prefill chunk grid, so a request meant to resume
in B needs a shared prefix longer than the chunk, and both processes the same `--prefill-chunk` (a narrower
launch-fitted chunk is the route's documented launch-dependent case). With `--b-serve` process B runs another build
(an engine-wide refactor, a build flag or a toolchain change against the build before it), and `--route lossless`
runs both on `--lossless`, whose bits no build may change; on the default `--reproducible` route a difference
between builds is a finding to explain (its bits may change between engine versions); `--route both` runs each.
`--models FILE` compares several artifacts in one run (a JSON list of `label`, `model` and optional `args`, a list of
arguments, for both processes, such as an n-gram volume), each in `<out>/<label>/<route>`. `tests/test_reproducible_digest.py` covers
its log reading, command lines and multi-run report.

```bash
python3.11 -I tools/reproducible_digest.py --serve build/apps/infernix-serve --model out/model.infernix \
  --requests requests.json --b-warmup warmup.json --b=--vram-headroom-mib --b=3072 --b=--max-concurrency --b=2 \
  --b-concurrent --out /tmp/digest
python3.11 -I tools/reproducible_digest.py --serve old/apps/infernix-serve --b-serve build/apps/infernix-serve \
  --models models.json --requests requests.json --route both --out /tmp/digest-builds
```

`infernix_qwen3_5_calibrated_order_test` (host only) checks the Qwen3.5-122B-A10B's calibrated expert order: the
shape guard (a table serves only its exact geometry), the conversion to the warm start's state, the built-in table
(empty until generated, else 48 x 256 permutations), and that a usable saved state wins over the order while a
missing, foreign or damaged file falls back to it and `--expert-state off` starts empty.
`infernix_qwen4_expert_cache_test` checks the Qwen4 orders the same way by geometry: Qwen3.8-Flash-Next's
(NInfer's table) and Qwen4-35B-A3B's (generated, 40 x 256 permutations), and that a near geometry has none.
`tests/test_expert_cache_calibrated_order.py` covers their generator (`tools/expert_cache_replay/calibrated_order.py`:
it leaves out the columns a layer routed no expert for and infernix-serve's warm-up requests at the head of a
collected trace) and the committed 35B table.

`infernix_qwen3_5_tokenizer_golden_real_test` compares the tokenizer's ids (`src/text/tokenizer.cpp`, Qwen
pipeline) with Hugging Face `tokenizers` on about 2,600 adversarial strings (the shared corpus
`tests/text/tokenizer_corpus.py`: whitespace families, combining marks, ZWJ emoji, numbers, paths, code,
special-token spellings; plus contractions under Unicode case folding; `tests/fixtures/qwen3_5/tokenizer_golden.json`). It needs
the tokenizer files the golden was made from, not an artifact: `python3.11 -I
tests/models/qwen3_5/generate_tokenizer_golden.py <artifact> <golden.json> <dir>` writes them from any
Qwen3.5-family artifact (and regenerates the golden), and `INFERNIX_TEST_TOKENIZER_DIR=<dir>` runs the
test (skipped without it, and for a tokenizer.json of another size).
`infernix_qwen3_5_video_golden_real_test` (CPU) sends video messages through the real Frontend (its FFmpeg decode,
frame sampling, resize and chat template) and compares the whole prompt with the reference processor's ids: lossless
FFV1 videos of 2, 3 and 9 frames and 8 frames sampled to 4 (`tests/fixtures/qwen3_5/video_golden.json`). The
reference is Qwen3VLProcessor as transformers up to 5.9 expands the template's video wrapper (the Qwen3.5-family
checkpoints' versions; 5.10 and later keep the template's outer `<|vision_start|>`/`<|vision_end|>`, which the golden
stores as `ids_token_only` for the record). `python -I -B tests/models/qwen3_5/generate_video_golden.py <artifact>
<golden.json> <dir>` regenerates it with transformers 5.10 or later, torchvision and the ffmpeg command line, and
writes the resource directory; `INFERNIX_TEST_VIDEO_RESOURCES_DIR=<dir>` runs the test (skipped without it, and for
a tokenizer.json of another size).
`infernix_inkling2_tokenizer_golden_real_test` does the same for Inkling 2's pipeline (no normalizer, the
o200k-style split with case classes, `ignore_merges`): `python3.11 -I tests/models/inkling2/generate_tokenizer_golden.py
<checkpoint or artifact> <golden.json> <dir>` writes the fixture (`tests/fixtures/inkling2/tokenizer_golden.json`:
the shared corpus plus letter-case runs, folded contractions, digit and slash runs) and the resource directory,
`INFERNIX_TEST_INKLING_TOKENIZER_DIR=<dir>` runs it, and every case must also decode back to its text. With
`--sweep` the generator writes every codepoint in blocks of 64 in eight joinings (139,008 strings, about 200 MB, not
committed), which `INFERNIX_TEST_INKLING_TOKENIZER_GOLDEN=<file>` runs in place of the fixture.
`infernix_inkling2_load_plan_real_test` (CPU only) runs the loader's plan on `INFERNIX_INKLING2_ARTIFACT` (an
`inkling2_mini` conversion): the config, every binding's name, shape, format and Use, and the tokenizer over exactly
the model's vocabulary. `infernix_inkling2_canon_test` (GPU) checks the canonical functions Inkling's experts and
router add (`expm1_c`, `tanh_c`, `sigmoid_c`, `softcap_c`, four-over-six NVFP4 activations): GPU bits equal the CPU
header's exhaustively over BF16, each within 2 ulp of FP64, and four-over-six against the torch reference's fixture
(`tests/models/inkling2/generate_four_over_six_fixture.py`). `tests/convert/test_inkling2.py` converts a synthetic
checkpoint and checks every word, and `tools/convert/verify_inkling2.py` re-checks a real artifact against its
checkpoint with its own reader. The Inkling 2 Op tests (GPU, family `inkling2`): `infernix_w4a4_sparse_moe_test` (the
routed experts, also as a captured graph), `infernix_inkling2_visit_test` (embed, the mixers, message gates, short
convs and the experts' rows: bit for bit their host emulation of the pinned orders, FP64 stage criteria, and
single-column calls equal to a 22-column call, rings included) and `infernix_inkling2_attention_test` (sliding and full:
the prologue bit for bit its emulation, the output against FP64 over the represented K/V, decode = verify; the full
pool again in every `--kv-dtype` form with its codes and side records bit for bit against a host encoder, bf16p equal
to the bf16 storage of its words and a row with no packed form flagging its lane alone; the rotated k4v2 pools
against a host emulation of their Hadamard rotation and exhaustive pattern search, their rotated queries bit for bit and
within FP64 of the rotation, attention against FP64 in the rotated domain) and the `inkling2_dspark` cases (the DSpark
drafter's Ops against FP64 oracles, and a launch over several rounds' blocks giving each block's own launch bit for
bit: rotate, attention, the Markov head). `infernix_w4a4_sparse_moe_test` also
requires the one-column launch (`moe_single`) to give the separate kernels' routing and outputs byte for byte, eagerly
and in graphs interleaving both paths.
`infernix_inkling2_chat_template_test` (CPU only) renders `tools/chat_templates/inkling2.jinja` (the checkpoint's,
byte for byte) through the Jinja engine against transformers' `apply_chat_template`
(`tests/fixtures/inkling2/chat_template_golden.json`, from `generate_chat_template_golden.py`), and requires that the
render shows each of several image placeholders to be its own image's (`src/text/template_media.h`).
Three CPU tests run on the real tokenizer (`INFERNIX_TEST_INKLING_TOKENIZER_DIR`, as the tokenizer test):
`infernix_inkling2_prompt_real_test` tokenizes those renders with the Jinja engine's literal spans and requires
Hugging Face's ids (the golden's `ids`) for every conversation whose client text spells no marker, and for one whose
client strings all spell markers exactly the added tokens of its twin; `infernix_inkling2_output_session_real_test`
feeds the generated turns of `tests/fixtures/inkling2/output_session_golden.json` (`generate_output_golden.py`: the
checkpoint's `response_template` through transformers' `ResponseParser`, markers by token identity) to the output
session one token a round, in rounds of 2 to 16 with a discarded preview each, and whole, and checks its stop
strings, thinking budget, reasoning ban and raw output; `infernix_inkling2_frontend_real_test` converts the golden
conversations to Engine requests (their ids again), echoes each generated turn back as history (reporting where a
non-canonical turn departs) and checks the refusals of this slice and the context limit;
`infernix_inkling2_constraints_real_test` walks the constrained route (`src/models/inkling2/frontend/constraints.h`)
through the frontend and the output session: for each content kind, tool policy (auto under Basic, required, named,
none, parallel false, a strict tool), a JSON answer beside tools and a thinking budget, seeded walks draw every token
from its position's mask and must end in the turn's language (the JSON answer with its schema's shape, the regex and
choice texts, calls to callable tools with object arguments); a token outside a mask must be refused, and the masks'
cost is printed by legal-token count; `infernix_inkling2_decide_real_test` builds `/v1/decide`'s label alphabet on the
tokenizer, requires every generated primitive to be refused (`question_type_unsupported`: the tokenizer writes digits
in groups) and checks a prompt that opens the answer (it ends with `<|message_model|><|content_text|>`, opens no
reasoning, and its session publishes the first token as content).
`infernix_inkling2_forward_real_test` (GPU) runs the forward on `INFERNIX_INKLING2_ARTIFACT` against a CPU reference's
per-visit dump (`INFERNIX_INKLING2_REFERENCE`, a path prefix of `.bin`/`.json`): teacher-forced stages within 2^-5 of
their row maximum, the greedy continuation's argmax, decode = verify bit for bit; three lanes' prompt units in one
prompt call (200, 37 and 1 columns, then 56, 30 and 1, after 0, 300 and 2,100 positions) equal to each lane's call alone
in final hidden rows, last-column logits and state, bit for bit under every pool format and the INT8 and bf16p windows
(the Engine's prefill groups); its header says what it reports rather than judges and why.
`INFERNIX_INKLING2_PROMPT_LANES_PROFILE=n` (with `INFERNIX_INKLING2_PROMPT_WIDTH`, `INFERNIX_INKLING2_CONTEXT`) times
one prompt call of n lanes against each lane's call alone. `INFERNIX_INKLING2_PACK` loads with the bf16_p12 packing (its bits must not change:
`INFERNIX_INKLING2_LOGITS_GUARD` compares them); `INFERNIX_INKLING2_Q8` loads with `--q8-weights`' conversion and
`INFERNIX_INKLING2_A8` runs `--a8-activations`, which implies it (8-bit projections: their teacher-forced stages are
reported rather than held to 2^-5; the greedy continuation and the bit checks are judged; a census of the FP16 group
scales). `infernix_inkling2_projections_test` (GPU) requires the fused
projections launch to equal `linear()` bit for bit on one visit's real shapes (and W_o's) at widths 1-300 (past 16
columns the wide kernel), BF16 and FP32 out, plain and packed (bf16_p12 segments, escapes included); with Q8 storage
(`--q8-weights`) every output within the FP32 fold's bound of an FP64 sum of the stored codes and scales, and every
column equal to the same column projected alone.
`infernix_qwen4_forward_real_test --pack-bf16` loads Flash-Next packed as the Engine does.
`infernix_inkling2_engine_real_test` (GPU, the same variables) runs Inkling 2 through the public Engine against an eager
one-request Engine prefilling 16 columns a call: the golden prompt's greedy continuation, CUDA graphs, four sampled
requests at C = 2, 4 and 8, prefill chunks of 7, three prompts queued behind a 900-token prompt at the default chunk
(prefill groups: their solo tokens, and at least one prefilled in another lane's prompt call; again under DSpark with
the parsed reply's reasoning ban among them), and a CausalScoring Engine's logits equal to the forward test's
prompt route (`INFERNIX_INKLING2_PROMPT_LOGITS_GUARD`, which the forward test's `INFERNIX_INKLING2_PROMPT_LOGITS_OUT`
writes; without it that one check is skipped and says so) byte for byte; on a 2,300-token prompt at context 4,096, wide prefill (chunks of 100,
128, 1,000 and 4,096, one beside a decoding request) gives the greedy continuation and the scoring logits of chunks of
16 byte for byte; under `--q8-weights` (refused with `--reproducible`) an eager one-request Engine is again the
reference for graphs, C = 4, chunks of 7 and the long prompt in one call; it reports a chat turn, a thinking-budget
turn and how far `--q8-weights`' tokens agree with the BF16 weights' without judging them. Each `--kv-dtype` format of
the full pools runs as such a variant too (accepted with `--reproducible`), with DSpark equal to its plain tokens and a
10,000-token prompt's continuation the same in chunks of 4,096 and 1,000; bf16p must give bf16's tokens throughout.
`--kv-window-dtype` apart from the pools' format: bf16p windows over bf16 pools and bf16 windows over bf16p pools must
give bf16's tokens, and bf16p and bf16 windows over int8 and k4v2 pools each other's (the golden continuation, the four
sampled requests at C = 4, a 160-token reply plain and under DSpark, the 10,000-token prompt in chunks of 4,096 and
1,000); int8 windows over bf16 pools run as a variant.
A forced MoE stall (the down pass's error word, through a test seam) must fail its request with the stall's error, and
the next request must equal an undisturbed run (`INFERNIX_INKLING2_STALL_ONLY=1` runs that case alone).
`infernix_inkling2_constrained_engine_real_test` (GPU, `INFERNIX_INKLING2_ARTIFACT`) runs constrained requests (JSON
Schema greedy and sampled, regex, choice, a required tool choice with a strict tool, Basic tool protection) through the
public Engine: an eager Engine without a drafter is the reference, and CUDA graphs, C = 4 beside unconstrained requests
(each giving its solo tokens), DSpark (auto with graphs, 7 drafts eager) and DSpark with `--lm-head-draft` must give
its tokens, each answer in its language. Token constraints (`/v1/decide`'s generated primitives) on a prompt that opens
the answer must keep every token in its step's set and the forced steps exact, step 0's draw (restricted
probabilities, mass, observed log-probabilities, captured logits) must match an unconstrained readout of the same
position within 2e-4, and graphs, C = 4 beside other requests and a DSpark Engine must give the eager tokens and draws
bit for bit. It reports a free tools turn's raw text and whether a text turn with a tool declared gives the same tokens
under Basic protection as free.
`infernix_inkling2_dflash2_real_test` (GPU, `INFERNIX_INKLING2_ARTIFACT` and `INFERNIX_INKLING2_DFLASH2`, the DFlash2
companion converted with recipe `inkling2_mini_dflash2` or the recommended `inkling2_mini_dflash2_nvfp4_mlp`, whose
BF16, Q8 and NVFP4 weights the oracle decodes on the host; `INFERNIX_INKLING2_DFLASH2_ENGINE_ONLY` /
`_ORACLE_ONLY` run one half) runs the DFlash2 drafter against an FP64 oracle of its
mathematics on the real context features of two documents' openings frozen in `tests/fixtures/inkling2` (700 and 2,300
tokens, read from an Engine prefill through a test seam): where the oracle's own BF16 roundings leave its argmax and its
margin above twice their effect, the draft must be its argmax, and the confidence within twice the roundings' effect (as
log-odds where it lies within 1e-4 of neither 0 nor 1, since a probability's change shrinks near them, and within 2√2
times their effect, since the drafter's roundings and the oracle's are two independent realizations of them; saturated,
as a probability; in either regime a confidence within 0.01 of the oracle's passes, the smallest difference judged), with
the text head and with `--lm-head-draft`. Through the Engine every request (greedy, top-20 and whole-vocabulary sampling, C = 1, 2, 4
and 8, graphs and eager, with and without `--lm-head-draft`, a prefix-cache resume) must give plain decoding's tokens;
then acceptance gates: a request beside three others drafts as alone (within 0.05), the commit-written rings serve at
least 0.75 of a prefill's, and DFlash2 accepts more than DSpark on a code and a maths prompt. It reports the sampled
acceptance at a fixed 7 drafts. `INFERNIX_INKLING2_DFLASH2_ENGINE_ONLY` and `_ORACLE_ONLY` run one half. With
`INFERNIX_INKLING2_DRAFTER=dflash2` the prefix-cache, preemption, constrained-engine and adapter real tests draft with
that companion instead of DSpark.
`infernix_inkling2_ngram_copies_real_test` (GPU, `INFERNIX_INKLING2_ARTIFACT`, optional `INFERNIX_INKLING2_DFLASH2`)
checks n-gram copies (`--ngram-draft-tokens 15`): on a passage repeated greedily and sampled, a renamed function under
the reasoning ban and the passage as a JSON string under a schema, every configuration must give an Engine without
speculation's tokens. Sections (`INFERNIX_NGRAM_COPIES_SECTIONS`, default all): `policy` (copies alone with graphs and
eager, beside DSpark and DFlash2), `forced` (`testing::set_copy_everything`: every round with a match copies up to 15
drafts and every third copy of 8 or more has a first draft the target rejects; the JSON case must copy), `storage`
(forced copies beside DSpark under every `--kv-dtype` and the int8 and bf16p windows, each against its own plain
tokens), `c2` (two requests at once, by the policy and forced, against their solo tokens), `trees` (n-gram and
DFlash2 trees of 16 columns and 3 paths, `testing::set_tree_policy`: every tree that forms with copies by their policy
and forced, alone with graphs and eager and beside each drafter, DFlash2 trees alone and with n-gram trees, then the
cost policy; ~2.4K-token prompts at 8192 context, past every ring; two requests at once; forced trees under
`--kv-dtype` int8, fp8, nvfp4 and k8v4, int8 windows and the reproducible route against each start's plain tokens,
with the two-versions prompt added; a forced arm must have had a side path win, an incremental shadow sync and two
whole ones; bf16p storage, `--max-concurrency 8` and DSpark trees must be refused)
and `probe`
(`testing::set_tree_probe`: how often another copy source, or one of DFlash2's alternates, held the target's token
where a round was rejected, by depth; with `INFERNIX_NGRAM_COPIES_PROBE_PROMPTS`, `;`-separated raw prompt files
ended by `<<<END>>>` lines such as tree-verification.md's two-versions and single-source workloads, continued for
`INFERNIX_NGRAM_COPIES_PROBE_TOKENS`, default 400). Every configuration runs to its end and the test lists its
mismatches; it prints each section's seconds and the one-row round times the copy choice measured.
`infernix_inkling2_options_test` (CPU only) passes every launch option Inkling 2 refuses through infernix-serve's parser,
`normalize_inkling2_options` and `serve::refuse_unsupported_options` (each must be refused by its flag), and the
configurations its callers start with (the server's and the launcher's defaults, tools/ablate's engines,
infernix_bench's, the real tests' and infernix-perplexity's options), which must start; a scoring start must report
the generation options it leaves unused.
`infernix_inkling2_preemption_real_test` (GPU, `INFERNIX_INKLING2_ARTIFACT`) runs requests that together outgrow a KV
pool of one 4,096-token context (two 1,500-token prompts with 900-token greedy replies, plain, under DSpark and with
INT8 KV; three sampled requests under DSpark; two with a presence penalty; the cache off, where a resume replays its
ledger, plain, under DSpark with INT8 KV and under `--a8-activations`; a 2,600-token prompt prefilled in 512-token chunks
beside a reply; two 12,000-token prompts with 6,000-token replies in a 32,768-token pool, DSpark and INT8 KV; n-gram
copies with `--ngram-tree-nodes 16`, every tree taken and side paths forced to win, alone and under the drafter with INT8
KV and the cache off, where the pressured Engine must run tree rounds a side path wins): there must
be preemptions, and each request's tokens must equal its tokens alone in an Engine whose pool holds every lane. It
reports the snapshot restores, replays, replayed tokens and time paused, and checks that the owner's launcher configuration of
2026-11-25 (240,000 tokens, four lanes, INT8 KV, vision offloaded, the embedding on the host, DSpark with
`--lm-head-draft`) plans, starts and serves a request (`INFERNIX_INKLING2_NO_OWNER_CONFIG` skips that). Its first case
cancels two requests once one is paused and serves a third: the Program must keep no capture result once idle (neither
the cancelled pause's nor a released lane's last capture landing after its release; `INFERNIX_INKLING2_ONLY_CANCEL_CASE`
runs that case alone).
`infernix_inkling2_prefix_cache_real_test` (GPU, `INFERNIX_INKLING2_ARTIFACT`; its cases listed in its header) resumes
requests from the prefix cache and requires a cold run's bits; case 14, the idle next-turn prefill on the default,
DSpark and reproducible routes, requires the next turn to resume at the history's end with an uncached run's tokens and
a request arriving mid-pass to be admitted within about one call (`INFERNIX_INKLING2_PREFIX_NEXT_TURN_ONLY` runs it
alone, as `INFERNIX_INKLING2_PREFIX_SSD_ONLY` and `INFERNIX_INKLING2_PREFIX_RAM_ONLY` run theirs).

`infernix_mistral5_short_prompt_assist_real_test` (GPU) needs `INFERNIX_TEST_MISTRAL5_FULL`. It compares
the logits for 32-, 64- and 65-token prompts as the expert cache warms, on one Dense8 lane with INT8 KV
and no prompt reuse. It checks that the CPU served misses and that expert placement actually changed.

`infernix_mistral5_prefill_real_test` (GPU) compares Nano's prompt calls bit for bit. It needs
`INFERNIX_TEST_MISTRAL5_FULL`, a full artifact with its MTP drafter and proposal head, and
`INFERNIX_TEST_MISTRAL5_CORPUS`, a text file of at least 16,384 of its tokenizer's ids separated by white space (all
entries but `wide` read the first 4,096); without either it skips. The plain entry compares the logits after 2,047 and
4,096 tokens in calls of 128 to 4,096 on the exact route. Each other entry,
`infernix_mistral5_prefill_<name>_real_test`, sets a variable that chooses another check:

- `fast` (`INFERNIX_TEST_MISTRAL5_FAST`): the same comparison with the default route's prompt paths. Calls of up to 1,024
  tokens are compared with each other and wider ones with each other, as the experts' arithmetic goes by the width.
- `graphs` (`_GRAPHS`, `_K3`): captured graphs against eager decoding, plain and with one and three drafts: the same
  logits, tokens and accepted drafts. `a8`, `a4` and `blocked` (`_GRAPHS` with `_A8`, `_A4` or `_BLOCKED`) do so with one
  draft under `--a8-activations`, `--expert-a4-activations` and `--kv-dtype fp8-blocked`.
- `lent` (`_LENT`): two lanes whose prompt calls borrow memory from the expert cache, alone, together, beside a cancelled
  one and with loans refused, give the tokens of calls of 128.
- `wide` (`_WIDE=1`; `0` for no draft, `_WIDE_MIXED8` for that weight set): calls of 4,096, 8,192 and 16,384 tokens give
  the same logits with as many expert frames, and a planned start gets the frames its plan says.
- `chunks` (`_WIDE=2`): 57,000 tokens in calls of up to two chunks of 16,384 give the logits and the drafted reply of
  calls of one chunk of 8,192, and their experts are counted once a call.

`infernix_conformance_real_test FAMILY [SCENARIO...]` (GPU; one CTest entry a family, each with its artifact variable) is
the Engine conformance suite: the same scenarios on every model family through the public Engine, on the reproducible
route. `withdrawal` reports a row as non-finite (`runtime::testing::set_nonfinite_fault`) in a request's prefill, in its
decode and beside another lane, requires the prefix cache and its file to hold what they held before, and checks the
`cache_created_prompt_tokens` the retries report; `requests` checks concurrent requests, a cancellation inside the decode
rounds and a thinking budget's forced tokens under penalties; `branch` requires a prompt that shares a long beginning with two others to
start where the second parted from the first, with an uncached run's tokens (Qwen4, Nano and Muse Glimmer); `paused` and `paused_prompt` fail a request after a pause
(in its decode, in its prompt) and a resume; `memory` sweeps device memory shortages over a request's work
(Inkling 2, Nano and Muse Glimmer; the Qwen families' own tests run the same steps); `reply` requires a next turn that repeats
a reply to resume at its end and to go on as the reply would have, on the default route, and where replies are kept on the
reproducible route too (Muse Glimmer) to equal an uncached run, also after a pause inside a reply; `next_turn` requires the idle prefill to
compute the history as the next request renders it, after a text and after a tool call; `slow_grammar` requires a lone prompt to run
beside its grammar's compile but for its last unit, while other requests are served; `images` requires two pictures side by
side to give their solo tokens, a second turn that resumes past a picture to equal an uncached run, also two of them at once, and the family's drafter,
`--vision-offload on` and both to give the plain resident tokens (it is skipped without the family's vision artifact:
`INFERNIX_INKLING2_VISION_ARTIFACT` for Inkling 2, the suite's own elsewhere); `ssd` requires a continuation whose entries a small
Host tier gave up to be read back from the SSD tier with an uncached run's tokens, before and after a restart on the prefix cache
file; `drafting` requires greedy drafted replies to equal plain ones with no top-k, a presence penalty, a one-token constraint, a
grammar of one literal and output budgets that end inside a round, and seeded sampled ones to run. The drafter is each record's
(`INFERNIX_QWEN4_DFLASH2` and `INFERNIX_TEST_MUSE_DFLASH2_ARTIFACT` name companions). A family is a record in
`tests/models/conformance/family_record.h`; a scenario it does not support is named there with the reason.
`infernix_frontend_contract_test` (CPU) holds the four chat frontends to the same rules: stops, raw output, cancellation at every point of a
reply, thinking budgets and loop guards whatever the rounds, histories with a call or a result missing, tool declarations, calls and
prompt lengths. A family's record (`tests/models/conformance/frontend/family.h`) names the rules it cannot follow and the known
differences; one that no longer occurs fails the test too. Qwen's needs no files, the others
`INFERNIX_TEST_INKLING_TOKENIZER_DIR`, `INFERNIX_TEST_MISTRAL5_TEKKEN` and `INFERNIX_TEST_MUSE_RELEASE_METADATA`.
`infernix_inkling2_lossless_real_test` (GPU, `INFERNIX_INKLING2_ARTIFACT`) checks the `--lossless` route's cache form
(generation) against its window form (scoring), the exact oracle: a 1,226-token sequence's logits byte for byte over
calls of mixed widths (one wider than a sliding visit's ring, single-column decode calls, calls across the ring's wrap
and the 1,024-key window, a restored state) through a permuted block table; then Engine generation: greedy tokens are
the lossless scoring Engine's top tokens, prompt readouts (resumed from the prefix cache too) its log-probabilities bit
for bit, and sampled requests give the same tokens alone, two at once, at another chunk, resumed, read back from the
SSD tier and restored from a prefix cache file.
`infernix_qwen3_5_echoed_empty_reasoning_test` (CPU only, the same directory) checks that past replies are encoded as
the reference tokenizer encodes the rendered text, in one pass: through the real Frontend and the maintained Qwen3.8
and Qwen3.6 templates, a reply whose reasoning is empty or was not sent back renders `<think>\n\n</think>` as the ids
`<think>` 271 `</think>` (GitHub #95), and departs from the prompt and generated ids one id before the prompt's end; a
reply with reasoning (opening with a letter, digit, quote, CJK, emoji or punctuation) and a thinking-off answer render
as generated, so their endpoints serve the next turn; and each history has one reply frontier a reply, the reply's
start or, for a merged start, the first token boundary past it.
`infernix_qwen4_reply_echo_real_test` (CPU only; `INFERNIX_TEST_QWEN4_TOKENIZER_DIR`, a Qwen4-35B-A3B artifact's
tokenizer files as the converter normalized them, which `generate_qwen4_tokenizer_golden.py` writes from an artifact,
and its compat `chat_template.jinja`; the release's raw files keep `</think>` special, which the frontend refuses)
checks that Qwen4's replies come back as generated: the template
is read as `<think>` ... `</think>` with calls joined directly; a reply of reasoning and two joined calls, of reasoning,
text and a call, of reasoning and an answer (unconstrained), and of a call with thinking off, taken as the next
request's history holds it, is allowed id by id by the constrained route's masks, read by the output session as that
reply, and rebuilt from what it published into the same history ids (the reply frontier is the generation prompt's
end); the marks a chat API and the template give the next request lie within its last 8 tokens, and a turn that resumed
at the reply's endpoint plans no snapshot for them; the history shows whether its client returns reasoning; and a
thinking budget's control ends with a bare `</think>` that a call follows directly. On the GPU, `infernix_qwen4_real_cases prefix_cache --echo` counts such turns' prefill calls and
snapshots: on a Qwen4-35B-A3B NVFP4 artifact with its experts in VRAM one call and no snapshot (a snapshot still for a
client that may drop the next reply's reasoning), and with
`INFERNIX_EXPERT_RAM_MIB=18600` (experts in RAM), as on Flash-Next, a snapshot every turn.

The agent entry checks multi-turn continuation and branching. The preemption entry exercises
Replay recovery and cancellation while paused or replaying; `INFERNIX_PREEMPTION_REAL_SCENARIO`
selects `all`, `replay`, `cancel-paused`, `cancel-replay`, `cache-replay` (the prefix cache on,
each resume binding from a snapshot of its own prompt; skipped by `all` under a test constraint),
`fairness` or `cache-fairness` (two long generations in one context of KV: bounded service turns
must give each at least two recoveries with new output before either ends, and a short request
submitted under pressure keeps its queue deadline), or `conversations` (two greedy three-turn
conversations that do not fit the 4,096-token pool together: the turns must pause each other at least
once, every later turn must resume from its previous turn's whole context less one block, and on `none`
and `mtp` Replay may recompute at most one prefill chunk per pause; skipped by `all` under a test
constraint), `shutdown-paused` (an orderly stop answers a paused client before the Program's shutdown
cleanup) or `late-binding` (a request whose queue deadline passes after the worker's expiry sweep and
before its binding gets the queue timeout, and the next request runs). Native transaction tests cover pause and
Replay with the exact ledger splits, grammar-row failure and replayed sampling counts; their
positional backend is `none`, `mtp`, `dflash` or `dflash2`. Each backend requires an artifact containing that component.
Public-HTTP latency and output gaps are measured separately by the
[TTFT campaign](../tools/bench/ttft/README.md).

`infernix_qwen3_5_real_cases tools [none|mtp|dflash|dflash2] [graph|eager|basic|replay|cancel] [concurrency]`
uses `INFERNIX_TEST_ARTIFACT` for strict tools, thinking, raw continuation, mixed batches, and
call/result prefix reuse, and required-tool → JSON continuation with committed constraint observations.
`basic` checks default constraints with open/complex schemas, continuation,
streaming and mixed strict/basic/free rows. The `replay` mode forces resource pressure and
validates the completed argument value after recovery; `cancel` interrupts the paused request.
`INFERNIX_TEST_TOOL_REPORT` appends schema/output/timing JSONL.
`python3 tests/models/qwen3_5/test_tool_schema.py` checks the native Qwen grammar and decoder against
`jsonschema` (dependencies in `tests/text/requirements.txt`), including string pattern/Unicode-length
intersections. The JSON Schema oracle also covers finite-value filtering, reference/union siblings,
closed-object and positional-array intersections, draft-07 tuples, recursive conjunctions,
numeric endpoints and JSON publication rounding. HTTP parsing tests check schema-number precision
before protocol adapters serialize the schema.

`infernix_qwen3_5_real_cases grammar [none|mtp|dflash|dflash2] [graph|eager] [concurrency] [vision]` uses
`INFERNIX_TEST_DRAFT_TOKENS` to override the default draft count of three,
`INFERNIX_TEST_NGRAM_DRAFT_TOKENS` to add n-gram copy rounds, `INFERNIX_TEST_DRAFT_TREE_NODES` to give
DFlash2 a tree width for every batch size (constrained rounds still verify chains), and
`INFERNIX_TEST_ARTIFACT` to check GBNF/JSON/schema/choice/regex content, sampling, thinking, continuation, prefix reuse
and mixed batches. `infernix_regex_choice_test` checks literal-set prefix masks and regex edge cases;
`python3 tests/text/test_regex_choice.py` compares regex membership with independent fullmatch semantics.
Set `INFERNIX_TEST_CONSTRAINT=grammar` or `json_schema` on the preemption test to
check matcher continuity through Replay and cancellation. `infernix_grammar_test` and
`infernix_json_schema_test` cover CPU language semantics. `infernix_json_schema_oracle_test` compares
supported schemas with the independent Python `jsonschema` validator; install its dependency with
`python3 -m pip install -r tests/text/requirements.txt` in the selected test environment.
The sampling and speculative Op tests qualify masks against independent mathematical oracles.

The capability-evaluation coordinator has its own environment and unittest entry point:

```bash
PYTHONPATH=eval eval/.venv/bin/python -m unittest discover \
  -s eval/tests -p 'test_*.py'
```

Run the serving contract manually after starting a resident server in another terminal:

```bash
./build/apps/infernix-serve out/qwen3_6_27b.ninfer \
  --host 127.0.0.1 --port 18080 --vision
```

```bash
python3 -m tools.smoke.serve_contract \
  --base-url http://127.0.0.1:18080 --model qwen3.6-27b
```

This smoke check is intentionally not a CTest: it needs the real artifact, a supported GPU, and a
server process that remains alive while the client exercises OpenAI Responses/Chat, Anthropic,
state, streaming, and multimodal requests.

The thinking-preservation fixture starts and stops its own server, submits a fixed two-step tool
history, compares stripped and preserved closed-turn prompt lengths, and verifies compatible
prefix reuse, speculative execution, frontier bounds and Responses inheritance:

```bash
python3 tools/smoke/serve_thinking_preservation.py \
  --artifact out/qwen3_6_27b.ninfer --backend mtp

python3 tools/smoke/serve_thinking_preservation.py \
  --artifact out/qwen3_6_35b_a3b.ninfer --backend dflash
```

The shared messages are in
[`fixtures/serve/qwen3_6_thinking_preservation.json`](fixtures/serve/qwen3_6_thinking_preservation.json).

## Checked builds

`-DINFERNIX_MEMORY_CHECKS=ON` compiles the host code with AddressSanitizer and the standard library's own bounds checks: a test ends at
the first access outside a `vector`, `span`, `string_view` or `array`, or to freed memory. A tree of its own, for the CPU tests, before
a release or after a change to code that walks buffers:

```bash
cmake -S . -B build-checked -DBUILD_TESTING=ON -DINFERNIX_BUILD_APPS=OFF -DINFERNIX_MEMORY_CHECKS=ON ...
cmake --build build-checked -j 4
INFERNIX_TEST_TIMEOUT_SCALE=20 ctest --test-dir build-checked -L cpu -j 4 --output-on-failure
```

The programs need the compiler's `bin` folder on `PATH` (Windows: `clang_rt.asan_dynamic-x86_64.dll`), about 25 GB of disk and, for the
grammar tests, 8 to 20 times as long. Kernels are not covered: for those, `compute-sanitizer --tool memcheck` runs an operator's test
program as it is ([`tools/op_memcheck.py`](../tools/op_memcheck.py)).

## The list of this machine's artifacts

The two tools below read one local JSON file. It is the `LOCAL.json` of `tools/quality/certify.py`, with more keys and
fields. Each entry has a `path` to a file or a folder. An artifact's entry may also name its companions:
`ngram_volume`, `draft_model` (`"bundled"` when the artifact holds its drafter), `dspine_drafter`, `loop_adapter`,
`lora`, and `screened_heads` (`true` or `false`). A key that is absent means "not on this machine". An unknown field or
a missing file is an error.

```json
{"q27": {"path": "E:/models/qwen3_8_27b_nvfp4-official.ninfer", "lora": "E:/adapters/q27"},
 "rc": {"path": "D:/models/flash-next-00001-of-00003.infernix", "ngram_volume": "D:/models/flash-next.ngram"},
 "mistral5": {"path": "D:/models/mistral5-nano-00001-of-00002.infernix", "screened_heads": true},
 "mistral5_tekken": {"path": "E:/models/nano/tekken.json"}}
```

The keys are those of `ROWS` in [`tools/smoke/options.py`](../tools/smoke/options.py) and of `VARIABLES` in
[`tools/smoke/real_tests.py`](../tools/smoke/real_tests.py).

Neither tool changes `PATH`. It must reach the DLLs the CLI and the tests load.

## Option sweep

`tools/smoke/options.py` starts the CLI once for each row of artifact and options. The request is a count from 1 to 60,
and the reply must hold the whole count. Run it after a wide engine change. It uses the GPU.

```bash
python3.11 tools/smoke/options.py --artifacts LOCAL.json --infernix build/apps/Release/infernix.exe --out out/smoke
```

`--list` prints the rows and which can run here. `--quick` runs one row an artifact and every row that has stopped an
engine. `--only PART` picks rows. `--baseline EXE` runs a failing row once more on another build. `--lock FILE` holds an
additional lock while each row runs. A row ends as ok, failed or not run. A second run with the same engine file skips the
rows that passed (`--again` runs them too). The exit status is 1 when a row failed, 2 when nothing ran, else 0.

## Real-model test runner

A real test without its variable skips, and the suite stays green. `tools/smoke/real_tests.py` sets the variables from
the list and runs tests with the label `real`. Tests that share a CTest fixture run together so setup and
cleanup run once. The report includes any fixture tests CTest adds to the selection, including failures in
cleanup. The Qwen4 fault and SSD checks report a missing DFlash2 drafter as a skipped arm.

```bash
python3.11 tools/smoke/real_tests.py --build build --artifacts LOCAL.json --out out/real
```

Each line of `results.jsonl` holds the test's seconds (ctest's JUnit time; null when it was not started), and the run
ends with the ten longest tests.

`--list` prints each test and its unset variables. `--family` and `--only` narrow the choice. `--label` picks
another CTest label, such as `artifact_pass`. The exit status is 1 on a
failure, 3 when a test or an arm did not run, and 0 only when everything chosen ran.

The Qwen4 tests take one artifact at a time. The default is the list's `rc` (Flash-Next). Pass
`--qwen4-artifact q4m` for the cases of the Qwen4-35B. The list cannot give the Inkling 2 prompt logits guard
(`INFERNIX_INKLING2_PROMPT_LOGITS_OUT` writes it and `..._GUARD` reads it), so that arm shows as skipped unless you set
it. The invariance case would run every comparison with `INFERNIX_TEST_LORA` and `INFERNIX_TEST_LOOP_ADAPTER`, so a test
that holds it does not get them from the list.

Switches change what a test does. Some other variables name a file that adds to a run, such as an ablation file, a
LoRA adapter or an expert stripe. The runner leaves both to you: `--help` names them all.

Mistral 5 Nano's variables:

| Variable | What it names | List entry |
|---|---|---|
| `INFERNIX_TEST_MISTRAL5_FULL`, `_ARTIFACT`, `_INDEXED`, `_HOST` | the full artifact | `mistral5` |
| `INFERNIX_TEST_MISTRAL5_SCREENED` | the artifact stores its head screens | `mistral5.screened_heads` |
| `INFERNIX_TEST_MISTRAL5_SLICE`, `_TIER` | the positions 4,5 slice used by the CPU-assist, ablation and LoRA slice tests (`tools/mistral5/reference/build_slices.py`, then convert) | `mistral5_slice` |
| `INFERNIX_TEST_MISTRAL5_TEKKEN` | the checkpoint's `tekken.json` | `mistral5_tekken` |
| `INFERNIX_TEST_MISTRAL5_CORPUS` | at least 16,384 token ids as text | `mistral5_corpus` |
| `INFERNIX_TEST_MISTRAL5_TOKENIZER_GOLDEN` | optional: another golden file | `mistral5_tokenizer_golden` |
| `INFERNIX_TEST_MISTRAL5_R1` | the pair diagnostic's reference (also needs `_TRACE`, an output) | `mistral5_r1` |
| `INFERNIX_TEST_MISTRAL5_CPU_DIR` | a folder that must not exist yet | made under `--out` |

Nano's switches are `_A4`, `_A8`, `_A8_ONLY`, `_BF16`, `_BF16_MMA`, `_BLOCKED`, `_CHART`, `_FAST`, `_GATE`, `_GRAPHS`,
`_K3`, `_LENT`, `_LOSSLESS`, `_REFERENCE`, `_VERIFY_FORK`, `_WIDE` and `_WIDE_MIXED8`. `_STRIPE` names an expert
stripe file.

## What belongs here

A permanent test should protect one current risk, such as:

- exact artifact bytes, geometry, object binding, or conversion transform;
- a numerical operator contract with an independent oracle;
- model Frontend or Program frontier, prefix, MTP, or multimodal behavior;
- generated-token commit/stop/cancel consistency;
- public benchmark or OpenAI/Anthropic observable behavior;
- a reproduced supported bug.

Performance-only assertions belong in benchmarks and profiler review. Source scans,
implementation-shape assertions, trivial getters/configuration, retired command surfaces, and
broad additions without a concrete regression risk do not belong in the permanent suite.

## DFlash2 Engine integration

The DFlash prefill regression checks actual KV contents after a StateImage fork and a conflicting
decode binding, including shortened chunks and oversized local/full KV appends. It uses native
Program storage and the production prefill route; select the draft component stored in the artifact:

```bash
cmake --build build -j --target infernix_qwen3_5_real_cases
INFERNIX_TEST_ARTIFACT=out/qwen3_8_27b_nvfp4.ninfer \
  build/tests/infernix_qwen3_5_real_cases dflash_prefill dflash2
INFERNIX_TEST_ARTIFACT=out/qwen3_6_35b_a3b.ninfer \
  build/tests/infernix_qwen3_5_real_cases dflash_prefill dflash
```

The Engine test uses an artifact containing DFlash2 and checks output budgets, speculative activity,
forced thinking-control append, penalty-enabled sampling, compact batches with unequal budgets,
same-route same-seed replay, retained/fresh prefix behavior and absence of a full backend KV pool.
A shared DFlash/DFlash2 fixture starts decode at token 63, verifies across the page boundary, stops
after one target column at token 64, and checks the exact retained frontier and subsequent generation
with and without reuse.
The KV Store test checks exact mapping and reservation accounting for the same transition.
K>=7 also exercises a stop inside a licensed block; K=15 additionally checks oversized prefill,
local ring wrap, and the logical context-capacity tail. Optional Vision runs image/video capture
and prefix restore. Zero extra Device StateImage slots exercise Host snapshot/restore.

```bash
cmake --build build -j --target infernix_qwen3_5_real_cases
INFERNIX_TEST_ARTIFACT=out/qwen3_8_27b.ninfer \
  build/tests/infernix_qwen3_5_real_cases dflash2 15 1 1 8
INFERNIX_TEST_ARTIFACT=out/qwen3_8_27b.ninfer \
  build/tests/infernix_qwen3_5_real_cases dflash2 7 1 0 2 bf16 1 0
INFERNIX_TEST_ARTIFACT=out/qwen3_8_27b_nvfp4.ninfer \
  build/tests/infernix_qwen3_5_real_cases dflash2 2 0 0 2 int8
```

Arguments are K, Graph enabled, optimized head enabled, maximum B, target KV (`bf16`, `int8`,
`fp8`, `nvfp4`, `k8v4` or `k4v2`), Vision enabled, and extra Device StateImage slots. Defaults are
`15 1 1 8 bf16 0 3`. An optional eighth argument, a `--draft-tree-nodes` table such as
`16,12,12,10` or `auto`, runs the fixture through DFlash2 tree verification (with `auto`, the
same-seed replay check is skipped because the chosen widths follow measured round time); CTest
runs a table on INT8, K8V4, NVFP4 and K4V2 as `infernix_qwen3_5_dflash2_tree_<kv>_real_test`. Run
GPU integration tests serially. The
individual Op suites remain the numerical/state-transition oracle; the fixed Engine fixture does
not define bit parity across arbitrary floating-point routes.

The tree greedy test decodes six prompts greedily (160 tokens each) with a 16-column tree and
compares every committed token with a fresh one-token greedy prefill of the exact committed prefix,
scoring each disagreement on a CausalScoring Engine. A context built by decode rounds rounds
differently from one prefill, so chain decoding disagrees with this oracle too (about 3 % of the
positions, at low-confidence tokens). A state or compaction error after a side branch would leave
the target's choice at most later positions; the test fails above 10 % disagreements or when a
committed token is more than 6 nats below the oracle's.

```bash
cmake --build build -j --target infernix_qwen3_5_real_cases
INFERNIX_TEST_ARTIFACT=out/qwen3_8_27b_nvfp4.ninfer \
  build/tests/infernix_qwen3_5_real_cases dflash2_tree_greedy int8 16
```

Arguments are the target KV, the tree table (`auto` for automatic widths, `0` runs chain decoding
against the same oracle, `block` `--draft-tokens auto`'s `adaptive-dflash` rounds), output tokens
per prompt and K; defaults are `int8 16 160 7`. Optional further arguments: the drafter (`dflash2`,
or `dflash` for the 35B-A3B), n-gram copy drafts (`auto` for `--ngram-draft-tokens auto`), the
streams decoded at once, and a prompt file replacing the six short prompts (whole prompts, each
ended by a line `<<<END>>>`, such as `bench/decode_quality/copy_prompts.py`'s copy-heavy rewrites).
CTest runs it on INT8, K8V4, NVFP4 and K4V2, and the block rounds of both drafters, beside
15-draft copies and at two streams with the automatic window. `infernix_qwen3_5_dflash_tree_greedy_real_test`
and its two-stream form run DFlash trees (16 columns at K=7) on the 35B-A3B;
`infernix_qwen3_5_mtp_tree_greedy_real_test` and its two-stream form run MTP trees (8 columns on a
3-draft chain, with the drafter argument `mtp`) on the NVFP4 27B.

`infernix_qwen3_5_ngram_tree_real_test` checks n-gram trees (`--ngram-tree-nodes 16` beside copies of
up to 31 drafts) on a prompt that shows a fragment in two versions and asks for one of them again:
the tree arm must accept the other source's branch, and its greedy stream must equal the chain
arm's up to their first difference, where both tokens must be a near-tie of the target (within
1.5 nats on a CausalScoring Engine). Arguments: the drafter (`dflash2`, `mtp`, or `dflash` for the
35B-A3B), the streams decoded at once and the KV format; CTest runs DFlash2 at one and two streams
and MTP on the NVFP4 27B, and DFlash at two streams on the 35B-A3B. On Qwen3.8-Flash-Next,
`infernix_qwen4_ngram_tree_real_test` (`INFERNIX_QWEN4_ARTIFACT`, and `INFERNIX_QWEN4_DFLASH2`
for its DFlash2 section) runs both arms with the copy and tree choice overridden
(`testing::set_ngram_policy_override`: copies to a two-path tree's depth, every eligible tree), as
the cost policy rarely verifies a tree on an offloaded artifact. A tree arm's stream leaves its chain arm's where the
arms' verification widths flip one of the route's near-ties, and from there each is a decoding of the route along its
own text, so the test separates a tree error from the route's own tokens by checks that do not depend on where that
text goes:

- **Path-row check** (`testing::set_path_row_check`, every tree round of every tree arm). From the tree call's own data,
  on every artifact: a greedy row's emitted tokens are the greedy walk of the tree over the call's logits (the gather
  and the acceptance); side rows' columns shared with row 0 give row 0's bits (the same tokens in the same call:
  offloaded experts' cache and CPU service serve both alike); the promoted one-row round's records (GDN, QSA, PLE,
  drafter inputs) are the accepted row's as the tree call left them, and after a side branch the lane's pages are the
  row's own, bit for bit. With resident experts (no CPU miss service) every tree round also first verifies each path as
  a one-row call of its W columns and again padded to the tree call's R x W columns: each tree row must equal its path's
  padded call bit for bit. It reports how far the W-column calls differ (the fast route's verification arithmetic
  depends on a call's column count: on the Qwen4-35B Dense8 most columns move by more than a logit and a few near-ties
  flip) and the promoted records against them. Offloaded experts take none of those calls: they would move the expert
  cache, and an expert the CPU computes gives other bits than the GPU's.
- **Regret** (the lossless route scores each stream on its own prefix), over each stream's answer: the request
  generates 600 tokens with its stops off (the raw prompt has no chat template, so the model first closes the prompt's
  turn with `<|im_end|>`), and the answer ends at its first `<|endoftext|>` (about 560 tokens). The tree arm's answer
  may have at most two more tokens whose regret exceeds 1 nat than the most any chain arm of the run has, and none above
  5 nats from its first difference with its chain arm on. Tokens after the answer carry none, and their logits move by
  several nats with the rounds' widths alone, so each stream's worst regret there is reported, not judged. The first
  difference is printed with the tree rounds near it.
- **Engagement**: the free-running tree arms must verify trees. A copy meets its other source at the first edit only
  (after it the followed version's match is the longer and leads the tree), so side branches are required on 14
  anchored requests instead: for each edit, a version pair differing there alone, the copy already written up to the
  edit's line, asked for version 1 and for version 2.

With `INFERNIX_QWEN4_DFLASH2` it also runs DFlash2 trees (`--draft-tree-nodes`, path rows) without copies against
DFlash2 chains under the same criteria: a fixed block of `INFERNIX_QWEN4_TREE_DRAFTS` drafts (default 7, two paths of 8,
with the experts in VRAM; 3 with offloaded experts) and `--draft-tokens auto` (up to three paths), each verifying every
eligible tree (`testing::set_neural_tree_policy`) and taking side branches; the cost policy; two requests at once in a
four-lane Engine; trees enabled but never chosen must give the chain arm's streams token for token; and a seeded
sampled tree arm (temperature 0.8) must verify trees and accept side branches, its mean regret reported beside a
sampled chain arm's. An offloaded artifact (Flash-Next) verifies at most 8 columns in a tree round and the Engine
refuses a fixed block past 3 beside `--draft-tree-nodes` there, so the test takes 3 drafts (two paths of 4) on it;
`INFERNIX_QWEN4_TREE_NEURAL_ONLY=1` runs the DFlash2 tree sections alone. `INFERNIX_QWEN4_TREE_COSTS=1` (resident
experts, a quiet GPU) times a 7-draft DFlash2 chain arm against arms verifying every eligible tree with their shapes'
CUDA Graphs and launched eagerly (`testing::set_tree_capture`, without the path-row check), two repetitions in rotating
order, and reports decode time per round and tokens per second; the captured and eager tree arms must give the same
tokens.

`infernix_qwen4_thinking_budget_real_test` (`INFERNIX_QWEN4_ARTIFACT`; `INFERNIX_QWEN4_DFLASH2=bundled` for its
DFlash2 arms) runs greedy thinking turns under budgets of 1 to 39 tokens on the Qwen4-35B-A3B: plain decoding with
Qwen's early-close guidance, plain with a `--thinking-budget-message`, MTP and DFlash2 at one and several lanes, and
DFlash2 trees verifying every eligible tree. In every request the control (the guidance or the message, closed by
the template's tight `</think>`) must follow exactly `budget` model tokens of thinking, and no close may follow in
the answer. The one-lane drafted arms must give the message arm's tokens; the others report their first difference
from it. The tree arm's thinking-only requests ask for the least a budget allows (the budget, the control and one
model token), so their tree rounds must run inside the thinking itself.
