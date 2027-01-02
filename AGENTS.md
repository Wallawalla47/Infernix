# Infernix

Infernix is a C++/CUDA inference engine that runs agentic workloads on one NVIDIA RTX 5090 as fast as
possible without giving up the checkpoint's quality. It is developed on Windows first; Linux and WSL2 work too.
It began as a fork of [NInfer](https://github.com/Neroued/ninfer).

It is a local, single-owner project that trusts its own models, artifacts and workflow. Do not derive
requirements from another deployment or trust model. The [README](README.md) has the published models, options and
benchmarks; the [documentation map](docs/README.md) lists every guide and reference.

## What it does

- **One model, one GPU.** A resident model serves one to eight lanes, fixed at startup. Each round runs one compact
  decode batch, with prompt chunks in between. Waiting requests queue in bounded FIFO order with finite bypass.
  `/v1/decide` decisions are the only priority class. Under memory pressure a request can be paused and rebuilt by Replay.
- **One prefix cache**, addressed by content, in VRAM and RAM and optionally saved to a file.
- **Verified drafting.** MTP, DFlash, DFlash2, DSpark, DSpine, DSpine2 and n-gram copies propose tokens; the target
  model verifies each one.
- **Run-time adapters.** `--lora`, `--loop-adapter`, `--ablate` and `--dynamic-lora` read their own files beside the
  artifact. They are never converted or stored in one.
- **One artifact format.** The v3 container (`.infernix`, or NInfer's `.ninfer`) holds the config, weights,
  bindings and frontend resources. [Conversion](docs/weight-conversion.md) chooses the formats.

| Program | Role |
|---|---|
| `infernix-serve` | HTTP server: OpenAI Chat Completions and Responses, Anthropic Messages, `/v1/decide`, `/v1/score` |
| `infernix-launcher` | web UI and one endpoint for all models; it starts, stops and proxies `infernix-serve` and runs no inference |
| `infernix` | command-line generation |
| `infernix-perplexity`, `infernix-certify` | scoring, and measuring numerical quality against the exact model |

Model names and source folders differ. Each family has its own code in `src/models/<family>`:

| Family | Architecture | Models | Weights at run time |
|---|---|---|---|
| `qwen3_5` | `Qwen3_5ForCausalLM`, `Qwen3_5MoeForCausalLM` | Qwen3.8-27B, Qwen3.6-27B and 35B-A3B, Ornith-1.5-122B | VRAM; the 122B's experts in RAM |
| `qwen4` | `Qwen4ExpForCausalLM` | Qwen3.8-Flash-Next | experts in RAM or on the SSD |
| `qwen4` | `Qwen4MoeForCausalLM` | Qwen4-35B-A3B | VRAM for NVFP4; FP8 experts in RAM |
| `inkling2` | `Inkling2LoopForCausalLM` | Inkling 2 Mini | VRAM |
| `mistral5` | `MistralLarge5ForCausalLM` | Mistral 5 Nano 95B | experts in RAM or on the SSD |
| `muse_glimmer` | `MuseGlimmerForConditionalGeneration` | Muse Glimmer 1.5 30B | VRAM |

Experts outside VRAM run through a VRAM expert cache and a CPU expert team. New weights for one of these
architectures are data: they need a recipe, not new execution code or a checkpoint-specific registration.

## Output routes

Every numerical change belongs to one of three routes, defined in
[model quality §6](docs/maintainer/model-quality.md#6-numerical-acceptance-policy-and-fast-paths):

- **Default:** the fastest qualified kernels. A kernel whose result depends on other requests or on scheduling, or that
  only a model-level quality gate can approve, is a registered *fast path*, enabled only where it is measured faster.
- **`--reproducible`:** for one build, artifact, option set and GPU, a request always gives the same output,
  whatever else is running or cached. A new version may change the bits if the route stays deterministic and
  request-invariant and each changed Op still meets its criterion. Say so where the change lands.
- **`--lossless`:** every operation correctly rounded, checked against an exact oracle. Speed or precision work never
  changes its bits. Only a defect fix approved by the owner may, with a dated note in
  [the definition](docs/maintainer/lossless-route.md).

Another summation order or a fused kernel is ordinary engine rounding. Fewer bits for weights, activations, KV or the
output head, or dropping candidate tokens, is a precision change: explain its effect on output and get the
owner's approval for each path and model before it becomes a default.

## Source map

| Path | Owns | Reference |
|---|---|---|
| `include/infernix/` | in-tree Engine API (`engine.h`, `types.h`), model kinds, Op contracts (`ops/`) | the headers |
| `src/core/` | tensors, arenas, CUDA Graphs, physical KV, raw transfers | [paged KV](docs/maintainer/paged-kv-cache.md) |
| `src/artifact/` | container framing, binding, materialization, adapter file readers | [container](docs/maintainer/artifact-container.md), [formats](docs/maintainer/tensor-formats.md), [layouts](docs/maintainer/storage-layouts.md) |
| `src/ops/` | the computations and state transitions that models call, and their kernels | [Op development](docs/maintainer/op-development.md) |
| `src/models/<family>/` | config, loading, frontend, execution, and the Program (mutable state, workspace, graphs) | [engine architecture](docs/maintainer/engine-architecture.md), the family's design document |
| `src/runtime/engine/` | request lifecycle, scheduler, commit and publication; `model_families.*` lists the families | [scheduling](docs/maintainer/resource-scheduling-and-context-cache.md) |
| `src/runtime/` (rest) | contracts, prefix cache, expert offload, shared speculation | [prefix cache](docs/maintainer/hybrid-prefix-cache-spec.md), [tree verification](docs/maintainer/tree-verification.md) |
| `src/serve/`, `src/product/`, `src/media/`, `src/text/` | protocols, input acquisition, logging, media decoding, tokenizers | [serving](docs/serving.md), [logging](docs/maintainer/logging.md) |
| `src/launcher/`, `apps/launcher/web/` | the launcher and its React UI | [launcher](docs/launcher.md), [web UI](apps/launcher/web/README.md) |
| `apps/` | the programs' entry points | [CLI](docs/cli.md), each program's `--help` |
| `tools/` | conversion, artifact inspection, measurement, kernel checks | [tools](tools/README.md) |
| `tests/`, `bench/`, `eval/` | tests, speed benchmarks, capability evaluation | [tests](tests/README.md), [bench](bench/README.md), [eval](eval/README.md) |
| `model-cards/`, `packaging/` | Hugging Face card sources, Windows release packaging | [README build section](README.md#build-from-source) |

For a new model or a new member of a family, start with the
[bring-up playbook](docs/maintainer/model-bring-up-playbook.md). Long design documents are partly working logs: where
they differ from a user guide, `--help` or the code, the latter are current. Before proposing an optimisation, search
the design documents, the [fast-path registry](docs/maintainer/model-quality.md#67-fast-path-registry) and
`RESEARCH_NOTES.md` for an earlier attempt.

## Design rules

- CLI, server and benchmarks reach a model only through the public `infernix::Engine`. There is no Python inference
  route and no installed SDK. The launcher links neither the Engine nor CUDA.
- An Op is a closed computation with a contract in `include/infernix/ops/`. It knows nothing about model names, artifact
  names or request policy, and allocates no hidden device memory.
- The Program owns mutable state and decides what is physically possible; the Scheduler decides order; the Engine
  commits before it publishes. Programs share no mutable state or device allocation.
- The converter chooses formats, packing and activation permissions. Loading validates and binds what is stored;
  native Parameters supply the operands for planning and execution, and native code enforces what it supports. Do not
  add a whole-artifact capability registry.
- Prefer explicit code for supported architectures. Without a product requirement, add no generic model graph, family base
  class, plugin discovery, string-driven execution, runtime weight repacking or placeholder for a future target.
- New mathematical architectures, platforms, priority classes or large-scale batching are product changes: they need
  the owner's explicit request.
- Project-owned APIs, options, formats, tools and reports keep no backward compatibility. Remove the old path, its
  aliases and its tests in the same change. The OpenAI and Anthropic protocols are external contracts: change them
  together with their schema tests and [serving.md](docs/serving.md). Published artifacts must keep loading unchanged.

Facts that are easy to miss:

- Every source file is listed in its component's `CMakeLists.txt` or `sources.cmake`; nothing is globbed.
- `tools/source_rules/check_source_rules.py` enforces which area may include which, and that every `INFERNIX_TMP_*`
  switch is registered in `src/core/temporary_switches.cpp`.
- CUDA code builds without relocatable device code, except one small archive. Turning it on slows hot kernels
  ([why](docs/maintainer/build-system.md#cuda-compilation-boundaries)).
- Most C++ and CUDA files differ from what `.clang-format` would write. Format only the lines you change.
- A new server option also needs a launcher control and its `--help` text; tests check the launcher's coverage.
- After a web UI change, run `npm run build` in `apps/launcher/web`: the C++ build embeds the packed bundle.

## Build and test

The toolchain is CUDA 13.4, C++20 and Python 3.11; the target is `sm_120a`. Call Python as `python3.11`, because
plain `python` may be another version. Where Windows has no `python3.11` command, use `py -3.11`.

Windows, from the repository root in PowerShell or cmd (Git Bash needs `./`; output in `build-windows\`):

```powershell
.\build_native.bat configure
.\build_native.bat build
.\build_native_target.bat infernix-serve infernix_ops_sampling_test
ctest --test-dir build-windows -C Release -R infernix_sampling_test --output-on-failure
ctest --test-dir build-windows -C Release -LE real -j 8 --output-on-failure
```

Linux (output in `build/`; the `dev` preset adds tests and benchmarks):

```bash
cmake --preset dev
cmake --build build -j
ctest --preset dev -LE real
```

- A full build takes 10 minutes or more, so build the targets you changed first. Lower `-j` only under real memory pressure.
- `-L cpu` selects tests that need no GPU. `-L real -LE real_case` runs the real-model tests, which take long and skip
  without the environment variables that name their artifacts. CTest counts a skip as a pass, so check what ran.
- The Python suites run with `python -m pytest tests/<path>` in a Python 3.11 environment that has their dependencies.
- CTest and the campaign runners reserve the GPU themselves. Wrap anything else that uses it, once, around the whole
  batch: `python3.11 -m tools.gpu_session -- <command>` ([GPU sessions](tests/README.md#gpu-sessions)).
- Name model artifacts by explicit path, never by glob or newest file. Converted artifacts go in `out/`, measurements in
  `profiles/`, scratch work and worktrees in `.local/`; all three are ignored by Git.

## Working on a task

- Settle what is asked and what would show it is done. Analysis, diagnosis and review requests end with findings; change
  code only when asked to.
- Choose the design that is correct, fast and clearly owned, even when the diff is larger. Carry it through every affected
  implementation, caller, test, tool and document. Leave unrelated cleanup alone.
- The working tree may hold changes you did not make. Leave them in place, and use a worktree for larger work.
- Downloading checkpoints, regenerating artifacts and installing dependencies need a reason in the task. Never delete a
  converted artifact or an n-gram volume unless asked.
- Keep one current document per subject, and update it with the code. Remove temporary plans when the work is done.
- Commit only when asked. Use a Conventional Commit subject that says what changed, also for merges:
  `fix(muse): plan vision FC1 workspace for padded rows`.

## Verification

Choose checks that could fail because of this change, and stop when they settle the question.

| Change | Evidence |
|---|---|
| Documentation | links and references resolve, `git diff --check` |
| C++ runtime or API | affected targets build, their behavioural tests pass |
| Python tools | Python 3.11 `py_compile`, affected tests |
| Artifact format, binding or conversion | contract tests; a real artifact where meaning depends on it |
| CUDA mathematics | an independent oracle at real shapes and at every route boundary |
| CUDA kernels | also `infernix_cuda_stack_check`, `infernix_cuda_register_check`, `infernix_pdl_wait_check` |
| Memory or lifetime | the affected execution; `tools/op_memcheck.py` for a concrete question |
| Performance | a measurement at the scope of the claim |
| Serving | schema tests and observed request and stream behaviour |

- Compare a floating-point Op with a naive FP32/FP64 oracle over independently decoded inputs, and an exact transform with an
  exact oracle. Another kernel or plausible model output is not an oracle. [Op development](docs/maintainer/op-development.md)
  has the full rules.
- After a change to shared Engine, Program or frontend behaviour, run the conformance suite, which holds every family
  to the same scenarios: `infernix_frontend_contract_test` (CPU) and the `infernix_conformance_*real_test` entries.
- A regression test should fail on the old code. Test behaviour that users or callers can observe, not file layout or private
  structure.
- A kernel benchmark proves a kernel result. An end-to-end speed claim needs an end-to-end measurement, with the GPU to itself.

## Reporting and completion

Before judging results, fix the requirements and, for a comparison, the baseline, workload, metric and pass mark. If they
must change later, say so and keep the earlier findings.

- Cover everything that was asked: what is done, what is not, and what was not checked. Never call something unchanged
  if it was not measured.
- Put bad news in the reply itself: regressions, costs, failures fixed on the way, rejected approaches and open problems. An
  attached report does not replace this.
- For a comparison, give the baseline, workload, conditions, spread and worst case. Say whether it is a new capability, the
  replacement of a slow fallback, or a gain on an optimised path. Do not let the best case or an average stand for the whole.
- Hold gains and regressions to the same standard. Do not call a slowdown noise without evidence.
- When the work meets its completion conditions, stop and report. Name remaining doubts without turning them into new work.
