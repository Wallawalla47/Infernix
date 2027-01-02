# Build system

Infernix builds from its source tree with CMake 3.28+ and C++/CUDA 20.
The supported architecture is `sm_120a`, built as machine code only (`CMAKE_CUDA_ARCHITECTURES=120a-real`, the root
`CMakeLists.txt`'s default and only accepted value): a plain `120a` also embeds `compute_120a` PTX, which the driver
never loads, since an architecture-specific PTX compiles only for compute capability 12.0 and the build holds that
machine code. That PTX was most of the device images (2026-12-11: 1,564 MiB of it, uncompressed, in the Ops objects'
relocatable copies). CUDA 13.4 is the validated development toolkit.
Product commands and prerequisites are in the
[README](../../README.md#build-from-source); test and measurement workflows live in
[tests](../../tests/README.md) and [benchmarks](../../bench/README.md).

## Configuration

The root `CMakeLists.txt` owns language/toolchain constraints, build options and top-level
composition. Architecture selection and validation happen before `project()` detects CUDA; the
toolkit-version check follows it.
The default configuration is Release. Under Ninja host links and archives share the `infernix_link` pool, `INFERNIX_LINK_JOBS` deep (default: one
per 8 GiB of RAM, 1 to 8; an executable linking the Ops archive peaked at 2.3 GiB). Compilation
uses the build command's parallelism.

| Cache option | Default | Scope |
|---|---|---|
| `INFERNIX_BUILD_APPS` | ON | CLI, HTTP server, launcher, perplexity evaluator and `infernix-certify` |
| `BUILD_TESTING` | OFF | C++ tests and registered Python interoperability tests |
| `INFERNIX_BUILD_BENCHMARKS` | OFF | Op, model, Engine and context-cost benchmarks |
| `PDFIUM_ROOT` | `$ENV{PDFIUM_ROOT}` | The unpacked PDFium tree for PDF documents; empty builds without it |
| `INFERNIX_LINK_JOBS` | RAM / 8 GiB, 1 to 8 | Ninja only: concurrent host links and archives (`infernix_link` pool) |

Apps or tests enable the internal product support components: media acquisition, prompt input,
logging and serving. This is one derived condition, not a separate user option. FFmpeg and
libjpeg belong to model media decoding and remain required when apps are disabled. Curl and spdlog are needed
only for product support. A Python 3 interpreter is found when tests are configured. The larger Python
pytest suites and conversion/evaluation scripts run separately from CMake and CTest.

CUDA 13.4 and Python 3.11 describe the maintained environment. CUDA 13.4 is also a configuration
gate: an older CUDA compiler stops the configuration. CUDA 13.2 miscompiles `sm_120a` code (the
`--a8-activations` row kernel `rows_mma_kernel<GGML_IQ4_NL, BF16, 1>` stops with an illegal
instruction, #48; another engine measured silently wrong output, Strata #4879), the toolkits
before 13.4 are untested, and a miscompiled build need not announce itself. The startup log prints
the nvcc version beside the build id (`build <id> (CUDA 13.4.x)`). The build id is `INFERNIX_BUILD_ID` when that
environment variable is set and non-empty (the `Dockerfile` takes it as a build argument), otherwise `git describe`
when the source directory is itself the top of a Git worktree (a tree extracted below another repository is not
attributed to it), otherwise `unknown`; in a Git worktree either id gets `-dirty` when product sources differ from HEAD. `unknown`
is refused by `packaging/windows/package_release.ps1`.
Both `build_native.bat` and `build_native_target.bat` check the cached generator and PDFium selection.
Move a tree configured with another generator aside before building with Ninja Multi-Config.
A change of PDFium root triggers reconfiguration. Later toolkits pass the gate but
are not validated: CUDA 13.5's release notes name no `sm_120` code-generation change. Moving to a new toolkit first checks the
kernels' SASS against the 13.4 build (`sass_identity.py`), then the changed kernels against their
oracles and the `--lossless` reference store bit for bit.
CMake also discovers FFmpeg without imposing library version floors. Actual language/API support
is exercised by compilation and tests. The libcurl 7.85 minimum has a concrete API basis:
media acquisition uses `CURLOPT_PROTOCOLS_STR` and `CURLOPT_REDIR_PROTOCOLS_STR`, introduced in
[that release](https://curl.se/libcurl/c/CURLOPT_PROTOCOLS_STR.html).

The checked-in `CMakePresets.json` provides:

- `release`: Release product binaries, tests and benchmarks disabled;
- `dev`: Release products, tests and benchmarks enabled;
- matching build presets and a `dev` test preset with failure output enabled.

Both configure presets use `build/`. Switching between them explicitly resets all three build
options; it does not create independent build trees. Build with `cmake --build build -j`.
For a separate configuration, override the binary directory with `-B build-<name>` and use that
directory in subsequent build/test commands.

Keep machine paths in the ignored `CMakeUserPresets.json`. For example, replacing the interpreter
placeholder with the interpreter from the selected environment:

```json
{
  "version": 6,
  "configurePresets": [
    {
      "name": "local",
      "inherits": "dev",
      "cacheVariables": {
        "Python3_EXECUTABLE": "/path/to/python3"
      }
    }
  ]
}
```

Configure that environment with `cmake --preset local`. Compiler paths may also be supplied here;
changing compilers requires a fresh build directory. There is no tools option, installed SDK,
package export or configure-time dependency download.

PDFium is the one prebuilt dependency fetched before configuring: `tools/deps/fetch_pdfium.py`
downloads bblanchon/pdfium-binaries at the release it pins (the build without V8 and XFA), checks the
archive against its pinned SHA-256, unpacks and checks it beside `build-deps/pdfium/<release>/<platform>` and
renames it there (an interrupted run installs nothing), where `build_native.bat` finds it; the Linux build and the `Dockerfile` pass the tree as `PDFIUM_ROOT`. Without
it the build succeeds, `infernix_citations_test` skips its PDF cases and the server refuses PDF documents
(`documents_not_supported`); Windows release packaging requires it. The configure prints which PDFium it
found. A `PDFIUM_ROOT` naming another tree drops the cached PDFium paths and finds them again, so a new
pinned release needs the fetch and one configure (`build_native.bat build` configures only a new tree).
The pin lives in `fetch_pdfium.py`, the `Dockerfile`, `build_native.bat`'s default path and the README's
build steps (the Linux `PDFIUM_ROOT` path, the configure line's version), which change together.

## Targets and dependencies

`cmake/Dependencies.cmake` discovers system CUDA, Threads, FFmpeg, libjpeg, conditional curl and optional PDFium, and
exposes the repository-pinned JSON/HTTP headers and conditional spdlog library. External include
requirements follow their consuming targets. `cmake/InfernixTargets.cmake` provides private
project includes, the two CUDA archive policies, the Windows runtime DLL staging and the launcher's embedded
assets. The apps' DLLs (FFmpeg, libjpeg, curl, PDFium) are staged beside them on every build of an app, so a
staged DLL that went missing or changed upstream is copied again without a relink; the launcher's web UI bundle
is optional, and adding or removing it after configure re-runs CMake on the next build, which embeds it or builds
the launcher without a UI.

`src/CMakeLists.txt` explicitly enters the component directories. Each component's
`CMakeLists.txt` owns its targets, dependency visibility and compile properties:

| Component | Targets |
|---|---|
| `core/` | `infernix_core` |
| `artifact/` | `infernix_artifact` |
| `text/` | `infernix_text`, including bundled utf8proc C source |
| `media/` | `infernix_media_decode`, `infernix_media_pdf` |
| `ops/` | `infernix_ops`, `infernix_ops_relocatable` |
| `models/` | `infernix_model_loading`, `infernix_model_runtime` |
| `runtime/` | `infernix_runtime_support`, `infernix_engine` and its `infernix::engine` alias |
| `product/` | media acquisition, prompt input and logging libraries |
| `serve/` | `infernix_serve` |

Component declaration order is not the execution dependency graph: CMake resolves named target
links during generation. Model runtime can refer to the runtime support target declared later;
support links core, while Engine links model runtime. The ownership and dependency contracts are
defined by [Engine architecture](engine-architecture.md) and [Op development](op-development.md).

## Explicit source ownership

Small components list their sources directly. Larger components include local `sources.cmake`
manifests which use `target_sources(<owner> PRIVATE ...)`. Included manifests anchor file paths
with `CMAKE_CURRENT_LIST_DIR`; `include()` does not change `CMAKE_CURRENT_SOURCE_DIR`.

- Every implementation under `src/` has one target owner and one explicit registration.
- Ops register simple horizontal implementations in `basic_sources.cmake` and larger semantic
  families in their own manifests. A family also registers its files under `wrapper/`.
- Linear includes one manifest for each of BF16, FP8, NVFP4, Q4, Q5, Q6 and Q8. Each manifest lists
  all its shape filenames and their actual `.cpp`/`.cu` extensions.
- Models separate loading, frontend, execution and Program source lists while retaining the
  distinct immutable-loading and mutable-runtime targets. Checkpoints/recipes do not define
  additional compile owners.
- New files require an explicit manifest edit. New families require an explicit parent include.
  There is no recursive glob, directory discovery or generated shape/dispatch registry.

Adding a source manifest does not require another library. Add a target only for a meaningful
dependency, reuse or compilation boundary. Shape semantics, supported domains and finite
dispatch remain in C++; CMake only selects translation units.

## CUDA compilation boundaries

`infernix_core` and `infernix_ops` are built without separable compilation (relocatable device code, RDC;
`infernix_cuda_archive` in `cmake/InfernixTargets.cmake`), since 2026-12-11. Each translation unit's kernels are a
complete image of their own: no device link runs, and the objects carry no relocatable copy of their code. A
`__device__` or `__constant__` variable or a non-inline `__device__` function is visible only in its own unit; a
table several units read is defined `static` in its header (K4V2's value codebook, `vq2_codec.cuh`), and one a host
setter writes is set by a setter in each unit that reads it (the lossless noise seed, `noise.cuh`).

Do not bring RDC back:
- ptxas discards `setmaxnreg` register transfer under RDC. The warp-specialized NVFP4 rings and causal attention,
  the f16-accumulate split-register launches and the q8-dual-int8 GEMM depend on it, and their sources assert
  `!__CUDACC_RDC__` (under RDC the q8-dual-int8 consumers spilled: Dense8 pp4096 22.8K -> 13.7K tok/s).
- Until 2026-12-11 the archives used RDC, with these kernels in a separate non-RDC archive. The relocatable copies
  were 257 MiB of the 393 MiB `infernix-serve.exe`, and the device link of the Ops archive took 87 s and 4.4 GiB
  (over 46 GB under CUDA 13.5 with `-lineinfo`, nmorgowicz/Infernix `01a687ae`).

One small archive is the exception: `infernix_ops_relocatable` (`infernix_cuda_relocatable_archive`) compiles the
units whose families list them under it with separable compilation and its own device link, because whole-program
ptxas compiles their kernels measurably worse from the same PTX (RTX 5090, 2026-12-13): the GDN chunked recurrence
(IMAD for its address arithmetic, 1-6 % slower), Inkling 2's prompt attention (an accumulator spilled in the main
loop, 4.6-7 %), the HcMix Q8 prefill GEMM (5.8 %) and QSA's shared-key prompt kernel (2-10 %). Relocatable ptxas gives
them main's allocation back; the archive adds 7.4 MiB to `infernix-serve.exe` and links in seconds. Its units call
back into `infernix_ops`, so it names `infernix_ops` as an interface link: GNU ld reads archives in order and needs
`infernix_ops` again after it. None of its units may use `setmaxnreg`. A unit joins it only on a measured kernel loss that no source change (a launch bound, below)
recovers.

Whole-program ptxas also allocates fewer registers than relocatable ptxas when a kernel declares no minimum blocks an
SM; the offloaded MoE pass kernels, the split-K attention merges, the 27B GDN norm-gating, Inkling's gate exit and
the wide expert quantize declare theirs in `__launch_bounds__` (one block, or two for the GGML gate/up types that fit
two in 128 registers) and so keep the allocation relocatable compilation gave them.

The f16-accumulate split-register launches are still declared `extern template` in `f16acc_mma.cuh` and defined
once in `f16acc_split_registers.cu`, so the routes' units do not each compile them. Both CUDA archive targets
take `-lineinfo` only with `-DINFERNIX_CUDA_LINEINFO=ON` (off by default since 2026-11-15): the line tables and the
PTX text they embed were 1.5 GiB of the 2.1 GiB Ops kernel image, which the driver reads into RAM (4,596 MiB against
1,467 MiB without them, and 2.8 s of CUDA initialization against 0.85 s); the kernels' machine code is identical.
Configure a profiling tree with the option on when Nsight Compute should attribute time to source lines.

Source-list maintenance must preserve language, architecture and numerical compiler options. Splitting a manifest does not reduce kernel instantiation work
or justify combining shape translation units or enabling unity builds.

A clean build is bounded by its slowest translation units, so a unit that instantiates a large finite
set may be split into units that instantiate disjoint parts of it, each part in exactly one unit:
the causal-attention families' grouped routes compile a head geometry per unit
(`grouped_<geometry>.cu`), K4V2's prompt route a head geometry per unit, and FP8 A8
LinearAdd a K and row-word type per unit. The offloaded MoE layer's pass kernels compile in three units
(`offloaded_sparse_moe/cuda/passes.h`): `moe_layer.cu` keeps routing, dispatch, staging, the CPU and fetch
channels, the lossless passes and the combine, `nvfp4_pass.cu` the NVFP4 narrow kernels and `tile_pass.cu` the
GGUF, 8-bit NVFP4 and block-FP8 ones, each family in its own namespace over the shared `pass_common.cuh`. The kernels are the same; a kernel whose type is
file-local carries its new unit's file name, so its `tools/cuda_stack` list entries move with it.

## Consumers and verification

`apps/CMakeLists.txt` explicitly defines the five product executables (`infernix`,
`infernix-serve`, `infernix-launcher`, `infernix-perplexity`, `infernix-certify`). Tests and benchmarks
include their domain registrations without creating new CMake subdirectories, preserving
`build/tests/`, `build/bench/` and CTest working directories. The helpers are local to those
consumers. Tests explicitly name their linked libraries; public-header and pure-host checks keep
their isolated include/link requirements.

Linear, LinearAdd and LinearSwiGLU reuse compiled test support libraries. Oracle options apply
to those libraries themselves as well as the test executables. Test variants, skip return codes,
interop commands and special linker options belong with the affected registrations.

For build-organization changes, compare configured target/source ownership, compile flags
and CTest commands/properties; check the relevant option combinations, build the
affected targets and run their behavioral tests. A shape-source edit should rebuild its own
translation unit plus necessary downstream links. Build-time or inference-speed claims require
measurements at that scope.
