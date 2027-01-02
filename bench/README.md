# Benchmarks

`infernix_bench` measures the complete public `infernix::Engine` route against a `.infernix` or `.ninfer` artifact.
The `bench/ops/` `infernix_<op>_bench` executables measure central public Op contracts while leaving
implementation selection behind those contracts. Model benchmarks measure Program/model
composition. Correctness lives in the affected test suites; development rules are in
[`../docs/maintainer/op-development.md`](../docs/maintainer/op-development.md).

The [Serve TTFT campaign](../tools/bench/ttft/README.md) measures public-HTTP latency, streaming gaps,
prefix reuse and preemption. Its frozen request corpus is documented under
[`fixtures/ttft/`](fixtures/ttft/README.md). That client does not call the benchmark executables or
Engine directly.

The closed-loop agentic A/B suite under [`agentic_ab/`](agentic_ab/README.md) (NInfer + Windows
port vs Infernix, black-box OpenAI API) replays interleaved agent sessions, subagent fan-outs,
compaction, retries and aborts shaped from the production request logs, and reports cache hits,
TTFT, cold prefill and output rates. It and the decode-saturation suite of
`tools/bench/run_serve_concurrency.py` produce the numbers in the
[README](../README.md#benchmarks). The older serve A/B rig
under [`ab/`](ab/README.md) predates the `e31bc99b` merge.

The A/B runners, native matrix and serving campaigns share the [test session reservation](../tests/README.md#gpu-sessions).
Wrap a custom benchmark or an independent series of CLI launches in `python -m tools.gpu_session -- COMMAND ...`.
Checking for an idle GPU between launches alone can let two models size themselves against the same free memory.

When a Python benchmark starts its own `infernix-serve`, use
[`serve_process.start` and `serve_process.stop`](../tools/serve_process.py) in a `try/finally`.
On Windows the server gets its own process group and receives Ctrl+Break so it can finish
CUDA cleanup and any configured shutdown saves. A forced stop immediately after a reply can
log NVIDIA event 153 even when the request succeeded. The helper warns if it has to force
an exit because signalling failed or the shutdown deadline expired.

[`engine_quality/`](engine_quality/) holds the output-quality comparison's configurations, the other
engines' logits patches and the vLLM checkpoint script; [Quality](../docs/quality.md) describes the
method and how to repeat it.

## Served A/B of two builds or option sets

[`serve_ab.py`](serve_ab.py) compares two `infernix-serve` builds, or two option sets, on a fixed
served workload. Use it to tell a change of 1 to 3 percent from noise. It runs on Windows.

```bat
python3.11 bench\serve_ab.py --arms arms.json --workload requests.json --starts 8 ^
  --expect-difference engine.max_concurrency --lock E:\locks\gpu.lock --out profiles\bench\serve_ab\run1
```

`arms.json` names the base A and the change B. C is a second run of A, the control.

```json
{"A": {"exe": "D:\\base\\infernix-serve.exe",
       "args": ["D:\\models\\m.infernix", "--max-concurrency", "4"]},
 "B": {"exe": "D:\\new\\infernix-serve.exe", "args": ["D:\\models\\m.infernix", "--max-concurrency", "8"],
       "env": {"NAME": "value"}}}
```

`requests.json` holds OpenAI chat bodies. Consecutive requests with one `group` are sent at once.
Each entry of `loops` is a closed loop: each client asks again when it is answered. A request with a
temperature other than 0 needs a `seed`. `warmup` (optional) replaces the first, unmeasured request.

```json
{"requests": [{"label": "a", "body": {"messages": [{"role": "user", "content": "Hi"}], "temperature": 0}}],
 "loops": [{"clients": 4, "requests": [{"label": "b", "body": {"messages": [], "temperature": 0.7, "seed": 1}}]}]}
```

- Every start is a fresh server. Blocks run A B C, then C B A, and so on.
- All numbers except the request rate come from the server's request log. Decode milliseconds a
  round is the engine's cost. Tokens a round, `completion_tokens / rounds`, follows the text.
  Output tokens a second is all output tokens over the client's wall time for the workload.
- Requests are paired by label within a block. The 95 % intervals resample blocks, not requests.
- A sampled request gets another seed in each block, the same for A, B and C: a build that rounds otherwise
  writes other texts, and which text accepts more drafts is luck. A greedy request writes one text for good, so
  with any in the workload output tokens a second gets no verdict once B's texts differ from A's. Use sampled
  requests, and enough of them. The report counts the replies that have A's text.
- A metric is `not resolved` with fewer than 5 complete blocks, when C differs from A, when C's
  spread is wider than the effect, or when B's interval includes zero. Start with 8 blocks or more.
- The run is refused if the requests, prompt token counts, GPU or memory clock under load differ,
  or if the logged options differ other than in the `--expect-difference` fields. Those are
  `server_start` fields, and A and B must differ in each. The capacity that `--kv-capacity auto`
  picks can differ from start to start. It is not compared; the report lists it for each start.
- Expert state is reset before each start as in the agentic runner (`AB_EXPERT_STATE_RESET`), so
  the tool restores or removes the initial expert ranks and both CPU rate files before launching each arm.
- A start is disturbed when other processes use more than `--max-other-cpu` percent of the CPU for
  two samples in a row. It is kept in the report and repeated at most `--retries` times.
- `--lock FILE` (repeatable) adds a lock for the run. `--yield-seconds` releases the runner's locks,
  including the GPU reservation, between blocks. A surrounding session keeps its own reservation.
- `DIR/<block>-<arm>/` holds each start's logs. `runs.jsonl`, `summary.json` and `report.md` list
  every start. The same command resumes a stopped run at the next missing start.

## Benchmark inputs

Synthetic numerical inputs use reproducible pseudorandom values with distinct operand seeds,
finite values, and format-correct codes/scales. Floating ranges reflect the operand's role;
control inputs (masks, positions, routing patterns), padding, and output/workspace initialization
retain their defined semantics. Model benchmarks use actual artifact weights and text fixtures.
The shared generators live in `common/fixture_data.cuh` and `ops/quantized_weight.cuh`.

Initialization and restoration are outside timed regions. In-place Ops restore their initial
operands before each sample, warmup, and profile call; their timed graphs contain one Op rather
than repeatedly transforming the same data. Cold measurements restore first, then evict L2 by
reading a preinitialized nonrepeating buffer; eviction must not leave a large dirty writeback
workload. These changes establish a new input/timing baseline: older constant or periodic
fixtures and repeated in-place chains are not directly comparable. Compare implementations using
the same fixture, seed, cache policy, and timing mode.

Op benchmarks launch on non-blocking streams, which order neither after nor before the legacy
stream, while a legacy-stream `cudaMemcpy` from pageable memory may return before its data lands
(and `cudaMemset` or a device-to-device copy before it runs). Fixture transfers therefore go through
`ops/infernix_bench_common.h`'s `upload`, `read_back`, `fill_bytes` and `copy_device`, which wait for
the device on both sides; `SavedBuffer` snapshots the same way. (Until 2026-11-02 the benchmarks
called `cudaMemcpy` directly: `infernix_offloaded_moe_wide_bench`'s routing then read its logits
before they landed and gave different outputs from run to run at every width after a process's first.)

## Build

`CMakeLists.txt` includes explicit registrations from `ops/`, `inference/`, `decode_quality/`,
`context_cost/`, `models/qwen3_5/` and `text/`. All executables remain under `build/bench/`; the Op registration helper
lives in `cmake/InfernixBenchmarks.cmake`.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DINFERNIX_BUILD_BENCHMARKS=ON
cmake --build build -j --target infernix_bench
```

The `dev` configure preset also enables all benchmarks, alongside products and tests; see
[Build system](../docs/maintainer/build-system.md) for presets and dependencies. Tests use a
Python interpreter; a benchmark-only configuration does not require one.

## Product benchmark

The benchmark slices exact token counts from `bench/fixtures/bench_corpus.ids`, calls
`Engine::prepare_tokens()`, then calls `Engine::generate()` once for each repetition. It does not
have a private prefill/decode loop and does not call model implementation interfaces.

The corpus is Qwen3.6-27B token ids (`tools/bench/make_bench_corpus.py`; every Qwen3.5/3.6/3.8 and Qwen4 tokenizer
gives the same ids). Its manifest carries a probe, a text and the ids that tokenizer gave it, which the bench
encodes with the loaded artifact's tokenizer: `corpus_tokenizer` in the JSON and the header line is `matched` when
the ids agree, `mismatched` when they do not (Inkling 2: the prompts are then synthetic token sequences, which fix
a throughput shape but not what a drafter, an acceptance rate or expert locality would see on text; the bench warns),
`unverified` for a corpus without a probe and `prompt_ids` for `--prompt-ids`. `head_screens` records the 2-bit
head screens asked for (`--no-head-screens`) and `draft_head_screen` whether a drafter's screen was bound
(`LoadSummary::draft_head_screen`), so a full draft head and a screened one no longer both read as `full`.

The matrix contains three independently measured test kinds:

- `pp{P}` prepares `P` tokens and requests one output token. This is the smallest request that runs
  the model; `prefill t/s` is `P / GenerationTimings.prefill_seconds`.
- `tg{G}` prepares a one-token seed outside the reported phase and requests `G+1` output tokens.
  The begin-round token belongs to prefill, leaving exactly `G` tokens in the reported decode
  phase.
- `pp{P}+tg{G}` uses the same `G+1` convention after a `P`-token prefill and reports both phase
  rates from the same generation call.

Unconstrained requests use raw output and disable model-default stops, keeping the requested
token count exact. All requests disable prefix reuse. When CUDA Graph is enabled and the matrix
contains decode work, a public generation batch with the selected grammar/concurrency settings
primes the decode graphs before warmups and measured repetitions.

## CLI

```text
infernix_bench --weights <artifact.infernix> [--weight-set dense8|mixed8|exact]
          [--corpus <ids-path>] [--prompt-ids <ids-path>]
          [--temperature <f> [--top-p <f>] [--top-k <n>] [--min-p <f>]] [--seed <n>] [--stop-at-eos]
          [--route-trace <path>]
          [-p, --n-prompt <list>]
          [-n, --n-gen <list>]
          [-pg, --prompt-gen <P,G;P,G...>]
          [-r, --repetitions <n>] [--warmup <n>]
          [--concurrency <1..8>] [--rows distinct|same]
          [--grammar-file <path> | --json-schema-file <path> | --json-object | --regex <pattern> | --choice <text> ...]
          [--mixed-constraints]
          [--max-ctx <tokens>] [--prefill-chunk <tokens>]
          [--kv-dtype <bf16|bf16p|int8|fp8|nvfp4|k8v4|k4v2>] [--kv-window-dtype <auto|bf16|bf16p|int8>]
          [--use-original-int8-prefill-kernel]
          [--use-original-nvfp4-prefill-kernel] [--prefill-split-workspace-mib <n>]
          [--reproducible] [--fast-path <name>]... [--no-fast-path <name>]...
          [--spec <auto|off|mtp|dflash|dflash2|dspark|dspine> --draft-tokens <n|auto>] [--lm-head-draft]
          [--device <id>] [--no-cuda-graph] [--profile-measured]
          [-o, --output <table|json|csv>] [--output-file <path>]
```

With no `-p`, `-n`, or `-pg`, the matrix is `pp512` and `tg128`.

For Mistral 5 Nano, pass the artifact path to `--weights` and select the
[load-time weight set](../docs/cli.md#mistral-5-nano-text-generation)
with `--weight-set`. Omitting it selects served. Explicit `default`
requests the experimental Q8 set. The benchmark reports the resolved set in the table,
CSV and JSON (`config.weight_set`, schema 33). Keep it fixed for timing
comparisons. Measure user-facing TTFT with the HTTP campaign linked above.

For each JSON repetition, `timings.prompt_wall_seconds` starts at the
successful binding attempt and ends with the first accepted output.
`timings.generation_wall_seconds` spans the first through last output
commit. Divide the number of output tokens after the first by that
interval for the wall-clock decode rate. The phase timers report
execution work separately. For Basalt's Nano fixtures, see
`python3.11 -m tools.bench.mistral5_basalt --help`. Its first-token
measurement also includes the local pipe and request parsing.

For a paired Nano drafting check, run from the repository root with a
fresh output directory and the full default artifact with MTP.

```bash
python3.11 -m tools.bench.mistral5_drafting --serve build/apps/infernix-serve --artifact PATH.infernix --out profiles/bench/nano-drafting
```

Each depth (off, 1, 2, 3) starts a local server on port 18080 with one
lane, greedy decoding, INT8 KV, a 512-token chunk and prefix reuse off.
Eight requests use excerpts from the four decode corpus domains, then
repeat in the same order. Only the first request starts with an empty
expert cache. The check compares generated token IDs and stop reasons
to plain decoding. Inspect the per-request JSON and logs as well as the
summary. Decode rate divides total token intervals by total generation
time. Prompt times include the first token. This measures drafting on a
small chat sample and does not qualify model quality.

The drafting check also follows the Engine when `--weights` is
omitted. Pass `--weights mixed8` to keep the recurrent layers in 16 bits
or `--weights exact` for the stored matrices. Use `--seeded` to
start each depth with a fresh calibrated expert cache and `--sample`
to use the model sampling preset with seed 9017. `--spec-min-p P`
applies the same confidence threshold to all nonzero depths.
Use `--compare-heads` with a Nano artifact containing a Q4 proposal
head to pair full and indexed drafting. Both arms start with a fresh
calibrated expert cache. This comparison requires matching generated
IDs and stop reasons. Proposal and acceptance counts can differ.
Use `--compare-screens` on a `--proposal --screen-heads` artifact
to compare the same indexed Q4 proposals with and without the
2-bit candidate screen. Omit `--spec-min-p` for that experiment.

Use `--sampled-abba 1 --weights mixed8` on that same artifact to time the
sampled MTP candidate at one draft. Replace 1 with another depth up to 7.
This mode starts four fresh, calibrated servers with the indexed screen.
Both arms sample targets at seed 9017. In order, they use greedy proposals,
sampled proposals twice, then greedy proposals. Output IDs and stop reasons
can change. Inspect `sampled.json` for those counts, each pair and the
pooled rates, mean TTFT and wall time. Decode cost ratios compare milliseconds
per token interval. Wall time can fall simply because a response got shorter.
Use the separate IQS distribution check before enabling a candidate.

For the Nano MTP format trial, use a verified component rebuild. Build
all variants from the same screened artifact and keep the same head.

```bash
python3.11 -m tools.bench.mistral5_acceptance --serve build/apps/infernix-serve --artifact VARIANT.infernix --report VERIFIED.json --out profiles/bench/nano-ceiling --frames 4096 --head indexed
```

The report is from `tools.convert.verify_mistral5` for that exact
artifact. The first run can be the BF16 projection and MXFP4 expert
control. Add `--control profiles/bench/nano-ceiling/acceptance.json`
to compare later variants. Each arm checks K0, then depths 1–7
or a subset such as `--depths 1 3`. Every request checks output
IDs and termination against K0. The harness sets the trial frame
cap for the child processes and verifies actual frames in every
round. It pairs the route trace with the committed draft counts to
measure conditional acceptance. Use a fresh output directory. Format controls require the
same depths, executable digest, resolved device, fast paths, temporary switches,
sampling and prepared token IDs. Each arm records the common trunk and the
artifact containing its draft weights. A runtime mismatch leaves the measurements
in `unqualified.json` without qualifying a format comparison.
The traces and fixed capacity make these acceptance runs unsuitable
for reporting deployment speed.

For a model with offloaded experts, JSON also reports the number of
GPU frames in `memory.expert_frames` and, where available, each row's
`expert_cache_interval`. These are engine-wide lookup and hit deltas
during the request, including other lanes when they overlap. Do not sum
overlapping intervals. Decode counts include verification calls.

`--prompt-ids FILE` replaces corpus slices with one exact prompt (comma- or space-separated ids, such
as a chat-templated fixture); each `-n N` then prefills it and decodes `N` tokens (`-p` and `-pg` are
refused). Requests are greedy unless `--temperature` is given; `--top-p`, `--top-k` and `--min-p` then
override the model's defaults, and row `k` of measured repetition `r` samples with seed
`--seed + r × concurrency + k`. `--stop-at-eos` lets the model's stop tokens end a request before its
limit (the default keeps the token count exact), and `--route-trace` writes the expert route trace, with Phase
records marking the CUDA-graph priming, each test's warm-ups and its measured repetitions, so
`tools/expert_cache_replay` scores the measured rounds only.
`tools/bench/basalt_parity.py` runs Basalt's fixtures this way.

`--rope-yarn-factor F` selects the startup-fixed runtime YaRN factor, finite `[1,4]`, default `1`
(native RoPE). It extends only the allowed ceiling, not the context selected from the workload or
`--max-ctx`, and does not modify the artifact. Long-context extrapolation is not a quality guarantee.
The factor is included in table, JSON and CSV reports.

Example:

```bash
./build/bench/infernix_bench \
  --weights out/qwen3_6_27b.ninfer \
  -p 512,2048 -n 128 -pg '2048,128' -r 5 --warmup 1
```

Select a backend with `--spec mtp|dflash|dflash2 --draft-tokens K` (MTP K=1..5, DFlash/DFlash2
K=1..15), or let the Engine pick the artifact's drafter with `--spec auto --draft-tokens auto` (the
report records the backend it chose); `--lm-head-draft` selects the optimized proposal head. CUDA
Graph decode is enabled by default.

`--profile-measured` is a benchmark-only profiler boundary. It requires exactly one selected test
and `-r 1`, synchronizes after warmup, and brackets only the measured repetition with
`cudaProfilerStart/Stop`. Use it with an Nsight Systems `cudaProfilerApi` capture range so artifact
load, graph construction, and warmup do not enter topology counts.

For a DFlash2 companion artifact:

```bash
./build/bench/infernix_bench --weights out/qwen3_8_27b_nvfp4.ninfer \
  -pg '2048,128' --spec dflash2 --draft-tokens 7 --lm-head-draft \
  --max-ctx 4096 --kv-dtype bf16 --warmup 1 -r 3
```

`--concurrency` submits that many prepared requests per repetition. Each row's prompt starts its own share of
the corpus (`--rows distinct`, the default), so a MoE model's rows route to different experts as separate requests
do. The baked corpus repeats, so distinct starts can still build identical prompts (a decode test's one-token
seeds often coincide): every test records how many of its rows' prompts differ and the longest prefix two share
(`rows_distinct`, `rows_shared_prefix`; candidates RX-41), and a run that compares expert work across concurrency
should check them (distinct prompts can still choose the same experts). `--rows same` repeats the first row's prompt, which routes every row to the same experts and understates the
expert work of real concurrency (rows before 2026-10-27 ran that way). `--prompt-ids` gives every row its one
prompt. `--grammar-file`,
`--json-schema-file`, `--json-object`, `--regex` and repeated `--choice` select mutually exclusive output constraints and enable
normal text output and default EOS; a constrained request may finish before the output limit.
`--mixed-constraints` applies the selected constraint to alternate requests and requires concurrency
of at least two. Warmups use the same mixture and compile constraints before measured repetitions.
`batch out t/s` measures all actual output tokens over the repetition's submit-to-completion wall
time. Per-request phase rates remain separate from this aggregate throughput.

The benchmark disables context retention because every repetition is an independent root request.
Schema v16 records `speculative_backend`, `draft_tokens`, and the proposal head independently;
JSON and CSV identify DFlash2 explicitly. MTP alone reserves its extra lookahead KV margin.
Schema v20 adds `rope_yarn_factor`, `ngram_draft_tokens` and `ngram_min_match` to `config`.
Schema v21 adds `spec_min_p` (`--spec-min-p`; `null` keeps the default, CSV empty).
Schema v22 adds `draft_tokens_auto` (`--draft-tokens auto`; `draft_tokens` is then the resolved
ceiling, or the fixed length a Qwen3.5/3.6 configuration without adaptive-mtp runs, with
`draft_tokens_auto` false). Schema v23 adds `expert_tail_skip` (`--expert-tail-skip`; 0 off).
Schema v24 adds `expert_a4_activations` (`--expert-a4-activations`, nvidia/Qwen3.8-Flash-Next-FP4-Local's
optional 4-bit expert activations). Schema v25 adds the `machine` object, so reports from different
machines compare: the PCIe generation and width NVML reports right after the measured runs (an idle
GPU lowers them) and the most the device and system allow, `h2d_gbps` (64 MiB pinned copies while a
kernel keeps the SMs busy, measured once the model has loaded; `null` under `--profile-measured`,
which keeps the profiled launches the run's own) and `ram_read_gbps` with `ram_read_threads` (every
hardware thread reading its share of 512 MiB before the model loads). `null` is unknown; the table
prints the same as one `machine:` line. Each test also carries `execution`: the measured repetitions'
Engine execution units by kind (`prefill`, `replay`, `control`, `decode`: count, `mean_ms`, and
`max_ms`, the maxima restarted after the warm-ups) and `decode_by_batch`, the decode rounds of each
batch size that ran. Schema v26 adds `expert_state` to `config`. Without
`--expert-state`, the report records `calibrated`. The engine uses the model's
built-in expert ranking where available and reads or writes no state file.
For an empty cache use `--expert-state off`, recorded as `off`. Otherwise this
field names the file read at startup and written at exit.
Schema v26 also records `ram_free_mib` (`--ram-free-mib`, the RAM the offloaded
models' RAM plan leaves free) and `a8_activations` (`--a8-activations`, the approximate 8-bit
activation route; its speeds are not the engine's quoted ones). `config.q8_weights` records `--q8-weights` (Inkling 2's
approximate 8-bit weights; likewise not the engine's quoted speeds). Schema v27 adds `lora` to `config` (`--lora`,
empty without an adapter), `lora_adapter` to `load` (the adapter the Engine applied, as its startup log names it),
and to `memory` `draft_screen_bytes` and `adapter_bytes` (the DFlash2 head screen and a LoRA adapter's factors,
beside the weights' arena) and `cuda_graph_measured_bytes` (what CUDA Graph preparation took). Schema v28 adds `ablate`
to `config` (`--ablate`, empty without a sidecar) and `ablate_sidecar` to `load` (the sidecar the Engine applied, as
its startup log names it); `memory.adapter_bytes` then counts the sidecar's direction. Schema v29 adds
`kv_window_cache` to `config` (`--kv-window-dtype`, Inkling 2's sliding windows; `auto` without it). Schema v30
adds `dynamic_ablation` and `prefill_groups` to `config` (`--dynamic-ablation`, `--prefill-groups`) and
`prefill_shared_units` to each test (the measured repetitions' prefill units that ran in another lane's prompt
call: 0 with `--prefill-groups off` or when no group formed). Schema v31 adds `loop_adapter` to `load` (the loop
adapter the Engine applied with its passes, layers and ranks, as its startup log names it; empty without
`--loop-adapter`). Schema v32 adds `config.weight_set` (the Nano load set, null for
other model families).

`--ngram-draft-tokens 1..63 --ngram-min-match 4..64` enables the single-request
[ngram copy proposer](../docs/ngram.md) alongside the selected neural backend.
It defaults to off. Reports separate ngram rounds, drafted tokens and accepted
tokens from aggregate speculative counters; JSON includes per-repetition values.
A one-token `tg` seed is not a file-copy benchmark. Use a suitable repeated-token
corpus with `-pg`, verify the output separately, and require positive ngram
acceptance before attributing a speed change to copying. The standard matrix
remains neural-only unless its cases explicitly request ngram.

## Decode quality

The teacher-forced decode measurement of the
[acceptance policy](../docs/maintainer/model-quality.md#6-numerical-acceptance-policy-and-fast-paths) is
`infernix-certify decode`: it forces each corpus window's continuation through the production
decode path, one constrained step per token, every step observing the reference's 256 most probable
tokens (`TokenConstraint::observe`), at one request, under concurrency, from a warm prefix, under a short
KV pool and with speculation (usage at the top of `apps/certify/main.cpp`).

`infernix_decode_quality_gen` and `infernix_decode_quality_judge` measure what a build's decode path
does to output quality, end to end, free-running. Perplexity scoring runs prefill only, so this is the check for
decode kernels, speculative verification and n-gram drafting. The method and the recorded results
are in [Model-level numerical quality](../docs/maintainer/model-quality.md).

- The generator cuts `segments` evenly spaced `prompt_tokens`-token segments from a UTF-8 corpus
  and continues each greedily for `new_tokens` tokens through the production decode path:
  DFlash2 with 7 drafts and the optimized proposal head, INT8 KV, CUDA Graph decode, prefix reuse
  off. `ngram` adds the production n-gram drafting (15 drafts, minimum match 12); `mtp` drafts with
  the MTP layer instead (4 drafts), Qwen3.8-Flash-Next's production path, and `auto` with it lets each
  round choose its length (`--draft-tokens auto`), whose one-row rounds of argmax drafts stop at the
  cumulative acceptance cut; `min-p=P` (`--spec-min-p`) cuts the fixed length's (the Engine refuses it
  with `auto`); `dspine` with `draft-model=FILE` drafts with that DSpine drafter artifact (`--spec dspine`,
  the full head);
  `plain` drafts nothing
  (one token per round through the single-column decode kernels). Fast paths run as in
  `infernix-serve`; `reproducible` runs the reproducible route, `a16` and `a8` `--a16-activations` and
  `--a8-activations`, and `path=NAME` also runs a candidate fast path.
  It writes a header line (the generator's context, prefill chunk, `new_tokens` and temperature),
  then one line per segment: the corpus token offset, the prompt length, a digest of the prompt's token ids
  and the generated token ids. The file appears only when every segment ran to its `new_tokens` output limit
  and every write succeeded (an earlier file is never overwritten by a failed run). The judge and the probe
  read the file strictly (a malformed row is an error naming its line), check each prompt's digest against the
  corpus, refuse sampled output (`temperature=` above 0), and the judge requires its files to hold the same
  segments in the same order. The probe runs the generator's own context (enlarged when its targets need more, with a
  note) unless `--context` sets it. A file of the earlier format (no header, no digests) still reads, with a warning that
  its prompt identity cannot be verified; the probe then uses its old default context.
  A `prompts` corpus may use LF or CRLF line ends.
- The judge scores any number of generator outputs with one reference: a CausalScoring Engine on
  the lossless route (`EngineOptions::lossless`), BF16 KV, each sequence in one pass. For each build it reports how often the generated token is the reference's most
  probable token given that build's own prefix, the mean reference log-probability and the mean
  regret (top log-probability minus the generated token's); for each pair, the generated prefix
  they share exactly. The version 2 JSON from `--report FILE` pairs segments by position and
  records their token digest, length, offset and corpus digest. The descriptive agreement rate
  weights each segment equally. Identical prompts and overlapping raw token windows belong to
  one source cluster, including transitive overlaps. The report compares each later run with
  the first by resampling paired cluster means with equal cluster weight (10,000 draws, 95%
  percentile interval). It withholds the interval below 20 clusters or for legacy files without
  verified prompt identity. Different clusters can still share subject matter or provenance.
  Use independent held-out teacher-forced evaluation for quality claims.
- `--stored-activations` judges with the artifact's recorded activations instead (BF16 KV, one
  pass): it measures what decoding changes (KV format, chunking, speculation, batching), not the
  cost of the stored activation precision. `--default-route` judges on the default route, fast paths
  included. Neither reproduces the generator's decode: on NVIDIA's NVFP4 27B the prompt path runs 4-bit
  activations and decode 16-bit, and these judges' kernels follow the sequence length (one token's
  regret moved from under 1 nat to 19.9 with the length alone). The stderr lines name each regret above
  1 nat by segment and token; `infernix_decode_quality_probe` then tells a decode-state error from a
  route's rounding at an unstable position (below). `--ngram-volume FILE` (judge) and `ngram-volume=FILE`
  (generator) name Qwen3.8-Flash-Next's n-gram volume when it is not `<artifact>.ngram`. The generator's `route-trace=FILE` writes
  the per-round expert routes of a model with offloaded experts (Qwen3.8-Flash-Next, Qwen3.5-122B-A10B) for
  `tools/expert_cache_replay/host_tier.py` and `replay.py`.
- The probe (`infernix_decode_quality_probe`) takes flagged `<segment>:<token>` positions of a plain
  generator output and the generator's route and KV format (`--route reproducible|default|lossless`,
  `--kv`, `--context`). It prefills the prompt plus the first t - d generated tokens and forces the
  rest through the decode path one step each, for several d: d = 0 is the prefill's view, d = t replays
  the generator's decode (each forced token must be its step's most probable). A decode-state error
  needs some number of decode steps and then persists; a fault in one step's arithmetic appears at d = 1
  and survives a perturbed history (`--kv int8` against `bf16`); a route's rounding at an unstable
  position flips with the split, the KV format and a one-token shift of the context (`--trim N`,
  `--pad N`). `--show` prints the text and every earlier recurrence of the context with the token that
  followed it; `--no-cuda-graph` decodes eagerly. Candidates YK-04 (2026-11-08, NVIDIA's NVFP4 27B,
  plain reproducible decode) found only the last kind: the worst token (13.8 nats from lossless, a
  confident `++` where both copy sources say `None`) appears at d = 1 on the reproducible and default
  routes, graphs or not, and disappears with INT8 or FP8 KV and with any shift of 1-64 tokens, where
  every route takes `None`; the lossless route is itself unsure there. The groupwise 27B's plain
  reproducible decode matched lossless at all 2,400 tokens of the same workload.

```bat
infernix_decode_quality_gen model.ninfer corpus.txt base.txt 32 1536 384
infernix_decode_quality_gen model.ninfer corpus.txt base-ngram.txt 32 1536 384 ngram
infernix_decode_quality_judge model.ninfer corpus.txt base.txt base-ngram.txt other.txt
infernix_decode_quality_gen flash-next.infernix corpus.txt fn.txt 32 1536 384 mtp ngram-volume=v.ngram
infernix_decode_quality_judge --ngram-volume v.ngram flash-next.infernix corpus.txt fn.txt
```

The generator runs INT8 KV unless `kv=NAME` selects another format (`bf16`, `fp8`, `nvfp4`, `k8v4`,
`k4v2`); the judge scores against the BF16-KV reference whatever the run used. As a speed
workload it also takes `concurrency=N` (N workers keep N requests decoding; it reports wall-clock
throughput), `ngram=N|auto` and `min-match=M`, `tree=auto|N`, and `prompts` with a file of whole
prompts such as `copy_prompts.py`'s copy-heavy rewrites:

```bat
python3.11 bench/decode_quality/copy_prompts.py . HEAD copy.txt
infernix_decode_quality_gen model.ninfer copy.txt copy-out.txt 24 2048 512 prompts auto ngram=auto concurrency=2
```

Use the same artifact and corpus for every build. The generator uses only Engine API that NInfer
also has, so for an Infernix-versus-NInfer comparison copy `decode_quality_gen.cpp`,
`decode_quality_file.h` and `common/bench_io.h` into an
NInfer checkout and build it there with `INFERNIX_DECODE_QUALITY_NINFER` defined (it removes the
n-gram option), linked to `infernix_engine` like any benchmark. Rounding noise makes builds diverge
after a few dozen tokens, which is why each build is judged on its own prefixes. Treat agreement
differences of a few tenths of a percent over about 12,000 tokens as unresolved unless they repeat
on other segments.

## Context-cost calibration

`infernix_context_cost_bench` measures the static coefficients used to compare context-cache
materialization alternatives. It is an offline tool, not a startup benchmark or runtime autotuner.
It has two independent suites:

- `transfer` measures one machine-level D2H/H2D/D2D cost (a per-batch term and a per-byte term) with the
  production paged-KV transfer primitives and representative PageMajor/HeadMajor geometries. Contiguous
  D2D batches independently vary bytes and operation count to represent StateImage components. The
  physical copy count of each point is measured and reported but not fitted: the Engine's restore model
  takes no copy count, so the preset's `operation_ns` is always 0. The preset is keyed by the hardware
  class with the PCIe link the device and system allow (`-pcie<gen>x<width>`), as a start keys it.
  It uses synthetic non-compressible buffers and never inspects an artifact or loads a model.
- `prefill` loads one artifact through the public Engine and measures its Text/Vision recomputation
  cost under the canonical BF16/no-spec configuration. Its result is keyed only by hardware class
  and the actual Text/Vision `prefill_signature`.

The runtime models are:

```text
transfer = batch_ns + payload_bytes * ns_per_byte
prefill  = chunks * chunk_ns
         + suffix_tokens * token_ns
         + attention_pairs * attention_pair_ns
         + vision_items * vision_item_ns
         + vision_patches * vision_patch_ns
```

`payload_bytes` is the actual copied payload, excluding Host arena padding. `copy_operations` is the
number of physical `cudaMemcpy*` calls implied by the page geometry and contiguous runs (reported with
each measurement, not a fitted term). Resource kind, KV dtype, and speculative backend do not select
different coefficients. For a suffix `S` after prefix `B`,
`attention_pairs = B*S + S*(S+1)/2`. `chunks` is the sum of
`ceil(segment_tokens/prefill_chunk)` across the actual prefill schedule's capture/rewrite segments;
with no such boundary it is simply `ceil(S/prefill_chunk)`.

Build the tool, then measure machine transfer without a model:

```bash
cmake --build build -j --target infernix_context_cost_bench
./build/bench/infernix_context_cost_bench \
  --suite transfer \
  --json profiles/bench/context_cost_transfer.json \
  --preset-out profiles/bench/context_cost_presets.json
```

Measure prefill separately when the GPU has room for the artifact:

```bash
./build/bench/infernix_context_cost_bench \
  --suite prefill \
  --artifact out/qwen3_6_27b.ninfer \
  --corpus bench/fixtures/bench_corpus.ids \
  --json profiles/bench/qwen3_6_27b_prefill_cost.json \
  --preset-out profiles/bench/context_cost_presets.json
```

`--suite all` performs transfer first, releases its fixtures, then loads the artifact for prefill.
The JSON report retains every repetition, median/MAD, floating and quantized coefficients, and
training/held-out predictions. A fit is accepted only when both training and held-out p95 relative
error are at most 35% for transfer and 15% for prefill, and materially different points in either
partition are never predicted in reverse order. Exact predicted ties are reported separately and
are allowed: they enter the runtime's deterministic semantic tie-break. Rejection writes the
report, exits with status 3, and leaves the preset unchanged.

`--preset-out` is valid for every suite. It atomically replaces only the component measured by that
suite: a transfer run updates the hardware node's three directions, while a prefill run updates one
prefill-signature entry and preserves machine transfer plus other entries. The resulting file is parsed by
the runtime's strict loader before publication.

[`context_cost_defaults.cpp`](../src/runtime/engine/context_cache/context_cost_defaults.cpp) is the sole table of
defaults compiled into the binary. JSON is not a build input: `--preset-out` produces a runtime
registry that can be selected immediately, without recompilation, through
`EngineOptions.context_cost.preset_path` or `infernix-serve --context-cost-presets`. Resolution always
starts with generic numerical coefficients,
then independently applies matching compiled transfer/prefill values, then independently applies
matching external values. A malformed explicit file is an error; a missing hardware or prefill-signature
entry retains the preceding numerical layer. After real-scenario acceptance, a maintainer may
promote quantized values into the C++ table. The detailed `--json` report is diagnostic provenance
and is not a runtime input.

## Linear Op benchmark

`infernix_linear_bench` measures only the public pure `linear()` contract. It supports Q4, Q5, Q6,
Q8, registered BF16 weights, the registered NVFP4 problems, the registered FP8 and MXFP8 problems,
and `--qtype rg16`: a dense `nvfp4_mul` matrix in `nvfp4_rg16_v1` at its registered shapes (the
Qwen3.5-122B head, NVIDIA FP4-Local's vision MLP and merger), the canonical W4A16 projection.
Existing formats use `--policy a16`; NVFP4 additionally supports `--policy a4`, and
FP8 supports `--policy a8`. Each permission lets the production resolver select the qualified
route for the exact geometry and T. LinearAdd, LinearSwiGLU,
LinearPair, Attention/GDN projections, and sparse MoE remain separate semantic Ops and are not
benchmark modes here.

This is a long-lived public benchmark: every timed and profiled point calls `infernix::ops::linear`
and lets production dispatch choose the implementation. Candidate crossover work uses a
task-local temporary sweep, puts the winner or boundary in production dispatch, and deletes losing
candidates and temporary controls afterward; private launchers and route forcing do not belong in
this retained benchmark. An Op-scoped Linear qualification uses this benchmark directly and does
not load an artifact or invoke the target, Program, Engine, or round benchmarks documented
elsewhere in this file.

Each row (and CSV line) ends with `out_fnv1a`, the FNV-1a hash of the last timed call's output: the
activations and weights are generated from fixed seeds, so a schedule or build change that claims the same
bits shows the same hash in both runs' rows, with no separate test.

Build the benchmark and measure one exact production point:

```bash
cmake --build build --parallel --target infernix_linear_bench
./build/bench/infernix_linear_bench \
  --qtype q4 --policy a16 --n 4096 --k 5120 --t 8
./build/bench/infernix_linear_bench \
  --qtype nvfp4 --policy a4 --n 14336 --k 5120 --t 1024
./build/bench/infernix_linear_bench \
  --qtype fp8 --policy a8 --n 14336 --k 5120 --t 1
./build/bench/infernix_linear_bench \
  --qtype fp8 --policy a8 --n 16384 --k 5120 --t 1024
```

`--routes fast` admits the fast-path route flags (`q8-sliced-k`, `fp8-a8-pair`, `q4-w4a8`);
`--routes block32` the same set with `fp8-a8-pair-block32` in place of `fp8-a8-pair`. On the
Flash-Next FP8 problems, alternating `exact`, `fast` and `block32` runs time the two pair routes
against the exact one (their quantizers included in each sample):

```bash
./build/bench/infernix_linear_bench \
  --qtype fp8 --policy a16 --routes block32 --n 2560 --k 6144 --t 4096 --execution graph
```

`--routes f16` admits only the `f16-accumulate-prefill` route of the FP8 and MXFP8 (`--qtype mxfp8`)
problems that register it, so the same point with `--routes exact` is its A/B; the report then names
the `F16_F16ACC` Tensor Core profile from that route's admission width:

```bash
./build/bench/infernix_linear_bench --qtype mxfp8 --n 16384 --k 2560 --t 4096 --routes f16
./build/bench/infernix_linear_bench --qtype mxfp8 --n 16384 --k 2560 --t 4096 --routes exact
```

Linear tuning measures every valid T through 128 and the two bulk anchors, 512 and 1024.
[Linear tuning and performance reports](../docs/maintainer/linear-tuning.md) defines workload
priorities, dispatch tradeoffs, and the final curve and metric tables. Respect each Op's extent
alignment; these measurement targets do not limit supported T.

A continuous small-T sweep reuses one packed weight and one maximum-T activation/output
allocation:

```bash
./build/bench/infernix_linear_bench \
  --qtype q4 --policy a16 --n 4096 --k 5120 \
  --sweep 1:128:1 --csv-out profiles/bench/q4_4096x5120_t1_128.csv
./build/bench/infernix_linear_bench \
  --qtype q4 --policy a16 --n 3456 --k 1152 \
  --sweep 4:512:4 --csv-out profiles/bench/q4_vision_qkv.csv
./build/bench/infernix_linear_bench \
  --qtype q8 --policy a16 --n 248320 --k 5120 \
  --sweep 48:65:1 --warmup 5 --repeat 30
```

The registered suites run representative public Linear shapes for one or both exact products.
They are compact performance surveys, not copies of the production selector or numerical test
matrix:

```bash
./build/bench/infernix_linear_bench --suite qwen3_6_27b
./build/bench/infernix_linear_bench --suite qwen3_6_35b_a3b
./build/bench/infernix_linear_bench --suite flash_next_vision
./build/bench/infernix_linear_bench --suite all
```

`flash_next_vision` times Qwen3.8-Flash-Next's vision MLP and merger at image widths (4 to 16,384
columns) both as BF16 (every Flash-Next artifact but FP4-Local) and as `rg16` (FP4-Local).

When a point group includes `T=1`, `T1_lin_x` reports the calculated ratio
`T * median(T=1) / median(T)`. It is a scaling reference from one public `T=1` benchmark point,
measured with the configured warmup and repetitions; the benchmark never issues T sequential
`T=1` launches as a substitute workload.

For NCU, `--profile` performs setup, warmup, and the L2 flush before enabling the profiler, then
captures exactly one public Linear call. That call may emit one or more production-selected kernel
launches:

```bash
ncu --profile-from-start off --set full \
  ./build/bench/infernix_linear_bench \
  --qtype q4 --policy a16 --n 4096 --k 5120 --t 8 --profile
```

`--execution eager` (default) times the complete public call with CUDA events;
`--execution graph` captures that same call and times one replay. Both include every kernel the
Op emits. CSV records `execution` and, for Graph measurements, `graph_nodes`; the terminal header
also records execution mode and CUDA runtime. `--profile` follows the selected execution mode.

For short Ops, `--execution graph --graph-calls N` captures N serial calls (1..64, default 1).
Latency and calculated work rates are normalized per call; CSV `graph_nodes` counts all nodes in
the bundle and `graph_calls` records N. The cache flush occurs only before the bundle, so later
calls reuse cached inputs. These rows are labeled `cold-before-graph-bundle` and omit DRAM/read
percentages and the DRAM memory floor. Multiple calls are for timing and cannot be combined with
`--profile`, which always captures one complete public call.

Every ordinary sample is cold-cache: a 256 MiB L2 eviction read completes before the timed
interval. Reported effective bandwidth uses the encoded weight planes once, one BF16 activation
read, and one BF16 output write. Reported FLOPs are the mathematical `2*N*K*T`; neither metric
copies route-private tile, replay, padding, split, schedule, host-launcher, or kernel-instance
behavior. Every Op benchmark takes its RTX 5090 peaks from `bench/ops/roofline.h`; the memory
reference is `1792 GB/s` DRAM bandwidth. Tensor Core utilization
is reported only for registered shape/policy/extent combinations with a known MMA profile; the
activation policy alone does not identify that profile. MXFP8 with FP32 accumulation uses the
`838 TFLOP/s` dense reference. `READ_%` additionally compares the same one-read model
bytes with the measured `1674.5 GB/s` pure-read ceiling from `tools/hbm_bandwidth_probe.cu`; it is
the practical utilization measure for read-dominated points. Physical traffic and instruction
utilization still require NCU.

## GGUF projection and expert 8-bit wide routes

`infernix_ggml_linear_bench` times one public `ops::ggml_linear` call per point (all of a shape's segments, BF16
outputs, a workspace of exactly `ggml_linear_workspace_bytes`; the plane decode and column encoding are inside the
timed call) on each selected route: `exact` (`LinearRoutes::Exact`), `bf16` (`GgmlBf16Wide`, ggml-bf16-prefill) and
`a8` (`GgmlA8 | GgmlA8Wide`, `--a8-activations`; LOSSY). The built-in shapes are the Qwen3.8-Flash-Next IQ3_S
import's dense projections (`gdn_qkvz`, `attn_qgkv`, `shexp_gate_up`, `ssm_out`, `attn_output`, `attn_qkv_q5k`,
`attn_gate_q4k`, `iq3s_6144`); `--shape NAME=FORMAT:ROWS:K[:tiled][:permN]` adds others. It prints the median, min and
p95 time, `2*N*K*T` TOPS, the time relative to the first route and an output hash.

```bash
cmake --build build -j --target infernix_ggml_linear_bench infernix_offloaded_moe_wide_bench
./build/bench/infernix_ggml_linear_bench --tokens 512,2048,4096 --routes exact,bf16,a8
./build/bench/infernix_ggml_linear_bench --tokens 4096 --shapes gdn_qkvz,ssm_out --routes bf16,a8 --cold
```

`infernix_offloaded_moe_wide_bench` covers the routed experts' 8-bit wide route (`WideA16::kA8`) on both bank
kinds: `--activation a8` gives NVFP4 W4A16 banks `NarrowA16::kA8` with `WideA16::kA8` (against `--activation a16`,
the exact W4A16 wide route, `a16x2`, expert-a4-residual, or `a16b`, the BF16 prompt route `WideA16::kBf16` that
takes every job of the call, at `--geometry 35b` only), and `--bank ggml --formats GU,DOWN --ggml-wide
exact|bf16|a8` GGUF records at Flash-Next's geometry (`bf16` takes the BF16 stage-decode tiles from 4,096 columns,
`kGgmlStageDecodeMinColumns`, the exact tiles below it). `--staging-slots 0` (frames only) runs one pass over every
job with no staging, the shape of a decode call's resident pass; with `--cold` and decode widths it times the narrow
expert kernels as decode and verification find them. `--graph` times the call as the engine replays it: captured in a
CUDA graph (its passes' programmatic dependencies become edges, which eager launches serialize) and replayed, with the
call's x encoding (`moe_experts_prepare`, which the engine runs beside the router) done before the timed interval.
The CUDA event timer resolves 2.048 µs on Windows here, so decode-width comparisons read kernel spans from an `nsys`
trace instead of the printed median. Each line ends with an FNV-1a hash of the call's outputs (equal
hashes: bit-identical outputs across builds and runs; a line reports output values no launch wrote). `--dump
<prefix>` writes each call's dispatch and outputs (`<prefix>_T<tokens>_<placement>.bin`, an int32 header then the
offsets, jobs, entries and BF16 outputs) for comparing runs entry by entry, and `--fill-workspace <byte>` sets the
experts workspace to that byte before each width's calls.

```bash
./build/bench/infernix_offloaded_moe_wide_bench --activation a16 --tokens 512,2048,4096 --placement frames
./build/bench/infernix_offloaded_moe_wide_bench --activation a8 --tokens 512,2048,4096 --placement frames
./build/bench/infernix_offloaded_moe_wide_bench --activation a16b --geometry 35b --tokens 9,256,4096,16384 --placement frames --staging-slots 0
./build/bench/infernix_offloaded_moe_wide_bench --activation a8 --geometry 122b --tokens 512,2048,4096 --placement frames
./build/bench/infernix_offloaded_moe_wide_bench --bank ggml --formats iq3_s,iq4_nl --ggml-wide exact --tokens 512,2048,4096 --placement frames
./build/bench/infernix_offloaded_moe_wide_bench --bank ggml --formats iq3_s,iq4_nl --ggml-wide a8 --tokens 512,2048,4096 --placement frames
./build/bench/infernix_offloaded_moe_wide_bench --bank ggml --formats iq3_s,iq4_nl --ggml-wide a8 --tokens 1,2,4,8 --placement frames --staging-slots 0 --cold
./build/bench/infernix_offloaded_moe_wide_bench --activation a16 --tokens 1,2,3,4,8 --placement frames --staging-slots 0 --cold --graph
```

## LinearTopK Op benchmark

`infernix_linear_topk_bench` measures the complete public projection-plus-stable-top-16 Op for the
Q8 and row-FP8 full heads, the NVFP4 full head of NVIDIA's Qwen3.8-27B NVFP4-QAD (`nvfp4-full`: its
A16 linear into FP32 logits, then the grouped selection) and the mapped Q4 optimized head; `q8-screened`,
`fp8-screened` and `nvfp4-screened` time `ops::screened_head_topk` over a 2-bit screen of the same full head fitted
before timing (one call of all the columns, which the Op screens in passes of up to 32; the screen's bytes are the
logical bandwidth). Its independent matrix-column axis is
`U`; the default sweep covers every `U=1..120` needed by variable-width DFlash2 proposals. A fixed
positive `--columns U` also exercises larger matrices; `--columns U,...` selects a representative
set without a full sweep. Codes and stored scales vary across the physical head, including signs,
so ranking is not timed only on identical weight rows. Each sample replays the complete Op in a
CUDA Graph after a 256 MiB L2 eviction read; projection, partial-key selection and final ids/scores
publication are included. The head width is Qwen3.8-27B's 5120 unless `--hidden 2560` selects
Qwen3.8-Flash-Next's (Q8 and Q4 heads). Defaults are 8 warmups and 60 samples.
Reported logical bandwidth counts the encoded head once, useful FLOPs count candidate-eligible rows, and
workspace bytes and Graph nodes describe the actual public call. These are Op measurements.

```bash
cmake --build build -j --target infernix_linear_topk_bench
./build/bench/infernix_linear_topk_bench
./build/bench/infernix_linear_topk_bench --profile q8-full --columns 7
./build/bench/infernix_linear_topk_bench --profile q4-optimized --hidden 2560 --columns 1,7,8,16
./build/bench/infernix_linear_topk_bench --columns 1,7,16,24,64,120 --repeat 25
./build/bench/infernix_linear_topk_bench --profile fp8-full --columns 120
./build/bench/infernix_linear_topk_bench --profile nvfp4-full --columns 1,8,16,33,64
./build/bench/infernix_linear_topk_bench --profile q4-optimized --columns 129 --repeat 60
```

## TopLogprobs selection benchmark

`infernix_top_logprobs_bench` times the two selections of `ops::top_logprobs`, the K-pass selection and the radix
selection, on the same warm logits over the 248,077-row vocabulary (a head's logits are in L2 when the selection
runs), for each `--k` and `--columns` (defaults 4, 16, 20 and 1, 8, 16, 32) in FP32 and BF16, and checks that both
give the same ids and values bit for bit. `kTopLogprobsSerialMaximum` (`ops/kernel/top_logprobs.cuh`) records the
crossover it measured.

```bash
cmake --build build -j --target infernix_top_logprobs_bench
./build/bench/infernix_top_logprobs_bench
./build/bench/infernix_top_logprobs_bench --k 1,4,6,7,16 --columns 1,16 --dtype fp32
```

## CandidateSelectorPath Op benchmark

`infernix_candidate_selector_bench` measures the complete public conditional selector for
`K=1..15`, `B=1..8`, 16 candidates and rank 256, with full BF16 codebooks `[256,248320]`.
The default sweep covers all K/B pairs in greedy, stochastic and mixed modes (B=1 omits the
redundant mixed case). Each cold-cache CUDA Graph sample follows a 256 MiB L2 eviction read.
It reports the selected route's required caller workspace and actual Graph node count. The timed
interval includes all device work of the complete public Op; fixture allocation and setup are outside it.

```bash
cmake --build build -j --target infernix_candidate_selector_bench
./build/bench/infernix_candidate_selector_bench --warmup 8 --repeat 60
./build/bench/infernix_candidate_selector_bench --steps 15 --batch 8 --repeat 60
```

## Embedding Op benchmark

`infernix_embedding_bench` measures the public quantized embedding profiles: Q6 `[248320,5120]`,
Q8 `[248320,5120]`, Q8 `[248320,2048]`, and row-scaled FP8 `[248320,5120]`. The default sweep is
T=1..128; `--tokens` selects other matrix extents. This is an Op column domain, independent of a
particular speculative algorithm's draft count.

The fixture initializes nonuniform valid code planes and positive stored scales at the complete
registered table shape. `--id-pattern normal` uses tokenizer-addressable IDs. `masked` generates
an anchor followed by masks at the explicit `--block-width` period: 248070 for D=5120 and 248077
for existing Q8/D=2048. Use T=B*W to measure complete proposal blocks. CSV reports unique IDs,
logical per-token bytes, execution/cache mode, Graph nodes/calls, scratch, and median/min/p95.

Each default interval contains one public Op. Cold mode evicts 256 MiB of L2 before timing;
`--graph-calls 32 --execution graph --cache warm` measures repeated public calls in one Graph and
normalizes per call. A cold bundle flushes only before its first call. `--profile` uses one public
call of one format and one extent for kernel profiling.

```bash
cmake --build build -j --target infernix_embedding_bench
./build/bench/infernix_embedding_bench --format q8-d5120 --execution graph --cache cold
./build/bench/infernix_embedding_bench --format fp8-d5120 \
  --tokens 8,16,24,32,40,48,56,64 --id-pattern masked --block-width 8
./build/bench/infernix_embedding_bench --format fp8-d5120 \
  --tokens 16,32,48,64,80,96,112,128 --id-pattern masked --block-width 16 \
  --cache warm --graph-calls 32 --csv-out /tmp/embedding.csv
./build/bench/infernix_embedding_bench --format fp8-d5120 --tokens 128 --profile
```

## Batched feature scatter benchmark

`infernix_scatter_bf16_batch_bench` measures five public `scatter_bf16_batch` calls. Each copies
one `[D,W,B]` source into a different D-row slice of the same `[5*D,W,8]` parent pool; default
D=5120 matches DFlash2 feature capture. The calls use nonuniform exact BF16 bit patterns,
permuted lane IDs and `--counts full|one|ragged|zero`. The measurement is the sum of five
consecutive captures, without intervening model layers; it does not establish Engine latency.

CSV reports live columns, bytes, zero scratch, Graph nodes/calls and median/min/p95 latency.
`--graph-calls 32 --cache warm` repeats the entire five-call capture in one Graph and normalizes
time per capture, so a bundle has 160 kernel nodes. Cold mode flushes 256 MiB before the timed
interval, not between the five calls or individual repetitions within a bundle.

```bash
cmake --build build -j --target infernix_scatter_bf16_batch_bench
./build/bench/infernix_scatter_bf16_batch_bench --widths 1,2,8,9,16 --batches 1,8 --counts full
./build/bench/infernix_scatter_bf16_batch_bench --widths 2,8,16 --batches 1,8 \
  --counts ragged --cache warm --graph-calls 32 --csv-out /tmp/feature-scatter.csv
./build/bench/infernix_scatter_bf16_batch_bench --widths 16 --batches 8 --profile
```

## RMSNorm Op benchmark

`infernix_rmsnorm_bench` measures public RMSNorm, with `--kind dflash2_hidden` for plain D=5120,
`hidden27` for offset D=5120, and `target_q27` / `target_k27` for offset D=256 with 24 / 4 heads.
The existing DFlash, 35B target and GatedRMSNorm profiles remain selectable in `--help`.
`--tokens` supplies aggregate matrix columns, independently of the speculative block width.
Inputs and gains are nonuniform represented BF16 values. CSV reports actual geometry, Graph
nodes/calls, zero scratch, logical bytes and median/min/p95 public-call latency.

Cold mode flushes 256 MiB before each measured interval. Warm Graph bundles avoid host launch
gaps and normalize time per public call; a cold bundle flushes only before its first call.
`--profile` brackets one public call with CUDA profiler start/stop.

```bash
cmake --build build -j --target infernix_rmsnorm_bench
./build/bench/infernix_rmsnorm_bench --kind dflash2_hidden --tokens 1,8,16,32,64,96,128,2048
./build/bench/infernix_rmsnorm_bench --kind target_q27 --tokens 1,8,16,32,64,96,128 \
  --cache warm --graph-calls 32 --csv-out /tmp/rmsnorm.csv
./build/bench/infernix_rmsnorm_bench --kind hidden27 --tokens 128 --profile
```

## Direction cut Op benchmark

`infernix_direction_cut_bench` times `--ablate`'s cut injects against the plain injects they replace on a cut lane, at
Flash-Next's geometry (S = 4 streams of H = 2560, top-10; `--top-k` changes it): `hyper_connection_inject` against
`hyper_connection_cut_inject` (an attention lane) and `moe_combine_inject` against `moe_combine_cut_inject` (an MLP
lane). Each point is one CUDA graph of `--layers` back-to-back calls on the same buffers, reported per call.

```bash
cmake --build build -j --target infernix_direction_cut_bench
./build/bench/infernix_direction_cut_bench --columns 1,2,8,32,512,4096 --layers 48 --repeat 50
```

On an RTX 5090 (2026-11-23, top-10, median per call) the attention lane's cut inject took 1.75 / 1.83 / 1.87 / 2.07 us
at T = 1 / 2 / 8 / 32 against the plain inject's 1.37 / 1.39 / 1.41 / 1.45 us, and the combine's 2.82 / 2.90 / 2.91 /
3.16 us against 1.36 / 1.41 / 1.61 / 1.69 us (one CTA a column takes its ten experts in two batches of loads); at
T = 512 and 4096 the cut forms were faster (5.17 and 84.4 us against 6.44 and 104.2; 11.44 and 222.1 us against 13.40
and 224.8).

## GDN control-projection Op benchmark

`infernix_gdn_gating_proj_bench` measures the complete public `gdn_norm_gating_proj` (`--op norm`,
default) or `gdn_gating_proj` (`--op control`). `--geometry 27b` uses D5120/H48 and defaults to the
Qwen3.8 contiguous BF16 `[96,5120]` parent; `--weights split` measures the two-weight form.
`--geometry 35b` uses the D2048/H32 parent. All numerical inputs are nonuniform represented values.

The benchmark reports eager/Graph latency, graph call/node counts, and the public point workspace
query against its measured peak. Cold runs flush 256 MiB before each call. For short warm Ops,
`--graph-calls 16` captures consecutive calls and normalizes times per Op; it requires Graph/warm.
`--profile` brackets one selected workload with CUDA profiler APIs. Production owns all dispatch.

```bash
cmake --build build -j --target infernix_gdn_gating_proj_bench
./build/bench/infernix_gdn_gating_proj_bench \
  --geometry 27b --op norm --weights parent --tokens 1,2,4,8,9,16,32,64,128 \
  --execution graph --cache cold --warmup 10 --repeat 61
./build/bench/infernix_gdn_gating_proj_bench \
  --geometry 27b --op norm --tokens 1,2,4,8,9,16,32,64,128 \
  --execution graph --cache warm --graph-calls 16 --csv-out /tmp/gdn-norm-warm.csv
./build/bench/infernix_gdn_gating_proj_bench \
  --geometry 35b --op norm --tokens 16 --execution graph --cache cold --profile
```

## Dynamic grouped-convolution prepare Op benchmark

`infernix_dynamic_grouped_conv_prepare_bench` measures the complete BF16
`rmsnorm_dynamic_grouped_conv_prepare` contract at every registered `B=1..8`. Each timed call
includes RMSNorm, the `[H/4,H]` coefficient projection, the input-side two-tap grouped
convolution, and both public output writes. `--hidden` selects the drafter geometry: 5120
(Qwen3.8-27B's, the default), 2560 (Qwen3.8-Flash-Next's, whose calls of at most 16 columns take the
one-kernel route) or 3072. Every sample follows a 256 MiB L2 eviction; the report contains
complete-Op latency, useful coefficient-projection TFLOP/s, and exact workspace capacity.

```bash
cmake --build build -j --target infernix_dynamic_grouped_conv_prepare_bench
./build/bench/infernix_dynamic_grouped_conv_prepare_bench --warmup 10 --repeat 80
./build/bench/infernix_dynamic_grouped_conv_prepare_bench --hidden 2560 --width 8 --batch 1
```

## Gated DeltaNet Op benchmark

`infernix_gated_delta_net_bench` measures the BF16 Gated DeltaNet contract with state/head dimension
128, production Q/K normalization, and any positive, divisible `value_heads >= qk_heads` mapping.
Running/chunked modes use batch 1; batch-update mode accepts exact `B=1..8` at `T=1`. Every
measurement is a CUDA Graph replay preceded by a 256 MiB L2 flush outside the timed interval.

`--running` measures the public running-state entry and uses its workspace capacity query. The
current prefill dispatcher uses recurrence below 16 tokens and a two-kernel chunked route at
larger extents. The chunked route prepares 16-token packets and combines recurrence with output;
its final packet is padded inside the kernels. `--batch-update` measures the public selected-slot
update at `T=1`, with `B=1..8`; `--qk-norm composed` retains the B=1 two-L2Norm comparison.

`--force-chunked` and `--recurrent-only` call the selected production launchers with fused Q/K
normalization at matching prefill extents to measure their crossover. `--chunked-only` forces
the chunked route with pre-normalized BF16 Q/K. These prefill comparisons are independent of
decode and ReplaySSM. Adding `--breakdown` to a chunked measurement reports isolated
`chunked.prepare` and `chunked.recurrence` timings using the same production launchers and
workspace layout. `--arithmetic compensated|fp16acc` selects the chunked route's arithmetic
(`ops::GdnChunkArithmetic`; default compensated) for every prefill mode.

`stage_share_pct` partitions the sum of isolated-stage medians. Each isolated stage receives its own
cold-L2 flush, so `relative_to_e2e_pct` is informative but is not an additive partition of the
pipeline latency.

`logical_bytes` and `logical_gbps` count each contract-visible tensor and state transfer once.
`tensor_io_request_bytes` and `tensor_io_request_gbps` count CTA tensor I/O requests, including
repeated Q/K reads in prepare and repeated packet reads across recurrence value tiles. The
workspace holds BF16 Q/K shared by each Q/K head group and FP32 control packets per value head;
`workspace_request_bytes` isolates their producer/consumer traffic and any composed normalization
intermediates. These deterministic byte counts describe requests, not physical DRAM traffic;
physical DRAM/L2 sectors and cache reuse still require NCU.

```bash
cmake --build build -j --target infernix_gated_delta_net_bench
./build/bench/infernix_gated_delta_net_bench \
  --running --value-heads 32 --sweep --warmup 20 --repeat 100 --csv
./build/bench/infernix_gated_delta_net_bench \
  --batch-update --value-heads 32 --batch 8 --qk-norm fused --warmup 20 --repeat 100 --csv
./build/bench/infernix_gated_delta_net_bench \
  --chunked-only --value-heads 32 --tokens 1024 --breakdown \
  --warmup 20 --repeat 100
```

## GDN input-projection Op benchmark

`infernix_gdn_input_proj_bench` measures all registered public `gdn_input_proj` forms: the 27B
Q4/Q5 two-parent projection, the 35B Q8 single-parent projection, and the 27B NVFP4 or row-scaled
FP8 single-parent projection under its admitted policies. Every timed and profiled point is exactly
one public Op call. Single-parent workspace is queried and allocated through the public capacity
entry before timing; the benchmark has no private launchers, route controls, or candidate mode.

Cold cache is the primary model-layer condition. Reported logical traffic counts encoded weights
once, BF16 input once, and QKV/Z outputs once. FLOPs describe the complete registered projection.
The benchmark reports caller policy rather than inferring a private activation-compute route.

```bash
cmake --build build --parallel --target infernix_gdn_input_proj_bench
./build/bench/infernix_gdn_input_proj_bench \
  --format all --tokens 1,2,4,8,12,16,32,64,128,256,512,1024 \
  --cache cold --warmup 5 --repeat 30 \
  --csv-out profiles/bench/gdn_input_proj.csv
./build/bench/infernix_gdn_input_proj_bench \
  --format nvfp4 --nvfp4-policy a4 --tokens 1024 --cache cold --profile
./build/bench/infernix_gdn_input_proj_bench \
  --format fp8 --fp8-policy a8 --tokens 1,2,3,4,5,6,7,8 --cache cold
```

## GDN input projection/convolution Snapshot/Record Op benchmark

`infernix_gdn_input_proj_conv_snapshot_bench` measures the public Qwen3.6/Qwen3.8 Q4/Q5, NVFP4,
row-scaled FP8, and Q8 `gdn_input_proj_conv_snapshot` / `gdn_input_proj_conv_record` forms for exact
`B=1..8`. The timed body is exactly one complete public Op call; the benchmark does not include
private launchers, candidate selection, duplicated compositions, or route labels. Its default
`T=1..6` sweep is the production MTP verification interval; Record begins at `T=2`.
`--form snapshot|record|both` selects the semantic form. NVFP4 accepts public `a16`/`a4`, while FP8
accepts `a16`/`a8`; the reported profile names caller policy, not a private resolved route.

CUDA Graph replay is the default execution mode. The graph contains external timing event nodes
around the complete Op body, while L2 eviction stays outside the timed interval. Cold-cache results
model successive model layers with distinct weights and are the authoritative comparison; warm
results make launch and cache effects visible. The initial state occupies a slot disjoint from all
published snapshot slots, so repeated replay does not introduce a benchmark-only state reset.

```bash
cmake --build build --parallel --target infernix_gdn_input_proj_conv_snapshot_bench
./build/bench/infernix_gdn_input_proj_conv_snapshot_bench \
  --format q4q5 --sweep 1:6 --execution graph --cache both \
  --warmup 10 --repeat 100 \
  --csv-out profiles/bench/gdn_input_proj_conv_snapshot.csv
./build/bench/infernix_gdn_input_proj_conv_snapshot_bench \
  --format q4q5 --form record --tokens 8 --batch 2 \
  --execution graph --cache cold --warmup 10 --repeat 100
./build/bench/infernix_gdn_input_proj_conv_snapshot_bench \
  --format nvfp4 --nvfp4-policy a4 --sweep 1:17 \
  --execution graph --cache cold --warmup 10 --repeat 100
./build/bench/infernix_gdn_input_proj_conv_snapshot_bench \
  --format q8 --tokens 16 --batch 8 \
  --execution graph --cache cold --warmup 10 --repeat 100
./build/bench/infernix_gdn_input_proj_conv_snapshot_bench \
  --format nvfp4 --tokens 6 --batch 3 --valid-columns 6,3,1 \
  --execution graph --cache cold --warmup 10 --repeat 100
./build/bench/infernix_gdn_input_proj_conv_snapshot_bench \
  --format fp8 --fp8-policy a8 --form both --batch 1 --sweep 1:16 \
  --execution both --cache both --warmup 5 --repeat 30
```

`--execution eager|both` is available only to attribute launch behavior; it calls the same public
Op with the same operands and workspace.

## Softmax Attention Op benchmarks

The four Softmax Attention executables share one harness rule: fixture setup, public workspace
capacity queries, L2 conditioning, graph capture, and synchronization stay outside the timed
interval. An eager interval contains one public Op call; a captured graph contains that same one
public call. `--profile` likewise brackets one complete public call and requires one exact semantic
point. There are no private headers, launchers, route labels, candidate controls, tile sizes, split
counts, or kernel-name filters in these benchmarks.

`infernix_causal_softmax_attention_bench` measures the two public causal-cache entries:
append-and-attend and cached-only. It covers the registered D256 H24/KV4 and H16/KV2 geometries
with BF16, INT8-G64, FP8-E4M3FN-row256, NVFP4-G16, K8V4 and K4V2 KV storage (the last
with its exact window planes, one state slot per batch row). Production dispatch
receives the caller-visible execution envelope and owns prefill, decode/spec and work-partition
choices. `all` emits every storage mode as an independent row.

Append-and-attend accepts `--batch 1,2,4,8`; each ordinary `--context L` point gives every row the
same context and all `W` columns are valid. One exact mixed profile uses `--row-contexts`,
`--valid-columns`, and `--table-rows`, each with exactly `B` entries. Cached-only remains B=1.
The timed call consumes the whole batch once; metadata copies and graph capture remain outside the
interval. Uniform full-width profiles use the dense public contract; exact partial profiles use
device-resident valid extents. Q/K/V contain nonuniform finite values; initial cache rows are encoded
by the public KV append Op before timing. Reported useful bytes/FLOPs sum only valid row work.
`graph_nodes` counts the complete capture. `workspace_bytes` is the per-Op public capacity query
and `workspace_peak_bytes` is the observed peak; the arena is empty after each call. For short warm
Ops, `--execution graph --cache warm --graph-calls 32` captures 32 consecutive calls to reduce CPU
submission gaps. Reported times are normalized per Op, and the CSV records `graph_calls`. Repeated
append calls overwrite the same positions with identical values; this is a warm Op measurement,
not 32 speculative rounds. Cold measurements require one call per graph.

`--shared-pages N` (append entry) maps every row's first N logical pages to row 0's physical pages,
as the lanes that fork one cached prefix share it; N pages must lie inside every row's context. Against
the default distinct pages it shows how much of a shared prefix the batch reads only once.

`--envelope-max N` uses a fixed `[1,N]` execution envelope while actual contexts vary; N must
cover every visible row. The default uses the exact visible length. CSV rows record both bounds,
so broad Graph-envelope measurements can be distinguished from exact-length measurements.
`--fast-prompt` sets every envelope's fast prompt-kernel hint (INT8 and NVFP4 KV),
`--fast-prompt-pv8` also selects the 8-bit P×V forms (INT8, NVFP4, K8V4 and K4V2), and
`--split-workspace-mib N` sets the prompt split-workspace bound (default 256, as
`--prefill-split-workspace-mib`). `--decode-split64` selects the decode-split64 fast path's
schedule (INT8 KV: 64-key splits for 24-head single-column rows). In `infernix_bench`, the fast
paths qualified for the configuration (the artifact's kernels and KV format) run unless `--reproducible`, and `--fast-path NAME`
also runs a candidate path; `--no-fast-path NAME` leaves one selected path out (a leave-one-out arm of the default
route; a path not selected fails startup); the report records the paths that ran as `fast_paths`.

```bash
cmake --build build --parallel --target infernix_causal_softmax_attention_bench
./build/bench/infernix_causal_softmax_attention_bench \
  --entry append --geometry all --kv-dtype all --batch 1,2,4,8 \
  --tokens 1,2,4,8,16 --context 8192,32768,131072 --mapping fragmented \
  --execution graph --cache cold --warmup 10 --repeat 61
./build/bench/infernix_causal_softmax_attention_bench \
  --entry append --geometry all --kv-dtype all --batch 1 \
  --tokens 1024 --context 8192,32768,131072 --mapping fragmented \
  --execution eager --cache cold --warmup 10 --repeat 61
./build/bench/infernix_causal_softmax_attention_bench \
  --entry append --geometry d256-h16-kv2 --kv-dtype int8 \
  --batch 3 --tokens 6 --row-contexts 127,2047,63 \
  --valid-columns 6,3,0 --table-rows 2,0,1 \
  --execution graph --cache cold --warmup 10 --repeat 61
./build/bench/infernix_causal_softmax_attention_bench \
  --entry cached --geometry d256-h16-kv2 --kv-dtype int8 \
  --tokens 16 --context 8192 --execution graph --cache cold --profile
```

The report exposes separate QK/PV logical FLOPs, their full-public-Op-equivalent TFLOP/s,
`key_vector_bytes`/`value_vector_bytes`, and `physical_cache_bytes`. Persistent K+V bytes per D256
vector are 516 for FP8, 288 for NVFP4, 402 for K8V4 (258-byte K plus 144-byte V) and 196 for K4V2
(130-byte K plus 66-byte V); window reads of K4V2 are not counted.
`unique_kv_bytes` counts each visible persistent KV vector once; `unique_kv_gbps` divides it by
complete Op latency. Payload rates exclude repeated reads and do not measure DRAM bandwidth.
Logical FLOPs do not model private operand conversion, padding, or additional quantization work;
the benchmark therefore does not infer Tensor Core utilization from a storage-format label.

Use ordinary benchmark latency `t`, not profiler replay duration, for effective roofline fractions:
`unique_kv_bytes / (t * peak_bandwidth)` and
`(qk_flops / peak_qk_ops + pv_flops / peak_pv_ops) / t`, with consistent units and explicitly stated
hardware peaks. Current INT8 QK uses native INT8, FP8/K8V4 QK uses unit-scale MXFP8
(838 TFLOP/s at the RTX 5090 reference boost clock), and BF16/NVFP4 QK
and all PV use 16-bit Tensor Core throughput references. In particular, NVFP4 KV storage does not
imply native FP4 QK. These useful-work fractions differ from profiler pipeline activity and actual
DRAM traffic; use targeted profiling to explain the remaining gap.

`infernix_context_softmax_attention_bench` measures the public read-only context-plus-query contract
at Q32/KV8/D128 with BF16 context storage. `T` is a complete non-causal query block and `L` is its
external context length.

```bash
cmake --build build --parallel --target infernix_context_softmax_attention_bench
./build/bench/infernix_context_softmax_attention_bench \
  --tokens 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16 \
  --context 0,2048,8192,32768,131072,196608,262144 \
  --execution graph --cache cold --warmup 10 --repeat 61
```

`infernix_sliding_window_attention_bench` measures the public Q32/KV8/D128 symmetric sliding-window
contract over a 2048- or 4096-slot cyclic BF16-K/FP16-V cache and a complete non-causal query
block with nonzero represented K/V values. It reports the production route, key tile, split capacity,
merge warp count, Graph node count, workspace, and exact batch shape. `--envelope-max N` holds the
Graph resource envelope fixed while the actual context varies. `--graph-calls 32 --execution graph`
measures 32 public calls in one Graph and reports latency per call; this removes host submission
gaps from short warm-cache measurements. For a cold bundle, L2 is flushed once before the bundle,
so only its first call starts cold. Profiling uses one public call (`--graph-calls 1`).

```bash
cmake --build build --parallel --target infernix_sliding_window_attention_bench
./build/bench/infernix_sliding_window_attention_bench \
  --window 2048 --tokens 2,3,4,5,6,7,8,9,10,11,12,13,14,15,16 --batches 1,2,3,4,5,6,7,8 \
  --context 64,96,97,128,2047,2048,262144 \
  --execution graph --cache cold --warmup 10 --repeat 61
./build/bench/infernix_sliding_window_attention_bench \
  --window 4096 \
  --tokens 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16 \
  --batches 1 \
  --context 0,32,64,96,128,4095,4096,8192,262144 \
  --execution graph --cache cold --warmup 10 --repeat 61
```

`infernix_packed_softmax_attention_bench` measures both public dense Attention overloads: a uniform
plain-segment entry and a packed entry driven by cumulative segment lengths. Equal-length inputs
can compare both public entries; nonuniform inputs select only `packed`. Each row (and CSV line)
ends with `out_fnv1a`, the FNV-1a hash of the output after the timed calls: equal hashes in two
builds' rows are bit-identical outputs.

```bash
cmake --build build --parallel --target infernix_packed_softmax_attention_bench
./build/bench/infernix_packed_softmax_attention_bench \
  --entry both --segments 16 --length 256 \
  --execution graph --cache cold --warmup 10 --repeat 61
./build/bench/infernix_packed_softmax_attention_bench \
  --entry packed --segment-lengths 128,256,384,512 \
  --execution graph --cache cold --warmup 10 --repeat 61
```

`infernix_qsa_attention_bench` measures Qwen3.8-Flash-Next's public QSA attention (24/2 heads, D256,
a 4 x 128 indexer, budget 2048 in blocks of 4) for one row of W columns at the end of a C-token
context, in any KV storage:
- It reports the whole call (selection, attention, merge; for k4v2 also the Op's own append,
  with a zeroed exact window) and the selection alone, as two separate measurements. Their difference is
  not reported as the attention's time: the call's own selection can take another route (a bounded dense
  call skips it) or extent. A run in which no requested case could be measured exits with status 3.
- Every sample is a captured graph launched after an L2 flush.
- W = 1 is decode, 5 or 8 verification, and 86 or more columns the Tensor Core prompt route.

```bash
cmake --build build --parallel --target infernix_qsa_attention_bench
./build/bench/infernix_qsa_attention_bench --storage bf16,int8,fp8,nvfp4,k8v4,k4v2 \
  --contexts 8192,131072 --widths 1,5,8,256
```

For sparse MQA, add `--heads 16 --kv-heads 1`. This times `qsa_mqa_attention` with
precomputed IDs evenly spaced across each visible prefix, including the query's
position. The median includes the VQ append where applicable and excludes FP8
selection. Widths through 16 exercise split decode and wider calls exercise prompt
attention. The reported workspace capacity also covers narrower calls.
Use `--storage fp8-blocked` alone with the same head flags to time
`qsa_mqa_fp8_attention`. This reads interleaved 528-byte rows and uses the same
32 splits at all widths. The fixture writes the rows before timing.

`infernix_qsa_index_select_fp8_bench` times the FP8 selection of Mistral 5 Nano's sparse attention
(`qsa_index_select_fp8`): one row of W columns at the end of a C-token history, in a graph captured
for `--bound` tokens as a decode graph is. It prints cold and warm medians and a digest of the
selected ids. Two builds that select the same keys print the same digests.

```bash
./build/bench/infernix_qsa_index_select_fp8_bench --bound 160000 --contexts 2560,20000,160000 --widths 1,4,8
```

The bandwidth and FLOP fields are semantic useful-work models. They do not infer private scratch
traffic, launch decomposition, or selected implementation from kernel names; physical traffic and
instruction utilization require a profiler capture of the complete public call.

## KV cache append Op benchmark

`infernix_kv_cache_append_bench` unifies the two public append contracts without combining them in
one timed body. `--mode full` calls full D256 KV publication for KV4/KV2 and BF16, INT8-G64,
FP8-E4M3FN-row256, NVFP4-G16, K8V4 or K4V2 caches; the vector-quantized format appends with
one sequence's exact window, as the engine runs it. Its report keeps key/value vector bytes
separate for asymmetric storage profiles. `--mode prefix` calls device-count prefix publication for BF16
D128/KV8 paged caches or cyclic caches with `--cyclic-capacity 2048|4096`. `T` is the physical input
width and `C` is the actual device commit count. `--max-count N` selects the host envelope upper
bound (default T), independently of C. Each default measurement contains one public call;
`--graph-calls 32 --execution graph --cache warm` captures 32 calls and reports latency per call,
with the total Graph node count. A cold bundle flushes L2 only before its first call. Profiling
uses one public call.

```bash
cmake --build build --parallel --target infernix_kv_cache_append_bench
./build/bench/infernix_kv_cache_append_bench \
  --mode full --full-geometry all --kv-dtype all --tokens 1,2,4,8,16 \
  --context 128 --execution graph --cache cold --warmup 10 --repeat 61
./build/bench/infernix_kv_cache_append_bench \
  --mode prefix --tokens 1,2,4,8,16 --counts 0,1,2,4,8,16 \
  --layout all --execution graph --cache cold --warmup 10 --repeat 61
```

Prefix useful traffic is 8192 bytes per committed token, multiplied by the batch size. `C=0`
with a positive envelope still exercises device count handling and reports zero useful bytes.
`--max-count 0 --counts 0` produces no kernels and reports zero GPU time, as an eager call (an empty call has no graph).
A grid in which no point is admissible exits with status 3 and writes no CSV; the skipped combinations are listed.
`--kv-dtype` applies to `--mode full`/`all` only (prefix publication is BF16).

## Ragged-prefix preparation Op benchmark

`infernix_prepare_ragged_prefix_bench` measures the complete public gather/zero-fill operation,
including positions and counts. D=25600 is the DFlash2 feature vector; D=16384 covers existing
DFlash. `--counts full|one|ragged|zero` controls actual per-request prefixes. Zero prefixes still
write the full output tail and metadata. Each ordinary call has one kernel and zero scratch.

```bash
cmake --build build -j --target infernix_prepare_ragged_prefix_bench
./build/bench/infernix_prepare_ragged_prefix_bench \
  --rows 25600 --widths 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16 \
  --batches 1,2,3,4,5,6,7,8 --counts ragged --execution graph --cache cold
./build/bench/infernix_prepare_ragged_prefix_bench \
  --widths 1,8,16 --batches 1,8 --counts full --cache warm --graph-calls 32
```

CSV includes actual live columns, total Graph nodes, call count, scratch, logical useful bytes,
and per-call median/min/p95. Cold mode flushes 256 MiB before the timed interval; a bundle flushes
only before its first call. `--profile` captures one selected public call and requires one shape.

## Masked-block preparation Op benchmark

`infernix_prepare_masked_block_bench` measures the public exact I32 anchor/mask transform for every
registered `B=2..16`. Eager and graph modes call the same public contract; cold mode performs the
256 MiB L2 eviction before the timed interval.

```bash
cmake --build build --parallel --target infernix_prepare_masked_block_bench
./build/bench/infernix_prepare_masked_block_bench \
  --block-sizes 2,3,4,5,6,7,8,9,10,11,12,13,14,15,16 \
  --execution graph --cache both --warmup 20 --repeat 101
./build/bench/infernix_prepare_masked_block_bench \
  --block-sizes 16 --execution graph --cache cold --profile
```

Useful traffic is `(2+2B)*4` bytes: two device scalar reads and two complete I32 output writes.

## Q8 LinearSwiGLU Op benchmark

`infernix_q8_linear_swiglu_bench` measures the public Q8 LinearSwiGLU profiles:
`--problem companion` is `[12288,2048] -> [6144,T]`; `--problem dflash2` is
`[34816,5120] -> [17408,T]`. Every timed call uses production dispatch and writes only the fused
output. Workspace is queried for the requested interval before timing. Private candidate forcing
and the former composed control are removed from this retained tool.

`--execution eager` (default) times the complete public call; `--execution graph` captures that
call and times one replay. Every sample follows a 256 MiB L2 flush. CSV records execution mode,
workspace, and Graph node count; the header records GPU and CUDA runtime. Reported work rates use
the logical weight/input/output bytes and the two projections' mathematical FLOPs. `--profile`
warms up and flushes before enabling CUDA profiling for exactly one complete Op call.

```bash
cmake --build build -j --target infernix_q8_linear_swiglu_bench
./build/bench/infernix_q8_linear_swiglu_bench \
  --problem dflash2 --t-sweep 1,8,16,32,40,41,51,52,63,64,65,80,81,88,89,96,97,128,1024 \
  --execution graph --warmup 8 --repeat 60 \
  --csv-out profiles/bench/q8_linear_swiglu.csv
./build/bench/infernix_q8_linear_swiglu_bench \
  --problem dflash2 --profile --t-sweep 128
```

## Q4 LinearSwiGLU Op benchmark

`infernix_q4_linear_swiglu_bench` measures the public Q4 `[34816,5120] -> [17408,T]` profile and
queries workspace capacity for the requested aggregate interval. `--routes fast` passes
`LinearRoutes::Q4W4A8`, the q4-w4a8 fast path (int8 per-token activations, from T = 256, its
quantization included in each sample); alternating `--routes exact` and `--routes fast` runs over
the prefill widths are the sweep that sets the route's column threshold.

```bash
cmake --build build --parallel --target infernix_q4_linear_swiglu_bench
./build/bench/infernix_q4_linear_swiglu_bench \
  --t-sweep 1,2,4,8,16,24,32,40,48 --warmup 10 --repeat 50
./build/bench/infernix_q4_linear_swiglu_bench \
  --routes fast --t-sweep 128,192,255,256,320,384,512,1024,2048,4096,8192 --warmup 10 --repeat 50
```

## NVFP4 LinearSwiGLU Op benchmark

`infernix_nvfp4_linear_swiglu_bench` measures the public NVFP4
`[34816,5120] -> [17408,T]` profile. Each sample measures the complete production-dispatched call,
including activation quantization and caller-owned workspace when required. The fused epilogue
consumes FP32 gate/up accumulators and writes only the final BF16 output.

```bash
cmake --build build --parallel --target infernix_nvfp4_linear_swiglu_bench
./build/bench/infernix_nvfp4_linear_swiglu_bench \
  --policy a4 --t-sweep 5,48,49,56,64,65,96,97,128,256,1024 \
  --warmup 10 --repeat 50
```

## FP8 LinearSwiGLU Op benchmark

`infernix_fp8_linear_swiglu_bench` measures the public row-scaled FP8 `[34816,5120] ->
[17408,T]` profile. `--policy a8` measures the production resolver, including caller-owned
activation workspace and the fused SwiGLU output; `--policy a16` measures the public A16 form.
The Tensor Core percentage uses the RTX 5090 dense MXFP8/FP32-accumulate reference of 838 TFLOP/s
only for extents that the production resolver sends to A8.

```bash
cmake --build build --parallel --target infernix_fp8_linear_swiglu_bench
./build/bench/infernix_fp8_linear_swiglu_bench \
  --policy a8 \
  --t-sweep 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,24,32,40,48,1024 \
  --warmup 5 --repeat 30
```

## Q5 LinearAdd Op benchmark

`infernix_q5_linear_add_bench` measures the public Q5 `[5120,6144]` and `[5120,17408]`
LinearAdd profiles. Every cold-cache sample is one production-dispatched public call, with the
workspace capacity queried for the requested interval. `--policy invariant` measures the
column-invariant route (the default route's decode and verification; `a16`, the default, is
batched-decode's), and `--routes q5-ksplit` passes `LinearRoutes::Q5KSplit` (the unqualified
`q5-ksplit-mma` fast path: eight K warps, pairwise reduction). The header line reports the
groupwise sliced-K shape switch (`INFERNIX_TMP_GW_SHAPE`, from `temporary_switches::describe()`); the Q4 LinearSwiGLU, GDN and
attention input benches report them too and take `--policy invariant` (`--q4q5-policy invariant`
for the input projections).

```bash
cmake --build build --parallel --target infernix_q5_linear_add_bench
./build/bench/infernix_q5_linear_add_bench \
  --k 6144 --t-sweep 1,2,4,8,16,24,32,48,49,56,64,192,193 --warmup 10 --repeat 50
./build/bench/infernix_q5_linear_add_bench \
  --k 17408 --t-sweep 1,2,4,8,16,24,32,48,49,56,64,192,193 --warmup 10 --repeat 50
./build/bench/infernix_q5_linear_add_bench \
  --k 17408 --policy invariant --routes q5-ksplit --execution graph \
  --t-sweep 1,2,3,4,5,8,9,16,17,24,32,48 --warmup 10 --repeat 50
```

## BF16 LinearAdd Op benchmark

`infernix_bf16_linear_add_bench` measures the contiguous BF16 `[5120,6144]` projection with its
in-place BF16 residual epilogue. Each production sample measures one complete public call after
restoring the residual outside the timed region and flushing L2.
Effective bandwidth counts the weight once, the activation once, and
the residual read plus write; its `READ_%` and `TC_%` use the benchmark's explicit RTX 5090 BF16
references.

```bash
cmake --build build --parallel --target infernix_bf16_linear_add_bench
./build/bench/infernix_bf16_linear_add_bench \
  --sweep 1:128:1 --route production --warmup 10 --repeat 50 \
  --csv-out profiles/bench/bf16_linear_add_t1_128.csv
./build/bench/infernix_bf16_linear_add_bench \
  --t-sweep 1024,1536,2048 --route production --warmup 10 --repeat 50
./build/bench/infernix_bf16_linear_add_bench \
  --t-sweep 1024 --route production --profile
```

## Q8 LinearAdd Op benchmark

`infernix_q8_linear_add_bench` measures the Q8 `[2048,4096]` and `[2048,6144]` projections with their
BF16 residual epilogue. Production updates the residual in place and uses no workspace. Use
`--production-only` for public evidence; every cold-cache sample follows a 256 MiB L2 flush.

```bash
cmake --build build --parallel --target infernix_q8_linear_add_bench
./build/bench/infernix_q8_linear_add_bench \
  --k 4096 --production-only \
  --t-sweep 1,2,4,8,16,32,48,64,96,128 --warmup 10 --repeat 50
./build/bench/infernix_q8_linear_add_bench \
  --k 6144 --production-only \
  --t-sweep 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,32,33,64,65,96,128,256,640,641,896,960,1024,1280,2048 \
  --warmup 10 --repeat 50 --csv-out profiles/bench/q8_linear_add.csv
./build/bench/infernix_q8_linear_add_bench \
  --production-only --t-sweep "$(seq -s, 1 2048)" \
  --warmup 3 --repeat 15 --csv-out profiles/bench/q8_linear_add_all_t.csv
./build/bench/infernix_q8_linear_add_bench \
  --profile --production-only --t-sweep 1024
```

## FP8 LinearAdd Op benchmark

`infernix_fp8_linear_add_bench` measures the two public row-scaled FP8 LinearAdd registrations,
including activation quantization, caller-owned workspace, contraction, residual read, and final
in-place BF16 write. `--policy a8` follows the independent production resolver of the selected
semantic Op: `[5120,6144]` uses A16 below `T=22`, while `[5120,17408]` uses A16 below `T=25`; larger
extents use FP8/FP32-accumulate Tensor Core contraction. `TC_%` is reported only when that A8 route
actually executes, against the RTX 5090 unit-scale MXFP8/FP32-accumulate 838 TFLOP/s reference.

```bash
cmake --build build --parallel --target infernix_fp8_linear_add_bench
./build/bench/infernix_fp8_linear_add_bench \
  --k 6144 --policy a8 --t-sweep 1,2,4,8,16,20,21,22,32,48,1024 \
  --warmup 5 --repeat 30
./build/bench/infernix_fp8_linear_add_bench \
  --k 17408 --policy a8 --t-sweep 1,2,4,8,16,24,25,32,48,1024 \
  --warmup 5 --repeat 30
```

## Attention input-projection Op benchmark

`infernix_attn_input_proj_bench` measures every registered public `attn_input_proj()` weight/shape
contract: the 27B two-parent Q4/Q5 projection; the 35B Q8 Q/K/gate/V and companion Q/K/V
projections; the DFlash2 Q8 `[6144,5120]` Q/K/V projection; and the 27B BF16, NVFP4, and FP8
single-parent Q/K/gate/V projections. Fixture packing and public workspace capacity queries happen
before timing. Every sample and profiler range contains exactly one public Op call, so production
owns format-specific dispatch and launch decomposition.
`--execution eager` (default) times the public call; `--execution graph` captures that call and
times one replay. Profiling follows the same selection. CSV and terminal rows identify execution
mode and captured node count; the terminal header records the GPU and CUDA runtime. Cold samples
flush 256 MiB before the complete Op; warm samples reuse the same buffers.

Q4/Q5 and FP8 target fixtures initialize nonuniform valid signed codes, stored scales and BF16
activations. `workspace_bytes` is the exact query for the displayed T, `workspace_peak_bytes` is
the arena peak observed during the public call/capture, and `workspace_capacity_bytes` is the
allocation reserved for the entire requested sweep. Logical GB/s counts semantic tensor/weight
bytes; it is not a measured DRAM utilization percentage.

```bash
cmake --build build -j --target infernix_attn_input_proj_bench
./build/bench/infernix_attn_input_proj_bench \
  --format all --tokens 1,2,4,8,12,16,32,64,128,256,512,1024 \
  --cache cold --warmup 10 --repeat 50 \
  --csv-out profiles/bench/attn_input_proj.csv
./build/bench/infernix_attn_input_proj_bench \
  --format nvfp4 --nvfp4-policy a4 --tokens 1024 \
  --cache cold --warmup 10 --profile
./build/bench/infernix_attn_input_proj_bench \
  --format fp8 --fp8-policy a8 --tokens 1,5,32,64,65,96,128 \
  --cache cold --warmup 10 --repeat 50
./build/bench/infernix_attn_input_proj_bench \
  --format q8-dflash2-qkv --tokens 8,16,32,53,54,64,65,96,128,1024 \
  --execution graph --cache cold --warmup 10 --repeat 50
```

The stateful GDN projection/convolution/snapshot contract remains in its own public Op benchmark;
it is not a mode of Attention input projection. End-to-end target measurement uses `infernix_bench`.

## 35B sparse-MoE dFlash benchmark

`infernix_sparse_moe_bench` measures the complete routed-plus-shared post-mixer Op for the 35B Text
Q4+Q5/Q6 profiles and the MTP Q8+Q8 profile. It is a long-lived public Op benchmark: fixture setup
uses `sparse_moe_workspace_capacity_bytes()`, and every eager or captured measurement calls only
`infernix::ops::sparse_moe()`. Production dispatch exclusively owns decode, Small-T, prefill,
workspace views, launch decomposition, and schedule selection.

CUDA Graph replay is the default and authoritative execution mode. The benchmark eagerly
materializes the public call, captures it with stable tensor and workspace addresses, instantiates
the graph, and primes one replay before configured warmup. Timing-enabled external event nodes
surround the captured public call, so `graph_replay` reports the complete device-side SparseMoe
body while excluding fixture reset, L2 eviction, graph capture/instantiation/prime, host launch,
and host synchronization. `eager` uses the same public-call lambda and is only a comparison mode.

```bash
cmake --build build --parallel --target infernix_sparse_moe_bench
./build/bench/infernix_sparse_moe_bench \
  --codec q4-q5 --tokens 1 --execution graph --cache both \
  --distribution trace-like --warmup 20 --repeat 200
./build/bench/infernix_sparse_moe_bench \
  --codec q4-q5 --sweep 1:128:1 --execution graph --cache cold \
  --distribution trace-like --warmup 5 --repeat 50 \
  --csv-out profiles/bench/sparse_moe_public_graph.csv
```

Each cold sample flushes 256 MiB before the timed interval. `trace-like` is the primary
single-sequence verification distribution; `independent` and `same` bound zero and complete expert
overlap. `--execution eager|graph|both` and `--cache cold|warm|both` change only the harness around
the same public call. The CSV `timed_scope` is `full_sparse_moe_device_body`; it contains no private
route, candidate, grid, block, or launch-count fields.

`unique_weight_gbps` counts the router, shared weights, and each selected expert's encoded weights
once, so it is a distribution-aware useful-traffic lower bound rather than measured DRAM traffic.
Its peak percentage uses the device's theoretical DDR bandwidth. `logical_tflops` counts the
router plus eight routed and one shared gate/up and down matrix products.

## Q8 context K/V LinearPair benchmark

`infernix_linear_pair_bench` measures one public `linear_pair()` call over exact adjacent Q8
`[1024,K]` K/V row views of a `[6144,K]` QKV parent, for the registered `K=2048` and `K=5120`
geometries. It uses cold-cache eager execution or CUDA Graph replay, accepts an arbitrary token
list or sweep, and reports route-neutral effective bandwidth, logical FLOP/s, and calculated T=1
linear extrapolation.

```bash
cmake --build build -j --target infernix_linear_pair_bench
./build/bench/infernix_linear_pair_bench \
  --k 2048 --sweep 1:128:1 --execution graph --warmup 5 --repeat 30
./build/bench/infernix_linear_pair_bench \
  --k 5120 --tokens 8,16,24,32,40,48,56,64 --execution graph --warmup 5 --repeat 30
./build/bench/infernix_linear_pair_bench \
  --k 5120 --tokens 128,1024,2048 --execution eager --warmup 5 --repeat 30
```

## Five-layer context K/V materialization benchmark

`infernix_context_kv_materialize_bench` measures the complete capacity-2048 DFlash2 context-cache
state transition over `W=1..16,B=1..8` and single-request prefill `W=1..2048`. It calls the public
Op with five independent `[6144,5120]` QKV-parent K/V row views and caller-owned workspace.
CSV rows report physical geometry, count envelope, whole-Op latency, Graph nodes, and the public
workspace bound and actual arena peak. Every timed sample follows a 256 MiB cache flush; setup and input transfers are
outside the measurement. Zero-count rows verify an empty Graph and report latency as `nan`
(not applicable). `--counts full|one|ragged|zero` selects the device prefixes and their host
envelope. Widths above 16 are measured only for B=1. These are Op measurements, not Engine results.

```bash
cmake --build build -j --target infernix_context_kv_materialize_bench
./build/bench/infernix_context_kv_materialize_bench \
  --widths 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16 \
  --batches 1,2,3,4,5,6,7,8 --counts full --execution graph --warmup 8 --repeat 60
./build/bench/infernix_context_kv_materialize_bench \
  --widths 8,16,128,2048 --batches 1,8 --counts one --warmup 8 --repeat 60
./build/bench/infernix_context_kv_materialize_bench \
  --widths 17,85,86,128,512,1024,2048 --batches 1 --warmup 8 --repeat 60
```

## MTP exact-transform benchmark

`infernix_mtp_pack_bench` calls the public bit-exact pack or attention-split Op once per point:

```bash
cmake --build build --parallel --target infernix_mtp_pack_bench
./build/bench/infernix_mtp_pack_bench --op pack --d 5120 --tokens 1,2,3,4,5,6,48
./build/bench/infernix_mtp_pack_bench --op split --tokens 1,2,3,4,5,6,48
```

## Model MTP round benchmark

`infernix_qwen3_5_mtp_round_bench` measures the native MTP proposal and verification round. It
constructs the same v3 ModelInstance used by Engine, prepares a fixed token seed, and drives the
production Program's decode/commit schedule. It reports round latency and licensed-token counts:

```bash
cmake --build build --parallel --target infernix_qwen3_5_mtp_round_bench
./build/bench/infernix_qwen3_5_mtp_round_bench \
  --artifact out/qwen3_6_27b.ninfer
```

## 35B complete DFlash round benchmark

`infernix_qwen3_5_dflash_round_bench` drives the production Program through consecutive
steady DFlash rounds. A measured round includes the previous confirmed feature-to-context append,
the six-layer proposal, target verify/accept, and host publication. It reports GPU and wall latency,
real acceptance, per-position acceptance, mean licensed length, and published tokens/s:

```bash
cmake --build build --parallel \
  --target infernix_qwen3_5_dflash_round_bench
./build/bench/infernix_qwen3_5_dflash_round_bench \
  --artifact out/qwen3_6_35b_a3b.ninfer \
  --context 4096 --draft-tokens 15 --proposal-head optimized
```

Run separate invocations for `K=1..15`, `full|optimized`, representative contexts, and
`--no-cuda-graph`. This complete-round benchmark measures the DFlash model's actual greedy
acceptance. Transaction correctness is covered by the state and Engine tests.

## Token-decision Op benchmarks

The G1 benchmark calls public `argmax` for the Qwen3.6-35B full physical vocabulary with 248077
valid rows through `C=128`, and for the 131072-row shortlist through `C=120`. With no arguments it
covers every B=1 full-vocabulary width, both T1 routes, and both aggregate maxima:

```bash
cmake --build build --parallel --target infernix_argmax_bench infernix_sampling_select_bench
./build/bench/infernix_argmax_bench
./build/bench/infernix_argmax_bench --shape full --cols 128
./build/bench/infernix_argmax_bench --shape shortlist --cols 120
```

The G2/G3/G4 benchmark uses physical rows 248320 and valid token domain 248077. G2 covers optional
occurrence counts and batched sampling at `B=1,2,4,8`; G3 covers one-hot MTP windows `K=1..5`.
With no arguments it runs the G2/G3 greedy/stochastic matrix. G4 covers DFlash2 sparse-q acceptance
with `K=1..15`, 16 proposal candidates, `P=0..K`, and `B=1..8`. `--drafts` defaults to the
checkpoint recommendation of seven; the default extent is the selected K.

G4 reports the raw-greedy/general route, Graph node count, caller workspace, and whole-Op timings.
A 256 MiB flush precedes each timed Graph; setup and input transfers are outside the measurement.
`--graph-calls N` bundles N calls and reports time divided by N, so later calls reuse cache.
`--mixed` cycles raw greedy, penalty-bearing greedy, and stochastic requests; `--general` selects
the conservative general envelope even for greedy inputs. `--reject-at J` changes one proposal to
exercise rejection; `--extent 0` checks the bonus-only case. These DFlash2 measurements do not
measure Engine inference.

```bash
./build/bench/infernix_sampling_select_bench --matrix
# Nano, one row, K=1/2/3/7. Compare Gumbel and rejection after filtering
# the same FP32 target logits to 128 or 262144 active IDs. Draw cost only.
./build/bench/infernix_sampling_select_bench --vocabulary-rejection
./build/bench/infernix_sampling_select_bench --sample --batch 8 --mode stochastic --top-k 20
./build/bench/infernix_sampling_select_bench --mtp --mode stochastic --mtp-k 5 --top-k 20
./build/bench/infernix_sampling_select_bench \
  --dflash2 --drafts 15 --batch 8 --mode greedy --graph-calls 32 --warmup 8 --repeat 60
./build/bench/infernix_sampling_select_bench \
  --dflash2 --drafts 15 --batch 8 --mode stochastic --top-k 20 --warmup 8 --repeat 60
./build/bench/infernix_sampling_select_bench \
  --dflash2 --drafts 7 --batch 8 --mode stochastic --mixed --extent 3
./build/bench/infernix_sampling_select_bench \
  --dflash2 --drafts 15 --batch 8 --mode stochastic --no-counts --reject-at 7
```

## 35B dFlash causal Attention qualification

The public causal benchmark covers exact verify widths `W=1..16`, all five KV types, and the
append-and-attend and already-cached entries for the D256 H16/KV2 geometry. Batched target
qualification uses the append entry:

```bash
./build/bench/infernix_causal_softmax_attention_bench \
  --entry append --geometry d256-h16-kv2 --kv-dtype bf16 \
  --batch 1,2,4,8 \
  --tokens 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16 \
  --context 128,1024,8192 --execution graph --cache cold
./build/bench/infernix_causal_softmax_attention_bench \
  --entry cached --geometry d256-h16-kv2 --kv-dtype int8 \
  --tokens 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16 \
  --context 128,1024,8192 --execution graph --cache cold
```

The former `attention_layer` executable composed multiple implementation-level stages and exposed
private route controls, so it is not retained as a public Op benchmark. Complete mixer and target
effects are measured through the public Engine benchmark or the target round benchmarks.

## Pointwise Op benchmarks

The Section 5 benchmarks cover the complete Qwen3.6-35B pointwise matrix. Default invocation runs
all registered small, established, maximum-video, and maximum-image shapes. `--control` preserves
the selected kernel topology and payload while replacing the mathematical operation with minimal
bitwise work:

```bash
cmake --build build --parallel --target \
  infernix_residual_add_bench infernix_sigmoid_mul_bench \
  infernix_gelu_bench infernix_add_bias_bench

./build/bench/infernix_residual_add_bench [--patches P] [--control]
./build/bench/infernix_sigmoid_mul_bench \
  [--tokens T[,T...]] [--control | --candidate-block B]
./build/bench/infernix_position_bench \
  [--tokens T[,T...]] [--candidate-block B] [--cold-graph] [--warmup N] [--repeat N]
./build/bench/infernix_gelu_bench [--mode tanh|exact --columns C] [--control]
./build/bench/infernix_add_bias_bench [--d D --columns C] [--control]
```

Aligned registered shapes use 16-byte BF16 packs: GELU in the cache-sized regime, selecting its
BF16x2 streaming route for larger Vision items; AddBias as one stream of packs over the whole tensor
at every size (its control mirrors that). Odd or unaligned repository-internal test shapes exercise
the scalar fallbacks.

## Causal conv1d SiLU Op benchmark

`infernix_causal_conv1d_silu_bench` times one public entry per invocation. `--tokens` takes a list, so
a route decision comes from one process rather than a series of them. `--cache` defaults to warm;
pass `--cache cold` for the state route decisions are made in.

```bash
./build/bench/infernix_causal_conv1d_silu_bench --split --cache cold --channels 8192 --tokens 1,2,7,15,16,17,24,32,33,64,65
./build/bench/infernix_causal_conv1d_silu_bench --split --cache cold --channels 10240 --tokens 1024,4096,8192
```

`--split` selects the split-output entry. Its partition follows the channel extent, because those
are the row profiles the entry admits: `--channels 8192` gives (2048, 2048, 4096) and
`--channels 10240` gives (2048, 2048, 6144).

`--legacy-stage` times the stage the split entry replaced - one packed convolution into a `[C,T]`
plane followed by three `extract_bf16_columns` - so the two can be compared under one set of
timing conditions. It is a decision benchmark and is meant to be removed once that decision is
closed.

```bash
./build/bench/infernix_causal_conv1d_silu_bench --legacy-stage --split --cache cold --channels 8192 --tokens 1024,8192
```

## Chat-template render benchmark

`infernix_chat_template_render_bench` (CPU only) times chat-template rendering over synthetic agent
histories: a leading System turn, the task, then assistant turns with reasoning that call one or two
of twelve tools, their results, and an occasional answer with a new user request, ending with a tool
result. Each template is compiled once. Per history size it reports the median of `--repeats`
renders (after one warm-up) of one Jinja render of the request's template context, of one whole
`CompiledChatTemplate::render` request (the prompt render plus the boundary probes a request
performs), of a deep copy of the context, and of a template that reads nothing (binding the context
alone). `--dump DIR` writes every render's complete output - text, literal spans, input regions and
boundary mappings, and for requests the message, cache and rewrite boundaries - for the timed
requests and for twelve request variants (thinking, effort, kwargs, continuation, next-turn history,
late System turn), so two builds can be compared byte for byte:

```bash
cmake --build build --parallel --target infernix_chat_template_render_bench
./build/bench/infernix_chat_template_render_bench \
  --template qwen3_8=tools/chat_templates/qwen3_8.jinja --sizes 100,300,1000,1600 --repeats 7 \
  --dump /tmp/renders
```

Without `--template` it renders `tools/chat_templates/qwen3_6.jinja` and `qwen3_8.jinja`.

## Reports

Table, JSON, and CSV reports identify the architecture, model instance, artifact, Engine configuration,
load summary, memory capacity, KV payload, workspace peak, phase throughput, and speculative
statistics. JSON schema version 33 records the public value objects directly:

- `config`: constraint type, source/file, literal choices and mixed-request selection, alongside execution settings;
- `load`: architecture, public name, actual formats, prefill signature, load/upload time,
  file/H2D/staging bytes and Device/Host object counts;
- `memory`: weights/sequence/unified-workspace arenas, the optional non-additive Vision layout,
  planned context, KV storage, CUDA Graph allowance, and KV payload;
- `repetition_wall_seconds`: each concurrent repetition's submit-to-completion interval;
- each request sample's `timings`: prepare, Vision, prefill, decode, and total seconds;
- each request sample's `constraint`: committed completion/branch, compilation cache access, CPU
preparation/mask/matcher seconds, evaluated positions and mask upload bytes; `null` without a constraint;
- `constraint_draft_wait_exposed_seconds`: the sample's exposure to draft-ready wait; shared batch
exposure must not be summed across requests, and CPU constraint work must not be added to wall time;
- each request sample's `speculative`: window, rounds, drafted/accepted tokens, fallbacks, separate
  ngram rounds/drafted/accepted tokens, per-position
acceptance, and (MTP on Qwen3.5-family models) `rounds_by_draft_length`, the all-neural rounds per
draft length, which `--draft-tokens auto` (the `adaptive-mtp` fast path) spreads over 1..5.

Each test reports `workspace_peak_bytes` from the planned phase markers, including CUDA Graph
replay, and `workspace_allocator_peak_bytes` from host-side arena allocation activity. These are
intentionally separate: replay reuses captured addresses without advancing the host allocator.

`reps` contains request samples in repetition-major order, with explicit `repetition` and `row`.
`output_tok_s` divides each repetition's actual outputs by its wall time.
`decode_output_tok_s` counts actual outputs after the first token, allowing early grammar EOS, over
the Program's decode time (each round's decode and commit calls; reports before 2026-11-01 left the
commits out, up to ~4 % higher on speculative routes).
`decode_engine_tok_s` uses the Program's speculative round statistics, so it also describes work performed by a final partially
committed speculative round. Reports also contain the command and machine information needed to
interpret a local measurement.

Raw reports and profiler captures remain local under `profiles/bench`, `profiles/ncu`, and
`profiles/nsys`.
