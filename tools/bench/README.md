# tools/bench

Maintainer orchestration for the public `infernix_bench` throughput tool, serving corpus/concurrency
runners, and the external Serve TTFT client. Correctness is owned by the affected suites under
[`tests/`](../../tests/README.md).

Owned server runs record shutdown separately in `*.shutdown.jsonl`. Unexpected prior exit,
failed signalling or forced termination leaves the measurements for diagnosis and disqualifies
the arm. The serial corpus also checks the selected CUDA ordinal, physical GPU UUID, driver,
runtime and server profile before pooling rows, including when resuming a completed directory.
Keep the server logs and shutdown receipts with the results. Use a separate directory per GPU.

## External Serve TTFT

[`ttft/README.md`](ttft/README.md) defines the black-box latency benchmark. The measurement runner
uses frozen text/media requests and public streaming protocols without calling Engine. A separate
controller manages the fixed Qwen3.8-27B NVFP4/FP8 Serve profiles and fresh-process isolation.

```bash
python3 tools/bench/run_serve_ttft_campaign.py --campaign resource --samples 5
```

The controller chooses the profile, starts and stops Serve for every sample, runs the external
client, stages the NVFP4 artifact once in `/dev/shm`, stores raw/progress/Serve artifacts below
`profiles/bench/ttft/`, records structured per-request Serve diagnostics, and writes Markdown,
JSON, and CSV summaries. The case catalog, exact profiles, TTFT boundary, and fixture qualification
are documented in the dedicated README. The controller reserves its (new or empty) output directory before
staging, stages the entry and every continuation part its directory declares, kills a runner still alive after
`--case-timeout-seconds` (default 4 h), and excludes attempts it recorded in `failures.json` from the report's
statistics (their artifacts stay as diagnostics).

## Interleaved A/B of switches and fast paths

`abba.py` times `infernix_bench` arms that differ by `INFERNIX_TMP_*` switches, `--fast-path`
candidates, options or binaries, one fresh process per sample, in interleaved blocks (A B, B A, or a
rotation for more arms). It discards a warm-up process, adds a noise arm (the control again), varies
the prompt per block with `--corpus-offset` when the arm file lists offsets, and drops any sample
whose startup evidence is wrong: an arm's switch missing from the `temporary switches` record, a
requested fast path (an exact name in the report's list) or n-gram residency the report does not show, a PCIe link probe below `--min-link-gbs` (default 20, checked against the engine's logged link line; given explicitly, also against the report's machine
probe when the log has none, and a sample with neither reading is dropped), a corpus offset other than
its block's, a CPU expert team rate off the median of the samples still standing, or a report whose PCIe link width is not the one the run is guarded
to. (The probe and the rate are read from the `[engine]` lines `infernix_bench` writes to stderr,
which include the Engine's debug diagnostics; the width is read from the report's own machine probe.)
Per metric and arm it reports the pairs better, worse and tied, the mean paired difference, the median
and worst paired ratio, the ratio of pooled means and an exact Wilcoxon signed-rank p-value with Holm's
correction over the metric's arms. The noise arm is tested by itself and takes no share of that correction.
Pairs that all agree give p = 2 / 2^pairs, times the number of arms, so 6 blocks resolve one arm at best and the
default 8 up to six; use an even number, which balances drift. When the pairs are too few for any outcome to be
significant (too few blocks, or samples dropped), the run warns before it starts, the report opens with it and
the arm's verdict is "undecidable", which is no evidence that the arms are equal. The verdict's direction is the signed-rank test's, not the pooled mean's, and a ratio is `n/a`
when a control is zero or negative in some pair (the signed replay metrics). A resolved difference in the
noise arm marks the whole run noisy; a noise arm with no valid pair is reported as not measured. A run with
no usable pair of any arm still writes its report and `summary.json` but exits 5. `summary.json` lists every
sample and whether it was accepted. The arm file format is in the script's docstring.

`--expect-width N` (or `"expect_width": N` in the arm file) guards the PCIe link *width*, which the
bandwidth probe cannot see: a card in an x8 slot is a different experiment from the same card in x16
and still reads a plausible 28.9 GB/s at gen5. The discarded warm-up's report must show that width, or
the run exits 4 before any measured block starts; every sample's own probe is then checked against it.
Without an explicit width, a run's width is the one its reports mostly record, and a sample that
disagrees — the card moved, or the link retrained, between blocks — is dropped instead of paired.
`report.md` and `summary.json` name the link the run was made on and any report that carried no probe.

For exact changes below about 1 %, which sit inside run-to-run drift, the TEMPORARY replay bench
(`INFERNIX_TMP_REPLAY_BENCH=<warm rounds>` in the common `env`) replays one greedy request the same way
in every process. The expert cache freezes after the warm rounds (start it from `--expert-state` and use
0 to freeze at once), and Flash-Next's MTP width cost keeps its prior, so every arm runs the same rounds
with the same hits and misses. The metric `replay_ms_per_round` (lower is better) is the decode rounds'
device time less the CPU waits inside them, per round, read from each process's log; `replay_device_ms`,
`replay_wait_ms` and `replay_less_waits_ms` are the totals. It measures GPU work only: changes to the
CPU expert leg, acceptance or the cache policy need the ordinary metrics.

```bash
python3 tools/bench/abba.py arms.json --out profiles/bench/abba/<name>
python3 tools/bench/abba.py arms.json --out profiles/bench/abba/<name> --expect-width 16
```

## Cross-run report join

`join_reports.py` reads stored `infernix_bench` JSON reports from several runs and prints the same
arm's metric beside itself in every group, so one table answers "what did the wider link buy?" or
"what did this build change?". It reads a run script's `<run>/report/<arm>.json` layout and an
`abba.py --out` directory (whose `b<block>-<position>-<arm>` tags fold back to the arm name, so the
blocks of one arm pool, at any block number; only the samples that directory's `summary.json` accepted are
joined, `--include-rejected` joins the rest, and a directory of tagged reports with no `summary.json` is refused
unless `--include-rejected` makes it a noted partial view). A report whose shape or numbers cannot be joined (a
non-object test row, NaN, one metric twice for a test) is named and skipped; one directory cannot be joined under
two labels. A positional ROOT makes its subdirectories the runs in sorted order; repeated
`--run LABEL=DIR` is the explicit form and wins. `--group-by link` (default) places every report on the
PCIe gen/width its own probe recorded, narrowest first, so a ratio reads as the better link over the
worse one; `--group-by run` groups by run and lists the link without enforcing it. `--metric`
(repeatable) selects metrics; duration metrics such as `load_seconds` are read as lower is better
unless `--higher-is-better` says otherwise.

What makes a ratio defensible, and what the output says when each applies:

* a report whose probe recorded no `pcie_width` cannot be placed on the link axis: it is dropped and
  counted;
* a run whose reports disagree on width (the card moved, or the link retrained, mid-run) is dropped
  whole unless `--allow-mixed-link` says the split is what you meant to measure;
* every field that differs between the runs — GPU, driver, KV dtype, context, repetitions, fast paths,
  temporary switches and the rest — is listed beside the tables; a field that varies between arms inside
  a run is compared for each arm and concurrency two runs share, and the line names those arms; the
  per-run paths (expert state, corpus offset) are not compared;
* a PCIe generation change at constant width counts as a mixed link, like a width change;
* arms that are not measurements (`warmup`, `000_*`, overridable with `--exclude`) are left out;
* `h2d_gbps` and `ram_read_gbps` print as the link's own numbers in their own section, because that is
  what a width claim rests on (`--no-probes` omits them), and their ratios divide by `--base`;
* a metric named with `--metric` that no report holds is listed, and a join that finds none of its
  metrics exits 1.

Per metric, key and group it shows `n`, the mean of the joined reports and the spread across them (a
group with one report can only offer that report's own repetition stddev). Nothing here is paired —
separate processes share no block — so the table places runs side by side and a small difference stays
`abba.py`'s question. `--out` writes `join.md`, `join.csv` and `join.json`.

```bash
python3 tools/bench/join_reports.py profiles/bench/<root> --out profiles/bench/<root>/join
python3 tools/bench/join_reports.py \
  --run x8=profiles/bench/<root>/<x8 run> --run x16=profiles/bench/<root>/<x16 run> \
  --metric decode_output_tok_s --metric prefill_tok_s
```

## Basalt parity runs

`basalt_parity.py` runs Basalt's own workload through `infernix_bench`, one fresh process per
measurement with no warm-up, as `basalt-bench --community` does (one discarded process goes first).
`--suite community` reads Basalt's `data/bench` fixtures as data: conv and prose (1,200 tokens, T 0.6,
top-p 0.95, top-k 20), struct (8,192 tokens, greedy), each ending at EOS, and 16K / 64K prefills of
Basalt's filler construction. It reports per-fixture decode tok/s and tokens per round, Basalt's
token-weighted `decode_tps`, and the prefill rates, beside Basalt's published row. `--suite chart` runs
giveen's chart protocol (16K-256K cold prompts, 256 output tokens, greedy and T 1.0, 262,144 max
context). The arms are plain, `mtp`, `mtp-copies` (n-gram copies at min match 4) and `dflash2`, each sampled request over `--seeds` seeds; the `--route-trace-arm` writes a route
trace per decode fixture for the cache-policy replays. The machines and quantizations differ, so the
figures place Infernix beside Basalt rather than decide a winner.

```bash
python3 tools/bench/basalt_parity.py --bench build/bench/infernix_bench --model <Dense8 artifact> \
  --ngram-volume <volume> --fixtures <basalt>/data/bench --out profiles/bench/basalt --suite both
```

## Corpus baker

`infernix_bench` benchmarks prefill at an exact length by slicing the first `P` token ids of a
committed corpus, so the corpus must be real, in-distribution text (not random tokens) and at
least as long as the largest prefill you want to run. `make_bench_corpus.py` bakes that corpus
offline with a local Hugging Face Qwen3.6 tokenizer.

Outputs (committed):

```text
bench/fixtures/bench_corpus.ids            whitespace-separated decimal token ids (exactly --tokens)
bench/fixtures/bench_corpus.manifest.json  tokenizer id, token count, and source description
```

Content sources:

- Built-in curated multi-domain prose (Chinese / English / code / math) — the default. It is
  encoded WITHOUT the chat template or special tokens, then tiled (paragraphs rotated each cycle)
  and truncated to exactly `--tokens`. Repetition only fills length; because prefill/decode
  throughput is token-count / bandwidth bound, it does not bias the numbers.
- `--source-text <file>` (repeatable) — tokenize your own long meaningful text instead, e.g. a
  downloaded public-domain book or a concatenated document set, for genuinely diverse very long
  content. The committed default is `~64k` tokens; raise `--tokens` and/or pass `--source-text`
  for more.

The binary slices `[0:P]`; the manifest is provenance only.

## Requirements

Install the tokenizer dependencies into the active Python environment:

```bash
pip install -r tools/bench/requirements.txt
```

The tokenizer is loaded locally only; the tool never downloads from the network. Pass
`--tokenizer-path` or set `INFERNIX_TOKENIZER_PATH`.

## Regenerate / check

```bash
# Regenerate the committed corpus from the built-in bank (default 65536 tokens).
python3 tools/bench/make_bench_corpus.py \
  --tokenizer-path /path/to/local/Qwen3.6-27B/tokenizer \
  --tokens 65536

# Bake from your own downloaded/assembled text instead (kept local; not committed).
python3 tools/bench/make_bench_corpus.py \
  --tokenizer-path /path/to/local/Qwen3.6-27B/tokenizer \
  --tokens 131072 --source-text /path/to/book.txt

# Check that the committed .ids and its descriptive manifest agree; no tokenizer or source needed.
python3 tools/bench/make_bench_corpus.py --check
```

`--tokens` is the exact committed corpus size and the ceiling on prefill length; increase it (and
optionally use `--source-text`) to benchmark longer prefills, memory permitting.

## Infernix performance matrix

`run_infernix_bench_matrix.py` runs the layered public-Engine `infernix_bench` matrix against the native
`.ninfer` artifact and stores its local reports under `profiles/bench/`. Its defaults are:

```text
artifact: out/qwen3_6_27b.ninfer
binary:   build/bench/infernix_bench
corpus:   bench/fixtures/bench_corpus.ids
```

The matrix treats MTP `k=3` with the optimized proposal head as the primary path, keeps `k=0` and
`k=5` as controls, and sweeps `k=0..5` on representative context-decode cases. Decode-bearing cases
cover CUDA Graph and eager execution; prefill-only cases vary prompt length and prefill chunk.

```bash
# Configure the benchmark targets once; they are off in the default public build.
cmake -S . -B build -DINFERNIX_BUILD_BENCHMARKS=ON

# Inspect commands without running the model.
python3 tools/bench/run_infernix_bench_matrix.py --preset core --dry-run

# Main run. Builds build/bench/infernix_bench first, then writes JSON and summary.csv.
python3 tools/bench/run_infernix_bench_matrix.py --preset core

# Longer run that adds 32k/64k prompt and context-decode points.
python3 tools/bench/run_infernix_bench_matrix.py --preset full

# Run only the MTP draft-window sweep.
python3 tools/bench/run_infernix_bench_matrix.py --preset full --suite mtp_sweep
```

Default outputs:

```text
profiles/bench/infernix-<preset>-<timestamp>/
  commands.sh
  manifest.json
  json/<suite>/<case>.json
  logs/<suite>.<case>.stderr.txt
  summary.csv
  summary.json
```

Use `--resume` to skip completed JSON reports in an existing `--output-dir`, and `--preset smoke`
for a minimal script/runner check. A report is skipped only when its `.identity.json` file beside it records the same
effective command, the same size and modification time of the bench executable, weights (and the continuation parts
their directory declares), corpus and corpus manifest (present or absent), and the SHA-256 of the report itself; any
other report is deleted and the case runs again. Only cases that exited 0 with at least one test row reach
`summary.csv`; `failures.json` is rewritten each run and removed when a run has none. Without `--no-build` the
bench is rebuilt in the CMake build tree it lives in (`--config` taken from its Release/Debug directory); a binary
outside any build tree needs `--no-build`.

Each raw report must be `infernix_bench_report` schema v33, the version `infernix_bench` writes. The flattened summary and schema-v5 matrix
manifest carry native facts from the report: architecture, public name, actual formats, prefill signature, artifact,
load/read/upload/staging values, Engine memory arenas including the non-additive Vision layout
inside the unified workspace and CUDA Graph allowance, per-test planned logical and
allocator-observed workspace peaks, KV capacity and
payload, configured proposal head and graph mode, phase timings and throughput, and speculative
rounds/drafts/acceptance/fallbacks. Ngram width, minimum match and its separate
round/draft/accept counters are preserved when present in the current report.
The matrix manifest is descriptive and records the commands and
selected local inputs; it does not make repository state part of report validity.

## Serving corpus benchmark

[Published coverage and model results](../../docs/performance.md) identify the recorded runs.
The [serving methodology](../../docs/performance/methodology.md) owns workload definitions,
metric boundaries, aggregation, comparison rules, and publication format. This section describes
runner usage and output files.

`run_serve_corpus.py` accepts explicit `--artifact LABEL=PATH` entries. Labels identify report groups;
the selected artifact supplies the architecture, public name and weight bindings.
Omitting `--mode` selects MTP0 and MTP3; repeat `--mode` to select a subset. Use `dflash7` for
Qwen3.6-35B-A3B DFlash K=7 and `dflash2_7` for Qwen3.8-27B DFlash2 K=7, with companion weights
in the selected artifact. `--sampling greedy` selects exact argmax; the default is stochastic.
Run commands with a selected Python 3.11 interpreter, as in the model-page reproduction entries.
Both serving runners accept `--kv-dtype bf16|int8|fp8|nvfp4|k8v4` (default: `int8`).
Specify it explicitly when recording a new campaign; the Qwen3.8 performance profile uses
`--kv-dtype fp8`. The runner verifies the loaded KV representation and records the selection in
its results. An existing `--output` directory is continued: finished requests are not measured again. Each row records
the `infernix-serve` it was measured with (by content) and the artifact's files (name, size, modification time), and a
directory whose rows name another executable, other artifact files or another KV dtype, or name none (written before
2026-12-23), is refused and left as it is. Use a new directory for another build.

The serial runner writes `run.jsonl`, `summary.csv`, `summary.md`, and per-server logs under
`server/`. JSONL contains the completed requests and responses; CSV/Markdown contain fixture and
category summaries. The output directory is supplied explicitly with `--output`.

Its schema-v9 result and flattened summaries retain the KV dtype, actual `prefill_signature`, request Host
exposure, and decode Host/Device-wait time per round received from the serving records. Each
runner accepts only the schema version Serve writes, and
[the schema test](../../tests/test_request_log_schema.py) pins that accepted version to Serve's
own, so a campaign fails at once on a version mismatch rather than after a full engine load.
Request exposure is a latency distribution value and is never summed across concurrent requests;
worker aggregation uses the serving `throughput.host_work` interval deltas. The stochastic route pins its complete
temperature/top-p/top-k/min-p/presence/frequency profile explicitly, so model-default changes do
not alter the measurement method.

## Concurrent serving benchmark

`run_serve_concurrency.py` selects `--suite decode-saturation` or `--suite corpus-makespan`.
Their distinct time boundaries and workload dispatch are defined in the
[serving methodology](../../docs/performance/methodology.md#workloads-and-measurement-boundaries).
Repeat `--concurrency` to select C points; each point starts a fresh server. The point report
records the actual Engine configuration, automatic KV capacity, shuffle seed where applicable,
dispatch method, and per-request positions.
Both serving runners disable prefix reuse and set extra Device state and Host context capacity to zero.

Schema-v4 outputs include `points/*.json`, `server/*.jsonl`, and combined `summary.json`, `summary.csv`, and
`summary.md`. C=1 corpus runs also write complete responses in `corpus/<point>/results.jsonl` and
per-request phase summaries in that directory; older campaigns may have only point reports and
server logs. Historical model pages identify the report directory associated with each table.

```bash
python3 tools/bench/run_serve_concurrency.py \
  --artifact qwen3_6_27b=out/qwen3_6_27b_nvfp4.ninfer \
  --kv-dtype int8 \
  --mode mtp3 --suite decode-saturation \
  --concurrency 1 --concurrency 2 --concurrency 4 \
  --decode-tokens 8192 \
  --output profiles/bench/concurrent-decode

python3 tools/bench/run_serve_concurrency.py \
  --artifact qwen3_6_27b=out/qwen3_6_27b_nvfp4.ninfer \
  --kv-dtype int8 \
  --mode mtp3 --suite corpus-makespan \
  --concurrency 1 --concurrency 2 \
  --output profiles/bench/concurrent-corpus
```

Use `--kv-capacity auto` when the fixed corpus needs more shared KV than the default 262,144-token
pool, or when the device cannot hold that pool beside the weights. A point is intentionally not
resumable: combining fragments from separate server processes would not preserve either a steady
interval or one continuous makespan. `--serve-arg` appends one token to every point's server
command; repeat it for a flag and its value, for example
`--serve-arg=--ngram-draft-tokens --serve-arg=15` to measure n-gram drafting.

Steady decode tok/s is rounds per second times accepted tokens per round, and acceptance depends on
the sampled text: two builds sample different text from the same seeds, so one seed set can differ
by several percent in acceptance alone. `--seed-set N` selects another set of saturation seeds (set
0 is the published one); compare builds on the decode rounds per second of the same point, or
average several seed sets. Run the builds under comparison back to back and alternate their order:
the same build measured hours apart drifted by 2-3 % on the RTX 5090 used for this suite.

After the last request of a point completes, the runner waits for the throughput record that covers
its final stats interval before stopping the server, because a server ended by `terminate()` on
Windows cannot flush that interval on shutdown.
