# Agentic A/B benchmark: NInfer + Windows port vs Infernix

A black-box A/B benchmark of two `infernix-serve` builds serving the same model on the same GPU,
driven by a closed-loop replay of real agentic coding traffic over the OpenAI chat-completions
API. An optional third arm runs another Infernix build or configuration (`AB_ALT_EXE`,
`AB_ALT_EXTRA_FLAGS`). It produces a
README-style comparison table covering:

- **prefix-cache hits** (tokens served from cache, continuing turns that had to re-prefill);
- **time to first token**, split into continuing-session turns (cache retention) and new long
  prompts (prefill speed);
- **raw prefill tok/s** on requests that had no cache hit in any arm;
- **output tok/s** with one request decoding and at the run's own batching, split into engine
  speed (decode rounds/s) and speculative acceptance (tokens per round).

Every time comes from the client's clock (a monotonic clock around each streaming request: send, first
streamed token, last model-bearing frame), the same way for every engine. An arm directory that already
holds a client log is refused (use a new `--out`), a run with a failed request writes no report, and
`analyze.py` refuses a damaged log or duplicate request seeds. Engine-internal timers are not used:
engines place their boundaries differently (NInfer's prefill timer stopped about 8 ms before
Infernix's does), so they cannot be compared. Token counts, cache hits and verify rounds come from
each server's own request log (`--request-log-jsonl`); the client also supplies the request
classification.

## Files

| File | Purpose |
|---|---|
| `workload.py` | Deterministic scenario: personas, observations and session timeline (`python workload.py` prints a summary). |
| `runner.py` | Calibrates a common `--max-context`, runs the treatment, the optional alt arm, then the control, drives the workload, calls the analyzer. |
| `analyze.py` | `python analyze.py <run_dir>`: joins client and serve logs, writes `report.md` and `summary.json`; `--aggregate` combines several seeds' runs. |
| `build_control.bat` | Windows build of the control's `ninfer-serve` from a control checkout. |

Each run writes to `profiles/bench/agentic_ab/<timestamp>/` (gitignored): `runner.log`,
`config.json`, `plan.json`, `report.md`, `summary.json`, and per arm `client.jsonl`,
`request_log.jsonl`, `serve.log`, `arm.json`. A run over several seeds has one such directory per
seed (`seed-<n>/`) and the combined `report.md` above them.

## What the workload models

The shape comes from the deploy folder's production request logs (~3,300 requests from Qwen Code
and Claude Code style clients): prompts of 30K-210K tokens (median ~100K) that grow by a few
hundred to a few thousand tokens per turn, short tool-calling answers (median ~380 tokens,
p90 ~4,000) with thinking on, `max_tokens: 64000` on every agent turn, periodic compaction,
subagent fan-outs, whole-history side calls, retries, aborted requests, and several sessions
sharing one serve with up to eight requests in flight.

One run replays three interleaved sessions plus eleven subagents (130 requests at scale 1.0):

| Actor | Persona | What it does |
|---|---|---|
| A | Claude-Code-like (20 tools, ~13K-token system+tools) | Resumes a ~85K-token C++ session (cold), runs a tool loop, fans out 4 explore subagents, loops on to ~125K, compacts, restarts from the summary, fans out 3 more subagents, then waits for B and C to finish and wraps up alone: a last loop, a review subagent and a long pull-request write-up. |
| B | Qwen-Code-like (17 tools, ~11K) | Resumes a ~60K Python session, loops (a user retry, a loop-detection side call), launches two research subagents at once, sits idle while A compacts, comes back, loops, sends a second side call, has its older tool results cleared by the client (all but the last 20), loops. |
| C | Claude-Code-like | Resumes a ~25K tests/docs session, loops, receives a pasted ~16K-token CI log that the client aborts after 1.5 s and re-sends, launches a review subagent, loops. |
| explore-1..7, survey-1..2, review-1..2 | Subagent personas (6 tools, ~12-15K shared prefix) | 4-5 read-only research or review turns each, final report. |

The three resumes run one after another before the sessions start interleaving, so they are
clean, isolated cold prefills of ~25K, ~55K and ~80K tokens. Four agent turns ask the model to
rewrite or edit a file it has just read (copy-heavy output). B's concurrent subagent pair and A's
solo wrap-up give every arm sustained stretches of two-request and one-request decoding, whatever
its prefill speed does to the interleaving elsewhere.

**Closed loop, identical observations.** Every observation the client sends (tool results, user
messages, subagent reports, the post-compaction summary) is generated before the run from real
files, diffs and history of this repository at a pinned commit (`AB_CORPUS_COMMIT`, default
`a0c806c5`), so every arm receives byte-identical observations. The assistant turns are each
arm's own streamed output (reasoning, content and tool calls), fed back as an agent client does;
that is what makes the engine's private-endpoint reuse behave as in production. Observations
answer the model's tool calls by id whatever it asked for, so every arm sees the same token
growth. Each request carries a `seed` that is identical in every arm; it also tags the request
in the serve log.

**Fixed send order.** Every request of a seed has a place in one global send order, computed
from the plan alone (`workload.assign_send_order`), and the client sends a request only once every
request before it has reached the server (its streamed response headers have arrived, which
Infernix writes at the request's admission; Messages and Responses streams also 5 s after it was
queued while it still waits). The
order comes from logical rounds: each
actor's requests take successive rounds, a session waiting on another continues in the round
after the request it waited for, subagents start in the round after their parent's request and
the parent continues after its last subagent's, and within a round the scripted tool and user
times, then the actors' plan order, decide. So the sessions and subagents interleave the same way
in every arm and every repeat, whatever the build's speed: without it, a faster build runs one
session ahead of the others, and parallel subagents race to the server, which changes whose
prefix is prefilled first or evicted at the device-KV limit, so the cache rows would partly
measure speed. A request waiting for its turn is not yet sent, so its time to first token starts
when it goes out. A control whose server sends headers only on admission (Strata, if it does)
would serialize the arm instead of only ordering it.

**Sampling.** Every request sends `temperature 1.0`, `top_p 0.95`, `top_k 20`, as 97 % of the
production requests did. `AB_TEMPERATURE=0` runs the replay greedily instead: two builds then write
the same replies for as long as their numerics agree, so their requests see the same conversations
and queue alike, and time to first token can be compared request by request (the requests whose
prompts are identical in both arms). It is a regression check, not the production workload. With
more than one lane the numerics depend on which requests share a decode batch, which depends on
timing, so greedy replays of one build agree (nearly) request for request only with
`--max-concurrency 1`; a different
cache-hit length (a different prefill split) also moves near-ties.

What differs between arms is only what should: the model's sampled text (the kernels differ
numerically, so outputs diverge after a few tokens), and therefore interleaving and queueing.
Rates, cache fractions and per-class averages are comparable; absolute completion totals are not.
Sampled answer lengths are heavy-tailed, as in production: the longest 8 % of turns write about
45 % of all output, and which turns run long changes with every run, so one run is one draw.
Several workload seeds (`--seeds`) show how much a result depends on the particular session.

## Fairness

- **Control = NInfer at the commit Infernix has merged, plus only the Windows port.** A
  control built from an older NInfer would credit Infernix with NInfer's own newer work.
- **Same launch configuration.** The treatment runs the deploy folder's launch bat
  (`AB_LAUNCH_BAT`, default the official-artifact launcher) plus `AB_TREATMENT_EXTRA_FLAGS`
  (default none). The control runs the same flags minus the ones its `--help` does not
  advertise, plus `AB_CONTROL_EXTRA_FLAGS` where its own drafter or flag names differ (NInfer's
  `--proposal-head optimized` for Infernix's `--lm-head-draft`, say).
- **Same host RAM.** Both builds size their pinned Host tier with `--host-context-mib`, so the
  control gets the treatment's value unchanged.
- **Same context.** NInfer keeps a fixed 1 GiB of VRAM spare under `--kv-capacity auto`, so it
  may not start at the bat's context. The runner tries the bat's value first, then 200000,
  180000, 170000, 160000, 150000, 140000, 131072, and runs every arm at the first one the control
  starts with.
  Infernix's larger device KV at that context (`--vram-headroom-mib 0` and its measured CUDA Graph
  allowance) is part of what is being compared and is shown in the report header.

## Running it

1. Stop any server on the port and let the GPU go idle (the runner checks both and refuses
   otherwise; it never starts or stops a production server).
2. Build the control:

   ```bat
   git worktree add -b ab/ninfer-windows-port <dir>\src origin/master
   git -C <dir>\src cherry-pick <windows-port-commit>
   set AB_CONTROL_SRC=<dir>\src
   set AB_CONTROL_BUILD=<dir>\build
   build_control.bat configure
   build_control.bat build
   ```

3. Run both arms (about 35 minutes on an RTX 5090, including model loads):

   ```bat
   set AB_CONTROL_EXE=<dir>\build\apps\Release\ninfer-serve.exe
   python runner.py
   ```

   `--arms treatment,alt,control` adds the alternative arm (about 50 minutes; the arms
   always run in that order). `--seeds 42,43,44` runs every arm once per workload seed, seed by seed, into
   `<out>/seed-<n>`, and writes a combined report to `<out>/report.md`; each seed replays
   different observations. `--ctx N` skips calibration, `--scale F` stretches or shrinks the
   session loops (0.3 is a quick smoke run), `--dry-run` prints the plans and flags.
   `python analyze.py <run_dir>` re-renders a report from whichever arms the run directory holds;
   every arm is compared with the control. `python analyze.py --aggregate <out> <run_dir>...`
   re-renders the combined report, with each run's validity warnings (from its `summary.json`; one written
   before they were kept there is named, and re-rendering that run records them). It pools only runs of one
   comparison, and names what differs otherwise: the run's settings (the expert state policy among them) and, per arm,
   the executable, its flags, the environment the run set, an external engine's configuration contents (from
   `arm.json`) and the logged build. Log locations are not compared. What a run folder does not record is listed
   in the report as not compared.

| Variable | Default |
|---|---|
| `AB_LAUNCH_BAT` | `<AB_DEPLOY>\LaunchQwen3.8-27B-official-dflash2-ngram.bat`; one of the two is required |
| `AB_DEPLOY` | none (the folder holding the launch .bat) |
| `AB_MODEL` | the model path in the launch bat |
| `AB_CONTROL_MODEL` | the control arm's model file, when its engine reads its own artifact of the same model (NInfer's Inkling 2 conversion); default `AB_MODEL` |
| `AB_TREATMENT_EXE` | `build-windows\apps\Release\infernix-serve.exe` in this checkout |
| `AB_CONTROL_EXE` | `bench\agentic_ab\control\build\apps\Release\ninfer-serve.exe` |
| `AB_TREATMENT_EXTRA_FLAGS` | none; `--switch --name=value ...`, a value replacing the bat's (`--fast-path` and `--no-fast-path`, which repeat, add to the ones already there) |
| `AB_ALT_EXTRA_FLAGS` | none (added to the treatment's flags, the same form) |
| `AB_CONTROL_EXTRA_FLAGS` | none (added to the control's flags, the same form; each must be in its `--help`) |
| `AB_ALT_EXE` | the treatment executable; another build puts a second Infernix build in the alt arm |
| `AB_TREATMENT_ENV` / `AB_ALT_ENV` / `AB_CONTROL_ENV` | none; `NAME=VALUE ...` set for that arm's serve only (a temporary `INFERNIX_TMP_*` A/B switch). No serve inherits the runner's own `INFERNIX_TMP_*` variables |
| `AB_CONTROL_LABEL` / `AB_TREATMENT_LABEL` / `AB_ALT_LABEL` | none (the report calls the arms "NInfer + Windows port", "Infernix" and "Infernix, alternative") |
| `AB_CONTROL_KIND` | `serve`; `strata`, `basalt`, `ignis`, `llama` or `sglang` runs the control arm as that engine's own server (below) |
| `AB_STRATA_DIR` / `AB_STRATA_CONFIG` | none, required for a Strata control / its `strata-unsloth-ud-q4_k_xl.json` |
| `AB_STRATA_PYTHON` | `.venv\Scripts\python.exe` in `AB_STRATA_DIR` (a release's bundled `python\python.exe` otherwise) |
| `AB_STRATA_EXTRA_ARGS` | none (engine arguments added to the Strata config's) |
| `AB_BASALT_EXE` / `AB_BASALT_CONFIG` | none, required for a Basalt control: its `bin\basalt.exe` / its `basalt_config.json` |
| `AB_IGNIS_EXE` / `AB_IGNIS_ARGS` | none, required for an Ignis control: its `ignis-server.exe` / its flags (whitespace-separated; the runner adds `--server-bind HOST:PORT`) |
| `AB_IGNIS_LANES` | `2`: the client-side queue's places for an Ignis control (its lanes) |
| `AB_LLAMA_EXE` / `AB_LLAMA_ARGS` | none, required for a llama.cpp control: `llama-server.exe` / its flags (whitespace-separated; the runner adds `--host` and `--port`) |
| `AB_SGLANG_CMD` / `AB_SGLANG_STOP` | none, required for an SGLang control: its whole command line (whitespace-separated, e.g. `wsl -d Ubuntu -e bash serve.sh sglang-replay`), whose server listens on `AB_PORT` and reports cached prompt tokens (`--enable-cache-report`) / `sglang.launch_server`: the pattern `wsl -d Ubuntu -e pkill -TERM -f` stops it with, as killing the `wsl.exe` client leaves the server running |
| `AB_REQUEST_TIMEOUT_S` | `1200` (per request; raise it for an engine that queues requests one at a time) |
| `AB_TEMPERATURE` | `1.0`; `0` replays greedily (see Sampling) |
| `AB_EXPERT_STATE_RESET` | `auto`: each serve starts from the expert cache state the run started with (Qwen3.8-Flash-Next's `<model>.expert-state`, or the arm's `--expert-state FILE`), and the matching .cpu-rates and .cpu-rates-decode files, kept in the run directory before the first serve and put back (or removed, when there was none) before every later one; `SAVED\|TARGET` copies `SAVED` over `TARGET` before every serve and restores the original rate files of TARGET; `off` lets each arm start from what the arm before it saved |
| `AB_HOST` / `AB_PORT` | `127.0.0.1` / `18080` (not 8080, where a server of your own may listen: the runner refuses a port in use) |
| `AB_OUT` | `profiles\bench\agentic_ab` in this checkout |
| `AB_CORPUS_REPO` / `AB_CORPUS_COMMIT` | this checkout / `a0c806c5` |

The launch bat's serve line may start `infernix-serve` or `ninfer-serve` (deploy folders from
before the rename). A run is marked invalid (non-zero exit, warning in the report) if any
workload request fails.

### Another engine as the control arm

`AB_CONTROL_KIND=strata` compares Infernix with [Strata](https://github.com/Niko1221/Strata) (or a
fork with the same front end, such as strata-nvfp4) on Qwen3.8-Flash-Next. The runner starts
Strata's own server (`serve\server.py --engine strata`, under `AB_STRATA_PYTHON`) with the Strata
config plus `AB_STRATA_EXTRA_ARGS`. `AB_CONTROL_KIND=basalt` starts
[Basalt](https://github.com/jesdga95/basalt)'s `basalt serve --config` with a copy of
`AB_BASALT_CONFIG` on the runner's host and port. `AB_CONTROL_KIND=llama` starts
[llama.cpp](https://github.com/ggml-org/llama.cpp)'s `llama-server` with `AB_LLAMA_ARGS`, and
`AB_CONTROL_KIND=ignis` [Ignis](https://github.com/gpillon/ignis)'s `ignis-server` with
`AB_IGNIS_ARGS`, and `AB_CONTROL_KIND=sglang` [SGLang](https://github.com/sgl-project/sglang)'s server started by
`AB_SGLANG_CMD`. Either way the runner waits until the server answers a request for its served model
(they return 503 while their engine starts), and needs `--ctx` (no calibration). The treatment's launch
line comes from `AB_LAUNCH_BAT` as usual.

Ignis refuses a request while its lanes are full (503 `engine_full`) instead of queueing it, so its arm
queues in the client: as many places as `AB_IGNIS_LANES`, in arrival order, the request's clock (TTFT,
abort) running from when it joined the queue. It also refuses a prompt whose `max_tokens` runs past its
context (400) and says by how much; the client then asks again at once with `max_tokens` lowered by that
excess, as an agent client does, and the row records it (`max_tokens_retry`).

None writes a request log of this kind, so after its arm the runner writes `request_log.jsonl`
from the client's rows: prompt and output tokens from each response's `usage`; cached tokens,
prefilled tokens and drafts from the engine's per-request `timings` in llama.cpp's names (`cache_n`,
`prompt_n`, `draft_n`, `draft_n_accepted`), with verify rounds = output tokens − accepted drafts − 1 (the
first token comes from the prompt).
Ignis gives no `timings`: its cached tokens come from `usage.prompt_tokens_details.cached_tokens`, and its
drafts from its own log's `ignis.request.done` events, matched to the client row with the same output
length that finished nearest in time.
Only counts are taken; times come from the client's clock, as for every arm.
The report also flags when the client's context guard had to clear old tool results to keep a
prompt 24K tokens under `--max-context`.

## Reading the report

- **TTFT** is the first streamed token (content, thinking or a tool call) less the send, on the
  client's clock. It includes queueing behind other requests.
- **Brackets on the TTFT and cache rows** are 95 % block-bootstrap intervals over stretches of
  10 consecutive requests (a stretch that reaches the last request goes on with the first, so that
  every request is drawn as often as the others), each resample holding exactly as many requests as
  the run: how much the number moves with which stretches of the run it contains. They cannot show how differently
  another run would interleave; the combined report over several seeds shows that, as the mean
  with the min-max over seeds, and each arm's change against the control computed per seed.
- **Continuing-session turns** are tool-loop turns, retries, the post-idle turn, the
  post-history-edit turn and the abort retry; cache retention decides their TTFT. **New long
  prompts** are the resumes, compaction and side calls; prefill speed decides theirs.
- **Re-prefilled turns** are split into main-session and subagent turns: losing a 100K main
  session costs far more tokens than losing a 15K subagent, so the two tell different stories.
- **Prefill tok/s with no cache hit** is token-weighted (total prefilled tokens over total client
  TTFT) over the requests that, in every arm, had no cache hit, prefilled at least 4,096 tokens and
  were sent while no other request was in flight (so no queueing hides in their TTFT), with a
  separate row for those of them that prefilled 32K+ tokens in every arm (a prompt past the bound in
  one arm only is in neither arm's 32K+ rate). The report gives the paired counts and each arm's own
  32K+ count; the per-request table shows them by size.
- **Output tok/s** is tokens after the first over the client's time from the first streamed token
  to the last. The *one request* row uses the requests that streamed with no other request in
  flight from their first token to their last, so batching and other requests' prefill cannot move
  them; brackets are 95 % bootstrap intervals over those requests. The *all* row is every streamed
  token over the time at least one request was streaming, at the batching the run produced: other
  requests' prefill during that time counts against it, as a user would see it.
- For one-request streams with known round counts, **post-prefill tok/s = decode rounds/s ×
  post-prefill tokens per round**. Both rates exclude each prompt's first output token, which
  prefill produces. The report gives the known count and its own token rate alongside the
  all-stream client rate. Round metrics include rounds without drafts. Confidence intervals
  require at least five requests in the corresponding cohort. Ambiguous Ignis events leave
  draft and round counts unknown.
- **Output volume** is sampled, not controlled: the notes give each arm's completion and thinking
  totals and how many turns ran into the thinking budget. A few long turns shift cache
  pressure, batching and wall time, so compare seeds before attributing them to a build.
- **Where cache hits came from** and **cache pressure** (eviction, degradation, spill and
  host/device transfer counters summed from the serve's throughput records) explain the cache
  rows. With the SSD tier on (`--ssd-context-gib`), **SSD tier** sums its writes, reads, promotions,
  evictions and write-budget refusals, and per snapshot kind what was written and what was read
  back or superseded unread.
