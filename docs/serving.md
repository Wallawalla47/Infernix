# HTTP serving

`build/apps/infernix-serve` loads one v3 `.infernix` (or `.ninfer`) artifact and exposes OpenAI- and
Anthropic-compatible HTTP endpoints over one resident Infernix Engine.

## Start the server

See [CUDA synchronization](cli.md#cuda-synchronization) for the shared `INFERNIX_CUDA_SYNC` setting.

For [Mistral 5 Nano text generation](cli.md#mistral-5-nano-text-generation),
use `--kv-capacity auto`. `--weights dense8`, the default, runs the large
dense matrices in 8 bits, `mixed8` only the attention and feed-forward
ones, and `exact` none.
Nano defaults to FP32 logits. Use `--logits-dtype bf16` for comparison
with engines that round the vocabulary scores before selection.
With one to four lanes, INT8 KV and a bundled Q2
drafter, `--spec auto` drafts with MTP: up to three drafts a round for one
active request, as far as their confidence makes it worthwhile, and one
draft each for two to four. With more lanes it stays plain, since the
drafter's memory would cost more expert hits than its drafts return.
Use `--spec off` for plain generation. Other configurations default to
plain.
With experimental `--a8-activations`, Nano uses MXFP8 inputs on
checkpoint-scaled projections and routed experts, including decode
and the misses the CPU serves. Use explicit MTP to draft in this
mode. Automatic head and depth selection were calibrated at A16.
With a bundled MTP component, `--spec mtp --draft-tokens auto` drafts
the same way in any profile, and `--draft-tokens 1-7` drafts a fixed
number on one to eight lanes. The target
accepts `bf16`, `bf16p`, `int8`, `fp8`, `nvfp4`, `k8v4`, `k4v2`
and `fp8-blocked`. The last format uses four power-of-two scales
per unrotated trunk K/V pair. The drafter
retains its own BF16 profile. For artifacts with a Q4 proposal head,
`--spec mtp --lm-head-draft` restricts the greedy draft to the
artifact's shortlisted token IDs. The target keeps the full vocabulary.
Automatic lengths with FP32 logits and no confidence
cut select a 131072-row proposal head when present. Use
`--no-lm-head-draft` to disable it.
Each row commits its own accepted prefix. The shortest
remaining output budget bounds draft depth for a batch. If a row
needs plain sampling the whole batch takes one ordinary step.
With explicit Nano MTP, `--spec-min-p P` checks the greedy proposal
head's probability on single-request rounds. It ends the chain before
the first probability below P. This introduces a host wait per
proposal and keeps graph replay for the selected target width.
The default of zero leaves the combined graph enabled.
INT8 serving can use up to 16,384 prefill tokens
per call automatically, several lanes where the expert cache can lend the
workspace; the other KV formats use up to 4,096.
The [CLI guide](cli.md#mistral-5-nano-text-generation) describes
the memory and context conditions.
For lossless text checks, use `--lossless --spec off --kv-dtype bf16`
and leave the weight selection unset or specify `--weights exact`.
This experimental route uses more workspace for exact reductions.
Plain and MTP generation share a pool of 64-token pages across lanes. Automatic
capacity fits up to one full context per lane. An explicit pool must fit
at least one full context and cannot exceed that same maximum. At admission
each request reserves space for its prompt and output budget. Requests
wait when there is too little room. Use `--plan FILE` to check memory
before loading the model.

For image requests, start with `--vision` and a Nano artifact containing
Pixtral. The [Nano image limits and placement](cli.md#mistral-5-nano-text-generation)
apply. The prompt cache includes processed pixel content and placement.
It skips restore points within an image and in the unkeyed remainder of
the page where it begins. A hit after an image can skip the entire encode.

Prompt reuse keeps immutable full pages and exact recurrent state in the
host cache. Set `--host-context-mib` to limit this allocation or use
`--no-prefix-reuse` to disable it. The default uses spare pinned RAM after
the expert banks and RAM reserve. With RAM resizing enabled, the host
tier releases chunks under pressure and grows when RAM becomes available.
The expert budget is separate. When RAM is limited, Nano can
read missing MXFP4 records directly from the artifact, including
records split across part files. The [Nano memory options](cli.md#mistral-5-nano-text-generation)
describe RAM caps, the exclusive layout and optional expert stripes.
For prompt reuse Nano supports the SSD context tier and
`--prefix-cache-file` with host caching. The cache reserves no device
snapshot slots. MTP shares a full page only
when the following token also agrees. Requests resume before the last
prompt token to recompute logits. Scoring always starts from the root.

The server saves the routed expert ranking separately in
`<artifact>.expert-state`. A matching file takes precedence over the
built-in ranking. Nano seeds up to all frames for exclusive placement
and up to half of them otherwise.
Use `--expert-state off` for a cold start without either seed or writes.
For ordinary Nano generation with expert frames, a CPU team shares
decode and MTP verification misses with the GPU. The split uses measured
PCIe bandwidth and the team's MXFP4 throughput. CPU jobs return the
expert output without transferring its weights, so a later request
can miss on the same expert. The CPU and GPU use the same A16 arithmetic.
Scoring, lossless and reference routes skip the team. `--cpu-rates saved`
uses the matching quiet measurement in `<expert state>.cpu-rates`, or
takes consecutive readings if absent. `--cpu-rates measure` repeats
the calibration at every start with four seconds between readings
unless the first two agree with the saved rates. `--expert-state off`
also disables rate file reads and writes.
`--route-trace FILE` records physical lanes, prompt frontiers, expert IDs
per layer and which verified columns committed. Use distinct files for
the trace, prefix cache and expert ranking.

For Nano, the plan also includes `weights_converted_at_load`. It reports
the weight set, converted matrix count, parameter counts for MXFP8, Q8
projections and the Q8 head, and payload bytes before and after conversion.
The totals exclude unchanged rows and alignment padding. Encoded bytes
include scales. The plan leaves `seconds` null. The running engine reports
elapsed conversion time in its load summary. The exact set reports zero
converted weights.

```bash
./build/apps/infernix-serve models/qwen3_8_27b_nvfp4.ninfer \
  --host 127.0.0.1 \
  --port 8080 \
  --max-context 240000 \
  --max-concurrency 2 \
  --kv-dtype fp8 \
  --spec mtp --draft-tokens 3 \
  --lm-head-draft \
  --preserve-thinking
```

The command uses Qwen3.8-27B NVFP4. Each request has a 240,000-token logical ceiling. The default
hybrid prefix cache ([spec](maintainer/hybrid-prefix-cache-spec.md)) sizes the shared Main Text KV
pool to the Device memory the model and runtime leave free (`--kv-capacity` defaults to `auto`).
Requests acquire KV pages as execution advances, and pages no active request holds are the Device
block cache: content-addressed 64-token KV blocks shared across requests. If concurrent growth
exhausts the pool, cached blocks are evicted first, then the scheduler can pause a request and
restore it later. One pinned Host pool holds the blocks and sparse state snapshots that leave the
Device; by default (`--host-context-mib auto`) it takes the RAM the model leaves beyond `--ram-free-mib`
(the startup line `Host tier auto: ...` names its size and the bound that set it),
and every other cache capacity is derived from `--max-concurrency` and `--prefill-chunk`.

Other artifacts use the same command shape with their own path. For 35B-A3B DFlash, replace the MTP
selection with `--spec dflash --draft-tokens 7 --lm-head-draft`. Qwen3.8-27B
artifacts with DFlash2 companion weights also support `--spec dflash2 --draft-tokens 7`, with
`--lm-head-draft` optional. DFlash2 accepts draft counts 1..15 and supports the same sampling,
concurrency, prefix reuse, and image/video request surfaces. It may remain combined with
`--vision`. Qwen3.8-Flash-Next takes its DFlash2 drafter from a companion artifact:
`--spec dflash2 --draft-model Qwen3.8-Flash-Next-DFlash2-Infernix.infernix --draft-tokens 7`, with
1..7 drafts or `auto` and `--lm-head-draft` optional (see the
[Flash-Next guide](qwen3_8-flash-next.md)).

When `--model-id` is omitted, the server advertises and accepts the artifact's `metadata.name`,
falling back to its architecture name when no name is stored. An explicit `--model-id` is a public
HTTP alias override and does not select or alter model execution.

Vision is disabled by default: its weights and Vision-specific unified-workspace extent are not
allocated, and media requests and token-count requests fail with HTTP 400 `vision_disabled`. An image or
video inside a tool result (an Anthropic `tool_result`, a Chat `tool` message, a Responses
`function_call_output`) is the exception: it reaches the model as the fixed text
`[image omitted: this server has no vision input]` (or `[video omitted: ...]`), because an agent client
keeps the result in its history and a 400 would fail every later turn of the session. Add
`--vision` when the server must accept image or video input. Speculative residency is likewise
frozen by `--spec` and `--draft-tokens`; omitting both is `--spec auto --draft-tokens auto`, which loads the artifact's
drafter where it has one that `auto` uses, and `--spec off` loads none.
The drafter's head is the one measured fastest for the artifact ([CLI guide](cli.md#recommended-settings-per-model)):
`--lm-head-draft` forces the optimized proposal head (loaded beside the model), `--no-lm-head-draft` the full head.
DFlash on 35B-A3B and DFlash2 on Qwen3.8-27B can be combined
with `--vision`; each accelerates generated-text decode after multimodal prefill, while Vision encode
and prefill remain outside speculative acceleration. A later request cannot enable a capability
omitted at startup. The artifact need only contain the Text backbone and the optional components
selected for this process.

### Stop the server

Press Ctrl+C twice to stop the server. The first press only shows a prompt on the console's bottom
line, beneath the statistics panel: `Press Ctrl+C again within 5 s to save the prefix cache and
close` (`… to close` without `--prefix-cache-file`). Without an interactive console, the prompt is
logged as a warning. A second press within those 5 seconds stops the server; otherwise the prompt
disappears and serving continues. Ctrl+Break, closing the console window, signing out or shutting Windows down and
`SIGTERM` stop at once, and on Linux so does `SIGHUP` (a closed terminal) unless the server was started with it
ignored (`nohup`).

Stopping refuses new connections, and every running and queued request ends with an HTTP 503
`service_unavailable` error, or an error event on a stream that has already started. A client that does not
read its answer, or has not sent its whole request, is given two seconds and then disconnected; requests
being answered are waited for. The Engine
then saves the prefix cache when `--prefix-cache-file` is set, while the bottom line shows
`Closing: saving the prefix cache | Press Ctrl+C again to exit without saving`. The `server stopped`
line marks the end of HTTP serving. The Engine can still be finishing the save and releasing GPU
memory. Wait for process exit before starting another model on that GPU. On Windows, after HTTP
serving ends, a server running at normal priority requests above-normal priority for the rest of
shutdown so CPU contention delays GPU cleanup less. Other priority classes are preserved.
One more Ctrl+C during the stop exits at once
without saving: an unfinished save stops, its temporary file is deleted, and the previous file is
kept. Ctrl+C with console text selected only copies the text. Windows ends the
process about 5 seconds after its console window is closed, so stop with Ctrl+C when a large Host
tier must be saved. At a sign-out or shutdown the server asks Windows to wait while it saves, which Windows may not
grant a program that shows no window. Before the server is ready, one Ctrl+C ends startup at once.

A ready standalone server can also hand control to the [Infernix Launcher](launcher.md#attach-to-a-running-server).
The launcher's orderly stop uses the same termination handling as Ctrl+Break or SIGTERM. The handoff
is local to the machine and adds no HTTP stop route.

### Sizing a start without loading

```bash
./build/apps/infernix-serve models/qwen3_8_27b_nvfp4.ninfer --max-context 240000 --max-concurrency 2 \
  --kv-dtype fp8 --spec mtp --draft-tokens 3 --plan plan.json
```

`--plan FILE` parses the options exactly as a start does and runs the Engine's own startup sizing for
them on this GPU and machine (`infernix::Engine::plan`): the same option checks, RAM ledger, VRAM
checks and Program capacity curve. It opens a CUDA context on `--device` but binds no port, reads no
weight into VRAM or pinned RAM, and allocates no KV cache, workspace, expert cache or CUDA Graph (the
weights are bound at their planned offsets in reserved, inaccessible address space, so the planner
sees the shapes and formats a loaded model has). From the artifact it reads the directory, the
resources and the few scale words the binding needs, and it logs the Engine's diagnostics (its RAM
plan) as a start does. Since it allocates nothing, it cannot run the start's 64 MiB-step probe: while
other programs hold more VRAM than the headroom, a resident model's automatic KV capacity and
`--max-context auto` plan larger than the start then gives them ([`--kv-capacity`](cli.md)). It writes
one JSON object to `FILE` and exits:

| Exit | Meaning |
|---:|---|
| `0` | a start with these options fits now |
| `3` | it does not: `fits` is `false` and `error` is the message the start would refuse with |
| `1` | no plan could be made (invalid options, an unreadable artifact); `FILE` then holds `{"schema": 1, "error": "..."}` when it can be written. A command line or artifact refused before the plan starts writes it only where nothing can be lost: standard output, a pipe, no file yet, an empty one or an earlier report |

Free memory is read live, so another process's VRAM and RAM count as used: with another server on the
GPU, `gpu.free_bytes` is far below `gpu.total_bytes`. To plan for the machine once that server has stopped, give what it
holds as `--plan-freed-vram-mib N` and `--plan-freed-ram-mib N` (its `/metrics?format=json` has both, as
`memory.device.process_bytes` and `memory.host.process_bytes`): the plan counts that much of the memory in use as free,
in `gpu.free_bytes` and `ram.available_bytes` too, and never more than is in use. The launcher's **Will it fit?** does
so for its loaded model.

```json
{"schema": 1, "fits": true, "estimated": true, "architecture": "Qwen3_5ForCausalLM", "error": null,
 "gpu": {"name": "NVIDIA GeForce RTX 5090", "total_bytes": 34162343936, "free_bytes": 32697745408, "budget_bytes": 32945209344},
 "vram": {"weights_bytes": 20826889216, "kv_bytes": 9703640064, "kv_tokens": 276544,
          "minimum_reservation_bytes": 9513152768, "bytes_per_page_group": 2245632, "page_group_tokens": 64,
          "workspace_bytes": 201055232, "graph_allowance_bytes": 83886080, "expert_cache_bytes": null,
          "expert_frames": null, "headroom_bytes": 1073741824, "planned_bytes": 31622297856, "left_bytes": 1705728,
          "kv_tokens_max": null, "kv_mapped_bytes": null, "draft_screen_bytes": null,
          "dspine_head_write_bytes": null, "adapter_bytes": null,
          "shortfall": null},
 "ram": {"total_bytes": 102827114496, "available_bytes": 78017282048, "ram_free_bytes": 8589934592,
         "experts_bytes": null, "pinned_bytes": null, "host_context_bytes": 8589934592, "ngram_bytes": null,
         "ngram_residency": null, "tier": null, "expert_ram_layout": null, "planned_bytes": 8589934592,
         "left_bytes": 60837412864},
 "max_context": 262144}
```

(The command above on NInfer's official NVFP4 `qwen3_8_27b_nvfp4-official.ninfer`, an RTX 5090 with
nothing else on it, Windows, 2026-10-31; a start now reserves less for CUDA graphs than in this example.) Sizes are bytes;
`null` marks a quantity the architecture or
the options do not have. On that machine a start with the same options reports the same capacity:
the plan's `kv_tokens` matched the start's `capacity` line on the 27B (222,272 tokens, INT8 KV, two
lanes) and on Qwen3.8-Flash-Next (524,416), and a context above `max_context` was refused with the
plan's `error`. On Qwen4-35B-A3B's three artifacts (2026-12-06, the same machine without a display) it
matched in every configuration checked: on the NVFP4 artifacts the 16-, 8- and 4-bit prompt routes, MTP,
DFlash2 and no drafter, one, two and eight lanes, prefill chunks of 4,096 and 16,384 tokens, BF16 KV, an
ablation sidecar with `--dynamic-ablation`, `--vision` and an expert offload, where `max_context` was
also the context a `--max-context auto` start logged; on the FP8 artifact the same routes, lanes and
chunks and its RAM layout and n-gram residency options.

| Field | Meaning |
|---|---|
| `fits`, `error` | whether a start passes its memory checks now, and otherwise the first check's refusal in the start's words (the dense weights against free VRAM with offloaded experts, the KV capacity's reservation, Qwen3.8-Flash-Next's expert-cache check, the pinned weights against free RAM, an `--expert-ram-mib` the ledger cannot give) |
| `gpu` | the device's `name` and `total_bytes`, its `free_bytes` now (on Windows with a video-memory budget, the budget less this process's use), and that budget, `budget_bytes`, where Windows reports one |
| `vram.weights_bytes` | the dense weights' device arena (with offloaded experts everything but the routed experts), and copies the load makes beside it (Qwen4-35B-A3B Dense8 by default, its 8-bit prompt routes, or under `--expert-a4-activations`: the attention parents' 8-bit prompt copies, 205 MiB) |
| `vram.kv_bytes`, `kv_tokens` | the KV cache's payload and token capacity as the start sizes them (Qwen3.8-Flash-Next: the KV at `--max-context`; its pool starts smaller and grows from the expert cache) |
| `vram.kv_mapped_bytes` | an elastic KV pool (Qwen3.8-Flash-Next): the KV the start maps, which `planned_bytes` counts; `kv_bytes` is then the pool at `--max-context`, the ceiling it can grow to by borrowing from the expert cache, so the two amounts overlap with the expert cache and `kv_bytes` is not added to the total. `null` elsewhere |
| `vram.kv_tokens_max` | Qwen4-35B-A3B with resident experts under `--kv-capacity auto`: the most tokens the KV pool can reach. `kv_tokens` and `kv_bytes` are then its floor, which the fit counts; once its CUDA graphs are captured the start backs what they left of their reserve, so the pool it reports lies between the two. `null` elsewhere |
| `vram.minimum_reservation_bytes` | the least the Program needs beside the weights at these options: persistent state, the smallest KV a start accepts, workspace and CUDA Graph allowance (Qwen3.8-Flash-Next: its fixed allocations) |
| `vram.bytes_per_page_group`, `page_group_tokens` | Qwen3.5 family: each further 64-token KV page group's bytes, the capacity curve's slope |
| `vram.workspace_bytes`, `graph_allowance_bytes` | the Program workspace and the CUDA Graph allowance (Qwen3.8-Flash-Next: the expert cache's reserve for graph executables) |
| `vram.dspine_head_write_bytes` | beside the weights' arena: `--spec dspine`'s head-write table (the drafter's rank x the vocabulary in BF16), counted in `planned_bytes`; `null` without it |
| `vram.expert_frames`, `expert_cache_bytes` | offloaded experts: the VRAM expert cache's frames and bytes |
| `vram.draft_screen_bytes`, `adapter_bytes` | Beside the weights' arena: the Qwen3.5 family's DFlash2 proposal-head screen, and a LoRA adapter's factors (`--lora`), a loop adapter's factors, entry and mixers (`--loop-adapter`) and an ablation sidecar's direction (`--ablate`; their per-call workspace is in `workspace_bytes`); `null` when the start has none |
| `vram.shortfall` | when the KV reservation beside the weights does not fit (the Qwen3.5 family's sizing), its figures: `required_bytes` (the smallest reservation of an automatic capacity, the requested one of an explicit capacity), `headroom_bytes` (the automatic headroom) and `available_bytes` (free VRAM after the weights); `null` otherwise. The launcher's suggestions read them |
| `vram.headroom_bytes` | VRAM left free for the display and other programs (`--vram-headroom-mib` or the automatic headroom) |
| `vram.planned_bytes`, `left_bytes` | everything planned on the device (the weights, the draft screen and the adapter, the Program's reservation, the expert cache), and what free VRAM leaves beside it, the headroom and the expert cache's reserve |
| `ram.total_bytes`, `available_bytes`, `ram_free_bytes` | physical RAM, what is available now, and the reserve (`--ram-free-mib`) |
| `ram.experts_bytes`, `tier`, `expert_ram_layout` | offloaded experts: the RAM the ledger gives the routed experts; `full` when none is read from the SSD (all in RAM, or with the exclusive layout in RAM or VRAM), `ssd` when part are; and `full` or `exclusive` |
| `ram.pinned_bytes` | the weights the load pins in RAM (offloaded experts, the token embedding with them or with `--embedding-host`, an offloaded vision tower and, on the Qwen3.5 family without offloaded experts, the pinned mirror of the device weights its window evicts: the embedding, the heads, MTP) |
| `ram.host_context_bytes` | the prefix cache's pinned Host tier (`--host-context-mib`, or its automatic size) |
| `ram.ngram_bytes`, `ngram_residency` | Qwen3.8-Flash-Next's n-gram table: in RAM (`ram`, the whole table) or read from its volume (`volume`, the row cache's bytes) |
| `ram.planned_bytes`, `left_bytes` | everything planned in RAM, and what available RAM leaves beside it and the reserve |
| `max_context` | the largest `--max-context` a start accepts with the other options as given: whose smallest reservation fits beside the weights (Qwen3.8-Flash-Next: whose device plan still passes the expert-cache check), within the model's positions (with YaRN); an explicit `--kv-capacity` equal to `--max-context` (the default with `--no-prefix-reuse`) follows it. `null` when no context fits or a check before the capacity's (the RAM ledger's, the dense weights') refused the start |

What is exact and what is estimated (`estimated` is always `true`):

- The start's own code computes everything from the artifact and the options: the weights' bytes,
  the capacity curve, workspace and graph allowance, the RAM ledger (experts, tier, pins, Host tier,
  n-gram table) and Qwen3.8-Flash-Next's device plan and expert-frame sizing. Qwen3.8-Flash-Next's
  start makes these checks before it reads any weight, as it refuses a `--fast-path` candidate or
  `--a8-activations` that does not apply, so `fits` is the start's own decision (the plan compiles
  the chat template as the start's frontend does) and sizes the Program with the fast paths the
  start selects. It counts the device memory a start has taken when it sizes the frames as the
  driver takes it (measured on the RTX 5090 under Windows and WSL2 Linux, 2026-12-07): each
  allocation of 2 MiB or more in whole 2 MiB pages (the weights' arena, a packed copy, the DFlash2
  companion's arena, the 8-bit prompt copies, an adapter's operands, the Program's buffers, which it
  carves from one block, and the expert cache's route log), one 2 MiB chunk for the smaller ones
  together, and one 2 MiB block for the kernel images the first launches load. On the RTX 5090
  (2026-12-07: 22 offloaded starts of the FP8 Qwen4-35B-A3B and five Flash-Next artifacts under
  Windows, with MTP, DFlash2, the LM-head drafter or none, `--ablate`, a loop adapter,
  `--a8-activations`, `--reproducible`, vision, BF16 KV, 8 lanes, a 1,024-token prefill chunk and
  the 1,048,576-token context; the FP8 Qwen4-35B-A3B and two Flash-Next artifacts alike under WSL2
  Linux) that is the free VRAM the start sized its frames from, to the byte, and `expert_frames`
  are the start's. The one exception is a load that packs
  BF16 weights on the device: their packed size depends on the data, so the plan counts its upper
  bound, and where the packed weights take fewer pages than the bound (the IQ3_S, FP8 and FP4-Local
  Flash-Next imports, and the FP8 Qwen4-35B-A3B with BF16 KV or `--reproducible`, which pack more
  of its weights: up to 12 MiB) a start gets up to 2 frames more; the lossless route read 2 MiB
  more than the forecast, with the same frames. With resident experts (the
  Qwen4-35B-A3B Dense8 artifact) the same count gives the start's automatic context.
  Both families' `expert_frames` leave off the 64 MiB chunk per record-size pool a start keeps free
  (a GGUF import's layers have up to seven), and with several pools count the frames they back:
  every layer the same number, so frames beyond a multiple of the layers stay unused. A start reads
  the CUDA kernel images (about 1.5 GiB of RAM) on a thread of its own beside its weight read, after
  its RAM ledger, which counts them as process growth, as the plan does (it launches no kernel).
- The Qwen3.5 family's capacity is resolved against the free VRAM read where a start reads it
  (under Windows with a DXGI budget, at most the budget less the process's usage, which can be GiBs
  below the driver's free figure; a KV sized past it would be demoted to system memory), less
  the weights' arena the plan did not upload (with `--vision-offload on`, in whole 16 MiB chunks: the
  vision window borrows the evicted ones) and the draft screen and adapter it did not allocate (a start
  allocates both before it sizes the KV), each rounded up to the driver's 2 MiB allocation pages,
  and 2 MiB more for the kernel images the start's first launches load; an automatic `kv_tokens`
  and `kv_bytes` follow from it. Measured on Qwen3.8-27B and Qwen3.6-35B-A3B (RTX 5090,
  2026-12-07), that is the free VRAM a start reads, to the byte, with and without the draft screen,
  a LoRA adapter, a loop adapter or an ablation sidecar. Inkling 2's plan counts its weights the same
  way (its arena, its packed BF16 and 8-bit copies and its draft head, each in whole pages, and the
  kernel images' 2 MiB; its adapters come after the start sizes the pool), and checks an explicit
  `--max-context` or `--kv-capacity` against what is left as the start does: on Inkling 2 Mini
  (RTX 5090, 2026-12-07) the plan's context and pool were the start's, and the largest explicit
  context it passed started while 64 tokens more were refused.
- The CUDA Graph allowance is the planned one. The Qwen3.5 family's grows with each executable's
  layer visits (a loop adapter's, at `--loop-default-passes`, the depth its graphs run), LoRA
  sites (a loop adapter's included) and an ablation sidecar's cut lanes. When a start's graphs need
  more, an automatic KV capacity retries once with 1 GiB more headroom (fewer KV pages); the plan
  cannot see that.
- A Qwen3.5 model with offloaded experts (Qwen3.5-122B-A10B) sizes its expert frames from a live
  reading once the Program's allocations exist. The plan takes the weights, the Program's
  reservation less its graph allowance (with the elastic KV region whole, as with every lane's
  context full, and the expert engine's staging and tables) and the MTP drafter's expert pool from
  the free VRAM now; the cache starts larger while contexts are short. Few frames slow decode but do
  not refuse the start. From that estimate the plan and the start alike fit `--prefill-chunk` down
  to the widest chunk whose widest prefill pass the cache lends once every context is full (and, with
  `--reproducible`, at a nominal launch with 3 GiB in use beforehand), and plan the Program there.
- Anything that changes between the plan and the start (another program's memory) changes the start.

## Endpoints

| Method and path | Behavior |
|---|---|
| `GET /health` | Engine readiness |
| `GET /metrics` | Prometheus counters, gauges and latency histograms |
| `GET /metrics?format=json` | JSON snapshot: engine identity, live gauges, totals, and the last 128 terminal requests (an `Accept` that ranks `application/json` above `text/plain` also selects it) |
| `GET /monitor` | each request the Engine holds now: phase, lane, service turn, recovery and progress ([Request monitor](#request-monitor)) |
| `GET /slots` | llama.cpp's slot array, one object per lane, for supervisors written for llama.cpp's server ([Slots](#slots)) |
| `GET /v1/models` | configured OpenAI model alias, effective `max_model_len`, and llama.cpp-compatible `meta` and `chat_template_caps` objects |
| `GET /v1/models/{id}` | lookup of the configured alias, `max_model_len`, `meta` and `chat_template_caps` |
| `POST /v1/chat/completions` | OpenAI-style chat generation |
| `POST /v1/responses` | OpenAI Responses Core generation, state, typed Items, and SSE |
| `POST /v1/responses/input_tokens` | Responses prompt-token count without generation |
| `GET /v1/responses` | a WebSocket upgrade (OpenAI's Responses WebSocket mode, not served) answers `426` with `code: "websocket_not_supported"`, so Codex's built-in provider switches to HTTP at once; any other GET answers `404` |
| `GET /v1/responses/{id}` | retrieve a locally stored terminal Response |
| `DELETE /v1/responses/{id}` | delete a locally stored Response |
| `GET /v1/responses/{id}/input_items` | list that Response's normalized input Items |
| `POST /v1/messages` | Anthropic-style message generation |
| `POST /v1/messages/count_tokens` | Engine-native expanded input-token count |
| `POST /v1/decide` (alias `/v1/systemone`) | typed decisions read from the next-token distribution, with nothing generated ([Decisions](#decisions)) |
| `POST /v1/score` | teacher-forced log-probabilities of a given continuation, with the top-k at every scored position and nothing generated; needs `--causal-scoring` ([Teacher-forced scoring](#teacher-forced-scoring)) |

Anthropic SDKs append `/v1/messages` to their base URL, so their base URL is
`http://127.0.0.1:8080`, while OpenAI SDKs take `http://127.0.0.1:8080/v1`. A client given the
OpenAI-style base URL requests `/v1/v1/...`; every `/v1/...` path above also answers under that
doubled prefix, with the same behavior, errors, and request IDs. `/health`, `/metrics`, `/monitor` and
`/slots` have no `/v1` prefix to double and answer only at the paths shown.

`GET /health` returns HTTP 200 with `{"status":"ok"}` while the Engine can accept work. After an
Engine-wide failure it returns HTTP 503 with `{"status":"unavailable"}`. Temporary queue
saturation does not make the Engine unavailable. The endpoint remains unauthenticated. The server takes its port
before it loads the model, so a request sent during the load, a health check included, is not answered until the server
is ready.

How failures end:

- A unit of work that runs out of GPU memory, or fails an internal check (an unreadable expert
  record), fails the running and paused requests and a request being bound, logs the error with
  `: failed N running request(s); the Engine keeps serving`, and the Engine carries on with its
  queue. GPU memory runs out when another program takes the VRAM the server's automatic sizing left
  free: a kernel's first launch (CUDA loads kernels when they first run), an allocation, or the
  driver paging the server's memory back in then finds none. Those requests end with HTTP 503
  `service_unavailable` (an error event once their stream has started) and the message `out of
  device memory (...); the request can be retried`; `infernix_device_memory_recoveries_total` and
  `live.device_memory_recoveries` count these recoveries. The server then starts again from its weights: the
  prefix cache is emptied, in RAM and on the SSD, because work queued before the shortage may never have run and
  a cached conversation could hold its missing results; each conversation is read again at its next turn, and
  offloaded experts are copied to VRAM again. The same shortage while the server is idle (a resize of the expert
  cache, the periodic save) is recovered the same way and costs no request.
- A unit whose workspace turns out too small for it (an engine defect: the plan that sized the
  workspace missed an allocation, as in GitHub #115) is recovered the same way. Nothing is written
  past the workspace, so only the running and paused requests and a request being bound fail, with
  HTTP 500 `internal_error` (an error event once their stream has started) and a message such as
  `qwen4/layers/39: workspace arena exhausted: 1128448 bytes asked at offset 116083456 of a
  117117696-byte arena (0.1 MiB short)`; the log adds `: failed N running request(s); the Engine
  keeps serving`. A unit wider or longer than a table or the KV pages planned for it (a constrained round past
  its mask slots, say) ends the same way: the check that finds it stands before anything is written.
  `infernix_workspace_overflow_recoveries_total` and
  `live.workspace_overflow_recoveries` count both. A retry of the same request may meet the same
  overflow, so report one with that message.
- Logits with no finite value to sample from (NaN or infinity, a numerical failure of the model's
  execution) fail only the request whose row produced them, with an HTTP 500 `internal_error`
  (an error event once its stream has started), and log `the model produced non-finite logits:
  failed 1 request; the Engine keeps serving`; the other requests of the round continue. The
  prefix-cache entries that request published are withdrawn, so a retry of the same prompt starts
  from what was cached before it; a `--prefix-cache-file` saved while the request ran is deleted
  and written again at the next save. A grammar
  that refuses a committed token, or reaches a position with no legal token, likewise fails only
  its own request, as does any other refusal of a request's own output (a tool call its decoder
  cannot publish). A request the Engine refuses to plan when it first reaches the queue's head (a
  constraint or media item these options cannot serve) fails alone too, logging `...: the request
  cannot be planned and failed; the Engine keeps serving` as a Warning.
- A failure after eight such recoveries in a row, with no successful unit between them, fails every
  queued and running request and stops the Engine. A unit past its workspace or plan that failed at least one
  request does not count toward the eight, so retrying a request that meets one fails that request
  each time and the Engine keeps serving. Any other exception on the worker ends the
  Engine the same way. The log names the cause first, as the error with `: the Engine failed; all
  requests failed`, then each request's failure. Nothing can be served until a restart, so within
  about 250 ms the server stops accepting connections, logs `inference engine failed; server stopped,
  exit status 2`, and `infernix-serve` exits with status **2**. A launcher or service manager can
  restart it on that status; until it exits, `/health` answers 503.
- A CUDA error other than out of memory (an illegal address, a lost device) cannot be recovered
  in-process: the server prints `CUDA_CHECK(...) failed` with the error and aborts (a non-zero
  status other than 2), without final request-log records for the requests in flight.
- A stall, where the Engine holds requests and completes no unit, control row or context
  transaction for 30 seconds (the time a `--prefix-cache-save-mins` save takes does not count toward it), is
  a defect: the server logs one Warning, `no progress for N s
  while holding requests: ...`, naming the request that holds the service turn and what each
  request is doing (its lane, phase, whether it has a unit, a recovery pending, paused and queued
  requests), and an Info line when progress resumes (`made progress again after N s`, the whole
  stall); the `infernix_no_progress_seconds` gauge and `live.no_progress_s` in
  `/metrics?format=json` show the same interval, which keeps counting across the recovery
  retries below and ends only with progress, a successful recovery or an idle Engine. After two
  minutes the Engine heals it as it does an unreadable expert record: the running and paused requests fail
  with `the Engine made no progress for N s while holding requests` (logged as an Error with the
  count), their state is discarded and queued requests are admitted again;
  `infernix_no_progress_recoveries_total` and `live.no_progress_recoveries` count these. A state
  the recovery does not handle now (a binding in flight) is left as it is, with an Error line, and
  the heal is tried again two minutes after each attempt while the requests are still held.
- A step of the Engine that never returns (the GPU driver waits for a completion that does not come) stops
  the Engine's own thread, so nothing above can run. The server watches from another thread: a step older
  than 10 seconds counts in `infernix_no_progress_seconds`, after 30 seconds one Warning says `one step of the
  Engine has run for N s and has not returned`, and after two minutes, if the GPU has also done nothing for the
  last 20 seconds, the server logs `one step of the Engine has not returned for N s and the GPU has been idle
  meanwhile` and the process ends with status 2, like after a failed Engine: no request is answered any more,
  and only a new process can use the GPU again. While the GPU works, or without NVIDIA's NVML to say so, only the
  Warning comes: long work is not a lost step. A step here is a prompt call, a round, the start or the end of a
  request, a restore or the growth of the KV cache. A save of the prefix cache and a change of the RAM and VRAM tiers may
  take minutes on a slow drive: they get the one Warning after two minutes, count in no figure and never end the process.

The listener's port is its own: a second server cannot bind it beside a running one (Windows sets
`SO_EXCLUSIVEADDRUSE`, which also refuses a wildcard bind beside another program's `127.0.0.1`
listener; Linux sets `SO_REUSEADDR` but not `SO_REUSEPORT`). A restart binds at once after a stop. A
port in use stops the start before the model loads, with `cannot bind HOST:PORT: the port is in use
...`, and status 1.

`infernix-serve` exits with status 0 after an orderly stop (Ctrl+C or a termination signal), 130
when a further Ctrl+C exits before that stop finished, 2 after an Engine-wide failure while
serving, and 1 for an invalid command line, any startup, bind, warm-up or listen failure, or
another server exception. Before the server is ready the signal itself ends the process; as
process 1 of a container it then exits with 128 plus the signal's number (143 for `docker stop`).

Every OpenAI-compatible response carries a unique `x-request-id` header, including streaming and
error responses. Anthropic endpoints use their separate `request-id` contract.

A generation SSE endpoint commits its response once the Engine has admitted the request; Messages and Responses
do so at the latest 5 s after the request was queued, admitted or not. Until then the client receives no response
bytes, and the queue's own answers (a queue timeout, an orderly stop) are plain HTTP statuses
([Execution behavior](#execution-behavior)); after it, they are the stream's error event.
A started stream emits a heartbeat after five seconds without a protocol event: Chat Completions a
chunk whose `delta` is empty (before its first output, the SSE comment `: keep-alive`), Responses `response.in_progress`
again (the same response, the next
`sequence_number`), and Anthropic Messages its `ping` event (before `message_start`, the standard
`: keep-alive` comment). A client whose idle timer counts events, not bytes (Codex restarts its timer
only on an event, and an SSE comment is none), so keeps a Responses stream through a long prefill. The
heartbeat changes no generated text, usage, stored Responses or request logs. Accepted connections also use TCP
keepalive and a 15-second retransmission limit (`TCP_USER_TIMEOUT` on Linux, `TCP_MAXRTMS` on
Windows); together with the heartbeat, a dead or unacknowledging peer is normally cancelled within
about 20 seconds, including while the request is waiting (TCP alone until its stream has started) or prefilling. A peer whose TCP stack remains connected and acknowledges data
cannot be distinguished from a reading application; proxies must close their upstream Infernix
connection when the downstream client disappears. A client that stops reading keeps its stream:
the generation goes on, and a write waits up to 60 seconds for the client once its socket buffers
are full (on Linux a zero receive window held for the 15-second retransmission limit can end the
connection sooner) before the request is cancelled as disconnected. A request body may pause as long, 60 seconds, on
its way; one that never arrives whole is a 400 `request_body_incomplete`, logged.

A non-streamed request whose client disconnected answers as far as a client still reads it: Chat
Completions returns the cut answer, which is not kept for reasoning continuation; Responses returns a
`cancelled` Response, which is not stored even with `store: true`; Anthropic Messages, which has no
cancelled message, answers HTTP 499 with `request_cancelled`. A request the server's own stop cuts
answers HTTP 503 (`service_unavailable`) on all three routes, and a stream that has started ends with its
protocol's error event carrying the same code or message, never with a normal finish.

## Models

`GET /v1/models` and `GET /v1/models/{id}` return the configured public OpenAI model alias
(defaults to the loaded model name, overridable with `--model-id`) together with the effective
`max_model_len` and a `meta` object in the shape exposed by `llama.cpp`. The `meta` facts describe
the model behind the alias and the running instance:

| Field | Meaning |
|---|---|
| `n_vocab` | tokenizer token domain |
| `n_ctx` | this instance's configured per-request context ceiling (equal to `max_model_len`) |
| `n_ctx_train` | model native/training context (informational; not the instance ceiling) |
| `n_embd` | model embedding width |
| `n_params` | total logical weight elements over the loaded artifact's distinct weight tensors |
| `size` | encoded weight payload bytes of the loaded artifact |
| `ftype` | dominant loaded weights format (the Infernix quantization name, by payload bytes) |

`n_ctx` is a property of the running `infernix-serve` instance, so it reflects the `--max-context`
that this server was started with, not the model's native context. `n_ctx_train` reports the model's
own trained context separately.

The `GET /v1/models` list (`"object": "list"`) carries its model objects twice, under `data` (the
OpenAI field) and under a top-level `models` with the same array: Codex CLI's model-catalog refresh
reads `models` (reported for Codex 0.155.0-alpha), and without it falls back to guessed model
metadata with a warning.

Each model object also carries `chat_template_caps`, the chat-template capability object `llama.cpp`
reports, with one field:

| Field | Meaning |
|---|---|
| `supports_tools` | the loaded chat template (the artifact's, or `--chat-template FILE`) renders tool declarations into the prompt |

The server measures it once at startup, after warmup, through the same prompt path requests take: it
counts a one-message conversation that declares a probe tool, under a short name and under a longer
one, and the template supports tools when the longer name lengthens the prompt. A template that
ignores tools, or adds a fixed text whenever tools are present without the declaration itself,
counts both alike and reports `false`, as does a template that refuses a declared tool. A request
may still declare tools then, but the model never sees them. Generated tool calls are always read by
the model family's own tool-call parser, so the probe does not test a template that teaches the
model another call format. The Qwen templates, including those in `tools/chat_templates`, write each
declared tool as JSON into the System turn, so they report `true`.

`GET /v1/models/{id}` returns the same object for the single configured alias and a `404` for any
other id.

## OpenAI Chat Completions

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.8-27b",
    "messages": [
      {"role": "system", "content": "Answer concisely."},
      {"role": "user", "content": "What is speculative decoding?"}
    ],
    "max_tokens": 128
  }'
```

The endpoint supports:

- `system`, `developer`, `user`, `assistant`, and `tool` history, plus legacy `function` history;
- string content and ordered text/refusal parts; adjacent parts are preserved without inserted
  separators, and empty wire content remains an empty turn (Mistral 5 Nano's encoding has no empty
  reply: the conversation is encoded without one);
- User `image_url` parts, tool-result `image_url` parts used by compatible clients, and the User
  `video_url` extension using HTTP(S) or data URIs; image detail is omitted, `auto` or `high` (both the
  model's native full-quality preprocessing) or `low` (the picture's longer side capped at 512 px,
  its aspect kept, on every vision model);
- nonnegative `max_completion_tokens` and the legacy `max_tokens` spelling; zero performs prompt
  processing without generation. As an extension (OpenAI rejects it), `-1` means no explicit limit:
  the field is treated as omitted, so the other spelling or `--default-max-tokens` applies;
- `temperature` (`0..2`), `top_p` (`0..1`), presence/frequency penalties (`-2..2`), and signed integer `seed`. A
  value outside its range is refused as sent, before it is rounded to the sampler's FP32, and so is a positive
  `temperature` below FP32's smallest (1.4e-45), which would otherwise run as 0 (greedy);
- the compatible `top_k` (0 or -1 uses the whole vocabulary on Nano and Muse, and on Inkling 2 with `top_p` 1 and
  `min_p` 0 ([Inkling 2 Mini](inkling2-mini.md)); elsewhere it samples with 20. A value above the model's largest, 64 on
  Muse and 20 on every other model, samples with that one, which the server's log says the first time) and
  `min_p` (`0..1`) sampler extensions;
- up to four non-empty stop strings, applied to the answer only: not to reasoning, and not inside a
  tool call, whose arguments are the tool's data (as on the Responses and Messages endpoints). A call
  opens where the tool-call parser opens one: at the model's `<tool_call>` token, and with
  `tool_constraints:"auto"` also at a bare `<function=`, `<invoke` or `<function_calls>` opener; an
  opener quoted in Markdown code is text. It ends at the first `</tool_call>` after the token, or the
  bare opener's own `</function>`, `</invoke>` or `</function_calls>`, outside the calls its value
  quotes (a `<tool_call>` token, then a function opener, up to its own `</tool_call>`), as the parser
  reads them. Closing lines a value spells without the token still end the call there, even when the
  value meant to quote them; a later call opens again. An opener that is never closed, even one written in
  prose, keeps stop strings off to the end of the answer. A call an assistant prefill left open counts
  from the first generated byte. A stop string that ends on the call's opening byte (the token's first, a bare
  opener's last) does not match. The strict parser returns a call followed by other text as text, which
  can then hold a stop string from inside the call. A matched stop string is left out of the answer, or kept at its
  end with vLLM's `include_stop_str_in_output: true`;
- vLLM's `stop_token_ids`: at most 256 token ids of the model's vocabulary (an id outside it is refused with
  `invalid_token_id`) that end generation once generated, in reasoning, answer or a tool call alike, with
  `finish_reason` `stop`; the stop token itself is not published, as the model's end-of-sequence token is not.
  `ignore_eos` (below) leaves them in force. Like stop strings, they cannot be combined with an output
  constraint or constrained tools;
- vLLM's `ignore_eos`: the model's own end-of-sequence tokens no longer end generation, which runs to its output
  limit or a caller's stop;
- `n:1`, text-only `modalities`, and `response_format: {"type":"text"}`;
- non-streaming responses and server-sent event streams;
- `stream_options.include_usage`, optionally shaped by `--usage-chunk-choice` for strict client
  parsers;
- llama.cpp-compatible terminal `timings`, plus opt-in `timings_per_token` and
  streaming `return_progress` observations;
- function tools with optional `strict:true` argument schemas, and free-form `custom` tools, the
  latter served to the model as a single-string-input function under the caller's own tool name so
  callers that dispatch by name keep working. A custom tool's `format` is `text` or a `grammar` object with `syntax`
  `lark` or `regex` and its `definition`, described in that parameter and not enforced; another shape is refused. Two
  tools of one name (a function and a custom tool share the namespace) are refused with 400
  `invalid_tool_constraint`;
- `tool_choice` `auto`/`none`/`required`, named function or `custom` selection, `allowed_tools`, and
  `parallel_tool_calls`; assistant tool-call history, tool-result messages, and legacy
  function-call history (the run of tool results after an assistant turn of several calls must be a
  prefix of those calls, each once, and is rendered in call order, as on the Responses and Messages
  endpoints; a run that skips an earlier call, repeats an id or names another call is refused with
  `invalid_tool_history`, because the template renders results without their ids. Where two of the
  calls share an id, the empty one included, the results are taken by position: one for each call, in
  the calls' order and with its id, else the run is refused. A single call needs no id);
- the top-level `reasoning_effort` field, where the `default` and `auto` aliases resolve to the
  server-configured level; Inkling 2 also takes a number from 0 to 0.99, there or in `chat_template_kwargs`, as its template
  does (0 is `none`; the names stand for 0.1, 0.2, 0.7, 0.9 and 0.99);
- `enable_thinking` and `preserve_thinking`, either at top level or in
  `chat_template_kwargs`;
- Assistant `reasoning_content` and `reasoning` history aliases.

Options whose observable behavior the Engine cannot provide are rejected when they request that
behavior. This includes nonzero `logit_bias`, requested log probabilities, audio input, a file named by
`file_id`, audio output, image detail other than `auto`, `high` or `low`, web search, moderation, low/high verbosity, stored
Chat Completions, and non-empty legacy `functions`.
Each capability rejection identifies the affected field and the guarantee Infernix cannot provide.

JSON mode and JSON Schema use the standard protocol fields:

| Endpoint | Field |
|---|---|
| Chat Completions | `response_format: {"type":"json_object"}` or `{"type":"json_schema","json_schema":{"name":"answer","schema":{...},"strict":true}}` |
| Responses | `text.format: {"type":"json_object"}` or `{"type":"json_schema","name":"answer","schema":{...},"strict":true}` |
| Anthropic Messages | `output_config.format: {"type":"json_schema","schema":{...}}` |

`json_object` requires an object root. Schema mode follows the supplied root type and enforces the
[supported assertions](maintainer/constrained-decoding.md#42-the-json-and-schema-execution-contract), including when
`strict` is omitted or false. Unsupported assertions return HTTP 400 before generation. OpenAI
errors distinguish `invalid_json_schema`, `unsupported_json_schema` and `unsatisfiable_json_schema`;
`param` identifies the request field followed by the schema JSON Pointer. Anthropic uses its
`invalid_request_error` envelope with the schema location in the message. Responses echoes the
selected `text.format` in aggregate responses and SSE response objects.

JSON output uses declared property order and admits JSON's insignificant whitespace, in runs of at
most 32 characters, so a model may write the pretty-printed layout it prefers; this includes the
inside of an object or array `const`/`enum` value (its keys, strings and numbers stay verbatim, its
members in the schema's order). State the desired
content in the prompt; the schema is not inserted into it. Only one output constraint may be supplied.

Schemas support positional arrays (`prefixItems` plus tail `items`) and inclusive/exclusive
`number` ranges. Bounded numbers use exact int64 integers or finite binary64-compatible decimal
and scientific notation with up to 17 significant digits. Bounds must retain their value when the
schema is parsed; numbers requiring greater precision receive `unsupported_json_schema`. A schema may nest
types and references 256 levels deep (a recursive type counts once), a property name may have 1,024 bytes and a
`pattern` 200 groups inside one another; beyond that it receives `unsupported_json_schema` too.
These capabilities and limits also apply to strict tool parameters.

GBNF, choice and regex are available through the Infernix extension `structured_outputs`
on Chat Completions, Responses and Anthropic Messages. Supply exactly one member:

```json
{"structured_outputs": {"grammar": "root ::= \"yes\" | \"no\""}}
```

```json
{"structured_outputs": {"choice": ["positive", "neutral", "negative"]}}
```

```json
{"structured_outputs": {"regex": "(BUG|TASK)-[0-9]{4}"}}
```

Choice returns one literal string, preserving case and whitespace. The list must be nonempty;
duplicate entries have no extra weight, and an empty-string entry permits empty content.
Regex matches the complete content. It supports character classes, groups, alternatives and
repetition; `.` excludes line terminators, `\d`/`\w` use ASCII ranges, and `\s` includes Unicode
whitespace. Empty regex permits only empty content. Anchors are supported at the ends of top-level
alternatives. Lookaround, backreferences, word boundaries, Unicode properties, flags and unknown
escapes return HTTP 400. See the [language contract](maintainer/constrained-decoding.md#41-gbnf--regex--choice).
Invalid choices and regexes use `invalid_choice` and `invalid_regex`, with the request field in `param`.

These constraints apply to answer content; thinking is separate. GBNF supports recursive rules,
Unicode and repetition. All modes support streaming and all speculative backends, including
Qwen3.8-Flash-Next MTP and n-gram copy rounds and Inkling 2's DSpark, DFlash2 and copy rounds (whose turn framing is described in
[its guide](inkling2-mini.md#constrained-output-and-tool-calls)). For assistant
continuation, the grammar covers the existing assistant content plus the generated suffix. Completion uses the model's EOS tokens;
output limits and cancellation can produce an incomplete answer. JSON modes can be combined with
active tools; GBNF, choice and regex require no active tools or `tool_choice:"none"`.
Output constraints reject custom stops. OpenAI errors use
`invalid_grammar` for invalid grammars and `constraint_dead_end` for a reachable prefix without a
legal next token. Anthropic reports these through its `invalid_request_error` envelope.
The `grammar` and `guided_*` aliases are not accepted.

Constrained responses include a Infernix `constraint` observation. `branch` is `undecided`, `content`,
or `tools`; `complete` means the committed language can end, and `terminated` means it accepted EOS.
A complete JSON value can therefore have `complete:true`, `terminated:false` and a length finish
reason. The observation also includes `cache` (`hit`, `built`, `waited`; a Qwen tool request that
compiles no grammar, with no strict tool and no JSON answer beside its calls, reports `hit`), `mask_positions`,
`mask_upload_bytes`, and `timings_seconds` for preparation, a new grammar's compile run beside the
prefill (`compile`) and the time the first mask waited for it (`wait`), CPU mask work and matcher work.
These times are parts of existing request time and can overlap GPU execution. A new grammar (a cache
miss without an assistant continuation) is built and validated during submission, so its errors
still come back before admission; only its token-mask compile runs beside the prefill.
Streaming sends the observation once: the Chat finish/usage chunk, the Responses terminal response
object, or Anthropic `message_delta`. Unconstrained responses omit it.

Semantically neutral fields do not make an otherwise executable request fail. All-zero
`logit_bias`, `logprobs:false`, `top_logprobs:0`, `verbosity:"medium"`, empty legacy tool controls,
text-only `audio` configuration, and `prediction` are accepted without changing Engine execution.
Metadata, user/safety identifiers, service-tier and prompt-cache hints are likewise advisory.
Unknown top-level fields are ignored.

A string `name` on a message of any role is accepted and ignored, as llama.cpp does: agent
frameworks stamp names onto system, assistant and tool messages, and the Qwen chat templates have no
place for a participant name. It does not participate in tool identity, prompt rendering, or output,
so two participants that share a role are not told apart. Non-string values are malformed. The
legacy `function` role keeps `name` as the function name; it is kept with the result and does not have to match
the call it follows, so trimmed or edited histories are accepted.

For commonly generated OpenAI-compatible payloads, `repetition_penalty` is accepted only at its
neutral value `1`, and `mm_processor_kwargs` when empty or containing only null values. String-form
image/video URLs are also accepted. vLLM's `min_tokens` is accepted only at `0`
(`min_tokens_not_supported` otherwise), and `bad_words` and `allowed_token_ids` only as empty lists
(`bad_words_not_supported`, `allowed_token_ids_not_supported`): the Engine has no transform that withholds tokens
from sampling, so a request that sets one is refused rather than answered without it.

Malformed protocol values return field-specific HTTP 400 errors. Invalid media sources, bytes, or
decoded content use `invalid_media`; remote fetch and timeout failures retain their dedicated
server-error codes. Failures in the normalized prompt contract use `invalid_prompt`; typed capacity
and availability failures retain their dedicated codes. Internal invariant failures are not
relabeled as client input errors.

The request `model` must equal the public model ID: the artifact `metadata.name` by default
(falling back to its architecture name when absent), or the explicit `--model-id` override. With
`--any-model-name` any non-empty name is served (a client's hard-coded or default name, such as
`gpt-4o-mini`), on Chat Completions, Responses, Responses input tokens and decide; the response and
the request log report the public model ID, as OpenAI reports the snapshot an alias resolved to.
`/v1/models` and `/v1/models/{id}` still list and retrieve only the public model ID.
Reasoning is returned separately, under both `reasoning_content` (SGLang and earlier vLLM) and
`reasoning` (current vLLM) with the same text, in messages and stream deltas alike; answer text
remains in `content`. A model that thinks in several blocks (Inkling 2) may write reasoning after answer
text: a stream then sends those reasoning deltas after content deltas, and each field's deltas join to
the whole response's field (all of the turn's reasoning, in order).

For non-strict tools, the JSON types a top-level tool-parameter schema admits guide conversion of
Qwen's untyped parameter text. They are read from its `type`, the values of its `enum` or `const`, a
local `$ref` (such as Pydantic's `{"$ref": "#/$defs/Status"}`), `allOf` (each branch narrows them), and
`anyOf`/`oneOf` (the union of their branches, when every branch names types), so a string enum's value
`"1"` stays the string `"1"`. They do not decide whether structurally complete markup is a tool
call. String-admitting values remain strings, including the empty string, except that the text `null`
is the null value where `null` is admitted too. An empty block for a
declared non-string parameter is omitted. Admitted JSON values retain their JSON type;
case-insensitive boolean text is normalized to `true` or `false`, and Python's `None` (in any case)
is the null value where a type that admits no string admits `null` (such as `["integer","null"]`). An
array or object whose strings hold raw control characters (a real line break or tab inside a
multi-line edit, which strict JSON refuses) is read with them escaped, so it keeps its JSON type. For
a parameter whose type admits an array or object, a value refused because a quote inside one of its
strings is left unescaped is read with each quote that has a word character (a letter, a digit, `_`
or a non-ASCII character) on both sides escaped, as in a Hebrew abbreviation or `5"x7`, when that
gives an array or object the type admits; a JSON quote never sits between two word characters, so
valid JSON is never changed, and a quote with anything else beside it is not repaired. A call whose
only parameter is `arguments`, which its declared tool does not declare, with a JSON object as its
value has that object as its arguments: the model wrote the tool's whole argument object as one
parameter. A declared `arguments`, any other value, a second parameter or a tool the request does
not declare keep the parameter; `tool_call_parse.arguments_unwrapped` and
`infernix_tool_call_arguments_unwrapped_total` count the unwrapped calls. A nonempty schema mismatch
remains a structured call: valid JSON retains its represented type and other text becomes a JSON string so
the tool consumer can report the validation error and continue the agent loop. Schemas that name no
type this way (no type keyword, an invalid type name, a remote, missing or circular reference)
retain untyped inference: a value that is JSON becomes that JSON value, and any other text a string that keeps
its white space, as a declared string does; so do the values of a tool or a parameter the request does not
declare. Infernix does not apply defaults, enforce required
properties, or perform recursive JSON Schema validation on this route. A call that leaves out a
property its tool's schema lists under `required` is published as the model wrote it (a value it
did not write would be invented); `tool_call_parse.required_arguments_missing` and
`infernix_tool_call_required_arguments_missing_total` count such calls on every route and model,
Basic protection's included (it keeps a call's form, not its schema; a strict tool cannot omit one).

On the unconstrained route, string parameters preserve function/tool-call markers and balanced nested
`<parameter=...>...</parameter>` text as value bytes. The Qwen wire format has no delimiter escape,
so a standalone `</parameter>` ends a value only when whitespace and then another parameter, the
function's closer, or the end of the output (which may fall inside that tag) follow it; any other one
is value text, such as a shell command that echoes the markup. When the call's own closers follow it
and then other text that is not another call, a later closer that ends the call makes those closing
lines value text: a file whose content documents the call format keeps them, and so does a command
such as `echo '</parameter></function>'`. The search for that later closer skips the calls the value
quotes (a `<tool_call>` token and a function opener, up to its `</tool_call>`) and stops at any other
`<tool_call>` token. An unmatched nested parameter opener, or a quoted
closer followed by another parameter's opener, cannot be represented unambiguously and makes that
tool-call region ordinary content. Only an opener of the closer's own spelling is nested: the `<param name="x">` of a
C# documentation comment in a `<parameter=...>` value is plain text, balanced or not. Later content is still examined:
the first tool-call region (any accepted marker form) that parses becomes the structured turn, and any
quoted markup before it stays ordinary content. A marker inside a parameter value that a region which
did not parse read is that value's text, never a later candidate: the model writes a quoted
`<tool_call>` as its token, so a file documenting the call format holds whole calls. A value no closer
ends runs to its call's own closing lines where the output ends or another call begins (the calls it
quotes skipped), else to the end of the output, so a cut write of such a file never runs a call quoted
inside its value, nor does a call rejected for its tool name. A value that quotes a call's closing lines
and then a call stays ambiguous when the output is cut before the value's own closer: those closing
lines end the value there, and what follows reads as prose and a call. The cost: a call the model
abandons inside a value and then writes again is text too (with `--tolerant-tool-calls` and a cut
generation, the first call is kept cut, holding the second).
One `<tool_call>` may hold several `<function=...>`
blocks in a row before its `</tool_call>` (Qwen models sometimes write them so); each is a call, and a
malformed one among them fails the region like any other. A marker inside Markdown code of the answer is a
quoted example and stays content even when it is a complete call, on this route and on the
constrained route below. Code follows CommonMark's rules: a
```` ``` ```` or `~~~` fence, from its opening line until a line of the same character at least as
long with nothing after it; an indented code block (four or more columns of indentation after a blank
line, a heading or the start of the answer; right after a line of text an indented line continues
that paragraph); and a code span, closed only by a backtick run of its opening length. Block quotes
(`>`, at any depth) and list items (`-`, `+`, `*`, `1.`, `1)`) are containers: inside one, columns
count from the container's content, so a fence in a quote (`` > ``` ``) or an item, and indented
code four columns past an item's content, are code there, while a list item's paragraph continued four
columns in after a blank line (`- Step:`, a blank line, then the call indented four columns) is the
item's text. A line that does not repeat a quote's `>` or an item's indentation ends the container (and
a fence inside it), unless it continues the container's paragraph. Up to eight nested containers are
read (consecutive quotes count as one); deeper ones are text. A marker at the start of a line or of a
container's content (after at most three columns of indentation) is never inside a span opened on an
earlier line: a response cannot know that such a backtick run is never closed (CommonMark then makes
it text), and a stray backtick in a sentence before the call must not turn the call into text. A marker
after a closed fence, or after a sentence on the same line, still opens a call.

The model's `<tool_call>` token after text on its line, inside a code span still open (``the stray ` first:<tool_call>``),
waits for what follows it, since only a span that closes makes the call a quoted example. When the model ends its turn right
after the complete call, or after more calls, they are calls; when its closing backticks, or any other text, come after
the call's `</tool_call>`, everything is content, and so is a call the output limit, a stop string or a cancellation
ended the response at. These calls are read strictly, with or without `--tolerant-tool-calls`, and need the model's own
form (`<function=NAME>`, then its parameters). A call that a value of such a call quotes is that value's text, as in any
call, and on the constrained route the constraint opens no call at its token. The value is known by the model's framing:
the function, the first parameter and the value each begin on a line of their own.
A stream sends nothing from the token on until this is settled, then the
whole calls or the withheld text. No constraint held such a call while it was written, so on the constrained route
below it stays content where it names a `strict` tool or is one more than a request without parallel calls takes. A call
at the end of the response that stays content for one of these reasons, or because it does not parse, is logged at
Warning severity.

The model's `<tool_call>` token also opens a call
straight after a fence's run (three or more backticks or tildes starting the line, nothing between), whether
that run would open a fence or close the open one: the model closes its code on the call's line (a
Qwen4-35B-A3B output closed a file it had shown that way, and its call was published as text), while a
quoted example usually puts the token on the next line or in a code span. The cost: a quoted example that
puts the token on the fence's own line (```` ```<tool_call> ```` with the call on the lines after), or quotes
it in a three-backtick span at a line's start (```` ```<tool_call>``` ````), opens a call. An info string or a
blank between the run and the token, a run shorter than the open fence's, and a bare opener after a run stay
code.

By default the unconstrained parser keeps that all-or-nothing behaviour (Qwen4-35B-A3B's default is the
reverse, below). With `--tolerant-tool-calls on` the server recovers a call instead when the model adds a suffix after a
complete call, a second call is malformed, a single final call is cut by the output budget before
its closing tags, or the closing bracket after the function name is missing: the recovered call is
reported structurally with a `truncated_tail` diagnostic (logged at Info severity) rather than
demoted to text, and an undeclared tool name stays structured for the consumer to judge. A value cut
inside its closer keeps no part of it: a trailing line break and start of `</parameter>` (such as
`\n</param`) is dropped, so a cut file write or command ends with its own last byte. An output cut
inside the tag after a complete closer (the call's `</function>`, or the next parameter's opener)
keeps that value whole and the call cut there. A final
call is kept cut only when the generation was cut short (the output limit, the context window, or
a cancellation); when the model itself ended the turn inside a parameter value or before the
function's closing tag (its end-of-turn token, or a stop string), the call may be missing input, so
it is returned as text with the `truncated_tail` diagnostic instead, and the finish reason stays
the turn's own (`stop` / `end_turn`), not a tool call.

Tolerant mode also reads a drifted function opener inside `<tool_call>` as `<function=NAME>`: a
doubled or dropped `<` or a leaked `<|im_start|>` before it, `<=NAME>`, `<function:NAME>`
(`<invoke:NAME>`) and a bare `<NAME>` (closed by `</function>` or `</NAME>`). The forms without
the `function`/`invoke` keyword followed by `=` or a space are calls only when `NAME` is a declared
tool; for any other name, or with no tools declared, the region stays text. `<function =NAME>` is
ordinary markup in both modes. Inside a call, a parameter opener that lost its keyword, `<=NAME>`
(where the next `<parameter=NAME>` belongs, or first in the call), reads as `<parameter=NAME>` when
the call's tool declares `NAME`; otherwise it stays text of the value it follows, and the strict
parser keeps it as value text too. A repaired opener reports `tolerant_recovered`.

When the closers in a value do not balance its openers and the output ends with a call's own closers,
tolerant mode reads the value within its call (up to the `</function>` that ends the call where the
output ends or another call begins). A `</parameter>` the grammar continues from ends it, so a value
that quotes an unmatched opener, such as `echo '<parameter=x>'`, keeps it. In a value that starts with
its line break (the model's framing), a `</parameter>` on the same line as a nested
`<parameter=...>` before it closes that inline pair and is value text: a file that documents the call
format holds `<parameter=limit>25</parameter>`. After such a pair, a line holding only the opener of a
parameter the tool declares and the call has not given is the call's next parameter: the model
skipped the value's closer before it. When no closer ends the value, the model skipped its closer,
or the closer lost its `>`: the value ends at the first later line that opens a parameter the tool
declares and the call has not given, else before the call's `</function>`, and a trailing
`</parameter` without its `>` is dropped. A call the value quotes, opened by a `<tool_call>` token and
a function opener, is value text up to its `</tool_call>`: none of its closers ends the value, and
none of its lines is the call's next parameter, so an output cut right after a quoted call's closing
lines leaves the value's call cut there (kept only when the generation was cut short), never complete
with the rest of its value lost. A call read either way reports `tolerant_recovered`. Any
other opener on a line of its own (`Example:\n<parameter=limit>\n25\n</parameter>` then `</function>`)
is the same bytes as a quoted unmatched opener, and keeps that reading. A parameter name holds no
line break or `<` (as the constraint's names do not), so a parameter opener that lost its `>` is not
read as one in either mode: that region stays text.

Tolerant mode also recovers calls the model wrote inside its thinking when it ends the turn with
its stop token without closing the thinking, so no call reached the answer. Under the default
`--end-in-thinking refuse` neither the call token nor the stop token can be produced inside thinking (see
below), so this applies with `allow`. If, from some marker to
the end of that thinking, there is nothing but complete calls to declared tools (parsed strictly),
those calls become the structured turn (logged at Info severity); a marker inside a parameter value
of an earlier marker's region is that value's text, as in the answer. The thinking before them stays
reasoning and is never published as content. Nothing is recovered when the thinking was closed,
when the turn published any content, when it ended at the output limit, context capacity or a
cancellation, or when prose or a cut call follows the last call. Constrained tool output (below) is
well formed by construction and does not use either recovery.

Markers that are tokens of the model's vocabulary are recognized by the generated token, never by
their spelling. Generated reasoning ends at the model's `</think>` token wherever it appears, with or
without a following line break, and `<tool_call>` opens a call only as the model's `<tool_call>`
token, on both the constrained and the unconstrained route and in the recovery from unclosed
thinking. A `</think>` token after the reasoning has closed (or in a turn without reasoning) is
stray framing and publishes nothing, so it never enters the history a client sends back (inside a tool
call it is text of the call, such as a parameter value that quotes a chat template, also after a
`</tool_call>` that the value quotes, and in an answer under an
output constraint it is text the constraint admitted, such as part of a JSON string); the CLI's raw
output (`--raw-output`, preserved special tokens; the server has none) keeps its bytes. The same spellings written with ordinary text
tokens (for example while the model discusses a chat template) stay text in their channel. The model writes the marker tokens when it
quotes them too: a quoted `<tool_call>` token stays text by the Markdown code rule above, inside a
parameter value (above), or when its region does not parse, and a quoted `</think>` token ends the
reasoning. Leading whitespace of
the answer after `</think>` is dropped; with an output constraint the grammar requires exactly `\n\n`
after the token, and only that separator is dropped. The wrapper-less forms agent harnesses drift
into (`<function=...>`, `<invoke ...>`, `<function_calls>`) have no token of their own and are read
by their spelling on the unconstrained route, except directly inside a `<tool_call>` spelled with
ordinary tokens, which stays text. An assistant prefill is the client's text, so a `<tool_call>` it
spells is the opener of the call it continues.

**Qwen4-35B-A3B** (`Qwen4MoeForCausalLM`) runs `--tolerant-tool-calls on` unless the option is given (for now): the
parser described above, with every normalization and recovery it makes; `off` is its strict form, as for the other
models. Its release's reference parser, `qwen4_detector.py` (SGLang's `--tool-call-parser qwen4`), reads a well-formed
call alike, except where the conversion above differs from its schema rules: an integer property keeps an integral
number as written (`5.0`, where the reference gives `5`); a value that is JSON, or a boolean in any case, keeps that JSON
type for a property of another type (the reference keeps such text as a string); `null` is the null value wherever the
property admits it; an empty value of a non-string property is left out (the reference keeps `""`); and an enum that
mixes types is a string property. Whitespace held before the first call is not part of the answer text, and a
`<tool_call>` inside Markdown code is answer text (the reference starts the calls there). On malformed output the
reference reads every call it can find and drops the region's other text; here the strict form keeps such a region as
text and the tolerant form recovers as described above (after a complete call it drops the rest of the region as a
suffix, a later call too, reported as `truncated_tail`), and on the unconstrained route a parameter key is stripped of
surrounding whitespace, closing lines followed by more value text are the value's, and a value keeps its `\r\n`.
`infernix_qwen4_tool_calls_test` reads the release's golden turns on both routes.

### Tool calls of Muse Glimmer 1.5

Muse Glimmer addresses a message to a tool and frames the call in tags, `<atem:invoke name="NAME">` with an
`<atem:parameter name="KEY">` a value, inside `<atem:function_calls>`. The parameter's schema says whether bare text is a string: its types
are read as for the Qwen models, unions, references and the variants of a root union included. Where it admits none, a value that is JSON
is published as the model wrote it, so a number keeps its digits; so is one that is none of the strings an `enum` or `const` lists beside
another type. Beside strings that a length limits, text that is too short or too long for them, or falls between the lengths that two
branches of a union allow, and is a value of another type the parameter admits is that value; an integer may be written `1.0` or `1e3`
and pass 64 bits. A `pattern` is not tried: beside strings one limits, that holds for all such text of a `strict` tool.
A number past the range of a double is text. Give a `strict` tool `additionalProperties:false`: where it allows further
parameters, an optional one that the call has passed over can still come among them with any value, and the text of a further one is read
as JSON where it is JSON, whatever type the schema gives it. The model often ends a call right after its last parameter, without the
closing `</atem:invoke>` and `</atem:function_calls>`: such a call is whole, and so is one that ends within those tags. By default
any other message that is not one such call to the tool it names is text. With `--tolerant-tool-calls on` the server also reads:

- several invocations in one message, each a call;
- a missing wrapper, invocation opener or closing tag around complete parameters, tag names in other quotes or none, and a message that
  is the arguments' JSON object;
- a tag that names another tool than the message does: the declared one of the two is called. A tool the request does not declare stays a
  call for the client to judge, if its name is one the API takes back (letters, digits, `_` and `-`), else text;
- a declared tool's name behind a namespace, such as `functions.NAME`;
- a value without its closing tag, up to the next line that opens a parameter the tool declares and the call has not given, else to the
  invocation's end. A message that can be read with every value ending at its first closing tag is read that way.

Such a call reports `tolerant_recovered`. Text after a complete call, or a later call that cannot be read, is dropped, unless it holds the
closing tag of a parameter or an invocation: the call before it may then be one that a value quotes, so the message stays text. A last call the
output limit or the context window cut keeps its whole values and what there is of a text it was writing (a cut number or other JSON value is
left out); both report `truncated_tail`. A message the model itself ended inside
a call may lack input, so it stays text with `truncated_tail`, as does a cut one that reads two ways. With `--end-in-thinking allow`,
calls that make up the end of a reasoning the model ends its turn in are called too, if the turn published nothing else; one after
a call that cannot be read is taken for part of its value and is not, nor is a call whose value holds another, nor any in a reasoning that
goes on for more than 1 MiB from its first `<atem:function_calls>`. A call the model writes into its answer, without addressing the
tool, stays text.

Under the [tool constraints](#tool-constraints), which are on by default, a message holds one invocation that names each parameter at most
once. They let it end where the call lacks its closing tags alone; a `strict` tool's call must hold what its schema requires by then.

### Tool constraints

The three protocols share one constrained tool implementation:

| Choice | Generated calls |
|---|---|
| `auto` | Text or calls; zero to many |
| `none` | No tool calls; declarations remain in the prompt |
| OpenAI `required` / Anthropic `any` | One or more calls |
| OpenAI named function | Exactly one call to that function |
| Anthropic named `tool` | One or more calls to that tool |
| OpenAI `parallel_tool_calls:false` / Anthropic `disable_parallel_tool_use:true` | At most one call; exactly one when a call is required |

Inkling 2 applies the same choices to its own call blocks (JSON in `<|content_invoke_tool_json|>`, described in
[its guide](inkling2-mini.md#constrained-output-and-tool-calls)); the `<tool_call>` and parameter rules below are the
Qwen models'. Constrained calls stream on every family.

OpenAI `allowed_tools` supports `auto` and `required`; on Chat Completions an entry is
`{"type":"function","function":{"name":...}}` (a `custom` one likewise; the Responses form, `name` on the entry itself,
is taken too) and resolves by tool name whatever kind it was declared as; on Responses an entry naming a tool as the
other kind (a declared function as `custom`, or the reverse) is a 400 `invalid_tool_choice`. Selection changes generation permissions,
while all declarations retain their original order in the prompt. Requests with tools enable
**basic structural constraints by default**, including ordinary `auto` calls without `strict`.
The model can answer normally or start a tool call; a call must use the model's tool framing and a
declared function name. A `<tool_call>` token inside Markdown code of the answer (the rules above)
is a quoted example: the answer goes on as text and the token's spelling publishes as content, unless
the code span around it never closes and the response ends with the call.
While the model is thinking, the constraint refuses the `<tool_call>` token: a call written inside
the thinking would never run, and the turn cannot end before the thinking closes, so the model
closes its thinking first and calls after it.

With `--tool-parameter-names declared`, a non-strict tool that declares parameters names only those,
each at most once and in any order (a tool that declares none keeps open names, and the prompt is
unchanged). Mistral 5 Nano applies the rule to the top-level keys of each call's JSON arguments.
The values can be any JSON, including nested objects with other keys. Every parallel call gets
its own set of names. Strict tools still use their schema.

In Qwen's markup, a value then also keeps a `\n</parameter>\n<parameter=NAME>` line whose NAME its call
cannot take, one the tool does not declare or the call has already given, as its own text: an edit to
a file that quotes a tool call keeps that quote in its value instead of ending there, while a declared
name not given yet opens that parameter (candidates ZA-01). The constraint's masks and the
decoder apply that rule, streamed or whole, so a line that opens a
parameter is followed by that parameter's value line, never by more text. A quoted line naming a
declared parameter not given yet still ends the value. The unconstrained routes parse as before.

Without it, non-strict parameter names and order remain open. Their schema supplies the existing value
normalization hints; it is not compiled as a strict constraint. Open objects, root unions, and
unsupported schema assertions therefore remain usable. A root `oneOf` / `anyOf` of object variants
(a zod or Pydantic discriminated union) supplies its variants' properties as hints too: a name takes
the union of the types its variants give it, so a string-typed field keeps `2026` or `true` as text;
a variant that leaves it untyped, or a branch that cannot be read, leaves the value text to decide.
A generated value nested deeper than 256 arrays or objects is kept as text (a JSON string, counted as
a schema mismatch), so no call reaches a client as a tree too deep to serialize; a `strict:true` value
streams as the model writes it, so there the request ends with an error at the 257th level.
A call names each parameter at most once (the constraint refuses a repeated name), so the published
JSON object, streamed or whole, contains each key once. `strict:true` additionally enforces the
parameter contract below.

Top-level `tool_constraints:"auto"` opts into request-driven constraints: ordinary non-strict
`tool_choice:"auto"` then uses free generation. Strict tools, selection/count restrictions, and
`tool_choice:"none"` still enforce their requirements. `tool_constraints:"basic"` is the default. Free generation reads
a bare call opener by its spelling, so under `auto` text that the model repeats, a web
page among it, can become a tool call, which `basic` does not allow (there a call needs the model's own `<tool_call>`
token); ask for `auto` only where the client decides what a call may do.

With JSON object/schema output, `auto` permits either a JSON answer or a complete tool-call sequence.
Required/named choices permit calls for that turn; after supplying the tool result, use `auto` for
the final JSON answer. `none` permits only JSON. The JSON schema is validated on every turn.
This combination enforces tool framing even with `tool_constraints:"auto"`; `strict` continues to
control argument-value validation. Tool markers inside JSON strings remain ordinary string data.

A function's `strict:true` also constrains its argument values against its schema. Its parameter
root must reduce to a `type:"object"` schema with `additionalProperties:false`, including supported
`allOf` and local-reference combinations. Inkling 2, Mistral 5 Nano and Muse Glimmer 1.5 also take one that
leaves `additionalProperties` open.
Properties are emitted in declaration order (on Inkling 2 in the order of their names, as its template
writes a call back); optional properties may be omitted. Root
const/enum/unions are not supported. Values use the supported JSON Schema subset described above.
Top-level pure string parameters use raw text and preserve whitespace. A nullable string (a type list
of `string` and `null`, an `enum` or `const` of strings and `null`, or an `anyOf`/`oneOf` of such
strings and null: OpenAI strict mode's form of an optional field) is raw text too, and the text `null`
is the null value: the grammar admits the string's own values (its enum members, or text within its
bounds and pattern) and `null`, even where those bounds or that pattern refuse it. An enum or const
that lists the string `"null"` beside null is rejected, since its raw text is the null value's. Other
values use JSON; any other top-level string/non-string union (such as string/integer) is rejected
because the Qwen parameter format cannot distinguish those branches. Such unions inside JSON objects
or arrays are supported.
A raw value holds the delimiter `\n</parameter>` only inside the whole call's closing lines
(`\n</parameter>\n</function>\n</tool_call>`) that more value text follows, as in a file that documents
the call format: the call ends where the output then ends or a newline and the next call's token
begin (the token is not admitted straight after the closing lines), so a streamed call's last
fragment arrives with that next token or with the end of the turn. Such a free-text value (any value
of a non-strict tool, or a strict string without a pattern, length bound or members) may also quote
whole calls, as an edit or a file that documents the call format does: the model's `<tool_call>` token
followed by `\n<function=` opens a quoted call, which is the value's text up to its closing lines, so
none of its parameter lines or `\n</parameter>` closers ends the value. After a quoted call's closing
lines, a newline and the `<tool_call>` token open another quoted call (not the next call), other text
continues the value, and the end of the output closes the call, unless the output was cut (token limit,
context or cancellation), which leaves the call cut. After a quoted parameter's closer, a line opening
a parameter that the outer call declares and has not given yet ends the value and opens that
parameter, as a snippet that stops inside a quoted parameter needs; any other parameter line there is
the quoted call's text. Otherwise a value cannot hold `\n</parameter>` followed by a parameter opener;
a string with a length bound or a pattern cannot hold the closing lines either. Unsatisfiable required
values are rejected.
Integer arguments use signed 64-bit values; number arguments use finite binary64-compatible
representations. Unsupported schemas fail with HTTP 400 before generation.

For `auto` without JSON output, text can precede the first call. Required/named choices start directly with calls
(after thinking, if enabled). Once a constrained call starts, the suffix consists of complete calls
and model EOS. Active tool constraints require model EOS and reject custom stop strings.
For ordinary non-strict auto calls that need custom stops, select `tool_constraints:"auto"`.
Token limits and cancellation can still stop generation: only completed calls are published.
A constrained turn cannot end inside a call, so a model that lost its way in one could write to its output limit. The server therefore
ends a turn, constrained or not, whose calls only repeat themselves: every 256 tokens of the calls it looks whether their last 8,192
bytes are one text at least four times over, or their last 32,768 with every number read as the same one. That turn ends as at
the token limit (`length`/`max_tokens`): the calls completed before it stay, and the open one is never called. The console line says so,
and `tool_call_parse.repeated_call_text` and `infernix_tool_call_repeated_text_total` count it. A JSON answer (`response_format`,
`text.format`, `output_config.format`) is watched the same way inside each of its strings, the one place where its grammar does not let the
model stop: `tool_call_parse.repeated_answer_text` and `infernix_constrained_answer_repeated_text_total`. Rows of an array that
repeat are left alone.
A later call truncated by the token limit keeps `length`/`max_tokens`/Responses `incomplete` as the
terminal status.

Streaming publishes a constrained call as it is generated: its name when the function opener is
complete, then its arguments JSON in fragments, which concatenate to the arguments of the complete
call. A string value streams as it is generated (a strict string parameter, or a non-strict one whose
declared type admits strings); a strict JSON value streams verbatim; a value whose JSON depends on all
of it (a nullable string, a non-strict declared non-string type, or no declared type) arrives when its
parameter closes, and the members of a lone undeclared `arguments` object (above) when the call closes.
Mistral 5 Nano and Inkling 2 write their arguments as one JSON object, which streams as they write it; in it the escape of
a lone surrogate, which no request could send back, becomes that of U+FFFD. Muse Glimmer 1.5 follows the Qwen rules, but a
strict value that is no text arrives when its parameter closes too.
A call cut by the token limit or the context keeps the fragments it streamed (its arguments
are then incomplete JSON) and closes with the terminal status; it stays out of the aggregate response,
its text included, and of stored history. Each protocol renders the steps in its own events (below). Free tool output
(`tool_constraints:"auto"` without a constraint that applies) still publishes its calls whole in the
terminal event sequence, since a malformed region there reverts to text.
Assistant continuation may finish a partial call; a prefix containing a completed call (in its text,
or as a structured call on the final assistant message), or ending with
closing lines on which the output could end the call, is rejected (a quoted call's closing lines and
their newline leave it open). The call such a prefix began streams from its start, prefix included.

Messages enter the selected template in their input order. The maintained Qwen templates keep
system/developer messages at their original positions. Where the selected template cannot render an
instruction role at its position, that turn is rendered under a role it does accept — a later
system or developer turn under `user`, a leading developer turn under `system` — and only the
role changes: the text, the number of turns and their positions stay as they arrived, and a
leading system turn is never touched, so the conversation's prefix-cache anchor is unchanged. A
template that refuses a system turn at every position is stating its own rule about instructions
rather than placing one, and the request fails as that template asks. The lowered turn count is
`instruction_role_lowerings` in the preparation block of `--request-log-jsonl`; `infernix-serve` logs
a `chat template` line at info the first time a request has a lowered turn, and both `infernix-serve`
and `infernix` list the roles the loaded template lowers at startup with `--log-level debug`. Pass
`--chat-template tools/chat_templates/qwen3_8.jinja` to render every turn under its real role. A
lowered turn counts as a user query for a template that selects its thinking history from the last
user turn, so `preserve_thinking: false` can drop earlier `<think>` blocks that the maintained
template keeps. A final assistant message is an assistant
prefill: generation continues that turn in place instead of opening a new assistant turn. Because
a reasoning opener cannot be continued, a prefill that carries media or whose thinking is not
explicitly disabled (top-level or `chat_template_kwargs` `enable_thinking`, or
`reasoning_effort: "none"`) is refused with `invalid_prompt`. That rule is the Qwen models'. Muse Glimmer 1.5 and Inkling 2
continue a prefill that holds answer text and no tool calls, and Mistral 5 Nano, which cannot turn thinking off, takes one
sent without that switch.

Mistral 5 Nano's own encoding (without `--chat-template`) has no form for some of the histories the endpoints accept. It writes
a late system or developer message, and the tool results a trimmed conversation begins with, under the user role. A call
without a result gets an empty one, and an empty user message precedes a new reply that directly follows another. Muse
Glimmer 1.5 needs none of this: its template names a result without its call by the call's id.

Prompt-bearing JSON objects retain their received member order through request parsing and prompt
rendering, including tool schemas and historical tool inputs. A Chat Completions function tool reaches the
model's chat template exactly as the client sent it (every member, unknown ones included, in its order), as the
reference template reads it; Responses and Messages tools reach it in the reference form, `name`, `description`
and `parameters`, with `strict` only when the client sent it. Canonical model-origin tool arguments
retain that member order in aggregate and streaming responses, so an unmodified replay reconstructs
the same ordered tool call. Infernix does not canonicalize semantically equivalent JSON: if a client
reorders members, inserts defaults, or otherwise rewrites a tool object, the changed rendered input
does not match the model-held endpoint and can reuse only an earlier exact cached prefix.
Generated token segmentation can also differ from re-encoding the same text, limiting prefix reuse.

`--chat-template FILE` selects a local Jinja template; by default, the server uses the template
stored in the artifact. See the [CLI guide](cli.md#text-input) for an example.

Only markup the chat template writes itself becomes control tokens. Every request string the
template receives is encoded as ordinary text: message content of every role, assistant reasoning
history, tool-call names and arguments, tool definitions and ordinary template kwargs. A spelling
such as `<|im_start|>`, `<|im_end|>`, `<think>` or `<|image_pad|>` there becomes ordinary text
tokens, so it cannot open, close or imitate a turn, reasoning block or media item. This differs
from Hugging Face `apply_chat_template` plus the tokenizer and from vLLM, which turn such spellings
into control tokens wherever they occur, so a prompt that contains them gets different token ids
here; a prompt without them encodes exactly as one tokenizer pass over the rendered text. Media
placeholders come from the template and bind to actual image/video inputs, the first placeholder to
the first image. A request with two or more images, or two or more videos, is therefore refused when
the template renders them in another order than the request's, or when their order cannot be shown.

`chat_template_kwargs` passes a JSON object to the template in Chat Completions, Responses and
Anthropic Messages. Values duplicated in typed request fields must agree. Null standard options
mean unspecified; other null values remain `none`. Messages, tools, generation mode and tokenizer
special tokens cannot be overridden through kwargs.

`--default-thinking-budget N` sets a positive default thinking-token cap for requests that start
in thinking mode. Non-thinking requests receive no cap. It may coexist with `--no-thinking`
because requests can explicitly enable thinking. Anthropic
`thinking:{"type":"enabled","budget_tokens":N}` overrides this default for that request, and so
does a top-level `thinking_budget_tokens`, `thinking_token_budget`, `thinking_budget` or
`reasoning_budget_tokens` in Chat Completions and Responses (the names other servers' clients send;
two of them must agree). There, a positive N caps that request's thinking, `0` disables thinking
(rejected with `enable_thinking: true`), and `-1` keeps the server default.

Add `--default-thinking-budget 512` to the startup command to cap model-origin thinking at 512
tokens for every thinking-enabled request.

`--max-thinking-budget N` (off by default) is a ceiling over every thinking request's budget, the
client's own included: a request that sends more than N (Claude Code sends `budget_tokens` 31,999)
thinks for at most N, and so does one with no budget or a larger `--default-thinking-budget`. A
request's own budget below N, and the answer room below, still apply. A request with thinking off
whose chat template nevertheless opens the thinking block in the prompt thinks, so it takes the same
ceiling and answer room.

`max_tokens` counts the thinking, as in the OpenAI and Anthropic APIs, so a request that thinks
for its whole output limit ends with no answer (a harness that sends `max_completion_tokens: 8192`
on every request hits this on hard tasks). The answer room prevents that when the output limit is
at least 1,024: thinking closes early enough to leave the answer a quarter of that limit (at
least 256 tokens, at most half), through the same early close as any budget. 8,192 leaves 2,048
for the answer, 1,024 leaves 256. It applies to:

- a thinking request with no budget at all;
- `--default-thinking-budget`, which it caps: with `--default-thinking-budget 16384`, a request
  with the default `max_tokens` of 8,192 thinks for at most 6,144 tokens, and one that sends
  32,768 for the full 16,384;
- a request's own budget at or above its output limit, which the limit would reach first (clients
  such as Qwen Code send a fixed budget while shrinking `max_tokens` to the context left);
- a request's own budget so close below its output limit that the thinking could not close before
  it: closing takes the early-close control and one more token (four positions with Inkling 2's
  canonical close, more with a longer `--thinking-budget-message`). The Anthropic API accepts any
  budget below `max_tokens`, and Qwen Code's context compaction sends `max_tokens` 20,000 with
  `budget_tokens` 19,999; such a request thinks for at most 15,000 tokens here instead of being
  refused.

Any other budget of a request's own below its output limit stands as sent. Where there is no answer
room (below 1,024, or with `--no-thinking-answer-room`), a budget the thinking could not close in
time, the request's, `--default-thinking-budget` or `--max-thinking-budget`, comes down to the last
one that can; an output limit too short for any close (three tokens with Inkling 2's four-position close) keeps the
budget and stops the output at it, so thinking never runs past the client's budget or the ceiling. The output limit is `max_tokens`,
or the room the prompt leaves in `--max-context` when that is less: a client that sends
`max_tokens` 32,000 with a 250,000-token prompt at 262,144 context can emit 12,145 tokens, so
thinking closes after 9,109 rather than running to the end of the context. Below 1,024 the budget
is as set, and `--no-thinking-answer-room` lets thinking use all of the output limit again. The
request log's `thinking_budget` shows the budget a request ran with.

At the cap boundary, Engine first honors a natural `</think>`, stop condition, cancellation, or
total output/context limit. If thinking remains open, it commits Qwen's canonical early-close
guidance and close marker to the same model sequence without sampling, streams the guidance as a
reasoning delta, and continues normal content or tool-call generation. `--thinking-budget-message S`
replaces that guidance with `S`, closed as the model's chat template closes thinking (Qwen3.5, Qwen3.6 and Qwen3.8 with a line break, `</think>` and a blank line, Qwen4 with a bare `</think>`); a close `S` already ends with, in either spelling, gives way to the template's. Inserted tokens count in
completion usage and the request's `max_tokens`/`max_output_tokens` budget. If the effective output
capacity extends past the cap but cannot fit the complete tokenizer-derived control suffix plus one
post-close model token, preparation is rejected with HTTP 400 code
`thinking_budget_capacity_insufficient` rather than partially inserting control. The server does
not promise that the model will emit nonempty content or a tool call after the marker.

`--reasoning-loop off|stop|conclude` (default `off`) guards thinking-enabled requests without a token
constraint against a model that keeps rewriting the same passages in its thinking, which token
penalties do not catch because every pass varies a little.
- **Check.** Every 512 model-origin thinking tokens (a decode round ends there, so drafts do not move
  the check), the thinking is split into words (letters, digits and non-ASCII bytes; ASCII case folded) and punctuation marks.
  The guard fires when at least 25 % of the last 2,000 words lie inside a 12-word passage that
  occurs at least three times in the last 30,000 words. A passage repeated twice (a recap) does not
  count. The thresholds are those of Strata's measured `reasoning_loop_recovery`. A counting loop
  (one line rewritten with only a number changing, such as `Checking item 7 of 40...`) repeats no
  12-word passage when its lines are short, so the guard also reads the words with every run of
  ASCII digits folded to one digit, and fires when at least 50 % of the last 2,000 words lie inside
  a 12-word folded passage that occurs at least 32 times: a counting loop repeats its line once per
  line, while thinking that walks through a numbered template with words changing from line to
  line repeats each folded passage a few times. It also fires when
  the last 2,048 characters repeat one period of at most 64 characters, and when the thinking's tail
  holds a run-on of hyphen-joined words (ASCII letters joined by single hyphens) of 200 characters or
  more: thinking that degenerates into one `a-b-c-...` chain repeats nothing (Strata's measurement on
  Qwen3.8-Flash-Next: the longest chain 0-56 characters in normal thinking, 203-1,569 in degenerate
  runs).
- **`stop`** ends the reply there with `finish_reason` `length` (Anthropic `max_tokens`).
- **`conclude`** commits the same control span a reached thinking budget does (Qwen's early-close
  guidance, or `--thinking-budget-message`, plus `</think>`), so the model answers from the thinking
  it has; no prompt is read again. When the remaining output budget cannot hold the span and one
  more token, it stops instead.
- The console line and the request log (`reasoning_loop_detected`, `reasoning_loop_thinking_tokens`,
  `reasoning_loop_coverage`, and `reasoning_loop_run_on_chars`, the chain's length when a run-on fired
  it, else 0; the coverage is the folded one when that alone fired) record each firing. It can
  mistake a long, deliberately repeated checklist, or a long list whose lines differ only in their
  numbers and a word or two, for a loop; keep it off where the thinking legitimately repeats whole
  passages or enumerates hundreds of such lines.

`--tool-loop-guard on|off` (default `off`) guards agent conversations against a client that keeps re-running the same
failing tool call: the model, shown the same history, keeps choosing it. It reads the history every protocol sends.
- **Check.** A step is one assistant turn's tool calls with the tool results that answer them. Two steps are equal when
  they call the same functions with the same arguments (compared as parsed JSON, so key order and spacing do not
  count; call ids never count; parallel calls in any order are one step) and got the same results (text and error
  flag). The guard counts the conversation's trailing run of equal steps, or of a cycle of up to 4 steps, when the
  conversation ends in a tool step. The text turns that come with a step's results belong to it and count in the
  comparison: Anthropic tool results sent with text beside them (Claude Code attaches its reminders so; they lower to
  the tool results and then a user turn) and mid-conversation system messages; a new instruction from the user
  therefore ends a loop. A call whose result changes (a poll that is making progress) is a different step, and a
  result or text turn with an image or video ends the count (screenshots are not compared).
- **Fires** on the turn a run completes its 3rd, 6th or 12th repeat, then every 24 more (36, 60, ...).
- **Changes, on that turn only:** a note is appended to the latest tool result saying how many times that result has
  come back unchanged and asking for a different approach; thinking is turned on where the request left it to the
  server's default (an explicit `enable_thinking`, `chat_template_kwargs.enable_thinking` or reasoning effort stands);
  and the presence penalty is raised to at least 1.5. Requests with a token constraint (`/v1/decide`) are left alone.
  The note goes on the latest tool result, before the text turns that came with it. It is not part of the conversation
  the client keeps, so the next turn counts from the same history and the prefix cache reuses everything before the
  note (the turn takes no idle-time prefill of its conversation, whose note the next turn lacks). Anthropic Count
  Tokens counts the note where Messages would add it.
- The request log records each firing (`request.tool_loop_guard`: `{"period", "repeats"}`, else null) and the server
  configuration (`tool_loop_guard`). Token penalties and lookup drafts are otherwise unchanged: Infernix's drafts are
  verified against the request's own sampler, so the reply keeps the sampler's distribution with or without them.

`--end-in-thinking refuse|allow` (default `refuse`): while a reply's thinking is open, the model's end-of-turn
tokens (`generation_config.json`'s first two stop tokens) get no probability, greedy and sampled, in decode and in
speculative verification (a drafted end before the drafted `</think>` is rejected), so a turn cannot end inside its
thinking with an empty answer; it ends its thinking first (or reaches the thinking budget). A constrained request's
grammar refuses them there already, so this reaches the unconstrained ones; a token constraint chooses every step
itself and keeps them. vLLM #55420 measured the same masking on Qwen3.8-27B NVFP4: empty `stop` turns 5 of 8 ->
0 of 8. A request that declares tools also gets no `<tool_call>` token while its thinking is open (the constrained
tool grammars already withhold it there): a call written inside unclosed thinking could never end the turn, and
vLLM #55420 saw such turns run to the output limit with thousands of calls (about 1 in 150 agentic requests), so
the model closes its thinking before it calls. `allow` keeps the model's own distribution for both. The output
changes only where a request would have ended, or opened a call, inside its thinking.

With a loop adapter (`--loop-adapter`), every generation route (`/v1/chat/completions`, `/v1/responses`,
`/v1/messages`) takes a top-level `loop_passes` (an integer, 1 to `--loop-passes`): the passes over the loop's core this
request runs. Absent or `null` runs `--loop-default-passes` (reasoning effort never changes it); a value above
`--loop-passes` is refused with `invalid_prompt`, and a value outside 1 to 8 with `invalid_request_error` on
`loop_passes`. A server without a loop adapter ignores the field. Rows of different depths never share a
round, and a depth other than `--loop-passes` keeps prefix-cache states of its own
([Looped Qwen3.8-27B](looped-qwen.md#per-request-depth)). On Qwen4-35B-A3B every request runs `--loop-passes`: a
`loop_passes` other than it is refused with `invalid_prompt` ([Looped Qwen4-35B-A3B](looped-qwen.md#looped-qwen4-35b-a3b)).

Mistral 5 Nano cannot turn reasoning off. On every route it refuses a request that asks for none with 400
`invalid_prompt`: an effort of `none`, `enable_thinking: false`, a thinking budget of `0`, and Anthropic's `thinking.type`
`disabled`, or `between_tools` on a user turn. It also refuses to start with `--no-thinking` or `--reasoning-effort none`.
`/v1/decide` is not affected ([Mistral 5 Nano](mistral5-nano.md#reasoning)).

For Chat Completions, `reasoning_effort: "none"` requests disabled thinking. The selected template
interprets the other standard values (`minimal`, `low`, `medium`, `high`, `xhigh`, `max`).
Conflicting explicit `enable_thinking` and effort values return `conflicting_template_option`.

Templates accept different subsets of those values: the official Qwen3.8 template raises for
anything but `low`, `medium` and `xhigh`. Infernix renders each value once when the template loads,
and a request for a value the template rejects renders with the nearest accepted value, a tie
rounding up: on Qwen3.8, `high` and `max` render as `xhigh` and `minimal` as `low`. This applies to
every endpoint and to `--reasoning-effort`. The values are tried on a one-message chat; a template
that rejects every value, or cannot render that chat at all (one that requires a system message, for
example), keeps the request's value and its error. Request logs record the effort the client asked
for.

`preserve_thinking` controls reasoning retention according to the selected template. Request
options override server defaults set with `--no-thinking`, `--reasoning-effort` and `--preserve-thinking`.
The server's effort applies to a request that names no effort and does not turn thinking off. Unspecified
thinking, effort and preservation options use the template's defaults. Muse Glimmer 1.5's template keeps every reasoning and has no such
option: there `false` leaves out the reasoning before the last user message, so a turn keeps its own through its tool calls.

Many clients send assistant messages back without their `reasoning_content`. Where the template
renders that reasoning (every Qwen template within a tool loop; Qwen3.8's, including
Qwen3.8-Flash-Next's, for every earlier answer unless `preserve_thinking` is false), the history then
differs from the tokens the model generated, and the next turn re-prefills from that message.
`--restore-reasoning` puts it back. The server remembers the reasoning of its last 4,096 Chat
Completions responses that had some (at most 64 MiB): a tool-calling response's by tool-call id, an
answer's (a response without tool calls) by its text and the whole conversation it answered (the
request's tool definitions and every message, with each image's detail cap, without reasoning or
tool-call ids). An assistant
message that carries no reasoning of its own renders with the remembered reasoning when its tool calls
all belong to one remembered response, or, without tool calls, when its text (whitespace at either end
aside) and every message before it, with the tool definitions, are those of a remembered answer. The
same answer after another prompt or in another conversation is not restored, and messages that carry
reasoning are left unchanged. This changes the prompt the model sees from the history the client sent:
the model reads its own earlier reasoning where the client left it out. With it, a conversation's
next turn renders the reply as the [next-turn prefill](#next-turn-prefill) did.

`infernix_chat_reasoning_missing_total` counts the assistant messages received without reasoning, with
or without the option: `message="tool_call"` every tool-call message, `message="answer"` each answer
whose response from this server had reasoning (without the option the server keeps only which answers
had some, to count them). `infernix_chat_reasoning_restored_total` counts those restored, and the
request log's `request_start` records both per request (`reasoning_missing`, `reasoning_restored`).
Each request counts every such message of its history, so a conversation's answer is counted again on
each later turn. A non-zero `answer` count without the option means a client drops reasoning the
template would render.

Streaming begins with an assistant-role chunk, sends separate reasoning and content deltas, then a
finish-reason chunk and `[DONE]`. The role chunk goes out with the stream's first event (with
`return_progress`, the first prompt-progress chunk; otherwise the first output delta, or the finish
of an answer with none), as OpenAI's does, so a client's time to its first chunk includes the
prefill; until then a long prefill's heartbeat is an SSE comment (`: keep-alive`), which JSON chunk
readers skip. A constrained tool call streams as `delta.tool_calls` chunks: the
first carries the call's `index`, `id`, `type` and `function.name` with the first argument
fragment, later ones its `index` and the next `function.arguments` fragment. Free tool output sends
each call whole in one chunk before the finish reason. When `stream_options.include_usage` is true, a final empty
`choices` chunk contains completed usage. Aggregate and streamed usage include cached prompt tokens
and reasoning-token details; choices carry `logprobs: null` when log probabilities were not
requested, and aggregate assistant messages carry `refusal: null` because refusal output is not
supported.

Generated text goes out in whole UTF-8 characters, on every API and streamed or not: a character
whose bytes span several tokens is sent with its last byte, and a reply that ends inside one (an
output limit between its tokens) ends with U+FFFD in place of the incomplete character, as does
thinking a reasoning close cuts. A stream's terminal events follow the last token whatever text it
produced: a one-token reply that is the first byte of a character sends U+FFFD, then the
finish-reason chunk and `[DONE]` (Responses `response.incomplete`, Anthropic `message_delta` with
`max_tokens` and `message_stop`), and the response ends.

A failure after the stream has started is sent as OpenAI does: one unnamed `data:` event whose
payload is the usual error body (`{"error": {...}}`, which OpenAI SDKs raise as an API error), then
the connection closes without a finish-reason chunk, usage chunk or `[DONE]`. A Chat Completions
stream's response (status 200 and its headers) starts at Engine admission, so a queue timeout or an
orderly stop while it waits answers as a plain HTTP status: some clients record an error event after a
200 as a successful empty reply and retry it at once. A Messages or Responses stream starts at
admission, or 5 s after the request was queued if it is still waiting then: within those 5 s the
queue's answers are a plain HTTP status, and a request still queued starts its stream and waits there,
with an SSE comment (`: keep-alive`; Responses: `response.created`, then a repeated
`response.in_progress`) every 5 s, so a client that gives up on a connection that stays silent (one
agent client closed every request queued for 120 s) keeps it. Its queue's later answer is then the
protocol's own error event (Anthropic: `message_start`, then an `error` event; Responses:
`response.failed`).

### llama.cpp-compatible request observations

Every successful Chat Completions response includes a top-level `timings` object. This is a
llama.cpp-compatible response extension, not an OpenAI field. In a stream it is attached to the
last JSON chunk before `[DONE]`: the empty `choices` usage chunk when
`stream_options.include_usage` is true, otherwise the finish-reason chunk.

```json
{
  "timings": {
    "cache_n": 4096,
    "prompt_n": 4096,
    "prompt_ms": 83.0,
    "prompt_per_token_ms": 0.020263671875,
    "prompt_per_second": 49349.39759036145,
    "predicted_n": 129,
    "predicted_ms": 1140.0,
    "predicted_per_token_ms": 8.90625,
    "predicted_per_second": 112.28070175438596
  }
}
```

`cache_n` is the exact Engine-proven reused prompt prefix and `prompt_n` is the remaining prompt
suffix, so `cache_n + prompt_n` equals `usage.prompt_tokens`. Prompt time starts when admission
commits that exact reuse choice and ends when the first output token is committed. Generation time
starts at that first token and ends at the last committed output token. Accordingly, generation
speed uses `max(predicted_n - 1, 0)` token intervals; the first token belongs to prompt latency and
is not counted again as a decode interval. A [Messages](#anthropic-messages) response that
continued after a server-side tool sums its generations: `predicted_ms` is their generation times
and the intervals are each generation's tokens minus one, so the tool rounds between them count in
neither. Zero-token, one-token, zero-duration, and exact-cache-hit
cases report finite zero rates rather than `NaN` or infinity. Speculative requests additionally
include terminal `draft_n` and `draft_n_accepted` when draft work occurred. Qwen3.8-Flash-Next
responses additionally include `expert_routed_n`, the request's routed (layer, expert) uses, and
`expert_hit_n`, how many of them its VRAM expert cache served. Both count the engine's expert lookups during the
request's interval: exact with one lane in use, and with several lanes they include the other requests' lookups
over the same interval. The cumulative per-token snapshots
below carry neither the draft nor the expert fields.

Set top-level `timings_per_token: true` on a streaming request to attach the latest cumulative
timing snapshot to each visible reasoning or content chunk. This does not enable terminal timings,
which are always present. A model commit that is temporarily hidden by UTF-8, stop-string,
reasoning, or tool-call buffering still advances the cumulative token count; the next visible chunk
observes that committed frontier. The option increases response serialization and transport volume
and is off by default.

Set top-level `return_progress: true` together with `stream: true` to receive prompt-processing
chunks:

```json
{
  "prompt_progress": {
    "total": 8192,
    "cache": 4096,
    "processed": 6144,
    "time_ms": 41
  }
}
```

The initial event has `processed == cache`. Later cumulative events are published only after the
corresponding prefill unit commits, may be coalesced when the consumer is slower than prefill, and
never move backwards (a prompt that [`--dynamic-ablation`](ablate.md#dynamic-ablation) prefills again with the cut
holds its frontier until the cut pass passes it). The final event has `processed == total` and precedes the first output delta.
For an exact full-prefix hit, the initial event already has `cache == processed == total` and no
synthetic prompt work is reported. `time_ms` is elapsed wall time since committed admission;
clients may calculate actual suffix progress as `(processed-cache)/(total-cache)` when the
denominator is nonzero.

### Multimodal request

Start the server with `--vision` before sending media:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.8-27b",
    "messages": [{
      "role": "user",
      "content": [
        {"type": "image_url", "image_url": {"url": "https://example.com/image.png"}},
        {"type": "text", "text": "Describe this image."}
      ]
    }],
    "max_tokens": 128
  }'
```

OpenAI image and video sources may be HTTP(S) URLs or base64 data URLs. A `file` part
(`{"type":"file","file":{"file_data":"data:application/pdf;base64,...","filename":"report.pdf"}}`) in a
user or tool message is a PDF document, read as described in
[Documents, PDFs and citations](#documents-pdfs-and-citations); `file_id` needs a Files API and is refused.

A HEIC or AVIF picture stored as a grid of tiles (a phone's photos) is joined, cropped and turned as its file says,
where the server's FFmpeg gives the grid (8.0 or newer) and has a decoder for the tiles; the pixel limit holds for the
tiles together. AV1 (AVIF, and AV1 video) needs an FFmpeg built with libdav1d or libaom; the Windows release has the
first. Where one of these is missing the request is refused as invalid media.

Decoded media is shown as a viewer shows it. A video's pictures take the display matrix's rotation and
reflection (a horizontally mirrored MP4 is mirrored, not turned 180 degrees), are stretched to the sample aspect
ratio (an anamorphic 2:1 clip is twice as wide as it is coded), and convert from YUV with the matrix and range the
stream is tagged with (BT.709, SMPTE 170M and so on; untagged is BT.601 as FFmpeg's converter does). A frame's own
display matrix (an H.264 display-orientation message) takes precedence over the stream's. Media whose display
rotation is not a quarter turn, or whose tagged color matrix the converter cannot apply (BT.2020 constant luminance,
YCgCo, ICtCp, chroma-derived), is refused as invalid media rather than shown unrotated or in the wrong colors. A video's
timestamps in the prompt are the sampled frames' presentation times from the container (a variable-rate clip keeps
its gaps), counted from its first frame, with frame index over the nominal rate only where the container has no
usable time. A Matroska or WebM clip that stores no frame count is sampled on the frames the decoder delivers, not
on its duration times its nominal rate. PNG images may be interlaced (Adam7). Media must hold its own pixels: a
playlist or stream description (HLS, DASH, SDP and the like), which names other files or addresses, is refused.

Text and media requests use one complete-prompt context contract. After chat-template rendering and
media-token expansion, the result must fit Engine `--max-context`. The current Vision runtime also
has a 32,768 merged-token envelope (131,072 raw patches) on the Qwen models, whose effective Vision limit is therefore
`min(--max-context, 32768)`; on the other models the context and memory bound the images. There is no fixed image/video
item-count limit: item count is admitted
through aggregate source-byte, decoded-pixel, raw-patch, Vision-token, and live-memory budgets. A video's sampled
frames are resized as they are decoded, and its decoded-pixel budget (128 Mi pixels) counts them at that size, or at their
own where that is smaller, so a long clip in a high resolution is taken where its resized frames fit.

A large image takes the vision tower several hundred milliseconds on the GPU. While other requests write, a
prompt's images are therefore encoded a few of the tower's layers at a time, and their rounds go in between; a prompt
that has the GPU to itself encodes each image in one go. The Qwen3.5 family does so only with its tower in VRAM: with
`--vision-offload on` the encode borrows memory the rounds need.

A video is sampled into pairs of frames, and the Qwen models encode a pair that repeats an earlier one of the same video word for
word only once: a recording of a still screen costs the vision tower its distinct pairs. The frames are converted and resized on
several cores beside the decoder's.

Media cache misses run as independent decode → resize → patch-pack tasks on a bounded host worker
pool (a video's patches as BF16 words; an image's as its 8-bit samples, a quarter of the bytes, which
the GPU expands to the same words). Mistral 5 Nano resizes and normalizes each image on the same pool to
FP32 pixels, about 9.2 KiB per merged token, and Inkling 2 to BF16 patches, 9.4 KiB. Prepared payloads are keyed by SHA-256 of the acquired bytes plus
modality (on Nano and Inkling 2 the resized grid), so repeated media in later requests reuses the exact immutable patch input; concurrent
identical misses use one single-flight build. `--media-cache-mib` bounds LRU-retained payloads, while
`--media-live-mib` bounds every cache-, request-, or runtime-referenced payload. Cache eviction does
not invalidate a request reference, and live bytes are returned only when the final reference is
released. A request-level preparation gate derived from the live limit prevents concurrent partial
builds from deadlocking the memory account. Nano and Inkling 2 refuse a request whose distinct images exceed the live
limit on their own (`media_budget_exceeded`).

An expanded prompt beyond `--max-context` returns HTTP 400 `context_length_exceeded` with OpenAI's
wording, which agent clients match to compact the conversation and retry: "This model's maximum
context length is N tokens. However, your messages resulted in M tokens. Please reduce the length
of the messages." The Anthropic route returns `invalid_request_error` with the Anthropic API's
"prompt is too long: M tokens > N maximum", which Claude Code matches the same way. A streamed
Responses request (`stream:true` on `/v1/responses`) answers inside its event stream instead:
HTTP 200 with `response.created`, `response.in_progress`, then `response.failed` whose `error`
carries the code `context_length_exceeded` and the same message, the only form in which Codex
starts compacting; non-streamed Responses and the other routes keep the HTTP 400. M is exact up
to four times the limit; a longer prompt is not tokenized further and reads "more than M tokens".
On the Qwen models the prompt's images and videos together beyond the 32,768-token Vision envelope (every turn of an
agent session resends its screenshots, so a long session reaches it) answer in the same
`context_length_exceeded` form, so the client compacts instead of failing every later turn: N is
the envelope, M the vision tokens counted up to the item that crossed it ("more than M"), and the
message ends with a parenthesized note that the counts are image and video tokens against the
per-prompt vision budget. A single image or video beyond the Vision execution capacity, and the
other media preprocessing resource rejections (source bytes, decoded pixels, live memory), return
HTTP 400 `media_budget_exceeded`. Qwen3.8-Flash-Next encodes media in memory lent from its expert
cache: a request whose encode window the cache cannot lend while other requests run waits in the
queue (subject to the queue timeout), and one it cannot lend with the request's own context
reserved and nothing else running also returns HTTP 400 `media_budget_exceeded` (fewer or smaller
images, or a shorter conversation, fit); the server keeps serving either way. HTTP 413 `request_too_large` is reserved for a raw request
body that exceeds `--max-request-mib` before JSON parsing; it is not used for model-context or media
resource errors. Send the body with `Content-Type: application/json`: one sent as a web form
(`application/x-www-form-urlencoded`, what `curl -d` sends without that header) is read up to 8 KiB, and a longer one is
HTTP 415 `unsupported_content_type`.
A body whose JSON nests arrays or objects more than 256 levels deep is refused at
parsing with HTTP 400 (`invalid_request_error`, "request body JSON nests arrays or objects deeper
than 256 levels"). The same bound holds inside a history tool call's `arguments` string (Chat
`tool_calls` and `function_call`, Responses `function_call` and `tool_search_call` Items), which the
body's parse cannot see: HTTP 400 at that argument's path. A history tool call whose arguments are
not a JSON object (malformed JSON, or another JSON value such as `null` or an array; empty
arguments are a call without parameters) cannot be rendered and is refused with HTTP 400
`invalid_prompt`, naming the call. A number a double does not hold exactly (an integer beyond 64 bits, or a long decimal)
is repeated to the model as it was written, where the arguments arrive as text (Chat Completions and Responses).
Anthropic Messages sends them as a JSON object, whose numbers are read as doubles. Nano's prompt keeps an integer of any
length and carries a decimal as its double, as Mistral's own encoder does. Send such a number as a string where its digits
matter. A number past the range of a double is refused.

## OpenAI prompt caching

Chat Completions and Responses translate OpenAI cache hints into optional shared-prefix write
candidates:

- omitted `prompt_cache_options` creates a default implicit candidate at the end of the latest
  cacheable content part;
- `mode:"implicit"` requests the same automatic candidate explicitly;
- `mode:"explicit"` disables that implicit write for the request;
- `prompt_cache_breakpoint:{"mode":"explicit"}` on supported content creates an explicit
  candidate.

The automatic candidate precedes the message closing tokens, allowing reuse when the same message
body grows and its previous tokens remain an exact prefix. An explicit marker keeps its requested
location. Responses applies this policy after expanding stored history.

One request carries at most four writes. Explicit markers take precedence: four explicit candidates
leave no extra slot for an automatic candidate. If more explicit markers appear in the history, the
latest four remain write candidates. Exact reads of already-published prefixes do not require the
request to repeat a marker.

Mistral 5 Nano and Inkling 2 Mini ignore `prompt_cache_breakpoint` and the other cache hints: their prefix caches choose
their own boundaries.

These fields are optimization hints. A legal boundary that cannot be represented as an exact
rendered-token frontier is ignored without changing prompt content. `prompt_cache_key` does not
affect prefix identity. Valid TTL/retention values are accepted, but Infernix does not promise their
wall-clock residency; physical retention follows the prefix cache's eviction.

## OpenAI Responses Core

Infernix implements the typed-Item and semantic-event core of the OpenAI
[Responses API](https://developers.openai.com/api/reference/resources/responses/overview). All
supported model instances use this same adapter and Engine route. It is intentionally not
advertised as full parity with OpenAI-hosted tools, durable cloud storage, background jobs,
Conversations, or compaction.

### Create a Response

```bash
curl http://127.0.0.1:8080/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.8-27b",
    "instructions": "Answer concisely.",
    "input": "What is speculative decoding?",
    "max_output_tokens": 128,
    "store": true
  }'
```

The same endpoint works with OpenAI SDKs by replacing their base URL:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local-secret")
response = client.responses.create(
    model="qwen3.8-27b",
    instructions="Answer concisely.",
    input="What is speculative decoding?",
    max_output_tokens=128,
)
print(response.output_text)  # SDK helper derived from response.output
```

`output_text` is an SDK convenience property. It is not emitted as a top-level wire field; the
wire response contains typed `output` Items.

### Create request fields

| Field | Infernix Responses Core contract |
|---|---|
| `model` | required non-empty string; must equal the artifact-derived public model ID or explicit `--model-id` override (any non-empty name with `--any-model-name`) |
| `input` | string or typed Item array; it may be omitted or empty only when `previous_response_id` already supplies a user query |
| `instructions` | optional string, inserted before the reconstructed conversation for this request only |
| `previous_response_id` | optional ID of a retained local Response |
| `max_output_tokens` | non-negative integer; omission executes with `--default-max-tokens` but remains `null` in the Response object. `-1` (an extension) is treated as omitted |
| `stream` | boolean; `true` selects Responses SSE rather than a JSON body |
| `store` | boolean, default `true`; controls local retrieval and continuation state |
| `temperature` | finite number in `[0,2]` |
| `top_p` | finite number in `[0,1]` |
| `metadata` | at most 16 string pairs; keys at most 64 characters and values at most 512 |
| `client_metadata` | Codex client extension; an object or `null`, accepted as opaque tracing metadata with no generation effect |
| `reasoning.effort` | `none` requests disabled thinking; other standard effort values pass to the selected template |
| `reasoning.summary` | omitted, `null`, or any string; every string requests the same fixed protocol placeholder without changing model execution, and the original value is echoed in the response |
| `chat_template_kwargs` | template parameters as a JSON object; standard options merge with typed fields |
| `preserve_thinking` | alias for `chat_template_kwargs.preserve_thinking`; conflicting values are rejected |
| `text.format` | `text` (default), `json_object`, or `json_schema`; see output constraints above |
| `tools` | direct function and free-form `custom` definitions, or namespace groups containing them; see below |
| `tool_choice` | `auto`, `none`, `required`, a named function or `custom` tool, or `allowed_tools` of function and custom entries with mode `auto`/`required`; namespaced selection carries both `namespace` and `name` |
| `parallel_tool_calls` | `true` by default; `false` enforces at most one call |
| `tool_constraints` | Infernix extension: `basic` (default) or `auto`; see [tool constraints](#tool-constraints) |
| `max_tool_calls` | non-negative integer: once the Response's hosted `tool_search` calls reach it, no further generation runs and the Response ends `completed` after that generation's searches, which all run ([tool search](#deferred-tools-and-tool-search)); Infernix executes no other hosted tool |
| `truncation` | omitted or `disabled`; overlong input fails instead of silently dropping Items |
| `top_logprobs` | omitted or `0` |
| `service_tier` | omitted, `auto`, or `default`; the response reports `default` |
| `background` | omitted or `false` |
| `include` | omitted, null, empty, or `["reasoning.encrypted_content"]`; the supported value requests the local raw-reasoning mirror described below |
| `stream_options.include_obfuscation` | optional boolean; accepted as a transport hint, but this local server emits no padding |
| cache and client hints | `prompt_cache_key`, `prompt_cache_options`, `prompt_cache_retention`, and explicit breakpoints follow [OpenAI prompt caching](#openai-prompt-caching); `safety_identifier` and `user` are accepted as client hints |

Unknown top-level fields fail with `unknown_parameter`. Recognized but unsupported features fail
with a field-specific 400 error instead of being silently ignored. When a rejection is caused by a
specific value, the error names that value (ASCII-escaped and truncated), its size where relevant,
and its location in the request, both in the error `param` (for example `tools[0].function.name`
or `messages[2].tool_calls[0].function.name`) and in the message text.

### Input Item contract

String `input` is normalized to one user `message` with an `input_text` part. Array input accepts:

| Item | Supported form |
|---|---|
| `message` | roles `user`, `assistant`, `system`, and `developer`; string content or typed content array |
| `input_text` | message content part containing string `text` |
| `output_text` | assistant-message replay part containing string `text` |
| `refusal` | assistant-message replay part; its text enters assistant history |
| `input_image` | user- or assistant-message part with HTTP(S) or data-URI `image_url`; detail omitted, `auto`, `high` or `low` (longer side capped at 512 px); requires server `--vision` |
| `input_video` | Infernix extension with HTTP(S) or data-URI `video_url`; requires server `--vision` |
| `reasoning` | raw replay Item with `reasoning_text` content; summary/encrypted metadata may accompany raw text but cannot replace it |
| `function_call` | completed assistant call with optional `id` and namespace, plus required `call_id`, `name`, and JSON-object string `arguments` |
| `function_call_output` | completed result with required `call_id` and optional matching name/namespace assertion; `output` may be a string or a non-empty array of `input_text`/`input_image` parts |
| `custom_tool_call` | completed assistant call of a custom tool with optional `id` and namespace, plus required `call_id`, `name`, and string `input` |
| `custom_tool_call_output` | as `function_call_output`, for a custom tool's call |
| `item_reference` | `id` of a stored Item. Creation and input-token counting use the most recently published retained response containing that ID. Reading a response changes eviction order only. A missing Item gives HTTP 404 (`item_not_found`) |

Contiguous assistant-owned Items form one assistant history turn in the representable order
`reasoning` -> assistant message content -> `function_call` (or `custom_tool_call`). Multiple message Items append their
content parts, a `reasoning` Item after another or after message content joins the turn's reasoning in order (a model
that thinks in several blocks streams them so), multiple calls retain declaration order, and a reasoning-only turn is
retained. A
user, system, developer, or `function_call_output` Item ends the group; an order that would require
rearranging assistant content fails with `invalid_assistant_history`. Results are validated by
`call_id` and reordered to call declaration order before prompt rendering; unknown, duplicate, or
unrepresentable partial result sets fail with `invalid_tool_history`. Canonical input Items retain
client order. Input Item IDs are preserved when supplied and generated otherwise; duplicate IDs
fail.

System and developer message Items retain their positions in the input array. Top-level
`instructions` is represented as a leading developer turn for the current request; target-specific
role lowering occurs only in the Qwen family frontend, and it lowers a leading `developer` turn to
`system` when the selected template has no `developer` role at all, so `instructions` renders under
its own text instead of failing.

An `input_text`, `input_image`, `input_file`, or tool-result part may carry
`prompt_cache_breakpoint:{"mode":"explicit"}`. Write selection follows
[OpenAI prompt caching](#openai-prompt-caching); boundaries affect reuse opportunities, not prompt
identity or output semantics. String message status/phase metadata is accepted but has no Qwen
prompt representation.

An `input_file` part in a user message or a tool result is a PDF document (`file_data`, a base64 PDF
as a data URL or bare, or `file_url`; `filename` titles it), read as described in
[Documents, PDFs and citations](#documents-pdfs-and-citations). A `file_id` input, `input_audio`, image `file_id`,
image detail other than `auto`, `high` or `low`, reasoning metadata without raw
reasoning text, partial tool Items, and other Item/content types are not supported. HTTP media URLs
stored in a response chain are fetched again when that chain is continued; use data URIs when the
historical media bytes must be immutable.

### Function tools

Responses function definitions may be declared directly rather than inside Chat Completions'
nested `function` object:

```json
{
  "type": "function",
  "name": "get_weather",
  "description": "Get current weather",
  "parameters": {
    "type": "object",
    "properties": {"city": {"type": "string"}},
    "required": ["city"],
    "additionalProperties": false
  },
  "strict": true
}
```

They may also be grouped in a Responses namespace:

```json
{
  "type": "namespace",
  "name": "mcp__weather",
  "description": "Weather service",
  "tools": [{"type": "function", "name": "get_current"}]
}
```

Infernix gives each namespace/function pair a distinct internal Engine identity and restores the
separate `namespace` and `name` fields in aggregate output, SSE events, and replayed Items. The same
function name may therefore appear in different namespaces. Namespace members remain ordinary
client-executed functions; this does not add a remote MCP executor.

Infernix renders these definitions in the Qwen prompt and parses model output into separate
`function_call` output Items. Each output has a protocol Item `id` (`fc_...`) and a distinct
`call_id` (`call_...`). The client executes the function and sends a `function_call_output` Item in
a later request. Selection and strict argument enforcement follow the common tool contract above.

Free-form `custom` tools (`{"type":"custom","name",...,"format"}`, as Codex declares
`apply_patch`) are served as on the Chat Completions endpoint: the model sees a function with one
string parameter, `input`, under the tool's own name, and the declared format (`text`, or a `grammar`
with `syntax` `lark` or `regex` and its `definition`) is described in that parameter. The grammar is
not enforced. A generated call returns as a `custom_tool_call` Item (`ctc_...`) whose `input` is the
model's text exactly; streaming emits `response.output_item.added`, then
`response.custom_tool_call_input.delta` and `.done`, then `response.output_item.done`. The client
sends its result back as a `custom_tool_call_output` Item.

Functions and custom tools, top-level or in a namespace, accept `defer_loading:true` together with a
`tool_search` tool; `tool_search_call`, `tool_search_output` and `additional_tools` Items are accepted
as input (a loaded namespace's `description` is a string or null, else a 400 `input`). See
[Deferred tools and tool search](#deferred-tools-and-tool-search). A hosted
`web_search` declaration (`{"type":"web_search", ...}`, which Codex sends on every turn unless its
configuration sets `web_search = "disabled"`) is accepted and echoed in the response's `tools`, but
the model is not offered it, since Infernix runs no search; a `tool_choice` naming it is a 400.
Other hosted tools, remote MCP tools, output schemas, and caller restrictions that exclude direct
invocation remain unsupported.

### Response object and usage

A terminal wire response has `object: "response"`, one of `completed`, `incomplete`, or
`cancelled` in `status`, and a typed `output` array. Infernix may emit:

- a `reasoning` item containing raw `reasoning_text`; it returns a placeholder summary if
  `reasoning.summary` is requested;
- an assistant `message` containing an `output_text` part;
- when a model that thinks in several blocks (Inkling 2) streams reasoning after its message began, one more
  `reasoning` Item after the message for each such block, each with its own text (a whole, non-streamed response
  joins all of the turn's reasoning into its one `reasoning` Item);
- one or more `function_call` Items.

When `include:["reasoning.encrypted_content"]` is requested, a reasoning Item also
carries an `encrypted_content`: its raw `reasoning_text` behind the mark `infernix-reasoning:`. This field is **not**
**encrypted** and provides no confidentiality. A client that keeps nothing else of the Item may send it back with that field
alone (no `content`, or a null or empty one): the server reads the reasoning from it. Another provider's `encrypted_content` cannot be
read, so such an Item without `content` stays a 400.

Ordinary model/string stops produce `completed`. Output-token or context-capacity exhaustion
produces `incomplete` with `incomplete_details.reason: "max_output_tokens"`, the protocol's only
reason for running out of room: a hosted `tool_search` continuation whose prompt no longer fits the
context reports it too, and there a larger `max_output_tokens` does not help (shorten the history or
serve a longer `--max-context`). The request log and `/metrics` record such a Response's
`finish_reason` as the limit that ended it (`output_limit` or `context_capacity`), with the last
generation's own reason in the log's `model_finish_reason` (null when they agree); Anthropic's tool
search loop logs its `max_tokens` and `model_context_window_exceeded` ends the same way. Errors accepted after
an SSE response has started produce `response.failed`; validation and preparation errors remain
normal HTTP error responses, except a streamed request's prompt over the context limit, which
fails inside its stream after `response.created` and `response.in_progress`, as described with
the context limit above. `completed_at` is populated only for completed Responses. A
reasoning-only incomplete result contains no invented empty assistant message.

Usage reports the Engine's exact counts:

```json
{
  "input_tokens": 42,
  "input_tokens_details": {"cached_tokens": 17},
  "output_tokens": 12,
  "output_tokens_details": {"reasoning_tokens": 5},
  "total_tokens": 54
}
```

`input_tokens` includes the chat template and expanded media tokens. `cached_tokens` is the exact
prompt prefix the Engine's prefix cache supplied. `output_tokens` is the count of accepted generated token
IDs, including a withheld stop token when applicable. `reasoning_tokens` is counted in the Qwen
output decoder while accepted tokens are still in the reasoning channel; it is not estimated by
re-tokenizing decoded text.

### Responses streaming

Set `stream:true` for semantic Server-Sent Events. Every frame uses both the SSE event name and a
matching JSON `type`, and every JSON event has a monotonically increasing `sequence_number`:

```text
event: response.output_text.delta
data: {"type":"response.output_text.delta","sequence_number":7,...}

```

The normal lifecycle is:

1. `response.created`, then `response.in_progress`;
2. `response.output_item.added` and `response.content_part.added`;
3. zero or more `response.reasoning_text.delta` or `response.output_text.delta` events;
4. matching `*.done`, `response.content_part.done`, and `response.output_item.done` events;
5. exactly one `response.completed`, `response.incomplete`, or `response.failed` terminal event.

For a reasoning Item requested with any string-valued `reasoning.summary`, its
`response.output_item.added` and `.done` payloads carry the same placeholder summary. Immediately
after the Item is added, the stream emits `response.reasoning_summary_part.added`,
`response.reasoning_summary_text.delta`, `response.reasoning_summary_text.done`, and
`response.reasoning_summary_part.done` with `summary_index:0`, then continues with the raw
`reasoning_text` content lifecycle. Omitted or `null` summary requests emit none of these summary
events and retain an empty Item `summary` array.

For `include:["reasoning.encrypted_content"]`, the in-progress
`response.output_item.added` Item omits `encrypted_content` because the complete reasoning text is
not available yet. `response.output_item.done` and the terminal Response output contain the same
complete raw mirror. A response with no reasoning Item emits no encrypted placeholder.

Function arguments use `response.function_call_arguments.delta` and `.done`. IDs, output indices,
and content indices remain stable, and concatenated deltas equal the terminal Item. On the
constrained route a call's `response.output_item.added` arrives when its function opener is complete
(the reasoning and message Items are done by then); a `function_call` streams its argument deltas as
they are generated and ends with `.done` and `response.output_item.done` when the call completes.
A `custom_tool_call` and a client-executed `tool_search_call` complete when their call does, too: their input is
taken from the whole call, so it comes in one delta. A hosted `tool_search_call` completes when its generation ends. A call the output limit cut ends with an `incomplete` Item carrying the
arguments it streamed; the terminal Response lists it, and stored history does not. Free tool output
publishes every call Item at the end of its generation. Responses SSE
does not emit the Chat Completions `[DONE]` sentinel. With tools enabled, ordinary answer text still
streams immediately; only trailing whitespace, a possible wrapper-less opener (`<function...`,
`<invoke...`) on the unconstrained route, or the structured tool region is held. `<tool_call>` is one
token, so it never waits for following bytes.
On the unconstrained route, malformed tool markup is flushed back as ordinary text without losing bytes.

### Local response state and resources

`store` defaults to `true`. Stored Responses live only in this server process and are bounded by an
LRU store. They are lost on restart and are not OpenAI's durable cloud retention service. A
cancelled Response is not stored.

`previous_response_id` reconstructs the complete stored input/output Item history before the new
input. The current `instructions` value is placed first but is not saved into the continuation
context, matching the Responses rule that previous top-level instructions do not carry forward.
Function definitions are request configuration rather than conversation Items and must be sent
again on tool-result turns. The reconstructed prompt follows the ordinary Engine path, so prefix
reuse applies naturally.

A stored Response also retains its resolved `preserve_thinking` value. A child which omits the
field inherits the parent value. An explicit different value creates a new semantic branch; prompt
rendering and identity still determine reuse. Changing the boolean alone never invalidates a
cached prefix the rendered prompt still matches.

Engine-local reuse is content-addressed: a `previous_response_id` child reuses the prefix its
reconstructed prompt shares with the cached history, whether or not either Response is stored.
Response-store eviction or deletion removes the HTTP object, not the Engine's cached blocks and
snapshots; those remain bounded by the cache's own eviction. No session key or cache marker is added
to the HTTP schema.

Resource behavior:

| Endpoint | Contract |
|---|---|
| `GET /v1/responses/{id}` | returns the stored terminal object, or 404 `response_not_found`; stream recovery and non-empty `include` are rejected rather than ignored |
| `DELETE /v1/responses/{id}` | removes public retrieval and returns `response.deleted`; descendant contexts already retained by other Responses remain usable |
| `GET /v1/responses/{id}/input_items` | returns normalized Items supplied to that request; supports `after`, `limit` `1..100` (default `20`), and `order` `asc|desc` (default `desc`); image URLs are redacted unless `include=message.input_image.image_url` (or `include[]=`, as the official SDKs write a list) |
| `POST /v1/responses/{id}/cancel` | explicitly fails because background execution is unsupported |
| `POST /v1/responses/compact` | explicitly fails with `compaction_not_supported` |

Each query parameter of these routes takes one value: a repeated one fails with `repeated_parameter`.
A request the route refuses (cancel, an invalid page query, a continuation whose prompt is over the context)
does not refresh the Response's place in the store's LRU order.

`store:false` Responses cannot be retrieved or used as `previous_response_id`. LRU eviction and
explicit deletion also make an ID unavailable. A stored request whose input and echoed members alone (the context it
extends, its input Items and their files and images, and the record's own bookkeeping, which includes the wire
identity of every tool the chain declared or loaded, kept by each record; and the `instructions`, `tools`,
`tool_choice`, `metadata` and `text.format` its body repeats, at their serialized length) exceeds the configured store
capacity is refused before it runs, with HTTP 400 `response_store_capacity_exceeded` (`param: store`). One whose output
then takes it past the capacity fails with the same code rather than silently pretending it was
stored: generation has finished by then, but its output is not returned (an aggregate request gets
only the error, with `x-should-retry: false` so that an SDK does not generate it again, and a streamed
one ends with `response.failed`). Repeat it with `store:false` or a larger `--response-store-max-mib`.

### Responses input token count

`POST /v1/responses/input_tokens` uses the same prompt path as Create and does not run generation; without `model` it
counts for the served one.
It accepts `model`, `input`, `instructions`, `previous_response_id`, reasoning, function tools and
tool choice, supported text/truncation values, and the `preserve_thinking` extension. Parent lookup,
call-ID normalization, template rendering, and media expansion are therefore identical to the
corresponding Create request, and so is the tool choice check: a choice Create refuses (an undeclared
tool, `required` without a callable tool) is a 400 `tool_choice` here too:

```bash
curl http://127.0.0.1:8080/v1/responses/input_tokens \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.8-27b","input":"Count this prompt."}'
```

```json
{"object":"response.input_tokens","input_tokens":11}
```

Unsupported Create fields include Conversations, prompt templates, context management, hosted
moderation, `include` values other than `reasoning.encrypted_content`, background execution,
compaction, files/audio, and OpenAI-hosted/MCP tools. Except for the two explicitly
documented placeholders, these are compatibility boundaries rather than silently accepted
approximations.

## Anthropic Messages

```bash
curl http://127.0.0.1:8080/v1/messages \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.8-27b",
    "max_tokens": 128,
    "messages": [
      {"role": "user", "content": "Explain prefix reuse in one sentence."}
    ]
  }'
```

The endpoint accepts top-level System text, ordered User/Assistant/System history, text and image
blocks, Thinking history, tool-use history, tool results, user-defined tools, aggregate responses,
and Anthropic SSE. Consecutive User or Assistant messages are joined without adding separators.
Mid-conversation System messages retain their text and input position; where the active chat
template rejects them there, Infernix instead renders them under the User role (role only, never
text or position). As in the Anthropic API, a System message with content follows a User message
(or an Assistant message ending in a server tool's result) and ends `messages` or precedes an
Assistant message; an empty one that only sets `output_config.effort` may follow any turn, renders
nothing and sets the reply's effort (the latest one wins over the top-level value). A System message
with content may carry `output_config.effort` too, as Claude Code's `per-turn-control` beta sends it
on its environment message: the content renders where it stands under the placement rule above, and
the effort counts as an empty one's would. `output_config` on a User or Assistant message is refused.

Mid-conversation tool changes: a System message may also carry `tool_addition` and `tool_removal`
blocks (Anthropic's `mid-conversation-tool-changes` / `inline-tools` betas; the headers are not
required). `tool_addition` takes a `tool_reference` to a tool in `tools` (a deferred one is shown
from there on, a removed one offered again) or a `tool_definition` holding a custom tool entry,
which declares or redefines that tool from there on; `tool_removal` takes a `tool_reference` and
withdraws the tool from there on. Each message shows its net change where it stands: added or
redefined definitions as the loaded-tools block that tool search results use, withdrawn tools as one
line naming them. The tool section and every earlier turn keep their tokens, so the prefix cache
still hits. The output contract takes the tools as at the end of the history: a tool defined by
value joins it as a deferred declaration, a withdrawn one leaves it (the tool section still lists a
withdrawn listed tool, as the conversation saw it), and a redefined one is constrained by its newer
definition. `tool_choice` may name a tool the history defines and may not force one it withdrew.
A server tool search does not offer a deferred tool a message already showed, and it loads a
redefined tool as its newer definition; a recorded search result resolves its `tool_reference`s
against the definitions in force where it stands in the history.
With a `tool_addition` in the messages, every top-level tool may be deferred; with none listed, the
tools the history shows at its end are listed in the tool section as their final versions (their
messages keep no copy of that version, while an earlier version stays where it was in force, so
an earlier call reads against the definition it was made with). `cache_control` on a
tool block (or its definition, not both) is a breakpoint after the System message. Refused:
`tool_reference_unresolved` for a name in neither `tools` nor an earlier definition,
`tool_name_conflict` for a definition under a server tool's name, `mcp_servers_not_supported` for
MCP references and toolsets, `invalid_cache_control` for a deferred definition with a breakpoint and
for tool blocks of one System message whose breakpoints set different TTLs (they mark one boundary).
Turn-scoped messages (`clear_at`) are not interpreted. A final Assistant message
is an Assistant prefill: generation continues its existing text instead of opening another turn.
Assistant prefill cannot contain media; on the Qwen models it cannot start with Thinking enabled, and Inkling 2 refuses
every prefill. A turn cut by the
output limit may carry reasoning content. It cannot carry `tool_use` blocks: every `tool_use`
needs its `tool_result` in the next User message, so a trailing one is rejected with
`invalid_tool_history`, as the Anthropic API rejects it.

Claude Code may place its attribution metadata in the first block of a top-level System array. If
that block is a text block beginning exactly with `x-anthropic-billing-header:`, Infernix consumes the
whole block before token counting, prompt preparation, and cache identity construction. The rule is
positional: a string-form System value, a later array block, or an inline System message with the
same text remains ordinary prompt content. A `cache_control` marker attached to the consumed block
is consumed with it rather than moved to adjacent content.

`--claude-code-prompt local` rewrites Claude Code's own System prompt for a local model; the default,
`as-sent`, uses the client's System text unchanged. The rewrite applies only when the consumed first
block is that attribution block and the next block opens with Claude Code's identity line (`You are
Claude Code` or `You are a Claude agent`); every other System value is used as sent. The rules,
taken from strata-nvfp4's `claude_code_prompt: "local"`, each match a marker of Claude Code's prompt:

- the identity line is replaced by a short local-agent preamble: call only the declared tools, by
  their exact names and with arguments that match their schemas; never write a tool call as text;
  run dependent calls in turn and read each result before acting on it;
- paragraphs opening with `You are an agent working with the user toward their goals`,
  `IMPORTANT: Assist with authorized security testing` (Anthropic's security policy) or `When you
  use a pronoun for someone` are dropped;
- bullets opening with `The most recent Claude models`, `Claude Code is available as` or `Fast
  mode for Claude Code` (Claude Code's Environment section) are dropped, and the `# Environment`
  heading with them when nothing else remains under it;
- a `# Memory` section that names its directory (``memory at `PATH` ``) becomes one paragraph that
  keeps the path; it ends at the next `# ` heading outside a code fence;
- runs of blank lines collapse to one. Every other section passes unchanged.

The rewrite depends on the text alone, so every turn of a conversation renders the same System
prefix and the prefix cache keeps hitting; Count Tokens counts the rewritten prompt. Each System
block keeps its `cache_control` breakpoint, and a block the rewrite leaves empty hands its
breakpoint to the end of the previous block.

`max_tokens` is optional for local clients and otherwise uses `--default-max-tokens`; a positive
value is the complete output budget. `max_tokens:0` pre-warms the prefix cache, as in the Anthropic API:
the prompt is prefilled, which publishes its `cache_control` breakpoints' snapshots as any request's
prefill does, and the response has empty `content`, `stop_reason:"max_tokens"`, the usage with
`cache_creation_input_tokens` and `cache_read_input_tokens`, and `output_tokens:0` (the Engine samples
one token after the prefill, which the response leaves out). A pre-warm cannot stream, use
`thinking.type:"enabled"` or `output_config.format`, or force a tool call (`tool_choice` `any` or `tool`):
each is a 400. Put the breakpoint on the last block the sessions share (the system prompt or the
tools), followed by a short placeholder user message. `temperature`, `top_p`, `top_k` (0 or -1 is no limit, and a
value above the model's largest samples with that, as on Chat Completions), and `stop_sequences` (at most 64) enter Engine execution. A matched custom stop is returned as
`stop_reason:"stop_sequence"` together with the actual `stop_sequence`; context exhaustion returns
`model_context_window_exceeded`.

Thinking supports `disabled`, `adaptive`, `enabled` and `between_tools`. `between_tools` (no
thinking up front, thinking between tool calls) answers a user turn without Thinking and thinks
when the request continues after `tool_result` blocks (system messages that follow them, with text
or only an effort, do not end that continuation); only the generation prompt differs, so the
history and its cached prefix stay the same. It takes no `budget_tokens` or `display`, as in the
Anthropic API. Enabled Thinking takes
`budget_tokens >= 1024`, and that budget is passed to Engine. Unlike the Anthropic API,
`budget_tokens` may be omitted (ZCode sends none): Thinking is then on with the server's default
budget (`--default-thinking-budget`, none unless set), as with `adaptive`. Inkling 2 takes the budget too: its blocks count together, and once it is spent the turn opens no new one. A budget at
or above `max_tokens` is accepted, and the answer room ([Chat Completions](#openai-chat-completions))
takes its place: the
output limit would end thinking first, with no answer. Clients such as Qwen Code send a fixed
budget while shrinking `max_tokens` to the context left. The answer room also takes the place of a
budget just below `max_tokens` (which the Anthropic API accepts) when it leaves too few tokens to
close the thinking: Qwen Code's compaction sends `max_tokens` 20,000 with `budget_tokens` 19,999.
Visible
Thinking is returned with an opaque compatibility signature; SSE emits its `signature_delta`
before closing the block. A model that thinks in several blocks (Inkling 2) may think again after
text: a stream then closes the text block and opens a new Thinking block (and text after it a new text
block), as interleaved thinking does; each block's signature covers its own text. A whole response
keeps one Thinking block with all of the turn's reasoning. Request lowering reconstructs the local prompt from the visible
`thinking` text and treats `signature` as non-semantic transport metadata, so retained history
remains usable across serve restarts.

`thinking.display:"omitted"`, which current Claude Code sends on every request, returns each
Thinking block with an empty `thinking` string and no `thinking_delta` events. Its `signature`
(`signature_delta` when streaming) is `ninfer-reasoning.v1:` followed by the Base64 reasoning text,
so the reasoning stays out of the visible transcript but comes back with the block the client
echoes. When a replayed Thinking block has empty `thinking` and such a signature, request lowering
restores the reasoning from it, so the prompt (and its prefix-cache identity) is the one
`summarized` display would give; non-empty `thinking` text takes precedence, any other signature
stays non-semantic metadata, and a malformed Infernix signature fails with
`invalid_thinking_signature`. The signature is not encrypted or authenticated: this is a local
trusted server, and the value is the same reasoning text `summarized` display shows. The beta
`thinking.display:"updates"` is served exactly as `"omitted"`: Anthropic returns its reasoning blocks
empty the same way and adds readable progress-update blocks between tool calls, which the served models
do not write. Count Tokens ignores `display`. `preserve_thinking` remains a Infernix extension for closed-turn reasoning
history. `output_config.effort` passes its protocol-validated value to the
selected template, substituting the nearest value the template accepts as described above. As in
the Anthropic API, an effort is accepted with or without Thinking: with Thinking off (`disabled`, or
`between_tools` on a user turn) the turn stays without Thinking and the effort, which the served
models' templates read only while thinking, has no effect.
`output_config.format` accepts JSON Schema output as described above. `output_format`, its name in Anthropic's structured
outputs beta, is read the same way; both at once are refused.

User-defined tools support `name`, `description`, object `input_schema`, `input_examples`, and
`strict`. `tool_choice` accepts `auto`, `none`, `any`, or named `tool`; `disable_parallel_tool_use`
enforces a single-call limit. See the common tool contract above for schema and framing details.
`defer_loading:true`, the tool search tools (`tool_search_tool_regex_20251119`,
`tool_search_tool_bm25_20251119`) and `tool_reference` blocks inside a `tool_result` follow
[Deferred tools and tool search](#deferred-tools-and-tool-search). Tools that exclude direct model
calls, other Anthropic-provided/server tools, toolsets, MCP, and containers remain unsupported: a
request that declares one is refused, except with `tool_choice` `none`, which drops toolsets and
Anthropic-provided tools (the model calls no tool) and renders the other declarations as `auto` does. A non-empty
`mcp_servers` (the first MCP connector beta) is refused with `mcp_servers_not_supported`, again except under `none`.
`tool_result` preserves text/image order and marks
`is_error:true` explicitly in the model prompt. For a visible Assistant tool-use turn, the next
User turn must provide exactly one leading result for every declared ID; valid results are matched
by ID and normalized to call order. A history that begins with results remains valid as a truncated
or imported conversation.

Block-level ephemeral `cache_control` on tools and supported System/User/Assistant/tool-history
blocks creates explicit shared-prefix candidates. At most four distinct block-level breakpoints are
accepted. Request-level `cache_control` targets the last cacheable block: it merges with an explicit
breakpoint at the same target and TTL, conflicts at the same target with a different TTL, and needs
an available fifth slot when four different explicit targets already exist. TTL must be `5m` or
`1h`; it is a protocol hint, not a wall-clock residency guarantee. Mistral 5 Nano and Inkling 2 Mini ignore `cache_control`
markers: their prefix caches choose their own boundaries.

Infernix maps representable boundaries to exact prompt frontiers and ignores a legal but
unrepresentable advisory boundary without changing the prompt. A breakpoint on an empty first System
block, which the Anthropic API refuses, is ignored the same way: it marks no instruction text. Reuse still requires exact rendered
identity and can read an existing owner without another `cache_control`. Aggregate usage reports
verified reused tokens in `cache_read_input_tokens` and, with the prefix cache, in
`cache_creation_input_tokens` the prompt tokens past them whose state this request's snapshots made
reusable for a later request (its deepest snapshot within the prompt); as in the Anthropic API,
`input_tokens` is then the rest, so the three sum to the prompt. Without the prefix cache, or for a
prompt that publishes nothing, creation is `null`. Streaming emits `message_start` after Engine
admission commits the prefix selection and before transfer/prefill output, so its cache-read split
is already exact and creation is still `null` there; terminal cumulative usage matches the aggregate
response. `--claude-code-usage-compat` reports that start's `input_tokens` as a provisional `0`
instead (its cache-read split stays exact, and the terminal usage is unchanged), so a Claude Code
version that keeps the positive start value after the terminal `message_delta` corrects it to `0`
cannot count the prompt twice. Claude Code 2.1.309 and 2.1.322 (the latest release on 2026-11-11)
take the terminal `input_tokens` only when it is positive
([anthropics/claude-code#103901](https://github.com/anthropics/claude-code/issues/103901)):
without the option they persist a prompt part written to the cache in full as both input and
creation, with it every persisted usage sums to the prompt. The uncached count then travels only in that terminal event: a stream
the generation breaks off with an `error` event, or a transfer the client closes before it, carries
it nowhere, in either mode. It is a protocol workaround for that client, not a route: it
under-reports the prompt while a stream runs, so it is off by default and off for every other route
and for the non-streaming response.

Every successful Messages response also carries the llama.cpp-compatible top-level `timings`
object described for [Chat Completions](#llamacpp-compatible-request-observations), with the same
fields and semantics (`cache_n` equals `cache_read_input_tokens`). It is not an Anthropic field. A
stream attaches it only to the terminal `message_delta` event; `timings_per_token` and
`return_progress` are Chat Completions options and have no Messages equivalent.

Documents (plain text, custom content, and base64 or URL PDFs) and search results, with or without
citations, are described in [Documents, PDFs and citations](#documents-pdfs-and-citations). Files
API sources (`file_id`), server-tool blocks other than tool search, container uploads, and other
execution-dependent blocks are rejected with the missing capability identified. Metadata,
service tier, inference geography, protocol-version/beta headers, cache TTL, `context_management`, and unknown advisory
fields do not block an otherwise executable request. The request `model` is any non-empty local
proxy label and is echoed in the response; it does not select the resident artifact.

Every Messages response carries a `request-id` header; error bodies also carry `request_id` and use
Anthropic error categories. Local admission overload maps to HTTP 529 and queue/media timeouts to
HTTP 504. Streaming owns the full Anthropic block lifecycle for Thinking, text, and tool use. A
constrained call opens its `tool_use` block (`server_tool_use` for a tool search tool) when its name
is complete, streams `input_json_delta` fragments as the arguments are generated, and closes when the
call completes; a call the output limit cut closes before `message_delta` with the fragments it
streamed. Infernix streams every constrained call this way, so a tool's `eager_input_streaming` is
accepted and changes nothing. Free tool output sends each call as one `input_json_delta`. A call's `input` is
the arguments as the model wrote them, in the aggregate response as in the stream: a number keeps its digits
whatever its size (`18446744073709551617`, `1e400`), never re-serialized; arguments that are not one JSON object
by syntax, or whose escapes are not Unicode scalar values (a lone surrogate), are never published as a call. A
returned `tool_use` input is read as a JSON value, so a number beyond binary64 comes back rounded.

`POST /v1/messages/count_tokens` uses the artifact's tokenizer, chat template, and media expansion
without generation. It shares the same prompt normalization, tools, Thinking mode, Assistant
prefill, media processing, `output_config.format` (Mistral 5 Nano's prompt states the schema), and
cache-marker interpretation as Messages; output-only sampling and
streaming fields do not affect the count:

```bash
curl http://127.0.0.1:8080/v1/messages/count_tokens \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.8-27b",
    "messages": [{"role": "user", "content": "Count this prompt."}]
  }'
```

## Documents, PDFs and citations

The Anthropic route accepts `document` blocks (a `text` source, a `content` source of text blocks, a
`base64` PDF with `media_type` `application/pdf`, or a `url` PDF) and `search_result` blocks, in a User
message or a `tool_result`. A `file` source needs the Files API and is refused (`files_not_supported`),
as is a base64 source that is not a PDF (`documents_not_supported`). The OpenAI routes accept PDFs
as Chat `file` parts and Responses `input_file` parts; they have no citations.

**Prompt form.** Each block is rendered where it stands, from its own content alone, so a
conversation that resends the same documents renders the same tokens and keeps its prefix cache:
`<document>` with its `<title>` and `<context>`, then its text (a content source's blocks separated
by blank lines); `<search_result>` with its `<source>` and `<title>`, then its blocks; a PDF as
`<document>` with its title (or an OpenAI file's `filename`) and context, then per page
`<page number="N">`, the page's image and its text.

**PDFs** are read with PDFium, which the build needs (`tools/deps/fetch_pdfium.py` downloads the
pinned release; `build_native.bat` and the Dockerfile use it). A build without it refuses PDF
documents (`documents_not_supported`). One that needs a password or an unsupported security handler
is refused (`pdf_encrypted`), and bytes PDFium cannot open are `invalid_pdf`. In a tool's result, which an agent sends again on every
turn, a PDF that cannot be read becomes a one-line note that says why, and the request goes on. This includes
a build without PDFium and a PDF that would exceed the shared page limit. Each page's text comes
from its text layer, followed by the values of its filled text, combo-box and list-box form fields
(one a line). With `--vision`, each page is also rendered, its form fields drawn as a viewer draws
them, and enters the prompt as an image,
sized to the processor's 32-pixel grid so it is not resized again: at most 1,024 vision tokens a page
(about a million pixels), out of a budget of `min(32768, --max-context / 4)` tokens that the
request's PDFs spend in request order, less 1,024 for each image or video before them, so a page's
size depends only on what precedes it. On a Qwen model with a context above 32,768, where the pages and the
request's other images and videos do not fit the 32,768-token vision envelope together (a long PDF in the
history and a later screenshot), the pages shrink to make room: the PDFs share the largest multiple of 4,096
tokens that fits, or else take the smallest page size, and the prompt is refused only when that does not fit
either. A turn on which the page sizes change computes the prompt again from the first PDF on. A PDF whose
pages cannot all get the processor's smallest image (64 tokens, 256 x 256 pixels; about 256 pages at `--max-context 65536`) gives its remaining
budget to its pages without a text layer, and the others stay text only. A page left with neither
text nor an image carries a fixed note saying so, so the model knows it was not read. Without
`--vision` a PDF is text only, and one with no text layer at all (a scanned document) is refused with
`pdf_no_text`. Read PDFs (text and page images) stay in a 256 MiB server cache by their bytes, so an
agent that resends a PDF on every turn reads it once (a PDF over 128 MiB is read again each time).

PDF extraction accepts up to 1,048,576 UTF-16 code units per page and 8,388,608 across the request,
including form fields. Exceeding either limit returns `pdf_text_limit`. As with other unreadable PDFs,
a tool result receives a note. The pages' text, chunk IDs and images must also fit `--max-context`,
and a prompt that does not fit is answered like any other (`context_length_exceeded`, "prompt is too
long"). Neither pages nor bytes say how many tokens a PDF holds: of four NVIDIA manuals of 598-884
pages, the 19.2 MiB PTX ISA holds the same 1.2 MiB of text as the 2.3 MiB Runtime API, and each is
315,590-412,095 tokens on the Qwen3.8 tokenizer (a 120-page excerpt 89,185), past a 262,144-token
context. Bytes are already bounded by the request
body (`--max-request-mib`) and the request's media byte budget (256 MiB at most), which counts a PDF's
bytes but not its rendered pages (the vision budget bounds those). A request's PDFs may hold at most
1,000 pages together (`pdf_too_many_pages`; each PDF's page count, cached or not, is checked against the
pages the request has left before any of its pages is read), which bounds only the reading before the context check:
about 1 ms a page for the text (0.65-0.98 ms measured on those manuals), 1-2 ms a page for the
smallest images and 3-6 ms for the largest. PDFium serves one page at a time across the server, in
arrival order, so concurrent PDF requests take turns by page.

**Citations.** `citations: {"enabled": true}` is accepted on all of a request's documents or on none,
and separately on all of its search results or none (HTTP 400 otherwise), and not together with
`output_config.format`. A citable source is cut into chunks: the sentences of plain text and of each
PDF page (a sentence keeps the whitespace after it, so the chunks concatenate to the text; a full stop
before a lowercase word, after an abbreviation a number follows ("Fig. 3") or after a line's leading
number ("1. Install"), and a contents line's dot leader, end none), or each block of
custom content and of a search result. Each chunk's ID costs about 5-8 prompt tokens: those manuals
give 9-13 chunks a page, so citations add 74-100 tokens a page (10-20 % of their prompt). The model reads each chunk after its ID `[S.C]` (S
counts the request's citable sources from 0, C the source's chunks from 0) and, once, right after the
first citable source, an instruction to put the words of its answer that a passage supports in
`<cite ids="S.C,...">...</cite>`. The response turns each tag into a text block of its own, whose
`citations` hold one entry per run of consecutive chunks of one source, in the order the tag lists
them, each with its `cited_text` (the chunks' text):

| Source | Citation |
|---|---|
| plain text document | `char_location`: `document_index`, `document_title`, `start_char_index`, `end_char_index` (Unicode code points, end exclusive) |
| PDF document | `page_location`: `document_index`, `document_title`, `start_page_number`, `end_page_number` (1-based, end exclusive) |
| custom content document | `content_block_location`: `document_index`, `document_title`, `start_block_index`, `end_block_index` (end exclusive) |
| search result | `search_result_location`: `search_result_index`, `source`, `title`, `start_block_index`, `end_block_index` |

`document_index` and `search_result_index` count the request's documents and search results in
order. A stream sends a cited block's `citations_delta` events right after its `content_block_start`,
then its `text_delta` events; text that may begin a tag is held back until it is decided. A tag
whose IDs name no chunk is dropped with its closing tag and its text stays plain; IDs it names among
valid ones are dropped; `<cite>` without IDs, and a `</cite>` that closes nothing, stay text; an
empty tag gives no block; a tag around punctuation alone (a model that writes
`claim <cite ids="0.1">.</cite>`, as Qwen models without thinking often do) gives its citations to the
text block before it, which the punctuation ends; a tag still open when the text ends (the output
limit, a tool call) closes there, and one the end cut part-way is dropped. A tag longer than 512 bytes
(opening or closing, whitespace included) is text, wherever the stream splits it. The model never cites
inside its thinking. An assistant text block with citations sent back as history is rendered as the
cite tag it came from (a `char_location` or `content_block_location` range cites every chunk it overlaps,
not counting the whitespace between sentences, so a range that stops at a full stop and one that takes the
space after it agree; a range that is empty or reversed, over whitespace alone (Unicode whitespace, a no-break space included), naming no chunk, or whose `cited_text` is not in the chunks it names (the document was replaced or revised: a quotation is never widened to a whole page), leaves the block plain text without
its citations), so the next turn's prompt repeats what the model wrote and keeps the prefix
cache (a punctuation tag's block comes back as one tag around the whole block, which differs from
the generated text from that block on). `output_tokens`
counts the generated tokens, the tags included; `cited_text` is not generated and costs nothing.

## Deferred tools and tool search

Agent clients with large tool catalogs (many MCP servers) can mark tools `defer_loading:true` on
Anthropic Messages and OpenAI Responses. The client still sends every definition on every request,
but the prompt's tool list leaves deferred tools out: the model finds them with a tool search, and
a found tool's definition appears in the conversation at the search's result. Everything before that
result (System prompt, listed tools, earlier turns) keeps its tokens as tools load, so the prefix
cache keeps serving the conversation, and the first prompt carries none of the deferred schemas.

- **Rendering.** Listed tools render in the template's tool section exactly as before; a request
  that defers nothing renders token-identically to one without these features. A result that loads
  tools ends with the definitions in the model's own declaration wording. On the Qwen models that is
  `You now also have access to the following functions:`, a blank line, and the definitions inside
  `<tools>`...`</tools>`, one JSON function definition per line in the form the listed tools use (with
  `input_examples` when declared). On Inkling 2 it is `These tools are now also available:` and the
  definitions as its template's `tool_declare` block lists tools (one compact JSON array of
  `description`, `name`, `parameters` and `type`); its template declares tools only before the
  conversation, so tools loaded later are declared in the message that brings them, a form its
  calls on them have not been measured with. The text depends only on the loaded definitions, so a
  continuation Infernix runs and a later request that replays the same history render the same
  tokens. Each tool loads once per result.
- **Calls.** Every declared tool, deferred or not, belongs to the tool-call contract, which the
  Engine builds from the listed tools followed by the deferred ones (`PromptOptions::deferred_tool_jsons`).
  A call to a deferred tool parses, and is constrained under basic constraints or `strict:true`,
  like a call to a listed one, whether or not it has been loaded; the contract does not change as
  tools load. A named `tool_choice` may select a deferred tool.
- **Searching.** Infernix searches the deferred tools' names, descriptions, and their input schema's
  top-level property names and property descriptions. The regex search follows Python `re.search`
  with `IGNORECASE`, field by field (a field is one string, so `^` and `$` anchor to a name or a
  description), in linear time: patterns that need backtracking (backreferences, lookaround,
  possessive quantifiers, atomic and conditional groups) are refused as invalid input, as is a
  pattern over 200 characters or one that expands past 10,000 automaton states. Case folding
  follows Python's: only A-Z under `(?a)`, and in the default Unicode mode lowercase mappings plus
  `re`'s extra equivalences (`i`/dotless `ı`, `s`/`ſ`, `σ`/`ς`, `µ`/`μ`, ...), for literals and
  classes alike. Group names must be Python identifiers and unique, `(?<name>...)` is not Python
  syntax, and a flag turned on and off in one group (`(?i-i:...)`) or `a` with `u` is refused as
  Python's `re` refuses it. Name matches come
  first, then other matches, each in declaration order. The BM25 search (k1 1.2, b 0.75) ranks
  tools by word tokens split at non-alphanumerics and lower-to-upper case changes, lowercased, with a
  final plural `s` removed from words over three characters; name words count twice; fields and
  queries are normalized to NFC first, so composed and decomposed spellings are one word; queries are
  at most 500 characters. Results are capped by `limit` (1 to 10,000, default 5).
- **Server-side searches continue the response.** When the model calls a search tool Infernix
  executes (Anthropic's search tools, a hosted Responses `tool_search`), the response does not end:
  Infernix appends the call and its result to the conversation and runs another generation, as a
  client tool loop would. A generation that also calls a client tool, or that the output limit cut,
  ends the response after its searches run. One response runs at most 10 generations; the output
  budget (`max_tokens`, `max_output_tokens`) covers all of them; a continuation keeps the request's
  ingress reservation. Usage sums the generations' input, cached and output tokens; `timings`
  sum them too, except that time to first token is the first generation's. A tool choice that
  forced a call was satisfied by the search: continuations use `auto`, and a selection that named
  only the search tool is lifted.

### Anthropic Messages

Declare a search tool beside the tools:

```json
{"type": "tool_search_tool_regex_20251119", "name": "tool_search_tool_regex"}
{"type": "tool_search_tool_bm25_20251119", "name": "tool_search_tool_bm25"}
```

The `name` may be omitted but no other name is accepted. The model sees an ordinary function with
`pattern` (regex) or `query` (BM25) and an optional integer `limit`. Requests follow Anthropic's
rules: at least one tool stays listed (`all_tools_deferred`), a search tool is never deferred
(`invalid_deferred_tool`), a deferred tool carries no `cache_control` (`invalid_cache_control`),
and at most 10,000 tools are deferred (`too_many_deferred_tools`).

A search appears in the response as Anthropic returns it: the generation's calls in call order
(`server_tool_use` with a `srvtoolu_` id for a search, `tool_use` for a client tool), then each
search's result, then the next generation's blocks:

```json
{"type": "server_tool_use", "id": "srvtoolu_…", "name": "tool_search_tool_regex",
 "input": {"pattern": "weather"}}
{"type": "tool_search_tool_result", "tool_use_id": "srvtoolu_…",
 "content": {"type": "tool_search_tool_search_result",
             "tool_references": [{"type": "tool_reference", "tool_name": "get_weather"}]}}
```

A failed search returns `content: {"type": "tool_search_tool_result_error", "error_code":
"invalid_tool_input" | "execution_time_exceeded", "error_message": "…"}` with HTTP 200, and the model
reads `Tool search failed (code): message` as an error result; a search that matches nothing returns
an empty `tool_references` array, which the model reads as `No deferred tools matched the search.`
Streaming emits a search call as a `server_tool_use` block (`content_block_start` with an empty
`input`, one `input_json_delta`, `content_block_stop`) and its result as one `tool_search_tool_result`
block carried whole by its `content_block_start`. A response that reaches the generation limit ends
with `stop_reason:"pause_turn"`; one whose budget or context runs out after a search ends with
`max_tokens` or `model_context_window_exceeded`.

The client sends the assistant content back unchanged. Request lowering splits it at search results:
the blocks after a result belong to the generation the server ran after it, so the history renders
as the continuation did. Results follow call order even when a generation mixed a search with a
client call. A `tool_result` for a `srvtoolu_` id, a `server_tool_use` without its result, a result
before its call, a client `tool_use` answered nowhere before the next generation, and a search
history for a search tool the request does not declare are rejected; a `tool_reference` to an
undeclared tool fails with `tool_reference_not_found`. An Assistant message that ends with a search
result (a paused response) resumes with a new assistant turn.

A client that runs its own search (Claude Code's tool search, for example) returns `tool_reference`
blocks inside an ordinary `tool_result`:

```json
{"type": "tool_result", "tool_use_id": "toolu_…",
 "content": [{"type": "tool_reference", "tool_name": "get_weather"}]}
```

The referenced definitions load after the result's text and images. A `tool_reference` outside a
`tool_result` is rejected. Count Tokens lowers the same history.

Such a client may know tools it does not declare at all: Claude Code declares one deferred
`DeferredToolPlaceholder` and lists its MCP tools by name in a system reminder until its search
loads them. A request with a deferred tool and no tool search tool therefore takes a model's direct
call to an undeclared name as a `tool_use` for the client to judge (Claude Code runs a deferred MCP
tool called this way) instead of turning it into text, but for a name that no later request could send
back (over 256 characters, or others than ASCII letters, digits, `_` and `-`). The default constraints
(`tool_constraints:"basic"`) then admit any name of ASCII letters, digits, `_` and `-`, with free
arguments, beside the declared tools; a `tool_choice` that names tools still admits those alone. With
a tool search tool every deferred tool is declared, and a call outside the declared names stays text
under the default parser.

### OpenAI Responses

Declare one `tool_search` tool. Without `execution`, or with `"execution":"server"`, the search is
hosted: the tool's description lists what can be loaded, each namespace that has deferred members
(with the namespace description) and each top-level deferred function or custom tool (with its
description), and the model passes the names in `paths`. Infernix loads the named namespaces'
deferred members and the named functions; unknown names load nothing. A top-level deferred tool
and a namespace with deferred members may not share a name, since one path would load both
(`duplicate_tool_name`). The response shows

```json
{"id": "tsc_…", "type": "tool_search_call", "execution": "server", "call_id": null,
 "status": "completed", "arguments": {"paths": ["crm"]}}
{"id": "tso_…", "type": "tool_search_output", "execution": "server", "call_id": null,
 "status": "completed", "tools": [{"type": "namespace", "name": "crm", "tools": […]}]}
```

after the generation's other call Items, and the next generation's Items follow. A search Item has
no events of its own beyond `response.output_item.added` and `.done`. A Response that reaches the
generation limit, or the request's `max_tool_calls` hosted searches, ends `completed` after its last
searches; one whose budget or context runs out ends `incomplete`. A cancelled generation runs no search:
its hosted `tool_search_call` Items are `incomplete`, with no `tool_search_output`.

With `"execution":"client"`, the model sees the client's `description` and `parameters` (a default
`query` string otherwise), and its call ends the Response as a `tool_search_call` Item carrying a
`call_id`. The client answers with a `tool_search_output` Item of that `call_id` whose `tools` are the
definitions to load; they need not appear in `tools`, and remain callable in later turns. An
`additional_tools` Item (`role:"developer"`, non-empty `tools`) loads its tools at its own position,
which renders as a System message there: a template that refuses System messages after the first
message refuses the request. A tool loaded twice is one tool when the definitions are identical; two
different definitions of one name, in one Item (`tool_definition_conflict`, naming both `tools[...]`
positions) or in different Items of the input (`invalid_tool_history`), are refused. Schemas compare as
JSON values: member order is no difference, and two numbers agree when the 64-bit integers or doubles they are read as are equal. A loaded
definition with `strict:true` keeps its schema numbers exactly or is refused
(`unsupported_json_schema`), as a strict tool in `tools` is.

`defer_loading:true` needs a `tool_search` tool (`tool_search_required`), and a request declares at
most one. Hosted `tool_search_call`/`tool_search_output` Items without `call_id` pair in order; a
client `tool_search_output` names its call's `call_id`, and an output pairs only with a call of
the same `execution` (`invalid_tool_history` otherwise). A
Response stored for `previous_response_id` keeps its searches' results as history, and the wire
identity of every tool it declared or loaded (`tools`, `additional_tools`, a `tool_search_output`):
a later Response that does not redeclare such a tool still returns its calls as that tool's Item
type (`custom_tool_call` with its raw input, or `function_call`) in its namespace. A result Item must
be of its call's kind (`custom_tool_call_output` for a custom call, `function_call_output` for a
function call), with or without `name` (`invalid_tool_history`). A `name` and `namespace` it carries are
judged against its own call, whether that call is in the same request or a stored Response: another name is
`invalid_tool_history`, and another namespace that flattens to the call's name (`crm__lookup` for `lookup` in
`crm`) is `duplicate_tool_name`. Once a call is answered, a later Response may declare that flattened name
anew.

## Decisions

`POST /v1/decide` answers typed questions about one piece of evidence by reading the model's
next-token distribution where the answer would start: each option is named by a single-token label
(`A`-`Z`, `a`-`z`, `0`-`9`, then the uppercase bigrams the tokenizer encodes as one token), and the
answer is those labels' probabilities. Nothing is generated for these answers (`noul`, `choice`,
`score`), so such a question costs one prefill; `number`, `scalar`, `point` and `box` generate a
constrained digit chain (below). The wire shape is TypeSafe Jev's `POST /v1/systemone` (also served at that path), as served
by [ignis](https://github.com/gpillon/ignis); the prompt is the one ignis measured its accuracy with
(0.934 balanced accuracy over 144 authored decisions on the 27B, the declared labels holding a median
99.8 % of the distribution), byte for byte.

```bash
curl http://127.0.0.1:8080/v1/decide -H 'Content-Type: application/json' -d '{
  "state": "Help! My payouts have been failing for 3 days.",
  "questions": {
    "queue": {"type": "choice", "instructions": "Which queue should this ticket land in?",
              "criteria": {"payouts": "Money leaving the account",
                           "billing": "Money coming in",
                           "fraud": "Suspected fraud or account takeover"}},
    "urgent": {"type": "noul", "instructions": "Is the customer blocked right now?"},
    "mood": {"type": "score", "instructions": "How upset is the customer?",
             "criteria": ["calm", "annoyed", "angry", "furious"]}}}'
```

```json
{"model": "qwen3.6-27b",
 "answers": {
   "queue": {"type": "choice", "choice": "payouts", "confidence": 0.98,
             "probabilities": {"payouts": 0.98, "billing": 0.01, "fraud": 0.01},
             "answer_mass": 0.999},
   "urgent": {"type": "noul", "noul": 0.93, "answer_mass": 0.998},
   "mood": {"type": "score", "score": 1.62, "confidence": 0.71,
            "legend": {"0": "calm", "1": "annoyed", "2": "angry", "3": "furious"},
            "probabilities": {"0": 0.01, "1": 0.36, "2": 0.6, "3": 0.03},
            "answer_mass": 0.997}},
 "usage": {"input_tokens": 393, "output_tokens": 0, "cached_input_tokens": 220,
           "computed_prefill_tokens": 173}}
```

(Values illustrative.)

- **`state`** is a string, JSON object or array, or OpenAI content parts (an array whose every
  element is an object with a string `type`), so the evidence may include images. Object key order
  is kept: the model reads the evidence in the order it was written.
- **`questions`** maps ids of your choosing to questions, answered under the same ids in the same
  order. A question has `type`, `instructions` (alias `question`: a string, object or array) and
  `criteria` (alias `options`; giving both an alias and its field requires equal values, their members in the same
  order):
  - `noul`: optional `{"true": description, "false": description}` (defaults `Yes`, `No`); answers
    `noul`, the true option's probability.
  - `choice`: an object of option name to description, `null` meaning the name describes itself;
    answers `choice`, the per-option `probabilities` and `confidence`, the top probability.
  - `score`: an ordered array of at least two level descriptions; answers `score`, the expected level
    index (it can land between levels), a `legend`, the `probabilities` and `confidence`,
    `1 - standard deviation / half the level range` (an even split between adjacent levels is
    confident; one between the extremes is not).
- **Generated primitives** write their answer under a token constraint: every output step may only
  produce the tokens the schedule permits (a digit, or the one token of a forced literal such as
  `{"x":`), so the run cannot leave the answer's shape. They cost a prefill plus one output token per
  step, verified speculatively like any other generation. Each takes `instructions` and an optional
  `digits`, and answers with the per-digit trace (`digits`: each digit and its probability among the
  ten) and an `uncertainty` in units of the value, `sum((1 - p) * 10^place)` — the model's own
  statement of its resolution, not a bound. A scalar's steps after its first also offer the point and
  the closing brace; a digit's probability there is its share of the ten digits' mass, so whether the
  number continues is not counted as uncertainty about the digit:
  - `number`: a whole number in a field of `digits` digits (1-6, default 3), right-aligned and padded
    with zeros, which carry no uncertainty; answers `number`.
  - `scalar`: a number of at most `digits` digits (1-15, default 8) that may be negative or have a
    decimal part, closed by the model with `}`; answers `value`, the `text` the model wrote, and the
    errors `malformed_scalar`, `too_many_digits` or `run_cut_short` instead of a guess. Unlike ignis,
    the colon after `{"value` is a choice between `":` and `":-`, the single token the Qwen tokenizer
    writes for a colon followed by a minus sign: ignis forces `":` and offers a separate `-`, a
    sequence the model almost never writes, which left a negative answer about 1 % of the mass.
  - `point` and `box`: a position (`x`, `y`) or bounding box (`x0`, `y0`, `x1`, `y1`) on a
    0-`10^digits - 1` scale over the state's one image (`digits` 1-6, default 3), answered in that
    image's own `pixels` (each axis rescaled by its own side) beside the `normalized` reading, with
    `method: "chain"`. A state without exactly one image, or with a video beside it, is refused (`spatial_needs_one_image`); a PDF may stand before or after the image, and `pixels` are still the image's. A `box` whose top-left corner lies past its bottom-right answers the per-question error `inverted_box`.
  Their prompts are ignis's texts (`point` at three digits is the one its pointing measurements
  used); `answer_mass` is the lowest share of the distribution any chosen step's tokens held.
  The primitives spell a number one digit a step. A model whose tokenizer writes digits in groups
  (`"10"` one token, as Inkling 2's does) never writes a number that way, so the digits' share of the
  distribution collapses and the answer is noise (a spider's legs read 60 at a mass of 5e-9 on Inkling
  2): such a server refuses the generated types (`question_type_unsupported`, HTTP 400) and serves
  the readout types.
- **Option order is part of the prompt**: each option is shown under the label at its position, so
  reordering options asks a different question.
- **`answer_mass`** is the declared labels' share of the whole next-token distribution. Near 1 the
  model answered inside the declared set; a low mass means the probabilities are renormalized noise,
  however plausible the winner looks. `confidence` is not calibrated beyond what ignis measured on
  its authored set (every answer above 0.9 correct).
- **Validation is all-or-nothing** before any prefill: a malformed question, more than 256 options
  (the width ignis measured without decay) or more than the tokenizer can label, an empty
  instruction, an unknown question field, a key other than `true` and `false` in a `noul`'s criteria
  (`malformed_criteria`), a question that gives both a field and its alias with different values
  (`conflicting_fields`), `digits` on a readout or `criteria` on a generated type,
  digits out of range, or a type not listed here (`question_type_unsupported`; ignis's
  attention-read `locate` and head-based `point`/`box` are not served) refuses the whole request with
  HTTP 400. Thinking is refused (`thinking_unsupported`), whether asked by `enable_thinking: true` or by a
  `reasoning_effort` other than `none`, `default` or `auto`, at the top level or in `chat_template_kwargs`: the answer
  is read where the prompt ends, where a thinking prompt opens a reasoning block. Every question's prompt ends where
  the answer starts: a Qwen template's prompt with thinking off already does, and on Inkling 2, which writes its own
  reply header and thinks at every effort, the prompt ends with that header (`<|message_model|><|content_text|>`), so
  the model answers without a thinking block (the prompts were measured on Qwen; Inkling's accuracy on them is not).
- **Evidence placement and reuse.** JSON evidence follows the instruction in the system message, and
  content parts lead the user turn and end at an explicit prefix-cache boundary. The first question
  runs alone; the rest take all lanes (`--max-concurrency` plus `--decision-lanes`), each as soon as a lane is free, and a question resumes
  from the cached
  evidence when its prompt up to the evidence is the same as an earlier question's. The system
  instruction differs by question type (the readout types share one; `number`, `scalar`, `point`
  and `box` each have their own, which also changes with their `digits`), and it comes before the
  evidence, so N questions with one instruction over one state (an image included) prefill and
  encode it once; each further instruction pays its own prefill of the evidence. Mistral 5 Nano and Inkling 2 Mini ignore
  the boundary behind the content parts, so later questions about the same pictures may read them again.
  Each URL or file part of `state` is read once for the decision, before the first question, and every
  question is given those bytes: a URL whose response changes cannot show two questions different images, and a
  read that fails fails the decision (its media error) rather than one question. Nothing is kept across requests.
  `usage.cached_input_tokens` and `usage.computed_prefill_tokens` show the split.
  `usage.output_tokens` counts the generated primitives' output steps; readout questions add none.
- **Failures after validation are per question**: a question that fails during execution answers
  `{"type": "error", "code", "message"}` beside its siblings' answers. A request whose every
  question failed by an error raised during the run returns the first question's error status instead; a
  question whose answer could not be read from a completed run (`malformed_scalar`, `too_many_digits`,
  `run_cut_short`, `off_schedule`, `inverted_box`, `undefined_distribution`: the readout gave the labels no
  finite probability) stays a per-question error answer in a `200` response.
- Each question is one engine request in the request log and metrics (`protocol: "decide"`): a
  readout with one staged output token that is never returned, a generated primitive with its run.
- **Scheduling.** Every question is a decision to the Engine. It is queued ahead of the waiting
  requests that are not questions, takes the next prefill turn ahead of other prefilling requests,
  and is paused under resource pressure only when nothing else can be. The priority is bounded, so
  a stream of questions cannot starve other requests: each waiting request is still admitted after
  at most `--max-concurrency` later arrivals (questions included), and a prefilling request waits
  for questions only until others have prefilled twice its remaining prompt. `--decision-lanes N`
  also reserves `N` more lanes that only questions take, so a question does not wait for a
  generating request to finish (it can still wait for other questions, or for capacity); without it
  a question needs a free lane like any request. On the Qwen3.5 family (the 27B, 35B and 122B) a
  question publishes its evidence prefix to the prefix cache but no endpoint snapshot of its own, so
  questions do not displace a conversation's cached state; Inkling 2 publishes no endpoint at a
  finish in any case, and Qwen3.8-Flash-Next keeps its snapshots in RAM
  ([resource scheduling §5.4](maintainer/resource-scheduling-and-context-cache.md#decisions)).

## Teacher-forced scoring

`POST /v1/score` returns the log-probability of every token of a given continuation after a given
prompt, and the engine's own top-k next-token distribution at each of those positions. Nothing is
generated: the whole sequence is scored in one teacher-forced pass by `Engine::score_tokens`. Several
continuations of one prompt come as one request each. Sent one after another, or at the same time, they
compute a prompt of 1,024 tokens or more once, and each has the scores that it has alone (not with
`--lossless` on the Qwen models and Inkling 2, nor with Qwen experts outside VRAM). Seven more
continuations of a prompt of 3,000 tokens took 194 ms in place of 1,630 on Qwen3.8-27B, 244 in place
of 660 on Qwen4-35B-A3B and 400 in place of 1,336 on Inkling 2 (RTX 5090, 28 December 2026). For it
such a prompt ends a call at its last multiple of 128 tokens, which costs a text that shares nothing
4, 20 and 18 % more time there. It
needs a server started with `--causal-scoring`; a generation server answers `501` with
`code: "scoring_not_enabled"`. A scoring server generates nothing: `/v1/chat/completions`,
`/v1/responses`, `/v1/messages` and `/v1/decide` answer `501` with `code: "generation_not_enabled"`
before anything runs (token counting still answers). It scores one request at a time without
speculation, vision or the prefix cache, and its startup log names the settings of a generation
configuration (`--max-concurrency`, a drafter, `--prefix-cache-file`) that this leaves unused. It
takes a fixed `--max-context N` (the longest prompt plus continuation it scores): `--max-context auto`
sizes a generation server and is refused, and the launcher's preview says so when the switch is on.

A request is prepared (chat template and tokenization) concurrently with the others and then waits
for its turn in the order its preparation finished, not the order it was admitted: a request with a
short prompt can start scoring before an earlier one with a long prompt. At most
`--max-pending-requests` hold a slot beside the one being scored, from admission through
preparation and waiting (more are refused as the generation queue refuses them), and a request not
yet started when its client disconnects (`499`) or when `--pending-timeout-ms` passes (`503`
`request_queue_timeout`) gives up without starting. That is checked before its preparation, between
its prompt and its continuation, after them, while it waits, and at the moment it would start,
whether it was waiting behind another or reached its turn at that moment. A score that has started
runs to its end.

A score that fails inside the engine fails its own request, and the server carries on. If the engine
cannot be recovered after it, nothing more can be scored: the server then stops and `infernix-serve`
exits with status **2**, as after a failed generation engine (How failures end, above).

Uses: KL divergence between two models or settings over the same prompts (each response carries
the distribution at every position, not only the target token's probability), and the
log-likelihood requests of evaluation harnesses such as lm-evaluation-harness.

| Field | Meaning |
|---|---|
| `apply_chat_template` | **Required**, `true` or `false`. `true` renders the prompt exactly as `/v1/chat/completions` renders it, generation prompt included; `false` encodes `prompt` as raw text with no template and no special token added. There is no default, because it decides which distribution is measured. |
| `prompt` | A string. With the template it is one user message. |
| `messages` | Chat Completions turns, text only (`score_text_only` otherwise). Needs `apply_chat_template: true`. Exactly one of `prompt` and `messages`. |
| `enable_thinking`, `reasoning_effort`, `preserve_thinking`, `chat_template_kwargs` | Template options, parsed as on `/v1/chat/completions`. Refused when `apply_chat_template` is false (`template_option_without_template`). |
| `tools` | Tool declarations, parsed as on `/v1/chat/completions`, rendered by the chat template (a scored agent prompt). Needs `apply_chat_template: true` (`tools_need_template`); nothing is called or generated. |
| `continuation` | **Required**, non-empty. Encoded as raw text after the prompt; each of its tokens is one scored position. Position 0 is the prompt's own next-token distribution, whatever the continuation's first token is. Raw text (here and a raw `prompt`) encodes a special token's text as that token, as Hugging Face's tokenizers do by default, on every model but Muse Glimmer 1.5 (there it is ordinary text): on Inkling 2, whose chat prompt ends after a closed message, a continuation that starts with `<\|message_model\|><\|content_text\|>` scores the reply header at positions 0 and 1 and the answer's first token at position 2. |
| `top_k` | `0` to `256`: the most probable tokens returned per position, in descending order. Above `256` is refused (`top_k_out_of_range`), never narrowed. |
| `hidden_states` | Optional, `true` or `false` (default). `true` also returns every layer's hidden state at the prompt's last token, the position whose distribution is position 0 (below). Not on `--lossless` (`invalid_score_request`). |
| `open_answer` | Optional boolean, default `false`. With `apply_chat_template` true, `open_answer` true renders the same answer opener as `/v1/decide` and sets `enable_thinking` false. An explicit `enable_thinking` true or a non-boolean opener gives `invalid_open_answer`. The opener belongs to the prompt. On Nano this appends the two controls `[THINK][/THINK]` at low effort. On Inkling 2 and Muse Glimmer 1.5 it ends the prompt after the reply header naming the channel or recipient, so position 0 is the answer's first token (without it, it is that header's token). Literal continuation text cannot insert these controls. |
| `hidden_states_position` | Optional, `"prompt_end"` (default) or `"last_user_end"`: with `hidden_states` true and `apply_chat_template` true, the hidden states at the end of the prompt's last user message (Nano’s `[/INST]`, Muse Glimmer 1.5's `<\|eot\|>` or the Qwen templates’ closing `<\|im_end\|>`, where [`--dynamic-ablation`](ablate.md#dynamic-ablation)'s gate reads) instead of its last token. Mistral 5 Nano, the Qwen3.5 family, Qwen4-35B-A3B, Qwen3.8-Flash-Next and Muse Glimmer 1.5 only (another model answers `invalid_score_request`); anything else is `invalid_hidden_states_position`. |
| `model` | Optional. Resolved as on `/v1/chat/completions`: another name than the server's answers `404` `model_not_found` (unless `--any-model-name`). The response's `model` is the server's public model ID. |

An unknown field is refused with `400` and `code: "unknown_field"`. Prompt plus continuation must fit
the server's `--max-context` (`context_length_exceeded`).

A request (Qwen3.8-Flash-Next, NVIDIA NVFP4-QAD):

```json
{"model": "pr1test", "apply_chat_template": true, "messages": [{"role": "user", "content": "Say hello."}],
 "enable_thinking": false, "continuation": " Hello there", "top_k": 2}
```

and its response:

```json
{
  "object": "score",
  "model": "pr1test",
  "chat_template_applied": true,
  "enable_thinking": false,
  "top_k": 2,
  "max_top_k": 256,
  "positions": [
    {"token_id": 21251, "token": " Hello", "logprob": -9.647107124328613,
     "top_logprobs": [{"token_id": 9419, "token": "Hello", "logprob": -0.0006939148879610002},
                      {"token_id": 12675, "token": "Hi", "logprob": -8.805469512939453}]},
    {"token_id": 1017, "token": " there", "logprob": -5.637060165405273,
     "top_logprobs": [{"token_id": 0, "token": "!", "logprob": -0.01845814660191536},
                      {"token_id": 248046, "token": "<|im_end|>", "logprob": -4.612805366516113}]}
  ],
  "usage": {"prompt_tokens": 15, "continuation_tokens": 2}
}
```

The continuation's own tokens are scored whatever their rank. Here the model's first choice after
the generation prompt is `Hello` with no leading space, so the continuation's ` Hello` scores −9.65:
write the continuation as the text that follows the prompt, boundary spacing included.

`enable_thinking` is the template's thinking switch as rendered (`null` without a template).
Repeating a request returns byte-identical output.

With `"hidden_states": true` the response also carries `hidden_states`: one row per layer, `hidden_size` numbers
each (the BF16 values exactly), at the prompt's last token. Row `L` is the hidden state layer `L` hands on: on the
Qwen3.5 family the residual after layer `L`; on Qwen3.8-Flash-Next, whose residual is four hyper-connection streams,
layer `L + 1`'s mixer input, and for the last layer its MoE input; on Inkling 2 the residual after layer `L` on its last
visit (the 24 physical layers, a core layer's on the loop's third pass). It is what
[fitting an ablation sidecar](ablate-fitting.md) measures directions from; the scores are the same with and without
it. A 27B's rows are 64 x 5,120 numbers, so the response grows by a few MB.

Under `--dynamic-ablation on` ([Dynamic ablation](ablate.md#dynamic-ablation)) on Inkling 2 a request with
`apply_chat_template` true is gated as a generation request is: the response then carries `ablation_gate`, `{"score", "threshold", "cut",
"cut_prefill_tokens", "stock_prefill_tokens", "turn"}` (the highest score of the prompt's user turns, the positions
the cut pass and, before the gate cut the window, the stock pass computed, and the first turn that reached the
threshold), and with `cut` true every value above is the cut model's (the window scored again with it). A raw prompt
is scored on the stock model and the response has no `ablation_gate`. On the Qwen models (Qwen3.8-27B, Qwen4-35B-A3B,
Qwen3.8-Flash-Next) `/v1/score` is not gated: every window is scored on the stock model, with no `ablation_gate`.

## Authentication and CORS

Pass `--api-key VALUE` to require the same value as an OpenAI bearer token or Anthropic
`x-api-key` header. `GET /health` and CORS preflight requests remain unauthenticated. A server
started without `--api-key` on a `--host` other than loopback (`127.0.0.0/8`, `::1`, `localhost`),
such as `0.0.0.0`, logs a warning that anyone who can reach the port can use the model.

```bash
curl http://127.0.0.1:8080/v1/models \
  -H 'Authorization: Bearer local-secret'
```

`--cors` adds permissive browser CORS headers. It is disabled by default.
The server and launcher expose `X-Infernix-Draft-Generation`, `X-Request-Id`, `Request-Id` and `Retry-After`
to browser clients when enabled. A launcher failure after opening a Responses stream uses `response.failed`.

Without `--api-key` and `--cors`, a request from a web page (it carries an `Origin` header, or `Sec-Fetch-Site` other
than `none`) is answered only when its `Host` is an IP address or `localhost`: a page that renames itself to this
machine's address (DNS rebinding) is refused with 403 `foreign_host`. Programs and containers send neither
header and may use any name. A page that reaches the server by machine name, or a desktop client built on a browser that
does, needs `--api-key` or `--cors`, or the IP address. So does a page behind a reverse proxy or a tunnel that passes on
the name it was called by (Caddy, Traefik and cloudflared do): the proxy hands the page's headers on. There, give the server
a key, or let the proxy set `Host` to the server's own address. Over plain HTTP a browser marks neither header on a page's own
`GET`, so this does not keep such a page from reading `/metrics`, `/monitor` or `/slots`; `--api-key` does.

## Server options

The table lists executable defaults. The startup example selects a long-context FP8/MTP3 profile.

| Option | Meaning | Default |
|---|---|---:|
| `--config FILE` | read options, and the artifact path, from a TOML file ([Configuration file](#configuration-file)); command-line options override it, except that a repeatable option's values add to the file's and a flag the file sets stays set | unset |
| `--option-table` | print, as JSON, which model kinds each option that does not apply to every model applies to (`{"models": [...], "kinds": [{"name", "model_type", "architecture", "offloaded_experts"}], "options": [{"flag", "applies", "why"}]}`; the table the Engine's starts enforce, `include/infernix/option_table.h`) and exit; the launcher reads it. Given alone | unset |
| `--plan FILE` | size a start with the other options on this machine without loading the model, write the plan to `FILE` (`-`: standard output) as JSON and exit `0` (fits), `3` (does not fit) or `1` (no plan) ([Sizing a start without loading](#sizing-a-start-without-loading)) | unset: start the server |
| `--plan-freed-vram-mib N`, `--plan-freed-ram-mib N` | with `--plan`: count N MiB of the VRAM or RAM in use as free, for a server that will have stopped before this one starts ([Sizing a start without loading](#sizing-a-start-without-loading)) | `0` |
| `--host H` | listen address | `127.0.0.1` |
| `--port N` | listen port | `8080` |
| `--api-key KEY` | required bearer or `x-api-key` value | unset |
| `--model-id ID` | override the public OpenAI model alias | artifact `metadata.name`, or architecture name |
| `--any-model-name` | serve OpenAI-route requests whatever non-empty `model` they name, reporting the public model ID (see Chat Completions) | off: other names are 404 `model_not_found` |
| `--chat-template FILE` | replace the artifact's chat template at startup; it must be one the target accepts. Mistral 5 Nano stores none and encodes chats natively; a file replaces that encoding and sees the Hugging Face variables | artifact template |
| `--loop-adapter PATH` | apply a recurrent-depth loop adapter at runtime: a Looped Qwen3.8-27B, Looped Qwen4-35B-A3B or Looped Qwen3.8-Flash-Next adapter's folder, or its `ckpt_*.safetensors` with the `.json` of the same name beside it. Qwen3.5 dense models, Qwen4-35B-A3B and Qwen3.8-Flash-Next ([Looped Qwen](looped-qwen.md); beside `--ablate` on each and `--lora` on the Qwen3.5 dense models and Qwen4-35B-A3B) | none |
| `--loop-passes N` | passes over the loop adapter's core layers, 1-8 (1 is the base model) | 3 (Qwen4-35B-A3B and Qwen3.8-Flash-Next: the adapter's `num_passes`) |
| `--loop-default-passes N` | the loop depth of a request that names none in its `loop_passes` field (1 to `--loop-passes`, which is the deepest a request may run) ([Looped Qwen3.8-27B](looped-qwen.md#per-request-depth)) | `--loop-passes` |
| `--loop-cd-omega X` | LoopCD-Hidden on the loop's last pass with weight `X` (the release uses 0.15), for requests that think; a request with thinking off runs without it and shares no cached prefix with one that runs with it ([Looped Qwen3.8-27B](looped-qwen.md)) | 0 (off) |
| `--loop-prompt-split` | prompt chunks run the loop's core once and give the later passes that state; decode and verification run every pass. Faster prompts, changed output. Qwen4-35B-A3B only ([Prompt split](looped-qwen.md#prompt-split---loop-prompt-split)) | off |
| `--dynamic-lora PATH` | apply a compatible PEFT adapter to selected conversations, requires `--ablation-gate`; a `--lora` adapter and a loop adapter may run beside it ([Dynamic LoRA](lora.md#dynamic-lora)) | none |
| `--ablation-gate FILE` | standalone detector or gated sidecar for `--dynamic-lora` | none |
| `--lora PATH` | apply a LoRA adapter at runtime: a Hugging Face PEFT adapter's folder, or its `adapter_model.safetensors` with `adapter_config.json` beside it. Supported projections depend on the model family. `--lossless` computes it as PEFT does. `--model-id` names the adapted model ([LoRA adapters](lora.md)) | none |
| `--ablate FILE` | apply an ablation sidecar at runtime: its `.safetensors` file, cutting one direction from the residual writes of the layers and lanes it lists. Every model; refused with `--lossless` ([Ablation sidecars](ablate.md)) | none |
| `--dynamic-ablation on\|off` | `on` (Mistral 5 Nano, Inkling 2, Qwen3.8-27B, Qwen4-35B-A3B, Qwen3.8-Flash-Next and Muse Glimmer 1.5, with `--ablate` and a sidecar that has a `gate`): each request runs on the stock model unless the gate, read at the end of each of its user messages, sends it to the cut, which it then prefills again with, and its conversation's later requests stay cut ([Dynamic ablation](ablate.md#dynamic-ablation)); `off`: `--ablate` cuts every request | `off` |
| `--claude-code-prompt as-sent\|local` | Anthropic Messages from Claude Code: use its System prompt as sent, or replace its Claude-specific parts with a short local-agent preamble ([Anthropic Messages](#anthropic-messages)) | `as-sent` |
| `--rope-yarn-factor F` | startup-fixed runtime YaRN factor, finite `[1,4]`; extends allowed ceiling only; Inkling 2 (no RoPE: it reaches 1,048,576 positions natively), Mistral 5 Nano and Muse Glimmer 1.5 refuse it | `1` |
| `--max-context N\|auto` | logical context ceiling of each sequence. `auto` sizes it at startup to the largest context whose smallest reservation fits beside the weights (what `--plan` reports as `max_context`), within the model's positions, so one request may fill the KV cache; startup logs the value and `/v1/models` and `/metrics` report it. With it the KV capacity defaults to `auto` (also with `--no-prefix-reuse`), and an explicit `--kv-capacity N` is its ceiling. Qwen3.5-family models whose experts stay in VRAM (the 27Bs, the 35B-A3B), Qwen4-35B-A3B (its experts resident) and Muse Glimmer 1.5; offloaded experts and Qwen3.8-Flash-Next refuse it, as the KV cache would take their expert cache's VRAM. Inkling 2: the lanes share one KV pool, so `auto` is the largest context one request holds beside the weights (a pool of that one context), on the 64-token page grid, up to 1,048,576 | `8192` |
| `--kv-capacity N\|auto` | explicit shared Main Text KV capacity, or maximize it from remaining GPU memory (with offloaded experts, as on Qwen3.8-Flash-Next and Qwen3.5-122B-A10B, `auto` is `--max-context` x `--max-concurrency` and the expert cache takes the rest); omitted means `auto` with the prefix cache and `--max-context` with `--no-prefix-reuse`. Inkling 2: the pool the lanes share, with or without the prefix cache; it holds at least `--max-context` (one request's whole context), and when the lanes outgrow it a request pauses with its output unchanged ([Inkling 2's prefix cache](#inkling-2s-prefix-cache)) | `auto` |
| `--vram-headroom-mib N\|auto` | VRAM in MiB that startup sizing leaves free for the display and other programs (`auto` = 1024 with a display on the GPU or when that is unknown, 512 there with offloaded experts whose cache can resize, 256 without a display). Qwen3.5: after `--kv-capacity auto` sizes the KV pool (requires `auto`). Qwen4-35B-A3B with resident experts: after `--kv-capacity auto` or `--max-context auto` sizes the KV pool, otherwise a margin the start's check keeps. Offloaded experts (Qwen3.8-Flash-Next, Qwen3.5-122B-A10B, the Qwen4-35B-A3B FP8 artifact, Mistral 5 Nano): after the expert cache takes the rest ([details](qwen3_8-flash-next.md#vram)). Inkling 2: what `--max-context auto` and the prefix cache's `--kv-capacity auto` leave; a start that sizes neither refuses it | `auto` |
| `--vram-past-budget` | Windows: also size into the VRAM the Windows per-process budget withholds (~0.6 GiB on an RTX 5090), measured at startup: with offloaded experts (Qwen3.8-Flash-Next, Qwen3.5-122B-A10B, the Qwen4-35B-A3B FP8 artifact) the expert cache (~240 more expert frames), otherwise the KV pool of `--kv-capacity auto` (more KV, so more context in VRAM and a larger Device prefix cache). Every startup reading, the Program's check that its allocations landed in VRAM and the free VRAM the server reports count it. That memory may be moved to system memory if another program needs VRAM: an expert cache then shrinks, while a KV pool stays and runs slower until the VRAM frees ([details](qwen3_8-flash-next.md#vram)). Inkling 2: for `--max-context auto` and the prefix cache's `--kv-capacity auto` only (a start that sizes neither refuses it) | off |
| `--expert-tail-skip R` | Artifacts with offloaded experts (Qwen3.8-Flash-Next, Mistral 5 Nano, Qwen3.5-122B-A10B, Qwen4-35B-A3B with its experts in RAM), approximate: trades quality for decode speed. In decode and verification rounds, a routed expert missing from VRAM that every token of the round routes at top-k rank `R` or lower (`1..k-1`, 0-based, with k = 10 on Flash-Next, Qwen4-35B-A3B and Nano and 8 on the 122B; k-1 skips least) is neither copied nor computed: it adds zero and the other experts keep their router weights. On Nano this applies to jobs of up to eight entries with CPU-assisted decode. It can reduce quality and makes outputs depend on cache contents. Prefill is unchanged. Both `--reproducible` and `--lossless` refuse it. Strata does the same by default at rank 7 (`STRATA_ROUTE_TAIL_SKIP=7`) ([details](qwen3_8-flash-next.md#expert-tail-skip)) | off |
| `--expert-state FILE\|off` | Offloaded experts (Qwen3.8-Flash-Next, Qwen3.5-122B-A10B, the Qwen4-35B-A3B FP8 artifact and Mistral 5 Nano) use the expert cache's saved state. At startup the engine fills the VRAM expert cache with the experts the file ranks highest (about 1 s for a full cache) and starts their use counts from it; it writes the file when it stops and every 10 minutes between requests (through a new `FILE.<pid>-<n>.tmp` beside it and a rename). A file that cannot be written is a warning in the log; on Windows a path of more than 259 characters needs the system's `LongPathsEnabled` setting. A file from another artifact or of another size is ignored and replaced. Without a usable file Qwen3.8-Flash-Next and the Qwen4-35B-A3B FP8 artifact seed the cache from their built-in calibrated expert orders instead, and with one the SSD tier's RAM takes the experts the file never ranked in that order; the 122B seeds half its frames. Nano requests a full seed for the exclusive layout, half otherwise. `off` starts with an empty cache, no seed, and saves nothing; cold benchmarks need it. Beside it, `FILE.cpu-rates` keeps the CPU expert team's settled rates for this CPU, artifact and team. With `--cpu-rates saved` (the default) a start that finds its entry takes those rates as the session's with no readings; with `--cpu-rates measure` every start still reads the rates, and when its first two readings agree with the stored ones within 10 % it skips the 4 s settling pause (otherwise it settles in full and, on a quiet CPU, stores its own); a measuring session uses that start's readings, and a changed machine or configuration is simply a new entry | `<artifact>.expert-state` |
| `--cpu-rates saved\|measure` | Qwen4 and Mistral 5 Nano CPU expert teams. `saved` reuses matching rates beside the expert state and measures on first use. `measure` takes new readings on every start. Qwen4 may wait for up to 20 s per reading for a quiet CPU. Nano uses consecutive readings on first use in saved mode. Resident Qwen4-35B-A3B NVFP4 artifacts have no CPU team. Other families refuse this flag. | `saved` |
| `--expert-stripe FILE` | Offloaded experts (Qwen3.8-Flash-Next, Qwen3.5-122B-A10B, Qwen4-35B-A3B, Mistral 5 Nano) with the SSD expert tier: an expert stripe (`tools/flash_next/expert_stripe.py`) holding the tail of every expert record on a second drive; each record not in RAM is then read in two parts, its head from the artifact and its tail from the stripe, at the same time. The stripe must belong to the artifact. Qwen ignores it when every expert fits in RAM. Nano validates an explicit stripe and uses the tier for its startup reads ([guide](qwen3_8-flash-next.md#ssd-expert-tier)) | none |
| `--max-concurrency N` | resident execution lanes; valid range `1..8` | `1` |
| `--causal-scoring` | start the engine for teacher-forced scoring (the `CausalScoring` purpose `perplexity` and `certify` use): `POST /v1/score` answers and nothing generates, so there is no warm-up ([Teacher-forced scoring](#teacher-forced-scoring)) | off |
| `--decision-lanes N` | `N` more lanes that only `/v1/decide` questions take, so a question does not wait for a generating request to finish ([Decisions](#decisions)); `--max-concurrency` plus `N` is at most 8, and the `max_concurrency` metric counts both. Each costs Device memory like any lane (a StateImage, buffers, Graph rows): an automatic `--kv-capacity` pool is that much smaller, an explicit one needs that much more free memory. On the Qwen3.5 family startup logs the planner's estimate of the cost (`decision lanes: ...`) | `0` |
| `--prefill-groups on\|off` | Prompts admitted together can share a call on Inkling 2, Qwen3.8-Flash-Next, [Mistral 5 Nano](mistral5-nano.md) (automatic with Dense8, INT8 KV and more than 128 fresh tokens per request), and Qwen3.5 with `--fast-path prefill-groups`. Sharing can finish a burst sooner while delaying its first reply or interrupting a reply in progress for longer. Use `off` for one prompt per call. See [Prefill groups](maintainer/engine-architecture.md#4-worker-resources-and-execution). | `on` |
| `--max-pending-requests N` | additional requests allowed to wait for admission, 1 to 1024 (the HTTP pool starts a worker for each admitted or waiting request) | `16` |
| `--pending-timeout-ms N` | maximum preparation-plus-admission wait | `30000` |
| `--keep-alive-timeout-sec N` | how long an HTTP connection stays open after its response finishes, for the client's next request on the same connection (valid range `1..3600`). The server advertises it as `Keep-Alive: timeout=N` and closes an idle connection 10 s later (after 5 s without a request where `--max-http-clients` connections are open and more wait). Client pools reuse connections between turns; when the server closes a connection first, a client can write its next request onto it (even one that checks a pooled socket before reusing it, if the close is in flight between the check and the write) and loses that request: Bun's `fetch` and the AI SDK do not retry a POST. The timeout close is graceful (a FIN first, then a short drain of anything the client sent), and a request that does arrive re-arms the window on both sides. Two kinds of client pool meet it: one that reads `Keep-Alive: timeout` retires the connection by the advertised deadline, before the server's close; one that ignores the header keeps its own idle timeout, which the window must exceed. Bun's `fetch` (opencode's client) is of the second kind, with a 5-minute idle timeout that fires 4-5 minutes after the last response, so the default outlasts it. Set the window above the longest idle timeout of the header-blind client pools you serve. Each open connection holds a request worker (an idle one wakes every 10 ms) for its whole idle window; the pool ceiling (`--max-http-clients`) bounds how many | `360` |
| `--max-http-clients N` | ceiling on simultaneous open HTTP connections. cpp-httplib runs each connection's keep-alive loop as a request-worker task, so an open connection — idle or not — holds a worker; the pool spawns on demand from the admission-sized base up to this ceiling, and connections beyond it queue (`--max-concurrency` plus `--decision-lanes` plus `--max-pending-requests` deep) before the accept loop refuses them. While some wait, a connection that has been idle for 5 s closes for one of them. Values below the admission requirement are raised to it at startup | `64` |
| `--prefill-chunk N` | text-prefill chunk; with INT8, NVFP4, FP8, K8V4 or K4V2 KV (unless an original INT8 or NVFP4 prompt kernel is selected) it is rounded down to whole prompt-attention waves, 896 tokens for the 24-head model on RTX 5090 (`4096` runs as `3584`). With offloaded experts it is fitted down to the widest chunk whose prefill workspace the expert cache can lend (Qwen3.5-122B-A10B: with every lane's context full, at startup, with a warning naming both chunks) | `16384` with offloaded experts: Qwen3.8-Flash-Next (its reproducible route measured identical across chunks, and wide chunks prefill long prompts faster), Qwen3.5-122B-A10B (narrow chunks are bound by the PCIe link) and the Qwen4-35B-A3B FP8 artifact; `4096` on Inkling 2 and on Qwen4-35B-A3B with its experts resident (as fast as 16,384, with a quarter of its workspace and a finer resume grid); Mistral 5 Nano the widest that fits, up to `16384` with INT8 KV and `4096` with the others; Muse Glimmer 1.5 (`1..2048`, any number) `2048` for a request alone and `1024` beside others, `256` with `--lossless`; `1024` on the other Qwen models |
| `--use-original-int8-prefill-kernel` | prefill INT8-KV prompt attention with the original kernel at the requested `--prefill-chunk`. Without it INT8 KV uses the fast kernel (FP16 per-tile PV accumulation; a chunk whose row blocks alone would leave SMs idle splits its keys across CTAs within `--prefill-split-workspace-mib`) and rounds `--prefill-chunk` down to whole prompt-attention waves (896 tokens for the 24-head model on RTX 5090: `4096` runs as `3584`); requires `--kv-dtype int8` (startup rejects it with any other KV format, and beside `--a16-activations`: its query has 8 bits) | off |
| `--use-original-nvfp4-prefill-kernel` | prefill NVFP4-KV prompt attention with the tiled kernel. Without it a chunk that sees more than 768 keys uses the fast kernel (the MX-FP8 tiled kernel with NVFP4 keys), which runs QK on block-scaled FP4 Tensor Cores directly over the stored K codes (Q as two NVFP4 terms), decodes each V tile once per CTA with FP16 per-tile PV accumulation, and splits the chunk's keys across CTAs when that is cheaper than leaving SMs idle (within `--prefill-split-workspace-mib`); shorter chunks keep the tiled kernel. Requires `--kv-dtype nvfp4` (startup rejects it with any other KV format) | off |
| `--prefill-split-workspace-mib N` | workspace in MiB, `0..16384`, that the FP32 partials of one prompt-attention launch may take when it splits its keys across SMs (the INT8 and NVFP4 fast prompt kernels, FP8 and K8V4 KV, and the K4V2 prompt kernel); a launch that would need more runs fewer splits. Less frees KV cache but slows prompt chunks of about 1-2K tokens over long context, such as follow-up turns. Per attention layer against unlimited, 1024-2048-token chunks take 17-25 % longer at `64` over 32K-128K cached keys, 2-5 % at `128`, and under 1 % from `192`; 3-4K-token chunks over 128K keys take up to 5 % longer below `384`. `0` turns splitting off (short chunks over long context up to 3× slower). With 4096-token chunks the startup workspace is about 515 MiB at the default, 380 MiB at `64` and 810 MiB unlimited (FP8 and K8V4 used no limit before). BF16 KV and the original INT8 and NVFP4 kernels ignore it | `256` |
| `--reproducible` | run the reproducible route. By default every fast path qualified for the loaded artifact's configuration (the kernels it runs and its KV format; artifacts with the same kernels share one) and measured faster there runs: faster kernels (such as 8-bit P×V in prompt attention) whose output is not bit-exact with the reproducible route but whose measured quality cost stays within Infernix's [numerical acceptance policy](maintainer/model-quality.md#6-numerical-acceptance-policy-and-fast-paths). Startup logs the paths selected (`fast paths \| ...`) and `server_start` records them. The reproducible route is deterministic and request-invariant: on a given engine build and GPU, the same request (input, sampling parameters and seed) with the same artifact and options always gets the same response, and concurrent requests, the prefix cache's contents and KV pressure do not change it (another engine version may give other bits; the lossless route's never change) (an unsupported artifact keeps this at a large decode cost, and startup warns `UNSUPPORTED ARTIFACT`), and neither does speculation: sampled tokens are drawn by Gumbel-max keyed by the seed, position and token (see [`--reproducible` in the CLI reference](cli.md) for what it gives up); the [fast-path registry](maintainer/model-quality.md#67-fast-path-registry) lists each path, the configurations it is qualified for, and its measured cost and speedup | fast paths on |
| `--lossless` | run the lossless route: every operation of the model's Hugging Face forward pass computed exactly and rounded once to the dtype it has there (weights decoded exactly, sums exact, logits correctly rounded to `--logits-dtype`, FP32 by default), so a request's output depends on the request and the artifact alone: not on the build, the prefill chunk, prefill or decode, other requests, the prefix cache or preemption. Text requests with `--kv-dtype bf16` (whose pages then hold V as BF16) and no speculation; no fast path runs, so it is slower than the reproducible route. Sampled tokens are drawn by Gumbel-max keyed by the seed, position and token ([definition](maintainer/lossless-route.md)). Qwen3.8-Flash-Next GGUF imports whose routed experts hold IQ2_XXS, IQ2_XS or Q5_0 records (GSQ-RCO IQ3_XXS, Unsloth's dynamic quants) are refused at load: the lossless expert pass has no arms for them yet | off |
| `--fast-path NAME` | Nano runs three prompt paths by default with INT8 KV and 16-bit activations. `mxfp4-bf16-prompt` uses tensor cores for the routed experts in prompts and scoring (calls of up to 1,535 tokens, and in calls of up to 14,336 the experts that at most 16 of the tokens read, keep the exact sums, which the CPU can share), `bf16-prompt-mma` for the projections the weight set keeps in BF16, and `q8-dual-int8` runs the wide Q8 projections on int8 tensor cores (not with `--weights exact`, which has none). They round differently from `--reproducible`, by the width of a prompt's calls and by where they begin, so a reply can depend on what the prefix cache holds. Decode and verification keep their usual kernels. With other KV formats they are opt-in, and `--no-fast-path` leaves one out. `block-copies` runs by default on Qwen4-35B-A3B's NVFP4 artifacts with every expert in VRAM and copies on: a reply that reprints a long text verifies up to 127 copied tokens in one prompt call, in decoding's 16-bit class. A draft is still kept only where it is the model's own token, but the call rounds otherwise than a decode round, so a reply can differ from the one without it (`--no-fast-path block-copies`; [copies](ngram.md#block-copies)). `prompt-headers` runs by default on Muse Glimmer 1.5's NVFP4 artifact and is opt-in on the 8-bit one: the prompt's last call also verifies the three tokens that open a reply's reasoning, so its first text comes one decode round sooner. Those tokens and the first visible one then have a prompt's precision, and a reply's text can differ from the one without it (`--no-fast-path prompt-headers`). `mxfp4-bf16-short-prompt` is opt-in on Nano: calls of 129 to 1,535 tokens also keep the exact sums only for experts that few of their tokens read, so a short turn's first token comes 12 to 18 % sooner, in BF16 rounding (the 16-bit class). `sampled-mtp-drafts` is opt-in for generation. It needs MTP without `--spec-min-p`. With positive temperature it samples up to four proposal rows, then verifies by rejection sampling. Seeded text can change. Unlimited top-k verifies against the full filtered vocabulary. Other models can also run this fast path (a name from the [registry](maintainer/model-quality.md#67-fast-path-registry)), qualified for the configuration or not; repeatable. For qualification and timing runs (with `--reproducible`, it times one path against the reproducible route, except `q8-dual-int8` and `q8-dual-int8-input`: their prompt projections are not on the reproducible route, which keeps their exact arithmetic, so with `--reproducible` they fail startup; time them with `--no-fast-path NAME` against the default route): a path that cannot apply to the loaded model fails startup (Inkling 2 takes `prompt-int8-scores` and `prompt-pv16`, [guide](inkling2-mini.md)) | none |
| `--no-fast-path NAME` | leave this fast path out of the default route's selection; repeatable. For leave-one-out timing runs (the default route against itself without one path): a path the configuration does not select, one also given to `--fast-path`, `--reproducible` and `--lossless` fail startup | none |
| `--expert-a4-activations` | [nvidia/Qwen3.8-Flash-Next-FP4-Local](qwen3_8-flash-next.md#nvidia-fp4-local-checkpoint) and [Qwen4-35B-A3B](qwen4-35b-a3b.md#routes-and-precision)'s NVFP4 artifacts (resident experts) run the routed experts with 4-bit NVFP4 activations (W4A4) at the checkpoint's calibrated static activation scales: on FP4-Local in every call instead of its default 16-bit activations, on Qwen4-35B-A3B in prompt calls only instead of the default three A4 terms (`expert-a4-residual-3`; decode and verification keep the 16-bit experts), where Dense8's wide dense projections and hyper-connection mixers of prompt calls take the 8-bit routes of `--a8-activations` too (the BF16 QSA parent through an 8-bit copy made at load; not under `--reproducible`). Mistral 5 Nano uses dynamic MXFP4 groups of 32 at both routed expert inputs for prompts and scoring when the artifact permits `AllowA4`. Its decode and verification retain 16-bit expert inputs. This can reduce quality. The server rejects a saved prefix from a different precision setting. On Nano it excludes `--reproducible`, `--lossless` and other activation overrides. | off |
| `--a16-activations` | 16-bit class arithmetic in every call ([classes of precision](maintainer/model-quality.md#60-classes-of-precision)): 16-bit activations where the checkpoint specifies fewer bits, and none of the default route's paths that compute in the 8-bit class (`--fast-path` with one of them is refused beside it). The KV cache keeps its `--kv-dtype`; over `int8` every model then takes its attention's queries and values in 16 bits, over `fp8`, `nvfp4`, `k8v4` and `k4v2` the Qwen3.5 family (27B, Qwen3.6-35B, the 122B) still rounds the query to 8 bits. Qwen3.8-Flash-Next artifacts whose routed experts are NVIDIA's W4A4 NVFP4 (Dense8, recipe A and the NVFP4-QAD artifacts, whose shared experts follow): run them with 16-bit activations, the weight-only banks' exact arithmetic, instead of the 4-bit activations the checkpoint specifies at NVIDIA's calibrated scales. NVIDIA's NVFP4 Qwen3.8-27B artifacts (and NVFP4-QAD's bit-exact conversion): every text projection 16-bit, its NVFP4 layers instead of 4-bit and its FP8 layers instead of 8-bit prompt activations (with its own fast paths, those measured faster under the flag: [model-quality](maintainer/model-quality.md#67-fast-path-registry)). Inkling 2: decode and verification run its routed experts on 16-bit activations under every option but `--lossless` (the exact NVFP4 weights in BF16 on tensor cores with FP32 sums, its MXFP8 layers W8A16: [guide](inkling2-mini.md#routes-and-precision)), so the option moves its prompt experts there too, from the checkpoint's four-over-six NVFP4 and MXFP8 activations: the NVFP4 layers on three 4-bit terms a value (`expert-a4-residual-3`, registered for the option since 2026-12-08; paired mean KLD against BF16 inputs −0.000139 [−0.000226, −0.000058]; `--reproducible` and `--no-fast-path expert-a4-residual-3` keep BF16 activations on tensor cores with FP32 accumulation), the MXFP8 layers W8A16 (E4M3 weights widened exactly to BF16); deterministic and request-invariant, so `--reproducible` accepts it. Measured (inkling2-mini, RTX 5090, INT8 KV, the forward test's prompt call, 2026-12-08): 4,096 tokens 215.8 ms against BF16 inputs' 275.8 and the default's 168.4 ([guide](inkling2-mini.md#routes-and-precision)); BF16 inputs in infernix_bench (2026-12-01): prefill at 8,192 tokens 13,971 tok/s against the default's 20,096, at 32,768 tokens 12,493 against 17,181. Changes the output, and the engine warns at launch: the default follows NVIDIA's specification and reads long prompts faster (Dense8, RTX 5090, 2026-10-31: 128K prompts 16.7 s against 12.2 s; decode rounds 2-6 % faster; [guide](qwen3_8-flash-next.md#a16-activations)). Qwen4-35B-A3B (since 2026-12-12): the 16-bit class. Its experts run 16-bit activations in decode and verification on every route; the option takes Dense8 off its default 8-bit prompt routes (`--a8-activations`', below) onto the 16-bit-class ones: the NVFP4 prompt experts on three A4 terms (`expert-a4-residual-3`, whose error measured the 16-bit prompt experts' in less time: KL 0.019360 against 0.019344 from the lossless route, prompts up to 7.4 % faster), `q8-dual-int8`'s two limbs and the mixers' 16-bit operands. That is the bit-exact artifact's default, and the FP8 artifact's block-FP8 experts already run 16-bit activations, so neither changes. `--no-fast-path expert-a4-residual-3` beside it puts the NVFP4 prompt experts on 16-bit activations (BF16 tensor cores with FP32 sums, as `--reproducible`'s); it refuses a `--fast-path expert-a4-residual` or `expert-a4-residual-3h2` request beside it ([guide](qwen4-35b-a3b.md#routes-and-precision)). Mistral 5 Nano already runs 16-bit activations. There the option leaves out the default prompt paths (`--fast-path`, above). Muse Glimmer 1.5's NVFP4 artifact: the MLP, which the release runs on 4-bit activations, and the attention projections take three 4-bit terms an input, as the output head does by default; in replies the MLP takes the BF16 values themselves (`reply-mlp-bf16`); prompts' attention over an INT8 history runs on 16-bit operands; `--reproducible` accepts it and then keeps 16-bit activations in the attention projections ([guide](muse-glimmer.md#more-precise-activations)); its 8-bit artifact runs 16-bit activations by itself and refuses the option. Qwen3.8-Flash-Next FP4-Local and the weight-only exports, whose experts run 16-bit activations by themselves, then read prompts on three 4-bit terms in place of the default's two (`expert-a4-residual-3`), as the NVFP4-QAD artifacts do; `--expert-a4-activations`, `--a8-activations` and `--lossless` refuse it | off |
| `--a8-activations` | Approximate: 8-bit activations instead of a projection's own arithmetic where that measured faster (a route stays only where it does), and on the NVFP4 Qwen3.8-27B artifacts at every NVFP4 and FP8 projection (below). Decode and verification calls: int8 codes with an FP32 scale per 32 values (as llama.cpp's Q8_1) in a GGUF import's dense projections (calls of up to 31 columns) and in routed experts (GGUF blocks, NVFP4 W4A16 banks; calls of up to 128 columns) with their CPU-served misses. Prefill calls: on the same codec, a GGUF import's dense projections (32 or more columns) and those routed experts (more than 128 columns, in place of `expert-a4-residual`'s A4 terms where that runs); a groupwise Q4 MLP gate/up with int8 activations per token (the groupwise 27B artifacts with Q4 gate/up; 256 or more columns); MXFP8 dense projections with two E4M3 terms per 32 values (NVIDIA FP4-Local). Every call, decode included: a dense artifact whose NVFP4 projections permit 4-bit activations and whose other 4- and 8-bit text projections are NVFP4 or row-scaled FP8 (the NVFP4 Qwen3.8-27B artifacts: NVIDIA's exports and NInfer's official NVFP4, Quasar and Uncensored, all in their form) takes 8-bit activations at every width of every such projection, for precision comparisons rather than speed (NVFP4: the codec above; FP8: one E4M3 term, the static scale where the artifact stores one); the head and the drafters keep their routes. Qwen4-35B-A3B (Dense8's default route since 2026-12-12, the owner's choice: prompts +23-28 %, KL from Qwen's FP8 model still below SGLang's, plain decode level and drafted prose 7.6 % slower before decode read the QSA parent's 8-bit copy (below); an opt-in on the other artifacts; `--a16-activations` and `--expert-a4-activations` keep Dense8 off it): the NVFP4 artifacts' routed experts' prefill calls on `expert-a4-residual`'s two A4 terms in place of the 16-bit class's three; the FP8 artifact's block-FP8 experts' prompt jobs of more than 8 columns on one MXFP8 term per activation (an E4M3 code under a power-of-two scale per 32 values, FP8 tensor cores) in place of `expert-fp8-pair`'s two, their narrower jobs and CPU-served misses exact; Dense8 also its wide Q8 dense projections of prefill calls (N 1,024 or more, K 512 or more: among them the shared expert's gate/up, then SwiGLU from BF16 gate and up) with one int8 code per value under a power-of-two scale per 32 values on int8 tensor cores, in place of q8-dual-int8's two, its BF16 QSA parent through an 8-bit copy made at load (about 205 MiB of VRAM), which decode and verification read too on 16-bit activations (since 2026-12-12: plain decode +4.2-4.4 %, one-lane DFlash2 decode -2.9 to +6.8 % by prompt, KL from Qwen's FP8 model level), and its Q8 hyper-connection mixers' prefill calls on one int8 code per 32 values on int8 tensor cores ([guide](qwen4-35b-a3b.md#routes-and-precision)). Every other call keeps its route: the Q8, FP8, NVFP4 and BF16 dense projections of other artifacts, resident experts, and block-FP8 experts (but the Qwen4-35B-A3B FP8 artifact's above); NVIDIA's W4A4 experts (Dense8, recipe A, and the NVFP4-QAD artifacts' routed and shared experts) take the 8-bit route in place of their 4-bit one, with a launch warning (on Dense8 it decodes 5-9 % faster but reads long prompts 28 % slower). On a GGUF import it also rewrites the BF16 hyper-connection matrices as 8-bit weights at load, lossy too ([guide](qwen3_8-flash-next.md#a8-activations)). Inkling 2: 8-bit activations in prompt calls at every width, as Basalt runs prompts (not only where faster): the attention input and output projections and the head on the `--q8-weights` matrices (the flag implies it) with the codec above on int8 tensor cores, and the NVFP4 layers' routed experts on sums of two 4-bit values instead of the checkpoint's 4-bit four-over-six activations (2026-12-01: against the BF16-activation experts 4,096 columns 265.2 -> 203.3 ms, 128 28.4 -> 24.3, equal KLD); the MXFP8 experts keep their W8A8, the message gates and the router 16-bit activations. Decode and verification keep 16-bit activations, as by default, on the `--q8-weights` matrices. Measured (inkling2-mini, RTX 5090, 2026-11-23, perplexity quick set, bf16 KV): PPL 4.0261 against the default's 4.0314, KL from the default 0.0084 (`--q8-weights` alone 0.0106); [design](maintainer/inkling2_mini-design.md). Muse Glimmer 1.5 with 8-bit weights: prompt calls' layer matrices take one 8-bit integer a value, under a power of two for every 128 values, instead of a 16-bit one; decoding, verification and the output head keep 16 bits ([guide](muse-glimmer.md#8-bit-weights)). With NVFP4 weights the option adds bits instead: the MLP, whose inputs take the release's 4 bits in prompts and by default two 4-bit terms, the 8-bit class, in replies, takes the two in prompts too; the attention projections and the head have as many or more by default ([guide](muse-glimmer.md#more-precise-activations)). Changes the output (a saved prefix-cache file from the other setting is not loaded); `--reproducible`, `--lossless` and artifacts with none of these routes refuse it (the Qwen3.6-35B-A3B and Qwen3.8-Flash-Next's official FP8 import among them) | off (on for Qwen4-35B-A3B Dense8) |
| `--q8-weights` | Approximate: 8-bit weights where they measured faster. Inkling 2's attention input and output projections and head become int8 with an FP16 scale per 32 values at load (the head in place of its lossless bf16_p12 packing), and their BF16 copies are freed; the activations stay 16-bit and every route stays request-invariant ([options](cli.md)). Changes the output; `--reproducible`, `--lossless` and other artifacts refuse it | off |
| `--weights SET` | The precision of the dense layers, converted while loading. Qwen4-35B-A3B accepts `exact` (as stored) and [`dense8`](qwen4-35b-a3b.md#dense8-at-load---weights-dense8) (convert large BF16 dense projections and the output head to Q8). [Unbound NVFP4](qwen4-35b-a3b.md#unbound-v20) defaults to Dense8 and Unbound FP8 to Exact. Mistral 5 Nano: `dense8` (the default; all the large matrices), `mixed8` (attention and feed-forward) or `exact` ([options](cli.md#mistral-5-nano-text-generation)); if you choose none there, `--a8-activations` uses `mixed8` and `--lossless` uses `exact`. `--lossless` takes `exact` only; other models refuse the option | `dense8` on Unbound NVFP4 and Mistral 5, as stored elsewhere |
| `--embedding-host` | Qwen3.5-family, Inkling 2 and Muse Glimmer 1.5 artifacts: keep the token embedding in pinned host memory and read its rows zero-copy, as artifacts with offloaded experts always do, so its VRAM (1.18 GiB on the 27B) goes to the KV and prefix caches. Same output; a prompt chunk reads its rows over PCIe. With `--vision-offload on` the encode window then borrows only the output head and whichever proposal head and MTP drafter the artifact has, so an image whose window needs more is refused (on the 27B the largest image `--vision-max-merged 12288` admits still fits) | off: in VRAM |
| `--log-stats-interval-ms N` | aggregate throughput report interval; `0` disables it | `5000` |
| `--log-stats-panel on\|off` | pin the session statistics panel beneath the console log on an interactive terminal | `on` |
| `--log-colours on\|off` | colour the console statistics lines; never applies to file logs | `off` |
| `--log-level trace\|debug\|info\|warning\|error\|critical\|off` | pretty stderr verbosity | `info` |
| `--log-file PATH` | duplicate the console log records to a plain timestamped file (appended, each record written through as it is logged, so a crash leaves every earlier record in it, including records a console that stopped taking output dropped) beside, never instead of, the console; the file carries no logger-added colour or cursor control, and records that colour their own message under `--log-colours` (the serve panels) keep those escapes; a file that cannot be opened leaves the console logging, with a warning. `PATH` may not be the model artifact or another output file (`--request-log-jsonl`, `--route-trace`, `--prefix-cache-file`) | none |
| `--gpu-step-trace` | diagnosis: when the GPU finishes nothing for a second, log which steps stand still ([GPU step trace](#gpu-step-trace)). It costs a little speed and some VRAM (over 1 GiB on Inkling 2 with several lanes) and does not change the model's arithmetic | off |
| `--device N` | CUDA device index | `0` |
| `--ram-free-mib N` | physical Host RAM in MiB that everything Infernix keeps in RAM (weights, offloaded experts, the n-gram table, the prefix cache's Host tier) leaves free for other programs; startup refuses a lock that would take it, and Qwen3.8-Flash-Next plans every allocation against it in its RAM ledger. Inkling 2: it sizes only the automatic Host tier, so a start without a prefix cache (`--no-prefix-reuse`, the CLI), or with `--host-context-mib N` and `--ram-resize off`, refuses it | `4096` |
| `--gpu-awake-seconds N` | after the last request, hold the GPU's clocks up for `N` seconds, `0..3600`. The driver lowers the clocks of an idle GPU after about 5 seconds, and the next request's first token then waits for them: on Muse Glimmer 1.5 a turn of 300 new tokens after 8 to 12 idle seconds began after 167 to 291 ms, and after 59 to 122 ms with the clocks held (RTX 5090, 2026-12-29). Useful where an agent's tools run for some seconds between its requests. One SM is kept busy half of the time, which took 79 W in place of an idle card's 5; it stops as soon as a request arrives. Changes no output | `0` (off) |
| `--keep-awake on\|off` | `on`: Windows does not go to sleep on its timer while a request runs or within ten minutes of the last one, since an agent's tools run between its requests (GPU and CPU load do not count for that timer). The screen may still turn off, and closing a laptop's lid or choosing Sleep still sleeps. `powercfg /requests` in an administrator's window lists it. No effect on Linux | `on` |
| `--ram-resize auto\|off` | `auto`: the RAM tiers follow the RAM other programs need, while requests run as well as between them. With R = `--ram-free-mib`, once less than max(R / 2, 2 GiB) of physical RAM is available they give memory back in whole 1 GiB steps until R (at least 1 GiB above that point) is available again: the prefix cache's Host tier first (its least valuable entries go; the rest, a running request's cached blocks included, are copied below the cut; down to one chunk), then the offloaded experts' RAM copies when the [SSD expert tier](qwen3_8-flash-next.md#ssd-expert-tier) serves them (the `exclusive` layout, or less RAM than every expert needs; the experts given back are read from the artifact meanwhile). Once more than R plus 1 GiB has stayed available for 10 s they take back what stays above that, up to their startup sizes (an automatic prefix cache Host tier also past its startup size, see `--host-context-mib`), one piece of 1 GiB or one pinned expert chunk at a time, the experts first: rounds refill their slots and records with the experts they read from the artifact (a record by a background copy of what a round read and no slot took), and what is still empty once the Engine is idle is read from the artifact then. Between the two thresholds (R = 4 GiB, the default: 2 to 5 GiB available) nothing changes, so ordinary swings of other programs do not cycle the tiers. The copies, page-locking and releases run on a thread of their own (a hybrid CPU's slow cores); a round waits only for the bookkeeping between rounds, the driver's own stall of 1-3 ms per 64 MiB chunk the Host tier locks or unlocks, and, for the experts, the round in flight before a release and about 0.1 s per GiB of expert chunk locked again (while requests run, one chunk at most every 2 s). Each release and each completed growth is logged. "Available" is the lesser of the physical RAM and the commit the OS can still hand out (Windows with a small page file runs out of commit first), read once a second and ten times a second while less than twice the release point is available; a growth the OS refuses (its page-lock or commit limit) is tried again after 20 s, then 40 s, doubling to about ten minutes. Under WSL2 these readings are the Linux VM's, not the Windows host's (startup warns). `off`: every tier keeps its startup size. Inkling 2: its prefix cache's Host tier (it has no expert RAM) | `auto` |
| `--expert-ram-mib N\|auto` | Offloaded experts (Qwen3.8-Flash-Next, Qwen3.5-122B-A10B, Qwen4-35B-A3B with its experts in RAM, Mistral 5 Nano): Host RAM in MiB for the routed experts; less than all of them need (~64.5 GiB on Flash-Next, 60.75 GiB on the 122B, 44.625 GiB on Nano) keeps that many in RAM and reads the rest from the artifact ([SSD expert tier](qwen3_8-flash-next.md#ssd-expert-tier)); more than is free is an error | `auto` (what the ledger leaves) |
| `--expert-ram-layout exclusive\|full` | Qwen3.8-Flash-Next, Qwen3.5-122B-A10B, Qwen4-35B-A3B and Mistral 5 Nano, when VRAM cannot hold every routed expert: `exclusive` keeps in RAM only the experts VRAM does not hold (plus copies of the ones a prefill borrows and the KV may take), `full` keeps a RAM copy of every expert whenever RAM allows. Same output bits either way. Flash-Next: `full` takes 4-6 GiB more RAM for the Dense8 and IQ3_S experts at 16K on an RTX 5090, at the same decode speed. 122B: `exclusive` holds 56.9 instead of 60.8 GiB of experts and decodes about 1 % slower after a 32K prompt (equal at short ones), prefill 0.4 % slower. Ignored with `--expert-ram-mib N` | `exclusive` (Flash-Next and Qwen4-35B-A3B; the 35B's FP8 artifact takes `full` where RAM holds every expert), `full` (122B, Nano) |
| `--expert-csf` | Qwen3.8-Flash-Next, the Qwen3.5-122B-A10B and Qwen4-35B-A3B, NVFP4 experts offloaded to RAM: their RAM copies (the pinned banks, or the SSD tier's slots) keep the block scales compressed (CSF: 4-bit offsets from per-row bases, ~5 % fewer bytes, about 3 GiB on Flash-Next), so each copy to VRAM and each CPU walk reads less. Same output bits. Measured on an RTX 5090 (2026-11-09): prompts 2-5 % faster on Dense8, FP4-Local and the 122B, decode 0.6-2 % slower (the CPU decodes the scales of the experts it computes) | off |
| `--ngram-volume FILE` | Qwen3.8-Flash-Next and Qwen4-35B-A3B: the PLE n-gram embedding volume, the artifact's own or any FP8, IQ4_NL, Q8_0, NVFP4, BF16 or BF16 P12 volume of the same table in place of its own ([formats](qwen3_8-flash-next.md#n-gram-table-formats)); without it the sibling `.ngram` must be the artifact's own table (its format and volume ID), else the start is refused naming this option | the artifact path + `.ngram` |
| `--ngram-residency auto\|ram\|volume` | Qwen3.8-Flash-Next and Qwen4-35B-A3B: where the PLE n-gram table lives. `ram` reads the whole table into Host RAM at startup, locked for the CPU but not page-locked for the GPU (27.1 GiB for a GGUF import's IQ4_NL table, 48.8 GiB for the FP8 table) and never reads the volume again; `volume` reads rows on demand through a 2^20-row cache; `auto` takes RAM only when the RAM ledger still keeps every expert in RAM beside it ([details](qwen3_8-flash-next.md#n-gram-table-in-ram)) | `auto` |
| `--expert-pin-mib N\|auto` | Offloaded experts (Qwen3.8-Flash-Next, Qwen3.5-122B-A10B, Qwen4-35B-A3B with its experts in RAM, Mistral 5 Nano): at most N MiB of the experts' RAM page-locked for the GPU; the rest stays in RAM unpinned and the CPU serves it ([Page-locking limit](qwen3_8-flash-next.md#page-locking-limit)) | `auto` (what Windows lets the GPU page-lock) |
| `--context-cost-presets FILE` | optional runtime context-cost preset registry for the Qwen3.5 models; the Qwen4 family (Qwen3.8-Flash-Next, Qwen4-35B-A3B), Inkling 2, Mistral 5 Nano and Muse Glimmer 1.5 refuse it (their prefix caches weigh a read against a re-prefill with a fixed fit of their own rates, which presets do not calibrate); refused with `--no-prefix-reuse`, which leaves nothing for them to price | generic + compiled defaults |
| `--max-request-mib N` | body-size limit before JSON parsing | `384` |
| `--remote-media on\|off` | whether a request may name a picture, video (with `--vision`) or PDF by a public `http(s)` URL, which this machine then fetches (up to 3 redirects, 60 s, 256 MiB); private, loopback and link-local addresses are never fetched. `off`: such a request is a 400 `invalid_media`; inline (`data:`) content is read either way | `on` |
| `--media-cache-mib N` | LRU-retained prepared media payloads; `0` disables retention | `1024` |
| `--media-live-mib N` | all live prepared media payloads | `2048` |
| `--media-preprocess-threads N` | bounded media preprocessing workers; `0` selects at most 16 from host concurrency | `0` |
| `--request-log-jsonl FILE` | append full-precision server/request records; `FILE` may not be the model artifact or the file of `--log-file`, `--route-trace` or `--prefix-cache-file` (the server refuses to start) | disabled |
| `--request-log-max-mib N` | rotate the request log once it reaches `N` MiB ([Structured request log](#structured-request-log)); requires `--request-log-jsonl` | one file without a size limit |
| `--request-log-keep N` | rotated request-log files kept (`0..1000`); requires `--request-log-max-mib` | `4` |
| `--response-store-max-records N` | maximum locally retained Responses objects | `1024` |
| `--response-store-max-mib N` | total local Response envelope/Item/context budget | `256` |
| `--route-trace PATH` | Offloaded experts (Qwen3.8-Flash-Next, Qwen3.5-122B-A10B, Qwen4-35B-A3B with its experts in RAM, Mistral 5 Nano) only: write the expert-routing trace `tools/expert_cache_replay/host_tier.py` replays — a header, one record per prefill, forced, decode and verify round, and one per CUDA-graph instantiation. Version 4 identifies Qwen4 graph variants and both verification commit forms. Older v3 graph sums can omit commits and merge variants. Device free-memory deltas include allocator effects; no decode-path work when unset. `PATH` may not be the model artifact or another output file (`--log-file`, `--request-log-jsonl`, `--prefix-cache-file`) | disabled |
| `--kv-dtype bf16\|bf16p\|int8\|fp8\|nvfp4\|k8v4\|k4v2\|fp8-blocked` | KV-cache storage (`fp8-blocked`: Mistral 5 Nano only); `k4v2` is the vector-quantized format, 4-bit K and 2-bit V ([CLI](cli.md#context-and-memory)); `bf16` stores K as BF16 and V as FP16 (exact for every BF16 value with 2^-17 <= \|v\| < 2^16), and with `--lossless` V as BF16; `bf16p` stores the same values as `bf16` losslessly in 12 bits a value plus an 8-byte side record per row, 23 % fewer bytes (the same memory holds 1.31 times the tokens, in the KV cache and the prefix cache), with the same output as `bf16`; a request whose K or V holds a row with more than 6 values outside its 14-binade exponent window fails with an error (none was seen in the 27B's or 35B-A3B's KV). Inkling 2: the format of its full visits' pools (`bf16`, `bf16p`, `int8`, `fp8`, `nvfp4`, `k8v4`, `k4v2`), its sliding windows following it (`bf16` and `bf16p` in their own format, every other format as `int8`) unless `--kv-window-dtype` names theirs ([options](cli.md)) | `bf16`; Muse Glimmer 1.5 `int8` (`bf16` with `--lossless`) |
| `--kv-window-dtype auto\|bf16\|bf16p\|int8` | Inkling 2 only (other artifacts refuse a value): the storage of its 40 sliding visits' windows (170 MiB a lane as `bf16`, 138 MiB as `bf16p` with the same values, 88 MiB as `int8`, which changes the output slightly); `auto` follows `--kv-dtype` (`bf16` under `bf16`, `bf16p` under `bf16p`, `int8` under every other format). `--lossless` takes `bf16` or `auto` only; `server_start.engine.kv_window_cache` records it ([options](cli.md)) | `auto` |
| `--logits-dtype fp32\|bf16` | the vocabulary head's logits, which the sampler, greedy selection, draft acceptance, constraints and scoring read, on every route: `fp32`, the head's sums without a final rounding, or `bf16`, each logit rounded once to BF16 as Hugging Face Transformers returns them (near-equal logits then become exact ties, which selection breaks by token id; Inkling 2: the head's sums rounded to BF16, then its FP32 softcap, as Transformers computes it; Muse Glimmer 1.5 likewise); for comparisons with engines and references that round them. With `--lossless` each exact sum is correctly rounded to the chosen dtype | `fp32` |
| `--spec auto\|off\|mtp\|dflash\|dflash2\|dspark\|dspine` | speculative backend. `dspine`: the drafter artifact that `--draft-model` names, verified as DFlash2's drafts: beside a Qwen3.5-family model a DSpine drafter, never chosen by `auto`, which takes no tree verification or `--lm-head-draft` ([DSpine](maintainer/dspine.md)); beside Qwen4-35B-A3B Tencent's DSpine2 drafter, which `auto` takes when `--draft-model` names it and which runs everything DFlash2 does (trees, `--lm-head-draft`, rounds of several requests; [DSpine2](maintainer/dspine2.md); it decoded 9 % faster than the bundled DFlash2 one request at a time in an agentic replay with long contexts, and 12-23 % slower on short prompts at one to four requests, 2026-12-20). Inkling 2 Mini: `dspark` drafts with the artifact's bundled DSpark drafter and `dflash2` with the DFlash2 companion `--draft-model` names (`--draft-tokens 1..7`, or `auto`: the calibrated count of 7 drafts a round verifies), requests decoding together drafting together (their drafts shared out by how likely each request's are to be accepted; [Inkling 2 Mini](inkling2-mini.md#dspark-drafting)); greedy and sampled output equal plain decoding's, token for token; `auto` (with `--draft-tokens auto`) drafts with the bundled DSpark drafter (measured faster than plain: on the sampled prose fixture 194.5 against 191.2 tok/s, infernix_bench, 2026-11-22, RTX 5090; and faster than the DFlash2 companion in the agentic replay, where that took 2.4 % more wall time over three seeds, 2026-11-27), with the DFlash2 companion when `--draft-model` names it (served against DSpark, output tok/s by wall: 15-27 % faster one request at a time on short prompts, 16-19 % at four and eight requests, 7 % slower on a 122K-token prefix; [Inkling 2 Mini](inkling2-mini.md#speed-and-memory-against-dspark)) or, for an artifact without DSpark, when it is the only one beside the artifact, plainly when there is neither ([options](cli.md)). `auto` (it implies `--draft-tokens auto`; a fixed length and `--spec-min-p` are refused) takes the drafter measured fastest overall among those the artifact can run ([recommended settings](cli.md#recommended-settings-per-model)): on Qwen3.8-Flash-Next DFlash2 when `--draft-model` gives its drafter or the drafter's companion artifact is the only one in the model's folder (with several there, MTP until `--draft-model` names one), else MTP; on Qwen4-35B-A3B, whose artifacts bundle both drafters, its DFlash2 drafter (with Qwen's new MTP heads, 2026-12-08: 1.5-2.3 times MTP's decode speed on the CLI's chat prompts; on reference text and code, with MTP drafting in rounds of several requests too (`mtp-rows`, since 2026-12-08), within 3 % of MTP at one lane greedy and 4-5 % faster sampled on the NVFP4 artifacts (3 % slower on FP8), 3-6 % faster sampled at two lanes, 2-6 % slower greedy at two to four lanes on the NVFP4 artifacts, within 2 % elsewhere; [measurements](maintainer/qwen4_35b_a3b-design.md#121-the-optimised-auto-configuration-r14-the-fastest-toks)); on a Qwen3.5-family artifact with offloaded experts (the 122B-A10B) MTP; on any other Qwen3.5-family artifact DFlash2 (the Qwen3.8-27Bs), then MTP (the Qwen3.6-35B-A3B and 27Bs), then DFlash, as bundled; plain decode without one and on `--lossless`. Startup reports the choice; `/metrics` and the request log name the chosen backend. Without `--spec` the server runs `auto` with `--draft-tokens auto`, so a fixed `--draft-tokens N` or `--spec-min-p` needs a named backend; `off` decodes plain | `auto` |
| `--draft-tokens N\|auto` | MTP `1..7` (Qwen3.5/3.6 `1..5`); DFlash/DFlash2/DSpine `1..15` (Qwen3.8-Flash-Next and Qwen4-35B-A3B DFlash2, the 35B's DSpine2 and Inkling 2's drafters `1..7`). `N` drafts and verifies N tokens every round (fewer only near the output limit). `auto` with DFlash or DFlash2: each round drafts the whole block and verifies the number its drafts' calibrated probabilities make fastest; on Qwen3.8-Flash-Next DFlash2 a block of 7 ([guide](qwen3_8-flash-next.md#run)); on Qwen3.5/3.6 the `adaptive-dflash` fast path where that is qualified (the NVFP4 Qwen3.8-27B, a block of 15 whose rounds of several requests verify 7; the Qwen3.6-35B-A3B, a block of 7; [DFlash](maintainer/dflash.md#automatic-verify-width-qwen38-27b--qwen36-35b-a3b)), elsewhere, and with `--reproducible`, the artifact's fastest fixed length every round (7 on the 27B, 3 on the 35B-A3B). On the 122B-A10B, whose verify columns each bring their own expert misses, DFlash2's `auto` decodes without its drafter (no draft length was faster than plain decode; the drafter is not loaded), and MTP's `auto` drafts two behind a confidence gate (14 % faster than plain decode at one request, about 6 % slower while two decode together). `auto` (MTP): each round drafts the length the request's learned acceptance makes fastest, `0..7` on Qwen3.8-Flash-Next (whose one-request rounds also apply the cumulative acceptance cut, [design §11.3](maintainer/qwen3_8-flash-next-design.md#113-draft-length)); on Qwen3.5/3.6 it is the `adaptive-mtp` fast path (`1..5`) where that is qualified (the NVFP4 Qwen3.8-27B and Qwen3.6-35B-A3B); elsewhere, and with `--reproducible`, every round drafts the artifact's fastest fixed length (5 on the NVFP4 27B, 3 otherwise; 2 behind the confidence gate on the 122B-A10B, as above), which startup reports | unset |
| `--lm-head-draft` | optimized proposal head. Inkling 2 Mini (with `--spec dspark`, `dflash2` or `auto`): DSpark or the DFlash2 companion drafts from a shortlist of the most frequent tokens, built at load from the artifact's stored ranking (`proposal/token_rank`; an artifact without one is refused). Drafts only: the output is unchanged | the head measured fastest for the artifact's drafter |
| `--no-lm-head-draft` | the full head (screened where it is: the Qwen3.8-27B under DFlash2) | as above |
| `--no-head-screens` | On Mistral 5 Nano, score all indexed Q4 rows for MTP. With screens enabled, Nano can rank candidates through the stored 2-bit screen. A confidence cut always scores the full proposal distribution. This switch also disables screens on the Qwen3.8-27B drafter's screened full head (FP8, NVFP4 and row-split Q8 heads under DFlash2 and DSpine), Muse Glimmer 1.5's under DFlash2, Qwen4's MTP proposal head and, for a DSpine2 drafter, its LM head. Inkling 2 then draws its DFlash2 drafts from the whole head. It also leaves out the 5-bit copy of the output head by which replies compute only the tokens that can be drawn, and keeps Mistral 5 Nano's head row by row, which then computes every token. The output is the same either way, only the speed changes. The launcher's Configure page: Head screens off | screens on |
| `--draft-model FILE` | Qwen3.8-Flash-Next and Inkling 2 Mini with `--spec dflash2` (or `auto`, which then takes it): the DFlash2 drafter's companion artifact (`tools.convert --components dflash2`, recipes `qwen3_8_flash_next_dflash2` and `inkling2_mini_dflash2_nvfp4_mlp`, which is published in the `drafter` folder of [wallawalla47/Inkling-2-Mini-Infernix](https://huggingface.co/wallawalla47/Inkling-2-Mini-Infernix/tree/main/drafter)); `auto` without it looks for the companion in the model's folder (on Inkling 2 Mini only for an artifact without its DSpark drafter). On Inkling 2 Mini the bundled DSpark drafter is then not loaded ([guide](inkling2-mini.md#dflash2-drafting)). Qwen3.5/3.6 artifacts bundle their drafters and refuse it for those. A Qwen4 artifact that bundles its DFlash2 drafter (Qwen4-35B-A3B's) runs it with `--spec dflash2` alone; `--draft-model` then names a companion in its place. With `--spec dspine` (required): the DSpine drafter artifact (Qwen3.5 family) or the DSpine2 drafter artifact (Qwen4-35B-A3B: [Qwen4-35B-A3B-DSpine2-NVFP4-Infernix](https://huggingface.co/wallawalla47/Qwen4-35B-A3B-DSpine2-NVFP4-Infernix), recipe `qwen4_35b_a3b_dspine2_nvfp4`), which `auto` takes too when this names it, for example WaveCut's `Qwen3.8-27B-DSpine-b16-ninfer-v3.ninfer` beside a Qwen3.8-27B | unset |
| `--spec-min-p P` | `--spec mtp`, and `--spec dflash2` on the Qwen4 models (Qwen3.8-Flash-Next, Qwen4-35B-A3B; other combinations refuse it at startup). On the Qwen4 models' MTP it applies to a fixed `--draft-tokens N` only (startup refuses it with `auto`): with `auto` its one-request argmax rounds verify the drafts before the first whose product of binned acceptance rates falls below an adaptive threshold (0.35 falling toward 0.25 as the request's drafts beat the table; on Dense8 with `--draft-tokens auto` 1.05x on conversational text and flat on structured output against the 0.5 cut, [design §11.3](maintainer/qwen3_8-flash-next-design.md#113-draft-length)), and its sampled-draft rows verify every draft. On Qwen3.5/3.6 it defaults to 0 (no measured default yet); with `--draft-tokens auto` a cut round verifies at the cut's width while the drafter keeps proposing the `adaptive-mtp` length, and with `--fast-path sampled-mtp-drafts` every draft is verified. A one-request round verifies its drafts up to the first whose drafter probability (Qwen3.5/3.6 MTP's draft head, DFlash2's candidate selector; for a sampled DFlash2 row the selector's pilot, the drawn token's probability in expectation over its draw along the chain of best candidates, so the cut never reads a draft's own draw) is below `P`, `0..1`; `0` verifies every draft. It changes how many drafts a round verifies, not the target's distribution (a cut on a sampled draft's own probability did, until 2026-12-13): with `--reproducible` greedy output still equals plain decoding, fast paths whose arithmetic depends on the round's width (on Qwen3.8-Flash-Next the default `q8-sliced-k`, `gdn-conv-fused` and `qsa-prepare-fused`, [registry](maintainer/model-quality.md#67-fast-path-registry)) can change near-tie greedy tokens with the verify width, and sampling keeps its distribution (only the realization of a seeded run may differ) | `0` |
| `--draft-tree-nodes auto\|LIST` | DFlash2, DFlash or MTP tree verification, each row's tree built on the device from the drafter's candidates (DFlash2's candidate lattice, DFlash's 16 most probable tokens per position, alternatives beside each MTP draft, which need `--fast-path sampled-mtp-drafts`); works with every `--kv-dtype`. `auto` (recommended) lets every all-neural round of up to four rows choose the chain or a tree of `draft tokens + 5` or `+ 9` columns from measured round time and acceptance at its batch size and context length; on an artifact whose GDN input projections cannot verify trees, and beside `--draft-tokens auto`'s `adaptive-dflash` widths, it keeps chain verification and logs a warning; the NVFP4 27B with DFlash2 and `--draft-tokens auto` verifies [free trees](maintainer/tree-verification.md#free-trees) without this option, and `0` keeps its chains. A LIST fixes the column count by batch size: entry *c* (anchor included, `draft tokens + 2..32`) applies to rounds of *c* rows, the last entry repeats for larger batches and `0` keeps chain verification; `--reproducible`, and a configuration without adaptive speculation (which verifies chains at a fixed width), refuse a LIST; Qwen3.8-Flash-Next and Qwen4-35B-A3B: DFlash2 only and the first entry only (a one-request round's tree; rounds of several requests verify chains; a first entry of `0`, `--reproducible`, `--lossless`, and `bf16p` KV are refused, and there `auto` verifies chains with a warning), each branch, at most 3 (`--draft-tree-paths`), verified as its own row within 16 columns with the routed experts in VRAM and within 8 with them offloaded (Flash-Next, the 35B FP8 artifact; a second branch then forms only beside a chain of at most 3 drafts, so a fixed `--draft-tokens` above 3 without `--spec-min-p` refuses an entry, and `auto` verifies chains there with a warning), the tree taken only when its measured speed and acceptance beat the chain's, so, as with `auto`, a seeded run may differ between runs; `auto` gives each tree as many columns as its branches hold there (15 for the 35B's 7-draft block in VRAM, as an entry of 16 does; 7 offloaded); measured no faster than chains on the 35B in VRAM ([DFlash2 trees](maintainer/tree-verification.md#qwen4-dflash2-trees)); Muse Glimmer 1.5: `N`, a multiple of 4 in `8..128`, is the most columns one request takes of a round, `auto` (the default) 128; with `--draft-tokens auto` or copies every round verifies a tree a request, of any number of requests, and `N` only bounds it; the output is plain decoding's ([its trees](maintainer/tree-verification.md#muse-glimmer-15-trees)); Inkling 2 Mini: DFlash2 (`--spec dflash2`) only, the first entry or `auto` (16 columns; DSpark, `--lossless`, `--dynamic-ablation`, `--max-concurrency 8`, `k4v2` and `bf16p` KV and `bf16p` windows refuse an entry, and there `auto` verifies chains with a warning), a one-request round verifying each branch, at most 3 and at most 9 − `--max-concurrency` (trees need `--max-concurrency 7` or less), on a lane of its own, the tree taken only when its measured speed and acceptance beat the chain's; its output is plain decoding's, token for token, with or without a tree; measured within about 1 % of chains ([Inkling 2 trees](maintainer/tree-verification.md#inkling-2-trees)); see [tree verification](maintainer/tree-verification.md) | off |
| `--draft-tree-paths N` | most root-to-leaf paths per tree row, `2..8` (Qwen3.8-Flash-Next, Qwen4-35B-A3B and Mistral 5 Nano at most 3; Inkling 2 at most 3 and 9 − `--max-concurrency`; Muse Glimmer 1.5 refuses it: its trees take as many as pay) | `8` |
| `--ngram-draft-tokens N\|auto` | verified n-gram copy proposals per round beside the `--spec` drafter (Qwen3.8-Flash-Next, Qwen4-35B-A3B and Inkling 2: also alone, `1..15`; [Inkling 2](inkling2-mini.md#n-gram-copies); Mistral 5 Nano: also alone, `1..15`, in rounds of one request; Muse Glimmer 1.5: `1..127`), `1..63`; `0` disables. `auto` takes the window measured for the configuration, and `--spec auto` takes it unless this option is given: up to 63 drafts on the NVFP4 27B beside DFlash2 (31 in rounds of several requests) and 127 on Muse Glimmer 1.5 (`--spec auto`: on one to four lanes), 15 on Qwen4-35B-A3B beside DFlash2 (experts in VRAM, or the FP8 artifact's in RAM), 7 on Mistral 5 Nano with one request, 15 on Inkling 2 (`--spec auto` copies beside a drafter it finds); elsewhere copies stay off; see [ngram copy proposals](ngram.md#automatic-window) | `auto` with `--spec auto`, else `0` |
| `--ngram-min-match N` | minimum matched tokens for an n-gram proposal, `4..64`, also for the window `auto` chooses | `12` |
| `--ngram-tree-nodes N` | with `--ngram-draft-tokens`: where a copy round's sources continue differently (several earlier occurrences of the text, such as two versions of a file), verify them as one tree of at most N tokens instead of one copy, so the round continues along whichever source the model follows; same output distribution. `4..32`, and with `--max-concurrency` above 1 at least a batched round's neural draft tokens + 2 (Qwen3.5/3.6 family); Qwen3.8-Flash-Next, Qwen4-35B-A3B and Mistral 5 Nano verify each path of the tree as its own row (at most 3; the two Qwen4 models refuse `k4v2` and `bf16p` KV); Inkling 2 each path on a lane of its own (at most 3 and 9 − `--max-concurrency`; refused as its DFlash2 trees are), its output plain decoding's ([Inkling 2 trees](maintainer/tree-verification.md#inkling-2-trees)); Muse Glimmer 1.5 refuses it: its rounds' trees hold the copies too ([its trees](maintainer/tree-verification.md#muse-glimmer-15-trees)); see [n-gram trees](ngram.md#n-gram-trees) | `0` |
| `--ngram-archive-mib N` | RAM archive that keeps n-gram sources across the requests of a conversation (Qwen3.5-family models and Muse Glimmer 1.5); requires copies: `--ngram-draft-tokens`, or `--spec auto` (the default) without it, which copies beside DFlash2 and on Muse Glimmer 1.5 (a start that ends with no copies refuses the archive); `0` keeps drafting request-local | `0` |
| `--ngram-session-mib N` | one conversation's share of the n-gram archive; without `--ngram-archive-mib` the Qwen models ignore it and Muse Glimmer 1.5 refuses the start | `128` |
| `--ngram-native-sessions` | also recognize Kilo, Codex and Claude session metadata as conversation identities; requires `--ngram-archive-mib` | off |
| `--default-max-tokens N` | output limit when omitted by a request; startup logs an `output limit` note when `--max-context` is at least four times it | `8192` |
| `--default-thinking-budget N` | positive thinking cap inherited by thinking-enabled requests, lowered by the answer room where it would leave the answer less. Inkling 2: every request, `--no-thinking` included (its lowest effort still thinks) | unset |
| `--max-thinking-budget N` | positive ceiling over every thinking request's budget: a client's own above N (Claude Code sends 31,999), the default above N, and a request with none all think at most N tokens; a lower budget of the request's own, and the answer room, still apply | unset |
| `--no-thinking-answer-room` | thinking may use all of the output limit (by default, from an output limit of 1,024, it closes early enough to leave a quarter for the answer: with no budget, under `--default-thinking-budget`, or with a request budget at or above the limit or too close below it to close the thinking; the limit is `max_tokens` or the context the prompt leaves, whichever is less). On Inkling 2 the answer room applies to every request, `--no-thinking` included | answer room on |
| `--thinking-budget-message S` | text committed when a thinking budget ends thinking, replacing Qwen's early-close guidance; `S` is closed as the chat template closes thinking (a close it already ends with gives way to the template's), and `S` may contain `</think>` only as that final close and no `<tool_call>` token. Inkling 2: `S`, then the `<|end_message|>` that alone closes its block without one | Qwen guidance |
| `--reasoning-loop MODE` | `off`, `stop` or `conclude`: reasoning-loop guard for thinking requests without a token constraint (details under [OpenAI Chat Completions](#openai-chat-completions)) | `off` |
| `--tool-loop-guard on\|off` | when a conversation ends in the same tool call and result (or a cycle of up to 4 steps) 3, 6 or 12 times in a row, then every 24 more, that turn gets a note on the latest tool result, thinking on (unless the request chose) and a presence penalty of at least 1.5 (details under [OpenAI Chat Completions](#openai-chat-completions)) | `off` |
| `--end-in-thinking MODE` | `refuse` or `allow`: whether a reply may end, or with tools open a call, while its thinking is open (`refuse`: the end-of-turn tokens, and `<tool_call>` when tools are declared, get no probability until the thinking closes; details under [OpenAI Chat Completions](#openai-chat-completions)). On Inkling 2 it applies to every request, `--no-thinking` included (its lowest effort still thinks) | `refuse` |
| `--vision` | enable media input and load Vision GPU allocations. Inkling 2: images (no video) from an artifact converted with `--components text,dspark,vision`; its tower stays resident (0.63 GB of weights and 1.31 GiB of buffers at the default `--vision-max-merged`; [options](cli.md)) | off |
| `--vision-offload auto\|on\|off` | keep the vision tower in pinned system RAM and borrow Device memory only while encoding; `on` requires `--vision`. `auto` is on for artifacts with offloaded experts, Qwen3.8-Flash-Next and Qwen3.5-122B-A10B (the expert cache lends the encode memory), and for Muse Glimmer 1.5 with 8-bit weights, and off for the other Qwen3.5 artifacts; for Inkling 2 `auto` is off and `on` streams its tower from pinned RAM through ~0.1 GiB of Device slots per image, and Muse Glimmer 1.5 does the same with ~0.2 GiB ([CLI](cli.md)) | `auto` |
| `--vision-max-merged N` | merged vision tokens per image or video, `64..32768`. Qwen models: the limit holds after the resize's rounding to whole cells, and a video of more two-frame groups than `N` is refused with the tokens it needs. Inkling 2: one token per 40-pixel cell, a larger image downscaled to whole cells that fit. Muse Glimmer 1.5 fixes 4096 and refuses the option | `32768` |
| `--no-cuda-graph` | disable CUDA Graph decode (Qwen3.5-family and Inkling 2 artifacts; Qwen3.8-Flash-Next refuses it except under `--lossless`, whose rounds already run without graphs) | graphs on |
| `--no-prefix-reuse` | disable the prefix cache: every request prefills from the root, and a paused request recovers by replay; rejected with `--host-context-mib` and the cache options below | prefix reuse on |
| `--host-context-mib N\|auto` | pinned Host budget in decimal MiB that resolve to whole bytes: the slab pool the prefix cache's KV blocks and state snapshots share ([spec](maintainer/hybrid-prefix-cache-spec.md)), split at run time by eviction value. `0` keeps the cache on the Device only, on the Qwen3.5 family; every other model keeps its state snapshots in this pool and refuses `0` (`--no-prefix-reuse` turns the cache off). A nonzero budget below one snapshot is rejected. `auto` gives it all the RAM the model's own plan leaves beyond `--ram-free-mib`, the only headroom: the plan places the weights, the offloaded experts (Qwen3.8-Flash-Next, Qwen3.5-122B-A10B) and the n-gram table first and counts the Program's later pins, the frontend's caches at their caps and the process's growth; the tier stays within what Windows still lets the process page-lock, in 256 MiB steps and at least 1 GiB. The size therefore depends on the RAM free at startup. Once the Engine is ready, an automatic tier also gives back, in 64 MiB chunks, what keeps less than `--ram-free-mib` available (the plan cannot count every buffer the running process holds), and `--ram-resize auto` gives part of it back while other programs need the RAM and, once RAM other programs held at startup stays free, grows it past its startup size (the experts first): up to what the plan would have given it with that RAM free, still within what Windows lets the process page-lock, so a tier sized beside a program that later closes does not stay small. The startup line `prefix cache | on | ... in RAM` (`..., up to ... as RAM frees` when it may grow) shows the result, and Qwen3.8-Flash-Next's `RAM plan:` line the RAM left free. A number is set aside before the experts instead. | `auto` |
| `--device-snapshot-slots N` | Device state snapshot slots (`1..64`); not available for Qwen3.8-Flash-Next and Qwen4-35B-A3B, whose snapshots live in the Host tier, nor for Inkling 2, Mistral 5 Nano and Muse Glimmer 1.5 | `1` with a Host tier (snapshots restore from it, and each further slot is VRAM the KV cache would hold: 115-187 MiB on the 27B); `max-concurrency + 2` without a Host tier |
| `--cache-taps-per-request N` | new prefill state snapshots per request (`0..64`); on Mistral 5 Nano and Muse Glimmer 1.5 a larger number also covers the earlier parts of a long document ([below](#mistral-5-nano-and-muse-glimmer-15)) | `8`; `2` without a Host tier |
| `--cache-tap-ladder N` | history-snapshot ladder base G; flexible taps at `prompt − G·2^k` | `max(4096, 2 * prefill-chunk)`; Qwen3.8-Flash-Next counts the chunk as at most `4096`; Mistral 5 Nano and Muse Glimmer 1.5 `4096` |
| `--cache-tap-min-gap N` | minimum tokens between ladder snapshots | `max(1024, prefill-chunk)`; Qwen3.8-Flash-Next counts the chunk as at most `4096`; Mistral 5 Nano and Muse Glimmer 1.5 `1024` |
| `--no-queue-holds` | turn off queue holds. With them, the snapshot each waiting request would resume from and its blocks are evicted after every other cache entry, the request furthest back in the queue first, and new snapshots or Host block writes that would need a held snapshot's slabs are skipped instead; without them eviction is plain LRU (Device) and GDSF (Host), so under a working set larger than the cache a queued request can lose its prefix while it waits ([spec §9.6](maintainer/hybrid-prefix-cache-spec.md#96-queue-holds)) On Inkling 2 the holds cover queued and paused requests alike. | holds on |
| `--cache-tool-hold-secs N` | after a reply that ends in a tool call, hold the snapshots its next turn resumes from (and their blocks) like a queued request's, after every queued one, for `N` seconds (`0..3600`), since an agent client usually sends the next turn once its tool has run; `0` turns the holds off. A hold ends when the conversation's next request resumes ([spec §9.7](maintainer/hybrid-prefix-cache-spec.md#97-tool-call-holds)) | `30` |
| `--cache-next-turn-ms N` | after a reply that ended on its own, once the server has had nothing to run for `N` ms (`0..3600000`), prefill the conversation's history as its next request will render it ([next-turn prefill](#next-turn-prefill), [spec §7.9](maintainer/hybrid-prefix-cache-spec.md#79-next-turn-prefill)); it yields to any request at its next unit and never changes output; `0` turns it off. Qwen3.8-Flash-Next and Qwen4-35B-A3B: off by default, refused with `--reproducible` and `--lossless`. Mistral 5 Nano and Muse Glimmer 1.5: off by default | `150` (Inkling 2 `0` with `--lossless`; Flash-Next, Qwen4-35B-A3B, Mistral 5 Nano and Muse Glimmer 1.5 `0`) |
| `--cache-host-state fp32\|fp24\|bf16` | Qwen3.5: Host-tier form of snapshot recurrent (Gated DeltaNet) state; the attention KV cache keeps `--kv-dtype` and the Device copies stay exact. `fp24` and `bf16` round it to 15 or 7 mantissa bits, shrinking each 27B snapshot by 36 or 72 MiB (about 19 % and 39 % of a DFlash2 image), so the same Host tier keeps more snapshots and restores move fewer bytes; a snapshot restored from the Host then resumes from the rounded state, so output is no longer bit-identical to `fp32`. A cache file written with another form is not loaded; `fp24` and `bf16` are refused with `--reproducible` (whether a turn resumes from the Host depends on eviction) and for Qwen3.8-Flash-Next ([spec §5.6](maintainer/hybrid-prefix-cache-spec.md#56-host-state-precision)). Under the `fp16-gdn-state` fast-path candidate the pool itself stores the state as FP16, and the Host keeps those bytes exactly whatever this option says | `fp32`: exact |
| `--prefix-cache-file PATH` | at startup, restore the Host tier from `PATH` if the file exists; when the server stops ([Stop the server](#stop-the-server)), save it there once running and queued requests are cancelled (every Host-backed snapshot, including those a later turn superseded, which a retried or re-sent prompt resumes from, and the block path each resumes through). A save cut short is abandoned and the previous file kept: one more Ctrl+C during the stop also deletes the unfinished file beside it (`PATH.<pid>-<n>.tmp`, a name the save creates, so a file of another name, `PATH.tmp` included, is never touched), while Windows ending a closed console's process about 5 s after the close leaves it until the next save, so stop large caches with Ctrl+C, and a container with a stop timeout that is long enough (`docker run --stop-timeout 180`; Docker's own is 10 s). `PATH` may be relative (resolved against the launch directory) or absolute, e.g. `--prefix-cache-file "e:\NInfer-Deploy-V3\file.cache"`. Its directory must exist, it may not be the model artifact or another output file (`--log-file`, `--request-log-jsonl`, `--route-trace`), and the flag needs a Host tier (not `--host-context-mib 0`). A file written for another artifact, ablation settings, KV format, speculative backend, RoPE scaling, prefill chunk, fast-path, lossless, 8-bit activation or `--expert-tail-skip` setting, `infernix-serve` binary or GPU model is ignored and replaced at shutdown. The startup log shows the read's progress and reports what was restored; with a `--host-context-mib` smaller than the file needs, the most valuable snapshots and only the blocks they resume through are restored, and the log warns with the size the file needs; when no snapshot fits, it warns that nothing was restored and that the save at shutdown replaces the file; a restore that brings back every saved snapshot and block is reported as restored whatever the Host size (entries kept on SSD need no Host slab), and a file with damaged Host slabs is restored without the damaged entries and warns `prefix cache data dropped` with the reason. Saving writes up to `--host-context-mib` of data. With `--ssd-context-gib`, the SSD tier is kept too: its file in `--ssd-context-dir` is named after `PATH` and stays when the server exits, the save names the snapshots and blocks it holds (with a hash of each slab, written beside the file's tables, so saving them writes no slab bytes), and the next start with the same `PATH`, SSD size and directory takes them back without reading them (the log reports `prefix cache SSD tier kept`); each is read only when a request resumes from it, and a slab whose bytes no longer match the saved hash (written over after the save, for example by a run that crashed) is dropped instead of used. The file, and the SSD tier kept beside it, hold the text of past prompts and replies of every client, and deleting a chat does not remove them; deleting the file while no server uses it is safe. | off: nothing is saved or restored |
| `--ssd-context-gib N` | an SSD tier of `N` GiB below the Host tier, for every model (its index takes RAM: an estimated 0.5 to 0.8 GB a TiB) ([spec §5.7](maintainer/hybrid-prefix-cache-spec.md#57-ssd-tier-opt-in)). When the Host tier fills, the snapshots it would give up next and their blocks are written to a scratch file in `--ssd-context-dir` (each block once while the SSD keeps it; superseded snapshots and blocks no snapshot needs are never written), and a request that resumes from them reads them back into the Host tier first (it waits in the queue meanwhile) instead of recomputing them. Snapshot images are stored losslessly compressed where that saves space (about 12 % of a Qwen3.8-Flash-Next image), and Qwen3.8-Flash-Next's copies leave out the DFlash2 drafter's context (about a quarter of an image; a restored request's drafter starts it afresh, which can cost speculative acceptance but never changes what the model computes). The file's space is reserved at startup and the file is removed when the server exits, unless `--prefix-cache-file` is set, which keeps it for the next start (a later start with a smaller `N` gives up the kept SSD-only snapshots and blocks that no longer fit, and if that start then fails, the kept file no longer holds them either: the Host tier's saved snapshots are not affected); it is read and written without the OS file cache, so it takes no RAM. Size it for the conversations you want to keep (a 160K-token Qwen3.8-Flash-Next conversation is about 2.4 GB with INT8 KV). WARNING: it writes to the drive whenever the Host tier fills, which wears an SSD, up to `--ssd-context-gib-per-hour`; the `throughput` log record (`context_cache.hybrid.ssd`) and `/metrics` (`ssd_context_write_bytes_total`) report what it wrote. Needs a Host tier and `--ssd-context-dir`. | off |
| `--ssd-context-dir DIR` | the existing directory for the SSD tier's file: a fast local SSD (a regular NVMe drive reads it back at several GB/s). Required with `--ssd-context-gib` | none |
| `--ssd-context-gib-per-hour N\|unlimited` | the SSD tier's write budget: `N` GiB written an hour on average, the one setting that trades cache hits for SSD wear. It is a bucket of an hour's bytes that refills continuously at `N` GiB an hour, so from a full bucket up to `2N` GiB can be written within one hour, and a snapshot larger than `N` GiB is written only from a full bucket, which it empties; over a longer span the writes stay within `N` GiB an hour plus one bucket, apart from the excess of those oversized snapshots (each written whole). Its level is kept in `--ssd-context-dir` (saved every minute and at exit, so a crash can forget up to a minute's writes), so restarting the server or switching models does not refill it. One running server's budget owns that directory: a second server with a write budget on the same `--ssd-context-dir` fails to start, naming it, until the first exits (give each server its own directory). When the Host tier gives up more than the budget can write, only the snapshots most likely to save the most prefill are written (by the cache's value of each snapshot and how often snapshots of its kind were read back so far), at a pace the budget sustains; under lighter use everything is written. On the Qwen3.8-Flash-Next agentic replay, whose candidates add up to about 28 GB in 13 minutes, 8 GiB an hour kept 90.4-90.5 % of prompt tokens served from cache against 90.4-90.8 % with no budget, writing about a third as much (10 GB against 26-29 GB). `unlimited` writes everything the Host tier gives up. The `throughput` record reports the budget, its level and the snapshots it passed over. Needs `--ssd-context-gib` | `8` |
| `--prefix-cache-save-mins N` | with `--prefix-cache-file`: also save the Host tier there every `N` minutes while serving, counted from the end of the previous save, and only when it changed since the last save or load (a Host write, or with a kept SSD tier a write-back that landed since the file was last written; a failed request's entry a live lane still pins defers the save to the next interval); `N` is 1 to 525,600 (a year). The save runs at the first point between execution units once due, also while requests run: they wait while it is written (the log reports the size, the save time and how long requests waited). It writes a new file beside it (`PATH.<pid>-<n>.tmp`), flushes it to the drive and only then replaces `PATH`, so a crash or power loss leaves the previous file or the new one, never a torn one; stopping the server during a periodic save abandons it before the shutdown save, up to the moment the new file replaces `PATH` (that replacement is the commit point; a stop during the flush keeps the previous file). Each save rewrites the whole file (up to `--host-context-mib`, several GB), so a short interval writes a lot to the drive and wears an SSD faster: at 7.5 GB every 5 minutes that is up to ~2 TB a day, every 30 minutes ~360 GB. | off: saved only when the server stops |
| `--no-thinking` | disable thinking by default (Mistral 5 Nano refuses it) | thinking on |
| `--reasoning-effort E` | the effort of requests that think and name none: `minimal`, `low`, `medium`, `high`, `xhigh` or `max`, mapped to the model's as a request's own is; `none` is `--no-thinking`, which cannot stand beside another effort. The `server_start` record names it as `default_reasoning_effort` | the model's own (Mistral 5 Nano: high) |
| `--preserve-thinking` | preserve closed-turn assistant reasoning by default (Qwen templates; Inkling 2 and Muse Glimmer 1.5 refuse it) | off |
| `--tolerant-tool-calls on\|off` | `on`: recover complete tool calls cut by a malformed wrapper, a trailing suffix or the output budget instead of demoting them to text, and (with `--end-in-thinking allow`) complete calls stranded in thinking the model never closed. Mistral 5 Nano recovers its own format's slips ([design](maintainer/mistral5_nano-design.md)), Muse Glimmer 1.5 its own ([below](#tool-calls-of-muse-glimmer-15)); Inkling 2 refuses `on` | off; on for Qwen4-35B-A3B |
| `--tool-parameter-names open\|declared` | On the constrained route, `declared` restricts non-strict calls to declared names when present, each once in any order. Nano checks top-level JSON keys. Qwen also preserves quoted parameter markers the call cannot take. Inkling 2 and Muse Glimmer 1.5 refuse `declared`. | `open` |
| `--restore-reasoning` | give a Chat Completions assistant message sent back without reasoning the reasoning this server generated for it: a tool-call message by its call ids, an answer by its text and the conversation before it. Changes the prompt the model sees from the history the client sent (see Chat Completions) | off |
| `--cors` | permissive browser CORS headers | off |
| `--usage-chunk-choice` | give the streamed usage chunk a zero-delta choice, for strict client parsers that reject the OpenAI-conformant empty `choices` array | off |
| `--claude-code-usage-compat` | Anthropic streaming only: report a provisional `0` as `message_start`'s `input_tokens` (its cache-read split stays exact, terminal usage unchanged), so a Claude Code version that keeps the start value when the terminal `message_delta` corrects it to `0` cannot count the prompt twice (see [Anthropic Messages](#anthropic-messages)) | off |
| `--temperature F` | process-level temperature override | unset |
| `--top-p F` | process-level top-p override | unset |
| `--top-k N` | process-level top-k override (`0..20`; `0..64` on Muse). Zero uses the full vocabulary on Nano and Muse, and on Inkling 2 with top-p 1 and min-p 0. Elsewhere it samples with 20 | unset |
| `--min-p F` | process-level min-p override | unset |
| `--presence-penalty F` | process-level presence-penalty override | unset |
| `--frequency-penalty F` | process-level frequency-penalty override | unset |
| `--seed N` | fixed seed when a request omits one | fresh random seed per request |
| `--greedy` | force exact argmax for all requests | off |

Context-cost coefficients resolve once at startup from generic defaults, matching compiled values,
and optional transfer or prefill entries from `--context-cost-presets FILE`. Prefill entries match
the hardware and a signature derived from the actual Text/Vision configuration, bindings and Uses.
A new representation without a matching measurement uses generic prefill coefficients. A malformed
file aborts startup; the operational context-cost record and JSONL `server_start` identify the
selected source.

Engine selects sampling defaults from the loaded architecture and the request's resolved thinking mode.
Qwen3.6-27B and Qwen3.8-27B use `1.0/0.95/20/0/0` for
temperature/top-p/top-k/min-p/presence penalty in thinking mode and `0.7/0.80/20/0/1.5` in
non-thinking mode; Qwen3.8-Flash-Next uses the same values. Qwen3.6-35B-A3B differs only in its
thinking presence penalty, which is `1.5`. Frequency penalty is `0` for all registered presets.
An artifact that carries its checkpoint's recommended presets (the text resource `sampling.json`,
[weight conversion](weight-conversion.md#resources-files-and-inspection)) uses them instead:
Ornith-1.5-122B-NVFP4 uses its model card's general set, `1.0/0.95/20/0/1.5`, in both modes, and
Ornith-1.5-122B-UNCENSORED-NVFP4 its card's `0.6/0.95/20/0/0`.
Process flags override registered values, request fields override process flags, and `--greedy`
finally forces temperature `0`. A request with an output constraint (JSON mode, JSON Schema, GBNF,
regex or choice) does not take the registered presence and frequency penalties: the constrained
format repeats its quotes, separators and keys by construction, and a penalty on them made sampled
answers pick legal neighbouring tokens that change the content (a JSON string opened by `",`, so
the value starts with a comma). A penalty from a process flag or the request still applies.

For `C=--max-concurrency`, total Device StateImage capacity is `C+H`, where `H` is
`--device-snapshot-slots` (0 with `--no-prefix-reuse`). The Host budget is startup-fixed context
storage, not a limit on total process RAM. `--no-prefix-reuse` disables cross-request history reads
and writes; pause/replay recovery remains available.

Run `./build/apps/infernix-serve --help` for the exact option contract.

Serve writes human-readable operational records to stderr using
`YYYY-MM-DD HH:MM:SS.mmm  LEVEL  message`. Normal output covers material startup milestones,
readiness, request lifecycle, fixed-interval throughput, and shutdown; `--log-level debug` exposes
internal startup and resource-planning detail. At startup that means the weights' load (and a
`--draft-model` drafter's, as `drafter weights ready`), where the model sits in RAM and VRAM, the
expert cache's warm start, whether fast paths run (`fast paths | on (N) | ...`), any temporary
`INFERNIX_TMP_*` switch that is set, the context capacity, output limit and prefix cache, the drafter
`--spec auto` chose, an I/O priority raised to normal (on Windows a process started by a low-priority
parent, such as a Task Scheduler task, inherits a low I/O priority that throttles its reads; the engine
raises it, or warns when Windows refuses), and
warnings; the measured PCIe link and CPU expert rates (each startup reading), staging, CUDA graph capture, the fast
paths' names, every temporary switch's value, the RAM and VRAM ledgers and the KV pool's growth
are `debug`. Engine runtime diagnostics are ordinary records
prefixed `engine |`: a Device KV lease extended by releasing retained cache is `debug`; a lease
that cannot grow, recovery from out of memory or a failed request, and a failed prefix-cache save
are warnings or errors; the prefix-cache save at shutdown is `info`. FFmpeg's media-decoding
messages are records prefixed `media |`, so they never write inside the statistics panel: FFmpeg
errors are warnings, and its warnings and notices, such as swscaler's `deprecated pixel format`
notice for each full-range (JPEG-coded) video, are `debug`. A terminal may use one
transient line during startup, but Serve throughput is always a persistent record. Redirected
stderr contains no terminal control sequences.

A `req#N done` record names the drafter's accepted and drafted tokens, and adds `N of M steps without drafts` where a quarter of
the reply or more ran without any: beside another request, under a penalty the model does not draft with, near the end of its
context or because the drafter's own measurement found plain decoding faster.

Three records help with the prefix cache under pressure. A `throughput` record whose interval paused
or resumed requests adds `pauses N, resumes S from snapshot, R by replay (T tok replayed, P of
prefill)`: P is Replay's share of the interval's prefill work, the prompt tokens computed plus those
replayed. A `req#N done` record of a request that computed at least 4,096 prompt tokens, compared
with the last 16 requests' contexts (with or without the request log), adds `miss diverged at K,
C tok computed, L lost reuse` when the history departs from the closest context at token K and
they share at least half the prompt (the client changed it, for example by stripping its
reasoning), or `miss evicted, shared K, C tok computed, L lost reuse` when the history matched but
at least 4,096 of the shared tokens were recomputed (the cache had lost them). C counts the prompt
tokens the request computed; L those of the shared prefix the cache could have supplied and did
not, so a divergence whose shared prefix was reused shows L = 0. The request JSONL's `prefix_miss`
has the detail, the divergence windows included. At `debug`, `engine | admission req N fresh|resume, prompt P: sources
...; outcome` traces each admission: the sources the cache offered (reused tokens and kind, the one
tried marked `*`, and the prompt's cached blocks) and what became of it (`bound`, `waits for a lane`,
the shortage and whether the cache, a pause or the residents' release covers it, or `next source`). A
request waiting across admission passes logs each distinct outcome once.

One writer thread does every console write (records, the transient line and the statistics
panel), and a thread that logs only queues its record, so a stderr that stops taking output, such
as a text selection in a legacy console window (QuickEdit pauses the console's output until the
selection ends) or a `2>&1 |` consumer that stops reading, holds up no request. The queue holds
about 1 MiB of records; past that the console drops `trace` and `debug` records first, then
`info`, keeping warnings and errors longest, and once stderr takes output again one warning says
`console | N lines not shown: stderr was not taking output`. `--log-file` still receives every
record, written on the logging thread before the console's copy. An error record waits up to half a
second for its console write, so the record before an abort (a failed `CUDA_CHECK`) reaches a
working console; while the console is known stalled, errors do not wait. At exit the console gets
up to 2 s to write what is queued.

On an interactive terminal that accepts VT cursor control, and at `info` verbosity or more, Serve
pins a session statistics panel beneath the scrolling records (`--log-stats-panel off` removes it).
Records scroll above it and remain in the scrollback; the panel is redrawn after each record and
left on screen as ordinary output at exit. It has one row over every completed request and, once
more than ten have completed, one over the last ten:

| Column | Aggregate |
|---|---|
| TTFT | mean time to first token |
| cached | prefix-cache hit tokens / prompt tokens |
| experts | Offloaded experts (Qwen3.8-Flash-Next, Qwen3.5-122B-A10B): routed experts the VRAM expert cache served / routed-expert lookups (the rest ran from RAM on the CPU or GPU, or from the SSD tier), shown once a request reported them |
| prefill | computed (non-cached) prompt tokens / prefill seconds, in tok/s |
| decode | aggregate decode throughput in tok/s: output tokens after the first / decode seconds, where each batched decode round's time is split across the requests in it, so concurrent requests add up rather than each showing its per-stream rate |
| batch | mean decode batch size, each decode round weighted by its duration; decode / batch is the per-stream rate. The throughput record's `batch` counts rounds equally over its interval instead |
| `<DRAFTER>`, acc/rnd | model-drafter (MTP or DFlash) accepted / drafted tokens, and accepted tokens per model-drafted round; n-gram rounds are excluded |
| ngram, ng rnds | n-gram accepted / drafted tokens and verification rounds, shown only when the server drafts n-gram copies: with `--ngram-draft-tokens N`, or a window `auto` or `--spec auto` chose at startup |
| archive | n-gram archive accepted / drafted tokens, shown once the archive has drafted |

The table is 66 columns wide without n-gram drafting, and 84 with it (93 with the archive column),
so it fits a console window snapped to half of a 1920-pixel screen; a narrower window cuts the rows
at its edge. The experts column adds 8 (74 without n-gram drafting).

Ratios and rates divide summed tokens by summed seconds, so each request weighs by its size. The
title counts completed, failed, cancelled, and rejected requests and, while throughput reporting is
enabled, the current running and waiting requests. The panel only reads the same outcomes as the
`req#N done` records; it changes no request behavior. Pretty values use readable units and rounded rates; use the independent request JSONL for
complete fields and full precision. Operational records never contain prompts, request bodies,
credentials, or arbitrary client error messages, and carry generated text in one case only: if a
tool marker is returned to text because its structure or tool identity cannot be represented,
Serve emits one warning with the failure classification and the returned markup's first 240
bytes from `<tool_call>` on (tabs and line breaks shown as spaces, `...` when cut), so a malformed
call can be diagnosed from the console. The request JSONL records only the classification.

### Configuration file

`--config FILE` reads options from a [TOML 1.0](https://toml.io/en/v1.0.0) file whose keys are the
long option names without the leading dashes. `infernix` (the [CLI](cli.md#configuration-file))
reads the same format, so one file can configure both: top-level keys apply to whichever program
reads the file, keys in a `[serve]` table only to `infernix-serve` and keys in a `[cli]` table only
to `infernix`. A key in the program's own table overrides the same key at the top level, and each
program skips the other's table. [`infernix.example.toml`](../infernix.example.toml) is a commented
example.

```toml
model = "models/qwen3_8_27b_nvfp4.ninfer"
max-context = 240000
kv-dtype = "int8"
spec = "dflash2"
draft-tokens = "auto"
ngram-draft-tokens = "auto"

[serve]
max-concurrency = 2
prefix-cache-file = "qwen3_8_27b.cache"
api-key = "local-secret"

[cli]
max-context = 32768
```

```bash
./build/apps/infernix-serve --config infernix.toml --port 8081
```

- `model` names the artifact. The command line's first argument, when it is not an option, takes
  precedence over it; startup refuses to run with neither.
- A flag takes `true` or `false` (`false` leaves it unset). Every other option takes a string, an
  integer or a float, which reaches the option exactly as its command-line text would (`"auto"`,
  `4096`, `0.7`).
- A repeatable option (`fast-path`; for the CLI also `stop`, `reasoning-stop`, `stop-token-id` and
  `choice`) takes an array, each element given once in order; any other option refuses an array.
- Each value is validated as on the command line. Relative paths resolve against the launch
  directory, not the file's.
- Options on the command line override the file wherever `--config` appears, and the file overrides
  the defaults. Values of a repeatable option accumulate: the command line's are added to the
  file's. A flag the file sets cannot be turned off from the command line, since flags have no
  negative form.
- Startup refuses a file it cannot parse as TOML, an unknown key (including a dashed name, an
  underscored one such as `max_context`, `help` and `config`), a table other than `[serve]` and
  `[cli]`, a table inside either, or a value of another type, naming the key and its line.
  `--config` may be given once.

The startup log has a line listing the options the file gave
(`config FILE: --max-context 240000 ...`). The `server_start` record's `config` holds the file's path and the same arguments
(`null` without `--config`), with the `api-key` value redacted as in `argv`.

## Live metrics

`GET /metrics` serves Prometheus text format 0.0.4 on the same port. It follows the server's
API-key authentication and works independently of `--request-log-jsonl` and
`--log-stats-interval-ms`. Engine failure leaves the endpoint readable with
`infernix_engine_ready 0`. Counters start after startup warmup and reset when the server restarts.

```bash
curl http://127.0.0.1:8080/metrics
```

| Metrics | Meaning |
|---|---|
| `infernix_model_info`, `infernix_max_concurrency`, `infernix_max_context_tokens` | Model/backend identity and startup limits |
| `infernix_requests_running`, `waiting`, `paused`, `prefilling`, `decode_ready`, `replaying`, `materializing` | Current Engine gauges; prefill/decode/replay are subsets of resident requests |
| `infernix_no_progress_seconds` | How long the Engine has held requests without completing any unit, control row or context transaction; 0 while it progresses or is idle |
| `infernix_no_progress_recoveries_total` | Stalls healed after two minutes by failing the running and paused requests (see How failures end) |
| `infernix_device_memory_recoveries_total` | Units that ran out of GPU memory, recovered by failing the running and paused requests (see How failures end) |
| `infernix_workspace_overflow_recoveries_total` | Units that did not fit their workspace or their plan (an engine defect), recovered by failing the running and paused requests (see How failures end) |
| `infernix_prompt_tokens_total`, `infernix_prompt_tokens_cached_total` | Full input and reused tokens counted once on initial binding |
| `infernix_prefill_tokens_total`, `infernix_replayed_tokens_total` | Actual initial prefill and separate recovery recomputation |
| `infernix_generation_tokens_total`, `infernix_decode_tokens_total` | All committed outputs, or decode/control outputs excluding the first token; include thinking and injected control tokens |
| `infernix_spec_decode_{rounds,draft_tokens,accepted_tokens,fallback_steps}_total` | Live native speculative work, including MTP and DFlash/DFlash2 |
| `infernix_expert_cache_frames`, `infernix_expert_cache_{routed,hits,promotions,landed,duplicate_landings,cpu_served}_total` | Models with offloaded experts report frames backed now, routed (layer, expert) uses, frame hits, background promotions, staged misses adopted into frames, duplicate staged copies of live keys already resident or loading elsewhere, and CPU-served misses. Verification can compute jobs for rejected tokens, so physical CPU jobs can include uses absent from the committed route counts. |
| `infernix_{preemptions,snapshot_restores,replay_restores}_total` | Pressure pauses and recovery routes; a snapshot restore resumed from a cache snapshot at the paused frontier, a replay restore recomputed history (a request paused before its first prefill chunk counts as neither) |
| `infernix_ablation_gate_probes_total`, `infernix_ablation_gate_cuts_total` | `--dynamic-ablation on`: finished requests whose gate was read, and those of them it sent to the sidecar's cut ([Dynamic ablation](ablate.md#dynamic-ablation)) |
| `infernix_{root,prefix}_selections_total` | Initial bindings from the root and from a prefix-cache snapshot |
| `infernix_device_kv_{used,capacity}_pages`, `infernix_device_state_{used,capacity}_slots` | Physical Main KV and StateImage occupancy; cached blocks and snapshots also occupy these pools |
| `infernix_prefix_cache_{blocks,device_blocks,evictable_blocks,snapshots}` | Prefix-cache tree blocks (Device or Host), those resident in Device KV, the Device ones no request holds, and state snapshots; zero without the cache |
| `infernix_host_context_{used,capacity}_bytes` | Host context-cache occupancy in occupied slabs and its capacity (`--host-context-mib`); size the tier from these |
| `infernix_prefix_cache_{snapshot_hits,evicted_blocks}_total`, `infernix_host_context_{snapshot_evictions,write_bytes,restore_bytes}_total` | Snapshot hits, tree-block evictions, Host-tier snapshot evictions and Host-tier copy volume |
| `infernix_host_work_seconds_total{phase}`, `infernix_device_wait_seconds_total` | Instrumented worker wall time; device wait is not CUDA kernel time |
| `infernix_host_long_phases_total{phase}`, `infernix_host_long_phase_max_seconds{phase}` | Stretches of 20 ms or more that the worker spent on the CPU in one phase (`engine_boundary`, `program`, `engine_commit_output`, `engine_maintenance`) while a request held a lane, and the longest since the warm-up: pauses a client sees and the totals hide. `program` counts model calls whose CPU part took that long, which prompt calls of a model with offloaded experts do by design |
| `infernix_executions_total{kind}`, `infernix_execution_seconds_total{kind}`, `infernix_execution_max_seconds{kind}` | The Engine worker's execution units (`prefill` steps, `replay` steps, `control` batches, `decode` rounds), each from its call to its return: counts and wall time since startup, and the longest since the warm-up, which shows a stall the totals hide |
| `infernix_decode_batch_rounds_total{batch}`, `infernix_decode_batch_seconds_total{batch}`, `infernix_decode_batch_max_seconds{batch}` | Decode rounds by batch size (1 to `--max-concurrency`): the cost of a batch size, and its longest round since the warm-up |
| `infernix_constraint_requests_total{outcome}`, `infernix_constraint_cache_total{result}` | Settled constrained requests by completion state and compilation-cache access |
| `infernix_constraint_{prepare,compile,wait,mask,matcher}_seconds_total`, `infernix_constraint_mask_{positions,upload_bytes}_total` | Constraint work aggregated at request settlement, including truncated/cancelled results; `compile` is a new grammar's compile run beside the prefill and `wait` the time first masks waited for it |
| `infernix_constraint_draft_wait_seconds_total` | Live draft-ready wait counted once per batch; a subset of device wait |
| `infernix_requests_total{outcome}`, `infernix_response_failures_total` | Generation attempts entering preparation and subsequent response failures; protocol/model validation failures and token-count requests are excluded; a client that disconnects during preparation counts as `cancelled`, as the session statistics count it, and a refusal as `rejected` |
| `infernix_chat_reasoning_missing_total{message}`, `infernix_chat_reasoning_restored_total{message}` | Chat Completions assistant messages received without reasoning (`tool_call`: every tool-call message; `answer`: answers whose response from this server had reasoning), and those `--restore-reasoning` restored |
| `infernix_tool_call_arguments_unwrapped_total` | Generated tool calls whose only parameter, an `arguments` their tool does not declare, held the whole argument object and was unwrapped (see the tool-parameter conversion above) |
| `infernix_tool_call_required_arguments_missing_total` | Generated tool calls whose arguments leave out a property their declared tool's schema requires, published as written (strict tools cannot) |
| `infernix_tool_call_repeated_text_total` | Requests ended inside a tool call that only repeated itself ([tool constraints](#tool-constraints)) |
| `infernix_constrained_answer_repeated_text_total` | Requests ended inside a string of a JSON answer that only repeated itself ([tool constraints](#tool-constraints)) |
| `infernix_tool_call_notation_total` | Inkling 2 tool calls read from the XML notation the model drifts into (a text block of `<invoke name=...>` calls; [Inkling 2 Mini](inkling2-mini.md#constrained-output-and-tool-calls)) |
| `infernix_time_to_first_token_seconds` | Histogram updated once at the first committed token, including preparation, queueing and binding; a `/v1/decide` question's first committed token (a readout's staged one included) counts |
| `infernix_request_duration_seconds`, `infernix_request_queue_seconds` | Histograms for settled generation outcomes, including cancellation; exceptional failures have separate counts. A response of several generations (server-side tools) is one outcome: its queue time is the generations' waits summed, and the tool-call counters above sum over its generations; the constraint figures stay the final generation's |
| `infernix_request_wall_seconds` | Histogram of the whole wall time of the same settled outcomes, from the server taking the request to its settlement: hosted-tool waits and the gaps between a response's generations are included, which `infernix_request_duration_seconds` (the generations' own time, summed) omits |
| `infernix_output_pause_max_seconds` | Histogram of each settled generation request's longest pause between two successive output commits after its first token (the request log's `timings_seconds.output_pause_max`): the stall a long prompt or a preemption puts into another conversation's stream. Requests that committed their output at once are not observed |

Histograms expose `_bucket`, `_sum` and `_count`. Metrics have bounded labels; they do not retain
request IDs or request text. Rates are calculated by the consumer, for example:

```promql
rate(infernix_generation_tokens_total[1m])

rate(infernix_spec_decode_accepted_tokens_total[1m])
/ rate(infernix_spec_decode_draft_tokens_total[1m])
```

The handler copies published snapshots and formats them outside the Engine worker. Scraping does
not reset counters or initiate device work. Detailed per-request records remain available through
the JSONL log. Monitoring tools with engine-specific metric names need an Infernix adapter.
A log sink that fails while recording a request (its record, the operational log line) is noted once on stderr
and never changes the response; the counters and the statistics still take the request.

### JSON representation

`GET /metrics?format=json` (or an `Accept` field that ranks `application/json` above `text/plain`) returns
one JSON document instead of the text exposition. `Accept` is read as RFC 9110 media ranges with qvalues,
case-insensitively: `text/plain;q=1, application/json;q=0` selects text, `application/json;q=0.9, text/plain;q=0.5`
JSON; `*/*` and `application/*` cover both, an exact range outranks a wildcard, and equal quality keeps the text
default unless both are named exactly, when the one listed first wins. Prometheus text remains the default;
`?format=prometheus` selects it explicitly and a `format` parameter overrides `Accept`.
An unknown `format` is a `400`, never a silent fallback.

```bash
curl 'http://127.0.0.1:8080/metrics?format=json'
```

The document carries `schema`, `time`, `engine`, `live`, `totals`, `requests`, `memory` and `session_stats`. It exists because
the text exposition cannot carry per-request records: a request id or a per-row timing in a label
would make the series cardinality unbounded.

| Field | Meaning |
|---|---|
| `schema` | `infernix.telemetry/1`; additive-only within v1 |
| `engine` | model id, architecture, weight and KV formats, speculative backend, context and concurrency limits, and `ablation`: `null` without an ablation sidecar, `"always"` when `--ablate` cuts every request, `"dynamic"` under `--dynamic-ablation on` ([Dynamic ablation](ablate.md#dynamic-ablation)). `build` (the executable: build id, size, modification time) and `artifact` (the entry file's name, size and modification time), each `null` if unknown, `prefill_signature`, `fast_paths`, `lossless`, `lora_adapter`, `dynamic_lora_adapter`, `loop_adapter` and `ablate_sidecar` (`null` without one), and `serving` do not change while the server runs. `serving` is an object with a `version` (2) and the options that change what a reply holds and that the fields above do not say: the thinking policy and budgets (`--default-thinking-budget`, `--max-thinking-budget`, the answer room), the reasoning-loop and tool-loop guards, tool-call reading, `--restore-reasoning`, `--claude-code-prompt`, the default output limit, the sampling overrides, the files loaded beside the artifact (`files`: chat template, n-gram volume, adapters, ablation sidecar or gate, each with name, size and modification time. LoRA and loop adapters include both the weights and their JSON configuration, with a content hash for the JSON, whether given by file or directory. An unreadable binding leaves `serving` null), the dense-layer and activation precision choices, the logit type and the loop options. An option left at the model's default is `null`; it holds no port, path or counter. A client that keeps results compares them to know whether a restarted server still computes the same (`infernix-eval` does) |
| `live` | engine phase (`idle`: no held work; `reading`: a request prefilling, materializing or replaying, or work held but not decoding, queued or paused; `generating`: a request decoding), request counts by phase (`preparing`: taken, but its media are still read and its prompt is built, so the Engine does not have it yet), the interval's rates over all requests (`tok_s` and `tok_s_mean`, its decode tokens, and `prefill_tok_s_mean`, its computed prompt tokens, each over the whole interval; `decode_tok_s`, the decode tokens over the time its decode rounds took, comparable with `session_stats`' `decode_tok_s` and `null` for an interval without a round), and `active`, the generation requests in flight. A rate is `null` until the throughput reporter has produced one; it then follows every reporting interval, an idle interval giving 0 (idle intervals write no log line), and stays at its last value only when the reporter is disabled (`--log-stats-interval-ms 0`) or cannot sample. `progress_owner` is the Engine request id holding the service turn, the request every unit waits on while it cannot run (`null` when none holds it), and `no_progress_s` how long the Engine has held requests without completing any unit (0 while it progresses; "How failures end" under [Endpoints](#endpoints)) |
| `totals` | monotonic counters since startup, plus terminal request counts |
| `requests` | the last 128 settled generation requests (completed, cancelled, failed), oldest first; requests rejected before generation appear only in `totals.rejected`. Each row has `id`, `time`, `label`, `protocol`, `finish`, `duration_s` (a failed row's runs from the server taking the request; `null` when unknown), `prompt_tokens`, `reused` (from the prefix cache), `prefilled_tokens` (the prompt tokens the model computed, the cache's apart: for a request the ablation gate cut, its stock pass's and its cut pass's together; Replay's recomputation apart), `output_tokens`, `decode_tokens` (the output tokens decode produced: those past each generation's first, which its prefill produced; a response that continued after a server-side tool has one generation per round), `ttft_ms`, `prompt_ms`, `decode_ms`, `prefill_tok_s` (`prefilled_tokens` over `prompt_ms`), `decode_tok_s` (`decode_tokens` over `decode_ms`), `pause_max_ms` and `tpot_ms` (the request log's `timings_seconds.output_pause_max` and `per_output_token` in milliseconds, `null` alike), `hit_rate`, the drafters' `drafts_offered`, `drafts_accepted`, `ngram_drafts` and `ngram_accepted`, the VRAM expert cache's `expert_lookups` and `expert_hits`, `ablated` (it ran with the sidecar's cut: every request when `engine.ablation` is `"always"`, those the gate cut when `"dynamic"`; a request cancelled while it ran reports what it ran, as its counts do; false for a failed request and for a cancelled one whose row has no counts) and `ablation_gate` (the gate's decision as the request log's `request_done` records it, or `null`) |
| `memory` | what the server holds now on the GPU (`device`), in RAM (`host`) and, with an SSD tier, on the SSD (`ssd`, otherwise `null`), by part; below |
| `session_stats` | the console statistics panel's figures as numbers, also without a terminal: `completed`, `failed`, `cancelled`, `rejected`, the model `drafter` (`null` until one drafted), `ngram_enabled`, `recent_window` (10), and two rows, `session` (every completed request) and `recent` (the last ten). Each row has `requests`, mean `ttft_s`, `prompt_tokens`, `cached_tokens` and `cache_hit_rate`, `prefill_tokens`, `prefill_s` and `prefill_tok_s`, `decode_tokens`, `decode_s`, `decode_tok_s` (aggregate) and `batch`, the model drafter's `rounds` (its drafted rounds), `drafted`, `accepted`, `acceptance` and `accepted_per_round` (accepted drafts a drafted round, the target's own token not counted), the n-gram drafter's `ngram_drafted`, `ngram_accepted`, `ngram_acceptance` and `ngram_rounds`, the archive's `archive_drafted`, `archive_accepted` and `archive_acceptance`, and the VRAM expert cache's `expert_lookups`, `expert_hits` and `expert_hit_rate`; a ratio or rate is `null` while its denominator is zero. The [launcher](launcher.md)'s dashboard shows them |

Each request row carries its id, completion time in Unix seconds, `label` (the request's
`X-Infernix-Request-Label`, or `null` without one), `proxy_id` (its `X-Infernix-Proxy-Id`, the
[launcher](launcher.md)'s own id for a request it relays, or `null`), protocol, finish reason, token counts, cache
reuse, TTFT/prompt/decode milliseconds, total seconds, speculative draft and accept counts, and the
Qwen3.8-Flash-Next expert-cache lookups. A prompt call that prefills several requests together (`--prefill-groups on`)
counts in full in each one's `prompt_ms` (each waited that long), so the session rows' `prefill_s` counts that call
once for each request in it and their `prefill_tok_s` is the requests' rate, not the GPU's; decode time is shared out
by rows (`decode_ms` is a request's share of its rounds). Inkling 2's `prompt_ms` is its prompt calls' time on the
GPU (timing events around each call), so a prompt that prefills beside decoding requests is not
credited only with its last chunk's wait; a restore from the prefix cache before the calls is not in
it (the time to first token is), so its prefill rate is the rate of the computed tokens. Time sums the engine does not accumulate (`prompt_ms` and
`decode_ms` at the totals level) are `null`. There is no `hardware` object: the GPU's telemetry goes to the request
log's `throughput` record, not into this document.

`live.active` lists every generation request the server holds, whatever its protocol and whether it
streams, oldest first, from its submission to the Engine (after prompt preparation) until its
terminal record: a poll at that moment may see it both here and in `requests`. A request that
continues after a server-side tool search keeps its entry and shows its latest generation. Each
entry is:

| Field | Meaning |
|---|---|
| `id` | the server request id (the `id` of its row in `requests` once it ends) |
| `label` | its `X-Infernix-Request-Label`, or `null` |
| `proxy_id` | its `X-Infernix-Proxy-Id` (one header of 1-128 letters, digits, `.`, `_`, `:` or `-`), or `null` |
| `protocol` | as in `requests` (`openai_chat_completions`, `openai_responses`, `anthropic_messages`, `decide`) |
| `phase` | `queued` until the Engine admits it, `prefill` until its first output token, then `decode` |
| `prompt_tokens` | its prompt's tokens |
| `cached_tokens` | the prompt tokens the prefix cache supplied (0 while queued) |
| `processed_tokens` | prompt tokens done, the cached ones included; `prompt_tokens` once the prompt is done |
| `output_tokens` | tokens generated so far |
| `elapsed_ms` | milliseconds since the server took the request (before media acquisition and tokenization) |

The figures come from the Engine's progress observations, published at admission, after each
prefill unit and at each committed output, and taken by the request's own thread within about 10 ms;
a poll reads them without touching the Engine. A request rejected before submission never appears.

`memory` has three members. `device` carries the card's `total_bytes` and `free_bytes` (all processes),
`process_bytes`, this server's own use of the card as the OS counts it (Windows and WSL2; `null` elsewhere), which
includes the CUDA context and driver allocations no part names, and `headroom_bytes`, what the server keeps free for
the display and other programs. `host` carries the RAM's `total_bytes` and `available_bytes` and `process_bytes`, the
server's resident memory (`null` if unknown), which includes what no part names, mostly the CUDA driver's copy of the
server's GPU code (about 4 GiB, read at startup). On Windows it is the process's private commit less its VRAM (the
commit counts the VRAM as the driver's backing store), at least its working set: the working set leaves out memory
the driver page-locked, such as the prefix cache's Host tier. `ssd` is `null` unless the server uses an SSD tier. Each member has
`parts`, what the server holds by category, listed only when the part holds memory; parts never overlap. A part's
`bytes` is what is allocated (reserved), which is what the OS counts as used; `used_bytes`, where given, is the
occupied share (KV pages holding requests' tokens, prefix-cache space holding entries) and `count` the experts held.

| Part | `device` | `host` | `ssd` |
|---|---|---|---|
| `weights` | the model's weights, the drafter's excepted | weights kept in RAM (pinned objects, the token embedding, packed-weight escapes) | |
| `drafter` | the speculative drafter's weights (MTP, DFlash, DFlash2), its columns, rings and pools, and DFlash2's proposal-head screen | | |
| `adapter` | a LoRA adapter's factors (`--lora`; its per-call U is in `workspace`) and an ablation sidecar's direction (`--ablate`; on Qwen3.5 a cut lane's copy of the residual is in `workspace`) | | |
| `experts` | the VRAM expert cache's frames that hold experts (`count`: frames) | expert records in RAM (`count`: records) | records read from the artifact on use (`count`) |
| `kv_cache` | the KV cache's backed pages and tables, less `prefix_cache`'s and `mtp_kv` | | |
| `mtp_kv` | the MTP drafter's own KV page pool (Qwen3.5 with `--spec mtp`; counted in `kv_cache` before 2026-11-15) | | |
| `state` | recurrent (GDN) state, per-request rows and records, round inputs and outputs | | |
| `prefix_cache` | Device snapshot slots and the KV pages only the prefix cache holds | the Host tier | the SSD tier's file |
| `workspace` | the activation workspace, with the frames the expert cache lends a prompt while lent | | |
| `cuda_graphs` | CUDA Graph executables, as measured when they were prepared | | |
| `reserved` | not allocated: VRAM the server's plan keeps for what it allocates later (Inkling 2: the CUDA Graph allowance its graphs have not taken), at most `free_bytes` less `headroom_bytes`; free on the card, so outside `process_bytes` | | |
| `staging` | expert-miss staging, the expert cache's tables and Muse streamed vision buffers | the pinned upload ring and the Program's pinned buffers | |
| `ngram` | | the Qwen4 family's n-gram table in RAM, or its row cache (`--ngram-residency volume`; `used_bytes`: the rows it holds) | the table's rows not in the row cache, read from its volume on use (`--ngram-residency volume`) |
| `ngram_archive` | | the n-gram drafter's conversation archive (`--ngram-archive-mib`): what its sources hold | |

The [launcher](launcher.md)'s dashboard draws `memory` as one bar per member, with the server's unnamed use
(`process_bytes` less the allocated parts) and other processes' use beside the parts; `reserved` is drawn faint and
taken out of the free space.

The route follows the server's API-key authentication. The document contains no prompt, completion,
tool argument, key, or client address, and no header values but the client's own request label
(`X-Infernix-Request-Label`, accepted only as printable ASCII of at most 128 bytes) and the launcher's
`X-Infernix-Proxy-Id` (an identifier of at most 128 bytes). `requests` is a
bounded window, not a durable log; use `--request-log-jsonl` when every request must be retained.

### Request monitor

`GET /monitor` shows how each request the Engine holds stands now, as the Engine's last statistics
publication saw it (after NInfer's monitor snapshot): the residents in lane order, the one binding,
the paused ones, then up to 32 queued ones in FIFO order. It follows the server's API-key
authentication, sends `Cache-Control: no-store`, and carries no request text.

```bash
curl http://127.0.0.1:8080/monitor
```

| Field | Meaning |
|---|---|
| `schema` | `infernix.monitor/1` |
| `time` | Unix seconds of the response |
| `progress_owner` | the Engine id of the request that owns the current service turn under resource pressure ([scheduling](maintainer/resource-scheduling-and-context-cache.md)); `null` without pressure |
| `no_progress_s` | as `infernix_no_progress_seconds` |
| `queued_not_listed` | queued requests past the 32 listed |
| `requests[].engine_id` | the Engine's request id (`engine_request_id` in the request log) |
| `requests[].id`, `label`, `protocol` | the server's request id (`req#N`), its `X-Infernix-Request-Label` and protocol; `null` for the Engine's own idle-time prefill and for a request not admitted yet |
| `requests[].phase` | `queued`, `binding` (restoring cached state into a lane), `prefill`, `replay` (a resume recomputing its history), `pausing`, `paused`, `decode`, `control` (forced control tokens) or `finishing` |
| `requests[].lane` | its lane while it holds one, else `null` |
| `requests[].background` | the Engine's idle-time prefill of a finished turn |
| `requests[].decision` | a `/v1/decide` question ([Decisions](#decisions)) |
| `requests[].progress_owner`, `recovery_pending` | it owns the service turn; a resumed request still protects its recovery capacity |
| `requests[].recovery_route` | `replay` when its latest resume recomputed history, else `none` |
| `requests[].prompt_tokens`, `reused_tokens`, `computed_prompt_tokens`, `output_tokens` | its prompt, the prefix its binding reused, the prompt tokens computed since, and the tokens it has generated |
| `requests[].preemptions`, `snapshot_restores`, `replay_restores`, `replayed_tokens` | its pauses, its resumes from a snapshot at the paused frontier and by Replay, and the history tokens Replay recomputed |
| `requests[].age_s`, `paused_s`, `since_progress_s` | seconds since submission, paused in total, and since its last committed progress (prompt prefilled, history replayed or output committed; `null` before any) |

A server request that continues after a server-side tool (Messages, Responses) runs one Engine request per
generation; each of them joins the server request's `id`.

### Slots

`GET /slots` answers llama.cpp's slot array (its server's `GET /slots`), so supervisors and dashboards
written for llama.cpp read Infernix's lanes unchanged: one object per lane in lane order, idle lanes and
`--decision-lanes` included, from the same Engine publication as `/monitor`. It follows the server's API-key
authentication, sends `Cache-Control: no-store`, and carries no request text. `?fail_on_no_slot=1` answers 503
(`no_slot_available`) when every lane an ordinary request can take is held; a free decision lane does not
count, since only questions take it. A `--causal-scoring` server has no generation lanes and answers `501`
(`slots_not_supported`). The launcher's port does not forward it (as for `/monitor`): ask the
model's server.

```bash
curl http://127.0.0.1:8080/slots
```

| Field | Meaning |
|---|---|
| `id` | the lane |
| `id_task` | the Engine request id holding it (`engine_id` in `/monitor`), `-1` when idle |
| `n_ctx` | `--max-context` |
| `speculative` | a drafter is configured (`--spec` other than `off`) |
| `is_processing` | a request holds the lane (binding into it, prefilling, replaying, generating, pausing or finishing) |
| `next_token[0]` | `n_decoded`: tokens it has generated; `has_next_token`: as `is_processing`; `has_new_line` `false` and `n_remain` `-1` (not tracked) |
| `infernix.phase` | `idle`, or the holder's `/monitor` phase |
| `infernix.decision_lane` | the lane is one of the `--decision-lanes` |
| `infernix.decision`, `background` | the holder is a `/v1/decide` question; the Engine's idle-time prefill |
| `infernix.prompt_tokens`, `cached_tokens`, `computed_prompt_tokens`, `output_tokens` | as `/monitor`'s `prompt_tokens`, `reused_tokens`, `computed_prompt_tokens`, `output_tokens` |
| `infernix.prefill_tps` | computed prompt tokens per second from its admission to its first token (to now while it has none); `null` before any |
| `infernix.decode_tps` | tokens per second from its first output token to its latest; `null` before a second |
| `infernix.age_s` | seconds since submission |
| `infernix.request` | the server request (`id`, `label`, `protocol`) with the client's `X-Request-Id` and `X-Session-Id` (`client_request_id`, `session_id`: 1-128 characters of `[A-Za-z0-9._:-]`, else `null`); `null` for the Engine's idle-time prefill |

The rates come from the Engine's own timestamps, so every poller sees the same figures however often it
polls; they include the request's pauses and the other lanes' work between its units. llama.cpp's
`params` (the request's sampling) are not reported; the `infernix` fields are absent on an idle lane.

A request that fails with an internal error is logged at Error severity with the exception's text, on one line and
at most 240 bytes (a cut never splits a UTF-8 sequence); the client's error event carries the same text.

## GPU step trace

`--gpu-step-trace` finds the place where the GPU stops: for a server that hangs with the GPU busy, or that ends with a
CUDA error such as `cudaErrorIllegalAddress` after Windows has reset the GPU. Add `--log-file` so that the record
survives the process.

The GPU then notes every step it finishes in host memory, which stays readable while it stands still and after a reset.
When work is unfinished and nothing has finished for a second, the log names what stands still, again after about 3, 9 and
27 seconds, and once more if the GPU goes on. A CUDA error that ends the server adds the same lines:

```text
GPU step trace: no step has finished for 1.0 s
GPU step trace: decode 1x1, launch 81233: 1102 of 1480 steps finished; not finished, with everything before them finished: moe_nvfp4::gate_up_kernel (17 of 40); next behind them: moe_nvfp4::down_rows_kernel (17 of 40)
```

- `decode 1x1` is the CUDA graph (on Qwen3.8-Flash-Next and Qwen4-35B-A3B its kind, requests and tokens; a number on the
  other models), and `17 of 40` counts the graph's steps of that name, so it is about the layer.
- Suspect the steps `next behind them` as well: a kernel may start before the one ahead of it ends, and if it then fills
  the GPU, the note of the step ahead of it finds no room, so that step looks unfinished.
  A kernel that ends without waiting for the one ahead of it is listed there too: the GPU counts it as finished only
  after that one.
- `finished although a step before them has not` names steps whose note came although the one ahead of them has none.
- Prompt work runs outside a graph. The Qwen4 family notes it after each layer's attention or recurrence and after its
  experts (`outside a graph: layer 12 experts has not finished`); the other models note their graphs only. On a looped
  model the number counts the layers as they run, passes included.
- A GPU that waits for the host shows here too: the n-gram rows' step of a slow drive, for example.

The trace adds a small kernel behind every step of every graph. In a graph the links between the model's own steps stay as
they are. Outside one, a noted place is a launch of its own, so the kernel after it no longer starts before the one ahead
of it ends. Either way the timing changes a little: a fault that depends on it may come more or less often. The model's own
kernels are the same. A conditional part of a graph (the later steps of the Qwen3.5 family's MTP proposal chain) counts as
one step; what runs inside it is not named. The log says `GPU step trace: on` at the start.

What it costs, measured on an RTX 5090 (2026-12-26, stock memory clock, one request at a time):

| Model | Decoding | 8.5K-token prompts |
|---|---|---|
| Qwen4-35B-A3B NVFP4 Dense8, plain decode | 0.5 % slower (386.9 to 385.0 tok/s) | 0.4 % slower |
| the same with `--spec auto` | 0.6 % slower (616.7 to 613.0 tok/s) | 0.8 % slower |
| Qwen3.8-27B NVFP4 with `--spec auto`, two lanes | 1.5 % slower (234.2 to 230.7 tok/s) | not measured |
| the same model with `--spec mtp --draft-tokens auto --spec-min-p 0.3` | about 1 % slower (13.70 to 13.84 ms a round; three replies, one untimed start each) | not measured |

The graphs take more VRAM: 322 instead of 114 MiB on that 27B with `--spec auto`, 164 MiB more on the 35B with `--spec auto` and
26 MiB more in plain decode, but 1,658 MiB on Inkling 2 Mini with DSpark and four lanes, whose 133 graphs took 264 MiB without it on 2026-12-11. The start
reserves three times the usual room for them while the trace is on, five times on Mistral 5 Nano and seven times on Inkling 2, so an
automatic KV capacity (151,488 instead of 155,584 tokens on that 27B) or the expert cache comes out smaller.

## Structured request log

`--request-log-jsonl FILE` enables the machine-readable measurement log. The server opens `FILE`
in append mode and flushes every event, so successive model or MTP blocks may share one campaign
file. The parent directory must already exist. Failure to open the file aborts startup; the log path
is also rejected if it resolves to the model artifact.

`--request-log-max-mib N` rotates the file by size; without it the file grows without limit. When
`FILE` reaches `N` MiB (at the record that crosses the limit, so a file can exceed it by one record)
it is renamed `FILE.1`, older files move up to `FILE.2` .. `FILE.K` for `--request-log-keep K`
(default `4`), the oldest beyond `K` is deleted, and a new `FILE` is started; with `K = 0` the full
file is deleted instead. A file already at the limit when the server starts is rotated before it
writes. Every new file begins with a verbatim copy of this server's `server_start` record (same
`server_instance_id` and timestamp), so each retained file can be read on its own; a reader that
combines files should count one start per `server_instance_id`. If the rename fails, for example
because another process holds `FILE` or a retained `FILE.i` open without delete sharing on Windows, the
server logs a warning, keeps appending to `FILE`, and tries again after another `N` MiB; a rotation that
fails deletes no retained file beyond what a completed shift already replaced. Rotated names are also
checked against the model artifact path.

Every line is one `infernix_serve_request_log` schema-v35 JSON object. All events carry
`timestamp_unix_ms` and a process-unique `server_instance_id`; request IDs are monotonic only within
that server instance. Successful request-start records include request-scoped acquisition,
media-preprocessing wall/work, tokenizer, cache hit/miss/single-flight, payload-size fields, and
`instruction_role_lowerings`, the turns the selected template could not render at their positions;
they do not infer request behavior from process-global counter deltas.

| Event | Contents |
|---|---|
| `server_start` | artifact path, architecture, public name, actual formats and prefill signature; resolved Engine and context-cache capacities, prompt-attention kernel and n-gram drafting options, thinking/non-thinking sampler defaults plus process overrides, thinking-history and thinking-budget defaults, Device arenas, the optional non-additive Vision layout inside the unified workspace, unified Host context capacity and occupancy, KV sizing ledger, CUDA Graph allowance, CUDA/GPU environment, redacted argv, and the `--config` file's path and redacted options (`null` without one) |
| `request_start` | protocol, `label`, resolved sampler and seed, requested reasoning effort, actual initial thinking mode and optional budget, Responses semantic-change flag, output budget, stream/message/tool shape, and on Chat Completions `reasoning_missing` and `reasoning_restored` (`{"tool_call": N, "answer": N}`, as `infernix_chat_reasoning_*_total` counts them; `null` on the other protocols) |
| `request_rejected` | parsed request shape, `label`, requested reasoning effort, media-item count, `phase: "prepare"`, and the exact HTTP status/type/code/parameter/message for a synchronous preparation rejection |
| `request_done` | finish reason, prompt/completion/cache/computed-prefill tokens, prefix reuse path, `prefix_miss`, tool-call parse diagnostics, preemption/recovery counters, thinking-budget application counters, unrounded request-stage seconds, per-request Engine Host exposure, complete speculative-decoding counters including n-gram and draft-archive counters, and `ablation_gate` (`--dynamic-ablation on`: `{"score", "threshold", "cut", "cut_prefill_tokens", "stock_prefill_tokens", "turn"}`, `cut_prefill_tokens` the positions the cut pass prefilled, `stock_prefill_tokens` those the stock pass prefilled past the reused prefix before the gate cut the request (0 for a stock request and for one an earlier turn of its conversation cut at admission), and `turn` the first user turn that reached the threshold (null when none is known); `null` without the option, for a prompt the gate does not read, or for a request that ended before its probe) |
| `request_scheduling` | request identity, pause/restore/recovery transitions, Engine observation time and cumulative global/request work counters |
| `request_error` | the resolved request configuration and the generation, cancellation, or pre-outcome transport terminal message; `completed` where a response with server-side tools failed after one of its generations had returned: how many, their prompt, reused prompt and completion tokens and their seconds |
| `throughput` | interval token/decode/context-cache pressure counter deltas, authoritative worker Host-work deltas, current scheduler/resource gauges including Device KV growth leases, decode-round batch statistics, hybrid prefix-cache gauges and counters when that cache is in use, and `gpu` (NVML, `null` without it): the device's SM and memory clocks, temperature, power and clock-event reasons at the interval's end, its energy, average power, joules per decode token (intervals without prefill) and the fractions of it the power and thermal policies held the clocks down; a figure the driver does not report is `null` |

`requested_reasoning_effort` and `preserve_thinking` record the explicit options, or `null` when
unspecified. `enable_thinking` records whether the response starts in thinking mode.

`request_done.prefix_miss` explains a large re-prefill, or is `null`. The server keeps the token
contexts (prompt and output) of its last 16 requests (with or without the request log: the
`req#N done` record names a miss's kind too). A request that
computes at least 4,096 prompt tokens is compared with them, and the context sharing the longest
prefix with its prompt (`common_prefix_tokens`) decides. A shared prefix ends at the first image or
video whose content differs: its placeholder tokens are the same whatever the picture. A request that
bypassed the prefix cache (`--no-prefix-reuse`, the startup warm-up) had no reuse to lose: it is not
diagnosed, and it is not kept as an earlier context, so `prefix_miss` is `null` for it.

- `kind: "diverged"`: the prompt departs from that context inside it, and they share at least half
  the prompt. The client changed history there (it dropped earlier reasoning, say). `earlier` and
  `current` hold the token ids and text 64 tokens either side of the divergence (`first` is the
  window's first index; characters a cut splits become U+FFFD).
- `kind: "evicted"`: that context is a prefix of the prompt (or the prompt of it), yet at least
  4,096 of its tokens were recomputed (`lost_reuse_tokens`): the cache had lost them.

The window's `text` is always valid UTF-8: the window holds the artifact tokenizer's bytes for its
token ids, and each run of them that cannot decode stands for one U+FFFD. The diagnosis is optional
and never fails the request: a window whose text the tokenizer cannot decode at all keeps its tokens
with one U+FFFD as its text, and a diagnosis that cannot be carried out is logged as `prefix_miss:
null`; either way the record carries `prefix_miss_diagnostic_failed: true`, which is this request's
own and absent otherwise.

Both also give the earlier request's `earlier_engine_request_id` and `earlier_context_tokens`, and
this request's `reused_tokens` and `computed_prefill_tokens`. A response of several generations (server-side tools)
gives the miss of the generation that lost the most reuse; its `model_thinking_tokens` and `thinking_budget` are the
generations' summed, each of which had the budget.

`label` is the request's `X-Infernix-Request-Label` header, or `null` without one: a client
(`tools/bench/run_serve_corpus.py` sends `run_serve_corpus`) marks its traffic so that benchmark
requests can be told from real use. Only a single header of 1-128 printable ASCII characters
counts; anything else is ignored, and the request itself is unaffected.

`request_done.result.tool_call_parse` records whether a complete marker was seen, the structured
call count, empty non-string arguments omitted during normalization, schema-mismatched arguments
preserved for consumer validation, `duplicate_parameters_repaired`, `arguments_unwrapped` (calls
whose lone undeclared `arguments` object became their arguments), `required_arguments_missing`
(calls that leave out a property their tool's schema requires, published as written),
`notation_calls` (Inkling 2 calls read from the XML notation the model drifts into; see
[Inkling 2 Mini](inkling2-mini.md#constrained-output-and-tool-calls)), `repeated_call_text` (the turn was ended inside a call
that only [repeated itself](#tool-constraints)), and a stable fallback reason.
On the unconstrained route a parameter named more than once in one call keeps its last value, as in
JSON object syntax, and counts once in `duplicate_parameters_repaired` for each repeat instead of
demoting the call to text (a constrained call cannot repeat a name).
Fallback reasons are `none`, `malformed_structure`, `invalid_tool_name`, `undeclared_tool`,
`trailing_content`, `unconstrained_call`, and `truncated_tail`. `unconstrained_call` is a complete call inside a code
span the model never closed, to a `strict` tool or beyond the one call the request allows, returned as text.
`truncated_tail` occurs only with `--tolerant-tool-calls on`:
with a nonzero `structured_call_count` the recovered calls were returned structurally (a discarded
suffix or a call cut at the region end, a cut value without any part of its closer, or a cut inside
the tag after a complete value), and with none the region was returned as text.
`tolerant_recovered` is true when `--tolerant-tool-calls on` turned output the strict parser rejects
into structured calls: a recovered `truncated_tail`, a kept call whose opener (a dropped `<` or
keyword, a missing `>` after the name) was repaired or whose name is not a declared tool, or a value
whose closer was skipped or lost its `>`.
`recovered_from_reasoning` is true when the calls came from a turn that ended inside its thinking.
These counters contain no tool arguments or generated text.

`request_done.constraint` carries the same constraint observation as the HTTP terminal result,
or `null` for unconstrained requests. Preparation failures and execution errors use the existing
rejection/error records rather than successful constraint outcomes.

`request_done.timings_seconds` contains `prepare`, `ttft`, `vision`, `prefill`, `decode`, and `total`
as full-precision JSON numbers (`vision` is the time spent encoding the request's images and videos); `prepare_first_output`, the preparation before the first output (for a
response that continued after a server-side tool, the generations' up to and including the one that
emitted it; otherwise `prepare`); and two figures of what the client saw after its first token:
`output_pause_max`, the longest wall time between two successive output commits (a speculative round
commits several tokens at once, so the gap runs commit to commit; a preemption's pause counts; a
response that continued after a server-side tool takes its longest generation's), and
`per_output_token`, the wall time from the first output token to the last over the output tokens
minus one (for a response that continued after a server-side tool, its generations' times over
their intervals, each generation's tokens minus one: the tool rounds count in neither). Each is `null` when the request committed its output at once (fewer than two commits, or
fewer than two tokens). Its `speculative` object contains `backend`, `draft_window`, `rounds`,
`drafted_tokens`, `accepted_tokens`, `fallback_steps`, `accepted_per_position`, and
`rounds_by_draft_length`: with MTP on Qwen3.5-family models and Mistral 5 Nano, entry k-1 counts the all-neural rounds
that ran draft length k (on Qwen3.5 all at `--draft-tokens` unless the `adaptive-mtp` fast path chooses the
length per round); on Muse Glimmer 1.5, the drafted rounds without copies by the length of their draft chain; empty
otherwise. `round_steps` lists every verified round in order as
`[drafted, accepted, ngram]` (`ngram` 1 for n-gram copy drafts) and `accepted_length_histogram`
counts those rounds by accepted drafts (Qwen3.5-family MTP and DFlash, Qwen3.8-Flash-Next; empty
for other models). With the request log, `output_4grams` counts the output's token 4-grams and
`output_4grams_in_prompt` those that also occur in the prompt (`null` for an output or prompt
shorter than four tokens). A response of several generations (hosted tools) sums them over its
generations, each measured against its own prompt, and reports `null` when a generation of four or
more tokens could not be measured. Rates can be derived downstream from raw token counts and seconds
instead of rounded stderr strings.
`generation.scheduling` records preemptions, snapshot/replay restores, replayed tokens and paused
time. Replay rebuilds committed state without adding new output usage.

`generation.admission` records the initial `preferred_reused_tokens`, `source_wait_seconds`, and
`fallback_reason`. Source waiting is a subset of initial queue time, counted from the request's first source quote
(made once a lane is free for it) to its binding; selecting a source does not
itself count as a cache hit. Fallback reasons are `none`, `source_invalid`, `capacity_limit`, and
`isolated_capacity`.

`request_scheduling` records `pause_started`, `paused`, `restore_started`, `restored`,
`replay_complete`, `recovery_complete`, and a `terminal` boundary for preempted requests.
`preemption_index` identifies each pause cycle; `route` is `replay`, or `null` during pause
preparation. `steady_ns` is captured on
the Engine worker, and `elapsed_ns` starts at Engine submission; JSONL writes happen on the request
consumer thread. Compare `steady_ns` rather than delivery order across requests. `restored` ends
binding; `recovery_complete` marks the first fresh committed unit or normal terminal progress,
not merely rebuilding the old frontier. Cancellation can end the cycle without that event.

Each event's `progress` carries global and request-owned prefill, decode/control and replay token
counters. Between two boundaries, subtract the request delta from the global delta to measure
other requests' completed work. In particular, `restored` to `replay_complete` establishes whether
other work advanced during Replay without relying on periodic scheduler gauges. Events are enabled
only with request logging and add no per-token records.
`ngram_rounds`, `ngram_drafted_tokens`, and `ngram_accepted_tokens` are the part of `rounds`,
`drafted_tokens`, and `accepted_tokens` whose proposal came from n-gram copy drafting, and the
`ngram_archive_rounds`, `ngram_archive_drafted_tokens`, and `ngram_archive_accepted_tokens` counters
are the part of those whose copy source was the retained draft archive (see [n-gram
drafting](ngram.md)). With tree verification (`--draft-tree-nodes`), `tree_rounds` counts
rounds that verified a tree, `tree_side_rounds` those whose accepted path left the main chain, and
`tree_side_accepted_tokens` the drafts those paths accepted after leaving it, which a chain round
would not have accepted; `drafted_tokens` counts every verified tree column. With n-gram trees (`--ngram-tree-nodes`), `ngram_tree_rounds` counts the copy rounds that verified a tree of their copy sources, `ngram_tree_side_rounds` those whose accepted path left the main copy for another source, and `ngram_tree_side_accepted_tokens` the drafts accepted after leaving it; `ngram_drafted_tokens` counts every verified tree column. The `speculative.ngram_archive` object reports that archive at the end of the
request: `enabled` when the server has one (`--ngram-archive-mib`), `bound` when the request was
bound to a draft session, `published` when its input and output were published into it,
`generation` as the session's latest completed generation, `sources` and `session_bytes` as the
bound session's retained source count and bytes, `total_bytes` as the whole archive's bytes, and
`sampling_seed` as the effective seed after request-domain separation (the default route only: `--reproducible` keeps the caller's seed) for a request that named a
session, otherwise `null`.

For `server_start.memory`, `workspace.capacity_bytes` is the only physical workspace allocation.
When Vision is enabled, `vision_workspace` reports the aggregate prompt and maximum-item token
bounds plus encode peak and handoff layout/usage within that same allocation; these bytes must not
be added to `workspace.capacity_bytes`. The field is `null` when Vision is disabled.
`draft_screen_bytes` and `adapter_bytes` are the Device memory beside the weights' arena: the DFlash2
drafter's proposal-head screen and a LoRA adapter's factors (`--lora`) or an ablation sidecar's direction
(`--ablate`; `0` without either), and
`server_start.artifact.lora_adapter` names the adapter of every request as the startup log does (`null` without one), `dynamic_lora_adapter` the one of selected requests,
`server_start.artifact.loop_adapter` the loop adapter (`--loop-adapter`: its directory, passes, layers and ranks;
`null` without one), and
`server_start.artifact.ablate_sidecar` the ablation sidecar (`--ablate`; `null` without one), and
`server_start.artifact.dynamic_ablation` whether its gate decides per request (`--dynamic-ablation on`).
`cuda_graph_allowance_bytes` is the CUDA Graph memory
the KV sizing reserved, and `cuda_graph_measured_bytes` the Device memory graph preparation
actually took at startup (`0` without CUDA Graphs); the startup log warns when the second exceeds
the first, unless `cuda_graph_excess_absorbed` is true: on Qwen3.8-Flash-Next the allowance is the expert
frames' fixed 128 MiB reserve, and graphs past it take memory back from the elastic frames by design. On
Qwen4-35B-A3B with resident experts, a pool `--kv-capacity auto` topped up after the startup capture counts
what that capture took in its allowance. When
the graphs find no Device memory at all, a Qwen3.5-family engine with
`--kv-capacity auto` warns and starts once more with 1 GiB more headroom (a smaller KV capacity);
an explicit `--kv-capacity` fails startup instead.

`server_start.engine.original_int8_prefill_kernel`, `prefill_split_workspace_mib`,
`original_nvfp4_prefill_kernel` and `fast_paths` record `--use-original-int8-prefill-kernel`,
`--prefill-split-workspace-mib`, `--use-original-nvfp4-prefill-kernel` and whether
`--reproducible` was absent; `server_start.artifact.fast_paths` lists the fast paths that run
and `fast_path_configuration` the configuration they were selected for. `spec_min_p` records
`--spec-min-p` (`null`: the default 0). `speculative_draft_window` and
`speculative_draft_auto` record `--draft-tokens` (`auto` records the resolved ceiling and true). `draft_tree_nodes` (eight
entries, one per batch size, all zero for `auto`), `draft_tree_auto` and `draft_tree_paths`
record `--draft-tree-nodes` and `--draft-tree-paths`; `draft_tree_auto` is the resolved value,
false when the artifact cannot verify trees, and beside `--draft-tokens auto`'s `adaptive-dflash`
widths true only where they verify [free trees](maintainer/tree-verification.md#free-trees).
`ngram_draft_window` and `ngram_min_match` record `--ngram-draft-tokens` (`0` disables n-gram
drafting; `auto` records the resolved window) and `--ngram-min-match`; `ngram_tree_nodes` records
`--ngram-tree-nodes` (`0`: copies verify as chains); `ngram_batch_draft_window`
is the most drafts a copy of a round of several requests holds (`0`: the window; `auto` may set
it); `ngram_archive_bytes` and `ngram_session_bytes` are the draft-archive budgets
from `--ngram-archive-mib` (`0` keeps drafting request-local) and `--ngram-session-mib`; and
`ngram_native_sessions` records `--ngram-native-sessions`.

`request_done.engine_timing` separates FIFO `queue_wait_seconds`, blocking
`device_wait_exposed_seconds`, and five mutually exclusive Host-active exposure phases under
`host_exposed_seconds`: `engine_boundary`, `program_submit`, `program_post`,
`engine_commit_output`, and `engine_maintenance`. `total` is exactly their sum and excludes Device
wait. The nested `decode` object reports the request's decode-class Host exposure, Device wait, and
round count; `units` reports its prefill/control unit counts. In a compact batch every participating
request is delayed by the full round, so these values explain request latency but **must not be
summed across concurrent requests**.
`constraint_draft_wait_exposed_seconds` is the request's exposure to the batch's draft-ready wait,
already included in `device_wait_exposed_seconds`. The `throughput.host_work.constraint_draft_wait_seconds`
interval and Prometheus counter count each batch once.

`request_done.first_output_timing` freezes observations immediately before Engine publishes its
first nonempty output delta. It is `null` when no such output exists. This boundary differs from the
first accepted model token and the client's first HTTP output. Engine elapsed time begins at submit:
initial queue ends when the successful binding attempt starts, initial binding ends when the
binding is installed, and paused time includes pause preparation, waiting and restoration. The remaining
interval is resident time. Its `engine` observations describe resident Host/Device-wait exposure;
`prefill` and `replay` describe this request's submitted work. Terminal `engine_timing` still covers
the whole request.

The work `gpu_seconds` measures Text prefill stream intervals, including their MTP/DFlash work;
Vision encode, standalone bridges and exact-hit sampling fall outside that interval. GPU intervals
overlap Host submission and waits, so they are separate evidence, not additional wall-time stages.

`result.generated_token_ids` records committed output token IDs for exact prefix analysis.
The JSONL file never records an API-key value; `argv` replaces it with `<redacted>`.
Operational stderr summaries are rounded and are not the
aggregation source. OpenAI Responses, OpenAI Chat, and Anthropic generation requests receive a
request ID when they enter synchronous preparation. Successful preparation produces
`request_start`; a preparation failure produces `request_rejected` without a matching start. Each
started generation transaction then has exactly one machine terminal: `request_done` when Engine
returns its outcome, or `request_error` when generation fails before an outcome exists. Later
response rendering, Responses storage, or terminal transport failures are operational response
events only and do not add a second JSONL terminal. Schema/model validation rejections before
preparation and token-count-only calls are not measurement requests and do not receive request IDs.

By default the server persistently reports aggregate activity every five seconds. `prefill` counts
prompt suffix tokens actually computed during the interval, excluding prefix-cache hits; `decode`
counts tokens finally committed by decode rounds, excluding the first token produced by prefill.
For MTP, DFlash and DFlash2 this is the accepted committed output, not draft or rejected tokens.
Pretty `batch` and JSONL `average_size` are decode row-rounds divided by decode rounds during the
same interval. The
`running`, `prefilling`, `decode_ready`, `waiting`, `paused`, `replaying`, `materializing`, and
`terminal_pending` fields are the Engine scheduler snapshot at the end of the interval. The JSONL
`context_cache` object reports `selections` (`root`, `prefix`, reused prompt tokens), StateImage
`state_operations` (forks, forks at initial binding, Host restores) and `partial_tail_cow_pages` as
interval deltas; `occupancy` (Device StateImages, Main and backend KV pages) and `last_selection` are
end-of-interval gauges. The separate `scheduling` object reports preemptions, restores and replayed
tokens.

`context_cache.hybrid` is present once
the cache has inserted a block or holds a snapshot. `device_blocks` (Device-resident 64-token KV blocks),
`evictable_blocks` (those Device eviction may drop now), `tree_blocks` (blocks on the Device or
Host), `snapshots`, `host_capacity_bytes`, and `host_used_bytes` are end-of-interval gauges; the rest
are interval deltas. `snapshot_hits` counts admissions that resumed from a snapshot and
`reused_tokens` the prompt tokens they reused. `blocks_inserted` counts new tree blocks,
`blocks_reattached` blocks whose existing tree entry took a request's Device pages (a Host-only
entry, or one whose unused Device copy the request's page replaced), and `blocks_duplicate`
committed blocks whose Device copy another request was using, so the request's pages stayed private
until it finished.
`taps_created` and `taps_skipped` count planned prefill snapshots published and dropped, and
`endpoints_created` end-of-answer snapshots. Publication refusals are counted too:
`taps_skipped_no_slot` (of `taps_skipped`, no Device snapshot slot was available), `taps_retried`
(flexible taps skipped for lack of room and then taken at a later prefill chunk boundary),
`endpoints_skipped` (an end-of-answer snapshot that passed its checks but found no slot or could
not be published), `host_image_write_refusals` and `host_block_write_refusals` (snapshots and
blocks refused Host slabs, which then stay Device-only), `device_slot_evictions` (Device snapshot
slots taken from another snapshot) and `device_slot_refusals` (slot requests refused);
`free_device_snapshot_slots` is an end-of-interval gauge. Of these, the Qwen3.8-Flash-Next prefix cache keeps
`taps_retried` (it retries a tap refused for room at the next prefill call boundary) and reports 0 for the others,
which count Qwen3.5's Device snapshot slots and Host refusals; Mistral 5 Nano and Muse Glimmer 1.5 do the same;
Inkling 2 reports 0 for all of them. `host_image_writes`, `host_block_writes`,
`host_image_restores`, `host_block_restores`, `host_write_bytes`, and `host_restore_bytes` count
Host-tier write-through and restores, and `host_write_copies` and `host_restore_copies` the copy
calls that moved those bytes (a restore enqueues its copies in batches, one call a model layer's KV
planes; the Qwen3.8-Flash-Next prefix cache reports 0); `prefetched_blocks` counts
the restored blocks copied for a queued request (the FIFO head or the request behind it) before its
admission. `evicted_blocks` counts Device block evictions,
`host_snapshot_evictions` snapshots evicted from the Host tier, `host_dead_reclaims` Host slabs
reclaimed from KV that no snapshot can reach, and `unbacked_node_losses` Device evictions of blocks
with no Host copy, which remove them and the blocks after them from the cache. With queue holds
(the default; `--no-queue-holds` turns them off), `held_snapshots` is the end-of-interval number of
snapshots held for waiting requests, `held_device_evictions` counts Device copies of held blocks
evicted anyway (Host-backed ones first), `held_snapshot_losses` held snapshots that were lost, and
`held_host_refusals` Host snapshot or block writes skipped because only held snapshots were left to
evict. `host_move_refusals` counts Host tier shrinks whose slab moves could not be started (their copy not posted under memory pressure; each waits 10 ms to 1 s before it is planned again). `tool_call_holds` counts holds placed after a reply ending in a tool call
(`--cache-tool-hold-secs`). `next_turn_prefill` counts the [next-turn prefill](#next-turn-prefill)'s
passes over the interval: `started`, `completed` (run to the history's end), `yielded` (stopped at a
unit boundary because a request arrived), `skipped` (the cache already held the history),
`dropped` (a request or a newer reply came before the pass started, or the history could not be
rendered), and `computed_tokens`, the prompt tokens the passes computed (also counted in the
interval's prefill tokens).

The JSONL `throughput.host_work` object is the aggregation authority: the Engine worker counts each
wall-time segment once, independent of batch size. `elapsed_seconds` contains the same five
mutually exclusive Host phases and their `total`; `device_wait_seconds` is separate.
`work_class_seconds` splits Host and Device-wait time into decode, prefill, and control classes.
For benchmark comparisons, `server_start.artifact.temporary_switches` records the engine's
temporary switch profile. The completed request's `result.prompt_ids_sha256` identifies the
prepared input token sequence (little-endian 32-bit IDs). Equal sequences can be linked across logs.

In server-wide `host_work.units`, `prefill_shared` counts companion units already included in
`prefill`. TTFT sums these counters and publication timings over intervals, reporting null when
any interval omits the field.

The `stats_publication` entry in `detail_subset_seconds` includes preparing the snapshot, waiting
for the publication lock and copying the snapshot. The `stats_publication_wait` and
`stats_publication_copy` entries break out the last two costs. These durations are already
included in maintenance. Do not add them to the total. The current snapshot includes its
own publication counters. Queued requests newer than the monitor timestamp show age zero.
`long_phases` counts the interval's stretches of 20 ms (`from_seconds`) or more by phase, with their sum and the
longest since the warm-up (`null` when the interval had none); the Engine also reports each as a Debug line, "host pause",
that names the step which took most of it and the lanes that waited.
Per-round, per-row-round, and per-invocation normalized values are
`null` when their denominator is zero. Pretty throughput contains nonzero token rates and counts,
the current running/prefill/decode-ready composition, nonzero waiting/materialization/terminal
states, average decode batch, Host-active time plus its fraction of the interval, and with NVML the
device (`gpu SM/memory MHz, power, temperature`, the interval's average power, joules per decode
token, any clock-event reason other than idle, and the power-capped and thermal fractions when
nonzero). Use JSONL for complete measurement analysis.
Intervals with context materialization or retention activity are retained even when they contain no
token execution; only fully idle intervals are omitted. Downstream measurement should prefer the
raw counters and seconds over rounded stderr rates.

## Execution behavior

The server owns one resident Engine with `1..8` execution lanes fixed at startup. At each decode
boundary, eligible decode-ready requests form one compact batch, processed by one model traversal
and, when graphs are enabled, one exact-batch CUDA Graph replay. A
request joins that batch only after its single-request prefill finishes; when it completes or is
cancelled, the next boundary rebuilds the batch without an empty row.

`--max-pending-requests` bounds the requests waiting behind the active set. The total generation
request lifetime capacity is `max_concurrency + decision_lanes + max_pending_requests`, including requests still in
CPU/media preparation and completed model results whose response has not yet been released. A full
capacity returns HTTP 429 with code `server_overloaded` and a `Retry-After` header (seconds: the
`--pending-timeout-ms` window, at least 1). Token-count requests (Anthropic
`count_tokens`, Responses `input_tokens`) run the same preparation without generating; a separate
capacity of the same size bounds how many run at once, and beyond it they are rejected as
overloaded, as generation requests are. The absolute
`--pending-timeout-ms` deadline starts before preparation, covers media acquisition and Engine FIFO
waiting, and returns HTTP 503 with code `request_queue_timeout` and `Retry-After: 1` if admission
does not occur in time (the client has waited its window: it may ask again at once); a Messages or Responses streaming request still queued 5 s after it was queued
has started its stream by then and gets the timeout as the stream's error event instead.
A `/v1/decide` request's evidence reads and its first question's preparation and admission end by one
such deadline, rather than each starting a window of its own. The server holds the questions that
find no free lane back until one is free, and a question's window starts when it is submitted: waiting
for a sibling's execution never spends it.
Once admitted, a request may pause for resource pressure without restarting this initial-admission
deadline. Fresh requests enter in FIFO order with a bounded bypass allowance when an earlier request
cannot fit; `/v1/decide` questions enter ahead of the waiting requests that are not questions, within the
same allowance ([Decisions](#decisions)).
There is no admission ETA or unbounded overflow queue.

Input memory is bounded by the outstanding-request count and the per-request
`--max-request-mib` limit. Media preparation uses a shared permit pool sized from `--media-live-mib`
and the maximum supported prepared-payload size per request. Waiting media requests retain the same
cancellation and timeout deadline. Model output is bounded by the same finite request count and
each request's effective output-token limit; output callbacks and network serialization run
outside the GPU executor and do not delay formation of the next batch.

`--rope-yarn-factor F` is a startup-fixed runtime override shared by every request in this server;
it is not a per-request API parameter and does not modify artifact configuration. It accepts finite
values in `[1,4]` (default `1`, native RoPE unchanged). It extends only the allowed ceiling: the
8,192-token default stays unchanged unless `--max-context` is explicitly increased. KV memory and
selected speculative-backend limits still apply. Long-context extrapolation does not guarantee
answer quality; validate the workload before deployment.

`--max-context` is each sequence's logical ceiling. `--kv-capacity` fixes the shared Main Text KV
pool used by active requests and retained prefixes. `auto` accounts for the complete enabled runtime
and leaves the sizing headroom (`--vram-headroom-mib`: automatically 256 MiB when the GPU drives no
display, 1 GiB with one or when that is unknown, 512 MiB then with offloaded experts whose cache can resize); omitting the
option selects `auto`
with the prefix cache and follows `--max-context` with `--no-prefix-reuse`. The
CUDA Graph driver-state allowance reserved against that budget is, on the Qwen3.5-family models, 16 MiB plus
2 MiB and 64 KiB (3 MiB with `--reproducible` or `--lossless`) for every decode-graph executable the engine instantiates,
more with a loop adapter, a LoRA adapter or ablation cuts: one per topology class of each captured family,
for every batch size up to `--max-concurrency` (DFlash and DFlash2 capture a second family when
n-gram drafting is enabled). A speculative family is a Forward/Finish pair: MTP's Finish keeps
the Forward topology classes, a DFlash Finish adds one executable per batch size. Measured on an
RTX 5090 before that split, an executable took 2.2-2.9 MiB, and up to 4.1 MiB when MTP verified a
15-wide n-gram window at batch 4-8. The
startup log and `server_start` report both the allowance and the memory the graphs actually
used, and the log warns when the second exceeds the first.
Capacity resolves once at startup.

Before each prefill, decode or replay unit, the runtime reserves the additional pages and temporary
storage required by that unit. It first reclaims inactive cache resources when capacity is short.
If resident requests still cannot advance together, it pauses a younger request while preserving
progress for the oldest resident request. A paused request does not block fresh requests that fit
the remaining capacity. Restoration follows original request order and reserves enough space to
rebuild the saved frontier and complete one new execution unit.

A paused request keeps its committed output and protocol state. A pause publishes the lane's state
to the prefix cache, so the request normally resumes from it without recomputation; otherwise it
rebuilds model state from the deepest cached prefix plus retained input and committed tokens.
Replay does not resample or republish those tokens, but it consumes compute and can increase gaps in
the output stream. The policy and ownership rules are defined in
[Resource scheduling and context cache](maintainer/resource-scheduling-and-context-cache.md).

Compatible prefixes are reused for both text and multimodal histories unless the server starts with
`--no-prefix-reuse`. A multimodal hit additionally requires matching token types, three-axis MRoPE
positions, encoded-media digest, grid, and consumer spans. Media wholly inside a matched prefix
skips Vision execution, while new suffix media is encoded normally. The pretty completion record
shows `cache N (P%, path)` using readable path labels; JSONL retains the exact
`prefix_cache_hit_tokens` and `prefix_reuse_path` fields (`root`, `hybrid_endpoint` or
`hybrid_snapshot`). When more of the prompt was held as cached KV blocks than could be reused,
because no state snapshot was left to resume from at their end (it was evicted, or a restart did
not restore it), the record adds `; M in cached blocks, no state to resume`, and JSONL's
`prefix_cache_block_tokens` gives that longest cached block prefix M for every request. Reuse
requires matching KV, recurrent state, hidden state, selected-backend state and exact prefix
identity.

The prefix cache retains content-addressed KV blocks and sparse state snapshots; its admission, tap
placement, Host tier and eviction are defined in the
[hybrid prefix cache spec](maintainer/hybrid-prefix-cache-spec.md). Completed conversation endpoints
serve direct continuations, and snapshots at the generation opener and at structural boundaries
let a later prompt that normalizes or replaces a response recompute only the changed suffix. The
rendered history is encoded in one pass, as the reference tokenizer encodes it: a reply whose reasoning
is empty, or whose reasoning the client did not send back, renders `<think>\n\n</think>` with the one
"\n\n" id, although a model that skips its thinking generates two. Such a reply's endpoint cannot serve
the next turn, which recomputes from an earlier snapshot; a reply with reasoning renders as generated.

Changing `preserve_thinking` or reasoning effort changes the rendered prompt where applicable;
already cached exact prefixes remain usable. An appended mid-conversation system message is an
ordinary suffix. Modifying, removing or moving a historical message changes the prefix and may
require an earlier snapshot or a root prefill.

### Mistral 5 Nano and Muse Glimmer 1.5

A request starts from the deepest snapshot before the first token that differs, so the tokens between that snapshot and the
difference are computed again. Two things keep that part short in long prompts:

- **Where prompts part.** When a prompt shares cached blocks well past the snapshot it starts from (1,024 tokens or more), it
  leaves a snapshot where it parts from them, and the next prompt that parts there starts at it. That ends one prompt call early,
  so it is done only where the next prompt saves more than the call costs, and only while the prefix cache's RAM has room for
  the snapshot or holds less useful ones. On Nano with `--kv-dtype int8`, where the cut takes about 0.4 s, that is from about
  8,000 shared tokens on, and with the other KV formats, whose prompt calls are shorter, from about 3,300.
- **Edits early in a long document.** The usual snapshots lie close together near a prompt's end and far apart near its
  beginning, which suits a conversation. With 131,072 tokens or more to compute, what they leave of `--cache-taps-per-request`
  goes into the widest gaps. Nano takes one snapshot a prompt call at most, up to 32,768 tokens apart: its usual ones share
  calls, so the default of 8 already fills gaps, and 16 gives a prompt of 380,000 tokens a snapshot at every call. On Muse
  Glimmer the usual ones take all 8: for a long document that is edited anywhere, start the server with 32 or 64. Each keeps
  about 120 MiB of RAM there: with `--host-context-mib 4000`, one document of 137,000 tokens and 64 snapshots pushed an earlier
  conversation out of the cache. `--cache-tap-ladder 0` turns these snapshots off with the usual history ones.

A history snapshot that finds no room is tried once more at the end of the next prompt call.

### Inkling 2's prefix cache

Inkling 2 Mini caches state at the granularity the other models do (64-token blocks of its full visits' KV, shared
between requests, and snapshots of a lane's state at taps), with these differences from the Qwen families:

- **Replies are kept on the default route only** (the fast path `free-cache-resume`): a next turn that sends the reply back
  as the model wrote it resumes at its end. Decoding rounds state in another way than a prompt does, so its output can
  differ from a cold run's. On `--reproducible` and `--lossless`, and with `--no-fast-path free-cache-resume`, only
  prompt-computed state is shared: blocks whose 64 positions a prompt prefilled, and taps inside or at the end of a
  prompt. The prompt route gives the same bits however a prompt is split into calls, so a request resumed from the cache
  then gets the output a cold run of it gets, bit for bit, and a continuing turn prefills the previous reply again
  (about 16,000 tokens a second on an RTX 5090).
- **Snapshots live in the Host tier** (`--host-context-mib`, which must not be `0`): a tap copies the lane's window
  and convolution rings (about 190 MiB with BF16 windows, 158 MiB with `bf16p` windows and 107 MiB with INT8 windows,
  as `--kv-window-dtype` or the `--kv-dtype`'s default chooses; plus the drafter's rings, 9 MiB with DSpark) to pinned
  RAM, through a staging area of that size in VRAM so that no request waits for the link (with BF16 KV it takes 5,696 tokens of
  `auto`'s KV pool), and a resumed request copies them back before its first prefill call. The drafter's full-attention context
  is stored in the KV pages beside the model's, so a resumed request keeps drafting.
- **Pauses keep the output**: the lanes share one KV pool (`--kv-capacity`), each request taking the pages of its next
  call, and the cache holds the pages no request is using. When the lanes outgrow the pool the Engine pauses a
  request at a round's end. Its blocks and its state at that frontier go to the cache: those past its prompt's full
  blocks under a key of their own, which only its resume asks for, since they hold decode-route state. It resumes
  from that state, or rebuilds what the cache gave up with the prompt route over its prompt and decode-route calls
  of up to 16 positions over its reply: the bits those positions were first computed with. So a paused request's
  output is bit for bit the same on every route. Queue holds keep a paused request's resume point cached last.
- **A conversation keeps its newest state**: a request's first snapshot supersedes the one it resumed from, so when
  the Host tier is full it gives up that older state first and the conversation's next turn resumes where this one
  ended (an agentic run of ten conversations on a 6 GiB Host tier: turns resuming short of the previous prompt 45 → 5
  of 180, 2026-12-02).
- **Requests that share a new prefix prefill it once**, as on the Qwen families (in-flight coalescing): a request
  whose prompt shares more with a request still prefilling than the cache holds waits for that request's snapshot
  where the two diverge, and a request bound below the end of cached blocks another prompt left (one document,
  another question) snapshots that end, so the next question resumes there. Measured (RTX 5090, INT8 KV, the
  launcher's 240K four-lane configuration, 2026-11-26): four questions at once on a cached 122K-token document 7.5K
  tokens past its last snapshot 1.4-2.0 s to their first tokens instead of 1.2-7.1 s; of two asked one after the
  other, the second 187 ms instead of 1,244 (the first 1,414 instead of 1,252: it snapshots the divergence), and four
  more after them 185-745 ms.

Measured (inkling2-mini, RTX 5090, BF16 KV, 2026-11-22, the median of 3 prompts): a cold 10,000-token prompt prefills
in 609.9 ms publishing its blocks and taps against 609.5 ms without; a turn that continues it by 64 tokens gets its
first token in 72.6 ms resumed against 612 ms cold (with DSpark 74.8 against 615 ms); its decode runs 1 % slower
(179.4 against 181.2 tok/s over 128 tokens), as the first round waits for the copy of the prompt-end tap.

`--prefix-cache-file` saves and restores the Host tier as for the other models (a file written for another KV
format, window format, drafter, `--q8-weights`, `--a16-activations` or `--lossless` setting is ignored). `--ssd-context-gib` adds the
SSD tier as for the other models: what the Host tier gives up is written back first (a capture makes room for its
image, its tail and its path's blocks, waiting for the write-backs that need) and read back when a request resumes
from it. A snapshot's state image is about 200 MB beside 2 MiB of KV a 64-token block, so reading a short prompt back
from the SSD is slower than its prefill and the source choice re-prefills it (by the cost model at 2 GB/s, below about
2,800 tokens on the default route; on `--lossless`, whose prefill runs at about 340 to 450 tokens a second, it prefers the read
at any length). The
[next-turn prefill](#next-turn-prefill) is on by default after 150 ms idle (`--cache-next-turn-ms 150`; off with
`--lossless`, whose prefill units take seconds). On the default route the cache keeps replies too (`free-cache-resume`),
for next turns that send the reply back as the model wrote it. For every other next turn, and on `--reproducible`,
where the cache keeps only prompt-computed state, the pass saves prefilling the previous reply again. It prefills the
history on the prompt route, whose bits do not depend on where a call starts, so a turn resumed from it gives an uncached run's output on every route. On a
cached ~122K-token document with replies of 590-1,275 tokens, a next turn sent 0.2 s after the reply reached its
first token in 53-87 ms with the pass against 141-155 ms without it, and in 50-53 ms either way 1.1 s and 3 s after.
A turn that meets a running pass waits for its unit (the whole reply, a wide call of about 130 ms for 1K tokens),
then resumes in a narrow call, 26 ms since the prompt route's
[segments](maintainer/inkling2_mini-design.md#93-prefill); a turn arriving just as the pass starts was not
measured. Until 2026-12-14 the default was 1 s: before the segments, a turn arriving while the pass ran took
258-288 ms against 201-221 ms without it.

### Next-turn prefill

A conversation's next request does not always render the previous reply as the tokens the model
generated, so the endpoint above cannot serve it: a template that drops earlier reasoning once a new
user turn arrives (Qwen3.5's and Qwen3.6's by default, any request with `preserve_thinking: false`)
re-renders the whole tail since the previous user turn without it, and on `--reproducible` (and any
configuration without the `free-cache-resume` fast path) no decode-computed state is reused at all,
so every next turn recomputes the previous reply (but on Muse Glimmer 1.5, whose replies and prompts have the same bits there). After each reply that ended on its own (a stop
token or stop string; not one cut by its limit or cancelled), the server renders the conversation
with that reply appended as its next request will (the request's template options; a tool result
follows a reply that calls tools, a user turn any other), and once the server has had nothing to run
for `--cache-next-turn-ms` (default 150 ms), prefills that history into the prefix cache as an
internal request. The next request then resumes at the history's end (on `--reproducible`, at the
grid position at or before it, so its output still equals an uncached run's).

- It never delays a request by more than one unit: a request that arrives before the pass starts
  drops it, and one that arrives while it runs makes it stop at its next prefill unit, keeping the
  blocks and snapshots it had published and the state it reached (Qwen3.8-Flash-Next: except inside
  a layer-walk span, which a stopped pass abandons).
- It never changes output: the next request reuses it only where its tokens are identical. A client
  that sends the reply back differently (reordered tool arguments, dropped reasoning in a template
  that keeps it, unless `--restore-reasoning` puts that back) simply misses it.
- A history the cache already holds (the usual agent loop with a template that keeps reasoning: the
  endpoint already covers the reply) is skipped without running. Only the latest finished reply is
  prefilled; text conversations only (a request with media is not followed).
- It costs GPU time when no next request comes. `--cache-next-turn-ms 0` turns it off. The
  `throughput` record's `context_cache.hybrid.next_turn_prefill` object counts the passes.
- Qwen3.8-Flash-Next and Qwen4-35B-A3B (the same Engine path): off by default. Flash-Next's default route already resumes nearly every agentic turn at
  the reply's end (94 % of continuing turns in a Dense8 replay), and on `--reproducible` a turn resumed
  from the pass's grid snapshot did not equal an uncached run, so `--reproducible` and `--lossless`
  refuse a non-zero `--cache-next-turn-ms` there.
- Mistral 5 Nano and Muse Glimmer 1.5: off by default. Muse Glimmer's cache keeps the reply, and the pass renders it with
  its reasoning, as the cache holds it: a client that leaves the reasoning out gains nothing from either. On Mistral 5
  Nano the pass has not been timed.
- Inkling 2: on after 150 ms (off on `--lossless`), for the next turns its kept replies do not serve (above). The unit a request waits out is the pass's whole prefill call: the reply (up to a 4,096-token call,
  ~0.67 s at 122K context, derived from the prompt route's timing), after which a turn of that conversation resumes
  in a narrow call (26 ms at 122K since the prompt route's segments, 2026-12-14; ~125 ms before). Measured on a
  cached ~122K-token document with 590-1,275-token replies sent back with their reasoning (2026-12-14, two servers an
  arm): a turn 0.2 s after the reply 53-87 ms at 150 ms against 141-155 ms at 1 s, 1.1 s and 3 s after it 50-53 ms
  either way. Until then the default was 1 s: before the segments, a turn that came during the pass took 258-288 ms
  against 201-221 ms without it (2026-11-26).

Speculative backends preserve protocol output shapes, stop behavior, and usage accounting. If a stop
truncates a multi-token MTP, DFlash or DFlash2 round, the Engine commits the exact accepted target prefix so
a following compatible turn can reuse it. Output-limit and context-capacity finishes map to
`length`/ `max_tokens`; ordinary model or string stops map to `stop`/ `end_turn`.

Function tools are rendered into the model prompt and generated calls are parsed into protocol
responses. Infernix executes no client tools: the only tool it runs is the search of
[deferred tools](#deferred-tools-and-tool-search). Only a `strict: true` tool's argument schema is enforced through
constrained decoding ([tool constraints](#tool-constraints)).

Prompt-token usage includes chat-template and expanded media tokens. Generated-token usage comes
from accepted output token IDs, including a stop token whose decoded text may be withheld.
