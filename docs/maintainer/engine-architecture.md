# Infernix Engine Architecture

This document defines model instances, execution ownership, the request lifecycle and the commit
relationships across modules.
[Resource scheduling and context cache](resource-scheduling-and-context-cache.md) defines admission,
permits and preemption; the [hybrid prefix cache](hybrid-prefix-cache-spec.md) defines prefix reuse;
[Paged KV Context Store](paged-kv-cache.md) defines physical pages, the address space and the consumer
contract.

## 1. Product execution model

The Generation Engine uses one GPU, one resident model and a `max_concurrency=1..8` fixed at startup.
A bounded wait queue is ordered by submission; resident requests acquire resources incrementally per
finite execution unit and can be paused and resumed under resource pressure.
Each round, the decode-ready requests holding an execution permit form one compact batch, and prefill
and Replay chunks are interleaved.

Text, Vision, prefix reuse, MTP, DFlash/DFlash2, the CLI and HTTP serving all go through the public
`infernix::Engine`. A speculative backend is an execution path internal to the Program and shares request
scheduling, commit and result publication with ordinary decode.
The artifact must provide Text; startup independently selects Vision and either none or one spec
backend, and binds and prepares only the selected features and their shared dependencies.

An Engine's purpose is fixed at startup. CausalScoring is used for offline text scoring;
`CausalScoreCore` calls the Program serially, each window uses temporary State and Main KV, and it does
not enter the Generation Scheduler or the context cache. A score that fails inside the Program (not one it refuses) has it
recovered before the next one starts (`recover_after_failure`, as a failed unit of generation does), and a Program that
cannot be recovered scores nothing more and reports the Engine failed (`Engine::has_failed`), which ends a server.
Scoring-only staging is allocated only when CausalScoring starts.

### 1.1 Architecture, instance and weights

Model code owns the mathematical formulas, call order, component handoffs and state transitions. The
config provides instance parameters such as layer count, dimensions, the Attention/GDN distribution and
expert geometry. `include/infernix/model_kinds.h` lists the architectures an artifact can name, and each
belongs to one family under `src/models`; training instances and physical weight assignments enter the
corresponding implementation as data.

A v3 artifact stores the config, physical objects, logical parameter Bindings, per-use-site Uses and
Frontend resources. The Converter handles source mapping, quantized or value-preserving import, fused
storage, packing and layout conversion; the loader validates, reads and uploads the raw bytes according
to the actual bindings. Swapping trained weights or combining existing representations with the same
architecture and a supported config reuses the same model code.

```mermaid
flowchart LR
    S["Sources and recipe"] --> C["Converter / Writer"]
    C --> A["v3 artifact"]
    A --> L["Reader / semantic binding / Materialization"]
    L --> M["Read-only Model / Parameters / Frontend"]
    M --> P["Capacity planning / Program"]
    P --> E["Engine"]
    O["Startup features and device budget"] --> L
    O --> P
```

`metadata.name` provides the public instance name and defaults to the architecture name; serving can
override the public alias with `--model-id`. Execution is selected from the architecture, the config
and the actual bindings. The file contract is in the [container specification](artifact-container.md);
the numerical interpretation and planes of weights are in [numeric formats](tensor-formats.md) and
[storage layouts](storage-layouts.md).

## 2. Ownership and call boundaries

```mermaid
flowchart TD
    G["Gateway: protocol, connections, input acquisition"] --> F["Frontend: PreparedPrompt / OutputSession"]
    F --> E["EngineCore: requests, lifecycle, commit and publication"]
    E --> S["Scheduler: execution membership, order, fairness"]
    E --> R["HybridResourceManager: cache candidates and reclaim"]
    E --> P["Program: physical resources, state, execution"]
    R --> P
    P --> O["Ops / Core: compute, storage and transfer primitives"]
```

### 2.1 Gateway and Frontend

The Gateway owns protocol parsing, transport, media acquisition, the response schema and the connection
lifecycle. It converts product/protocol input into public owning input, calls the Engine, and reads
outputs and statistics.

The Frontend owns the tokenizer, chat template, Vision preprocessing, MRoPE prompt construction and the
owning `PreparedPrompt`; each request exclusively owns one `OutputSession`, which interprets stop,
the thinking/content channels, detokenization and model-private structured output. It also provides
output boundary semantics that can be reconstructed exactly from the template history.

The Frontend can preview the semantic effect of one model output; it is published only after the
Engine commits. Wait order and the physical cache are both owned by lower layers.

Compiled grammars for GBNF, JSON, JSON Schema, choice, regex and tool constraints are shared per
vocabulary in the Frontend; each request's OutputSession holds its matcher. The Engine compiles on
the submitting thread before queueing; the Program borrows the round's mask provider and passes the
masks to GPU sampling and speculative acceptance. The matcher previews and commits with the output,
and preemption and Replay keep its committed state. Timing and semantics are in the
[constrained decoding design](constrained-decoding.md).

### 2.2 EngineCore and Scheduler

EngineCore owns the request record, wait queue, resident slots, paused queue, cancellation, deadline,
response events and Engine availability. It orchestrates admission, resource transactions, finite
execution units and terminal settlement, and guarantees the ordering of model commits, output commits
and user-visible events.

The Scheduler owns execution membership and fairness rules: bounded bypass for fresh admission,
prefill order, compact decode/control batches, preemption victims and resume opportunities. It
decides using request state and submission order; paused requests wait locally for capacity events.

A lane is a resident request position; the StateImage slot, KV execution row and compact batch row
are independent identities. After a pause releases its lane, the request is still owned by EngineCore;
resuming can acquire a different lane.

EngineCore requires one contract of every family's Program beyond its rounds and transactions,
`runtime::EngineProgramContract` (`src/runtime/contract/program.h`), and `static_assert`s it: maintenance
outside rounds and its waker, the round thread's CPU placement, the prefix cache's SSD polling, idle
write-back and resume grid, the periodic save, the expert cache's totals, whether a prefill unit may complete its
prompt, prefill groups, and what a finished or refused request reports. A family without a feature implements its member as a no-op (Flash-Next places no round
thread, which then runs on a hybrid CPU's fast cores like every round thread its Program does not place;
Qwen3.5's binding never refuses on its own), so a new family's Program that lacks one fails
to compile instead of silently losing SSD polling, resizes or a periodic save.

Where the Engine takes another path without a feature (round groups, a finish held beside an open
transaction, a cancellable media binding, ...), each family's `RuntimeTypes::kFeatures`
(`src/runtime/contract/program_features.h`) says `kBuilt` or `absent("why")` for every one. The Engine branches
on that word, and `ProgramFeatureCheck` compares it with the Program's members at compile time: a feature that
was forgotten, built without being declared or lost to a changed signature fails to compile. No `requires` at a
point of use decides a feature.

### 2.3 HybridResourceManager

The `HybridResourceManager` connects the Engine to the Program's prefix index: it asks for an admitted
request's candidate sources, reclaims by evicting cached Device blocks, prefetches the queued requests'
Host-only paths (the FIFO head's and the request's behind it), passes the queue for queue holds and publishes the cache statistics. Retention
policy (the block tree, snapshots, taps and eviction) lives in the Program's index
([hybrid prefix cache](hybrid-prefix-cache-spec.md)).

The actual occupancy of State slots, Device pages, Host slabs, shared references and pins exists only
in the Program stores and its index.

### 2.4 Model and Program

The Model owns the config, bindings, Uses, weight backing and read-only resources. A ModelInstance's
const Parameters borrow these resources, and planning and execution consume the same parameters.

[Dynamic LoRA](../lora.md#dynamic-lora) reuses each supported Program's gate, prompt replay,
cache keys and per-KV-row selection bytes. The Model binds only the detector from the gate source.
Native Parameters own the normal adapter factors. With `--lora` beside it the Model holds two bindings (`models/lora_pair.h`):
`lora()` is the two adapters joined, for calls with a selected request, and `always_lora()` the `--lora` adapter alone, for all others. A joined
module's first ranks are the always-on adapter's, and the lane masks below leave those in every column. A loop's updates on the 27B stand before them. Text execution selects call-local projection
descriptors for homogeneous prompts. During verification the shrink Op writes zero to each inactive
column of U using the compact sequence's KV row and window width. The graph retains device pointers,
never a particular request's decision. Dense Qwen uses KV table rows, Qwen4-35B-A3B uses batch slots
and Nano uses sparse batch table rows. Inkling projects only the attention output and checks
the lane of each column before adding its term. A disabled or padding column keeps its original bits.
Stock-only ordinary Qwen3.5-family rounds and stock-only Muse and Nano rounds can bypass adapter
kernels in separately planned graphs. Muse uses the lane entries in its call words. A trimmed single Muse prompt uses its own
decision directly. Grouped Muse calls use the lane map. Each family binds the projections listed in the LoRA guide.
Unsupported projections reject the entire adapter.

A runtime LoRA adapter (`--lora`, [user guide](../lora.md)) follows the same split. The artifact layer reads its
Hugging Face files (`artifact/safetensors.h`, `artifact/peft_lora.h`: header validation, the configuration's
refusals, rank and alpha patterns). The Qwen3.5 Model binds its modules to text layers and projections
(`models/qwen3_5/load/lora.h`) and keeps the binding; the instance's Parameters own the BF16 factor buffer
(`execution/lora_parameters.h`: the factors in each adapted parent's physical row order, q_proj split per head into
query and gate rows) and give each adapted input a site (`ops::LoraSite`: A stacked over the input's adapters, and
the parent's term). Execution runs `ops::lora_shrink` before a projection and passes the term to the projection Op;
the Ops own the canonical term arithmetic (`include/infernix/ops/lora.h`) in an adapter instance of each kernel,
and refuse a parent format without one by name. An adapter instance keeps the kernel's own arithmetic (a zero `B`
returns the no-adapter kernel's bits) and the no-adapter instance is the kernel as it was, so `--lora` changes no
route and costs nothing without it. Planning counts each site's `U` in the workspace the call uses.

An adapter's other parts have one owner each, shared by the model families. `artifact/peft_experts.h` reads a mixture's expert
factors in every published form, and `models/expert_lora_bank.h` packs them once (`ops::ExpertLoraFactors`): the device copy
serves the experts' kernels, the host copy the CPU expert engine. `ops/expert_lora.h` owns their arithmetic, one source for CUDA
and AVX2, so placement changes no bit. The experts' gate/up kernels call it through a hook in an instance of their own. A
shared expert that the artifact stores in the routed bank is a further entry of the same launches. The down rows' terms join the pass
where they cost least, always with the same bits: Qwen4-35B's BF16 narrow down pass, the combine of a call of 17 columns or more
(rank 4 at most), else a step of their own behind the experts (inside the exact narrow down passes they measured no faster on
Flash-Next and Qwen4-35B, 2026-12-24). `models/token_lora.h` holds
the output head's and the token embedding's factors, and `ops/moe_lora.h` what a resident mixture's Op takes. Qwen4's
hyper-connection updates and whole router rows are merged into the Parameters' matrices at the start
(`models/qwen4/execution/merged_lora.h`).

A loop adapter (`--loop-adapter`, [Looped Qwen3.8-27B](../looped-qwen.md)) is read and checked by the Qwen3.5 load
plan (`models/qwen3_5/load/loop.h`). With two or more passes, the text configuration's layers are the adapter's
visits (each core layer once per pass, then the coda). Each visit has its own KV or Gated DeltaNet state, so every
store, the prefix cache and Replay work per visit unchanged. The per-pass low-rank updates are a `LoraBinding` over
the visits, with each pass's gates folded into `B` before the BF16 rounding. The workspace entry, cross-pass mixers and
LoopCD-Hidden are Ops (`include/infernix/ops/loop.h`). Parameters own the entry and mixer operands, a depth schedule
for each request depth, and the depth variants' own sites (`execution/lora_parameters.h`: `prepare_loop`,
`prepare_lora`, which shares equal factor regions between visits and variants). A request runs one depth (its `loop_passes`). A forward's rows must share it
(`ProgramImpl::select_loop_depth`), so the Engine groups each decode and control round's rows by
`Program::round_group`. The groups take turns, so no group waits more than one round per other group. CUDA Graphs
replay only at the depth they were captured at (the default depth); other depths run eagerly. Prefix-cache keys mark
a shallower depth, and a thinking-off request under LoopCD, so their states never cross. A verification call wider
than 64 columns runs the loop Ops in 64-column slices, so a row's bytes do not depend on the round's other rows.

Each Program exclusively owns:

- the active sequences, committed prefix identity, execution ledger and backend state;
- the StateImage, KV history, prefix cache, source pins and reservations;
- prefill, ordinary/speculative decode, forced control and Replay;
- provisional model state and accepted-prefix commit/rollback;
- workspace, CUDA Graphs and the fixed model calls.

The Program provides concrete state and physical feasibility to the runtime through native contracts.
Request order, cache value and output publication are decided by the runtime and the Frontend.

### 2.5 Instance lifecycle and fixed execution

The Binder resolves the logical requirements of the selected features from the architecture/config,
and the Materializer establishes stable backing and uploads the raw bytes.
A ModelInstance holds the Model, const Parameters, Frontend and Program. The Planner queries the
requirements of every layer and backend, resolves capacity against the Device headroom left after the
weights are resident, and establishes the final layout.

Weights, State/KV backing, block-table matrices, workspace and CUDA Graph resources are established
before requests are accepted. At runtime only ownership, mappings, frontiers and replica placement
change. Each Program exclusively owns its mutable state and Device allocations; on destruction, the
Engine worker and pending device work finish first, then the Program, Frontend, Parameters and Model
are destroyed.

**EngineHost** (`include/infernix/engine.h`). A process that starts several Engines on one artifact
(the real-model tests) can start them on one host, which keeps what a start would otherwise redo:
Qwen3.8-Flash-Next's SSD expert tier, its page-locked RAM slots and the expert records they hold
(`runtime/expert_offload/host_slot_pool.h`). That is a handover, not sharing: while a Program runs,
the chunks it took are its own, and it gives them back when it ends, from its tier's destructor,
once nothing reads or writes a slot. Each chunk carries the key whose complete record each slot
holds by the tier's controller, which execution itself trusts. The next start's RAM plan counts the
idle chunks as free and pinnable. Its tier takes chunks of exactly the sizes it pins, and its
startup fill places the keys a fill without the host places, keeping a record already in a free
slot of its class and reading the others. That knowledge ends at the first round or RAM resize.
What the tier did not take is released before anything else is page-locked. The host also carries
the CPU expert team's settled rates, measured on a quiet machine, for each configuration (artifact,
workers, CPUs, arithmetic, records): a later start of the same configuration takes them instead of
settling them again. Everything else (the Model, the RAM plan, the VRAM expert cache and its warm
start, KV, prefix cache, the link and volume probes, graphs) is established per start as without
the host. On Dense8 a start spends about 7 s page-locking those slots, 11 s reading 51 GiB of
records and 4-8 s settling the CPU rates, of about 30-34 s.
For Inkling 2, the Qwen3.5 family's resident models (no offloaded experts, vision ladder, loop
adapter or MTP expert pool) and Qwen4 (no loop adapter) the host keeps the last Engine's immutable
Model, its weights in device memory (`runtime/engine/model_shelf.h`): the instance gives it back
when it ends, after its Program, and the next start whose key matches (architecture, device, every
file of the artifact and its companions' files by path, size and modification time, and the load
options that change the device weights: `models::LoadOptions`, on Inkling and Qwen3.5 without
`--lora` and `--ablate`, and on Inkling without the purpose when no drafter is bound) takes it
instead of reading and uploading the artifact (about 3 s of an 18-21 GiB model). An Inkling or
Qwen3.5 start reads its own adapter and sidecar into the Model (host data; their device factors are
the Parameters' own); a Qwen4 Model holds its sidecar, so `--ablate` stays in its key. Each start
builds its own Parameters, Program and frontend; its `LoadSummary` reports `weights_reused` and no
bytes read or uploaded. A Qwen4 start decides the experts' placement (`stream_experts`, the SSD
tier) from the free memory, so it plans with a kept Model of its key but for that placement counted
as free (its device weights, host objects and page-locked bytes, `ModelShelf::lease_offloaded`) and
takes it only when the plan chose the same placement: its RAM plan and expert cache are a fresh
start's. The lease holds the credited Model from the measurement to the take, so an
`EngineHost::release()` or another start in between is deferred to the lease's end instead of
freeing what the plan counted (candidates RX-320). Any start on the host whose key differs, or of another architecture, frees the kept Model
before it reads the device's free memory, so the device holds one model; Engine::plan and an Engine
not on the host read the free memory with a kept Model allocated (`EngineHost::release` first).

Mistral 5 Nano uses the same placement lease. The shelf keeps the
immutable trunk, including its converted weights and Tekken vocabulary.
The key records the resolved weight set, logit precision, exact or
reference arithmetic, expert activation choice, drafter, head, vision
placement and optional stripe. For LoRA the trunk owns the immutable
factor allocation. The key includes both PEFT files and a digest of
the configuration bytes the loader parsed. The binding maps checkpoint
positions to packed projection rows. Each adapted projection shares
its temporary space with a subsequent shrink and update of the rounded
output. The split GDP gate has its own destination. The adapter changes
the target used for verification and leaves the drafter's weights alone.
Generation without a drafter or vision
can hand those weights to scoring. A hit creates a fresh frontend,
Program, expert cache and tier service. No mutable sequence state,
graph or in-flight transfer survives the handover.

Model code maintains the finite call forms, cross-Op fusion and phase relationships. For example, when
Q/K are one Q4 parent and gate/V are one Q5 parent, the Attention projection uses two weight
parameters; when a complete FP8/NVFP4 parent stores Q/K/gate/V, a single weight entry point is used.
A View keeps the parent's geometry, planes and element ranges; shared objects are resident once and
every use site keeps its own Use.
Activation permissions are `A16Only={A16}`, `AllowA8={A16,A8}` and `AllowA4={A16,A8,A4}`; a fused call
takes the intersection of the relevant permissions. Three runtime policies narrow a permission and
are never stored: `A16ColumnInvariant` (one A16 schedule at every width, the exact route's decode),
`AllowA4Residual` (A16, or NVFP4 activations as a sum of residual NVFP4 terms, which a projection
permitted A4 may take under the `batched-a4-residual-decode` fast path) and `AllowA8Residual` (A16,
or FP8 activations as two E4M3 terms, which an FP8 input projection or gate/up permitted A8 may
take under `batched-a8-residual-decode`; output and down projections stay A16). Under `AllowA4Residual` an
NVFP4 head and Muse Glimmer 1.5's weight-only projections, whose Use is A16Only, take terms under a power-of-two scale. Under
`batched-a8-subset-decode` a chosen subset of the projections permitted A8 keeps one-term `AllowA8`
in wide rounds.

The reader, binder, native parameter preparation, capacity queries, warmup and execution each check
the contracts they consume. The executable scope is determined by the actual consumers. The
mathematical formula, the represented weight values and the implementation precision are interpreted
separately; numerical and state correctness of different quantization, batch, prefill or speculative
routes is verified against the [Op contract](op-development.md) and an independent oracle.

## 3. Request lifecycle

```mermaid
stateDiagram-v2
    [*] --> Waiting
    Waiting --> Materializing: initial bind
    Materializing --> Prefill
    Materializing --> Replay: re-execute accepted history
    Materializing --> ControlReady
    Prefill --> DecodeReady
    DecodeReady --> ControlReady
    ControlReady --> DecodeReady
    Replay --> Prefill
    Replay --> DecodeReady
    Replay --> ControlReady
    Prefill --> Pausing
    DecodeReady --> Pausing
    ControlReady --> Pausing
    Replay --> Pausing
    Pausing --> Paused
    Paused --> Materializing: resume bind
    Prefill --> ModelFinished
    DecodeReady --> ModelFinished
    ControlReady --> ModelFinished
    ModelFinished --> [*]: resource and output settlement
```

`Materializing` covers the source pins, any required transfers and destination installation; the
SequenceHandle is exposed only after the complete binding is adopted.
`ModelFinished` means the model has finished, but the Engine still holds the lane until finish/release
and the cache index update complete.
Cancellation and failure can enter a terminal state from the corresponding stable boundary.

### 3.1 Pause and resume

A pause is completed by the Program at a committed GPU boundary and returns an owning `ResumeState`
that keeps the input, accepted ledger and its execution splits, RNG and backend control state needed
to continue the request; the lane's device state is released. On resume the request binds from the
deepest cached state on its history and re-executes the missing history (Replay).

The Engine keeps the same request record, OutputSession, generation budget and published results.
When Replay rebuilds physical state it does not republish historical output or consume the user's
generation budget again.
A resume bind acquires a complete permit for "rebuild to the old frontier + the first real new unit",
and Native keeps the actual reservation across chunks.
At most one request is in this protected resume at a time; real new progress or a terminal state ends
the permit, after which other resumes are attempted; other requests that hold permits can still
execute.

Replay recomputes generated tokens as prefill, whose bits differ from their decode, so a request
that may not depend on the others (request invariance, the exact route's default) is never paused:
without the `preemption` fast path the Program's binding reserves the request's whole KV extent
(`RequestControl::held_extent`: prompt + output budget + one verify window, capped at the lane and
the pool) and every unit settles back to it, so no unit needs new pages and the Engine's reclaim
never chooses a victim. Admission waits for the extent instead. Without `free-cache-resume` the
Program likewise splits prefill and publishes and resumes cached state only on the prefill chunk
grid, and publishes no decode-computed endpoint ([numerical policy](model-quality.md#67-fast-path-registry)).
Inkling 2 pauses on every route: its replay recomputes the prompt on the prompt route and the reply with decode-route
calls of up to 16 positions, the bits each position first had, and its decode-route blocks and endpoints are cached
under keys only resumes ask for ([Inkling 2 design §7.5](inkling2_mini-design.md#75-preemption-and-replay)).

### 3.2 Outstanding capacity

After a successful submit, a request with nonzero output takes one outstanding slot, and a pause does
not return that slot. Release requires both:

```text
response_done       the worker has formed the final result or error
consumer_released   wait has finished, or the GenerationHandle was abandoned
```

The two can happen in either order; capacity is released exactly once. Abandoning a handle only sets
cancellation and `consumer_released`; the consumer thread does not call the Program.

### 3.3 Cached prefixes

A lane's state is writable; a cached snapshot is an immutable restore point that aligns State, Main
KV, the selected backend KV and the metadata needed to continue execution at its position. Cached
prefixes are identified by content, so requests that share a prefix share its blocks and snapshots
without session keys; the [hybrid prefix cache](hybrid-prefix-cache-spec.md) defines where snapshots
are taken and what is kept.

## 4. Worker, resources and execution

Only the Engine worker modifies request runtime state, the Scheduler, the HybridResourceManager
and the Program. Ingress, consumers and transport interact through queues, atomic cancellation flags and
response events.

A worker cycle first advances context transactions and terminal states and processes
cancellation, ends a service turn that has served its slice, and while a turn is held under KV
pressure tries a complete resume of its owner if it is paused. It then acquires unit permits row by
row for resident requests (the turn's owner first, then a protected recovery, then decisions, then
original ticket order), uses the remaining headroom to try fresh admission when no turn is held, and
then executes the runnable control and decode work and one prefill/Replay chunk. A protected resume gets the chunk first; decode batches use the
actual `B`.

**Prefill order.** Among the other resident prefills and Replays, the chunk goes to the least remaining
prompt, aged (`Scheduler::next_prefill`): a lane's key is the prompt tokens it still prefills (a Replay
counts none: it resumes a request that already had its turn) minus half the tokens other lanes
prefilled while it waited; ties go to the rotation order after the last lane served. The lane closest to
its first token keeps the chunk, because its key falls by each token it prefills and a waiting lane's by
half of each, so prompts that arrive together reach their first tokens one after another (T, 2T, ... for
equal prompts of time T, where a rotation gave them all about N x T), and a short prompt beside a long one
goes first. A waiting lane outranks any newcomer once other lanes have prefilled twice its remaining
prompt, which bounds its wait. A prefilling or replaying decision goes ahead of this order unless a lane
that is not a decision has passed that bound (resource-scheduling §5.4). Only the order of chunks changes:
each request keeps its own chunk grid, so no output bit depends on it.

**Prefill groups.** Every family's Program can take several lanes in one prompt call
(`prefill_joins`, `advance_prefill_group`) and runs the permit's unit with companions: each other prefilling lane
whose next prompt unit the Program admits joins the permit's prompt call, on a unit
reservation of its own taken after the cycle's other rows'. A companion never reclaims, pauses or waits for
capacity, and none joins during a service turn or a hand-over; a Replay, the next-turn pass and a lane
waiting for its grammar never join. The lanes that complete sample together and commit as one pending
batch. Each lane's prefill time includes the whole call. Prompts finishing in one call reach their first
tokens together. `EngineOptions::prefill_groups` (`--prefill-groups off`) takes no
companions: one prompt a call.
- Inkling 2 admits a unit of any width, the call within the prefill chunk. Its prompt route computes every
  column from its own inputs, so each lane's bits are its unit alone's (the forward test's prompt lanes case),
  and a narrow call's time is mostly its fixed part, so the group's first tokens come about when one call's would.
- Qwen3.8-Flash-Next admits a lane whose unit ends its prompt (its last call, or its pair call with the
  generation opener's tap), the group within the static arena's 512 columns and below a streamed call's width,
  without MTP. Each lane's mixers run on its own columns and one MoE runs over all of them, so a layer's routed
  experts are staged, copied or CPU-served once for the group (Flash-Next design §19.3.57). Where no routed
  expert job takes its kernel by the call's width (W4A16, GGUF and block-FP8 experts) each lane's bits are its
  unit alone's on every route (`infernix_qwen4_prefill_group_real_test`); where some do (W4A4 experts,
  `expert-a4-residual`) groups form only with the request-coupling `prefill-groups` fast path (registered on
  QAD Dense8's configuration, model-quality 6.7). Each lane brings CPU-served misses of its own, so a joint call costs far more than one call: the group
  finishes sooner than its calls one after another and the last prompt's first token comes earlier, but the
  first prompts' come later than alone (§19.3.57).
- Qwen3.5 (resident models, text prompts, no MTP) admits a lane whose whole remaining prompt is one pass of the
  prefill chunk, an exact prefix-cache tap inside it only where the pass's pair window takes it (QK-02), the group
  within the prefill chunk. Each lane's mixer runs on its own columns with its own state (`TextContext::prefill_group`)
  and one MLP over all of them, so a short call's dense weights are read once for the group: one 64-column prompt
  call of the 27B took 0.54 of two 32-column calls (0.53 on the 35B-A3B). The MLP's dense kernels go by the call's
  width (`ops/linear.h`), so groups form only with the request-coupling `prefill-groups` fast path; the last layer
  runs untrimmed and one head samples every finishing lane. A pair window without room cuts that lane's pass at its
  tap, as alone, and the lane stays prefilling (`infernix_qwen3_5_prefill_group_real_test`).
- Mistral 5 Nano groups text requests with more than 128 uncached tokens on the `prefill-groups` path
  (automatic on Dense8 with INT8 KV and default activations). Units all stop at their own snapshot or all finish.
  A gate, an image or a prompt readout keeps a lane separate. Each lane retains its own mixer state, KV pages,
  history and expert arithmetic. The group must fit the current prompt workspace, including any loan from the
  expert cache. CPU-shared units can total at most 4,096 columns. With two lanes, one idle, the Program
  can also use that lane's image slot to keep an intermediate boundary of a single prefill unit. The
  original lane owns every KV page and both snapshots. See [Nano design §11](mistral5_nano-design.md#11-decoding-and-prefill).
- Muse Glimmer admits short prompts, and the short ends of prompts a cached prefix covers, at most 256 tokens a lane.
  Every column takes the kernels a decode round does, so its bits are the ones it has alone
  (`src/models/muse_glimmer/program/prompt_group.h`).

The Program's `reserve_units` atomically acquires the typed incremental demand of one call set; the
Engine calls it row by row to form the runnable subset. One row lacking resources does not stop other
permitted rows from executing. Ordinary unit settlement releases unused reservations and provisional
suffixes; a resume permit keeps the reservation still needed for the future rebuild and the first new
unit. Pressure can evict cached blocks or, in bounded service turns, pause resident requests for the
turn's owner; admission and fairness details are in the
[resource scheduling](resource-scheduling-and-context-cache.md#scheduling) document.

A resource transaction can interleave with execution of unaffected resident requests, but the
Program freezes dependencies on the same sequence, source/destination lease, block table and transfer
buffer. Only one context resource transaction exists at any time, and the mappings accessed by any GPU
unit stay stable until it completes.

With nothing to run, the worker also runs the next-turn prefill ([hybrid prefix cache](hybrid-prefix-cache-spec.md)
§7.9): once it has been idle for the quiet period, it prefills the latest finished reply's history,
rendered as the conversation's next request will render it, as an internal request with no consumer
and no outstanding capacity. A request submitted before it starts drops it; a waiting, paused,
binding or resident request cancels it, so it ends at its next unit boundary and delays a request by
at most one prefill unit. Its rendering, tokenization and output session are prepared on a thread of
their own, never on the worker. It is idle-only internal work, not a priority class.

Admission checks start a bounded scan on events such as the wait queue, capacity release and resource
transaction completion. Ordinary decode progress by itself does not restart a failed admission scan.
While admitted requests contend for capacity, fresh admission waits and only the turn's owner pauses
residents. Ordinary active requests do not reserve the whole remaining generation length.

## 5. Commit and publication

### 5.1 Context transactions

Bind and Pause use the same transaction driver:

```text
select the operation and source
  -> Program pins the source and acquires the destination reservation
  -> stepwise transfers and completion checks
  -> publish the complete physical result
  -> Engine adopts the result
```

The Program holds physical ownership during the transaction and returns the new sequence or the pause
state. The source remains valid until the required data has been copied and verified; abort cleans
up reservations and transfers and does not publish an incomplete destination. Evictions that
completed safely are kept, and the result must match the final actual occupancy.

No lane is released while a transaction is open. Qwen3.5's bindings and pauses complete in their first poll,
before terminal requests settle, so its finished requests never wait for one. A Flash-Next vision binding encodes
over several cycles; a request that finishes meanwhile is completed at once (`finish_held`: its usage fields and
its prefix publication, which are a terminal lane's endpoint capture and block writes, as a prefill tap of another
lane makes during the transaction) and its lane is released at the first cycle after the transaction
(`release_finished`). The publication follows the cache's rules at that moment: the binding's pinned source is not
evictable room, so under Host-tier pressure an endpoint can be refused that a later finish would have kept.

The other families encode a prompt's images with its prefill, on the compute stream. While another lane writes, a prefill
unit whose call would encode one is a step of that encode alone: it reports no tokens, and the lanes' rounds go in between.
Muse Glimmer and Inkling 2 keep the tower's buffers and one image's rows (`models/encoded_runs.h`: a run in steps is
finished before another takes the buffers, and rows a prompt has not read yet move to host memory), Mistral 5 Nano a cell
store a lane. On Mistral 5 Nano and the Qwen3.5 family the tower works in the rounds' own workspace, so its residual rows
wait in host memory between steps. The rows are the same bits as those of an encode in one go.

### 5.2 Model unit transactions

Prefill finalization, decode and control can produce a move-only `PendingBatch` containing the frozen
sequence membership, provisional tokens, each row's produced extent and accepted-prefix execution
metadata.
The Engine forms each row's decision using the Frontend preview, then calls `Program::commit` or
`abort_pending` once. The Program commits or rolls back the corresponding Main/backend KV, recurrent
state, RNG and speculative state.

The recurrent fold of a speculative round is enqueued onto the Program stream inside commit and returns
without waiting for the device to finish: the decode, snapshot, transfer and prefill work that later
reads or writes that state is ordered after it on the same stream, and the host does not read the
fold's result. Only a terminal DFlash row that appends context through the pinned ingress synchronizes
inside commit, because the next round's submission overwrites that ingress.
A device error in the fold is reported as an execution failure at the next synchronization.

Non-cancelled rows satisfy:

```text
1 <= accepted_tokens <= produced_tokens
nonterminal -> accepted_tokens == produced_tokens
terminal    -> accepted_tokens may be a produced prefix
```

Cancelled rows use zero accepted tokens. A row the Program reports as failed
(`PendingBatch::row_failure`: a grammar dead end, or logits without a finite selection, whose tokens
are placeholders) also commits zero tokens: the commit releases it as `FailedReleased` and the Engine
fails only its request. The whole PendingBatch must be consumed; pending state cannot be abandoned row
by row.

### 5.3 Output order

```text
Frontend preview
  -> Program commits accepted model state and prefix execution provenance
  -> generation budget and scheduling accounting
  -> OutputSession commits the preview
  -> publish output events
```

The Frontend's boundary metadata describes only relative positions within the accepted span; the
Engine validates the range and carries it with the row. The Program converts it to absolute positions
from the base frontier and commits it atomically with the accepted tokens, State/KV and prefix digest.
When the Program commit fails, the OutputSession preview is not committed either.

Forced control uses the same commit mechanism; the tokens are provided by the Frontend, and it neither
calls the sampler nor advances the sampling RNG.
Once initial admission is established, `GenerationStart` is published once before any output delta; a
preemption resume does not publish it again.
The final response waits for terminal resources and the cache's publication to complete.

## 6. Finish, cancellation and failure

On successful finish, the Program publishes the lane's blocks and endpoint snapshot into the prefix
cache and releases the sequence; then the Engine releases the lane and completes the response.

Cancellation takes effect at a worker boundary: a Waiting request ends directly; a request that is
binding or transferring first settles/aborts its transaction; a resident request aborts after its GPU
unit is stable; a paused request releases its ResumeState. Cancellation does
not rewrite in-flight mappings, and committed output is not rolled back.

Queue timeout, overload, input over limit and an unrepresentable request are request-level
rejections. So is a binding the Program refuses with its own error (`BindingReservation::refusal`,
`capacity_possible` false): the Engine fails that request alone at admission and keeps serving.
Qwen3.8-Flash-Next lends a media prompt's Vision window from its expert frames as part of the
binding's reservation, after the KV: a window other lanes' leases or KV leave no room for defers the
request (no pages short, the next release re-runs admission); one that does not fit with every other
lane idle is refused as `MediaBudgetExceeded`. A Program step that fails inside a binding would fail
the Engine (below), so no binding resource is taken there.

A row whose logits went non-finite (`PendingRowFailure::NonFiniteLogits`) fails its request alone;
since its state may be non-finite too, the Program's release of that lane withdraws the prefix-cache
blocks and snapshots the request published past its resume point, with anything later requests
built on them ([hybrid prefix cache](hybrid-prefix-cache-spec.md) §7.8), in both model families.

Handle generation/owner errors, PendingBatch membership errors, a physical mutation that
cannot stably commit/abort, and broken integrity or adoption invariants fail the Engine. Cleanup first
ends pending context and model transactions, then releases resident/paused resources and the cache,
and finally completes every response. Internal state corruption must not be interpreted as a cache
miss.

Three classes of execution failure are recoverable. `runtime::RecoverableExecutionError`, which a
Program raises after a stable boundary when a unit's inputs were unavailable rather than its state
corrupted (Qwen3.8-Flash-Next: an expert record that could not be read, or a host expert service that
missed its heartbeat); the Engine raises it itself for the capacity contract error
([resource scheduling](resource-scheduling-and-context-cache.md) §3), which fires before the unit
runs. And `DeviceMemoryExhausted` (`core/device.h`, fix sweep FS-01): a CUDA call that found no device
memory (`cudaErrorMemoryAllocation`: an allocation, a kernel's first launch, which loads its module
lazily, or a synchronization the driver could not page the work in for), which `CUDA_CHECK` throws
wherever the call is, so in the middle of a unit. That error is not sticky: the Engine first waits
for the device's enqueued work (`settle_after_memory_exhausted`) and aborts if the device then reports
any other error. Work enqueued before the call that reports the shortage may never have run (a wait can be the
first to say so: work counts as done behind a `CUDA_CHECK`ed wait or `event_state`, never behind a bare `cudaEventQuery`), and an
operation between the call and the last good one may have stopped half way. So
`Program::recover_after_failure` gets the cause and does its steps in the one order of `runtime/contract/recovery.h` (open the
gates, forget the loans, wait, release the requests, forget the rounds, reset the services, rebuild the stores; a family that lacks a
step does not compile): after `RecoveryCause::MemoryShortage` a Program keeps nothing beside its
weights. It releases its lanes without endpoints, empties the prefix cache, fills the expert cache again from
its ranking (`ExpertResidency::rebuild`) and the drafter's expert pool from its first experts, and ends every frame
loan (`forget_loans`: a holder that gives one back later only clears it). An expert-cache operation that an exception
ended half way marks the cache (`half_changed`), and the next operation raises the shortage again, so a caller
that had to drop the first one (a release, an idle resize) hides nothing. A shortage in an idle Engine's own
work (a resize, the periodic save) recovers the same way and never stops the Engine, however often it
repeats. And `ArenaExhausted` (`core/arena.h`): a workspace arena too small for an allocation,
which is a planning defect (GitHub #115: a plan that missed a trimmed layer's allocations) and is raised
wherever the allocation is, also in the middle of a unit. The arena refuses before anything is written past
it, so only the unit's own lanes hold its partial work; `rethrow_with_context` keeps its kind, and the
Engine settles the device as for an out-of-memory error, then recovers. Its requests fail with an internal
error, not a retryable shortage: the same call shape overflows again until the plan is fixed. `PlanExceeded`
(`core/plan_exceeded.h`) is the same defect found by a check on the host: a unit wider or longer than a table, a buffer or its
reserved KV pages, thrown before anything is written past them and handled alike. Every such check asks `within_plan`, which a
test can make answer no; a broken ownership or a wrong state is not one and still ends the Engine. For all four,
the Engine fails the requests holding lanes, the paused requests and a
binding, restore or pause in flight (a paused request's suspended state is released first, as for a
cancellation), the Program releases the lanes and aborts its context transaction, and queued requests
keep waiting; an out-of-memory failure reaches its requests as `RequestErrorKind::Unavailable`.
Qwen3.8-Flash-Next releases the lanes without publishing anything and empties a prefix cache an expert
fault may have published into. Qwen3.5's execution paths clear a failed unit's lanes as they unwind
(`clear_execution_failure_lanes`: pending taps dropped, no endpoint), and its recovery releases the
others as `abort` does and, after any failure but a shortage or an expert fault, keeps its cache; it refuses while a
pending batch exists. The eighth such
recovery with no successful unit since the first, or a Program that refuses, fails everything instead.
An `ArenaExhausted` recovery counts toward the eight only when it failed no request: it belongs to the call
shape of the request that met it, so a client's retries of that request fail as often as they come with no
other unit succeeding between them, while each consumes a request and cannot repeat on its own; one that
consumes none (work no request owns) can, and still counts.
The no-progress watch's heal (YJ-02) uses the same recovery without a binding in flight, which it
leaves as it is and tries again after another interval (it was tried once and never again). A service or read thread that has itself stopped makes every later unit fail, so the
Program reports that as an ordinary (fatal) error with its cause. Every other CUDA error is never
recoverable: the context state is unknown, and `CUDA_CHECK` aborts. Startup turns an out-of-memory
error into a failed start (a CUDA Graph's, `GraphMemoryExhausted`, first retries with a smaller
automatic KV capacity).

Release and cleanup paths are `noexcept`, and a broken ownership invariant or a throw inside one of
them (a page, extent or reference that a release finds missing, a release that a destructor or abort
cannot report) calls `std::terminate()` rather than continue with ownership it cannot trust. These
sites are fail-fast by design and are not candidates for recovery; `grep -rn "std::terminate()" src`
lists them. A shortage of GPU memory breaks no invariant: a release that meets one waits on the host where it could
not order the streams, finishes, and hands the error to the Engine (`FinishResult::device_error`).

## 7. Physical execution and CUDA Graphs

The startup planner establishes State/KV, workspace and Graph resources from the per-layer Parameters,
Uses and device capacity that execution itself uses. Mutually exclusive sequential scratch takes the
peak; data that lives across phases is kept until its last consumer: the Vision handoff is kept until
Text/the selected MTP finish consuming it, and speculative features and verify records are kept until
the commit boundary.

Growing KV uses shared typed paged pools, with physical pages separated from the logical token
frontier. All reservations, mapping updates, COW and cache publication complete at a stable GPU
boundary. Consumers receive only non-owning typed views.

CUDA Graphs are built per legal exact-`B` topology; page IDs, request identity and state selectors are
inputs, not graph keys. Ops own Graph update compatibility within their declared execution scope, and
the Program captures complete units and validates same-kind updates at startup.
A speculative unit runs as two Graphs, Forward and Finish: the CPU prepares the constraint masks
between them, overlapping the target forward, and both share one resource reservation and commit
boundary.
The graph reserve can cover individual prompt calls even with several resident lanes.
These calls keep their normal input staging, page maps and cache publication. The resident
Qwen4 DFlash2 program can wait for the last restore and copy events and replay a final call
on lane zero, whose GDN convolution and recurrent buffers are bound at capture. It covers
16 to 56 columns through position 4095, limited by the available chunk and static buffers.
Single-lane verification with two to eight columns can use a tighter attention bound within
the first 1024 positions. A verification crossing that limit uses its full-context graph.

Muse reads the active lane from the staged call words. For a prompt including a proposed
three-token header it can replay 13 to 16 columns within the first 512 positions without
splitting attention, or 17 to 32 columns within the first 384 positions.

Automatic Nano can replay one column or 8 to 24 columns within the first 2048 positions.
A single column can finish a repeated prompt after a pre-final snapshot hit. For a snapshot
inside the call, Nano can replay 20 to 40 columns as two segments with a separate recurrent
state for the last column. Only the first lane can use the fixed state views in these graphs.
Embeddings and MTP history stay outside the graph. Grouped prompts use their own path.
Calls with other shapes or incompatible temporary views keep their ordinary execution.

On a two-lane Nano server with automatic MTP, each row of a one-draft verification
can replay its own history update when both tokens commit. The verification's page
mapping still names the anchor. The graph stores the target hidden state paired with
the successor embedding there, then the program saves the last hidden state to the
physical lane. A rejected draft, cancellation or history copy never takes this shortcut.

Length buckets bound the resource scope; the Program does not duplicate the dispatch boundaries of
the Attention Op's private kernels.

Source ordering uses the transfer and prefill costs corresponding to the hardware and actual bindings;
defaults are used for configurations without a matching measurement.
The actual reservations and stores determine physical feasibility.

Serve warmup uses the public Engine but disables the request-level context cache; afterwards it leaves
no cached prefix that external requests could hit.

## 8. Core invariants and implementation locations

1. The Engine worker is the only executor of request runtime state and physical mutation.
2. The Scheduler decides order, the Program's prefix index decides retention, and the Program
   decides physical feasibility and state operations.
3. A unit acquires a complete permit before executing; a resume permit is kept across chunks until
   real new progress, and resources and mappings are stable during execution.
4. A cached snapshot must correspond to complete State/KV coverage from one actual execution.
5. Pausing preserves request semantics and published output; resuming does not repeat output or
   generation accounting.
6. Output can be published only after its PendingBatch is fully consumed; a request keeps resource
   ownership until terminal settlement.
7. Every request, resource transaction and model transaction has exactly one terminal state.

| Responsibility | Main location |
|---|---|
| Public Engine facade | `include/infernix/engine.h`, `src/runtime/engine/engine.cpp` |
| Request lifecycle, scheduling and observation | `src/runtime/engine/engine_core.h`, `request_record.h`, `scheduler.h`, `engine_metrics.inl`, `next_turn_prefill.inl` |
| The model families the Engine runs | `src/runtime/engine/model_families.*` (one list: start, plan and dispatch), `include/infernix/model_kinds.h` (what the front ends know of each kind) |
| Instance construction | each family's own start-up sequence: `src/runtime/engine/model_instance.*` (Qwen3.5 family), `qwen4_instance.*`, `inkling2_instance.*`, `mistral5_instance.*`, `muse_glimmer_instance.*`; the steps they share as plain functions, no base class: `instance_common.*` (companion search, prefix-cache signature and restore record, load summary, shared refusals and reports), `engine_plan.*`, `expert_memory.*`, `kv_capacity.*`, `model_shelf.*` |
| Engine connection to the prefix cache | `src/runtime/engine/context_cache/` |
| Model-agnostic prefix index, tap planner and cost model | `src/runtime/prefix_cache/` |
| The paged prefix cache of Inkling 2, Mistral 5 Nano and Muse Glimmer: its store, a lane's use of it (sources, blocks, snapshots, release), and withdrawals and the cache file | `src/runtime/prefix_cache/paged_cache.*`, `lane_cache.*`, `cache_ledger.*`. Qwen3.5 and Qwen4 keep stores of their own in `program/prefix/` |
| Model-agnostic speculative policies and sources (the block drafters' calibrated draft length; the n-gram archive, proposer and tree) | `src/runtime/speculative/` |
| Public request, execution and resource contracts | `src/runtime/contract/`; `program_features.h` is each family's word on every feature it may leave out |
| The Engine's public types | `include/infernix/types.h`, whose parts are `include/infernix/types/*.h`: a header inside the engine includes the parts it uses |
| Model config, binding and read-only data | each family's `config.*`, `load/` and `model.*` in `src/models/<family>` (`qwen3_5`, `qwen4`, `inkling2`, `mistral5`, `muse_glimmer`) |
| Native parameters and fixed model calls | the family's `execution/` |
| Program planning, stores, context and model transactions | the family's `program/` |
| Frontend and model state layout | the family's `frontend/`, and `state/` where it has one |
| What the frontends share | `src/models/*.h`: published output and stop strings (`published_output.*`), a turn's matcher (`turn_grammar.*`), tool choice and marker grammars (`tool_policy.*`), the types of a tool's parameters (`tool_parameter_types.*`), the reasoning-loop guard (`reasoning_loop.*`), the media cache |
| Tensors, arenas, graphs, physical KV and raw transfers | `src/core/` |
| Generic artifact framing and materialization | `src/artifact/` |
| Closed compute and state-transition Ops | `src/ops/`, `include/infernix/ops/` |
| Input conversion, media acquisition and the HTTP Gateway | `src/product/`, `src/media/decode/`, `src/serve/` |
| Converter and Python container tools | `tools/convert/`, `tools/artifact/` |

### Source layering

`tools/source_rules/check_source_rules.py` (CTest `infernix_source_rules_check`) keeps the include
structure that the table above describes:

- An area (`src/<area>`, and `include/infernix` as `include`) includes only the areas its `LAYERS`
  entry lists. `core` sits under everything; `ops` includes only `core` and the public headers;
  `runtime` and `models` may use `artifact`, `core` and `ops`; `product`, `serve` and `launcher`
  never include `runtime` or `models` (they reach a model through the public Engine).
- In `src/runtime`, only the Engine's model instances (`src/runtime/engine`) include model
  headers.
- A model family (a directory of `src/models` with a `program/`) includes another family only where
  `tools/source_rules/source_rules_allowlist.json` lists that include with its reason. The list may
  only shrink: an entry whose include is gone fails the check until it is removed. Code that two
  families share and that needs nothing family-specific moves to a shared area instead (the n-gram
  sources to `src/runtime/speculative`, the BPE tokenizer to `src/text`). Shared model code
  (`src/models/*.h`, `src/models/ablate`, the DFlash2 drafter's backbone `src/models/dflash2`)
  includes no family.
- Every `INFERNIX_TMP_*` name in `src` and `include` is registered in
  `src/core/temporary_switches.cpp` with the date it reached main, and nothing else reads one from
  the environment. `check_source_rules.py switches` lists them oldest first.

A new area edge is an architecture change: change `LAYERS` and this section together.

The public C++ interface serves in-repository applications; Infernix does not install or export a C++
SDK. The v3 container (`.infernix`, or `.ninfer` from NInfer) is the only C++ product artifact; the
CLI, server and inference benchmarks all go through the public Engine, and the converter provides no Python model-inference path.
