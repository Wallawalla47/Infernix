# Hybrid prefix cache: design and decisions

The hybrid prefix cache (HPC) is Infernix's prefix cache for every supported artifact. It reuses
prompt prefixes through content-addressed 64-token KV blocks and sparse recurrent-state snapshots,
kept on the Device, in one pinned Host tier and, opt-in, in an SSD tier below it (§5.7). It replaced the original continuation/checkpoint
cache, which was removed on 2026-10-09; throughout this document "Legacy" names that removed
design, kept only where it explains a decision or a measurement. Scheduling, permits, preemption
and Replay recovery are in [Resource scheduling](resource-scheduling-and-context-cache.md).

This document is the authority for the prefix cache. §0–§11 describe the design as implemented,
marking the parts of the original design that were not built; §12–§15 cover optional features,
tests, configuration and risks; the [decision record](#16-decision-record) (§16) lists the decisions
taken while building and operating it, with the measurements behind them and the alternatives that
were tried and reverted.

Scope: prefix reuse, snapshot retention and cache pressure for
`Qwen3_5ForCausalLM` / `Qwen3_5MoeForCausalLM` on one RTX 5090 (`sm_120a`), with
`max_concurrency` 1..8, every KV profile (BF16, INT8-G64, FP8-E4M3FN-row256, NVFP4-G16, K8V4, K4V2),
and every speculative backend (none, MTP, DFlash, DFlash2). `Qwen4ExpForCausalLM`
(Qwen3.8-Flash-Next) has its own binding of the same index and frontend keys (§17).

Configuration rules:

- `--host-context-mib` sizes the Host slab pool. `--no-prefix-reuse` disables the cache: every
  request starts from the root on the same Engine core, with no Device snapshot slots and no Host
  tier; it is rejected with `--host-context-mib` and with every cache option.
- The cache plugs into the active-execution machinery: the Engine core and scheduler, incremental
  unit reservation, preemption and Replay recovery, the binding transaction,
  `LogicalKVPageStore`, `KVAddressSpaceStore`, execution rows, the `StateImageStore` images and the
  prefill/decode/speculative paths. It owns admission-source selection, retention, taps and cache
  eviction. Tree nodes hold non-writer references to logical pages; an admitted request maps those
  pages through the page-prefix fork (§6.4).

---

## Status

The cache configures itself: the only capacity a deployment may choose is `--host-context-mib`
(default `auto`: all the RAM the model's plan, experts and n-gram table first, leaves beyond
`--ram-free-mib`, within the page-lock room, at least 1 GiB; 0 = Device only; Qwen3.8-Flash-Next: must
be positive, §17); every other value is derived from the rest of the configuration (§14.2).

| area | state |
|---|---|
| §5 index, §9 eviction (device LRU, host superseded-first then GDSF, dead KV), §7.1 tap planner | implemented; host-only unit tests (`infernix_prefix_cache_index_test`) |
| §9.3 supersession, Inkling 2's binding | implemented 2026-12-02 as Qwen4's (§17: a request's first capture supersedes the snapshot it resumed from); before it the binding superseded nothing and a full Host tier evicted conversations' newest state ([Inkling design](inkling2_mini-design.md#74-prefix-cache) §7.4, measured there); `infernix_inkling2_prefix_cache_real_test` case 15 |
| §5.4 automatic Device sizing | implemented: with the cache enabled the Main pool is not clamped to `C·L`, and `infernix-serve` defaults `--kv-capacity` to `auto`, so free VRAM becomes Device block cache |
| §5.4 unified Host slab pool | implemented: KV blocks, snapshot images (split over slabs) and snapshot tails share one pinned pool; GDSF and the dead-KV sweep decide the split at run time |
| §6 admission as the Engine's binding transaction | implemented: staging reserves the first unit's Device pages and the state slot, Host restores run on a dedicated restore stream, and completion forks the lane at once; its Device work queues behind the copies it reads, layer by layer (§6.4, §6.5, §12.1). Later units reserve incrementally; preemption recovers by Replay (§9.5) |
| §6.6 prefetching for waiting requests | implemented: the first two queued requests' Host-only path blocks are copied into spare Device cache while they wait; paused requests are not prefetched for (measured to thrash, §16.14) |
| §9.6 queue holds | implemented (default on, `--no-queue-holds`): waiting requests' resume snapshots and paths are evicted last, the back of the queue first; host-only unit tests. End-to-end effect not yet measured |
| §7.1 taps | implemented: exact taps (explicit, generation opener, structural) split the chunk; flexible taps (prompt tail, ladder) are realized at chunk boundaries at no extra forward pass |
| §7.4 tap publication | implemented: deferred until the anchoring blocks commit (a frontier inside a block, or an MTP backend one token behind); exact-frontier tails are copied into cache-owned pages |
| §7.6 block publication, write-through | implemented: blocks join the tree at every commit; a lane's blocks are written to Host when a tap covering them publishes (Qwen3.5) or is taken (Qwen3.8-Flash-Next), and its release writes only the blocks past its last tap (§16.13) |
| §7.7 endpoint snapshots at finish and consistent abort | implemented |
| §7.9 next-turn prefill | implemented 2026-10-27 (`--cache-next-turn-ms`; default on for Qwen3.5 and, since 2026-11-26, Inkling 2 (every route: its prompt route's bits do not depend on where a call starts; `infernix_inkling2_prefix_cache_real_test` case 14), off for Qwen3.8-Flash-Next and refused on its reproducible route, off for Mistral 5 Nano, where it has not been timed, and for Muse Glimmer 1.5, where it gained nothing): host tests pass; real scenarios `next-turn` / `next-turn-reproducible` (27B) pass; Flash-Next's reproducible resume from the pass was not exact, and its reproducible route keeps no tap where a lane ends (§7.9); the agentic replay A/B is outstanding |
| §6.2 cost model | implemented: the Engine's context-cost coefficients (prefill and Host-to-Device transfer) rank sources and value snapshots |
| §5.5 persistence across restarts | implemented (opt-in `--prefix-cache-file`) |
| §5.7 SSD tier | implemented 2026-11-06 (opt-in `--ssd-context-gib` with `--ssd-context-dir`), both bindings; the write policy 2026-11-07 (fate counters, Qwen4's ring left out, the image codec, `--ssd-context-gib-per-hour`): host-only unit tests (index write-back, demotion, promotion, SSD eviction order, partial and packed copies, a randomized stress with invariant checks), `infernix_ssd_tier_test` (bytes through a real scratch file, the codec's exactness, packed and partial copies, the write budget), `infernix_direct_scratch_file_test`, real scenarios `ssd-restore`/`ssd-restore-mtp` (27B) and `--ssd` (Flash-Next, also with DFlash2), timing `--ssd-scale` (§16.9); Inkling 2's binding 2026-11-23 (`infernix_inkling2_prefix_cache_real_test`'s SSD case; not timed) |
| §12.2 in-flight prefix coalescing | implemented: requests sharing a new prefix with a lane still prefilling wait for its snapshot at the divergence instead of prefilling the prefix again |
| §7.2–§7.3 zero-split GDN state tap and phase alignment | not implemented as specified: an exact tap costs one prefill split (about 15 ms per turn on 27B); flexible taps avoid it, and requests resuming from an endpoint skip the opener tap (§7.1: Qwen3.5, and Qwen4 with resident experts). The generation opener's tap, in a prompt's last pass, is taken without the split: the Qwen3.5 binding's pair window (§7.10, 2026-11-17) and the Qwen4 binding's pair call (Flash-Next design §19.3.56) |
| §11.2 KV transfer Op | copy-engine path only: a restore enqueues one copy per block and plane as one `cudaMemcpyBatchAsync` per model layer; write-through moves runs of consecutive pages and slabs as one `cudaMemcpy2DAsync` per plane |
| §6.3 persistent backfill proof | not issued: a blocked FIFO head is never overtaken (a proof with a growth reserve was tried and reverted, §16.3) |
| §12 optional features other than 12.1 and 12.2, §13.2 Op qualification | not implemented |
| §5.6 Host state precision, §9.7 tool-call holds | implemented 2026-10-12 with branch-point taps and pause snapshots, measured by agentic A/B (§16.8); tool-call holds on by default (30 s) since 2026-10-13, in every family since 2026-12-23 (measured on Qwen3.5 alone), packed Host state an option (default `fp32`), branch-point taps and pause snapshots removed; pause snapshots back since 2026-11-14 with ledger resumes (§16.10). An Op test for the state codec, a state-image test, option tests and a `cache-replay` preemption real scenario |
| §13.3 real-artifact scenarios | `infernix_qwen3_5_hybrid_prefix_real_test`: Host vs Device restore exactness (with and without MTP), generation-opener and system-block reuse, Device-only mode, protocol cache hints, Vision, persistence across a restart, cancellation mid-prefill (with and without DFlash2); `INFERNIX_HYBRID_KV_DTYPE` runs them for every KV storage (bf16, int8, fp8, nvfp4, k8v4 pass). `infernix_qwen3_5_prefix_real_test`, `infernix_ngram_concurrent_real` and the other real tests run on the cache as well |

## 0. Summary

| | Legacy (removed) | Hybrid |
|---|---|---|
| Unit of reuse | owner/checkpoint (private continuation, shared prefix, 5 checkpoint kinds) | content-addressed 64-token KV block + sparse state snapshot |
| Identity | per-owner token ledgers, session index, shortlist keys, markers | exact token path in one radix tree (hash only for lookup) |
| KV sharing across sessions | only through an optional shared-prefix publication that must beat a private baseline | unconditional: identical blocks are one physical page |
| State checkpoint capture | prefill chunk split at the frontier + copy | a copy of the committed state at a chunk boundary; only exact taps (client breakpoints, generation opener, structural boundaries) split a chunk (§7.1) |
| Admission | bounded heuristic search over complete targets; up to 250 ms planning allowance per admission boundary | O(prompt blocks) lookup + arithmetic capacity check, no search |
| Pressure | monotone degradation graph, joint post-state projection, ordered stage peaks, one global transaction | independent eviction per tier: device LRU and host GDSF (GreedyDual-Size-Frequency) |
| Host tier | variable-extent arena with allocator geometry and a separate StateImage slot count | one pinned slab pool; KV blocks and snapshots share it with no fixed split between them |
| Device ↔ host | demote on pressure (copy before release) | asynchronous write-through as a lane's taps publish, and of the rest when it releases its blocks; device eviction never copies |
| Code | ≈25 k lines in `runtime/engine/context_cache`, `program/{planning,transactions,storage}`, host arena, resource contracts | ≈6.1 k lines in `runtime/prefix_cache`, `program/prefix` and the Engine's `HybridResourceManager`, plus ≈1.8 k lines of integration |

What the design changes for users:

- **More reuse.** Every committed full block of every request becomes reusable, including
  cancelled and partially prefilled requests. Snapshots are deduplicated by content, so one
  snapshot serves every session that shares its prefix. Tap density is limited only by host memory,
  not by per-continuation anchor counts or catalog slots.
- **Lower TTFT.** No planning search. Host restores never hold an admission: they overlap the
  restored request's first prefill pass layer by layer while other lanes keep decoding (§6.5).
  Only exact taps split a prefill chunk, and the template's rewrite frontiers no longer do.
- **Throughput unchanged.** Kernels, page layout, block tables and CUDA Graph keys are unchanged.
  A flexible tap costs one Device copy of the state image (about 0.25 ms) at a chunk boundary.
  Cold prefill and decode match Legacy at the same pool size (§16.1).
- **Better memory efficiency.** Shared prefixes are stored once. KV that no snapshot can reach
  ("dead KV") is reclaimed first. The host pool has no fragmentation and no split between KV and
  state.

---

## 1. Why it replaced the original design

Evidence is taken from the Legacy sources and documents.

1. **Ownership instead of content.** Reuse depends on which *owner* holds a checkpoint: private
   continuation, shared prefix, SessionIndex binding, or one of five checkpoint kinds
   (`SessionEndpoint`, `TurnClosure`, `ResponseReplay`, `LongAnchor`, `SharedStablePrefix`). It is
   also bounded by catalog slots (`max_private_continuations`, `max_shared_prefixes`,
   `max_long_anchors_per_continuation`). Two sessions with the same 30 k-token system+tools prefix
   share KV only if a shared prefix was published. Publication must be *strictly better than the
   private-only baseline* (resource-scheduling §7.2, §8.3).
2. **Planning cost on the critical path.** Materialization runs a bounded heuristic search over
   complete pressure targets. The Program projects joint post-states, stage peaks and Host
   allocator geometry for each target (§7.3–§8.7). Every admission boundary has a 250 ms
   planning allowance. That time sits directly in TTFT for the head request and
   stalls the worker for everyone else.
3. **Split chunks.** A checkpoint at an arbitrary frontier splits a prefill chunk (`text.cpp`
   `prefill_split_frontier_`), producing a short, inefficient chunk. `rewrite_execution_frontiers`
   adds more splits so replay matches the original decomposition.
4. **Host fragmentation and partitioning.** Host KV is a variable-extent arena whose feasibility
   depends on extent geometry, not free bytes (paged-kv §5.3). Host StateImages are a separate
   slot count. `--host-cache-mib` resolves a *static* split between them at startup.
5. **Fragility.** Correctness depends on invariants spread across the ResourceManager and Program
   boundary: capability generations, resource revisions, owner edges, claims, seal windows,
   borrowed-read ownership, and absolute ResourceResult adoption. Recent fix history
   (planning races, shared catalog saturation, lease reclaim) shows the maintenance cost.
6. **Size.** About 25 k lines: `context_cache/` 7.0 k, `planning/` pressure/recovery/request 6.6 k,
   `transactions/` 4.5 k, `storage/` 5.2 k, Host arena + prefix identity + resource contracts
   1.8 k.

The fundamental constraint does not change. Qwen3.5 is hybrid: 48/64 (27B) or 30/40 (35B-A3B)
layers are Gated DeltaNet with a recurrent state that cannot be rolled back. A prefix is therefore
reusable only at a position where the complete recurrent state exists. HPC keeps that rule and
builds everything else around making such states **cheap to create, cheap to store, and exactly
addressable**.

---

## 2. Prior art used

| Source | Idea adopted |
|---|---|
| vLLM automatic prefix caching | Full blocks keyed by (parent, tokens, extra keys). Reference-counted. Freed blocks go to an LRU queue in reverse order, so tail blocks are evicted first. Evictable blocks count as free capacity. |
| vLLM hybrid/Mamba prefix caching | Recurrent state is cached only at block-aligned positions. A hit is the deepest aligned position that has state. |
| SGLang RadixAttention / MambaRadixCache | Radix tree over token blocks. Recurrent-state entries attach to tree nodes with their own eviction. Leaf-first eviction. |
| SGLang HiCache | Host tier with write-through, batched or kernel-based non-contiguous transfers, and layer-ordered loading. |
| llama.cpp context checkpoints | A few full-state checkpoints per sequence for recurrent/SWA models. |
| LMCache | Layer-wise pipelined KV loading overlapped with compute. |
| GreedyDual-Size-Frequency (Cherkasova, 1998) | Size- and cost-aware eviction with O(1) aging via an inflation value `L`. |

Infernix-specific additions in the design (1 and 2 are not implemented, §7.2):

1. The GDN **state tap**: chunked GDN already produces the state at every 64-token intra-chunk
   boundary, so exposing it costs one extra state write.
2. **Phase alignment** by identity-transition padding, so taps land on absolute page boundaries.
3. One pinned **slab pool** for both KV and state.
4. **Dead-KV** accounting: KV that no snapshot can reach has zero reuse value.

---

## 3. Model facts that size the design

### 3.1 KV bytes

Per token, all full-attention layers, K+V including scales (from paged-kv §4.3):

| profile | per token/head | Qwen3.6/3.8-27B (16 FA × 4 KV heads) | page (64 tok) | 35B-A3B (10 × 2) | page |
|---|---:|---:|---:|---:|---:|
| BF16 | 1024 B | 64.0 KiB | 4.00 MiB | 20.0 KiB | 1.25 MiB |
| INT8-G64 | 528 B | 33.0 KiB | 2.06 MiB | 10.3 KiB | 0.64 MiB |
| FP8-row256 | 516 B | 32.3 KiB | 2.02 MiB | 10.1 KiB | 0.63 MiB |
| K8V4 | 402 B | 25.1 KiB | 1.57 MiB | 7.9 KiB | 0.49 MiB |
| NVFP4-G16 | 288 B | 18.0 KiB | 1.13 MiB | 5.6 KiB | 0.35 MiB |
| K4V2 | 196 B | 12.3 KiB | 0.77 MiB | 3.8 KiB | 0.24 MiB |

MTP adds one layer's worth of pages to the bundle (+1/16 for 27B). A DFlash draft with
full-attention layers adds its own BF16 pool. K4V2, NVFP4 and K8V4 also keep an exact recent-key window
in every StateImage (paged-kv §9.3): 1088 × KV heads × 536 B per attention layer on the Device, about
39.7 MB for 27B with MTP (17 layers × 4 heads), of which a Host image keeps the 833 rows a resume can
read, about 30.4 MB, so its checkpoint images are that much larger than the other profiles'.

### 3.2 State image

Fixed per-sequence state (qwen3_5-model "State and numerical boundaries", dflash "Backend storage"):

| component | 27B | 35B-A3B |
|---|---:|---:|
| GDN recurrent, FP32 `[128,128,Hv]` × GDN layers | 144 MiB | 60 MiB |
| conv history, `(2·16·128 + Hv·128)·3` BF16 × GDN layers | 2.81 MiB | 1.41 MiB |
| continuation hidden | 10 KiB | 4 KiB |
| DFlash2 local rings (official config) | 40 MiB | config-derived |
| **total (DFlash2)** | **186.8 MiB** (matches the 195,897,344 B Host StateImage in README) | — |

One 27B snapshot equals about 91 INT8 pages (≈5.8 k tokens of KV), 166 NVFP4 pages, or 47 BF16
pages. **Snapshots dominate storage cost. Their placement is the main policy decision.**

### 3.3 RTX 5090 transfer and compute budget

These are the design's planning values. The implementation ranks and values with the Engine's
context-cost coefficients (§6.2, §11.4). On the measuring machine, whose GPU link runs at PCIe 5.0
x8, restores move 24–27 GB/s.

| operation | value used for design |
|---|---|
| HBM D2D copy of one 186.8 MiB image (read+write) | ≈ 0.25 ms |
| PCIe 5.0 x16 pinned H2D / D2H (practical) | ≈ 50 GB/s each direction |
| H2D snapshot | ≈ 3.9 ms |
| H2D 100 k tokens INT8 KV (3.38 GB) | ≈ 68 ms |
| Prefill, 27B, ~121 k context (README median) | ≈ 4.2 k tok/s, so 100 k tokens ≈ 24 s |
| GDN tap write (144 MiB) inside a chunk (zero-split tap, not implemented) | ≈ 0.09 ms |
| Write-through rate at 4.2 k tok/s INT8 prefill | ≈ 140 MB/s (0.3 % of PCIe) |

Consequences:

- A host-resident prefix is about 300× cheaper to restore than to recompute. **The host tier
  carries most of the reuse value.** The device tier is a latency optimisation.
- A state snapshot is cheap to create (a Device copy of the image takes about 0.25 ms) and cheap
  to move (4–8 ms over PCIe). **Snapshots can be dense. The limit is host bytes, not time.**

---

## 4. Architecture

```text
                 Frontend (gateway threads)
   tokens, media digests, boundary hints, per-block chained hashes
                          │ PreparedPrompt
                          ▼
┌──────────────────────── Engine worker (single mutation owner) ─────────────────────────┐
│ Scheduler (unchanged FIFO) ─ HybridResourceManager (the ResourceManager surface)       │
│      │ quote / reserve / progress / reclaim / prefetch / terminal settlement           │
│      ▼                                                                                 │
│ Program                                                                                │
│  ├─ PrefixIndex (model-agnostic, src/runtime/prefix_cache/)                            │
│  │    block tree ─ nodes: 64 tokens + extra key, device page ids, host slab, pins      │
│  │    snapshots attached to nodes (+ optional tail)                                    │
│  │    device LRU (tail-first)           host eviction (superseded, GDSF, dead KV)      │
│  │    TapPlanner                         CacheCostModel (prefill and H2D costs)        │
│  ├─ Qwen3.5 binding (src/models/qwen3_5/program/prefix/)                               │
│  │    HybridPrefixCache: Host slab pool, residency, restore and write-through copies   │
│  │    admission, taps, block commit, finish; StateImage parts; persistence             │
│  ├─ Device typed KV pools (unchanged layout) + active block tables (unchanged)         │
│  ├─ Device state pool: C active slots + D snapshot slots                               │
│  └─ streams: restore (dedicated), write-through (the Program's transfer stream)        │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

Ownership against AGENTS.md boundaries:

- **Core** owns physical primitives: the paged KV cache's record-addressed Host copies, which
  restore as one batched call of per-block, per-plane copies and write through runs of consecutive
  pages and slabs as one strided transfer per plane.
- **Ops** gain nothing: the zero-split GDN tap (§7.2–§7.3) and a KV page transfer kernel (§11.2)
  are not implemented. Taps are Device copies of the committed StateImage.
- **Program** owns the whole cache: exact identity, physical residency, refs, eviction, taps.
  There is no cross-layer logical/physical split, because the cache's policy decisions are
  local physical facts. Legacy's `ResourceManager`, `MaterializationPlanner`,
  `SharedCapturePlanner`, portfolio value and target/pressure machinery were removed.
- **Runtime** keeps the scheduler and the common request contracts. `HybridResourceManager`
  connects the Engine core to the Program's index (§8.2), and `runtime/prefix_cache/`
  holds the model-agnostic index, tap planner and cost model.
- **Frontend** supplies tokens, media digests, boundary hints and block hashes. It no longer
  produces cache "candidates", evidence flags or session keys for the cache.

---

## 5. Data model

### 5.1 Block key and exact identity

Block `b` of a prompt covers absolute positions `[64b, 64b+64)`.

```text
BlockKey(b) = ( parent NodeId,
                tokens[64b .. 64b+63],               // TokenId, exact
                extra = media_key(b) )               // 0 when no Vision item overlaps block b
media_key(b) = xxh3_64 over, for each Vision item whose token span overlaps block b and every
               earlier item (Vision changes later MRoPE positions via rope_delta):
               (content_digest[32], modality, grid, span begin/length)
lookup_hash(b) = xxh3_64(lookup_hash(b-1) || tokens || extra), lookup_hash(-1) = seed
```

- `lookup_hash` only selects a child in the parent's child map. A hit always compares
  `tokens` and `extra` exactly. A forced hash collision must not produce a false hit (tested,
  §13.1).
- Everything else that affects KV or state is fixed for the Engine lifetime: model artifact,
  KV profile, speculative backend, RoPE/YaRN options. None of it is part of the key. Positions are
  a function of tokens and media, so they are covered by the key.
- Thinking mode, templates, tools and roles are all rendered into tokens, so they need no key
  field.
- The Frontend computes `lookup_hash` for every full block during preparation, off the worker, and
  stores it in `PreparedPrompt::block_hashes`.

### 5.2 Nodes

The records below list the state the design keeps; `PrefixIndex`
(`src/runtime/prefix_cache/prefix_index.h`) holds it in its own layout.

```cpp
struct BlockNode {                      // host-side; stored in a slab-allocated arena
    NodeId   id; uint32_t generation;   // generation-checked handles
    NodeId   parent;
    uint32_t depth;                     // block index b; the node covers [64b, 64b+64)
    uint64_t lookup_hash, extra;
    TokenId  tokens[64];                // exact tokens (256 B)
    ChildMap children;                  // small open-addressed map keyed by lookup_hash
    // Residency
    int32_t  device_page[kMaxPools];    // per enabled pool; -1 when not device resident
    int32_t  host_slab;                 // -1 when not host resident
    Residency device_state;             // Absent | Resident | Filling(event)
    Residency host_state;               // Absent | Resident | Filling(event)
    // Liveness: two kinds of pin (2026-11-14)
    uint32_t pins;                      // existence: this node's own holders plus every pin below it
                                        // (a pinned node keeps its ancestors indexed: parent.pins >= child.pins)
    uint32_t device_pins;               // its own Device copy: sequence mappings and transfers of this node only
    uint32_t transfer_pins;             // of device_pins: in-flight transfers (they release when they land)
    uint32_t live_snapshots_below;      // snapshots whose path includes this node
    uint64_t last_access_tick;
    IntrusiveLink device_lru;           // present iff device_pins==0 && device Resident
                                        // && (backed || (pins==0 && io_pins==0))
    IntrusiveLink host_dead;            // present iff live_snapshots_below==0 && no refs && host Resident
    SnapshotId first_snapshot;          // snapshots anchored here (intrusive list)
};
```

Existence and the Device copy are pinned separately. Before 2026-11-14 one counter did both and was
propagated to every ancestor, so a write in flight to a deep block made its whole path unevictable on
the Device: a 27B pressure run showed 1,535 such blocks, room no binding could get until the writes
landed. Now an ancestor of a pinned node stays indexed (`pins`) while its
Device copy stays evictable when it is backed on the Host; only the node a sequence maps or a transfer
reads holds its own copy (`device_pins`). A node whose only Device holders are transfers is counted as
`transfer_held`: it is evictable once those land, which is what a drain gives a binding (§6.3).

A node is only inserted when **all enabled pools** have committed all 64 positions of the block
(§7.6). A node may be device-only, host-only or both. A node with neither copy is deleted, along
with its subtree (§9.4).

### 5.3 Snapshots

```cpp
struct Snapshot {
    SnapshotId id; uint32_t generation;
    NodeId   anchor;                    // node of the last full block below frontier (root if F<64)
    uint32_t frontier;                  // F: the snapshot state is after tokens [0,F)
    uint8_t  tail_len;                  // F - 64*(anchor.depth+1), 0..63
    TokenId  tail_tokens[63];           // exact; only tail_len are meaningful
    // Tail KV (only when tail_len>0): one private, immutable page bundle
    int32_t  tail_device_page[kMaxPools];  int32_t tail_host_slab;
    // State image
    int16_t  device_slot;               // index into the D device snapshot slots, or -1
    SlabList host_slabs;                // ceil(image_bytes / slab_bytes) slabs, or empty
    Residency device_state, host_state;
    uint32_t restore_pins;
    SnapshotKind kind;                  // Tap | Endpoint | OutputBoundary | Boundary (§9.3)
    bool superseded;                    // §9.3
    // Host eviction (GDSF)
    double   gdsf_h; uint32_t freq;
    uint64_t last_hit_tick;
};
```

- **Tap snapshots** have `tail_len == 0`: frontier on a page boundary, KV fully in the tree.
- **Endpoint snapshots** are taken at request finish or cancel at an exact frontier. They own the
  partial last page, which moves from the finishing sequence without a copy.
- A snapshot is **valid** iff every node on `path(anchor)`, the tail bundle (if any) and the image
  each have at least one resident copy (device or host). Validity is maintained eagerly:
  removing the last copy of a node deletes its subtree's snapshots (§9.4).
- There is at most one snapshot per `(anchor, tail tokens)`. Publishing a duplicate creates nothing:
  the existing snapshot is returned, its recency refreshed and, when superseded, retained again (the
  lineage that published the same state again resumes from it next; left superseded it was the first
  victim, with the snapshot that lineage came from superseded behind it). It takes what it lacks from
  the publication: the tail's Device copy, and the Device slot when the caller offers it and attaches
  the image (`PublishResult::tail_adopted`, `device_adopted`); the rest is released.

### 5.4 Memory pools

- **Device KV pools**: unchanged geometry, plane order, block-table matrix and consumer views
  (paged-kv §3–§4, §6.4, §10–§11). A page group is in exactly one state: `Free`, `Active`
  (owned by one sequence, private), `Cached` (owned by a node or snapshot tail), or `Filling`
  (transfer destination). `available = free + evictable_cached`.
- **Main pool size**: automatic sizing keeps the capacity curve. With the cache enabled the upper
  clamp `M_max = C·L` is removed (only the int32 token representation bounds it): pages beyond the
  active leases are cache-only device capacity. `infernix-serve` defaults `--kv-capacity` to `auto`
  with the cache enabled. Active admission still requires `M ≥ max(L, C)`.
- **Device state pool**: `C` active slots plus `D = device_snapshot_slots` snapshot slots in the
  existing slot-indexed layout (`ssm_states [128,128,Hv,C+D]` per layer, and so on). Snapshot slots
  are also the staging destination for taps (§7.4). Default `D = 1` with a Host tier (the staging
  slot: snapshots restore from the Host tier, and the other slots' VRAM is KV capacity, §16.13;
  `C + 1` until 2026-11-15) and `C + 2` without one.
- **HostSlabPool**: one pinned allocation of `host_cache_bytes`, divided into slabs. A slab holds
  one block bundle: the Main page packed with its Host page layout, then the backend page at the
  next 4 KiB boundary; `slab_bytes` is that record rounded up to 4 KiB. A snapshot image uses
  `image_slabs = ceil(image_bytes / slab_bytes)` slabs, not necessarily contiguous (the image's
  packed byte `o` lives in slab `o / slab_bytes`), and a snapshot with a tail one slab more. The
  free list is a min-heap of slab ids (the lowest goes first, so batches come out consecutive).
  There is no fragmentation and no geometry check: capacity is `free_slabs`. A nonzero budget
  smaller than one snapshot plus one block is rejected at startup. Both Programs' caches keep the
  pool in `runtime::prefix_cache::HostSlabStore`: chunks of at most 64 MiB of whole slabs
  (`HostSlabStore::kChunkBytes`: one very large page-locked allocation can fail or stall under WDDM, and
  registering a range stalls the device's work for a time that grows with it), each committed, zeroed and
  then registered with the driver (a short driver call; at startup a batch of chunks is registered while
  the next batch's pages are zeroed), which are also its resize step; a slab never
  crosses chunks. Under RAM pressure (`--ram-resize auto`, idle or between rounds while requests
  run) a release retires the slabs from a ceiling on without stopping anything:
  `PrefixCacheIndex::begin_host_shrink` places the ceiling above every slab a transfer reads or
  writes now (reservations, filling copies, I/O-pinned entries), so the release never waits for
  one, evicts in allocation order (dead KV, superseded, then the GDSF minimum of the unheld
  entries) until what is in use fits below it (nothing when nothing could be retired), and from
  then on no slab at or past the ceiling is taken (freed ones retire); `plan_host_moves` drops dead
  KV past it and pairs every other Host-resident entry past it with a free slab below, a pinned one
  included (a running sequence's mapped path: pins keep entries indexed, and only a restore batch
  or an SSD job reads a Host slab); the store copies the bytes with streaming stores on the RAM
  monitor's worker thread (a hybrid CPU's slow cores); `commit_host_moves` switches the entries
  once the copies have landed and no restore batch is staged or landing (an entry evicted meanwhile
  gives its destination back; one an SSD job I/O-pins meanwhile waits for it); `finish_host_shrink`
  ends the shrink once nothing past the ceiling is in use (a counter: only `begin_host_shrink`
  scans every node), and the worker releases the chunks past it. A growth page-locks chunks on the worker and `grow_host` returns
  their slabs to the free list at the next step, up to the tier's configured slabs. An automatic
  tier (`--host-context-mib auto` with `--ram-resize auto`) is configured for the RAM other
  programs held at startup as well (`auto_host_context_ceiling_bytes`): it page-locks its startup
  size, the index serves only those slabs (`limit_index` on the fresh index), and growth takes the
  rest as that RAM frees; a prefix cache file loads into the slabs in service. A rebuilt index
  (`clear()`) starts at the slabs page-locked then (`HostSlabStore::limit_index`). A strided copy run
  joins consecutive pages only while their slab records share a chunk and advance by one pitch no
  larger than the device's maximum copy pitch. Any two records form a candidate run, so records in
  different chunks, or gigabytes apart in one, must be split explicitly. A 52 GB Host tier
  otherwise produced an invalid `cudaMemcpy2DAsync` that aborted the server.

### 5.5 Persistence (opt-in)

With `persistent_file` (`--prefix-cache-file`), the Host tier outlives the process. `infernix-serve`
resolves the path to an absolute one at launch. It rejects a directory, a missing parent
directory, or `--host-cache-mib 0`, so an unusable location fails before any caching:

- **Save**, in the worker's orderly stop, which `Engine::stop()` or the Engine's destruction
  starts. `infernix-serve` calls `stop()` on a confirmed Ctrl+C (a second press within 5 s,
  `serve/stop_control.h`), Ctrl+Break, `SIGTERM` or console close. Running and queued requests
  then fail as Unavailable at the next unit boundary instead of holding the stop until they
  finish; the worker answers them before the cleanup that saves, so no answer waits for the
  save. One more Ctrl+C exits at once without saving: through the shared
  `PrefixCacheSaveControl` (`HybridPrefixCacheOptions::persistent_save`) the save stops before
  its next slab or before the rename, deletes its temporary file and ends, and `infernix-serve`
  waits up to 2 s for that before exiting. A save not yet begun never begins, and one still in
  the Device drain is not waited for. The console-close handler blocks while `main` unwinds, but
  Windows ends the process about 5 s after a close, which leaves the temporary file until the
  next save. Either way an unfinished save leaves the previous file in place: the abandon flag is
  read once more after the temporary file is flushed and closed, and the rename is the commit point
  (`save_prefix_cache`; the `PersistBinding::after_flush` test seam sets the flag inside the flush).
  The periodic save (`--prefix-cache-save-mins`) is due by a Host write or, with a kept SSD tier, by
  `SsdTier::manifest_revision` (one step per landed write-back): the save snapshots the revision after
  the SSD tier is drained and commits that one, so a write-back landing during the save stays due.
  `Program::shutdown_cleanup` releases every lane first, so requests still in flight write their
  committed blocks through, and saves before the cleanup drops the cache. Every Host write
  lands, then every Host-resident snapshot whose anchor path is Host-resident, and exactly those
  paths, are written parents first with their slab bytes (a temporary file flushed to the drive,
  then renamed into place, so a power loss leaves the old file or the new one, never a torn one).
  The slabs go from the Host tier's page-locked memory to the drive unbuffered
  (`core::DirectScratchFile`: no page cache and no copy; consecutive slabs of one chunk as one write
  of up to 8 MiB, two in flight), each hashed on its way (`core::content_hash`, xxHash64, as the SSD
  tier's slabs: the only pass over the bytes besides the device's); the head with the tables and
  those hashes is written last.
  Superseded snapshots (§9.3) are saved too, with their flag, after the retained ones and oldest
  supersession first: a retry, a regenerate or a re-sent prompt resumes from the tap its first
  request resumed from, which that request's endpoint superseded, so leaving them out lost exactly
  those resume points across a restart (GitHub #59: a 22K-token prompt resent after a restart
  reused nothing). Dead KV and Device-only content are not saved. A worker that ended on a fatal
  error saves
  nothing, so the previous file stays in place. A worker recovery (OOM or recoverable logic
  error) empties the cache like every cleanup, so a later save holds only what was cached after it.
- **Load**, at Engine construction before any request: the file is used only when its fingerprint
  (absolute artifact path, size and modification time, prefill signature, KV storage, speculative
  backend, RoPE scaling, prefill chunk, Host state form, the fast-path, lossless, 8-bit activation
  and expert tail skip settings, the product binary's identity — build id plus executable size
  and time, so any rebuild invalidates it — and the GPU's name, compute capability and SM count)
  and its Host geometry equal the running Engine's, and
  its size matches its tables. The file (format 8, one layout and one implementation for every
  binding, `runtime/prefix_cache/persist_file.h`; each family supplies its file kind, its Host
  geometry, a word per block — Qwen3.8-Flash-Next's `mtp_next` — and fixed-size meta per snapshot —
  its state image header) holds the header, the block table, the snapshot table (each snapshot's
  kind, hits and superseded flag, and the content hash of every Host slab the file holds), the
  family's own bytes (at most 1 MiB; Inkling 2 keeps the turn scores of `--dynamic-ablation` there,
  under the gate's digest, so another gate's scores are ignored) and the end mark, under the head's
  hash, padded to 4 KiB, and only then the slab bytes, each slab on a 4 KiB boundary, so the
  loader chooses before it reads any slab and reads them unbuffered straight into the Host tier's
  memory (eight reads of up to 8 MiB in flight, consecutive slabs of one chunk as one read, each
  slab hashed on its read's thread). An entry with a slab whose bytes are not the saved ones is
  dropped — a block with what resumes through it, a snapshot alone — and the rest of the file
  stays; the load reports how many. A file of an earlier format is ignored and replaced by the
  next save. A Host tier
  that holds the whole file restores all of it, superseded snapshots coming back superseded (they
  are evicted first again, and a hit retains one as it does in a running cache). A smaller one
  restores whole snapshots, retained ones before superseded ones and each group greedily by the
  GDSF density of §9.3 without its time-dependent base — (1 + hits) × the prefill a restore saves
  from the root, per byte of image, tail and anchor path — each with the path blocks it needs and
  no others, and reads only those slabs (`plan_host_restore`); the startup
  log then warns `prefix cache partly restored` with the kept and saved counts and the Host tier
  the file needs. A tier that holds none of the snapshots restores nothing, since a restore keeps
  only the blocks its snapshots resume through; the log then warns `prefix cache not restored`
  with the tier the file needs, and that the save at shutdown replaces the file. Entries are rebuilt Host-only, parents before children, without evicting
  anything, and their first requests restore blocks and images through the ordinary Host restore
  path. A file with damaged tables, or one a read of fails, loads nothing. A file saved with SSD
  copies and loaded without them (no kept SSD tier at this start, or another size) restores what the
  Host bytes alone can: a snapshot below a block only the SSD held cannot come back and takes none
  of the Host tier.
- **With an SSD tier (§5.7) the SSD content is kept too** (2026-11-08, candidates YK-02). The tier's
  file is then `infernix-context-kept-<hash of the file's absolute path>.bin` in `--ssd-context-dir`,
  opened for this process alone and kept when it ends. The tier records each slab's content hash as
  it writes it (on its I/O threads). A save drains the tier, makes its file durable, and then saves
  every snapshot with a Host or SSD copy whose path has such copies throughout: a Host copy's slab
  bytes as before, an SSD copy by its slab ids and their hashes (a packed image with its flag),
  Qwen3.8-Flash-Next's snapshot meta beside it. A load whose SSD tier reopened that file with the
  same size takes the SSD copies back without reading them: an entry the Host plan does not take
  (or that has no Host bytes in the file) comes back SSD-only, a planned one Host- and SSD-resident,
  and the SSD free list becomes every slab no restored copy holds. A slab named by the previous run
  is checked against its hash the first time a promotion reads it; one whose bytes changed — the
  saved file names slabs that a process which ran after the save and crashed could have rewritten —
  fails that promotion like a failed read, so its entry goes and nothing of it is used. The SSD
  copies are not used (the log says why) when this start has no SSD tier, the file was not kept or
  has another size. The startup log reports `prefix cache SSD tier kept` with the counts. What a
  kept copy saves is the SSD tier's own resume, now across restarts and Launcher model switches
  (§16.9: a 100K-token FP4-Local conversation resumed from the SSD tier in 0.43-0.47 s against a
  10.7 s cold prefill).
- The startup log shows the read of an accepted file as a progress phase (`loading prefix cache`,
  then `prefix cache read | bytes | time | rate`), then reports what was restored or why nothing
  was; the shutdown log reports the save.

### 5.6 Host state precision

Snapshot images take most of a full Host tier: in NInfer's production runs of this cache (27B,
DFlash2, a full 52 GB tier) images held a median 34–79 % of the used bytes per run, and the FP32
Gated DeltaNet recurrent state is 144 of an image's 186.8 MiB (§3.2). `--cache-host-state`
(`HybridPrefixCacheOptions::host_state_precision`, Qwen3.5 only) chooses its Host form:

| form | recurrent state per 27B image | image (DFlash2) | restore |
|---|---:|---:|---|
| `fp32` (default) | 144 MiB | 186.8 MiB | exact |
| `fp24`: sign, exponent, 15 mantissa bits | 108 MiB | 150.8 MiB | relative error ≤ 2^-16 per value |
| `bf16` | 72 MiB | 114.8 MiB | relative error ≤ 2^-8 per value |

- The StateImage's Host layout (`StateImageSpec::recurrent_host`) carries the packed form, so Host
  slab counts, GDSF sizes, restore bytes and the persistent file's geometry all use the smaller
  image; the file fingerprint also records the form.
- Writes pack each layer's state with `ops::pack_fp32_state` (round to nearest even) into a Device
  staging buffer on the transfer stream and copy it out; restores copy it into a second staging
  buffer on the restore stream and unpack it with `ops::unpack_fp32_state` (exact) before that
  layer's event, so the layer-pipelined restore (§6.5) is unchanged. Both buffers hold one layer's
  packed state (2.25 MiB for 27B `fp24`) and are planned with the StateImage pool. Conv state,
  continuation hidden, DFlash rings and the KV window stay exact.
- Device snapshots stay exact, so the same snapshot resumes exactly from its Device slot and
  rounded from the Host: which one a turn gets depends on eviction, so `--reproducible`
  refuses `fp24` and `bf16` ([model quality §6.1](model-quality.md#6-numerical-acceptance-policy-and-fast-paths)).
  Each Host restore rounds once; a conversation restored from the Host every
  turn accumulates one rounding per turn on state that the GDN decay partly forgets. On 18
  Host-restored 27B turns both forms met the resume-equivalence criterion of §13.3 (greedy
  agreement no worse than a different prefill chunking); NLL was not measured. The agentic A/B
  showed no consistent gain at a 16 GB Host tier (§16.8), so `fp32` stays the default and the packed
  forms are an option for Host tiers too small for the working set.

### 5.7 SSD tier (opt-in)

`--ssd-context-gib N` with `--ssd-context-dir DIR` (`ContextCacheOptions::ssd_capacity_bytes`,
`ssd_directory`; default off) adds a tier below the Host tier, for both bindings (Qwen3.5 and
Qwen3.8-Flash-Next, §17). A Host tier sized to leave RAM for the experts holds only one or two long
agent conversations: on the FP4-Local agent log of 2026-11-02/03 (Host tier 3.75 GiB, INT8 KV at
14.6 KB a token) a 160K-token conversation's path is about 2.3 GB, and 1,122 of 1,321 s of prefill
recomputed context the cache had held. The SSD tier keeps what the Host tier gives up and reads it
back instead of recomputing it.

Storage and transfers:

- One scratch file per process in DIR (`infernix-context-<pid>-<n>.bin`), created at startup with its
  whole size reserved (`FileAllocationInfo` / `fallocate`, nothing written, so startup is
  instant and a drive without the space fails at once; where a Linux file system cannot reserve, as under WSL2's
  `/mnt/`, the file only gets its size). It is opened unbuffered (no page cache, so it
  holds no RAM) and is removed when the process ends, a crash included (Windows deletes it on close,
  POSIX unlinks it when created). Its content does not outlive the process, except with
  `--prefix-cache-file`, which keeps the file and names its content (§5.5).
- The file is an array of SSD slabs of the Host slab size. A block bundle or a tail moves as a byte
  copy of its Host slab; an image as its kept slabs (all of them, or Qwen4's slabs before its
  DFlash2 ring, below), raw or as a lossless codec stream in fewer slabs (below). A restore through the
  SSD is therefore bit-exact for every KV storage and state form, the reproducible and lossless routes
  included. Each SSD slab id maps to one fixed offset; the
  free list hands out the lowest id first, so the file fills from its start (on Windows a write past
  the valid data length completes synchronously after zeroing any gap below it, so filling in order
  keeps those writes sequential and gap-free).
- `core::DirectScratchFile` runs the transfers on its own threads: up to 8 reads in flight, then up
  to 2 writes, and no write is issued while a read waits, so a restore never queues behind
  write-back. After 32 reads have passed a waiting write it goes first: steady reads slow the write-back and cannot stop it, which
  would keep its Host slots. Consecutive SSD slabs over consecutive Host addresses go as one I/O of up to 8 MiB
  (QD 8 of such I/Os reaches a PCIe 4.0 or 5.0 drive's sequential rate). A failed I/O is retried
  twice.
- `runtime::prefix_cache::SsdTier` drives it for the index; completions are applied on the Engine
  worker (the index has one mutator): at every cache poll, every Engine cycle (`hybrid_poll_storage`)
  and, while the Engine is idle, through the maintenance waker. New write-backs start only between
  rounds, never inside an admission.

Index state. A node has at most one SSD slab, a snapshot image its image slabs plus one for a tail,
like its Host copy (`CopyState` Absent/Filling/Resident per tier). A node has a copy if any tier
holds
one; a snapshot is valid when its image is in a Device slot or on the Host or the SSD, and its tail
on the Device, the Host or the SSD. A Device copy with a Host or SSD copy is backed (§9.1), and a
Device slot owner with a Host or SSD image is not Device-only (§9.2). The index also counts, per
node, the snapshots below it whose image is on the Device or the Host (`warm_below`): a block whose
snapshots are all only on the SSD is "cold".

Write-back (Host to SSD). Only what the Host tier would otherwise lose is written, and each block at
most once while the SSD keeps it (blocks are immutable):

- The Host tier's lossless room is its free slabs, dead blocks' slabs, and every Host copy the SSD
  also holds ("clean": blocks and images). While it is below the target, `begin_ssd_write` takes the
  retained (not superseded), unpinned, unheld, Host-resident snapshot of lowest GDSF priority whose
  image has no SSD copy (the Host tier's next victim) and writes its image (and tail) and every block
  of its path that is Host-resident without an SSD copy; a snapshot with a Device-only block on its
  path, or one another write-back is writing, is passed over for the next. At most two write-backs
  run at once.
- Target: three quarters of the Host tier, so at most a quarter of it holds content the SSD does not.
  One prefill unit can take most of the tier at once (its captures, its released blocks, a promotion)
  before a write-back started after it could land; with half the tier as the target, a FP4-Local
  test lost the endpoint the previous request had just published that way. A Host tier with room
  writes nothing; superseded snapshots, dead blocks and Device-only content are never written. Each
  Engine cycle first publishes landed captures and Host writes, then decides, so a request's
  snapshots are written before the next request's prefill displaces them; while the Engine is idle
  the maintenance waker runs it (`hybrid_storage_due`). An attempt that finds nothing it can write
  yet (a just-finished request's endpoint whose Host copies are still landing, which wakes nobody)
  is tried again 100 ms later, the wait doubling up to 2 s while the index publishes nothing new:
  the tier names that time (`SsdTier::write_back_retry_at`) for the idle Engine's wait. That order alone still lost races: on
  Qwen3.8-Flash-Next a capture whose image the Host tier cannot hold without losing unwritten content
  (`capture`, and a layer walk's staged capture when the walk is planned) first starts the
  write-backs it can, lowest value first, and waits for them to land until it can displace copies
  the SSD holds or nothing more can be written (`PrefixCache::make_lossless_room`). Before it the
  test's 300 MiB Host tier lost the previous request's endpoint whenever no write-back started
  between the endpoint's publication and the next request's first capture, which was the walk's
  staged tap: on 2026-11-07 that held in every CTest run of the test and in no direct run of the same
  build.
- SSD transfers hold I/O pins (path-wide, like pins) on their snapshot and its path: the Host and SSD
  copies they read or write stay and the entries stay indexed, but their Device copies stay
  evictable (a path pin takes a block out of the Device LRU, and one did make an idle Engine refuse a
  prompt that needed those pages). A Device copy that is an entry's only copy stays out of the LRU
  while I/O-pinned, and a Device slot owner under a promotion is never removed for its slot.
- Unbuffered I/O needs sector-aligned memory: Host chunks are page-aligned allocations of their own
  (`RegisteredHostBuffer`: committed, then registered with the driver), since `cudaMallocHost`
  returned a 1 GiB chunk only 512-byte aligned. A transfer the file refuses or the drive fails counts
  as a failure, never an Engine error; three of either stop the write-back.
- SSD room for a write-back worth `H` (its snapshot's priority) comes from, in order: the SSD copies
  of dead blocks; superseded SSD-only snapshots, oldest first; SSD copies of images still on the
  Host or the Device whose priority exceeds `H` (the Host keeps those longer; most valuable first);
  then SSD-only snapshots worth at most `H`, lowest first (a loss: `L` rises to its priority). The
  room is checked before anything is evicted: a write-back that cannot fit displaces nothing, and up
  to 8 candidates are tried. The bound keeps write-backs from displacing one another's backups in
  turn (a test of the first unbounded version looped forever doing exactly that). Held snapshots
  (§9.6) are never SSD victims.
- A failed write leaves the entries as they were; after three failures in a row (a write that lands
  resets the run) the tier stops writing for five minutes, logs one Warning with the drive's error, keeps reading, and then
  tries again; the first write that lands ends the pause with an Info line.
- The read rate that prices the tier blends the promotions' measured rates (`blend_ssd_rate`), so one slow read does not make
  every later request compute its prefix again.

Write policy (2026-11-06/07, the owner's request to cut SSD writes; measurements in §16.9):

- The index counts, per snapshot kind, the images written with their image-and-path slabs, the image
  reads, the written images read at least once, those superseded or dropped from the SSD before any
  read, and the retained snapshots the Host tier evicted without an SSD copy
  (`PrefixIndexStats::ssd_by_kind`, `RuntimeStats::hybrid_ssd_by_kind`, the `throughput` record's
  `ssd.by_kind`). On the FP4-Local agentic replay endpoints are most of the bytes and about a third of
  them are read back, while about half are superseded first (their conversation continued from its
  Host or Device copy); taps are read back about once in fifty writes; shared-prefix boundaries most
  often.
- Qwen4's SSD copies leave out the DFlash2 ring (`PrefixIndexConfig::ssd_image_slabs`: the image
  slabs before the ring's first full slab, 136 of 184 on FP4-Local). The ring only steers drafts, so a
  promotion zero-fills those slabs (a zeroed ring is a fresh lane's: every value finite) and the
  restored lane drafts from a ring that refills as it prefills and decodes. On the exact route a draft
  is accepted only when it is the token the verify column draws (Gumbel-max), so the output is the
  same; elsewhere rejection sampling keeps the distribution. Snapshot meta stays in the index, so the
  partial copy needs no header change.
- An image is written as a lossless codec stream when that takes fewer SSD slabs
  (`fp32_row_codec`, `PrefixCacheIndex::pack_ssd_write`). A state image is mostly FP32 recurrent state
  whose sign and mantissa are incompressible (7.97 bits in the top mantissa byte) and whose exponent
  carries about 3 bits (2.9 given its row's largest), so the lossless ceiling is about 15.6 %. Rows of
  128 words store the row's largest exponent and a 4-bit offset per word (15 escapes to a raw exponent
  byte), with the low 16 mantissa bits and the sign with the top 7 as planes; a row or a slab that
  would not shrink is stored raw. A codec thread encodes a write-back's kept image slabs into a staging
  buffer before the write is issued; one packed write runs at a time, and only while write-back has
  slack (the Host tier's lossless room at least half its target), other write-backs going raw beside
  it (one packed write at a time fell behind a 480 MiB Host tier's captures and lost a snapshot). A
  packed promotion reads the stream into a staging buffer and decodes it into its Host image slabs on
  up to eight threads before completing. Blocks and tails stay slab copies (INT8 page records carry
  about 7.65 bits a byte).
- The write budget (`--ssd-context-gib-per-hour N|unlimited`,
  `ContextCacheOptions::ssd_write_bytes_per_hour`, default 8 GiB an hour, `SsdWriteBudget`): a bucket
  of one hour's bytes that refills continuously at that rate (so it bounds the long-run rate, not each hour:
  from full up to twice the hour's bytes can pass within one hour), whose level is kept across restarts in
  `--ssd-context-dir` (`infernix-ssd-write-budget.txt`, saved every minute and at exit), so model
  switches do not refill it. One budget owns that file: it holds an exclusive OS lock on
  `infernix-ssd-write-budget.txt.lock` while the tier lives (released at exit or crash), and a second SSD
  tier with a write budget on the same directory fails to start, naming the directory (RX-419, 2026-12-15:
  two owners had spent and overwritten one level). Refill while running uses the monotonic clock, so a wall
  clock correction adds no credit; the wall clock only estimates the downtime between the saved level and
  the next start and stamps the saved level (RX-420). While the bucket is at least half full every candidate is written; below
  that, a candidate is written when its expected value is within the best (2 x fill) share, by bytes,
  of the last 256 offered, and never when it is larger than what is left, unless the bucket is full (a candidate larger than
  an hour's bytes is then written and empties it; it could never be written otherwise). Its expected value is its
  GDSF value density (`(1 + hits) x seconds saved per byte`) times the share of its kind's written
  images read back so far (one in two before any). A rule that spent at the budget's sustained rate on
  the most valuable candidates from the start wrote less but kept fewer cache hits (the value density
  favours early taps, which are rarely read back; §16.9). A write-back takes its raw bytes from the
  budget when it is admitted and settles to the bytes it writes when it is submitted (a packed image gives
  back what it saved; one that ends unwritten gives back all): a packed image is charged only after its
  encode otherwise, and a write admitted meanwhile spent the same bytes (RX-19, 2026-12-13). A scan the
  budget declined entirely is not repeated until a snapshot is published or the budget, refilled to the
  time of the poll, has gained the largest image's bytes since it blocked, or is full (an image larger than
  the bucket is written only from full); the idle Engine is not woken for it (until 2026-12-13 the check read
  the level as of the last offer, which nothing refilled while blocked: a quiet tier never wrote again
  until a snapshot was published; RX-17). The
  `throughput` record reports the budget's size and level, the snapshots passed over and the write
  policy's own time.

Host eviction with an SSD tier (replacing §9.3's order):

1. dead blocks (with their SSD copies);
2. clean blocks under no Device- or Host-resident snapshot image ("cold"): the Host copy goes;
3. superseded snapshots: one with an SSD image gives up its Host image and stays on the SSD, another
   is removed as before;
4. retained snapshots with an SSD image, lowest priority first: they give up their Host image and
   stay restorable; their exclusive path becomes cold and goes in step 2;
5. other clean blocks (under a snapshot whose image is still on the Device or the Host);
6. retained snapshots without an SSD copy, as before (GDSF, the claim, `L`).

Steps 2 to 5 lose nothing. Held snapshots and their paths keep their Host copies (§9.6). Without an
SSD tier steps 2, 4 and 5 find nothing, so the order is §9.3's.

Restore (SSD to Host to Device). `match` reports the blocks of a candidate's path with neither a
Device nor a Host copy (`ssd_only_blocks`), whether its image or tail is only on the SSD, and the
bytes to read (`ssd_bytes`); `choose` adds `ssd_seconds(ssd_bytes)` (1 ms plus the bytes at the
measured read rate, which starts at 2 GB/s and follows every promotion of 16 MB or more) to its
cost, so a shallower Device or Host source wins when it is cheaper. A source with SSD-only parts is
promoted before it binds:

- The quote that chooses it (`hybrid_sources`) or the blocked-head prefetch (§6.6) calls
  `begin_ssd_promotion`: the snapshot is I/O-pinned, Host slabs are taken for its SSD-only blocks and its
  image (and tail) by the eviction order above, marked Filling, and read. The quote returns no
  source and `hybrid_source_pending()`: the Engine keeps the request queued (a waiting request, not
  an unadmittable one; others may be admitted under the bypass rules) and scans the queue again when
  `hybrid_poll_storage` reports the landing. The request's source is held meanwhile (§9.6), so its
  promoted copies stay; it then binds from the Host tier as in §6.4-§6.5. A binding (`start_binding`)
  never waits: a source found only on the SSD there is stale and the Engine moves to the next.
- When the Host tier cannot free the slabs (`NoRoom`) while write-backs are in flight, the quote waits
  as for a read (`Promotion::Pending`): a write-back I/O-pins its Host entries until it lands, after which
  they are clean and yield without loss, and the next write landing reports a landing to
  `hybrid_poll_storage`. A restart needs this: the restore refills the Host tier with entries the SSD
  does not hold yet and writes them back at once (2026-11-08: a 480 MiB Host tier refused the restored
  SSD source otherwise). With no write-back in flight, the quote takes the best source above the SSD.
- The SSD copies stay after a promotion (an inclusive tier): when those blocks leave the Host tier
  again nothing is written.
- A failed read frees the Host slabs and drops the SSD copies it read (an entry left with no copy
  goes with its subtree, §9.4); the request is quoted again. A quote for a source such a failure
  dropped meanwhile (the failure lands inside the quote's own call, after the source was chosen) is
  Unavailable: a miss, so the request takes another source or none. The families' candidate walks
  (`first_live_source`, `erase_dropped_candidates`, source_policy.h) skip a candidate whose snapshot such
  a landing (a promote, a drain) dropped, as a snapshot's path blocks go with it.

RAM and writes:

- Every SSD-resident block keeps its tree node in RAM (about 400 bytes with its 64 tokens) and every
  SSD-only snapshot its record: a 64 GiB tier of Flash-Next INT8 slabs (0.93 MB) adds about 70K
  nodes, about 30 MB.
- A conversation turn writes at most its new blocks and the snapshots retained when the Host tier
  needs their room, once each, within the write budget. The `throughput` record's
  `context_cache.hybrid.ssd` object and `/metrics` (`ssd_context_*`) report the bytes written and read,
  promotions, the promotions' waits for write-backs to free Host room (`promotion_room_waits`),
  demotions and losses; the record also reports the fates by kind, the budget and the bytes the codec
  saved.
- The codec keeps at most one staging buffer of an image's kept slabs (Flash-Next FP4-Local:
  118 MB) for reuse, allocated at the first packed write or promotion; a second one is allocated while
  a packed write and a packed promotion overlap.

Configuration: `--ssd-context-gib` and `--ssd-context-dir` go together (`--ssd-context-gib-per-hour`
needs them); the tier is refused with
`--no-prefix-reuse`, without a Host tier (`--host-context-mib 0`), with a directory that does not
exist, and with a size below one snapshot image and its block (the size rounds down to whole Host
slabs). The startup log names the directory and size.

---

## 6. Admission (lookup, choice, capacity)

### 6.1 Lookup

`PrefixCache::match(prompt)` runs on the worker:

1. Walk from the root. For block `b < floor((n-1)/64)`, find the child by `block_hashes[b]`,
   then compare tokens and extra exactly. Stop at the first miss. This gives the matched path
   `N_0..N_{k-1}`, `k` full blocks.
2. Collect candidate snapshots: every snapshot anchored on the matched path (walk each node's
   list) whose tail tokens equal `prompt[64·(anchor.depth+1) .. F)`, with **`F ≤ n − 1`**. At
   least one prompt token is always prefilled, so logits, continuation hidden and MTP/DFlash
   bridges come from the normal path. No full-hit path exists.
3. Frontiers inside a Vision token span are not valid resume points, and neither are frontiers
   past an item's start in the 64-token block it begins in: a snapshot's key is its anchor path
   (each full block carries the media key of the items beginning before its end) plus its tail
   tokens, so an item lying wholly in the tail block is in no key, and two prompts differing only
   by it would share the snapshot (candidates QA-05; `media_exclusion`). Tap placement never
   creates them, and match rejects them (both models).

Complexity is O(k + snapshots on path). A 240 k prompt is 3,750 hash probes and exact 256 B
compares: tens of microseconds.

### 6.2 Choice

Candidates: root, the deepest valid snapshot `s*`, and the deepest valid snapshot whose image and
path are fully device resident, `s_dev`. At most three. For each:

```text
cost(s) = restore_seconds(s) + prefill_seconds(base=F_s, tokens=n-F_s)
restore_seconds = (host_path_bytes + host_image_bytes + host_tail_bytes) / measured_h2d_bw
                  + per_batch_latency
```

`prefill_seconds` is the existing calibrated machine model (`context_cost.cpp`: linear tokens
plus `B·S + S(S+1)/2` attention pairs, keyed by `prefill_signature`). Pick the minimum. Ties
favour fewer transferred bytes. This is O(1) and deterministic, and the cost model only ranks
feasible choices.

Where the root is cheapest, Muse, Inkling 2 and Nano compute the prompt; the Qwen families still take a source, one on the
SSD included. Measured on the 27B (2026-12-23, RTX 5090, prompts of 294 to 1,201 tokens whose sources had gone to a fast
NVMe drive, two starts each way): leaving such a source at the model's break-even made three prompts of 400 to 431 tokens
5 to 6 ms slower and one of 295 tokens 7 ms faster: the model prices the read too high. Not taken (RX-1424).

A paused request takes its deepest candidate instead, over its whole ledger (§16.10). A source that
fits beside the residents now (§6.3) replaces the choice only when it leaves at most a prefill chunk
of the chosen source's cached history to compute again (a paused request: none); otherwise the choice
is offered and its binding waits for room (§8.2), since recomputing restorable history needs the same
pages within a few units.

Both families take that policy from one place (`runtime/prefix_cache/source_policy.h`, 2026-11-14):
`source_order` (the choice first, a resume's candidates deepest first), `may_stand_in` (the chunk
rule above), `extend_history_keys` (a paused ledger's block keys past its prompt) and
`kResumePointClaim` (the infinite claim a pause's resume point is admitted with, §9.3). Qwen3.8-Flash-Next
used to keep its own copies, which had drifted (it took the first fitting source).

### 6.3 Capacity

```text
need_pages(s) = host_only_path_blocks(s)          // H2D destinations (shared once restored)
              + (s.tail_len>0 ? 1 : 0)            // private COW copy of the tail
              + growth_pages(first unit, base F_s) // the first prefill chunk (or a resumed
                                                   // request's replay coverage)
need_state_slot = 1 active slot (a lane implies a free active slot)
```

A quote keeps `s` when `need_pages(s) ≤ free + evictable`, where evictable pages exclude pages
pinned by this source's own path; otherwise it tries the next cheaper-to-materialise candidate:
`s_dev`, then root. Root is always quoted.

One function answers how many Device pages the cache can give up for a binding
(`ProgramImpl::hybrid_cache_room`, 2026-11-14): the evictable blocks now, plus the blocks only
in-flight transfers hold when the caller may drain them first, less the blocks of the binding's own
path that are evictable now (the binding pins them). Source choice, the binding's own precheck and
the decision to drain transfers all ask it, so they cannot disagree: before, the choice counted a
drain's blocks, the precheck counted propagated pins as evictable, and a binding started that its
eviction could not complete. When the answer cannot cover the shortage, the binding says so
(`BindingReservation::reclaim_cache` false; both families) and evicts nothing. Later units reserve their own growth as they run
(§9.5), so admission no longer holds a whole output window up front. When staging cannot make
room from the cache, the shortage goes back to the Engine, which pauses a younger request or keeps
the request queued, exactly as for a checkpoint source.

**Backfill proof** (engine-architecture §5.2) uses the same arithmetic:
`need(borrower) + need(head root) ≤ free + all_evictable + Σ donor entitlements released`.
The Engine does not issue it: a blocked FIFO head is never overtaken.

*Tried and not adopted (2026-09-27).* A proof with this arithmetic plus a growth reserve was
implemented and measured (the change record near the top of this document). Without the reserve,
a borrower can take the pages a long answer would grow into, and that answer then ends early
(bounded completion, paged-kv §6.2). The reserve kept every active sequence, the borrower and the
head able to grow by 16K more tokens:

```text
Σ_active (entitlement + G) + entitlement(c) + G(c)                      ≤ capacity   // now
Σ_borrowers (entitlement + G) + entitlement(c) + G(c) + root(h) + G(h)  ≤ capacity   // donors ended
G(x) = min(pages to x's lease ceiling beyond its entitlement, pages of 16K tokens)
```

It was safe (no answer cut short), but it moved latency rather than removing it. Queued short
requests finished in 1.6 s instead of 35 s. The long request already decoding was slower by about
their prefill time, and the blocked long head started that much later. For workloads dominated by
long main-agent requests that is a loss where it matters, so it was reverted. A version worth
revisiting needs a clear win, for example:

- bound the borrower's cost to the donor: only borrowers whose whole service (prefill and expected
  answer) is small against the donor's remaining time, so the head's delay stays negligible;
- keep donor decode rounds running while a borrower prefills (prefill in short slices between
  rounds), since most of the donor's slowdown was the borrower's prefill blocking its rounds;
- make the reserve unnecessary by suspending a borrower to the Host tier when a donor needs its
  pages (a product change: active-request preemption).

Every unpinned Device-resident cache entry (node or snapshot tail) owns its page bundle
exclusively, so evicting one returns exactly one page to each pool and the arithmetic is exact.
Exact-frontier tap tails are copied into their own pages for this reason (§7.4). Candidates with a
block another admission is still filling are skipped.

### 6.4 Admit

Admission is the Engine's ordinary binding transaction. `hybrid_sources` quotes the request's
sources in preference order (the chosen snapshot path, then a root start); the Engine passes each
to `start_binding` until one reserves, and `poll_context` completes it. Staging
(`start_hybrid_binding`) runs in the `start_binding` call:

1. Re-validate the quoted snapshot and path. Pin every path node up to `F_s` (removed from the
   device LRU) and pin `s`.
2. Plan the binding's first unit exactly as a checkpoint binding does (a prefill chunk, or for a
   resumed request its replay coverage). Evict from the device LRU until the pools hold every page
   the binding needs: the first unit's growth beyond `F_s`, the private tail page, and one per
   host-only path block and host-only tail. When the cache cannot supply them, the pins are
   dropped and the shortage goes back to the Engine, which reclaims (§9.5) or pauses a younger
   request and tries again. Reserve the lane's StateImage destination slot.
3. If anything is host-only, open a restore batch on the dedicated restore stream (ordered after
   the compute stream's queued work, since destinations may have been read by earlier kernels):
   - host-only blocks: materialize destination pages, adopt them as cache references, mark the
     nodes `Filling`, and copy the slabs in runs of consecutive pages and slabs;
   - host-only tail: the same into a cache-owned page (the snapshot's tail is Device-resident
     again afterwards);
   - host-only image: copy the image slabs straight into the reserved destination slot.
   The batch is enqueued in the order a forward pass reads it (§6.5).
4. Prepare the page-prefix forks: path pages are shared by reference, the growth is reserved, and a
   partial tail gets a private destination page.

Completion (`complete_hybrid_binding`, in the next `poll_context`) builds the lane without waiting
for the copies: the compute stream waits for the restore's prelude, the partial tail is D2D-copied,
the forks commit, and the state is reset, D2D-copied from the snapshot's device slot, or restored in
place. The lane takes over the path pins and the snapshot pin is dropped; a restore batch holds its
own pins on the nodes and snapshot it copies until it lands.

Admission never evicts anything that another sequence has pinned. Evictions come from the device
LRU (§9.1) and complete synchronously: dropping a device copy is bookkeeping, since the data is
already backed up or deliberately discarded.

### 6.5 Restoring

A restore batch never holds its admission. `submit_restore` enqueues it on the restore stream in
the order a forward pass reads it, recording an event after each part:

1. the **prelude**: the snapshot tail bundle, every restored block's backend page, and the image's
   continuation hidden, DFlash local state and MTP KV window (K4V2, NVFP4);
2. then, for each model layer in forward order, that layer's state: a full-attention layer's KV
   planes of every restored block and its KV window, or a linear-attention layer's conv and
   recurrent state. Until 2026-12-21 every layer's window (39.7 MB for 27B) landed in the prelude,
   so a resume's first token waited for all of it.

Each part's copies, one per block and plane, are enqueued with one driver call
(`DeviceKVPagePool::copy_from_host_records`, `core/copy_batch.h`), the Host records named at the
address the device maps them at. Copies
issued one strided transfer per run of consecutive pages and slabs blocked the Engine thread
whenever the restore stream's copy queue was full, so a binding of 750 scattered 27B blocks
(1.6 GB) held the thread for about the copies' own link time, 100-140 ms, and the strided copies
ran at about 15 GB/s against 24 GB/s for the batch; neither restoring in Host slab order nor
taking a run's Device pages together changed that under KV pressure (2026-11-15, §16.14). Host
write-through keeps one strided transfer a call: batched the same way, a cold 182K-token prompt's
4,400 written blocks became 283,000 copies and its first token came 0.6 s later (§16.14).

`land_restore` makes the compute stream wait for the prelude (activation copies the tail and the
MTP bridge reads the backend pages, the hidden and MTP's window) and hands the lane a ticket for the per-layer
events. The lane's first prefill pass waits for each layer's event just before that layer
(`TextContext::run_layers`), so it computes the early layers while later ones are still arriving;
later passes are stream-ordered behind it. The chunk function itself looks the events up by
ticket (`PrefillContext::take_layer_ready`) just before its pass, because `poll()` retires a
landed batch and recycles its events, and program code between chunks polls: a batch already
retired has landed, so the pass has nothing to wait for. A lane released before its first pass makes the compute
stream wait for the whole batch, because the state slot it returns may still be a destination. So does a resume
whose cached state reaches its paused frontier: no pass runs before it decodes, and decode rounds wait for no
restore event.

The index keeps the batch's nodes and tail `Filling`, and the batch keeps them and its snapshot
pinned, until `poll()` (every admission quote, and the block publication after each KV commit)
or `drain()` sees the last event. So no eviction,
dead-KV reclaim or Host write can free a slab or page a copy still reads or writes. Other admissions
skip `Filling` candidates for that short window.

Consequences:

- A Host revisit no longer waits for the host to notice the copy finished: under concurrency that
  was the rest of the other lane's decode round (~12 ms measured), and with an idle Engine a timer
  tick.
- The copy overlaps the restored request's own first prefill chunk: for a long context, the prefill
  of new tokens hides most of a multi-GB restore.
- Other lanes' decode rounds queue behind that prefill chunk as for any prefill. When the chunk is
  much shorter than the copy (a few new tokens after a very long restored context), they can wait up
  to the copy's remaining time once.

Failure: a CUDA error in a restore job is Engine-wide, as today. A request cancelled while staged
(before activation) waits for the restore stream, returns every destination and reservation, and
releases its pins.

### 6.6 Prefetching for waiting requests

When the Device pool cannot hold every conversation, each admission restores most of its path
from the Host tier (the production agent log of 2026-09-26: 2.59 TB, a median 2.7 GB per turn).
For a short turn the first prefill pass waits for those copies, and other lanes' decode queues
behind it. A waiting request usually waited seconds to minutes for a lane or for pages before that,
so its restore can happen during the wait instead.

- While requests wait, the Engine asks a Program that declares `queue_prefetch`
  (`runtime/contract/program_features.h`: every family but Inkling 2) to prefetch for them
  (`HybridResourceManager::prefetch_waiting`), in the order they bind: the FIFO head, then the
  request behind it (hybrid mode does not backfill, §6.3). The Program matches as a quote would,
  takes the source admission would choose, and copies up to 256 of its Host-only path blocks into
  Device pages. They are ordinary cached blocks: `Filling` until the batch lands, then unpinned at
  the MRU end of the device LRU. Admission later finds them Device-resident and restores only the
  rest. One batch is in flight at a time, so the first target with blocks left to copy takes it.
  Until 2026-11-15 only the FIFO head was a target.
- A paused request is not a target. Prefetching its history (over its ledger, up to its paused
  frontier) was built and measured on 2026-11-15: under KV pressure the copies took the pages the
  lanes that had paused it grow into, it then resumed cheaply and paused one of them, and two
  requests paused each other in turn (the agentic replay of §16.10: 31 preemptions in a run against
  1-2 for the control, two requests paused 12 and 15 times; §16.14). Its history is restored at its
  resume, as before.
- Pages come from the free pool and from host-backed cached blocks, least recently used first.
  The target's path is pinned meanwhile. A prefetch never drops a block's last copy, never waits for
  a transfer, and never runs beside an open admission or another prefetch. Active leases may evict
  the prefetched blocks like any cache. For a target that is not the first, room never comes from a
  block a queue hold names (§9.6, `evict_unheld_backed_device_blocks`): those are what the requests
  ahead of it, and it, resume over, and two waiting requests would otherwise take each other's
  prefetched blocks in turn.
- Not during a prefill unit: the worker waits in the driver for a whole unit (a 1,024-token pass on
  the 27B is about 0.27 s), and a request that arrives meanwhile is planned and prefetched for once it
  ends. A prefill wait service that polled the stream instead, planning arrivals and prefetching
  between polls with the copies ordered after a mark taken before each pass, was built and measured on
  2026-11-15/16 and removed: it cost 0.7 % of a cold 27B prompt's prefill in Engine device waits and
  showed no gain in any workload measured (§16.14).
- One batch is about 550 MB for 27B INT8 KV (about 20 ms of PCIe). The Engine retries for the same
  target only while its last attempt copied blocks or the spare room grew, because matching walks
  the whole prompt path; while a target did, the next batch follows in the next cycle (not at the
  next admission event: a head waiting behind long decodes used to get one or two batches in all).
- A request waiting for a lane is planned but not quoted: a quote would wait for the request's own
  landing prefetch (below) on the Engine thread for a request that cannot bind yet.
- A quote whose candidates cross a landing prefetch waits for it (`settle_prefetch`) instead of
  skipping those candidates for a shallower source. A lane's own restore batches are never waited
  for synchronously (§6.5).

In the production log about 57 % of the restored bytes could have been copied this way. The rest
did not fit beside the active sequences while the head waited.

---

## 7. Prefill, taps, decode, finish

### 7.1 Tap planning

`plan_taps(n, base F_s, hints, existing frontiers, Vision exclusions)` returns taps sorted by
position, each `{p, placement}` with `F_s < p ≤ n − 1`, `p` not strictly inside a Vision token span
(a candidate inside one moves to the span start), and no existing or already-planned snapshot at
or near `p` on this path.

Candidates, in priority order:

| priority | source | placement | rationale |
|---|---|---|---|
| 1 | explicit markers (OpenAI breakpoints, Anthropic `cache_control`, C++ `PromptInput` markers) | exact | the client names reuse points |
| 2 | start of the final assistant generation opener | exact | the next turn re-renders the history after it (for example, stripped thinking) |
| 3 | end of tools, end of the leading System/Developer block | exact | compaction and new sessions sharing the preamble |
| 4 | `n − 1` ("prompt tail") | flexible | regenerate / retry of the same prompt |
| 5 | geometric ladder: for k = 0,1,…, `n − G·2^k` (G = `tap_ladder_tokens`), snapped back to a message boundary within the minimum gap | flexible | edits deep in history. Spacing grows with distance, so there are about log2(n/G) taps |

- **Exact** taps split the prefill chunk at `p` (one more forward pass each) and snapshot there.
  Semantic boundaries are where later prompts diverge, so the exact position is worth the split.
  The generation opener's tap in a prompt's last pass is the exception: it is taken inside that
  pass (§7.10).
- **Flexible** taps never split: the snapshot is taken at the end of the chunk that reaches `p`, or
  at the start of the prompt's final chunk when `p` lies in it (the prompt tail always does). A
  chunk boundary costs nothing beyond the snapshot copy.
- Semantic boundaries (generation opener, structural) closer than 64 tokens form one cluster and
  only its earliest position is kept: a short user turn puts the system-block end next to the
  opener, and a snapshot at the system-block end serves new conversations sharing it while the
  next turn recomputes fewer than 64 tokens.
- A snapshot serves every prompt that diverges after it, so proximity only makes a *later*
  candidate redundant: a non-explicit candidate is dropped when an accepted tap, an existing
  snapshot on the path or the base lies at most 64 tokens before it. Ladder candidates keep
  `tap_min_gap` (default `max(1024, chunk)`) on both sides instead. The opener therefore absorbs
  the prompt tail in chat traffic, leaving one split per request.
- Only markers with explicit evidence (a client-named breakpoint) are priority 1. Protocol-automatic
  markers (OpenAI default caching, Anthropic automatic `cache_control`) are planned as structural
  boundaries, but they mark the conversation's latest turn rather than a prefix conversations
  share.
- Explicit and structural taps (not protocol-automatic ones) are published as `Boundary`
  snapshots: conversations may share them, so a lineage moving past one supersedes it only while
  no other conversation has continued from it (§9.3). A cluster keeps this from any member it
  drops.
- A request that resumed from an endpoint snapshot at or past its latest reply's frontier (where
  that reply's generated ids begin, `PreparedPromptData::reply_frontiers` from the template's
  `reply_starts`) proves its client echoed that reply token for token (agent loops, preserved
  reasoning), so its own endpoint serves the next turn and the generation opener is not tapped.
  Measured on a tool-calling agent trace (27B NVFP4, INT8 KV, `--preserve-thinking`), the opener
  split cost about 15 ms of a ~70–130 ms turn TTFT. Requests that resumed from a tap, or from an
  endpoint older than the latest reply, keep the exact opener: their history was re-rendered.
- **The automatic marker beside the opener.** OpenAI's default caching marks the end of the last message's content,
  a few tokens before the opener (on Qwen4-35B-A3B 6 tokens before the prompt's end after a user message and 7 after a
  tool result, where the opener is the last 4). The two form one cluster, tapped at the marker, so dropping the opener
  alone leaves the tap where it was. Qwen4 with resident experts follows the rule above since 2026-12-23 and drops both
  (`without_latest_turn`), on stricter evidence. A reply without reasoning comes back token for token from a client that
  drops reasoning too, so with thinking on some earlier reply of the history must hold its reasoning
  (`PreparedPromptData::returns_reasoning`): otherwise the next reply may reason, come back without it, and find no
  snapshot. A prompt without reply frontiers (raw tokens, or a next-turn pass, §7.9, whose opener hint is the one
  snapshot it exists to leave) keeps its taps, and so does a `/v1/decide` decision, which leaves no endpoint. Measured
  in the [Qwen4-35B-A3B design](qwen4_35b_a3b-design.md#11-prefill), section 11.
  Offloaded experts keep the tap (§17). Qwen3.5 drops the opener alone, so its Chat Completions turns keep the marker's
  tap, inside the pass where at most 8 tokens follow it (§7.10). That costs nothing measurable on the 27B: without it the
  time to the first token changed by -0.03 ms in the median of 64 turns, slower in 31 (2026-12-23, INT8 KV, a chat of 16
  turns to 17.7K tokens, four starts each way), and it leaves a snapshot where a repeated turn starts (IC-D61).
  Where a tap does sit at the marker it stands for the opener in what a resume shows of the conversation
  (`PlannedTap::opener`): Qwen4 then knows that the client does not send replies back, and takes no endpoint after a
  reply shorter than 64 tokens.
- **A reply the template will not echo.** A reply whose reasoning is empty (closed at once, or a lone "\n"
  before `</think>`) renders as `<think>\n\n</think>`, whose "\n\n" the one-pass encoding makes one id (271),
  so the next turn departs from the reply's ids one id before its prompt's end: no snapshot at the prompt's
  end can serve it. Its frontier (`reply_frontiers`) is the first token boundary past that id, so a request
  that resumed short of it does not prove an echo and keeps its opener tap. The next turn after such a reply
  resumes from the generation opener where that request kept one, else from the endpoint the reply's own request
  resumed from (superseded, so the first to be evicted, but served until then). On the owner's two-conversation
  workload (greedy, 2026-11-14) such a turn recomputed 2,134 of a 100,497-token prompt; the cost after this change is
  not measured. From 2026-11-12 to 2026-12-01 the history was encoded apart
  from the opener (candidates ZH-03), which kept the two ids the model generates and left a prompt-end tap
  (2026-11-14) to serve a reply closed at once. It was withdrawn: a client that sends no reasoning back renders
  every past turn this way, and the split gave each of them an id the reference tokenizer does not
  (GitHub #95).
- **Forward snapshots** (`plan_taps`' `opener_near_base`, `PlannedTap::forward`; candidates ZK-03; Flash-Next only).
  The proximity rule above left a conversation of short turns that does not echo its generated turns with a
  snapshot only every other turn: the opener sat less than 64 tokens past the base, so the next turn recomputed
  this one. Unless the request resumed from an endpoint, the opener (or the boundary of its cluster that stands
  for it, when that lies past the base) is now planned however close it is to the base or to the snapshots at or
  behind it, from `kMinimumForwardTokens` (16) past the base, and captured past the lineage's deepest snapshot.
  The endpoint takes the mirror rule: unless the request resumed from an opener snapshot, it is captured from 16
  tokens past the deepest snapshot. A conversation shows which of the two its next turn resumes from (an echoing
  client from the endpoint, a re-rendering one from the opener), so each keeps one image a turn; a first turn
  keeps both. On Qwen4 with resident experts, a short suffix (up to 64 tokens) with reasoning off
  and no evidence of how the client returns replies uses normal tap spacing if it can publish an
  endpoint. This avoids a split for the opener. An identical retry may have to recompute the suffix.
  An explicit breakpoint still takes precedence.
- Hints are the Frontend's existing `message_boundaries` plus the structural boundaries it already
  computes, among them the end of the prompt's last media item (candidates QC-01): a new conversation asking about
  the same pictures or clip resumes past them, and the Vision pass encodes no item that ends inside the reused
  prefix. (Flash-Next measured by Basalt before it: the same 30 s clip in a new chat 2.2 s against 0.37 s.)
- At most `max_new_taps` (default 8 with a Host tier, 2 without) taps are kept per request.
- **Mistral 5 Nano and Muse Glimmer plan two more kinds** within that budget (`plan_paged_taps`, GitHub #126):
  - *The branch*: an exact boundary where the prompt leaves the cached blocks, at least 1,024 tokens past what it starts from
    (Qwen4 plans one too, beyond its budget and with a value test of its own: a prompt that the CPU split reads in one call is not
    cut into two that stream, `prefix::branch_tap`). It cuts a call, so on the model's cost figures the next prompt that parts there must save
    more than that call costs, and the Host store must take a snapshot of its value, asked for on the matched path
    (`offer_sources`). On Nano that is from about 8,200 tokens on in calls of 16,384 (INT8 KV) and 3,300 in calls of 4,096, on Muse always. Measured on Nano (2026-12-26, RTX 5090, `dense8`,
    INT8 KV, medians of three): where prompts share 9,400, 12,500 and 21,000 tokens, the cut costs the second one 0.32, 0.46 and
    0.42 s and saves the third 0.58, 0.70 and 1.30 s. In a full budget the history tap farthest from the prompt's end makes way.
  - *The spread*: with 131,072 tokens or more to compute, flexible taps halve the widest gaps with the budget the ladder leaves.
    None of the taps above makes way for one. The budget counts the snapshots a model takes: Nano serves the history taps of
    one call with one (`plan_prompt_taps`), so its default of 8 leaves some for the gaps, and Muse's leaves none. Taking the ladder's places on
    Muse was tried and not kept: on a prompt of 378,669 tokens an edit in its last tenth would compute 40,200 unchanged tokens
    again in place of 9,200, though over edits anywhere 35,000 in place of 88,700. With 32 taps both are 6,800. On Nano, at the
    default, edits in the last tenth stay at 16,300 and those anywhere go from 98,300 to 30,200, with 16 taps to 16,000.
    (Means, computed from the plans and each model's calls, 2026-12-26.)

Tap placement is a function of the prompt and, for the branch, of the blocks the cache holds; it changes no token of the
reproducible route (the conformance suite's `branch` scenario). With `free-cache-resume`, Qwen4's default, the branch's cut may
change the last bits of what follows it, as any start off the call grid does; without it the tap moves back to that grid. Endpoint snapshots are exact (§7.7).

Exact taps are the only prefill splits of a cached lane. The chat template's rewrite execution
frontiers (after each assistant header, after `<think>`, after the reasoning close) split Legacy
prefill for its rewrite checkpoints and execution provenance. The cache captures nothing there, so
a cached lane ignores them; with the cache disabled, prefill still splits there, and Replay
repeats every split the ledger recorded. Each split is a whole extra pass over the model. A short
chat turn used to prefill as four passes (reuse point, opener, `<think>`, reasoning close). Now it
takes two (to the opener, then the rest), or one when the opener is dropped, unless a client
breakpoint or structural boundary falls inside the new tokens.

### 7.2 Phase-aligned chunked GDN

**Not implemented** (§7.2 and §7.3 together form the zero-split tap). The implemented tap copies
the lane's committed StateImage at a chunk boundary (≈0.25 ms D2D), so only exact taps pay a split.
Build this only if measurement shows the remaining exact-tap split matters. The split the opener's
tap paid in a prompt's last pass is gone another way, without phase alignment (§7.10).

The chunked GDN kernel's intra-chunk grid is relative to the call start. To make every internal
boundary an absolute multiple of 64, the Op gains a `phase = base % 64` parameter:

- The kernel treats the call as if it were left-padded by `phase` virtual tokens with
  `k = 0, v = 0, g = 0, β = 0`. For such a token, `α = exp(0) = 1` exactly and
  `delta = 0 · (v − αS·k) = 0` exactly, so `S ← 1·S + outer(0, k) = S` **bit-exactly**.
- Padded outputs are not written.
- Padding is by predicated loads, with no workspace copy.
- `phase = 0` is the current behaviour, bit for bit.

Prefill chunks remain `--prefill-chunk` tokens long. The **first** chunk after a non-aligned base
is `chunk − phase` tokens long, so every later chunk starts page-aligned. This is one boundary
change in `TextContext::prefill`. A cached lane requests no `prefill_split_frontier_` or
`rewrite_execution_frontiers` split.

### 7.3 Tap Op contracts

**Not implemented** (the design of the zero-split tap, with §7.2).

For each prefill unit with taps `T_u = T ∩ (unit_begin, unit_end]`, `|T_u| ≤ taps_per_unit`
(default 4, bounded by free snapshot slots):

1. **GDN state tap**: `gated_delta_net(..., StateTapSet taps)`. For each tap `j`, the kernel writes
   the FP32 state after absolute position `p_j` for every value head into
   `snapshot_slot[j].ssm_state[layer]`.
   - Stores use `st.global.cs` (streaming) to avoid displacing prefill working sets in L2.
   - Oracle: the FP64 naive recurrence evaluated to `p_j` (op-development §numerical).
   - Exactness criterion: the tapped state is **bit-identical** to the final state of a separate
     call on the same inputs ending at `p_j` with the same phase. Same chunk grid, same
     arithmetic.
2. **Conv tap**: per GDN layer, copy the `kernel_width − 1 = 3` pre-conv projected columns
   `[p_j − 3, p_j)`, taken from the current unit's projection output or the previous conv history
   when `p_j − unit_begin < 3`, into the slot's conv history. Exact copy, exact oracle.
3. **Hidden tap**: the continuation hidden at column `p_j − 1`, stored for completeness. It is
   never used for a full hit (§6.1).
4. **DFlash/DFlash2 ring tap**: after the unit's context K/V materialisation, and *before* the
   ring is overwritten, assemble `slot.ring = ring(positions [p_j − S, p_j))`. Each position comes
   from the pre-unit ring if `< unit_begin`, otherwise from the unit's freshly materialised K/V.
   The materialiser writes this unit's context K/V to a unit staging buffer first; the ring commit
   and the tap gathers both read from it. Exact copy.
   - The DFlash Full (paged) pool is committed through the chunk at unit commit, so its pages
     belong to the tree like Main pages.
5. **MTP**: MTP KV is paged. Tap snapshots carry no MTP state. A resume performs the Program's
   existing MTP bridge from the resumed frontier, as for any Program-resumed frontier today.

If no snapshot slot is free when the unit starts, the tap is skipped and counted
(`taps_skipped_no_slot`). In practice D2H of a slot (≈4 ms) finishes long before the next unit
(≥0.3 s).

### 7.4 Tap publication

At the chunk boundary the tap takes a staging device snapshot slot, copies the lane's committed
StateImage into it (including the continuation hidden of column `p − 1`, which prefill keeps while
taps remain) and waits as a **pending tap** of the lane. It is published as soon as the blocks it
anchors on are committed tree nodes:

- the anchor `p/64 − 1`, which for an MTP backend (one token behind the text frontier) commits
  only after the next chunk even when `p` is page-aligned;
- for `p % 64 ≠ 0`, block `p/64` as well, whose first `p % 64` columns are copied into a
  cache-owned tail page, so every cache entry keeps an exclusive page (§6.3).

Publication creates a `Snapshot{Tap}` with `device_slot` = the staging slot and enqueues D2H
write-through of the image (and tail) into host slabs; `live_snapshots_below++` along the path.
Once write-through completes, the slot becomes an **evictable device snapshot** (§9.2). A finishing
lane publishes its remaining pending taps from its own last page, or drops them.

A flexible tap skipped for lack of room (no Device snapshot slot or state image) stays planned and
is retried at the next chunk boundary, deeper, as flexible taps may move (after NInfer, 2026-11-14),
until one is taken or the prompt ends; an exact tap is not, since its value is its position. Staying
planned keeps it a read YE-01 projects the DFlash2 ring for, so the ring is whole at the retry (a
separate retry flag would have found it incomplete past the window). A retry counts no second skip;
one taken is counted in `taps_retried`. Mistral 5 Nano and Muse Glimmer plan one replacement, where the next call ends
(`retry_paged_tap`); refused too, it counts as a second skip and gets none.

### 7.5 Recomputed region

When `F_s < 64k`, blocks `[F_s/64 .. k)` already exist in the tree but are recomputed, because the
recurrent state must be rebuilt. The sequence writes them into its own private pages. At block
commit (§7.6), each such block finds the existing node. When no other sequence maps its Device copy
and no transfer reads it (the node is unpinned), the node adopts the sequence's page and its old copy
returns to the pool, so a recomputed block never occupies two pages. Pinning the old copy beside the
private page would turn evictable cache, which admission counted as room, into a second resident
page per block: a long replay in a pool sized to one context would then exhaust it before its first
decode unit. Where the copy is pinned, by another sequence that computed or mapped the block beside this one, the sequence's
row maps the cached page from there on, behind its queued work, and its private page returns to the pool: the block would
otherwise hold two pages until both sequences had ended, and the longer one would meet the end of a pool of one context below
its limit. A page stays private (`Duplicate`, freed at finish) while a restore still fills the cached copy, and with
Qwen4's MTP drafter where the block's last MTP cell encodes another next token. A Host-only node likewise adopts the
recomputed page as its Device copy.
A recomputation need not repeat the earlier bits: the default route's kernels depend on the call's
width, and a resume recomputes on another call grid. So when an unpinned node adopts the page, its
Host copy of the earlier computation goes, and the write-through backs the new page; otherwise Host
restores and saved files would serve the earlier bits beside snapshots taken from the new page. A
pinned node keeps its Host copy, whose slab a restore copy may be reading. `--reproducible`
recomputes identical bits, so there the drop changes nothing but a Host write. For that to hold, the Qwen families
publish on that route only what whole prefill calls computed, up to the last multiple of the prefill chunk the prompt has
reached: the blocks of a prompt's shorter last call may differ from those a longer prompt computes there, and a sharer
would read them. Nothing is lost, as a request resumes only at those positions. KV-write elision,
which maps the existing pages and discards those writes, is an optional optimisation (§12.4).

### 7.6 Block commit (prefill and decode)

After any commit that advances every enabled pool's committed frontier across a block end
`64(b+1)`:

- If `child(N_{b−1}, key(b))` exists with a pinned Device copy: the sequence's page stays private
  (`Duplicate`). If it exists host-only, or with an unpinned Device copy, it adopts the sequence's
  page as its Device copy (the unpinned copy is released). Otherwise **insert** a node owning the
  sequence's page. The node stays pinned for this sequence.
- D2H write-through of the lane's Device-only nodes is enqueued as soon as a snapshot covers them:
  when a tap covering them publishes (Qwen3.5) or is taken (Qwen3.8-Flash-Next), and, for the blocks
  past its last tap, when the lane releases its path (finish, abort or cancel), before the nodes
  become evictable (continuous write-through since 2026-11-15, §16.13; one batch at release before).
  Each write coalesces runs of consecutive pages and slabs into one strided copy per plane (batched
  as one copy per block and plane, as restores are, it cost a cold prompt's first token 0.6 s,
  §16.14), and pinned nodes need no backup yet.
  A block with no snapshot at or below it is not written (2026-11-15): no resume can pass through it, so
  its Host copy would only hold a slab until the dead-KV sweep (a prefill cancelled past its last tap, a
  generation that left no endpoint). When such a write lands, its blocks join the Device LRU deepest first.
  Room-making (a binding's, a unit's reclaim) waits for a transfer only while one alone holds a Device block,
  and then for the oldest Host write or prefetch, never for another lane's restore, whose blocks stay mapped.

The block-table row is unchanged, so no GPU work is needed.

Only committed tokens count. Speculative provisional lead, rejected columns and MTP/DFlash lag are
excluded by requiring every enabled pool's *committed* frontier (paged-kv §9.1).

Decode blocks become cacheable the moment they fill. A later request that shares a long generated
output, such as an agent re-sending the assistant turn, can resume from the endpoint snapshot
(§7.7).

### 7.7 Finish and cancel

At terminal settlement (Finish, or Cancel after at least one committed unit):

1. If the request is cache-enabled, every pool has committed the frontier (the backend up to its
   own frontier, `F_end − 1` for MTP) and `F_end − (deepest snapshot on path) ≥ 64`, or the deepest
   snapshot is the one the lane resumed from (its pause's capture or the previous turn's endpoint,
   not a shared `Boundary`), which the endpoint supersedes and so replaces at no extra image
   (2026-11-14: a DFlash2 turn resumed 57 tokens before its end and its next turn recomputed them):
   - The active StateImage itself becomes the snapshot image (frozen, no copy) in a device snapshot
     slot; if none is free, one is evicted (§9.2), otherwise the endpoint is skipped.
   - The partial last page (`F_end % 64 ≠ 0`) moves to the snapshot as its tail. There is no COW,
     because the writer is terminating. The backend page keeps its own committed extent.
   - Publish `Snapshot{Endpoint}` and enqueue D2H write-through of the image and tail.
2. For every pinned node: `active_refs--`. A node that reaches 0 goes to the device LRU tail
   (§9.1), inserted in **reverse block order**, so deeper blocks are evicted before shallower
   ones.
3. Free `Duplicate` and growth pages. Release the active state slot.

`Disabled` requests (Serve warmup, `--no-prefix-reuse`) never insert nodes or snapshots.
Their pages are freed at terminal.

### 7.8 Withdrawal after non-finite logits

A row whose sampler found no finite logit (`PendingRowFailure::NonFiniteLogits`) fails its request
alone. The state that produced it may be non-finite as well, and the request has already published
blocks and taps as it went (§7.4, §7.6): a resend, or any request sharing the prefix, would resume
from them and fail again, and `--prefix-cache-file` would carry them across restarts. So the commit
that releases the row marks its lane, and the release withdraws what the request published past its
resume point (every family; Qwen3.5 `hybrid_withdraw`, Qwen4 `prefix_withdraw`, and Inkling 2, Mistral 5
Nano and Muse Glimmer through `CacheLedger::settle`, `runtime/prefix_cache/cache_ledger.h`):

1. The lane keeps, while it runs, the nodes whose Device copy is its page (`InsertResult::
   device_attached`: inserted, or an existing node that adopted its page) and the snapshots it
   created (Qwen4: its capture ids, resolved once they land). A marked lane writes no blocks
   through to the Host tier and publishes no endpoint.
2. After the lane releases its pins, the cache's transfers land (a capture or Host write pins what
   it reads), then `PrefixCacheIndex::withdraw` removes each snapshot and each node with its whole
   subtree and every snapshot anchored there: a later request that extended the path computed over
   those pages. What the request merely matched (the reused prefix, a duplicate block left private)
   stays, so a resend resumes from what was cached before it; the snapshots the request's captures
   superseded (its resume source and earlier taps) are unsuperseded, since superseded snapshots are
   evicted first and give up their Device slots first.
   Where entries are left and the SSD tier has jobs in flight (a write-back pins its entries), those
   land and the removal runs once more: left for a later release, the entries stayed matchable, and a
   resend resumed from them (`withdraw_failed`).
3. An entry another sequence still pins stays in the Program's pending withdrawal; the
   unpinned snapshots below a pinned node go at once, so no admission resumes from them. Every later
   lane release, and every save of the cache file, retries the rest (stale references are dropped). The
   release lands the transfers in flight before it retries: its own lane's last copies run over the blocks
   it shares with the pending entries, and until 2026-12-22 they kept them pending, so each request over
   that prefix lost its snapshots at its own release. A
   save first lands every SSD transfer (a write-back pins its entries until then) and only then retries,
   so a transfer's pin never carries a failed entry into the file; an entry a live lane still pins defers
   a periodic save (the cache stays dirty) until the release removes it (`settle_for_save`).
   The pending list is discarded whenever the cache is emptied: none of its references names an entry
   of the rebuilt index, whose generations start past the old one's (`first_generation`).
4. With a cache file attached, the next save (periodic or at shutdown) rewrites it, and a file saved
   since the request's admission, which may hold its entries, is deleted at once: a restart before
   the next save starts cold rather than from them.
5. A pause hands the record of step 1 to the request's resume state, and the resume's binding puts it
   on the new lane, so a failure after a resume withdraws what was published before the pause as well
   (until 2026-12-22 only Inkling 2 did). Where the record names captures by id, their results stay
   known while the resume state lives (`runtime/prefix_cache/paused_captures.h`); the Engine drops the
   state of a request cancelled while paused, and the next lane release forgets its ids. What such a
   request published stays.

The Engine conformance suite's `withdrawal`, `paused` and `paused_prompt` scenarios
(`tests/models/conformance`) hold every family to this section.

Qwen4's release swallows exceptions; if a withdrawal throws, the whole cache is emptied once no
lane maps it (the step a recoverable failure already uses). Qwen3.5's release terminates on an
exception, as every release path there does.

### 7.9 Next-turn prefill

The endpoint (§7.7) serves a next turn only when that turn renders the reply as the tokens the model
generated. It does not when the template re-renders the reply (Qwen3.5's and Qwen3.6's templates drop
earlier reasoning once a new user turn follows, as does `preserve_thinking: false`: the turn resumes
at the TurnClosure tap of the first assistant message after the previous user turn and re-prefills
that whole tail), and it never does without `free-cache-resume` (the reproducible route, and
configurations not qualified for it: no endpoint and no decode-computed block is published, so every
next turn recomputes the previous reply from the opener's grid tap). The next-turn prefill moves that
work into idle time (candidates §24 TF-02; TensorFold's `warm_quiet`). Measured need (2026-10-27,
`.local/review-2026-10-27/reports/tf02-count.md`): on the default route with Qwen3.8's template and an
echoing agent client 94 % of continuing turns resumed from the endpoint and none diverged inside a
reply, so the pass is a no-op there; for a stripping template the same traces estimate 37.5 % of
continuing turns re-prefilling a mean 3,000 tokens; on the reproducible route every continuing turn
re-prefills the reply (Flash-Next estimate: 0.21 s per turn). Not yet measured with the pass.

Qwen3.8-Flash-Next: off by default and refused on its reproducible route. In
`infernix_qwen4_prefix_cache_real_test --next-turn` (2026-10-27, fast paths off, 512-token calls) turn 2 resumed
at the pass's grid tap 2192, inside the cold run's call [2048, 2215), and differed from an uncached run at its 16th
token (the default route passed its checks). Its reproducible route then resumed on a 16-token grid, assuming every
prefill route width-invariant, and several are not (model-quality.md §6.7: the 23 tokens after 2192 ran in a narrower
call than the cold prefill's). It also left a tap where a lane ends (the pass's end, a cancelled prompt):
`infernix_qwen4_resume_cold_real_test` failed with such taps (mean |dlogprob| 0.0011 over its teacher-forced
readouts, both drafters; 0 without them), each readout resuming at the previous one's end and prefilling one token. Both
are fixed: no tap where a lane ends, and since 2026-10-27 Flash-Next's reproducible route taps and resumes only on the
prefill-chunk grid, as Qwen3.5's does (`infernix_qwen4_resume_width_real_test` resumes from taps placed off it).

- **Input.** After a reply that ended on its own, `infernix-serve` appends it to the request's lowered
  conversation as the client receives it (content, reasoning, tool calls) and calls
  `Engine::prefill_next_turn`. Only the latest reply is kept: a newer one replaces it.
- **Render.** A preparation thread renders it with `PromptContinuationMode::NextTurnHistory`: the
  template renders the messages followed by the next request's first message (a tool result when the
  reply calls tools, else an empty user turn), and the prompt is cut after that message's
  `<|im_start|>`, a control token every next turn shares. The reply's block must end exactly where the
  next one begins. The history end (one token before the prompt's end) carries an exact opener hint
  (§7.1). So the history is reasoning-stripped exactly where the next request strips it. Text only.
- **Start.** The worker starts it once the Engine has had nothing pending, resident, paused or binding
  for `next_turn_prefill_quiet` (default 150 ms) after the later of the reply and the end of its last
  busy worker cycle (settlement included; idle wakeups do not move it): an
  internal request (no consumer, no outstanding capacity, one output token that is discarded) pushed
  to the empty queue. A submitted request drops a turn not yet started, and so does a later reply's
  registration, at once, even while that reply is still rendering (candidates EA-04).
- **Skip.** At admission, when the best source already holds all but one block of the history's
  deepest reusable frontier (the history end; without `free-cache-resume` its grid position, the
  Program's `hybrid_resume_grid()`), the request ends before binding: the echoing agent loop's
  endpoint already covers it.
- **Run.** It is an ordinary request: the same binding, prefill path, taps, block commits and finish,
  so it publishes what any request with that prompt publishes; on the reproducible route its calls,
  taps and published state are on the grid, and the next turn's output equals an uncached run's.
- **Yield.** At every worker boundary, before the queue is read, a waiting, paused, binding or
  resident request cancels a running pass, which ends at its next unit boundary as a cancellation
  does: a request waits at most one prefill unit. A consistent abort leaves the state reached: the
  endpoint at its frontier, or, without `free-cache-resume`, a tap there when the frontier is
  prefill-computed state on the grid (Qwen3.5 `hybrid_publish_endpoint`, Qwen4 `prefix_finish`; the
  same holds for a client's cancellation). Qwen4 abandons a layer-walk span it stops inside
  (§19.3.8), keeping only what was published before the span. Its expert-frame loans (stream lease,
  wide work) return with the lane as for any cancelled prompt.
- **Cost.** GPU work when no next turn comes, Host slabs for its snapshot (ordinary eviction
  applies), and on offloaded-expert models the expert traffic of its prefill.
- **Observation.** `RuntimeStats::next_turn_prefills_{started,completed,yielded,skipped,dropped}` and
  `next_turn_prefill_tokens`; the serve `throughput` record's `context_cache.hybrid.next_turn_prefill`.

### 7.10 The pair window: the opener's tap without a split (Qwen3.5, 2026-11-17)

A conversation whose client does not echo the model's replies token for token (it drops the
reasoning, or sends its own text) re-renders the history at the generation opener, so every
continuing turn plans the opener as an exact tap (§7.1) 2-8 tokens before its prompt's end, and
its last pass used to run as two: the head to the opener, then the tail. Now that pass runs once
(`TextContext::set_prefill_pair_tap`), and the tap is written inside it:

- **GDN layers.** Projections, gating, normalization and the output projection run once over every
  column; only the convolution and the recurrence run twice, the head from the lane's source state
  into the tap's state image and the tail from that image into the lane's destination. Each call's
  chunk grid starts at its first column, as in the two passes, so the tap's convolution and
  recurrent state are the cut's for the same inputs. Attention and the FFN (MoE, offloaded
  experts) run once.
- **The rest of the image.** The continuation hidden of the column before the tap (YC-01's trimmed
  last layer reaches back to it: a tail of at most 8 tokens stays within its ~20 columns), and with
  a DFlash drafter its local ring: the head's columns are appended, the ring is copied to the tap's
  image, then the tail's columns are appended. The tail's append writes its bindings on the device,
  since the first append's pinned ingress may not have been read yet. MTP needs nothing: a tap
  carries no MTP state (§7.3), and a resume bridges the position before it.
- **Room.** The tap's Device snapshot slot, state image and supersessions are taken before the pass
  (`hybrid_reserve_tap`; `hybrid_tap_due` decides the tap without consuming the plan). When every
  slot still holds one of the previous request's snapshots whose Host copy is landing, the copies
  that landed are published (a non-blocking poll) and the room asked for again; still without room
  the pass is cut as before and the capture after its head pass tries again. Nothing waits on the
  Engine thread. A failed pass gives the room back. The image is published after the pass with the
  cut's checks (`hybrid_publish_reserved`).
- **Where.** Free cache resume only (the reproducible and lossless routes cut on the chunk grid and
  take no exact opener tap), a prompt's last pass, a tail of 2-8 tokens, a head of two or more, no
  other exact tap in the tail, no Vision. A KV format with an exact recent-key window copies the window to the tap's
  image after the pass: the tail is at most 8 tokens, so the 1,024-slot ring still holds the 769 positions before the
  tap that a resume there can read, and the tail's own slots are rewritten before a query reads them.
- **Numerics.** The convolution and recurrence are the cut's calls on the same inputs, but the head's
  projections, attention and FFN run at the pair's width, and the tail's columns take the head's
  routes. Where the head's kernels take the same routes at both widths the tap's state is the cut's:
  in the real test (heads of about 200 columns, a cold turn and a resumed one; no drafter, DFlash2,
  MTP) the turns resuming from the pair's taps generate the cut's tokens. A resumed 77-column head
  paired to 84 is not: on the served A/B below its next turn generated other tokens in 5 of 6
  conversations from the same resume point. The default route's text can therefore change after a
  paired turn, as after any cut that moves (free cache resume already makes the bits depend on
  where the cache cuts the prompt); the reproducible and lossless routes are untouched.
- **Measured** (RTX 5090, `infernix-serve`, `--kv-dtype int8 --prefill-chunk 4096
  --preserve-thinking`, six four-turn conversations with fixed replies, alternated passes, server
  time to first token on the turns that take the opener tap, pair against cut, medians):

  | artifact, drafting | passes | turn 1 | turn 3 | other turns |
  |---|---|---|---|---|
  | 27B NVFP4, off | 8 | 21.8 against 37.3 ms (6 of 6) | 23.2 against 38.0 ms (5 of 6) | +0.3, -0.1 ms |
  | 27B NVFP4, `--spec auto` (DFlash2) | 8 | 30.4 against 45.0 ms (6 of 6) | 31.3 against 46.3 ms (5 of 6) | -0.2, +0.7 ms |
  | 35B-A3B, `--spec auto` (MTP) | 4 | 23.5 against 28.7 ms (6 of 6) | 24.0 against 29.1 ms (4 of 6) | +0.3, -0.1 ms |
  | 122B NVFP4 (offloaded experts), `--spec auto` (MTP) | 4 | 377.8 against 402.9 ms (6 of 6) | 301.5 against 329.2 ms (6 of 6) | +2.0, +2.6 ms |

  The turn 3 not faster resumed elsewhere in one arm (a reply's first token decides whether a
  prompt-end tap forms, and the replies differ). The 122B's other turns run the same code in both
  arms; its turn 0 (+2.0 ms, -1.9 to +7.9) shows the spread. Decode on requests whose replies the
  arms share: 82.3 against 82.3 (27B, off), 761 against 766 (35B), 96.1 against 93.2 tok/s (122B).
  Replies equal to the cut's: 19 of 24 (27B, off), 18-19 (27B, DFlash2), 19-20 (35B), 13 (122B).
  These rows ran with a form that waited for the oldest Host write when no slot was free (no opener
  turn was cut); the poll that replaced it, so that nothing waits on the Engine thread, cut 1 of 48
  opener turns in four further passes. Rejected forms on the way: the room taken before the pass
  with no fallback lost a tap when no slot was free (its next turn recomputed from an earlier
  snapshot); only the image before the pass and the slot after it never paired (only a slot's
  eviction frees an image); the room before the pass with the cut as fallback and no poll cut 13 of
  48 opener turns; the wait (it can block every lane behind another lane's Host writes).

---

## 8. Engine and API

### 8.1 Program API

```cpp
struct SourceCandidate {                    // a quote of the path and snapshot to resume from, or a root start
    std::uint32_t reused_tokens;
    std::shared_ptr<const detail::HybridQuoteImpl> hybrid;
    PrefixReusePath reuse_path;             // Root unless a cached path was chosen
    std::uint32_t cached_block_tokens;      // cached full blocks, reusable or not (diagnostics)
};
[[nodiscard]] std::vector<SourceCandidate> hybrid_sources(const RequestBasePlan&,
                                                          const ResumeState* resume);      // §6.1-6.3
[[nodiscard]] bool hybrid_reclaim(runtime::ContextResourceUsage shortage);                // §9.5
[[nodiscard]] std::optional<std::uint32_t> hybrid_prefetch(const RequestBasePlan&,
                                                           bool spare_only = false);       // §6.6
[[nodiscard]] std::uint32_t hybrid_prefetch_room() const noexcept;
void hybrid_hold_queue(std::span<const RequestBasePlan* const> queue,
                       std::span<const ResumeState* const> resumes);                     // §9.6
[[nodiscard]] std::uint64_t hybrid_cache_epoch() const noexcept;                         // §9.6
void set_hybrid_cost(const runtime::prefix_cache::CacheCostModel&);                       // §6.2
void set_hybrid_coalesce_wait_limit(double seconds);                                     // §12.2
[[nodiscard]] runtime::prefix_cache::PersistResult attach_hybrid_cache_file(...);        // §5.5
[[nodiscard]] std::optional<runtime::prefix_cache::PersistResult> hybrid_shutdown_save() const;
[[nodiscard]] HybridPrefixCacheStats hybrid_stats() const noexcept;
void shutdown_cleanup() noexcept;           // orderly stop: write through, save, then clean up
// Shared: start_binding (dispatches on SourceCandidate::hybrid), poll_context, reserve_units,
// start_pause, advance_prefill, advance_prefill_group, advance_replay, decode, commit, finish, abort.
```

Taps are internal to prefill. `finish` publishes the endpoint into the tree;
`abort` publishes it too when the lane's committed state is consistent.

### 8.2 Engine

The Engine core owns scheduling, binding, incremental unit reservation, preemption and commit
orchestration; its `HybridResourceManager` connects them to the Program's index, where retention
policy lives:

- `candidates` returns the Program's hybrid sources; empty while a prefilling sibling is about to
  publish the snapshot the request should resume from (§12.2), which leaves the request queued.
- `reclaim` evicts cached Device blocks (`hybrid_reclaim`); when nothing is evictable it reports
  `Blocked`, and the Engine pauses a younger request. A binding whose shortage evicting the cache
  cannot cover while another lane holds KV says so (`BindingReservation::reclaim_cache` false): the
  Engine then evicts nothing for it, pausing a resident for a resumed request and deferring a fresh
  one, and the binding itself makes no room (it would evict the cache, the waiting request's own
  prefetched path among it, and wait for every transfer on each admission pass).
- A pause publishes the lane's state at its committed frontier as the request's resume point (§16.10),
  whenever that state is consistent and its DFlash2 ring whole; the paused request is quoted over its
  whole ledger (`hybrid_sources` with its `ResumeState`), takes its deepest source and recovers by
  Replay past it, which is nothing when its pause snapshot is still cached. An MTP lane's Replay
  bridges its drafter from the snapshot's continuation hidden, which every image holds.
- While the FIFO head waits, the Engine asks for a prefetch of its Host-only path (§6.6).
- After each admission pass the Engine passes the queue to `hold_queue`, which recomputes the
  Program's queue holds when the queue or the snapshot epoch changed (§9.6).
- A waiting request retains no source (queue holds only order eviction), and a lane that frees
  quotes the tree again. A stale quote binds as an invalid source
  (`BindingReservation::source_valid` false), so the Engine moves to its next candidate; a shortage
  the pools could hold at all lets the request wait for resident progress.
- `HybridPrefixCacheStats` feed the `throughput` record's `context_cache.hybrid` object.
- When idle, the Engine runs the next-turn prefill of the latest finished reply as an internal
  request and cancels it for any real request (§7.9).

### 8.3 Frontend and protocol mapping

- `PreparedPrompt` carries `block_hashes` and `tap_hints` (sorted `{position, priority}`).
  `PromptIdentity` keeps the rewrite frontiers, which only split prefill so Replay repeats the
  decomposition.
- `ContextCacheHints` carries the markers and `allow_engine_automatic_shared_prefixes`:
  - explicit-evidence markers map to priority-1 tap hints, automatic protocol markers to
    `Automatic` hints (planned as structural, published as ordinary taps);
  - `allow_engine_automatic_shared_prefixes` false (a protocol write-policy mode) withholds only
    the Engine's tool-boundary marker. There is no session key: content addressing finds session
    chains.
- External protocol behaviour:
  - OpenAI `prompt_cache_*` and breakpoints, and Anthropic `cache_control` validation, limits
    (four distinct breakpoints) and error cases are unchanged.
  - Breakpoints mean "tap here" (priority 1). Protocol write-policy modes
    (`mode:"explicit"`, Anthropic `cache_control`-only requests) do not suppress automatic taps:
    taps are cheap and content-deduplicated, so markers can only add reuse.
  - `cached_tokens` and `cache_read_input_tokens` report `reuse_tokens`. The streaming
    `message_start` timing is unchanged, because the quote fixes the value at admission.

---

## 9. Eviction

### 9.1 Device KV (LRU, tail-first)

- One intrusive list of `Cached` device pages whose owner has no refs and no pins: nodes with
  `active_refs == 0 && restore_pins == 0`, and snapshot tails with `restore_pins == 0`. A pinned
  snapshot (an image or tail transfer in flight, or a quote being bound) pins its anchor path, so
  an unbacked eviction (§9.4) never removes a subtree that holds it.
- On a hit, touched nodes move to the MRU end.
- On release, nodes are appended in reverse block order.
- Allocation pops from the LRU head:
  - **Host-backed** entries (host `Resident`): drop the device copy. Free.
  - **Unbacked** entries, which occur only when the host is disabled, full, or write-through is
    still filling: the node loses its last copy, so apply §9.4.

Two lists are kept, *backed* and *unbacked*, and backed entries are always consumed first.

**Dead blocks first (2026-11-15).** A block with no snapshot at or below it and no holder can serve
no request (a resume needs a state image). Host eviction leaves such blocks behind on the Device when
it removes a snapshot and drops its path's Host copies, and as unbacked entries they used to go after
every backed copy, queue-held ones included: live conversations lost their Device KV, a Host restore
at their next turn, while dead pages kept theirs. Dead blocks have two lists of their own (backed,
unbacked), which every eviction empties before it takes a block a snapshot still needs, held or not; a
backed-only eviction takes the dead backed ones. A block moves between its lists as its snapshot count
changes, so a pop stays O(1) (`PrefixIndexOperations::device_list_probes`).

### 9.2 Device snapshot slots

Slots hold at most `D` images. A sequence about to snapshot past its previous snapshot (the one
it resumed from, or its previous tap in the same prompt) supersedes it first (§9.3), so the slot
comes from its own lineage when it can. If the new snapshot is then not published (no slot, no
StateImage, a dropped tap, a full snapshot table, a failure while publishing), the supersession is
undone: the previous snapshot stays the lineage's resume point, unless the sequence has published
a deeper snapshot since. Left superseded, it was the first Host victim, and the conversation's
next turn resumed from nothing. A tap or endpoint takes a slot in this order:

1. a free slot;
2. a slot owned by a superseded snapshot, oldest supersession first; the snapshot keeps its Host
   copy or, without one, is deleted;
3. a slot owned by a Device-only snapshot (no Host copy: the Host tier is full, disabled or
   evicted it): the one with the lowest GDSF priority (§9.3), when the new snapshot's estimated
   priority (no hits, and the blocks since the sequence's previous snapshot its own) is at least
   as high, or when Device-only snapshots own every one of two or more slots. The snapshot is
   lost, and `L` rises to its priority;
4. the least recently hit Host-backed snapshot's slot, which loses only its Device copy.

Otherwise the tap or endpoint is skipped and counted (`device_slot_refusals`,
`taps_skipped_no_slot`, `endpoints_skipped`). A Device-only owner's slot is its last copy, so value
decides there rather than recency: least-recently-hit eviction let a short request's snapshots
push out the snapshot a long conversation resumes from, and taking Host-backed slots first left
owners that Host eviction had made Device-only in their slots for good (§16.5). With `D ≥ 2`,
Device-only owners hold at most `D − 1` slots, though: `L` rises only on an eviction, so owners worth more than every
new claim (a long prompt's hot snapshots after Host write-back stripped their Host copies) kept all
`D` slots for the rest of the session, and no new conversation could publish a snapshot (issue
#29). The most valuable keep their slots; the last one rotates. A rotation takes an owner worth more
than the claim, so `L` then rises no further than the least valuable retained snapshot's priority
(2026-11-15): raised to the rotated owner's priority, every new snapshot lifted `L` by a hot owner's
value and the Host tier's snapshots aged as fast as slots turned over.

### 9.3 Host (superseded snapshots first, then GDSF; dead-KV first)

(With an SSD tier, Host copies the SSD also holds go before anything is lost: §5.7 gives the order.)

**Supersession.** In a conversation the next request resumes from the newest snapshot of its
lineage, not from the one the current request resumed from. When a sequence is about to publish a
deeper snapshot on its path, the snapshot it resumed from becomes *superseded*, and so does the
previous tap it captured in the same prompt when the new snapshot is a tap, before the new snapshot
takes a Device slot or Host slabs: only a request diverging before the newer snapshot (a retry, an
edit) can still use them. The endpoint leaves the prompt's last tap retained, since a next turn
whose template re-renders the reply (stripped thinking) resumes from that tap. A hit on a superseded
snapshot retains it again, until that lineage moves on. A `Boundary` snapshot (a tap at a client
breakpoint or structural boundary, or at the divergence of coalesced requests, §12.2) may be shared
by conversations, so it is superseded only while no other conversation has continued from it: while
the tree below it is a single chain. Until then it is just its lineage's snapshot.

**A turn's own start is kept (every family; Qwen3.5 and Qwen4 since 2026-12-23).** An endpoint that is its turn's only snapshot does
not supersede the one the turn resumed from at once: until the next turn resumes at the endpoint, this one may be asked for
again (a regenerated, changed or cancelled reply), and it starts there. `keep_behind` records the source with the
endpoint, and the first counted hit on the endpoint supersedes it, with the endpoints passed (a decision's hit does not: it
leaves the conversation where it is). So a conversation holds two images between turns. A source superseded at once was the
first a full Host tier gave up, and a repeated last turn then recomputed most of its conversation. Of the pair the source
is the cheaper: a kept endpoint is valued at a quarter of what it saves (`kRepeatShare`; 2 to 4 % of recorded agent turns
were repeated), without its hits and never above the new endpoint, and that endpoint as if the source were gone. It gives
way at once where the endpoint would otherwise find no room. A conversation's first reply, which follows the prompt's own
snapshot and keeps no start, competes in a full tier by its value alone: the few tokens it saves are then worth less than
another conversation's start. A turn that pauses while it writes keeps its start behind the
pause's snapshot, and its endpoint takes it over (`kept_source`). The link is not saved in the cache file: after a restart
the source is an ordinary retained snapshot. On Qwen3.5 without a Host tier the source is kept only while a Device slot is free:
its slot would else be another conversation's only snapshot.

**One snapshot a turn (Mistral 5 Nano, Muse Glimmer 1.5 and Inkling 2; 2026-12-27).** A turn that took a snapshot at its
prompt's end has two after its reply. The endpoint keeps the first behind it in the same way (`PrefixCache::Capture::turn_start`),
so the hit that continues the reply supersedes it, as Qwen4's endpoints do with the opener tap. Until then it stayed retained
beside the endpoint for good, though nobody whose replies come back reads it. A boundary stays, and so does every such snapshot
where the Host tier holds fewer than 32 images (`kImagesForOneATurn`). Leaving out the snapshot at the
prompt's end for a client known to send its replies back was tried on Muse Glimmer and dropped: it won 0.5 ms a turn, and
the one turn in eleven whose reply did not come back token for token computed 328 tokens again, 21 ms. A request that leaves no endpoint (a decision, one token, the idle pass) keeps its own.

The idle pass (§7.9) does not move the conversation on either: what it resumed from, the turn's tap, its reply's endpoint or its
start, stays behind the pass's own snapshot until a client's request resumes there, and that hit supersedes the whole chain.
The pass took its snapshot from the history as the next prompt will hold it, so a tap kept so is valued like a kept endpoint
(`covers`). A pass that takes several snapshots hands it on to the latest, where the next turn resumes. It gives way at once
where the pass's snapshot would otherwise find no room.

**Passed endpoints.** When a lineage supersedes the snapshot it resumed from, every `Endpoint`
whose nearest snapshot above it is that one, that has never been resumed from, and whose path the
lineage's tokens leave before reaching it, is superseded too, first. Such an endpoint serves only an
exact replay of its reply, and the conversation that went past its parent did not send one: a
client re-rendering the reply (stripped or normalized thinking), a retry, or a branch. Endpoints
resumed from (exact-replay clients) are left retained, and so is everything below a `Boundary`
parent, whose endpoints may be other conversations'. Without this, a re-rendering conversation's
endpoints were never superseded: Device-only they held their slots for good, and the lineage's own
resume point became the only superseded owner, the first to go.

Allocation of `k` slabs:

1. **Dead KV sweep**: pop host-resident nodes with `live_snapshots_below == 0`,
   `active_refs == 0` and no pins, leaves first. These can never produce a hit.
2. Otherwise evict the oldest superseded snapshot entirely (both copies; `L` is unchanged), then
   repeat step 1.
3. Otherwise evict the retained snapshot with minimum `H`, then repeat step 1 (its exclusive path
   has just become dead). Update `L := H(victim)`. A victim still complete on the Device (image in
   a device slot and tail resident) only gives up its host copy and stays restorable.

A snapshot image write stops at step 3 when the victim is worth more than the new snapshot
(`H(victim) > H(new)`): GDSF never inserts what it would evict next, and the new snapshot stays
Device-only (§9.2). `H(new)` charges only for the blocks no other retained snapshot keeps, as `H` of those
there does (`estimate_priority`). Until 2026-12-23 it charged for all past the snapshot the request resumed
from. Conversations that share their opening (a system prompt, tools) without a snapshot at its end were then
each worth less than every one in the tier, and since `L` moves only on an eviction, a full tier refused all
new ones for good (Nano, a tier of 1 GiB, 45 conversations with one tool: the first 30 stayed and none after them was kept). `L` also
rises to `H(new)` when a new snapshot is refused for its value, as if it had been stored and evicted next: a conversation resumed
from `h` times outlasts `h` new ones of its size, not every one.

A KV block write (write-through) takes a slab only from what no resume needs: free slabs, dead blocks,
copies the SSD tier also holds and superseded snapshots. It never evicts a retained snapshot. Without an
SSD tier it also leaves one image and its tail free for the lineage's next capture (with one, a capture
makes its room losslessly, §5.7). A block it cannot place stays Device-only and is written by a later
release if room appears. The block's Device copy serves until it
is evicted, while a retained snapshot's Host image may be its only copy (always on Qwen3.8-Flash-Next).
Before 2026-11-23 these writes had an infinite claim: on a tier smaller than one conversation's blocks
plus an image (1 GiB holds 1,149 Flash-Next INT8 slabs, so about 65.5K tokens), a turn's own write-through
evicted the snapshot its next turn needed, and that turn re-prefilled from the root (issue #77).

On Qwen3.8-Flash-Next a capture reserves its image before it lands, so when the tier has no room its own
lineage gives way first. A tap, or an endpoint after the turn's tap, supersedes the snapshot the lane
resumed from. An endpoint that is the turn's first capture does so unless the conversation is known not
to resume at endpoints (it continued only a generation opener) or the request was cancelled, because the
client usually drops a cancelled reply and its next turn reads that source. In a lineage that resumes at
endpoints the endpoint also replaces the turn's generation-opener tap, which is superseded once the next turn
resumes at that endpoint (`keep_behind`, above). A supersession made for room is undone when the capture
is refused or abandoned, and when a turn's first capture publishes nothing. One made by a later capture
stays if that capture's publication is refused: the turn's earlier capture is the deeper state.

Measured on the RTX 5090 (2026-11-23, INT8 KV, the old and new rules in one build; share of the prompt
tokens recomputed after each run's first turn):

| Workload | Host tier | Before | After |
|---|---|---|---|
| Flash-Next Dense8, one conversation 45K to 86K, client strips thinking | 1 GiB | 49.5 % | 3.5 % |
| Same, client echoes its replies | 1 GiB | 49.0 % | 3.4 % |
| Qwen3.8-27B, one conversation, client strips thinking | 2 GiB | 8.6 % | 3.5 % |
| Same, client echoes its replies (never lost its endpoint) | 2 GiB | 3.5 % | 3.5 % |
| `bench/agentic_ab` (131 requests, greedy), Flash-Next Dense8 | 7.5 GiB | 12.4 % | 11.1 % |
| `bench/agentic_ab` (131 requests, greedy), Qwen3.8-27B | 4 GiB | 61.1 % | 20.6 % |

The Flash-Next conversations went from seven full re-prefills to none (worst time to first token 10.3 s to
3.5 s with a client stripping thinking, 2.6 s with one echoing). The agentic replay's conversations drift
apart between runs, so its rows compare shares of slightly different prompt totals.

**Jointly feasible eviction (2026-11-14, after NInfer).** Evicting one victim at a time lost victims
even when the rest could not free enough: a pause's resume point against a Host tier of held
snapshots evicted every unheld one and then failed. An allocation now first checks that the order
above, at its claim, can free all `k` slabs (`host_room_possible`: the free and dead slabs, the
superseded, SSD-backed and claimable retained snapshots, and the blocks their removal leaves dead),
and evicts nothing when it cannot. The claim is judged on the priorities the allocation begins with
(2026-11-15): removing a snapshot revalues the retained snapshots below it, which resume from further
up without it and can rise past the claim, and the eviction then stopped with its first victims gone.
A snapshot the check counted stays a victim (taken before its ancestor it would have been within the
claim), `L` rising no further than the claim. During a Host shrink (§5.4) only slabs below the ceiling
are room: a slab past it retires when freed and a planned move keeps its destination until it commits,
so a snapshot whose slabs all lie past the ceiling is neither counted nor evicted for an allocation.
A full snapshot table follows the same rule: it evicts a superseded snapshot, or the minimum for a
new snapshot worth at least as much, and otherwise publishes nothing. The check passes a removal up to a node's parent only once every
snapshot at or below the node is counted, so it visits each node at most once per snapshot anchored on
it and once per child that empties: O(snapshots + nodes) however deep the lineages, not the depth of
every lineage per snapshot. Operation counters (`PrefixIndexOperations`) guard this: a test drains
dead blocks with no snapshot-table scan, evicts each snapshot with one scan, and bounds the
feasibility walk on a 512-block lineage of 64 snapshots to the blocks between two snapshots.

```text
H(s)  = L_s + F(s) · C(s) / Z(s)                // L_s: L when s was published or last hit
C(s)  = prefill_seconds(base=F_a, tokens=F_s−F_a) − restore_seconds(image)   // clamp ≥ 0
        where a = nearest retained (not superseded) snapshot above s on its path, whatever its
        tail (or root, F_a = 0)
Z(s)  = image_bytes + tail_bytes + exclusive_path_bytes(s)
        exclusive_path_bytes: host bytes of the nodes on path(s) below which s is the only
        retained snapshot
F(s)  = 1 + hits(s)                             // admissions resumed from s since publication
```

- A paused request's resume is the request admitted before, recovering: it refreshes `s`'s recency
  and retains it again when superseded, but adds no hit and leaves `L_s` as it was, so a source one
  request replays from again and again does not outrank the snapshots of conversations that move on.

- Each snapshot records its nearest snapshot above it on its path (`ancestor`) and the snapshots
  that record it (`dependents`); a new snapshot between them takes over the dependents below it,
  and a removed one hands its dependents to its ancestor. `C` and `Z` are recomputed for the
  snapshot and for those whose nearest retained ancestor or exclusive path it changes, when it is
  published, hit, superseded, retained again or removed. That includes one retained snapshot on
  another branch (2026-11-15): where two branches share path blocks with no snapshot at the fork, the
  blocks are exclusive to one branch's snapshot only while the other branch has none retained, so
  that snapshot is revalued too (one walk up to the fork and one down to it); before, it kept a
  stale `Z` until its own next hit.
- Valuing against the nearest *retained* ancestor makes a conversation's newest endpoint carry the
  whole conversation-specific prefill (its superseded predecessors go first), and a shared
  boundary its own prefix. Valuing only against aligned (`tail_len == 0`) ancestors, as before,
  priced every tailed endpoint as a full re-prefill from the root: stale endpoints of long
  conversations crowded out shared boundaries and fresh endpoints, which were evicted before the
  next turn (the production agent log of 2026-09-26: 68 turns re-prefilled 758K tokens behind a
  stuck resume point, 24 subagent turns prefilled from the root beside a cached 19.8K-token
  shared prefix).
- `C` uses the same calibrated model as §6.2, so eviction and admission agree about value.
- Aging comes from `L`, so snapshots that are no longer hit fall behind new ones without timers.
- Victim selection scans the snapshot table, O(snapshots); valuation walks at most one path per
  affected snapshot. Snapshot count is bounded by `host_cache_bytes / image_bytes` (about 1,300
  for a 230 GiB Host tier with 27B DFlash2 images), so the policy is independent of the tier size:
  a small tier reaches step 2 and 3 often, a large one rarely.
- Pinned objects (`restore_pins`, `active_refs`, in-flight fills) are never evicted.

### 9.4 Losing the last copy

A node whose device and host copies are both gone is deleted together with its subtree. Every
snapshot anchored in the subtree is deleted, and `live_snapshots_below` is decremented along the
paths. A node with `active_refs > 0` always has a device copy, so this never affects an active
sequence. The subtree walk runs only in the unbacked cases of §9.1 and §9.2, and is bounded by
the subtree size.

### 9.5 Active guarantee

- Active growth is the Engine's incremental unit reservation: each
  prefill, decode or replay unit reserves its pages before it runs.
- Cached pages never count against it: a shortage first evicts from the device LRU
  (`hybrid_reclaim`), so active growth always wins over cache. Only when nothing is evictable does
  the Engine pause a younger request (Replay recovery).
- Nothing active is ever evicted.

### 9.6 Queue holds

LRU and GDSF know nothing about the queue, which says exactly which conversations run next. When
several long conversations take turns through fewer lanes and their contexts together exceed the
cache, plain LRU evicts the conversation that has waited longest, which is the one admitted next:
every request then loses part of its path while it waits, and a single missing block sends it back
to a shallow snapshot. Each such miss re-prefills its whole context, and that allocation evicts the
next queued conversation, so the cache stays in this state. The production agent log of 2026-10-08
(Flash-Next, two lanes, about six subagents at 120-210K tokens, a 7.3 GB Host tier): when first
considered for admission 84-98 % of each prompt was cached, at admission 9-21 %, and 32 M of 36 M
prefilled tokens (about 6,200 GPU-seconds of 7,200) recomputed context that had been cached.

Holds use the queue as the eviction policy's lookahead:

- After each admission pass, the Engine gives the Program the base plans of the paused requests
  (they restore first) and then the pending ones, in admission order; a request no admission pass
  has planned yet is skipped. The Program matches each prompt and takes the snapshot admission
  would choose now (`choose`, Vision exclusions; a filling candidate stays eligible), and the index
  holds those snapshots with their queue rank, at most `kMaxQueueHolds` (32). Matching walks every
  queued prompt, so the holds are recomputed only when the queue or the index's snapshot epoch
  (bumped by every publication and removal) changed.
- **Host:** a held snapshot is never a slab or snapshot-table victim. Its path stays live, so the
  dead-KV sweep never takes it either. A snapshot image, tail or block write that would need its
  slabs is refused (`held_host_refusals`): by the queue, anything newly written is used after every
  waiting request. The new snapshot stays Device-only where it can, and a refused block stays
  unbacked.
- **Device:** held path nodes and held tails move to per-rank LRU lists. Eviction takes unheld
  host-backed entries, then held host-backed entries (highest rank first: dropping a backed copy
  costs only a later restore), then unheld unbacked entries, then held unbacked ones (highest rank
  first). Pins still come first, so active growth always wins (§9.5) and a hold can never block an
  admission or a unit reservation.
- A held snapshot that is removed anyway (its path lost its last copy) counts as
  `held_snapshot_losses`; Device copies of held entries evicted count as `held_device_evictions`.
- A paused request's source is held like a queued request's, ahead of them, and matched over its
  whole ledger, so the hold keeps its pause snapshot (§16.10) cached until it resumes.

Holds cannot make room that does not exist: with more queued context than the cache holds, the
requests at the back of the queue still lose theirs. They change who loses it, from every waiting
request partly to the furthest-back requests wholly, and they remove the miss cascade.
`--no-queue-holds` restores plain LRU/GDSF eviction for comparison.

### 9.7 Tool-call holds

Queue holds (§9.6) know only the requests already queued. An agent whose reply ends in a tool call
returns with the next turn once the tool has run, typically seconds later, while other
conversations' admissions push its blocks off the Device (KVFlow, NeurIPS 2025; Continuum, ICLR
2026, which pins a request's KV across tool calls). `--cache-tool-hold-secs N`
(`HybridPrefixCacheOptions::tool_call_hold`, every family since 2026-12-23; default 30 s, `0` turns it off):

- When a finished request produced tool calls (`OutputSession::has_tool_calls`), the Engine holds
  what its next turn resumes from: the endpoint the finish published (an echoing client) and the
  prompt's last tap (a client re-rendering the reply), or, where the reply is the turn's only
  snapshot, the start kept behind it (§9.3), until `N` seconds have passed. A reply too
  short for an endpoint (fewer than 64 tokens past the deepest snapshot) holds the deepest snapshot
  the lane resumed from or published instead.
- The holds share the queue holds' ranks after every queued request's source, earliest deadline
  first, within `kMaxQueueHolds`, and so share their effect: the held paths' Device copies are
  evicted after every unheld entry, and a held snapshot is never a Host victim. A hold ends when
  the conversation's next request binds from one of its snapshots, or at its deadline, for which an
  idle Engine wakes once (so that `--ram-resize auto` can give the memory back); it never
  blocks an admission or a unit reservation.
- The idle pass over such a turn (§7.9) computes the history the client may send instead. What it
  leaves is held the same way (`EngineCore`: `Request::after_tool_call`).
- Every family but Qwen3.5 takes its snapshots straight to the Host, and they publish once their
  copies land, after the lane may have been reused. `ToolHolds` (`runtime/prefix_cache/queue_holds.h`)
  therefore keeps the ids of a finished request's last two captures and holds each as it lands. The
  idle pass does not end a hold when it binds from it: a pass that yields leaves nothing in its place. One that completes
  replaces the hold it started from.
  Qwen4's lane slot may still hold the image of a held capture (`resident_capture`), so the hold
  gives the capture's result back to the lane at its end.
- A hold changes which snapshot a conversation's next turn resumes from, not how any computation
  runs, but a different resume point is a different prefill decomposition and can move a greedy
  near-tie (§13.3), like any change of cache contents.
- `tool_call_holds` counts holds placed.

---

## 10. Invariants

1. Each device page group and each host slab has exactly one owner state:
   Free/Active/Cached/Filling, or Free/Node/SnapshotImage/SnapshotTail/Filling.
2. A tree node is immutable: its tokens, extra key and payload never change after insertion.
3. Every node on an active sequence's mapped path has `active_refs > 0` and a device-resident
   copy until the sequence releases it.
4. A snapshot exists only while it is valid (§5.3). Match returns only valid snapshots, and only
   with `F ≤ n − 1`.
5. Exact identity: a match implies exact equality of tokens and extra keys for every block and
   tail token. Hashes never decide equality.
6. A Filling destination is never mapped into a block table, and its readers wait on its event.
   A Filling source is never freed.
7. Taps are bit-identical to an unsplit run ending at the tap, for the same phase.
   Identity-padding for phase alignment is bit-exact.
8. `Disabled` requests leave no nodes or snapshots behind.
9. The worker is the only mutator. Transfers change residency only in `poll_transfers()` or at
   commit.
10. Cost models only rank choices. Capacity and validity checks never depend on predictions.

---

## 11. RTX 5090 / sm_120a optimisation requirements

### 11.1 Streams

- Restores run on a dedicated non-blocking restore stream, ordered after the compute stream's
  queued work (destinations may have been read by earlier kernels), with an event after the
  prelude and after each layer (§6.5).
- Write-through runs on the Program's transfer stream. Every write shares that stream and every
  restore the restore stream, so each list completes in order.
- Stream priorities are not set. The design gave restores the highest and write-through the
  lowest priority; measurement has not shown the need.

### 11.2 KV page transfer

Device plane order is unchanged: one page is `planes` contiguous slices, 64 planes for 27B INT8
plus MTP. The Host slab layout packs a block's Main page with its Host page layout and the backend
page at the next 4 KiB boundary, so a transfer is a pure copy with no requantisation, and restore is
bit-exact for every KV profile.

Implemented: the copy engines. A restore enqueues one copy per block and plane, each Host record
named at the address the device maps it at, as one `cudaMemcpyBatchAsync` per model layer's planes
(and one for the prelude), in model-layer order (§6.5). Write-through moves runs of consecutive
device pages whose slab records advance by one constant pitch (within one pinned chunk and the
device's maximum copy pitch) as one `cudaMemcpy2DAsync` per plane, and so does a restore of memory
the driver does not map or on the legacy default stream (§16.14).

Not implemented, kept as options if restore bandwidth or SM interference ever matters: an SM copy
kernel reading pinned slabs through mapped pointers (16 B vector accesses, a capped grid so other
lanes' decode keeps its SMs, layer-major work items), and `cudaMemcpyBatchAsync` over coalesced
runs. The design's acceptance bar was ≥ 85 % of the contiguous `cudaMemcpyAsync` peak for 2 MiB
copies in each direction; the copy-engine path reaches 24–27 GB/s on the measuring machine's
PCIe 5.0 x8 link.

### 11.3 Other rules

- A snapshot image copy is a set of Device copies over the image's parts (48 SSM + 48 conv +
  hidden + ring), about 0.25 ms for a 27B DFlash2 image.
- CUDA Graph keys, decode graphs and block-table publication are unchanged. Prefill is not
  graphed.
- All cache bookkeeping is host-side O(1) or O(path). Index arenas are reserved at startup from
  `M`, `D` and `host_cache_bytes`.

### 11.4 Cost coefficients

Admission choice (§6.2) and Host valuation (§9.3) use the Engine's context-cost model: prefill
chunk, token and attention-pair coefficients measured for the artifact's prefill signature, and the
Host-to-Device transfer coefficients of the RTX 5090 class (a local preset can replace them).
Uncalibrated terms keep the index's generic defaults. No separate calibration runs at startup.

---

## 12. Optional features (each gated by its own measurement)

1. **Layer-pipelined restore** (implemented, §6.5). The first prefill pass's layer `l` waits on
   the restore's event for layer `l` (`cudaStreamWaitEvent`), so the restore overlaps compute; the
   admission itself never waits for the copies.
   - Gate: TTFT reduction ≥ 30 ms p50 on host-restore requests of ≥ 50 k tokens.
2. **In-flight prefix coalescing** (implemented, `hybrid_await_sibling`). An admissible FIFO head
   whose prompt shares more tokens with a lane still prefilling than the cache can serve now
   reports `TemporarilyBlocked`, holding no pins, until that lane's snapshot at the divergence
   publishes; it is then admitted from it.
   - Target: the block boundary `⌊d/64⌋·64` below the divergence point `d` (at most `n-1`),
     added to the sibling's remaining plan as an exact tap. A frontier inside a block would
     publish only once the sibling completes that block. The sibling's deepest planned exact tap
     at or below `d` serves instead when it is at least that deep, or when prefilling the tokens
     between them costs no more than one chunk's fixed cost.
   - A snapshot the sibling has captured in the shared prefix but not yet published (its block or
     MTP backend page is incomplete) is also waited for. It publishes within the sibling's next
     chunk.
   - It waits only when the prefill it saves exceeds the split it may add, and when twice the
     sibling's predicted prefill up to the target (other lanes' decode rounds interleave) is within
     half the Engine's queue timeout (`pending_timeout_ms`). A waiting head stays in the FIFO.
   - Vision placeholder tokens are equal for different media, so the shared prefix ends at the
     first media item the two prompts do not carry identically (content digest, grid, timing,
     token placement). A request whose shared prefix covers a sibling's image waits for the
     snapshot past it and encodes nothing for that image (ignis ADR 0035's fan-out case).
   - Every sibling prefill boundary re-arms admission while a queued request waits for a sibling
     (as does any prefill unit that published a snapshot, `PrefillProgress::snapshot_published`), and
     the head stops waiting once the sibling passes the target, finishes or is cancelled. So a missing
     snapshot never blocks it for long. (Until 2026-11-15 only the sibling's completion re-armed it: a
     follower waited out the leader's whole prompt.)
   - Muse Glimmer and Mistral 5 Nano decide by one host-tested rule (`runtime/prefix_cache/sibling_wait.h`,
     2026-12-22). The two prompts share at least 256 tokens more than the cache serves now. The lane's
     deepest planned tap in the shared part serves, unless the tokens behind it cost the request more
     than another cut costs the lane. The request waits only when the prompt time it saves exceeds that
     cut and a snapshot's way to the Host and back, and when twice the lane's prompt time up to the
     target is within the wait limit.
   - Gate: total prefill tokens reduced on the concurrent-shared-prefix trace, with no TTFT
     regression for other requests.
3. **Output-boundary snapshots** (not implemented). The Frontend's output parser signals structural boundaries
   (after `</think>`, before `<tool_call>`), and the Program snapshots the state at that exact
   committed frontier.
   - Without speculation: D2D of the active slot at the round boundary.
   - With speculation: a two-segment ReplaySSM Fold, `S0 → slot` over the first `j` records, then
     `slot → active` over the rest. This is bit-identical by the Fold contract. Conv and ring taps
     are handled as in §7.3.
   - Gate: reuse gain on thinking-stripped agent traces.
4. **KV-write elision** (not implemented) for the recomputed region (§7.5): map existing pages and send those KV
   writes to a scratch page.
   - Gate: measurable page savings under pressure.

---

## 13. Test specification

The test design follows. §13.1 and §13.3 are implemented (`infernix_prefix_cache_index_test`,
`infernix_qwen3_5_hybrid_prefix_real_test`, see Status); §13.2 applies to the unimplemented Ops;
§13.4 was the acceptance plan, and §16 records what was measured.

### 13.1 Host-only unit tests (`tests/test_prefix_cache_index.cpp`)

- **BlockTree**
  - insert/match with exact tokens and extra keys;
  - a forced constant `lookup_hash` must not produce a false hit;
  - different media digest with the same tokens must miss;
  - tail snapshot matches on exact tail tokens only;
  - `F ≤ n − 1` is enforced;
  - duplicate snapshot publication is a no-op.
- **Liveness**
  - `live_snapshots_below` stays correct under interleaved publish, evict and subtree deletion;
  - losing the last copy deletes exactly the subtree's snapshots;
  - a withdrawal (§7.8) removes the failed sequence's nodes with their subtrees and its snapshots,
    keeps the reused prefix, removes the unpinned snapshots below a node another sequence maps at
    once and that node on a later call, and drops stale references.
- **Device LRU**
  - tail-first order after release;
  - hits move the whole path to MRU;
  - backed entries are consumed before unbacked;
  - pinned entries are never returned.
- **Host GDSF**
  - hand-computed cases: two siblings, nested ancestor/descendant, frequency;
  - dead KV is reclaimed before any snapshot;
  - the victim's exclusive path is freed;
  - `L` is monotonic.
- **Supersession and admission**
  - a lineage's previous snapshot is superseded, and a hit retains it again;
  - a `Boundary` snapshot is superseded only while no other conversation continued below it;
  - Device slots go to superseded owners, then to the least valuable Device-only owner for a new
    snapshot worth as much, then to the least recently hit Host-backed owner;
  - a Host image write displaces only snapshots worth no more than the new one.
- **HostSlabPool**
  - exhaustion, reuse and chunked allocation;
  - a slab never crosses chunks.
- **TapPlanner** (property tests over random prompts and boundaries)
  - all taps 64-aligned, in `(F_s, n−1]`, outside Vision spans;
  - deduplicated against the path;
  - priority order and budget respected;
  - the ladder stays within about log2(n/G) + 1 taps;
  - deterministic.
- **Admission arithmetic**
  - candidate fallback order;
  - Blocked vs Infeasible classification;
  - backfill proof on constructed states;
  - quote staleness via `cache_epoch`.
- **Pins, feasibility and operation counts** (2026-11-14)
  - a transfer holds only its own block's Device copy, its ancestors stay evictable;
  - an allocation that cannot complete evicts nothing;
  - dead blocks drain with no snapshot-table scan, one scan per snapshot evicted, the feasibility
    walk bounded by the blocks between two snapshots;
  - NInfer #394's trap: short turns over a 5,120-token system prompt beside a full Host tier of
    unrelated snapshots each resume from the previous turn's end.

### 13.2 Op qualification (op-development.md contract, real 27B and 35B-A3B shapes)

- **GDN tap and phase**
  - FP64 naive-recurrence oracle at every tap, phases 0..63, T in {1, 63, 64, 65, 2048, 4096};
  - **bitwise** equality of each tap with a truncated call on the same phase;
  - `phase > 0` with zero taps matches the unpadded oracle within the existing GDN criterion;
  - `phase = 0` is bit-identical to the pre-change kernel.
- **Conv, hidden and ring taps**: exact byte comparison against a host reference gather, including
  `p − unit_begin < 3` and ring wrap (`p > S`, `unit length > S`).
- **`paged_kv_transfer`**
  - exact bytes for BF16, INT8, FP8, NVFP4 and K8V4, with Main+MTP and Main+DraftFull bundles,
    random page IDs, both directions;
  - bandwidth ≥ 85 % of the contiguous peak;
  - a concurrent-decode interference measurement is recorded.

### 13.3 Real-artifact integration (the design's scenario set)

Each scenario runs for `--kv-dtype` in {bf16, int8, fp8, nvfp4, k8v4} × backend in {none, mtp,
dflash2}. Scenarios marked "full matrix" run for every combination; the rest use int8 × {none,
dflash2}.

| scenario | assertion |
|---|---|
| resume-equivalence (full matrix) | resumed vs root: first-token logits within tolerance; greedy top-1 agreement over 256 tokens ≥ the chunk-decomposition baseline (root with a different `--prefill-chunk`); CausalScoring NLL difference within the same baseline |
| multi-turn exact endpoint | turn k+1 reuses `F_end(k)` exactly, and the tail was COW'd |
| re-rendered history (thinking stripped) | reuse ≥ `floor64(n_k − 1)` |
| edit deep message | reuse = the deepest ladder tap below the edit |
| shared preamble across 8 sessions | device pages for the preamble counted once; all 8 hit |
| concurrency 8, identical prompts arriving together | correct outputs; no double restore of a Filling node |
| host-only restore (D snapshot slots evicted) | same outputs as device resume; `Restoring` observed |
| cancellation mid-prefill | taps and completed blocks published; next identical request reuses them |
| Vision: same image vs different image, identical tokens | hit vs miss; no resume inside a span |
| pressure with active growth | active request extends by evicting cache; bounded completion unchanged |
| host cache 0 | device-only cache works; unbacked eviction deletes subtrees correctly |
| `Disabled` request | tree and snapshot counts unchanged |
| protocol usage | `cached_tokens` / `cache_read_input_tokens` equal `reuse_tokens`; streaming `message_start` exact |

Fault injection covers:

- a failed host allocation at startup, which is a clear startup error;
- a forced CUDA error in a transfer job, which gives Engine-wide failure and cleanup with no leaked
  pins (checked by `prefix_cache_stats` after restart);
- `compute-sanitizer --tool memcheck` on one concurrency-8 scenario, for the lifetime claims.

### 13.4 Performance acceptance plan

The baseline was Legacy, run on identical traces and flags, with `--host-cache-mib` equal in
both runs.

| metric | requirement |
|---|---|
| prompt tokens served from cache, agent trace (README workload) | ≥ baseline, target ≥ +5 points |
| admission planning time (quote + admit, host) | p99 < 1 ms (baseline: up to 250 ms allowance) |
| TTFT p50 / p95 on the agent trace | lower than baseline; report the breakdown (planning, restore, prefill) |
| cold-request prefill tok/s | within ±1 % |
| decode tok/s at c = 1, 2, 8 (with and without write-through active) | within ±1 % |
| tap overhead per 4 k-token chunk | < 0.5 % of chunk time |
| restore bandwidth | ≥ 85 % of measured PCIe peak |
| device memory | shared-preamble trace: ≥ 7× fewer preamble pages at c = 8 |


---

## 14. Configuration

### 14.1 Shared code

The cache shares the Engine core, the scheduler, the binding/pause/replay transactions and the
logical KV page and StateImage stores with every request. It adds its own index and Host slab pool,
the page-prefix fork on `KVAddressSpaceStore` and copied-destination activation on
`StateImageStore`.

### 14.2 Configuration surface

```cpp
struct HybridPrefixCacheOptions {
    std::optional<std::uint32_t> device_snapshot_slots;     // --device-snapshot-slots
    std::optional<std::uint32_t> max_new_taps;              // --cache-taps-per-request
    std::optional<std::uint32_t> tap_ladder_tokens;         // --cache-tap-ladder (G)
    std::optional<std::uint32_t> tap_min_gap_tokens;        // --cache-tap-min-gap
    std::filesystem::path persistent_file;                  // --prefix-cache-file (§5.5)
    std::string persistent_identity;                        // set by the product binary
    PrefixCacheSaveControl persistent_save;                 // abandons the save (§5.5)
    bool queue_holds = true;                                // --no-queue-holds turns off (§9.6)
    std::optional<std::chrono::milliseconds> tool_call_hold; // --cache-tool-hold-secs (§9.7)
    std::optional<std::chrono::milliseconds> next_turn_prefill_quiet; // --cache-next-turn-ms (§7.9)
    HybridHostStatePrecision host_state_precision = Fp32;   // --cache-host-state (§5.6)
};

struct ContextCacheOptions {
    bool enabled;                                           // --no-prefix-reuse disables
    HybridPrefixCacheOptions hybrid;
    std::optional<std::size_t> host_capacity_bytes;         // --host-context-mib: Host slab pool (unset: auto)
    std::optional<std::size_t> host_growth_capacity_bytes;  // resolved by the Engine: the most an automatic Host tier grows to
    std::uint64_t ssd_capacity_bytes;                       // --ssd-context-gib: SSD tier (§5.7), 0 = off
    std::filesystem::path ssd_directory;                    // --ssd-context-dir: its scratch file's place
    std::uint64_t ssd_write_bytes_per_hour;                 // --ssd-context-gib-per-hour: 0 = the default (8 GiB an hour)
};
```

Engine construction (`normalize_engine_options`) resolves every unset value, and
`Engine::options()` reports the effective ones. With `C = max_concurrency`, `chunk =
prefill_chunk` and a Host tier present when the budget is nonzero:

| value | default | reason |
|---|---|---|
| `host_capacity_bytes` | `auto`: all the RAM the model's plan leaves beyond `--ram-free-mib`, at least 1 GiB; 0 disables the Host tier | the experts and the n-gram table are planned first |
| `device_snapshot_slots` | `1` with a Host tier, `C + 2` without | the staging slot; snapshots restore from the Host tier and the freed VRAM is KV capacity (§16.13); without Host the slots are the only snapshot storage |
| `max_new_taps` | 8 with a Host tier, 2 without | without Host, taps would evict other conversations' snapshots |
| `tap_ladder_tokens` | `max(4096, 2·chunk)` | ladder taps land on chunk boundaries; a finer ladder only duplicates them |
| `tap_min_gap_tokens` | `max(1024, chunk)` | the same |
| `next_turn_prefill_quiet` | 150 ms (`kDefaultNextTurnPrefillQuiet`), `0..3600000` ms; 0 on Qwen3.8-Flash-Next, Qwen4-35B-A3B, Mistral 5 Nano and Muse Glimmer 1.5 (and on Inkling 2 with `--lossless`) | TensorFold's measured quiet period (§7.9) |
| `ssd_capacity_bytes` | 0 (off) | it writes to the drive whenever the Host tier fills (§5.7): an opt-in |
| KV capacity (`infernix-serve`) | `--kv-capacity auto` unless given | free VRAM becomes Device block cache |

With the cache disabled, `host_capacity_bytes`, `device_snapshot_slots` and
`next_turn_prefill_quiet` resolve to 0 and a nonzero value is rejected.

---

## 15. Risks and mitigations

| risk | mitigation |
|---|---|
| Exact taps cost one prefill split each | Only semantic boundaries are exact (explicit, generation opener, structural); the prompt tail and ladder are flexible and cost no split. The proximity rule leaves one split per chat request, and none after a resume at the latest reply's endpoint (§7.1: on Qwen3.5 where no automatic marker stands beside the opener, on Qwen4 with resident experts); the opener's in a prompt's last pass is taken without one (§7.10). The zero-split GDN tap (§7.2–§7.3) removes the rest if measurement shows it matters. |
| Snapshots crowd KV out of host memory | GDSF weighs bytes against recompute seconds on the same scale for both. Dead-KV sweep runs first. |
| Write-through competes with decode | Copy engines only, written as taps publish since 2026-11-15 (one batch at release before); decode rounds/s were unchanged with prefetch and write-through active (§16.3), and the continuous form showed no difference (§16.13). Write-through can be throttled when decode is active without changing correctness. |
| Unbacked device eviction deletes subtrees | Only happens with no or full host cache. Backed entries are always preferred. |
| Large pinned allocations on Windows | Chunked allocation; the startup ledger reports the resolved size. |
| No session keys | Content addressing reproduces chain reuse; the protocol surface is unchanged. |
| A branch supersedes its parent's snapshot | A lineage that continues past the snapshot it resumed from supersedes it, even when another conversation (the branch's parent) still resumes there: at that moment the cache cannot tell a branch from the conversation's own next turn. With a Host tier the snapshot keeps its Host copy and the parent resumes from it. Device-only (`--host-context-mib 0`) it keeps its slot while an older superseded owner exists; endpoints that a re-rendering conversation went past are superseded first (§9.3, passed endpoints), so there normally is one. With every slot held by retained snapshots, the branch's next snapshot still takes the parent's slot. |

---

## 16. Decision record

Every measurement here ran on one RTX 5090 (Windows, CUDA 13.4) with Qwen3.8-27B NVFP4. The
Host-to-Device link of the measuring machine runs at PCIe 5.0 x8 (the GPU supports x16), so
restores and prefetches move about 25 GB/s. A change that did not improve its target metric, or
that regressed another, was reverted and is recorded here with the reason.

### 16.1 Hybrid against Legacy

`infernix-serve --max-context 32768 --max-concurrency 2 --kv-dtype int8 --kv-capacity auto
--prefill-chunk 2048 --host-cache-mib 12000`, plus `--use-original-prefix-caching` for Legacy, a
fresh server per workload:

| workload | Legacy | Hybrid |
|---|---|---|
| 4 conversations × 6 turns, thinking, shared ~5.9K-token system prompt: prompt tokens from cache | 83.0% | 90.9% |
| same: TTFT p50 / p90 / mean | 0.177 / 0.962 / 0.331 s | 0.149 / 0.283 / 0.200 s |
| same: TTFT median of later turns | 0.173 s | 0.129 s |
| 8 distinct ~11.4K-token prompts overflowing the Device pool, revisited: tokens reused on revisit | 0 of 8 | ~11,400 of each |
| cold ~8.6K-token prompts: server prefill / decode tok/s (median of 6) | 10.1k / 84.9 | 10.2k / 84.6 |
| 64-token prompt, 2048 output tokens: decode tok/s | 86.3 | 86.0–86.1 (86.1–86.3 with `--kv-capacity 65536`) |

With `--spec dflash2 --draft-tokens 7` and `--spec mtp --draft-tokens 3` the conversation workload
served 90.8% and 90.9% of prompt tokens from cache with no errors.

### 16.2 Decisions while building

1. **First a second mode, then the only cache.** The owner first asked for both systems to stay
   available, so Hybrid reused the active-execution machinery and replaced only admission-source
   selection, retention, capture and pressure, with `infernix-serve` defaulting to it. On
   2026-10-09 the owner had Legacy removed: every artifact runs on this cache, a disabled cache
   binds every request from the root on the same core, and a paused request recovers by Replay.
   Legacy's pause snapshots (a Snapshot route for Qwen3.5) went with it.
2. **Snapshots copy the committed state at chunk boundaries; the zero-split GDN tap was not
   built.** A tap copies the lane's StateImage into a snapshot slot (about 0.25 ms D2D), so only
   exact taps split a prefill chunk, at about 15 ms per split on 27B. §7.2–§7.3 remain the design
   for removing that split if measurement shows it matters. The opener's tap in a prompt's last
   pass, the split every re-rendered chat turn paid, is taken inside that pass (§7.10).
3. **Hybrid ignores the chat template's rewrite frontiers.** Legacy splits prefill after each
   assistant header, after `<think>` and after the reasoning close for its rewrite checkpoints.
   Hybrid captures nothing there, so a short chat turn prefills in two passes (to the opener, then
   the rest) instead of four (§7.1).
4. **No opener tap after an endpoint resume.** On a tool-calling agent trace (27B NVFP4, INT8 KV,
   `--preserve-thinking`) the opener split cost about 15 ms of a ~70–130 ms turn TTFT. A request
   that resumed from an endpoint proves its client echoes generated turns token for token, so its
   own endpoint serves the next turn (§7.1).
5. **Free VRAM becomes Device block cache.** Removing the `C·L` clamp and defaulting
   `--kv-capacity` to `auto` makes the pool several times larger. At the Legacy pool size decode is
   within noise; the automatic pool costs about 0.2–0.35% decode throughput, attributed by the
   capped runs to KV placement across the larger pool, not to per-round cache work (§16.1).
6. **One pinned Host slab pool, pinned in chunks.** KV blocks and snapshots share one pool with no
   fixed split (§5.4). A single very large pinned allocation can fail or stall under WDDM, so the
   pool is pinned in chunks of at most 4 GiB; strided copy runs never cross chunks, after a 52 GB
   Host tier produced an invalid `cudaMemcpy2DAsync` that aborted the server.
7. **In-flight prefix coalescing** (§12.2). With `--max-concurrency 4`, four requests arriving
   together with a new ~13.9K-token system prompt served 74.9% of prompt tokens from cache (the
   three followers reuse 13,888 tokens each) instead of 11.0%. Mean TTFT fell from 3.52 s to
   1.48 s and the burst's wall time from 5.56 s to 1.80 s.
8. **Restores never hold the admission, and the first prefill pass waits layer by layer** (§6.5).
   Copies run at 24–27 GB/s. Revisits of 8 ~11.4K-token prompts under two clients, each restoring
   its 147 MiB state image, have a median TTFT of 45.7 ms, against 60.0 ms when the admission
   waited for the copy. Revisits of two alternating ~90K-token conversations, each restoring
   2.6–2.8 GiB, have a TTFT of 268 ms with a short question (was 301 ms) and 1186 ms with a
   3.4K-token tool output (was 1208 ms). An Nsight Systems trace of a 44K-token revisit (1.49 GiB
   restored in 60 ms) shows the pipelining at work: the first prefill pass runs its
   linear-attention layers at once and waits ~2.2 ms at each attention layer for its KV, finishing
   as the copy does. The rest of that TTFT was not the restore: the 45 new tokens ran as four
   passes over the model, split at exact snapshot and template boundaries (~12–15 ms each), which
   decision 3 removed, and the prompt-attention kernel took ~2.3 ms per attention layer over the
   44K context in the one pass that used it.
9. **Short prefill passes over long contexts use split-KV attention.** Single-row passes of 17–64
   new tokens were then routed to the chunked split-KV attention once the context held 64 visible
   keys per new token (80 for 16 query heads), 4–12× faster than the prompt kernels at 16K–180K
   keys (32 new tokens at 180K keys: 1.06 ms per layer instead of 9.5 ms). With ~90K cached tokens,
   one client:

   | revisit | before | after |
   |---|---|---|
   | Device-resident, short question | 204 ms | 91 ms |
   | Device-resident, 3.4K-token tool output | 1101 ms | 1050 ms |
   | Host restore (2.6–2.8 GiB), short question | 268 ms | 170 ms |
   | Host restore, 3.4K-token tool output | 1186 ms | 1067 ms |

   Under two clients, ~11.4K-token Host revisits went from a 45.7 ms to a 30.1 ms median TTFT. Cold
   prefill was unchanged (10.1k vs 10.2k tok/s). Causal attention has since been reorganized per
   KV format: its grouped split-KV routes take single-row passes of up to 256 new tokens (BF16,
   INT8), 192 (NVFP4) or 80 (FP8, K8V4) directly, so no cache-specific routing remains. The
   numbers above were measured on the earlier kernels.

### 16.3 Changes from a production agent log (2026-09-26)

A production request log (889 requests over 70 min, 27B NVIDIA NVFP4 + DFlash2, INT8 KV, C=2,
`--host-cache-mib 52000`, 247K-token Device pool) of an agent harness with about ten concurrent
conversations (17-tool subagents of 30K–208K tokens and a 20-tool orchestrator) served 94.9 % of
prompt tokens from cache but prefilled 5.02M tokens (994 s). It showed three problems:

1. **Host eviction kept the wrong snapshots.** The Host tier was full from minute 4. The GDSF value
   of a snapshot counted only aligned ancestors, so tailed endpoints were priced as full
   re-prefills from the root: about 100 stale chain endpoints (~19 GB) stayed, while shared
   system/tools taps and fresh endpoints went first. 68 turns re-prefilled 758K tokens because
   their resume point was stuck at an old aligned tap while the suffix grew to 42K tokens, and 24
   subagent turns prefilled from the root next to a cached 19.8K-token shared prefix.
2. **Only one lane ran for half the wall time.** Two 150K–200K contexts do not fit in the Device
   pool together, and Hybrid mode never issued a backfill proof: the average decode batch was
   1.27 of 2.
3. **Every turn restored its whole context from the Host tier**: 2.59 TB in total, 2.7 GB per turn
   (median), while the FIFO head had usually been waiting seconds to minutes.

| change | section | A/B result | status |
|---|---|---|---|
| Superseded snapshots evicted first; valuation against the nearest retained ancestor | §9.3 | prompt tokens prefilled −10.8 % (seed 42) and −3.4 % (seed 43); main-session turns that re-prefilled the whole prompt 3 → 1 (seed 42); TTFT without queue wait −6 % and −3 % | kept |
| Persistent backfill proof with a 16K-token growth reserve | §6.3 | targeted scenario: four 12K-token requests queued behind a blocked 90K-token head finish in 1.6 s instead of 35–36 s; the long request already decoding takes 4.7 s (12 %) longer, about the borrowers' prefill time, and the head starts that much later (its answer ends at the same time); no answer is cut short. Agentic workload: 0–9 backfills per run, effect within sampling noise | reverted: a trade-off, not a win (below) |
| Prefetch of the blocked head's Host-only blocks | §6.6 | admission Host restores −22 % (seed 42, 62.4 → 48.6 GB) and −25 % (seed 43, 68.4 → 51.3 GB), 10–11 GB prefetched per run; TTFT without queue wait −3 % and −6 %; decode rounds/s unchanged (57.8 vs 57.8, one request decoding) | kept |

The prefetch was measured on top of the backfill proof. The build that combined all three against
the base: at the 16 GB Host tier, prompt tokens prefilled −13.9 % (seed 42) and −2.7 % (seed 43),
TTFT without queue wait 0.82 → 0.74 s and 0.75 → 0.73 s; at 52 GB (seed 42), prompt tokens
prefilled −9.2 % (623,853 → 566,189), served from cache 89.1 → 90.1 %, no turn prefilled from the
root beside cached blocks (3 before), TTFT without queue wait 0.68 → 0.60 s (−12 %), workload wall
time −7.8 % for the same output volume (130K tokens). That 52 GB arm's mean TTFT including queue
wait rose from 2.1 to 2.8 s: in a closed loop, turns that finish sooner re-queue sooner, and the
queue-wait increase was spread over requests that no change touches. Backfill triggered at most
twice in it. The two kept changes together (without the backfill proof) ran the pressure workload at
scale 0.3 (54 requests, no failures, 1.2 GB prefetched); that combination was not A/B tested on its
own.

**Why the backfill proof was reverted.** Backfill lets a shorter request start beside a long one
while a longer FIFO head waits for pages. The GPU time the borrower uses comes out of the long
requests: the one decoding slows by about the borrower's prefill time, and the blocked head starts
that much later. Short requests gain a lot, long ones lose a little, and aggregate throughput hardly
moves. When long main-agent requests dominate, the proof rarely passes (two long contexts never
fit, and the growth reserve leaves room only for small borrowers; in the production log about
225 of the 2,122 s spent with one lane decoding and requests waiting), and when it passes the
latency cost falls on those long requests. Hybrid mode therefore still issues no backfill proof.
A version worth revisiting has to remove the trade-off rather than move it; see §6.3.

Measurement: `bench/agentic_ab` (3 interleaved sessions and 11 subagents, 130 requests; seeds 42
and 43) on the production flags with the Device pool and Host tier scaled down to that workload
(`--kv-capacity 160000`, `--max-context 160000`, `--host-cache-mib 16000`; `--vram-headroom-mib`
dropped, since it requires `--kv-capacity auto`). Each change is compared with the build before it
at a 16 GB Host tier, where eviction matters, and all three with the base at 52 GB, where it rarely
does. The policy does not depend on the tier size (`--host-cache-mib` 0 to 230 GiB): snapshot count
is bounded by `host_cache_bytes / image_bytes` (about 1,300 at 230 GiB), and victim selection is a
scan over snapshots.

Run notes:

- Seed 42, first run: the superseded-first arm and the second half of the prefetch arm ran under
  outside CPU load; tokenization, which none of these changes touch, was up to 2.3× slower, and
  their decode host time per round (204 and 338 µs against 80 µs) was not the builds'. Both arms
  were rerun with per-process CPU logging and the rerun values are the ones above; their
  tokenization matched the base.
- Backfill needs a blocked FIFO head with a shorter request behind it while a long answer decodes.
  The workload's lock-step sessions rarely queue that way (one lane decoding with requests waiting
  for 3–13 % of a run, against 50 % in the production log), so a targeted scenario measures it: a
  100K-token request answering with a count to 2,400, then a 90K-token request, then four 12K-token
  requests, greedy, `max_tokens` 64000, two repetitions per build, identical to within a second.
  In seed 43 the two long requests that borrowers overtook waited 6 and 8 s longer (23 s for one in
  the prefetch arm) while the borrowers saved about 1 s each; output lengths differ between arms,
  so this is not attributable, but it is worth watching in production.

### 16.4 Fixes from operation (2026-09-27)

None of these were A/B tested; each is a correctness, behavior or log fix.

| change | section | reason and evidence |
|---|---|---|
| A Host tier smaller than the saved file restores its most valuable snapshots and only their paths (file format 3, tables before slab bytes), with a startup warning | §5.5 | Format 2 restored every block before any snapshot, in file order, and still reported the file restored. For the production file (15,807 blocks and 98 snapshots of 91–92 slabs of 2.06 MiB, 49.97 GiB, saved at `--host-cache-mib 52000`), any tier below about 32,800 MiB filled with blocks and kept no snapshot, so nothing was resumable; between that and about 51,200 MiB the snapshots kept depended on file order |
| A Host tier that keeps none of the file's snapshots warns `prefix cache not restored` instead of `partly restored … the most valuable snapshots were kept` | §5.5 | A restore keeps only the blocks its snapshots resume through, so keeping no snapshot restores nothing, yet the line claimed the most valuable snapshots were kept; it now names the tier the file needs and that the save at shutdown replaces the file |
| A Host restore's per-layer events are looked up immediately before the first prefill chunk, not before the MTP bridge | §6.5 | Reported by funguf (Wallawalla47/ninfer-custom pull request 2) with an AddressSanitizer trace and 9 production crashes in `cuStreamWaitEvent` in one day (`--spec mtp`, Host tier): the view was taken before the MTP bridge, whose KV commit polls the cache, and a batch that had landed meanwhile was freed under it, so the first chunk waited on whatever the freed memory held. The report's fix copied the handles into the prefill context; looking them up at the chunk instead never hands CUDA an event the cache has recycled, needs no allocation, and skips the waits once the copies are complete. DFlash2 and no-speculation lanes run no bridge and were not exposed |
| The chunk function takes the restore's layer events itself (`PrefillContext::take_layer_ready`), so program code never holds the view | §6.5 | Hardening. A deterministic test of the fix above was asked for, but the retired-batch path is timing-dependent and a dangling view reading a recycled handle can pass a token-equality check, so a test would need a product seam or AddressSanitizer. Moving the lookup inside the chunk call instead leaves no place for program code to take the view early |
| A stop fails running and queued requests and answers them before the save (`Engine::stop()`; `infernix-serve` stops on Ctrl+C pressed twice within 5 s) | §5.5 | The production log's stops at 07:48 and 07:54 left 10 and 3 requests unfinished and wrote no file: Ctrl+C waited silently for them and a second Ctrl+C killed the process. Console test, one streaming and one queued request: before, generation ran on 68.6 s after Ctrl+C; after, one press only prompts, and a confirmed pair fails both with 503 within 0.2 s, saves 99 blocks (503 MiB) in 0.1–0.2 s and exits about 0.7 s later. Answering them only after the cleanup that saves made each 503 wait for the whole save (408 blocks and 4 snapshots, 1,438 MiB: both 503s 392 ms after the stop, as the 0.3 s save ended); they are now answered first (8 ms after the stop, 447 ms before the save ended), and the `persist` real test checks that the file is not yet saved when the running generation is answered |
| One Ctrl+C during the stop exits without saving and deletes the unfinished file (`PrefixCacheSaveControl`); the line reads `Press Ctrl+C again to exit without saving` | §5.5 | Leaving during the save needed another confirmed pair of presses, and `_Exit` left a partial `.tmp` of up to the Host tier's size beside the previous file until the next save |
| A cancellation, and a failed admission's rollback, wait for the Device before the lane's pages, state image and execution row return to the pools or move into the index (2026-10-01, NInfer `75a89050`) | §7.7 | A non-final prefill step returns without waiting, so a cancel can arrive with the lane's next chunk still queued. The block-table shadow already waited for its own queued copies; the wait now covers everything the lane releases. Not reproduced as a failure. The `cancel-prefill` and `cancel-prefill-dflash2` real scenarios cancel after the first reported chunk (the cancel landed at 1,024 of 3,172 prompt tokens): the lane's next request matches a run without the cancellation, and a request extending the cancelled prompt resumes from its published prefix and matches an uncached run |

### 16.5 Changes from NInfer's TTFT campaign (2026-09-30)

NInfer's public-HTTP TTFT campaign (`tools/bench/ttft`, its cache profiles translated to this
cache's options at equal Device state slots and pinned Host bytes) ran against the NInfer port of
this cache in WSL2 on the same RTX 5090. Five of its cases resumed a conversation from the root, or
far behind its newest snapshot, where NInfer's checkpoint-catalog cache resumed from the conversation's own
checkpoint. Measured with one sample per case on the NInfer port; the eviction code is the same
in both trees.

| change | section | result | status |
|---|---|---|---|
| A sequence supersedes the snapshot it resumed from before its new snapshot takes a slot | §9.2, §9.3 | `session-alternating` (2 Device snapshot slots, no Host tier; two sessions sharing a 4K prefix): A2 and B2 TTFT 305 → 22 ms (NInfer 49 ms). Before, each session's endpoint took the slot of the other session's endpoint, not of the shared tap it had resumed from | kept |
| Device-only slots evicted by GDSF priority, only for a new snapshot worth as much, and before a Host-backed slot gives up its Device copy | §9.2 | `resume-after-interference-device` (same profile; two short requests between a 7.7K conversation's turns): resume 600 → 22 ms (NInfer 78 ms); `resume-after-interference-catalog` 600 → 22 ms (632 ms) | kept |
| A snapshot image goes to the Host only by displacing snapshots worth no more; protocol-automatic markers published as ordinary taps rather than `Boundary` snapshots | §7.1, §8.3, §9.3 | `private-state-working-set-shift` (2 Device slots, 384 MiB Host, DFlash2; four 2K conversations in two phases): the second phase's continuations 204–215 → 40–49 ms (NInfer 48 ms). New images had displaced the snapshots the waiting conversations resume from | kept |
| A `Boundary` snapshot is superseded like any other while no other conversation has continued from it | §9.3 | same case: B1 207 → 39 ms. Each conversation kept its system-block boundary beside its newer snapshot, so the other conversation's snapshot lost its slot. All eight continuations now take 20–40 ms (NInfer 48–56 ms) | kept |
| A deeper tap supersedes the sequence's previous tap of the same prompt (the endpoint does not supersede the prompt's last tap) | §9.3 | `session-alternating-64k-host-swap` (4.5 GiB Host for two 64K sessions whose KV takes 4 GiB): A2 2381 → 176 ms, B2 164 → 113 ms (NInfer 242 and 171 ms). Valued against the tap below it, each ladder tap was worth more per byte than the prompt's last tap, so GDSF kept the four ladder taps and evicted the last tap until A resumed from 48K | kept |
| Flexible taps (prompt tail, ladder) as a separate snapshot kind, evicted before every other retained snapshot | §9.3 | broke a regenerate-after-edit resume: with DFlash2 and a 1 GiB Host tier, the prompt-tail tap a request diverging late in the previous prompt needed went first (`restore-exact-dflash2` real test) | reverted |
| The same kind starting from half a hit in its GDSF value | §9.3 | no change on the two cases it targeted | reverted |
| Host admission by value (`F·C/Z`) instead of priority `H` | §9.3 | meant for small tiers, where `L` rises by a whole snapshot's value per eviction and almost any new image outranks the rest: stale snapshots worth more per byte then kept the tier from new ones, and the index test's Host backup found no slabs | reverted |

The full campaign after these changes (3 samples per case) gives a geometric-mean TTFT ratio of
0.658 against NInfer's cache over 259 (case, role) observations: 172 faster by more than 10%, 18
slower. The slower roles are not eviction. The 55K rotation (six sessions resumed round-robin with
Device KV for about four) restores every session from Host, about 101 ms each, because Device KV is
LRU over a cyclic working set larger than the Device; NInfer's cache keeps three sessions resident
(72 ms) and restores the other three in 125–245 ms, so its per-round mean is higher (128 against 99
ms) while three roles are faster. A repeat of an identical prompt prefills its last few tokens
(about 20 ms), where NInfer's cache samples from the hidden state stored with its checkpoint (6
ms): the prompt's last tap sits before the generation opener, and a snapshot at the prompt's exact
end would cost a whole state image per request for byte-identical repeats only. The other slower
roles are arrival races between concurrent requests and timing effects in profiles that run with the
cache off.

### 16.6 Port onto NInfer's continuation/checkpoint engine (2026-10-05)

NInfer (`abb7f14f8`) replaced its context cache, Engine core and Program storage: incremental unit
reservation with resource-pressure preemption and Snapshot/Replay recovery, a binding transaction
for every lane start, logical KV page and StateImage stores with replicas, and a single
`--host-context-mib` Host budget. The hybrid cache was ported onto it rather than kept on the
superseded storage:

- Admission is a binding source (`SourceCandidate::hybrid`) bound by the shared `start_binding` /
  `poll_context` transaction (§6.4), so preemption, replay and the scheduler work unchanged in both
  modes. The old private materialization transaction and the lease-entitlement admission are gone:
  the first unit's growth is reserved, later units reserve incrementally, and a shortage evicts
  cached blocks before the Engine pauses anything (§9.5).
- `KVAddressSpaceStore` regained the page-prefix fork and `StateImageStore` the copied-destination
  activation; everything else (logical pages, transfer destinations, segmented StateImage and
  record-addressed KV Host copies) maps onto the new stores directly.
- In Hybrid mode the Host budget is the slab pool and the Program keeps no Host context arena, so a
  paused request recovers by Replay; the tree usually still holds its prefix.
- `--use-original-prefix-caching` then selected NInfer's new continuation/checkpoint cache; the
  old catalog cache and its flags (`--host-cache-mib`, `--host-state-slots`, `--host-kv-mib`,
  catalogs, long anchors) were removed with it. `--host-context-mib` replaces `--host-cache-mib`.
- The per-request `materialization` admission diagnostics were dropped with the old transaction;
  the `throughput` record keeps the hybrid gauges and counters.

---

### 16.7 Fixes after the hybrid-only release (2026-10-09)

Measured with the Qwen3.5 prefix real test on NInfer's official NVFP4 Qwen3.8-27B artifact, RTX
5090.

| change | section | result | status |
|---|---|---|---|
| A lineage resuming from a non-Boundary snapshot supersedes the never-resumed endpoints below it that it goes past (passed endpoints) | §9.3 | `agent-continuation-device` (4 Device slots, no Host tier; 16 main turns that re-render the reply, one branch at turn 8): before, the endpoints of turns 3 and 6 and the one below the system-block boundary held three slots for good, the branch's endpoint took the slot of the tap the main conversation resumes from, and the main turn after the branch recomputed all 784 prompt tokens (reused 0, expected 720). After, that turn computes 64, and the trajectory's totals (11,148 tokens reused, 1,784 computed) equal those with a 2 GiB Host tier (`agent-continuation`). Every other prefix scenario, the hybrid prefix test and the Qwen4 prefix test (Uncensored and Dense8) pass | kept |
| Qwen4: a request's captures do not supersede its own earlier taps; only its first capture supersedes the resume snapshot (§17) | §9.3, §17 | Flash-Next Dense8 agentic replay (seeds 42-44, scale 0.5, two lanes, 8 GiB Host tier) against 6a99e33bc, whose in-prompt supersession took effect only when the previous tap had already published (rarely inside a long prefill). With in-walk taps resolving it always, each seed lost the main session's system-block boundary (8,343 tokens) before its history-edit turn and the 45K ladder tap of its first loop-detection call before the second: 82.9 % of prompt tokens from cache against 84.7 %. Without in-prompt supersession: 84.8 % (seed range −0.4 to +0.5 points), average TTFT −8.7 % (−12.1 to −5.9), continuing turns −13.2 %, wall time −7.4 %; median TTFT +11.9 % (seed 43 +34.7 %, the other two +1.7 and −0.6 %) | kept |

### 16.8 Trial policies (2026-10-12 to 10-13)

Four policies from a review of the cache against recent work (Marconi, KVFlow, Continuum, state
compression), each tried behind its own flag. Three A/B series below (sampled, greedy with two
lanes, greedy with one lane, the last also with a fixed send order) have not consistently separated
any policy from run-to-run noise: `bf16`'s gain at one lane reversed with the fixed order, and
tool-call holds' gain appears only there. Decision (2026-10-13): tool-call holds on by default for
Qwen3.5 (30 s, `--cache-tool-hold-secs 0` turns them off), as the only policy with a gain in the
most controlled series and no exactness cost; the packed Host state stays an option with `fp32` the
default; branch-point taps and pause snapshots are removed (no gain; branch taps lost cache hits on
both seeds of the last series, and pause snapshots need two lanes under pressure to act at all).
The pause-snapshot work found and fixed an MTP Replay that failed when it resumed from any cached
snapshot (§8: the bridge now uses the snapshot's continuation hidden), now covered by the
`cache-replay` preemption scenario.

| policy | expected effect | measurement that decided it | outcome |
|---|---|---|---|
| Host state precision (§5.6) | 19 % (`fp24`) or 39 % (`bf16`) smaller 27B DFlash2 images: more snapshots per Host byte, fewer restore bytes | resume equivalence on real 27B prompts against `fp32` (greedy agreement), then `bench/agentic_ab` at a 16 GB Host tier: prompt tokens prefilled, Host restore bytes, TTFT | option, default `fp32` |
| Branch-point taps (Marconi's speculative insertion: a snapshot where a prompt leaves a cached path that another conversation continued) | third and later prompts sharing a prefix that no structural boundary marks resume at the branch | `bench/agentic_ab`: prompt tokens prefilled, TTFT, split count | removed |
| Pause snapshots (a Qwen3.5 pause publishing its state, as Qwen3.8-Flash-Next does) | a paused request resumes without recomputation | preemption runs: replayed tokens; `bench/agentic_ab` | removed |
| Tool-call holds (§9.7) | an agent's next turn finds its blocks on the Device after its tool ran | `bench/agentic_ab`: TTFT of continuing turns, cache hits, at a 30 s hold | on by default |

First A/B (2026-10-12, `bench/agentic_ab`, seeds 42 and 43, 130 requests per arm): the production
launcher's flags (27B official NVFP4, DFlash2 with n-gram drafting, INT8 KV, two lanes,
`--preserve-thinking`) at the cache-pressure scale of §16.3 (`--kv-capacity 160000`,
`--max-context 160000`, `--host-context-mib 16000`), sampling at temperature 1.0. Every arm ran the
same build; the runner adds the alt arm's flags to the treatment's, so run 1's alt arm is tool-call
holds plus branch taps and run 2's is pause snapshots plus `fp24`.

| arm (run) | prompt tokens from cache, seeds 42 / 43 | prompt tokens prefilled | avg TTFT, continuing turns | counters (both seeds) |
|---|---|---|---|---|
| base (1) | 77.6 / 79.8 % | 1.28 M / 1.10 M | 4.60 s | — |
| tool-call holds 30 s (1) | 81.0 / 79.7 % | 1.06 M / 1.12 M | 4.15 s (−35 % / +22 % per seed) | 200 holds |
| + branch taps (1) | 75.1 / 83.5 % | 1.49 M / 0.92 M | 4.39 s | 11 branch taps |
| base (2) | 79.2 / 84.1 % | 1.18 M / 0.93 M | 4.47 s | — |
| pause snapshots (2) | 79.8 / 77.6 % | 1.11 M / 1.27 M | 4.29 s | 12 pause snapshots, 3 resumes from them |
| + `fp24` (2) | 81.0 / 80.1 % | 1.06 M / 1.17 M | 3.79 s (−15.3 % / −15.0 % per seed against base) | 15 pause snapshots, 6 resumes |

None of these differences is distinguishable from noise. The two base arms of the same seeds
differ by up to 4.3 points of cache hits and 18 % of prefilled tokens between runs, and at
temperature 1.0 each arm generates its own replies (132–195 K completion tokens per arm), so the
arms replay different conversations. The counters show the mechanisms engage but rarely: branch
taps fire 5–6 times per 130 requests (the subagents' shared prefix ends at a structural boundary
the base already taps), and pauses publish 4–10 snapshots per seed, of which a quarter to 40 % are
resumed from (the rest are evicted, or the request resumes from a deeper snapshot). Tool-call holds
raise `held_device_evictions` from 5–6 K to 14–18 K: the held paths are evicted anyway under this
pool size. The one consistent signal is `fp24`'s continuing-turn TTFT (−15 % against base in both
seeds); the greedy reruns below do not reproduce it. The
production request log of 2026-09-26 to 10-03 (37,759 requests) bounds what tool-call holds can
gain: 11 % of replies end in a tool call, 87 % of their clients return within 5 s with no other
prefill in between, and continuations already take 97.9 % of their prompt tokens from cache.

Greedy A/B (2026-10-13, same launcher, workload and seeds, `AB_TEMPERATURE=0`, every arm one
policy against the base flags, a base arm in each of three runs). With two lanes (two runs; the
third was stopped) greedy did not pair the arms: only 17–30 of 131 requests generated the same
tokens in two base runs. Among requests with an identical prompt and cache hit, none of 25 that
ran alone differed, against 27 of 49 that overlapped another request. Two lanes share one decode
and verification batch per round, the NVFP4 linear routes change with its column count (GEMV at
1, SIMT to 5, sliced-K at 8, 16, 24, 32 and 64, A4 MMA tiles from 8; for example
`ops/linear/nvfp4/shapes/n5120_k17408.cu`), and which rounds two requests share depends on wall
time, so near-ties flip and the conversation diverges from there. The two-lane results are noise
of the same size as the effects (base against base: up to 20 % average TTFT, 6.5 points of cache
hits, 44 % of prefilled tokens on one seed) and are not tabulated.

With one lane (`--max-concurrency 1`, three runs) base reproduces itself wherever the requests
arrive in the same order: 0 of 172 and 3 of 202 requests with an identical prompt and cache hit
differed between base runs. The arms still diverge because the workload's subagent fan-out
reaches the server in a client-thread order that varies per run (in every base pair the first
service-order difference comes at or before the first cache-hit difference, and that at or before
the first output difference), so whichever subagent arrives first prefills the shared prefix cold
and later cache hits differ. Since then the runner sends every request of a seed in one order
fixed by the plan (`bench/agentic_ab/README.md`, "Fixed send order"); these runs predate that.
Per seed (42 / 43), with the three base runs as a range:

| arm | avg TTFT (s) | p90 TTFT (s) | prompt tokens from cache | prompt tokens prefilled | counters (both seeds) |
|---|---|---|---|---|---|
| base, three runs | 6.1–6.6 / 7.5–7.9 | 12.3–13.9 / 16.6–18.5 | 83.9–86.1 / 85.2–87.5 % | 0.80–0.93 M / 0.71–0.84 M | — |
| tool-call holds 30 s | 5.4 / 8.5 | 12.2 / 20.0 | 85.5 / 84.3 % | 0.83 / 0.90 M | 190 holds |
| branch taps | 6.5 / 6.3 | 17.4 / 20.0 | 84.9 / 86.1 % | 0.85 / 0.80 M | 9 branch taps |
| pause snapshots | 5.9 / 7.7 | 12.6 / 16.7 | 87.0 / 85.7 % | 0.74 / 0.82 M | 0 (no second lane to pause for) |
| `fp24` | 7.0 / 5.6 | 16.5 / 12.2 | 85.8 / 87.8 % | 0.81 / 0.68 M | — |
| `bf16` | 6.4 / 6.4 | 14.4 / 12.1 | 89.0 / 88.9 % | 0.64 / 0.65 M | — |
| all four, `fp24` | 5.8 / 10.2 | 17.1 / 26.4 | 83.9 / 87.2 % | 0.94 / 0.73 M | 190 holds, 11 branch taps, 0 pauses |

Only `bf16` falls outside the base range in the same direction on both seeds, for cache hits and
prefilled tokens (+1.4 to +5.1 points, −8.5 to −31 % against the run's own base), as halving the
image bytes predicts at a 16 GB Host tier; its TTFT is inside the range on seed 42, and it is one
run per seed. Three base runs understate the noise: the pause-snapshot arm, which cannot act with
one lane and so is a fourth base, is better than every base run on seed 42 in TTFT, cache hits and
prefilled tokens. Tool-call holds are worse than every base run on seed 43 in TTFT, cache hits and
prefilled tokens and better on seed 42 in TTFT. Branch taps have a p90 TTFT above every base run
on both seeds, and so does the combined arm, which also has a 10.2 s average TTFT on seed 43.
`fp24` is better than every base run on seed 43 and worse on seed 42 in TTFT. Output equality against base on
requests with an identical prompt that ran alone: tool-call holds 1 of 32 and pause snapshots 1 of
34 differ (base against base 0–1), `fp24` and `bf16` 3 of 15 each, branch taps 8 of 10 (the tap
splits the cold prefill call).

The same one-lane series with the fixed send order (2026-10-13 evening, same flags and seeds):
the server now receives every arm's requests in one order, and every request with an identical
prompt and cache hit generated identical tokens in all three base runs (0 of 165 and 0 of 170
differ against the first base run). Base runs still diverge where a cache hit length differs,
first at request 21–80 of 131 (for example B#16 of seed 42: 8,343 against 79,301 tokens restored
after a 21 s gap, with the same requests sent before it), so a cache decision still depends on
wall time; which one (queue holds of requests that arrive around an eviction, Host write
completion) is not established. Base runs agree on 69–109 of 131 requests, no better than before
the fixed order. Per seed (42 / 43):

| arm | avg TTFT (s) | p90 TTFT (s) | prompt tokens from cache | prompt tokens prefilled | counters (both seeds) |
|---|---|---|---|---|---|
| base, three runs | 7.6–8.4 / 9.2–9.7 | 13.7–17.2 / 18.6–21.2 | 86.9–87.7 / 83.0–86.8 % | 0.70–0.75 M / 0.75–0.97 M | — |
| tool-call holds 30 s | 6.3 / 8.1 | 12.2 / 17.8 | 87.6 / 87.6 % | 0.71 / 0.71 M | 198 holds |
| branch taps | 8.6 / 7.8 | 16.8 / 15.7 | 85.0 / 82.5 % | 0.91 / 1.01 M | 9 branch taps |
| pause snapshots | 7.6 / 8.7 | 15.3 / 17.0 | 88.4 / 85.7 % | 0.67 / 0.81 M | 0 (no second lane) |
| `fp24` | 7.4 / 8.4 | 18.7 / 17.6 | 86.0 / 83.1 % | 0.80 / 1.02 M | — |
| `bf16` | 10.0 / 8.8 | 32.3 / 19.6 | 83.7 / 84.2 % | 0.98 / 0.91 M | — |
| all four, `fp24` | 7.3 / 10.6 | 22.1 / 36.7 | 85.2 / 81.5 % | 0.86 / 1.08 M | 189 holds, 14 branch taps, 0 pauses |

Tool-call holds are better than every base run on both seeds in average and p90 TTFT (−12 to
−17 % and −4 to −11 % against the nearest base run) and in wall time, and on seed 43 in cache hits and prefilled
tokens; in the unordered series they were worse on seed 43, so this is one run per seed against an
improved but not exact baseline. The inert pause-snapshot arm (a fourth base) is again outside the
base range, better, in several metrics, so three base runs still understate the noise. Branch taps
lose cache hits and prefill more on both seeds. `bf16` is the worst single arm on seed 42 (p90
32.3 s, 0.98 M prefilled), reversing its unordered result, and the combined arm is worse than every
base run on seed 43 in every column. `fp24` and `bf16` change the generated text (2 of 14 alone
requests differ), so their conversations differ from base and their results include that.

Resume quality of the packed Host forms (2026-10-12, same artifact, no speculation, greedy, one
lane, one Device snapshot slot, 8K KV): 18 follow-up turns over 9 documents, each restoring its
conversation (3,564 tokens on average) and its state image from the Host, 128 output tokens, each
arm compared with exact `fp32` at prefill chunk 4096:

| arm | identical outputs | first token equal | common greedy prefix (mean / median / min) | Host restore bytes |
|---|---:|---:|---|---:|
| `fp32`, prefill chunk 2048 (the §13.3 baseline: another prefill decomposition) | 0 / 18 | 15 / 18 | 25.1 / 21 / 0 | 4.47 GB |
| `fp24` | 3 / 18 | 16 / 18 | 56.8 / 41 / 0 | 3.67 GB |
| `bf16` | 1 / 18 | 16 / 18 | 47.9 / 35 / 0 | 2.54 GB |
| `fp32` reference | — | — | — | 4.19 GB |

Both packed forms stay closer to the exact restore than a different prefill chunking does, so by
the resume-equivalence criterion of §13.3 (greedy agreement no worse than the chunk-decomposition
baseline) both pass on this sample. The sample is small and greedy agreement is a coarse measure;
NLL over a held-out continuation was not measured.

Functional checks of the trial builds (Qwen3.8-27B official NVFP4, RTX 5090, greedy; the
`pause-snapshot` scenario and the branch-tap flag went with those policies):

- `pause-snapshot` preemption scenario, backends none, MTP and DFlash2: each run paused once and
  resumed from its pause snapshot with 0 replayed tokens; the `replay` scenario of the same
  workload replays 252–255.
- An `infernix-serve` smoke (one lane, one Device snapshot slot, 8K KV, 3 GiB Host tier): three
  prompts sharing a 2.5K-token user-message prefix reuse 0 tokens on the third without branch
  taps and 2,560 with them. The branch tap's split changed the second prompt's greedy output after
  38 of 48 tokens and the third prompt's from its first token (a coherent answer either way): the
  ordinary effect of a different prefill decomposition, not a wrong state. A tool-calling reply
  placed one hold.
- In the same smoke a Host-restored follow-up turn (3,672 tokens restored, image from the Host)
  matched the default configuration's run on all 128 greedy tokens with `fp32`, and on the first 3 of 128
  with `fp24` and `bf16`. One prompt says nothing about the distribution, but it shows that even
  `fp24` rounding changes greedy trajectories immediately; whether it degrades answers is what the
  resume-equivalence measurement has to establish.

### 16.9 SSD tier (2026-11-06/07)

Built for the FP4-Local agent log of 2026-11-02/03 (§5.7). Measured on the RTX 5090 machine (PCIe 5.0
x8 GPU link, 96 GB RAM) with two drives: a Samsung 990 PRO 2 TB (PCIe 4.0 TLC, the regular SSD) and
an Intel Optane P5800X 400 GB.

- **A 100K-token conversation, like for like** (`infernix_qwen4_prefix_cache_real_test
  --ssd-scale`; FP4-Local, INT8 KV, default route, 16,384-token chunks, Host tier 4 GiB, SSD tier 16 GiB,
  no write budget; 2026-11-07): conversation A, B pushing its blocks off the Device, A plus 64 tokens
  (it resumes at A's last chunk-grid tap, 98,304, and leaves its own snapshot at 99,968), B2 pushing it
  off the Device, and A1 again resumes there from the Host tier; a second conversation of the same
  shape is pushed out of the Host tier by two more and resumes at the same position from the SSD tier
  (a resume supersedes the snapshot it resumed from, so one conversation cannot give both).

| drive | cold prefill | first resume (from 98,304) | Host resume (99,968) | SSD resume (99,968) | SSD read |
|---|---:|---:|---:|---:|---|
| 990 PRO (E:) | 10.68 s | 2.17 s | 0.32 s | **0.47 s** | 1.43 GB at 6.94 GB/s |
| P5800X (G:) | 10.68 s | 2.16 s | 0.24 s | **0.44 s** | 1.34 GB at 7.00 GB/s |
| 990 PRO, codec | 10.69 s | 2.15 s | 0.23 s | **0.45 s** | 1.42 GB at 6.96 GB/s |
| P5800X, codec | 10.67 s | 2.15 s | 0.23 s | **0.43 s** | 1.33 GB at 7.11 GB/s |

  Times are to the first token. Reading back from the SSD costs about 0.15-0.2 s over the Host tier
  at this point (the Host resume itself varies 0.23-0.32 s between runs), the same on both drives;
  the codec leaves the SSD resume unchanged (decoding runs at 20 GB/s on eight threads, below). This
  section's first version compared the first resume (2.24 s, which prefills 1,760 tokens through a
  50.6 GiB expert stream) with the SSD resume from the later snapshot (96 tokens): not the same work.
  The run wrote 12.13 GB (11.72 GB with the codec: blocks are most of it here).
- **Exactness** (exact route): FP4-Local `--ssd` (a 300 MiB Host tier, a 4 GiB SSD tier): a tap resume
  read back from the SSD tier equals the cold run, and a turn 2 resumed at turn 1's endpoint read back
  from it equals the lane-resident resume, with and without the codec, and again with the DFlash2
  drafter (a 420 MiB Host tier, about two and a half of its larger images), whose ring the SSD copies
  leave out; Qwen3.8-27B NVFP4 `ssd-restore` and `ssd-restore-mtp` (a 480 MiB Host tier): the
  prompt-tail snapshot read back from the SSD tier generates what the Device-resident engine does,
  with and without the codec. The real tests run without a write budget (its level persists in their
  shared directory).
- **The agentic replay, tier on against off** (`bench/agentic_ab`, FP4-Local on the owner's launch flags
  with `--host-context-mib 3840` in both arms, the SSD arm adding a 64 GiB tier on the 990 PRO; seed
  42, scale 1.0, corpus `a0c806c5`, 130 requests per arm; 2026-11-06, before the write policy):

| metric | no SSD tier | SSD tier | change |
|---|---:|---:|---:|
| average time to first token | 4.3 s (3.2-5.6) | 3.4 s (2.8-4.0) | −21.6 % |
| median / 90th percentile | 2.93 / 9.7 s | 2.33 / 5.5 s | −20.6 / −43.2 % |
| continuing-session turns (112), average | 4.29 s | 3.25 s | −24.3 % |
| prompt tokens served from cache | 78.8 % | 90.8 % | +12.0 points |
| prompt tokens prefilled | 1,142,284 | 497,279 | −56.5 % |
| whole-prompt re-prefills, main sessions (of 75) / subagents (of 37) | 9 / 1 | 0 / 0 | |
| output tok/s, one request decoding | 161 (156-166) | 157 (148-163) | −2.1 % |
| decode rounds/s, one request decoding | 63.0 (59.2-65.9) | 61.2 (55.6-65.1) | −2.8 % |

  Brackets are 95 % bootstrap intervals. A second run of the same build gave −26.4 % average time to
  first token, 90.8 % from cache and one-request decode **+9.0 %** (175 tok/s): the decode rows move with
  the run, not with write-back. The session resumed after idling took 0.98 s against 9.91 s.
- **The write policy on the same replay** (each row one treatment run against the same no-SSD control;
  "written" and "read" are the SSD tier's bytes; the rows from "ring left out" down are the write
  policy's strategies, in the build that ran them):

| SSD tier variant | written | read | avg / p90 TTFT | from cache | 1-request decode |
|---|---:|---:|---:|---:|---:|
| as first built (two runs) | 33.3 / 36.5 GB | 11.7 / 12.2 GB | 3.4 / 5.5, 3.2 / 7.2 s | 90.8 % | 157 / 175 tok/s |
| DFlash2 ring left out (four runs) | 27.3-29.1 GB | 10.2-11.1 GB | 3.0-3.2 / 6.1-7.0 s | 90.4-90.8 % | 158-174 tok/s |
| + half the Host tier unwritten | 24.9 GB | 11.1 GB | 3.2 / 7.0 s | 89.5 % | 158 tok/s |
| + no taps written | 24.4 GB | 14.4 GB | 3.3 / 7.5 s | 89.9 % | 164 tok/s |
| + image codec (two runs) | 25.7 / 26.9 GB | 10.3 / 10.4 GB | 3.6 / 7.6, 3.6 / 7.7 s | 90.7 % | 158 tok/s |
| + budget 8 GiB an hour | 10.0 GB | 7.2 GB | 3.3 / 6.4 s | 90.4 % | 158 tok/s |
| + budget 16 GiB an hour | 20.1 GB | 9.8 GB | 3.3 / 7.1 s | 90.4 % | 160 tok/s |
| + budget 8 GiB an hour, rate-based (rejected) | 7.6 GB | 7.3 GB | 3.5 / 8.9 s | 89.2 % | 159 tok/s |
| final build, no budget | 26.2 GB | 11.2 GB | 3.5 / 7.7 s | 90.8 % | 161 tok/s |
| final build, default 8 GiB an hour | 10.0 GB | 7.3 GB | 3.3 / 7.7 s | 90.5 % | 160 tok/s |
| no SSD tier (the control) | | | 4.3 / 9.7 s | 78.8 % | 161 tok/s |

  - Fates by kind (the second first-built run): endpoints 117 written (26.5 GB), 35 read back, 55
    superseded before any read; taps 56 written (8.9 GB), 1 read back; boundaries 7 written, 5 read
    back; nothing lost from the Host tier unwritten.
  - Leaving out the ring wrote about a fifth less with the same cache hits; drafting acceptance
    (tokens per round 2.57-2.66) stayed within the first-built runs' 2.57-2.69.
  - Half the Host tier unwritten and never writing taps each wrote about 13 % less but lost 0.7-1.1
    points of cache hits: trades, which the budget makes with less loss. Neither was kept.
  - The codec packed every image the replay wrote (171 and 181, 16 SSD slabs or 13.8 MB each), 5-10 %
    fewer bytes written. The codec runs' higher time to first token is queueing, not the codec: from
    admission to the first output both took 1.44-1.48 s against 1.42-1.50 s without the codec, while
    their queue waits were 2.0 s against 1.6-1.7 s because each arm samples its own text (85,680 and
    96,218 completion tokens against 77,140-81,214).
  - The budget at 8 GiB an hour wrote about a third as much as no budget and kept nearly every hit (no
    whole-prompt re-prefill; the session resumed after idling 2.2-2.3 s, against 0.9-1.0 s without a
    budget and 9.9 s without the tier). With the final build 48 of its 53 images were packed (the
    rest under pressure, raw). The rate-based rule (writing at
    the budget's sustained rate on the most valuable candidates from the start) wrote less and lost
    more: its value ranking wrote 13 taps and 4 endpoints, against the half-full rule's 16 and 27.
  - Runs after about 22:40 on 2026-11-06 decode more slowly than before (a ring-only run repeated at
    00:46 gave 158 tok/s against 170-174 earlier), so rows are compared within their period. One run
    under a per-day budget (12 GiB, the bucket starting full) decoded at 117 tok/s (−27 %) from the
    moment its bucket emptied; it was not reproduced (the per-hour budgets above, the policy's own
    time measured at 0.01-3 s a run) and is not explained.
- **The codec on real snapshots** (`infernix_ssd_tier_test` with `INFERNIX_TEST_CODEC_DUMP`, the Host
  tier of a replay saved with `--prefix-cache-file`; FP4-Local with DFlash2, the 136 kept slabs of
  each image): 11.9 % smaller; encoding 3.8 GB/s on one thread, decoding 4.8 GB/s on one and 20 GB/s
  on eight (a 990 PRO reads 7 GB/s). Measured entropies: exponent 3.4 bits (2.9 given the row's
  largest), top mantissa byte 7.97 bits; the DFlash2 ring would compress 17-22 % but is left out;
  INT8 page records 7.65 bits a byte (zlib 4.5 %).
- **Fixed while building** (each found by a test above): SSD jobs first held path pins, which took
  their blocks' Device copies out of the LRU, and an idle Engine refused a prompt that needed those
  pages (I/O pins replaced them); a write-back making SSD room by dropping other snapshots' backups
  let two write-backs displace each other forever (the claim bound); with half the Host tier as the
  write-back target, and with retries 100 ms apart, a request's endpoint was still unwritten when the
  next request's prefill displaced it (three quarters, and a retry at every poll, after landed
  captures are published); `cudaMallocHost` returned a 1 GiB Host chunk only 512-byte aligned, which
  unbuffered I/O refuses (chunks are allocated 4 KiB-aligned); one packed write at a time fell behind
  a 480 MiB Host tier's captures and lost the snapshot a Qwen3.5 test restores (packing only with
  slack, raw writes beside it); the real tests failed once the write budget's persisted level, spent
  by an earlier test in the same directory, refused their writes (they run without a budget).
- **Not measured here**: a Linux Engine (the POSIX path, `pread`/`pwrite` on an `O_DIRECT` file unlinked
  at creation, passes `infernix_direct_scratch_file_test`, `infernix_ssd_tier_test` and the index test
  under WSL2 Ubuntu 24.04 with g++ 13.3, `-Wall -Wextra` clean, but no Linux model run); a QLC drive
  after its SLC cache is exhausted (writes would slow, reads are issued first); the 122B and the
  35B-A3B; the budget over sessions of hours (the replay is 13 minutes).

### 16.10 Pause snapshots, ledger resumes and source choice under KV pressure (2026-11-14)

A production session on the 27B (official NVIDIA NVFP4, DFlash2, INT8 KV, four lanes,
`--max-context 230000 --kv-capacity auto`, a 72.5 GiB Host tier) served two agent conversations of
about 185K and 75K tokens, which do not fit the 239K-token pool together. Its counters: 399
preemptions, 12.8 M replayed tokens (3,543 s of Replay execution), 95.5 % of prompt tokens in cached
blocks but 69 % resumed, and continuing turns up to 142 s to the first token. The Host tier was not
the cause: four mechanisms were.

1. A pause published nothing (pause snapshots were removed in §16.8, when the A/B workload paused
   too rarely to show a gain). Under pressure the service turns (resource-scheduling §5.1) pause a
   resident every 1-4 s, and each resume replayed the request's whole generation, or the whole prompt
   prefilled so far, from the deepest snapshot published before.
2. A resume was matched over the prompt only, so no snapshot of generated tokens could serve it, and
   its binding planned no taps over the rest of the prompt, so a prefill paused twice replayed from the
   same tap twice. Each resume also counted as a GDSF hit on its source.
3. Source choice took the first candidate that fitted beside the residents now. With the other
   conversation resident, the deep source's Host-only blocks did not fit, so a fresh request took a
   source 65-71K tokens short of its cached history and prefilled the difference (needing the same
   pages within a few units, and preempting the other conversation for them).
4. A binding that could not fit evicted every evictable cached block (the waiting request's own
   prefetched path among them) and waited for every transfer before failing, on every admission pass,
   and the Engine's reclaim then evicted the resuming request's own path, 90 blocks per attempt.

The changes: a pause publishes the lane's state at its committed frontier as the request's resume
point (Qwen3.5 now as Qwen3.8-Flash-Next, §17), taken however close it lies to the lane's deepest
snapshot, with its Device slot and Host image admitted over any snapshot that is not pinned or held
(a DFlash2 drafter first takes the last round's accepted tokens; a prefill whose ring is not whole
there, YE-01, publishes nothing). A paused request is quoted and held over its whole ledger (the
Engine passes its `ResumeState` to `hybrid_sources` and `hybrid_hold_queue`), takes its deepest
source, and its resumed prefill plans taps past its paused frontier; its hits add no GDSF frequency
(§9.3). A source that fits now replaces the cost model's choice only within a prefill chunk of it
(§6.2). A binding that evicting the cache cannot make room for while another lane holds KV makes no
room and reports `reclaim_cache` false, so the Engine pauses a resident for a resume and defers a
fresh request (§8.2); a binding over blocks the head's prefetch is landing waits for the prefetch.
Three more defects surfaced on the way and are fixed: draining every transfer whenever no source
fitted (the head's prefetch among them, halving the residents' decode rate); binding a root start
when the prefetch had marked the source's path Filling; and aborting a binding with a staged Host
restore (an Engine stopping during a resume's restore) released the restore's destination pages
while its prefix fork still pinned them as sources, which terminated the process: the forks now go
first (the preemption real test's combined scenarios aborted in 3 of 6 runs before, 0 of 11 after).

Measurements, RTX 5090, same artifact and launch flags, one run each:

| workload | arm | continuing-turn TTFT mean / median / max | prompt tokens resumed | preemptions | replayed tokens | wall |
|---|---|---|---|---|---|---|
| two concurrent agent conversations (`.local` driver: 186K and 96K-token histories, six tool-loop turns each, thinking on, the owner's flags) | before | 20.0 / 1.0 / 72.3 s | 87.4 % of continuing prompts | 12 | 347 K | 219 s |
| | after | 2.9 / 1.3 / 18.3 s | 98.9 % | 2 (1 resumed from its pause snapshot) | 21.5 K (a cold 186K prefill paused once) | 59 s |
| `bench/agentic_ab`, seed 42, scale 1, `--kv-capacity 160000 --host-context-mib 16000` (§16.3) | before | all requests 2.81 / 0.36 / 89.1 s, p90 5.18 | 81.7 % (16 requests resumed short of their cached blocks, 396 K tokens) | 38 | 980 K | 14.8 min |
| | after | all requests 1.18 / 0.34 / 20.6 s, p90 3.31 | 88.0 % (8 requests, 9.3 K tokens) | 3 (all from pause snapshots) | 0 | 11.1 min |

The remaining 18.3 s two-conversation turn waited behind the other conversation's cold 186K prefill,
and the replay is sampled, so the arms generated different conversations; neither A/B was repeated.
Unfavourable or unexplained: the agentic replay's `unbacked_node_losses` rose from 0 to 13 (Device-only
blocks evicted without a Host copy; not traced), and a fresh request now waits for a resident's release
where it used to start from a shallower source at once, which can delay a request whose shallower
source would have needed only a short prefill (the one-chunk allowance bounds that case). Checks: the
index tests (a resume point displaces an unheld valuable snapshot but not a held one; resume hits add
no frequency), the Qwen3.5 preemption real test on all scenarios with backends none, MTP and DFlash2
(`cache-replay`: every resume from its pause snapshot, 0 replayed tokens; `cache-fairness`: 0 replayed
against 4,420-5,188 without the cache), the native-transaction, prefix and hybrid-prefix real tests,
and the Qwen3.8-Flash-Next prefix-cache and preemption real tests.

### 16.11 Designs against the 16.10 failure modes, and NInfer's monitor and lifecycle ideas (2026-11-14)

A review of 16.10 asked which designs would make such failures less likely, and what NInfer's
upstream offered. The changes, each in the section it concerns:

- **Two kinds of pin** (§5.2): existence (`pins`, propagated to ancestors) and the Device copy
  (`device_pins`, this node only; `transfer_pins` the transfers among them). A write in flight no
  longer makes its whole path unevictable.
- **One capacity answer** (§6.3, `hybrid_cache_room`), asked by source choice, the binding's precheck
  and the drain decision; Qwen3.8-Flash-Next's binding makes room only when its pages are reachable
  and reports `reclaim_cache` as Qwen3.5's does.
- **One source policy for both families** (§6.2, `source_policy.h`).
- **Jointly feasible Host eviction** (§9.3): nothing is evicted for an allocation that cannot
  complete; the feasibility check is O(snapshots + nodes) and guarded by operation counts.
- **The pause victim** (resource-scheduling §5.2): the resident whose pause recomputes least
  (`pause_replay_tokens`), the youngest among equals, so a Qwen3.5 DFlash2 prefill whose ring YE-01
  left incomplete is paused after a generating resident.
- **A flexible tap skipped for lack of room is retried** at the next chunk boundary (§7.4).
- **An endpoint replaces its resume point however close** (§7.7), found by the new pressure test.
- **The opener tap after an endpoint resume** (§7.1): dropped only when the resumed endpoint covers
  the latest reply (`reply_frontiers`); and a reply whose reasoning closes at once, which the template
  did not echo, left a tap at its prompt's end as its first token committed (withdrawn 2026-12-01 with the
  encoding it depended on: section 7.1, "A reply the template will not echo").
- **Observability**: `GET /monitor` (serving.md, after NInfer's monitor snapshot), the throughput
  record's pauses, resumes and replayed share, the `req#N done` record's miss kind (the tracker now
  always on), a Debug admission trace, and the `taps_retried` counter.
- **Serving**: a Chat Completions stream waits for admission instead of committing after 5 s, as
  NInfer did for #420 (LiteLLM 1.98 and raw HTTP clients took the later error frame for an empty
  success); Messages and Responses keep the grace.

Not taken from NInfer: master's source fallthrough after `5cc161ca3` (it gives up the cost model's
choice for the first fitting source, the 16.10 regression), `77418cfec`'s removal of execution splits
(Replay repeats them), its unified Device pool, and request-window heat with joint set scoring (GDSF's
`L` aging and the content-addressed tree cover them). The lifecycle tests are Program-level on the
real 27B rather than an EngineCore over a fake Program, whose contract surface is too wide to fake
faithfully.

Tests added: index tests (a transfer pin holds only its block; an infeasible allocation evicts
nothing; operation counts; NInfer #394's short turns over a 5,120-token system prompt beside a full
Host tier each resume from the previous turn's end), the scheduler's victim order, the frontend's
reply frontiers, the throughput, done-line and monitor renderings, the native-transaction test's
cached lifecycle (decode, prefill and long-prompt prefill pauses whose resumes recompute exactly the
predicted tokens: 0, 0 and, with DFlash2, 1,024 from a 2,048 tap for a 3,072-token pause; a resume
binding cancelled while its restore is staged; shutdown during one; no Device-pinned block after
each; a tap skipped with every slot held and taken a chunk later; the prompt-end tap and its
control), and the preemption real test's `conversations` scenario (two greedy three-turn conversations
over a 4,096-token pool: each later turn resumed from its previous turn's whole context, one pause
resumed from its snapshot, 0 replayed tokens, on none, MTP and DFlash2; before the endpoint rule,
DFlash2's second conversation resumed 57 tokens short).

Checks on the final build: the CPU tests the change touches (39, Windows), the same tests and the
affected targets under WSL2 Ubuntu with GCC (0 warnings), the reproducible route's request invariance
(none, MTP, DFlash2: every request identical; the default-route control differs), Qwen3.5 resume
against cold (reproducible route bit-exact for MTP and DFlash2), speculation invariance (five modes),
the preemption real test's combined scenarios ten times on none and five on DFlash2 (no failure; the
16.10 abort showed in about half such runs), the native-transaction, prefix and hybrid-prefix real
tests, and Qwen3.8-Flash-Next's prefix-cache, preemption and resume-cold real tests. The reproducible
route's bits are not expected to change (it takes the new taps only on the chunk grid, as before) and
did not in these tests.

Measurements, RTX 5090, the owner's 27B launch (§16.10's two-conversation driver, its corpus fixed to
one checkout and `temperature: 0`, so both builds see the same conversations up to scheduling), main
`8200dfa2` against this change, ten continuing turns per run:

| build | continuing-turn TTFT mean / median / max | prompt tokens resumed | pauses / Replay restores / replayed tokens |
|---|---|---|---|
| 8200dfa2 (two runs) | 2.9 / 1.2 / 18.3 s; 2.6 / 0.9 / 18.4 s | 98.6 %; 98.9 % | 2 / 1 / 21,504 each |
| this change before the prompt-end tap (two runs) | 2.8 / 1.2 / 18.4 s twice | 98.7 % | 2 / 1 / 21,504 each |
| this change (two runs) | 2.7 / 1.1 / 18.4 s; 2.7 / 1.0 / 18.4 s | 98.8 %; 98.9 % | 2 / 1 / 21,504 each |

The differences are within the base arm's own spread (its two runs differ by 0.3 s); greedy decoding
still diverged between runs of one build where scheduling differed. The prompt-end tap's effect is
direct: where a reply closed its reasoning at once, the next turn resumed from that reply's prompt end
(the small conversation's turns 2-4: 98,418, 100,497 and 102,258 tokens) where the earlier runs
resumed a whole turn earlier (turn 2 from 96,284, recomputing 2,134 tokens of its history, which the
request log recorded as a diverged miss at 98,418), and no run of the final build recorded a miss. The max is the small conversation's turn
waiting behind the large one's cold 186K prefill, paused once by a service turn and replayed from its
deepest tap (YE-01), in every run. A sampled run of the same driver (as §16.10's) gave 3.5 / 1.4 /
22.4 s with four pauses and 75K replayed tokens: its small conversation's turn 1 generated 411 tokens
during the cold prefill instead of 81, which gave each conversation a second pause; the greedy runs
show the same single pause for both builds.

The agentic replay of §16.10 (`bench/agentic_ab`, seed 42, scale 1, `--kv-capacity 160000
--host-context-mib 16000`, sampled, so each run generates different conversations), two runs per
build:

| build | TTFT mean / median / p90 / max | prompt tokens resumed | cached blocks past the resumable state | pauses (Replay restores, replayed tokens) | unbacked node losses | endpoints | wall |
|---|---|---|---|---|---|---|---|
| 8200dfa2 | 1.18 / 0.34 / 3.31 / 20.6 s; 1.32 / 0.30 / 5.25 / 17.2 s | 88.0 %; 87.9 % | 8 requests, 9.3K tokens; 6, 5.9K | 3 (0, 0); 8 (2, 14.3K) | 13; 51 | 133; 136 | 641; 624 s |
| this change | 1.27 / 0.36 / 4.81 / 13.3 s; 1.00 / 0.34 / 2.34 / 11.5 s | 87.3 %; 88.9 % | 11, 29.0K; 6, 14.2K | 26 (0, 0); 15 (0, 0) | 136; 0 | 155; 145 | 625; 637 s |

Latency and resumed share overlap between the builds; the maximum was lower in both runs (not
attributed to one mechanism) and no pause replayed. Two differences held in both sampled runs: more pauses, all resumed
from their snapshots (in the first run two large requests, 92K and 79K tokens with 3.8K and 1.7K
output tokens, overlapped for about 30 s in the 160K pool and alternated service turns 20 times; the
base runs' heavy pairs overlapped for 4 s), and more tokens in cached blocks past the request's
resumable state (14-29K against 6-9K), whose likely cause is the extra Host images (endpoints that
replace their resume point, prompt-end taps and the pauses' captures) in this deliberately small
16 GiB Host tier. Three Host image writes per run were refused (0 and 1 in the base runs); the
feasibility check now refuses a write that cannot complete before it evicts anything.

The same replay at `AB_TEMPERATURE=0`, base, new, new, base (greedy still diverged between runs:
the default route is not request-invariant and agent loops amplify a difference, so the runs prompted
5.26-6.04M tokens):

| run | TTFT mean / median / p90 / max | prompt tokens resumed | cached blocks past the resumable state | pauses (Replay restores, replayed tokens) | unbacked node losses | image write refusals |
|---|---|---|---|---|---|---|
| 8200dfa2 | 1.10 / 0.32 / 3.00 / 15.5 s | 87.7 % | 8 requests, 8.6K tokens | 0 | 1 | 0 |
| this change | 1.08 / 0.32 / 2.73 / 16.7 s | 87.3 % | 8, 4.9K | 0 | 0 | 1 |
| this change | 1.16 / 0.35 / 3.34 / 13.3 s | 87.0 % | 10, 12.4K | 0 | 26 | 1 |
| 8200dfa2 | 1.61 / 0.35 / 5.61 / 18.4 s | 87.9 % | 10, 41.5K | 5 (1, 28.7K) | 46 | 2 |

Neither difference of the sampled runs recurred: the greedy runs of this change paused nothing and
left 4.9K and 12.4K tokens past the resumable state, against the base's 8.6K and 41.5K with five
pauses, one of which replayed 28.7K tokens. The sampled runs' more pauses and past-state tokens are
therefore within this workload's run-to-run range, which the base arm spans as well; no difference
between the builds is shown either way at this sample size. The resumed share is 0.4-0.9 points lower
in the change's greedy runs (87.0-87.3 % against 87.7-87.9 %), also within the sampled runs' range
(87.3-88.9 % against 87.9-88.0 %).

### 16.12 Review of memory handling and the cache, and its fixes (2026-11-15)

A line-by-line review of every source that sizes or resizes memory or manages the cache (seven subsystem reads, each
finding checked against the code) found defects in three groups. The fixes are described in the sections they
concern; this entry is the record.

- **Wrong output.** A member inserted into `PrefillContext` on 2026-11-08 shifted a positional `rope_delta` into
  another field, so text passes after the first of a request with an image ran at rotary delta 0 (a resumed later
  turn, Replay, forced tokens) on every route; the members past the positional ones are now set by name. Replay
  passes did not wait for a Host restore's per-layer events and ran with a default execution schedule; they now wait
  as a first prefill pass does and run the Program's schedule, which changes the default route's bits for a paused and
  replayed request (the reproducible and lossless routes never pause). An expert refill after a RAM growth left keys
  resident over unread bytes when a read failed; a fill is now all or nothing. `recover_after_failure` emptied the
  index before the lanes released their references. Flash-Next: `fp16-gdn-state` could not start with the cache; a
  failed activation left its restore batch open; the cache file's signature now carries the fitted resume grid.
- **Time to first token and stalls.** A request coalesced onto a sibling's snapshot (§12.2) was re-quoted only when
  the sibling finished its whole prompt: a prefill unit now reports `snapshot_published` and the Engine re-arms
  admission. Device eviction takes blocks no snapshot can reach before any live block, and blocks whose Host write
  lands join the LRU deepest first (§9.1). Room-making waits only for the oldest pending Host write or prefetch, never
  for another lane's restore (§7.6). The blocked head's prefetch continues every cycle (§6.6); admission binds every
  free lane in one cycle; a service turn whose owner is context-blocked yields the prefill permit; the capacity error
  waits for a finished resident's release; a refused SSD write-back is retried while the Engine is idle (§5.7); the
  Host feasibility check respects the shrink ceiling and re-checks its claim after each eviction (§9.3).
- **Memory.** A resident model's automatic KV applied the display headroom on top of the OS budget (up to 960 MiB
  with the default headroom); it now follows the offloaded rule. Spill guards decide from the shared-system-memory
  reading and cover resident weights, the 122B's wide-prefill fallback and the graph set. The RAM monitor reads commit
  as well as physical memory, polls ten times faster near the pressure point and backs off a refused growth. The
  prefix cache file (format 6) is read and written unbuffered with a hash per slab; a damaged slab drops its entry.

Checks, RTX 5090, official 27B NVFP4 and Flash-Next Dense8, one build: 26 CPU tests (CTest); the native-transaction
test on none, MTP and DFlash2 (with a new Host-restored resume scenario); the hybrid-prefix real test (new scenarios:
`vision-resume`, a turn resumed past an image against the same prompt cold, token for token on the reproducible
route; `coalesce` with a leader 4,096 tokens past the shared 3,072: the follower queued 0.21 s of the leader's 0.56 s
prefill); the prefix real test; the preemption real test, all scenarios, on none (five runs), MTP and DFlash2 (three
runs); reproducible request invariance on three backends; resume against cold; speculation invariance (five modes);
Flash-Next's prefix-cache (with an injected activation fault: later resumes restore and the stop saves), preemption
and resume-cold real tests. One regression was found and fixed on the way: with the narrowed wait, a pause's tail copy
found no room beside its lane's own pending write and published no resume point (`cache-replay`, backend none, one
resume of five replayed 410 tokens); any pending Host write is waited for again.

Not measured: speed or TTFT on a served workload for any of these changes (the agentic and two-conversation A/Bs of
§16.10 were not re-run), the 122B (no real test of it was run), Linux/WSL, and the SSD tier beyond its unit tests and
the two real scenarios above. Not covered by a test: a paused image request, the full failed-round recovery (it needs
offloaded experts), the Windows spill guards on a real spill.

### 16.13 Measurements of 16.12, continuous write-through and KV capacity trades (2026-11-15)

**16.12 measured.** RTX 5090, official 27B NVFP4, greedy, deployed `49893d9c` against `96201dc1`, in the order base,
new, new, base. Two agent conversations (§16.10's driver, the owner's launch, ten continuing turns a run): TTFT mean
/ median / max 3.1 / 1.2 / 19.1 s and 3.2 / 1.3 / 19.7 s before, 2.8 / 1.1 / 16.4 s and 2.6 / 1.2 / 16.5 s after;
wall 59-61 s against 56 s. Agentic replay (§16.10's `bench/agentic_ab` launch, 132 requests): mean 1.39 and 1.42 s
before, 1.23 and 1.20 s after; max 20.7 and 16.2 s against 13.9 and 13.2 s; wall 11.3 and 11.0 min against 10.4 and
10.3 min; median (0.34-0.37 s) and p90 (4.0-5.5 s) overlap.

**Continuous write-through (both families).** A lane's blocks go to the Host tier when a tap covering them publishes
(Qwen3.5) or is taken (Qwen3.8-Flash-Next), not in one batch when the lane releases; a release writes only the blocks
past its last tap, and blocks no snapshot reaches are still not written. No difference is shown: the two-conversation
runs are level on the 27B (2.5-2.6 / 1.1-1.2 / 16.5 s in all four) and on Flash-Next Dense8 (2.3-2.4 / 2.0-2.1 /
6.0-7.2 s; the cold 182K prompt 19.6-19.7 s against 20.4-21.1 s); the agentic replay gave mean 1.18-1.24 s against
1.09-1.14 s and p90 3.7-3.9 s against 2.6-2.8 s with wall 9.4-10.1 min against 10.5-10.9 min, but the control build's
p90 was 4.2-5.1 s as the treatment of the run above, so that workload's p90 moves 2.6-5.1 s between sessions for one
build. It is kept for what it removes (the multi-gigabyte pinned batch behind a pause, whose wait regressed in
16.12's testing), not for a measured gain.

**Where a continuing turn's time goes** (the two-conversation runs' request records). Outside the Engine (HTTP body,
template, tokenisation, framing): 0.07-0.13 s on 182-190K-token turns. The Engine's queue wait: 0.4-1.2 s on the turns
that arrive while the other conversation has a request in flight, 0 otherwise. Its cause in that launch is KV
capacity: the pool held 239,232 tokens and the conversations need about 288K together, so each turn waits for the
other's request to finish (the §6.2 rule); two turns that still fitted waited out the other lane's prefill unit,
4,096 tokens long because the launch sets `--prefill-chunk 4096`.

**KV capacity trades on that workload** (same build, flags only, two runs an arm, identical within an arm):

| launch | KV pool (tokens) | continuing-turn TTFT mean / median / max | wall |
|---|---|---|---|
| the owner's flags (`--prefill-chunk 4096`) | 239,232 | 2.5-2.6 / 1.1-1.2 / 16.5 s | 56 s |
| + `--device-snapshot-slots 1` | 253,504 | 1.9 / 1.2 / 9.2 s | 52 s |
| + `--device-snapshot-slots 1 --embedding-host` | 291,136 | 1.6 / 1.1 / 6.9 s | 51 s |
| default prefill chunk (no `--prefill-chunk`) | 254,144 | 0.6 / 0.6 / 1.0-1.2 s | 59-61 s |
| default chunk + `--device-snapshot-slots 1 --embedding-host` | 306,048 | 0.5 / 0.5 / 0.7 s | 53 s |

The cold 182K prefill takes 48.3 s at the default chunk against about 49.7 s at 4,096 (idle-wide prefill takes
4,096-token steps while nothing else runs), and 43.9 s with both conversations fitting. The Device snapshot slot
default is therefore one with a Host tier (C + 1 before); one slot costs an image restore from the Host tier where
a Device slot would have served it, which these runs do not show as a loss. `--embedding-host` stays an option and
is the recommended setting for long conversations on a resident Qwen3.5 model; no launch should raise
`--prefill-chunk` for a workload with more than one conversation. Letting idle-wide prefill take 5 % of an automatic pool
(`INFERNIX_TMP_IDLE_WIDE_KV_PERCENT`) cost 7,616 tokens and gave cold prefills of 47.1 and 55.3 s against 48.3 s: not
adopted, and the switch was removed (2026-12-13, candidates QN-30).

**Kernel images.** `-lineinfo` is off by default (`INFERNIX_CUDA_LINEINFO`): the Ops kernel image carried 1.5 GiB of
PTX text and line tables beside 0.6 GiB of code; without them the driver reads 1,467 MiB of RAM instead of 4,596 MiB
and CUDA initialization takes 0.85 s instead of 2.8 s (27B ready in 5.4 s against 7.3 s), with every kernel's
machine code byte-identical. With the deployed FP4-Local flags the RAM plan holds every expert in RAM again.

Also in this change: the Host-to-Device rate of the cost model is measured (the offload link probe, or the first
restore of 64 MiB or more) instead of compiled at twice this machine's link; a prefill-cost scale fitted to executed
prompts for artifacts without fitted coefficients (ranking and snapshot valuation only); spill-guard evidence for
Flash-Next's guards and the draft screen; Device-slot adoption on a duplicate snapshot; a pause's resume point claims
its place in a full snapshot table. Checks: 27 CPU tests, the real tests of 16.12 again, the 122B offloaded real
test, the 35B MoE real test, and a WSL GCC build with 13 CPU tests.

### 16.14 Batched Host restores, more prefetch targets, and a prefill wait service measured and removed (2026-11-15/16)

**What changed.** Restores enqueue their copies, one per block and plane, as one driver call per
`copy_from_host_records` call (§6.5). The request behind the FIFO head is a prefetch target too, its room only from
blocks no queue hold names (§6.6). A prefill wait service, which let a unit's device wait plan arriving requests and
prefetch for them beside the unit (the binding still followed the unit), was measured below and removed: it cost
0.7 % of a cold prompt's prefill and gained nothing measurable. The measurements below up to its on/off A/B ran
with it.

**Agentic replay** (§16.10's `bench/agentic_ab` press launch, 132 requests, greedy; RTX 5090, official 27B NVFP4;
control `2aca67f7`, order base, new, new, base). The treatment was the build before the final one: its write-through
was batched too (removed afterwards, below). The binding figures are restores and carry over; its TTFT, wall and
preemption figures belong to that build and were not measured again:

| run | TTFT mean / median / p90 / max | wall | bindings: total / over 10 ms / slowest | copy calls a restored block | preemptions (replayed tokens) |
|---|---|---|---|---|---|
| base | 1.61 / 0.42 / 5.64 / 19.18 s | 12.3 min | 1.82 s / 26 / 125 ms | 9.71 | 8 (25,088) |
| new | 1.25 / 0.34 / 2.54 / 14.95 s | 10.8 min | 0.36 s / 9 / 37 ms | 0.96 | 18 (3,626) |
| new | 1.07 / 0.34 / 2.20 / 11.66 s | 8.4 min | 0.51 s / 8 / 97 ms | 1.44 | 2 (18) |
| base | 1.11 / 0.32 / 2.51 / 13.50 s | 9.5 min | 1.41 s / 22 / 128 ms | 12.79 | 6 (3,584) |

The Engine thread's binding time falls by two thirds to four fifths; prefetched blocks rise from 2,020-2,922 to
5,290-11,054. TTFT is not shown to change: the first run of a session is the slowest in both of today's replays
(13.8 and 12.3 min), and against the later control run the means differ by +0.14 and -0.04 s. The preemptions come
in pairs between two long requests in every run, the control's included; this workload's control runs have shown
0 to 10 (§16.13 and today), so the treatment's 18 is beyond that range once, unexplained; no preempting interval of
these runs prefetched anything.

**Why bindings took 40-140 ms.** A loop of strided copies blocks the issuing thread whenever the stream's copy queue
is full, so a binding of 750 scattered blocks (1.6 GB) held the Engine thread for about the copies' own link time.
On a copy pattern built from these runs (750 blocks in runs of 4 pages, 64 planes; every byte checked):

| copies | issue time | transfer time | link rate |
|---|---|---|---|
| one `cudaMemcpy2DAsync` a run and plane (before) | 103-110 ms | 108-111 ms | 14.4-14.7 GB/s (8.3 GB/s in runs of 1.5) |
| one `cudaMemcpy3DBatchAsync` a layer, same transfers | 102-109 ms | 109-112 ms | 14.2-14.6 GB/s |
| one `cudaMemcpyBatchAsync` a layer, a copy a page and plane (now) | 36-38 ms | 67 ms | 23.8 GB/s |
| Device to Host, strided against batched | 94 / 34 ms | 98 / 58 ms | 16.2 / 27.4 GB/s |

750 blocks still hold the thread about 35 ms (the queue fills); 250 take 6 ms (32 before). Restores of the models
that stream experts over the link (Qwen3.8-Flash-Next, the 122B) take the same batch; their speed under restore
pressure was not measured (their two-conversation runs restore nothing).

**Built and removed.** Restoring in Host slab order with each run's Device pages taken together (and the binding's
slab sort of `96201dc1`): copy calls a block 13.3-17.5 against 10.5-13.9 for the control, slowest binding 118-143 ms
against 122-142 ms; the batch makes the order irrelevant. Prefetching for paused requests (over the ledger, up to
the paused frontier): 8 and 31 preemptions against 1 and 2, two requests paused 12 and 15 times, every preempting
interval carrying a 169-1,010-block prefetch (the control's: none); §6.6. Batching write-through as restores are
(on the copy pattern above 34 ms of issue against 94, 27.4 GB/s against 16.2): on the 27B's two conversations the
cold 182K prompt's first token came 0.6 s later in both runs (48.96 s against 48.27-48.34 s) with its GPU prefill
time unchanged (32.46 s), the Engine's post-processing 0.15 s longer and its device waits 0.5 s longer; its 4,400
written blocks had become 283,000 copies, half of them 1 KiB scale rows. Write-through issues one strided transfer
a call again.

**Two conversations** (§16.10's driver, ten continuing turns a run): on the 27B at the default flags every arm gave
0.51 / 0.51-0.52 / 0.68-0.70 s with no Host restore at all (KV pool 268,416 tokens); on Qwen3.8-Flash-Next Dense8
1.86-2.02 / 1.98-2.00 / 2.05-3.86 s in both arms. Their queue wait (about 1.5 s on Flash-Next) is the other lane's
call, which the binding still waits for. On the final build the 27B gave 0.50-0.51 / 0.52 / 0.68-0.70 s in all four
runs; its cold 182K prompt took 48.24 and 48.73 s against 48.13 and 48.36 s for the control (48.53 and 48.36 s
against 48.40 and 48.28 s on the earlier build), the GPU prefill time unchanged and the difference in device waits
outside the prompt's own passes: a mean of +0.18 s (0.4 %) over the four treatment runs, overlapping the control's
spread. The 96K prompt took 12.25-12.29 s in every run.

**The prefill wait service on and off** (the final build, `INFERNIX_TMP_NO_PREFILL_WAIT_SERVICE=1` detaching it, the
same two conversations, order off, on, on, off, off, on, on, off; the switch confirmed in each arm's startup log): the
cold 182K prompt's first token came after 47.81, 48.37, 48.32 and 48.39 s without it and 48.60, 48.77, 48.37 and
48.47 s with it, a mean of +0.33 s (0.7 %), three of the four above every run without it; its GPU prefill time was
the same (32.20-32.44 s against 32.32-32.45 s) and the difference lay in the Engine's device waits (46.19-46.73 s
against 46.79-47.12 s). The 96K prompt: 12.23 s against 12.25 s on average; continuing turns 0.50-0.53 s either way.
So the service costs about 0.7 % of a cold prompt's prefill. Under KV pressure (the agentic replay, the switch passed
through `AB_TREATMENT_ENV` and confirmed in each arm's log, order off, on, on, off): TTFT mean 1.26 and 1.28 s
without it against 1.28 and 1.18 s with it; p90 3.16 and 4.50 s against 4.14 and 4.96 s; max 15.9 and 14.3 s
against 14.4 and 16.8 s; wall 10.1 and 9.9 min against 12.3 and 11.5 min (the middle runs, but the middle runs of the
replay below were the slowest with one configuration too, so the wall is not attributed); bindings 0.67 and 0.85 s
in all against 0.52 and 0.45 s; prefetched blocks 3,038 and 3,099 against 9,807 and 8,107; preemptions 14 and 2
against 1 and 0. It copied three times as much ahead of admission without a faster first token, so it was removed.

**The agentic replay on the final build** (the same launch, order base, final, final, final, final, base; the two
middle runs were meant to detach the service, but the replay runner passes a server only the `INFERNIX_TMP_*`
switches its `AB_*_ENV` names, so all four ran with it): TTFT mean 1.38 and 1.28 s for the control against 1.20, 1.42,
1.16 and 1.16 s; p90 4.32 and 3.78 s against 4.47, 5.40, 3.27 and 2.43 s; max 32.1 and 15.2 s against 12.2-20.3 s;
wall 10.5 and 9.7 min against 9.8-12.3 min; preemptions 13 and 8 against 2, 16, 20 and 8. Bindings took 1.38 and
1.22 s in all (22-23 over 10 ms, slowest 117-120 ms) against 0.40-0.56 s (7-12, 82-100 ms), and restores 10.1-12.4
copy calls a block against 1.0-1.2. The binding gain holds; TTFT, wall and preemptions overlap the control's.

**`--embedding-host` on the 35B-A3B** (two runs an arm): KV pool 852,928 → 899,456 tokens, continuing TTFT 0.30 s
either way, cold prefill 0.5-0.8 % slower (96K tokens 7.22-7.24 s against 7.27-7.29 s; 182K 26.57-26.63 s
against 26.72-26.73 s); on the 27B 0.3 % (§16.13's runs). It stays off by default.

Checks on the committed build (the wait service removed): 27 CPU tests; the device test in every sync mode; the
KV-cache test (a restore's record copy is one call); the native transaction test on three backends (a queued turn's
history prefetched, its binding then restoring none of the 30 blocks the plain binding restored, tokens equal; the
restore in 16-17 calls); the 27B hybrid-prefix, prefix, preemption (three backends), resume-against-cold and
invariance tests; Flash-Next prefix-cache, preemption, resume-against-cold (MTP and DFlash2) and decide tests; the
122B offloaded and 35B MoE tests. Flash-Next's resume-against-cold test had been run without its drafter arguments
in the checks of 16.12 and 16.13, so it checked nothing there.

## 17. Qwen4 binding (Qwen3.8-Flash-Next)

`Qwen4ExpForCausalLM` keeps every routed expert in pinned Host RAM and streams them into a Device
expert cache, so VRAM and pinned RAM are budgeted against the experts. Its prefix cache reuses this
design's index (`runtime/prefix_cache`: tree, snapshots, GDSF, superseding, `plan_taps`) and the
frontend's keys and hints (`block_hashes`, `block_extras`, `tap_hints`) unchanged; the physical
binding and its orchestration are its own (`src/models/qwen4/program/prefix/`). The model-level
rules, measurements and the build record are in the
[Flash-Next design](qwen3_8-flash-next-design.md) §19.3.1; this section states the contract.

| area | Qwen4 |
|---|---|
| Configuration | `normalize_engine_options` resolves the Host tier per architecture (default the common 8 GiB, `kDefaultHybridHostCacheBytes`; 0 is refused), no Device snapshot slots (`--device-snapshot-slots` is refused), the common tap budget (8, ladder max(4096, 2 x chunk), gap max(1024, chunk)). A Qwen4 Engine runs with the cache or with the context cache disabled |
| Snapshots | Host-born only: a capture reserves Host slabs and copies the lane's state image (GDN recurrent and conv state, PLE state, QSA tails, the MTP drafter's saved residual) and its partial page, one decoder layer at a time on the transfer stream; the next call of the lane waits per layer, and a page that returns to the pool while a capture still reads it (the lane's release, a block's eviction) orders the compute stream after that copy. Restores are one batch per admission on the restore stream, waited on per layer by the first call; a resume whose cached state reaches its paused frontier decodes without a call, so its binding orders the compute stream after the whole restore |
| MTP drafter | Cells and anchors follow rules MR1-MR6 (design §19.3.1): blocks record `mtp_next`, snapshots `mtp_written`/`mtp_next`; a resume whose continuation differs rewrites the anchor's last cell in a private copy |
| Admission | Two sources per request: the affordable snapshot chosen without a lane, then the root. `start_binding` re-selects for the actual lane (crediting a lane-resident snapshot) and returns no reservation when the choice changed, so the Engine falls back to the root; otherwise it reserves the prompt's pages plus one round, and later rounds grow the lane (design §19.3.13). A prefetch landing over the prompt's path is waited for before matching, and pending Host writes are drained before a cached source is given up (as §6.6). The FIFO head's and the next queued request's Host-only blocks are prefetched into free and Host-backed Device pages (the second only from blocks no queue hold names), never growing the pool into the expert frames (`RuntimeStats::hybrid_prefetched_blocks`). A fresh request whose prompt shares a prefix (media agreeing, as §12.2) with a lane still prefilling waits for that lane's snapshot at the divergence when the predicted wait is within half the queue timeout: an exact tap is planned there (splitting the lane's pending call) and published as a Boundary. Shortages are reclaimed by evicting unpinned cached Device blocks |
| Taps | `plan_taps` with Vision exclusions, then the call planner (`prefix/call_plan.h`): boundary exact taps (Explicit, Structural) always split; the generation opener and Automatic taps split only when the split adds at most 0.1 s of call cost (a CPU-served opener tail costs ~35 ms), else become flexible. Taps planned as boundaries (Explicit, Structural, coalescing, branch) are published as `SnapshotKind::Boundary`. A branch tap is an exact boundary tap where the prompt leaves its cached path (the end of its matched blocks), planned when that point is at least 1,024 tokens past the resume frontier (`kBranchTapMinTokens`): a client re-sending a long transcript with new content inserted before its end then resumes at the branch instead of the last chunk boundary (measured 2026-10-17, Dense8, 40K-token transcript, chunk 16,384: re-sent queries reuse 40,128 against 32,768 tokens, time to first token 0.6-1.1 s against 2.1-2.2 s, the first diverging query +0.6 s for the split; the agentic replay, seeds 42/43 at scale 0.5, keeps its cache hits: 84.6 against 84.5 % and 84.9 against 85.2 %). Unlike Qwen3.5's removed branch-point taps (§16.8), a Flash-Next prefill call has a large fixed cost (the expert stream), so re-prefilling the shared tokens after a chunk boundary costs nearly a full call. With offloaded experts the opener is kept after endpoint resumes; a resume from an opener snapshot whose capturing request had resumed from an endpoint counts `endpoint_mismatch_fallbacks`. With resident experts a request that resumed at its latest reply's endpoint, from a client that returns reasoning, plans neither the opener nor the automatic marker (§7.1), so that counter misses its fallbacks. A tap whose capture the Host tier refuses for room is queued again as a flexible tap for the next call boundary (2026-11-15, as Qwen3.5's retry of §7.4); a resume from the request's own pause snapshot keeps the forward opener rule and starts no echo lineage |
| Supersession | Unlike §9.3, a request's captures never supersede its own earlier ones: its first capture (tap or endpoint) supersedes the snapshot it resumed from and the endpoints it went past; its ladder taps, system-block boundary and the prompt's last tap stay retained and GDSF values them. In agentic replays the edits and loop-detection side calls diverge at exactly those taps: superseded first, a full Host tier evicted them before they were reused |
| Prefill calls | The plan's calls from the resume frontier: without exact taps `F, F + chunk, ...` (for F = 0 the cold grid). Calls of at most 8 columns are CPU-served and promote experts at the decode rate. Without `free-cache-resume` (the reproducible route) every tap, coalescing point and resume frontier lies on the prefill-chunk grid (`ProgramImpl::resume_grid`), so a resumed prefill's calls are the cold prefill's: several prefill routes change their arithmetic with the call's width (model-quality.md §6.7) |
| Vision | A resume frontier strictly inside an item, or past its start in the block it begins in (rule 3 of §6.1), is never chosen; items ending at or before the frontier are not encoded again (the encode window is planned from the frontier); suffix M-RoPE positions come from the prompt |
| Statistics | `RuntimeStats::hybrid_*` and the request log's `prefix_cache_hit_tokens` / `prefix_cache_block_tokens` as in Qwen3.5 |
| Persistence | As §5.5, the shared file (`runtime/prefix_cache/persist_file.cpp`, version 5) under its own magic `NINFQ4PC` and geometry, bound in `prefix/persist.cpp`: the block table also stores each block's `mtp_next`, the snapshot table each snapshot's superseded flag; snapshot meta travels inside each image's header slab and is validated by the state-image layout fingerprint, which the file's geometry also records. Saved at the Engine's stop after every lane is released; loaded into the empty cache at startup. The file's signature carries the fitted resume grid (`;grid=`, 2026-11-15): the prefill chunk is fitted to free VRAM at each start, and a file saved under another grid held taps a reproducible start would otherwise resume from with other call widths than its own cold prefill |
| SSD tier | As §5.7 (`prefix_select` promotes the source a quote chooses; a binding skips sources only on the SSD). Snapshot meta and `mtp_next` stay with their index entries, so an SSD copy is the Host slabs' bytes alone, and it leaves out the DFlash2 ring (`ssd_image_slabs`: 136 of 184 FP4-Local image slabs; a promotion zero-fills the rest) |
| Preemption | A pause publishes the lane's blocks and its state at the frontier to the cache, as a consistent abort does, and releases the lane (design §19.3.13); the resume binds from the deepest snapshot, without replay when it sits at the paused frontier. The resume waits only for its own pause capture (not for every transfer in flight, which stalled the other lanes' decode), and a request paused after its first token is quoted over its ledger, so it never waits for an SSD promotion of a prompt snapshot it would not use (2026-11-15) |
| Failure | A row with non-finite logits withdraws the request's entries (§7.8): its captures are Host-born, so the release first drains the transfer stream and reads each capture's publication (the lane keeps its capture ids until its release). A `RecoverableExecutionError` (an expert record that could not be read) still empties the whole cache, since the failed round's state is unknown for every lane |
| Not built | Device snapshot slots, prefill CPU assist and C > 1 extras (design P7, P8) |
