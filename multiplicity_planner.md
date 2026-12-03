# Multiplicity Miss Planner

## 1. The Core Idea

In an offloaded Mixture-of-Experts (MoE) model, most experts do not fit in GPU VRAM at once. During every layer of token generation, each active token selects a small set of experts; any expert not currently resident in the VRAM cache is a **miss** that must be served either by:

- **The GPU over PCIe**: transfer the expert's weights across PCIe into GPU staging memory and run the expert on the GPU.
- **The CPU worker pool**: read the expert's weights directly from host RAM and compute the expert on the CPU while the GPU works in parallel.

When a generation round processes multiple tokens together—across **multiple concurrent decode lanes**, **speculative verification drafts**, or **branching verification trees**—different tokens in the same round often pick the same expert. The number of active tokens routed to an expert in the current layer is its **multiplicity**.

GPU and CPU have opposite cost shapes as multiplicity grows:

- **GPU over PCIe** pays a large one-time transfer cost to move the expert's weights across the bus, then computes each additional token for almost free. Moving an expert used by 6 tokens amortizes the PCIe transfer by 6x.
- **CPU in host RAM** avoids PCIe weight transfer entirely, so a 1-token miss is relatively cheap, but its compute cost grows much faster with each additional token.

The **multiplicity miss planner** exploits this asymmetry: instead of splitting misses blindly by count or arrival order, it keeps **high-multiplicity misses on the GPU** and spills **low-multiplicity tail misses to the CPU**, balancing both sides so they finish at roughly the same time.

```mermaid
flowchart LR
    M["Non-resident Pinned RAM Misses"] --> HI["High Multiplicity (many tokens)"]
    M --> LO["Low Multiplicity (1 to 2 tokens)"]
    HI --> GPU["GPU via PCIe Staging: One weight transfer amortized across many tokens"]
    LO --> CPU["CPU Worker Pool: Zero PCIe weight traffic, cheap per-expert compute"]
    GPU --> JOIN["Parallel Join: Layer completes when the slower side finishes"]
    CPU --> JOIN
```

---

## 2. Memory Tiers and Live Classification

An expert can reside in one of four storage tiers:

1. **VRAM Cache** — already on the GPU; computed immediately with no transfer.
2. **Pinned Host RAM** — page-locked system memory reachable by both GPU DMA over PCIe and CPU threads; this is the flexible pool that the planner splits between GPU and CPU.
3. **Unpinned (Pageable) Host RAM** — overflow host memory when pinned RAM is constrained; not directly stageable by GPU DMA, so narrow misses go straight to the CPU worker pool, which resolves their host location locally without copying them into pinned memory.
4. **SSD Tier** — no copy in host RAM; served through the asynchronous SSD fetch path.

On every layer, the planner classifies every routed expert using **live residency state** (no stale mirror tables). Masked-out padding tokens (such as unused slots in a verification tree) and low-weight tail-skipped experts are excluded before counting multiplicity, so every expert's count reflects only real active work.

```mermaid
flowchart TD
    START["Routed Expert in Current Layer"] --> RES{"Resident in VRAM Cache?"}
    RES -->|Yes| VRAM["Compute directly on GPU (no miss)"]
    RES -->|No| SKIP{"Tail-skipped or all tokens masked?"}
    SKIP -->|Yes| DROP["Skip work (zero contribution)"]
    SKIP -->|No| WIDE{"Active multiplicity greater than 8?"}
    WIDE -->|Yes| GPU_WIDE["Keep on GPU wide compute path"]
    WIDE -->|No| TIER{"Host Storage Tier?"}
    TIER -->|Pinned Host RAM| FLEX["Flexible Miss Pool (split by multiplicity)"]
    TIER -->|Unpinned Host RAM| CPU_FORCE["Forced CPU Miss (resolved locally on host)"]
    TIER -->|SSD Only| SSD["Asynchronous SSD Fetch Channel"]
```

---

## 3. Exact Monotonic-Cut Scheduling

Because GPU's relative advantage strictly increases with multiplicity, an optimal parallel split between GPU and CPU always has a **monotonic cut**:

- Every pinned miss **above** the cut multiplicity goes to the GPU.
- Every pinned miss **below** the cut multiplicity goes to the CPU.
- Only misses **at** the cut multiplicity itself are divided between the two.

A naive descending greedy pass that assigns experts one by one as it walks from high multiplicity down to low multiplicity can make poor decisions: as soon as GPU accumulates a couple of heavy misses, it starts pushing medium-high multiplicity experts onto the CPU before seeing a large tail of 1-token misses waiting at the bottom.

To avoid that trap, the planner computes the exact two-machine monotonic cut in three compact stages:

1. **Seed fixed work**:
   - Wide misses (more than 8 tokens) pre-load the projected GPU time.
   - Forced unpinned host-RAM misses pre-load the projected CPU time.
2. **Fill CPU from the bottom up (multiplicity 1 upward to 8)**:
   - Place narrow pinned misses onto CPU starting with the smallest multiplicities up to the round's CPU job capacity. Any overflow past the CPU job cap automatically stays on GPU at the highest multiplicities.
3. **Promote from the top down (multiplicity 8 downward to 1)**:
   - Move pinned misses from CPU to GPU starting at the highest multiplicity as long as GPU staging capacity allows and moving one more expert reduces (or ties) the overall parallel completion time, `max(projected GPU time, projected CPU time)`.
4. **Widest-first CPU dispatch**:
   - Once the CPU's final set of misses is chosen, jobs are ordered from widest to narrowest (longest-processing-time-first) so CPU worker threads pick up multi-token jobs first and avoid a late straggler at the end of the layer.

```mermaid
flowchart LR
    subgraph SEED["1. Fixed Work"]
        W["Wide misses (more than 8 tokens) -> GPU baseline time"]
        U["Unpinned RAM misses -> CPU baseline time"]
    end

    subgraph FILL["2. Fill CPU Bottom-Up (multiplicity 1 to 8)"]
        B1["m = 1 tail misses -> CPU first"]
        B2["m = 2, 3, ... -> CPU until job cap"]
        B3["Any overflow past cap -> stays on GPU (highest m)"]
    end

    subgraph PROMOTE["3. Promote to GPU Top-Down (multiplicity 8 to 1)"]
        P1["Pick highest-m pinned miss still on CPU"]
        P2{"Does moving to GPU reduce or tie max(GPU time, CPU time)?"}
        P3["Move to GPU and continue downward"]
        P4["Stop: exact cut point reached"]
        P1 --> P2
        P2 -->|Yes| P3 --> P1
        P2 -->|No| P4
    end

    subgraph DISPATCH["4. Dispatch"]
        D1["GPU stages high-m misses over PCIe"]
        D2["CPU runs low-m misses widest-first (LPT)"]
    end

    SEED --> FILL --> PROMOTE --> DISPATCH
```

### Concrete Multi-Lane Example

Consider an 8-lane decode round where one layer hits 26 pinned misses: one expert shared by all 8 lanes (`m = 8`), one shared by 6 lanes (`m = 6`), and 24 single-lane tail misses (`m = 1`).

- **Without a monotonic cut**, an interleaved greedy walk sees `m = 8` go to GPU, sees GPU time jump ahead of CPU's zero time, and sends `m = 6` to CPU—wasting CPU compute on a 6-token expert while later paying PCIe transfers for 1-token misses.
- **With the monotonic cut**, both `m = 8` and `m = 6` stay on GPU (amortizing two PCIe transfers across 14 tokens), and the 24 single-token misses are split across GPU and CPU right at the point where both sides finish together.

---

## 4. Zero-Overhead Execution Timeline

Planning must be fast enough that it never costs more time than it saves. The design avoids extra kernel launches, host-side scheduling round-trips, and dedicated VRAM scratch buffers:

- **Fused planning (up to 32 tokens per round)**: routing, expert dispatch grouping, multiplicity-cut planning, CPU input publishing, and SSD fetch planning all execute inside a single GPU step.
- **Wider verification rounds (more than 32 tokens)**: the exact same multiplicity-cut logic runs automatically in the standalone planning step, compacting only the input columns actually needed by CPU jobs before publishing them.
- **Zero extra VRAM scratch**: GPU-assigned pinned misses reuse the existing direct PCIe staging path, preserving split gate/up-and-down overlap, compressed host expansion, and free VRAM cache promotions.
- **Graph-compatible cost parameters**: a tiny 64-byte cost table sits in host-mapped memory and is read dynamically on every replay, so captured execution graphs stay valid even as hardware balance adapts between rounds.

```mermaid
sequenceDiagram
    participant GPU_Main as GPU Main Stream
    participant GPU_Stage as GPU Staging Stream
    participant CPU_Pool as CPU Worker Pool
    participant SSD_Queue as SSD Fetch Queue

    GPU_Main->>GPU_Main: Route tokens, group by expert, run monotonic cut
    par Parallel Execution Across All Tiers
        GPU_Main->>GPU_Main: Compute VRAM-resident experts
    and
        GPU_Main->>GPU_Stage: High-multiplicity pinned misses
        GPU_Stage->>GPU_Stage: Transfer over PCIe and compute on GPU
    and
        GPU_Main->>CPU_Pool: Low-multiplicity pinned + unpinned misses (widest-first)
        CPU_Pool->>CPU_Pool: Resolve unpinned locally and compute in host RAM
    and
        GPU_Main->>SSD_Queue: SSD-only misses
        SSD_Queue->>GPU_Stage: Async read into staging and compute on GPU
    end
    GPU_Stage-->>GPU_Main: Staged expert outputs ready
    CPU_Pool-->>GPU_Main: CPU expert outputs ready
    GPU_Main->>GPU_Main: Combine weighted expert outputs for all active tokens
```

---

## 5. Multi-Lane Decode and Verification Reuse

The same planner handles every generation round shape uniformly while leaving prefill on its dedicated streaming/split pipeline:

- **Single-lane decode (1 token)**: every miss has multiplicity 1, so the cut reduces cleanly to a hardware-calibrated PCIe-vs-CPU balance.
- **Multi-lane concurrent decode (2 to 8 lanes)**: concurrent requests share popular experts, creating genuine multiplicity spread (`1` through `8`) even when generating one token per lane—making multi-lane decode one of the highest-value scenarios for multiplicity sorting.
- **Pair speculation and multi-lane verification**: combines batch concurrency with speculative draft tokens, seamlessly spanning both the fused path (up to 32 total tokens) and the wider fallback path (above 32 tokens).
- **Branching tree verification (masked columns)**: excluded tree padding slots are filtered out before multiplicities are counted, preventing masked tokens from inflating an expert's width or misclassifying a narrow miss as wide.
- **Scaled CPU job capacity**: for multi-lane and speculative configurations, the CPU service's per-layer job capacity scales automatically with the round's total token budget rather than stopping at a fixed single-lane limit, letting the cost equalizer decide how many tail misses move to CPU.

---

## 6. Startup Calibration and Closed-Loop Adaptation

Rather than relying on hand-tuned magic ratios that break across GPUs, PCIe link widths, CPUs, or quantization formats, the planner calibrates its cost model automatically from hardware measurements at engine startup:

1. **PCIe transfer cost per expert** is computed from the actual expert record size divided by the measured host-to-device PCIe link bandwidth.
2. **CPU base cost and per-token marginal cost** are derived from the settled startup CPU benchmarks measured under realistic bus activity (comparing single-token expert throughput against multi-token column throughput).
3. **Between-round self-tuning**: during normal operation, the engine monitors the CPU pool's observed speed ratio relative to startup calibration and smoothly adjusts the effective PCIe-vs-CPU balance between rounds—within bounded safety limits so sudden transients cannot destabilize scheduling.
4. **Reproducible mode**: when deterministic execution is requested, between-round adaptation is locked off so startup-calibrated rates stay frozen and identical requests always produce identical scheduling decisions.

```mermaid
flowchart LR
    PROBE["Startup Hardware Probes: Measured PCIe bandwidth and CPU rates"] --> INIT["Initial Cost Table in Host-Mapped Memory"]
    INIT --> ROUND["Generation Round (decode, pair, or tree verify)"]
    ROUND --> OBS["Observe CPU Worker Speed Ratio"]
    OBS --> MODE{"Reproducible Mode?"}
    MODE -->|Yes| FREEZE["Keep Startup Cost Table Frozen"]
    MODE -->|No| CTRL["Bounded Smoothing Controller updates balance between rounds"]
    CTRL --> INIT
    FREEZE --> ROUND
```
