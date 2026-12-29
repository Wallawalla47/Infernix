#pragma once

// The Engine's memory: what a plan expects and what a running Engine uses. A part of infernix/types.h.

#include "infernix/kv_format.h"
#include "infernix/types/choices.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

namespace infernix {

struct ArenaMemorySummary {
    std::size_t capacity_bytes  = 0;
    std::size_t used_bytes      = 0;
    std::size_t peak_used_bytes = 0;
};

// Logical regions within the one physical workspace allocation. These byte values describe
// layout and live extents and must not be added to workspace.capacity_bytes.
struct VisionWorkspaceMemorySummary {
    std::uint32_t aggregate_prompt_tokens = 0;
    std::uint32_t max_item_tokens         = 0;
    std::size_t general_capacity_bytes    = 0;
    std::size_t encode_peak_bytes         = 0;
    std::size_t handoff_offset_bytes      = 0;
    std::size_t handoff_capacity_bytes    = 0;
    std::size_t handoff_active_bytes      = 0;
    std::size_t handoff_peak_bytes        = 0;
};

// Offloaded routed experts (Qwen3.5-122B-A10B): the VRAM expert cache's frames now and at startup,
// the staging slots misses are copied through, and the host RAM holding expert records (with the SSD
// tier the rest are read from the artifact on use).
struct ExpertCacheMemorySummary {
    std::uint32_t frames         = 0;
    std::uint32_t startup_frames = 0;
    std::uint64_t routed_experts = 0; // layers x experts
    std::uint64_t frame_bytes    = 0; // one frame
    std::uint64_t staging_bytes  = 0;
    bool ssd_tier                = false;
    std::uint64_t host_ram_bytes = 0;
    // An elastic text KV (it grows from the frames): its backed and total pages and the device bytes
    // mapped for them now; 0 pages when the KV is a fixed part of the sequence memory.
    std::uint32_t kv_backed_pages   = 0;
    std::uint32_t kv_capacity_pages = 0;
    std::uint64_t kv_backed_bytes   = 0;
};

// The memory a Program holds now, by category (RuntimeStats::memory; serving.md, the JSON telemetry's `memory`).
// Each figure is what is allocated (reserved, which is what the OS counts as used); the `*_used` figures are the
// occupied share inside a part. The parts of one kind never overlap. The CUDA context, the driver's own allocations
// and buffers no part names are not counted: the process's own usage less the parts.
struct MemoryUsage {
    struct Device {
        std::uint64_t weights       = 0; // the model's device weights, the drafter's excepted
        std::uint64_t drafter       = 0; // a separate drafter's weights, and the drafters' columns, rings and pools
        std::uint64_t adapter       = 0; // a LoRA adapter's factors (--lora; its per-call U is in `workspace`) and an
                                         // ablation sidecar's direction (--ablate)
        std::uint64_t experts       = 0; // the VRAM expert cache's frames that hold experts
        std::uint32_t expert_frames = 0;
        std::uint64_t kv            = 0; // the KV cache's backed pages and tables, less `prefix`'s pages
        std::uint64_t kv_used       = 0; // of them, pages holding requests' tokens
        std::uint64_t mtp_kv        = 0; // the MTP drafter's own KV page pool (Qwen3.5 with --spec mtp), not in `kv`
        std::uint64_t state         = 0; // recurrent (GDN) state, per-request rows and records, call inputs and outputs
        std::uint64_t prefix        = 0; // the prefix cache's device snapshots and the KV pages only it holds
        std::uint64_t workspace     = 0; // activation workspace, with frames the expert cache lends to prefill and vision
        std::uint64_t cuda_graphs   = 0; // CUDA Graph executables (measured when they were prepared)
        // Device memory the start planned for the Program and the Program did not allocate (its plan's CUDA graph
        // allowance and estimates beyond what it took): kept for its later allocations, free on the device meanwhile.
        // Inkling 2 reports it; 0 elsewhere.
        std::uint64_t reserved      = 0;
        std::uint64_t staging       = 0; // copy staging and tables (expert misses, the expert cache's tables)
    } device;
    struct Host {
        std::uint64_t experts        = 0; // expert records in RAM
        std::uint64_t expert_records = 0;
        std::uint64_t prefix         = 0; // the prefix cache's Host tier
        std::uint64_t prefix_used    = 0; // of it, slabs holding entries
        std::uint64_t weights        = 0; // weights kept in RAM (pinned mirrors and escapes, the embedding, a vision tower)
        std::uint64_t ngram          = 0; // the Qwen4 family's n-gram table in RAM, or its row cache
        std::uint64_t ngram_used     = 0; // of it, the rows it holds (all of a table in RAM; a row cache's filled slots)
        std::uint64_t ngram_archive  = 0; // the n-gram drafter's conversation archive (--ngram-archive-mib)
        std::uint64_t staging        = 0; // pinned staging buffers
    } host;
    struct Ssd {
        std::uint64_t prefix         = 0; // the prefix cache's SSD tier file
        std::uint64_t prefix_used    = 0;
        std::uint64_t experts        = 0; // expert records read from the artifact on use (not in RAM)
        std::uint64_t expert_records = 0;
        // The n-gram table's rows read from its volume on use (--ngram-residency volume): the table less the rows its
        // RAM row cache holds. 0 when the table is in RAM.
        std::uint64_t ngram = 0;
    } ssd;
    std::uint64_t vram_headroom = 0; // device memory the Engine keeps free for the display and other programs
};

// One reading of the Engine's device memory (Engine::device_memory): the card's total and free bytes (cudaMemGetInfo;
// under a Windows video-memory budget past it, or with several devices, the budget less this process's use) and,
// where the OS reports them (Windows WDDM, WSL2), this process's own use of the device's memory and of the system
// memory it page-locked for the device.
struct DeviceMemoryReading {
    std::uint64_t total_bytes = 0;
    std::uint64_t free_bytes  = 0;
    std::optional<std::uint64_t> process_bytes;
    std::optional<std::uint64_t> process_pinned_bytes;
};

struct MemorySummary {
    int device                                = 0;
    std::uint32_t max_context                 = 0;
    KvCapacityMode kv_capacity_mode           = KvCapacityMode::Explicit;
    std::uint32_t kv_capacity                 = 0; // Resolved page-aligned Main KV capacity.
    std::uint32_t kv_capacity_page_groups     = 0;
    std::uint32_t kv_capacity_max_page_groups = 0;
    KvCacheStorage kv_cache                   = KvCacheStorage::BFloat16;
    ArenaMemorySummary weights;
    // Beside the weights' arena: the DFlash2 drafter's proposal-head screen, and a LoRA adapter's factors (--lora).
    std::size_t draft_screen_bytes = 0;
    std::size_t adapter_bytes      = 0;
    ArenaMemorySummary sequence;
    ArenaMemorySummary workspace;
    std::optional<VisionWorkspaceMemorySummary> vision_workspace;
    std::size_t minimum_runtime_reservation_bytes = 0;
    std::size_t kv_capacity_increment_bytes       = 0;
    std::size_t runtime_reservation_bytes         = 0;
    std::size_t available_after_weights_bytes     = 0;
    std::size_t available_after_startup_bytes     = 0;
    std::size_t vram_headroom_bytes               = 0;
    std::size_t planned_slack_bytes               = 0;
    std::size_t workspace_logical_peak_bytes      = 0;
    // The CUDA Graph memory the KV sizing set aside. Qwen4 with resident experts and a topped-up pool
    // (--kv-capacity auto): the startup capture's measured bytes plus the reserve kept for the graphs not yet captured.
    std::size_t cuda_graph_allowance_bytes        = 0;
    // Device memory CUDA Graph preparation actually took at startup (instantiating, uploading and
    // launching every executable), in the driver's allocation granularity: Qwen3.5 reads this
    // process's own device memory where the OS reports it (Windows, WSL2) and free memory before
    // minus after elsewhere; Qwen3.8-Flash-Next reads free memory. 0 without CUDA Graphs, and also
    // when the graphs fit in memory the driver already held (StartupPhase::CudaGraphPrepare reports
    // the preparation itself).
    std::size_t cuda_graph_measured_bytes         = 0;
    // The graphs past cuda_graph_allowance_bytes take device memory back from an elastic expert-frame pool (Qwen3.8-
    // Flash-Next: a fixed 128 MiB reserve, the frames shrinking by chunks for the rest, by design), so a measured
    // figure above the allowance is not a shortfall.
    bool cuda_graph_excess_absorbed               = false;
    std::size_t kv_payload_bytes                  = 0;
    // With offloaded experts (beside runtime_reservation_bytes, which excludes them). A Qwen4-35B-A3B start that
    // keeps its routed experts resident reports one too, of 0 frames.
    std::optional<ExpertCacheMemorySummary> expert_cache;
};

// Engine::plan's device: the free memory it planned against is read live, so another process's use
// counts as used.
struct EnginePlanGpu {
    std::string name;
    std::uint64_t total_bytes = 0;
    std::uint64_t free_bytes  = 0;
    // The OS's video-memory budget for this process (Windows WDDM), when it reports one.
    std::optional<std::uint64_t> budget_bytes;
};

// Why the KV reservation beside the weights does not fit (the Qwen3.5 family's sizing): the reservation the start needs
// (the minimum one for an automatic capacity, the requested one for an explicit capacity), the automatic headroom it
// keeps free, and the device memory left after the weights.
struct EnginePlanShortfall {
    std::uint64_t required_bytes  = 0;
    std::uint64_t headroom_bytes  = 0;
    std::uint64_t available_bytes = 0;
};

// Engine::plan's device memory. Empty optionals are quantities the architecture does not have.
struct EnginePlanVram {
    // The dense weights' device arena (with offloaded experts: everything but the routed experts).
    std::uint64_t weights_bytes = 0;
    // The KV cache's payload and token capacity as the start would size them (0 when nothing fits).
    std::uint64_t kv_bytes  = 0;
    std::uint32_t kv_tokens = 0;
    // A KV cache a start sizes once its CUDA graphs are captured (Qwen4 resident experts, --kv-capacity auto): kv_tokens
    // and kv_bytes are its floor, which the fit counts, and this the most tokens it can reach (the graph reserve's
    // unspent part backing pages). Empty elsewhere: kv_tokens is the start's.
    std::optional<std::uint32_t> kv_tokens_max;
    // An elastic KV pool (Qwen4 with offloaded experts, no --kv-top-up): kv_bytes is the pool at --max-context, the
    // ceiling it can grow to by borrowing from the expert cache, while the start maps only this (the base pages, what
    // planned_bytes counts). Empty elsewhere: kv_bytes is what the start maps.
    std::optional<std::uint64_t> kv_mapped_bytes;
    // The least device memory the Program needs beside the weights at these options (its persistent
    // buffers, the smallest KV a start accepts, its workspace and CUDA Graph allowance).
    std::uint64_t minimum_reservation_bytes = 0;
    // Qwen3.5 family: each further KV page group's bytes and tokens (the capacity curve's slope).
    std::optional<std::uint64_t> bytes_per_page_group;
    std::optional<std::uint32_t> page_group_tokens;
    std::optional<std::uint64_t> workspace_bytes;
    std::optional<std::uint64_t> graph_allowance_bytes;
    // Offloaded experts: the VRAM expert cache's frames and bytes.
    std::optional<std::uint64_t> expert_cache_bytes;
    std::optional<std::uint32_t> expert_frames;
    // Beside the weights' arena: the DFlash2 drafter's proposal-head screen (Qwen3.5 family), and the adapters, a
    // LoRA adapter's factors (--lora, Qwen3.5 dense) and an ablation sidecar's direction (--ablate, every model); their
    // per-call workspace is in workspace_bytes. Empty when the start has none.
    std::optional<std::uint64_t> draft_screen_bytes;
    // --spec dspine's head-write table (the drafter's rank x the vocabulary in BF16), read every round (DR-581).
    std::optional<std::uint64_t> dspine_head_write_bytes;
    std::optional<std::uint64_t> adapter_bytes;
    // Left free for the display and other programs (--vram-headroom-mib or the automatic headroom).
    std::uint64_t headroom_bytes = 0;
    // Everything planned on the device (weights, the draft screen, the adapter, the Program's reservation, expert
    // frames), and what the free memory leaves beside it and the headroom (0 when it does not fit).
    std::uint64_t planned_bytes = 0;
    std::uint64_t left_bytes    = 0;
    // Set when the plan does not fit because the KV reservation does not (resolve_kv_capacity's refusal).
    std::optional<EnginePlanShortfall> shortfall;
};

enum class EnginePlanExpertTier : std::uint8_t {
    // No routed expert is read from the artifact: every one is in RAM, or with the exclusive RAM
    // layout in RAM or in the VRAM expert cache.
    Full,
    Ssd, // RAM holds part of the experts; the rest is read from the artifact on use
};

// Engine::plan's Host memory.
struct EnginePlanRam {
    std::uint64_t total_bytes     = 0;
    std::uint64_t available_bytes = 0;
    // The reserve left free for the system (--ram-free-mib).
    std::uint64_t ram_free_bytes = 0;
    // Offloaded experts: the RAM the routed experts take.
    std::optional<std::uint64_t> experts_bytes;
    // The weights the load pins in RAM (offloaded experts, the token embedding, an offloaded vision
    // tower and the pinned mirror of the device weights its window evicts); empty when it pins none.
    std::optional<std::uint64_t> pinned_bytes;
    // The prefix cache's Host tier; empty without the prefix cache.
    std::optional<std::uint64_t> host_context_bytes;
    // Qwen3.8-Flash-Next's n-gram table: its bytes in RAM (the whole table, or the row cache of a table
    // read from its volume) and where it is read from.
    std::optional<std::uint64_t> ngram_bytes;
    std::optional<NgramResidency> ngram_residency; // Ram or Volume once resolved
    std::optional<EnginePlanExpertTier> tier;
    // Offloaded experts: the RAM layout the start takes (--expert-ram-layout, or the model's default).
    std::optional<ExpertRamLayout> expert_ram_layout;
    // Everything planned in RAM, and what available memory leaves beside it and the reserve.
    std::uint64_t planned_bytes = 0;
    std::uint64_t left_bytes    = 0;
};

// Counts only the BF16 elements actually converted, excluding unchanged
// prefixes and alignment gaps. Encoded bytes include scales. The Q8
// head is separate from the Q8 projections. Plans have no elapsed time.
struct WeightConversionSummary {
    std::string weight_set;
    std::uint64_t matrices = 0;
    std::uint64_t mxfp8_parameters = 0;
    std::uint64_t q8_projection_parameters = 0;
    std::uint64_t q8_head_parameters = 0;
    std::uint64_t bf16_bytes = 0;
    std::uint64_t encoded_bytes = 0;
    std::optional<double> seconds;
};

// Memory other processes hold that a plan counts as free: a server that will have stopped before the planned one starts
// (the launcher's loaded model). At most what is in use; other programs' memory still counts as used.
struct EnginePlanRelease {
    std::uint64_t vram_bytes = 0; // on EngineOptions::device
    std::uint64_t ram_bytes  = 0;
};

// Engine::plan: the Engine's startup sizing of a set of options on this machine, made as a start
// makes it (the same option checks, RAM ledger, VRAM checks and capacity curves) but without reading
// the weights into device or pinned memory or allocating the Program, its KV cache, workspace,
// expert frames or CUDA Graphs. What a start measures only once those exist (the free memory after
// the weights, the CUDA Graphs' actual cost, the expert frames of a Qwen3.5 model with offloaded
// experts) is estimated from the plan.
struct EnginePlan {
    // Whether a start would pass its memory checks now; `error` holds the refusing check's own
    // message otherwise.
    bool fits = true;
    std::string error;
    std::string architecture;
    EnginePlanGpu gpu;
    EnginePlanVram vram;
    EnginePlanRam ram;
    std::optional<WeightConversionSummary> weights_converted_at_load; // Mistral 5, including zero for exact; Qwen4-35B-A3B with --weights dense8
    // The largest --max-context whose smallest reservation (and for Qwen3.8-Flash-Next, one expert
    // frame) fits beside the weights with the other options as given; empty when not computed.
    std::optional<std::uint32_t> max_context;
};

} // namespace infernix
