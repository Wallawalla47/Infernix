#pragma once

// The Engine's counters, its request monitor and the summary of its load. A part of infernix/types.h.

#include "infernix/types/basic.h"
#include "infernix/types/generation.h"
#include "infernix/types/memory.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace infernix {

// A count and total of durations, and the longest since Engine::reset_execution_maxima().
struct DurationCounter {
    std::uint64_t count    = 0;
    std::uint64_t total_ns = 0;
    std::uint64_t max_ns   = 0;

    void add(std::uint64_t ns) noexcept {
        ++count;
        total_ns += ns;
        if (ns > max_ns) { max_ns = ns; }
    }
};

// The Engine worker's execution units by kind, each from its call to its return (Host work and
// Device waits together): the maximum shows stalls the totals hide, and decode_by_batch[b - 1]
// (decode rounds of b rows) the cost of the batch size.
struct RuntimeExecutionLatency {
    DurationCounter prefill; // one prefill step of a request
    DurationCounter replay;  // one Replay step
    DurationCounter control; // one control batch
    DurationCounter decode;  // one decode round
    std::array<DurationCounter, kMaximumConcurrency> decode_by_batch;
};

// Worker-owned monotonic nanosecond counters. Top-level Host phases are mutually exclusive;
// device_wait_ns is blocked wall time and is intentionally excluded from their sum. Detail values
// are subsets of a top-level phase and must not be added to Host-active time again.
struct RuntimeHostWorkStats {
    // A stretch of one phase this long, while a request holds a lane, is a pause its client sees. The totals below hide it.
    static constexpr std::uint64_t kLongPhaseNs = 20'000'000;

    std::uint64_t engine_boundary_ns       = 0;
    std::uint64_t program_submit_ns        = 0;
    std::uint64_t program_post_ns          = 0;
    std::uint64_t engine_commit_output_ns  = 0;
    std::uint64_t engine_maintenance_ns    = 0;
    std::uint64_t device_wait_ns           = 0;
    std::uint64_t constraint_draft_wait_ns = 0;

    std::uint64_t decode_host_ns         = 0;
    std::uint64_t decode_device_wait_ns  = 0;
    std::uint64_t prefill_host_ns        = 0;
    std::uint64_t prefill_device_wait_ns = 0;
    std::uint64_t control_host_ns        = 0;
    std::uint64_t control_device_wait_ns = 0;
    std::uint64_t prefill_units          = 0;
    std::uint64_t control_units          = 0;

    std::uint64_t stats_publication_ns          = 0;
    std::uint64_t stats_publication_invocations = 0;
    // Subsets of stats_publication_ns, not additional host phases.
    std::uint64_t stats_publication_wait_ns = 0;
    std::uint64_t stats_publication_copy_ns = 0;
    // Prefill units (of prefill_units) that ran in another lane's prompt call: a prefill group's companions
    // (engine-architecture "Prefill order"; Inkling 2).
    std::uint64_t prefill_shared_units = 0;
    // The stretches of kLongPhaseNs or more by phase; `long_program` is the Host time of one Program call (its launches and
    // what follows the device's work), not the device's.
    DurationCounter long_boundary;
    DurationCounter long_program;
    DurationCounter long_commit_output;
    DurationCounter long_maintenance;
};

// Monotonic execution counters, boundary-consistent current gauges, and explicitly named last
// decision observations. Consumers derive interval counters by subtracting two snapshots. A finished
// request's counters are in the snapshot before its result is returned.
struct RuntimeStats {
    RuntimeHostWorkStats host_work;
    RuntimeExecutionLatency execution;
    // Full prompt counted once when initial binding succeeds; includes reused tokens.
    std::uint64_t prompt_tokens = 0;
    // All committed output tokens, including the first token and Engine-injected control tokens.
    std::uint64_t generated_tokens = 0;
    // Native verification work, using the same acceptance semantics as SpeculativeStats.
    std::uint64_t speculative_rounds          = 0;
    std::uint64_t speculative_draft_tokens    = 0;
    std::uint64_t speculative_accepted_tokens = 0;
    std::uint64_t speculative_fallback_steps  = 0;
    // Initial prompt tokens evaluated by prefill. Reused prefix-cache tokens and replay
    // recomputation are excluded; replayed_tokens separately counts that additional model work.
    // --dynamic-ablation: a request the gate cut counts both passes (its stock pass, and its cut
    // pass's every position, those of the stock pass's reused prefix included).
    std::uint64_t computed_prefill_tokens = 0;
    // Tokens committed by decode rounds; the first token emitted by prefill is excluded.
    std::uint64_t committed_decode_tokens = 0;
    // --dynamic-ablation on: finished requests whose gate was read, and those of them it sent to the cut.
    std::uint64_t ablation_gate_probes = 0;
    std::uint64_t ablation_gate_cuts   = 0;
    // Decode batch executions and the sum of their batch sizes.
    std::uint64_t decode_rounds             = 0;
    std::uint64_t decode_row_rounds         = 0;
    std::uint32_t running_requests          = 0;
    std::uint32_t prefilling_requests       = 0;
    std::uint32_t decode_ready_requests     = 0;
    std::uint32_t waiting_requests          = 0;
    std::uint32_t paused_requests           = 0;
    std::uint32_t replaying_requests        = 0;
    std::uint32_t materializing_requests    = 0;
    std::uint32_t terminal_pending_requests = 0;
    // The Engine request holding the service turn (the request every unit waits on while it cannot
    // run; 0 when no request holds it), and how long the Engine has had requests and made no
    // progress: no unit, control row or context transaction completed (0 while it progresses or is
    // idle). A Warning names the scheduler state once that passes 30 s.
    std::uint64_t progress_owner_request_id = 0;
    double no_progress_seconds              = 0.0;
    // How long the unit now running (a prompt call, a round, a binding, a restore, a release) has run; 0 between units. Read
    // beside the worker, so it goes on counting when a unit never returns (a wait in the driver): no_progress_seconds then
    // follows it. `running_unit_unbounded`: the unit is a save or a change of the memory tiers, which may take minutes on a
    // slow drive; no_progress_seconds leaves it out.
    double running_unit_seconds = 0.0;
    bool running_unit_unbounded = false;
    // Stalls the Engine healed after two minutes by failing the running and paused requests (cumulative).
    std::uint64_t no_progress_recoveries = 0;
    // Units that ran out of device memory, recovered by failing the running and paused requests while the
    // Engine kept serving (cumulative).
    std::uint64_t device_memory_recoveries = 0;
    // Units that did not fit what the start sized for them (a workspace arena, ArenaExhausted; a table or their
    // reserved KV pages, PlanExceeded), recovered the same way (cumulative). Any is a defect to report.
    std::uint64_t workspace_overflow_recoveries = 0;
    std::uint64_t preemptions               = 0;
    std::uint64_t snapshot_restores         = 0;
    std::uint64_t replay_restores           = 0;
    std::uint64_t replayed_tokens           = 0;

    // Initial bindings from the root and from a prefix-cache snapshot.
    std::uint64_t root_selections               = 0;
    std::uint64_t prefix_selections             = 0;
    std::uint64_t reused_prompt_tokens          = 0;
    std::uint32_t last_selected_frontier_tokens = 0;

    // StateImage copies from a snapshot into a lane (state_forks; at initial binding too:
    // materialization_state_forks), Host snapshot restores and private partial-tail page copies.
    std::uint64_t state_forks                 = 0;
    std::uint64_t materialization_state_forks = 0;
    std::uint64_t state_restores              = 0;
    std::uint64_t partial_tail_cow_pages      = 0;

    std::uint32_t device_state_occupied_slots      = 0;
    std::uint32_t device_main_kv_occupied_pages    = 0;
    std::uint32_t device_backend_kv_occupied_pages = 0;

    // The VRAM expert cache of an offloaded-expert model (including Mistral 5 generation);
    // absent otherwise.
    std::optional<ExpertCacheTotals> expert_cache;

    // What the Program holds now, by category (MemoryUsage).
    MemoryUsage memory;

    // The prefix cache; zero when it is disabled. Block and snapshot gauges are absolute; the
    // rest are cumulative event counters.
    std::uint32_t hybrid_cached_blocks           = 0; // Device-resident tree blocks
    std::uint32_t hybrid_evictable_blocks        = 0;
    std::uint32_t hybrid_tree_blocks             = 0; // Device or Host
    std::uint32_t hybrid_snapshots               = 0;
    std::uint64_t hybrid_host_capacity_bytes     = 0;
    std::uint64_t hybrid_host_used_bytes         = 0;
    std::uint64_t hybrid_snapshot_hits           = 0;
    std::uint64_t hybrid_reused_tokens           = 0;
    std::uint64_t hybrid_blocks_inserted         = 0;
    std::uint64_t hybrid_blocks_reattached       = 0;
    std::uint64_t hybrid_blocks_duplicate        = 0;
    std::uint64_t hybrid_taps_created            = 0;
    std::uint64_t hybrid_taps_skipped            = 0;
    std::uint64_t hybrid_endpoints_created       = 0;
    // Publication refusals: taps skipped for want of a Device snapshot slot (of taps_skipped),
    // endpoints that passed their gates but were not published, snapshot images and blocks
    // refused Host slabs (they stay Device-only), Device snapshot slots taken from an owner, slot
    // requests refused, and the slots free now.
    std::uint64_t hybrid_taps_skipped_no_slot      = 0;
    std::uint64_t hybrid_taps_retried              = 0; // flexible taps taken a boundary later after a skip for room
    std::uint64_t hybrid_endpoints_skipped         = 0;
    std::uint64_t hybrid_host_image_write_refusals = 0;
    std::uint64_t hybrid_host_block_write_refusals = 0;
    std::uint64_t hybrid_device_slot_evictions     = 0;
    std::uint64_t hybrid_device_slot_refusals      = 0;
    std::uint32_t hybrid_free_device_snapshot_slots = 0;
    std::uint64_t hybrid_host_image_writes       = 0;
    std::uint64_t hybrid_host_block_writes       = 0;
    std::uint64_t hybrid_host_image_restores     = 0;
    std::uint64_t hybrid_host_block_restores     = 0;
    // Of those, blocks copied for a queued request (the FIFO head or the one behind it) before its admission.
    std::uint64_t hybrid_prefetched_blocks       = 0;
    std::uint64_t hybrid_host_write_bytes        = 0;
    std::uint64_t hybrid_host_restore_bytes      = 0;
    // The copy calls behind those bytes, a restore's each a batch of copies (Qwen3.5's Host tier; zero for other
    // caches).
    std::uint64_t hybrid_host_write_copies       = 0;
    std::uint64_t hybrid_host_restore_copies     = 0;
    std::uint64_t hybrid_evicted_blocks          = 0;
    std::uint64_t hybrid_host_snapshot_evictions = 0;
    std::uint64_t hybrid_host_dead_reclaims      = 0;
    std::uint64_t hybrid_unbacked_node_losses    = 0;
    // Queue holds (HybridPrefixCacheOptions::queue_holds): the snapshots held for queued
    // requests now, held entries whose Device copy was evicted, held snapshots lost, and Host
    // writes refused because only held snapshots were left to evict.
    std::uint32_t hybrid_held_snapshots          = 0;
    std::uint64_t hybrid_held_device_evictions   = 0;
    std::uint64_t hybrid_held_snapshot_losses    = 0;
    std::uint64_t hybrid_held_host_refusals      = 0;
    // Host releases whose move copies could not be posted (each waits before it is planned again).
    std::uint64_t hybrid_host_move_refusals      = 0;
    // Holds placed after a reply ending in a tool call (HybridPrefixCacheOptions::tool_call_hold).
    std::uint64_t hybrid_tool_call_holds         = 0;
    // The SSD tier (ContextCacheOptions::ssd_capacity_bytes; zero without one): its size and bytes
    // in use, the snapshots only it holds, bytes written and read, images and blocks written, Host
    // copies given up because it holds them, promotions (reads into the Host tier), SSD-only
    // snapshots lost, and failed transfers. Gauges are absolute, the rest cumulative.
    std::uint64_t hybrid_ssd_capacity_bytes       = 0;
    std::uint64_t hybrid_ssd_used_bytes           = 0;
    std::uint32_t hybrid_ssd_only_snapshots       = 0;
    std::uint64_t hybrid_ssd_write_bytes          = 0;
    std::uint64_t hybrid_ssd_read_bytes           = 0;
    std::uint64_t hybrid_ssd_image_writes         = 0;
    std::uint64_t hybrid_ssd_block_writes         = 0;
    std::uint64_t hybrid_ssd_host_image_demotions = 0;
    std::uint64_t hybrid_ssd_host_block_demotions = 0;
    std::uint64_t hybrid_ssd_promotions           = 0;
    // Times a promotion found no Host room while write-backs were in flight and waited for them to land.
    std::uint64_t hybrid_ssd_promotion_room_waits = 0;
    std::uint64_t hybrid_ssd_snapshot_evictions   = 0;
    std::uint64_t hybrid_ssd_failures             = 0;
    double hybrid_ssd_read_bytes_per_second       = 0.0; // the last promotion of 16 MB or more
    // The write budget (ContextCacheOptions::ssd_write_bytes_per_hour; 0: none): bytes it still allows
    // now, the snapshots it passed over (once each, cumulative), and the write policy's own time.
    std::uint64_t hybrid_ssd_budget_bytes_per_hour  = 0;
    std::uint64_t hybrid_ssd_budget_available_bytes = 0;
    std::uint64_t hybrid_ssd_declined_snapshots     = 0;
    // Images written to the SSD as lossless codec streams, and the SSD bytes that saved (cumulative).
    std::uint64_t hybrid_ssd_packed_images      = 0;
    std::uint64_t hybrid_ssd_packed_saved_bytes = 0;
    std::uint64_t hybrid_ssd_policy_nanoseconds = 0;
    // SSD image fates by snapshot kind (tap, endpoint, output boundary, boundary), cumulative: images
    // written and the bytes of their image and path, image reads, written images read at least once,
    // written images superseded or dropped from the SSD before any read, and retained snapshots the
    // Host tier evicted without an SSD copy.
    struct HybridSsdKindStats {
        std::uint64_t writes            = 0;
        std::uint64_t written_bytes     = 0;
        std::uint64_t reads             = 0;
        std::uint64_t first_reads       = 0;
        std::uint64_t superseded_unread = 0;
        std::uint64_t dropped_unread    = 0;
        std::uint64_t host_losses       = 0;
    };
    std::array<HybridSsdKindStats, 4> hybrid_ssd_by_kind{};
    // Idle-time prefill of finished turns (HybridPrefixCacheOptions::next_turn_prefill_quiet): passes
    // started, run to their end, yielded to a request at a unit boundary, skipped because the cache
    // already held all but a few of their tokens, and turns dropped before a pass started (a
    // request or a newer turn came first, or preparation failed); and the prompt tokens the passes
    // computed (also in computed_prefill_tokens).
    std::uint64_t next_turn_prefills_started          = 0;
    std::uint64_t next_turn_prefills_completed        = 0;
    std::uint64_t next_turn_prefills_yielded          = 0;
    std::uint64_t next_turn_prefills_skipped          = 0;
    std::uint64_t next_turn_prefills_dropped          = 0;
    std::uint64_t next_turn_prefill_tokens            = 0;
};

// Where a request the Engine holds stands (Engine::request_monitor).
enum class RequestMonitorPhase : std::uint8_t {
    Queued,    // waiting for admission
    Binding,   // its binding restores cached state into a lane
    Prefill,   // computing its prompt
    Replay,    // a resume recomputing its history toward the paused frontier
    Pausing,   // releasing its lane under resource pressure
    Paused,    // holds no lane; resumed in its service turn
    Decode,    // generating
    Control,   // committing forced control tokens
    Finishing, // the model finished; its output is being delivered
};

// One request the Engine holds, as its last runtime-stats publication saw it.
struct RequestMonitorEntry {
    std::uint64_t engine_request_id = 0;
    RequestMonitorPhase phase          = RequestMonitorPhase::Queued;
    std::optional<std::uint32_t> lane;
    // The Engine's own idle-time prefill of a finished turn (no client).
    bool background = false;
    // A decision (ExecutionOptions::decision).
    bool decision = false;
    // It owns the current service turn (resource pressure), and a resumed request still protects
    // its recovery capacity.
    bool progress_owner   = false;
    bool recovery_pending = false;
    // Replay: the request's latest resume recomputes history (else it restored its state or was never paused).
    GenerationRecoveryRoute recovery_route = GenerationRecoveryRoute::None;
    std::uint32_t prompt_tokens            = 0;
    // Admitted requests: the prompt prefix its binding reused, and the prompt tokens computed since.
    std::uint32_t reused_prompt_tokens   = 0;
    std::uint32_t computed_prompt_tokens = 0;
    std::uint64_t output_tokens          = 0;
    std::uint64_t preemptions            = 0;
    std::uint64_t snapshot_restores      = 0;
    std::uint64_t replay_restores        = 0;
    std::uint64_t replayed_tokens        = 0;
    double age_seconds                   = 0.0; // since submission
    double paused_seconds                = 0.0; // in total, the current pause included
    // Since its last committed progress (prompt prefilled, history replayed, output committed);
    // none before any.
    std::optional<double> since_progress_seconds;
    // From its first admission to its first output token (to now while it has none); none before admission.
    // Its pauses and the other lanes' units in between included: the request's own prefill rate is
    // computed_prompt_tokens over it.
    std::optional<double> prefill_seconds;
    // From its first output token to its latest; none before a second, or for a request that observes no wall
    // timings (GenerationObservationOptions::phase_timings or live_timings; every server request does). Its
    // decode rate is (output_tokens - 1) over it, pauses included.
    std::optional<double> decode_seconds;
};

// The requests the Engine holds: residents in lane order, the one binding, the paused ones, then
// the queue in FIFO order (at most `kListedQueued`; `queued_not_listed` counts the rest).
struct RequestMonitor {
    static constexpr std::size_t kListedQueued = 32;
    std::vector<RequestMonitorEntry> requests;
    std::uint64_t progress_owner_request_id = 0; // 0: no service turn
    double no_progress_seconds              = 0.0;
    std::uint32_t queued_not_listed         = 0;
};

enum class ContextCostPresetSource : std::uint8_t {
    GenericDefault,
    CompiledDefault,
    External,
};

[[nodiscard]] inline constexpr const char*
context_cost_preset_source_name(ContextCostPresetSource source) noexcept {
    switch (source) {
    case ContextCostPresetSource::GenericDefault:
        return "generic-default";
    case ContextCostPresetSource::CompiledDefault:
        return "compiled-default";
    case ContextCostPresetSource::External:
        return "external";
    }
    return "unknown";
}

struct ContextCostSummary {
    ContextCostPresetSource transfer_source = ContextCostPresetSource::GenericDefault;
    ContextCostPresetSource prefill_source  = ContextCostPresetSource::GenericDefault;
    std::string hardware_class;
    std::string prefill_signature;
    std::filesystem::path preset_path;
};

// Static facts about the loaded model, independent of the current request context and memory
// layout. The Model supplies the architecture dimension facts (vocab_size, embedding_size,
// native_context) and its registered identity; the Engine adds the artifact-measured facts
// (parameters, weight_bytes). Serving renders these into the OpenAI /v1/models model object and
// its llama.cpp-compatible `meta` field. The effective per-request context ceiling is a property
// of the running instance, not of the model, and is reported separately (meta n_ctx).
struct ModelMetadata {
    std::string model_id;    // Registered model identity (serving public alias default).
    std::string weights_id;  // Dominant loaded weights format name (meta ftype).
    std::uint64_t vocab_size     = 0; // Tokenizer token domain (meta n_vocab).
    std::uint64_t embedding_size = 0; // Model embedding width (meta n_embd).
    std::uint64_t native_context = 0; // Model native/training context (meta n_ctx_train).
    std::uint64_t parameters     = 0; // Total logical weight elements (meta n_params).
    std::uint64_t weight_bytes   = 0; // Encoded weight payload bytes (meta size).
};

struct LoadSummary {
    // Whether a drafter ranks its candidates through a 2-bit head screen (EngineOptions::head_screens): the
    // Qwen3.8-27B or Muse Glimmer 1.5 drafter's screened full head, or Qwen4's or Mistral 5's screened proposal head.
    // head_screens asks for one; this
    // says one was bound (the artifact's head and drafter take it).
    bool draft_head_screen = false;
    // The device bytes of the output head's 5-bit copy, by which a round finds the few rows that its draws can read and computes those with the
    // head itself: the same tokens as from the whole head (ops/certified_head.h). Of a head stored by bits, which needs no copy, what that form
    // takes beyond its rows. 0: every round computes the whole head.
    std::uint64_t certified_head_bytes = 0;
    std::string architecture;
    std::string model_name;
    // EngineOptions::lora_path: the adapter applied, as "<directory>: <modules, rank, scale, factor type, base>";
    // empty without one.
    std::string lora_adapter;
    // EngineOptions::dynamic_lora_path: the adapter of the requests the gate selects, likewise (beside lora_adapter: the two joined, as such a request runs them).
    std::string dynamic_lora_adapter;
    // EngineOptions::loop_adapter_path: the loop adapter applied, as "<directory>: <passes, layers, ranks>"; empty
    // without one.
    std::string loop_adapter;
    // EngineOptions::ablate_sidecar_path: the sidecar applied, as "<sidecar file>: <format, direction, lanes cut,
    // provenance>" (the startup log's line); empty without one.
    std::string ablate_sidecar;
    // EngineOptions::dynamic_ablation: the sidecar's cut applies only to the requests its gate sends to it.
    bool dynamic_ablation = false;
    std::string cuda_sync_mode;
    std::vector<std::string> weight_formats;
    std::optional<WeightConversionSummary> weights_converted_at_load;
    std::string prefill_signature;
    // A start on an EngineHost that took the model an earlier Engine on the host kept (Inkling 2, the Qwen3.5 family's
    // resident models, Qwen4 and Nano). There is no read or upload for the weights on the shelf.
    // The new Program's own expert tier can still read records and report those bytes.
    bool weights_reused                = false;
    double load_seconds                = 0.0;
    double upload_seconds              = 0.0;
    std::uint64_t artifact_bytes_read  = 0;
    std::uint64_t host_to_device_bytes = 0;
    std::uint64_t peak_staging_bytes   = 0;
    std::size_t device_object_count    = 0;
    std::size_t host_object_count      = 0;
    ContextCostSummary context_cost;
    // The configuration fast paths are qualified by (for example "24 heads, 4-bit activations,
    // int8 KV"), the fast paths this Engine runs (fast_path_name; empty when none is qualified or
    // they are disabled), and whether EngineOptions::fast_paths was off.
    std::string fast_path_configuration;
    std::vector<std::string> fast_paths;
    bool fast_paths_disabled = false;
    // Every fast path whose kernels run in this configuration with these options, qualified or not:
    // the ones EngineOptions::fast_path_candidates may name (the quality tools measure each alone).
    std::vector<std::string> fast_paths_applicable;
    // The temporary A/B switches (INFERNIX_TMP_*) this process read, as "NAME=value | ...".
    std::string temporary_switches;
    // Whether a request's output depends only on the request, the artifact, the options and the
    // build: no request-coupling fast path (FastPath::BatchedDecode and after) runs, and no
    // Qwen3.5 DFlash or DFlash2 drafter (whose batched draft calls are not yet column-invariant).
    bool request_invariant          = false;
    // Text projections whose format and shape register no dedicated column-invariant route, so the
    // request-invariant decode and verification run each once per column (much slower, same output
    // guarantee), as "role format [rows,cols] xN" (Qwen3.5 family; empty when every one has one).
    // A nonempty list marks an unsupported artifact; startup logs it as a warning.
    std::vector<std::string> column_by_column_projections;
    // Effective prefill chunk (tokens), and the width a prefill step takes while no request waits
    // to decode when idle-wide-prefill runs: the widest that fit the memory plan, or the chunk when
    // none wider fit. Zero when idle-wide-prefill is not selected (Qwen3.5 family only).
    std::uint32_t prefill_chunk      = 0;
    std::uint32_t idle_prefill_width = 0;
    // Qwen3.8-Flash-Next's SSD expert tier at startup: the expert records its fill read from the artifact, and those
    // it kept from the last Engine of the same EngineHost (no read). Both 0 without the tier.
    std::uint64_t expert_ram_records_read = 0;
    std::uint64_t expert_ram_records_kept = 0;

    // Hybrid prefix cache restored from its persistent file at startup.
    struct PrefixCacheRestore {
        bool attempted = false;
        bool restored  = false;
        // Why nothing was restored (no file yet, incompatible file, I/O error).
        std::string message;
        std::uint64_t blocks    = 0;
        std::uint64_t snapshots = 0;
        std::uint64_t bytes     = 0;
        double seconds          = 0.0;
        // What the file holds and the Host tier bytes all of it takes, against this Engine's
        // tier. When the tier is smaller, only the snapshots it values most were restored.
        std::uint64_t saved_blocks        = 0;
        std::uint64_t saved_snapshots     = 0;
        std::uint64_t required_host_bytes = 0;
        std::uint64_t host_bytes          = 0;
        // With an SSD tier: the restored entries whose copy came back on it (the previous run's SSD
        // file, kept beside the prefix cache file), and why the file's SSD copies were not used.
        std::uint64_t ssd_blocks    = 0;
        std::uint64_t ssd_snapshots = 0;
        std::string ssd_message;
    } prefix_cache;
};

} // namespace infernix
