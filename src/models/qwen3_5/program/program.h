#pragma once
#include "infernix/types.h"
#include "runtime/contract/execution.h"
#include "runtime/contract/resources.h"
#include "models/qwen3_5/frontend/prepared_prompt.h"
#include "runtime/prefix_cache/cost.h"
#include "runtime/prefix_cache/persist_result.h"
#include "runtime/prefix_cache/ssd_stats.h"
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace infernix {
struct DeviceContext;
}

namespace infernix::models::qwen3_5 {
namespace execution {
class Parameters;
}

// --prefill-chunk's grid: a chunk is a nonzero multiple of it.
inline constexpr std::uint32_t kPrefillChunkAlignment = 128;

namespace detail {
struct ProgramOffloadOptions;
struct SequencePlanImpl;
struct SequencePlannerImpl;
struct RequestBasePlanImpl;
struct ResumeStateImpl;
class ProgramImpl;
struct ContractAccess;
struct HybridQuoteImpl;
} // namespace detail
class Model;
class SequencePlanner;
class Program;

struct GraphExecutionProfile {
    std::uint32_t min            = 0;
    std::uint32_t max            = 0;
    std::uint32_t topology_class = 0;
};
enum class TextPhase { Prefill, Verify };

class SequencePlan {
public:
    SequencePlan(SequencePlan&&) noexcept;
    SequencePlan& operator=(SequencePlan&&) noexcept;
    ~SequencePlan();

    SequencePlan(const SequencePlan&)            = delete;
    SequencePlan& operator=(const SequencePlan&) = delete;

    [[nodiscard]] std::uint32_t capacity() const noexcept;
    [[nodiscard]] std::uint32_t kv_capacity() const noexcept;
    [[nodiscard]] std::uint32_t max_concurrency() const noexcept;
    [[nodiscard]] std::size_t device_reservation_bytes() const noexcept;
    [[nodiscard]] std::size_t workspace_capacity_bytes() const noexcept;
    // The KV pages' payload (text KV and the drafter's paged KV) and the CUDA Graph allowance, both
    // inside device_reservation_bytes.
    [[nodiscard]] std::size_t kv_payload_bytes() const noexcept;
    [[nodiscard]] std::size_t graph_allowance_bytes() const noexcept;
    // The widest speculative round's drafts (0 without speculation).
    [[nodiscard]] std::uint32_t draft_window() const noexcept;
    [[nodiscard]] std::size_t host_capacity_bytes() const noexcept;
    // Whether automatic tree widths are active: requested and verifiable by the target.
    [[nodiscard]] bool draft_tree_auto() const noexcept;
    // The effective prefill chunk, and the width a prefill step takes while no other lane waits
    // to decode (idle-wide-prefill; the chunk when that fast path is off).
    [[nodiscard]] std::uint32_t prefill_chunk() const noexcept;
    [[nodiscard]] std::uint32_t idle_prefill_width() const noexcept;
    // With offloaded experts: the workspace the expert cache lends the widest prefill pass (text or MTP,
    // ProgramOffload's wide pass); 0 when no pass borrows.
    [[nodiscard]] std::size_t offload_wide_pass_bytes() const noexcept;

private:
    explicit SequencePlan(std::unique_ptr<detail::SequencePlanImpl> impl) noexcept;
    std::unique_ptr<detail::SequencePlanImpl> impl_;

    friend class SequencePlanner;

    friend std::unique_ptr<Program> create_program(const execution::Parameters&, SequencePlan&&,
                                                   DeviceContext&, const StartupObserver&,
                                                   const detail::ProgramOffloadOptions*);
};

class SequencePlanner {
public:
    SequencePlanner(SequencePlanner&&) noexcept;
    SequencePlanner& operator=(SequencePlanner&&) noexcept;
    ~SequencePlanner();

    SequencePlanner(const SequencePlanner&)            = delete;
    SequencePlanner& operator=(const SequencePlanner&) = delete;

    [[nodiscard]] const runtime::SequenceCapacityCurve& capacity_curve() const noexcept;
    [[nodiscard]] SequencePlan finalize(std::uint32_t main_page_groups) &&;

private:
    explicit SequencePlanner(std::unique_ptr<detail::SequencePlannerImpl> impl) noexcept;
    std::unique_ptr<detail::SequencePlannerImpl> impl_;

    friend SequencePlanner make_sequence_planner(const execution::Parameters&, DeviceContext&,
                                                 const EngineOptions&, const detail::ProgramOffloadOptions*);
    friend SequencePlanner make_sequence_planner(const execution::Parameters&, DeviceContext&,
                                                 const EngineOptions&, std::uint32_t,
                                                 const detail::ProgramOffloadOptions*);
};

class RequestBasePlan {
public:
    RequestBasePlan(RequestBasePlan&&) noexcept;
    RequestBasePlan& operator=(RequestBasePlan&&) noexcept;
    ~RequestBasePlan();

    RequestBasePlan(const RequestBasePlan&)            = delete;
    RequestBasePlan& operator=(const RequestBasePlan&) = delete;

    [[nodiscard]] const runtime::RequestPlanSummary& summary() const noexcept;

private:
    explicit RequestBasePlan(std::shared_ptr<detail::RequestBasePlanImpl> impl) noexcept;
    std::shared_ptr<detail::RequestBasePlanImpl> impl_;

    friend class detail::ProgramImpl;
};

class SequenceHandle {
public:
    SequenceHandle() noexcept                                       = default;
    SequenceHandle(const SequenceHandle&) noexcept                  = default;
    SequenceHandle& operator=(const SequenceHandle&) noexcept       = default;
    friend bool operator==(SequenceHandle, SequenceHandle) noexcept = default;

private:
    const void* owner_ = nullptr;
    runtime::LaneId lane_{};
    std::uint64_t epoch_ = 0;

    friend struct detail::ContractAccess;
};

// One admission source (docs/maintainer/hybrid-prefix-cache-spec.md §6): a quote of the
// block-tree path and snapshot to resume from, or of a root start.
struct SourceCandidate {
    std::uint32_t reused_tokens = 0;
    std::shared_ptr<const detail::HybridQuoteImpl> hybrid;
    PrefixReusePath reuse_path = PrefixReusePath::Root;
    // The prompt prefix held as cached full blocks, reusable or not (diagnostics).
    std::uint32_t cached_block_tokens = 0;
};

struct BindingReservation {
    bool reserved          = false;
    bool source_valid      = true;
    bool capacity_possible = true;
    runtime::ContextResourceUsage shortage;
    // False when evicting cached Device blocks cannot cover the shortage (the other residents hold
    // the pages): the Engine then reclaims nothing from the cache, which would evict the request's
    // own cached history for nothing, and pauses a resident for a resumed request or defers a fresh one.
    bool reclaim_cache = true;
    // The Engine's contract (runtime/contract/program.h): Qwen3.5's binding never refuses a request
    // on its own; a request no state admits fails through the Engine's capacity check.
    std::exception_ptr refusal;

    explicit operator bool() const noexcept { return reserved; }
};

struct HybridPrefixCacheStats {
    std::uint32_t nodes                      = 0;
    std::uint32_t snapshots                  = 0;
    std::uint32_t device_resident_blocks     = 0;
    std::uint32_t device_evictable_blocks    = 0;
    std::uint32_t host_slabs                 = 0; // Host-tier slabs in service now (a RAM release or growth moves it)
    std::uint32_t host_free_slabs            = 0;
    std::uint64_t host_slab_bytes            = 0;
    std::uint32_t free_device_snapshot_slots = 0;
    std::uint64_t admissions                 = 0;
    std::uint64_t snapshot_hits              = 0;
    std::uint64_t reused_tokens              = 0;
    std::uint64_t blocks_inserted            = 0;
    std::uint64_t blocks_reattached          = 0;
    std::uint64_t blocks_duplicate           = 0;
    std::uint64_t taps_created               = 0;
    std::uint64_t taps_skipped               = 0;
    std::uint64_t taps_skipped_no_slot       = 0;
    std::uint64_t taps_retried               = 0;
    std::uint64_t endpoints_created          = 0;
    std::uint64_t endpoints_skipped          = 0;
    std::uint64_t host_image_write_refusals  = 0;
    std::uint64_t host_block_write_refusals  = 0;
    std::uint64_t device_slot_evictions      = 0;
    std::uint64_t device_slot_refusals       = 0;
    std::uint64_t host_image_writes          = 0;
    std::uint64_t host_block_writes          = 0;
    std::uint64_t host_image_restores        = 0;
    std::uint64_t host_block_restores        = 0;
    std::uint64_t prefetched_blocks          = 0;
    std::uint64_t host_tail_restores         = 0;
    std::uint64_t host_write_bytes           = 0;
    std::uint64_t host_restore_bytes         = 0;
    std::uint64_t host_write_copies          = 0;
    std::uint64_t host_restore_copies        = 0;
    std::uint64_t evicted_blocks             = 0;
    std::uint64_t host_snapshot_evictions    = 0;
    std::uint64_t host_dead_reclaims         = 0;
    std::uint64_t unbacked_node_losses       = 0;
    std::uint32_t held_snapshots             = 0;
    std::uint64_t held_device_evictions      = 0;
    std::uint64_t held_snapshot_losses       = 0;
    std::uint64_t held_host_refusals         = 0;
    std::uint64_t host_move_refusals         = 0; // Host release moves cancelled: their copy could not be posted
    std::uint64_t tool_call_holds            = 0;
    runtime::prefix_cache::SsdTierStats ssd; // the SSD tier (hybrid-prefix-cache-spec §5.7)
};

class ResumeState {
public:
    ResumeState(ResumeState&&) noexcept;
    ResumeState& operator=(ResumeState&&) noexcept;
    ~ResumeState();
    ResumeState(const ResumeState&)            = delete;
    ResumeState& operator=(const ResumeState&) = delete;
    [[nodiscard]] std::uint32_t frontier() const noexcept;

private:
    explicit ResumeState(std::unique_ptr<detail::ResumeStateImpl>) noexcept;
    std::unique_ptr<detail::ResumeStateImpl> impl_;

    friend class detail::ProgramImpl;
};
enum class ExecutionUnitKind : std::uint8_t { Prefill, Replay, Decode, Control, Normalize };

struct ExecutionUnit {
    SequenceHandle sequence;
    ExecutionUnitKind kind = ExecutionUnitKind::Decode;
    // Decode: remaining output budget. Control: exact forced span. Other kinds: zero.
    std::uint32_t tokens = 0;
};

class PendingBatch {
public:
    PendingBatch() noexcept = default;
    ~PendingBatch()         = default;

    PendingBatch(PendingBatch&& other) noexcept
        : owner_(std::exchange(other.owner_, nullptr)),
          transaction_(std::exchange(other.transaction_, 0)), rows_(other.rows_),
          row_count_(std::exchange(other.row_count_, 0)), tokens_(other.tokens_),
          row_counts_(other.row_counts_), row_stride_(other.row_stride_), timing_(other.timing_),
          row_failures_(other.row_failures_) {
        other.tokens_     = {};
        other.row_counts_ = {};
        other.row_stride_ = 0;
        other.timing_     = {};
    }

    PendingBatch& operator=(PendingBatch&&)      = delete;
    PendingBatch(const PendingBatch&)            = delete;
    PendingBatch& operator=(const PendingBatch&) = delete;

    [[nodiscard]] std::size_t row_count() const noexcept { return row_count_; }

    [[nodiscard]] std::span<const TokenId> tokens() const noexcept { return tokens_; }

    [[nodiscard]] std::span<const std::int32_t> row_counts() const noexcept { return row_counts_; }

    [[nodiscard]] std::uint32_t row_stride() const noexcept { return row_stride_; }

    // Why the row cannot commit (None: it can).
    [[nodiscard]] runtime::PendingRowFailure row_failure(std::size_t row) const {
        return row_failures_.at(row);
    }

    [[nodiscard]] runtime::ExecutionTiming execution_timing() const noexcept { return timing_; }

private:
    const void* owner_         = nullptr;
    std::uint64_t transaction_ = 0;
    std::array<SequenceHandle, kMaximumConcurrency> rows_{};
    std::size_t row_count_ = 0;
    std::span<const TokenId> tokens_;
    std::span<const std::int32_t> row_counts_;
    std::uint32_t row_stride_ = 0;
    runtime::ExecutionTiming timing_;
    std::array<runtime::PendingRowFailure, kMaximumConcurrency> row_failures_{};

    friend struct detail::ContractAccess;
};

struct PrefillProgress {
    runtime::BeginSummary summary;
    std::uint32_t processed_prompt_tokens = 0;
    bool complete                         = false;
    // Qwen3.5 lends nothing to a prefill, so no capacity comes back between its calls (the Engine
    // re-runs admission when a Qwen4 prompt returns lent frames, GitHub #24).
    bool capacity_released = false;
    // This unit published a snapshot to the prefix cache (a tap; hybrid spec §12.2): a queued request coalesced
    // onto this lane's prefill may now resume from it, so the Engine re-runs admission.
    bool snapshot_published = false;
    // --dynamic-ablation: the gate cut the request during this unit's stock prompt pass (whose positions are not
    // reported). The Engine pauses the lane (no preemption) before any other unit of it; the resume binds by the cut's
    // keys and prefills the cut prompt from there. The restart takes back every prompt position the request computed
    // (rewound_prompt_tokens); the cut pass's positions below those the Engine had counted are recut_prompt_tokens
    // (the server's prefill work, not the request's computed prompt).
    bool ablation_restart               = false;
    std::uint32_t rewound_prompt_tokens = 0;
    std::uint32_t recut_prompt_tokens   = 0;
    runtime::ExecutionTiming timing;
    std::optional<PendingBatch> pending;
    std::optional<PromptReadout> readout;
};

// Several lanes' prefill passes in one prompt call (Program::advance_prefill_group): each lane's progress in the
// call's order, none with a pending batch of its own; the lanes that completed their prompt sample together,
// `pending`'s rows those lanes in the call's order (`completed`: their indices in it).
struct PrefillGroupProgress {
    std::vector<PrefillProgress> lanes;
    std::optional<PendingBatch> pending;
    std::vector<std::uint32_t> completed;
    runtime::ExecutionTiming timing;
};

struct CommitRowResult {
    runtime::CommitDisposition disposition = runtime::CommitDisposition::Active;
    GenerationTimings timings;
    SpeculativeStats speculative;

    // Fixed-size cumulative observation, including active rows without copying per-position data.
    struct SpeculativeCounters {
        std::uint64_t rounds          = 0;
        std::uint64_t drafted_tokens  = 0;
        std::uint64_t accepted_tokens = 0;
        std::uint64_t fallback_steps  = 0;
    } speculative_counters;
};

struct CommitResult {
    std::array<CommitRowResult, kMaximumConcurrency> rows{};
    std::size_t row_count = 0;
    runtime::ExecutionTiming timing;
};

struct DiscardResult {
    runtime::ConsumeStatus status = runtime::ConsumeStatus::InvariantMismatch;
    std::size_t row_count         = 0;
};

struct FinishResult {
    runtime::ConsumeStatus status = runtime::ConsumeStatus::InvariantMismatch;
    GenerationTimings timings;
    SpeculativeStats speculative;
    std::vector<ConstrainedDraw> constrained_draws;
    // An artifact with offloaded experts: the request's routed-expert lookups and VRAM hits.
    std::optional<ExpertCacheStats> expert_cache;
    // With the prefix cache: the prompt tokens past the reused prefix whose state this request's
    // snapshots made reusable (its deepest snapshot within the prompt).
    std::optional<std::uint32_t> cache_created_prompt_tokens;
    // --dynamic-ablation on: the request's gate decision (none for a request the gate does not read).
    std::optional<AblationGateDecision> ablation_gate;
    // A device failure while finishing (an out-of-memory synchronize, a failed publication): the lane was released
    // in place without an endpoint (status Consumed), or could not be (not Consumed). The Engine completes the request
    // when its lane was released, then raises this for the device's recovery.
    std::exception_ptr device_error;
};

struct AbortResult {
    runtime::ConsumeStatus status = runtime::ConsumeStatus::InvariantMismatch;
    GenerationTimings timings;
    SpeculativeStats speculative;
    // As FinishResult::ablation_gate: its decision once it had one.
    std::optional<AblationGateDecision> ablation_gate;
    // As FinishResult::device_error, for a release that hit a device failure.
    std::exception_ptr device_error;
};

struct ReplayProgress {
    std::uint32_t processed_tokens = 0;
    bool complete                  = false;
    runtime::ExecutionTiming timing;
};

enum class ContextOperationKind : std::uint8_t { Bind, Pause };

struct ContextProgress {
    ContextOperationKind kind = ContextOperationKind::Bind;
    bool advanced             = false;
    bool complete             = false;
    bool published            = false;
    std::optional<SequenceHandle> sequence;
    std::optional<ResumeState> paused;
    bool replaying = false;
    runtime::ContextOperationCounts operations;
    std::optional<GenerationTimings> request_timings;
    SpeculativeStats request_speculative;
};

struct PhysicalUsageSnapshot {
    runtime::ContextResourceUsage occupied;
    runtime::ContextResourceUsage capacity;
};

class Program {
public:
    ~Program() noexcept;
    Program(const Program&)            = delete;
    Program& operator=(const Program&) = delete;
    Program(Program&&)                 = delete;
    Program& operator=(Program&&)      = delete;
    [[nodiscard]] RequestBasePlan plan_request(PreparedPrompt&& prompt,
                                               const runtime::ResolvedExecutionOptions& options);
    [[nodiscard]] ScoreResult causal_score(PreparedPrompt&& prompt, std::uint32_t first_target,
                                           const ScoreOptions& options);
    // The window that causal_score takes next and the one waiting behind it (nullptr: none), whose shared beginning is kept
    // (with experts in VRAM).
    void expect_score(const PreparedPrompt& window, std::uint32_t first_target, const ScoreOptions& options,
                      const PreparedPrompt* next, std::uint32_t next_first, const ScoreOptions* next_options);
    // The chat template's message tokens (<|im_start|>, the user role, <|im_end|>, <tool_response> or -1), which
    // --dynamic-ablation's gate reads its user turns by and causal scoring finds the last user message's end by
    // (ScoreOptions::hidden_states_at_last_user_end). Set once, before the first request.
    void set_turn_tokens(TokenId open, TokenId user, TokenId end, TokenId tool);
    // The Engine's observer for the Program's run-time warnings (--dynamic-ablation's); without one they go to stderr.
    void set_diagnostics(DiagnosticObserver observer);
    // Reservations stay owned by their lane through commit. Failure leaves prior permits intact.
    // The cancellation of the fresh request whose start_binding follows (empty again after it): a media prompt's image
    // encode, which start_binding runs whole, stops between items once it is requested, and start_binding then returns
    // a refusal holding runtime::BindingCancelled (RX-1077).
    void observe_binding_cancellation(runtime::CancellationFlagView cancellation) noexcept;
    // Qwen3.5's reservation takes only the pages free now in either mode (it never evicts, grows or waits).
    [[nodiscard]] runtime::ResourceReservation reserve_units(std::span<const ExecutionUnit> units,
                                                             runtime::ReserveMode mode = runtime::ReserveMode::Reclaim);
    void release_units(std::span<const SequenceHandle> sequences) noexcept;
    [[nodiscard]] BindingReservation
    start_binding(const RequestBasePlan& base, runtime::LaneId lane, const SourceCandidate& source,
                  ResumeState* resume           = nullptr,
                  ExecutionUnitKind resume_kind = ExecutionUnitKind::Decode,
                  std::uint32_t resume_tokens   = 1);
    // Releases the lane and opens a Pause transaction that returns the request's ResumeState: its
    // ledger, frontier and request-level state. The resume binding restores the deepest cached
    // state up to the frontier and replays the rest.
    [[nodiscard]] bool start_pause(SequenceHandle sequence,
                                   runtime::ExecutionTiming* timing = nullptr);
    // The tokens a pause of `sequence` now would recompute on its resume: none where the pause
    // publishes the lane's state at its frontier, else the frontier past the lane's deepest
    // snapshot (a prefill whose DFlash2 ring is not whole there, YE-01). A prediction for choosing
    // a pressure victim; the pause's publication still decides.
    [[nodiscard]] std::uint32_t pause_replay_tokens(SequenceHandle sequence) const noexcept;
    [[nodiscard]] ContextProgress poll_context(runtime::CancellationFlagView cancellation);
    [[nodiscard]] bool has_context_transaction() const noexcept;
    [[nodiscard]] bool context_blocks(SequenceHandle sequence) const noexcept;
    // A resumed binding retains its complete recovery capacity until committed new progress.
    [[nodiscard]] bool recovery_pending(SequenceHandle sequence) const noexcept;
    [[nodiscard]] PrefillProgress advance_prefill(SequenceHandle sequence,
                                                  runtime::ExecutionTiming* failed_timing = nullptr,
                                                  runtime::TokenMaskProvider* masks = nullptr);
    // Whether the lane's next unit may complete its prompt (runtime/contract/program.h).
    [[nodiscard]] bool prefill_may_complete(SequenceHandle sequence) const;
    // No prompt keeps another lane's out (runtime/contract/program.h).
    [[nodiscard]] bool prefill_excludes(SequenceHandle) const noexcept { return false; }
    // KJ-02: whether `companion`'s next prefill pass may join `units`' in one prompt call. Only with the
    // prefill-groups fast path (its prompts couple: a lane's MLP runs over the group's columns, whose dense kernels go
    // by the call's width), two or more lanes, text prompts, no MTP and no offloaded experts; each lane's whole
    // remaining prompt in one pass (a pair window around its last exact tap, if any), the group within the prefill
    // chunk.
    [[nodiscard]] bool prefill_joins(std::span<const SequenceHandle> units, SequenceHandle companion) const;
    // Each sequence's pass in one prompt call, `sequences[0]` the primary and the rest admitted by prefill_joins: per
    // layer each lane's mixer on its own columns with its own state, one MLP over all of them
    // (execution::TextContext::prefill_group). A lane whose pair window found no room ends its pass at the tap and
    // stays prefilling; the others sample together. `masks` rows are `sequences` positions.
    [[nodiscard]] PrefillGroupProgress advance_prefill_group(std::span<const SequenceHandle> sequences,
                                                             runtime::ExecutionTiming* failed_timing = nullptr,
                                                             runtime::TokenMaskProvider* masks       = nullptr);
    [[nodiscard]] ReplayProgress advance_replay(SequenceHandle sequence,
                                                runtime::ExecutionTiming* failed_timing = nullptr);
    // The Engine runs a decode or control round over rows of one group only: a loop adapter's depth (0 without one).
    [[nodiscard]] std::uint32_t round_group(SequenceHandle sequence) const;
    [[nodiscard]] PendingBatch decode(std::span<const SequenceHandle> sequences,
                                      std::span<const runtime::RoundBudget> budgets,
                                      runtime::ExecutionTiming* failed_timing = nullptr,
                                      runtime::TokenMaskProvider* masks       = nullptr);
    // Forced control contributes to counts once. Replay does not call this operation.
    [[nodiscard]] runtime::ExecutionTiming
    append_forced_tokens(std::span<const SequenceHandle> sequences,
                         std::span<const TokenId> row_major_tokens, std::uint32_t row_stride,
                         std::span<const std::optional<std::uint32_t>> prefix_execution_splits,
                         runtime::ExecutionTiming* failed_timing = nullptr);
    [[nodiscard]] CommitResult
    commit(PendingBatch&& pending, std::span<const runtime::CommitDecision> decisions,
           runtime::CommitObservation observation  = runtime::CommitObservation::AllRows,
           runtime::ExecutionTiming* failed_timing = nullptr);
    [[nodiscard]] DiscardResult abort_pending(PendingBatch&& pending) noexcept;
    [[nodiscard]] FinishResult finish(SequenceHandle sequence) noexcept;
    [[nodiscard]] AbortResult abort(SequenceHandle sequence) noexcept;
    // After a runtime::RecoverableExecutionError, which the Engine raises between units (a resident
    // that cannot obtain its legal unit, resource-scheduling §3): every lane is released as abort()
    // releases it and the prefix cache is kept. False when a pending batch or the device makes that
    // unsafe; the Engine then fails everything.
    [[nodiscard]] bool recover_after_failure(runtime::RecoveryCause cause) noexcept;
    void fail_all_cleanup() noexcept;
    // fail_all_cleanup for the Engine's orderly stop. With a hybrid cache file attached, the Host
    // tier is saved once every lane has written its blocks through and before the cleanup drops
    // it; hybrid_shutdown_save() reports the result.
    void shutdown_cleanup() noexcept;
    // Offloaded experts (a no-op otherwise): between requests, the expert cache follows free VRAM
    // and the expert state is saved every ten minutes of rounds; the cache's monitor asks for this
    // through the waker, from its own thread, and the Engine calls maintain() under its execution lock.
    void maintain();
    // Between rounds while requests run, when a waker asked (runtime/contract/program.h): the RAM tiers' resize
    // advances or starts (--ram-resize auto); nothing else outside rounds runs here.
    void maintain_busy();
    void set_maintenance_waker(std::function<void()> waker);
    // RAM pressure (EngineOptions::ram_resize, runtime::expert_offload::RamMonitor): starts the monitor under which
    // maintain() and maintain_busy() shrink the prefix cache's Host tier and the offloaded experts' SSD tier while the
    // OS runs short (less than max(reserve_bytes / 2, 2 GiB) available) and grow them back once more than the reserve
    // plus a step stays free, reporting each resize to `diagnostic`. `trim_host_tier` (an automatic Host tier): the first
    // maintenance after the start gives back what keeps less than the reserve available. A no-op without a RAM tier.
    // Before the Engine sets its maintenance waker.
    void start_ram_resize(std::uint64_t reserve_bytes, bool trim_host_tier,
                          std::function<void(const std::string&, DiagnosticLevel)> diagnostic);
    // Offloaded experts: the logical CPUs the Engine's round thread runs on, a core the CPU expert team
    // leaves free (runtime::expert_offload::CpuPlacement::engine); 0 (unpinned) otherwise.
    [[nodiscard]] std::uint64_t engine_thread_cpus() const noexcept;
    [[nodiscard]] PhysicalUsageSnapshot physical_usage() const noexcept;

    // The prefix cache, when the context cache is enabled. Admission binds a lane through a
    // context transaction: hybrid_sources() quotes, start_binding() stages and poll_context()
    // activates.
    // The quoted sources for a request in preference order: the chosen cached path, if any, then
    // a root start. A paused request (`resume`) is matched over its whole ledger and takes its
    // deepest source, never past its paused frontier. Empty while a prefilling sibling is about to
    // publish the snapshot this request should resume from.
    [[nodiscard]] std::vector<SourceCandidate> hybrid_sources(const RequestBasePlan& base,
                                                              const ResumeState* resume);
    // Evicts unpinned cached Device blocks, and the Device copies of cached snapshot images, until
    // the shortage is covered or nothing evictable remains. Returns whether anything was freed.
    [[nodiscard]] bool hybrid_reclaim(runtime::ContextResourceUsage shortage);
    // Copies Host-only blocks a queued request resumes from into Device pages the pools can
    // spare as cache (hybrid-prefix-cache-spec §6.6), so its admission restores less. Returns the
    // blocks whose copy started; absent while a prefetch or an admission is still in flight. With
    // `spare_only` (a request that is not the next to bind) room is made only from free pages and
    // cached blocks no queue hold names.
    [[nodiscard]] std::optional<std::uint32_t> hybrid_prefetch(const RequestBasePlan& base,
                                                               bool spare_only = false);
    // Device pages a prefetch could fill now: free ones and host-backed cached ones.
    [[nodiscard]] std::uint32_t hybrid_prefetch_room() const noexcept;
    // Holds the snapshot each queued request would resume from now, in admission order
    // (hybrid-prefix-cache-spec §9.6); an empty queue releases every hold. `resumes` names each
    // paused request's state (null for a fresh one), whose source is held over its ledger.
    void hybrid_hold_queue(std::span<const RequestBasePlan* const> queue,
                           std::span<const ResumeState* const> resumes);
    // Tool-call hold: what the request finished last resumes its next turn from is held after
    // every queued request's source until `deadline`.
    void hybrid_hold_continuation(std::chrono::steady_clock::time_point deadline);
    // Whether hybrid_hold_queue must run again for a tool-call hold added, served or expired.
    [[nodiscard]] bool hybrid_holds_stale() const noexcept;
    // Changes when a queued request's choice of snapshot may have changed.
    [[nodiscard]] std::uint64_t hybrid_cache_epoch() const noexcept;
    // The SSD tier (hybrid-prefix-cache-spec §5.7): applies landed transfers and starts write-backs;
    // returns whether a promotion landed since the last call, so the queue is scanned again.
    bool hybrid_poll_storage();
    // Whether the last hybrid_sources call returned no source because the source it chose is being
    // read from the SSD tier (the request waits for that read, not for capacity).
    [[nodiscard]] bool hybrid_source_pending() const noexcept;
    // Whether the SSD tier would start a write-back now: the idle Engine runs maintain() for it.
    [[nodiscard]] bool hybrid_storage_due() const noexcept;
    [[nodiscard]] std::optional<std::chrono::steady_clock::time_point> hybrid_storage_retry_at() const noexcept;
    // The positions a request can resume from: every position with free-cache-resume, else the
    // prefill chunk grid (the reproducible route).
    [[nodiscard]] std::uint32_t hybrid_resume_grid() const noexcept;
    [[nodiscard]] HybridPrefixCacheStats hybrid_stats() const noexcept;
    // Installs the Engine's calibrated machine model for hybrid admission choice and eviction.
    void set_hybrid_cost(const runtime::prefix_cache::CacheCostModel& cost);
    // Longest predicted wait for a prefilling sibling's snapshot that admission may choose over
    // prefilling the shared prefix again. Zero disables coalescing.
    void set_hybrid_coalesce_wait_limit(double seconds);
    // Restores a saved Host tier before the first request and attaches the file, so
    // shutdown_cleanup saves the tier back to it. `fingerprint` names everything the saved bytes
    // depend on; `observer` receives the file read as StartupPhase::PrefixCacheLoad.
    [[nodiscard]] runtime::prefix_cache::PersistResult attach_hybrid_cache_file(const std::filesystem::path& path,
                                                                  std::string fingerprint,
                                                                  const StartupObserver& observer);
    [[nodiscard]] std::optional<runtime::prefix_cache::PersistResult> hybrid_shutdown_save() const;
    // Between units (no unit's Device work in flight): writes the Host tier to the attached file
    // when it has been written since the last save or load (Engine periodic save,
    // HybridPrefixCacheOptions::persistent_save_interval). Absent without a file or a change.
    [[nodiscard]] std::optional<runtime::prefix_cache::PersistResult> save_prefix_cache_now(const CancellationView& abandoned);
    [[nodiscard]] MemorySummary memory_summary() const noexcept;
    // With offloaded experts: the VRAM expert cache's counters since startup and its size now
    // (RuntimeStats::expert_cache); nothing otherwise.
    [[nodiscard]] std::optional<ExpertCacheTotals> expert_cache_totals() const noexcept;
    // What the device, host and SSD hold now, by use, and with offloaded experts the headroom their frames' sizing
    // kept free (RuntimeStats::memory; the prefix cache's Host and SSD tiers, and otherwise the headroom, are the
    // Engine's to fill). Engine thread, between units; with every stats publication, so O(1).
    [[nodiscard]] MemoryUsage memory_usage() const noexcept;
    void reset_memory_peaks() noexcept;
private:
    explicit Program(std::unique_ptr<detail::ProgramImpl> impl) noexcept;
    std::unique_ptr<detail::ProgramImpl> impl_;
    friend std::unique_ptr<Program> create_program(const execution::Parameters&, SequencePlan&&,
                                                   DeviceContext&, const StartupObserver&,
                                                   const detail::ProgramOffloadOptions*);
};

// `offload`: an artifact with offloaded experts plans the offload engine's staging and tables among the
// fixed device bytes (ProgramOffload::fixed_bytes), with the options create_program will take.
[[nodiscard]] SequencePlanner make_sequence_planner(const execution::Parameters&, DeviceContext&,
                                                    const EngineOptions&,
                                                    const detail::ProgramOffloadOptions* offload = nullptr);
// Plans prefill steps up to `idle_prefill_width` tokens while no other lane waits to decode: one
// of idle_prefill_widths(parameters, options).
[[nodiscard]] SequencePlanner make_sequence_planner(const execution::Parameters&, DeviceContext&,
                                                    const EngineOptions&,
                                                    std::uint32_t idle_prefill_width,
                                                    const detail::ProgramOffloadOptions* offload = nullptr);
// The idle-wide-prefill widths to try, widest first: startup plans the widest whose runtime
// reservation keeps the KV capacity (runtime/engine/model_instance.cpp). Empty unless the fast
// path is selected and some width is wider than the effective chunk.
[[nodiscard]] std::vector<std::uint32_t> idle_prefill_widths(const execution::Parameters&,
                                                             const EngineOptions&);
// `offload`: an artifact with offloaded experts needs the Engine instance's resolved offload options.
[[nodiscard]] std::unique_ptr<Program> create_program(const execution::Parameters&, SequencePlan&&,
                                                      DeviceContext&, const StartupObserver&,
                                                      const detail::ProgramOffloadOptions* offload = nullptr);
// --draft-tokens auto runs its policy (adaptive-mtp for MTP, adaptive-dflash for DFlash and DFlash2)
// where it is selected and acts. Elsewhere (it is not qualified for the artifact's configuration, or
// fast paths are disabled) this makes the options a fixed draft length, auto_fixed_draft_tokens()
// up to the ceiling, and returns it; otherwise it returns 0. Call it before planning. A requested
// --fast-path adaptive-mtp or adaptive-dflash that cannot act is refused.
[[nodiscard]] std::uint32_t resolve_auto_draft_length(const execution::Parameters&, EngineOptions&);
// --ngram-draft-tokens auto: sets the copy window and minimum match to the configuration's measured
// ones for its drafter (auto_ngram_settings), 0 where none was measured faster, and returns the
// window. Call it before the frontend is made (whether prompts build copy sources follows the window).
[[nodiscard]] std::uint32_t resolve_auto_ngram(const Model&, EngineOptions&);
// TEMPORARY (A/B of the MTP drafting package, rank 5 of the 2026-10-21 candidates): the values of the
// INFERNIX_TMP_QWEN35_MTP_* switches, read once from the environment, and what this configuration's
// schedule makes of them and of --spec-min-p, for the startup log.
[[nodiscard]] std::string mtp_draft_switch_report(const execution::Parameters&, const EngineOptions&);
} // namespace infernix::models::qwen3_5
