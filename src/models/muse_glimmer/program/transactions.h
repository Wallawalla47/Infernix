#pragma once

#include "core/paged_kv_cache.h"
#include "models/ablate/request_gate.h"
#include "models/muse_glimmer/frontend/frontend.h"
#include "models/muse_glimmer/program/draft_policy.h"
#include "runtime/contract/execution.h"
#include "runtime/contract/resources.h"
#include "runtime/contract/timing.h"
#include "runtime/prefix_cache/persist_result.h"
#include "runtime/prefix_cache/prefix_index.h"
#include "runtime/prefix_cache/ssd_stats.h"
#include "runtime/prefix_cache/tap_planner.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <exception>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace infernix::models::muse_glimmer {

class Program;

inline constexpr std::uint32_t kMaxLanes      = 8;
inline constexpr std::uint32_t kMaxDraftWidth = 16; // columns a lane of a round of a fixed number of drafts
inline constexpr std::uint32_t kMaxCopies     = 63; // copied tokens a row verifies
static_assert(kMaxLanes * kMaxDraftWidth <= kMaxVerifyColumns && kMaxCopies < kMaxLaneColumns && kMaxLanes == DraftPolicy::kLanes);

struct SequenceHandle {
    const Program* owner = nullptr;
    std::uint32_t lane   = 0;
    std::uint64_t epoch  = 0;
    friend bool operator==(SequenceHandle, SequenceHandle) = default;
};

struct RequestBasePlan {
    std::shared_ptr<const PreparedPromptData> prompt;
    runtime::ResolvedExecutionOptions options;
    runtime::RequestPlanSummary limits;
    ablate::RequestGate gate; // --dynamic-ablation; the prompt of a request it cuts has the cut's cache keys
    [[nodiscard]] const auto& summary() const noexcept { return limits; }
};

// A cached prefix a binding can start from: its snapshot and the snapshot's block path.
struct PrefixQuote {
    runtime::prefix_cache::SnapshotRef snapshot;
    std::vector<runtime::prefix_cache::NodeRef> path;
};

// What a lane shares with the prefix cache.
struct LanePrefix {
    std::shared_ptr<const PreparedPromptData> identity; // null: the request neither reuses nor publishes
    std::vector<runtime::prefix_cache::NodeRef> path;   // pinned blocks, root first
    std::optional<runtime::prefix_cache::SnapshotRef> resume;
    std::vector<runtime::prefix_cache::PlannedTap> taps;
    std::uint32_t base = 0, captured = 0; // the frontier the lane started from; its deepest snapshot
    // What the request published, withdrawn when its state turns out non-finite (hybrid-prefix-cache-spec §7.8).
    std::vector<runtime::prefix_cache::NodeRef> published;
    std::vector<std::uint64_t> captures;
    std::uint64_t saves = 0; // the cache file's saves at the binding
    bool withdraw       = false;
};

struct Lane {
    LanePrefix prefix;
    std::shared_ptr<const PreparedPromptData> source; // the request's prompt, with the cut's cache keys once it is cut
    ablate::RequestGate gate;
    bool restart = false; // the gate cut the prompt: the Engine pauses the lane, and its resume computes the prompt again
    DeviceKVPageReservation permit;
    std::vector<DeviceKVPageLease> pages; // by logical page; a page borrowed from the cache has no lease here
    std::vector<int> mapped;              // their physical pages, as the lane's execution table holds them
    std::uint64_t epoch  = 0;
    std::uint32_t prompt = 0;
    std::uint32_t processed  = 0; // tokens in the K/V state
    std::uint32_t replay_end = 0; // a resumed lane recomputes up to here first
    std::uint32_t reused = 0, cached = 0; // prompt tokens the first binding reused; those the request cached
    std::vector<TokenId> tokens;
    std::size_t indexed = 0; // the tokens its lane's copy index holds
    bool fresh_index    = false; // the index still has the lane's last request (index_tokens)
    // Where the last copy of the session's archive would go on (its source, 0: none, and offset), at so many tokens of the lane.
    std::uint64_t copy_source = 0;
    std::uint32_t copy_offset = 0;
    std::size_t copy_at = 0;
    std::shared_ptr<const std::vector<PromptMedia>> media; // the prompt's images and videos
    runtime::ResolvedExecutionOptions options;
    std::vector<ConstrainedDraw> draws;
    SpeculativeStats speculation;
    DraftHistory drafting;
    GenerationTimings timings;
    bool active = false;
};

struct ResumeState {
    Lane saved;
    // A pause inside a replay still owes the tokens up to its end.
    [[nodiscard]] std::uint32_t frontier() const noexcept { return std::max(saved.processed, saved.replay_end); }
};

struct SourceCandidate {
    std::uint32_t reused_tokens       = 0;
    PrefixReusePath reuse_path        = PrefixReusePath::Root;
    std::uint32_t cached_block_tokens = 0;
    std::shared_ptr<const PrefixQuote> quote;
};

struct BindingReservation {
    bool reserved = false, source_valid = true, capacity_possible = true;
    runtime::ContextResourceUsage shortage;
    bool reclaim_cache = false;
    std::exception_ptr refusal;
    explicit operator bool() const noexcept { return reserved; }
};

enum class ExecutionUnitKind { Prefill, Replay, Decode, Control, Normalize };
struct ExecutionUnit {
    SequenceHandle sequence;
    ExecutionUnitKind kind;
    std::uint32_t tokens = 0;
};

// The sampled tokens of one round: `width_` columns a row, each row with its own licensed prefix.
class PendingBatch {
public:
    PendingBatch()                               = default;
    PendingBatch(const PendingBatch&)            = delete;
    PendingBatch& operator=(const PendingBatch&) = delete;
    PendingBatch(PendingBatch&& other) noexcept
        : owner_(std::exchange(other.owner_, nullptr)), serial_(other.serial_), rows_(std::exchange(other.rows_, 0)),
          width_(other.width_), sequences_(other.sequences_), tokens_(other.tokens_), licensed_(other.licensed_),
          offered_(other.offered_), failures_(other.failures_), prefill_(other.prefill_), paths_(other.paths_), timing_(other.timing_) {}

    [[nodiscard]] std::size_t row_count() const noexcept { return rows_; }
    [[nodiscard]] std::span<const TokenId> tokens() const noexcept { return {tokens_.data(), rows_ * width_}; }
    [[nodiscard]] std::span<const std::int32_t> row_counts() const noexcept {
        return width_ == 1 ? std::span<const std::int32_t>{} : std::span<const std::int32_t>{licensed_.data(), rows_};
    }
    [[nodiscard]] std::uint32_t row_stride() const noexcept { return width_; }
    [[nodiscard]] runtime::PendingRowFailure row_failure(std::size_t row) const { return failures_.at(row); }
    [[nodiscard]] runtime::ExecutionTiming execution_timing() const noexcept { return timing_; }

private:
    friend class Program;
    const Program* owner_ = nullptr;
    std::uint64_t serial_ = 0;
    std::size_t rows_     = 0;
    std::uint32_t width_  = 1;
    std::array<SequenceHandle, kMaxLanes> sequences_{};
    std::array<TokenId, std::size_t{kMaxLanes} * kMaxLaneColumns> tokens_{};
    std::array<std::int32_t, kMaxLanes> licensed_{};
    std::array<std::uint32_t, kMaxLanes> offered_{}; // drafts and copied tokens the row verified
    std::array<runtime::PendingRowFailure, kMaxLanes> failures_{};
    bool prefill_ = false; // a prompt's first token: its call's columns are committed already
    // A tree round: the columns of each row's accepted path, from its first one on, and what its nodes were.
    struct Paths {
        enum Mark : std::uint8_t { kCopied = 1, kArchived = 2, kSecond = 4, kSide = 8 }; // copied, from an earlier request, from another place
                                                                                        // than the best match; its path left the likeliest child
        std::uint32_t columns = 0; // the call's; 0: no tree round
        std::array<std::uint32_t, kMaxLanes> first{};
        std::array<std::array<std::uint8_t, kMaxLaneColumns>, kMaxLanes> of{}, marks{};
        std::array<std::uint32_t, kMaxLanes> chain{};  // the drafts of the path of likeliest children
        std::array<std::uint32_t, kMaxLanes> copied{}; // the verified nodes that were copied
        std::array<bool, kMaxLanes> archived{}, copies{}; // some of them from an earlier request; copies of several places
    } paths_;
    runtime::ExecutionTiming timing_;
};

struct PrefillProgress {
    runtime::BeginSummary summary;
    std::uint32_t rewound_prompt_tokens = 0, processed_prompt_tokens = 0, recut_prompt_tokens = 0;
    bool complete = false, capacity_released = false, snapshot_published = false, ablation_restart = false;
    runtime::ExecutionTiming timing;
    std::optional<PendingBatch> pending;
    std::optional<PromptReadout> readout;
};

// Several lanes' last prompt calls in one (Program::advance_prefill_group): every lane completes, `pending`'s rows in order.
struct PrefillGroupProgress {
    std::vector<PrefillProgress> lanes;
    std::optional<PendingBatch> pending;
    std::vector<std::uint32_t> completed; // the lanes' indices in `lanes`: all of them
    runtime::ExecutionTiming timing;
};

struct CommitRow {
    runtime::CommitDisposition disposition = runtime::CommitDisposition::Active;
    GenerationTimings timings;
    SpeculativeStats speculative;
    struct Counters {
        std::uint64_t rounds = 0, drafted_tokens = 0, accepted_tokens = 0, fallback_steps = 0;
    } speculative_counters;
};
struct CommitResult {
    std::array<CommitRow, kMaxLanes> rows{};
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
    std::optional<AblationGateDecision> ablation_gate;
    std::vector<ConstrainedDraw> constrained_draws;
    std::optional<ExpertCacheStats> expert_cache;
    std::optional<std::uint32_t> cache_created_prompt_tokens;
    std::exception_ptr device_error;
};
struct ReplayProgress {
    std::uint32_t processed_tokens = 0;
    bool complete                  = false;
    runtime::ExecutionTiming timing;
};
struct ContextProgress {
    enum class Kind { Bind, Pause };
    Kind kind     = Kind::Bind;
    bool advanced = false, complete = false, published = false;
    std::optional<SequenceHandle> sequence;
    std::optional<ResumeState> paused;
    bool replaying = false;
    runtime::ContextOperationCounts operations;
    std::optional<GenerationTimings> request_timings;
    SpeculativeStats request_speculative;
};
struct PhysicalUsage {
    runtime::ContextResourceUsage occupied, capacity;
};

// The prefix cache's telemetry in the shared resource manager's terms.
struct CacheStats {
    std::uint64_t nodes = 0, snapshots = 0, device_resident_blocks = 0, device_evictable_blocks = 0;
    std::uint64_t host_slabs = 0, host_free_slabs = 0, host_slab_bytes = 0, snapshot_hits = 0, reused_tokens = 0;
    std::uint64_t blocks_inserted = 0, blocks_reattached = 0, blocks_duplicate = 0, taps_created = 0, taps_skipped = 0;
    std::uint64_t endpoints_created = 0, host_image_writes = 0, host_block_writes = 0, host_image_restores = 0;
    std::uint64_t host_block_restores = 0, prefetched_blocks = 0, host_write_bytes = 0, host_restore_bytes = 0;
    std::uint64_t evicted_blocks = 0, host_snapshot_evictions = 0, host_dead_reclaims = 0, unbacked_node_losses = 0;
    std::uint64_t held_snapshots = 0, held_device_evictions = 0, held_snapshot_losses = 0, held_host_refusals = 0;
    std::uint64_t host_move_refusals = 0, tool_call_holds = 0;
    runtime::prefix_cache::SsdTierStats ssd;
};

} // namespace infernix::models::muse_glimmer
