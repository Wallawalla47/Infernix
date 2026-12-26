#pragma once

#include "core/paged_kv_cache.h"
#include "models/encoded_runs.h"
#include "models/ablate/request_gate.h"
#include "models/mistral5/execution/vision.h"
#include "models/mistral5/frontend/frontend.h"
#include "runtime/contract/execution.h"
#include "runtime/contract/program_features.h"
#include "runtime/contract/resources.h"
#include "runtime/contract/timing.h"
#include "runtime/prefix_cache/lane_cache.h"
#include "runtime/prefix_cache/persist_result.h"
#include "runtime/prefix_cache/prefix_index.h"
#include "runtime/prefix_cache/tap_planner.h"
#include "runtime/prefix_cache/ssd_stats.h"
#include "runtime/speculative/copy_policy.h"
#include "runtime/speculative/draft_depth.h"
#include "runtime/speculative/batch_draft_gate.h"
#include "runtime/speculative/ngram.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <optional>
#include <span>
#include <utility>

namespace infernix::models::mistral5 {

class Program;
constexpr int kMaxLanes = 8;
constexpr int kMaxDrafts = 7;
constexpr int kMaxCopies = 15; // a one-row copy's; its trees keep to kMaxDrafts
constexpr int kMaxVerifyColumns = kMaxLanes * (kMaxDrafts + 1);
constexpr int kMaxPaths = 3;
static_assert(kMaxCopies + 1 <= kMaxPaths * (kMaxDrafts + 1)); // a long copy fits what trees verify
// A sampled round of up to this many columns draws from its screened head's rows, at most this many a column.
constexpr int kSupportColumns = 8;
constexpr int kSupportRows = 256;

// What a draw reads of a screened head: the rows within `margin` of a column's best one, at most `rescored`, at least `ranks`. A column that
// kept fewer than `need` of the tokens it may draw draws again from the whole head (screened_short).
struct ScreenedDraw {
    float margin = 0;
    int rescored = 0;
    int ranks = 1;
    int need = 1;
    friend bool operator==(const ScreenedDraw&, const ScreenedDraw&) = default;
};

// The draws a screened head serves, beside the plain argmax: sample() draws among a column's twenty best tokens at most where top_k is set, and
// min_p alone bounds how far below the best one a token may lie. A grammar's argmax is its one best token. The need of a top_k draw
// counts the three tokens an open reasoning may withhold. Any other draw (penalties, top_p without top_k) reads the whole head.
inline std::optional<ScreenedDraw> screened_draw(const ResolvedSamplingParameters& s, bool grammar) noexcept {
    if (s.presence_penalty != 0 || s.frequency_penalty != 0) { return {}; }
    if (!(s.temperature > 0)) { return grammar ? std::optional(ScreenedDraw{5.0F, 64}) : std::nullopt; }
    if (s.top_k > 0) { return ScreenedDraw{20.0F, 128, 32, std::min<int>(s.top_k, 20) + 3}; }
    if (s.top_p < 1 || !(s.min_p > 0)) { return {}; }
    // The tokens min_p keeps lie within T log(1 / min_p) of the best logit. The rest is for the screen's error.
    const float margin = s.temperature * std::log(1 / s.min_p) + 3.0F;
    return margin <= 12.0F ? std::optional(ScreenedDraw{margin, kSupportRows}) : std::nullopt;
}

// Whether a column that kept `kept` rows may miss a token of its draw, `allowed` being the tokens its grammar leaves.
inline bool screened_short(int kept, int need, int allowed) noexcept {
    return kept >= kSupportRows || kept < std::min(need, allowed);
}

// A one-row round's draft tree as its root-to-leaf paths. Path 0 is the
// main chain. Each path is verified as a row of the same lane, with its
// own copy of the KV pages the round writes.
struct DraftPaths {
    int count = 0;
    int width = 0;   // columns a row, the pending input included
    int drafted = 0; // distinct drafts
    std::array<std::vector<TokenId>, kMaxPaths> drafts;
    std::array<int, kMaxPaths> branch{}; // drafts shared with path 0
    bool neural = false; // the drafter's, not copies
    [[nodiscard]] int columns() const noexcept { return count * width; }
};

// The first licensed output consumes the anchor. Each further output
// consumed one accepted proposal. A rejected suffix will be overwritten.
inline bool reached_unpackable(std::span<const int> failures, int row, int width, int licensed) noexcept {
    for (const int f : failures.subspan(row * width, licensed)) {
        if (f) { return true; }
    }
    return false;
}

// Whether a banned token leads a reached column of a screened round, whose kept rows then may not reach every token still
// allowed. `leads`: a row's top token at each of its reached columns. `tokens`: its tokens there. The ban ends behind the
// column that wrote the close token.
inline bool banned_lead(const runtime::ReasoningBan& ban, std::span<const int> leads, std::span<const TokenId> tokens) noexcept {
    if (!ban.active()) { return false; }
    for (std::size_t j = 0; j < leads.size(); ++j) {
        const int lead = leads[j];
        if (lead >= 0 && (lead == ban.ends[0] || lead == ban.ends[1] || lead == ban.withheld)) { return true; }
        if (tokens[j] == ban.close) { return false; }
    }
    return false;
}

struct SequenceHandle {
    const Program* owner = nullptr;
    std::uint32_t lane = 0;
    std::uint64_t epoch = 0;
    friend bool operator==(SequenceHandle, SequenceHandle) = default;
};

struct RequestBasePlan {
    std::shared_ptr<const PreparedPromptData> prompt;
    runtime::ResolvedExecutionOptions options;
    runtime::RequestPlanSummary limits;
    ablate::RequestGate gate;
    [[nodiscard]] const auto& summary() const noexcept { return limits; }
};

using PrefixQuote     = runtime::paged_prefix::PrefixQuote;
using SourceCandidate = runtime::paged_prefix::SourceCandidate;

struct LanePrefix : runtime::paged_prefix::LaneUse {
    std::shared_ptr<const PreparedPromptData> identity;
    // A previously unknown gate can choose the cut after starting
    // stock. Preserve the original shared prompt for queued Replay.
    std::vector<std::uint64_t> cut_hashes, cut_extras;
};

// What a lane's cell store (ProgramLayout::image_cells) holds: the image encoded last, and one in steps.
struct LaneImages {
    EncodedRuns<PromptImage> runs;
    std::shared_ptr<const ProcessedImage> image; // the one begun last, until it is whole
    VisionProgress progress;
};

struct Lane {
    LanePrefix prefix;
    ablate::RequestGate gate;
    std::shared_ptr<const PreparedPromptData> media;
    std::shared_ptr<const PreparedPromptData> source; // the request's prompt: its listings
    LaneImages images; // of this lane's current binding
    DeviceKVPageReservation permit;
    std::vector<DeviceKVPageLease> pages;
    std::uint64_t epoch = 0;
    std::uint32_t prompt = 0, processed = 0, replay_end = 0;
    // Prompt tokens the first binding reused, and those the request has cached across its pauses
    // (empty: it does not use the cache).
    std::uint32_t reused = 0;
    std::optional<std::uint32_t> cached;
    std::vector<TokenId> tokens;
    std::vector<std::uint32_t> forced; // the positions in `tokens` of forced control, which no penalty counts
    runtime::ResolvedExecutionOptions options;
    std::vector<ConstrainedDraw> draws;
    SpeculativeStats speculation;
    // Copies: the tokens its slot's index holds, and their results.
    std::size_t indexed = 0;
    runtime::speculative::CopyPolicy::Request copies;
    runtime::speculative::DraftDepthPolicy::Request depth;
    runtime::speculative::BatchDraftGate::Request batch_draft;
    ExpertCacheStats cache_at_admission;
    GenerationTimings timings;
    bool active = false;
};

struct ResumeState {
    Lane saved;
    runtime::paged_prefix::CacheLedger::Paused published; // what the request has put into the prefix cache
    // A pause inside a replay still owes the tokens up to its end.
    [[nodiscard]] std::uint32_t frontier() const noexcept { return std::max(saved.processed, saved.replay_end); }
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

class PendingBatch {
public:
    PendingBatch() = default;
    PendingBatch(const PendingBatch&) = delete;
    PendingBatch& operator=(const PendingBatch&) = delete;
    PendingBatch(PendingBatch&& other) noexcept
        : owner_(std::exchange(other.owner_, nullptr)), serial_(other.serial_),
          rows_(std::exchange(other.rows_, 0)), tokens_(other.tokens_), failures_(other.failures_),
          width_(other.width_), licensed_(other.licensed_), extents_(other.extents_), copied_(other.copied_),
          paths_(other.paths_), winner_(other.winner_), main_accepted_(other.main_accepted_), side_(other.side_),
          neural_(other.neural_), timing_(other.timing_) {}
    [[nodiscard]] std::size_t row_count() const noexcept { return rows_; }
    [[nodiscard]] std::span<const TokenId> tokens() const noexcept { return {tokens_.data(), rows_ * width_}; }
    [[nodiscard]] std::span<const int> row_counts() const noexcept {
        if (width_ == 1) { return {}; }
        return {licensed_.data(), rows_};
    }
    [[nodiscard]] std::uint32_t row_stride() const noexcept { return width_; }
    [[nodiscard]] runtime::PendingRowFailure row_failure(std::size_t row) const { return failures_.at(row); }
    [[nodiscard]] runtime::ExecutionTiming execution_timing() const noexcept { return timing_; }

private:
    friend class Program;
    const Program* owner_ = nullptr;
    std::uint64_t serial_ = 0;
    std::size_t rows_ = 0;
    std::array<TokenId, kMaxVerifyColumns> tokens_{};
    std::array<runtime::PendingRowFailure, kMaxLanes> failures_{};
    // Compact row order, a common physical width, and each row's own
    // drafts and licensed prefix.
    std::uint32_t width_ = 1;
    std::array<int, kMaxLanes> licensed_{}, extents_{};
    bool copied_ = false; // its drafts come from the history
    // A tree round: one published row, the winning path of `paths_`.
    int paths_ = 0, winner_ = 0, main_accepted_ = 0, side_ = 0;
    bool neural_ = false;
    runtime::ExecutionTiming timing_;
};

struct PrefillProgress {
    runtime::BeginSummary summary;
    std::uint32_t rewound_prompt_tokens = 0, processed_prompt_tokens = 0, recut_prompt_tokens = 0;
    bool complete = false, capacity_released = false, snapshot_published = false;
    runtime::ExecutionTiming timing;
    std::optional<PendingBatch> pending;
    std::optional<PromptReadout> readout;
};

// One prompt call of several requests' last units, in its column order.
// All of them sample together, as `pending`'s rows.
struct PrefillGroupProgress {
    std::vector<PrefillProgress> lanes;
    std::optional<PendingBatch> pending;
    std::vector<std::uint32_t> completed;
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
    std::size_t row_count = 0;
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
    bool complete = false;
    runtime::ExecutionTiming timing;
};

struct ContextProgress {
    enum class Kind { Bind, Pause };
    Kind kind = Kind::Bind;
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

struct CacheStats : runtime::paged_prefix::CacheStats {
    std::uint64_t taps_retried = 0;
};

struct RuntimeTypes {
    static constexpr runtime::ProgramFeatures kFeatures{
        .round_groups         = runtime::absent("every lane runs the model's own passes"),
        .held_finish          = runtime::absent("a context transaction ends at its first poll"),
        .binding_cancellation = runtime::absent("not built: a cancelled request is released at the binding's poll"),
        .ablation_rebind      = runtime::absent("a cut rewinds the prompt in place"),
        .score_lookahead      = runtime::kBuilt,
        .tap_retries          = runtime::kBuilt,
        .device_snapshots     = runtime::absent("snapshots are taken straight to the Host"),
        .queue_prefetch       = runtime::kBuilt,
    };
    using NgramArchive = runtime::speculative::NgramArchive;
    using HybridPrefixCacheStats = CacheStats;
    using Frontend = mistral5::Frontend;
    using PreparedPrompt = mistral5::PreparedPrompt;
    using OutputSession = mistral5::OutputSession;
    using PublishedOutput = mistral5::PublishedOutput;
    using RequestBasePlan = mistral5::RequestBasePlan;
    using SequenceHandle = mistral5::SequenceHandle;
    using SourceCandidate = mistral5::SourceCandidate;
    using ResumeState = mistral5::ResumeState;
    using ExecutionUnit = mistral5::ExecutionUnit;
    using ExecutionUnitKind = mistral5::ExecutionUnitKind;
    using ContextProgress = mistral5::ContextProgress;
    using PendingBatch = mistral5::PendingBatch;
    using PrefillProgress = mistral5::PrefillProgress;
    using ReplayProgress = mistral5::ReplayProgress;
    using CommitResult = mistral5::CommitResult;
    using DiscardResult = mistral5::DiscardResult;
    using FinishResult = mistral5::FinishResult;
    using BindingReservation = mistral5::BindingReservation;
    using Program = mistral5::Program;
    using AbortResult = FinishResult;
};

} // namespace infernix::models::mistral5
