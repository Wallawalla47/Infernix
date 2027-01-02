#pragma once
#include "models/qwen3_5/program/internal.h"

#include "core/arena.h"
#include "core/gdn_replay_records.h"
#include "core/vmm_arena.h"
#include "infernix/ops/gdn_replay.h"
#include "infernix/ops/sampling.h"
#include "infernix/ops/speculative_tree.h"
#include "core/decode_graph.h"
#include "models/qwen3_5/frontend/prepared_prompt.h"
#include "models/ablate/gate.h"
#include "models/ablate/request_gate.h"
#include "models/ablate/turns.h"

#include "models/qwen3_5/program/planning/startup.h"
#include "models/qwen3_5/program/speculative/dflash_width_policy.h"
#include "models/qwen3_5/program/speculative/mtp_confidence_policy.h"
#include "models/qwen3_5/program/speculative/mtp_draft_policy.h"
#include "models/qwen3_5/program/speculative/tree_width_controller.h"
#include "models/qwen3_5/program/storage/draft_context.h"
#include "models/qwen3_5/program/storage/kv_address_space.h"
#include "models/qwen3_5/program/storage/state_store.h"
#include "models/score_beginning.h"
#include "models/qwen3_5/program/ledger_splits.h"
#include "models/qwen3_5/execution/text.h"
#include "models/qwen3_5/execution/vision.h"
#include "models/qwen3_5/program/vision_prefill.h"
#include "runtime/expert_offload/elastic_kv.h"
#include "runtime/speculative/copy_cooldown.h"
#include "runtime/speculative/ngram_proposer.h"
#include "runtime/speculative/ngram_tree.h"
#include "models/qwen3_5/program/offload.h"
#include "models/qwen3_5/program/prefix/hybrid_cache.h"
#include "runtime/expert_offload/ram_monitor.h"
#include "runtime/engine/context_cache/online_cost.h"
#include "runtime/prefix_cache/cost.h"
#include "runtime/prefix_cache/prefix_index.h"
#include "runtime/prefix_cache/tap_planner.h"

#include <algorithm>
#include <cstdint>
#include <array>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace infernix::models::qwen3_5::detail {
using execution::dimension;
using PreparedPromptData = qwen3_5::PreparedPromptData;

enum class MtpBridgeMode : std::uint8_t {
    None,
    BeforeSuffix,
    AfterExactHit,
};

struct PreparedNgramIndex {
    std::unique_ptr<runtime::speculative::NgramProposer> index;
};

// A TokenConstraint compiled for ops::constrain_logits: its distinct multi-token sets (written
// into the lane's set columns when the request binds) and each step's descriptor relative to
// the lane (a set index, or the forced-token encoding -2 - token), and each step's observed
// tokens (empty when the request observes nothing).
struct RequestConstraintPlan {
    std::vector<std::vector<TokenId>> sets;
    std::vector<std::int32_t> step_descriptors;
    std::vector<std::vector<TokenId>> observe;
    bool capture_logits = false; // TokenConstraint::capture_logits
    // Unique per planned request, so a lane's uploaded sets are never mistaken for a later
    // request's.
    std::uint64_t serial = 0;

    [[nodiscard]] bool empty() const noexcept { return step_descriptors.empty(); }
};

struct RequestBasePlanImpl {
    std::shared_ptr<const PreparedPromptData> prompt;
    runtime::RequestPlanSummary summary;
    ops::SamplingConfig sampling;
    // Tokens whose prompt-frontier log-probabilities complete the request's prefill.
    std::vector<TokenId> readout_tokens;
    RequestConstraintPlan constraint;
    std::shared_ptr<const VisionControlPlan> vision_control_plan;
    bool allow_prefix_reuse = false;
    // runtime::ResolvedExecutionOptions::background: the idle-time pass, whose prefill steps stay one chunk.
    bool background = false;
    // The prepared ngram index moves out of the immutable prompt into this one-shot slot; the
    // request's single fresh binding takes it (a resumed binding keeps its saved proposer).
    std::shared_ptr<PreparedNgramIndex> ngram_index;
    // --dynamic-ablation: the request's gate (models/ablate/request_gate.h) as planning left it; a cut plan's prompt
    // is keyed for the cut (PreparedPromptData::ablation_cut).
    ablate::RequestGate ablation;
};
enum class PendingKind : std::uint8_t { None, Begin, Ordinary, Speculative };

struct PendingCandidate {
    PendingKind kind            = PendingKind::None;
    std::uint32_t base_E        = 0;
    std::uint32_t base_S        = 0;
    std::uint32_t prompt_tokens = 0;
    std::uint32_t produced      = 0;
    // Draft columns the speculative round verified: its egress/frame row stride is this + 1 and
    // its ReplaySSM records use the matching record view.
    std::uint32_t verify_drafts = 0;
    // The round's acceptance was a tree's (draft trees, n-gram tree rounds): like the sparse acceptance it leaves
    // the presence/frequency counts to the commit.
    bool tree_acceptance = false;
};
enum class Lifecycle : std::uint8_t {
    Empty,
    Binding,
    Prefilling,
    Replaying,
    Active,
    Pending,
    Finishable,
    Pausing
};

struct UnitDemand {
    ExecutionUnitKind kind         = ExecutionUnitKind::Decode;
    std::uint32_t tokens           = 0;
    std::uint32_t main_frontier    = 0;
    std::uint32_t backend_frontier = 0;
};

struct RecoveryPermit {
    // The active KV addresses hold the physical reservation through this coverage.
    // These frontiers distinguish reconstructed work from committed new progress.
    UnitDemand coverage;
    std::uint32_t frontier    = 0;
    std::size_t ledger_tokens = 0;
};

struct SequenceKVBundle {
    KVAddressSpaceHandle text;
    std::optional<KVAddressSpaceHandle> backend;
};

// The KV address spaces of one active sequence; cached prefix blocks share only physical pages.
struct KVHistory {
    ProgramImpl* owner = nullptr;
    KVAddressSpaceHandle text;
    std::optional<KVAddressSpaceHandle> backend;
    ~KVHistory();
};

struct DecodeGraphProfile {
    std::uint32_t batch_size             = 1;
    std::uint32_t min_execution_frontier = 0;
    std::uint32_t max_execution_frontier = 0;
    std::uint32_t topology_class         = 0;
    DecodeGraphDefinition definition;
};

struct DecodeGraphTopology {
    std::uint32_t topology_class = 0;
    DecodeGraphExecutable executable;
    std::optional<std::size_t> installed_profile;
};

struct DecodeGraphFamily {
    std::vector<DecodeGraphProfile> profiles;
    std::vector<DecodeGraphTopology> topologies;
    DecodeGraphProfile& select(std::uint32_t batch_size, std::uint32_t frontier);
    DecodeGraphExecutable& install(DecodeGraphProfile& profile);
};

// A Forward stage publishes these IDs before target execution finishes; an adaptive-dflash
// proposal graph publishes its block's IDs and their drafter probabilities (DFlash2) or
// log-probabilities (DFlash) before the round's width is chosen. Program owns the pinned storage
// and external event together; both outlive the graphs that reference them.
struct DFlashDraftHandoff {
    PinnedHostBuffer ids;
    PinnedHostBuffer probabilities;
    CudaCompletionEvent ready;

    DFlashDraftHandoff(const DeviceContext& device, std::size_t count)
        : ids(count * sizeof(TokenId)), probabilities(count * sizeof(float)), ready(device) {}

    [[nodiscard]] std::span<TokenId> tokens() const noexcept {
        return {static_cast<TokenId*>(ids.data()), ids.size() / sizeof(TokenId)};
    }
    [[nodiscard]] std::span<float> confidence() const noexcept {
        return {static_cast<float*>(probabilities.data()), probabilities.size() / sizeof(float)};
    }
};

// A speculative round family (see SpeculativeRoundShape) and its captured Forward/Finish graphs.
struct SpeculativeRoundFamily {
    SpeculativeRoundShape shape;
    DecodeGraphFamily forward;
    DecodeGraphFamily finish;
};

// ReplaySSM records viewed densely at a width narrower than the frame's, with the fold bound to
// that view. Rounds verified at the narrower width record and fold only through it.
struct NarrowReplayView {
    GdnReplayRecords records;
    ops::GdnReplayFoldPlan fold;
};
struct SequenceState {
    std::shared_ptr<KVHistory> kv;
    ActiveStateBinding state;
    Tensor tail_hidden;
    std::uint32_t lane = 0;

    std::uint32_t execution_frontier = 0;
    std::uint32_t ledger_frontier    = 0;
    std::vector<TokenId> ledger;
    // Execution frontiers (rewrite splits) of the ledger, which replay reproduces.
    LedgerSplits ledger_splits;
    // Ledger positions of the forced tokens (append_forced_tokens), ascending. The penalties count only the tokens the
    // sampler chose, live and in a resume's rebuilt counts alike, as on every family (CU-03, owner 2026-12-13).
    std::vector<std::uint32_t> forced;
    std::int32_t rope_delta               = 0;
    std::uint32_t text_kv_valid           = 0;
    std::uint32_t mtp_kv_valid            = 0;
    std::uint32_t dflash_context_frontier = 0;
    // The request runs without LoopCD-Hidden (PreparedPromptData::loop_cd_off); its lane's weight is 0.
    bool loop_cd_off = false;
    // The loop depth the request runs (PreparedPromptData::loop_passes); 0 without a loop adapter.
    std::uint32_t loop_depth = 0;
    // The first position of the contiguous run the DFlash2 drafter's context ring holds up to
    // dflash_context_frontier (YE-01: prefill skips positions no later read of the ring reaches). The
    // ring is whole for a read at F when this is at most F minus its window.
    std::uint32_t dflash_ring_from = 0;
    std::array<TokenId, qwen3_5::kMtpDecodeMaximumDrafts> mtp_drafts{};
    // The drafter's probability of each draft (ops::argmax_with_probability; 1 where none was
    // computed), the input of the confidence policy (MtpConfidencePolicy) and of the cut.
    std::array<float, qwen3_5::kMtpDecodeMaximumDrafts> mtp_draft_probabilities{};
    // sampled-mtp-drafts: each draft's sparse proposal (candidates and q), present when
    // mtp_draft_proposals (drafts of a decode round; the prompt's argmax drafts verify one-hot).
    std::array<std::array<TokenId, qwen3_5::kMtpSparseSlots>, qwen3_5::kMtpDecodeMaximumDrafts> mtp_draft_candidates{};
    std::array<std::array<float, qwen3_5::kMtpSparseSlots>, qwen3_5::kMtpDecodeMaximumDrafts> mtp_draft_q{};
    // MTP trees: each draft's ranking log-probabilities (its proposal's ranks), present with the
    // proposals of a decode round of an engine with tree families.
    std::array<std::array<float, qwen3_5::kMtpSampledDraftRanks>, qwen3_5::kMtpDecodeMaximumDrafts>
        mtp_draft_scores{};
    bool mtp_draft_proposals      = false;
    std::uint32_t mtp_draft_count = 0;
    // adaptive-mtp: the request's learned draft acceptance and draft-length memory. It moves with
    // the sequence into a paused request's ResumeState and back at its resume binding.
    MtpLaneDraftState mtp_draft;
    // adaptive-dflash: the request's drafter calibration and probe schedule; it moves as mtp_draft.
    DFlashLaneDraftState dflash_draft;
    bool tail_hidden_valid        = false;
    bool endpoint_valid           = false;
};

struct RequestControl {
    std::unique_ptr<runtime::speculative::NgramProposer> ngram;
    // N-gram trees (decode.cpp, ngram_tree_wanted): the request's tree rounds' tokens over their copies' alone,
    // and the eligible rounds it verified as chains since its gain fell below 1.
    double ngram_tree_gain           = runtime::speculative::kNgramTreeGainPrior;
    std::uint32_t ngram_tree_skipped = 0;
    std::shared_ptr<const runtime::speculative::NgramSnapshot> ngram_snapshot;
    // Rests the copies where they keep less than the request's drafter, whose round a copy takes: `drafter_kept` is the drafts
    // it keeps a round, the mean of its first eight rounds and a running one from there (decode.cpp, judge_round). With fixed
    // speculation a round's width is the window's whatever it verifies, so nothing rests.
    runtime::speculative::CopyCooldown copy_cooldown;
    float drafter_kept              = 0.0F;
    std::uint32_t drafter_rounds    = 0; // up to eight
    std::uint64_t ngram_copy_source = 0;
    std::uint32_t ngram_copy_offset = 0;
    std::size_t ngram_copy_ledger   = 0;
    std::size_t ngram_indexed       = 0;
    Lifecycle lifecycle             = Lifecycle::Empty;
    PendingCandidate pending;
    ops::SamplingConfig sampling_host;
    GenerationTimings timings;
    SpeculativeStats speculative_stats;
    // Offloaded experts: the residency's, CPU service's and SSD tier's counters when the request was
    // admitted.
    runtime::expert_offload::ExpertResidency::Stats cache_at_admission;
    std::uint64_t cpu_served_at_admission = 0;
    std::optional<runtime::expert_offload::HostExpertTier::Stats> tier_at_admission;
    std::shared_ptr<const RequestBasePlanImpl> base;
    std::optional<UnitDemand> permit;
    std::optional<RecoveryPermit> recovery;
    std::uint32_t replay_target = 0;
    std::uint32_t replay_cursor = 0;
    Lifecycle resume_lifecycle  = Lifecycle::Empty;
    // Without the preemption fast path, the KV extent the request holds from binding to release,
    // so no unit of it waits for pages or pauses another resident (a replay recomputes generated
    // tokens as prefill, which another request's arrival must not cause). Zero otherwise.
    UnitDemand held_extent;
    // Constrained requests: the draws of the pending candidate (one per produced token, in
    // order) and the committed trace they move into.
    std::vector<ConstrainedDraw> constraint_round;
    std::vector<ConstrainedDraw> constraint_trace;
    // --dynamic-ablation: the request's gate, from its plan's at its binding, advanced by its prompt's probes (a pause
    // keeps it). Once a probe cuts it, `base` is a copy of the plan keyed for the cut.
    ablate::RequestGate ablation;
    // A probe cut its stock prompt pass: the Engine pauses the lane (PrefillProgress::ablation_restart), and its pause
    // publishes nothing (the aborted pass moved the lane's state past its cursor).
    bool ablation_restart = false;

    struct Prefill {
        PreparedPromptData prompt;
        std::optional<VisionPrefillPlan> vision_plan;
        std::unique_ptr<execution::VisionPrefillSession> vision;
        std::uint32_t base               = 0;
        std::uint32_t cursor             = 0;
        std::uint32_t prompt_tokens      = 0;
        // The Engine's count of the prompt (PrefillProgress): the frontier its Begin summary admitted, and the position
        // it has counted the prompt to. They differ from base and cursor only after a --dynamic-ablation restart,
        // whose cut prompt is prefilled again from its own source (advance_prefill reports the positions below
        // `reported` as recut_prompt_tokens).
        std::uint32_t admitted           = 0;
        std::uint32_t reported           = 0;
        std::uint32_t initial_mtp_extent = 0;
        double elapsed_seconds           = 0.0;
        // A step of it ran inside a prefill group: its elapsed time holds the group's wall time, which is no solo
        // prompt's own, so the cost model learns nothing from this prefill (RX-1313).
        bool grouped_progress            = false;
        double retired_vision_seconds    = 0.0;
        bool prepare_mtp                 = false;
        PrefixReusePath reuse            = PrefixReusePath::Root;
        MtpBridgeMode mtp_bridge         = MtpBridgeMode::None;
    };

    std::optional<Prefill> prefill;
    std::optional<Prefill> replay;
};

// A snapshot a lane superseded on the way to a deeper one (its resume snapshot, or its previous
// tap), so that the deeper one's slot could come from the lineage. If the deeper snapshot is not
// published after all, the supersession is undone (hybrid_undo_supersession).
struct HybridSuperseded {
    runtime::prefix_cache::SnapshotRef snapshot; // invalid: nothing was superseded
    std::uint32_t frontier = 0;
    bool index_changed     = false; // the index marked it superseded (not already, not shared)
};

// What a request published that a non-finite failure withdraws (spec §7.8), from its first binding on: a pause hands it
// to the resume, so a failure after the resume withdraws what was published before the pause too.
struct HybridPublished {
    std::vector<runtime::prefix_cache::NodeRef> owned; // the blocks whose Device copy is its page
    std::vector<runtime::prefix_cache::SnapshotRef> created;
    // The snapshots its captures superseded: the withdrawal restores those still cached, so a resend resumes
    // from what was cached before it (superseded snapshots are evicted first).
    std::vector<HybridSuperseded> superseded;
    std::uint64_t saves = 0; // the cache file's saves at its admission
    // For the count of prompt tokens it made reusable (FinishResult::cache_created_prompt_tokens), once it was paused: what
    // its first binding reused, and its deepest snapshot up to the pause.
    std::optional<std::uint32_t> first_reuse;
    std::uint32_t deepest_paused = 0;
};

// A paused request: its ledger, frontier and request-level state. Its lane's state and KV were
// released at the pause.
struct ResumeStateImpl {
    SequenceState sequence;
    RequestControl control;
    std::uint32_t frontier = 0;
    HybridPublished published;
};

// Hybrid prefix cache admission decision (docs/maintainer/hybrid-prefix-cache-spec.md §6): the
// snapshot to resume from (invalid: a root start) and the facts the binding logs.
struct HybridQuoteImpl {
    runtime::prefix_cache::SnapshotRef snapshot;
    std::uint32_t reuse_frontier = 0;
    // Longest prompt prefix held as cached full blocks, reusable or not.
    std::uint32_t cached_prefix_tokens = 0;
};

// A prefill tap whose StateImage is captured but whose snapshot waits for the blocks it anchors
// on: a frontier inside a block needs that block complete, and an MTP backend trails the text
// frontier by one token, so even a page-aligned frontier waits for its last block's backend page.
struct HybridSupersession {
    HybridSuperseded resume;
    HybridSuperseded tap;
};

struct HybridPendingTap {
    std::uint32_t frontier = 0;
    StateImageHandle image;
    std::uint32_t slot = 0; // staging device snapshot slot
    bool boundary      = false;
    HybridSupersession superseded; // undone if this tap is dropped
};

// Per-lane hybrid bookkeeping for the active sequence.
struct HybridLaneState : HybridPublished {
    bool active  = false;
    bool publish = false;
    // RequestPlanSummary::publish_endpoint: false, its finish publishes no endpoint.
    bool publish_endpoint = true;
    // The lane runs a marked prompt (PreparedPromptData::marked: a --dynamic-ablation cut, another loop depth), which
    // publishes no snapshot inside its first block (ProgramImpl::short_source_allowed).
    bool marked = false;
    // Root path of full blocks this sequence pins, in prompt order. Blocks past the reuse
    // frontier are appended as the sequence commits them.
    std::vector<runtime::prefix_cache::NodeRef> path;
    std::uint64_t path_hash = runtime::prefix_cache::kRootLookupHash;
    // Extra key of every full prompt block (Vision identity), empty for text-only prompts.
    std::vector<std::uint64_t> prompt_extras;
    // Extra key of blocks after the last full prompt block: every Vision item precedes them.
    std::uint64_t trailing_extra = 0;
    std::vector<runtime::prefix_cache::PlannedTap> taps;
    std::size_t next_tap = 0;
    std::vector<runtime::prefix_cache::TapExclusion> exclusions;
    std::vector<HybridPendingTap> pending;
    // A flexible tap was skipped for lack of room: it stays planned at next_tap, so the next chunk
    // boundary takes it (deeper, as flexible taps may move), until one is taken or the prompt ends
    // (after NInfer).
    bool tap_retry = false;
    // Most recent snapshot frontier this sequence reused or captured.
    std::uint32_t last_capture = 0;
    // Deepest snapshot frontier known on this path (reused or created by this sequence).
    std::uint32_t deepest_snapshot = 0;
    // The prompt's length (the bound of the prompt tokens a finish reports as made reusable).
    std::uint32_t prompt_tokens = 0;
    // The snapshot this sequence resumed from (invalid: root). Once the sequence publishes a
    // deeper snapshot, its lineage resumes from that one and this one is superseded.
    runtime::prefix_cache::SnapshotRef resume_snapshot;
    std::uint32_t resume_frontier = 0;
    // The newest Tap (not Boundary) this sequence published. A deeper tap of the same prompt
    // supersedes it: the lineage resumes from the deeper one, and it only serves a request
    // diverging between them. The endpoint does not, since a next turn whose template re-renders
    // the reply resumes from the prompt-end tap.
    runtime::prefix_cache::SnapshotRef tap_snapshot;
    std::uint32_t tap_frontier = 0;
    // The deepest snapshot this sequence resumed from or published, of any kind: what a
    // tool-call hold keeps when the finish publishes no endpoint (a reply too short for one).
    runtime::prefix_cache::SnapshotRef latest_snapshot;
    std::uint32_t latest_frontier = 0;
    // The Host restore this sequence was admitted from (0 without one). Its first prefill pass
    // queues behind the restore's per-layer events; releasing the lane queues behind the whole
    // restore if it may still be landing.
    std::uint64_t restore_ticket = 0;
    bool restore_layers_pending  = false;
    // Without free cache resume, blocks publish only below this frontier: the last chunk-grid
    // position prefill reached (state computed on the grid equals any other request's cold
    // computation of the same prefix). Unbounded otherwise.
    std::uint32_t publish_frontier = std::numeric_limits<std::uint32_t>::max();
    // Its logits went non-finite (set by the commit that discards its row): the release withdraws what it published.
    bool withdraw = false;
    // The Engine's idle pass: it prepares the conversation's next turn and does not move it on, so what it resumed from (the
    // last turn's start, or its reply) stays behind its snapshots until a client's request resumes at one of them.
    bool background = false;
    runtime::prefix_cache::SnapshotRef pass_source; // the same, once a snapshot of the pass keeps it
    runtime::prefix_cache::SnapshotRef source_snapshot; // what it resumed from, whatever has become of it since
};

class ProgramImpl {
public:
    // `offload`: with offloaded experts, the instance's resolved options (null otherwise).
    ProgramImpl(const execution::Parameters&, const SequencePlanImpl&, DeviceContext&,
                const StartupObserver&, const ProgramOffloadOptions* offload = nullptr);
    ~ProgramImpl() noexcept;
    [[nodiscard]] RequestBasePlan plan_request(PreparedPromptData&&,
                                               const runtime::ResolvedExecutionOptions&);
    [[nodiscard]] ScoreResult causal_score(PreparedPromptData&&, std::uint32_t first_target,
                                           const ScoreOptions& options);
    void expect_score(const PreparedPromptData& window, std::uint32_t first_target, const ScoreOptions& options,
                      const PreparedPromptData* next, std::uint32_t next_first, const ScoreOptions* next_options);
    // How a window's beginning compares with another's; without a value where causal_score refuses it.
    [[nodiscard]] std::optional<ScoreWindow> score_window(const PreparedPromptData& prompt, std::uint32_t first_target,
                                                          const ScoreOptions& options) const;
    [[nodiscard]] runtime::ResourceReservation reserve_units(std::span<const ExecutionUnit>);
    void release_units(std::span<const SequenceHandle>) noexcept;
    [[nodiscard]] BindingReservation start_binding(const RequestBasePlan&, runtime::LaneId,
                                                   const SourceCandidate&, ResumeState*,
                                                   ExecutionUnitKind, std::uint32_t);
    [[nodiscard]] bool start_pause(SequenceHandle, runtime::ExecutionTiming*);
    [[nodiscard]] std::uint32_t pause_replay_tokens(SequenceHandle) const noexcept;
    [[nodiscard]] ContextProgress poll_context(runtime::CancellationFlagView);

    [[nodiscard]] bool has_context_transaction() const noexcept {
        return context_transaction_.has_value();
    }

    [[nodiscard]] bool context_blocks(SequenceHandle) const noexcept;
    [[nodiscard]] bool recovery_pending(SequenceHandle) const noexcept;

    [[nodiscard]] PrefillProgress advance_prefill(SequenceHandle, runtime::ExecutionTiming*,
                                                  runtime::TokenMaskProvider*);
    // Program::prefill_may_complete (request_plan.cpp).
    [[nodiscard]] bool prefill_may_complete(SequenceHandle) const;
    // KJ-02 (prefill.cpp): prefill groups, as Program::prefill_joins and Program::advance_prefill_group.
    [[nodiscard]] bool prefill_groups() const noexcept;
    // The lane's next prefill pass when it may join a group: its whole remaining prompt in one pass of the prefill
    // chunk (a pair window around its last exact tap, if any); its width, else none.
    [[nodiscard]] std::optional<std::uint32_t> group_unit(std::uint32_t lane) const;
    [[nodiscard]] bool prefill_joins(std::span<const SequenceHandle> units, SequenceHandle companion) const;
    [[nodiscard]] PrefillGroupProgress advance_prefill_group(std::span<const SequenceHandle>, runtime::ExecutionTiming*,
                                                             runtime::TokenMaskProvider*);
    [[nodiscard]] ReplayProgress advance_replay(SequenceHandle, runtime::ExecutionTiming*);
    [[nodiscard]] PendingBatch decode(std::span<const SequenceHandle>,
                                      std::span<const runtime::RoundBudget>,
                                      runtime::ExecutionTiming*, runtime::TokenMaskProvider*);
    [[nodiscard]] runtime::ExecutionTiming
    append_forced_tokens(std::span<const SequenceHandle>, std::span<const TokenId>, std::uint32_t,
                         std::span<const std::optional<std::uint32_t>>, runtime::ExecutionTiming*);
    [[nodiscard]] CommitResult commit(PendingBatch&&, std::span<const runtime::CommitDecision>,
                                      runtime::CommitObservation, runtime::ExecutionTiming*);
    [[nodiscard]] DiscardResult abort_pending(PendingBatch&&) noexcept;
    [[nodiscard]] FinishResult finish(SequenceHandle) noexcept;
    [[nodiscard]] AbortResult abort(SequenceHandle) noexcept;
    [[nodiscard]] bool recover_after_failure(runtime::RecoveryCause cause) noexcept;
    // The shortage a lane's release met, raised by the next unit where no finish or abort could hand it on.
    void raise_release_error() {
        if (hybrid_release_error_) [[unlikely]] { std::rethrow_exception(std::exchange(hybrid_release_error_, nullptr)); }
    }
    void fail_all_cleanup() noexcept;
    void shutdown_cleanup() noexcept;
    [[nodiscard]] PhysicalUsageSnapshot physical_usage() const noexcept;

    [[nodiscard]] std::vector<SourceCandidate> hybrid_sources(const RequestBasePlan& base,
                                                              const ResumeState* resume);
    [[nodiscard]] bool hybrid_reclaim(runtime::ContextResourceUsage shortage);
    [[nodiscard]] std::optional<std::uint32_t> hybrid_prefetch(const RequestBasePlan& base, bool spare_only);
    [[nodiscard]] std::uint32_t hybrid_prefetch_room() const noexcept;
    // The one answer to how many Device pages the prefix cache can give up for a binding (source
    // choice, the binding's own check and the drain decision all ask it): its evictable blocks now,
    // and with `after_transfers` those only in-flight transfers hold, evictable once they land; less
    // the blocks of `path` the binding would pin.
    [[nodiscard]] std::uint64_t hybrid_cache_room(std::span<const runtime::prefix_cache::NodeRef> path,
                                                  bool after_transfers) const;
    void hybrid_hold_queue(std::span<const RequestBasePlan* const> queue,
                           std::span<const ResumeState* const> resumes);
    // A paused request's ledger: its prompt and generated tokens (through the next input when it was
    // paused while generating).
    [[nodiscard]] static std::span<const TokenId> resume_ledger(const ResumeState& resume) noexcept;
    // Holds what the last finished request's next turn resumes from until `deadline`, after every
    // queued request's source (a tool-call hold).
    void hybrid_hold_continuation(std::chrono::steady_clock::time_point deadline);
    // Whether the queue holds must be recomputed although the queue and the snapshots did not
    // change: a tool-call hold was added, served or expired.
    [[nodiscard]] bool hybrid_holds_stale() const noexcept;
    [[nodiscard]] std::uint64_t hybrid_cache_epoch() const noexcept;
    [[nodiscard]] HybridPrefixCacheStats hybrid_stats() const noexcept;
    void set_hybrid_cost(const runtime::prefix_cache::CacheCostModel& cost);

    void set_hybrid_coalesce_wait_limit(double seconds) noexcept {
        hybrid_coalesce_wait_seconds_ = seconds > 0.0 ? seconds : 0.0;
    }

    [[nodiscard]] runtime::prefix_cache::PersistResult attach_hybrid_cache_file(const std::filesystem::path& path,
                                                                  std::string fingerprint,
                                                                  const StartupObserver& observer);

    [[nodiscard]] std::optional<runtime::prefix_cache::PersistResult> hybrid_shutdown_save() const {
        return hybrid_shutdown_save_;
    }
    [[nodiscard]] std::optional<runtime::prefix_cache::PersistResult> save_hybrid_cache_now(const CancellationView& abandoned);
    [[nodiscard]] MemorySummary memory_summary() const noexcept;
    // RuntimeStats::memory (Program::memory_usage).
    [[nodiscard]] MemoryUsage memory_usage() const noexcept;
    void reset_memory_peaks() noexcept;

    const execution::Parameters& parameters;
    DeviceContext& device;
    const std::uint32_t capacity;
    const std::uint32_t kv_capacity;
    const std::uint32_t max_concurrency;
    const ContextCacheOptions context_cache;
    const std::uint32_t prefill_chunk;
    // The width a staged prefill step may take while no other lane waits to decode
    // (FastPath::IdleWidePrefill): a multiple of prefill_chunk, and prefill_chunk itself when the
    // fast path is off or no wider step fit the memory plan. prefill_hidden, the DFlash prefill
    // features and the prefill workspace are planned at this width.
    const std::uint32_t idle_prefill_width;
    const ExecutionSchedule execution_schedule;
    const std::uint32_t draft_window;
    const std::uint32_t neural_draft_window;
    // Tree verification: the tree widths each batch size may verify and the most
    // root-to-leaf paths a tree row holds. In automatic mode tree_controller picks each
    // all-neural round's width.
    const TreeWidthPlan tree_widths;
    const std::uint32_t draft_tree_paths;
    // MTP with tree families: every round publishes its proposal's ranking scores for the next.
    const bool mtp_tree_rounds;
    std::optional<TreeWidthController> tree_controller;
    // The adaptive-mtp draft-length policy (FastPath::AdaptiveMtp): present when the plan captures
    // a neural MTP family per draft length; each all-neural MTP round then runs the length it picks.
    std::optional<MtpDraftPolicy> mtp_draft_policy;
    // The adaptive-dflash verify-width policy (FastPath::AdaptiveDFlash): present when the plan
    // captures split neural families; each all-neural DFlash round then runs its proposal graph
    // (dflash_propose_graphs, the whole block) and verifies the width the policy picks.
    std::optional<DFlashWidthPolicy> dflash_width_policy;
    DecodeGraphFamily dflash_propose_graphs;
    // adaptive-dflash's batch length: all-neural chain rounds of several rows run the plain
    // batch-only family of this many drafts (0: the policy chooses their width too).
    std::uint32_t dflash_batch_drafts = 0;
    // The last MTP round's start, all-neural draft length (0: not a policy round) and batch size,
    // closing its start-to-start cycle for the policy's round-cost learning.
    struct MtpCostRound {
        std::chrono::steady_clock::time_point start{};
        std::uint32_t drafts = 0;
        std::uint32_t batch  = 0;
    } mtp_cost_round;
    // Confidence-gated MTP extents (ExecutionSchedule::mtp_draft_confidence): each row verifies the
    // prefix of its drafts the policy picks from their drafter probabilities; the last MTP round's
    // start, batch size and verified draft columns close its cycle for the policy's cost fit.
    // On resident targets the policy serves one-row rounds' calibrated extents
    // (ExecutionSchedule::mtp_calibrated_extent), with its prior column cost the configuration's
    // measured verified-draft cost (dflash_width_costs).
    std::optional<MtpConfidencePolicy> mtp_confidence;
    struct MtpConfidenceRound {
        std::chrono::steady_clock::time_point start{};
        std::uint32_t batch   = 0; // 0: none yet
        std::uint32_t columns = 0;
    } mtp_confidence_round;
    // TEMPORARY (INFERNIX_TMP_QWEN35_MTP_DRAFT_LOG): one line per MTP row that held drafts, and the
    // start-to-start cycle of the round before (0 for the first).
    std::unique_ptr<std::ofstream> mtp_draft_log;
    std::chrono::steady_clock::time_point mtp_draft_log_start{};
    double mtp_draft_log_cycle = 0.0;
    const std::uint32_t ngram_draft_window;
    // Rounds of several rows propose copies of at most this many drafts.
    const std::uint32_t ngram_batch_window;
    const std::uint32_t ngram_min_match;
    // N-gram tree rounds' columns (--ngram-tree-nodes; the NgramTree family's width), 0 without them.
    const std::uint32_t ngram_tree_nodes;
    const SpeculativeBackend speculative_backend;
    const KvCacheStorage kv_storage;
    const ProposalHead proposal_head;
    const bool vision_enabled;
    const bool use_cuda_graph;
    const bool causal_scoring;
    // KJ-02: the prefill-groups fast path is selected (SequencePlanImpl::prefill_groups).
    const bool prefill_groups_selected;
    const std::size_t kv_payload_bytes;
    // The persistent arena's parts by use (PersistentLayout::kv_bytes, state_image_bytes, drafter_bytes).
    const std::size_t persistent_kv_bytes;
    const std::size_t persistent_state_image_bytes;
    const std::size_t persistent_drafter_bytes;
    // The device bytes of the speculative drafter's own weights (MTP's or DFlash's), within the weights' arena.
    const std::uint64_t drafter_weight_bytes;
    const std::size_t graph_allowance_bytes;
    // Free Device memory CUDA Graph preparation consumed at startup (instantiate, upload and one
    // launch of every executable), for comparison with graph_allowance_bytes.
    std::size_t graph_measured_bytes = 0;
    const WorkspacePlan workspace_plan;

    // Offloaded experts (the 122B, candidates RF-04): free device memory before the fixed allocations below,
    // which the constructor checks once they are made: memory the driver placed in shared system memory (the
    // Windows sysmem fallback) fails the startup, as Qwen3.8-Flash-Next's Program does. Declared before them.
    std::unique_ptr<VramBudgetSource> spill_source;
    std::optional<SpillGuard> spill_guard;
    DeviceArena persistent;
    DeviceArena workspace_storage;
    WorkspaceArena work;
    // Elastic text KV (PersistentLayout::text_kv_region_bytes; elastic_kv.cpp): the text KV page planes'
    // reserved region, mapped from kv_base_pages up as requests need pages, with memory taken from the
    // expert frames; null when the planes are in the persistent arena. Declared before `decoder`, which
    // points into it.
    std::unique_ptr<runtime::expert_offload::ElasticKv> kv_elastic;
    // Pages the elastic text pool could still back (0 without one).
    [[nodiscard]] std::uint32_t kv_growable_pages() const noexcept;
    // Raises the text pool's backed pages so `need` pages are free, taking the memory from the expert
    // frames (between a prompt's calls, its stream and wide leases go back first if they hold them).
    [[nodiscard]] bool grow_kv(std::uint32_t need);
    // Between requests: lowers the backed pages to the free top (not below the base) and returns the
    // memory to the frames; `evict` (idle for ElasticKv::kIdleShrink) first releases the prefix cache's idle
    // device blocks that have host copies.
    void shrink_kv(bool evict);
    std::unique_ptr<qwen3_5::DecoderState> decoder;
    // Before the KV stores: DFlash Full's page pool must outlive the backend stores' leases into it,
    // also when the constructor unwinds (members are destroyed in reverse order).
    std::optional<DFlashPersistentState> dflash;
    std::unique_ptr<LogicalKVPageStore> text_kv_pages;
    std::unique_ptr<KVAddressSpaceStore> text_kv_addresses;
    std::unique_ptr<LogicalKVPageStore> backend_kv_pages;
    std::unique_ptr<KVAddressSpaceStore> backend_kv_addresses;
    std::unique_ptr<qwen3_5::StateImageDevicePool> state_images;
    std::unique_ptr<StateImageStore> state_store;
    std::optional<GdnReplayRecords> replay_records;
    std::optional<ops::GdnReplayFoldPlan> replay_fold;
    // One view per round-family width below draft_window: rounds of a narrower family verify at
    // their own width for every batch size and record/fold through the dense view of that width.
    std::vector<NarrowReplayView> narrow_replay_views;
    // An artifact with offloaded experts: the Program's experts and their engine (offload.h); null
    // otherwise.
    std::unique_ptr<ProgramOffload> offload;
    std::unique_ptr<WeightsAhead> weights_ahead; // RoundState::weights_ahead
    qwen3_5::RoundState io;
    Tensor prefill_hidden;
    // What a scoring window leaves for the next one: its keys and values in place, and a copy of its state image in a slot of
    // its own (persistent_layout). `score_plan` is expect_score's answer for the next causal_score.
    std::optional<ScoreBeginning> score_beginning;
    std::optional<ScoreBeginning::Plan> score_plan;
    std::optional<StateImageHandle> score_image;
    std::optional<KVAddressSpaceHandle> score_address;
    std::optional<Tensor> score_hidden;
    std::optional<Tensor> score_layer_hidden; // causal scoring: ScoreOptions::prompt_hidden_states
    Tensor sampling_config;
    Tensor grammar_masks_device;
    std::optional<PinnedHostBuffer> grammar_masks_host;
    // The fixed mask each grammar_masks_device slot (row, position) holds, or null (runtime::TokenMaskProvider::fill).
    std::vector<const std::uint32_t*> grammar_held;
    std::optional<DFlashDraftHandoff> dflash_draft_handoff;
    std::array<std::uint64_t, kMaximumConcurrency> grammar_dead_positions{};
    ops::SamplingMask bind_grammar_mask(runtime::TokenMaskProvider*, std::size_t row);
    // The row's end-of-turn exclusion while its thinking is open (runtime::ReasoningBan; none without a provider).
    void bind_reasoning_ban(runtime::TokenMaskProvider*, std::size_t row, ops::SamplingConfig& config) const noexcept;
    ops::SamplingMask fill_grammar_mask(runtime::TokenMaskProvider*, std::size_t row,
                                        std::span<const TokenId> drafts);
    // A prompt step that samples the first output token of a constrained or thinking-open request: writes the
    // lane's sampling config with its grammar mask and reasoning ban. The final pass calls it once its forward is
    // enqueued (PrefillContext::before_first_sample), so a grammar still compiling (PUB-46) overlaps that pass;
    // empty for other steps. Set and cleared by advance_prefill around the step.
    std::function<void()> prefill_first_sample_;
    Tensor token_counts;
    // Per lane: the sampler's non-finite flag (ops::SamplingConfig::nonfinite), written by the
    // round's kernels through the host mapping and read once the round has synchronized.
    PinnedHostBuffer nonfinite_flags{sizeof(std::int32_t) * kMaximumConcurrency};
    [[nodiscard]] std::int32_t* nonfinite_flag(std::uint32_t lane) const noexcept {
        return static_cast<std::int32_t*>(nonfinite_flags.data()) + lane;
    }
    // Packed BF16 KV (--kv-dtype bf16p): one flag per execution table row of the text cache, then of the backend
    // cache, which an append sets when a row has no packed form (PagedKVLayerView::unpackable). Cleared when a request
    // is bound to its rows; a set flag fails the request at its next commit (runtime::PendingRowFailure::UnpackableKv).
    std::optional<PinnedHostBuffer> unpackable_flags;
    void clear_unpackable(const SequenceState& sequence) const noexcept;
    [[nodiscard]] bool take_unpackable(const SequenceState& sequence) const noexcept;
    // Before a lane is released or paused, with the device synchronized: a flag no sampled round has read (the request
    // ends or pauses inside its prompt) marks what the request published for withdrawal. Returns whether it is marked.
    bool withdraw_unpackable(const SequenceState& sequence) noexcept;

    VisionHandoffState vision_handoff;
    std::array<SequenceState, kMaximumConcurrency> sequences;
    // Constrained generation: the host mirror of the device descriptors, how many leading device
    // columns may hold a constraint, and which plan each lane's set columns were written for.
    std::vector<std::int32_t> constraint_descriptors_host_;
    std::size_t constraint_device_columns_ = 0;
    // The host mirror of the device observe lists (staged only for rounds that observe).
    std::vector<std::int32_t> constraint_observe_host_;
    // TokenConstraint::capture_logits: the staged columns whose rows the round copies, and the copies.
    qwen3_5::LogitsCapture logits_capture_;
    std::array<std::uint64_t, kMaximumConcurrency> constraint_bound_serials_{};
    std::uint64_t next_constraint_serial_ = 1;
    std::array<RequestControl, kMaximumConcurrency> requests;
    std::array<std::uint64_t, kMaximumConcurrency> lane_epochs{};

    std::optional<PinnedHostBuffer> round_host;
    // KJ-02: a prefill group's host rows (prefill.cpp advance_prefill_group), where prefill groups may form.
    std::optional<PinnedHostBuffer> group_host;
    std::optional<PinnedHostBuffer> score_logprobs_host;
    TokenId* host_tokens = nullptr;
    std::optional<PinnedHostBuffer> ordinary_host;
    qwen3_5::OrdinaryDecodeIngress* ordinary_host_ingress = nullptr;
    qwen3_5::OrdinaryDecodeEgress* ordinary_host_egress   = nullptr;
    std::optional<PinnedHostBuffer> mtp_host;
    qwen3_5::MtpDecodeIngress* mtp_host_ingress = nullptr;
    qwen3_5::MtpDecodeEgress* mtp_host_egress   = nullptr;
    std::optional<PinnedHostBuffer> dflash_host;
    qwen3_5::DFlashDecodeIngress* dflash_host_ingress          = nullptr;
    qwen3_5::DFlashDecodeEgress* dflash_host_egress            = nullptr;
    qwen3_5::DFlashPrefillIngress* dflash_prefill_host_ingress = nullptr;

    std::size_t workspace_logical_peak_bytes = 0;
    std::size_t vision_handoff_peak_bytes    = 0;

    struct PendingTransaction {
        std::uint64_t id = 0;
        std::array<std::uint32_t, kMaximumConcurrency> lanes{};
        std::array<std::uint64_t, kMaximumConcurrency> epochs{};
        std::size_t size = 0;
    };

    std::optional<PendingTransaction> pending_transaction_;
    std::uint64_t next_transaction_id_ = 1;

    // A binding from a prefix cache source, or a pause.
    struct ContextTransaction {
        ContextOperationKind kind = ContextOperationKind::Bind;
        std::uint32_t lane        = 0;
        std::uint64_t epoch       = 0;
        std::shared_ptr<const RequestBasePlanImpl> base;
        ResumeState* resume = nullptr;
        std::optional<ResumeState> paused;
        std::optional<KVActivationReservation> text_activation;
        std::optional<KVActivationReservation> backend_activation;
        std::optional<StateImageHandle> reserved_state;
        std::uint32_t reuse_frontier   = 0;
        std::uint32_t backend_frontier = 0;
        UnitDemand first_unit;
        UnitDemand reservation_demand;
        std::optional<RecoveryPermit> recovery;
        std::optional<SequenceKVBundle> reserved_kv;
        runtime::ContextOperationCounts operations;
        bool adopted = false;

        // The binding's source: the pinned tree path and snapshot, the forks that share its
        // pages, and the Host restore the source needs.
        struct HybridBinding {
            std::shared_ptr<const HybridQuoteImpl> quote;
            std::vector<runtime::prefix_cache::NodeRef> path;
            // The lookup hash of the path's last block (a paused request's may lie past the prompt).
            std::uint64_t path_hash = runtime::prefix_cache::kRootLookupHash;
            bool snapshot_pinned = false;
            bool state_restored  = false;
            // This binding opened the cache's staged restore batch.
            bool restore_staged = false;
            // The batch land_restore listed for it (0: none): its copies may still be writing the reserved state
            // slot until it lands, so an abort before the lane adopts the binding waits for it.
            std::uint64_t landed_ticket = 0;
            std::optional<KVPagePrefixForkReservation> text_fork;
            std::optional<KVPagePrefixForkReservation> backend_fork;
            std::uint64_t restore_bytes = 0;
        };

        std::optional<HybridBinding> hybrid;
    };

    std::optional<ContextTransaction> context_transaction_;
    CudaEventTimer prefill_gpu_timer_;

    // Captured transfers and external events reference the buffers and events declared above.
    // Families are destroyed first, including when startup throws.
    DecodeGraphFamily ordinary_graphs;
    DecodeGraphFamily stock_graphs; // Ordinary decode with a conditional adapter and no selected rows.
    // Speculative round families in plan order; fixed after construction, so references into it
    // stay valid.
    std::vector<SpeculativeRoundFamily> round_families;

    [[nodiscard]] std::uint32_t initial_mtp_extent(const RequestBasePlanImpl&) const;
    [[nodiscard]] UnitDemand held_extent(const RequestBasePlanImpl&) const;
    // The KV coverage of a staged prefill step of up to `step_tokens` prompt tokens from `cursor`.
    [[nodiscard]] UnitDemand prefill_unit(std::uint32_t prompt, std::uint32_t cursor,
                                          std::uint32_t mtp_extent,
                                          std::uint32_t step_tokens) const;
    // The tokens the lane's next staged prefill step is reserved for: prefill_chunk, or the idle
    // width when idle-wide-prefill is selected and no other lane waits to decode (request_plan.cpp).
    [[nodiscard]] std::uint32_t prefill_step_tokens(const SequenceState&,
                                                    const RequestControl&) const;
    // Whether a lane other than `lane` is generating (Active or Pending): its next decode or
    // control round waits behind any prefill step.
    [[nodiscard]] bool other_lane_generating(std::uint32_t lane) const noexcept;
    // Whether a lane other than `lane` is prefilling (its next pass may stream over the lent ring).
    [[nodiscard]] bool other_lane_prefilling(std::uint32_t lane) const noexcept;
    // Offloaded experts: `lane`'s prompt or replay ended, with or without a pass of its own. The stream's leases, which
    // another lane's prompt may have left lent for it, go back unless one still prefills over them.
    void return_prompt_stream(std::uint32_t lane);
    // Offloaded experts, after a verification round's synchronization (ProgramOffload::end_round):
    // row r committed counts[r] tokens (the longest row advances the round), and its first
    // live_counts[r] columns count as expert uses (empty: counts; a tree round's: every verified
    // column, its accepted path not being a prefix of them).
    void end_offloaded_round(std::span<const std::uint32_t> lanes, std::uint32_t width,
                             std::span<const std::int32_t> counts, std::span<const std::int32_t> live_counts = {});
    [[nodiscard]] UnitDemand next_unit(const SequenceState&, const RequestControl&,
                                       ExecutionUnitKind, std::uint32_t tokens) const;
    void require_unit(std::uint32_t lane, ExecutionUnitKind, std::uint32_t tokens = 0) const;
    void settle_unit(std::uint32_t lane) noexcept;
    [[nodiscard]] bool valid_sequence(SequenceHandle) const noexcept;
    [[nodiscard]] bool valid_pending(const PendingBatch&) const noexcept;
    void abort_context() noexcept;
    void plan_binding_units(ContextTransaction&, const RequestBasePlan&, ResumeState*,
                            ExecutionUnitKind, std::uint32_t);
    void install_binding(ContextTransaction&);
    // LoopCD-Hidden: writes the bound sequence's weight into its lane's entry of io.loop_lane_omega (a no-op without).
    void write_loop_lane(const SequenceState& state);
    // The loop depth of a forward over `lanes` into io.loop_depth: every row's must agree (the Engine groups a round's
    // rows by Program::round_group). Without a loop adapter it does nothing.
    void select_loop_depth(std::span<const std::uint32_t> lanes);
    // A round's forward replays its CUDA Graphs only at the depth they were captured at (the default); a round at
    // another depth runs eagerly.
    [[nodiscard]] bool round_graphs() const noexcept { return use_cuda_graph && io.loop_depth == graph_loop_depth; }
    std::uint32_t graph_loop_depth = 0;
    // The key the Engine groups a round's rows by: the sequence's loop depth.
    [[nodiscard]] std::uint32_t round_group(SequenceHandle handle) const;
    std::array<float, kMaximumConcurrency> loop_lane_omega_host_{};

    // ---- --dynamic-ablation (docs/ablate.md#dynamic-ablation; dynamic_ablation.cpp) ----
    // The sidecar's gate on a generation Program under the option (null otherwise: a scoring Program under it scores
    // on the stock model, its lanes' bytes 0).
    const ablate::Gate* gate_ = nullptr;
    ablate::TurnTokens gate_tokens_{.open = -1, .user = -1, .end = -1, .tool = -1};
    ablate::GateTable gate_table_;
    std::optional<Tensor> gate_probe_;
    std::optional<Tensor> gate_untrimmed_;
    std::optional<PinnedHostBuffer> gate_probe_host_;
    // Each KV table row's byte as the stream last wrote it (io.ablate_lane_on).
    std::array<std::uint8_t, kMaximumConcurrency> ablate_lane_host_{};
    void init_ablation(const SequencePlanImpl& plan);
    // The ends of a templated prompt's user messages, with the decision table's keys.
    [[nodiscard]] std::vector<ablate::GateTurn> gate_turns(const PreparedPromptData& prompt) const;
    // `prompt` keyed for the cut: its blocks, snapshots and trailing extra apart from the stock model's.
    [[nodiscard]] static std::shared_ptr<const PreparedPromptData> cut_prompt(const PreparedPromptData& prompt);
    // The gate a planned request starts with (planning reads the decision table); a cut plan's prompt is keyed for it.
    void ablation_plan(RequestBasePlanImpl& base, const runtime::ResolvedExecutionOptions& options);
    // The plan a binding keys and installs: a resumed request's own (its gate may have cut it since its admission),
    // else the Engine's.
    [[nodiscard]] static std::shared_ptr<const RequestBasePlanImpl> keyed_base(
        std::shared_ptr<const RequestBasePlanImpl> base, const ResumeState* resume) noexcept;
    // The gate a binding admits by: a resumed request's own (its probes may have advanced or cut it), else its plan's.
    [[nodiscard]] static const ablate::RequestGate& keyed_gate(const RequestBasePlanImpl& plan,
                                                               const ResumeState* resume) noexcept;
    // Whether a source at `frontier` serves `prompt`: a marked prompt's is the root or past its first block (a snapshot
    // inside the first block is keyed by its tokens alone, which an unmarked request reads; a marked lane takes and
    // publishes none there).
    [[nodiscard]] static bool short_source_allowed(const PreparedPromptData& prompt, std::uint32_t frontier) noexcept {
        return !prompt.marked() || frontier == 0 || frontier >= runtime::prefix_cache::kBlockTokens;
    }
    // Whether a source at `frontier` serves a request with `gate`: a cut request's as short_source_allowed says; an
    // undecided one's lies at or before its next unread user message's end (its stock pass must compute that column for
    // the probe).
    [[nodiscard]] static bool ablation_source_allowed(const ablate::RequestGate& gate, std::uint32_t frontier) noexcept {
        if (gate.cut() && frontier != 0 && frontier < runtime::prefix_cache::kBlockTokens) { return false; }
        const std::optional<std::uint32_t> limit = gate.limit();
        return !limit || frontier <= *limit;
    }
    // The probe of a prompt pass over [begin, end): the unread user messages' ends inside it, at most kGateProbeColumns
    // (gate_probe_columns_, from `begin`). Returns the frontier the pass must end at to keep within them (after the
    // kGateProbeColumns-th end), or none.
    std::optional<std::uint32_t> ablation_probe(const RequestControl& request, std::uint32_t begin, std::uint32_t end);
    // Reads the probing pass's `n` captured columns into the request's gate (synchronizing the stream); true: it cut.
    bool ablation_read(RequestControl& request, std::size_t n);
    // A probe cut the lane's stock prompt pass: its plan is keyed for the cut and the Engine pauses the lane
    // (PrefillProgress::ablation_restart); its resume binds by the cut keys and prefills the cut prompt from there.
    void ablation_restart(std::uint32_t lane, RequestControl& request, std::uint32_t pass_end);
    std::vector<std::int32_t> gate_probe_columns_;
    std::vector<std::uint8_t> gate_probe_rows_;
    std::vector<std::uint32_t> gate_taps_; // the gate's layers as the forward's taps name them
    std::uint64_t gate_split_passes_ = 0;
    DiagnosticObserver diagnostics_; // Program::set_diagnostics
    // A run-time warning for the Engine's observer, or stderr without one.
    void diagnostic(const std::string& text, DiagnosticLevel level = DiagnosticLevel::Info) const noexcept {
        try {
            if (diagnostics_.callback) {
                diagnostics_.callback(Diagnostic{.level = level, .message = text});
            } else {
                std::fprintf(stderr, "[engine] %s\n", text.c_str());
            }
        } catch (...) {}
    }
    // Writes the bound sequence's cut byte into its KV table row's entry of io.ablate_lane_on (a no-op without).
    void write_ablation_lane(const SequenceState& state, bool cut);
    // The cut call of an eager prompt pass of `lane` (AblateCutCall::None or All by its request's gate).
    [[nodiscard]] execution::AblateCutCall prompt_cut_call(std::uint32_t lane) const noexcept;
    // Whether the lane's prompt calls take a --lora adapter's terms (TextContext::lora_columns).
    [[nodiscard]] bool adapts_prompt(std::uint32_t lane) const noexcept {
        return !parameters.model.options().dynamic_lora || prompt_cut_call(lane) == execution::AblateCutCall::All;
    }
    [[nodiscard]] std::optional<AblationGateDecision> ablation_decision(const RequestControl& request) const;
    [[nodiscard]] std::vector<std::byte> ablation_scores() const;
    void take_ablation_scores(std::span<const std::byte> bytes) noexcept;

    [[nodiscard]] ResumeState complete_pause(ContextTransaction&);
    void install_resume_sampling(SequenceState&, RequestControl&);
    void initialize_prefill(std::uint32_t lane, std::uint32_t base);
    // The images and videos the pass from staged.base on needs: those that end past it.
    static void plan_vision_uses(RequestControl::Prefill& staged);
    void preencode_overlay_vision(execution::VisionPrefillSession&, const PreparedPromptData&,
                                  const VisionPrefillPlan&, std::uint32_t base);
    [[nodiscard]] SequenceHandle sequence_handle(std::uint32_t lane) const noexcept;
    void invalidate_lane(std::uint32_t lane) noexcept;
    [[nodiscard]] SequenceState& active_sequence(std::uint32_t lane);
    [[nodiscard]] const SequenceState& active_sequence(std::uint32_t lane) const;
    void clear_lane(SequenceState&, RequestControl&) noexcept;
    void clear_execution_failure_lanes(std::span<const std::uint32_t>) noexcept;
    void ordered_reset(SequenceState&);
    void refresh_state_views(SequenceState&);
    [[nodiscard]] StateImageSelectors state_selectors(const SequenceState&) const;
    void release_sequence_state(SequenceState&) noexcept;
    void release_sequence_kv(SequenceState&) noexcept;
    void ensure_sequence_kv_mapped(SequenceState&, std::uint32_t main, std::uint32_t backend = 0);
    void trim_sequence_kv(SequenceState&, std::uint32_t main, std::uint32_t backend = 0);
    void commit_sequence_kv(SequenceState&, std::uint32_t main, std::uint32_t backend = 0);
    [[nodiscard]] PagedKVCache* backend_kv_cache() noexcept;
    [[nodiscard]] const PagedKVCache* backend_kv_cache() const noexcept;
    [[nodiscard]] std::uint32_t backend_kv_valid(const SequenceState&) const noexcept;
    // YE-01: the DFlash2 drafter's context window when every drafter layer is local (the 27B's five), so
    // a read of its ring at F needs only positions [F - window, F); 0 for any other drafter.
    [[nodiscard]] std::uint32_t dflash_ring_window() const noexcept {
        if (!is_masked_draft_backend(speculative_backend)) { return 0U; }
        const auto& draft = parameters.model.config().draft;
        if (!draft || (!draft->dflash2 && !draft->dspine) || draft->local_layer_count() != draft->num_hidden_layers ||
            !draft->sliding_window) {
            return 0U;
        }
        return static_cast<std::uint32_t>(*draft->sliding_window);
    }
    // The first position a ring whole at `frontier` holds (its window back from the frontier).
    [[nodiscard]] std::uint32_t dflash_ring_whole_from(std::uint32_t frontier) const noexcept {
        const std::uint32_t window = dflash_ring_window();
        return window != 0 && frontier > window ? frontier - window : 0U;
    }
    // Whether the lane's ring holds every position a read at `frontier` reaches (always without YE-01's
    // skip): a snapshot captured there carries a whole ring.
    [[nodiscard]] bool dflash_ring_whole(const SequenceState& state, std::uint32_t frontier) const noexcept {
        return state.dflash_ring_from <= dflash_ring_whole_from(frontier);
    }
    [[nodiscard]] PagedKVCacheView text_kv_view(const SequenceState&) const;
    [[nodiscard]] PagedKVCacheView mtp_kv_view(const SequenceState&) const;
    [[nodiscard]] PrefillProgress wrap_prefill(std::uint32_t lane, runtime::PrefillStepResult);
    [[nodiscard]] PendingBatch wrap_pending(std::span<const std::uint32_t>,
                                            const runtime::BatchedGeneratedRound&);
    [[nodiscard]] runtime::PrefillStepResult advance_prefill_raw(std::uint32_t,
                                                                 runtime::ExecutionTiming*);
    [[nodiscard]] runtime::ExecutionTiming resolve_prefill_raw(std::uint32_t, bool,
                                                               runtime::ExecutionTiming*);
    [[nodiscard]] runtime::ExecutionTiming
    resolve_pending_raw(std::span<const std::uint32_t>, std::span<const std::uint32_t>,
                        std::span<const std::uint8_t>, std::span<const std::uint8_t>,
                        std::span<const std::optional<std::uint32_t>>, runtime::ExecutionTiming*);
    [[nodiscard]] runtime::BatchedGeneratedRound decode_raw(std::span<const std::uint32_t>,
                                                            std::span<const runtime::RoundBudget>,
                                                            runtime::ExecutionTiming*,
                                                            runtime::TokenMaskProvider*);
    void prepare_graphs();
    void install_sampling(SequenceState& sequence, RequestControl& request,
                          const ops::SamplingConfig& config);
    void set_device_i32(Tensor& tensor, std::int32_t value);
    void copy_tail(SequenceState& sequence, const Tensor& source);
    void copy_round_token();
    void commit_generated_splits(SequenceState& sequence, std::uint32_t base_ledger_frontier,
                                 std::span<const TokenId> accepted_tokens,
                                 std::optional<std::uint32_t> prefix_execution_split_after);
    [[nodiscard]] runtime::ExecutionTiming
    resolve_non_speculative_pending(SequenceState& sequence, RequestControl& request,
                                    std::uint32_t accepted_tokens, bool terminal,
                                    std::optional<std::uint32_t> prefix_execution_split_after,
                                    runtime::ExecutionTiming* failed_timing);
    [[nodiscard]] runtime::PrefillStepResult
    advance_prefill(SequenceState& sequence, RequestControl& request,
                    runtime::ExecutionTiming* failed_timing);
    // Log-probabilities of `tokens` and the unrestricted top token at the position after the
    // final-normalized `hidden`, from the same output-head projection the first token samples.
    // `adapted`: with a --lora adapter's term on the head (adapts_prompt).
    [[nodiscard]] PromptReadout read_prompt_frontier(const Tensor& hidden,
                                                     std::span<const TokenId> tokens, bool adapted);

    // ---- constrained generation (constraint.cpp) ----
    // One row of a round: the lane, its request's compiled constraint (null when
    // unconstrained) and the output step its first logits column samples.
    struct ConstraintRow {
        std::uint32_t lane                 = 0;
        const RequestConstraintPlan* plan  = nullptr;
        std::uint32_t first_step           = 0;
    };
    // Writes the round's descriptors (row-major, `width` columns per row) for every
    // constrain_logits call the round makes, and resets columns an earlier round constrained.
    void stage_constraint_columns(std::span<const ConstraintRow> rows, std::uint32_t width);
    void stage_constraint_observations(std::span<const ConstraintRow> rows, std::uint32_t width);
    void bind_constraint_sets(std::uint32_t lane, const RequestConstraintPlan* plan);
    // After the round completed: the draws of `tokens`, produced by consecutive columns from
    // `first_column` for output steps from `first_step`.
    [[nodiscard]] std::vector<ConstrainedDraw>
    read_constraint_draws(const RequestConstraintPlan& plan, std::uint32_t first_step,
                          std::size_t first_column, std::span<const TokenId> tokens);
    [[nodiscard]] const RequestConstraintPlan* constraint_plan(std::uint32_t lane) const noexcept;
    // The output step the lane's next sampled token is: its generated-token count.
    [[nodiscard]] std::uint32_t constraint_first_step(std::uint32_t lane) const;
    [[nodiscard]] ConstraintRow constraint_row(std::uint32_t lane) const {
        const RequestConstraintPlan* plan = constraint_plan(lane);
        return ConstraintRow{.lane       = lane,
                             .plan       = plan,
                             .first_step = plan != nullptr ? constraint_first_step(lane) : 0U};
    }
    void enqueue_dflash_context_append(std::span<const std::uint32_t> lanes,
                                       std::span<const std::uint32_t> starts,
                                       std::span<const std::uint32_t> counts);
    void validate_licensed_tokens(std::span<const TokenId> tokens) const;
    void mark_workspace_usage(std::size_t phase_bytes) noexcept;
    // ReplaySSM record view and fold plan for a speculative round verified at verify_drafts.
    [[nodiscard]] const GdnReplayRecords* round_replay_records(std::uint32_t verify_drafts) const;
    [[nodiscard]] const ops::GdnReplayFoldPlan& round_replay_fold(std::uint32_t verify_drafts) const;
    // The narrowest family of `kind` that verifies at least `drafts` proposals per row, among the
    // split (adaptive-dflash width) families or the others.
    [[nodiscard]] SpeculativeRoundFamily& round_family(SpeculativeRoundKind kind,
                                                       std::uint32_t drafts = 0, bool split = false);
    [[nodiscard]] std::vector<runtime::speculative::NgramProposer::Match>
    propose_ngram(std::span<const std::uint32_t> lanes,
                  std::span<const runtime::RoundBudget> budgets);
    // A row's copy proposal; a copy replaces the neural proposal only when it offers more than
    // `neural_drafts` drafts or fills the n-gram window.
    [[nodiscard]] runtime::speculative::NgramProposer::Match propose_ngram_one(std::uint32_t lane,
                                                         const runtime::RoundBudget& budget,
                                                         std::uint32_t neural_drafts,
                                                         std::uint32_t window, bool beside_drafter);
    // The drafts a round of batch_rows rows would propose neurally: the drafter's window, or
    // adaptive-dflash's batch length for several rows.
    [[nodiscard]] std::uint32_t ngram_copy_floor(std::uint32_t batch_rows) const noexcept;
    // N-gram trees: the tree of a copy row's sources within `limits`, its round's copy `main` the main
    // chain and every other source the row's index finds a branch where it continues differently; a chain
    // (tree() false) when none does (docs/maintainer/tree-verification.md, "N-gram trees").
    [[nodiscard]] runtime::speculative::NgramTree ngram_tree(std::uint32_t lane, const runtime::speculative::NgramProposer::Match& main,
                                       runtime::speculative::NgramTreeLimits limits) const;
    // The limits of a row's n-gram tree in a round of ngram_tree_nodes columns: its context room and its
    // output budget (a tree may verify no more drafts than the row may still emit, less its bonus) bound
    // its columns and its depth. A depth of 0 leaves the row on its chain.
    [[nodiscard]] runtime::speculative::NgramTreeLimits ngram_tree_limits(std::uint32_t frontier,
                                                    const runtime::RoundBudget& budget) const noexcept;
    // Moves the prepared prompt's ngram index and archive snapshot into an admitted request.
    static void take_ngram_index(RequestControl& request, const RequestBasePlanImpl& base);
    [[nodiscard]] runtime::BatchedGeneratedRound decode_ordinary_batch(
        std::span<const std::uint32_t> lanes, std::span<const runtime::RoundBudget> budgets,
        runtime::ExecutionTiming* failed_timing, runtime::TokenMaskProvider* masks);
    [[nodiscard]] runtime::BatchedGeneratedRound
    decode_mtp_batch(std::span<const std::uint32_t> lanes,
                     std::span<const runtime::RoundBudget> budgets,
                     runtime::ExecutionTiming* failed_timing, runtime::TokenMaskProvider* masks);
    [[nodiscard]] runtime::BatchedGeneratedRound
    decode_dflash_batch(std::span<const std::uint32_t> lanes,
                        std::span<const runtime::RoundBudget> budgets,
                        runtime::ExecutionTiming* failed_timing, runtime::TokenMaskProvider* masks);

    // ---- prefix cache (null when the context cache is disabled) --------------------------------
    std::unique_ptr<HybridPrefixCache> hybrid_;
    std::array<HybridLaneState, kMaximumConcurrency> hybrid_lanes_;
    runtime::prefix_cache::CacheCostModel hybrid_cost_;
    // The prefill terms' measured scale (runtime/engine/context_cache/online_cost.h): hybrid_cost_ stays the
    // Engine's model, and the index ranks and values with it scaled. hybrid_observe_prefill feeds it one finished
    // prompt's prefill time (an artifact without fitted coefficients is otherwise priced as the generic 27B).
    runtime::OnlinePrefillScale hybrid_prefill_scale_;
    double hybrid_applied_prefill_scale_ = 1.0;
    void hybrid_observe_prefill(std::uint32_t lane, std::uint32_t base, std::uint32_t prompt_tokens, double seconds);
    double hybrid_coalesce_wait_seconds_ = 0.0;
    // The last hybrid_sources call deferred its request to an SSD promotion (spec §5.7).
    bool hybrid_source_pending_ = false;
    std::filesystem::path hybrid_file_;
    std::string hybrid_fingerprint_;
    std::optional<runtime::prefix_cache::PersistResult> hybrid_shutdown_save_;

    // ---- RAM pressure (Program::start_ram_resize): the monitor and the engine's diagnostic sink -------------------
    // Declared after the prefix cache and the offloaded experts, so its threads (the monitor and the worker running the
    // tiers' memory jobs) stop first.
    std::unique_ptr<runtime::expert_offload::RamMonitor> ram_;
    std::function<void(const std::string&, DiagnosticLevel)> ram_diagnostic_;
    // The resize under way: a release or a growth, the reading that asked for it, and what each tier gave back or took
    // back so far.
    struct RamResize {
        bool shrinking_experts = false;
        bool release           = false;
        bool trim              = false; // the start's trim (trim_host_tier)
        std::uint64_t asked_at = 0;
        std::uint64_t prefix = 0, experts = 0;
    };
    std::optional<RamResize> ram_resize_;
    std::uint64_t ram_reserve_ = 0;
    bool ram_trim_             = false; // an automatic Host tier trims once after the start
    bool trim_host_tier(HostMemoryWorker& worker);
    // While requests run, the earliest time the next retired expert chunk may be page-locked again (maintain_ram).
    static constexpr std::chrono::seconds kChunkGrowthSpacing{2};
    std::chrono::steady_clock::time_point ram_next_chunk_growth_{};
    // The growth so far of the pieces the monitor asks for one after another (logged once they stop).
    std::uint64_t ram_grown_prefix_ = 0, ram_grown_experts_ = 0;
    // Idle (`idle`) or between rounds while requests run: advances the resize under way and starts the one the monitor
    // finds due, the prefix cache's Host tier first for a release and the offloaded experts' SSD tier first for a
    // growth (Program::maintain_busy).
    void maintain_ram(bool idle);
    void report_ram(bool release, std::uint64_t available, std::uint64_t prefix, std::uint64_t experts);
    // The offloaded experts' SSD tier (null without one), the same when it may resize now (no binding open, the
    // deferred round settled, no prompt stream, and the landed promotions published with none queued), and what the
    // RAM tiers could give back and take back now.
    [[nodiscard]] runtime::expert_offload::HostExpertTier* ram_expert_tier() noexcept;
    [[nodiscard]] runtime::expert_offload::HostExpertTier* quiet_expert_tier();
    // The same when a landed growth may be linked: no binding and no round open (linking only adds empty slots and
    // records, which no promotion, stream or transfer in flight touches).
    [[nodiscard]] runtime::expert_offload::HostExpertTier* closed_expert_tier();
    [[nodiscard]] std::uint64_t ram_shrinkable();
    [[nodiscard]] std::uint64_t ram_growable();
    std::uint64_t hybrid_saved_writes_ = 0; // host_write_bytes at the last save or load
    std::uint64_t hybrid_saves_        = 0; // periodic saves of the attached file that succeeded
    // Entries withdrawn after a non-finite failure that another sequence or a transfer still pinned
    // (spec §7.8): every later lane release retries them.
    runtime::prefix_cache::Withdrawal hybrid_withdrawal_;
    std::exception_ptr hybrid_release_error_; // hybrid_release_lane's shortage, until the Engine has it
    // What the last finished lane's next turn resumes from, for a tool-call hold: its endpoint
    // (an echoing client) and its prompt's last tap (a client re-rendering the reply). Invalid
    // where none was published.
    std::array<runtime::prefix_cache::SnapshotRef, 2> hybrid_finished_sources_{};
    // The snapshot that request resumed from: a hold that names it gives way to the finished request's own.
    runtime::prefix_cache::SnapshotRef hybrid_finished_from_;
    // Tool-call holds: endpoints held after every queued request's source until their deadline,
    // the earliest deadline first.
    struct HybridToolHold {
        std::array<runtime::prefix_cache::SnapshotRef, 2> sources{};
        std::chrono::steady_clock::time_point deadline;
    };
    std::vector<HybridToolHold> hybrid_tool_holds_;
    // Whether the tool-call holds changed since the queue holds were last computed.
    bool hybrid_tool_holds_changed_ = false;
    // The cancellation of the fresh request whose start_binding runs (Program::observe_binding_cancellation): its overlay
    // image encode stops between items once it is requested (RX-1077). Empty outside a binding.
    runtime::CancellationFlagView binding_cancellation_;

    void create_hybrid_prefix_cache(const StartupObserver& observer);
    // Stages a binding: pins the quoted path and snapshot, makes room by evicting unpinned
    // cached blocks, submits the Host restores the source needs and reserves the forks. Returns
    // the remaining shortage when room cannot be made from the cache. Without a prefix cache
    // every source is a root start.
    [[nodiscard]] BindingReservation
    start_hybrid_binding(const RequestBasePlan& base, std::uint32_t lane,
                         const SourceCandidate& candidate, ResumeState* resume,
                         ExecutionUnitKind resume_kind, std::uint32_t resume_tokens);
    // Activates the staged binding: the lane's KV shares the tree's pages, its state is the
    // snapshot image (or a reset), and the lane starts publishing its own blocks and taps.
    void complete_hybrid_binding(ContextTransaction& tx, ContextProgress& out);
    // Returns everything a staged hybrid binding holds. Safe on a partially staged binding.
    void abort_hybrid_binding(ContextTransaction& tx) noexcept;
    // The per-layer events the lane's first prefill pass waits on, consumed by this call; empty
    // once the batch has landed. The view is valid only until the cache's next poll(), which every
    // KV commit runs, so only PrefillContext::take_layer_ready calls it, inside the chunk function.
    [[nodiscard]] std::span<const cudaEvent_t> hybrid_take_restore_layers(std::uint32_t lane);
    // Empties the prefix cache and every Program-side reference into it (a failed round, a full failure).
    void hybrid_reset_cache() noexcept;
    // True when a sibling lane still prefilling a prompt that shares more with this one than the
    // cache offers will publish a snapshot where they diverge soon enough to wait for. Plans that
    // snapshot as an exact tap of the sibling when none is planned near the divergence.
    [[nodiscard]] bool hybrid_await_sibling(const PreparedPromptData& prompt, std::uint32_t reuse);
    // Writes the Host tier to the attached file once every Host write has landed. Called by the
    // shutdown cleanup after the lanes wrote their blocks through.
    void save_hybrid_cache_for_shutdown() noexcept;
    [[nodiscard]] bool hybrid_make_room(std::uint32_t text_pages, std::uint32_t backend_pages);
    // The backend KV frontier restored with a snapshot at `frontier` (MTP trails by one token).
    [[nodiscard]] std::uint32_t hybrid_backend_frontier(std::uint32_t frontier) const noexcept;
    // Inserts every newly committed full block of the lane's sequence into the tree, then
    // publishes the pending taps those blocks complete.
    void hybrid_publish_blocks(SequenceState& sequence);
    // Snapshots the lane's committed state at the prefill frontier `frontier`; a boundary tap is
    // published as SnapshotKind::Boundary. True when it was skipped for lack of room (no Device
    // snapshot slot or state image); a `retry` counts no second skip.
    bool hybrid_capture_tap(SequenceState& sequence, std::uint32_t frontier, bool boundary, bool retry = false);
    // The tap a prefill frontier realizes (hybrid_tap_due): a boundary snapshot, whether a flexible tap is among
    // what it realizes (the last one, which stays planned when the tap finds no room), and whether it is only a
    // retried flexible tap (no second skip is counted).
    struct HybridTapDue {
        bool boundary   = false;
        bool retry_only = false;
        std::optional<std::size_t> last_flexible;
    };
    // Advances the lane's planned taps past the prefill frontier `cursor` and returns the tap due there, unless
    // none is or it may not be taken there (inside an exclusion, at or before the last capture, a flexible one too
    // close to it), which counts a skip. With `apply` false it changes nothing and counts nothing: the answer the
    // call with `apply` would give in the lane's present state.
    [[nodiscard]] std::optional<HybridTapDue> hybrid_tap_due(SequenceState& sequence, std::uint32_t cursor,
                                                             std::uint32_t prompt_tokens, bool apply = true);
    // A due tap that found no room: its last flexible tap stays planned for a later boundary.
    void hybrid_tap_no_room(SequenceState& sequence, const HybridTapDue& due);
    // The room a tap at `frontier` takes before its state is written (QK-02's pair window writes it during the
    // pass): the snapshots it supersedes, a Device snapshot slot and a state image. Nullopt with `no_room` when
    // there is none (a skip is counted unless `retry`).
    [[nodiscard]] std::optional<HybridPendingTap> hybrid_reserve_tap(SequenceState& sequence, std::uint32_t frontier,
                                                                     bool boundary, bool retry, bool& no_room);
    // The reserved image holds the lane's state at its frontier: it is published as a pending tap.
    void hybrid_publish_reserved(SequenceState& sequence, const HybridPendingTap& reserved, bool retry);
    // A reservation whose state was not written: its image and slot are released, its supersessions undone.
    void hybrid_release_reserved(SequenceState& sequence, const HybridPendingTap& reserved);
    // Realizes the planned taps a completed prefill chunk reached.
    void hybrid_after_prefill_chunk(SequenceState& sequence, std::uint32_t cursor,
                                    std::uint32_t prompt_tokens);
    // The tokens a prefill step wider than prefill_chunk may take from `cursor` (at most
    // `tokens`): it ends no later than the chunk boundary where a chunk-wide prefill would
    // realize the lane's next flexible tap, so idle-wide-prefill snapshots where it does.
    [[nodiscard]] std::uint32_t hybrid_wide_step_limit(std::uint32_t lane, std::uint32_t cursor,
                                                       std::uint32_t prompt_tokens,
                                                       std::uint32_t tokens) const;
    // Publishes pending taps whose blocks are committed; a finishing lane hands its own last
    // pages to the remaining ones or drops them.
    void hybrid_publish_pending(SequenceState& sequence, bool finishing);
    // Copies a tail bundle into cache-owned pages; absent when no Device page can be freed.
    [[nodiscard]] std::optional<std::uint32_t> hybrid_copy_tail(const HybridBlockPages& source,
                                                                std::uint32_t columns);
    // Terminal publication: committed blocks and, when useful, an endpoint snapshot whose image
    // moves out of the lane; the snapshot the lane resumed from is superseded once a deeper one
    // exists. The caller then clears the lane. `created` (a publishing lane): the prompt tokens past
    // its resume frontier its snapshots made reusable.
    void hybrid_finish_lane(SequenceState& sequence, bool endpoint,
                            std::optional<std::uint32_t>* created = nullptr) noexcept;
    // The publication of hybrid_finish_lane without the release: returns the snapshot now at the
    // lane's committed frontier (created or an identical existing one), invalid when none was
    // published, for a tool-call hold. `pausing`: the snapshot is the paused request's own resume
    // point (hybrid_publish_pause), taken however close it lies to the lane's deepest snapshot, and
    // its Host image is admitted over any retained snapshot that is not pinned or held.
    [[nodiscard]] runtime::prefix_cache::SnapshotRef
    hybrid_publish_endpoint(SequenceState& sequence, bool endpoint, bool pausing = false) noexcept;
    // A pause's publication (start_pause): where the lane's state is consistent at its committed frontier (a
    // prefill or replay unit's end, a committed decode round), that state becomes a snapshot there, so the resume
    // binding restores it instead of replaying the ledger from the deepest snapshot published before (a request
    // paused again and again replayed its whole generation, or the whole prompt, each time). A DFlash2 drafter's
    // context first takes the last round's accepted tokens, as the next round would. A prefill whose drafter ring
    // is not whole at the frontier (YE-01 skips what no planned read reaches) publishes nothing there.
    void hybrid_publish_pause(SequenceState& sequence, const RequestControl& request);
    // Whether the lane's state is consistent at its committed KV frontier (a prefill or replay
    // unit's end, a committed decode round): where a pause can publish it.
    [[nodiscard]] static bool pause_state_consistent(const SequenceState& sequence,
                                                     const RequestControl& request) noexcept;
    // Whether hybrid_publish_pause can give the drafter's context the last round's accepted tokens (a DFlash2
    // drafter without paged KV of its own, at most a round behind); always without a masked drafter.
    [[nodiscard]] bool pause_context_appendable(const SequenceState& sequence) const noexcept;
    // Whether the lane's DFlash2 ring will be whole at the frontier once the pause appended that context
    // (YE-01 skipped nothing a read reaches); always without a masked drafter.
    [[nodiscard]] bool pause_ring_whole(const SequenceState& sequence) const noexcept;
    // Drops the lane's index pins and pending taps. Safe on any lane state. A lane marked
    // `withdraw` writes nothing through and withdraws what it published (hybrid_withdraw).
    void hybrid_release_lane(std::uint32_t lane) noexcept;
    // After a non-finite failure, once the lane's pins are released: its snapshots' Host writes land,
    // then its blocks and snapshots leave the cache, and the attached cache file is rewritten at its
    // next save (deleted now when a save since the lane's admission may hold them).
    void hybrid_withdraw(HybridLaneState& lane);
    // Supersedes the snapshot the sequence resumed from once it snapshots past it at
    // `frontier`, before the new snapshot takes a slot or slabs (spec §9.2, §9.3). Each returns
    // what it superseded, for hybrid_undo_supersession.
    HybridSuperseded hybrid_supersede_resume(HybridLaneState& lane, std::uint32_t frontier,
                                             std::span<const TokenId> ledger);
    HybridSuperseded hybrid_supersede_tap(HybridLaneState& lane, std::uint32_t frontier);
    // Whether a snapshot may keep the one its lane resumed from beside it (PrefixCacheIndex::keep_behind).
    [[nodiscard]] bool hybrid_keeps_start() const noexcept;
    // After a snapshot of the idle pass: its source stays behind it, unless the Host tier had no room for both (`written`).
    void hybrid_keep_pass_source(HybridLaneState& lane, SequenceState& sequence, runtime::prefix_cache::SnapshotRef snapshot,
                                 bool written);
    // The deeper snapshot was not published (no slot, no image, a dropped tap, a failed
    // publication): what it superseded is the lineage's resume point again, unless the lane has
    // published a deeper snapshot since.
    void hybrid_undo_supersession(HybridLaneState& lane, const HybridSupersession& superseded);
};
} // namespace infernix::models::qwen3_5::detail
