#pragma once

#include "infernix/types/memory.h"
#include "infernix/types/score.h"
#include "infernix/types/stats.h"
#include "core/decode_graph.h"
#include "core/pinned_upload.h"

#include "models/mistral5/execution/trunk.h"
#include "models/mistral5/execution/vision.h"
#include "models/mistral5/program/transactions.h"
#include "models/mistral5/program/state.h"
#include "ops/offloaded_sparse_moe/cpu/miss_service.h"
#include "runtime/expert_offload/elastic_frames.h"
#include "runtime/expert_offload/elastic_kv.h"
#include "runtime/expert_offload/expert_residency.h"
#include "runtime/expert_offload/expert_state.h"
#include "runtime/expert_offload/host_expert_tier.h"
#include "runtime/expert_offload/placement.h"
#include "runtime/expert_offload/prefix_pressure.h"
#include "runtime/expert_offload/route_trace.h"
#include "runtime/prefix_cache/paged_cache.h"
#include "runtime/speculative/copy_pressure.h"
#include "runtime/speculative/ngram_proposer.h"
#include "infernix/ops/gdn_replay.h"

#include <algorithm>

namespace infernix::models::mistral5 {

inline constexpr int kMaxPrefillChunk = 16384;
inline constexpr int kCpuJobs         = 16; // experts of one decode call the CPU serves at most

[[nodiscard]] bool cpu_assist_requested(const EngineOptions& options);
[[nodiscard]] std::uint64_t cpu_channel_bytes();
[[nodiscard]] std::filesystem::path cpu_rate_path(const EngineOptions& options);

struct ExpertTierPlan {
    runtime::expert_offload::HostExpertTier::Options options;
    bool exclusive = false;
};

[[nodiscard]] ExpertTierPlan plan_expert_tier(const runtime::expert_offload::ExpertStore& store,
                                             std::uint64_t pinned, std::uint64_t pageable,
                                             std::uint64_t reserve, bool exclusive);
[[nodiscard]] std::uint64_t fetch_channel_bytes();
[[nodiscard]] std::uint32_t tier_list_slots();

// Short contexts need no query scoring or selection. Longer models
// also capture the sparse path with device positions and validity.
// Every batch at each chain width, then one row at each width whose
// drafts were made before. Those are a copy's, or with `stages` (an
// automatic length) the drafter's, a graph of its own a stage. Its
// other rounds draft one token at most.
// Last the rounds of two requests that copy, one a depth.
inline int decode_graph_count(int lanes, int drafts, int copies, int context, int paths = 0, int tree_drafts = 0,
                              int stages = 0, bool dynamic_lora = false, int pairs = 0) {
    if (stages) {
        copies = std::max(copies, drafts);
        drafts = std::min(drafts, 1);
    }
    const int targets = lanes * std::min(drafts + 1, context - 1) + std::min(copies, context - 2) +
                        std::max(0, paths - 1) * std::min(tree_drafts, context - 2) + pairs;
    return (targets * (dynamic_lora ? 2 : 1) + stages) * (context > 2048 ? 2 : 1);
}

// One final graph runs the two already committed inputs of a thinking
// close with the generated-token replay kernels. Only the short-context
// variant is useful here.
inline bool close_graph(bool automatic, bool gated, int context, int chunk) noexcept {
    // A zero chunk in the memory plan selects an automatic size of at least two.
    return automatic && !gated && context >= 3 && chunk != 1;
}

// Short resumed turns use fixed slots ahead of the final close graph.
inline constexpr int kFirstTapGraph = 20, kLastTapGraph = 40;
inline constexpr int kTapGraphs = kLastTapGraph - kFirstTapGraph + 1;
inline bool tap_graphs(int context, int chunk) noexcept {
    return context > kLastTapGraph && (!chunk || chunk >= kLastTapGraph);
}
inline constexpr int kFirstPromptGraph = 8;
inline constexpr int kLastPromptGraph = 24;
// After the contiguous range, one final shape consumes the last
// token of a request resumed from a pre-final snapshot.
inline constexpr int kPromptGraphs = kLastPromptGraph - kFirstPromptGraph + 2;
inline bool prompt_graphs(int context, int chunk) noexcept {
    return context > kLastPromptGraph && (!chunk || chunk >= kLastPromptGraph);
}

// How many of kPairCopies a round of two requests can copy to.
inline int pair_copy_depths(int lanes, int copies, int context) {
    return lanes < 2 || context <= kMaxDrafts + 2 ? 0 : static_cast<int>(std::ranges::count_if(kPairCopies, [&](int k) { return k <= copies; }));
}

// A chain of automatic length drafts two tokens, and the rest only
// if those look worth it. Returns the drafts made after stage i.
inline int proposal_end(int stage, int drafts) { return !stage ? std::min(2, drafts) : drafts; }
inline int proposal_stages(int drafts) { return drafts > 2 ? 2 : 1; }

inline runtime::expert_offload::ExpertLayout expert_layout(std::uint32_t banks, bool lossless) {
    return {banks, 512, 10, lossless ? 0U : 512U};
}

// Scratch that calls borrow from the expert cache instead of keeping
// it resident: the image encoder's, and that of prompt calls wider than
// kResidentPromptColumns.
struct WorkspaceLoans {
    bool vision = false, prompt = false;
};
inline constexpr int kResidentPromptColumns = 128;
// At this width, pinned banks can copy ahead of the router instead of sharing misses with the CPU.
inline constexpr int kAheadPromptColumns = 1536;
// The widest prompt call on BF16 expert kernels that keeps the exact sums for experts of few of its columns, which the CPU shares
// (PromptExperts::Mixed). A whole chunk of 16,384 took 3 to 5 % longer so (design §16.15).
inline constexpr int kMixedPromptColumns = 14336;
// The mixed sums depend on which tokens share a call, so such calls hold one request's. With more lanes than these, prompts that
// arrive together gain more by sharing calls on the BF16 sums.
inline constexpr int kMixedPromptLanes = 4;
// The widest call of a prompt whose chunk is wider while the expert cache cannot lend the whole chunk's scratch.
inline constexpr int kFallbackPromptColumns = 4096;

namespace testing {
// False refuses every prompt loan, as a cache pinned by other work
// would. Prompts then run in calls the resident scratch holds.
void set_prompt_loans(bool available);
// Every offered tree runs, whatever it costs.
void set_always_trees(bool always);
// A round of one request verifies all its copy holds, whatever the experts' misses and the measured times say.
void set_long_copies(bool always);
// Prompt calls that took their snapshot inside them (Program::tail_tap).
[[nodiscard]] std::uint64_t snapshots_inside_calls() noexcept;
}

struct ProgramLayout {
    StateLayout state;
    // Pages backed at the start when the KV grows out of the expert frames. The pages past them are expert frames until a request
    // needs them, and grow a prompt at a time.
    std::uint32_t kv_base_pages = 0;
    // Device bytes held at the start, backed pages included.
    [[nodiscard]] std::size_t device_bytes() const;
    LayoutRegion main, experts, staging;
    bool shared_staging = false; // the end of `experts`
    LayoutRegion vision_window; // aliases main + expert scratch between rounds
    std::size_t vision_required = 0;
    // The widest call main and experts hold, and the loan of one chunk
    // with its smaller pair of staging buffers (0: every call fits).
    int resident_columns = 0;
    std::size_t prompt_required = 0;
    // A narrower call and its loan, for when the cache cannot lend that much (0: the chunk is no wider).
    int fallback_columns = 0;
    std::size_t fallback_required = 0;
    // Two successive chunks of a lone request's prompt in one call, so
    // both read one copy of each layer's experts, and that call's loan
    // (0: one chunk a call).
    int pair_columns = 0;
    std::size_t pair_required = 0;
    int prompt_step() const noexcept { return std::max(chunk, pair_columns); }
    // The longest call of one prompt: no pair reads images (Program::pair_limit).
    int prompt_step(bool media) const noexcept { return media ? chunk : prompt_step(); }
    TensorRegion ids, positions, every_key, pages, missing, hidden, logits, readout, invalid;
    TensorRegion logprobs, top_ids, top_values, candidates, candidate_values;
    LayoutRegion kept_state; // scoring: the recurrent state after a window's first tokens
    LayoutRegion exchange;   // ops::latent_front's between decode calls (empty: none)
    TensorRegion rows, slots, locations, append, configs, sampled, counts, masks, nonfinite;
    TensorRegion read_ids, read_count, read_work, read_record; // ops::readout_logits of a prompt's column
    TensorRegion head_ranks, head_slack, head_masks; // ops::certified_head_logits' of a round's columns
    TensorRegion packed_failures;
    LayoutRegion sample;
    LayoutRegion capture_stage; // one lane's snapshot image, on its way to the Host
    LayoutRegion tail_state;    // one lane's recurrent state behind a snapshot that a prompt call takes inside it
    TensorRegion draft_ids, carry, previous, embeddings, draft_hidden, winners, acceptance, counts_copy;
    TensorRegion confidence; // of one row's drafts, a column each
    TensorRegion support;    // rows the screened head kept for each sampled column
    TensorRegion leads;      // the top row of each screened column, for a row whose ban is active
    bool dynamic_ablation = false;
    TensorRegion cut_switch;
    TensorRegion draft_candidates, draft_q;
    bool sampled_drafts = false;
    float draft_min_p = 0.0F;
    TensorRegion image_cells;
    GdnReplayRecordLayout replay;
    // free-cache-resume: generated state is cached and resumed too.
    bool free_resume = false;
    bool prefill_groups = false;
    // Drafts of a verification: the MTP chain's in any batch, and a
    // copy's from the history in a batch of one.
    int drafts = 0, copies = 0;
    bool mtp = false;
    // Each round of one request verifies the prefix of its `drafts`
    // that their confidence makes worthwhile (--draft-tokens auto).
    bool auto_drafts = false;
    // Several requests verify this many (measured, design 16.10).
    int batch_drafts(int rows) const noexcept {
        return !auto_drafts || rows < 2 ? drafts : rows <= 4 ? std::min(drafts, 1) : 0;
    }
    // The longest round that drafts inside its own graph.
    int chain_drafts() const noexcept { return auto_drafts ? std::min(drafts, 1) : drafts; }
    int stages() const noexcept { return auto_drafts ? proposal_stages(drafts) : 0; }
    bool captures_close() const noexcept { return close_graph(auto_drafts, dynamic_ablation, context, chunk); }
    // The longest round of one row whose drafts were made before it.
    int ready_drafts() const noexcept { return auto_drafts ? std::max(copies, drafts) : copies; }
    std::uint32_t copy_match = 0;
    // The depths at which two requests' copies are verified in one round.
    std::span<const int> pair_copies() const noexcept {
        return std::span(kPairCopies).first(static_cast<std::size_t>(generation ? pair_copy_depths(lanes, copies, context) : 0));
    }
    int pair_drafts() const noexcept { return pair_copies().empty() ? 0 : pair_copies().back(); }
    int window() const noexcept { return std::max(drafts, copies); }
    // Trees: the most paths (0: none), the columns of each kind's tree
    // and the drafts of its longest path.
    int paths = 0, copy_nodes = 0, draft_nodes = 0;
    int tree_drafts() const noexcept { return std::max(copy_nodes ? std::min(copies, kMaxDrafts) : 0, draft_nodes ? drafts : 0); }
    int batch_rows() const noexcept { return std::max(lanes, paths); }
    // Side paths write pages of their own, two at most for each.
    int shadow_pages() const noexcept { return 2 * std::max(0, paths - 1); }
    [[nodiscard]] std::uint32_t kv_pages() const noexcept {
        return state.spec.main_pages - static_cast<std::uint32_t>(shadow_pages());
    }
    TensorRegion path_slots, runner_ids, runner_scores;
    // With a windowed KV storage: the exact rows a tree's paths keep to themselves, a sparse layer's
    // block every held_bytes (core/kv_window_rows.h).
    LayoutRegion held;
    std::size_t held_bytes = 0;
    // The words a round's results take at the front of Program::results_.
    int result_words() const noexcept { return 2 * (decode_columns() + batch_rows()) + 4 * kMaxDrafts; }
    int decode_columns() const noexcept {
        return std::max({lanes * (drafts + 1), copies + 1, paths * (tree_drafts() + 1), 2 * (pair_drafts() + 1)});
    }
    int lanes = 1, pages_per_lane = 0;
    bool generation = false;
    int tail_skip_rank = 0;
    PromptExperts prompt_experts = PromptExperts::A16;
    int exact_prompt_columns = kAheadPromptColumns - 1; // the widest call whose every expert keeps the exact sums where the CPU shares it
    int shared_prompt_columns = kAheadPromptColumns - 1; // the widest call it may share
    // The experts' arithmetic of a prompt call of n columns where the CPU shares calls of up to `shared` columns. It computes on
    // 16-bit activations exactly, as the GPU does for the experts it may take, so an expert's outputs do not depend on where it was.
    [[nodiscard]] PromptExperts prompt_route(int n, int shared) const noexcept {
        if (prompt_experts != PromptExperts::Bf16 || n > shared) { return prompt_experts; }
        return n > exact_prompt_columns ? PromptExperts::Mixed : PromptExperts::A16;
    }
    // Scoring whose calls of more than 128 columns take the arithmetic of a prompt's (mxfp4-bf16-short-prompt). An expert's sums then
    // depend on how many of the call's columns take it, so every window is computed whole. Otherwise scoring runs one arithmetic.
    bool mixed_scoring = false;
    bool bf16_prompt_mma = false;
    bool q8_dual_int8 = false;
    std::size_t bytes = 0;
    int chunk = 0, context = 0, staging_slots = 0;
    int columns() const noexcept { return std::max(prompt_step(), decode_columns()); }
    std::size_t prefix_image_bytes() const noexcept;
};

// The scratch of one prompt call with its draft history, and a loan that
// holds both arenas. Two staging buffers of half these slots each follow.
inline constexpr std::size_t kPromptStagingSlots = 128;
// The [3072, columns] BF16 rows a wide prompt call keeps in its loan:
// trunk output, history predecessors, text embeddings.
enum class PromptRows : int { Hidden, Previous, Embeddings, Count };
[[nodiscard]] constexpr std::size_t prompt_rows_bytes(int columns) noexcept {
    return static_cast<std::size_t>(PromptRows::Count) * ((3072ULL * 2 * columns + 255) / 256 * 256);
}
[[nodiscard]] TrunkWorkspace prompt_workspace_bytes(const TextTrunk& trunk, int columns, int context,
                                                    KvCacheStorage storage, PromptExperts prompt, bool bf16_prompt_mma,
                                                    bool q8_dual_int8, int widest_segment = 0);
[[nodiscard]] std::size_t prompt_loan_bytes(const TrunkWorkspace& need) noexcept;
[[nodiscard]] ProgramLayout plan_program(const TextTrunk& trunk, const EngineOptions& options,
                                         std::uint32_t physical_pages, WorkspaceLoans loans = {},
                                         bool elastic_pages = false);

// One Program per Engine. Scoring and generation share native forward storage.
class Program {
public:
    Program(const TextTrunk& trunk, ProgramLayout plan, DeviceContext& device);
    void start_cache(std::uint32_t frames, VramBudgetSource& vram, runtime::expert_offload::GrowthLimit limit);
    void start_expert_history(const EngineOptions& options, std::string identity,
                              const ExpertTierPlan* tier = nullptr, LoadSummary* load = nullptr);
    void start_graphs(VramBudgetSource& vram, std::uint64_t allowance);
    // After the graphs: the frames follow free VRAM from here on. Keeps
    // enough of them to lend the image encoder its workspace.
    void start_elastic(std::unique_ptr<VramBudgetSource> vram, std::optional<std::uint64_t> headroom);
    void start_prefix(const ContextCacheOptions& options);
    void start_prefix_pressure(const EngineOptions& options, bool automatic);
    runtime::prefix_cache::PersistResult attach_prefix_file(const std::filesystem::path& path,
        std::string fingerprint, const StartupObserver& observer);
    const auto& prefix_shutdown_save() const noexcept { return ledger_.shutdown_save(); }
    [[nodiscard]] MemorySummary memory_summary() const;
    void reset_memory_peaks() noexcept;
    [[nodiscard]] ScoreResult causal_score(PreparedPrompt&& prompt, std::uint32_t first, const ScoreOptions& options);
    // Before causal_score(window): the window that waits behind it, or null. Its shared beginning is then kept while
    // `window` is computed. causal_score compares the token ids again before it reuses anything.
    void expect_score(const PreparedPrompt& window, std::uint32_t, const ScoreOptions&, const PreparedPrompt* next, std::uint32_t next_first,
                      const ScoreOptions* next_options);

    [[nodiscard]] RequestBasePlan plan_request(PreparedPrompt&&, const runtime::ResolvedExecutionOptions&);
    [[nodiscard]] BindingReservation start_binding(const RequestBasePlan&, runtime::LaneId, const SourceCandidate&,
                                                  ResumeState*, ExecutionUnitKind, std::uint32_t);
    [[nodiscard]] ContextProgress poll_context(runtime::CancellationFlagView);
    bool has_context_transaction() const noexcept { return binding_.has_value() || pause_.has_value(); }
    bool context_blocks(SequenceHandle s) const noexcept {
        return (pause_ && *pause_ == s) || (valid(s) && lanes_[s.lane].restart);
    }
    [[nodiscard]] runtime::ResourceReservation reserve_units(std::span<const ExecutionUnit>,
                                                            runtime::ReserveMode = runtime::ReserveMode::Reclaim);
    void release_units(std::span<const SequenceHandle>) noexcept {}
    bool recovery_pending(SequenceHandle) const noexcept { return false; }
    std::uint32_t pause_replay_tokens(SequenceHandle s) const noexcept;
    bool start_pause(SequenceHandle, runtime::ExecutionTiming* = nullptr);
    ReplayProgress advance_replay(SequenceHandle, runtime::ExecutionTiming* = nullptr);
    // Whether the lane's next unit may complete its prompt (runtime/contract/program.h).
    [[nodiscard]] bool prefill_may_complete(SequenceHandle s) const noexcept;
    // No prompt keeps another lane's out (runtime/contract/program.h).
    [[nodiscard]] bool prefill_excludes(SequenceHandle) const noexcept { return false; }
    // Whether `companion`'s remaining prompt may join the units' last
    // prompt call, and that call (prefill_group.cpp).
    [[nodiscard]] bool prefill_joins(std::span<const SequenceHandle> units, SequenceHandle companion) const;
    PrefillGroupProgress advance_prefill_group(std::span<const SequenceHandle> rows, runtime::ExecutionTiming*,
                                               runtime::TokenMaskProvider* masks);
    PrefillProgress advance_prefill(SequenceHandle, runtime::ExecutionTiming* = nullptr,
                                    runtime::TokenMaskProvider* = nullptr);
    PendingBatch decode(std::span<const SequenceHandle>, std::span<const runtime::RoundBudget>,
                        runtime::ExecutionTiming* = nullptr, runtime::TokenMaskProvider* = nullptr);
    runtime::ExecutionTiming append_forced_tokens(std::span<const SequenceHandle>, std::span<const TokenId>,
        std::uint32_t, std::span<const std::optional<std::uint32_t>>, runtime::ExecutionTiming* = nullptr);
    CommitResult commit(PendingBatch&&, std::span<const runtime::CommitDecision>, runtime::CommitObservation,
                        runtime::ExecutionTiming* = nullptr);
    DiscardResult abort_pending(PendingBatch&&) noexcept;
    FinishResult finish(SequenceHandle) noexcept;
    FinishResult abort(SequenceHandle s) noexcept { return finish(s); }
    void fail_all_cleanup() noexcept;
    bool recover_after_failure(runtime::RecoveryCause cause) noexcept;
    void shutdown_cleanup() noexcept;

    [[nodiscard]] MemoryUsage memory_usage() const noexcept;
    [[nodiscard]] PhysicalUsage physical_usage() const noexcept;
    std::vector<SourceCandidate> hybrid_sources(const RequestBasePlan&, const ResumeState*);
    bool hybrid_reclaim(runtime::ContextResourceUsage);
    bool hybrid_poll_storage();
    bool hybrid_source_pending() const noexcept { return waiting_for_ssd_; }
    // The longest wait for another lane's prompt to reach the point where a request parts from it (0: none).
    void set_coalesce_wait(double seconds) noexcept { coalesce_wait_ = seconds; }
    bool hybrid_storage_due() const noexcept { return prefix_ && prefix_->ssd_due(); }
    std::optional<std::chrono::steady_clock::time_point> hybrid_storage_retry_at() const {
        return prefix_ ? prefix_->ssd_retry_at() : std::nullopt;
    }
    std::optional<runtime::prefix_cache::PersistResult> save_prefix_cache_now(const CancellationView& abandoned);
    std::uint32_t hybrid_resume_grid() const noexcept { return 1; }
    std::optional<ExpertCacheTotals> expert_cache_totals() const noexcept;
    CacheStats hybrid_stats() const noexcept;
    // A waiting request's Host-only blocks go to spare pages while it
    // waits: the blocks started, or nothing while a batch is landing.
    std::optional<std::uint32_t> hybrid_prefetch(const RequestBasePlan& base, bool spare_only);
    std::uint32_t hybrid_prefetch_room() const noexcept { return prefix_ ? prefix_->prefetch_room() : 0; }
    std::uint64_t hybrid_cache_epoch() const noexcept { return prefix_ ? prefix_->index().hold_revision() : 0; }
    bool hybrid_holds_stale() const noexcept { return prefix_ && tool_holds_.stale(*prefix_); }
    void hybrid_hold_queue(std::span<const RequestBasePlan* const>, std::span<const ResumeState* const>);
    // Keeps what the turn after the last finished request resumes from,
    // ranked behind every queued request, until `deadline`.
    void hybrid_hold_continuation(std::chrono::steady_clock::time_point deadline) noexcept {
        if (prefix_) { tool_holds_.place(*prefix_, deadline); }
    }
    void maintain() {
        hybrid_poll_storage();
        if (pressure_) { pressure_->maintain(true); }
        follow_vram(true);
        save_expert_state(false);
    }
    void maintain_busy() {
        // The Engine calls hybrid_poll_storage immediately after
        // maintenance. Only that call may consume a promotion's
        // completion and request a new admission scan.
        if (pressure_) { pressure_->maintain(false); }
        follow_vram(false);
    }
    void set_maintenance_waker(std::function<void()> wake) {
        if (pressure_) { pressure_->set_waker(wake); }
        if (elastic_) { elastic_->set_waker(wake); }
        if (prefix_ && prefix_->ssd()) {
            prefix_->ssd()->set_waker(std::move(wake));
            prefix_->ssd()->set_report([this](DiagnosticLevel level, const std::string& line) { expert_diagnostic(level, line); });
        }
    }
    std::uint64_t engine_thread_cpus() const noexcept { return 0; }

private:
    std::vector<std::uint32_t> start_tier(const ExpertTierPlan& plan,
        const runtime::expert_offload::expert_cache::SavedState* seed);
    void finish_tier(std::span<const std::uint32_t> order, LoadSummary& load);
    void close_tier_round() noexcept;
    void start_expert_status();
    void follow_vram(bool idle);
    // Whether frames may move now: no open commit, route or tier round.
    [[nodiscard]] bool frames_quiet() const noexcept;
    [[nodiscard]] bool grow_pages(std::uint32_t pages);
    [[nodiscard]] std::uint64_t host_expert_bytes() const noexcept;
    [[nodiscard]] std::uint64_t channel_staging() const noexcept;
    void start_cpu_assist(const EngineOptions& options, const std::string& identity);
    void check_expert_status() const;
    Lane& lane(SequenceHandle);
    bool valid(SequenceHandle) const noexcept;
    void reset_lane(int index);
    // `paused`: the request pauses, and its record of what it published goes there.
    void release_prefix(Lane& lane, runtime::paged_prefix::CacheLedger::Paused* paused = nullptr) noexcept;
    // Whether requests may use the cache now. One whose bookkeeping failed
    // is rebuilt empty here once no lane maps its pages.
    bool cache_usable() noexcept;
    void restore_prefix(Lane& lane, std::uint32_t slot, const SourceCandidate& source, bool resumed);
    // The cached prefixes a binding can start from, undecided or uncached
    // requests excluded. A resume restores up to its paused frontier.
    // One whose blocks are still landing counts: it needs them anyway.
    [[nodiscard]] runtime::prefix_cache::MatchResult usable_prefixes(const RequestBasePlan& base,
                                                                    const ResumeState* resume);
    // The first frontier no source of it may reach.
    [[nodiscard]] std::uint32_t source_limit(const RequestBasePlan& base, const ResumeState* resume) const;
    // The next tap, using the image in slot (possibly a spare holding a midpoint).
    void capture_prefix(Lane& lane, std::uint32_t slot);
    // free-cache-resume: the state after its generated tokens, when that
    // is at least `gain` tokens past what is cached.
    [[nodiscard]] bool captures_generated(const Lane& lane, std::uint32_t gain) const noexcept;
    void capture_generated(Lane& lane, std::uint32_t slot, std::uint32_t gain, bool pausing = false);
    // Whether the Host store took it.
    bool capture_state(Lane& lane, std::uint32_t slot, runtime::prefix_cache::SnapshotKind kind, bool pausing = false);
    void switch_cut(std::uint32_t slot, bool cut);
    bool probe_gate(SequenceHandle s);
    [[nodiscard]] std::vector<std::byte> gate_scores() const;
    bool make_room(std::uint32_t pages);
    static std::uint32_t pages_through(std::uint32_t end) noexcept {
        return (end + kPagedKVPageSize - 1) / kPagedKVPageSize;
    }
    // The widest prompt call now: a chunk, or the fallback's or the resident columns while
    // the expert cache cannot lend a chunk's scratch.
    int prompt_limit() const noexcept;
    // The columns of a paired prompt call of this request, 0 when it cannot make one now.
    int pair_limit(const Lane& l) const noexcept;
    // The tokens the lane's next prompt call computes: what the expert cache lends room for now, cut behind a gate's probe or
    // at an exact tap.
    std::uint32_t next_prompt_call(const Lane& l) const noexcept;
    // The next turn resumes at a prompt's last token but one. The tokens up to that snapshot, where the last token runs in their
    // call too, with the arithmetic of a call of its own; run() takes the snapshot between them. 0: two calls.
    [[nodiscard]] std::uint32_t tail_tap(const Lane& l) const noexcept;
    // Whether prompts have a route of their own. Generated tokens fed again then run the exact one, in a
    // workspace planned for narrow calls (plan_program), and one call holds generated_limit() of them.
    bool prompt_route() const noexcept;
    int generated_limit() const noexcept;
    void run(std::span<const SequenceHandle> rows, int width, bool decode, bool head, bool verify = false,
             runtime::TokenMaskProvider* masks = nullptr, bool copied = false,
                 const DraftPaths* paths = nullptr, std::span<const PinnedUpload> beside = {}, int tap = 0);
    std::span<GdpState> prompt_state(int slot, std::span<GdpState> views);
    std::span<GdpState> tail_views(std::span<GdpState> before, std::span<GdpState> storage);
    bool captures_taps() const noexcept {
        return plan_.captures_close() && plan_.tail_state.bytes && plan_.free_resume &&
               tap_graphs(plan_.context, plan_.chunk);
    }
    int adjacent_boundary(const Lane& l, int first) const noexcept;
    int pair_boundaries(Lane& l, int first) noexcept;
    [[nodiscard]] bool shares_boundaries(SequenceHandle s) const noexcept;
    void run_boundaries(SequenceHandle s, int first, int second, int spare);
    // Execute a mapped call. Segments are consecutive chunks of one lane or one independent prompt unit per lane.
    void run_mapped(std::span<const SequenceHandle> rows, const SparseMqaCall& sparse, std::span<GdpState> recurrent,
                    std::span<const TrunkCall::Segment> segments, Tensor embedded, bool decode, bool head,
                    runtime::TokenMaskProvider* masks, bool copied, const DraftPaths* paths, Tensor midpoint_carry = {},
                    std::span<const GdpState> behind = {}); // behind a snapshot between two segments (tail_tap)
    void forward_body(const SparseMqaCall& sparse, std::span<GdpState> recurrent,
                      bool decode, bool head, int landing_slots, Tensor embedded = {}, DeviceSpan borrowed = {},
                      bool probe = false, bool prompt_math = false, bool copied = false,
                      std::span<const TrunkCall::Segment> segments = {}, bool tree = false, bool selected = false, bool stock_decode = false);
    Tensor image_input(SequenceHandle s, const Tensor& ids);
    struct ImageEncoder; // what a lane's EncodedRuns takes of the tower
    using ImageSlice = EncodedRuns<PromptImage>::Slice;
    [[nodiscard]] static std::vector<ImageSlice> image_slices(const std::vector<PromptImage>& images, int first, int end);
    [[nodiscard]] Tensor image_store(std::uint32_t slot);
    // The next step of the lane's image, or all the rest of it; whether it is whole.
    [[nodiscard]] bool encode_image(std::uint32_t slot, bool whole);
    // An image's encode takes the stream every lane's rounds run on. While another lane writes, the images of a lane's next
    // prompt call of `count` tokens are therefore encoded ahead of it, a step a unit. True: a step ran, the unit's whole
    // work; false: the call may run.
    [[nodiscard]] bool encode_ahead(SequenceHandle s, std::uint32_t count);
    DecodeGraphExecutable& graph(int batch, int width, int bound, bool copied = false, bool tree = false, bool stock = false);
    // `row` and `column` place a grouped prompt's maps beside the others'.
    // `beside`: up to five uploads of the caller's, taken in the same launch.
    SparseMqaCall page_call(std::span<const SequenceHandle> rows, int shift, int width, bool verify = false,
                            int row = 0, int column = 0, std::span<const PinnedUpload> beside = {}, bool staged = false);
    // The next prompt unit up to its own tap or end, or 0 when it must run alone.
    [[nodiscard]] int group_unit(SequenceHandle s) const noexcept;
    // With `runners` each step keeps its four best tokens and scores.
    // One row can draft just tokens [from, to) of its chain.
    int propose(const SparseMqaCall& target, bool runners = false, int from = 0, int to = 0);
    SparseMqaCall draft_call(std::span<const SequenceHandle> rows, int shift, int width);
    // The first `n` columns of one of those rows, lent or resident.
    [[nodiscard]] Tensor prompt_rows(PromptRows which, int n) const;
    DeviceSpan lent_rows_;
    // `at`: the first column's position after the lane's processed tokens (a pair's second chunk).
    void record_history(SequenceHandle s, int offset, int width, bool first_ready = false, Tensor embedded = {}, int at = 0);
    // Its graphs' body: the pairs of columns 1 to width - 1 of the only lane's round, and its carry.
    void store_pairs(const SparseMqaCall& pairs, int width, int offset);
    // Drafts one row and reads their confidence: the drafts to verify.
    int propose_ahead(SequenceHandle s, int drafts, std::span<const PinnedUpload> inputs);
    // The drafts a row can verify this round, or nothing when its
    // draw needs the ordinary route.
    std::optional<int> draft_extent(const Lane& l, std::uint32_t remaining, std::size_t row,
                                    const runtime::TokenMaskProvider* masks) const;
    // `copied` replaces the MTP proposals of one row, or of two: each
    // row's own, `extents` long. `ahead`: one row drafts first and
    // verifies what propose_ahead chose.
    PendingBatch speculate(std::span<const SequenceHandle> rows, std::span<const int> extents, int drafts,
                           runtime::TokenMaskProvider* provider, std::span<const std::span<const TokenId>> copied = {},
                           const DraftPaths* paths = nullptr, bool ahead = false);
    void index_copies(std::uint32_t slot, std::size_t end);
    // The continuation of the lane's longest earlier match, or nothing.
    runtime::speculative::NgramMatch find_copy(SequenceHandle s, std::uint32_t remaining);
    // The drafts a round can write behind the lane's pending token: in its pages and the context.
    [[nodiscard]] int draft_room(const Lane& l) const noexcept;
    // Tree rounds (trees.cpp). Each choice returns no paths when the
    // chain is expected to be faster.
    [[nodiscard]] bool identity_drafts() const noexcept { return plan_.lanes == 1 && !prefix_ && !plan_.paths; }
    DraftPaths copy_tree(SequenceHandle s, const runtime::speculative::NgramMatch& copy, int chain,
                         std::uint32_t remaining, const runtime::TokenMaskProvider* masks);
    DraftPaths draft_tree(SequenceHandle s, int drafts, const runtime::TokenMaskProvider* masks);
    SparseMqaCall path_call(SequenceHandle s, const DraftPaths& paths);
    PagedKVWindowView held_rows(std::size_t layer, int width, int paths);
    void commit_path(SequenceHandle s, const PendingBatch& batch, int accepted);
    void trace_draw(ConstrainedDraw& draw, const TokenConstraint& constraint, std::size_t step,
                    const float* logits);
    PendingBatch draw(std::span<const SequenceHandle> rows, bool decode, runtime::TokenMaskProvider* masks,
                      PromptReadout* readout = nullptr);
    void sync();
    // `goes_on`: a prompt call whose prompt has another call to come. Its snapshot is taken first (capture_prefix): the copies
    // this starts hold the copy engine for tens of ms.
    void settle_experts(std::span<const std::uint8_t> live = {}, bool goes_on = false);
    // Whether a prompt under way has a call to come that runs on frames the expert cache lends (run_mapped).
    [[nodiscard]] bool borrows_next() const noexcept;
    void save_expert_state(bool shutdown) noexcept;
    // Forgets the CPU rate this start took when the run contradicts it (placement.h cpu_rate_doubted), once.
    void doubt_cpu_rate() noexcept;
    runtime::expert_offload::KeptCpuRate kept_cpu_rate_;
    void expert_diagnostic(DiagnosticLevel level, const std::string& message) const noexcept;
    void count(int lane, std::span<const TokenId> tokens);
    // A resumed lane's counts, from its ledger.
    void recount(int lane);

    std::uint64_t epoch_ = 0, serial_ = 0, pending_ = 0;
    std::optional<SequenceHandle> binding_, pause_;
    std::array<SequenceHandle, kMaxLanes> current_{};
    std::array<ConstrainedDraw, kMaxVerifyColumns> draws_;
    std::vector<std::uint32_t> masks_;
    std::vector<float> host_logits_;
    std::uint64_t wait_ns_ = 0;
    const TextTrunk& model_;
    ProgramLayout plan_;
    DeviceContext& device_;
    DeviceBuffer arena_;
    DeviceSpan backing_;
    WorkspaceArena main_, expert_;
    std::size_t vision_peak_ = 0, image_peak_ = 0;
    CudaCompletionEvent ready_, done_, gates_ready_, gates_done_;
    CudaCompletionEvent proposed_told_; // tell_proposals'
    void tell_proposals(int batch, int drafts);
    [[nodiscard]] int* proposed_ids() const noexcept { return static_cast<int*>(results_->data()) + plan_.result_words(); }
    std::optional<VisionEvents> vision_events_;
    std::unique_ptr<PinnedHostBuffer> flags_;
    StateViews state_;
    // Scoring: the last window, whose KV is still in place, and the
    // recurrent state after its first `saved_at_` tokens (ProgramLayout::kept_state).
    std::vector<TokenId> scored_;
    int saved_at_ = 0;
    std::optional<int> next_shares_; // expect_score's answer for the next causal_score
    GdnReplayRecords records_;
    std::vector<ops::GdnReplayFoldPlan> folds_;
    // Destroy lane permits before the pool, and the pool before its backing.
    std::unique_ptr<runtime::expert_offload::ElasticKv> kv_; // the pool's memory
    std::optional<DeviceKVPagePool> pool_;
    std::unique_ptr<runtime::paged_prefix::PrefixCache> prefix_;
    std::uint64_t next_capture_ = 0;
    std::uint64_t taps_retried_ = 0;
    // Captures publish as their copies land, so a hold names its capture.
    runtime::prefix_cache::ToolHolds tool_holds_;
    bool waiting_for_ssd_ = false;
    runtime::paged_prefix::CacheLedger ledger_; // withdrawals and the cache file
    double coalesce_wait_ = 0.0;
    double snapshot_seconds_ = 0.0; // a snapshot's way to the Host and back
    [[nodiscard]] bool await_sibling(const RequestBasePlan& base, std::uint32_t reuse);
    PrefixCacheSaveControl save_control_;
    std::vector<Lane> lanes_;
    std::vector<std::unique_ptr<runtime::speculative::NgramProposer>> proposers_; // one a lane
    runtime::speculative::CopyPolicy copy_policy_, pair_policy_; // for rounds of one request, and of two
    runtime::speculative::CopyPressure copy_pressure_;      // the longest copy a round may verify now
    runtime::speculative::BatchDraftGate batch_gate_;       // a batch's one draft each, or none
    std::uint64_t paced_routed_ = 0, paced_hits_ = 0;       // cache_stats_ at the last round's end
    runtime::speculative::DraftDepthPolicy depth_policy_;
    std::vector<DeviceKVPageLease> shadow_pages_; // two a side path, kept
    ablate::GateTable gate_table_;
    std::vector<std::uint16_t> gate_rows_;
    std::vector<ops::MoeExpertSource> sources_;
    // Tear down the CPU worker and residency before the tier and
    // its responder. The immutable Model owns the record locations.
    std::unique_ptr<ops::offloaded_moe::FetchChannel> fetch_;
    std::unique_ptr<runtime::expert_offload::HostExpertTier> tier_;
    std::unique_ptr<runtime::expert_offload::ExpertResidency> cache_;
    // Its worker stops before the tiers it resizes go.
    std::unique_ptr<runtime::paged_prefix::HostPressure> pressure_;
    // A round's token IDs, counts and faults. Copies to pageable memory
    // would each wait for the device, so these queue before the one wait.
    std::unique_ptr<PinnedHostBuffer> results_;
    std::unique_ptr<PinnedHostBuffer> read_back_; // a prompt readout's record
    std::unique_ptr<PinnedHostBuffer> expert_error_;
    std::unique_ptr<ops::offloaded_moe::CpuMissService> cpu_;
    // Prompt units of at most cpu_prompt_columns_ columns share their missing experts with the CPU team, even in a wider
    // group of such units. The team takes the narrowest jobs up to the balance of these costs (ops/expert_miss_plan.h).
    int cpu_prompt_columns_ = 0;
    std::unique_ptr<PinnedHostBuffer> prompt_costs_;
    const ops::offloaded_moe::MissCostParams* prompt_costs_device_ = nullptr;
    // The sums of a prompt call of n tokens by itself: what every choice of a call's width, tap or companions reads.
    [[nodiscard]] PromptExperts prompt_experts(int n) const noexcept { return plan_.prompt_route(n, cpu_prompt_columns_); }
    // Those of the call under way, which a pair keeps in BF16.
    [[nodiscard]] PromptExperts call_experts(int n) const noexcept {
        const auto route = prompt_experts(n);
        return paired_ && route == PromptExperts::Mixed ? PromptExperts::Bf16 : route;
    }
    bool paired_ = false; // the prompt call under way is one of a pair's, or both (pair_boundaries); stale between calls
    [[nodiscard]] ops::MoeCpuChannel prompt_channel(std::size_t bank, int columns, PromptExperts experts) const;
    [[nodiscard]] const ops::offloaded_moe::MissCostParams* prompt_prices(int columns) const;
    std::filesystem::path expert_file_;
    std::string expert_identity_;
    DiagnosticObserver expert_observer_;
    runtime::expert_offload::expert_cache::StateSaveSchedule expert_schedule_;
    std::unique_ptr<runtime::expert_offload::RouteTrace> trace_;
    runtime::expert_offload::RouteTraceRound trace_round_;
    std::array<std::int32_t, kMaxLanes> trace_lanes_{};
    int route_columns_ = 0;
    bool route_decode_ = false;
    ExpertCacheStats cache_stats_;
    // Graph executables are destroyed before the streams and events
    // they captured. No extra staging buffers are needed.
    struct Stage {
        cudaStream_t transfer = nullptr;
        cudaStream_t gates = nullptr; // the recurrence gates' projection beside its block's input projection
        std::size_t verify_bytes = 0;
        bool fork = false; // decode graphs stage their one-pass jobs here
        cudaEvent_t events[5]{};
        Stage() = default;
        Stage(const Stage&) = delete;
        Stage& operator=(const Stage&) = delete;
        ~Stage();
        void start();
        bool drain() const noexcept;
    } stage_;
    // Wide prompt calls copy each layer's likely misses two layers
    // early. likely_ marks them for the call: the best-ranked ones, or
    // every one where a RouteGuess chooses among them a layer early.
    std::unique_ptr<runtime::expert_offload::ExpertStream> ahead_;
    runtime::expert_offload::ExpertResidency::FrameLease quarantined_ring_{};
    std::unique_ptr<PinnedHostBuffer> guess_offsets_;
    std::optional<CudaCompletionEvent> guess_told_;
    std::vector<std::uint8_t> guess_none_; // plan_layer's skip marks: every expert, so it only writes the layer's table
    std::optional<RouteGuess> guess_;      // the call's, while its copies follow one
    // Its monitor thread stops before the cache goes.
    std::unique_ptr<VramBudgetSource> vram_;
    std::unique_ptr<runtime::expert_offload::ElasticFrames> elastic_;
    std::vector<std::uint8_t> likely_;
    void start_ahead();
    [[nodiscard]] std::uint32_t guess_slots(int columns) const noexcept;
    [[nodiscard]] std::size_t ahead_bytes(int columns, std::size_t room) const;
    void copy_ahead(DeviceSpan ring, int columns);
    std::uint64_t graph_allowance_ = 0, graph_bytes_ = 0;
    std::vector<DecodeGraphExecutable> graphs_, stock_graphs_, proposals_, histories_;
    std::array<DecodeGraphExecutable, 2> pair_histories_;
    std::array<float, kMaxDrafts> odds_{}; // the last proposal's confidence
    void read_results(std::span<const PinnedResult> results);
    // --lora: whether a prompt call of the lane, and the head of a round of `rows`, take the adapter's terms; and the round's
    // columns that do (`selectors`: each row's lane).
    [[nodiscard]] bool adapts_prompt(const Lane& l) const { return !model_.dynamic_lora || l.gate.cut(); }
    [[nodiscard]] bool gated_round(std::span<const SequenceHandle> rows);
    [[nodiscard]] ops::LoraLaneMask head_lanes(const Tensor& selectors, int width) const;
    // Whether a decode round of these rows and columns takes ops::certified_head_logits, which gives its draws the whole head's values.
    [[nodiscard]] bool certified_round(std::span<const SequenceHandle> rows, int columns);
    void decode_head(std::span<const SequenceHandle> rows, int columns, std::span<const std::uint8_t> masked);
    // What the card holds of ProgramLayout::head_ranks, head_slack and head_masks: a round sends them only where they change.
    struct HeadInputs {
        std::array<int, ops::kCertifiedHeadMaxColumns> ranks{}, masks{};
        std::array<float, ops::kCertifiedHeadMaxColumns> slack{};
        friend bool operator==(const HeadInputs&, const HeadInputs&) = default;
    };
    std::optional<HeadInputs> head_inputs_;
    [[nodiscard]] ExpertStream experts_beside() {
        return {device_.transfer_stream, ready_, done_};
    }
    int proposed_ = 0;                     // its drafts, and its time
    bool staged_columns_ = false;          // propose_ahead sent the round's rows, slots and positions; run takes them over
    double proposal_ms_ = 0;
};

} // namespace infernix::models::mistral5
