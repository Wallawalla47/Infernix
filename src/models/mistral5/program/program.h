#pragma once

#include "models/mistral5/execution/trunk.h"
#include "models/mistral5/program/transactions.h"
#include "models/mistral5/program/state.h"
#include "runtime/expert_offload/expert_residency.h"
#include "infernix/ops/gdn_replay.h"

#include <algorithm>

namespace infernix::models::mistral5 {

inline constexpr int kMaxPrefillChunk = 4096;

struct ProgramLayout {
    StateLayout state;
    LayoutRegion main, experts, staging;
    TensorRegion ids, positions, pages, missing, hidden, logits, readout, invalid;
    TensorRegion logprobs, top_ids, top_values, candidates, candidate_values;
    TensorRegion rows, slots, locations, append, configs, sampled, counts, masks, nonfinite;
    LayoutRegion sample;
    TensorRegion draft_table, carry, previous, embeddings, draft_hidden, winners, acceptance, counts_copy;
    GdnReplayRecordLayout replay;
    int drafts = 0;
    int lanes = 1, pages_per_lane = 0;
    bool generation = false;
    std::size_t bytes = 0;
    int chunk = 0, context = 0, staging_slots = 0;
    int columns() const noexcept { return std::max({chunk, lanes, drafts + 1}); }
};

[[nodiscard]] ProgramLayout plan_program(const TextTrunk& trunk, const EngineOptions& options,
                                         std::uint32_t physical_pages);

// One Program per Engine. Scoring and generation share native forward storage.
class Program {
public:
    Program(const TextTrunk& trunk, ProgramLayout plan, DeviceContext& device);
    void start_cache(std::uint32_t frames, VramBudgetSource& vram, runtime::expert_offload::GrowthLimit limit);
    [[nodiscard]] MemorySummary memory_summary() const;
    void reset_memory_peaks() noexcept;
    [[nodiscard]] ScoreResult causal_score(PreparedPrompt&& prompt, std::uint32_t first, const ScoreOptions& options);

    [[nodiscard]] RequestBasePlan plan_request(PreparedPrompt&&, const runtime::ResolvedExecutionOptions&);
    [[nodiscard]] BindingReservation start_binding(const RequestBasePlan&, runtime::LaneId, const SourceCandidate&,
                                                  ResumeState*, ExecutionUnitKind, std::uint32_t);
    [[nodiscard]] ContextProgress poll_context(runtime::CancellationFlagView);
    bool has_context_transaction() const noexcept { return binding_.has_value() || pause_.has_value(); }
    bool context_blocks(SequenceHandle s) const noexcept { return pause_ && *pause_ == s; }
    [[nodiscard]] runtime::ResourceReservation reserve_units(std::span<const ExecutionUnit>,
                                                            runtime::ReserveMode = runtime::ReserveMode::Reclaim);
    void release_units(std::span<const SequenceHandle>) noexcept {}
    bool recovery_pending(SequenceHandle) const noexcept { return false; }
    std::uint32_t pause_replay_tokens(SequenceHandle s) const noexcept;
    bool start_pause(SequenceHandle, runtime::ExecutionTiming* = nullptr);
    ReplayProgress advance_replay(SequenceHandle, runtime::ExecutionTiming* = nullptr);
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
    bool recover_after_failure() noexcept;
    void shutdown_cleanup() noexcept { fail_all_cleanup(); }

    [[nodiscard]] MemoryUsage memory_usage() const noexcept;
    [[nodiscard]] PhysicalUsage physical_usage() const noexcept;
    // The plain route has no prefix persistence or prefix maintenance
    // queues. Every admission starts at root.
    std::vector<SourceCandidate> hybrid_sources(const RequestBasePlan&, const ResumeState*) const { return {{}}; }
    bool hybrid_reclaim(runtime::ContextResourceUsage) const noexcept { return false; }
    bool hybrid_poll_storage() const noexcept { return false; }
    bool hybrid_source_pending() const noexcept { return false; }
    bool hybrid_storage_due() const noexcept { return false; }
    std::optional<std::chrono::steady_clock::time_point> hybrid_storage_retry_at() const { return {}; }
    std::optional<runtime::prefix_cache::PersistResult> save_prefix_cache_now(CancellationView) const { return {}; }
    std::uint32_t hybrid_resume_grid() const noexcept { return 1; }
    std::optional<ExpertCacheTotals> expert_cache_totals() const noexcept;
    CacheStats hybrid_stats() const noexcept { return {}; }
    std::optional<std::uint32_t> hybrid_prefetch(const RequestBasePlan&, bool) const { return {}; }
    std::uint32_t hybrid_prefetch_room() const noexcept { return 0; }
    std::uint64_t hybrid_cache_epoch() const noexcept { return 0; }
    bool hybrid_holds_stale() const noexcept { return false; }
    void hybrid_hold_queue(std::span<const RequestBasePlan* const>, std::span<const ResumeState* const>) {}
    void hybrid_hold_continuation(std::chrono::steady_clock::time_point) {}
    void maintain() {}
    void maintain_busy() {}
    void set_maintenance_waker(std::function<void()>) {}
    std::uint64_t engine_thread_cpus() const noexcept { return 0; }

private:
    Lane& lane(SequenceHandle);
    bool valid(SequenceHandle) const noexcept;
    void reset_lane(int index);
    void run(std::span<const SequenceHandle> rows, int width, bool decode, bool head, bool verify = false);
    SparseMqaCall draft_call(int start, int width) const;
    void record_history(int start, int width, bool first_ready = false);
    PendingBatch speculate(SequenceHandle s, int drafts, runtime::TokenMaskProvider* provider);
    PendingBatch draw(std::span<const SequenceHandle> rows, bool decode, runtime::TokenMaskProvider* masks,
                      PromptReadout* readout = nullptr);
    void sync();
    void settle_experts(std::span<const std::uint8_t> live = {});
    void count(int lane, std::span<const TokenId> tokens);

    std::uint64_t epoch_ = 0, serial_ = 0, pending_ = 0;
    std::optional<SequenceHandle> binding_, pause_;
    std::array<SequenceHandle, kMaxLanes> current_{};
    std::array<ConstrainedDraw, kMaxLanes> draws_;
    std::vector<std::uint32_t> masks_;
    std::vector<float> host_logits_;
    std::uint64_t wait_ns_ = 0;
    const TextTrunk& model_;
    ProgramLayout plan_;
    DeviceContext& device_;
    DeviceBuffer arena_;
    DeviceSpan backing_;
    WorkspaceArena main_, expert_;
    CudaCompletionEvent ready_, done_;
    // One staging stream, joined by the routed stream in every layer.
    // The event pair is reused only after both waits have been issued.
    struct ExpertFork {
        cudaStream_t stream = nullptr;
        cudaEvent_t events[2]{};
        ~ExpertFork();
    } fork_;
    std::unique_ptr<PinnedHostBuffer> flags_;
    StateViews state_;
    GdnReplayRecords records_;
    std::vector<ops::GdnReplayFoldPlan> folds_;
    // Destroy lane permits before the pool, and the pool before its backing.
    std::optional<DeviceKVPagePool> pool_;
    std::vector<Lane> lanes_;
    std::vector<ops::MoeExpertSource> sources_;
    std::unique_ptr<runtime::expert_offload::ExpertResidency> cache_;
    int route_columns_ = 0;
    bool route_decode_ = false;
    ExpertCacheStats cache_stats_;
};

} // namespace infernix::models::mistral5
