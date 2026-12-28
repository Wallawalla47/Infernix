#include "models/qwen4/program/program_impl.h"

namespace infernix::models::qwen4 {

RequestBasePlan::RequestBasePlan(std::unique_ptr<detail::BasePlanImpl> impl) noexcept : impl_(std::move(impl)) {}
RequestBasePlan::RequestBasePlan(RequestBasePlan&&) noexcept            = default;
RequestBasePlan& RequestBasePlan::operator=(RequestBasePlan&&) noexcept = default;
RequestBasePlan::~RequestBasePlan()                                     = default;

const runtime::RequestPlanSummary& RequestBasePlan::summary() const noexcept { return impl_->summary; }

ResumeState::ResumeState(std::unique_ptr<detail::ResumeStateImpl> impl) noexcept : impl_(std::move(impl)) {}
ResumeState::ResumeState(ResumeState&&) noexcept            = default;
ResumeState& ResumeState::operator=(ResumeState&&) noexcept = default;
ResumeState::~ResumeState()                                 = default;
std::uint32_t ResumeState::frontier() const noexcept { return impl_ ? impl_->target : 0U; }

Program::Program(const execution::Parameters& parameters, DeviceContext& device, ProgramOptions options)
    : impl_(std::make_unique<detail::ProgramImpl>(parameters, device, std::move(options))) {}

Program::~Program() noexcept = default;

ProgramDevicePlan Program::plan_device(const ProgramOptions& options, const Config& config,
                                       std::uint32_t public_tokens) {
    return detail::ProgramImpl::plan_device(options, config, static_cast<std::int32_t>(public_tokens)).bytes;
}

const ProgramDevicePlan& Program::device_plan() const noexcept { return impl_->device_layout().bytes; }

const VramSizing& Program::vram_sizing() const noexcept { return impl_->vram_sizing(); }
std::optional<KvTopUp> Program::top_up_kv() { return impl_->top_up_kv(); }
ExpertRamFill Program::expert_ram_fill() const noexcept { return impl_->expert_ram_fill(); }
std::optional<ExpertCacheTotals> Program::expert_cache_totals() const noexcept { return impl_->expert_cache_totals(); }
MemoryUsage Program::memory_usage() const noexcept { return impl_->memory_usage(); }

void Program::set_maintenance_waker(std::function<void()> waker) { impl_->set_maintenance_waker(std::move(waker)); }

// A verification round's expert-cache update may wait for the next round's proposal (ProgramImpl::DeferredRound), and
// a DFlash2 verification's commit waits on the device behind a host gate until commit() (ProgramImpl::CommitGate):
// the entry points that can touch the expert cache, launch a forward or report on it release the gate with no
// committed column and settle the update first; decode settles it while its proposal drafts, commit defers it, and
// planning and accessors leave both. The entry points that run anything between two decode rounds (a forward, a
// copy, a cache save, maintenance) also mark the rounds' cycle interrupted, so no round-time estimate takes their time
// or an idle gap before them (ProgramImpl::interrupt_round).
void Program::maintain() {
    impl_->interrupt_round();
    impl_->settle_deferred();
    impl_->apply_vram_target(true);
    impl_->maintain_expert_state();
    impl_->maintain_ram(true);
    impl_->maintain_storage();
}

// It settles a deferred round only when the SSD expert tier resizes (ProgramImpl::quiet_expert_tier).
void Program::maintain_busy() {
    impl_->interrupt_round();
    impl_->maintain_ram(false);
}

void Program::start_ram_resize(std::uint64_t reserve_bytes, bool trim_host_tier) {
    impl_->start_ram_resize(reserve_bytes, trim_host_tier);
}

HybridPrefixCacheStats Program::hybrid_stats() const noexcept { return impl_->prefix_stats(); }

RequestBasePlan Program::plan_request(PreparedPrompt&& prompt, const runtime::ResolvedExecutionOptions& options) {
    return impl_->plan_request(std::move(prompt), options);
}

std::vector<SourceCandidate> Program::hybrid_sources(const RequestBasePlan& base, const ResumeState* resume) {
    return impl_->hybrid_sources(base, resume);
}

BindingReservation Program::start_binding(const RequestBasePlan& base, runtime::LaneId lane,
                                          const SourceCandidate& source, ResumeState* resume,
                                          ExecutionUnitKind, std::uint32_t) {
    impl_->interrupt_round();
    impl_->settle_deferred();
    return impl_->start_binding(base, lane, source, resume);
}

ContextProgress Program::poll_context(runtime::CancellationFlagView cancellation) {
    impl_->interrupt_round();
    impl_->settle_deferred();
    return impl_->poll_context(cancellation);
}

bool Program::has_context_transaction() const noexcept { return impl_->in_transaction(); }

bool Program::context_blocks(SequenceHandle sequence) const noexcept { return impl_->context_blocks(sequence); }

bool Program::hybrid_reclaim(runtime::ContextResourceUsage shortage) {
    impl_->settle_deferred();
    return impl_->hybrid_reclaim(shortage);
}
std::optional<std::uint32_t> Program::hybrid_prefetch(const RequestBasePlan& base, bool spare_only) {
    impl_->settle_deferred();
    return impl_->hybrid_prefetch(base, spare_only);
}
std::uint32_t Program::hybrid_prefetch_room() const noexcept { return impl_->hybrid_prefetch_room(); }
void Program::hybrid_hold_queue(std::span<const RequestBasePlan* const> queue,
                                std::span<const ResumeState* const> resumes) {
    impl_->hybrid_hold_queue(queue, resumes);
}
void Program::hybrid_hold_continuation(std::chrono::steady_clock::time_point deadline) noexcept {
    impl_->hybrid_hold_continuation(deadline);
}
bool Program::hybrid_holds_stale() const noexcept { return impl_->hybrid_holds_stale(); }
std::uint64_t Program::hybrid_cache_epoch() const noexcept { return impl_->hybrid_cache_epoch(); }

bool Program::hybrid_poll_storage() { return impl_->hybrid_poll_storage(); }

bool Program::hybrid_source_pending() const noexcept { return impl_->hybrid_source_pending(); }

bool Program::hybrid_storage_due() const noexcept { return impl_->hybrid_storage_due(); }
std::optional<std::chrono::steady_clock::time_point> Program::hybrid_storage_retry_at() const noexcept {
    return impl_->hybrid_storage_retry_at();
}
std::uint32_t Program::hybrid_resume_grid() const noexcept { return impl_->hybrid_resume_grid(); }

runtime::ResourceReservation Program::reserve_units(std::span<const ExecutionUnit> units, runtime::ReserveMode mode) {
    return impl_->reserve_units(units, mode);
}

bool Program::start_pause(SequenceHandle sequence, runtime::ExecutionTiming*) {
    impl_->interrupt_round();
    impl_->settle_deferred();
    return impl_->start_pause(sequence);
}

std::uint32_t Program::pause_replay_tokens(SequenceHandle sequence) const noexcept {
    return impl_->pause_replay_tokens(sequence);
}

ReplayProgress Program::advance_replay(SequenceHandle sequence, runtime::ExecutionTiming*) {
    impl_->interrupt_round();
    impl_->settle_deferred();
    return impl_->advance_replay(sequence);
}

PrefillProgress Program::advance_prefill(SequenceHandle sequence, runtime::ExecutionTiming*,
                                         runtime::TokenMaskProvider* masks) {
    impl_->interrupt_round();
    impl_->settle_deferred();
    return impl_->advance_prefill(sequence, masks);
}

bool Program::prefill_may_complete(SequenceHandle sequence) const { return impl_->prefill_may_complete(sequence); }
bool Program::prefill_excludes(SequenceHandle sequence) const { return impl_->prefill_excludes(sequence); }

bool Program::prefill_joins(std::span<const SequenceHandle> units, SequenceHandle companion) const {
    return impl_->prefill_joins(units, companion);
}

PrefillGroupProgress Program::advance_prefill_group(std::span<const SequenceHandle> sequences, runtime::ExecutionTiming*,
                                                    runtime::TokenMaskProvider* masks) {
    impl_->interrupt_round();
    impl_->settle_deferred();
    return impl_->advance_prefill_group(sequences, masks);
}

PendingBatch Program::decode(std::span<const SequenceHandle> sequences, std::span<const runtime::RoundBudget> budgets,
                             runtime::ExecutionTiming*, runtime::TokenMaskProvider* masks) {
    return impl_->decode(sequences, budgets, masks);
}

runtime::ExecutionTiming Program::append_forced_tokens(std::span<const SequenceHandle> sequences,
                                                       std::span<const TokenId> row_major_tokens,
                                                       std::uint32_t row_stride,
                                                       std::span<const std::optional<std::uint32_t>> splits,
                                                       runtime::ExecutionTiming* failed_timing) {
    impl_->interrupt_round();
    impl_->settle_deferred();
    return impl_->append_forced(sequences, row_major_tokens, row_stride, splits, failed_timing);
}

CommitResult Program::commit(PendingBatch&& pending, std::span<const runtime::CommitDecision> decisions,
                             runtime::CommitObservation, runtime::ExecutionTiming*) {
    return impl_->commit(std::move(pending), decisions);
}

DiscardResult Program::abort_pending(PendingBatch&& pending) noexcept {
    impl_->interrupt_round();
    return impl_->discard(std::move(pending));
}

FinishResult Program::finish(SequenceHandle sequence) noexcept {
    impl_->interrupt_round();
    const std::exception_ptr error = impl_->settle_deferred_or_drop();
    FinishResult out               = impl_->finish(sequence);
    if (!out.device_error) { out.device_error = error; }
    return out;
}

bool Program::can_finish_held(SequenceHandle sequence) const noexcept { return impl_->can_finish_held(sequence); }

FinishResult Program::finish_held(SequenceHandle sequence) noexcept {
    impl_->interrupt_round();
    const std::exception_ptr error = impl_->settle_deferred_or_drop();
    FinishResult out               = impl_->finish_held(sequence);
    if (!out.device_error) { out.device_error = error; }
    return out;
}

void Program::release_finished(SequenceHandle sequence) noexcept { impl_->release_finished(sequence); }

AbortResult Program::abort(SequenceHandle sequence) noexcept {
    impl_->interrupt_round();
    const std::exception_ptr error = impl_->settle_deferred_or_drop();
    AbortResult out                = impl_->abort(sequence);
    if (!out.device_error) { out.device_error = error; }
    return out;
}

void Program::fail_all_cleanup() noexcept {
    impl_->interrupt_round();
    impl_->release_all();
}

bool Program::recover_after_failure(runtime::RecoveryCause cause) noexcept {
    impl_->interrupt_round();
    return impl_->recover_after_failure(cause);
}

void Program::shutdown_cleanup() noexcept {
    (void)impl_->settle_deferred_or_drop();
    impl_->report_cache_layers();
    impl_->release_all();
    impl_->save_expert_state();
    impl_->save_prefix_cache_for_shutdown();
}

runtime::prefix_cache::PersistResult Program::attach_prefix_cache_file(const std::filesystem::path& path, std::string fingerprint,
                                                         const StartupObserver& observer) {
    impl_->interrupt_round();
    impl_->settle_deferred();
    return impl_->attach_prefix_cache_file(path, std::move(fingerprint), observer);
}

std::optional<runtime::prefix_cache::PersistResult> Program::prefix_shutdown_save() const { return impl_->prefix_shutdown_save(); }

std::optional<runtime::prefix_cache::PersistResult> Program::save_prefix_cache_now(const CancellationView& abandoned) {
    impl_->interrupt_round();
    impl_->settle_deferred();
    return impl_->save_prefix_cache_now(abandoned);
}

void Program::expect_score(const PreparedPrompt& window, std::uint32_t first_target, const ScoreOptions& options,
                           const PreparedPrompt* next, std::uint32_t next_first, const ScoreOptions* next_options) {
    impl_->expect_score(window, first_target, options, next, next_first, next_options);
}

ScoreResult Program::causal_score(PreparedPrompt&& prompt, std::uint32_t first_target, const ScoreOptions& options) {
    impl_->interrupt_round();
    impl_->settle_deferred();
    return impl_->causal_score(std::move(prompt), first_target, options);
}

PhysicalUsageSnapshot Program::physical_usage() const noexcept { return impl_->usage(); }

MemorySummary Program::memory_summary() const noexcept { return impl_->memory(); }

} // namespace infernix::models::qwen4
