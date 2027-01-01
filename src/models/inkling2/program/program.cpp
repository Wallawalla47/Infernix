#include "models/inkling2/program/program_impl.h"

#include "core/gpu_steps.h"

namespace infernix::models::inkling2 {

std::optional<ops::inkling2::KvCodec> kv_codec(KvCacheStorage storage) {
    switch (storage) {
    case KvCacheStorage::BFloat16: return ops::inkling2::KvCodec::Bf16;
    case KvCacheStorage::Int8Group64: return ops::inkling2::KvCodec::Int8G64;
    case KvCacheStorage::Fp8E4M3Row256: return ops::inkling2::KvCodec::Fp8Row;
    case KvCacheStorage::Nvfp4Group16: return ops::inkling2::KvCodec::Nvfp4G16;
    case KvCacheStorage::Fp8KeyNvfp4Value: return ops::inkling2::KvCodec::Fp8KeyNvfp4V;
    case KvCacheStorage::Bf16Packed: return ops::inkling2::KvCodec::Bf16Packed;
    case KvCacheStorage::Q4KeyVq2Value: return ops::inkling2::KvCodec::Q4KeyVq2V;
    }
    return std::nullopt;
}

std::optional<ops::inkling2::KvCodec> window_codec(ops::inkling2::KvCodec pool, std::optional<KvCacheStorage> window) {
    using ops::inkling2::KvCodec;
    if (window) {
        switch (*window) {
        case KvCacheStorage::BFloat16: return KvCodec::Bf16;
        case KvCacheStorage::Bf16Packed: return KvCodec::Bf16Packed;
        case KvCacheStorage::Int8Group64: return KvCodec::Int8G64;
        default: return std::nullopt;
        }
    }
    switch (pool) {
    case KvCodec::Bf16: return KvCodec::Bf16;
    case KvCodec::Bf16Packed: return KvCodec::Bf16Packed;
    default: return KvCodec::Int8G64;
    }
}

KvCacheStorage kv_storage(ops::inkling2::KvCodec codec) {
    switch (codec) {
    case ops::inkling2::KvCodec::Bf16: return KvCacheStorage::BFloat16;
    case ops::inkling2::KvCodec::Int8G64: return KvCacheStorage::Int8Group64;
    case ops::inkling2::KvCodec::Fp8Row: return KvCacheStorage::Fp8E4M3Row256;
    case ops::inkling2::KvCodec::Nvfp4G16: return KvCacheStorage::Nvfp4Group16;
    case ops::inkling2::KvCodec::Fp8KeyNvfp4V: return KvCacheStorage::Fp8KeyNvfp4Value;
    case ops::inkling2::KvCodec::Bf16Packed: return KvCacheStorage::Bf16Packed;
    case ops::inkling2::KvCodec::Q4KeyVq2V: return KvCacheStorage::Q4KeyVq2Value;
    }
    return KvCacheStorage::BFloat16;
}

using detail::ContractAccess;

ResumeState::ResumeState(std::unique_ptr<detail::ResumeStateImpl> impl, std::uint32_t frontier) noexcept
    : impl_(std::move(impl)), frontier_(frontier) {}
ResumeState::ResumeState(ResumeState&&) noexcept            = default;
ResumeState& ResumeState::operator=(ResumeState&&) noexcept = default;
ResumeState::~ResumeState()                                 = default;

RequestBasePlan::RequestBasePlan(std::unique_ptr<detail::BasePlanImpl> impl) noexcept : impl_(std::move(impl)) {}
RequestBasePlan::RequestBasePlan(RequestBasePlan&&) noexcept            = default;
RequestBasePlan& RequestBasePlan::operator=(RequestBasePlan&&) noexcept = default;
RequestBasePlan::~RequestBasePlan()                                     = default;
const runtime::RequestPlanSummary& RequestBasePlan::summary() const noexcept { return impl_->summary; }

std::uint32_t pages_per_lane(std::uint32_t max_context) noexcept {
    return (max_context + ops::inkling2::kKeyUnit - 1) / ops::inkling2::kKeyUnit + 1;
}

std::uint32_t tree_shadow_lanes(const ProgramOptions& o) noexcept {
    const bool trees = o.ngram_tree_nodes != 0 || o.draft_tree_nodes != 0;
    return trees && !o.causal_scoring && !o.lossless && o.tree_paths >= 2 ? o.tree_paths - 1U : 0U;
}

ProgramDevicePlan Program::plan_device(const ProgramOptions& options, const Config& config) {
    if (options.max_context == 0) { throw std::invalid_argument("Inkling 2: max_context must be positive"); }
    if (options.max_concurrency == 0 || options.max_concurrency > kMaximumConcurrency) {
        throw std::invalid_argument("Inkling 2: max_concurrency must be 1-8");
    }
    if (options.prefill_chunk == 0 || options.prefill_chunk > static_cast<std::uint32_t>(kMaxPrefillChunk)) {
        throw std::invalid_argument("Inkling 2: prefill chunks are 1-8191 columns");
    }
    detail::check_tree_options(options);
    const StateLayout layout   = state_layout(config.text, options.window_codec);
    const std::uint64_t lanes  = options.max_concurrency;
    // The lanes the state, the Forward and DSpark's rings hold: the logical ones and tree verification's shadow lanes.
    const std::uint64_t physical = lanes + tree_shadow_lanes(options);
    const detail::KvLayout kv  = detail::kv_layout(options, layout.full_visits);
    ProgramDevicePlan out;
    out.kv_pages   = kv.pool.spec.page_group_count - 2U * tree_shadow_lanes(options); // the shadows' pages hold no context
    out.kv         = kv.bytes;
    out.page_bytes = kv.page_bytes;
    out.state     = (static_cast<std::uint64_t>(layout.lane_words) * 2 +
                     static_cast<std::uint64_t>(window_code_bytes(layout, options.window_codec) +
                                                window_side_bytes(layout, options.window_codec))) *
                    physical;
    if (!options.causal_scoring) {
        const std::size_t image = static_cast<std::size_t>(layout.lane_words) * 2 +
                                  window_code_bytes(layout, options.window_codec) + window_side_bytes(layout, options.window_codec);
        const runtime::paged_prefix::PrefixHostLayout host = runtime::paged_prefix::plan_prefix_host_layout(kv.pool.spec.geometry, image, 0);
        out.prefix_slab_bytes               = host.slab_bytes;
        out.prefix_image_slabs              = host.image_slabs;
        // Copied here first, a snapshot is out of the lanes' way in a fraction of a millisecond. The copy over the link takes
        // about 7 ms, which the lane's next call, and every call behind it in the stream, waited out. --lossless calls take
        // far longer than that.
        if (options.prefix_cache && !options.lossless) {
            out.capture_stage = image + (options.dspark ? Drafter::kSnapshotBytes : 0U) +
                                (options.dflash2 && config.dflash2 ? DFlash2Drafter::snapshot_bytes(config) : 0U);
        }
    }
    out.io        = static_cast<std::uint64_t>(config.text.vocab_size) * 4 * lanes * 2 +
             detail::mask_bytes(options, config.text.vocab_size) + detail::constraint_bytes(options);
    const bool dspark  = options.dspark && !options.causal_scoring;
    const bool dflash2 = options.dflash2 && !options.causal_scoring;
    out.workspace = Forward::device_bytes(config.text, static_cast<std::int32_t>(physical), detail::forward_capacity(options),
                                          dspark || dflash2, detail::expert_activation(options), options.a8,
                                          options.window_codec) +
                    ops::sampling_workspace_capacity_bytes(static_cast<std::int32_t>(config.text.vocab_size), 1,
                                                           static_cast<std::int32_t>(kMaximumConcurrency));
    if (dspark) {
        out.draft_workspace += Drafter::device_bytes(static_cast<std::int32_t>(physical), options.max_context,
                                               detail::forward_capacity(options), config.text.vocab_size);
    }
    if (dflash2) {
        if (!config.dflash2) { throw std::invalid_argument("Inkling 2: --spec dflash2 needs the companion's config"); }
        out.draft_workspace += DFlash2Drafter::device_bytes(config, static_cast<std::int32_t>(lanes), options.max_context,
                                                      options.shortlist_head,
                                                      static_cast<std::int32_t>(options.draft_tree_nodes));
    }
    out.workspace += out.draft_workspace;
    if (options.vision) {
        if (!config.vision || options.vision_max_cells == 0) {
            throw std::invalid_argument("Inkling 2: --vision needs the vision config and a positive image budget");
        }
        out.workspace += VisionTower::device_bytes(*config.vision, options.vision_max_cells, options.vision_host);
    }
    if (options.lossless) {
        out.workspace +=
            LosslessForward::device_bytes(config.text, detail::lossless_columns(options), detail::lossless_keys(options),
                                          options.bf16_logits);
        if (options.lora_rank != 0) {
            out.workspace += LosslessForward::lora_workspace_bytes(config.text, static_cast<std::int32_t>(options.lora_rank),
                                                                  detail::lossless_columns(options));
        }
    } else {
        out.workspace += LoraForward::device_bytes(static_cast<std::int32_t>(options.lora_rank), detail::forward_capacity(options), config.text);
    }
    // ScoreOptions::prompt_hidden_states: every layer's output at one column.
    if (options.causal_scoring && !options.lossless) {
        out.workspace += detail::align_256(std::uint64_t{config.text.num_hidden_layers} * config.text.hidden_size * 2);
    }
    // --dynamic-ablation: the lanes' cut bytes (ProgramImpl::gate_mask_).
    if (options.dynamic_ablation) { out.workspace += detail::align_256(lanes); }
    // Trees: the lane state's and DSpark's rings (ProgramImpl::build_tree_rings: at most three a visit and two quantized
    // window planes; DSpark's five) and the logical lanes' ids (kMaxCopyDrafts + 1 each).
    if (tree_shadow_lanes(options) != 0) {
        constexpr std::uint64_t ring = sizeof(ops::inkling2::LaneRing);
        out.workspace += detail::align_256(ring * (3ULL * config.text.visits() + 2)) + detail::align_256(ring * 8) +
                         detail::align_256(4ULL * lanes * (kMaxCopyDrafts + 1));
    }
    out.graph_bound = static_cast<std::uint32_t>(lanes * (lanes + 1) / 2);
    if (options.use_cuda_graph && !options.causal_scoring && !options.lossless) {
        // The startup set (ProgramImpl::capture_decode_graphs, capture_round_graphs): the decode graphs and their
        // forward-only forms; with a drafter or copies a one-row round's verify graph per (lane, 1 .. the widest
        // columns, sampled or forward-only), the drafter's draft graphs (DSpark's 7 step counts at each launch width; DFlash2's one, its whole
        // block, and its commit context's per row count), and with several lanes the rounds of several rows' graphs
        // (rows_graph keeps kRowsGraphs; copies alone take decode_dspark_rows too).
        std::uint64_t executables = 2ULL * out.graph_bound;
        const std::uint64_t copies = options.ngram_draft_tokens;
        if (dspark || dflash2 || copies != 0) {
            const std::uint64_t widest =
                std::max<std::uint64_t>(dspark || dflash2 ? ops::inkling2::kDSparkBlock : 0U, copies + 1U);
            executables += lanes * widest * 2;
            if (dflash2) {
                executables += 1U + lanes;
            } else if (dspark) {
                // A one-row draft graph per step count and full-layer launch width (the whole launch and each of
                // kFullLaunchBuckets, draft_graph's key): the startup set is the whole launch's (RX-1042).
                executables += static_cast<std::uint64_t>(ops::inkling2::kMarkovSteps) * (1U + kFullLaunchBuckets.size());
            }
            if (lanes >= 2) { executables += static_cast<std::uint64_t>(detail::kRowsGraphs); }
        }
        // Trees: a tree round's paths verify through the rounds of several rows' graphs (rows_verify_graph), which the
        // allowance counts already with several lanes and a drafter or copies; else kRowsGraphs more.
        if (tree_shadow_lanes(options) != 0 && lanes < 2) {
            executables += static_cast<std::uint64_t>(detail::kRowsGraphs);
        }
        out.graphs = kGraphDriverBytes + (lanes * kGraphLaneBytes + executables * kGraphExecutableBytes) *
                                             gpu_steps::graph_memory_share(kGraphTracedShare);
    }
    return out;
}

Program::Program(const Parameters& parameters, DeviceContext& device, ProgramOptions options)
    : impl_(std::make_unique<detail::ProgramImpl>(parameters, device, std::move(options))) {}
Program::~Program() noexcept = default;

const ProgramDevicePlan& Program::device_plan() const noexcept { return impl_->device_plan(); }

RequestBasePlan Program::plan_request(PreparedPrompt&& prompt, const runtime::ResolvedExecutionOptions& options) {
    return impl_->plan_request(std::move(prompt), options);
}

std::vector<SourceCandidate> Program::hybrid_sources(const RequestBasePlan& base, const ResumeState* resume) {
    return impl_->sources(base, resume);
}

BindingReservation Program::start_binding(const RequestBasePlan& base, runtime::LaneId lane, const SourceCandidate& source,
                                          ResumeState* resume, ExecutionUnitKind, std::uint32_t) {
    return impl_->start_binding(base, lane, source, resume);
}

bool Program::hybrid_reclaim(runtime::ContextResourceUsage shortage) { return impl_->reclaim(shortage); }
void Program::hybrid_hold_queue(std::span<const RequestBasePlan* const> queue, std::span<const ResumeState* const> resumes) {
    impl_->hold_queue(queue, resumes);
}
bool Program::hybrid_holds_stale() const noexcept { return impl_->holds_stale(); }
void Program::hybrid_hold_continuation(std::chrono::steady_clock::time_point deadline) noexcept { impl_->hold_continuation(deadline); }
std::uint32_t Program::pause_replay_tokens(SequenceHandle sequence) const noexcept {
    return impl_->pause_replay_tokens(sequence);
}
bool Program::start_pause(SequenceHandle sequence, runtime::ExecutionTiming*) { return impl_->start_pause(sequence); }
ReplayProgress Program::advance_replay(SequenceHandle sequence, runtime::ExecutionTiming*) {
    return impl_->advance_replay(sequence);
}

HybridPrefixCacheStats Program::hybrid_stats() const noexcept { return impl_->prefix_stats(); }
bool Program::hybrid_poll_storage() { return impl_->prefix_poll_storage(); }
void Program::maintain() {
    (void)impl_->prefix_poll_storage();
    impl_->maintain_ram(true);
}
void Program::maintain_busy() { impl_->maintain_ram(false); }
void Program::set_maintenance_waker(std::function<void()> waker) { impl_->set_maintenance_waker(std::move(waker)); }
void Program::start_ram_resize(std::uint64_t reserve_bytes, bool trim_host_tier) {
    impl_->start_ram_resize(reserve_bytes, trim_host_tier);
}
bool Program::hybrid_source_pending() const noexcept { return impl_->prefix_ssd_wait(); }
bool Program::hybrid_storage_due() const noexcept { return impl_->prefix_storage_due(); }
std::optional<std::chrono::steady_clock::time_point> Program::hybrid_storage_retry_at() const noexcept {
    return impl_->prefix_storage_retry_at();
}
std::uint64_t Program::hybrid_cache_epoch() const noexcept { return impl_->prefix_epoch(); }

ContextProgress Program::poll_context(runtime::CancellationFlagView cancellation) { return impl_->poll_context(cancellation); }
bool Program::has_context_transaction() const noexcept { return impl_->has_context_transaction(); }
bool Program::context_blocks(SequenceHandle sequence) const noexcept { return impl_->context_blocks(sequence); }

runtime::ResourceReservation Program::reserve_units(std::span<const ExecutionUnit> units, runtime::ReserveMode mode) {
    return impl_->reserve_units(units, mode);
}

PrefillProgress Program::advance_prefill(SequenceHandle sequence, runtime::ExecutionTiming*, runtime::TokenMaskProvider* masks) {
    return impl_->advance_prefill(sequence, masks);
}

bool Program::prefill_may_complete(SequenceHandle sequence) const { return impl_->prefill_may_complete(sequence); }

bool Program::prefill_joins(std::span<const SequenceHandle> units, SequenceHandle companion) const {
    return impl_->prefill_joins(units, companion);
}

PrefillGroupProgress Program::advance_prefill_group(std::span<const SequenceHandle> sequences, runtime::ExecutionTiming*,
                                                    runtime::TokenMaskProvider* masks) {
    return impl_->advance_prefill_group(sequences, masks);
}

PendingBatch Program::decode(std::span<const SequenceHandle> sequences, std::span<const runtime::RoundBudget> budgets,
                             runtime::ExecutionTiming*, runtime::TokenMaskProvider* masks) {
    return impl_->decode(sequences, budgets, masks);
}

runtime::ExecutionTiming Program::append_forced_tokens(std::span<const SequenceHandle> sequences,
                                                       std::span<const TokenId> row_major_tokens, std::uint32_t row_stride,
                                                       std::span<const std::optional<std::uint32_t>>,
                                                       runtime::ExecutionTiming*) {
    return impl_->append_forced(sequences, row_major_tokens, row_stride);
}

CommitResult Program::commit(PendingBatch&& pending, std::span<const runtime::CommitDecision> decisions,
                             runtime::CommitObservation, runtime::ExecutionTiming*) {
    return impl_->commit(std::move(pending), decisions);
}

DiscardResult Program::abort_pending(PendingBatch&& pending) noexcept { return impl_->discard(std::move(pending)); }
FinishResult Program::finish(SequenceHandle sequence) noexcept { return impl_->finish(sequence); }
AbortResult Program::abort(SequenceHandle sequence) noexcept { return impl_->abort(sequence); }
void Program::fail_all_cleanup() noexcept { impl_->release_all(); }
bool Program::recover_after_failure(runtime::RecoveryCause cause) noexcept { return impl_->recover(cause); }
void Program::shutdown_cleanup() noexcept {
    impl_->release_all();
    impl_->save_prefix_cache_for_shutdown();
}

runtime::prefix_cache::PersistResult Program::attach_prefix_cache_file(const std::filesystem::path& path,
                                                                       std::string fingerprint,
                                                                       const StartupObserver& observer) {
    return impl_->attach_prefix_cache_file(path, std::move(fingerprint), observer);
}
std::optional<runtime::prefix_cache::PersistResult> Program::save_prefix_cache_now(const CancellationView& abandoned) {
    return impl_->save_prefix_cache_now(abandoned);
}
std::optional<runtime::prefix_cache::PersistResult> Program::prefix_shutdown_save() const {
    return impl_->prefix_shutdown_save();
}

void Program::expect_score(const PreparedPrompt& window, std::uint32_t first_target, const ScoreOptions& options,
                           const PreparedPrompt* next, std::uint32_t next_first, const ScoreOptions* next_options) {
    impl_->expect_score(window, first_target, options, next, next_first, next_options);
}

ScoreResult Program::causal_score(PreparedPrompt&& prompt, std::uint32_t first_target, const ScoreOptions& options) {
    return impl_->causal_score(std::move(prompt), first_target, options);
}

PhysicalUsageSnapshot Program::physical_usage() const noexcept { return impl_->physical_usage(); }
MemoryUsage Program::memory_usage() const noexcept { return impl_->memory_usage(); }
void Program::set_reserved_bytes(std::uint64_t bytes) noexcept { impl_->set_reserved_bytes(bytes); }
MemorySummary Program::memory_summary() const noexcept { return impl_->memory_summary(); }

} // namespace infernix::models::inkling2
