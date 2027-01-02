#pragma once

// Small fixed-capacity request execution for every backend.

#include "core/clock_hold.h"
#include "core/cpu_topology.h"
#include "core/device.h"
#include "core/launch_context.h"
#include "core/nvtx.h"
#include "core/temporary_switches.h"
#include "core/timer_resolution.h"
#include "infernix/types.h"
#include "runtime/contract/execution.h"
#include "runtime/contract/program.h"
#include "runtime/contract/program_features.h"
#include "runtime/contract/resources.h"
#include "runtime/engine/request_record.h"
#include "runtime/engine/context_cache/hybrid_resource_manager.h"
#include "runtime/engine/diagnostics.h"
#include "runtime/engine/progress_stall.h"
#include "runtime/engine/unit_clock.h"
#include "runtime/engine/worker_lifecycle.h"
#include "runtime/engine/scheduler.h"
#include "runtime/engine/submission_guards.h"
#include "runtime/engine/generation_budget.h"
#include "runtime/engine/kv_capacity.h"
#include "runtime/prefix_cache/persist_file.h"
#include "runtime/expert_offload/placement.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <concepts>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <exception>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <functional>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace infernix::runtime {

// Requests reuse context through the Program's prefix cache, driven by HybridResourceManager
// (docs/maintainer/hybrid-prefix-cache-spec.md).
template <class Instance>
class EngineCore {

public:
    using ModelContract      = typename Instance::ModelContract;
    static_assert(EngineProgramContract<ModelContract>,
                  "the model family's Program must satisfy runtime::EngineProgramContract");
    static_assert(ProgramFeatureCheck<ModelContract>::value);
    static constexpr const ProgramFeatures& kFeatures = ModelContract::kFeatures;
    using ExecutionUnit      = typename ModelContract::ExecutionUnit;
    using UnitKind           = typename ModelContract::ExecutionUnitKind;
    using SequenceHandle     = typename ModelContract::SequenceHandle;
    using SourceCandidate    = typename ModelContract::SourceCandidate;
    using PendingBatch       = typename ModelContract::PendingBatch;
    using PreparedPrompt     = typename ModelContract::PreparedPrompt;
    using NgramArchive       = typename ModelContract::NgramArchive;
    using PublishedOutput    = typename ModelContract::PublishedOutput;
    using Request            = RequestRecord<ModelContract>;
    using Scheduling         = Scheduler<Request>;
    using RoundMembership    = typename Scheduling::RoundMembership;
    using ControlMembership  = typename Scheduling::ControlMembership;
    using ResourceManagement = HybridResourceManager<ModelContract>;
    using Clock              = std::chrono::steady_clock;

    class RoundMasks final : public TokenMaskProvider {
    public:
        std::array<decltype(&std::declval<Request&>().output), kMaximumConcurrency> outputs{};

        bool constrained(std::size_t row) const noexcept override {
            return outputs[row] && outputs[row]->constrained();
        }

        ReasoningBan reasoning_ban(std::size_t row) const noexcept override {
            return outputs[row] ? outputs[row]->reasoning_ban() : ReasoningBan{};
        }

        // Whether the round needs this provider: a row with a grammar, or one whose thinking is open.
        bool needed(std::size_t row) const noexcept {
            return outputs[row] && (outputs[row]->constrained() || outputs[row]->reasoning_ban().active());
        }

        MaskFill fill(std::size_t row, std::span<const TokenId> drafts, std::span<const std::uint8_t> parents,
                      std::span<std::uint32_t> words, std::span<const std::uint32_t*> held) override {
            return outputs[row]->grammar_masks(drafts, words, held, parents);
        }

        void uploaded(std::size_t row, std::size_t bytes) noexcept override {
            outputs[row]->constraint_uploaded(bytes);
        }
    };

    EngineCore(Instance& instance, DeviceContext& device, const EngineOptions& options)
        : instance_(instance), device_(device), max_context_(options.max_context),
          max_concurrency_(options.max_concurrency), decision_lanes_(options.decision_lanes),
          prefill_groups_(options.prefill_groups),
          max_outstanding_(static_cast<std::size_t>(options.max_concurrency) +
                           options.max_pending_requests),
          pending_timeout_(std::chrono::milliseconds(options.pending_timeout_ms)),
          queue_holds_(options.context_cache.enabled && options.context_cache.hybrid.queue_holds),
          gpu_awake_(std::chrono::seconds(options.gpu_awake_seconds)),
          tool_call_hold_(options.context_cache.enabled
                              ? options.context_cache.hybrid.tool_call_hold.value_or(
                                    std::chrono::milliseconds{0})
                              : std::chrono::milliseconds{0}),
          next_turn_quiet_(options.context_cache.enabled
                                  ? options.context_cache.hybrid.next_turn_prefill_quiet.value_or(
                                        std::chrono::milliseconds{0})
                                  : std::chrono::milliseconds{0}) {
        if (max_concurrency_ == 0 || max_concurrency_ > kMaximumConcurrency ||
            decision_lanes_ >= max_concurrency_ || options.max_pending_requests == 0 ||
            pending_timeout_.count() <= 0) {
            throw std::invalid_argument("Engine core bounds are invalid");
        }
        paused_.reserve(max_outstanding_);
        expiring_.reserve(max_outstanding_ + 1U); // the queue, and the idle-time pass's request
        if (options.speculative.ngram_archive_bytes != 0) {
            ngram_archive_ = std::make_unique<NgramArchive>(typename NgramArchive::Limits{
                .session_bytes = options.speculative.ngram_session_bytes,
                .total_bytes   = options.speculative.ngram_archive_bytes});
            separate_ngram_seed_ = options.fast_paths && !options.lossless;
        }
        diagnostics_ = options.diagnostic_observer;
        if (gpu_awake_.count() != 0) { clocks_ = std::make_unique<ClockHold>(options.device); }
        if (options.context_cache.enabled &&
            !options.context_cache.hybrid.persistent_file.empty()) {
            prefix_save_interval_ = options.context_cache.hybrid.persistent_save_interval;
            next_prefix_save_     = Clock::now() + prefix_save_interval_;
            prefix_save_file_     = options.context_cache.hybrid.persistent_file.string();
        }
        std::promise<void> startup;
        std::future<void> started = startup.get_future();
        worker_                   = std::thread([this, startup = std::move(startup)]() mutable {
            try {
                device_.bind_to_current_thread();
                bind_launch_worker();
                // A Program whose CPU expert team leaves a core to this round thread (the Qwen3.5-122B's
                // offloaded experts) places it there; any other runs it on a hybrid CPU's fast cores (one class of
                // cores: unpinned), so the OS never puts it on a slow one. The host's share of a drafted round
                // (reading the drafts, choosing the width, launching the verify graph) is serial with the GPU:
                // Qwen4-35B-A3B Dense8 drafted decode with this thread on the E-cores 546-562 / 489-493 / 903-952 /
                // 1287-1325 tok/s (code / prose / math / edit), against 576-578 / 502-507 / 968-971 / 1345-1352 on
                // the P-cores, with the same accepted counts; unpinned it ran as fast as on the P-cores in both
                // starts measured (i9-13900K, RTX 5090, 2026-12-11).
                const std::uint64_t placed = instance_.program->engine_thread_cpus();
                expert_offload::place_engine_thread(placed != 0 ? placed : fast_core_cpus());
                (void)raise_current_thread(); // a round's gates and results wait for this thread
                startup.set_value();
            } catch (...) {
                startup.set_exception(std::current_exception());
                return;
            }
            worker_loop();
        });
        try {
            started.get();
        } catch (...) {
            if (worker_.joinable()) { worker_.join(); }
            throw;
        }
        // With the worker running, a step below that throws (a thread that cannot start, an allocation) stops and
        // joins what started, as the destructor does: no destructor runs for a constructor that throws, and a
        // joinable std::thread member would end the process.
        try {
            instance_.program->set_maintenance_waker([this] { request_maintenance(); });
            // Finished turns are rendered and tokenized off the worker (hybrid-prefix-cache-spec §7.9).
            // Without the thread the Engine simply never prefills them.
            if (next_turn_quiet_.count() > 0 &&
                !try_start_thread(next_turn_thread_, [this] { next_turn_prepare_loop(); })) {
                next_turn_disabled_.store(true, std::memory_order_release);
            }
            // The first constrained request would build the constraint compiler's vocabulary index
            // before its prefill starts (measured 0.85 s of `prepare` with a 337-token prefill), so
            // it is built beside startup instead. Optional like the thread above: without it the index is
            // still built on the first constrained request (candidates RX-321).
            bool warm_started = false;
            try { // the frontend copy for the thread is part of the optional work
                warm_started = try_start_thread(constraint_warm_, [this, frontend = instance_.frontend] {
                    const auto started = Clock::now();
                    try {
                        frontend.warm_constraints();
                        publish_diagnostic(diagnostics_, DiagnosticLevel::Debug,
                                           "constraint vocabulary index built in %.3f s",
                                           std::chrono::duration<double>(Clock::now() - started).count());
                    } catch (const std::exception& error) {
                        publish_diagnostic(diagnostics_, DiagnosticLevel::Warning,
                                           "constraint vocabulary index not built ahead: %s", error.what());
                    } catch (...) {}
                });
            } catch (...) {}
            if (!warm_started) {
                publish_diagnostic(diagnostics_, DiagnosticLevel::Info,
                                   "constraint warm-up thread not started; the vocabulary index is built by "
                                   "the first constrained request");
            }
        } catch (...) {
            shut_down();
            throw;
        }
    }

    ~EngineCore() noexcept { shut_down(); }

    // Stops the worker and joins every thread this Engine started (the destructor's, and a constructor's that
    // throws after the worker started).
    void shut_down() noexcept {
        // The Program's monitor thread must not wake an engine that is going away.
        try { instance_.program->set_maintenance_waker({}); } catch (...) {}
        stop();
        {
            std::lock_guard lock(next_turn_mutex_);
            next_turn_stop_ = true;
        }
        next_turn_cv_.notify_all();
        if (next_turn_thread_.joinable()) { next_turn_thread_.join(); }
        if (worker_.joinable()) { worker_.join(); }
        if (constraint_warm_.joinable()) { constraint_warm_.join(); }
    }

    // The Program resizes resources outside rounds (Qwen4's expert cache, design §19.3.7; the RAM
    // tiers under memory pressure, --ram-resize) by asking for maintenance through this waker; the
    // worker runs it under the execution lock, maintain() while idle and maintain_busy() before its
    // next round while requests run.
    void request_maintenance() noexcept {
        {
            std::lock_guard lock(queue_mutex_);
            maintenance_requested_ = true;
        }
        queue_cv_.notify_all();
    }

    // Refuses new submissions. At its next unit boundary the worker ends every queued and active
    // request with an Unavailable error and runs the Program's orderly Shutdown cleanup.
    void stop() noexcept {
        {
            std::lock_guard lock(queue_mutex_);
            stopping_ = true;
        }
        queue_cv_.notify_all();
    }

    EngineCore(const EngineCore&)            = delete;
    EngineCore& operator=(const EngineCore&) = delete;

    // Engine::prefill_next_turn (hybrid-prefix-cache-spec §7.9). `conversation` ends with a finished
    // reply as its client will send it back. The preparation thread renders it as the next request
    // will (PromptContinuationMode::NextTurnHistory); once the Engine has had nothing to run for the
    // quiet period, the worker prefills it as an internal request. A newer conversation replaces it,
    // a request submitted first drops it, and a request arriving during the pass makes it yield at
    // its next unit boundary.
    void prefill_next_turn(PromptInput conversation) noexcept;

    class Submission {
    public:
        Submission() noexcept = default;

        ~Submission() { reset(); }

        Submission(Submission&& other) noexcept
            : owner_(std::exchange(other.owner_, nullptr)), request_(std::move(other.request_)) {}

        Submission& operator=(Submission&& other) noexcept {
            if (this != &other) {
                reset();
                owner_   = std::exchange(other.owner_, nullptr);
                request_ = std::move(other.request_);
            }
            return *this;
        }

        Submission(const Submission&)            = delete;
        Submission& operator=(const Submission&) = delete;

        GenerationResult wait(OutputSink* sink, const CancellationView& cancellation) {
            if (owner_ == nullptr || request_ == nullptr) {
                throw std::logic_error("concurrent submission is empty");
            }
            const bool streaming = request_->consumer_mode == OutputConsumerMode::Streaming;
            if (streaming != (sink != nullptr)) {
                throw std::invalid_argument(
                    "GenerationHandle wait sink does not match its submitted consumer mode");
            }
            EngineCore* owner = std::exchange(owner_, nullptr);
            return owner->wait_for_request(std::exchange(request_, nullptr), sink, cancellation);
        }

        bool await_admission(const CancellationView& cancellation, Clock::time_point until) {
            if (owner_ == nullptr || request_ == nullptr) {
                throw std::logic_error("concurrent submission is empty");
            }
            if (request_->consumer_mode != OutputConsumerMode::Streaming) {
                throw std::invalid_argument(
                    "await_admission requires a stream-consumed submission");
            }
            return owner_->await_request_admission(request_, cancellation, until);
        }

    private:
        Submission(EngineCore& owner, std::shared_ptr<Request> request) noexcept
            : owner_(&owner), request_(std::move(request)) {}

        void reset() noexcept {
            if (owner_ != nullptr && request_ != nullptr) {
                owner_->abandon_request(std::move(request_));
            }
            owner_ = nullptr;
        }

        EngineCore* owner_ = nullptr;
        std::shared_ptr<Request> request_;

        friend class EngineCore;
    };

    Submission submit(PreparedPrompt prompt, PromptSummary prompt_summary, double prepare_seconds,
                      ResolvedRequestOptions options, OutputConsumerMode consumer_mode,
                      GenerationObservationOptions observation,
                      Clock::time_point pending_deadline = {}) {
        const Clock::time_point submitted = Clock::now();
        if (pending_deadline == Clock::time_point{}) {
            pending_deadline = submitted + pending_timeout_;
        }
        if (submitted >= pending_deadline) {
            throw RequestError(RequestErrorKind::QueueTimeout,
                               "inference request expired before submission");
        }

        {
            std::lock_guard lock(queue_mutex_);
            if (stopping_ || failed_) {
                throw RequestError(RequestErrorKind::Unavailable,
                                   "inference engine is unavailable");
            }
            if (outstanding_ >= max_outstanding_) {
                throw RequestError(RequestErrorKind::Overloaded, "inference request queue is full");
            }
            ++outstanding_;
            // A request came first: a finished turn not yet being prefilled is dropped (the request
            // is often that conversation's next turn), and a running pass yields to it.
            ++submission_epoch_;
            if (next_turn_candidate_) {
                next_turn_candidate_.reset();
                next_turn_dropped_.fetch_add(1, std::memory_order_relaxed);
            }
        }

        std::shared_ptr<Request> request;
        try {
            if (separate_ngram_seed_ && !options.ngram_session.key.empty()) {
                std::random_device entropy;
                options.execution.sampling.seed ^=
                    (static_cast<std::uint64_t>(entropy()) << 32) ^ entropy();
            }
            const auto constraint_started = observation.phase_timings ? Clock::now() : submitted;
            auto output                   = instance_.frontend.make_output_session(
                prompt, options.stop, options.output, options.execution.thinking,
                options.constraint, options.tool_choice);
            if (Clock::now() >= pending_deadline) {
                throw RequestError(RequestErrorKind::QueueTimeout,
                                   "inference request expired during grammar preparation");
            }
            const std::uint32_t capacity_output =
                max_context_ - prompt_summary.prompt_tokens + static_cast<std::uint32_t>(1);
            try {
                output.validate_generation_capacity(
                    std::min(options.execution.requested_output_tokens, capacity_output));
            } catch (const std::invalid_argument& error) {
                throw RequestError(RequestErrorKind::ThinkingBudgetCapacityInsufficient,
                                   error.what());
            }
            const auto ready = Clock::now();
            output.observe_constraint(
                observation.phase_timings,
                std::chrono::duration<double>(ready - constraint_started).count());
            prepare_seconds += std::chrono::duration<double>(ready - submitted).count();
            // The identity and the publication order are taken with the queue position, in one hold of the queue
            // lock: ids then follow arrival into the queue (which the FIFO allowance, the preemption victim
            // choice, the candidate order and the paused order assume) whatever the grammar compile above took;
            // a decision's queue position is ahead of that order (Scheduler::enqueue). A throw releases the lock, then the
            // reserved capacity below.
            std::lock_guard lock(queue_mutex_);
            if (stopping_ || failed_) {
                throw RequestError(RequestErrorKind::Unavailable,
                                   "inference engine is unavailable");
            }
            if (next_request_id_ == 0 || next_publication_order_ == 0) {
                throw std::overflow_error("request identity space exhausted");
            }
            request = std::make_shared<Request>(next_request_id_, next_publication_order_, std::move(prompt),
                                                std::move(output), prompt_summary, prepare_seconds,
                                                std::move(options), consumer_mode,
                                                std::move(observation), pending_deadline, ready);
            ++next_request_id_;
            ++next_publication_order_;
            // A decision enters ahead of the waiting requests that are not decisions and can still be
            // passed (Scheduler::enqueue).
            Scheduling::enqueue(pending_, request, max_concurrency_);
        } catch (...) {
            release_reserved_capacity();
            throw;
        }
        request_admission_check();
        queue_cv_.notify_one();
        return Submission(*this, std::move(request));
    }

    [[nodiscard]] MemorySummary memory_summary() const {
        std::scoped_lock lock(execution_mutex_);
        return with_kv_capacity(instance_.program->memory_summary(), instance_.kv_capacity_resolution);
    }

    [[nodiscard]] RuntimeStats runtime_stats() const {
        const UnitClock::Running unit = unit_clock_.running();
        std::lock_guard lock(stats_mutex_);
        RuntimeStats stats           = published_stats_;
        stats.running_unit_seconds   = unit.seconds;
        stats.running_unit_unbounded = unit.unbounded;
        stats.no_progress_seconds    = UnitClock::without_progress(stats.no_progress_seconds, unit);
        return stats;
    }

    [[nodiscard]] RequestMonitor request_monitor() const {
        const UnitClock::Running unit = unit_clock_.running();
        std::lock_guard lock(stats_mutex_);
        RequestMonitor monitor      = published_monitor_;
        monitor.no_progress_seconds = UnitClock::without_progress(monitor.no_progress_seconds, unit);
        return monitor;
    }

    [[nodiscard]] bool is_available() const {
        std::lock_guard lock(queue_mutex_);
        return !stopping_ && !failed_;
    }

    // failed_ also ends an orderly stop; execution_failed_ only an execution failure.
    [[nodiscard]] bool has_failed() const {
        std::lock_guard lock(queue_mutex_);
        return execution_failed_;
    }

    void reset_memory_peaks() noexcept {
        try {
            std::scoped_lock lock(execution_mutex_);
            instance_.program->reset_memory_peaks();
        } catch (...) {}
    }

    // In the worker's counters and in the published snapshot (the publisher's lock order), so a
    // reader sees the restarted maxima before the next execution.
    void reset_execution_maxima() noexcept {
        const auto restart = [](RuntimeExecutionLatency& e) {
            for (DurationCounter* counter : {&e.prefill, &e.replay, &e.control, &e.decode}) {
                counter->max_ns = 0;
            }
            for (DurationCounter& counter : e.decode_by_batch) { counter.max_ns = 0; }
        };
        const auto restart_long = [](RuntimeHostWorkStats& h) {
            for (DurationCounter* counter : {&h.long_boundary, &h.long_program, &h.long_commit_output, &h.long_maintenance}) {
                counter->max_ns = 0;
            }
        };
        try {
            std::scoped_lock lock(execution_mutex_);
            restart(cumulative_stats_.execution);
            restart_long(cumulative_stats_.host_work);
            std::lock_guard stats_lock(stats_mutex_);
            restart(published_stats_.execution);
            restart_long(published_stats_.host_work);
        } catch (...) {}
    }

private:
    enum class HostWorkClass : std::uint8_t {
        Decode,
        Prefill,
        Control,
    };

    using EngineHostPhase = RequestEngineHostPhase;

    [[nodiscard]] static nvtx::Name phase_range_name(EngineHostPhase phase) noexcept;

    struct ActiveExposure {
        std::shared_ptr<Request> request;
        std::uint32_t lane = 0;
    };

    struct ActiveExposureSet {
        std::array<ActiveExposure, kMaximumConcurrency> entries{};
        std::size_t size = 0;
    };

    struct HostPhaseMeasurement {
        Clock::time_point started;
        std::uint64_t accounted_before = 0;
        ActiveExposureSet exposed;
    };

    [[nodiscard]] static std::uint64_t elapsed_ns(Clock::time_point started,
                                                  Clock::time_point finished) noexcept;

    [[nodiscard]] ActiveExposureSet active_exposure_set() const;

    [[nodiscard]] HostPhaseMeasurement begin_host_phase() const;

    void set_host_work_class(HostWorkClass work_class,
                             std::span<const std::uint32_t> decode_lanes = {}) noexcept;

    [[nodiscard]] bool current_decode_contains(std::uint32_t lane) const noexcept;

    void add_class_host_time(std::uint64_t host_ns, std::uint64_t device_wait_ns) noexcept;

    void expose_engine_phase(const ActiveExposureSet& exposed, EngineHostPhase phase,
                             std::uint64_t elapsed) noexcept;

    void finish_engine_phase(const HostPhaseMeasurement& measurement,
                             EngineHostPhase phase) noexcept;

    // A boundary's steps, so that a long one can say which of them took the time.
    struct BoundaryStep {
        const char* name = "start";
        Clock::time_point since{};
        const char* longest      = nullptr; // of the steps behind this one, in this measurement
        std::uint64_t longest_ns = 0;
    };

    // `name` (a literal) begins here, and the step before it ends.
    void next_step(const HostPhaseMeasurement& measurement, const char* name) noexcept;

    // One stretch of a phase that reached RuntimeHostWorkStats::kLongPhaseNs beside at least one request with a lane.
    void record_long_phase(DurationCounter& counter, const char* phase, const char* step, std::uint64_t step_ns,
                           std::uint64_t own, const ActiveExposureSet& exposed, bool report) noexcept;

    void report_long_phase(const char* phase, const char* step, std::uint64_t step_ns, std::uint64_t own,
                           const ActiveExposureSet& exposed) noexcept;

    void record_program_timing(runtime::ExecutionTiming timing,
                               const ActiveExposureSet& exposed) noexcept;

    void finish_program_call(const HostPhaseMeasurement& measurement,
                             runtime::ExecutionTiming timing) noexcept;

    void record_detail(std::uint64_t RuntimeHostWorkStats::*elapsed_member,
                       std::uint64_t RuntimeHostWorkStats::*invocation_member,
                       Clock::time_point started) noexcept;

    class EnginePhaseScope {
    public:
        EnginePhaseScope(EngineCore& owner, EngineHostPhase phase)
            : owner_(owner), phase_(phase), measurement_(owner.begin_host_phase()) {
            range_.emplace(phase_range_name(phase), nvtx::Category::Runtime);
        }

        ~EnginePhaseScope() { finish(); }

        EnginePhaseScope(const EnginePhaseScope&)            = delete;
        EnginePhaseScope& operator=(const EnginePhaseScope&) = delete;

        void pause_range() noexcept { range_.reset(); }

        void resume_range() noexcept {
            if (active_ && !range_) {
                range_.emplace(phase_range_name(phase_), nvtx::Category::Runtime);
            }
        }

        void checkpoint() noexcept {
            if (!active_) { return; }
            owner_.finish_engine_phase(measurement_, phase_);
            measurement_ = owner_.begin_host_phase();
        }

        void finish() noexcept {
            if (!active_) { return; }
            range_.reset();
            owner_.finish_engine_phase(measurement_, phase_);
            active_ = false;
        }

    private:
        EngineCore& owner_;
        EngineHostPhase phase_;
        HostPhaseMeasurement measurement_;
        std::optional<nvtx::ScopedRange> range_;
        bool active_ = true;
    };

    class ProgramCallScope {
    public:
        explicit ProgramCallScope(EngineCore& owner)
            : owner_(owner), measurement_(owner.begin_host_phase()),
              clock_(owner.unit_clock_, UnitClock::Kind::Bounded, measurement_.started) {}

        ~ProgramCallScope() noexcept { finish(failed_timing_); }

        ProgramCallScope(const ProgramCallScope&)            = delete;
        ProgramCallScope& operator=(const ProgramCallScope&) = delete;

        [[nodiscard]] runtime::ExecutionTiming& failed_timing() noexcept { return failed_timing_; }

        void finish(runtime::ExecutionTiming timing) noexcept {
            if (!active_) { return; }
            clock_.finish();
            owner_.finish_program_call(measurement_, timing);
            active_ = false;
        }

    private:
        EngineCore& owner_;
        HostPhaseMeasurement measurement_;
        UnitClock::Scope clock_;
        runtime::ExecutionTiming failed_timing_;
        bool active_ = true;
    };

    void publish_runtime_stats();

    GenerationResult wait_for_request(std::shared_ptr<Request> request, OutputSink* sink,
                                      const CancellationView& cancellation) {
        struct ConsumerGuard {
            EngineCore* owner;
            std::shared_ptr<Request> request;

            ~ConsumerGuard() { owner->release_consumer(request); }
        } guard{this, request};

        std::exception_ptr caller_error;
        bool scheduling_failed   = false;
        const auto fail_consumer = [&] {
            if (caller_error == nullptr) { caller_error = std::current_exception(); }
            request->cancelled.store(true, std::memory_order_release);
            request_admission_check();
            queue_cv_.notify_one();
        };
        std::optional<GenerationStart> start;
        std::optional<PromptProgress> progress;
        std::optional<GenerationProgressObservation> position;
        std::vector<typename Request::StreamEvent> events;
        for (;;) {
            start.reset();
            progress.reset();
            position.reset();
            events.clear();
            bool done = false;
            {
                std::unique_lock lock(request->mutex);
                request->cv.wait_for(lock, std::chrono::milliseconds(10), [&] {
                    return request->response_done || request->stream_start.has_value() ||
                           request->stream_progress.has_value() || !request->events.empty();
                });
                start = std::move(request->stream_start);
                request->stream_start.reset();
                progress = std::move(request->stream_progress);
                request->stream_progress.reset();
                position = std::move(request->live_progress);
                request->live_progress.reset();
                events.swap(request->events);
                done = request->response_done;
            }

            if (caller_error == nullptr && sink != nullptr) {
                try {
                    if (start) { sink->start(std::move(*start)); }
                    if (progress) { sink->progress(std::move(*progress)); }
                } catch (...) { fail_consumer(); }
            }
            for (auto& event : events) {
                if (const auto* scheduling =
                        std::get_if<std::unique_ptr<GenerationSchedulingObservation>>(&event)) {
                    if (scheduling_failed) { continue; }
                    try {
                        request->observation.scheduling(**scheduling);
                    } catch (...) {
                        scheduling_failed = true;
                        fail_consumer();
                    }
                } else if (const auto* first_token =
                               std::get_if<GenerationFirstTokenObservation>(&event)) {
                    if (caller_error == nullptr) {
                        try {
                            request->observation.first_token(*first_token);
                        } catch (...) { fail_consumer(); }
                    }
                } else if (caller_error == nullptr && sink != nullptr) {
                    try {
                        if (auto* timing = std::get_if<GenerationTimingObservation>(&event)) {
                            sink->timing(std::move(*timing));
                        } else if (auto* call = std::get_if<ToolCallDelta>(&event)) {
                            sink->tool_call(std::move(*call));
                        } else {
                            sink->publish(std::move(std::get<OutputDelta>(event)));
                        }
                    } catch (...) { fail_consumer(); }
                }
            }
            // The newest position, after the events it may follow (a first-token observation).
            if (position && caller_error == nullptr) {
                try {
                    request->observation.progress(*position);
                } catch (...) { fail_consumer(); }
            }

            // Not once the request has settled: a probe that throws then would hide the committed result (RX-1065).
            if (caller_error == nullptr && !done) {
                try {
                    if (cancellation.requested()) {
                        request->cancelled.store(true, std::memory_order_release);
                        request_admission_check();
                        queue_cv_.notify_one();
                    }
                } catch (...) { fail_consumer(); }
            }
            if (!done) { continue; }

            if (caller_error != nullptr) { std::rethrow_exception(caller_error); }
            std::lock_guard lock(request->mutex);
            if (request->error != nullptr) { std::rethrow_exception(request->error); }
            return std::move(request->result);
        }
    }

    // wait_for_request's first step, read only: until the request crosses the admission boundary
    // that publishes its GenerationStart, or is answered before it, or `until` passes while it is
    // still queued (false). Nothing is consumed, so wait_for_request still delivers the start and
    // every later event. An error answered before admission is rethrown (the later wait rethrows it
    // again); a request answered without admission and without an error (cancelled in the queue)
    // returns true. A cancellation marks the request and keeps waiting for the worker's answer, as
    // the wait loop does.
    // Each wait ends at the next cancellation poll or at `until`, whichever is first, so a cutoff that has passed
    // returns at once; a start published after `until` (seen after a late wake) still counts as queued at `until`
    // (candidates EA-03). Once cancelled, it waits for the worker's answer whatever the cutoff.
    bool await_request_admission(const std::shared_ptr<Request>& request,
                                 const CancellationView& cancellation, Clock::time_point until) {
        bool cancelling = false;
        for (;;) {
            std::exception_ptr error;
            bool settled = false;
            {
                std::unique_lock lock(request->mutex);
                const auto ready = [&] { return request->response_done || request->stream_start.has_value(); };
                if (!ready()) {
                    Clock::time_point wake = Clock::now() + std::chrono::milliseconds(10);
                    if (!cancelling) { wake = std::min(wake, until); }
                    request->cv.wait_until(lock, wake, ready);
                }
                if (request->stream_start.has_value()) {
                    settled = cancelling || request->stream_start_at <= until;
                } else if (request->response_done) {
                    settled = true;
                    error   = request->error;
                }
            }
            if (settled) {
                if (error != nullptr) { std::rethrow_exception(error); }
                return true;
            }
            if (cancelling) { continue; }
            bool cancel = false;
            try {
                cancel = cancellation.requested();
            } catch (...) { cancel = true; }
            if (cancel) {
                cancelling = true;
                request->cancelled.store(true, std::memory_order_release);
                request_admission_check();
                queue_cv_.notify_one();
            } else if (Clock::now() >= until) {
                return false; // still queued: the caller's wait() takes it from here
            }
        }
    }

    // Coalesces admission-visible queue/resource changes. Ordinary prefill/decode progress does not
    // re-arm a temporarily blocked inspection; a prefill unit that published a snapshot or returned
    // capacity does, and so does every prefill unit while a queued request waits for a sibling's
    // snapshot (resolve_prefill_progress).
    void request_admission_check() noexcept {
        admission_check_pending_.store(true, std::memory_order_release);
    }

    [[nodiscard]] bool consume_admission_check() noexcept {
        return admission_check_pending_.exchange(false, std::memory_order_acq_rel);
    }

    struct MaterializingRequest {
        std::shared_ptr<Request> request;
        LaneId destination;
        BeginSummary summary;
        bool resumed = false;
    };

    struct AdmissionDecision {
        std::shared_ptr<Request> request;
        bool restoring = false;
        std::vector<SourceCandidate> sources;
        std::size_t current = 0;
        // Whether its admission charges the FIFO allowance (Scheduler::admitted), decided once with the lane it
        // was quoted for: a kept decision is not re-judged against lanes that freed since.
        bool charges = true;
    };

    [[nodiscard]] std::optional<GenerationTimingObservation>
    record_committed_output(const std::shared_ptr<Request>& request,
                            std::uint32_t accepted_tokens) {
        if (accepted_tokens == 0) { return std::nullopt; }
        cumulative_stats_.generated_tokens += accepted_tokens;
        publish_progress_observation(request);
        const bool observe_wall =
            request->observation.phase_timings || request->observation.live_timings;
        const bool need_now         = !request->first_token || observe_wall;
        const Clock::time_point now = need_now ? Clock::now() : Clock::time_point{};
        if (!request->first_token) {
            request->first_token = now;
            if (request->observation.first_token) {
                GenerationFirstTokenObservation observation{
                    .prepare_seconds = request->prepare_seconds,
                    .elapsed_since_submit_seconds =
                        std::chrono::duration<double>(now - request->submitted).count(),
                    .queue_wait_seconds = request->admitted_at
                                              ? std::chrono::duration<double>(
                                                    *request->admitted_at - request->submitted)
                                                    .count()
                                              : 0.0,
                };
                {
                    std::lock_guard lock(request->mutex);
                    request->events.emplace_back(observation);
                }
                request->cv.notify_one();
            }
        }
        if (!observe_wall) { return std::nullopt; }
        if (!request->admitted_at || !request->first_token) {
            throw std::logic_error("committed output has no observed admission boundary");
        }
        // The client's pause between two outputs: a speculative round commits several tokens at once, so the gap
        // runs commit to commit.
        if (request->last_token) {
            const Clock::duration gap = now - *request->last_token;
            if (!request->max_output_gap || gap > *request->max_output_gap) { request->max_output_gap = gap; }
        }
        request->last_token = now;
        if (!request->observation.live_timings) { return std::nullopt; }
        if (request->generated.size() > std::numeric_limits<std::uint32_t>::max()) {
            throw std::overflow_error("generated token count exceeds observation domain");
        }
        return GenerationTimingObservation{
            .generated_tokens      = static_cast<std::uint32_t>(request->generated.size()),
            .prompt_elapsed_ns     = elapsed_ns(*request->admitted_at, *request->first_token),
            .generation_elapsed_ns = elapsed_ns(*request->first_token, *request->last_token),
        };
    }

    void record_first_output(const std::shared_ptr<Request>& request);
    static void record_execution_work(GenerationWorkTiming& work, ExecutionTiming timing) noexcept;

    void append_output(const std::shared_ptr<Request>& request, PublishedOutput output,
                       std::optional<GenerationTimingObservation> timing = std::nullopt,
                       EnginePhaseScope* phase                           = nullptr) {
        if (output.empty() && output.tool_calls().empty() && !timing) { return; }
        if (!request->first_output_timing &&
            (!output.tool_calls().empty() ||
             std::any_of(output.begin(), output.end(),
                         [](const auto& delta) { return !delta.text.empty(); }))) {
            if (phase) { phase->checkpoint(); }
            record_first_output(request);
        }
        const bool streaming = request->consumer_mode == OutputConsumerMode::Streaming;
        {
            std::lock_guard lock(request->mutex);
            if (streaming && timing) { request->events.emplace_back(std::move(*timing)); }
            for (OutputDelta& delta : output) {
                std::string& full = delta.channel == OutputChannel::Reasoning ? request->reasoning
                                                                              : request->content;
                full += delta.text;
                if (streaming) { request->events.emplace_back(std::move(delta)); }
            }
            // The result's calls come from the session at terminal time; only a stream needs the steps.
            if (streaming) {
                for (ToolCallDelta& call : output.tool_calls()) { request->events.emplace_back(std::move(call)); }
            }
        }
        if (streaming) { request->cv.notify_one(); }
    }

    void publish_prompt_progress(const std::shared_ptr<Request>& request) {
        if (!request->observation.prompt_progress) { return; }
        if (!request->admitted_begin || !request->admitted_at) {
            throw std::logic_error("prompt progress has no admitted request boundary");
        }
        const BeginSummary& begin = *request->admitted_begin;
        if (begin.reused_prompt_tokens > begin.prompt_tokens ||
            request->computed_prompt_tokens > begin.prompt_tokens - begin.reused_prompt_tokens) {
            throw std::logic_error("prompt progress exceeds the admitted prompt frontier");
        }
        // The frontier is cumulative and never moves backwards (docs/serving.md, `prompt_progress`): a prompt a
        // Program rewinds (--dynamic-ablation: the gated prompt prefilled again with the cut from its root) holds the
        // published frontier until the cut pass passes it, and completes at the total as any prompt does.
        request->published_prompt_frontier =
            std::max(request->published_prompt_frontier, begin.reused_prompt_tokens + request->computed_prompt_tokens);
        const PromptProgress progress{
            .total_prompt_tokens     = begin.prompt_tokens,
            .reused_prompt_tokens    = begin.reused_prompt_tokens,
            .processed_prompt_tokens = request->published_prompt_frontier,
            .elapsed_ns              = elapsed_ns(*request->admitted_at, Clock::now()),
        };
        {
            std::lock_guard lock(request->mutex);
            if (request->response_done) { return; }
            request->stream_progress = progress;
        }
        request->cv.notify_one();
    }

    // GenerationObservationOptions::progress: the request's position now, replacing any the consumer
    // has not taken yet (it is delivered at the consumer's next wakeup, without a notification).
    void publish_progress_observation(const std::shared_ptr<Request>& request) {
        if (!request->observation.progress || !request->admitted_begin) { return; }
        const BeginSummary& begin = *request->admitted_begin;
        const GenerationProgressObservation observation{
            .engine_request_id       = request->id,
            .prompt_tokens           = begin.prompt_tokens,
            .reused_prompt_tokens    = begin.reused_prompt_tokens,
            .processed_prompt_tokens = begin.reused_prompt_tokens + request->computed_prompt_tokens,
            .generated_tokens        = static_cast<std::uint32_t>(std::min<std::size_t>(
                request->generated.size(), std::numeric_limits<std::uint32_t>::max())),
        };
        std::lock_guard lock(request->mutex);
        if (request->response_done) { return; }
        request->live_progress = observation;
    }

    void publish_generation_start(const std::shared_ptr<Request>& request, BeginSummary begin) {
        if (request->admitted_begin) {
            throw std::logic_error("request admission published generation start twice");
        }
        request->admitted_begin = begin;
        publish_progress_observation(request);
        if (request->observation.phase_timings || request->observation.live_timings ||
            request->observation.prompt_progress) {
            if (!request->admitted_at) {
                throw std::logic_error("generation start has no binding timestamp");
            }
        }
        if (request->consumer_mode != OutputConsumerMode::Streaming) { return; }
        {
            std::lock_guard lock(request->mutex);
            if (request->stream_start || request->response_done) {
                throw std::logic_error("streaming request has an invalid generation-start state");
            }
            request->stream_start = GenerationStart{
                .prompt               = request->prompt_summary,
                .reused_prompt_tokens = begin.reused_prompt_tokens,
            };
            request->stream_start_at = Clock::now();
        }
        request->cv.notify_one();
    }

    void release_reserved_capacity() noexcept {
        std::lock_guard lock(queue_mutex_);
        if (outstanding_ != 0) { --outstanding_; }
    }

    void release_consumer(const std::shared_ptr<Request>& request) noexcept {
        bool release = false;
        {
            std::lock_guard lock(request->mutex);
            request->consumer_released = true;
            if (request->response_done && !request->capacity_released) {
                request->capacity_released = true;
                release                    = true;
            }
        }
        if (release) { release_reserved_capacity(); }
    }

    void abandon_request(std::shared_ptr<Request> request) noexcept {
        request->cancelled.store(true, std::memory_order_release);
        request_admission_check();
        queue_cv_.notify_one();
        release_consumer(request);
    }

    bool mark_completed(const std::shared_ptr<Request>& request) noexcept {
        bool release = false;
        {
            std::lock_guard lock(request->mutex);
            if (request->consumer_released && !request->capacity_released) {
                request->capacity_released = true;
                release                    = true;
            }
        }
        return release;
    }

    void release_planning_state(const std::shared_ptr<Request>& request) noexcept {
        if (admission_decision_ && admission_decision_->request == request) {
            admission_decision_.reset();
        }
        // A terminal request leaves the service turns; its capacity may admit the next request.
        scheduler_.finished(request->id);
        request_admission_check();
        if (!request->admitted_at) { finish_source_wait(request, Clock::now()); }
        request->suspended.reset();
        request->base_plan.reset();
    }

    void complete_error(const std::shared_ptr<Request>& request, std::exception_ptr error) {
        testing::engine_fault_point(testing::EngineFaultSite::CompleteError);
        if (request->preemption_count) {
            // The terminal observation allocates; it is best effort here, so that the planning state and the
            // scheduler's turn are released and the waiter answered below even when it cannot be recorded
            // (candidates RX-310, RX-317).
            try {
                observe_scheduling(request, GenerationSchedulingTransition::Terminal);
            } catch (...) {}
        }
        release_planning_state(request);
        request->ngram_archive.reset();
        request->prompt      = {};
        request->model_state = EngineRequestState::ModelFinished;
        request->sequence.reset();
        request->lane.reset();
        request->budget.reset();
        request->terminal_reason.reset();
        bool answered = false;
        {
            std::lock_guard lock(request->mutex);
            if (!request->response_done) {
                request->error         = std::move(error);
                request->response_done = true;
                answered               = true;
            }
        }
        // A request answered early (an orderly stop) still returns its capacity here.
        if (mark_completed(request)) { release_reserved_capacity(); }
        if (answered) { request->cv.notify_one(); }
    }

    // Ends the consumer's wait with `error` while the worker still owns the request. The worker
    // completes the request later with complete_error, which keeps this answer.
    void answer_error(const std::shared_ptr<Request>& request,
                      const std::exception_ptr& error) noexcept {
        try {
            std::lock_guard lock(request->mutex);
            if (!request->response_done) {
                request->error         = error;
                request->response_done = true;
            }
        } catch (...) {}
        try {
            request->cv.notify_one();
        } catch (...) {}
    }

    void complete_success(const std::shared_ptr<Request>& request, FinishReason reason) {
        HostPhaseMeasurement completion = begin_host_phase();
        if (request->preemption_count) {
            observe_scheduling(request, GenerationSchedulingTransition::Terminal);
        }
        double prompt_wall_seconds     = 0.0;
        double generation_wall_seconds = 0.0;
        if (request->observation.phase_timings && request->first_token) {
            if (!request->admitted_at || !request->last_token) {
                throw std::logic_error("observed request completed without stable timing bounds");
            }
            prompt_wall_seconds =
                std::chrono::duration<double>(*request->first_token - *request->admitted_at)
                    .count();
            generation_wall_seconds =
                std::chrono::duration<double>(*request->last_token - *request->first_token).count();
        }
        release_planning_state(request);
        request->prompt      = {};
        request->model_state = EngineRequestState::ModelFinished;
        if (!request->queue_wait_recorded) {
            request->host_timing.queue_wait_ns = elapsed_ns(request->submitted, Clock::now());
            request->queue_wait_recorded       = true;
        }
        GenerationResult result;
        result.engine_request_id            = request->id;
        result.admission                    = request->admission;
        result.computed_prefill_tokens      = request->computed_prompt_tokens;
        result.scheduling.preemptions       = request->preemption_count;
        result.scheduling.replay_restores   = request->replay_restores;
        result.scheduling.snapshot_restores = request->snapshot_restores;
        result.scheduling.replayed_tokens   = request->replayed_tokens;
        if (request->paused_at) {
            request->paused_ns += elapsed_ns(*request->paused_at, Clock::now());
            request->paused_at.reset();
        }
        result.scheduling.paused_ns            = request->paused_ns;
        result.prompt                          = request->prompt_summary;
        request->final_output_tokens           = request->generated.size();
        result.generated_token_ids             = std::move(request->generated);
        result.content                         = std::move(request->content);
        result.reasoning                       = std::move(request->reasoning);
        result.constraint                      = request->output.constraint_observation();
        result.tool_calls                      = request->output.take_tool_calls();
        result.tool_call_parse                 = request->output.tool_call_parse_diagnostics();
        result.reasoning_tokens                = request->output.reasoning_tokens();
        result.finish_reason                   = reason;
        result.matched_stop_string             = request->output.matched_stop_string();
        // The full-prefill summary (equal to the initial binding's when both exist: the prefill checks it), or, for a
        // request cancelled before its prefill finished, the binding's: the prefix it really reused (RX-1206).
        if (const auto& begin = request->begin ? request->begin : request->admitted_begin) {
            result.reused_prompt_tokens = begin->reused_prompt_tokens;
            result.prefix_reuse_path    = begin->prefix_reuse_path;
            result.cached_block_tokens  = request->cached_block_tokens;
        }
        result.timings                 = request->generation_timings;
        result.timings.prepare_seconds = request->prepare_seconds;
        result.speculative             = std::move(request->speculative_stats);
        result.ablation_gate           = request->ablation_gate;
        if (request->ablation_gate) {
            ++cumulative_stats_.ablation_gate_probes;
            if (request->ablation_gate->cut) { ++cumulative_stats_.ablation_gate_cuts; }
        }
        result.expert_cache            = request->expert_cache;
        result.cache_created_prompt_tokens = request->cache_created_prompt_tokens;
        result.thinking                = request->output.thinking_stats();
        result.readout                 = std::move(request->readout);
        result.constrained_draws       = std::move(request->constrained_draws);
        if (request->ngram_archive) {
            result.ngram_archive.bound = true;
            if (reason != FinishReason::Cancelled &&
                !request->cancelled.load(std::memory_order_acquire)) {
                result.ngram_archive.published =
                    // The canonical thinking count, not the shown one: raw output keeps the same split (DR-367).
                    ngram_archive_->publish(std::move(request->ngram_archive), result.generated_token_ids,
                                            request->output.canonical_reasoning_tokens());
            } else {
                request->ngram_archive.reset();
            }
        }
        if (ngram_archive_) {
            auto stats      = ngram_archive_->stats(request->options.ngram_session.key);
            stats.bound     = result.ngram_archive.bound;
            stats.published = result.ngram_archive.published;
            if (!request->options.ngram_session.key.empty()) {
                stats.sampling_seed = request->options.execution.sampling.seed;
            }
            result.ngram_archive = stats;
        }
        if (request->first_token) {
            result.timings.first_token_seconds =
                request->prepare_seconds +
                std::chrono::duration<double>(*request->first_token - request->submitted).count();
        }
        result.timings.prompt_wall_seconds     = prompt_wall_seconds;
        result.timings.generation_wall_seconds = generation_wall_seconds;
        if (request->observation.phase_timings && request->max_output_gap) {
            result.timings.max_output_gap_seconds =
                std::chrono::duration<double>(*request->max_output_gap).count();
        }
        result.timings.total_seconds =
            request->prepare_seconds +
            std::chrono::duration<double>(Clock::now() - request->submitted).count();
        request->sequence.reset();
        request->lane.reset();
        request->budget.reset();
        request->terminal_reason.reset();
        finish_engine_phase(completion, EngineHostPhase::CommitOutput);
        result.engine_timing       = request->host_timing.public_snapshot();
        result.first_output_timing = request->first_output_timing;
        // The snapshot runtime_stats() returns is published before the result: a caller that reads the counters
        // after its result sees this request's (its ablation gate decision, its last round's tokens). Every
        // caller is on the worker thread, which owns the state the snapshot reads; the gauges still count this
        // request as running until the publication after its slot is released.
        publish_runtime_stats();
        if (const auto hook = testing::completion_publication_hook().load()) { hook(); }
        {
            std::lock_guard lock(request->mutex);
            if (request->response_done) { return; }
            request->result        = std::move(result);
            request->response_done = true;
        }
        if (mark_completed(request)) { release_reserved_capacity(); }
        request->cv.notify_one();
    }

    void complete_cancelled(const std::shared_ptr<Request>& request) {
        (void)request->output.preview_terminal(FinishReason::Cancelled);
        append_output(request, request->output.commit_preview());
        complete_success(request, FinishReason::Cancelled);
    }

    // A cancelled request holding no lane (queued, paused, or bound and not yet published). Its final
    // output is its own: an output decoder that cannot publish it fails this request alone.
    void complete_detached_cancelled(const std::shared_ptr<Request>& request) {
        try {
            complete_cancelled(request);
        } catch (const std::exception& error) {
            publish_diagnostic(diagnostics_, DiagnosticLevel::Error,
                               "%s: failed 1 request; the Engine keeps serving", error.what());
            complete_error_detached(request, std::current_exception());
        } catch (...) {
            const std::exception_ptr error = std::current_exception();
            complete_error_detached(request, error);
            throw;
        }
    }

    void remove_completed_slot(std::uint32_t lane) {
        slots_[lane].reset();
        request_admission_check();
    }

    // Publishes a resident request's committed preview. An output decoder that cannot publish it
    // (a tool call the parameter decoder refuses, a value past its nesting bound) fails this
    // request only: its lane is released unless the Program already released it, and the Engine
    // keeps serving. Returns nothing once the request has been failed.
    // A Program released a finished or aborted lane in place after a device failure (FinishResult and
    // AbortResult::device_error): its request is answered as usual, and the error is raised at the cycle's next safe
    // point (raise_device_error_after_release, inside the worker's try), so the worker's out-of-memory recovery fails
    // only the other residents and counts toward the failures in a row.
    void note_device_error_after_release(const std::exception_ptr& error) noexcept {
        if (error && !device_error_after_release_) { device_error_after_release_ = error; }
    }
    void raise_device_error_after_release() {
        if (auto error = std::exchange(device_error_after_release_, nullptr)) { std::rethrow_exception(error); }
    }
    // A test's device failure inside the next finish or abort call (testing::request_finish_fault, request_abort_fault).
    template <class Call>
    auto with_release_fault(std::atomic<std::uint64_t>& request, Call&& call) {
        const std::uint64_t armed = request.exchange(0, std::memory_order_relaxed);
        if (armed != 0) [[unlikely]] { ::infernix::testing::arm_memory_exhausted_here(armed); }
        const UnitClock::Scope clock(unit_clock_); // a release waits for the GPU as a round does
        auto result = call();
        if (armed != 0) [[unlikely]] { ::infernix::testing::arm_memory_exhausted_here(0); }
        return result;
    }

    std::optional<PublishedOutput> commit_output(std::uint32_t lane,
                                                 const std::shared_ptr<Request>& request,
                                                 bool released) {
        try {
            return request->output.commit_preview();
        } catch (const std::exception& error) {
            publish_diagnostic(diagnostics_, DiagnosticLevel::Error,
                               "%s: failed 1 request; the Engine keeps serving", error.what());
            const std::exception_ptr failure = std::current_exception();
            if (!released) {
                auto aborted = with_release_fault(testing::abort_fault_request(),
                                                  [&] { return instance_.program->abort(*request->sequence); });
                if (aborted.status != ConsumeStatus::Consumed) {
                    if (aborted.device_error) { std::rethrow_exception(aborted.device_error); }
                    throw std::logic_error("a request whose output failed could not be released");
                }
                note_device_error_after_release(aborted.device_error);
                request->generation_timings = aborted.timings;
                request->speculative_stats  = std::move(aborted.speculative);
                request->ablation_gate = aborted.ablation_gate;
            }
            complete_error(request, failure);
            remove_completed_slot(lane);
            return std::nullopt;
        }
    }

    [[nodiscard]] std::array<bool, kMaximumConcurrency> snapshot_cancellations() const noexcept {
        std::array<bool, kMaximumConcurrency> cancelled{};
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            if (slots_[lane] != nullptr) {
                cancelled[lane] = slots_[lane]->cancelled.load(std::memory_order_acquire);
            }
        }
        return cancelled;
    }

    // Completes the terminal requests in publication order: the Program finishes each sequence (its usage
    // fields: timings, speculative and expert-cache counts, the prompt tokens its snapshots made reusable) and
    // releases its lane. No lane is released while a context transaction is open. One that spans Engine cycles
    // (a Flash-Next vision binding's encode) would otherwise hold a finished request's final event (a
    // non-streaming client's whole response) for the encode, so a Program with finish_held completes the request
    // now and keeps the lane, and the Engine releases it here once the transaction has ended (QN-04). A sequence
    // the transaction holds back (can_finish_held false) waits, and so do the requests after it.
    bool settle_terminal_requests(HostPhaseMeasurement& boundary) {
        constexpr bool kFinishHeld = kFeatures.held_finish.built;
        const bool transaction = instance_.program->has_context_transaction();
        if (transaction && !kFinishHeld) { return false; }

        bool changed = false;
        if constexpr (kFinishHeld) {
            if (!transaction) {
                for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                    const auto& request = slots_[lane];
                    if (request == nullptr || !request->held_sequence) { continue; }
                    instance_.program->release_finished(*request->held_sequence);
                    request->held_sequence.reset();
                    remove_completed_slot(lane);
                    changed = true;
                }
            }
        }
        for (;;) {
            std::optional<std::uint32_t> selected;
            for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                const auto& request = slots_[lane];
                if (request == nullptr || !request->terminal_reason) { continue; }
                if (!selected ||
                    request->publication_order < slots_[*selected]->publication_order) {
                    selected = lane;
                }
            }
            if (!selected) { break; }

            const std::uint32_t lane = *selected;
            const auto request       = slots_[lane];
            if (!request->is_model_finished() || !request->sequence || !request->lane ||
                request->lane->value != lane) {
                throw std::logic_error("terminal-pending request has invalid ownership");
            }
            const FinishReason reason = *request->terminal_reason;
            typename ModelContract::FinishResult finished;
            if constexpr (kFinishHeld) {
                if (transaction) {
                    if (!instance_.program->can_finish_held(*request->sequence)) { break; }
                    finished = with_release_fault(testing::finish_fault_request(),
                                                  [&] { return instance_.program->finish_held(*request->sequence); });
                } else {
                    finished = with_release_fault(testing::finish_fault_request(),
                                                  [&] { return instance_.program->finish(*request->sequence); });
                }
            } else {
                finished = with_release_fault(testing::finish_fault_request(),
                                              [&] { return instance_.program->finish(*request->sequence); });
            }
            if (finished.status != ConsumeStatus::Consumed) {
                if (finished.device_error) { std::rethrow_exception(finished.device_error); }
                throw std::logic_error("terminal native sequence could not finish");
            }
            // Released in place after a device failure: the request completes, then the device recovers.
            note_device_error_after_release(finished.device_error);
            request->generation_timings = finished.timings;
            request->speculative_stats  = std::move(finished.speculative);
            request->constrained_draws  = std::move(finished.constrained_draws);
            request->ablation_gate = finished.ablation_gate;
            request->expert_cache                = finished.expert_cache;
            request->cache_created_prompt_tokens = finished.cache_created_prompt_tokens;
            request->terminal_reason.reset();
            if (request->background && reason != FinishReason::Cancelled) {
                ++next_turn_counters_.completed;
            }
            // A reply that hands the client a tool call is followed by the conversation's next
            // turn once the tool has run: what that turn resumes from is held meanwhile, and so is what
            // the idle pass over such a turn leaves for it.
            if (tool_call_hold_.count() > 0 && reason != FinishReason::Cancelled &&
                (request->background ? request->after_tool_call : request->output.has_tool_calls())) {
                // Applied by the next admission pass's queue holds.
                tool_holds_end_ = Clock::now() + tool_call_hold_;
                resources_.hold_continuation(*instance_.program, *tool_holds_end_);
            }

            finish_engine_phase(boundary, EngineHostPhase::Boundary);
            // Completion clears the request's sequence: a held lane's is kept for its release.
            std::optional<SequenceHandle> held;
            if (transaction) { held = request->sequence; }
            complete_success(request, reason);
            if (transaction) {
                request->held_sequence = held; // the slot and lane follow once the transaction ends
            } else {
                remove_completed_slot(lane);
            }
            boundary = begin_host_phase();
            changed  = true;
        }
        if (changed) { publish_runtime_stats(); }
        return changed;
    }

    void cancel_active_requests(const std::array<bool, kMaximumConcurrency>& cancelled_at_boundary,
                                HostPhaseMeasurement& boundary) {
        if (instance_.program->has_context_transaction()) { return; }
        bool changed = false;
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            const auto& request = slots_[lane];
            // A held finished request is complete: settle_terminal_requests releases it.
            if (request == nullptr || request->held_sequence || !cancelled_at_boundary[lane]) { continue; }
            if (!request->sequence || !request->lane || request->lane->value != lane) {
                throw std::logic_error("active cancellation has no sequence binding");
            }
            // The terminal preview can fail on the Host: that fails this request alone, after its sequence is
            // released as a cancelled one is (commit_output's pattern).
            const std::exception_ptr refused = preview_cancelled_terminal(request->output);
            auto aborted = with_release_fault(testing::abort_fault_request(),
                                              [&] { return instance_.program->abort(*request->sequence); });
            if (aborted.status != ConsumeStatus::Consumed) {
                if (aborted.device_error) { std::rethrow_exception(aborted.device_error); }
                throw std::logic_error("a cancelled request could not be released");
            }
            note_device_error_after_release(aborted.device_error);
            request->generation_timings = aborted.timings;
            request->speculative_stats  = std::move(aborted.speculative);
            request->ablation_gate = aborted.ablation_gate;
            finish_engine_phase(boundary, EngineHostPhase::Boundary);
            if (refused) {
                std::string what = "unknown error";
                try {
                    std::rethrow_exception(refused);
                } catch (const std::exception& e) { what = e.what(); } catch (...) {}
                publish_diagnostic(diagnostics_, DiagnosticLevel::Error,
                                   "%s: failed 1 request; the Engine keeps serving", what.c_str());
                complete_error(request, refused);
                remove_completed_slot(lane);
            } else if (auto published = commit_output(lane, request, true)) {
                append_output(request, std::move(*published));
                complete_success(request, FinishReason::Cancelled);
                remove_completed_slot(lane);
            }
            boundary = begin_host_phase();
            changed  = true;
        }
        if (changed) { publish_runtime_stats(); }
    }

    // Completes a request that is in none of the worker's lists with `error`, whatever throws on the way: a completion
    // that fails (an allocation for its scheduling observation, say) still answers its consumer and returns its
    // capacity once (candidates EA-06).
    void complete_error_detached(const std::shared_ptr<Request>& request, const std::exception_ptr& error) noexcept {
        try {
            complete_error(request, error);
            return;
        } catch (...) {}
        answer_error(request, error);
        if (mark_completed(request)) { release_reserved_capacity(); }
    }

    [[nodiscard]] bool expire_pending_requests() {
        // The requests leaving the queue go into expiring_, whose room is taken before the first one leaves: a request
        // erased from pending_ is always one this function answers (candidates EA-06). The Engine reserves room for its
        // whole bound at startup, so the reserve below allocates nothing in practice.
        bool have_pending = false;
        {
            std::lock_guard lock(queue_mutex_);
            testing::engine_fault_point(testing::EngineFaultSite::ExpirySweep);
            expiring_.reserve(pending_.size());
            const auto now = Clock::now();
            for (auto it = pending_.begin(); it != pending_.end();) {
                if ((*it)->cancelled.load(std::memory_order_acquire)) {
                    expiring_.push_back({*it, false});
                    it = pending_.erase(it);
                } else if (now >= (*it)->deadline) {
                    expiring_.push_back({*it, true});
                    it = pending_.erase(it);
                } else {
                    ++it;
                }
            }
            have_pending = !pending_.empty();
        }
        if (expiring_.empty()) { return have_pending; }
        std::size_t done = 0;
        try {
            for (; done < expiring_.size(); ++done) {
                const auto& [request, expired] = expiring_[done];
                if (!expired) {
                    complete_detached_cancelled(request);
                } else {
                    complete_error(request, queue_timeout_error_);
                }
            }
        } catch (...) {
            const std::exception_ptr error = std::current_exception();
            for (; done < expiring_.size(); ++done) { complete_error_detached(expiring_[done].first, error); }
            expiring_.clear();
            throw;
        }
        expiring_.clear();
        request_admission_check();
        publish_runtime_stats();
        return have_pending;
    }

    void commit_pending(PendingBatch&& pending, std::span<const std::uint32_t> lane_indices,
                        bool decode_round,
                        const std::array<bool, kMaximumConcurrency>& cancelled_at_unit_start) {
        EnginePhaseScope phase(*this, EngineHostPhase::CommitOutput);
        const std::size_t row_count = lane_indices.size();
        if (row_count == 0 || row_count != pending.row_count() || pending.row_stride() == 0 ||
            (!pending.row_counts().empty() && pending.row_counts().size() != row_count) ||
            pending.tokens().size() < static_cast<std::size_t>(pending.row_stride()) * row_count) {
            (void)instance_.program->abort_pending(std::move(pending));
            throw std::logic_error("pending batch returned an invalid ragged layout");
        }

        std::array<CommitDecision, kMaximumConcurrency> decisions{};
        std::array<FinishReason, kMaximumConcurrency> finish_reasons{};
        std::array<ContinuationAction, kMaximumConcurrency> continuations{};
        std::array<std::size_t, kMaximumConcurrency> generated_sizes{};
        std::array<bool, kMaximumConcurrency> cancelled{};
        std::array<bool, kMaximumConcurrency> failed{};
        std::array<PendingRowFailure, kMaximumConcurrency> failures{};
        // A row whose output refused its tokens: released like a cancelled row, failed alone.
        std::array<std::exception_ptr, kMaximumConcurrency> refused{};
        bool generated_staged = false;
        std::array<std::shared_ptr<Request>, kMaximumConcurrency> terminal_requests{};
        std::array<std::uint32_t, kMaximumConcurrency> terminal_lanes{};
        std::array<FinishReason, kMaximumConcurrency> terminal_reasons{};
        std::size_t terminal_count    = 0;
        const auto rollback_generated = [&]() {
            for (std::size_t row = 0; row < row_count; ++row) {
                const auto& request = slots_[lane_indices[row]];
                if (request != nullptr) { request->output.discard_preview(); }
                if (generated_staged && request != nullptr &&
                    request->generated.size() >= generated_sizes[row]) {
                    request->generated.resize(generated_sizes[row]);
                }
            }
            generated_staged = false;
        };
        try {
            for (std::size_t row = 0; row < row_count; ++row) {
                const std::uint32_t lane = lane_indices[row];
                const auto& request      = slots_[lane];
                if (request == nullptr || !request->sequence || !request->lane ||
                    request->lane->value != lane || !request->budget) {
                    throw std::logic_error("pending row has no active Engine request");
                }
                if (decode_round) { ++request->host_timing.decode_rounds; }
                cancelled[row] = cancelled_at_unit_start[lane];
                failures[row]  = cancelled[row] ? PendingRowFailure::None : pending.row_failure(row);
                failed[row]    = failures[row] != PendingRowFailure::None;
                const std::int32_t raw_count =
                    pending.row_counts().empty() ? 1 : pending.row_counts()[row];
                if (raw_count <= 0 || raw_count > static_cast<std::int32_t>(pending.row_stride())) {
                    throw std::logic_error("pending row has an invalid licensed extent");
                }
                const std::uint32_t count = static_cast<std::uint32_t>(raw_count);
                const auto row_tokens     = pending.tokens().subspan(row * pending.row_stride(),
                                                                     static_cast<std::size_t>(count));
                generated_sizes[row]      = request->generated.size();
                if (failed[row]) {
                    decisions[row] = CommitDecision{.terminal = true, .failed = true};
                    continue;
                }
                if (cancelled[row]) {
                    // The terminal preview copies live decoder state and can fail on the Host: that fails this
                    // request alone, as a refused ordinary row does below; the row's decision is the same, so
                    // the Program still releases its lane.
                    refused[row]   = preview_cancelled_terminal(request->output);
                    decisions[row] = CommitDecision{
                        .accepted_tokens = 0,
                        .terminal        = true,
                        .cancelled       = true,
                    };
                    finish_reasons[row] = FinishReason::Cancelled;
                    continue;
                }
                OutputDecision decision;
                // The output session is this request's alone and its preview is discarded below, so
                // whatever it refuses (a grammar's refused token, an output decoder past a bound) fails
                // this row like a cancellation, as commit_output does for the commit.
                try {
                    decision = request->output.preview_model(
                        row_tokens, request->budget->remaining(), request->budget->limit_reason());
                } catch (const std::exception&) {
                    refused[row]   = std::current_exception();
                    cancelled[row] = true;
                    request->output.discard_preview();
                    decisions[row] = CommitDecision{
                        .accepted_tokens = 0,
                        .terminal        = true,
                        .cancelled       = true,
                    };
                    continue;
                }
                if (decision.accepted_tokens == 0 || decision.accepted_tokens > count ||
                    (!decision.finished() && decision.accepted_tokens != count) ||
                    (decision.finished() && decision.continuation != ContinuationAction::Decode) ||
                    (decision.prefix_execution_split_after &&
                     (*decision.prefix_execution_split_after == 0 ||
                      *decision.prefix_execution_split_after > decision.accepted_tokens))) {
                    throw std::logic_error("output policy returned an invalid licensed prefix");
                }
                decisions[row] = CommitDecision{
                    .accepted_tokens              = decision.accepted_tokens,
                    .terminal                     = decision.finished(),
                    .cancelled                    = false,
                    .prefix_execution_split_after = decision.prefix_execution_split_after,
                };
                finish_reasons[row] = decision.finish_reason;
                continuations[row]  = decision.continuation;
            }
            generated_staged = true;
            for (std::size_t row = 0; row < row_count; ++row) {
                const std::uint32_t accepted = decisions[row].accepted_tokens;
                if (accepted == 0) { continue; }
                const auto& request = slots_[lane_indices[row]];
                if (request->generated.size() > request->generated.capacity() ||
                    accepted > request->generated.capacity() - request->generated.size()) {
                    throw std::logic_error("admission did not reserve generated-token capacity");
                }
                const auto first = pending.tokens().begin() +
                                   static_cast<std::ptrdiff_t>(row * pending.row_stride());
                request->generated.insert(request->generated.end(), first,
                                          first + static_cast<std::ptrdiff_t>(accepted));
            }
        } catch (...) {
            const std::exception_ptr error = std::current_exception();
            rollback_generated();
            const auto discarded = instance_.program->abort_pending(std::move(pending));
            if (discarded.status != ConsumeStatus::Consumed) {
                std::string cause = "unknown error";
                try {
                    std::rethrow_exception(error);
                } catch (const std::exception& e) { cause = e.what(); } catch (...) {}
                throw std::logic_error("failed pending batch could not be discarded (after: " + cause + ")");
            }
            std::rethrow_exception(error);
        }

        std::optional<typename ModelContract::CommitResult> committed_storage;
        try {
            phase.pause_range();
            ProgramCallScope program_call(*this);
            auto committed = instance_.program->commit(
                std::move(pending), std::span<const CommitDecision>(decisions.data(), row_count),
                CommitObservation::ReleasedRowsOnly, &program_call.failed_timing());
            program_call.finish(committed.timing);
            committed_storage.emplace(std::move(committed));
            phase.resume_range();
        } catch (...) {
            rollback_generated();
            throw;
        }
        generated_staged = false;
        auto& committed  = *committed_storage;
        if (committed.row_count != row_count) {
            throw std::logic_error("Runtime commit result is not row aligned");
        }
        for (std::size_t row = 0; row < row_count; ++row) {
            const CommitDisposition expected =
                failed[row]               ? CommitDisposition::FailedReleased
                : cancelled[row]          ? CommitDisposition::CancelledReleased
                : decisions[row].terminal ? CommitDisposition::Finishable
                                          : CommitDisposition::Active;
            if (committed.rows[row].disposition != expected) {
                throw std::logic_error("Runtime commit row disposition is invalid");
            }
        }

        for (std::size_t row = 0; row < row_count; ++row) {
            const auto& request  = slots_[lane_indices[row]];
            auto& observed       = request->speculative_stats;
            const auto& counters = committed.rows[row].speculative_counters;
            cumulative_stats_.speculative_rounds += counters.rounds - observed.rounds;
            cumulative_stats_.speculative_draft_tokens +=
                counters.drafted_tokens - observed.drafted_tokens;
            cumulative_stats_.speculative_accepted_tokens +=
                counters.accepted_tokens - observed.accepted_tokens;
            cumulative_stats_.speculative_fallback_steps +=
                counters.fallback_steps - observed.fallback_steps;
            observed.rounds          = counters.rounds;
            observed.drafted_tokens  = counters.drafted_tokens;
            observed.accepted_tokens = counters.accepted_tokens;
            observed.fallback_steps  = counters.fallback_steps;
            if (cancelled[row] || failed[row]) {
                request->generation_timings = committed.rows[row].timings;
                request->speculative_stats  = std::move(committed.rows[row].speculative);
            }
        }

        if (decode_round) {
            ++cumulative_stats_.decode_rounds;
            cumulative_stats_.decode_row_rounds += row_count;
            const auto committed_at = Clock::now();
            for (std::size_t row = 0; row < row_count; ++row) {
                if (!cancelled[row]) {
                    cumulative_stats_.committed_decode_tokens += decisions[row].accepted_tokens;
                    slots_[lane_indices[row]]->committed_decode_tokens +=
                        decisions[row].accepted_tokens;
                    if (decisions[row].accepted_tokens != 0) {
                        slots_[lane_indices[row]]->last_progress = committed_at;
                    }
                }
            }
        }

        try {
            for (std::size_t row = 0; row < row_count; ++row) {
                const std::uint32_t lane     = lane_indices[row];
                const auto& request          = slots_[lane];
                const std::uint32_t accepted = decisions[row].accepted_tokens;
                if (failures[row] == PendingRowFailure::ConstraintDeadEnd) {
                    // A grammar whose compile beside the prefill failed reports that error.
                    const auto compile_error = request->output.constraint_failure();
                    complete_error(request, compile_error
                                                ? compile_error
                                                : std::make_exception_ptr(RequestError(
                                                      RequestErrorKind::ConstraintDeadEnd,
                                                      "grammar has no valid next token")));
                    remove_completed_slot(lane);
                    continue;
                }
                if (failures[row] == PendingRowFailure::NonFiniteLogits) {
                    // A numerical failure of this request's execution, not of its input.
                    publish_diagnostic(diagnostics_, DiagnosticLevel::Error,
                                       "the model produced non-finite logits: failed 1 request; "
                                       "the Engine keeps serving");
                    complete_error(request, std::make_exception_ptr(std::runtime_error(
                                                "the model produced non-finite logits (NaN or "
                                                "infinity); the request was not completed")));
                    remove_completed_slot(lane);
                    continue;
                }
                if (failures[row] == PendingRowFailure::UnpackableKv) {
                    // The packed BF16 KV storage (--kv-dtype bf16p, or Inkling 2's --kv-window-dtype bf16p) cannot
                    // hold one of this request's K or V rows exactly.
                    publish_diagnostic(diagnostics_, DiagnosticLevel::Error,
                                       "a K or V row has no bf16p packed form: failed 1 request; the Engine "
                                       "keeps serving");
                    complete_error(request, std::make_exception_ptr(std::runtime_error(
                                                "a K or V row of this request has more values outside its "
                                                "exponent window than the bf16p packing can store exactly; the "
                                                "request was not completed (bf16 stores every row: --kv-dtype "
                                                "bf16, and for Inkling 2's sliding windows --kv-window-dtype "
                                                "bf16)")));
                    remove_completed_slot(lane);
                    continue;
                }
                if (refused[row]) {
                    std::string what = "unknown error";
                    try {
                        std::rethrow_exception(refused[row]);
                    } catch (const std::exception& e) { what = e.what(); } catch (...) {}
                    publish_diagnostic(diagnostics_, DiagnosticLevel::Error,
                                       "%s: failed 1 request; the Engine keeps serving",
                                       what.c_str());
                    complete_error(request, refused[row]);
                    remove_completed_slot(lane);
                    continue;
                }
                if (!cancelled[row]) { request->budget->commit(accepted); }
                update_recovery(request, cancelled[row]);
                auto published = commit_output(lane, request, cancelled[row]);
                if (!published) { continue; }
                auto timing = record_committed_output(request, accepted);
                append_output(request, std::move(*published), std::move(timing), &phase);
                if (decisions[row].terminal) {
                    if (cancelled[row]) {
                        terminal_requests[terminal_count] = request;
                        terminal_lanes[terminal_count]    = lane;
                        terminal_reasons[terminal_count]  = finish_reasons[row];
                        ++terminal_count;
                    } else {
                        request->model_state     = EngineRequestState::ModelFinished;
                        request->terminal_reason = finish_reasons[row];
                    }
                } else {
                    request->model_state =
                        continuations[row] == ContinuationAction::ApplyTargetControl
                            ? EngineRequestState::ControlReady
                            : EngineRequestState::DecodeReady;
                }
            }
        } catch (...) {
            phase.finish();
            for (std::size_t index = 0; index < terminal_count; ++index) {
                complete_success(terminal_requests[index], terminal_reasons[index]);
                remove_completed_slot(terminal_lanes[index]);
            }
            throw;
        }
        phase.finish();
        for (std::size_t index = 0; index < terminal_count; ++index) {
            complete_success(terminal_requests[index], terminal_reasons[index]);
            remove_completed_slot(terminal_lanes[index]);
        }
    }

    // `grouped`: a prefill group's lane (run_prefill_group), whose completion the group's one pending batch commits.
    void
    resolve_prefill_progress(const std::shared_ptr<Request>& request,
                             typename ModelContract::PrefillProgress&& progress,
                             const std::array<bool, kMaximumConcurrency>& cancelled_at_unit_start,
                             bool grouped = false) {
        EnginePhaseScope phase(*this, EngineHostPhase::CommitOutput);
        ++cumulative_stats_.host_work.prefill_units;
        ++request->host_timing.prefill_units;
        cumulative_stats_.computed_prefill_tokens += progress.processed_prompt_tokens;
        request->prefill_work_tokens += progress.processed_prompt_tokens;
        // --dynamic-ablation (Inkling 2, Qwen3.8-27B): a cut pass's positions below those the request had counted,
        // computed again: the server's prefill work, not the request's computed prompt.
        cumulative_stats_.computed_prefill_tokens += progress.recut_prompt_tokens;
        request->prefill_work_tokens += progress.recut_prompt_tokens;
        if (request->background) { next_turn_counters_.tokens += progress.processed_prompt_tokens; }
        if (!request->admitted_begin) {
            throw std::logic_error("prefill progress has no committed admission summary");
        }
        const BeginSummary& begin = *request->admitted_begin;
        if (begin.reused_prompt_tokens > begin.prompt_tokens) {
            throw std::logic_error("admitted prefix exceeds its prompt");
        }
        const std::uint32_t suffix_tokens = begin.prompt_tokens - begin.reused_prompt_tokens;
        if (request->computed_prompt_tokens > suffix_tokens ||
            progress.processed_prompt_tokens > suffix_tokens - request->computed_prompt_tokens) {
            throw std::logic_error("prefill unit exceeded the admitted prompt suffix");
        }
        request->computed_prompt_tokens += progress.processed_prompt_tokens;
        // A Program that rewinds a prompt after the unit (--dynamic-ablation on Inkling 2 and the 27B: a gated prompt
        // prefilled again with the cut) takes those positions back, so the monitor's progress, the scheduler's remaining
        // work and the final computed count follow the pass that completes it (the stream's prompt_progress holds its
        // frontier instead: publish_prompt_progress).
        const bool rewound = progress.rewound_prompt_tokens != 0;
        if (progress.rewound_prompt_tokens > request->computed_prompt_tokens || (progress.complete && rewound)) {
            throw std::logic_error("prefill unit rewound more than the request computed, or completed");
        }
        request->computed_prompt_tokens -= progress.rewound_prompt_tokens;
        if (progress.complete && request->computed_prompt_tokens != suffix_tokens) {
            throw std::logic_error("completed prefill did not reach the admitted prompt frontier");
        }
        if (progress.processed_prompt_tokens != 0 || rewound) {
            request->last_progress = Clock::now();
            publish_prompt_progress(request);
            publish_progress_observation(request);
        }
        // Between a long prompt's calls (Qwen4: after each layer-walk span) the frames it borrows
        // can be returned, so a request waiting for KV growth need not wait for the whole prompt
        // (GitHub #24: admitted after the first 65,536-token span instead of expiring in the queue).
        // A snapshot this unit published may be the one a queued request waits for (a sibling's tap where
        // their prompts diverge, hybrid-prefix-cache-spec §12.2): it is quoted again now, not when this
        // prompt completes. While a request waits for a sibling every prefill boundary re-arms admission,
        // so one whose sibling passed the target without publishing (a tap skipped for lack of room)
        // stops waiting there too.
        if (progress.capacity_released || progress.snapshot_published || sibling_wait_) { request_admission_check(); }
        if constexpr (kFeatures.ablation_rebind.built) {
            if (progress.ablation_restart) {
                if (progress.complete || grouped) {
                    throw std::logic_error("a prompt the gate cut completed, or ran in a prefill group");
                }
                request->ablation_pause_due = true; // paused at the next cycle's boundary (start_ablation_pauses)
            }
        }
        if (!progress.complete) {
            if (testing::take_prompt_pause(request->computed_prompt_tokens)) { request->ablation_pause_due = true; }
            return;
        }
        if (!request->lane || grouped == progress.pending.has_value()) {
            throw std::logic_error("completed prefill has no lane or pending token");
        }
        if (!request->admitted_begin || progress.summary != *request->admitted_begin) {
            throw std::logic_error("runtime Begin summary differs from committed admission");
        }
        const std::uint32_t lane = request->lane->value;
        request->begin           = progress.summary;
        request->readout         = std::move(progress.readout);
        if (grouped) { return; }
        const std::array<std::uint32_t, 1> lanes{lane};
        phase.finish();
        commit_pending(std::move(*progress.pending), lanes, false, cancelled_at_unit_start);
        progress.pending.reset();
        // A completed prompt returns what its prefill held (Qwen4 lends expert frames to a long
        // prompt), which a request waiting for KV growth may need.
        request_admission_check();
    }

    // Returns whether the unit completed its prompt.
    bool run_prefill_step(std::uint32_t lane,
                          const std::array<bool, kMaximumConcurrency>& cancelled_at_unit_start) {
        nvtx::ScopedRange prefill_range(nvtx::Name::Prefill, nvtx::Category::Prefill);
        EnginePhaseScope setup(*this, EngineHostPhase::CommitOutput);
        const auto request = slots_[lane];
        if (request == nullptr || !request->is_prefilling()) {
            throw std::logic_error("staged prefill lane has invalid request state");
        }
        if (!request->sequence) {
            throw std::logic_error("prefill request has no sequence handle");
        }
        setup.finish();
        RoundMasks masks;
        masks.outputs[0]    = &request->output;
        auto* provider      = masks.needed(0) ? &masks : nullptr;
        const bool foreseen = instance_.program->prefill_may_complete(*request->sequence);
        ProgramCallScope program_call(*this);
        auto progress = instance_.program->advance_prefill(*request->sequence,
                                                           &program_call.failed_timing(), provider);
        program_call.finish(progress.timing);
        if (!request->first_output_timing) {
            record_execution_work(request->prefill_work, progress.timing);
        }
        const bool complete = progress.complete;
        if (complete && !foreseen) { testing::unforeseen_prompt_ends().fetch_add(1, std::memory_order_relaxed); }
        resolve_prefill_progress(request, std::move(progress), cancelled_at_unit_start);
        publish_runtime_stats();
        return complete;
    }

    // Whether the lane's request may be in a prefill group: prefilling its own prompt (not a Replay), a client's (not
    // the idle next-turn pass), live and runnable (not cancelled, pausing, held by a context transaction or waiting
    // for its grammar).
    [[nodiscard]] bool prefill_groupable(std::uint32_t lane) const {
        const auto& request = slots_[lane];
        return request && request->sequence && request->is_prefilling() && !request->is_replaying() &&
               !request->background && request->model_state != EngineRequestState::Pausing &&
               !request->cancelled.load(std::memory_order_acquire) &&
               !instance_.program->context_blocks(*request->sequence) && !request->output.constraint_pending();
    }

    // One prompt call of the lanes' prefill units (`lanes[0]` the permit's), each lane's progress resolved as
    // run_prefill_step resolves it, and the lanes that completed their prompt committed together.
    void run_prefill_group(std::span<const std::uint32_t> lanes,
                           const std::array<bool, kMaximumConcurrency>& cancelled_at_unit_start) {
        nvtx::ScopedRange prefill_range(nvtx::Name::Prefill, nvtx::Category::Prefill);
        EnginePhaseScope setup(*this, EngineHostPhase::CommitOutput);
        std::vector<std::shared_ptr<Request>> requests;
        std::vector<SequenceHandle> sequences;
        RoundMasks masks;
        bool masked = false;
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            const auto request = slots_[lanes[row]];
            if (request == nullptr || !request->is_prefilling() || !request->sequence) {
                throw std::logic_error("staged prefill group lane has invalid request state");
            }
            requests.push_back(request);
            sequences.push_back(*request->sequence);
            masks.outputs[row] = &request->output;
            masked             = masked || masks.needed(row);
        }
        setup.finish();
        ProgramCallScope program_call(*this);
        auto progress = instance_.program->advance_prefill_group(sequences, &program_call.failed_timing(),
                                                                  masked ? &masks : nullptr);
        program_call.finish(progress.timing);
        cumulative_stats_.host_work.prefill_shared_units += lanes.size() - 1;
        try {
            if (progress.lanes.size() != lanes.size()) {
                throw std::logic_error("prefill group progress has a row count other than its lanes'");
            }
            std::array<std::uint32_t, kMaximumConcurrency> completed{};
            for (std::size_t i = 0; i < progress.completed.size(); ++i) {
                if (progress.completed[i] >= lanes.size() || !progress.lanes[progress.completed[i]].complete) {
                    throw std::logic_error("prefill group names a completed row that did not complete");
                }
                completed[i] = lanes[progress.completed[i]];
            }
            for (std::size_t row = 0; row < lanes.size(); ++row) {
                if (!requests[row]->first_output_timing) {
                    record_execution_work(requests[row]->prefill_work, progress.timing);
                }
                resolve_prefill_progress(requests[row], std::move(progress.lanes[row]), cancelled_at_unit_start, true);
            }
            if (progress.completed.empty() != !progress.pending) {
                throw std::logic_error("prefill group's pending batch disagrees with its completed rows");
            }
            if (progress.pending) {
                auto pending = std::move(*progress.pending);
                progress.pending.reset();
                commit_pending(std::move(pending), std::span<const std::uint32_t>(completed.data(), progress.completed.size()),
                               false, cancelled_at_unit_start);
                // A completed prompt returns what its prefill held, which a request waiting for KV growth may need.
                request_admission_check();
            }
        } catch (...) {
            if (progress.pending) { (void)instance_.program->abort_pending(std::move(*progress.pending)); }
            throw;
        }
        publish_runtime_stats();
    }

    void ensure_base_plan(const std::shared_ptr<Request>& request) {
        if (!request->base_plan) {
            // The proposal-only ngram view binds once, before the prompt moves into its plan;
            // replay after a pause reuses the same snapshot.
            if (ngram_archive_) {
                request->ngram_archive =
                    request->prompt.bind_ngram(*ngram_archive_, request->options.ngram_session);
            }
            request->base_plan.emplace(instance_.program->plan_request(std::move(request->prompt),
                                                                       request->options.execution));
            const auto& summary = request->base_plan->summary();
            request->budget.emplace(summary.effective_output_tokens,
                                    summary.effective_limit_reason);
            request->generated.reserve(summary.effective_output_tokens);
        }
    }

    // A free lane `request` may bind: decision lanes take only decisions (resource-scheduling §5.4).
    [[nodiscard]] std::optional<std::uint32_t> free_lane(bool decision) const noexcept {
        return Scheduling::free_lane(max_concurrency_, decision_lanes_, decision,
                                     [this](std::uint32_t lane) {
                                         return !slots_[lane] &&
                                                (!materializing_ ||
                                                 materializing_->destination.value != lane);
                                     });
    }

    [[nodiscard]] bool resident_empty() const noexcept {
        return !materializing_ &&
               std::all_of(slots_.begin(), slots_.end(), [](const auto& p) { return !p; });
    }

    void record_context_work(const typename ModelContract::ContextProgress& progress);

    bool progress_context_transaction(HostPhaseMeasurement& boundary) {
        if (!instance_.program->has_context_transaction()) { return false; }
        const auto owner = materializing_ ? materializing_->request : context_owner_;
        const auto cancellation =
            owner ? CancellationFlagView{&owner->cancelled} : CancellationFlagView{};
        auto progress = [&] {
            const UnitClock::Scope clock(unit_clock_);
            return instance_.program->poll_context(cancellation);
        }();
        if (!progress.complete) { return progress.advanced; }
        record_context_work(progress);
        if (owner && progress.request_timings) {
            owner->generation_timings = *progress.request_timings;
            owner->speculative_stats  = std::move(progress.request_speculative);
        }
        if (materializing_) {
            // Copied, not moved: materializing_ keeps the request until it is installed in its slot below, so an
            // exception on the way (the Restored observation allocates) reaches fail_all_locked with the request still
            // findable there, and its waiter gets a terminal error rather than waiting on a worker that has exited
            // (candidates RX-133).
            const MaterializingRequest control = *materializing_;
            const auto& request               = control.request;
            if (!progress.published) {
                // Cleared first: completing the request publishes the runtime stats, which list materializing_'s
                // request.
                materializing_.reset();
                complete_detached_cancelled(request);
                request_admission_check();
                return true;
            }
            request->lane     = control.destination;
            request->sequence = progress.sequence;
            if (!request->sequence) {
                throw std::logic_error("binding completed without a native sequence");
            }
            request->model_state = progress.replaying ? EngineRequestState::Replay
                                   : control.resumed  ? request->resume_phase
                                                      : EngineRequestState::Prefill;
            if (progress.replaying) {
                request->replayed_tokens_at_restore = request->replayed_tokens;
                request->restore_reused_tokens      = control.summary.reused_prompt_tokens;
            }
            if (control.resumed) {
                // The prefix cache may hold a snapshot at the paused frontier itself: the request
                // then resumes from it without replay. A resume that reused nothing (a request without the
                // prefix cache, paused in its prefill, starts again from the root) restored no snapshot (RX-933).
                if (!progress.replaying && control.summary.reused_prompt_tokens != 0) {
                    ++cumulative_stats_.snapshot_restores;
                    ++request->snapshot_restores;
                }
                request->suspended.reset();
                request->recovery_pending = instance_.program->recovery_pending(*request->sequence);
                if (request->paused_at) {
                    request->paused_ns += elapsed_ns(*request->paused_at, Clock::now());
                }
                request->paused_at.reset();
                scheduler_.restored(request->id);
                observe_scheduling(request, GenerationSchedulingTransition::Restored);
            } else {
                request->initial_binding_ns = elapsed_ns(*request->admitted_at, Clock::now());
                if (control.summary.reused_prompt_tokens) {
                    ++cumulative_stats_.prefix_selections;
                } else {
                    ++cumulative_stats_.root_selections;
                }
                cumulative_stats_.reused_prompt_tokens += control.summary.reused_prompt_tokens;
                cumulative_stats_.prompt_tokens += control.summary.prompt_tokens;
                cumulative_stats_.last_selected_frontier_tokens =
                    control.summary.reused_prompt_tokens;
                // Generation start was published when the first binding obtained its resources.
            }
            finish_engine_phase(boundary, EngineHostPhase::Boundary);
            slots_[control.destination.value] = request;
            materializing_.reset();
            boundary = begin_host_phase();
        } else if (context_owner_) {
            // The only other transaction is a pause.
            const auto request = context_owner_;
            if (request->model_state != EngineRequestState::Pausing) {
                throw std::logic_error("a context transaction completed without a pausing owner");
            }
            const auto lane = request->lane->value;
            if (!progress.published) {
                finish_engine_phase(boundary, EngineHostPhase::Boundary);
                slots_[lane].reset();
                request->lane.reset();
                request->sequence.reset();
                context_owner_.reset();
                complete_detached_cancelled(request);
                request_admission_check();
                boundary = begin_host_phase();
                return true;
            }
            request->suspended      = std::move(progress.paused);
            request->model_state    = EngineRequestState::Paused;
            request->recovery_route = GenerationRecoveryRoute::Replay;
            observe_scheduling(request, GenerationSchedulingTransition::Paused);
            // A paused request keeps its place in the service turns (Scheduler::progress_owner):
            // it is restored when its turn comes.
            paused_.push_back(request);
            std::sort(paused_.begin(), paused_.end(),
                      [](const auto& a, const auto& b) { return a->id < b->id; });
            finish_engine_phase(boundary, EngineHostPhase::Boundary);
            slots_[lane].reset();
            request->lane.reset();
            request->sequence.reset();
            request_admission_check();
            boundary = begin_host_phase();
            context_owner_.reset();
        }
        request_admission_check();
        return true;
    }

    // Evicts cached prefix blocks to cover `shortage`; when the cache cannot and `allow_pause`,
    // pauses a resident for the turn's progress owner (Scheduler::preemption_victim).
    bool reclaim(ContextResourceUsage shortage, bool allow_pause) {
        if (!shortage.state_slots && !shortage.main_kv_pages && !shortage.backend_kv_pages) {
            return false;
        }
        const auto progress = resources_.reclaim(*instance_.program, shortage);
        if (progress != ReclaimProgress::Blocked) {
            if (progress == ReclaimProgress::Changed) { request_admission_check(); }
            return true;
        }
        return allow_pause && pause_reclaim_victim();
    }

    // The tokens a pause of the resident on `lane` would recompute on its resume (the Program's
    // prediction), so a pressure turn pauses the resident whose resume restores its own state.
    [[nodiscard]] auto pause_cost() const noexcept {
        return [this](std::uint32_t lane) noexcept -> std::uint32_t {
            const auto& request = slots_[lane];
            return request && request->sequence ? instance_.program->pause_replay_tokens(*request->sequence) : 0U;
        };
    }

    // Pauses the progress owner's victim, the next one when a resident cannot pause now. `general`: the
    // owner needs a general lane (it is not a decision), so the decision lanes' residents are passed over.
    bool pause_reclaim_victim(bool general = false) {
        std::vector<std::uint32_t> skipped;
        if (general) {
            for (std::uint32_t lane = max_concurrency_ - std::min(decision_lanes_, max_concurrency_);
                 lane < max_concurrency_; ++lane) {
                skipped.push_back(lane);
            }
        }
        while (const auto victim = scheduler_.preemption_victim(slots_, max_concurrency_, skipped, pause_cost())) {
            if (pause_resident(*victim)) { return true; }
            if (instance_.program->has_context_transaction()) { return false; }
            skipped.push_back(*victim);
        }
        return false;
    }

    // --dynamic-ablation (Qwen3.8-27B): pauses the lanes whose prompt the gate cut (Request::ablation_pause_due), while
    // no context transaction is open (else at a later cycle; the Program runs no unit of such a lane meanwhile,
    // context_blocks). Their resume restarts the prompt with the cut. Returns whether one started.
    bool start_ablation_pauses() {
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            const auto& request = slots_[lane];
            if (!request || !request->ablation_pause_due || !request->sequence) { continue; }
            if (request->cancelled.load(std::memory_order_acquire)) { continue; } // its cancellation releases it
            if (!pause_resident(lane, false)) { return false; } // one context transaction at a time
            // Paused requests are restored by the service turns (Scheduler::progress_owner): the request takes one that
            // ends with its restore, so fresh requests wait for no quantum of service nobody is short for.
            scheduler_.require_restart(request->id);
            return true;
        }
        return false;
    }

    // A paused request keeps its ledger; its resume binding restores from the deepest cached
    // state and replays the rest. `preemption`: a resource-pressure pause (counted); else a model's own restart.
    bool pause_resident(std::uint32_t lane, bool preemption = true) {
        if (instance_.program->has_context_transaction()) { return false; }
        auto request = slots_[lane];
        ProgramCallScope call(*this);
        const auto pause_started = Clock::now();
        if (!instance_.program->start_pause(*request->sequence, &call.failed_timing())) {
            return false;
        }
        call.finish(call.failed_timing());
        if (!request->is_replaying()) { request->resume_phase = request->model_state; }
        request->model_state = EngineRequestState::Pausing;
        request->paused_at   = pause_started;
        // Any pause is a gate-cut lane's restart (its resume binds by the cut's keys).
        request->ablation_pause_due = false;
        if (preemption) {
            ++request->preemption_count;
            ++cumulative_stats_.preemptions;
            scheduler_.preempted();
        }
        request->recovery_route = GenerationRecoveryRoute::None;
        observe_scheduling(request, GenerationSchedulingTransition::PauseStarted, pause_started);
        context_owner_ = request;
        return true;
    }

    void finish_source_wait(const std::shared_ptr<Request>& request,
                            Clock::time_point now) noexcept {
        if (!request->source_wait_started) { return; }
        request->admission.source_wait_seconds +=
            static_cast<double>(elapsed_ns(*request->source_wait_started, now)) * 1.0e-9;
        request->source_wait_started.reset();
    }

    // A fresh request waiting with a useful source accrues source-wait time until it binds.
    void note_source_wait(const std::shared_ptr<Request>& request, const SourceCandidate& source,
                          bool restoring) {
        if (restoring) { return; }
        if (source.reused_tokens && !request->source_wait_started) {
            request->source_wait_started = Clock::now();
        } else if (!source.reused_tokens) {
            finish_source_wait(request, Clock::now());
        }
    }

    // Hybrid prefix cache: copies the queued requests' Host-only blocks into spare Device cache
    // (hybrid-prefix-cache-spec §6.6): the FIFO head's, then the request's behind it. Paused requests are not
    // targets: a paused request's history copied back while the lanes that paused it still run took the pages
    // they grow into, and two such requests then paused each other in turn (§16.14). A target is prefetched for
    // once an admission scan has planned it.
    void prefetch_waiting() {
        if constexpr (kFeatures.queue_prefetch.built) {
            if (instance_.program->has_context_transaction()) { return; }
            std::array<std::shared_ptr<Request>, kPrefetchTargets> waiting;
            std::size_t count = 0;
            {
                std::lock_guard lock(queue_mutex_);
                for (const auto& request : pending_) {
                    if (count == kPrefetchTargets) { break; }
                    if (request->cancelled.load(std::memory_order_acquire)) { continue; }
                    waiting[count++] = request;
                }
            }
            std::array<typename ResourceManagement::PrefetchTarget, kPrefetchTargets> targets;
            std::size_t planned = 0;
            for (std::size_t index = 0; index < count; ++index) {
                const auto& request = waiting[index];
                if (!request->base_plan) { continue; }
                targets[planned++] = {.id = request->id, .base = &*request->base_plan, .position = index};
            }
            resources_.prefetch_waiting(*instance_.program, std::span(targets.data(), planned));
        }
    }

    // Hybrid prefix cache: the sources of the requests waiting for admission are evicted last, the
    // request furthest back first (hybrid-prefix-cache-spec §9.6). Paused requests restore before
    // fresh ones, so they come first. A request no admission pass has planned yet is skipped.
    void hold_queued_sources() {
        // Tool-call holds share the queue holds' ranks, after every queued request.
        if (!queue_holds_ && tool_call_hold_.count() == 0) { return; }
        // The worker's scratch, kept across cycles (candidates EA-14: four fresh vectors every active cycle, even when
        // the manager then finds the queue unchanged). Cleared on every exit, so no owner outlives the call.
        HoldScratch& scratch = hold_scratch_;
        struct Clear {
            HoldScratch& scratch;
            ~Clear() {
                scratch.queue.clear();
                scratch.ids.clear();
                scratch.bases.clear();
                scratch.resumes.clear();
            }
        } const clear{scratch};
        if (queue_holds_) {
            scratch.queue.assign(paused_.begin(), paused_.end());
            std::lock_guard lock(queue_mutex_);
            scratch.queue.insert(scratch.queue.end(), pending_.begin(), pending_.end());
        }
        for (const auto& request : scratch.queue) {
            if (!request->base_plan || request->cancelled.load(std::memory_order_acquire)) {
                continue;
            }
            scratch.ids.push_back(request->id);
            scratch.bases.push_back(&*request->base_plan);
            scratch.resumes.push_back(request->suspended ? &*request->suspended : nullptr);
        }
        resources_.hold_queue(*instance_.program, scratch.ids, scratch.bases, scratch.resumes);
    }

    // The prefix cache's SSD tier (hybrid-prefix-cache-spec §5.7): landed transfers are applied and
    // its write-back continued every cycle; a landed promotion lets the request waiting for it be
    // quoted again.
    void poll_storage() {
        if (instance_.program->hybrid_poll_storage()) { request_admission_check(); }
    }

    [[nodiscard]] bool source_pending() const noexcept { return instance_.program->hybrid_source_pending(); }

    // Fails a waiting (fresh or paused) request that admission can never serve, alone: as a worker
    // error it would fail the whole Engine.
    void fail_unadmittable(const std::shared_ptr<Request>& request, bool restoring,
                           std::exception_ptr error) {
        if (restoring) {
            std::erase(paused_, request);
        } else {
            std::lock_guard lock(queue_mutex_);
            std::erase(pending_, request);
        }
        // In no list now: answered whatever the completion throws (candidates RX-310).
        complete_error_detached(request, error);
        request_admission_check();
        publish_runtime_stats();
    }

    // Plans a waiting request at its first admission scan. A request the Program refuses to plan (its own
    // input: a constraint these EngineOptions cannot serve, a media item its workspace cannot hold) fails
    // alone, as an unadmittable one does: planning reads the request and no shared state, so nothing else
    // is undone. False then. A device fault is never one request's and still fails the Engine.
    [[nodiscard]] bool plan_or_fail(const std::shared_ptr<Request>& request, bool restoring) {
        try {
            ensure_base_plan(request);
            return true;
        } catch (const DeviceMemoryExhausted&) {
            throw;
        } catch (const RecoverableExecutionError&) {
            throw;
        } catch (const std::exception& error) {
            publish_diagnostic(diagnostics_, DiagnosticLevel::Warning,
                               "%s: the request cannot be planned and failed; the Engine keeps serving",
                               error.what());
            fail_unadmittable(request, restoring, std::current_exception());
            return false;
        }
    }

    // The admission trace (Debug): the sources the Program offered the request, in its order with the
    // one tried marked `*`, and what became of it. A line repeats only when it changes, so a request
    // waiting across scans logs its wait once.
    // `outcome` is a string or a callable returning one: a callable is run only while the trace is shown, as the
    // whole line is (nothing is formatted with no observer for Debug), and a line that cannot be built is dropped,
    // so the trace never fails the worker between a reservation and its hand-off (candidates RX-311).
    template <class Outcome>
    void trace_admission(Request& request, const AdmissionDecision& decision, Outcome&& outcome) noexcept {
        const auto path_name = [](PrefixReusePath path) {
            switch (path) {
            case PrefixReusePath::HybridEndpoint: return "endpoint";
            case PrefixReusePath::HybridSnapshot: return "snapshot";
            case PrefixReusePath::Root: break;
            }
            return "root";
        };
        publish_trace(diagnostics_, request.admission_trace, [&]() -> std::string {
            std::string line = "admission req " + std::to_string(request.id) +
                               (decision.restoring ? " resume" : " fresh") + ", prompt " +
                               std::to_string(request.base_plan ? request.base_plan->summary().prompt_tokens : 0U) +
                               ": sources";
            for (std::size_t index = 0; index < decision.sources.size(); ++index) {
                const SourceCandidate& source = decision.sources[index];
                line += index == 0 ? " " : ", ";
                if (index == decision.current) { line += '*'; }
                line += std::to_string(source.reused_tokens);
                line += ' ';
                line += path_name(source.reused_tokens != 0 ? source.reuse_path : PrefixReusePath::Root);
            }
            if (!decision.sources.empty() && decision.sources.front().cached_block_tokens != 0) {
                line += " (cached blocks " + std::to_string(decision.sources.front().cached_block_tokens) + ')';
            }
            line += "; ";
            if constexpr (std::is_invocable_v<Outcome&>) {
                line += outcome();
            } else {
                line += outcome;
            }
            return line;
        });
    }

    // The trace of a request that was not quoted (every lane is taken), logged once as trace_admission's lines.
    void trace_waiting(Request& request, const char* outcome) noexcept {
        publish_trace(diagnostics_, request.admission_trace, [&]() -> std::string {
            return "admission req " + std::to_string(request.id) + " fresh, prompt " +
                   std::to_string(request.base_plan ? request.base_plan->summary().prompt_tokens : 0U) + ": " +
                   outcome;
        });
    }

    [[nodiscard]] static std::string shortage_text(const ContextResourceUsage& shortage) {
        return "short state " + std::to_string(shortage.state_slots) + ", main KV " +
               std::to_string(shortage.main_kv_pages) + ", backend KV " + std::to_string(shortage.backend_kv_pages) +
               " pages";
    }

    // A paused request whose client cancelled leaves the paused list and is answered once, as the cycle's paused sweep
    // does; false when it is not cancelled. Only called with no context transaction open.
    bool settle_cancelled_paused(const std::shared_ptr<Request>& request_ref) {
        if (!request_ref->cancelled.load(std::memory_order_acquire)) { return false; }
        const std::shared_ptr<Request> request = request_ref; // the paused list's entry may be the one erased
        admission_decision_.reset();
        request->suspended.reset();
        std::erase(paused_, request);
        complete_detached_cancelled(request);
        request_admission_check();
        publish_runtime_stats();
        return true;
    }

    // `restoring`: restores the paused progress owner (Scheduler::progress_owner), pausing a
    // resident for its lane or capacity; otherwise admits a fresh request.
    bool try_admit_one(bool restoring) {
        if (instance_.program->has_context_transaction()) { return false; }
        const auto owner = scheduler_.progress_owner();
        const auto suspended =
            restoring ? std::find_if(paused_.begin(), paused_.end(),
                                     [&](const auto& request) { return request->id == owner; })
                      : paused_.end();
        if (restoring && suspended == paused_.end()) { return false; }
        // A paused request its client cancelled since the cycle's sweep is settled here, before it pauses a resident
        // for its lane or is quoted and restored (DR RX-1167).
        if (restoring && settle_cancelled_paused(*suspended)) { return true; }
        // The owner needs a lane: the resident whose pause recomputes least, the next one when it cannot
        // pause now (while the owner is paused no resident reserves a unit, so a victim that refused would
        // never reach a boundary where it can). A paused request that is not a decision needs a general
        // lane, so pausing a decision lane's resident would not seat it.
        if (restoring && !free_lane((*suspended)->is_decision())) {
            return pause_reclaim_victim(!(*suspended)->is_decision());
        }
        if (admission_decision_ && (admission_decision_->restoring != restoring ||
                                    (restoring && *suspended != admission_decision_->request))) {
            admission_decision_.reset();
        }
        // A decision is only ever kept across a pause it started, which frees a lane (a general one for a
        // request that is not a decision): without a lane its request could not bind below.
        if (admission_decision_ && !free_lane(admission_decision_->request->is_decision())) {
            admission_decision_.reset();
        }
        std::vector<std::shared_ptr<Request>> candidates;
        if (admission_decision_) {
            candidates.push_back(admission_decision_->request);
        } else if (restoring) {
            candidates.push_back(*suspended);
        } else {
            std::lock_guard lock(queue_mutex_);
            candidates = scheduler_.fresh_candidates(pending_, max_concurrency_);
        }
        for (const auto& request : candidates) {
            auto lane = free_lane(request->is_decision());
            // The FIFO allowance (resource-scheduling §5.4): a decision bound to a decision lane while every
            // general lane is busy takes nothing a waiting request could use, so it charges nobody and passes
            // even a spent allowance; any other admission charges the requests that arrived before it and
            // may not pass a spent one (it waits as for a lane).
            // Judged once, when the admission decision is made; a kept one (its binding's context transaction spans
            // cycles) keeps its judgement and its lane check above.
            bool charges = true;
            if (admission_decision_) {
                charges = admission_decision_->charges;
            } else if (lane && !restoring) {
                const std::uint32_t general = max_concurrency_ - std::min(decision_lanes_, max_concurrency_);
                if (request->is_decision() && *lane >= general && !free_lane(false)) {
                    charges = false;
                } else {
                    std::lock_guard lock(queue_mutex_);
                    if (Scheduling::passes_spent(pending_, *request, max_concurrency_)) { lane.reset(); }
                }
            }
            if (!admission_decision_) {
                if (!restoring) {
                    scheduler_.admission_candidate_checked(request->id);
                    if (request->admission_generation == admission_generation_) { continue; }
                    request->admission_generation = admission_generation_;
                }
                if (!plan_or_fail(request, restoring)) { return true; }
                if (!lane) {
                    // Every lane is taken, so no source can bind: the request is planned (its queue hold
                    // and the head's prefetch read the plan) and not quoted. A quote walks the prompt's
                    // path and waits for a prefetch landing on it (the head's own, started for this very
                    // wait), which held the residents' decode for a request that could not start. It is
                    // quoted when a lane frees (remove_completed_slot starts a new scan).
                    trace_waiting(*request, "waits for a lane");
                    continue;
                }
                std::vector<SourceCandidate> sources = resources_.candidates(
                    *instance_.program, *request->base_plan, restoring ? &*request->suspended : nullptr);
                if (sources.empty() && source_pending()) {
                    // Its source is being read from the SSD tier (hybrid-prefix-cache-spec §5.7): it
                    // waits for that read, whose landing starts a new scan (poll_storage).
                    if (restoring) { return false; }
                    continue;
                }
                // No source and no read: it waits for a prefilling sibling's snapshot (§12.2). Each of the
                // sibling's prefill boundaries quotes it again (resolve_prefill_progress).
                if (sources.empty() && !restoring) { sibling_wait_ = true; }
                // An idle-time pass whose history the cache already holds ends before any binding
                // (an agent turn that echoed the reply resumes from its endpoint anyway, §7.9).
                if (request->background && !restoring && next_turn_covered(*request, sources)) {
                    {
                        std::lock_guard lock(queue_mutex_);
                        std::erase(pending_, request);
                    }
                    ++next_turn_counters_.skipped;
                    complete_detached_cancelled(request);
                    request_admission_check();
                    publish_runtime_stats();
                    return true;
                }
                if (!restoring && !sources.empty() && !request->admission_observed) {
                    request->admission.preferred_reused_tokens = sources.front().reused_tokens;
                    request->admission_observed                = true;
                }
                admission_decision_.emplace(
                    AdmissionDecision{request, restoring, std::move(sources), 0, charges});
            }
            auto& decision = *admission_decision_;
            ContextResourceUsage shortage;
            bool deferred = false;
            while (decision.current < decision.sources.size()) {
                if (!restoring) {
                    if (const auto hook = testing::fresh_binding_hook().load()) { hook(); }
                }
                const SourceCandidate& source = decision.sources[decision.current];
                const auto binding_started    = Clock::now();
                // A paused request cancelled while its restore was quoted: no restore transfer starts and no resident
                // is displaced for it (DR RX-1167). A restore keeps its admitted request's place whatever the initial
                // queue deadline.
                if (restoring && settle_cancelled_paused(request)) { return true; }
                // A fresh request its client cancelled since the sweep (while this cycle planned and inspected
                // sources) leaves the queue now, before a reservation is charged or its GenerationStart published,
                // as the sweep would have taken it (candidates RX-293). Cancellation is checked before the deadline
                // here as in the sweep (expire_pending_requests): a request that is both is cancelled, not a retryable
                // timeout (DR RX-823, RX-1091).
                if (!restoring && request->cancelled.load(std::memory_order_acquire)) {
                    trace_admission(*request, decision, "cancelled before its binding");
                    admission_decision_.reset();
                    {
                        std::lock_guard lock(queue_mutex_);
                        std::erase(pending_, request);
                    }
                    complete_detached_cancelled(request);
                    request_admission_check();
                    publish_runtime_stats();
                    return true;
                }
                // The cycle's expiry sweep sampled the clock before this cycle's other work: a fresh request whose
                // queue deadline passed since then gets the timeout it was promised rather than a binding (candidates
                // RX-135).
                if (!restoring && binding_started >= request->deadline) {
                    trace_admission(*request, decision, "expired before its binding");
                    admission_decision_.reset();
                    {
                        std::lock_guard lock(queue_mutex_);
                        std::erase(pending_, request);
                    }
                    // The request is in no list from here: its error exists already, and the completion answers it
                    // whatever throws (candidates RX-310).
                    complete_error_detached(request, queue_timeout_error_);
                    request_admission_check();
                    publish_runtime_stats();
                    return true;
                }
                // A fresh request's image encode (a Program that stages it whole inside start_binding) watches its
                // cancellation between items; a resumed one is settled by its own checks (RX-1077).
                if constexpr (kFeatures.binding_cancellation.built) {
                    instance_.program->observe_binding_cancellation(restoring ? CancellationFlagView{}
                                                                              : CancellationFlagView{&request->cancelled});
                }
                struct ObservationEnds {
                    typename ModelContract::Program& program;
                    ~ObservationEnds() {
                        if constexpr (kFeatures.binding_cancellation.built) {
                            program.observe_binding_cancellation(CancellationFlagView{});
                        }
                    }
                } observation_ends{*instance_.program};
                std::optional<UnitClock::Scope> clock(std::in_place, unit_clock_);
                binding_                   = restoring ? nullptr : request;
                auto reservation           = instance_.program->start_binding(
                    *request->base_plan, LaneId{*lane}, source,
                    restoring ? &*request->suspended : nullptr,
                    request->resume_phase == EngineRequestState::Prefill ? UnitKind::Prefill
                              : request->resume_phase == EngineRequestState::ControlReady
                                  ? UnitKind::Control
                                  : UnitKind::Decode,
                    request->resume_phase == EngineRequestState::Prefill ? 0U
                              : request->resume_phase == EngineRequestState::ControlReady
                                  ? static_cast<std::uint32_t>(
                                    request->output.pending_control_tokens().size())
                                  : 1U);
                clock.reset();
                binding_.reset();
                if (!reservation && !reservation.source_valid) {
                    trace_admission(*request, decision, "source no longer valid, next");
                    if (!restoring) {
                        request->admission.fallback_reason = AdmissionFallbackReason::SourceInvalid;
                    }
                    ++decision.current;
                    continue;
                }
                if (!reservation) {
                    // A request no state of the Engine admits, with the Program's own error (Qwen4:
                    // a Vision window its expert cache cannot lend): it fails alone, now.
                    if (reservation.refusal) {
                        // The request's cancellation stopped its image encode between items (BindingCancelled): the
                        // Program unwound the binding, and the request leaves the queue as the one cancelled before its
                        // binding does, not as a failure (RX-1077).
                        bool cancelled_in_binding = false;
                        if (!restoring) {
                            try {
                                std::rethrow_exception(reservation.refusal);
                            } catch (const BindingCancelled&) {
                                cancelled_in_binding = true;
                            } catch (...) {}
                        }
                        if (cancelled_in_binding) {
                            trace_admission(*request, decision, "cancelled while its binding staged");
                            admission_decision_.reset();
                            {
                                std::lock_guard lock(queue_mutex_);
                                std::erase(pending_, request);
                            }
                            complete_detached_cancelled(request);
                            request_admission_check();
                            publish_runtime_stats();
                            return true;
                        }
                        trace_admission(*request, decision, "refused by the Program");
                        fail_unadmittable(request, restoring, reservation.refusal);
                        return true;
                    }
                    shortage = reservation.shortage;
                    note_source_wait(request, source, restoring);
                    // A shortage the cache cannot cover (the other residents hold the pages) evicts nothing
                    // from it: that would take the request's own cached history, to restore it again. A
                    // resumed request pauses a resident for its turn; a fresh one waits for their release.
                    const auto short_by = [&] { return shortage_text(shortage); };
                    if (reservation.reclaim_cache ? reclaim(shortage, restoring)
                                                  : restoring && reservation.capacity_possible &&
                                                        pause_reclaim_victim()) { // never for a source that cannot fit alone (DR RX-1183)
                        trace_admission(*request, decision, [&] {
                            return short_by() + (reservation.reclaim_cache
                                                     ? ", reclaimed from the cache or a pause"
                                                     : ", the cache cannot cover it: paused a resident");
                        });
                        if (instance_.program->has_context_transaction()) { return true; }
                        continue;
                    }
                    // Resident progress can release/unlock capacity. A root chunk's smaller
                    // initial allocation is not a reason to discard this source.
                    if (reservation.capacity_possible &&
                        (!resident_empty() || (!restoring && !paused_.empty()))) {
                        trace_admission(*request, decision,
                                        [&] { return short_by() + ", waits for the residents' release"; });
                        deferred = true;
                        break;
                    }
                    trace_admission(*request, decision, [&] {
                        return short_by() + (reservation.capacity_possible
                                                 ? ", nothing resident to release it: next source"
                                                 : ", beyond the pool: next source");
                    });
                    if (!restoring) {
                        request->admission.fallback_reason =
                            reservation.capacity_possible ? AdmissionFallbackReason::IsolatedCapacity
                                                          : AdmissionFallbackReason::CapacityLimit;
                    }
                    ++decision.current;
                    continue;
                }
                trace_admission(*request, decision, "bound");
                const BeginSummary begin{
                    .prompt_tokens        = request->base_plan->summary().prompt_tokens,
                    .reused_prompt_tokens = source.reused_tokens,
                    .prefix_reuse_path =
                        source.reused_tokens ? source.reuse_path : PrefixReusePath::Root};
                if (restoring) {
                    std::erase(paused_, request);
                } else {
                    std::lock_guard lock(queue_mutex_);
                    scheduler_.admitted(pending_, *request, max_concurrency_, charges);
                    std::erase(pending_, request);
                }
                request->model_state = EngineRequestState::Materializing;
                materializing_.emplace(MaterializingRequest{request, LaneId{*lane}, begin, restoring});
                // Observed once materializing_ owns the request: an observation that throws then fails it
                // with the others instead of leaving it in no list, unanswered.
                if (restoring) {
                    observe_scheduling(request, GenerationSchedulingTransition::RestoreStarted, binding_started);
                }
                admission_decision_.reset();
                if (!restoring) {
                    finish_source_wait(request, binding_started);
                    request->admitted_at = binding_started;
                    request->host_timing.queue_wait_ns =
                        elapsed_ns(request->submitted, *request->admitted_at);
                    request->queue_wait_recorded = true;
                    request->cached_block_tokens = source.cached_block_tokens;
                    publish_generation_start(request, begin);
                }
                return true;
            }
            admission_decision_.reset();
            if (deferred) {
                if (restoring) { return false; }
                continue;
            }
            if (admission_check_pending_.load(std::memory_order_acquire)) { return true; }
            if (resident_empty()) {
                // Nothing running can free resources for this request, so it would wait forever.
                // It is a capacity condition, so the client sees it as unavailable, not as an
                // internal server error.
                fail_unadmittable(
                    request, restoring,
                    std::make_exception_ptr(RequestError(
                        RequestErrorKind::Unavailable,
                        "the Engine cannot admit this request: its first unit needs state=" +
                            std::to_string(shortage.state_slots) +
                            ", main_kv=" + std::to_string(shortage.main_kv_pages) +
                            ", backend_kv=" + std::to_string(shortage.backend_kv_pages) +
                            " more than an idle Engine has")));
                return true;
            }
            if (restoring) { return false; }
        }
        if (!restoring) { prefetch_waiting(); }
        return false;
    }

    void observe_scheduling(const std::shared_ptr<Request>& request,
                            GenerationSchedulingTransition transition, Clock::time_point now = {}) {
        if (!request->observation.scheduling) { return; }
        if (transition == GenerationSchedulingTransition::Terminal) {
            testing::engine_fault_point(testing::EngineFaultSite::SchedulingObservation);
        }
        if (now == Clock::time_point{}) { now = Clock::now(); }
        const GenerationSchedulingObservation observation{
            .transition              = transition,
            .route                   = request->recovery_route,
            .engine_request_id       = request->id,
            .steady_ns               = elapsed_ns(Clock::time_point{}, now),
            .elapsed_ns              = elapsed_ns(request->submitted, now),
            .preemption_index        = request->preemption_count,
            .global_prefill_tokens   = cumulative_stats_.computed_prefill_tokens,
            .global_decode_tokens    = cumulative_stats_.committed_decode_tokens,
            .global_replayed_tokens  = cumulative_stats_.replayed_tokens,
            .request_prefill_tokens  = request->computed_prompt_tokens,
            .request_decode_tokens   = request->committed_decode_tokens,
            .request_replayed_tokens = request->replayed_tokens,
        };
        {
            std::lock_guard lock(request->mutex);
            request->events.emplace_back(
                std::make_unique<GenerationSchedulingObservation>(observation));
        }
        request->cv.notify_one();
    }

    void update_recovery(const std::shared_ptr<Request>& request, bool released = false) {
        if (!request->recovery_pending) { return; }
        request->recovery_pending = !released && request->sequence &&
                                    instance_.program->recovery_pending(*request->sequence);
        if (!request->recovery_pending) {
            if (!released) {
                observe_scheduling(request, GenerationSchedulingTransition::RecoveryComplete);
            }
            request_admission_check();
        }
    }

    // A unit's charge to the service turn (Scheduler::served): the turn owner's committed prompt and
    // output tokens before the unit and its start. A unit that commits new progress for the owner is
    // service; Replay toward its paused frontier only lengthens the turn (recovery_work).
    struct ServiceMark {
        std::shared_ptr<Request> owner;
        std::uint64_t progress = 0;
        Clock::time_point started;
    };

    [[nodiscard]] static std::uint64_t committed_progress(const Request& request) noexcept {
        return static_cast<std::uint64_t>(request.computed_prompt_tokens) + request.committed_decode_tokens;
    }

    [[nodiscard]] ServiceMark service_mark() const {
        const auto owner = scheduler_.progress_owner();
        if (!owner) { return {}; }
        for (const auto& request : slots_) {
            if (request && request->id == *owner) {
                return {request, committed_progress(*request), Clock::now()};
            }
        }
        return {};
    }

    void charge_service(const ServiceMark& mark, bool replay = false) noexcept {
        if (!mark.owner) { return; }
        const std::uint64_t ns = elapsed_ns(mark.started, Clock::now());
        if (replay) {
            scheduler_.recovery_work(mark.owner->id, ns);
        } else if (committed_progress(*mark.owner) > mark.progress) {
            scheduler_.served(mark.owner->id, ns);
        }
    }

    // Whether this cycle's prompt unit ends its prompt, as the Program foresees it.
    [[nodiscard]] bool next_unit_begins_reply() const {
        auto lanes = slots_;
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            if (!runnable_units_[lane] || (lanes[lane] && lanes[lane]->cancelled.load(std::memory_order_acquire))) { lanes[lane].reset(); }
        }
        const auto next = prefill_primary_ ? prefill_primary_ : scheduler_.next_prefill(lanes, max_concurrency_);
        return next && lanes[*next] && lanes[*next]->sequence && lanes[*next]->is_prefilling() &&
               instance_.program->prefill_may_complete(*lanes[*next]->sequence);
    }

    enum class ReservationScope { Round, Prefill };

    // Reserves this cycle's units, the progress owner's first (resource-scheduling §5.1). Under
    // pressure, capacity released for an owner that is not resident (paused or binding) is not
    // lent to resident growth, and only the owner may change capacity ownership.
    void reserve_resident_units(ReservationScope scope = ReservationScope::Round) {
        runnable_units_.fill(false);
        prefill_primary_.reset();
        prefill_companions_.clear();
        std::optional<std::uint32_t> recovering;
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            const auto& request = slots_[lane];
            if (!request || !request->sequence || request->is_model_finished()) { continue; }
            if (request->recovery_pending) {
                if (recovering) { throw std::logic_error("multiple protected recoveries"); }
                recovering = lane;
            }
        }
        const auto owner = scheduler_.progress_owner();
        std::optional<std::uint32_t> priority;
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            if (slots_[lane] && slots_[lane]->sequence && slots_[lane]->id == owner) { priority = lane; }
        }
        if (owner && !priority) { return; }
        // A restored request recovers within its own turn; it is the owner while pressure holds.
        if (!priority) { priority = recovering; }
        // A lane whose context the Program blocks cannot take this cycle's prefill turn: offering
        // it would idle the turn while the lane it waits for never runs.
        auto prefill_view = slots_;
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            if (prefill_view[lane] && prefill_view[lane]->sequence &&
                instance_.program->context_blocks(*prefill_view[lane]->sequence)) {
                prefill_view[lane].reset();
            }
        }
        // A lane whose grammar still compiles beside its prefill would wait for it at the mask of its prompt's last position,
        // holding this thread. It runs its prompt up to that unit and stays off it (constrained-decoding §3.2): while another
        // lane has work, so that the wait never stalls the others, and alone for a slow compile, so that this thread goes on
        // admitting, cancelling and stopping (IC-D269). Alone, a compile about to end is waited for in that unit, beside the
        // GPU's work. A prompt that keeps the others' out while it runs (Qwen4's layer walk) does not begin before another
        // lane's prompt: it would hold that one up until its compile ends (IC-211).
        const auto has_work = [&](std::uint32_t lane) {
            const auto& request = slots_[lane];
            return request && request->sequence &&
                   !request->cancelled.load(std::memory_order_acquire) &&
                   !instance_.program->context_blocks(*request->sequence) &&
                   !request->output.constraint_pending() &&
                   (request->is_control_ready() || request->is_decode_ready() ||
                    request->is_prefilling() || request->is_replaying());
        };
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            if (!prefill_view[lane] || !prefill_view[lane]->output.constraint_pending()) { continue; }
            const auto& waiting = prefill_view[lane];
            if (!waiting->sequence || !waiting->is_prefilling()) { continue; }
            bool work = false, prompts = false; // of other lanes
            for (std::uint32_t other = 0; other < max_concurrency_; ++other) {
                if (other == lane || !has_work(other)) { continue; }
                work    = true;
                prompts = prompts || slots_[other]->is_prefilling();
            }
            const bool ends = instance_.program->prefill_may_complete(*waiting->sequence) && (work || waiting->output.constraint_slow());
            if (ends || (prompts && instance_.program->prefill_excludes(*waiting->sequence))) { prefill_view[lane].reset(); }
        }
        // The owner's (or the recovering lane's) while it can run; a blocked one leaves the permit to the
        // lane it waits behind (Scheduler::prefill_turn).
        const auto prefill = scheduler_.prefill_turn(prefill_view, max_concurrency_, priority);
        std::vector<std::uint32_t> candidates;
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            const auto& request = slots_[lane];
            if (!request || !request->sequence ||
                request->cancelled.load(std::memory_order_acquire) ||
                instance_.program->context_blocks(*request->sequence)) {
                continue;
            }
            if (prefill == lane || (scope == ReservationScope::Round &&
                                    (request->is_control_ready() || request->is_decode_ready()))) {
                candidates.push_back(lane);
            }
        }
        // The priority row first (the progress owner, or a protected recovery), then decisions
        // (they finish within a few units), then original ticket order.
        std::sort(candidates.begin(), candidates.end(), [&](auto a, auto b) {
            if (a == b) { return false; }
            if (priority == a || priority == b) { return priority == a; }
            if (recovering == a || recovering == b) { return recovering == a; }
            if (slots_[a]->is_decision() != slots_[b]->is_decision()) {
                return slots_[a]->is_decision();
            }
            return slots_[a]->id < slots_[b]->id;
        });
        // Set once the owner's capacity is in hand-over (a pause or a transfer for it): the rest
        // of the candidates wait for the next cycle.
        bool handed_over = false;
        for (const auto lane : candidates) {
            if (handed_over) { break; }
            const auto request = slots_[lane];
            // Reclaiming for an earlier row may already have paused this candidate.
            if (!request || !request->sequence ||
                request->cancelled.load(std::memory_order_acquire) ||
                instance_.program->context_blocks(*request->sequence) ||
                !(request->is_control_ready() || request->is_decode_ready() ||
                  request->is_prefilling() || request->is_replaying())) {
                continue;
            }
            const ExecutionUnit unit{
                *request->sequence,
                request->is_control_ready()  ? UnitKind::Control
                : request->is_decode_ready() ? UnitKind::Decode
                : request->is_replaying()    ? UnitKind::Replay
                                             : UnitKind::Prefill,
                request->is_control_ready()
                    ? static_cast<std::uint32_t>(request->output.pending_control_tokens().size())
                : request->is_decode_ready()
                    ? (request->recovery_pending ? 1U
                                                 : request->output.model_token_budget_remaining(
                                                       request->budget->remaining()))
                    : 0U};
            for (;;) {
                const auto result = [&] {
                    const UnitClock::Scope clock(unit_clock_); // it may grow the KV cache, which waits for the GPU
                    return instance_.program->reserve_units({&unit, 1});
                }();
                if (result) {
                    runnable_units_[lane] = true;
                    break;
                }
                if (instance_.program->has_context_transaction()) {
                    handed_over = priority == lane;
                    break;
                }
                if (reclaim(result.shortage, false)) {
                    if (!instance_.program->has_context_transaction()) { continue; }
                    handed_over = priority == lane;
                    break;
                }
                // A resident that finished in this cycle returns its lane and pages at the next boundary
                // (settle_terminal_requests): the unit waits for that release rather than pausing another
                // resident for it, or failing every resident with a capacity error one cycle before the
                // pages come back.
                if (scheduler_.release_pending(slots_, max_concurrency_)) { break; }
                // Likewise a shortage that ends with a unit another resident runs in these cycles.
                if (result.passing) { break; }
                // The cache cannot cover the unit. During a turn only its owner may take
                // capacity from a resident; another row records contention and waits.
                if (const auto turn = scheduler_.progress_owner(); turn && *turn != request->id) {
                    scheduler_.require_progress(request->id);
                    break;
                }
                if (request->recovery_pending) {
                    throw std::logic_error("protected recovery exceeded its Native reservation");
                }
                scheduler_.require_progress(request->id);
                if (pause_reclaim_victim()) {
                    handed_over = true;
                    break;
                }
                // The capacity contract error (resource-scheduling §3): nothing of the unit ran,
                // so only the residents and paused requests fail and the Engine keeps serving
                // (recover_locked).
                const char* kind = unit.kind == UnitKind::Control  ? "control"
                                   : unit.kind == UnitKind::Decode ? "decode"
                                   : unit.kind == UnitKind::Replay ? "replay"
                                                                   : "prefill";
                throw RecoverableExecutionError(
                    "progress owner cannot obtain its legal unit (request " + std::to_string(request->id) + ", " +
                    kind + " unit, " + std::to_string(result.shortage.main_kv_pages) +
                    " KV page(s) short after reclaim)");
            }
        }
        // A pause may have selected an already licensed younger row. Its permit belongs
        // to Native cleanup, and it must not enter this cycle's compact execution batch.
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            if (!slots_[lane] || slots_[lane]->model_state == EngineRequestState::Pausing ||
                (slots_[lane]->sequence &&
                 instance_.program->context_blocks(*slots_[lane]->sequence))) {
                runnable_units_[lane] = false;
            }
        }
        // The permit's companions (engine-architecture "Prefill order"): with the permit's lane prefilling, each other
        // lane whose whole remaining prompt the Program lets join its prompt call (Program::prefill_joins), on a
        // reservation of its own. A companion never reclaims, pauses or waits for capacity, and none joins during a
        // service turn or a hand-over.
        if (prefill_groups_ && prefill && !owner && !handed_over && runnable_units_[*prefill] &&
            prefill_groupable(*prefill)) {
            std::vector<SequenceHandle> group{*slots_[*prefill]->sequence};
            for (std::uint32_t offset = 1; offset < max_concurrency_; ++offset) {
                const std::uint32_t lane = (*prefill + offset) % max_concurrency_;
                if (!prefill_view[lane] || !prefill_groupable(lane) ||
                    !instance_.program->prefill_joins(group, *slots_[lane]->sequence)) {
                    continue;
                }
                const ExecutionUnit unit{*slots_[lane]->sequence, UnitKind::Prefill, 0U};
                // The pages free now or no join: a companion's reservation evicts nothing, grows nothing, waits for
                // nothing (ReserveMode::FreeOnly, RX-1218).
                if (!instance_.program->reserve_units({&unit, 1}, ReserveMode::FreeOnly)) { continue; }
                runnable_units_[lane] = true;
                group.push_back(*slots_[lane]->sequence);
                prefill_companions_.push_back(lane);
            }
            if (!prefill_companions_.empty()) { prefill_primary_ = *prefill; }
        }
    }

    // The round group of a sequence (Program::round_group: a loop adapter's depth on Qwen3.5); 0 for a Program without
    // groups. Rows of different groups never share a decode or control round.
    [[nodiscard]] std::uint32_t round_group_of(SequenceHandle sequence) const {
        if constexpr (kFeatures.round_groups.built) {
            return instance_.program->round_group(sequence);
        } else {
            return 0;
        }
    }

    void run_decode_round(const RoundMembership& membership,
                          const std::array<bool, kMaximumConcurrency>& cancelled_at_unit_start) {
        nvtx::ScopedRange decode_range(nvtx::Name::Decode, nvtx::Category::Decode,
                                       static_cast<std::uint64_t>(membership.size));
        const auto started = Clock::now();
        ProgramCallScope program_call(*this);
        RoundMasks masks;
        bool masked = false;
        for (std::size_t row = 0; row < membership.size; ++row) {
            masks.outputs[row] = &slots_[membership.lane_span()[row]]->output;
            masked |= masks.needed(row);
        }
        auto pending = instance_.program->decode(
            membership.sequence_span(), membership.budget_span(), &program_call.failed_timing(),
            masked ? &masks : nullptr);
        program_call.finish(pending.execution_timing());
        commit_pending(std::move(pending), membership.lane_span(), true, cancelled_at_unit_start);
        const std::uint64_t round_ns = elapsed_ns(started, Clock::now());
        cumulative_stats_.execution.decode.add(round_ns);
        cumulative_stats_.execution.decode_by_batch[membership.size - 1].add(round_ns);
        publish_runtime_stats();
    }

    void run_control_batch(const ControlMembership& membership) {
        nvtx::ScopedRange control_range(nvtx::Name::ControlBatch, nvtx::Category::Control,
                                        static_cast<std::uint64_t>(membership.size));
        EnginePhaseScope phase(*this, EngineHostPhase::CommitOutput);
        if (membership.empty() || membership.row_stride == 0 ||
            membership.tokens.size() !=
                static_cast<std::size_t>(membership.row_stride) * membership.size) {
            throw std::logic_error("thinking control membership is invalid");
        }

        std::array<std::size_t, kMaximumConcurrency> generated_sizes{};
        std::array<std::optional<std::uint32_t>, kMaximumConcurrency> prefix_execution_splits{};
        bool generated_staged         = false;
        const auto rollback_generated = [&]() {
            if (!generated_staged) { return; }
            for (std::size_t row = 0; row < membership.size; ++row) {
                const auto& request = slots_[membership.lanes[row]];
                if (request != nullptr) { request->output.discard_preview(); }
                if (request != nullptr && request->generated.size() >= generated_sizes[row]) {
                    request->generated.resize(generated_sizes[row]);
                }
            }
            generated_staged = false;
        };

        for (std::size_t row = 0; row < membership.size; ++row) {
            const auto& request = slots_[membership.lanes[row]];
            if (request == nullptr) {
                throw std::logic_error("thinking control membership lost its request");
            }
            generated_sizes[row] = request->generated.size();
        }
        generated_staged = true;
        try {
            for (std::size_t row = 0; row < membership.size; ++row) {
                const std::uint32_t lane = membership.lanes[row];
                const auto& request      = slots_[lane];
                if (request == nullptr || !request->is_control_ready() || !request->budget ||
                    !request->sequence ||
                    !request->lane || request->lane->value != lane) {
                    throw std::logic_error("thinking control row lost its active request");
                }
                const std::span<const TokenId> tokens =
                    std::span<const TokenId>(membership.tokens)
                        .subspan(row * membership.row_stride, membership.row_stride);
                const OutputDecision decision =
                    request->output.preview_control(tokens, request->budget->remaining());
                if (decision.accepted_tokens != membership.row_stride || decision.finished() ||
                    decision.continuation != ContinuationAction::Decode ||
                    (decision.prefix_execution_split_after &&
                     (*decision.prefix_execution_split_after == 0 ||
                      *decision.prefix_execution_split_after > decision.accepted_tokens))) {
                    throw std::logic_error("target control preview returned an invalid decision");
                }
                prefix_execution_splits[row] = decision.prefix_execution_split_after;
                if (request->generated.size() > request->generated.capacity() ||
                    tokens.size() > request->generated.capacity() - request->generated.size()) {
                    throw std::logic_error(
                        "admission did not reserve thinking-control token capacity");
                }
                request->generated.insert(request->generated.end(), tokens.begin(), tokens.end());
            }
            phase.pause_range();
            ProgramCallScope program_call(*this);
            const runtime::ExecutionTiming timing = instance_.program->append_forced_tokens(
                membership.sequence_span(), membership.tokens, membership.row_stride,
                std::span<const std::optional<std::uint32_t>>(prefix_execution_splits.data(),
                                                              membership.size),
                &program_call.failed_timing());
            program_call.finish(timing);
            phase.resume_range();
        } catch (...) {
            rollback_generated();
            throw;
        }
        generated_staged = false;

        ++cumulative_stats_.host_work.control_units;
        const auto committed_at = Clock::now();
        for (const std::uint32_t lane : membership.lane_span()) {
            ++slots_[lane]->host_timing.control_units;
            slots_[lane]->committed_decode_tokens += membership.row_stride;
            slots_[lane]->last_progress = committed_at;
        }
        cumulative_stats_.committed_decode_tokens += membership.size * membership.row_stride;

        for (std::size_t row = 0; row < membership.size; ++row) {
            const std::uint32_t lane = membership.lanes[row];
            const auto& request      = slots_[lane];
            request->budget->commit(membership.row_stride);
            auto published = commit_output(lane, request, false);
            if (!published) { continue; }
            auto timing = record_committed_output(request, membership.row_stride);
            append_output(request, std::move(*published), std::move(timing), &phase);
            update_recovery(request);
            request->model_state = EngineRequestState::DecodeReady;
        }
        publish_runtime_stats();
    }

    // A RecoverableExecutionError (an expert record that could not be read, or a resident that
    // cannot obtain its legal unit) or a unit out of device memory: the requests holding lanes and
    // the paused requests fail with it, the Program discards their state, and queued requests keep
    // waiting. With `with_binding` a binding, restore or pause in flight fails too (the Program's
    // recovery aborts its context transaction); without it that state is not one it handles. False
    // then, or when the Program's cleanup failed; the caller then fails everything, as for any
    // other worker error.
    // `failed_requests`, when given: the requests it failed. `fail_binding`: a queued request whose start_binding ended in the error fails
    // too (it would meet the same error again); otherwise it stays queued and binds again.
    bool recover_locked(const std::exception_ptr& error, bool with_binding = false,
                        std::uint32_t* failed_requests = nullptr, RecoveryCause cause = RecoveryCause::Unit, bool fail_binding = false) noexcept {
        device_error_after_release_ = nullptr; // this recovery covers a failure a release reported too
        const auto binding          = std::exchange(binding_, nullptr);
        try {
            if ((materializing_ || context_owner_) && !with_binding) { return false; }
            // A paused request releases its suspended state as a cancelled one does, while the
            // Program still owns it.
            std::uint32_t failed = 0;
            for (auto& request : paused_) {
                request->suspended.reset();
                complete_error(request, error);
                ++failed;
            }
            paused_.clear();
            {
                const UnitClock::Scope clock(unit_clock_);
                if (!instance_.program->recover_after_failure(cause)) { return false; }
            }
            admission_decision_.reset();
            if (materializing_) {
                // In no list while it binds or restores: answered here, once its transaction is aborted, however its
                // completion fails (candidates EA-06).
                const auto request = materializing_->request;
                materializing_.reset();
                request->suspended.reset();
                complete_error_detached(request, error);
                ++failed;
            }
            if (binding != nullptr && fail_binding) {
                {
                    std::lock_guard lock(queue_mutex_);
                    std::erase(pending_, binding);
                }
                complete_error_detached(binding, error);
                ++failed;
            }
            context_owner_.reset(); // a pausing owner holds its lane: it fails with the others below
            for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                if (slots_[lane] == nullptr) { continue; }
                if (slots_[lane]->held_sequence) { // already answered; the Program released its lane above
                    remove_completed_slot(lane);
                    continue;
                }
                complete_error(slots_[lane], error);
                remove_completed_slot(lane);
                ++failed;
            }
            // The text is read from the exception in place: a copy could fail on the host and turn a recovery
            // that succeeded into fail-all (candidates RX-309).
            with_failure_text(error, [&](const char* what) noexcept {
                publish_diagnostic(diagnostics_, DiagnosticLevel::Error,
                                   "%s: failed %u running request(s); the Engine keeps serving", what, failed);
            });
            if (failed_requests != nullptr) { *failed_requests = failed; }
            request_admission_check();
            publish_runtime_stats();
            return true;
        } catch (...) {
            return false;
        }
    }

    // A unit that failed with a RecoverableExecutionError or ran out of device memory: recover_locked,
    // unless this is the kMaximumUnitRecoveries-th such recovery with no successful unit since the first
    // (docs/serving.md, "How failures end"), or recovery fails; every request then fails and the Engine
    // stops. False when it stopped.
    //
    // `per_request` (a workspace overflow): the recovery counts toward that bound only when it failed no request.
    // Such a failure belongs to the call shape of the request that met it, which fails as often as a client retries
    // it, with no other unit succeeding meanwhile; each one consumes a request, so they cannot repeat on their own,
    // while one that consumes none (work no request owns) still can, and the bound stops that.
    bool recover_unit_failure_locked(const std::exception_ptr& error, bool per_request = false,
                                     RecoveryCause cause = RecoveryCause::Unit) noexcept {
        if (!per_request && ++unit_recoveries_in_a_row_ >= kMaximumUnitRecoveries) {
            fail_all_locked(error);
            return false;
        }
        std::uint32_t failed = 0;
        if (!recover_locked(error, true, &failed, cause, per_request) ||
            (per_request && failed == 0 && ++unit_recoveries_in_a_row_ >= kMaximumUnitRecoveries)) {
            fail_all_locked(error);
            return false;
        }
        return true;
    }

    // A unit that does not fit what the start sized for it (ArenaExhausted, PlanExceeded). The arena, or the check, refused before
    // anything was written past the plan, so only the unit's own lanes hold its partial work: once the work it enqueued has
    // drained, the running requests fail as for a RecoverableExecutionError (an internal error, not a retryable shortage: the
    // same call shape overflows again) and the Engine serves on, however often a client retries the request
    // (recover_unit_failure_locked's per_request). False when the Engine stopped.
    bool recover_overflow_locked(const char* what) noexcept {
        if (!settle_after_memory_exhausted()) { std::abort(); }
        ++plan_overflow_recoveries_;
        return recover_unit_failure_locked(error_or(internal_failure_error_, [&] { return RecoverableExecutionError(what); }), true);
    }

    // Every shortage of GPU memory the worker meets ends in one of these two. The error is not sticky: once the enqueued
    // work has drained the device serves on. Any other error then means its context is lost, which only a restart
    // recovers (as CUDA_CHECK aborts on one).
    [[nodiscard]] std::exception_ptr settled_shortage(const DeviceMemoryExhausted& exhausted) noexcept {
        if (!settle_after_memory_exhausted()) { std::abort(); }
        ++memory_exhausted_recoveries_;
        // The device's shortage does not mean the host has memory for its message: the request's error
        // is the prepared one when the text cannot be built (candidates RX-309).
        return error_or(device_shortage_error_, [&] {
            return RequestError(RequestErrorKind::Unavailable, std::string(exhausted.what()) + "; the request can be retried");
        });
    }
    // Of a unit, or of maintenance between rounds. False when the Engine stopped.
    bool recover_shortage_locked(const DeviceMemoryExhausted& exhausted) noexcept {
        return recover_unit_failure_locked(settled_shortage(exhausted), false, RecoveryCause::MemoryShortage);
    }
    // Of an idle Engine's own work (`what`: a resize, the periodic save). No request fails with it, so such failures in a row
    // never stop the Engine: after kMaximumUnitRecoveries of them the log alone hears of the next, and what it left half
    // done raises the shortage again in the next unit that needs it (ExpertResidency::half_changed).
    bool recover_idle_shortage_locked(const DeviceMemoryExhausted& exhausted, const char* what) noexcept {
        if (idle_shortages_in_a_row_ >= kMaximumUnitRecoveries) {
            if (!settle_after_memory_exhausted()) { std::abort(); }
            publish_diagnostic(diagnostics_, DiagnosticLevel::Warning, "%s failed again: %s", what, exhausted.what());
            return true;
        }
        ++idle_shortages_in_a_row_;
        const std::exception_ptr error = settled_shortage(exhausted);
        if (recover_locked(error, true, nullptr, RecoveryCause::MemoryShortage)) { return true; }
        fail_all_locked(error);
        return false;
    }

    // The worker holds execution_mutex_ across the failing operation and this cleanup, so no
    // Program introspection can observe a partially cleared physical state.
    void fail_all_locked(std::exception_ptr error, bool shutdown = false) noexcept {
        device_error_after_release_ = nullptr;
        if (!shutdown) {
            with_failure_text(error, [&](const char* what) noexcept {
                publish_diagnostic(diagnostics_, DiagnosticLevel::Error,
                                   "%s: the Engine failed; all requests failed", what);
            });
        }
        // The queue's takeover uses storage that exists since startup: terminal cleanup allocates nothing fresh
        // for it (candidates RX-309).
        std::deque<std::shared_ptr<Request>>& pending = failing_pending_;
        std::optional<NextTurnCandidate> next_turn_candidate;
        {
            std::lock_guard lock(queue_mutex_);
            failed_ = true;
            execution_failed_ |= !shutdown;
            pending.swap(pending_);
            if (next_turn_candidate_) {
                next_turn_candidate.emplace(std::move(*next_turn_candidate_));
                next_turn_candidate_.reset();
            }
        }
        next_turn_request_.reset();
        try {
            scheduler_ = Scheduling{};
        } catch (...) {} // the Engine is failed: nothing schedules again, and the answers below need no fresh storage
        const std::shared_ptr<Request> materializing_request =
            materializing_ ? materializing_->request : nullptr;
        // Every client is answered whatever throws on the way (an allocation, or the Program's queries in
        // publish_runtime_stats after a device failure): this function is noexcept, so a throw would end the
        // process instead. A completion that throws still answers its client and returns its capacity.
        const auto complete = [&](const std::shared_ptr<Request>& request) noexcept {
            complete_error_detached(request, error);
        };
        // An orderly stop saves the prefix cache during the Program cleanup, which takes seconds
        // for a large Host tier: answer every request first rather than after the save.
        if (shutdown) {
            for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                if (slots_[lane] != nullptr) { answer_error(slots_[lane], error); }
            }
            if (materializing_request != nullptr) { answer_error(materializing_request, error); }
            // A paused request's client waits too; its suspended state is released after the cleanup, below.
            for (const auto& request : paused_) { answer_error(request, error); }
            for (const auto& request : pending) { complete(request); }
            pending.clear();
        }
        // An orderly stop also saves an attached prefix cache file.
        if (shutdown) {
            if (const auto hook = testing::shutdown_cleanup_hook().load()) { hook(); }
            // Announced by the worker as the save begins: Engine::stop() runs no observer (RX-356).
            if (!prefix_save_file_.empty()) {
                publish_diagnostic(diagnostics_, DiagnosticLevel::Info, "saving the prefix cache to %s",
                                   prefix_save_file_.c_str());
            }
            instance_.program->shutdown_cleanup();
        } else {
            const UnitClock::Scope clock(unit_clock_);
            instance_.program->fail_all_cleanup();
        }
        materializing_.reset();
        admission_decision_.reset();
        context_owner_.reset();
        for (auto& request : paused_) {
            request->suspended.reset();
            complete(request);
        }
        paused_.clear();
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            if (slots_[lane] != nullptr) {
                complete(slots_[lane]);
                slots_[lane].reset();
            }
        }
        if (materializing_request != nullptr) { complete(materializing_request); }
        for (const auto& request : pending) { complete(request); }
        pending.clear();
        try {
            publish_runtime_stats();
        } catch (...) {} // the statistics stay as last published
    }

    // The periodic Host-tier save (HybridPrefixCacheOptions::persistent_save_interval): at the first
    // worker boundary once the interval has passed, counted from the end of the previous save. The
    // Program skips it when nothing was written since; stopping the Engine abandons it.
    void save_prefix_cache_if_due() {
        if (prefix_save_interval_.count() == 0 || Clock::now() < next_prefix_save_) { return; }
        const auto started = ProgressStall::Clock::now();
        next_prefix_save_  = Clock::now() + prefix_save_interval_; // also after a save that throws (IC-D310)
        const UnitClock::Scope clock(unit_clock_, UnitClock::Kind::Unbounded);
        const auto saved   = instance_.program->save_prefix_cache_now(CancellationView([this] {
            std::lock_guard lock(queue_mutex_);
            return stopping_;
        }));
        next_prefix_save_ = Clock::now() + prefix_save_interval_;
        // The save is work the requests wait on, not a stall: the no-progress watch leaves it out.
        stall_.exclude(ProgressStall::Clock::now() - started);
        if (!saved) {
            // Nothing new to save: a published file whose rename is not yet durable has its directory synced again
            // (RX-717), without waiting for the cache to change.
            if (prefix_durability_pending_) {
                const std::string why = prefix_cache::sync_published_file(prefix_save_file_);
                if (why.empty()) {
                    prefix_durability_pending_ = false;
                    publish_diagnostic(diagnostics_, DiagnosticLevel::Info,
                                       "prefix cache file %s is now durable", prefix_save_file_.c_str());
                }
            }
            return;
        }
        const double paused = std::chrono::duration<double>(ProgressStall::Clock::now() - started).count();
        if (saved->ok && !saved->message.empty()) {
            publish_diagnostic(diagnostics_, DiagnosticLevel::Info, "prefix cache: %s", saved->message.c_str());
        } else if (saved->ok) {
            publish_diagnostic(diagnostics_, DiagnosticLevel::Info,
                               "prefix cache saved: %llu blocks and %llu snapshots (%.2f GiB) in %.1f s; "
                               "requests waited %.1f s",
                               static_cast<unsigned long long>(saved->blocks),
                               static_cast<unsigned long long>(saved->snapshots),
                               static_cast<double>(saved->bytes) / static_cast<double>(1ULL << 30),
                               saved->seconds, paused);
            // Published is not durable (RX-717): say so, and retry the directory sync at the next interval.
            prefix_durability_pending_ = !saved->durability_unconfirmed.empty();
            if (prefix_durability_pending_) {
                publish_diagnostic(diagnostics_, DiagnosticLevel::Warning,
                                   "prefix cache saved, but the file may not survive a crash: %s; retried at the "
                                   "next save interval",
                                   saved->durability_unconfirmed.c_str());
            }
        } else {
            publish_diagnostic(diagnostics_, DiagnosticLevel::Warning,
                               "periodic prefix cache save not written (%s); the previous file is kept",
                               saved->message.c_str());
        }
    }

    // ---- idle-time prefill of finished turns (hybrid-prefix-cache-spec §7.9; next_turn_prefill.inl) ------

    // A pass that would leave its deepest snapshot within one block of what the cache already
    // holds adds nothing the next request would not compute in a few tokens: it is skipped.
    static constexpr std::uint32_t kNextTurnMinimumTokens = 64;

    // The pass's request: its prompt ends one token past the history it caches (its <|im_start|>),
    // so one output token, sampled at the prompt's end and discarded, ends it there. No constraint,
    // no tool grammar unless a declared tool is strict, nothing published to a consumer.
    [[nodiscard]] static ResolvedRequestOptions next_turn_options();

    // Renders and tokenizes the latest finished turn off the worker, with its output session, and
    // hands it to the worker unless a request came first.
    void next_turn_prepare_loop() noexcept;

    // When the prepared turn's pass may start: the quiet period after the later of its turn's end
    // and the worker's last work. queue_mutex_ held.
    [[nodiscard]] std::optional<Clock::time_point> next_turn_due() const;

    // Starts the prepared turn's pass once due, as an internal request at the queue's head (the
    // queue is empty: the Engine is idle). queue_mutex_ held. Returns whether it started.
    bool start_next_turn_locked() noexcept;

    // At each worker boundary: a pass that has ended is forgotten, and a running one yields to any
    // real request (waiting, paused, binding or resident). It is cancelled, so it ends at the next
    // unit boundary as a client's cancellation would, keeping the blocks and snapshots it published
    // (the endpoint at its frontier, or a tap there on the reproducible route's grid).
    void yield_next_turn();

    // Releases the pass's request once it has been answered (also as the worker goes idle, so an idle Engine does
    // not keep a finished pass's prompt and output alive until the next arrival). True when no pass is held.
    bool forget_finished_next_turn() noexcept;

    // Whether the cache already holds the pass's history: its deepest snapshot could not land a
    // block past the best source (the reproducible route resumes only on its grid).
    [[nodiscard]] bool next_turn_covered(const Request& request,
                                            std::span<const SourceCandidate> sources) const;

    // What every request the Engine holds is doing, for the no-progress Warning.
    [[nodiscard]] std::string describe_progress_state() const {
        testing::engine_fault_point(testing::EngineFaultSite::ProgressStateText);
        std::string out;
        const auto owner = scheduler_.progress_owner();
        out += owner ? "service turn: request " + std::to_string(*owner) : std::string("no service turn");
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            const auto& request = slots_[lane];
            if (request == nullptr) { continue; }
            const char* phase = request->terminal_reason   ? "finishing"
                                : request->is_replaying()    ? "replay"
                                : request->is_prefilling()   ? "prefill"
                                : request->is_decode_ready() ? "decode"
                                                             : "waiting";
            out += "; lane " + std::to_string(lane) + ": request " + std::to_string(request->id) + " " + phase;
            out += runnable_units_[lane] ? ", unit reserved" : ", no unit";
            if (request->recovery_pending) { out += ", recovery pending"; }
            if (request->cancelled.load(std::memory_order_acquire)) { out += ", cancelled"; }
        }
        if (materializing_) { out += "; materializing request " + std::to_string(materializing_->request->id); }
        if (!paused_.empty()) {
            out += "; paused:";
            for (const auto& request : paused_) { out += " " + std::to_string(request->id); }
        }
        if (context_owner_) { out += "; context owner request " + std::to_string(context_owner_->id); }
        if (instance_.program->has_context_transaction()) { out += "; a context transaction is open"; }
        std::size_t queued = 0;
        {
            std::lock_guard lock(queue_mutex_);
            queued = pending_.size();
        }
        out += "; " + std::to_string(queued) + " queued";
        return out;
    }

    // The no-progress watch (candidates YJ-02). NInfer #434 stalled for hours with requests resident, the
    // GPU idle and nothing logged: every unit waited on a service-turn owner that could not run. Here the
    // worker reports once the Engine has held requests for kNoProgressWarning and completed no unit, control
    // row or context transaction, with what each request waits on, and again when the stall ends. Once
    // kNoProgressRecovery has passed it heals the stall as a RecoverableExecutionError would: the running
    // and paused requests fail with that error, the Program discards their state and the queued ones are
    // admitted again. A state that recovery does not handle (a binding or materialization in flight) is
    // left as it is, reported once.
    void watch_progress(bool executed) noexcept {
        try {
            bool holding = !resident_empty() || !paused_.empty() || instance_.program->has_context_transaction();
            if (!holding) {
                std::lock_guard lock(queue_mutex_);
                holding = !pending_.empty();
            }
            const auto now = ProgressStall::Clock::now();
            if (executed || !holding) {
                if (const auto lasted = stall_.end(now)) {
                    publish_diagnostic(diagnostics_, DiagnosticLevel::Info,
                                       "the Engine made progress again after %.0f s without any%s",
                                       std::chrono::duration<double>(*lasted).count(),
                                       executed ? "" : ": no request is left");
                }
                return;
            }
            // A test may shorten both bounds (testing::set_no_progress_bounds).
            const std::uint32_t warning_ms  = testing::no_progress_warning_ms().load(std::memory_order_relaxed);
            const std::uint32_t recovery_ms = testing::no_progress_recovery_ms().load(std::memory_order_relaxed);
            const Clock::duration warning_bound =
                warning_ms != 0 ? Clock::duration(std::chrono::milliseconds(warning_ms)) : Clock::duration(kNoProgressWarning);
            const Clock::duration recovery_bound = recovery_ms != 0 ? Clock::duration(std::chrono::milliseconds(recovery_ms))
                                                                    : Clock::duration(kNoProgressRecovery);
            const ProgressStall::Verdict verdict = stall_.observe(now, warning_bound, recovery_bound);
            const auto stalled                   = verdict.stalled;
            if (verdict.warn) {
                const std::string state = progress_state_text();
                publish_diagnostic(diagnostics_, DiagnosticLevel::Warning,
                                   "no progress for %.0f s while holding requests: %s",
                                   std::chrono::duration<double>(stalled).count(),
                                   state.empty() ? kUndescribedState : state.c_str());
            }
            if (!verdict.recover) { return; }
            // The next attempt is due one recovery interval after this one, set before anything here can fail: an
            // attempt that fails however (its diagnostic text included) is tried again after another interval,
            // never left disarmed (candidates EA-12). The stall's own origin stays, so its duration keeps counting
            // across the retries (candidates RX-322).
            stall_.attempted(now);
            // What the requests were waiting on before recovery changes it (for the message if recovery is refused).
            const std::string state = progress_state_text();
            char what[160];
            std::snprintf(what, sizeof(what), "the Engine made no progress for %.0f s while holding requests",
                          std::chrono::duration<double>(stalled).count());
            if (recover_locked(std::make_exception_ptr(RecoverableExecutionError(what)))) {
                ++no_progress_recoveries_;
                // A new stall starts: what remains (queued requests) must progress on its own.
                stall_.clear();
            } else {
                // Not recovered now (a bind or restore holds the Program, or the Program refused): another interval
                // tries again rather than none, while the requests are still held.
                publish_diagnostic(diagnostics_, DiagnosticLevel::Error,
                                   "%s, and its state cannot be recovered now (%s): tried again in %.0f s", what,
                                   state.empty() ? kUndescribedState : state.c_str(),
                                   std::chrono::duration<double>(recovery_bound).count());
            }
        } catch (...) {} // the watch never fails the Engine
    }

    static constexpr const char* kUndescribedState = "the state could not be described";
    // describe_progress_state, or empty when it fails (an allocation): the watch acts without its text.
    [[nodiscard]] std::string progress_state_text() const noexcept {
        try {
            return describe_progress_state();
        } catch (...) {
            return {};
        }
    }

    void worker_loop() noexcept {
        for (;;) {
            bool maintain_busy = false;
            {
                std::unique_lock lock(queue_mutex_);
                if (!stopping_ && pending_.empty() && resident_empty() && paused_.empty() &&
                    !instance_.program->has_context_transaction()) {
                    // Idle: a no-progress interval ends here (watch_progress normally closes it first).
                    stall_.clear();
                    // The idle-time pass of a finished turn starts once its quiet period has passed.
                    if (start_next_turn_locked()) { continue; }
                    // The SSD tier writes back what the last requests left in the Host tier while the
                    // Engine is idle (hybrid-prefix-cache-spec §5.7); its transfers wake the worker.
                    if (instance_.program->hybrid_storage_due()) { maintenance_requested_ = true; }
                    // The last tool-call hold has run out: what it kept can be given back now, not at the next request.
                    if (tool_holds_end_ && Clock::now() >= *tool_holds_end_) {
                        tool_holds_end_.reset();
                        maintenance_requested_ = true;
                    }
                    const std::uint64_t seen = next_turn_serial_;
                    const auto woken         = [&] {
                        return stopping_ || !pending_.empty() || maintenance_requested_ ||
                               next_turn_serial_ != seen;
                    };
                    // The idle wait's deadline: the earliest of the timed events below.
                    std::optional<Clock::time_point> wake;
                    if (prefix_save_interval_.count() != 0) { wake = next_prefix_save_; }
                    if (const auto due = next_turn_due()) { wake = wake ? std::min(*wake, *due) : *due; }
                    // A refused SSD write-back is tried again at a set time (a capture still landing when the last
                    // request ended): nothing else wakes an idle Engine for it. The timeout branch's `continue`
                    // returns to the loop top, where hybrid_storage_due() is then true.
                    if (const auto retry = instance_.program->hybrid_storage_retry_at()) {
                        wake = wake ? std::min(*wake, *retry) : *retry;
                    }
                    if (tool_holds_end_) { wake = wake ? std::min(*wake, *tool_holds_end_) : *tool_holds_end_; }
                    // An agent's tools run between its requests: the clocks stay up for the next one.
                    if (clocks_ && worker_busy_at_ != Clock::time_point{}) {
                        clocks_->hold(worker_busy_at_ + gpu_awake_);
                        clocks_held_ = true;
                    }
                    if (!wake) {
                        queue_cv_.wait(lock, woken);
                    } else if (!queue_cv_.wait_until(lock, *wake, woken)) {
                        if (prefix_save_interval_.count() == 0 || Clock::now() < next_prefix_save_) {
                            continue; // the idle-time pass is due
                        }
                        // The periodic save falls due while the Engine is idle.
                        lock.unlock();
                        std::scoped_lock execution_lock(execution_mutex_);
                        try {
                            save_prefix_cache_if_due();
                            idle_shortages_in_a_row_ = 0;
                        } catch (const DeviceMemoryExhausted& exhausted) {
                            if (!recover_idle_shortage_locked(exhausted, "the periodic prefix cache save")) { return; }
                        } catch (...) {
                            fail_all_locked(std::current_exception());
                            return;
                        }
                        continue;
                    }
                    if (!stopping_ && pending_.empty() && !maintenance_requested_) {
                        continue; // a finished turn was prepared: wait for its quiet period
                    }
                    if (!stopping_ && pending_.empty() && maintenance_requested_) {
                        maintenance_requested_ = false;
                        lock.unlock();
                        {
                            std::scoped_lock execution_lock(execution_mutex_);
                            try {
                                const UnitClock::Scope clock(unit_clock_, UnitClock::Kind::Unbounded);
                                hold_queued_sources(); // a hold past its deadline keeps nothing from the resize
                                instance_.program->maintain();
                                idle_shortages_in_a_row_ = 0;
                            } catch (const DeviceMemoryExhausted& exhausted) {
                                if (!recover_idle_shortage_locked(exhausted, "VRAM or RAM resize outside rounds")) { return; }
                            } catch (const std::exception& error) {
                                publish_diagnostic(diagnostics_, DiagnosticLevel::Warning,
                                                   "VRAM or RAM resize outside rounds failed: %s", error.what());
                            }
                            // A resize changes the tiers' sizes: an idle server's metrics show them now, not
                            // at its next request.
                            publish_runtime_stats();
                        }
                        continue;
                    }
                }
                if (std::exchange(clocks_held_, false)) { clocks_->release(); }
                // Requests run: the Program resizes what follows its rounds at their own boundaries (the expert cache);
                // what a waker asked for meanwhile (the RAM tiers) runs before this round (maintain_busy).
                maintain_busy = std::exchange(maintenance_requested_, false);
                if (stopping_) {
                    lock.unlock();
                    std::scoped_lock execution_lock(execution_mutex_);
                    // Answers the model has finished are delivered, not failed by the stop (RX-1078); a request a
                    // context transaction still holds back, and anything a failure here leaves, is failed below.
                    try {
                        auto boundary = begin_host_phase();
                        (void)settle_terminal_requests(boundary);
                    } catch (...) {}
                    fail_all_locked(
                        std::make_exception_ptr(RequestError(RequestErrorKind::Unavailable,
                                                             "inference engine is shutting down")),
                        true);
                    return;
                }
            }
            std::unique_lock execution_lock(execution_mutex_);
            if (maintain_busy) {
                try {
                    const UnitClock::Scope clock(unit_clock_, UnitClock::Kind::Unbounded);
                    instance_.program->maintain_busy();
                } catch (const DeviceMemoryExhausted& exhausted) {
                    if (!recover_shortage_locked(exhausted)) { return; }
                } catch (const std::exception& error) {
                    publish_diagnostic(diagnostics_, DiagnosticLevel::Warning, "RAM resize between rounds failed: %s",
                                       error.what());
                }
            }
            bool executed = false;
            // A test's out-of-memory, workspace overflow or plan injection (testing::request_memory_fault,
            // request_arena_fault, request_plan_fault): armed on this thread once the request it is for has arrived (queued or resident),
            // so the idle cycles before it (1 ms apart since the timer resolution is held) do not count it down.
            const auto arm_fault = [&](std::atomic<std::uint64_t>& request, void (*arm)(std::uint64_t) noexcept) {
                const std::uint64_t fault = request.load(std::memory_order_relaxed);
                if (fault == 0) [[likely]] { return; }
                bool work = fault == testing::kMemoryFaultDisarm || !resident_empty();
                if (!work) {
                    std::lock_guard lock(queue_mutex_);
                    work = !pending_.empty();
                }
                if (work) {
                    request.store(0, std::memory_order_relaxed);
                    arm(fault == testing::kMemoryFaultDisarm ? 0 : fault);
                }
            };
            arm_fault(testing::memory_fault_request(), +[](std::uint64_t after) noexcept {
                ::infernix::testing::arm_memory_exhausted_here(after, testing::memory_fault_kind().load(std::memory_order_relaxed));
            });
            arm_fault(testing::arena_fault_request(), &::infernix::testing::arm_arena_exhausted_here);
            arm_fault(testing::plan_fault_request(), &::infernix::testing::arm_plan_exceeded_here);
            try {
                save_prefix_cache_if_due();
                set_host_work_class(HostWorkClass::Control);
                auto boundary = begin_host_phase();
                // Before the queue is read: a real request makes the idle-time pass yield (§7.9).
                yield_next_turn();
                (void)expire_pending_requests();
                next_step(boundary, "context transaction");
                executed = progress_context_transaction(boundary);
                next_step(boundary, "prefix cache copies");
                poll_storage();
                next_step(boundary, "finished replies");
                (void)settle_terminal_requests(boundary);
                next_step(boundary, "cancellations");
                cancel_active_requests(snapshot_cancellations(), boundary);
                next_step(boundary, "pauses and recovery");
                raise_device_error_after_release();
                if (start_ablation_pauses()) { executed |= progress_context_transaction(boundary); }
                for (auto it = paused_.begin();
                     !instance_.program->has_context_transaction() && it != paused_.end();) {
                    const auto request = *it;
                    if (!request->cancelled.load(std::memory_order_acquire)) {
                        ++it;
                        continue;
                    }
                    request->suspended.reset();
                    it = paused_.erase(it);
                    complete_detached_cancelled(request);
                }
                const bool recovering =
                    std::any_of(slots_.begin(), slots_.end(),
                                [](const auto& r) { return r && r->recovery_pending; }) ||
                    (materializing_ && materializing_->resumed);
                // A service turn ends at a cycle boundary (resource-scheduling §5.1). A permit a
                // resident reserved and did not use belongs to the previous turn; a retained
                // recovery reservation is released only by the Program after new progress.
                if (!instance_.program->has_context_transaction() &&
                    ((!recovering && scheduler_.settle_ended_turn(paused_)) || scheduler_.advance_service(!paused_.empty(), recovering))) {
                    for (const auto& request : slots_) {
                        if (request && request->sequence) {
                            instance_.program->release_units({&*request->sequence, 1});
                        }
                    }
                    admission_decision_.reset();
                    request_admission_check();
                }
                if (!recovering && scheduler_.progress_owner()) {
                    (void)try_admit_one(true);
                    executed |= progress_context_transaction(boundary);
                }
                next_step(boundary, "units of the resident requests");
                scheduler_.offer_units();
                reserve_resident_units();
                next_step(boundary, "admission");
                bool admitted = false;
                // Fresh requests wait while admitted ones contend (they keep their queue deadline);
                // they enter once no turn is held, nothing is paused and no recovery is pending.
                if (!scheduler_.progress_owner() && paused_.empty() && !context_owner_ && !recovering) {
                    if (!admission_decision_ && consume_admission_check()) {
                        ++admission_generation_;
                        scheduler_.begin_admission_scan();
                        sibling_wait_ = false; // set again by a request this scan finds still waiting
                    }
                    // Every request the scan can bind is bound in this cycle, before its units are chosen:
                    // requests that arrive together then share the cycle's prefill turn by its order (the
                    // shortest prompt first) instead of each waiting out a unit of the one bound before it,
                    // and a later one's Host restore runs under that unit. A binding the Program completes
                    // over several cycles (a media prompt's encode on Qwen3.8-Flash-Next) ends the pass: the
                    // Program holds one context transaction at a time.
                    while ((admission_decision_ || scheduler_.admission_scan_pending()) && try_admit_one(false) &&
                           materializing_) {
                        executed |= progress_context_transaction(boundary);
                        if (instance_.program->has_context_transaction()) { break; }
                        admitted = true;
                    }
                }
                // The queued requests' Host-only paths go on being copied while they wait (§6.6), each cycle
                // while the last pass left more to copy.
                next_step(boundary, "queued requests' prefixes");
                if (resources_.prefetch_continues() && !instance_.program->has_context_transaction()) {
                    prefetch_waiting();
                }
                hold_queued_sources();
                next_step(boundary, "units of the admitted requests");
                if (instance_.program->has_context_transaction()) {
                    executed |= progress_context_transaction(boundary);
                    if (!instance_.program->has_context_transaction()) { reserve_resident_units(); }
                } else if (admitted) {
                    // The lanes bound above reserve their first units.
                    reserve_resident_units();
                }
                if (testing::units_held().load(std::memory_order_relaxed)) {
                    // A test's stall (testing::hold_units): requests are admitted and bound, no unit runs.
                    finish_engine_phase(boundary, EngineHostPhase::Boundary);
                    watch_progress(executed);
                    publish_runtime_stats();
                    execution_lock.unlock();
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                    continue;
                }
                const auto cancelled = snapshot_cancellations();
                const ControlMembership controls = scheduler_.build_control_membership(
                    slots_, max_concurrency_,
                    [&](std::uint32_t lane) {
                        return runnable_units_[lane] && !slots_[lane]->cancelled.load(std::memory_order_acquire);
                    },
                    [&](SequenceHandle sequence) { return round_group_of(sequence); });
                finish_engine_phase(boundary, EngineHostPhase::Boundary);
                if (!controls.empty()) {
                    set_host_work_class(HostWorkClass::Control);
                    const auto control_started = Clock::now();
                    const ServiceMark mark     = service_mark();
                    run_control_batch(controls);
                    charge_service(mark);
                    cumulative_stats_.execution.control.add(
                        elapsed_ns(control_started, Clock::now()));
                    executed = true;
                }
                // Control rows become decode-ready next cycle, after reserving their new unit.
                auto decode = scheduler_.build_round_membership(slots_, max_concurrency_);
                std::uint32_t decode_group = 0;
                {
                    RoundMembership selected;
                    const auto decode_ready = [&](std::size_t row) {
                        return runnable_units_[decode.lanes[row]] &&
                               !slots_[decode.lanes[row]]->cancelled.load(std::memory_order_acquire) &&
                               std::find(controls.lane_span().begin(), controls.lane_span().end(),
                                         decode.lanes[row]) == controls.lane_span().end();
                    };
                    // A round's rows share one round group (a loop adapter's depth): the others wait a cycle.
                    decode_group = Scheduling::choose_group(
                        last_decode_group_, decode.size, [&](std::size_t row) { return decode_ready(row); },
                        [&](std::size_t row) { return round_group_of(decode.sequences[row]); });
                    for (std::size_t row = 0; row < decode.size; ++row) {
                        if (!decode_ready(row) || round_group_of(decode.sequences[row]) != decode_group) {
                            continue;
                        }
                        selected.lanes[selected.size]     = decode.lanes[row];
                        selected.sequences[selected.size] = decode.sequences[row];
                        selected.budgets[selected.size++] = decode.budgets[row];
                    }
                    decode = selected;
                }
                if (!decode.empty() && scheduler_.hold_round(next_unit_begins_reply())) { decode = {}; }
                if (!decode.empty()) {
                    set_host_work_class(HostWorkClass::Decode, decode.lane_span());
                    const ServiceMark mark = service_mark();
                    run_decode_round(decode, cancelled);
                    last_decode_group_ = decode_group;
                    charge_service(mark);
                    executed = true;
                }
                // A reply this round ended is completed before the other requests' prompt call, not after it: its client has the
                // finish reason, the usage and the end of the stream up to a second earlier (IC-D279). An open context
                // transaction keeps the order it needs.
                if (!instance_.program->has_context_transaction() &&
                    std::any_of(slots_.begin(), slots_.end(), [](const auto& r) { return r && r->terminal_reason; })) {
                    set_host_work_class(HostWorkClass::Control);
                    auto finish_boundary = begin_host_phase();
                    (void)settle_terminal_requests(finish_boundary);
                    finish_engine_phase(finish_boundary, EngineHostPhase::Boundary);
                }
                if (instance_.program->has_context_transaction()) {
                    set_host_work_class(HostWorkClass::Control);
                    auto progress_boundary = begin_host_phase();
                    executed |= progress_context_transaction(progress_boundary);
                    if (!instance_.program->has_context_transaction()) {
                        // Control/Decode permits were consumed. Only the still-unexecuted
                        // Prefill/Replay turn can receive a new permit in this round.
                        reserve_resident_units(ReservationScope::Prefill);
                    }
                    finish_engine_phase(progress_boundary, EngineHostPhase::Boundary);
                }
                auto prefill_slots = slots_;
                for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                    if (!runnable_units_[lane] ||
                        (prefill_slots[lane] &&
                         prefill_slots[lane]->cancelled.load(std::memory_order_acquire))) {
                        prefill_slots[lane].reset();
                    }
                }
                std::optional<std::uint32_t> lane = scheduler_.next_prefill(prefill_slots, max_concurrency_);
                // The permit's lane leads its companions' prompt call (reserve_resident_units), each companion still
                // runnable and still admitted by the Program.
                std::vector<std::uint32_t> group;
                if (prefill_primary_ && prefill_slots[*prefill_primary_] && prefill_groupable(*prefill_primary_)) {
                    lane = prefill_primary_;
                    group.push_back(*lane);
                    std::vector<SequenceHandle> sequences{*slots_[*lane]->sequence};
                    for (const std::uint32_t companion : prefill_companions_) {
                        if (!prefill_slots[companion] || !prefill_groupable(companion) ||
                            !instance_.program->prefill_joins(sequences, *slots_[companion]->sequence)) {
                            continue;
                        }
                        group.push_back(companion);
                        sequences.push_back(*slots_[companion]->sequence);
                    }
                }
                if (lane) {
                    const auto request = slots_[*lane];
                    set_host_work_class(HostWorkClass::Prefill);
                    // The unit's tokens age the other prefilling lanes (Scheduler::next_prefill): the positions it
                    // computed, which a rewind (a dynamic-ablation probe or cut) does not take back (candidates EA-07).
                    const std::uint64_t tokens_before = request->prefill_work_tokens + request->replayed_tokens;
                    // A group's companions, held across the call (a completed one may leave its slot).
                    std::vector<std::shared_ptr<Request>> companions;
                    std::vector<std::uint64_t> companion_before;
                    for (std::size_t i = 1; i < group.size(); ++i) {
                        companions.push_back(slots_[group[i]]);
                        companion_before.push_back(companions.back()->prefill_work_tokens);
                    }
                    if (request->is_replaying()) {
                        const auto replay_started = Clock::now();
                        const ServiceMark mark    = service_mark();
                        ProgramCallScope call(*this);
                        auto progress = instance_.program->advance_replay(*request->sequence,
                                                                          &call.failed_timing());
                        call.finish(progress.timing);
                        charge_service(mark, true);
                        cumulative_stats_.execution.replay.add(
                            elapsed_ns(replay_started, Clock::now()));
                        if (!request->first_output_timing) {
                            record_execution_work(request->replay_work, progress.timing);
                        }
                        request->replayed_tokens += progress.processed_tokens;
                        cumulative_stats_.replayed_tokens += progress.processed_tokens;
                        if (progress.processed_tokens != 0) { request->last_progress = Clock::now(); }
                        if (progress.complete) {
                            // Qwen3.5 binds every resume as a replay from the reused prefix: one that recomputed
                            // nothing resumed from a snapshot at the paused frontier, or was paused before its
                            // first prefill chunk and restored nothing.
                            if (request->replayed_tokens > request->replayed_tokens_at_restore) {
                                ++cumulative_stats_.replay_restores;
                                ++request->replay_restores;
                            } else if (request->restore_reused_tokens > 0) {
                                ++cumulative_stats_.snapshot_restores;
                                ++request->snapshot_restores;
                            }
                            request->model_state = request->resume_phase;
                            observe_scheduling(request,
                                               GenerationSchedulingTransition::ReplayComplete);
                        }
                    } else {
                        const auto prefill_started = Clock::now();
                        const ServiceMark mark     = service_mark();
                        if (group.size() > 1) {
                            run_prefill_group(group, snapshot_cancellations());
                        } else {
                            (void)run_prefill_step(*lane, snapshot_cancellations());
                        }
                        charge_service(mark);
                        cumulative_stats_.execution.prefill.add(
                            elapsed_ns(prefill_started, Clock::now()));
                    }
                    // A decision's unit is taken out of order: it, and its group's companions, leave the
                    // rotation where it was (Scheduler::prefill_executed).
                    const bool decision_led = request->is_decision();
                    std::uint32_t served_together = 0; // the lanes this one unit served did not wait for each other
                    for (const auto member : group) { served_together |= std::uint32_t{1} << member; }
                    const auto age = [&](std::uint32_t at, std::uint64_t tokens) {
                        scheduler_.prefill_executed(at, max_concurrency_, slots_,
                                                    static_cast<std::uint32_t>(std::min<std::uint64_t>(
                                                        tokens, std::numeric_limits<std::uint32_t>::max())),
                                                    decision_led, served_together);
                    };
                    age(*lane, request->prefill_work_tokens + request->replayed_tokens - tokens_before);
                    update_recovery(request);
                    for (std::size_t i = 0; i < companions.size(); ++i) {
                        age(group[i + 1], companions[i]->prefill_work_tokens - companion_before[i]);
                        update_recovery(companions[i]);
                    }
                    executed = true;
                }
                watch_progress(executed);
                publish_runtime_stats();
                raise_device_error_after_release(); // before a successful unit resets the failure count
                if (executed) { unit_recoveries_in_a_row_ = idle_shortages_in_a_row_ = 0; }
            } catch (const RecoverableExecutionError&) {
                if (!recover_unit_failure_locked(std::current_exception())) { return; }
                executed = true;
            } catch (const DeviceMemoryExhausted& exhausted) {
                if (!recover_shortage_locked(exhausted)) { return; }
                executed = true;
            } catch (const ArenaExhausted& overflow) { // a workspace too small for the unit (a plan that missed an allocation, GitHub #115)
                if (!recover_overflow_locked(overflow.what())) { return; }
                executed = true;
            } catch (const PlanExceeded& overflow) { // a unit past a table or its reserved pages (IC-119)
                if (!recover_overflow_locked(overflow.what())) { return; }
                executed = true;
            } catch (...) {
                auto error = std::current_exception();
                fail_all_locked(error);
                return;
            }
            // The idle-time pass's quiet period runs from the end of the Engine's last work, settlement included, and
            // idle wakeups do not move it (candidates EA-04).
            worker_busy_at_ = Clock::now();
            // A pass answered this cycle is not kept alive through the idle time that follows (candidates EA-01).
            (void)forget_finished_next_turn();
            execution_lock.unlock();
            if (!executed) {
                // About 1 ms with timer_resolution_ held (15.7 ms at Windows' default tick, candidates QN-27).
                std::unique_lock lock(queue_mutex_);
                queue_cv_.wait_for(lock, std::chrono::milliseconds(1));
            }
        }
    }

    Instance& instance_;
    DeviceContext& device_;
    const std::uint32_t max_context_;
    const std::uint32_t max_concurrency_;
    // The last decision_lanes_ lanes take only decisions (EngineOptions::decision_lanes).
    const std::uint32_t decision_lanes_;
    // EngineOptions::prefill_groups: companions join the permit's prompt call.
    const bool prefill_groups_;
    const std::size_t max_outstanding_;
    const std::chrono::milliseconds pending_timeout_;
    const bool queue_holds_;
    const std::chrono::seconds gpu_awake_; // EngineOptions::gpu_awake_seconds
    // How long a tool-call hold lasts (zero: none).
    const std::chrono::milliseconds tool_call_hold_;
    std::optional<Clock::time_point> tool_holds_end_; // when the last tool-call hold placed runs out (the worker's)
    // The idle-time prefill's quiet period (zero: off; hybrid-prefix-cache-spec §7.9).
    const std::chrono::milliseconds next_turn_quiet_;
    std::chrono::seconds prefix_save_interval_{0}; // zero: the Host tier is saved only at shutdown
    Clock::time_point next_prefix_save_{};
    std::string prefix_save_file_; // empty: no prefix cache file to save at shutdown
    bool prefix_durability_pending_ = false; // the last periodic save's rename is not yet durable (RX-717)
    ResourceManagement resources_;
    std::unique_ptr<NgramArchive> ngram_archive_;
    // The default route mixes a request bound to an n-gram session with fresh entropy, so retained proposals
    // never depend on the draws that accept them; the reproducible and lossless routes keep the caller's
    // seed (they verify drafts by equality with the seed's Gumbel-max draws, so no proposal can bias them).
    bool separate_ngram_seed_ = false;
    DiagnosticObserver diagnostics_;

    // Recursive: the worker publishes diagnostics while it holds it, and an observer may call memory_summary or
    // reset_memory_peaks from that callback on the same thread (RX-1235: a plain mutex deadlocked the worker).
    mutable std::recursive_mutex execution_mutex_;
    mutable std::mutex queue_mutex_;
    mutable std::mutex stats_mutex_;
    std::condition_variable queue_cv_;
    std::deque<std::shared_ptr<Request>> pending_;
    std::size_t outstanding_              = 0;
    std::uint64_t next_request_id_        = 1;
    std::uint64_t next_publication_order_ = 1;
    std::array<std::shared_ptr<Request>, kMaximumConcurrency> slots_{};
    std::optional<MaterializingRequest> materializing_;
    std::shared_ptr<Request> binding_; // the queued request start_binding works for; still named after it ended in an exception (recover_locked)
    std::optional<AdmissionDecision> admission_decision_;
    std::uint64_t admission_generation_ = 1;
    std::shared_ptr<Request> context_owner_;
    std::vector<std::shared_ptr<Request>> paused_;
    Scheduling scheduler_;
    std::array<bool, kMaximumConcurrency> runnable_units_{};
    // This cycle's prefill permit's lane and its companions (reserve_resident_units; engine-architecture "Prefill
    // order"): lanes whose whole remaining prompt joins the permit's prompt call. Empty without one.
    std::optional<std::uint32_t> prefill_primary_;
    std::vector<std::uint32_t> prefill_companions_;
    // The round group the last decode round ran (Scheduler::choose_group). The control rounds keep their own
    // (Scheduler::build_control_membership), so a group that keeps control rows does not decide which group decodes.
    std::uint32_t last_decode_group_ = 0;
    std::atomic<bool> admission_check_pending_{false};
    // worker: a queued request's last quote had no source because it waits for a prefilling sibling's
    // snapshot; every prefill boundary then re-arms admission (hybrid-prefix-cache-spec §12.2).
    bool sibling_wait_ = false;
    // The requests prefetch_waiting copies for: the FIFO head and the request behind it.
    static constexpr std::size_t kPrefetchTargets = 2;
    std::uint64_t worker_accounted_elapsed_ns_ = 0;
    BoundaryStep step_; // the worker's
    HostWorkClass current_host_work_class_     = HostWorkClass::Control;
    std::array<std::uint32_t, kMaximumConcurrency> current_decode_lanes_{};
    std::size_t current_decode_lane_count_ = 0;
    RuntimeStats cumulative_stats_;
    RuntimeStats published_stats_;
    RequestMonitor published_monitor_;
    RequestMonitor monitor_spare_; // the worker's: the next publication is built here (publish_runtime_stats)
    // hold_queued_sources' vectors, the worker's alone, empty between calls.
    struct HoldScratch {
        std::vector<std::shared_ptr<Request>> queue;
        std::vector<std::uint64_t> ids;
        std::vector<const typename ModelContract::RequestBasePlan*> bases;
        std::vector<const typename ModelContract::ResumeState*> resumes;
    };
    HoldScratch hold_scratch_;
    bool stopping_ = false;
    bool maintenance_requested_ = false; // guarded by queue_mutex_
    bool failed_   = false;
    bool execution_failed_ = false; // guarded by queue_mutex_

    // Next-turn prefill: the idle-time pass over a finished turn's history (hybrid-prefix-cache-spec
    // §7.9). Unrelated to the idle-wide-prefill fast path.
    struct NextTurnInput {
        PromptInput input;
        std::uint64_t epoch = 0;
        std::uint64_t order = 0; // next_turn_registrations_ at its registration
        Clock::time_point registered;
    };
    struct NextTurnCandidate {
        PreparedPrompt prompt;
        typename Request::OutputSession output;
        PromptSummary summary;
        double prepare_seconds = 0.0;
        std::uint64_t order    = 0; // its NextTurnInput's
        bool after_tool_call   = false;
        Clock::time_point registered;
    };
    struct NextTurnCounters {
        std::uint64_t started   = 0;
        std::uint64_t completed = 0;
        std::uint64_t yielded   = 0;
        std::uint64_t skipped   = 0;
        std::uint64_t tokens    = 0;
    };
    std::uint64_t submission_epoch_ = 0;                   // queue_mutex_: requests submitted
    std::optional<NextTurnCandidate> next_turn_candidate_; // queue_mutex_: prepared, not started
    std::uint64_t next_turn_serial_ = 0;                   // queue_mutex_: wakes the idle worker
    // queue_mutex_: orders prefill_next_turn's calls; the latest registration's order, the only one whose pass may be
    // prepared or started (candidates RX-136, EA-04).
    std::uint64_t next_turn_registrations_ = 0;
    Clock::time_point worker_busy_at_{};                   // worker: the end of the last cycle that had work
    std::unique_ptr<ClockHold> clocks_;                    // EngineOptions::gpu_awake_seconds; null without it
    bool clocks_held_ = false;                             // worker: since its last idle wait
    // worker (watch_progress): since when the Engine has held requests and completed nothing, and whether
    // that was reported.
    static constexpr std::chrono::seconds kNoProgressWarning{30};
    // Every unit takes well under a second (a prefill chunk, a decode round, a context transaction), so
    // two minutes without one completing is a stall, not slow work.
    static constexpr std::chrono::seconds kNoProgressRecovery{120};
    ProgressStall stall_;
    std::uint64_t no_progress_recoveries_ = 0;
    // Prepared before the worker starts, for the terminal paths that must answer when the host cannot allocate
    // a message (candidates RX-309, RX-310): the queue timeout, a retryable device shortage, an internal failure.
    std::exception_ptr queue_timeout_error_ = std::make_exception_ptr(RequestError(
        RequestErrorKind::QueueTimeout, "inference request expired while waiting for admission"));
    std::exception_ptr device_shortage_error_ = std::make_exception_ptr(RequestError(
        RequestErrorKind::Unavailable, "the device ran out of memory; the request can be retried"));
    std::exception_ptr internal_failure_error_ = std::make_exception_ptr(
        RecoverableExecutionError("the unit failed and its state was discarded"));
    // fail_all_locked's takeover of the queue: its storage exists before any failure.
    std::deque<std::shared_ptr<Request>> failing_pending_;
    // worker: units recovered (RecoverableExecutionError, out of device memory, a unit past its plan) since the last
    // unit that succeeded; the kMaximumUnitRecoveries-th in a row stops the Engine. And the out-of-memory and
    // plan overflow recoveries (cumulative, RuntimeStats::device_memory_recoveries and
    // workspace_overflow_recoveries).
    static constexpr std::uint32_t kMaximumUnitRecoveries = 8;
    std::uint32_t unit_recoveries_in_a_row_     = 0;
    UnitClock unit_clock_;                           // the Program call the worker is in, for the server's watch
    std::uint32_t idle_shortages_in_a_row_      = 0; // recover_idle_shortage_locked's, since work that succeeded
    // A device failure a Program reported after releasing a lane in place (note_device_error_after_release).
    std::exception_ptr device_error_after_release_;
    std::uint64_t memory_exhausted_recoveries_ = 0;
    std::uint64_t plan_overflow_recoveries_    = 0;
    std::shared_ptr<Request> next_turn_request_;           // worker: the pass queued, binding or resident
    // worker: the requests one expiry sweep takes from the queue, and whether each expired (else it was cancelled);
    // reserved at startup (expire_pending_requests).
    std::vector<std::pair<std::shared_ptr<Request>, bool>> expiring_;
    NextTurnCounters next_turn_counters_;                  // worker
    std::atomic<std::uint64_t> next_turn_dropped_{0};
    std::atomic<bool> next_turn_disabled_{false};          // its preparation thread did not start
    std::mutex next_turn_mutex_;
    std::condition_variable next_turn_cv_;
    std::optional<NextTurnInput> next_turn_input_;         // next_turn_mutex_: awaiting preparation
    std::uint64_t next_turn_newest_ = 0;                   // next_turn_mutex_: the latest registration taken
    bool next_turn_stop_ = false;                          // next_turn_mutex_
    std::thread next_turn_thread_;

    // The worker's 1 ms wait between cycles that ran nothing is about a millisecond while the Engine exists, not a
    // 15.6 ms Windows timer tick (core/timer_resolution.h). Destroyed after the threads are joined.
    TimerResolution timer_resolution_;
    std::thread worker_;
    std::thread constraint_warm_;
};

} // namespace infernix::runtime

#include "runtime/engine/engine_metrics.inl"
#include "runtime/engine/next_turn_prefill.inl"
