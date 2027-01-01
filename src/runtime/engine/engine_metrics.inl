#pragma once

namespace infernix::runtime {

template <class Instance>
nvtx::Name EngineCore<Instance>::phase_range_name(EngineHostPhase phase) noexcept {
    switch (phase) {
    case EngineHostPhase::Boundary:
        return nvtx::Name::EngineBoundary;
    case EngineHostPhase::CommitOutput:
        return nvtx::Name::EngineCommitOutput;
    case EngineHostPhase::Maintenance:
        return nvtx::Name::EngineMaintenance;
    }
    return nvtx::Name::EngineBoundary;
}

template <class Instance>
std::uint64_t EngineCore<Instance>::elapsed_ns(Clock::time_point started,
                                                        Clock::time_point finished) noexcept {
    const auto count =
        std::chrono::duration_cast<std::chrono::nanoseconds>(finished - started).count();
    return count > 0 ? static_cast<std::uint64_t>(count) : 0;
}

template <class Instance>
typename EngineCore<Instance>::ActiveExposureSet
EngineCore<Instance>::active_exposure_set() const {
    ActiveExposureSet result;
    for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
        if (slots_[lane] == nullptr) { continue; }
        result.entries[result.size++] = ActiveExposure{.request = slots_[lane], .lane = lane};
    }
    return result;
}

template <class Instance>
typename EngineCore<Instance>::HostPhaseMeasurement
EngineCore<Instance>::begin_host_phase() const {
    return HostPhaseMeasurement{
        .started          = Clock::now(),
        .accounted_before = worker_accounted_elapsed_ns_,
        .exposed          = active_exposure_set(),
    };
}

template <class Instance>
void EngineCore<Instance>::set_host_work_class(
    HostWorkClass work_class, std::span<const std::uint32_t> decode_lanes) noexcept {
    current_host_work_class_   = work_class;
    current_decode_lane_count_ = decode_lanes.size();
    for (std::size_t i = 0; i < decode_lanes.size(); ++i) {
        current_decode_lanes_[i] = decode_lanes[i];
    }
}

template <class Instance>
bool EngineCore<Instance>::current_decode_contains(std::uint32_t lane) const noexcept {
    return std::find(current_decode_lanes_.begin(),
                     current_decode_lanes_.begin() +
                         static_cast<std::ptrdiff_t>(current_decode_lane_count_),
                     lane) !=
           current_decode_lanes_.begin() + static_cast<std::ptrdiff_t>(current_decode_lane_count_);
}

template <class Instance>
void EngineCore<Instance>::add_class_host_time(std::uint64_t host_ns,
                                                        std::uint64_t device_wait_ns) noexcept {
    RuntimeHostWorkStats& stats = cumulative_stats_.host_work;
    switch (current_host_work_class_) {
    case HostWorkClass::Decode:
        stats.decode_host_ns += host_ns;
        stats.decode_device_wait_ns += device_wait_ns;
        break;
    case HostWorkClass::Prefill:
        stats.prefill_host_ns += host_ns;
        stats.prefill_device_wait_ns += device_wait_ns;
        break;
    case HostWorkClass::Control:
        stats.control_host_ns += host_ns;
        stats.control_device_wait_ns += device_wait_ns;
        break;
    }
}

template <class Instance>
void EngineCore<Instance>::expose_engine_phase(const ActiveExposureSet& exposed,
                                                        EngineHostPhase phase,
                                                        std::uint64_t elapsed) noexcept {
    for (std::size_t i = 0; i < exposed.size; ++i) {
        const ActiveExposure& exposure = exposed.entries[i];
        RequestHostTiming& timing      = exposure.request->host_timing;
        timing.expose_engine(phase, elapsed,
                             current_host_work_class_ == HostWorkClass::Decode &&
                                 current_decode_contains(exposure.lane));
    }
}

template <class Instance>
void EngineCore<Instance>::next_step(const HostPhaseMeasurement& measurement, const char* name) noexcept {
    const auto now = Clock::now();
    // A boundary that ran a Program call began anew after it: only its own part of the step counts.
    const std::uint64_t taken = elapsed_ns(std::max(step_.since, measurement.started), now);
    if (taken > step_.longest_ns) {
        step_.longest    = step_.name;
        step_.longest_ns = taken;
    }
    step_.name  = name;
    step_.since = now;
}

template <class Instance>
void EngineCore<Instance>::record_long_phase(DurationCounter& counter, const char* phase, const char* step,
                                             std::uint64_t step_ns, std::uint64_t own, const ActiveExposureSet& exposed,
                                             bool report) noexcept {
    counter.add(own);
    if (report) { report_long_phase(phase, step, step_ns, own, exposed); }
}

template <class Instance>
void EngineCore<Instance>::report_long_phase(const char* phase, const char* step, std::uint64_t step_ns,
                                              std::uint64_t own, const ActiveExposureSet& exposed) noexcept {
    std::array<char, 4 * kMaximumConcurrency + 1> lanes{};
    std::size_t at = 0;
    for (std::size_t i = 0; i < exposed.size; ++i) {
        const int wrote = std::snprintf(lanes.data() + at, lanes.size() - at, i ? ",%u" : "%u", exposed.entries[i].lane);
        if (wrote > 0) { at = std::min(at + static_cast<std::size_t>(wrote), lanes.size() - 1); }
    }
    if (step != nullptr) {
        publish_diagnostic(diagnostics_, DiagnosticLevel::Debug,
                           "host pause: %.1f ms of %s, most of it %s (%.1f ms); lane%s %s waited", own * 1e-6, phase, step,
                           step_ns * 1e-6, exposed.size == 1 ? "" : "s", lanes.data());
    } else {
        publish_diagnostic(diagnostics_, DiagnosticLevel::Debug, "host pause: %.1f ms of %s; lane%s %s waited", own * 1e-6,
                           phase, exposed.size == 1 ? "" : "s", lanes.data());
    }
}

template <class Instance>
void EngineCore<Instance>::finish_engine_phase(const HostPhaseMeasurement& measurement,
                                                        EngineHostPhase phase) noexcept {
    const auto now              = Clock::now();
    const std::uint64_t wall    = elapsed_ns(measurement.started, now);
    const std::uint64_t nested  = worker_accounted_elapsed_ns_ - measurement.accounted_before;
    const std::uint64_t own     = wall > nested ? wall - nested : 0;
    RuntimeHostWorkStats& stats = cumulative_stats_.host_work;
    if (own >= RuntimeHostWorkStats::kLongPhaseNs && measurement.exposed.size != 0) [[unlikely]] {
        switch (phase) {
        case EngineHostPhase::Boundary: {
            const std::uint64_t last = elapsed_ns(std::max(step_.since, measurement.started), now);
            const bool behind        = step_.longest != nullptr && step_.longest_ns > last;
            record_long_phase(stats.long_boundary, "the boundary between units", behind ? step_.longest : step_.name,
                              behind ? step_.longest_ns : last, own, measurement.exposed, true);
            break;
        }
        case EngineHostPhase::CommitOutput:
            record_long_phase(stats.long_commit_output, "handing out a unit's tokens", nullptr, 0, own, measurement.exposed,
                              true);
            break;
        case EngineHostPhase::Maintenance:
            // publish_runtime_stats reports after releasing the readers' lock.
            stats.long_maintenance.add(own);
            break;
        }
    }
    if (phase == EngineHostPhase::Boundary) { // the steps behind belong to the stretch that ends here
        step_.longest    = nullptr;
        step_.longest_ns = 0;
    }
    switch (phase) {
    case EngineHostPhase::Boundary:
        stats.engine_boundary_ns += own;
        break;
    case EngineHostPhase::CommitOutput:
        stats.engine_commit_output_ns += own;
        break;
    case EngineHostPhase::Maintenance:
        stats.engine_maintenance_ns += own;
        break;
    }
    add_class_host_time(own, 0);
    expose_engine_phase(measurement.exposed, phase, own);
    worker_accounted_elapsed_ns_ += own;
}

template <class Instance>
void EngineCore<Instance>::record_program_timing(
    runtime::ExecutionTiming timing, const ActiveExposureSet& exposed) noexcept {
    RuntimeHostWorkStats& stats = cumulative_stats_.host_work;
    stats.program_submit_ns += timing.submit_host_ns;
    stats.program_post_ns += timing.post_host_ns;
    stats.device_wait_ns += timing.device_wait_ns;
    stats.constraint_draft_wait_ns += timing.constraint_draft_wait_ns;
    if (timing.host_ns() >= RuntimeHostWorkStats::kLongPhaseNs && exposed.size != 0) [[unlikely]] {
        // A prompt call that stages experts takes this long by design: it is counted, and only the others are reported.
        record_long_phase(stats.long_program, "a model call's work on the CPU", nullptr, 0, timing.host_ns(), exposed,
                          current_host_work_class_ != HostWorkClass::Prefill);
    }
    add_class_host_time(timing.host_ns(), timing.device_wait_ns);
    for (std::size_t i = 0; i < exposed.size; ++i) {
        const ActiveExposure& exposure = exposed.entries[i];
        RequestHostTiming& request     = exposure.request->host_timing;
        request.expose_program(timing, current_host_work_class_ == HostWorkClass::Decode &&
                                           current_decode_contains(exposure.lane));
    }
    worker_accounted_elapsed_ns_ += timing.elapsed_ns();
}

template <class Instance>
void EngineCore<Instance>::finish_program_call(const HostPhaseMeasurement& measurement,
                                                        runtime::ExecutionTiming timing) noexcept {
    const std::uint64_t wall     = elapsed_ns(measurement.started, Clock::now());
    const std::uint64_t nested   = worker_accounted_elapsed_ns_ - measurement.accounted_before;
    const std::uint64_t observed = timing.elapsed_ns() + nested;
    if (wall > observed) { timing.submit_host_ns += wall - observed; }
    record_program_timing(timing, measurement.exposed);
}

template <class Instance>
void EngineCore<Instance>::record_detail(
    std::uint64_t RuntimeHostWorkStats::* elapsed_member,
    std::uint64_t RuntimeHostWorkStats::* invocation_member, Clock::time_point started) noexcept {
    RuntimeHostWorkStats& stats = cumulative_stats_.host_work;
    stats.*elapsed_member += elapsed_ns(started, Clock::now());
    ++(stats.*invocation_member);
}

template <class Instance>
void EngineCore<Instance>::publish_runtime_stats() {
    HostPhaseMeasurement measurement = begin_host_phase();
    std::optional<nvtx::ScopedRange> phase_range;
    phase_range.emplace(nvtx::Name::EngineMaintenance, nvtx::Category::Runtime);
    const Clock::time_point detail_started = Clock::now();
    std::optional<nvtx::ScopedRange> detail_range;
    detail_range.emplace(nvtx::Name::StatsPublication, nvtx::Category::Control);
    RuntimeStats snapshot                     = cumulative_stats_;
    snapshot.next_turn_prefills_started            = next_turn_counters_.started;
    snapshot.next_turn_prefills_completed          = next_turn_counters_.completed;
    snapshot.next_turn_prefills_yielded            = next_turn_counters_.yielded;
    snapshot.next_turn_prefills_skipped            = next_turn_counters_.skipped;
    snapshot.next_turn_prefills_dropped            = next_turn_dropped_.load(std::memory_order_relaxed);
    snapshot.next_turn_prefill_tokens              = next_turn_counters_.tokens;
    const auto physical                       = instance_.program->physical_usage();
    snapshot.device_state_occupied_slots      = physical.occupied.state_slots;
    snapshot.device_main_kv_occupied_pages    = physical.occupied.main_kv_pages;
    snapshot.device_backend_kv_occupied_pages = physical.occupied.backend_kv_pages;
    resources_.populate_runtime_stats(*instance_.program, snapshot);
    snapshot.expert_cache = instance_.program->expert_cache_totals();
    snapshot.memory       = instance_.program->memory_usage();
    // The archive is the Engine's, not the Program's: what its sources hold now.
    if (ngram_archive_) { snapshot.memory.host.ngram_archive = ngram_archive_->bytes(); }
    snapshot.memory.host.prefix      = snapshot.hybrid_host_capacity_bytes;
    snapshot.memory.host.prefix_used = snapshot.hybrid_host_used_bytes;
    snapshot.memory.ssd.prefix       = snapshot.hybrid_ssd_capacity_bytes;
    snapshot.memory.ssd.prefix_used  = snapshot.hybrid_ssd_used_bytes;
    // An expert cache's sizing kept its own headroom free (the Program reports it); otherwise automatic KV capacity's.
    if (snapshot.memory.vram_headroom == 0) {
        snapshot.memory.vram_headroom = instance_.kv_capacity_resolution.automatic_headroom_bytes;
    }

    const Clock::time_point now = Clock::now();
    // The worker's spare monitor, refilled in place and swapped with the published one (candidates EA-09): both keep
    // their capacity, so a steady publication allocates nothing.
    RequestMonitor& live = monitor_spare_;
    live.requests.clear();
    live.queued_not_listed         = 0;
    live.no_progress_seconds       = 0.0;
    live.progress_owner_request_id = scheduler_.progress_owner().value_or(0U);
    const auto describe = [&](const Request& request, RequestMonitorPhase phase, std::optional<std::uint32_t> lane) {
        RequestMonitorEntry out;
        out.engine_request_id      = request.id;
        out.phase                  = phase;
        out.lane                   = lane;
        out.background             = request.background;
        out.decision               = request.is_decision();
        out.progress_owner         = request.id == live.progress_owner_request_id;
        out.recovery_pending       = request.recovery_pending;
        out.recovery_route         = request.recovery_route;
        out.prompt_tokens          = request.prompt_summary.prompt_tokens;
        out.reused_prompt_tokens   = request.admitted_begin ? request.admitted_begin->reused_prompt_tokens : 0U;
        out.computed_prompt_tokens = request.computed_prompt_tokens;
        // A completing request's tokens are in its result by now (complete_success).
        out.output_tokens          = request.final_output_tokens.value_or(request.generated.size());
        out.preemptions            = request.preemption_count;
        out.snapshot_restores      = request.snapshot_restores;
        out.replay_restores        = request.replay_restores;
        out.replayed_tokens        = request.replayed_tokens;
        out.age_seconds            = elapsed_ns(request.submitted, now) * 1.0e-9;
        out.paused_seconds =
            static_cast<double>(request.paused_ns + (request.paused_at ? elapsed_ns(*request.paused_at, now) : 0)) * 1.0e-9;
        if (request.last_progress) {
            out.since_progress_seconds = std::chrono::duration<double>(now - *request.last_progress).count();
        }
        if (request.admitted_at) {
            out.prefill_seconds =
                std::chrono::duration<double>(request.first_token.value_or(now) - *request.admitted_at).count();
        }
        if (request.first_token && request.last_token && *request.last_token > *request.first_token) {
            out.decode_seconds = std::chrono::duration<double>(*request.last_token - *request.first_token).count();
        }
        return out;
    };
    const auto resident_phase = [](const Request& request) {
        switch (request.model_state) {
        case EngineRequestState::Waiting: return RequestMonitorPhase::Queued;
        case EngineRequestState::Materializing: return RequestMonitorPhase::Binding;
        case EngineRequestState::Prefill: return RequestMonitorPhase::Prefill;
        case EngineRequestState::Replay: return RequestMonitorPhase::Replay;
        case EngineRequestState::Pausing: return RequestMonitorPhase::Pausing;
        case EngineRequestState::Paused: return RequestMonitorPhase::Paused;
        case EngineRequestState::DecodeReady: return RequestMonitorPhase::Decode;
        case EngineRequestState::ControlReady: return RequestMonitorPhase::Control;
        case EngineRequestState::ModelFinished: break;
        }
        return RequestMonitorPhase::Finishing;
    };
    for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
        if (slots_[lane] != nullptr) { live.requests.push_back(describe(*slots_[lane], resident_phase(*slots_[lane]), lane)); }
    }
    if (materializing_) {
        live.requests.push_back(describe(*materializing_->request, RequestMonitorPhase::Binding,
                                         materializing_->destination.value));
    }
    // A pausing request is the context owner until its Pause transaction completes.
    if (context_owner_ && context_owner_->model_state == EngineRequestState::Pausing &&
        std::none_of(live.requests.begin(), live.requests.end(),
                     [&](const RequestMonitorEntry& listed) { return listed.engine_request_id == context_owner_->id; })) {
        live.requests.push_back(describe(*context_owner_, RequestMonitorPhase::Pausing, std::nullopt));
    }
    for (const auto& request : paused_) { live.requests.push_back(describe(*request, RequestMonitorPhase::Paused, std::nullopt)); }

    {
        std::lock_guard lock(queue_mutex_);
        snapshot.waiting_requests = static_cast<std::uint32_t>(pending_.size());
        std::size_t queued_listed = 0;
        for (const auto& request : pending_) {
            if (queued_listed == RequestMonitor::kListedQueued) {
                ++live.queued_not_listed;
                continue;
            }
            ++queued_listed;
            live.requests.push_back(describe(*request, RequestMonitorPhase::Queued, std::nullopt));
        }
    }
    snapshot.prefilling_requests              = 0;
    snapshot.paused_requests                  = static_cast<std::uint32_t>(paused_.size());
    snapshot.replaying_requests               = 0;
    snapshot.materializing_requests           = materializing_.has_value() ? 1U : 0U;
    snapshot.progress_owner_request_id        = scheduler_.progress_owner().value_or(0U);
    snapshot.no_progress_seconds      = stall_.seconds(ProgressStall::Clock::now());
    snapshot.no_progress_recoveries   = no_progress_recoveries_;
    snapshot.device_memory_recoveries      = memory_exhausted_recoveries_;
    snapshot.workspace_overflow_recoveries = plan_overflow_recoveries_;
    for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
        if (slots_[lane] == nullptr) { continue; }
        ++snapshot.running_requests;
        if (slots_[lane]->is_prefilling()) { ++snapshot.prefilling_requests; }
        if (slots_[lane]->is_replaying()) { ++snapshot.replaying_requests; }
        if (slots_[lane]->is_decode_ready()) { ++snapshot.decode_ready_requests; }
        if (slots_[lane]->terminal_reason) { ++snapshot.terminal_pending_requests; }
    }
    live.no_progress_seconds = snapshot.no_progress_seconds;
    auto& host = cumulative_stats_.host_work;
    const auto previous = host.engine_maintenance_ns;
    const auto waiting = Clock::now();
    {
        std::lock_guard lock(stats_mutex_);
        const auto copying = Clock::now();
        published_stats_ = snapshot;
        std::swap(published_monitor_, monitor_spare_);
        const auto copied = Clock::now();
        host.stats_publication_wait_ns += elapsed_ns(waiting, copying);
        host.stats_publication_copy_ns += elapsed_ns(copying, copied);
        detail_range.reset();
        record_detail(&RuntimeHostWorkStats::stats_publication_ns,
                      &RuntimeHostWorkStats::stats_publication_invocations, detail_started);
        phase_range.reset();
        finish_engine_phase(measurement, EngineHostPhase::Maintenance);
        published_stats_.host_work = host;
    }
    const auto own = host.engine_maintenance_ns - previous;
    if (own >= RuntimeHostWorkStats::kLongPhaseNs && measurement.exposed.size) [[unlikely]] {
        report_long_phase("publishing the statistics", nullptr, 0, own, measurement.exposed);
    }
}

template <class Instance>
void EngineCore<Instance>::record_context_work(
    const typename ModelContract::ContextProgress& progress) {
    const auto& op = progress.operations;
    cumulative_stats_.state_forks += op.state_forks;
    if (progress.kind == decltype(progress.kind)::Bind) {
        cumulative_stats_.materialization_state_forks += op.state_forks;
    }
    cumulative_stats_.state_restores += op.state_restores;
    cumulative_stats_.partial_tail_cow_pages += op.partial_tail_cow_pages;
}

template <class Instance>
void EngineCore<Instance>::record_first_output(const std::shared_ptr<Request>& request) {
    const auto now                   = Clock::now();
    auto& snapshot                   = request->first_output_timing.emplace();
    snapshot.elapsed_seconds         = elapsed_ns(request->submitted, now) * 1.0e-9;
    snapshot.initial_binding_seconds = request->initial_binding_ns * 1.0e-9;
    snapshot.engine                  = request->host_timing.public_snapshot();
    snapshot.prefill                 = request->prefill_work;
    snapshot.replay                  = request->replay_work;
    snapshot.scheduling              = {
                     .preemptions       = request->preemption_count,
                     .snapshot_restores = request->snapshot_restores,
                     .replay_restores   = request->replay_restores,
                     .replayed_tokens   = request->replayed_tokens,
                     .paused_ns =
            request->paused_ns + (request->paused_at ? elapsed_ns(*request->paused_at, now) : 0),
    };
    snapshot.computed_prefill_tokens = request->computed_prompt_tokens;
}

template <class Instance>
void EngineCore<Instance>::record_execution_work(GenerationWorkTiming& work,
                                                          ExecutionTiming timing) noexcept {
    work.submit_seconds += timing.submit_host_ns * 1.0e-9;
    work.wait_seconds += timing.device_wait_ns * 1.0e-9;
    work.post_seconds += timing.post_host_ns * 1.0e-9;
    work.gpu_seconds += timing.gpu_elapsed_ns * 1.0e-9;
}

} // namespace infernix::runtime
