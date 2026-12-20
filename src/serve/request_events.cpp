#include "serve/request_events.h"

#include "serve/translate.h"

#include <algorithm>
#include <cstdio>
#include <utility>

namespace infernix::serve {

RequestLogContext make_request_log_context(std::uint64_t id, std::string protocol,
                                           const GenerationRequest& request,
                                           const RequestLogMetadata& metadata,
                                           const PreparedRequest& prepared) {
    RequestLogContext context;
    context.id                                 = id;
    context.http_request_id                    = metadata.http_request_id;
    context.label                              = metadata.label;
    context.client_request_id                  = metadata.client_request_id;
    context.session_id                         = metadata.session_id;
    context.proxy_id                           = metadata.proxy_id;
    context.response_id                        = metadata.response_id;
    context.protocol                           = std::move(protocol);
    context.model                              = metadata.model;
    context.stream                             = metadata.stream;
    context.message_count                      = request.messages.size();
    context.media_item_count                   = request.media_item_count();
    context.requested_output_tokens            = request.max_tokens;
    context.requested_output_tokens_client_set = metadata.output_tokens_explicit;
    context.tool_count                         = request.tools.size();
    context.tool_choice                        = request.tool_choice;
    context.has_tool_history                   = request.has_tool_history();
    context.enable_thinking                    = prepared.enable_thinking;
    context.thinking_budget                    = prepared.thinking_budget;
    context.requested_reasoning_effort =
        prepared.reasoning_effort ? parse_requested_reasoning_effort(
                                        infernix::reasoning_effort_name(*prepared.reasoning_effort))
                                  : std::nullopt;
    context.preserve_thinking                 = prepared.preserve_thinking;
    context.preserve_thinking_semantic_change = metadata.preserve_thinking_semantic_change;
    context.reasoning                         = metadata.reasoning;
    context.sampling                          = prepared.sampling;
    if (request.sampling.top_k && *request.sampling.top_k > prepared.sampling.top_k) {
        context.narrowed_top_k = request.sampling.top_k;
    }
    context.acquisition_seconds               = prepared.acquisition_seconds;
    context.preparation                       = prepared.preparation;
    context.prompt_tokens = static_cast<std::uint32_t>(std::max(prepared.prompt_tokens, 0));
    context.started       = prepared.started;
    context.tool_loop     = prepared.tool_loop;
    return context;
}

RequestRejectionLogContext make_request_rejection_log_context(std::uint64_t id,
                                                              std::string protocol,
                                                              const GenerationRequest& request,
                                                              const RequestLogMetadata& metadata,
                                                              ApiError error) {
    RequestRejectionLogContext context;
    context.id                                 = id;
    context.http_request_id                    = metadata.http_request_id;
    context.label                              = metadata.label;
    context.response_id                        = metadata.response_id;
    context.protocol                           = std::move(protocol);
    context.model                              = metadata.model;
    context.stream                             = metadata.stream;
    context.message_count                      = request.messages.size();
    context.media_item_count                   = request.media_item_count();
    context.requested_output_tokens            = request.max_tokens;
    context.requested_output_tokens_client_set = metadata.output_tokens_explicit;
    context.tool_count                         = request.tools.size();
    context.tool_choice                        = request.tool_choice;
    context.has_tool_history                   = request.has_tool_history();
    context.requested_reasoning_effort         = request.reasoning_effort;
    context.error                              = std::move(error);
    return context;
}

RequestFailure make_request_failure(RequestFailurePhase phase, const ApiError& error) {
    RequestFailureClass classification = RequestFailureClass::Internal;
    if (error.status == 499 || error.code == "client_disconnected") {
        classification = RequestFailureClass::ClientDisconnected;
    } else if (error.status == 429 || error.status == 529) {
        classification = RequestFailureClass::Overload;
    } else if (error.code == "request_queue_timeout" || error.code == "media_fetch_timeout" ||
               error.status == 504) {
        classification = RequestFailureClass::Timeout;
    } else if (error.code == "service_unavailable" || error.status == 503) {
        classification = RequestFailureClass::Unavailable;
    } else if (error.code == "media_fetch_failed" || error.status == 502) {
        classification = RequestFailureClass::Upstream;
    } else if (error.status >= 400 && error.status < 500) {
        classification = RequestFailureClass::ClientInput;
    }
    return RequestFailure{
        .phase           = phase,
        .classification  = classification,
        .http_status     = error.status,
        .error_type      = error.type,
        .error_code      = error.code,
        .param           = error.param,
        .machine_message = error.message,
    };
}

RequestFailure make_generation_request_failure(const ApiError& error) {
    RequestFailure failure = make_request_failure(RequestFailurePhase::Generation, error);
    if (failure.classification == RequestFailureClass::ClientDisconnected) {
        failure.phase = RequestFailurePhase::Transport;
    }
    return failure;
}

RequestFailure make_internal_request_failure(RequestFailurePhase phase,
                                             std::string machine_message) {
    return RequestFailure{
        .phase           = phase,
        .classification  = RequestFailureClass::Internal,
        .http_status     = 500,
        .error_type      = "internal_error",
        .machine_message = std::move(machine_message),
    };
}

RequestFailure make_client_disconnected_failure(RequestFailurePhase phase) {
    return RequestFailure{
        .phase           = phase,
        .classification  = RequestFailureClass::ClientDisconnected,
        .http_status     = 499,
        .error_type      = "request_cancelled",
        .error_code      = "client_disconnected",
        .machine_message = "client disconnected",
    };
}

RequestFailure make_server_cancelled_failure(RequestFailurePhase phase) {
    return RequestFailure{
        .phase           = phase,
        .classification  = RequestFailureClass::Unavailable,
        .http_status     = 503,
        .error_type      = "server_error",
        .error_code      = "server_stopping",
        .machine_message = "the server stopped before the generation finished",
    };
}

GpuInterval gpu_interval(const ThroughputReport& report) {
    GpuInterval out;
    const auto& a = report.gpu_previous;
    const auto& b = report.gpu_current;
    if (!a.valid || !b.valid || report.interval_seconds <= 0.0) { return out; }
    // The counters are cumulative; one that went backwards (a driver reload) gives no delta.
    if (a.has_energy && b.has_energy && b.energy_millijoules >= a.energy_millijoules) {
        const double joules     = static_cast<double>(b.energy_millijoules - a.energy_millijoules) * 1e-3;
        out.energy_joules       = joules;
        out.average_power_watts = joules / report.interval_seconds;
        if (report.computed_prefill_tokens == 0 && report.committed_decode_tokens != 0) {
            out.joules_per_decode_token = joules / static_cast<double>(report.committed_decode_tokens);
        }
    }
    // Each policy on its own: a device that reports one, or one whose other counter went backwards, keeps it.
    const double interval_ns = report.interval_seconds * 1e9;
    if (a.has_power_violation && b.has_power_violation && b.power_violation_ns >= a.power_violation_ns) {
        out.power_violation_fraction = static_cast<double>(b.power_violation_ns - a.power_violation_ns) / interval_ns;
    }
    if (a.has_thermal_violation && b.has_thermal_violation && b.thermal_violation_ns >= a.thermal_violation_ns) {
        out.thermal_violation_fraction = static_cast<double>(b.thermal_violation_ns - a.thermal_violation_ns) / interval_ns;
    }
    return out;
}

bool report_has_activity(const ThroughputReport& report) {
    return report.computed_prefill_tokens != 0 || report.committed_decode_tokens != 0 ||
           report.decode_rounds != 0 || report.current.running_requests != 0 ||
           report.current.waiting_requests != 0 || report.current.paused_requests != 0 ||
           report.current.replaying_requests != 0 || report.current.materializing_requests != 0 ||
           report.current.terminal_pending_requests != 0 ||
           report.current.preemptions != report.previous.preemptions ||
           report.current.snapshot_restores != report.previous.snapshot_restores ||
           report.current.replay_restores != report.previous.replay_restores ||
           report.current.replayed_tokens != report.previous.replayed_tokens ||
           report.current.root_selections != report.previous.root_selections ||
           report.current.prefix_selections != report.previous.prefix_selections ||
           report.current.state_forks != report.previous.state_forks ||
           report.current.materialization_state_forks !=
               report.previous.materialization_state_forks ||
           report.current.state_restores != report.previous.state_restores ||
           report.current.partial_tail_cow_pages != report.previous.partial_tail_cow_pages ||
           report.current.device_state_occupied_slots !=
               report.previous.device_state_occupied_slots ||
           report.current.device_main_kv_occupied_pages !=
               report.previous.device_main_kv_occupied_pages ||
           report.current.device_backend_kv_occupied_pages !=
               report.previous.device_backend_kv_occupied_pages ||
           report.current.host_work.engine_boundary_ns !=
               report.previous.host_work.engine_boundary_ns ||
           report.current.host_work.program_submit_ns !=
               report.previous.host_work.program_submit_ns ||
           report.current.host_work.program_post_ns != report.previous.host_work.program_post_ns ||
           report.current.host_work.engine_commit_output_ns !=
               report.previous.host_work.engine_commit_output_ns ||
           report.current.host_work.engine_maintenance_ns !=
               report.previous.host_work.engine_maintenance_ns ||
           report.current.host_work.device_wait_ns != report.previous.host_work.device_wait_ns;
}

ThroughputReport ThroughputSampler::report_to(const infernix::RuntimeStats& current,
                                              const infernix::GpuTelemetrySample& gpu,
                                              Clock::time_point now) const {
    ThroughputReport report{
        .interval_seconds = std::chrono::duration<double>(now - time_).count(),
        .computed_prefill_tokens = current.computed_prefill_tokens - stats_.computed_prefill_tokens,
        .committed_decode_tokens = current.committed_decode_tokens - stats_.committed_decode_tokens,
        .decode_rounds           = current.decode_rounds - stats_.decode_rounds,
        .decode_row_rounds       = current.decode_row_rounds - stats_.decode_row_rounds,
        .previous                = stats_,
        .current                 = current,
    };
    report.gpu_previous = gpu_;
    report.gpu_current  = gpu;
    return report;
}

std::optional<ThroughputReport> ThroughputSampler::take(const infernix::RuntimeStats& current,
                                                        const infernix::GpuTelemetrySample& gpu,
                                                        Clock::time_point now) {
    std::optional<ThroughputReport> report;
    if (have_) { report = report_to(current, gpu, now); }
    // The three baselines move together, here and not after the report is written: a failed
    // write must not leave the GPU delta and the token delta covering different intervals.
    stats_ = current;
    gpu_   = gpu;
    time_  = now;
    have_  = true;
    return report;
}

std::optional<ThroughputReport> ThroughputSampler::peek(const infernix::RuntimeStats& current,
                                                        const infernix::GpuTelemetrySample& gpu,
                                                        Clock::time_point now) const {
    if (!have_) { return std::nullopt; }
    return report_to(current, gpu, now);
}

std::optional<ThroughputReport> ThroughputSampler::take_live(const EngineSource& engine, const GpuSource& gpu,
                                                              const ClockSource& clock) {
    const infernix::RuntimeStats current = engine();
    const Clock::time_point now          = clock();
    return take(current, gpu(), now);
}

std::optional<ThroughputReport> ThroughputSampler::peek_live(const EngineSource& engine, const GpuSource& gpu,
                                                             const ClockSource& clock) const {
    const infernix::RuntimeStats current = engine();
    const Clock::time_point now          = clock();
    return peek(current, gpu(), now);
}

GpuSampler make_gpu_sampler(int cuda_device, const GpuTelemetryFactory& make) {
    std::shared_ptr<const infernix::GpuTelemetry> telemetry;
    try {
        telemetry = make(cuda_device);
    } catch (...) {
        // Allocation or library failure: the GPU fields stay absent, the CPU and Engine report goes on.
        std::fprintf(stderr, "[infernix-serve] GPU telemetry unavailable; reporting continues without it\n");
    }
    return [telemetry = std::move(telemetry)]() -> infernix::GpuTelemetrySample {
        if (telemetry == nullptr) { return {}; }
        return telemetry->sample();
    };
}

} // namespace infernix::serve
