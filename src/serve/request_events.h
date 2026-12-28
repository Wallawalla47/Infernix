#pragma once

#include "core/gpu_telemetry.h"
#include "serve/generation_service.h"
#include "serve/reasoning_store.h"
#include "serve/request.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>

namespace infernix::serve {

struct RequestLogContext {
    std::uint64_t id = 0;
    std::string http_request_id;
    std::string label; // X-Infernix-Request-Label (empty: none)
    // The client's X-Request-Id and X-Session-Id (client_header_id; empty: none), for the live views.
    std::string client_request_id;
    std::string session_id;
    // X-Infernix-Proxy-Id (client_header_id; empty: none): the launcher's own id for the request it relays, so its
    // Usage page credits the right client when clients' labels repeat (DR-502).
    std::string proxy_id;
    std::string response_id;
    std::string protocol;
    std::string model;
    bool stream                             = false;
    std::size_t message_count               = 0;
    std::size_t media_item_count            = 0;
    int requested_output_tokens             = 0;
    bool requested_output_tokens_client_set = false;
    std::size_t tool_count                  = 0;
    ToolChoice tool_choice;
    bool has_tool_history = false;
    bool enable_thinking  = true;
    std::optional<std::uint32_t> thinking_budget;
    std::optional<RequestedReasoningEffort> requested_reasoning_effort;
    std::optional<bool> preserve_thinking;
    bool preserve_thinking_semantic_change = false;
    // Chat Completions: its assistant messages that arrived without reasoning, and those restored
    // (serve/reasoning_store.h); unset on the other protocols.
    std::optional<ReasoningRestore> reasoning;
    infernix::ResolvedSamplingParameters sampling;
    // The request's top_k where it was above the sampler's candidates (narrows_top_k); unset otherwise.
    std::optional<int> narrowed_top_k;
    double acquisition_seconds = 0.0;
    infernix::PromptPreparationStats preparation;
    // The prepared prompt's tokens and when the server took the request (PreparedRequest::started):
    // the live view's (LiveRequests) first figures before the Engine admits it.
    std::uint32_t prompt_tokens = 0;
    std::chrono::steady_clock::time_point started{};
    // The tool loop the cross-turn guard fired on (PreparedRequest::tool_loop).
    ToolLoop tool_loop;
};

struct RequestLogMetadata {
    std::string http_request_id;
    std::string response_id;
    std::string model;
    bool stream                            = false;
    bool output_tokens_explicit            = false;
    bool preserve_thinking_semantic_change = false;
    std::string label;
    std::optional<ReasoningRestore> reasoning; // RequestLogContext::reasoning
    std::string client_request_id;             // RequestLogContext::client_request_id
    std::string session_id;
    std::string proxy_id;                      // RequestLogContext::proxy_id
};

// A parsed generation request that failed during synchronous preparation. It intentionally has a
// separate shape because sampler and prompt semantics may not have resolved.
struct RequestRejectionLogContext {
    std::uint64_t id = 0;
    std::string http_request_id;
    std::string label;
    std::string response_id;
    std::string protocol;
    std::string model;
    bool stream                             = false;
    std::size_t message_count               = 0;
    std::size_t media_item_count            = 0;
    int requested_output_tokens             = 0;
    bool requested_output_tokens_client_set = false;
    std::size_t tool_count                  = 0;
    ToolChoice tool_choice;
    bool has_tool_history = false;
    std::optional<RequestedReasoningEffort> requested_reasoning_effort;
    ApiError error;
};

enum class RequestFailurePhase : std::uint8_t {
    Prepare,
    Generation,
    ResponseRender,
    ResponseStore,
    Transport,
    Http,
};

enum class RequestFailureClass : std::uint8_t {
    ClientInput,
    ClientDisconnected,
    Overload,
    Timeout,
    Unavailable,
    Upstream,
    Internal,
};

// The generations of a response that had returned when a later step failed it (a server-side tool, its next generation): work the
// Engine's counters hold and no other record would name.
struct CompletedGenerations {
    std::uint32_t generations         = 0;
    std::uint64_t prompt_tokens       = 0;
    std::uint64_t reused_prompt_tokens = 0;
    std::uint64_t completion_tokens   = 0;
    double seconds                    = 0; // their timings.total_seconds together
};

struct RequestFailure {
    RequestFailurePhase phase          = RequestFailurePhase::Generation;
    RequestFailureClass classification = RequestFailureClass::Internal;
    int http_status                    = 0;
    std::string error_type;
    std::string error_code;
    std::string param;
    // The exception's text: the JSONL measurement writer records it, and the operational log's record of an
    // internal error appends it (one line, at most 240 bytes) after "internal error: ".
    std::string machine_message;
};

// The terminal finish reason as it appears in the request log and the metrics JSON.
// One spelling for every writer; changing a string changes an external contract.
[[nodiscard]] inline const char* finish_reason_name(infernix::FinishReason reason) noexcept {
    switch (reason) {
    case infernix::FinishReason::None:
        return "none";
    case infernix::FinishReason::OutputLimit:
        return "output_limit";
    case infernix::FinishReason::ContextCapacity:
        return "context_capacity";
    case infernix::FinishReason::StopToken:
        return "stop_token";
    case infernix::FinishReason::StopString:
        return "stop_string";
    case infernix::FinishReason::Cancelled:
        return "cancelled";
    }
    return "unknown";
}

struct ThroughputReport {
    double interval_seconds               = 0.0;
    std::uint64_t computed_prefill_tokens = 0;
    std::uint64_t committed_decode_tokens = 0;
    std::uint64_t decode_rounds           = 0;
    std::uint64_t decode_row_rounds       = 0;
    infernix::RuntimeStats previous;
    infernix::RuntimeStats current;
    bool final_interval = false;
    // The device's NVML readings at the interval's start and end (clocks, power, temperature and
    // reasons are the end's; energy and the policy violations are the interval's deltas).
    infernix::GpuTelemetrySample gpu_previous;
    infernix::GpuTelemetrySample gpu_current;
};

// A throughput interval's device figures from its two NVML readings; absent ones are nullopt.
struct GpuInterval {
    std::optional<double> energy_joules;
    std::optional<double> average_power_watts;
    // Energy per committed decode token, in an interval that computed no prefill tokens.
    std::optional<double> joules_per_decode_token;
    std::optional<double> power_violation_fraction;
    std::optional<double> thermal_violation_fraction;
};
[[nodiscard]] GpuInterval gpu_interval(const ThroughputReport& report);

// Whether an interval did or changed anything worth a log line; an idle one is not logged.
[[nodiscard]] bool report_has_activity(const ThroughputReport& report);

// The throughput reporter's interval baseline: the Engine counters, the GPU sample and the time
// they were taken, always moved together.
class ThroughputSampler {
public:
    using Clock = std::chrono::steady_clock;

    // Takes one sample and moves the baseline to it. Returns the interval since the previous one,
    // none for the first sample. The baseline has moved when this returns, whatever the caller then
    // does with the report.
    [[nodiscard]] std::optional<ThroughputReport> take(const infernix::RuntimeStats& current,
                                                       const infernix::GpuTelemetrySample& gpu,
                                                       Clock::time_point now);
    // The interval since the last take without moving the baseline (the shutdown tail).
    [[nodiscard]] std::optional<ThroughputReport> peek(const infernix::RuntimeStats& current,
                                                       const infernix::GpuTelemetrySample& gpu,
                                                       Clock::time_point now) const;
    [[nodiscard]] bool has_baseline() const noexcept { return have_; }

    // take() and peek() over live sources: the timestamp is read right after the Engine's counters and before the GPU
    // query, which can take far longer than the counters' own read and does not always take the same time, so an
    // interval is measured between the instants its counters were read (RX-1250).
    using EngineSource = std::function<infernix::RuntimeStats()>;
    using GpuSource    = std::function<infernix::GpuTelemetrySample()>;
    using ClockSource  = std::function<Clock::time_point()>;
    [[nodiscard]] std::optional<ThroughputReport> take_live(const EngineSource& engine, const GpuSource& gpu,
                                                            const ClockSource& clock);
    [[nodiscard]] std::optional<ThroughputReport> peek_live(const EngineSource& engine, const GpuSource& gpu,
                                                            const ClockSource& clock) const;

private:
    [[nodiscard]] ThroughputReport report_to(const infernix::RuntimeStats& current,
                                             const infernix::GpuTelemetrySample& gpu,
                                             Clock::time_point now) const;

    infernix::RuntimeStats stats_;
    infernix::GpuTelemetrySample gpu_;
    Clock::time_point time_{};
    bool have_ = false;
};

// The optional GPU source of the reporter: a factory that throws (allocation failure) yields a
// sampler of invalid samples, so the report goes on without GPU fields.
using GpuSampler          = std::function<infernix::GpuTelemetrySample()>;
using GpuTelemetryFactory = std::function<std::shared_ptr<const infernix::GpuTelemetry>(int)>;
[[nodiscard]] GpuSampler make_gpu_sampler(int cuda_device, const GpuTelemetryFactory& make);

// A request that ended because its client went away counts as cancelled in every summary (the
// totals, the session statistics and the request log), whichever phase it was in.
[[nodiscard]] inline bool failure_counts_as_cancelled(const RequestFailure& failure) noexcept {
    return failure.classification == RequestFailureClass::ClientDisconnected;
}

RequestLogContext make_request_log_context(std::uint64_t id, std::string protocol,
                                           const GenerationRequest& request,
                                           const RequestLogMetadata& metadata,
                                           const PreparedRequest& prepared);
RequestRejectionLogContext make_request_rejection_log_context(std::uint64_t id,
                                                              std::string protocol,
                                                              const GenerationRequest& request,
                                                              const RequestLogMetadata& metadata,
                                                              ApiError error);

[[nodiscard]] RequestFailure make_request_failure(RequestFailurePhase phase, const ApiError& error);
[[nodiscard]] RequestFailure make_generation_request_failure(const ApiError& error);
[[nodiscard]] RequestFailure make_internal_request_failure(RequestFailurePhase phase,
                                                           std::string machine_message);
[[nodiscard]] RequestFailure make_client_disconnected_failure(RequestFailurePhase phase);

} // namespace infernix::serve
