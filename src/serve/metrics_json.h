#pragma once

// The JSON representation of GET /metrics?format=json. The key names are a consumer contract:
// monitor.py's frozen Strata mapping and the launcher read them directly (see docs/serving.md).
// Every string in the types below is engine-authored (protocol, finish and phase are server
// constants) except a request's label, the client's own X-Infernix-Request-Label (printable ASCII,
// at most 128 bytes; request_label); no request text is copied into them.

#include "core/host_memory.h"
#include "serve/console_stats.h"
#include "serve/generation_service.h"
#include "serve/request_events.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace infernix::serve {

inline constexpr const char* kMetricsJsonSchema   = "infernix.telemetry/1";
inline constexpr std::size_t kMetricsRequestLimit = 128;

[[nodiscard]] inline double unix_time_seconds() {
    return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch())
        .count();
}

struct MetricsJsonRequest {
    std::uint64_t id                      = 0;
    double time_unix                      = 0.0;
    std::string label; // X-Infernix-Request-Label; empty: none (rendered null)
    std::string proxy_id; // X-Infernix-Proxy-Id (RequestLogContext::proxy_id); empty: none (rendered null)
    std::string protocol;
    std::string finish;
    std::int64_t prompt_tokens            = 0;
    std::uint64_t cached_prompt_tokens    = 0;
    // GenerationOutcome::prefilled_tokens (both passes of a gated cut): the prefill rate's work.
    std::uint64_t prefilled_tokens        = 0;
    std::int64_t output_tokens            = 0;
    // The decode rate's tokens: output_token_intervals (each generation's first token comes from prefill).
    std::uint64_t decode_tokens           = 0;
    double ttft_seconds                   = 0.0;
    double prefill_seconds                = 0.0;
    double decode_seconds                 = 0.0;
    std::optional<double> total_seconds; // null for a failure whose start is unknown
    // GenerationTimings::max_output_gap_seconds and time_per_output_token (unset: rendered null).
    std::optional<double> output_pause_max_seconds;
    std::optional<double> per_output_token_seconds;
    std::uint64_t speculative_draft_tokens    = 0;
    std::uint64_t speculative_accepted_tokens = 0;
    std::uint64_t ngram_draft_tokens          = 0;
    std::uint64_t ngram_accepted_tokens       = 0;
    std::uint64_t expert_lookups              = 0;
    std::uint64_t expert_hits                 = 0;
    // GenerationOutcome::ablated and ablation_gate, a cancelled request's outcome included; false and unset on a row
    // with no outcome (make_metrics_json_failure: a failed request, or a cancelled one settled as a failure).
    bool ablated = false;
    std::optional<infernix::AblationGateDecision> ablation_gate;
};

// How the server applies an ablation sidecar (docs/ablate.md): none (no --ablate), to every request (--ablate), or to
// the requests its gate cuts (--dynamic-ablation on). Rendered as engine.ablation: null, "always" or "dynamic".
enum class MetricsAblationMode : std::uint8_t { None, Always, Dynamic };

struct MetricsJsonCounts {
    std::uint64_t completed = 0;
    std::uint64_t cancelled = 0;
    std::uint64_t failed    = 0;
    std::uint64_t rejected  = 0;
};

// Where a request in flight stands: queued until the Engine admits it, then prefill until its first
// output token, then decode.
enum class ActiveRequestPhase : std::uint8_t { Queued, Prefill, Decode };

[[nodiscard]] const char* active_request_phase_name(ActiveRequestPhase phase) noexcept;

// One request in flight, as live.active lists it. The token counts are its current generation's (a
// request continuing after a server-side tool shows its latest generation).
struct MetricsJsonActiveRequest {
    std::uint64_t id = 0;
    // The Engine's id once admitted (GenerationProgressObservation), the latest generation's; 0 before. Not
    // rendered in live.active.
    std::uint64_t engine_request_id = 0;
    // Every Engine request it has fed so far (a continuation after a server-side tool adds one): joins
    // GET /monitor's and GET /slots' Engine rows to the server's request.
    std::vector<std::uint64_t> engine_request_ids;
    std::string label; // X-Infernix-Request-Label; empty: none (rendered null)
    std::string protocol;
    // The client's own identifiers (LiveRequestIdentity); not rendered in live.active.
    std::string client_request_id;
    std::string session_id;
    std::string proxy_id; // X-Infernix-Proxy-Id; empty: none (rendered null in live.active)
    ActiveRequestPhase phase       = ActiveRequestPhase::Queued;
    std::uint32_t prompt_tokens    = 0;
    std::uint32_t cached_tokens    = 0;
    // Prompt tokens done, the cached ones included; prompt_tokens once the prompt is done.
    std::uint32_t processed_tokens = 0;
    std::uint32_t output_tokens    = 0;
    double elapsed_ms              = 0.0;
};

// The generation requests in flight: from their submission to the Engine (after prompt preparation)
// until their terminal record, fed by the Engine's progress observations
// (infernix::GenerationObservationOptions::progress). Thread-safe; a poll copies at most
// --max-concurrency + --max-pending-requests rows.
// Who a request in flight is, as the client named it.
struct LiveRequestIdentity {
    std::string label; // X-Infernix-Request-Label (empty: none)
    std::string protocol;
    // The client's X-Request-Id and X-Session-Id headers (client_header_id: empty when absent or not a
    // valid identifier).
    std::string client_request_id;
    std::string session_id;
    std::string proxy_id; // X-Infernix-Proxy-Id (empty: none)
};

class LiveRequests {
public:
    using Clock = std::chrono::steady_clock;

    // `started`: when the server took the request (its preparation's start); a default time point
    // stands for now.
    void begin(std::uint64_t id, LiveRequestIdentity identity, std::uint32_t prompt_tokens,
               Clock::time_point started);
    // The request's newest position; ignored once it has ended.
    void progress(std::uint64_t id, const infernix::GenerationProgressObservation& observation);
    void end(std::uint64_t id) noexcept;
    // A hosted-tool request whose round ended and whose next one is not yet admitted: queued again, with the
    // finished round's decode position and engine id retired (the ids it fed stay listed).
    void requeue(std::uint64_t id) noexcept;
    // Oldest first (by server request id).
    [[nodiscard]] std::vector<MetricsJsonActiveRequest> rows(Clock::time_point now) const;

private:
    struct Entry {
        LiveRequestIdentity identity;
        Clock::time_point started;
        bool admitted = false;
        infernix::GenerationProgressObservation position;
        std::vector<std::uint64_t> engine_request_ids;
    };

    mutable std::mutex mutex_;
    std::map<std::uint64_t, Entry> entries_;
};

// What one reporting interval ran, in tokens a second over all requests.
struct ThroughputRates {
    double decode  = 0.0; // over the whole interval, prompts and idle time included
    double prefill = 0.0;
    // Over the time its decode rounds took, as the session statistics' decode rate: none in an interval without a round.
    std::optional<double> decode_only;
};

struct MetricsJsonSnapshot {
    std::string instance_id;
    std::string model;
    std::string architecture;
    std::string weights;
    std::string kv;
    std::string speculative_backend;
    double time_unix       = 0.0;
    double start_time_unix = 0.0;
    std::uint32_t max_context     = 0;
    std::uint32_t max_concurrency = 0;
    std::uint32_t preparing       = 0; // GenerationBackend::preparing_requests
    MetricsAblationMode ablation  = MetricsAblationMode::None;
    // What decides a reply besides the request: the executable, the artifact's file, the route and the adapters.
    // Constant while the server runs; a client that keeps results by server compares them (infernix-eval).
    std::string build;    // ServeOptions::build_identity (empty: null)
    std::string artifact; // the entry file's name, size and modification time (empty: null)
    std::string prefill_signature;
    std::vector<std::string> fast_paths;
    bool lossless = false;
    std::string lora_adapter;   // empty: null, as the three below
    std::string dynamic_lora_adapter;
    std::string loop_adapter;
    std::string ablate_sidecar;
    std::string serving; // serving_settings_json (empty: null)
    infernix::RuntimeStats stats{};
    // `memory`: the parts are stats.memory; the device's and the host's totals and this process's use are these
    // readings (GenerationBackend::device_memory, host_memory_snapshot), taken with the snapshot.
    infernix::DeviceMemoryReading device_memory{};
    HostMemorySnapshot host_memory{};
    MetricsJsonCounts counts{};
    std::optional<ThroughputRates> rates; // RequestHistory::rates
    // The requests in flight (LiveRequests::rows), rendered as live.active.
    std::vector<MetricsJsonActiveRequest> active;
    std::vector<MetricsJsonRequest> requests;
    // The console statistics panel's aggregates (session and last ten), rendered as
    // `session_stats`; absent when not supplied.
    std::optional<ConsoleStatsSnapshot> session_stats;
};

enum class MetricsFormat : std::uint8_t { Prometheus, Json, Invalid };

// Pure: query/header in, representation out. An unknown explicit format is Invalid (the route
// answers 400); an absent format keeps Prometheus unless the Accept field ranks JSON above text
// (media ranges and qvalues, RFC 9110 12.5.1; equal quality keeps the text default).
[[nodiscard]] MetricsFormat select_metrics_format(std::string_view format_param,
                                                  std::string_view accept_header) noexcept;

[[nodiscard]] std::string render_metrics_json(const MetricsJsonSnapshot& snapshot);

// engine.serving: the options that change what a reply holds and that engine's other fields do not say, as a JSON
// object with a `version`. Unset options are null (the model's default, which the build and the artifact decide).
// `files`: what the options load beside the artifact, each file's option and identity (empty: none), so that an adapter
// replaced at its path is seen. No ports, paths, counters or times of the run. Raise the version when a key changes its
// meaning.
struct ServingFile {
    const char* option;
    std::string identity;
};
[[nodiscard]] std::string serving_settings_json(const ServeOptions& options, std::span<const ServingFile> files);

inline constexpr const char* kMonitorJsonSchema = "infernix.monitor/1";

[[nodiscard]] const char* request_monitor_phase_name(infernix::RequestMonitorPhase phase) noexcept;

// GET /monitor: each request the Engine holds (infernix::Engine::request_monitor), with the server's
// request id, label and protocol where it is one of the server's requests in flight (`active`, joined
// by Engine id; an Engine idle-time prefill or a request not yet admitted has none).
[[nodiscard]] std::string render_monitor_json(const infernix::RequestMonitor& monitor,
                                              const std::vector<MetricsJsonActiveRequest>& active,
                                              double time_unix);

// GET /slots: llama.cpp's slot array (its server's GET /slots), one object per lane in lane order, idle
// lanes included, so supervisors written for llama.cpp read Infernix's lanes. llama.cpp's fields carry
// what applies (`id_task`: the Engine request id, -1 idle; `next_token[0].n_decoded`: output tokens;
// `n_remain` -1: unknown); its `params` (per-request sampling) are not reported. Infernix's own facts
// are under `infernix`: the monitor phase, whether the lane is a decision lane, the resident's token
// counts, its prefill and decode rates from the Engine's own timings (prefill_seconds, decode_seconds:
// every poller sees the same), and the server request that fed it (`active`, joined by any of its
// Engine ids) with the client's X-Request-Id and X-Session-Id. No prompt or output text.
struct SlotsFacts {
    std::uint32_t lanes          = 0; // EngineOptions::max_concurrency, the decision lanes included
    std::uint32_t decision_lanes = 0; // the last ones
    std::uint32_t n_ctx          = 0;
    bool speculative             = false;
};

[[nodiscard]] std::string render_slots_json(const infernix::RequestMonitor& monitor,
                                            const std::vector<MetricsJsonActiveRequest>& active,
                                            const SlotsFacts& facts);

// Whether every lane an ordinary request could take holds a request (GET /slots?fail_on_no_slot=1 then
// answers 503); a decision lane does not count.
[[nodiscard]] bool slots_all_busy(const infernix::RequestMonitor& monitor, const SlotsFacts& facts);

[[nodiscard]] MetricsJsonRequest make_metrics_json_request(std::uint64_t id,
                                                           const RequestLogContext& context,
                                                           const GenerationOutcome& outcome,
                                                           double time_unix);
[[nodiscard]] MetricsJsonRequest make_metrics_json_failure(std::uint64_t id,
                                                           const RequestLogContext& context,
                                                           bool cancelled, double time_unix,
                                                           std::chrono::steady_clock::time_point settled);

// Bounded terminal-request window plus the last reporting interval's rates. Not durable by design:
// --request-log-jsonl is the durable record.
class RequestHistory {
public:
    void done(const RequestLogContext& context, const GenerationOutcome& outcome);
    void failure(const RequestLogContext& context, bool cancelled);
    void set_rates(const ThroughputRates& rates);
    [[nodiscard]] std::vector<MetricsJsonRequest> rows() const;
    [[nodiscard]] std::optional<ThroughputRates> rates() const; // none before the first interval

private:
    mutable std::mutex mutex_;
    std::deque<MetricsJsonRequest> rows_;
    std::optional<ThroughputRates> rates_;
};

// Whether an interval's rates are published and its log line is due: the rates follow every valid
// interval (an idle one is zero, so a finished workload stops showing its last throughput); the
// return value is the log's predicate, report_has_activity.
bool publish_throughput_rates(RequestHistory& history, const ThroughputReport& report);

} // namespace infernix::serve
