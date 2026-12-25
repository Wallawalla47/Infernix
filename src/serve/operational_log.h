#pragma once

#include "serve/request_events.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

namespace spdlog {
class logger;
}

namespace infernix::serve {

enum class OperationalSeverity : std::uint8_t {
    Info,
    Warning,
    Error,
};

struct OperationalRecord {
    OperationalSeverity severity = OperationalSeverity::Info;
    std::string message;
};

[[nodiscard]] OperationalRecord render_request_start(const RequestLogContext& context);
[[nodiscard]] OperationalRecord render_request_rejected(const RequestRejectionLogContext& context);
[[nodiscard]] OperationalRecord render_request_done(const RequestLogContext& context,
                                                    const GenerationOutcome& outcome);
[[nodiscard]] std::optional<OperationalRecord>
render_tool_call_fallback(const RequestLogContext& context, const GenerationOutcome& outcome);
[[nodiscard]] OperationalRecord render_request_failure(const RequestLogContext& context,
                                                       const RequestFailure& failure);
[[nodiscard]] OperationalRecord render_response_failure(std::uint64_t request_id,
                                                        const RequestFailure& failure);
[[nodiscard]] OperationalRecord render_throughput(const ThroughputReport& report);
// The startup note that a request without an output limit stops at --default-max-tokens, when the
// per-request context is at least kOutputLimitNoteRatio times that limit; empty otherwise.
inline constexpr std::uint32_t kOutputLimitNoteRatio = 4;
[[nodiscard]] std::optional<OperationalRecord> render_output_limit_note(std::uint32_t max_context,
                                                                        int default_max_tokens);

// Process-wide switch for colouring the operational stats lines. The serve sets this
// from --log-colours (default off) before logging starts; the [timestamp] [level]
// prefix rendered by the sink pattern stays plain.
void set_operational_log_colours(bool enabled);
[[nodiscard]] bool operational_log_colours_enabled();

class OperationalLog {
public:
    explicit OperationalLog(std::shared_ptr<spdlog::logger> logger);

    void request_start(const RequestLogContext& context) const;
    void request_rejected(const RequestRejectionLogContext& context) const;
    void request_done(const RequestLogContext& context, const GenerationOutcome& outcome) const;
    void request_failure(const RequestLogContext& context, const RequestFailure& failure) const;
    void response_failure(std::uint64_t request_id, const RequestFailure& failure) const;
    void throughput(const ThroughputReport& report) const;
    void http_failure(std::string_view endpoint, const RequestFailure& failure,
                      std::string_view request_id = {}) const;
    void engine_capacity(const GenerationService& service) const;
    void warmup_started() const;
    void warmup_complete(double seconds) const;
    void warmup_failure(double seconds, std::string_view detail) const;
    void bind_failure(std::string_view host, int port, std::string_view reason) const;
    void listen_failure(std::string_view host, int port) const;
    void server_ready(std::string_view host, int port, std::string_view model_id,
                      bool auth_enabled) const;
    void server_stopped() const;
    void server_failure(bool serving, std::string_view detail) const;
    // The Engine failed while serving; the server stops and exits with kEngineFailureExitStatus.
    void engine_failure_exit(int status) const;
    // A unit the Engine's thread has not come back from (UnitWatch): still running, and given up.
    void unit_overdue(double seconds) const;
    void unit_lost(double seconds, int status) const;
    // Writes a record rendered elsewhere, such as the stop policy's (serve/stop_control.h).
    void write(OperationalRecord record) const;

private:
    std::shared_ptr<spdlog::logger> logger_;
    // The first request whose instruction roles the chat template lowered has said so.
    mutable std::atomic<bool> role_lowering_noted_{false};
    // The first request whose top_k was narrowed has said so.
    mutable std::atomic<bool> narrowed_top_k_noted_{false};
};

} // namespace infernix::serve
