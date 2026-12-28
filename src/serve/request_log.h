#pragma once

// Optional full-precision JSONL measurement log. Human operational rendering is owned separately
// by operational_log.* and never consumes these serialized records.

#include "serve/request_events.h"
#include "serve/serve_options.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <memory>
#include <mutex>
#include <optional>
#include <string>

namespace spdlog {
class logger;
}

namespace infernix::serve {

inline constexpr int kRequestLogSchemaVersion        = 35;
inline constexpr const char* kRequestLogArtifactType = "infernix_serve_request_log";

struct ServerLogEnvironment {
    int device = 0;
    std::string gpu_name;
    std::string gpu_uuid;
    std::uint64_t total_device_memory_bytes = 0;
    int compute_capability_major            = 0;
    int compute_capability_minor            = 0;
    std::string cuda_compile_version;
    std::string cuda_runtime_version;
    std::string cuda_driver_version;
    std::optional<std::uint32_t> tdr_delay_seconds; // Windows: after how long it resets a GPU that does not answer
};

// Pure JSON formatters are public to repository tests. Each return value is one complete JSON
// object without a trailing newline.
std::string format_server_start_json(
    const std::string& server_instance_id, std::uint64_t timestamp_unix_ms,
    const ServeOptions& options, const infernix::EngineOptions& engine_options,
    const infernix::ModelSamplingDefaults& sampling_defaults, const std::string& public_model_id,
    const infernix::LoadSummary& load, const infernix::MemorySummary& memory,
    const ServerLogEnvironment& environment, std::optional<std::uint64_t> artifact_size_bytes);
std::string format_request_start_json(const std::string& server_instance_id,
                                      std::uint64_t timestamp_unix_ms,
                                      const RequestLogContext& context);
std::string
format_request_scheduling_json(const std::string& server_instance_id,
                               std::uint64_t timestamp_unix_ms, std::uint64_t request_id,
                               const std::string& http_request_id,
                               const infernix::GenerationSchedulingObservation& observation);
std::string format_request_rejected_json(const std::string& server_instance_id,
                                         std::uint64_t timestamp_unix_ms,
                                         const RequestRejectionLogContext& context);
std::string format_request_done_json(const std::string& server_instance_id,
                                     std::uint64_t timestamp_unix_ms,
                                     const RequestLogContext& context,
                                     const GenerationOutcome& outcome);
std::string format_request_error_json(const std::string& server_instance_id,
                                      std::uint64_t timestamp_unix_ms,
                                      const RequestLogContext& context, const std::string& message,
                                      const CompletedGenerations& completed = {});
std::string format_throughput_json(const std::string& server_instance_id,
                                   std::uint64_t timestamp_unix_ms, const ThroughputReport& report);

ServerLogEnvironment query_server_log_environment(int device);

// Opens in append mode so one campaign file can contain multiple independently started MTP/model
// blocks. Every line carries server_instance_id because request ids restart at one per process.
// With rotation, the file that reaches `max_bytes` becomes `PATH.1` (older files shift to
// `PATH.2` .. `PATH.keep`, the oldest is deleted) and a new `PATH` starts with a copy of this
// server's `server_start` record, so every retained file can be read on its own.
class JsonlRequestLog {
public:
    explicit JsonlRequestLog(const std::string& path,
                             const std::string& protected_artifact_path = {},
                             std::shared_ptr<spdlog::logger> logger     = {},
                             RequestLogRotation rotation                = {});

    JsonlRequestLog(const JsonlRequestLog&)            = delete;
    JsonlRequestLog& operator=(const JsonlRequestLog&) = delete;

    [[nodiscard]] bool enabled() const noexcept { return enabled_; }

    [[nodiscard]] const std::string& server_instance_id() const noexcept {
        return server_instance_id_;
    }

    void write_server_start(const ServeOptions& options,
                            const infernix::EngineOptions& engine_options,
                            const infernix::ModelSamplingDefaults& sampling_defaults,
                            const std::string& public_model_id, const infernix::LoadSummary& load,
                            const infernix::MemorySummary& memory);
    void write_request_start(const RequestLogContext& context);
    void write_request_scheduling(std::uint64_t request_id, const std::string& http_request_id,
                                  const infernix::GenerationSchedulingObservation& observation);
    void write_request_rejected(const RequestRejectionLogContext& context);
    void write_request_done(const RequestLogContext& context, const GenerationOutcome& outcome);
    void write_request_error(const RequestLogContext& context, const std::string& message, const CompletedGenerations& completed = {});
    void write_throughput(const ThroughputReport& report);

private:
    void append(std::string record);
    // Caller holds mutex_ (or is the constructor). Opens PATH to append, closing a last line that was cut short.
    [[nodiscard]] bool open_locked();
    // Caller holds mutex_. Returns a warning to log after the lock is released, or empty.
    [[nodiscard]] std::string rotate_locked();
    [[nodiscard]] std::string rotated_path(std::uint32_t index) const;

    std::string path_;
    std::string server_instance_id_;
    std::ofstream output_;
    std::mutex mutex_;
    std::shared_ptr<spdlog::logger> logger_;
    RequestLogRotation rotation_;
    std::string server_start_record_;
    std::uint64_t written_bytes_ = 0; // bytes in the current file
    bool enabled_                = false;
    bool failed_                 = false; // a write failed (a full disk): PATH is opened again from retry_at_ on
    std::chrono::steady_clock::time_point retry_at_{};
    std::uint64_t lost_ = 0; // records not written since then
};

} // namespace infernix::serve
