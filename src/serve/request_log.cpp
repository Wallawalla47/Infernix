#include "serve/request_log.h"
#include "product/constraint_observation.h"
#include "serve/ablation_gate_json.h"
#include "product/logging/pretty_format.h"
#include "product/kv_window_options.h"
#include "product/logits_options.h"
#include "product/speculative_options.h"

#include <spdlog/logger.h>

#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <filesystem>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>

#ifdef _WIN32
#include <process.h>
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace infernix::serve {
namespace {

using Json = nlohmann::json;

// One JSONL record. A string that is not UTF-8 (an argv or a path in the Windows ANSI code page, an exception's
// text) is written with U+FFFD in place of its bad bytes: a strict dump throws, which aborted the startup record
// and leaked out of the request failure path.
std::string dump_record(const Json& record) { return record.dump(-1, ' ', false, Json::error_handler_t::replace); }

// The log is a text-mode stream: each '\n' is written as "\r\n" on Windows.
#ifdef _WIN32
constexpr std::uint64_t kLineTerminatorBytes = 2;
#else
constexpr std::uint64_t kLineTerminatorBytes = 1;
#endif

template <class T>
T monotonic_delta(T previous, T current) noexcept {
    return current >= previous ? current - previous : T{};
}

std::uint64_t unix_time_ms() {
    const auto now = std::chrono::system_clock::now().time_since_epoch();
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(now).count());
}

std::string new_server_instance_id() {
    const auto now    = std::chrono::system_clock::now().time_since_epoch();
    const auto micros = std::chrono::duration_cast<std::chrono::microseconds>(now).count();
#ifdef _WIN32
    const auto process_id = ::_getpid();
#else
    const auto process_id = ::getpid();
#endif
    return "serve-" + std::to_string(static_cast<long long>(process_id)) + '-' +
           std::to_string(micros);
}

std::filesystem::path normalized_absolute_path(const std::string& value) {
    std::error_code error;
    std::filesystem::path path = std::filesystem::weakly_canonical(value, error);
    if (!error) { return path; }
    error.clear();
    path = std::filesystem::absolute(value, error);
    return error ? std::filesystem::path(value).lexically_normal() : path.lexically_normal();
}

std::string cuda_version_string(int version) {
    if (version <= 0) { return {}; }
    return std::to_string(version / 1000) + '.' + std::to_string((version % 1000) / 10);
}

std::string cuda_uuid_string(const cudaUUID_t& uuid) {
    std::ostringstream out;
    out << "GPU-" << std::hex << std::setfill('0');
    for (int i = 0; i < 16; ++i) {
        if (i == 4 || i == 6 || i == 8 || i == 10) { out << '-'; }
        out << std::setw(2) << static_cast<unsigned int>(static_cast<unsigned char>(uuid.bytes[i]));
    }
    return out.str();
}

Json tool_call_parse_json(const infernix::ToolCallParseDiagnostics& diagnostics) {
    return Json{{"marker_seen", diagnostics.marker_seen},
                {"structured_call_count", diagnostics.structured_call_count},
                {"empty_arguments_omitted", diagnostics.empty_arguments_omitted},
                {"schema_mismatch_arguments", diagnostics.schema_mismatch_arguments},
                {"duplicate_parameters_repaired", diagnostics.duplicate_parameters_repaired},
                {"arguments_unwrapped", diagnostics.arguments_unwrapped},
                {"required_arguments_missing", diagnostics.required_arguments_missing},
                {"notation_calls", diagnostics.notation_calls},
                {"fallback_reason",
                 infernix::tool_call_parse_fallback_reason_name(diagnostics.fallback_reason)},
                {"repeated_call_text", diagnostics.repeated_call_text},
                {"repeated_answer_text", diagnostics.repeated_answer_text},
                {"tolerant_recovered", diagnostics.tolerant_recovered},
                {"recovered_from_reasoning", diagnostics.recovered_from_reasoning}};
}

std::string tool_choice_name(const ToolChoice& choice) {
    switch (choice.mode) {
    case ToolChoiceMode::Auto:
        return "auto";
    case ToolChoiceMode::None:
        return "none";
    case ToolChoiceMode::Required:
        return "required"; // a named tool and Anthropic's `any` and `tool` too
    }
    return "unknown";
}

Json requested_reasoning_effort_json(const std::optional<RequestedReasoningEffort>& requested) {
    return requested ? Json(std::string(requested_reasoning_effort_name(*requested)))
                     : Json(nullptr);
}

const char* kv_cache_json_name(infernix::KvCacheStorage storage) {
    switch (storage) {
    case infernix::KvCacheStorage::BFloat16:
        return "bf16";
    case infernix::KvCacheStorage::Int8Group64:
        return "int8-group64";
    case infernix::KvCacheStorage::Fp8E4M3Row256:
        return "fp8-e4m3-row256";
    case infernix::KvCacheStorage::Nvfp4Group16:
        return "nvfp4";
    case infernix::KvCacheStorage::Fp8KeyNvfp4Value:
        return "k8v4";
    case infernix::KvCacheStorage::Q4KeyVq2Value:
        return "k4v2";
    case infernix::KvCacheStorage::Bf16Packed:
        return "bf16p";
    case infernix::KvCacheStorage::Fp8Blocked:
        return "fp8-blocked";
    }
    return "unknown";
}

const char* kv_capacity_mode_name(infernix::KvCapacityMode mode) {
    return mode == infernix::KvCapacityMode::Automatic ? "auto" : "explicit";
}

const char* proposal_head_name(infernix::ProposalHead proposal) {
    switch (proposal) {
    case infernix::ProposalHead::Full: return "full";
    case infernix::ProposalHead::Optimized: return "optimized";
    case infernix::ProposalHead::Auto: return "auto";
    }
    return "unknown";
}

const char* prefix_reuse_path_name(infernix::PrefixReusePath path) {
    switch (path) {
    case infernix::PrefixReusePath::Root:
        return "root";
    case infernix::PrefixReusePath::HybridEndpoint:
        return "hybrid_endpoint";
    case infernix::PrefixReusePath::HybridSnapshot:
        return "hybrid_snapshot";
    }
    return "unknown";
}

Json event_base(const std::string& server_instance_id, std::uint64_t timestamp, const char* event) {
    return Json{{"artifact_type", kRequestLogArtifactType},
                {"schema_version", kRequestLogSchemaVersion},
                {"event", event},
                {"timestamp_unix_ms", timestamp},
                {"server_instance_id", server_instance_id}};
}

const char* scheduling_transition_name(infernix::GenerationSchedulingTransition transition) {
    using Transition = infernix::GenerationSchedulingTransition;
    switch (transition) {
    case Transition::PauseStarted:
        return "pause_started";
    case Transition::Paused:
        return "paused";
    case Transition::RestoreStarted:
        return "restore_started";
    case Transition::Restored:
        return "restored";
    case Transition::ReplayComplete:
        return "replay_complete";
    case Transition::RecoveryComplete:
        return "recovery_complete";
    case Transition::Terminal:
        return "terminal";
    }
    throw std::logic_error("invalid scheduling transition");
}

Json recovery_route_json(infernix::GenerationRecoveryRoute route) {
    switch (route) {
    case infernix::GenerationRecoveryRoute::None:
        return nullptr;
    case infernix::GenerationRecoveryRoute::Replay:
        return "replay";
    }
    throw std::logic_error("invalid recovery route");
}

Json sampler_json(const infernix::ResolvedSamplingParameters& sampling) {
    return Json{{"temperature", sampling.temperature},
                {"top_p", sampling.top_p},
                {"top_k", sampling.top_k},
                {"min_p", sampling.min_p},
                {"presence_penalty", sampling.presence_penalty},
                {"frequency_penalty", sampling.frequency_penalty},
                {"seed", sampling.seed}};
}

Json preset_json(const infernix::SamplingPreset& preset) {
    return Json{{"temperature", preset.temperature},
                {"top_p", preset.top_p},
                {"top_k", preset.top_k},
                {"min_p", preset.min_p},
                {"presence_penalty", preset.presence_penalty},
                {"frequency_penalty", preset.frequency_penalty}};
}

Json overrides_json(const infernix::SamplingOverrides& overrides) {
    Json result{{"temperature", nullptr},
                {"top_p", nullptr},
                {"top_k", nullptr},
                {"min_p", nullptr},
                {"presence_penalty", nullptr},
                {"frequency_penalty", nullptr},
                {"seed", nullptr}};
    if (overrides.temperature) { result["temperature"] = *overrides.temperature; }
    if (overrides.top_p) { result["top_p"] = *overrides.top_p; }
    if (overrides.top_k) { result["top_k"] = *overrides.top_k; }
    if (overrides.min_p) { result["min_p"] = *overrides.min_p; }
    if (overrides.presence_penalty) { result["presence_penalty"] = *overrides.presence_penalty; }
    if (overrides.frequency_penalty) { result["frequency_penalty"] = *overrides.frequency_penalty; }
    if (overrides.seed) { result["seed"] = *overrides.seed; }
    return result;
}

// A Chat Completions request's assistant messages by kind, as /metrics counts them; null elsewhere.
Json reasoning_counts_json(const std::optional<ReasoningRestore>& reasoning, bool restored) {
    if (!reasoning) { return nullptr; }
    const ReasoningCounts& counts = restored ? reasoning->restored : reasoning->missing;
    return Json{{"tool_call", counts.tool_calls}, {"answer", counts.answers}};
}

Json request_json(const RequestLogContext& context) {
    Json thinking_budget = nullptr;
    if (context.thinking_budget) { thinking_budget = *context.thinking_budget; }
    return Json{{"request_id", context.id},
                {"http_request_id", context.http_request_id},
                {"label", context.label.empty() ? Json(nullptr) : Json(context.label)},
                {"response_id", context.response_id},
                {"protocol", context.protocol},
                {"model", context.model},
                {"stream", context.stream},
                {"message_count", context.message_count},
                {"media_item_count", context.media_item_count},
                {"requested_output_tokens", context.requested_output_tokens},
                {"requested_output_tokens_source",
                 context.requested_output_tokens_client_set ? "client" : "server_default"},
                {"tool_count", context.tool_count},
                {"tool_choice", tool_choice_name(context.tool_choice)},
                {"has_tool_history", context.has_tool_history},
                {"enable_thinking", context.enable_thinking},
                {"thinking_budget", std::move(thinking_budget)},
                {"requested_reasoning_effort",
                 requested_reasoning_effort_json(context.requested_reasoning_effort)},
                {"preserve_thinking",
                 context.preserve_thinking ? Json(*context.preserve_thinking) : Json(nullptr)},
                {"preserve_thinking_semantic_change", context.preserve_thinking_semantic_change},
                {"reasoning_missing", reasoning_counts_json(context.reasoning, false)},
                {"reasoning_restored", reasoning_counts_json(context.reasoning, true)},
                {"sampling", sampler_json(context.sampling)},
                {"tool_loop_guard", context.tool_loop.repeats == 0
                                        ? Json(nullptr)
                                        : Json{{"period", context.tool_loop.period},
                                               {"repeats", context.tool_loop.repeats}}}};
}

Json preparation_json(const RequestLogContext& context) {
    const PromptPreparationStats& stats = context.preparation;
    return Json{{"total", stats.seconds},
                {"acquisition", context.acquisition_seconds},
                {"media_preprocess", stats.media_preprocess_seconds},
                {"media_preprocess_work", stats.media_preprocess_work_seconds},
                {"tokenize", stats.tokenize_seconds},
                {"media_items", stats.media_items},
                {"media_bytes", stats.media_bytes},
                {"raw_patches", stats.raw_patches},
                {"vision_tokens", stats.vision_tokens},
                {"patch_bytes", stats.patch_bytes},
                {"cache_hits", stats.media_cache_hits},
                {"cache_misses", stats.media_cache_misses},
                {"singleflight_waits", stats.media_singleflight_waits},
                {"built_patch_bytes", stats.built_patch_bytes},
                {"reused_patch_bytes", stats.reused_patch_bytes},
                {"instruction_role_lowerings", stats.instruction_role_lowerings}};
}

Json rejected_request_json(const RequestRejectionLogContext& context) {
    return Json{{"request_id", context.id},
                {"http_request_id", context.http_request_id},
                {"label", context.label.empty() ? Json(nullptr) : Json(context.label)},
                {"response_id", context.response_id},
                {"protocol", context.protocol},
                {"model", context.model},
                {"stream", context.stream},
                {"message_count", context.message_count},
                {"media_item_count", context.media_item_count},
                {"requested_output_tokens", context.requested_output_tokens},
                {"requested_output_tokens_source",
                 context.requested_output_tokens_client_set ? "client" : "server_default"},
                {"tool_count", context.tool_count},
                {"tool_choice", tool_choice_name(context.tool_choice)},
                {"has_tool_history", context.has_tool_history},
                {"requested_reasoning_effort",
                 requested_reasoning_effort_json(context.requested_reasoning_effort)}};
}

Json error_json(const ApiError& error) {
    Json code  = error.code.empty() ? Json(nullptr) : Json(error.code);
    Json param = error.param.empty() ? Json(nullptr) : Json(error.param);
    return Json{{"status", error.status},
                {"type", error.type},
                {"code", std::move(code)},
                {"param", std::move(param)},
                {"message", error.message}};
}

Json arena_json(const infernix::ArenaMemorySummary& arena) {
    return Json{{"capacity_bytes", arena.capacity_bytes},
                {"used_bytes", arena.used_bytes},
                {"peak_used_bytes", arena.peak_used_bytes}};
}

Json vision_workspace_json(const std::optional<infernix::VisionWorkspaceMemorySummary>& vision) {
    if (!vision) { return nullptr; }
    return Json{{"aggregate_prompt_tokens", vision->aggregate_prompt_tokens},
                {"max_item_tokens", vision->max_item_tokens},
                {"general_capacity_bytes", vision->general_capacity_bytes},
                {"encode_peak_bytes", vision->encode_peak_bytes},
                {"handoff_offset_bytes", vision->handoff_offset_bytes},
                {"handoff_capacity_bytes", vision->handoff_capacity_bytes},
                {"handoff_active_bytes", vision->handoff_active_bytes},
                {"handoff_peak_bytes", vision->handoff_peak_bytes}};
}

Json speculative_json(const GenerationOutcome& outcome) {
    // The verified rounds by accepted drafts, and each round in order as [drafted, accepted, n-gram].
    Json histogram = Json::array();
    Json steps     = Json::array();
    for (const auto& step : outcome.speculative.round_steps) {
        while (histogram.size() <= step.accepted) { histogram.push_back(0); }
        histogram[step.accepted] = histogram[step.accepted].get<std::uint64_t>() + 1;
        steps.push_back(Json::array({step.drafted, step.accepted, step.ngram ? 1 : 0}));
    }
    const auto optional = [](const std::optional<std::uint64_t>& value) {
        return value ? Json(*value) : Json(nullptr);
    };
    return Json{
        {"backend", product::speculative_backend_name(outcome.speculative.backend)},
        {"accepted_length_histogram", std::move(histogram)},
        {"round_steps", std::move(steps)},
        {"output_4grams", optional(outcome.output_4grams)},
        {"output_4grams_in_prompt", optional(outcome.output_4grams_in_prompt)},
        {"draft_window", outcome.speculative.draft_window},
        {"rounds", outcome.speculative.rounds},
        {"drafted_tokens", outcome.speculative.drafted_tokens},
        {"accepted_tokens", outcome.speculative.accepted_tokens},
        {"fallback_steps", outcome.speculative.fallback_steps},
        {"accepted_per_position", outcome.speculative.accepted_per_position},
        {"rounds_by_draft_length", outcome.speculative.rounds_by_draft_length},
        {"ngram_rounds", outcome.speculative.ngram_rounds},
        {"ngram_drafted_tokens", outcome.speculative.ngram_drafted_tokens},
        {"ngram_accepted_tokens", outcome.speculative.ngram_accepted_tokens},
        {"ngram_archive_rounds", outcome.speculative.ngram_archive_rounds},
        {"ngram_archive_drafted_tokens", outcome.speculative.ngram_archive_drafted_tokens},
        {"ngram_archive_accepted_tokens", outcome.speculative.ngram_archive_accepted_tokens},
        {"tree_rounds", outcome.speculative.tree_rounds},
        {"tree_side_rounds", outcome.speculative.tree_side_rounds},
        {"tree_side_accepted_tokens", outcome.speculative.tree_side_accepted_tokens},
        {"ngram_tree_rounds", outcome.speculative.ngram_tree_rounds},
        {"ngram_tree_side_rounds", outcome.speculative.ngram_tree_side_rounds},
        {"ngram_tree_side_accepted_tokens", outcome.speculative.ngram_tree_side_accepted_tokens},
        {"ngram_archive",
         {{"enabled", outcome.ngram_archive.enabled},
          {"bound", outcome.ngram_archive.bound},
          {"published", outcome.ngram_archive.published},
          {"generation", outcome.ngram_archive.generation},
          {"sources", outcome.ngram_archive.sources},
          {"session_bytes", outcome.ngram_archive.session_bytes},
          {"total_bytes", outcome.ngram_archive.total_bytes},
          {"sampling_seed", outcome.ngram_archive.sampling_seed
                                ? Json(*outcome.ngram_archive.sampling_seed)
                                : Json(nullptr)}}}};
}

Json scheduling_json(const infernix::GenerationSchedulingStats& stats) {
    return Json{{"preemptions", stats.preemptions},
                {"snapshot_restores", stats.snapshot_restores},
                {"replay_restores", stats.replay_restores},
                {"replayed_tokens", stats.replayed_tokens},
                {"paused_ns", stats.paused_ns}};
}

Json admission_json(const infernix::GenerationAdmissionStats& stats) {
    const char* reason = nullptr;
    switch (stats.fallback_reason) {
    case infernix::AdmissionFallbackReason::None:
        reason = "none";
        break;
    case infernix::AdmissionFallbackReason::SourceInvalid:
        reason = "source_invalid";
        break;
    case infernix::AdmissionFallbackReason::CapacityLimit:
        reason = "capacity_limit";
        break;
    case infernix::AdmissionFallbackReason::IsolatedCapacity:
        reason = "isolated_capacity";
        break;
    }
    if (!reason) { throw std::logic_error("invalid admission fallback reason"); }
    return Json{{"preferred_reused_tokens", stats.preferred_reused_tokens},
                {"source_wait_seconds", stats.source_wait_seconds},
                {"fallback_reason", reason}};
}

double nanoseconds_to_seconds(std::uint64_t value) noexcept {
    return static_cast<double>(value) * 1.0e-9;
}

double nanoseconds_to_microseconds(std::uint64_t value) noexcept {
    return static_cast<double>(value) * 1.0e-3;
}

double request_host_exposed_seconds(const infernix::GenerationEngineTiming& timing) noexcept {
    return timing.engine_boundary_exposed_seconds + timing.program_submit_exposed_seconds +
           timing.program_post_exposed_seconds + timing.engine_commit_output_exposed_seconds +
           timing.engine_maintenance_exposed_seconds;
}

Json request_engine_timing_json(const infernix::GenerationEngineTiming& timing) {
    return Json{
        {"queue_wait_seconds", timing.queue_wait_seconds},
        {"host_exposed_seconds",
         Json{{"engine_boundary", timing.engine_boundary_exposed_seconds},
              {"program_submit", timing.program_submit_exposed_seconds},
              {"program_post", timing.program_post_exposed_seconds},
              {"engine_commit_output", timing.engine_commit_output_exposed_seconds},
              {"engine_maintenance", timing.engine_maintenance_exposed_seconds},
              {"total", request_host_exposed_seconds(timing)}}},
        {"device_wait_exposed_seconds", timing.device_wait_exposed_seconds},
        {"constraint_draft_wait_exposed_seconds", timing.constraint_draft_wait_exposed_seconds},
        {"decode", Json{{"host_exposed_seconds", timing.decode_host_exposed_seconds},
                        {"device_wait_exposed_seconds", timing.decode_device_wait_exposed_seconds},
                        {"rounds", timing.decode_rounds}}},
        {"units", Json{{"prefill", timing.prefill_units}, {"control", timing.control_units}}},
    };
}

Json work_timing_json(const infernix::GenerationWorkTiming& timing) {
    return Json{{"submit_seconds", timing.submit_seconds},
                {"wait_seconds", timing.wait_seconds},
                {"post_seconds", timing.post_seconds},
                {"gpu_seconds", timing.gpu_seconds}};
}

Json first_output_timing_json(const infernix::GenerationFirstOutputTiming& timing) {
    return Json{{"elapsed_seconds", timing.elapsed_seconds},
                {"initial_binding_seconds", timing.initial_binding_seconds},
                {"engine", request_engine_timing_json(timing.engine)},
                {"prefill", work_timing_json(timing.prefill)},
                {"replay", work_timing_json(timing.replay)},
                {"scheduling", scheduling_json(timing.scheduling)},
                {"computed_prefill_tokens", timing.computed_prefill_tokens}};
}

// The interval's long stretches of one phase (RuntimeHostWorkStats::kLongPhaseNs). Their longest is that since the warm-up, so it
// belongs to this interval only when the interval had one.
Json long_phase_json(const infernix::DurationCounter& previous, const infernix::DurationCounter& current) {
    const std::uint64_t count = monotonic_delta(previous.count, current.count);
    return Json{{"count", count},
                {"seconds", nanoseconds_to_seconds(monotonic_delta(previous.total_ns, current.total_ns))},
                {"longest_seconds", count ? Json(nanoseconds_to_seconds(current.max_ns)) : Json(nullptr)}};
}

infernix::RuntimeHostWorkStats host_work_delta(const infernix::RuntimeHostWorkStats& previous,
                                             const infernix::RuntimeHostWorkStats& current) {
    return infernix::RuntimeHostWorkStats{
        .engine_boundary_ns =
            monotonic_delta(previous.engine_boundary_ns, current.engine_boundary_ns),
        .program_submit_ns = monotonic_delta(previous.program_submit_ns, current.program_submit_ns),
        .program_post_ns   = monotonic_delta(previous.program_post_ns, current.program_post_ns),
        .engine_commit_output_ns =
            monotonic_delta(previous.engine_commit_output_ns, current.engine_commit_output_ns),
        .engine_maintenance_ns =
            monotonic_delta(previous.engine_maintenance_ns, current.engine_maintenance_ns),
        .device_wait_ns = monotonic_delta(previous.device_wait_ns, current.device_wait_ns),
        .constraint_draft_wait_ns =
            monotonic_delta(previous.constraint_draft_wait_ns, current.constraint_draft_wait_ns),
        .decode_host_ns = monotonic_delta(previous.decode_host_ns, current.decode_host_ns),
        .decode_device_wait_ns =
            monotonic_delta(previous.decode_device_wait_ns, current.decode_device_wait_ns),
        .prefill_host_ns = monotonic_delta(previous.prefill_host_ns, current.prefill_host_ns),
        .prefill_device_wait_ns =
            monotonic_delta(previous.prefill_device_wait_ns, current.prefill_device_wait_ns),
        .control_host_ns = monotonic_delta(previous.control_host_ns, current.control_host_ns),
        .control_device_wait_ns =
            monotonic_delta(previous.control_device_wait_ns, current.control_device_wait_ns),
        .prefill_units = monotonic_delta(previous.prefill_units, current.prefill_units),
        .control_units = monotonic_delta(previous.control_units, current.control_units),
        .stats_publication_ns =
            monotonic_delta(previous.stats_publication_ns, current.stats_publication_ns),
        .stats_publication_invocations = monotonic_delta(previous.stats_publication_invocations,
                                                         current.stats_publication_invocations),
        .stats_publication_wait_ns = monotonic_delta(previous.stats_publication_wait_ns, current.stats_publication_wait_ns),
        .stats_publication_copy_ns = monotonic_delta(previous.stats_publication_copy_ns, current.stats_publication_copy_ns),
        .prefill_shared_units = monotonic_delta(previous.prefill_shared_units, current.prefill_shared_units),
    };
}

std::uint64_t host_active_ns(const infernix::RuntimeHostWorkStats& timing) noexcept {
    return timing.engine_boundary_ns + timing.program_submit_ns + timing.program_post_ns +
           timing.engine_commit_output_ns + timing.engine_maintenance_ns;
}

Json microseconds_per(std::uint64_t nanoseconds, std::uint64_t count) {
    if (count == 0) { return nullptr; }
    return nanoseconds_to_microseconds(nanoseconds) / static_cast<double>(count);
}

} // namespace

std::string format_server_start_json(
    const std::string& server_instance_id, std::uint64_t timestamp, const ServeOptions& options,
    const infernix::EngineOptions& engine_options,
    const infernix::ModelSamplingDefaults& sampling_defaults, const std::string& public_model_id,
    const infernix::LoadSummary& load, const infernix::MemorySummary& memory,
    const ServerLogEnvironment& environment, std::optional<std::uint64_t> artifact_size_bytes) {
    Json record = event_base(server_instance_id, timestamp, "server_start");

    Json artifact_size = nullptr;
    if (artifact_size_bytes.has_value()) { artifact_size = *artifact_size_bytes; }
    Json default_thinking_budget = nullptr;
    if (options.default_thinking_budget) {
        default_thinking_budget = *options.default_thinking_budget;
    }

    record["server"] =
        Json{{"host", options.host},
             {"port", options.port},
             {"public_model_id", public_model_id},
             {"api_key_configured", !options.api_key.empty()},
             {"cors_enabled", options.enable_cors},
             {"max_request_bytes", options.max_request_bytes},
             {"media_cache_bytes", options.media_cache_bytes},
             {"media_live_bytes", options.media_live_bytes},
             {"media_preprocess_threads", options.media_preprocess_threads},
             {"request_log_jsonl", options.request_log_jsonl},
             {"route_trace", options.route_trace.empty() ? Json(nullptr) : Json(options.route_trace.string())},
             {"default_output_tokens", options.default_max_tokens},
             {"default_thinking",
              options.enable_thinking ? Json(*options.enable_thinking) : Json(nullptr)},
             {"default_reasoning_effort", options.reasoning_effort
                                               ? Json(std::string(infernix::reasoning_effort_name(*options.reasoning_effort)))
                                               : Json(nullptr)},
             {"default_thinking_budget", std::move(default_thinking_budget)},
             {"max_thinking_budget",
              options.max_thinking_budget ? Json(*options.max_thinking_budget) : Json(nullptr)},
             {"thinking_answer_room", options.thinking_answer_room},
             {"reasoning_loop", reasoning_loop_name(options.reasoning_loop)},
             {"tool_loop_guard", options.tool_loop_guard},
             {"default_preserve_thinking",
              options.preserve_thinking ? Json(*options.preserve_thinking) : Json(nullptr)},
             {"claude_code_prompt",
              options.claude_code_prompt == ClaudeCodePrompt::Local ? "local" : "as-sent"}};
    record["artifact"]                             = Json{{"path", options.artifact_path},
                                                          {"size_bytes", std::move(artifact_size)},
                                                          {"architecture", load.architecture},
                                                          {"name", load.model_name},
                                                          {"formats", load.weight_formats},
                                                          {"prefill_signature", load.prefill_signature},
                                                          {"fast_path_configuration", load.fast_path_configuration},
                                                          {"fast_paths", load.fast_paths},
                                                          {"temporary_switches", load.temporary_switches},
                                                          {"bytes_read", load.artifact_bytes_read},
                                                          {"host_to_device_bytes", load.host_to_device_bytes},
                                                          {"peak_staging_bytes", load.peak_staging_bytes},
                                                          {"device_object_count", load.device_object_count},
                                                          {"host_object_count", load.host_object_count},
                                                          {"lora_adapter", load.lora_adapter.empty()
                                                                               ? Json(nullptr)
                                                                               : Json(load.lora_adapter)},
                                                          {"dynamic_lora_adapter", load.dynamic_lora_adapter.empty()
                                                                                       ? Json(nullptr)
                                                                                       : Json(load.dynamic_lora_adapter)},
                                                          {"loop_adapter", load.loop_adapter.empty()
                                                                               ? Json(nullptr)
                                                                               : Json(load.loop_adapter)},
                                                          {"ablate_sidecar", load.ablate_sidecar.empty()
                                                                                 ? Json(nullptr)
                                                                                 : Json(load.ablate_sidecar)},
                                                          {"dynamic_ablation", load.dynamic_ablation},
                                                          {"load_seconds", load.load_seconds},
                                                          {"upload_seconds", load.upload_seconds}};
    const infernix::ContextCacheOptions& cache       = engine_options.context_cache;
    const infernix::ContextCostSummary& context_cost = load.context_cost;
    const std::uint64_t total_device_state_slots =
        static_cast<std::uint64_t>(engine_options.max_concurrency) +
        cache.hybrid.device_snapshot_slots.value();
    record["engine"] =
        Json{{"device", engine_options.device},
             {"max_context", engine_options.max_context},
             {"kv_capacity_mode", kv_capacity_mode_name(memory.kv_capacity_mode)},
             {"kv_capacity", memory.kv_capacity},
             {"kv_capacity_page_groups", memory.kv_capacity_page_groups},
             {"kv_capacity_max_page_groups", memory.kv_capacity_max_page_groups},
             {"max_concurrency", engine_options.max_concurrency},
             {"decision_lanes", engine_options.decision_lanes},
             {"max_pending_requests", engine_options.max_pending_requests},
             {"pending_timeout_ms", engine_options.pending_timeout_ms},
             {"prefill_chunk", engine_options.prefill_chunk},
             {"original_int8_prefill_kernel", engine_options.original_int8_prefill_kernel},
             {"prefill_split_workspace_mib", engine_options.prefill_split_workspace_mib},
             {"original_nvfp4_prefill_kernel", engine_options.original_nvfp4_prefill_kernel},
             {"fast_paths", engine_options.fast_paths},
             {"lossless", engine_options.lossless},
             {"log_stats_interval_ms", options.log_stats_interval_ms},
             {"kv_cache", kv_cache_json_name(engine_options.kv_cache)},
             {"kv_window_cache", product::kv_window_dtype_name(engine_options.kv_window_cache)},
             {"logits_dtype", product::logits_dtype_name(engine_options.logits_dtype)},
             {"vision", engine_options.enable_vision},
             {"cuda_graph", engine_options.use_cuda_graph},
             {"prefix_reuse", cache.enabled},
             {"speculative_backend",
              product::speculative_backend_name(engine_options.speculative.backend)},
             {"speculative_draft_window", engine_options.speculative.draft_tokens},
             {"speculative_draft_auto", engine_options.speculative.draft_tokens_auto},
             {"expert_tail_skip", engine_options.expert_tail_skip},
             {"spec_min_p", engine_options.speculative.draft_min_p
                                ? Json(static_cast<double>(*engine_options.speculative.draft_min_p))
                                : Json(nullptr)},
             {"draft_tree_nodes", engine_options.speculative.draft_tree_nodes},
             {"draft_tree_auto", engine_options.speculative.draft_tree_auto},
             {"draft_tree_paths", engine_options.speculative.draft_tree_paths},
             {"ngram_draft_window", engine_options.speculative.ngram_draft_tokens},
             {"ngram_batch_draft_window", engine_options.speculative.ngram_batch_draft_tokens},
             {"ngram_min_match", engine_options.speculative.ngram_min_match},
             {"ngram_tree_nodes", engine_options.speculative.ngram_tree_nodes},
             {"ngram_archive_bytes", engine_options.speculative.ngram_archive_bytes},
             {"ngram_session_bytes", engine_options.speculative.ngram_session_bytes},
             {"ngram_native_sessions", options.ngram_native_sessions},
             {"proposal_head", proposal_head_name(engine_options.speculative.proposal_head)},
             {"context_cost", Json{{"transfer_source", infernix::context_cost_preset_source_name(
                                                           context_cost.transfer_source)},
                                   {"prefill_source", infernix::context_cost_preset_source_name(
                                                          context_cost.prefill_source)},
                                   {"hardware_class", context_cost.hardware_class},
                                   {"prefill_signature", context_cost.prefill_signature},
                                   {"preset_path", context_cost.preset_path.string()}}},
             {"context_cache",
              Json{{"enabled", cache.enabled},
                   {"device_snapshot_slots", cache.hybrid.device_snapshot_slots.value()},
                   {"total_device_state_slots", total_device_state_slots},
                   {"host_capacity_bytes", cache.host_capacity_bytes.value()}}}};
    record["sampling_defaults"] =
        Json{{"thinking", preset_json(sampling_defaults.thinking)},
             {"non_thinking", preset_json(sampling_defaults.non_thinking)},
             {"server_overrides", overrides_json(options.sampling_overrides)},
             {"omitted_seed", "random"},
             {"greedy", options.greedy}};
    record["memory"] =
        Json{{"weights", arena_json(memory.weights)},
             {"draft_screen_bytes", memory.draft_screen_bytes},
             {"adapter_bytes", memory.adapter_bytes},
             {"sequence", arena_json(memory.sequence)},
             {"workspace", arena_json(memory.workspace)},
             {"vision_workspace", vision_workspace_json(memory.vision_workspace)},
             {"minimum_runtime_reservation_bytes", memory.minimum_runtime_reservation_bytes},
             {"kv_capacity_increment_bytes", memory.kv_capacity_increment_bytes},
             {"runtime_reservation_bytes", memory.runtime_reservation_bytes},
             {"available_after_weights_bytes", memory.available_after_weights_bytes},
             {"available_after_startup_bytes", memory.available_after_startup_bytes},
             {"vram_headroom_bytes", memory.vram_headroom_bytes},
             {"planned_slack_bytes", memory.planned_slack_bytes},
             {"cuda_graph_allowance_bytes", memory.cuda_graph_allowance_bytes},
             {"cuda_graph_measured_bytes", memory.cuda_graph_measured_bytes},
             {"cuda_graph_excess_absorbed", memory.cuda_graph_excess_absorbed},
             {"kv_payload_bytes", memory.kv_payload_bytes}};
    record["environment"] =
        Json{{"device", environment.device},
             {"gpu_name", environment.gpu_name},
             {"gpu_uuid", environment.gpu_uuid},
             {"total_device_memory_bytes", environment.total_device_memory_bytes},
             {"compute_capability_major", environment.compute_capability_major},
             {"compute_capability_minor", environment.compute_capability_minor},
             {"cuda_compile_version", environment.cuda_compile_version},
             {"cuda_runtime_version", environment.cuda_runtime_version},
             {"cuda_driver_version", environment.cuda_driver_version},
             {"tdr_delay_seconds", environment.tdr_delay_seconds ? Json(*environment.tdr_delay_seconds) : Json(nullptr)}};
    record["argv"] = options.startup_argv;
    record["config"] =
        options.config_path ? Json{{"path", *options.config_path}, {"arguments", options.config_arguments}}
                            : Json(nullptr);
    return dump_record(record);
}

std::string
format_request_scheduling_json(const std::string& server_instance_id,
                               std::uint64_t timestamp_unix_ms, std::uint64_t request_id,
                               const std::string& http_request_id,
                               const infernix::GenerationSchedulingObservation& observation) {
    Json record       = event_base(server_instance_id, timestamp_unix_ms, "request_scheduling");
    record["request"] = Json{{"request_id", request_id}, {"http_request_id", http_request_id}};
    record["engine_request_id"] = observation.engine_request_id;
    record["transition"]        = scheduling_transition_name(observation.transition);
    record["route"]             = recovery_route_json(observation.route);
    record["steady_ns"]         = observation.steady_ns;
    record["elapsed_ns"]        = observation.elapsed_ns;
    record["preemption_index"]  = observation.preemption_index;
    record["progress"]          = Json{
                 {"global_prefill_tokens", observation.global_prefill_tokens},
                 {"global_decode_tokens", observation.global_decode_tokens},
                 {"global_replayed_tokens", observation.global_replayed_tokens},
                 {"request_prefill_tokens", observation.request_prefill_tokens},
                 {"request_decode_tokens", observation.request_decode_tokens},
                 {"request_replayed_tokens", observation.request_replayed_tokens},
    };
    return dump_record(record);
}

std::string format_request_start_json(const std::string& server_instance_id,
                                      std::uint64_t timestamp, const RequestLogContext& context) {
    Json record                   = event_base(server_instance_id, timestamp, "request_start");
    record["request"]             = request_json(context);
    record["preparation_seconds"] = preparation_json(context);
    return dump_record(record);
}

std::string format_request_rejected_json(const std::string& server_instance_id,
                                         std::uint64_t timestamp,
                                         const RequestRejectionLogContext& context) {
    Json record       = event_base(server_instance_id, timestamp, "request_rejected");
    record["phase"]   = "prepare";
    record["request"] = rejected_request_json(context);
    record["error"]   = error_json(context.error);
    return dump_record(record);
}

namespace {

Json prefix_miss_json(const std::optional<PrefixMiss>& miss) {
    if (!miss) { return nullptr; }
    const auto window = [](const std::optional<PrefixMissWindow>& part) -> Json {
        if (!part) { return nullptr; }
        return Json{{"first", part->first}, {"token_ids", part->token_ids}, {"text", part->text}};
    };
    return Json{{"kind", prefix_miss_kind_name(miss->kind)},
                {"earlier_engine_request_id", miss->earlier_engine_request_id},
                {"earlier_context_tokens", miss->earlier_context_tokens},
                {"common_prefix_tokens", miss->common_prefix_tokens},
                {"reused_tokens", miss->reused_tokens},
                {"computed_prefill_tokens", miss->computed_prefill_tokens},
                {"lost_reuse_tokens", miss->lost_reuse_tokens},
                {"earlier", window(miss->earlier)},
                {"current", window(miss->current)}};
}

} // namespace

std::string format_request_done_json(const std::string& server_instance_id, std::uint64_t timestamp,
                                     const RequestLogContext& context,
                                     const GenerationOutcome& outcome) {
    Json record       = event_base(server_instance_id, timestamp, "request_done");
    record["request"] = request_json(context);
    record["result"] =
        Json{{"finish_reason", finish_reason_name(outcome.finish_reason)},
             {"model_finish_reason", outcome.model_finish_reason ? Json(finish_reason_name(*outcome.model_finish_reason))
                                                                 : Json(nullptr)},
             {"prompt_tokens", outcome.prompt_tokens},
             {"prompt_ids_sha256", outcome.prompt_ids_sha256},
             {"completion_tokens", outcome.completion_tokens},
             {"generated_token_ids", outcome.generated_token_ids},
             {"computed_prefill_tokens", outcome.computed_prefill_tokens},
             {"prefix_cache_hit_tokens", outcome.reused_prompt_tokens},
             {"prefix_cache_block_tokens", outcome.cached_block_tokens},
             {"prefix_reuse_path", prefix_reuse_path_name(outcome.prefix_reuse_path)},
             {"thinking_budget", outcome.thinking.configured_budget
                                     ? Json(*outcome.thinking.configured_budget)
                                     : Json(nullptr)},
             {"model_thinking_tokens", outcome.thinking.model_thinking_tokens},
             {"thinking_control_tokens", outcome.thinking.injected_tokens},
             {"thinking_control_applied", outcome.thinking.applied},
             {"reasoning_loop_detected", outcome.thinking.loop_detected},
             {"reasoning_loop_thinking_tokens", outcome.thinking.loop_thinking_tokens},
             {"reasoning_loop_coverage", outcome.thinking.loop_coverage},
             {"reasoning_loop_run_on_chars", outcome.thinking.loop_run_on_chars},
             {"tool_call_count", outcome.tool_calls.size()},
             // Whether the reply's published content holds anything but whitespace (RX-703): the committed ids above
             // still hold an excluded stop string the reply never showed. The text itself is not logged.
             {"published_content", std::any_of(outcome.text.begin(), outcome.text.end(),
                                               [](char c) { return c != ' ' && c != '\t' && c != '\n' && c != '\r' &&
                                                                   c != '\f' && c != '\v'; })},
             {"tool_call_parse", tool_call_parse_json(outcome.tool_call_parse)}};
    const std::optional<double> per_output_token = time_per_output_token(outcome);
    record["timings_seconds"] = Json{
        {"prepare", outcome.timings.prepare_seconds},
        // The preparation before the first output (a hosted-tool response's later generations prepare after it).
        {"prepare_first_output", outcome.first_output_prepare_seconds.value_or(outcome.timings.prepare_seconds)},
        {"ttft", outcome.timings.first_token_seconds},
        {"vision", outcome.timings.vision_seconds},   {"prefill", outcome.timings.prefill_seconds},
        {"decode", outcome.timings.decode_seconds},   {"total", outcome.timings.total_seconds},
        {"output_pause_max", outcome.timings.max_output_gap_seconds ? Json(*outcome.timings.max_output_gap_seconds)
                                                                    : Json(nullptr)},
        {"per_output_token", per_output_token ? Json(*per_output_token) : Json(nullptr)}};
    record["engine_timing"]       = request_engine_timing_json(outcome.engine_timing);
    record["constraint"]    = product::constraint_observation_json(outcome.constraint);
    record["first_output_timing"] = outcome.first_output_timing
                                        ? first_output_timing_json(*outcome.first_output_timing)
                                        : Json(nullptr);
    record["speculative"]         = speculative_json(outcome);
    record["generation"]          = Json{{"engine_request_id", outcome.engine_request_id},
                                         {"scheduling", scheduling_json(outcome.scheduling)},
                                         {"admission", admission_json(outcome.admission)}};
    record["prefix_miss"] = prefix_miss_json(outcome.prefix_miss);
    // --dynamic-ablation on: the request's gate (null without the option, for raw tokens, or before its probe).
    record["ablation_gate"] = outcome.ablation_gate ? ablation_gate_json<Json>(*outcome.ablation_gate) : Json(nullptr);
    // Only a request whose diagnosis gave up says so, so every other record stays as it was.
    if (outcome.prefix_miss_diagnostic_failed) {
        record["prefix_miss_diagnostic_failed"] = true;
    }
    return dump_record(record);
}

std::string format_request_error_json(const std::string& server_instance_id,
                                      std::uint64_t timestamp, const RequestLogContext& context,
                                      const std::string& message, const CompletedGenerations& completed) {
    Json record       = event_base(server_instance_id, timestamp, "request_error");
    record["request"] = request_json(context);
    record["error"]   = Json{{"message", message}};
    if (completed.generations != 0) {
        record["completed"] = Json{{"generations", completed.generations},
                                   {"prompt_tokens", completed.prompt_tokens},
                                   {"reused_prompt_tokens", completed.reused_prompt_tokens},
                                   {"completion_tokens", completed.completion_tokens},
                                   {"seconds", completed.seconds}};
    }
    return dump_record(record);
}

std::string format_throughput_json(const std::string& server_instance_id, std::uint64_t timestamp,
                                   const ThroughputReport& report) {
    Json record                          = event_base(server_instance_id, timestamp, "throughput");
    const infernix::RuntimeStats& previous = report.previous;
    const infernix::RuntimeStats& current  = report.current;
    const double prefill_rate =
        report.interval_seconds > 0.0
            ? static_cast<double>(report.computed_prefill_tokens) / report.interval_seconds
            : 0.0;
    const double decode_rate =
        report.interval_seconds > 0.0
            ? static_cast<double>(report.committed_decode_tokens) / report.interval_seconds
            : 0.0;
    Json average_batch = nullptr;
    if (report.decode_rounds != 0) {
        average_batch = static_cast<double>(report.decode_row_rounds) /
                        static_cast<double>(report.decode_rounds);
    }
    const infernix::RuntimeHostWorkStats host =
        host_work_delta(previous.host_work, current.host_work);
    const std::uint64_t active_host = host_active_ns(host);
    record["interval_seconds"]      = report.interval_seconds;
    record["final_interval"]        = report.final_interval;
    record["tokens"]                = Json{{"computed_prefill", report.computed_prefill_tokens},
                                           {"committed_decode", report.committed_decode_tokens}};
    record["throughput_tokens_per_second"] =
        Json{{"prefill", prefill_rate}, {"decode", decode_rate}};
    record["scheduler"]  = Json{{"running", current.running_requests},
                                {"prefilling", current.prefilling_requests},
                                {"decode_ready", current.decode_ready_requests},
                                {"waiting", current.waiting_requests},
                                {"paused", current.paused_requests},
                                {"replaying", current.replaying_requests},
                                {"materializing", current.materializing_requests},
                                {"terminal_pending", current.terminal_pending_requests}};
    record["scheduling"] = Json{
        {"preemptions", monotonic_delta(previous.preemptions, current.preemptions)},
        {"snapshot_restores",
         monotonic_delta(previous.snapshot_restores, current.snapshot_restores)},
        {"replay_restores", monotonic_delta(previous.replay_restores, current.replay_restores)},
        {"replayed_tokens", monotonic_delta(previous.replayed_tokens, current.replayed_tokens)}};
    record["decode_batch"] = Json{{"rounds", report.decode_rounds},
                                  {"row_rounds", report.decode_row_rounds},
                                  {"average_size", std::move(average_batch)}};
    record["host_work"]    = Json{
           {"elapsed_seconds",
            Json{{"engine_boundary", nanoseconds_to_seconds(host.engine_boundary_ns)},
                 {"program_submit", nanoseconds_to_seconds(host.program_submit_ns)},
                 {"program_post", nanoseconds_to_seconds(host.program_post_ns)},
                 {"engine_commit_output", nanoseconds_to_seconds(host.engine_commit_output_ns)},
                 {"engine_maintenance", nanoseconds_to_seconds(host.engine_maintenance_ns)},
                 {"total", nanoseconds_to_seconds(active_host)}}},
           {"device_wait_seconds", nanoseconds_to_seconds(host.device_wait_ns)},
           {"constraint_draft_wait_seconds", nanoseconds_to_seconds(host.constraint_draft_wait_ns)},
           {"work_class_seconds",
            Json{{"decode_host", nanoseconds_to_seconds(host.decode_host_ns)},
                 {"decode_device_wait", nanoseconds_to_seconds(host.decode_device_wait_ns)},
                 {"prefill_host", nanoseconds_to_seconds(host.prefill_host_ns)},
                 {"prefill_device_wait", nanoseconds_to_seconds(host.prefill_device_wait_ns)},
                 {"control_host", nanoseconds_to_seconds(host.control_host_ns)},
                 {"control_device_wait", nanoseconds_to_seconds(host.control_device_wait_ns)}}},
           {"detail_subset_seconds",
            Json{{"stats_publication", nanoseconds_to_seconds(host.stats_publication_ns)},
                 {"stats_publication_wait", nanoseconds_to_seconds(host.stats_publication_wait_ns)},
                 {"stats_publication_copy", nanoseconds_to_seconds(host.stats_publication_copy_ns)}}},
           {"detail_invocations", Json{{"stats_publication", host.stats_publication_invocations}}},
           {"units", Json{{"prefill", host.prefill_units}, {"prefill_shared", host.prefill_shared_units}, {"control", host.control_units}}},
           {"long_phases",
            Json{{"from_seconds", nanoseconds_to_seconds(infernix::RuntimeHostWorkStats::kLongPhaseNs)},
                 {"engine_boundary", long_phase_json(previous.host_work.long_boundary, current.host_work.long_boundary)},
                 {"program", long_phase_json(previous.host_work.long_program, current.host_work.long_program)},
                 {"engine_commit_output",
                  long_phase_json(previous.host_work.long_commit_output, current.host_work.long_commit_output)},
                 {"engine_maintenance",
                  long_phase_json(previous.host_work.long_maintenance, current.host_work.long_maintenance)}}},
           {"decode_host_microseconds_per_round",
            microseconds_per(host.decode_host_ns, report.decode_rounds)},
           {"decode_host_microseconds_per_row_round",
            microseconds_per(host.decode_host_ns, report.decode_row_rounds)},
           {"decode_device_wait_microseconds_per_round",
            microseconds_per(host.decode_device_wait_ns, report.decode_rounds)},
           {"detail_microseconds_per_invocation",
            Json{{"stats_publication",
                  microseconds_per(host.stats_publication_ns, host.stats_publication_invocations)}}},
    };
    record["context_cache"] = Json{
        {"selections",
         Json{{"root", monotonic_delta(previous.root_selections, current.root_selections)},
              {"prefix", monotonic_delta(previous.prefix_selections, current.prefix_selections)},
              {"reused_prompt_tokens",
               monotonic_delta(previous.reused_prompt_tokens, current.reused_prompt_tokens)}}},
        {"last_selection", Json{{"frontier_tokens", current.last_selected_frontier_tokens}}},
        {"state_operations",
         Json{{"forks", monotonic_delta(previous.state_forks, current.state_forks)},
              {"materialization_forks", monotonic_delta(previous.materialization_state_forks,
                                                        current.materialization_state_forks)},
              {"restores", monotonic_delta(previous.state_restores, current.state_restores)}}},
        {"partial_tail_cow_pages",
         monotonic_delta(previous.partial_tail_cow_pages, current.partial_tail_cow_pages)},
        {"occupancy", Json{{"device_state_slots", current.device_state_occupied_slots},
                           {"device_main_kv_pages", current.device_main_kv_occupied_pages},
                           {"device_backend_kv_pages", current.device_backend_kv_occupied_pages}}}};
    // Hybrid prefix cache (the serving default): absolute occupancy, per-interval events.
    if (current.hybrid_snapshots != 0 || current.hybrid_tree_blocks != 0 ||
        current.hybrid_blocks_inserted != 0) {
        const auto delta = [&](std::uint64_t RuntimeStats::* field) {
            return monotonic_delta(previous.*field, current.*field);
        };
        // The SSD tier's image fates by snapshot kind, over the interval.
        const auto ssd_by_kind = [&] {
            static constexpr std::array<const char*, 4> kKinds = {"tap", "endpoint", "output_boundary", "boundary"};
            Json kinds = Json::object();
            for (std::size_t k = 0; k < kKinds.size(); ++k) {
                const auto& now  = current.hybrid_ssd_by_kind[k];
                const auto& then = previous.hybrid_ssd_by_kind[k];
                kinds[kKinds[k]] = Json{{"writes", monotonic_delta(then.writes, now.writes)},
                                        {"written_bytes", monotonic_delta(then.written_bytes, now.written_bytes)},
                                        {"reads", monotonic_delta(then.reads, now.reads)},
                                        {"first_reads", monotonic_delta(then.first_reads, now.first_reads)},
                                        {"superseded_unread", monotonic_delta(then.superseded_unread, now.superseded_unread)},
                                        {"dropped_unread", monotonic_delta(then.dropped_unread, now.dropped_unread)},
                                        {"host_losses", monotonic_delta(then.host_losses, now.host_losses)}};
            }
            return kinds;
        };
        record["context_cache"]["hybrid"] =
            Json{{"device_blocks", current.hybrid_cached_blocks},
                 {"evictable_blocks", current.hybrid_evictable_blocks},
                 {"tree_blocks", current.hybrid_tree_blocks},
                 {"snapshots", current.hybrid_snapshots},
                 {"host_capacity_bytes", current.hybrid_host_capacity_bytes},
                 {"host_used_bytes", current.hybrid_host_used_bytes},
                 {"snapshot_hits", delta(&RuntimeStats::hybrid_snapshot_hits)},
                 {"reused_tokens", delta(&RuntimeStats::hybrid_reused_tokens)},
                 {"blocks_inserted", delta(&RuntimeStats::hybrid_blocks_inserted)},
                 {"blocks_reattached", delta(&RuntimeStats::hybrid_blocks_reattached)},
                 {"blocks_duplicate", delta(&RuntimeStats::hybrid_blocks_duplicate)},
                 {"taps_created", delta(&RuntimeStats::hybrid_taps_created)},
                 {"taps_skipped", delta(&RuntimeStats::hybrid_taps_skipped)},
                 {"taps_skipped_no_slot", delta(&RuntimeStats::hybrid_taps_skipped_no_slot)},
                 {"taps_retried", delta(&RuntimeStats::hybrid_taps_retried)},
                 {"endpoints_created", delta(&RuntimeStats::hybrid_endpoints_created)},
                 {"endpoints_skipped", delta(&RuntimeStats::hybrid_endpoints_skipped)},
                 {"host_image_write_refusals",
                  delta(&RuntimeStats::hybrid_host_image_write_refusals)},
                 {"host_block_write_refusals",
                  delta(&RuntimeStats::hybrid_host_block_write_refusals)},
                 {"device_slot_evictions", delta(&RuntimeStats::hybrid_device_slot_evictions)},
                 {"device_slot_refusals", delta(&RuntimeStats::hybrid_device_slot_refusals)},
                 {"free_device_snapshot_slots", current.hybrid_free_device_snapshot_slots},
                 {"host_image_writes", delta(&RuntimeStats::hybrid_host_image_writes)},
                 {"host_block_writes", delta(&RuntimeStats::hybrid_host_block_writes)},
                 {"host_image_restores", delta(&RuntimeStats::hybrid_host_image_restores)},
                 {"host_block_restores", delta(&RuntimeStats::hybrid_host_block_restores)},
                 {"prefetched_blocks", delta(&RuntimeStats::hybrid_prefetched_blocks)},
                 {"host_write_bytes", delta(&RuntimeStats::hybrid_host_write_bytes)},
                 {"host_restore_bytes", delta(&RuntimeStats::hybrid_host_restore_bytes)},
                 {"host_write_copies", delta(&RuntimeStats::hybrid_host_write_copies)},
                 {"host_restore_copies", delta(&RuntimeStats::hybrid_host_restore_copies)},
                 {"evicted_blocks", delta(&RuntimeStats::hybrid_evicted_blocks)},
                 {"host_snapshot_evictions", delta(&RuntimeStats::hybrid_host_snapshot_evictions)},
                 {"host_dead_reclaims", delta(&RuntimeStats::hybrid_host_dead_reclaims)},
                 {"unbacked_node_losses", delta(&RuntimeStats::hybrid_unbacked_node_losses)},
                 {"held_snapshots", current.hybrid_held_snapshots},
                 {"held_device_evictions", delta(&RuntimeStats::hybrid_held_device_evictions)},
                 {"held_snapshot_losses", delta(&RuntimeStats::hybrid_held_snapshot_losses)},
                 {"held_host_refusals", delta(&RuntimeStats::hybrid_held_host_refusals)},
                 {"host_move_refusals", delta(&RuntimeStats::hybrid_host_move_refusals)},
                 {"tool_call_holds", delta(&RuntimeStats::hybrid_tool_call_holds)},
                 {"ssd",
                  current.hybrid_ssd_capacity_bytes == 0
                      ? Json(nullptr)
                      : Json{{"capacity_bytes", current.hybrid_ssd_capacity_bytes},
                             {"used_bytes", current.hybrid_ssd_used_bytes},
                             {"ssd_only_snapshots", current.hybrid_ssd_only_snapshots},
                             {"write_bytes", delta(&RuntimeStats::hybrid_ssd_write_bytes)},
                             {"read_bytes", delta(&RuntimeStats::hybrid_ssd_read_bytes)},
                             {"image_writes", delta(&RuntimeStats::hybrid_ssd_image_writes)},
                             {"block_writes", delta(&RuntimeStats::hybrid_ssd_block_writes)},
                             {"host_image_demotions", delta(&RuntimeStats::hybrid_ssd_host_image_demotions)},
                             {"host_block_demotions", delta(&RuntimeStats::hybrid_ssd_host_block_demotions)},
                             {"promotions", delta(&RuntimeStats::hybrid_ssd_promotions)},
                             {"promotion_room_waits", delta(&RuntimeStats::hybrid_ssd_promotion_room_waits)},
                             {"snapshot_evictions", delta(&RuntimeStats::hybrid_ssd_snapshot_evictions)},
                             {"failures", delta(&RuntimeStats::hybrid_ssd_failures)},
                             {"budget_bytes_per_hour", current.hybrid_ssd_budget_bytes_per_hour},
                             {"budget_available_bytes", current.hybrid_ssd_budget_available_bytes},
                             {"declined_snapshots", delta(&RuntimeStats::hybrid_ssd_declined_snapshots)},
                             {"packed_images", delta(&RuntimeStats::hybrid_ssd_packed_images)},
                             {"packed_saved_bytes", delta(&RuntimeStats::hybrid_ssd_packed_saved_bytes)},
                             {"policy_seconds", static_cast<double>(delta(&RuntimeStats::hybrid_ssd_policy_nanoseconds)) * 1e-9},
                             {"by_kind", ssd_by_kind()}}},
                 {"next_turn_prefill",
                  Json{{"started", delta(&RuntimeStats::next_turn_prefills_started)},
                       {"completed", delta(&RuntimeStats::next_turn_prefills_completed)},
                       {"yielded", delta(&RuntimeStats::next_turn_prefills_yielded)},
                       {"skipped", delta(&RuntimeStats::next_turn_prefills_skipped)},
                       {"dropped", delta(&RuntimeStats::next_turn_prefills_dropped)},
                       {"computed_tokens", delta(&RuntimeStats::next_turn_prefill_tokens)}}}};
    }
    // The device (NVML): readings at the interval's end, energy and policy-limited time over it;
    // null without NVML, and each figure null where the driver does not report it.
    if (const auto& gpu = report.gpu_current; gpu.valid) {
        const GpuInterval interval = gpu_interval(report);
        const auto optional        = [](const std::optional<double>& value) {
            return value ? Json(*value) : Json(nullptr);
        };
        Json reasons = Json::array();
        for (std::uint64_t bit = 0; bit < 64; ++bit) {
            if ((gpu.clock_event_reasons & (1ULL << bit)) != 0) {
                reasons.push_back(gpu_clock_event_reason_names(1ULL << bit));
            }
        }
        record["gpu"] = Json{{"sm_clock_mhz", gpu.has_sm_clock ? Json(gpu.sm_clock_mhz) : Json(nullptr)},
                             {"memory_clock_mhz", gpu.has_memory_clock ? Json(gpu.memory_clock_mhz) : Json(nullptr)},
                             {"temperature_c", gpu.has_temperature ? Json(gpu.temperature_c) : Json(nullptr)},
                             {"power_watts", gpu.has_power ? Json(gpu.power_watts) : Json(nullptr)},
                             {"clock_event_reasons", std::move(reasons)},
                             {"energy_joules", optional(interval.energy_joules)},
                             {"average_power_watts", optional(interval.average_power_watts)},
                             {"joules_per_decode_token", optional(interval.joules_per_decode_token)},
                             {"power_violation_fraction", optional(interval.power_violation_fraction)},
                             {"thermal_violation_fraction", optional(interval.thermal_violation_fraction)}};
    } else {
        record["gpu"] = nullptr;
    }
    return dump_record(record);
}

ServerLogEnvironment query_server_log_environment(int device) {
    ServerLogEnvironment environment;
    environment.device               = device;
    environment.cuda_compile_version = cuda_version_string(CUDART_VERSION);

    int runtime_version = 0;
    if (cudaRuntimeGetVersion(&runtime_version) == cudaSuccess) {
        environment.cuda_runtime_version = cuda_version_string(runtime_version);
    }
    int driver_version = 0;
    if (cudaDriverGetVersion(&driver_version) == cudaSuccess) {
        environment.cuda_driver_version = cuda_version_string(driver_version);
    }
#ifdef _WIN32
    // How long Windows lets the GPU work on one thing before it resets it; 2 s where nothing is set.
    DWORD delay = 2, bytes = sizeof(delay);
    if (RegGetValueW(HKEY_LOCAL_MACHINE, L"SYSTEM\\CurrentControlSet\\Control\\GraphicsDrivers", L"TdrDelay", RRF_RT_REG_DWORD, nullptr, &delay,
                     &bytes) != ERROR_SUCCESS) {
        delay = 2;
    }
    environment.tdr_delay_seconds = static_cast<std::uint32_t>(delay);
#endif
    cudaDeviceProp properties{};
    if (cudaGetDeviceProperties(&properties, device) == cudaSuccess) {
        environment.gpu_name                  = properties.name;
        environment.gpu_uuid                  = cuda_uuid_string(properties.uuid);
        environment.total_device_memory_bytes = properties.totalGlobalMem;
        environment.compute_capability_major  = properties.major;
        environment.compute_capability_minor  = properties.minor;
    }
    return environment;
}

JsonlRequestLog::JsonlRequestLog(const std::string& path,
                                 const std::string& protected_artifact_path,
                                 std::shared_ptr<spdlog::logger> logger,
                                 RequestLogRotation rotation)
    : path_(path), logger_(std::move(logger)), rotation_(rotation) {
    // The metrics JSON reports this id even when no request log is written, so assign it before
    // the disabled-path return.
    server_instance_id_ = new_server_instance_id();
    if (path_.empty()) { return; }
    if (rotation_.keep > kMaximumRequestLogKeep) {
        throw std::invalid_argument("request JSONL log keeps too many rotated files");
    }
    if (!protected_artifact_path.empty()) {
        const std::filesystem::path artifact = normalized_absolute_path(protected_artifact_path);
        if (normalized_absolute_path(path_) == artifact) {
            throw std::invalid_argument("request JSONL log must not overwrite the model artifact");
        }
        for (std::uint32_t index = 1; rotation_.max_bytes != 0 && index <= rotation_.keep;
             ++index) {
            if (normalized_absolute_path(rotated_path(index)) == artifact) {
                throw std::invalid_argument(
                    "a rotated request JSONL log must not overwrite the model artifact");
            }
        }
    }
    if (!open_locked()) { throw std::runtime_error("failed to open request JSONL log for append: " + path_); }
    enabled_ = true;
    // An existing file already at the limit is rotated before this server writes to it.
    if (rotation_.max_bytes != 0 && written_bytes_ >= rotation_.max_bytes) {
        const std::string warning = rotate_locked();
        if (!warning.empty() && logger_ != nullptr) { logger_->warn("{}", warning); }
        if (failed_) {
            throw std::runtime_error("failed to reopen request JSONL log after rotation: " + path_);
        }
    }
}

void JsonlRequestLog::write_server_start(const ServeOptions& options,
                                         const infernix::EngineOptions& engine_options,
                                         const infernix::ModelSamplingDefaults& sampling_defaults,
                                         const std::string& public_model_id,
                                         const infernix::LoadSummary& load,
                                         const infernix::MemorySummary& memory) {
    if (!enabled()) { return; }
    std::error_code error;
    const std::uintmax_t size = std::filesystem::file_size(options.artifact_path, error);
    const std::optional<std::uint64_t> artifact_size =
        error ? std::nullopt : std::optional<std::uint64_t>(size);
    std::string record = format_server_start_json(
        server_instance_id_, unix_time_ms(), options, engine_options, sampling_defaults,
        public_model_id, load, memory, query_server_log_environment(options.device), artifact_size);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        server_start_record_ = record;
    }
    append(std::move(record));
}

void JsonlRequestLog::write_request_start(const RequestLogContext& context) {
    if (!enabled()) { return; }
    append(format_request_start_json(server_instance_id_, unix_time_ms(), context));
}

void JsonlRequestLog::write_request_scheduling(
    std::uint64_t request_id, const std::string& http_request_id,
    const infernix::GenerationSchedulingObservation& observation) {
    if (!enabled()) { return; }
    append(format_request_scheduling_json(server_instance_id_, unix_time_ms(), request_id,
                                          http_request_id, observation));
}

void JsonlRequestLog::write_request_rejected(const RequestRejectionLogContext& context) {
    if (!enabled()) { return; }
    append(format_request_rejected_json(server_instance_id_, unix_time_ms(), context));
}

void JsonlRequestLog::write_request_done(const RequestLogContext& context,
                                         const GenerationOutcome& outcome) {
    if (!enabled()) { return; }
    append(format_request_done_json(server_instance_id_, unix_time_ms(), context, outcome));
}

void JsonlRequestLog::write_request_error(const RequestLogContext& context,
                                          const std::string& message, const CompletedGenerations& completed) {
    if (!enabled()) { return; }
    append(format_request_error_json(server_instance_id_, unix_time_ms(), context, message, completed));
}

void JsonlRequestLog::write_throughput(const ThroughputReport& report) {
    if (!enabled()) { return; }
    append(format_throughput_json(server_instance_id_, unix_time_ms(), report));
}

bool JsonlRequestLog::open_locked() {
    output_.close();
    output_.clear();
    output_.open(path_, std::ios::out | std::ios::app);
    if (!output_) { return false; }
    std::error_code error;
    const std::uintmax_t existing = std::filesystem::file_size(path_, error);
    written_bytes_                = error ? 0 : static_cast<std::uint64_t>(existing);
    // A last line that a crash or a full disk cut short has no terminator: the next record would join it. The boundary is
    // restored; the torn line itself is kept.
    if (written_bytes_ != 0) {
        std::ifstream tail(path_, std::ios::binary);
        tail.seekg(-1, std::ios::end);
        char last = '\n';
        if (tail.get(last) && last != '\n') {
            output_ << '\n';
            output_.flush();
            written_bytes_ += kLineTerminatorBytes;
        }
    }
    return static_cast<bool>(output_);
}

void JsonlRequestLog::append(std::string record) {
    constexpr std::chrono::seconds kRetry{5};
    bool report_failure = false;
    std::uint64_t lost  = 0;
    std::string rotation_warning;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        // One failed write (a full disk) ended the log for as long as the server ran (IC-D200).
        if (failed_) {
            if (std::chrono::steady_clock::now() < retry_at_ || !open_locked()) {
                if (std::chrono::steady_clock::now() >= retry_at_) { retry_at_ = std::chrono::steady_clock::now() + kRetry; }
                ++lost_;
                return;
            }
            failed_ = false;
            lost    = std::exchange(lost_, 0);
        }
        output_ << record << '\n';
        output_.flush();
        if (!output_) {
            failed_ = true;
            lost_   = lost + 1; // still down: the records of before stay counted, and nothing is said again
            if (lost == 0) { report_failure = true; }
            lost = 0;
        } else {
            written_bytes_ += record.size() + kLineTerminatorBytes;
            if (rotation_.max_bytes != 0 && written_bytes_ >= rotation_.max_bytes) {
                rotation_warning = rotate_locked();
                report_failure   = failed_;
            }
        }
        if (failed_) { retry_at_ = std::chrono::steady_clock::now() + kRetry; }
    }
    if (lost != 0 && logger_ != nullptr) {
        logger_->warn("request log written again | {} records lost | {}", lost, product::format_pretty_text(path_));
    }
    if (!rotation_warning.empty() && logger_ != nullptr) { logger_->warn("{}", rotation_warning); }
    if (report_failure && logger_ != nullptr) {
        logger_->error("request log stopped | write failed, trying again every 5 s | {}",
                       product::format_pretty_text(path_));
    }
}

std::string JsonlRequestLog::rotated_path(std::uint32_t index) const {
    return path_ + '.' + std::to_string(index);
}

std::string JsonlRequestLog::rotate_locked() {
    output_.close();
    std::error_code error;
    if (rotation_.keep == 0) {
        std::filesystem::remove(path_, error);
    } else {
        // The step that fails (another process holding PATH open without delete sharing, on Windows) comes
        // first: PATH moves aside before any retained file is touched, so a failed rotation loses nothing (it
        // used to shift and delete the oldest, and with keep 1 the only retained file, at every attempt).
        const std::string staged = path_ + ".rotating";
        // Shift PATH.(keep-1) .. PATH.1 up by one, then retire the staged file as PATH.1. Each move replaces its
        // destination in one rename (only the oldest has one that is not already vacated) and nothing is deleted
        // beforehand, so a move that fails (a retained file another process holds open) stops the rotation with
        // every retained file still in place; the failed rotation is reported and retried.
        const auto retire_staged = [&](std::error_code& retire_error) {
            for (std::uint32_t index = rotation_.keep - 1; index >= 1; --index) {
                std::error_code shift_error;
                if (!std::filesystem::exists(rotated_path(index), shift_error)) { continue; }
                std::filesystem::rename(rotated_path(index), rotated_path(index + 1), shift_error);
                if (shift_error) {
                    retire_error = shift_error;
                    return;
                }
            }
            std::filesystem::rename(staged, rotated_path(1), retire_error);
        };
        // A staged file an earlier rotation could neither retire nor move back (both renames failed) is retired
        // first, so this rotation's rename does not replace it; while it cannot be, PATH stays where it is.
        if (std::error_code exists_error; std::filesystem::exists(staged, exists_error)) { retire_staged(error); }
        if (!error) { std::filesystem::rename(path_, staged, error); }
        if (!error) {
            retire_staged(error);
            if (error) { // keep appending to it under its own name
                std::error_code back_error;
                std::filesystem::rename(staged, path_, back_error);
            }
        }
    }
    std::string warning;
    if (error) {
        // Typically another process holds the file open without delete sharing (Windows). Keep
        // appending to it and try again once another max_bytes have been written.
        warning = "request log rotation failed | " + product::format_pretty_text(path_) + " | " +
                  error.message() + " | appending to the current file";
    }
    output_.clear();
    output_.open(path_, std::ios::out | std::ios::app);
    written_bytes_ = 0;
    if (!output_) {
        failed_ = true;
        return warning;
    }
    if (!error && !server_start_record_.empty()) {
        output_ << server_start_record_ << '\n';
        output_.flush();
        if (!output_) {
            failed_ = true;
            return warning;
        }
        written_bytes_ = server_start_record_.size() + kLineTerminatorBytes;
    }
    return warning;
}

} // namespace infernix::serve
