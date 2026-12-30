#include "serve/metrics_json.h"

#include "core/content_hash.h"
#include "product/kv_window_options.h"
#include "product/logits_options.h"
#include "product/speculative_options.h"
#include "serve/ablation_gate_json.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <fstream>
#include <iterator>
#include <utility>
#include <chrono>

namespace infernix::serve {
namespace {

using Json = nlohmann::json;

double milliseconds(double seconds) noexcept { return seconds * 1000.0; }

template <typename T>
Json value_or_null(const std::optional<T>& value) {
    return value ? Json(*value) : Json(nullptr);
}

const char* dense_weights_name(infernix::DenseWeights weights) noexcept {
    switch (weights) {
    case infernix::DenseWeights::Dense8: return "dense8";
    case infernix::DenseWeights::Mixed8: return "mixed8";
    case infernix::DenseWeights::Exact: return "exact";
    case infernix::DenseWeights::Automatic: break;
    }
    return "auto";
}

const char* state_name(const infernix::RuntimeStats& stats) noexcept {
    // `idle` is no held work. Work held without a request prefilling or decoding (a binding or
    // materializing request, a replay, a queued or a paused-only set) is still `reading`.
    if (stats.prefilling_requests != 0 || stats.materializing_requests != 0 ||
        stats.replaying_requests != 0) {
        return "reading";
    }
    if (stats.running_requests != 0) { return "generating"; }
    if (stats.waiting_requests != 0 || stats.paused_requests != 0) { return "reading"; }
    return "idle";
}

Json ratio(std::uint64_t part, std::uint64_t whole) {
    return whole == 0 ? Json(nullptr)
                      : Json(static_cast<double>(part) / static_cast<double>(whole));
}

Json rate(std::uint64_t tokens, double seconds) {
    return seconds > 0.0 ? Json(static_cast<double>(tokens) / seconds) : Json(nullptr);
}

// One panel row as numbers: the same sums and the same ratios the console prints.
// One `memory` part: listed when it holds memory (or, with `count`, experts).
void add_part(Json& parts, const char* key, std::uint64_t bytes, std::optional<std::uint64_t> used = std::nullopt,
              std::optional<std::uint64_t> count = std::nullopt) {
    if (bytes == 0 && count.value_or(0) == 0) { return; }
    Json part{{"key", key}, {"bytes", bytes}};
    if (used) { part["used_bytes"] = std::min(*used, bytes); }
    if (count) { part["count"] = *count; }
    parts.push_back(std::move(part));
}

Json text_or_null(const std::string& text) { return text.empty() ? Json(nullptr) : Json(text); }

Json bytes_or_null(std::uint64_t bytes) { return bytes != 0 ? Json(bytes) : Json(nullptr); }

Json ablation_mode_json(MetricsAblationMode mode) {
    switch (mode) {
    case MetricsAblationMode::Always: return "always";
    case MetricsAblationMode::Dynamic: return "dynamic";
    case MetricsAblationMode::None: break;
    }
    return nullptr;
}

// `memory` (docs/serving.md): what the server holds on the device, in RAM and on the SSD, by part, with the totals the
// parts are shown against.
Json memory_json(const MetricsJsonSnapshot& s) {
    const infernix::MemoryUsage& m = s.stats.memory;
    Json device_parts              = Json::array();
    add_part(device_parts, "weights", m.device.weights);
    add_part(device_parts, "drafter", m.device.drafter);
    add_part(device_parts, "adapter", m.device.adapter);
    add_part(device_parts, "experts", m.device.experts, std::nullopt,
             m.device.experts != 0 ? std::optional<std::uint64_t>(m.device.expert_frames) : std::nullopt);
    add_part(device_parts, "kv_cache", m.device.kv, m.device.kv_used);
    add_part(device_parts, "mtp_kv", m.device.mtp_kv);
    add_part(device_parts, "state", m.device.state);
    add_part(device_parts, "prefix_cache", m.device.prefix);
    add_part(device_parts, "workspace", m.device.workspace);
    add_part(device_parts, "cuda_graphs", m.device.cuda_graphs);
    add_part(device_parts, "staging", m.device.staging);
    // Not allocated: what the plan keeps of the free device memory beyond the headroom for the server's later
    // allocations, so it shrinks as they are made (and when another program takes the memory).
    {
        const infernix::DeviceMemoryReading& d = s.device_memory;
        const std::uint64_t spare = d.total_bytes != 0 && d.free_bytes > m.vram_headroom ? d.free_bytes - m.vram_headroom : 0U;
        add_part(device_parts, "reserved", std::min(m.device.reserved, spare));
    }
    Json host_parts = Json::array();
    add_part(host_parts, "experts", m.host.experts, std::nullopt,
             m.host.expert_records != 0 ? std::optional<std::uint64_t>(m.host.expert_records) : std::nullopt);
    add_part(host_parts, "prefix_cache", m.host.prefix, m.host.prefix_used);
    add_part(host_parts, "weights", m.host.weights);
    add_part(host_parts, "ngram", m.host.ngram,
             m.host.ngram != 0 ? std::optional<std::uint64_t>(m.host.ngram_used) : std::nullopt);
    add_part(host_parts, "ngram_archive", m.host.ngram_archive);
    add_part(host_parts, "staging", m.host.staging);
    const infernix::DeviceMemoryReading& d = s.device_memory;
    const HostMemorySnapshot& h            = s.host_memory;
    std::uint64_t host_process             = h.process_resident;
#ifdef _WIN32
    // Windows leaves memory the driver page-locked (cudaHostAlloc: the prefix cache's Host tier) out of the working
    // set, and counts the process's VRAM in its private commit (the driver's backing store): what the process holds
    // in RAM is the commit less the VRAM, at least the working set (a 27B with a 72.5 GiB Host tier, 2026-11-14:
    // working set 6.35 GiB, commit 108.91 less VRAM 30.71 = 78.2 GiB, its 72.6 GiB of page-locked memory and 5.6 more).
    if (d.process_bytes && h.process_private > *d.process_bytes) {
        host_process = std::max(host_process, h.process_private - *d.process_bytes);
    }
#endif
    Json out{
        {"device",
         Json{{"total_bytes", bytes_or_null(d.total_bytes)},
              {"process_bytes", d.process_bytes ? Json(*d.process_bytes) : Json(nullptr)},
              {"free_bytes", d.total_bytes != 0 ? Json(d.free_bytes) : Json(nullptr)},
              {"headroom_bytes", m.vram_headroom},
              {"parts", std::move(device_parts)}}},
        {"host",
         Json{{"total_bytes", bytes_or_null(h.total_physical)},
              {"available_bytes", h.total_physical != 0 ? Json(h.available_physical) : Json(nullptr)},
              {"process_bytes", bytes_or_null(host_process)},
              {"parts", std::move(host_parts)}}},
        {"ssd", nullptr},
    };
    if (m.ssd.prefix != 0 || m.ssd.expert_records != 0 || m.ssd.ngram != 0) {
        Json ssd_parts = Json::array();
        add_part(ssd_parts, "prefix_cache", m.ssd.prefix, m.ssd.prefix_used);
        add_part(ssd_parts, "experts", m.ssd.experts, std::nullopt, m.ssd.expert_records);
        add_part(ssd_parts, "ngram", m.ssd.ngram);
        out["ssd"] = Json{{"parts", std::move(ssd_parts)}};
    }
    return out;
}

Json stats_row(const ConsoleStatsTotals& totals) {
    const ConsoleRequestSample& s = totals.sum;
    return Json{
        {"requests", totals.requests},
        {"ttft_s", totals.ttft_samples == 0
                       ? Json(nullptr)
                       : Json(s.ttft_seconds / static_cast<double>(totals.ttft_samples))},
        {"prompt_tokens", s.prompt_tokens},
        {"cached_tokens", s.cache_hit_tokens},
        {"cache_hit_rate", ratio(s.cache_hit_tokens, s.prompt_tokens)},
        {"prefill_tokens", s.computed_prefill_tokens},
        {"prefill_s", s.prefill_seconds},
        {"prefill_tok_s", rate(s.computed_prefill_tokens, s.prefill_seconds)},
        {"decode_tokens", s.decode_tokens},
        {"decode_s", s.decode_seconds},
        {"decode_tok_s", rate(s.decode_tokens, s.decode_seconds)},
        {"batch", s.decode_seconds > 0.0 ? Json(s.decode_round_seconds / s.decode_seconds)
                                         : Json(nullptr)},
        {"rounds", s.model_rounds},
        {"drafted", s.model_drafted_tokens},
        {"accepted", s.model_accepted_tokens},
        {"acceptance", ratio(s.model_accepted_tokens, s.model_drafted_tokens)},
        {"accepted_per_round",
         s.model_rounds == 0 ? Json(nullptr)
                             : Json(static_cast<double>(s.model_accepted_tokens) /
                                    static_cast<double>(s.model_rounds))},
        {"ngram_drafted", s.ngram_drafted_tokens},
        {"ngram_accepted", s.ngram_accepted_tokens},
        {"ngram_acceptance", ratio(s.ngram_accepted_tokens, s.ngram_drafted_tokens)},
        {"ngram_rounds", s.ngram_rounds},
        {"archive_drafted", s.archive_drafted_tokens},
        {"archive_accepted", s.archive_accepted_tokens},
        {"archive_acceptance", ratio(s.archive_accepted_tokens, s.archive_drafted_tokens)},
        {"expert_lookups", s.routed_experts},
        {"expert_hits", s.vram_expert_hits},
        {"expert_hit_rate", ratio(s.vram_expert_hits, s.routed_experts)},
    };
}

Json session_stats_json(const ConsoleStatsSnapshot& s) {
    return Json{
        {"recent_window", s.recent_window},
        {"drafter", s.speculative_backend == SpeculativeBackend::None
                        ? Json(nullptr)
                        : Json(product::speculative_backend_name(s.speculative_backend))},
        {"ngram_enabled", s.ngram_enabled},
        {"completed", s.completed},
        {"failed", s.failed},
        {"cancelled", s.cancelled},
        {"rejected", s.rejected},
        {"session", stats_row(s.session)},
        {"recent", stats_row(s.recent)},
    };
}

} // namespace

MetricsFormat metrics_format_from_accept(std::string_view accept_header) noexcept;

MetricsFormat select_metrics_format(std::string_view format_param,
                                    std::string_view accept_header) noexcept {
    if (format_param == "json") { return MetricsFormat::Json; }
    if (format_param == "prometheus") { return MetricsFormat::Prometheus; }
    if (!format_param.empty()) { return MetricsFormat::Invalid; }
    return metrics_format_from_accept(accept_header);
}

namespace {

std::string_view trim_ows(std::string_view text) noexcept {
    while (!text.empty() && (text.front() == ' ' || text.front() == '\t')) { text.remove_prefix(1); }
    while (!text.empty() && (text.back() == ' ' || text.back() == '\t')) { text.remove_suffix(1); }
    return text;
}

bool equals_ignore_case(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) { return false; }
    for (std::size_t i = 0; i < a.size(); ++i) {
        const auto lower = [](char c) { return c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c; };
        if (lower(a[i]) != lower(b[i])) { return false; }
    }
    return true;
}

// A qvalue (RFC 9110 12.4.2: 0 to 1, at most three decimals) in thousandths, or -1 when malformed.
int parse_qvalue(std::string_view text) noexcept {
    text = trim_ows(text);
    if (text.empty() || (text[0] != '0' && text[0] != '1')) { return -1; }
    int value = (text[0] - '0') * 1000;
    if (text.size() == 1) { return value; }
    if (text[1] != '.' || text.size() > 5) { return -1; }
    int scale = 100;
    for (std::size_t i = 2; i < text.size(); ++i, scale /= 10) {
        if (text[i] < '0' || text[i] > '9') { return -1; }
        value += (text[i] - '0') * scale;
    }
    return value > 1000 ? -1 : value;
}

// How one representation fares in an Accept field: the quality of the most specific range that
// covers it (0 when none does) and that range's position, `specificity` 3 for an exact type.
struct AcceptMatch {
    int quality     = 0;
    int specificity = 0;
    int position    = 0;
};

void match_media_range(std::string_view type, std::string_view subtype, std::string_view range, int quality,
                       int position, AcceptMatch& best) noexcept {
    const std::size_t slash = range.find('/');
    if (slash == std::string_view::npos) { return; }
    const std::string_view range_type    = trim_ows(range.substr(0, slash));
    const std::string_view range_subtype = trim_ows(range.substr(slash + 1));
    int specificity                      = 0;
    if (range_type == "*" && range_subtype == "*") {
        specificity = 1;
    } else if (equals_ignore_case(range_type, type) && range_subtype == "*") {
        specificity = 2;
    } else if (equals_ignore_case(range_type, type) && equals_ignore_case(range_subtype, subtype)) {
        specificity = 3;
    }
    if (specificity == 0 || specificity < best.specificity) { return; }
    // A more specific range overrides a broader one's quality, even a lower one.
    if (specificity > best.specificity || position < best.position) { best = {quality, specificity, position}; }
}

} // namespace

MetricsFormat metrics_format_from_accept(std::string_view accept_header) noexcept {
    AcceptMatch json;
    AcceptMatch text;
    int position = 0;
    while (!accept_header.empty()) {
        const std::size_t comma = accept_header.find(',');
        std::string_view item   = accept_header.substr(0, comma);
        accept_header           = comma == std::string_view::npos ? std::string_view{} : accept_header.substr(comma + 1);
        ++position;
        const std::size_t semicolon = item.find(';');
        const std::string_view range = trim_ows(item.substr(0, semicolon));
        int quality                  = 1000;
        bool malformed               = false;
        bool seen_quality            = false;
        bool json_parameters_match   = true;
        bool text_parameters_match   = true;
        std::string_view parameters  = semicolon == std::string_view::npos ? std::string_view{} : item.substr(semicolon + 1);
        while (!parameters.empty()) {
            const std::size_t next      = parameters.find(';');
            const std::string_view part = trim_ows(parameters.substr(0, next));
            parameters = next == std::string_view::npos ? std::string_view{} : parameters.substr(next + 1);
            const std::size_t equals = part.find('=');
            if (seen_quality || part.empty()) { continue; } // after q: accept-ext, not a media parameter
            const std::string_view name  = equals == std::string_view::npos ? part : trim_ows(part.substr(0, equals));
            std::string_view value       = equals == std::string_view::npos ? std::string_view{} : trim_ows(part.substr(equals + 1));
            if (value.size() >= 2 && value.front() == '"' && value.back() == '"') { value = value.substr(1, value.size() - 2); }
            if (equals_ignore_case(name, "q")) {
                quality      = parse_qvalue(value);
                malformed    = quality < 0;
                seen_quality = true;
            } else if (equals_ignore_case(name, "charset") && equals_ignore_case(value, "utf-8")) {
                // Both representations are emitted as UTF-8.
            } else if (equals_ignore_case(name, "version") && value == "0.0.4") {
                json_parameters_match = false; // only the Prometheus text exposition is version 0.0.4
            } else {
                // A media parameter the server's representations do not carry matches neither.
                json_parameters_match = false;
                text_parameters_match = false;
            }
        }
        if (malformed) { continue; }
        if (json_parameters_match) { match_media_range("application", "json", range, quality, position, json); }
        if (text_parameters_match) { match_media_range("text", "plain", range, quality, position, text); }
    }
    if (json.quality > text.quality) { return MetricsFormat::Json; }
    // Equal quality: both named exactly, the one listed first; otherwise the text default.
    if (json.quality == text.quality && json.quality > 0 && json.specificity == 3 && text.specificity == 3 &&
        json.position < text.position) {
        return MetricsFormat::Json;
    }
    return MetricsFormat::Prometheus;
}

const char* active_request_phase_name(ActiveRequestPhase phase) noexcept {
    switch (phase) {
    case ActiveRequestPhase::Queued:
        return "queued";
    case ActiveRequestPhase::Prefill:
        return "prefill";
    case ActiveRequestPhase::Decode:
        return "decode";
    }
    return "queued";
}

MetricsJsonRequest make_metrics_json_request(std::uint64_t id, const RequestLogContext& context,
                                             const GenerationOutcome& outcome,
                                             double time_unix) {
    const auto prompt_tokens = static_cast<std::uint64_t>(std::max(outcome.prompt_tokens, 0));
    MetricsJsonRequest row;
    row.id                      = id;
    row.time_unix               = time_unix;
    row.label                   = context.label;
    row.proxy_id                = context.proxy_id;
    row.protocol                = context.protocol;
    row.finish                  = finish_reason_name(outcome.finish_reason);
    row.prompt_tokens           = outcome.prompt_tokens;
    row.cached_prompt_tokens    = std::min<std::uint64_t>(
        outcome.reused_prompt_tokens, prompt_tokens);
    row.prefilled_tokens        = outcome.prefilled_tokens;
    row.ablated                 = outcome.ablated;
    row.ablation_gate           = outcome.ablation_gate;
    row.output_tokens           = outcome.completion_tokens;
    row.decode_tokens           = output_token_intervals(outcome);
    row.ttft_seconds           = outcome.timings.first_token_seconds;
    row.prefill_seconds         = outcome.timings.prefill_seconds;
    row.decode_seconds          = outcome.timings.decode_share_seconds;
    row.total_seconds           = outcome.timings.total_seconds;
    row.output_pause_max_seconds = outcome.timings.max_output_gap_seconds;
    row.per_output_token_seconds = time_per_output_token(outcome);
    row.speculative_draft_tokens    = outcome.speculative.drafted_tokens;
    row.speculative_accepted_tokens = outcome.speculative.accepted_tokens;
    row.ngram_draft_tokens          = outcome.speculative.ngram_drafted_tokens;
    row.ngram_accepted_tokens       = outcome.speculative.ngram_accepted_tokens;
    if (outcome.expert_cache) {
        row.expert_lookups = outcome.expert_cache->routed;
        row.expert_hits    = outcome.expert_cache->hits;
    }
    return row;
}

MetricsJsonRequest make_metrics_json_failure(std::uint64_t id, const RequestLogContext& context,
                                             bool cancelled, double time_unix,
                                             std::chrono::steady_clock::time_point settled) {
    MetricsJsonRequest row;
    row.id        = id;
    row.time_unix = time_unix;
    row.label     = context.label;
    row.proxy_id  = context.proxy_id;
    row.protocol  = context.protocol;
    row.finish    = cancelled ? "cancelled" : "failed";
    // From the monotonic start the server took the request at; no start, no measurement.
    if (context.started != std::chrono::steady_clock::time_point{}) {
        row.total_seconds = std::max(0.0, std::chrono::duration<double>(settled - context.started).count());
    }
    return row;
}

bool publish_throughput_rates(RequestHistory& history, const ThroughputReport& report) {
    if (report.interval_seconds > 0.0) {
        const auto tokens = static_cast<double>(report.committed_decode_tokens);
        ThroughputRates rates{.decode  = tokens / report.interval_seconds,
                              .prefill = static_cast<double>(report.computed_prefill_tokens) / report.interval_seconds};
        const std::uint64_t rounds_ns = report.current.execution.decode.total_ns - report.previous.execution.decode.total_ns;
        if (report.committed_decode_tokens != 0 && rounds_ns != 0) { rates.decode_only = tokens / (static_cast<double>(rounds_ns) * 1e-9); }
        history.set_rates(rates);
    }
    return report_has_activity(report);
}

// A file as `<name>;size=<bytes>;mtime=<file clock count>`, what can be read of it.
std::string file_identity(const std::filesystem::path& path) {
    if (path.empty()) { return {}; }
    std::string out = path.filename().string();
    std::error_code error;
    const auto size = std::filesystem::file_size(path, error);
    if (!error) { out += ";size=" + std::to_string(size); }
    const auto time = std::filesystem::last_write_time(path, error);
    if (!error) { out += ";mtime=" + std::to_string(time.time_since_epoch().count()); }
    return out;
}

namespace {

// The server accepts either a directory or the weights file. Fingerprint the same two inputs in both cases.
// If the files disappeared after load, withhold the settings so evaluation cannot resume on an unknown binding.
std::optional<std::string> adapter_identity(std::filesystem::path weights, bool loop) {
    if (weights.empty()) { return std::string{}; }
    std::error_code error;
    if (std::filesystem::is_directory(weights, error)) {
        if (loop) {
            std::filesystem::path selected;
            for (std::filesystem::directory_iterator it(weights, error), end; !error && it != end; it.increment(error)) {
                const auto& path = it->path();
                if (path.extension() != ".safetensors" || !path.filename().string().starts_with("ckpt_")) { continue; }
                if (!it->is_regular_file(error)) {
                    if (error) { return std::nullopt; }
                    continue;
                }
                if (!selected.empty()) { return std::nullopt; }
                selected = path;
            }
            weights = std::move(selected);
        } else {
            weights /= "adapter_model.safetensors";
        }
    }
    if (error || !std::filesystem::is_regular_file(weights, error)) { return std::nullopt; }
    auto config = weights;
    if (loop) { config.replace_extension(".json"); }
    else { config.replace_filename("adapter_config.json"); }
    std::ifstream stream(config, std::ios::binary);
    if (!stream) { return std::nullopt; }
    const std::string bytes{std::istreambuf_iterator<char>(stream), {}};
    if (stream.bad() || bytes.empty()) { return std::nullopt; }
    return file_identity(weights) + "|" + file_identity(config) + ";hash=" +
           std::to_string(content_hash(reinterpret_cast<const std::byte*>(bytes.data()), bytes.size()));
}

} // namespace

std::string serving_settings_json(const ServeOptions& o) {
    const SamplingOverrides& sampling = o.sampling_overrides;
    const auto lora = adapter_identity(o.lora_path, false);
    const auto dynamic = adapter_identity(o.dynamic_lora_path, false);
    const auto loop = adapter_identity(o.loop_adapter_path, true);
    if (!lora || !dynamic || !loop) { return {}; }
    Json loaded{{"chat_template", text_or_null(file_identity(o.chat_template_path))},
                {"ngram_volume", text_or_null(file_identity(o.ngram_volume_path))},
                {"lora", text_or_null(*lora)}, {"dynamic_lora", text_or_null(*dynamic)},
                {"loop_adapter", text_or_null(*loop)}, {"ablate", text_or_null(file_identity(o.ablate_sidecar_path))}};
    return Json{
        {"version", 2},
        {"enable_thinking", value_or_null(o.enable_thinking)},
        {"reasoning_effort", o.reasoning_effort ? Json(infernix::reasoning_effort_name(*o.reasoning_effort))
                                                : Json(nullptr)},
        {"preserve_thinking", value_or_null(o.preserve_thinking)},
        {"default_thinking_budget", value_or_null(o.default_thinking_budget)},
        {"max_thinking_budget", value_or_null(o.max_thinking_budget)},
        {"thinking_answer_room", o.thinking_answer_room},
        {"thinking_budget_message", o.thinking_budget_message},
        {"reasoning_loop", reasoning_loop_name(o.reasoning_loop)},
        {"end_turn_in_thinking", o.end_turn_in_thinking},
        {"tolerant_tool_calls", value_or_null(o.tolerant_tool_calls)},
        {"tool_parameter_names", o.tool_parameter_names == ToolParameterNames::Declared ? "declared" : "open"},
        {"tool_loop_guard", o.tool_loop_guard},
        {"restore_reasoning", o.restore_reasoning},
        {"claude_code_prompt", o.claude_code_prompt == ClaudeCodePrompt::Local ? "local" : "as-sent"},
        {"default_max_tokens", o.default_max_tokens},
        {"sampling", Json{{"greedy", o.greedy},
                          {"temperature", value_or_null(sampling.temperature)},
                          {"top_k", value_or_null(sampling.top_k)},
                          {"top_p", value_or_null(sampling.top_p)},
                          {"min_p", value_or_null(sampling.min_p)},
                          {"presence_penalty", value_or_null(sampling.presence_penalty)},
                          {"frequency_penalty", value_or_null(sampling.frequency_penalty)},
                          {"seed", value_or_null(sampling.seed)}}},
        {"vision_max_merged_tokens", o.enable_vision ? Json(o.vision_max_merged_tokens) : Json(nullptr)},
        {"files", std::move(loaded)},
        {"weights", dense_weights_name(o.weights)},
        {"q8_weights", o.q8_weights},
        {"a8_activations", o.a8_activations},
        {"expert_a4_activations", o.expert_a4_activations},
        {"expert_a16_activations", o.expert_a16_activations},
        {"expert_tail_skip", o.expert_tail_skip},
        {"original_int8_prefill_kernel", o.original_int8_prefill_kernel},
        {"original_nvfp4_prefill_kernel", o.original_nvfp4_prefill_kernel},
        {"kv_window", infernix::product::kv_window_dtype_name(o.kv_window_cache)},
        {"logits_dtype", infernix::product::logits_dtype_name(o.logits_dtype)},
        {"rope_yarn_factor", o.rope_yarn_factor},
        {"loop_passes", o.loop_passes},
        {"loop_default_passes", o.loop_default_passes},
        {"loop_cd_omega", o.loop_cd_omega},
        {"loop_prompt_split", o.loop_prompt_split},
    }
        .dump(-1, ' ', false, Json::error_handler_t::replace);
}

std::string render_metrics_json(const MetricsJsonSnapshot& s) {
    Json active = Json::array();
    for (const MetricsJsonActiveRequest& a : s.active) {
        active.push_back(Json{
            {"id", a.id},
            {"label", a.label.empty() ? Json(nullptr) : Json(a.label)},
            {"proxy_id", a.proxy_id.empty() ? Json(nullptr) : Json(a.proxy_id)},
            {"protocol", a.protocol},
            {"phase", active_request_phase_name(a.phase)},
            {"prompt_tokens", a.prompt_tokens},
            {"cached_tokens", a.cached_tokens},
            {"processed_tokens", a.processed_tokens},
            {"output_tokens", a.output_tokens},
            {"elapsed_ms", a.elapsed_ms},
        });
    }
    Json requests = Json::array();
    for (const MetricsJsonRequest& r : s.requests) {
        const double prefill_tps =
            r.prefill_seconds > 0.0
                ? static_cast<double>(r.prefilled_tokens) / r.prefill_seconds
                : 0.0;
        const double decode_tps =
            r.decode_seconds > 0.0 ? static_cast<double>(r.decode_tokens) / r.decode_seconds : 0.0;
        const double hit_rate =
            r.prompt_tokens > 0
                ? static_cast<double>(r.cached_prompt_tokens) /
                      static_cast<double>(r.prompt_tokens)
                : 0.0;
        requests.push_back(Json{
            {"id", r.id},
            {"time", r.time_unix},
            {"label", r.label.empty() ? Json(nullptr) : Json(r.label)},
            {"proxy_id", r.proxy_id.empty() ? Json(nullptr) : Json(r.proxy_id)},
            {"protocol", r.protocol},
            {"finish", r.finish},
            {"duration_s", r.total_seconds ? Json(*r.total_seconds) : Json(nullptr)},
            {"prompt_tokens", r.prompt_tokens},
            {"reused", r.cached_prompt_tokens},
            {"prefilled_tokens", r.prefilled_tokens},
            {"output_tokens", r.output_tokens},
            {"decode_tokens", r.decode_tokens},
            {"ttft_ms", milliseconds(r.ttft_seconds)},
            {"prompt_ms", milliseconds(r.prefill_seconds)},
            {"decode_ms", milliseconds(r.decode_seconds)},
            {"prefill_tok_s", r.prefill_seconds > 0.0 ? Json(prefill_tps) : Json(nullptr)},
            {"decode_tok_s", r.decode_seconds > 0.0 ? Json(decode_tps) : Json(nullptr)},
            {"pause_max_ms", r.output_pause_max_seconds ? Json(milliseconds(*r.output_pause_max_seconds))
                                                        : Json(nullptr)},
            {"tpot_ms", r.per_output_token_seconds ? Json(milliseconds(*r.per_output_token_seconds)) : Json(nullptr)},
            {"hit_rate", r.prompt_tokens > 0 ? Json(hit_rate) : Json(nullptr)},
            {"drafts_offered", r.speculative_draft_tokens},
            {"drafts_accepted", r.speculative_accepted_tokens},
            {"ngram_drafts", r.ngram_draft_tokens},
            {"ngram_accepted", r.ngram_accepted_tokens},
            {"expert_lookups", r.expert_lookups},
            {"expert_hits", r.expert_hits},
            {"ablated", r.ablated},
            {"ablation_gate", r.ablation_gate ? ablation_gate_json<Json>(*r.ablation_gate) : Json(nullptr)},
        });
    }

    const std::uint64_t terminal =
        s.counts.completed + s.counts.cancelled + s.counts.failed + s.counts.rejected;

    Json root{
        {"schema", kMetricsJsonSchema},
        {"time", s.time_unix},
        {"engine",
         Json{{"name", "infernix"},
              {"model", s.model},
              {"architecture", s.architecture},
              {"weights", s.weights},
              {"kv", s.kv},
              {"speculative_backend", s.speculative_backend},
              {"max_context", s.max_context},
              {"max_concurrency", s.max_concurrency},
              {"ablation", ablation_mode_json(s.ablation)},
              {"build", text_or_null(s.build)},
              {"artifact", text_or_null(s.artifact)},
              {"prefill_signature", s.prefill_signature},
              {"fast_paths", s.fast_paths},
              {"lossless", s.lossless},
              {"lora_adapter", text_or_null(s.lora_adapter)},
              {"dynamic_lora_adapter", text_or_null(s.dynamic_lora_adapter)},
              {"loop_adapter", text_or_null(s.loop_adapter)},
              {"ablate_sidecar", text_or_null(s.ablate_sidecar)},
              {"serving", s.serving.empty() ? Json(nullptr) : Json::parse(s.serving)}}},
        {"live",
         Json{{"state", state_name(s.stats)},
              {"running", s.stats.running_requests},
              {"waiting", s.stats.waiting_requests},
              {"preparing", s.preparing},
              {"prefilling", s.stats.prefilling_requests},
              {"decode_ready", s.stats.decode_ready_requests},
              {"paused", s.stats.paused_requests},
              {"replaying", s.stats.replaying_requests},
              {"materializing", s.stats.materializing_requests},
              {"progress_owner", s.stats.progress_owner_request_id == 0
                                     ? Json(nullptr)
                                     : Json(s.stats.progress_owner_request_id)},
              {"no_progress_s", s.stats.no_progress_seconds},
              {"no_progress_recoveries", s.stats.no_progress_recoveries},
              {"device_memory_recoveries", s.stats.device_memory_recoveries},
              {"workspace_overflow_recoveries", s.stats.workspace_overflow_recoveries},
              {"prompt_tokens", nullptr},
              {"tok_s", s.rates ? Json(s.rates->decode) : Json(nullptr)},
              {"tok_s_mean", s.rates ? Json(s.rates->decode) : Json(nullptr)},
              {"decode_tok_s", s.rates ? value_or_null(s.rates->decode_only) : Json(nullptr)},
              {"prefill_tok_s_mean", s.rates ? Json(s.rates->prefill) : Json(nullptr)},
              {"start_time", s.start_time_unix},
              {"instance_id", s.instance_id},
              {"active", std::move(active)}}},
        {"totals",
         Json{{"requests", terminal},
              {"completed", s.counts.completed},
              {"cancelled", s.counts.cancelled},
              {"failed", s.counts.failed},
              {"rejected", s.counts.rejected},
              {"prompt_tokens", s.stats.prompt_tokens},
              {"reused", s.stats.reused_prompt_tokens},
              {"computed_prefill_tokens", s.stats.computed_prefill_tokens},
              {"output_tokens", s.stats.generated_tokens},
              {"decode_tokens", s.stats.committed_decode_tokens},
              {"drafts_offered", s.stats.speculative_draft_tokens},
              {"drafts_accepted", s.stats.speculative_accepted_tokens},
              {"preemptions", s.stats.preemptions},
              {"replayed_tokens", s.stats.replayed_tokens},
              {"prompt_ms", nullptr},
              {"decode_ms", nullptr}}},
        {"requests", std::move(requests)},
        {"memory", memory_json(s)},
    };
    if (s.session_stats) { root["session_stats"] = session_stats_json(*s.session_stats); }
    return root.dump() + '\n';
}

const char* request_monitor_phase_name(infernix::RequestMonitorPhase phase) noexcept {
    using Phase = infernix::RequestMonitorPhase;
    switch (phase) {
    case Phase::Queued: return "queued";
    case Phase::Binding: return "binding";
    case Phase::Prefill: return "prefill";
    case Phase::Replay: return "replay";
    case Phase::Pausing: return "pausing";
    case Phase::Paused: return "paused";
    case Phase::Decode: return "decode";
    case Phase::Control: return "control";
    case Phase::Finishing: return "finishing";
    }
    return "unknown";
}

namespace {

// The server's request that fed Engine request `engine_request_id` (any of its generations), or end().
std::vector<MetricsJsonActiveRequest>::const_iterator
server_request_of(const std::vector<MetricsJsonActiveRequest>& active, std::uint64_t engine_request_id) {
    return std::find_if(active.begin(), active.end(), [&](const MetricsJsonActiveRequest& row) {
        return std::find(row.engine_request_ids.begin(), row.engine_request_ids.end(), engine_request_id) !=
               row.engine_request_ids.end();
    });
}

Json optional_text(const std::string& text) { return text.empty() ? Json(nullptr) : Json(text); }

// The request holding lane `lane` (binding into it, or resident), or end().
std::vector<infernix::RequestMonitorEntry>::const_iterator lane_holder(const infernix::RequestMonitor& monitor,
                                                                       std::uint32_t lane) {
    return std::find_if(monitor.requests.begin(), monitor.requests.end(),
                        [&](const infernix::RequestMonitorEntry& entry) {
                            return entry.lane == lane && entry.phase != infernix::RequestMonitorPhase::Queued &&
                                   entry.phase != infernix::RequestMonitorPhase::Paused;
                        });
}

} // namespace

std::string render_monitor_json(const infernix::RequestMonitor& monitor,
                                const std::vector<MetricsJsonActiveRequest>& active, double time_unix) {
    Json requests = Json::array();
    for (const infernix::RequestMonitorEntry& entry : monitor.requests) {
        const auto server = server_request_of(active, entry.engine_request_id);
        const bool known  = server != active.end();
        requests.push_back(Json{
            {"engine_id", entry.engine_request_id},
            {"id", known ? Json(server->id) : Json(nullptr)},
            {"label", known && !server->label.empty() ? Json(server->label) : Json(nullptr)},
            {"protocol", known ? Json(server->protocol) : Json(nullptr)},
            {"phase", request_monitor_phase_name(entry.phase)},
            {"lane", entry.lane ? Json(*entry.lane) : Json(nullptr)},
            {"background", entry.background},
            {"decision", entry.decision},
            {"progress_owner", entry.progress_owner},
            {"recovery_pending", entry.recovery_pending},
            {"recovery_route", entry.recovery_route == infernix::GenerationRecoveryRoute::Replay ? "replay" : "none"},
            {"prompt_tokens", entry.prompt_tokens},
            {"reused_tokens", entry.reused_prompt_tokens},
            {"computed_prompt_tokens", entry.computed_prompt_tokens},
            {"output_tokens", entry.output_tokens},
            {"preemptions", entry.preemptions},
            {"snapshot_restores", entry.snapshot_restores},
            {"replay_restores", entry.replay_restores},
            {"replayed_tokens", entry.replayed_tokens},
            {"age_s", entry.age_seconds},
            {"paused_s", entry.paused_seconds},
            {"since_progress_s", entry.since_progress_seconds ? Json(*entry.since_progress_seconds) : Json(nullptr)},
        });
    }
    const Json root{
        {"schema", kMonitorJsonSchema},
        {"time", time_unix},
        {"progress_owner", monitor.progress_owner_request_id != 0 ? Json(monitor.progress_owner_request_id)
                                                                  : Json(nullptr)},
        {"no_progress_s", monitor.no_progress_seconds},
        {"queued_not_listed", monitor.queued_not_listed},
        {"requests", std::move(requests)},
    };
    return root.dump() + '\n';
}

std::string render_slots_json(const infernix::RequestMonitor& monitor,
                              const std::vector<MetricsJsonActiveRequest>& active, const SlotsFacts& facts) {
    Json slots                  = Json::array();
    const std::uint32_t general = facts.lanes - std::min(facts.decision_lanes, facts.lanes);
    for (std::uint32_t lane = 0; lane < facts.lanes; ++lane) {
        const auto held = lane_holder(monitor, lane);
        const bool busy = held != monitor.requests.end();
        Json slot{
            {"id", lane},
            {"id_task", busy ? Json(held->engine_request_id) : Json(-1)},
            {"n_ctx", facts.n_ctx},
            {"speculative", facts.speculative},
            {"is_processing", busy},
            {"next_token", Json::array({Json{{"has_next_token", busy},
                                              {"has_new_line", false},
                                              {"n_remain", -1},
                                              {"n_decoded", busy ? held->output_tokens : std::uint64_t{0}}}})},
        };
        Json own{{"phase", busy ? request_monitor_phase_name(held->phase) : "idle"}, {"decision_lane", lane >= general}};
        if (busy) {
            const infernix::RequestMonitorEntry& entry = *held;
            const auto rate = [](double tokens, const std::optional<double>& seconds) {
                return seconds && *seconds > 0.0 && tokens > 0.0 ? Json(tokens / *seconds) : Json(nullptr);
            };
            own["decision"]               = entry.decision;
            own["background"]             = entry.background;
            own["prompt_tokens"]          = entry.prompt_tokens;
            own["cached_tokens"]          = entry.reused_prompt_tokens;
            own["computed_prompt_tokens"] = entry.computed_prompt_tokens;
            own["output_tokens"]          = entry.output_tokens;
            own["prefill_tps"] = rate(static_cast<double>(entry.computed_prompt_tokens), entry.prefill_seconds);
            own["decode_tps"]  = rate(entry.output_tokens > 1 ? static_cast<double>(entry.output_tokens - 1) : 0.0,
                                      entry.decode_seconds);
            own["age_s"]       = entry.age_seconds;
            const auto server  = server_request_of(active, entry.engine_request_id);
            own["request"]     = server == active.end()
                                     ? Json(nullptr)
                                     : Json{{"id", server->id},
                                            {"label", optional_text(server->label)},
                                            {"protocol", server->protocol},
                                            {"client_request_id", optional_text(server->client_request_id)},
                                            {"session_id", optional_text(server->session_id)}};
        }
        slot["infernix"] = std::move(own);
        slots.push_back(std::move(slot));
    }
    return slots.dump() + '\n';
}

bool slots_all_busy(const infernix::RequestMonitor& monitor, const SlotsFacts& facts) {
    const std::uint32_t general = facts.lanes - std::min(facts.decision_lanes, facts.lanes);
    for (std::uint32_t lane = 0; lane < general; ++lane) {
        if (lane_holder(monitor, lane) == monitor.requests.end()) { return false; }
    }
    return true;
}

void RequestHistory::done(const RequestLogContext& context, const GenerationOutcome& outcome) {
    std::lock_guard lock(mutex_);
    rows_.push_back(make_metrics_json_request(context.id, context, outcome, unix_time_seconds()));
    while (rows_.size() > kMetricsRequestLimit) { rows_.pop_front(); }
}

void RequestHistory::failure(const RequestLogContext& context, bool cancelled) {
    std::lock_guard lock(mutex_);
    rows_.push_back(make_metrics_json_failure(context.id, context, cancelled, unix_time_seconds(),
                                                std::chrono::steady_clock::now()));
    while (rows_.size() > kMetricsRequestLimit) { rows_.pop_front(); }
}

void RequestHistory::set_rates(const ThroughputRates& rates) {
    if (!(rates.decode >= 0.0) || !(rates.prefill >= 0.0)) { return; }
    std::lock_guard lock(mutex_);
    rates_ = rates;
}

std::vector<MetricsJsonRequest> RequestHistory::rows() const {
    std::lock_guard lock(mutex_);
    return {rows_.begin(), rows_.end()};
}

std::optional<ThroughputRates> RequestHistory::rates() const {
    std::lock_guard lock(mutex_);
    return rates_;
}

void LiveRequests::begin(std::uint64_t id, LiveRequestIdentity identity, std::uint32_t prompt_tokens,
                         Clock::time_point started) {
    Entry entry;
    entry.identity               = std::move(identity);
    entry.started                = started == Clock::time_point{} ? Clock::now() : started;
    entry.position.prompt_tokens = prompt_tokens;
    std::lock_guard lock(mutex_);
    entries_.insert_or_assign(id, std::move(entry));
}

void LiveRequests::progress(std::uint64_t id,
                            const infernix::GenerationProgressObservation& observation) {
    std::lock_guard lock(mutex_);
    const auto found = entries_.find(id);
    if (found == entries_.end()) { return; }
    found->second.admitted = true;
    found->second.position = observation;
    std::vector<std::uint64_t>& fed = found->second.engine_request_ids;
    if (observation.engine_request_id != 0 &&
        std::find(fed.begin(), fed.end(), observation.engine_request_id) == fed.end()) {
        fed.push_back(observation.engine_request_id);
    }
}

void LiveRequests::requeue(std::uint64_t id) noexcept {
    try {
        std::lock_guard lock(mutex_);
        const auto found = entries_.find(id);
        if (found == entries_.end()) { return; }
        found->second.admitted = false;
        const std::uint32_t prompt_tokens = found->second.position.prompt_tokens;
        found->second.position            = {};
        found->second.position.prompt_tokens = prompt_tokens;
    } catch (...) {}
}

void LiveRequests::end(std::uint64_t id) noexcept {
    try {
        std::lock_guard lock(mutex_);
        entries_.erase(id);
    } catch (...) {}
}

std::vector<MetricsJsonActiveRequest> LiveRequests::rows(Clock::time_point now) const {
    std::vector<MetricsJsonActiveRequest> out;
    std::lock_guard lock(mutex_);
    out.reserve(entries_.size());
    for (const auto& [id, entry] : entries_) {
        const infernix::GenerationProgressObservation& p = entry.position;
        MetricsJsonActiveRequest row;
        row.id                = id;
        row.engine_request_id  = entry.admitted ? p.engine_request_id : 0U;
        row.engine_request_ids = entry.engine_request_ids;
        row.label              = entry.identity.label;
        row.protocol           = entry.identity.protocol;
        row.client_request_id  = entry.identity.client_request_id;
        row.session_id         = entry.identity.session_id;
        row.proxy_id           = entry.identity.proxy_id;
        row.phase         = !entry.admitted              ? ActiveRequestPhase::Queued
                            : p.generated_tokens != 0 ? ActiveRequestPhase::Decode
                                                      : ActiveRequestPhase::Prefill;
        row.prompt_tokens = p.prompt_tokens;
        row.cached_tokens = entry.admitted ? std::min(p.reused_prompt_tokens, p.prompt_tokens) : 0U;
        // A generating request's prompt is done whatever its last prefill observation said.
        row.processed_tokens = row.phase == ActiveRequestPhase::Decode
                                   ? p.prompt_tokens
                                   : std::min(p.processed_prompt_tokens, p.prompt_tokens);
        row.output_tokens    = p.generated_tokens;
        row.elapsed_ms       = std::max(
            0.0, std::chrono::duration<double, std::milli>(now - entry.started).count());
        out.push_back(std::move(row));
    }
    return out;
}

} // namespace infernix::serve
