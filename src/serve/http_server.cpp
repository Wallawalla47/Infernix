#include "serve/http_server.h"

#include "product/logging/logging.h"
#include "product/speculative_options.h"
#include "serve/anthropic_messages.h"
#include "serve/cors_headers.h"
#include "serve/http_transport.h"
#include "serve/openai_common.h"
#include "serve/request_log.h"
#include "serve/unit_watch.h"

#include <nlohmann/json.hpp>
#include <spdlog/logger.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace infernix::serve {
namespace {

void write_exception(httplib::Response& res, const std::exception& ex) {
    write_openai_error(res, internal_server_error(ex));
}

// A file as `<name>;size=<bytes>;mtime=<file clock count>`, what can be read of it.
std::string file_identity(const std::string& file) {
    const std::filesystem::path path(file);
    std::string out = path.filename().string();
    std::error_code error;
    const auto size = std::filesystem::file_size(path, error);
    if (!error) { out += ";size=" + std::to_string(size); }
    const auto time = std::filesystem::last_write_time(path, error);
    if (!error) { out += ";mtime=" + std::to_string(time.time_since_epoch().count()); }
    return out;
}

// The same of a file, or of every file in an adapter's folder, by name. Empty for no path.
std::string files_identity(const std::filesystem::path& path) {
    std::error_code error;
    if (path.empty() || !std::filesystem::is_directory(path, error)) { return path.empty() ? std::string() : file_identity(path.string()); }
    std::vector<std::string> files;
    for (std::filesystem::directory_iterator at(path, error), end; !error && at != end; at.increment(error)) {
        std::error_code unread;
        if (at->is_regular_file(unread)) { files.push_back(file_identity(at->path().string())); }
    }
    std::ranges::sort(files);
    std::string out;
    for (const std::string& file : files) { out += (out.empty() ? "" : "|") + file; }
    return out;
}

bool is_anthropic_path(std::string_view path) {
    return canonical_api_path(path).starts_with("/v1/messages");
}

// A WebSocket upgrade: `websocket` among the Upgrade field's protocols, matched case-insensitively (RFC 9110 7.8).
bool requests_websocket(const httplib::Request& request) {
    // Every Upgrade line is one comma-separated list of protocol tokens, each `name` or `name/version`.
    for (std::size_t line = 0; line < request.get_header_value_count("Upgrade"); ++line) {
        const std::string joined = request.get_header_value("Upgrade", "", line);
        std::size_t begin = 0;
        while (begin <= joined.size()) {
            std::size_t end = joined.find(',', begin);
            if (end == std::string::npos) { end = joined.size(); }
            std::string token = joined.substr(begin, end - begin);
            begin             = end + 1U;
            const std::size_t first = token.find_first_not_of(" \t");
            if (first == std::string::npos) { continue; }
            token = token.substr(first, token.find_last_not_of(" \t") - first + 1U);
            token = token.substr(0, token.find('/'));
            std::transform(token.begin(), token.end(), token.begin(),
                           [](unsigned char c) { return static_cast<char>(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c); });
            if (token == "websocket") { return true; }
        }
    }
    return false;
}

bool is_openai_path(std::string_view path) {
    return path.starts_with("/v1/") && !is_anthropic_path(path);
}

// The content type of a web form, which curl's -d sends unless the command names another. cpp-httplib parses such a body
// into parameters, so it holds one to a small limit of its own, whatever set_payload_max_length allows.
constexpr std::string_view kFormContentType = "application/x-www-form-urlencoded";

// Whether the 413 cpp-httplib set is that limit's: a form's body, read whole within the server's own limit.
bool refused_as_form(const httplib::Request& request, std::size_t max_request_bytes) {
    std::string type = request.get_header_value("Content-Type");
    type             = type.substr(0, type.find(';'));
    type.erase(type.find_last_not_of(" \t") + 1U);
    std::transform(type.begin(), type.end(), type.begin(),
                   [](unsigned char c) { return static_cast<char>(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c); });
    return type == kFormContentType && request.body.size() > CPPHTTPLIB_FORM_URL_ENCODED_PAYLOAD_MAX_LENGTH &&
           request.get_header_value_u64("Content-Length") <= max_request_bytes;
}

// cpp-httplib answers a body it could not read (a pause past the read limit, a connection closed part-way) with a bare
// 400. It is recognised by a declared length the body never reached; a chunked body, which declares none, by the 400
// after its headers. The other 400s cpp-httplib gives before reading a body (an Accept header it cannot parse, two
// framings) are left as they are.
bool request_body_incomplete(const httplib::Request& request, const httplib::Response& response) {
    if (response.status != 400 || !response.body.empty()) { return false; }
    if (request.has_header("Accept") && request.accept_content_types.empty()) { return false; }
    const bool chunked = request.has_header("Transfer-Encoding");
    const auto declared = request.get_header_value_u64("Content-Length");
    return chunked ? declared == 0 : declared > request.body.size();
}

// The host of a `Host` header, lower-cased, without its port and an IPv6 address's brackets.
std::string host_name(std::string_view authority) {
    const bool bracketed  = authority.starts_with('[');
    std::string_view host = bracketed ? authority.substr(1, authority.find(']') - 1) : authority.substr(0, authority.find(':'));
    std::string name(host);
    for (char& c : name) { c = c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c; }
    return name;
}

// A web page whose name is changed to this machine's address (DNS rebinding) is the same site to its browser, which then
// lets it read every answer; its requests give themselves away by the name they send as Host (IC-D316). True for a
// request from a page (it carries Origin, or Sec-Fetch-Site other than "none", which is an address the user typed)
// under a host that is neither an IP address nor localhost: the launcher's rule (launcher/http_access.h). Programs and
// containers send neither header, whatever name they use; a proxy hands on what a page behind it sends.
bool page_under_foreign_host(const httplib::Request& request) {
    const std::string site = request.get_header_value("Sec-Fetch-Site");
    if (!request.has_header("Origin") && (site.empty() || site == "none")) { return false; }
    const std::string name = host_name(request.get_header_value("Host"));
    if (name.empty() || name == "localhost" || name.ends_with(".localhost") || name.find(':') != std::string::npos) {
        return false;
    }
    // An IPv4 address: four runs of digits.
    int dots = 0;
    for (const char c : name) {
        if (c == '.') {
            ++dots;
        } else if (c < '0' || c > '9') {
            return true;
        }
    }
    return dots != 3;
}

void ensure_http_request_id(const httplib::Request& request, httplib::Response& response) {
    if (is_anthropic_path(request.path) && !response.has_header("request-id")) {
        response.set_header("request-id", new_anthropic_request_id());
    } else if (is_openai_path(request.path) && !response.has_header("x-request-id")) {
        response.set_header("x-request-id", new_openai_request_id());
    }
}

const char* endpoint_name(std::string_view request_path) noexcept {
    const std::string_view path = canonical_api_path(request_path);
    if (path == "/v1/chat/completions") { return "openai_chat_completions"; }
    if (path == "/v1/responses") { return "openai_responses"; }
    if (path == "/v1/responses/input_tokens") { return "openai_responses_input_tokens"; }
    if (path == "/v1/messages") { return "anthropic_messages"; }
    if (path == "/v1/messages/count_tokens") { return "anthropic_count_tokens"; }
    if (path == "/v1/decide" || path == "/v1/systemone") { return "decide"; }
    if (path == "/v1/score") { return "score"; }
    return "http_route";
}

std::string response_request_id(const httplib::Response& response) {
    if (response.has_header("x-request-id")) { return response.get_header_value("x-request-id"); }
    if (response.has_header("request-id")) { return response.get_header_value("request-id"); }
    return {};
}

} // namespace

void write_openai_error(httplib::Response& response, const ApiError& error) {
    response.status = error.status;
    if (error.never_retry) { response.set_header("x-should-retry", "false"); }
    if (error.retry_after_seconds > 0) {
        response.set_header("Retry-After", std::to_string(error.retry_after_seconds));
    }
    response.set_content(make_error_body(error), "application/json");
}

void write_anthropic_error(httplib::Response& response, const ApiError& api_error,
                           const std::string& request_id) {
    const ApiError error = normalize_anthropic_error(api_error);
    response.status      = error.status;
    response.headers.erase("request-id");
    response.set_header("request-id", request_id);
    if (error.retry_after_seconds > 0) {
        response.set_header("Retry-After", std::to_string(error.retry_after_seconds));
    }
    response.set_content(make_anthropic_error_body(error, request_id), "application/json");
}

httplib::Server::HandlerResponse handle_unrendered_http_error(const ServeOptions& options,
                                                              const httplib::Request& request,
                                                              httplib::Response& response) {
    ensure_http_request_id(request, response);
    if (!response.body.empty()) { return httplib::Server::HandlerResponse::Unhandled; }

    ApiError error;
    if (request_body_incomplete(request, response)) {
        error.status  = 400;
        error.type    = "invalid_request_error";
        error.code    = "request_body_incomplete";
        error.message = "the request body was not received whole: its connection closed, or it paused for more than " +
                        std::to_string(kReadTimeoutSec) + " seconds";
    } else if (response.status == 413 && refused_as_form(request, options.max_request_bytes)) {
        error.status  = 415;
        error.type    = "invalid_request_error";
        error.code    = "unsupported_content_type";
        error.message = "the request body was sent as " + std::string(kFormContentType) + ", which is read up to " +
                        std::to_string(CPPHTTPLIB_FORM_URL_ENCODED_PAYLOAD_MAX_LENGTH) +
                        " bytes only; send the JSON body with the header Content-Type: application/json";
    } else if (response.status == 413) {
        error.status  = 413;
        error.type    = "invalid_request_error";
        error.code    = "request_too_large";
        error.message = "request body exceeds the configured payload limit of " +
                        std::to_string(options.max_request_bytes) + " bytes";
    } else if (response.status == 404 && is_anthropic_path(request.path)) {
        error.status  = 404;
        error.code    = "not_found";
        error.message = "requested Anthropic resource was not found";
    } else {
        return httplib::Server::HandlerResponse::Unhandled;
    }
    if (is_anthropic_path(request.path)) {
        write_anthropic_error(response, error, response.get_header_value("request-id"));
    } else {
        write_openai_error(response, error);
    }
    return httplib::Server::HandlerResponse::Handled;
}

void handle_responses_upgrade(const httplib::Request& request, httplib::Response& response) {
    if (!requests_websocket(request)) {
        response.status = 404;
        return;
    }
    ApiError error;
    error.status  = 426;
    error.type    = "invalid_request_error";
    error.code    = "websocket_not_supported";
    error.message = "the Responses WebSocket mode is not supported: send POST /v1/responses over HTTP";
    write_openai_error(response, error);
}

bool matches_bearer_credential(std::string_view authorization, std::string_view api_key) noexcept {
    if (api_key.empty()) { return false; }
    const auto is_whitespace = [](char value) { return value == ' ' || value == '\t'; };
    const auto ascii_equal   = [](char lhs, char rhs) {
        if (lhs >= 'A' && lhs <= 'Z') { lhs = static_cast<char>(lhs - 'A' + 'a'); }
        if (rhs >= 'A' && rhs <= 'Z') { rhs = static_cast<char>(rhs - 'A' + 'a'); }
        return lhs == rhs;
    };

    std::size_t position = 0;
    while (position < authorization.size() && is_whitespace(authorization[position])) {
        ++position;
    }
    constexpr std::string_view scheme = "Bearer";
    if (authorization.size() - position < scheme.size()) { return false; }
    for (std::size_t index = 0; index < scheme.size(); ++index) {
        if (!ascii_equal(authorization[position + index], scheme[index])) { return false; }
    }
    position += scheme.size();
    if (position == authorization.size() || !is_whitespace(authorization[position])) {
        return false;
    }
    while (position < authorization.size() && is_whitespace(authorization[position])) {
        ++position;
    }
    std::size_t end = authorization.size();
    while (end > position && is_whitespace(authorization[end - 1])) { --end; }
    return authorization.substr(position, end - position) == api_key;
}

std::string api_route_pattern(std::string_view endpoint) {
    return "(?:/v1)?/v1" + std::string(endpoint);
}

std::string_view canonical_api_path(std::string_view path) noexcept {
    constexpr std::string_view kVersion = "/v1";
    if (path.starts_with("/v1/v1/")) { path.remove_prefix(kVersion.size()); }
    return path;
}

httplib::TaskQueue* new_http_worker_pool(const ServeOptions& options) {
    const std::size_t queued_requests =
        static_cast<std::size_t>(options.max_concurrency) + options.decision_lanes +
        options.max_pending_requests;
    const std::size_t worker_count = queued_requests + 1;
    // cpp-httplib runs each accepted connection's keep-alive loop as one pool task, so an
    // open connection — idle or not — occupies its worker for the whole idle window. Stock
    // sizes the pool max_n == base, capping both workers and, with them, simultaneous
    // connections; the keep-alive window makes that cap worth stating openly rather than
    // leaving hardwired: base workers keep request admission permanently reachable, and
    // connections up to --max-http-clients hold a worker each, with the rest queueing
    // (max_pending_requests deep) before the accept loop starts refusing them.
    const std::size_t worker_ceiling =
        std::max(worker_count, static_cast<std::size_t>(options.max_http_clients));
    return new httplib::ThreadPool(worker_count, worker_ceiling, queued_requests);
}

HttpServer::HttpServer(ServeOptions options, std::shared_ptr<spdlog::logger> logger,
                       std::shared_ptr<product::TerminalPanel> panel)
    : options_(std::move(options)), openai_responses_store_(options_.response_store_max_records,
                                                            options_.response_store_max_bytes),
      reasoning_store_(4096, 64U << 20, options_.restore_reasoning), operational_log_(logger),
      request_jsonl_(options_.request_log_jsonl, options_.artifact_path, std::move(logger),
                     options_.request_log_rotation) {
    // Always aggregated (GET /metrics?format=json reports them); drawn only on a terminal panel.
    const bool draw_panel = options_.log_stats_panel && panel != nullptr && panel->enabled();
    console_stats_        = std::make_unique<ConsoleStatsPanel>(draw_panel ? std::move(panel) : nullptr,
                                                         false); // attach reads it from the Engine
    server_.new_task_queue = [this] { return new_http_worker_pool(options_); };
    server_.set_socket_options(configure_http_server_socket);
    // Every accepted connection sends at once (TCP_NODELAY): a stream writes one small event at a time, and with
    // Nagle's rule an event behind one the client has not yet acknowledged waits for the client's delayed ACK (up to
    // ~40 ms on Linux, 200 ms on Windows) on any real network path, a reverse proxy or the launcher's hop.
    server_.set_tcp_nodelay(true);
    server_.set_payload_max_length(options_.max_request_bytes);
    register_routes();
}

HttpServer::RequestLifecycle::RequestLifecycle(HttpServer& owner, RequestLogContext context)
    : owner_(&owner), context_(std::move(context)) {
    owner_->record_request_start(context_);
    owner_->live_requests_.begin(context_.id,
                                 {.label             = context_.label,
                                  .protocol          = context_.protocol,
                                  .client_request_id = context_.client_request_id,
                                  .session_id        = context_.session_id,
                                  .proxy_id          = context_.proxy_id},
                                 context_.prompt_tokens, context_.started);
}

HttpServer::RequestLifecycle::~RequestLifecycle() { owner_->live_requests_.end(context_.id); }

bool HttpServer::RequestLifecycle::claim(State terminal) noexcept {
    State expected = State::Pending;
    return state_.compare_exchange_strong(expected, terminal, std::memory_order_acq_rel);
}

// A request leaves live.active once its terminal record is written (a poll in between lists it in
// both live.active and requests).
void HttpServer::RequestLifecycle::done(const GenerationOutcome& outcome) {
    if (claim(State::Done)) { owner_->record_request_done(context_, outcome); }
    owner_->live_requests_.end(context_.id);
}

void HttpServer::RequestLifecycle::generated(const GenerationOutcome& outcome) {
    const std::lock_guard lock(completed_mutex_);
    ++completed_.generations;
    completed_.prompt_tokens += static_cast<std::uint64_t>(std::max(outcome.prompt_tokens, 0));
    completed_.reused_prompt_tokens += outcome.reused_prompt_tokens;
    completed_.completion_tokens += static_cast<std::uint64_t>(std::max(outcome.completion_tokens, 0));
    completed_.seconds += outcome.timings.total_seconds;
}

CompletedGenerations HttpServer::RequestLifecycle::completed() const {
    const std::lock_guard lock(completed_mutex_);
    return completed_;
}

void HttpServer::RequestLifecycle::failure(const RequestFailure& failure) {
    if (claim(State::Error)) { owner_->record_request_failure(context_, failure, completed()); }
    owner_->live_requests_.end(context_.id);
}

void HttpServer::RequestLifecycle::response_failure(const RequestFailure& failure) {
    if (response_failed_.exchange(true, std::memory_order_acq_rel)) { return; }
    owner_->record_response_failure(context_.id, failure);
}

void HttpServer::RequestLifecycle::transport_failure(const RequestFailure& failure) {
    if (claim(State::Error)) {
        owner_->record_request_failure(context_, failure, completed());
        owner_->live_requests_.end(context_.id);
        return;
    }
    // A request that failed has its failure already; one that finished gets the transfer's failure beside its record.
    if (state_.load(std::memory_order_acquire) == State::Done) { response_failure(failure); }
}

std::shared_ptr<HttpServer::RequestLifecycle> HttpServer::begin_request(RequestLogContext context) {
    return std::make_shared<RequestLifecycle>(*this, std::move(context));
}

void HttpServer::run_recorder(const char* recorder, const std::function<void()>& step) noexcept {
    try {
        step();
    } catch (...) {
        // Noted on stderr once a recorder (the log writers may be what failed).
        try {
            std::lock_guard lock(recorder_mutex_);
            if (!failed_recorders_.insert(recorder).second) { return; }
        } catch (...) {
            return;
        }
        std::fprintf(stderr, "[infernix-serve] %s failed to record a request; serving continues\n", recorder);
    }
}

void HttpServer::record_request_start(const RequestLogContext& context) {
    // Each optional recorder alone: a failing log sink must not abort a prepared request.
    run_recorder("request log", [&] { request_jsonl_.write_request_start(context); });
    run_recorder("operational log", [&] { operational_log_.request_start(context); });
}

void HttpServer::record_request_rejected(const RequestRejectionLogContext& context) {
    const RequestFailure failure = make_request_failure(RequestFailurePhase::Prepare, context.error);
    run_recorder("metrics", [&] { metrics_.rejected(failure); });
    run_recorder("request log", [&] { request_jsonl_.write_request_rejected(context); });
    run_recorder("operational log", [&] { operational_log_.request_rejected(context); });
    run_recorder("console statistics", [&] {
        if (console_stats_) { console_stats_->request_rejected(failure); }
    });
}

infernix::GenerationFirstTokenObserver HttpServer::first_token_observer() {
    // Telemetry observers run on the Engine's consumer thread, where an exception cancels the turn: contained here.
    return [this](const infernix::GenerationFirstTokenObservation& observation) {
        run_recorder("metrics", [&] { metrics_.first_token(observation); });
    };
}

infernix::GenerationProgressObserver HttpServer::progress_observer(std::uint64_t request_id) {
    return [this, request_id](const infernix::GenerationProgressObservation& observation) {
        run_recorder("live metrics", [&] { live_requests_.progress(request_id, observation); });
    };
}

infernix::GenerationSchedulingObserver HttpServer::scheduling_observer(std::uint64_t request_id,
                                                                     std::string http_request_id) {
    if (!request_jsonl_.enabled()) { return {}; }
    return [this, request_id, http_request_id = std::move(http_request_id)](
               const infernix::GenerationSchedulingObservation& observation) {
        run_recorder("request log", [&] { request_jsonl_.write_request_scheduling(request_id, http_request_id, observation); });
    };
}

void HttpServer::record_request_done(const RequestLogContext& context,
                                     const GenerationOutcome& outcome) {
    // Each recorder is guarded on its own: a failing log sink must neither replace the generated answer with an
    // error nor keep the counters beside it from the request.
    run_recorder("metrics", [&] {
        std::optional<double> wall;
        if (context.started != std::chrono::steady_clock::time_point{}) {
            wall = std::max(0.0, std::chrono::duration<double>(std::chrono::steady_clock::now() - context.started).count());
        }
        metrics_.done(outcome, wall);
    });
    run_recorder("metrics history", [&] { metrics_json_history_.done(context, outcome); });
    run_recorder("console statistics", [&] {
        if (console_stats_) { console_stats_->request_done(outcome); }
    });
    run_recorder("request log", [&] { request_jsonl_.write_request_done(context, outcome); });
    run_recorder("operational log", [&] { operational_log_.request_done(context, outcome); });
}

void HttpServer::record_request_failure(const RequestLogContext& context, const RequestFailure& failure,
                                        const CompletedGenerations& completed) {
    const bool cancelled = failure_counts_as_cancelled(failure);
    run_recorder("metrics", [&] { metrics_.failed(cancelled); });
    run_recorder("metrics history", [&] { metrics_json_history_.failure(context, cancelled); });
    run_recorder("console statistics", [&] {
        if (console_stats_) { console_stats_->request_failure(failure); }
    });
    run_recorder("request log", [&] { request_jsonl_.write_request_error(context, failure.machine_message, completed); });
    run_recorder("operational log", [&] { operational_log_.request_failure(context, failure); });
}

void HttpServer::record_response_failure(std::uint64_t request_id, const RequestFailure& failure) {
    // Optional recorders alone, so a failing sink cannot replace the response the caller is sending.
    run_recorder("metrics", [&] { metrics_.response_failed(); });
    run_recorder("operational log", [&] { operational_log_.response_failure(request_id, failure); });
}

std::string HttpServer::metrics_json_body() const {
    MetricsJsonSnapshot snapshot;
    const infernix::LoadSummary load      = service_->load_summary();
    const infernix::EngineOptions& engine = service_->engine_options();
    const Metrics::RequestCounts counts   = metrics_.counts();

    snapshot.instance_id  = request_jsonl_.server_instance_id();
    snapshot.model        = public_model_id_;
    snapshot.architecture = load.architecture;
    snapshot.weights = load.weight_formats.empty() ? std::string{} : load.weight_formats.front();
    snapshot.kv      = infernix::kv_cache_cli_name(engine.kv_cache);
    snapshot.speculative_backend = product::speculative_backend_name(engine.speculative.backend);
    snapshot.time_unix           = unix_time_seconds();
    snapshot.start_time_unix     = metrics_.start_time_seconds();
    snapshot.max_context         = engine.max_context;
    snapshot.max_concurrency     = engine.max_concurrency;
    snapshot.preparing           = service_->preparing_requests();
    snapshot.ablation            = engine.ablate_sidecar_path.empty() ? MetricsAblationMode::None
                                   : engine.dynamic_ablation          ? MetricsAblationMode::Dynamic
                                                                      : MetricsAblationMode::Always;
    snapshot.build               = options_.build_identity;
    snapshot.artifact            = artifact_identity_;
    snapshot.prefill_signature   = load.prefill_signature;
    snapshot.fast_paths          = load.fast_paths;
    snapshot.lossless            = engine.lossless;
    snapshot.lora_adapter        = load.lora_adapter;
    snapshot.dynamic_lora_adapter = load.dynamic_lora_adapter;
    snapshot.loop_adapter        = load.loop_adapter;
    snapshot.ablate_sidecar      = load.ablate_sidecar;
    snapshot.serving             = serving_settings_;
    snapshot.stats               = service_->runtime_stats();
    snapshot.device_memory       = service_->device_memory();
    snapshot.host_memory         = host_memory_snapshot();
    snapshot.counts              = {.completed = counts.completed,
                                    .cancelled = counts.cancelled,
                                    .failed    = counts.failed,
                                    .rejected  = counts.rejected};
    snapshot.active              = live_requests_.rows(LiveRequests::Clock::now());
    snapshot.requests            = metrics_json_history_.rows();
    snapshot.rates_valid         = metrics_json_history_.rates(snapshot.decode_tokens_per_second,
                                                               snapshot.prefill_tokens_per_second);
    snapshot.session_stats       = console_stats_->snapshot();
    return render_metrics_json(snapshot);
}

void HttpServer::record_throughput(const ThroughputReport& report) {
    request_jsonl_.write_throughput(report);
    operational_log_.throughput(report);
}

void HttpServer::run_stats_reporter() {
    using Clock = ThroughputSampler::Clock;
    // An exception leaving this thread would terminate the server: a failed report is noted on
    // stderr (once; the log writers may be what failed) and the next interval reports again.
    bool failure_noted       = false;
    const auto note_failure = [&failure_noted](const char* what) noexcept {
        if (failure_noted) { return; }
        failure_noted = true;
        std::fprintf(stderr, "[infernix-serve] throughput report failed: %s; reporting continues\n",
                     what);
    };

    // The device's clocks, power, energy and throttle reasons beside each interval (NVML; every
    // sample is invalid without it, or when its source cannot be built).
    const GpuSampler gpu_sample = make_gpu_sampler(options_.device, [](int device) {
        return std::make_shared<const infernix::GpuTelemetry>(device);
    });
    ThroughputSampler sampler;
    // Inside the guard as every later sample is: an Engine that failed at this instant throws from
    // runtime_stats, and an exception leaving this thread would terminate the server. Until a sample
    // is taken, an interval only takes it (reporting the cumulative counters as one interval's would
    // show a rate spike).
    const ThroughputSampler::ClockSource clock_now = [] { return Clock::now(); };
    try {
        (void)sampler.take_live([this] { return service_->runtime_stats(); }, gpu_sample, clock_now);
    } catch (const std::exception& error) {
        note_failure(error.what());
    } catch (...) {
        note_failure("unknown error");
    }
    const auto interval             = std::chrono::milliseconds(options_.log_stats_interval_ms);
    Clock::time_point next_deadline = Clock::now() + interval;

    for (;;) {
        {
            std::unique_lock lock(stats_mutex_);
            if (stats_cv_.wait_until(lock, next_deadline, [this] { return stats_stopping_; })) {
                break;
            }
        }

        try {
            infernix::RuntimeStats current;
            // The baseline moves here, before anything is written.
            const std::optional<ThroughputReport> report = sampler.take_live(
                [&] {
                    current = service_->runtime_stats();
                    return current;
                },
                gpu_sample, clock_now);
            // A console that cannot draw must not cost the interval's sample its publication.
            run_recorder("console statistics", [&] {
                if (console_stats_) { console_stats_->runtime(current); }
            });
            // The live rates follow every interval (an idle one is zero); only the log lines skip it.
            if (report && publish_throughput_rates(metrics_json_history_, *report)) {
                record_throughput(*report);
            }
        } catch (const std::exception& error) {
            note_failure(error.what());
        } catch (...) {
            note_failure("unknown error");
        }
        next_deadline += interval;
        const Clock::time_point after_write = Clock::now();
        if (next_deadline <= after_write) { next_deadline = after_write + interval; }
    }

    if (!sampler.has_baseline()) { return; } // no sample to measure the tail from
    try {
        std::optional<ThroughputReport> tail =
            sampler.peek_live([this] { return service_->runtime_stats(); }, gpu_sample, clock_now);
        if (!tail) { return; }
        // The exact partial interval remains useful to measurement consumers. Pretty throughput is
        // a fixed-cadence operational record and deliberately has no irregular shutdown tail.
        tail->final_interval = true;
        request_jsonl_.write_throughput(*tail);
    } catch (const std::exception& error) {
        note_failure(error.what());
    } catch (...) {
        note_failure("unknown error");
    }
}

void HttpServer::stop_stats_reporter() {
    if (!stats_thread_.joinable()) { return; }
    {
        std::lock_guard lock(stats_mutex_);
        stats_stopping_ = true;
    }
    stats_cv_.notify_one();
    stats_thread_.join();
}

void HttpServer::register_routes() {
    // HTTP keep-alive window after a response finishes (cpp-httplib defaults to 5 s, which
    // closes pooled connections between agent turns; clients then pay a reconnect — or race
    // the close if their pool outlives it). The library's timeout close is already graceful
    // (drain_and_close_socket: a half-close, then a bounded drain), and a live request re-arms
    // the window on both sides, so no per-response retirement is needed. A client that probes a
    // pooled socket before reuse still loses a request written between its probe and a close in
    // flight (a POST is not retried), so the server must not close first: clients that read the
    // Keep-Alive header retire at the advertised timeout, which the close follows by
    // kKeepAliveBufferSec; clients that do not (Bun's fetch: 4-5 minutes) are outlasted by the
    // default window. Idle connections hold a worker each — bounded by the pool ceiling
    // (--max-http-clients), not by the window.
    server_.set_keep_alive_timeout(options_.keep_alive_timeout_sec);
    server_.set_keep_alive_timeout_buffer(kKeepAliveBufferSec);
    // A response write waits up to kWriteTimeoutSec (60 s) for a client that stops reading (cpp-httplib's own default
    // is 5 s).
    server_.set_write_timeout(static_cast<time_t>(kWriteTimeoutSec));
    // A request body waits as long for a client that pauses (cpp-httplib's own default is 5 s, after which a large
    // request over a network that dropped for a moment was refused; IC-D295). An idle connection is closed by the
    // keep-alive window above, not by this limit.
    server_.set_read_timeout(static_cast<time_t>(kReadTimeoutSec));
    // A stop does not wait for a client that no longer reads its answer, or sends its request in drips: a connection
    // still open two seconds after the listener stopped is shut down.
    server_.set_stop_grace(std::chrono::seconds(2));
    server_.set_error_handler([this](const httplib::Request& request, httplib::Response& response) {
        const bool cut      = request_body_incomplete(request, response);
        const auto rendered = handle_unrendered_http_error(options_, request, response);
        if (cut) {
            operational_log_.http_failure(
                endpoint_name(request.path),
                make_request_failure(RequestFailurePhase::Http,
                                     ApiError{.status  = 400,
                                              .type    = "invalid_request_error",
                                              .message = "the request body was not received whole",
                                              .code    = "request_body_incomplete"}),
                response_request_id(response));
        }
        return rendered;
    });
    if (options_.enable_cors) {
        server_.set_default_headers(
            {{"Access-Control-Allow-Origin", "*"},
             {"Access-Control-Expose-Headers", "x-request-id, request-id, retry-after"},
             {"Access-Control-Allow-Headers", std::string(kCorsAllowHeaders)},
             {"Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS"}});
        // CORS preflight: browsers send OPTIONS with no credentials before the real
        // request; answer it without auth so the actual GET/POST can carry the key.
        server_.Options(R"(.*)",
                        [](const httplib::Request&, httplib::Response& res) { res.status = 204; });
    }

    server_.set_pre_routing_handler([this](const httplib::Request& req, httplib::Response& res) {
        ensure_http_request_id(req, res);
        // With a key the key is the guard; with --cors every page is admitted by choice.
        if (options_.api_key.empty() && !options_.enable_cors && page_under_foreign_host(req)) {
            ApiError error;
            error.status  = 403;
            error.type    = "invalid_request_error";
            error.code    = "foreign_host";
            error.message = "a web page reaches this server by IP address or localhost, not by another name (start it "
                            "with --api-key or --cors to allow that)";
            if (is_anthropic_path(req.path)) {
                write_anthropic_error(res, error, res.get_header_value("request-id"));
            } else {
                write_openai_error(res, error);
            }
            return httplib::Server::HandlerResponse::Handled;
        }
        if (options_.api_key.empty() || req.path == "/health" || req.method == "OPTIONS") {
            return httplib::Server::HandlerResponse::Unhandled;
        }
        // Accept both the OpenAI-style bearer token and the Anthropic-style
        // x-api-key header so OpenAI clients and Claude Code (ANTHROPIC_API_KEY
        // -> x-api-key, ANTHROPIC_AUTH_TOKEN -> Authorization: Bearer) both work.
        const bool bearer_ok =
            matches_bearer_credential(req.get_header_value("Authorization"), options_.api_key);
        const bool x_api_key_ok = req.get_header_value("x-api-key") == options_.api_key;
        if (!bearer_ok && !x_api_key_ok) {
            ApiError error;
            error.status  = 401;
            error.type    = "invalid_request_error";
            error.code    = "invalid_api_key";
            error.message = "missing or invalid API key";
            // Render the 401 in the shape the target endpoint speaks.
            if (is_anthropic_path(req.path)) {
                write_anthropic_error(res, error, res.get_header_value("request-id"));
            } else {
                write_openai_error(res, error);
            }
            return httplib::Server::HandlerResponse::Handled;
        }
        return httplib::Server::HandlerResponse::Unhandled;
    });

    server_.set_exception_handler(
        [this](const httplib::Request& req, httplib::Response& res, std::exception_ptr ep) {
            ensure_http_request_id(req, res);
            try {
                std::rethrow_exception(ep);
            } catch (const ApiException& e) {
                if (e.error().status >= 500) {
                    operational_log_.http_failure(
                        endpoint_name(req.path),
                        make_request_failure(RequestFailurePhase::Http, e.error()),
                        response_request_id(res));
                }
                if (is_anthropic_path(req.path)) {
                    write_anthropic_error(res, e.error(), res.get_header_value("request-id"));
                } else {
                    write_openai_error(res, e.error());
                }
            } catch (const std::exception& e) {
                operational_log_.http_failure(
                    endpoint_name(req.path),
                    make_internal_request_failure(RequestFailurePhase::Http, e.what()),
                    response_request_id(res));
                if (is_anthropic_path(req.path)) {
                    ApiError error;
                    error.status  = 500;
                    error.message = e.what();
                    write_anthropic_error(res, error, res.get_header_value("request-id"));
                } else {
                    write_exception(res, e);
                }
            } catch (...) {
                operational_log_.http_failure(
                    endpoint_name(req.path),
                    make_internal_request_failure(RequestFailurePhase::Http, "unknown error"),
                    response_request_id(res));
                ApiError error;
                error.status  = 500;
                error.type    = "internal_error";
                error.message = "unknown error";
                if (is_anthropic_path(req.path)) {
                    write_anthropic_error(res, error, res.get_header_value("request-id"));
                } else {
                    write_openai_error(res, error);
                }
            }
        });

    server_.Get("/health", [this](const httplib::Request&, httplib::Response& res) {
        const bool available = service_ != nullptr && service_->is_available();
        res.status           = available ? 200 : 503;
        res.set_content(nlohmann::json{{"status", available ? "ok" : "unavailable"}}.dump(),
                        "application/json");
    });
    server_.Get(api_route_pattern("/models"),
                [this](const httplib::Request& req, httplib::Response& res) {
                    handle_models(req, res);
                });
    server_.Get("/metrics", [this](const httplib::Request& req, httplib::Response& res) {
        // Separate Accept field lines are one list, in wire order (RFC 9110 5.3).
        std::string accept;
        for (std::size_t line = 0; line < req.get_header_value_count("Accept"); ++line) {
            if (!accept.empty()) { accept += ','; }
            accept += req.get_header_value("Accept", "", line);
        }
        const MetricsFormat format = select_metrics_format(req.get_param_value("format"), accept);
        res.set_header("Cache-Control", "no-store");
        if (format == MetricsFormat::Invalid) {
            res.status = 400;
            res.set_content(
                R"({"error":{"code":"invalid_format","message":"format must be json or prometheus"}})",
                "application/json; charset=utf-8");
            return;
        }
        if (format == MetricsFormat::Json) {
            res.set_content(metrics_json_body(), "application/json; charset=utf-8");
            return;
        }
        res.set_content(metrics_.render(service_->runtime_stats(), service_->is_available()),
                        "text/plain; version=0.0.4; charset=utf-8");
    });
    // The Engine's view of each request it holds: phase, lane, service turn, recovery, progress.
    server_.Get("/monitor", [this](const httplib::Request&, httplib::Response& res) {
        res.set_header("Cache-Control", "no-store");
        res.set_content(render_monitor_json(service_->request_monitor(),
                                            live_requests_.rows(LiveRequests::Clock::now()), unix_time_seconds()),
                        "application/json; charset=utf-8");
    });
    // llama.cpp's slot array, one object per lane (render_slots_json); ?fail_on_no_slot=1 answers 503 when
    // every general lane is held, as llama.cpp's server does.
    server_.Get("/slots", [this](const httplib::Request& req, httplib::Response& res) {
        const infernix::EngineOptions& engine = service_->engine_options();
        // A scoring server has no generation lanes: reporting the configured ones as idle would tell a supervisor
        // there is room while its one scorer may be busy and its queue full (RX-1178).
        if (engine.purpose == infernix::EnginePurpose::CausalScoring) {
            write_openai_error(res, ApiError{.status  = 501,
                                             .type    = "not_supported",
                                             .message = "this server only scores (--causal-scoring) and has no "
                                                        "generation slots",
                                             .code    = "slots_not_supported"});
            return;
        }
        const SlotsFacts facts{.lanes          = engine.max_concurrency,
                               .decision_lanes = engine.decision_lanes,
                               .n_ctx          = engine.max_context,
                               .speculative    = engine.speculative.backend != infernix::SpeculativeBackend::None};
        const infernix::RequestMonitor monitor = service_->request_monitor();
        res.set_header("Cache-Control", "no-store");
        if (req.get_param_value("fail_on_no_slot") == "1" && slots_all_busy(monitor, facts)) {
            write_openai_error(res, ApiError{.status  = 503,
                                             .type    = "unavailable_error",
                                             .message = "no slot available",
                                             .code    = "no_slot_available"});
            return;
        }
        res.set_content(render_slots_json(monitor, live_requests_.rows(LiveRequests::Clock::now()), facts),
                        "application/json; charset=utf-8");
    });
    server_.Get(api_route_pattern(R"(/models/(.+))"),
                [this](const httplib::Request& req, httplib::Response& res) {
                    handle_model(req, res);
                });
    server_.Post(api_route_pattern("/chat/completions"),
                 [this](const httplib::Request& req, httplib::Response& res) {
                     handle_chat_completions(req, res);
                 });
    server_.Post(api_route_pattern("/responses"),
                 [this](const httplib::Request& req, httplib::Response& res) {
                     handle_responses(req, res);
                 });
    server_.Get(api_route_pattern("/responses"), handle_responses_upgrade);
    server_.Post(api_route_pattern("/responses/input_tokens"),
                 [this](const httplib::Request& req, httplib::Response& res) {
                     handle_response_input_tokens(req, res);
                 });
    server_.Post(api_route_pattern("/responses/compact"),
                 [this](const httplib::Request& req, httplib::Response& res) {
                     handle_response_compact(req, res);
                 });
    server_.Post(api_route_pattern(R"(/responses/([^/]+)/cancel)"),
                 [this](const httplib::Request& req, httplib::Response& res) {
                     handle_response_cancel(req, res);
                 });
    server_.Get(api_route_pattern(R"(/responses/([^/]+)/input_items)"),
                [this](const httplib::Request& req, httplib::Response& res) {
                    handle_response_input_items(req, res);
                });
    server_.Get(api_route_pattern(R"(/responses/([^/]+))"),
                [this](const httplib::Request& req, httplib::Response& res) {
                    handle_response_get(req, res);
                });
    server_.Delete(api_route_pattern(R"(/responses/([^/]+))"),
                   [this](const httplib::Request& req, httplib::Response& res) {
                       handle_response_delete(req, res);
                   });
    server_.Post(api_route_pattern("/messages/count_tokens"),
                 [this](const httplib::Request& req, httplib::Response& res) {
                     handle_count_tokens(req, res);
                 });
    server_.Post(api_route_pattern("/messages"),
                 [this](const httplib::Request& req, httplib::Response& res) {
                     handle_messages(req, res);
                 });
    // /v1/systemone is TypeSafe Jev's name for the same request, so a Jev client needs only a URL.
    for (const char* endpoint : {"/decide", "/systemone"}) {
        server_.Post(api_route_pattern(endpoint),
                     [this](const httplib::Request& req, httplib::Response& res) {
                         handle_decide(req, res);
                     });
    }
    server_.Post(api_route_pattern("/score"),
                 [this](const httplib::Request& req, httplib::Response& res) { handle_score(req, res); });
}

void HttpServer::require_generation() const {
    if (service_->engine_options().purpose == infernix::EnginePurpose::CausalScoring) {
        throw ApiException(ApiError{.status  = 501,
                                    .type    = "not_supported",
                                    .message = "this server only scores (--causal-scoring) and generates nothing: "
                                               "use POST /v1/score",
                                    .code    = "generation_not_enabled"});
    }
}

void HttpServer::handle_models(const httplib::Request&, httplib::Response& res) const {
    res.set_content(make_models_list(public_model_id_, unix_time_now(), service_->engine_options().max_context,
                                     model_metadata_, chat_template_caps_),
                    "application/json");
}

void HttpServer::handle_model(const httplib::Request& req, httplib::Response& res) const {
    const std::string id = req.matches.size() > 1 ? req.matches[1].str() : std::string();
    if (id != public_model_id_) {
        ApiError error;
        error.status  = 404;
        error.type    = "invalid_request_error";
        error.code    = "model_not_found";
        error.message = "model '" + id + "' not found";
        write_openai_error(res, error);
        return;
    }
    res.set_content(make_model_object(public_model_id_, unix_time_now(), service_->engine_options().max_context,
                                      model_metadata_, chat_template_caps_),
                    "application/json");
}

bool HttpServer::bind() { return server_.bind_to_port(options_.host, options_.port); }

void HttpServer::attach(GenerationBackend& service) {
    if (service_ != nullptr) {
        throw std::logic_error("HTTP generation service is already attached");
    }
    const infernix::LoadSummary load = service.load_summary();
    // memory_summary waits for the completed worker boundary, including warmup publication. The
    // execution maxima restart here, so /metrics reports serving's, not the warm-up's.
    const infernix::MemorySummary memory  = service.memory_summary();
    service.reset_execution_maxima();
    const infernix::RuntimeStats baseline = service.runtime_stats();
    public_model_id_                    = resolve_public_model_id(options_, load.model_name);
    model_metadata_                     = service.model_metadata();
    artifact_identity_                  = file_identity(options_.artifact_path);
    serving_settings_                   = serving_settings_json(options_, std::array<ServingFile, 6>{{
        {"chat_template", files_identity(options_.chat_template_path)},
        {"ngram_volume", files_identity(options_.ngram_volume_path)},
        {"lora", files_identity(options_.lora_path)},
        {"dynamic_lora", files_identity(options_.dynamic_lora_path)},
        {"loop_adapter", files_identity(options_.loop_adapter_path)},
        {"ablate", files_identity(options_.ablate_sidecar_path)}}}); // --ablate, or --ablation-gate
    chat_template_caps_ = probe_chat_template_caps([&service](const GenerationRequest& request) {
        return service.probe_prompt_tokens(request);
    });
    decide_labels_                      = build_decide_alphabet(
        [&service](std::string_view text) { return service.tokenize_text(text); });
    service_                            = &service;
    metrics_.configure(public_model_id_, service.engine_options(), memory, baseline);
    console_stats_->set_ngram_enabled(service.engine_options().speculative.ngram_draft_tokens != 0);
    request_jsonl_.write_server_start(options_, service.engine_options(),
                                      service.sampling_defaults(), public_model_id_, load, memory);
}

bool HttpServer::listen() {
    if (service_ == nullptr) { throw std::logic_error("HTTP generation service is not attached"); }
    if (public_model_id_.empty()) {
        throw std::logic_error("HTTP public model id is not resolved");
    }
    if (console_stats_) { console_stats_->show(); }
    // A worker already started must be joined on every later failure, thread launches included: an
    // exception leaving with a joinable std::thread would terminate the process.
    try {
        if (options_.log_stats_interval_ms != 0) {
            stats_stopping_ = false;
            stats_thread_   = std::thread([this] { run_stats_reporter(); });
        }
        watch_stopping_ = false;
        watch_thread_   = std::thread([this] { run_engine_watch(); });
        const bool result = server_.listen_after_bind();
        stop_engine_watch();
        stop_stats_reporter();
        // A requested stop or an Engine failure is not a listen failure; a stop before listen() entered
        // closed the bound socket, and the listener then returns false.
        return result || stop_requested_.load() || engine_failed_.load();
    } catch (...) {
        stop_engine_watch();
        stop_stats_reporter();
        throw;
    }
}

void HttpServer::run_engine_watch() {
    // Made now: once the driver hangs, a CUDA call of this thread would hang too.
    GpuSampler gpu;
    try {
        gpu = make_gpu_sampler(options_.device, [](int device) { return std::make_shared<const infernix::GpuTelemetry>(device); });
    } catch (...) {} // without readings a lost unit is reported, and the process stays
    UnitWatch units;
    std::uint32_t looks = 0;
    for (;;) {
        {
            std::unique_lock lock(watch_mutex_);
            if (watch_cv_.wait_for(lock, kEngineWatchInterval, [this] { return watch_stopping_; })) {
                return;
            }
        }
        // The failed Engine has already answered every request with an error; nothing more can
        // be served, so the accept loop ends and the process exits for a launcher to restart.
        if (service_->has_failed()) {
            engine_failed_.store(true);
            server_.stop();
            return;
        }
        if (++looks % 4 != 0) { continue; } // a unit's age once a second
        try {
            const RuntimeStats stats = service_->runtime_stats();
            const double seconds     = stats.running_unit_seconds;
            std::optional<std::uint32_t> busy;
            if (seconds >= UnitWatch::kWarnSeconds && gpu) {
                if (const auto sample = gpu(); sample.has_utilization) { busy = sample.utilization; }
            }
            switch (units.observe(seconds, stats.running_unit_unbounded, busy, UnitWatch::Clock::now())) {
            case UnitWatch::Verdict::None: break;
            case UnitWatch::Verdict::Warn: operational_log_.unit_overdue(seconds); break;
            case UnitWatch::Verdict::Lost:
                // The Engine's thread holds what every orderly end waits for.
                operational_log_.unit_lost(seconds, kEngineFailureExitStatus);
                std::fflush(nullptr);
                std::_Exit(kEngineFailureExitStatus);
            }
        } catch (...) {} // a reading or a log line that failed: the next second looks again
    }
}

void HttpServer::stop_engine_watch() {
    if (!watch_thread_.joinable()) { return; }
    {
        std::lock_guard lock(watch_mutex_);
        watch_stopping_ = true;
    }
    watch_cv_.notify_one();
    watch_thread_.join();
}

void HttpServer::stop() {
    stop_requested_.store(true);
    server_.stop();
    if (service_ != nullptr) { service_->stop(); }
}

} // namespace infernix::serve
