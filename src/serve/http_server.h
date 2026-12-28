#pragma once

#include "serve/console_stats.h"
#include "serve/decide.h"
#include "serve/generation_service.h"
#include "serve/metrics.h"
#include "serve/metrics_json.h"
#include "serve/openai_common.h"
#include "serve/operational_log.h"
#include "serve/openai_responses_store.h"
#include "serve/reasoning_store.h"
#include "serve/request_log.h"
#include "serve/serve_options.h"

#include <httplib.h>

#include <atomic>
#include <condition_variable>
#include <chrono>
#include <cstdint>
#include <functional>
#include <mutex>
#include <memory>
#include <set>
#include <string>
#include <string_view>
#include <thread>

namespace infernix::serve {

// infernix-serve's exit status after an Engine-wide failure stopped it, so a launcher can restart
// it; startup and other failures exit with 1.
inline constexpr int kEngineFailureExitStatus = 2;
// How often a listening server checks the Engine for such a failure.
inline constexpr std::chrono::milliseconds kEngineWatchInterval{250};

void write_openai_error(httplib::Response& response, const ApiError& error);
void write_anthropic_error(httplib::Response& response, const ApiError& error,
                           const std::string& request_id);

// cpp-httplib invokes the error handler for every application response with status >= 400. Only
// an empty 413 is its own pre-routing payload-limit rejection; application-authored errors must be
// left untouched. That rejection is also cpp-httplib's own limit on a web form's body, which a JSON body sent without its
// content type meets: a 415 that names the type to send, since the server's limit was not exceeded.
httplib::Server::HandlerResponse handle_unrendered_http_error(const ServeOptions& options,
                                                              const httplib::Request& request,
                                                              httplib::Response& response);

// GET /v1/responses. OpenAI's WebSocket mode for Responses (`response.create` over a GET upgrade) is not served: an
// upgrade is answered 426 with the OpenAI error envelope, which Codex's built-in provider takes as a switch to HTTP for
// the session instead of failing the turn (candidates IJ-02; Ollama answers it so too); any other GET answers 404.
void handle_responses_upgrade(const httplib::Request& request, httplib::Response& response);

[[nodiscard]] bool matches_bearer_credential(std::string_view authorization,
                                             std::string_view api_key) noexcept;

// Anthropic SDKs append /v1/<endpoint> to their base URL, so a client given the OpenAI-style base
// URL that already ends in /v1 requests /v1/v1/<endpoint>. Every API route also answers there:
// api_route_pattern("/messages") matches /v1/messages and /v1/v1/messages without adding a capture
// group, and canonical_api_path maps the doubled form back to the /v1/<endpoint> it names.
[[nodiscard]] std::string api_route_pattern(std::string_view endpoint);
[[nodiscard]] std::string_view canonical_api_path(std::string_view path) noexcept;

// The HTTP server's worker pool (its new_task_queue, owned by the server): a worker for every
// admitted or waiting request and one more, growing to --max-http-clients open connections.
[[nodiscard]] httplib::TaskQueue* new_http_worker_pool(const ServeOptions& options);

class HttpServer {
public:
    // `panel` is the console panel for the session statistics; it is drawn only when enabled by
    // the options and supported by the terminal, and may be null.
    HttpServer(ServeOptions options, std::shared_ptr<spdlog::logger> logger,
               std::shared_ptr<product::TerminalPanel> panel = nullptr);

    // Reserves the configured address before model loading. The service is attached only after its
    // Engine is ready, then listen() enters the blocking accept loop on the already-bound socket.
    bool bind();
    void attach(GenerationBackend& service);
    // Returns once stop() or an Engine-wide failure (engine_failed()) ends the accept loop. True after a
    // stop() even when it came before listen() entered; false only when the socket could not listen.
    bool listen();
    // Whether listen() returned because the Engine failed: it then answers nothing but errors
    // until the process restarts, so the server stops instead of keeping a dead endpoint up.
    [[nodiscard]] bool engine_failed() const noexcept { return engine_failed_.load(); }
    // Closes the listening socket and stops the attached service's Engine, whose queued and
    // running requests then fail, so listen() returns within about one unit of Engine work.
    // Does not block; callable from any thread.
    void stop();

    [[nodiscard]] const std::string& public_model_id() const noexcept { return public_model_id_; }
    [[nodiscard]] const std::string& instance_id() const noexcept { return request_jsonl_.server_instance_id(); }

private:
    // A generation request from its submission to the Engine to its terminal record; it is listed in
    // live.active (live_requests_) until done() or failure(), or its destruction.
    class RequestLifecycle {
    public:
        RequestLifecycle(HttpServer& owner, RequestLogContext context);
        ~RequestLifecycle();
        RequestLifecycle(const RequestLifecycle&)            = delete;
        RequestLifecycle& operator=(const RequestLifecycle&) = delete;

        // A generation of a response that may run several has returned; a failure after it names it (CompletedGenerations).
        void generated(const GenerationOutcome& outcome);
        void done(const GenerationOutcome& outcome);
        void failure(const RequestFailure& failure);
        // A failure after the request's record (a terminal event or the transfer that did not reach the client):
        // recorded once, so a release after an earlier response failure does not count it again.
        void response_failure(const RequestFailure& failure);
        // The connection's release reported a transfer that did not complete: the request's failure while it has no
        // record, else a response failure (DR-345: the terminal chunk's write can fail after the record).
        void transport_failure(const RequestFailure& failure);

        [[nodiscard]] std::uint64_t request_id() const noexcept { return context_.id; }

    private:
        enum class State : std::uint8_t {
            Pending,
            Done,
            Error,
        };

        [[nodiscard]] bool claim(State terminal) noexcept;

        HttpServer* owner_ = nullptr;
        RequestLogContext context_;
        [[nodiscard]] CompletedGenerations completed() const;

        std::atomic<State> state_{State::Pending};
        std::atomic<bool> response_failed_{false};
        mutable std::mutex completed_mutex_; // the connection's release may report a failure from another thread
        CompletedGenerations completed_;
    };

    [[nodiscard]] std::shared_ptr<RequestLifecycle> begin_request(RequestLogContext context);

    void register_routes();
    // A --causal-scoring server generates nothing: its generation routes (chat completions, Responses, Messages,
    // decide) refuse with 501 generation_not_enabled before anything runs, as /v1/score refuses on a generation
    // server with scoring_not_enabled.
    void require_generation() const;
    void handle_chat_completions(const httplib::Request& req, httplib::Response& res);
    void handle_messages(const httplib::Request& req, httplib::Response& res);
    void handle_count_tokens(const httplib::Request& req, httplib::Response& res);
    void handle_decide(const httplib::Request& req, httplib::Response& res);
    void handle_score(const httplib::Request& req, httplib::Response& res);
    void handle_responses(const httplib::Request& req, httplib::Response& res);
    void handle_response_input_tokens(const httplib::Request& req, httplib::Response& res);
    void handle_response_get(const httplib::Request& req, httplib::Response& res);
    void handle_response_delete(const httplib::Request& req, httplib::Response& res);
    void handle_response_input_items(const httplib::Request& req, httplib::Response& res);
    void handle_response_cancel(const httplib::Request& req, httplib::Response& res);
    void handle_response_compact(const httplib::Request& req, httplib::Response& res);
    void handle_models(const httplib::Request& req, httplib::Response& res) const;
    void handle_model(const httplib::Request& req, httplib::Response& res) const;

    // Runs one recorder of a request's record; an exception from it is noted once on stderr and goes no
    // further (a failing log sink must not fail the request or skip the recorders after it).
    void run_recorder(const char* recorder, const std::function<void()>& step) noexcept;
    void record_request_start(const RequestLogContext& context);
    [[nodiscard]] infernix::GenerationSchedulingObserver
    scheduling_observer(std::uint64_t request_id, std::string http_request_id);
    [[nodiscard]] infernix::GenerationFirstTokenObserver first_token_observer();
    // The Engine's progress observations of request `request_id`, into live.active.
    [[nodiscard]] infernix::GenerationProgressObserver progress_observer(std::uint64_t request_id);
    void record_request_rejected(const RequestRejectionLogContext& context);
    void record_request_done(const RequestLogContext& context, const GenerationOutcome& outcome);
    void record_request_failure(const RequestLogContext& context, const RequestFailure& failure,
                                const CompletedGenerations& completed);
    void record_response_failure(std::uint64_t request_id, const RequestFailure& failure);
    void record_throughput(const ThroughputReport& report);
    [[nodiscard]] std::string metrics_json_body() const;
    void run_stats_reporter();
    void stop_stats_reporter();
    void run_engine_watch();
    void stop_engine_watch();

    GenerationBackend* service_ = nullptr;
    ServeOptions options_;
    std::string public_model_id_;
    infernix::ModelMetadata model_metadata_;
    // The artifact's entry file as the server loaded it (its name, size and modification time): /metrics' engine.artifact.
    std::string artifact_identity_;
    // /metrics' engine.serving (serving_settings_json), built when the service attaches.
    std::string serving_settings_;
    // Probed once through the attached service's prompt path (/v1/models chat_template_caps).
    ChatTemplateCaps chat_template_caps_;
    // /v1/decide answer labels, computed from the loaded tokenizer when the service attaches.
    std::vector<DecideLabel> decide_labels_;
    OpenAIResponsesStore openai_responses_store_;
    // The reasoning of the last 4,096 Chat Completions responses that had some, at most 64 MiB of it: with
    // --restore-reasoning to give it back, without it only which answers had reasoning, to count them.
    ReasoningStore reasoning_store_;
    OperationalLog operational_log_;
    JsonlRequestLog request_jsonl_;
    Metrics metrics_;
    RequestHistory metrics_json_history_;
    // The generation requests in flight (GET /metrics?format=json live.active).
    LiveRequests live_requests_;
    std::unique_ptr<ConsoleStatsPanel> console_stats_;
    httplib::Server server_;
    std::atomic<std::uint64_t> request_seq_{0};
    std::mutex recorder_mutex_;
    std::set<std::string> failed_recorders_;
    std::mutex stats_mutex_;
    std::condition_variable stats_cv_;
    std::thread stats_thread_;
    bool stats_stopping_ = false;
    std::mutex watch_mutex_;
    std::condition_variable watch_cv_;
    std::thread watch_thread_;
    bool watch_stopping_ = false;
    std::atomic<bool> engine_failed_{false};
    std::atomic<bool> stop_requested_{false};
};

} // namespace infernix::serve
