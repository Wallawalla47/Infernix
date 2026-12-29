#include "serve/http_server.h"

#include <nlohmann/json.hpp>
#include <spdlog/logger.h>
#include <spdlog/sinks/base_sink.h>
#include <spdlog/sinks/null_sink.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

// The server's reporting over loopback HTTP with a fake backend: a log sink that throws on the completion record
// must not replace the answer (RX-339), a failure's duration (RX-337), the live state while a request materializes
// (RX-336) and the live rates once the server goes idle, with the stats reporter running (RX-331, RX-340's
// startup and shutdown).
namespace {

using Json = nlohmann::json;
using namespace infernix::serve;

constexpr const char* kModel = "reporting-test-model";
constexpr std::chrono::seconds kTimeout{30};

int check(bool condition, const std::string& message) {
    if (condition) { return 0; }
    std::cerr << "FAIL: " << message << '\n';
    return 1;
}

class ReportingBackend final : public GenerationBackend {
public:
    // `ngram_draft_tokens`: the copy window the Engine resolved.
    explicit ReportingBackend(std::uint32_t ngram_draft_tokens = 0) {
        engine_options_.context_cache.hybrid.device_snapshot_slots = 1;
        engine_options_.speculative.ngram_draft_tokens              = ngram_draft_tokens;
    }

    void set_stats(const infernix::RuntimeStats& stats) {
        std::lock_guard lock(mutex_);
        stats_ = stats;
    }
    // While set, every read of the counters finds more decoded and prefilled tokens than the last.
    void set_growing(bool growing) { growing_.store(growing); }
    // The next run waits `delay` and then throws.
    void fail_next_run(std::chrono::milliseconds delay) {
        std::lock_guard lock(mutex_);
        fail_delay_ = delay;
        fail_next_  = true;
    }

    const infernix::EngineOptions& engine_options() const override { return engine_options_; }
    infernix::LoadSummary load_summary() const override {
        infernix::LoadSummary summary;
        summary.model_name = kModel;
        return summary;
    }
    infernix::ModelMetadata model_metadata() const override { return {}; }
    infernix::MemorySummary memory_summary() const override { return {}; }
    infernix::RuntimeStats runtime_stats() const override {
        std::lock_guard lock(mutex_);
        if (growing_.load()) {
            stats_.committed_decode_tokens += 10;
            stats_.computed_prefill_tokens += 20;
            stats_.decode_rounds += 1;
        }
        return stats_;
    }
    void reset_execution_maxima() noexcept override {}
    bool is_available() const override { return true; }
    bool has_failed() const override { return false; }
    infernix::ModelSamplingDefaults sampling_defaults() const override { return {}; }
    std::vector<infernix::TokenId> tokenize_text(std::string_view) const override { return {}; }

    PreparedRequest prepare(const GenerationRequest&, GenerationConsumerMode, infernix::GenerationObservationOptions,
                            std::function<bool()>) const override {
        PreparedRequest prepared;
        prepared.prompt_tokens = 16;
        prepared.started       = std::chrono::steady_clock::now();
        return prepared;
    }
    PreparedRequest prepare_continuation(const GenerationRequest&, GenerationConsumerMode,
                                         infernix::GenerationObservationOptions, std::function<bool()>) const override {
        throw std::logic_error("a single-generation answer continued");
    }
    int count_prompt_tokens(const GenerationRequest&, std::function<bool()>) const override { return 16; }

    GenerationOutcome run(PreparedRequest& prepared, const StreamSink* sink, std::function<bool()>) override {
        bool fail = false;
        std::chrono::milliseconds delay{};
        {
            std::lock_guard lock(mutex_);
            fail  = fail_next_;
            delay = fail_delay_;
            fail_next_ = false;
        }
        if (fail) {
            std::this_thread::sleep_for(delay);
            throw std::runtime_error("the model failed");
        }
        if (sink != nullptr && sink->on_start) {
            sink->on_start(infernix::GenerationStart{
                .prompt = infernix::PromptSummary{.prompt_tokens = static_cast<std::uint32_t>(prepared.prompt_tokens)}});
        }
        if (sink != nullptr && sink->on_content) { sink->on_content("ok"); }
        GenerationOutcome outcome;
        outcome.text              = "ok";
        outcome.prompt_tokens     = prepared.prompt_tokens;
        outcome.completion_tokens = 4;
        outcome.finish_reason     = infernix::FinishReason::StopToken;
        return outcome;
    }
    bool admit(PreparedRequest&, std::function<bool()>, std::chrono::steady_clock::time_point) const override {
        return true;
    }
    void stop() noexcept override {}

private:
    infernix::EngineOptions engine_options_;
    mutable std::mutex mutex_;
    mutable infernix::RuntimeStats stats_;
    std::atomic<bool> growing_{false};
    bool fail_next_ = false;
    std::chrono::milliseconds fail_delay_{};
};

// A sink that throws on the completion record, with an error handler that lets it out of the logger.
class ThrowingDoneSink final : public spdlog::sinks::base_sink<std::mutex> {
public:
    explicit ThrowingDoneSink(std::string token) : token_(std::move(token)) {}

protected:
    void sink_it_(const spdlog::details::log_msg& message) override {
        const std::string text(message.payload.data(), message.payload.size());
        if (text.find(token_) != std::string::npos) { throw std::runtime_error("log sink failed"); }
    }
    void flush_() override {}

private:
    std::string token_;
};

class TestServer {
public:
    TestServer(GenerationBackend& backend, bool throwing_sink, std::uint32_t stats_interval_ms,
               std::string throwing_token = " done", const infernix::SpeculativeOptions& speculative = {}) {
        ServeOptions options;
        options.speculative           = speculative;
        options.host                  = "127.0.0.1";
        options.port                  = free_loopback_port();
        options.log_stats_interval_ms = stats_interval_ms;
        options.log_stats_panel       = false;
        std::shared_ptr<spdlog::logger> logger;
        if (throwing_sink) {
            logger = std::make_shared<spdlog::logger>("http-reporting", std::make_shared<ThrowingDoneSink>(std::move(throwing_token)));
            logger->set_error_handler([](const std::string& what) { throw std::runtime_error(what); });
        } else {
            logger = std::make_shared<spdlog::logger>("http-reporting", std::make_shared<spdlog::sinks::null_sink_mt>());
        }
        server_ = std::make_unique<HttpServer>(options, std::move(logger));
        if (options.port <= 0 || !server_->bind()) {
            throw std::runtime_error("the test server could not bind a loopback port");
        }
        server_->attach(backend);
        listener_ = std::thread([this] { (void)server_->listen(); });
        client_   = std::make_unique<httplib::Client>("127.0.0.1", options.port);
        client_->set_connection_timeout(kTimeout);
        client_->set_read_timeout(kTimeout);
    }

    ~TestServer() {
        server_->stop();
        if (listener_.joinable()) { listener_.join(); }
    }

    TestServer(const TestServer&)            = delete;
    TestServer& operator=(const TestServer&) = delete;

    [[nodiscard]] httplib::Result chat(bool stream = false) const {
        Json body{{"model", kModel}, {"max_tokens", 8}, {"messages", Json::array({Json{{"role", "user"}, {"content", "hi"}}})}};
        if (stream) { body["stream"] = true; }
        return client_->Post("/v1/chat/completions", body.dump(), "application/json");
    }

    [[nodiscard]] httplib::Client& client() const { return *client_; }

    [[nodiscard]] Json metrics_json() const {
        const httplib::Result result = client_->Get("/metrics?format=json");
        if (!result || result->status != 200) { return Json::object(); }
        return Json::parse(result->body);
    }

private:
    static int free_loopback_port() {
        httplib::Server probe;
        const int port = probe.bind_to_any_port("127.0.0.1");
        probe.stop();
        return port;
    }

    std::unique_ptr<HttpServer> server_;
    std::thread listener_;
    std::unique_ptr<httplib::Client> client_;
};

// RX-339: the answer survives a completion record that cannot be written, and the request is counted once.
int completion_log_failure() {
    int failures = 0;
    ReportingBackend backend;
    TestServer server(backend, true, 0);
    for (const bool stream : {false, true}) {
        const httplib::Result result = server.chat(stream);
        failures += check(result && result->status == 200 &&
                              result->body.find("ok") != std::string::npos,
                          std::string(stream ? "streamed" : "aggregate") +
                              " answer replaced by an error when the completion log threw");
    }
    const Json metrics = server.metrics_json();
    failures += check(metrics.contains("totals") && metrics["totals"]["completed"] == 2 &&
                          metrics["session_stats"]["completed"] == 2 && metrics["requests"].size() == 2,
                      "a completion record's sink failure left the summaries without the request");
    failures += check(metrics["live"]["active"].empty(), "a completed request stayed in live.active");
    return failures;
}

// DR-395: an operational log whose request-start record throws must not abort a prepared request.
int start_log_failure() {
    int failures = 0;
    ReportingBackend backend;
    TestServer server(backend, true, 0, " started");
    for (const bool stream : {false, true}) {
        const httplib::Result result = server.chat(stream);
        failures += check(result && result->status == 200 && result->body.find("ok") != std::string::npos,
                          std::string(stream ? "streamed" : "aggregate") +
                              " answer replaced by an error when the request-start record threw");
    }
    const Json metrics = server.metrics_json();
    failures += check(metrics.contains("totals") && metrics["totals"]["completed"] == 2,
                      "a request-start sink failure kept the request out of the counters");
    return failures;
}

// DR-908: a query parameter of the stored-Response routes repeated is refused, not answered from its first value.
int repeated_query_parameters() {
    int failures = 0;
    ReportingBackend backend;
    TestServer server(backend, false, 0);
    const httplib::Result created = server.client().Post(
        "/v1/responses", Json{{"model", kModel}, {"input", "hi"}}.dump(), "application/json");
    failures += check(created && created->status == 200, "the stored Response was not created");
    if (!created || created->status != 200) { return failures; }
    const std::string id = Json::parse(created->body).at("id").get<std::string>();
    const auto status    = [&](const std::string& target) {
        const httplib::Result result = server.client().Get(target);
        return result ? result->status : -1;
    };
    failures += check(status("/v1/responses/" + id + "/input_items?limit=1") == 200, "a single limit was refused");
    failures += check(status("/v1/responses/" + id + "/input_items?limit=1&limit=2") == 400,
                      "a repeated limit was answered from its first value");
    failures += check(status("/v1/responses/" + id + "?stream=false&stream=true") == 400,
                      "a repeated stream flag was answered from its first value");

    // IC-D183: the official SDKs write a list as `include[]=`, one key an entry.
    const std::string items = "/v1/responses/" + id + "/input_items?";
    const std::string url   = "message.input_image.image_url";
    failures += check(status(items + "include[]=" + url) == 200, "include[] was refused on input_items");
    failures += check(status(items + "include%5B%5D=" + url) == 200, "an encoded include[] was refused");
    failures += check(status(items + "include[]=" + url + "&include[]=" + url) == 200, "a list of includes was refused");
    failures += check(status(items + "include[]=" + url + "&include[]=nope") == 400,
                      "an unknown entry of an include list was accepted");
    failures += check(status(items + "include=" + url + "&include[]=" + url) == 400,
                      "both spellings of include in one request were accepted");
    // (cpp-httplib drops a repeat of the very same key and value.)
    failures += check(status(items + "include=" + url + "&include=nope") == 400, "a repeated include was accepted");
    const httplib::Result retrieve = server.client().Get("/v1/responses/" + id + "?include[]=reasoning.encrypted_content");
    failures += check(retrieve && retrieve->status == 400 &&
                          retrieve->body.find("include_not_supported") != std::string::npos,
                      "include[] on retrieve was not read as include");
    return failures;
}

// RX-612: separate Accept field lines are one list.
int accept_field_lines() {
    int failures = 0;
    ReportingBackend backend;
    TestServer server(backend, false, 0);
    const httplib::Headers lines{{"Accept", "text/plain;q=0.2"}, {"Accept", "application/json;q=0.9"}};
    const httplib::Result result = server.client().Get("/metrics", lines);
    failures += check(result && result->status == 200 && result->get_header_value("Content-Type").find("application/json") == 0,
                      "a later Accept line preferring JSON was ignored");
    return failures;
}

// RX-337 and RX-336.
int failure_duration_and_state() {
    int failures = 0;
    ReportingBackend backend;
    TestServer server(backend, false, 0);
    backend.fail_next_run(std::chrono::milliseconds(60));
    const httplib::Result failed = server.chat();
    failures += check(failed && failed->status >= 500, "the failing generation answered an error");
    Json metrics = server.metrics_json();
    failures += check(metrics["requests"].size() == 1 && metrics["requests"][0]["finish"] == "failed" &&
                          metrics["requests"][0]["duration_s"].is_number() &&
                          metrics["requests"][0]["duration_s"].get<double>() >= 0.05,
                      "a failure after 60 ms listed a zero or missing duration");
    failures += check(metrics["live"]["state"] == "idle", "an idle server's state");
    infernix::RuntimeStats stats;
    stats.materializing_requests = 1;
    stats.no_progress_seconds    = 5.0;
    backend.set_stats(stats);
    metrics = server.metrics_json();
    failures += check(metrics["live"]["state"] == "reading" && metrics["live"]["materializing"] == 1,
                      "a materializing request read as idle");
    return failures;
}

// The statistics show n-gram drafting as the Engine resolved it, not as the command line gave it: a window --spec auto
// chose by itself is on, and --ngram-draft-tokens auto that chose none is off.
int resolved_ngram_drafting() {
    int failures = 0;
    infernix::SpeculativeOptions automatic;
    automatic.backend_auto            = true;
    automatic.ngram_draft_tokens_auto = true;
    for (const std::uint32_t window : {0U, 63U}) {
        for (const infernix::SpeculativeOptions& given : {infernix::SpeculativeOptions{}, automatic}) {
            ReportingBackend backend(window);
            TestServer server(backend, false, 0, " done", given);
            const Json metrics = server.metrics_json();
            failures += check(metrics.contains("session_stats") && metrics["session_stats"]["ngram_enabled"] == (window != 0),
                              "the statistics' n-gram drafting is not the Engine's window of " + std::to_string(window));
        }
    }
    return failures;
}

// RX-331: with the reporter running, the live rates follow a workload and then return to zero.
int idle_rates() {
    int failures = 0;
    ReportingBackend backend;
    TestServer server(backend, false, 40);
    const auto wait_for = [&](const std::function<bool(const Json&)>& done) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        Json metrics;
        while (std::chrono::steady_clock::now() < deadline) {
            metrics = server.metrics_json();
            if (metrics.contains("live") && done(metrics["live"])) { return true; }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        return false;
    };
    std::this_thread::sleep_for(std::chrono::milliseconds(120)); // the reporter's first sample is the baseline
    backend.set_growing(true);
    failures += check(wait_for([](const Json& live) { return live["tok_s"].is_number() && live["tok_s"] > 0.0; }),
                      "the live rate never followed the workload");
    backend.set_growing(false);
    // The counters stop: the following intervals are idle and the published rates must fall to zero.
    failures += check(wait_for([](const Json& live) {
                          return live["tok_s"].is_number() && live["tok_s"] == 0.0 && live["decode_tok_s"].is_null() &&
                                 live["prefill_tok_s_mean"].is_number() && live["prefill_tok_s_mean"] == 0.0;
                      }),
                      "an idle server kept reporting its last nonzero rates");
    return failures;
}

} // namespace

int main() {
    int failures = 0;
    try {
        failures += completion_log_failure();
        failures += start_log_failure();
        failures += repeated_query_parameters();
        failures += accept_field_lines();
        failures += failure_duration_and_state();
        failures += idle_rates();
        failures += resolved_ngram_drafting();
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    std::cout << (failures == 0 ? "PASS" : "FAIL") << " http_server_reporting (" << failures << " failures)\n";
    return failures == 0 ? 0 : 1;
}
