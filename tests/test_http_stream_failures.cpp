// How the streaming routes (Chat Completions, Anthropic Messages, Responses) end a stream that fails or is cut, over
// loopback HTTP through the real routes, against a backend that scripts each generation's events and its ending: an
// answer; an API error and an unexpected exception after streamed text; an API error before any event; an event the
// protocol's encoder refuses (a render failure during the generation); terminal output that contradicts what was
// streamed (a render failure of the terminal events); a cancelled generation; and a client that closes the connection
// mid-stream (the generation must see the route's cancellation predicate turn true). Each case checks how the stream
// ends (its terminal events, the protocol's error event with its message, code and type, or cut) and the request's
// operational log records, whole: done, failed or cancelled, and a response failure, with their phases. Refusals
// before a stream starts are test_http_stream_refusals'.
//
// With INFERNIX_STREAM_FAILURES_DUMP set to a folder, each stream and its log records are also written there with
// ids and times masked, for a byte comparison of two builds.

#include "http_loopback_harness.h"

#include "serve/http_server.h"

#include <httplib.h>
#include <nlohmann/json.hpp>
#include <spdlog/logger.h>
#include <spdlog/sinks/base_sink.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using Json = nlohmann::json;
using namespace infernix::serve;

constexpr const char* kModel = "stream-failures-test-model";
constexpr std::chrono::seconds kTimeout{30};

int check(bool condition, const std::string& message) {
    if (condition) { return 0; }
    std::cerr << "FAIL: " << message << '\n';
    return 1;
}

// The operational log's request records: "done", "failed during PHASE", "cancelled during PHASE" and "response failed
// during PHASE", each without its request number (a done record keeps its protocol, not its timings).
class RecordSink final : public spdlog::sinks::base_sink<std::mutex> {
public:
    std::vector<std::string> take() {
        std::lock_guard lock(records_mutex_);
        return std::exchange(records_, {});
    }

protected:
    void sink_it_(const spdlog::details::log_msg& message) override {
        const std::string line(message.payload.data(), message.payload.size());
        if (!line.starts_with("req#")) { return; }
        const std::size_t space = line.find(' ');
        if (space == std::string::npos) { return; }
        std::string record = line.substr(space + 1);
        if (record.starts_with("done | ")) {
            record = record.substr(0, record.find(" | ", 7));
        } else if (!record.starts_with("failed during ") && !record.starts_with("cancelled during ") &&
                   !record.starts_with("response failed during ")) {
            return;
        }
        std::lock_guard lock(records_mutex_);
        records_.push_back(std::move(record));
    }
    void flush_() override {}

private:
    std::mutex records_mutex_;
    std::vector<std::string> records_;
};

// One generation: what it does with the route's sink, and the outcome it returns (or what it throws). is_cancelled
// is the route's cancellation predicate (the client gone).
using Script = std::function<GenerationOutcome(const StreamSink&, int prompt_tokens, const std::function<bool()>& is_cancelled)>;

class ScriptedBackend final : public test::LoopbackBackend {
public:
    ScriptedBackend() : LoopbackBackend(kModel) {}

    void script(Script script) {
        std::lock_guard lock(mutex_);
        script_ = std::move(script);
    }

    GenerationOutcome run(PreparedRequest& prepared, const StreamSink* sink, std::function<bool()> is_cancelled) override {
        Script script;
        {
            std::lock_guard lock(mutex_);
            script = script_;
        }
        if (sink == nullptr) { throw std::logic_error("a streaming test generation ran without a sink"); }
        if (!is_cancelled) { is_cancelled = sink->is_cancelled; }
        if (!is_cancelled) { throw std::logic_error("a streaming test generation ran without a cancellation predicate"); }
        return script(*sink, prepared.prompt_tokens, is_cancelled);
    }

private:
    std::mutex mutex_;
    Script script_;
};

void start(const StreamSink& sink, int prompt_tokens) {
    if (!sink.on_start) { return; }
    infernix::GenerationStart start;
    start.prompt.prompt_tokens = static_cast<std::uint32_t>(prompt_tokens);
    sink.on_start(start);
}

void content(const StreamSink& sink, const std::string& text) {
    if (sink.on_content) { sink.on_content(text); }
}

GenerationOutcome answer(std::string text, infernix::FinishReason finish = infernix::FinishReason::StopToken) {
    GenerationOutcome outcome;
    outcome.text              = std::move(text);
    outcome.prompt_tokens     = 8;
    outcome.completion_tokens = 4;
    outcome.finish_reason     = finish;
    return outcome;
}

ApiError engine_error() {
    return ApiError{.status = 503, .type = "server_error", .message = "the engine is stopping", .code = "server_stopping"};
}

// How a stream ends: its protocol's terminal events, its protocol's error event, or cut without either.
enum class Ending { Terminal, Error, Cut };

// What the error event carries: the backend's message and code, or (message == nullptr) a failure of the route's own
// rendering, an internal error with the encoder's message. Anthropic's error type is api_error for both.
struct ExpectedError {
    const char* message = nullptr;
    const char* code    = nullptr; // nullptr: JSON null
    bool server_error   = false;   // Chat Completions' type: server_error for an API error, else internal_error
};

// The engine-stopping API error and the exception thrown with "the backend broke".
constexpr ExpectedError kStopping{"the engine is stopping", "server_stopping", true};
constexpr ExpectedError kBroke{"the backend broke", nullptr, false};
// 239 'a's, then a two-byte e-acute across byte 240 and more text: the log's reason is cut before the e-acute.
constexpr const char* kLongUtf8Message =
    "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    "\xC3\xA9 and the rest";

struct Case {
    const char* name;
    Script script;
    Ending ending;
    // The request's log records, whole but for the request number; {p} is the route's protocol name, and a record
    // ending ": *" an internal error whose reason (the encoder's message) is any nonempty text.
    std::vector<std::string> records;
    ExpectedError error{};
    // The client closes the connection once it has the first text.
    bool client_drops = false;
};

std::vector<Case> cases(const std::shared_ptr<std::atomic<bool>>& drop_seen) {
    return {
        {"answer",
         [](const StreamSink& sink, int prompt, const std::function<bool()>&) {
             start(sink, prompt);
             content(sink, "Hello");
             return answer("Hello");
         },
         Ending::Terminal, {"done | {p}"}},
        {"api_error_after_text",
         [](const StreamSink& sink, int prompt, const std::function<bool()>&) -> GenerationOutcome {
             start(sink, prompt);
             content(sink, "Hel");
             throw ApiException(engine_error());
         },
         Ending::Error, {"failed during generation | {p} | HTTP 503 | server stopping"}, kStopping},
        {"exception_after_text",
         [](const StreamSink& sink, int prompt, const std::function<bool()>&) -> GenerationOutcome {
             start(sink, prompt);
             content(sink, "Hel");
             throw std::runtime_error("the backend broke");
         },
         Ending::Error, {"failed during generation | {p} | HTTP 500 | internal error: the backend broke"}, kBroke},
        // A reason past 240 bytes is cut before the UTF-8 sequence that straddles byte 240 (e-acute at 239-240).
        {"long_exception_utf8",
         [](const StreamSink& sink, int prompt, const std::function<bool()>&) -> GenerationOutcome {
             start(sink, prompt);
             content(sink, "Hel");
             throw std::runtime_error(kLongUtf8Message);
         },
         Ending::Error,
         {"failed during generation | {p} | HTTP 500 | internal error: " + std::string(239, 'a') + "..."},
         {kLongUtf8Message, nullptr, false}},
        {"api_error_before_events",
         [](const StreamSink&, int, const std::function<bool()>&) -> GenerationOutcome {
             throw ApiException(engine_error());
         },
         Ending::Error, {"failed during generation | {p} | HTTP 503 | server stopping"}, kStopping},
        // A call delta for a call that was never opened: every encoder refuses it.
        {"refused_event",
         [](const StreamSink& sink, int prompt, const std::function<bool()>&) -> GenerationOutcome {
             start(sink, prompt);
             content(sink, "Hel");
             if (sink.on_tool_call) {
                 sink.on_tool_call(infernix::ToolCallDelta{.index = 3, .name = {}, .arguments = "{}", .complete = true});
             }
             return answer("Hel");
         },
         Ending::Error, {"failed during response rendering | {p} | HTTP 500 | internal error: *"}},
        // The outcome's text does not continue what was streamed: the terminal events cannot be rendered.
        {"contradicting_terminal",
         [](const StreamSink& sink, int prompt, const std::function<bool()>&) {
             start(sink, prompt);
             content(sink, "Hello");
             return answer("Bye.");
         },
         Ending::Error, {"done | {p}", "response failed during response rendering | HTTP 500 | internal error: *"}},
        {"cancelled",
         [](const StreamSink& sink, int prompt, const std::function<bool()>&) {
             start(sink, prompt);
             content(sink, "Hel");
             return answer("Hel", infernix::FinishReason::Cancelled);
         },
         Ending::Cut, {"done | {p}", "response failed during transport | HTTP 499 | client disconnected"}},
        // The client goes away mid-stream: the route's cancellation predicate turns true while the generation still
        // streams, and the generation ends cancelled.
        {"client_drop",
         [drop_seen](const StreamSink& sink, int prompt, const std::function<bool()>& is_cancelled) {
             start(sink, prompt);
             content(sink, "Hel");
             std::string text = "Hel";
             for (int step = 0; step < 2000 && !is_cancelled(); ++step) {
                 content(sink, ".");
                 text += '.';
                 std::this_thread::sleep_for(std::chrono::milliseconds(5));
             }
             drop_seen->store(is_cancelled());
             return answer(text, infernix::FinishReason::Cancelled);
         },
         Ending::Cut, {"done | {p}", "response failed during transport | HTTP 499 | client disconnected"}, {}, true},
    };
}

struct Route {
    const char* name;
    const char* path;
    Json body;
};

std::vector<Route> routes() {
    const Json user = Json::array({Json{{"role", "user"}, {"content", "hello"}}});
    return {
        {"chat", "/v1/chat/completions", Json{{"model", kModel}, {"messages", user}, {"stream", true}}},
        {"anthropic", "/v1/messages",
         Json{{"model", kModel}, {"max_tokens", 16}, {"messages", user}, {"stream", true}}},
        {"responses", "/v1/responses",
         Json{{"model", kModel}, {"input", "hello"}, {"stream", true}, {"temperature", 0.5}}},
    };
}

// The body as received, even when the stream is cut (the HTTP result is then an error).
struct Received {
    bool complete = false;
    int status    = 0;
    std::string body;
};

// With drop, the client stops reading and closes the connection once the body holds the first text.
Received post_stream(int port, const Route& route, bool drop = false) {
    httplib::Client client("127.0.0.1", port);
    client.set_connection_timeout(kTimeout);
    client.set_read_timeout(kTimeout);
    Received received;
    const httplib::Result result =
        client.Post(route.path, httplib::Headers{}, route.body.dump(), "application/json",
                    [&](const char* data, std::size_t size) {
                        received.body.append(data, size);
                        return !drop || received.body.find("Hel") == std::string::npos;
                    });
    received.complete = static_cast<bool>(result);
    if (result) { received.status = result->status; }
    return received;
}

void mask(Json& value) {
    static const std::set<std::string> keys{"id",         "call_id",      "tool_use_id", "item_id", "request_id",
                                            "created_at", "completed_at", "created",     "response_id",
                                            "signature"};
    if (value.is_object()) {
        for (auto it = value.begin(); it != value.end(); ++it) {
            if (keys.contains(it.key()) && (it->is_string() || it->is_number())) {
                *it = "<masked>";
            } else {
                mask(*it);
            }
        }
    } else if (value.is_array()) {
        for (Json& item : value) { mask(item); }
    }
}

void dump(const std::string& name, const Received& received, const std::vector<test::SseFrame>& frames,
          const std::vector<std::string>& records) {
    const char* folder = std::getenv("INFERNIX_STREAM_FAILURES_DUMP");
    if (folder == nullptr) { return; }
    std::ofstream out(std::string(folder) + "/" + name + ".txt", std::ios::binary);
    out << "complete " << received.complete << " status " << received.status << '\n';
    for (const test::SseFrame& frame : frames) {
        Json value = Json::parse(frame.data, nullptr, false);
        if (!value.is_discarded()) { mask(value); }
        out << frame.event << ' ' << (value.is_discarded() ? frame.data : value.dump()) << '\n';
    }
    for (const std::string& record : records) { out << "log " << record << '\n'; }
}

// The stream's last event as its protocol's terminal or error event.
bool terminal_event(const std::string& route, const test::SseFrame& frame) {
    if (route == "chat") { return frame.event.empty() && frame.data == "[DONE]"; }
    if (route == "anthropic") { return frame.event == "message_stop"; }
    return frame.event == "response.completed";
}

bool error_event(const std::string& route, const test::SseFrame& frame) {
    if (route == "chat") {
        const Json value = Json::parse(frame.data, nullptr, false);
        return frame.event.empty() && value.is_object() && value.contains("error");
    }
    if (route == "anthropic") { return frame.event == "error"; }
    return frame.event == "response.failed";
}

// The protocol name a route's log records carry.
std::string protocol(const std::string& route) {
    return route == "chat" ? "openai-chat" : route == "anthropic" ? "anthropic" : "openai-responses";
}

// The error event's message, code (null as "null") and type, by protocol.
struct ErrorFields {
    std::string message, code, type;
};

ErrorFields error_fields(const std::string& route, const test::SseFrame& frame) {
    const Json value = Json::parse(frame.data, nullptr, false);
    const auto text  = [](const Json& field) { return field.is_string() ? field.get<std::string>() : field.dump(); };
    if (value.is_discarded()) { return {}; }
    if (route == "responses") {
        const Json error = value.value("response", Json::object()).value("error", Json::object());
        return {text(error.value("message", Json())), text(error.value("code", Json())), ""};
    }
    const Json error = value.value("error", Json::object());
    return {text(error.value("message", Json())), text(error.value("code", Json())), text(error.value("type", Json()))};
}

int check_error(const std::string& route, const test::SseFrame& frame, const ExpectedError& expected,
                const std::string& what) {
    const ErrorFields fields = error_fields(route, frame);
    int failures             = 0;
    if (expected.message != nullptr) {
        failures += check(fields.message == expected.message, what + ": error message " + fields.message);
    } else {
        failures += check(!fields.message.empty() && fields.message != "null", what + ": no error message");
    }
    if (route != "anthropic") {
        failures += check(fields.code == (expected.code != nullptr ? expected.code : "null"), what + ": error code " + fields.code);
    }
    const std::string type = route == "chat" ? (expected.server_error ? "server_error" : "internal_error")
                             : route == "anthropic" ? "api_error"
                                                    : "";
    failures += check(fields.type == type, what + ": error type " + fields.type);
    return failures;
}

int test_route(ScriptedBackend& backend, const test::LoopbackServer& server, RecordSink& records,
               const Route& route) {
    int failures   = 0;
    auto drop_seen = std::make_shared<std::atomic<bool>>(false);
    for (const Case& scenario : cases(drop_seen)) {
        const std::string what = std::string(route.name) + " " + scenario.name;
        backend.script(scenario.script);
        (void)records.take();
        drop_seen->store(false);
        const Received received = post_stream(server.port(), route, scenario.client_drops);
        std::vector<test::SseFrame> frames;
        try {
            frames = test::sse_frames(received.body);
        } catch (const std::exception& error) {
            failures += check(false, what + ": " + error.what() + ": " + received.body);
            continue;
        }
        std::vector<std::string> logged = records.take();
        if (scenario.client_drops) {
            // The generation outlives the client by up to the script's poll: wait for its records.
            for (int wait = 0; wait < 200 && logged.size() < scenario.records.size(); ++wait) {
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
                for (std::string& record : records.take()) { logged.push_back(std::move(record)); }
            }
            failures += check(drop_seen->load(), what + ": the generation never saw the client go");
        }
        dump(std::string(route.name) + "_" + scenario.name, received, frames, logged);

        failures += check(!frames.empty(), what + ": no event");
        if (frames.empty()) { continue; }
        const test::SseFrame& last = frames.back();
        switch (scenario.ending) {
        case Ending::Terminal:
            failures += check(received.complete && received.status == 200 && terminal_event(route.name, last),
                              what + ": the stream did not end with its terminal events: " + received.body);
            break;
        case Ending::Error:
            failures += check(received.complete && received.status == 200 && error_event(route.name, last),
                              what + ": the stream did not end with its error event: " + received.body);
            failures += check_error(route.name, last, scenario.error, what);
            break;
        case Ending::Cut:
            failures += check(!received.complete && !terminal_event(route.name, last) && !error_event(route.name, last),
                              what + ": the cut stream ended as if answered: " + received.body);
            break;
        }
        std::string logged_text;
        for (const std::string& record : logged) { logged_text += "[" + record + "] "; }
        failures += check(logged.size() == scenario.records.size(), what + ": log records " + logged_text);
        for (std::size_t index = 0; index < scenario.records.size() && index < logged.size(); ++index) {
            std::string expected = scenario.records[index];
            if (const std::size_t at = expected.find("{p}"); at != std::string::npos) {
                expected.replace(at, 3, protocol(route.name));
            }
            // A trailing '*' stands for the encoder's own message: any nonempty text.
            const bool any_reason = expected.ends_with(": *");
            if (any_reason) { expected.pop_back(); }
            const bool matches    = any_reason ? logged[index].size() > expected.size() && logged[index].starts_with(expected)
                                               : logged[index] == expected;
            failures += check(matches, what + ": log record " + std::to_string(index) + " " + logged_text);
        }
        // An error before any event: Anthropic starts the message first, a Response is created first, and Chat
        // Completions (whose role chunk opens with the first event) sends the error alone.
        if (std::string(scenario.name) == "api_error_before_events") {
            const std::string& first = frames.front().event;
            failures += check(std::string(route.name) == "chat"        ? frames.size() == 1U
                              : std::string(route.name) == "anthropic" ? first == "message_start"
                                                                       : first == "response.created",
                              what + ": the error's opening " + received.body);
        }
    }
    return failures;
}

} // namespace

int main() try {
    ScriptedBackend backend;
    auto records = std::make_shared<RecordSink>();
    const test::LoopbackServer server(backend, kTimeout, {},
                                      std::make_shared<spdlog::logger>("stream-failures", records));
    int failures = 0;
    for (const Route& route : routes()) { failures += test_route(backend, server, *records, route); }
    if (failures != 0) {
        std::cerr << failures << " stream failure check(s) failed\n";
        return 1;
    }
    std::cout << "stream failures: all checks passed\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
}
