#pragma once

#include "serve/generation_service.h"
#include "serve/listener_socket.h" // the listener's options
#include "serve/request_json.h"

#include <httplib.h>

#include <atomic>
#include <chrono>
#include <exception>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace infernix::serve {

[[nodiscard]] NgramSessionHints resolve_ngram_session(const httplib::Request& request,
                                                      const RequestJson& body,
                                                      const ServeOptions& options);
void set_ngram_generation_header(httplib::Response& response, const NgramArchiveStats& stats);
// The request log's label from one X-Infernix-Request-Label header of 1-128 printable ASCII
// characters (a benchmark marks its traffic with it); empty when absent or malformed.
[[nodiscard]] std::string request_label(const httplib::Request& request);
// A client identifier header (X-Request-Id, X-Session-Id) when it is sent once and is 1-128 characters of
// [A-Za-z0-9._:-]; empty otherwise. The live views (GET /slots) report it.
[[nodiscard]] std::string client_header_id(const httplib::Request& request, const char* header);
[[nodiscard]] std::string ngram_generation_comment(const NgramArchiveStats& stats);
class ResponseRenderFailure final : public std::runtime_error {
public:
    explicit ResponseRenderFailure(const std::string& message) : std::runtime_error(message) {}
};

// How long the Messages and Responses streaming routes wait for the Engine's admission before they
// commit their response anyway. Within it the queue's own answers (a queue timeout, an orderly stop)
// are a plain HTTP status. A request still queued then gets its headers and the stream's heartbeats
// while it waits, so a client that gives up on a silent connection (one agent client closed every
// request queued for 120 s, 2026-11-14) keeps it; the queue's later answers arrive as the protocol's
// own error event. Chat Completions waits for admission instead (openai_chat_http.cpp).
inline constexpr std::chrono::seconds kStreamAdmissionGrace{5};

struct HttpGenerationStream {
    explicit HttpGenerationStream(PreparedRequest request) : prepared(std::move(request)) {}

    PreparedRequest prepared;
    std::atomic<bool> cancelled{false};
    std::atomic<bool> started{false};
};

class SseTransport final {
public:
    using Clock = std::chrono::steady_clock;

    static constexpr std::chrono::seconds kHeartbeatInterval{5};
    static constexpr std::string_view kHeartbeatComment = ": keep-alive\n\n";

    explicit SseTransport(httplib::DataSink& sink, std::atomic<bool>& cancelled,
                          Clock::duration heartbeat_interval = kHeartbeatInterval,
                          Clock::time_point now              = Clock::now());

    void write(std::string_view item, Clock::time_point now = Clock::now());
    void write(const std::vector<std::string>& items, Clock::time_point now = Clock::now());

    // Called by the Engine wait loop. Besides observing an already-closed socket, a quiet stream
    // periodically writes a heartbeat so TCP_USER_TIMEOUT has traffic with which to detect an
    // unacknowledged peer, and so a client whose idle timer counts events (Codex's restarts only on an
    // event; a comment is no event) keeps the stream through a long prefill. A failed probe marks the
    // request for cancellation.
    [[nodiscard]] bool poll(Clock::time_point now = Clock::now());

    // The protocol's own event for a quiet stream (candidates UE-05): a Chat chunk with an empty delta, a
    // repeated `response.in_progress`, Anthropic's `ping`. It runs on the thread that writes the stream's
    // events (the one that made this transport), so it may number them; an empty result (an event not yet allowed) writes the
    // SSE comment. A poll from another thread (a worker that prepares a continuation's images) writes nothing.
    void set_heartbeat(std::function<std::string()> event) { heartbeat_event_ = std::move(event); }

private:
    bool mark_cancelled() noexcept;

    httplib::DataSink& sink_;
    std::atomic<bool>& cancelled_;
    Clock::duration heartbeat_interval_;
    Clock::time_point last_write_;
    std::thread::id owner_ = std::this_thread::get_id();
    std::function<std::string()> heartbeat_event_;
};

template <class Render>
void render_and_write(SseTransport& transport, Render&& render) {
    try {
        auto payload = std::forward<Render>(render)();
        transport.write(payload);
    } catch (const ClientDisconnected&) { throw; } catch (const ResponseRenderFailure&) {
        throw;
    } catch (const std::exception& exception) { throw ResponseRenderFailure(exception.what()); }
}

RequestJson parse_json_body(const httplib::Request& request);
[[nodiscard]] bool client_disconnected(const httplib::Request& request);

void prepare_sse_response(httplib::Response& response);
// Why the listener cannot bind `host`:`port`: the error a socket with the listener's options gets
// binding it now (cpp-httplib's bind keeps no error; 0 when none does), and what it means for the user.
[[nodiscard]] int probe_bind_error(const std::string& host, int port);
[[nodiscard]] std::string bind_failure_reason(int error);
void set_owned_json_content(httplib::Response& response, std::string body,
                            std::shared_ptr<RequestLifetime> lifetime);

} // namespace infernix::serve
