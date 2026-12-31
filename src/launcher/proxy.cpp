#include "launcher/proxy.h"

#include "launcher/util.h"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <new>
#include <thread>

namespace infernix::launcher {
namespace {

constexpr auto kKeepAliveEvery = std::chrono::seconds(5);

bool hop_by_hop(const std::string& name) {
    static constexpr std::string_view kHeaders[] = {"connection", "keep-alive", "proxy-connection", "transfer-encoding",
                                                    "te", "trailer", "upgrade", "host", "content-length",
                                                    "accept-encoding", "content-encoding"};
    const std::string lowered = lower(name);
    for (std::string_view header : kHeaders) {
        if (lowered == header) { return true; }
    }
    return false;
}

// One upstream exchange: a client thread sends the request to infernix-serve and queues what comes
// back; the client-facing side takes the status, headers and chunks from here.
struct Bridge {
    std::mutex mutex;
    std::condition_variable cv;
    bool have_headers = false;
    bool done         = false;
    bool failed       = false;
    // The upstream ended after its status line, before its answer was whole (a server killed or crashed
    // mid-body): not a complete answer, whatever its status.
    bool cut_off      = false;
    int status        = 0;
    httplib::Headers headers;
    // An event stream's chunks, relayed as they come; a whole answer collects in `body`.
    bool whole = false;
    std::deque<std::string> chunks;
    std::string body;
    std::string error;
    // The launcher's own failure to hold the answer (static text: the failure may be an allocation's), which ends the
    // exchange: nothing may unwind through httplib into the bridge's thread, where it would terminate the launcher.
    const char* local_failure = nullptr;
    std::atomic<bool> downstream_gone{false};
    std::unique_ptr<httplib::Client> client;
    std::thread thread;
    std::shared_ptr<Router::Lease> lease;
    std::function<void(const ProxyOutcome&)> finished;
    ProxyOutcome outcome;
    std::chrono::steady_clock::time_point arrived;
    std::size_t capture_limit = 0;

    ~Bridge() {
        if (thread.joinable()) { thread.join(); }
        lease.reset();
        outcome.duration_ms = elapsed_ms();
        if (finished) { finished(outcome); }
    }

    [[nodiscard]] std::int64_t elapsed_ms() const {
        return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - arrived).count();
    }

    // Bytes on their way to the client: timed, counted and (when asked) kept.
    void delivered(const std::string& bytes) {
        if (!outcome.first_byte_ms) { outcome.first_byte_ms = elapsed_ms(); }
        outcome.bytes_out += bytes.size();
        if (capture_limit == 0) { return; }
        const std::size_t room = capture_limit > outcome.body.size() ? capture_limit - outcome.body.size() : 0;
        if (bytes.size() > room) { outcome.body_truncated = true; }
        outcome.body.append(bytes, 0, std::min(room, bytes.size()));
    }

    void abandon() {
        downstream_gone = true;
        if (client) { client->stop(); }
        cv.notify_all();
    }

    // The client left before the stream was whole: its request is cancelled upstream, and the exchange is recorded as
    // closed by the client (499), unless an upstream failure was recorded first.
    void abandon_stream() {
        if (outcome.error.empty()) {
            outcome.status = 499;
            outcome.error  = "client disconnected";
        }
        abandon();
    }

    // The part of an event stream not yet relayed because its last record is incomplete (see pump_stream).
    std::string held;
    // Whether the stream's own last event went by (stream_terminal): one that ends without it is not a whole answer.
    bool terminal_seen = false;
    std::uint64_t next_sequence = 0;
    Json response = nullptr;

    void observe_responses(std::string_view records) {
        while (!records.empty()) {
            const auto end = records.find('\n');
            const auto line = records.substr(0, end);
            if (line.starts_with("data:")) {
                const auto event = Json::parse(line.substr(5), nullptr, false);
                if (event.is_object()) {
                    if (event.contains("response") && event["response"].is_object()) { response = event["response"]; }
                    if (event.contains("sequence_number") && event["sequence_number"].is_number_unsigned()) {
                        next_sequence = event["sequence_number"].get<std::uint64_t>() + 1;
                    }
                }
            }
            if (end == std::string_view::npos) { break; }
            records.remove_prefix(end + 1);
        }
    }
};

// How many bytes of `text` end with a complete server-sent-events record (up to and including the last blank line);
// 0 when none does.
std::size_t complete_records(const std::string& text) {
    std::size_t whole = 0, line = 0;
    for (std::size_t end = text.find('\n'); end != std::string::npos; end = text.find('\n', line)) {
        const std::size_t length = end - line - (end > line && text[end - 1] == '\r' ? 1 : 0);
        line                     = end + 1;
        if (length == 0) { whole = line; }
    }
    return whole;
}

// Whether `records` hold an error event of the server's stream (OpenAI's `data: {"error": ...}`, Anthropic's
// `event: error`): the relay passes it on as it is, and the exchange is recorded as failed all the same.
bool has_error_event(const std::string& records) {
    for (std::size_t at = 0; at < records.size();) {
        std::size_t end = records.find('\n', at);
        if (end == std::string::npos) { end = records.size(); }
        const std::string_view line = std::string_view(records).substr(at, end - at);
        if (line == "event: error" || line == "event: error\r" || line == "event: response.failed" ||
            line == "event: response.failed\r" || line.starts_with("data: {\"error\"")) {
            return true;
        }
        at = end + 1;
    }
    return false;
}

// Whether `records` hold the event a server's stream ends with (DR-775): Chat Completions' `data: [DONE]`, Anthropic's
// `event: message_stop`, the Responses API's `event: response.completed` or `response.incomplete` (its
// `response.failed` is an error event).
bool stream_terminal(const std::string& records) {
    for (std::size_t at = 0; at < records.size();) {
        std::size_t end = records.find('\n', at);
        if (end == std::string::npos) { end = records.size(); }
        std::string_view line = std::string_view(records).substr(at, end - at);
        if (line.ends_with('\r')) { line.remove_suffix(1); }
        if (line == "event: response.failed" || line == "data: [DONE]" || line == "event: message_stop" || line == "event: response.completed" ||
            line == "event: response.incomplete") {
            return true;
        }
        at = end + 1;
    }
    return false;
}

// The request for infernix-serve: the client's method, raw target, body and end-to-end headers,
// with the launcher's label when the client sent none, and always the launcher's own id for the
// request as X-Infernix-Proxy-Id (a client's copy is dropped): the server reports it beside the
// label, and the Usage page credits the request by it, as labels can repeat (DR-502).
httplib::Request make_upstream(const httplib::Request& request, const std::string& label) {
    httplib::Request upstream;
    upstream.method = request.method;
    upstream.path   = request.target.empty() ? request.path : request.target;
    for (const auto& [name, value] : request.headers) {
        if (!hop_by_hop(name) && !iequals(name, "REMOTE_ADDR") && !iequals(name, "REMOTE_PORT") &&
            !iequals(name, "LOCAL_ADDR") && !iequals(name, "LOCAL_PORT") && !iequals(name, "X-Infernix-Proxy-Id")) {
            upstream.headers.emplace(name, value);
        }
    }
    if (!label.empty()) {
        upstream.headers.emplace("X-Infernix-Proxy-Id", label);
        if (!request.has_header("X-Infernix-Request-Label")) { upstream.headers.emplace("X-Infernix-Request-Label", label); }
    }
    upstream.body = request.body;
    return upstream;
}

std::shared_ptr<Bridge> start_bridge(httplib::Request upstream, int port, std::shared_ptr<Router::Lease> lease,
                                     std::function<void(const ProxyOutcome&)> finished,
                                     std::chrono::steady_clock::time_point arrived, std::size_t capture_limit) {
    auto bridge           = std::make_shared<Bridge>();
    bridge->lease         = std::move(lease);
    bridge->finished      = std::move(finished);
    bridge->arrived       = arrived;
    bridge->capture_limit = capture_limit;
    bridge->client        = std::make_unique<httplib::Client>("127.0.0.1", port);
    bridge->client->set_connection_timeout(std::chrono::seconds(10));
    bridge->client->set_read_timeout(std::chrono::hours(2));
    bridge->client->set_write_timeout(std::chrono::minutes(10));
    bridge->client->set_keep_alive(false);
    // The request goes out as a header write then a body write: with Nagle's rule the body would wait for
    // infernix-serve's delayed ACK of the header.
    bridge->client->set_tcp_nodelay(true);
    // The target is the client's raw (already encoded) path and query: forward it unchanged.
    bridge->client->set_path_encode(false);
    Bridge* raw               = bridge.get();
    upstream.response_handler = [raw](const httplib::Response& answer) {
        {
            std::lock_guard lock(raw->mutex);
            try {
                raw->status       = answer.status;
                raw->headers      = answer.headers;
                raw->have_headers = true;
                // A whole answer is sized up front when its length is known, so the relay holds one
                // copy of it (forward_request tells a stream from its content type the same way).
                raw->whole = !lower(answer.get_header_value("Content-Type")).starts_with("text/event-stream");
                const std::string length = answer.get_header_value("Content-Length");
                std::size_t bytes        = 0;
                const auto [end, error]  = std::from_chars(length.data(), length.data() + length.size(), bytes);
                if (raw->whole && error == std::errc{} && end == length.data() + length.size()) {
                    try {
                        raw->body.reserve(std::min<std::size_t>(bytes, std::size_t{1} << 30));
                    } catch (const std::bad_alloc&) {} // the body grows as it comes instead
                }
            } catch (const std::bad_alloc&) {
                raw->local_failure = "the launcher ran out of memory holding the answer";
                return false;
            } catch (...) {
                raw->local_failure = "the launcher failed holding the answer";
                return false;
            }
        }
        raw->cv.notify_all();
        return !raw->downstream_gone.load();
    };
    upstream.content_receiver = [raw](const char* data, size_t size, size_t, size_t) {
        {
            std::lock_guard lock(raw->mutex);
            try {
                if (raw->whole) {
                    raw->body.append(data, size);
                } else {
                    raw->chunks.emplace_back(data, size);
                }
            } catch (const std::bad_alloc&) {
                raw->local_failure = "the launcher ran out of memory holding the answer";
                return false;
            } catch (...) {
                raw->local_failure = "the launcher failed holding the answer";
                return false;
            }
        }
        raw->cv.notify_all();
        return !raw->downstream_gone.load();
    };
    bridge->thread = std::thread([raw, upstream = std::move(upstream)]() mutable {
        httplib::Response answer;
        httplib::Error error = httplib::Error::Success;
        bool ok              = false;
        const char* thrown   = nullptr;
        try {
            // A client gone before the connection opens would leave nothing for stop() to shut down.
            ok = !raw->downstream_gone.load() && raw->client->send(upstream, answer, error);
        } catch (const std::bad_alloc&) {
            thrown = "the launcher ran out of memory relaying the request";
        } catch (...) { thrown = "the launcher failed relaying the request"; }
        // The server has said all it will, whenever the client reads it.
        if (raw->lease) { raw->lease->server_done(); }
        {
            std::lock_guard lock(raw->mutex);
            raw->done = true;
            const char* local = raw->local_failure != nullptr ? raw->local_failure : thrown;
            try {
                if (!ok && !raw->have_headers) {
                    raw->failed = true;
                    raw->error  = local != nullptr ? local : httplib::to_string(error);
                } else if (!ok && !raw->downstream_gone.load()) {
                    raw->cut_off = true;
                    raw->error   = local != nullptr ? local : httplib::to_string(error);
                }
            } catch (...) {} // the error's text is all an allocation failing here costs
        }
        raw->cv.notify_all();
    });
    return bridge;
}

// An error as one event of the client's protocol (defined below).
std::string dump_lenient(const Json& value);

std::string responses_failure(Json error, Json response = nullptr, std::uint64_t sequence = 0) {
    if (response.is_null()) {
        response = Json{{"object", "response"}, {"id", nullptr}, {"output", Json::array()}, {"created_at", now_ms() / 1000}};
    }
    response["status"] = "failed";
    response["completed_at"] = nullptr;
    response["error"] = std::move(error);
    return "event: response.failed\ndata: " +
           dump_lenient({{"type", "response.failed"}, {"sequence_number", sequence}, {"response", response}}) + "\n\n";
}

std::string error_event(StreamDialect dialect, const std::string& code, const std::string& message);

// One step of relaying an event stream: waits up to a second for chunks and writes them. Only complete records go
// out (the upstream's receive chunks need not end on a record boundary): a stream the upstream cut off inside a record
// drops that record and ends with an error event of the client's protocol, which then starts on a line of its own
// instead of being read as the rest of a data line; it never ends as if it were complete.
bool pump_stream(const std::shared_ptr<Bridge>& bridge, httplib::DataSink& sink, StreamDialect dialect) {
    std::unique_lock lock(bridge->mutex);
    bridge->cv.wait_for(lock, std::chrono::seconds(1), [&] { return !bridge->chunks.empty() || bridge->done; });
    while (!bridge->chunks.empty()) {
        std::string chunk = std::move(bridge->chunks.front());
        bridge->chunks.pop_front();
        lock.unlock();
        bridge->held += chunk;
        const std::size_t whole = complete_records(bridge->held);
        if (whole > 0) {
            const std::string out = bridge->held.substr(0, whole);
            bridge->held.erase(0, whole);
            if (bridge->outcome.error.empty() && has_error_event(out)) {
                bridge->outcome.error = "the server's stream carried an error event";
            }
            if (dialect == StreamDialect::Responses) { bridge->observe_responses(out); }
            if (!bridge->terminal_seen && stream_terminal(out)) { bridge->terminal_seen = true; }
            if (!sink.write(out.data(), out.size())) {
                bridge->abandon_stream();
                return false;
            }
            bridge->delivered(out);
        }
        lock.lock();
    }
    if (bridge->done) {
        const bool cut_off = bridge->cut_off;
        const std::string error = bridge->error;
        lock.unlock();
        if (cut_off) {
            bridge->held.clear(); // the record the cut fell in
            bridge->outcome.status = 502;
            bridge->outcome.error  = "infernix-serve ended the stream early: " + error;
            const std::string event = dialect == StreamDialect::Responses
                ? (bridge->terminal_seen ? std::string{} : responses_failure({{"code", "upstream_unavailable"}, {"message", bridge->outcome.error}},
                                                                            bridge->response, bridge->next_sequence))
                : error_event(dialect, "upstream_unavailable", bridge->outcome.error);
            bridge->delivered(event);
            sink.write(event.data(), event.size());
        } else if (!bridge->held.empty()) {
            // The upstream ended cleanly: what it sent last is relayed as it is. It is an unfinished record (no blank
            // line ends it), which an SSE client discards, so a final event in it does not complete the stream (RX-715).
            const std::string rest = std::move(bridge->held);
            bridge->held.clear();
            if (!sink.write(rest.data(), rest.size())) {
                bridge->abandon_stream();
                return false;
            }
            bridge->delivered(rest);
        }
        // A clean end before the stream's last event is relayed as it is, but the exchange is not a success (DR-775).
        if (!cut_off && !bridge->terminal_seen && bridge->outcome.error.empty()) {
            bridge->outcome.error = "infernix-serve ended the stream before its final event";
        }
        sink.done();
        return true;
    }
    lock.unlock();
    if (!sink.is_writable()) {
        bridge->abandon_stream();
        return false;
    }
    return true;
}

// Error text can come from the server's raw output (a message in the system code page) or a cut body: invalid
// UTF-8 is replaced, as everywhere else the launcher writes JSON, instead of throwing and dropping the answer.
std::string dump_lenient(const Json& value) { return value.dump(-1, ' ', false, Json::error_handler_t::replace); }

void write_error(httplib::Response& response, int status, const std::string& message) {
    response.status = status;
    response.set_content(
        dump_lenient({{"error", {{"message", message}, {"type", "server_error"}, {"code", "upstream_unavailable"}}}}),
        "application/json");
}

// An error as one event of the client's protocol.
std::string error_event(StreamDialect dialect, const std::string& code, const std::string& message) {
    if (dialect == StreamDialect::Responses) { return responses_failure({{"code", code}, {"message", message}}); }
    if (dialect == StreamDialect::Anthropic) {
        return "event: error\ndata: " +
               dump_lenient({{"type", "error"}, {"error", {{"type", "overloaded_error"}, {"message", message}}}}) +
               "\n\n";
    }
    return "data: " + dump_lenient({{"error", {{"message", message}, {"type", "server_error"}, {"code", code}}}}) +
           "\n\n";
}

// The message of an error answer's JSON body (OpenAI or Anthropic shape), else the body itself.
std::string error_message(const std::string& body, int status) {
    try {
        const Json value = Json::parse(body);
        if (value.contains("error") && value["error"].is_object()) {
            return value["error"].value("message", "HTTP " + std::to_string(status));
        }
    } catch (const Json::exception&) {}
    return body.empty() ? "HTTP " + std::to_string(status) : body.substr(0, 500);
}

// The server's error answer as one event of the client's protocol: its own error object, type and code included, so the
// client acts on it as on the plain answer (Claude Code compacts for a prompt that is too long, but retries an
// overloaded server). A body that holds none gets its type from the status.
std::string relayed_error_event(StreamDialect dialect, const std::string& body, int status) {
    const Json value = Json::parse(body, nullptr, false);
    const bool own   = value.is_object() && value.contains("error") && value["error"].is_object();
    Json error       = own ? value["error"] : Json{{"message", error_message(body, status)}};
    if (dialect == StreamDialect::Anthropic) {
        if (!error.contains("type")) {
            error["type"] = status == 401   ? "authentication_error"
                            : status == 403 ? "permission_error"
                            : status == 404 ? "not_found_error"
                            : status == 413 ? "request_too_large"
                            : status == 429 ? "rate_limit_error"
                            : status < 500  ? "invalid_request_error"
                            : status == 503 || status == 529 ? "overloaded_error"
                                                             : "api_error";
        }
        return "event: error\ndata: " + dump_lenient({{"type", "error"}, {"error", error}}) + "\n\n";
    }
    if (!own) {
        error["type"] = status < 500 ? "invalid_request_error" : "server_error";
        error["code"] = "http_" + std::to_string(status);
    }
    if (dialect == StreamDialect::Responses) { return responses_failure(std::move(error)); }
    return "data: " + dump_lenient({{"error", error}}) + "\n\n";
}

} // namespace

void forward_request(const httplib::Request& request, httplib::Response& response, int port,
                     std::shared_ptr<Router::Lease> lease, std::function<void(const ProxyOutcome&)> finished,
                     std::chrono::steady_clock::time_point arrived, std::size_t capture_limit, const std::string& label) {
    auto bridge = start_bridge(make_upstream(request, label), port, std::move(lease), std::move(finished), arrived,
                               capture_limit);

    // Wait for the upstream status line (the server answers once it has admitted the request).
    {
        std::unique_lock lock(bridge->mutex);
        while (!bridge->have_headers && !bridge->done) {
            bridge->cv.wait_for(lock, std::chrono::milliseconds(250));
            if (request.is_connection_closed()) {
                lock.unlock();
                bridge->abandon();
                bridge->outcome.status = 499;
                bridge->outcome.error  = "client disconnected";
                response.status        = 499;
                return;
            }
        }
        if (bridge->failed) {
            bridge->outcome.status = 502;
            bridge->outcome.error  = bridge->error;
            lock.unlock();
            write_error(response, 502, "infernix-serve did not answer: " + bridge->error);
            bridge->delivered(response.body);
            return;
        }
    }

    std::string content_type = "application/json";
    response.status          = bridge->status;
    for (const auto& [name, value] : bridge->headers) {
        if (iequals(name, "content-type")) {
            content_type = value;
            continue;
        }
        // Which pages may read the answer is the launcher's CORS setting, whose headers the answer already has: with an
        // attached server's own (--cors) beside them a browser reads "*, *" and refuses it.
        if (!hop_by_hop(name) && !lower(name).starts_with("access-control-")) { response.set_header(name, value); }
    }
    bridge->outcome.status = bridge->status;
    const bool stream      = lower(content_type).starts_with("text/event-stream");
    bridge->outcome.stream = stream;

    if (!stream) {
        std::unique_lock lock(bridge->mutex);
        while (!bridge->done) {
            bridge->cv.wait_for(lock, std::chrono::milliseconds(250));
            if (request.is_connection_closed()) {
                lock.unlock();
                bridge->abandon();
                bridge->outcome.status = 499;
                return;
            }
        }
        if (bridge->cut_off) {
            // A partial body with the upstream's 200 would read as a complete answer (its Content-Length is not
            // relayed): the client gets an error instead.
            bridge->outcome.status = 502;
            bridge->outcome.error  = "infernix-serve ended its answer early: " + bridge->error;
            const std::string message = bridge->outcome.error;
            lock.unlock();
            write_error(response, 502, message);
            bridge->delivered(response.body);
            return;
        }
        std::string body = std::move(bridge->body);
        lock.unlock();
        bridge->delivered(body);
        response.set_content(std::move(body), content_type);
        return;
    }

    const StreamDialect dialect =
        request.path.find("/v1/messages") != std::string::npos ? StreamDialect::Anthropic :
            request.path.find("/v1/responses") != std::string::npos ? StreamDialect::Responses : StreamDialect::OpenAI;
    response.set_chunked_content_provider(
        content_type, [bridge, dialect](size_t, httplib::DataSink& sink) { return pump_stream(bridge, sink, dialect); },
        [bridge](bool success) {
            if (!success) { bridge->abandon_stream(); }
        });
}

void forward_after_load(const httplib::Request& request, httplib::Response& response, AcquireLease acquire,
                        StreamDialect dialect, std::string loading_note,
                        std::function<void(const ProxyOutcome&)> finished,
                        std::chrono::steady_clock::time_point arrived, std::size_t capture_limit,
                        const std::string& label) {
    // The wait for the model runs on its own thread; the client's stream sends keep-alives meanwhile.
    struct Loading {
        std::mutex mutex;
        std::condition_variable cv;
        bool settled = false;
        std::shared_ptr<Router::Lease> lease;
        Router::Refusal refusal;
        std::atomic<bool> cancelled{false};
        std::thread waiter;
        httplib::Request upstream;
        std::shared_ptr<Bridge> bridge;
        bool converted_error = false; // the server answered with an error, sent as an event
        std::function<void(const ProxyOutcome&)> finished;
        ProxyOutcome outcome; // while no bridge runs (the load failed or the client left)
        std::chrono::steady_clock::time_point arrived;
        std::chrono::steady_clock::time_point last_write = std::chrono::steady_clock::now();
        std::size_t capture_limit = 0;

        ~Loading() {
            cancelled = true;
            if (waiter.joinable()) { waiter.join(); }
            if (!bridge && finished) {
                outcome.stream      = true;
                outcome.duration_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                          std::chrono::steady_clock::now() - arrived)
                                          .count();
                finished(outcome);
            }
        }
    };
    auto loading           = std::make_shared<Loading>();
    loading->upstream      = make_upstream(request, label);
    loading->finished      = std::move(finished);
    loading->arrived       = arrived;
    loading->capture_limit = capture_limit;
    Loading* raw           = loading.get();
    loading->waiter        = std::thread([raw, acquire = std::move(acquire)] {
        Router::Refusal refusal;
        std::shared_ptr<Router::Lease> lease = acquire([raw] { return raw->cancelled.load(); }, refusal);
        {
            std::lock_guard lock(raw->mutex);
            raw->lease   = std::move(lease);
            raw->refusal = refusal;
            raw->settled = true;
        }
        raw->cv.notify_all();
    });

    const std::string keep_alive = dialect == StreamDialect::Anthropic
                                       ? "event: ping\ndata: {\"type\": \"ping\"}\n\n"
                                       : ": " + loading_note + "\n\n";
    response.status = 200;
    response.set_header("Cache-Control", "no-cache");
    response.set_chunked_content_provider(
        "text/event-stream",
        [loading, dialect, keep_alive](size_t, httplib::DataSink& sink) {
            if (!loading->bridge) {
                std::shared_ptr<Router::Lease> lease;
                {
                    std::unique_lock lock(loading->mutex);
                    loading->cv.wait_for(lock, kKeepAliveEvery, [&] { return loading->settled; });
                    if (!loading->settled) {
                        lock.unlock();
                        if (!sink.write(keep_alive.data(), keep_alive.size())) {
                            loading->cancelled = true;
                            loading->outcome.status = 499;
                            loading->outcome.error  = "client disconnected while the model loaded";
                            return false;
                        }
                        loading->last_write = std::chrono::steady_clock::now();
                        return true;
                    }
                    lease = std::move(loading->lease);
                }
                if (!lease) {
                    // The load failed (or timed out): one error event ends the stream.
                    const Router::Refusal& refusal = loading->refusal;
                    const std::string event = error_event(dialect, refusal.code, refusal.message);
                    loading->outcome.status = refusal.status;
                    loading->outcome.error  = refusal.code + ": " + refusal.message;
                    sink.write(event.data(), event.size());
                    sink.done();
                    return true;
                }
                const int port   = lease->port();
                loading->bridge  = start_bridge(std::move(loading->upstream), port, std::move(lease),
                                                std::move(loading->finished), loading->arrived, loading->capture_limit);
                loading->bridge->outcome.stream = true;
            }
            const std::shared_ptr<Bridge>& bridge = loading->bridge;
            {
                std::unique_lock lock(bridge->mutex);
                if (!bridge->have_headers && !bridge->done) {
                    bridge->cv.wait_for(lock, std::chrono::seconds(1));
                    if (!bridge->have_headers && !bridge->done) {
                        // The server has not admitted it yet (its lanes are busy): keep-alives go on.
                        lock.unlock();
                        if (std::chrono::steady_clock::now() - loading->last_write < kKeepAliveEvery) {
                            return sink.is_writable();
                        }
                        loading->last_write = std::chrono::steady_clock::now();
                        if (!sink.write(keep_alive.data(), keep_alive.size())) {
                            bridge->abandon_stream();
                            return false;
                        }
                        return true;
                    }
                }
                if (bridge->failed) {
                    bridge->outcome.status = 502;
                    bridge->outcome.error  = bridge->error;
                    lock.unlock();
                    const std::string event = error_event(dialect, "upstream_unavailable",
                                                          "infernix-serve did not answer: " + bridge->error);
                    sink.write(event.data(), event.size());
                    sink.done();
                    return true;
                }
                bridge->outcome.status = bridge->status;
                // An error answer (JSON, not a stream) becomes one error event once it is complete.
                if (bridge->status != 200 || loading->converted_error) {
                    loading->converted_error = true;
                    if (!bridge->done) {
                        bridge->cv.wait_for(lock, std::chrono::seconds(1));
                        if (!bridge->done) { return sink.is_writable(); }
                    }
                    // A JSON answer is held whole in `body`; anything else arrived as chunks.
                    std::string body = std::move(bridge->body);
                    for (const std::string& chunk : bridge->chunks) { body += chunk; }
                    bridge->body.clear();
                    bridge->chunks.clear();
                    lock.unlock();
                    const std::string event = relayed_error_event(dialect, body, bridge->status);
                    bridge->delivered(event);
                    sink.write(event.data(), event.size());
                    sink.done();
                    return true;
                }
                // A 200 that is not an event stream cannot continue the stream this answer started (pump_stream relays
                // only stream chunks): one error event says so instead of an empty stream.
                if (bridge->whole) {
                    bridge->outcome.status = 502;
                    bridge->outcome.error  = "infernix-serve answered a streamed request with a whole body";
                    lock.unlock();
                    const std::string event = error_event(dialect, "upstream_not_a_stream", bridge->outcome.error);
                    bridge->delivered(event);
                    sink.write(event.data(), event.size());
                    sink.done();
                    return true;
                }
            }
            return pump_stream(bridge, sink, dialect);
        },
        [loading](bool success) {
            if (success) { return; }
            loading->cancelled = true;
            if (loading->bridge) {
                loading->bridge->abandon_stream();
            } else if (loading->outcome.status == 0) {
                // The connection was found closed between two keep-alives, so no write failed.
                loading->outcome.status = 499;
                loading->outcome.error  = "client disconnected while the model loaded";
            }
        });
}

} // namespace infernix::launcher
