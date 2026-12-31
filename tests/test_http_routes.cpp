#include "http_loopback_harness.h"
#include "serve/http_server.h"

#include <nlohmann/json.hpp>

#include <chrono>
#include <exception>
#include <functional>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using Json = nlohmann::json;

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

} // namespace

int main() {
    int failures = 0;
    using infernix::serve::api_route_pattern;
    using infernix::serve::canonical_api_path;

    // An Anthropic SDK given a base URL ending in /v1 adds one more /v1; only that one is removed.
    failures += check(canonical_api_path("/v1/v1/messages") == "/v1/messages" &&
                          canonical_api_path("/v1/v1/models/qwen") == "/v1/models/qwen",
                      "a doubled /v1 prefix must name the /v1 endpoint");
    failures += check(canonical_api_path("/v1/messages") == "/v1/messages" &&
                          canonical_api_path("/v1/v1/v1/messages") == "/v1/v1/messages" &&
                          canonical_api_path("/v1/v1") == "/v1/v1" &&
                          canonical_api_path("/health") == "/health",
                      "only a single doubled /v1 prefix may be removed");

    // Errors on a doubled path keep the envelope and request-id header of the endpoint it names.
    infernix::serve::ServeOptions options;
    httplib::Request missing_messages;
    missing_messages.path = "/v1/v1/messages/missing";
    httplib::Response missing_response;
    missing_response.status = 404;
    const auto missing_result =
        infernix::serve::handle_unrendered_http_error(options, missing_messages, missing_response);
    failures += check(missing_result == httplib::Server::HandlerResponse::Handled &&
                          !missing_response.body.empty() &&
                          Json::parse(missing_response.body).at("type") == "error" &&
                          missing_response.has_header("request-id") &&
                          !missing_response.has_header("x-request-id"),
                      "a doubled Anthropic path must keep the Anthropic error envelope");
    httplib::Request oversized_responses;
    oversized_responses.path = "/v1/v1/responses";
    httplib::Response oversized_response;
    oversized_response.status = 413;
    const auto oversized_result = infernix::serve::handle_unrendered_http_error(
        options, oversized_responses, oversized_response);
    failures += check(oversized_result == httplib::Server::HandlerResponse::Handled &&
                          Json::parse(oversized_response.body).at("error").at("code") ==
                              "request_too_large" &&
                          oversized_response.has_header("x-request-id"),
                      "a doubled OpenAI path must keep the OpenAI error envelope");

    // Route patterns reach the handler under either prefix and keep the endpoint's own captures.
    httplib::Server server;
    server.Post(api_route_pattern("/messages"),
                [](const httplib::Request&, httplib::Response& res) {
                    res.set_content("messages", "text/plain");
                });
    server.Get(api_route_pattern(R"(/models/(.+))"),
               [](const httplib::Request& req, httplib::Response& res) {
                   const std::string id = req.matches.size() > 1 ? req.matches[1].str() : "";
                   res.set_content(id, "text/plain");
               });
    server.Get(api_route_pattern("/responses"), infernix::serve::handle_responses_upgrade);
    const int port = server.bind_to_any_port("127.0.0.1");
    failures += check(port > 0, "test server could not bind a loopback port");
    if (port > 0) {
        std::thread listener([&server] { server.listen_after_bind(); });
        server.wait_until_ready();
        httplib::Client client("127.0.0.1", port);
        const auto post_status = [&client](const char* path) {
            const httplib::Result result = client.Post(path, "{}", "application/json");
            return result ? result->status : -1;
        };
        failures += check(post_status("/v1/messages") == 200 &&
                              post_status("/v1/v1/messages") == 200,
                          "the messages route must answer under /v1 and /v1/v1");
        failures += check(post_status("/messages") == 404 &&
                              post_status("/v1/v1/v1/messages") == 404 &&
                              post_status("/v2/v1/messages") == 404,
                          "only the /v1 and single doubled /v1 prefixes may reach a route");
        const httplib::Result model = client.Get("/v1/v1/models/qwen3.8-27b");
        failures += check(model && model->status == 200 && model->body == "qwen3.8-27b",
                          "a doubled prefix must not shift the route's capture groups");
        // A Responses WebSocket upgrade (Codex's built-in provider) answers 426 with the OpenAI envelope under either
        // prefix, so the client switches to HTTP at once; a plain GET still finds nothing (IJ-02).
        const httplib::Headers upgrade{{"Connection", "Upgrade"},
                                       {"Upgrade", "WebSocket"},
                                       {"Sec-WebSocket-Version", "13"},
                                       {"Sec-WebSocket-Key", "dGhlIHNhbXBsZSBub25jZQ=="}};
        for (const char* path : {"/v1/responses", "/v1/v1/responses"}) {
            const httplib::Result refused = client.Get(path, upgrade);
            failures += check(refused && refused->status == 426 &&
                                  Json::parse(refused->body).at("error").at("code") == "websocket_not_supported",
                              "a Responses WebSocket upgrade did not answer 426 with the OpenAI error");
        }
        const httplib::Result plain = client.Get("/v1/responses");
        failures += check(plain && plain->status == 404, "a plain GET on /v1/responses did not answer 404");
        // DR-594: Upgrade is a list of protocol tokens over every field line; a protocol that merely contains
        // "websocket" is not one.
        const httplib::Result other_protocol =
            client.Get("/v1/responses", httplib::Headers{{"Connection", "Upgrade"}, {"Upgrade", "x-websocket-like/1"}});
        failures += check(other_protocol && other_protocol->status == 404,
                          "an unrelated protocol containing 'websocket' selected the WebSocket refusal");
        const httplib::Result second_line = client.Get(
            "/v1/responses",
            httplib::Headers{{"Connection", "Upgrade"}, {"Upgrade", "h2c"}, {"Upgrade", "foo, WebSocket/13"}});
        failures += check(second_line && second_line->status == 426,
                          "a WebSocket token on a later Upgrade line or in a list was missed");
        server.stop();
        listener.join();
    }

    // The server advertises its keep-alive timeout and closes an idle connection only after the
    // buffer: a request 1.5 s after the first, past the advertised 1 s, still arrives on the same
    // connection (the same client port), so a client that retires at the advertised deadline
    // always closes first.
    {
        httplib::Server server;
        std::vector<int> ports;
        std::mutex ports_mutex;
        server.Get("/ping", [&](const httplib::Request& req, httplib::Response& res) {
            const std::lock_guard<std::mutex> lock(ports_mutex);
            ports.push_back(req.remote_port);
            res.set_content("pong", "text/plain");
        });
        server.set_keep_alive_timeout(1);
        server.set_keep_alive_timeout_buffer(2);
        const int port = server.bind_to_any_port("127.0.0.1");
        failures += check(port > 0, "keep-alive buffer test server could not bind a loopback port");
        if (port > 0) {
            std::thread listener([&server] { server.listen_after_bind(); });
            server.wait_until_ready();
            httplib::Client client("127.0.0.1", port);
            client.set_keep_alive(true);
            const auto first = client.Get("/ping");
            failures += check(first && first->status == 200 &&
                                  first->get_header_value("Keep-Alive").starts_with("timeout=1,"),
                              "the response must advertise the keep-alive timeout, not the buffered close");
            std::this_thread::sleep_for(std::chrono::milliseconds(1500));
            const auto second = client.Get("/ping");
            failures += check(second && second->status == 200, "the request after the advertised timeout failed");
            const std::lock_guard<std::mutex> lock(ports_mutex);
            failures += check(ports.size() == 2 && ports[0] == ports[1],
                              "an idle connection must stay open past the advertised timeout until the buffer ends");
            server.stop();
            listener.join();
        }
    }

    // Idle sockets must not starve admission (the pool-sizing half of the keep-alive fix):
    // cpp-httplib parks one pool worker per open connection for its whole idle window, so the
    // server's pool grows past request admission up to --max-http-clients. With one lane and one
    // waiting request (three base workers), four idle connections must still leave room for a new one.
    {
        httplib::Server server;
        server.Get("/ping", [](const httplib::Request&, httplib::Response& res) {
            res.set_content("pong", "text/plain");
        });
        server.set_keep_alive_timeout(30);
        infernix::serve::ServeOptions pool_options;
        pool_options.max_concurrency      = 1;
        pool_options.max_pending_requests = 1;
        server.new_task_queue = [&pool_options] { return infernix::serve::new_http_worker_pool(pool_options); };
        const int port = server.bind_to_any_port("127.0.0.1");
        failures += check(port > 0, "pool test server could not bind a loopback port");
        if (port > 0) {
            std::thread listener([&server] { server.listen_after_bind(); });
            server.wait_until_ready();
            std::vector<httplib::Client> idle_clients;
            bool all_warm = true;
            for (int i = 0; i < 4; ++i) {
                idle_clients.emplace_back("127.0.0.1", port);
                idle_clients.back().set_keep_alive(true);
                const auto warm = idle_clients.back().Get("/ping");
                all_warm = all_warm && warm && warm->status == 200;
            }
            failures += check(all_warm, "idle connections could not each get their warm-up response");
            // All four connections are now open and idle, each holding a worker.
            httplib::Client fresh("127.0.0.1", port);
            fresh.set_read_timeout(5, 0);
            const auto admitted = fresh.Get("/ping");
            failures += check(admitted && admitted->status == 200,
                              "idle keep-alive connections must not starve request admission");
            server.stop();
            listener.join();
        }
    }

    // The ceiling is a real bound (the pool-full case): with every worker held and the queue
    // full, a further connection is refused by the accept loop — closed without a response,
    // not crashed or wedged. One lane and no waiting requests give two base workers and a
    // one-request queue; --max-http-clients 3 lets one more worker spawn. A, B and C hold the
    // three workers as idle keep-alive sockets, D occupies the queue slot, E is overflow.
    {
        httplib::Server server;
        server.Get("/ping", [](const httplib::Request&, httplib::Response& res) {
            res.set_content("pong", "text/plain");
        });
        server.set_keep_alive_timeout(30);
        infernix::serve::ServeOptions pool_options;
        pool_options.max_concurrency      = 1;
        pool_options.max_pending_requests = 0;
        pool_options.max_http_clients     = 3;
        server.new_task_queue = [&pool_options] { return infernix::serve::new_http_worker_pool(pool_options); };
        const int port = server.bind_to_any_port("127.0.0.1");
        failures += check(port > 0, "pool-full test server could not bind a loopback port");
        if (port > 0) {
            std::thread listener([&server] { server.listen_after_bind(); });
            server.wait_until_ready();
            std::vector<httplib::Client> held;
            bool all_served = true;
            for (int i = 0; i < 3; ++i) {
                held.emplace_back("127.0.0.1", port);
                held.back().set_keep_alive(true);
                const auto warm = held.back().Get("/ping");
                all_served = all_served && warm && warm->status == 200;
            }
            failures += check(all_served, "the connections up to the ceiling must be served");
            // D is accepted but queued behind the three held workers: no worker frees within
            // its read timeout, so it goes unanswered while the ceiling is held.
            httplib::Client d("127.0.0.1", port);
            d.set_read_timeout(0, 300000);
            const auto queued = d.Get("/ping");
            failures += check(!queued, "a connection queued behind a full pool must go unanswered");
            // E arrives with the queue full too: the accept loop refuses it outright.
            httplib::Client e("127.0.0.1", port);
            e.set_read_timeout(0, 300000);
            const auto refused = e.Get("/ping");
            failures += check(!refused, "a connection beyond pool and queue must be refused");
            server.stop();
            listener.join();
        }
    }

    // A ceiling below admission is raised to it: cpp-httplib's ThreadPool rejects a ceiling below
    // its base, and --max-http-clients must never refuse what --max-concurrency promises.
    {
        infernix::serve::ServeOptions pool_options;
        pool_options.max_concurrency      = 2;
        pool_options.max_pending_requests = 4;
        pool_options.max_http_clients     = 1;
        bool created = false;
        try {
            httplib::TaskQueue* pool = infernix::serve::new_http_worker_pool(pool_options);
            pool->shutdown();
            delete pool;
            created = true;
        } catch (const std::exception&) {}
        failures += check(created, "a --max-http-clients below admission must be raised, not rejected");
    }

    // --cors: a preflight allows any request header a page's client adds (the official JavaScript SDKs send their own),
    // and names Authorization, which "*" does not cover.
    {
        // A preflight reaches no route: the backend never runs.
        struct PreflightBackend : infernix::serve::test::LoopbackBackend {
            using LoopbackBackend::LoopbackBackend;
            infernix::serve::GenerationOutcome run(infernix::serve::PreparedRequest&, const infernix::serve::StreamSink*,
                                                   std::function<bool()>) override {
                throw std::logic_error("a preflight ran a generation");
            }
        } backend("cors-model");
        const infernix::serve::test::LoopbackServer cors(
            backend, std::chrono::seconds(30), [](infernix::serve::ServeOptions& serve) { serve.enable_cors = true; });
        httplib::Client client("127.0.0.1", cors.port());
        const httplib::Headers preflight{
            {"Origin", "http://page.test"},
            {"Access-Control-Request-Method", "POST"},
            {"Access-Control-Request-Headers", "content-type, x-stainless-os, anthropic-dangerous-direct-browser-access"}};
        const auto answer         = client.Options("/v1/messages", preflight);
        const std::string allowed = answer ? ", " + answer->get_header_value("Access-Control-Allow-Headers") + "," : "";
        failures += check(answer && answer->status == 204 && allowed.find(", *,") != std::string::npos &&
                              allowed.find(", Authorization,") != std::string::npos,
                          "a --cors preflight must allow a page's other headers by \"*\" and name Authorization");
        // DR-396: a page can read the retry delay of a refused request.
        failures += check(answer && answer->get_header_value("Access-Control-Expose-Headers").find("x-infernix-draft-generation") !=
                                        std::string::npos, "--cors did not expose the draft generation");
        failures += check(answer && answer->get_header_value("Access-Control-Expose-Headers").find("retry-after") !=
                                        std::string::npos,
                          "--cors did not expose Retry-After to a page");
    }

    // IC-D316: a web page that renames itself to this machine's address (DNS rebinding) sends its own name as Host. A
    // request from a page (it carries Origin or Sec-Fetch-Site) under a name other than localhost is refused; programs,
    // proxies and Docker's host names send neither and are served, as is a page opened by address.
    {
        struct HostBackend : infernix::serve::test::LoopbackBackend {
            using LoopbackBackend::LoopbackBackend;
            infernix::serve::GenerationOutcome run(infernix::serve::PreparedRequest&, const infernix::serve::StreamSink*,
                                                   std::function<bool()>) override {
                infernix::serve::GenerationOutcome outcome;
                outcome.finish_reason = infernix::FinishReason::StopToken;
                return outcome;
            }
        } backend("host-model");
        const auto status = [](const infernix::serve::test::LoopbackServer& server, const httplib::Headers& headers,
                               bool post) {
            httplib::Client client("127.0.0.1", server.port());
            const auto answer = post ? client.Post("/v1/messages/count_tokens", headers,
                                                   R"({"model":"host-model","messages":[{"role":"user","content":"hi"}]})",
                                                   "application/json")
                                     : client.Get("/v1/models", headers);
            return answer ? answer->status : -1;
        };
        const infernix::serve::test::LoopbackServer server(backend);
        for (const bool post : {false, true}) {
            for (const char* host : {"evil.example", "evil.example:8080", "host.docker.internal:8080", "127.example.com",
                                     "mypc"}) {
                failures += check(status(server, {{"Host", host}, {"Origin", std::string("http://") + host}}, post) == 403,
                                  "a page under a foreign name was answered");
                failures += check(status(server, {{"Host", host}, {"Sec-Fetch-Site", "same-origin"}}, post) == 403,
                                  "a page under a foreign name, known by Sec-Fetch-Site, was answered");
                // Programs, a browser's own navigation to the address, and proxies that keep the client's Host.
                failures += check(status(server, {{"Host", host}}, post) == 200, "a program was refused by its Host");
                failures += check(status(server, {{"Host", host}, {"Sec-Fetch-Site", "none"}}, post) == 200,
                                  "an address typed into a browser was refused");
            }
            for (const char* host : {"127.0.0.1", "127.0.0.1:8080", "localhost:8080", "app.localhost", "[::1]:8080",
                                     "192.168.1.5:8080"}) {
                failures += check(status(server, {{"Host", host}, {"Origin", "http://other.example"},
                                                  {"Sec-Fetch-Site", "cross-site"}}, post) == 200,
                                  "a page reaching the server by address or localhost was refused");
            }
        }
        const httplib::Result refused = httplib::Client("127.0.0.1", server.port())
                                            .Get("/v1/models", httplib::Headers{{"Host", "evil.example"},
                                                                                {"Origin", "http://evil.example"}});
        failures += check(refused && refused->body.find("foreign_host") != std::string::npos,
                          "the refusal has no code");
        // With an API key the key is the guard; with --cors every page is admitted by choice.
        const infernix::serve::test::LoopbackServer keyed(
            backend, std::chrono::seconds(30), [](infernix::serve::ServeOptions& serve) { serve.api_key = "secret"; });
        failures += check(status(keyed, {{"Host", "mypc"}, {"Origin", "http://mypc"}, {"x-api-key", "secret"}}, false) == 200,
                          "a page with the API key was refused by its Host");
        const infernix::serve::test::LoopbackServer cors(
            backend, std::chrono::seconds(30), [](infernix::serve::ServeOptions& serve) { serve.enable_cors = true; });
        failures += check(status(cors, {{"Host", "mypc:8080"}, {"Origin", "http://ui.example"}}, false) == 200,
                          "--cors did not admit a page that reaches the server by name");
    }

    // A body over cpp-httplib's 8 KiB for a web form, within the server's limit: as JSON it reaches the parser, as a form (what
    // curl -d sends) it is refused for its content type. A short form still reaches the parser.
    {
        struct IdleBackend : infernix::serve::test::LoopbackBackend {
            using LoopbackBackend::LoopbackBackend;
            infernix::serve::GenerationOutcome run(infernix::serve::PreparedRequest&, const infernix::serve::StreamSink*,
                                                   std::function<bool()>) override {
                throw std::logic_error("a refused body ran a generation");
            }
        } backend("form-model");
        const infernix::serve::test::LoopbackServer loopback(backend);
        httplib::Client client("127.0.0.1", loopback.port());
        const auto answer = [&](std::size_t size, const char* type) {
            const auto result = client.Post("/v1/chat/completions", std::string(size, 'x'), type);
            return result ? std::to_string(result->status) + " " + result->body : std::string("no answer");
        };
        const char* form             = "application/x-www-form-urlencoded";
        const std::string long_form  = answer(9000, form);
        const std::string long_json  = answer(9000, "application/json");
        const std::string short_form = answer(100, form);
        failures += check(long_form.starts_with("415 ") && long_form.find("unsupported_content_type") != std::string::npos,
                          ("a 9,000-byte form was not refused for its content type: " + long_form).c_str());
        failures += check(long_json.starts_with("400 ") && short_form.starts_with("400 ") &&
                              long_json.find("not valid JSON") != std::string::npos &&
                              short_form.find("not valid JSON") != std::string::npos,
                          ("a body did not reach the JSON parser: " + long_json + " / " + short_form).c_str());
    }

    if (failures == 0) { std::cout << "http routes tests passed\n"; }
    return failures == 0 ? 0 : 1;
}
