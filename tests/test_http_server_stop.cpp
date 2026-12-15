#include "http_loopback_harness.h"

#include <atomic>
#include <chrono>
#include <iostream>
#include <memory>
#include <string>
#include <thread>

// How HttpServer::listen() reports its end (RX-357): a stop() before listen() entered closes the bound socket,
// so the listener returns false, yet that is the requested stop and not a listen failure. A stop while serving
// and a socket that never listened are the controls.
namespace {

using namespace infernix::serve;

class StopBackend final : public test::LoopbackBackend {
public:
    StopBackend() : LoopbackBackend("stop-test-model") {}

    GenerationOutcome run(PreparedRequest&, const StreamSink*, std::function<bool()>) override {
        throw std::logic_error("a request ran");
    }

    void stop() noexcept override { stops.fetch_add(1); }

    mutable std::atomic<int> stops{0};
};

int check(bool condition, const std::string& message) {
    if (condition) { return 0; }
    std::cerr << "FAIL: " << message << '\n';
    return 1;
}

ServeOptions loopback_options(int port) {
    ServeOptions options;
    options.host                  = "127.0.0.1";
    options.port                  = port;
    options.log_stats_interval_ms = 0;
    options.log_stats_panel       = false;
    return options;
}

std::unique_ptr<HttpServer> make_server() {
    return std::make_unique<HttpServer>(
        loopback_options(0), std::make_shared<spdlog::logger>("stop-test", std::make_shared<spdlog::sinks::null_sink_mt>()));
}

int free_port() {
    httplib::Server probe;
    const int port = probe.bind_to_any_port("127.0.0.1");
    probe.stop();
    return port;
}

std::unique_ptr<HttpServer> bound_server(StopBackend& backend, int& port) {
    port = free_port();
    auto server = std::make_unique<HttpServer>(
        loopback_options(port), std::make_shared<spdlog::logger>("stop-test", std::make_shared<spdlog::sinks::null_sink_mt>()));
    if (!server->bind()) { throw std::runtime_error("the test server could not bind a loopback port"); }
    server->attach(backend);
    return server;
}

int stop_before_listen() {
    StopBackend backend;
    int port = 0;
    const auto server = bound_server(backend, port);
    server->stop();
    int failures = check(server->listen(), "a stop before listen() entered was reported as a listen failure");
    failures += check(backend.stops.load() == 1, "the stop did not reach the backend");
    return failures;
}

int stop_while_listening() {
    StopBackend backend;
    int port = 0;
    const auto server = bound_server(backend, port);
    std::atomic<int> result{-1};
    std::thread listener([&] { result = server->listen() ? 1 : 0; });
    httplib::Client probe("127.0.0.1", port);
    probe.set_connection_timeout(std::chrono::seconds(1));
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (std::chrono::steady_clock::now() < deadline && !probe.Get("/health")) {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    server->stop();
    listener.join();
    return check(result.load() == 1, "a stop while serving was reported as a listen failure");
}

int listen_failure() {
    StopBackend backend;
    const auto server = make_server();
    server->attach(backend);
    // Never bound, so the listener has no socket and no stop was requested.
    return check(!server->listen(), "a server that never bound reported a successful listen");
}

} // namespace

int main() {
    int failures = 0;
    try {
        failures += stop_before_listen();
        failures += stop_while_listening();
        failures += listen_failure();
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    std::cout << (failures == 0 ? "PASS" : "FAIL") << " http_server_stop (" << failures << " failures)\n";
    return failures == 0 ? 0 : 1;
}
