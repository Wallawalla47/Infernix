#pragma once

// The launcher's HTTP server: httplib's, which listens on one address, with a second address added while it serves. The
// launcher serves on 127.0.0.1 while the saved listen address is not one of this computer's, and adds that address once
// it is, without stopping what runs.

#include <httplib.h>

#include <atomic>
#include <functional>
#include <memory>
#include <string>
#include <thread>

namespace infernix::launcher {

class Listener : public httplib::Server {
public:
    Listener() = default;
    ~Listener() override;

    // Listens on host:port as well, with `options` for that socket and this server's routes and limits, until
    // stop_added(). False when it cannot bind there.
    bool add_address(const std::string& host, int port, const httplib::SocketOptions& options);
    // Called once, on the accepting thread, when the added address has refused every connection for ten seconds.
    std::function<void()> added_failing;
    // No new connection on the added address.
    void stop_added() noexcept;
    // Waits for the added address's connections to end (end_connections() first).
    void join_added() noexcept;

private:
    void accept_added();

    socket_t added_ = INVALID_SOCKET;
    std::atomic<bool> added_stopping_{false};
    std::thread accept_;
    std::unique_ptr<httplib::ThreadPool> added_workers_;
};

} // namespace infernix::launcher
