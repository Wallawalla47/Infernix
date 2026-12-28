#include "launcher/listener.h"

namespace infernix::launcher {

Listener::~Listener() {
    stop_added();
    end_connections(std::chrono::milliseconds(0));
    join_added();
}

bool Listener::add_address(const std::string& host, int port, const httplib::SocketOptions& options) {
    // httplib resolves, binds and listens: its socket is taken over from a server that never serves.
    Listener probe;
    probe.set_socket_options(options);
    if (!probe.bind_to_port(host, port)) { return false; }
    added_workers_  = std::make_unique<httplib::ThreadPool>(2, 512);
    added_          = probe.svr_sock_.exchange(INVALID_SOCKET);
    added_stopping_ = false;
    accept_         = std::thread([this] { accept_added(); });
    return true;
}

// As Server::listen_internal accepts, without the idle hook it has no use for.
void Listener::accept_added() {
    int refused = 0; // in a row
    while (!added_stopping_.load()) {
        if (httplib::detail::select_read(added_, 0, 100000) <= 0) { continue; }
        // As the first listener accepts: infernix-serve, which the launcher starts, inherits no client's socket.
#ifdef _WIN32
        const socket_t socket = WSAAccept(added_, nullptr, nullptr, nullptr, 0);
#else
        const socket_t socket = accept4(added_, nullptr, nullptr, SOCK_CLOEXEC);
#endif
        if (socket == INVALID_SOCKET) {
            if (++refused == 100 && added_failing) { added_failing(); }          // ten seconds without one
            std::this_thread::sleep_for(std::chrono::milliseconds(100)); // out of descriptors, say
            continue;
        }
        refused = 0;
        httplib::detail::set_socket_opt_time(socket, SOL_SOCKET, SO_RCVTIMEO, read_timeout_sec_, read_timeout_usec_);
        httplib::detail::set_socket_opt_time(socket, SOL_SOCKET, SO_SNDTIMEO, write_timeout_sec_, write_timeout_usec_);
        httplib::set_socket_opt(socket, IPPROTO_TCP, TCP_NODELAY, 1);
        if (!added_workers_->enqueue([this, socket] { process_and_close_socket(socket); })) {
            httplib::detail::shutdown_socket(socket);
            httplib::detail::close_socket(socket);
        }
    }
}

void Listener::stop_added() noexcept {
    added_stopping_ = true;
    if (accept_.joinable()) { accept_.join(); }
    if (added_ != INVALID_SOCKET) {
        httplib::detail::close_socket(added_);
        added_ = INVALID_SOCKET;
    }
}

void Listener::join_added() noexcept {
    if (!added_workers_) { return; }
    added_workers_->shutdown();
    added_workers_.reset();
}

} // namespace infernix::launcher
