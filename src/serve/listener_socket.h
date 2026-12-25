#pragma once

// The socket options of an HTTP listener, infernix-serve's and the launcher's alike. Header-only: the launcher links
// nothing of serve's.

#include <httplib.h>

namespace infernix::serve {
namespace listener_socket {

inline constexpr int kKeepAliveIdleSeconds                = 10;
inline constexpr int kKeepAliveIntervalSeconds            = 3;
inline constexpr int kKeepAliveProbeCount                 = 3;
inline constexpr unsigned int kTcpUserTimeoutMilliseconds = 15000;

template <class T>
void set_option(socket_t socket, int level, int option, const T& value) noexcept {
    (void)::setsockopt(socket, level, option, reinterpret_cast<const char*>(&value),
                       static_cast<int>(sizeof(value)));
}

} // namespace listener_socket

// The listener's options: its port is exclusively its own (no second server binds beside it), and the
// connections it accepts inherit TCP keepalive and a bound on unacknowledged writes.
//
// The port is its own because cpp-httplib's default options would share it (SO_REUSEPORT on Linux; SO_REUSEADDR on
// Windows, where any socket may then bind an address in use), and the kernel would split or misroute the connections
// (candidates SR-09): an old build answering a timed A/B, or every local client reaching another program.
inline void configure_http_server_socket(socket_t socket) noexcept {
    using namespace listener_socket;
#if defined(__linux__)
    const int enabled = 1;
    // SO_REUSEADDR alone binds over the TIME_WAIT remnants of an earlier server's connections,
    // as servers that set just SO_REUSEADDR (llama.cpp, vLLM, uvicorn) do (upstream #341), but
    // never beside a listener. SO_REUSEPORT would let a second listener share the port.
    set_option(socket, SOL_SOCKET, SO_REUSEADDR, enabled);
    set_option(socket, SOL_SOCKET, SO_KEEPALIVE, enabled);
    set_option(socket, IPPROTO_TCP, TCP_KEEPIDLE, kKeepAliveIdleSeconds);
    set_option(socket, IPPROTO_TCP, TCP_KEEPINTVL, kKeepAliveIntervalSeconds);
    set_option(socket, IPPROTO_TCP, TCP_KEEPCNT, kKeepAliveProbeCount);
    set_option(socket, IPPROTO_TCP, TCP_USER_TIMEOUT, kTcpUserTimeoutMilliseconds);
#elif defined(_WIN32)
    // Only SO_EXCLUSIVEADDRUSE refuses a bind beside another listener on Windows, including a
    // wildcard bind beside another program's 127.0.0.1 listener (Strata #4255: local clients then
    // reached that program while the server reported ready). The same liveness as on Linux:
    // keepalive probes find a silently dead peer, and TCP_MAXRTMS (Windows' TCP_USER_TIMEOUT)
    // bounds how long unacknowledged stream writes are retried, so the SSE liveness gate sees a
    // failed write instead of the retransmission window.
    const DWORD enabled = 1;
    set_option(socket, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, enabled);
    set_option(socket, SOL_SOCKET, SO_KEEPALIVE, enabled);
    set_option(socket, IPPROTO_TCP, TCP_KEEPIDLE, static_cast<DWORD>(kKeepAliveIdleSeconds));
    set_option(socket, IPPROTO_TCP, TCP_KEEPINTVL, static_cast<DWORD>(kKeepAliveIntervalSeconds));
    set_option(socket, IPPROTO_TCP, TCP_KEEPCNT, static_cast<DWORD>(kKeepAliveProbeCount));
    set_option(socket, IPPROTO_TCP, TCP_MAXRTMS, static_cast<DWORD>(kTcpUserTimeoutMilliseconds));
#else
    httplib::set_socket_opt(socket, SOL_SOCKET, SO_REUSEADDR, 1);
#endif
}

} // namespace infernix::serve
