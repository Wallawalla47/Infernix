#pragma once

// Who may reach the launcher's HTTP routes: the address and host checks its access control (Launcher::page_checks,
// admin_allowed, from_own_page) is built from.

#include <optional>
#include <string>
#include <string_view>

namespace infernix::launcher {

// A peer address (httplib's remote_addr, numeric) on this computer: 127.0.0.0/8, ::1 or an IPv4-mapped 127 address.
[[nodiscard]] bool is_loopback(const std::string& address);

// The host of a Host header or an origin's authority: lower case, without the port or brackets.
[[nodiscard]] std::string authority_host(std::string_view authority);

// A numeric host: four dotted decimal parts, or IPv6 (any colon).
[[nodiscard]] bool ip_literal(const std::string& host);

// A host that names this computer: localhost and its subdomains, ::1, and numeric 127.0.0.0/8 (also IPv4-mapped).
// A DNS name that only begins "127." (127.evil.com) is not one.
[[nodiscard]] bool loopback_host(const std::string& host);

// The request headers a proxy or tunnel adds to what it forwards.
inline constexpr const char* kForwardingHeaders[] = {"Forwarded", "X-Forwarded-For", "X-Real-IP", "Via"};

// Whether a request comes from this computer: from a loopback address, or from the address it arrived on (a computer
// that calls its own LAN address has that address as its source). One that a proxy or tunnel forwarded (it carries one
// of kForwardingHeaders) does not, whatever its address: the proxy runs here, its caller anywhere.
[[nodiscard]] bool from_this_computer(const std::string& remote_address, const std::string& local_address, bool forwarded);

// Whether the browser says a request comes from another web page than the server's own: Sec-Fetch-Site other than
// `same-origin` and `none`, or an Origin that is not the request's Host (a loopback one also passes with `same-origin`,
// the web UI's development server). Neither header: no browser, or no claim.
[[nodiscard]] bool from_other_page(std::string_view host, std::string_view origin, std::string_view fetch_site);

// Whether a web page may drive the management API, from the request's Host, Origin and Sec-Fetch-Site headers: the
// message to refuse it with, or nullopt. Browsers name the page a request comes from in Sec-Fetch-Site, for an image or a
// link too, which carry no Origin: only this page's own (`same-origin`) and an address the user typed (`none`) pass. They
// leave it out on plain HTTP to another computer's address, and programs that are no browser never send it, so its absence
// refuses nothing. An Origin must be this page's own; a loopback one also passes where the browser says `same-origin` (the
// web UI's development server, which forwards its requests). A DNS-rebinding page names its own domain in Host, refused
// unless Host is an IP address or localhost (or the request carries an admin key, `has_key`).
[[nodiscard]] std::optional<std::string> page_refusal(std::string_view host, std::string_view origin, std::string_view fetch_site,
                                                      bool has_key);

// Whether other computers may reach the management API, from "Manage from other computers" as it is saved now and as it
// was when the launcher started. Opening it waits for a restart, whose start warns when no API key protects it; closing
// it holds from the next request.
[[nodiscard]] bool remote_admin_open(bool saved, bool at_start) noexcept;
// Whether that setting still waits for a restart: only turning it on does.
[[nodiscard]] bool remote_admin_needs_restart(bool saved, bool at_start) noexcept;

} // namespace infernix::launcher
