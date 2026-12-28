// Media acquisition (product/media_acquire/acquire.h) over data URIs, files under a media root and a loopback HTTP
// server: the encodings of a data URI, a file name that starts with two dots, a redirect with a long body, and a
// gzip-encoded response. CPU only; the server listens on a loopback port.
#include "product/media_acquire/acquire.h"
#include "serve/generation_service.h"

#include <httplib.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

namespace {

namespace media = infernix::product::media_acquire;
namespace fs    = std::filesystem;

int failures = 0;

void check(bool condition, const char* message) {
    if (condition) { return; }
    std::cerr << "FAIL: " << message << '\n';
    ++failures;
}

std::string to_text(const std::vector<std::uint8_t>& bytes) { return {bytes.begin(), bytes.end()}; }

// The bytes the source gives, or "<error: ...>".
std::string acquired(media::Source source, const media::Policy& policy) {
    try {
        return to_text(media::acquire_bytes(source, policy));
    } catch (const std::exception& error) { return std::string("<error: ") + error.what() + ">"; }
}

media::Source data(std::string value) {
    media::Source source;
    source.kind  = media::SourceKind::Data;
    source.value = std::move(value);
    return source;
}

std::uint32_t crc32(const std::string& text) {
    std::uint32_t crc = 0xFFFFFFFFU;
    for (const unsigned char byte : text) {
        crc ^= byte;
        for (int bit = 0; bit < 8; ++bit) { crc = (crc >> 1U) ^ (0xEDB88320U & (0U - (crc & 1U))); }
    }
    return ~crc;
}

// A gzip stream holding `text` in one stored deflate block.
std::string gzip_stored(const std::string& text) {
    std::string out = {'\x1f', '\x8b', '\x08', '\x00', '\x00', '\x00', '\x00', '\x00', '\x00', '\xff'};
    const auto size = static_cast<std::uint16_t>(text.size());
    out += '\x01';
    out += static_cast<char>(size & 0xFFU);
    out += static_cast<char>(size >> 8U);
    out += static_cast<char>(~size & 0xFFU);
    out += static_cast<char>((~size >> 8U) & 0xFFU);
    out += text;
    const std::uint32_t crc = crc32(text);
    for (int shift = 0; shift < 32; shift += 8) { out += static_cast<char>((crc >> shift) & 0xFFU); }
    for (int shift = 0; shift < 32; shift += 8) { out += static_cast<char>((text.size() >> shift) & 0xFFU); }
    return out;
}

void test_data_uris() {
    media::Policy policy;
    check(acquired(data("data:image/png;base64,QUJD"), policy) == "ABC", "a plain data URI was not read");
    // DR-982: the scheme and the base64 marker are case-insensitive.
    check(acquired(data("DATA:image/png;BASE64,QUJD"), policy) == "ABC", "an upper-case data URI was refused");
    // DR-388: a URI-encoded payload is decoded once (a literal '+' is not a space).
    check(acquired(data("data:image/png;base64,QQ%3D%3D"), policy) == "A", "a percent-encoded payload was refused");
    check(acquired(data("data:image/png;base64,Pz8%2B"), policy) == "??>", "an encoded plus was not decoded");
    check(acquired(data("data:image/png;base64,Pz8+"), policy) == "??>", "a literal plus was not kept");
    check(acquired(data("data:image/png;base64,QU%JD"), policy).starts_with("<error"), "a bad percent escape was accepted");
    // DR-770: a wrapped payload is judged by its decoded size, not by its line breaks.
    policy.max_bytes = 3;
    check(acquired(data("data:image/png;base64,QU\r\n  \r\nJD\r\n\r\n\r\n\r\n"), policy) == "ABC",
          "a wrapped data URI whose decoded bytes fit the limit was refused");
    {
        // Every length, whole and broken into lines, against a plain encoder; a wrong character at any place is refused.
        std::string bytes, line_ends[] = {"", "\r\n", "\n"};
        for (int i = 0; i < 200; ++i) { bytes.push_back(static_cast<char>(i * 37 + i / 7)); }
        const char* const letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        bool all = true, refused = true;
        for (std::size_t length = 0; length <= bytes.size(); ++length) {
            std::string coded;
            for (std::size_t i = 0; i < length; i += 3) {
                const auto byte = [&](std::size_t k) { return k < length ? static_cast<unsigned>(static_cast<unsigned char>(bytes[k])) : 0U; };
                const unsigned three = byte(i) << 16U | byte(i + 1) << 8U | byte(i + 2);
                for (unsigned k = 0; k < 4; ++k) { coded += i + k > length ? '=' : letters[three >> (18U - 6U * k) & 63U]; }
            }
            for (const std::string& end : line_ends) {
                std::string text;
                for (std::size_t i = 0; i < coded.size(); i += 13) { text += coded.substr(i, 13) + end; } // lines that split quads
                media::Policy wide = policy;
                wide.max_bytes = 1024;
                all            = all && (length == 0 || acquired(data("data:image/png;base64," + text), wide) == bytes.substr(0, length));
            }
            if (length > 3 && length % 9 == 0) {
                std::string wrong = coded;
                wrong[length % coded.size()] = '*';
                media::Policy wide = policy;
                wide.max_bytes = 1024;
                refused        = refused && acquired(data("data:image/png;base64," + wrong), wide).starts_with("<error");
            }
        }
        check(all, "a base64 text of some length or with line ends was read wrongly");
        check(refused, "a character that is not base64 was accepted");
    }
    check(acquired(data("data:image/png;base64,QUJDREVG"), policy).starts_with("<error"),
          "a data URI past the decoded byte limit was accepted");
}

// RX-760: the decoding passes over a large inline payload poll the request's cancellation as they go, so a client
// that left stops the work within about a mebibyte of it rather than after the whole decode.
void test_inline_cancellation() {
    const std::string payload(std::size_t{12} << 20, 'A');
    int polls = 0;
    media::Policy policy;
    policy.is_cancelled = [&polls] { return ++polls > 3; };
    check(acquired(data("data:image/png;base64," + payload), policy).find("cancelled") != std::string::npos,
          "a cancelled large inline payload was decoded to its end");
    // The cancel came after three polls, long before the 12 MiB were all passed over (the old code polled once
    // before and once after each stage, so it ran every pass to completion first).
    check(polls == 4, "the large payload's decode did not stop at the first poll that cancelled");
    polls = 0;
    media::Policy waiting;
    waiting.is_cancelled = [&polls] { ++polls; return false; };
    check(acquired(data("data:image/png;base64," + payload), waiting).size() == (payload.size() / 4) * 3,
          "a large inline payload that is not cancelled was not decoded whole");
    check(polls >= 20, "the decode of a large inline payload did not poll as it went");
}

void test_paths() {
    const fs::path root = fs::temp_directory_path() /
                          ("infernix-media-acquire-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(root / "inside");
    { std::ofstream(root / "inside" / "..preview.png", std::ios::binary) << "dots"; }
    { std::ofstream(root / "outside.png", std::ios::binary) << "out"; }
    media::Policy policy;
    policy.media_root = root / "inside";
    media::Source source;
    source.kind  = media::SourceKind::Path;
    source.value = (root / "inside" / "..preview.png").string();
    // DR-537: a file name that begins with two dots is a name, not a way out of the root.
    check(acquired(source, policy) == "dots", "a file named ..preview.png under the media root was refused");
    source.value = (root / "inside" / ".." / "outside.png").string();
    check(acquired(source, policy).starts_with("<error"), "a path out of the media root was read");
    // RX-1316: a file of several read pieces is checked for cancellation between them, and still read whole.
    {
        std::string large(20U << 20U, '\0');
        for (std::size_t i = 0; i < large.size(); ++i) { large[i] = static_cast<char>(i * 131U); }
        { std::ofstream(root / "inside" / "large.bin", std::ios::binary) << large; }
        int checks = 0;
        media::Policy counted;
        counted.is_cancelled = [&checks] {
            ++checks;
            return false;
        };
        source.value = (root / "inside" / "large.bin").string();
        const auto bytes = media::acquire_bytes(source, counted);
        check(bytes.size() == large.size() && std::equal(bytes.begin(), bytes.end(), large.begin(),
                                                         [](std::uint8_t b, char c) { return b == static_cast<std::uint8_t>(c); }),
              "a large local file was not read whole");
        check(checks >= 5, "a large local file's read was not checked for cancellation between its pieces");
        int calls = 0;
        media::Policy cancelled;
        cancelled.is_cancelled = [&calls] { return ++calls >= 3; }; // after the size check: during the read
        bool stopped = false;
        try {
            (void)media::acquire_bytes(source, cancelled);
        } catch (const media::Error& error) { stopped = error.kind() == media::ErrorKind::Cancelled; }
        check(stopped && calls == 3, "a cancellation during the read did not stop it at the next piece");
    }
    std::error_code ignored;
    fs::remove_all(root, ignored);
}

void test_http() {
    httplib::Server server;
    int port = 0;
    server.Get("/ok", [](const httplib::Request&, httplib::Response& res) { res.set_content("hello", "application/octet-stream"); });
    server.Get("/redirect", [&port](const httplib::Request&, httplib::Response& res) {
        res.status = 302;
        res.set_header("Location", "http://127.0.0.1:" + std::to_string(port) + "/ok");
        res.set_content(std::string(64U << 10U, 'x'), "text/html");
    });
    server.Get("/gzip", [](const httplib::Request&, httplib::Response& res) {
        res.set_header("Content-Encoding", "gzip");
        res.set_content(gzip_stored("PNGDATA"), "application/octet-stream");
    });
    port = server.bind_to_any_port("127.0.0.1");
    check(port > 0, "the loopback server did not bind");
    if (port <= 0) { return; }
    std::thread listener([&server] { server.listen_after_bind(); });
    server.wait_until_ready();

    media::Policy policy;
    policy.max_bytes             = 16;
    policy.allow_private_network = true;
    media::Source source;
    source.kind = media::SourceKind::Url;
    const std::string base = "http://127.0.0.1:" + std::to_string(port);
    source.value           = base + "/ok";
    check(acquired(source, policy) == "hello", "a small response was not read");
    // DR-614: a redirect's own body is not the attachment and does not spend its byte limit.
    source.value = base + "/redirect";
    { const std::string got = acquired(source, policy); check(got == "hello", "a long redirect body used up the byte limit"); if (got != "hello") { std::cerr << got << "\n"; } }
    // DR-742: a content-encoded response is decoded.
    source.value = base + "/gzip";
    { const std::string got = acquired(source, policy); check(got == "PNGDATA", "a gzip-encoded response was returned encoded"); if (got != "PNGDATA") { std::cerr << got.substr(0, 80) << "\n"; } }
    // An upper-case URL scheme is the same URL.
    source.value = "HTTP://127.0.0.1:" + std::to_string(port) + "/ok";
    check(acquired(source, policy) == "hello", "an upper-case URL scheme was refused");

    server.stop();
    listener.join();
}

// Whether `localhost` resolves to an IPv6 address too. Ubuntu's hosts file, for one, gives ::1 the name ip6-localhost alone.
bool localhost_has_ipv6() {
    addrinfo hints{};
    hints.ai_family   = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo* found   = nullptr;
    if (getaddrinfo("localhost", nullptr, &hints, &found) != 0) { return false; }
    bool ipv6 = false;
    for (const addrinfo* at = found; at != nullptr; at = at->ai_next) { ipv6 = ipv6 || at->ai_family == AF_INET6; }
    freeaddrinfo(found);
    return ipv6;
}

// RX-707: a host with several allowed addresses is reached through one that answers. `localhost` resolves to
// 127.0.0.1 and ::1; the server listens on ::1 alone, so the IPv4 address, tried first, refuses the connection.
void test_http_failover() {
    if (!localhost_has_ipv6()) {
        std::cout << "skip: localhost has no IPv6 address here\n";
        return;
    }
    httplib::Server server;
    server.Get("/ok", [](const httplib::Request&, httplib::Response& res) { res.set_content("hello", "application/octet-stream"); });
    const int port = server.bind_to_any_port("::1");
    if (port <= 0) {
        std::cout << "skip: no IPv6 loopback to listen on\n";
        return;
    }
    std::thread listener([&server] { server.listen_after_bind(); });
    server.wait_until_ready();
    media::Policy policy;
    policy.max_bytes             = 16;
    policy.allow_private_network = true;
    media::Source source;
    source.kind  = media::SourceKind::Url;
    source.value = "http://localhost:" + std::to_string(port) + "/ok";
    std::string got;
    try {
        got = acquired(source, policy);
    } catch (const std::exception& error) { got = std::string("threw: ") + error.what(); }
    const std::string what = "RX-707: an unreachable first address was not followed by the next allowed one (" + got + ")";
    check(got == "hello", what.c_str());
    server.stop();
    listener.join();
}

// IC-D43: a URL that holds an IPv6 address instead of a name. glibc's getaddrinfo takes no brackets, so on Linux such a
// URL ended with "failed to resolve media URL host" (Windows takes them).
void test_ipv6_literal() {
    media::Policy policy;
    policy.max_bytes = 16;
    media::Source source;
    source.kind = media::SourceKind::Url;
    // The private-address check covers these addresses, an IPv4 one in IPv6 form included. Needs no IPv6 network.
    // And in the forms that carry one through a translator or a tunnel: NAT64, 6to4, Teredo, the old site-local range.
    for (const char* host : {"[::1]", "[fe80::1]", "[fd00::1]", "[::ffff:127.0.0.1]", "[::127.0.0.1]", "[64:ff9b::7f00:1]", "[64:ff9b:1::1]",
                             "[2002:c0a8:101::1]", "[2001::1]", "[fec0::1]", "[100::1]"}) {
        source.value          = std::string("http://") + host + ":9/ok";
        const std::string got = acquired(source, policy);
        const std::string what = std::string("the private address ") + host + " was not refused as one: " + got;
        check(got == "<error: media URL resolves only to disallowed network addresses>", what.c_str());
    }

    httplib::Server server;
    int port = 0;
    server.Get("/ok", [](const httplib::Request&, httplib::Response& res) { res.set_content("hello", "application/octet-stream"); });
    server.Get("/redirect", [&port](const httplib::Request&, httplib::Response& res) {
        res.status = 302;
        res.set_header("Location", "http://[::1]:" + std::to_string(port) + "/ok");
    });
    port = server.bind_to_any_port("::1");
    if (port <= 0) {
        std::cout << "skip: no IPv6 loopback to listen on\n";
        return;
    }
    std::thread listener([&server] { server.listen_after_bind(); });
    server.wait_until_ready();
    policy.allow_private_network = true;
    for (const char* path : {"/ok", "/redirect"}) {
        source.value           = "http://[::1]:" + std::to_string(port) + path;
        const std::string got  = acquired(source, policy);
        const std::string what = std::string("a URL with an IPv6 address was not fetched from ") + path + ": " + got;
        check(got == "hello", what.c_str());
    }
    server.stop();
    listener.join();
}

// --remote-media off (IC-D325): a request's URL is refused before anything is resolved or sent; inline data is read.
void test_remote_media_option() {
    infernix::serve::ServeOptions options;
    check(infernix::serve::request_media_policy(options).allow_remote, "remote media are off by default");
    options.remote_media     = false;
    const media::Policy off  = infernix::serve::request_media_policy(options);
    media::Source url;
    url.kind  = media::SourceKind::Url;
    url.value = "http://93.184.216.34/picture.png";
    check(acquired(url, off).find("remote media URLs are disabled") != std::string::npos, "a URL was fetched with remote media off");
    check(acquired(data("data:image/png;base64,QUJD"), off) == "ABC", "inline data was refused with remote media off");
}

} // namespace

int main() {
    test_remote_media_option();
    test_data_uris();
    test_inline_cancellation();
    test_paths();
    test_http();
    test_http_failover();
    test_ipv6_literal();
    if (failures != 0) { return 1; }
    std::cout << "ok\n";
    return 0;
}
