#include "product/media_acquire/acquire.h"

#include <curl/curl.h>

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <netdb.h>
#include <sys/socket.h>
#endif

#include <algorithm>
#include <array>
#include <cstddef>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <initializer_list>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace infernix::product::media_acquire {
namespace {

using Clock = std::chrono::steady_clock;

void check_control(const Policy& policy) {
    if (policy.is_cancelled && policy.is_cancelled()) {
        throw Error(ErrorKind::Cancelled, "media acquisition was cancelled");
    }
    if (policy.deadline != Clock::time_point{} && Clock::now() >= policy.deadline) {
        throw Error(ErrorKind::DeadlineExceeded, "media acquisition exceeded request deadline");
    }
}

long bounded_timeout_ms(const Policy& policy, int configured) {
    if (policy.deadline == Clock::time_point{}) { return configured; }
    check_control(policy);
    const auto remaining =
        std::chrono::duration_cast<std::chrono::milliseconds>(policy.deadline - Clock::now())
            .count();
    return std::min<long>(configured, std::max<std::int64_t>(1, remaining));
}

bool starts_with_ignore_case(std::string_view text, std::string_view prefix) {
    if (text.size() < prefix.size()) { return false; }
    for (std::size_t i = 0; i < prefix.size(); ++i) {
        const auto lower = [](char c) { return c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c; };
        if (lower(text[i]) != lower(prefix[i])) { return false; }
    }
    return true;
}

// The decoding passes over an inline payload poll the request's control every this many characters (RX-760): a large
// attachment whose client has gone must not keep a worker through its whole decode.
constexpr std::size_t kInlinePollMask = (1ULL << 20) - 1;

// One round of RFC 3986 percent-decoding (a literal '+' stays '+').
std::string percent_decode(std::string_view text, const Policy& policy) {
    std::string out;
    out.reserve(text.size());
    const auto hex = [](char c) {
        if (c >= '0' && c <= '9') { return c - '0'; }
        if (c >= 'a' && c <= 'f') { return c - 'a' + 10; }
        if (c >= 'A' && c <= 'F') { return c - 'A' + 10; }
        return -1;
    };
    for (std::size_t i = 0; i < text.size(); ++i) {
        if ((i & kInlinePollMask) == 0 && i != 0) { check_control(policy); }
        if (text[i] != '%') {
            out += text[i];
            continue;
        }
        if (i + 2 >= text.size()) { throw std::invalid_argument("malformed percent escape in media data"); }
        const int high = hex(text[i + 1]);
        const int low  = hex(text[i + 2]);
        if (high < 0 || low < 0) { throw std::invalid_argument("malformed percent escape in media data"); }
        out += static_cast<char>(high * 16 + low);
        i += 2;
    }
    return out;
}

std::vector<std::uint8_t> decode_base64(std::string_view text, const Policy& policy) {
    static constexpr std::array<std::int8_t, 256> table = [] {
        std::array<std::int8_t, 256> out{};
        out.fill(-1);
        for (int i = 0; i < 26; ++i) {
            out[static_cast<std::size_t>('A' + i)] = static_cast<std::int8_t>(i);
            out[static_cast<std::size_t>('a' + i)] = static_cast<std::int8_t>(26 + i);
        }
        for (int i = 0; i < 10; ++i) {
            out[static_cast<std::size_t>('0' + i)] = static_cast<std::int8_t>(52 + i);
        }
        out[static_cast<std::size_t>('+')] = 62;
        out[static_cast<std::size_t>('/')] = 63;
        return out;
    }();

    // Four characters at a time, as an agent sends megabytes of pictures again on every turn: each place's table holds the
    // character's six bits where they belong in the three bytes, and a bit above them for a character that is none.
    static constexpr std::uint32_t kNone = 1U << 24U;
    static constexpr auto places         = [] {
        std::array<std::array<std::uint32_t, 256>, 4> out{};
        for (std::size_t place = 0; place < 4; ++place) {
            for (std::size_t c = 0; c < 256; ++c) {
                out[place][c] = table[c] < 0 ? kNone : static_cast<std::uint32_t>(table[c]) << (18U - 6U * place);
            }
        }
        return out;
    }();

    std::vector<std::uint8_t> out(text.size() / 4 * 3 + 3);
    std::uint8_t* to   = out.data();
    std::uint32_t bits = 0;
    int count          = 0;
    bool padded        = false;
    const auto* at     = reinterpret_cast<const unsigned char*>(text.data());
    const auto* end    = at + text.size();
    const auto* poll   = at;
    while (at != end) {
        if (at >= poll) {
            check_control(policy);
            poll = at + std::min<std::size_t>(static_cast<std::size_t>(end - at), kInlinePollMask + 1);
        }
        if (count == 0 && !padded) { // whole quads, up to the next character that is not one of the 64
            const unsigned char* const pause = at + std::min<std::size_t>(static_cast<std::size_t>(end - at), kInlinePollMask + 1) / 4 * 4;
            for (; at != pause; at += 4, to += 3) {
                const std::uint32_t three = places[0][at[0]] | places[1][at[1]] | places[2][at[2]] | places[3][at[3]];
                if (three >= kNone) { break; }
                to[0] = static_cast<std::uint8_t>(three >> 16U);
                to[1] = static_cast<std::uint8_t>(three >> 8U);
                to[2] = static_cast<std::uint8_t>(three);
            }
            if (at == end) { break; }
            if (at >= poll) { continue; }
        }
        const unsigned char c = *at++; // a line break, the padding, or a quad that one of them splits
        if (c == '=') {
            padded = true;
            continue;
        }
        if (c == ' ' || c == '\n' || c == '\r' || c == '\t') { continue; }
        if (padded || table[c] < 0) { throw std::invalid_argument("malformed base64 media data"); }
        bits = (bits << 6U) | static_cast<std::uint32_t>(table[c]);
        count += 6;
        if (count >= 8) {
            count -= 8;
            *to++ = static_cast<std::uint8_t>((bits >> count) & 0xffU);
        }
    }
    if (count >= 6) { throw std::invalid_argument("malformed base64 media padding"); }
    out.resize(static_cast<std::size_t>(to - out.data()));
    return out;
}

bool private_ipv4(std::uint32_t address) {
    const std::uint32_t a = ntohl(address);
    return (a >> 24U) == 0 || (a >> 24U) == 10 || (a >> 24U) == 127 || (a >> 16U) == 0xa9fe ||
           (a >> 20U) == 0xac1 || (a >> 16U) == 0xc0a8 || (a >> 22U) == 0x0191 ||
           (a >> 17U) == 0x6309 || (a >> 24U) >= 224;
}

bool private_address(const sockaddr* address) {
    if (address->sa_family == AF_INET) {
        return private_ipv4(reinterpret_cast<const sockaddr_in*>(address)->sin_addr.s_addr);
    }
    if (address->sa_family != AF_INET6) { return true; }
    const in6_addr& a = reinterpret_cast<const sockaddr_in6*>(address)->sin6_addr;
    if (IN6_IS_ADDR_UNSPECIFIED(&a) || IN6_IS_ADDR_LOOPBACK(&a) || IN6_IS_ADDR_LINKLOCAL(&a) ||
        IN6_IS_ADDR_MULTICAST(&a) || (a.s6_addr[0] & 0xfeU) == 0xfcU) {
        return true;
    }
    const auto embedded = [&](std::size_t at) { // an IPv4 address inside
        std::uint32_t v4 = 0;
        std::memcpy(&v4, &a.s6_addr[at], sizeof(v4));
        return private_ipv4(v4);
    };
    const auto begins = [&](std::initializer_list<std::uint8_t> prefix) { return std::equal(prefix.begin(), prefix.end(), a.s6_addr); };
    if (IN6_IS_ADDR_V4MAPPED(&a) || begins({0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0})) { return embedded(12); } // ::/96 is the old form
    if (begins({0x00, 0x64, 0xff, 0x9b, 0x00, 0x01})) { return true; }                                     // a network's own NAT64
    if (begins({0x00, 0x64, 0xff, 0x9b, 0, 0, 0, 0, 0, 0, 0, 0})) { return embedded(12); }                 // NAT64
    if (begins({0x20, 0x02})) { return embedded(2); }                                                      // 6to4
    return begins({0x20, 0x01, 0x00, 0x00}) || begins({0x01, 0x00, 0, 0, 0, 0, 0, 0}) ||                   // Teredo, discard-only
           (a.s6_addr[0] == 0xfe && (a.s6_addr[1] & 0xc0U) == 0xc0U);                                      // site-local
}

struct UrlParts {
    std::string scheme;
    std::string host; // an IPv6 address without the URL's brackets
    std::string port;
    bool ipv6_literal = false;
};

std::string curlu_part(CURLU* url, CURLUPart part, unsigned flags = 0) {
    char* raw            = nullptr;
    const CURLUcode code = curl_url_get(url, part, &raw, flags);
    if (code != CURLUE_OK || raw == nullptr) { return {}; }
    std::string out(raw);
    curl_free(raw);
    return out;
}

UrlParts parse_url(std::string_view value) {
    std::unique_ptr<CURLU, decltype(&curl_url_cleanup)> url(curl_url(), curl_url_cleanup);
    if (!url ||
        curl_url_set(url.get(), CURLUPART_URL, std::string(value).c_str(), 0) != CURLUE_OK) {
        throw std::invalid_argument("invalid media URL");
    }
    UrlParts out;
    out.scheme             = curlu_part(url.get(), CURLUPART_SCHEME);
    out.host               = curlu_part(url.get(), CURLUPART_HOST);
    out.port               = curlu_part(url.get(), CURLUPART_PORT, CURLU_DEFAULT_PORT);
    const std::string user = curlu_part(url.get(), CURLUPART_USER);
    if ((out.scheme != "http" && out.scheme != "https") || out.host.empty() || out.port.empty() ||
        !user.empty()) {
        throw std::invalid_argument("media URL must be credential-free HTTP(S)");
    }
    // libcurl gives an IPv6 address in the URL's brackets, which glibc's getaddrinfo does not take (IC-D43).
    if (out.host.size() > 2 && out.host.front() == '[' && out.host.back() == ']') {
        out.host         = out.host.substr(1, out.host.size() - 2);
        out.ipv6_literal = true;
    }
    return out;
}

// Every address the host resolves to that the policy allows, IPv4 first, each once (RX-707: a host with several
// endpoints is reached through any healthy one of them, all checked here).
std::vector<std::string> resolve_public(const UrlParts& url, const Policy& policy) {
    const bool allow_private = policy.allow_private_network;
#ifdef _WIN32
    static std::once_flag winsock_init;
    std::call_once(winsock_init, [] {
        WSADATA data{};
        const int result = ::WSAStartup(MAKEWORD(2, 2), &data);
        if (result != 0) {
            throw Error(ErrorKind::RemoteUnavailable,
                        "failed to initialize Winsock: " + std::to_string(result));
        }
    });
#endif
    // getaddrinfo cannot be interrupted: it runs on its own thread while this one waits in short slices, so a
    // cancelled request or an exhausted deadline is noticed within one slice. An abandoned lookup frees its own
    // result when it ends.
    struct Lookup {
        std::mutex mutex;
        std::condition_variable ready;
        bool done      = false;
        bool abandoned = false;
        int rc         = 0;
        addrinfo* raw  = nullptr;
    };
    const auto lookup = std::make_shared<Lookup>();
    std::thread([lookup, host = url.host, port = url.port, numeric = url.ipv6_literal] {
        addrinfo hints{};
        hints.ai_flags    = numeric ? AI_NUMERICHOST : 0;
        hints.ai_family   = AF_UNSPEC;
        hints.ai_socktype = SOCK_STREAM;
        addrinfo* found   = nullptr;
        const int result  = getaddrinfo(host.c_str(), port.c_str(), &hints, &found);
        std::lock_guard lock(lookup->mutex);
        lookup->rc  = result;
        lookup->raw = found;
        lookup->done = true;
        if (lookup->abandoned && found != nullptr) {
            freeaddrinfo(found);
            lookup->raw = nullptr;
        }
        lookup->ready.notify_all();
    }).detach();
    {
        std::unique_lock lock(lookup->mutex);
        while (!lookup->done) {
            lookup->ready.wait_for(lock, std::chrono::milliseconds(50));
            if (lookup->done) { break; }
            try {
                check_control(policy);
            } catch (...) {
                lookup->abandoned = true;
                throw;
            }
        }
    }
    addrinfo* raw = lookup->raw;
    lookup->raw   = nullptr;
    const int rc  = lookup->rc;
    if (rc != 0) {
        throw Error(ErrorKind::RemoteUnavailable,
#ifdef _WIN32
                    "failed to resolve media URL host: " + std::to_string(rc));
#else
                    "failed to resolve media URL host: " + std::string(gai_strerror(rc)));
#endif
    }
    std::unique_ptr<addrinfo, decltype(&freeaddrinfo)> addresses(raw, freeaddrinfo);
    std::vector<std::string> v4, v6;
    for (const addrinfo* it = raw; it != nullptr; it = it->ai_next) {
        if (it->ai_family != AF_INET && it->ai_family != AF_INET6) { continue; }
        if (!allow_private && private_address(it->ai_addr)) { continue; }
        std::array<char, INET6_ADDRSTRLEN> text{};
        const void* bytes =
            it->ai_family == AF_INET
                ? static_cast<const void*>(
                      &reinterpret_cast<const sockaddr_in*>(it->ai_addr)->sin_addr)
                : static_cast<const void*>(
                      &reinterpret_cast<const sockaddr_in6*>(it->ai_addr)->sin6_addr);
        if (inet_ntop(it->ai_family, bytes, text.data(), text.size()) != nullptr) {
            auto& family = it->ai_family == AF_INET ? v4 : v6;
            if (std::find(family.begin(), family.end(), text.data()) == family.end()) { family.emplace_back(text.data()); }
        }
    }
    if (v4.empty() && v6.empty()) {
        throw std::invalid_argument("media URL resolves only to disallowed network addresses");
    }
    v4.insert(v4.end(), v6.begin(), v6.end());
    return v4;
}

constexpr std::size_t kMaximumIgnoredBodyBytes = 4U << 20;

// One transfer's state shared with libcurl's C callbacks. Only a 2xx response's body is the media: a redirect's or
// an error's body is dropped (the status and Location are what the caller needs) and never counts against the byte
// limit, and an exception from the buffer's allocation is kept for the caller instead of crossing libcurl.
struct Transfer {
    const Policy* policy = nullptr;
    CURL* curl           = nullptr;
    std::vector<std::uint8_t> bytes;
    std::size_t limit    = 0;
    std::size_t ignored_bytes = 0;
    bool body_ignored    = false; // a redirect's or error's body ran past kMaximumIgnoredBodyBytes
    bool too_large       = false;
    bool allocation_failed = false;

    [[nodiscard]] bool success_status() const {
        long status = 0;
        curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &status);
        return status >= 200 && status < 300;
    }
};

int curl_progress(void* opaque, curl_off_t, curl_off_t, curl_off_t, curl_off_t) noexcept {
    const auto& policy = *static_cast<Transfer*>(opaque)->policy;
    try {
        return (policy.is_cancelled && policy.is_cancelled()) ||
                       (policy.deadline != Clock::time_point{} && Clock::now() >= policy.deadline)
                   ? 1
                   : 0;
    } catch (...) { return 1; }
}

std::size_t curl_write(char* data, std::size_t size, std::size_t count, void* opaque) noexcept {
    auto& out = *static_cast<Transfer*>(opaque);
    if (size != 0 && count > std::numeric_limits<std::size_t>::max() / size) { return 0; }
    const std::size_t amount = size * count;
    if (!out.success_status()) {
        // The body of a redirect or an error is read and dropped (the transfer must finish for the redirect's
        // Location to be known), up to a bound that keeps a runaway response from holding the request.
        out.ignored_bytes += amount;
        if (out.ignored_bytes > kMaximumIgnoredBodyBytes) {
            out.body_ignored = true;
            return 0;
        }
        return amount;
    }
    if (amount > out.limit - std::min(out.limit, out.bytes.size())) {
        out.too_large = true;
        return 0;
    }
    try {
        out.bytes.insert(out.bytes.end(), reinterpret_cast<std::uint8_t*>(data),
                         reinterpret_cast<std::uint8_t*>(data) + amount);
    } catch (...) {
        out.allocation_failed = true;
        return 0;
    }
    return amount;
}

std::vector<std::uint8_t> fetch_url(std::string url, const Policy& policy) {
    if (!policy.allow_remote) { throw std::invalid_argument("remote media URLs are disabled"); }
    static std::once_flag init;
    std::call_once(init, [] {
        if (curl_global_init(CURL_GLOBAL_DEFAULT) != CURLE_OK) {
            throw std::runtime_error("failed to initialize libcurl");
        }
    });

    for (int redirect = 0; redirect <= policy.max_redirects; ++redirect) {
        check_control(policy);
        const UrlParts parts = parse_url(url);
        const std::vector<std::string> ips = resolve_public(parts, policy);
        check_control(policy);
        // libcurl connects to these addresses only, trying the next when one cannot be reached, within the transfer's
        // own connect and total limits. A URL that holds an IPv6 address names no host to pin: libcurl connects to
        // that address, which resolve_public checked, and a libcurl before 8.13 takes no such host in this list.
        std::unique_ptr<curl_slist, decltype(&curl_slist_free_all)> resolve_list(nullptr, curl_slist_free_all);
        if (!parts.ipv6_literal) {
            std::string resolve = parts.host + ":" + parts.port + ":";
            for (std::size_t i = 0; i < ips.size(); ++i) {
                if (i != 0) { resolve += ","; }
                resolve += ips[i].find(':') == std::string::npos ? ips[i] : "[" + ips[i] + "]";
            }
            resolve_list.reset(curl_slist_append(nullptr, resolve.c_str()));
            if (!resolve_list) { throw std::bad_alloc(); }
        }
        std::unique_ptr<CURL, decltype(&curl_easy_cleanup)> curl(curl_easy_init(),
                                                                 curl_easy_cleanup);
        if (!curl) { throw std::runtime_error("failed to create libcurl handle"); }
        Transfer transfer;
        transfer.policy = &policy;
        transfer.curl   = curl.get();
        transfer.limit  = policy.max_bytes;
        curl_easy_setopt(curl.get(), CURLOPT_URL, url.c_str());
        curl_easy_setopt(curl.get(), CURLOPT_PROTOCOLS_STR, "http,https");
        curl_easy_setopt(curl.get(), CURLOPT_REDIR_PROTOCOLS_STR, "http,https");
        curl_easy_setopt(curl.get(), CURLOPT_FOLLOWLOCATION, 0L);
        curl_easy_setopt(curl.get(), CURLOPT_CONNECTTIMEOUT_MS,
                         bounded_timeout_ms(policy, policy.connect_timeout_ms));
        curl_easy_setopt(curl.get(), CURLOPT_TIMEOUT_MS,
                         bounded_timeout_ms(policy, policy.timeout_ms));
        curl_easy_setopt(curl.get(), CURLOPT_NOSIGNAL, 1L);
        curl_easy_setopt(curl.get(), CURLOPT_SSL_VERIFYPEER, 1L);
        curl_easy_setopt(curl.get(), CURLOPT_SSL_VERIFYHOST, 2L);
        curl_easy_setopt(curl.get(), CURLOPT_PROXY, "");
        if (resolve_list) { curl_easy_setopt(curl.get(), CURLOPT_RESOLVE, resolve_list.get()); }
        curl_easy_setopt(curl.get(), CURLOPT_WRITEFUNCTION, curl_write);
        curl_easy_setopt(curl.get(), CURLOPT_WRITEDATA, &transfer);
        curl_easy_setopt(curl.get(), CURLOPT_NOPROGRESS, 0L);
        curl_easy_setopt(curl.get(), CURLOPT_XFERINFOFUNCTION, curl_progress);
        curl_easy_setopt(curl.get(), CURLOPT_XFERINFODATA, &transfer);
        // A gzip, deflate or brotli response is decoded, so the bytes (and the limit) are the media's own.
        curl_easy_setopt(curl.get(), CURLOPT_ACCEPT_ENCODING, "");
        curl_easy_setopt(curl.get(), CURLOPT_USERAGENT, "infernix/vision");
        const CURLcode code = curl_easy_perform(curl.get());
        if (transfer.allocation_failed) { throw std::bad_alloc(); }
        if (code == CURLE_WRITE_ERROR && transfer.body_ignored) {
            throw Error(ErrorKind::RemoteUnavailable, "media URL returned an oversized HTTP error or redirect body");
        }
        if (code != CURLE_OK) {
            check_control(policy);
            if (code == CURLE_OPERATION_TIMEDOUT) {
                throw Error(ErrorKind::RemoteTimeout,
                            "media URL fetch timed out: " + std::string(curl_easy_strerror(code)));
            }
            if (transfer.too_large || code == CURLE_FILESIZE_EXCEEDED || code == CURLE_WRITE_ERROR) {
                throw Error(ErrorKind::BudgetExceeded, "media URL exceeds byte limit");
            }
            throw Error(ErrorKind::RemoteUnavailable,
                        "failed to fetch media URL: " + std::string(curl_easy_strerror(code)));
        }
        long status = 0;
        curl_easy_getinfo(curl.get(), CURLINFO_RESPONSE_CODE, &status);
        if (status >= 200 && status < 300) {
            check_control(policy);
            return transfer.bytes;
        }
        if (status < 300 || status >= 400 || redirect == policy.max_redirects) {
            throw Error(ErrorKind::RemoteUnavailable,
                        "media URL returned HTTP " + std::to_string(status));
        }
        char* next = nullptr;
        curl_easy_getinfo(curl.get(), CURLINFO_REDIRECT_URL, &next);
        if (next == nullptr || *next == '\0') {
            throw Error(ErrorKind::RemoteUnavailable, "media URL redirect has no location");
        }
        url = next;
    }
    throw Error(ErrorKind::RemoteUnavailable, "too many media URL redirects");
}

std::vector<std::uint8_t> read_path(const Source& source, const Policy& policy) {
    check_control(policy);
    std::error_code ec;
    // The text is UTF-8 (a JSON string): a native path is made from it explicitly, not from the ANSI code page.
    const std::filesystem::path given{std::u8string(source.value.begin(), source.value.end())};
    std::filesystem::path path = std::filesystem::weakly_canonical(given, ec);
    if (ec || !std::filesystem::is_regular_file(path, ec)) {
        throw std::invalid_argument("media path is not a regular file: " + source.value);
    }
    if (!policy.media_root.empty()) {
        const std::filesystem::path root = std::filesystem::weakly_canonical(policy.media_root, ec);
        const auto relative              = std::filesystem::relative(path, root, ec);
        // Outside the root when the way there starts with a ".." component ("..preview.png" is a file name).
        if (ec || relative.empty() || *relative.begin() == "..") {
            throw std::invalid_argument("media path is outside configured media root");
        }
    }
    const std::uintmax_t size = std::filesystem::file_size(path, ec);
    check_control(policy);
    if (ec) { throw std::invalid_argument("failed to inspect media file: " + source.value); }
    if (size > policy.max_bytes) {
        throw Error(ErrorKind::BudgetExceeded, "media file exceeds byte limit");
    }

    std::ifstream stream(path, std::ios::binary);
    if (!stream) { throw std::invalid_argument("failed to open media path: " + path.string()); }
    stream.seekg(0, std::ios::end);
    const std::streamoff end = stream.tellg();
    if (end < 0 || static_cast<std::uintmax_t>(end) > policy.max_bytes) {
        throw Error(ErrorKind::BudgetExceeded, "media file exceeds byte limit");
    }
    stream.seekg(0, std::ios::beg);
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(end));
    // In pieces, each followed by the cancellation and deadline check: a large video on a slow disk no longer holds
    // the worker and its buffer past a cancellation for the whole read (RX-1316). One piece may still block.
    constexpr std::size_t kPiece = std::size_t{8} << 20U;
    for (std::size_t at = 0; at < bytes.size(); at += kPiece) {
        const std::size_t piece = std::min(kPiece, bytes.size() - at);
        stream.read(reinterpret_cast<char*>(bytes.data() + at), static_cast<std::streamsize>(piece));
        if (!stream) { throw std::invalid_argument("failed to read media path: " + path.string()); }
        check_control(policy);
    }
    check_control(policy);
    return bytes;
}

} // namespace

std::vector<std::uint8_t> acquire_bytes(const Source& source, const Policy& policy) {
    if (policy.max_bytes == 0) { throw std::invalid_argument("media byte limit must be positive"); }
    check_control(policy);
    if (source.kind == SourceKind::Bytes) {
        if (source.bytes.empty()) { throw std::invalid_argument("media source is empty"); }
        if (source.bytes.size() > policy.max_bytes) {
            throw Error(ErrorKind::BudgetExceeded, "media bytes exceed byte limit");
        }
        std::vector<std::uint8_t> bytes = source.bytes;
        check_control(policy);
        return bytes;
    }
    if (source.value.empty()) { throw std::invalid_argument("media source is empty"); }

    if (source.kind == SourceKind::Url) {
        std::vector<std::uint8_t> bytes = fetch_url(source.value, policy);
        if (bytes.empty()) { throw std::invalid_argument("media source contains no data"); }
        return bytes;
    }
    if (source.kind == SourceKind::Data) {
        const std::size_t comma = source.value.find(',');
        // The scheme and the base64 marker are case-insensitive (RFC 3986, RFC 2397); the payload is not.
        std::string header = source.value.substr(0, comma == std::string::npos ? 0 : comma);
        std::transform(header.begin(), header.end(), header.begin(),
                       [](char c) { return c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c; });
        if (!starts_with_ignore_case(source.value, "data:") || comma == std::string::npos ||
            header.find(";base64") == std::string::npos) {
            throw std::invalid_argument("media data source must be a base64 data URI");
        }
        // A URI-encoded payload (%2B, %3D) is decoded once; the size gate counts the base64 characters that
        // carry data, not the line breaks a wrapped payload carries, so the decoded byte limit alone decides.
        std::string unescaped;
        std::string_view payload = std::string_view(source.value).substr(comma + 1);
        if (payload.find('%') != std::string_view::npos) {
            unescaped = percent_decode(payload, policy);
            payload   = unescaped;
        }
        std::size_t significant = 0;
        for (std::size_t begin = 0; begin < payload.size(); begin += kInlinePollMask + 1) {
            check_control(policy);
            const std::string_view slice = payload.substr(begin, kInlinePollMask + 1);
            significant += static_cast<std::size_t>(std::count_if(slice.begin(), slice.end(), [](char c) {
                return c != ' ' && c != '\n' && c != '\r' && c != '\t' && c != '=';
            }));
        }
        if (significant > (policy.max_bytes / 3 + 1) * 4) {
            throw Error(ErrorKind::BudgetExceeded, "media data exceeds byte limit");
        }
        std::vector<std::uint8_t> bytes = decode_base64(payload, policy);
        check_control(policy);
        if (bytes.size() > policy.max_bytes) {
            throw Error(ErrorKind::BudgetExceeded, "media data exceeds byte limit");
        }
        if (bytes.empty()) { throw std::invalid_argument("media source contains no data"); }
        return bytes;
    }
    return read_path(source, policy);
}

} // namespace infernix::product::media_acquire
