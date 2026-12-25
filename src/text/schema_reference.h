#pragma once

#include <optional>
#include <string>
#include <string_view>

namespace infernix::text {

// The deepest a schema may nest, counting each subschema and each reference on the way to it once. The composition and the
// vendor converter call themselves at every such step, up to 2.5 KB of stack each, on a thread that may have 1 MiB (IC-D271).
constexpr std::size_t kMaxSchemaLevels = 256;

// The JSON Pointer of a local "$ref" fragment ("#/a%20b" gives "/a b"): the URI fragment's UTF-8 percent-encoding
// (RFC 6901 section 6) decoded once, before the pointer's own "~0" and "~1" escapes are read. Empty when an escape is
// malformed ("%" not followed by two hexadecimal digits).
[[nodiscard]] inline std::optional<std::string> decode_reference_pointer(std::string_view fragment) {
    const auto hex = [](char c) {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    std::string decoded;
    decoded.reserve(fragment.size());
    for (std::size_t i = 0; i < fragment.size(); ++i) {
        if (fragment[i] != '%') {
            decoded.push_back(fragment[i]);
            continue;
        }
        if (i + 2 >= fragment.size()) { return std::nullopt; }
        const int high = hex(fragment[i + 1]);
        const int low  = hex(fragment[i + 2]);
        if (high < 0 || low < 0) { return std::nullopt; }
        decoded.push_back(static_cast<char>(high * 16 + low));
        i += 2;
    }
    return decoded;
}

} // namespace infernix::text
