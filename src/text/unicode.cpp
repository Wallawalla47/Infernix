#include "text/unicode.h"

#include <utf8proc/utf8proc.h>

#include <cstdlib>
#include <memory>
#include <stdexcept>

namespace infernix::text::unicode_internal {
namespace {

bool is_ascii_whitespace(std::int32_t codepoint) noexcept {
    return codepoint == ' ' || codepoint == '\t' || codepoint == '\n' || codepoint == '\r' ||
           codepoint == '\v' || codepoint == '\f';
}

} // namespace

std::string normalize_nfc(std::string_view text) {
    // Every byte below 0x80 is a starter with combining class zero and takes part in no canonical
    // composition, so pure ASCII is already in NFC and utf8proc has nothing to do with it. The
    // scan is one pass the compiler vectorises against utf8proc's decode, map and recompose.
    bool ascii_only = true;
    for (const char byte : text) {
        if (static_cast<unsigned char>(byte) >= 0x80u) {
            ascii_only = false;
            break;
        }
    }
    if (ascii_only) { return std::string(text); }

    utf8proc_uint8_t* raw_mapped = nullptr;
    const utf8proc_ssize_t result =
        utf8proc_map(reinterpret_cast<const utf8proc_uint8_t*>(text.data()),
                     static_cast<utf8proc_ssize_t>(text.size()), &raw_mapped,
                     static_cast<utf8proc_option_t>(UTF8PROC_STABLE | UTF8PROC_COMPOSE));
    // utf8proc allocates the buffer with malloc; owning it before the result string is built frees it
    // when that construction throws (std::free accepts the null a failed mapping leaves).
    const std::unique_ptr<utf8proc_uint8_t, decltype(&std::free)> mapped(raw_mapped, &std::free);
    if (result < 0) {
        throw std::invalid_argument(std::string("failed to normalize UTF-8 text as NFC: ") +
                                    utf8proc_errmsg(result));
    }
    return std::string(reinterpret_cast<const char*>(mapped.get()), static_cast<std::size_t>(result));
}

bool valid_utf8(std::string_view text) noexcept {
    while (!text.empty()) {
        if (static_cast<unsigned char>(text.front()) < 0x80) {
            text.remove_prefix(1);
            continue;
        }
        utf8proc_int32_t cp{};
        const auto n = utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t*>(text.data()),
                                        static_cast<utf8proc_ssize_t>(text.size()), &cp);
        if (n <= 0) { return false; }
        text.remove_prefix(static_cast<std::size_t>(n));
    }
    return true;
}

CodepointSpan utf8_codepoint_at(std::string_view text, std::size_t offset,
                                std::string_view context) {
    if (offset >= text.size()) {
        throw std::out_of_range("UTF-8 codepoint offset exceeds " + std::string(context));
    }
    const auto first = static_cast<unsigned char>(text[offset]);
    if (first < 0x80U) { return {first, offset, 1}; }
    utf8proc_int32_t codepoint = 0;
    const utf8proc_ssize_t length =
        utf8proc_iterate(reinterpret_cast<const utf8proc_uint8_t*>(text.data() + offset),
                         static_cast<utf8proc_ssize_t>(text.size() - offset), &codepoint);
    if (length < 0) {
        throw std::invalid_argument("invalid UTF-8 in " + std::string(context) + ": " +
                                    utf8proc_errmsg(length));
    }
    if (length == 0) {
        throw std::invalid_argument("truncated UTF-8 sequence in " + std::string(context));
    }
    return CodepointSpan{codepoint, offset, static_cast<std::size_t>(length)};
}

std::vector<CodepointSpan> utf8_codepoints(std::string_view text, std::string_view context) {
    std::vector<CodepointSpan> codepoints;
    for (std::size_t offset = 0; offset < text.size();) {
        const CodepointSpan codepoint = utf8_codepoint_at(text, offset, context);
        codepoints.push_back(codepoint);
        offset += codepoint.length;
    }
    return codepoints;
}

std::string codepoint_to_utf8(std::int32_t codepoint) {
    utf8proc_uint8_t buffer[4];
    const utf8proc_ssize_t length = utf8proc_encode_char(codepoint, buffer);
    if (length <= 0) { throw std::invalid_argument("invalid Unicode codepoint"); }
    return {reinterpret_cast<const char*>(buffer), static_cast<std::size_t>(length)};
}

std::int32_t simple_lowercase(std::int32_t codepoint) noexcept {
    if (static_cast<std::uint32_t>(codepoint) < 0x80U) {
        return codepoint >= 'A' && codepoint <= 'Z' ? codepoint - 'A' + 'a' : codepoint;
    }
    return utf8proc_tolower(codepoint);
}

std::int32_t simple_uppercase(std::int32_t codepoint) noexcept {
    if (static_cast<std::uint32_t>(codepoint) < 0x80U) {
        return codepoint >= 'a' && codepoint <= 'z' ? codepoint - 'a' + 'A' : codepoint;
    }
    return utf8proc_toupper(codepoint);
}

bool is_letter(std::int32_t codepoint) noexcept {
    if (static_cast<std::uint32_t>(codepoint) < 0x80U) {
        return (codepoint >= 'A' && codepoint <= 'Z') || (codepoint >= 'a' && codepoint <= 'z');
    }
    switch (utf8proc_category(codepoint)) {
    case UTF8PROC_CATEGORY_LU:
    case UTF8PROC_CATEGORY_LL:
    case UTF8PROC_CATEGORY_LT:
    case UTF8PROC_CATEGORY_LM:
    case UTF8PROC_CATEGORY_LO:
        return true;
    default:
        return false;
    }
}

bool is_cased_upper_or_other_letter_or_mark(std::int32_t codepoint) noexcept {
    if (static_cast<std::uint32_t>(codepoint) < 0x80U) { return codepoint >= 'A' && codepoint <= 'Z'; }
    switch (utf8proc_category(codepoint)) {
    case UTF8PROC_CATEGORY_LU:
    case UTF8PROC_CATEGORY_LT:
    case UTF8PROC_CATEGORY_LM:
    case UTF8PROC_CATEGORY_LO:
    case UTF8PROC_CATEGORY_MN:
    case UTF8PROC_CATEGORY_MC:
    case UTF8PROC_CATEGORY_ME:
        return true;
    default:
        return false;
    }
}

bool is_cased_lower_or_other_letter_or_mark(std::int32_t codepoint) noexcept {
    if (static_cast<std::uint32_t>(codepoint) < 0x80U) { return codepoint >= 'a' && codepoint <= 'z'; }
    switch (utf8proc_category(codepoint)) {
    case UTF8PROC_CATEGORY_LL:
    case UTF8PROC_CATEGORY_LM:
    case UTF8PROC_CATEGORY_LO:
    case UTF8PROC_CATEGORY_MN:
    case UTF8PROC_CATEGORY_MC:
    case UTF8PROC_CATEGORY_ME:
        return true;
    default:
        return false;
    }
}

bool is_mark(std::int32_t codepoint) noexcept {
    if (static_cast<std::uint32_t>(codepoint) < 0x80U) { return false; }
    switch (utf8proc_category(codepoint)) {
    case UTF8PROC_CATEGORY_MN:
    case UTF8PROC_CATEGORY_MC:
    case UTF8PROC_CATEGORY_ME:
        return true;
    default:
        return false;
    }
}

bool is_number(std::int32_t codepoint) noexcept {
    if (static_cast<std::uint32_t>(codepoint) < 0x80U) {
        return codepoint >= '0' && codepoint <= '9';
    }
    switch (utf8proc_category(codepoint)) {
    case UTF8PROC_CATEGORY_ND:
    case UTF8PROC_CATEGORY_NL:
    case UTF8PROC_CATEGORY_NO:
        return true;
    default:
        return false;
    }
}

bool is_decimal_digit(std::int32_t codepoint) noexcept {
    if (static_cast<std::uint32_t>(codepoint) < 0x80U) {
        return codepoint >= '0' && codepoint <= '9';
    }
    return utf8proc_category(codepoint) == UTF8PROC_CATEGORY_ND;
}

bool is_whitespace(std::int32_t codepoint) noexcept {
    if (static_cast<std::uint32_t>(codepoint) < 0x80U) { return is_ascii_whitespace(codepoint); }
    // The Unicode White_Space property: the Z categories and the one control outside ASCII, U+0085.
    if (codepoint == 0x85) { return true; }
    switch (utf8proc_category(codepoint)) {
    case UTF8PROC_CATEGORY_ZS:
    case UTF8PROC_CATEGORY_ZL:
    case UTF8PROC_CATEGORY_ZP:
        return true;
    default:
        return false;
    }
}

} // namespace infernix::text::unicode_internal
