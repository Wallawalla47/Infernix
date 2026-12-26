#include "models/json_argument_stream.h"

#include "models/output_text.h"
#include "text/json_input.h"

#include <cstdint>
#include <stdexcept>
#include <utility>

namespace infernix::models {
namespace {

constexpr std::size_t kUnicodeEscape = 6; // \uXXXX
constexpr std::string_view kReplacementEscape = "\\ufffd";

std::uint32_t code_unit(std::string_view escape) noexcept {
    std::uint32_t unit = 0;
    for (const char c : escape.substr(2, 4)) {
        const auto digit = c >= '0' && c <= '9' ? c - '0' : (c | 0x20) - 'a' + 10;
        unit = unit << 4 | static_cast<std::uint32_t>(digit);
    }
    return unit;
}

bool high_surrogate(std::uint32_t unit) noexcept { return unit >= 0xD800 && unit < 0xDC00; }
bool low_surrogate(std::uint32_t unit) noexcept { return unit >= 0xDC00 && unit < 0xE000; }

} // namespace

std::string JsonArgumentStream::feed(std::string_view bytes) {
    std::string out;
    if (closed_) { return out; }
    utf8_.append(bytes);
    for (const char c : consume_generated_utf8(utf8_)) {
        if (closed_) { break; }
        step(c, out);
    }
    return out;
}

void JsonArgumentStream::step(char c, std::string& out) {
    if (!escape_.empty()) {
        const std::size_t open = escape_.size() % kUnicodeEscape; // of the last escape, 0 when a high surrogate's is whole
        if (open == 0 && c != '\\') { // nothing pairs with it
            out.append(kReplacementEscape);
            escape_.clear();
        } else {
            escape_.push_back(c);
            if (open == 1 && c != 'u') { // a two-byte escape, or one behind a lone high surrogate
                if (escape_.size() > 2) { out.append(kReplacementEscape); }
                out.append(escape_, escape_.size() - 2, 2);
                escape_.clear();
            } else if (escape_.size() % kUnicodeEscape == 0) {
                end_escape(out);
            }
            return;
        }
    }
    if (string_) {
        if (c == '\\') {
            escape_ = "\\";
            return;
        }
        string_ = c != '"';
        out.push_back(c);
        return;
    }
    if (depth_ == 0 && c != '{') { return; } // white space before the object
    out.push_back(c);
    if (c == '"') {
        string_ = true;
    } else if (c == '{' || c == '[') {
        if (++depth_ > text::kMaxJsonNesting) {
            throw std::length_error("a tool call's arguments nest arrays or objects deeper than " +
                                    std::to_string(text::kMaxJsonNesting) + " levels");
        }
    } else if (c == '}' || c == ']') {
        closed_ = --depth_ == 0;
    }
}

// A whole \uXXXX, alone or behind a high surrogate's.
void JsonArgumentStream::end_escape(std::string& out) {
    const std::uint32_t unit = code_unit(std::string_view(escape_).substr(escape_.size() - kUnicodeEscape));
    if (escape_.size() == 2 * kUnicodeEscape) {
        if (low_surrogate(unit)) {
            out.append(escape_);
            escape_.clear();
            return;
        }
        out.append(kReplacementEscape);
        escape_.erase(0, kUnicodeEscape);
    }
    if (high_surrogate(unit)) { return; } // what follows decides
    out.append(low_surrogate(unit) ? kReplacementEscape : std::string_view(escape_));
    escape_.clear();
}

} // namespace infernix::models
