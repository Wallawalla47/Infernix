#include "models/call_loop.h"

#include <vector>

namespace infernix::models {
namespace {

void keep_end(std::string& text, std::size_t bytes) {
    if (text.size() > 2 * bytes) { text.erase(0, text.size() - bytes); }
}

} // namespace

bool repeats_at_end(std::string_view text, std::size_t bytes) {
    if (bytes == 0 || text.size() < bytes) { return false; }
    text.remove_prefix(text.size() - bytes);
    // border[i]: the longest proper prefix of text[0..i] that is also its suffix (Knuth-Morris-Pratt).
    std::vector<std::uint32_t> border(bytes, 0);
    std::uint32_t length = 0;
    for (std::size_t i = 1; i < bytes; ++i) {
        while (length != 0 && text[i] != text[length]) { length = border[length - 1]; }
        if (text[i] == text[length]) { ++length; }
        border[i] = length;
    }
    return (bytes - border.back()) * kCallLoopRepeats <= bytes; // the smallest period
}

void CallLoopGuard::read(std::string_view bytes) {
    if (detected_) { return; }
    tail_.append(bytes);
    for (const char c : counting_ ? bytes : std::string_view{}) {
        const bool digit = c >= '0' && c <= '9';
        if (!digit || !digits_) { folded_.push_back(digit ? '0' : c); }
        digits_ = digit;
    }
    keep_end(tail_, kCallLoopBytes);
    keep_end(folded_, kCallLoopFoldedBytes);
    if (++tokens_ % kCallLoopCheckTokens != 0) { return; }
    detected_ = repeats_at_end(tail_, kCallLoopBytes) || repeats_at_end(folded_, kCallLoopFoldedBytes);
    if (detected_) { tail_ = folded_ = {}; }
}

void JsonAnswerLoopGuard::read(std::string_view bytes) {
    if (string_.detected()) { return; }
    std::size_t from = 0; // where the token's part inside the open string begins
    for (std::size_t i = 0; i < bytes.size(); ++i) {
        if (!open_) {
            if (bytes[i] == '"') {
                open_   = true;
                string_ = CallLoopGuard(false);
                from    = i + 1;
            }
        } else if (escaped_) {
            escaped_ = false;
        } else if (bytes[i] == '\\') {
            escaped_ = true;
        } else if (bytes[i] == '"') {
            open_ = false;
        }
    }
    if (open_) { string_.read(bytes.substr(from)); }
}

} // namespace infernix::models
