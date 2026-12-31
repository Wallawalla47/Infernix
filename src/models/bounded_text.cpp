#include "models/bounded_text.h"

#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>
#include <utility>

namespace infernix::models {
namespace {

using Json = nlohmann::ordered_json;

constexpr std::string_view kNull = "null";

bool test(std::span<const std::uint32_t> mask, std::int32_t token) noexcept {
    return ((mask[static_cast<std::size_t>(token) / 32] >> (static_cast<std::uint32_t>(token) % 32)) & 1U) != 0;
}
void set(std::span<std::uint32_t> mask, std::int32_t token) noexcept {
    mask[static_cast<std::size_t>(token) / 32] |= 1U << (static_cast<std::uint32_t>(token) % 32);
}
void clear(std::span<std::uint32_t> mask, std::int32_t token) noexcept {
    mask[static_cast<std::size_t>(token) / 32] &= ~(1U << (static_cast<std::uint32_t>(token) % 32));
}

// A byte that begins a character.
bool begins_character(char byte) noexcept { return (static_cast<unsigned char>(byte) & 0xC0U) != 0x80U; }

// What a local reference or a lone `allOf` branch leads to; null for a chain that comes back to itself.
const Json* resolve(const Json& node, const Json& document) {
    const Json* at = &node;
    for (std::vector<const Json*> seen; std::ranges::find(seen, at) == seen.end();) {
        seen.push_back(at);
        if (!at->is_object()) { return at; }
        if (const auto reference = at->find("$ref"); reference != at->end() && reference->is_string()) {
            const std::string& name = reference->get_ref<const std::string&>();
            if (!name.starts_with("#/")) { return nullptr; }
            const Json::json_pointer pointer(name.substr(1));
            if (!document.contains(pointer)) { return nullptr; }
            at = &document.at(pointer);
        } else if (const auto parts = at->find("allOf"); parts != at->end() && parts->is_array() && parts->size() == 1) {
            at = &parts->front();
        } else {
            return at;
        }
    }
    return nullptr;
}

// A string schema with nothing but length bounds, or (`null`) null alone; false for any other.
bool read_branch(const Json& node, std::optional<TextBounds>& text, bool& null) {
    if (!node.is_object()) { return false; }
    for (const char* key : {"pattern", "anyOf", "oneOf", "allOf", "$ref"}) {
        if (node.contains(key)) { return false; }
    }
    if (const auto members = node.find("enum"); members != node.end()) {
        // The text `null`, or the value: the only member beside a bounded string that needs no grammar.
        if (!members->is_array() || members->size() != 1 || node.contains("const") ||
            !(members->front().is_null() || members->front() == Json(kNull))) {
            return false;
        }
        null = true;
        return true;
    }
    if (const auto constant = node.find("const"); constant != node.end()) {
        if (!constant->is_null()) { return false; }
        null = true;
        return true;
    }
    const auto type = node.find("type");
    if (type == node.end()) { return false; }
    bool string = false;
    for (const Json& name : type->is_array() ? *type : Json::array({*type})) {
        if (name == "string") {
            string = true;
        } else if (name == "null") {
            null = true;
        } else {
            return false;
        }
    }
    if (!string) { return true; }
    if (text) { return false; } // two string branches: their lengths may leave a gap
    const auto bound = [&](const char* key, std::int64_t fallback) {
        const auto found = node.find(key);
        return found == node.end() ? fallback : found->get<std::int64_t>();
    };
    text = TextBounds{.least = bound("minLength", 0), .most = bound("maxLength", std::numeric_limits<std::int32_t>::max())};
    return true;
}

} // namespace

std::optional<TextBounds> length_bounds(const Json& property, const Json& document) {
    const Json* node = resolve(property, document);
    if (node == nullptr || !node->is_object()) { return std::nullopt; }
    std::optional<TextBounds> text;
    bool null = false;
    const auto branches = node->contains("anyOf") ? node->find("anyOf") : node->find("oneOf");
    if (branches != node->end()) {
        if (!branches->is_array()) { return std::nullopt; }
        for (const char* key : {"type", "enum", "const", "pattern", "minLength", "maxLength", "allOf"}) {
            if (node->contains(key)) { return std::nullopt; }
        }
        for (const Json& branch : *branches) {
            const Json* target = resolve(branch, document);
            if (target == nullptr || !read_branch(*target, text, null)) { return std::nullopt; }
        }
    } else if (!read_branch(*node, text, null)) {
        return std::nullopt;
    }
    if (!text || text->least > text->most || (text->least == 0 && text->most == std::numeric_limits<std::int32_t>::max())) {
        return std::nullopt; // no string, no value, or free text
    }
    text->null = null;
    return text;
}

void BoundedText::text(char byte) noexcept {
    if (begins_character(byte)) { ++count_; }
    spelled_ = spelled_ >= 0 && spelled_ < 4 && byte == kNull[static_cast<std::size_t>(spelled_)] ? static_cast<std::int8_t>(spelled_ + 1)
                                                                                                  : std::int8_t{-1};
}

BoundedText::Step BoundedText::step(char byte, std::string_view terminator) noexcept {
    if (byte == terminator[held_]) {
        if (++held_ < terminator.size()) { return Step::Text; }
        held_ = 0;
        const bool within = count_ >= bounds_.least && count_ <= bounds_.most;
        return within || (bounds_.null && spelled_ == 4) ? Step::Ended : Step::Refused;
    }
    if (held_ != 0) { // the bytes held were text
        for (const char held : terminator.substr(0, held_)) { text(held); }
        held_ = 0;
        if (byte == terminator.front()) {
            held_ = 1;
            return Step::Text;
        }
    }
    text(byte);
    return Step::Text;
}

bool BoundedText::open() const noexcept {
    // Bytes held after too short a text can only be text themselves (the terminator may follow them at once).
    if (count_ <= bounds_.most && (count_ >= bounds_.least || count_ + held_ <= bounds_.most)) { return true; }
    return bounds_.null && spelled_ >= 0 && (held_ == 0 || spelled_ == 4);
}

BoundedTextTokens::BoundedTextTokens(std::shared_ptr<const std::vector<std::string>> vocabulary, std::string terminator)
    : vocabulary_(std::move(vocabulary)), terminator_(std::move(terminator)) {
    if (terminator_.empty() || terminator_.find(terminator_.front(), 1) != std::string::npos) {
        throw std::logic_error("a bounded text's terminator begins once");
    }
    const std::vector<std::string>& tokens = *vocabulary_;
    continues_.resize(terminator_.size());
    null_.resize(kNull.size() + 1);
    const std::size_t words = (tokens.size() + 31) / 32;
    fits_.assign(static_cast<std::size_t>(kTabled) + 2, std::vector<std::uint32_t>(words, ~std::uint32_t{0}));
    std::array<std::vector<std::size_t>, 256> offsets;
    for (std::size_t held = 1; held < terminator_.size(); ++held) {
        offsets[static_cast<unsigned char>(terminator_[held])].push_back(held);
    }
    for (std::size_t at = 0; at < tokens.size(); ++at) {
        const std::string_view bytes = tokens[at];
        if (bytes.empty()) { continue; }
        const auto id = static_cast<std::int32_t>(at);
        for (const auto held : offsets[static_cast<unsigned char>(bytes.front())]) { continues_[held].push_back(id); }
        if (bytes.size() <= kNull.size()) {
            for (std::size_t spelled = 0; spelled + bytes.size() <= kNull.size(); ++spelled) {
                if (kNull.substr(spelled).starts_with(bytes)) { null_[spelled].push_back(id); }
            }
        }
        // Only the last occurrence of the first marker byte can begin
        // a partial terminator. No other byte of the marker repeats it.
        std::int32_t characters = 0;
        std::size_t last = std::string_view::npos;
        for (std::size_t i = 0; i < bytes.size(); ++i) {
            characters += begins_character(bytes[i]);
            if (bytes[i] == terminator_.front()) { last = i; }
        }
        longest_ = std::max<std::int64_t>(longest_, characters);
        std::int32_t held = 0;
        if (last != std::string_view::npos) {
            if (bytes.find(terminator_) != std::string_view::npos) {
                ends_.push_back(id);
                continue;
            }
            if (std::string_view(terminator_).starts_with(bytes.substr(last))) {
                held = static_cast<std::int32_t>(bytes.size() - last);
            }
        }
        if (held != 0) {
            begins_.push_back({id, characters, held});
        } else if (characters > kTabled) {
            long_.push_back({id, characters, 0});
        } else {
            clear(fits_[static_cast<std::size_t>(characters)], id);
        }
    }
    // A token that exceeds a limit also exceeds every smaller limit.
    for (std::size_t n = kTabled; n > 0; --n) {
        for (std::size_t w = 0; w < words; ++w) { fits_[n - 1][w] &= fits_[n][w]; }
    }
}

bool BoundedTextTokens::admits(BoundedText value, std::string_view bytes) const noexcept {
    for (const char byte : bytes) {
        if (const BoundedText::Step step = value.step(byte, terminator_); step != BoundedText::Step::Text) {
            return step == BoundedText::Step::Ended;
        }
    }
    return value.open();
}

void BoundedTextTokens::filter(const BoundedText& value, std::span<std::uint32_t> mask) const {
    const TextBounds& bounds = value.bounds();
    const auto held          = static_cast<std::int64_t>(value.held());
    const std::int64_t count = value.count() + held; // the text, should the bytes held be part of it
    const std::int64_t room  = bounds.most - count;
    // Far from both bounds every token stays within them.
    if (room > longest_ && value.count() >= bounds.least) { return; }

    // The tokens that go on with the terminator, and those that spell `null`, are read as they are, before the rest is cleared.
    std::vector<std::int32_t> kept;
    if (held != 0) {
        for (const std::int32_t token : continues_[static_cast<std::size_t>(held)]) {
            if (!test(mask, token)) { continue; }
            if (admits(value, (*vocabulary_)[static_cast<std::size_t>(token)])) {
                kept.push_back(token);
            } else {
                clear(mask, token);
            }
        }
    }
    if (bounds.null && value.spelled() >= 0 && held == 0) {
        for (const std::int32_t token : null_[static_cast<std::size_t>(value.spelled())]) {
            if (test(mask, token)) { kept.push_back(token); }
        }
    }
    for (const std::int32_t token : ends_) {
        if (test(mask, token) && !admits(value, (*vocabulary_)[static_cast<std::size_t>(token)])) { clear(mask, token); }
    }
    for (const Token& token : begins_) {
        if (!test(mask, token.id)) { continue; }
        const std::int64_t after = count + token.characters - token.held;
        const bool null          = bounds.null && value.spelled() >= 0; // `null` and the terminator's beginning
        if (null ? !admits(value, (*vocabulary_)[static_cast<std::size_t>(token.id)])
                 : after > bounds.most || (after < bounds.least && after + token.held > bounds.most)) {
            clear(mask, token.id);
        }
    }
    if (room <= longest_) {
        for (const Token& token : long_) {
            if (token.characters > room) { clear(mask, token.id); }
        }
        if (room <= kTabled) {
            const std::vector<std::uint32_t>& fit = fits_[static_cast<std::size_t>(std::max<std::int64_t>(room, -1) + 1)];
            for (std::size_t word = 0; word < mask.size(); ++word) { mask[word] &= fit[word]; }
        }
    }
    for (const std::int32_t token : kept) { set(mask, token); }
}

} // namespace infernix::models
