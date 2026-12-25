#include "text/json_input.h"
#include "json_number.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <utility>

namespace infernix::text {
namespace {
using Json = nlohmann::ordered_json;

std::string escape(std::string_view key) {
    std::string result;
    for (char c : key) result += c == '~' ? "~0" : c == '/' ? "~1" : std::string(1, c);
    return result;
}

// The ordered DOM as nlohmann's parser builds it (members in the order of their first appearance, each with its last
// value), in time linear in the members of an object: nlohmann::ordered_map finds a key by scanning the object, so
// building one of 100,000 members took seconds on an HTTP thread (IC-D289). A SAX consumer.
class OrderedDom {
public:
    explicit OrderedDom(Json& root) : root_(root) {}

    bool null() { return put(nullptr); }
    bool boolean(bool value) { return put(value); }
    bool number_integer(Json::number_integer_t value) { return put(value); }
    bool number_unsigned(Json::number_unsigned_t value) { return put(value); }
    bool number_float(Json::number_float_t value, const Json::string_t&) { return put(value); }
    // Copied, not moved: the lexer keeps the buffer it reads every string into.
    bool string(Json::string_t& value) { return put(value); }
    bool binary(Json::binary_t& value) { return put(Json::binary(std::move(value))); }

    bool start_object(std::size_t) { return open(Json::object()); }
    bool start_array(std::size_t) { return open(Json::array()); }
    bool end_object() { return close(); }
    bool end_array() { return close(); }

    bool key(Json::string_t& name) {
        Frame& frame = stack_.back();
        // The vector under the map: its own operator[] and insertion look for a key by scanning.
        auto& members = static_cast<Json::object_t::Container&>(frame.node->get_ref<Json::object_t&>());
        std::size_t at = members.size();
        if (frame.index) {
            const auto [found, added] = frame.index->try_emplace(name, at);
            if (!added) { at = found->second; }
        } else {
            for (std::size_t i = 0; i < members.size(); ++i) {
                if (members[i].first == name) {
                    at = i;
                    break;
                }
            }
        }
        if (at == members.size()) {
            members.emplace_back(name, nullptr);
            // A short object is scanned; a long one gets an index of its names.
            if (!frame.index && members.size() > kScanned) {
                frame.index = std::make_unique<std::unordered_map<std::string, std::size_t>>();
                for (std::size_t i = 0; i < members.size(); ++i) { frame.index->emplace(members[i].first, i); }
            }
        }
        member_ = &members[at].second;
        return true;
    }

    // As nlohmann's DOM parser: the exception it was given, thrown.
    template <class Error>
    bool parse_error(std::size_t, const std::string&, const Error& error) {
        throw error;
    }

private:
    static constexpr std::size_t kScanned = 16;

    struct Frame {
        Json* node;
        std::unique_ptr<std::unordered_map<std::string, std::size_t>> index;
    };

    // Where the next value goes: the root, the end of an array, or the member the last key named. A container stays in
    // place while it is open: only the innermost one grows.
    Json* place(Json value) {
        if (stack_.empty()) {
            root_ = std::move(value);
            return &root_;
        }
        if (Json& top = *stack_.back().node; top.is_array()) {
            auto& elements = top.get_ref<Json::array_t&>();
            elements.push_back(std::move(value));
            return &elements.back();
        }
        *member_ = std::move(value);
        return member_;
    }

    bool put(Json value) {
        place(std::move(value));
        return true;
    }

    bool open(Json container) {
        stack_.push_back({place(std::move(container)), nullptr});
        return true;
    }

    bool close() {
        stack_.pop_back();
        return true;
    }

    Json& root_;
    Json* member_ = nullptr;
    std::vector<Frame> stack_;
};

class NumberSax {
public:
    NumberSax(ParsedJsonNumbers& result, bool spelled) : result_(result), dom_(result.value), spelled_(spelled) {}

    bool null() {
        scalar();
        return dom_.null();
    }

    bool boolean(bool value) {
        scalar();
        return dom_.boolean(value);
    }

    bool number_integer(Json::number_integer_t value) {
        scalar();
        return dom_.number_integer(value);
    }

    bool number_unsigned(Json::number_unsigned_t value) {
        scalar();
        if (spelled_ && value > static_cast<Json::number_unsigned_t>(INT64_MAX)) { return text(std::to_string(value)); }
        return dom_.number_unsigned(value);
    }

    bool number_float(Json::number_float_t value, const Json::string_t& source) {
        clear_value();
        const bool exact = xgrammar::NumberSpellingPreserved(source, value);
        if (!exact) result_.inexact_numbers.insert(pointer());
        advance();
        // A whole number here is past 64 bits: the double's own spelling of it has an exponent.
        const bool whole = source.find_first_of(".eE") == source.npos;
        return spelled_ && (!exact || whole) ? text(source) : dom_.number_float(value, source);
    }

    bool string(Json::string_t& value) {
        scalar();
        return dom_.string(value);
    }

    bool binary(Json::binary_t& value) {
        scalar();
        return dom_.binary(value);
    }

    bool start_object(std::size_t size) {
        enter();
        stack_.push_back({});
        return dom_.start_object(size);
    }

    bool key(Json::string_t& value) {
        stack_.back().key = value;
        return dom_.key(value);
    }

    bool end_object() {
        stack_.pop_back();
        advance();
        return dom_.end_object();
    }

    bool start_array(std::size_t size) {
        enter();
        stack_.push_back({.array = true});
        return dom_.start_array(size);
    }

    bool end_array() {
        stack_.pop_back();
        advance();
        return dom_.end_array();
    }

    bool parse_error(std::size_t position, const std::string& token,
                     const nlohmann::detail::exception& error) {
        return dom_.parse_error(position, token, error);
    }

private:
    struct Frame {
        bool array        = false;
        std::size_t index = 0;
        std::string key;
    };

    bool text(const std::string& number) {
        Json::binary_t bytes(std::vector<std::uint8_t>(number.begin(), number.end()));
        return dom_.binary(bytes);
    }

    std::string pointer() {
        std::string path;
        for (const auto& frame : stack_)
            path += '/' + (frame.array ? std::to_string(frame.index) : escape(frame.key));
        pointer_bytes_ += path.size();
        if (pointer_bytes_ > kMaxJsonPointerBytes) { throw JsonPathError(); }
        return path;
    }

    void advance() {
        if (!stack_.empty() && stack_.back().array) ++stack_.back().index;
    }

    // A value replacing an earlier one at its pointer (a repeated object key) drops the numbers recorded there: the
    // pointer itself and its subtree, the pointers in [path + '/', path + '0') ('0' follows '/'; keys escape '/').
    // A range of the sorted set, not a scan of every recorded number for every scalar.
    void clear_value() {
        auto& numbers = result_.inexact_numbers;
        if (numbers.empty()) return;
        const auto path = pointer();
        numbers.erase(path);
        numbers.erase(numbers.lower_bound(path + '/'), numbers.lower_bound(path + '0'));
    }

    void scalar() {
        clear_value();
        advance();
    }

    // Thrown, not refused through the SAX result: the parse ignores it and would keep a partial DOM.
    void enter() {
        if (stack_.size() == kMaxJsonNesting) { throw JsonNestingError(); }
        clear_value();
    }

    ParsedJsonNumbers& result_;
    OrderedDom dom_;
    std::vector<Frame> stack_;
    std::size_t pointer_bytes_ = 0;
    bool spelled_;
};

std::optional<std::string> find(const Json& node, const std::string& path, const std::set<std::string>& inexact,
                                bool literal = false) {
    if (node.is_number()) {
        if (inexact.contains(path)) return path;
        return {};
    }
    if (literal) {
        if (node.is_structured())
            for (const auto& [key, value] : node.items())
                if (auto found = find(value, path + '/' + escape(key), inexact, true)) return found;
        return {};
    }
    if (!node.is_object()) return {};
    for (const char* key :
         {"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "const", "enum"})
        if (node.contains(key))
            if (auto found = find(node[key], path + '/' + key, inexact, true)) return found;
    for (const char* key :
         {"properties", "$defs", "definitions", "anyOf", "oneOf", "allOf", "prefixItems"}) {
        if (!node.contains(key) || !node[key].is_structured()) continue;
        for (const auto& [index, child] : node[key].items())
            if (auto found = find(child, path + '/' + key + '/' + escape(index), inexact))
                return found;
    }
    for (const char* key : {"items", "additionalItems", "additionalProperties"}) {
        if (!node.contains(key)) continue;
        if (node[key].is_array()) {
            for (std::size_t i = 0; i < node[key].size(); ++i)
                if (auto found =
                        find(node[key][i], path + '/' + key + '/' + std::to_string(i), inexact))
                    return found;
        } else if (auto found = find(node[key], path + '/' + key, inexact))
            return found;
    }
    return {};
}
} // namespace

Json parse_ordered_json(std::string_view source, bool allow_exceptions) {
    Json value;
    OrderedDom dom(value);
    try {
        Json::sax_parse(source, &dom);
    } catch (const Json::exception&) {
        if (allow_exceptions) { throw; }
        return Json(Json::value_t::discarded);
    }
    return value;
}

ParsedJsonNumbers parse_json_numbers(std::string_view source, bool spelled) {
    ParsedJsonNumbers parsed;
    NumberSax sax(parsed, spelled);
    Json::sax_parse(source, &sax);
    return parsed;
}

namespace {

// RFC 8259 syntax over text, for json_object_text.
class JsonTextScanner {
public:
    explicit JsonTextScanner(std::string_view text) : s_(text) {}

    bool object(std::vector<std::string>* keys) {
        space();
        if (i_ >= s_.size() || s_[i_] != '{' || !value(0, keys)) { return false; }
        space();
        return i_ == s_.size();
    }

private:
    bool take(char c) {
        if (i_ < s_.size() && s_[i_] == c) {
            ++i_;
            return true;
        }
        return false;
    }

    void space() {
        while (i_ < s_.size() && (s_[i_] == ' ' || s_[i_] == '\t' || s_[i_] == '\n' || s_[i_] == '\r')) { ++i_; }
    }

    // `keys`: non-null only for the outermost object, whose member names it receives.
    bool value(std::size_t depth, std::vector<std::string>* keys) {
        if (i_ >= s_.size()) { return false; }
        const char c = s_[i_];
        if (c == '{' || c == '[') {
            if (depth >= kMaxJsonNesting) { return false; }
            ++i_;
            space();
            const char close = c == '{' ? '}' : ']';
            if (take(close)) { return true; }
            while (true) {
                if (c == '{') {
                    std::string name;
                    if (!string(keys != nullptr ? &name : nullptr)) { return false; }
                    if (keys != nullptr) { keys->push_back(std::move(name)); }
                    space();
                    if (!take(':')) { return false; }
                    space();
                }
                if (!value(depth + 1, nullptr)) { return false; }
                space();
                if (take(',')) {
                    space();
                    continue;
                }
                return take(close);
            }
        }
        if (c == '"') { return string(nullptr); }
        if (c == 't') { return word("true"); }
        if (c == 'f') { return word("false"); }
        if (c == 'n') { return word("null"); }
        return number();
    }

    bool word(std::string_view literal) {
        if (s_.substr(i_, literal.size()) != literal) { return false; }
        i_ += literal.size();
        return true;
    }

    bool digits() {
        const std::size_t from = i_;
        while (i_ < s_.size() && s_[i_] >= '0' && s_[i_] <= '9') { ++i_; }
        return i_ > from;
    }

    bool number() {
        take('-');
        if (take('0')) {
            if (i_ < s_.size() && s_[i_] >= '0' && s_[i_] <= '9') { return false; } // a leading zero
        } else if (!digits()) {
            return false;
        }
        if (take('.') && !digits()) { return false; }
        if (i_ < s_.size() && (s_[i_] == 'e' || s_[i_] == 'E')) {
            ++i_;
            if (!take('+')) { take('-'); }
            if (!digits()) { return false; }
        }
        return true;
    }

    std::optional<std::uint32_t> hex4() {
        if (s_.size() - i_ < 4) { return std::nullopt; }
        std::uint32_t unit = 0;
        for (int k = 0; k < 4; ++k) {
            const char h = s_[i_++];
            unit <<= 4;
            if (h >= '0' && h <= '9') {
                unit |= static_cast<std::uint32_t>(h - '0');
            } else if (h >= 'a' && h <= 'f') {
                unit |= static_cast<std::uint32_t>(h - 'a' + 10);
            } else if (h >= 'A' && h <= 'F') {
                unit |= static_cast<std::uint32_t>(h - 'A' + 10);
            } else {
                return std::nullopt;
            }
        }
        return unit;
    }

    static void append_utf8(std::string& out, std::uint32_t cp) {
        if (cp < 0x80) {
            out.push_back(static_cast<char>(cp));
        } else if (cp < 0x800) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }

    // One UTF-8 scalar value's bytes (no overlong form, no surrogate, at most U+10FFFF).
    bool utf8() {
        const auto lead = static_cast<unsigned char>(s_[i_]);
        std::size_t length = 0;
        std::uint32_t cp   = 0;
        if (lead >= 0xC2 && lead <= 0xDF) {
            length = 2;
            cp     = lead & 0x1Fu;
        } else if (lead >= 0xE0 && lead <= 0xEF) {
            length = 3;
            cp     = lead & 0x0Fu;
        } else if (lead >= 0xF0 && lead <= 0xF4) {
            length = 4;
            cp     = lead & 0x07u;
        } else {
            return false;
        }
        if (s_.size() - i_ < length) { return false; }
        for (std::size_t k = 1; k < length; ++k) {
            const auto byte = static_cast<unsigned char>(s_[i_ + k]);
            if ((byte & 0xC0u) != 0x80u) { return false; }
            cp = (cp << 6) | (byte & 0x3Fu);
        }
        if ((length == 3 && (cp < 0x800 || (cp >= 0xD800 && cp <= 0xDFFF))) || (length == 4 && (cp < 0x10000 || cp > 0x10FFFF))) {
            return false;
        }
        i_ += length;
        return true;
    }

    bool string(std::string* out) {
        if (!take('"')) { return false; }
        while (i_ < s_.size()) {
            const auto c = static_cast<unsigned char>(s_[i_]);
            if (c == '"') {
                ++i_;
                return true;
            }
            if (c < 0x20) { return false; }
            if (c == '\\') {
                ++i_;
                if (i_ >= s_.size()) { return false; }
                const char e = s_[i_++];
                std::uint32_t cp = 0;
                switch (e) {
                case '"': cp = '"'; break;
                case '\\': cp = '\\'; break;
                case '/': cp = '/'; break;
                case 'b': cp = '\b'; break;
                case 'f': cp = '\f'; break;
                case 'n': cp = '\n'; break;
                case 'r': cp = '\r'; break;
                case 't': cp = '\t'; break;
                case 'u': {
                    const auto unit = hex4();
                    if (!unit || (*unit >= 0xDC00 && *unit <= 0xDFFF)) { return false; } // a lone low surrogate
                    cp = *unit;
                    if (cp >= 0xD800 && cp <= 0xDBFF) {
                        if (!take('\\') || !take('u')) { return false; } // a lone high surrogate
                        const auto low = hex4();
                        if (!low || *low < 0xDC00 || *low > 0xDFFF) { return false; }
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (*low - 0xDC00);
                    }
                    break;
                }
                default:
                    return false;
                }
                if (out != nullptr) { append_utf8(*out, cp); }
                continue;
            }
            if (c < 0x80) {
                if (out != nullptr) { out->push_back(static_cast<char>(c)); }
                ++i_;
                continue;
            }
            const std::size_t from = i_;
            if (!utf8()) { return false; }
            if (out != nullptr) { out->append(s_.substr(from, i_ - from)); }
        }
        return false;
    }

    std::string_view s_;
    std::size_t i_ = 0;
};

} // namespace

bool json_object_text(std::string_view text, std::vector<std::string>* keys) {
    if (keys != nullptr) { keys->clear(); }
    return JsonTextScanner(text).object(keys);
}

std::size_t json_text_nesting(std::string_view text) noexcept {
    std::size_t depth = 0, deepest = 0;
    bool quoted = false, escaped = false;
    for (const char c : text) {
        if (quoted) {
            if (escaped) {
                escaped = false;
            } else if (c == '\\') {
                escaped = true;
            } else if (c == '"') {
                quoted = false;
            }
        } else if (c == '"') {
            quoted = true;
        } else if (c == '[' || c == '{') {
            deepest = std::max(deepest, ++depth);
        } else if ((c == ']' || c == '}') && depth > 0) {
            --depth;
        }
    }
    return deepest;
}

std::optional<std::string> inexact_schema_number(const ParsedJsonNumbers& parsed,
                                                 const std::string& schema_pointer) {
    if (parsed.inexact_numbers.empty()) return {};
    const Json::json_pointer pointer(schema_pointer);
    if (!parsed.value.contains(pointer)) return {};
    return find(parsed.value.at(pointer), schema_pointer, parsed.inexact_numbers);
}
} // namespace infernix::text
