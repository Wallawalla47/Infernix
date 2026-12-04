#include "models/qwen3_5/frontend/qwen4_reference_calls.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <charconv>
#include <cmath>

#include <optional>
#include <string>
#include <utility>

namespace infernix::models::qwen3_5::frontend {
namespace {

using Json = nlohmann::json;

constexpr std::string_view kFunctionOpen   = "<function=";
constexpr std::string_view kFunctionClose  = "</function>";
constexpr std::string_view kToolClose      = "</tool_call>";
constexpr std::string_view kParameterOpen  = "<parameter=";
constexpr std::string_view kParameterClose = "</parameter>";

bool starts_at(std::string_view text, std::size_t pos, std::string_view prefix) noexcept {
    return pos <= text.size() && text.substr(pos).starts_with(prefix);
}

// The length of the reference's `\r?\n` at `pos` (2 or 1), or 0 where it does not match.
std::size_t line_break_at(std::string_view text, std::size_t pos) noexcept {
    if (starts_at(text, pos, "\r\n")) { return 2; }
    return starts_at(text, pos, "\n") ? 1 : 0;
}

// The shortest `.*?` up to a `>` that a line break follows (the reference's `(?P<name>.*?)>\r?\n`): the `>`'s
// position and the line break's length, or npos.
std::pair<std::size_t, std::size_t> tag_end(std::string_view text, std::size_t from) noexcept {
    for (std::size_t at = text.find('>', from); at != std::string_view::npos; at = text.find('>', at + 1)) {
        if (const std::size_t lb = line_break_at(text, at + 1); lb != 0) { return {at, lb}; }
    }
    return {std::string_view::npos, 0};
}

// Python's str.isspace(), which str.strip() removes.
constexpr bool python_space(char32_t c) noexcept {
    return (c >= 0x09 && c <= 0x0D) || (c >= 0x1C && c <= 0x20) || c == 0x85 || c == 0xA0 || c == 0x1680 ||
           (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}

// The code point at `pos` and its byte length (a malformed byte reads as itself, length 1).
std::pair<char32_t, std::size_t> code_point_at(std::string_view text, std::size_t pos) noexcept {
    const auto byte = static_cast<unsigned char>(text[pos]);
    const std::size_t length = byte < 0x80 ? 1 : (byte >> 5) == 0x6 ? 2 : (byte >> 4) == 0xE ? 3 : (byte >> 3) == 0x1E ? 4 : 1;
    if (length == 1 || pos + length > text.size()) { return {byte, 1}; }
    char32_t c = byte & (0x7F >> length);
    for (std::size_t i = 1; i < length; ++i) {
        const auto next = static_cast<unsigned char>(text[pos + i]);
        if ((next & 0xC0) != 0x80) { return {byte, 1}; }
        c = (c << 6) | (next & 0x3F);
    }
    return {c, length};
}

std::string_view python_strip(std::string_view text) noexcept {
    while (!text.empty()) {
        const auto [c, length] = code_point_at(text, 0);
        if (!python_space(c)) { break; }
        text.remove_prefix(length);
    }
    while (!text.empty()) {
        std::size_t start = text.size() - 1;
        while (start > 0 && text.size() - start < 4 && (static_cast<unsigned char>(text[start]) & 0xC0) == 0x80) { --start; }
        const auto [c, length] = code_point_at(text, start);
        if (start + length != text.size() || !python_space(c)) { break; }
        text.remove_suffix(length);
    }
    return text;
}

std::string replace_crlf(std::string_view text) {
    std::string out;
    out.reserve(text.size());
    for (std::size_t i = 0; i < text.size(); ++i) {
        if (text[i] == '\r' && i + 1 < text.size() && text[i + 1] == '\n') {
            out.push_back('\n');
            ++i;
        } else {
            out.push_back(text[i]);
        }
    }
    return out;
}

std::string lower_ascii(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(), [](char c) {
        return c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c;
    });
    return text;
}

// Python's str() of a JSON value read by json.loads (for a non-string item of a `type` list).
std::string python_str(const Json& value) {
    if (value.is_null()) { return "None"; }
    if (value.is_boolean()) { return value.get<bool>() ? "True" : "False"; }
    if (value.is_string()) { return value.get<std::string>(); }
    return value.dump();
}

// qwen4_detector.py's _schema_type: the property's type name, lowercased, or nullopt.
std::optional<std::string> schema_type(const Json& schema) {
    if (!schema.is_object()) { return std::nullopt; }
    if (const auto direct = schema.find("type"); direct != schema.end()) {
        if (direct->is_string()) { return lower_ascii(direct->get<std::string>()); }
        if (direct->is_array()) {
            for (const Json& item : *direct) {
                if (!(item.is_string() && item.get<std::string>() == "null")) { return lower_ascii(python_str(item)); }
            }
            return std::string("null");
        }
    }
    for (const char* union_key : {"anyOf", "oneOf"}) {
        const auto choices = schema.find(union_key);
        if (choices == schema.end() || !choices->is_array()) { continue; }
        for (const Json& choice : *choices) {
            const auto type = schema_type(choice);
            if (type && !type->empty() && *type != "null") { return type; }
        }
        return std::nullopt;
    }
    if (schema.contains("properties")) { return std::string("object"); }
    if (schema.contains("items")) { return std::string("array"); }
    if (const auto members = schema.find("enum"); members != schema.end() && members->is_array()) {
        std::vector<const Json*> values;
        for (const Json& item : *members) {
            if (!item.is_null()) { values.push_back(&item); }
        }
        if (values.empty()) { return std::string("null"); }
        const auto all = [&](auto predicate) { return std::all_of(values.begin(), values.end(), predicate); };
        if (all([](const Json* v) { return v->is_string(); })) { return std::string("string"); }
        if (all([](const Json* v) { return v->is_boolean(); })) { return std::string("boolean"); }
        if (all([](const Json* v) { return v->is_number_integer(); })) { return std::string("integer"); }
        if (all([](const Json* v) { return v->is_number(); })) { return std::string("number"); }
    }
    return std::nullopt;
}

enum class ValueKind { Object, Array, String, Number, Boolean, Null };

struct JsonText {
    ValueKind kind = ValueKind::Null;
    std::string_view text;     // the value without the whitespace around it
    bool integer_literal = false; // a number without a fraction or an exponent
};

// The text read as one JSON value, as json.loads reads it (JSON whitespace around it allowed); nullopt when it is not.
std::optional<JsonText> read_json(std::string_view raw) {
    constexpr std::string_view kWhitespace = " \t\n\r";
    const std::size_t begin = raw.find_first_not_of(kWhitespace);
    if (begin == std::string_view::npos) { return std::nullopt; }
    const std::string_view text = raw.substr(begin, raw.find_last_not_of(kWhitespace) - begin + 1);
    if (!Json::accept(text.begin(), text.end())) { return std::nullopt; }
    JsonText out{.text = text};
    switch (text.front()) {
    case '{': out.kind = ValueKind::Object; break;
    case '[': out.kind = ValueKind::Array; break;
    case '"': out.kind = ValueKind::String; break;
    case 't':
    case 'f': out.kind = ValueKind::Boolean; break;
    case 'n': out.kind = ValueKind::Null; break;
    default:
        out.kind            = ValueKind::Number;
        out.integer_literal = text.find_first_of(".eE") == std::string_view::npos;
        break;
    }
    return out;
}

std::string json_string(std::string_view text) {
    return Json(std::string(text)).dump(-1, ' ', false, Json::error_handler_t::replace);
}

// qwen4_detector.py's _decode_value: the value's JSON text.
std::string decode_value(std::string_view raw, const std::optional<std::string>& kind) {
    if (kind == "string") { return json_string(raw); }
    const auto value = read_json(raw);
    if (!value) { return json_string(raw); }
    const auto keep_if = [&](bool admitted) { return admitted ? std::string(value->text) : json_string(raw); };
    if (kind == "integer") {
        if (value->kind != ValueKind::Number) { return json_string(raw); }
        if (value->integer_literal) { return std::string(value->text); }
        // An integral float is that integer (int(value)); another float, or one past the double range, is text.
        double number = 0.0;
        const auto [end, error] = std::from_chars(value->text.data(), value->text.data() + value->text.size(), number);
        if (error != std::errc{} || end != value->text.data() + value->text.size() || !std::isfinite(number) ||
            std::floor(number) != number) {
            return json_string(raw);
        }
        if (number == 0.0) { return "0"; } // int(-0.0) is 0
        char digits[400]; // a double's integral digits: at most 309, and a sign
        const auto written = std::to_chars(digits, digits + sizeof(digits), number, std::chars_format::fixed, 0);
        return std::string(digits, written.ptr);
    }
    if (kind == "number") { return keep_if(value->kind == ValueKind::Number); }
    if (kind == "boolean") { return keep_if(value->kind == ValueKind::Boolean); }
    if (kind == "object") { return keep_if(value->kind == ValueKind::Object); }
    if (kind == "array") { return keep_if(value->kind == ValueKind::Array); }
    if (kind == "null") { return keep_if(value->kind == ValueKind::Null); }
    return std::string(value->text);
}

// The tool's properties (qwen4_detector.py's _properties): its parameters schema's `properties` object, or none.
Json tool_properties(const ToolCallOutputContract& contract, std::string_view name) {
    for (const auto& tool : contract.tools) {
        if (tool.name != name) { continue; }
        const Json parameters = Json::parse(tool.schema_json, nullptr, false);
        if (!parameters.is_object()) { return Json::object(); }
        const auto properties = parameters.find("properties");
        return properties != parameters.end() && properties->is_object() ? *properties : Json::object();
    }
    return Json::object();
}

// qwen4_detector.py's _decode_call over BODY (after its `\r\n` became `\n`).
std::string decode_arguments(std::string_view body, const Json& properties) {
    std::vector<std::pair<std::string, std::string>> arguments; // in first-seen order; a repeat replaces the value
    std::size_t pos = 0;
    for (std::size_t tag = body.find(kParameterOpen); tag != std::string_view::npos;
         tag = body.find(kParameterOpen, tag + 1)) {
        if (tag < pos) { continue; }
        // `(?:^|\r?\n)` right before the tag, starting at or after the search position.
        const bool at_start = tag == 0 && pos == 0;
        const bool after_lf = tag >= 1 && body[tag - 1] == '\n' && tag - 1 >= pos;
        if (!at_start && !after_lf) { continue; }
        const auto [key_end, key_break] = tag_end(body, tag + kParameterOpen.size());
        if (key_end == std::string_view::npos) { continue; }
        const std::size_t value_start = key_end + 1 + key_break;
        std::size_t value_end = std::string_view::npos, match_end = 0;
        for (std::size_t close = body.find(kParameterClose, value_start); close != std::string_view::npos;
             close = body.find(kParameterClose, close + 1)) {
            if (close == 0 || body[close - 1] != '\n' || close - 1 < value_start) { continue; }
            value_end = close >= 2 && body[close - 2] == '\r' && close - 2 >= value_start ? close - 2 : close - 1;
            match_end = close + kParameterClose.size();
            break;
        }
        if (value_end == std::string_view::npos) { continue; }
        const std::string key(body.substr(tag + kParameterOpen.size(), key_end - tag - kParameterOpen.size()));
        const auto schema = properties.find(key);
        std::string value = decode_value(body.substr(value_start, value_end - value_start),
                                         schema != properties.end() ? schema_type(*schema) : std::nullopt);
        const auto existing = std::find_if(arguments.begin(), arguments.end(),
                                           [&](const auto& argument) { return argument.first == key; });
        if (existing != arguments.end()) {
            existing->second = std::move(value);
        } else {
            arguments.emplace_back(key, std::move(value));
        }
        pos = match_end;
    }
    std::string json = "{";
    for (std::size_t i = 0; i < arguments.size(); ++i) {
        if (i != 0) { json += ','; }
        json += json_string(arguments[i].first);
        json += ':';
        json += arguments[i].second;
    }
    json += '}';
    return json;
}

} // namespace

std::vector<GeneratedToolCall> parse_qwen4_reference_calls(std::string_view region,
                                                           const ToolCallOutputContract& contract) {
    std::vector<GeneratedToolCall> calls;
    std::size_t pos = 0;
    for (std::size_t open = region.find(kQwen4ReferenceOpen, pos); open != std::string_view::npos;
         open = region.find(kQwen4ReferenceOpen, pos)) {
        pos                    = open + 1; // a failed match: the next search starts after this opener
        const std::size_t head = open + kQwen4ReferenceOpen.size();
        const std::size_t lb   = line_break_at(region, head);
        if (lb == 0 || !starts_at(region, head + lb, kFunctionOpen)) { continue; }
        const std::size_t name_start          = head + lb + kFunctionOpen.size();
        const auto [name_end, name_break]     = tag_end(region, name_start);
        if (name_end == std::string_view::npos) { continue; }
        const std::size_t body_start = name_end + 1 + name_break;
        std::size_t body_end = std::string_view::npos, match_end = 0;
        for (std::size_t close = region.find(kFunctionClose, body_start); close != std::string_view::npos;
             close = region.find(kFunctionClose, close + 1)) {
            const std::size_t after = close + kFunctionClose.size();
            const std::size_t brk   = line_break_at(region, after);
            if (brk != 0 && starts_at(region, after + brk, kToolClose)) {
                body_end  = close;
                match_end = after + brk + kToolClose.size();
                break;
            }
        }
        if (body_end == std::string_view::npos) { continue; }
        pos                         = match_end;
        const std::string_view name = python_strip(region.substr(name_start, name_end - name_start));
        if (name.empty()) { continue; }
        const std::string body = replace_crlf(region.substr(body_start, body_end - body_start));
        calls.push_back({.name = std::string(name), .arguments_json = decode_arguments(body, tool_properties(contract, name))});
    }
    return calls;
}

std::size_t qwen4_reference_partial_open(std::string_view text) noexcept {
    for (std::size_t length = std::min(text.size(), kQwen4ReferenceOpen.size() - 1); length != 0; --length) {
        if (text.ends_with(kQwen4ReferenceOpen.substr(0, length))) { return length; }
    }
    return 0;
}

} // namespace infernix::models::qwen3_5::frontend
