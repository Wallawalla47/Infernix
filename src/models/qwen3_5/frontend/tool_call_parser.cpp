#include "models/qwen3_5/frontend/tool_call_parser.h"
#include "models/qwen3_5/frontend/call_framing.h"
#include "models/qwen3_5/frontend/reasoning_framing.h"
#include "models/output_text.h"
#include "text/json_input.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace infernix::models::qwen3_5::frontend {
namespace {

using Json                = nlohmann::json;
using Contract            = ToolCallOutputContract;
using FallbackReason      = ToolCallParseFallbackReason;
using NormalizationPolicy = Contract::NormalizationPolicy;
using SchemaType          = Contract::SchemaType;
using TypeSet             = Contract::TypeSet;

// The closers of the calls bare markers open (CallMarkers::bare_close names the one for its marker).
constexpr std::string_view kFunctionClose      = "</function>";
constexpr std::string_view kInvokeClose        = "</invoke>";
constexpr std::string_view kFunctionCallsClose = "</function_calls>";
// The last two tags of a call with parameters before its `</tool_call>` (SpanCalls).
constexpr std::string_view kLastTags = "</parameter></function>";

struct RawParameter {
    std::string_view name;
    std::string_view value;
};

struct RawToolCall {
    std::string_view name;
    std::vector<RawParameter> parameters;
    // Tolerant mode repaired its opener or kept an undeclared name the strict parser rejects.
    bool repaired = false;
    // Tolerant mode: the text ended inside the call's arguments (inside a value, or before the
    // function's closing tag), so they may be incomplete.
    bool cut = false;
};

// A parameter value a region's parse read, as offsets [begin, end) of the whole text.
struct ValueSpan {
    std::size_t begin = 0;
    std::size_t end   = 0;
};

enum class JsonValueKind : std::uint8_t {
    Null,
    Boolean,
    Integer,
    Number,
    String,
    Object,
    Array,
};

enum class ParameterNormalization : std::uint8_t {
    Emitted,
    Omitted,
    SchemaMismatch,
};

struct NormalizedParameter {
    ParameterNormalization disposition = ParameterNormalization::Emitted;
    std::string json_value;
};

// White space between a call's tags, a hidden close (kHiddenClose) included.
constexpr bool is_format_whitespace(char byte) {
    return byte == ' ' || byte == '\t' || byte == '\r' || byte == '\n' || byte == kHiddenClose;
}

constexpr bool is_ascii_digit(char byte) { return byte >= '0' && byte <= '9'; }

constexpr bool is_ascii_alphanumeric(char byte) {
    return (byte >= 'a' && byte <= 'z') || (byte >= 'A' && byte <= 'Z') || is_ascii_digit(byte);
}

std::string_view trim_format_whitespace(std::string_view text) {
    std::size_t begin = 0;
    while (begin < text.size() && is_format_whitespace(text[begin])) { ++begin; }
    std::size_t end = text.size();
    while (end > begin && is_format_whitespace(text[end - 1])) { --end; }
    return text.substr(begin, end - begin);
}

std::string rtrim_format_whitespace(std::string_view text) {
    std::size_t end = text.size();
    while (end != 0 && is_format_whitespace(text[end - 1])) { --end; }
    return std::string(text.substr(0, end));
}

void skip_format_whitespace(std::string_view text, std::size_t& pos) {
    while (pos < text.size() && is_format_whitespace(text[pos])) { ++pos; }
}

bool starts_with_at(std::string_view text, std::size_t pos, std::string_view prefix) {
    return pos <= text.size() && text.substr(pos, prefix.size()) == prefix;
}

std::string_view unquote(std::string_view str) {
    str = trim_format_whitespace(str);
    if (str.size() >= 2) {
        if ((str.front() == '"' && str.back() == '"') ||
            (str.front() == '\'' && str.back() == '\'')) {
            return trim_format_whitespace(str.substr(1, str.size() - 2));
        }
    }
    return str;
}

std::string_view extract_name_from_tag_header(std::string_view header) {
    header = trim_format_whitespace(header);
    if (header.starts_with('=')) {
        return unquote(header.substr(1));
    }
    for (std::size_t i = 0; i < header.size();) {
        if (is_format_whitespace(header[i])) {
            ++i;
            continue;
        }
        const std::size_t attr_begin = i;
        while (i < header.size() && header[i] != '=' && !is_format_whitespace(header[i]) && header[i] != '>') {
            ++i;
        }
        const std::string_view attr_name = header.substr(attr_begin, i - attr_begin);
        skip_format_whitespace(header, i);
        if (i < header.size() && header[i] == '=') {
            ++i;
            skip_format_whitespace(header, i);
            if (i >= header.size()) break;
            std::string_view val;
            if (header[i] == '"' || header[i] == '\'') {
                const char q = header[i];
                const std::size_t q_start = i + 1;
                const std::size_t q_end = header.find(q, q_start);
                if (q_end != std::string_view::npos) {
                    val = header.substr(q_start, q_end - q_start);
                    i = q_end + 1;
                } else {
                    val = header.substr(q_start);
                    i = header.size();
                }
            } else {
                const std::size_t val_begin = i;
                while (i < header.size() && !is_format_whitespace(header[i]) && header[i] != '/' && header[i] != '>') {
                    ++i;
                }
                val = header.substr(val_begin, i - val_begin);
            }
            if (attr_name == "name") {
                return val;
            }
        }
    }
    return unquote(header);
}

bool is_param_open_at(std::string_view text, std::size_t pos, std::size_t& tag_end) {
    std::size_t header_begin = 0;
    if (starts_with_at(text, pos, "<parameter")) {
        header_begin = pos + 10;
    } else if (starts_with_at(text, pos, "<param")) {
        header_begin = pos + 6;
    } else {
        return false;
    }
    if (header_begin >= text.size()) { return false; }
    if (text[header_begin] != '=' && text[header_begin] != ' ' && text[header_begin] != '\t' &&
        text[header_begin] != '\r' && text[header_begin] != '\n' && text[header_begin] != '>') {
        return false;
    }
    const std::size_t end = text.find('>', header_begin);
    if (end != std::string_view::npos && end != header_begin) {
        tag_end = end;
        return true;
    }
    return false;
}

// The length of the longest suffix of `value` that begins the parameter closer `close` with its line break
// (`\n</parameter>`) without completing it: what is left of the closer where the output was cut inside it, or
// of a closer that lost its `>`. 0 when there is none.
std::size_t closer_fragment_length(std::string_view value, std::string_view close) {
    const std::string closer = "\n" + std::string(close);
    for (std::size_t n = std::min(value.size(), closer.size() - 1); n != 0; --n) {
        if (value.ends_with(std::string_view(closer).substr(0, n))) { return n; }
    }
    return 0;
}

// The wrapper-less openers agent harnesses drift into. They have no token of their own, so free
// output reads them by their spelling; a constrained grammar emits only the `<tool_call>` token,
// so constrained content that spells one of them stays content.
static constexpr std::string_view kBareToolMarkers[] = {
    "<function_calls>",
    "<function=",
    "<function ",
    "<function>",
    "<function=\"",
    "<function=\'",
    "<invoke=",
    "<invoke ",
    "<invoke>",
    "<invoke=\"",
    "<invoke=\'",
};

bool is_prefix_of_bare_marker(std::string_view prefix) {
    for (const auto& marker : kBareToolMarkers) {
        if (marker.starts_with(prefix)) { return true; }
    }
    return false;
}

bool matches_bare_marker(std::string_view text) {
    for (const auto& marker : kBareToolMarkers) {
        if (text.starts_with(marker)) { return true; }
    }
    return false;
}

bool valid_function_name(std::string_view name, std::size_t max_name_length) {
    return !name.empty() && name.size() <= max_name_length && std::all_of(name.begin(), name.end(), function_name_byte);
}

constexpr std::uint8_t type_bit(SchemaType type) { return static_cast<std::uint8_t>(type); }

constexpr bool admits_type(TypeSet types, SchemaType type) {
    return (types.bits & type_bit(type)) != 0;
}

const Contract::Tool* find_tool_contract(const Contract& contract, std::string_view tool_name) {
    const auto tool =
        std::find_if(contract.tools.begin(), contract.tools.end(),
                     [&](const auto& candidate) { return candidate.name == tool_name; });
    return tool == contract.tools.end() ? nullptr : &*tool;
}

const Contract::Parameter* find_parameter_contract(const Contract::Tool& tool,
                                                   std::string_view parameter_name) {
    const auto parameter =
        std::find_if(tool.parameters.begin(), tool.parameters.end(),
                     [&](const auto& candidate) { return candidate.name == parameter_name; });
    return parameter == tool.parameters.end() ? nullptr : &*parameter;
}

std::string_view remove_parameter_framing_newlines(std::string_view text) {
    std::size_t begin = 0;
    std::size_t end   = text.size();
    if (text.starts_with("\r\n")) {
        begin = 2;
    } else if (text.starts_with('\n')) {
        begin = 1;
    }
    if (end >= begin + 2 && text.substr(end - 2, 2) == "\r\n") {
        end -= 2;
    } else if (end > begin && text[end - 1] == '\n') {
        --end;
    }
    return text.substr(begin, end - begin);
}

bool ascii_case_equal(std::string_view text, std::string_view lowercase) {
    if (text.size() != lowercase.size()) { return false; }
    for (std::size_t i = 0; i < text.size(); ++i) {
        char byte = text[i];
        if (byte >= 'A' && byte <= 'Z') { byte = static_cast<char>(byte + ('a' - 'A')); }
        if (byte != lowercase[i]) { return false; }
    }
    return true;
}

bool json_number_is_integer(std::string_view number) {
    std::size_t pos = number.starts_with('-') ? 1 : 0;
    if (pos >= number.size()) { return false; }

    const std::size_t integer_begin = pos;
    while (pos < number.size() && is_ascii_digit(number[pos])) { ++pos; }
    const std::size_t integer_end = pos;

    std::size_t fraction_begin = pos;
    std::size_t fraction_end   = pos;
    if (pos < number.size() && number[pos] == '.') {
        fraction_begin = ++pos;
        while (pos < number.size() && is_ascii_digit(number[pos])) { ++pos; }
        fraction_end = pos;
    }

    bool exponent_negative     = false;
    std::size_t exponent_value = 0;
    if (pos < number.size() && (number[pos] == 'e' || number[pos] == 'E')) {
        ++pos;
        if (pos < number.size() && (number[pos] == '+' || number[pos] == '-')) {
            exponent_negative = number[pos] == '-';
            ++pos;
        }
        const std::size_t cap = number.size();
        while (pos < number.size() && is_ascii_digit(number[pos])) {
            const std::size_t digit = static_cast<std::size_t>(number[pos] - '0');
            if (exponent_value != cap) {
                if (exponent_value > cap / 10 || (exponent_value == cap / 10 && digit > cap % 10)) {
                    exponent_value = cap;
                } else {
                    exponent_value = exponent_value * 10 + digit;
                }
            }
            ++pos;
        }
    }
    if (integer_begin == integer_end || pos != number.size()) { return false; }

    bool coefficient_is_zero   = true;
    std::size_t trailing_zeros = 0;
    const auto observe_digit   = [&](char digit) {
        if (digit == '0') {
            ++trailing_zeros;
        } else {
            coefficient_is_zero = false;
            trailing_zeros      = 0;
        }
    };
    for (std::size_t i = integer_begin; i < integer_end; ++i) { observe_digit(number[i]); }
    for (std::size_t i = fraction_begin; i < fraction_end; ++i) { observe_digit(number[i]); }
    if (coefficient_is_zero) { return true; }

    const std::size_t fraction_digits = fraction_end - fraction_begin;
    if (!exponent_negative) {
        if (exponent_value >= fraction_digits) { return true; }
        return fraction_digits - exponent_value <= trailing_zeros;
    }
    if (exponent_value > trailing_zeros) { return false; }
    return fraction_digits <= trailing_zeros - exponent_value;
}

bool classify_json_value(std::string_view value, JsonValueKind& kind) {
    if (value.empty() || !Json::accept(value.begin(), value.end())) { return false; }
    switch (value.front()) {
    case 'n':
        kind = JsonValueKind::Null;
        return true;
    case 't':
    case 'f':
        kind = JsonValueKind::Boolean;
        return true;
    case '"':
        kind = JsonValueKind::String;
        return true;
    case '{':
        kind = JsonValueKind::Object;
        return true;
    case '[':
        kind = JsonValueKind::Array;
        return true;
    default:
        if (value.front() == '-' || is_ascii_digit(value.front())) {
            kind = json_number_is_integer(value) ? JsonValueKind::Integer : JsonValueKind::Number;
            return true;
        }
        return false;
    }
}

bool admits_value(TypeSet types, JsonValueKind kind) {
    switch (kind) {
    case JsonValueKind::Null:
        return admits_type(types, SchemaType::Null);
    case JsonValueKind::Boolean:
        return admits_type(types, SchemaType::Boolean);
    case JsonValueKind::Integer:
        return admits_type(types, SchemaType::Integer) || admits_type(types, SchemaType::Number);
    case JsonValueKind::Number:
        return admits_type(types, SchemaType::Number);
    case JsonValueKind::String:
        return admits_type(types, SchemaType::String);
    case JsonValueKind::Object:
        return admits_type(types, SchemaType::Object);
    case JsonValueKind::Array:
        return admits_type(types, SchemaType::Array);
    }
    return false;
}

// Model bytes need not be valid UTF-8 (a recovered call can end inside a sequence): invalid
// sequences encode as U+FFFD instead of throwing.
std::string encode_json_string(std::string_view value) {
    return Json(std::string(value)).dump(-1, ' ', false, Json::error_handler_t::replace);
}

// A model writing an array or object argument often puts a real line break (or tab) inside one of
// its strings, a multi-line edit for example, which strict JSON refuses (Strata #4630). The value
// with the control bytes inside its string literals escaped is the one the model meant; nullopt
// when there were none.
std::optional<std::string> escape_string_controls(std::string_view value) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(value.size() + 16);
    bool in_string = false, escaped = false, changed = false;
    for (const char c : value) {
        const auto byte = static_cast<unsigned char>(c);
        if (!in_string) {
            in_string = c == '"';
        } else if (escaped) {
            escaped = false;
        } else if (c == '\\') {
            escaped = true;
        } else if (c == '"') {
            in_string = false;
        } else if (byte < 0x20) {
            changed = true;
            switch (c) {
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            default:
                out += "\\u00";
                out.push_back(kHex[byte >> 4U]);
                out.push_back(kHex[byte & 15U]);
            }
            continue;
        }
        out.push_back(c);
    }
    if (!changed) { return std::nullopt; }
    return out;
}

// The deepest array / object nesting a generated argument value keeps as JSON. The server builds JSON trees from a
// call's arguments (Anthropic `input`, hosted tools) and serializes them recursively, so a degenerate value nested
// thousands deep could exhaust a server thread's stack; real arguments stay far below it (candidates LE-14).
constexpr std::size_t kMaxArgumentNesting = text::kMaxJsonNesting;

std::size_t json_nesting(std::string_view value) noexcept { return text::json_text_nesting(value); }

// Strict JSON first; an array or object refused only for control bytes inside its strings is read
// with them escaped.
std::optional<std::string> parse_json_value(std::string_view value, JsonValueKind& kind) {
    if (classify_json_value(value, kind)) { return std::string(value); }
    if (value.empty() || (value.front() != '[' && value.front() != '{')) { return std::nullopt; }
    auto escaped = escape_string_controls(value);
    if (escaped && classify_json_value(*escaped, kind)) { return escaped; }
    return std::nullopt;
}

// A letter, digit or `_`, or a byte of a non-ASCII character (a Hebrew letter, say).
constexpr bool is_word_byte(char byte) {
    return is_ascii_alphanumeric(byte) || byte == '_' || static_cast<unsigned char>(byte) >= 0x80U;
}

// A model writing an array or object argument sometimes leaves a quote inside one of its strings
// unescaped: a Hebrew abbreviation (its quote between two letters) or 5"x7 (SGLang #49875: every
// failed call of one fine-tune). A JSON quote never has a word character on both sides, so the value
// with each such quote escaped is the one the model meant; nullopt when there is none. One linear
// pass, applied once.
std::optional<std::string> escape_inner_quotes(std::string_view value) {
    std::string out;
    bool changed = false;
    for (std::size_t i = 0; i < value.size(); ++i) {
        if (value[i] == '"' && i != 0 && i + 1 < value.size() && is_word_byte(value[i - 1]) &&
            is_word_byte(value[i + 1])) {
            if (!changed) {
                out.reserve(value.size() + 8);
                out.assign(value.substr(0, i));
                changed = true;
            }
            out += "\\\"";
            continue;
        }
        if (changed) { out.push_back(value[i]); }
    }
    if (!changed) { return std::nullopt; }
    return out;
}

NormalizedParameter normalize_declared_parameter(std::string_view encoded_value, TypeSet types,
                                                bool nullable = false) {
    const std::string_view framed = remove_parameter_framing_newlines(encoded_value);
    if (admits_type(types, SchemaType::String) || nullable) {
        // A string that may be null is raw text: `null` is the null value (BX-06), anything else text.
        if ((nullable || admits_type(types, SchemaType::Null)) && trim_format_whitespace(framed) == "null") {
            return {.json_value = "null"};
        }
        return {.json_value = encode_json_string(framed)};
    }

    const std::string_view value = trim_format_whitespace(framed);
    if (value.empty()) { return {.disposition = ParameterNormalization::Omitted}; }

    JsonValueKind kind;
    if (auto json = parse_json_value(value, kind)) {
        if (json_nesting(*json) > kMaxArgumentNesting) {
            return {.disposition = ParameterNormalization::SchemaMismatch, .json_value = encode_json_string(framed)};
        }
        return {.disposition = admits_value(types, kind) ? ParameterNormalization::Emitted
                                                         : ParameterNormalization::SchemaMismatch,
                .json_value  = std::move(*json)};
    }

    // An array or object the type admits, refused only for quotes inside its strings (ZD-43).
    if (admits_type(types, SchemaType::Object) || admits_type(types, SchemaType::Array)) {
        if (const auto repaired = escape_inner_quotes(value)) {
            if (auto json = parse_json_value(*repaired, kind);
                json && (kind == JsonValueKind::Object || kind == JsonValueKind::Array) && admits_value(types, kind) &&
                json_nesting(*json) <= kMaxArgumentNesting) {
                return {.json_value = std::move(*json)};
            }
        }
    }
    if (admits_type(types, SchemaType::Boolean)) {
        if (ascii_case_equal(value, "true")) { return {.json_value = "true"}; }
        if (ascii_case_equal(value, "false")) { return {.json_value = "false"}; }
    }
    // Python's `None` where the type admits null (ZH-06), in any case as booleans are.
    if (admits_type(types, SchemaType::Null) && ascii_case_equal(value, "none")) { return {.json_value = "null"}; }
    return {.disposition = ParameterNormalization::SchemaMismatch,
            .json_value  = encode_json_string(framed)};
}

NormalizedParameter normalize_parameter(std::string_view encoded_value,
                                        const Contract::Parameter* parameter) {
    if (parameter != nullptr && (parameter->policy == NormalizationPolicy::DeclaredTypes || parameter->nullable)) {
        return normalize_declared_parameter(encoded_value, parameter->types, parameter->nullable);
    }

    // Only the test for JSON leaves out the white space around the value; one that is text keeps it, as a declared string
    // does (an edit's indentation, a file's last line break).
    const std::string_view framed = remove_parameter_framing_newlines(encoded_value);
    const std::string_view value  = trim_format_whitespace(framed);
    // JSON nested past kMaxArgumentNesting stays text: a JSON string, never a tree too deep to serialize.
    const auto json_or_text = [&](std::string json) -> NormalizedParameter {
        if (json_nesting(json) > kMaxArgumentNesting) {
            return {.disposition = ParameterNormalization::SchemaMismatch, .json_value = encode_json_string(framed)};
        }
        return {.json_value = std::move(json)};
    };
    if (Json::accept(value.begin(), value.end())) { return json_or_text(std::string(value)); }
    JsonValueKind kind;
    if (auto json = parse_json_value(value, kind)) { return json_or_text(std::move(*json)); }
    return {.json_value = encode_json_string(framed)};
}

// Parses one region of generated text. `tool_calls` are the `<tool_call>` token offsets of the
// whole text the region starts at `base` of.
class QwenToolRegionParser {
public:
    // `keep_cut_call`: the generation was cut short (output or context budget, cancellation), so in
    // tolerant mode a final call the cut left inside its arguments is kept as a truncation.
    QwenToolRegionParser(std::string_view text, std::span<const std::size_t> tool_calls,
                         std::size_t base, std::size_t max_name_length, const Contract& contract,
                         bool tolerant, bool keep_cut_call = false)
        : text_(text), tool_calls_(tool_calls), base_(base), max_name_length_(max_name_length),
          contract_(contract), tolerant_(tolerant), keep_cut_call_(keep_cut_call) {}

    [[nodiscard]] std::uint32_t duplicate_parameters_repaired() const noexcept {
        return duplicate_parameters_repaired_;
    }

    // The parameter values the parse read; a value nothing closed runs as far as it can (unclosed_value_end).
    [[nodiscard]] std::span<const ValueSpan> value_spans() const noexcept { return values_; }

    FallbackReason parse(std::vector<RawToolCall>& calls) {
        std::size_t pos = 0;
        for (;;) {
            skip_format_whitespace(text_, pos);
            if (pos == text_.size()) {
                return calls.empty() ? FallbackReason::MalformedStructure : FallbackReason::None;
            }
            if (tool_call_at(pos)) {
                const FallbackReason terminal = parse_tool_call(pos, calls);
                if (terminal != FallbackReason::None) { return terminal; }
            } else if (starts_with_at(text_, pos, "<function_calls>")) {
                pos += 16;
                bool had_calls = false;
                for (;;) {
                    skip_format_whitespace(text_, pos);
                    if (consume(pos, kFunctionCallsClose)) { break; }
                    if (pos == text_.size()) {
                        // Tolerant: an unclosed wrapper after one or more complete calls is a
                        // truncation; the strict parser keeps the hard structural failure.
                        if (tolerant_ && had_calls) { return FallbackReason::TruncatedTail; }
                        return FallbackReason::MalformedStructure;
                    }
                    RawToolCall call;
                    const FallbackReason terminal = finish_call(calls, call, parse_function(pos, call));
                    if (terminal != FallbackReason::None) { return terminal; }
                    had_calls = true;
                }
                if (!had_calls) { return FallbackReason::MalformedStructure; }
            } else if (starts_with_at(text_, pos, "<function") || starts_with_at(text_, pos, "<invoke")) {
                RawToolCall call;
                const FallbackReason terminal = finish_call(calls, call, parse_function(pos, call));
                if (terminal != FallbackReason::None) { return terminal; }
            } else {
                // Tolerant: a trailing suffix after one or more complete calls is discarded
                // rather than failing the whole output.
                if (tolerant_ && !calls.empty()) { return FallbackReason::TruncatedTail; }
                return calls.empty() ? FallbackReason::MalformedStructure
                                     : FallbackReason::TrailingContent;
            }
        }
    }

private:
    bool consume(std::size_t& pos, std::string_view token) const {
        if (!starts_with_at(text_, pos, token)) { return false; }
        pos += token.size();
        return true;
    }

    // Whether the model's `<tool_call>` token starts at `pos`; its spelling alone opens nothing.
    bool tool_call_at(std::size_t pos) const {
        return std::binary_search(tool_calls_.begin(), tool_calls_.end(), base_ + pos);
    }

    // True when nothing but trailing whitespace remains after `pos` in the tool region.
    bool at_region_end(std::size_t pos) const {
        std::size_t at = pos;
        skip_format_whitespace(text_, at);
        return at == text_.size();
    }

    // Applies tolerant recovery to a sub-parse result and reports whether parse() should
    // terminate. In tolerant mode, a malformed suffix after one or more complete calls is
    // discarded, and a single truncated final call whose name and at least one parameter are
    // complete is retained; the recovered calls are never demoted to text. A call whose arguments
    // the text ended inside is retained only when the generation was cut short: the model ending
    // its turn there (a stop token or stop string inside a value) wrote no complete call, and
    // running it would run a truncated command (vLLM #65693). The strict parser returns the raw
    // failure unchanged.
    FallbackReason finish_call(std::vector<RawToolCall>& calls, RawToolCall& call,
                               FallbackReason failure) {
        if (failure == FallbackReason::None) {
            calls.push_back(std::move(call));
            return FallbackReason::None;
        }
        if (tolerant_ && !calls.empty()) { return FallbackReason::TruncatedTail; }
        if (tolerant_ && failure == FallbackReason::TruncatedTail && calls.empty() &&
            !call.parameters.empty() && (!call.cut || keep_cut_call_)) {
            calls.push_back(std::move(call));
            return FallbackReason::TruncatedTail;
        }
        return failure;
    }

    // One `<tool_call>` wrapper: one function, or several in a row before its closer, each a call. Qwen models
    // sometimes write several functions inside one wrapper (candidates WD-43; vLLM #43713: 6-7 % of Qwen3.6-27B agent
    // trials); before, the region became text (strict) or kept only the first call (tolerant). Returns parse()'s
    // terminal (None: the wrapper closed and its calls are in `calls`).
    FallbackReason parse_tool_call(std::size_t& pos, std::vector<RawToolCall>& calls) {
        if (!tool_call_at(pos)) { return finish_failed(calls, FallbackReason::MalformedStructure); }
        pos += kToolCallOpen.size();
        for (;;) {
            skip_format_whitespace(text_, pos);
            RawToolCall call;
            const FallbackReason failure = parse_function(pos, call);
            if (failure != FallbackReason::None) { return finish_call(calls, call, failure); }
            skip_format_whitespace(text_, pos);
            if (consume(pos, "</tool_call>")) { return finish_call(calls, call, FallbackReason::None); }
            if (starts_with_at(text_, pos, "<function") || starts_with_at(text_, pos, "<invoke")) {
                (void)finish_call(calls, call, FallbackReason::None);
                continue;
            }
            // Tolerant: a complete call may be followed by explanatory text, or the model may have
            // stopped at the end of its budget before the closing tag; the strict parser keeps the
            // hard structural failure.
            return finish_call(calls, call,
                               tolerant_ ? FallbackReason::TruncatedTail : FallbackReason::MalformedStructure);
        }
    }

    FallbackReason finish_failed(std::vector<RawToolCall>& calls, FallbackReason failure) {
        RawToolCall none;
        return finish_call(calls, none, failure);
    }

    FallbackReason parse_function(std::size_t& pos, RawToolCall& call) {
        std::size_t header_begin = 0;
        std::string_view fn_close = kFunctionClose;
        // A drifted opener that names no keyword (`<=NAME>`, `<function:NAME>`, a bare `<NAME>`)
        // is a call only for a declared tool; otherwise the region stays text.
        bool declared_only = false;
        // A bare `<NAME>` may also close as `</NAME>`.
        bool bare_name     = false;
        // The keyword ends where a name could not continue: `<function_lookup>` names a tool.
        const auto keyword_at = [&](std::size_t at, std::string_view keyword) {
            if (!starts_with_at(text_, at, keyword)) { return false; }
            const std::size_t next = at + keyword.size();
            return next >= text_.size() ||
                   (!is_ascii_alphanumeric(text_[next]) && text_[next] != '_' && text_[next] != '-');
        };
        // `<function:NAME>` is a drifted opener, not the keyword's header.
        const auto opener_at = [&](std::string_view keyword) {
            const std::size_t next = pos + keyword.size();
            return keyword_at(pos, keyword) && (next >= text_.size() || text_[next] != ':');
        };
        if (opener_at("<function")) {
            // `<function =NAME>` needs no repair: the header's leading whitespace is trimmed.
            header_begin = pos + 9;
            fn_close = kFunctionClose;
        } else if (opener_at("<invoke")) {
            header_begin = pos + 7;
            fn_close = kInvokeClose;
        } else if (tolerant_) {
            // Recover a malformed function opener after any run of leading '<' (dropped or
            // doubled) and a leaked ChatML turn marker:
            // - the 'function'/'invoke' keyword followed by '=', whitespace or ':' (`:` only for a
            //   declared name);
            // - no keyword: '=' and the name (`<=NAME>`), or the bare name (`<NAME>`), both only
            //   for a declared name and only after a '<' or the turn marker.
            // A form that yields no valid name is rejected by valid_function_name below, so prose
            // after a marker cannot pass.
            std::size_t scan = pos;
            while (scan < text_.size() && text_[scan] == '<') { ++scan; }
            if (starts_with_at(text_, scan, "|im_start|>")) { scan += 11; }
            const bool opened = scan != pos;
            std::size_t kw_len = 0;
            if (keyword_at(scan, "function")) { kw_len = 8; }
            else if (keyword_at(scan, "invoke")) { kw_len = 6; }
            const std::size_t after_kw = scan + kw_len;
            if (kw_len != 0 && after_kw < text_.size() &&
                (text_[after_kw] == '=' || text_[after_kw] == ':' ||
                 is_format_whitespace(text_[after_kw]))) {
                declared_only = text_[after_kw] == ':';
                header_begin  = text_[after_kw] == ':' || text_[after_kw] == '=' ? after_kw + 1
                                                                                 : after_kw;
                fn_close      = kw_len == 8 ? kFunctionClose : kInvokeClose;
            } else if (opened && scan < text_.size() && text_[scan] == '=') {
                declared_only = true;
                header_begin  = scan + 1;
            } else if (opened && scan < text_.size() &&
                       (is_ascii_alphanumeric(text_[scan]) || text_[scan] == '_')) {
                declared_only = true;
                bare_name     = true;
                header_begin  = scan;
            } else {
                return FallbackReason::MalformedStructure;
            }
            call.repaired = true;
        } else {
            return FallbackReason::MalformedStructure;
        }

        std::size_t tag_end = text_.find('>', header_begin);
        bool ws_boundary = false;
        // Tolerant: the model sometimes drops the '>' after the function name (for example a name
        // followed directly by a newline and a parameter tag). Recover by scanning the identifier
        // run and accepting it when format whitespace separates it from the next '<' or end of
        // region.
        if (tolerant_) {
            std::size_t scan = header_begin;
            while (scan < text_.size() && text_[scan] == '=') { ++scan; }
            const std::size_t ident_begin = scan;
            while (scan < text_.size() && scan - header_begin < max_name_length_) {
                const char byte = text_[scan];
                if (!is_ascii_alphanumeric(byte) && byte != '_' && byte != '-') { break; }
                ++scan;
            }
            if (scan > ident_begin && scan < text_.size() && is_format_whitespace(text_[scan]) &&
                (tag_end == std::string_view::npos || scan < tag_end)) {
                std::size_t after = scan;
                while (after < text_.size() && is_format_whitespace(text_[after])) { ++after; }
                if (after >= text_.size() || text_[after] == '<') {
                    tag_end       = scan;
                    ws_boundary   = true;
                    call.repaired = true;
                }
            }
        }
        if (tag_end == std::string_view::npos || tag_end == header_begin) {
            return FallbackReason::InvalidToolName;
        }
        const std::string_view header = text_.substr(header_begin, tag_end - header_begin);
        call.name = extract_name_from_tag_header(header);
        if (!valid_function_name(call.name, max_name_length_)) {
            return FallbackReason::InvalidToolName;
        }
        // Strict mode rejects a name outside the declared tool set, unless the client keeps tool
        // definitions out of the request (Contract::open_names). Tolerant mode keeps an otherwise
        // well-formed call structured and leaves the identity judgment to the consumer: leaking the
        // raw region to content would turn a valid call into prose.
        // A drifted opener without its keyword is too weak a signal for that: it is a call only for
        // a declared name.
        // A call rejected for its name alone still has its values read, for the spans a retry skips (a value of
        // it can quote calls too); the rejection is the call's failure whatever the read finds.
        current_tool_ = find_tool_contract(contract_, call.name);
        FallbackReason rejected = FallbackReason::None;
        if (current_tool_ == nullptr) {
            if (!tolerant_ && !contract_.open_names) { rejected = FallbackReason::UndeclaredTool; }
            else if (declared_only) { rejected = FallbackReason::MalformedStructure; }
            else if (!contract_.open_names) { call.repaired = true; }
        }
        const std::uint32_t repairs_before = duplicate_parameters_repaired_;
        const auto finish = [&](FallbackReason failure) {
            if (rejected == FallbackReason::None) { return failure; }
            duplicate_parameters_repaired_ = repairs_before;
            return rejected;
        };
        pos         = ws_boundary ? tag_end : tag_end + 1;
        bare_close_ = bare_name ? "</" + std::string(call.name) + ">" : std::string();

        for (;;) {
            skip_format_whitespace(text_, pos);
            if (consume(pos, fn_close)) {
                return finish(FallbackReason::None);
            }
            if (bare_name && starts_with_at(text_, pos, "</") &&
                starts_with_at(text_, pos + 2, call.name) &&
                starts_with_at(text_, pos + 2 + call.name.size(), ">")) {
                pos += call.name.size() + 3;
                return finish(FallbackReason::None);
            }
            // Tolerant: the region is exhausted after the last complete parameter (or ends inside
            // the function's closer or the next parameter's opener), so a missing function close is
            // a truncation, not a malformed structure. parse() retains the recovered parameters;
            // the strict parser still requires the closing tag.
            if (tolerant_ && (at_region_end(pos) || cut_token_at(pos))) {
                call.cut = true;
                return finish(FallbackReason::TruncatedTail);
            }
            const FallbackReason failure = parse_parameter(pos, call);
            if (failure != FallbackReason::None) { return finish(failure); }
        }
    }

    // Where a parameter's value ends, and where the parse goes on after its closer.
    struct ValueEnd {
        std::size_t value_end = 0;
        std::size_t resume    = 0;
        // Tolerant: no closer ended the value (the model skipped it, or it lost its `>`).
        bool repaired = false;
    };

    FallbackReason parse_parameter(std::size_t& pos, RawToolCall& call) {
        std::size_t header_begin = 0;
        std::string_view param_close = "</parameter>";
        if (starts_with_at(text_, pos, "<parameter")) {
            header_begin = pos + 10;
            param_close  = "</parameter>";
        } else if (starts_with_at(text_, pos, "<param")) {
            header_begin = pos + 6;
            param_close  = "</param>";
        } else if (std::size_t damaged_end = 0; damaged_param_open_at(pos, damaged_end)) {
            // Tolerant: `<=NAME>` reads as `<parameter=NAME>` (its header is "=NAME").
            header_begin  = pos + 1;
            param_close   = "</parameter>";
            call.repaired = true;
        } else {
            return FallbackReason::MalformedStructure;
        }

        const std::size_t tag_end = text_.find('>', header_begin);
        if (tag_end == std::string_view::npos || tag_end == header_begin) {
            return FallbackReason::MalformedStructure;
        }
        const std::string_view header = text_.substr(header_begin, tag_end - header_begin);
        const std::string_view name   = extract_name_from_tag_header(header);
        // A name holds no line break or `<` (nor does the grammar's): such a header is an opener that lost
        // its `>`, read up to a later tag's.
        if (name.empty() || name.find_first_of("\r\n<") != std::string_view::npos) {
            return FallbackReason::MalformedStructure;
        }

        const std::size_t value_begin = tag_end + 1;
        const std::optional<ValueEnd> end = find_parameter_close(value_begin, param_close, call, name);
        values_.push_back(
            ValueSpan{.begin = base_ + value_begin, .end = base_ + (end ? end->resume : unclosed_value_end(value_begin))});
        if (!end) {
            if (tolerant_) {
                // Tolerant: the region ends before the closing tag, so the output budget cut the
                // parameter value. Keep the value up to the cut (last occurrence wins, as with a
                // complete parameter), without what the cut left of its closer (ZD-42: a line break
                // and `</param`, say), and flag the tail; the strict parser keeps the hard structural
                // failure.
                std::string_view partial = text_.substr(value_begin, text_.size() - value_begin);
                partial.remove_suffix(closer_fragment_length(partial, param_close));
                const auto existing = std::find_if(call.parameters.begin(), call.parameters.end(),
                                                   [&](const RawParameter& candidate) { return candidate.name == name; });
                if (existing != call.parameters.end()) {
                    existing->value = partial;
                    ++duplicate_parameters_repaired_;
                } else {
                    call.parameters.push_back(RawParameter{.name = name, .value = partial});
                }
                call.cut = true;
                pos      = text_.size();
                return FallbackReason::TruncatedTail;
            }
            return FallbackReason::MalformedStructure;
        }
        const std::string_view value = text_.substr(value_begin, end->value_end - value_begin);
        if (end->repaired) { call.repaired = true; }

        const auto existing =
            std::find_if(call.parameters.begin(), call.parameters.end(),
                         [&](const RawParameter& candidate) { return candidate.name == name; });

        // Last occurrence wins, as it would in JSON object syntax, rather than discarding an
        // otherwise well-formed call.
        if (existing != call.parameters.end()) {
            existing->value = value;
            ++duplicate_parameters_repaired_;
        } else {
            call.parameters.push_back(RawParameter{.name = name, .value = value});
        }
        pos = end->resume;
        return FallbackReason::None;
    }

    // After a parameter's closer the grammar continues with another parameter, the function's
    // closer, or (for an output cut short) the region end, which may fall inside that token. A
    // closer followed by anything else is text the value quotes, such as a command that echoes
    // tool markup.
    bool closes_parameter(std::size_t pos) const {
        skip_format_whitespace(text_, pos);
        std::size_t tag_end = 0;
        return pos >= text_.size() || is_param_open_at(text_, pos, tag_end) || damaged_param_open_at(pos, tag_end) ||
               starts_with_at(text_, pos, "</function>") || starts_with_at(text_, pos, "</invoke>") ||
               (!bare_close_.empty() && starts_with_at(text_, pos, bare_close_)) || cut_token_at(pos);
    }

    // Whether the region from `pos` (format whitespace aside) is a token the grammar continues with
    // after a parameter's closer, which the region's end cut: a proper prefix of the function's closer
    // or of a parameter opener, or a parameter opener without its `>`.
    bool cut_token_at(std::size_t pos) const {
        skip_format_whitespace(text_, pos);
        if (pos >= text_.size()) { return false; }
        const std::string_view rest = text_.substr(pos);
        const auto cut_inside       = [&](std::string_view token) {
            return rest.size() < token.size() && token.starts_with(rest);
        };
        return cut_inside("</function>") || cut_inside("</invoke>") || (!bare_close_.empty() && cut_inside(bare_close_)) ||
               cut_inside("<parameter") ||
               (rest.starts_with("<param") && rest.find_first_of(">\n") == std::string_view::npos);
    }

    // Where a value nothing closes can end at the latest: at the call's own closing lines where the output
    // ends or another call begins, outside the calls the value quotes (a `<tool_call>` token and a function
    // opener, up to its `</tool_call>`); else at the region's end. A value whose closer the model skipped
    // before its call's closing lines ends there, and a later call stays a candidate.
    std::size_t unclosed_value_end(std::size_t value_begin) const {
        for (std::size_t scan = value_begin; scan < text_.size();) {
            if (quoted_call_at(scan)) {
                scan = quoted_call_end(scan);
                if (scan == std::string_view::npos) { break; }
                continue;
            }
            if (text_[scan] == '<') {
                const std::size_t after = after_call_close(scan);
                if (after != std::string_view::npos && call_boundary(after)) { return scan; }
            }
            ++scan;
        }
        return text_.size();
    }

    // Where the call's own closers that follow `pos` (whitespace between) end: the function close,
    // then any call and wrapper closes; npos when no function close follows.
    std::size_t after_call_close(std::size_t pos) const {
        skip_format_whitespace(text_, pos);
        if (!consume(pos, "</function>") && !consume(pos, "</invoke>") &&
            (bare_close_.empty() || !consume(pos, bare_close_))) {
            return std::string_view::npos;
        }
        for (;;) {
            skip_format_whitespace(text_, pos);
            if (!consume(pos, "</tool_call>") && !consume(pos, "</function_calls>")) { return pos; }
        }
    }

    // Whether the output ends at `pos`, or another call begins there.
    bool call_boundary(std::size_t pos) const {
        skip_format_whitespace(text_, pos);
        return pos >= text_.size() || tool_call_at(pos) || starts_with_at(text_, pos, "<function") ||
               starts_with_at(text_, pos, "<invoke");
    }

    // A closer at `scan` that the call's own closers follow, and then text that is no other call,
    // quotes those closing lines (a document showing a call's format) when a later closer ends the
    // call at a boundary: the value goes on. The search skips the calls the value quotes (a
    // `<tool_call>` token and a function opener, up to its `</tool_call>`) and stops at any other
    // `<tool_call>` token, a later call's. The constrained grammar reads them the same way.
    bool quoted_call_close(std::size_t scan, std::string_view required_close) const {
        const std::size_t after = after_call_close(scan + required_close.size());
        if (after == std::string_view::npos || call_boundary(after)) { return false; }
        for (std::size_t later = after;;) {
            const auto token             = std::lower_bound(tool_calls_.begin(), tool_calls_.end(), base_ + later);
            const std::size_t next_token = token == tool_calls_.end() ? text_.size() : *token - base_;
            const std::size_t close      = text_.find(required_close, later);
            if (close < next_token) {
                const std::size_t end = after_call_close(close + required_close.size());
                if (end != std::string_view::npos && call_boundary(end)) { return true; }
                later = close + required_close.size();
                continue;
            }
            if (next_token >= text_.size() || !quoted_call_at(next_token)) { return false; }
            later = quoted_call_end(next_token);
            if (later == std::string_view::npos) { return false; }
        }
    }

    // Tolerant: a parameter opener that lost its keyword, `<=NAME>`, for a parameter the call's tool
    // declares (Strata PR #3960: drifting low-bit quants write it after a `</parameter>`). Without
    // the repair the previous `</parameter>` is followed by no grammar token, so the next parameter
    // ends up inside the previous value. A name the tool does not declare stays value text.
    bool damaged_param_open_at(std::size_t pos, std::size_t& tag_end) const {
        if (!tolerant_ || current_tool_ == nullptr || !starts_with_at(text_, pos, "<=")) { return false; }
        const std::size_t limit = std::min(text_.size(), pos + 2 + max_name_length_ + 1);
        std::size_t end         = pos + 2;
        while (end < limit && text_[end] != '>' && text_[end] != '<' && text_[end] != '\n') { ++end; }
        if (end >= limit || text_[end] != '>' || end == pos + 2) { return false; }
        const std::string_view name = extract_name_from_tag_header(text_.substr(pos + 1, end - pos - 1));
        if (name.empty() || find_parameter_contract(*current_tool_, name) == nullptr) { return false; }
        tag_end = end;
        return true;
    }

    // True when the region ends with a call's own closers: the function close, then optionally the
    // call and wrapper closes. A cut call does not, so a value that quotes an unmatched opener is
    // told from a truncated value by this alone.
    bool region_ends_with_call_close() const {
        std::string_view rest = text_;
        const auto trim = [&] {
            while (!rest.empty() && is_format_whitespace(rest.back())) { rest.remove_suffix(1); }
        };
        const auto strip = [&](std::string_view suffix) {
            if (!rest.ends_with(suffix)) { return false; }
            rest.remove_suffix(suffix.size());
            return true;
        };
        trim();
        for (bool stripped = true; stripped;) {
            stripped = strip("</function_calls>") || strip("</tool_call>");
            trim();
        }
        return strip("</function>") || strip("</invoke>") || (!bare_close_.empty() && strip(bare_close_));
    }

    // The value of parameter `name` of `call` starts at `value_begin`; nullopt when nothing ends it.
    std::optional<ValueEnd> find_parameter_close(std::size_t value_begin, std::string_view required_close,
                                                 const RawToolCall& call, std::string_view name) const {
        std::size_t value_end = 0;
        std::size_t close_len = 0;
        if (find_balanced_parameter_close(value_begin, value_end, close_len, required_close)) {
            return ValueEnd{.value_end = value_end, .resume = value_end + close_len};
        }
        // A cut call keeps its value to the cut.
        if (!tolerant_ || !region_ends_with_call_close()) { return std::nullopt; }
        return find_unbalanced_parameter_close(value_begin, required_close, call, name);
    }

    // Tolerant: the closers in a value of a whole call (the region ends with a call's own closers) do
    // not balance its openers. Within the call (up to its own closers, which end the call where the
    // output ends or another call begins):
    // - a closer the grammar continues from ends the value, as it does without a quoted opener: a value
    //   that quotes an unmatched opener leaves the depth above one (SR-07);
    // - in a value framed by its line break, a closer on the line of a nested opener before it closes
    //   that inline pair, so it is value text: a file documenting the call format holds
    //   `<parameter=limit>25</parameter>`, and the model then skips the value's own closer (Strata #5756);
    // - after such a pair, or after a line holding only the value's closer without its `>`, a line holding
    //   only the opener of a parameter the tool declares and the call has not given is the call's next
    //   parameter: the model skipped the value's closer there, or broke it;
    // - when no closer ends the value, the model skipped it (or its closer lost the `>`): the value ends
    //   at the first later line that opens a parameter the tool declares and the call has not given,
    //   else before the call's own closers, without a trailing closer that lost its `>`;
    // - a call the value quotes (a `<tool_call>` token, then a function opener) is value text up to its
    //   `</tool_call>`: none of its closers ends the value and none of its lines opens the next parameter,
    //   so an output cut right after a quoted call's closing lines ends inside the value (a cut call), not
    //   at the quoted call's closer with the rest of the value lost.
    std::optional<ValueEnd> find_unbalanced_parameter_close(std::size_t value_begin, std::string_view required_close,
                                                           const RawToolCall& call, std::string_view name) const {
        const std::size_t first_line = starts_with_at(text_, value_begin, "\n")   ? value_begin + 1
                                       : starts_with_at(text_, value_begin, "\r\n") ? value_begin + 2
                                                                                    : std::string_view::npos;
        const bool framed               = first_line != std::string_view::npos;
        std::size_t inline_open         = 0;     // nested openers on the current line not yet closed
        bool inline_pair                = false; // a closer closed a nested opener on its line
        std::size_t next_parameter      = std::string_view::npos;
        std::size_t call_close          = std::string_view::npos;
        for (std::size_t scan = value_begin; scan < text_.size();) {
            if (quoted_call_at(scan)) {
                scan = quoted_call_end(scan);
                if (scan == std::string_view::npos) { break; } // the quoted call runs to the region's end
                inline_open = 0;
                continue;
            }
            if (text_[scan] == '\n') {
                inline_open = 0;
                ++scan;
                std::size_t tag_end = 0;
                if (framed && scan > first_line && next_parameter == std::string_view::npos &&
                    opens_next_parameter(scan, call, name, tag_end)) {
                    next_parameter = scan;
                    // The opener alone on its line, as the model frames a parameter, after a nested pair or
                    // after the value's own closer that lost its `>` on the line before.
                    if ((inline_pair || lost_closer_before(value_begin, scan, required_close)) &&
                        (starts_with_at(text_, tag_end + 1, "\n") || starts_with_at(text_, tag_end + 1, "\r\n"))) {
                        break;
                    }
                }
                continue;
            }
            if (starts_with_at(text_, scan, required_close)) {
                if (inline_open != 0) {
                    --inline_open;
                    inline_pair = true;
                } else if (closes_parameter(scan + required_close.size()) && !quoted_call_close(scan, required_close)) {
                    return ValueEnd{.value_end = scan, .resume = scan + required_close.size()};
                }
                scan += required_close.size();
                continue;
            }
            if (text_[scan] == '<') {
                std::size_t tag_end = 0;
                if (framed && nested_opener_at(scan, required_close, tag_end) && inline_opener_at(scan, tag_end)) {
                    ++inline_open;
                    scan = tag_end + 1;
                    continue;
                }
                const std::size_t after = after_call_close(scan);
                if (after != std::string_view::npos && call_boundary(after)) {
                    call_close = scan;
                    break;
                }
            }
            ++scan;
        }
        const std::size_t end = next_parameter != std::string_view::npos ? next_parameter : call_close;
        if (end == std::string_view::npos) { return std::nullopt; }
        std::size_t value_end = end;
        while (value_end > value_begin && is_format_whitespace(text_[value_end - 1])) { --value_end; }
        const std::size_t broken =
            closer_fragment_length(text_.substr(value_begin, value_end - value_begin), required_close);
        return ValueEnd{.value_end = broken != 0 ? value_end - broken : end, .resume = end, .repaired = true};
    }

    // Whether the value's text from `value_begin` to the line at `line` ends (format whitespace aside) with a line
    // holding only the value's closer without its `>`.
    bool lost_closer_before(std::size_t value_begin, std::size_t line, std::string_view required_close) const {
        std::size_t end = line;
        while (end > value_begin && is_format_whitespace(text_[end - 1])) { --end; }
        const std::string_view before = text_.substr(value_begin, end - value_begin);
        const std::string_view broken = required_close.substr(0, required_close.size() - 1);
        return before.size() > broken.size() && before.ends_with(broken) &&
               before[before.size() - broken.size() - 1] == '\n';
    }

    // Whether a `<tool_call>` token at `pos` opens a call (its function opener follows, format whitespace
    // between); inside a value, a call the value quotes.
    bool quoted_call_at(std::size_t pos) const {
        if (!tool_call_at(pos)) { return false; }
        pos += kToolCallOpen.size();
        skip_format_whitespace(text_, pos);
        return starts_with_at(text_, pos, "<function") || starts_with_at(text_, pos, "<invoke");
    }

    // Where the call a value quotes from `pos` (quoted_call_at) ends: after its `</tool_call>`, the calls it
    // quotes in turn skipped; npos when the region ends first.
    std::size_t quoted_call_end(std::size_t pos) const {
        std::size_t depth = 0;
        for (std::size_t scan = pos; scan < text_.size();) {
            if (quoted_call_at(scan)) {
                ++depth;
                scan += kToolCallOpen.size();
            } else if (starts_with_at(text_, scan, kToolClose)) {
                scan += kToolClose.size();
                if (--depth == 0) { return scan; }
            } else {
                ++scan;
            }
        }
        return std::string_view::npos;
    }

    // Whether a parameter opener at `pos` in a value that `required_close` ends takes one of its closers: only one of that
    // closer's spelling does. An opener of the other spelling is the value's text, such as the `<param name="x">` of a C#
    // documentation comment in a `<parameter=...>` value.
    bool nested_opener_at(std::size_t pos, std::string_view required_close, std::size_t& tag_end) const {
        return is_param_open_at(text_, pos, tag_end) &&
               starts_with_at(text_, pos, "<parameter") == (required_close == "</parameter>");
    }

    // A parameter opener at `pos` whose `>` is on the same line.
    bool inline_opener_at(std::size_t pos, std::size_t& tag_end) const {
        return is_param_open_at(text_, pos, tag_end) && text_.find('\n', pos) > tag_end;
    }

    // Whether the line at `pos` opens a parameter the call's tool declares, other than `name` and those
    // the call has given; `tag_end` is the opener's `>`.
    bool opens_next_parameter(std::size_t pos, const RawToolCall& call, std::string_view name,
                              std::size_t& tag_end) const {
        if (current_tool_ == nullptr || !inline_opener_at(pos, tag_end)) { return false; }
        const std::size_t header_begin = pos + (starts_with_at(text_, pos, "<parameter") ? 10 : 6);
        const std::string_view next = extract_name_from_tag_header(text_.substr(header_begin, tag_end - header_begin));
        return !next.empty() && next != name && find_parameter_contract(*current_tool_, next) != nullptr &&
               std::none_of(call.parameters.begin(), call.parameters.end(),
                            [&](const RawParameter& given) { return given.name == next; });
    }

    bool find_balanced_parameter_close(std::size_t value_begin, std::size_t& value_end,
                                       std::size_t& close_len, std::string_view required_close) const {
        std::size_t depth = 1;
        std::size_t scan  = value_begin;
        while (scan < text_.size()) {
            if (starts_with_at(text_, scan, required_close)) {
                // Closers of parameters the value quotes whole always balance their openers; only
                // the outermost one must be followed by the grammar's next token, and not quote the
                // call's own closing lines.
                if (depth != 1 || (closes_parameter(scan + required_close.size()) &&
                                   !quoted_call_close(scan, required_close))) {
                    --depth;
                }
                if (depth == 0) {
                    value_end = scan;
                    close_len = required_close.size();
                    return true;
                }
                scan += required_close.size();
                continue;
            }
            std::size_t open_tag_end = 0;
            if (nested_opener_at(scan, required_close, open_tag_end)) {
                ++depth;
                scan = open_tag_end + 1;
                continue;
            }
            ++scan;
        }
        return false;
    }

    std::string_view text_;
    std::span<const std::size_t> tool_calls_;
    std::size_t base_ = 0;
    std::size_t max_name_length_;
    const Contract& contract_;
    std::uint32_t duplicate_parameters_repaired_ = 0;
    std::vector<ValueSpan> values_;
    bool tolerant_ = false;
    bool keep_cut_call_ = false;
    // The current call's `</NAME>` when it opened as a bare `<NAME>` (tolerant), else empty.
    std::string bare_close_;
    // The current call's declared tool, or null for an undeclared name.
    const Contract::Tool* current_tool_ = nullptr;
};

// A call whose only parameter is an `arguments` its declared tool does not declare, holding a JSON object:
// the model wrote the tool's whole argument object as that parameter (Strata #5804, the JSON arguments
// habit), so the object is the call's arguments. `parameter` is the contract of the parameter's name
// (null when undeclared).
bool undeclared_arguments(const Contract::Tool* tool, std::string_view name, const Contract::Parameter* parameter) {
    return tool != nullptr && parameter == nullptr && name == "arguments";
}

bool holds_object(const NormalizedParameter& normalized) {
    return normalized.disposition == ParameterNormalization::Emitted && normalized.json_value.starts_with('{');
}

// One call's arguments JSON, assembled the same way on both routes: by the constrained route's stream as it reads
// each value (ConstrainedToolStream), and from a parsed region's whole values on the free route
// (normalize_raw_tool_call). The arguments are `{`, a `"NAME":JSON` pair per published value (a comma before every
// pair but the first), then `}`. An empty value of a declared type is omitted; a value its declared type refuses, or a
// name its declared tool does not declare, is a schema mismatch, counted and still published; a call whose only
// parameter is an undeclared `arguments` holding a JSON object has that object as its arguments (its members follow
// the call's `{`, so the pieces still concatenate to the arguments).
class CallArguments {
public:
    explicit CallArguments(const Contract::Tool* tool) noexcept : tool_(tool) {}

    // `"NAME":` with its separating comma, for a value whose JSON the caller publishes as it reads it.
    [[nodiscard]] std::string pair_prefix(std::string_view name) {
        std::string prefix = first_ ? "" : ",";
        first_             = false;
        prefix += encode_json_string(name);
        prefix.push_back(':');
        return prefix;
    }

    // What a whole value adds to the arguments (empty when it is omitted). `parameter`: the contract of the value's
    // name (null when undeclared); `only`: the value is the call's only parameter and nothing follows it.
    [[nodiscard]] std::string add(std::string_view name, const Contract::Parameter* parameter,
                                  const NormalizedParameter& normalized, bool only) {
        if (only && undeclared_arguments(tool_, name, parameter) && holds_object(normalized)) {
            unwrapped_ = true;
            return normalized.json_value.substr(1, normalized.json_value.size() - 2);
        }
        if (normalized.disposition == ParameterNormalization::Omitted) {
            ++omitted_;
            return {};
        }
        if (normalized.disposition == ParameterNormalization::SchemaMismatch ||
            (tool_ != nullptr && parameter == nullptr)) {
            ++mismatched_;
        }
        return pair_prefix(name) + normalized.json_value;
    }

    // The call's counts, added to the turn's.
    void count(ToolCallParseDiagnostics& diagnostics) const noexcept {
        diagnostics.empty_arguments_omitted += omitted_;
        diagnostics.schema_mismatch_arguments += mismatched_;
        diagnostics.arguments_unwrapped += unwrapped_ ? 1U : 0U;
    }

private:
    const Contract::Tool* tool_;
    bool first_               = true;
    std::uint32_t omitted_    = 0;
    std::uint32_t mismatched_ = 0;
    bool unwrapped_           = false;
};

// A value's text with each hidden close in it (kHiddenClose) spelled as the `</think>` the value quotes.
std::string spell_hidden_closes(std::string_view value) {
    std::string text;
    text.reserve(value.size() + kReasoningCloseMarker.size());
    for (const char byte : value) {
        if (byte == kHiddenClose) {
            text += kReasoningCloseMarker;
        } else {
            text.push_back(byte);
        }
    }
    return text;
}

GeneratedToolCall normalize_raw_tool_call(const RawToolCall& raw, const Contract& contract,
                                          ToolCallParseDiagnostics& diagnostics) {
    const Contract::Tool* tool = find_tool_contract(contract, raw.name);
    CallArguments arguments(tool);
    std::string json = "{";
    for (const RawParameter& raw_parameter : raw.parameters) {
        const Contract::Parameter* parameter =
            tool == nullptr ? nullptr : find_parameter_contract(*tool, raw_parameter.name);
        std::string spelled;
        std::string_view value = raw_parameter.value;
        if (value.find(kHiddenClose) != std::string_view::npos) {
            spelled = spell_hidden_closes(value);
            value   = spelled;
        }
        json += arguments.add(raw_parameter.name, parameter, normalize_parameter(value, parameter),
                              raw.parameters.size() == 1);
    }
    json.push_back('}');
    arguments.count(diagnostics);
    return GeneratedToolCall{.name = std::string(raw.name), .arguments_json = std::move(json)};
}

ParsedToolCallOutput fallback(std::string_view text, ToolCallParseDiagnostics diagnostics = {}) {
    ParsedToolCallOutput out;
    out.content     = std::string(text);
    out.diagnostics = diagnostics;
    return out;
}

// The candidate call regions of a whole output, in order, as CallMarkers opens them: each next() is the start of the
// next opener; after a candidate whose region does not parse, retry() declines it and reads on.
// An opener inside a parameter value a declined region read is text that value holds, never a candidate: the
// tokenizer encodes a literal `<tool_call>` as the token, so a document or a command that quotes a call holds one,
// and a value the output cut runs to its end. Retrying there ran the quoted call. A call the model abandoned inside
// a value and wrote again is text too: the abandoned value holds it.
// Calls inside a code span still open (SpanCalls) are a candidate of their own, span(), where nothing but white space
// separates them from the next opener outside code or from the output's end; the opener is the next candidate. A call
// such a span left unfinished at the output's end is one too, so that its failure is reported.
class CallCandidates {
public:
    CallCandidates(GeneratedText output, CallMarkers markers) : output_(output), markers_(std::move(markers)) {}

    // The next opener's offset, or npos at the end of the output.
    std::size_t next() {
        const std::span<const std::size_t> tokens = output_.tool_call_tokens;
        for (; pos_ < output_.text.size(); ++pos_) {
            while (token_ < tokens.size() && tokens[token_] < pos_) { ++token_; }
            const bool token = token_ < tokens.size() && tokens[token_] == pos_;
            open_            = markers_.step(output_.text[pos_], token, nullptr);
            if (open_ == CallMarkers::Open::Token) { return span_or(pos_); }
            if (open_ == CallMarkers::Open::Bare) { return pos_ + 1 - markers_.held_marker(); }
        }
        return span_or(std::string_view::npos);
    }

    // Whether the last candidate is calls inside an open code span, and the opener after them (npos: the output ends).
    [[nodiscard]] bool span() const noexcept { return span_; }
    [[nodiscard]] std::size_t opener() const noexcept { return opener_; }

    // Declines the last candidate, whose region read the parameter values `values`, and returns the next one outside
    // every value a declined region read; `bare`: whether bare openers are still candidates.
    std::size_t retry(bool bare, std::span<const ValueSpan> values) {
        // What a span's calls read says nothing about the opener after them, which is no part of the span.
        if (!span_) { quoted_.insert(quoted_.end(), values.begin(), values.end()); }
        std::size_t candidate = decline(bare);
        while (candidate != std::string_view::npos &&
               std::any_of(quoted_.begin(), quoted_.end(),
                           [&](const ValueSpan& value) { return value.begin <= candidate && candidate < value.end; })) {
            candidate = decline(bare);
        }
        return candidate;
    }

private:
    std::size_t span_or(std::size_t opener) {
        const SpanCalls& calls = markers_.span_calls();
        span_ = calls.complete() || (calls.inside() && opener == std::string_view::npos);
        if (!span_) { return opener; }
        opener_ = opener;
        return pos_ - calls.size() + calls.lead();
    }

    std::size_t decline(bool bare) {
        if (span_) {
            span_ = false;
            markers_.clear_span_calls();
            return opener_;
        }
        if (open_ == CallMarkers::Open::Token) {
            const std::string_view token = output_.text.substr(pos_, kToolCallOpen.size());
            markers_.decline(bare, token, nullptr);
            pos_ += token.size();
        } else {
            markers_.decline(bare, {}, nullptr);
            ++pos_;
        }
        return next();
    }

    GeneratedText output_;
    CallMarkers markers_;
    std::vector<ValueSpan> quoted_; // the values declined regions read
    std::size_t pos_            = 0;
    std::size_t token_          = 0;
    std::size_t opener_         = std::string_view::npos;
    bool span_                  = false;
    CallMarkers::Open open_     = CallMarkers::Open::None;
};

// The published calls whose arguments leave out a property their declared tool requires (undeclared names under
// open_names have no schema to read).
std::uint32_t calls_missing_required(const Contract& contract, const std::vector<GeneratedToolCall>& calls) {
    std::uint32_t missing = 0;
    for (const GeneratedToolCall& call : calls) {
        const Contract::Tool* tool = find_tool_contract(contract, call.name);
        if (tool != nullptr && omits_required(call.arguments_json, tool->required)) { ++missing; }
    }
    return missing;
}

// Normalizes an accepted region's calls into the structured turn.
void publish_structured_calls(ParsedToolCallOutput& out, const std::vector<RawToolCall>& raw_calls,
                              std::uint32_t duplicate_repairs, const Contract& contract) {
    out.tool_calls.reserve(raw_calls.size());
    for (const RawToolCall& raw : raw_calls) {
        out.tool_calls.push_back(normalize_raw_tool_call(raw, contract, out.diagnostics));
    }
    out.diagnostics.duplicate_parameters_repaired = duplicate_repairs;
    out.diagnostics.required_arguments_missing    = calls_missing_required(contract, out.tool_calls);
    out.diagnostics.structured_call_count = static_cast<std::uint32_t>(out.tool_calls.size());
    out.is_tool_call_response             = true;
}

// Why the calls the model wrote inside a code span still open stay text (None: they are calls). `region` is theirs
// alone and starts `base` bytes into the text the offsets `tokens` count from; `more`: another call follows them. They
// parse strictly. On the constrained route no grammar held them, so a strict tool's call stays text (its values were
// promised to match its schema), and so do more calls than a request without parallel calls takes.
FallbackReason span_calls_failure(std::string_view region, std::span<const std::size_t> tokens, std::size_t base,
                                  std::size_t max_tool_name_length, const Contract& contract, bool more) {
    std::vector<RawToolCall> calls;
    const FallbackReason failure =
        QwenToolRegionParser(region, tokens, base, max_tool_name_length, contract, false).parse(calls);
    if (failure != FallbackReason::None || !contract.constrained) { return failure; }
    const bool strict = std::any_of(calls.begin(), calls.end(), [&](const RawToolCall& call) {
        const Contract::Tool* tool = find_tool_contract(contract, call.name);
        return tool != nullptr && tool->strict;
    });
    return strict || (!contract.parallel && (more || calls.size() > 1)) ? FallbackReason::UnconstrainedCall
                                                                        : FallbackReason::None;
}

// A turn that ended inside its thinking can hold the calls it meant to make. Accept the earliest
// marker from which the rest of the thinking is nothing but complete, declared calls, parsed
// strictly: prose after a call, a quoted marker or a cut call leaves the thinking as reasoning.
// The prose before the accepted region is never returned.
ParsedToolCallOutput parse_open_reasoning_calls(GeneratedText reasoning,
                                                std::size_t max_tool_name_length,
                                                const Contract& contract) {
    // Thinking is not read for Markdown code, and every later opener is a candidate.
    CallCandidates candidates(reasoning, CallMarkers(!contract.constrained, false));
    std::size_t candidate = candidates.next();
    while (candidate != std::string_view::npos) {
        std::vector<RawToolCall> calls;
        QwenToolRegionParser parser(reasoning.text.substr(candidate), reasoning.tool_call_tokens,
                                    candidate, max_tool_name_length, contract, false);
        if (parser.parse(calls) == FallbackReason::None) {
            ParsedToolCallOutput out;
            out.diagnostics.marker_seen              = true;
            out.diagnostics.recovered_from_reasoning = true;
            publish_structured_calls(out, calls, parser.duplicate_parameters_repaired(), contract);
            return out;
        }
        candidate = candidates.retry(!contract.constrained, parser.value_spans());
    }
    return {};
}

// A JSON string's characters without its quotes. Valid UTF-8 escapes character by character, so
// the pieces of a value concatenate to the encoding of the whole.
void append_json_string_body(std::string& out, std::string_view text) {
    const std::string quoted = encode_json_string(text);
    out.append(quoted, 1, quoted.size() - 2);
}

} // namespace

bool SpanCalls::read_token(const MarkdownCodeTracker& code, std::size_t lead) noexcept {
    if (inside()) { return false; }
    if (complete()) {
        open_next();
        return false;
    }
    if (!code.token_in_open_span()) { return false; }
    lead_ = lead;
    size_ = lead;
    open_next();
    return true;
}

void SpanCalls::open_next() noexcept {
    const std::size_t lead_before = lead_, size_before = size_;
    clear();
    state_  = State::Token;
    framed_ = true;
    lead_   = lead_before;
    size_   = size_before;
}

bool SpanCalls::in_value() const noexcept {
    // After the call's own last tags (outside a call the value quotes) its values are over: a model that leaves out the
    // `</tool_call>` begins its next call there.
    return inside() && framed_ && !closing_ && header_ == Header::Read &&
           (quoted_ != 0 || last_tags_ != kLastTags.size());
}

// Reads for the function opener that makes a `<tool_call>` token inside the body a quoted call (the region parser's
// quoted_call_at).
void SpanCalls::quoted_opener(char byte, bool token) noexcept {
    if (token) { quote_skip_ = static_cast<std::uint8_t>(kToolCallOpen.size()); }
    if (quote_skip_ != 0) {
        quote_probe_ = --quote_skip_ == 0 ? 1 : 0;
        return;
    }
    if (quote_probe_ == 0 || (quote_probe_ == 1 && is_format_whitespace(byte))) { return; }
    if (quote_probe_ == 2) { quote_invoke_ = byte == 'i'; }
    const std::string_view opener = quote_invoke_ ? "<invoke" : "<function";
    if (byte != opener[quote_probe_ - 1U]) {
        quote_probe_ = 0; // no function follows the token: not a quoted call
    } else if (quote_probe_ == opener.size()) {
        quote_probe_ = 0;
        ++quoted_;
    } else {
        ++quote_probe_;
    }
}

void SpanCalls::step(char byte, bool token) noexcept {
    if (state_ == State::None) { return; }
    ++size_;
    // Reads `literal`, after white space where nothing of it is read yet: true once it is whole.
    const auto literal = [&](std::string_view text) {
        if (matched_ == 0 && is_format_whitespace(byte)) {
            line_ = byte == '\n';
            return false;
        }
        if (byte != text[matched_]) {
            clear();
            return false;
        }
        if (matched_ == 0) { framed_ = framed_ && line_; }
        return ++matched_ == text.size();
    };
    const auto enter = [&](State state) {
        state_   = state;
        matched_ = 0;
        line_    = false;
    };
    switch (state_) {
    case State::None: return;
    case State::Token:
        if (++matched_ == kToolCallOpen.size()) { enter(State::Function); }
        return;
    case State::Function:
        if (literal("<function=")) { enter(State::Name); }
        return;
    case State::Name:
        if (function_name_byte(byte)) {
            matched_ = 1; // the name is not empty
        } else if (byte == '>' && matched_ != 0) {
            enter(State::Tag);
            closing_ = false;
        } else {
            clear();
        }
        return;
    case State::Tag:
        if (matched_ == 1) { closing_ = byte == '/'; }
        if (literal(closing_ ? kFunctionClose : std::string_view("<parameter"))) { enter(State::Body); }
        return;
    case State::Body: {
        // `<` starts each of the literals read here and occurs in them only where another of their tags begins.
        const auto advance = [byte](std::uint8_t matched, std::string_view text) -> std::uint8_t {
            if (matched != text.size() && byte == text[matched]) { return static_cast<std::uint8_t>(matched + 1); }
            return byte == '<' ? 1 : 0;
        };
        const bool white = is_format_whitespace(byte);
        if (header_ == Header::Name) {
            if (byte == '>') { header_ = Header::End; }
        } else if (header_ == Header::End) {
            framed_ = framed_ && (byte == '\n' || byte == '\r');
            header_ = Header::Read;
        }
        quoted_opener(byte, token);
        if (!white || (last_tags_ != kParameterClose.size() && last_tags_ != kLastTags.size())) {
            last_tags_ = advance(last_tags_, kLastTags);
        }
        if (!white) { quote_ended_ = false; }
        matched_ = advance(matched_, kToolClose);
        if (matched_ != kToolClose.size()) { return; }
        if (quoted_ == 0) {
            enter(State::Closed);
        } else {
            --quoted_;
            matched_     = 0;
            quote_ended_ = true;
        }
        return;
    }
    case State::Closed:
        if (!is_format_whitespace(byte)) { clear(); }
        return;
    }
}

CallMarkers::Open CallMarkers::step(char byte, bool token, std::string* text) {
    if (token) {
        // The model's `<tool_call>` token: a bare-marker prefix held before it was text.
        if (marker_ != 0) { release_held(text); }
        if (!quotes_) { return Open::Token; }
        const MarkdownCodeTracker before = code_before_marker();
        if (!span_calls_.quotes_token(before)) { return Open::Token; }
        // Quoted: its bytes continue as ordinary text below. Inside a code span still open they may be a call's.
        if (span_calls_.read_token(before, held_.size())) { span_calls_code_ = code_; }
    }
    span_calls_.step(byte, token);
    if (marker_ != 0) {
        held_.push_back(byte);
        ++marker_;
        const std::string_view tag = std::string_view(held_).substr(held_.size() - marker_);
        if (matches_bare_marker(tag)) {
            // Quoted, in a value of a call inside an open code span, or inside a `<tool_call>` that is text: text.
            if ((quotes_ && code_before_marker().in_code()) || span_calls_.in_value() || after_text_wrapper()) {
                release_held(text);
                return Open::None;
            }
            return Open::Bare;
        }
        if (is_prefix_of_bare_marker(tag)) { return Open::None; }
        // Release the bytes before this one; the byte itself may begin the next marker.
        held_.pop_back();
        release_held(text);
    }
    if (byte == '<' && bare_) {
        held_.push_back(byte);
        marker_ = 1;
    } else if (is_format_whitespace(byte)) {
        held_.push_back(byte);
    } else {
        release_held(text);
        release(std::string_view(&byte, 1), text);
    }
    return Open::None;
}

void CallMarkers::decline(bool bare, std::string_view token_bytes, std::string* text) {
    span_calls_.clear();
    release_held(text);
    release(token_bytes, text);
    if (!token_bytes.empty()) { tail_size_ = 0; }
    bare_ = bare;
}

std::string CallMarkers::take_held() noexcept {
    std::string held = std::move(held_);
    held_.clear();
    marker_ = 0;
    return held;
}

void CallMarkers::release(std::string_view bytes, std::string* text) {
    if (bytes.empty()) { return; }
    if (text != nullptr) { text->append(bytes); }
    if (quotes_) { code_.feed(bytes); }
    if (bytes.size() >= tail_.size()) {
        std::copy(bytes.end() - static_cast<std::ptrdiff_t>(tail_.size()), bytes.end(), tail_.begin());
        tail_size_ = static_cast<std::uint8_t>(tail_.size());
        return;
    }
    const std::size_t keep = std::min<std::size_t>(tail_size_, tail_.size() - bytes.size());
    if (keep != tail_size_) {
        std::copy(tail_.begin() + (tail_size_ - keep), tail_.begin() + tail_size_, tail_.begin());
    }
    std::copy(bytes.begin(), bytes.end(), tail_.begin() + static_cast<std::ptrdiff_t>(keep));
    tail_size_ = static_cast<std::uint8_t>(keep + bytes.size());
}

void CallMarkers::release_held(std::string* text) {
    release(held_, text);
    held_.clear();
    marker_ = 0;
}

MarkdownCodeTracker CallMarkers::code_before_marker() const {
    MarkdownCodeTracker before = code_;
    before.feed(std::string_view(held_).substr(0, held_.size() - marker_));
    return before;
}

bool CallMarkers::after_text_wrapper() const noexcept {
    return std::string_view(tail_.data(), tail_size_) == kToolCallOpen;
}

std::string_view CallMarkers::bare_close() const noexcept {
    const std::string_view marker = std::string_view(held_).substr(held_.size() - marker_);
    if (marker.starts_with("<function_calls>")) { return kFunctionCallsClose; }
    return marker.starts_with("<invoke") ? kInvokeClose : kFunctionClose;
}

void CallMarkers::enter_call() noexcept {
    if (quotes_ && held_.empty()) { code_.enter_call(); }
    span_calls_.clear();
    held_.clear();
    marker_    = 0;
    tail_size_ = 0;
}

// The constrained route's calls, read once as the grammar emits them (its canonical framing, read by
// CallFraming, as the grammar's companion reads it). Each call's arguments JSON is published as it is
// generated, byte for byte the arguments_json of the complete call. A string value streams as its JSON
// string and a strict JSON value verbatim; a value whose JSON depends on all of it (a non-strict value of
// a declared non-string type, or of no declared type) is published when it closes. The grammar's
// companion names each parameter once per call, so a published key never repeats. A raw value that the
// whole call's closing lines follow stays open until the next byte decides: the next call's token or the
// end of the output closes the call, other text continues the value (the grammar's reading of a document
// that quotes them). Only complete calls are returned; an interrupted turn leaves the last call
// unfinished.
class ConstrainedToolStream {
public:
    enum class Status { Complete, Incomplete, Invalid };

    explicit ConstrainedToolStream(const Contract& contract)
        : contract_(contract), framing_(contract.joined_calls) {}

    // Calls right before the region, read without it (SpanCalls): each is published whole, before the region's first.
    void prepend(ParsedToolCallOutput calls) {
        for (GeneratedToolCall& call : calls.tool_calls) {
            deltas_.push_back(ToolCallDelta{.index     = static_cast<std::uint32_t>(calls_.size()),
                                            .name      = call.name,
                                            .arguments = call.arguments_json,
                                            .complete  = true});
            calls_.push_back(std::move(call));
        }
        diagnostics_ = calls.diagnostics;
    }

    // The next region bytes; the region starts at its first `<tool_call>` token, and `tokens` are the
    // offsets in `bytes` at which a `<tool_call>` token starts.
    void feed(std::string_view bytes, std::span<const std::size_t> tokens) {
        auto token = tokens.begin();
        for (std::size_t at = 0; at < bytes.size(); ++at) {
            if (framing_.invalid()) { return; }
            while (token != tokens.end() && *token < at) { ++token; }
            framing_.step(bytes[at], token != tokens.end() && *token == at, *this);
        }
        flush_string();
    }

    // The end of the output: closing lines still open close their call, unless they end a call quoted in its value and
    // the output was `interrupted` (cut by its limit, the context or a cancellation).
    void end(bool interrupted) { framing_.end(*this, interrupted); }

    // Whether the call may be over with no more of its value (CallFraming::may_complete). A quoted call's closing lines
    // end a strict call only once it gave its last required parameter, as the companion lets it close (before that they
    // go on with the value, and a cut there leaves the call open). Other closing lines close their call when the output
    // is cut there, so they may always complete it.
    [[nodiscard]] bool may_complete() const noexcept {
        if (!framing_.may_complete()) { return false; }
        if (!framing_.quote_closing() || tool_ == nullptr || !tool_->strict) { return true; }
        for (std::size_t at = tool_->parameters.size(); at-- > 0;) {
            if (tool_->parameters[at].required) { return static_cast<std::ptrdiff_t>(at) <= previous_; }
        }
        return true;
    }

    [[nodiscard]] Status status() const noexcept {
        if (framing_.invalid()) { return Status::Invalid; }
        return framing_.between_calls() && !calls_.empty() ? Status::Complete : Status::Incomplete;
    }

    [[nodiscard]] std::vector<GeneratedToolCall>& calls() noexcept { return calls_; }
    [[nodiscard]] const ToolCallParseDiagnostics& diagnostics() const noexcept { return diagnostics_; }
    [[nodiscard]] std::vector<ToolCallDelta> take_deltas() noexcept { return std::exchange(deltas_, {}); }

private:
    friend class CallFraming;
    enum class ValueMode : std::uint8_t { String, Json, Buffered };

    // CallFraming's sink: the contract's decisions, and the published arguments.
    [[nodiscard]] bool next_call() const noexcept { return contract_.parallel; }

    // The rest of the grammar's rules (names a call may still give, required parameters, UTF-8, the next call's
    // token, closing lines a constrained value cannot continue) are its companion's: the masks keep them, and the
    // decoder reads whatever the framing allows.
    [[nodiscard]] static bool name(bool, const std::string&) noexcept { return true; }
    [[nodiscard]] static bool line_text(const std::string&) noexcept { return true; }
    [[nodiscard]] static bool may_open() noexcept { return true; }
    [[nodiscard]] static bool may_close() noexcept { return true; }
    [[nodiscard]] static bool continues() noexcept { return true; }
    // Whether the raw value may quote calls: free text (Contract::Parameter::plain, an undeclared parameter's too), as
    // the companion reads it, since the reading changes what the value holds.
    [[nodiscard]] bool quotes() const noexcept { return parameter_ == nullptr || parameter_->plain; }
    [[nodiscard]] static bool utf8() noexcept { return false; }
    [[nodiscard]] static bool opener_bytes() noexcept { return true; }
    [[nodiscard]] static bool spelled_opener() noexcept { return true; }

    bool function(std::string& name) {
        const Contract::Tool* declared = find_tool_contract(contract_, name);
        if (declared == nullptr && (!contract_.open_names || !valid_function_name(name, name.size()))) { return false; }
        static const Contract::Tool undeclared; // no schema: every value as an undeclared parameter's
        tool_ = declared != nullptr ? declared : &undeclared;
        name_ = std::move(name);
        start_call(declared);
        return true;
    }

    // A call that names only its declared parameters (Contract::declared_names) decides a parameter line after a
    // raw value's terminator by its name.
    [[nodiscard]] bool defers() const noexcept { return declared_; }

    // The names the call gave. Defined before its uses: a deduced return type cannot be used before its definition
    // (GCC and Clang refuse it).
    [[nodiscard]] auto given() const {
        return [this](const std::string& name) { return std::find(names_.begin(), names_.end(), name) != names_.end(); };
    }

    // A name it declares and has not given opens that parameter; any other makes the line the value's text, as
    // the grammar reads it too.
    [[nodiscard]] bool takes(const std::string& name) const { return takes_parameter(index(name), given(), name); }

    bool parameter(std::string& name) {
        name_ = std::move(name);
        if (!admits_parameter(tool_->strict, index(name_), given(), name_, previous_)) { return false; }
        parameter_ = find_parameter_contract(*tool_, name_);
        names_.push_back(name_);
        return true;
    }

    // The call's tool's parameter NAME's declaration index (-1: it declares none).
    [[nodiscard]] std::ptrdiff_t index(const std::string& name) const {
        const Contract::Parameter* parameter = find_parameter_contract(*tool_, name);
        return parameter == nullptr ? -1 : parameter - tool_->parameters.data();
    }

    bool json_value() {
        begin_value();
        return mode_ == ValueMode::Json;
    }

    void value_text(std::string_view text) { value_.append(text); }

    void json_text(char byte) {
        value_.push_back(byte);
        emit(std::string_view(&byte, 1));
    }

    // A strict value streams as the model writes it, so the bound ends the request rather than turning the value
    // into text: its call would otherwise reach a client as a tree too deep to serialize.
    static void json_depth(int depth) {
        if (static_cast<std::size_t>(depth) > kMaxArgumentNesting) {
            throw std::length_error("a tool call's argument nests arrays or objects deeper than " +
                                    std::to_string(kMaxArgumentNesting) + " levels");
        }
    }

    [[nodiscard]] bool json_end() const { return Json::accept(value_); }

    void value_end(bool last) { close_value(last); }

    void call_end() { complete_call(); }

    void start_call(const Contract::Tool* declared) {
        call_      = GeneratedToolCall{.name = name_, .arguments_json = {}};
        declared_  = contract_.declared_names(*tool_);
        names_.clear();
        previous_  = -1;
        arguments_ = CallArguments(declared);
        deltas_.push_back(ToolCallDelta{.index = static_cast<std::uint32_t>(calls_.size()), .name = name_});
        emit("{");
    }

    void complete_call() {
        emit("}");
        deltas_.back().complete = true;
        calls_.push_back(std::move(call_));
        arguments_.count(diagnostics_);
        diagnostics_.structured_call_count = static_cast<std::uint32_t>(calls_.size());
    }

    void begin_value() {
        using Encoding = Contract::Encoding;
        // A string that may be null is held until it ends: `null` is the null value, not text (BX-06).
        const bool nullable_string =
            parameter_ != nullptr &&
            (parameter_->nullable || (parameter_->policy == NormalizationPolicy::DeclaredTypes &&
                                      admits_type(parameter_->types, SchemaType::String) &&
                                      admits_type(parameter_->types, SchemaType::Null)));
        if (parameter_ != nullptr && parameter_->encoding == Encoding::Json) {
            mode_ = ValueMode::Json;
        } else if (nullable_string) {
            mode_ = ValueMode::Buffered;
        } else if (parameter_ != nullptr &&
                   (parameter_->encoding == Encoding::RawString ||
                    (parameter_->policy == NormalizationPolicy::DeclaredTypes &&
                     admits_type(parameter_->types, SchemaType::String)))) {
            // A string-admitting declared type keeps the value text as a string (the canonical
            // framing is exactly one line break on each side).
            mode_ = ValueMode::String;
        } else {
            mode_ = ValueMode::Buffered;
        }
        value_.clear();
        if (mode_ == ValueMode::Json) { emit(arguments_.pair_prefix(name_)); }
        if (mode_ == ValueMode::String) { emit(arguments_.pair_prefix(name_) + "\""); }
    }

    // The raw value whose terminator was read ends there; `last`: the call's closing lines follow it.
    void close_value(bool last) {
        if (mode_ == ValueMode::String) {
            flush_string(true);
            emit("\"");
        } else {
            // The canonical framing is one line break on each side of the value.
            emit(arguments_.add(name_, parameter_, normalize_parameter("\n" + value_ + "\n", parameter_),
                                last && names_.size() == 1));
        }
        value_.clear();
    }

    // Publishes a string value's bytes read so far, short of a possible terminator.
    // A feed may end inside a code point (a token can carry part of one), so a trailing incomplete
    // UTF-8 sequence waits for its continuation bytes unless the value has ended (`all`).
    void flush_string(bool all = false) {
        if ((!all && framing_.phase() != CallFraming::Phase::Value) || mode_ != ValueMode::String ||
            value_.empty()) {
            return;
        }
        std::size_t complete = value_.size();
        if (!all) {
            std::size_t lead = value_.size();
            while (lead > 0 && value_.size() - lead < 4 &&
                   (static_cast<unsigned char>(value_[lead - 1]) & 0xC0U) == 0x80U) {
                --lead;
            }
            if (lead > 0) {
                const auto byte        = static_cast<unsigned char>(value_[lead - 1]);
                const std::size_t need = byte >= 0xF0U ? 4 : byte >= 0xE0U ? 3 : byte >= 0xC0U ? 2 : 1;
                if (value_.size() - (lead - 1) < need) { complete = lead - 1; }
            }
        }
        if (complete == 0) { return; }
        std::string escaped;
        append_json_string_body(escaped, std::string_view(value_).substr(0, complete));
        value_.erase(0, complete);
        emit(escaped);
    }

    void emit(std::string_view text) {
        if (text.empty()) { return; }
        call_.arguments_json.append(text);
        const auto index = static_cast<std::uint32_t>(calls_.size());
        if (deltas_.empty() || deltas_.back().index != index || deltas_.back().complete) {
            deltas_.push_back(ToolCallDelta{.index = index});
        }
        deltas_.back().arguments.append(text);
    }

    const Contract& contract_;
    CallFraming framing_;
    bool declared_ = false; // the call names only its declared parameters (Contract::declared_names)
    std::string name_;      // the function, then the open parameter's name
    const Contract::Tool* tool_           = nullptr; // an undeclared name's: one without parameters
    const Contract::Parameter* parameter_ = nullptr;
    std::ptrdiff_t previous_              = -1; // a strict call's last parameter index
    std::vector<std::string> names_;            // the current call's parameter names
    GeneratedToolCall call_;                    // the current call, its arguments so far
    CallArguments arguments_{nullptr};          // the current call's arguments assembly
    ValueMode mode_ = ValueMode::String;
    // A JSON or buffered value; a string value's bytes not yet published.
    std::string value_;
    std::vector<GeneratedToolCall> calls_;
    std::vector<ToolCallDelta> deltas_;
    ToolCallParseDiagnostics diagnostics_;
};

ParsedToolCallOutput parse_qwen_tool_call_output(GeneratedText output,
                                                 std::size_t max_tool_name_length,
                                                 const ToolCallOutputContract& contract,
                                                 bool tolerant, MarkdownCodeTracker code,
                                                 bool cut_short) {
    const std::string_view source = output.text;
    // A marker inside Markdown code is a quoted example, never a call, on the constrained route too (its grammar
    // keeps such a token in the answer text); free output also opens calls at bare markers.
    CallCandidates candidates(output, CallMarkers(!contract.constrained, true, code));
    std::size_t candidate = candidates.next();
    if (candidate == std::string::npos) { return fallback(source); }

    ParsedToolCallOutput out;

    // Generated prose can quote a tool-call marker before the real turn. Try the first marker, then
    // each later `<tool_call>` token, and accept the first region that parses; earlier markers
    // stay ordinary content. A truncated tail that still kept a complete call (tolerant mode) is a
    // recovered region, not a failure.
    std::vector<RawToolCall> raw_calls;
    std::size_t accepted                   = std::string::npos;
    FallbackReason accepted_reason         = FallbackReason::None;
    std::uint32_t duplicate_repairs        = 0;
    FallbackReason first_failure           = FallbackReason::MalformedStructure;
    bool first_failure_recorded            = false;
    while (candidate != std::string::npos) {
        // Calls inside a code span still open are calls when nothing but calls follows, read strictly: the model ended
        // its turn after them (a cut leaves open whether the span's closing backticks came next), or a call opened
        // outside code.
        const bool span         = candidates.span();
        const std::size_t after = candidates.opener();
        if (span && after == std::string::npos && cut_short) {
            candidate = candidates.retry(false, {});
            continue;
        }
        out.diagnostics.marker_seen = true;
        std::vector<RawToolCall> calls;
        QwenToolRegionParser parser(source.substr(candidate), output.tool_call_tokens, candidate,
                                    max_tool_name_length, contract, tolerant && !span, cut_short);
        FallbackReason failure = FallbackReason::None;
        if (span) {
            const std::size_t end = std::min(after, source.size());
            failure = span_calls_failure(source.substr(candidate, end - candidate), output.tool_call_tokens, candidate,
                                         max_tool_name_length, contract, after != std::string::npos);
        }
        if (failure == FallbackReason::None) { failure = parser.parse(calls); }
        if (failure == FallbackReason::None ||
            (failure == FallbackReason::TruncatedTail && !calls.empty())) {
            accepted          = candidate;
            accepted_reason   = failure;
            duplicate_repairs = parser.duplicate_parameters_repaired();
            raw_calls         = std::move(calls);
            break;
        }
        if (!first_failure_recorded) {
            first_failure          = failure;
            first_failure_recorded = true;
        }
        // Retries move only to a later `<tool_call>` token outside the failed regions' values: the
        // markup nested inside a failed region (its `<function=...>` or `<invoke>`, a call a value
        // quotes) must not re-read a truncated call.
        candidate = candidates.retry(false, parser.value_spans());
    }
    if (!out.diagnostics.marker_seen) { return fallback(source); }
    if (accepted == std::string::npos) {
        // No region parsed. A truncated tail that kept no call carries no arguments either, so
        // the response is returned as text with the first region's reason recorded.
        out.diagnostics.fallback_reason = first_failure;
        return fallback(source, out.diagnostics);
    }
    // A recovered truncated tail keeps its reason for transparency without demoting the output.
    // Only tolerant mode produces one, or repairs a kept call.
    out.diagnostics.fallback_reason = accepted_reason;
    out.diagnostics.tolerant_recovered =
        accepted_reason == FallbackReason::TruncatedTail ||
        std::any_of(raw_calls.begin(), raw_calls.end(),
                    [](const RawToolCall& call) { return call.repaired; });

    out.content = rtrim_format_whitespace(source.substr(0, accepted));
    publish_structured_calls(out, raw_calls, duplicate_repairs, contract);
    return out;
}

ToolCallOutputDecoder::ToolCallOutputDecoder(std::shared_ptr<const ToolCallOutputContract> contract,
                                             std::size_t max_tool_name_length, bool tolerant)
    : contract_(std::move(contract)), markers_(contract_ && !contract_->constrained),
      max_tool_name_length_(max_tool_name_length), tolerant_(tolerant) {}

ToolCallOutputDecoder::~ToolCallOutputDecoder()                                          = default;
ToolCallOutputDecoder::ToolCallOutputDecoder(ToolCallOutputDecoder&&) noexcept            = default;
ToolCallOutputDecoder& ToolCallOutputDecoder::operator=(ToolCallOutputDecoder&&) noexcept = default;

std::vector<ToolCallDelta> ToolCallOutputDecoder::take_call_deltas() {
    return stream_ ? stream_->take_deltas() : std::vector<ToolCallDelta>{};
}

void ToolCallOutputDecoder::append_region(GeneratedText content, std::size_t from) {
    const std::size_t base = tool_region_.size();
    for (const std::size_t token : content.tool_call_tokens) {
        if (token >= from) { region_tool_calls_.push_back(base + token - from); }
    }
    tool_region_.append(content.text.substr(from));
}

void ToolCallOutputDecoder::publish(std::string_view released, bool token, std::string& visible) {
    const SpanCalls& calls = markers_.span_calls();
    if (!calls.active() && span_text_.empty()) {
        visible.append(released);
        return;
    }
    span_text_.append(released);
    // The calls' bytes released so far stay (the ones still held follow them); any before them are text.
    const std::size_t keep = calls.active() ? calls.size() - markers_.held().size() : 0;
    if (const std::size_t text = span_text_.size() - keep; text != 0) {
        visible.append(span_text_, 0, text);
        span_text_.erase(0, text);
        std::erase_if(span_tokens_, [&](std::size_t at) { return at < text; });
        for (std::size_t& at : span_tokens_) { at -= text; }
    }
    // The token's first byte is the last one stepped, released or (on free output, where `<` may begin a bare marker) held.
    if (token && calls.active()) { span_tokens_.push_back(calls.size() - 1); }
}

void ToolCallOutputDecoder::settle_span_calls(std::string& visible) {
    std::string text                = std::exchange(span_text_, {});
    std::vector<std::size_t> tokens = std::exchange(span_tokens_, {});
    if (markers_.span_calls().complete()) {
        if (!contract_->constrained) {
            // The parse at the output's end reads them with the call that follows.
            region_code_       = markers_.span_calls_code();
            tool_region_       = std::move(text);
            region_tool_calls_ = std::move(tokens);
            return;
        }
        ParsedToolCallOutput calls;
        calls.diagnostics.fallback_reason = FallbackReason::UnconstrainedCall; // one call is taken: the one that opened
        if (contract_->parallel) {
            text.append(markers_.held());
            calls = parse_qwen_tool_call_output({text, tokens}, max_tool_name_length_, *contract_, false,
                                                markers_.span_calls_code());
            text.resize(text.size() - markers_.held().size());
        }
        const bool taken = calls.is_tool_call_response;
        stream_          = std::make_unique<ConstrainedToolStream>(*contract_);
        stream_->prepend(std::move(calls)); // no calls, but why, where they are text
        if (taken) { return; }
    }
    visible.append(text);
}

std::string ToolCallOutputDecoder::feed(GeneratedText content) {
    if (finished_) { throw std::logic_error("tool-call output decoder is already finished"); }
    const std::string_view text = content.text;
    if (text.empty()) { return {}; }
    if (!contract_) { return std::string(text); }
    fed_content_ = true;
    if (saw_tool_marker_) {
        append_region(content, 0);
        if (stream_) { stream_->feed(text, content.tool_call_tokens); }
        return {};
    }

    // The bytes CallMarkers releases are text; the region it opens starts with the bytes it held. A marker inside
    // Markdown code is quoted text on both routes: the constrained grammar's companion keeps such a `<tool_call>`
    // token in the answer text (tool_call_rules.cpp).
    std::string visible;
    std::string released;
    auto token = content.tool_call_tokens.begin();
    for (std::size_t index = 0; index < text.size(); ++index) {
        while (token != content.tool_call_tokens.end() && *token < index) { ++token; }
        const bool at_token = token != content.tool_call_tokens.end() && *token == index;
        released.clear();
        const CallMarkers::Open open = markers_.step(text[index], at_token, &released);
        publish(released, at_token && open == CallMarkers::Open::None, visible);
        if (open == CallMarkers::Open::None) { continue; }
        region_code_ = markers_.code();
        settle_span_calls(visible);
        tool_region_ += markers_.take_held();
        saw_tool_marker_ = true;
        if (open == CallMarkers::Open::Bare) {
            append_region(content, index + 1);
            break;
        }
        append_region(content, index);
        // A constrained region opens only at the token its grammar emits.
        if (contract_->constrained) {
            if (!stream_) { stream_ = std::make_unique<ConstrainedToolStream>(*contract_); }
            const std::size_t first = region_tool_calls_.front();
            std::vector<std::size_t> tokens;
            for (const std::size_t at : region_tool_calls_) { tokens.push_back(at - first); }
            stream_->feed(std::string_view(tool_region_).substr(first), tokens);
        }
        break;
    }
    std::erase(visible, kHiddenClose); // read for the Markdown code above, never shown
    const auto suppressed = std::min(continuation_withheld_bytes_, visible.size());
    visible.erase(0, suppressed);
    continuation_withheld_bytes_ -= suppressed;
    return visible;
}

void ToolCallOutputDecoder::initialize_continuation(std::string_view prefix) {
    std::vector<std::size_t> openers;
    for (std::size_t at = prefix.find(kToolCallOpen); at != std::string_view::npos;
         at = prefix.find(kToolCallOpen, at + 1)) {
        openers.push_back(at);
    }
    try {
        (void)feed({prefix, openers});
    } catch (const std::length_error& error) {
        // The client's prefix, not the model, nests a strict value past the bound: a malformed continuation, refused
        // as the request's error rather than ending it as a generated one would.
        throw RequestError(RequestErrorKind::InvalidToolConstraint,
                           std::string("tool continuation is malformed: ") + error.what());
    }
    if (stream_) {
        // The call the prefix began streams with the generation's first output, prefix included,
        // so its deltas still concatenate to its arguments.
        // Closing lines at the prefix's end complete its call unless value text follows them (a quoted call's closing
        // lines and their `\n` leave it open).
        if (!stream_->calls().empty() || stream_->may_complete() ||
            stream_->status() == ConstrainedToolStream::Status::Invalid)
            throw RequestError(RequestErrorKind::InvalidToolConstraint,
                               "tool continuation must contain no completed or malformed calls");
    } else if (saw_tool_marker_) {
        std::vector<RawToolCall> calls;
        (void)QwenToolRegionParser(tool_region_, region_tool_calls_, 0, max_tool_name_length_,
                                   *contract_, tolerant_)
            .parse(calls);
        if (!calls.empty())
            throw RequestError(RequestErrorKind::InvalidToolConstraint,
                               "tool continuation must contain no completed calls");
    }
    // Whole calls the client wrote inside an open code span are the text of the answer it continues, never the model's
    // calls; one it left open there, also right after a call its value quotes, may be.
    if (markers_.span_calls().complete() && !markers_.span_calls().inside()) {
        markers_.clear_span_calls();
        span_text_.clear();
        span_tokens_.clear();
    }
    continuation_withheld_bytes_ = markers_.held().size() + span_text_.size() + tool_region_.size();
}

ToolCallOutputDecoder::Terminal ToolCallOutputDecoder::finish(FinishReason reason,
                                                              GeneratedText open_reasoning) {
    if (finished_) { throw std::logic_error("tool-call output decoder is already finished"); }
    finished_ = true;
    if (!contract_) { return {}; }

    // Only a turn the model ended itself recovers calls from its open thinking; an output,
    // context or cancellation cut leaves a call it was still deliberating over unexecuted.
    if (tolerant_ && !contract_->constrained && reason == FinishReason::StopToken &&
        !open_reasoning.text.empty() && !fed_content_) {
        ParsedToolCallOutput recovered =
            parse_open_reasoning_calls(open_reasoning, max_tool_name_length_, *contract_);
        if (recovered.is_tool_call_response) {
            return Terminal{.content     = {},
                            .tool_calls  = std::move(recovered.tool_calls),
                            .diagnostics = recovered.diagnostics};
        }
    }

    if (stream_) {
        const bool interrupted = reason == FinishReason::OutputLimit ||
                                 reason == FinishReason::ContextCapacity ||
                                 reason == FinishReason::Cancelled;
        stream_->end(interrupted); // a call whose closing lines ended the output completes now
        const auto status = stream_->status();
        if (status == ConstrainedToolStream::Status::Invalid ||
            (!interrupted && status != ConstrainedToolStream::Status::Complete))
            throw std::logic_error("committed tool grammar and parameter decoder disagree");
        Terminal result;
        result.diagnostics             = stream_->diagnostics();
        result.diagnostics.marker_seen = true;
        result.tool_calls              = std::move(stream_->calls());
        result.diagnostics.required_arguments_missing = calls_missing_required(*contract_, result.tool_calls);
        return result;
    }
    if (contract_->constrained && contract_->required && reason == FinishReason::StopToken)
        throw std::logic_error("required tool grammar ended without a call");
    if (contract_->constrained && contract_->required) return {};

    // Nobody acts on a cancelled turn's calls, and half a call is no text either.
    if (reason == FinishReason::Cancelled && saw_tool_marker_) {
        (void)markers_.take_held();
        tool_region_.clear();
        Terminal cancelled;
        cancelled.diagnostics.marker_seen = true;
        return cancelled;
    }

    // A call the end left inside its arguments is a truncation only when the generation was cut
    // short; a turn the model ended there (a stop token or a stop string) wrote no complete call.
    bool cut_short = reason == FinishReason::OutputLimit ||
                     reason == FinishReason::ContextCapacity ||
                     reason == FinishReason::Cancelled; // inside a code span
    // Calls inside an open code span that the output ends with are its only region, on both routes, and only the end
    // of the model's own turn makes them calls.
    if (!saw_tool_marker_ && markers_.span_calls().active()) {
        region_code_       = markers_.span_calls_code();
        tool_region_       = std::exchange(span_text_, {}) + markers_.take_held();
        region_tool_calls_ = std::exchange(span_tokens_, {});
        saw_tool_marker_   = true;
        cut_short          = reason != FinishReason::StopToken;
    }
    ParsedToolCallOutput parsed =
        parse_qwen_tool_call_output({tool_region_, region_tool_calls_}, max_tool_name_length_,
                                    *contract_, tolerant_, region_code_, cut_short);
    if (saw_tool_marker_ && parsed.is_tool_call_response) {
        // The parser reports the held bytes before the accepted structured region, which are the
        // bytes after an earlier quoted marker that this decoder has not published yet.
        std::string content = std::move(parsed.content);
        std::erase(content, kHiddenClose);
        (void)markers_.take_held();
        tool_region_.clear();
        return Terminal{.content     = std::move(content),
                        .tool_calls  = std::move(parsed.tool_calls),
                        .diagnostics = parsed.diagnostics};
    }

    std::string tail = markers_.take_held();
    tail += tool_region_;
    std::erase(tail, kHiddenClose);
    tail.erase(0, std::min(continuation_withheld_bytes_, tail.size()));
    continuation_withheld_bytes_ = 0;
    tool_region_.clear();
    return Terminal{
        .content = std::move(tail), .tool_calls = {}, .diagnostics = parsed.diagnostics};
}

} // namespace infernix::models::qwen3_5::frontend
