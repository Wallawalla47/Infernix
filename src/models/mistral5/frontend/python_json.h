#pragma once

// Python's json module as mistral-common's v15 chat encoding applies it (chat_encoding.h): json.loads into Python
// values and json.dumps(value, ensure_ascii=False) back, so a tool call's arguments and a tool declaration render as
// the reference renders them. A tool call's arguments are normalized through both (a parse failure keeps the text,
// which then renders as a JSON string).
//
// Python semantics kept:
//   - Numbers: an integer (no fraction or exponent) is a Python int of any size, rendered in canonical decimal ("-0"
//     is 0); one of more than 4,300 digits fails to parse (CPython's int_max_str_digits). Any other number is a
//     binary64, correctly rounded (an overflow is infinity, an underflow a signed zero), rendered as repr(float):
//     the shortest round-trip digits, fixed notation for exponents in [-4, 16), else d.ddde+XX.
//   - NaN, Infinity and -Infinity parse and render as those words.
//   - An object keeps each key at its first position with its last value (a dict built from the pairs).
//   - Strings: the escapes \" \\ \/ \b \f \n \r \t \uXXXX (a surrogate pair joins into one character); a raw control
//     character fails the parse (strict mode). Rendering escapes ", \, \b \f \n \r \t and the other controls below
//     0x20 (\u00XX); every other character is written as UTF-8.
//   - Whitespace is space, tab, newline and carriage return; anything after the value fails the parse.
// Differences: nesting deeper than kMaxDepth fails here as CPython's recursion limit fails it near 1,000 levels
// (CPython's exact depth depends on its call stack), and a lone surrogate escape, which CPython keeps in a str that
// the tokenizer then cannot encode, is refused (std::invalid_argument).

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace infernix::models::mistral5::python_json {

inline constexpr std::size_t kMaxDepth = 990;

struct Value {
    enum class Kind { Null, False, True, Int, Float, String, Array, Object };
    Kind kind = Kind::Null;
    // Int: canonical decimal; Float: its Python rendering (repr, or NaN / Infinity / -Infinity); String: UTF-8.
    std::string text;
    std::vector<Value> items;                           // Array
    std::vector<std::pair<std::string, Value>> members; // Object: unique keys in first-seen order
};

// json.loads(text): nullopt where Python raises ValueError (malformed, extra data, an over-long int) or
// RecursionError. Throws std::invalid_argument for a lone surrogate escape.
[[nodiscard]] std::optional<Value> loads(std::string_view text);

// json.dumps(value, ensure_ascii=False).
[[nodiscard]] std::string dumps(const Value& value);

// json.dumps(text, ensure_ascii=False) of a str: the quoted, escaped string.
[[nodiscard]] std::string dumps_string(std::string_view text);

// repr(float) of a binary64 as json.dumps writes it (NaN, Infinity, -Infinity for the non-finite).
[[nodiscard]] std::string float_text(double value);

[[nodiscard]] inline Value string_value(std::string text) {
    Value v;
    v.kind = Value::Kind::String;
    v.text = std::move(text);
    return v;
}

} // namespace infernix::models::mistral5::python_json
