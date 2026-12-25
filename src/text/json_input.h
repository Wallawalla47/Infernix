#pragma once

#include <nlohmann/json.hpp>
#include <cstddef>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace infernix::text {
struct ParsedJsonNumbers {
    nlohmann::ordered_json value;
    // JSON pointers of the numbers whose spelling a double does not keep, sorted (a value's subtree is one range).
    std::set<std::string> inexact_numbers;
};

// The deepest nesting of arrays and objects a parsed document may have: the DOM is built
// iteratively, but serializing, copying and walking it recurse once per level.
constexpr std::size_t kMaxJsonNesting = 256;

// A document nested deeper than kMaxJsonNesting.
class JsonNestingError : public std::invalid_argument {
public:
    JsonNestingError()
        : std::invalid_argument("JSON nests arrays or objects deeper than " +
                                std::to_string(kMaxJsonNesting) + " levels") {}
};

// The most bytes of JSON pointers that one parse builds for the numbers a double cannot hold, and for the values after the
// first of them. A number keeps its whole pointer, so a long name above many of them would take memory by the name's length
// times their count (IC-D277).
constexpr std::size_t kMaxJsonPointerBytes = std::size_t{256} << 20U;

// A document past kMaxJsonPointerBytes.
class JsonPathError : public std::invalid_argument {
public:
    JsonPathError() : std::invalid_argument("JSON holds too many numbers beyond double precision below long member names") {}
};

// Build the ordinary ordered DOM in one pass, retaining locations whose numeric spelling
// would change value. Consumers apply the precision contract only to active schemas. Throws
// JsonNestingError past kMaxJsonNesting levels and JsonPathError past kMaxJsonPointerBytes.
// `spelled`: a number that the DOM would change, and a whole number past int64, is a binary value that holds its text (JSON has none
// of its own), for JinjaTemplate, which renders such a number as it was written.
ParsedJsonNumbers parse_json_numbers(std::string_view source, bool spelled = false);

// nlohmann::ordered_json::parse, in time linear in an object's members (IC-D289): for text that a request's body holds,
// such as a tool's schema or a call's arguments, whose objects the request may make as large as it likes. No bound on the
// nesting or the numbers' precision; throws what parse throws, or with `allow_exceptions` false gives a discarded value.
nlohmann::ordered_json parse_ordered_json(std::string_view source, bool allow_exceptions = true);

// The deepest array / object nesting of JSON text, outside its strings, without parsing it: the bound for a JSON
// document carried inside a string (a tool call's `arguments`), which the body's parse never sees nested.
std::size_t json_text_nesting(std::string_view text) noexcept;
std::optional<std::string> inexact_schema_number(const ParsedJsonNumbers& parsed,
                                                 const std::string& schema_pointer = {});

// Whether `text` is one JSON object (whitespace around it allowed) by RFC 8259's syntax alone: numbers of any size or
// precision (a 20-digit integer, 1e400; a DOM would round or refuse them), strings of valid UTF-8 whose escapes are
// Unicode scalar values (a lone surrogate's escape is not), at most kMaxJsonNesting levels. `keys`, when given,
// receives the object's member names, decoded, in order (a repeated name repeats). The check a model's tool-call
// arguments pass before they are published as written (RX-51).
bool json_object_text(std::string_view text, std::vector<std::string>* keys = nullptr);
} // namespace infernix::text
