#pragma once

#include "serve/request.h"
#include "serve/request_json.h"

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>

namespace infernix::text {
struct ParsedJsonNumbers;
}

namespace infernix::serve {
void validate_schema_number_input(const text::ParsedJsonNumbers& parsed);

[[noreturn]] void bad_request(std::string message, std::string param = {}, std::string code = {});

// A history tool call's `arguments` JSON string nested deeper than text::kMaxJsonNesting is a 400 at `param`: the
// body's parse bounds its own nesting but never sees inside a string, and the prompt render converts the parsed
// arguments recursively, so a client's degenerate value could exhaust the stack (candidates WF-01).
void require_bounded_arguments(std::string_view arguments, const std::string& param);

std::optional<int> optional_int(const RequestJson& object, const char* key);

// Every generation route: `loop_passes`, the request's loop depth on a model with a loop adapter (1 .. 8 here; the
// Engine refuses one above its --loop-passes). Absent or null leaves the server's depth.
void parse_loop_passes(const RequestJson& body, GenerationRequest& request);
std::optional<double> optional_number(const RequestJson& object, const char* key);
bool optional_bool(const RequestJson& object, const char* key, bool fallback);
enum class JsonFormatProtocol { Chat, Responses, Anthropic };
void parse_json_output_format(const RequestJson& format, GenerationRequest& request,
                              const std::string& param, JsonFormatProtocol protocol);

// `check_tool_choice` false leaves the tool-choice check (validate_declared_tool_choice) to the caller, which runs it once
// the request's whole tool list is known (Responses: after its history has loaded its tools).
void parse_structured_outputs(const RequestJson& body, GenerationRequest& request, bool check_tool_choice = true);
// The tool choice names only declared tools, and `required` has a callable tool (parse_structured_outputs runs it;
// a route that counts a prompt without generating runs it alone).
void validate_declared_tool_choice(const GenerationRequest& request);

// Chat Completions and Responses: the per-request thinking budget under the names other servers'
// clients send (thinking_budget_tokens, thinking_token_budget, thinking_budget,
// reasoning_budget_tokens; at most one value). N > 0 caps model-origin thinking at N tokens as
// Anthropic's budget_tokens does, 0 disables thinking (llama.cpp's reasoning budget 0) and -1 asks
// for no request budget (the server default applies). Call after request.enable_thinking is
// parsed: 0 conflicts with an explicit enable_thinking true.
void parse_openai_thinking_budget(const RequestJson& body, GenerationRequest& request);

[[nodiscard]] bool valid_tool_name(std::string_view name, std::size_t maximum_length) noexcept;

// Whether `value` begins with the URI scheme prefix `lowercase_prefix` ("data:", "https://"): schemes are
// case-insensitive (RFC 3986 3.1), so only that prefix is folded, never the payload or path after it.
[[nodiscard]] bool has_uri_scheme(std::string_view value, std::string_view lowercase_prefix) noexcept;

// Name of a JSON value's type for error messages ("string", "array", ...).
[[nodiscard]] const char* request_json_type_name(const RequestJson& value) noexcept;

// ASCII-safe, bounded preview of a client-supplied value for error messages. Every byte outside
// printable ASCII is escaped as \xNN, so the result can be embedded in the JSON error body and in
// logs without control characters or invalid UTF-8.
[[nodiscard]] std::string ascii_preview(std::string_view value, std::size_t limit = 64);

} // namespace infernix::serve
