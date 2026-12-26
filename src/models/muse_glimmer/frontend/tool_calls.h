#pragma once

// The calls of a message to a tool, `to=NAME`, whose body frames them in ATEM tags:
//
//   <atem:function_calls>\n<atem:invoke name="NAME">\n<atem:parameter name="KEY">VALUE</atem:parameter>\n</atem:invoke>\n</atem:function_calls>
//
// Strict: the body is one such call to the tool the message names, all of it, and anything else is text. Where the model ends the message
// right after a parameter it closed, or within the closing tags that are left (kCallClosing), the call is whole: Muse Glimmer 1.5 ends
// about one call in three so. Tolerant
// (--tolerant-tool-calls) also reads what a model meant by a body it framed badly, as the other parsers do (docs/serving.md):
//
//   - several invocations in one body, each a call;
//   - a declared tool's name behind a namespace, `functions.NAME`;
//   - a missing wrapper, invocation opener or closing tag around complete parameters, a tag's name with other quotes or none, and a
//     body that is the arguments' JSON object;
//   - a value without its closing tag, up to the next line that opens a parameter the tool declares and the call has not given, else
//     to the invocation's end. Only where the body cannot be read with every value ending at its first closing tag;
//   - text after a complete call, or a later call that cannot be read: the calls before it stand (TruncatedTail). Not where a closing tag
//     of a parameter or an invocation follows: a value that quotes the format may go on there, and the message stays text;
//   - a last call the output's limit cut, with its whole values and what there is of a text it was writing (TruncatedTail). Where the
//     model itself ended the message inside a call, input may be missing: that stays text.

#include "infernix/types/generation.h"
#include "infernix/types/prompt.h"

#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace infernix::models::muse_glimmer {

struct DeclaredTool {
    std::string name;       // canonical: a namespace's functions as NAMESPACE.NAME
    std::string parameters; // the JSON schema; empty: none
    bool strict                   = false;
    std::size_t declaration_index = 0;
};

struct ToolDeclarations {
    std::vector<DeclaredTool> tools; // in declaration order
    // Canonical function name -> JSON parameter schema. Empty string means no schema.
    std::unordered_map<std::string, std::string> schemas;
    std::unordered_map<std::string, std::vector<std::string>> required; // the properties a schema requires at its root
    bool allow_undeclared = false;
};

struct ToolCallRead {
    std::vector<GeneratedToolCall> calls; // empty: the message is text
    // Why it is, or what a tolerant read left out.
    ToolCallParseFallbackReason reason = ToolCallParseFallbackReason::None;
    bool recovered                     = false; // the strict form is text, or another call
};

// `ended`: the model ended the message itself.
[[nodiscard]] ToolCallRead read_tool_call(std::string_view recipient, std::string_view body, const ToolDeclarations& tools, bool ended = true);
// `cut`: the output's limit ended the message.
[[nodiscard]] ToolCallRead recover_tool_calls(std::string_view addressed, std::string_view body, const ToolDeclarations& tools, bool cut);
// The calls a reasoning ends with: from one of its wrappers on it holds nothing but whole calls to declared tools.
[[nodiscard]] std::vector<GeneratedToolCall> calls_at_end(std::string_view reasoning, const ToolDeclarations& tools);
inline constexpr std::string_view kCallsOpener = "<atem:function_calls>";
inline constexpr std::string_view kCallClosing = "\n</atem:invoke>\n</atem:function_calls>"; // after a call's last parameter

} // namespace infernix::models::muse_glimmer
