#pragma once

// Qwen4-35B-A3B's tool calls as its release's reference parser reads them: qwen4_detector.py (SGLang's
// `--tool-call-parser qwen4`), which ships with the checkpoint. It is those artifacts' strict parser
// (ToolCallOutputContract::reference_qwen4, read when the output is not tolerant: `--tolerant-tool-calls off`), in place
// of the strict form of Infernix's parser; tolerant output (infernix-serve's default for them for now) reads with
// Infernix's normalizing and recovering parser (tool_call_parser.h).
//
// The reference's rules, followed here:
// - The text before the first `<tool_call>` (spelled anywhere, by any tokens) is the content; everything from it on
//   is read for calls only, so text that is not a complete call is dropped, as the reference drops it.
// - A call is `<tool_call>\r?\n<function=NAME>\r?\nBODY</function>\r?\n</tool_call>`, NAME and BODY each the
//   shortest text that completes the match; NAME is stripped of whitespace (Python's str.strip) and a call whose
//   NAME is empty is skipped. Any name is kept, declared or not.
// - BODY's `\r\n` become `\n`; its parameters are each `<parameter=KEY>\nVALUE\n</parameter>` at BODY's start or
//   after a line break, KEY and VALUE again the shortest; KEY is kept as written; a repeated KEY keeps its first
//   position and its last value.
// - A VALUE is decoded by its property's type in the tool's schema (`type`, else the first non-null type of
//   `anyOf`/`oneOf`, else `properties` -> object, `items` -> array, else what every `enum` value is): a string
//   property keeps the text; otherwise the text is read as one JSON value (whitespace around it allowed) and kept
//   when it is of the type (an integer property also takes an integral float, as its integer), and the text is kept
//   as a string when it is not JSON or not of the type. A property without a type keeps any JSON value.
// One deviation: Python's json reads NaN, Infinity and -Infinity, which the arguments' JSON cannot carry; here they
// stay text.

#include "infernix/types.h"
#include "models/qwen3_5/frontend/tool_contract.h"

#include <cstddef>
#include <string_view>
#include <vector>

namespace infernix::models::qwen3_5::frontend {

inline constexpr std::string_view kQwen4ReferenceOpen = "<tool_call>";

// The complete calls in `region` (the output from its first `<tool_call>` on), in order, with their arguments as
// JSON objects. `contract` supplies the tools' schemas.
[[nodiscard]] std::vector<GeneratedToolCall> parse_qwen4_reference_calls(std::string_view region,
                                                                         const ToolCallOutputContract& contract);

// The length of the longest suffix of `text` that is a proper prefix of `<tool_call>`: bytes held back from the
// content until the next bytes decide whether a call opens there.
[[nodiscard]] std::size_t qwen4_reference_partial_open(std::string_view text) noexcept;

} // namespace infernix::models::qwen3_5::frontend
