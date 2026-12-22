#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace xgrammar {
class GrammarBuilder;
}

namespace infernix::text {

// A rule of `builder` for the name of a tool the request does not declare (PromptOptions::open_tool_names): ASCII letters,
// digits, `_` and `-`, one or more, and none of `declared` (their calls have rules of their own).
[[nodiscard]] std::int32_t open_tool_name(xgrammar::GrammarBuilder& builder, std::vector<std::string> declared);

} // namespace infernix::text
