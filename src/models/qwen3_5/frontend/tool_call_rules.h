#pragma once

#include "models/qwen3_5/frontend/tool_contract.h"
#include "text/grammar.h"

#include <cstdint>
#include <memory>

namespace infernix::models::qwen3_5::frontend {

// The constrained tool route's companion of the grammar's matcher (tool_call_rules.cpp) for `contract`'s calls, the
// model's `<tool_call>` token and the reasoning framing; `json_answer`: the request constrains a JSON answer as well
// (the grammar's calls or that answer, unless calls are required). Its token masks are the decoder's reading: a token
// the constrained decoder reads as no call (CallFraming's Invalid, or one of the decoder's decisions on names) is
// never allowed, whatever the grammar admits.
[[nodiscard]] std::unique_ptr<text::GrammarStateConstraint>
make_tool_call_rules(const text::GrammarCompiler& compiler, const ToolCallOutputContract& contract,
                     std::int32_t tool_call_token, const text::ReasoningFraming& reasoning, bool json_answer);

} // namespace infernix::models::qwen3_5::frontend
