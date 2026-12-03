#pragma once

#include "models/qwen3_5/frontend/tool_contract.h"
#include "text/grammar.h"

#include <cstdint>
#include <memory>

namespace infernix::models::qwen3_5::frontend {

// The constrained tool route's companion of the grammar's matcher (tool_call_rules.cpp) for `contract`'s calls, the
// model's `<tool_call>` token and the reasoning framing; `json_answer`: the request constrains a JSON answer as well
// (calls or that answer, unless calls are required). The matcher lets the calls through as any tokens; the companion's
// masks are the decoder's reading of them: a token the constrained decoder reads as no call (CallFraming's Invalid, or
// one of the decoder's decisions on names) is never allowed.
// `values`: the values grammar (tool_grammar.cpp), whose matchers read the values of `constrained` parameters; null
// when the contract has none.
[[nodiscard]] std::unique_ptr<text::GrammarStateConstraint>
make_tool_call_rules(const text::GrammarCompiler& compiler, const ToolCallOutputContract& contract,
                     std::int32_t tool_call_token, const text::ReasoningFraming& reasoning, bool json_answer,
                     std::shared_ptr<text::GrammarPart> values);

// Whether the values grammar reads the parameter's values: a strict tool's JSON or constrained raw values (every other
// value is free text, which only the companion reads).
[[nodiscard]] bool constrained(const ToolCallOutputContract::Tool& tool,
                               const ToolCallOutputContract::Parameter& parameter) noexcept;

} // namespace infernix::models::qwen3_5::frontend
