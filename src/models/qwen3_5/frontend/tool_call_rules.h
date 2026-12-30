#pragma once

#include "models/qwen3_5/frontend/tool_contract.h"
#include "text/grammar.h"

#include <cstdint>
#include <memory>

namespace infernix::models::qwen3_5::frontend {

// Build the request-independent table on the Engine's optional vocabulary warm-up thread.
void warm_tool_framing(const text::GrammarCompiler& compiler, std::int32_t tool_call_token);

// The constrained tool route's reader of the whole output (tool_call_rules.cpp; a native companion, its session's only
// reader) for `contract`'s calls, the model's `<tool_call>` token and the reasoning framing (its close token and
// separator; the reasoning may not write the `<tool_call>` token). Its masks are the decoder's reading of the calls:
// a token the constrained decoder reads as no call (CallFraming's Invalid, or one of the decoder's decisions on names)
// is never allowed.
// `values`: the values grammar (tool_grammar.cpp), whose matchers read the values of `constrained` parameters; null
// when the contract has none. `answer`: the JSON answer's grammar when the request constrains one beside the calls
// (calls or that answer, unless calls are required); null otherwise.
[[nodiscard]] std::unique_ptr<text::GrammarStateConstraint>
make_tool_call_rules(const text::GrammarCompiler& compiler, const ToolCallOutputContract& contract,
                     std::int32_t tool_call_token, const text::ReasoningFraming& reasoning,
                     std::shared_ptr<text::GrammarPart> values, std::shared_ptr<text::GrammarPart> answer);

// Whether the values grammar reads the parameter's values: a strict tool's JSON or constrained raw values (every other
// value is free text, which only the companion reads).
[[nodiscard]] bool constrained(const ToolCallOutputContract::Tool& tool,
                               const ToolCallOutputContract::Parameter& parameter) noexcept;

} // namespace infernix::models::qwen3_5::frontend
