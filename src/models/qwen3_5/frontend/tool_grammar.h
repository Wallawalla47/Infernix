#pragma once

#include "models/qwen3_5/frontend/tool_contract.h"
#include "text/grammar.h"

namespace infernix::models::qwen3_5::frontend {
// Every call opens with the model's `<tool_call>` token (`tool_call_token`); free text may spell
// the marker with ordinary tokens and stays text, as the output decoder reads it. `continuation`
// is the assistant prefix as tokens, its `<tool_call>` spellings as that token. With tools the
// session is native (GrammarCompiler::native_session): the companion (make_tool_call_rules) reads
// the whole output, and only the strict tools' values and a JSON answer beside the calls compile
// grammars (compile_tool_values, compile_tool_answer); tool choice none compiles free text without
// the `<tool_call>` token, or the JSON answer.
[[nodiscard]] std::unique_ptr<text::GrammarSession>
compile_tool_grammar(text::GrammarCompiler& compiler, const ToolCallOutputContract& contract,
                     std::int32_t tool_call_token, const text::ReasoningFraming& reasoning,
                     std::span<const std::int32_t> continuation,
                     const std::optional<OutputConstraint>& body = {},
                     text::GrammarCompiler::Compile mode = text::GrammarCompiler::Compile::Now);

// The values grammar compile_tool_grammar gives its companion (make_tool_call_rules' `values`): every strict tool's
// schema is checked as the request's (its request errors), and the strict tools with a JSON or constrained raw value
// give the grammar their parameter objects. Null without such a tool.
[[nodiscard]] std::shared_ptr<text::GrammarPart>
compile_tool_values(text::GrammarCompiler& compiler, const ToolCallOutputContract& contract,
                    text::GrammarCompiler::Compile mode = text::GrammarCompiler::Compile::Now);

// The JSON answer's grammar compile_tool_grammar gives its companion (make_tool_call_rules' `answer`) when the
// request constrains one beside calls that are not required. With required calls the answer's schema is still checked
// as the request's, and nothing compiles. Null without an answer.
[[nodiscard]] std::shared_ptr<text::GrammarPart>
compile_tool_answer(text::GrammarCompiler& compiler, const ToolCallOutputContract& contract,
                    const std::optional<OutputConstraint>& body,
                    text::GrammarCompiler::Compile mode = text::GrammarCompiler::Compile::Now);
} // namespace infernix::models::qwen3_5::frontend
