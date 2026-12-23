#pragma once

// Muse Glimmer's constrained output (docs/maintainer/constrained-decoding.md): the grammar compiler over its vocabulary and
// the grammar of a turn under a content constraint, a tool policy, or both.
//
// The prompt ends with `<|start|>assistant`. A turn is messages ` to=RECIPIENT<|message|>BODY`, joined by
// `<|eom|><|start|>assistant` and ended by the model's stop token. The grammars name the three markers by token; the compiler
// spells each 0xFF, a byte no UTF-8 rule matches, so no body holds one.
//
// - ` to=self`: reasoning, and beside tools ` to=commentary`: free text, any number of them first (no commentary beside a
//   content constraint: it is published as content);
// - ` to=user`: the answer, free text or the constraint's;
// - ` to=TOOL`: one call, `<atem:function_calls>\n<atem:invoke name="TOOL">\nPARAMETERS</atem:invoke>\n</atem:function_calls>`,
//   a strict tool's parameters by its schema, any other tool's any `<atem:parameter name="K">V</atem:parameter>` lines.
//
// Tool policies (constrained-decoding.md §4.3): auto ends with the answer or with calls, required and named choices with
// calls, none with the answer; parallel false allows one call.

#include "infernix/types/basic.h"
#include "infernix/types/request.h"
#include "models/muse_glimmer/frontend/output_session.h"
#include "text/grammar.h"

#include <cstddef>
#include <memory>
#include <optional>
#include <vector>

namespace infernix::text {
class Tokenizer;
}

namespace infernix::models::muse_glimmer {

[[nodiscard]] std::unique_ptr<text::GrammarCompiler> make_grammar_compiler(const text::Tokenizer& tokenizer,
                                                                         std::vector<TokenId> eos, std::size_t cache_bytes);

// The callable tools of one turn's constrained tool route.
struct ToolPolicy {
    std::vector<DeclaredTool> tools; // empty: the turn may call none
    bool required = false;
    bool parallel = true;
    bool open     = false; // a call may also name a tool the request does not declare, with any arguments
};

// The tool route `choice` selects over `declared` (null: the prompt declares none), with a content constraint for the turn's
// `answer` (whose grammar alone would leave no call): nullopt when the turn's calls are free.
// Throws RequestError (InvalidToolConstraint) for a choice that names an undeclared tool, or a required choice with no
// callable tool.
[[nodiscard]] std::optional<ToolPolicy> select_tool_policy(const ToolDeclarations* declared, const ToolChoice& choice,
                                                           bool answer);

// The turn's matcher: `content` as its answer, `tools` as its calls, or both (`content` then JSON). Throws RequestError for an
// invalid constraint or tool schema.
[[nodiscard]] std::unique_ptr<text::GrammarSession> compile_turn_grammar(text::GrammarCompiler& compiler,
                                                                       const std::optional<OutputConstraint>& content,
                                                                       const ToolPolicy* tools,
                                                                       text::GrammarCompiler::Compile mode);

} // namespace infernix::models::muse_glimmer
