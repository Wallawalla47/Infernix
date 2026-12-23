#pragma once

// Mistral 5's constrained output (design docs/maintainer/mistral5_nano-design.md §15; the contract of
// docs/maintainer/constrained-decoding.md): the grammar compiler over the tekken vocabulary, and the grammar of a turn
// under a content constraint, a tool policy, or both.
//
// A turn is the model's reasoning, then its answer or its calls, then </s> (the compiler's end token):
//   reasoning: [THINK] free text [/THINK], free text being any token but a marker (a thinking budget's control, its
//              message text then [/THINK], closes one); a prompt that left [THINK] open starts the turn inside one;
//   answer:    the content constraint's text (a content constraint), or free text (a tool policy's auto turn);
//   calls:     [TOOL_CALLS]NAME[ARGS]ARGS, one alternative per callable tool, ARGS the tool's parameter schema when it
//              is strict, else any JSON object (whitespace in runs of at most 32, as a JSON answer takes it); more
//              calls follow when parallel. Nothing follows the calls but </s>, as the reference parser reads a turn.
// The four markers ([THINK], [/THINK], [TOOL_CALLS], [ARGS]) are spelled 0xFF in the compiler's vocabulary, a byte no
// UTF-8 rule matches, so free text and a constraint's text never hold one and only a token-level rule writes one; every
// other special token has no spelling and no rule admits it.
//
// Tool policies (the Qwen and Inkling contract): auto lets reasoning and text come first and ends with the calls, if
// any; required and named choices allow reasoning, then calls; none allows no call; parallel false allows one call.
// With a JSON content constraint, auto allows the answer or the calls, required the calls.

#include "infernix/types/basic.h"
#include "infernix/types/request.h"
#include "models/mistral5/frontend/output_session.h"
#include "text/grammar.h"

#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace infernix::text {
class Tokenizer;
}

namespace infernix::models::mistral5 {

// One declared tool as the constrained route reads it: its name, its parameter schema (JSON text; `{}` when it declares
// none), whether its calls must satisfy that schema (strict), and its index among the declarations (the deferred ones
// after the listed ones; error pointers name it).
struct DeclaredTool {
    std::string name;
    std::string parameters = "{}";
    bool strict            = false;
    std::size_t declaration_index = 0;
    std::vector<std::string> parameter_names; // optional, non-strict constrained calls only
};

// The markers in the grammar's reserved order.
[[nodiscard]] std::vector<TokenId> grammar_markers(const OutputMarkers& markers);

// The compiler over `tokenizer`'s vocabulary: each ordinary token's bytes, each marker 0xFF (reserved: a request's GBNF
// may not name one), every other special token none; `eos` the model's stop tokens.
[[nodiscard]] std::unique_ptr<text::GrammarCompiler> make_grammar_compiler(const text::Tokenizer& tokenizer,
                                                                         const OutputMarkers& markers,
                                                                         std::vector<TokenId> eos,
                                                                         std::size_t cache_bytes);

// The callable tools of one turn's constrained tool route.
struct ToolPolicy {
    std::vector<DeclaredTool> tools; // empty: the turn may call none
    bool required = false;
    bool parallel = true;
    bool open     = false; // a call may also name a tool the request does not declare, with any arguments
};

// The tool route `choice` selects over `declared` (in declaration order), with `open` names (PromptOptions::
// open_tool_names) and a content constraint for the turn's `answer`: nullopt when the turn's calls are free (an auto
// choice of non-strict tools under ToolConstraintMode::Automatic without a constrained answer, whose grammar would leave
// no call, or no tools); else the constrained policy.
// Throws RequestError (InvalidToolConstraint) for a choice that names an undeclared tool, or a required choice with no
// callable tool.
[[nodiscard]] std::optional<ToolPolicy> select_tool_policy(const std::vector<DeclaredTool>& declared, bool open,
                                                           const ToolChoice& choice, bool answer);

// The turn's matcher: `content` inside the turn's framing, `tools` (with callable tools) as calls, or both (`content`
// then JSON). `reasoning_opened`: the prompt left [THINK] open. Throws RequestError for an invalid constraint or tool
// schema.
[[nodiscard]] std::unique_ptr<text::GrammarSession> compile_turn_grammar(text::GrammarCompiler& compiler,
                                                                       const OutputMarkers& markers,
                                                                       const std::optional<OutputConstraint>& content,
                                                                       const ToolPolicy* tools, bool reasoning_opened,
                                                                       text::GrammarCompiler::Compile mode);

} // namespace infernix::models::mistral5
