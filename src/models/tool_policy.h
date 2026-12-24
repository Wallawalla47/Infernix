#pragma once

// What a turn's constrained tool route has in common across the models whose turns are framed by marker tokens (Inkling 2,
// Mistral 5 Nano, Muse Glimmer; docs/maintainer/constrained-decoding.md §4.3): which calls a tool choice allows, the
// compiler over a vocabulary with markers, and the errors of a tool's schema. How a model writes a turn, its grammar and
// that grammar's cache key are its own.
//
// `Tool`: a model's declared tool, with a `name`, its parameter schema `parameters`, `strict` and its `declaration_index`.

#include "infernix/types/basic.h"
#include "infernix/types/request.h"
#include "text/grammar.h"

#include <algorithm>
#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace infernix::text {
class Tokenizer;
}

namespace infernix::models {

// RequestError (InvalidToolConstraint) about the request's tools.
[[noreturn]] void refuse_tools(const std::string& message, std::string pointer = {});

// The callable tools of one turn's constrained tool route.
template <class Tool>
struct ToolPolicy {
    std::vector<Tool> tools; // empty: the turn may call none
    bool required = false;
    bool parallel = true;
    bool open     = false; // a call may also name a tool the request does not declare, with any arguments
};

// The tool route `choice` selects over `tools` (in declaration order), with `open` names (PromptOptions::open_tool_names) and
// a content constraint for the turn's `answer`: nullopt when the turn's calls are free (an auto choice of non-strict tools
// under ToolConstraintMode::Automatic without a constrained answer, whose grammar would leave no call, or no tools). Throws
// RequestError (InvalidToolConstraint) for a choice that names an undeclared tool, or a required one with no callable tool.
template <class Tool>
[[nodiscard]] std::optional<ToolPolicy<Tool>> select_tool_policy(const std::vector<Tool>& tools, bool open, const ToolChoice& choice,
                                                                 bool answer) {
    if (choice.allowed_names) {
        for (const std::string& name : *choice.allowed_names) {
            if (std::ranges::find(tools, name, &Tool::name) == tools.end()) { refuse_tools("tool choice refers to undeclared tool: " + name); }
        }
    }
    const bool strict = std::ranges::any_of(tools, &Tool::strict);
    if (choice.mode == ToolChoiceMode::Auto && choice.parallel && !choice.allowed_names &&
        choice.constraints == ToolConstraintMode::Automatic && !strict && !answer) {
        return std::nullopt;
    }
    const bool callable = choice.mode != ToolChoiceMode::None;
    ToolPolicy<Tool> policy;
    policy.required = choice.mode == ToolChoiceMode::Required;
    policy.parallel = choice.parallel;
    policy.open     = open && !choice.allowed_names && callable;
    for (const Tool& tool : tools) {
        if (callable && (!choice.allowed_names || std::ranges::find(*choice.allowed_names, tool.name) != choice.allowed_names->end())) {
            policy.tools.push_back(tool);
        }
    }
    if (policy.tools.empty()) {
        if (policy.required) { refuse_tools("required tool choice has no callable tools"); }
        if (tools.empty()) { return std::nullopt; } // nothing declared: the free route has no call to protect
    }
    return policy;
}

// The compiler over `tokenizer`'s vocabulary: each ordinary token's bytes; each of `markers` 0xFF, a byte no UTF-8 rule
// matches, so no body holds one and only a token-level rule writes one (reserved: a request's GBNF may not name one); every
// other special token no spelling, which no rule admits. `eos`: the model's stop tokens.
[[nodiscard]] std::unique_ptr<text::GrammarCompiler> make_marker_grammar_compiler(const text::Tokenizer& tokenizer, std::vector<TokenId> markers,
                                                                                std::vector<TokenId> eos, std::size_t cache_bytes);

// A strict tool's parameter schema, prepared (text::prepare_json_schema), the object itself at its root. Refuses one that is not an
// object schema: a union of them has no one list of parameters. Call it inside tool_grammar.
[[nodiscard]] std::string strict_tool_schema(const std::string& name, const std::string& parameters, const std::string& pointer);

// Runs `build` for the tool `name`, the request's `index`-th declaration: what goes wrong in its schema becomes a RequestError
// that names the tool and points at its place. `build` gets the pointer to the tool's parameters.
[[nodiscard]] xgrammar::Grammar tool_grammar(const std::string& name, std::size_t index,
                                             const std::function<xgrammar::Grammar(const std::string& pointer)>& build);

// Refuses a turn's content constraint that cannot stand beside calls: only a JSON answer can.
void check_answer_beside_calls(const OutputConstraint& content);

} // namespace infernix::models
