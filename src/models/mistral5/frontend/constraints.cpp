#include "models/mistral5/frontend/constraints.h"

#include "text/json_schema.h"
#include "text/tokenizer.h"

#include <xgrammar/xgrammar.h>
#include "grammar_builder.h"
#include "grammar_functor.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace infernix::models::mistral5 {
namespace {

using Json = nlohmann::ordered_json;

// A marker's spelling: not UTF-8, so no byte-level rule matches it (constraints.h).
constexpr char kMarkerSpelling[] = "\xff";

[[noreturn]] void refuse_tools(const std::string& message, std::string pointer = {}) {
    throw RequestError(RequestErrorKind::InvalidToolConstraint, message, std::move(pointer), RequestErrorSource::Tools);
}

// A call's arguments: the strict tool's schema (its root an object) or any JSON object.
xgrammar::Grammar call_arguments(const DeclaredTool& tool) {
    const std::string pointer = "/" + std::to_string(tool.declaration_index) + "/parameters";
    try {
        Json args = Json{{"type", "object"}};
        if (tool.strict) {
            args = Json::parse(text::prepare_json_schema(tool.parameters));
            if (!args.is_object() || args.value("type", Json()) != Json("object")) {
                refuse_tools("tool '" + tool.name + "': a strict tool's parameters must be an object schema", pointer);
            }
        }
        // Insignificant whitespace in runs of at most 32, as a JSON answer takes it (text/json_schema.cpp).
        return xgrammar::Grammar::FromJSONSchema(args.dump(), /*any_whitespace=*/true, std::nullopt, std::nullopt,
                                                 /*strict_mode=*/false, /*max_whitespace_cnt=*/32, false, false);
    } catch (const RequestError& error) {
        if (error.source() == RequestErrorSource::Tools) { throw; }
        throw RequestError(error.kind(), "tool '" + tool.name + "': " + error.what(), pointer + error.pointer(),
                           RequestErrorSource::Tools);
    } catch (const xgrammar::JSONSchemaCompileError& error) {
        const auto kind = error.kind == xgrammar::SchemaErrorType::kUnsupportedSchema ? RequestErrorKind::UnsupportedJsonSchema
                          : error.kind == xgrammar::SchemaErrorType::kUnsatisfiableSchema
                              ? RequestErrorKind::UnsatisfiableJsonSchema
                              : RequestErrorKind::InvalidJsonSchema;
        throw RequestError(kind, "tool '" + tool.name + "': " + error.what(), pointer + error.pointer,
                           RequestErrorSource::Tools);
    } catch (const xgrammar::LogFatalError& error) {
        refuse_tools("tool '" + tool.name + "': " + error.what(), pointer);
    } catch (const nlohmann::json::exception& error) {
        refuse_tools("tool '" + tool.name + "': " + error.what(), pointer);
    }
}

// One turn's grammar (constraints.h), built rule by rule.
class TurnBuilder {
public:
    TurnBuilder(const OutputMarkers& markers, bool reasoning_opened)
        : m_(markers), reserved_(grammar_markers(markers)), opened_(reasoning_opened) {}

    // The reasoning, then the answer `content`.
    xgrammar::Grammar answer_turn(const xgrammar::Grammar& content) {
        const std::int32_t body = xgrammar::SubGrammarAdder::Apply(&b_, content);
        return finish(b_.AddSequence({ref(reasoning()), ref(body)}));
    }

    // The tool policy's turn, with `content` the JSON answer an auto choice may give instead of calls.
    xgrammar::Grammar tool_turn(const ToolPolicy& policy, const std::optional<xgrammar::Grammar>& content) {
        const std::int32_t thinking = reasoning();
        if (policy.tools.empty()) { return finish(b_.AddSequence({ref(thinking), free_text("text")})); }
        const std::int32_t calls = calls_rule(policy);
        if (policy.required) { return finish(b_.AddSequence({ref(thinking), ref(calls)})); }
        if (content) {
            const std::int32_t answer = xgrammar::SubGrammarAdder::Apply(&b_, *content);
            const std::int32_t either =
                rule("answer_or_calls", b_.AddChoices({b_.AddSequence({ref(answer)}), b_.AddSequence({ref(calls)})}));
            return finish(b_.AddSequence({ref(thinking), ref(either)}));
        }
        const std::int32_t tail = rule("calls_tail", b_.AddChoices({b_.AddSequence({ref(calls)}), b_.AddEmptyStr()}));
        return finish(b_.AddSequence({ref(thinking), free_text("text"), ref(tail)}));
    }

private:
    std::int32_t token(TokenId id) { return b_.AddTokenSet({id}); }
    std::int32_t ref(std::int32_t rule_id) { return b_.AddRuleRef(rule_id); }
    std::int32_t rule(const std::string& name, std::int32_t body) { return b_.AddRuleWithHint(name, body); }
    std::int32_t star(const std::string& name, std::int32_t expr) { return b_.AddRepeatFromExpr(name, expr, 0, -1); }
    // Any token but a marker, repeated.
    std::int32_t free_text(const std::string& name) { return star(name, b_.AddExcludeTokenSet(reserved_)); }

    // The turn's reasoning: [THINK] blocks, the first one already open when the prompt left it open.
    std::int32_t reasoning() {
        const std::int32_t block = rule(
            "thinking", b_.AddSequence({token(m_.think), free_text("thinking_text"), token(m_.think_end)}));
        const std::int32_t blocks = star("thinking_blocks", ref(block));
        if (!opened_) { return rule("reasoning", b_.AddSequence({blocks})); }
        return rule("reasoning",
                    b_.AddSequence({free_text("open_thinking_text"), token(m_.think_end), blocks}));
    }

    // One call of any callable tool; then, when parallel, more.
    std::int32_t calls_rule(const ToolPolicy& policy) {
        std::vector<std::int32_t> alternatives;
        for (const DeclaredTool& tool : policy.tools) {
            const std::int32_t args = xgrammar::SubGrammarAdder::Apply(&b_, call_arguments(tool));
            alternatives.push_back(
                b_.AddSequence({token(m_.tool_calls), b_.AddByteString(tool.name), token(m_.args), ref(args)}));
        }
        const std::int32_t call = rule("call", b_.AddChoices(alternatives));
        const std::int32_t more = policy.parallel ? star("more_calls", ref(call)) : b_.AddEmptyStr();
        return rule("calls", b_.AddSequence({ref(call), more}));
    }

    xgrammar::Grammar finish(std::int32_t root) {
        return xgrammar::GrammarNormalizer::Apply(b_.Get(b_.AddRuleWithHint("root", root)));
    }

    const OutputMarkers& m_;
    std::vector<TokenId> reserved_;
    bool opened_ = false;
    xgrammar::GrammarBuilder b_;
};

} // namespace

std::vector<TokenId> grammar_markers(const OutputMarkers& m) { return {m.think, m.think_end, m.tool_calls, m.args}; }

std::unique_ptr<text::GrammarCompiler> make_grammar_compiler(const text::Tokenizer& tokenizer,
                                                           const OutputMarkers& markers, std::vector<TokenId> eos,
                                                           std::size_t cache_bytes) {
    std::vector<std::string> vocabulary(tokenizer.vocab_size());
    for (std::size_t id = 0; id < vocabulary.size(); ++id) {
        if (!tokenizer.is_valid_token(static_cast<TokenId>(id))) { continue; }
        const auto decoded = tokenizer.decoded_token(static_cast<TokenId>(id));
        if (!decoded.special) { vocabulary[id] = decoded.bytes; }
    }
    std::vector<TokenId> reserved = grammar_markers(markers);
    for (const TokenId id : reserved) {
        if (id < 0 || static_cast<std::size_t>(id) >= vocabulary.size()) {
            throw std::invalid_argument("mistral5 grammar: a marker is outside the vocabulary");
        }
        vocabulary[static_cast<std::size_t>(id)] = kMarkerSpelling;
    }
    return std::make_unique<text::GrammarCompiler>(std::move(vocabulary), std::move(eos), cache_bytes,
                                                   std::move(reserved));
}

std::optional<ToolPolicy> select_tool_policy(const std::vector<DeclaredTool>& tools, const ToolChoice& choice) {
    if (choice.allowed_names) {
        for (const std::string& name : *choice.allowed_names) {
            if (std::none_of(tools.begin(), tools.end(), [&](const DeclaredTool& t) { return t.name == name; })) {
                refuse_tools("tool choice refers to undeclared tool: " + name);
            }
        }
    }
    const bool strict = std::any_of(tools.begin(), tools.end(), [](const DeclaredTool& t) { return t.strict; });
    if (choice.mode == ToolChoiceMode::Auto && choice.parallel && !choice.allowed_names &&
        choice.constraints == ToolConstraintMode::Automatic && !strict) {
        return std::nullopt;
    }
    ToolPolicy policy;
    policy.required = choice.mode == ToolChoiceMode::Required;
    policy.parallel = choice.parallel;
    if (choice.mode != ToolChoiceMode::None) {
        for (const DeclaredTool& tool : tools) {
            if (!choice.allowed_names || std::find(choice.allowed_names->begin(), choice.allowed_names->end(),
                                                   tool.name) != choice.allowed_names->end()) {
                policy.tools.push_back(tool);
            }
        }
    }
    if (policy.tools.empty()) {
        if (policy.required) { refuse_tools("required tool choice has no callable tools"); }
        if (tools.empty()) { return std::nullopt; } // nothing declared: the free route has no call to protect
    }
    return policy;
}

std::unique_ptr<text::GrammarSession> compile_turn_grammar(text::GrammarCompiler& compiler,
                                                           const OutputMarkers& markers,
                                                           const std::optional<OutputConstraint>& content,
                                                           const ToolPolicy* tools, bool reasoning_opened,
                                                           text::GrammarCompiler::Compile mode) {
    const bool calls = tools != nullptr && !tools->tools.empty();
    if (!calls && content) {
        // No call to make (no tool policy, or one that may call none): the content constraint alone.
        const text::ContentFraming framing{
            .key  = reasoning_opened ? "mistral5-open" : "mistral5",
            .wrap = [&](const xgrammar::Grammar& grammar) {
                return TurnBuilder(markers, reasoning_opened).answer_turn(grammar);
            }};
        return compiler.compile_framed(*content, framing, mode);
    }
    if (tools == nullptr) { throw std::logic_error("mistral5 grammar: nothing to constrain"); }
    if (calls && content && content->kind != OutputConstraintKind::JsonObject &&
        content->kind != OutputConstraintKind::JsonSchema) {
        throw RequestError(text::constraint_error_kind(content->kind),
                           "active tools can be combined with JSON output constraints");
    }
    Json identity{{"mistral5_tools", Json::array()},
                  {"required", tools->required},
                  {"parallel", tools->parallel},
                  {"reasoning_opened", reasoning_opened},
                  {"markers", grammar_markers(markers)}};
    if (content) { identity["content"] = {{"kind", static_cast<int>(content->kind)}, {"source", content->source}}; }
    for (const DeclaredTool& tool : tools->tools) {
        Json entry{{"name", tool.name}, {"strict", tool.strict}};
        if (tool.strict) {
            entry["parameters"]   = tool.parameters;
            entry["source_index"] = tool.declaration_index; // failed compiles are cached with their error's place
        }
        identity["mistral5_tools"].push_back(std::move(entry));
    }
    const auto build = [&] {
        std::optional<xgrammar::Grammar> answer;
        if (calls && content) {
            // A required turn never answers, but its supplied schema is still the request's: validated, no masks.
            auto grammar = text::build_json_grammar(*content);
            if (!tools->required) { answer = std::move(grammar); }
        }
        try {
            return TurnBuilder(markers, reasoning_opened).tool_turn(*tools, answer);
        } catch (const xgrammar::LogFatalError& error) {
            refuse_tools(std::string("mistral5 tool grammar: ") + error.what());
        }
    };
    return compiler.compile_model(identity.dump(), build, text::ReasoningFraming{}, {}, nullptr, mode);
}

} // namespace infernix::models::mistral5
