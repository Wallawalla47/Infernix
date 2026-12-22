#include "models/muse_glimmer/frontend/constraints.h"

#include "text/json_schema.h"
#include "text/open_tool_name.h"
#include "text/tokenizer.h"

#include <xgrammar/xgrammar.h>
#include "grammar_builder.h"
#include "grammar_functor.h"
#include "json_schema_converter.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

namespace infernix::models::muse_glimmer {
namespace {

using Json = nlohmann::ordered_json;

constexpr char kMarkerSpelling[] = "\xff"; // not UTF-8: no byte-level rule matches it

std::vector<TokenId> markers() { return {kMessageStart, kMessageBody, kEndMessage}; }

[[noreturn]] void refuse_tools(const std::string& message, std::string pointer = {}) {
    throw RequestError(RequestErrorKind::InvalidToolConstraint, message, std::move(pointer), RequestErrorSource::Tools);
}

// A call's parameter lines: the strict tool's schema (its root an object), or any.
xgrammar::Grammar parameters(const DeclaredTool& tool) {
    const std::string pointer = "/" + std::to_string(tool.declaration_index) + "/parameters";
    try {
        std::string schema = R"({"type":"object"})";
        if (tool.strict) {
            schema          = text::prepare_json_schema(tool.parameters.empty() ? schema : tool.parameters);
            const Json root = Json::parse(schema);
            if (!root.is_object() || root.value("type", Json()) != Json("object")) {
                refuse_tools("tool '" + tool.name + "': a strict tool's parameters must be an object schema", pointer);
            }
        }
        return xgrammar::JSONSchemaToGrammar(schema, false, std::nullopt, std::pair<std::string, std::string>{", ", ": "}, false,
                                             std::nullopt, false, xgrammar::JSONFormat::kAtemXML);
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
    xgrammar::Grammar answer_turn(const xgrammar::Grammar& content) {
        const std::int32_t body = xgrammar::SubGrammarAdder::Apply(&b_, content);
        return finish(b_.AddSequence({lead(false), opener("user"), token(kMessageBody), b_.AddRuleRef(body)}));
    }

    // `content`: the JSON answer an auto choice may give instead of calls.
    xgrammar::Grammar tool_turn(const ToolPolicy& policy, const std::optional<xgrammar::Grammar>& content) {
        std::vector<std::int32_t> endings;
        if (!policy.required) {
            const std::int32_t body = content ? b_.AddRuleRef(xgrammar::SubGrammarAdder::Apply(&b_, *content)) : free_text("answer");
            endings.push_back(b_.AddSequence({opener("user"), token(kMessageBody), body}));
        }
        if (!policy.tools.empty()) { endings.push_back(b_.AddSequence({b_.AddRuleRef(calls(policy))})); }
        const std::int32_t ending = rule("ending", b_.AddChoices(endings));
        return finish(b_.AddSequence({lead(!policy.tools.empty() && !content), b_.AddRuleRef(ending)}));
    }

private:
    std::int32_t token(TokenId id) { return b_.AddTokenSet({id}); }
    std::int32_t rule(const std::string& name, std::int32_t body) { return b_.AddRuleWithHint(name, body); }
    std::int32_t opener(const std::string& recipient) { return b_.AddByteString(" to=" + recipient); }
    std::int32_t free_text(const std::string& name) {
        return b_.AddRepeatFromExpr(name, b_.AddExcludeTokenSet(markers()), 0, -1);
    }

    // Any reasoning (and, beside tools, commentary) messages, each with the next one's opener.
    std::int32_t lead(bool commentary) {
        std::vector<std::int32_t> recipients{b_.AddSequence({opener("self")})};
        if (commentary) { recipients.push_back(b_.AddSequence({opener("commentary")})); }
        const std::int32_t recipient = rule("lead_recipient", b_.AddChoices(recipients));
        const std::int32_t message =
            rule("lead", b_.AddSequence({b_.AddRuleRef(recipient), token(kMessageBody), free_text("lead_text"), token(kEndMessage),
                                         token(kMessageStart), b_.AddByteString("assistant")}));
        return b_.AddRepeatFromExpr("leads", b_.AddRuleRef(message), 0, -1);
    }

    std::int32_t calls(const ToolPolicy& policy) {
        std::vector<std::int32_t> alternatives;
        for (const DeclaredTool& tool : policy.tools) {
            const std::int32_t lines = xgrammar::SubGrammarAdder::Apply(&b_, parameters(tool));
            alternatives.push_back(
                b_.AddSequence({opener(tool.name), token(kMessageBody),
                                b_.AddByteString("<atem:function_calls>\n<atem:invoke name=\"" + tool.name + "\">\n"),
                                b_.AddRuleRef(lines), b_.AddByteString("</atem:invoke>\n</atem:function_calls>")}));
        }
        if (policy.open) {
            // Any other name but the channels'. A grammar cannot hold the invocation to the recipient's name: a call that
            // gives another is published as text.
            std::vector<std::string> taken{"self", "commentary", "user"};
            for (const DeclaredTool& tool : policy.tools) { taken.push_back(tool.name); }
            const std::int32_t name  = text::open_tool_name(b_, std::move(taken));
            const std::int32_t lines = xgrammar::SubGrammarAdder::Apply(&b_, parameters(DeclaredTool{}));
            alternatives.push_back(
                b_.AddSequence({b_.AddByteString(" to="), b_.AddRuleRef(name), token(kMessageBody),
                                b_.AddByteString("<atem:function_calls>\n<atem:invoke name=\""), b_.AddRuleRef(name),
                                b_.AddByteString("\">\n"), b_.AddRuleRef(lines),
                                b_.AddByteString("</atem:invoke>\n</atem:function_calls>")}));
        }
        const std::int32_t call = rule("call", b_.AddChoices(alternatives));
        if (!policy.parallel) { return call; }
        const std::int32_t next = rule("next_call", b_.AddSequence({token(kEndMessage), token(kMessageStart),
                                                                    b_.AddByteString("assistant"), b_.AddRuleRef(call)}));
        return rule("calls", b_.AddSequence({b_.AddRuleRef(call), b_.AddRepeatFromExpr("more_calls", b_.AddRuleRef(next), 0, -1)}));
    }

    xgrammar::Grammar finish(std::int32_t root) {
        return xgrammar::GrammarNormalizer::Apply(b_.Get(b_.AddRuleWithHint("root", root)));
    }

    xgrammar::GrammarBuilder b_;
};

} // namespace

std::unique_ptr<text::GrammarCompiler> make_grammar_compiler(const text::Tokenizer& tokenizer, std::vector<TokenId> eos,
                                                             std::size_t cache_bytes) {
    std::vector<std::string> vocabulary(tokenizer.vocab_size());
    for (std::size_t id = 0; id < vocabulary.size(); ++id) {
        if (!tokenizer.is_valid_token(static_cast<TokenId>(id))) { continue; }
        const auto decoded = tokenizer.decoded_token(static_cast<TokenId>(id));
        if (!decoded.special) { vocabulary[id] = decoded.bytes; }
    }
    for (const TokenId id : markers()) { vocabulary.at(static_cast<std::size_t>(id)) = kMarkerSpelling; }
    return std::make_unique<text::GrammarCompiler>(std::move(vocabulary), std::move(eos), cache_bytes, markers());
}

std::optional<ToolPolicy> select_tool_policy(const ToolDeclarations* declared, const ToolChoice& choice, bool answer) {
    const std::vector<DeclaredTool> none;
    const std::vector<DeclaredTool>& tools = declared != nullptr ? declared->tools : none;
    const auto names = [&](const std::vector<std::string>& list, const std::string& name) {
        return std::ranges::find(list, name) != list.end();
    };
    if (choice.allowed_names) {
        for (const std::string& name : *choice.allowed_names) {
            if (std::ranges::none_of(tools, [&](const DeclaredTool& t) { return t.name == name; })) {
                refuse_tools("tool choice refers to undeclared tool: " + name);
            }
        }
    }
    const bool strict = std::ranges::any_of(tools, [](const DeclaredTool& t) { return t.strict; });
    if (choice.mode == ToolChoiceMode::Auto && choice.parallel && !choice.allowed_names &&
        choice.constraints == ToolConstraintMode::Automatic && !strict && !answer) {
        return std::nullopt;
    }
    ToolPolicy policy;
    policy.required = choice.mode == ToolChoiceMode::Required;
    policy.parallel = choice.parallel;
    policy.open     = declared != nullptr && declared->allow_undeclared && !choice.allowed_names &&
                      choice.mode != ToolChoiceMode::None;
    if (choice.mode != ToolChoiceMode::None) {
        for (const DeclaredTool& tool : tools) {
            if (!choice.allowed_names || names(*choice.allowed_names, tool.name)) { policy.tools.push_back(tool); }
        }
    }
    if (policy.tools.empty()) {
        if (policy.required) { refuse_tools("required tool choice has no callable tools"); }
        if (tools.empty()) { return std::nullopt; } // nothing declared: the free route has no call to protect
    }
    return policy;
}

std::unique_ptr<text::GrammarSession> compile_turn_grammar(text::GrammarCompiler& compiler,
                                                           const std::optional<OutputConstraint>& content,
                                                           const ToolPolicy* tools, text::GrammarCompiler::Compile mode) {
    const bool calls = tools != nullptr && !tools->tools.empty();
    if (!calls && content) {
        const text::ContentFraming framing{
            .key = "muse_glimmer", .wrap = [](const xgrammar::Grammar& grammar) { return TurnBuilder().answer_turn(grammar); }};
        return compiler.compile_framed(*content, framing, mode);
    }
    if (tools == nullptr) { throw std::logic_error("Muse Glimmer grammar: nothing to constrain"); }
    if (calls && content && content->kind != OutputConstraintKind::JsonObject &&
        content->kind != OutputConstraintKind::JsonSchema) {
        throw RequestError(text::constraint_error_kind(content->kind),
                           "active tools can be combined with JSON output constraints");
    }
    Json identity{{"muse_tools", Json::array()}, {"required", tools->required}, {"parallel", tools->parallel}, {"open", tools->open}};
    if (content) { identity["content"] = {{"kind", static_cast<int>(content->kind)}, {"source", content->source}}; }
    for (const DeclaredTool& tool : tools->tools) {
        Json entry{{"name", tool.name}, {"strict", tool.strict}};
        if (tool.strict) {
            entry["parameters"]   = tool.parameters;
            entry["source_index"] = tool.declaration_index; // failed compiles are cached with their error's place
        }
        identity["muse_tools"].push_back(std::move(entry));
    }
    const auto build = [&] {
        std::optional<xgrammar::Grammar> answer;
        if (calls && content) {
            // A required turn never answers, but its supplied schema is still the request's: validated.
            auto grammar = text::build_json_grammar(*content);
            answer = std::move(grammar);
        }
        try {
            return TurnBuilder().tool_turn(*tools, answer);
        } catch (const xgrammar::LogFatalError& error) {
            refuse_tools(std::string("Muse Glimmer tool grammar: ") + error.what());
        }
    };
    return compiler.compile_model(identity.dump(), build, text::ReasoningFraming{}, {}, nullptr, mode);
}

} // namespace infernix::models::muse_glimmer
