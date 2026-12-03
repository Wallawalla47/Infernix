#include "models/qwen3_5/frontend/tool_grammar.h"
#include "models/qwen3_5/frontend/call_framing.h"
#include "models/qwen3_5/frontend/tool_call_rules.h"
#include "text/json_schema.h"

#include "grammar_builder.h"
#include "grammar_functor.h"
#include "json_schema_converter.h"

#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <vector>

namespace infernix::models::qwen3_5::frontend {
namespace {
using Json     = nlohmann::ordered_json;
using Contract = ToolCallOutputContract;

// A non-strict tool's parameter list when its call names only its declared parameters
// (Contract::declared_names): each a raw string, once, in any order (the companion keeps them unique).
std::string declared_arguments_schema(const Contract::Tool& tool) {
    Json properties = Json::object();
    for (const auto& parameter : tool.parameters) { properties[parameter.name] = {{"type", "string"}}; }
    return Json{{"type", "object"}, {"properties", std::move(properties)}, {"additionalProperties", false}}.dump();
}

xgrammar::Grammar arguments(const Contract::Tool& tool, bool declared) {
    try {
        std::string source;
        if (tool.strict)
            source = text::prepare_json_schema(tool.grammar_schema_json.empty() ? tool.schema_json
                                                                               : tool.grammar_schema_json);
        else if (declared)
            source = declared_arguments_schema(tool);
        else
            source = R"({"type":"object","additionalProperties":{"type":"string"}})";
        // Declared names: any order, and a raw value also reads a quoted parameter line as its text.
        return xgrammar::JSONSchemaToGrammar(
            source, false, std::nullopt, std::pair<std::string, std::string>{", ", ": "}, false,
            std::nullopt, declared, xgrammar::JSONFormat::kQwenXML, {}, declared);
    } catch (const RequestError& error) {
        throw RequestError(error.kind(), "tool '" + tool.name + "': " + error.what(),
                           "/" + std::to_string(tool.declaration_index) + "/parameters" +
                               error.pointer(),
                           RequestErrorSource::Tools);
    } catch (const xgrammar::JSONSchemaCompileError& error) {
        const auto kind = error.kind == xgrammar::SchemaErrorType::kUnsupportedSchema
                              ? RequestErrorKind::UnsupportedJsonSchema
                          : error.kind == xgrammar::SchemaErrorType::kUnsatisfiableSchema
                              ? RequestErrorKind::UnsatisfiableJsonSchema
                              : RequestErrorKind::InvalidJsonSchema;
        throw RequestError(kind, "tool '" + tool.name + "': " + error.what(),
                           "/" + std::to_string(tool.declaration_index) + "/parameters" +
                               error.pointer,
                           RequestErrorSource::Tools);
    } catch (const xgrammar::LogFatalError& error) {
        throw RequestError(RequestErrorKind::InvalidToolConstraint,
                           "tool '" + tool.name + "': " + error.what(),
                           "/" + std::to_string(tool.declaration_index) + "/parameters",
                           RequestErrorSource::Tools);
    }
}

xgrammar::Grammar build(const Contract& contract, const std::optional<OutputConstraint>& body,
                        std::int32_t tool_call) {
    std::optional<xgrammar::Grammar> json;
    if (body) json = text::build_json_grammar(*body);
    if (json && contract.tools.empty()) return *json;
    xgrammar::GrammarBuilder builder;
    // Free text is token-level: any token but the `<tool_call>` token, which opens the calls.
    if (contract.tools.empty())
        return builder.Get(builder.AddRuleWithHint(
            "root", builder.AddTokenTagDispatch({{}, false, {tool_call}})));
    std::vector<int32_t> choices;
    std::optional<int32_t> basic_arguments;
    for (const auto& tool : contract.tools) {
        // Open non-strict calls share one parameter list; a strict or declared one is the tool's own.
        const bool declared = contract.declared_names(tool);
        const bool shared   = !tool.strict && !declared;
        const auto body     = shared && basic_arguments
                                  ? *basic_arguments
                                  : xgrammar::SubGrammarAdder::Apply(&builder, arguments(tool, declared));
        if (shared) basic_arguments = body;
        choices.push_back(builder.AddSequence(
            {builder.AddByteString(std::string(kFunctionOpen) + tool.name + ">\n"), builder.AddRuleRef(body),
             builder.AddByteString(std::string(kCallClose))}));
    }
    const auto call_body = builder.AddRuleWithHint("call_body", builder.AddChoices(choices));
    const auto next_call =
        builder.AddSequence({builder.AddByteString("\n"), builder.AddTokenSet({tool_call}),
                             builder.AddRuleRef(call_body)});
    const auto tail  = contract.parallel ? builder.AddRepeatFromExpr("calls", next_call, 0, -1)
                                         : builder.AddEmptyStr();
    const auto first = builder.AddRuleWithHint(
        "calls", builder.AddSequence({builder.AddRuleRef(call_body), tail}));
    const auto root =
        (contract.required || body)
            ? builder.AddSequence({builder.AddTokenSet({tool_call}), builder.AddRuleRef(first)})
            : builder.AddTokenTagDispatch({{{tool_call, first}}, false, {}});
    auto calls =
        xgrammar::GrammarNormalizer::Apply(builder.Get(builder.AddRuleWithHint("root", root)));
    return json && !contract.required ? xgrammar::Grammar::Union({*json, calls}) : calls;
}
} // namespace

std::unique_ptr<text::GrammarSession>
compile_tool_grammar(text::GrammarCompiler& compiler, const Contract& contract,
                     std::int32_t tool_call_token, const text::ReasoningFraming& reasoning,
                     std::span<const std::int32_t> continuation,
                     const std::optional<OutputConstraint>& body, text::GrammarCompiler::Compile mode) {
    Json identity{{"qwen_tools", Json::array()},
                  {"required", contract.required},
                  {"parallel", contract.parallel},
                  {"tool_call_token", tool_call_token}};
    if (body && !body->choices.empty())
        throw RequestError(RequestErrorKind::InvalidJsonSchema,
                           "JSON constraints do not accept literal alternatives");
    if (body) identity["body"] = {{"kind", static_cast<int>(body->kind)}, {"source", body->source}};
    for (const auto& tool : contract.tools) {
        Json entry{{"name", tool.name}, {"strict", tool.strict}};
        if (tool.strict) {
            entry["schema"] = Json::parse(tool.schema_json);
            // Failed compilations are cached too, including their declaration error location.
            entry["source_index"] = tool.declaration_index;
        } else if (contract.declared_names(tool)) {
            std::vector<std::string> names;
            for (const auto& parameter : tool.parameters) { names.push_back(parameter.name); }
            entry["declared"] = std::move(names);
        }
        identity["qwen_tools"].push_back(std::move(entry));
    }
    // Every grammar with calls has the companion: its masks are the decoder's reading of the calls.
    std::unique_ptr<text::GrammarStateConstraint> companion;
    if (!contract.tools.empty()) {
        companion = make_tool_call_rules(compiler, contract, tool_call_token, reasoning, body.has_value());
    }
    // The reasoning may not write the `<tool_call>` token: a call there never runs, and the reasoning,
    // which cannot end the turn, would go on to its budget. Its spelling in ordinary tokens stays
    // reasoning text, as `</think>`'s does.
    text::ReasoningFraming framing = reasoning;
    framing.withheld_token         = tool_call_token;
    return compiler.compile_model(
        identity.dump(), [&] { return build(contract, body, tool_call_token); }, framing,
        continuation, std::move(companion), mode);
}
} // namespace infernix::models::qwen3_5::frontend
