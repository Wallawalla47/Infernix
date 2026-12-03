#include "models/qwen3_5/frontend/tool_grammar.h"
#include "models/qwen3_5/frontend/call_framing.h"
#include "models/qwen3_5/frontend/tool_call_rules.h"
#include "text/json_schema.h"

#include "grammar_builder.h"
#include "grammar_functor.h"
#include "json_schema_converter.h"

#include <algorithm>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <vector>

namespace infernix::models::qwen3_5::frontend {
namespace {
using Json     = nlohmann::ordered_json;
using Contract = ToolCallOutputContract;

// A strict tool's parameter object in Qwen's XML format from `source` (its schema, or a form of it); request errors
// point at the tool's parameters.
xgrammar::Grammar arguments(const Contract::Tool& tool, const std::string& source) {
    try {
        return xgrammar::JSONSchemaToGrammar(text::prepare_json_schema(source), false, std::nullopt,
                                             std::pair<std::string, std::string>{", ", ": "}, false, std::nullopt,
                                             false, xgrammar::JSONFormat::kQwenXML);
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

bool has_constrained(const Contract::Tool& tool) {
    return std::any_of(tool.parameters.begin(), tool.parameters.end(),
                       [&](const Contract::Parameter& parameter) { return constrained(tool, parameter); });
}

// The output's grammar: free text or the JSON answer, and the calls from the model's `<tool_call>` token on as any
// tokens. The companion (tool_call_rules.cpp) reads the calls: their framing, names and free-text values, and with
// the values grammar's matchers the rest of their values.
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
    const auto calls = builder.AddRuleWithHint("calls", builder.AddTokenTagDispatch({{}, false, {}}));
    const auto root =
        (contract.required || body)
            ? builder.AddSequence({builder.AddTokenSet({tool_call}), builder.AddRuleRef(calls)})
            : builder.AddTokenTagDispatch({{{tool_call, calls}}, false, {}});
    auto grammar =
        xgrammar::GrammarNormalizer::Apply(builder.Get(builder.AddRuleWithHint("root", root)));
    return json && !contract.required ? xgrammar::Grammar::Union({*json, grammar}) : grammar;
}

// The values grammar: each strict tool's schema checked as the request's (its request errors), and for the tools with
// a JSON or constrained raw value, `<function=T>\n` and T's parameter object with nothing required (a matcher reads
// one value of a parameter after `<parameter=P>`). Without such a tool it is an empty grammar nobody reads.
xgrammar::Grammar values(const Contract& contract) {
    xgrammar::GrammarBuilder builder;
    std::vector<int32_t> choices;
    for (const auto& tool : contract.tools) {
        if (!tool.strict) continue;
        (void)arguments(tool, tool.grammar_schema_json.empty() ? tool.schema_json : tool.grammar_schema_json);
        if (!has_constrained(tool)) continue;
        const auto object = xgrammar::SubGrammarAdder::Apply(&builder, arguments(tool, tool.values_schema_json));
        choices.push_back(builder.AddSequence(
            {builder.AddByteString(std::string(kFunctionOpen) + tool.name + ">\n"), builder.AddRuleRef(object)}));
    }
    const auto root = choices.empty() ? builder.AddEmptyStr() : builder.AddChoices(choices);
    return xgrammar::GrammarNormalizer::Apply(builder.Get(builder.AddRuleWithHint("root", root)));
}
} // namespace

std::unique_ptr<text::GrammarSession>
compile_tool_grammar(text::GrammarCompiler& compiler, const Contract& contract,
                     std::int32_t tool_call_token, const text::ReasoningFraming& reasoning,
                     std::span<const std::int32_t> continuation,
                     const std::optional<OutputConstraint>& body, text::GrammarCompiler::Compile mode) {
    Json identity{{"qwen_calls", !contract.tools.empty()},
                  {"required", contract.required},
                  {"tool_call_token", tool_call_token}};
    if (body && !body->choices.empty())
        throw RequestError(RequestErrorKind::InvalidJsonSchema,
                           "JSON constraints do not accept literal alternatives");
    if (body) identity["body"] = {{"kind", static_cast<int>(body->kind)}, {"source", body->source}};
    // Every grammar with calls has the companion: its masks are the decoder's reading of the calls. A continuation is
    // read now, by the values grammar too.
    std::unique_ptr<text::GrammarStateConstraint> companion;
    if (!contract.tools.empty()) {
        companion = make_tool_call_rules(
            compiler, contract, tool_call_token, reasoning, body.has_value(),
            compile_tool_values(compiler, contract, continuation.empty() ? mode : text::GrammarCompiler::Compile::Now));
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

std::shared_ptr<text::GrammarPart> compile_tool_values(text::GrammarCompiler& compiler, const Contract& contract,
                                                       text::GrammarCompiler::Compile mode) {
    // The strict tools' schemas compile into the values grammar (failed compilations are cached too, including their
    // declaration error location).
    Json strict = Json::array();
    for (const auto& tool : contract.tools) {
        if (tool.strict) {
            strict.push_back({{"name", tool.name},
                              {"schema", Json::parse(tool.schema_json)},
                              {"source_index", tool.declaration_index}});
        }
    }
    if (strict.empty()) return nullptr;
    auto part = compiler.compile_part(Json{{"qwen_values", std::move(strict)}}.dump(),
                                      [&] { return values(contract); }, mode);
    if (std::none_of(contract.tools.begin(), contract.tools.end(), has_constrained)) return nullptr;
    return part;
}
} // namespace infernix::models::qwen3_5::frontend
