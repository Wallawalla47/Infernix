#include "models/qwen3_5/frontend/tool_grammar.h"
#include "models/qwen3_5/frontend/call_framing.h"
#include "models/qwen3_5/frontend/tool_call_rules.h"
#include "text/json_input.h"
#include "text/json_schema.h"

#include "grammar_builder.h"
#include "grammar_functor.h"
#include "json_schema_converter.h"
#include "json_schema_converter_ext.h"

#include <algorithm>
#include <map>
#include <set>
#include <string_view>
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

// The output's grammar without calls (tool choice none; with calls the companion reads the whole output): the JSON
// answer, or token-level free text with any token but the `<tool_call>` token.
xgrammar::Grammar build(const std::optional<OutputConstraint>& body, std::int32_t tool_call) {
    if (body) return text::build_json_grammar(*body);
    xgrammar::GrammarBuilder builder;
    return builder.Get(builder.AddRuleWithHint("root", builder.AddTokenTagDispatch({{}, false, {tool_call}})));
}

// The values grammar: each strict tool's schema checked as the request's (its request errors), and for the tools with
// a JSON or constrained raw value, `<function=T>\n` and T's parameter object with nothing required (a matcher reads
// one value of a parameter after `<parameter=P>`). Without such a tool it is an empty grammar nobody reads.
xgrammar::Grammar values(text::GrammarCompiler& compiler, const Contract& contract) {
    xgrammar::GrammarBuilder builder;
    std::vector<int32_t> choices;
    // Validation includes required properties. The value matcher reads a relaxed
    // schema, so sharing its body must never skip validation of a different original.
    // All parameter grammars here use the same XML delimiter and no extra exclusions.
    xgrammar::SubGrammarAdder::SharedRule raw{xgrammar::XMLToolCallingConverter::RawStringRule()};
    std::set<std::string_view> checked;
    std::map<std::string_view, std::int32_t> bodies;
    for (const auto& tool : contract.tools) {
        if (!tool.strict) continue;
        const auto& schema = tool.grammar_schema_json.empty() ? tool.schema_json : tool.grammar_schema_json;
        if (checked.insert(schema).second) {
            // A tool's position or siblings can change between steps. Only
            // cache successful validation of the exact original grammar
            // input. Failures still name this declaration and its index.
            compiler.checked("qwen_xml_parameters:" + schema, [&] { (void)arguments(tool, schema); });
        }
        if (!has_constrained(tool)) continue;
        const auto [it, added] = bodies.try_emplace(tool.values_schema_json);
        if (added) {
            const auto body = compiler.tool_body("qwen:" + tool.values_schema_json, [&] { return arguments(tool, tool.values_schema_json); });
            it->second = xgrammar::SubGrammarAdder::Apply(&builder, body, raw);
        }
        choices.push_back(builder.AddSequence(
            {builder.AddByteString(std::string(kFunctionOpen) + tool.name + ">\n"), builder.AddRuleRef(it->second)}));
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
    if (body && !body->choices.empty())
        throw RequestError(RequestErrorKind::InvalidJsonSchema,
                           "JSON constraints do not accept literal alternatives");
    const text::GrammarCompiler::Compile part_mode = continuation.empty() ? mode : text::GrammarCompiler::Compile::Now;
    if (!contract.tools.empty()) {
        // The companion reads the whole output (a native session: nothing compiles for the framing); only the strict
        // tools' values and a JSON answer beside the calls have grammars of their own. A required call leaves no room
        // for the answer, whose schema is still the request's to check. A continuation is read now, by those grammars
        // too.
        std::shared_ptr<text::GrammarPart> values = compile_tool_values(compiler, contract, part_mode);
        std::shared_ptr<text::GrammarPart> answer = compile_tool_answer(compiler, contract, body, part_mode);
        return compiler.native_session(
            make_tool_call_rules(compiler, contract, tool_call_token, reasoning, std::move(values), std::move(answer)),
            continuation);
    }
    Json identity{{"qwen_calls", false}, {"required", contract.required}, {"tool_call_token", tool_call_token}};
    if (body) identity["body"] = {{"kind", static_cast<int>(body->kind)}, {"source", body->source}};
    // The reasoning may not write the `<tool_call>` token: a call there never runs, and the reasoning,
    // which cannot end the turn, would go on to its budget. Its spelling in ordinary tokens stays
    // reasoning text, as `</think>`'s does.
    text::ReasoningFraming framing = reasoning;
    framing.withheld_token         = tool_call_token;
    return compiler.compile_model(
        identity.dump(), [&] { return build(body, tool_call_token); }, framing, continuation, {}, mode);
}

std::shared_ptr<text::GrammarPart> compile_tool_answer(text::GrammarCompiler& compiler, const Contract& contract,
                                                       const std::optional<OutputConstraint>& body,
                                                       text::GrammarCompiler::Compile mode) {
    if (!body) return nullptr;
    const std::string identity =
        Json{{"qwen_answer", {{"kind", static_cast<int>(body->kind)}, {"source", body->source}}}}.dump();
    if (contract.required) {
        // The request's schema all the same, checked once per schema.
        compiler.checked(identity, [&] { (void)text::build_json_grammar(*body); });
        return nullptr;
    }
    return compiler.compile_part(identity, [&] { return text::build_json_grammar(*body); }, mode);
}

std::shared_ptr<text::GrammarPart> compile_tool_values(text::GrammarCompiler& compiler, const Contract& contract,
                                                       text::GrammarCompiler::Compile mode) {
    // The strict tools' schemas compile into the values grammar (failed compilations are cached too, including their
    // declaration error location).
    Json strict = Json::array();
    for (const auto& tool : contract.tools) {
        if (tool.strict) {
            strict.push_back({{"name", tool.name},
                              {"schema", text::parse_ordered_json(tool.schema_json)},
                              {"source_index", tool.declaration_index}});
        }
    }
    if (strict.empty()) return nullptr;
    auto part = compiler.compile_part(Json{{"qwen_values", std::move(strict)}}.dump(),
                                      [&] { return values(compiler, contract); }, mode);
    if (std::none_of(contract.tools.begin(), contract.tools.end(), has_constrained)) return nullptr;
    return part;
}
} // namespace infernix::models::qwen3_5::frontend
