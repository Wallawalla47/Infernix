#include "models/inkling2/frontend/constraints.h"

#include "text/json_input.h"
#include "text/json_schema.h"
#include "text/open_tool_name.h"
#include "text/tokenizer.h"

#include <xgrammar/xgrammar.h>
#include "grammar_builder.h"
#include "grammar_functor.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>

namespace infernix::models::inkling2 {
namespace {

using Json = nlohmann::ordered_json;

// Makes the local references of a prepared schema (text/json_schema.h), "#" and "#/...", right for a document that holds the schema at the
// JSON pointer `at`.
void move_references(Json& schema, const std::string& at) {
    if (!schema.is_object()) { return; }
    if (const auto reference = schema.find("$ref"); reference != schema.end()) {
        *reference = "#" + at + reference->get_ref<const std::string&>().substr(1);
    }
    for (const char* key : {"properties", "$defs", "definitions"}) { // schemas by name
        if (const auto named = schema.find(key); named != schema.end()) {
            for (Json& part : *named) { move_references(part, at); }
        }
    }
    for (const char* key : {"items", "prefixItems", "additionalItems", "additionalProperties", "anyOf", "oneOf", "allOf"}) {
        const auto parts = schema.find(key);
        if (parts == schema.end()) { continue; }
        if (parts->is_array()) {
            for (Json& part : *parts) { move_references(part, at); }
        } else {
            move_references(*parts, at);
        }
    }
}

// A call's JSON: {"name": NAME, "args": ARGS}, ARGS the strict tool's schema (its root an object) or any object. A schema's arguments are
// generated in its order, so its own ones are put in the order the chat template writes a call back in, by name (dictsort,
// case-sensitive; what lies inside a value keeps its order there): the next prompt then repeats the call.
xgrammar::Grammar call_json(const DeclaredTool& tool) {
    return tool_grammar(tool.name, tool.declaration_index, [&](const std::string& pointer) {
        Json args = Json{{"type", "object"}};
        if (tool.strict) {
            args = text::parse_ordered_json(strict_tool_schema(tool.name, tool.parameters, pointer));
            if (const auto declared = args.find("properties"); declared != args.end()) {
                std::map<std::string, Json> by_name;
                for (const auto& [name, schema] : declared->items()) { by_name.emplace(name, schema); }
                Json sorted = Json::object();
                for (auto& [name, schema] : by_name) { sorted[name] = std::move(schema); }
                *declared = std::move(sorted);
            }
            move_references(args, "/properties/args"); // its place in the call's schema below
        }
        Json properties     = Json::object();
        properties["name"]  = Json{{"const", tool.name}};
        properties["args"]  = std::move(args);
        Json call           = Json::object();
        call["type"]        = "object";
        call["properties"]  = std::move(properties);
        call["required"]    = Json::array({"name", "args"});
        call["additionalProperties"] = false;
        // Insignificant whitespace in runs of at most 32, as a JSON answer takes it (text/json_schema.cpp).
        return xgrammar::Grammar::FromJSONSchema(call.dump(), /*any_whitespace=*/true, std::nullopt, std::nullopt,
                                                 /*strict_mode=*/false, /*max_whitespace_cnt=*/32, false, false);
    });
}

// One turn's grammar (constraints.h), built rule by rule.
class TurnBuilder {
public:
    explicit TurnBuilder(const OutputMarkers& markers) : m_(markers), reserved_(grammar_markers(markers)) {}

    // Any thinking blocks, then the answer block of `content`.
    xgrammar::Grammar answer_turn(const xgrammar::Grammar& content) {
        const std::int32_t answer = answer_block(content);
        return finish(b_.AddSequence({star("thinking_blocks", ref(thinking_block())), b_.AddRuleRef(answer)}));
    }

    // The tool policy's turn, with `content` the JSON answer an auto choice may give instead of calls.
    xgrammar::Grammar tool_turn(const ToolPolicy& policy, const std::optional<xgrammar::Grammar>& content) {
        const std::int32_t thinking = thinking_block();
        if (policy.tools.empty()) {
            // No callable tool: thinking and text blocks only.
            const std::int32_t block = rule("block", b_.AddChoices({b_.AddSequence({ref(thinking)}),
                                                                    b_.AddSequence({ref(text_block())})}));
            return finish(b_.AddSequence({star("blocks", ref(block))}));
        }
        const std::int32_t calls = calls_rule(policy);
        if (policy.required) {
            return finish(b_.AddSequence({star("thinking_blocks", ref(thinking)), ref(calls)}));
        }
        if (content) {
            const std::int32_t answer = answer_block(*content);
            const std::int32_t either =
                rule("answer_or_calls", b_.AddChoices({b_.AddSequence({ref(answer)}), b_.AddSequence({ref(calls)})}));
            return finish(b_.AddSequence({star("thinking_blocks", ref(thinking)), ref(either)}));
        }
        const std::int32_t block =
            rule("block", b_.AddChoices({b_.AddSequence({ref(thinking)}), b_.AddSequence({ref(text_block())})}));
        const std::int32_t tail = rule("calls_tail", b_.AddChoices({b_.AddSequence({ref(calls)}), b_.AddEmptyStr()}));
        return finish(b_.AddSequence({star("blocks", ref(block)), ref(tail)}));
    }

private:
    std::int32_t token(TokenId id) { return b_.AddTokenSet({id}); }
    std::int32_t ref(std::int32_t rule_id) { return b_.AddRuleRef(rule_id); }
    std::int32_t rule(const std::string& name, std::int32_t body) { return b_.AddRuleWithHint(name, body); }
    std::int32_t star(const std::string& name, std::int32_t expr) { return b_.AddRepeatFromExpr(name, expr, 0, -1); }
    // Any token but a marker, repeated.
    std::int32_t free_text(const std::string& name) { return star(name, b_.AddExcludeTokenSet(reserved_)); }

    std::int32_t thinking_block() {
        return rule("thinking", b_.AddSequence({token(m_.message_model), token(m_.thinking), free_text("thinking_text"),
                                                token(m_.end_message)}));
    }

    std::int32_t text_block() {
        return rule("text", b_.AddSequence({token(m_.message_model),
                                            b_.AddTokenSet({m_.content[0], m_.content[1], m_.content[2]}),
                                            free_text("text_text"), token(m_.end_message)}));
    }

    std::int32_t answer_block(const xgrammar::Grammar& content) {
        const std::int32_t body = xgrammar::SubGrammarAdder::Apply(&b_, content);
        return rule("answer", b_.AddSequence({token(m_.message_model), token(m_.content[0]), ref(body),
                                              token(m_.end_message)}));
    }

    // The JSON of a call to a name none of `declared` has, spelled as call_json's: {"name": NAME, "args": OBJECT}.
    std::int32_t open_call_json(std::vector<std::string> declared) {
        const std::int32_t space = b_.AddRepeatFromExpr("open_space", b_.AddCharacterClass({{' ', ' '}, {'\t', '\n'}, {'\r', '\r'}}),
                                                        0, 32);
        const std::int32_t args  = xgrammar::SubGrammarAdder::Apply(
            &b_, xgrammar::Grammar::FromJSONSchema(R"({"type":"object"})", /*any_whitespace=*/true, std::nullopt, std::nullopt,
                                                    /*strict_mode=*/false, /*max_whitespace_cnt=*/32, false, false));
        const auto lit = [&](const char* bytes) { return b_.AddByteString(bytes); };
        return rule("open_call_json",
                    b_.AddSequence({lit("{"), space, lit("\"name\""), space, lit(":"), space, lit("\""),
                                    ref(text::open_tool_name(b_, std::move(declared))), lit("\""), space, lit(","), space,
                                    lit("\"args\""), space, lit(":"), space, ref(args), space, lit("}")}));
    }

    // One call block of any callable tool, or with open names of any other; then, when parallel, more.
    std::int32_t calls_rule(const ToolPolicy& policy) {
        std::vector<std::int32_t> alternatives;
        for (const DeclaredTool& tool : policy.tools) {
            const std::int32_t json = xgrammar::SubGrammarAdder::Apply(&b_, call_json(tool));
            const std::int32_t name =
                rule("call_name", b_.AddChoices({b_.AddSequence({b_.AddByteString(tool.name)}), b_.AddEmptyStr()}));
            alternatives.push_back(b_.AddSequence(
                {token(m_.message_model), ref(name), token(m_.tool_call), ref(json), token(m_.end_message)}));
        }
        if (policy.open) {
            std::vector<std::string> declared;
            for (const DeclaredTool& tool : policy.tools) { declared.push_back(tool.name); }
            const std::int32_t name = rule("open_call_name", b_.AddChoices({b_.AddSequence({ref(text::open_tool_name(b_, declared))}),
                                                                            b_.AddEmptyStr()}));
            alternatives.push_back(b_.AddSequence({token(m_.message_model), ref(name), token(m_.tool_call),
                                                   ref(open_call_json(std::move(declared))), token(m_.end_message)}));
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
    xgrammar::GrammarBuilder b_;
};

} // namespace

std::vector<TokenId> grammar_markers(const OutputMarkers& m) {
    return {m.message_model, m.thinking, m.content[0], m.content[1], m.content[2], m.tool_call, m.end_message};
}

std::unique_ptr<text::GrammarCompiler> make_grammar_compiler(const text::Tokenizer& tokenizer,
                                                           const OutputMarkers& markers, std::vector<TokenId> eos,
                                                           std::size_t cache_bytes) {
    return make_marker_grammar_compiler(tokenizer, grammar_markers(markers), std::move(eos), cache_bytes);
}

std::optional<ToolPolicy> select_tool_policy(const ToolNames* declared, const ToolChoice& choice, bool answer) {
    static const std::vector<DeclaredTool> none;
    return models::select_tool_policy(declared != nullptr ? declared->tools : none, declared != nullptr && declared->open, choice, answer);
}

std::unique_ptr<text::GrammarSession> compile_turn_grammar(text::GrammarCompiler& compiler,
                                                           const OutputMarkers& markers,
                                                           const std::optional<OutputConstraint>& content,
                                                           const ToolPolicy* tools,
                                                           text::GrammarCompiler::Compile mode) {
    const bool calls = tools != nullptr && !tools->tools.empty();
    if (!calls && content) {
        // No call to make (no tool policy, or one that may call none): the content constraint alone.
        const text::ContentFraming framing{
            .key  = "inkling2",
            .wrap = [&](const xgrammar::Grammar& grammar) { return TurnBuilder(markers).answer_turn(grammar); }};
        return compiler.compile_framed(*content, framing, mode);
    }
    if (tools == nullptr) { throw std::logic_error("inkling2 grammar: nothing to constrain"); }
    if (calls && content) { check_answer_beside_calls(*content); }
    Json identity{{"inkling2_tools", Json::array()},
                  {"required", tools->required},
                  {"parallel", tools->parallel},
                  {"open", tools->open},
                  {"markers", grammar_markers(markers)}};
    if (content) { identity["content"] = {{"kind", static_cast<int>(content->kind)}, {"source", content->source}}; }
    for (const DeclaredTool& tool : tools->tools) {
        Json entry{{"name", tool.name}, {"strict", tool.strict}};
        if (tool.strict) {
            entry["parameters"]   = tool.parameters;
            entry["source_index"] = tool.declaration_index; // failed compiles are cached with their error's place
        }
        identity["inkling2_tools"].push_back(std::move(entry));
    }
    const auto build = [&] {
        std::optional<xgrammar::Grammar> answer;
        if (calls && content) {
            // A required turn never answers, but its supplied schema is still the request's: validated, no masks.
            auto grammar = text::build_json_grammar(*content);
            if (!tools->required) { answer = std::move(grammar); }
        }
        try {
            return TurnBuilder(markers).tool_turn(*tools, answer);
        } catch (const xgrammar::LogFatalError& error) {
            refuse_tools(std::string("inkling2 tool grammar: ") + error.what());
        }
    };
    return compiler.compile_model(identity.dump(), build, text::ReasoningFraming{}, {}, nullptr, mode);
}

} // namespace infernix::models::inkling2
