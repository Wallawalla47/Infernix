#include "models/qwen3_5/frontend/tool_grammar.h"
#include "models/qwen3_5/frontend/call_framing.h"
#include "models/qwen3_5/frontend/reasoning_framing.h"
#include "models/qwen3_5/frontend/tool_call_parser.h"
#include "text/json_schema.h"

#include "grammar_builder.h"
#include "grammar_functor.h"
#include "json_schema_converter.h"

#include <nlohmann/json.hpp>
#include <algorithm>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace infernix::models::qwen3_5::frontend {
namespace {
using Json     = nlohmann::ordered_json;
using Contract = ToolCallOutputContract;

// What the companion reads of a tool's calls beyond their framing: the parameter names a call may give when it
// names only its declared ones (Contract::declared_names), and a strict tool's parameters whose values are JSON
// (Contract::Encoding::Json, delimited lexically as the decoder reads them). Only tools with either are listed.
struct CallShape {
    std::string name;
    bool declared = false;
    std::vector<std::string> names; // the declared names (declared)
    std::vector<std::string> json;  // the JSON-valued parameters
};
using CallShapes = std::vector<CallShape>;

bool listed(const std::vector<std::string>& names, const std::string& name) {
    return std::find(names.begin(), names.end(), name) != names.end();
}

// The rules of the constrained tool route the grammar cannot state. `names`: a call names each
// parameter once. Non-strict names are open (the grammar orders strict ones already), so a streamed
// call could otherwise repeat a key it has published. `quotes`: in the answer's free text, a
// `<tool_call>` token inside Markdown code is a quoted example (MarkdownCodeTracker, as the parser
// reads it), so the matcher does not see it and the text goes on; elsewhere it opens a call.
// Masking the token there instead would change what the model writes. The companion reads the reasoning
// with ReasoningCursor and the calls with CallFraming, the output session's and the decoder's readers of
// the framing the grammar emits (reasoning_framing.h, call_framing.h).
// `calls`: the grammar's raw string reads the `<tool_call>` token right after a call's closing lines (or
// after their `\n` when calls are not parallel) as value text, while the decoder takes the token there
// only as the next call's opener, so it is masked there; every tool grammar has this rule. `declared`
// (Contract::declared_names): a raw value's `\n</parameter>\n<parameter=NAME>` opens NAME only when the
// call declares it and has not named it yet; any other NAME makes the line the value's text (the grammar
// keeps both readings).
class ToolCallRules final : public text::GrammarStateConstraint {
public:
    ToolCallRules(std::shared_ptr<const std::vector<std::string>> vocabulary,
                  std::shared_ptr<const std::vector<std::int32_t>> tag_ends, std::int32_t tool_call,
                  const text::ReasoningFraming& reasoning, bool combined, bool parallel, bool names,
                  bool quotes, std::shared_ptr<const CallShapes> shapes)
        : vocabulary_(std::move(vocabulary)), tag_ends_(std::move(tag_ends)), tool_call_(tool_call),
          reasoning_close_(reasoning.close_token), body_phase_(combined ? Phase::Branch : Phase::Text),
          parallel_(parallel), names_rule_(names), quotes_rule_(quotes), shapes_(std::move(shapes)) {
        if (reasoning_close_ && reasoning.separator != kReasoningCloseSeparator) {
            throw std::invalid_argument("the tool grammar's reasoning separator is not Qwen's");
        }
        cursor_.phase     = reasoning_close_ ? Phase::Reasoning : body_phase_;
        cursor_.reasoning = ReasoningCursor(reasoning_close_.has_value());
        committed_        = {cursor_, names_};
    }

    void filter(std::span<std::uint32_t> mask) override {
        if (cursor_.phase == Phase::Call && cursor_.call.after_call() && !cursor_.call.opens_next(parallel_)) {
            mask[static_cast<std::size_t>(tool_call_) / 32] &= ~(1u << (static_cast<std::uint32_t>(tool_call_) % 32));
        }
        if (!names_rule_ || cursor_.phase != Phase::Call || cursor_.call.invalid()) { return; }
        // Only a token holding '>' completes a name; outside a name or a started opener it must also
        // hold the whole opener. Value tokens need no simulation.
        const bool any = cursor_.call.naming();
        for (const std::int32_t id : *tag_ends_) {
            std::uint32_t& word = mask[static_cast<std::size_t>(id) / 32];
            const std::uint32_t bit = 1u << (static_cast<std::uint32_t>(id) % 32);
            if ((word & bit) == 0) { continue; }
            const std::string& bytes = (*vocabulary_)[static_cast<std::size_t>(id)];
            if (!any && bytes.find(kParameterOpen) == std::string::npos) { continue; }
            Cursor cursor = cursor_;
            Names names{&names_};
            if (!step(cursor, names, id)) { word &= ~bit; }
        }
    }

    [[nodiscard]] bool literal(std::int32_t token) const noexcept override {
        return quoted(cursor_, token);
    }

    bool accept(std::int32_t token) override {
        Cursor cursor = cursor_;
        Names names{&names_};
        if (!step(cursor, names, token)) { return false; }
        cursor_ = cursor;
        names.apply(names_);
        return true;
    }

    void confirm() noexcept override { committed_ = {cursor_, names_}; }

    void discard() noexcept override {
        cursor_ = committed_.cursor;
        names_  = committed_.names;
    }

private:
    enum class Phase : std::uint8_t {
        Reasoning, // the reasoning and the separator after its close (read by ReasoningCursor)
        Branch,    // a combined grammar's first output token: calls or the JSON answer
        Text,      // free text before the first call
        Body,      // the JSON answer
        Call,      // the calls, from the first `<tool_call>` token (read by CallFraming)
    };

    struct Cursor {
        Phase phase = Phase::Text;
        ReasoningCursor reasoning;
        MarkdownCodeTracker code; // the free text's Markdown code state (`quotes`)
        CallFraming call;
        const CallShape* shape = nullptr; // the call's tool, when it is listed
        bool json              = false;   // the parameter being read has a JSON value
    };

    // The current call's names: a simulation reads the committed ones and keeps its own additions.
    struct Names {
        const std::vector<std::string>* base;
        bool cleared = false;
        std::vector<std::string> added;

        [[nodiscard]] bool contains(const std::string& name) const {
            return std::find(added.begin(), added.end(), name) != added.end() ||
                   (!cleared && std::find(base->begin(), base->end(), name) != base->end());
        }
        void clear() {
            cleared = true;
            added.clear();
        }
        void apply(std::vector<std::string>& target) {
            if (cleared) { target.clear(); }
            for (auto& name : added) { target.push_back(std::move(name)); }
        }
    };

    struct Snapshot {
        Cursor cursor;
        std::vector<std::string> names;
    };

    // CallFraming's sink: the companion's rules. Only the names rule refuses; the rest only reads.
    struct Reader {
        const ToolCallRules& rules;
        Cursor& cursor;
        Names& names;
        bool refused = false;

        [[nodiscard]] bool next_call() const noexcept { return rules.parallel_; }
        bool function(const std::string& name) {
            cursor.shape = rules.shape(name);
            return true;
        }
        [[nodiscard]] bool defers() const noexcept { return cursor.shape != nullptr && cursor.shape->declared; }
        [[nodiscard]] bool takes(const std::string& name) const {
            return listed(cursor.shape->names, name) && !names.contains(name);
        }
        bool parameter(std::string& name) {
            if (rules.names_rule_ && names.contains(name)) {
                refused = true;
                return false;
            }
            cursor.json = cursor.shape != nullptr && listed(cursor.shape->json, name);
            names.added.push_back(std::move(name));
            return true;
        }
        [[nodiscard]] bool json_value() const noexcept { return cursor.json; }
        void value_text(std::string_view) const noexcept {}
        void json_text(char) const noexcept {}
        void json_depth(int) const noexcept {}
        [[nodiscard]] bool json_end() const noexcept { return true; }
        void value_end(bool) const noexcept {}
        void call_end() const noexcept {}
    };

    [[nodiscard]] const CallShape* shape(const std::string& name) const noexcept {
        for (const CallShape& shape : *shapes_) {
            if (shape.name == name) { return &shape; }
        }
        return nullptr;
    }

    bool quoted(const Cursor& cursor, std::int32_t token) const noexcept {
        return quotes_rule_ && token == tool_call_ && cursor.phase == Phase::Text && cursor.code.in_code();
    }

    bool step(Cursor& cursor, Names& names, std::int32_t token) const {
        if (cursor.phase == Phase::Reasoning) {
            // The matcher withholds `<tool_call>` in the reasoning and requires the separator after the close. The
            // companion reads no canonical flag, so only the separator's tokens are read by their bytes.
            const bool separator         = cursor.reasoning.phase() == ReasoningCursor::Phase::Separator;
            const std::string_view bytes = separator && token >= 0 &&
                                                   static_cast<std::size_t>(token) < vocabulary_->size()
                                               ? std::string_view((*vocabulary_)[static_cast<std::size_t>(token)])
                                               : std::string_view{};
            const ReasoningCursor::Step step = cursor.reasoning.step(token == *reasoning_close_, bytes);
            if (!cursor.reasoning.answering()) { return true; }
            // The answer begins after the separator, in this token when its bytes go on.
            const std::string_view answer = bytes.substr(step.separator);
            cursor.phase                  = body_phase_;
            if (answer.empty()) { return true; }
            if (cursor.phase == Phase::Branch) {
                cursor.phase = Phase::Body;
            } else if (quotes_rule_) {
                cursor.code.feed(answer);
            }
            return true;
        }
        if (quoted(cursor, token)) {
            cursor.code.feed(kToolCallOpen); // text, spelled as the decoder publishes it
            return true;
        }
        if (token == tool_call_) {
            // The token opens a call from free text, a combined grammar's first token, or after a
            // call's closing lines and their `\n`; a value holds it as its spelling.
            if (cursor.phase == Phase::Text || cursor.phase == Phase::Branch) {
                cursor.phase = Phase::Call;
                cursor.call  = {};
                cursor.shape = nullptr;
                names.clear();
                return read_call(cursor, names, kToolCallOpen, true);
            }
            if (cursor.phase != Phase::Call) { return true; }
            if (cursor.call.after_call()) {
                if (!cursor.call.opens_next(parallel_)) { return false; }
                names.clear();
                return read_call(cursor, names, kToolCallOpen, true);
            }
            return cursor.call.phase() != CallFraming::Phase::Value || read_call(cursor, names, kToolCallOpen, false);
        }
        if (token < 0 || static_cast<std::size_t>(token) >= vocabulary_->size()) { return true; }
        const std::string& bytes = (*vocabulary_)[static_cast<std::size_t>(token)];
        if (cursor.phase == Phase::Text) {
            if (quotes_rule_) { cursor.code.feed(bytes); }
            return true;
        }
        if (cursor.phase == Phase::Call) { return read_call(cursor, names, bytes, false); }
        // A combined grammar's first byte that is not the `<tool_call>` token begins the JSON answer.
        if (cursor.phase == Phase::Branch && !bytes.empty()) { cursor.phase = Phase::Body; }
        return true;
    }

    // False when the bytes repeat a parameter name of the call; `token`: they spell the `<tool_call>` token.
    bool read_call(Cursor& cursor, Names& names, std::string_view bytes, bool token) const {
        Reader reader{*this, cursor, names};
        for (std::size_t at = 0; at < bytes.size(); ++at) {
            cursor.call.step(bytes[at], token && at == 0, reader);
            if (reader.refused) { return false; }
        }
        return true;
    }

    std::shared_ptr<const std::vector<std::string>> vocabulary_;
    std::shared_ptr<const std::vector<std::int32_t>> tag_ends_;
    std::int32_t tool_call_;
    std::optional<std::int32_t> reasoning_close_;
    Phase body_phase_;
    bool parallel_;
    bool names_rule_;
    bool quotes_rule_;
    std::shared_ptr<const CallShapes> shapes_;
    Cursor cursor_;
    std::vector<std::string> names_;
    Snapshot committed_;
};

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
    // The calls' shapes the companion reads: each tool whose call may name only its declared parameters
    // (Contract::declared_names), and each strict tool with JSON-valued parameters.
    auto shapes = std::make_shared<CallShapes>();
    for (const auto& tool : contract.tools) {
        Json entry{{"name", tool.name}, {"strict", tool.strict}};
        if (tool.strict) {
            entry["schema"] = Json::parse(tool.schema_json);
            // Failed compilations are cached too, including their declaration error location.
            entry["source_index"] = tool.declaration_index;
            CallShape shape{.name = tool.name};
            for (const auto& parameter : tool.parameters) {
                if (parameter.encoding == Contract::Encoding::Json) { shape.json.push_back(parameter.name); }
            }
            if (!shape.json.empty()) { shapes->push_back(std::move(shape)); }
        } else if (contract.declared_names(tool)) {
            std::vector<std::string> names;
            for (const auto& parameter : tool.parameters) { names.push_back(parameter.name); }
            entry["declared"] = names;
            shapes->push_back(CallShape{.name = tool.name, .declared = true, .names = std::move(names)});
        }
        identity["qwen_tools"].push_back(std::move(entry));
    }
    // The grammar orders a strict tool's parameters, so only non-strict calls need the name rule; only
    // a grammar with free text before its calls (an auto choice without a JSON answer) needs quotes.
    // Every grammar with calls needs the rule for the token after a call's closing lines.
    std::unique_ptr<text::GrammarStateConstraint> companion;
    const bool names  = std::any_of(contract.tools.begin(), contract.tools.end(), [](const auto& tool) { return !tool.strict; });
    const bool quotes = !contract.tools.empty() && !contract.required && !body;
    if (!contract.tools.empty()) {
        companion = std::make_unique<ToolCallRules>(compiler.vocabulary(), compiler.tag_end_tokens(), tool_call_token,
                                                    reasoning, body.has_value() && !contract.required,
                                                    contract.parallel, names, quotes, std::move(shapes));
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
