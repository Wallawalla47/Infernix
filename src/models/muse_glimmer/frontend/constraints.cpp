#include "models/muse_glimmer/frontend/constraints.h"

#include "models/output_text.h"
#include "text/json_schema.h"
#include "text/open_tool_name.h"
#include "text/tokenizer.h"

#include <xgrammar/xgrammar.h>
#include "grammar_builder.h"
#include "grammar_functor.h"
#include "json_schema_converter.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace infernix::models::muse_glimmer {
namespace {

using Json = nlohmann::ordered_json;

std::vector<TokenId> markers() { return {kMessageStart, kMessageBody, kEndMessage}; }

// A call names each parameter once: the reader takes one that repeats a name for text (tool_calls.h), and a grammar with free names cannot
// refuse it. This companion does, reading a call as the reader does: a value ends at its first closing tag. Outside a message to a tool
// it looks at the messages' markers alone.
class UniqueParameters final : public text::GrammarStateConstraint {
    using Words = std::vector<std::uint32_t>;
    static constexpr std::string_view kName = "<atem:parameter name=\"", kValueEnd = "</atem:parameter>";
    enum class At : std::uint8_t { Header, Tags, Value };
    struct Cursor {
        At at = At::Header;
        std::string tail; // the header so far; else what may begin the next tag it looks for, or a name so far with its tag
        std::shared_ptr<const std::vector<std::string>> given; // the call's names, as they are spelled; null: none yet
    };

    std::shared_ptr<const std::vector<std::string>> vocabulary_;
    std::shared_ptr<const Words> quotes_;               // the tokens that hold a double quote
    std::shared_ptr<const Cursor> current_, committed_; // null: a message that is no call

    // Drops what lies before the first `tag`, or, where there is none, before what may begin one; whether there is one.
    static bool seek(std::string& tail, std::string_view tag) {
        const std::size_t at = tail.find(tag);
        tail.erase(0, at != tail.npos ? at : tail.size() - longest_suffix_prefix(tail, tag));
        return at != tail.npos;
    }

    // Reads a call's `bytes`; false where they end a name it has given.
    static bool read(Cursor& c, std::string_view bytes) {
        c.tail += bytes;
        for (;;) {
            if (c.at == At::Value) {
                if (!seek(c.tail, kValueEnd)) { return true; }
                c.tail.erase(0, kValueEnd.size());
                c.at = At::Tags;
            }
            if (!seek(c.tail, kName)) { return true; }
            const std::size_t end = c.tail.find('"', kName.size());
            if (end == c.tail.npos) { return true; }
            auto given = std::make_shared<std::vector<std::string>>();
            if (c.given) { *given = *c.given; }
            given->push_back(c.tail.substr(kName.size(), end - kName.size()));
            if (std::find(given->begin(), given->end() - 1, given->back()) != given->end() - 1) { return false; }
            c.given = std::move(given);
            c.tail.erase(0, end + 1);
            c.at = At::Value;
        }
    }

public:
    explicit UniqueParameters(const text::GrammarCompiler& compiler) : vocabulary_(compiler.vocabulary()) {
        quotes_ = compiler.derived<Words>("muse-quotes", [&] {
            auto words = std::make_shared<Words>((vocabulary_->size() + 31) / 32);
            for (std::size_t i = 0; i < vocabulary_->size(); ++i) {
                if ((*vocabulary_)[i].find('"') != std::string::npos) { (*words)[i / 32] |= 1U << (i % 32); }
            }
            return words;
        });
        current_ = committed_ = std::make_shared<Cursor>();
    }

    // Between two values only a token with a quote ends a name. No token holds a whole parameter tag, so none does inside a value, and
    // before a tag has begun none ends one.
    void filter(std::span<std::uint32_t> mask) override {
        if (!current_ || current_->at != At::Tags || !current_->given || current_->tail.empty()) { return; }
        const std::vector<std::string>& given = *current_->given;
        const bool named                      = current_->tail.starts_with(kName);
        const std::string_view name           = named ? std::string_view(current_->tail).substr(kName.size()) : std::string_view();
        const auto begins                     = [&](const std::string& other) { return other.starts_with(name); };
        if (named && std::ranges::none_of(given, begins)) { return; }
        const auto repeats = [&](const std::string& bytes) {
            if (!named) {
                Cursor probe = *current_;
                return !read(probe, bytes);
            }
            const auto rest = std::string_view(bytes).substr(0, bytes.find('"'));
            return std::ranges::any_of(given, [&](const std::string& other) {
                return other.size() == name.size() + rest.size() && other.starts_with(name) && other.ends_with(rest);
            });
        };
        for (std::size_t w = 0; w < quotes_->size(); ++w) {
            for (std::uint32_t bits = mask[w] & (*quotes_)[w]; bits != 0; bits &= bits - 1) {
                const int bit = std::countr_zero(bits);
                if (repeats((*vocabulary_)[32 * w + static_cast<std::size_t>(bit)])) { mask[w] &= ~(1U << bit); }
            }
        }
    }

    bool accept(TokenId token) override {
        if (token == kMessageStart) {
            current_ = std::make_shared<Cursor>();
            return true;
        }
        if (!current_) { return true; }
        if (token == kEndMessage) {
            current_.reset();
            return true;
        }
        if (token == kMessageBody) { // the header is "assistant to=NAME", its first word written by the prompt or the model
            const std::size_t to       = current_->tail.rfind(" to=");
            const std::string_view name = to == current_->tail.npos ? std::string_view() : std::string_view(current_->tail).substr(to + 4);
            const bool call            = !name.empty() && name != "self" && name != "commentary" && name != "user";
            current_                   = call ? std::make_shared<Cursor>(Cursor{.at = At::Tags}) : nullptr;
            return true;
        }
        const std::string& bytes = (*vocabulary_)[static_cast<std::size_t>(token)];
        if (current_->at == At::Value && current_->tail.empty() && bytes.find('<') == bytes.npos) { return true; } // it goes on
        auto next = std::make_shared<Cursor>(*current_);
        if (next->at == At::Header) {
            next->tail += bytes;
        } else if (!read(*next, bytes)) {
            return false;
        }
        current_ = std::move(next);
        return true;
    }
    void confirm() noexcept override { committed_ = current_; }
    void discard() noexcept override { current_ = committed_; }
};

// A call's parameter lines: the strict tool's schema (its root an object), or any.
xgrammar::Grammar parameters(const DeclaredTool& tool) {
    return tool_grammar(tool.name, tool.declaration_index, [&](const std::string& pointer) {
        std::string schema = R"({"type":"object"})";
        if (tool.strict) {
            schema = strict_tool_schema(tool.name, tool.parameters.empty() ? schema : tool.parameters, pointer);
        }
        return xgrammar::JSONSchemaToGrammar(schema, false, std::nullopt, std::pair<std::string, std::string>{", ", ": "}, false,
                                             std::nullopt, false, xgrammar::JSONFormat::kAtemXML);
    });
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
    return make_marker_grammar_compiler(tokenizer, markers(), std::move(eos), cache_bytes);
}

std::optional<ToolPolicy> select_tool_policy(const ToolDeclarations* declared, const ToolChoice& choice, bool answer) {
    static const std::vector<DeclaredTool> none;
    return models::select_tool_policy(declared != nullptr ? declared->tools : none, declared != nullptr && declared->allow_undeclared, choice, answer);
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
    if (calls && content) { check_answer_beside_calls(*content); }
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
    return compiler.compile_model(identity.dump(), build, text::ReasoningFraming{}, {},
                                  calls ? std::make_unique<UniqueParameters>(compiler) : nullptr, mode);
}

} // namespace infernix::models::muse_glimmer
