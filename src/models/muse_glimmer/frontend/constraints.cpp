#include "models/muse_glimmer/frontend/constraints.h"

#include "models/bounded_text.h"
#include "models/output_text.h"
#include "text/json_input.h"
#include "text/json_schema.h"
#include "text/open_tool_name.h"
#include "text/tokenizer.h"

#include <xgrammar/xgrammar.h>
#include "grammar_builder.h"
#include "grammar_functor.h"
#include "json_schema_converter.h"
#include "json_schema_converter_ext.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace infernix::models::muse_glimmer {
namespace {

using Json = nlohmann::ordered_json;

std::vector<TokenId> markers() { return {kMessageStart, kMessageBody, kEndMessage}; }

// A name as a tag's attribute spells it (the converter's kAtemXML).
std::string spelled(std::string_view name) {
    std::string out;
    for (const char c : name) {
        switch (c) {
        case '&': out += "&amp;"; break;
        case '"': out += "&quot;"; break;
        case '\'': out += "&#39;"; break;
        case '<': out += "&lt;"; break;
        case '>': out += "&gt;"; break;
        default: out += c;
        }
    }
    return out;
}

// A strict tool's parameters whose schema bounds a string's length alone, by the name a tag spells: the companion counts their
// values (models/bounded_text.h).
using LengthBounds = std::map<std::string, TextBounds, std::less<>>;

// Takes them from a prepared parameter object, whose grammar then reads those values as free text.
LengthBounds take_length_bounds(std::string& schema) {
    LengthBounds out;
    Json object      = text::parse_ordered_json(schema);
    const auto named = object.find("properties");
    if (named == object.end() || !named->is_object()) { return out; }
    for (auto& [name, property] : named->items()) {
        if (const auto bounds = length_bounds(property, object)) { out.emplace(spelled(name), *bounds); }
    }
    if (out.empty()) { return out; }
    for (auto& [name, property] : named->items()) {
        if (out.contains(spelled(name))) { property = Json{{"type", "string"}}; }
    }
    schema = object.dump();
    return out;
}

// What a grammar of the calls cannot hold, or not cheaply, held by reading a call as the reader does (a value ends at its first
// closing tag):
// - a call names each parameter once: the reader takes one that repeats a name for text (tool_calls.h), and a grammar with free
//   names cannot refuse it;
// - a strict string whose schema bounds its length alone is counted (`bounds`, by tool);
// - after a parameter the message may end without the closing tags that are left, as the reader takes it (kCallClosing). The model
//   often wants to: refused, it opens parameters it made up, and at times never finds its way out of one. A call without parameters may
//   end so behind its `</atem:invoke>`.
// Outside a message to a tool it looks at the messages' markers alone.
class CallCompanion final : public text::GrammarStateConstraint {
    using Words = std::vector<std::uint32_t>;
    using ToolBounds = std::map<std::string, LengthBounds, std::less<>>;
    static constexpr std::string_view kName = "<atem:parameter name=\"", kValueEnd = "</atem:parameter>", kInvokeEnd = "</atem:invoke>";
    enum class At : std::uint8_t { Header, Tags, Value };
    struct Cursor {
        At at = At::Header;
        std::string tail; // the header so far; else what may begin the next tag it looks for, or a name so far with its tag
        std::shared_ptr<const std::vector<std::string>> given; // the call's names, as they are spelled; null: none yet
        std::string closing;                                   // what the call wrote since its last parameter, while that begins kCallClosing
        bool closable = false;                                 // ...which it does
        std::string bare;                                      // of a call without parameters: what may begin its `</atem:invoke>`
        const LengthBounds* bounds = nullptr;                  // the called tool's counted parameters; null: none
        std::optional<BoundedText> text;                       // the counted value being read (`tail` is empty then)
        bool tagged = false;                                   // ...whose tag still lacks its `>`
    };

    std::shared_ptr<const std::vector<std::string>> vocabulary_;
    std::shared_ptr<const Words> quotes_;               // the tokens that hold a double quote
    ToolBounds bounds_;
    std::shared_ptr<const BoundedTextTokens> lengths_;  // null without a counted parameter
    std::shared_ptr<const Cursor> current_, committed_; // null: a message that is no call

    // Drops what lies before the first `tag`, or, where there is none, before what may begin one; whether there is one.
    static bool seek(std::string& tail, std::string_view tag) {
        const std::size_t at = tail.find(tag);
        tail.erase(0, at != tail.npos ? at : tail.size() - longest_suffix_prefix(tail, tag));
        return at != tail.npos;
    }

    // What follows a parameter: the closing tags, or something else.
    static void follow(Cursor& c, std::string_view bytes) {
        c.closing += bytes;
        c.closable = kCallClosing.starts_with(c.closing);
    }
    static void close_value(Cursor& c) {
        c.at = At::Tags;
        c.closing.clear();
        follow(c, c.tail);
    }

    // Reads a call's `bytes`; false where they end a name it has given, or leave a counted value's bounds.
    static bool read(Cursor& c, std::string_view bytes) {
        c.tail += bytes;
        if (c.closable) {
            follow(c, bytes);
        } else if (c.at == At::Tags && !c.given && c.closing.empty()) {
            c.bare += bytes;
            if (seek(c.bare, kInvokeEnd)) {
                c.closing = kCallClosing.substr(0, 1 + kInvokeEnd.size()); // with the line break that a call without parameters may lack
                follow(c, std::string_view(c.bare).substr(kInvokeEnd.size()));
            }
        }
        for (;;) {
            if (c.at == At::Value && c.text) {
                if (c.tagged) { // the grammar writes nothing before it
                    if (c.tail.empty()) { return true; }
                    c.tail.erase(0, 1);
                    c.tagged = false;
                }
                std::size_t at = 0;
                auto step      = BoundedText::Step::Text;
                while (at < c.tail.size() && step == BoundedText::Step::Text) { step = c.text->step(c.tail[at++], kValueEnd); }
                c.tail.erase(0, at);
                if (step == BoundedText::Step::Refused) { return false; }
                if (step == BoundedText::Step::Text) { return c.text->open(); }
                c.text.reset();
                close_value(c);
            }
            if (c.at == At::Value) {
                if (!seek(c.tail, kValueEnd)) { return true; }
                c.tail.erase(0, kValueEnd.size());
                close_value(c);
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
            c.at       = At::Value;
            c.closable = false;
            if (c.bounds == nullptr) { continue; }
            if (const auto counted = c.bounds->find(c.given->back()); counted != c.bounds->end()) {
                c.text.emplace(counted->second);
                c.tagged = true;
            }
        }
    }

public:
    CallCompanion(const text::GrammarCompiler& compiler, ToolBounds bounds) : vocabulary_(compiler.vocabulary()), bounds_(std::move(bounds)) {
        if (!bounds_.empty()) {
            lengths_ = compiler.derived<BoundedTextTokens>("muse-bounded-text", [&] {
                return std::make_shared<const BoundedTextTokens>(vocabulary_, std::string(kValueEnd));
            });
        }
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
        if (!current_) { return; }
        const auto unread = [&](const std::string& bytes) {
            Cursor probe = *current_;
            return !read(probe, bytes);
        };
        // Clears the tokens of `mask`, among those of `of` where it is given, that `refused` names.
        const auto clear = [&](const Words* of, const auto& refused) {
            for (std::size_t w = 0; w < mask.size(); ++w) {
                for (std::uint32_t bits = of != nullptr ? mask[w] & (*of)[w] : mask[w]; bits != 0; bits &= bits - 1) {
                    const int bit = std::countr_zero(bits);
                    if (refused((*vocabulary_)[32 * w + static_cast<std::size_t>(bit)])) { mask[w] &= ~(1U << bit); }
                }
            }
        };
        if (current_->text) {
            if (current_->tagged) {
                clear(nullptr, unread); // the few tokens that begin with the tag's `>`
            } else {
                lengths_->filter(*current_->text, mask);
            }
            return;
        }
        if (current_->at != At::Tags || current_->tail.empty()) { return; }
        const bool named            = current_->tail.starts_with(kName);
        const std::string_view name = named ? std::string_view(current_->tail).substr(kName.size()) : std::string_view();
        const bool repeatable       = current_->given && (!named || std::ranges::any_of(*current_->given, [&](const std::string& other) {
                                                        return other.starts_with(name);
                                                    }));
        const bool counted          = named && current_->bounds != nullptr &&
                             std::ranges::any_of(*current_->bounds, [&](const auto& entry) { return entry.first.starts_with(name); });
        if (!repeatable && !counted) { return; }
        clear(quotes_.get(), [&](const std::string& bytes) {
            if (!named) { return unread(bytes); }
            const std::size_t end = bytes.find('"');
            const auto rest       = std::string_view(bytes).substr(0, end);
            if (repeatable && std::ranges::any_of(*current_->given, [&](const std::string& other) {
                    return other.size() == name.size() + rest.size() && other.starts_with(name) && other.ends_with(rest);
                })) {
                return true;
            }
            return counted && bytes.size() > end + 2 && unread(bytes); // a token that goes on into a counted value
        });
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
            const auto bounds          = bounds_.find(name);
            current_ = call ? std::make_shared<Cursor>(Cursor{.at = At::Tags, .bounds = bounds == bounds_.end() ? nullptr : &bounds->second})
                            : nullptr;
            return true;
        }
        const std::string& bytes = (*vocabulary_)[static_cast<std::size_t>(token)];
        if (current_->at == At::Value && !current_->text && current_->tail.empty() && bytes.find('<') == bytes.npos) { return true; } // it goes on
        auto next = std::make_shared<Cursor>(*current_);
        if (next->at == At::Header) {
            next->tail += bytes;
        } else if (!read(*next, bytes)) {
            return false;
        }
        current_ = std::move(next);
        return true;
    }
    [[nodiscard]] std::string_view implied_closing() const noexcept override {
        return current_ && current_->closable ? kCallClosing.substr(current_->closing.size()) : std::string_view();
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
            (void)take_length_bounds(schema); // the companion's
        }
        return xgrammar::JSONSchemaToGrammar(schema, false, std::nullopt, std::pair<std::string, std::string>{", ", ": "}, false,
                                             std::nullopt, false, xgrammar::JSONFormat::kAtemXML);
    });
}

// The strict tools' counted parameters. A schema that cannot be prepared has none: building the grammar reports it.
std::map<std::string, LengthBounds, std::less<>> counted_parameters(const ToolPolicy& policy) {
    std::map<std::string, LengthBounds, std::less<>> out;
    for (const DeclaredTool& tool : policy.tools) {
        if (!tool.strict || tool.parameters.find("Length\"") == std::string::npos) { continue; } // most requests: nothing to parse
        try {
            std::string schema = strict_tool_schema(tool.name, tool.parameters, {});
            if (LengthBounds bounds = take_length_bounds(schema); !bounds.empty()) { out.emplace(tool.name, std::move(bounds)); }
        } catch (const RequestError&) {}
    }
    return out;
}

// One turn's grammar (constraints.h), built rule by rule.
class TurnBuilder {
public:
    xgrammar::Grammar answer_turn(const xgrammar::Grammar& content) {
        const std::int32_t body = xgrammar::SubGrammarAdder::Apply(&b_, content);
        return finish(b_.AddSequence({lead(false), opener("user"), token(kMessageBody), b_.AddRuleRef(body)}));
    }

    // `content`: the JSON answer an auto choice may give instead of calls.
    xgrammar::Grammar tool_turn(text::GrammarCompiler& compiler, const ToolPolicy& policy, const std::optional<xgrammar::Grammar>& content) {
        std::vector<std::int32_t> endings;
        if (!policy.required) {
            const std::int32_t body = content ? b_.AddRuleRef(xgrammar::SubGrammarAdder::Apply(&b_, *content)) : free_text("answer");
            endings.push_back(b_.AddSequence({opener("user"), token(kMessageBody), body}));
        }
        if (!policy.tools.empty()) { endings.push_back(b_.AddSequence({b_.AddRuleRef(calls(compiler, policy))})); }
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

    std::int32_t calls(text::GrammarCompiler& compiler, const ToolPolicy& policy) {
        // Each invocation keeps its own recipient and name. Its parameter lines depend only
        // on the strict schema bytes (nullopt for a loose call) and always end at the same tag.
        // All parameter grammars here use the same XML delimiter and no extra exclusions.
        xgrammar::SubGrammarAdder::SharedRule raw{xgrammar::XMLToolCallingConverter::RawStringRule()};
        std::map<std::optional<std::string_view>, std::int32_t> bodies;
        const auto lines_for = [&](const DeclaredTool& tool) {
            const auto schema = tool.strict ? std::optional<std::string_view>(tool.parameters) : std::nullopt;
            const auto [it, added] = bodies.try_emplace(schema);
            if (added) {
                const auto body = tool.strict ? compiler.tool_body("muse:" + tool.parameters, [&] { return parameters(tool); })
                                              : parameters(tool);
                it->second = xgrammar::SubGrammarAdder::Apply(&b_, body, raw);
            }
            return it->second;
        };
        std::vector<std::int32_t> alternatives;
        for (const DeclaredTool& tool : policy.tools) {
            const std::int32_t lines = lines_for(tool);
            alternatives.push_back(
                b_.AddSequence({opener(tool.name), token(kMessageBody),
                                b_.AddByteString("<atem:function_calls>\n<atem:invoke name=\"" + tool.name + "\">\n"),
                                b_.AddRuleRef(lines), b_.AddByteString("</atem:invoke>\n</atem:function_calls>")}));
        }
        if (policy.open) {
            // Any other name but the channels'. A grammar cannot hold the invocation to the recipient's name: a call that
            // gives another is published as text (OutputSession).
            std::vector<std::string> taken{"self", "commentary", "user"};
            for (const DeclaredTool& tool : policy.tools) { taken.push_back(tool.name); }
            const std::int32_t name  = text::open_tool_name(b_, std::move(taken));
            const std::int32_t lines = lines_for(DeclaredTool{});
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
            entry["parameters"]   = text::tool_schema_key(tool.parameters);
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
            return TurnBuilder().tool_turn(compiler, *tools, answer);
        } catch (const xgrammar::LogFatalError& error) {
            refuse_tools(std::string("Muse Glimmer tool grammar: ") + error.what());
        }
    };
    return compiler.compile_model(identity.dump(), build, text::ReasoningFraming{}, {},
                                  calls ? std::make_unique<CallCompanion>(compiler, counted_parameters(*tools)) : nullptr, mode);
}

} // namespace infernix::models::muse_glimmer
