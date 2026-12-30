#include "models/mistral5/frontend/constraints.h"

#include "text/json_input.h"
#include "text/json_schema.h"
#include "text/open_tool_name.h"
#include "text/tokenizer.h"

#include <xgrammar/xgrammar.h>
#include "grammar_builder.h"
#include "grammar_functor.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <bit>
#include <map>
#include <optional>
#include <string_view>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace infernix::models::mistral5 {
namespace {

using Json = nlohmann::ordered_json;

// XGrammar restricts the spelling of keys and permits arbitrary JSON
// values. Its any-order object counts entries but can repeat a key.
// Exclude a used key as soon as no unused key can complete its prefix.
// Markers are separate tokens, but a byte token can finish a string,
// cross several members and start another key.
class UniqueParameters final : public text::GrammarStateConstraint {
    using Names = std::vector<std::string>;
    struct Cursor {
        bool naming = false, expect_key = false, quoted = false, escape = false;
        int depth = 0;
        std::string tool, prefix;
        const Names* names = nullptr;
        std::vector<bool> used;
        std::size_t remaining = 0;

        bool consume(std::string_view bytes) {
            for (char c : bytes) {
                if (!prefix.empty() || (expect_key && c == '"')) {
                    prefix += c;
                    bool allowed = false;
                    for (std::size_t i = 0; i < names->size(); ++i) {
                        const auto& key = (*names)[i];
                        if (used[i] || !key.starts_with(prefix)) { continue; }
                        if (key.size() == prefix.size()) {
                            used[i] = true;
                            --remaining;
                            prefix.clear();
                            expect_key = false;
                        }
                        allowed = true;
                        break;
                    }
                    if (!allowed) { return false; }
                } else if (quoted) {
                    if (escape) { escape = false; }
                    else if (c == '\\') { escape = true; }
                    else if (c == '"') { quoted = false; }
                } else if (c == '"') {
                    quoted = true;
                } else if (c == '{' || c == '[') {
                    if (++depth == 1) { expect_key = true; }
                } else if (c == '}' || c == ']') {
                    if (--depth == 0) {
                        names = nullptr;
                        return true;
                    }
                } else if (c == ',' && depth == 1) {
                    if (!remaining) { return false; }
                    expect_key = true;
                }
            }
            return true;
        }
    };

    using Vocabulary = std::vector<std::string>;
    using Words = std::vector<std::uint32_t>;
    const TokenId calls_, args_;
    std::shared_ptr<const Vocabulary> vocabulary_;
    std::shared_ptr<const Words> commas_;
    std::unordered_map<std::string, Names> sets_;
    std::shared_ptr<const Cursor> committed_, current_;

public:
    UniqueParameters(text::GrammarCompiler& compiler, const OutputMarkers& markers, const ToolPolicy& tools)
        : calls_(markers.tool_calls), args_(markers.args), vocabulary_(compiler.vocabulary()) {
        for (const auto& tool : tools.tools) {
            if (tool.parameter_names.empty()) { continue; }
            auto& keys = sets_[tool.name];
            for (const auto& name : tool.parameter_names) {
                // Match the JSON schema compiler's byte literals. It
                // also escapes DEL, which nlohmann leaves unescaped.
                auto key = Json(name).dump();
                for (auto p = key.find('\x7f'); p != std::string::npos; p = key.find('\x7f', p + 6)) {
                    key.replace(p, 1, "\\u007f");
                }
                keys.push_back(std::move(key));
            }
        }
        commas_ = compiler.derived<Words>("mistral5-commas", [&] {
            auto words = std::make_shared<Words>((vocabulary_->size() + 31) / 32);
            for (std::size_t i = 0; i < vocabulary_->size(); ++i) {
                if ((*vocabulary_)[i].find(',') != std::string::npos) { (*words)[i / 32] |= 1U << (i % 32); }
            }
            return words;
        });
    }

    void filter(std::span<std::uint32_t> mask) override {
        if (!current_ || !current_->names) { return; }
        // Inside a value, only a token containing a comma can
        // reach the next key. Probe with scratch reused per mask.
        const bool value = current_->depth > 0 && !current_->expect_key;
        Cursor probe;
        for (std::size_t w = 0; w < commas_->size(); ++w) {
            auto bits = value ? mask[w] & (*commas_)[w] : mask[w];
            for (; bits; bits &= bits - 1) {
                const int bit = std::countr_zero(bits);
                probe = *current_;
                if (!probe.consume((*vocabulary_)[32 * w + bit])) { mask[w] &= ~(1U << bit); }
            }
        }
    }

    bool accept(TokenId token) override {
        if (token == calls_) {
            auto next = std::make_shared<Cursor>();
            next->naming = true;
            current_ = std::move(next);
        } else if (current_) {
            auto next = std::make_shared<Cursor>(*current_);
            if (token == args_) {
                auto it = sets_.find(next->tool);
                if (it == sets_.end()) { current_.reset(); return true; }
                next->naming = false;
                next->names = &it->second;
                next->remaining = next->names->size();
                next->used.resize(next->remaining);
            } else if (next->naming) {
                next->tool += (*vocabulary_)[token];
            } else if (!next->consume((*vocabulary_)[token])) {
                return false;
            }
            current_ = next->naming || next->names ? std::move(next) : nullptr;
        }
        return true;
    }
    void confirm() noexcept override { committed_ = current_; }
    void discard() noexcept override { current_ = committed_; }
};

// A strict tool keeps its schema. A non-strict tool optionally
// limits member names. Values still take the full JSON grammar.
xgrammar::Grammar call_arguments(const DeclaredTool& tool) {
    return tool_grammar(tool.name, tool.declaration_index, [&](const std::string& pointer) {
        Json args = Json{{"type", "object"}};
        if (tool.strict) {
            args = text::parse_ordered_json(strict_tool_schema(tool.name, tool.parameters, pointer));
        } else if (!tool.parameter_names.empty()) {
            args["properties"] = Json::object();
            for (const auto& name : tool.parameter_names) { args["properties"][name] = Json::object(); }
            args["additionalProperties"] = false;
        }
        // Insignificant whitespace in runs of at most 32, as a JSON answer takes it (text/json_schema.cpp).
        return xgrammar::Grammar::FromJSONSchema(args.dump(), /*any_whitespace=*/true, std::nullopt, std::nullopt,
                                                 /*strict_mode=*/false, /*max_whitespace_cnt=*/32, false,
                                                 /*any_order=*/!tool.parameter_names.empty());
    });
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

    // One call of any callable tool, or with open names of any other; then, when parallel, more.
    std::int32_t calls_rule(const ToolPolicy& policy) {
        // Identical strict schemas share one JSON body. Loose calls share only within
        // an identical ordered list of allowed names. The argument cursor belongs to the call.
        using Body = std::pair<std::optional<std::string_view>, std::vector<std::string>>;
        std::map<Body, std::int32_t> bodies;
        const auto args_for = [&](const DeclaredTool& tool) {
            const auto schema = tool.strict ? std::optional<std::string_view>(tool.parameters) : std::nullopt;
            const auto [it, added] = bodies.try_emplace(Body{schema, tool.parameter_names});
            if (added) { it->second = xgrammar::SubGrammarAdder::Apply(&b_, call_arguments(tool)); }
            return it->second;
        };
        std::vector<std::int32_t> alternatives;
        for (const DeclaredTool& tool : policy.tools) {
            const std::int32_t args = args_for(tool);
            alternatives.push_back(
                b_.AddSequence({token(m_.tool_calls), b_.AddByteString(tool.name), token(m_.args), ref(args)}));
        }
        if (policy.open) {
            std::vector<std::string> declared;
            for (const DeclaredTool& tool : policy.tools) { declared.push_back(tool.name); }
            const std::int32_t args = args_for(DeclaredTool{});
            alternatives.push_back(b_.AddSequence({token(m_.tool_calls), ref(text::open_tool_name(b_, std::move(declared))),
                                                   token(m_.args), ref(args)}));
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
    return make_marker_grammar_compiler(tokenizer, grammar_markers(markers), std::move(eos), cache_bytes);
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
    if (calls && content) { check_answer_beside_calls(*content); }
    Json identity{{"mistral5_tools", Json::array()},
                  {"required", tools->required},
                  {"parallel", tools->parallel},
                  {"open", tools->open},
                  {"reasoning_opened", reasoning_opened},
                  {"markers", grammar_markers(markers)}};
    if (content) { identity["content"] = {{"kind", static_cast<int>(content->kind)}, {"source", content->source}}; }
    bool limited = false;
    for (const DeclaredTool& tool : tools->tools) {
        Json entry{{"name", tool.name}, {"strict", tool.strict}};
        if (!tool.parameter_names.empty()) {
            entry["names"] = tool.parameter_names;
            entry["source_index"] = tool.declaration_index;
            limited = true;
        }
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
    std::unique_ptr<text::GrammarStateConstraint> companion;
    if (limited) { companion = std::make_unique<UniqueParameters>(compiler, markers, *tools); }
    return compiler.compile_model(identity.dump(), build, text::ReasoningFraming{}, {}, std::move(companion), mode);
}

} // namespace infernix::models::mistral5
