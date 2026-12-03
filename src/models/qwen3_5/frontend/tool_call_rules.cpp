#include "models/qwen3_5/frontend/tool_call_rules.h"
#include "models/qwen3_5/frontend/call_framing.h"
#include "models/qwen3_5/frontend/call_framing_table.h"
#include "models/qwen3_5/frontend/reasoning_framing.h"
#include "models/qwen3_5/frontend/tool_call_parser.h"

#include <algorithm>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace infernix::models::qwen3_5::frontend {
namespace {
using Contract = ToolCallOutputContract;

// A tool's call as the companion reads it: its parameters in declaration order, which of them have JSON values
// (Contract::Encoding::Json, delimited lexically as the decoder reads them) and which raw ones are free text
// (Contract::Parameter::plain), whether the tool is strict (its parameters in declaration order, none required
// skipped), and whether its call names only its declared parameters (Contract::declared_names).
struct CallShape {
    std::string name;
    bool strict   = false;
    bool declared = false;
    std::vector<std::string> parameters;
    std::vector<bool> json;
    std::vector<bool> plain;
    // A strict call's first required parameter from each index on (parameters.size(): none; one entry past the last
    // index), and its last required one (-1: none).
    std::vector<std::size_t> next_required;
    std::ptrdiff_t last_required = -1;

    [[nodiscard]] std::ptrdiff_t index(const std::string& parameter) const {
        const auto found = std::find(parameters.begin(), parameters.end(), parameter);
        return found == parameters.end() ? -1 : found - parameters.begin();
    }
    // The parameters a strict call may name after `previous`, [first, second): the later ones up to the first
    // required one.
    [[nodiscard]] std::pair<std::size_t, std::size_t> window(std::ptrdiff_t previous) const {
        const auto begin           = static_cast<std::size_t>(previous + 1);
        const std::size_t required = next_required[begin];
        return {begin, required < parameters.size() ? required + 1 : parameters.size()};
    }
};
using CallShapes = std::vector<CallShape>;

bool test(std::span<const std::uint32_t> mask, std::int32_t token) noexcept {
    return ((mask[static_cast<std::size_t>(token) / 32] >> (static_cast<std::uint32_t>(token) % 32)) & 1U) != 0;
}

void set(std::span<std::uint32_t> mask, std::int32_t token) noexcept {
    mask[static_cast<std::size_t>(token) / 32] |= 1U << (static_cast<std::uint32_t>(token) % 32);
}

void clear(std::span<std::uint32_t> mask, std::int32_t token) noexcept {
    mask[static_cast<std::size_t>(token) / 32] &= ~(1U << (static_cast<std::uint32_t>(token) % 32));
}

// The constrained tool route's reading of the output, beside the grammar's matcher: the reasoning with ReasoningCursor
// and the calls with CallFraming, the decoder's decisions on names (call_framing.h: an unknown tool, an empty or
// repeated parameter, a strict tool's undeclared or out-of-order one end the call) and the grammar's own rules on
// what the decoder reads anyway: a function name is a prefix of a tool's; a strict call names a parameter after its
// last one and skips no required one, and closes only after every required one; a declared call (below) names a
// declared parameter it has not given; raw values and names are UTF-8 text; the next call opens only with the model's
// token, which the text after a value's quoted closing lines may not spell either; only a free-text value goes on
// after those closing lines; inside a call no token without bytes is written, and the turn ends only where the calls
// may. A token this reading refuses is masked whatever the grammar admits, so the decoder reads every output the
// masks allow; the vocabulary's CallFramingTable says how each token reads from the call's framing state, its name
// index gives a finite name set's tokens, and the tokens either leaves to the request's state are read here. The
// grammar's reading differs in three places, and this one decides them:
// - `quotes`: in the answer's free text, a `<tool_call>` token inside Markdown code is a quoted example
//   (MarkdownCodeTracker, as the parser reads it), so the matcher does not see it and the text goes on; elsewhere it
//   opens a call. Masking the token there instead would change what the model writes.
// - The grammar's raw string reads the `<tool_call>` token right after a call's closing lines (or after their `\n`
//   when calls are not parallel) as value text, while the decoder takes the token there only as the next call's
//   opener.
// - Names: a non-strict call's names are open in the grammar, which could repeat one; a call that names only its
//   declared parameters (Contract::declared_names) opens NAME at a raw value's `\n</parameter>\n<parameter=NAME>` only
//   when it declares NAME and has not named it yet, and any other NAME makes the line the value's text (the grammar
//   keeps both readings).
class ToolCallRules final : public text::GrammarStateConstraint {
public:
    ToolCallRules(std::shared_ptr<const CallFramingTable> table, std::int32_t tool_call,
                  const text::ReasoningFraming& reasoning, bool combined, bool parallel, bool quotes,
                  std::shared_ptr<const CallShapes> shapes, std::vector<std::int32_t> eos)
        : table_(std::move(table)), tool_call_(tool_call), reasoning_close_(reasoning.close_token),
          body_phase_(combined ? Phase::Branch : Phase::Text), parallel_(parallel), quotes_rule_(quotes),
          shapes_(std::move(shapes)), eos_(std::move(eos)) {
        if (reasoning_close_ && reasoning.separator != kReasoningCloseSeparator) {
            throw std::invalid_argument("the tool grammar's reasoning separator is not Qwen's");
        }
        cursor_.phase     = reasoning_close_ ? Phase::Reasoning : body_phase_;
        cursor_.reasoning = ReasoningCursor(reasoning_close_.has_value());
        committed_        = {cursor_, names_};
    }

    void filter(std::span<std::uint32_t> mask) override {
        // Outside a call no token is refused (step()).
        if (cursor_.phase != Phase::Call) { return; }
        // Inside a call a token without bytes is refused, but the turn's end where the calls may end.
        ends_.clear();
        if (may_end(cursor_)) {
            for (const std::int32_t token : eos_) {
                if (test(mask, token)) { ends_.push_back(token); }
            }
        }
        const bool tool_call = test(mask, tool_call_);
        if (indexed(cursor_)) {
            filter_names(mask);
        } else {
            const CallFramingTable::Entry& entry = table_entry();
            if (entry.allowed_list) {
                // Every token with bytes but the allowed ones is refused.
                kept_.clear();
                uncertain_.clear();
                for (const std::int32_t token : entry.tokens) {
                    if (test(mask, token)) { kept_.push_back(token); }
                }
                for (const std::int32_t token : entry.uncertain) {
                    if (test(mask, token)) { uncertain_.push_back(token); }
                }
                std::fill(mask.begin(), mask.end(), 0U);
                for (const std::int32_t token : kept_) { set(mask, token); }
                for (const std::int32_t token : uncertain_) {
                    if (reads(token)) { set(mask, token); }
                }
            } else {
                for (const std::int32_t token : entry.tokens) { clear(mask, token); }
                for (const std::int32_t token : table_->empty_tokens()) { clear(mask, token); }
                for (const std::int32_t token : entry.uncertain) {
                    if (test(mask, token) && !reads(token)) { clear(mask, token); }
                }
            }
        }
        for (const std::int32_t token : ends_) { set(mask, token); }
        if (tool_call && reads(tool_call_)) {
            set(mask, tool_call_);
        } else {
            clear(mask, tool_call_);
        }
    }

    [[nodiscard]] bool literal(std::int32_t token) const noexcept override { return quoted(cursor_, token); }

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
        const CallShape* shape  = nullptr; // the call's tool
        std::ptrdiff_t previous = -1;      // a strict call's last parameter index
        bool json               = false;   // the parameter being read has a JSON value
        bool plain              = true;    // the raw value being read is free text
    };

    // The current call's names: a token read for a mask reads the committed ones and keeps its own additions.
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

    // CallFraming's sink: the decoder's decisions on the call's tool and names, and the grammar's rules; the rest only
    // reads.
    struct Reader {
        const ToolCallRules& rules;
        Cursor& cursor;
        Names& names;

        [[nodiscard]] bool next_call() const noexcept { return rules.parallel_; }
        [[nodiscard]] bool name(bool function, const std::string& prefix) const {
            const auto begins = [&](const std::string& name) { return name.starts_with(prefix); };
            if (function) {
                return std::any_of(rules.shapes_->begin(), rules.shapes_->end(),
                                   [&](const CallShape& shape) { return begins(shape.name); });
            }
            return rules.next_names(cursor, names, begins);
        }
        bool function(const std::string& name) {
            cursor.shape    = rules.shape(name);
            cursor.previous = -1;
            return cursor.shape != nullptr;
        }
        [[nodiscard]] bool defers() const noexcept { return cursor.shape->declared; }
        [[nodiscard]] bool takes(const std::string& name) const {
            return takes_parameter(cursor.shape->index(name), given(), name);
        }
        // The grammar's quoted parameter line names someone: an empty NAME is no line it reads as text.
        [[nodiscard]] static bool line_text(const std::string& name) noexcept { return !name.empty(); }
        [[nodiscard]] bool may_open() const {
            return rules.next_names(cursor, names, [](const std::string&) { return true; });
        }
        [[nodiscard]] bool may_close() const noexcept { return rules.may_close(cursor); }
        bool parameter(std::string& name) {
            const CallShape& shape     = *cursor.shape;
            const std::ptrdiff_t index = shape.index(name);
            // A strict or declared call names one of the parameters it may name next.
            if ((shape.strict || shape.declared) &&
                !rules.next_names(cursor, names, [&](const std::string& next) { return next == name; })) {
                return false;
            }
            if (!admits_parameter(shape.strict, index, given(), name, cursor.previous)) { return false; }
            cursor.json  = index >= 0 && shape.json[static_cast<std::size_t>(index)];
            cursor.plain = index < 0 || shape.plain[static_cast<std::size_t>(index)];
            names.added.push_back(std::move(name));
            return true;
        }
        [[nodiscard]] auto given() const {
            return [this](const std::string& name) { return names.contains(name); };
        }
        [[nodiscard]] bool json_value() const noexcept { return cursor.json; }
        [[nodiscard]] bool continues() const noexcept { return cursor.plain; }
        [[nodiscard]] static bool utf8() noexcept { return true; }
        [[nodiscard]] static bool opener_bytes() noexcept { return false; }
        [[nodiscard]] static bool spelled_opener() noexcept { return false; }
        void value_text(std::string_view) const noexcept {}
        void json_text(char) const noexcept {}
        void json_depth(int) const noexcept {}
        // A JSON value's validity is the grammar's (the decoder checks it too).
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

    // The parameter names the call may give next off a deferred line, when they are a finite set (a strict call's
    // window, a declared call's declared names not given), each passed to `visit` until it returns true; the result is
    // whether one did. A call whose names are open takes any name it has not given: true.
    template <class Visit> bool next_names(const Cursor& cursor, const Names& names, Visit&& visit) const {
        const CallShape& shape = *cursor.shape;
        if (shape.strict) {
            const auto [begin, end] = shape.window(cursor.previous);
            for (std::size_t at = begin; at < end; ++at) {
                if (visit(shape.parameters[at])) { return true; }
            }
            return false;
        }
        if (shape.declared) {
            for (const std::string& name : shape.parameters) {
                if (!names.contains(name) && visit(name)) { return true; }
            }
            return false;
        }
        return true;
    }

    // Whether the call may close: a strict call has given every required parameter.
    [[nodiscard]] static bool may_close(const Cursor& cursor) noexcept {
        return !cursor.shape->strict || cursor.shape->last_required <= cursor.previous;
    }

    // Whether the turn may end: after a complete call, or at the closing lines of a call that may close (no text
    // after them yet).
    [[nodiscard]] static bool may_end(const Cursor& cursor) noexcept {
        return cursor.call.between_calls() ||
               (cursor.call.closing() && cursor.call.matched() == 0 && may_close(cursor));
    }

    [[nodiscard]] static bool open_names(const Cursor& cursor) noexcept {
        return cursor.shape != nullptr && !cursor.shape->strict && !cursor.shape->declared;
    }

    // Whether the state reads a name of a finite set, whose tokens the name index gives.
    [[nodiscard]] static bool indexed(const Cursor& cursor) noexcept {
        const CallFraming::Phase phase = cursor.call.phase();
        return phase == CallFraming::Phase::FunctionName ||
               (phase == CallFraming::Phase::ParameterName && !cursor.call.deferred() && !open_names(cursor));
    }

    // A finite name set's mask: the tokens that keep the name read so far a prefix of one of the names, and those
    // that complete one with its `>` (read here: they go on past it). Every other token is refused.
    void filter_names(std::span<std::uint32_t> mask) {
        const std::vector<std::string>& vocabulary = table_->vocabulary();
        const std::string& prefix                  = cursor_.call.name();
        kept_.clear();
        uncertain_.clear();
        const auto visit = [&](const std::string& name) {
            if (!name.starts_with(prefix)) { return false; }
            rest_.assign(name, prefix.size());
            rest_.push_back('>');
            for (std::size_t size = 1; size < rest_.size(); ++size) {
                for (const std::int32_t token : table_->starting(std::string_view(rest_).substr(0, size))) {
                    if (vocabulary[static_cast<std::size_t>(token)].size() != size) { break; }
                    if (test(mask, token)) { kept_.push_back(token); }
                }
            }
            for (const std::int32_t token : table_->starting(rest_)) {
                if (test(mask, token)) { uncertain_.push_back(token); }
            }
            return false; // every name
        };
        if (cursor_.call.phase() == CallFraming::Phase::FunctionName) {
            for (const CallShape& shape : *shapes_) { visit(shape.name); }
        } else {
            const Names names{&names_};
            next_names(cursor_, names, visit);
        }
        std::sort(uncertain_.begin(), uncertain_.end());
        uncertain_.erase(std::unique(uncertain_.begin(), uncertain_.end()), uncertain_.end());
        std::fill(mask.begin(), mask.end(), 0U);
        for (const std::int32_t token : kept_) { set(mask, token); }
        for (const std::int32_t token : uncertain_) {
            if (reads(token)) { set(mask, token); }
        }
    }

    // The table's entry for the call's framing state.
    const CallFramingTable::Entry& table_entry() {
        const CallFramingTable::Key key = table_->normalized({cursor_.call.key(), parallel_,
                                                              cursor_.shape != nullptr && cursor_.shape->declared,
                                                              cursor_.json, cursor_.plain, open_names(cursor_)});
        if (entry_ != nullptr && key == entry_key_) { return *entry_; }
        auto found = entries_.find(key);
        if (found == entries_.end()) { found = entries_.emplace(key, &table_->entry(key)).first; }
        entry_key_ = key;
        entry_     = found->second;
        return *entry_;
    }

    // Whether the current state reads `token`.
    bool reads(std::int32_t token) const {
        Cursor cursor = cursor_;
        Names names{&names_};
        return step(cursor, names, token);
    }

    bool quoted(const Cursor& cursor, std::int32_t token) const noexcept {
        return quotes_rule_ && token == tool_call_ && cursor.phase == Phase::Text && cursor.code.in_code();
    }

    bool step(Cursor& cursor, Names& names, std::int32_t token) const {
        const std::vector<std::string>& vocabulary = table_->vocabulary();
        if (cursor.phase == Phase::Reasoning) {
            // The matcher withholds `<tool_call>` in the reasoning and requires the separator after the close. The
            // companion reads no canonical flag, so only the separator's tokens are read by their bytes.
            const bool separator         = cursor.reasoning.phase() == ReasoningCursor::Phase::Separator;
            const std::string_view bytes = separator && token >= 0 && static_cast<std::size_t>(token) < vocabulary.size()
                                               ? std::string_view(vocabulary[static_cast<std::size_t>(token)])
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
            // The token opens a call from free text, a combined grammar's first token, or after a call's closing
            // lines and their `\n`; anywhere else in a call the decoder reads its bytes (a value holds its spelling).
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
            }
            return read_call(cursor, names, kToolCallOpen, true);
        }
        if (token < 0 || static_cast<std::size_t>(token) >= vocabulary.size()) { return true; }
        const std::string& bytes = vocabulary[static_cast<std::size_t>(token)];
        if (cursor.phase == Phase::Text) {
            if (quotes_rule_) { cursor.code.feed(bytes); }
            return true;
        }
        if (cursor.phase == Phase::Call) {
            // A token without bytes: the turn's end where the calls may end; no other.
            if (bytes.empty()) {
                return may_end(cursor) && std::find(eos_.begin(), eos_.end(), token) != eos_.end();
            }
            return read_call(cursor, names, bytes, false);
        }
        // A combined grammar's first byte that is not the `<tool_call>` token begins the JSON answer.
        if (cursor.phase == Phase::Branch && !bytes.empty()) { cursor.phase = Phase::Body; }
        return true;
    }

    // False when the framing or the decoder's decisions refuse the bytes; `token`: they spell the `<tool_call>` token.
    bool read_call(Cursor& cursor, Names& names, std::string_view bytes, bool token) const {
        Reader reader{*this, cursor, names};
        for (std::size_t at = 0; at < bytes.size(); ++at) {
            cursor.call.step(bytes[at], token && at == 0, reader);
            if (cursor.call.invalid()) { return false; }
        }
        return true;
    }

    std::shared_ptr<const CallFramingTable> table_;
    std::int32_t tool_call_;
    std::optional<std::int32_t> reasoning_close_;
    Phase body_phase_;
    bool parallel_;
    bool quotes_rule_;
    std::shared_ptr<const CallShapes> shapes_;
    std::vector<std::int32_t> eos_;
    Cursor cursor_;
    std::vector<std::string> names_;
    Snapshot committed_;
    // The table's entries this request used, and the last one.
    std::unordered_map<CallFramingTable::Key, const CallFramingTable::Entry*, CallFramingTable::KeyHash> entries_;
    CallFramingTable::Key entry_key_;
    const CallFramingTable::Entry* entry_ = nullptr;
    // A mask's tokens kept, the uncertain ones to read, and the turn's end tokens kept; a name's rest with its `>`.
    std::vector<std::int32_t> kept_;
    std::vector<std::int32_t> uncertain_;
    std::vector<std::int32_t> ends_;
    std::string rest_;
};
} // namespace

std::unique_ptr<text::GrammarStateConstraint>
make_tool_call_rules(const text::GrammarCompiler& compiler, const ToolCallOutputContract& contract,
                     std::int32_t tool_call_token, const text::ReasoningFraming& reasoning, bool json_answer) {
    auto shapes = std::make_shared<CallShapes>();
    for (const auto& tool : contract.tools) {
        CallShape shape{.name = tool.name, .strict = tool.strict, .declared = contract.declared_names(tool)};
        for (const auto& parameter : tool.parameters) {
            shape.parameters.push_back(parameter.name);
            shape.json.push_back(parameter.encoding == Contract::Encoding::Json);
            shape.plain.push_back(parameter.plain);
        }
        const std::size_t count = tool.parameters.size();
        shape.next_required.assign(count + 1, count);
        for (std::size_t at = count; at-- > 0;) {
            const bool required     = tool.strict && tool.parameters[at].required;
            shape.next_required[at] = required ? at : shape.next_required[at + 1];
            if (required && shape.last_required < 0) { shape.last_required = static_cast<std::ptrdiff_t>(at); }
        }
        shapes->push_back(std::move(shape));
    }
    auto table = compiler.derived<CallFramingTable>("qwen3_5.call_framing." + std::to_string(tool_call_token), [&] {
        return std::make_shared<const CallFramingTable>(compiler.vocabulary(), tool_call_token);
    });
    // Only a grammar with free text before its calls (an auto choice without a JSON answer) needs quotes.
    const bool quotes = !contract.required && !json_answer;
    return std::make_unique<ToolCallRules>(std::move(table), tool_call_token, reasoning,
                                           json_answer && !contract.required, contract.parallel, quotes,
                                           std::move(shapes), compiler.eos());
}

} // namespace infernix::models::qwen3_5::frontend
