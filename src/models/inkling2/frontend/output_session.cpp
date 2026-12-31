#include "models/inkling2/frontend/output_session.h"

#include "models/call_loop.h"
#include "models/json_argument_stream.h"
#include "models/output_text.h"
#include "models/reasoning_loop.h"
#include "models/tool_parameter_types.h"
#include "models/turn_grammar.h"
#include "runtime/contract/execution.h"
#include "text/grammar.h"
#include "text/json_input.h"
#include "text/tokenizer.h"
#include "text/unicode.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <limits>
#include <stdexcept>
#include <utility>

namespace infernix::models::inkling2 {
namespace {

// Where the turn is: between blocks (headers, stray text and the end-of-turn token publish nothing), or inside a
// thinking, content or tool-call block until its <|end_message|>.
enum class Phase : std::uint8_t { Between, Reasoning, Content, Call };

// Everything one round's preview copies: the decoder's position, the thinking budget's accounting and the calls the
// turn has completed.
struct State {
    Phase phase = Phase::Between;
    std::string utf8_pending;                // an incomplete code point of the open block
    StopChannels channels;
    StopChannels before_notation;
    std::string call_body;                   // the open call's bytes
    // A call published as it is written (Settings::constrained_calls), from its arguments' first byte on: its name (empty
    // before), what went out of its arguments, and the rest of them.
    std::string call_name, call_arguments;
    JsonArgumentStream call_stream;
    bool call_cut_short = false; // it ended before its arguments did: the grammar refuses the token that did it, read here first
    LoopGuard loop;                          // over every thinking block of the turn (ThinkingControlOptions::loop)
    CallLoopGuard call_loop;                 // over the turn's calls
    JsonAnswerLoopGuard answer_loop;         // over a JSON answer's strings
    bool terminal                  = false;
    std::uint32_t reasoning_tokens = 0;
    // The tokens of the canonical thinking block, whatever the output shows (DR-367): raw output keeps no phase, so
    // raw_phase follows the blocks for it.
    std::uint32_t canonical_reasoning_tokens = 0;
    Phase raw_phase                          = Phase::Between;
    std::optional<std::uint32_t> matched_stop_order;
    std::uint32_t model_thinking_tokens = 0;
    std::uint32_t injected_tokens       = 0;
    bool control_pending                = false;
    bool applied                        = false; // the control closed the thinking
    // A thinking block closed on its own with the budget used up: the budget is spent, as an applied control spends
    // it (answer rounds are not held to one token, and reasoning_ban refuses another thinking block for the turn).
    bool spent = false;
    std::vector<GeneratedToolCall> calls;
    ToolCallParseDiagnostics diagnostics;
    // A constrained turn's branch (ConstraintObservation::branch): it opened a content block, or a call block.
    bool opened_content = false;
    bool opened_call    = false;
    // A <|content_text|> block that may be calls in an XML notation (Settings::notation_tools): Open while the block's
    // text begins (or may still begin) with a notation opener, its output held in notation_output and its text kept;
    // Closed once the closed block parsed as calls (notation_calls), until what follows decides. A block that is not
    // one publishes what it held, as it would have unheld (stop strings matched it as it came).
    enum class Notation : std::uint8_t { None, Open, Closed };
    Notation notation = Notation::None;
    std::string notation_text;
    PublishedOutput notation_output;
    std::vector<GeneratedToolCall> notation_calls;
};

// Where the arguments of a call block's text begin, `{"name": NAME, "args": ` as the constrained turn's grammar frames it, and
// the name's JSON string; npos while they have not.
std::size_t arguments_begin(std::string_view body, std::string_view& name) {
    std::size_t at   = 0;
    const auto space = [&] {
        while (at < body.size() && (body[at] == ' ' || body[at] == '\t' || body[at] == '\n' || body[at] == '\r')) { ++at; }
    };
    const auto take = [&](std::string_view text) {
        space();
        if (!body.substr(at).starts_with(text)) { return false; }
        at += text.size();
        return true;
    };
    if (!take("{") || !take("\"name\"") || !take(":") || !take("\"")) { return std::string_view::npos; }
    const std::size_t from = at - 1;
    while (at < body.size() && body[at] != '"') { at += body[at] == '\\' ? 2 : 1; }
    if (at >= body.size()) { return std::string_view::npos; }
    name = body.substr(from, ++at - from);
    return take(",") && take("\"args\"") && take(":") ? at : std::string_view::npos;
}

// The block openers of the XML notation (JC-01).
constexpr std::string_view kNotationOpeners[] = {"<tool_call>", "<function_calls>", "<invoke "};

std::size_t skip_space(std::string_view s, std::size_t at) {
    while (at < s.size() && (s[at] == ' ' || s[at] == '\t' || s[at] == '\n' || s[at] == '\r')) { ++at; }
    return at;
}

// Whether a text block's text so far may still be, or begins with, a notation opener after its leading whitespace.
bool notation_candidate(std::string_view text) {
    const std::string_view t = text.substr(skip_space(text, 0));
    for (const std::string_view opener : kNotationOpeners) {
        if (t.starts_with(opener) || opener.starts_with(t)) { return true; }
    }
    return false;
}

// One `<invoke>` of the notation: the tool's name and its parameters (name, value text, the string="..." attribute or
// empty).
struct NotationInvoke {
    std::string name;
    struct Parameter {
        std::string name, value, string_flag;
    };
    std::vector<Parameter> parameters;
};

// A quoted attribute `KEY="VALUE"` (or single-quoted) at `at` after whitespace; VALUE has no quote, `<` or `>`.
bool notation_attribute(std::string_view s, std::size_t& at, std::string_view key, std::string& value) {
    std::size_t i = skip_space(s, at);
    if (i == at || !s.substr(i).starts_with(key) || i + key.size() >= s.size() || s[i + key.size()] != '=') { return false; }
    i += key.size() + 1;
    if (i >= s.size() || (s[i] != '"' && s[i] != '\'')) { return false; }
    const char quote = s[i++];
    const std::size_t end = s.find(quote, i);
    if (end == std::string_view::npos) { return false; }
    value = std::string(s.substr(i, end - i));
    if (value.find_first_of("\"'<>") != std::string::npos) { return false; }
    at = end + 1;
    return true;
}

// The whole of `s` as notation calls: optional `<tool_call>` and `<function_calls>` wrappers (each closed if opened), one
// or more closed invokes, whitespace between; anything else (text, an unclosed tag, a tag left open) is not. A value
// ends at the `</parameter>` that whitespace and then `<parameter ` or `</invoke>` follow (one quoted inside it is the
// value's), as Qwen's parser and Basalt's read a raw value.
bool parse_notation(std::string_view s, std::vector<NotationInvoke>& calls) {
    std::size_t at = skip_space(s, 0);
    const auto take = [&](std::string_view tag) {
        if (!s.substr(at).starts_with(tag)) { return false; }
        at = skip_space(s, at + tag.size());
        return true;
    };
    const bool tool_call      = take("<tool_call>");
    const bool function_calls = take("<function_calls>");
    while (s.substr(at).starts_with("<invoke")) {
        NotationInvoke call;
        at += std::string_view("<invoke").size();
        if (!notation_attribute(s, at, "name", call.name) || call.name.empty()) { return false; }
        at = skip_space(s, at);
        if (at >= s.size() || s[at] != '>') { return false; }
        at = skip_space(s, at + 1);
        for (;;) {
            if (take("</invoke>")) { break; }
            if (!s.substr(at).starts_with("<parameter")) { return false; }
            NotationInvoke::Parameter p;
            at += std::string_view("<parameter").size();
            if (!notation_attribute(s, at, "name", p.name) || p.name.empty()) { return false; }
            std::size_t after = at;
            if (notation_attribute(s, after, "string", p.string_flag)) {
                if (p.string_flag != "true" && p.string_flag != "false") { return false; }
                at = after;
            }
            at = skip_space(s, at);
            if (at >= s.size() || s[at] != '>') { return false; }
            const std::size_t start = ++at;
            for (std::size_t from = start;;) {
                const std::size_t close = s.find("</parameter>", from);
                if (close == std::string_view::npos) { return false; }
                const std::size_t next = skip_space(s, close + std::string_view("</parameter>").size());
                const std::string_view rest = s.substr(next);
                if (rest.starts_with("<parameter ") || rest.starts_with("</invoke>")) {
                    p.value = std::string(s.substr(start, close - start));
                    at      = next;
                    break;
                }
                from = close + 1;
            }
            for (const NotationInvoke::Parameter& seen : call.parameters) {
                if (seen.name == p.name) { return false; } // a repeated parameter: not one call's arguments
            }
            call.parameters.push_back(std::move(p));
        }
        calls.push_back(std::move(call));
    }
    if (calls.empty()) { return false; }
    if (function_calls && !take("</function_calls>")) { return false; }
    if (tool_call && !take("</tool_call>")) { return false; }
    return at == s.size();
}

// A call's JSON read for its syntax alone: each value's text is kept as written, so a number keeps its digits whatever
// its range (a grammar admits any JSON number; a JSON library would round a 20-digit integer or refuse 1e400).
class CallJson {
public:
    explicit CallJson(std::string_view text) : s_(text) {}

    // The top-level object's "name" string token and "args" value text (the last of a repeated member); false when the
    // text is not one JSON object.
    bool members(std::string_view& name, std::string_view& args) {
        ws();
        if (!take('{')) { return false; }
        ws();
        if (!take('}')) {
            for (;;) {
                ws();
                const std::size_t key_at = i_;
                if (!string()) { return false; }
                const std::string_view key_token = s_.substr(key_at, i_ - key_at);
                ws();
                if (!take(':')) { return false; }
                ws();
                const std::size_t value_at = i_;
                if (!value(0)) { return false; }
                const std::string_view text = s_.substr(value_at, i_ - value_at);
                if (key_is(key_token, "name")) { name = text; }
                if (key_is(key_token, "args")) { args = text; }
                ws();
                if (take(',')) { continue; }
                if (take('}')) { break; }
                return false;
            }
        }
        ws();
        return i_ == s_.size();
    }

    // Whether the text is one JSON value (whitespace around it allowed).
    bool whole_value() {
        ws();
        if (!value(0)) { return false; }
        ws();
        return i_ == s_.size();
    }

private:
    // Whether a member's key string token decodes to `word`: an escaped spelling ("n\u0061me") is the same key, as any
    // JSON reader decodes it (RX-50: matching the raw token demoted such a call, or kept an earlier "name" than the
    // decoded last one). A token nlohmann rejects (a lone surrogate's escape) is no key of the envelope.
    static bool key_is(std::string_view token, std::string_view word) {
        if (token.find('\\') == std::string_view::npos) {
            return token.size() == word.size() + 2 && token.substr(1, word.size()) == word;
        }
        try {
            return nlohmann::json::parse(token).get<std::string>() == word;
        } catch (const nlohmann::json::exception&) { return false; }
    }

    static constexpr int kMaximumDepth = 256;

    bool take(char c) {
        if (i_ < s_.size() && s_[i_] == c) {
            ++i_;
            return true;
        }
        return false;
    }
    void ws() {
        while (i_ < s_.size() && (s_[i_] == ' ' || s_[i_] == '\t' || s_[i_] == '\n' || s_[i_] == '\r')) { ++i_; }
    }
    bool digits() {
        const std::size_t start = i_;
        while (i_ < s_.size() && s_[i_] >= '0' && s_[i_] <= '9') { ++i_; }
        return i_ > start;
    }
    bool string() {
        if (!take('"')) { return false; }
        for (; i_ < s_.size(); ++i_) {
            const auto c = static_cast<unsigned char>(s_[i_]);
            if (c == '"') {
                ++i_;
                return true;
            }
            if (c < 0x20) { return false; }
            if (c != '\\') { continue; }
            if (++i_ >= s_.size()) { return false; }
            if (s_[i_] == 'u') {
                for (int k = 0; k < 4; ++k) {
                    if (++i_ >= s_.size() || std::isxdigit(static_cast<unsigned char>(s_[i_])) == 0) { return false; }
                }
            } else if (std::string_view("\"\\/bfnrt").find(s_[i_]) == std::string_view::npos) {
                return false;
            }
        }
        return false;
    }
    bool value(int depth) {
        if (i_ >= s_.size() || depth > kMaximumDepth) { return false; }
        const char c = s_[i_];
        if (c == '{' || c == '[') {
            const char close = c == '{' ? '}' : ']';
            ++i_;
            ws();
            if (take(close)) { return true; }
            for (;;) {
                ws();
                if (c == '{') {
                    if (!string()) { return false; }
                    ws();
                    if (!take(':')) { return false; }
                    ws();
                }
                if (!value(depth + 1)) { return false; }
                ws();
                if (take(',')) { continue; }
                return take(close);
            }
        }
        if (c == '"') { return string(); }
        for (const std::string_view word : {"true", "false", "null"}) {
            if (s_.substr(i_, word.size()) == word) {
                i_ += word.size();
                return true;
            }
        }
        take('-');
        if (!take('0') && !digits()) { return false; }
        if (take('.') && !digits()) { return false; }
        if (take('e') || take('E')) {
            if (!take('+')) { take('-'); }
            if (!digits()) { return false; }
        }
        return true;
    }

    std::string_view s_;
    std::size_t i_ = 0;
};

// The JSON type of a value text CallJson accepted.
unsigned value_type(std::string_view text) {
    const std::size_t at = skip_space(text, 0);
    const char c         = at < text.size() ? text[at] : '\0';
    if (c == '{') { return ParameterTypes::kObject; }
    if (c == '[') { return ParameterTypes::kArray; }
    if (c == '"') { return ParameterTypes::kString; }
    if (c == 't' || c == 'f') { return ParameterTypes::kBoolean; }
    if (c == 'n') { return ParameterTypes::kNull; }
    return ParameterTypes::kNumber;
}

// A notation call's arguments as JSON text: a value marked string="true" is its text; one marked string="false" is
// the JSON it holds (its text when it holds none); otherwise the value is the JSON it holds when that is a type its
// property declares (tool_parameter_types.h; any type when it declares none, a string never: a string value is its text)
// and its text otherwise. A number is an integer property's value only when it is integral (integral_number); a fraction there is
// text, as for any type its property does not declare. JSON values keep their text as written (CallJson), so a number
// keeps its digits. No entity is decoded: the value is the model's text. False when a value is not valid UTF-8 text, or holds
// the escape of a lone surrogate, which a call block's arguments may not hold either (close_call).
bool notation_arguments(const NotationInvoke& call, const DeclaredTool& tool, std::string& out) {
    const ToolParameterTypes declared(tool.parameters);
    out = "{";
    try {
        for (const NotationInvoke::Parameter& p : call.parameters) {
            if (out.size() > 1) { out.push_back(','); }
            out += nlohmann::json(p.name).dump();
            out.push_back(':');
            const bool json = p.string_flag != "true" && CallJson(p.value).whole_value();
            const unsigned types    = p.string_flag.empty() ? declared.of(p.name).bits : ParameterTypes::kAny;
            const unsigned type     = json ? value_type(p.value) : 0U;
            const std::size_t first = skip_space(p.value, 0);
            std::size_t last        = p.value.size();
            while (last > first && std::string_view(" \t\n\r").find(p.value[last - 1]) != std::string_view::npos) {
                --last;
            }
            const std::string_view token(p.value.data() + first, last - first);
            const bool admitted = json && (type != ParameterTypes::kString || p.string_flag == "false") &&
                                  ((types & type) != 0 || (type == ParameterTypes::kNumber &&
                                                           (types & ParameterTypes::kInteger) != 0 && integral_number(token)));
            if (admitted) {
                out.append(token);
            } else {
                out += nlohmann::json(p.value).dump();
            }
        }
    } catch (const nlohmann::json::exception&) {
        return false; // not valid UTF-8
    }
    out.push_back('}');
    return text::json_object_text(out);
}

} // namespace

class OutputSession::Impl {
public:
    LoopHistory loop_history; // the committed thinking's words
    [[nodiscard]] bool guarded(const State& state) const noexcept {
        return !raw && s.thinking.loop != ReasoningLoopAction::Off && !state.loop.detected && !state.applied;
    }

    explicit Impl(Settings settings) : s(std::move(settings)) {
        if (s.tokenizer == nullptr) { throw std::invalid_argument("inkling2 output session: no tokenizer"); }
        if (s.thinking.budget && *s.thinking.budget == 0) {
            throw std::invalid_argument("thinking budget must be positive");
        }
        if (s.output.raw && s.thinking.loop != ReasoningLoopAction::Off) {
            throw std::invalid_argument("Inkling 2: the reasoning-loop guard needs split output; raw output does not follow thinking");
        }
        // Raw output is one content channel, with no thinking accounting: a reasoning stop could never match and a
        // thinking budget would not be enforced. Refused rather than ignored (RX-956, RX-968).
        if (s.output.raw) {
            if (s.thinking.budget) {
                throw std::invalid_argument("Inkling 2: a thinking budget needs split output; raw output does not count "
                                            "thinking");
            }
            for (const StopString& stop : s.policy.strings) {
                if (stop.channel == OutputChannel::Reasoning) {
                    throw std::invalid_argument("a reasoning stop string needs split output; raw output has one "
                                                "channel");
                }
            }
        }
        if (s.thinking_control == nullptr || s.thinking_control->empty() ||
            s.thinking_control->back() != s.markers.end_message) {
            throw std::invalid_argument("inkling2 output session: the thinking control must end with <|end_message|>");
        }
        raw            = s.output.raw;
        preserve       = s.output.raw || s.output.preserve_special_tokens;
        parse_calls    = !raw && s.tools != nullptr;
        notation       = parse_calls && !s.notation_tools.empty();
        // An opened answer: the turn starts inside its text block.
        if (s.answer_opened && !raw) {
            committed.phase          = Phase::Content;
            committed.opened_content = true;
        }
    }

    [[nodiscard]] bool stop_token(TokenId token) const {
        return std::find(s.policy.token_ids.begin(), s.policy.token_ids.end(), token) != s.policy.token_ids.end();
    }

    [[nodiscard]] bool content_opener(TokenId token) const {
        return std::find(s.markers.content.begin(), s.markers.content.end(), token) != s.markers.content.end() ||
               (token == s.markers.tool_call && !parse_calls);
    }

    // Decodes the open block's bytes into its channel.
    void feed_text(State& state, OutputChannel channel, std::string_view bytes, PublishedOutput& emitted,
                   std::uint32_t committed, StopMatch* best) const {
        state.utf8_pending.append(bytes);
        const std::string text = consume_generated_utf8(state.utf8_pending);
        state.channels.feed(channel, text, s.policy, emitted, committed, best);
    }

    // `flush`: publish what the channel held for a stop string's start. An answer block's close keeps it: the blocks
    // join without a separator, so a stop string spans the seam (it flushes at a reasoning or call block, a notation
    // block, and the turn's end).
    void close_text(State& state, OutputChannel channel, PublishedOutput& emitted, std::uint32_t committed,
                    StopMatch* best, bool flush = true) const {
        if (!state.utf8_pending.empty()) { // the close cuts a code point
            state.utf8_pending.clear();
            state.channels.feed(channel, kUtf8Replacement, s.policy, emitted, committed, best);
        }
        if (flush) { state.channels.flush(channel, emitted); }
    }

    // A call that is not one becomes the turn's text, unmatched (a call's bytes are the tool's data).
    void fall_back(State& state, std::string body, ToolCallParseFallbackReason reason, PublishedOutput& emitted) const {
        if (state.diagnostics.fallback_reason == ToolCallParseFallbackReason::None) {
            state.diagnostics.fallback_reason = reason;
        }
        static const StopPolicy kNoStops{};
        std::string text = consume_generated_utf8(body);
        if (!body.empty()) { text.append(kUtf8Replacement); }
        state.channels.flush(OutputChannel::Content, emitted);
        state.channels.feed(OutputChannel::Content, text, kNoStops, emitted, 0, nullptr);
    }

    // The response_template's tool_calls field: {"name": NAME, "args": {...}} becomes the call NAME(args), its arguments
    // the args object's text as the model wrote it (CallJson: every number as written).
    void close_call(State& state, PublishedOutput& emitted) const {
        std::string body = std::move(state.call_body);
        state.call_body.clear();
        std::string_view name_token, args;
        const bool utf8 = [&] {
            try {
                (void)text::unicode_internal::utf8_codepoints(body, "tool call");
                return true;
            } catch (const std::exception&) { return false; }
        }();
        // The arguments are published as written, so they must be one JSON object whose escapes are scalar values
        // (RX-51: a lone surrogate's escape, which CallJson's syntax allows, is a malformed call).
        if (!utf8 || !CallJson(body).members(name_token, args) || args.empty() || args.front() != '{' ||
            name_token.empty() || !text::json_object_text(args)) {
            fall_back(state, std::move(body), ToolCallParseFallbackReason::MalformedStructure, emitted);
            return;
        }
        std::string tool;
        if (name_token.front() == '"') {
            try {
                tool = nlohmann::json::parse(name_token).get<std::string>();
            } catch (const nlohmann::json::exception&) { tool.clear(); } // a lone surrogate's escape
        }
        if (tool.empty()) {
            fall_back(state, std::move(body), ToolCallParseFallbackReason::InvalidToolName, emitted);
            return;
        }
        if (!s.tools->open && !s.tools->declared.contains(tool)) {
            fall_back(state, std::move(body), ToolCallParseFallbackReason::UndeclaredTool, emitted);
            return;
        }
        if (!s.tools->declared.contains(tool) && !returnable_tool_name(tool, s.output.tool_name_max_length)) {
            fall_back(state, std::move(body), ToolCallParseFallbackReason::InvalidToolName, emitted);
            return;
        }
        const auto declared = std::find_if(s.tools->tools.begin(), s.tools->tools.end(),
                                           [&](const DeclaredTool& entry) { return entry.name == tool; });
        if (declared != s.tools->tools.end() && omits_required(args, declared->required)) {
            ++state.diagnostics.required_arguments_missing;
        }
        state.calls.push_back(GeneratedToolCall{.name = std::move(tool), .arguments_json = std::string(args)});
        ++state.diagnostics.structured_call_count;
    }

    // The turn's next call's step in `emitted`.
    static void publish_step(const State& state, PublishedOutput& emitted, std::string name, std::string arguments, bool complete) {
        emitted.append(ToolCallDelta{.index     = static_cast<std::uint32_t>(state.calls.size()),
                                     .name      = std::move(name),
                                     .arguments = std::move(arguments),
                                     .complete  = complete});
    }

    // A constrained call's next bytes. False: they belong to a head that is not whole yet, or to a call this turn may not
    // make (close_call says what it is).
    bool feed_call(State& state, std::string_view bytes, PublishedOutput& emitted) const {
        if (!s.constrained_calls) { return false; }
        std::string rest;
        if (state.call_name.empty()) {
            std::string_view token;
            const std::string head = state.call_body + std::string(bytes);
            const std::size_t at   = arguments_begin(head, token);
            if (at == std::string_view::npos) { return false; }
            std::string name;
            try {
                name = nlohmann::json::parse(token).get<std::string>();
            } catch (const nlohmann::json::exception&) { return false; }
            if (name.empty() || (!s.tools->declared.contains(name) &&
                                 (!s.tools->open || !returnable_tool_name(name, s.output.tool_name_max_length)))) {
                return false;
            }
            state.call_name = name;
            state.call_body.clear();
            publish_step(state, emitted, std::move(name), {}, false);
            rest  = head.substr(at);
            bytes = rest;
        }
        std::string piece = state.call_stream.feed(bytes);
        if (piece.empty()) { return true; }
        state.call_arguments.append(piece);
        publish_step(state, emitted, {}, std::move(piece), false);
        return true;
    }

    // The open call, gone: closed, cut or ended by a stop string.
    static void clear_call(State& state) {
        state.call_body.clear();
        state.call_name.clear();
        state.call_arguments.clear();
        state.call_stream = {};
    }

    void close_constrained_call(State& state, PublishedOutput& emitted) const {
        if (!state.call_stream.complete()) {
            state.call_cut_short = true;
            clear_call(state);
            return;
        }
        publish_step(state, emitted, {}, {}, true);
        const auto declared = std::find_if(s.tools->tools.begin(), s.tools->tools.end(),
                                           [&](const DeclaredTool& entry) { return entry.name == state.call_name; });
        if (declared != s.tools->tools.end() && omits_required(state.call_arguments, declared->required)) {
            ++state.diagnostics.required_arguments_missing;
        }
        state.calls.push_back(GeneratedToolCall{.name = std::move(state.call_name), .arguments_json = std::move(state.call_arguments)});
        ++state.diagnostics.structured_call_count;
        clear_call(state);
    }

    // A notation candidate's text (State::Notation::Open): its output goes to the hold, its text is kept, and a stop
    // string still matches it as it comes (the match's output is what was published before the hold, then the held
    // text to the stop). `close`: the block's close (an incomplete code point becomes U+FFFD, the stop hold flushes).
    void feed_held(State& state, std::string_view bytes, bool close, PublishedOutput& emitted, std::uint32_t committed,
                   StopMatch* best) const {
        StopMatch local;
        StopMatch* const match = best != nullptr ? &local : nullptr;
        if (close) {
            if (!state.utf8_pending.empty()) { state.notation_text.append(kUtf8Replacement); }
            close_text(state, OutputChannel::Content, state.notation_output, committed, match, false);
        } else {
            state.utf8_pending.append(bytes);
            const std::string text = consume_generated_utf8(state.utf8_pending);
            state.notation_text += text;
            state.channels.feed(OutputChannel::Content, text, s.policy, state.notation_output, committed, match);
        }
        if (match != nullptr && local.found &&
            precedes(local.committed_tokens, local.byte_cut, local.declaration_order, *best)) {
            PublishedOutput output = emitted;
            for (const OutputDelta& delta : local.output) { output.append(delta.channel, delta.text); }
            local.output = std::move(output);
            *best        = std::move(local);
        }
    }

    // A held block that is not calls publishes what it held, where it would have.
    void release_notation(State& state, PublishedOutput& emitted) const {
        for (const OutputDelta& delta : state.notation_output) { emitted.append(delta.channel, delta.text); }
        state.notation = State::Notation::None;
        state.notation_text.clear();
        state.notation_output.clear();
        state.notation_calls.clear();
    }

    // A closed held block followed by a call block or the turn's end: its calls are the turn's.
    void accept_notation(State& state, PublishedOutput& emitted) const {
        state.channels = std::move(state.before_notation);
        state.channels.flush(OutputChannel::Content, emitted);
        for (GeneratedToolCall& call : state.notation_calls) {
            const auto declared = std::find_if(s.notation_tools.begin(), s.notation_tools.end(),
                                               [&](const DeclaredTool& tool) { return tool.name == call.name; });
            if (declared != s.notation_tools.end() && omits_required(call.arguments_json, declared->required)) {
                ++state.diagnostics.required_arguments_missing;
            }
            // Beside calls that stream, these stream too, each whole: a stream numbers the turn's calls in order.
            if (s.constrained_calls) { publish_step(state, emitted, call.name, call.arguments_json, true); }
            state.calls.push_back(std::move(call));
            ++state.diagnostics.structured_call_count;
            ++state.diagnostics.notation_calls;
        }
        state.diagnostics.marker_seen = true;
        state.notation                = State::Notation::None;
        state.notation_text.clear();
        state.notation_output.clear();
        state.notation_calls.clear();
    }

    // A held block's close: whole notation calls of the turn's notation tools wait for what follows (Closed); anything
    // else is text.
    void close_notation(State& state, PublishedOutput& emitted) const {
        std::vector<NotationInvoke> invokes;
        std::vector<GeneratedToolCall> calls;
        bool ok = parse_notation(state.notation_text, invokes);
        for (std::size_t i = 0; ok && i < invokes.size(); ++i) {
            const auto declared = std::find_if(s.notation_tools.begin(), s.notation_tools.end(),
                                               [&](const DeclaredTool& tool) { return tool.name == invokes[i].name; });
            std::string arguments;
            ok = declared != s.notation_tools.end() && notation_arguments(invokes[i], *declared, arguments);
            if (ok) { calls.push_back(GeneratedToolCall{.name = invokes[i].name, .arguments_json = std::move(arguments)}); }
        }
        if (ok && !s.parallel_calls && state.calls.size() + calls.size() > 1) { ok = false; }
        if (!ok) {
            release_notation(state, emitted);
            return;
        }
        state.notation       = State::Notation::Closed;
        state.notation_calls = std::move(calls);
        state.notation_text.clear();
    }

    // One generated (or injected) token.
    void feed_token(State& state, TokenId token, PublishedOutput& emitted, std::uint32_t committed,
                    StopMatch* best) const {
        const text::DecodedTokenView decoded = s.tokenizer->decoded_token(token);
        if (raw) {
            // The blocks' phase without their parse: a thinking block between blocks opens reasoning, an answer or a
            // call block anything else, and the end of a message closes either.
            if (state.raw_phase == Phase::Between) {
                if (token == s.markers.thinking) {
                    state.raw_phase = Phase::Reasoning;
                } else if (content_opener(token) || token == s.markers.tool_call) {
                    state.raw_phase = Phase::Content;
                }
            } else if (token == s.markers.end_message) {
                state.raw_phase = Phase::Between;
            }
            feed_text(state, OutputChannel::Content, decoded.bytes, emitted, committed, best);
            return;
        }
        if (state.phase == Phase::Between && state.notation == State::Notation::Closed) {
            // What follows a closed notation block decides it: a call block (when the turn may make several calls)
            // keeps it calls; a thinking or text block makes it text. Headers between blocks decide nothing.
            if (token == s.markers.tool_call && parse_calls) {
                if (s.parallel_calls) {
                    accept_notation(state, emitted);
                } else {
                    release_notation(state, emitted);
                }
            } else if (token == s.markers.thinking || content_opener(token)) {
                release_notation(state, emitted);
            }
        }
        switch (state.phase) {
        case Phase::Between:
            if (token == s.markers.thinking) {
                state.channels.flush(OutputChannel::Content, emitted); // reasoning ends the adjacent answer text
                state.phase = Phase::Reasoning;
            } else if (content_opener(token)) {
                state.phase          = Phase::Content;
                state.opened_content = true;
                if (notation && token == s.markers.content[0]) { // a <|content_text|> block
                    state.before_notation = state.channels; // commit the boundary only for an actual call
                    state.notation = State::Notation::Open;
                    state.notation_text.clear();
                    state.notation_output.clear();
                }
            } else if (token == s.markers.tool_call) {
                state.channels.flush(OutputChannel::Content, emitted); // a call ends the adjacent answer text
                state.phase                   = Phase::Call;
                state.opened_call             = true;
                state.diagnostics.marker_seen = true;
            }
            return; // headers, stray text and other tokens between blocks publish nothing
        case Phase::Reasoning:
        case Phase::Content: {
            const OutputChannel channel =
                state.phase == Phase::Reasoning ? OutputChannel::Reasoning : OutputChannel::Content;
            const bool held = state.phase == Phase::Content && state.notation == State::Notation::Open;
            if (token == s.markers.end_message) {
                if (held) {
                    feed_held(state, {}, true, emitted, committed, best);
                    close_notation(state, emitted);
                } else {
                    close_text(state, channel, emitted, committed, best, channel != OutputChannel::Content);
                }
                state.phase = Phase::Between;
                return;
            }
            if (decoded.special && !preserve) { return; }
            if (held) {
                feed_held(state, decoded.bytes, false, emitted, committed, best);
                // Text that can no longer begin with an opener publishes what was held and goes on unheld.
                if (!notation_candidate(state.notation_text)) { release_notation(state, emitted); }
                return;
            }
            feed_text(state, channel, decoded.bytes, emitted, committed, best);
            if (s.json_answer && channel == OutputChannel::Content) { state.answer_loop.read(decoded.bytes); }
            return;
        }
        case Phase::Call:
            if (token == s.markers.end_message) {
                if (state.call_name.empty()) {
                    close_call(state, emitted);
                } else {
                    close_constrained_call(state, emitted);
                }
                state.phase = Phase::Between;
                return;
            }
            if (decoded.special && !preserve) { return; }
            if (!feed_call(state, decoded.bytes, emitted)) { state.call_body.append(decoded.bytes); }
            state.call_loop.read(decoded.bytes);
            return;
        }
    }

    // The turn ends with a block open (a limit, a cancellation, a stop token): its text publishes; an open call is
    // text, but on the constrained route, where it is neither a call nor text unless its arguments are whole: then it is
    // the call a client has received. `turn_ended`: a stop token ended the turn,
    // which keeps a closed notation block calls; a limit or a cancellation leaves it text (the turn did not end after it),
    // as a notation block it cut.
    // `cancelled`: half a call is not published at all, as nobody reads on.
    void terminalize(State& state, PublishedOutput& emitted, bool turn_ended = false, bool cancelled = false) const {
        if (state.notation == State::Notation::Open && state.phase == Phase::Content) {
            feed_held(state, {}, true, emitted, 0, nullptr);
            release_notation(state, emitted);
        } else if (state.notation == State::Notation::Closed) {
            if (turn_ended) {
                accept_notation(state, emitted);
            } else {
                release_notation(state, emitted);
            }
        }
        if (state.phase == Phase::Reasoning || raw) {
            close_text(state, raw ? OutputChannel::Content : OutputChannel::Reasoning, emitted, 0, nullptr);
        } else if (state.phase == Phase::Content) {
            close_text(state, OutputChannel::Content, emitted, 0, nullptr);
        } else if (state.phase == Phase::Call && !state.call_name.empty() && state.call_stream.complete()) {
            close_constrained_call(state, emitted); // cut behind its arguments: a client has all of it
        } else if (state.phase == Phase::Call) {
            std::string body = std::move(state.call_body);
            clear_call(state);
            if (!s.constrained_calls && !cancelled) { fall_back(state, std::move(body), ToolCallParseFallbackReason::MalformedStructure, emitted); }
        }
        state.channels.flush(OutputChannel::Reasoning, emitted);
        state.channels.flush(OutputChannel::Content, emitted);
        state.utf8_pending.clear();
        state.phase    = Phase::Between;
        state.terminal = true;
    }

    void begin_preview() {
        preview       = committed;
        preview_ready = false;
        preview_output.clear();
    }

    Settings s;
    bool raw         = false;
    bool preserve    = false;
    bool parse_calls = false;
    bool notation    = false; // Settings::notation_tools applies
    State committed;
    State preview;
    PublishedOutput preview_output;
    bool preview_ready                 = false;
    FinishReason preview_finish_reason = FinishReason::None;
    std::vector<GeneratedToolCall> tool_calls; // the terminal turn's calls
    TurnGrammar grammar{s.grammar};
};

OutputSession::OutputSession() noexcept = default;
OutputSession::OutputSession(Settings settings) : impl_(std::make_unique<Impl>(std::move(settings))) {}
OutputSession::~OutputSession()                                   = default;
OutputSession::OutputSession(OutputSession&&) noexcept            = default;
OutputSession& OutputSession::operator=(OutputSession&&) noexcept = default;

runtime::OutputDecision OutputSession::preview_model(std::span<const TokenId> tokens,
                                                     std::uint32_t total_budget_remaining, FinishReason limit_reason) {
    if (impl_ == nullptr) { throw std::logic_error("output session is empty"); }
    Impl& m = *impl_;
    if (m.committed.terminal) { throw std::logic_error("output session is already terminal"); }
    if (m.preview_ready) { throw std::logic_error("output session already has a preview"); }
    if (m.committed.control_pending) {
        throw std::logic_error("model output cannot advance while thinking control is pending");
    }
    if (tokens.empty()) { throw std::invalid_argument("cannot preview an empty generated-token round"); }
    if (tokens.size() > total_budget_remaining) {
        throw std::invalid_argument("generated-token round exceeds the remaining budget");
    }
    if (limit_reason != FinishReason::OutputLimit && limit_reason != FinishReason::ContextCapacity) {
        throw std::invalid_argument("generated-token budget has an invalid limit reason");
    }
    m.begin_preview();
    State& state = m.preview;
    const std::optional<std::uint32_t> budget = m.s.thinking.budget;

    const auto complete = [&](std::uint32_t count, FinishReason reason,
                              runtime::ContinuationAction continuation = runtime::ContinuationAction::Decode) {
        m.grammar.accept(tokens.first(count));
        if (state.call_cut_short) { throw std::logic_error("Inkling 2: the turn's grammar let a call end inside its arguments"); }
        m.preview_finish_reason = reason;
        m.preview_ready         = true;
        return runtime::OutputDecision{.accepted_tokens = count, .finish_reason = reason, .continuation = continuation};
    };

    for (std::size_t index = 0; index < tokens.size(); ++index) {
        const auto count    = static_cast<std::uint32_t>(index + 1);
        const TokenId token = tokens[index];
        const bool thinking = !m.raw && state.phase == Phase::Reasoning;
        if ((m.raw ? state.raw_phase : state.phase) == Phase::Reasoning) { ++state.canonical_reasoning_tokens; }
        if (thinking) {
            ++state.reasoning_tokens;
            ++state.model_thinking_tokens;
            if (budget && !state.applied && !state.spent && state.model_thinking_tokens > *budget) {
                throw std::logic_error("model output exceeded the licensed thinking budget");
            }
        }
        if (m.stop_token(token)) {
            if (m.s.policy.publish_stop_token) { m.feed_token(state, token, m.preview_output, count, nullptr); }
            m.terminalize(state, m.preview_output, true);
            return complete(count, FinishReason::StopToken);
        }
        StopMatch match;
        m.feed_token(state, token, m.preview_output, count, &match);
        if (thinking && state.phase == Phase::Reasoning && m.guarded(state)) { state.loop.read(m.s.tokenizer->decode_token_bytes(token)); }
        if (thinking && state.phase != Phase::Reasoning) { state.loop.close(state.model_thinking_tokens); }
        if (thinking && budget && state.phase != Phase::Reasoning && state.model_thinking_tokens >= *budget) {
            state.spent = true;
        }
        if (match.found) {
            state.matched_stop_order = match.declaration_order;
            state.utf8_pending.clear();
            state.channels.drop();
            Impl::clear_call(state);
            state.phase    = Phase::Between;
            state.terminal = true;
            m.preview_output = std::move(match.output);
            return complete(match.committed_tokens, FinishReason::StopString);
        }
        if (state.call_loop.detected() || state.answer_loop.detected()) {
            state.diagnostics.repeated_call_text   = state.call_loop.detected();
            state.diagnostics.repeated_answer_text = state.answer_loop.detected();
            m.terminalize(state, m.preview_output);
            return complete(count, FinishReason::OutputLimit);
        }
    }
    const auto count = static_cast<std::uint32_t>(tokens.size());
    if (tokens.size() == total_budget_remaining) {
        m.terminalize(state, m.preview_output);
        return complete(count, limit_reason);
    }
    if (!state.applied && !state.spent && state.phase == Phase::Reasoning) {
        const bool used  = budget && state.model_thinking_tokens == *budget;
        const bool loops = !used && m.guarded(state) && m.loop_history.loops(state.loop, state.model_thinking_tokens);
        // The control and one model token after it must fit the output budget; otherwise the turn ends at its limit.
        const std::uint64_t remaining = total_budget_remaining - count;
        if ((used || loops) &&
            (remaining < m.s.thinking_control->size() + 1U || (loops && m.s.thinking.loop == ReasoningLoopAction::Stop))) {
            m.terminalize(state, m.preview_output);
            return complete(count, loops ? FinishReason::OutputLimit : limit_reason);
        }
        if (used || loops) {
            state.control_pending = true;
            return complete(count, FinishReason::None, runtime::ContinuationAction::ApplyTargetControl);
        }
    }
    return complete(count, FinishReason::None);
}

std::uint32_t OutputSession::model_token_budget_remaining(std::uint32_t total_budget_remaining) const noexcept {
    if (impl_ == nullptr) { return total_budget_remaining; }
    const State& state = impl_->committed;
    if (state.control_pending) { return 0; }
    const std::optional<std::uint32_t> budget = impl_->s.thinking.budget;
    const bool guard                          = impl_->guarded(state);
    if ((!budget && !guard) || state.applied || state.spent || impl_->raw) { return total_budget_remaining; }
    // A round may open a thinking block (its opener is not a thinking token) and then fill what is left of the
    // budget: the budget is reached at a round's last token at the latest.
    // (wide: the opener's extra position on a budget of 2^32 - 1 must not wrap to a zero licence)
    // The loop guard looks at the thinking at a round's end, at the same token whatever the rounds verify.
    std::uint32_t left = budget ? *budget - std::min(*budget, state.model_thinking_tokens) : std::numeric_limits<std::uint32_t>::max();
    if (guard) { left = std::min(left, tokens_to_loop_check(state.loop.next_check, state.model_thinking_tokens)); }
    const std::uint64_t cap  = state.phase == Phase::Reasoning ? left : std::uint64_t{left} + 1U;
    return static_cast<std::uint32_t>(std::min<std::uint64_t>(total_budget_remaining, cap));
}

std::span<const TokenId> OutputSession::pending_control_tokens() const noexcept {
    if (impl_ == nullptr || !impl_->committed.control_pending) { return {}; }
    return *impl_->s.thinking_control;
}

runtime::OutputDecision OutputSession::preview_control(std::span<const TokenId> tokens,
                                                       std::uint32_t total_budget_remaining) {
    if (impl_ == nullptr) { throw std::logic_error("output session is empty"); }
    Impl& m = *impl_;
    if (m.committed.terminal) { throw std::logic_error("output session is already terminal"); }
    if (m.preview_ready) { throw std::logic_error("output session already has a preview"); }
    const std::span<const TokenId> expected = pending_control_tokens();
    if (expected.empty() || !std::equal(tokens.begin(), tokens.end(), expected.begin(), expected.end())) {
        throw std::invalid_argument("thinking control preview requires the exact pending span");
    }
    if (tokens.size() > total_budget_remaining) {
        throw std::invalid_argument("thinking control span exceeds the remaining output budget");
    }
    m.begin_preview();
    State& state = m.preview;
    for (std::size_t index = 0; index < tokens.size(); ++index) {
        if (state.phase == Phase::Reasoning) { ++state.reasoning_tokens; }
        if ((m.raw ? state.raw_phase : state.phase) == Phase::Reasoning) { ++state.canonical_reasoning_tokens; }
        m.feed_token(state, tokens[index], m.preview_output, static_cast<std::uint32_t>(index + 1), nullptr);
    }
    if (state.phase != Phase::Between) {
        throw std::logic_error("the thinking control did not close the thinking block");
    }
    m.grammar.accept(tokens);
    state.control_pending   = false;
    state.applied           = true;
    state.injected_tokens   = static_cast<std::uint32_t>(tokens.size());
    m.preview_finish_reason = FinishReason::None;
    m.preview_ready         = true;
    return runtime::OutputDecision{.accepted_tokens = static_cast<std::uint32_t>(tokens.size())};
}

void OutputSession::validate_generation_capacity(std::uint32_t effective_output_tokens) const {
    if (impl_ == nullptr) { throw std::logic_error("output session is empty"); }
    const std::optional<std::uint32_t> budget = impl_->s.thinking.budget;
    if (!budget || impl_->raw || effective_output_tokens <= *budget) { return; }
    // The budget is reached after its block's two-token header (<|message_model|><|content_thinking|>) and *budget
    // thinking tokens; the control and one model token follow (thinking_close_tokens).
    const std::uint64_t required =
        static_cast<std::uint64_t>(*budget) + thinking_close_tokens(impl_->s.thinking_control->size());
    if (effective_output_tokens < required) {
        throw std::invalid_argument(
            "effective output capacity after the thinking budget must fit the complete control suffix and one "
            "post-close model token");
    }
}

runtime::OutputDecision OutputSession::preview_terminal(FinishReason reason) {
    if (impl_ == nullptr) { throw std::logic_error("output session is empty"); }
    Impl& m = *impl_;
    if (m.committed.terminal) { throw std::logic_error("output session is already terminal"); }
    if (m.preview_ready) { throw std::logic_error("output session already has a preview"); }
    if (reason == FinishReason::None || reason == FinishReason::StopString || reason == FinishReason::StopToken) {
        throw std::invalid_argument("invalid between-round terminal decoder reason");
    }
    m.begin_preview();
    m.preview.control_pending = false;
    m.terminalize(m.preview, m.preview_output, false, reason == FinishReason::Cancelled);
    m.preview_finish_reason = reason;
    m.preview_ready         = true;
    return runtime::OutputDecision{.accepted_tokens = 0, .finish_reason = reason};
}

PublishedOutput OutputSession::commit_preview() {
    // A commit without a preview is the Engine's own protocol error: thrown, so the commit's caller fails this
    // request (EngineCore::commit_output) or the worker answers every request, rather than the process aborting.
    if (impl_ == nullptr || !impl_->preview_ready) {
        throw std::logic_error("Inkling 2 output session: commit_preview without a preview to commit");
    }
    Impl& m = *impl_;
    std::swap(m.committed, m.preview);
    m.loop_history.commit(m.committed.loop, m.guarded(m.committed) && !m.committed.terminal);
    m.preview_ready       = false;
    PublishedOutput output = std::move(m.preview_output);
    m.preview_output.clear();
    m.grammar.confirm();
    if (m.committed.terminal) { m.tool_calls = std::move(m.committed.calls); }
    return output;
}

void OutputSession::discard_preview() {
    if (impl_ == nullptr) { return; }
    impl_->grammar.discard();
    impl_->preview_ready = false;
    impl_->preview_output.clear();
}

runtime::ReasoningBan OutputSession::reasoning_ban() const noexcept {
    if (impl_ == nullptr || impl_->raw || impl_->committed.terminal) { return {}; }
    const State& state = impl_->committed;
    // A thinking budget holds for the whole turn: once its control closed the thinking (applied) or a block closed with
    // the budget used up (spent), the model may not open another thinking block, which would think uncapped to the
    // output limit. Every later column refuses the thinking opener. The ban never lifts: its close is the opener itself,
    // which no column can draw (a drafted opener in a verify column's overlay is a draft that column 0 already refused).
    // The loop guard's control closes it for the turn as well.
    if ((state.applied || state.spent) && state.phase != Phase::Reasoning) {
        return {.close = impl_->s.markers.thinking, .ends = {impl_->s.markers.thinking, -1}, .withheld = -1};
    }
    if (impl_->s.thinking.end_turn_in_thinking || state.phase != Phase::Reasoning) { return {}; }
    return {.close    = impl_->s.markers.end_message,
            .ends     = {impl_->s.markers.end_of_turn, -1},
            .withheld = impl_->parse_calls ? impl_->s.markers.tool_call : TokenId{-1}};
}

bool OutputSession::constrained() const noexcept { return impl_ != nullptr && impl_->grammar; }

void OutputSession::observe_constraint(bool timings, double prepare_seconds) noexcept {
    if (impl_ != nullptr) { impl_->grammar.observe(timings, prepare_seconds); }
}

void OutputSession::constraint_uploaded(std::size_t bytes) noexcept {
    if (impl_ != nullptr) { impl_->grammar.uploaded(bytes); }
}

std::optional<ConstraintObservation> OutputSession::constraint_observation() const {
    if (!constrained()) { return std::nullopt; }
    ConstraintObservation result = impl_->grammar.observation();
    const State& state           = impl_->committed;
    result.branch                = state.opened_call || !impl_->tool_calls.empty() ? ConstraintOutputBranch::Tools
                                   : state.opened_content                          ? ConstraintOutputBranch::Content
                                                                                   : ConstraintOutputBranch::Undecided;
    return result;
}

runtime::MaskFill OutputSession::grammar_masks(std::span<const TokenId> drafts, std::span<std::uint32_t> words,
                                               std::span<const std::uint32_t*> held, std::span<const std::uint8_t> parents) {
    if (!constrained()) { throw std::logic_error("mask requested for unconstrained output"); }
    return impl_->grammar.masks(drafts, words, held, parents);
}

bool OutputSession::constraint_pending() const noexcept { return impl_ != nullptr && impl_->grammar.pending(); }
bool OutputSession::constraint_slow() const noexcept { return impl_ != nullptr && impl_->grammar.slow(); }

std::exception_ptr OutputSession::constraint_failure() const noexcept {
    return impl_ != nullptr ? impl_->grammar.failure() : std::exception_ptr{};
}

std::vector<GeneratedToolCall> OutputSession::take_tool_calls() noexcept {
    return impl_ != nullptr ? std::move(impl_->tool_calls) : std::vector<GeneratedToolCall>{};
}

bool OutputSession::has_tool_calls() const noexcept { return impl_ != nullptr && !impl_->tool_calls.empty(); }

ToolCallParseDiagnostics OutputSession::tool_call_parse_diagnostics() const noexcept {
    return impl_ != nullptr ? impl_->committed.diagnostics : ToolCallParseDiagnostics{};
}

std::uint32_t OutputSession::reasoning_tokens() const noexcept {
    return impl_ != nullptr ? impl_->committed.reasoning_tokens : 0;
}

std::uint32_t OutputSession::canonical_reasoning_tokens() const noexcept {
    return impl_ != nullptr ? impl_->committed.canonical_reasoning_tokens : 0;
}

ThinkingBudgetStats OutputSession::thinking_stats() const noexcept {
    if (impl_ == nullptr) { return {}; }
    return ThinkingBudgetStats{.configured_budget     = impl_->s.thinking.budget,
                               .model_thinking_tokens = impl_->committed.model_thinking_tokens,
                               .injected_tokens       = impl_->committed.injected_tokens,
                               .applied               = impl_->committed.applied,
                               .loop_detected         = impl_->committed.loop.detected,
                               .loop_thinking_tokens  = impl_->committed.loop.tokens,
                               .loop_coverage         = impl_->committed.loop.coverage,
                               .loop_run_on_chars     = impl_->committed.loop.run_on_chars};
}

std::optional<std::string> OutputSession::matched_stop_string() const {
    if (impl_ == nullptr || !impl_->committed.matched_stop_order) { return std::nullopt; }
    const std::size_t index = *impl_->committed.matched_stop_order;
    if (index >= impl_->s.policy.strings.size()) {
        throw std::logic_error("matched stop declaration is outside the stop policy");
    }
    return impl_->s.policy.strings[index].text;
}

} // namespace infernix::models::inkling2
