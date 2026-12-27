#include "models/mistral5/frontend/reply_parser.h"

#include "models/output_text.h"
#include "text/json_input.h"

#include <stdexcept>
#include <utility>

namespace infernix::models::mistral5 {
namespace {

// Python's str.isspace: bidirectional class WS, B or S, or general category Zs.
bool python_space(char32_t c) noexcept {
    return (c >= 0x09 && c <= 0x0D) || (c >= 0x1C && c <= 0x20) || c == 0x85 || c == 0xA0 || c == 0x1680 ||
           (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}

// The code point at `at` of UTF-8 text and its length; length 0 for a malformed sequence.
std::pair<char32_t, std::size_t> decode(std::string_view s, std::size_t at) noexcept {
    const auto b = static_cast<unsigned char>(s[at]);
    if (b < 0x80) { return {b, 1}; }
    std::size_t n  = 0;
    char32_t c     = 0;
    char32_t least = 0;
    if ((b & 0xE0) == 0xC0) {
        n = 2, c = b & 0x1F, least = 0x80;
    } else if ((b & 0xF0) == 0xE0) {
        n = 3, c = b & 0x0F, least = 0x800;
    } else if ((b & 0xF8) == 0xF0) {
        n = 4, c = b & 0x07, least = 0x10000;
    } else {
        return {0, 0};
    }
    if (at + n > s.size()) { return {0, 0}; }
    for (std::size_t k = 1; k < n; ++k) {
        const auto t = static_cast<unsigned char>(s[at + k]);
        if ((t & 0xC0) != 0x80) { return {0, 0}; }
        c = (c << 6) | (t & 0x3F);
    }
    if (c < least || c > 0x10FFFF || (c >= 0xD800 && c <= 0xDFFF)) { return {0, 0}; }
    return {c, n};
}

bool valid_utf8(std::string_view s) noexcept {
    for (std::size_t at = 0; at < s.size();) {
        const auto [c, n] = decode(s, at);
        if (n == 0) { return false; }
        at += n;
    }
    return true;
}

// Where the trailing whitespace of valid UTF-8 text starts.
std::size_t trailing_space(std::string_view s) noexcept {
    std::size_t end = 0;
    for (std::size_t at = 0; at < s.size();) {
        const auto [c, n] = decode(s, at);
        at += n == 0 ? 1 : n;
        if (n == 0 || !python_space(c)) { end = at; }
    }
    return end;
}

} // namespace

std::string_view python_strip(std::string_view text) noexcept {
    std::size_t first = 0;
    while (first < text.size()) {
        const auto [c, n] = decode(text, first);
        if (n == 0 || !python_space(c)) { break; }
        first += n;
    }
    text.remove_prefix(first);
    return text.substr(0, trailing_space(text));
}

std::size_t first_bracketed_value(std::string_view text) noexcept {
    if (text.empty() || (text.front() != '{' && text.front() != '[')) { return 0; }
    std::size_t depth = 0;
    bool string       = false;
    for (std::size_t i = 0; i < text.size(); ++i) {
        const char c = text[i];
        if (string) {
            if (c == '\\') {
                ++i;
            } else if (c == '"') {
                string = false;
            }
        } else if (c == '"') {
            string = true;
        } else if (c == '{' || c == '[') {
            ++depth;
        } else if (c == '}' || c == ']') {
            if (--depth == 0) { return i + 1; }
        }
    }
    return 0;
}

void ReplyText::append(OutputChannel channel, std::string_view text) {
    if (text.empty()) { return; }
    if (!deltas.empty() && deltas.back().channel == channel) {
        deltas.back().text.append(text);
    } else {
        deltas.push_back(OutputDelta{.channel = channel, .text = std::string(text)});
    }
}

ReplyParser::ReplyParser(std::shared_ptr<const ReplyRules> rules) : rules_(std::move(rules)) {
    if (rules_ == nullptr) { throw std::invalid_argument("Mistral 5 reply parser: no rules"); }
    if (rules_->reasoning_opened) { phase_ = Phase::Reasoning; }
}

// Text of the open channel: complete code points publish, each channel's trailing whitespace held.
void ReplyParser::text(OutputChannel channel, std::string_view bytes, ReplyText& out) {
    utf8_.append(bytes);
    std::string& hold = channel == OutputChannel::Reasoning ? reasoning_hold_ : content_hold_;
    std::string piece = std::move(hold);
    piece.append(consume_generated_utf8(utf8_));
    const std::size_t cut = trailing_space(piece);
    out.append(channel, std::string_view(piece).substr(0, cut));
    hold = piece.substr(cut);
}

// A channel switch: an incomplete code point becomes U+FFFD in the channel it was written in.
void ReplyParser::close_text(ReplyText& out) {
    if (utf8_.empty()) { return; }
    utf8_.clear();
    const OutputChannel channel = phase_ == Phase::Reasoning ? OutputChannel::Reasoning : OutputChannel::Content;
    text(channel, kUtf8Replacement, out);
}

void ReplyParser::end_reasoning(ReplyText& out) {
    close_text(out);
    reasoning_hold_.clear();
}

void ReplyParser::open_call(std::string_view spelling, ReplyText& out) {
    close_text(out);
    diagnostics_.marker_seen = true;
    if (!rules_->calls) { // no callable tools: the call and the rest of the turn are text
        phase_ = Phase::Text;
        text(OutputChannel::Content, spelling, out);
        return;
    }
    call_        = Call{};
    call_.before = std::exchange(content_hold_, std::string());
    call_.text   = std::string(spelling);
    phase_       = Phase::Name;
}

// The open call's step in `out`; its first one carries the name.
ToolCallDelta& ReplyParser::call_step(ReplyText& out) const {
    const auto index = static_cast<std::uint32_t>(calls_.size());
    if (out.calls.empty() || out.calls.back().index != index) { out.calls.push_back(ToolCallDelta{.index = index}); }
    return out.calls.back();
}

void ReplyParser::step_constrained_call(ReplyToken kind, std::string_view bytes, ReplyText& out) {
    if (phase_ == Phase::Name) {
        call_.text.append(bytes);
        if (kind != ReplyToken::Args) {
            call_.name.append(bytes);
            return;
        }
        if (!rules_->names.contains(call_.name) && (!rules_->any_name || !returnable_tool_name(call_.name, rules_->name_max_length))) {
            call_.whole = call_.separator = true;
            phase_      = Phase::Args;
            return;
        }
        call_.before.clear(); // white space before a published call is dropped
        call_step(out).name = call_.name;
        phase_              = Phase::Args;
        return;
    }
    const std::string piece = call_.stream.feed(bytes);
    if (piece.empty()) { return; }
    call_.arguments.append(piece);
    call_step(out).arguments.append(piece);
}

void ReplyParser::close_constrained_call(ReplyText& out) {
    if (phase_ != Phase::Args || !call_.stream.complete()) {
        cut_short_ = true;
        call_      = Call{};
        return;
    }
    call_step(out).complete = true;
    Call call               = std::exchange(call_, Call{});
    publish_call(std::move(call.name), std::move(call.arguments));
}

void ReplyParser::fall_back(Call call, ToolCallParseFallbackReason reason, ReplyText& out) {
    if (diagnostics_.fallback_reason == ToolCallParseFallbackReason::None) { diagnostics_.fallback_reason = reason; }
    content_hold_ = std::move(call.before) + content_hold_;
    const Phase phase = phase_;
    phase_            = Phase::Content;
    text(OutputChannel::Content, call.text, out);
    close_text(out); // a call's bytes are whole: an incomplete code point at its end is U+FFFD
    phase_ = phase;
}

void ReplyParser::close_call(ReplyText& out) {
    Call call = std::exchange(call_, Call{});
    if (call.marker) { return fall_back(std::move(call), ToolCallParseFallbackReason::MalformedStructure, out); }
    if (!valid_utf8(call.name)) { return fall_back(std::move(call), ToolCallParseFallbackReason::InvalidToolName, out); }
    const std::string name(python_strip(call.name));
    if (name.empty()) { return fall_back(std::move(call), ToolCallParseFallbackReason::InvalidToolName, out); }
    if (!rules_->any_name && !rules_->names.contains(name)) {
        return fall_back(std::move(call), ToolCallParseFallbackReason::UndeclaredTool, out);
    }
    if (!rules_->names.contains(name) && !returnable_tool_name(name, rules_->name_max_length)) {
        return fall_back(std::move(call), ToolCallParseFallbackReason::InvalidToolName, out);
    }
    bool recovered = call.brace;
    std::string arguments;
    if (!call.separator) {
        if (!rules_->tolerant) { return fall_back(std::move(call), ToolCallParseFallbackReason::MalformedStructure, out); }
        arguments = "{}";
        recovered = true;
    } else {
        if (!valid_utf8(call.arguments)) {
            return fall_back(std::move(call), ToolCallParseFallbackReason::MalformedStructure, out);
        }
        const std::string_view stripped = python_strip(call.arguments);
        if (stripped.empty()) {
            arguments = "{}";
        } else if (text::json_object_text(stripped)) {
            arguments = std::string(stripped);
        } else {
            const std::size_t end = first_bracketed_value(stripped);
            const bool object     = end != 0 && stripped.front() == '{' && text::json_object_text(stripped.substr(0, end));
            if (!object) { return fall_back(std::move(call), ToolCallParseFallbackReason::MalformedStructure, out); }
            if (!rules_->tolerant) {
                return fall_back(std::move(call), ToolCallParseFallbackReason::TrailingContent, out);
            }
            arguments = std::string(stripped.substr(0, end));
            recovered = true;
            if (diagnostics_.fallback_reason == ToolCallParseFallbackReason::None) {
                diagnostics_.fallback_reason = ToolCallParseFallbackReason::TruncatedTail;
            }
        }
    }
    if (recovered) { diagnostics_.tolerant_recovered = true; }
    publish_call(name, std::move(arguments));
}

void ReplyParser::publish_call(std::string name, std::string arguments) {
    if (const auto needs = rules_->required.find(name); needs != rules_->required.end() && omits_required(arguments, needs->second)) {
        ++diagnostics_.required_arguments_missing; // published as it is
    }
    calls_.push_back(GeneratedToolCall{.name = std::move(name), .arguments_json = std::move(arguments)});
    ++diagnostics_.structured_call_count;
}

void ReplyParser::step(ReplyToken kind, std::string_view bytes, ReplyText& out) {
    if (kind == ReplyToken::Special) { return; } // dropped in every phase
    switch (phase_) {
    case Phase::Content:
    case Phase::Reasoning: {
        const bool reasoning = phase_ == Phase::Reasoning;
        switch (kind) {
        case ReplyToken::Think:
            if (!reasoning) {
                close_text(out);
                phase_ = Phase::Reasoning;
            }
            return; // absorbed inside reasoning
        case ReplyToken::ThinkEnd:
            if (reasoning) {
                end_reasoning(out);
                phase_ = Phase::Content;
            }
            return; // absorbed in content
        case ReplyToken::ToolCalls:
            if (reasoning) { end_reasoning(out); }
            open_call(bytes, out);
            return;
        default: // text, and [ARGS] (no meaning here: its spelling)
            text(reasoning ? OutputChannel::Reasoning : OutputChannel::Content, bytes, out);
            return;
        }
    }
    case Phase::Text:
        text(OutputChannel::Content, bytes, out);
        return;
    case Phase::Name:
    case Phase::Args:
        if (kind == ReplyToken::ToolCalls) {
            if (streams()) {
                close_constrained_call(out);
            } else {
                close_call(out);
            }
            open_call(bytes, out);
            return;
        }
        if (streams()) {
            step_constrained_call(kind, bytes, out);
            return;
        }
        call_.text.append(bytes);
        if (kind == ReplyToken::Args && phase_ == Phase::Name) {
            call_.separator = true;
            phase_          = Phase::Args;
            return;
        }
        if (kind != ReplyToken::Text) {
            call_.marker = true; // [THINK], [/THINK], a second [ARGS]: never call data
            return;
        }
        if (phase_ == Phase::Args) {
            call_.arguments.append(bytes);
            return;
        }
        if (const std::size_t brace = bytes.find('{'); brace != std::string_view::npos) {
            if (!rules_->tolerant) {
                call_.marker = true; // the reference's `name{json}`: a recovery the strict route does not take
                call_.name.append(bytes);
                return;
            }
            call_.name.append(bytes.substr(0, brace));
            call_.arguments.append(bytes.substr(brace));
            call_.separator = true;
            call_.brace     = true;
            phase_          = Phase::Args;
            return;
        }
        call_.name.append(bytes);
        return;
    }
}

void ReplyParser::finish(ReplyText& out, bool turn_ended, bool cancelled) {
    switch (phase_) {
    case Phase::Reasoning:
        end_reasoning(out);
        break;
    case Phase::Name:
    case Phase::Args:
        if (streams()) {
            if (turn_ended || call_.stream.complete()) { close_constrained_call(out); }
            call_ = Call{}; // a cut call is neither a call nor text
        } else if (turn_ended) {
            close_call(out);
        } else if (cancelled) {
            call_ = Call{};
        } else {
            fall_back(std::exchange(call_, Call{}), ToolCallParseFallbackReason::MalformedStructure, out);
        }
        break;
    case Phase::Content:
    case Phase::Text:
        close_text(out);
        break;
    }
    phase_ = Phase::Content;
    out.append(OutputChannel::Content, content_hold_);
    content_hold_.clear();
}

} // namespace infernix::models::mistral5
