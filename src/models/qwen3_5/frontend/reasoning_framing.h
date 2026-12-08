#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace infernix::models::qwen3_5::frontend {

// The reasoning's open and close tokens' spellings.
inline constexpr std::string_view kReasoningOpenMarker  = "<think>";
inline constexpr std::string_view kReasoningCloseMarker = "</think>";

// The longest separator a template's close may put after the close token.
inline constexpr std::size_t kMaxReasoningSeparator = 8;

// How the chat template frames a turn's reasoning, probed from the template itself when it compiles
// (CompiledChatTemplate::reasoning_format): the open after the assistant header, and the close between the reasoning
// and the answer. The model was trained on its own template's framing, and a prompt that re-renders a turn spells it
// that way, so the output reads and constrains the close by the same bytes and its controls write it.
// Qwen3.5's, Qwen3.6's and Qwen3.8's templates (the default) open with `<think>\n` and close with `\n</think>\n\n`:
// a line break before the close token and a separator after it. Qwen4's template trims the reasoning and the answer
// and joins them with the bare tokens (`<think>`, `</think>`): no line break and no separator.
//
// A format is the open token with at most a line break after it, and the close token with at most a line break
// before it and at most kMaxReasoningSeparator bytes of white space after it (read() takes nothing else).
struct ReasoningFormat {
    std::string open  = "<think>\n";
    std::string close = "\n</think>\n\n";

    // The format these bytes spell, or none when they are not one.
    [[nodiscard]] static std::optional<ReasoningFormat> read(std::string_view open, std::string_view close) {
        const auto white = [](std::string_view bytes) {
            return std::all_of(bytes.begin(), bytes.end(),
                               [](char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; });
        };
        if (open != kReasoningOpenMarker && open != std::string(kReasoningOpenMarker) + "\n") return std::nullopt;
        const std::size_t at = close.find(kReasoningCloseMarker);
        if (at == std::string_view::npos || at > 1 || (at == 1 && close[0] != '\n')) return std::nullopt;
        const std::string_view after = close.substr(at + kReasoningCloseMarker.size());
        if (after.size() > kMaxReasoningSeparator || !white(after)) return std::nullopt;
        return ReasoningFormat{.open = std::string(open), .close = std::string(close)};
    }

    // The close's bytes after the close token: the separator the answer starts after.
    [[nodiscard]] std::string_view separator() const noexcept {
        const std::string_view all(close);
        const std::size_t at = all.find(kReasoningCloseMarker);
        return at == std::string_view::npos ? std::string_view() : all.substr(at + kReasoningCloseMarker.size());
    }
    // Whether the close begins with the line break the reasoning ends on.
    [[nodiscard]] bool line_break() const noexcept { return close.starts_with('\n'); }

    bool operator==(const ReasoningFormat&) const = default;
};

// The one reader of a turn's reasoning framing, shared by the output session (its channels, its thinking count and
// controls, the token after which a re-rendered prompt leaves the output) and the tool grammar's companion
// (ToolCallRules, which reads accepted and lookahead tokens and rolls back to a committed copy). A value type that
// holds its template's separator.
//
// A turn whose prompt opened the reasoning is in it until the model's close token: the token's identity ends it,
// never its spelling in ordinary tokens, followed by a line break or not. The separator's bytes follow the close
// (the grammar requires them; the model writes them); the first byte they do not hold, or the end of the separator,
// begins the answer, at once after the close when the template has no separator. The canonical framing is the chat
// template's own serialization of a close: reasoning whose last token with bytes ended on a line break exactly when
// the template's close begins with one, the close token, and the separator ending at a token boundary. A prompt
// that re-renders the turn leaves the generated tokens after that token.
//
// The bytes it reads are each token's decoded bytes, special tokens spelled (an unpublished special token is still
// bytes that end the reasoning's line break and do not continue the separator). A reasoning token's bytes decide only
// `canonical`: a reader that does not read it may pass them empty and look bytes up only after the close.
class ReasoningCursor {
public:
    enum class Phase : std::uint8_t {
        Reasoning, // before the close token
        Separator, // the separator's bytes after it
        Answer,    // the answer (the whole turn when its prompt opened no reasoning)
    };

    // What one token was to the framing.
    struct Step {
        bool reasoning        = false; // the token is the reasoning's (the close token included)
        bool closed           = false; // the token is the close that ended the reasoning
        std::size_t separator = 0;     // the token's leading bytes that are the separator's
        bool canonical        = false; // the canonical framing ends with this token
    };

    ReasoningCursor() noexcept = default;
    // `separator` (at most kMaxReasoningSeparator bytes) and `line_break`: the template's close
    // (ReasoningFormat::separator and ::line_break).
    ReasoningCursor(bool reasoning, std::string_view separator, bool line_break)
        : phase_(reasoning ? Phase::Reasoning : Phase::Answer), close_line_break_(line_break) {
        if (separator.size() > kMaxReasoningSeparator) {
            throw std::invalid_argument("the reasoning close's separator is longer than a ReasoningFormat's");
        }
        separator_size_ = static_cast<std::uint8_t>(separator.size());
        std::copy_n(separator.begin(), separator.size(), separator_.begin());
    }
    ReasoningCursor(bool reasoning, const ReasoningFormat& format)
        : ReasoningCursor(reasoning, format.separator(), format.line_break()) {}

    // One token: `close`, whether it is the model's close token; `bytes`, its decoded bytes.
    Step step(bool close, std::string_view bytes) noexcept {
        Step step;
        switch (phase_) {
        case Phase::Reasoning:
            step.reasoning = true;
            if (close) {
                step.closed = true;
                matched_    = 0;
                canonical_  = line_break_ == close_line_break_;
                if (separator_size_ == 0) {
                    // No separator: the answer begins with the next token, and the close ends the framing.
                    phase_         = Phase::Answer;
                    step.canonical = canonical_;
                } else {
                    phase_ = Phase::Separator;
                }
            } else if (!bytes.empty()) {
                line_break_ = bytes.back() == '\n';
            }
            return step;
        case Phase::Separator:
            for (const char byte : bytes) {
                // A byte after the whole separator, or one it does not hold: the answer began in this token, and
                // the framing is not canonical.
                if (matched_ == separator_size_ || byte != separator_[matched_]) {
                    phase_ = Phase::Answer;
                    return step;
                }
                ++matched_;
                ++step.separator;
            }
            if (matched_ == separator_size_) {
                phase_         = Phase::Answer;
                step.canonical = canonical_;
            }
            return step;
        case Phase::Answer: return step;
        }
        return step;
    }

    [[nodiscard]] Phase phase() const noexcept { return phase_; }
    [[nodiscard]] bool reasoning() const noexcept { return phase_ == Phase::Reasoning; }
    [[nodiscard]] bool answering() const noexcept { return phase_ == Phase::Answer; }
    // The separator's bytes read (in the Separator phase).
    [[nodiscard]] std::size_t matched() const noexcept { return matched_; }

private:
    Phase phase_ = Phase::Answer;
    std::array<char, kMaxReasoningSeparator> separator_{'\n', '\n'}; // the template's separator after the close
    std::uint8_t separator_size_ = 2;
    bool close_line_break_       = true;  // the template's close begins with a line break
    std::size_t matched_         = 0;     // the separator's bytes read
    bool line_break_             = false; // the reasoning's last token with bytes ended on a line break
    bool canonical_              = false; // the reasoning ended as the template's close expects
};

} // namespace infernix::models::qwen3_5::frontend
