#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace infernix::models::qwen3_5::frontend {

// Qwen's reasoning close: the model's `</think>` token, then the fixed separator before the answer.
// The canonical serialization adds the line break the model writes before the close.
inline constexpr std::string_view kReasoningCloseMarker                 = "</think>";
inline constexpr std::string_view kReasoningCloseSeparator              = "\n\n";
inline constexpr std::string_view kCanonicalReasoningCloseSerialization = "\n</think>\n\n";
static_assert(kCanonicalReasoningCloseSerialization.substr(1, kReasoningCloseMarker.size()) ==
                  kReasoningCloseMarker &&
              kCanonicalReasoningCloseSerialization.ends_with(kReasoningCloseSeparator));

// The one reader of a turn's reasoning framing, shared by the output session (its channels, its thinking count and
// controls, the token after which a re-rendered prompt leaves the output) and the tool grammar's companion
// (ToolCallRules, which reads accepted and lookahead tokens and rolls back to a committed copy). A value type.
//
// A turn whose prompt opened the reasoning is in it until the model's close token: the token's identity ends it,
// never its spelling in ordinary tokens, followed by a line break or not. The separator's bytes follow the close
// (the grammar requires them; the model writes them); the first byte they do not hold, or the end of the separator,
// begins the answer. The canonical framing is the chat template's own serialization of a close: reasoning whose
// last token with bytes ended on a line break, the close token, and the separator ending at a token boundary. A
// prompt that re-renders the turn leaves the generated tokens after that token.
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
    explicit ReasoningCursor(bool reasoning) noexcept : phase_(reasoning ? Phase::Reasoning : Phase::Answer) {}

    // One token: `close`, whether it is the model's close token; `bytes`, its decoded bytes.
    Step step(bool close, std::string_view bytes) noexcept {
        Step step;
        switch (phase_) {
        case Phase::Reasoning:
            step.reasoning = true;
            if (close) {
                step.closed = true;
                phase_      = Phase::Separator;
                matched_    = 0;
                canonical_  = line_break_;
            } else if (!bytes.empty()) {
                line_break_ = bytes.back() == '\n';
            }
            return step;
        case Phase::Separator:
            for (const char byte : bytes) {
                // A byte after the whole separator, or one it does not hold: the answer began in this token, and
                // the framing is not canonical.
                if (matched_ == kReasoningCloseSeparator.size() || byte != kReasoningCloseSeparator[matched_]) {
                    phase_ = Phase::Answer;
                    return step;
                }
                ++matched_;
                ++step.separator;
            }
            if (matched_ == kReasoningCloseSeparator.size()) {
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
    Phase phase_         = Phase::Answer;
    std::size_t matched_ = 0;     // the separator's bytes read
    bool line_break_     = false; // the reasoning's last token with bytes ended on a line break
    bool canonical_      = false; // the close followed a line break
};

} // namespace infernix::models::qwen3_5::frontend
