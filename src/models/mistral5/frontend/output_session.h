#pragma once

// Mistral 5's output session: one turn's generated tokens published as the Engine commits them (design §15). The reply
// parser (reply_parser.h) decides the channels and the calls; the session adds the Engine's round transactions (a
// round's preview steps a copy of the committed state, its commit keeps it, its discard drops it), stop strings over
// the published text, the thinking budget with its control (the configured message, then [/THINK]), the reasoning
// bans, the reasoning-loop guard (models/reasoning_loop.h), raw output, and the turn's grammar (constraints read
// the same tokens in the same transactions).
//
// The model writes its own [THINK] (one token the budget does not count); a prompt that left [THINK] open starts the
// turn in reasoning (ReplyRules::reasoning_opened). While reasoning is open, the end-of-turn token takes no probability
// (unless ThinkingControlOptions::end_turn_in_thinking) and [/THINK] is the close; [TOOL_CALLS] keeps its probability
// (the reference's parser ends reasoning at it). Once a budget is used up, [THINK] takes none for the rest of the turn.

#include "infernix/types.h"
#include "models/mistral5/frontend/reply_parser.h"
#include "runtime/contract/request.h"

#include <cstdint>
#include <exception>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace infernix::text {
class Tokenizer;
class GrammarSession;
} // namespace infernix::text

namespace infernix::models::mistral5 {

// The control tokens a turn's reply uses (ChatTokens of chat_encoding.h holds the same ids).
struct OutputMarkers {
    TokenId think      = -1; // [THINK]
    TokenId think_end  = -1; // [/THINK]
    TokenId tool_calls = -1; // [TOOL_CALLS]
    TokenId args       = -1; // [ARGS]
    TokenId eos        = -1; // </s>: the default end of turn
};

class PublishedOutput {
public:
    using iterator       = std::vector<OutputDelta>::iterator;
    using const_iterator = std::vector<OutputDelta>::const_iterator;
    [[nodiscard]] bool empty() const noexcept { return values_.empty(); }
    [[nodiscard]] std::size_t size() const noexcept { return values_.size(); }
    [[nodiscard]] iterator begin() noexcept { return values_.begin(); }
    [[nodiscard]] const_iterator begin() const noexcept { return values_.begin(); }
    [[nodiscard]] iterator end() noexcept { return values_.end(); }
    [[nodiscard]] const_iterator end() const noexcept { return values_.end(); }
    // Constrained calls' steps; Mistral 5's calls arrive whole (OutputSession::take_tool_calls), so this stays empty.
    [[nodiscard]] std::vector<ToolCallDelta>& tool_calls() noexcept { return tool_calls_; }
    [[nodiscard]] const std::vector<ToolCallDelta>& tool_calls() const noexcept { return tool_calls_; }
    void clear() noexcept {
        values_.clear();
        tool_calls_.clear();
    }
    void append(OutputChannel channel, std::string_view text);

private:
    std::vector<OutputDelta> values_;
    std::vector<ToolCallDelta> tool_calls_;
};

// The output positions a thinking budget needs past itself with a control of `control_tokens`: the model's [THINK]
// (not counted by the budget), the control (ending with [/THINK]) and one model token after it.
[[nodiscard]] constexpr std::uint32_t thinking_close_tokens(std::size_t control_tokens) noexcept {
    return static_cast<std::uint32_t>(1U + control_tokens + 1U);
}

class OutputSession {
public:
    struct Settings {
        std::shared_ptr<const text::Tokenizer> tokenizer;
        OutputMarkers markers;
        StopPolicy policy; // merged with the model's defaults (the end-of-turn token)
        OutputOptions output;
        ThinkingControlOptions thinking;
        // The tokens a reached thinking budget injects: the configured message, then [/THINK].
        std::shared_ptr<const std::vector<TokenId>> thinking_control;
        // The reply's rules (calls, names, tolerance, a prompt-opened reasoning); `calls` only with split output.
        std::shared_ptr<const ReplyRules> rules;
        std::shared_ptr<text::GrammarSession> grammar; // the turn's matcher, or null
        // The prompt ended with the empty [THINK][/THINK] (PromptOptions::open_answer, /v1/decide): the turn is its
        // answer, and [THINK] takes no probability.
        bool answer_opened = false;
    };

    OutputSession() noexcept;
    explicit OutputSession(Settings settings);
    ~OutputSession();
    OutputSession(OutputSession&&) noexcept;
    OutputSession& operator=(OutputSession&&) noexcept;
    OutputSession(const OutputSession&)            = delete;
    OutputSession& operator=(const OutputSession&) = delete;

    [[nodiscard]] runtime::OutputDecision preview_model(std::span<const TokenId> tokens,
                                                        std::uint32_t total_budget_remaining,
                                                        FinishReason limit_reason);
    [[nodiscard]] std::uint32_t model_token_budget_remaining(std::uint32_t total_budget_remaining) const noexcept;
    [[nodiscard]] std::span<const TokenId> pending_control_tokens() const noexcept;
    [[nodiscard]] runtime::OutputDecision preview_control(std::span<const TokenId> tokens,
                                                          std::uint32_t total_budget_remaining);
    void validate_generation_capacity(std::uint32_t effective_output_tokens) const;
    [[nodiscard]] runtime::OutputDecision preview_terminal(FinishReason reason);
    [[nodiscard]] PublishedOutput commit_preview();
    void discard_preview();
    [[nodiscard]] bool constrained() const noexcept;
    [[nodiscard]] runtime::ReasoningBan reasoning_ban() const noexcept;
    void observe_constraint(bool timings, double prepare_seconds) noexcept;
    void constraint_uploaded(std::size_t bytes) noexcept;
    [[nodiscard]] std::optional<ConstraintObservation> constraint_observation() const;
    [[nodiscard]] runtime::MaskFill grammar_masks(std::span<const TokenId> drafts, std::span<std::uint32_t> words,
                                                  std::span<const std::uint32_t*> held);
    [[nodiscard]] bool constraint_pending() const noexcept;
    [[nodiscard]] std::exception_ptr constraint_failure() const noexcept;
    [[nodiscard]] std::vector<GeneratedToolCall> take_tool_calls() noexcept;
    [[nodiscard]] bool has_tool_calls() const noexcept;
    [[nodiscard]] ToolCallParseDiagnostics tool_call_parse_diagnostics() const noexcept;
    [[nodiscard]] std::uint32_t reasoning_tokens() const noexcept;
    // The reasoning's tokens however the output is shown (raw output included): what the n-gram archive keys on.
    [[nodiscard]] std::uint32_t canonical_reasoning_tokens() const noexcept;
    [[nodiscard]] ThinkingBudgetStats thinking_stats() const noexcept;
    [[nodiscard]] std::optional<std::string> matched_stop_string() const;

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace infernix::models::mistral5
