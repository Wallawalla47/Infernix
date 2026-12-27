#pragma once
#include "infernix/types/basic.h"
#include "infernix/types/generation.h"
#include "infernix/types/prompt.h"
#include "infernix/types/request.h"
#include "runtime/contract/request.h"
#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace infernix::text {
class GrammarSession;
class Tokenizer;
}

namespace infernix::models::qwen3_5 {
namespace frontend {
struct ToolCallOutputContract;
struct ReasoningFormat;

// The added tokens whose identity marks a turn's phases: `</think>` ends the reasoning and
// `<tool_call>` opens a call. The same spellings from ordinary text tokens are text.
struct OutputMarkerTokens {
    TokenId reasoning_close = -1;
    TokenId tool_call       = -1;
    // The model's default end-of-turn tokens (generation_config.json's first two), which a turn may not write while
    // its thinking is open (OutputSession::reasoning_ban).
    std::array<TokenId, 2> turn_ends{-1, -1};
};
} // namespace frontend
class Frontend;

class PublishedOutput {
public:
    using iterator       = std::array<OutputDelta, 2>::iterator;
    using const_iterator = std::array<OutputDelta, 2>::const_iterator;

    PublishedOutput()                                  = default;
    PublishedOutput(const PublishedOutput&)            = default;
    PublishedOutput& operator=(const PublishedOutput&) = default;
    PublishedOutput(PublishedOutput&& other) noexcept;
    PublishedOutput& operator=(PublishedOutput&& other) noexcept;

    [[nodiscard]] bool empty() const noexcept { return size_ == 0; }

    [[nodiscard]] std::size_t size() const noexcept { return size_; }

    [[nodiscard]] iterator begin() noexcept { return values_.begin(); }

    [[nodiscard]] const_iterator begin() const noexcept { return values_.begin(); }

    [[nodiscard]] iterator end() noexcept { return values_.begin() + size_; }

    [[nodiscard]] const_iterator end() const noexcept { return values_.begin() + size_; }

    [[nodiscard]] OutputDelta& back() noexcept { return values_[size_ - 1]; }

    [[nodiscard]] const OutputDelta& back() const noexcept { return values_[size_ - 1]; }

    // The constrained calls' steps, published after the text deltas (empty() counts text only).
    [[nodiscard]] std::vector<ToolCallDelta>& tool_calls() noexcept { return tool_calls_; }

    [[nodiscard]] const std::vector<ToolCallDelta>& tool_calls() const noexcept { return tool_calls_; }

    void clear() noexcept;
    void push_back(OutputDelta value);

private:
    std::array<OutputDelta, 2> values_{};
    std::size_t size_ = 0;
    std::vector<ToolCallDelta> tool_calls_;
};

// The output positions a thinking budget needs past itself with a control of `control_tokens` (PromptSummary::
// thinking_close_tokens): the control, which ends with the close, and one model token after it.
// validate_generation_capacity refuses less.
[[nodiscard]] constexpr std::uint32_t thinking_close_tokens(std::size_t control_tokens) noexcept {
    return static_cast<std::uint32_t>(control_tokens + 1U);
}

class OutputSession {
public:
    OutputSession() noexcept;
    ~OutputSession();
    OutputSession(OutputSession&&) noexcept;
    OutputSession& operator=(OutputSession&&) noexcept;

    OutputSession(const OutputSession&)            = delete;
    OutputSession& operator=(const OutputSession&) = delete;

    [[nodiscard]] runtime::OutputDecision preview_model(std::span<const TokenId> tokens,
                                                        std::uint32_t total_budget_remaining,
                                                        FinishReason limit_reason);
    [[nodiscard]] std::uint32_t
    model_token_budget_remaining(std::uint32_t total_budget_remaining) const noexcept;
    [[nodiscard]] std::span<const TokenId> pending_control_tokens() const noexcept;
    [[nodiscard]] runtime::OutputDecision preview_control(std::span<const TokenId> tokens,
                                                          std::uint32_t total_budget_remaining);
    void validate_generation_capacity(std::uint32_t effective_output_tokens) const;
    [[nodiscard]] runtime::OutputDecision preview_terminal(FinishReason reason);
    [[nodiscard]] PublishedOutput commit_preview();
    void discard_preview();
    [[nodiscard]] bool constrained() const noexcept;
    // While the committed output's thinking is open (and ThinkingControlOptions::end_turn_in_thinking is off): the close
    // token and the end-of-turn tokens the next round may not produce before it (runtime::ReasoningBan).
    [[nodiscard]] runtime::ReasoningBan reasoning_ban() const noexcept;
    void observe_constraint(bool timings, double prepare_seconds) noexcept;
    void constraint_uploaded(std::size_t bytes) noexcept;
    [[nodiscard]] std::optional<ConstraintObservation> constraint_observation() const;
    // The legal tokens of the committed position and of each draft's after it (text::GrammarSession::masks, `held` as
    // there: empty, or what each position's slot holds); waits for a grammar compile still running beside the prefill
    // (GrammarCompiler::Compile).
    [[nodiscard]] runtime::MaskFill grammar_masks(std::span<const TokenId> drafts, std::span<std::uint32_t> words,
                                                  std::span<const std::uint32_t*> held, std::span<const std::uint8_t> parents = {});
    // Whether the grammar's compile is still running (grammar_masks would wait for it).
    [[nodiscard]] bool constraint_pending() const noexcept;
    // Whether that compile is not about to end (GrammarSession::slow()).
    [[nodiscard]] bool constraint_slow() const noexcept;
    // The grammar compile's error once grammar_masks met it (the masks then report a dead end).
    [[nodiscard]] std::exception_ptr constraint_failure() const noexcept;
    [[nodiscard]] std::vector<GeneratedToolCall> take_tool_calls() noexcept;
    [[nodiscard]] bool has_tool_calls() const noexcept;
    [[nodiscard]] ToolCallParseDiagnostics tool_call_parse_diagnostics() const noexcept;
    [[nodiscard]] std::uint32_t reasoning_tokens() const noexcept;
    // The thinking phase's tokens however the output is shown (raw output included): what the n-gram archive keys on.
    [[nodiscard]] std::uint32_t canonical_reasoning_tokens() const noexcept;
    [[nodiscard]] ThinkingBudgetStats thinking_stats() const noexcept;
    [[nodiscard]] std::optional<std::string> matched_stop_string() const;

private:
    class Impl;
    OutputSession(std::shared_ptr<const text::Tokenizer> tokenizer,
                  frontend::OutputMarkerTokens markers, const frontend::ReasoningFormat& reasoning_format,
                  StopPolicy policy, OutputOptions output,
                  bool starts_in_reasoning, ThinkingControlOptions thinking,
                  std::shared_ptr<const std::vector<TokenId>> thinking_control_tokens,
                  std::shared_ptr<const frontend::ToolCallOutputContract> tool_call_output,
                  std::unique_ptr<text::GrammarSession> grammar = {},
                  std::string_view continuation = {}, bool combined = false, bool json_answer = false);
    std::unique_ptr<Impl> impl_;

    friend class Frontend;
};

} // namespace infernix::models::qwen3_5
