#pragma once

#include "infernix/types.h"
#include "runtime/contract/request.h"

#include <exception>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace infernix::text {
class GrammarSession;
class Tokenizer;
}

namespace infernix::models::muse_glimmer {

inline constexpr TokenId kBos = 200000;
inline constexpr TokenId kEos = 200001;
inline constexpr TokenId kEndMessage = 200007;
inline constexpr TokenId kEndTurn = 200008;
inline constexpr TokenId kMessageStart = 200022;
inline constexpr TokenId kMessageBody = 200023;

struct DeclaredTool {
    std::string name;       // canonical: a namespace's functions as NAMESPACE.NAME
    std::string parameters; // the JSON schema; empty: none
    bool strict                   = false;
    std::size_t declaration_index = 0;
};

struct ToolDeclarations {
    std::vector<DeclaredTool> tools; // in declaration order
    // Canonical function name -> JSON parameter schema. Empty string means no schema.
    std::unordered_map<std::string, std::string> schemas;
    bool allow_undeclared = false;
};

class PublishedOutput {
public:
    [[nodiscard]] bool empty() const noexcept { return deltas_.empty(); }
    [[nodiscard]] std::size_t size() const noexcept { return deltas_.size(); }
    [[nodiscard]] auto begin() noexcept { return deltas_.begin(); }
    [[nodiscard]] auto end() noexcept { return deltas_.end(); }
    [[nodiscard]] auto begin() const noexcept { return deltas_.begin(); }
    [[nodiscard]] auto end() const noexcept { return deltas_.end(); }
    [[nodiscard]] auto& back() noexcept { return deltas_.back(); }
    [[nodiscard]] const auto& back() const noexcept { return deltas_.back(); }
    [[nodiscard]] auto& tool_calls() noexcept { return tool_deltas_; }
    [[nodiscard]] const auto& tool_calls() const noexcept { return tool_deltas_; }
    void clear() noexcept { deltas_.clear(); tool_deltas_.clear(); }
    void append(OutputChannel channel, std::string_view text);

private:
    std::vector<OutputDelta> deltas_;
    std::vector<ToolCallDelta> tool_deltas_;
};

class OutputSession {
public:
    struct Settings {
        std::shared_ptr<const text::Tokenizer> tokenizer;
        std::shared_ptr<const ToolDeclarations> declarations;
        StopPolicy stop;
        OutputOptions output;
        bool raw_prompt = false;
        bool answer_opened = false; // the prompt ends inside the answer (an open answer or a continued one)
        ThinkingControlOptions thinking;
        // What a used-up thinking budget injects: the configured message, then <|eom|><|start|>assistant; and, when the model
        // reasons again all the same, the same markers and the answer's opener.
        std::shared_ptr<const std::vector<TokenId>> thinking_close, thinking_answer;
        std::uint32_t thinking_open_tokens = 0; // of ` to=self<|message|>`
        std::uint32_t reasoning_opener_tokens = 0; // of `<|eom|><|start|>assistant to=self<|message|>`: what opens it inside another message
        bool exact_budget = false; // the reproducible route: where the budget closes never depends on a round's drafts
        // The turn's matcher (constraints.h), or null: the turn is free. It reads every token the session commits.
        std::shared_ptr<text::GrammarSession> grammar;
    };

    OutputSession() noexcept;
    explicit OutputSession(Settings settings);
    ~OutputSession();
    OutputSession(OutputSession&&) noexcept;
    OutputSession& operator=(OutputSession&&) noexcept;
    OutputSession(const OutputSession&) = delete;
    OutputSession& operator=(const OutputSession&) = delete;

    [[nodiscard]] runtime::OutputDecision preview_model(std::span<const TokenId> tokens,
                                                        std::uint32_t total_budget_remaining,
                                                        FinishReason limit_reason);
    [[nodiscard]] runtime::OutputDecision preview_terminal(FinishReason reason);
    [[nodiscard]] PublishedOutput commit_preview();
    void discard_preview();
    [[nodiscard]] std::uint32_t model_token_budget_remaining(std::uint32_t remaining) const noexcept;
    [[nodiscard]] std::span<const TokenId> pending_control_tokens() const noexcept;
    [[nodiscard]] runtime::OutputDecision preview_control(std::span<const TokenId>, std::uint32_t);
    void validate_generation_capacity(std::uint32_t effective_output_tokens) const;
    [[nodiscard]] bool constrained() const noexcept;
    // While the committed output reasons, the end-of-turn tokens take no probability before <|eom|>.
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
    [[nodiscard]] std::uint32_t canonical_reasoning_tokens() const noexcept { return reasoning_tokens(); }
    [[nodiscard]] ThinkingBudgetStats thinking_stats() const noexcept;
    [[nodiscard]] std::optional<std::string> matched_stop_string() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace infernix::models::muse_glimmer
