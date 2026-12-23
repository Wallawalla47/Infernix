#pragma once

// One request's options: sampling, stops, thinking, constraints, tools and output. A part of infernix/types.h.

#include "infernix/types/basic.h"

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace infernix {

enum class SamplingMode : std::uint8_t {
    Thinking,
    NonThinking,
};

// Immutable model-owned values used when a request does not override a sampling field. Seed is
// deliberately excluded: it is an execution choice rather than a model recommendation.
struct SamplingPreset {
    float temperature       = 0.0F;
    std::int32_t top_k      = 0;
    float top_p             = 1.0F;
    float min_p             = 0.0F;
    float presence_penalty  = 0.0F;
    float frequency_penalty = 0.0F;
};

struct ModelSamplingDefaults {
    SamplingPreset thinking;
    SamplingPreset non_thinking;
    // At top_k 0 the model can sample the whole vocabulary. Mistral 5
    // applies min_p and top_p on that domain, including draft verification.
    // Inkling 2 takes that route only with top_p 1 and min_p 0. Families
    // without it resolve top_k 0 to the sampler's 20-candidate cap.
    bool full_vocabulary = false;

    [[nodiscard]] constexpr const SamplingPreset& for_mode(SamplingMode mode) const noexcept {
        return mode == SamplingMode::Thinking ? thinking : non_thinking;
    }
};

// Public request-side overrides. std::nullopt means "use the registered model/mode default";
// explicit zero remains a real override (including temperature=0 for exact argmax).
struct SamplingOverrides {
    std::optional<float> temperature;
    std::optional<std::int32_t> top_k;
    std::optional<float> top_p;
    std::optional<float> min_p;
    std::optional<float> presence_penalty;
    std::optional<float> frequency_penalty;
    std::optional<std::uint64_t> seed;
};

// Complete parameters after Engine resolution. Target runtimes consume only this type.
struct ResolvedSamplingParameters {
    float temperature       = 0.0F;
    std::int32_t top_k      = 20; // [1,20]; 0 (no limit) only on a family whose defaults declare full_vocabulary
    float top_p             = 1.0F;
    float min_p             = 0.0F;
    float presence_penalty  = 0.0F;
    float frequency_penalty = 0.0F;
    std::uint64_t seed      = 0;
};

enum class OutputChannel : std::uint8_t {
    Content,
    Reasoning,
};

struct StopString {
    std::string text;
    OutputChannel channel  = OutputChannel::Content;
    bool include_in_output = false;
};

struct StopPolicy {
    std::vector<TokenId> token_ids;
    std::vector<StopString> strings;
    bool include_model_defaults = true;
    bool publish_stop_token     = false;
};

// What the reasoning-loop guard does when the open thinking keeps repeating whole passages (every
// 512 thinking tokens, the share of the last 2,000 words inside a 12-word passage seen three times
// reaches 25 %).
enum class ReasoningLoopAction : std::uint8_t {
    Off,      // no check
    Stop,     // end the request there (FinishReason::OutputLimit)
    Conclude, // inject the thinking-close control (as a reached thinking budget does) and let the
              // model answer; Stop when the remaining output budget cannot hold it and one token
};

struct ThinkingControlOptions {
    // Positive maximum accepted model-origin tokens while the Qwen thinking phase remains open.
    // Omitted means unlimited. Injected target-control tokens consume the total output budget but
    // not this model-origin budget.
    std::optional<std::uint32_t> budget;
    ReasoningLoopAction loop = ReasoningLoopAction::Off;
    // false (default): the model's end-of-turn tokens take no probability while the thinking phase is open, so a turn
    // cannot end inside its thinking with an empty reply (a constrained request's grammar refuses them there already);
    // true: they keep their probability.
    bool end_turn_in_thinking = false;
};

// Most tokens one prompt readout may name.
inline constexpr std::uint32_t kMaximumReadoutTokens = 256;

// Constrained generation limits: output steps, tokens one step may permit, and distinct
// multi-token sets one request may use (a one-token step forces that token and needs no set).
// 4096 steps let one request force the scored half of an 8192-token llama.cpp KL-divergence chunk
// through the decode path (infernix-certify decode --llama-base).
inline constexpr std::uint32_t kMaximumConstraintSteps   = 4096;
inline constexpr std::uint32_t kMaximumConstraintChoices = 16;
inline constexpr std::uint32_t kMaximumConstraintSets    = 4;
// Most tokens one constrained step may observe.
inline constexpr std::uint32_t kMaximumObservedTokens    = 256;

// Output step i may only produce a token of steps[i]; a one-token step forces it. Generation
// stops after the last step at the latest, so requested_output_tokens must not exceed the step
// count. Sampling still chooses among the permitted tokens (greedy picks the most probable).
struct TokenConstraint {
    std::vector<std::vector<TokenId>> steps;
    // Empty, or one list per step: distinct tokens (at most kMaximumObservedTokens) whose
    // log-probabilities under the step's whole next-token distribution its ConstrainedDraw
    // reports. Measurement only: observing never changes what a step may produce.
    std::vector<std::vector<TokenId>> observe;
    // Measurement only: every step's ConstrainedDraw also carries the step's whole logits row (the head's full
    // width, as ScoreResult::logits rows, before the mask). The Qwen3.5 family copies rows on eager rounds only:
    // its Engine needs use_cuda_graph off (the engine comparison's decode arm, infernix-certify).
    bool capture_logits = false;

    // No steps: the unconstrained default, which carries no observe list and no capture_logits (a request naming
    // either without steps is refused, whatever its output budget).
    [[nodiscard]] bool empty() const noexcept { return steps.empty(); }
};

// One constrained output token and the model's distribution over its step's permitted tokens.
struct ConstrainedDraw {
    TokenId token = 0;
    // Renormalized over the step's permitted tokens, in the step's order (temperature 1, before
    // penalties).
    std::vector<float> probabilities;
    // The permitted tokens' share of the whole next-token distribution.
    float mass = 0.0F;
    // Its natural log (at most 0), computed in the log domain: finite where `mass` underflows FP32, so a forced
    // token's log-probability stays exact however improbable the token (DR-329).
    float log_mass = 0.0F;
    // For a step with an observe list: the log-probabilities of its tokens in their order, and
    // the step's largest log-probability (both over the whole distribution, temperature 1, from
    // the logits the sampler reads, before penalties). Empty and 0 otherwise.
    std::vector<float> observed_logprobs;
    float top_logprob = 0.0F;
    // With TokenConstraint::capture_logits: the step's logits (FP32, or BF16 widened exactly), one per head row
    // (the scoring vocabulary, padding past the token domain included). Empty otherwise.
    std::vector<float> logits;
};

struct ExecutionOptions {
    SamplingOverrides sampling;
    std::uint32_t requested_output_tokens = 0;
    bool allow_prefix_reuse               = true;
    ThinkingControlOptions thinking;
    // Distinct public tokens whose log-probabilities at the prompt's next position the request
    // reports as GenerationResult::readout, at most kMaximumReadoutTokens. Empty requests none.
    std::vector<TokenId> readout_tokens;
    // Restricts each output token to its step's permitted set. Empty constrains nothing.
    TokenConstraint constraint;
    // A short decision (one /v1/decide question): queued ahead of other waiting requests, may take
    // a decision lane (EngineOptions::decision_lanes), takes the next prefill turn, is paused under
    // resource pressure only when no other request can be and, on the Qwen3.5 family, publishes no
    // endpoint snapshot into the prefix cache (its prompt blocks and taps are published as usual).
    bool decision = false;
};

struct OutputOptions {
    bool raw                     = false;
    bool preserve_special_tokens = false;
    // Presentation constraint supplied by the protocol adapter. It bounds only Qwen's emitted
    // function-name grammar; it does not require the name to match a currently declared tool.
    std::uint32_t tool_name_max_length = 128;
    // Opt-in recovery of complete Qwen calls whose wrapper or suffix markup is malformed; see the
    // tool-call parser tolerant mode. Off preserves the strict all-or-nothing behavior.
    bool tolerant_tool_calls = false;
};

enum class OutputConstraintKind : std::uint8_t { Grammar, JsonObject, JsonSchema, Choice, Regex };

// Constrains generated content; Chat reasoning retains the model's framing. Source is owning
// GBNF, JSON Schema or regex text. Choice owns literal alternatives; JsonObject has no payload.
struct OutputConstraint {
    OutputConstraintKind kind = OutputConstraintKind::Grammar;
    std::string source;
    std::vector<std::string> choices;

    [[nodiscard]] static OutputConstraint grammar(std::string source) {
        return {OutputConstraintKind::Grammar, std::move(source), {}};
    }

    [[nodiscard]] static OutputConstraint json_object() {
        return {OutputConstraintKind::JsonObject, {}, {}};
    }

    [[nodiscard]] static OutputConstraint json_schema(std::string source) {
        return {OutputConstraintKind::JsonSchema, std::move(source), {}};
    }

    [[nodiscard]] static OutputConstraint choice(std::vector<std::string> values) {
        return {OutputConstraintKind::Choice, {}, std::move(values)};
    }

    [[nodiscard]] static OutputConstraint regex(std::string pattern) {
        return {OutputConstraintKind::Regex, std::move(pattern), {}};
    }

    bool operator==(const OutputConstraint&) const = default;
};

enum class ToolChoiceMode : std::uint8_t { Auto, None, Required };
// Basic protects every tool call. Automatic applies constraints only for strict tools or an
// explicit selection/count policy.
enum class ToolConstraintMode : std::uint8_t { Automatic, Basic };

// Declarations belong to PromptOptions. Selection and cardinality affect this generation only.
struct ToolChoice {
    ToolChoiceMode mode = ToolChoiceMode::Auto;
    std::optional<std::vector<std::string>> allowed_names;
    bool parallel                  = true;
    ToolConstraintMode constraints = ToolConstraintMode::Basic;
};

struct NgramSessionHints {
    // Explicit local conversation identity, at most 256 bytes. Never inferred from
    // prompt similarity or the KV session key. Empty means request-local drafting.
    std::string key;
    bool reset = false;
    std::string parent;
    std::uint64_t parent_generation = 0;
    // Retention-enabled requests mix the sampling seed with fresh request entropy:
    // prior generated proposals must not reuse the random draws that produced them.
};

struct RequestOptions {
    std::optional<OutputConstraint> constraint;
    ToolChoice tool_choice;
    ExecutionOptions execution;
    StopPolicy stop;
    OutputOptions output;
    NgramSessionHints ngram_session;
};

} // namespace infernix
