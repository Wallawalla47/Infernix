#pragma once

// Engine::score_tokens: its options and result. A part of infernix/types.h.

#include "infernix/types/basic.h"
#include "infernix/types/generation.h"

#include <cstdint>
#include <optional>
#include <vector>

namespace infernix {

// Most tokens Engine::score_tokens returns per scored position for each distribution output.
inline constexpr std::uint32_t kMaximumScoreTopTokens = 256;

// Distribution outputs of Engine::score_tokens beyond every target token's log-probability. All
// log-probabilities are over the model's public tokens.
struct ScoreOptions {
    // The top_k most probable tokens of every scored position, in [0,kMaximumScoreTopTokens].
    std::uint32_t top_k = 0;
    // The log-probabilities of candidates_per_position given tokens at every scored position, in
    // [0,kMaximumScoreTopTokens]: candidates holds them position-major (scored positions x
    // candidates_per_position). Every candidate must be a public token: the call is refused otherwise
    // (std::invalid_argument, before any forward, on every family).
    std::uint32_t candidates_per_position = 0;
    std::vector<TokenId> candidates;
    // Scored positions (0-based within the scored range, strictly ascending, at most
    // kMaximumScoreLogitPositions) whose whole logits vector ScoreResult::logits returns, for exact
    // comparisons (IQS-2 reference conformance).
    std::vector<std::uint32_t> logits_positions;
    // Every layer's hidden state at the last prompt token (the position before first_target, whose next-token
    // distribution is scored position 0): ScoreResult::hidden_states (tools/ablate's capture). Not on the lossless
    // route.
    bool prompt_hidden_states = false;
    // With prompt_hidden_states on a templated prompt: the hidden states at the end of the prompt's last user message
    // (the Qwen templates' <|im_end|> or Nano's [/INST]). A prompt without a closed user message is refused.
    bool hidden_states_at_last_user_end = false;
    // Only the most probable token of every scored position (equal logits: the lowest id), found on the device, in
    // ScoreResult::top_ids (one a position, logprobs and top_logprobs empty): a token-frequency measurement over
    // millions of positions (tools/freq_corpus). Excludes top_k, candidates and logits_positions.
    bool argmax_only = false;
    // The prompt part (tokens before first_target) is a chat template's rendering (/v1/score's apply_chat_template):
    // under --dynamic-ablation on Inkling 2's gate reads the end of each of its user messages and decides whether the
    // window is scored with the sidecar's cut (ScoreResult::ablation_gate). A raw prompt, and every prompt on the Qwen
    // models (whose scoring Engines run no gate), is scored on the stock model.
    // `prompt_thinking`: the rendering's thinking switch (the gate's threshold for that form).
    bool prompt_templated = false;
    bool prompt_thinking  = false;
    // Other windows may have the same prompt part (/v1/score sets it): on the Qwen models and Inkling 2 a prompt of 1,024
    // tokens or more then ends a prefill call of its own at its last multiple of 128 tokens, and the next window with
    // that prompt goes on from there. The scores depend on this window alone, whether another one came before it or not.
    // Mistral 5 Nano and Muse Glimmer reuse a shared beginning without it.
    bool shared_prompt = false;
};

inline constexpr std::uint32_t kMaximumScoreLogitPositions = 256;

struct ScoreResult {
    // log p(tokens[i] | tokens[0..i)) for every scored position i.
    std::vector<float> logprobs;
    // Position-major (scored positions x top_k): most probable first, equal logits by ascending
    // token id.
    std::vector<TokenId> top_ids;
    std::vector<float> top_logprobs;
    // Position-major (scored positions x candidates_per_position), in the candidates' order.
    std::vector<float> candidate_logprobs;
    // One vocabulary-sized row per ScoreOptions::logits_positions entry, in that order: the FP32 logits
    // as scoring computed them.
    std::vector<float> logits;
    // ScoreOptions::prompt_hidden_states: [layers][hidden_size], layer-major, the BF16 values widened exactly. Row L
    // is the hidden state layer L hands on at the last prompt token: on Qwen3.5 the residual after layer L; on
    // Qwen3.8-Flash-Next (four hyper-connection streams) layer L + 1's mixer input, and for the last layer its MoE
    // input; on Inkling 2 the residual after physical layer L on its last visit (a core layer's on the third pass); on Muse
    // Glimmer 1.5 the residual after layer L.
    // Empty otherwise.
    std::vector<float> hidden_states;
    std::uint32_t hidden_state_layers = 0; // hidden_states' rows (0 when empty)
    // --dynamic-ablation on, a templated prompt (ScoreOptions::prompt_templated): its gate decision; with cut true
    // every value above is the cut model's.
    std::optional<AblationGateDecision> ablation_gate;
};

} // namespace infernix
