#pragma once

// POST /v1/score: teacher-forced log-probabilities of a given continuation after a given prompt,
// with the model's own top_k next-token distribution at every scored position
// (Engine::score_tokens; docs/serving.md, "Teacher-forced scoring"). Nothing is generated. It needs an Engine
// started for causal scoring (infernix-serve --causal-scoring); a generation server refuses it.
//
// The chat template is the caller's explicit choice and the response states it: a distribution
// measured on an untemplated prompt is not the one /v1/chat/completions samples from.

#include "serve/request.h"
#include "serve/request_json.h"

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace infernix::serve {

struct ScoreRequest {
    std::string model;
    // apply_chat_template: messages (or prompt as one user message) rendered exactly as
    // /v1/chat/completions renders them, generation prompt included. Otherwise prompt is
    // encoded as raw text with no template or special token added.
    bool apply_chat_template = false;
    std::string prompt;
    // The prompt's turns and template options (enable_thinking, chat_template_kwargs,
    // reasoning_effort) under apply_chat_template, parsed by the Chat Completions parser. Its open_answer is the body's
    // "open_answer": the prompt ends where the reply's answer starts, as /v1/decide's does.
    GenerationRequest chat;
    // Encoded as raw text after the prompt; every one of its tokens is a scored position.
    std::string continuation;
    // The top_k most probable next tokens per scored position, in [0,kMaximumScoreTopTokens].
    std::uint32_t top_k = 0;
    // Every layer's hidden state at the prompt's last token (ScoreOptions::prompt_hidden_states), or with
    // "hidden_states_position": "last_user_end" at its last user message's end (hidden_states_at_last_user_end).
    bool hidden_states = false;
    bool hidden_states_at_last_user_end = false;
};

// The bytes of the distinct tokens one response names, each detokenized once (RX-308): a flat arena and an index, so a
// response of thousands of positions and hundreds of alternatives each owns one string per distinct token, not one per
// occurrence. Bytes are kept as the tokenizer returned them (invalid UTF-8 included): the serializer replaces invalid
// sequences as it escapes.
class ScoreTokenTexts {
public:
    // Stores the token's bytes (a token added again takes the new bytes).
    void set(infernix::TokenId id, std::string_view bytes);
    [[nodiscard]] bool contains(infernix::TokenId id) const { return index_.contains(id); }
    // The token's bytes; std::out_of_range when it was never added.
    [[nodiscard]] std::string_view at(infernix::TokenId id) const;
    [[nodiscard]] std::size_t size() const noexcept { return index_.size(); }
    [[nodiscard]] std::size_t bytes() const noexcept { return arena_.size(); }
    void reserve(std::size_t tokens) { index_.reserve(tokens); }

private:
    struct Span {
        std::size_t offset = 0;
        std::size_t length = 0;
    };
    std::unordered_map<infernix::TokenId, Span> index_;
    std::string arena_;
};

// POST /v1/score's result, flat as Engine::score_tokens returns it (RX-308): the response is serialized one position at
// a time from these arrays, with no per-position objects in between.
struct ScoreOutcome {
    bool chat_template_applied = false;
    // The template's thinking switch as rendered; unset without a template.
    std::optional<bool> enable_thinking;
    std::uint32_t top_k            = 0;
    std::uint32_t prompt_tokens    = 0;
    // One entry per scored position: the continuation's token and its log-probability.
    std::vector<infernix::TokenId> target_ids;
    std::vector<float> logprobs;
    // top_k entries per position, position-major, each position's descending.
    std::vector<infernix::TokenId> top_ids;
    std::vector<float> top_logprobs;
    // The bytes of every token the response names (the targets and the alternatives).
    ScoreTokenTexts texts;
    // ScoreRequest::hidden_states: [layers][hidden_size] layer-major (ScoreResult::hidden_states); empty otherwise.
    std::vector<float> hidden_states;
    std::uint32_t hidden_state_layers = 0;
    // --dynamic-ablation on, a templated prompt: the gate's decision (the response's `ablation_gate`); unset otherwise.
    std::optional<infernix::AblationGateDecision> ablation_gate;
};

// Validates the whole body before anything runs: an unknown field, a missing choice or an
// out-of-range top_k is a 400, never a narrowed answer.
[[nodiscard]] ScoreRequest parse_score_request(const RequestJson& body);

// The response body, written one position at a time into one buffer (RX-308): compact JSON with invalid UTF-8
// replaced, token strings escaped once per distinct token. Throws std::logic_error when the outcome's arrays disagree
// with its position count and top_k.
[[nodiscard]] std::string serialize_score_response(const std::string& model, const ScoreOutcome& outcome);

// POST /v1/score's turn (GenerationService::score): the scoring Engine runs one call at a time, so requests wait here
// in arrival order, where one whose client disconnects or that outlives --pending-timeout-ms still gives up. A score
// that has started runs to its end.
struct ScoreQueue {
    std::mutex mutex;
    std::condition_variable turn;
    std::deque<std::uint64_t> waiting; // tickets in arrival order; the front one scores
    std::uint64_t next = 0;
    // Set once by close_score_queue when the server stops: no ticket is admitted afterwards, so the scoring Engine,
    // which refuses calls from then on, is never handed one (RX-461).
    bool closed = false;
};

enum class ScoreAdmission { Admitted, Cancelled, Expired, Closed };

// The end of one queued wait started at `now`: the next cancellation poll, or the request's deadline when that comes
// first, so an expired waiter leaves at its deadline and not up to a poll later (candidates RX-429).
[[nodiscard]] std::chrono::steady_clock::time_point score_wait_end(std::chrono::steady_clock::time_point now,
                                                                   std::chrono::steady_clock::time_point deadline) noexcept;

// Joins the queue and waits for this request's turn. Cancellation (`is_cancelled`, may be empty) and `deadline` are
// checked while it waits and once more at the moment it would start, so a request that expired or was abandoned
// before it reached the front, or before it entered an empty queue, never starts (candidates RX-134). Admitted: the
// request is at the front and the caller ends its turn with finish_score_turn. Otherwise it has left the queue and
// the next waiter is woken.
[[nodiscard]] ScoreAdmission wait_for_score_turn(ScoreQueue& queue, std::chrono::steady_clock::time_point deadline,
                                                 const std::function<bool()>& is_cancelled);
// Ends the front request's turn and wakes the next.
void finish_score_turn(ScoreQueue& queue);
// The server is stopping: every waiting request, and any that arrives later, answers Closed at once without waiting
// for the running score, which is not interrupted and runs to its end. Idempotent.
void close_score_queue(ScoreQueue& queue) noexcept;
// Whether close_score_queue ran.
[[nodiscard]] bool score_queue_closed(ScoreQueue& queue) noexcept;

} // namespace infernix::serve
