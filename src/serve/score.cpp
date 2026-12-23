#include "serve/score.h"

#include "infernix/types/score.h"
#include "serve/ablation_gate_json.h"
#include "serve/openai_chat.h"
#include "serve/request_validation.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace infernix::serve {
namespace {

using Json = RequestJson;

// Template options that only mean something when the template renders the prompt.
constexpr std::array<std::string_view, 5> kTemplateFields{"enable_thinking", "preserve_thinking",
                                                          "chat_template_kwargs", "reasoning_effort", "open_answer"};
constexpr std::array<std::string_view, 9> kScoreFields{"model",        "prompt", "messages", "tools",
                                                       "apply_chat_template", "continuation",
                                                       "top_k", "hidden_states", "hidden_states_position"};

bool known_field(std::string_view key) {
    for (const std::string_view field : kScoreFields) {
        if (key == field) { return true; }
    }
    for (const std::string_view field : kTemplateFields) {
        if (key == field) { return true; }
    }
    return false;
}

bool present(const Json& body, const char* key) { return body.contains(key) && !body.at(key).is_null(); }

std::uint32_t parse_top_k(const Json& body) {
    if (!present(body, "top_k")) { return 0; }
    const Json& value = body.at("top_k");
    if (!value.is_number_integer()) { bad_request("top_k must be an integer", "top_k", "invalid_top_k"); }
    const auto top_k = value.get<std::int64_t>();
    if (top_k < 0 || top_k > static_cast<std::int64_t>(infernix::kMaximumScoreTopTokens)) {
        // Refused, not narrowed: a top-N quietly cut to the bound changes what a KL over it means.
        bad_request("top_k must be in [0," + std::to_string(infernix::kMaximumScoreTopTokens) + "]",
                    "top_k", "top_k_out_of_range");
    }
    return static_cast<std::uint32_t>(top_k);
}

} // namespace

ScoreRequest parse_score_request(const Json& body) {
    if (!body.is_object()) { bad_request("request body must be a JSON object"); }
    for (const auto& [key, value] : body.items()) {
        if (!known_field(key)) {
            bad_request("unknown field: " + ascii_preview(key), key, "unknown_field");
        }
    }
    ScoreRequest request;
    if (present(body, "model")) {
        if (!body.at("model").is_string()) { bad_request("model must be a string", "model"); }
        request.model = body.at("model").get<std::string>();
    }
    if (!present(body, "apply_chat_template") || !body.at("apply_chat_template").is_boolean()) {
        // No default: whether the template ran decides which distribution is measured.
        bad_request("apply_chat_template must be given as true or false", "apply_chat_template",
                    "apply_chat_template_required");
    }
    request.apply_chat_template = body.at("apply_chat_template").get<bool>();

    const bool has_prompt   = present(body, "prompt");
    const bool has_messages = present(body, "messages");
    if (has_prompt == has_messages) {
        bad_request("exactly one of prompt or messages is required", has_prompt ? "messages" : "prompt",
                    "prompt_or_messages");
    }
    if (has_prompt) {
        if (!body.at("prompt").is_string() || body.at("prompt").get_ref<const std::string&>().empty()) {
            bad_request("prompt must be a non-empty string", "prompt");
        }
        request.prompt = body.at("prompt").get<std::string>();
    }
    if (has_messages && !request.apply_chat_template) {
        bad_request("messages are rendered by the chat template: apply_chat_template must be true",
                    "messages", "messages_need_template");
    }
    if (!request.apply_chat_template) {
        for (const std::string_view field : kTemplateFields) {
            if (present(body, std::string(field).c_str())) {
                bad_request(std::string(field) + " is a chat template option: apply_chat_template is false",
                            std::string(field), "template_option_without_template");
            }
        }
        if (present(body, "tools")) { // the template renders the declarations
            bad_request("tools are rendered by the chat template: apply_chat_template must be true", "tools",
                        "tools_need_template");
        }
    } else {
        // The Chat Completions parser, so the turns and template options mean exactly what they
        // mean on /v1/chat/completions.
        Json chat = Json::object();
        chat["model"] = "score";
        if (has_messages) {
            chat["messages"] = body.at("messages");
        } else {
            chat["messages"] = Json::array({Json{{"role", "user"}, {"content", request.prompt}}});
        }
        for (const std::string_view field : kTemplateFields) {
            const std::string key(field);
            if (key != "open_answer" && body.contains(key)) { chat[key] = body.at(key); }
        }
        if (present(body, "open_answer") && !body.at("open_answer").is_boolean()) {
            bad_request("open_answer must be a boolean", "open_answer", "invalid_open_answer");
        }
        const bool open = present(body, "open_answer") && body.at("open_answer").get<bool>();
        if (open) {
            if (present(body, "enable_thinking") && body.at("enable_thinking") != false) {
                bad_request("open_answer requires thinking off", "open_answer", "invalid_open_answer");
            }
            chat["enable_thinking"] = false;
        }
        if (present(body, "tools")) { chat["tools"] = body.at("tools"); } // declared tools render as on chat
        request.chat = parse_chat_completion_request(chat, RequestLimits{}).generation;
        request.chat.open_answer = open;
        // A PDF document is no text either: scoring resolves no documents, and translation would throw on one.
        const bool has_document = std::any_of(request.chat.messages.begin(), request.chat.messages.end(), [](const ChatTurn& turn) {
            return std::any_of(turn.content.begin(), turn.content.end(),
                               [](const ContentPart& part) { return part.kind == ContentKind::Document; });
        });
        if (request.chat.media_item_count() != 0 || has_document) {
            bad_request("scoring takes text only", "messages", "score_text_only");
        }
    }

    if (!present(body, "continuation") || !body.at("continuation").is_string() ||
        body.at("continuation").get_ref<const std::string&>().empty()) {
        // A scored position needs a target token; the top_k at position 0 is the prompt's
        // next-token distribution whatever that token is.
        bad_request("continuation must be a non-empty string", "continuation", "continuation_required");
    }
    request.continuation = body.at("continuation").get<std::string>();
    request.top_k        = parse_top_k(body);
    if (present(body, "hidden_states")) {
        if (!body.at("hidden_states").is_boolean()) {
            bad_request("hidden_states must be true or false", "hidden_states", "invalid_hidden_states");
        }
        request.hidden_states = body.at("hidden_states").get<bool>();
    }
    if (present(body, "hidden_states_position")) {
        const Json& position = body.at("hidden_states_position");
        if (!position.is_string() || (position.get_ref<const std::string&>() != "prompt_end" &&
                                      position.get_ref<const std::string&>() != "last_user_end")) {
            bad_request("hidden_states_position must be \"prompt_end\" or \"last_user_end\"", "hidden_states_position",
                        "invalid_hidden_states_position");
        }
        request.hidden_states_at_last_user_end = position.get_ref<const std::string&>() == "last_user_end";
        if (request.hidden_states_at_last_user_end && (!request.hidden_states || !request.apply_chat_template)) {
            bad_request("hidden_states_position last_user_end needs hidden_states true and apply_chat_template true",
                        "hidden_states_position", "invalid_hidden_states_position");
        }
    }
    return request;
}

void ScoreTokenTexts::set(infernix::TokenId id, std::string_view bytes) {
    Span& span  = index_[id];
    span.offset = arena_.size();
    span.length = bytes.size();
    arena_.append(bytes);
}

std::string_view ScoreTokenTexts::at(infernix::TokenId id) const {
    const auto found = index_.find(id);
    if (found == index_.end()) { throw std::out_of_range("score response names a token with no bytes"); }
    return std::string_view(arena_).substr(found->second.offset, found->second.length);
}

namespace {

constexpr auto kReplace = Json::error_handler_t::replace;

void check_shape(const ScoreOutcome& outcome) {
    const std::size_t positions = outcome.target_ids.size();
    if (outcome.logprobs.size() != positions || outcome.top_ids.size() != positions * outcome.top_k ||
        outcome.top_logprobs.size() != positions * outcome.top_k) {
        throw std::logic_error("score outcome arrays do not match its position count and top_k");
    }
}

// The bytes the JSON dump writes for one number or string value, a token string escaped once and then reused.
class ResponseWriter {
public:
    ResponseWriter(std::string& out, const ScoreTokenTexts& texts) : out_(out), texts_(texts) {}

    void raw(std::string_view text) { out_.append(text); }
    void integer(std::uint64_t value) {
        std::array<char, 24> digits{};
        const auto end = std::to_chars(digits.data(), digits.data() + digits.size(), value).ptr;
        out_.append(digits.data(), end);
    }
    void integer(std::int64_t value) {
        std::array<char, 24> digits{};
        const auto end = std::to_chars(digits.data(), digits.data() + digits.size(), value).ptr;
        out_.append(digits.data(), end);
    }
    // A float as the tree holds it (widened to double) and nlohmann's dump writes it.
    void real(double value) {
        if (!std::isfinite(value)) {
            out_.append("null");
            return;
        }
        std::array<char, 64> digits{};
        const char* end = nlohmann::detail::to_chars(digits.data(), digits.data() + digits.size(), value);
        out_.append(digits.data(), static_cast<std::size_t>(end - digits.data()));
    }
    // The quoted, escaped bytes of the token's string (invalid UTF-8 replaced), computed on the token's first use.
    void token(infernix::TokenId id) {
        const auto [at, inserted] = escaped_.try_emplace(id);
        if (inserted) {
            const std::string quoted = Json(std::string(texts_.at(id))).dump(-1, ' ', false, kReplace);
            at->second               = {arena_.size(), quoted.size()};
            arena_.append(quoted);
        }
        out_.append(arena_, at->second.first, at->second.second);
    }
    void value(const Json& json) { out_.append(json.dump(-1, ' ', false, kReplace)); }

private:
    std::string& out_;
    const ScoreTokenTexts& texts_;
    std::unordered_map<infernix::TokenId, std::pair<std::size_t, std::size_t>> escaped_;
    std::string arena_;
};

} // namespace

std::string serialize_score_response(const std::string& model, const ScoreOutcome& outcome) {
    check_shape(outcome);
    const std::size_t positions = outcome.target_ids.size(), top_k = outcome.top_k;
    // Each position and alternative is about 60 bytes of keys and numbers plus its token's bytes: sized once, so the
    // buffer is not copied while it grows.
    const std::size_t entries = positions + positions * top_k;
    const std::size_t average = outcome.texts.size() == 0 ? 0 : outcome.texts.bytes() / outcome.texts.size() + 2;
    std::string out;
    out.reserve(512 + model.size() + entries * (60 + average) + outcome.hidden_states.size() * 24);
    ResponseWriter w(out, outcome.texts);
    w.raw("{\"object\":\"score\",\"model\":");
    w.value(Json(model));
    w.raw(",\"chat_template_applied\":");
    w.raw(outcome.chat_template_applied ? "true" : "false");
    w.raw(",\"enable_thinking\":");
    w.raw(outcome.enable_thinking ? (*outcome.enable_thinking ? "true" : "false") : "null");
    w.raw(",\"top_k\":");
    w.integer(std::uint64_t{outcome.top_k});
    w.raw(",\"max_top_k\":");
    w.integer(std::uint64_t{infernix::kMaximumScoreTopTokens});
    w.raw(",\"positions\":[");
    for (std::size_t i = 0; i < positions; ++i) {
        if (i != 0) { w.raw(","); }
        w.raw("{\"token_id\":");
        w.integer(std::int64_t{outcome.target_ids[i]});
        w.raw(",\"token\":");
        w.token(outcome.target_ids[i]);
        w.raw(",\"logprob\":");
        w.real(static_cast<double>(outcome.logprobs[i]));
        w.raw(",\"top_logprobs\":[");
        for (std::size_t k = 0; k < top_k; ++k) {
            const std::size_t at = i * top_k + k;
            if (k != 0) { w.raw(","); }
            w.raw("{\"token_id\":");
            w.integer(std::int64_t{outcome.top_ids[at]});
            w.raw(",\"token\":");
            w.token(outcome.top_ids[at]);
            w.raw(",\"logprob\":");
            w.real(static_cast<double>(outcome.top_logprobs[at]));
            w.raw("}");
        }
        w.raw("]}");
    }
    w.raw("]");
    if (outcome.hidden_state_layers != 0) {
        // One row per layer (hidden_size values each), as Engine::score_tokens returns them.
        const std::size_t width = outcome.hidden_states.size() / outcome.hidden_state_layers;
        w.raw(",\"hidden_states\":[");
        for (std::size_t layer = 0; layer < outcome.hidden_state_layers; ++layer) {
            if (layer != 0) { w.raw(","); }
            w.raw("[");
            for (std::size_t i = 0; i < width; ++i) {
                if (i != 0) { w.raw(","); }
                w.real(static_cast<double>(outcome.hidden_states[layer * width + i]));
            }
            w.raw("]");
        }
        w.raw("]");
    }
    // --dynamic-ablation on: the templated prompt's gate (present only then): with cut true the scores are the cut's.
    if (outcome.ablation_gate) {
        w.raw(",\"ablation_gate\":");
        w.value(ablation_gate_json<Json>(*outcome.ablation_gate));
    }
    w.raw(",\"usage\":{\"prompt_tokens\":");
    w.integer(std::uint64_t{outcome.prompt_tokens});
    w.raw(",\"continuation_tokens\":");
    w.integer(std::uint64_t{positions});
    w.raw("}}");
    return out;
}

namespace {

// Owns a waiting ticket until it is admitted: on any other exit, a return or a throwing cancellation callback, the ticket
// leaves the queue (taking the lock if the exit is outside it) and a successor of a removed front is woken.
class WaitingTicket {
public:
    WaitingTicket(ScoreQueue& queue, std::unique_lock<std::mutex>& lock, std::uint64_t ticket) noexcept
        : queue_(queue), lock_(lock), ticket_(ticket) {}
    WaitingTicket(const WaitingTicket&)            = delete;
    WaitingTicket& operator=(const WaitingTicket&) = delete;
    ~WaitingTicket() {
        if (!owned_) { return; }
        if (!lock_.owns_lock()) { lock_.lock(); }
        const auto at = std::find(queue_.waiting.begin(), queue_.waiting.end(), ticket_);
        if (at == queue_.waiting.end()) { return; }
        const bool front = at == queue_.waiting.begin();
        queue_.waiting.erase(at);
        if (front) { queue_.turn.notify_all(); }
    }
    // The ticket is the running score's: finish_score_turn ends it.
    void admit() noexcept { owned_ = false; }

private:
    ScoreQueue& queue_;
    std::unique_lock<std::mutex>& lock_;
    std::uint64_t ticket_;
    bool owned_ = true;
};

} // namespace

std::chrono::steady_clock::time_point score_wait_end(std::chrono::steady_clock::time_point now,
                                                     std::chrono::steady_clock::time_point deadline) noexcept {
    return std::min(now + std::chrono::milliseconds(10), deadline);
}

ScoreAdmission wait_for_score_turn(ScoreQueue& queue, std::chrono::steady_clock::time_point deadline,
                                   const std::function<bool()>& is_cancelled) {
    std::unique_lock lock(queue.mutex);
    const std::uint64_t ticket = queue.next++;
    queue.waiting.push_back(ticket);
    WaitingTicket owned(queue, lock, ticket);
    for (;;) {
        // The transport's cancellation check runs outside the queue's lock (it takes its own); the clock is read after
        // the lock is held again, at the decision itself: the request leaves the queue if it is cancelled or past its
        // deadline, wherever it stands, its turn included; otherwise it starts only from the front.
        lock.unlock();
        const bool cancelled = is_cancelled && is_cancelled();
        lock.lock();
        const bool expired = std::chrono::steady_clock::now() >= deadline;
        // A stopped server answers the shutdown, not a disconnect or timeout, and admits nobody, a promoted front
        // ticket included: the scoring Engine no longer accepts a call.
        if (queue.closed) { return ScoreAdmission::Closed; }
        if (cancelled || expired) { return cancelled ? ScoreAdmission::Cancelled : ScoreAdmission::Expired; }
        if (queue.waiting.front() == ticket) {
            owned.admit();
            return ScoreAdmission::Admitted;
        }
        queue.turn.wait_until(lock, score_wait_end(std::chrono::steady_clock::now(), deadline));
    }
}

void finish_score_turn(ScoreQueue& queue) {
    std::lock_guard lock(queue.mutex);
    queue.waiting.pop_front();
    queue.turn.notify_all();
}

void close_score_queue(ScoreQueue& queue) noexcept {
    {
        std::lock_guard lock(queue.mutex);
        queue.closed = true;
    }
    queue.turn.notify_all();
}

bool score_queue_closed(ScoreQueue& queue) noexcept {
    std::lock_guard lock(queue.mutex);
    return queue.closed;
}

} // namespace infernix::serve
