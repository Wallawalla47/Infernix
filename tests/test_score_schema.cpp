// /v1/score protocol: all-or-nothing validation, the explicit chat-template choice and the response
// shape. No Engine: the scores themselves come from Engine::score_tokens (perplexity's path).
#include "infernix/types/score.h"
#include "models/score_logits.h"
#include "models/score_rows.h"
#include "serve/score.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <utility>
#include <string>
#include <vector>

namespace {

using namespace infernix::serve;
using Json = RequestJson;

int failures = 0;

void check(bool condition, const std::string& message) {
    if (condition) { return; }
    std::cerr << "FAIL: " << message << '\n';
    ++failures;
}

std::string api_code(const Json& body) {
    try {
        (void)parse_score_request(body);
    } catch (const ApiException& exception) {
        return exception.error().code.empty() ? std::string("<no code>") : exception.error().code;
    }
    return {};
}

std::string api_param(const Json& body) {
    try {
        (void)parse_score_request(body);
    } catch (const ApiException& exception) { return exception.error().param; }
    return {};
}

Json raw() {
    return Json{{"prompt", "The capital of France is"}, {"apply_chat_template", false},
                {"continuation", " Paris"}, {"top_k", 20}};
}

Json templated() {
    return Json{{"messages", Json::array({Json{{"role", "user"}, {"content", "hello"}}})},
                {"apply_chat_template", true},
                {"enable_thinking", false},
                {"continuation", "Hi"},
                {"top_k", 5}};
}

void test_parse() {
    const ScoreRequest a = parse_score_request(raw());
    check(!a.apply_chat_template && a.prompt == "The capital of France is", "raw prompt parsed");
    check(a.continuation == " Paris" && a.top_k == 20, "raw continuation and top_k parsed");
    check(a.chat.messages.empty(), "a raw prompt renders no turns");

    const ScoreRequest b = parse_score_request(templated());
    check(b.apply_chat_template && b.chat.messages.size() == 1, "messages parsed by the chat parser");
    check(b.chat.enable_thinking == std::optional<bool>(false), "enable_thinking reaches the template");
    check(!b.chat.open_answer, "score defaults to the normal chat prompt");
    auto answer = templated();
    answer.erase("enable_thinking");
    answer["open_answer"] = true;
    const auto opened = parse_score_request(answer);
    check(opened.chat.open_answer && opened.chat.enable_thinking == false, "score opens the answer");

    Json c = raw();
    c["apply_chat_template"] = true;
    const ScoreRequest prompt_as_turn = parse_score_request(c);
    check(prompt_as_turn.chat.messages.size() == 1 &&
              prompt_as_turn.chat.messages.front().role == infernix::ChatRole::User,
          "a templated prompt is one user turn");

    Json d = raw();
    d.erase("top_k");
    check(parse_score_request(d).top_k == 0, "top_k defaults to 0");
    d["top_k"] = infernix::kMaximumScoreTopTokens;
    check(parse_score_request(d).top_k == infernix::kMaximumScoreTopTokens, "top_k at the bound");

    Json e = templated();
    check(!parse_score_request(e).hidden_states, "hidden_states defaults to off");
    e["hidden_states"] = true;
    check(parse_score_request(e).hidden_states, "hidden_states asked for");
    check(!parse_score_request(e).hidden_states_at_last_user_end, "hidden_states_position defaults to the prompt's end");
    e["hidden_states_position"] = "prompt_end";
    check(!parse_score_request(e).hidden_states_at_last_user_end, "hidden_states_position prompt_end");
    e["hidden_states_position"] = "last_user_end";
    check(parse_score_request(e).hidden_states_at_last_user_end, "hidden_states_position last_user_end");
}

void test_refusals() {
    auto answer = raw();
    answer["open_answer"] = true;
    check(api_code(answer) == "template_option_without_template", "answer opener needs a template");
    answer = templated();
    answer["open_answer"] = 1;
    check(api_code(answer) == "invalid_open_answer", "answer opener must be boolean");
    answer["open_answer"] = true;
    answer["enable_thinking"] = true;
    check(api_code(answer) == "invalid_open_answer", "answer opener conflicts with thinking");
    check(api_code(Json::array()) == "<no code>", "a non-object body is refused");
    Json body = raw();
    body.erase("apply_chat_template");
    check(api_code(body) == "apply_chat_template_required", "the template choice has no default");
    body = raw();
    body["apply_chat_template"] = "yes";
    check(api_code(body) == "apply_chat_template_required", "the template choice is a boolean");

    body             = raw();
    body["messages"] = templated()["messages"];
    check(api_code(body) == "prompt_or_messages", "prompt and messages together are refused");
    body = raw();
    body.erase("prompt");
    check(api_code(body) == "prompt_or_messages", "a body with neither is refused");
    body           = raw();
    body["prompt"] = "";
    check(api_param(body) == "prompt", "an empty prompt is refused");

    body                        = templated();
    body["apply_chat_template"] = false;
    body.erase("enable_thinking");
    check(api_code(body) == "messages_need_template", "messages without the template are refused");
    body                    = raw();
    body["enable_thinking"] = false;
    check(api_code(body) == "template_option_without_template",
          "a template option without the template is refused");
    // Tools are the chat template's: parsed as a chat request's, refused without the template.
    const Json tool = Json{{"type", "function"},
                           {"function", Json{{"name", "read_file"},
                                             {"description", "reads a file"},
                                             {"parameters", Json{{"type", "object"}, {"properties", Json::object()}}}}}};
    Json with_tools       = templated();
    with_tools["tools"]   = Json::array({tool});
    const ScoreRequest t = parse_score_request(with_tools);
    check(t.chat.tools.size() == 1 && t.chat.tools.front().name == "read_file", "tools reach the chat request");
    with_tools["apply_chat_template"] = false;
    with_tools.erase("enable_thinking");
    check(api_code(with_tools) == "tools_need_template" || api_code(with_tools) == "messages_need_template",
          "tools without the template are refused");

    // IC-D424: a history whose second result alone would be scored as the first call's.
    const auto call = [](const char* id) {
        return Json{{"id", id}, {"type", "function"}, {"function", Json{{"name", "f"}, {"arguments", "{}"}}}};
    };
    Json history        = templated();
    history["messages"] = Json::array(
        {Json{{"role", "user"}, {"content", "go"}},
         Json{{"role", "assistant"}, {"content", nullptr}, {"tool_calls", Json::array({call(""), call("b")})}},
         Json{{"role", "tool"}, {"tool_call_id", "b"}, {"content", "y"}}});
    check(api_code(history) == "invalid_tool_history", "a history with an unanswered first call was scored");
    for (const char* id : {"c", ""}) {
        history["messages"][1]["tool_calls"] = Json::array({call(id), call(id)});
        history["messages"][2]               = Json{{"role", "tool"}, {"tool_call_id", id}, {"content", "x"}};
        check(api_code(history) == "invalid_tool_history", "one result of two calls with one id was scored");
        history["messages"].push_back(Json{{"role", "tool"}, {"tool_call_id", id}, {"content", "y"}});
        const auto turns = parse_score_request(history).chat.messages;
        check(turns.size() == 4 && turns[2].content.at(0).text == "x" && turns[3].content.at(0).text == "y",
              "results in the order of calls that share an id were not scored as sent");
        history["messages"].erase(history["messages"].size() - 1);
    }

    body          = raw();
    body["top_k"] = infernix::kMaximumScoreTopTokens + 1;
    check(api_code(body) == "top_k_out_of_range", "an over-large top_k is refused, not truncated");
    check(api_param(body) == "top_k", "the top_k refusal names its param");
    body["top_k"] = -1;
    check(api_code(body) == "top_k_out_of_range", "a negative top_k is refused");
    body["top_k"] = 1.5;
    check(api_code(body) == "invalid_top_k", "a fractional top_k is refused");

    body = raw();
    body.erase("continuation");
    check(api_code(body) == "continuation_required", "a scored position needs a continuation");
    body["continuation"] = "";
    check(api_code(body) == "continuation_required", "an empty continuation is refused");

    body             = raw();
    body["logprobs"] = true;
    check(api_code(body) == "unknown_field", "an unknown field is refused, not ignored");
    check(api_param(body) == "logprobs", "the unknown field is named");

    body                  = templated();
    body["hidden_states"] = "last";
    check(api_code(body) == "invalid_hidden_states" && api_param(body) == "hidden_states",
          "hidden_states takes a boolean");

    body                           = templated();
    body["hidden_states"]          = true;
    body["hidden_states_position"] = "first";
    check(api_code(body) == "invalid_hidden_states_position" && api_param(body) == "hidden_states_position",
          "hidden_states_position takes prompt_end or last_user_end");
    body                           = templated();
    body["hidden_states_position"] = "last_user_end";
    check(api_code(body) == "invalid_hidden_states_position", "last_user_end needs hidden_states");
    body                           = raw();
    body["hidden_states"]          = true;
    body["hidden_states_position"] = "last_user_end";
    check(api_code(body) == "invalid_hidden_states_position", "last_user_end needs a templated prompt");

    body             = templated();
    body["messages"] = Json::array({Json{
        {"role", "user"},
        {"content", Json::array({Json{{"type", "image_url"},
                                      {"image_url", Json{{"url", "data:image/png;base64,AA=="}}}}})}}});
    check(api_code(body) == "score_text_only", "media is refused");
    // DR-575: a PDF document is refused with the same error, not left to fail in translation as a server error.
    body["messages"] = Json::array({Json{
        {"role", "user"},
        {"content", Json::array({Json{{"type", "file"},
                                      {"file", Json{{"filename", "a.pdf"},
                                                    {"file_data", "data:application/pdf;base64,JVBERi0="}}}}})}}});
    check(api_code(body) == "score_text_only", "a PDF document is refused");
}

struct Alternative {
    infernix::TokenId id;
    const char* text;
    float logprob;
};

// Appends one scored position (the target and its alternatives) to the flat outcome, naming each token's bytes once.
void add_position(ScoreOutcome& outcome, infernix::TokenId id, const std::string& text, float logprob,
                  const std::vector<Alternative>& top) {
    outcome.target_ids.push_back(id);
    outcome.logprobs.push_back(logprob);
    outcome.texts.set(id, text);
    for (const Alternative& alternative : top) {
        outcome.top_ids.push_back(alternative.id);
        outcome.top_logprobs.push_back(alternative.logprob);
        outcome.texts.set(alternative.id, alternative.text);
    }
}

// The response as a client reads it: the serializer's bytes, parsed.
Json response(const std::string& model, const ScoreOutcome& outcome) {
    return Json::parse(serialize_score_response(model, outcome));
}

void test_response() {
    ScoreOutcome outcome;
    outcome.chat_template_applied = false;
    outcome.top_k                 = 2;
    outcome.prompt_tokens         = 7;
    add_position(outcome, 11, " Paris", -0.25F, {{11, " Paris", -0.25F}, {12, " Lyon", -3.5F}});
    const Json body = response("qwen", outcome);
    check(body["object"] == "score" && body["model"] == "qwen", "response identity");
    check(body["chat_template_applied"] == false, "the template choice is stated");
    check(body["enable_thinking"].is_null(), "no thinking switch without a template");
    check(body["top_k"] == 2 && body["max_top_k"] == infernix::kMaximumScoreTopTokens, "top_k and its bound");
    check(body["positions"].size() == 1, "one scored position per continuation token");
    const Json& position = body["positions"][0];
    check(position["token_id"] == 11 && position["token"] == " Paris", "the scored token");
    check(position["logprob"].get<double>() == -0.25, "the scored token's logprob");
    check(position["top_logprobs"].size() == 2, "top_logprobs width is top_k");
    check(position["top_logprobs"][0]["logprob"].get<double>() >=
              position["top_logprobs"][1]["logprob"].get<double>(),
          "top_logprobs descend");
    check(position["top_logprobs"][1]["token"] == " Lyon", "alternatives are detokenized");
    check(body["usage"]["prompt_tokens"] == 7 && body["usage"]["continuation_tokens"] == 1, "usage");
    check(!body.contains("hidden_states"), "no hidden states unless asked for");

    // Two layers of three values, layer-major as Engine::score_tokens returns them: one row per layer, each value as
    // the engine widened it from BF16.
    outcome.hidden_states       = {0.5F, -1.25F, 0.0078125F, 3.0F, -0.375F, 1024.0F};
    outcome.hidden_state_layers = 2;
    const Json hidden           = response("qwen", outcome)["hidden_states"];
    check(hidden.size() == 2 && hidden[0].size() == 3 && hidden[1].size() == 3, "one row per layer");
    check(hidden[0][2].get<double>() == 0.0078125 && hidden[1][0].get<double>() == 3.0 &&
              hidden[1][2].get<double>() == 1024.0,
          "rows in order, values exact");
    outcome.hidden_states.clear();
    outcome.hidden_state_layers = 0;

    outcome.chat_template_applied = true;
    outcome.enable_thinking       = false;
    const Json templated_body     = response("qwen", outcome);
    check(templated_body["chat_template_applied"] == true && templated_body["enable_thinking"] == false,
          "a templated score states its thinking switch");
    // --dynamic-ablation: ablation_gate only with a decision.
    check(!templated_body.contains("ablation_gate"), "no ablation_gate without a gate decision");
    outcome.ablation_gate = infernix::AblationGateDecision{.score = 1.5, .threshold = 2.0, .cut = false};
    const Json gate       = response("qwen", outcome)["ablation_gate"];
    check(gate["score"] == 1.5 && gate["threshold"] == 2.0 && gate["cut"] == false && gate["turn"].is_null(),
          "the gate decision's fields");
    outcome.ablation_gate->cut                  = true;
    outcome.ablation_gate->turn                 = 3;
    outcome.ablation_gate->cut_prefill_tokens   = 99;
    outcome.ablation_gate->stock_prefill_tokens = 40;
    const Json cut = response("qwen", outcome)["ablation_gate"];
    check(cut["turn"] == 3 && cut["cut_prefill_tokens"] == 99 && cut["stock_prefill_tokens"] == 40,
          "the turn that cut the request, and both passes' positions");
}

// ---- RX-308: the flat serializer's response content ----

const std::vector<std::string>& tricky_texts() {
    static const std::vector<std::string> texts = {
        " Paris", "", "say \"hi\"", "back\\slash", "tab\tnl\ncr\r", std::string("nul\0byte", 8), "\x01\x1f\x7f",
        "\xC3", "\x80", "\xE2\x82", "caf\xC3\xA9", "\xF0\x9F\x98\x80", "\xED\xA0\x80", "\xC0\xAF", "</script>",
        "\xEF\xBF\xBD", "a\xC3"
                        "b",
        "\xF4\x90\x80\x80", "snow\xE2\x98\x83man", "\xE2\x82\xAC"};
    return texts;
}

const std::vector<float>& tricky_floats() {
    static const std::vector<float> values = {
        -0.25F, -0.0F, 0.0F, 1.0F, -3.0F, 1e-30F, 3.4e38F, std::numeric_limits<float>::denorm_min(),
        -std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN(), 16777216.0F, 0.1F,
        -12.345678F, 1.17549435e-38F, 100000.0F, -7.0e-5F, 123456789.0F};
    return values;
}

// A flat outcome of `positions` positions over the tricky token set: repeated targets, alternatives that repeat
// within and across positions, every tricky float as a log-probability.
ScoreOutcome tricky_outcome(std::size_t positions, std::uint32_t top_k) {
    const auto& texts  = tricky_texts();
    const auto& floats = tricky_floats();
    ScoreOutcome outcome;
    outcome.top_k         = top_k;
    outcome.prompt_tokens = 9;
    for (std::size_t id = 0; id < texts.size(); ++id) { outcome.texts.set(static_cast<infernix::TokenId>(1000 + id), texts[id]); }
    for (std::size_t p = 0; p < positions; ++p) {
        outcome.target_ids.push_back(static_cast<infernix::TokenId>(1000 + (p * 3) % 5)); // ids 1000..1004 repeat
        outcome.logprobs.push_back(floats[p % floats.size()]);
        for (std::uint32_t k = 0; k < top_k; ++k) {
            outcome.top_ids.push_back(static_cast<infernix::TokenId>(1000 + (p * 7 + k * k) % texts.size()));
            outcome.top_logprobs.push_back(floats[(p + 5 * k + 1) % floats.size()]);
        }
    }
    return outcome;
}

// A string as a client reads it from the response: invalid UTF-8 replaced where it stands.
std::string read_back(const std::string& bytes) {
    return Json::parse(Json(bytes).dump(-1, ' ', false, Json::error_handler_t::replace)).get<std::string>();
}

// A float as the response holds it: its exact value, or null when it is not finite.
bool real_matches(const Json& value, float expected) {
    if (!std::isfinite(expected)) { return value.is_null(); }
    return value.is_number() && value.get<double>() == static_cast<double>(expected);
}

// Every field of the parsed response against the outcome it was written from.
void check_response_content(const std::string& model, const ScoreOutcome& outcome, const Json& body, const std::string& label) {
    const std::size_t positions = outcome.target_ids.size(), top_k = outcome.top_k;
    check(body["object"] == "score" && body["model"].get<std::string>() == read_back(model) &&
              body["chat_template_applied"] == outcome.chat_template_applied && body["top_k"] == top_k &&
              body["max_top_k"] == infernix::kMaximumScoreTopTokens,
          "response identity " + label);
    check(outcome.enable_thinking ? body["enable_thinking"] == *outcome.enable_thinking : body["enable_thinking"].is_null(),
          "the thinking switch " + label);
    check(body["usage"]["prompt_tokens"] == outcome.prompt_tokens && body["usage"]["continuation_tokens"] == positions,
          "usage " + label);
    check(body["positions"].is_array() && body["positions"].size() == positions, "one entry per target " + label);
    if (!body["positions"].is_array() || body["positions"].size() != positions) { return; }
    for (std::size_t i = 0; i < positions; ++i) {
        const Json& entry = body["positions"][i];
        check(entry["token_id"] == outcome.target_ids[i] &&
                  entry["token"].get<std::string>() == read_back(std::string(outcome.texts.at(outcome.target_ids[i]))) &&
                  real_matches(entry["logprob"], outcome.logprobs[i]),
              "target " + std::to_string(i) + " " + label);
        check(entry["top_logprobs"].size() == top_k, "alternatives per target " + label);
        if (entry["top_logprobs"].size() != top_k) { continue; }
        for (std::size_t k = 0; k < top_k; ++k) {
            const Json& alternative = entry["top_logprobs"][k];
            const std::size_t at    = i * top_k + k;
            check(alternative["token_id"] == outcome.top_ids[at] &&
                      alternative["token"].get<std::string>() == read_back(std::string(outcome.texts.at(outcome.top_ids[at]))) &&
                      real_matches(alternative["logprob"], outcome.top_logprobs[at]),
                  "alternative " + std::to_string(k) + " of target " + std::to_string(i) + " " + label);
        }
    }
    if (outcome.hidden_state_layers == 0) {
        check(!body.contains("hidden_states"), "no hidden states unless present " + label);
    } else {
        const std::size_t width = outcome.hidden_states.size() / outcome.hidden_state_layers;
        bool rows_match         = body["hidden_states"].is_array() && body["hidden_states"].size() == outcome.hidden_state_layers;
        for (std::size_t layer = 0; rows_match && layer < outcome.hidden_state_layers; ++layer) {
            const Json& row = body["hidden_states"][layer];
            rows_match      = row.is_array() && row.size() == width;
            for (std::size_t j = 0; rows_match && j < width; ++j) {
                rows_match = real_matches(row[j], outcome.hidden_states[layer * width + j]);
            }
        }
        check(rows_match, "hidden states, one row per layer " + label);
    }
    check(body.contains("ablation_gate") == outcome.ablation_gate.has_value(), "the gate decision's presence " + label);
    if (outcome.ablation_gate && body.contains("ablation_gate")) {
        const Json& gate = body["ablation_gate"];
        check(gate["cut"] == outcome.ablation_gate->cut && gate["threshold"] == outcome.ablation_gate->threshold &&
                  (std::isfinite(outcome.ablation_gate->score) ? gate["score"] == outcome.ablation_gate->score
                                                               : gate["score"].is_null()),
              "the gate decision's fields " + label);
    }
}

void test_serializer_bytes() {
    const std::string models[] = {"qwen", "we\"ird\\model\xC3", ""};
    for (const std::uint32_t top_k : {0U, 1U, 3U, 16U}) {
        for (const std::size_t positions : {std::size_t{1}, std::size_t{2}, std::size_t{37}}) {
            ScoreOutcome outcome = tricky_outcome(positions, top_k);
            for (int variant = 0; variant < 5; ++variant) {
                outcome.chat_template_applied = variant % 2 == 1;
                outcome.enable_thinking       = variant == 1 ? std::optional<bool>(true)
                                                : variant == 3 ? std::optional<bool>(false)
                                                               : std::nullopt;
                outcome.hidden_states.clear();
                outcome.hidden_state_layers = 0;
                outcome.ablation_gate.reset();
                if (variant >= 2) { // hidden layers: every tricky float, three layers of a width not a divisor of the data
                    for (std::size_t i = 0; i < 3 * 5; ++i) { outcome.hidden_states.push_back(tricky_floats()[i % tricky_floats().size()]); }
                    outcome.hidden_state_layers = 3;
                }
                if (variant == 3) {
                    outcome.ablation_gate = infernix::AblationGateDecision{.score = 1.5, .threshold = 2.0, .cut = false};
                } else if (variant == 4) {
                    outcome.ablation_gate = infernix::AblationGateDecision{
                        .score = std::numeric_limits<double>::quiet_NaN(), .threshold = 2.0, .cut = true,
                        .cut_prefill_tokens = 99, .stock_prefill_tokens = 40, .turn = 3};
                }
                for (const std::string& model : models) {
                    const std::string flat = serialize_score_response(model, outcome);
                    const std::string label = "(top_k " + std::to_string(top_k) + ", " + std::to_string(positions) +
                                              " positions, variant " + std::to_string(variant) + ")";
                    check(Json::accept(flat), "the serialization is valid JSON " + label);
                    if (Json::accept(flat)) { check_response_content(model, outcome, Json::parse(flat), label); }
                }
            }
        }
    }
    // The values a client reads: the invalid byte is replaced where it stands, escapes are kept, and a token named
    // twice reads the same string both times.
    ScoreOutcome outcome = tricky_outcome(5, 2);
    const Json body      = response("qwen", outcome);
    check(body["positions"].size() == 5, "one entry per target");
    for (std::size_t p = 0; p < 5; ++p) {
        const Json& entry = body["positions"][p];
        const std::string expected = Json(std::string(outcome.texts.at(outcome.target_ids[p])))
                                         .dump(-1, ' ', false, Json::error_handler_t::replace);
        check(entry["token"].get<std::string>() == Json::parse(expected).get<std::string>() &&
                  entry["token_id"] == outcome.target_ids[p],
              "a target's token string and id");
    }
    ScoreOutcome fragments;
    fragments.top_k = 1;
    fragments.target_ids = {7, 8};
    fragments.logprobs   = {-1.0F, -2.0F};
    fragments.top_ids    = {8, 7};
    fragments.top_logprobs = {-3.0F, -4.0F};
    fragments.texts.set(7, "\xC3");
    fragments.texts.set(8, "ok\xE2\x82");
    const Json replaced = response("m", fragments);
    check(replaced["positions"][0]["token"] == "\xEF\xBF\xBD" && replaced["positions"][1]["token"] == "ok\xEF\xBF\xBD" &&
              replaced["positions"][0]["top_logprobs"][0]["token"] == "ok\xEF\xBF\xBD" &&
              replaced["positions"][1]["top_logprobs"][0]["token"] == "\xEF\xBF\xBD",
          "a lone lead byte and a truncated sequence read as U+FFFD, the same for a target and an alternative");
    check(replaced["positions"][0]["top_logprobs"][0]["logprob"].get<double>() == -3.0 &&
              replaced["positions"][1]["top_logprobs"][0]["token_id"] == 7,
          "the alternatives keep their own ids and values");
}

void test_token_texts_and_shape() {
    ScoreTokenTexts texts;
    check(texts.size() == 0 && !texts.contains(5), "no tokens at first");
    texts.set(5, "five");
    texts.set(6, "");
    texts.set(5, "FIVE!");
    check(texts.size() == 2 && texts.at(5) == "FIVE!" && texts.at(6).empty() && texts.contains(6),
          "a token added again takes the new bytes");
    bool refused = false;
    try {
        (void)texts.at(99);
    } catch (const std::out_of_range&) { refused = true; }
    check(refused, "a token with no bytes is refused, not read as empty");

    ScoreOutcome outcome = tricky_outcome(3, 2);
    outcome.top_ids.pop_back();
    bool mismatched = false;
    try {
        (void)serialize_score_response("m", outcome);
    } catch (const std::logic_error&) { mismatched = true; }
    check(mismatched, "arrays that do not match the position count and top_k are refused");
    ScoreOutcome unnamed = tricky_outcome(2, 1);
    unnamed.top_ids[0]   = 424242; // no bytes were stored for it
    bool unnamed_refused = false;
    try {
        (void)serialize_score_response("m", unnamed);
    } catch (const std::out_of_range&) { unnamed_refused = true; }
    check(unnamed_refused, "an alternative the dictionary does not hold is refused");
}

// ---- RX-306: sizing and cursor of ScoreResult::logits ----

// The host side of one Program's logits copies over a fake device: the result sized once, one copy per selected column,
// BF16 widened after the tile.
struct LogitsHostRun {
    std::vector<float> words;
    std::size_t copies = 0;
    bool cursor_ok = true; // the cursor stood where the result ended at every column
};

std::uint32_t device_word(std::size_t position, std::size_t v) {
    std::uint64_t x = (position + 1) * 0x9E3779B97F4A7C15ULL ^ (v + 1) * 0xC2B2AE3D27D4EB4FULL;
    x ^= x >> 29;
    return static_cast<std::uint32_t>(x * 0xBF58476D1CE4E5B9ULL >> 32);
}

LogitsHostRun simulate_logits(const std::vector<std::uint32_t>& positions, std::size_t vocab, std::size_t scored,
                              std::size_t tile, bool bf16) {
    // The fake device: the tile's columns of FP32 words, or of BF16 halves.
    std::vector<std::uint32_t> device_fp32(bf16 ? 0 : tile * vocab);
    std::vector<std::uint16_t> device_bf16(bf16 ? tile * vocab : 0);
    LogitsHostRun run;
    infernix::models::ScoreLogitsCursor cursor(positions);
    std::vector<infernix::models::ScoreLogitsRun> runs;
    std::vector<std::pair<std::size_t, std::vector<std::uint16_t>>> columns;
    if (!positions.empty()) { run.words.reserve(infernix::models::score_logits_words(positions.size(), vocab)); }
    for (std::size_t done = 0; done < scored; done += tile) {
        const std::size_t count = std::min(tile, scored - done);
        for (std::size_t c = 0; c < count; ++c) {
            if (!std::binary_search(positions.begin(), positions.end(), static_cast<std::uint32_t>(done + c))) { continue; }
            for (std::size_t v = 0; v < vocab; ++v) { // only the selected columns hold data the check reads
                if (bf16) {
                    device_bf16[c * vocab + v] = static_cast<std::uint16_t>(device_word(done + c, v));
                } else {
                    device_fp32[c * vocab + v] = device_word(done + c, v);
                }
            }
        }
        columns.clear();
        cursor.tile(done, count, runs);
        for (const auto& r : runs) {
            const std::size_t base = r.row * vocab;
            if (run.words.size() != base) { run.cursor_ok = false; }
            run.words.resize(base + vocab);
            ++run.copies;
            if (!bf16) {
                std::memcpy(run.words.data() + base, device_fp32.data() + r.column * vocab, vocab * 4);
            } else {
                columns.emplace_back(base, std::vector<std::uint16_t>(vocab));
                std::memcpy(columns.back().second.data(), device_bf16.data() + r.column * vocab, vocab * 2);
            }
        }
        for (const auto& [base, raw] : columns) {
            for (std::size_t v = 0; v < vocab; ++v) {
                const std::uint32_t bits = std::uint32_t{raw[v]} << 16U;
                std::memcpy(run.words.data() + base + v, &bits, sizeof(bits));
            }
        }
    }
    return run;
}

// The selected rows built straight from the fake device's words: the oracle.
std::vector<float> logits_oracle(const std::vector<std::uint32_t>& positions, std::size_t vocab, bool bf16) {
    std::vector<float> words;
    for (const std::uint32_t position : positions) {
        for (std::size_t v = 0; v < vocab; ++v) {
            const std::uint32_t word = bf16 ? std::uint32_t{static_cast<std::uint16_t>(device_word(position, v))} << 16U
                                            : device_word(position, v);
            float value;
            std::memcpy(&value, &word, sizeof(value));
            words.push_back(value);
        }
    }
    return words;
}

void test_logits_cursor() {
    using namespace infernix::models;
    check(score_logits_words(0, 248320) == 0 && score_logits_words(64, 248320) == 15892480, "sized rows x vocabulary");
    bool overflow = false;
    try {
        (void)score_logits_words(std::numeric_limits<std::size_t>::max() / 2, 16);
    } catch (const std::length_error&) { overflow = true; }
    check(overflow, "a size past the address space is refused, not wrapped");

    // Sparse and adjacent selections across tile edges (tiles of 64 over 201 scored positions).
    const std::vector<std::uint32_t> positions = {0, 1, 2, 5, 63, 64, 65, 200};
    ScoreLogitsCursor cursor(positions);
    std::vector<ScoreLogitsRun> runs;
    std::vector<std::size_t> counts;
    for (std::size_t done = 0; done < 201; done += 64) {
        cursor.tile(done, std::min<std::size_t>(64, 201 - done), runs);
        counts.push_back(runs.size());
        for (const auto& r : runs) {
            check(r.count == 1 && r.row < positions.size() && positions[r.row] == done + r.column,
                  "a run names its column and row");
        }
    }
    check(cursor.taken() == positions.size(), "every selected row is taken once");
    check(counts == std::vector<std::size_t>{5, 2, 0, 1}, "one run per selected column of each tile");
    std::vector<ScoreLogitsRun> none;
    ScoreLogitsCursor empty(std::span<const std::uint32_t>{});
    empty.tile(0, 64, none);
    check(none.empty() && empty.taken() == 0, "no selection, no runs");
    bool order = false;
    const std::vector<std::uint32_t> behind = {3};
    ScoreLogitsCursor late(behind);
    try {
        late.tile(5, 4, none);
    } catch (const std::logic_error&) { order = true; }
    check(order, "a position behind its tile is refused");

    // Exact FP32 words on a small vocabulary, FP32 and BF16, each selected row in its own place.
    for (const bool bf16 : {false, true}) {
        const auto oracle       = logits_oracle(positions, 33, bf16);
        const LogitsHostRun run = simulate_logits(positions, 33, 201, 64, bf16);
        check(run.cursor_ok, "the cursor stands where the result ends at every column");
        check(run.copies == positions.size(), "one copy per selected column");
        check(run.words.size() == oracle.size() &&
                  std::memcmp(run.words.data(), oracle.data(), oracle.size() * sizeof(float)) == 0,
              std::string("the result's words are the device's, exactly (") + (bf16 ? "BF16" : "FP32") + ")");
    }
    // The zero-selection path reserves nothing for the field.
    const LogitsHostRun unselected = simulate_logits({}, 33, 201, 64, true);
    check(unselected.words.empty() && unselected.words.capacity() == 0, "no selection allocates nothing");
}

// DR-613: the host normalizer against an FP64 oracle that keeps the tail in the log domain. A token ahead of the rest
// by 50 nats: the others hold 999 e^-50 ~ 1.9e-19 of the mass, below FP64's half ulp of 1, so log(1 + rest) gave 0
// for it; its log-probability is -1.9e-19, a normal FP32 value.
// The rows' numbers are those of one thread working through them in order, whatever the threads and the tiles: ties, masked entries,
// near-certain tokens, candidates and captured rows. A failed row is reported by the first of them, and nothing of it is left for the
// next window.
void test_score_rows() {
    using infernix::models::ScoreRows;
    constexpr std::size_t kVocabulary = 5003, kRows = 3 * ScoreRows::kTileRows + 7;
    std::mt19937 random(321);
    std::normal_distribution<float> normal(0.0F, 4.0F);
    std::vector<float> logits(kRows * kVocabulary);
    std::vector<infernix::TokenId> targets(kRows);
    infernix::ScoreOptions options;
    options.top_k                   = 9;
    options.candidates_per_position = 3;
    options.logits_positions        = {0, 31, 32, static_cast<std::uint32_t>(kRows - 1)};
    for (std::size_t r = 0; r < kRows; ++r) {
        float* const row = logits.data() + r * kVocabulary;
        for (std::size_t i = 0; i < kVocabulary; ++i) { row[i] = r % 5 == 1 ? std::round(normal(random)) : normal(random); }
        if (r % 7 == 2) { row[r] = 90.0F; }
        if (r % 3 == 0) { std::fill(row + 100, row + 4000, -std::numeric_limits<float>::infinity()); }
        targets[r] = static_cast<infernix::TokenId>(r % 7 == 2 ? r : 4000 + r);
        for (int c = 0; c < 3; ++c) { options.candidates.push_back(static_cast<infernix::TokenId>(random() % kVocabulary)); }
    }
    infernix::ScoreResult want;
    for (std::size_t r = 0; r < kRows; ++r) {
        const std::span<const float> row(logits.data() + r * kVocabulary, kVocabulary);
        const auto norm = infernix::models::log_normalizer(row);
        want.logprobs.push_back(static_cast<float>(norm.logprob(row[static_cast<std::size_t>(targets[r])])));
        std::vector<infernix::TokenId> ids(kVocabulary);
        for (std::size_t i = 0; i < kVocabulary; ++i) { ids[i] = static_cast<infernix::TokenId>(i); }
        std::stable_sort(ids.begin(), ids.end(), [&](auto a, auto b) { return row[static_cast<std::size_t>(a)] > row[static_cast<std::size_t>(b)]; });
        for (std::uint32_t k = 0; k < options.top_k; ++k) {
            want.top_ids.push_back(ids[k]);
            want.top_logprobs.push_back(static_cast<float>(norm.logprob(row[static_cast<std::size_t>(ids[k])])));
        }
        for (std::uint32_t c = 0; c < 3; ++c) {
            want.candidate_logprobs.push_back(static_cast<float>(norm.logprob(row[static_cast<std::size_t>(options.candidates[3 * r + c])])));
        }
        if (std::find(options.logits_positions.begin(), options.logits_positions.end(), r) != options.logits_positions.end()) {
            want.logits.insert(want.logits.end(), row.begin(), row.end());
        }
    }
    const auto same = [](const std::vector<float>& a, const std::vector<float>& b) {
        return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
    };
    const auto run = [&](ScoreRows& rows, infernix::ScoreResult& out) {
        for (std::size_t at = 0; at < kRows;) { // the head's slices end anywhere
            const std::size_t count = std::min<std::size_t>({ScoreRows::kTileRows, kRows - at, at == 0 ? 5 : ScoreRows::kTileRows});
            std::copy_n(logits.data() + at * kVocabulary, count * kVocabulary, rows.next());
            rows.start(static_cast<std::uint32_t>(at), std::span(targets).subspan(at, count), options, out);
            at += count;
        }
        rows.take(out);
    };
    for (const unsigned threads : {1U, 2U, 7U}) {
        std::vector<float> memory(2 * ScoreRows::kTileRows * kVocabulary);
        ScoreRows rows("scoring", memory.data(), kVocabulary, threads);
        // Cancel a full in-flight tile. Once drop returns, its borrowed targets,
        // options and both halves of the buffer may immediately go away or be reused.
        infernix::ScoreResult cancelled;
        {
            const auto borrowed = options;
            const auto ids = targets;
            std::copy_n(logits.data(), ScoreRows::kTileRows * kVocabulary, rows.next());
            rows.start(0, std::span(ids).first(ScoreRows::kTileRows), borrowed, cancelled);
            rows.drop();
        }
        std::fill(memory.begin(), memory.end(), std::numeric_limits<float>::quiet_NaN());
        rows.take(cancelled);
        check(cancelled.logprobs.empty() && cancelled.logits.empty(), "score rows: a dropped tile was published");
        for (int window = 0; window < 2; ++window) {
            infernix::ScoreResult got;
            run(rows, got);
            check(same(got.logprobs, want.logprobs) && got.top_ids == want.top_ids && same(got.top_logprobs, want.top_logprobs) &&
                      same(got.candidate_logprobs, want.candidate_logprobs) && same(got.logits, want.logits),
                  "score rows: " + std::to_string(threads) + " threads, window " + std::to_string(window));
            rows.drop();
        }
        // A row that no window may score, then a whole window on the same threads.
        const std::size_t bad = (40 + threads) * kVocabulary;
        const float kept      = logits[bad];
        logits[bad]           = std::numeric_limits<float>::quiet_NaN();
        std::string error;
        infernix::ScoreResult half;
        try {
            run(rows, half);
        } catch (const std::runtime_error& failed) { error = failed.what(); }
        logits[bad] = kept;
        check(error == "scoring: the model produced a non-finite logit", "score rows: a NaN gave \"" + error + "\"");
        rows.drop();
        infernix::ScoreResult again;
        run(rows, again);
        check(same(again.logprobs, want.logprobs) && same(again.logits, want.logits), "score rows: the window after a failed one");
    }
}

void test_log_normalizer() {
    using infernix::models::log_normalizer;
    std::vector<float> row(1000, 0.0F);
    row[7]                      = 50.0F;
    const auto norm             = log_normalizer(row);
    const double rest           = 999.0 * std::exp(-50.0);
    const auto winner           = static_cast<float>(norm.logprob(row[7]));
    const auto expected_winner  = static_cast<float>(-rest);
    check(winner != 0.0F && std::fabs(winner - expected_winner) <= 1e-6F * std::fabs(expected_winner),
          "a near-certain token keeps its tiny log-probability (" + std::to_string(winner) + ")");
    check(std::fabs(norm.logprob(row[0]) - (-50.0 - rest)) <= 1e-12, "another token's log-probability is exact");
    // Ties: one occurrence of the maximum is the 1, the other joins the rest.
    const std::vector<float> tie{3.0F, 3.0F};
    check(std::fabs(log_normalizer(tie).logprob(3.0F) - std::log(0.5)) <= 1e-15, "two equal maxima share the mass");
    // Masked rows add nothing.
    const std::vector<float> masked{-std::numeric_limits<float>::infinity(), 1.0F};
    check(log_normalizer(masked).logprob(1.0F) == 0.0, "a lone unmasked token is certain");
}

} // namespace

int main() {
    test_log_normalizer();
    test_score_rows();
    test_parse();
    test_refusals();
    test_response();
    test_serializer_bytes();
    test_token_texts_and_shape();
    test_logits_cursor();
    if (failures != 0) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "score schema: all checks passed\n";
    return 0;
}
