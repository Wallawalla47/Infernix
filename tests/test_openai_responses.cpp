// Host-only contract tests for the OpenAI Responses adapter. These tests keep request parsing,
// previous_response_id state reconstruction, output encoding, and SSE sequencing independent of
// an Engine instance.

#include "serve/generation_service.h"
#include "serve/openai_responses.h"
#include "serve/server_tools.h"
#include "serve/translate.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <functional>
#include <iostream>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace {

using Json = infernix::serve::RequestJson;
using namespace infernix::serve;

constexpr char kReasoningSummaryPlaceholder[] =
    "Reasoning summary is not supported. (Infernix: OpenAI Responses API)";

int check(bool condition, const std::string& message) {
    if (condition) { return 0; }
    std::cerr << "FAIL: " << message << '\n';
    return 1;
}

// RequestJson is an ordered_json, whose object equality compares key pairs in insertion
// order. The response encoder serialises with plain nlohmann::json (sorted keys), so the
// wire order of a field is not a contract; compare objects by key set instead.
bool json_unordered_eq(const Json& a, const Json& b) {
    if (a.is_object() && b.is_object()) {
        if (a.size() != b.size()) { return false; }
        for (const auto& [key, value] : a.items()) {
            const auto found = b.find(key);
            if (found == b.end() || !json_unordered_eq(value, *found)) { return false; }
        }
        return true;
    }
    if (a.is_array() && b.is_array()) {
        if (a.size() != b.size()) { return false; }
        for (std::size_t index = 0; index < a.size(); ++index) {
            if (!json_unordered_eq(a[index], b[index])) { return false; }
        }
        return true;
    }
    return a == b;
}

RequestLimits limits() {
    RequestLimits value;
    value.default_max_tokens = 256;
    return value;
}

std::string api_code(const std::function<void()>& action) {
    try {
        action();
    } catch (const ApiException& exception) { return exception.error().code; } catch (...) {
        return "wrong_exception";
    }
    return {};
}

ApiError api_error(const std::function<void()>& action) {
    try {
        action();
    } catch (const ApiException& exception) { return exception.error(); } catch (...) {
        return ApiError{.status = 0, .message = "wrong exception"};
    }
    return ApiError{.status = 0, .message = "no exception"};
}

Json parse_event(const std::string& wire) {
    const std::size_t newline = wire.find('\n');
    if (!wire.starts_with("event: ") || newline == std::string::npos || !wire.ends_with("\n\n")) {
        throw std::runtime_error("invalid SSE framing");
    }
    const std::string type   = wire.substr(7, newline - 7);
    const std::string prefix = "data: ";
    if (wire.compare(newline + 1, prefix.size(), prefix) != 0) {
        throw std::runtime_error("missing SSE data field");
    }
    const std::size_t begin = newline + 1 + prefix.size();
    Json payload            = Json::parse(wire.substr(begin, wire.size() - begin - 2));
    if (payload.at("type") != type) { throw std::runtime_error("SSE type mismatch"); }
    return payload;
}

ChatTurn text_turn(infernix::ChatRole role, std::string text) {
    ChatTurn turn;
    turn.role = role;
    ContentPart part;
    part.kind     = ContentKind::Text;
    part.type_raw = role == infernix::ChatRole::Assistant ? "output_text" : "input_text";
    part.text     = std::move(text);
    turn.content.push_back(std::move(part));
    return turn;
}

ChatTurn call_turn(std::initializer_list<std::pair<const char*, const char*>> calls) {
    ChatTurn turn;
    turn.role = infernix::ChatRole::Assistant;
    for (const auto& [id, name] : calls) {
        turn.tool_calls.push_back(
            ToolCall{.id = id, .name = name, .arguments_json = R"({"value":1})"});
    }
    return turn;
}

StoredOpenAIResponse stored_parent(OpenAIResponseContext context) {
    StoredOpenAIResponse record;
    record.id                = "resp_parent";
    record.response          = Json{{"id", record.id}, {"object", "response"}};
    record.context           = std::move(context);
    record.preserve_thinking = true;
    return record;
}

GenerationOutcome sample_outcome() {
    GenerationOutcome outcome;
    outcome.text                            = "answer";
    outcome.reasoning                       = "thought";
    outcome.prompt_tokens                   = 11;
    outcome.completion_tokens               = 7;
    outcome.reasoning_tokens                = 3;
    outcome.finish_reason                   = infernix::FinishReason::StopToken;
    outcome.reused_prompt_tokens            = 4;
    return outcome;
}

int test_basic_request_and_resolution() {
    const Json body = {{"model", "qwen3.6-27b"},
                       {"input", "hello"},
                       {"instructions", "be concise"},
                       {"max_output_tokens", 64},
                       {"temperature", 0.3},
                       {"top_p", 0.8},
                       {"reasoning", Json{{"effort", "medium"}}},
                       {"metadata", Json{{"trace", "abc"}}}};
    const OpenAIResponsesCreateRequest request =
        parse_openai_responses_create_request(body, limits());

    int failures = 0;
    failures += check(request.prompt.model == "qwen3.6-27b", "model parsed");
    failures += check(request.prompt.input_turns.size() == 1 &&
                          request.prompt.input_turns[0].role == infernix::ChatRole::User &&
                          request.prompt.input_turns[0].content[0].text == "hello",
                      "string input normalized to a user turn");
    failures +=
        check(request.prompt.input_items.size() == 1 &&
                  request.prompt.input_items[0].at("type") == "message" &&
                  request.prompt.input_items[0].at("content")[0].at("type") == "input_text" &&
                  request.prompt.input_items[0].contains("id"),
              "canonical input Item built");
    failures += check(request.prompt.instructions && *request.prompt.instructions == "be concise",
                      "instructions retained outside current input state");
    failures += check(request.requested_max_output_tokens == 64 &&
                          request.prompt.generation.max_tokens == 64,
                      "explicit output budget reaches generation request");
    failures +=
        check(request.prompt.generation.reasoning_effort == RequestedReasoningEffort::Medium,
              "reasoning effort parsed");
    failures += check(request.store && !request.stream && request.parallel_tool_calls,
                      "Responses defaults applied");

    OpenAIResponsesStore store(8, 1ULL << 20);
    const OpenAIResponsesResolvedPrompt resolved =
        resolve_openai_responses_prompt(request.prompt, store);
    failures += check(resolved.generation.messages.size() == 2 &&
                          resolved.generation.messages[0].role == infernix::ChatRole::Developer &&
                          resolved.generation.messages[0].content[0].text == "be concise" &&
                          resolved.generation.messages[1].content[0].text == "hello",
                      "instructions and current input composed in model order");
    return failures;
}

int test_budgets_and_nonsemantic_hints() {
    const Json base = {{"model", "m"}, {"input", "hello"}};
    int failures    = 0;

    const OpenAIResponsesCreateRequest omitted =
        parse_openai_responses_create_request(base, limits());
    failures +=
        check(!omitted.requested_max_output_tokens && omitted.prompt.generation.max_tokens == 256,
              "omitted output budget uses the server default without changing its echo");
    for (const int budget : {0, 1, 15}) {
        Json body                 = base;
        body["max_output_tokens"] = budget;
        const OpenAIResponsesCreateRequest parsed =
            parse_openai_responses_create_request(body, limits());
        failures += check(parsed.requested_max_output_tokens == budget &&
                              parsed.prompt.generation.max_tokens == budget,
                          "non-negative output budget accepted");
    }
    Json unlimited                 = base;
    unlimited["max_output_tokens"] = -1;
    const OpenAIResponsesCreateRequest open =
        parse_openai_responses_create_request(unlimited, limits());
    failures += check(!open.requested_max_output_tokens && open.prompt.generation.max_tokens == 256,
                      "max_output_tokens -1 takes the omitted-budget path");
    unlimited["max_output_tokens"] = -2;
    failures += check(api_error([&] {
                          (void)parse_openai_responses_create_request(unlimited, limits());
                      }).param == "max_output_tokens",
                      "max_output_tokens below -1 rejected");

    // loop_passes (a loop adapter's per-request depth): 1 to 8 reaches the Engine, absent or null leaves the server's.
    Json looped = base;
    failures += check(!parse_openai_responses_create_request(looped, limits()).prompt.generation.loop_passes,
                      "no loop_passes leaves the server's depth");
    looped["loop_passes"] = 3;
    failures += check(parse_openai_responses_create_request(looped, limits()).prompt.generation.loop_passes == 3u,
                      "loop_passes 3 did not reach the Engine");
    looped["loop_passes"] = nullptr;
    failures += check(!parse_openai_responses_create_request(looped, limits()).prompt.generation.loop_passes,
                      "a null loop_passes is not neutral");
    for (const Json& bad : {Json(0), Json(9), Json("2")}) {
        looped["loop_passes"] = bad;
        failures += check(api_error([&] { (void)parse_openai_responses_create_request(looped, limits()); }).param ==
                              "loop_passes",
                          "loop_passes " + bad.dump() + " was accepted");
    }

    Json hints = base;
    hints.update({{"background", false},
                  {"client_metadata", Json{{"session_id", "session-1"}, {"trace", Json::array()}}},
                  {"include", Json::array()},
                  {"max_tool_calls", 0},
                  {"prompt_cache_key", "stable-prefix"},
                  {"prompt_cache_retention", "24h"},
                  {"prompt_cache_options",
                   Json{{"mode", "explicit"}, {"ttl", "30m"}, {"future_hint", true}}},
                  {"safety_identifier", "local-user"},
                  {"service_tier", "auto"},
                  {"stream_options", Json{{"include_obfuscation", false}}},
                  {"text", Json{{"format", Json{{"type", "text"}}}, {"verbosity", "medium"}}},
                  {"top_logprobs", 0},
                  {"truncation", "disabled"},
                  {"user", "legacy-user"}});
    const OpenAIResponsesCreateRequest accepted =
        parse_openai_responses_create_request(hints, limits());
    failures += check(accepted.max_tool_calls == 0,
                      "typed nonsemantic hints are accepted without changing generation");

    hints["client_metadata"] = nullptr;
    failures += check(parse_openai_responses_create_request(hints, limits()).prompt.model == "m",
                      "null client_metadata is neutral");
    return failures;
}

// The per-request thinking budget names Chat Completions accepts reach Responses too.
int test_thinking_budget_request() {
    int failures                     = 0;
    Json body                        = {{"model", "m"}, {"input", "hello"}, {"reasoning_budget_tokens", 4096}};
    const GenerationRequest budgeted = parse_openai_responses_create_request(body, limits()).prompt.generation;
    failures += check(budgeted.thinking_budget == 4096u, "Responses ignored reasoning_budget_tokens");
    body.erase("reasoning_budget_tokens");
    body["thinking_token_budget"]    = 0;
    const GenerationRequest disabled = parse_openai_responses_create_request(body, limits()).prompt.generation;
    failures += check(disabled.enable_thinking == false && !disabled.thinking_budget,
                      "Responses thinking_token_budget 0 did not disable thinking");
    return failures;
}

int test_reasoning_encrypted_content_request() {
    const Json base = {{"model", "m"}, {"input", "hello"}};
    int failures    = 0;

    Json body       = base;
    body["include"] = Json::array({"reasoning.encrypted_content"});
    const OpenAIResponsesCreateRequest requested =
        parse_openai_responses_create_request(body, limits());
    failures += check(requested.include_reasoning_encrypted_content &&
                          requested.prompt.input_turns.size() == 1 &&
                          requested.prompt.input_turns[0].content[0].text == "hello",
                      "reasoning encrypted content is retained without changing prompt input");

    body["include"] = Json::array();
    failures += check(!parse_openai_responses_create_request(body, limits())
                           .include_reasoning_encrypted_content,
                      "empty include retains the omitted behavior");

    // Nullable, like the other optional fields (audit 2026-11-18 F-19).
    body["include"] = nullptr;
    bool null_accepted = false;
    try {
        null_accepted = !parse_openai_responses_create_request(body, limits()).include_reasoning_encrypted_content;
    } catch (const std::exception&) {}
    failures += check(null_accepted, "include null was refused instead of read as omitted");

    body["include"] = Json::array({"reasoning.encrypted_content",
                                    "reasoning.encrypted_content"});
    failures += check(parse_openai_responses_create_request(body, limits())
                          .include_reasoning_encrypted_content,
                      "duplicate supported include entries are idempotent");

    body["include"] = Json::array({"message.output_text.logprobs"});
    const ApiError unsupported =
        api_error([&] { (void)parse_openai_responses_create_request(body, limits()); });
    failures += check(unsupported.status == 400 && unsupported.param == "include" &&
                          unsupported.code == "include_not_supported",
                      "unsupported additional output fields fail precisely");

    body["include"] = Json::array({true});
    const ApiError invalid_entry =
        api_error([&] { (void)parse_openai_responses_create_request(body, limits()); });
    failures += check(invalid_entry.status == 400 && invalid_entry.param == "include" &&
                          invalid_entry.message == "include entries must be strings",
                      "include rejects non-string entries");

    body["include"] = "reasoning.encrypted_content";
    const ApiError invalid_shape =
        api_error([&] { (void)parse_openai_responses_create_request(body, limits()); });
    failures += check(invalid_shape.status == 400 && invalid_shape.param == "include" &&
                          invalid_shape.message == "include must be an array",
                      "include rejects a non-array value");
    return failures;
}

int test_typed_items_and_cache_markers() {
    const Json body = {
        {"model", "m"},
        {"input",
         Json::array(
             {Json{{"id", "rs_1"},
                   {"type", "reasoning"},
                   {"summary", Json::array()},
                   {"content",
                    Json::array({Json{{"type", "reasoning_text"}, {"text", "use tools"}}})}},
              Json{{"id", "fc_1"},
                   {"type", "function_call"},
                   {"call_id", "call_1"},
                   {"name", "weather"},
                   {"arguments", R"({"city":"Paris"})"}},
              Json{{"id", "fco_1"},
                   {"type", "function_call_output"},
                   {"call_id", "call_1"},
                   {"output",
                    Json::array({Json{{"type", "input_text"},
                                      {"text", "20C"},
                                      {"prompt_cache_breakpoint", Json{{"mode", "explicit"}}}},
                                 Json{{"type", "input_image"},
                                      {"image_url", "data:image/png;base64,AA=="},
                                      {"detail", "auto"}}})}},
              Json{{"id", "msg_refusal"},
                   {"type", "message"},
                   {"role", "assistant"},
                   {"status", "incomplete"},
                   {"phase", "commentary"},
                   {"content",
                    Json::array({Json{{"type", "refusal"}, {"refusal", "cannot answer that"}}})}},
              Json{{"id", "msg_1"},
                   {"type", "message"},
                   {"role", "user"},
                   {"content", Json::array({Json{
                                   {"type", "input_text"},
                                   {"text", "describe"},
                                   {"prompt_cache_breakpoint", Json{{"mode", "explicit"}}}}})}}})}};

    const OpenAIResponsesCreateRequest request =
        parse_openai_responses_create_request(body, limits());
    int failures = 0;
    failures += check(request.prompt.input_turns.size() == 4 &&
                          request.prompt.input_turns[0].role == infernix::ChatRole::Assistant &&
                          request.prompt.input_turns[0].reasoning_content == "use tools" &&
                          request.prompt.input_turns[0].tool_calls.size() == 1,
                      "reasoning and function call form one assistant turn");
    failures += check(request.prompt.input_turns[1].role == infernix::ChatRole::Tool &&
                          request.prompt.input_turns[1].content.size() == 2 &&
                          request.prompt.input_turns[1].content[0].cache_boundary_after &&
                          request.prompt.input_turns[1].content[0].cache_boundary_after->kind ==
                              infernix::PromptCacheMarkerKind::SharedStablePrefix &&
                          request.prompt.input_turns[1].content[1].kind == ContentKind::Image,
                      "typed multimodal tool output and explicit cache marker preserved");
    failures += check(request.prompt.input_turns[2].role == infernix::ChatRole::Assistant &&
                          request.prompt.input_turns[2].content[0].text == "cannot answer that" &&
                          request.prompt.input_items[3].at("status") == "incomplete" &&
                          request.prompt.input_items[3].at("phase") == "commentary",
                      "refusal text and harmless assistant metadata are accepted");
    failures += check(request.prompt.input_turns[3].content[0].cache_boundary_after &&
                          request.prompt.input_turns[3].content[0].cache_boundary_after->kind ==
                              infernix::PromptCacheMarkerKind::SharedStablePrefix,
                      "message cache marker preserved");
    {
        Json detail                               = body;
        detail["input"][2]["output"][1]["detail"] = "high";
        failures += check(parse_openai_responses_create_request(detail, limits())
                                  .prompt.input_turns[1]
                                  .content[1]
                                  .kind == ContentKind::Image,
                          "input_image detail 'high' takes the native preprocessing, as 'auto'");
        failures += check(parse_openai_responses_create_request(detail, limits())
                                  .prompt.input_turns[1]
                                  .content[1]
                                  .image_max_long_side == 0,
                          "input_image detail 'high' keeps the native geometry");
        for (const auto& [value, long_side] : std::vector<std::pair<const char*, std::uint32_t>>{
                 {"low", 512U}, {"auto", 0U}}) {
            detail["input"][2]["output"][1]["detail"] = value;
            failures += check(parse_openai_responses_create_request(detail, limits())
                                      .prompt.input_turns[1]
                                      .content[1]
                                      .image_max_long_side == long_side,
                              std::string("input_image detail '") + value +
                                  "' is accepted with long side " + std::to_string(long_side));
        }
        detail["input"][2]["output"][1]["detail"] = "original";
        failures += check(api_error([&] {
                              (void)parse_openai_responses_create_request(detail, limits());
                          }).code == "image_detail_not_supported",
                          "input_image detail 'original' refused");
    }

    OpenAIResponsesStore store(8, 1ULL << 20);
    const OpenAIResponsesResolvedPrompt resolved =
        resolve_openai_responses_prompt(request.prompt, store);
    failures += check(resolved.generation.messages.size() == 4 &&
                          resolved.generation.messages[1].tool_call_id == "call_1",
                      "typed Items survive call-graph normalization");
    const infernix::PromptInput translated = to_prompt_input(
        resolved.generation, ResolvedPromptSemantics{}, [](const ContentPart& part) {
            infernix::OwnedMedia media;
            media.kind  = part.kind == ContentKind::Image ? infernix::MediaKind::Image
                                                          : infernix::MediaKind::Video;
            media.bytes = {1};
            return media;
        });
    failures += check(translated.context_cache.markers.size() == 2 &&
                          translated.context_cache.markers[0].kind ==
                              infernix::PromptCacheMarkerKind::SharedStablePrefix &&
                          translated.context_cache.markers[0].location ==
                              infernix::PromptCacheMarkerLocation::MessagePartBoundary &&
                          translated.context_cache.markers[1].kind ==
                              infernix::PromptCacheMarkerKind::SharedStablePrefix,
                      "Responses breakpoints become shared Engine part boundaries");
    return failures;
}

// IC-117: an input Item may name one that a stored response holds; it is read as if it had been sent.
int test_item_references() {
    OpenAIResponsesStore store(8, 1ULL << 20);
    infernix::serve::StoredOpenAIResponse kept;
    kept.id          = "resp_kept";
    kept.response    = nlohmann::json{{"id", "resp_kept"},
                                      {"output", nlohmann::json::array({{{"id", "fc_1"}, {"type", "function_call"}, {"call_id", "call_1"},
                                                                         {"name", "look"}, {"arguments", "{}"}, {"status", "completed"}}})}};
    kept.input_items = {{{"id", "msg_1"}, {"type", "message"}, {"role", "user"}, {"content", "What is there?"}}};
    store.put(std::move(kept));
    const Json tools = Json::array({Json{{"type", "function"}, {"name", "look"}, {"parameters", Json{{"type", "object"}}}}});
    const Json result{{"type", "function_call_output"}, {"call_id", "call_1"}, {"output", "a door"}};
    Json body{{"model", "m"}, {"tools", tools},
              {"input", Json::array({Json{{"type", "item_reference"}, {"id", "msg_1"}}, Json{{"type", "item_reference"}, {"id", "fc_1"}}, result})}};
    infernix::serve::resolve_item_references(body, store);
    const auto request  = parse_openai_responses_create_request(body, limits());
    const auto resolved = resolve_openai_responses_prompt(request.prompt, store);
    int failures        = 0;
    failures += check(resolved.generation.messages.size() == 3 && resolved.generation.messages[1].tool_calls.size() == 1 &&
                          resolved.generation.messages[2].tool_call_id == "call_1",
                      "the Items that references name were not read");
    // The same client id can be present in two responses. Fetching one only refreshes its eviction priority.
    OpenAIResponsesStore repeated(2, 1ULL << 20);
    const auto publish = [&](const std::string& id, const std::string& item) {
        infernix::serve::StoredOpenAIResponse r;
        r.id = id;
        r.response = nlohmann::json{{"id", id}};
        r.input_items = {{{"id", item}, {"type", "message"}, {"role", "user"}, {"content", id}}};
        repeated.put(std::move(r));
    };
    const auto message = [&] {
        Json ref{{"model", "m"}, {"input", Json::array({Json{{"type", "item_reference"}, {"id", "shared"}}})}};
        infernix::serve::resolve_item_references(ref, repeated);
        const auto counted = resolve_openai_responses_prompt(parse_openai_responses_input_tokens_request(ref, limits()), repeated);
        const auto created = resolve_openai_responses_prompt(parse_openai_responses_create_request(ref, limits()).prompt, repeated);
        const auto& text = counted.generation.messages.at(0).content.at(0).text;
        failures += check(created.generation.messages.at(0).content.at(0).text == text, "count and creation resolved different Items");
        return text;
    };
    publish("older", "shared");
    publish("newer", "shared");
    failures += check(message() == "newer" && repeated.get("older") && message() == "newer", "GET changed an Item reference");
    publish("unrelated", "other");
    failures += check(!repeated.peek("newer") && message() == "older", "eviction lost the older Item");
    failures += check(repeated.erase("unrelated"), "unrelated response was not retained");
    publish("last", "shared");
    failures += check(message() == "last" && repeated.erase("last") && message() == "older", "delete did not reveal the older Item");
    failures += check(repeated.erase("older") && api_code(message) == "item_not_found", "reference survived its last owner");
    Json unknown{{"model", "m"}, {"input", Json::array({Json{{"type", "item_reference"}, {"id", "msg_gone"}}})}};
    failures += check(api_code([&] { infernix::serve::resolve_item_references(unknown, store); }) == "item_not_found", "a reference to nothing was taken");
    Json text{{"model", "m"}, {"input", "Hello"}};
    infernix::serve::resolve_item_references(text, store);
    failures += check(text.at("input") == "Hello", "a string input was changed");
    return failures;
}

int test_prompt_cache_policy_after_history_resolution() {
    using Location = infernix::PromptCacheMarkerLocation;
    using Evidence = infernix::SharedCandidateEvidence;
    OpenAIResponsesStore store(8, 1ULL << 20);
    const Json initial_body{
        {"model", "m"},
        {"input",
         Json::array(
             {Json{{"role", "user"},
                   {"content",
                    Json::array({Json{{"type", "input_text"},
                                      {"text", "stable material"},
                                      {"prompt_cache_breakpoint", Json{{"mode", "explicit"}}}},
                                 Json{{"type", "input_text"}, {"text", "first question"}}})}}})}};
    const auto initial = parse_openai_responses_create_request(initial_body, limits());
    const auto first   = resolve_openai_responses_prompt(initial.prompt, store);
    const auto first_prompt = to_prompt_input(first.generation, ResolvedPromptSemantics{}, {});
    int failures            = 0;
    failures +=
        check(first_prompt.context_cache.markers.size() == 2 &&
                  first_prompt.context_cache.markers[0].location == Location::MessagePartBoundary &&
                  first_prompt.context_cache.markers[0].after_message_part_count == 1 &&
                  first_prompt.context_cache.markers[0].evidence == Evidence::ExplicitBoundary &&
                  first_prompt.context_cache.markers[1].location == Location::MessagePartBoundary &&
                  first_prompt.context_cache.markers[1].after_message_part_count == 2 &&
                  first_prompt.context_cache.markers[1].after_message_count == 1 &&
                  first_prompt.context_cache.markers[1].evidence == Evidence::DefaultAutomatic,
              "Responses chooses the final source part after assembling input");
    failures += check(initial.prompt.input_turns.size() == 1 &&
                          !initial.prompt.input_turns[0].cache_boundary_after &&
                          initial.prompt.input_turns[0].content[0].cache_boundary_after &&
                          !initial.prompt.input_turns[0].content[1].cache_boundary_after,
                      "automatic writes do not modify the input history retained for storage");

    auto stored_turns = initial.prompt.input_turns;
    stored_turns.push_back(text_turn(infernix::ChatRole::Assistant, "first answer"));
    store.put(stored_parent(append_openai_response_context({}, std::move(stored_turns))));
    Json followup_body{{"model", "m"},
                       {"previous_response_id", "resp_parent"},
                       {"instructions", "updated instruction"},
                       {"input", "next question"}};
    const auto followup = parse_openai_responses_create_request(followup_body, limits());
    const auto second =
        resolve_openai_responses_prompt(followup.prompt, store);
    const auto second_prompt = to_prompt_input(second.generation, ResolvedPromptSemantics{}, {});
    failures += check(
        second_prompt.context_cache.markers.size() == 2 &&
            second_prompt.context_cache.markers[0].location == Location::MessagePartBoundary &&
            second_prompt.context_cache.markers[0].after_message_count == 2 &&
            second_prompt.context_cache.markers[0].evidence == Evidence::ExplicitBoundary &&
            second_prompt.context_cache.markers[1].location == Location::MessagePartBoundary &&
            second_prompt.context_cache.markers[1].after_message_part_count == 1 &&
            second_prompt.context_cache.markers[1].after_message_count == 4 &&
            second_prompt.context_cache.markers[1].evidence == Evidence::DefaultAutomatic,
        "previous_response_id preserves explicit history and caches only the new implicit tail");
    const auto parent       = store.get("resp_parent");
    const auto parent_turns = flatten_openai_response_context(parent->context);
    failures +=
        check(parent_turns.size() == 2 && !parent_turns[0].cache_boundary_after &&
                  parent_turns[0].content[0].cache_boundary_after &&
                  parent_turns[0].content[0].cache_boundary_after->evidence ==
                      Evidence::ExplicitBoundary &&
                  !parent_turns[0].content[1].cache_boundary_after &&
                  !parent_turns[1].cache_boundary_after &&
                  !parent_turns[1].content[0].cache_boundary_after &&
                  !followup.prompt.input_turns[0].cache_boundary_after &&
                  !followup.prompt.input_turns[0].content[0].cache_boundary_after,
              "resolving a continuation does not inject automatic markers into stored history");

    followup_body["prompt_cache_options"] = Json{{"mode", "explicit"}};
    const auto explicit_request = parse_openai_responses_create_request(followup_body, limits());
    const auto explicit_result =
        resolve_openai_responses_prompt(explicit_request.prompt, store);
    const auto explicit_prompt =
        to_prompt_input(explicit_result.generation, ResolvedPromptSemantics{}, {});
    failures += check(
        explicit_prompt.context_cache.markers.size() == 1 &&
            explicit_prompt.context_cache.markers[0].location == Location::MessagePartBoundary &&
            explicit_prompt.context_cache.markers[0].after_message_count == 2 &&
            !explicit_prompt.context_cache.allow_engine_automatic_shared_prefixes,
        "explicit Responses mode keeps historical explicit markers without a new implicit write");
    return failures;
}

int test_contiguous_assistant_items() {
    const Json body = {
        {"model", "m"},
        {"input", Json::array({Json{{"id", "msg_user"},
                                    {"type", "message"},
                                    {"role", "user"},
                                    {"content", "Inspect the file"}},
                               Json{{"id", "msg_preamble"},
                                    {"type", "message"},
                                    {"role", "assistant"},
                                    {"status", "incomplete"},
                                    {"phase", "commentary"},
                                    {"content", Json::array({Json{{"type", "output_text"},
                                                                  {"text", "Let me check:"},
                                                                  {"prompt_cache_breakpoint",
                                                                   Json{{"mode", "explicit"}}}}})}},
                               Json{{"id", "fc_read"},
                                    {"type", "function_call"},
                                    {"call_id", "call_read"},
                                    {"name", "read_file"},
                                    {"arguments", R"({"path":"a"})"}},
                               Json{{"id", "fco_read"},
                                    {"type", "function_call_output"},
                                    {"call_id", "call_read"},
                                    {"output", "contents"}},
                               Json{{"id", "msg_continue"},
                                    {"type", "message"},
                                    {"role", "user"},
                                    {"content", "Continue"}}})}};

    const OpenAIResponsesCreateRequest request =
        parse_openai_responses_create_request(body, limits());
    int failures = 0;
    failures += check(request.prompt.input_turns.size() == 4,
                      "contiguous assistant message and call created an extra turn");
    const ChatTurn& assistant = request.prompt.input_turns[1];
    failures +=
        check(assistant.role == infernix::ChatRole::Assistant && assistant.content.size() == 1 &&
                  assistant.content[0].text == "Let me check:" &&
                  assistant.content[0].cache_boundary_after &&
                  assistant.content[0].cache_boundary_after->kind ==
                      infernix::PromptCacheMarkerKind::SharedStablePrefix &&
                  assistant.tool_calls.size() == 1 && assistant.tool_calls[0].id == "call_read",
              "assistant preamble, cache marker and function call were not coalesced");
    failures += check(request.prompt.input_turns[2].role == infernix::ChatRole::Tool &&
                          request.prompt.input_turns[2].tool_call_id == "call_read",
                      "function result did not end the assistant Item group");
    failures += check(request.prompt.input_items.size() == 5 &&
                          request.prompt.input_items[1].at("id") == "msg_preamble" &&
                          request.prompt.input_items[1].at("phase") == "commentary" &&
                          request.prompt.input_items[2].at("type") == "function_call",
                      "semantic grouping changed canonical Responses Item order or metadata");

    OpenAIResponsesStore store(8, 1ULL << 20);
    const OpenAIResponsesResolvedPrompt resolved =
        resolve_openai_responses_prompt(request.prompt, store);
    failures += check(resolved.generation.messages.size() == 4 &&
                          resolved.generation.messages[1].content.size() == 1 &&
                          resolved.generation.messages[1].tool_calls.size() == 1,
                      "call-graph normalization split the coalesced assistant turn");
    return failures;
}

bool same_assistant_turn(const ChatTurn& left, const ChatTurn& right) {
    if (left.role != infernix::ChatRole::Assistant || right.role != infernix::ChatRole::Assistant ||
        left.reasoning_content != right.reasoning_content ||
        left.content.size() != right.content.size() ||
        left.tool_calls.size() != right.tool_calls.size()) {
        return false;
    }
    for (std::size_t index = 0; index < left.content.size(); ++index) {
        if (left.content[index].kind != right.content[index].kind ||
            left.content[index].type_raw != right.content[index].type_raw ||
            left.content[index].text != right.content[index].text ||
            left.content[index].cache_boundary_after != right.content[index].cache_boundary_after) {
            return false;
        }
    }
    for (std::size_t index = 0; index < left.tool_calls.size(); ++index) {
        if (left.tool_calls[index].id != right.tool_calls[index].id ||
            left.tool_calls[index].name != right.tool_calls[index].name ||
            left.tool_calls[index].arguments_json != right.tool_calls[index].arguments_json) {
            return false;
        }
    }
    return true;
}

int test_response_output_history_round_trip() {
    const OpenAIResponsesCreateRequest source = parse_openai_responses_create_request(
        Json{{"model", "m"},
             {"input", "Inspect both files"},
             {"include", Json::array({"reasoning.encrypted_content"})},
             {"reasoning", Json{{"effort", "low"}, {"summary", "auto"}}},
             {"store", true}},
        limits());
    GenerationOutcome outcome;
    outcome.reasoning     = "I should inspect both paths.";
    outcome.text          = "Let me check:";
    outcome.finish_reason = infernix::FinishReason::StopToken;
    outcome.tool_calls.push_back(infernix::GeneratedToolCall{
        .name = "Edit",
        .arguments_json =
            R"({"file_path":"/tmp/probe.cpp","old_string":"old","new_string":"new"})"});
    outcome.tool_calls.push_back(
        infernix::GeneratedToolCall{.name = "read_file", .arguments_json = R"({"path":"b"})"});
    const BuiltOpenAIResponse built =
        make_openai_response_object("resp_round_trip", 1, source, {}, outcome);

    Json input = Json::array(
        {Json{{"type", "message"}, {"role", "user"}, {"content", "Inspect both files"}}});
    for (const Json& item : built.output_items) { input.push_back(item); }
    for (const Json& item : built.output_items) {
        if (item.at("type") == "function_call") {
            input.push_back(Json{{"type", "function_call_output"},
                                 {"call_id", item.at("call_id")},
                                 {"output", "contents"}});
        }
    }
    input.push_back(Json{{"type", "message"}, {"role", "user"}, {"content", "Continue"}});
    Json plain_input = input;
    for (Json& item : plain_input) {
        if (item.at("type") == "reasoning") { item.erase("encrypted_content"); }
    }
    const OpenAIResponsesCreateRequest replay = parse_openai_responses_create_request(
        Json{{"model", "m"},
             {"input", input},
             {"include", Json::array({"reasoning.encrypted_content"})},
             {"store", false}},
        limits());
    const OpenAIResponsesCreateRequest plain_replay = parse_openai_responses_create_request(
        Json{{"model", "m"}, {"input", std::move(plain_input)}, {"store", false}}, limits());

    int failures = 0;
    failures += check(
        built.output_history.size() == 1 && replay.prompt.input_turns.size() == 5 &&
            built.output_items[0].at("encrypted_content") == "infernix-reasoning:" + outcome.reasoning &&
            same_assistant_turn(replay.prompt.input_turns[1], built.output_history[0]) &&
            same_assistant_turn(replay.prompt.input_turns[1], plain_replay.prompt.input_turns[1]),
        "Reasoning Items did not round-trip without changing prompt or cache semantics");
    OpenAIResponsesCreateRequest unstored = source;
    unstored.store                        = false;
    const BuiltOpenAIResponse passing     = make_openai_response_object("resp_round_trip", 1, unstored, {}, outcome);
    failures += check(passing.output_history.empty() && passing.output_items.size() == built.output_items.size(),
                      "a response that is not stored keeps no history, and answers the same");

    // A client that keeps the opaque field alone sends an Item without `content`, or with a null or an empty one.
    const auto resent = [&](const std::function<void(Json&)>& change) {
        Json items = input;
        for (Json& item : items) {
            if (item.at("type") == "reasoning") { change(item); }
        }
        return Json{{"model", "m"}, {"input", std::move(items)}, {"store", false}};
    };
    const std::vector<std::function<void(Json&)>> forms{[](Json& item) { item.erase("content"); }, [](Json& item) { item["content"] = nullptr; },
                                                        [](Json& item) { item["content"] = Json::array(); }};
    for (std::size_t form = 0; form < forms.size(); ++form) {
        bool same = false;
        try {
            const OpenAIResponsesCreateRequest alone = parse_openai_responses_create_request(resent(forms[form]), limits());
            same = alone.prompt.input_turns.size() == 5 && same_assistant_turn(alone.prompt.input_turns[1], plain_replay.prompt.input_turns[1]);
        } catch (const std::exception&) {}
        failures += check(same, "the server's own encrypted_content, sent back alone, did not restore the reasoning");
    }
    failures += check(api_error([&] {
                          (void)parse_openai_responses_create_request(resent([](Json& item) {
                                                                          item.erase("content");
                                                                          item["encrypted_content"] = "gAAAAABopaque";
                                                                      }),
                                                                      limits());
                      }).code == "reasoning_content_not_supported",
                      "another provider's encrypted_content without its content was not refused by name");
    const auto edit_item =
        std::find_if(built.output_items.begin(), built.output_items.end(), [](const Json& item) {
            return item.at("type") == "function_call" && item.at("name") == "Edit";
        });
    failures += check(
        edit_item != built.output_items.end() &&
            !Json::parse(edit_item->at("arguments").get<std::string>()).contains("replace_all"),
        "Responses output changed an omitted optional tool argument");

    GenerationOutcome incomplete;
    incomplete.reasoning     = "unfinished reasoning";
    incomplete.finish_reason = infernix::FinishReason::OutputLimit;
    const BuiltOpenAIResponse reasoning_only =
        make_openai_response_object("resp_reasoning_only", 1, source, {}, incomplete);
    const Json reasoning_replay = {
        {"model", "m"},
        {"input",
         Json::array({Json{{"type", "message"}, {"role", "user"}, {"content", "Start"}},
                      reasoning_only.output_items[0],
                      Json{{"type", "message"}, {"role", "user"}, {"content", "Continue"}}})}};
    const OpenAIResponsesCreateRequest parsed_reasoning =
        parse_openai_responses_create_request(reasoning_replay, limits());
    failures += check(reasoning_only.output_history.size() == 1 &&
                          parsed_reasoning.prompt.input_turns.size() == 3 &&
                          same_assistant_turn(parsed_reasoning.prompt.input_turns[1],
                                              reasoning_only.output_history[0]),
                      "reasoning-only incomplete output could not be replayed");
    return failures;
}

int test_assistant_item_boundaries_and_errors() {
    const Json first  = Json{{"type", "message"}, {"role", "assistant"}, {"content", "first "}};
    const Json second = Json{{"type", "message"}, {"role", "assistant"}, {"content", "second"}};
    const OpenAIResponsesCreateRequest grouped = parse_openai_responses_create_request(
        Json{{"model", "m"},
             {"input",
              Json::array({first, second,
                           Json{{"type", "message"}, {"role", "user"}, {"content", "boundary"}},
                           first,
                           Json{{"type", "message"}, {"role", "user"}, {"content", "done"}}})}},
        limits());
    int failures = 0;
    failures += check(grouped.prompt.input_turns.size() == 4 &&
                          grouped.prompt.input_turns[0].content.size() == 2 &&
                          grouped.prompt.input_turns[0].content[0].text == "first " &&
                          grouped.prompt.input_turns[0].content[1].text == "second" &&
                          grouped.prompt.input_turns[2].content.size() == 1,
                      "assistant content Items were not grouped or user boundary was ignored");

    const Json reasoning =
        Json{{"type", "reasoning"},
             {"content", Json::array({Json{{"type", "reasoning_text"}, {"text", "thought"}}})}};
    const Json call = Json{
        {"type", "function_call"}, {"call_id", "call_1"}, {"name", "lookup"}, {"arguments", "{}"}};
    const auto rejected = [&](Json input) {
        return api_error([&] {
            (void)parse_openai_responses_create_request(
                Json{{"model", "m"}, {"input", std::move(input)}}, limits());
        });
    };
    // A model that thinks in several blocks streams reasoning Items after its message Item (and may give two in a
    // row): the turn's reasoning joins them in order, beside the message's content.
    const Json later =
        Json{{"type", "reasoning"},
             {"content", Json::array({Json{{"type", "reasoning_text"}, {"text", " more"}}})}};
    const OpenAIResponsesCreateRequest interleaved = parse_openai_responses_create_request(
        Json{{"model", "m"},
             {"input", Json::array({reasoning, first, later, later,
                                    Json{{"type", "message"}, {"role", "user"}, {"content", "next"}}})}},
        limits());
    failures += check(interleaved.prompt.input_turns.size() == 2 &&
                          interleaved.prompt.input_turns[0].reasoning_content == "thought more more" &&
                          interleaved.prompt.input_turns[0].content.size() == 1 &&
                          interleaved.prompt.input_turns[0].content[0].text == "first ",
                      "reasoning Items after assistant content were not joined into the turn's reasoning");
    const ApiError content_after_call = rejected(Json::array({call, first}));
    failures += check(content_after_call.code == "invalid_assistant_history" &&
                          content_after_call.message.find(
                              "assistant message content cannot follow function_call Items") !=
                              std::string::npos,
                      "assistant content after calls was silently reordered");
    const ApiError reasoning_after_call = rejected(Json::array({call, reasoning}));
    failures += check(reasoning_after_call.status == 400 && reasoning_after_call.code == "invalid_assistant_history" &&
                          reasoning_after_call.param == "input" &&
                          reasoning_after_call.message.find("reasoning cannot follow function_call Items") !=
                              std::string::npos,
                      "reasoning after calls did not fail precisely");
    return failures;
}

int test_tools_and_effective_subset() {
    const Json weather = {{"type", "function"},
                          {"name", "weather"},
                          {"description", "Get weather"},
                          {"parameters", Json{{"type", "object"}}},
                          {"strict", false}};
    const Json clock   = {{"type", "function"},
                          {"name", "clock"},
                          {"allowed_callers", Json::array({"direct"})},
                          {"defer_loading", false}};
    const Json body    = {
        {"model", "m"},
        {"input", "time"},
        {"tools", Json::array({weather, clock})},
        {"tool_choice",
            Json{{"type", "allowed_tools"},
                 {"mode", "auto"},
                 {"tools", Json::array({Json{{"type", "function"}, {"name", "clock"}}})}}}};
    const OpenAIResponsesCreateRequest request =
        parse_openai_responses_create_request(body, limits());
    int failures = 0;
    failures += check(request.tools.size() == 2 && request.prompt.generation.tools.size() == 2 &&
                          request.prompt.generation.tool_choice.allowed_names ==
                              std::vector<std::string>{"clock"},
                      "wire tool list and effective callable subset remain distinct");

    Json none           = body;
    none["tool_choice"] = "none";
    const OpenAIResponsesCreateRequest disabled =
        parse_openai_responses_create_request(none, limits());
    failures += check(disabled.prompt.generation.tool_choice.mode == ToolChoiceMode::None &&
                          !disabled.prompt.generation.uses_tools(),
                      "tool_choice none disables generation tools without deleting their echo");

    // IC-D19: tool_constraints selects the constraint mode, as on Chat Completions and Messages, and it survives the
    // prompt's resolution.
    {
        Json plain = body;
        plain.erase("tool_choice");
        OpenAIResponsesStore store(8, 1024 * 1024);
        const auto constrained = [&](const Json& mode) {
            Json with_mode                = plain;
            with_mode["tool_constraints"] = mode;
            const auto parsed             = parse_openai_responses_create_request(with_mode, limits());
            return resolve_openai_responses_prompt(parsed.prompt, store).generation.constrains_tools();
        };
        failures += check(parse_openai_responses_create_request(plain, limits()).prompt.generation.constrains_tools() &&
                              constrained("basic") && constrained(nullptr),
                          "ordinary auto tools lost their basic constraints");
        failures += check(!constrained("auto"), "tool_constraints auto did not select request-driven constraints");
        for (const Json& bad : {Json("strict"), Json(true)}) {
            Json malformed                = plain;
            malformed["tool_constraints"] = bad;
            failures += check(api_error([&] {
                                  (void)parse_openai_responses_create_request(malformed, limits());
                              }).param == "tool_constraints" &&
                                  api_code([&] {
                                      (void)parse_openai_responses_create_request(malformed, limits());
                                  }) != "unknown_parameter",
                              "tool_constraints " + bad.dump() + " was not refused as a wrong value");
        }
    }

    const Json ordered = Json::parse(
        R"({"model":"m","input":"probe","tools":[{"type":"function","name":"probe","parameters":{"type":"object","properties":{"zeta":{"type":"string"},"alpha":{"type":"integer"}}}}]})");
    const OpenAIResponsesCreateRequest ordered_request =
        parse_openai_responses_create_request(ordered, limits());
    failures += check(ordered_request.prompt.generation.constrains_tools() &&
                          !to_request_options(ordered_request.prompt.generation, {}, {}, true)
                               .output.preserve_special_tokens,
                      "ordinary Responses tools did not select constrained output");
    const infernix::PromptInput ordered_prompt =
        to_prompt_input(ordered_request.prompt.generation, ResolvedPromptSemantics{}, {});
    failures += check(
        ordered_prompt.options.tool_jsons.size() == 1 &&
            ordered_prompt.options.tool_jsons.front() ==
                R"({"type":"function","function":{"name":"probe","parameters":{"type":"object","properties":{"zeta":{"type":"string"},"alpha":{"type":"integer"}}}}})",
        "OpenAI Responses changed tool-schema member order before PromptInput");
    return failures;
}

int test_namespace_tools() {
    const Json clock_namespace = {
        {"type", "namespace"},
        {"name", "mcp__clock"},
        {"description", "Clock service"},
        {"tools", Json::array({Json{{"type", "function"},
                                    {"name", "now"},
                                    {"description", "Read the current time"},
                                    {"parameters", Json{{"type", "object"}}},
                                    {"strict", false},
                                    {"allowed_callers", Json::array({"direct"})},
                                    {"defer_loading", false}}})}};
    const Json weather_namespace = {
        {"type", "namespace"},
        {"name", "mcp__weather"},
        {"description", "Weather service"},
        {"tools", Json::array({Json{{"type", "function"}, {"name", "now"}}})}};
    const Json body = {{"model", "m"},
                       {"input", "time"},
                       {"tools", Json::array({clock_namespace, weather_namespace})},
                       {"tool_choice", Json{{"type", "allowed_tools"},
                                            {"mode", "auto"},
                                            {"tools", Json::array({Json{{"type", "function"},
                                                                        {"namespace", "mcp__clock"},
                                                                        {"name", "now"}}})}}}};
    const OpenAIResponsesCreateRequest request =
        parse_openai_responses_create_request(body, limits());

    int failures = 0;
    failures += check(request.tools.size() == 2 && request.tools[0].at("type") == "namespace" &&
                          request.tools[0].at("tools")[0].at("name") == "now",
                      "wire namespace grouping is retained in the response echo");
    failures += check(request.prompt.generation.tools.size() == 2 &&
                          request.prompt.generation.tool_choice.allowed_names ==
                              std::vector<std::string>{"mcp__clock__now"} &&
                          request.prompt.generation.tools[0].name == "mcp__clock__now" &&
                          request.prompt.generation.tools[0].description ==
                              "Clock service\n\nRead the current time",
                      "namespace selection keeps all Engine declarations and shared context");
    failures +=
        check(request.tool_identities.at("mcp__clock__now").name == "now" &&
                  request.tool_identities.at("mcp__clock__now").wire_namespace == "mcp__clock",
              "Engine identity has an explicit reversible wire mapping");

    GenerationOutcome outcome;
    outcome.finish_reason = infernix::FinishReason::StopToken;
    outcome.tool_calls.push_back(infernix::GeneratedToolCall{
        .name = "mcp__clock__now", .arguments_json = R"({"timezone":"UTC"})"});
    const BuiltOpenAIResponse built =
        make_openai_response_object("resp_namespace", 1, request, {}, outcome);
    const Json& output = built.body.at("output").at(0);
    failures += check(output.at("name") == "now" && output.at("namespace") == "mcp__clock" &&
                          built.output_history[0].tool_calls[0].name == "mcp__clock__now",
                      "terminal response restores wire identity while stored history stays flat");

    OpenAIResponsesCreateRequest stream_request = request;
    stream_request.stream                       = true;
    OpenAIResponsesEventStream stream("resp_namespace_stream", 1, stream_request, {});
    (void)stream.start();
    const OpenAIResponsesStreamFinish streamed = stream.finish(outcome);
    bool saw_added                             = false;
    bool saw_done                              = false;
    bool saw_item_done                         = false;
    for (const std::string& wire : streamed.events_before_terminal) {
        const Json event = parse_event(wire);
        if (event.at("type") == "response.output_item.added" &&
            event.at("item").at("type") == "function_call") {
            saw_added = event.at("item").at("name") == "now" &&
                        event.at("item").at("namespace") == "mcp__clock";
        } else if (event.at("type") == "response.function_call_arguments.done") {
            saw_done = event.at("name") == "now" && event.at("namespace") == "mcp__clock";
        } else if (event.at("type") == "response.output_item.done" &&
                   event.at("item").at("type") == "function_call") {
            saw_item_done = event.at("item").at("name") == "now" &&
                            event.at("item").at("namespace") == "mcp__clock";
        }
    }
    failures += check(saw_added && saw_done && saw_item_done,
                      "every named SSE function-call event restores the namespace identity");

    const Json history = {
        {"model", "m"},
        {"input", Json::array({Json{{"type", "message"}, {"role", "user"}, {"content", "time"}},
                               Json{{"type", "function_call"},
                                    {"call_id", "call_clock"},
                                    {"namespace", "mcp__clock"},
                                    {"name", "now"},
                                    {"arguments", "{}"}},
                               Json{{"type", "function_call_output"},
                                    {"call_id", "call_clock"},
                                    {"namespace", "mcp__clock"},
                                    {"name", "now"},
                                    {"output", "12:00"}}})}};
    const OpenAIResponsesCreateRequest replay =
        parse_openai_responses_create_request(history, limits());
    OpenAIResponsesStore store(8, 1ULL << 20);
    const OpenAIResponsesResolvedPrompt resolved =
        resolve_openai_responses_prompt(replay.prompt, store);
    failures += check(resolved.generation.messages[1].tool_calls[0].name == "mcp__clock__now" &&
                          resolved.generation.messages[2].tool_result_name == "mcp__clock__now" &&
                          replay.prompt.input_items[1].at("namespace") == "mcp__clock" &&
                          replay.prompt.input_items[2].at("namespace") == "mcp__clock",
                      "stateless namespaced call history validates and preserves wire identity");

    Json mismatch                = history;
    mismatch["input"][2]["name"] = "later";
    const OpenAIResponsesCreateRequest mismatched =
        parse_openai_responses_create_request(mismatch, limits());
    failures += check(api_code([&] {
                          (void)resolve_openai_responses_prompt(mismatched.prompt, store);
                      }) == "invalid_tool_history",
                      "tool output identity must agree with its call_id");

    ChatTurn stored_call                        = call_turn({{"call_stored_clock", "mcp__clock__now"}});
    stored_call.tool_calls.front().wire_namespace = "mcp__clock"; // as a stored call keeps it
    store.put(stored_parent(append_openai_response_context(
        {}, {text_turn(infernix::ChatRole::User, "time"), std::move(stored_call)})));
    const OpenAIResponsesCreateRequest stored_replay = parse_openai_responses_create_request(
        Json{{"model", "m"},
             {"previous_response_id", "resp_parent"},
             {"input", Json::array({Json{{"type", "function_call_output"},
                                         {"call_id", "call_stored_clock"},
                                         {"namespace", "mcp__clock"},
                                         {"name", "now"},
                                         {"output", "12:00"}}})}},
        limits());
    const OpenAIResponsesResolvedPrompt stored_resolved =
        resolve_openai_responses_prompt(stored_replay.prompt, store);
    failures +=
        check(stored_resolved.generation.messages.back().tool_call_id == "call_stored_clock" &&
                  stored_resolved.generation.messages.back().tool_result_name == "mcp__clock__now",
              "namespaced tool result validates against previous_response_id history");

    Json collision           = body;
    collision["tool_choice"] = "auto";
    collision["tools"].push_back(Json{{"type", "function"}, {"name", "mcp__clock__now"}});
    failures += check(api_code([&] {
                          (void)parse_openai_responses_create_request(collision, limits());
                      }) == "duplicate_tool_name",
                      "plain and namespaced Engine identities cannot collide");

    Json nested_custom                 = body;
    nested_custom["tool_choice"]       = "auto";
    nested_custom["tools"][0]["tools"] = Json::array({Json{{"type", "custom"}, {"name", "raw"}}});
    const OpenAIResponsesCreateRequest nested =
        parse_openai_responses_create_request(nested_custom, limits());
    failures += check(nested.tool_identities.at("mcp__clock__raw").custom &&
                          nested.tools[0].at("tools")[0].at("type") == "custom",
                      "a namespace custom tool is a custom Engine identity in its namespace");

    Json oversized           = body;
    oversized["tool_choice"] = "auto";
    oversized["tools"] =
        Json::array({Json{{"type", "namespace"},
                          {"name", std::string(kMaximumToolNameLength, 'n')},
                          {"tools", Json::array({Json{{"type", "function"}, {"name", "tool"}}})}}});
    failures += check(api_code([&] {
                          (void)parse_openai_responses_create_request(oversized, limits());
                      }) == "invalid_tool_name",
                      "flattened identities must fit the Engine tool-name contract");
    return failures;
}

// Codex's free-form tools: a custom tool reaches the model as a function with one string `input`
// (its grammar described, not enforced); a generated call returns as a custom_tool_call with the raw
// input, in the aggregate response and in SSE; custom_tool_call / custom_tool_call_output history
// replays as the same call and result; tool_choice and allowed_tools accept custom entries.
// Codex declares the hosted web search tool on every turn by default (cached and live forms).
int test_hosted_web_search_declaration() {
    int failures = 0;
    for (const bool live : {false, true}) {
        const Json web_search = {{"type", "web_search"}, {"external_web_access", live}};
        const Json body       = {{"model", "m"},
                                 {"input", "fix the bug"},
                                 {"tools", Json::array({Json{{"type", "function"}, {"name", "shell"}}, web_search,
                                                        Json{{"type", "custom"}, {"name", "apply_patch"}}})}};
        const OpenAIResponsesCreateRequest request = parse_openai_responses_create_request(body, limits());
        const auto& tools                          = request.prompt.generation.tools;
        failures += check(tools.size() == 2 && tools[0].name == "shell" && tools[1].name == "apply_patch" &&
                              request.tools.size() == 3 && request.tools[1] == web_search,
                          std::string("a declared web_search tool (") + (live ? "live" : "cached") +
                              ") is accepted and echoed, and not offered to the model");
        const BuiltOpenAIResponse built = make_openai_response_object("resp_web", 1, request, {}, GenerationOutcome{});
        failures += check(built.body.at("tools").at(1) == web_search, "the response echoes the web_search declaration");
    }
    Json forced = {{"model", "m"},
                   {"input", "search"},
                   {"tools", Json::array({Json{{"type", "web_search"}}})},
                   {"tool_choice", Json{{"type", "web_search"}}}};
    failures += check(api_error([&] { (void)parse_openai_responses_create_request(forced, limits()); }).param ==
                          "tool_choice",
                      "a tool_choice naming the hosted web search is refused");
    return failures;
}

int test_custom_tools() {
    const std::string grammar = "start: begin_patch hunk+ end_patch\nbegin_patch: \"*** Begin Patch\" LF";
    const Json apply_patch    = {{"type", "custom"},
                                 {"name", "apply_patch"},
                                 {"description", "Edit files with a patch."},
                                 {"format", Json{{"type", "grammar"}, {"syntax", "lark"}, {"definition", grammar}}}};
    const Json body           = {{"model", "m"},
                                 {"input", "fix the bug"},
                                 {"tools", Json::array({apply_patch, Json{{"type", "function"}, {"name", "shell"}}})},
                                 {"tool_choice", Json{{"type", "custom"}, {"name", "apply_patch"}}}};
    const OpenAIResponsesCreateRequest request = parse_openai_responses_create_request(body, limits());

    int failures = 0;
    const auto& tool   = request.prompt.generation.tools.at(0);
    const Json schema  = Json::parse(tool.input_schema_json);
    failures += check(tool.name == "apply_patch" && tool.description == "Edit files with a patch." &&
                          schema.at("required") == Json::array({"input"}) &&
                          schema.at("properties").at("input").at("type") == "string" &&
                          schema.at("properties").at("input").at("description").get<std::string>().find(grammar) !=
                              std::string::npos &&
                          request.tool_identities.at("apply_patch").custom &&
                          !request.tool_identities.at("shell").custom,
                      "a custom tool is one string input under its own name, its grammar described");
    failures += check(request.tools[0].at("type") == "custom" &&
                          request.tools[0].at("format").at("syntax") == "lark" &&
                          request.prompt.generation.tool_choice.allowed_names ==
                              std::vector<std::string>{"apply_patch"},
                      "the custom tool echoes as declared and a named custom tool_choice forces it");

    const std::string patch = "*** Begin Patch\n*** Update File: a.py\n@@\n-x = \"1\"\n+x = \"2\"\n*** End Patch";
    GenerationOutcome outcome;
    outcome.finish_reason = infernix::FinishReason::StopToken;
    outcome.tool_calls.push_back(infernix::GeneratedToolCall{
        .name = "apply_patch", .arguments_json = Json{{"input", patch}}.dump()});
    outcome.tool_calls.push_back(infernix::GeneratedToolCall{.name = "shell", .arguments_json = "{}"});
    const BuiltOpenAIResponse built = make_openai_response_object("resp_custom", 1, request, {}, outcome);
    const Json& custom_item         = built.body.at("output").at(0);
    failures += check(custom_item.at("type") == "custom_tool_call" && custom_item.at("name") == "apply_patch" &&
                          custom_item.at("input") == patch && !custom_item.contains("arguments") &&
                          custom_item.at("id").get<std::string>().starts_with("ctc_") &&
                          built.body.at("output").at(1).at("type") == "function_call" &&
                          built.output_history[0].tool_calls[0].arguments_json == Json{{"input", patch}}.dump(),
                      "a custom call returns its raw input; stored history keeps the Engine call");

    OpenAIResponsesCreateRequest stream_request = request;
    stream_request.stream                       = true;
    OpenAIResponsesEventStream stream("resp_custom_stream", 1, stream_request, {});
    (void)stream.start();
    std::string delta;
    bool saw_added = false, saw_input_done = false, saw_item_done = false, saw_function_event = false;
    for (const std::string& wire : stream.finish(outcome).events_before_terminal) {
        const Json event = parse_event(wire);
        const std::string type = event.at("type").get<std::string>();
        if (type == "response.output_item.added" && event.at("item").at("type") == "custom_tool_call") {
            saw_added = event.at("item").at("input") == "" && event.at("item").at("status") == "in_progress";
        } else if (type == "response.custom_tool_call_input.delta") {
            delta += event.at("delta").get<std::string>();
        } else if (type == "response.custom_tool_call_input.done") {
            saw_input_done = event.at("input") == patch;
        } else if (type == "response.output_item.done" && event.at("item").at("type") == "custom_tool_call") {
            saw_item_done = event.at("item").at("input") == patch;
        } else if (type == "response.function_call_arguments.done") {
            saw_function_event = event.at("name") == "shell";
        }
    }
    failures += check(saw_added && delta == patch && saw_input_done && saw_item_done && saw_function_event,
                      "SSE streams a custom call's input through the custom_tool_call_input events");

    // On the constrained route the call ends with its own last step, before the call after it begins (Codex starts a tool
    // on its Item's end).
    OpenAIResponsesEventStream constrained("resp_custom_constrained", 1, stream_request, {});
    (void)constrained.start();
    const std::string arguments = Json{{"input", patch}}.dump();
    std::vector<std::string> first = constrained.tool_call_delta({.index = 0, .name = "apply_patch", .arguments = arguments.substr(0, 20)});
    failures += check(first.size() == 1 && parse_event(first[0]).at("type") == "response.output_item.added",
                      "a custom call's Item did not open alone with its first step");
    std::vector<std::string> ended;
    for (const std::string& wire : constrained.tool_call_delta({.index = 0, .arguments = arguments.substr(20), .complete = true})) {
        const Json event = parse_event(wire);
        ended.push_back(event.at("type").get<std::string>());
        if (ended.back() == "response.output_item.done") {
            failures += check(event.at("item").at("input") == patch && event.at("item").at("status") == "completed",
                              "a custom call that ended carries other input");
        }
    }
    failures += check(ended == std::vector<std::string>{"response.custom_tool_call_input.delta", "response.custom_tool_call_input.done",
                                                        "response.output_item.done"},
                      "a custom call did not end with its own last step");
    (void)constrained.tool_call_delta({.index = 1, .name = "shell", .arguments = "{}", .complete = true});
    const OpenAIResponsesStreamFinish constrained_finish = constrained.finish(outcome);
    failures += check(constrained_finish.events_before_terminal.empty() &&
                          constrained_finish.response.body.at("output").at(0).at("input") == patch &&
                          constrained_finish.response.body.at("output").at(1).at("type") == "function_call",
                      "a finished turn repeated a call that had ended");

    const Json history = {
        {"model", "m"},
        {"tools", Json::array({apply_patch})},
        {"input", Json::array({Json{{"type", "message"}, {"role", "user"}, {"content", "fix the bug"}},
                               Json{{"type", "custom_tool_call"},
                                    {"call_id", "call_patch"},
                                    {"name", "apply_patch"},
                                    {"input", patch}},
                               Json{{"type", "custom_tool_call_output"},
                                    {"call_id", "call_patch"},
                                    {"output", "Done!"}}})}};
    const OpenAIResponsesCreateRequest replay = parse_openai_responses_create_request(history, limits());
    OpenAIResponsesStore store(8, 1ULL << 20);
    const OpenAIResponsesResolvedPrompt resolved =
        resolve_openai_responses_prompt(replay.prompt, store);
    failures += check(resolved.generation.messages[1].tool_calls[0].name == "apply_patch" &&
                          resolved.generation.messages[1].tool_calls[0].arguments_json ==
                              Json{{"input", patch}}.dump() &&
                          resolved.generation.messages[2].tool_call_id == "call_patch" &&
                          replay.prompt.input_items[1].at("type") == "custom_tool_call" &&
                          replay.prompt.input_items[1].at("input") == patch &&
                          replay.prompt.input_items[2].at("type") == "custom_tool_call_output",
                      "custom call history replays as the Engine call and its result");

    Json clash = body;
    clash["tools"].push_back(Json{{"type", "function"}, {"name", "apply_patch"}});
    failures += check(api_code([&] { (void)parse_openai_responses_create_request(clash, limits()); }) ==
                          "duplicate_tool_name",
                      "a custom and a function tool cannot share a name");
    Json bad_syntax                              = body;
    bad_syntax["tools"][0]["format"]["syntax"] = "ebnf";
    failures += check(api_error([&] { (void)parse_openai_responses_create_request(bad_syntax, limits()); })
                              .param == "tools",
                      "an unknown grammar syntax is rejected");
    Json allowed           = body;
    allowed["tool_choice"] = Json{{"type", "allowed_tools"},
                                  {"mode", "auto"},
                                  {"tools", Json::array({Json{{"type", "custom"}, {"name", "apply_patch"}}})}};
    failures += check(parse_openai_responses_create_request(allowed, limits())
                              .prompt.generation.tool_choice.allowed_names == std::vector<std::string>{"apply_patch"},
                      "allowed_tools accepts custom entries");
    return failures;
}

// An input_file part is a PDF document (serve/documents.h): parsed whole, carried by a stored chain to the
// previous_response_id continuation, counted in the store's bytes; a Files API id and other roles are refused.
int test_input_file_documents() {
    int failures = 0;
    const std::string data = "data:application/pdf;base64,JVBERi0xLjQK";
    const Json body{{"model", "m"},
                    {"input", Json::array({Json{{"role", "user"},
                                                {"content", Json::array({Json{{"type", "input_file"},
                                                                              {"file_data", data},
                                                                              {"filename", "r.pdf"}},
                                                                         Json{{"type", "input_text"},
                                                                              {"text", "Summarize."}}})}}})}};
    const auto initial = parse_openai_responses_create_request(body, limits());
    const ContentPart& file = initial.prompt.input_turns.at(0).content.at(0);
    failures += check(file.kind == ContentKind::Document && file.document->format == DocumentSource::Format::Pdf &&
                          file.document->filename == "r.pdf" && file.document->pdf.value == data,
                      "an input_file part was not read as a PDF document");

    OpenAIResponsesStore store(8, 1ULL << 20);
    auto stored_turns = initial.prompt.input_turns;
    stored_turns.push_back(text_turn(infernix::ChatRole::Assistant, "first answer"));
    const OpenAIResponseContext context = append_openai_response_context({}, std::move(stored_turns));
    const std::size_t with_document     = context->owned_bytes;
    store.put(stored_parent(context));
    const Json followup{{"model", "m"}, {"previous_response_id", "resp_parent"}, {"input", "And page two?"}};
    const auto second =
        resolve_openai_responses_prompt(parse_openai_responses_create_request(followup, limits()).prompt, store);
    const ContentPart& carried = second.generation.messages.at(0).content.at(0);
    failures += check(carried.kind == ContentKind::Document && carried.document->pdf.value == data,
                      "a previous_response_id continuation lost the stored PDF document");
    const OpenAIResponseContext text_only =
        append_openai_response_context({}, {text_turn(infernix::ChatRole::User, "Summarize."),
                                            text_turn(infernix::ChatRole::Assistant, "first answer")});
    failures += check(with_document > text_only->owned_bytes + data.size(),
                      "the store did not count a stored document's bytes");

    Json files_api = body;
    files_api["input"][0]["content"][0] = Json{{"type", "input_file"}, {"file_id", "file-1"}};
    failures += check(api_code([&] { (void)parse_openai_responses_create_request(files_api, limits()); }) ==
                          "file_inputs_not_supported",
                      "a Files API input_file was accepted");
    Json url = body;
    url["input"][0]["content"][0] = Json{{"type", "input_file"}, {"file_url", "https://example.com/r.pdf"}};
    const auto from_url = parse_openai_responses_create_request(url, limits());
    failures += check(from_url.prompt.input_turns.at(0).content.at(0).document->pdf.kind ==
                          infernix::product::media_acquire::SourceKind::Url,
                      "a file_url input_file was not kept as a URL source");
    Json assistant = body;
    assistant["input"][0]["role"] = "assistant";
    assistant["input"][0]["content"] = Json::array({Json{{"type", "input_file"}, {"file_data", data}}});
    failures += check(api_error([&] { (void)parse_openai_responses_create_request(assistant, limits()); }).status == 400,
                      "an assistant input_file was accepted");

    // A stored request whose input alone exceeds the store is refused before it runs; one that fits passes.
    Json large = body;
    large["input"][0]["content"][0]["file_data"] = "data:application/pdf;base64," + std::string(3U << 20, 'A');
    const auto big = parse_openai_responses_create_request(large, limits());
    OpenAIResponsesStore small(8, 4ULL << 20);
    const ApiError refused = api_error(
        [&] { small.check_input_capacity({}, big.prompt.input_turns, big.prompt.input_items, big.tool_identities); });
    failures += check(refused.status == 400 && refused.code == "response_store_capacity_exceeded" &&
                          refused.param == "store",
                      "a stored request past the store's budget was not refused before it ran");
    failures += check(api_error([&] {
                          small.check_input_capacity({}, initial.prompt.input_turns, initial.prompt.input_items,
                                                     initial.tool_identities);
                      }).status == 0,
                      "a stored request within the store's budget was refused");
    return failures;
}

int test_explicit_rejections() {
    const Json base = {{"model", "m"}, {"input", "hello"}};
    int failures    = 0;

    Json value     = base;
    value["tools"] = Json::array({Json{{"type", "function"}, {"name", "f"}, {"strict", true}}});
    failures += check(
        parse_openai_responses_create_request(value, limits()).prompt.generation.tools[0].strict,
        "strict function schema reaches generation");

    value         = base;
    value["text"] = Json{{"format", Json{{"type", "json_schema"}}}};
    failures += check(api_error([&] {
                          (void)parse_openai_responses_create_request(value, limits());
                      }).param == "text.format.name",
                      "malformed output schema is rejected");

    // RX-501: metadata limits count characters (code points), not UTF-8 bytes.
    const std::string e_acute = "\xC3\xA9";
    const auto metadata_code  = [&](const std::string& key, const std::string& text) {
        Json with_metadata        = base;
        with_metadata["metadata"] = Json::object({{key, text}});
        const ApiError error = api_error([&] { (void)parse_openai_responses_create_request(with_metadata, limits()); });
        return error.status == 0 ? std::string() : error.message; // a refusal here carries no code
    };
    const auto repeat = [](const std::string& unit, int count) {
        std::string out;
        for (int i = 0; i < count; ++i) { out += unit; }
        return out;
    };
    failures += check(metadata_code(repeat(e_acute, 64), repeat(e_acute, 512)).empty(),
                      "a 64-character key and 512-character value of two-byte characters was refused");
    failures += check(!metadata_code(repeat(e_acute, 65), "v").empty(), "a 65-character multibyte metadata key was accepted");
    failures += check(!metadata_code("k", repeat(e_acute, 513)).empty(), "a 513-character multibyte metadata value was accepted");
    failures += check(!metadata_code(repeat("a", 65), "v").empty(), "a 65-character ASCII metadata key was accepted");
    failures += check(!metadata_code("k", repeat("a", 513)).empty(), "a 513-character ASCII metadata value was accepted");

    value               = base;
    value["background"] = true;
    failures += check(api_code([&] {
                          (void)parse_openai_responses_create_request(value, limits());
                      }) == "background_not_supported",
                      "background execution is rejected explicitly");

    value                 = base;
    value["conversation"] = "conv_1";
    failures += check(api_code([&] {
                          (void)parse_openai_responses_create_request(value, limits());
                      }) == "conversations_not_supported",
                      "unavailable platform state is rejected explicitly");

    value               = base;
    value["truncation"] = "auto";
    failures += check(api_code([&] {
                          (void)parse_openai_responses_create_request(value, limits());
                      }) == "truncation_not_supported",
                      "lossy server truncation is rejected explicitly");

    value                  = base;
    value["made_up_field"] = 1;
    failures += check(api_code([&] {
                          (void)parse_openai_responses_create_request(value, limits());
                      }) == "unknown_parameter",
                      "unknown request parameter is rejected");

    for (const Json invalid : {Json("trace"), Json::array(), Json(7)}) {
        value                    = base;
        value["client_metadata"] = invalid;
        failures += check(api_code([&] {
                              (void)parse_openai_responses_create_request(value, limits());
                          }) == "invalid_type",
                          "client_metadata rejects malformed top-level shapes");
    }
    return failures;
}

// Deferred tools and tool search.

Json deferred_function(std::string name, std::string description) {
    return Json{{"type", "function"},
                {"name", std::move(name)},
                {"description", std::move(description)},
                {"parameters", Json{{"type", "object"},
                                    {"properties", Json{{"order_id", Json{{"type", "string"}}}}},
                                    {"required", Json::array({"order_id"})}}},
                {"defer_loading", true}};
}

Json hosted_search_body() {
    const Json crm = {
        {"type", "namespace"},
        {"name", "crm"},
        {"description", "CRM tools for customer lookup."},
        {"tools", Json::array({Json{{"type", "function"},
                                    {"name", "get_customer"},
                                    {"parameters", Json{{"type", "object"}}}},
                               deferred_function("list_open_orders",
                                                 "List open orders for a customer.")})}};
    return Json{{"model", "m"},
                {"input", "Which orders are open?"},
                {"tools", Json::array({Json{{"type", "tool_search"}}, crm,
                                       deferred_function("get_shipping_eta",
                                                         "Shipping ETA for an order.")})}};
}

// A stream cancelled after it streamed a hosted search call (audit 2026-11-18 F-21): the turn did not run the search,
// and the terminal output keeps the call's streamed kind (a server tool_search_call) instead of throwing
// "streamed tool calls do not match terminal output" (the terminal side decided by the executed search alone).
int test_cancelled_stream_after_hosted_search_call() {
    Json body                                   = hosted_search_body();
    body["stream"]                              = true;
    const OpenAIResponsesCreateRequest request = parse_openai_responses_create_request(body, limits());
    OpenAIResponsesEventStream stream("resp_cancelled_search", 1, request, {});
    (void)stream.start();
    (void)stream.tool_call_delta({.index = 0, .name = "tool_search", .arguments = R"({"paths":["crm"]})",
                                  .complete = true});
    GenerationOutcome outcome;
    outcome.finish_reason = infernix::FinishReason::Cancelled;
    outcome.tool_calls    = {{.name = "tool_search", .arguments_json = R"({"paths":["crm"]})"}};
    std::string error;
    nlohmann::json output;
    try {
        const OpenAIResponsesStreamFinish finish = stream.finish(outcome);
        output = parse_event(stream.terminal(finish.response)).at("response").at("output");
    } catch (const std::exception& failure) { error = failure.what(); }
    bool search_call = false;
    for (const nlohmann::json& item : output) {
        search_call = search_call || (item.value("type", "") == "tool_search_call" && item.value("execution", "") == "server");
    }
    return check(error.empty() && search_call,
                 "a cancelled stream after a hosted search call failed or changed its kind (" + error + ")");
}

int test_deferred_tools_and_hosted_search() {
    const OpenAIResponsesCreateRequest request =
        parse_openai_responses_create_request(hosted_search_body(), limits());
    const std::vector<ToolDefinition>& tools = request.prompt.generation.tools;
    int failures = check(tools.size() == 4 && tools[0].name == "tool_search" && !tools[0].deferred &&
                             tools[1].name == "crm__get_customer" && !tools[1].deferred &&
                             tools[2].name == "crm__list_open_orders" && tools[2].deferred &&
                             tools[3].name == "get_shipping_eta" && tools[3].deferred &&
                             request.tool_identities.at("tool_search").tool_search &&
                             request.tools[2].at("defer_loading") == true,
                         "deferred functions and the tool_search tool were not declared");
    const OpenAIResponsesToolSearch& search = *request.prompt.tool_search;
    failures += check(search.server && search.paths.size() == 2 && search.paths[0].path == "crm" &&
                          search.paths[0].wire.at("tools").size() == 1 &&
                          search.paths[0].wire.at("tools")[0].at("name") == "list_open_orders" &&
                          search.paths[1].path == "get_shipping_eta",
                      "the hosted search catalog does not hold the deferred members");
    failures += check(
        tools[0].description.find("- crm (namespace): CRM tools for customer lookup.") !=
                std::string::npos &&
            tools[0].description.find("- get_shipping_eta: Shipping ETA for an order.") !=
                std::string::npos &&
            tools[0].description.find("get_customer") == std::string::npos,
        "the hosted search tool does not list the loadable catalog");
    const infernix::PromptInput prompt =
        to_prompt_input(request.prompt.generation, ResolvedPromptSemantics{}, {});
    failures += check(prompt.options.tool_jsons.size() == 2 &&
                          prompt.options.deferred_tool_jsons.size() == 2,
                      "deferred functions reached the prompt's tool list");

    Json unsearchable     = hosted_search_body();
    unsearchable["tools"].erase(0);
    failures += check(api_code([&] {
                          (void)parse_openai_responses_create_request(unsearchable, limits());
                      }) == "tool_search_required",
                      "deferred functions without a tool_search tool were accepted");
    Json twice = hosted_search_body();
    twice["tools"].push_back(Json{{"type", "tool_search"}});
    failures += check(api_code([&] {
                          (void)parse_openai_responses_create_request(twice, limits());
                      }) == "duplicate_tool_name",
                      "two tool_search tools were accepted");
    // DR-259: a deferred top-level tool named like a namespace of deferred tools would be one hosted catalog path that
    // loads both: refused. Listed (not deferred) under that name, it is no catalog entry and stays accepted.
    Json colliding = hosted_search_body();
    colliding["tools"].push_back(deferred_function("crm", "A top-level tool named like the namespace."));
    failures += check(api_code([&] {
                          (void)parse_openai_responses_create_request(colliding, limits());
                      }) == "duplicate_tool_name",
                      "a deferred tool and a deferred namespace of one name were accepted for a hosted search");
    Json listed = hosted_search_body();
    listed["tools"].push_back(Json{{"type", "function"}, {"name", "crm"}, {"parameters", Json{{"type", "object"}}}});
    failures += check(parse_openai_responses_create_request(listed, limits()).prompt.tool_search->paths.size() == 2,
                      "a listed tool named like a deferred namespace was refused");

    const OpenAIToolSearchExecution loaded = execute_openai_tool_search(
        request, ToolCall{.id = "tsc_1", .name = "tool_search",
                          .arguments_json = R"({"paths":["crm","unknown","crm"]})"});
    failures += check(loaded.tools.size() == 1 && loaded.tools[0].at("type") == "namespace" &&
                          loaded.tools[0].at("name") == "crm" &&
                          loaded.turn.role == infernix::ChatRole::Tool &&
                          loaded.turn.tool_call_id == "tsc_1" && loaded.turn.content.empty() &&
                          loaded.turn.loaded_tools.size() == 1 &&
                          loaded.turn.loaded_tools[0].name == "crm__list_open_orders" &&
                          loaded.turn.loaded_tools[0].description ==
                              "CRM tools for customer lookup.\n\nList open orders for a customer.",
                      "a hosted search did not load the named namespace's deferred members");
    const OpenAIToolSearchExecution nothing = execute_openai_tool_search(
        request, ToolCall{.id = "tsc_2", .name = "tool_search", .arguments_json = R"({"paths":["x"]})"});
    failures += check(nothing.tools.empty() && nothing.turn.loaded_tools.empty() &&
                          nothing.turn.content.at(0).text == "No tools were loaded.",
                      "a search for unknown paths did not say it loaded nothing");

    // One response of two generations: the search, then a call of the loaded function.
    GenerationOutcome first;
    first.reasoning         = "I need the order tools.";
    first.prompt_tokens     = 30;
    first.completion_tokens = 8;
    first.finish_reason     = infernix::FinishReason::StopToken;
    first.tool_calls.push_back(
        infernix::GeneratedToolCall{.name = "tool_search", .arguments_json = R"({"paths":["crm"]})"});
    GenerationOutcome second;
    second.prompt_tokens     = 60;
    second.completion_tokens = 5;
    second.finish_reason     = infernix::FinishReason::StopToken;
    second.tool_calls.push_back(infernix::GeneratedToolCall{
        .name = "crm__list_open_orders", .arguments_json = R"({"order_id":"c1"})"});
    const OpenAIToolSearchExecution executed = execute_openai_tool_search(
        request,
        ToolCall{.id = "tsc_first", .name = "tool_search", .arguments_json = R"({"paths":["crm"]})"});
    ServerToolRound round{.outcome = first, .calls = {}, .results = {executed.turn}};
    const GenerationOutcome totals = combine_round_outcomes(std::span(&round, 1), second);
    const std::vector<OpenAIResponsesRound> rounds{
        OpenAIResponsesRound{.outcome = &first, .call_ids = {"tsc_first"}, .searches = {executed}},
        OpenAIResponsesRound{.outcome = &second, .call_ids = {}, .searches = {}}};
    const BuiltOpenAIResponse built =
        make_openai_response_object("resp_search", 1, request, {}, rounds, totals, std::nullopt);
    const nlohmann::json& output = built.body.at("output");
    std::vector<std::string> types;
    for (const nlohmann::json& item : output) { types.push_back(item.at("type").get<std::string>()); }
    failures += check(types == std::vector<std::string>{"reasoning", "tool_search_call",
                                                        "tool_search_output", "function_call"} &&
                          output[1].at("id") == "tsc_first" && output[1].at("call_id").is_null() &&
                          output[1].at("execution") == "server" &&
                          output[1].at("arguments").at("paths")[0] == "crm" &&
                          output[2].at("call_id").is_null() &&
                          output[2].at("tools")[0].at("name") == "crm" &&
                          output[3].at("name") == "list_open_orders" &&
                          output[3].at("namespace") == "crm" &&
                          built.body.at("status") == "completed",
                      "the response did not show the hosted search between the generations");
    failures += check(built.body.at("usage").at("input_tokens") == 90 &&
                          built.body.at("usage").at("output_tokens") == 13,
                      "response usage did not sum the generations");
    failures += check(built.output_history.size() == 3 &&
                          built.output_history[0].tool_calls.at(0).id == "tsc_first" &&
                          built.output_history[1].role == infernix::ChatRole::Tool &&
                          built.output_history[1].tool_call_id == "tsc_first" &&
                          built.output_history[1].loaded_tools.size() == 1 &&
                          built.output_history[2].tool_calls.at(0).name == "crm__list_open_orders",
                      "the stored history does not hold both generations and the search");

    // The client replays the output Items: they lower to the stored history, so the replay
    // renders the tokens the continuation ran on.
    Json replay        = hosted_search_body();
    Json input         = Json::array({Json{{"type", "message"},
                                           {"role", "user"},
                                           {"content", "Which orders are open?"}}});
    for (const nlohmann::json& item : output) { input.push_back(Json::parse(item.dump())); }
    input.push_back(Json{{"type", "function_call_output"},
                         {"call_id", output[3].at("call_id").get<std::string>()},
                         {"output", "none"}});
    replay["input"] = std::move(input);
    OpenAIResponsesStore store(16, 1ULL << 20);
    const OpenAIResponsesResolvedPrompt resolved = resolve_openai_responses_prompt(
        parse_openai_responses_create_request(replay, limits()).prompt, store);
    const std::vector<ChatTurn>& messages = resolved.generation.messages;
    failures += check(messages.size() == 5 && messages[1].role == infernix::ChatRole::Assistant &&
                          messages[1].reasoning_content == first.reasoning &&
                          messages[1].tool_calls.at(0).name == "tool_search" &&
                          messages[1].tool_calls.at(0).arguments_json == R"({"paths":["crm"]})" &&
                          messages[2].tool_call_id == messages[1].tool_calls.at(0).id &&
                          messages[2].loaded_tools.size() == 1 &&
                          messages[2].loaded_tools[0].name == executed.turn.loaded_tools[0].name &&
                          messages[2].loaded_tools[0].description ==
                              executed.turn.loaded_tools[0].description &&
                          messages[2].loaded_tools[0].input_schema_json ==
                              executed.turn.loaded_tools[0].input_schema_json &&
                          messages[3].tool_calls.at(0).name == "crm__list_open_orders",
                      "replayed hosted search Items did not lower to the executed history");
    return failures;
}

int test_client_tool_search_and_additional_tools() {
    const Json client_search = {
        {"type", "tool_search"},
        {"execution", "client"},
        {"description", "Find shipping tools."},
        {"parameters", Json{{"type", "object"},
                            {"properties", Json{{"goal", Json{{"type", "string"}}}}},
                            {"required", Json::array({"goal"})}}}};
    Json body     = {{"model", "m"}, {"input", "When does order 42 arrive?"}};
    body["tools"] = Json::array({client_search});
    const OpenAIResponsesCreateRequest request =
        parse_openai_responses_create_request(body, limits());
    int failures = check(request.prompt.tool_search && !request.prompt.tool_search->server &&
                             request.prompt.generation.tools.size() == 1 &&
                             request.prompt.generation.tools[0].description == "Find shipping tools." &&
                             request.prompt.generation.tools[0].input_schema_json ==
                                 client_search.at("parameters").dump(),
                         "a client tool_search did not show its own description and schema");

    GenerationOutcome outcome;
    outcome.finish_reason = infernix::FinishReason::StopToken;
    outcome.tool_calls.push_back(
        infernix::GeneratedToolCall{.name = "tool_search", .arguments_json = R"({"goal":"eta"})"});
    const BuiltOpenAIResponse built = make_openai_response_object("resp_client", 1, request, {}, outcome);
    const nlohmann::json& call      = built.body.at("output").at(0);
    failures += check(call.at("type") == "tool_search_call" && call.at("execution") == "client" &&
                          call.at("call_id").get<std::string>().starts_with("call_") &&
                          call.at("arguments").at("goal") == "eta" &&
                          built.output_history.at(0).tool_calls.at(0).id ==
                              call.at("call_id").get<std::string>(),
                      "a client search call was not returned as a tool_search_call Item");

    OpenAIResponsesCreateRequest stream_request = request;
    stream_request.stream                       = true;
    OpenAIResponsesEventStream stream("resp_client_stream", 1, stream_request, {});
    (void)stream.start();
    const OpenAIResponsesStreamFinish finished = stream.finish(outcome);
    bool added = false;
    std::string done_id;
    for (const std::string& wire : finished.events_before_terminal) {
        const Json event = parse_event(wire);
        if (event.at("type") == "response.output_item.added") {
            added = event.at("item").at("type") == "tool_search_call" &&
                    event.at("item").at("status") == "in_progress";
        }
        if (event.at("type") == "response.output_item.done" &&
            event.at("item").at("type") == "tool_search_call" &&
            event.at("item").at("arguments").at("goal") == "eta") {
            done_id = event.at("item").at("id").get<std::string>();
        }
    }
    failures += check(added && done_id.starts_with("tsc_") &&
                          finished.response.body.at("output").at(0).at("id").get<std::string>() ==
                              done_id,
                      "a streamed client search call was not emitted as its Item");
    OpenAIResponsesEventStream constrained("resp_client_constrained", 1, stream_request, {});
    (void)constrained.start();
    const std::vector<std::string> whole =
        constrained.tool_call_delta({.index = 0, .name = "tool_search", .arguments = R"({"goal":"eta"})", .complete = true});
    failures += check(whole.size() == 2 && parse_event(whole[1]).at("type") == "response.output_item.done" &&
                          parse_event(whole[1]).at("item").at("arguments").at("goal") == "eta" &&
                          constrained.finish(outcome).events_before_terminal.empty(),
                      "a client search call did not end with its own last step, once");

    // The client answers with tool_search_output; the loaded function is callable afterwards.
    Json answered     = body;
    answered["input"] = Json::array(
        {Json{{"type", "message"}, {"role", "user"}, {"content", "When does order 42 arrive?"}},
         Json{{"type", "tool_search_call"},
              {"execution", "client"},
              {"call_id", "call_s1"},
              {"status", "completed"},
              {"arguments", Json{{"goal", "eta"}}}},
         Json{{"type", "tool_search_output"},
              {"execution", "client"},
              {"call_id", "call_s1"},
              {"status", "completed"},
              {"tools", Json::array({deferred_function("get_shipping_eta", "Shipping ETA.")})}}});
    OpenAIResponsesStore store(16, 1ULL << 20);
    const OpenAIResponsesCreateRequest answered_request =
        parse_openai_responses_create_request(answered, limits());
    const OpenAIResponsesResolvedPrompt resolved =
        resolve_openai_responses_prompt(answered_request.prompt, store);
    const infernix::PromptInput prompt =
        to_prompt_input(resolved.generation, ResolvedPromptSemantics{}, {});
    failures += check(resolved.generation.messages.size() == 3 &&
                          resolved.generation.messages[1].tool_calls.at(0).id == "call_s1" &&
                          resolved.generation.messages[2].tool_call_id == "call_s1" &&
                          resolved.generation.messages[2].loaded_tools.size() == 1 &&
                          resolved.generation.tools.size() == 2 &&
                          resolved.generation.tools[1].name == "get_shipping_eta" &&
                          resolved.generation.tools[1].deferred &&
                          prompt.options.tool_jsons.size() == 1 &&
                          prompt.options.deferred_tool_jsons.size() == 1 &&
                          prompt.messages[2].parts.back().kind == infernix::MessagePartKind::LoadedTools &&
                          prompt.messages[2].parts.back().tool_jsons.size() == 1 &&
                          prompt.messages[2].parts.back().tool_jsons[0].find("\"get_shipping_eta\"") !=
                              std::string::npos &&
                          answered_request.tool_identities.contains("get_shipping_eta"),
                      "a client tool_search_output did not load its function");

    Json additional     = body;
    additional["input"] = Json::array(
        {Json{{"type", "message"}, {"role", "user"}, {"content", "x"}},
         Json{{"type", "additional_tools"},
              {"role", "developer"},
              {"tools", Json::array({deferred_function("get_customer", "Look up a customer.")})}}});
    const OpenAIResponsesResolvedPrompt added_tools = resolve_openai_responses_prompt(
        parse_openai_responses_create_request(additional, limits()).prompt, store);
    failures += check(added_tools.generation.messages.size() == 2 &&
                          added_tools.generation.messages[1].role == infernix::ChatRole::Developer &&
                          added_tools.generation.messages[1].content.empty() &&
                          added_tools.generation.messages[1].loaded_tools.size() == 1 &&
                          added_tools.generation.tools.back().name == "get_customer",
                      "additional_tools did not load its tools at its position");

    Json orphan     = answered;
    orphan["input"] = Json::array({answered["input"][0], answered["input"][2]});
    orphan["input"][1].erase("call_id");
    orphan["input"][1]["execution"] = "server";
    failures += check(api_code([&] {
                          (void)parse_openai_responses_create_request(orphan, limits());
                      }) == "invalid_tool_history",
                      "a tool_search_output without its call was accepted");
    Json no_call_id = answered;
    no_call_id["input"][1].erase("call_id");
    failures += check(api_error([&] {
                          (void)parse_openai_responses_create_request(no_call_id, limits());
                      }).param == "input",
                      "a client tool_search_call without call_id was accepted");
    // DR-164: an output pairs only with a call of its own execution owner. A server-tagged output naming a client
    // call's call_id, and a client-tagged output without call_id after a hosted call, are refused.
    Json server_answer                        = answered;
    server_answer["input"][2]["execution"]    = "server";
    failures += check(api_code([&] {
                          (void)parse_openai_responses_create_request(server_answer, limits());
                      }) == "invalid_tool_history",
                      "a server tool_search_output answered a client tool_search_call");
    Json client_after_hosted                  = answered;
    client_after_hosted["input"][1]["execution"] = "server";
    client_after_hosted["input"][1].erase("call_id");
    client_after_hosted["input"][2].erase("call_id");
    failures += check(api_code([&] {
                          (void)parse_openai_responses_create_request(client_after_hosted, limits());
                      }) == "invalid_tool_history",
                      "a client tool_search_output without call_id took a hosted call's place");
    Json empty_tools                       = additional;
    empty_tools["input"][1]["tools"] = Json::array();
    failures += check(api_error([&] {
                          (void)parse_openai_responses_create_request(empty_tools, limits());
                      }).param == "input",
                      "an empty additional_tools Item was accepted");
    return failures;
}

int test_previous_response_call_graph() {
    OpenAIResponsesStore store(16, 1ULL << 20);
    const OpenAIResponseContext context =
        append_openai_response_context({}, {text_turn(infernix::ChatRole::User, "run both"),
                                            call_turn({{"call_a", "alpha"}, {"call_b", "beta"}})});
    store.put(stored_parent(context));

    const Json reordered_body = {
        {"model", "m"},
        {"previous_response_id", "resp_parent"},
        {"input",
         Json::array(
             {Json{{"type", "function_call_output"}, {"call_id", "call_b"}, {"output", "B"}},
              Json{{"type", "function_call_output"}, {"call_id", "call_a"}, {"output", "A"}}})}};
    const OpenAIResponsesCreateRequest request =
        parse_openai_responses_create_request(reordered_body, limits());
    const OpenAIResponsesResolvedPrompt resolved =
        resolve_openai_responses_prompt(request.prompt, store);
    int failures = 0;
    failures += check(resolved.generation.messages.size() == 4 &&
                          resolved.generation.messages[2].tool_call_id == "call_a" &&
                          resolved.generation.messages[3].tool_call_id == "call_b",
                      "complete tool results are normalized to declaration order");
    failures += check(resolved.generation.preserve_thinking == true &&
                          !resolved.preserve_thinking_semantic_change,
                      "parent continuation inherits prompt semantics");
    {
        // DR-688: an explicit false after a parent without the setting (off in effect) is no change; true is one.
        OpenAIResponsesStore unset_store(4, 1ULL << 20);
        StoredOpenAIResponse unset = stored_parent(append_openai_response_context({}, {text_turn(infernix::ChatRole::User, "hi")}));
        unset.preserve_thinking.reset();
        unset_store.put(std::move(unset));
        for (const bool explicit_value : {false, true}) {
            const OpenAIResponsesCreateRequest child = parse_openai_responses_create_request(
                Json{{"model", "m"}, {"previous_response_id", "resp_parent"}, {"input", "again"},
                     {"preserve_thinking", explicit_value}},
                limits());
            const OpenAIResponsesResolvedPrompt changed = resolve_openai_responses_prompt(child.prompt, unset_store);
            failures += check(changed.preserve_thinking_semantic_change == explicit_value,
                              "preserve_thinking change against an unset parent is misreported");
        }
    }

    Json partial     = reordered_body;
    partial["input"] = Json::array(
        {Json{{"type", "function_call_output"}, {"call_id", "call_b"}, {"output", "B"}}});
    const OpenAIResponsesCreateRequest invalid =
        parse_openai_responses_create_request(partial, limits());
    failures += check(api_code([&] {
                          (void)resolve_openai_responses_prompt(invalid.prompt, store);
                      }) == "invalid_tool_history",
                      "non-prefix partial tool results are rejected");

    Json unknown     = reordered_body;
    unknown["input"] = Json::array(
        {Json{{"type", "function_call_output"}, {"call_id", "call_unknown"}, {"output", "x"}}});
    const OpenAIResponsesCreateRequest unknown_request =
        parse_openai_responses_create_request(unknown, limits());
    failures += check(api_code([&] {
                          (void)resolve_openai_responses_prompt(unknown_request.prompt, store);
                      }) == "invalid_tool_history",
                      "unknown tool result call_id is rejected");

    OpenAIResponsesCreateRequest missing_parent = request;
    missing_parent.prompt.previous_response_id  = "resp_missing";
    failures += check(api_code([&] {
                          (void)resolve_openai_responses_prompt(missing_parent.prompt, store);
                      }) == "response_not_found",
                      "missing parent response is reported precisely");
    return failures;
}

int test_response_object() {
    const OpenAIResponsesCreateRequest request = parse_openai_responses_create_request(
        Json{{"model", "m"},
             {"input", "hello"},
             {"include", Json::array({"reasoning.encrypted_content"})},
             {"reasoning", Json{{"effort", "low"}, {"summary", "concise"}}},
             {"store", true}},
        limits());
    OpenAIResponsesRuntimeValues runtime;
    runtime.temperature = 0.6F;
    runtime.top_p       = 0.95F;
    const BuiltOpenAIResponse built =
        make_openai_response_object("resp_test", 123, request, runtime, sample_outcome());
    const Json& response = built.body;
    int failures         = 0;
    failures += check(response.at("temperature") == 0.6 && response.at("top_p") == 0.95, "the sampling settings come back as they were sent");
    const Json summary =
        Json::array({Json{{"type", "summary_text"}, {"text", kReasoningSummaryPlaceholder}}});
    failures += check(response.at("object") == "response" && response.at("status") == "completed" &&
                          response.at("completed_at").is_number_integer(),
                      "completed response has a completion timestamp");
    failures +=
        check(response.at("reasoning").at("summary") == "concise" &&
                  json_unordered_eq(response.at("output")[0].at("summary"), summary) &&
                  response.at("output")[0].at("content")[0].at("text") == "thought" &&
                  response.at("output")[0].at("encrypted_content") == "infernix-reasoning:thought",
              "reasoning placeholders preserve raw reasoning in both replays");
    failures += check(response.at("max_output_tokens").is_null(),
                      "omitted output budget remains null in the response");
    failures += check(response.at("output").size() == 2 &&
                          response.at("output")[0].at("type") == "reasoning" &&
                          response.at("output")[1].at("type") == "message",
                      "reasoning and message are emitted as typed output Items");
    failures += check(
        response.at("usage").at("input_tokens_details").at("cached_tokens") == 4 &&
            response.at("usage").at("output_tokens") == 7 &&
            response.at("usage").at("output_tokens_details").at("reasoning_tokens") == 3 &&
            response.at("usage").at("total_tokens") == 18 && built.output_history.size() == 1 &&
            built.output_history[0].reasoning_content == "thought",
        "summary placeholder does not enter usage or persisted reasoning history");

    const OpenAIResponsesCreateRequest omitted_request = parse_openai_responses_create_request(
        Json{{"model", "m"}, {"input", "hello"}, {"store", false}}, limits());
    const BuiltOpenAIResponse omitted_summary = make_openai_response_object(
        "resp_omitted_summary", 123, omitted_request, runtime, sample_outcome());
    failures += check(omitted_summary.body.at("reasoning").at("summary").is_null() &&
                          omitted_summary.body.at("output")[0].at("summary").empty() &&
                          !omitted_summary.body.at("output")[0].contains("encrypted_content"),
                      "omitted reasoning output options retain the default Item shape");

    GenerationOutcome answer_only = sample_outcome();
    answer_only.reasoning.clear();
    answer_only.reasoning_tokens = 0;
    const BuiltOpenAIResponse without_reasoning =
        make_openai_response_object("resp_answer_only", 123, request, runtime, answer_only);
    failures += check(without_reasoning.body.at("reasoning").at("summary") == "concise" &&
                          without_reasoning.body.at("output").size() == 1 &&
                          without_reasoning.body.at("output")[0].at("type") == "message",
                      "requested summary does not invent a reasoning Item");

    GenerationOutcome incomplete = sample_outcome();
    incomplete.text.clear();
    incomplete.finish_reason = infernix::FinishReason::OutputLimit;
    const BuiltOpenAIResponse limited =
        make_openai_response_object("resp_limit", 123, request, runtime, incomplete);
    failures += check(limited.body.at("status") == "incomplete" &&
                          limited.body.at("completed_at").is_null() &&
                          limited.body.at("output").size() == 1 &&
                          limited.body.at("output")[0].at("type") == "reasoning" &&
                          limited.body.at("output")[0].at("encrypted_content") == "infernix-reasoning:thought",
                      "reasoning-only incomplete output does not invent an empty message");

    GenerationOutcome tools = sample_outcome();
    tools.text.clear();
    tools.reasoning.clear();
    tools.tool_calls.push_back(
        infernix::GeneratedToolCall{.name = "weather", .arguments_json = R"({"city":"Paris"})"});
    const BuiltOpenAIResponse tool_response =
        make_openai_response_object("resp_tool", 123, request, runtime, tools);
    const Json& item = tool_response.body.at("output").at(0);
    failures += check(item.at("type") == "function_call" &&
                          item.at("call_id").get<std::string>().starts_with("call_") &&
                          tool_response.output_history[0].tool_calls[0].id ==
                              item.at("call_id").get<std::string>(),
                      "wire and continuation history share one stable function call_id");
    tools.finish_reason = infernix::FinishReason::OutputLimit;
    const auto partial  = make_openai_response_object("resp_partial", 123, request, runtime, tools);
    failures +=
        check(partial.body.at("status") == "incomplete" && partial.body.at("output").size() == 1 &&
                  partial.body.at("output")[0].at("arguments") == R"({"city":"Paris"})",
              "truncation lost a completed call or hid the incomplete response");
    OpenAIResponsesEventStream stream("resp_partial_stream", 123, request, runtime);
    (void)stream.start();
    const auto finish   = stream.finish(tools);
    const auto terminal = parse_event(stream.terminal(finish.response));
    failures += check(terminal.at("type") == "response.incomplete" &&
                          terminal.at("response").at("output")[0].at("type") == "function_call",
                      "streamed completed call hid a later truncation");
    return failures;
}

// A constrained function call streams its Item as it is generated: added when named (the message
// Item completes first), its argument deltas, then `.done` and output_item.done when the call
// completes. finish repeats nothing and the terminal Response carries the streamed ids. A call the
// output limit cut ends with an incomplete Item in the terminal output, not in the stored history.
int test_streamed_function_calls() {
    const OpenAIResponsesCreateRequest request = parse_openai_responses_create_request(
        Json{{"model", "m"},
             {"input", "weather?"},
             {"stream", true},
             {"tools", Json::array({Json{{"type", "function"},
                                         {"name", "weather"},
                                         {"parameters", Json{{"type", "object"},
                                                             {"properties", Json{{"city", Json{{"type", "string"}}}}}}}}})}},
        limits());
    OpenAIResponsesEventStream stream("resp_streamed_call", 1, request, {});
    std::vector<std::string> wire = stream.start();
    const auto append = [&](const std::vector<std::string>& next) { wire.insert(wire.end(), next.begin(), next.end()); };
    append(stream.content_delta("Checking."));
    append(stream.tool_call_delta({.index = 0, .name = "weather", .arguments = R"({"city":"Pa)"}));
    append(stream.tool_call_delta({.index = 0, .arguments = R"(ris"})", .complete = true}));
    GenerationOutcome outcome;
    outcome.text          = "Checking.";
    outcome.finish_reason = infernix::FinishReason::StopToken;
    outcome.tool_calls    = {{.name = "weather", .arguments_json = R"({"city":"Paris"})"}};
    const OpenAIResponsesStreamFinish finish = stream.finish(outcome);
    append(finish.events_before_terminal);
    wire.push_back(stream.terminal(finish.response));

    int failures                    = 0;
    std::uint64_t expected_sequence = 0;
    std::vector<std::string> types;
    std::string deltas;
    std::string item_id;
    std::string call_id;
    for (const std::string& event_wire : wire) {
        const Json event       = parse_event(event_wire);
        const std::string type = event.at("type").get<std::string>();
        types.push_back(type);
        failures += check(event.at("sequence_number") == expected_sequence++, "streamed call events lost their sequence");
        if (type == "response.output_item.added" && event.at("item").at("type") == "function_call") {
            item_id = event.at("item").at("id").get<std::string>();
            call_id = event.at("item").at("call_id").get<std::string>();
        } else if (type == "response.function_call_arguments.delta") {
            failures += check(event.at("item_id") == item_id, "an argument delta named another Item");
            deltas += event.at("delta").get<std::string>();
        }
    }
    const std::vector<std::string> expected = {"response.created",
                                               "response.in_progress",
                                               "response.output_item.added",
                                               "response.content_part.added",
                                               "response.output_text.delta",
                                               "response.output_text.done",
                                               "response.content_part.done",
                                               "response.output_item.done",
                                               "response.output_item.added",
                                               "response.function_call_arguments.delta",
                                               "response.function_call_arguments.delta",
                                               "response.function_call_arguments.done",
                                               "response.output_item.done",
                                               "response.completed"};
    const Json& output = finish.response.body.at("output");
    failures += check(types == expected && deltas == R"({"city":"Paris"})" && item_id.starts_with("fc_") &&
                          output.size() == 2 && output[1].at("id") == item_id && output[1].at("call_id") == call_id &&
                          output[1].at("arguments") == R"({"city":"Paris"})" &&
                          finish.response.output_history.at(0).tool_calls.at(0).id == call_id,
                      "a streamed function call lost its event lifecycle, was repeated or changed ids");

    OpenAIResponsesEventStream cut("resp_cut_call", 1, request, {});
    (void)cut.start();
    (void)cut.tool_call_delta({.index = 0, .name = "weather", .arguments = R"({"city":"Pa)"});
    GenerationOutcome cut_outcome;
    cut_outcome.finish_reason             = infernix::FinishReason::OutputLimit;
    const OpenAIResponsesStreamFinish cut_finish = cut.finish(cut_outcome);
    const Json& cut_output                       = cut_finish.response.body.at("output");
    failures += check(cut_finish.response.body.at("status") == "incomplete" && cut_output.size() == 1 &&
                          cut_output[0].at("status") == "incomplete" &&
                          cut_output[0].at("arguments") == R"({"city":"Pa)" &&
                          cut_finish.response.output_history.empty() &&
                          parse_event(cut_finish.events_before_terminal.back()).at("item").at("status") == "incomplete",
                      "a cut streamed call was dropped, completed or stored");

    // DR-108: a message a cut call follows was closed completed when the call began; the final output keeps that.
    OpenAIResponsesEventStream text_then_cut("resp_text_then_cut", 1, request, {});
    (void)text_then_cut.start();
    (void)text_then_cut.content_delta("Let me check.");
    (void)text_then_cut.tool_call_delta({.index = 0, .name = "weather", .arguments = R"({"city":"Pa)"});
    GenerationOutcome text_then_cut_outcome;
    text_then_cut_outcome.text          = "Let me check.";
    text_then_cut_outcome.finish_reason = infernix::FinishReason::OutputLimit;
    const OpenAIResponsesStreamFinish text_then_cut_finish = text_then_cut.finish(text_then_cut_outcome);
    const Json& text_then_cut_output                       = text_then_cut_finish.response.body.at("output");
    failures += check(text_then_cut_output.size() == 2 && text_then_cut_output[0].at("type") == "message" &&
                          text_then_cut_output[0].at("status") == "completed" &&
                          text_then_cut_output[1].at("status") == "incomplete",
                      "a message closed before a cut call was reported incomplete");

    // A call the limit cut behind a whole one: the first stays completed and is the history's, the second ends incomplete,
    // and no event names an Item that is not open.
    OpenAIResponsesEventStream second_cut("resp_second_cut", 1, request, {});
    std::vector<std::string> second_wire = second_cut.start();
    const auto send = [&](const std::vector<std::string>& next) { second_wire.insert(second_wire.end(), next.begin(), next.end()); };
    send(second_cut.tool_call_delta({.index = 0, .name = "weather", .arguments = R"({"city":"Paris"})"}));
    send(second_cut.tool_call_delta({.index = 0, .complete = true}));
    send(second_cut.tool_call_delta({.index = 1, .name = "weather", .arguments = R"({"city":"Ro)"}));
    GenerationOutcome second_cut_outcome;
    second_cut_outcome.finish_reason                     = infernix::FinishReason::OutputLimit;
    second_cut_outcome.tool_calls                        = {{.name = "weather", .arguments_json = R"({"city":"Paris"})"}};
    const OpenAIResponsesStreamFinish second_cut_finish  = second_cut.finish(second_cut_outcome);
    send(second_cut_finish.events_before_terminal);
    std::string open_item;
    int items = 0;
    for (const std::string& event_wire : second_wire) {
        const Json event       = parse_event(event_wire);
        const std::string type = event.at("type").get<std::string>();
        if (type == "response.output_item.added") {
            failures += check(open_item.empty(), "a call's Item was added while another was open");
            open_item = event.at("item").at("id").get<std::string>();
            ++items;
        } else if (type == "response.output_item.done") {
            failures += check(event.at("item").at("id") == open_item, "an Item that was not open was done");
            open_item.clear();
        } else if (event.contains("item_id")) {
            failures += check(event.at("item_id") == open_item, "an event named an Item that was not open");
        }
    }
    const Json& second_cut_output = second_cut_finish.response.body.at("output");
    failures += check(items == 2 && open_item.empty() && second_cut_finish.response.body.at("status") == "incomplete" &&
                          second_cut_output.size() == 2 && second_cut_output[0].at("status") == "completed" &&
                          second_cut_output[0].at("arguments") == R"({"city":"Paris"})" &&
                          second_cut_output[1].at("type") == "function_call" && second_cut_output[1].at("status") == "incomplete" &&
                          second_cut_output[1].at("arguments") == R"({"city":"Ro)" &&
                          second_cut_finish.response.output_history.size() == 1 &&
                          second_cut_finish.response.output_history[0].tool_calls.size() == 1,
                      "a call cut behind a whole one was dropped, completed or stored");
    return failures;
}

int test_sse_sequence_and_failures() {
    OpenAIResponsesCreateRequest request =
        parse_openai_responses_create_request(Json{{"model", "m"},
                                                   {"input", "hello"},
                                                   {"include", Json::array(
                                                                   {"reasoning.encrypted_content"})},
                                                   {"reasoning", Json{{"summary", "detailed"}}},
                                                   {"stream", true}},
                                              limits());
    OpenAIResponsesEventStream encoder("resp_stream", 123, request, {});
    std::vector<std::string> wire = encoder.start();
    std::vector<std::string> next = encoder.reasoning_delta("thought");
    wire.insert(wire.end(), next.begin(), next.end());
    next = encoder.content_delta("ans");
    wire.insert(wire.end(), next.begin(), next.end());
    auto outcome       = sample_outcome();
    outcome.constraint = infernix::ConstraintObservation{
        .branch = infernix::ConstraintOutputBranch::Content, .complete = true, .terminated = true};
    OpenAIResponsesStreamFinish finish = encoder.finish(outcome);
    wire.insert(wire.end(), finish.events_before_terminal.begin(),
                finish.events_before_terminal.end());
    wire.push_back(encoder.terminal(finish.response));

    int failures                    = 0;
    std::uint64_t expected_sequence = 0;
    std::string text_deltas;
    std::string summary_deltas;
    std::string reasoning_id;
    std::vector<std::string> event_types;
    const Json summary =
        Json::array({Json{{"type", "summary_text"}, {"text", kReasoningSummaryPlaceholder}}});
    for (const std::string& event : wire) {
        failures += check(event.find("[DONE]") == std::string::npos,
                          "Responses stream does not use Chat [DONE]");
        const Json payload     = parse_event(event);
        const std::string type = payload.at("type").get<std::string>();
        event_types.push_back(type);
        failures += check(payload.at("sequence_number") == expected_sequence++,
                          "SSE sequence numbers are contiguous");
        if (type == "response.output_item.added" && payload.at("item").at("type") == "reasoning") {
            reasoning_id = payload.at("item").at("id").get<std::string>();
            failures += check(payload.at("output_index") == 0 &&
                                  json_unordered_eq(payload.at("item").at("summary"), summary) &&
                                  !payload.at("item").contains("encrypted_content"),
                              "reasoning output_item.added defers raw encrypted content");
        } else if (type == "response.output_item.done" &&
                   payload.at("item").at("type") == "reasoning") {
            failures += check(payload.at("output_index") == 0 &&
                                  payload.at("item").at("id") == reasoning_id &&
                                  json_unordered_eq(payload.at("item").at("summary"), summary) &&
                                  payload.at("item").at("encrypted_content") == "infernix-reasoning:thought",
                              "reasoning output_item.done carries the complete raw mirror");
        } else if (type.starts_with("response.reasoning_summary_")) {
            failures +=
                check(payload.at("item_id") == reasoning_id && payload.at("output_index") == 0 &&
                          payload.at("summary_index") == 0,
                      "reasoning summary events retain stable Item indices");
            if (type == "response.reasoning_summary_part.added") {
                failures +=
                    check(json_unordered_eq(payload.at("part"),
                                            Json{{"type", "summary_text"}, {"text", ""}}),
                          "reasoning summary part starts empty");
            } else if (type == "response.reasoning_summary_text.delta") {
                summary_deltas += payload.at("delta").get<std::string>();
            } else if (type == "response.reasoning_summary_text.done") {
                failures += check(payload.at("text") == kReasoningSummaryPlaceholder,
                                  "reasoning summary text done carries the placeholder");
            } else if (type == "response.reasoning_summary_part.done") {
                failures += check(json_unordered_eq(payload.at("part"), summary.at(0)),
                                  "reasoning summary part done carries the placeholder");
            }
        }
        if (type == "response.output_text.delta") {
            text_deltas += payload.at("delta").get<std::string>();
        }
    }
    const std::vector<std::string> expected_types = {"response.created",
                                                     "response.in_progress",
                                                     "response.output_item.added",
                                                     "response.reasoning_summary_part.added",
                                                     "response.reasoning_summary_text.delta",
                                                     "response.reasoning_summary_text.done",
                                                     "response.reasoning_summary_part.done",
                                                     "response.content_part.added",
                                                     "response.reasoning_text.delta",
                                                     "response.reasoning_text.done",
                                                     "response.content_part.done",
                                                     "response.output_item.done",
                                                     "response.output_item.added",
                                                     "response.content_part.added",
                                                     "response.output_text.delta",
                                                     "response.output_text.delta",
                                                     "response.output_text.done",
                                                     "response.content_part.done",
                                                     "response.output_item.done",
                                                     "response.completed"};
    failures +=
        check(event_types == expected_types && summary_deltas == kReasoningSummaryPlaceholder,
              "SSE emits the complete reasoning summary lifecycle in order");
    failures += check(
        parse_event(wire.front()).at("type") == "response.created" &&
            parse_event(wire.back()).at("type") == "response.completed" &&
            parse_event(wire.back()).at("response").at("reasoning").at("summary") == "detailed" &&
            json_unordered_eq(
                parse_event(wire.back()).at("response").at("output")[0].at("summary"),
                summary) &&
            parse_event(wire.back())
                    .at("response")
                    .at("output")[0]
                    .at("encrypted_content") == "infernix-reasoning:thought" &&
            text_deltas == "answer",
        "SSE starts, reconstructs output, and terminates canonically");
    failures +=
        check(parse_event(wire.back())["response"]["constraint"]["complete"] == true &&
                  parse_event(wire.back())["response"]["constraint"]["terminated"] == true &&
                  !parse_event(wire.front())["response"].contains("constraint"),
              "Responses constraint state must appear in the terminal response");

    OpenAIResponsesCreateRequest no_summary_request = parse_openai_responses_create_request(
        Json{{"model", "m"}, {"input", "hello"}, {"stream", true}}, limits());
    OpenAIResponsesEventStream no_summary_stream("resp_no_summary", 123, no_summary_request, {});
    std::vector<std::string> no_summary_wire = no_summary_stream.start();
    next                                     = no_summary_stream.reasoning_delta("thought");
    no_summary_wire.insert(no_summary_wire.end(), next.begin(), next.end());
    OpenAIResponsesStreamFinish no_summary_finish = no_summary_stream.finish(sample_outcome());
    no_summary_wire.insert(no_summary_wire.end(), no_summary_finish.events_before_terminal.begin(),
                           no_summary_finish.events_before_terminal.end());
    bool saw_summary_event = false;
    bool saw_empty_summary = false;
    bool saw_encrypted_content = false;
    for (const std::string& event : no_summary_wire) {
        const Json payload     = parse_event(event);
        const std::string type = payload.at("type").get<std::string>();
        saw_summary_event = saw_summary_event || type.starts_with("response.reasoning_summary_");
        if ((type == "response.output_item.added" || type == "response.output_item.done") &&
            payload.at("item").at("type") == "reasoning") {
            saw_empty_summary = payload.at("item").at("summary").empty();
            saw_encrypted_content =
                saw_encrypted_content || payload.at("item").contains("encrypted_content");
        }
    }
    failures += check(!saw_summary_event && saw_empty_summary && !saw_encrypted_content,
                      "omitted reasoning options emit neither summary nor encrypted placeholders");

    OpenAIResponsesEventStream failed("resp_failed", 123, std::move(request), {});
    (void)failed.start();
    const Json failure = parse_event(failed.failed(
        ApiError{.status = 500, .type = "server_error", .message = "stopped", .code = "stopped"}));
    failures += check(failure.at("type") == "response.failed" &&
                          failure.at("response").at("status") == "failed" &&
                          failure.at("response").at("completed_at").is_null(),
                      "runtime failure uses response.failed with no completion timestamp");

    OpenAIResponsesCreateRequest cancelled_request = parse_openai_responses_create_request(
        Json{{"model", "m"}, {"input", "hello"}, {"stream", true}}, limits());
    OpenAIResponsesEventStream cancelled("resp_cancelled", 123, cancelled_request, {});
    (void)cancelled.start();
    GenerationOutcome cancelled_outcome;
    cancelled_outcome.finish_reason                    = infernix::FinishReason::Cancelled;
    const OpenAIResponsesStreamFinish cancelled_finish = cancelled.finish(cancelled_outcome);
    const Json cancelled_terminal = parse_event(cancelled.terminal(cancelled_finish.response));
    failures += check(cancelled_terminal.at("type") == "response.failed" &&
                          cancelled_terminal.at("response").at("status") == "cancelled",
                      "cancelled generation uses the protocol terminal failure event");

    // A store refusal or a terminal render failure after finish(): the withheld frames are discarded and the one
    // failure frame follows the last delivered number; a later success terminal is never needed.
    const auto sequence_of = [](const std::string& event) {
        return parse_event(event).at("sequence_number").get<std::uint64_t>();
    };
    const ApiError refusal{
        .status = 500, .type = "server_error", .message = "full", .code = "full"};
    for (const bool terminal_built : {false, true, false}) {
        OpenAIResponsesEventStream late("resp_late", 123, cancelled_request, {});
        std::vector<std::string> delivered = late.start();
        std::vector<std::string> deltas    = late.reasoning_delta("thought");
        delivered.insert(delivered.end(), deltas.begin(), deltas.end());
        deltas = late.content_delta("ans");
        delivered.insert(delivered.end(), deltas.begin(), deltas.end());
        const OpenAIResponsesStreamFinish withheld = late.finish(sample_outcome());
        failures += check(!withheld.events_before_terminal.empty(), "the finish withholds completion frames");
        std::string failure_wire;
        if (terminal_built) {
            // The terminal serialises, then the store refuses.
            (void)late.terminal(withheld.response);
            failure_wire = late.failed(refusal);
        } else {
            // The terminal fails to serialise (an invalid UTF-8 string), once.
            BuiltOpenAIResponse broken = withheld.response;
            broken.body["output"]      = Json::array({Json{{"text", std::string("\xff")}}});
            bool threw                 = false;
            try {
                (void)late.terminal(broken);
            } catch (const std::exception&) { threw = true; }
            failures += check(threw, "an unserialisable terminal throws");
            failure_wire = late.failed(refusal);
        }
        failures += check(parse_event(failure_wire).at("type") == "response.failed" &&
                              sequence_of(failure_wire) == delivered.size(),
                          "the failure frame follows the last delivered sequence number");
        bool again = false;
        try {
            (void)late.failed(refusal);
        } catch (const std::logic_error&) { again = true; }
        failures += check(again, "one failure terminal only");
    }

    // A delta frame that fails to serialise (an invalid UTF-8 string) is not delivered: the failure frame that ends the
    // stream follows the last delivered number, and the next delta continues it.
    for (const bool reasoning : {false, true}) {
        OpenAIResponsesEventStream broken("resp_delta", 123, cancelled_request, {});
        std::vector<std::string> delivered = broken.start();
        std::vector<std::string> deltas    = broken.content_delta("ans");
        delivered.insert(delivered.end(), deltas.begin(), deltas.end());
        bool threw = false;
        try {
            (void)(reasoning ? broken.reasoning_delta(std::string("\xff")) : broken.content_delta(std::string("\xff")));
        } catch (const std::exception&) { threw = true; }
        failures += check(threw, "an unserialisable delta throws");
        const std::string failure_wire = broken.failed(refusal);
        failures += check(sequence_of(failure_wire) == delivered.size(),
                          "a failed delta frame leaves no gap before the failure frame");
    }

    // The ordinary completion is numbered after the finish's frames and ends the stream.
    {
        OpenAIResponsesEventStream ok("resp_ok", 123, cancelled_request, {});
        std::vector<std::string> wire = ok.start();
        const OpenAIResponsesStreamFinish done = ok.finish(sample_outcome());
        wire.insert(wire.end(), done.events_before_terminal.begin(), done.events_before_terminal.end());
        wire.push_back(ok.terminal(done.response));
        for (std::size_t i = 0; i < wire.size(); ++i) {
            failures += check(sequence_of(wire[i]) == i, "a completed stream is numbered contiguously");
        }
        bool twice = false;
        try {
            (void)ok.terminal(done.response);
        } catch (const std::logic_error&) { twice = true; }
        failures += check(twice, "one success terminal only");
    }
    return failures;
}

// A streamed Response refused before its generation (a prompt over the context limit) is a whole
// event stream: created, in_progress, then failed with the error's code and message, numbered from
// zero, every event the same Response. Codex compacts its conversation on exactly this failure.
// A quiet stream's heartbeat (UE-05) is `response.in_progress` again: the response in progress, the next sequence
// number, between the stream's other events; nothing before the start or after the finish.
// A model that thinks in several blocks (Inkling 2) streams reasoning, text, reasoning, text: the late reasoning is a
// reasoning Item of its own after the message Item (never a delta for the closed first Item), closed when text follows;
// the completed response lists exactly the streamed Items, each with its own text (the message the joined text), and
// sent back as input it gives the turn's joined reasoning. With encrypted reasoning requested, each Item carries its
// own text.
// A cut turn that reopened thinking (reasoning, text, reasoning, text, reasoning, then the output limit): each
// reasoning Item's status in the terminal response is the one its output_item.done carried: completed for the late
// Item that text followed, incomplete for the one the limit cut.
int test_late_reasoning_incomplete() {
    OpenAIResponsesCreateRequest request =
        parse_openai_responses_create_request(Json{{"model", "m"}, {"input", "hello"}, {"stream", true}}, limits());
    OpenAIResponsesEventStream encoder("resp_late_incomplete", 1, request, {});
    std::vector<std::string> wire = encoder.start();
    for (std::vector<std::string> next : {encoder.reasoning_delta("first"), encoder.content_delta("A"),
                                          encoder.reasoning_delta("second"), encoder.content_delta("B"),
                                          encoder.reasoning_delta("third")}) {
        wire.insert(wire.end(), next.begin(), next.end());
    }
    GenerationOutcome outcome = sample_outcome();
    outcome.reasoning         = "firstsecondthird";
    outcome.text              = "AB";
    outcome.finish_reason     = infernix::FinishReason::OutputLimit;
    const OpenAIResponsesStreamFinish finish = encoder.finish(outcome);
    wire.insert(wire.end(), finish.events_before_terminal.begin(), finish.events_before_terminal.end());
    std::map<std::string, std::string> done_status;
    for (const std::string& event : wire) {
        const Json payload = parse_event(event);
        if (payload.at("type") == "response.output_item.done" && payload.at("item").at("type") == "reasoning") {
            done_status[payload.at("item").at("id").get<std::string>()] = payload.at("item").at("status").get<std::string>();
        }
    }
    int failures       = 0;
    const Json& output = finish.response.body.at("output");
    std::vector<std::string> listed;
    for (const Json& item : output) {
        if (item.at("type") != "reasoning") { continue; }
        const std::string id = item.at("id").get<std::string>();
        listed.push_back(item.at("status").get<std::string>());
        failures += check(done_status.contains(id) && done_status[id] == item.at("status").get<std::string>(),
                          "late reasoning, cut turn: Item " + id + "'s terminal status is its output_item.done's");
    }
    failures += check(listed == std::vector<std::string>{"completed", "completed", "incomplete"},
                      "late reasoning, cut turn: completed, completed, then the cut Item incomplete");
    return failures;
}

int test_late_reasoning_stream() {
    OpenAIResponsesCreateRequest request = parse_openai_responses_create_request(
        Json{{"model", "m"},
             {"input", "hello"},
             {"include", Json::array({"reasoning.encrypted_content"})},
             {"stream", true}},
        limits());
    OpenAIResponsesEventStream encoder("resp_late_reasoning", 1, request, {});
    std::vector<std::string> wire = encoder.start();
    for (std::vector<std::string> next : {encoder.reasoning_delta("first"), encoder.content_delta("A"),
                                          encoder.reasoning_delta("second"), encoder.content_delta("B")}) {
        wire.insert(wire.end(), next.begin(), next.end());
    }
    GenerationOutcome outcome = sample_outcome();
    outcome.reasoning         = "firstsecond";
    outcome.text              = "AB";
    const OpenAIResponsesStreamFinish finish = encoder.finish(outcome);
    wire.insert(wire.end(), finish.events_before_terminal.begin(), finish.events_before_terminal.end());

    int failures = 0;
    std::vector<std::string> added_ids;
    std::map<std::string, int> added_index;
    std::map<std::string, std::string> deltas, done_text;
    std::set<std::string> done;
    for (const std::string& event : wire) {
        const Json payload     = parse_event(event);
        const std::string type = payload.at("type").get<std::string>();
        if (type == "response.output_item.added") {
            const std::string id = payload.at("item").at("id").get<std::string>();
            added_ids.push_back(id);
            added_index[id] = payload.at("output_index").get<int>();
        } else if (type == "response.reasoning_text.delta") {
            const std::string id = payload.at("item_id").get<std::string>();
            failures += check(!done.contains(id), "a reasoning delta was sent for an Item already done");
            deltas[id] += payload.at("delta").get<std::string>();
        } else if (type == "response.output_item.done") {
            const std::string id = payload.at("item").at("id").get<std::string>();
            done.insert(id);
            if (payload.at("item").at("type") == "reasoning") {
                done_text[id] = payload.at("item").at("content").at(0).at("text").get<std::string>();
            }
        }
    }
    const Json& output = finish.response.body.at("output");
    failures += check(added_ids.size() == 3 && output.size() == 3, "late reasoning: three Items streamed and listed");
    if (added_ids.size() == 3 && output.size() == 3) {
        failures += check(output[0].at("type") == "reasoning" && output[1].at("type") == "message" &&
                              output[2].at("type") == "reasoning",
                          "late reasoning: the completed output is reasoning, message, reasoning");
        for (std::size_t i = 0; i < 3; ++i) {
            const std::string id = output[i].at("id").get<std::string>();
            failures += check(added_index.contains(id) && added_index[id] == static_cast<int>(i) && done.contains(id),
                              "late reasoning: completed Item " + std::to_string(i) + " is the streamed one, in place");
        }
        const std::string first_id = output[0].at("id").get<std::string>();
        const std::string late_id  = output[2].at("id").get<std::string>();
        failures += check(done_text[first_id] == "first" && done_text[late_id] == "second" &&
                              deltas[first_id] == "first" && deltas[late_id] == "second" &&
                              output[0].at("content").at(0).at("text") == "first" &&
                              output[2].at("content").at(0).at("text") == "second" &&
                              output[0].at("encrypted_content") == "infernix-reasoning:first" &&
                              output[2].at("encrypted_content") == "infernix-reasoning:second" &&
                              output[1].at("content").at(0).at("text") == "AB",
                          "late reasoning: each Item holds its own text, the message the joined text");
        Json input = output;
        input.push_back(Json{{"type", "message"}, {"role", "user"}, {"content", "next"}});
        const OpenAIResponsesCreateRequest next =
            parse_openai_responses_create_request(Json{{"model", "m"}, {"input", input}}, limits());
        failures += check(next.prompt.input_turns.size() == 2 &&
                              next.prompt.input_turns[0].reasoning_content == "firstsecond",
                          "late reasoning: the streamed output sent back joins the turn's reasoning");
    }
    // Without late reasoning the stream is unchanged: one reasoning Item, then the message.
    OpenAIResponsesEventStream plain("resp_plain_reasoning", 1, request, {});
    (void)plain.start();
    (void)plain.reasoning_delta("thought");
    (void)plain.content_delta("answer");
    const Json& plain_output = plain.finish(sample_outcome()).response.body.at("output");
    failures += check(plain_output.size() == 2 && plain_output[0].at("type") == "reasoning" &&
                          plain_output[0].at("content").at(0).at("text") == "thought",
                      "late reasoning: an ordinary stream keeps one reasoning Item before its message");
    return failures;
}

int test_stream_keep_alive() {
    const OpenAIResponsesCreateRequest request =
        parse_openai_responses_create_request(Json{{"model", "m"}, {"input", "hi"}, {"stream", true}}, limits());
    OpenAIResponsesEventStream stream("resp_keep_alive", 1, request, {});
    int failures = check(stream.keep_alive().empty(), "a heartbeat preceded the stream's start");
    std::vector<std::string> wire = stream.start();
    wire.push_back(stream.keep_alive());
    const std::vector<std::string> delta = stream.content_delta("Hello.");
    wire.insert(wire.end(), delta.begin(), delta.end());
    wire.push_back(stream.keep_alive());
    GenerationOutcome outcome;
    outcome.text          = "Hello.";
    outcome.finish_reason = infernix::FinishReason::StopToken;
    const OpenAIResponsesStreamFinish finish = stream.finish(outcome);
    failures += check(stream.keep_alive().empty(), "a heartbeat followed the stream's finish");
    std::uint64_t sequence = 0;
    int heartbeats         = 0;
    for (const std::string& event_wire : wire) {
        const Json event = parse_event(event_wire);
        failures += check(event.at("sequence_number") == sequence++, "a heartbeat broke the event sequence");
        if (event_wire.find("response.in_progress") != std::string::npos && sequence > 2) {
            ++heartbeats;
            failures += check(event.at("type") == "response.in_progress" && event.at("response").at("id") == "resp_keep_alive" &&
                                  event.at("response").at("status") == "in_progress",
                              "a heartbeat was not the response in progress");
        }
    }
    failures += check(heartbeats == 2 && finish.response.body.at("status") == "completed",
                      "the heartbeats were not two in_progress events, or changed the response");
    return failures;
}

int test_failed_before_generation_stream() {
    const OpenAIResponsesCreateRequest request = parse_openai_responses_create_request(
        Json{{"model", "m"}, {"input", "hello"}, {"stream", true}, {"temperature", 0.5}}, limits());
    const ApiError overflow = request_error_to_api_error(infernix::RequestError(
        infernix::ContextLengthDetails{.prompt_tokens = 9000, .max_context = 8192}));
    const std::string wire =
        make_openai_failed_response_stream("resp_overflow", 123, request, {.temperature = 0.5F}, overflow);

    std::vector<Json> events;
    for (std::size_t begin = 0; begin < wire.size();) {
        const std::size_t end = wire.find("\n\n", begin);
        if (end == std::string::npos) { break; }
        events.push_back(parse_event(wire.substr(begin, end + 2 - begin)));
        begin = end + 2;
    }
    int failures = 0;
    failures += check(events.size() == 3 && wire.ends_with("\n\n"),
                      "a refused streamed Response is not three framed events");
    if (events.size() != 3) { return failures; }
    const std::vector<std::string> types = {"response.created", "response.in_progress",
                                            "response.failed"};
    for (std::size_t index = 0; index < events.size(); ++index) {
        failures += check(events[index].at("type") == types[index] &&
                              events[index].at("sequence_number") == index &&
                              events[index].at("response").at("id") == "resp_overflow" &&
                              events[index].at("response").at("output").empty(),
                          "a refused streamed Response's events are out of order or misnumbered");
    }
    const Json& failed = events[2].at("response");
    failures += check(events[0].at("response").at("status") == "in_progress" &&
                          failed.at("status") == "failed" && failed.at("completed_at").is_null() &&
                          failed.at("usage").is_null() && failed.at("temperature") == 0.5 &&
                          failed.at("error").at("code") == "context_length_exceeded" &&
                          failed.at("error").at("message") == overflow.message &&
                          overflow.message.starts_with("This model's maximum context length is 8192"),
                      "a refused streamed Response lost the context error Codex compacts on");
    return failures;
}

// audit 2026-11-18 F-23: an allowed_tools entry naming a declared function as a custom tool is a wrong tool choice
// (invalid_tool_choice, it was duplicate_tool_name), and a loaded namespace whose description is not a string is
// refused as in the tools array (it was ignored).
int test_tool_choice_kind_and_loaded_namespace() {
    Json choice = {{"model", "m"},
                   {"input", "x"},
                   {"tools", Json::array({{{"type", "function"}, {"name", "lookup"},
                                           {"parameters", {{"type", "object"}}}}})},
                   {"tool_choice", {{"type", "allowed_tools"}, {"mode", "auto"},
                                    {"tools", Json::array({{{"type", "custom"}, {"name", "lookup"}}})}}}};
    const ApiError kind = api_error([&] { (void)parse_openai_responses_create_request(choice, limits()); });
    Json loaded = {{"model", "m"},
                   {"input", Json::array({Json{{"type", "message"}, {"role", "user"}, {"content", "x"}},
                                          Json{{"type", "additional_tools"},
                                               {"role", "developer"},
                                               {"tools", Json::array({{{"type", "namespace"},
                                                                       {"name", "crm"},
                                                                       {"description", 5},
                                                                       {"tools", Json::array()}}})}}})}};
    const ApiError described = api_error([&] { (void)parse_openai_responses_create_request(loaded, limits()); });
    int failures = check(kind.status == 400 && kind.code == "invalid_tool_choice",
                         "allowed_tools naming a function as custom was not invalid_tool_choice (" + kind.code + ")");
    failures += check(described.status == 400 && described.param == "input",
                      "a loaded namespace with a description that is not a string was accepted");
    return failures;
}

// /input_tokens refuses the tool choices create refuses (audit 2026-11-18 F-20): one naming an undeclared tool, and
// `required` with no callable tool (it returned a count while create returned 400).
int test_input_tokens_validates_tool_choice() {
    const Json base = {{"model", "m"},
                       {"input", "next"},
                       {"tools", Json::array({{{"type", "function"}, {"name", "lookup"},
                                               {"parameters", {{"type", "object"}}}}})}};
    Json undeclared           = base;
    undeclared["tool_choice"] = {{"type", "function"}, {"name", "missing"}};
    Json required             = Json{{"model", "m"}, {"input", "next"}, {"tool_choice", "required"}};
    // The choice is checked once the history's loaded tools are known, which is where create checks it too.
    OpenAIResponsesStore store(8, 1ULL << 20);
    const auto counted = [&](const Json& body) {
        return api_error([&] {
            (void)resolve_openai_responses_prompt(parse_openai_responses_input_tokens_request(body, limits()), store);
        });
    };
    const ApiError named = counted(undeclared);
    const ApiError empty = counted(required);
    int failures = check(named.status == 400 && named.param == "tool_choice",
                         "input_tokens counted a tool choice naming an undeclared tool");
    failures += check(empty.status == 400 && empty.param == "tool_choice",
                      "input_tokens counted a required tool choice with no callable tools");

    // RX-568: a tool declared only by an additional_tools Item of the input can be named.
    const Json additional = {
        {"type", "additional_tools"},
        {"role", "developer"},
        {"tools", Json::array({{{"type", "function"}, {"name", "history_tool"}, {"parameters", {{"type", "object"}}}}})}};
    Json named_history = {{"model", "m"},
                          {"input", Json::array({additional,
                                                 Json{{"type", "message"}, {"role", "user"}, {"content", "x"}}})},
                          {"tool_choice", {{"type", "function"}, {"name", "history_tool"}}}};
    failures += check(counted(named_history).status == 0, "a tool declared only in the input's history could not be named");
    named_history["tool_choice"] = {{"type", "function"}, {"name", "still_missing"}};
    failures += check(counted(named_history).param == "tool_choice", "an undeclared name passed beside loaded history");
    const ApiError created = api_error([&] {
        Json body = named_history;
        body["tool_choice"] = {{"type", "function"}, {"name", "history_tool"}};
        (void)resolve_openai_responses_prompt(parse_openai_responses_create_request(body, limits()).prompt, store);
    });
    failures += check(created.status == 0, "create refused a tool named from its input's loaded history");

    // RX-530: two different loaded definitions of one name conflict whether or not `tools` also declares it; a
    // definition equal up to member order and a written default `strict:false` is the same one (DR-184, DR-200).
    const auto loaded_lookup = [](Json parameters, std::optional<bool> strict = std::nullopt) {
        Json tool = {{"type", "function"}, {"name", "lookup"}, {"parameters", std::move(parameters)}};
        if (strict) { tool["strict"] = *strict; }
        return Json{{"type", "additional_tools"}, {"role", "developer"}, {"tools", Json::array({tool})}};
    };
    const Json one = Json::parse(R"({"type":"object","properties":{"z":{"type":"string"},"a":{"type":"string"}}})");
    const Json two = Json::parse(R"({"type":"object","properties":{"a":{"type":"string"},"z":{"type":"string"}}})");
    const Json other = Json::parse(R"({"type":"object","properties":{"q":{"type":"string"}}})");
    for (const bool declared : {false, true}) {
        const auto history = [&](const Json& second, std::optional<bool> second_strict) {
            Json body = {{"model", "m"},
                         {"input", Json::array({loaded_lookup(one), loaded_lookup(second, second_strict),
                                                Json{{"type", "message"}, {"role", "user"}, {"content", "x"}}})}};
            if (declared) {
                body["tools"] = Json::array({Json{{"type", "function"}, {"name", "lookup"}, {"parameters", one}}});
            }
            return counted(body);
        };
        const std::string where = declared ? " (declared in tools)" : " (not declared in tools)";
        failures += check(history(other, std::nullopt).code == "invalid_tool_history",
                          "two different loaded definitions did not conflict" + where);
        failures += check(history(two, std::nullopt).status == 0, "a reordered schema was a different definition" + where);
        failures += check(history(two, false).status == 0, "an explicit strict:false was a different definition" + where);
    }
    return failures;
}

// A request whose echoed members alone exceed the store is refused before it runs; one that only its output takes past
// the limit fails at commit.
int test_response_store_capacity_preflight() {
    int failures      = 0;
    const auto parsed = [](const Json& extra) {
        Json body{{"model", "m"}, {"input", "hi"}};
        body.update(extra);
        return parse_openai_responses_create_request(body, limits());
    };
    const auto preflight = [](const OpenAIResponsesCreateRequest& request, std::size_t limit) {
        const OpenAIResponsesStore store(4, limit);
        return api_error([&] { check_openai_response_capacity(store, request, {}); });
    };
    const auto refused = [](const ApiError& error) {
        return error.status == 400 && error.code == "response_store_capacity_exceeded" && error.param == "store";
    };
    const std::string large(1U << 20, ' ');
    const Json schema{{"type", "object"}, {"description", large}};
    const Json tool{{"type", "function"}, {"name", "f"}, {"description", large}};
    for (const Json& extra :
         {Json{{"instructions", large}}, Json{{"tools", Json::array({tool})}},
          Json{{"text", Json{{"format", Json{{"type", "json_schema"}, {"name", "s"}, {"schema", schema}}}}}}}) {
        Json unstored     = extra;
        unstored["store"] = false;
        failures += check(refused(preflight(parsed(extra), 1U << 20)), "an echo past the store's limit was not refused");
        failures += check(preflight(parsed(unstored), 1U << 20).status == 0, "a store:false request was refused");
    }
    Json metadata = Json::object();
    for (int index = 0; index < 16; ++index) { metadata["key" + std::to_string(index)] = std::string(512, 'm'); }
    failures += check(refused(preflight(parsed(Json{{"metadata", metadata}}), 6000)) &&
                          preflight(parsed(Json::object()), 6000).status == 0,
                      "the echoed metadata was not counted");
    // The escapes count: 1,000 control characters are 6,000 serialized bytes.
    failures += check(refused(preflight(parsed(Json{{"instructions", std::string(1000, '\x01')}}), 5000)),
                      "escaped instructions were counted at their raw length");

    // What the store accepts, the preflight does not refuse: the limit is exactly the stored record's cost.
    const auto record = [](const OpenAIResponsesCreateRequest& request, std::string text) {
        GenerationOutcome outcome;
        outcome.finish_reason     = infernix::FinishReason::StopToken;
        outcome.text              = std::move(text);
        BuiltOpenAIResponse built = make_openai_response_object("resp_echo", 1, request, {}, outcome);
        StoredOpenAIResponse stored;
        stored.id              = "resp_echo";
        stored.response        = std::move(built.body);
        stored.input_items     = request.prompt.input_items;
        stored.context         = append_openai_response_context(
            append_openai_response_context({}, request.prompt.input_turns), std::move(built.output_history));
        stored.tool_identities = request.tool_identities;
        return stored;
    };
    const auto escaped = parsed(Json{{"instructions", std::string(1000, '\x01') + std::string(1000, '"')}});
    const StoredOpenAIResponse fitting = record(escaped, "x");
    OpenAIResponsesStore measure(4, 1ULL << 20);
    measure.put(fitting);
    OpenAIResponsesStore exact(4, measure.bytes());
    failures += check(api_error([&] { check_openai_response_capacity(exact, escaped, {}); }).status == 0 &&
                          api_error([&] { exact.put(fitting); }).status == 0,
                      "a response that just fits the store was refused");

    const auto ordinary = parsed(Json::object());
    OpenAIResponsesStore small(4, 1U << 20);
    failures += check(api_error([&] { check_openai_response_capacity(small, ordinary, {}); }).status == 0,
                      "an ordinary request was refused");
    const ApiError overflow = api_error([&] { small.put(record(ordinary, large)); });
    failures += check(overflow.status == 500 && overflow.code == "response_store_capacity_exceeded" && overflow.never_retry,
                      "an overflow only the output causes did not fail at commit, or asks the SDK to generate it again");
    return failures;
}

// A call without parameters may come back with empty arguments, as on Chat; the cache key's limit counts characters.
int test_empty_arguments_and_key_characters() {
    int failures = 0;
    const auto request = [](const std::string& arguments, const std::string& key) {
        return Json{{"model", "m"},
                    {"prompt_cache_key", key},
                    {"input", Json::array({Json{{"type", "function_call"}, {"call_id", "c1"}, {"name", "now"}, {"arguments", arguments}},
                                           Json{{"type", "function_call_output"}, {"call_id", "c1"}, {"output", "noon"}}})}};
    };
    std::string umlauts;
    for (int i = 0; i < 64; ++i) { umlauts += "\xC3\xBC"; }
    failures += check(api_error([&] { (void)parse_openai_responses_create_request(request("", umlauts), limits()); }).status == 0,
                      "empty arguments of a returned call, or 64 characters of 128 bytes, are refused");
    failures += check(api_error([&] { (void)parse_openai_responses_create_request(request("{}", umlauts + "x"), limits()); }).status == 400,
                      "a cache key of 65 characters is accepted");
    failures += check(api_error([&] { (void)parse_openai_responses_create_request(request("[]", "k"), limits()); }).status == 400,
                      "arguments that are no object are accepted");
    return failures;
}

// A named tool result is judged against its call's wire identity, the same in one request and split over two.
int test_result_identity_across_requests() {
    int failures = 0;
    OpenAIResponsesStore store(64, 1ULL << 20);
    const Json user{{"type", "message"}, {"role", "user"}, {"content", "go"}};
    // `space` empty: a top-level name.
    const auto identified = [](Json object, const std::string& space, const std::string& name) {
        object["name"] = name;
        if (!space.empty()) { object["namespace"] = space; }
        return object;
    };
    const auto declaration = [](const std::string& space, const std::string& name) {
        const Json function{{"type", "function"}, {"name", name}, {"parameters", Json{{"type", "object"}}}};
        if (space.empty()) { return function; }
        return Json{{"type", "namespace"}, {"name", space}, {"tools", Json::array({function})}};
    };
    const auto result = [](const std::string& call_id) {
        return Json{{"type", "function_call_output"}, {"call_id", call_id}, {"output", "ok"}};
    };
    const auto code = [&](const Json& body) {
        return api_code([&] {
            const OpenAIResponsesCreateRequest request = parse_openai_responses_create_request(body, limits());
            (void)resolve_openai_responses_prompt(request.prompt, store);
        });
    };
    const auto counted = [&](const Json& body) {
        return api_code([&] {
            (void)resolve_openai_responses_prompt(parse_openai_responses_input_tokens_request(body, limits()), store);
        });
    };
    // Stores the Response a generation gives `body`; returns its call's id, when its last Item is a call.
    const auto respond = [&](const std::string& id, const Json& body, const std::string& called) {
        OpenAIResponsesCreateRequest request         = parse_openai_responses_create_request(body, limits());
        const OpenAIResponsesResolvedPrompt resolved = resolve_openai_responses_prompt(request.prompt, store);
        inherit_tool_identities(request, resolved);
        GenerationOutcome outcome;
        outcome.finish_reason = infernix::FinishReason::StopToken;
        if (called.empty()) {
            outcome.text = "done";
        } else {
            outcome.tool_calls.push_back(infernix::GeneratedToolCall{.name = called, .arguments_json = "{}"});
        }
        BuiltOpenAIResponse built = make_openai_response_object(id, 1, request, {}, outcome);
        const std::string call_id = built.body.at("output").back().value("call_id", std::string());
        StoredOpenAIResponse stored;
        stored.id          = id;
        stored.response    = std::move(built.body);
        stored.input_items = request.prompt.input_items;
        stored.context     = append_openai_response_context(
            append_openai_response_context(resolved.parent, request.prompt.input_turns), std::move(built.output_history));
        stored.tool_identities = request.tool_identities;
        store.put(std::move(stored));
        return call_id;
    };

    struct Case {
        const char* call_space;
        const char* call_name;
        const char* result_space;
        const char* result_name; // empty: the result names nothing
        const char* expected;
    };
    int index = 0;
    for (const Case& c : {Case{"crm", "lookup", "crm", "lookup", ""},
                          Case{"crm", "lookup", "", "", ""},
                          Case{"crm", "lookup", "", "crm__lookup", "duplicate_tool_name"},
                          Case{"", "crm__lookup", "crm", "lookup", "duplicate_tool_name"},
                          Case{"a__b", "c", "a", "b__c", "duplicate_tool_name"},
                          Case{"crm", "lookup", "crm", "other", "invalid_tool_history"}}) {
        const std::string label = std::string(c.call_space) + "/" + c.call_name + " answered as " + c.result_space + "/" +
                                  c.result_name;
        const Json call = identified(Json{{"type", "function_call"}, {"call_id", "c"}, {"arguments", "{}"}},
                                     c.call_space, c.call_name);
        const auto named = [&](const std::string& call_id) {
            const Json item = result(call_id);
            return *c.result_name == '\0' ? item : identified(item, c.result_space, c.result_name);
        };
        failures += check(code(Json{{"model", "m"}, {"input", Json::array({user, call, named("c")})}}) == c.expected,
                          "one request: " + label);

        const std::string parent = "resp_" + std::to_string(index++);
        const std::string flat   = *c.call_space == '\0' ? c.call_name : std::string(c.call_space) + "__" + c.call_name;
        const std::string call_id = respond(
            parent,
            Json{{"model", "m"}, {"input", "go"}, {"tools", Json::array({declaration(c.call_space, c.call_name)})}}, flat);
        const Json child{{"model", "m"}, {"previous_response_id", parent}, {"input", Json::array({named(call_id)})}};
        failures += check(code(child) == c.expected, "two requests: " + label);
        failures += check(counted(child) == c.expected, "input_tokens: " + label);
    }

    // Once a call is closed, a later declaration may give its flattened name another identity.
    const std::string first = respond(
        "resp_open", Json{{"model", "m"}, {"input", "go"}, {"tools", Json::array({declaration("crm", "lookup")})}},
        "crm__lookup");
    (void)respond("resp_closed",
                  Json{{"model", "m"}, {"previous_response_id", "resp_open"}, {"input", Json::array({result(first)})}},
                  "");
    const std::string second = respond("resp_again",
                                       Json{{"model", "m"},
                                            {"previous_response_id", "resp_closed"},
                                            {"input", "again"},
                                            {"tools", Json::array({declaration("", "crm__lookup")})}},
                                       "crm__lookup");
    const auto answer = [&](const std::string& space, const std::string& name) {
        return code(Json{{"model", "m"},
                         {"previous_response_id", "resp_again"},
                         {"input", Json::array({identified(result(second), space, name)})}});
    };
    failures += check(answer("", "crm__lookup").empty(), "a redeclared name's result was refused");
    failures += check(answer("crm", "lookup") == "duplicate_tool_name", "a result took the closed call's identity");
    return failures;
}

int test_input_tokens_uses_shared_state_path() {
    OpenAIResponsesStore store(8, 1ULL << 20);
    store.put(stored_parent(
        append_openai_response_context({}, {text_turn(infernix::ChatRole::User, "parent"),
                                            text_turn(infernix::ChatRole::Assistant, "answer")})));

    const OpenAIResponsesPromptRequest request = parse_openai_responses_input_tokens_request(
        Json{{"model", "m"},
             {"previous_response_id", "resp_parent"},
             {"instructions", "count this"},
             {"input", "next"},
             {"tools",
              Json::array(
                  {Json{{"type", "namespace"},
                        {"name", "mcp__clock"},
                        {"tools", Json::array({Json{{"type", "function"}, {"name", "now"}}})}}})}},
        limits());
    const OpenAIResponsesResolvedPrompt resolved =
        resolve_openai_responses_prompt(request, store);
    int failures = 0;
    failures += check(resolved.generation.messages.size() == 4 &&
                          resolved.generation.messages[0].role == infernix::ChatRole::Developer &&
                          resolved.generation.messages.back().content[0].text == "next",
                      "input token counting resolves instructions, parent, and current input");
    failures += check(resolved.generation.tools.size() == 1 &&
                          resolved.generation.tools[0].name == "mcp__clock__now",
                      "input token counting uses the namespace tool translation path");
    const auto counted_prompt = to_prompt_input(resolved.generation, ResolvedPromptSemantics{}, {});
    failures += check(counted_prompt.context_cache.markers.empty() &&
                          !counted_prompt.context_cache.allow_engine_automatic_shared_prefixes,
                      "input token counting does not create automatic cache writes");
    failures += check(nlohmann::json::parse(make_openai_response_input_tokens_body(9)) ==
                          nlohmann::json{{"object", "response.input_tokens"}, {"input_tokens", 9}},
                      "input token count response shape");
    return failures;
}

int test_constrained_decoding() {
    int failures = 0;
    Json body{{"model", "qwen"},
              {"input", "hello"},
              {"structured_outputs", {{"grammar", "root ::= \"yes\""}}}};
    const auto request = parse_openai_responses_create_request(body, limits());
    OpenAIResponsesStore store(8, 1024 * 1024);
    for (const auto& value : {Json{{"choice", {"yes", "no"}}}, Json{{"regex", "[a-z]+"}}}) {
        auto changed                  = body;
        changed["structured_outputs"] = value;
        const auto parsed             = parse_openai_responses_create_request(changed, limits());
        const auto selected =
            resolve_openai_responses_prompt(parsed.prompt, store);
        failures +=
            check(to_request_options(selected.generation, {}, {}, true).constraint ==
                      (value.contains("choice") ? infernix::OutputConstraint::choice({"yes", "no"})
                                                : infernix::OutputConstraint::regex("[a-z]+")),
                  "Responses choice/regex lost through prompt resolution");
    }
    const auto resolved =
        resolve_openai_responses_prompt(request.prompt, store);
    failures += check(to_request_options(resolved.generation, {}, {}, true).constraint->source ==
                          "root ::= \"yes\"",
                      "Responses GBNF extension was lost in resolution or Engine translation");
    body["tools"] = Json::array({Json{{"type", "function"}, {"name", "lookup"}}});
    failures += check(api_error([&] {
                          (void)parse_openai_responses_create_request(body, limits());
                      }).param == "structured_outputs.grammar",
                      "grammar admitted active tools");
    body["tool_choice"] = "none";
    failures += check(parse_openai_responses_create_request(body, limits())
                              .prompt.generation.constraint->source == "root ::= \"yes\"",
                      "inactive tools blocked grammar");
    body["structured_outputs"] = Json{{"grammar", ""}};
    failures += check(api_error([&] {
                          (void)parse_openai_responses_create_request(body, limits());
                      }).param == "structured_outputs.grammar",
                      "empty grammar was accepted");
    body                      = Json{{"model", "qwen"},
                                     {"input", "hello"},
                                     {"text",
                                      {{"format",
                                        {{"type", "json_schema"},
                                         {"name", "answer"},
                                         {"strict", true},
                                         {"schema", {{"type", "object"}}}}}}}};
    const auto schema_request = parse_openai_responses_create_request(body, limits());
    const auto response =
        make_openai_response_object("resp_test", 1, schema_request, {}, sample_outcome());
    failures += check(response.body["text"]["format"] == schema_request.text_format &&
                          schema_request.prompt.generation.constraint_param == "text.format.schema",
                      "Responses format echo or source path lost");
    Json described                             = body;
    described["text"]["format"]["description"] = nullptr; // an unset optional member, serialized
    const ApiError refused = api_error([&] { (void)parse_openai_responses_create_request(described, limits()); });
    failures += check(refused.message == "no exception", "a null format description was refused: " + refused.message);
    body["tools"]       = Json::array({Json{{"type", "function"}, {"name", "lookup"}}});
    const auto combined = parse_openai_responses_create_request(body, limits()).prompt.generation;
    failures += check(combined.constraint && combined.uses_tools() &&
                          combined.tools[0].schema_param == "tools/0/parameters",
                      "Responses JSON/tool composition or diagnostic origin lost");
    return failures;
}

} // namespace

Json typed_function(const std::string& name, const std::string& type) {
    return Json{{"type", "function"},
                {"name", name},
                {"description", "Takes one value."},
                {"strict", true},
                {"parameters", Json{{"type", "object"},
                                    {"properties", Json{{"v", Json{{"type", type}}}}},
                                    {"required", Json::array({"v"})},
                                    {"additionalProperties", false}}}};
}

int test_loaded_tool_redefinition_and_pdf_result_breakpoint() {
    int failures = 0;
    const Json user = Json{{"type", "message"}, {"role", "user"}, {"content", "go"}};
    const auto search_item = [](Json tools) {
        return Json{{"type", "tool_search_output"}, {"execution", "client"}, {"call_id", "s1"},
                    {"status", "completed"}, {"tools", std::move(tools)}};
    };
    const Json search_call = Json{{"type", "tool_search_call"}, {"execution", "client"}, {"call_id", "s1"},
                                  {"status", "completed"}, {"arguments", Json::object()}};
    const auto create = [&](Json items) {
        Json input = Json::array({user});
        for (Json& item : items) { input.push_back(std::move(item)); }
        return parse_openai_responses_create_request(Json{{"model", "m"}, {"input", std::move(input)}}, limits());
    };

    // One Item loading two different definitions of a tool is refused, naming both locations; a repeat of the
    // same definition is that tool once.
    const ApiError conflict = api_error([&] {
        (void)create({search_call, search_item(Json::array({typed_function("f", "string"), typed_function("f", "integer")}))});
    });
    failures += check(conflict.code == "tool_definition_conflict" && conflict.message.find("tools[0]") != std::string::npos &&
                          conflict.message.find("tools[1]") != std::string::npos,
                      "conflicting loaded definitions in one Item were accepted");
    const auto repeated = create(
        {search_call, search_item(Json::array({typed_function("f", "string"), typed_function("f", "string")}))});
    failures += check(repeated.prompt.input_turns.at(2).loaded_tools.size() == 1,
                      "a repeated identical loaded definition was not one tool");

    // Two Items declaring one tool differently are refused where the history resolves; identical ones are not.
    OpenAIResponsesStore store(8, 1ULL << 20);
    const auto additional = [](const std::string& type) {
        return Json{{"type", "additional_tools"}, {"role", "developer"},
                    {"tools", Json::array({typed_function("f", type)})}};
    };
    failures += check(api_code([&] {
                          (void)resolve_openai_responses_prompt(
                              create({additional("string"), additional("integer")}).prompt, store);
                      }) == "invalid_tool_history",
                      "a later different loaded declaration of a tool was accepted");
    const auto same = resolve_openai_responses_prompt(create({additional("string"), additional("string")}).prompt, store);
    failures += check(same.generation.tools.size() == 1 && same.generation.tools[0].name == "f",
                      "an identical redeclaration across Items was refused");

    // RX-765: the request's own declaration of a loaded name must be the loaded definition, as the prompt shows the
    // loaded one and only the declaration is enforced; the same definition is fine.
    const auto declaring = [&](const std::string& declared_type, const std::string& loaded_type) {
        return parse_openai_responses_create_request(
            Json{{"model", "m"},
                 {"input", Json::array({user, additional(loaded_type)})},
                 {"tools", Json::array({typed_function("f", declared_type)})}},
            limits());
    };
    failures += check(api_code([&] {
                          (void)resolve_openai_responses_prompt(declaring("integer", "string").prompt, store);
                      }) == "invalid_tool_history",
                      "a declared tool that differs from the one the input loaded was accepted");
    const auto agreeing = resolve_openai_responses_prompt(declaring("string", "string").prompt, store);
    failures += check(agreeing.generation.tools.size() == 1, "a declared tool equal to its loaded one was refused");

    // Schemas that differ only in an integer the signed and unsigned forms or a double would confuse are different.
    const auto enumerated = [](Json value) {
        Json tool = typed_function("f", "integer");
        tool["parameters"]["properties"]["v"]["enum"] = Json::array({std::move(value)});
        return tool;
    };
    const auto judged = [&](const Json& declared, const Json& loaded) {
        const auto request = parse_openai_responses_create_request(
            Json{{"model", "m"},
                 {"input", Json::array({user, Json{{"type", "additional_tools"}, {"role", "developer"},
                                                   {"tools", Json::array({enumerated(loaded)})}}})},
                 {"tools", Json::array({enumerated(declared)})}},
            limits());
        return api_code([&] { (void)resolve_openai_responses_prompt(request.prompt, store); });
    };
    const std::uint64_t all_ones = 18446744073709551615ULL;
    failures += check(judged(-1, all_ones) == "invalid_tool_history", "an enum of -1 equalled one of 2^64-1");
    failures += check(judged(std::int64_t{9007199254740993}, 9007199254740992.0) == "invalid_tool_history",
                      "an integer enum equalled its rounded double");
    failures += check(judged(all_ones, all_ones).empty() && judged(-1, -1).empty() && judged(5, 5.0).empty(),
                      "equal enum numbers were refused");

    // RX-764: a continuation refused during resolution does not refresh its parent's recency, so a newer valid
    // response is not the one evicted by the next store.
    {
        OpenAIResponsesStore recency(2, 1ULL << 20);
        const auto put = [&](const std::string& id) {
            StoredOpenAIResponse stored;
            stored.id       = id;
            stored.response = Json{{"id", id}, {"object", "response"}, {"status", "completed"}};
            stored.input_items.push_back(Json{{"id", "msg_" + id}, {"type", "message"}});
            recency.put(std::move(stored));
        };
        put("resp_a");
        put("resp_b");
        // No user query anywhere: refused after its parent was looked up.
        const auto refused = parse_openai_responses_create_request(
            Json{{"model", "m"}, {"previous_response_id", "resp_a"}, {"input", Json::array({additional("string")})}},
            limits());
        failures += check(api_code([&] { (void)resolve_openai_responses_prompt(refused.prompt, recency); }) == "invalid_value",
                          "a continuation with no user query was accepted");
        put("resp_c");
        failures += check(recency.peek("resp_a") == nullptr && recency.peek("resp_b") != nullptr,
                          "a refused continuation promoted its parent over a newer valid response");
    }

    // A PDF tool result takes the explicit cache boundary as text and images do.
    const std::string pdf = "data:application/pdf;base64,JVBERi0xLjQK";
    const Json call       = Json{{"type", "function_call"}, {"call_id", "c1"}, {"name", "read"}, {"arguments", "{}"}};
    const Json output     = Json{{"type", "function_call_output"},
                                 {"call_id", "c1"},
                                 {"output", Json::array({Json{{"type", "input_file"},
                                                              {"file_data", pdf},
                                                              {"prompt_cache_breakpoint", Json{{"mode", "explicit"}}}}})}};
    const auto with_pdf = create({call, output});
    const ChatTurn& result = with_pdf.prompt.input_turns.at(2);
    failures += check(result.content.size() == 1 && result.content[0].kind == ContentKind::Document &&
                          result.content[0].cache_boundary_after.has_value(),
                      "a PDF tool result lost its explicit cache breakpoint");
    return failures;
}

// DR-013, DR-034, DR-183: tool wire kinds across stored history.
int test_tool_wire_kinds_across_history() {
    int failures = 0;
    // DR-013: a child Response that does not redeclare a namespaced custom tool its stored ancestor loaded still
    // returns its call as that custom_tool_call, in its namespace.
    OpenAIResponsesStore store(8, 1ULL << 20);
    StoredOpenAIResponse parent = stored_parent(append_openai_response_context({}, {text_turn(infernix::ChatRole::User, "hi")}));
    parent.tool_identities.emplace("crm__raw", OpenAIResponsesFunctionIdentity{.name = "raw", .wire_namespace = "crm", .custom = true});
    store.put(std::move(parent));
    OpenAIResponsesCreateRequest child = parse_openai_responses_create_request(
        Json{{"model", "m"}, {"previous_response_id", "resp_parent"}, {"input", "again"}}, limits());
    const OpenAIResponsesResolvedPrompt resolved = resolve_openai_responses_prompt(child.prompt, store);
    inherit_tool_identities(child, resolved);
    GenerationOutcome outcome;
    outcome.finish_reason = infernix::FinishReason::StopToken;
    // DR-183: the generated arguments carry an extra key; the stored history keeps the Item's form.
    outcome.tool_calls.push_back(
        infernix::GeneratedToolCall{.name = "crm__raw", .arguments_json = R"({"input":"x","extra":1})"});
    const std::vector<OpenAIResponsesRound> rounds{
        OpenAIResponsesRound{.outcome = &outcome, .call_ids = {"call_raw"}, .searches = {}}};
    const BuiltOpenAIResponse built =
        make_openai_response_object("resp_child", 1, child, {}, rounds, outcome, std::nullopt);
    const nlohmann::json& item = built.body.at("output").at(0);
    failures += check(item.at("type") == "custom_tool_call" && item.at("name") == "raw" &&
                          item.at("namespace") == "crm" && item.at("input") == "x",
                      "a call of a tool a stored ancestor loaded lost its custom kind or namespace");
    const ChatTurn& stored = built.output_history.at(0);
    failures += check(stored.tool_calls.size() == 1 && stored.tool_calls[0].wire_kind == ToolWireKind::Custom &&
                          stored.tool_calls[0].arguments_json == Json{{"input", "x"}}.dump(),
                      "the stored custom call differs from the Item it returned");

    // DR-034: a custom_tool_call_output does not answer a function_call of the same call_id, named or not.
    const Json function_tool{{"type", "function"}, {"name", "now"}, {"parameters", Json{{"type", "object"}}}};
    for (const bool named : {false, true}) {
        Json output{{"type", "custom_tool_call_output"}, {"call_id", "call_1"}, {"output", "12:00"}};
        if (named) { output["name"] = "now"; }
        const Json body{{"model", "m"},
                        {"tools", Json::array({function_tool})},
                        {"input", Json::array({Json{{"type", "message"}, {"role", "user"}, {"content", "time?"}},
                                               Json{{"type", "function_call"}, {"call_id", "call_1"}, {"name", "now"},
                                                    {"arguments", "{}"}},
                                               output})}};
        const std::string code = api_code([&] {
            const OpenAIResponsesCreateRequest request = parse_openai_responses_create_request(body, limits());
            (void)resolve_openai_responses_prompt(request.prompt, store);
        });
        // Named, the output also declares a custom tool of the function's name, which is refused as such.
        failures += check(code == "invalid_tool_history" || (named && code == "duplicate_tool_name"),
                          "a custom_tool_call_output answered a function_call (" + code + ")");
    }
    return failures;
}

int main() try {
    int failures = 0;
    failures += test_tool_wire_kinds_across_history();
    failures += test_loaded_tool_redefinition_and_pdf_result_breakpoint();
    failures += test_constrained_decoding();
    failures += test_basic_request_and_resolution();
    failures += test_budgets_and_nonsemantic_hints();
    failures += test_reasoning_encrypted_content_request();
    failures += test_thinking_budget_request();
    failures += test_typed_items_and_cache_markers();
    failures += test_prompt_cache_policy_after_history_resolution();
    failures += test_item_references();
    failures += test_contiguous_assistant_items();
    failures += test_response_output_history_round_trip();
    failures += test_assistant_item_boundaries_and_errors();
    failures += test_tools_and_effective_subset();
    failures += test_namespace_tools();
    failures += test_custom_tools();
    failures += test_hosted_web_search_declaration();
    failures += test_explicit_rejections();
    failures += test_input_file_documents();
    failures += test_response_store_capacity_preflight();
    failures += test_empty_arguments_and_key_characters();
    failures += test_result_identity_across_requests();
    failures += test_deferred_tools_and_hosted_search();
    failures += test_cancelled_stream_after_hosted_search_call();
    failures += test_client_tool_search_and_additional_tools();
    failures += test_previous_response_call_graph();
    failures += test_response_object();
    failures += test_sse_sequence_and_failures();
    failures += test_failed_before_generation_stream();
    failures += test_streamed_function_calls();
    failures += test_stream_keep_alive();
    failures += test_late_reasoning_stream();
    failures += test_late_reasoning_incomplete();
    failures += test_input_tokens_uses_shared_state_path();
    failures += test_input_tokens_validates_tool_choice();
    failures += test_tool_choice_kind_and_loaded_namespace();
    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
} catch (const ApiException& error) {
    std::cerr << "FAIL: uncaught ApiException: " << error.error().message << " (param " << error.error().param << ")\n";
    return 1;
} catch (const std::exception& error) {
    std::cerr << "FAIL: uncaught exception: " << error.what() << '\n';
    return 1;
}
