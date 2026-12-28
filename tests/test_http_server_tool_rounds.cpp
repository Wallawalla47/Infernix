// The server-side tool loops of Anthropic Messages (tool_search_tool_regex) and OpenAI Responses (the hosted
// tool_search), over loopback HTTP through the real routes, against a backend that scripts each generation and each
// continuation. Every way a loop ends: the search's generation followed by an answer; a search beside a client call;
// a search the output limit cut; the round limit (Anthropic pause_turn; Responses completed); Responses'
// max_tool_calls; a continuation with no output tokens left; a continuation over the context
// (context_length_exceeded) and one refused otherwise; a cancelled generation holding a search, answered and streamed
// (the search does not run and nothing continues). One streamed answer per API covers the round events. A cancelled
// generation is a client disconnect on these routes (test_openai_responses' cancelled-stream case).
//
// With INFERNIX_TOOL_ROUNDS_DUMP set to a folder, each answer is also written there with its ids and times masked,
// for a byte comparison of two builds.

#include "http_loopback_harness.h"
#include "test_temp_path.h"

#include "serve/http_server.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using Json = nlohmann::json;
using namespace infernix::serve;

constexpr const char* kModel = "tool-rounds-test-model";

int check(bool condition, const std::string& message) {
    if (condition) { return 0; }
    std::cerr << "FAIL: " << message << '\n';
    return 1;
}

// How each continuation is answered.
enum class Continuation { Prepare, ContextFull, Refuse };

// The finish reason the server's telemetry recorded for its latest request (the /metrics JSON's last row): RX-706
// requires the response's settled reason, not the last generation's own.
std::string last_logged_finish(const test::LoopbackServer& server) {
    httplib::Client client("127.0.0.1", server.port());
    const httplib::Result metrics = client.Get("/metrics?format=json");
    const Json body = metrics ? Json::parse(metrics->body, nullptr, false) : Json();
    if (!body.is_object() || !body.contains("requests") || body["requests"].empty()) { return "<none>"; }
    return body["requests"].back().value("finish", "<missing>");
}


class ScriptedBackend final : public test::LoopbackBackend {
public:
    ScriptedBackend() : LoopbackBackend(kModel) { // the request log's first record names these
        options_.context_cache.hybrid.device_snapshot_slots = 0;
        options_.context_cache.host_capacity_bytes          = 0;
    }
    const infernix::EngineOptions& engine_options() const override { return options_; }

    // The next request's script: generation n's outcome, and how its continuations are answered.
    void script(std::function<GenerationOutcome(int)> outcome, Continuation continuation = Continuation::Prepare) {
        outcome_      = std::move(outcome);
        continuation_ = continuation;
        runs_         = 0;
        continuations_ = 0;
        hold_          = false;
        finished_      = 0;
    }

    // The next request's generation ends only once its client has left (or after 5 s), then still answers normally:
    // the Engine committed an outcome before the stream's sink noticed the disconnect.
    void hold_until_client_leaves() { hold_ = true; }
    [[nodiscard]] int finished_runs() const { return finished_.load(); }

    [[nodiscard]] int runs() const { return runs_.load(); }
    [[nodiscard]] int continuations() const { return continuations_.load(); }

    PreparedRequest prepare_continuation(const GenerationRequest&, GenerationConsumerMode,
                                         infernix::GenerationObservationOptions,
                                         std::function<bool()>) const override {
        ++continuations_;
        if (continuation_ == Continuation::ContextFull) {
            throw ApiException(ApiError{.status  = 400,
                                        .type    = "invalid_request_error",
                                        .message = "the continuation exceeds the context",
                                        .code    = "context_length_exceeded"});
        }
        if (continuation_ == Continuation::Refuse) {
            throw ApiException(ApiError{.status = 400, .message = "refused by the test", .code = "invalid_value"});
        }
        PreparedRequest prepared;
        prepared.prompt_tokens = 8;
        // A continuation resolves other sampling than the first generation did (a rendered reasoning mode can
        // change a preset): the Response's reported sampling is still the first generation's (RX-1217).
        prepared.sampling.temperature = 0.25F;
        return prepared;
    }

    GenerationOutcome run(PreparedRequest& prepared, const StreamSink* sink, std::function<bool()>) override {
        GenerationOutcome outcome = outcome_(runs_++);
        if (sink != nullptr) {
            if (sink->on_start) {
                infernix::GenerationStart start;
                start.prompt.prompt_tokens = static_cast<std::uint32_t>(prepared.prompt_tokens);
                sink->on_start(start);
            }
            // (A held generation writes nothing more once the stream is open: its client leaves on the first bytes.)
            if (!hold_ && sink->on_reasoning && !outcome.reasoning.empty()) { sink->on_reasoning(outcome.reasoning); }
            if (!hold_ && sink->on_content && !outcome.text.empty()) { sink->on_content(outcome.text); }
            for (std::size_t index = 0; index < outcome.tool_calls.size(); ++index) {
                if (!hold_ && sink->on_tool_call) {
                    sink->on_tool_call(infernix::ToolCallDelta{.index     = static_cast<std::uint32_t>(index),
                                                               .name      = outcome.tool_calls[index].name,
                                                               .arguments = outcome.tool_calls[index].arguments_json,
                                                               .complete  = true});
                }
            }
            for (int waited = 0; hold_ && waited < 500 && !(sink->is_cancelled && sink->is_cancelled()); ++waited) {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
        }
        ++finished_;
        return outcome;
    }

private:
    infernix::EngineOptions options_;
    std::atomic<bool> hold_{false};
    mutable std::atomic<int> finished_{0};
    std::function<GenerationOutcome(int)> outcome_;
    Continuation continuation_ = Continuation::Prepare;
    mutable std::atomic<int> runs_{0};
    mutable std::atomic<int> continuations_{0};
};

GenerationOutcome generation(std::vector<infernix::GeneratedToolCall> calls, std::string text = {},
                             infernix::FinishReason finish = infernix::FinishReason::StopToken) {
    GenerationOutcome outcome;
    outcome.reasoning         = "I need a tool.";
    outcome.text              = std::move(text);
    outcome.prompt_tokens     = 40;
    outcome.completion_tokens = 20;
    outcome.finish_reason     = finish;
    outcome.tool_calls        = std::move(calls);
    return outcome;
}

// ---- masking for the dumps ------------------------------------------------------------------------

void mask(Json& value) {
    static const std::set<std::string> keys{"id",         "call_id",      "tool_use_id", "item_id", "request_id",
                                            "created_at", "completed_at", "created",     "response_id",
                                            "signature"};
    if (value.is_object()) {
        for (auto it = value.begin(); it != value.end(); ++it) {
            if (keys.contains(it.key()) && (it->is_string() || it->is_number())) {
                *it = "<masked>";
            } else {
                mask(*it);
            }
        }
    } else if (value.is_array()) {
        for (Json& item : value) { mask(item); }
    }
}

void dump(const std::string& name, const std::string& body, bool stream) {
    const char* folder = std::getenv("INFERNIX_TOOL_ROUNDS_DUMP");
    if (folder == nullptr) { return; }
    std::ofstream out(std::string(folder) + "/" + name + ".txt", std::ios::binary);
    if (!stream) {
        Json value = Json::parse(body, nullptr, false);
        if (value.is_discarded()) {
            out << body;
            return;
        }
        mask(value);
        out << value.dump(1);
        return;
    }
    for (const test::SseFrame& frame : test::sse_frames(body)) {
        Json value = Json::parse(frame.data, nullptr, false);
        if (!value.is_discarded()) { mask(value); }
        out << frame.event << ' ' << (value.is_discarded() ? frame.data : value.dump()) << '\n';
    }
}

std::vector<std::string> types(const Json& items) {
    std::vector<std::string> out;
    for (const Json& item : items) { out.push_back(item.value("type", "")); }
    return out;
}

std::size_t count(const std::vector<std::string>& values, const std::string& value) {
    return static_cast<std::size_t>(std::count(values.begin(), values.end(), value));
}

// A streamed cancelled generation holding a search: one generation, no continuation, the search's result never
// sent, and the stream cut (none of the ending events: a cancelled generation is a client disconnect).
int check_cancelled_stream(ScriptedBackend& backend, const test::LoopbackServer& server, const char* path, Json body,
                           const infernix::GeneratedToolCall& search, const std::string& api,
                           const std::vector<std::string>& endings, const char* result) {
    backend.script([search](int) { return generation({search}, {}, infernix::FinishReason::Cancelled); });
    body["stream"] = true;
    // The body as received: the cut stream's HTTP result is an error.
    httplib::Client client("127.0.0.1", server.port());
    client.set_read_timeout(std::chrono::seconds(30));
    std::string text;
    const httplib::Result streamed = client.Post(path, httplib::Headers{}, body.dump(), "application/json",
                                                 [&](const char* data, std::size_t size) {
                                                     text.append(data, size);
                                                     return true;
                                                 });
    std::vector<test::SseFrame> frames;
    try {
        frames = test::sse_frames(text);
    } catch (const std::exception& error) {
        return check(false, api + ": a streamed cancelled generation holding a search: " + error.what() + ": " + text);
    }
    dump(api + "_search_cancelled_stream", text, true);
    const bool ended = !frames.empty() && std::find(endings.begin(), endings.end(), frames.back().event) != endings.end();
    return check(backend.runs() == 1 && backend.continuations() == 0 && !streamed && !frames.empty() &&
                     text.find(result) == std::string::npos && !ended,
                 api + ": a streamed cancelled generation holding a search " + text.substr(0, 400));
}

// RX-1384: a streamed client that leaves after the Engine committed a normal outcome holding a search: the server
// runs no lookup for it and prepares no continuation.
int check_client_left_before_search(ScriptedBackend& backend, const test::LoopbackServer& server, const char* path,
                                    Json body, const infernix::GeneratedToolCall& search, const std::string& api) {
    backend.script([search](int n) { return n == 0 ? generation({search}) : generation({}, "late"); });
    backend.hold_until_client_leaves();
    body["stream"] = true;
    httplib::Client client("127.0.0.1", server.port());
    client.set_read_timeout(std::chrono::seconds(30));
    // The client takes the first bytes of the stream and goes.
    (void)client.Post(path, httplib::Headers{}, body.dump(), "application/json",
                      [](const char*, std::size_t) { return false; });
    for (int waited = 0; backend.finished_runs() == 0 && waited < 700; ++waited) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    return check(backend.finished_runs() == 1 && backend.continuations() == 0 && backend.runs() == 1,
                 api + ": a search ran for a client that had left (finished " + std::to_string(backend.finished_runs()) +
                     ", runs " + std::to_string(backend.runs()) +
                     ", continuations " + std::to_string(backend.continuations()) + ")");
}

// ---- Anthropic Messages ---------------------------------------------------------------------------

Json anthropic_body(int max_tokens = 4096) {
    const auto deferred = [](const char* name) {
        return Json{{"name", name},
                    {"description", std::string("The ") + name + " tool."},
                    {"input_schema", Json{{"type", "object"}}},
                    {"defer_loading", true}};
    };
    return Json{{"model", kModel},
                {"max_tokens", max_tokens},
                {"tools", Json::array({Json{{"name", "get_weather"},
                                            {"description", "Current weather."},
                                            {"input_schema", Json{{"type", "object"}}}},
                                       Json{{"type", "tool_search_tool_regex_20251119"}, {"name", "tool_search_tool_regex"}},
                                       deferred("get_forecast"), deferred("get_tides")})},
                {"messages", Json::array({Json{{"role", "user"}, {"content", "Forecast for Paris?"}}})}};
}

const infernix::GeneratedToolCall kAnthropicSearch{.name = "tool_search_tool_regex", .arguments_json = R"({"pattern":"forecast"})"};
const infernix::GeneratedToolCall kAnthropicClient{.name = "get_forecast", .arguments_json = R"({"city":"Paris"})"};

int test_anthropic(ScriptedBackend& backend, const test::LoopbackServer& server) {
    int failures       = 0;
    const auto request = [&](const std::string& name, const Json& body, int expected_status = 200) -> Json {
        const auto result = server.post("/v1/messages", body);
        if (!result) {
            ++failures;
            std::cerr << "FAIL: anthropic " << name << ": no response\n";
            return Json();
        }
        dump("anthropic_" + name, result->body, false);
        failures += check(result->status == expected_status,
                          "anthropic " + name + ": HTTP " + std::to_string(result->status) + " " + result->body);
        return Json::parse(result->body, nullptr, false);
    };

    // A search, then the answer: two generations, one continuation, the search and its result before the text.
    backend.script([](int n) { return n == 0 ? generation({kAnthropicSearch}) : generation({}, "Sunny."); });
    Json answer = request("search_then_answer", anthropic_body());
    auto blocks = types(answer["content"]);
    failures += check(answer["stop_reason"] == "end_turn" && backend.runs() == 2 && backend.continuations() == 1 &&
                          count(blocks, "server_tool_use") == 1 && count(blocks, "tool_search_tool_result") == 1 &&
                          !blocks.empty() && blocks.back() == "text",
                      "anthropic: a search followed by an answer " + answer.dump());

    // The response's time per output token (issue #98): two generations of three tokens, each 40 ms from its first
    // token to its last with a longest pause of 20 ms, are four intervals of 20 ms; the search between them is in
    // neither. The dashboard's request row, the response's `timings` and the pause all read 20 ms; the row's decode
    // rate is the four tokens past each generation's first over the 80 ms of decode, 50 tok/s.
    backend.script([](int n) {
        GenerationOutcome outcome = n == 0 ? generation({kAnthropicSearch}) : generation({}, "Sunny.");
        outcome.completion_tokens                     = 3;
        outcome.timings.generation_wall_seconds       = 0.040;
        outcome.timings.max_output_gap_seconds        = 0.020;
        outcome.timings.decode_share_seconds          = 0.040;
        return outcome;
    });
    answer = request("search_then_answer_timed", anthropic_body());
    {
        httplib::Client client("127.0.0.1", server.port());
        const httplib::Result metrics = client.Get("/metrics?format=json");
        const Json body = metrics ? Json::parse(metrics->body, nullptr, false) : Json();
        const Json row  = body.is_object() && body.contains("requests") && !body["requests"].empty()
                              ? body["requests"].back()
                              : Json();
        const auto close_to = [](const Json& value, double expected) {
            return value.is_number() && std::abs(value.get<double>() - expected) < 1e-6;
        };
        failures += check(backend.runs() == 2 && row.is_object() && row.value("output_tokens", 0) == 6 &&
                              close_to(row["pause_max_ms"], 20.0) && close_to(row["tpot_ms"], 20.0) &&
                              row.value("decode_tokens", 0) == 4 && close_to(row["decode_tok_s"], 50.0) &&
                              close_to(answer["timings"]["predicted_per_token_ms"], 20.0),
                          "anthropic: time per output token across a search " + row.dump() + " " +
                              answer["timings"].dump());
    }
    // A one-token generation has no interval: a search of one token, then three tokens 40 ms apart end to end, are
    // two intervals of 20 ms, not the three that the response's four tokens less one would make.
    backend.script([](int n) {
        GenerationOutcome outcome = n == 0 ? generation({kAnthropicSearch}) : generation({}, "Sunny.");
        outcome.completion_tokens               = n == 0 ? 1 : 3;
        outcome.timings.generation_wall_seconds = n == 0 ? 0.0 : 0.040;
        outcome.timings.max_output_gap_seconds  = n == 0 ? 0.0 : 0.020;
        outcome.timings.decode_share_seconds    = n == 0 ? 0.0 : 0.040;
        return outcome;
    });
    answer = request("one_token_search_then_answer_timed", anthropic_body());
    {
        httplib::Client client("127.0.0.1", server.port());
        const httplib::Result metrics = client.Get("/metrics?format=json");
        const Json body = metrics ? Json::parse(metrics->body, nullptr, false) : Json();
        const Json row  = body.is_object() && body.contains("requests") && !body["requests"].empty()
                              ? body["requests"].back()
                              : Json();
        const auto close_to = [](const Json& value, double expected) {
            return value.is_number() && std::abs(value.get<double>() - expected) < 1e-6;
        };
        failures += check(backend.runs() == 2 && row.is_object() && row.value("output_tokens", 0) == 4 &&
                              close_to(row["tpot_ms"], 20.0) && row.value("decode_tokens", 0) == 2 &&
                              close_to(row["decode_tok_s"], 50.0) &&
                              close_to(answer["timings"]["predicted_per_token_ms"], 20.0),
                          "anthropic: a one-token generation adds no interval " + row.dump() + " " +
                              answer["timings"].dump());
    }

    // A search beside a client call: the search runs, the turn ends at the client's call.
    backend.script([](int) { return generation({kAnthropicSearch, kAnthropicClient}); });
    answer = request("search_and_client", anthropic_body());
    blocks = types(answer["content"]);
    failures += check(answer["stop_reason"] == "tool_use" && backend.runs() == 1 && backend.continuations() == 0 &&
                          count(blocks, "tool_search_tool_result") == 1 && count(blocks, "tool_use") == 1,
                      "anthropic: a search beside a client call " + answer.dump());

    // A search the output limit cut: it runs, nothing continues.
    backend.script([](int) { return generation({kAnthropicSearch}, {}, infernix::FinishReason::OutputLimit); });
    answer = request("search_cut", anthropic_body());
    blocks = types(answer["content"]);
    failures += check(answer["stop_reason"] == "max_tokens" && backend.runs() == 1 && backend.continuations() == 0 &&
                          count(blocks, "tool_search_tool_result") == 1,
                      "anthropic: a search the output limit cut " + answer.dump());

    // Searches only: the response pauses at the round limit.
    backend.script([](int) { return generation({kAnthropicSearch}); });
    answer = request("round_limit", anthropic_body());
    failures += check(answer["stop_reason"] == "pause_turn" && backend.runs() == 10 && backend.continuations() == 9,
                      "anthropic: the round limit " + answer.dump().substr(0, 400));

    // No output tokens left for the continuation (max_tokens = the search's 20 tokens).
    backend.script([](int) { return generation({kAnthropicSearch}); });
    answer = request("no_tokens_left", anthropic_body(20));
    failures += check(answer["stop_reason"] == "max_tokens" && backend.runs() == 1 && backend.continuations() == 0,
                      "anthropic: no output tokens left " + answer.dump());
    failures += check(last_logged_finish(server) == "output_limit",
                      "RX-706: anthropic: telemetry records the output limit the response ended on, got " +
                          last_logged_finish(server));

    // The continuation is over the context.
    backend.script([](int) { return generation({kAnthropicSearch}); }, Continuation::ContextFull);
    answer = request("context_full", anthropic_body());
    failures += check(answer["stop_reason"] == "model_context_window_exceeded" && backend.runs() == 1 &&
                          backend.continuations() == 1,
                      "anthropic: a continuation over the context " + answer.dump());
    failures += check(last_logged_finish(server) == "context_capacity",
                      "RX-706: anthropic: telemetry records the context window the response ended on, got " +
                          last_logged_finish(server));

    // Any other refusal of the continuation fails the request.
    backend.script([](int) { return generation({kAnthropicSearch}); }, Continuation::Refuse);
    answer = request("continuation_refused", anthropic_body(), 400);
    failures += check(backend.runs() == 1 && backend.continuations() == 1,
                      "anthropic: a refused continuation " + answer.dump());

    // A cancelled generation holding a search: the search does not run and nothing continues; the message cannot
    // carry a cancelled generation, so the answer is the cancellation error.
    backend.script([](int) { return generation({kAnthropicSearch}, {}, infernix::FinishReason::Cancelled); });
    answer = request("search_cancelled", anthropic_body(), 499);
    failures += check(backend.runs() == 1 && backend.continuations() == 0 &&
                          answer.value("error", Json::object()).value("type", "") == "request_cancelled",
                      "anthropic: a cancelled generation holding a search " + answer.dump());
    failures += check_cancelled_stream(backend, server, "/v1/messages", anthropic_body(), kAnthropicSearch, "anthropic",
                                       {"message_stop", "error"}, "tool_search_tool_result");
    failures += check_client_left_before_search(backend, server, "/v1/messages", anthropic_body(), kAnthropicSearch,
                                                "anthropic");

    // Streamed: the search's round is sent as it completes, then the answer; the stream ends with message_stop.
    backend.script([](int n) { return n == 0 ? generation({kAnthropicSearch}) : generation({}, "Sunny."); });
    Json body      = anthropic_body();
    body["stream"] = true;
    const auto streamed = server.post("/v1/messages", body);
    if (!streamed) {
        failures += check(false, "anthropic: no streamed response");
    } else {
        dump("anthropic_stream", streamed->body, true);
        const auto frames = test::sse_frames(streamed->body);
        failures += check(streamed->status == 200 && !frames.empty() && frames.back().event == "message_stop" &&
                              backend.runs() == 2 && streamed->body.find("tool_search_tool_result") != std::string::npos,
                          "anthropic: a streamed search and answer " + streamed->body.substr(0, 400));
    }
    return failures;
}

// ---- OpenAI Responses -----------------------------------------------------------------------------

Json responses_body(std::optional<int> max_output_tokens = std::nullopt, std::optional<int> max_tool_calls = std::nullopt) {
    const Json crm = {{"type", "namespace"},
                      {"name", "crm"},
                      {"description", "CRM tools for customer lookup."},
                      {"tools", Json::array({Json{{"type", "function"}, {"name", "get_customer"},
                                                  {"parameters", Json{{"type", "object"}}}},
                                             Json{{"type", "function"},
                                                  {"name", "list_open_orders"},
                                                  {"description", "List open orders for a customer."},
                                                  {"parameters", Json{{"type", "object"}}},
                                                  {"defer_loading", true}}})}};
    Json body{{"model", kModel}, {"input", "Which orders are open?"},
              {"tools", Json::array({Json{{"type", "tool_search"}}, crm})}, {"store", false}};
    if (max_output_tokens) { body["max_output_tokens"] = *max_output_tokens; }
    if (max_tool_calls) { body["max_tool_calls"] = *max_tool_calls; }
    return body;
}

const infernix::GeneratedToolCall kResponsesSearch{.name = "tool_search", .arguments_json = R"({"paths":["crm"]})"};
const infernix::GeneratedToolCall kResponsesClient{.name = "crm__list_open_orders", .arguments_json = R"({"customer":"c1"})"};

int test_responses(ScriptedBackend& backend, const test::LoopbackServer& server) {
    int failures       = 0;
    const auto request = [&](const std::string& name, const Json& body, int expected_status = 200) -> Json {
        const auto result = server.post("/v1/responses", body);
        if (!result) {
            ++failures;
            std::cerr << "FAIL: responses " << name << ": no response\n";
            return Json();
        }
        dump("responses_" + name, result->body, false);
        failures += check(result->status == expected_status,
                          "responses " + name + ": HTTP " + std::to_string(result->status) + " " + result->body);
        return Json::parse(result->body, nullptr, false);
    };

    backend.script([](int n) { return n == 0 ? generation({kResponsesSearch}) : generation({}, "Two orders."); });
    Json answer = request("search_then_answer", responses_body());
    auto items  = types(answer["output"]);
    failures += check(answer["status"] == "completed" && backend.runs() == 2 && backend.continuations() == 1 &&
                          count(items, "tool_search_call") == 1 && count(items, "tool_search_output") == 1 &&
                          !items.empty() && items.back() == "message",
                      "responses: a search followed by an answer " + answer.dump());
    failures += check(answer.contains("temperature") && answer["temperature"].get<double>() == 0.0,
                      "responses: an aggregate Response reported a continuation's sampling " + answer.dump());

    backend.script([](int) { return generation({kResponsesSearch, kResponsesClient}); });
    answer = request("search_and_client", responses_body());
    items  = types(answer["output"]);
    failures += check(answer["status"] == "completed" && backend.runs() == 1 && backend.continuations() == 0 &&
                          count(items, "tool_search_output") == 1 && count(items, "function_call") == 1,
                      "responses: a search beside a client call " + answer.dump());

    backend.script([](int) { return generation({kResponsesSearch}, {}, infernix::FinishReason::OutputLimit); });
    answer = request("search_cut", responses_body());
    items  = types(answer["output"]);
    failures += check(answer["status"] == "incomplete" && backend.runs() == 1 && backend.continuations() == 0 &&
                          count(items, "tool_search_output") == 1,
                      "responses: a search the output limit cut " + answer.dump());

    // The round limit ends the response as completed (the last generation's search shown, nothing more).
    backend.script([](int) { return generation({kResponsesSearch}); });
    answer = request("round_limit", responses_body());
    failures += check(answer["status"] == "completed" && backend.runs() == 10 && backend.continuations() == 9,
                      "responses: the round limit " + answer.dump().substr(0, 400));

    backend.script([](int) { return generation({kResponsesSearch}); });
    answer = request("max_tool_calls", responses_body(std::nullopt, 1));
    items  = types(answer["output"]);
    failures += check(answer["status"] == "completed" && backend.runs() == 1 && backend.continuations() == 0 &&
                          count(items, "tool_search_output") == 1,
                      "responses: max_tool_calls " + answer.dump());

    backend.script([](int) { return generation({kResponsesSearch}); });
    answer = request("no_tokens_left", responses_body(20));
    failures += check(answer["status"] == "incomplete" && backend.runs() == 1 && backend.continuations() == 0,
                      "responses: no output tokens left " + answer.dump());
    failures += check(last_logged_finish(server) == "output_limit",
                      "RX-706: responses: telemetry records the output limit, got " + last_logged_finish(server));

    backend.script([](int) { return generation({kResponsesSearch}); }, Continuation::ContextFull);
    answer = request("context_full", responses_body());
    failures += check(answer["status"] == "incomplete" && backend.runs() == 1 && backend.continuations() == 1,
                      "responses: a continuation over the context " + answer.dump());
    failures += check(last_logged_finish(server) == "context_capacity",
                      "RX-706: responses: telemetry records the context window, got " + last_logged_finish(server));

    backend.script([](int) { return generation({kResponsesSearch}); }, Continuation::Refuse);
    answer = request("continuation_refused", responses_body(), 400);
    failures += check(backend.runs() == 1 && backend.continuations() == 1,
                      "responses: a refused continuation " + answer.dump());

    // A cancelled generation holding a search: the search does not run and nothing continues; the Response is
    // answered as cancelled.
    backend.script([](int) { return generation({kResponsesSearch}, {}, infernix::FinishReason::Cancelled); });
    answer = request("search_cancelled", responses_body());
    items  = types(answer["output"]);
    std::string search_status;
    for (const Json& item : answer.value("output", Json::array())) {
        if (item.value("type", "") == "tool_search_call") { search_status = item.value("status", ""); }
    }
    // The search never ran: its call Item is incomplete.
    failures += check(answer["status"] == "cancelled" && backend.runs() == 1 && backend.continuations() == 0 &&
                          count(items, "tool_search_call") == 1 && count(items, "tool_search_output") == 0 &&
                          search_status == "incomplete",
                      "responses: a cancelled generation holding a search " + answer.dump());
    failures += check_cancelled_stream(backend, server, "/v1/responses", responses_body(), kResponsesSearch, "responses",
                                       {"response.completed", "response.failed", "response.incomplete"},
                                       "tool_search_output");
    failures += check_client_left_before_search(backend, server, "/v1/responses", responses_body(), kResponsesSearch,
                                                "responses");

    backend.script([](int n) { return n == 0 ? generation({kResponsesSearch}) : generation({}, "Two orders."); });
    Json body      = responses_body();
    body["stream"] = true;
    const auto streamed = server.post("/v1/responses", body);
    if (!streamed) {
        failures += check(false, "responses: no streamed response");
    } else {
        dump("responses_stream", streamed->body, true);
        const auto frames = test::sse_frames(streamed->body);
        failures += check(streamed->status == 200 && !frames.empty() && frames.back().event == "response.completed" &&
                              backend.runs() == 2 && streamed->body.find("tool_search_output") != std::string::npos,
                          "responses: a streamed search and answer " + streamed->body.substr(0, 400));
    }
    return failures;
}

} // namespace

// The last request's terminal record of the server's request log.
Json last_terminal(const std::filesystem::path& log) {
    std::ifstream in(log);
    Json last;
    for (std::string line; std::getline(in, line);) {
        const Json record = Json::parse(line, nullptr, false);
        const std::string event = record.value("event", "");
        if (event == "request_done" || event == "request_error") { last = record; }
    }
    return last;
}

// A response whose first generation returned and whose second could not be prepared, or failed: the request fails as before, and its
// one record names the generation that ran. A failure of the first names none, nor does a response that finishes.
int test_completed_in_failures(ScriptedBackend& backend, const test::LoopbackServer& server, const std::filesystem::path& log) {
    int failures     = 0;
    const auto throws = [](int) -> GenerationOutcome {
        throw ApiException(ApiError{.status = 500, .type = "server_error", .message = "failed by the test", .code = "test_failure"});
    };
    for (const auto& [path, body, search] :
         {std::tuple{"/v1/messages", anthropic_body(), kAnthropicSearch}, std::tuple{"/v1/responses", responses_body(), kResponsesSearch}}) {
        for (const bool stream : {false, true}) {
            Json request      = body;
            request["stream"] = stream;
            const std::string name = std::string(path) + (stream ? " streamed" : "");
            const auto counts      = [&](const std::string& what, bool error, int generations) {
                (void)server.post(path, request);
                const Json record = last_terminal(log);
                const GenerationOutcome one = generation({search});
                const Json completed        = record.value("completed", Json::object());
                failures += check(record.value("event", "") == (error ? "request_error" : "request_done") &&
                                      completed.value("generations", 0) == generations &&
                                      completed.value("completion_tokens", 0) == generations * one.completion_tokens &&
                                      completed.value("prompt_tokens", 0) == generations * one.prompt_tokens,
                                  name + ": " + what + " " + record.dump());
            };
            backend.script([&](int) { return generation({search}); }, Continuation::Refuse);
            counts("a continuation that cannot be prepared", true, 1);
            backend.script([&](int n) { return n == 0 ? generation({search}) : throws(n); });
            counts("a second generation that fails", true, 1);
            backend.script(throws);
            counts("a first generation that fails", true, 0);
            backend.script([&](int n) { return n == 0 ? generation({search}) : generation({}, "Sunny."); });
            counts("a response that finishes", false, 0);
        }
    }
    return failures;
}

int main() try {
    ScriptedBackend backend;
    const std::filesystem::path log = infernix::test::unique_temp_path("tool_rounds.jsonl");
    const test::LoopbackServer server(backend, std::chrono::seconds(30), [&](ServeOptions& options) { options.request_log_jsonl = log.string(); });
    int failures = 0;
    failures += test_completed_in_failures(backend, server, log);
    failures += test_anthropic(backend, server);
    failures += test_responses(backend, server);
    if (failures != 0) {
        std::cerr << failures << " server tool round check(s) failed\n";
        return 1;
    }
    std::cout << "server tool rounds: all checks passed\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
}
