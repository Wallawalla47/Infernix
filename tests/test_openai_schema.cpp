#include "serve/generation_service.h"
#include "serve/http_server.h"
#include "serve/openai_chat.h"
#include "serve/openai_common.h"
#include "serve/translate.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using Json = infernix::serve::RequestJson;
using namespace infernix::serve;

int check(bool condition, const std::string& label) {
    if (condition) { return 0; }
    std::cerr << "FAIL: " << label << '\n';
    return 1;
}

template <typename Function>
ApiError api_error(Function&& function) {
    try {
        function();
    } catch (const ApiException& exception) { return exception.error(); }
    return ApiError{.status = 0, .message = "no exception"};
}

template <typename Function>
bool throws_logic(Function&& function) {
    try {
        function();
    } catch (const std::logic_error&) { return true; }
    return false;
}

RequestLimits limits() { return RequestLimits{.default_max_tokens = 512}; }

Json base_request() {
    return Json{{"model", "qwen"},
                {"messages", Json::array({Json{{"role", "user"}, {"content", "hello"}}})}};
}

OpenAIChatRequest parse(Json body) { return parse_chat_completion_request(body, limits()); }

ResolvedPromptSemantics semantics(const GenerationRequest& request) {
    ServeOptions server;
    return resolve_prompt_semantics(request, server);
}

infernix::PromptInput prompt(const GenerationRequest& request) {
    return to_prompt_input(request, semantics(request), {});
}

infernix::RequestOptions options(const GenerationRequest& request) {
    ServeOptions server;
    return to_request_options(request, server, semantics(request), true);
}

Json parse_sse(const std::string& event) {
    constexpr std::string_view prefix = "data: ";
    if (!event.starts_with(prefix) || !event.ends_with("\n\n")) {
        throw std::runtime_error("invalid SSE framing");
    }
    return Json::parse(event.substr(prefix.size(), event.size() - prefix.size() - 2));
}

int test_request_envelope_and_sampling() {
    int failures                  = 0;
    Json body                     = base_request();
    body["stream"]                = true;
    body["stream_options"]        = Json{{"include_usage", true}, {"include_obfuscation", false}};
    body["max_completion_tokens"] = 48;
    body["max_tokens"]            = 9;
    body["temperature"]           = 0.7;
    body["top_p"]                 = 0.8;
    body["presence_penalty"]      = 0.3;
    body["frequency_penalty"]     = -0.2;
    body["seed"]                  = -1;
    body["top_k"]                 = 17;
    body["min_p"]                 = 0.05;
    body["timings_per_token"]     = true;
    body["return_progress"]       = true;

    const OpenAIChatRequest request = parse(body);
    failures += check(request.model == "qwen", "model remains in OpenAI envelope");
    failures += check(request.stream && request.include_usage, "stream metadata parsed");
    failures += check(request.timings_per_token && request.return_progress,
                      "llama.cpp response observations remain in the protocol envelope");
    failures += check(request.output_tokens_explicit && request.generation.max_tokens == 48,
                      "max_completion_tokens wins and explicitness stays in envelope");
    failures += check(request.generation.sampling.seed == std::numeric_limits<std::uint64_t>::max(),
                      "signed seed maps modulo 2^64");
    failures +=
        check(request.generation.sampling.top_k == 17 && request.generation.sampling.min_p == 0.05,
              "compatible sampler extensions parsed");
    const infernix::RequestOptions translated = options(request.generation);
    failures +=
        check(translated.execution.sampling.top_k == 17, "top_k reaches Engine request options");
    failures +=
        check(translated.execution.sampling.min_p && *translated.execution.sampling.min_p == 0.05F,
              "min_p reaches Engine request options");
    failures +=
        check(translated.execution.sampling.seed == std::numeric_limits<std::uint64_t>::max(),
              "signed seed reaches Engine request options");

    const OpenAIChatRequest defaults = parse(base_request());
    failures +=
        check(!defaults.stream && !defaults.include_usage && !defaults.output_tokens_explicit &&
                  !defaults.timings_per_token && !defaults.return_progress &&
                  defaults.generation.max_tokens == limits().default_max_tokens,
              "protocol defaults remain outside GenerationRequest");

    Json malformed              = base_request();
    malformed["stream_options"] = true;
    failures += check(api_error([&] { (void)parse(malformed); }).param == "stream_options",
                      "malformed stream_options rejected");
    malformed                      = base_request();
    malformed["timings_per_token"] = "yes";
    failures += check(api_error([&] { (void)parse(malformed); }).param == "timings_per_token",
                      "non-boolean timings_per_token rejected");
    malformed                    = base_request();
    malformed["return_progress"] = 1;
    failures += check(api_error([&] { (void)parse(malformed); }).param == "return_progress",
                      "non-boolean return_progress rejected");
    return failures;
}

int test_standard_field_policy() {
    int failures  = 0;
    auto rejected = [&](const char* key, Json value, const char* code) {
        Json body            = base_request();
        body[key]            = std::move(value);
        const ApiError error = api_error([&] { (void)parse(body); });
        failures += check(error.param == key && error.code == code,
                          std::string(key) + " non-neutral value rejected");
    };

    rejected("n", 2, "n_not_supported");
    rejected("logit_bias", Json{{"12", 1}}, "logit_bias_not_supported");
    rejected("logprobs", true, "logprobs_not_supported");
    rejected("top_logprobs", 2, "logprobs_not_supported");
    rejected("modalities", Json::array({"text", "audio"}), "modality_not_supported");
    rejected("web_search_options", Json::object(), "web_search_not_supported");
    rejected("moderation", Json::object(), "moderation_not_supported");
    rejected("verbosity", "high", "verbosity_not_supported");
    rejected("store", true, "store_not_supported");
    rejected("functions", Json::array({Json{{"name", "legacy"}}}), "legacy_tools_not_supported");

    Json neutral                      = base_request();
    neutral["n"]                      = 1;
    neutral["logit_bias"]             = Json{{"12", 0}, {"13", 0.0}};
    neutral["logprobs"]               = false;
    neutral["top_logprobs"]           = 0;
    neutral["response_format"]        = Json{{"type", "text"}};
    neutral["modalities"]             = Json::array({"text"});
    neutral["audio"]                  = Json{{"voice", "alloy"}};
    neutral["prediction"]             = Json{{"type", "content"}, {"content", "expected"}};
    neutral["verbosity"]              = "medium";
    neutral["store"]                  = false;
    neutral["functions"]              = Json::array();
    neutral["function_call"]          = "auto";
    neutral["metadata"]               = Json{{"trace", "client"}};
    neutral["user"]                   = "user-1";
    neutral["safety_identifier"]      = "safe-1";
    neutral["prompt_cache_key"]       = "cache-1";
    neutral["prompt_cache_options"]   = Json{{"retention", "24h"}};
    neutral["prompt_cache_retention"] = "24h";
    // The official SDKs' types spell the other value with a hyphen (IC-D185).
    for (const char* value : {"in_memory", "in-memory"}) {
        Json retention = base_request();
        retention["prompt_cache_retention"] = value;
        failures += check(api_error([&] { (void)parse(retention); }).status == 0,
                          std::string("prompt_cache_retention accepts ") + value);
    }
    {
        Json retention = base_request();
        retention["prompt_cache_retention"] = "inmemory";
        failures += check(api_error([&] { (void)parse(retention); }).param == "prompt_cache_retention",
                          "another prompt_cache_retention is refused");
    }
    neutral["service_tier"]           = "priority";
    neutral["future_unknown_field"]   = Json{{"value", 1}};
    failures += check(parse(neutral).generation.messages.size() == 1,
                      "neutral controls and advisory hints are accepted");

    Json zero_limit                     = base_request();
    zero_limit["max_completion_tokens"] = 0;
    const OpenAIChatRequest zero        = parse(zero_limit);
    failures += check(zero.output_tokens_explicit && zero.generation.max_tokens == 0,
                      "an explicit zero output limit reaches Engine's no-generation path");

    for (const char* key : {"max_completion_tokens", "max_tokens"}) {
        Json unlimited               = base_request();
        unlimited[key]               = -1;
        const OpenAIChatRequest open = parse(unlimited);
        failures += check(!open.output_tokens_explicit &&
                              open.generation.max_tokens == limits().default_max_tokens,
                          std::string(key) + " -1 takes the omitted-limit path");
        unlimited[key] = -2;
        failures += check(api_error([&] { (void)parse(unlimited); }).param == key,
                          std::string(key) + " below -1 rejected");
    }
    Json fallback                     = base_request();
    fallback["max_completion_tokens"] = -1;
    fallback["max_tokens"]            = 9;
    const OpenAIChatRequest legacy    = parse(fallback);
    failures += check(legacy.output_tokens_explicit && legacy.generation.max_tokens == 9,
                      "max_completion_tokens -1 leaves the legacy max_tokens in force");
    return failures;
}

int test_prompt_cache_boundaries() {
    using Location = infernix::PromptCacheMarkerLocation;
    using Evidence = infernix::SharedCandidateEvidence;
    int failures   = 0;
    for (const char* role : {"user", "system", "developer"}) {
        Json body = base_request();
        body["messages"].push_back(Json{{"role", role}, {"content", "complete message"}});
        const auto prepared = prompt(parse(body).generation);
        const auto& markers = prepared.context_cache.markers;
        failures += check(
            markers.size() == 1 && markers[0].location == Location::MessagePartBoundary &&
                markers[0].after_message_count == 2 && markers[0].after_message_part_count == 1 &&
                markers[0].evidence == Evidence::DefaultAutomatic,
            std::string(role) + " automatic cache ends at the final source part");
    }

    Json multipart                      = base_request();
    multipart["messages"][0]["content"] = Json::array(
        {Json{{"type", "text"}, {"text", "first"}}, Json{{"type", "text"}, {"text", "second"}}});
    multipart["prompt_cache_options"] = Json{{"mode", "implicit"}};
    const auto requested              = prompt(parse(multipart).generation);
    failures +=
        check(requested.context_cache.markers.size() == 1 &&
                  requested.context_cache.markers[0].location == Location::MessagePartBoundary &&
                  requested.context_cache.markers[0].after_message_part_count == 2 &&
                  requested.context_cache.markers[0].evidence == Evidence::RequestedAutomatic,
              "requested implicit caching uses the final source part");
    multipart["prompt_cache_options"] = Json{{"mode", "explicit"}};
    const auto disabled               = prompt(parse(multipart).generation);
    failures += check(disabled.context_cache.markers.empty() &&
                          !disabled.context_cache.allow_engine_automatic_shared_prefixes,
                      "explicit mode without markers disables automatic shared writes");

    Json marked                      = base_request();
    marked["messages"][0]["content"] = Json::array();
    for (int index = 0; index < 4; ++index) {
        marked["messages"][0]["content"].push_back(
            Json{{"type", "text"},
                 {"text", "section " + std::to_string(index)},
                 {"prompt_cache_breakpoint", Json{{"mode", "explicit"}}}});
    }
    const auto merged = prompt(parse(marked).generation);
    failures += check(merged.context_cache.markers.size() == 4,
                      "automatic caching reuses an explicitly marked final part");
    for (std::size_t index = 0; index < merged.context_cache.markers.size(); ++index) {
        const auto& marker = merged.context_cache.markers[index];
        failures += check(
            marker.location == Location::MessagePartBoundary &&
                marker.after_message_part_count == index + 1 &&
                infernix::has_shared_candidate_evidence(marker.evidence, Evidence::ExplicitBoundary),
            "explicit part locations survive automatic merging");
    }
    failures +=
        check(merged.context_cache.markers.size() == 4 &&
                  infernix::has_shared_candidate_evidence(
                      merged.context_cache.markers.back().evidence, Evidence::DefaultAutomatic),
              "the final explicit part also carries the automatic opportunity");
    marked["messages"][0]["content"].push_back(Json{{"type", "text"}, {"text", "new tail"}});
    const auto full = prompt(parse(marked).generation);
    failures += check(full.context_cache.markers.size() == 4,
                      "automatic caching yields to four explicit boundaries");
    for (std::size_t index = 0; index < full.context_cache.markers.size(); ++index) {
        const auto& marker = full.context_cache.markers[index];
        failures += check(marker.location == Location::MessagePartBoundary &&
                              marker.after_message_part_count == index + 1 &&
                              marker.evidence == Evidence::ExplicitBoundary,
                          "a later implicit target does not displace an explicit boundary");
    }

    Json assistant = base_request();
    assistant["messages"].push_back(Json{{"role", "assistant"}, {"content", "partial answer"}});
    const auto assistant_prompt = prompt(parse(assistant).generation);
    failures += check(assistant_prompt.context_cache.markers.size() == 1 &&
                          assistant_prompt.context_cache.markers[0].location ==
                              Location::MessagePartBoundary &&
                          assistant_prompt.context_cache.markers[0].after_message_count == 2,
                      "assistant content retains its part boundary for continuation");

    Json tool = base_request();
    tool["messages"].push_back(
        Json{{"role", "assistant"},
             {"tool_calls",
              Json::array({Json{{"id", "call_cache"},
                                {"type", "function"},
                                {"function", Json{{"name", "lookup"}, {"arguments", "{}"}}}}})}});
    tool["messages"].push_back(
        Json{{"role", "tool"}, {"tool_call_id", "call_cache"}, {"content", "result"}});
    const auto tool_prompt = prompt(parse(tool).generation);
    failures +=
        check(tool_prompt.context_cache.markers.size() == 1 &&
                  tool_prompt.context_cache.markers[0].location == Location::MessagePartBoundary &&
                  tool_prompt.context_cache.markers[0].after_message_count == 3,
              "tool results retain their content boundary when a result group grows");
    return failures;
}

int test_constrained_decoding_extensions() {
    int failures               = 0;
    Json body                  = base_request();
    body["structured_outputs"] = Json{{"choice", {"", "yes", "你好"}}};
    const auto choice          = options(parse(body).generation).constraint;
    failures += check(choice == infernix::OutputConstraint::choice({"", "yes", "你好"}),
                      "choice literals were changed in Engine translation");
    body["structured_outputs"] = Json{{"regex", ""}};
    failures +=
        check(options(parse(body).generation).constraint == infernix::OutputConstraint::regex(""),
              "empty regex was dropped in Engine translation");
    failures += check(!prompt(parse(body).generation).options.response_format,
                      "a regex constraint became the prompt's response format");
    for (const auto& value : {Json{{"choice", Json::array()}}, Json{{"choice", {"a", 1}}},
                              Json{{"regex", 7}}, Json{{"regex", "a"}, {"choice", {"a"}}}}) {
        body["structured_outputs"] = value;
        failures += check(api_error([&] { (void)parse(body); }).status == 400,
                          "invalid choice/regex request accepted");
    }
    for (const auto kind :
         {infernix::RequestErrorKind::InvalidChoice, infernix::RequestErrorKind::InvalidRegex}) {
        const auto param = kind == infernix::RequestErrorKind::InvalidChoice
                               ? "structured_outputs.choice"
                               : "structured_outputs.regex";
        const auto error = request_error_to_api_error(infernix::RequestError(kind, "invalid"), param);
        failures += check(error.status == 400 && error.param == param &&
                              error.code == (kind == infernix::RequestErrorKind::InvalidChoice
                                                 ? "invalid_choice"
                                                 : "invalid_regex"),
                          "choice/regex error was misclassified");
    }
    body["structured_outputs"] = Json{{"grammar", "root ::= \"yes\" | \"no\""}};
    const auto parsed          = parse(body);
    failures += check(parsed.generation.constraint->source == "root ::= \"yes\" | \"no\"" &&
                          options(parsed.generation).constraint == parsed.generation.constraint,
                      "GBNF must survive protocol-to-Engine translation");
    body["stop"] = "yes";
    failures += check(api_error([&] { (void)parse(body); }).param == "structured_outputs.grammar",
                      "grammar with custom stops accepted");
    for (const auto& value : {Json{{"grammar", ""}}, Json{{"json", Json::object()}}, Json("bad")}) {
        body                       = base_request();
        body["structured_outputs"] = value;
        failures += check(api_error([&] { (void)parse(body); }).status == 400,
                          "malformed structured_outputs accepted");
    }
    for (const char* alias :
         {"grammar", "guided_json", "guided_regex", "guided_choice", "guided_grammar"}) {
        body        = base_request();
        body[alias] = "root ::= \"yes\"";
        failures += check(api_error([&] { (void)parse(body); }).param == alias,
                          "unsupported constrained-decoding alias accepted");
    }
    body                    = base_request();
    body["response_format"] = Json{{"type", "json_object"}};
    failures += check(options(parse(body).generation).constraint->kind ==
                          infernix::OutputConstraintKind::JsonObject,
                      "JSON object mode lost in Engine translation");
    failures += check(prompt(parse(body).generation).options.response_format ==
                          infernix::OutputConstraint::json_object(),
                      "JSON object mode lost in the prompt's response format");
    failures += check(!prompt(parse(base_request()).generation).options.response_format,
                      "a text request carries a response format");
    const Json schema = {
        {"type", "object"},
        {"properties", {{"description", {{"type", "string"}}}, {"a", {{"type", "integer"}}}}}};
    body["response_format"] =
        Json{{"type", "json_schema"},
             {"json_schema", {{"name", "answer"}, {"strict", false}, {"schema", schema}}}};
    const auto typed = parse(body).generation;
    failures += check(typed.constraint->kind == infernix::OutputConstraintKind::JsonSchema &&
                          typed.constraint->source == schema.dump() &&
                          typed.constraint_param == "response_format.json_schema.schema",
                      "JSON schema source/order or diagnostic location lost");
    failures += check(prompt(typed).options.response_format == infernix::OutputConstraint::json_schema(schema.dump()),
                      "JSON schema source/order lost in the prompt's response format");
    // The format's optional members sent as null, as a client that serializes its unset fields does, are absent.
    {
        Json nulls = body;
        nulls["response_format"]["json_schema"]["description"] = nullptr;
        nulls["response_format"]["json_schema"]["strict"]      = nullptr;
        const ApiError refused = api_error([&] { (void)parse(nulls); });
        failures += check(refused.status == 0 && parse(nulls).generation.constraint == typed.constraint,
                          "a JSON schema format's null description was refused: " + refused.message);
        nulls["response_format"]["json_schema"]["description"] = 7;
        failures += check(api_error([&] { (void)parse(nulls); }).param == "response_format.json_schema.description",
                          "a JSON schema format's numeric description was accepted");
    }
    body["tools"] = Json::array(
        {Json{{"type", "function"},
              {"function", {{"name", "lookup"}, {"parameters", {{"type", "object"}}}}}}});
    const auto combined = parse(body).generation;
    failures +=
        check(combined.constraint && combined.uses_tools(), "JSON output blocked active tools");
    const std::vector<std::string> schema_paths{combined.tools[0].schema_param};
    const auto tool_error = request_error_to_api_error(
        infernix::RequestError(infernix::RequestErrorKind::UnsupportedJsonSchema, "bad tool schema",
                             "/0/parameters/properties/x/format",
                             infernix::RequestErrorSource::Tools),
        combined.constraint_param, schema_paths);
    failures += check(tool_error.param == "tools/0/function/parameters/properties/x/format",
                      "combined request attributed tool error to body schema");
    body["structured_outputs"] = Json{{"grammar", "root ::= \"x\""}};
    failures +=
        check(api_error([&] { (void)parse(body); }).status == 400, "conflicting formats accepted");
    const auto error = request_error_to_api_error(
        infernix::RequestError(infernix::RequestErrorKind::UnsupportedJsonSchema, "unsupported keyword",
                             "/properties/x/format"),
        typed.constraint_param);
    failures += check(error.param == "response_format.json_schema.schema/properties/x/format" &&
                          error.code == "unsupported_json_schema",
                      "schema error lost its source path");
    return failures;
}

Json function_tool(std::string name = "weather", bool strict = false) {
    return Json{{"type", "function"},
                {"function", Json{{"name", std::move(name)},
                                  {"description", "Get weather"},
                                  {"parameters", Json{{"type", "object"}}},
                                  {"strict", strict}}}};
}

int test_tool_name_diagnostics() {
    int failures = 0;

    Json body                                    = base_request();
    body["tools"]                               = Json::array({function_tool("weather")});
    body["tools"][0]["function"]["name"]        = "mcp.weather";
    const std::string limit_spec =
        "[A-Za-z0-9_-]{1," + std::to_string(kMaximumToolNameLength) + "}";
    const ApiError invalid_name                  = api_error([&] { (void)parse(body); });
    failures += check(invalid_name.status == 400 &&
                          invalid_name.param == "tools[0].function.name" &&
                          invalid_name.message.find("'mcp.weather'") != std::string::npos &&
                          invalid_name.message.find("11 bytes") != std::string::npos &&
                          invalid_name.message.find(limit_spec) != std::string::npos,
                      "invalid tool name rejection names the value, its length, and its location");

    body["tools"][0]["function"]["name"] = Json::array({"not", "a", "string"});
    const ApiError non_string             = api_error([&] { (void)parse(body); });
    failures += check(non_string.param == "tools[0].function.name" &&
                          non_string.message.find("must be a string") != std::string::npos &&
                          non_string.message.find("array") != std::string::npos,
                      "non-string tool name rejection reports the actual JSON type");

    body                                 = base_request();
    body["tools"]                        = Json::array({function_tool("weather")});
    body["tools"][0]["function"]["name"] = "bad\nname";
    const ApiError escaped               = api_error([&] { (void)parse(body); });
    failures += check(escaped.message.find("bad\\x0aname") != std::string::npos &&
                          escaped.message.find('\n') == std::string::npos,
                      "control characters in a rejected name are escaped, not embedded raw");

    // Regression for VS Code Copilot agent traffic: MCP activation wrappers are
    // synthesized as "activate_fallback_mcp_<server>_<tool>" and exceed the
    // OpenAI 64-byte limit; the Engine must accept them up to the shared cap.
    const std::string mcp_name =
        "activate_fallback_mcp_pgsql-tools_pgsql_get_dashboard_metric_data";
    body["tools"][0]["function"]["name"] = mcp_name;
    const OpenAIChatRequest mcp_ok        = parse(body);
    failures += check(mcp_name.size() == 65 && mcp_ok.generation.tools.size() == 1 &&
                          mcp_ok.generation.tools[0].name == mcp_name,
                      "MCP wrapper names longer than 64 bytes are accepted");

    Json history = base_request();
    history["messages"] = Json::array(
        {Json{{"role", "user"}, {"content", "hi"}},
         Json{{"role", "assistant"},
              {"content", nullptr},
              {"tool_calls",
               Json::array({Json{{"id", "call_1"},
                                 {"type", "function"},
                                 {"function",
                                  Json{{"name", "mcp.weather"}, {"arguments", "{}"}}}}})}}});
    const ApiError history_error = api_error([&] { (void)parse(history); });
    failures += check(history_error.param == "messages[1].tool_calls[0].function.name" &&
                          history_error.message.find("'mcp.weather'") != std::string::npos,
                      "invalid historical tool_call name reports its message location");

    Json allowed        = base_request();
    allowed["tools"]    = Json::array({function_tool("weather")});
    allowed["tool_choice"] =
        Json{{"type", "allowed_tools"},
             {"allowed_tools",
              Json{{"mode", "auto"},
                   {"tools", Json::array({Json{{"type", "function"}, {"name", "bad.name"}}})}}}};
    const ApiError allowed_error = api_error([&] { (void)parse(allowed); });
    failures += check(allowed_error.param == "tool_choice.allowed_tools.tools[0].name",
                      "invalid allowed_tools name reports its location");

    return failures;
}

int test_tools() {
    int failures                      = 0;
    Json body                         = base_request();
    body["tools"]                     = Json::array({function_tool()});
    const OpenAIChatRequest automatic = parse(body);
    failures += check(automatic.generation.uses_tools(), "function tools default to auto");
    failures += check(automatic.generation.constrains_tools() &&
                          !options(automatic.generation).output.preserve_special_tokens,
                      "ordinary auto tools must receive basic constraints");
    failures += check(prompt(automatic.generation).options.tool_jsons.size() == 1,
                      "auto tools reach PromptInput");
    body["tool_constraints"] = "auto";
    failures += check(!parse(body).generation.constrains_tools(),
                      "explicit auto did not select request-driven constraints");
    body["tool_choice"] = "required";
    failures +=
        check(parse(body).generation.constrains_tools(), "auto relaxed required tool choice");
    body.erase("tool_choice");
    body.erase("tool_constraints");

    // MN-01: the chat template reads the client's tool object as sent, as the reference rendering does: every member,
    // unknown ones included, in its order.
    body["tools"][0]["future_item_field"]                 = "kept";
    body["tools"][0]["function"]["future_function_field"] = "kept";
    const std::string passed_definition = prompt(parse(body).generation).options.tool_jsons[0];
    failures += check(passed_definition == body["tools"][0].dump(),
                      "an OpenAI Chat tool does not reach the chat template as the client sent it");

    body["tool_choice"]          = "none";
    body["parallel_tool_calls"]  = false;
    const OpenAIChatRequest none = parse(body);
    failures += check(!none.generation.uses_tools() &&
                          prompt(none.generation).options.tool_jsons.size() == 1,
                      "tool_choice none keeps declarations in the prompt");

    body["tool_choice"] = "required";
    failures += check(parse(body).generation.tool_choice.mode == ToolChoiceMode::Required,
                      "required choice reaches generation");
    body["tool_choice"] = Json{{"type", "function"}, {"function", Json{{"name", "weather"}}}};
    failures += check(parse(body).generation.tool_choice.allowed_names ==
                              std::vector<std::string>{"weather"} &&
                          !parse(body).generation.tool_choice.parallel,
                      "named choice selects exactly one invocation");

    body          = base_request();
    body["tools"] = Json::array({function_tool(), function_tool("search")});
    body["tool_choice"] =
        Json{{"type", "allowed_tools"},
             {"allowed_tools",
              Json{{"mode", "auto"},
                   {"tools", Json::array({Json{{"type", "function"}, {"name", "search"}}})}}}};
    const GenerationRequest allowed = parse(body).generation;
    failures += check(allowed.tools.size() == 2 &&
                          allowed.tool_choice.allowed_names == std::vector<std::string>{"search"} &&
                          prompt(allowed).options.tool_jsons.size() == 2,
                      "allowed_tools preserves declarations and selects callable names");

    body["tool_choice"] =
        Json{{"type", "allowed_tools"},
             {"mode", "auto"},
             {"tools", Json::array({Json{{"type", "function"}, {"name", "weather"}}})}};
    const GenerationRequest direct_allowed = parse(body).generation;
    failures +=
        check(direct_allowed.tools.size() == 2 &&
                  direct_allowed.tool_choice.allowed_names == std::vector<std::string>{"weather"},
              "direct allowed_tools compatibility shape is accepted");
    body["tool_choice"]["mode"] = "required";
    failures += check(parse(body).generation.tool_choice.mode == ToolChoiceMode::Required,
                      "allowed_tools required reaches generation");
    body["tool_choice"]["mode"]             = "auto";
    body["tool_choice"]["tools"][0]["name"] = "missing";
    failures += check(
        api_error([&] { (void)parse(body); }).param == "tool_choice.allowed_tools.tools[0].name",
        "allowed_tools rejects names absent from the declared tool set");

    // IC-D18: OpenAI's Chat form of an entry names the tool in an object under its type.
    body          = base_request();
    body["tools"] = Json::array({function_tool(), function_tool("search"),
                                 Json{{"type", "custom"}, {"custom", Json{{"name", "shell"}}}}});
    const auto allow = [&](const Json& entries) {
        body["tool_choice"] =
            Json{{"type", "allowed_tools"}, {"allowed_tools", Json{{"mode", "auto"}, {"tools", entries}}}};
    };
    const auto entry_error = [&](const Json& entry) {
        allow(Json::array({entry}));
        return api_error([&] { (void)parse(body); });
    };
    allow(Json::array({Json{{"type", "function"}, {"function", Json{{"name", "search"}}}},
                       Json{{"type", "custom"}, {"custom", Json{{"name", "shell"}}}}}));
    const GenerationRequest nested_allowed = parse(body).generation;
    failures += check(nested_allowed.tools.size() == 3 && nested_allowed.tool_choice.mode == ToolChoiceMode::Auto &&
                          nested_allowed.tool_choice.allowed_names == std::vector<std::string>{"search", "shell"},
                      "allowed_tools entries in the Chat Completions form select their tools");
    const std::string entry_path = "tool_choice.allowed_tools.tools[0]";
    failures += check(entry_error(Json{{"type", "function"}, {"function", Json{{"name", "missing"}}}}).param ==
                          entry_path + ".function.name",
                      "a nested allowed tool that is not declared is refused at its name");
    failures += check(entry_error(Json{{"type", "function"}, {"function", Json{{"name", "bad.name"}}}}).param ==
                          entry_path + ".function.name",
                      "a malformed nested allowed tool name is refused at its name");
    failures += check(entry_error(Json{{"type", "function"}, {"function", Json::object()}}).param ==
                          entry_path + ".function.name",
                      "a nested allowed tool without a name is refused");
    failures += check(entry_error(Json{{"type", "function"}, {"function", "search"}}).param ==
                          entry_path + ".function",
                      "a nested allowed tool that is not an object is refused");
    failures += check(entry_error(Json{{"type", "function"}, {"custom", Json{{"name", "shell"}}}}).param ==
                          entry_path + ".name",
                      "an allowed tool entry whose object is of another type is refused");
    failures += check(
        entry_error(Json{{"type", "function"}, {"name", "weather"}, {"function", Json{{"name", "search"}}}}).param ==
            entry_path + ".name",
        "an allowed tool entry that names two tools is refused");

    body          = base_request();
    body["tools"] = Json::array({function_tool("weather", true)});
    failures += check(
        parse(body).generation.tools[0].strict &&
            Json::parse(
                prompt(parse(body).generation).options.tool_jsons[0])["function"]["strict"] == true,
        "strict survives prompt and request translation");
    body["tools"][0]["function"]["strict"] = 1;
    failures += check(api_error([&] { (void)parse(body); }).param == "tools[0].function.strict",
                      "a non-boolean strict is refused");
    body["tools"][0]["function"]["strict"] = true;
    // OpenAI's Chat form nests `syntax` and `definition` in an object under `grammar` (IC-D182).
    body["tools"] = Json::array({Json{{"type", "custom"},
                                      {"custom",
                                       Json{{"name", "shell"},
                                            {"description", "Run a shell command"},
                                            {"format", Json{{"type", "grammar"},
                                                             {"grammar", Json{{"syntax", "lark"},
                                                                              {"definition", "start: /.+/"}}}}}}}}});
    const GenerationRequest custom_tools = parse(body).generation;
    failures += check(custom_tools.tools.size() == 1 && custom_tools.tools[0].name == "shell" &&
                          custom_tools.tools[0].input_schema_json.find("\"input\"") !=
                              std::string::npos &&
                          custom_tools.tools[0].input_schema_json.find("It must match this lark grammar:\\nstart: /.+/") !=
                              std::string::npos,
                      "custom tools are served as a single-string-input function that states the grammar");
    // A grammar format that cannot be read is refused, as on Responses, not dropped.
    for (const Json& format : {Json{{"type", "grammar"}, {"grammar", "start: /.+/"}},
                               Json{{"type", "grammar"}},
                               Json{{"type", "grammar"}, {"grammar", Json{{"syntax", "ebnf"}, {"definition", "a"}}}},
                               Json{{"type", "grammar"}, {"grammar", Json{{"syntax", "regex"}}}},
                               Json{{"type", "xml"}}}) {
        Json bad = body;
        bad["tools"][0]["custom"]["format"] = format;
        failures += check(api_error([&] { (void)parse(bad); }).status == 400,
                          "an unreadable custom tool format is refused: " + format.dump());
    }
    body["tool_choice"] = Json{{"type", "custom"}, {"custom", Json{{"name", "shell"}}}};
    const GenerationRequest custom_choice = parse(body).generation;
    failures += check(custom_choice.tool_choice.mode == ToolChoiceMode::Required &&
                          custom_choice.tool_choice.allowed_names ==
                              std::vector<std::string>{"shell"} &&
                          !custom_choice.tool_choice.parallel,
                      "custom choice selects exactly one invocation of that tool");
    body.erase("tool_choice");

    // Two tools of one name, functions or custom ones: refused for every model, as the Qwen frontend did (IC-D329).
    for (const Json& second : {function_tool("weather"),
                               Json{{"type", "custom"}, {"custom", Json{{"name", "weather"}}}}}) {
        body          = base_request();
        body["tools"] = Json::array({function_tool("weather"), function_tool("search"), second});
        const ApiError twice = api_error([&] { (void)parse(body); });
        failures += check(twice.status == 400 && twice.code == "invalid_tool_constraint" && twice.param == "tools/2",
                          "a repeated tool name was accepted: " + second.dump());
    }

    body                        = base_request();
    body["tools"]               = Json::array({function_tool()});
    body["parallel_tool_calls"] = false;
    failures += check(!parse(body).generation.tool_choice.parallel,
                      "parallel_tool_calls=false reaches generation");
    body.erase("tools");
    failures += check(parse(body).generation.tools.empty(),
                      "parallel_tool_calls=false is neutral without tools");
    body["tool_choice"] = "auto";
    failures +=
        check(parse(body).generation.tools.empty(), "tool_choice auto is neutral without tools");

    Json history = base_request();
    history["messages"] =
        Json::array({Json{{"role", "user"}, {"content", "weather?"}},
                     Json{{"role", "assistant"},
                          {"content", nullptr},
                          {"tool_calls",
                           Json::array({Json{{"id", "call_1"},
                                             {"type", "function"},
                                             {"function", Json{{"name", "weather"},
                                                               {"arguments", "not-json-yet"}}}}})}},
                     Json{{"role", "tool"}, {"tool_call_id", "call_1"}, {"content", "sunny"}}});
    failures += check(parse(history).generation.has_tool_history(),
                      "tool-call history follows wire types without inventing JSON validation");
    // Arguments nested past the body's bound are a 400 at their path (the prompt render would recurse once a level;
    // candidates WF-01); the bound itself is accepted, and the legacy function_call is bounded too.
    const auto nested = [](std::size_t levels) { return std::string(levels, '[') + std::string(levels, ']'); };
    history["messages"][1]["tool_calls"][0]["function"]["arguments"] = nested(257);
    const ApiError deep = api_error([&] { (void)parse(history); });
    failures += check(deep.status == 400 && deep.param == "messages[1].tool_calls[0].function.arguments",
                      "history tool-call arguments nested past the bound were not refused at their path");
    history["messages"][1]["tool_calls"][0]["function"]["arguments"] = nested(256);
    failures += check(parse(history).generation.has_tool_history(), "arguments at the nesting bound were refused");
    Json legacy_deep = base_request();
    legacy_deep["messages"] =
        Json::array({Json{{"role", "user"}, {"content", "go"}},
                     Json{{"role", "assistant"},
                          {"content", nullptr},
                          {"function_call", Json{{"name", "legacy"}, {"arguments", nested(300)}}}}});
    failures += check(api_error([&] { (void)parse(legacy_deep); }).param == "messages[1].function_call.arguments",
                      "legacy function_call arguments nested past the bound were not refused");

    // Results returned out of call order (as parallel runners finish) are put back in call order
    // when their ids name exactly the turn's calls; any other run keeps the order received.
    const auto call = [](const char* id, const char* name) {
        return Json{{"id", id}, {"type", "function"}, {"function", Json{{"name", name}, {"arguments", "{}"}}}};
    };
    const auto result = [](const char* id, const char* text) {
        return Json{{"role", "tool"}, {"tool_call_id", id}, {"content", text}};
    };
    const auto results_order = [&](Json results) {
        Json body        = base_request();
        body["messages"] = Json::array({Json{{"role", "user"}, {"content", "go"}},
                                        Json{{"role", "assistant"},
                                             {"content", nullptr},
                                             {"tool_calls", Json::array({call("c1", "a"), call("c2", "b"),
                                                                         call("c3", "c")})}}});
        for (Json& item : results) { body["messages"].push_back(std::move(item)); }
        std::vector<std::string> ids;
        for (const auto& turn : parse(body).generation.messages) {
            if (turn.role == infernix::ChatRole::Tool) { ids.push_back(turn.tool_call_id); }
        }
        return ids;
    };
    using Ids = std::vector<std::string>;
    failures += check(results_order(Json::array({result("c3", "z"), result("c1", "x"), result("c2", "y")})) ==
                          Ids{"c1", "c2", "c3"},
                      "out-of-order tool results follow the call order");
    failures += check(results_order(Json::array({result("c2", "y"), result("c1", "x")})) == Ids{"c1", "c2"},
                      "a prefix of the calls, returned out of order, follows the call order");
    failures += check(results_order(Json::array({result("c1", "x")})) == Ids{"c1"},
                      "a one-call prefix is accepted");
    // A run that is not a prefix of the calls (a later call answered without the earlier ones, a repeated
    // id, another call's id) is refused: the template renders results without their ids.
    const auto results_refused = [&](Json results) {
        Json body        = base_request();
        body["messages"] = Json::array({Json{{"role", "user"}, {"content", "go"}},
                                        Json{{"role", "assistant"},
                                             {"content", nullptr},
                                             {"tool_calls", Json::array({call("c1", "a"), call("c2", "b"),
                                                                         call("c3", "c")})}}});
        for (Json& item : results) { body["messages"].push_back(std::move(item)); }
        const ApiError error = api_error([&] { (void)parse(body); });
        return error.status == 400 && error.code == "invalid_tool_history" && error.param == "messages";
    };
    failures += check(results_refused(Json::array({result("c2", "y")})),
                      "a result of a later call without the first was accepted");
    failures += check(results_refused(Json::array({result("c1", "x"), result("c3", "z")})),
                      "a run that skips a call was accepted");
    failures += check(results_refused(Json::array({result("c2", "y"), result("c2", "x"), result("c1", "z")})),
                      "a run with a repeated id was accepted");
    failures += check(results_refused(Json::array({result("c1", "x"), result("other", "z")})),
                      "a result naming no call was accepted");
    // IC-D424: an empty or shared call id skips no order check.
    const auto two_calls = [&](const char* first, const char* second, Json results) {
        Json body        = base_request();
        body["messages"] = Json::array({Json{{"role", "user"}, {"content", "go"}},
                                        Json{{"role", "assistant"},
                                             {"content", nullptr},
                                             {"tool_calls", Json::array({call(first, "a"), call(second, "b")})}}});
        for (Json& item : results) { body["messages"].push_back(std::move(item)); }
        return api_error([&] { (void)parse(body); });
    };
    failures += check(two_calls("", "c2", Json::array({result("c2", "y")})).code == "invalid_tool_history",
                      "a second call's result alone was accepted beside an empty first id");
    failures += check(two_calls("", "b", Json::array({result("b", "y")})).code == "invalid_tool_history" &&
                          two_calls("c1", "c1", Json::array({result("c1", "x")})).code == "invalid_tool_history",
                      "one result of two calls was accepted without an id that tells which");
    // Calls that share an id, answered one for one, are matched by position, as sent.
    for (const char* id : {"c1", ""}) {
        Json body        = base_request();
        body["messages"] = Json::array({Json{{"role", "user"}, {"content", "go"}},
                                        Json{{"role", "assistant"},
                                             {"content", nullptr},
                                             {"tool_calls", Json::array({call(id, "a"), call(id, "b")})}},
                                        result(id, "x"), result(id, "y")});
        const auto turns = parse(body).generation.messages;
        failures += check(turns.size() == 4 && turns[2].content.at(0).text == "x" && turns[3].content.at(0).text == "y",
                          "results in the order of calls that share an id were refused or changed");
    }
    failures += check(two_calls("", "c2", Json::array({result("c2", "y"), result("", "x")})).status == 0,
                      "two results in reverse order with one empty id were refused");

    Json mixed_assistant       = base_request();
    mixed_assistant["messages"] = Json::array(
        {Json{{"role", "user"}, {"content", "inspect"}},
         Json{{"role", "assistant"},
              {"content", "I will inspect it"},
              {"tool_calls",
               Json::array({Json{
                   {"id", "call_2"},
                   {"type", "function"},
                   {"function", Json{{"name", "inspect"}, {"arguments", R"({"path":"a"})"}}}}})}}});
    const GenerationRequest mixed_request  = parse(mixed_assistant).generation;
    const infernix::PromptInput mixed_prompt = prompt(mixed_request);
    failures += check(mixed_request.messages[1].cache_boundary_after &&
                          !mixed_request.messages[1].content[0].cache_boundary_after &&
                          !mixed_prompt.context_cache.markers.empty() &&
                          mixed_prompt.context_cache.markers.back().location ==
                              infernix::PromptCacheMarkerLocation::MessageBoundary &&
                          mixed_prompt.context_cache.markers.back().after_message_count == 2,
                      "automatic caching stops after a complete assistant text/tool-call turn");

    const Json ordered = Json::parse(
        R"({"model":"qwen","messages":[{"role":"user","content":"probe"}],"tools":[{"type":"function","function":{"name":"probe","parameters":{"type":"object","properties":{"zeta":{"type":"string"},"alpha":{"type":"integer"}}}}}]})");
    const infernix::PromptInput ordered_prompt = prompt(parse(ordered).generation);
    failures += check(
        ordered_prompt.options.tool_jsons.size() == 1 &&
            ordered_prompt.options.tool_jsons.front() ==
                R"({"type":"function","function":{"name":"probe","parameters":{"type":"object","properties":{"zeta":{"type":"string"},"alpha":{"type":"integer"}}}}})",
        "OpenAI Chat changed tool-schema member order before PromptInput");
    // MN-01: a function written in another member order, with a non-ASCII description and strict, reaches the
    // template exactly as sent (no member moved, none added).
    const Json shuffled = Json::parse(
        R"({"model":"qwen","messages":[{"role":"user","content":"probe"}],"tools":[{"function":{"strict":true,"parameters":{"type":"object","properties":{"ort":{"type":"string"}},"required":["ort"],"additionalProperties":false},"description":"Wetter für einen Ort 🌦","name":"wetter"},"type":"function"}]})");
    failures += check(prompt(parse(shuffled).generation).options.tool_jsons ==
                          std::vector<std::string>{shuffled["tools"][0].dump()},
                      "OpenAI Chat moved or added a tool member before PromptInput");
    return failures;
}

int test_messages_and_media() {
    int failures                   = 0;
    Json body                      = base_request();
    body["messages"][0]["content"] = Json::array(
        {Json{{"type", "text"}, {"text", "alpha"}}, Json{{"type", "text"}, {"text", "beta"}}});
    const infernix::PromptInput translated = prompt(parse(body).generation);
    failures += check(translated.messages[0].parts.size() == 2 &&
                          translated.messages[0].parts[0].text == "alpha" &&
                          translated.messages[0].parts[1].text == "beta",
                      "adjacent text parts preserve exact text without inserted newline");

    body                           = base_request();
    body["messages"][0]["content"] = Json::array(
        {Json{{"type", "image_url"},
              {"image_url", Json{{"url", "https://example.test/a.png"}, {"detail", "auto"}}}},
         Json{{"type", "video_url"}, {"video_url", "https://example.test/a.mp4"}}});
    const GenerationRequest media = parse(body).generation;
    failures += check(media.media_item_count() == 2 &&
                          media.messages[0].content[0].kind == ContentKind::Image &&
                          media.messages[0].content[1].kind == ContentKind::Video,
                      "image and video compatibility inputs normalize to Engine media");

    failures += check(media.messages[0].content[0].image_max_long_side == 0,
                      "image detail 'auto' takes the native geometry");
    // DR-982: an upper-case scheme is the same scheme; the payload and path keep their case.
    {
        Json cased                     = base_request();
        cased["messages"][0]["content"] = Json::array(
            {Json{{"type", "image_url"}, {"image_url", Json{{"url", "DATA:image/png;base64,AAAA"}}}},
             Json{{"type", "image_url"}, {"image_url", Json{{"url", "HTTPS://example.test/A.png"}}}}});
        const GenerationRequest parsed = parse(cased).generation;
        const auto& first  = parsed.messages[0].content[0].source;
        const auto& second = parsed.messages[0].content[1].source;
        failures += check(first.kind == infernix::product::media_acquire::SourceKind::Data &&
                              second.kind == infernix::product::media_acquire::SourceKind::Url &&
                              second.value == "HTTPS://example.test/A.png",
                          "a mixed-case URL scheme was refused or its path folded");
    }
    // Frigate's camera descriptions send 'low': the picture's longest side is capped at 512 px.
    // 'high' takes the native geometry; a profile Infernix does not know is refused.
    for (const auto& [detail, long_side] :
         std::vector<std::pair<const char*, std::uint32_t>>{{"low", 512U}, {"high", 0U}, {"auto", 0U}}) {
        body["messages"][0]["content"][0]["image_url"]["detail"] = detail;
        const GenerationRequest parsed = parse(body).generation;
        failures += check(parsed.media_item_count() == 2 &&
                              parsed.messages[0].content[0].image_max_long_side == long_side,
                          std::string("image detail '") + detail + "' is accepted with long side " +
                              std::to_string(long_side));
    }
    for (const char* detail : {"original", "medium"}) {
        body["messages"][0]["content"][0]["image_url"]["detail"] = detail;
        failures += check(api_error([&] { (void)parse(body); }).code == "image_detail_not_supported",
                          std::string("image detail '") + detail + "' refused");
    }
    // A client that sends an unset optional as null means no detail, as Responses reads input_image.detail.
    body["messages"][0]["content"][0]["image_url"]["detail"] = nullptr;
    failures += check(parse(body).generation.messages[0].content[0].image_max_long_side == 0,
                      "a null image detail takes the native geometry, as an absent one");
    body["messages"][0]["content"][0]["image_url"]["detail"] = 5;
    failures += check(api_error([&] { (void)parse(body); }).status == 400,
                      "a non-string image detail is still a bad request");

    auto content_rejected = [&](const char* role, const char* type) {
        Json invalid                   = base_request();
        invalid["messages"][0]["role"] = role;
        invalid["messages"][0]["content"] =
            Json::array({Json{{"type", type}, {type, "https://example.test/x"}}});
        return api_error([&] { (void)parse(invalid); }).code == "modality_not_supported";
    };
    failures +=
        check(content_rejected("assistant", "image_url"), "assistant media history rejected");
    failures += check(content_rejected("system", "image_url"),
                      "system media rejected at protocol boundary");

    body["messages"] = Json::array(
        {Json{{"role", "user"}, {"content", "capture it"}},
         Json{{"role", "assistant"},
              {"content", nullptr},
              {"tool_calls",
               Json::array({Json{{"id", "call_capture"},
                                 {"type", "function"},
                                 {"function", Json{{"name", "capture"}, {"arguments", "{}"}}}}})}},
         Json{{"role", "tool"},
              {"tool_call_id", "call_capture"},
              {"content",
               Json::array({Json{{"type", "text"}, {"text", "captured"}},
                            Json{{"type", "image_url"},
                                 {"image_url", Json{{"url", "https://example.test/capture.png"},
                                                    {"detail", "auto"}}}}})}}});
    const GenerationRequest tool_image = parse(body).generation;
    failures += check(tool_image.messages.back().role == infernix::ChatRole::Tool &&
                          tool_image.messages.back().tool_call_id == "call_capture" &&
                          tool_image.messages.back().content.size() == 2 &&
                          tool_image.messages.back().content[0].kind == ContentKind::Text &&
                          tool_image.messages.back().content[1].kind == ContentKind::Image,
                      "tool result text and image parts normalize to one tool turn");

    body["messages"].back()["content"] = Json::array(
        {Json{{"type", "video_url"}, {"video_url", "https://example.test/capture.mp4"}}});
    failures += check(api_error([&] { (void)parse(body); }).code == "modality_not_supported",
                      "tool result video remains outside the Chat compatibility extension");

    body = base_request();
    body["messages"][0]["content"] =
        Json::array({Json{{"type", "input_audio"}, {"input_audio", Json::object()}}});
    failures += check(api_error([&] { (void)parse(body); }).code == "modality_not_supported",
                      "input audio rejected");
    // A file part is a PDF document (serve/documents.h); a Files API id is refused.
    body["messages"][0]["content"] =
        Json::array({Json{{"type", "file"}, {"file", Json::object()}}});
    failures += check(api_error([&] { (void)parse(body); }).param == "messages", "an empty file input was accepted");
    body["messages"][0]["content"] =
        Json::array({Json{{"type", "file"}, {"file", Json{{"file_id", "file-1"}}}}});
    failures += check(api_error([&] { (void)parse(body); }).code == "file_inputs_not_supported",
                      "a Files API file input was accepted");
    body["messages"][0]["content"] = Json::array(
        {Json{{"type", "file"}, {"file", Json{{"file_data", "data:application/pdf;base64,JVBERi0="},
                                              {"filename", "report.pdf"}}}}});
    {
        const auto parsed = parse(body);
        const ContentPart& file = parsed.generation.messages[0].content[0];
        failures += check(file.kind == ContentKind::Document && file.document->format == DocumentSource::Format::Pdf &&
                              file.document->filename == "report.pdf" &&
                              file.document->pdf.value == "data:application/pdf;base64,JVBERi0=",
                          "a file part was not read as a PDF document");
    }
    body["messages"][0]["content"] =
        Json::array({Json{{"type", "file"}, {"file", Json{{"file_data", "data:text/plain;base64,SGk="}}}}});
    failures += check(api_error([&] { (void)parse(body); }).code == "file_inputs_not_supported",
                      "a file input that is not a PDF was accepted");
    // RX-833: the media type and the base64 marker are case-insensitive; the payload bytes are kept as sent.
    body["messages"][0]["content"] = Json::array(
        {Json{{"type", "file"}, {"file", Json{{"file_data", "DATA:Application/PDF;BASE64,JVBERi0="}}}}});
    {
        const auto parsed = parse(body);
        failures += check(parsed.generation.messages[0].content[0].document->pdf.value == "DATA:Application/PDF;BASE64,JVBERi0=",
                          "an upper-case PDF data URI header was refused or altered");
    }

    // GitHub #33: an agent framework's first tool round names the system, assistant and tool
    // messages. Every string name is accepted and ignored: the request parses to the same history
    // as without names.
    const Json unnamed_agent_round = Json::array(
        {Json{{"role", "system"}, {"content", "You are planning a code wiki."}},
         Json{{"role", "user"}, {"content", "Plan this repository wiki now."}},
         Json{{"role", "assistant"},
              {"content", nullptr},
              {"tool_calls",
               Json::array({Json{{"id", "call_ls"},
                                 {"type", "function"},
                                 {"function", Json{{"name", "ls"}, {"arguments", "{}"}}}}})}},
         Json{{"role", "tool"}, {"tool_call_id", "call_ls"}, {"content", "/.git/ (directory)"}}});
    Json named_agent_round       = unnamed_agent_round;
    named_agent_round[0]["name"] = "openwiki";
    named_agent_round[1]["name"] = "maintainer";
    named_agent_round[2]["name"] = "planning agent";
    named_agent_round[3]["name"] = "ls";
    body                         = base_request();
    body["messages"]             = unnamed_agent_round;
    const GenerationRequest unnamed = parse(body).generation;
    body["messages"]                = named_agent_round;
    const GenerationRequest named   = parse(body).generation;
    bool same_history = named.messages.size() == unnamed.messages.size();
    for (std::size_t i = 0; same_history && i < named.messages.size(); ++i) {
        const ChatTurn& a = named.messages[i];
        const ChatTurn& b = unnamed.messages[i];
        same_history      = a.role == b.role && a.content.size() == b.content.size() &&
                       a.tool_calls.size() == b.tool_calls.size() && a.tool_call_id == b.tool_call_id &&
                       a.tool_result_name == b.tool_result_name;
        for (std::size_t p = 0; same_history && p < a.content.size(); ++p) {
            same_history = a.content[p].kind == b.content[p].kind && a.content[p].text == b.content[p].text;
        }
    }
    failures += check(same_history, "message names on every role are accepted and ignored");

    body                        = base_request();
    body["messages"][0]["name"] = 7;
    const ApiError numeric_name = api_error([&] { (void)parse(body); });
    failures += check(numeric_name.status == 400 && numeric_name.param == "messages",
                      "a non-string message name is malformed");

    body = base_request();
    body["messages"].push_back(Json{
        {"role", "assistant"},
        {"content", nullptr},
        {"tool_calls",
         Json::array({Json{{"id", "call_1"},
                           {"type", "function"},
                           {"function", Json{{"name", "get_status"}, {"arguments", "{}"}}}}})}});
    body["messages"].push_back(Json{
        {"role", "tool"}, {"name", "get_status"}, {"tool_call_id", "call_1"}, {"content", "ok"}});
    const GenerationRequest named_tool_history = parse(body).generation;
    const ChatTurn& named_tool                 = named_tool_history.messages.back();
    failures += check(named_tool.role == infernix::ChatRole::Tool &&
                          named_tool.tool_call_id == "call_1" && !named_tool.tool_result_name &&
                          named_tool.content.size() == 1 && named_tool.content[0].text == "ok",
                      "tool message name is an ignored compatibility extension");

    body["messages"].back()["name"] = Json::array();
    failures +=
        check(api_error([&] { (void)parse(body); }).message == "message name must be a string",
              "tool message name remains type checked");

    body                           = base_request();
    body["messages"][0]["name"]    = "";
    body["messages"][0]["content"] = Json::array();
    failures += check(parse(body).generation.messages[0].content.empty(),
                      "empty names and empty content arrays remain neutral");

    body = base_request();
    body["messages"].push_back(
        Json{{"role", "assistant"},
             {"content", Json::array({Json{{"type", "refusal"}, {"refusal", "part"}}})},
             {"refusal", "top-level"}});
    const GenerationRequest refusal_history = parse(body).generation;
    const ChatTurn& refusal                 = refusal_history.messages.back();
    failures += check(refusal.content.size() == 2 && refusal.content[0].text == "part" &&
                          refusal.content[1].text == "top-level",
                      "assistant refusal history is preserved as assistant text");

    body = base_request();
    body["messages"].push_back(Json{{"role", "assistant"}});
    failures += check(parse(body).generation.messages.back().content.empty(),
                      "an empty assistant history turn is representable");

    body["messages"] = Json::array(
        {Json{{"role", "user"}, {"content", "run it"}},
         Json{{"role", "assistant"},
              {"content", nullptr},
              {"function_call", Json{{"name", "legacy"}, {"arguments", R"({"value":1})"}}}},
         Json{{"role", "function"}, {"name", "legacy"}, {"content", "done"}}});
    const GenerationRequest legacy = parse(body).generation;
    failures += check(legacy.messages[1].tool_calls.size() == 1 &&
                          legacy.messages[1].tool_calls[0].name == "legacy" &&
                          legacy.messages[2].role == infernix::ChatRole::Tool,
                      "legacy function-call history lowers to Engine tool history");
    // DR-070 (reviewed): the result keeps its function name; a trimmed or edited history that no longer matches the
    // call is still accepted, as it was.
    body["messages"][2]["name"] = "other";
    failures += check(api_error([&] { (void)parse(body); }).status == 0 &&
                          parse(body).generation.messages[2].tool_result_name == std::optional<std::string>("other"),
                      "a legacy function result with another name was refused or lost its name");

    body["messages"] = Json::array(
        {Json{{"role", "assistant"},
              {"content", nullptr},
              {"tool_calls",
               Json::array({Json{{"id", ""},
                                 {"type", "function"},
                                 {"function", Json{{"name", "weather"}, {"arguments", "{}"}}}}})}},
         Json{{"role", "tool"}, {"tool_call_id", ""}, {"content", "done"}}});
    failures += check(parse(body).generation.has_tool_history(),
                      "string tool-call identifiers may be empty without changing history");
    return failures;
}

int test_reasoning_and_extensions() {
    int failures = 0;
    Json body    = base_request();
    body["reasoning_effort"] = "default";
    failures += check(!parse(body).generation.reasoning_effort.has_value(),
                      "reasoning_effort default alias resolves to the server-configured level");
    body["reasoning_effort"] = "auto";
    failures += check(!parse(body).generation.reasoning_effort.has_value(),
                      "reasoning_effort auto alias resolves to the server-configured level");
    body["reasoning_effort"] = "xhigh";
    failures += check(parse(body).generation.reasoning_effort == RequestedReasoningEffort::XHigh,
                      "explicit reasoning_effort still reaches the Engine");
    // IC-116: a number is the template's own scale (Inkling 2's), top level or among the template's parameters; 0 is `none`.
    for (const bool nested : {false, true}) {
        body = base_request();
        (nested ? body["chat_template_kwargs"]["reasoning_effort"] : body["reasoning_effort"]) = 0.35;
        const infernix::PromptInput scaled = prompt(parse(body).generation);
        failures += check(!scaled.options.reasoning_effort && scaled.options.enable_thinking == true &&
                              Json::parse(scaled.options.chat_template_kwargs_json).value("reasoning_effort", 0.0) == 0.35,
                          "a numeric reasoning_effort reaches the template as it is");
        (nested ? body["chat_template_kwargs"]["reasoning_effort"] : body["reasoning_effort"]) = 0;
        failures += check(prompt(parse(body).generation).options.reasoning_effort == infernix::ReasoningEffort::None, "an effort of 0 is none");
        (nested ? body["chat_template_kwargs"]["reasoning_effort"] : body["reasoning_effort"]) = 1.5;
        failures += check(api_error([&] { (void)prompt(parse(body).generation); }).code == "invalid_template_option", "an effort above 1 is refused");
    }
    body                                             = base_request();
    body["reasoning_effort"]                         = 0.35;
    body["chat_template_kwargs"]["reasoning_effort"] = 0.5;
    failures += check(api_error([&] { (void)parse(body); }).code == "conflicting_template_option", "two different numeric efforts conflict");
    body                    = base_request();
    body["reasoning_effort"] = 0.35;
    body["enable_thinking"]  = false;
    failures += check(api_error([&] { (void)prompt(parse(body).generation); }).code == "conflicting_template_option", "a numeric effort with thinking off conflicts");
    body                    = base_request();
    body["reasoning_effort"] = Json::array();
    failures += check(api_error([&] { (void)parse(body); }).param == "reasoning_effort", "an effort is a string or a number");
    body = base_request();
    body["messages"].push_back(Json{{"role", "assistant"},
                                    {"content", "answer"},
                                    {"reasoning_content", "thought"},
                                    {"reasoning", "thought"}});
    failures += check(parse(body).generation.messages.back().reasoning_content == "thought",
                      "assistant reasoning aliases normalize");
    body["messages"].back()["reasoning"] = "different";
    failures += check(api_error([&] { (void)parse(body); }).code == "conflicting_template_option",
                      "conflicting assistant reasoning aliases rejected");
    body["messages"].back()["reasoning_content"] = "";
    failures += check(parse(body).generation.messages.back().reasoning_content == "different",
                      "an empty reasoning alias does not conflict with a meaningful alias");
    body = base_request();
    body["messages"].push_back(Json{
        {"role", "assistant"}, {"content", nullptr}, {"reasoning_content", "unfinished thought"}});
    failures +=
        check(parse(body).generation.messages.back().reasoning_content == "unfinished thought",
              "reasoning-only assistant history is preserved");

    body                         = base_request();
    body["enable_thinking"]      = true;
    body["preserve_thinking"]    = false;
    body["chat_template_kwargs"] = Json{{"enable_thinking", true}, {"preserve_thinking", false}};
    const GenerationRequest normalized = parse(body).generation;
    failures += check(normalized.enable_thinking == true && normalized.preserve_thinking == false,
                      "Qwen/vLLM template aliases normalize");
    body["chat_template_kwargs"]["enable_thinking"] = false;
    failures += check(api_error([&] { (void)parse(body); }).code == "conflicting_template_option",
                      "conflicting thinking aliases rejected");

    // A per-request thinking budget under any of the names clients send: N caps thinking, 0 turns it
    // off, -1 leaves the server default; two different values, or 0 with enable_thinking, conflict.
    for (const char* name : {"thinking_budget_tokens", "thinking_token_budget", "thinking_budget",
                             "reasoning_budget_tokens"}) {
        body       = base_request();
        body[name] = 2048;
        const GenerationRequest budgeted = parse(body).generation;
        failures += check(budgeted.thinking_budget == 2048u && !budgeted.enable_thinking.has_value(),
                          std::string(name) + " did not set the request's thinking budget");
    }
    body                           = base_request();
    body["thinking_budget_tokens"] = 0;
    failures += check(parse(body).generation.enable_thinking == false && !parse(body).generation.thinking_budget,
                      "a thinking budget of 0 did not disable thinking");
    body["thinking_budget_tokens"] = -1;
    failures += check(!parse(body).generation.thinking_budget && !parse(body).generation.enable_thinking,
                      "a thinking budget of -1 did not leave the server default");
    body["thinking_budget_tokens"] = -2;
    failures += check(api_error([&] { (void)parse(body); }).param == "thinking_budget_tokens",
                      "a negative thinking budget below -1 was accepted");
    body                           = base_request();
    body["thinking_budget_tokens"] = 512;
    body["thinking_budget"]        = 1024;
    failures += check(api_error([&] { (void)parse(body); }).code == "conflicting_template_option",
                      "two different thinking budgets were accepted");
    body["thinking_budget"] = 512;
    failures += check(parse(body).generation.thinking_budget == 512u, "agreeing thinking budget aliases rejected");
    body                    = base_request();
    body["enable_thinking"] = true;
    body["thinking_budget"] = 0;
    failures += check(api_error([&] { (void)parse(body); }).code == "conflicting_template_option",
                      "a thinking budget of 0 overrode enable_thinking true");

    body                         = base_request();
    body["chat_template_kwargs"] = Json{{"future", 1}};
    failures +=
        check(Json::parse(parse(body).generation.chat_template_kwargs_json).at("future") == 1,
              "custom template keyword did not survive protocol parsing");
    body["chat_template_kwargs"] = Json{{"future", nullptr}};
    failures += check(parse(body).generation.messages.size() == 1,
                      "null unknown template option is neutral");

    body                        = base_request();
    body["repetition_penalty"]  = 1.0;
    body["mm_processor_kwargs"] = Json{{"max_pixels", nullptr}};
    failures +=
        check(parse(body).generation.messages.size() == 1, "neutral ecosystem defaults accepted");
    body["repetition_penalty"] = 1.1;
    failures +=
        check(api_error([&] { (void)parse(body); }).code == "repetition_penalty_not_supported",
              "non-neutral repetition penalty rejected");
    body                        = base_request();
    body["mm_processor_kwargs"] = Json{{"max_pixels", 100}};
    failures +=
        check(api_error([&] { (void)parse(body); }).code == "mm_processor_kwargs_not_supported",
              "non-empty media processor kwargs rejected");

    // loop_passes (a loop adapter's per-request depth, docs/looped-qwen.md): 1 to 8 reaches the Engine, which refuses
    // one above its --loop-passes; absent or null leaves the server's depth; anything else is refused on the field.
    body = base_request();
    failures += check(!parse(body).generation.loop_passes.has_value(), "no loop_passes leaves the server's depth");
    body["loop_passes"] = 2;
    failures += check(parse(body).generation.loop_passes == 2u, "loop_passes 2 did not reach the Engine");
    body["loop_passes"] = 8;
    failures += check(parse(body).generation.loop_passes == 8u, "loop_passes 8 did not reach the Engine");
    body["loop_passes"] = nullptr;
    failures += check(!parse(body).generation.loop_passes.has_value(), "a null loop_passes is not neutral");
    for (const Json& bad : {Json(0), Json(9), Json(-1), Json(2.5), Json("3"), Json(true)}) {
        body                = base_request();
        body["loop_passes"] = bad;
        const ApiError error = api_error([&] { (void)parse(body); });
        failures += check(error.param == "loop_passes" && error.type == "invalid_request_error",
                          "loop_passes " + bad.dump() + " was accepted");
    }

    // vLLM's sampler-shaping fields: neutral values accepted, behavior-requesting ones refused (HB-01).
    body                      = base_request();
    body["min_tokens"]        = 0;
    body["bad_words"]         = Json::array();
    body["allowed_token_ids"] = nullptr;
    failures += check(parse(body).generation.messages.size() == 1, "neutral vLLM sampler fields accepted");
    body["min_tokens"] = Json::parse("0");
    failures += check(parse(body).generation.messages.size() == 1, "parsed min_tokens 0 accepted");
    body["min_tokens"] = 200;
    failures += check(api_error([&] { (void)parse(body); }).code == "min_tokens_not_supported",
                      "min_tokens above 0 refused");
    for (const Json& bad : {Json(-1), Json(2.5), Json("10")}) {
        body["min_tokens"] = bad;
        const ApiError error = api_error([&] { (void)parse(body); });
        failures += check(error.param == "min_tokens" && error.code.empty(), "malformed min_tokens rejected");
    }
    body = base_request();
    body["bad_words"] = Json::array({"forbidden"});
    failures += check(api_error([&] { (void)parse(body); }).code == "bad_words_not_supported",
                      "non-empty bad_words refused");
    body = base_request();
    body["allowed_token_ids"] = Json::array({1, 2});
    failures += check(api_error([&] { (void)parse(body); }).code == "allowed_token_ids_not_supported",
                      "non-empty allowed_token_ids refused");
    body["allowed_token_ids"] = "1";
    failures += check(api_error([&] { (void)parse(body); }).param == "allowed_token_ids",
                      "non-array allowed_token_ids rejected");
    return failures;
}

int test_stops_and_ranges() {
    int failures                            = 0;
    Json body                               = base_request();
    body["stop"]                            = Json::array({"A", "B"});
    const infernix::RequestOptions translated = options(parse(body).generation);
    failures += check(translated.stop.strings.size() == 2 &&
                          translated.stop.strings[0].channel == infernix::OutputChannel::Content &&
                          translated.stop.strings[1].channel == infernix::OutputChannel::Content,
                      "each stop string applies to the answer only");

    body["stop"] = Json::array({"1", "2", "3", "4", "5"});
    failures += check(api_error([&] { (void)parse(body); }).param == "stop",
                      "more than four stop strings rejected");
    body["stop"] = "";
    failures +=
        check(api_error([&] { (void)parse(body); }).param == "stop", "empty stop string rejected");

    // vLLM's stop controls reach the Engine's stop policy (HB-01).
    body                               = base_request();
    body["stop"]                       = "END";
    body["include_stop_str_in_output"] = true;
    body["stop_token_ids"]             = Json::array({151645, 0});
    const infernix::RequestOptions kept = options(parse(body).generation);
    failures += check(kept.stop.strings.size() == 1 && kept.stop.strings[0].include_in_output &&
                          kept.stop.token_ids == std::vector<infernix::TokenId>{151645, 0} &&
                          kept.stop.include_model_defaults,
                      "include_stop_str_in_output keeps the stop string; stop_token_ids add to the defaults");
    body.erase("include_stop_str_in_output");
    body.erase("stop_token_ids");
    failures += check(!options(parse(body).generation).stop.strings[0].include_in_output &&
                          options(parse(body).generation).stop.token_ids.empty(),
                      "a stop string is left out of the answer by default");
    body["stop_token_ids"] = nullptr;
    failures += check(options(parse(body).generation).stop.token_ids.empty(), "null stop_token_ids is none");
    for (const Json& bad : {Json(5), Json::array({-1}), Json::array({1.5}), Json::array({"7"}),
                            Json::array({std::uint64_t{1} << 40}), Json(std::vector<int>(257, 7))}) {
        body["stop_token_ids"] = bad;
        failures += check(api_error([&] { (void)parse(body); }).param == "stop_token_ids",
                          "malformed stop_token_ids rejected");
    }
    body["stop_token_ids"] = std::vector<int>(256, 7);
    failures += check(options(parse(body).generation).stop.token_ids.size() == 256, "IC-D337: 256 stop_token_ids are taken");
    body                              = base_request();
    body["stop_token_ids"]            = Json::array({7});
    body["structured_outputs"]        = Json{{"choice", {"yes", "no"}}};
    failures += check(api_error([&] { (void)parse(body); }).param == "stop_token_ids",
                      "stop_token_ids refused beside an output constraint");
    body.erase("structured_outputs");
    body["include_stop_str_in_output"] = "yes";
    failures += check(api_error([&] { (void)parse(body); }).param == "include_stop_str_in_output",
                      "include_stop_str_in_output must be a boolean");

    body                                  = base_request();
    body["top_k"]                         = -2;
    const GenerationRequest invalid_top_k = parse(body).generation;
    failures += check(api_error([&] { (void)options(invalid_top_k); }).param == "top_k",
                      "Engine translator owns sampler value range");
    for (const auto& [sent, sampled] : {std::pair{-1, 0}, std::pair{0, 0}, std::pair{20, 20},
                                         std::pair{21, 20}, std::pair{1000000, 20}}) {
        body["top_k"] = sent;
        failures += check(options(parse(body).generation).execution.sampling.top_k == sampled,
                          "top_k -1 is no limit and values above 20 are 20");
    }
    body["top_k"]                         = 5;
    body["min_p"]                         = 1.1;
    const GenerationRequest invalid_min_p = parse(body).generation;
    failures += check(api_error([&] { (void)options(invalid_min_p); }).param == "min_p",
                      "min_p range enforced by common Engine translator");
    return failures;
}

GenerationOutcome sample_outcome() {
    GenerationOutcome outcome;
    outcome.text                                = "answer";
    outcome.reasoning                           = "thought";
    outcome.prompt_tokens                       = 20;
    outcome.completion_tokens                   = 7;
    outcome.reasoning_tokens                    = 3;
    outcome.finish_reason                       = infernix::FinishReason::StopToken;
    outcome.reused_prompt_tokens                = 12;
    outcome.timings.prompt_wall_seconds         = 0.04;
    outcome.timings.generation_wall_seconds     = 0.03;
    outcome.speculative.drafted_tokens          = 9;
    outcome.speculative.accepted_tokens         = 6;
    outcome.expert_cache = infernix::ExpertCacheStats{.routed = 480, .hits = 432};
    return outcome;
}

OpenAIChatResponseIdentity identity() {
    return OpenAIChatResponseIdentity{.id = "chatcmpl-test", .model = "qwen", .created = 42};
}

int test_aggregate_response() {
    int failures              = 0;
    GenerationOutcome outcome = sample_outcome();
    Json response             = Json::parse(make_chat_completion_response(identity(), outcome));
    failures += check(response["choices"][0]["message"]["content"] == "answer" &&
                          response["choices"][0]["message"]["reasoning_content"] == "thought" &&
                          response["choices"][0]["message"]["reasoning"] == "thought" &&
                          response["choices"][0]["message"]["refusal"].is_null(),
                      "aggregate response separates reasoning and content");
    failures += check(response["choices"][0]["logprobs"].is_null(),
                      "aggregate choice carries nullable logprobs");
    failures += check(response["usage"]["prompt_tokens_details"]["cached_tokens"] == 12 &&
                          response["usage"]["completion_tokens_details"]["reasoning_tokens"] == 3,
                      "aggregate usage exposes cache hits and reasoning tokens");
    failures += check(
        response["timings"]["cache_n"] == 12 && response["timings"]["prompt_n"] == 8 &&
            response["timings"]["prompt_ms"] == 40.0 &&
            response["timings"]["prompt_per_second"] == 200.0 &&
            response["timings"]["predicted_n"] == 7 &&
            response["timings"]["predicted_ms"] == 30.0 &&
            response["timings"]["predicted_per_second"] == 200.0 &&
            response["timings"]["draft_n"] == 9 && response["timings"]["draft_n_accepted"] == 6,
        "aggregate timings use exact cache and N-1 generation intervals");
    failures += check(response["timings"]["expert_routed_n"] == 480 &&
                          response["timings"]["expert_hit_n"] == 432,
                      "aggregate timings carry the request's expert-cache lookups and hits");
    {
        GenerationOutcome dense = sample_outcome();
        dense.expert_cache.reset();
        const Json plain = Json::parse(make_chat_completion_response(identity(), dense));
        failures += check(!plain["timings"].contains("expert_routed_n") &&
                              !plain["timings"].contains("expert_hit_n"),
                          "timings omit the expert fields without an expert cache");
    }

    outcome.text.clear();
    outcome.tool_calls.push_back(infernix::GeneratedToolCall{
        .name = "Edit",
        .arguments_json =
            R"({"file_path":"/tmp/probe.cpp","old_string":"old","new_string":"new"})"});
    response         = Json::parse(make_chat_completion_response(identity(), outcome));
    const Json& call = response["choices"][0]["message"]["tool_calls"][0];
    failures += check(response["choices"][0]["finish_reason"] == "tool_calls" &&
                          response["choices"][0]["message"]["content"].is_null(),
                      "aggregate tool call has OpenAI terminal shape");
    failures += check(
        call["id"].get<std::string>().starts_with("call_") && call["function"]["name"] == "Edit" &&
            !Json::parse(call["function"]["arguments"].get<std::string>()).contains("replace_all"),
        "OpenAI adapter owns wire tool-call identifiers");
    outcome.finish_reason = infernix::FinishReason::OutputLimit;
    outcome.constraint    = infernix::ConstraintObservation{
           .branch = infernix::ConstraintOutputBranch::Tools, .complete = true, .terminated = false};
    response = Json::parse(make_chat_completion_response(identity(), outcome));
    failures += check(response["choices"][0]["finish_reason"] == "length" &&
                          response["choices"][0]["message"]["tool_calls"].size() == 1 &&
                          response["constraint"]["complete"] == true &&
                          response["constraint"]["terminated"] == false,
                      "length limit lost a completed call or hid the interruption");
    return failures;
}

// A model that thinks in several blocks (Inkling 2): reasoning after content is a reasoning delta like any other (a
// client joins each field's deltas, as the Engine joins the channels), and the finish emits only what the deltas did
// not show of either field.
int test_stream_late_reasoning() {
    int failures = 0;
    OpenAIChatStream stream(identity(), true);
    (void)stream.start();
    std::string reasoning, content;
    const auto take = [&](const std::string& event) {
        const Json delta = parse_sse(event)["choices"][0]["delta"];
        if (delta.contains("reasoning_content")) { reasoning += delta["reasoning_content"].get<std::string>(); }
        if (delta.contains("content")) { content += delta["content"].get<std::string>(); }
    };
    try {
        take(stream.reasoning_delta("first"));
        take(stream.content_delta("A"));
        take(stream.reasoning_delta("second"));
        take(stream.content_delta("B"));
        GenerationOutcome outcome = sample_outcome();
        outcome.reasoning         = "firstsecond third";
        outcome.text              = "AB";
        for (const std::string& event : stream.finish(outcome)) {
            if (event.find("[DONE]") == std::string::npos) { take(event); }
        }
    } catch (const std::exception& error) {
        return check(false, std::string("late reasoning: the stream threw: ") + error.what());
    }
    failures += check(reasoning == "firstsecond third" && content == "AB",
                      "late reasoning: the deltas join to the whole response's fields");
    return failures;
}

int test_stream_response() {
    int failures = 0;
    OpenAIChatStream stream(identity(), true);
    Json role = parse_sse(stream.start());
    failures += check(role["choices"][0]["delta"]["role"] == "assistant" &&
                          role["choices"][0]["logprobs"].is_null() && role["usage"].is_null(),
                      "stream starts with role, nullable logprobs, and null usage");
    // A quiet stream's heartbeat (UE-05): a chunk of the same completion whose delta is empty.
    Json heartbeat = parse_sse(stream.keep_alive());
    failures += check(heartbeat["object"] == "chat.completion.chunk" && heartbeat["id"] == role["id"] &&
                          heartbeat["choices"][0]["delta"] == Json::object() &&
                          heartbeat["choices"][0]["finish_reason"].is_null() && heartbeat["usage"].is_null(),
                      "the stream heartbeat is not an empty-delta chunk of the completion");
    Json reasoning = parse_sse(stream.reasoning_delta("thought"));
    Json content   = parse_sse(stream.content_delta("ans"));
    failures += check(reasoning["choices"][0]["delta"]["reasoning_content"] == "thought" &&
                          reasoning["choices"][0]["delta"]["reasoning"] == "thought" &&
                          !content["choices"][0]["delta"].contains("reasoning") &&
                          content["choices"][0]["delta"]["content"] == "ans",
                      "stream separates reasoning and content deltas");

    GenerationOutcome outcome = sample_outcome();
    outcome.constraint        = infernix::ConstraintObservation{
               .branch = infernix::ConstraintOutputBranch::Content, .complete = true, .terminated = true};
    const std::vector<std::string> events = stream.finish(outcome);
    failures +=
        check(events.size() == 4, "finish emits buffered suffix, terminal, usage, and done");
    failures += check(parse_sse(events[0])["choices"][0]["delta"]["content"] == "wer",
                      "terminal content suffix is emitted exactly once");
    failures += check(parse_sse(events[1])["choices"][0]["finish_reason"] == "stop",
                      "stream terminal finish reason emitted");
    const Json usage = parse_sse(events[2]);
    failures += check(usage["choices"].empty() &&
                          usage["usage"]["prompt_tokens_details"]["cached_tokens"] == 12 &&
                          usage["usage"]["completion_tokens_details"]["reasoning_tokens"] == 3 &&
                          usage["timings"]["predicted_n"] == 7,
                      "dedicated stream usage carries token accounting and terminal timings");
    failures += check(events.back() == "data: [DONE]\n\n", "stream ends with DONE sentinel");
    failures += check(stream.keep_alive().empty(), "a heartbeat followed the stream's finish");
    failures += check(usage["constraint"]["branch"] == "content" &&
                          usage["constraint"]["terminated"] == true &&
                          !parse_sse(events[0]).contains("constraint") &&
                          !parse_sse(events[1]).contains("constraint"),
                      "Chat constraint state must appear once, with terminal usage");

    OpenAIChatStream choiced_stream(identity(), true, false, false, true);
    (void)choiced_stream.start();
    (void)choiced_stream.reasoning_delta("thought");
    (void)choiced_stream.content_delta("ans");
    const std::vector<std::string> choiced_events = choiced_stream.finish(outcome);
    const Json choiced_usage                      = parse_sse(choiced_events[2]);
    failures += check(choiced_usage["choices"].size() == 1 &&
                          choiced_usage["choices"][0]["delta"].empty() &&
                          choiced_usage["choices"][0]["finish_reason"].is_null() &&
                          choiced_usage["usage"]["completion_tokens"] ==
                              usage["usage"]["completion_tokens"],
                      "usage-chunk-choice keeps usage accounting with a zero-delta choice");

    OpenAIChatStream mismatch(identity(), false);
    (void)mismatch.start();
    (void)mismatch.content_delta("different");
    failures += check(throws_logic([&] { (void)mismatch.finish(outcome); }),
                      "stream encoder rejects terminal/content divergence");

    OpenAIChatStream tool_stream(identity(), false);
    (void)tool_stream.start();
    GenerationOutcome tool_outcome;
    tool_outcome.tool_calls.push_back(infernix::GeneratedToolCall{
        .name = "Edit", .arguments_json = R"({"file_path":"/tmp/probe.cpp"})"});
    tool_outcome.finish_reason                 = infernix::FinishReason::StopToken;
    const std::vector<std::string> tool_events = tool_stream.finish(tool_outcome);
    const Json tool_delta                      = parse_sse(tool_events[0]);
    failures += check(
        tool_delta["choices"][0]["delta"]["tool_calls"][0]["id"].get<std::string>().starts_with(
            "call_") &&
            tool_delta["choices"][0]["delta"]["tool_calls"][0]["function"]["name"] == "Edit" &&
            parse_sse(tool_events[1])["choices"][0]["finish_reason"] == "tool_calls",
        "stream encoder owns stable OpenAI tool-call shape");
    OpenAIChatStream interrupted(identity(), false);
    (void)interrupted.start();
    tool_outcome.finish_reason = infernix::FinishReason::OutputLimit;
    const auto partial_events  = interrupted.finish(tool_outcome);
    failures += check(parse_sse(partial_events[1])["choices"][0]["finish_reason"] == "length",
                      "streamed completed call hid a later truncation");

    // A constrained call streams as it is generated: its first chunk opens it (id, type, name), later
    // ones carry argument fragments by index, and finish does not repeat it.
    OpenAIChatStream streamed(identity(), false);
    (void)streamed.start();
    const Json opened = parse_sse(streamed.tool_call_delta({.index = 0, .name = "Edit", .arguments = R"({"file_)"}));
    const Json extended =
        parse_sse(streamed.tool_call_delta({.index = 0, .arguments = R"(path":"/tmp/probe.cpp"})", .complete = true}));
    const Json& open_call = opened["choices"][0]["delta"]["tool_calls"][0];
    const Json& next_call = extended["choices"][0]["delta"]["tool_calls"][0];
    failures += check(open_call["index"] == 0 && open_call["id"].get<std::string>().starts_with("call_") &&
                          open_call["type"] == "function" && open_call["function"]["name"] == "Edit" &&
                          open_call["function"]["arguments"] == R"({"file_)" && next_call["index"] == 0 &&
                          !next_call.contains("id") && !next_call["function"].contains("name") &&
                          next_call["function"]["arguments"] == R"(path":"/tmp/probe.cpp"})",
                      "a streamed call's chunks lost its OpenAI shape");
    tool_outcome.finish_reason = infernix::FinishReason::StopToken;
    const auto streamed_events = streamed.finish(tool_outcome);
    failures += check(streamed_events.size() == 2 &&
                          parse_sse(streamed_events[0])["choices"][0]["finish_reason"] == "tool_calls",
                      "finish repeated a streamed call or lost its finish reason");
    // A call the output limit cut keeps what it streamed; a streamed call must match the result's.
    OpenAIChatStream cut(identity(), false);
    (void)cut.start();
    (void)cut.tool_call_delta({.index = 0, .name = "Edit", .arguments = R"({"file_path":"/tmp/probe.cpp"})", .complete = true});
    (void)cut.tool_call_delta({.index = 1, .name = "Edit", .arguments = R"({"file_pa)"});
    tool_outcome.finish_reason = infernix::FinishReason::OutputLimit;
    const auto cut_events      = cut.finish(tool_outcome);
    failures += check(parse_sse(cut_events[0])["choices"][0]["finish_reason"] == "length",
                      "a cut streamed call changed the finish reason");
    OpenAIChatStream diverged(identity(), false);
    (void)diverged.start();
    (void)diverged.tool_call_delta({.index = 0, .name = "Edit", .arguments = "{}", .complete = true});
    failures += check(throws_logic([&] { (void)diverged.finish(tool_outcome); }) &&
                          throws_logic([&] { (void)streamed.tool_call_delta({.index = 3, .name = "Edit"}); }),
                      "stream encoder accepted streamed calls that differ from the result");
    return failures;
}

int test_stream_observations() {
    int failures = 0;
    // The HTTP stream opens with its first event, after the Engine's generation start (SY-07): before the
    // role chunk a heartbeat is empty (the transport writes an SSE comment), and the start may come first.
    OpenAIChatStream late(identity(), false);
    failures += check(late.keep_alive().empty(), "a heartbeat before the role chunk is not a comment");
    late.note_start(infernix::GenerationStart{.prompt = {.prompt_tokens = 8}, .reused_prompt_tokens = 0});
    const Json late_role = parse_sse(late.start());
    failures += check(late_role["choices"][0]["delta"]["role"] == "assistant" &&
                          parse_sse(late.content_delta("x"))["choices"][0]["delta"]["content"] == "x",
                      "a role chunk after the generation start lost its shape");

    OpenAIChatStream stream(identity(), true, true, true);
    const Json role = parse_sse(stream.start());
    failures += check(!role.contains("timings") && !role.contains("prompt_progress"),
                      "transport role chunk precedes Engine observations");

    stream.note_start(
        infernix::GenerationStart{.prompt = {.prompt_tokens = 32}, .reused_prompt_tokens = 12});
    const Json initial = parse_sse(stream.initial_prompt_progress());
    failures +=
        check(initial["choices"][0]["delta"].empty() && initial["prompt_progress"]["total"] == 32 &&
                  initial["prompt_progress"]["cache"] == 12 &&
                  initial["prompt_progress"]["processed"] == 12 &&
                  initial["prompt_progress"]["time_ms"] == 0,
              "initial prompt progress begins at the admitted cache frontier");

    const Json middle = parse_sse(stream.prompt_progress(infernix::PromptProgress{
        .total_prompt_tokens     = 32,
        .reused_prompt_tokens    = 12,
        .processed_prompt_tokens = 20,
        .elapsed_ns              = 57000000,
    }));
    failures += check(middle["prompt_progress"]["processed"] == 20 &&
                          middle["prompt_progress"]["time_ms"] == 57,
                      "prompt progress exposes a cumulative completed frontier");
    const Json complete = parse_sse(stream.prompt_progress(infernix::PromptProgress{
        .total_prompt_tokens     = 32,
        .reused_prompt_tokens    = 12,
        .processed_prompt_tokens = 32,
        .elapsed_ns              = 100000000,
    }));
    failures +=
        check(complete["prompt_progress"]["processed"] == complete["prompt_progress"]["total"],
              "final prompt progress reaches the complete prompt");

    stream.note_timing(infernix::GenerationTimingObservation{
        .generated_tokens = 1, .prompt_elapsed_ns = 110000000, .generation_elapsed_ns = 0});
    stream.note_timing(infernix::GenerationTimingObservation{
        .generated_tokens      = 3,
        .prompt_elapsed_ns     = 110000000,
        .generation_elapsed_ns = 20000000,
    });
    const Json content = parse_sse(stream.content_delta("answer"));
    failures +=
        check(content["timings"]["prompt_n"] == 20 && content["timings"]["predicted_n"] == 3 &&
                  content["timings"]["predicted_per_second"] == 100.0,
              "visible output uses the latest independent commit observation");

    GenerationOutcome outcome = sample_outcome();
    outcome.reasoning.clear();
    const std::vector<std::string> terminal = stream.finish(outcome);
    failures += check(parse_sse(terminal[1])["timings"]["predicted_n"] == 7,
                      "terminal usage replaces live timing with exact final accounting");
    return failures;
}


int test_lazy_stream_timing() {
    int failures = 0;
    const infernix::GenerationTimingObservation timing{
        .generated_tokens = 3, .prompt_elapsed_ns = 110000000, .generation_elapsed_ns = 20000000};
    OpenAIChatStream unadmitted(identity(), true, true, false);
    failures += check(throws_logic([&] { unadmitted.note_timing(timing); }),
                      "live timing before generation admission must be rejected");
    OpenAIChatStream disabled(identity(), true, false, false);
    disabled.note_start(infernix::GenerationStart{.prompt = {.prompt_tokens = 32}, .reused_prompt_tokens = 12});
    failures += check(throws_logic([&] { disabled.note_timing(timing); }),
                      "live timing without opt-in must be rejected");

    for (int channel = 0; channel < 3; ++channel) {
        OpenAIChatStream lazy(identity(), true, true, false);
        lazy.note_start(infernix::GenerationStart{.prompt = {.prompt_tokens = 32}, .reused_prompt_tokens = 12});
        const bool rejected = throws_logic([&] { lazy.note_timing(timing); });
        failures += check(!rejected, "timing before lazy stream start must be accepted");
        if (rejected) { continue; }
        failures += check(lazy.keep_alive().empty(), "timing bookkeeping must not open the stream");
        const Json role = parse_sse(lazy.start());
        failures += check(role["choices"][0]["delta"]["role"] == "assistant" && !role.contains("timings"),
                          "lazy start must preserve the untimed assistant-role chunk");
        Json delta;
        GenerationOutcome outcome = sample_outcome();
        if (channel == 0) {
            delta = parse_sse(lazy.content_delta("answer"));
            outcome.reasoning.clear();
        } else if (channel == 1) {
            delta = parse_sse(lazy.reasoning_delta("thought"));
            outcome.text.clear();
        } else {
            delta = parse_sse(lazy.tool_call_delta({.index = 0, .name = "Edit", .arguments = "{}", .complete = true}));
            outcome.text.clear();
            outcome.reasoning.clear();
            outcome.tool_calls.push_back(infernix::GeneratedToolCall{.name = "Edit", .arguments_json = "{}"});
        }
        failures += check(delta["timings"]["prompt_n"] == 20 && delta["timings"]["predicted_n"] == 3 &&
                              delta["timings"]["predicted_per_second"] == 100.0,
                          "first content, reasoning or tool output must retain committed timing");
        failures += check(throws_logic([&] { lazy.note_timing({.generated_tokens = 0}); }) &&
                              throws_logic([&] { lazy.note_timing({.generated_tokens = 2,
                                  .prompt_elapsed_ns = 110000000, .generation_elapsed_ns = 20000000}); }) &&
                              throws_logic([&] { lazy.note_timing({.generated_tokens = 3,
                                  .prompt_elapsed_ns = 110000001, .generation_elapsed_ns = 20000000}); }) &&
                              throws_logic([&] { lazy.note_timing({.generated_tokens = 3,
                                  .prompt_elapsed_ns = 110000000, .generation_elapsed_ns = 19999999}); }),
                          "zero-token and non-cumulative timing must remain rejected");
        (void)lazy.finish(outcome);
        failures += check(throws_logic([&] { lazy.note_timing(timing); }),
                          "live timing after stream finish must remain rejected");
    }
    return failures;
}

int test_common_objects() {
    int failures = 0;
    const infernix::ModelMetadata metadata{
        .model_id       = "qwen3.8-27b",
        .weights_id     = "nvfp4",
        .vocab_size     = 248077,
        .embedding_size = 5120,
        .native_context = 262144,
        .parameters     = 27000000000ULL,
        .weight_bytes   = 17000000000ULL,
    };
    const Json models = Json::parse(
        make_models_list("qwen", 7, 240000, metadata, ChatTemplateCaps{.supports_tools = true}));
    failures +=
        check(models["data"][0]["id"] == "qwen" && models["data"][0]["max_model_len"] == 240000,
              "models list advertises the configured context limit");
    // Codex CLI reads the catalog from a top-level `models` array; OpenAI clients read `data`.
    failures += check(models["object"] == "list" && models["data"].size() == 1 &&
                          models.contains("models") && models["models"] == models["data"],
                      "models list does not carry the same array under data and models");
    failures += check(models["data"][0]["chat_template_caps"] == Json{{"supports_tools", true}},
                      "models list lost the llama.cpp-compatible chat_template_caps");
    // n_ctx is the running instance's configured ceiling (max_model_len); n_ctx_train is the
    // model's native context. The two must not be conflated.
    const Json list_meta = models["data"][0]["meta"];
    failures += check(list_meta["n_ctx"] == 240000 && list_meta["n_ctx_train"] == 262144,
                      "models list separates configured context from native context");
    failures += check(list_meta["n_vocab"] == 248077 && list_meta["n_embd"] == 5120 &&
                          list_meta["n_params"] == 27000000000ULL &&
                          list_meta["size"] == 17000000000ULL && list_meta["ftype"] == "nvfp4",
                      "models list exposes the llama.cpp-compatible model meta");
    const Json model =
        Json::parse(make_model_object("qwen", 7, 240000, metadata, ChatTemplateCaps{}));
    failures += check(model["max_model_len"] == 240000,
                      "model lookup advertises the configured context limit");
    failures += check(model["meta"]["n_ctx"] == 240000 && model["meta"]["n_ctx_train"] == 262144 &&
                          model["meta"]["n_embd"] == 5120 && model["meta"]["ftype"] == "nvfp4",
                      "model lookup exposes the llama.cpp-compatible model meta");
    failures += check(model["chat_template_caps"]["supports_tools"] == false,
                      "model lookup did not report a template without tool support");
    const Json empty = Json::parse(
        make_models_list("qwen", 7, 240000, infernix::ModelMetadata{}, ChatTemplateCaps{}));
    failures += check(empty["data"][0]["meta"]["n_ctx"] == 240000 &&
                          empty["data"][0]["meta"]["n_ctx_train"] == 0,
                      "empty model metadata still renders the configured context");

    // supports_tools: a declared tool's name must reach the counted prompt. The fake counters stand
    // for templates: 10 tokens of conversation, plus what each renders for the declared tool.
    const auto template_counting = [](int tool_preamble, bool renders_name,
                                      std::string refusal_code = {}) {
        return [=](const GenerationRequest& request) -> int {
            if (request.tools.empty()) { return 10; }
            if (!refusal_code.empty()) {
                throw ApiException(ApiError{.status = 400, .code = refusal_code});
            }
            const int name = renders_name ? static_cast<int>(request.tools.front().name.size()) : 0;
            return 10 + tool_preamble + name;
        };
    };
    failures += check(probe_chat_template_caps(template_counting(40, true)).supports_tools,
                      "a template rendering tool declarations was reported without tools");
    failures += check(!probe_chat_template_caps(template_counting(0, false)).supports_tools,
                      "a template ignoring tools was reported with tools");
    failures += check(!probe_chat_template_caps(template_counting(40, false)).supports_tools,
                      "a fixed tool preamble without the declaration counted as tool support");
    failures += check(
        !probe_chat_template_caps(template_counting(0, false, "invalid_prompt")).supports_tools,
        "a template refusing declared tools was reported with tools");
    failures += check(probe_chat_template_caps(template_counting(0, false, "context_length_exceeded"))
                          .supports_tools,
                      "a declaration overflowing the context was not counted as rendered");
    bool internal_error_propagated = false;
    try {
        (void)probe_chat_template_caps([](const GenerationRequest& request) -> int {
            if (!request.tools.empty()) {
                throw ApiException(ApiError{.status = 500, .type = "internal_error"});
            }
            return 10;
        });
    } catch (const ApiException&) { internal_error_propagated = true; }
    failures += check(internal_error_propagated,
                      "a server failure during the template probe was reported as no tool support");
    const Json error = Json::parse(make_error_body(
        ApiError{.status = 400, .message = "bad", .param = "messages", .code = "invalid"}));
    failures += check(error["error"]["param"] == "messages" && error["error"]["code"] == "invalid",
                      "OpenAI common error shape remains stable");
    // A message quoting a URL id that is not UTF-8 (GET /v1/models/%ff) still renders (candidates QA-13).
    std::string unrendered;
    try {
        unrendered = make_error_body(ApiError{.status = 404, .message = "model '\xff' not found", .code = "model_not_found"});
    } catch (const std::exception&) {}
    failures += check(!unrendered.empty() && Json::parse(unrendered)["error"]["code"] == "model_not_found",
                      "an error message holding non-UTF-8 bytes could not be rendered");

    // A queue-pressure answer is a plain retryable status carrying the admission window as
    // Retry-After, on both surfaces; other answers send none.
    const infernix::RequestError expired(infernix::RequestErrorKind::QueueTimeout,
                                         "inference request expired while waiting for admission");
    const ApiError queue_answer =
        request_error_to_api_error(expired, "structured_outputs.grammar", {}, 30);
    failures += check(queue_answer.status == 503 && queue_answer.code == "request_queue_timeout" &&
                          queue_answer.retry_after_seconds == 1,
                      "a queue timeout maps to 503 and asks the client back at once");
    const ApiError overloaded = request_error_to_api_error(
        infernix::RequestError(infernix::RequestErrorKind::Overloaded, "full"),
        "structured_outputs.grammar", {}, 30);
    failures += check(overloaded.status == 429 && overloaded.retry_after_seconds == 30,
                      "an overloaded answer maps to 429 with its Retry-After");
    const ApiError cancelled = request_error_to_api_error(
        infernix::RequestError(infernix::RequestErrorKind::Cancelled, "gone"),
        "structured_outputs.grammar", {}, 30);
    failures +=
        check(cancelled.retry_after_seconds == 0, "only queue-pressure answers carry Retry-After");
    {
        httplib::Response openai;
        write_openai_error(openai, queue_answer);
        httplib::Response anthropic;
        write_anthropic_error(anthropic, queue_answer, "req_test");
        httplib::Response plain;
        write_openai_error(plain, request_error_to_api_error(expired));
        failures += check(openai.status == 503 && openai.get_header_value("Retry-After") == "1" &&
                              anthropic.get_header_value("Retry-After") == "1" &&
                              !plain.has_header("Retry-After"),
                          "the error writers send Retry-After exactly when the answer carries one");
    }
    return failures;
}

int test_assistant_continuation_mode() {
    int failures = 0;

    // A conversation that ends with a user turn asks for a new assistant turn.
    const Json normal = Json{
        {"model", "qwen"},
        {"messages",
         Json::array({Json{{"role", "system"}, {"content", "system prompt"}},
                      Json{{"role", "user"}, {"content", "first question"}},
                      Json{{"role", "assistant"}, {"content", "first answer"}},
                      Json{{"role", "user"}, {"content", "second question"}}})}};
    const auto normal_req = parse(normal);
    failures +=
        check(normal_req.generation.continuation == infernix::PromptContinuationMode::NewAssistantTurn,
              "conversation ending with user was not NewAssistantTurn");

    // A trailing assistant turn is an assistant prefill, so the Engine continues it in place.
    const Json trailing_assistant = Json{
        {"model", "qwen"},
        {"messages", Json::array({Json{{"role", "system"}, {"content", "system prompt"}},
                                  Json{{"role", "user"}, {"content", "question"}},
                                  Json{{"role", "assistant"}, {"content", "partial answer..."}}})}};
    const auto cont_req = parse(trailing_assistant);
    failures += check(cont_req.generation.continuation ==
                          infernix::PromptContinuationMode::ContinueFinalAssistant,
                      "conversation ending with assistant was not ContinueFinalAssistant");
    const auto cont_prompt = prompt(cont_req.generation);
    failures += check(cont_prompt.options.continuation ==
                          infernix::PromptContinuationMode::ContinueFinalAssistant,
                      "continuation mode did not reach PromptInput options");

    // With thinking left to the server default the resolution must be concretely enabled, so
    // the template's continuation guard refuses the mid-turn render (invalid_prompt) instead
    // of letting the model finish the open turn with a one-token stop. Only an explicit
    // thinking-disable may proceed as a continuation.
    failures += check(semantics(cont_req.generation).enable_thinking == true,
                      "trailing-assistant prefill with default thinking did not resolve enabled");
    Json explicit_no_thinking = trailing_assistant;
    explicit_no_thinking["enable_thinking"] = false;
    const auto no_thinking_req = parse(explicit_no_thinking);
    failures += check(no_thinking_req.generation.continuation ==
                          infernix::PromptContinuationMode::ContinueFinalAssistant &&
                      semantics(no_thinking_req.generation).enable_thinking == false,
                      "explicit thinking-disable did not remain a valid text-only continuation");

    return failures;
}

// Agent clients such as Claude Code mix developer and system turns into the transcript's middle;
// the parser must keep every role where it arrived and leave rendering decisions to preparation.
int test_late_system_and_developer_roles_parse() {
    Json body        = base_request();
    body["messages"] = Json::array({Json{{"role", "system"}, {"content", "lead rules"}},
                                    Json{{"role", "user"}, {"content", "run it"}},
                                    Json{{"role", "developer"}, {"content", "mid policy"}},
                                    Json{{"role", "user"}, {"content", "and now?"}}});
    const GenerationRequest request = parse(body).generation;
    int failures = check(request.messages.size() == 4 &&
                             request.messages[0].role == infernix::ChatRole::System &&
                             request.messages[1].role == infernix::ChatRole::User &&
                             request.messages[2].role == infernix::ChatRole::Developer &&
                             request.messages[3].role == infernix::ChatRole::User,
                         "a mid-transcript developer or system turn lost its parse-time role");
    const infernix::PromptInput prepared = prompt(request);
    failures += check(prepared.messages.size() == 4 &&
                          prepared.messages[2].role == infernix::ChatRole::Developer,
                      "PromptInput lowering hoisted or renamed the mid-transcript developer turn");
    return failures;
}

} // namespace

// The request `model`: the public model ID alone by default (404 model_not_found otherwise), any
// non-empty name under --any-model-name; the served name is the public model ID either way.
int test_model_resolution() {
    int failures = 0;
    failures += check(resolve_openai_model("qwen", "qwen", false) == "qwen" &&
                          resolve_openai_model("qwen", "qwen", true) == "qwen",
                      "the public model ID was not served as itself");
    const ApiError other = api_error([] { (void)resolve_openai_model("gpt-4o-mini", "qwen", false); });
    failures += check(other.status == 404 && other.code == "model_not_found" && other.param == "model" &&
                          other.type == "invalid_request_error" &&
                          other.message.find("gpt-4o-mini") != std::string::npos,
                      "another model name was not a 404 model_not_found by default");
    failures += check(resolve_openai_model("gpt-4o-mini", "qwen", true) == "qwen" &&
                          resolve_openai_model("openai/qwen-alias", "qwen", true) == "qwen",
                      "--any-model-name did not serve another name as the public model ID");
    const ApiError empty = api_error([] { (void)resolve_openai_model("", "qwen", true); });
    failures += check(empty.status == 404 && empty.code == "model_not_found",
                      "--any-model-name served an empty model name");
    return failures;
}

int main() {
    int failures = 0;
    failures += test_model_resolution();
    failures += test_request_envelope_and_sampling();
    failures += test_standard_field_policy();
    failures += test_prompt_cache_boundaries();
    failures += test_constrained_decoding_extensions();
    failures += test_tools();
    failures += test_tool_name_diagnostics();
    failures += test_messages_and_media();
    failures += test_reasoning_and_extensions();
    failures += test_stops_and_ranges();
    failures += test_aggregate_response();
    failures += test_stream_response();
    failures += test_stream_late_reasoning();
    failures += test_stream_observations();
    failures += test_lazy_stream_timing();
    failures += test_common_objects();
    failures += test_assistant_continuation_mode();
    failures += test_late_system_and_developer_roles_parse();
    if (failures == 0) { std::cout << "OpenAI Chat protocol tests passed\n"; }
    return failures == 0 ? 0 : 1;
}
