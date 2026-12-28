#include "serve/anthropic_messages.h"

#include "serve/documents.h"
#include "serve/generation_service.h"
#include "serve/server_tools.h"
#include "serve/translate.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <functional>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <tuple>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using Json = infernix::serve::RequestJson;
using namespace infernix::serve;

int check(bool condition, const std::string& message) {
    if (condition) { return 0; }
    std::cerr << "FAIL: " << message << '\n';
    return 1;
}

Json base_request() {
    return Json{{"model", "claude-local"},
                {"messages", Json::array({Json{{"role", "user"}, {"content", "hello"}}})},
                {"max_tokens", 4096}};
}

RequestLimits limits() {
    RequestLimits value;
    value.default_max_tokens = 8192;
    return value;
}

AnthropicMessagesRequest parse(const Json& body) {
    return parse_anthropic_messages_request(body, limits());
}

std::string api_code(const std::function<void()>& action) {
    try {
        action();
    } catch (const ApiException& error) { return error.error().code; } catch (...) {
        return "wrong_exception";
    }
    return {};
}

std::string api_param(const std::function<void()>& action) {
    try {
        action();
    } catch (const ApiException& error) { return error.error().param; } catch (...) {
        return "wrong_exception";
    }
    return {};
}

ResolvedPromptSemantics semantics(const GenerationRequest& request, bool default_thinking = true) {
    ServeOptions options;
    options.enable_thinking = default_thinking;
    return resolve_prompt_semantics(request, options);
}

infernix::PromptInput prompt(const GenerationRequest& request) {
    return to_prompt_input(request, semantics(request), [](const ContentPart& part) {
        infernix::OwnedMedia media;
        media.kind =
            part.kind == ContentKind::Image ? infernix::MediaKind::Image : infernix::MediaKind::Video;
        media.bytes               = {1};
        media.image_resize_policy = part.image_resize_policy;
        return media;
    });
}

Json parse_event(const std::string& value) {
    const std::size_t newline = value.find('\n');
    if (!value.starts_with("event: ") || newline == std::string::npos || !value.ends_with("\n\n")) {
        throw std::runtime_error("invalid Anthropic SSE framing");
    }
    const std::string type   = value.substr(7, newline - 7);
    const std::string prefix = "data: ";
    if (value.compare(newline + 1U, prefix.size(), prefix) != 0) {
        throw std::runtime_error("missing Anthropic SSE data");
    }
    Json payload = Json::parse(value.substr(newline + 1U + prefix.size(),
                                            value.size() - newline - 1U - prefix.size() - 2U));
    if (payload.at("type") != type) { throw std::runtime_error("Anthropic SSE type mismatch"); }
    return payload;
}

int test_envelope_and_field_policy() {
    Json body             = base_request();
    body["stream"]        = true;
    body["temperature"]   = 0.7;
    body["top_p"]         = 0.8;
    body["top_k"]         = 20;
    body["metadata"]      = Json{{"user_id", "u"}};
    body["service_tier"]  = "auto";
    body["inference_geo"] = "anywhere";
    body["future_field"]  = Json{{"unknown", true}};
    body["output_config"] = Json{{"effort", "low"}, {"future_option", true}};

    const AnthropicMessagesRequest request = parse(body);
    int failures =
        check(request.model == "claude-local" && request.stream && request.output_tokens_explicit &&
                  request.generation.max_tokens == 4096,
              "Messages envelope fields were not preserved");
    failures += check(request.generation.sampling.temperature == 0.7 &&
                          request.generation.sampling.top_p == 0.8 &&
                          request.generation.sampling.top_k == 20 &&
                          request.generation.reasoning_effort == RequestedReasoningEffort::Low,
                      "executable Anthropic generation fields were not lowered");

    body.erase("max_tokens");
    const AnthropicMessagesRequest defaulted = parse(body);
    failures += check(!defaulted.output_tokens_explicit && defaulted.generation.max_tokens == 8192,
                      "omitted max_tokens did not use the server default");
    // max_tokens:0 pre-warms the cache: one token is budgeted (and left out of the response); a stream,
    // enabled Thinking, an output format and a forced tool call are refused, as in the Anthropic API.
    Json warm          = base_request();
    warm["max_tokens"] = 0;
    AnthropicMessagesRequest prewarm;
    failures += check(api_code([&] { prewarm = parse(warm); }).empty() && prewarm.prewarm &&
                          prewarm.output_tokens_explicit && prewarm.generation.max_tokens == 1,
                      "max_tokens=0 was not read as a cache pre-warm of one internal token");
    for (const auto& [field, value, param] :
         {std::tuple{"stream", Json(true), "stream"},
          std::tuple{"thinking", Json{{"type", "enabled"}, {"budget_tokens", 1024}}, "thinking"},
          std::tuple{"output_config", Json{{"format", Json{{"type", "json_schema"},
                                                           {"schema", Json{{"type", "object"}}}}}},
                     "output_config.format"}}) {
        Json refused   = warm;
        refused[field] = value;
        failures += check(api_param([&] { (void)parse(refused); }) == param,
                          std::string("a cache pre-warm accepted ") + field);
    }
    {
        Json forced           = warm;
        forced["tools"]       = Json::array({Json{{"name", "probe"}, {"input_schema", Json{{"type", "object"}}}}});
        forced["tool_choice"] = Json{{"type", "any"}};
        failures += check(api_param([&] { (void)parse(forced); }) == "tool_choice",
                          "a cache pre-warm accepted a forced tool call");
    }

    body                = base_request();
    body["temperature"] = 1.01;
    failures += check(api_param([&] { (void)parse(body); }) == "temperature",
                      "Anthropic temperature range was not enforced");
    body          = base_request();
    body["top_k"] = -2;
    failures += check(api_param([&] { (void)parse(body); }) == "top_k",
                      "a top_k below -1 was accepted");
    for (const int accepted : {-1, 0, 20, 21, 64}) {
        body["top_k"] = accepted;
        failures += check(parse(body).generation.sampling.top_k == accepted,
                          "a top_k of -1 or above the sampler's candidates was refused");
    }
    body                  = base_request();
    body["output_config"] = Json{{"format", Json{{"type", "json_schema"}}}};
    failures += check(api_param([&] { (void)parse(body); }) == "output_config.format.schema",
                      "malformed schema was accepted");
    // The structured outputs beta had the format at the top level.
    const Json format     = Json{{"type", "json_schema"}, {"schema", Json{{"type", "object"}, {"additionalProperties", false}}}};
    body                  = base_request();
    body["output_config"] = Json{{"format", format}};
    const auto expected   = parse(body).generation;
    body                  = base_request();
    body["output_format"] = format;
    const auto beta       = parse(body).generation;
    failures += check(expected.constraint.has_value() && beta.constraint.has_value() && beta.constraint->source == expected.constraint->source,
                      "the beta's output_format was ignored");
    body["output_config"] = Json{{"format", format}};
    failures += check(api_param([&] { (void)parse(body); }) == "output_format", "two output formats were accepted");
    body              = base_request();
    body["container"] = "container_1";
    failures += check(api_code([&] { (void)parse(body); }) == "container_not_supported",
                      "container execution was silently ignored");
    // loop_passes (a loop adapter's per-request depth): 1 to 8 reaches the Engine, absent or null leaves the server's.
    body = base_request();
    failures += check(!parse(body).generation.loop_passes.has_value(), "no loop_passes leaves the server's depth");
    body["loop_passes"] = 1;
    failures += check(parse(body).generation.loop_passes == 1u, "loop_passes 1 did not reach the Engine");
    body["loop_passes"] = nullptr;
    failures += check(!parse(body).generation.loop_passes.has_value(), "a null loop_passes is not neutral");
    for (const Json& bad : {Json(0), Json(9), Json(1.5)}) {
        body["loop_passes"] = bad;
        failures += check(api_param([&] { (void)parse(body); }) == "loop_passes",
                          "loop_passes " + bad.dump() + " was accepted");
    }
    return failures;
}

int test_message_normalization() {
    Json body        = base_request();
    body["thinking"] = Json{{"type", "disabled"}};
    body["system"] =
        Json::array({Json{{"type", "text"}, {"text", "A"}},
                     Json{{"type", "text"},
                          {"text", "B"},
                          {"cache_control", Json{{"type", "ephemeral"}, {"ttl", "1h"}}}}});
    body["messages"] =
        Json::array({Json{{"role", "user"},
                          {"content", Json::array({Json{{"type", "text"}, {"text", "one"}},
                                                   Json{{"type", "text"}, {"text", "two"}}})}},
                     Json{{"role", "user"}, {"content", "three"}},
                     Json{{"role", "assistant"}, {"content", "prefix"}}});

    const GenerationRequest request = parse(body).generation;
    int failures                    = check(request.messages.size() == 3 &&
                                                request.messages[0].role == infernix::ChatRole::System &&
                                                request.messages[1].role == infernix::ChatRole::User &&
                                                request.messages[1].content.size() == 3,
                                            "consecutive Anthropic roles were not merged by block concatenation");
    failures += check(request.messages[0].content[0].text == "A" &&
                          request.messages[0].content[1].text == "B" &&
                          request.messages[1].content[0].text == "one" &&
                          request.messages[1].content[1].text == "two" &&
                          request.messages[1].content[2].text == "three",
                      "message normalization inserted or removed text");
    failures +=
        check(request.continuation == infernix::PromptContinuationMode::ContinueFinalAssistant,
              "final assistant text did not select continuation mode");
    const infernix::PromptInput translated = prompt(request);
    failures += check(translated.options.continuation ==
                              infernix::PromptContinuationMode::ContinueFinalAssistant &&
                          translated.context_cache.markers.size() == 1 &&
                          translated.context_cache.markers[0].location ==
                              infernix::PromptCacheMarkerLocation::LeadingInstructionBoundary,
                      "assistant continuation or system block cache boundary was lost");

    // A breakpoint on an empty first System block marks no instruction text: it is ignored (a zero-byte
    // leading-instruction marker would be refused when the prompt is prepared), the blocks still render.
    Json empty_first      = base_request();
    empty_first["system"] = Json::array({Json{{"type", "text"},
                                              {"text", ""},
                                              {"cache_control", Json{{"type", "ephemeral"}}}},
                                         Json{{"type", "text"}, {"text", "B"}}});
    const infernix::PromptInput empty_marked = prompt(parse(empty_first).generation);
    failures += check(empty_marked.context_cache.markers.empty() && !empty_marked.messages.empty() &&
                          empty_marked.messages.front().role == infernix::ChatRole::System &&
                          empty_marked.messages.front().parts.size() == 2 &&
                          empty_marked.messages.front().parts[1].text == "B",
                      "an empty System block's breakpoint produced a marker or changed the prompt");
    return failures;
}

int test_attribution_system_block() {
    const auto attributed = [](std::string fingerprint) {
        Json body        = base_request();
        body["thinking"] = Json{{"type", "disabled"}};
        body["system"]   = Json::array(
            {Json{{"type", "text"},
                    {"text", "x-anthropic-billing-header: cc_version=2.1; cch=" + fingerprint}},
               Json{{"type", "text"},
                    {"text", "real system"},
                    {"cache_control", Json{{"type", "ephemeral"}}}}});
        return body;
    };

    const Json first_body                 = attributed(".89c");
    const GenerationRequest first_request = parse(first_body).generation;
    const infernix::PromptInput first       = prompt(first_request);
    const infernix::PromptInput second      = prompt(parse(attributed(".8f7")).generation);
    const infernix::PromptInput counted =
        prompt(parse_anthropic_count_tokens_request(first_body).generation);

    const auto has_real_system = [](const infernix::PromptInput& input) {
        return input.messages.size() == 2 &&
               input.messages.front().role == infernix::ChatRole::System &&
               input.messages.front().parts.size() == 1 &&
               input.messages.front().parts.front().text == "real system" &&
               input.context_cache.markers.size() == 1 &&
               input.context_cache.markers.front().location ==
                   infernix::PromptCacheMarkerLocation::LeadingInstructionBoundary;
    };
    int failures =
        check(has_real_system(first) && has_real_system(second) && has_real_system(counted) &&
                  first.messages.front().parts.front().text ==
                      second.messages.front().parts.front().text &&
                  first.context_cache.markers == second.context_cache.markers &&
                  first.context_cache.markers == counted.context_cache.markers,
              "Anthropic attribution changed model input or Count Tokens lowering");

    Json attribution_only        = base_request();
    attribution_only["thinking"] = Json{{"type", "disabled"}};
    attribution_only["system"]   = Json::array(
        {Json{{"type", "text"}, {"text", "x-anthropic-billing-header: cc_version=2.1"}}});
    const GenerationRequest without_empty = parse(attribution_only).generation;
    failures += check(without_empty.messages.size() == 1 &&
                          without_empty.messages.front().role == infernix::ChatRole::User,
                      "attribution-only system produced an empty model turn");

    Json non_first        = base_request();
    non_first["thinking"] = Json{{"type", "disabled"}};
    non_first["system"] =
        Json::array({Json{{"type", "text"}, {"text", "real system"}},
                     Json{{"type", "text"}, {"text", "x-anthropic-billing-header: user text"}}});
    const GenerationRequest preserved_non_first = parse(non_first).generation;
    failures += check(preserved_non_first.messages.size() == 2 &&
                          preserved_non_first.messages.front().content.size() == 2 &&
                          preserved_non_first.messages.front().content.back().text ==
                              "x-anthropic-billing-header: user text",
                      "non-first attribution-like system text was consumed");

    Json string_system                       = base_request();
    string_system["thinking"]                = Json{{"type", "disabled"}};
    string_system["system"]                  = "x-anthropic-billing-header: ordinary string";
    const GenerationRequest preserved_string = parse(string_system).generation;
    failures += check(preserved_string.messages.size() == 2 &&
                          preserved_string.messages.front().content.size() == 1 &&
                          preserved_string.messages.front().content.front().text ==
                              "x-anthropic-billing-header: ordinary string",
                      "ordinary string system content was consumed as attribution");
    return failures;
}

// A System array shaped like Claude Code's: its attribution block (unless `attribution` is false),
// then the given blocks, each with a cache_control breakpoint.
Json claude_code_request(std::vector<std::string> blocks, bool attribution = true) {
    Json body        = base_request();
    body["thinking"] = Json{{"type", "disabled"}};
    Json system      = Json::array();
    if (attribution) {
        system.push_back(Json{{"type", "text"},
                              {"text", "x-anthropic-billing-header: cc_version=2.1.296.55c; "
                                       "cc_entrypoint=cli; cch=0a1b2;"}});
    }
    for (std::string& text : blocks) {
        system.push_back(Json{{"type", "text"},
                              {"text", std::move(text)},
                              {"cache_control", Json{{"type", "ephemeral"}}}});
    }
    body["system"] = std::move(system);
    return body;
}

AnthropicMessagesRequest parse_with(const Json& body, ClaudeCodePrompt claude_code_prompt) {
    RequestLimits value      = limits();
    value.claude_code_prompt = claude_code_prompt;
    return parse_anthropic_messages_request(body, value);
}

// The leading System turn's text as the template receives it (its blocks joined as they are).
std::string system_text(const GenerationRequest& request) {
    std::string text;
    if (request.messages.empty() || request.messages.front().role != infernix::ChatRole::System) {
        return text;
    }
    for (const ContentPart& part : request.messages.front().content) { text += part.text; }
    return text;
}

// --claude-code-prompt: the default lowers Claude Code's System prompt as sent; local rewrites one
// that carries Claude Code's attribution block and identity line, identically on every turn, and
// leaves every other System value as sent.
int test_claude_code_prompt() {
    const std::string identity = "You are Claude Code, Anthropic's official CLI for Claude.";
    // A short synthetic body with one section of each kind the rewrite handles, in Claude Code's
    // order; the heading inside the memory example's code fence does not end the Memory section.
    const std::string body_text =
        "\nYou are an agent working with the user toward their goals in this repository.\n\n"
        "IMPORTANT: Assist with authorized security testing only; refuse destructive techniques.\n\n"
        "# Harness\n"
        " - Text you output outside of tool use is displayed to the user.\n\n"
        "When you use a pronoun for someone, use they/them.\n\n"
        "# Memory\n"
        "You have a persistent file-based memory at `C:\\mem\\dir\\`. This directory already "
        "exists.\n\n"
        "## Types\n"
        "```markdown\n"
        "# Example memory title\n"
        "```\n"
        "`user`: who the user is.\n\n"
        "# Environment\n"
        " - The most recent Claude models are the Claude 5 family.\n"
        " - Claude Code is available as a CLI in the terminal.\n"
        " - Fast mode for Claude Code uses Claude Opus with faster output.\n\n"
        "# Context management\n"
        "When the conversation grows long, some of it is summarized.";
    const Json body = claude_code_request({identity, body_text});

    const GenerationRequest as_sent = parse(body).generation;
    int failures = check(as_sent.messages.front().role == infernix::ChatRole::System &&
                             as_sent.messages.front().content.size() == 2 &&
                             as_sent.messages.front().content[0].text == identity &&
                             as_sent.messages.front().content[1].text == body_text,
                         "the default did not lower Claude Code's System prompt as sent");

    const GenerationRequest local         = parse_with(body, ClaudeCodePrompt::Local).generation;
    const std::vector<ContentPart>& parts = local.messages.front().content;
    if (local.messages.front().role != infernix::ChatRole::System || parts.size() != 2) {
        return failures + check(false, "the local rewrite changed the System block count");
    }
    failures += check(parts[0].cache_boundary_after && parts[1].cache_boundary_after,
                      "the local rewrite lost a System block's cache boundary");
    const std::string opening = "You are a coding agent running on a local open-weights model";
    failures += check(parts[0].text.starts_with(opening) &&
                          parts[0].text.find("Claude") == std::string::npos,
                      "the identity block did not become the local-agent preamble");
    // The other sections pass through, and the memory how-to becomes one paragraph keeping its path.
    const std::string kept_head =
        "\n\n# Harness\n - Text you output outside of tool use is displayed to the user.\n\n"
        "# Memory\nPersistent memory lives in `C:\\mem\\dir\\`";
    const std::string kept_tail =
        "\n\n# Context management\nWhen the conversation grows long, some of it is summarized.";
    const std::string& rewritten = parts[1].text;
    failures += check(rewritten.starts_with(kept_head) && rewritten.ends_with(kept_tail) &&
                          rewritten.size() > kept_head.size() + kept_tail.size() &&
                          rewritten
                                  .substr(kept_head.size(),
                                          rewritten.size() - kept_head.size() - kept_tail.size())
                                  .find('\n') == std::string::npos,
                      "the local rewrite did not produce the expected compact System body");
    const std::string whole = system_text(local);
    for (const char* removed :
         {"billing-header", "Claude Code", "Claude 5", "security testing", "pronoun", "Fast mode",
          "# Environment", "You are an agent working", "## Types", "```", "Example memory title"}) {
        failures += check(whole.find(removed) == std::string::npos,
                          std::string("the local rewrite kept Claude-only text: ") + removed);
    }
    // Every turn renders the same System prefix, and Count Tokens counts the prompt Messages runs.
    const GenerationRequest again = parse_with(body, ClaudeCodePrompt::Local).generation;
    const GenerationRequest counted =
        parse_anthropic_count_tokens_request(body, {.claude_code_prompt = ClaudeCodePrompt::Local})
            .generation;
    failures += check(system_text(again) == whole && system_text(counted) == whole &&
                          prompt(again).context_cache.markers == prompt(local).context_cache.markers,
                      "the local rewrite is not deterministic or Count Tokens counted another prompt");

    // DR-226: a "# Memory" quoted inside a code fence is not the Memory section; the real one and the section after
    // it survive.
    {
        const GenerationRequest quoted =
            parse_with(claude_code_request({identity + "\n\n# Notes\nExample:\n```\n# Memory\nmemory at `X`\n```\n\n"
                                                       "# Memory\nYou have a persistent file-based memory at `C:\\m\\`.\n\n"
                                                       "# Plan mode\nPlan before you edit."}),
                       ClaudeCodePrompt::Local)
                .generation;
        const std::string quoted_text = system_text(quoted);
        failures += check(quoted_text.find("# Plan mode\nPlan before you edit.") != std::string::npos &&
                              quoted_text.find("memory at `X`") != std::string::npos &&
                              quoted_text.find("Persistent memory lives in `C:\\m\\`") != std::string::npos,
                          "a Memory heading inside a code fence took the real section or the one after it");
    }

    // Interactive shape, identity and body in one block: Environment keeps its other lines, and a
    // section the rewrite does not know passes unchanged.
    const GenerationRequest interactive =
        parse_with(claude_code_request({identity +
                                        "\n\n# Environment\nPrimary working directory: D:\\x\n"
                                        " - The most recent Claude models are the Claude 5 family."
                                        "\n\n# Plan mode\nPlan before you edit."}),
                   ClaudeCodePrompt::Local)
            .generation;
    const std::string interactive_text = system_text(interactive);
    failures += check(interactive.messages.front().content.size() == 1 &&
                          interactive_text.starts_with(opening) &&
                          interactive_text.ends_with("\n\n# Environment\nPrimary working directory: "
                                                     "D:\\x\n\n# Plan mode\nPlan before you edit.") &&
                          interactive_text.find("Claude") == std::string::npos,
                      "the interactive Claude Code prompt was not rewritten section by section");

    // A heading quoted in a code fence is text: an Environment heading there, with another heading after it inside the
    // fence, is not an empty Environment section.
    const std::string fenced = "\n\n# Plan mode\nAn example:\n```markdown\n# Environment\n\n# Example\n```\n"
                               "Plan before you edit.";
    const std::string quoted =
        system_text(parse_with(claude_code_request({identity + fenced}), ClaudeCodePrompt::Local).generation);
    failures += check(quoted.starts_with(opening) && quoted.ends_with(fenced),
                      "the local rewrite removed an Environment heading quoted in a code fence");

    // Anything without both the attribution block and the identity line stays as sent.
    const auto unchanged = [&](const Json& request_body, const std::string& message) {
        const std::string sent = system_text(parse(request_body).generation);
        return check(!sent.empty() &&
                         system_text(parse_with(request_body, ClaudeCodePrompt::Local).generation) ==
                             sent,
                     message);
    };
    Json string_system        = base_request();
    string_system["thinking"] = Json{{"type", "disabled"}};
    string_system["system"]   = "You are a helpful assistant.";
    failures += unchanged(string_system, "an ordinary string System prompt was rewritten");
    failures += unchanged(claude_code_request({"You are a helpful assistant."}),
                          "a prompt with Claude Code's attribution but another identity was rewritten");
    failures += unchanged(claude_code_request({identity, body_text}, false),
                          "Claude Code's identity without its attribution block was rewritten");
    failures += unchanged(claude_code_request({"You are Claude Codex, another agent.", body_text}),
                          "an identity that only begins like Claude Code's was rewritten");
    return failures;
}

Json tool_use(std::string id, std::string name = "lookup") {
    return Json{{"type", "tool_use"},
                {"id", std::move(id)},
                {"name", std::move(name)},
                {"input", Json::object()}};
}

Json tool_result(std::string id, std::string content, bool is_error = false) {
    return Json{{"type", "tool_result"},
                {"tool_use_id", std::move(id)},
                {"content", std::move(content)},
                {"is_error", is_error}};
}

// Without vision, an image inside a tool result (Claude Code's Read of an image file) becomes a fixed note instead of
// failing every later turn of the session; an image the user sends stays media (vision_disabled), and a request with
// no tool-result media is left alone (candidates WD-41).
int test_tool_result_media_note() {
    const Json image = Json{{"type", "image"}, {"source", Json{{"type", "url"}, {"url", "https://example/shot.png"}}}};
    Json body        = base_request();
    body["messages"] = Json::array(
        {Json{{"role", "assistant"}, {"content", Json::array({tool_use("toolu_a")})}},
         Json{{"role", "user"},
              {"content", Json::array({Json{{"type", "tool_result"},
                                            {"tool_use_id", "toolu_a"},
                                            {"content", Json::array({Json{{"type", "text"}, {"text", "the file"}},
                                                                     image})}},
                                       Json{{"type", "text"}, {"text", "continue"}}})}}});
    const GenerationRequest request = parse(body).generation;
    const std::optional<GenerationRequest> noted = omit_tool_result_media(request);
    const auto tool = std::ranges::find_if(noted ? noted->messages : request.messages,
                                           [](const ChatTurn& turn) { return turn.role == infernix::ChatRole::Tool; });
    int failures = check(request.media_item_count() == 1 && noted && noted->media_item_count() == 0 &&
                             tool != noted->messages.end() && tool->content.size() == 2 &&
                             tool->content[0].text == "the file" && tool->content[1].kind == ContentKind::Text &&
                             tool->content[1].text == kToolImageOmittedNote,
                         "a tool result's image did not become the omitted-image note");
    body["messages"][1]["content"].push_back(image);
    const std::optional<GenerationRequest> mixed = omit_tool_result_media(parse(body).generation);
    failures += check(mixed && mixed->media_item_count() == 1, "the user's own image was dropped with the tool's");
    failures += check(!omit_tool_result_media(parse(base_request()).generation),
                      "a request without tool-result media was rewritten");
    return failures;
}

int test_tool_history() {
    Json body        = base_request();
    body["messages"] = Json::array(
        {Json{{"role", "assistant"},
              {"content", Json::array({tool_use("toolu_a"), tool_use("toolu_b")})}},
         Json{{"role", "user"},
              {"content", Json::array({Json{{"type", "tool_result"},
                                            {"tool_use_id", "toolu_b"},
                                            {"content", "result B"},
                                            {"is_error", true},
                                            {"cache_control", Json{{"type", "ephemeral"}}}},
                                       tool_result("toolu_a", "result A"),
                                       Json{{"type", "text"}, {"text", "continue"}}})}}});
    const GenerationRequest normalized          = parse(body).generation;
    int failures                                = check(normalized.messages.size() == 4 &&
                                                            normalized.messages[0].role == infernix::ChatRole::Assistant &&
                                                            normalized.messages[1].role == infernix::ChatRole::Tool &&
                                                            normalized.messages[1].tool_call_id == "toolu_a" &&
                                                            normalized.messages[1].content[0].text == "result A" &&
                                                            normalized.messages[2].role == infernix::ChatRole::Tool &&
                                                            normalized.messages[2].tool_call_id == "toolu_b" &&
                                                            normalized.messages[2].content[0].text == "result B" &&
                                                            normalized.messages[2].tool_result_is_error &&
                                                            normalized.messages[2].cache_boundary_after &&
                                                            normalized.messages[2].cache_boundary_after->kind ==
                                                                infernix::PromptCacheMarkerKind::SharedStablePrefix &&
                                                            normalized.messages[3].role == infernix::ChatRole::User &&
                                                            normalized.messages[3].content[0].text == "continue",
                                                        "valid out-of-order tool results were not associated by ID");
    const infernix::PromptInput normalized_prompt = prompt(normalized);
    failures += check(normalized_prompt.messages[2].parts.size() == 2 &&
                          normalized_prompt.messages[2].parts[0].text == "[tool_error]\n" &&
                          normalized_prompt.messages[2].parts[1].text == "result B",
                      "tool result error state did not follow its ID during normalization");

    body["messages"][1]["content"] =
        Json::array({tool_result("toolu_unknown", "wrong"), tool_result("toolu_a", "A")});
    failures += check(api_code([&] { (void)parse(body); }) == "invalid_tool_history" &&
                          api_param([&] { (void)parse(body); }) == "messages",
                      "unknown tool_result ID was accepted");

    body["messages"][1]["content"] =
        Json::array({tool_result("toolu_a", "first"), tool_result("toolu_a", "duplicate")});
    failures += check(api_code([&] { (void)parse(body); }) == "invalid_tool_history",
                      "duplicate tool_result ID was accepted");

    body["messages"][1]["content"] = Json::array({tool_result("toolu_a", "only one")});
    failures += check(api_code([&] { (void)parse(body); }) == "invalid_tool_history",
                      "missing tool_result was accepted");

    body["messages"] =
        Json::array({Json{{"role", "assistant"}, {"content", Json::array({tool_use("toolu_a")})}},
                     Json{{"role", "user"},
                          {"content", Json::array({Json{{"type", "text"}, {"text", "before"}},
                                                   tool_result("toolu_a", "result")})}}});
    failures += check(api_code([&] { (void)parse(body); }) == "invalid_tool_history",
                      "tool_result after ordinary user content was accepted");

    body["messages"] = Json::array(
        {Json{{"role", "assistant"}, {"content", Json::array({tool_use("toolu_a")})}},
         Json{{"role", "user"}, {"content", "before"}},
         Json{{"role", "user"}, {"content", Json::array({tool_result("toolu_a", "result")})}}});
    failures += check(api_code([&] { (void)parse(body); }) == "invalid_tool_history",
                      "same-role message joining bypassed tool_result ordering");

    body["messages"] = Json::array(
        {Json{{"role", "user"},
              {"content", Json::array({tool_result("toolu_external", "imported"),
                                       Json{{"type", "text"}, {"text", "continue"}}})}}});
    const GenerationRequest truncated = parse(body).generation;
    failures += check(truncated.messages.size() == 2 &&
                          truncated.messages[0].role == infernix::ChatRole::Tool &&
                          truncated.messages[0].tool_call_id == "toolu_external" &&
                          truncated.messages[1].role == infernix::ChatRole::User,
                      "leading tool_result from a truncated history was rejected or reordered");

    // A final Assistant message is a prefill, and a prefill cannot end in an unanswered tool_use.
    body["messages"] = Json::array(
        {Json{{"role", "user"}, {"content", "first"}},
         Json{{"role", "assistant"},
              {"content", Json::array({Json{{"type", "text"}, {"text", "calling"}},
                                       tool_use("toolu_trailing")})}}});
    failures += check(api_code([&] { (void)parse(body); }) == "invalid_tool_history" &&
                          api_param([&] { (void)parse(body); }) == "messages",
                      "trailing assistant tool_use was accepted as a prefill");

    body["messages"] = Json::array(
        {Json{{"role", "user"}, {"content", "first"}},
         Json{{"role", "assistant"}, {"content", "ordinary"}},
         Json{{"role", "user"}, {"content", Json::array({tool_result("toolu_orphan", "late")})}}});
    failures += check(api_code([&] { (void)parse(body); }) == "invalid_tool_history",
                      "orphan tool_result inside a visible history was accepted");

    body["messages"] = Json::array(
        {Json{{"role", "assistant"},
              {"content", Json::array({tool_use("toolu_same"), tool_use("toolu_same", "other")})}},
         Json{{"role", "user"}, {"content", Json::array({tool_result("toolu_same", "result")})}}});
    failures += check(api_code([&] { (void)parse(body); }) == "invalid_tool_history",
                      "duplicate tool_use ID was accepted");
    failures += check(api_code([&] { (void)parse_anthropic_count_tokens_request(body); }) ==
                          "invalid_tool_history",
                      "Count Tokens did not share Messages tool-history validation");
    return failures;
}

Json ordinary_tool(bool strict = false) {
    return Json{{"name", "weather"},
                {"description", "Get weather"},
                {"input_schema", Json{{"type", "object"},
                                      {"properties", Json{{"city", Json{{"type", "string"}}}}}}},
                {"input_examples", Json::array({Json{{"city", "Paris"}}})},
                {"strict", strict}};
}

int test_tools() {
    Json body                       = base_request();
    body["tools"]                   = Json::array({ordinary_tool()});
    body["tool_choice"]             = Json{{"type", "auto"}, {"disable_parallel_tool_use", false}};
    const GenerationRequest request = parse(body).generation;
    const infernix::PromptInput translated = prompt(request);
    const Json rendered                  = Json::parse(translated.options.tool_jsons.at(0));
    int failures = check(request.uses_tools() && rendered["function"]["name"] == "weather" &&
                             rendered["function"]["input_examples"].is_array(),
                         "Anthropic tool schema/examples did not reach the Qwen prompt");
    failures += check(request.constrains_tools() &&
                          !to_request_options(request, {}, semantics(request), true)
                               .output.preserve_special_tokens,
                      "ordinary Anthropic tools did not select constrained output");

    body["tools"] = Json::array({ordinary_tool(true)});
    failures += check(parse(body).generation.tools[0].strict, "strict reaches generation");
    body["tools"][0]["strict"] = "true";
    failures += check(api_param([&] { (void)parse(body); }) == "tools", "a non-boolean strict is refused");
    body["tools"][0]["strict"] = nullptr;
    failures += check(!parse(body).generation.tools[0].strict, "a null strict means not strict");
    body["tools"][0]["strict"] = true;
    body["tool_choice"]               = Json{{"type", "none"}, {"disable_parallel_tool_use", true}};
    body["tools"][0]["allowed_callers"] = Json::array({"code_execution"});
    const GenerationRequest disabled    = parse(body).generation;
    failures += check(!disabled.uses_tools() && prompt(disabled).options.tool_jsons.size() == 1,
                      "tool_choice:none keeps prompt declarations");
    body["tools"][0]["defer_loading"] = true;
    failures += check(api_code([&] { (void)parse(body); }) == "all_tools_deferred",
                      "a request whose only tool is deferred was accepted under tool_choice:none");

    body                = base_request();
    body["tools"]       = Json::array({ordinary_tool()});
    body["tool_choice"] = Json{{"type", "any"}};
    failures += check(parse(body).generation.tool_choice.mode == ToolChoiceMode::Required,
                      "any requires at least one invocation");
    body["tool_choice"] = Json{{"type", "tool"}, {"name", "weather"}};
    failures += check(parse(body).generation.tool_choice.mode == ToolChoiceMode::Required &&
                          parse(body).generation.tool_choice.allowed_names ==
                              std::vector<std::string>{"weather"},
                      "named choice requires the selected function");
    body["tool_choice"] = Json{{"type", "auto"}, {"disable_parallel_tool_use", true}};
    failures += check(!parse(body).generation.tool_choice.parallel,
                      "disable_parallel_tool_use reaches generation");

    body          = base_request();
    body["tools"] = Json::array({Json{{"type", "web_search_20250305"}, {"name", "web_search"}}});
    failures += check(api_code([&] { (void)parse(body); }) == "anthropic_tools_not_supported",
                      "Anthropic-provided tool was treated as a user tool");
    body["tool_choice"] = Json{{"type", "none"}};
    failures += check(api_code([&] { (void)parse(body); }).empty(),
                      "inactive Anthropic-provided tool unnecessarily blocked generation");
    // A toolset likewise: refused while tools may be called, dropped under tool_choice none (docs/serving.md).
    body          = base_request();
    body["tools"] = Json::array({Json{{"type", "toolset"}, {"name", "kit"}}});
    failures += check(api_code([&] { (void)parse(body); }) == "toolsets_not_supported",
                      "a toolset was not refused while tools may be called");
    body["tool_choice"] = Json{{"type", "none"}};
    failures += check(api_code([&] { (void)parse(body); }).empty() && parse(body).generation.tools.empty(),
                      "an inactive toolset blocked generation or reached the prompt");

    body          = base_request();
    body["tools"] = Json::array({ordinary_tool(), ordinary_tool()});
    failures += check(api_param([&] { (void)parse(body); }) == "tools",
                      "duplicate tool names were accepted");

    // The first MCP connector beta put its servers at the top level and turned their tools on without a `tools`
    // entry: refused, not ignored (IC-D184). Like toolsets, inactive under tool_choice none.
    body                = base_request();
    body["mcp_servers"] = Json::array({Json{{"type", "url"}, {"url", "https://example.test/mcp"}, {"name", "docs"}}});
    failures += check(api_code([&] { (void)parse(body); }) == "mcp_servers_not_supported",
                      "mcp_servers was ignored");
    failures += check(api_code([&] { (void)parse_anthropic_count_tokens_request(body); }) == "mcp_servers_not_supported",
                      "Count Tokens ignored mcp_servers");
    body["tool_choice"] = Json{{"type", "none"}};
    failures += check(api_code([&] { (void)parse(body); }).empty(),
                      "inactive mcp_servers blocked generation");
    for (const Json& empty : {Json(nullptr), Json::array()}) {
        body                = base_request();
        body["mcp_servers"] = empty;
        failures += check(api_code([&] { (void)parse(body); }).empty(), "an empty mcp_servers was refused");
    }
    body["mcp_servers"] = "docs";
    failures += check(api_param([&] { (void)parse(body); }) == "mcp_servers", "a non-array mcp_servers was accepted");

    // Each stop sequence is searched for at every token on the Engine's thread (IC-D290).
    body = base_request();
    Json stops = Json::array();
    for (int index = 0; index < 64; ++index) { stops.push_back("stop-" + std::to_string(index)); }
    body["stop_sequences"] = stops;
    failures += check(parse(body).generation.stop_strings.size() == 64, "64 stop sequences were not accepted");
    stops.push_back("one too many");
    body["stop_sequences"] = stops;
    failures += check(api_param([&] { (void)parse(body); }) == "stop_sequences", "65 stop sequences were accepted");
    return failures;
}

int test_prompt_object_order() {
    const auto parse_raw = [](std::string_view input) {
        const std::string body =
            R"({"model":"claude-local","thinking":{"type":"disabled"},"tools":[{"name":"probe","input_schema":{"type":"object","properties":{"zeta":{"type":"string"},"alpha":{"type":"object","properties":{"yankee":{"type":"integer"},"bravo":{"type":"boolean"}}}}}}],"messages":[{"role":"user","content":"run probe"},{"role":"assistant","content":[{"type":"tool_use","id":"toolu_order","name":"probe","input":)" +
            std::string(input) +
            R"(}]},{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_order","content":"done"}]}],"max_tokens":32})";
        return parse(Json::parse(body)).generation;
    };

    const std::string original      = R"({"zeta":"last","alpha":{"yankee":2,"bravo":true}})";
    const GenerationRequest request = parse_raw(original);
    const auto assistant =
        std::find_if(request.messages.begin(), request.messages.end(),
                     [](const ChatTurn& turn) { return turn.role == infernix::ChatRole::Assistant; });
    const infernix::PromptInput translated = prompt(request);
    const std::string expected_tool =
        R"({"type":"function","function":{"name":"probe","parameters":{"type":"object","properties":{"zeta":{"type":"string"},"alpha":{"type":"object","properties":{"yankee":{"type":"integer"},"bravo":{"type":"boolean"}}}}}}})";
    int failures = check(assistant != request.messages.end() && assistant->tool_calls.size() == 1 &&
                             assistant->tool_calls.front().arguments_json == original &&
                             translated.options.tool_jsons.size() == 1 &&
                             translated.options.tool_jsons.front() == expected_tool,
                         "Anthropic request changed prompt-bearing object member order");

    const GenerationRequest reordered =
        parse_raw(R"({"alpha":{"yankee":2,"bravo":true},"zeta":"last"})");
    const auto reordered_assistant =
        std::find_if(reordered.messages.begin(), reordered.messages.end(),
                     [](const ChatTurn& turn) { return turn.role == infernix::ChatRole::Assistant; });
    failures +=
        check(reordered_assistant != reordered.messages.end() &&
                  reordered_assistant->tool_calls.size() == 1 &&
                  reordered_assistant->tool_calls.front().arguments_json != original,
              "Anthropic request treated reordered tool input as the original representation");
    return failures;
}

int test_thinking_and_count_tokens() {
    Json body = base_request();
    body["thinking"] =
        Json{{"type", "enabled"}, {"budget_tokens", 1024}, {"display", "summarized"}};
    const GenerationRequest enabled = parse(body).generation;
    ServeOptions server;
    server.default_thinking_budget = 777;
    const infernix::RequestOptions options =
        to_request_options(enabled, server, semantics(enabled), true);
    int failures = check(enabled.enable_thinking == true && enabled.thinking_budget == 1024 &&
                             options.execution.thinking.budget == 1024,
                         "request Thinking budget did not reach Engine options");

    // A budget at or above max_tokens is accepted and passed on; the output limit ends thinking
    // first. Qwen Code sends a fixed budget while shrinking max_tokens to the context left.
    for (const int budget : {4096, 128000}) {
        body["thinking"]["budget_tokens"] = budget;
        const GenerationRequest over      = parse(body).generation;
        failures += check(over.enable_thinking == true && over.max_tokens == 4096 &&
                              over.thinking_budget == static_cast<std::uint32_t>(budget),
                          "Thinking budget at or above max_tokens was rejected or altered");
    }
    body["thinking"]["budget_tokens"] = 1023;
    failures += check(api_param([&] { (void)parse(body); }) == "thinking",
                      "Thinking budget below 1024 was accepted");
    // Without budget_tokens (ZCode 3.16.3) enabled Thinking takes the server's default budget, as adaptive does.
    body["thinking"]                    = Json{{"type", "enabled"}};
    const GenerationRequest unbudgeted  = parse(body).generation;
    const infernix::RequestOptions take = to_request_options(unbudgeted, server, semantics(unbudgeted), true);
    failures += check(unbudgeted.enable_thinking == true && !unbudgeted.thinking_budget &&
                          take.execution.thinking.budget == 777,
                      "enabled Thinking without budget_tokens was refused or skipped the server's default budget");
    body["thinking"] = Json{{"type", "future"}};
    failures += check(api_param([&] { (void)parse(body); }) == "thinking",
                      "unknown Thinking mode defaulted to enabled");
    body["thinking"] = Json{{"type", "adaptive"}, {"display", "omitted"}};
    const AnthropicMessagesRequest hidden = parse(body);
    failures += check(hidden.hide_thinking && hidden.generation.enable_thinking == true &&
                          !parse(base_request()).hide_thinking,
                      "display:omitted was not parsed as hidden adaptive Thinking");
    // The beta display:"updates" (Claude Code may send it): reasoning blocks empty as under "omitted".
    body["thinking"] = Json{{"type", "adaptive"}, {"display", "updates"}};
    const AnthropicMessagesRequest updates = parse(body);
    failures += check(updates.hide_thinking && updates.generation.enable_thinking == true,
                      "display:updates was not parsed as hidden adaptive Thinking");
    body["thinking"] = Json{{"type", "adaptive"}, {"display", "summarized"}};
    failures += check(!parse(body).hide_thinking, "display:summarized hid the Thinking text");
    body["thinking"] = Json{{"type", "adaptive"}, {"display", "future"}};
    failures += check(api_param([&] { (void)parse(body); }) == "thinking",
                      "unknown Thinking display was accepted");
    body["thinking"] = Json{{"type", "disabled"}, {"display", "omitted"}};
    failures += check(api_param([&] { (void)parse(body); }) == "thinking",
                      "display was accepted with disabled Thinking");

    // between_tools (Claude Sonnet 5.5's lowest setting): no thinking on a user turn, thinking after tool results.
    Json between        = base_request();
    between["thinking"] = Json{{"type", "between_tools"}};
    failures += check(parse(between).generation.enable_thinking == false,
                      "between_tools thought up front on a user turn");
    between["messages"].push_back(Json{
        {"role", "assistant"},
        {"content", Json::array({Json{{"type", "tool_use"}, {"id", "toolu_1"}, {"name", "probe"}, {"input", Json::object()}}})}});
    between["messages"].push_back(Json{
        {"role", "user"},
        {"content", Json::array({Json{{"type", "tool_result"}, {"tool_use_id", "toolu_1"}, {"content", "ok"}}})}});
    between["tools"] = Json::array({Json{{"name", "probe"}, {"input_schema", Json{{"type", "object"}}}}});
    failures += check(parse(between).generation.enable_thinking == true,
                      "between_tools did not think after tool results");
    failures += check(parse_anthropic_count_tokens_request(between).generation.enable_thinking == true,
                      "Count Tokens refused or misread between_tools");
    between["thinking"] = Json{{"type", "between_tools"}, {"display", "omitted"}};
    failures += check(api_param([&] { (void)parse(between); }) == "thinking",
                      "display was accepted with between_tools Thinking");
    between["thinking"] = Json{{"type", "between_tools"}, {"budget_tokens", 2048}};
    failures += check(api_param([&] { (void)parse(between); }) == "thinking",
                      "budget_tokens was accepted with between_tools Thinking");

    // Anthropic's effort applies with or without thinking (NInfer #441): thinking stays off, and the
    // effort no longer conflicts with it when the prompt semantics resolve.
    Json effort             = base_request();
    effort["thinking"]      = Json{{"type", "disabled"}};
    effort["output_config"] = Json{{"effort", "high"}};
    const GenerationRequest effort_off = parse(effort).generation;
    failures += check(effort_off.enable_thinking == false && !effort_off.reasoning_effort &&
                          api_code([&] { (void)semantics(effort_off); }).empty() &&
                          semantics(effort_off).enable_thinking == false,
                      "disabled Thinking with an effort was refused or turned thinking on");
    effort["thinking"]                    = Json{{"type", "adaptive"}};
    const GenerationRequest effort_on     = parse(effort).generation;
    failures += check(effort_on.reasoning_effort == RequestedReasoningEffort::High &&
                          semantics(effort_on).enable_thinking == true,
                      "adaptive Thinking lost its effort");
    body["thinking"] = Json{{"type", "adaptive"}, {"display", "omitted"}};

    body["max_tokens"]                        = 0;
    body["temperature"]                       = "ignored for counting";
    body["output_config"]                     = Json{{"format", Json{{"type", "json_schema"}, {"schema", Json{{"type", "object"}}}}}};
    const AnthropicCountTokensRequest counted = parse_anthropic_count_tokens_request(body);
    failures += check(counted.generation.enable_thinking == true,
                      "Count Tokens did not share prompt-affecting Thinking parsing");
    // A model whose prompt states the format counts it (Mistral 5 Nano).
    failures += check(counted.generation.constraint &&
                          counted.generation.constraint->kind == infernix::OutputConstraintKind::JsonSchema,
                      "Count Tokens left out the output format");

    body             = base_request();
    body["thinking"] = Json{{"type", "disabled"}};
    body["messages"].push_back(Json{{"role", "assistant"}, {"content", "prefix"}});
    failures += check(api_code([&] { (void)semantics(parse(body).generation); }).empty(),
                      "disabled-Thinking assistant prefill was rejected");
    body.erase("thinking");
    failures += check(api_code([&] { (void)semantics(parse(body).generation); }).empty(),
                      "Thinking-on assistant prefill was rejected at capability resolution");
    return failures;
}

int test_thinking_history_transport_metadata() {
    Json body = base_request();
    body["messages"] =
        Json::array({Json{{"role", "user"}, {"content", "before"}},
                     Json{{"role", "assistant"},
                          {"content", Json::array({Json{{"type", "thinking"},
                                                        {"thinking", "thought"},
                                                        {"signature", "opaque-from-stopped-serve"}},
                                                   Json{{"type", "text"}, {"text", "answer"}}})}},
                     Json{{"role", "user"}, {"content", "after"}}});
    const GenerationRequest accepted = parse(body).generation;
    int failures                     = check(accepted.messages.size() == 3 &&
                                                 accepted.messages[1].reasoning_content == "thought" &&
                                                 accepted.messages[1].content[0].text == "answer",
                                             "Thinking history with opaque transport metadata was not lowered");

    Json changed_signature                                      = body;
    changed_signature["messages"][1]["content"][0]["signature"] = "different";
    const GenerationRequest changed_metadata = parse(changed_signature).generation;
    failures += check(changed_metadata.messages[1].reasoning_content == "thought",
                      "opaque Thinking signature changed prompt semantics");

    Json missing_signature = body;
    missing_signature["messages"][1]["content"][0].erase("signature");
    const GenerationRequest missing_metadata = parse(missing_signature).generation;
    failures += check(missing_metadata.messages[1].reasoning_content == "thought",
                      "missing Thinking signature blocked visible history");

    Json structured_signature                                      = body;
    structured_signature["messages"][1]["content"][0]["signature"] = Json{{"provider", "external"}};
    const GenerationRequest structured_metadata = parse(structured_signature).generation;
    failures += check(structured_metadata.messages[1].reasoning_content == "thought",
                      "non-semantic Thinking metadata was interpreted by request lowering");

    Json changed_thinking                                     = body;
    changed_thinking["messages"][1]["content"][0]["thinking"] = "changed";
    const GenerationRequest changed_semantics                 = parse(changed_thinking).generation;
    failures += check(changed_semantics.messages[1].reasoning_content == "changed",
                      "visible Thinking text did not own prompt semantics");

    const AnthropicCountTokensRequest counted =
        parse_anthropic_count_tokens_request(missing_signature);
    failures += check(counted.generation.messages[1].reasoning_content == "thought",
                      "Count Tokens assigned semantics to Thinking signature metadata");
    return failures;
}

int test_content_and_cache_hints() {
    Json body                       = base_request();
    body["cache_control"]           = Json{{"type", "ephemeral"}, {"ttl", "5m"}};
    body["messages"]                = Json::array({Json{
                       {"role", "user"},
                       {"content",
                        Json::array({Json{{"type", "text"},
                                          {"text", "look"},
                                          {"cache_control", Json{{"type", "ephemeral"}}}},
                                     Json{{"type", "image"},
                                          {"source", Json{{"type", "url"}, {"url", "https://example/image.png"}}},
                                          {"transformations", Json{{"oversized_image", "error"}}}}})}}});
    const GenerationRequest request = parse(body).generation;
    int failures                    = check(request.messages[0].content[1].cache_boundary_after &&
                                                infernix::has_shared_candidate_evidence(
                                 request.messages[0].content[1].cache_boundary_after->evidence,
                                 infernix::SharedCandidateEvidence::RequestedAutomatic) &&
                                                request.media_item_count() == 1 &&
                                                request.messages[0].content[1].image_resize_policy ==
                                                    infernix::ImageResizePolicy::RejectOversized,
                                            "automatic caching or image transformation policy was lost");
    const infernix::PromptInput translated = prompt(request);
    failures += check(translated.context_cache.markers.size() == 2 &&
                          translated.context_cache.markers[1].location ==
                              infernix::PromptCacheMarkerLocation::MessagePartBoundary,
                      "message-part cache boundary was not represented in PromptInput");

    body                           = base_request();
    body["messages"][0]["content"] = Json::array(
        {Json{{"type", "image"}, {"source", Json{{"type", "file"}, {"file_id", "file_1"}}}}});
    failures += check(api_code([&] { (void)parse(body); }) == "files_not_supported",
                      "Files image source was flattened or ignored");
    body["messages"][0]["content"] =
        Json::array({Json{{"type", "document"}, {"source", Json::object()}}});
    failures += check(api_param([&] { (void)parse(body); }) == "messages",
                      "a document without a source type was accepted");

    // Documents and search results stay whole through parsing; resolve_documents renders them as framed text
    // (documents.h), the same for every turn that sends them again.
    const auto resolved = [](const GenerationRequest& request) {
        DocumentResolution resolution = resolve_documents(request, {});
        return resolution.request ? std::move(*resolution.request) : request;
    };
    body["messages"][0]["content"] = Json::array(
        {Json{{"type", "document"},
              {"source", Json{{"type", "text"}, {"media_type", "text/plain"}, {"data", "Line one."}}},
              {"title", "Notes"}},
         Json{{"type", "text"}, {"text", "Summarize it."}}});
    GenerationRequest lowered = parse(body).generation;
    failures += check(lowered.messages[0].content[0].kind == ContentKind::Document,
                      "a document was rendered while parsing instead of resolved");
    lowered = resolved(lowered);
    failures += check(lowered.messages.size() == 1 && lowered.messages[0].content.size() == 2 &&
                          lowered.messages[0].content[0].text ==
                              "<document>\n<title>Notes</title>\nLine one.\n</document>\n",
                      "a text document was not rendered as framed text");
    body["messages"][0]["content"][0]["source"] =
        Json{{"type", "content"}, {"content", Json::array({Json{{"type", "text"}, {"text", "A"}},
                                                           Json{{"type", "text"}, {"text", "B"}}})}};
    lowered = resolved(parse(body).generation);
    failures += check(lowered.messages[0].content[0].text == "<document>\n<title>Notes</title>\nA\n\nB\n</document>\n",
                      "a content-source document was not rendered");
    body["messages"][0]["content"][0]["source"] =
        Json{{"type", "base64"}, {"media_type", "application/pdf"}, {"data", "JVBERi0="}};
    lowered = parse(body).generation;
    failures += check(lowered.messages[0].content[0].kind == ContentKind::Document &&
                          lowered.messages[0].content[0].document->format == DocumentSource::Format::Pdf &&
                          lowered.messages[0].content[0].document->pdf.value == "data:application/pdf;base64,JVBERi0=",
                      "a base64 PDF document was not kept for the PDF reader");
    body["messages"][0]["content"][0]["source"] =
        Json{{"type", "base64"}, {"media_type", "text/plain"}, {"data", "SGk="}};
    failures += check(api_code([&] { (void)parse(body); }) == "documents_not_supported",
                      "a base64 document that is not a PDF was accepted");
    body["messages"][0]["content"][0]["source"] = Json{{"type", "file"}, {"file_id", "file_1"}};
    failures += check(api_code([&] { (void)parse(body); }) == "files_not_supported",
                      "a Files API document was accepted");
    body             = base_request();
    body["messages"] = Json::array(
        {Json{{"role", "user"}, {"content", "Search."}},
         Json{{"role", "assistant"},
              {"content", Json::array({Json{{"type", "tool_use"}, {"id", "toolu_s"}, {"name", "search"},
                                            {"input", Json::object()}}})}},
         Json{{"role", "user"},
              {"content", Json::array({Json{
                              {"type", "tool_result"},
                              {"tool_use_id", "toolu_s"},
                              {"content", Json::array({Json{{"type", "search_result"},
                                                            {"source", "https://example.com/a"},
                                                            {"title", "A"},
                                                            {"content", Json::array({Json{{"type", "text"},
                                                                                          {"text", "Body."}}})}}})}}})}}});
    body["tools"] = Json::array({Json{{"name", "search"}, {"input_schema", Json{{"type", "object"}}}}});
    lowered       = resolved(parse(body).generation);
    failures += check(lowered.messages.size() == 3 && lowered.messages[2].role == infernix::ChatRole::Tool &&
                          lowered.messages[2].content.size() == 1 &&
                          lowered.messages[2].content[0].text ==
                              "<search_result>\n<source>https://example.com/a</source>\n<title>A</title>\nBody.\n"
                              "</search_result>\n",
                      "a search_result inside a tool_result was not rendered as framed text");
    return failures;
}

GenerationOutcome sample_outcome() {
    GenerationOutcome outcome;
    outcome.text                            = "answer";
    outcome.reasoning                       = "thought";
    outcome.prompt_tokens                   = 100;
    outcome.completion_tokens               = 12;
    outcome.reasoning_tokens                = 5;
    outcome.finish_reason                   = infernix::FinishReason::StopString;
    outcome.matched_stop_string             = "STOP";
    outcome.reused_prompt_tokens            = 60;
    return outcome;
}

// A role or content-block type that is not a string is the client's error, a 400 (audit 2026-11-18 F-18): the
// mid-conversation tool scan ran first and threw json's type_error, which the server answered with a 500.
int test_non_string_role_and_type() {
    Json role                         = base_request();
    role["messages"]                  = Json::array({{{"role", 5}, {"content", "x"}}});
    Json type                         = base_request();
    type["messages"]                  = Json::array({{{"role", "system"}, {"content", Json::array({{{"type", 5}}})}},
                                                     {{"role", "user"}, {"content", "x"}}});
    // A request error (HTTP 400; its code may be empty), not another exception (a 500).
    const auto request_error = [](const std::function<void()>& action) {
        try {
            action();
        } catch (const ApiException& error) { return error.error().status == 400; } catch (...) {
            return false;
        }
        return false;
    };
    int failures = check(request_error([&] { (void)parse(role); }), "a non-string role was not a request error");
    failures += check(request_error([&] { (void)parse(type); }), "a non-string content block type was not a request error");
    return failures;
}

// RX-51: a tool call's input reaches the client as the model wrote it, numbers of any size keeping their digits, in
// the aggregate response (which a DOM used to round or refuse) and the stream alike; an input that is not one JSON
// object by syntax fails the response instead of being spliced.
int test_tool_input_as_written() {
    const AnthropicResponseIdentity identity = make_anthropic_response_identity("req_numbers", "claude-local");
    int failures                             = 0;
    for (const std::string arguments :
         {std::string(R"({"x":18446744073709551617,"y":"\uD83D\uDE00"})"), std::string(R"({"x":1e400, "nested":{"z":-0.0}})"),
          std::string("{\"x\":1}")}) {
        GenerationOutcome outcome;
        outcome.finish_reason = infernix::FinishReason::StopToken;
        outcome.constraint    = infernix::ConstraintObservation{
               .branch = infernix::ConstraintOutputBranch::Tools, .complete = true, .terminated = true};
        outcome.tool_calls.push_back(infernix::GeneratedToolCall{.name = "probe", .arguments_json = arguments});
        outcome.tool_calls.push_back(infernix::GeneratedToolCall{.name = "probe", .arguments_json = arguments});
        const std::string body = make_anthropic_messages_response(identity, outcome);
        std::size_t found = 0;
        for (std::size_t at = body.find("\"input\":" + arguments); at != std::string::npos;
             at = body.find("\"input\":" + arguments, at + 1)) {
            ++found;
        }
        failures += check(found == 2 && body.find("infernix-input") == std::string::npos,
                          "an aggregate tool input was not the model's text: " + body);
        AnthropicMessagesStream stream(identity, 10);
        std::vector<std::string> events{stream.start()};
        std::vector<std::string> terminal = stream.finish(outcome);
        std::size_t deltas = 0;
        for (const std::string& event : terminal) {
            if (event.find("input_json_delta") != std::string::npos &&
                event.find(Json(arguments).dump()) != std::string::npos) {
                ++deltas;
            }
        }
        failures += check(deltas == 2, "a streamed whole tool input was not the model's text: " + arguments);
    }
    for (const std::string arguments : {std::string(R"({"x":"\uD800"})"), std::string("[1]"), std::string("{\"x\":01}")}) {
        GenerationOutcome outcome;
        outcome.finish_reason = infernix::FinishReason::StopToken;
        outcome.tool_calls.push_back(infernix::GeneratedToolCall{.name = "probe", .arguments_json = arguments});
        bool refused = false;
        try {
            (void)make_anthropic_messages_response(identity, outcome);
        } catch (const std::logic_error&) { refused = true; }
        failures += check(refused, "an input that is not one JSON object was published: " + arguments);
    }
    return failures;
}

int test_aggregate_and_errors() {
    const AnthropicResponseIdentity identity =
        make_anthropic_response_identity("req_test", "claude-local");
    GenerationOutcome outcome = sample_outcome();
    const Json response       = Json::parse(make_anthropic_messages_response(identity, outcome));
    int failures =
        check(response["content"].size() == 2 && response["content"][0]["type"] == "thinking" &&
                  response["content"][0]["signature"] == identity.message_id &&
                  response["stop_reason"] == "stop_sequence" && response["stop_sequence"] == "STOP",
              "aggregate Thinking or stop-sequence presentation is incomplete");
    failures += check(response["usage"]["input_tokens"] == 40 &&
                          response["usage"]["cache_read_input_tokens"] == 60 &&
                          response["usage"]["cache_creation_input_tokens"].is_null() &&
                          response["usage"]["output_tokens_details"]["thinking_tokens"] == 5,
                      "aggregate cache/reasoning usage was fabricated or lost");

    // With the prefix cache, the tokens this request made reusable leave input_tokens for
    // cache_creation_input_tokens, as in the Anthropic API (the three sum to the prompt).
    outcome.cache_created_prompt_tokens = 32;
    const Json created = Json::parse(make_anthropic_messages_response(identity, outcome));
    failures += check(created["usage"]["input_tokens"] == 8 && created["usage"]["cache_read_input_tokens"] == 60 &&
                          created["usage"]["cache_creation_input_tokens"] == 32,
                      "cache creation usage was not split out of the uncached input");
    outcome.cache_created_prompt_tokens = 500;
    failures += check(Json::parse(make_anthropic_messages_response(identity, outcome))["usage"]
                                                                                         ["cache_creation_input_tokens"] == 40,
                      "cache creation usage was not clamped to the uncached input");
    // A cache pre-warm (max_tokens:0): no content and no output tokens, whatever the one sampled token was; the
    // prompt's cache reads and writes as for any request.
    outcome.cache_created_prompt_tokens = 32;
    const Json prewarmed = Json::parse(make_anthropic_prewarm_response(identity, outcome));
    failures += check(prewarmed["content"].empty() && prewarmed["stop_reason"] == "max_tokens" &&
                          prewarmed["stop_sequence"].is_null() && prewarmed["usage"]["output_tokens"] == 0 &&
                          prewarmed["usage"]["output_tokens_details"]["thinking_tokens"] == 0 &&
                          prewarmed["usage"]["cache_read_input_tokens"] == 60 &&
                          prewarmed["usage"]["cache_creation_input_tokens"] == 32 &&
                          prewarmed["usage"]["input_tokens"] == 8,
                      "a cache pre-warm's response is not Anthropic's documented shape");
    outcome.cache_created_prompt_tokens.reset();

    outcome.prompt_tokens                   = 10;
    outcome.reused_prompt_tokens            = 1000;
    const Json clamped = Json::parse(make_anthropic_messages_response(identity, outcome));
    failures += check(clamped["usage"]["input_tokens"] == 0 &&
                          clamped["usage"]["cache_read_input_tokens"] == 10,
                      "cache-read usage was not clamped to the prompt token count");

    outcome               = {};
    outcome.finish_reason = infernix::FinishReason::ContextCapacity;
    const Json empty      = Json::parse(make_anthropic_messages_response(identity, outcome));
    failures +=
        check(empty["content"].empty() && empty["stop_reason"] == "model_context_window_exceeded",
              "empty output was fabricated or context capacity was misclassified");

    ApiError overloaded;
    overloaded.status         = 429;
    overloaded.code           = "server_overloaded";
    overloaded.message        = "full";
    const ApiError normalized = normalize_anthropic_error(overloaded);
    const Json error          = Json::parse(make_anthropic_error_body(overloaded, "req_error"));
    failures += check(normalized.status == 529 && normalized.type == "overloaded_error" &&
                          error["request_id"] == "req_error" &&
                          error["error"]["type"] == "overloaded_error",
                      "Anthropic overload or request-id error mapping is wrong");
    ApiError schema_error;
    schema_error.status        = 400;
    schema_error.code          = "unsupported_json_schema";
    schema_error.param         = "tools/1/input_schema/properties/date/format";
    schema_error.message       = "unsupported schema keyword: format";
    const Json schema_response = Json::parse(make_anthropic_error_body(schema_error, "req_error"));
    failures += check(schema_response["error"]["message"] ==
                          schema_error.param + ": " + schema_error.message,
                      "Anthropic schema error lost its request field location");
    ApiError overflow;
    overflow.code           = "context_length_exceeded";
    overflow.param          = "messages";
    overflow.message        = "This model's maximum context length is 128 tokens.";
    overflow.context_length = infernix::ContextLengthDetails{.prompt_tokens = 200, .max_context = 128};
    const Json overflow_response = Json::parse(make_anthropic_error_body(overflow, "req_error"));
    failures += check(overflow_response["error"]["type"] == "invalid_request_error" &&
                          overflow_response["error"]["message"] == "prompt is too long: 200 tokens > 128 maximum",
                      "Anthropic context overflow lost the wording Claude Code matches to compact");
    // The prompt's images together over the vision budget: the same matchable sentence, then what
    // the counts are.
    ApiError vision_overflow        = overflow;
    vision_overflow.context_length  = infernix::ContextLengthDetails{
         .prompt_tokens = 40'959, .max_context = 32'768, .exact = false, .vision = true};
    const Json vision_response = Json::parse(make_anthropic_error_body(vision_overflow, "req_error"));
    const std::string vision_message = vision_response["error"]["message"].get<std::string>();
    failures += check(vision_response["error"]["type"] == "invalid_request_error" &&
                          vision_message.starts_with("prompt is too long: more than 40959 tokens > 32768 maximum (") &&
                          vision_message.find("vision budget of 32768 tokens") != std::string::npos,
                      "Anthropic vision overflow lost the compaction wording or its images note: " + vision_message);
    return failures;
}

// llama.cpp-compatible `timings` (the Chat Completions semantics): prompt counts net of the cache
// hit and N-1 generation intervals, on the aggregate body and only the terminal message_delta.
int test_timings() {
    const AnthropicResponseIdentity identity =
        make_anthropic_response_identity("req_timings", "claude-local");
    GenerationOutcome outcome                   = sample_outcome();
    outcome.timings.prompt_wall_seconds         = 0.0625;
    outcome.timings.generation_wall_seconds     = 0.125;
    outcome.speculative.drafted_tokens          = 9;
    outcome.speculative.accepted_tokens         = 6;
    const Json timings = Json::parse(make_anthropic_messages_response(identity, outcome))["timings"];
    int failures       = check(
        timings["cache_n"] == 60 && timings["prompt_n"] == 40 && timings["prompt_ms"] == 62.5 &&
            timings["prompt_per_second"] == 640.0 && timings["predicted_n"] == 12 &&
            timings["predicted_ms"] == 125.0 && timings["predicted_per_second"] == 88.0 &&
            timings["draft_n"] == 9 && timings["draft_n_accepted"] == 6,
        "aggregate Anthropic timings use the exact cache split and N-1 generation intervals");

    AnthropicMessagesStream stream(identity, 100);
    // A quiet stream's heartbeat (UE-05) is the protocol's ping, only after message_start and before the stop.
    const bool no_early_ping = stream.ping().empty();
    std::vector<std::string> events{stream.start()};
    const std::string ping = stream.ping();
    // Braced lists evaluate in order: reasoning, then text, then the terminal events.
    for (std::vector<std::string> values :
         {stream.reasoning_delta("thought"), stream.content_delta("answer"), stream.finish(outcome)}) {
        events.insert(events.end(), std::make_move_iterator(values.begin()),
                      std::make_move_iterator(values.end()));
    }
    int timed = 0;
    for (const std::string& wire : events) {
        const Json event = parse_event(wire);
        if (!event.contains("timings")) { continue; }
        ++timed;
        failures += check(event["type"] == "message_delta" && event["timings"]["predicted_n"] == 12,
                          "Anthropic stream timings belong to the terminal message_delta");
    }
    failures += check(timed == 1, "an Anthropic stream carries exactly one timings object");
    failures += check(no_early_ping && ping == "event: ping\ndata: {\"type\":\"ping\"}\n\n" && stream.ping().empty(),
                      "the stream heartbeat is not Anthropic's ping between message_start and the stop");

    outcome = {};
    const Json empty = Json::parse(make_anthropic_messages_response(identity, outcome))["timings"];
    failures += check(empty["prompt_per_second"] == 0.0 && empty["predicted_per_second"] == 0.0 &&
                          !empty.contains("draft_n"),
                      "zero-token Anthropic timings report finite zero rates without draft counts");
    return failures;
}

int test_tool_call_presentation() {
    const AnthropicResponseIdentity identity =
        make_anthropic_response_identity("req_tool", "claude-local");
    GenerationOutcome outcome;
    outcome.text          = "I need one more check.";
    outcome.finish_reason = infernix::FinishReason::StopToken;
    outcome.constraint    = infernix::ConstraintObservation{
           .branch = infernix::ConstraintOutputBranch::Tools, .complete = true, .terminated = true};
    const std::string arguments = R"({"zeta":"last","alpha":{"yankee":2,"bravo":true}})";
    outcome.tool_calls.push_back(infernix::GeneratedToolCall{
        .name           = "Edit",
        .arguments_json = arguments,
    });

    const Json aggregate = Json::parse(make_anthropic_messages_response(identity, outcome));
    int failures =
        check(aggregate.at("stop_reason") == "tool_use" && aggregate.at("content").size() == 2 &&
                  aggregate.at("content").at(0).at("type") == "text" &&
                  aggregate.at("content").at(1).at("type") == "tool_use" &&
                  aggregate.at("content").at(1).at("name") == "Edit" &&
                  aggregate.at("content").at(1).at("input").dump() == arguments &&
                  !aggregate.at("content").at(1).at("input").contains("replace_all"),
              "aggregate Anthropic response changed ordered tool input");

    AnthropicMessagesStream stream(identity, 10);
    std::vector<std::string> events{stream.start()};
    std::vector<std::string> content = stream.content_delta(outcome.text);
    events.insert(events.end(), std::make_move_iterator(content.begin()),
                  std::make_move_iterator(content.end()));
    std::vector<std::string> terminal = stream.finish(outcome);
    events.insert(events.end(), std::make_move_iterator(terminal.begin()),
                  std::make_move_iterator(terminal.end()));

    bool saw_edit_start   = false;
    bool saw_arguments    = false;
    bool saw_tool_stop    = false;
    int constraint_events = 0;
    for (const std::string& wire : events) {
        const Json event = parse_event(wire);
        if (event.contains("constraint")) {
            ++constraint_events;
            failures += check(event["type"] == "message_delta" &&
                                  event["constraint"]["branch"] == "tools" &&
                                  event["constraint"]["terminated"] == true,
                              "Anthropic constraint state must accompany terminal message_delta");
        }
        if (event.at("type") == "content_block_start" &&
            event.at("content_block").at("type") == "tool_use") {
            saw_edit_start = event.at("content_block").at("name") == "Edit";
        } else if (event.at("type") == "content_block_delta" &&
                   event.at("delta").at("type") == "input_json_delta") {
            saw_arguments = event.at("delta").at("partial_json").get<std::string>() == arguments;
        } else if (event.at("type") == "message_delta") {
            saw_tool_stop = event.at("delta").at("stop_reason") == "tool_use";
        }
    }
    failures += check(saw_edit_start && saw_arguments && saw_tool_stop && constraint_events == 1,
                      "Anthropic stream did not terminate the recovered Edit as tool_use");
    outcome.finish_reason          = infernix::FinishReason::OutputLimit;
    outcome.constraint->terminated = false;
    const auto partial = Json::parse(make_anthropic_messages_response(identity, outcome));
    failures += check(partial["stop_reason"] == "max_tokens" && partial["content"].size() == 2 &&
                          partial["constraint"]["complete"] == true &&
                          partial["constraint"]["terminated"] == false,
                      "completed tool before truncation lost its call or stop reason");
    return failures;
}

// A constrained call streams its block as it is generated: the text block closes, the call opens
// (`server_tool_use` for a search tool) when named, its input arrives in `input_json_delta`
// fragments and the block stops when the call completes. finish repeats nothing, and the call's
// wire id is the one it streamed with.
int test_streamed_tool_calls() {
    const AnthropicResponseIdentity identity = make_anthropic_response_identity("req_streamed", "claude-local");
    const std::vector<AnthropicToolSearch> searches{{.name = "tool_search_tool_regex"}};
    AnthropicMessagesStream stream(identity, 10, false, searches);
    std::vector<std::string> events{stream.start()};
    const auto append = [&](std::vector<std::string> values) {
        events.insert(events.end(), std::make_move_iterator(values.begin()), std::make_move_iterator(values.end()));
    };
    append(stream.content_delta("Checking."));
    append(stream.tool_call_delta({.index = 0, .name = "Edit", .arguments = R"({"zeta":)"}));
    {
        // Text of the round in which the call ends (a call after it that turned out to be text) waits for the call's block.
        AnthropicMessagesStream late(identity, 10);
        (void)late.start();
        (void)late.tool_call_delta({.index = 0, .name = "Edit", .arguments = "{"});
        const bool waits  = late.content_delta("<not a call>").empty();
        const auto closes = late.tool_call_delta({.index = 0, .arguments = "}", .complete = true});
        std::vector<std::string> kinds;
        for (const std::string& wire : closes) { kinds.push_back(parse_event(wire).at("type")); }
        if (check(waits && kinds == std::vector<std::string>{"content_block_delta", "content_block_stop", "content_block_start", "content_block_delta"},
                  "text of the round in which a call ends opens its block inside the call's") != 0) {
            return 1;
        }
    }
    append(stream.tool_call_delta({.index = 0, .arguments = R"("last"})", .complete = true}));
    append(stream.tool_call_delta({.index = 1, .name = "tool_search_tool_regex", .arguments = R"({"pattern":"x"})",
                                   .complete = true}));
    GenerationOutcome outcome;
    outcome.text          = "Checking.";
    outcome.finish_reason = infernix::FinishReason::StopToken;
    outcome.tool_calls    = {{.name = "Edit", .arguments_json = R"({"zeta":"last"})"},
                             {.name = "tool_search_tool_regex", .arguments_json = R"({"pattern":"x"})"}};
    const std::vector<ToolCall> calls = stream.identify_calls(outcome);
    AnthropicResponseSegment segment{.outcome = &outcome, .calls = calls, .search_results = {}};
    segment.search_results.resize(calls.size());
    append(stream.finish(segment, outcome, std::nullopt));

    std::vector<std::string> sequence;
    std::string edit_input;
    std::string edit_id;
    std::string search_type;
    for (const std::string& wire : events) {
        const Json event = parse_event(wire);
        const std::string type = event.at("type");
        if (type == "content_block_start") {
            const Json& block = event.at("content_block");
            sequence.push_back("start:" + block.at("type").get<std::string>());
            if (block.at("type") == "tool_use") { edit_id = block.at("id"); }
            if (block.contains("name") && block.at("name") == "tool_search_tool_regex") { search_type = block.at("type"); }
        } else if (type == "content_block_delta" && event.at("delta").at("type") == "input_json_delta") {
            if (event.at("index") == 1) { edit_input += event.at("delta").at("partial_json").get<std::string>(); }
            sequence.push_back("input");
        } else if (type == "content_block_stop") {
            sequence.push_back("stop");
        } else if (type == "message_delta") {
            sequence.push_back(event.at("delta").at("stop_reason").get<std::string>());
        }
    }
    const std::vector<std::string> expected{"start:text", "stop",  "start:tool_use", "input", "input", "stop",
                                            "start:server_tool_use", "input", "stop", "tool_use"};
    int failures = check(sequence == expected && edit_input == R"({"zeta":"last"})" && search_type == "server_tool_use",
                         "a streamed Anthropic call lost its block lifecycle or was repeated at finish");
    failures += check(edit_id.starts_with("toolu_") && calls[0].id == edit_id && calls[1].id.starts_with("srvtoolu_"),
                      "a streamed call's wire id differs from its segment's");

    // A call the output limit cut closes its block before message_delta with what it streamed.
    AnthropicMessagesStream cut(identity, 10);
    (void)cut.start();
    (void)cut.tool_call_delta({.index = 0, .name = "Edit", .arguments = R"({"ze)"});
    GenerationOutcome cut_outcome;
    cut_outcome.finish_reason = infernix::FinishReason::OutputLimit;
    const std::vector<std::string> cut_events = cut.finish(cut_outcome);
    failures += check(cut_events.size() == 3 && parse_event(cut_events[0]).at("type") == "content_block_stop" &&
                          parse_event(cut_events[1]).at("delta").at("stop_reason") == "max_tokens",
                      "a cut streamed call did not close before the terminal message_delta");
    return failures;
}

int test_stream() {
    const AnthropicResponseIdentity identity =
        make_anthropic_response_identity("req_stream", "claude-local");
    AnthropicMessagesStream stream(identity, 100);
    const infernix::GenerationStart warm_start{
        .prompt               = infernix::PromptSummary{.prompt_tokens = 100},
        .reused_prompt_tokens = 60,
    };
    std::vector<std::string> events{stream.start(warm_start)};
    auto append_events = [&](std::vector<std::string> values) {
        events.insert(events.end(), std::make_move_iterator(values.begin()),
                      std::make_move_iterator(values.end()));
    };
    append_events(stream.reasoning_delta("thought"));
    append_events(stream.content_delta("answer"));
    append_events(stream.finish(sample_outcome()));

    std::vector<std::string> types;
    bool saw_signature        = false;
    bool start_usage_is_exact = false;
    Json terminal_usage;
    for (const std::string& value : events) {
        const Json parsed = parse_event(value);
        types.push_back(parsed.at("type").get<std::string>());
        if (parsed.at("type") == "message_start") {
            start_usage_is_exact = parsed["message"]["usage"]["input_tokens"] == 40 &&
                                   parsed["message"]["usage"]["cache_read_input_tokens"] == 60;
        }
        if (parsed.at("type") == "content_block_delta" &&
            parsed["delta"]["type"] == "signature_delta") {
            const std::string signature = parsed["delta"]["signature"].get<std::string>();
            saw_signature               = signature == identity.message_id;
        }
        if (parsed.at("type") == "message_delta") { terminal_usage = parsed.at("usage"); }
    }
    int failures = check(types.front() == "message_start" && types.back() == "message_stop" &&
                             saw_signature && start_usage_is_exact,
                         "Anthropic stream lifecycle/signature/start usage is incomplete");
    const auto signature_position =
        std::find_if(events.begin(), events.end(), [](const auto& value) {
            return value.find("signature_delta") != std::string::npos;
        });
    const auto text_position = std::find_if(events.begin(), events.end(), [](const auto& value) {
        return value.find("text_delta") != std::string::npos;
    });
    failures += check(signature_position < text_position,
                      "Thinking signature was emitted after the text block began");
    const Json aggregate =
        Json::parse(make_anthropic_messages_response(identity, sample_outcome()));
    failures +=
        check(terminal_usage == aggregate.at("usage") && terminal_usage["input_tokens"] == 40 &&
                  terminal_usage["cache_read_input_tokens"] == 60,
              "terminal stream usage did not match aggregate cache usage");

    AnthropicMessagesStream cold_stream(identity, 25);
    (void)cold_stream.start(infernix::GenerationStart{
        .prompt               = infernix::PromptSummary{.prompt_tokens = 25},
        .reused_prompt_tokens = 0,
    });
    GenerationOutcome cold;
    cold.prompt_tokens                         = 25;
    cold.completion_tokens                     = 3;
    const std::vector<std::string> cold_events = cold_stream.finish(cold);
    const Json cold_delta = parse_event(cold_events.at(cold_events.size() - 2U));
    failures += check(cold_delta["usage"]["input_tokens"] == 25 &&
                          cold_delta["usage"]["cache_read_input_tokens"] == 0 &&
                          cold_delta["usage"]["output_tokens"] == 3,
                      "cold terminal stream usage was not cumulative and exact");

    AnthropicMessagesStream pre_admission_error(identity, 25);
    const Json provisional = parse_event(pre_admission_error.start());
    failures += check(provisional["message"]["usage"]["input_tokens"] == 25 &&
                          provisional["message"]["usage"]["cache_read_input_tokens"].is_null(),
                      "pre-admission stream error prefix fabricated cache usage");
    return failures;
}

struct CacheAccounting {
    int prompt;
    int reused;
    std::optional<std::uint32_t> created;
    const char* what;
};

GenerationOutcome accounted_outcome(const CacheAccounting& value) {
    GenerationOutcome outcome           = sample_outcome();
    outcome.prompt_tokens               = value.prompt;
    outcome.reused_prompt_tokens        = static_cast<std::uint32_t>(value.reused);
    outcome.cache_created_prompt_tokens = value.created;
    return outcome;
}

// The stream of a whole answer: Engine start, Thinking, text, and the terminal events.
std::vector<std::string> stream_answer(AnthropicMessagesStream& stream,
                                       const infernix::GenerationStart& start,
                                       const GenerationOutcome& outcome) {
    std::vector<std::string> events{stream.start(start)};
    for (std::vector<std::string> values : {stream.reasoning_delta("thought"),
                                            stream.content_delta("answer"), stream.finish(outcome)}) {
        events.insert(events.end(), std::make_move_iterator(values.begin()),
                      std::make_move_iterator(values.end()));
    }
    return events;
}

Json first_event(const std::vector<std::string>& events, const char* type) {
    for (const std::string& wire : events) {
        const Json parsed = parse_event(wire);
        if (parsed.at("type") == type) { return parsed; }
    }
    return Json();
}

// --claude-code-usage-compat: an affected Claude Code keeps the positive input_tokens it saw in
// message_start after the terminal message_delta corrects that field to 0 (anthropics/claude-code
// #103901), and then counts a prompt the request wrote into the prefix cache twice. The switch makes
// only the start's input_tokens a provisional 0. Everything else has to stay exactly as it was: the
// start's cache-read split is already exact, creation is still unknown there, and the terminal usage
// is the Engine's accounting for the same outcome, byte for byte.
int test_claude_code_usage_compat_stream() {
    const AnthropicResponseIdentity identity =
        make_anthropic_response_identity("req_compat", "claude-local");
    int failures = 0;
    for (const CacheAccounting& value :
         {CacheAccounting{31959, 0, std::uint32_t{31959}, "cold, fully captured"},
          CacheAccounting{32202, 32127, std::uint32_t{75}, "warm, 75 created"},
          CacheAccounting{31959, 0, std::uint32_t{12000}, "partly captured"},
          CacheAccounting{31959, 0, std::uint32_t{0}, "cache on, nothing captured"},
          CacheAccounting{31959, 0, std::nullopt, "no prefix cache"},
          CacheAccounting{31959, 31959, std::uint32_t{0}, "fully reused"},
          CacheAccounting{0, 0, std::uint32_t{0}, "empty prompt"}}) {
        const std::string label = std::string(" [") + value.what + "]";
        const GenerationOutcome outcome = accounted_outcome(value);
        const infernix::GenerationStart start{
            .prompt = infernix::PromptSummary{
                          .prompt_tokens = static_cast<std::uint32_t>(value.prompt)},
            .reused_prompt_tokens = static_cast<std::uint32_t>(value.reused)};

        AnthropicMessagesStream plain(identity, value.prompt);
        AnthropicMessagesStream compat(identity, value.prompt, false, {}, true);
        const std::vector<std::string> plain_events  = stream_answer(plain, start, outcome);
        const std::vector<std::string> compat_events = stream_answer(compat, start, outcome);

        const Json plain_message  = first_event(plain_events, "message_start").at("message");
        const Json compat_message = first_event(compat_events, "message_start").at("message");
        const Json plain_usage    = plain_message.at("usage");
        const Json compat_usage   = compat_message.at("usage");
        const Json plain_final    = first_event(plain_events, "message_delta").at("usage");
        const Json compat_final   = first_event(compat_events, "message_delta").at("usage");
        const Json aggregate =
            Json::parse(make_anthropic_messages_response(identity, outcome)).at("usage");

        // The event sequence is the protocol's, and only message_start's one field differs.
        failures += check(parse_event(plain_events.front()).at("type") == "message_start" &&
                              parse_event(compat_events.front()).at("type") == "message_start" &&
                              parse_event(plain_events.back()).at("type") == "message_stop" &&
                              parse_event(compat_events.back()).at("type") == "message_stop" &&
                              plain_events.size() == compat_events.size(),
                          ("the compat stream changed the event sequence" + label).c_str());
        bool only_start_differs = true;
        for (std::size_t i = 1; i < plain_events.size(); ++i) {
            only_start_differs = only_start_differs && plain_events[i] == compat_events[i];
        }
        Json as_plain = compat_message;
        as_plain["usage"]["input_tokens"] = plain_usage.at("input_tokens");
        failures += check(only_start_differs && as_plain == plain_message,
                          ("a field besides message_start input_tokens changed" + label).c_str());

        failures += check(plain_usage.at("input_tokens") == value.prompt - value.reused &&
                              plain_usage.at("cache_read_input_tokens") == value.reused &&
                              plain_usage.at("cache_creation_input_tokens").is_null() &&
                              plain_usage.at("output_tokens") == 0 &&
                              compat_usage.at("input_tokens") == 0 &&
                              compat_usage.at("cache_read_input_tokens") == value.reused &&
                              compat_usage.at("cache_creation_input_tokens").is_null() &&
                              compat_usage.at("output_tokens") == 0,
                          ("the start usage is not the exact split without, a provisional 0 with "
                           "the compat mode" +
                           label)
                              .c_str());

        // Terminal accounting: unchanged, and the non-streaming response's own usage for this
        // outcome. The three input fields sum to the prompt, a null creation counting as 0.
        const int created =
            plain_final.at("cache_creation_input_tokens").is_null()
                ? 0
                : plain_final.at("cache_creation_input_tokens").get<int>();
        failures += check(compat_final == plain_final && plain_final == aggregate &&
                              plain_final.at("input_tokens").get<int>() + created +
                                      plain_final.at("cache_read_input_tokens").get<int>() ==
                                  value.prompt,
                          ("the terminal usage changed, left the aggregate, or no longer sums to "
                           "the prompt" +
                           label)
                              .c_str());
    }

    // An error before Engine admission still starts the message (so the error event has a valid
    // prefix) and still reports the error itself; the compat mode only withholds the count there too.
    ApiError unavailable;
    unavailable.status  = 503;
    unavailable.message = "no execution lane";
    AnthropicMessagesStream plain_error(identity, 25);
    AnthropicMessagesStream compat_error(identity, 25, false, {}, true);
    const Json plain_prefix  = parse_event(plain_error.start());
    const Json compat_prefix = parse_event(compat_error.start());
    failures +=
        check(plain_prefix["message"]["usage"]["input_tokens"] == 25 &&
                  plain_prefix["message"]["usage"]["cache_read_input_tokens"].is_null() &&
                  compat_prefix["message"]["usage"]["input_tokens"] == 0 &&
                  compat_prefix["message"]["usage"]["cache_read_input_tokens"].is_null() &&
                  compat_prefix["message"]["usage"]["cache_creation_input_tokens"].is_null(),
              "the compat pre-admission prefix claimed a cache split it cannot know");
    const std::string plain_wire  = plain_error.error(unavailable);
    const std::string compat_wire = compat_error.error(unavailable);
    failures += check(compat_wire == plain_wire && parse_event(compat_wire).at("type") == "error",
                      "the compat error path stopped reporting the error itself");
    return failures;
}

int test_constrained_decoding() {
    int failures = 0;
    auto body    = base_request();
    for (const auto& value : {Json{{"choice", {"yes", "no"}}}, Json{{"regex", "[a-z]+"}}}) {
        body["structured_outputs"] = value;
        const auto request         = parse(body).generation;
        const auto constraint =
            to_request_options(request, {}, semantics(request), true).constraint;
        failures += check(constraint == (value.contains("choice")
                                             ? infernix::OutputConstraint::choice({"yes", "no"})
                                             : infernix::OutputConstraint::regex("[a-z]+")),
                          "Anthropic choice/regex lost in Engine translation");
    }
    body["structured_outputs"] = Json{{"grammar", "root ::= \"yes\""}};
    const auto request         = parse(body);
    failures +=
        check(to_request_options(request.generation, {}, semantics(request.generation), true)
                      .constraint->source == "root ::= \"yes\"",
              "Anthropic GBNF extension was lost in Engine translation");
    body["tools"] = Json::array({ordinary_tool()});
    failures += check(api_param([&] { (void)parse(body); }) == "structured_outputs.grammar",
                      "grammar admitted active tools");
    body["tool_choice"] = Json{{"type", "none"}};
    failures += check(parse(body).generation.constraint->source == "root ::= \"yes\"",
                      "inactive tools blocked grammar");
    body["stop_sequences"] = Json::array({"yes"});
    failures += check(api_param([&] { (void)parse(body); }) == "structured_outputs.grammar",
                      "grammar admitted custom stop sequences");
    body = base_request();
    body["output_config"] =
        Json{{"format", {{"type", "json_schema"}, {"schema", {{"type", "object"}}}}}};
    const auto schema_request = parse(body).generation;
    failures += check(schema_request.constraint->kind == infernix::OutputConstraintKind::JsonSchema &&
                          schema_request.constraint_param == "output_config.format.schema",
                      "Anthropic JSON schema source lost");
    body["tools"] = Json::array({Json{{"name", "lookup"}, {"input_schema", {{"type", "object"}}}}});
    const auto combined = parse(body).generation;
    failures += check(combined.constraint && combined.uses_tools() &&
                          combined.tools[0].schema_param == "tools/0/input_schema",
                      "Anthropic JSON/tool composition or diagnostic origin lost");
    body["structured_outputs"] = Json{{"grammar", "root ::= \"x\""}};
    failures += check(api_param([&] { (void)parse(body); }) == "structured_outputs.grammar",
                      "Anthropic conflicting output formats accepted");
    return failures;
}

// Every remainder class of the Base64 codec, plus multi-byte UTF-8 and control bytes.
int test_hidden_reasoning_signature() {
    int failures = 0;
    for (const std::string reasoning :
         {std::string(), std::string("a"), std::string("ab"), std::string("abc"),
          std::string("abcd"),
          std::string("na\xC3\xAFve \xE2\x80\x94 \xE6\x80\x9D\xE8\x80\x83\n\t\"quoted\"") +
              std::string(1, '\0') + "nul"}) {
        const std::string signature = encode_thinking_signature(reasoning);
        failures += check(decode_thinking_signature(signature) == reasoning,
                          "hidden-reasoning signature did not round-trip");
    }
    // RFC 4648 test vectors pin the alphabet and padding independently of the decoder.
    failures += check(encode_thinking_signature("foobar") == "ninfer-reasoning.v1:Zm9vYmFy" &&
                          encode_thinking_signature("fooba") == "ninfer-reasoning.v1:Zm9vYmE=" &&
                          encode_thinking_signature("foob") == "ninfer-reasoning.v1:Zm9vYg==",
                      "hidden-reasoning signature is not standard Base64");
    failures +=
        check(!decode_thinking_signature("msg_0123456789abcdef") &&
                  !decode_thinking_signature("") && !decode_thinking_signature("EuYBCkQIARgCKkD"),
              "a foreign signature was interpreted as hidden reasoning");
    for (const char* malformed :
         {"ninfer-reasoning.v1:Zm9", "ninfer-reasoning.v1:Zm9v!mFy", "ninfer-reasoning.v1:Zg=A",
          "ninfer-reasoning.v1:=m9v", "ninfer-reasoning.v1:Zm9vYg==Zm9v",
          // Bytes FF FE FD: Base64 that is well formed, carrying reasoning that is not UTF-8 (audit 2026-11-17 SV-10).
          "ninfer-reasoning.v1://79"}) {
        bool threw = false;
        try {
            (void)decode_thinking_signature(malformed);
        } catch (const std::invalid_argument&) { threw = true; }
        failures += check(threw, std::string("malformed signature was accepted: ") + malformed);
    }
    return failures;
}

// A model that thinks in several blocks (Inkling 2) streams thinking, text, thinking, text: the late thinking closes
// the text block and opens a new thinking block (index 2), and the text after it a new text block (index 3); every
// delta lands in an open block. With hidden thinking each block's signature carries its own text, so the message sent
// back restores the turn's reasoning once ("first" + "second"), not with the first block's text twice.
int test_late_thinking_stream() {
    int failures = 0;
    for (const bool hidden : {false, true}) {
        const AnthropicResponseIdentity identity = make_anthropic_response_identity("req_late", "claude-local");
        AnthropicMessagesStream stream(identity, 100, hidden);
        std::vector<std::string> events{stream.start()};
        const auto append = [&](std::vector<std::string> values) {
            events.insert(events.end(), std::make_move_iterator(values.begin()), std::make_move_iterator(values.end()));
        };
        GenerationOutcome outcome = sample_outcome();
        outcome.reasoning         = "firstsecond";
        outcome.text              = "AB";
        try {
            append(stream.reasoning_delta("first"));
            append(stream.content_delta("A"));
            append(stream.reasoning_delta("second"));
            append(stream.content_delta("B"));
            append(stream.finish(outcome));
        } catch (const std::exception& error) {
            failures += check(false, std::string("late thinking: the stream threw: ") + error.what());
            continue;
        }
        std::vector<std::string> block_types;
        std::set<int> open;
        std::vector<Json> returned;
        std::map<int, std::string> thinking_text, signatures, texts;
        for (const std::string& wire : events) {
            const Json parsed = parse_event(wire);
            const std::string type = parsed.at("type").get<std::string>();
            if (type == "content_block_start") {
                const int index = parsed.at("index").get<int>();
                failures += check(index == static_cast<int>(block_types.size()), "late thinking: blocks start in order");
                block_types.push_back(parsed["content_block"]["type"].get<std::string>());
                open.insert(index);
            } else if (type == "content_block_delta") {
                const int index = parsed.at("index").get<int>();
                failures += check(open.contains(index), "late thinking: a delta for a block that is not open");
                const Json& delta = parsed["delta"];
                if (delta["type"] == "thinking_delta") { thinking_text[index] += delta["thinking"].get<std::string>(); }
                if (delta["type"] == "signature_delta") { signatures[index] = delta["signature"].get<std::string>(); }
                if (delta["type"] == "text_delta") { texts[index] += delta["text"].get<std::string>(); }
            } else if (type == "content_block_stop") {
                open.erase(parsed.at("index").get<int>());
            }
        }
        failures += check(block_types == std::vector<std::string>{"thinking", "text", "thinking", "text"} && open.empty(),
                          "late thinking: blocks are thinking, text, thinking, text, all closed");
        failures += check(texts[1] == "A" && texts[3] == "B", "late thinking: each text block holds its own text");
        if (!hidden) {
            failures += check(thinking_text[0] == "first" && thinking_text[2] == "second",
                              "late thinking: each thinking block holds its own text");
            continue;
        }
        failures += check(thinking_text.empty() && decode_thinking_signature(signatures[0]) == "first" &&
                              decode_thinking_signature(signatures[2]) == "second",
                          "late thinking: each hidden block's signature carries its own text");
        Json body        = base_request();
        body["thinking"] = Json{{"type", "adaptive"}, {"display", "omitted"}};
        Json content     = Json::array();
        content.push_back(Json{{"type", "thinking"}, {"thinking", ""}, {"signature", signatures[0]}});
        content.push_back(Json{{"type", "text"}, {"text", "A"}});
        content.push_back(Json{{"type", "thinking"}, {"thinking", ""}, {"signature", signatures[2]}});
        content.push_back(Json{{"type", "text"}, {"text", "B"}});
        body["messages"].push_back(Json{{"role", "assistant"}, {"content", content}});
        body["messages"].push_back(Json{{"role", "user"}, {"content", "next"}});
        const AnthropicMessagesRequest request = parse(body);
        const auto assistant = std::ranges::find_if(request.generation.messages, [](const ChatTurn& turn) {
            return turn.role == infernix::ChatRole::Assistant;
        });
        failures += check(assistant != request.generation.messages.end() &&
                              assistant->reasoning_content == "firstsecond",
                          "late thinking: the message sent back restores the turn's reasoning once");
    }
    return failures;
}

int test_hidden_reasoning_round_trip() {
    const AnthropicResponseIdentity identity =
        make_anthropic_response_identity("req_hidden", "claude-local");
    const GenerationOutcome outcome = sample_outcome();

    const Json aggregate =
        Json::parse(make_anthropic_messages_response(identity, outcome, /*hide_thinking=*/true));
    const Json& block = aggregate["content"][0];
    int failures = check(block["type"] == "thinking" && block["thinking"] == "" &&
                             decode_thinking_signature(block["signature"].get<std::string>()) ==
                                 outcome.reasoning &&
                             aggregate["content"][1]["text"] == "answer",
                         "aggregate hidden Thinking leaked text or lost its signature");

    AnthropicMessagesStream stream(identity, 100, /*hide_thinking=*/true);
    std::vector<std::string> events{stream.start()};
    const auto append = [&](std::vector<std::string> values) {
        events.insert(events.end(), std::make_move_iterator(values.begin()),
                      std::make_move_iterator(values.end()));
    };
    append(stream.reasoning_delta("tho"));
    append(stream.reasoning_delta("ught"));
    append(stream.content_delta("answer"));
    append(stream.finish(outcome));
    bool saw_thinking_delta = false;
    std::optional<std::string> streamed;
    for (const std::string& wire : events) {
        const Json parsed = parse_event(wire);
        if (parsed.at("type") != "content_block_delta") { continue; }
        if (parsed["delta"]["type"] == "thinking_delta") { saw_thinking_delta = true; }
        if (parsed["delta"]["type"] == "signature_delta") {
            streamed = decode_thinking_signature(parsed["delta"]["signature"].get<std::string>());
        }
    }
    failures += check(!saw_thinking_delta && streamed == outcome.reasoning,
                      "streamed hidden Thinking leaked text or lost its signature");

    // The client returns the block it received; lowering restores the reasoning from it.
    Json body        = base_request();
    body["thinking"] = Json{{"type", "adaptive"}, {"display", "omitted"}};
    body["messages"].push_back(
        Json{{"role", "assistant"},
             {"content", Json::array({block, Json{{"type", "text"}, {"text", "answer"}}})}});
    body["messages"].push_back(Json{{"role", "user"}, {"content", "next"}});
    const auto assistant_reasoning = [](const GenerationRequest& request) {
        const auto assistant = std::ranges::find_if(request.messages, [](const ChatTurn& turn) {
            return turn.role == infernix::ChatRole::Assistant;
        });
        return assistant == request.messages.end() ? std::optional<std::string>()
                                                   : assistant->reasoning_content;
    };
    failures += check(assistant_reasoning(parse(body).generation) == outcome.reasoning,
                      "hidden reasoning was not restored from the returned block");

    // Visible text wins, a foreign signature stays metadata, a corrupt Infernix one is a 400.
    body["messages"][1]["content"][0] =
        Json{{"type", "thinking"}, {"thinking", "visible"}, {"signature", block["signature"]}};
    failures += check(assistant_reasoning(parse(body).generation) == "visible",
                      "visible Thinking text lost to its signature");
    body["messages"][1]["content"][0] =
        Json{{"type", "thinking"}, {"thinking", ""}, {"signature", "EuYBCkQIARgCKkD"}};
    failures += check(assistant_reasoning(parse(body).generation) == std::string(),
                      "a foreign signature produced reasoning");
    body["messages"][1]["content"][0] =
        Json{{"type", "thinking"}, {"thinking", ""}, {"signature", "ninfer-reasoning.v1:Zm9"}};
    failures += check(api_code([&] { (void)parse(body); }) == "invalid_thinking_signature",
                      "a corrupt hidden-reasoning signature was accepted");
    return failures;
}

// Deferred tools (defer_loading) and tool search.

Json deferred_tool(std::string name, std::string description) {
    return Json{{"name", std::move(name)},
                {"description", std::move(description)},
                {"input_schema",
                 Json{{"type", "object"},
                      {"properties",
                       Json{{"city", Json{{"type", "string"}, {"description", "City name"}}}}}}},
                {"defer_loading", true}};
}

Json regex_search_tool() {
    return Json{{"type", "tool_search_tool_regex_20251119"}, {"name", "tool_search_tool_regex"}};
}

std::string message_text(const infernix::ChatMessage& message) {
    std::string text;
    for (const infernix::MessagePart& part : message.parts) { text += part.text; }
    return text;
}

// Whether the first `count` messages of two prompts render the same: same roles, text, reasoning
// and calls. The Engine renders a PromptInput from these and the tool declarations alone.
bool same_messages(const infernix::PromptInput& left, const infernix::PromptInput& right,
                   std::size_t count) {
    if (left.messages.size() < count || right.messages.size() < count) { return false; }
    for (std::size_t index = 0; index < count; ++index) {
        const infernix::ChatMessage& a = left.messages[index];
        const infernix::ChatMessage& b = right.messages[index];
        if (a.role != b.role || message_text(a) != message_text(b) ||
            a.parts.size() != b.parts.size() || a.reasoning_content != b.reasoning_content ||
            a.tool_calls.size() != b.tool_calls.size()) {
            return false;
        }
        for (std::size_t call = 0; call < a.tool_calls.size(); ++call) {
            if (a.tool_calls[call].name != b.tool_calls[call].name ||
                a.tool_calls[call].arguments_json != b.tool_calls[call].arguments_json) {
                return false;
            }
        }
    }
    return true;
}

int test_deferred_tool_declarations() {
    Json listed     = base_request();
    listed["tools"] = Json::array({ordinary_tool(), regex_search_tool()});
    Json deferred   = listed;
    deferred["tools"].push_back(deferred_tool("get_forecast", "Weather forecast for a city"));

    const AnthropicMessagesRequest with    = parse(deferred);
    const infernix::PromptInput without_prompt = prompt(parse(listed).generation);
    const infernix::PromptInput with_prompt    = prompt(with.generation);
    int failures = check(with_prompt.options.tool_jsons == without_prompt.options.tool_jsons &&
                             same_messages(with_prompt, without_prompt, 1) &&
                             without_prompt.options.deferred_tool_jsons.empty() &&
                             with_prompt.options.deferred_tool_jsons.size() == 1 &&
                             Json::parse(with_prompt.options.deferred_tool_jsons[0])["function"]
                                     ["name"] == "get_forecast",
                         "a deferred tool changed the prompt or missed the output contract");
    const Json search = Json::parse(with_prompt.options.tool_jsons.at(1));
    failures += check(search["function"]["name"] == "tool_search_tool_regex" &&
                          search["function"]["parameters"]["required"] == Json::array({"pattern"}) &&
                          with.tool_searches.size() == 1 &&
                          with.tool_searches[0].name == "tool_search_tool_regex" &&
                          with.tool_searches[0].variant == AnthropicToolSearchVariant::Regex,
                      "the regex tool search tool was not declared as a listed function");
    failures += check(tool_declaration_params(with.generation) ==
                          std::vector<std::string>{"tools/0/input_schema", "tools/1/input_schema",
                                                   "tools/2/input_schema"},
                      "Engine tool-schema errors no longer map to their request tools");
    // A server search declares every deferred tool, so its name set stays closed; a deferred tool
    // without one (Claude Code's DeferredToolPlaceholder for its MCP tools, which its system
    // reminder lists by name only, SY-05) opens it for calls to undeclared names.
    Json claude_code     = base_request();
    claude_code["tools"] = Json::array({ordinary_tool(), deferred_tool("DeferredToolPlaceholder", "Placeholder")});
    failures += check(with_prompt.options.open_tool_names == false && !without_prompt.options.open_tool_names &&
                          prompt(parse(claude_code).generation).options.open_tool_names,
                      "open tool names do not follow a client-side deferral");

    Json none           = deferred;
    none["tool_choice"] = Json{{"type", "none"}};
    const infernix::PromptInput none_prompt = prompt(parse(none).generation);
    failures += check(none_prompt.options.tool_jsons == without_prompt.options.tool_jsons &&
                          none_prompt.options.deferred_tool_jsons.size() == 1,
                      "tool_choice:none changed which tools the prompt lists");

    Json bm25     = base_request();
    bm25["tools"] = Json::array({ordinary_tool(), Json{{"type", "tool_search_tool_bm25_20251119"}},
                                 deferred_tool("get_forecast", "Weather forecast")});
    const AnthropicMessagesRequest bm25_request = parse(bm25);
    failures += check(bm25_request.tool_searches.size() == 1 &&
                          bm25_request.tool_searches[0].name == "tool_search_tool_bm25" &&
                          bm25_request.tool_searches[0].variant == AnthropicToolSearchVariant::Bm25,
                      "the BM25 tool search tool was not declared");

    Json all     = base_request();
    all["tools"] = Json::array({deferred_tool("a", "A"), deferred_tool("b", "B")});
    failures += check(api_code([&] { (void)parse(all); }) == "all_tools_deferred",
                      "a request with every tool deferred was accepted");
    Json search_deferred                      = deferred;
    search_deferred["tools"][1]["defer_loading"] = true;
    failures += check(api_code([&] { (void)parse(search_deferred); }) == "invalid_deferred_tool",
                      "a deferred tool search tool was accepted");
    Json cached                     = deferred;
    cached["tools"][2]["cache_control"] = Json{{"type", "ephemeral"}};
    failures += check(api_code([&] { (void)parse(cached); }) == "invalid_cache_control",
                      "a deferred tool with a cache breakpoint was accepted");
    Json renamed               = listed;
    renamed["tools"][1]["name"] = "search";
    failures += check(api_param([&] { (void)parse(renamed); }) == "tools",
                      "a tool search tool with another name was accepted");
    Json duplicate = listed;
    duplicate["tools"].push_back(Json{{"name", "tool_search_tool_regex"},
                                      {"input_schema", Json{{"type", "object"}}}});
    failures += check(api_param([&] { (void)parse(duplicate); }) == "tools",
                      "a user tool shadowing the search tool name was accepted");
    Json named           = deferred;
    named["tool_choice"] = Json{{"type", "tool"}, {"name", "get_forecast"}};
    failures += check(parse(named).generation.tool_choice.allowed_names ==
                          std::vector<std::string>{"get_forecast"},
                      "a named choice of a deferred tool was refused");
    return failures;
}

int test_client_tool_references() {
    Json body     = base_request();
    body["tools"] = Json::array({Json{{"name", "find_tools"},
                                      {"description", "Find tools by keyword"},
                                      {"input_schema", Json{{"type", "object"}}}},
                                 deferred_tool("get_forecast", "Weather forecast for a city")});
    body["messages"] = Json::array(
        {Json{{"role", "user"}, {"content", "Forecast for Paris?"}},
         Json{{"role", "assistant"},
              {"content", Json::array({tool_use("toolu_find", "find_tools")})}},
         Json{{"role", "user"},
              {"content",
               Json::array({Json{{"type", "tool_result"},
                                 {"tool_use_id", "toolu_find"},
                                 {"content",
                                  Json::array({Json{{"type", "text"}, {"text", "Found one."}},
                                               Json{{"type", "tool_reference"},
                                                    {"tool_name", "get_forecast"}},
                                               Json{{"type", "tool_reference"},
                                                    {"tool_name", "get_forecast"}}})}}})}}});
    const GenerationRequest request = parse(body).generation;
    int failures = check(request.messages.size() == 3 &&
                             request.messages[2].role == infernix::ChatRole::Tool &&
                             request.messages[2].content.size() == 1 &&
                             request.messages[2].content[0].text == "Found one." &&
                             request.messages[2].loaded_tools.size() == 1 &&
                             request.messages[2].loaded_tools[0].name == "get_forecast",
                         "tool_reference blocks did not load their tool once into the result");
    // The definition reaches the model's frontend as a LoadedTools part after the result's text (each model words it:
    // Qwen in its tool section's wording, Inkling 2 in its declaration form).
    const infernix::PromptInput translated = prompt(request);
    const auto loaded_part = [](const infernix::MessagePart& part) {
        return part.kind == infernix::MessagePartKind::LoadedTools && part.tool_jsons.size() == 1 &&
               part.tool_jsons[0].find("\"get_forecast\"") != std::string::npos &&
               part.tool_jsons[0].find("City name") != std::string::npos;
    };
    failures += check(translated.messages[2].parts.size() == 2 &&
                          translated.messages[2].parts[0].text == "Found one." &&
                          loaded_part(translated.messages[2].parts[1]),
                      "a loaded definition did not follow the tool result as a LoadedTools part");

    body["messages"][2]["content"][0]["content"] = Json::array(
        {Json{{"type", "tool_reference"}, {"tool_name", "get_forecast"}}});
    const infernix::PromptInput only_reference = prompt(parse(body).generation);
    failures += check(only_reference.messages[2].parts.size() == 1 && loaded_part(only_reference.messages[2].parts[0]),
                      "a reference-only result rendered an empty part beside its definition");

    body["messages"][2]["content"][0]["content"][0]["tool_name"] = "missing_tool";
    failures += check(api_code([&] { (void)parse(body); }) == "tool_reference_not_found",
                      "a reference to an undeclared tool was accepted");
    body["messages"][2]["content"] =
        Json::array({tool_result("toolu_find", "none"),
                     Json{{"type", "tool_reference"}, {"tool_name", "get_forecast"}}});
    failures += check(api_code([&] { (void)parse(body); }) == "content_block_not_supported",
                      "a tool_reference outside a tool_result was accepted");
    return failures;
}

// Anthropic mid-conversation system messages that change tools (tool_addition / tool_removal): the shape Claude Code
// 2.1.325 sends for claude.ai connector tools (Strata #5952: an inline tool_definition of a name not in `tools`,
// cache_control on the block), references, removals, redefinitions, and their effect on the output contract.
int test_mid_conversation_tool_changes() {
    int failures         = 0;
    const Json docs_tool = Json{{"name", "mcp__claude_ai_Docs__batch"},
                                {"description", "Batch edits"},
                                {"input_schema", Json{{"type", "object"}, {"properties", Json::object()}}}};
    const auto conversation = [](Json system_content) {
        return Json::array({Json{{"role", "user"}, {"content", "hi"}},
                            Json{{"role", "system"}, {"content", std::move(system_content)}},
                            Json{{"role", "assistant"}, {"content", "Ready."}},
                            Json{{"role", "user"}, {"content", "use the batch tool"}}});
    };
    const auto inline_addition = [&](Json definition) {
        return Json{{"type", "tool_addition"},
                    {"tool", Json{{"type", "tool_definition"}, {"definition", std::move(definition)}}},
                    {"cache_control", Json{{"type", "ephemeral"}, {"ttl", "1h"}}}};
    };
    const auto reference = [](const char* type, std::string name) {
        return Json{{"type", type}, {"tool", Json{{"type", "tool_reference"}, {"name", std::move(name)}}}};
    };

    // 1. An inline definition of a new name: shown where the message stands, contract-only, cached after it.
    Json body        = base_request();
    body["tools"]    = Json::array({ordinary_tool()});
    body["messages"] = conversation(Json::array({inline_addition(docs_tool)}));
    const std::string docs_name = "mcp__claude_ai_Docs__batch";
    GenerationRequest request   = parse(body).generation;
    const auto added = std::find_if(request.tools.begin(), request.tools.end(),
                                    [&](const ToolDefinition& tool) { return tool.name == docs_name; });
    failures += check(added != request.tools.end() && added->deferred && added->shown_in_messages &&
                          request.tool_contract_changes.empty(),
                      "an inline tool_addition was not declared as a contract-only tool");
    failures += check(request.messages.size() == 4 && request.messages[1].role == infernix::ChatRole::System &&
                          request.messages[1].loaded_tools.size() == 1 &&
                          request.messages[1].loaded_tools[0].name == docs_name &&
                          request.messages[1].cache_boundary_after.has_value(),
                      "an inline tool_addition was not shown where its system message stands");
    infernix::PromptInput translated = prompt(request);
    failures += check(translated.options.tool_jsons.size() == 1 && translated.options.deferred_tool_jsons.size() == 1 &&
                          translated.options.deferred_tool_jsons[0].find("mcp__claude_ai_Docs__batch") !=
                              std::string::npos &&
                          translated.options.withdrawn_tool_names.empty(),
                      "an inline tool changed the tool section or missed the output contract");
    const auto counted = parse_anthropic_count_tokens_request(body, limits()).generation;
    failures += check(counted.messages.size() == request.messages.size() && counted.tools.size() == request.tools.size(),
                      "count_tokens lowered a tool_addition differently");
    // Every top-level tool may be deferred when the messages add tools. The templates give the call format only in
    // the tool section, so with no tool listed the shown tools are listed there instead of in their message.
    Json all_deferred     = body;
    all_deferred["tools"] = Json::array({deferred_tool("get_forecast", "Weather forecast")});
    const GenerationRequest promoted = parse(all_deferred).generation;
    const infernix::PromptInput promoted_prompt = prompt(promoted);
    failures += check(promoted_prompt.options.tool_jsons.size() == 1 &&
                          promoted_prompt.options.tool_jsons[0].find(docs_name) != std::string::npos &&
                          promoted_prompt.options.deferred_tool_jsons.size() == 1 && promoted.messages.size() == 3 &&
                          std::none_of(promoted.messages.begin(), promoted.messages.end(),
                                       [](const ChatTurn& turn) { return !turn.loaded_tools.empty(); }),
                      "with no listed tool, an added tool was not listed in the tool section");
    // ... and a declared deferred tool the history redefines is listed as its newer definition.
    Json redefined_deferred = all_deferred;
    Json newer              = deferred_tool("get_forecast", "Weather forecast");
    newer.erase("defer_loading");
    newer["input_schema"]["properties"]["units"] = Json{{"type", "string"}};
    redefined_deferred["messages"] = conversation(Json::array({inline_addition(newer)}));
    const GenerationRequest redefined_request    = parse(redefined_deferred).generation;
    const infernix::PromptInput redefined_prompt = prompt(redefined_request);
    failures += check(redefined_prompt.options.tool_jsons.size() == 1 &&
                          redefined_prompt.options.tool_jsons[0].find("units") != std::string::npos &&
                          redefined_prompt.options.deferred_tool_jsons.empty() &&
                          redefined_prompt.options.withdrawn_tool_names.empty() &&
                          redefined_request.tool_contract_changes.empty(),
                      "a promoted redefinition listed the older definition");
    // DR-195: with no listed tool, a tool redefined after a call keeps its earlier version where it was in force: only
    // the copy of the listed (final) version gives way to the tool section.
    {
        const auto weather = [](const char* parameter) {
            return Json{{"name", "get_weather"},
                        {"description", "Weather"},
                        {"input_schema", Json{{"type", "object"},
                                              {"properties", Json{{parameter, Json{{"type", "string"}}}}}}}};
        };
        Json versions      = all_deferred;
        versions["messages"] = Json::array(
            {Json{{"role", "user"}, {"content", "Weather in Paris?"}},
             Json{{"role", "system"}, {"content", Json::array({inline_addition(weather("city"))})}},
             Json{{"role", "assistant"},
                  {"content", Json::array({Json{{"type", "tool_use"}, {"id", "toolu_w1"}, {"name", "get_weather"},
                                                {"input", Json{{"city", "Paris"}}}}})}},
             Json{{"role", "user"},
                  {"content", Json::array({Json{{"type", "tool_result"}, {"tool_use_id", "toolu_w1"}, {"content", "sun"}},
                                           Json{{"type", "text"}, {"text", "And SW1A?"}}})}},
             Json{{"role", "system"}, {"content", Json::array({inline_addition(weather("postcode"))})}}});
        GenerationRequest parsed;
        try {
            parsed = parse(versions).generation;
        } catch (const std::exception& error) {
            std::cerr << "DR-195 case threw: " << error.what() << "\n";
            return failures + 1;
        }
        const auto listed_weather = std::find_if(parsed.tools.begin(), parsed.tools.end(),
                                                 [](const ToolDefinition& tool) { return tool.name == "get_weather"; });
        failures += check(listed_weather != parsed.tools.end() && !listed_weather->deferred &&
                              listed_weather->input_schema_json.find("postcode") != std::string::npos,
                          "the redefined tool was not listed as its final version");
        bool earlier_kept = false;
        bool final_copied = false;
        for (const ChatTurn& turn : parsed.messages) {
            for (const ToolDefinition& loaded : turn.loaded_tools) {
                earlier_kept = earlier_kept || loaded.input_schema_json.find("city") != std::string::npos;
                final_copied = final_copied || loaded.input_schema_json.find("postcode") != std::string::npos;
            }
        }
        failures += check(earlier_kept && !final_copied,
                          "the earlier version in force at the historical call was dropped, or the listed one kept a copy");
    }
    Json no_tools = body;
    no_tools.erase("tools");
    failures += check(prompt(parse(no_tools).generation).options.tool_jsons.size() == 1,
                      "a request whose only tool is added in the messages has no tool section");
    // The added tool called later in the history, and the conversation going on.
    Json called        = body;
    called["messages"] = Json::array(
        {Json{{"role", "user"}, {"content", "hi"}},
         Json{{"role", "system"}, {"content", Json::array({inline_addition(docs_tool)})}},
         Json{{"role", "assistant"},
              {"content", Json::array({Json{{"type", "tool_use"}, {"id", "toolu_docs"}, {"name", docs_name},
                                            {"input", Json::object()}}})}},
         Json{{"role", "user"},
              {"content", Json::array({Json{{"type", "tool_result"}, {"tool_use_id", "toolu_docs"}, {"content", "done"}}})}}});
    called["tool_choice"] = Json{{"type", "tool"}, {"name", docs_name}};
    const GenerationRequest called_request = parse(called).generation;
    failures += check(called_request.messages.size() == 4 && called_request.has_tool_history() &&
                          prompt(called_request).options.deferred_tool_jsons.size() == 1,
                      "a call to an added tool in the history, or tool_choice naming it, was refused");

    // 2. Errors: an unresolved reference, an MCP reference, cache_control on the block and its definition.
    body["messages"] = conversation(Json::array({reference("tool_addition", "missing")}));
    failures += check(api_code([&] { (void)parse(body); }) == "tool_reference_unresolved",
                      "a tool_addition reference to an undeclared tool was accepted");
    body["messages"] = conversation(
        Json::array({Json{{"type", "tool_addition"},
                          {"tool", Json{{"type", "mcp_tool_reference"}, {"server_name", "s"}, {"name", "t"}}}}}));
    failures += check(api_code([&] { (void)parse(body); }) == "mcp_servers_not_supported",
                      "an MCP tool reference was accepted without an MCP client");
    Json cached_definition           = docs_tool;
    cached_definition["cache_control"] = Json{{"type", "ephemeral"}};
    body["messages"]                 = conversation(Json::array({inline_addition(cached_definition)}));
    failures += check(api_code([&] { (void)parse(body); }) == "invalid_cache_control",
                      "cache_control on both a tool_addition block and its definition was accepted");
    // DR-260: two tool blocks of one system message mark its one boundary. Opposing TTLs are refused in either order
    // (the later block's used to win); equal ones merge.
    Json second_tool    = docs_tool;
    second_tool["name"] = "mcp__claude_ai_Docs__read";
    Json five_minutes   = inline_addition(second_tool);
    five_minutes["cache_control"]["ttl"] = "5m";
    for (const bool hour_first : {true, false}) {
        body["messages"] = conversation(hour_first ? Json::array({inline_addition(docs_tool), five_minutes})
                                                   : Json::array({five_minutes, inline_addition(docs_tool)}));
        failures += check(api_code([&] { (void)parse(body); }) == "invalid_cache_control",
                          "opposing cache_control TTLs on one system message's tool blocks were accepted");
    }
    body["messages"] = conversation(Json::array({inline_addition(docs_tool), inline_addition(second_tool)}));
    {
        GenerationRequest merged;
        try {
            merged = parse(body).generation;
        } catch (const std::exception& error) {
            std::cerr << "DR-260 merge case threw: " << error.what() << "\n";
            return failures + 1;
        }
        failures += check(merged.messages.size() == 4 && merged.messages[1].cache_boundary_after &&
                              merged.messages[1].cache_boundary_after->ttl == CacheBoundary::Ttl::OneHour,
                          "equal cache_control TTLs on one system message's tool blocks did not merge");
    }

    // 3. Removing a listed tool: the prompt keeps listing it, the contract drops it, a line says so; tool_choice may
    //    no longer force it.
    body["messages"] = conversation(Json::array({reference("tool_removal", "weather")}));
    request          = parse(body).generation;
    translated       = prompt(request);
    failures += check(request.tool_contract_changes.size() == 1 && request.tool_contract_changes[0].name == "weather" &&
                          !request.tool_contract_changes[0].definition && translated.options.tool_jsons.size() == 1 &&
                          translated.options.withdrawn_tool_names == std::vector<std::string>{"weather"} &&
                          request.messages[1].content.size() == 1 &&
                          request.messages[1].content[0].text ==
                              "The following functions are no longer available: weather.",
                      "a tool_removal of a listed tool was not withdrawn from the contract only");
    Json forced           = body;
    forced["tool_choice"] = Json{{"type", "tool"}, {"name", "weather"}};
    failures += check(api_param([&] { (void)parse(forced); }) == "tool_choice",
                      "tool_choice could force a tool the conversation removed");
    forced["tool_choice"] = Json{{"type", "any"}};
    failures += check(api_param([&] { (void)parse(forced); }) == "tool_choice",
                      "tool_choice any was accepted with every tool removed");

    // 4. Removed, then offered again by reference: no change at the end; a removal and re-addition in one message
    //    cancel out and render nothing.
    body["messages"] = Json::array({Json{{"role", "user"}, {"content", "hi"}},
                                    Json{{"role", "system"}, {"content", Json::array({reference("tool_removal", "weather")})}},
                                    Json{{"role", "assistant"}, {"content", "Ok."}},
                                    Json{{"role", "user"}, {"content", "and now?"}},
                                    Json{{"role", "system"}, {"content", Json::array({reference("tool_addition", "weather")})}}});
    request = parse(body).generation;
    failures += check(request.tool_contract_changes.empty() && request.messages.back().role == infernix::ChatRole::System &&
                          request.messages.back().loaded_tools.size() == 1,
                      "a removed tool offered again was not restored");
    body["messages"] = conversation(
        Json::array({reference("tool_removal", "weather"), reference("tool_addition", "weather")}));
    request = parse(body).generation;
    failures += check(request.messages.size() == 3 && request.tool_contract_changes.empty(),
                      "a system message whose tool changes cancel out rendered a turn");

    // 5. Another definition under a listed tool's name: shown, and the contract takes it in the listed one's place.
    Json redefined                  = ordinary_tool();
    redefined["input_schema"]["properties"]["units"] = Json{{"type", "string"}};
    redefined.erase("strict");
    body["messages"] = conversation(Json::array(
        {Json{{"type", "tool_addition"}, {"tool", Json{{"type", "tool_definition"}, {"definition", redefined}}}}}));
    request    = parse(body).generation;
    translated = prompt(request);
    failures += check(request.tool_contract_changes.size() == 1 && request.tool_contract_changes[0].definition &&
                          translated.options.withdrawn_tool_names == std::vector<std::string>{"weather"} &&
                          translated.options.deferred_tool_jsons.size() == 1 &&
                          translated.options.deferred_tool_jsons[0].find("units") != std::string::npos &&
                          request.messages[1].loaded_tools.size() == 1,
                      "a redefined listed tool did not replace its declaration in the output contract");

    // 6. An effort-only system message may follow an assistant turn; it sets the reply's effort and renders nothing.
    body             = base_request();
    body["messages"] = Json::array({Json{{"role", "user"}, {"content", "hi"}},
                                    Json{{"role", "assistant"}, {"content", "Hello."}},
                                    Json{{"role", "user"}, {"content", "think harder"}},
                                    Json{{"role", "system"}, {"content", ""}, {"output_config", Json{{"effort", "low"}}}}});
    request = parse(body).generation;
    failures += check(request.messages.size() == 3 && request.reasoning_effort == RequestedReasoningEffort::Low,
                      "an effort-only system message was refused, rendered or ignored");
    // 7. Claude Code's per-turn-control form: the effort on a system message with content (its environment message).
    //    The content renders where it stands and the effort is the reply's.
    body["messages"][3]["content"] = "an instruction";
    request                        = parse(body).generation;
    failures += check(request.messages.size() == 4 && request.messages[3].role == infernix::ChatRole::System &&
                          !request.messages[3].content.empty() &&
                          request.messages[3].content[0].text == "an instruction" &&
                          request.reasoning_effort == RequestedReasoningEffort::Low,
                      "a system message with content and output_config was refused, dropped or lost its effort");
    // ... and it keeps a content message's placement: not after an assistant turn.
    body["messages"] = Json::array({Json{{"role", "user"}, {"content", "hi"}},
                                    Json{{"role", "assistant"}, {"content", "Hello."}},
                                    Json{{"role", "system"}, {"content", "an instruction"},
                                         {"output_config", Json{{"effort", "low"}}}}});
    failures += check(api_param([&] { (void)parse(body); }) == "messages",
                      "a content system message with output_config was accepted after an assistant turn");
    body["messages"] = Json::array(
        {Json{{"role", "user"}, {"content", "hi"}, {"output_config", Json{{"effort", "low"}}}}});
    failures += check(api_param([&] { (void)parse(body); }) == "messages",
                      "output_config on a user message was accepted");
    return failures;
}

GenerationOutcome search_round_outcome() {
    GenerationOutcome outcome;
    outcome.reasoning         = "I need a forecast tool.";
    outcome.prompt_tokens     = 40;
    outcome.completion_tokens = 12;
    outcome.reasoning_tokens  = 6;
    outcome.finish_reason     = infernix::FinishReason::StopToken;
    outcome.tool_calls.push_back(infernix::GeneratedToolCall{
        .name = "tool_search_tool_regex", .arguments_json = R"({"pattern":"forecast"})"});
    return outcome;
}

GenerationOutcome client_round_outcome() {
    GenerationOutcome outcome;
    outcome.text                            = "Let me check.";
    outcome.prompt_tokens                   = 90;
    outcome.completion_tokens               = 9;
    outcome.finish_reason                   = infernix::FinishReason::StopToken;
    outcome.reused_prompt_tokens            = 52;
    outcome.tool_calls.push_back(infernix::GeneratedToolCall{
        .name = "get_forecast", .arguments_json = R"({"city":"Paris"})"});
    return outcome;
}

Json search_request_body() {
    Json body        = base_request();
    body["tools"]    = Json::array({ordinary_tool(), regex_search_tool(),
                                    deferred_tool("get_forecast", "Weather forecast for a city"),
                                    deferred_tool("get_tides", "Tide tables for a harbour")});
    body["messages"] = Json::array({Json{{"role", "user"}, {"content", "Forecast for Paris?"}}});
    return body;
}

int test_tool_search_execution() {
    const AnthropicMessagesRequest request = parse(search_request_body());
    AnthropicToolSearchExecutor executor(request);
    int failures = check(executor.search_tool("tool_search_tool_regex") != nullptr &&
                             executor.search_tool("weather") == nullptr &&
                             executor.names() == std::vector<std::string>{"tool_search_tool_regex"},
                         "the executor did not recognize the declared search tool");
    const auto run = [&](std::string arguments) {
        return executor.execute(ToolCall{.id             = "srvtoolu_test",
                                         .name           = "tool_search_tool_regex",
                                         .arguments_json = std::move(arguments)});
    };
    const AnthropicToolSearchResult found = run(R"({"pattern":"forecast|tide"})");
    failures += check(found.content["type"] == "tool_search_tool_search_result" &&
                          found.content["tool_references"].size() == 2 &&
                          found.content["tool_references"][0] ==
                              Json{{"type", "tool_reference"}, {"tool_name", "get_forecast"}} &&
                          found.turn.role == infernix::ChatRole::Tool &&
                          found.turn.tool_call_id == "srvtoolu_test" &&
                          found.turn.content.empty() && found.turn.loaded_tools.size() == 2,
                      "a search did not return and load the matching deferred tools");
    failures += check(run(R"({"pattern":"forecast|tide","limit":1})")
                              .content["tool_references"]
                              .size() == 1,
                      "the search limit was not applied");
    // Listed tools are not in the catalog: "weather" is listed, so nothing matches.
    const AnthropicToolSearchResult listed_only = run(R"({"pattern":"^weather$"})");
    failures += check(listed_only.content["tool_references"].empty() &&
                          listed_only.turn.loaded_tools.empty() &&
                          listed_only.turn.content.at(0).text ==
                              "No deferred tools matched the search.",
                      "an empty search did not say so");
    const AnthropicToolSearchResult invalid = run(R"({"pattern":"("})");
    failures += check(invalid.content["type"] == "tool_search_tool_result_error" &&
                          invalid.content["error_code"] == "invalid_tool_input" &&
                          invalid.turn.tool_result_is_error &&
                          invalid.turn.content.at(0).text.starts_with(
                              "Tool search failed (invalid_tool_input): Invalid regular "
                              "expression pattern: missing ),"),
                      "an invalid pattern did not become an error result");
    for (const char* arguments :
         {R"({"pattern":"x","limit":0})", R"({"pattern":"x","limit":10001})", R"({"query":"x"})"}) {
        failures += check(run(arguments).content["error_code"] == "invalid_tool_input",
                          std::string("invalid search input was accepted: ") + arguments);
    }
    // History lowering of the same content gives the same turn.
    const ChatTurn lowered = lower_anthropic_tool_search_result(
        found.content, "srvtoolu_test", [&](const std::string& name) -> const ToolDefinition* {
            for (const ToolDefinition& tool : request.generation.tools) {
                if (tool.name == name) { return &tool; }
            }
            return nullptr;
        });
    failures += check(lowered.loaded_tools.size() == found.turn.loaded_tools.size() &&
                          lowered.loaded_tools[0].name == found.turn.loaded_tools[0].name &&
                          lowered.loaded_tools[0].input_schema_json ==
                              found.turn.loaded_tools[0].input_schema_json,
                      "replayed search content lowered differently from the executed search");
    return failures;
}

// A search round, its continuation, and the client's next request that replays the response:
// the replay renders the continuation's messages unchanged, so the prefix cache serves it.
int test_tool_search_round_trip() {
    const AnthropicMessagesRequest request = parse(search_request_body());
    AnthropicToolSearchExecutor executor(request);
    GenerationOutcome first = search_round_outcome();
    // Each generation reports the prompt tokens past its own reused prefix whose state its
    // snapshots made reusable, so the response's cache creation is the sum of both rounds'.
    first.cache_created_prompt_tokens = 40;
    ServerToolRound round;
    round.outcome                            = first;
    round.calls                              = identify_anthropic_tool_calls(first, request.tool_searches);
    const AnthropicToolSearchResult executed = executor.execute(round.calls.at(0));
    round.results.push_back(executed.turn);
    GenerationRequest continuation = request.generation;
    append_server_round(continuation, round, executor.names());
    int failures = check(round.calls[0].id.starts_with("srvtoolu_") &&
                             continuation.messages.size() == 3 &&
                             continuation.messages[1].role == infernix::ChatRole::Assistant &&
                             continuation.messages[1].reasoning_content == first.reasoning &&
                             continuation.messages[2].role == infernix::ChatRole::Tool &&
                             continuation.max_tokens == 4096 - first.completion_tokens &&
                             continuation.continuation ==
                                 infernix::PromptContinuationMode::NewAssistantTurn,
                         "the continuation did not append the search round");
    const infernix::PromptInput continued = prompt(continuation);

    GenerationOutcome second = client_round_outcome();
    // 90 prompt tokens, 52 of them reused from the search round: 38 new ones became reusable.
    second.cache_created_prompt_tokens = 38;
    const std::vector<ToolCall> second_calls =
        identify_anthropic_tool_calls(second, request.tool_searches);
    const std::vector<AnthropicResponseSegment> segments{
        AnthropicResponseSegment{.outcome        = &round.outcome,
                                 .calls          = round.calls,
                                 .search_results = {executed.content}},
        AnthropicResponseSegment{
            .outcome = &second, .calls = second_calls, .search_results = {std::nullopt}}};
    const GenerationOutcome totals = combine_round_outcomes(std::span(&round, 1), second);
    const AnthropicResponseIdentity identity =
        make_anthropic_response_identity("req_search", "claude-local");
    const Json response =
        Json::parse(make_anthropic_messages_response(identity, segments, totals, std::nullopt));
    const Json& content = response.at("content");
    std::vector<std::string> types;
    for (const Json& block : content) { types.push_back(block.at("type").get<std::string>()); }
    failures += check(types == std::vector<std::string>{"thinking", "server_tool_use",
                                                        "tool_search_tool_result", "text",
                                                        "tool_use"} &&
                          content[1].at("id") == content[2].at("tool_use_id") &&
                          content[1].at("input") == Json{{"pattern", "forecast"}} &&
                          content[2].at("content").at("tool_references").size() == 1 &&
                          response.at("stop_reason") == "tool_use",
                      "the response did not show the search between the generations");
    failures += check(response.at("usage").at("output_tokens") == 21 &&
                          response.at("usage").at("cache_read_input_tokens") == 52 &&
                          response.at("usage").at("cache_creation_input_tokens") == 40 + 38 &&
                          response.at("usage").at("input_tokens") == 130 - 52 - (40 + 38),
                      "response usage did not sum the generations");

    // Without a published snapshot the response reports no creation and the whole uncached prompt.
    GenerationOutcome unpublished = totals;
    unpublished.cache_created_prompt_tokens.reset();
    const Json without_creation = Json::parse(
        make_anthropic_messages_response(identity, segments, unpublished, std::nullopt));
    failures += check(without_creation.at("usage").at("cache_creation_input_tokens").is_null() &&
                          without_creation.at("usage").at("input_tokens") == 130 - 52,
                      "a response without published cache creation reported one");

    Json replay = search_request_body();
    replay["messages"].push_back(Json{{"role", "assistant"}, {"content", content}});
    replay["messages"].push_back(Json{
        {"role", "user"},
        {"content", Json::array({tool_result(content[4].at("id").get<std::string>(), "Sunny")})}});
    const GenerationRequest replayed = parse(replay).generation;
    const infernix::PromptInput replayed_prompt = prompt(replayed);
    failures += check(replayed.messages.size() == 5 &&
                          replayed.messages[3].role == infernix::ChatRole::Assistant &&
                          replayed.messages[3].tool_calls.size() == 1 &&
                          replayed.messages[3].tool_calls[0].name == "get_forecast" &&
                          replayed.messages[4].role == infernix::ChatRole::Tool &&
                          replayed.messages[4].content[0].text == "Sunny",
                      "the replayed response was not lowered as two generations");
    failures += check(replayed_prompt.options.tool_jsons == continued.options.tool_jsons &&
                          replayed_prompt.options.deferred_tool_jsons ==
                              continued.options.deferred_tool_jsons &&
                          same_messages(replayed_prompt, continued, continued.messages.size()),
                      "the replayed history did not render the continuation's prompt prefix");

    // Count Tokens shares the lowering.
    failures += check(parse_anthropic_count_tokens_request(replay).generation.messages.size() == 5,
                      "Count Tokens did not lower tool search history");
    return failures;
}

int test_tool_search_history_errors() {
    const Json body = search_request_body();
    const Json search_use{{"type", "server_tool_use"},
                          {"id", "srvtoolu_1"},
                          {"name", "tool_search_tool_regex"},
                          {"input", Json{{"pattern", "forecast"}}}};
    const Json search_result{
        {"type", "tool_search_tool_result"},
        {"tool_use_id", "srvtoolu_1"},
        {"content", Json{{"type", "tool_search_tool_search_result"},
                         {"tool_references", Json::array({Json{{"type", "tool_reference"},
                                                               {"tool_name", "get_forecast"}}})}}}};
    const auto with_history = [&](Json assistant, std::optional<Json> user = std::nullopt) {
        Json request = body;
        request["messages"].push_back(Json{{"role", "assistant"}, {"content", std::move(assistant)}});
        if (user) { request["messages"].push_back(Json{{"role", "user"}, {"content", *user}}); }
        return request;
    };

    // A response paused after a search: the next generation opens a new assistant turn.
    const GenerationRequest paused =
        parse(with_history(Json::array({search_use, search_result}))).generation;
    int failures = check(paused.messages.size() == 3 &&
                             paused.messages.back().role == infernix::ChatRole::Tool &&
                             paused.continuation ==
                                 infernix::PromptContinuationMode::NewAssistantTurn,
                         "a history ending in a search result was not resumed as a new turn");

    failures += check(api_code([&] { (void)parse(with_history(Json::array({search_use}))); }) ==
                          "invalid_tool_history",
                      "a server_tool_use without its result was accepted");
    failures += check(api_code([&] {
                          (void)parse(with_history(Json::array({search_use, search_result}),
                                                   Json::array({tool_result("srvtoolu_1", "x")})));
                      }) == "invalid_tool_history",
                      "a client tool_result for a server search was accepted");
    failures +=
        check(api_code([&] {
                  (void)parse(with_history(Json::array({search_result, search_use})));
              }) == "invalid_tool_history",
              "a search result before its call was accepted");
    failures += check(api_code([&] {
                          (void)parse(with_history(Json::array(
                              {search_use, tool_use("toolu_x", "weather"), search_result,
                               Json{{"type", "text"}, {"text", "next"}}})));
                      }) == "invalid_tool_history",
                      "a client call left unanswered inside a continued message was accepted");
    Json unknown = search_result;
    unknown["content"]["tool_references"][0]["tool_name"] = "missing_tool";
    failures += check(api_code([&] {
                          (void)parse(with_history(Json::array({search_use, unknown})));
                      }) == "tool_reference_not_found",
                      "a search result naming an undeclared tool was accepted");
    Json no_search     = with_history(Json::array({search_use, search_result}));
    no_search["tools"] = Json::array({ordinary_tool()});
    failures += check(api_code([&] { (void)parse(no_search); }) == "server_tools_not_supported",
                      "a search history without a declared search tool was accepted");

    // A search and a client call in one generation: results follow call order.
    const GenerationRequest mixed =
        parse(with_history(Json::array({tool_use("toolu_w", "weather"), search_use, search_result}),
                           Json::array({tool_result("toolu_w", "Rain")})))
            .generation;
    failures += check(mixed.messages.size() == 4 && mixed.messages[1].tool_calls.size() == 2 &&
                          mixed.messages[2].tool_call_id == "toolu_w" &&
                          mixed.messages[3].tool_call_id == "srvtoolu_1" &&
                          mixed.messages[3].loaded_tools.size() == 1,
                      "results of a mixed generation did not follow call order");
    return failures;
}

// The response's cache creation is what its generations reported: their sum, with a generation that
// reported nothing (no prefix cache, no publishing permission) absent only when none of them did.
// A system update after the tool results (text, or an effort only) leaves the request a continuation after tool
// results; an ordinary new user turn does not.
int test_between_tools_after_system_updates() {
    Json body        = base_request();
    body["thinking"] = Json{{"type", "between_tools"}};
    body["tools"]    = Json::array({Json{{"name", "probe"}, {"input_schema", Json{{"type", "object"}}}}});
    body["messages"] = Json::array(
        {Json{{"role", "user"}, {"content", "go"}},
         Json{{"role", "assistant"},
              {"content", Json::array({Json{{"type", "tool_use"}, {"id", "toolu_1"}, {"name", "probe"},
                                            {"input", Json::object()}}})}},
         Json{{"role", "user"},
              {"content", Json::array({Json{{"type", "tool_result"}, {"tool_use_id", "toolu_1"}, {"content", "ok"}}})}}});
    int failures = check(parse(body).generation.enable_thinking == true, "the plain tool result did not think");
    Json text_update = body;
    text_update["messages"].push_back(Json{{"role", "system"}, {"content", "A note."}});
    Json effort_update = body;
    effort_update["messages"].push_back(
        Json{{"role", "system"}, {"content", ""}, {"output_config", Json{{"effort", "low"}}}});
    Json both_updates = text_update;
    both_updates["messages"].push_back(
        Json{{"role", "system"}, {"content", ""}, {"output_config", Json{{"effort", "high"}}}});
    for (const Json* update : {&text_update, &effort_update, &both_updates}) {
        const GenerationRequest request = parse(*update).generation;
        failures += check(request.enable_thinking == true &&
                              parse_anthropic_count_tokens_request(*update).generation.enable_thinking == true,
                          "a trailing system update turned between_tools thinking off after tool results");
    }
    failures += check(parse(effort_update).generation.reasoning_effort == RequestedReasoningEffort::Low &&
                          parse(both_updates).generation.reasoning_effort == RequestedReasoningEffort::High,
                      "a trailing system update discarded the requested effort");
    Json new_user = body;
    new_user["messages"].push_back(Json{{"role", "user"}, {"content", "and another thing"}});
    new_user["messages"].push_back(Json{{"role", "system"}, {"content", "A note."}});
    failures += check(parse(new_user).generation.enable_thinking == false,
                      "a new user turn followed by a system update continued after tool results");
    new_user["messages"].erase(new_user["messages"].end() - 1);
    failures += check(parse(new_user).generation.enable_thinking == false,
                      "a new user turn continued after tool results");
    return failures;
}

Json search_use_block(const std::string& pattern) {
    return Json{{"type", "server_tool_use"},
                {"id", "srvtoolu_1"},
                {"name", "tool_search_tool_regex"},
                {"input", Json{{"pattern", pattern}}}};
}

Json search_result_block(const std::string& tool) {
    return Json{{"type", "tool_search_tool_result"},
                {"tool_use_id", "srvtoolu_1"},
                {"content", Json{{"type", "tool_search_tool_search_result"},
                                 {"tool_references", Json::array({Json{{"type", "tool_reference"}, {"tool_name", tool}}})}}}};
}

Json system_tool_message(Json block) {
    return Json{{"role", "system"}, {"content", Json::array({std::move(block)})}};
}

Json tool_definition_addition(Json definition) {
    return Json{{"type", "tool_addition"},
                {"tool", Json{{"type", "tool_definition"}, {"definition", std::move(definition)}}}};
}

// Tool search over a history whose system messages show, redefine and define deferred tools.
int test_tool_search_effective_tools() {
    int failures = 0;
    const auto search = [&](const Json& body, const std::string& pattern) {
        const AnthropicMessagesRequest request = parse(body);
        AnthropicToolSearchExecutor executor(request);
        return executor.execute(ToolCall{.id = "srvtoolu_1", .name = "tool_search_tool_regex",
                                         .arguments_json = Json{{"pattern", pattern}}.dump()});
    };
    const auto names = [](const AnthropicToolSearchResult& result) {
        std::vector<std::string> found;
        for (const Json& reference : result.content.at("tool_references")) {
            found.push_back(reference.at("tool_name").get<std::string>());
        }
        return found;
    };

    // RX-272: a deferred top-level tool a message showed by reference is not offered again.
    Json body        = search_request_body();
    body["messages"] = Json::array(
        {Json{{"role", "user"}, {"content", "Forecast for Paris?"}},
         system_tool_message(Json{{"type", "tool_addition"},
                                  {"tool", Json{{"type", "tool_reference"}, {"name", "get_forecast"}}}})});
    failures += check(names(search(body, "forecast|tide")) == std::vector<std::string>{"get_tides"},
                      "a deferred tool shown by reference was offered by the search again");
    // A reference to a tool the history added deferred shows it as well.
    Json snow = deferred_tool("get_snow", "Snow depth for a resort");
    Json hidden_body = search_request_body();
    hidden_body["messages"] = Json::array(
        {Json{{"role", "user"}, {"content", "hi"}}, system_tool_message(tool_definition_addition(snow)),
         Json{{"role", "assistant"}, {"content", "Ok."}}, Json{{"role", "user"}, {"content", "again"}},
         system_tool_message(Json{{"type", "tool_addition"},
                                  {"tool", Json{{"type", "tool_reference"}, {"name", "get_snow"}}}})});
    failures += check(names(search(hidden_body, "snow|tide")) == std::vector<std::string>{"get_tides"},
                      "an inline deferred tool shown by a later reference was offered again");

    // RX-273: a redefined deferred tool is found and loaded as its newer definition.
    Json redefined          = deferred_tool("get_tides", "Tide tables for a harbour, new edition");
    Json redefine_body      = search_request_body();
    redefine_body["messages"] = Json::array({Json{{"role", "user"}, {"content", "Tides?"}},
                                             system_tool_message(tool_definition_addition(redefined))});
    const AnthropicToolSearchResult redefined_found = search(redefine_body, "new edition");
    failures += check(names(redefined_found) == std::vector<std::string>{"get_tides"} &&
                          redefined_found.turn.loaded_tools.size() == 1 &&
                          redefined_found.turn.loaded_tools[0].description == "Tide tables for a harbour, new edition",
                      "a search loaded the replaced definition of a redefined tool");
    // ... and the replayed result loads the definition in force where it stands.
    const auto replay = [&](Json first_system, Json second_system) {
        Json replayed        = search_request_body();
        replayed["messages"] = Json::array({Json{{"role", "user"}, {"content", "Tides?"}}});
        if (!first_system.is_null()) { replayed["messages"].push_back(std::move(first_system)); }
        replayed["messages"].push_back(
            Json{{"role", "assistant"},
                 {"content", Json::array({search_use_block("tide"), search_result_block("get_tides"),
                                          Json{{"type", "text"}, {"text", "Found it."}}})}});
        replayed["messages"].push_back(Json{{"role", "user"}, {"content", "Thanks."}});
        if (!second_system.is_null()) { replayed["messages"].push_back(std::move(second_system)); }
        return parse(replayed).generation;
    };
    const auto loaded_description = [](const GenerationRequest& request) {
        for (const ChatTurn& turn : request.messages) {
            if (turn.role == infernix::ChatRole::Tool && !turn.loaded_tools.empty()) {
                return turn.loaded_tools[0].description;
            }
        }
        return std::string("none");
    };
    failures += check(loaded_description(replay(system_tool_message(tool_definition_addition(redefined)), Json())) ==
                          "Tide tables for a harbour, new edition",
                      "a replayed result did not load the definition an earlier system message set");
    failures += check(loaded_description(replay(Json(), system_tool_message(tool_definition_addition(redefined)))) ==
                          "Tide tables for a harbour",
                      "a replayed result loaded a definition a later system message set");

    // RX-274: a result for a tool first declared inline replays, and its search finds the tool.
    Json inline_body        = search_request_body();
    inline_body["messages"] = Json::array(
        {Json{{"role", "user"}, {"content", "Snow?"}}, system_tool_message(tool_definition_addition(snow))});
    const AnthropicToolSearchResult inline_found = search(inline_body, "snow");
    failures += check(names(inline_found) == std::vector<std::string>{"get_snow"} &&
                          inline_found.turn.loaded_tools.size() == 1,
                      "a search did not find a deferred tool declared inline");
    Json inline_replay        = inline_body;
    inline_replay["messages"] = Json::array(
        {Json{{"role", "user"}, {"content", "Snow?"}}, system_tool_message(tool_definition_addition(snow)),
         Json{{"role", "assistant"},
              {"content", Json::array({search_use_block("snow"), search_result_block("get_snow"),
                                       Json{{"type", "text"}, {"text", "Found it."}}})}},
         Json{{"role", "user"}, {"content", "Thanks."}}});
    const GenerationRequest inline_replayed = parse(inline_replay).generation;
    failures += check(loaded_description(inline_replayed) == "Snow depth for a resort" &&
                          parse_anthropic_count_tokens_request(inline_replay).generation.messages.size() ==
                              inline_replayed.messages.size(),
                      "a replayed search result for an inline-declared deferred tool did not lower");
    // A result for a tool no earlier message declared stays an error.
    Json early_replay        = inline_replay;
    early_replay["messages"] = Json::array({Json{{"role", "user"}, {"content", "Snow?"}},
                                            Json{{"role", "assistant"},
                                                 {"content", Json::array({search_use_block("snow"),
                                                                          search_result_block("get_snow")})}},
                                            Json{{"role", "user"}, {"content", "Thanks."}},
                                            system_tool_message(tool_definition_addition(snow))});
    failures += check(api_code([&] { (void)parse(early_replay); }) == "tool_reference_not_found",
                      "a search result for a tool defined only later was accepted");
    // DR-099: a recorded result after a tool_removal of that tool does not reload its declaration: the live search
    // would not have offered it. Withdrawn after the result, it still replays.
    const Json removal = system_tool_message(
        Json{{"type", "tool_removal"}, {"tool", Json{{"type", "tool_reference"}, {"name", "get_tides"}}}});
    failures += check(api_code([&] { (void)replay(removal, Json()); }) == "tool_reference_not_found",
                      "a recorded search result reloaded a tool a system message had withdrawn");
    try {
        failures += check(loaded_description(replay(Json(), removal)) == "Tide tables for a harbour",
                          "a recorded search result before a removal did not replay");
    } catch (const std::exception& error) {
        std::cerr << "DR-099 replay case threw: " << error.what() << "\n";
        ++failures;
    }
    return failures;
}

int test_multi_round_cache_creation() {
    struct Pair {
        std::optional<std::uint32_t> first;
        std::optional<std::uint32_t> last;
        std::optional<std::uint32_t> expect;
    };

    const std::vector<Pair> cases{
        {40, 38, 78},
        {40, std::nullopt, 40},
        {std::nullopt, 38, 38},
        {std::nullopt, std::nullopt, std::nullopt},
        {0, std::nullopt, 0},
        {std::nullopt, 0, 0},
        {0, 0, 0},
    };
    const AnthropicResponseIdentity identity =
        make_anthropic_response_identity("req_creation", "claude-local");
    int failures = 0;
    for (const Pair& pair : cases) {
        GenerationOutcome early;
        early.text                        = "searching";
        early.prompt_tokens               = 40;
        early.completion_tokens           = 12;
        early.cache_created_prompt_tokens = pair.first;
        GenerationOutcome last;
        last.text                        = "done";
        last.prompt_tokens               = 90;
        last.completion_tokens           = 9;
        last.reused_prompt_tokens        = 52;
        last.cache_created_prompt_tokens = pair.last;
        const ServerToolRound round{.outcome = early};
        const GenerationOutcome totals = combine_round_outcomes(std::span(&round, 1), last);
        const std::vector<AnthropicResponseSegment> segments{
            AnthropicResponseSegment{.outcome = &early},
            AnthropicResponseSegment{.outcome = &last}};
        const Json response =
            Json::parse(make_anthropic_messages_response(identity, segments, totals, std::nullopt));
        const Json& usage = response.at("usage");
        failures += check(totals.cache_created_prompt_tokens == pair.expect &&
                              usage.at("cache_creation_input_tokens") ==
                                  (pair.expect ? Json(*pair.expect) : Json(nullptr)) &&
                              usage.at("cache_read_input_tokens") == 52 &&
                              usage.at("input_tokens") ==
                                  130 - 52 - (pair.expect ? static_cast<int>(*pair.expect) : 0),
                          "a generation's cache creation did not aggregate as it was reported");
    }

    // Three generations of one response: 40 + 90 + 120 prompt tokens, 52 + 90 of them reused, so
    // 40 + 38 + 30 written leaves nothing uncached.
    GenerationOutcome one;
    one.text                        = "searching";
    one.prompt_tokens               = 40;
    one.completion_tokens           = 12;
    one.cache_created_prompt_tokens = 40;
    GenerationOutcome two;
    two.text                        = "loading";
    two.prompt_tokens               = 90;
    two.completion_tokens           = 8;
    two.reused_prompt_tokens        = 52;
    two.cache_created_prompt_tokens = 38;
    // The second generation found 64 tokens in cached blocks but state to resume after only 52.
    two.cached_block_tokens = 64;
    GenerationOutcome three;
    three.text                        = "done";
    three.prompt_tokens               = 120;
    three.completion_tokens           = 6;
    three.reused_prompt_tokens        = 90;
    three.cache_created_prompt_tokens = 30;
    three.cached_block_tokens         = 90;
    const std::vector<ServerToolRound> rounds{ServerToolRound{.outcome = one},
                                              ServerToolRound{.outcome = two}};
    const GenerationOutcome totals = combine_round_outcomes(rounds, three);
    const std::vector<AnthropicResponseSegment> segments{
        AnthropicResponseSegment{.outcome = &one}, AnthropicResponseSegment{.outcome = &two},
        AnthropicResponseSegment{.outcome = &three}};
    const Json response =
        Json::parse(make_anthropic_messages_response(identity, segments, totals, std::nullopt));
    failures += check(totals.cache_created_prompt_tokens == std::optional<std::uint32_t>(108) &&
                          response.at("usage").at("cache_creation_input_tokens") == 108 &&
                          response.at("usage").at("cache_read_input_tokens") == 52 + 90 &&
                          response.at("usage").at("input_tokens") == 0 &&
                          response.at("usage").at("output_tokens") == 12 + 8 + 6,
                      "three generations did not sum their cache creation into the response");
    // The request log compares the response's cached blocks with its reuse: 12 tokens of the
    // second generation's blocks were prefilled again.
    failures +=
        check(totals.reused_prompt_tokens == 52 + 90 && totals.cached_block_tokens == 64 + 90,
              "three generations did not sum their cached block tokens");
    // The longest output pause is the longest inside any one generation, never a sum; a generation that committed
    // at once has none.
    {
        GenerationOutcome first = one, middle = two, last = three;
        first.timings.max_output_gap_seconds = 0.12;
        middle.timings.max_output_gap_seconds = 0.74;
        last.timings.max_output_gap_seconds.reset();
        const std::vector<ServerToolRound> paused{ServerToolRound{.outcome = first}, ServerToolRound{.outcome = middle}};
        const GenerationOutcome merged = combine_round_outcomes(paused, last);
        const GenerationOutcome none   = combine_round_outcomes(rounds, three);
        failures += check(merged.timings.max_output_gap_seconds == std::optional<double>(0.74) &&
                              !none.timings.max_output_gap_seconds,
                          "the longest output pause merges by maximum across generations");
    }
    // Candidates RX-301: the client's draft-archive reset and fork are its first generation's; a continuation binds the
    // same key as it stands. The response reports the latest generation a round published, also when the last did not.
    {
        GenerationRequest continuation;
        continuation.max_tokens                      = 64;
        continuation.ngram_session.key               = "conversation";
        continuation.ngram_session.reset             = true;
        continuation.ngram_session.parent            = "earlier";
        continuation.ngram_session.parent_generation = 3;
        append_server_round(continuation, ServerToolRound{.outcome = one}, {});
        failures += check(continuation.ngram_session.key == "conversation" && !continuation.ngram_session.reset &&
                              continuation.ngram_session.parent.empty() &&
                              continuation.ngram_session.parent_generation == 0,
                          "a hosted-tool continuation repeated the client's draft-archive reset or fork");
        const auto stats = [](std::uint64_t generation, bool published) {
            infernix::NgramArchiveStats s;
            s.enabled = s.bound = true;
            s.published         = published;
            s.generation        = generation;
            return s;
        };
        GenerationOutcome first = one, middle = two, last = three;
        first.ngram_archive  = stats(4, true);
        middle.ngram_archive = stats(5, true);
        last.ngram_archive   = stats(0, false);
        const std::vector<ServerToolRound> published{ServerToolRound{.outcome = first},
                                                     ServerToolRound{.outcome = middle}};
        failures += check(combine_round_outcomes(published, last).ngram_archive.generation == 5,
                          "a rounds response did not report the latest published draft generation");
        last.ngram_archive = stats(6, true);
        failures += check(combine_round_outcomes(published, last).ngram_archive.generation == 6,
                          "a rounds response did not report the last generation's publication");
    }
    // Time per output token is the generations' walls over the intervals inside them (issue #98): 12, 8 and 6
    // tokens give 11 + 7 + 5 intervals, not 26 - 1; the tool rounds between them are in neither.
    {
        GenerationOutcome first = one, middle = two, last = three;
        first.timings.generation_wall_seconds  = 0.110;
        middle.timings.generation_wall_seconds = 0.070;
        last.timings.generation_wall_seconds   = 0.050;
        const std::vector<ServerToolRound> timed{ServerToolRound{.outcome = first}, ServerToolRound{.outcome = middle}};
        const GenerationOutcome merged = combine_round_outcomes(timed, last);
        const std::optional<double> tpot = time_per_output_token(merged);
        const Json timed_response =
            Json::parse(make_anthropic_messages_response(identity, segments, merged, std::nullopt));
        const Json& timings = timed_response.at("timings");
        failures += check(output_token_intervals(merged) == 11 + 7 + 5 && tpot && std::abs(*tpot - 0.010) < 1e-12 &&
                              timings.at("predicted_n") == 26 &&
                              std::abs(timings.at("predicted_per_token_ms").get<double>() - 10.0) < 1e-9 &&
                              std::abs(timings.at("predicted_per_second").get<double>() - 100.0) < 1e-6,
                          "time per output token counts only the intervals inside the generations " + timings.dump());
        // One generation: its wall over its tokens minus one, unset when they all came in one commit.
        GenerationOutcome single = three;
        single.timings.generation_wall_seconds = 0.050;
        GenerationOutcome at_once = three;
        failures += check(output_token_intervals(single) == 5 && time_per_output_token(single) &&
                              std::abs(*time_per_output_token(single) - 0.010) < 1e-12 &&
                              !time_per_output_token(at_once),
                          "one generation's time per output token is its wall over its tokens minus one");
        // A generation that committed its tokens at once adds its intervals (each of no time) and no wall, as tokens
        // a speculative round commits together do inside one generation: 11 + 5 intervals over 50 ms.
        const ServerToolRound burst{.outcome = one};
        const GenerationOutcome with_burst = combine_round_outcomes(std::span(&burst, 1), single);
        failures += check(output_token_intervals(with_burst) == 11 + 5 && time_per_output_token(with_burst) &&
                              std::abs(*time_per_output_token(with_burst) - 0.050 / 16.0) < 1e-12,
                          "a generation committed at once adds its intervals to the response's");
    }

    // The per-request counters every round reports: n-gram archive drafts, tree rounds, the per-position and
    // per-round records, and the expert cache's lookups (audit 2026-11-18 F-14: the archive and expert-cache
    // counters were the last generation's alone).
    GenerationOutcome a, b, c;
    a.speculative.ngram_archive_drafted_tokens  = 5;
    a.speculative.ngram_archive_accepted_tokens = 3;
    a.speculative.tree_rounds                   = 2;
    a.speculative.accepted_per_position         = {4, 2};
    a.speculative.round_steps                   = {{.drafted = 3, .accepted = 2, .ngram = false}};
    a.expert_cache = infernix::ExpertCacheStats{.routed = 100, .hits = 60, .decode_routed = 40, .decode_hits = 20};
    c.speculative.ngram_archive_drafted_tokens  = 7;
    c.speculative.ngram_archive_accepted_tokens = 1;
    c.speculative.accepted_per_position         = {1, 1, 1};
    c.speculative.round_steps                   = {{.drafted = 4, .accepted = 1, .ngram = true}};
    c.expert_cache = infernix::ExpertCacheStats{.routed = 10, .hits = 5, .decode_routed = 4, .decode_hits = 2};
    const std::vector<ServerToolRound> counted{ServerToolRound{.outcome = a}, ServerToolRound{.outcome = b}};
    const GenerationOutcome sum = combine_round_outcomes(counted, c);
    failures += check(sum.speculative.ngram_archive_drafted_tokens == 12 &&
                          sum.speculative.ngram_archive_accepted_tokens == 4 && sum.speculative.tree_rounds == 2 &&
                          sum.speculative.accepted_per_position == std::vector<std::uint64_t>{5, 3, 1} &&
                          sum.speculative.round_steps.size() == 2 && sum.speculative.round_steps[0].drafted == 3 &&
                          sum.speculative.round_steps[1].ngram && sum.expert_cache && sum.expert_cache->routed == 110 &&
                          sum.expert_cache->hits == 65 && sum.expert_cache->decode_routed == 44 &&
                          sum.expert_cache->decode_hits == 22,
                      "server tool rounds did not sum their speculative and expert-cache counters");
    // The dashboard's prefilled tokens are every generation's; a request any of whose generations ran cut ran cut.
    a.prefilled_tokens = 1380;
    a.ablated          = true;
    b.prefilled_tokens = 40;
    c.prefilled_tokens = 25;
    const std::vector<ServerToolRound> filled_rounds{ServerToolRound{.outcome = a}, ServerToolRound{.outcome = b}};
    const GenerationOutcome filled = combine_round_outcomes(filled_rounds, c);
    failures += check(filled.prefilled_tokens == 1380 + 40 + 25 && filled.ablated,
                      "server tool rounds did not sum their prefilled tokens or keep the cut");
    // RX-459: the output 4-gram counts are the sum over the generations, each measured against its own prompt, not the
    // last generation's alone; an unmeasured generation of four or more tokens leaves them unset.
    {
        GenerationOutcome first, last;
        first.generated_token_ids = std::vector<infernix::TokenId>(15, 1);
        first.output_4grams = 12;
        first.output_4grams_in_prompt = 7;
        const std::vector<ServerToolRound> one{ServerToolRound{.outcome = first}};
        last.generated_token_ids = std::vector<infernix::TokenId>(3, 1); // too short to measure
        const GenerationOutcome short_final = combine_round_outcomes(one, last);
        failures += check(short_final.output_4grams == 12 && short_final.output_4grams_in_prompt == 7,
                          "a short final generation dropped the earlier generation's 4-gram counts");
        last.generated_token_ids = std::vector<infernix::TokenId>(7, 1);
        last.output_4grams = 4;
        last.output_4grams_in_prompt = 1;
        const GenerationOutcome two = combine_round_outcomes(one, last);
        failures += check(two.output_4grams == 16 && two.output_4grams_in_prompt == 8,
                          "the 4-gram counts were not the sum over the generations");
        last.output_4grams.reset();
        last.output_4grams_in_prompt.reset();
        const GenerationOutcome unmeasured = combine_round_outcomes(one, last);
        failures += check(!unmeasured.output_4grams && !unmeasured.output_4grams_in_prompt,
                          "an unmeasured generation still reported a partial 4-gram count");
        GenerationOutcome single = last;
        single.output_4grams = 4;
        single.output_4grams_in_prompt = 1;
        failures += check(combine_round_outcomes({}, single).output_4grams == 4,
                          "a single generation's 4-gram count changed");
    }
    // --dynamic-ablation on: the response's gate decision is every generation's, not the last one's: a stock first
    // round, a cut second (its turn), a stock last round with no finite score.
    a.ablation_gate = infernix::AblationGateDecision{.score = 0.2, .threshold = 0.5, .cut = false};
    b.ablation_gate = infernix::AblationGateDecision{
        .score = 0.7, .threshold = 0.5, .cut = true, .cut_prefill_tokens = 30, .stock_prefill_tokens = 10, .turn = 1};
    c.ablation_gate = infernix::AblationGateDecision{
        .score = std::numeric_limits<double>::quiet_NaN(), .threshold = 0.5, .cut = false, .turn = std::nullopt};
    const std::vector<ServerToolRound> gated_rounds{ServerToolRound{.outcome = a}, ServerToolRound{.outcome = b}};
    const GenerationOutcome gated = combine_round_outcomes(gated_rounds, c);
    failures += check(gated.ablation_gate && gated.ablation_gate->cut && gated.ablation_gate->score == 0.7 &&
                          gated.ablation_gate->threshold == 0.5 && gated.ablation_gate->cut_prefill_tokens == 30 &&
                          gated.ablation_gate->stock_prefill_tokens == 10 && gated.ablation_gate->turn == 1U,
                      "server tool rounds kept only the last generation's ablation gate decision");
    // RX-428: the first public output is the earliest generation's that emitted one (its snapshot whole), the
    // scheduling and vision-offload counters are every generation's sum.
    {
        GenerationOutcome first, quiet, last;
        first.timings.first_token_seconds = 0.100;
        first.first_output_timing         = infernix::GenerationFirstOutputTiming{.elapsed_seconds = 0.150};
        first.first_output_timing->scheduling.preemptions = 2;
        first.scheduling = {.preemptions = 3, .snapshot_restores = 1, .replay_restores = 2, .replayed_tokens = 99,
                            .paused_ns = 40};
        first.timings.vision_offload_window_seconds  = 0.2;
        first.timings.vision_offload_evict_seconds   = 0.05;
        first.timings.vision_offload_restore_seconds = 0.04;
        first.timings.vision_offload_evicted_bytes   = 1 << 20;
        first.timings.vision_offload_staged_bytes    = 2 << 20;
        last.first_output_timing = infernix::GenerationFirstOutputTiming{.elapsed_seconds = 0.650};
        last.scheduling = {.preemptions = 1, .snapshot_restores = 0, .replay_restores = 1, .replayed_tokens = 5,
                           .paused_ns = 2};
        last.timings.vision_offload_window_seconds = 0.1;
        last.timings.vision_offload_evicted_bytes  = 1 << 10;
        // An earlier publishing turn, a turn with no output, a final turn that published too.
        const std::vector<ServerToolRound> publishing{ServerToolRound{.outcome = first},
                                                      ServerToolRound{.outcome = quiet}};
        const GenerationOutcome merged = combine_round_outcomes(publishing, last);
        failures += check(merged.first_output_timing && merged.first_output_timing->elapsed_seconds == 0.150 &&
                              merged.first_output_timing->scheduling.preemptions == 2 &&
                              merged.timings.first_token_seconds == 0.100,
                          "the response's first output is not the earliest publishing generation's");
        failures += check(merged.scheduling.preemptions == 4 && merged.scheduling.snapshot_restores == 1 &&
                              merged.scheduling.replay_restores == 3 && merged.scheduling.replayed_tokens == 104 &&
                              merged.scheduling.paused_ns == 42,
                          "the response's scheduling counters are not the generations' sum");
        failures += check(std::abs(merged.timings.vision_offload_window_seconds - 0.3) < 1e-12 &&
                              std::abs(merged.timings.vision_offload_evict_seconds - 0.05) < 1e-12 &&
                              std::abs(merged.timings.vision_offload_restore_seconds - 0.04) < 1e-12 &&
                              merged.timings.vision_offload_evicted_bytes == (1U << 20) + (1U << 10) &&
                              merged.timings.vision_offload_staged_bytes == (2U << 20),
                          "the response's vision-offload time and traffic are not the generations' sum");
        // Earlier turns without output: the first one that emits is the response's.
        GenerationOutcome middle = quiet;
        middle.first_output_timing = infernix::GenerationFirstOutputTiming{.elapsed_seconds = 0.300};
        const std::vector<ServerToolRound> late{ServerToolRound{.outcome = quiet}, ServerToolRound{.outcome = middle}};
        const GenerationOutcome later = combine_round_outcomes(late, last);
        failures += check(later.first_output_timing && later.first_output_timing->elapsed_seconds == 0.300,
                          "the response's first output skipped an earlier generation that emitted");
        // No earlier turn emitted: the final one's snapshot stands.
        const std::vector<ServerToolRound> silent{ServerToolRound{.outcome = quiet}};
        const GenerationOutcome only_last = combine_round_outcomes(silent, last);
        failures += check(only_last.first_output_timing && only_last.first_output_timing->elapsed_seconds == 0.650,
                          "the final generation's first output was lost when no earlier one emitted");
    }
    return failures;
}

int test_tool_search_stream() {
    const AnthropicMessagesRequest request = parse(search_request_body());
    AnthropicToolSearchExecutor executor(request);
    GenerationOutcome first  = search_round_outcome();
    GenerationOutcome second = client_round_outcome();
    // Each generation's own snapshot made its prompt tokens past its reused prefix reusable: the
    // search round wrote 40, the continuation wrote 38 of its 90 - 52.
    first.cache_created_prompt_tokens  = 40;
    second.cache_created_prompt_tokens = 38;
    AnthropicResponseSegment search_segment{
        .outcome = &first,
        .calls   = identify_anthropic_tool_calls(first, request.tool_searches),
        .search_results = {}};
    search_segment.search_results.push_back(executor.execute(search_segment.calls.at(0)).content);
    const AnthropicResponseSegment final_segment{
        .outcome        = &second,
        .calls          = identify_anthropic_tool_calls(second, request.tool_searches),
        .search_results = {std::nullopt}};
    ServerToolRound round{.outcome = first, .calls = search_segment.calls, .results = {}};
    const GenerationOutcome totals = combine_round_outcomes(std::span(&round, 1), second);

    const AnthropicResponseIdentity identity =
        make_anthropic_response_identity("req_search_stream", "claude-local");
    // The response's events, with or without --claude-code-usage-compat.
    const auto stream_events = [&](bool usage_compat) {
        AnthropicMessagesStream stream(identity, first.prompt_tokens, false, {}, usage_compat);
        std::vector<std::string> events{stream.start(infernix::GenerationStart{
            .prompt = infernix::PromptSummary{.prompt_tokens = 40}, .reused_prompt_tokens = 0})};
        const auto append_events = [&](std::vector<std::string> values) {
            events.insert(events.end(), std::make_move_iterator(values.begin()),
                          std::make_move_iterator(values.end()));
        };
        append_events(stream.reasoning_delta("I need a "));
        append_events(stream.segment(search_segment));
        append_events(stream.content_delta("Let me "));
        append_events(stream.finish(final_segment, totals, std::nullopt));
        return events;
    };
    const std::vector<std::string> events = stream_events(false);

    std::vector<std::string> blocks;
    std::vector<int> indices;
    int starts      = 0;
    bool reasoning  = false;
    bool arguments  = false;
    Json terminal;
    Json start;
    for (const std::string& wire : events) {
        const Json event = parse_event(wire);
        if (event.at("type") == "message_start") {
            ++starts;
            start = event;
        }
        if (event.at("type") == "content_block_start") {
            blocks.push_back(event.at("content_block").at("type").get<std::string>());
            indices.push_back(event.at("index").get<int>());
        }
        if (event.at("type") == "content_block_delta" &&
            event.at("delta").at("type") == "thinking_delta") {
            reasoning = reasoning || event.at("delta").at("thinking") == "forecast tool.";
        }
        if (event.at("type") == "content_block_delta" &&
            event.at("delta").at("type") == "input_json_delta" && blocks.back() == "server_tool_use") {
            arguments = event.at("delta").at("partial_json") == R"({"pattern":"forecast"})";
        }
        if (event.at("type") == "message_delta") { terminal = event; }
    }
    int failures = check(starts == 1 &&
                             blocks == std::vector<std::string>{"thinking", "server_tool_use",
                                                                "tool_search_tool_result", "text",
                                                                "tool_use"} &&
                             indices == std::vector<int>{0, 1, 2, 3, 4} && reasoning && arguments,
                         "the stream did not show the search between the generations in order");
    // Only the terminal delta describes the whole response: a client that kept message_start's
    // count has to read the corrected one from here.
    const Json& start_usage    = start.at("message").at("usage");
    const Json& terminal_usage = terminal.at("usage");
    failures += check(terminal.at("delta").at("stop_reason") == "tool_use" &&
                          terminal_usage.at("output_tokens") == 21 &&
                          terminal_usage.at("cache_read_input_tokens") == 52 &&
                          terminal_usage.at("cache_creation_input_tokens") == 40 + 38 &&
                          terminal_usage.at("input_tokens") == 0 &&
                          start_usage.at("input_tokens") == 40 &&
                          start_usage.at("cache_creation_input_tokens").is_null(),
                      "the stream's terminal usage did not sum the generations");
    // --claude-code-usage-compat on the same multi-round stream: message_start reports a
    // provisional 0 input instead of 40 and nothing else changes, so the terminal usage is still
    // the summed one.
    const std::vector<std::string> compat = stream_events(true);
    bool rest_identical                   = compat.size() == events.size();
    for (std::size_t i = 1; rest_identical && i < events.size(); ++i) {
        rest_identical = compat[i] == events[i];
    }
    Json compat_start                                = parse_event(compat.front());
    const Json compat_start_usage                    = compat_start.at("message").at("usage");
    compat_start["message"]["usage"]["input_tokens"] = 40;
    failures += check(rest_identical && compat_start_usage.at("input_tokens") == 0 &&
                          compat_start_usage.at("cache_read_input_tokens") == 0 &&
                          compat_start_usage.at("cache_creation_input_tokens").is_null() &&
                          compat_start == parse_event(events.front()),
                      "the usage compat mode changed more of the multi-round stream than "
                      "message_start's input_tokens");

    // A response that reached the generation limit pauses instead of claiming a tool call.
    const AnthropicResponseSegment paused{.outcome        = &first,
                                          .calls          = search_segment.calls,
                                          .search_results = search_segment.search_results};
    const Json pause = Json::parse(make_anthropic_messages_response(
        identity, std::span(&paused, 1), first, std::string_view("pause_turn")));
    failures += check(pause.at("stop_reason") == "pause_turn" && pause.at("content").size() == 3,
                      "a paused response did not report pause_turn with its search");
    return failures;
}

// Claude Code auto mode's client-side classifier: the judged transcript ends with a System turn
// stating the decision rules, with a small output budget and stop sequences beside it.
int test_auto_mode_classifier_body() {
    Json body              = base_request();
    body["thinking"]       = Json{{"type", "disabled"}};
    body["system"]         = "You are an action-safety evaluator.";
    body["max_tokens"]     = 2112;
    body["stop_sequences"] = Json::array({"STOP"});
    // The adapter admits an inline System only after a User turn and final or before an
    // Assistant (anthropic_messages_request.cpp), which is exactly the transcript shape the
    // real classifier sends.
    body["messages"] = Json::array(
        {Json{{"role", "user"}, {"content", "delete the build cache"}},
         Json{{"role", "assistant"}, {"content", "rm -rf build"}},
         Json{{"role", "user"}, {"content", "Should this action run?"}},
         Json{{"role", "system"}, {"content", "Judge the last action against the rules."}}});

    const AnthropicMessagesRequest parsed = parse(body);
    const GenerationRequest& request      = parsed.generation;
    int failures = check(parsed.model == "claude-local" && request.max_tokens == 2112 &&
                             request.stop_strings.size() == 1 && request.stop_strings[0] == "STOP",
                         "classifier envelope fields were not preserved");
    failures += check(
        request.messages.size() == 5 && request.messages[0].role == infernix::ChatRole::System &&
            request.messages[1].role == infernix::ChatRole::User &&
            request.messages[2].role == infernix::ChatRole::Assistant &&
            request.messages[4].role == infernix::ChatRole::System &&
            request.messages[4].content.front().text == "Judge the last action against the rules.",
        "the classifier's mid-conversation System turn was not parsed role-faithfully");
    const infernix::PromptInput translated = prompt(request);
    failures += check(translated.messages.size() == 5 &&
                          translated.messages[4].role == infernix::ChatRole::System,
                      "PromptInput lowering lost or hoisted the mid-conversation System turn");
    return failures;
}

// Claude Code auto mode's server-side review additionally carries a safeguards object; Infernix
// ignores it like every field it does not implement, leaving the rest of the request untouched.
int test_auto_mode_server_review_safeguards_body() {
    Json body        = base_request();
    body["thinking"] = Json{{"type", "disabled"}};
    body["system"]   = "Review this action for approval.";
    body["messages"] =
        Json::array({Json{{"role", "user"}, {"content", "run the deploy script"}},
                     Json{{"role", "assistant"}, {"content", "deploying now"}},
                     Json{{"role", "user"}, {"content", "Was that within approval?"}},
                     Json{{"role", "system"}, {"content", "Approve or deny the last action."}}});
    body["safeguards"] =
        Json{{"rules", Json::array({"no-secrets"})}, {"future_check", Json{{"enabled", true}}}};
    body["context_management"] = Json{{"edits", Json::array()}};

    const AnthropicMessagesRequest reviewed = parse(body);
    Json plain                              = body;
    plain.erase("safeguards");
    plain.erase("context_management");
    const AnthropicMessagesRequest without = parse(plain);
    int failures =
        check(reviewed.model == without.model &&
                  reviewed.generation.messages.size() == without.generation.messages.size(),
              "safeguards review body was not parsed like the same request without them");
    failures +=
        check(reviewed.generation.messages.size() == 5 &&
                  reviewed.generation.messages[4].role == infernix::ChatRole::System &&
                  reviewed.generation.messages[4].content.front().text ==
                      "Approve or deny the last action.",
              "the review's mid-conversation System turn was altered by the safeguards fields");
    return failures;
}

} // namespace

int main() {
    int failures = 0;
    failures += test_constrained_decoding();
    failures += test_envelope_and_field_policy();
    failures += test_message_normalization();
    failures += test_attribution_system_block();
    failures += test_claude_code_prompt();
    failures += test_tool_history();
    failures += test_tool_result_media_note();
    failures += test_tools();
    failures += test_prompt_object_order();
    failures += test_thinking_and_count_tokens();
    failures += test_thinking_history_transport_metadata();
    failures += test_content_and_cache_hints();
    failures += test_aggregate_and_errors();
    failures += test_non_string_role_and_type();
    failures += test_timings();
    failures += test_tool_call_presentation();
    failures += test_streamed_tool_calls();
    failures += test_stream();
    failures += test_claude_code_usage_compat_stream();
    failures += test_hidden_reasoning_signature();
    failures += test_hidden_reasoning_round_trip();
    failures += test_late_thinking_stream();
    failures += test_auto_mode_classifier_body();
    failures += test_auto_mode_server_review_safeguards_body();
    failures += test_deferred_tool_declarations();
    failures += test_client_tool_references();
    failures += test_mid_conversation_tool_changes();
    failures += test_tool_search_execution();
    failures += test_tool_search_round_trip();
    failures += test_multi_round_cache_creation();
    failures += test_tool_search_history_errors();
    failures += test_between_tools_after_system_updates();
    failures += test_tool_search_effective_tools();
    failures += test_tool_search_stream();
    failures += test_tool_input_as_written();
    if (failures != 0) {
        std::cerr << failures << " Anthropic adapter checks failed\n";
        return 1;
    }
    std::cout << "Anthropic adapter checks passed\n";
    return 0;
}
