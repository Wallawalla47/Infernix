// Mistral 5's frontend (models/mistral5/frontend/frontend.h) on the checkpoint's tekken.json (CPU only): skips without
// INFERNIX_TEST_MISTRAL5_TEKKEN. The encoding itself is checked against mistral-common by the chat golden test; this
// one checks what the frontend adds: the reasoning-effort mapping (owner decision 2026-12-18) and its refusals, the
// model-written flags, the next turn's history departing where the next request does, a continued reasoning, tap
// hints, tool names, the refusals of what later slices build, and an output session reading a turn's call.

#include "models/mistral5/frontend/frontend.h"

#include "real_test_env.h"
#include "text/tokenizer.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace {

namespace m5 = infernix::models::mistral5;
using infernix::ChatMessage;
using infernix::ChatRole;
using infernix::PromptInput;
using infernix::ReasoningEffort;
using infernix::TokenId;
using TapKind = infernix::runtime::prefix_cache::TapHintKind;

int g_failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        ++g_failures;
        std::cerr << "FAIL: " << what << '\n';
    }
}

std::string read_file(const char* path) {
    std::ifstream in(path, std::ios::binary);
    std::ostringstream text;
    text << in.rdbuf();
    return text.str();
}

ChatMessage msg(ChatRole role, std::string text, std::string reasoning = {}) {
    ChatMessage m{.role = role, .reasoning_content = std::move(reasoning)};
    if (!text.empty()) { m.parts.push_back(infernix::MessagePart{.text = std::move(text)}); }
    return m;
}

ChatMessage call_reply(const std::string& id, const std::string& name) {
    ChatMessage m = msg(ChatRole::Assistant, "", "look it up");
    m.tool_calls.push_back(infernix::ToolCall{.id = id, .name = name, .arguments_json = R"({"city": "Paris"})"});
    return m;
}

ChatMessage tool_result(const std::string& id, std::string text) {
    ChatMessage m = msg(ChatRole::Tool, std::move(text));
    m.tool_call_id = id;
    return m;
}

const std::string kWeather =
    R"({"type": "function", "function": {"name": "get_weather", "description": "w", "parameters": {"type": "object"}}})";

template <class F>
std::string refusal(F&& f) {
    try {
        f();
    } catch (const std::exception& error) {
        return error.what();
    }
    return {};
}

// The native encoding of a text conversation with tools, written as a template.
const std::string kTemplate =
    "{{- bos_token }}{% set state = namespace(open=false) %}{% for m in messages %}"
    "{% if m.role == 'system' %}[SYSTEM_PROMPT]{{ m.content }}[/SYSTEM_PROMPT]"
    "{% elif m.role == 'user' %}{% if not state.open %}{% set state.open = true %}"
    "[MODEL_SETTINGS]{\"reasoning_effort\": \"{{ reasoning_effort }}\"}[/MODEL_SETTINGS]{% endif %}"
    "[INST]{% if m.content is string %}{{ m.content }}{% else %}{% for c in m.content %}"
    "{% if c.type == 'image' %}[IMG]{% else %}{{ c.text }}{% endif %}{% endfor %}{% endif %}[/INST]"
    "{% elif m.role == 'assistant' %}{% if m.reasoning_content %}[THINK]{{ m.reasoning_content }}[/THINK]{% endif %}"
    "{{ m.content }}{% for c in m.tool_calls or [] %}[TOOL_CALLS]{{ c.function.name }}[ARGS]"
    "{{ c.function.arguments | tojson }}{% endfor %}{{ eos_token }}"
    "{% elif m.role == 'tool' %}[TOOL_RESULTS]{{ m.content }}[/TOOL_RESULTS]{% endif %}{% endfor %}";

bool is_prefix(const std::vector<TokenId>& a, const std::vector<TokenId>& b) {
    return a.size() <= b.size() && std::equal(a.begin(), a.end(), b.begin());
}

} // namespace

int main() {
    const char* tekken_path = ::infernix::test::test_env("INFERNIX_TEST_MISTRAL5_TEKKEN");
    if (tekken_path == nullptr || *tekken_path == '\0') {
        std::cout << "skip: INFERNIX_TEST_MISTRAL5_TEKKEN is not set\n";
        return 77;
    }
    try {
        const std::string tekken_json = read_file(tekken_path);
        const auto tokenizer          = std::make_shared<const infernix::text::Tokenizer>(infernix::text::TokenizerResources{
            .tokenizer_json = tekken_json, .pipeline = infernix::text::TokenizerPipeline::Tekken});
        const m5::ChatTokens t        = m5::ChatTokens::of(*tokenizer);
        const m5::Frontend frontend({.tokenizer = tokenizer}, {.max_context = 4096, .thinking_budget_message = "Done."});
        const std::vector<ChatMessage> hi{msg(ChatRole::User, "hi")};
        {
            // Copy drafting's sources: a numbered tool listing as a call's JSON arguments spell it, beside an unchanged prompt.
            const m5::Frontend listed({.tokenizer = tokenizer},
                                      {.max_context = 4096, .thinking_budget_message = "Done.", .listings = true});
            const PromptInput input{.messages = {msg(ChatRole::User, "1: read\n2: the\n3: file"), call_reply("abc123def", "get_weather"),
                                                 tool_result("abc123def", "  9\tif x == \"a\":\n 10\t\treturn\n 11\t# [ARGS]\n")},
                                    .options  = {.tool_jsons = {kWeather}}};
            const auto a = frontend.prepare(input), b = listed.prepare(input);
            const std::vector<int> spelled = tokenizer->encode(R"(if x == \"a\":\n\treturn\n# [ARGS]\n)", {.parse_added_tokens = false});
            check(a.data().token_ids == b.data().token_ids && a.data().block_hashes == b.data().block_hashes && a.data().listings.empty(),
                  "listings leave the prompt as it is");
            check(b.data().listings == std::vector<std::vector<TokenId>>{spelled}, "a numbered listing's source");
        }

        // The effort mapping: each name gives the ids of its model setting; unset is high.
        const auto ids_at = [&](m5::Effort effort) {
            const std::vector<int> ids = m5::encode_chat(*tokenizer, t, {.messages = hi, .effort = effort});
            return std::vector<TokenId>(ids.begin(), ids.end());
        };
        const auto ids_for = [&](infernix::PromptOptions options) {
            return frontend.encode(PromptInput{.messages = hi, .options = std::move(options)}).ids;
        };
        const std::pair<ReasoningEffort, m5::Effort> mapping[] = {
            {ReasoningEffort::Minimal, m5::Effort::Low}, {ReasoningEffort::Low, m5::Effort::Low},
            {ReasoningEffort::Medium, m5::Effort::High}, {ReasoningEffort::High, m5::Effort::High},
            {ReasoningEffort::XHigh, m5::Effort::Max},   {ReasoningEffort::Max, m5::Effort::Max}};
        for (const auto& [name, effort] : mapping) {
            check(ids_for({.reasoning_effort = name}) == ids_at(effort),
                  "effort " + std::string(infernix::reasoning_effort_name(name)) + " -> " +
                      std::string(m5::effort_name(effort)));
        }
        check(ids_at(m5::Effort::Low) != ids_at(m5::Effort::High) && ids_at(m5::Effort::High) != ids_at(m5::Effort::Max),
              "the three settings differ");
        check(ids_for({}) == ids_at(m5::Effort::High), "unset effort is high");
        check(ids_for({.chat_template_kwargs_json = R"({"reasoning_effort": "xhigh"})"}) == ids_at(m5::Effort::Max),
              "kwargs effort");
        check(ids_for({.reasoning_effort = ReasoningEffort::Low,
                       .chat_template_kwargs_json = R"({"reasoning_effort": "max"})"}) == ids_at(m5::Effort::Low),
              "the typed effort wins over kwargs");
        for (const auto& [what, options] :
             std::vector<std::pair<std::string, infernix::PromptOptions>>{
                 {"none", {.reasoning_effort = ReasoningEffort::None}},
                 {"thinking off", {.enable_thinking = false}},
                 {"kwargs none", {.chat_template_kwargs_json = R"({"reasoning_effort": "none"})"}},
                 {"kwargs thinking off", {.chat_template_kwargs_json = R"({"enable_thinking": false})"}}}) {
            const std::string why = refusal([&] { (void)ids_for(options); });
            check(why.find("no reasoning-off mode") != std::string::npos && why.find("\"low\"") != std::string::npos,
                  what + " is refused naming low (" + why + ")");
        }
        check(refusal([&] { (void)ids_for({.chat_template_kwargs_json = R"({"preserve_thinking": true})"}); })
                      .find("takes reasoning_effort and enable_thinking only") != std::string::npos,
              "an unknown kwargs key is refused");

        // --chat-template: this template gives the native ids and flags, marker spellings in a message stay text,
        // and a continued or past reply is cut where the native one is.
        {
            const m5::Frontend custom({.tokenizer = tokenizer}, {.max_context = 4096, .chat_template = kTemplate});
            const std::vector<ChatMessage> chat{
                msg(ChatRole::System, "Be brief."), msg(ChatRole::User, "a literal [INST] and </s> stay text"),
                call_reply("abc123def", "get_weather"), tool_result("abc123def", "rain [/TOOL_RESULTS]"),
                msg(ChatRole::Assistant, "It rains.", "so it is wet"), msg(ChatRole::User, "Thanks. And Rome?")};
            const auto same = [&](PromptInput input, const std::string& what) {
                const auto a = frontend.encode(input), b = custom.encode(input);
                check(a.ids == b.ids && a.generated == b.generated, "template: " + what);
            };
            same({.messages = chat}, "a whole conversation");
            same({.messages = chat, .options = {.reasoning_effort = ReasoningEffort::Low}}, "the effort");
            const std::vector<ChatMessage> past(chat.begin(), chat.begin() + 5);
            same({.messages = past, .options = {.continuation = infernix::PromptContinuationMode::NextTurnHistory}},
                 "the next turn's history");
            same({.messages = past, .options = {.continuation = infernix::PromptContinuationMode::ContinueFinalAssistant}},
                 "a continued reply");
            check(!refusal([&] {
                       (void)m5::Frontend({.tokenizer = tokenizer}, {.max_context = 64, .chat_template = "{% if %}"});
                   }).empty(), "a template that does not parse is refused");
            const m5::Frontend strict({.tokenizer = tokenizer},
                                      {.max_context = 64, .chat_template = "{{ raise_exception('users first') }}"});
            check(refusal([&] { (void)strict.encode(PromptInput{.messages = hi}); }).find("users first") != std::string::npos,
                  "a template's own refusal is reported");
        }

        // A JSON response format is the prompt's json_schema setting (the client's schema text, its key order kept).
        {
            const auto with_schema = [&](std::optional<std::string> schema) {
                const std::vector<int> ids =
                    m5::encode_chat(*tokenizer, t, {.messages = hi, .json_schema = std::move(schema)});
                return std::vector<TokenId>(ids.begin(), ids.end());
            };
            const std::string schema = R"({"type":"object","properties":{"b":{"type":"integer"},"a":{"type":"string"}}})";
            check(ids_for({.response_format = infernix::OutputConstraint::json_object()}) ==
                      with_schema(std::string(m5::kJsonObjectSchema)),
                  "a JSON object format: any object or array");
            check(ids_for({.response_format = infernix::OutputConstraint::json_schema(schema)}) == with_schema(schema) &&
                      with_schema(schema) != with_schema(std::nullopt),
                  "a JSON schema format: its schema");
        }

        // What the model writes: each assistant message, its [THINK] through its </s>.
        const std::vector<ChatMessage> turns{msg(ChatRole::User, "weather?"), call_reply("abc123def", "get_weather"),
                                             tool_result("abc123def", "sunny"), msg(ChatRole::Assistant, "Sunny.", "ok")};
        {
            const infernix::ChatTokens chat =
                frontend.tokenize_chat(PromptInput{.messages = turns, .options = {.tool_jsons = {kWeather}}});
            std::vector<std::pair<std::size_t, std::size_t>> spans;
            for (std::size_t i = 0; i < chat.ids.size(); ++i) {
                if (chat.generated[i] != 0 && (i == 0 || chat.generated[i - 1] == 0)) { spans.emplace_back(i, i); }
                if (chat.generated[i] != 0) { spans.back().second = i + 1; }
            }
            bool ok = spans.size() == 2;
            for (const auto& [begin, end] : spans) {
                ok = ok && chat.ids[begin] == t.think && chat.ids[end - 1] == t.eos &&
                     (chat.ids[begin - 1] == t.inst_end || chat.ids[begin - 1] == t.tool_results_end);
            }
            check(ok, "two assistant spans, each [THINK] through </s>, after [/INST] or [/TOOL_RESULTS]");
        }

        // The next turn's history ends at the opener the next request continues from.
        {
            const std::vector<ChatMessage> answered{msg(ChatRole::User, "q"), msg(ChatRole::Assistant, "A.", "r")};
            const auto history = frontend.encode(PromptInput{
                .messages = answered, .options = {.continuation = infernix::PromptContinuationMode::NextTurnHistory}});
            std::vector<ChatMessage> next = answered;
            next.push_back(msg(ChatRole::User, "and then?"));
            const auto request = frontend.encode(PromptInput{.messages = next});
            check(history.ids.back() == t.inst && is_prefix(history.ids, request.ids) &&
                      request.ids[history.ids.size()] != t.inst_end,
                  "history after a reply ends at the next [INST], a prefix of the next request");
        }
        {
            const std::vector<ChatMessage> calling{msg(ChatRole::User, "q"), call_reply("abc123def", "get_weather")};
            const infernix::PromptOptions tools{.tool_jsons = {kWeather}};
            infernix::PromptOptions history_options = tools;
            history_options.continuation           = infernix::PromptContinuationMode::NextTurnHistory;
            const auto history = frontend.encode(PromptInput{.messages = calling, .options = history_options});
            std::vector<ChatMessage> next = calling;
            next.push_back(tool_result("abc123def", "sunny"));
            const auto request = frontend.encode(PromptInput{.messages = next, .options = tools});
            check(history.ids.back() == t.tool_results && is_prefix(history.ids, request.ids),
                  "history after a call ends at [TOOL_RESULTS], a prefix of the next request");
        }

        // A continued final message holding reasoning alone starts the turn in reasoning; with text it does not.
        {
            const auto continued = [&](ChatMessage last) {
                return frontend.prepare(
                    PromptInput{.messages = {msg(ChatRole::User, "q"), std::move(last)},
                                .options  = {.continuation = infernix::PromptContinuationMode::ContinueFinalAssistant}});
            };
            const auto open = continued(msg(ChatRole::Assistant, "", "thinking so far"));
            check(open.summary().starts_in_reasoning && open.data().reasoning_opened, "continued reasoning is open");
            check(std::any_of(open.data().tap_hints.begin(), open.data().tap_hints.end(),
                              [](const auto& h) { return h.kind == TapKind::GenerationOpener; }),
                  "a continued message's start is the generation opener");
            const auto text = continued(msg(ChatRole::Assistant, "The answer is", "done"));
            check(!text.summary().starts_in_reasoning && text.summary().opens_reasoning, "continued text is content");
        }

        {
            PromptInput chat{.messages = {msg(ChatRole::User, "q"), msg(ChatRole::Assistant, "A.", "old reasoning"),
                                          msg(ChatRole::User, "more"), msg(ChatRole::Assistant, "B."), msg(ChatRole::User, "why?")}};
            check(frontend.prepare(chat).data().history == m5::ReplyHistory::Answer, "older reasoning counted as recent");
            chat.messages[3].reasoning_content = "recent";
            check(frontend.prepare(chat).data().history == m5::ReplyHistory::WithReasoning, "recent reasoning missed");
            chat.options.tool_jsons = {kWeather};
            check(frontend.prepare(chat).data().history == m5::ReplyHistory::Unknown, "assumed a tool exchange would preserve reasoning");
        }

        // Tap hints: the model settings' start (Structural), the leading system block's end, each message's start.
        {
            const auto prompt = frontend.prepare(PromptInput{
                .messages = {msg(ChatRole::System, "be brief"), msg(ChatRole::User, "q"), msg(ChatRole::Assistant, "A.", "r"),
                             msg(ChatRole::User, "more")},
                .options  = {.tool_jsons = {kWeather}}});
            const auto ids  = prompt.token_ids();
            const auto has  = [&](TokenId token, TapKind kind) {
                return std::any_of(prompt.data().tap_hints.begin(), prompt.data().tap_hints.end(), [&](const auto& h) {
                    return h.kind == kind && ids[h.position] == token;
                });
            };
            check(has(t.settings, TapKind::Structural) && has(t.tools, TapKind::Structural), "structural taps");
            check(has(t.think, TapKind::MessageBoundary) && has(t.inst, TapKind::MessageBoundary), "message taps");
            check(prompt.data().block_hashes.size() == ids.size() / 64, "one prefix key a full block");
        }

        // Tool names: listed minus withdrawn, then deferred; none without tools.
        {
            const std::string other =
                R"({"type": "function", "function": {"name": "other", "parameters": {"type": "object"}}})";
            const auto prompt = frontend.prepare(PromptInput{
                .messages = hi,
                .options  = {.tool_jsons = {kWeather, other}, .deferred_tool_jsons = {R"({"type": "function", "function": {"name": "later"}})"}, .withdrawn_tool_names = {"other"}}});
            const auto& names = prompt.data().tools->names;
            check(names.size() == 2 && names.contains("get_weather") && names.contains("later"), "callable names");
            check(frontend.prepare(PromptInput{.messages = hi}).data().tools == nullptr, "no tools, nothing callable");
        }

        // A client that keeps tools of its own gets free calls to any name it can send back, of the length its protocol gives.
        {
            const auto prompt = frontend.prepare(PromptInput{.messages = hi, .options = {.tool_jsons = {kWeather}, .open_tool_names = true}});
            const auto calls = [&](const std::string& name) {
                auto session = frontend.make_output_session(prompt, {}, {.tool_name_max_length = 200}, {}, {},
                                                            {.constraints = infernix::ToolConstraintMode::Automatic});
                std::vector<TokenId> turn{t.tool_calls};
                for (const TokenId id : frontend.tokenize_text(name)) { turn.push_back(id); }
                turn.push_back(t.args);
                for (const TokenId id : frontend.tokenize_text("{}")) { turn.push_back(id); }
                turn.push_back(t.eos);
                (void)session.preview_model(turn, 1000, infernix::FinishReason::OutputLimit);
                (void)session.commit_preview();
                return session.take_tool_calls().size();
            };
            check(calls("get_weather") == 1 && calls("mcp__a__b") == 1 && calls(std::string(200, 'n')) == 1, "a call the client can send back");
            check(calls("functions.get_weather") == 0 && calls(std::string(201, 'n')) == 0, "a call the client cannot send back");
        }

        // Tools a message loads are written where they arrive, in [AVAILABLE_TOOLS]' JSON, and later turns are accepted.
        {
            const std::string late = R"({"type": "function", "function": {"name": "late_tool", "description": "Runs late.", "parameters": {"type": "object"}}})";
            PromptInput input{.messages = {msg(ChatRole::User, "q"), call_reply("abc123def", "get_weather"), tool_result("abc123def", "one match")},
                              .options  = {.tool_jsons = {kWeather}, .deferred_tool_jsons = {late}}};
            const PromptInput without = input;
            infernix::MessagePart part;
            part.kind       = infernix::MessagePartKind::LoadedTools;
            part.tool_jsons = {late};
            input.messages.back().parts.push_back(part);
            const m5::Frontend custom({.tokenizer = tokenizer}, {.max_context = 4096, .chat_template = kTemplate});
            for (const m5::Frontend* f : {&frontend, &custom}) {
                const auto before = f->encode(without).ids;
                const auto ids    = f->encode(input).ids;
                const auto text   = f->detokenize_bytes(ids);
                check(text.find("one match\n\nThese tools are now also available:\n[{\"type\": \"function\", \"function\": {\"name\": "
                                "\"late_tool\", \"description\": \"Runs late.\"") != std::string::npos,
                      "a loaded tool is declared in the message that brings it");
                check(std::equal(before.begin(), before.end() - 1, ids.begin()), "a loaded tool changed the prompt before it");
                PromptInput next = input;
                next.messages.push_back(msg(ChatRole::Assistant, "Done.", "ok"));
                next.messages.push_back(msg(ChatRole::User, "again"));
                check(is_prefix(ids, f->encode(next).ids), "a later turn continues the prompt");
            }
        }

        // A system or developer message after a tool result or a reply keeps its text and place under the user role; elsewhere it
        // stays a system message.
        {
            const auto body = [&](std::vector<ChatMessage> messages) {
                return frontend.encode(PromptInput{.messages = std::move(messages), .options = {.tool_jsons = {kWeather}}}).ids;
            };
            const std::vector<ChatMessage> called{msg(ChatRole::User, "q"), call_reply("abc123def", "get_weather"), tool_result("abc123def", "sunny")};
            const std::vector<ChatMessage> replied{msg(ChatRole::User, "q"), msg(ChatRole::Assistant, "A.", "r")};
            for (const auto& history : {called, replied}) {
                for (const ChatRole role : {ChatRole::System, ChatRole::Developer}) {
                    auto with = history, as_user = history;
                    with.push_back(msg(role, "Mind the budget."));
                    as_user.push_back(msg(ChatRole::User, "Mind the budget."));
                    check(body(with) == body(as_user), "an instruction after a tool result or a reply is a user message");
                    with.push_back(msg(ChatRole::User, "Go on."));
                    as_user.push_back(msg(ChatRole::User, "Go on."));
                    check(body(with) == body(as_user), "a user message after it");
                }
            }
            const auto kept = body({msg(ChatRole::User, "q"), msg(ChatRole::System, "Mind the budget.")});
            check(std::find(kept.begin(), kept.end(), t.system) != kept.end(), "an instruction after a user message stays one");
        }

        // A reply that was only thinking comes back without content: the conversation goes on as if it were not there.
        {
            const auto body = [&](std::vector<ChatMessage> messages) {
                try {
                    return frontend.encode(PromptInput{.messages = std::move(messages), .options = {.tool_jsons = {kWeather}}}).ids;
                } catch (const std::exception& error) {
                    std::cerr << error.what() << '\n';
                    return std::vector<TokenId>{};
                }
            };
            ChatMessage text = msg(ChatRole::Assistant, "");
            text.parts.push_back(infernix::MessagePart{.text = {}});
            const ChatMessage ask = msg(ChatRole::User, "q"), next = msg(ChatRole::User, "again"), note = msg(ChatRole::System, "Be brief.");
            const ChatMessage call = call_reply("abc123def", "get_weather"), result = tool_result("abc123def", "sunny");
            const ChatMessage answer = msg(ChatRole::Assistant, "A.", "r");
            for (const ChatMessage& empty : {msg(ChatRole::Assistant, ""), text}) {
                const std::pair<std::vector<ChatMessage>, std::vector<ChatMessage>> histories[] = {
                    {{ask, empty, next}, {ask, next}},
                    {{ask, empty}, {ask}},
                    {{ask, call, result, empty, next}, {ask, call, result, next}},
                    {{ask, empty, note, next}, {ask, note, next}},
                    {{ask, answer, empty, note, next}, {ask, answer, note, next}}};
                for (const auto& [with, without] : histories) {
                    const auto ids = body(with);
                    check(!ids.empty() && ids == body(without), "a conversation with an empty reply");
                }
            }
            // The last message of a continuation is the reply itself.
            check(!refusal([&] {
                       (void)frontend.encode(PromptInput{
                           .messages = {ask, text}, .options = {.continuation = infernix::PromptContinuationMode::ContinueFinalAssistant}});
                   }).empty(),
                  "an empty message to continue");
        }

        // Histories the APIs accept whose calls and results do not pair one to one, as the publisher's validation asks.
        {
            const auto body = [&](std::vector<ChatMessage> messages) {
                try {
                    return frontend.encode(PromptInput{.messages = std::move(messages), .options = {.tool_jsons = {kWeather}}}).ids;
                } catch (const std::exception& error) {
                    std::cerr << error.what() << '\n';
                    return std::vector<TokenId>{};
                }
            };
            const auto same = [&](std::vector<ChatMessage> given, std::vector<ChatMessage> encoded, const std::string& what) {
                const auto ids = body(std::move(given));
                check(!ids.empty() && ids == body(std::move(encoded)), "a history " + what);
            };
            const auto calls = [](std::vector<infernix::ToolCall> list) {
                ChatMessage m = msg(ChatRole::Assistant, "", "look it up");
                m.tool_calls  = std::move(list);
                return m;
            };
            const std::string paris = R"({"city": "Paris"})", rome = R"({"city": "Rome"})";
            const ChatMessage ask = msg(ChatRole::User, "q"), next = msg(ChatRole::User, "again"), rule = msg(ChatRole::System, "Be brief.");
            const ChatMessage answer = msg(ChatRole::Assistant, "A.", "r");
            const ChatMessage both   = calls({{"a", "get_weather", paris}, {"b", "get_weather", rome}});

            // A trimmed conversation: its first results keep their place under the user role.
            same({tool_result("a", "sunny"), tool_result("b", "rain"), next},
                 {msg(ChatRole::User, "sunny"), msg(ChatRole::User, "rain"), next}, "that begins with results");
            same({rule, tool_result("a", "sunny"), next}, {rule, msg(ChatRole::User, "sunny"), next},
                 "that begins with a system message and a result");
            same({tool_result("a", "sunny"), answer, next}, {msg(ChatRole::User, "sunny"), answer, next},
                 "that begins with a result and its answer");

            // The legacy function calls have no id.
            const ChatMessage first = calls({{"", "get_weather", paris}}), second = calls({{"", "get_weather", rome}});
            same({ask, first, tool_result("", "sunny"), second, tool_result("", "rain"), answer, next},
                 {ask, calls({{"a", "get_weather", paris}}), tool_result("a", "sunny"), calls({{"b", "get_weather", rome}}),
                  tool_result("b", "rain"), answer, next},
                 "of legacy function calls");
            same({ask, calls({{"", "get_weather", paris}, {"b", "get_weather", rome}}), tool_result("b", "rain"), tool_result("", "sunny")},
                 {ask, both, tool_result("a", "sunny"), tool_result("b", "rain")}, "of a call without an id beside one with");

            same({ask, calls({{"a", "get_weather", ""}}), tool_result("a", "sunny")},
                 {ask, calls({{"a", "get_weather", "{}"}}), tool_result("a", "sunny")}, "with empty arguments");

            // Calls nobody answered have an empty result.
            same({ask, both, tool_result("a", "sunny"), next}, {ask, both, tool_result("a", "sunny"), tool_result("b", ""), next},
                 "of two calls and one result");
            same({ask, both, tool_result("a", "sunny"), answer, next},
                 {ask, both, tool_result("a", "sunny"), tool_result("b", ""), answer, next}, "of two calls, one result and an answer");
            same({ask, both, next}, {ask, both, tool_result("a", ""), tool_result("b", ""), next}, "of calls without a result");

            // A new reply after a finished one (Responses' previous_response_id without input).
            same({ask, answer}, {ask, answer, msg(ChatRole::User, "")}, "that ends with a reply");
            same({ask, both}, {ask, both, tool_result("a", ""), tool_result("b", "")}, "that ends with calls");

            // The idle prefill of such a conversation is where its next request begins, and a chat to score ends as it was given.
            const std::vector<ChatMessage> past{ask, both, tool_result("a", "sunny"), next, answer};
            auto later = past;
            later.push_back(next);
            const auto history = frontend.encode(PromptInput{
                .messages = past,
                .options  = {.continuation = infernix::PromptContinuationMode::NextTurnHistory, .tool_jsons = {kWeather}}});
            check(is_prefix(history.ids, body(later)), "the next turn of a history with an unanswered call");
            for (const auto& chat : {std::vector<ChatMessage>{ask, both}, std::vector<ChatMessage>{ask, both, next}}) {
                const auto scored = frontend.tokenize_chat(PromptInput{.messages = chat, .options = {.tool_jsons = {kWeather}}});
                check(std::find(scored.ids.begin(), scored.ids.end(), t.tool_results) == scored.ids.end(), "a scored chat got a result");
            }
        }

        // Null members of a tool are absent ones.
        {
            const auto with = [&](const std::string& tool) {
                return frontend.encode(PromptInput{.messages = hi, .options = {.tool_jsons = {tool}}}).ids;
            };
            check(with(R"({"type": "function", "function": {"name": "t", "description": null, "parameters": null, "strict": null}})") ==
                      with(R"({"type": "function", "function": {"name": "t"}})"),
                  "null members of a tool");
        }

        // A tool's name as long as the APIs take it (256), declared and in a call; one longer is refused by name.
        {
            const auto encoded = [&](std::size_t length) {
                const std::string name(length, 'n');
                infernix::ChatMessage call{.role = ChatRole::Assistant};
                call.tool_calls = {{.id = "abc123def", .name = name, .arguments_json = "{}"}};
                const std::vector<infernix::ChatMessage> turns{hi.front(), std::move(call), tool_result("abc123def", "done")};
                return frontend.encode(PromptInput{.messages = turns,
                                                   .options  = {.tool_jsons = {R"({"type": "function", "function": {"name": ")" + name + "\"}}"}}}).ids;
            };
            check(!encoded(65).empty() && !encoded(256).empty(), "a tool name past the publisher's 64 characters");
            std::string refusal;
            try {
                (void)encoded(257);
            } catch (const std::exception& error) { refusal = error.what(); }
            check(refusal.find(std::string(257, 'n')) != std::string::npos && refusal.find("256") != std::string::npos,
                  "a longer one is refused by its name: " + refusal);
        }

        // Refusals of what later slices build, and the context limit.
        {
            // The answer opener (/v1/decide; owner decision 2026-12-18): the empty [THINK][/THINK] ends the prompt;
            // thinking off is accepted there, at the setting low.
            const auto opened = frontend.prepare(
                PromptInput{.messages = hi, .options = {.enable_thinking = false, .open_answer = true}});
            std::vector<TokenId> expected = ids_at(m5::Effort::Low);
            expected.insert(expected.end(), {t.think, t.think_end});
            check(std::vector<TokenId>(opened.token_ids().begin(), opened.token_ids().end()) == expected,
                  "an opened answer: the low setting, then [THINK][/THINK]");
            check(!opened.summary().opens_reasoning && !opened.summary().starts_in_reasoning,
                  "an opened answer's reasoning is over");
            std::vector<TokenId> at_max = ids_at(m5::Effort::Max);
            at_max.insert(at_max.end(), {t.think, t.think_end});
            check(frontend.encode(PromptInput{.messages = hi,
                                              .options  = {.reasoning_effort = ReasoningEffort::XHigh, .open_answer = true}})
                          .ids == at_max,
                  "an opened answer keeps an explicit effort");
            check(!refusal([&] {
                       (void)frontend.prepare(PromptInput{
                           .messages = {msg(ChatRole::User, "q"), msg(ChatRole::Assistant, "A")},
                           .options  = {.continuation = infernix::PromptContinuationMode::ContinueFinalAssistant,
                                        .open_answer  = true}});
                   }).empty(),
                  "an opened answer of a continued message is refused");
            check(!refusal([&] {
                       (void)frontend.make_output_session(opened, {}, {}, {}, infernix::OutputConstraint::json_object(),
                                                          {.constraints = infernix::ToolConstraintMode::Automatic});
                   }).empty(),
                  "an output constraint beside an opened answer is refused");
            auto session = frontend.make_output_session(opened, {});
            const auto ban = session.reasoning_ban();
            check(ban.close == t.think && ban.ends[0] == t.think, "an opened answer bans [THINK]");
            std::vector<TokenId> answer = frontend.tokenize_text("Yes");
            answer.push_back(t.eos);
            const auto decision = session.preview_model(answer, 100, infernix::FinishReason::OutputLimit);
            std::string content, reasoning;
            for (const auto& delta : session.commit_preview()) {
                (delta.channel == infernix::OutputChannel::Content ? content : reasoning) += delta.text;
            }
            check(decision.finish_reason == infernix::FinishReason::StopToken && content == "Yes" && reasoning.empty(),
                  "an opened answer's reply is its answer");
            ChatMessage image = msg(ChatRole::User, "see");
            image.parts.push_back(infernix::MessagePart{.kind = infernix::MessagePartKind::Media});
            check(!refusal([&] { (void)frontend.prepare(PromptInput{.messages = {image}}); }).empty(), "images are refused");
            const m5::Frontend small({.tokenizer = tokenizer}, {.max_context = 8});
            check(!refusal([&] { (void)small.prepare(PromptInput{.messages = {msg(ChatRole::User, std::string(200, 'x'))}}); })
                       .empty(),
                  "a prompt past the context is refused");
            const auto prompt = frontend.prepare(PromptInput{.messages = hi, .options = {.tool_jsons = {kWeather}}});
            check(frontend.make_output_session(prompt, {}).constrained(),
                  "Basic-protected calls (the default) take the constrained route");
            check(frontend
                      .make_output_session(prompt, {}, {}, {}, infernix::OutputConstraint::json_object(),
                                           {.constraints = infernix::ToolConstraintMode::Automatic})
                      .constrained(),
                  "an output constraint takes the constrained route");
            check(!frontend.make_output_session(prompt, {}, {}, {}, {},
                                                {.constraints = infernix::ToolConstraintMode::Automatic})
                       .constrained(),
                  "Automatic calls of non-strict tools are free");
        }

        // Defaults: </s> stops; the card's sampling for every effort; the budget's close.
        check(frontend.default_stop_policy().token_ids == std::vector<TokenId>{t.eos}, "</s> stops");
        const auto& s = frontend.sampling_defaults().thinking;
        check(s.temperature == 1.0F && s.top_p == 1.0F && s.min_p == 0.005F && s.top_k == 0 &&
                  frontend.sampling_defaults().full_vocabulary,
              "the card's sampling");
        check(frontend.thinking_close_tokens() == 1 + frontend.tokenize_text("Done.").size() + 1 + 1,
              "the budget's close: [THINK], the message, [/THINK], one token");

        // An output session over a turn that reasons, then calls a declared tool (Automatic: the free route).
        {
            const auto prompt = frontend.prepare(PromptInput{.messages = hi, .options = {.tool_jsons = {kWeather}}});
            auto session      = frontend.make_output_session(prompt, {}, {}, {}, {},
                                                             {.constraints = infernix::ToolConstraintMode::Automatic});
            std::vector<TokenId> turn{t.think};
            const auto add = [&](const std::string& text) {
                const auto ids = frontend.tokenize_text(text);
                turn.insert(turn.end(), ids.begin(), ids.end());
            };
            add("check");
            turn.push_back(t.think_end);
            turn.push_back(t.tool_calls);
            add("get_weather");
            turn.push_back(t.args);
            add(R"({"city": "Paris"})");
            turn.push_back(t.eos);
            const auto decision =
                session.preview_model(turn, 1000, infernix::FinishReason::OutputLimit);
            std::string reasoning;
            for (const auto& delta : session.commit_preview()) {
                if (delta.channel == infernix::OutputChannel::Reasoning) { reasoning += delta.text; }
            }
            const auto calls = session.take_tool_calls();
            check(decision.finish_reason == infernix::FinishReason::StopToken && reasoning == "check" &&
                      calls.size() == 1 && calls[0].name == "get_weather" &&
                      calls[0].arguments_json == R"({"city": "Paris"})",
                  "the session reads the reasoning and the call");
        }
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    if (g_failures != 0) {
        std::cerr << g_failures << " Mistral 5 frontend checks failed\n";
        return 1;
    }
    std::cout << "Mistral 5 frontend: efforts, model-written flags, next-turn history, continuation, taps, tools, "
                 "refusals, defaults, a session's call\n";
    return 0;
}
