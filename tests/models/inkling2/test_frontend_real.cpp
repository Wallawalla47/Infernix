// Inkling 2's frontend (src/models/inkling2/frontend/frontend.h) on the real tokenizer and the official template:
// 1. Requests: every golden conversation of tests/fixtures/inkling2/chat_template_golden.json that the Engine's
//    request types can carry (no per-message names) converted to a PromptInput (parts, reasoning, calls with their
//    arguments as JSON text, tool results by call id, declared tools, a named effort or a numeric one through
//    chat_template_kwargs) renders to Hugging Face's ids; the conversation that spells markers in client text holds
//    its twin's added tokens.
// 2. Echo: a generated turn (tests/fixtures/inkling2/output_session_golden.json) parsed by the output session and
//    sent back as the assistant message of the history renders the prompt's ids followed by the generated ids where
//    the model wrote the template's canonical form, and tokenize_chat marks exactly the reply's ids as generated; the
//    first differing position is reported otherwise (it decides where a next turn's prefix reuse ends).
//    Next-turn history: the idle pass's prompt (after a text reply and after a tool call) is a prefix of the next
//    request's and ends with that request's next message opener right after the reply's end of turn.
// 3. Refusals: images without --vision, continuation modes, a required tool choice without tools; constrained output
//    and strict tools accepted; context length.
// 4. Images with --vision (tests/fixtures/inkling2/vision_golden.json's PNGs): placeholder expansion and order, a
//    placeholder typed in client text, the summary's sizes, the expanded context check, video refused.
//
//   INFERNIX_TEST_INKLING_TOKENIZER_DIR  tokenizer.json, tokenizer_config.json and generation_config.json

#include "real_test_env.h"
#include "media/decode/decode.h"
#include "models/inkling2/frontend/frontend.h"
#include "text/tokenizer.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

namespace {

using Json = nlohmann::ordered_json;
namespace ink = infernix::models::inkling2;
using infernix::ChatMessage;
using infernix::ChatRole;
using infernix::PromptInput;
using infernix::TokenId;

std::string read_file(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) { throw std::runtime_error("cannot open " + path.string()); }
    std::ostringstream contents;
    contents << file.rdbuf();
    return contents.str();
}

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::cerr << "FAIL: " << what << '\n';
    }
}

std::optional<infernix::ReasoningEffort> effort_named(const std::string& name) {
    using E = infernix::ReasoningEffort;
    for (const E e : {E::None, E::Minimal, E::Low, E::Medium, E::High, E::XHigh, E::Max}) {
        if (infernix::reasoning_effort_name(e) == name) { return e; }
    }
    return std::nullopt;
}

// A golden context as the Engine's request types carry it; nullopt when it uses a field they lack.
std::optional<PromptInput> request_of(const Json& context) {
    PromptInput input;
    for (const Json& m : context.at("messages")) {
        if (m.contains("name")) { return std::nullopt; }
        ChatMessage message;
        const std::string role = m.at("role").get<std::string>();
        message.role = role == "system" ? ChatRole::System
                     : role == "user"   ? ChatRole::User
                     : role == "tool"   ? ChatRole::Tool
                                        : ChatRole::Assistant;
        const Json& content = m.contains("content") ? m.at("content") : Json("");
        if (content.is_string()) {
            message.parts.push_back({.text = content.get<std::string>()});
        } else {
            for (const Json& part : content) {
                message.parts.push_back({.text = part.is_string() ? part.get<std::string>() : part.at("text").get<std::string>()});
            }
        }
        if (m.contains("reasoning_content")) { message.reasoning_content = m.at("reasoning_content").get<std::string>(); }
        if (m.contains("tool_call_id")) { message.tool_call_id = m.at("tool_call_id").get<std::string>(); }
        if (m.contains("tool_calls")) {
            for (const Json& call : m.at("tool_calls")) {
                message.tool_calls.push_back({.id             = call.value("id", ""),
                                              .name           = call.at("function").at("name").get<std::string>(),
                                              .arguments_json = call.at("function").at("arguments").dump()});
            }
        }
        input.messages.push_back(std::move(message));
    }
    if (context.contains("tools")) {
        for (const Json& tool : context.at("tools")) { input.options.tool_jsons.push_back(tool.dump()); }
    }
    if (context.contains("reasoning_effort")) {
        const Json& effort = context.at("reasoning_effort");
        if (effort.is_string() && effort_named(effort.get<std::string>())) {
            input.options.reasoning_effort = effort_named(effort.get<std::string>());
        } else {
            input.options.chat_template_kwargs_json = Json{{"reasoning_effort", effort}}.dump();
        }
    }
    return input;
}

std::map<int, int> added_counts(const infernix::text::Tokenizer& tokenizer, const std::vector<TokenId>& ids) {
    std::map<int, int> counts;
    for (const int id : ids) {
        if (tokenizer.is_special_token(id)) { ++counts[id]; }
    }
    return counts;
}

bool throws(const std::function<void()>& body) {
    try {
        body();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

} // namespace

int main() {
    const char* directory = ::infernix::test::test_env("INFERNIX_TEST_INKLING_TOKENIZER_DIR");
    if (directory == nullptr || *directory == '\0') {
        std::cout << "skip: INFERNIX_TEST_INKLING_TOKENIZER_DIR is not set\n";
        return 77;
    }
    try {
        const std::filesystem::path root(directory), source(INFERNIX_SOURCE_DIR);
        const std::string tokenizer_json = read_file(root / "tokenizer.json");
        const std::string config         = read_file(root / "tokenizer_config.json");
        const std::string generation     = read_file(root / "generation_config.json");
        const std::string chat_template  = read_file(source / "tools" / "chat_templates" / "inkling2.jinja");
        auto tokenizer = std::make_shared<const infernix::text::Tokenizer>(infernix::text::TokenizerResources{
            .tokenizer_json         = tokenizer_json,
            .tokenizer_config_json  = config,
            .generation_config_json = generation,
            .pipeline               = infernix::text::TokenizerPipeline::Inkling});
        const ink::FrontendResources resources{.tokenizer_json         = tokenizer_json,
                                               .tokenizer_config_json  = config,
                                               .chat_template_jinja    = chat_template,
                                               .generation_config_json = generation,
                                               .tokenizer              = tokenizer};
        const ink::Frontend frontend(resources, {.max_context = 8192});

        // 1. Requests against Hugging Face's ids.
        const Json templates = Json::parse(read_file(source / "tests" / "fixtures" / "inkling2" / "chat_template_golden.json"));
        std::map<std::string, std::vector<TokenId>> ids_by_name;
        int compared = 0, skipped = 0;
        for (const Json& c : templates.at("cases")) {
            const std::string name = c.at("name").get<std::string>();
            const auto input       = request_of(c.at("context"));
            if (!input) {
                ++skipped;
                continue;
            }
            const auto rendered = frontend.render(*input, 1U << 20);
            ids_by_name[name]   = rendered.ids;
            check(rendered.text == c.at("expected").get<std::string>(), name + ": text differs from transformers'");
            if (c.contains("spoof_of")) { continue; }
            ++compared;
            check(rendered.ids == c.at("ids").get<std::vector<TokenId>>(), name + ": ids differ from Hugging Face's");
        }
        for (const Json& c : templates.at("cases")) {
            if (!c.contains("spoof_of")) { continue; }
            const std::string name = c.at("name").get<std::string>(), twin = c.at("spoof_of").get<std::string>();
            // A spoof that names a message (its header spelling markers) has no request form: the template-level
            // test (infernix_inkling2_prompt_real_test) covers it.
            if (!ids_by_name.contains(name) || !ids_by_name.contains(twin)) { continue; }
            check(added_counts(*tokenizer, ids_by_name[name]) == added_counts(*tokenizer, ids_by_name[twin]),
                  name + ": client text became added tokens");
        }
        std::cout << compared << " requests render Hugging Face's ids (" << skipped
                  << " golden conversations use per-message names the request types lack)\n";

        // 2. Echo of generated turns.
        const Json outputs = Json::parse(read_file(source / "tests" / "fixtures" / "inkling2" / "output_session_golden.json"));
        PromptInput question;
        question.messages.push_back({.role = ChatRole::User, .parts = {{.text = "What is the weather?"}}});
        int echoed = 0, cases = 0;
        for (const Json& c : outputs.at("cases")) {
            const std::string name = c.at("name").get<std::string>();
            const auto generated   = c.at("ids").get<std::vector<TokenId>>();
            if (generated.empty() || generated.back() != tokenizer->find_added_token("<|content_model_end_sampling|>")->id) {
                continue; // a turn the limit cut has no history form
            }
            PromptInput prompt = question;
            if (c.at("tools").is_array()) {
                for (const Json& tool : c.at("tools")) {
                    prompt.options.tool_jsons.push_back(
                        Json{{"type", "function"}, {"function", {{"name", tool}, {"description", ""}}}}.dump());
                }
            }
            const ink::PreparedPrompt prepared = frontend.prepare(prompt);
            // The free route: the goldens are parser cases (stray text, named headers), not turns a grammar admits.
            ink::OutputSession session = frontend.make_output_session(
                prepared, {}, {}, {}, {}, {.constraints = infernix::ToolConstraintMode::Automatic});
            const auto decision = session.preview_model(generated, 1U << 20, infernix::FinishReason::OutputLimit);
            ChatMessage reply{.role = ChatRole::Assistant};
            std::string content;
            for (const auto& delta : session.commit_preview()) {
                (delta.channel == infernix::OutputChannel::Reasoning ? reply.reasoning_content : content) += delta.text;
            }
            reply.parts.push_back({.text = content});
            for (const auto& call : session.take_tool_calls()) {
                reply.tool_calls.push_back({.id = "", .name = call.name, .arguments_json = call.arguments_json});
            }
            check(decision.accepted_tokens == generated.size(), name + ": the turn ends at its stop token");
            PromptInput history = prompt;
            history.messages.push_back(reply);
            std::vector<TokenId> expected(prepared.token_ids().begin(), prepared.token_ids().end());
            expected.insert(expected.end(), generated.begin(), generated.end());
            const auto again = frontend.render(history, 1U << 20).ids;
            ++cases;
            std::size_t at = 0;
            while (at < again.size() && at < expected.size() && again[at] == expected[at]) { ++at; }
            if (again == expected) {
                ++echoed;
                // The history's generated mask covers exactly the reply's ids.
                const infernix::ChatTokens chat = frontend.tokenize_chat(history);
                bool mask = chat.ids == again && chat.generated.size() == again.size();
                for (std::size_t i = 0; mask && i < again.size(); ++i) {
                    mask = chat.generated[i] == (i >= prepared.token_ids().size() ? 1 : 0);
                }
                check(mask, name + ": tokenize_chat marks exactly the reply's ids as generated");
            } else {
                std::cout << "  echo of \"" << name << "\": the history departs at generated position "
                          << (at - prepared.token_ids().size()) << " of " << generated.size() << '\n';
            }
        }
        std::cout << echoed << " of " << cases << " generated turns echo token for token\n";

        // PromptOptions::open_answer: the answer opener the frontend appends (<|message_model|><|content_text|>) is
        // prompt text, not generated; a historical assistant turn's tokens stay generated. After a user turn and
        // after a tool result (a tool continuation), and a completed assistant turn.
        {
            const TokenId model_opener = tokenizer->find_added_token("<|message_model|>")->id;
            const TokenId content_text = tokenizer->find_added_token("<|content_text|>")->id;
            PromptInput tool_turn      = question;
            ChatMessage call{.role = ChatRole::Assistant};
            call.parts.push_back({.text = "Checking."});
            call.tool_calls.push_back({.id = "call_0", .name = "get_forecast", .arguments_json = R"({"city":"Oslo"})"});
            ChatMessage result{.role = ChatRole::Tool};
            result.parts.push_back({.text = "Rain, 12 C."});
            result.tool_call_id = "call_0";
            tool_turn.messages.push_back(call);
            tool_turn.messages.push_back(result);
            PromptInput completed = question;
            completed.messages.push_back({.role = ChatRole::Assistant, .parts = {{.text = "It will rain."}}});
            completed.messages.push_back({.role = ChatRole::User, .parts = {{.text = "And tomorrow?"}}});
            const std::map<std::string, PromptInput*> chats{{"after a user turn", &question},
                                                            {"after a tool result", &tool_turn},
                                                            {"after a completed assistant turn", &completed}};
            for (const auto& [name, chat] : chats) {
                PromptInput opened       = *chat;
                opened.options.open_answer = true;
                const infernix::ChatTokens with = frontend.tokenize_chat(opened);
                const infernix::ChatTokens without = frontend.tokenize_chat(*chat);
                const std::size_t n = with.ids.size();
                check(n >= 2 && with.ids[n - 2] == model_opener && with.ids[n - 1] == content_text &&
                          with.generated.size() == n && with.generated[n - 2] == 0 && with.generated[n - 1] == 0,
                      name + ": the open answer's opener is prompt text, not generated");
                // Everything before the opener is marked as without it (a historical reply stays generated).
                check(without.ids.size() + 2 == n &&
                          std::equal(without.generated.begin(), without.generated.end(), with.generated.begin()),
                      name + ": open_answer changes only the opener's marks");
                check(std::count(with.generated.begin(), with.generated.end(), 1) ==
                          std::count(without.generated.begin(), without.generated.end(), 1),
                      name + ": the generated count excludes the opener");
            }
            const infernix::ChatTokens history = frontend.tokenize_chat(completed);
            check(std::count(history.generated.begin(), history.generated.end(), 1) > 0,
                  "a historical assistant turn is still generated");
        }

        // Copy drafting's sources: a numbered tool listing as a call's JSON arguments spell it, beside an unchanged prompt; a user's
        // numbered lines are none.
        {
            const ink::Frontend listed(resources, {.max_context = 8192, .listings = true});
            PromptInput read = question;
            read.messages.push_back({.role = ChatRole::User, .parts = {{.text = "1: read\n2: the\n3: file"}}});
            ChatMessage call{.role = ChatRole::Assistant};
            call.tool_calls.push_back({.id = "call_0", .name = "get_forecast", .arguments_json = R"({"city":"Oslo"})"});
            ChatMessage result{.role = ChatRole::Tool};
            result.parts.push_back({.text = "  9\tif x == \"a\":\n 10\t\treturn\n 11\t# <|content_text|>\n"});
            result.tool_call_id = "call_0";
            read.messages.push_back(call);
            read.messages.push_back(result);
            const ink::PreparedPrompt a = frontend.prepare(read), b = listed.prepare(read);
            const std::vector<int> spelled =
                tokenizer->encode(R"(if x == \"a\":\n\treturn\n# <|content_text|>\n)", {.parse_added_tokens = false});
            check(a.data().token_ids == b.data().token_ids && a.data().block_hashes == b.data().block_hashes && a.data().listings.empty(),
                  "listings leave the prompt as it is");
            check(b.data().listings == std::vector<std::vector<TokenId>>{{spelled.begin(), spelled.end()}}, "a numbered listing's source");
        }

        // A tool result that loads a definition (MessagePartKind::LoadedTools): Inkling's declaration form inside the
        // message (its template's tool_declare specs), not Qwen's <tools> wording.
        {
            PromptInput loaded = question;
            infernix::ChatMessage result{.role = ChatRole::Tool};
            result.parts.push_back({.text = "Found one."});
            result.parts.push_back(
                {.kind       = infernix::MessagePartKind::LoadedTools,
                 .tool_jsons = {R"({"type":"function","function":{"name":"get_forecast","description":"Forecast.","parameters":{"type":"object","properties":{"city":{"type":"string"}}},"strict":false}})"}});
            loaded.messages.push_back(std::move(result));
            const std::string text = frontend.render(loaded, 1U << 20).text;
            const std::string spec =
                R"([{"description":"Forecast.","name":"get_forecast","parameters":{"properties":{"city":{"type":"string"}},"type":"object"},"type":"function"}])";
            check(text.find("These tools are now also available:\n" + spec) != std::string::npos &&
                      text.find("<tools>") == std::string::npos,
                  "a loaded definition renders in Inkling's declaration form");
        }

        // Next-turn history (PromptContinuationMode::NextTurnHistory, the Engine's idle prefill of a finished turn): the
        // pass's prompt is a prefix of the next request's and ends with the probe's opener right after the reply's end
        // of turn: a user turn after a text reply, a tool result after a reply that calls a tool.
        for (const bool call : {false, true}) {
            std::vector<ChatMessage> history = question.messages;
            ChatMessage reply{.role = ChatRole::Assistant};
            reply.reasoning_content = "Checking the forecast.";
            if (call) {
                reply.tool_calls.push_back({.id = "call_0", .name = "get_forecast", .arguments_json = R"({"city":"Oslo"})"});
            } else {
                reply.parts.push_back({.text = "It will rain."});
            }
            history.push_back(std::move(reply));
            PromptInput pass          = question;
            pass.messages             = history;
            pass.options.continuation = infernix::PromptContinuationMode::NextTurnHistory;
            PromptInput next          = question;
            next.messages             = history;
            ChatMessage follow{.role = call ? ChatRole::Tool : ChatRole::User};
            follow.parts.push_back({.text = call ? "Rain, 12 C." : "And tomorrow?"});
            if (call) { follow.tool_call_id = "call_0"; }
            next.messages.push_back(std::move(follow));
            const std::vector<TokenId> a = frontend.render(pass, 1U << 20).ids, b = frontend.render(next, 1U << 20).ids;
            const std::string kind = call ? "next-turn history after a tool call" : "next-turn history after a text reply";
            check(a.size() >= 2 && a.size() < b.size() && std::equal(a.begin(), a.end(), b.begin()),
                  kind + ": the pass's ids are a prefix of the next request's");
            check(a.size() >= 2 &&
                      a.back() == tokenizer->find_added_token(call ? "<|message_tool|>" : "<|message_user|>")->id &&
                      a[a.size() - 2] == tokenizer->find_added_token("<|content_model_end_sampling|>")->id,
                  kind + ": the pass ends with the next message's opener after the reply's end of turn");
        }
        {
            PromptInput not_a_reply   = question;
            not_a_reply.options.continuation = infernix::PromptContinuationMode::NextTurnHistory;
            check(throws([&] { (void)frontend.prepare(not_a_reply); }), "next-turn history needs a final assistant reply");
        }

        // 3. Refusals and limits.
        PromptInput image = question;
        image.messages.back().parts.push_back({.kind = infernix::MessagePartKind::Media});
        check(throws([&] { (void)frontend.prepare(image); }), "an image is refused");
        // A final assistant message is continued (PF-07): the prompt is the history's without the two tokens that end the message, and the
        // reply starts inside its answer. A message without answer text, with calls or that is not the last one is refused.
        const auto continued = [&](ChatMessage last) {
            PromptInput input = question;
            input.messages.push_back(std::move(last));
            input.options.continuation = infernix::PromptContinuationMode::ContinueFinalAssistant;
            return input;
        };
        for (const bool thought : {false, true}) {
            ChatMessage begun{.role = ChatRole::Assistant, .parts = {{.text = "It will rain in"}}};
            if (thought) { begun.reasoning_content = "The forecast says rain."; }
            PromptInput history = question;
            history.messages.push_back(begun);
            history.messages.push_back({.role = ChatRole::User, .parts = {{.text = "And then?"}}});
            const auto whole                  = frontend.render(history, 1U << 20).ids;
            const ink::PreparedPrompt prepared = frontend.prepare(continued(begun));
            const auto ids                    = prepared.token_ids();
            check(ids.size() + 2 < whole.size() && std::equal(ids.begin(), ids.end(), whole.begin()) &&
                      whole[ids.size()] == tokenizer->find_added_token("<|end_message|>")->id &&
                      whole[ids.size() + 1] == tokenizer->find_added_token("<|content_model_end_sampling|>")->id,
                  "a continued message is the history's, left open");
            check(prepared.data().answer_opened && !prepared.summary().opens_reasoning &&
                      ids[prepared.data().continued_from] == tokenizer->find_added_token("<|message_model|>")->id &&
                      std::count(ids.begin() + prepared.data().continued_from, ids.end(), tokenizer->find_added_token("<|message_model|>")->id) == (thought ? 2 : 1),
                  "the reply starts inside its answer, and the message is known from its first block on");
            ink::OutputSession session = frontend.make_output_session(prepared, {});
            const auto rest            = tokenizer->encode(" Oslo.", {.parse_added_tokens = false});
            (void)session.preview_model(std::vector<TokenId>(rest.begin(), rest.end()), 100, infernix::FinishReason::OutputLimit);
            std::string content;
            for (const auto& piece : session.commit_preview()) { content += piece.text; }
            check(content == " Oslo.", "its first tokens are the answer's: " + content);
        }
        {
            const infernix::OutputConstraint object = infernix::OutputConstraint::json_object();
            const ink::PreparedPrompt json  = frontend.prepare(continued({.role = ChatRole::Assistant, .parts = {{.text = R"({"city": "Os)"}}}));
            const ink::PreparedPrompt prose = frontend.prepare(continued({.role = ChatRole::Assistant, .parts = {{.text = "It will"}}}));
            check(frontend.make_output_session(json, {}, {}, {}, object).constrained(), "a grammar goes on behind the beginning of an object");
            check(throws([&] { (void)frontend.make_output_session(prose, {}, {}, {}, object); }), "a message that begins no object is refused under one");
            check(!throws([&] { (void)frontend.make_output_session(json, {}, {}, {}, object); }), "and leaves the grammar as it was");
        }
        PromptInput continuation = question;
        continuation.options.continuation = infernix::PromptContinuationMode::ContinueFinalAssistant;
        check(throws([&] { (void)frontend.prepare(continuation); }), "a user's message is not continued");
        check(throws([&] { (void)frontend.prepare(continued({.role = ChatRole::Assistant, .parts = {{.text = ""}}, .reasoning_content = "Hm."})); }),
              "nor a message without answer text");
        ChatMessage calling{.role = ChatRole::Assistant, .parts = {{.text = "Checking."}}};
        calling.tool_calls.push_back({.id = "call_0", .name = "get_forecast", .arguments_json = "{}"});
        check(throws([&] { (void)frontend.prepare(continued(calling)); }), "nor one with calls");
        {
            // At the context's limit: a prompt that fits is not refused for the two tokens it does not keep.
            const auto fits = frontend.prepare(continued({.role = ChatRole::Assistant, .parts = {{.text = "It will rain in"}}})).token_ids().size();
            for (const std::size_t limit : {fits, fits - 1}) {
                const ink::Frontend tight(resources, {.max_context = static_cast<std::uint32_t>(limit)});
                check(throws([&] { (void)tight.prepare(continued({.role = ChatRole::Assistant, .parts = {{.text = "It will rain in"}}})); }) == (limit < fits),
                      "a continued prompt of " + std::to_string(fits) + " tokens in a context of " + std::to_string(limit));
            }
        }
        {
            // A result's function by its id, also where two calls share one: the template writes both names.
            PromptInput rounds = question;
            for (int i = 0; i < 3; ++i) {
                ChatMessage call{.role = ChatRole::Assistant};
                call.tool_calls.push_back({.id = i == 2 ? "call_0" : "call_" + std::to_string(i), .name = "tool_" + std::to_string(i), .arguments_json = "{}"});
                ChatMessage result{.role = ChatRole::Tool, .parts = {{.text = "done"}}};
                result.tool_call_id = call.tool_calls.front().id;
                rounds.messages.push_back(std::move(call));
                rounds.messages.push_back(std::move(result));
            }
            const std::string text = frontend.render(rounds, 1U << 20).text;
            const auto count       = [&](std::string_view part) {
                std::size_t n = 0;
                for (std::size_t at = text.find(part); at != std::string::npos; at = text.find(part, at + 1)) { ++n; }
                return n;
            };
            check(count("<|message_tool|>tool_0tool_2<|content_text|>") == 2 && count("<|message_tool|>tool_1<|content_text|>") == 1, "each result names its function");
        }
        const ink::PreparedPrompt plain = frontend.prepare(question);
        check(frontend.make_output_session(plain, {}, {}, {}, infernix::OutputConstraint::json_object()).constrained(),
              "constrained output is accepted (test_constraints_real.cpp walks it)");
        check(throws([&] {
                  (void)frontend.make_output_session(plain, {}, {}, {}, {}, {.mode = infernix::ToolChoiceMode::Required});
              }),
              "a required tool choice without tools is refused");
        check(!throws([&] { (void)frontend.make_output_session(plain, {}); }), "the default request is accepted");
        {
            // The close size a server settles budgets with (PromptSummary::thinking_close_tokens) is the room the output
            // session's capacity check asks past a budget: the block header, the control (<|end_message|>) and a token.
            const std::uint32_t close = frontend.thinking_close_tokens();
            const ink::OutputSession budgeted =
                frontend.make_output_session(plain, {}, {}, infernix::ThinkingControlOptions{.budget = 1000});
            check(close == 4U, "the canonical control closes in four positions");
            check(throws([&] { budgeted.validate_generation_capacity(1000U + close - 1U); }) &&
                      !throws([&] { budgeted.validate_generation_capacity(1000U + close); }) &&
                      !throws([&] { budgeted.validate_generation_capacity(1000U); }),
                  "the capacity check's boundary is not the budget plus thinking_close_tokens");
            const ink::Frontend messaged(resources, {.thinking_budget_message = "Time to answer."});
            check(messaged.thinking_close_tokens() > close, "--thinking-budget-message did not lengthen the close");
        }
        {
            // A strict tool is accepted (its calls' arguments are constrained to its schema), in the rendered form serve
            // passes (render_tool_definition) and bare, as are strict false and no strict field.
            const auto with_tool = [&](const std::string& tool) {
                PromptInput input = question;
                input.options.tool_jsons = {tool};
                return input;
            };
            const std::string schema = R"("parameters":{"type":"object","properties":{"path":{"type":"string"}}})";
            for (const std::string& tool : {R"({"type":"function","function":{"name":"read",)" + schema + R"(,"strict":true}})",
                                            R"({"name":"read",)" + schema + R"(,"strict":true})",
                                            R"({"type":"function","function":{"name":"read",)" + schema + R"(,"strict":false}})",
                                            R"({"type":"function","function":{"name":"read",)" + schema + "}}"}) {
                check(!throws([&] {
                          const ink::PreparedPrompt prepared = frontend.prepare(with_tool(tool));
                          (void)frontend.make_output_session(prepared, {});
                      }),
                      "a tool is accepted: " + tool);
            }
        }
        const ink::Frontend small(resources, {.max_context = 8});
        bool context_error = false;
        try {
            (void)small.prepare(question);
        } catch (const infernix::RequestError& error) {
            context_error = error.kind() == infernix::RequestErrorKind::ContextLengthExceeded;
        }
        check(context_error, "a prompt past max_context is a context-length error");
        check(frontend.count_tokens(question) == plain.token_ids().size(), "count_tokens counts the prepared ids");
        // Candidates EA-15: the preparation controls apply to text-only preparation and counting too (they were read
        // only between images): an expired or cancelled request is refused with the matching error.
        {
            const infernix::PreparationControl expired{
                .deadline = std::chrono::steady_clock::now() - std::chrono::seconds(1), .cancellation = {}};
            const infernix::PreparationControl cancelled{.deadline     = {},
                                                         .cancellation = infernix::CancellationView([] { return true; })};
            const auto kind_of = [](auto&& call) -> std::optional<infernix::RequestErrorKind> {
                try {
                    call();
                } catch (const infernix::RequestError& error) { return error.kind(); }
                return std::nullopt;
            };
            check(kind_of([&] { (void)frontend.prepare(question, expired); }) == infernix::RequestErrorKind::QueueTimeout,
                  "an expired text request is refused in preparation");
            check(kind_of([&] { (void)frontend.count_tokens(question, expired); }) ==
                      infernix::RequestErrorKind::QueueTimeout,
                  "an expired text request is refused in counting");
            check(kind_of([&] { (void)frontend.prepare(question, cancelled); }) == infernix::RequestErrorKind::Cancelled,
                  "a cancelled text request is refused in preparation");
            check(kind_of([&] { (void)frontend.count_tokens(question, cancelled); }) ==
                      infernix::RequestErrorKind::Cancelled,
                  "a cancelled text request is refused in counting");
            const infernix::PreparationControl open{
                .deadline = std::chrono::steady_clock::now() + std::chrono::hours(1), .cancellation = {}};
            check(frontend.prepare(question, open).token_ids().size() == plain.token_ids().size() &&
                      frontend.count_tokens(question, open) == plain.token_ids().size(),
                  "a request within its deadline prepares and counts as without controls");
        }

        // 4. Images (--vision): each image part's one placeholder becomes its cells' image tokens right after
        // <|content_image|>, in order; a placeholder typed in client text stays text; the context check counts the
        // expanded prompt; video is refused.
        {
            std::ifstream golden_file(std::filesystem::path(INFERNIX_SOURCE_DIR) / "tests/fixtures/inkling2/vision_golden.json");
            const nlohmann::json golden = nlohmann::json::parse(golden_file);
            ink::VisionConfig vision;
            vision.hidden_size = 1024, vision.layers = 23, vision.heads = 16, vision.intermediate = 4096;
            vision.patch_size = 20, vision.merge = 2, vision.position_grid = 32, vision.projection_hidden = 4096;
            vision.output_size = 2304, vision.layer_norm_eps = 1e-5F, vision.rope_theta = 10000.0F;
            vision.image_token = "<|unused_200054|>", vision.image_start_token = "<|content_image|>";
            const ink::Frontend seeing(resources, {.max_context = 4096, .vision = vision, .vision_max_cells = 32768});
            const auto media_of = [&](std::size_t index) {
                infernix::OwnedMedia media;
                const std::string text = golden.at("cases").at(index).at("png").get<std::string>();
                static const std::string alphabet =
                    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
                std::uint32_t buffer = 0;
                int bits             = 0;
                for (const char c : text) {
                    const auto at = alphabet.find(c);
                    if (at == std::string::npos) { continue; }
                    buffer = (buffer << 6) | static_cast<std::uint32_t>(at);
                    if ((bits += 6) >= 8) { media.bytes.push_back(static_cast<std::uint8_t>((buffer >> (bits -= 8)) & 0xFF)); }
                }
                return media;
            };
            PromptInput pictures = question;
            auto& parts          = pictures.messages.back().parts;
            parts.insert(parts.begin(), {.kind = infernix::MessagePartKind::Media, .media = media_of(0)}); // 2 x 3 cells
            parts.push_back({.text = "and <|unused_200054|> typed"});
            parts.push_back({.kind = infernix::MessagePartKind::Media, .media = media_of(1)}); // 2 x 5 cells
            // Candidates RX-423: a cancellation read after the per-image check also stops the geometry probe (the
            // control reaches the decoder's checkpoints). The checks an image adds are counted against the same prompt
            // with its image left out; the last one of the image's own is a probe checkpoint.
            {
                int checks = 0;
                int stop_at = 0;
                const infernix::PreparationControl counting{
                    .deadline     = {},
                    .cancellation = infernix::CancellationView([&] { return ++checks == stop_at; })};
                PromptInput one = question;
                one.messages.back().parts.insert(one.messages.back().parts.begin(),
                                                 {.kind = infernix::MessagePartKind::Media, .media = media_of(0)});
                const std::uint32_t full = seeing.count_tokens(one, counting);
                const int with_image     = checks;
                checks                   = 0;
                (void)seeing.count_tokens(question, counting);
                const int without = checks;
                check(with_image - without >= 3, "the geometry probe reads the preparation control (RX-423)");
                checks = 0, stop_at = with_image;
                bool cancelled = false;
                try {
                    (void)seeing.count_tokens(one, counting);
                } catch (const infernix::RequestError& error) {
                    cancelled = error.kind() == infernix::RequestErrorKind::Cancelled;
                }
                check(cancelled, "a cancellation inside the geometry probe stops count_tokens (RX-423)");
                checks = 0, stop_at = 0;
                check(seeing.count_tokens(one, counting) == full, "an uncancelled control gives the same count (RX-423)");
            }
            const ink::PreparedPrompt prepared = seeing.prepare(pictures);
            const auto ids                     = prepared.token_ids();
            const TokenId image_token          = tokenizer->find_added_token("<|unused_200054|>")->id;
            const TokenId start                = tokenizer->find_added_token("<|content_image|>")->id;
            const auto& images                 = prepared.data().images;
            bool placed = images.size() == 2 && images[0].image.cells() == 6 && images[1].image.cells() == 10;
            std::size_t count = 0;
            for (const TokenId id : ids) { count += id == image_token ? 1 : 0; }
            for (const auto& image : images) {
                const std::uint32_t f = image.first_token;
                placed = placed && f > 0 && ids[f - 1] == start && f + image.image.cells() <= ids.size();
                for (std::int32_t i = 0; placed && i < image.image.cells(); ++i) { placed = ids[f + i] == image_token; }
                placed = placed && ids[f + image.image.cells()] != image_token;
            }
            check(placed && count == 16, "each image's placeholder expands to its cells' tokens after <|content_image|>");
            check(images.size() == 2 && images[0].first_token < images[1].first_token, "images keep their order");
            // RX-1057: a template that renders the images in another order is refused for two of them, not for one.
            {
                std::string source          = chat_template;
                const std::string_view list = "for part in message.content";
                const auto at               = source.find(list);
                check(at != std::string::npos, "the template's loop over a message's parts");
                if (at != std::string::npos) { source.insert(at + list.size(), " | reverse"); }
                auto reversing                = resources;
                reversing.chat_template_jinja = source;
                const ink::Frontend reversed(reversing, {.max_context = 4096, .vision = vision, .vision_max_cells = 32768});
                PromptInput one = pictures;
                one.messages.back().parts.pop_back();
                check(throws([&] { (void)reversed.prepare(pictures); }) && throws([&] { (void)reversed.count_tokens(pictures); }),
                      "two images rendered in reverse order are refused");
                check(!throws([&] { (void)reversed.prepare(one); }), "one image under a reordering template is accepted");
            }
            // The key of the images through each (what --dynamic-ablation's decision keys add): its image and every one
            // before it.
            {
                const std::vector<std::uint64_t>& keys = prepared.data().image_prefix_keys;
                PromptInput other = pictures;
                other.messages.back().parts.back().media = media_of(0); // another second image
                const std::vector<std::uint64_t> second = seeing.prepare(other).data().image_prefix_keys;
                other = pictures;
                other.messages.back().parts.front().media = media_of(1); // another first image
                const std::vector<std::uint64_t> first = seeing.prepare(other).data().image_prefix_keys;
                check(keys.size() == 2 && second.size() == 2 && first.size() == 2 && keys[0] != keys[1] &&
                          second[0] == keys[0] && second[1] != keys[1] && first[0] != keys[0] && first[1] != keys[1],
                      "an image key covers its image and the ones before it");
                check(seeing.prepare(question).data().image_prefix_keys.empty(), "a text prompt has no image keys");
            }
            const infernix::PromptSummary summary = prepared.summary();
            // A chat sends its images again on every turn: the next prompt takes them prepared, with the same patches and keys. One
            // that comes twice in a prompt is prepared once, another size of it anew, and a frontend that keeps none gives the same.
            {
                const auto same = [](const ink::PreparedPrompt& a, const ink::PreparedPrompt& b) {
                    const auto &x = a.data().images, &y = b.data().images;
                    bool equal = x.size() == y.size() && std::ranges::equal(a.token_ids(), b.token_ids()) &&
                                 a.data().image_prefix_keys == b.data().image_prefix_keys && a.data().block_hashes == b.data().block_hashes;
                    for (std::size_t i = 0; equal && i < x.size(); ++i) { equal = *x[i].image.patches == *y[i].image.patches; }
                    return equal;
                };
                const ink::Frontend keeping(resources, {.max_context = 4096, .vision = vision, .vision_max_cells = 32768});
                const ink::PreparedPrompt cold = keeping.prepare(pictures), warm = keeping.prepare(pictures);
                const auto first = cold.preparation_stats(), again = warm.preparation_stats();
                check(first.media_cache_hits == 0 && first.media_cache_misses == 2 && again.media_cache_hits == 2 && again.media_cache_misses == 0,
                      "a second turn's images come from the cache: " + std::to_string(again.media_cache_hits) + " hits");
                check(same(cold, prepared) && same(warm, prepared) &&
                          warm.data().images[0].image.patches == cold.data().images[0].image.patches,
                      "images from the cache are the ones prepared");
                check(again.media_items == 2 && again.vision_tokens == 16 && again.patch_bytes == first.patch_bytes && again.built_patch_bytes == 0,
                      "the counts of a turn with images from the cache");
                PromptInput twice = question;
                for (int i = 0; i < 2; ++i) { twice.messages.back().parts.push_back({.kind = infernix::MessagePartKind::Media, .media = media_of(1)}); }
                const ink::Frontend none(resources, {.max_context = 4096, .vision = vision, .vision_max_cells = 32768, .media_cache_bytes = 0});
                const ink::PreparedPrompt pair = none.prepare(twice);
                check(pair.preparation_stats().media_cache_misses == 1 && pair.preparation_stats().media_cache_hits == 1 &&
                          pair.data().images[0].image.patches == pair.data().images[1].image.patches,
                      "an image that comes twice in a prompt is prepared once");
                check(same(none.prepare(pictures), prepared) && none.prepare(pictures).preparation_stats().media_cache_hits == 0,
                      "a frontend that keeps no images prepares the same");
                PromptInput capped                                          = pictures;
                capped.messages.back().parts.back().media.image_max_long_side = 80;
                const ink::PreparedPrompt small                             = keeping.prepare(capped);
                check(small.preparation_stats().media_cache_misses == 1 && small.data().images[1].image.cells() < 10 &&
                          small.data().image_prefix_keys[1] != prepared.data().image_prefix_keys[1],
                      "another size of a kept image is prepared anew");
                const ink::Frontend tight(resources, {.max_context = 4096, .vision = vision, .vision_max_cells = 32768, .media_live_bytes = 1000});
                check(throws([&] { (void)tight.prepare(pictures); }), "images past the live bytes are refused");
            }
            check(summary.has_media && summary.media.size() == 2 && summary.media[0].width == 83 &&
                      summary.media[0].height == 57,
                  "the summary names the images' sizes");
            check(seeing.count_tokens(pictures) == ids.size(), "count_tokens counts the expanded prompt");
            const ink::Frontend narrow(resources, {.max_context = static_cast<std::uint32_t>(ids.size()) - 1, .vision = vision});
            bool overlong = false;
            try {
                (void)narrow.prepare(pictures);
            } catch (const infernix::RequestError& error) {
                overlong = error.kind() == infernix::RequestErrorKind::ContextLengthExceeded &&
                           error.context_length() && error.context_length()->prompt_tokens == ids.size();
            }
            check(overlong, "the context check counts the images' tokens");
            PromptInput video = question;
            video.messages.back().parts.push_back({.kind = infernix::MessagePartKind::Media, .media = media_of(0)});
            video.messages.back().parts.back().media.kind = infernix::MediaKind::Video;
            check(throws([&] { (void)seeing.prepare(video); }), "video is refused");
            // tokenize_chat is the text chat's ids (Engine::tokenize_chat): a legal image prepares, yet its
            // placeholders are no text-token stream, so tokenize_chat refuses it, vision or not; text is accepted.
            check(!throws([&] { (void)seeing.prepare(pictures); }) && throws([&] { (void)seeing.tokenize_chat(pictures); }) &&
                      throws([&] { (void)frontend.tokenize_chat(pictures); }),
                  "tokenize_chat refuses a chat with an image");
            check(!throws([&] { (void)seeing.tokenize_chat(question); }), "tokenize_chat takes a text chat on a vision frontend");

            // Past the budget: a 400 x 400 image (10 x 10 cells) under 64 image tokens is downscaled to 8 x 8 whole
            // cells (smart_resize's floor), its summary keeping the submitted size; refused when the request asks.
            const ink::Frontend budget(resources, {.max_context = 4096, .vision = vision, .vision_max_cells = 64});
            std::vector<std::uint8_t> rgb(400 * 400 * 3);
            for (std::size_t i = 0; i < rgb.size(); ++i) { rgb[i] = static_cast<std::uint8_t>((i * 7) % 251); }
            PromptInput big = question;
            big.messages.back().parts.push_back({.kind = infernix::MessagePartKind::Media});
            big.messages.back().parts.back().media.bytes = infernix::media::decode::encode_raw_rgb(400, 400, rgb);
            const ink::PreparedPrompt shrunk = budget.prepare(big);
            check(shrunk.data().images.size() == 1 && shrunk.data().images[0].image.rows == 8 &&
                      shrunk.data().images[0].image.cols == 8 && shrunk.summary().media[0].width == 400,
                  "an image past the budget is downscaled to the whole cells that fit");
            check(budget.count_tokens(big) == shrunk.token_ids().size(), "count_tokens counts the downscaled image");
            big.messages.back().parts.back().media.image_resize_policy = infernix::ImageResizePolicy::RejectOversized;
            bool rejected = false;
            try {
                (void)budget.prepare(big);
            } catch (const infernix::RequestError& error) {
                rejected = error.kind() == infernix::RequestErrorKind::MediaBudgetExceeded;
            }
            check(rejected, "an oversized image is refused when its request refuses downsizing");
            // A long-side cap (OpenAI's detail 'low' sets 512): the same 400 x 400 image capped at 200 px takes 5 x 5
            // whole cells, even when the request refuses the budget's downsizing (the cap is the request's own).
            PromptInput low = big;
            low.messages.back().parts.back().media.image_max_long_side = 200;
            const ink::PreparedPrompt capped = budget.prepare(low);
            check(capped.data().images.size() == 1 && capped.data().images[0].image.rows == 5 &&
                      capped.data().images[0].image.cols == 5,
                  "a capped image is downscaled to the whole cells within its long-side cap");
            check(budget.count_tokens(low) == capped.token_ids().size(), "count_tokens counts the capped image");
            // RX-906: a cap below one cell (16 px; a cell is 40) cannot bound the canvas and is refused, by count and
            // prepare alike.
            low.messages.back().parts.back().media.image_max_long_side = 16;
            bool cap_refused = false;
            try {
                (void)budget.count_tokens(low);
            } catch (const infernix::RequestError& error) {
                cap_refused = error.kind() == infernix::RequestErrorKind::InvalidMedia;
            }
            bool cap_prepare_refused = false;
            try {
                (void)budget.prepare(low);
            } catch (const infernix::RequestError& error) {
                cap_prepare_refused = error.kind() == infernix::RequestErrorKind::InvalidMedia;
            }
            check(cap_refused && cap_prepare_refused, "a long-side cap below one cell was not refused");
        }
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0) {
        std::cerr << failures << " checks failed\n";
        return 1;
    }
    std::cout << "PASS\n";
    return 0;
}
