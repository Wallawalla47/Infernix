// Qwen4's replies come back in the next request's history as the model generated them, so the prefix cache resumes
// from a reply's end instead of prefilling it again. Qwen4's chat template frames a turn as `<think>` + reasoning +
// `</think>` + answer, with its tool calls joined directly (`</tool_call><tool_call>`), where Qwen3.5's writes
// "<think>\n" ... "\n</think>\n\n" and a "\n" between calls. The frontend reads the framing from the template
// (ReasoningFormat, CompiledChatTemplate::calls_joined), so the constrained tool route allows the ids the template
// renders and the output session reads them as the reply they are.
//
// Each case renders the history that follows a reply through the real Frontend (template and tokenizer), takes the
// reply's ids as the history holds them (the generation prompt's ids are the history's first ids), feeds them through
// the output session the original request had (on the constrained route each id must be one its mask allows), and
// renders the history again from what the session published: the same ids. Cases: reasoning and two calls joined
// directly; reasoning, text and a call; reasoning and a plain answer (unconstrained); thinking off and a call; and a
// thinking budget's control, which closes with a bare `</think>` the call follows directly.
//
// Each case also reads the marks the next request carries when a chat API sends it (check_turn_marks): the automatic
// marker of the API's default caching and the generation opener, both a few tokens before the prompt's end. A snapshot
// for either would cut those tokens off the prompt's call; one that resumed at the reply's endpoint plans neither. And
// it reads whether the history shows that the client returns reasoning (check_returns_reasoning).
//
//   INFERNIX_TEST_QWEN4_TOKENIZER_DIR   tokenizer.json, tokenizer_config.json, generation_config.json and
//                                       chat_template.jinja as a Qwen4-35B-A3B artifact stores them (the converter's
//                                       normalized tokenizer files, which generate_qwen4_tokenizer_golden.py writes
//                                       from an artifact, and the release's compat template; tests/README.md)
//
// CPU only. Skipped (77) without the directory or its chat_template.jinja.

#include "real_test_env.h"
#include "models/qwen3_5/frontend/chat_template.h"
#include "models/qwen3_5/frontend/frontend.h"
#include "models/qwen3_5/frontend/prepared_prompt.h"
#include "models/qwen3_5/frontend/resources.h"
#include "models/registry.h"
#include "runtime/prefix_cache/tap_planner.h"
#include "text/tokenizer.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;
namespace q  = infernix::models::qwen3_5;
namespace fi = q::frontend;
namespace pc = infernix::runtime::prefix_cache;
using infernix::TokenId;
using Json = nlohmann::ordered_json;

int failures = 0;

void check(bool pass, const std::string& message) {
    if (!pass) {
        std::cerr << "FAIL " << message << '\n';
        ++failures;
    }
}

std::string read_file(const fs::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) { throw std::runtime_error("cannot open " + path.string()); }
    std::ostringstream contents;
    contents << file.rdbuf();
    return contents.str();
}

std::string ids_text(std::span<const TokenId> ids) {
    std::string text = "[";
    for (std::size_t index = 0; index < ids.size(); ++index) {
        text += (index == 0 ? "" : ",") + std::to_string(ids[index]);
    }
    return text + "]";
}

// A few ids around `at`, for a failure's message.
std::string around(std::span<const TokenId> ids, std::size_t at) {
    const std::size_t from = std::min(at >= 3 ? at - 3 : 0, ids.size());
    return ids_text(ids.subspan(from, std::min<std::size_t>(ids.size() - from, 7)));
}

std::size_t first_difference(std::span<const TokenId> left, std::span<const TokenId> right) {
    std::size_t index = 0;
    while (index < left.size() && index < right.size() && left[index] == right[index]) { ++index; }
    return index;
}

// The template's special-token variables as the frontend passes them (bos/eos/pad/... and additional_special_tokens
// from tokenizer_config.json).
Json special_tokens_of(const std::string& tokenizer_config_json) {
    const Json config = Json::parse(tokenizer_config_json);
    Json tokens       = Json::object();
    for (const char* key : {"bos_token", "eos_token", "pad_token", "unk_token", "sep_token", "cls_token", "mask_token"}) {
        if (!config.contains(key) || config[key].is_null()) { continue; }
        const Json& value = config[key];
        if (value.is_string()) {
            tokens[key] = value;
        } else if (value.is_object() && value.contains("content")) {
            tokens[key] = value.at("content");
        }
    }
    if (config.contains("additional_special_tokens")) { tokens["additional_special_tokens"] = config["additional_special_tokens"]; }
    return tokens;
}

// The directory's files; the views the Frontend borrows live here.
struct Resources {
    std::string tokenizer_json, tokenizer_config_json, generation_config_json, chat_template;
    std::shared_ptr<const infernix::text::Tokenizer> tokenizer;
};

// As the Qwen4 instance builds it (qwen4_instance.cpp: frontend_options), text only.
q::Frontend make_frontend(const Resources& source) {
    q::FrontendResources resources{.tokenizer_json         = source.tokenizer_json,
                                   .tokenizer_config_json  = source.tokenizer_config_json,
                                   .chat_template_jinja    = source.chat_template,
                                   .generation_config_json = source.generation_config_json};
    resources.tokenizer          = source.tokenizer;
    resources.public_token_count = static_cast<std::uint32_t>(source.tokenizer->vocab_size());
    q::FrontendOptions options;
    options.architecture   = infernix::models::Architecture::Qwen4;
    options.vision_enabled = false;
    options.max_context    = std::numeric_limits<std::uint32_t>::max();
    return q::make_frontend(resources, options);
}

infernix::ChatMessage message(infernix::ChatRole role, std::string text, std::string reasoning = {}) {
    infernix::ChatMessage turn;
    turn.role = role;
    if (!text.empty()) {
        turn.parts.push_back(infernix::MessagePart{
            .kind = infernix::MessagePartKind::Text, .text = std::move(text), .media = {}});
    }
    turn.reasoning_content = std::move(reasoning);
    return turn;
}

infernix::ChatMessage tool_result(std::string text, std::string call_id) {
    infernix::ChatMessage result = message(infernix::ChatRole::Tool, std::move(text));
    result.tool_call_id          = std::move(call_id);
    return result;
}

std::vector<TokenId> prompt_ids(const q::Frontend& frontend, infernix::PromptInput input) {
    const q::PreparedPrompt prepared   = frontend.prepare(std::move(input));
    const std::span<const TokenId> ids = prepared.token_ids();
    return {ids.begin(), ids.end()};
}

bool mask_allows(std::span<const std::uint32_t> mask, TokenId token) {
    return token >= 0 && static_cast<std::size_t>(token) / 32 < mask.size() &&
           ((mask[static_cast<std::size_t>(token) / 32] >> (static_cast<std::uint32_t>(token) % 32)) & 1U) != 0;
}

struct Ids {
    TokenId think_close    = 0;
    TokenId im_end         = 0;
    TokenId tool_call      = 0;
    TokenId tool_call_end  = 0;
    std::size_t mask_words = 0;
};

struct Published {
    std::string reasoning, content;
    std::vector<infernix::GeneratedToolCall> calls;
    bool stopped = false;
};

// Feeds `ids` through the session one round each, as the Engine does: on a constrained session each id must be one the
// mask of its position allows. The reply ends with the turn's end, which stops it.
void feed(const std::string& what, q::OutputSession& session, std::span<const TokenId> ids, const Ids& known,
          Published& out) {
    for (std::size_t index = 0; index < ids.size(); ++index) {
        const TokenId token = ids[index];
        if (session.constrained()) {
            std::vector<std::uint32_t> words(known.mask_words);
            std::array<const std::uint32_t*, 1> held{nullptr};
            const infernix::runtime::MaskFill fill = session.grammar_masks({}, words, held);
            if ((fill.dead & 1U) != 0 || (fill.written & 1U) == 0 || !mask_allows(words, token)) {
                check(false, what + ": the constraint refuses id " + std::to_string(token) + " at reply position " +
                                 std::to_string(index) + " (around it " + around(ids, index) + ")");
                return;
            }
        }
        const infernix::runtime::OutputDecision decision =
            session.preview_model(std::span(&token, 1), 100'000, infernix::FinishReason::OutputLimit);
        for (const infernix::OutputDelta& delta : session.commit_preview()) {
            (delta.channel == infernix::OutputChannel::Reasoning ? out.reasoning : out.content) += delta.text;
        }
        if (decision.finished()) {
            out.stopped = decision.finish_reason == infernix::FinishReason::StopToken;
            check(index + 1 == ids.size(), what + ": the reply finished at id " + std::to_string(index) + " of " +
                                               std::to_string(ids.size()));
            break;
        }
    }
    out.calls = session.take_tool_calls();
}

// The reply as the history holds it: from the generation prompt's end through the first <|im_end|>. Empty when the
// history does not begin with the generation prompt's ids (a failure: no resume reaches the reply's ids then).
std::vector<TokenId> reply_ids(const std::string& what, const std::vector<TokenId>& prompt,
                               const std::vector<TokenId>& history, const Ids& known) {
    const std::size_t at = first_difference(prompt, history);
    if (at != prompt.size()) {
        check(false, what + ": the history departs from the generation prompt at id " + std::to_string(at) + " of " +
                         std::to_string(prompt.size()) + " (prompt " + around(prompt, at) + ", history " +
                         around(history, at) + ")");
        return {};
    }
    const auto end = std::find(history.begin() + static_cast<std::ptrdiff_t>(at), history.end(), known.im_end);
    if (end == history.end()) {
        check(false, what + ": the history holds no reply end");
        return {};
    }
    return {history.begin() + static_cast<std::ptrdiff_t>(at), end + 1};
}

// The latest reply's generated ids begin where its generation prompt ended (PreparedPromptData::reply_frontiers).
void check_frontier(const std::string& what, const q::Frontend& frontend, const infernix::PromptInput& echoed,
                    std::size_t prompt_size) {
    const q::PreparedPrompt prepared           = frontend.prepare(echoed);
    const std::vector<std::uint32_t> frontiers = q::PreparedPromptAccess::view(prepared).reply_frontiers;
    check(!frontiers.empty() && frontiers.back() == prompt_size,
          what + ": the latest reply frontier is " +
              (frontiers.empty() ? std::string("absent") : std::to_string(frontiers.back())) + ", not " +
              std::to_string(prompt_size));
}

// The next request with a long last message, marked as openai_common.cpp marks it by default. `endpoint` is where the
// reply's own request left its state: every token but the reply's last.
void check_turn_marks(const std::string& what, const q::Frontend& frontend, infernix::PromptInput echoed, std::uint32_t endpoint) {
    std::string& text = echoed.messages.back().parts.back().text;
    for (int line = 0; line < 40; ++line) { text += "\nline " + std::to_string(line) + " of the file"; }
    echoed.context_cache.allow_engine_automatic_shared_prefixes = false;
    echoed.context_cache.markers.push_back(infernix::PromptCacheMarker{
        .after_message_count      = static_cast<std::uint32_t>(echoed.messages.size()),
        .evidence                 = infernix::SharedCandidateEvidence::DefaultAutomatic,
        .location                 = infernix::PromptCacheMarkerLocation::MessagePartBoundary,
        .after_message_part_count = static_cast<std::uint32_t>(echoed.messages.back().parts.size())});
    const q::PreparedPrompt prepared = frontend.prepare(std::move(echoed));
    const auto& data                 = q::PreparedPromptAccess::view(prepared);
    const auto n                     = static_cast<std::uint32_t>(data.token_ids.size());
    const auto position              = [&](pc::TapHintKind kind) {
        const auto& hints = data.tap_hints.hints;
        const auto at     = std::find_if(hints.begin(), hints.end(), [&](const pc::TapHint& hint) { return hint.kind == kind; });
        return at == hints.end() ? 0U : at->position;
    };
    const std::uint32_t marker = position(pc::TapHintKind::Automatic), opener = position(pc::TapHintKind::GenerationOpener);
    check(marker > endpoint + pc::kMinimumTapSeparation && marker < opener && opener < n && n - marker <= 8,
          what + ": the turn's marks are at " + std::to_string(marker) + " and " + std::to_string(opener) + " of " +
              std::to_string(n) + " tokens, not a few tokens before the end");
    const auto exact_taps = [&](std::span<const pc::TapHint> hints) {
        std::vector<std::uint32_t> taps;
        for (const pc::PlannedTap& tap : pc::plan_taps(n, endpoint, hints, std::span(&endpoint, 1), {}, pc::TapPlannerConfig{})) {
            if (tap.placement == pc::TapPlacement::Exact) { taps.push_back(tap.position); }
        }
        return taps;
    };
    check(exact_taps(data.tap_hints.hints) == std::vector<std::uint32_t>{marker},
          what + ": the turn's snapshot is not planned at the API's marker");
    check(pc::resumed_past_latest_reply(endpoint, data.reply_frontiers) && exact_taps(pc::without_latest_turn(data.tap_hints.hints)).empty(),
          what + ": a turn that resumed at the reply's endpoint still plans a snapshot of its own end");
}

// PreparedPromptData::returns_reasoning for the next request as an echoing client sends it, as one that drops the
// reasoning does, and for a later one whose latest reply had none. With thinking off nothing can be left out.
void check_returns_reasoning(const std::string& what, const q::Frontend& frontend, infernix::PromptInput echoed) {
    const auto returns = [&](const infernix::PromptInput& input) {
        return q::PreparedPromptAccess::view(frontend.prepare(input)).returns_reasoning;
    };
    const bool thinking = echoed.options.enable_thinking.value_or(true);
    check(returns(echoed), what + ": the history does not show that the client sends replies back whole");
    infernix::PromptInput later = echoed;
    later.messages.push_back(message(infernix::ChatRole::Assistant, "Done."));
    later.messages.push_back(message(infernix::ChatRole::User, "Go on."));
    check(returns(later), what + ": a later reply without reasoning hides that the client returned one");
    infernix::PromptInput first = echoed;
    first.messages.erase(std::find_if(first.messages.begin(), first.messages.end(),
                                      [](const auto& turn) { return turn.role == infernix::ChatRole::Assistant; }),
                         first.messages.end());
    check(returns(first) == !thinking, what + ": a history without a reply shows what the client returns");
    for (infernix::PromptInput* history : {&echoed, &later}) {
        for (infernix::ChatMessage& turn : history->messages) { turn.reasoning_content.clear(); }
        check(returns(*history) == !thinking, what + ": a client that drops reasoning is read as one that returns it");
    }
}

bool adjacent(std::span<const TokenId> ids, TokenId first, TokenId second) {
    for (std::size_t index = 0; index + 1 < ids.size(); ++index) {
        if (ids[index] == first && ids[index + 1] == second) { return true; }
    }
    return false;
}

// The assistant turn the client sends back: what the session published, the calls under the ids the results name.
infernix::ChatMessage echoed_reply(const Published& published) {
    infernix::ChatMessage turn = message(infernix::ChatRole::Assistant, published.content, published.reasoning);
    for (std::size_t index = 0; index < published.calls.size(); ++index) {
        turn.tool_calls.push_back(infernix::ToolCall{.id             = "call_" + std::to_string(index),
                                                     .name           = published.calls[index].name,
                                                     .arguments_json = published.calls[index].arguments_json});
    }
    return turn;
}

struct Case {
    std::string name;
    infernix::PromptInput opener;    // the request that generated the reply
    infernix::ChatMessage reply;     // the reply, as the client sends it back
    std::vector<infernix::ChatMessage> after; // what follows it in the next request
    bool constrained = true;
};

void run_case(const q::Frontend& frontend, const Ids& known, const Case& c,
              const std::vector<std::pair<TokenId, TokenId>>& required_joins) {
    infernix::PromptInput echoed = c.opener;
    echoed.messages.push_back(c.reply);
    echoed.messages.insert(echoed.messages.end(), c.after.begin(), c.after.end());
    const std::vector<TokenId> prompt  = prompt_ids(frontend, c.opener);
    const std::vector<TokenId> history = prompt_ids(frontend, echoed);
    const std::vector<TokenId> reply   = reply_ids(c.name, prompt, history, known);
    if (reply.empty()) { return; }
    std::cout << c.name << ": prompt " << prompt.size() << " ids, reply " << reply.size() << " ids "
              << ids_text(std::span(reply).first(std::min<std::size_t>(reply.size(), 12))) << "...\n";
    for (const auto& [first, second] : required_joins) {
        check(adjacent(reply, first, second), c.name + ": the rendered reply does not hold " + std::to_string(first) +
                                                  " then " + std::to_string(second) + " (the case does not test it)");
    }
    check_frontier(c.name, frontend, echoed, prompt.size());
    check_turn_marks(c.name, frontend, echoed, static_cast<std::uint32_t>(prompt.size() + reply.size() - 1U));
    check_returns_reasoning(c.name, frontend, echoed);

    const q::PreparedPrompt prepared = frontend.prepare(c.opener);
    // The default tool choice: the constrained route (open tools under Automatic take the unconstrained one).
    const infernix::ToolChoice choice;
    q::OutputSession session = c.constrained ? frontend.make_output_session(prepared, {}, {}, {}, {}, choice)
                                             : frontend.make_output_session(prepared, {});
    check(session.constrained() == c.constrained, c.name + ": the session's constraint is not the case's");
    Published published;
    feed(c.name, session, reply, known, published);
    check(published.stopped, c.name + ": the reply's <|im_end|> did not stop it");
    check(published.reasoning == c.reply.reasoning_content,
          c.name + ": the published reasoning " + Json(published.reasoning).dump() + " is not " +
              Json(c.reply.reasoning_content).dump());
    const std::string content = c.reply.parts.empty() ? std::string() : c.reply.parts.front().text;
    check(published.content == content,
          c.name + ": the published content " + Json(published.content).dump() + " is not " + Json(content).dump());
    check(published.calls.size() == c.reply.tool_calls.size(),
          c.name + ": " + std::to_string(published.calls.size()) + " calls published, not " +
              std::to_string(c.reply.tool_calls.size()));
    for (std::size_t index = 0; index < std::min(published.calls.size(), c.reply.tool_calls.size()); ++index) {
        check(published.calls[index].name == c.reply.tool_calls[index].name &&
                  Json::parse(published.calls[index].arguments_json) ==
                      Json::parse(c.reply.tool_calls[index].arguments_json),
              c.name + ": call " + std::to_string(index) + " published as " + published.calls[index].name + " " +
                  published.calls[index].arguments_json);
    }

    // The next request, built from what the session published, holds the same ids: the reply's end is a prefix of it.
    infernix::PromptInput again = c.opener;
    again.messages.push_back(echoed_reply(published));
    again.messages.insert(again.messages.end(), c.after.begin(), c.after.end());
    const std::vector<TokenId> rebuilt = prompt_ids(frontend, again);
    const std::size_t at               = first_difference(rebuilt, history);
    check(rebuilt == history, c.name + ": the history rebuilt from the published reply departs at id " +
                                  std::to_string(at) + " of " + std::to_string(history.size()));
}

} // namespace

int main() {
    const char* directory = ::infernix::test::test_env("INFERNIX_TEST_QWEN4_TOKENIZER_DIR");
    if (directory == nullptr || *directory == '\0') {
        std::cout << "skip: INFERNIX_TEST_QWEN4_TOKENIZER_DIR is not set\n";
        return 77;
    }
    try {
        const fs::path root(directory);
        if (!fs::exists(root / "chat_template.jinja")) {
            std::cout << "skip: no chat_template.jinja in " << root.string() << '\n';
            return 77;
        }
        Resources qwen4;
        qwen4.tokenizer_json         = read_file(root / "tokenizer.json");
        qwen4.tokenizer_config_json  = read_file(root / "tokenizer_config.json");
        qwen4.generation_config_json = read_file(root / "generation_config.json");
        qwen4.chat_template          = read_file(root / "chat_template.jinja");
        qwen4.tokenizer = std::make_shared<const infernix::text::Tokenizer>(infernix::text::TokenizerResources{
            .tokenizer_json         = qwen4.tokenizer_json,
            .tokenizer_config_json  = qwen4.tokenizer_config_json,
            .generation_config_json = qwen4.generation_config_json,
            .pipeline               = infernix::text::qwen_tokenizer_pipeline(qwen4.tokenizer_json)});

        // The template's framing, as the frontend reads it while it loads.
        const auto compiled = fi::CompiledChatTemplate::resolve(qwen4.chat_template, "chat_template.jinja",
                                                                special_tokens_of(qwen4.tokenizer_config_json));
        check(compiled.reasoning_format().open == "<think>" && compiled.reasoning_format().close == "</think>",
              "the Qwen4 template's reasoning framing was read as " + Json(compiled.reasoning_format().open).dump() +
                  " ... " + Json(compiled.reasoning_format().close).dump());
        check(compiled.calls_joined(), "the Qwen4 template's calls were not read as joined directly");

        const q::Frontend frontend = make_frontend(qwen4);
        Ids known;
        const auto single = [&](std::string_view text) {
            const std::vector<TokenId> encoded = frontend.tokenize_text(text);
            if (encoded.size() != 1) { throw std::runtime_error("not one token: " + std::string(text)); }
            return encoded.front();
        };
        known.think_close   = single("</think>");
        known.im_end        = single("<|im_end|>");
        known.tool_call     = single("<tool_call>");
        known.tool_call_end = single("</tool_call>");
        known.mask_words    = (qwen4.tokenizer->vocab_size() + 31) / 32;
        const auto& stops   = frontend.default_stop_policy().token_ids;
        check(std::find(stops.begin(), stops.end(), known.im_end) != stops.end(), "<|im_end|> does not stop a reply");

        using infernix::ChatRole;
        const std::string read_tool = R"({"type":"function","function":{"name":"read","description":"Read a file.",)"
                                      R"("parameters":{"type":"object","properties":{"path":{"type":"string"}},)"
                                      R"("required":["path"]}}})";
        infernix::PromptInput tools;
        tools.messages                = {message(ChatRole::User, "Read a.txt and b.txt.")};
        tools.options.tool_jsons      = {read_tool};
        tools.options.enable_thinking = true;
        const auto call = [](std::string id, std::string path) {
            return infernix::ToolCall{.id = std::move(id), .name = "read", .arguments_json = R"({"path":")" + path + "\"}"};
        };

        // 1. Reasoning, then two calls: `</think>` straight into the first, the second joined to it directly.
        {
            Case c{.name = "reasoning and two joined calls", .opener = tools};
            c.reply = message(ChatRole::Assistant, "", "I need both files, so I read them together.");
            c.reply.tool_calls = {call("call_0", "a.txt"), call("call_1", "b.txt")};
            c.after            = {tool_result("alpha", "call_0"), tool_result("beta", "call_1")};
            run_case(frontend, known, c, {{known.think_close, known.tool_call}, {known.tool_call_end, known.tool_call}});
        }
        // 2. Reasoning, text and a call: the text straight after `</think>`, the call straight after the text.
        {
            Case c{.name = "reasoning, text and a call", .opener = tools};
            c.reply            = message(ChatRole::Assistant, "I will read a.txt first.", "Start with a.txt.");
            c.reply.tool_calls = {call("call_0", "a.txt")};
            c.after            = {tool_result("alpha", "call_0")};
            run_case(frontend, known, c, {});
        }
        // 3. Reasoning and a plain answer, unconstrained: the answer straight after `</think>`.
        {
            infernix::PromptInput plain;
            plain.messages                = {message(ChatRole::User, "What is 2+2?")};
            plain.options.enable_thinking = true;
            Case c{.name = "reasoning and an answer", .opener = plain, .constrained = false};
            c.reply = message(ChatRole::Assistant, "The answer is 4.", "Two plus two is four.");
            c.after = {message(ChatRole::User, "Thanks.")};
            run_case(frontend, known, c, {});
        }
        // 4. Thinking off: the prompt ends `<think></think>` and the call starts the reply.
        {
            infernix::PromptInput off     = tools;
            off.options.enable_thinking   = false;
            Case c{.name = "thinking off and a call", .opener = off};
            c.reply            = message(ChatRole::Assistant, "");
            c.reply.tool_calls = {call("call_0", "a.txt")};
            c.after            = {tool_result("alpha", "call_0")};
            run_case(frontend, known, c, {});
        }

        // 5. A thinking budget's control closes with the template's bare `</think>`, and the call follows it directly.
        {
            const q::PreparedPrompt prepared = frontend.prepare(tools);
            const infernix::ToolChoice choice; // the constrained route
            q::OutputSession session = frontend.make_output_session(
                prepared, {}, {}, infernix::ThinkingControlOptions{.budget = 1}, {}, choice);
            // One reasoning token of letters, which the history's one-pass encoding keeps apart from the control's
            // leading "\n\n" (punctuation would merge with it there).
            const TokenId thought = frontend.tokenize_text("Okay").front();
            Published published;
            const auto collect = [&](const q::PublishedOutput& output) {
                for (const infernix::OutputDelta& delta : output) {
                    (delta.channel == infernix::OutputChannel::Reasoning ? published.reasoning : published.content) +=
                        delta.text;
                }
            };
            const infernix::runtime::OutputDecision boundary =
                session.preview_model(std::span(&thought, 1), 100'000, infernix::FinishReason::OutputLimit);
            check(boundary.continuation == infernix::runtime::ContinuationAction::ApplyTargetControl,
                  "budget: the thinking budget did not ask for its control");
            collect(session.commit_preview());
            const std::vector<TokenId> control(session.pending_control_tokens().begin(),
                                               session.pending_control_tokens().end());
            const std::string control_text = frontend.detokenize(control);
            check(!control.empty() && control.back() == known.think_close &&
                      control_text.ends_with("now.</think>"),
                  "budget: the control " + Json(control_text).dump() + " does not end with a bare </think>");
            (void)session.preview_control(control, 100'000);
            collect(session.commit_preview());
            // The call as the template renders it, through the turn's end.
            infernix::PromptInput echoed = tools;
            infernix::ChatMessage reply  = message(ChatRole::Assistant, "", "x");
            reply.tool_calls             = {call("call_0", "a.txt")};
            echoed.messages.push_back(reply);
            echoed.messages.push_back(tool_result("alpha", "call_0"));
            const std::vector<TokenId> rendered = prompt_ids(frontend, echoed);
            // The reply's call: past the generation prompt (whose system turn shows the format with the token too).
            const std::size_t reply_from = std::min(prepared.token_ids().size(), rendered.size());
            const auto opens = std::find(rendered.begin() + static_cast<std::ptrdiff_t>(reply_from), rendered.end(),
                                         known.tool_call);
            const auto ends  = std::find(opens, rendered.end(), known.im_end);
            if (opens == rendered.end() || ends == rendered.end()) {
                throw std::runtime_error("budget: the history holds no call");
            }
            const std::vector<TokenId> call_ids(opens, ends + 1);
            feed("budget", session, call_ids, known, published);
            check(published.stopped && published.content.empty() && published.calls.size() == 1 &&
                      published.calls.front().name == "read",
                  "budget: the call after the control was not read as one call (content " + Json(published.content).dump() +
                      ", " + std::to_string(published.calls.size()) + " calls)");

            // The next request, built from what the session published, holds the generated ids: the prompt's, the
            // reasoning token, the control and the call.
            std::vector<TokenId> generated(prepared.token_ids().begin(), prepared.token_ids().end());
            generated.push_back(thought);
            generated.insert(generated.end(), control.begin(), control.end());
            generated.insert(generated.end(), call_ids.begin(), call_ids.end());
            infernix::PromptInput again = tools;
            again.messages.push_back(echoed_reply(published));
            again.messages.push_back(tool_result("alpha", "call_0"));
            const std::vector<TokenId> history = prompt_ids(frontend, again);
            const std::size_t at               = first_difference(generated, history);
            check(at == generated.size(), "budget: the history rebuilt from the published reply departs from the "
                                          "generated ids at id " + std::to_string(at) + " of " +
                                              std::to_string(generated.size()) + " (generated " +
                                              around(generated, at) + ", history " + around(history, at) +
                                              "; reasoning published " + Json(published.reasoning).dump() + ")");
        }
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    std::cout << (failures == 0 ? "PASS" : "FAIL") << " qwen4_reply_echo (" << failures << " failures)\n";
    return failures == 0 ? 0 : 1;
}
