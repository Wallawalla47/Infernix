// Past replies in the history are encoded as the reference tokenizer encodes the rendered text: in one pass. A reply
// whose reasoning is empty, or whose reasoning the client did not send back, renders as `<think>\n\n</think>`, whose
// "\n\n" is the one id 271 (GitHub #95: candidates ZH-03 had encoded it as 198 198, so every past turn of a client that
// strips reasoning got an id the reference tokenizer does not give). A model that skips its thinking generates
// `<think>\n` then "\n" `</think>` (198 198), or `</think>` straight after, so such a reply's generated ids are not the
// history's: the history departs one id before the prompt's end, and the reply's frontier (PreparedPromptData::
// reply_frontiers) is the first token boundary past the merged id, which no resume from generated ids reaches.
//
// It renders each history through the real Frontend (chat template and tokenizer) exactly as the following request
// does: an empty-reasoning answer and tool call (Qwen3.8 and Qwen3.6), two such turns in a row, a reply with
// reasoning (whose ids are the generated ones, so its endpoint serves the next turn) and a thinking-off conversation,
// whose opener is `<think>\n\n</think>\n\n`.
//
//   INFERNIX_TEST_TOKENIZER_DIR   a directory holding tokenizer.json, tokenizer_config.json and
//                                 generation_config.json of a Qwen3.5-family artifact (tests/README.md)
//
// CPU only. Skipped (77) without the directory, or for a tokenizer whose "\n" and "\n\n" are not 198 and 271.

#include "models/qwen3_5/frontend/frontend.h"
#include "models/qwen3_5/frontend/prepared_prompt.h"
#include "models/qwen3_5/frontend/resources.h"
#include "text/tokenizer.h"

#include <algorithm>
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
using infernix::TokenId;

constexpr TokenId kNewline       = 198; // "\n"
constexpr TokenId kDoubleNewline = 271; // "\n\n"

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

// The tokenizer files and one maintained template; the views the Frontend borrows live here.
struct Resources {
    std::string tokenizer_json, tokenizer_config_json, generation_config_json, chat_template;
    std::shared_ptr<const infernix::text::Tokenizer> tokenizer;
};

q::Frontend make_frontend(const Resources& source) {
    q::FrontendResources resources{.tokenizer_json         = source.tokenizer_json,
                                   .tokenizer_config_json  = source.tokenizer_config_json,
                                   .chat_template_jinja    = source.chat_template,
                                   .generation_config_json = source.generation_config_json};
    resources.tokenizer          = source.tokenizer;
    resources.public_token_count = static_cast<std::uint32_t>(source.tokenizer->vocab_size());
    q::FrontendOptions options;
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

std::vector<TokenId> prompt_ids(const q::Frontend& frontend, infernix::PromptInput input) {
    const q::PreparedPrompt prepared = frontend.prepare(std::move(input));
    const std::span<const TokenId> ids = prepared.token_ids();
    return {ids.begin(), ids.end()};
}

// Where the history's earlier replies' generated ids begin (PreparedPromptData::reply_frontiers).
std::vector<std::uint32_t> reply_frontiers(const q::Frontend& frontend, infernix::PromptInput input) {
    const q::PreparedPrompt prepared = frontend.prepare(std::move(input));
    return q::PreparedPromptAccess::view(prepared).reply_frontiers;
}

// The latest reply's generated ids begin where its generation prompt ended.
void check_latest_frontier(const std::string& what, const q::Frontend& frontend, const infernix::PromptInput& echoed,
                           std::size_t prompt_ids) {
    const std::vector<std::uint32_t> frontiers = reply_frontiers(frontend, echoed);
    check(!frontiers.empty() && frontiers.back() == prompt_ids,
          what + ": the latest reply frontier is " +
              (frontiers.empty() ? std::string("absent") : std::to_string(frontiers.back())) + ", not " +
              std::to_string(prompt_ids));
}

std::vector<TokenId> concat(std::vector<TokenId> head, std::span<const TokenId> tail) {
    head.insert(head.end(), tail.begin(), tail.end());
    return head;
}

std::size_t first_difference(std::span<const TokenId> left, std::span<const TokenId> right) {
    std::size_t index = 0;
    while (index < left.size() && index < right.size() && left[index] == right[index]) { ++index; }
    return index;
}

struct Ids {
    TokenId think_open  = 0;
    TokenId think_close = 0;
    TokenId im_end      = 0;
    TokenId tool_call   = 0;
};

// The history is encoded in one pass: re-encoding the text of its ids gives the same ids.
void check_one_pass(const std::string& what, const q::Frontend& frontend, const std::vector<TokenId>& ids) {
    check(frontend.tokenize_text(frontend.detokenize(ids)) == ids,
          what + ": the history's ids are not one encoding of its text");
}

// One case: the prompt `opener` answered, the reply the model generated (`generated_tail` after its `</think>`), and
// the history the next request renders (`echoed`). A model that skips its thinking writes "\n" `</think>` or just
// `</think>` after the prompt's `<think>` "\n"; the rendered history holds `<think>` 271 `</think>` either way.
void empty_reasoning_case(const std::string& what, const q::Frontend& frontend, const Ids& ids,
                          const infernix::PromptInput& opener, const std::vector<TokenId>& generated_tail,
                          const infernix::PromptInput& echoed) {
    const std::vector<TokenId> prompt  = prompt_ids(frontend, opener);
    const std::vector<TokenId> history = prompt_ids(frontend, echoed);
    const std::size_t from             = prompt.size() >= 3 ? prompt.size() - 3 : 0;
    std::cout << what << ": prompt " << prompt.size() << " ids, ends "
              << ids_text(std::span(prompt).subspan(from)) << "; the history from id " << from << ": "
              << ids_text(std::span(history).subspan(from, std::min<std::size_t>(history.size() - from, 7))) << "...\n";

    check(prompt.size() >= 2 && prompt.back() == kNewline && prompt[prompt.size() - 2] == ids.think_open,
          what + ": the generation prompt does not end in <think> \"\\n\"");
    const std::size_t merged = prompt.size() - 1; // where the prompt's "\n" merges into the history's "\n\n"
    check(history.size() > merged + 1 && history[merged] == kDoubleNewline && history[merged + 1] == ids.think_close,
          what + ": the history does not hold <think> 271 </think>");
    check_one_pass(what, frontend, history);

    for (const std::vector<TokenId>& head :
         {std::vector<TokenId>{kNewline, ids.think_close}, std::vector<TokenId>{ids.think_close}}) {
        const std::vector<TokenId> generated = concat(head, generated_tail);
        const std::size_t at                 = first_difference(concat(prompt, generated), history);
        check(at == merged, what + ": the history departs from the generated ids at id " + std::to_string(at) +
                                ", not one before the prompt's end (" + std::to_string(merged) + ")");
    }
    const std::vector<TokenId> generated = concat({kNewline, ids.think_close}, generated_tail);
    const std::vector<TokenId> expected  = concat(prompt, generated);
    // "\n" "\n" became one id, so the same text is one id shorter in the history.
    check(history.size() >= expected.size() - 1 &&
              frontend.detokenize(expected) == frontend.detokenize(std::span(history).first(expected.size() - 1)),
          what + ": the history's text differs from the generated text");
    // The reply's frontier lies past the merged id: no resume from generated ids reaches it.
    check_latest_frontier(what, frontend, echoed, merged + 1);
}

} // namespace

int main() {
    const char* directory = std::getenv("INFERNIX_TEST_TOKENIZER_DIR");
    if (directory == nullptr || *directory == '\0') {
        std::cout << "skip: INFERNIX_TEST_TOKENIZER_DIR is not set\n";
        return 77;
    }
    try {
        const fs::path root(directory);
        Resources qwen3_8;
        qwen3_8.tokenizer_json         = read_file(root / "tokenizer.json");
        qwen3_8.tokenizer_config_json  = read_file(root / "tokenizer_config.json");
        qwen3_8.generation_config_json = read_file(root / "generation_config.json");
        qwen3_8.chat_template = read_file(fs::path(INFERNIX_SOURCE_DIR) / "tools" / "chat_templates" / "qwen3_8.jinja");
        qwen3_8.tokenizer     = std::make_shared<const infernix::text::Tokenizer>(infernix::text::TokenizerResources{
            qwen3_8.tokenizer_json, qwen3_8.tokenizer_config_json, qwen3_8.generation_config_json});
        Resources qwen3_6 = qwen3_8;
        qwen3_6.chat_template =
            read_file(fs::path(INFERNIX_SOURCE_DIR) / "tools" / "chat_templates" / "qwen3_6.jinja");

        const q::Frontend frontend = make_frontend(qwen3_8);
        if (frontend.tokenize_text("\n") != std::vector<TokenId>{kNewline} ||
            frontend.tokenize_text("\n\n") != std::vector<TokenId>{kDoubleNewline}) {
            std::cout << "skip: this tokenizer does not encode \"\\n\" as 198 and \"\\n\\n\" as 271\n";
            return 77;
        }
        Ids ids;
        const auto single = [&](std::string_view text) {
            const std::vector<TokenId> encoded = frontend.tokenize_text(text);
            if (encoded.size() != 1) { throw std::runtime_error("not one token: " + std::string(text)); }
            return encoded.front();
        };
        ids.think_open  = single("<think>");
        ids.think_close = single("</think>");
        ids.im_end      = single("<|im_end|>");
        ids.tool_call   = single("<tool_call>");
        std::cout << "</think> = " << ids.think_close << ", <|im_end|> = " << ids.im_end << '\n';

        using infernix::ChatRole;
        const std::string question = "What is 2+2?";
        const std::string answer   = "The answer is 4.";

        // 1. Qwen3.8, a plain answer: its next request renders every earlier answer's reasoning block.
        {
            infernix::PromptInput opener;
            opener.messages = {message(ChatRole::User, question)};
            infernix::PromptInput echoed;
            echoed.messages = {message(ChatRole::User, question), message(ChatRole::Assistant, answer),
                               message(ChatRole::User, "Thanks.")};
            const std::vector<TokenId> tail = concat(concat({kDoubleNewline}, frontend.tokenize_text(answer)),
                                                     std::vector<TokenId>{ids.im_end});
            empty_reasoning_case("qwen3_8 answer", frontend, ids, opener, tail, echoed);
        }

        // 1b. Two such turns: one entry each, and every id the one-pass encoding's.
        {
            infernix::PromptInput opener;
            opener.messages = {message(ChatRole::User, question)};
            infernix::PromptInput echoed;
            echoed.messages = {message(ChatRole::User, question), message(ChatRole::Assistant, answer),
                               message(ChatRole::User, "And 3+3?"), message(ChatRole::Assistant, "Six."),
                               message(ChatRole::User, "Thanks.")};
            const std::vector<TokenId> history = prompt_ids(frontend, echoed);
            check_one_pass("qwen3_8 two turns", frontend, history);
            check(std::count(history.begin(), history.end(), ids.think_close) == 2,
                  "two turns: the history does not hold two reasoning closes");
            const std::vector<std::uint32_t> frontiers = reply_frontiers(frontend, echoed);
            check(frontiers.size() == 2 && frontiers[0] < frontiers[1],
                  "two turns: not one ascending reply frontier a reply");
            check(!frontiers.empty() && frontiers[0] == prompt_ids(frontend, opener).size(),
                  "two turns: the first reply's frontier is not past its merged id");
        }

        // 2. The control: a reply with reasoning, its ids the tokenizer's own segmentation of each part, renders as
        // generated through its <|im_end|>, so its endpoint serves the next turn. Several openings, because the
        // reply begins right after the prompt's "\n": none of them merges with it.
        {
            infernix::PromptInput opener;
            opener.messages = {message(ChatRole::User, question)};
            const std::vector<TokenId> prompt = prompt_ids(frontend, opener);
            for (const std::string reasoning :
                 {"Two plus two is four.", "(a parenthesis)", "\"a quote\"", "42 is the number.", "\u4f60\u597d\uff0c\u4e16\u754c",
                  "\U0001f642 a face", "- a list item\n- another", "let x = 1"}) {
                infernix::PromptInput echoed;
                echoed.messages = {message(ChatRole::User, question),
                                   message(ChatRole::Assistant, answer, reasoning), message(ChatRole::User, "Thanks.")};
                std::vector<TokenId> generated = frontend.tokenize_text(reasoning + "\n");
                generated.push_back(ids.think_close);
                generated.push_back(kDoubleNewline);
                generated = concat(std::move(generated), frontend.tokenize_text(answer));
                generated.push_back(ids.im_end);
                const std::vector<TokenId> expected = concat(prompt, generated);
                const std::vector<TokenId> history  = prompt_ids(frontend, echoed);
                const std::size_t at                = first_difference(expected, history);
                std::cout << "qwen3_8 control (reasoning " << reasoning.size() << " bytes): first difference at id " << at
                          << " of " << expected.size() << " generated-and-prompt ids\n";
                check(at == expected.size(), "the control reply does not render as generated (first difference at id " +
                                                 std::to_string(at) + ", reasoning " + reasoning + ")");
                check_one_pass("qwen3_8 control", frontend, history);
                check_latest_frontier("qwen3_8 control", frontend, echoed, prompt.size());
            }
        }

        // 2b. Thinking off: the opener is `<think>\n\n</think>\n\n` (its "\n\n" one id, as the template wrote
        // it), and the model's answer follows it; the history splits after the whole opener, so it keeps the
        // prompt's ids and then the answer's.
        {
            infernix::PromptInput opener;
            opener.messages                = {message(ChatRole::User, question)};
            opener.options.enable_thinking = false;
            infernix::PromptInput echoed   = opener;
            echoed.messages = {message(ChatRole::User, question), message(ChatRole::Assistant, answer),
                               message(ChatRole::User, "Thanks.")};
            const std::vector<TokenId> prompt = prompt_ids(frontend, opener);
            const std::vector<TokenId> expected =
                concat(concat(prompt, frontend.tokenize_text(answer)), std::vector<TokenId>{ids.im_end});
            const std::vector<TokenId> history = prompt_ids(frontend, echoed);
            const std::size_t at               = first_difference(expected, history);
            std::cout << "qwen3_8 thinking off: first difference at id " << at << " of " << expected.size()
                      << " generated-and-prompt ids\n";
            check(at == expected.size(), "a thinking-off answer does not render as generated (first difference at id " +
                                             std::to_string(at) + ")");
            check_latest_frontier("qwen3_8 thinking off", frontend, echoed, prompt.size());
            check_one_pass("qwen3_8 thinking off", frontend, history);
        }

        // 3. Qwen3.8, a tool call with empty reasoning inside a tool loop, with preserve_thinking false: the
        // turn after the last user query keeps its reasoning block whatever the client asks. The call's own
        // ids are taken as the template renders them, so only the reasoning block is under test.
        {
            const std::string tool = R"({"type":"function","function":{"name":"read","parameters":)"
                                     R"({"type":"object","properties":{"path":{"type":"string"}},)"
                                     R"("required":["path"]}}})";
            infernix::PromptInput opener;
            opener.messages                  = {message(ChatRole::User, "Read a.txt.")};
            opener.options.tool_jsons        = {tool};
            opener.options.preserve_thinking = false;
            infernix::PromptInput echoed     = opener;
            infernix::ChatMessage call       = message(ChatRole::Assistant, "");
            call.tool_calls.push_back(
                infernix::ToolCall{.id = "call_0", .name = "read", .arguments_json = R"({"path":"a.txt"})"});
            infernix::ChatMessage result = message(ChatRole::Tool, "hello");
            result.tool_call_id          = "call_0";
            echoed.messages.push_back(std::move(call));
            echoed.messages.push_back(std::move(result));

            using Template = std::pair<const char*, const Resources*>;
            for (const auto& [name, resources] :
                 {Template{"qwen3_8 tool call", &qwen3_8}, Template{"qwen3_6 tool call", &qwen3_6}}) {
                const q::Frontend renderer      = make_frontend(*resources);
                const std::vector<TokenId> prompt  = prompt_ids(renderer, opener);
                const std::vector<TokenId> history = prompt_ids(renderer, echoed);
                // The reply as the template renders it after </think>: through the first <|im_end|>.
                std::size_t close = prompt.size() - 1;
                while (close < history.size() && history[close] != ids.think_close) { ++close; }
                std::size_t end = close;
                while (end < history.size() && history[end] != ids.im_end) { ++end; }
                if (end >= history.size()) {
                    check(false, std::string(name) + ": the history has no reasoning close and end after the prompt");
                    continue;
                }
                const std::vector<TokenId> tail(history.begin() + static_cast<std::ptrdiff_t>(close) + 1,
                                                history.begin() + static_cast<std::ptrdiff_t>(end) + 1);
                check(!tail.empty() && tail.front() == kDoubleNewline && tail.size() > 1 && tail[1] == ids.tool_call,
                      std::string(name) + ": the call does not follow </think> as \"\\n\\n\" and <tool_call>");
                empty_reasoning_case(name, renderer, ids, opener, tail, echoed);
            }
        }

        // A tool result that loads a definition (MessagePartKind::LoadedTools, from a tool search or an Anthropic tool
        // addition) renders in Qwen's tool-section wording, after a blank line when the message has text: the ids
        // the serve layer's text rendering of it gave.
        {
            const std::string declaration =
                R"({"type":"function","function":{"name":"get_forecast","parameters":{"type":"object"},"strict":false}})";
            const std::string wording =
                "You now also have access to the following functions:\n\n<tools>\n" + declaration + "\n</tools>";
            for (const bool with_text : {true, false}) {
                infernix::PromptInput loaded, as_text;
                for (infernix::PromptInput* input : {&loaded, &as_text}) {
                    input->messages = {message(ChatRole::User, question)};
                    infernix::ChatMessage result;
                    result.role = ChatRole::Tool;
                    if (with_text) { result.parts.push_back({.kind = infernix::MessagePartKind::Text, .text = "Found one."}); }
                    input->messages.push_back(std::move(result));
                }
                loaded.messages.back().parts.push_back(
                    {.kind = infernix::MessagePartKind::LoadedTools, .tool_jsons = {declaration}});
                as_text.messages.back().parts.push_back(
                    {.kind = infernix::MessagePartKind::Text, .text = (with_text ? "\n\n" : "") + wording});
                check(prompt_ids(frontend, loaded) == prompt_ids(frontend, as_text),
                      std::string("loaded tools ") + (with_text ? "after text" : "alone") +
                          ": the ids differ from the tool-section wording's");
            }
        }
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    std::cout << (failures == 0 ? "PASS" : "FAIL") << " echoed_empty_reasoning (" << failures << " failures)\n";
    return failures == 0 ? 0 : 1;
}
